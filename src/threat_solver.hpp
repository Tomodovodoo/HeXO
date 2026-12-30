#pragma once
// Exact threat-space solver for HeXO: six in a row on the hex grid, two stones a turn.
//
// Board   64 windows per word. Stones live on a 64 x 64 torus, one word per grid line and player. Carry-save additions tell
//         for all windows of a line at once how many stones they hold.
// Solver  Looks for a line of attacks, turns whose fours need two blocks, up to one whose fours need three. That leaves the
//         defender at most four answers, and it gets the cells of all of them at once: a stone never helps the other side, so
//         a line that wins against all answers together wins against each of them. Every win is played out on the board before
//         it is reported, which yields the cells it depends on: a placement elsewhere cannot stop it.
// Defence Every win of the opponent's is a clause, and a turn that touches none of its cells loses to it. Trying a turn that
//         satisfies all clauses so far either finds a defence or yields the next clause. No turn left means the position is
//         lost.
//
// Verdicts are proofs or `unknown`. Stones spanning more than `reach` cells are declined.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace hexo::threat {

using Word = std::uint64_t;
using Id = std::uint16_t;  // a torus cell: 64 * (r mod 64) + (q mod 64)

inline constexpr Id none = 0xffff;
// Two stones this far apart still leave five free cells on the way round the torus, so no
// six-cell window can hold both.
inline constexpr int reach = 58;

struct Cell {
  std::int64_t q = 0, r = 0;
  friend constexpr bool operator==(Cell, Cell) = default;
};

constexpr Id torus(Cell c) { return Id((c.r & 63) << 6 | (c.q & 63)); }
// The one it stands for among the 64 x 64 from `low` on.
constexpr Cell unwrap(Id c, Cell low) { return {low.q + (((c & 63) - low.q) & 63), low.r + (((c >> 6) - low.r) & 63)}; }

// Axes (1,0), (0,1), (1,-1). `at` grows along the axis.
struct Spot {
  unsigned line, at;
};
template <int axis>
constexpr Spot spot(Id c) {
  const unsigned q = c & 63, r = c >> 6;
  if constexpr (axis == 0) return {r, q};
  if constexpr (axis == 1) return {q, r};
  if constexpr (axis == 2) return {(q + r) & 63, q};
}
template <int axis>
constexpr Id cell(unsigned line, unsigned at) {
  at &= 63;
  if constexpr (axis == 0) return Id(line << 6 | at);
  if constexpr (axis == 1) return Id(at << 6 | line);
  if constexpr (axis == 2) return Id(((line - at) & 63) << 6 | at);
}

// Runs f<axis>() for each axis until one returns true.
template <class F>
constexpr bool axes(F&& f) {
  return f.template operator()<0>() || f.template operator()<1>() || f.template operator()<2>();
}

// Windows are named by their first cell. Those that contain cell `at` of a line,
constexpr Word holding(unsigned at) { return std::rotl(Word{63}, int(at) - 5); }
// those that contain any of these cells,
constexpr Word meeting(Word cells) {
  cells |= std::rotr(cells, 1), cells |= std::rotr(cells, 2);
  return cells | std::rotr(cells, 2);
}
// and the cells of a set of windows.
constexpr Word covered(Word windows) {
  const Word pair = windows | std::rotl(windows, 1);
  return pair | std::rotl(pair, 2) | std::rotl(pair, 4);
}

// How many of some cells each window holds, bit by bit.
struct Count {
  Word low = 0, mid = 0, high = 0;
  void up(Word windows) {  // one more in these
    const Word a = low & windows, b = mid & a;
    low ^= windows, mid ^= a, high ^= b;
  }
};
constexpr Count count(Word cells) {
  // Those of two cells, then of three such pairs.
  const Word next = std::rotr(cells, 1), a0 = cells ^ next, a1 = cells & next;
  const Word b0 = std::rotr(a0, 2), b1 = std::rotr(a1, 2), c0 = std::rotr(a0, 4), c1 = std::rotr(a1, 4);
  const Word x = a0 ^ b0, carry = (a0 & b0) | (x & c0), y = a1 ^ b1, z = c1 ^ carry;
  return {x ^ c0, y ^ z, (a1 & b1) | (c1 & carry) | (y & z)};
}

// A player's windows on a line with none of the opponent's stones, by how many of its own they have.
struct Open {
  Word none, one, two, three, four;  // four or more
};

// The stones of both players on a line of the grid.
struct Line {
  Word stones[2]{};

  Open open(int p) const {
    const Count n = count(stones[p]);
    const Word free = ~meeting(stones[!p]), few = free & ~n.high;
    return {few & ~n.low & ~n.mid, few & n.low & ~n.mid, few & n.mid & ~n.low, few & n.mid & n.low, free & n.high};
  }
  // Whether six in a row of p's lie on it.
  bool six(int p) const {
    Word run = stones[p] & std::rotr(stones[p], 1);
    run &= std::rotr(run, 2);
    return run & std::rotr(run, 2);
  }
};

// Four words at a time.
using Words = Word __attribute__((vector_size(32)));

// The same with those windows of both players, which follow every stone.
struct Track : Line {
  Word many[2]{};
  Words few[2]{{~Word{0}, 0, 0, 0}, {~Word{0}, 0, 0, 0}};

  Word none(int p) const { return few[p][0]; }
  Word one(int p) const { return few[p][1]; }
  Word two(int p) const { return few[p][2]; }
  Word three(int p) const { return few[p][3]; }
  Word four(int p) const { return many[p]; }
  void put(int p, unsigned at) {
    const Word windows = holding(at);
    const Words in = Words{} | windows, more = __builtin_shufflevector(few[p], Words{}, 4, 0, 1, 2);
    stones[p] |= Word{1} << at;
    many[p] |= few[p][3] & windows, many[!p] &= ~windows;
    few[p] = (few[p] & ~in) | (more & in), few[!p] &= ~in;
  }
  // Counts them again after stones have been taken away.
  void renew() {
    for (int p = 0; p < 2; ++p) {
      const Open now = open(p);
      few[p] = Words{now.none, now.one, now.two, now.three}, many[p] = now.four;
    }
  }
};

// The stones on the torus, line by line.
template <class Kind>
struct Lines {
  Kind lines[3][64];

  // Puts a stone or takes it back.
  void flip(Id c, int player) {
    axes([&]<int axis>() {
      const Spot s = spot<axis>(c);
      lines[axis][s.line].stones[player] ^= Word{1} << s.at;
      return false;
    });
  }
  bool empty(Id c) const {
    const Line& line = lines[0][c >> 6];
    return !((line.stones[0] | line.stones[1]) >> (c & 63) & 1);
  }
};
using Grid = Lines<Line>;

// The solver's board, with a summary.
struct Board : Lines<Track> {
  // Lines on which a player has an open window with four or five, three, or two stones.
  struct Summary {
    Word four[2][3]{}, three[2][3]{}, two[2][3]{};
    Word hash = 0;
  };

  void put(Id c, int player);
  // Reads a line afresh whose stones have changed.
  void renew(int axis, unsigned line);
  // Takes a stone back; `before` is the summary from before it was put.
  void take(Id c, int player, const Summary& before);
  bool fours(int p) const { return at.four[p][0] | at.four[p][1] | at.four[p][2]; }

  Summary at;
};

// A set of torus cells.
struct Cells {
  std::array<Word, 64> row{};

  void add(Id c) { row[c >> 6] |= Word{1} << (c & 63); }
  void drop(Id c) { row[c >> 6] &= ~(Word{1} << (c & 63)); }
  bool has(Id c) const { return row[c >> 6] >> (c & 63) & 1; }
  bool empty() const { return !std::ranges::any_of(row, [](Word w) { return w != 0; }); }
  int size() const {
    int n = 0;
    for (const Word w : row) n += std::popcount(w);
    return n;
  }
  Cells& operator|=(const Cells& o) {
    for (int i = 0; i < 64; ++i) row[i] |= o.row[i];
    return *this;
  }
  Cells& operator&=(const Cells& o) {
    for (int i = 0; i < 64; ++i) row[i] &= o.row[i];
    return *this;
  }
  template <class F>
  void each(F&& f) const {
    for (int r = 0; r < 64; ++r)
      for (Word w = row[r]; w; w &= w - 1) f(Id(r << 6 | std::countr_zero(w)));
  }
};

// The one or two empty cells of a window with five or four stones; equal when there is one.
struct Four {
  Id x, y;
};

struct Fours {
  static constexpr int room = 96;
  int size = 0;
  Four at[room];
  void add(Four f) {
    if (size < room) at[size] = f;
    ++size;
  }
  bool full() const { return size > room; }
  std::span<const Four> all() const { return {at, std::size_t(size < room ? size : room)}; }
};

// The fewest cells that hit every four, and every way to do it with at most two. A cover needs a
// cell of the first four, and its partner must hit all that cell misses, so there are at most
// two singles and four pairs. Pairs holding a single are left out.
struct Cover {
  int number = 0;  // 3 stands for three or more
  int singles = 0, pairs = 0;
  Id single[2]{none, none};
  Id pair[4][2]{};
};
Cover cover(std::span<const Four> fours);

enum class Verdict : std::uint8_t { unknown, win, loss };  // for the player to move

struct Budget {                 // in nodes: a position judged at sight or a list of attacks
  std::uint32_t attack = 64;    // for the mover's own win
  std::uint32_t threat = 64;    // for the opponent's win should the mover pass, and after one turn
  std::uint32_t defence = 128;  // for trying the mover's turns against that threat, in total
};

// A win of the opponent's and what it relies on: it stands after every turn of the mover's that leaves its cells alone and puts no
// two stones into one of its windows. The game is then over within `plies` placements after that turn. A search tree keeps many of
// them, so they are packed.
class Clause {
 public:
  int plies = 0;

  // Whether a stone may stop it by itself, and whether a turn with these two may.
  bool has(Cell c) const { return covers(c) && part(0, torus(c) >> 6) >> (c.q & 63) & 1; }
  bool stopped(Cell a, Cell b) const {
    return has(a) || has(b) || (covers(a) && covers(b) && axes([&]<int axis>() {
             const Spot s = spot<axis>(torus(a)), t = spot<axis>(torus(b));
             return s.line == t.line && (part(axis + 1, s.line) & holding(s.at) & holding(t.at));
           }));
  }
  // These call f(cell) until it returns true, for some cells twice: for the clause's own, for those of which the second stone of a
  // turn has to take one after a first at `u` that is on none of its own, and for those of which every turn that stops it has one.
  template <class F>
  bool cells(F&& f) const {
    std::size_t k = 0;
    for (Word left = lines_[0]; left; left &= left - 1)
      if (along<0>(std::countr_zero(left), parts_[k++], f)) return true;
    return false;
  }
  template <class F>
  bool partners(Cell u, F&& f) const {
    return cells(f) || (covers(u) && axes([&]<int axis>() {
             const Spot s = spot<axis>(torus(u));
             return along<axis>(s.line, covered(part(axis + 1, s.line) & holding(s.at)) & ~(Word{1} << s.at), f);
           }));
  }
  template <class F>
  bool entries(F&& f) const {
    std::size_t k = std::popcount(lines_[0]);
    return cells(f) || axes([&]<int axis>() {
             for (Word left = lines_[axis + 1]; left; left &= left - 1)
               if (along<axis>(std::countr_zero(left), covered(parts_[k++]), f)) return true;
             return false;
           });
  }
  // Gives it one more cell. False if that is too far from the others.
  bool add(Cell c);
  // Whether it refutes all that `o` does.
  bool within(const Clause& o) const;
  // Memory besides the object's own.
  std::size_t bytes() const { return parts_.capacity() * sizeof(Word); }

 private:
  friend class Solver;
  bool covers(Cell c) const { return std::uint64_t(c.q - low_.q) < 64 && std::uint64_t(c.r - low_.r) < 64; }
  Word part(int kind, unsigned line) const {
    const Word mark = Word{1} << line;
    if (!(lines_[kind] & mark)) return 0;
    int at = std::popcount(lines_[kind] & (mark - 1));
    while (kind) at += std::popcount(lines_[--kind]);
    return parts_[std::size_t(at)];
  }
  template <int axis, class F>
  bool along(unsigned line, Word places, F& f) const {
    for (; places; places &= places - 1)
      if (f(unwrap(cell<axis>(line, std::countr_zero(places)), low_))) return true;
    return false;
  }
  // Whether all its cells and windows lie in these columns and rows of the torus.
  bool lies(Word columns, Word rows) const;

  Cell low_;  // its cells are among the 64 x 64 from here on
  // The rows with cells of its own, then axis by axis the lines with windows, and a word for each of all these.
  std::array<Word, 4> lines_{};
  std::vector<Word> parts_;
};

struct Report {
  Verdict verdict = Verdict::unknown;
  int plies = 0;    // the game is over within this many placements
  int stones = 0;   // a win: the placements of its first turn
  Cell move[2];
  // The opponent wins if the mover passes. With one stone left every placement outside `keep`
  // loses within `refuted` placements. With two left, a turn with no stone in `keep` does, so
  // the first stone can be taken from `keep` without losing any turn that matters. The solver
  // does not know the rule of reach: a cell may be too far from every stone to be played yet.
  bool threatened = false;
  int refuted = 0;
  std::vector<Cell> keep;
  std::uint32_t nodes = 0;
  // The wins found: the player's own, against the turn of the opponent's before, or the opponent's, against this turn.
  std::vector<Clause> clauses;
};

class Solver {
 public:
  // 2^bits table entries of 24 bytes. With `most` above that the table doubles as a question fills it, up to 2^most entries,
  // so that a short one stays within the processor's cache. The attacks of open positions take half as much memory as the
  // largest table at the most.
  explicit Solver(int bits = 11, int most = 0);

  // The position. Stones may go down in any order and for either player.
  void clear();
  // Drops what the solver knows from earlier questions, so that the next report depends on its position alone. The table
  // starts small again.
  void clear_table();
  void play(Cell c, int player);
  void undo();
  // Moves to a game record in the standard turn order, replaying only what differs. Any vector of
  // cells with q and r will do.
  template <class History>
  void sync(const History& history) {
    std::size_t same = 0;
    while (same < placed_.size() && same < history.size() && placed_[same].cell.q == history[same].q &&
           placed_[same].cell.r == history[same].r && placed_[same].player == owner(same))
      ++same;
    while (placed_.size() > same) undo();
    for (; same < history.size(); ++same) play({history[same].q, history[same].r}, owner(same));
  }
  static constexpr int owner(std::size_t stone) { return int((stone + 1) / 2 % 2); }
  bool fits() const { return !outside_; }

  // `player` is to move with `remaining` stones left in the turn and the game is not over. `known` are wins of the opponent's
  // against the whole turn, which need no search. With one stone left the last one played is the turn's first.
  Report analyse(int player, int remaining, const Budget& budget, std::span<const Clause> known = {});
  Report analyse(int player, int remaining) { return analyse(player, remaining, Budget{}); }

  // The attack half on its own: a win for `player`, or unknown.
  Report attack(int player, int remaining, std::uint32_t nodes);

  // The winner's turns in the win that `attack` or `analyse` has just reported. In this order they win against every answer,
  // and the game may be over sooner.
  std::vector<std::vector<Cell>> turns() const;

  // How a game goes on that `winner` wins by fours within `plies` placements: its turns as `attack` finds them with
  // `nodes` each, answered by the defence that holds out longest, up to six in a row. Each position on the way is won
  // within the placements that are left of `plies`. `player` is to move with `remaining` stones and the game is not over.
  // Empty when there is no such win or the defender has a stone to spare.
  std::vector<Cell> line(int winner, int player, int remaining, int plies, std::uint32_t nodes);

  const Board& board() const { return board_; }

 private:
  struct Placed {
    Cell cell;
    int player;
    bool down;  // on the torus; false once the span is too wide
    std::int64_t box[4];
    Board::Summary before;
  };
  // The attacker's windows through a cell, axis by axis, each as one of 210 kinds (`kind`).
  using Kinds = std::array<std::uint8_t, 3>;
  // A cell that turns a three into a four, and the blocks its fours need on each axis. Lines
  // through one cell share nothing else, so the blocks add up.
  struct Maker {
    Id cell;
    std::uint8_t need[3];
    std::uint8_t total;
    Id block[2];  // the cells that stop them all, while total is one
    Kinds kinds;
  };
  // How an attack was found: the first half of a turn or the second, a maker and a stone that makes no four by itself, two
  // makers or none, always on one line, a stone that needs two blocks and a free one, or a turn that has to answer a four.
  enum Form : std::uint8_t { start, rest, mixed, twin, pair, loose, forced_ };
  // An attack and what stops it: one stone on a cell of the first group and one on a cell of the second. The groups grow from
  // the ends of `answer` towards each other and leave at least one place free. Half an attack is one stone that one other stops,
  // and has no second group.
  struct Attack {
    Id stone[2]{none, none};
    Id answer[6]{none, none, none, none, none, none};
    bool half() const { return answer[5] == none; }
    // Takes the groups from a cover of two. False if it does not fit, which is rare.
    bool answers(const Cover& cover);
    template <class F>
    void first(F&& f) const {
      for (const Id* c = answer; *c != none; ++c) f(*c);
    }
    template <class F>
    void second(F&& f) const {
      for (const Id* c = answer + 5; *c != none; --c) f(*c);
    }
    template <class F>
    void each(F&& f) const { first(f), second(f); }
  };
  static_assert(sizeof(Attack) == 16);
  // How far a position is from a win: 0 is one, and `infinite` has none.
  struct Entry {
    Word key = 0;
    std::uint32_t value = 0, work = 0;
    std::uint32_t first = 0;  // its attacks in the pool, if any are listed
    std::uint16_t count = 0, age = 0;
  };
  static_assert(sizeof(Entry) == 24);
  // What a search reads of the board: lines on which the attacker has open windows with four or five, three or two stones, and
  // lines on which the defender may have a four.
  struct View {
    Word four[3], three[3], two[3], theirs[3];
    Word choice[3];  // lines with two cells of which the defender has only one, as both stop the same fours
    Word danger[3];  // lines on which the defender has an open three
    Word hash;
    std::size_t kept;  // how much of `old_` belongs to earlier attacks
    Word first;        // the stone that makes the first half of a turn, while the second is to come, else `none`
    Word turns;        // how many are made
  };
  // What a win relies on. Defending stones that were not there when it was found leave it intact
  // if none is in `cells` and no window of `pairs` holds two of them. If it was found against
  // turns on trial, the same goes for any other turn in their place.
  struct Zone {
    Cells cells;
    Word pairs[3][64]{};
  };
  struct Proof {
    int plies = 0;
    Id stone[2]{none, none};
    Zone zone;
  };
  enum class Look : std::uint8_t { quiet, barren, lost, fork, done };  // barren: no fork and no attack

  bool inside(Id c) const { return columns_ >> (c & 63) & rows_ >> (c >> 6) & 1; }
  Cell real(Id c) const { return unwrap(c, low_); }
  void frame();

  // Free stones to put next to an attack that does not need them, best first.
  struct Idle {
    static constexpr int few = 4, room = 64;
    int size = 0;
    std::pair<int, Id> at[room];
  };
  void develop(int p, Idle& out) const;
  void list(int p, Fours& out) const;
  void after(int p, Id a, Id b, Fours& out) const;
  template <int own>
  int potential(int p, Id c) const;
  void scan(int p);
  template <int axis>
  Count most(int player, unsigned line, bool tried) const;
  bool threat(int p, int stones, Cover& out) const;

  template <class Visit>
  bool forks(int p, Visit&& visit);
  template <class Visit>
  void halves(Visit&& visit) const;
  template <class Visit>
  void attacks(int p, Visit&& visit);
  template <class Visit>
  bool forced(int p, int stones, const Cover& threat, Visit&& visit);
  bool alive(int p) const;

  Kinds kinds(int p, Id c) const;
  template <class See>
  void describe(int p, See&& see) const;
  void weigh(int p);
  // What there is about an attack: the windows through its stones, and the defender's threes that its answers make fours of.
  struct Marks {
    Kinds first, second;
    bool two;
    int help;
  };
  Marks marks(int p, const Attack& a) const;
  int promise(int p, const Attack& a, Form form) const;

  Look look(int p, int stones, std::array<Id, 2>& turn);
  std::uint32_t judge(int p);
  void record();
  bool complete(Attack& a, int p) const;
  template <class Visit>
  void options(int p, int stones, Visit&& visit);
  void expand(int p, int stones);
  std::uint32_t visit(int p, int stones, std::uint32_t limit);
  bool prove(int p, int stones, std::uint32_t nodes, int width);
  bool confirm(int p, int stones, Proof& proof);
  bool settle(int p, int stones, std::uint32_t nodes, Proof& proof, int width = 0);
  // Puts all turns of so many stones among some cells on trial, and takes them off again.
  void suppose(const Cells& cells, int stones, int player);
  void dismiss(int player);
  void toggle(int player);

  // Starts a search for p's win. Then puts down an attack with every cell of its answers, and takes the last one back.
  void enter(int p);
  Word hash(const Attack& a, int p) const;
  void make(const Attack& a, int p, Word hash);
  void take(const View& before);

  Word salt(int p, int stones) const;
  Entry* bucket(Word key) { return &table_[(key >> shift_) & ~std::size_t{1}]; }
  Entry* find(Word key);
  void store(const Entry& entry);
  void grow();

  Board board_;  // during a search its summary stays that of the position asked about
  View view_{};
  std::vector<Placed> placed_;
  int outside_ = 0;
  Word columns_ = ~Word{0}, rows_ = ~Word{0};
  Cell low_;  // where the frame starts

  std::vector<Entry> table_;
  int least_, most_, shift_;       // the table's bits at the start and at the most, and 64 less those it has
  std::size_t stored_ = 0;         // positions that came into the table
  std::vector<Attack> pool_;
  std::vector<std::uint32_t> value_;  // of the positions after the attacks in the pool
  std::size_t room() const { return (std::size_t{1} << most_) / 2; }  // of the pool
  std::uint16_t age_ = 1;  // of what the table knows: each search starts anew
  std::uint32_t spent_ = 0, allowed_ = 0;
  int idle_ = Idle::few;  // how many of those to list
  Word salt_ = 0;         // for the keys of positions with two stones left
  // Attacks, hashed, that won somewhere, which later positions try first. The set starts afresh once it holds this many.
  static constexpr int remembered = 256;
  Cells won_;
  std::vector<Zone> clauses_;
  std::vector<int> ends_;  // the placements after the turn within which each of these wins
  std::optional<Clause> spell(const Zone& zone, int plies) const;
  bool hear(const Clause& c, int remaining);
  // The turns on trial: all with `turn_` stones among these cells, which are on the board as stones of the defender's. The cells
  // of each line, the lines that have any, and the board's summary without them.
  Word tried_[3][64]{}, touched_[3]{};
  int turn_ = 0;
  Board::Summary certain_;

  // The attacks made on the way to the position on the board, half ones among them.
  static constexpr int deepest = 48;
  Attack path_[deepest + 1];
  // The lines through every stone on the way, as they were before its attack.
  struct Old {
    Track track;
    Track* line;
  };
  std::vector<Old> old_;
  int depth_ = 0;
  // A win: its attacks, turn by turn, and the turn that ends it.
  std::array<Id, 2> line_[deepest + 1];
  int length_ = 0;
  std::array<Id, 2> finish_{none, none};
  bool done_ = false;  // that turn makes six

  static constexpr int most_makers = 64;
  Maker maker_[most_makers];
  int makers_ = 0, strong_ = 0;  // strong: those that need two blocks
  bool crowded_ = false;         // whether a line they lie on has six stones
  bool partnered_ = false;       // whether `forks` met an attack with one of them
  Word scanned_ = 0;             // the position they are of, and what the attacker must stop there
  Cover must_;
  Word weighed_ = 0;             // the position that this describes to the guesses
  std::array<std::int16_t, 16> sum_;
  std::array<std::uint8_t, 4096> slot_;
};

}  // namespace hexo::threat

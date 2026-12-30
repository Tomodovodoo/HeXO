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

// The stones of both players on a line of the grid.
struct Line {
  Word stones[2]{};

  // The windows with none of the opponent's stones and one, two, three, and four or five of p's.
  struct Open {
    Word one, two, three, four;
  };
  Open open(int p) const {
    const Count n = count(stones[p]);
    const Word free = ~meeting(stones[!p]), few = free & ~n.high;
    return {few & n.low & ~n.mid, few & n.mid & ~n.low, few & n.mid & n.low, free & n.high};
  }
  // Whether six in a row of p's lie on it.
  bool six(int p) const {
    Word run = stones[p] & std::rotr(stones[p], 1);
    run &= std::rotr(run, 2);
    return run & std::rotr(run, 2);
  }
};

// The stones on the torus.
struct Grid {
  Line lines[3][64];

  // Puts a stone or takes it back.
  void flip(Id c, int player);
  bool empty(Id c) const {
    const Line& line = lines[0][c >> 6];
    return !((line.stones[0] | line.stones[1]) >> (c & 63) & 1);
  }
};

// The same with a summary.
struct Board : Grid {
  // Lines on which a player has an open window with four or five, three, or two stones.
  struct Summary {
    Word four[2][3]{}, three[2][3]{}, two[2][3]{};
    Word hash = 0;
  };

  void put(Id c, int player);
  // Takes a stone back; `before` is the summary from before it was put.
  void take(Id c, int player, const Summary& before) { flip(c, player), at = before; }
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

  // `player` is to move with `remaining` stones left in the turn and the game is not over.
  Report analyse(int player, int remaining, const Budget& budget);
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
  // A cell that turns a three into a four, and the blocks its fours need on each axis. Lines
  // through one cell share nothing else, so the blocks add up.
  struct Maker {
    Id cell;
    std::uint8_t need[3];
    std::uint8_t total;
    std::uint8_t gain;
    Id block[2];  // the cells that stop them all, while total is one
  };
  // An attack and what stops it: one stone on a cell of the first group and one on a cell of the second. The groups grow from
  // the ends of `answer` towards each other and leave at least one place free.
  struct Attack {
    Id stone[2]{none, none};
    Id answer[6]{none, none, none, none, none, none};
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
  // What a search reads of the board: lines on which the attacker has open windows with four or five, three or two stones, or
  // windows of two that a pair of stones may turn into fours on both sides, and lines on which the defender may have a four.
  struct View {
    Word four[3], three[3], two[3], pair[3], theirs[3];
    Word choice[3];  // lines with two cells of which the defender has only one, as both stop the same fours
    Word hash;
  };
  // What a win relies on. Defending stones that were not there when it was found leave it intact
  // if none is in `cells` and no window of `pairs` holds two of them. If it was found against a
  // defence on trial, the same goes for any turn in place of that one.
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
  Cell real(Id c) const;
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
  int gain(int p, Id c) const;
  void scan(int p, bool gains);
  void forget();
  template <int axis>
  Count most(int player, unsigned line) const;
  bool threat(int p, int stones, Cover& out) const;

  template <class Visit>
  bool forks(int p, Visit&& visit);
  template <class Visit>
  void attacks(int p, Visit&& visit);
  template <class Visit>
  bool forced(int p, int stones, const Cover& threat, Visit&& visit);
  bool alive(int p) const;

  Look look(int p, int stones, std::array<Id, 2>& turn);
  std::uint32_t judge(int p);
  void expand(int p, int stones);
  std::uint32_t visit(int p, int stones, std::uint32_t limit);
  bool prove(int p, int stones, std::uint32_t nodes, int width);
  bool confirm(int p, int stones, Proof& proof);
  bool settle(int p, int stones, std::uint32_t nodes, Proof& proof, int width = 0);

  // Starts a search for p's win. Then puts down an attack with every cell of its answers, and takes the last one back.
  void enter(int p);
  Word hash(const Attack& a, int p) const;
  void make(const Attack& a, int p, Word hash);
  void take(int p, const View& before);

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
  std::int64_t low_[2]{};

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
  std::array<Id, 2> tried_{none, none};  // the defence on trial, already on the board

  // The attacks made on the way to the position on the board. When a win was found, they lead to the turn that ends it.
  static constexpr int deepest = 48;
  Attack path_[deepest + 1];
  int depth_ = 0, length_ = 0;
  std::array<Id, 2> finish_{none, none};
  bool done_ = false;  // that turn makes six

  static constexpr int most_makers = 64;
  Maker maker_[most_makers];
  int makers_ = 0, strong_ = 0;  // strong: those that need two blocks
  bool crowded_ = false;         // whether a line they lie on has six stones
  bool partnered_ = false;       // whether `forks` met an attack with one of them
  std::array<std::uint8_t, 4096> slot_;
};

}  // namespace hexo::threat

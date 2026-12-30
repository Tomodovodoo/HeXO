#pragma once
// Exact threat-space solver for HeXO: six in a row on the hex grid, two stones a turn.
//
// Board   64 windows per word. Stones live on a 64 x 64 torus, one word per grid line and player,
//         next to the bit-sliced stone count of the window starting at each bit. A placement is
//         three carry-save additions; "four or more stones and no opponent" is one AND.
// Solver  Proof-number search over whole turns. An attack counts when its fours need two blocks,
//         which leaves the defender at most four exact answers. Every win is replayed from the
//         board before it is reported, and the replay yields the cells the win depends on: a
//         placement elsewhere cannot stop it.
// Defence Every win of the opponent's is a clause, and a turn that touches none of its cells
//         loses to it. Trying a turn that satisfies all clauses so far either finds a defence or
//         yields the next clause. No turn left means the position is lost.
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

// The windows, named by their first cell, that contain cell `at` of a line.
constexpr Word holding(unsigned at) { return std::rotl(Word{63}, int(at) - 5); }
// The cells of a set of windows.
constexpr Word covered(Word windows) {
  const Word pair = windows | std::rotl(windows, 1);
  return pair | std::rotl(pair, 2) | std::rotl(pair, 4);
}

struct alignas(64) Line {
  // One player's stones, and the windows with none, one, two, three and four or five of them.
  struct Side {
    Word stones = 0;
    Word count[3]{};  // bit i of plane k: bit k of the number of stones in window i

    void put(unsigned at) {
      stones |= Word{1} << at;
      Word carry = holding(at);
      for (Word& plane : count) {
        const Word next = plane & carry;
        plane ^= carry, carry = next;
      }
    }
    void lift(unsigned at) {
      stones &= ~(Word{1} << at);
      Word carry = holding(at);
      for (Word& plane : count) {
        const Word next = ~plane & carry;
        plane ^= carry, carry = next;
      }
    }
    Word none() const { return ~(count[0] | count[1] | count[2]); }
    Word one() const { return count[0] & ~count[1] & ~count[2]; }
    Word two() const { return count[1] & ~count[0] & ~count[2]; }
    Word three() const { return count[1] & count[0] & ~count[2]; }
    Word four() const { return count[2]; }
  };
  Side side[2];

  // The same without a stone of the opponent's.
  Word one(int p) const { return side[p].one() & side[!p].none(); }
  Word two(int p) const { return side[p].two() & side[!p].none(); }
  Word three(int p) const { return side[p].three() & side[!p].none(); }
  Word four(int p) const { return side[p].four() & side[!p].none(); }
};
static_assert(sizeof(Line) == 64);

class Board {
 public:
  // Lines on which a player has an open window with four or five, three, or two stones.
  struct Summary {
    Word four[2][3]{}, three[2][3]{}, two[2][3]{};
    Word hash = 0;
  };

  void put(Id c, int player);
  // Takes stones back, last one first; `before` is the summary from before they were put.
  void take(Id c, int player, const Summary& before) { lift(c, player), at = before; }
  void lift(Id c, int player);  // leaves the summary to the caller

  // An attack of p's together with the answer to it. It refreshes each line of the summary once, and only what a search for
  // p's win reads: not the opponent's threes and twos. Taking the turn back restores all of it.
  struct Turn {
    explicit Turn(const Summary& now) : before(now) {}
    Summary before;
    int size = 0;
    struct {
      Line::Side* side;
      Word was[4];
    } kept[12];
  };
  void put(const Id (&attack)[2], const Id (&answer)[2], int p, Turn& turn);
  void take(const Turn& turn);

  bool empty(Id c) const {
    const Line& line = lines[0][c >> 6];
    return !((line.side[0].stones | line.side[1].stones) >> (c & 63) & 1);
  }
  bool fours(int p) const { return at.four[p][0] | at.four[p][1] | at.four[p][2]; }

  Line lines[3][64];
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
  // 2^bits table entries of 32 bytes. With `most` above that the table doubles as a question fills it, up to 2^most entries,
  // so that a short one stays within the processor's cache. The attacks of open positions take as much memory as the largest
  // table at the most.
  explicit Solver(int bits = 11, int most = 0);

  // The position. Stones may go down in any order and for either player. What the table knows
  // stays useful from one position to the next.
  void clear();
  // Drops what the table knows, so that the next report depends on its position alone. The table starts small again.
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

  // How a game goes on that `winner` wins by fours within `plies` placements: its turns as `attack` finds them with
  // `nodes` each, answered by the defence that holds out longest, up to six in a row. Each position on the way is won
  // within the placements that are left of `plies`. `player` is to move with `remaining` stones and the game is not over.
  // Empty when a turn finds no such win or leaves the defender a stone to spare.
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
  struct Numbers {
    std::uint32_t pn, dn;
  };
  struct Attack {
    Id stone[2];
    Id reply[4][2];
    std::uint8_t replies, seen;  // the first `seen` replies were looked at
    Numbers now;
    Numbers each[4];
  };
  static_assert(sizeof(Attack) == 64);
  struct Entry {
    Word key = 0;
    Numbers now{1, 1};
    Id stone[2]{none, none};
    std::uint32_t work = 0;
    std::uint32_t first = 0;  // its attacks in the pool, while `age` is the pool's
    std::uint16_t count = 0, age = 0;
  };
  static_assert(sizeof(Entry) == 32);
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
  enum class Look : std::uint8_t { quiet, lost, fork, done };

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
  void scan(int p, bool gains);
  void forget();

  template <int want, class Visit>
  bool turns(int p, int stones, const Cover& threat, Visit&& visit);
  template <int want, class Visit>
  bool unforced(int p, Visit&& visit);
  template <int want, class Visit>
  bool forced(int p, int stones, const Cover& threat, Visit&& visit);
  bool threat(int p, int stones, Cover& out) const;

  Look look(int p, int stones, Attack& out);
  Numbers glance(int p);
  void expand(int p, int stones);
  Numbers visit(int p, int stones, Numbers limit, int depth);
  bool prove(int p, int stones, std::uint32_t nodes, int width);
  bool replay(int p, int stones, Proof& proof, int depth);
  bool settle(int p, int stones, std::uint32_t nodes, Proof& proof, int width = 0);

  Word key(int p, int stones) const;
  Entry* bucket(Word key) { return &table_[(key >> shift_) & ~std::size_t{1}]; }
  Entry* find(Word key);
  void store(const Entry& entry);
  void grow();

  Board board_;
  std::vector<Placed> placed_;
  int outside_ = 0;
  Word columns_ = ~Word{0}, rows_ = ~Word{0};
  std::int64_t low_[2]{};

  std::vector<Entry> table_;
  int least_, most_, shift_;       // the table's bits at the start and at the most, and 64 less those it has
  std::size_t stored_ = 0;         // positions that came into the table
  std::vector<Attack> pool_;
  std::size_t room() const { return (std::size_t{1} << most_) / 2; }  // of the pool
  std::uint16_t age_ = 1;
  std::uint32_t spent_ = 0, allowed_ = 0;
  int idle_ = Idle::few;  // how many of those to list
  // Attacks, hashed, that won somewhere, which later positions try first. The set starts afresh once it holds this many.
  static constexpr int remembered = 256;
  Cells won_;
  std::vector<Zone> clauses_;
  std::array<Id, 2> tried_{none, none};  // the defence on trial, already on the board

  static constexpr int most = 64;
  std::array<Maker, most> maker_;
  int makers_ = 0;
  std::array<std::uint8_t, 4096> slot_;
};

}  // namespace hexo::threat

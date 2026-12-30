#include "threat_solver.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <utility>

namespace hexo::threat {
namespace {

// What the search expects, in logarithms of the odds for a win nearby: 256 to a factor of e. A position is the sum of a row
// for each thing in it, bent and weighed by a small network, and an attack that nobody has tried adds a number for each
// thing about it. tools/threat_coach.cpp learns them from searches of played positions.
constexpr int all_kinds = 210, wide = 16, deep = 8;
struct Guesses {
  using Row = std::array<std::int16_t, wide>;
  struct State {
    Row bias, turns[12], danger[8], line[12], maker[all_kinds], builder[all_kinds];
  };
  struct Head {
    std::array<std::int16_t, deep> in[wide];
    std::array<std::int32_t, deep> bias;
    std::array<std::int16_t, deep> out;
    std::int32_t base;
  };
  struct Tried {
    std::int16_t first[all_kinds], second[all_kinds], form[7], help[4];
  };
  // Each for whole turns and for the second half of one.
  State state[2];
  Head reached[2], untried[2];  // the position itself, and its attacks
  Tried attack[2];
};
#ifdef THREAT_COACH
Guesses guesses;  // what tools/threat_coach.cpp has learned so far
#else
constexpr Guesses guesses = {
#include "threat_guesses.inc"
};
#endif

constexpr std::uint32_t infinite = 1u << 30;
constexpr std::int64_t border = 1'000'000'000'000;  // the rules' coordinate limit
constexpr std::uint8_t absent = 0xff;

constexpr Word mix(Word x) {
  x += 0x9e3779b97f4a7c15;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9;
  x = (x ^ (x >> 27)) * 0x94d049bb133111eb;
  return x ^ (x >> 31);
}

constexpr unsigned lane(int axis, Id c) {
  return axis == 0 ? c >> 6 : axis == 1 ? c & 63 : ((c >> 6) + (c & 63)) & 63;
}

constexpr bool aligned(Id a, Id b) {
  return lane(0, a) == lane(0, b) || lane(1, a) == lane(1, b) || lane(2, a) == lane(2, b);
}

// A line seen from one cell: bit 5 is the cell itself, bits 0-10 its neighbours within five.
// Read as windows, bits 0-5 are the six windows that contain the cell.
constexpr unsigned centre = 1u << 5, view = 0x7ff, six = 63;
constexpr unsigned near(Word w, unsigned at) { return unsigned(std::rotr(w, int(at) - 5)); }
// Which of those six windows also contain neighbour k.
constexpr std::array<unsigned, 11> with = [] {
  std::array<unsigned, 11> out{};
  for (int k = 0; k < 11; ++k)
    for (int s = 0; s < 6; ++s)
      if (s <= k && k <= s + 5) out[k] |= 1u << s;
  return out;
}();
constexpr unsigned spread(unsigned windows) {
  const unsigned pair = windows | windows << 1;
  return pair | pair << 2 | pair << 4;
}
// The empty cells that all of these windows share, besides the centre. Windows are intervals, so
// the first and the last decide. Without such a cell the windows need two blocks, and two always
// suffice: each window has a gap, hence the free cell nearest to the centre on that gap's side.
constexpr unsigned shared(unsigned windows, unsigned own) {
  const unsigned first = std::countr_zero(windows), last = std::bit_width(windows) - 1;
  return ((64u << first) - (1u << last)) & ~own & ~centre;
}

// Whether a pair of stones may make fours on both sides, for which it has to join windows of two at least two cells apart.
constexpr bool wide_apart(Word two) { return two & (std::rotr(two, 2) | std::rotr(two, 3) | std::rotr(two, 4)); }

// The empty cells from `first` to `last`, if any.
constexpr Word empties(unsigned first, unsigned last, Word own) {
  return first > last ? 0 : ((Word{2} << last) - (Word{1} << first)) & ~own;
}
// The cells that stop the fours which stones at a and b make on one line, in two groups. False if one cell stops them all, or
// if two do not.
template <int axis, class Attack>
bool along(unsigned line, const Track& track, int p, unsigned a, unsigned b, Attack& out) {
  if (((b - a) & 63) > 32) std::swap(a, b);
  const unsigned from = a - 5;  // where the cells and windows are counted from
  const Word windows = std::rotr((track.three(p) & (holding(a) | holding(b))) | (track.two(p) & holding(a) & holding(b)), int(from & 63));
  if (!windows) return false;
  const Word own = std::rotr(track.stones[p] | Word{1} << (a & 63) | Word{1} << (b & 63), int(from & 63));
  const unsigned first = std::countr_zero(windows), last = std::bit_width(windows) - 1;
  if (empties(last, first + 5, own)) return false;
  // A gap of the first window stops all that start no later than itself, and a gap of the last one has to stop the rest. The
  // further on the first gap, the more choice there is for the other.
  Id* front = out.answer;
  Word tails = 0;
  for (Word heads = empties(first, first + 5, own); heads; heads &= heads - 1) {
    const unsigned head = std::countr_zero(heads), next = head + 1 + std::countr_zero(windows >> (head + 1));
    if (const Word rest = empties(last, next + 5, own)) *front++ = cell<axis>(line, from + head), tails = rest;
  }
  for (Id* back = out.answer + 5; tails; tails &= tails - 1) *back-- = cell<axis>(line, from + std::countr_zero(tails));
  return front != out.answer;
}

template <int axis>
void gaps(unsigned line, Word own, Word windows, Fours& out) {
  for (; windows; windows &= windows - 1) {
    const unsigned s = std::countr_zero(windows);
    const unsigned hole = ~unsigned(std::rotr(own, int(s))) & six;
    out.add({cell<axis>(line, s + std::countr_zero(hole)), cell<axis>(line, s + std::bit_width(hole) - 1)});
  }
}

}  // namespace

void Board::renew(int axis, unsigned line) {
  Track& now = lines[axis][line];
  now.renew();
  const auto mark = [line](Word& set, Word windows) { set = (set & ~(Word{1} << line)) | Word(windows != 0) << line; };
  for (int p = 0; p < 2; ++p) mark(at.four[p][axis], now.four(p)), mark(at.three[p][axis], now.three(p)), mark(at.two[p][axis], now.two(p));
}

void Board::put(Id c, int p) {
  flip(c, p);
  for (int axis = 0; axis < 3; ++axis) renew(axis, lane(axis, c));
  at.hash ^= mix(Word(c) << 1 | Word(p));
}

void Board::take(Id c, int p, const Summary& before) {
  flip(c, p);
  for (int axis = 0; axis < 3; ++axis) renew(axis, lane(axis, c));
  at = before;
}

Cover cover(std::span<const Four> fours) {
  Cover out;
  if (fours.empty()) return out;
  const Id head[2] = {fours[0].x, fours[0].y};
  for (int i = 0; i < (head[0] == head[1] ? 1 : 2); ++i) {
    const Id c = head[i];
    Id x = none, y = none;  // the cells that hit every four c misses
    bool missed = false;
    for (const Four f : fours) {
      if (f.x == c || f.y == c) continue;
      if (!missed) {
        x = f.x, y = f.x == f.y ? none : f.y, missed = true;
        continue;
      }
      if (x != f.x && x != f.y) x = none;
      if (y != f.x && y != f.y) y = none;
      if (x == none && y == none) break;
    }
    if (!missed) {
      out.single[out.singles++] = c;
      continue;
    }
    for (const Id d : {x, y})
      if (d != none && !(i && d == head[0])) out.pair[out.pairs][0] = c, out.pair[out.pairs++][1] = d;
  }
  // Only the second head can have joined a pair before it proved to be enough alone.
  if (out.singles == 1 && out.single[0] == head[1])
    for (int i = out.pairs; i-- > 0;)
      if (out.pair[i][1] == head[1]) {
        --out.pairs;
        out.pair[i][0] = out.pair[out.pairs][0], out.pair[i][1] = out.pair[out.pairs][1];
      }
  out.number = out.singles ? 1 : out.pairs ? 2 : 3;
  return out;
}

// ---------------------------------------------------------------------------------------------
// Clauses

namespace {
// The places on the torus of the numbers that are among the `n` from `a` on and the `m` from `b` on, 64 at the most.
constexpr Word common(std::int64_t a, int n, std::int64_t b, int m) {
  const std::int64_t first = std::max(a, b), size = std::min(a + n, b + m) - first;
  return size > 0 ? std::rotl(~Word{0} >> (64 - size), int(first & 63)) : 0;
}
}  // namespace

bool Clause::add(Cell c) {
  if (!covers(c)) return false;
  const Word row = Word{1} << (c.r & 63);
  const auto at = parts_.begin() + std::popcount(lines_[0] & (row - 1));
  const Word place = Word{1} << (c.q & 63);
  if (lines_[0] & row) *at |= place;
  else parts_.insert(at, place), lines_[0] |= row;
  return true;
}

bool Clause::within(const Clause& o) const {
  for (int k = 0; k < 4; ++k)
    if (lines_[k] & ~o.lines_[k]) return false;
  if (!(low_ == o.low_) && !lies(common(low_.q, 64, o.low_.q, 64), common(low_.r, 64, o.low_.r, 64))) return false;
  const Word* bits = parts_.data();
  for (int k = 0; k < 4; ++k)
    for (Word left = lines_[k]; left; left &= left - 1)
      if (*bits++ & ~o.part(k, std::countr_zero(left))) return false;
  return true;
}

bool Clause::lies(Word columns, Word rows) const {
  Word back = 0;  // the rows the other way round
  for (Word left = rows; left; left &= left - 1) back |= Word{1} << (-std::countr_zero(left) & 63);
  const Word* bits = parts_.data();
  for (Word left = lines_[0]; left; left &= left - 1)
    if (*bits++ & ~columns) return false;
  return !(lines_[0] & ~rows) && !axes([&]<int axis>() {
    for (Word left = lines_[axis + 1]; left; left &= left - 1) {
      const int i = std::countr_zero(left);
      const Word places = axis == 0 ? (rows >> i & 1 ? columns : 0) : axis == 1 ? (columns >> i & 1 ? rows : 0) : columns & std::rotl(back, i);
      if (covered(*bits++) & ~places) return true;
    }
    return false;
  });
}

// ---------------------------------------------------------------------------------------------
// Position

Solver::Solver(int bits, int most) : least_(bits), most_(std::max(bits, most)) {
  clear_table();
  slot_.fill(absent);
}

void Solver::clear() {
  board_ = {};
  placed_.clear();
  outside_ = 0;
}

void Solver::clear_table() {
  table_.assign(std::size_t{1} << least_, {});
  shift_ = 64 - least_, stored_ = 0;
  pool_.clear(), value_.clear();
  won_ = {};
}

// Centres the 59 usable rows and columns on the stones.
void Solver::frame() {
  const Word band = (Word{1} << (reach + 1)) - 1;
  const std::int64_t box[4] = {0, 0, 0, 0};
  const std::int64_t* b = placed_.empty() ? box : placed_.back().box;
  low_ = {b[0] - (reach - (b[1] - b[0])) / 2, b[2] - (reach - (b[3] - b[2])) / 2};
  columns_ = std::rotl(band, int(low_.q & 63));
  rows_ = std::rotl(band, int(low_.r & 63));
}

void Solver::play(Cell c, int player) {
  Placed p{c, player, false, {c.q, c.q, c.r, c.r}, board_.at};
  if (!placed_.empty()) {
    const auto& b = placed_.back().box;
    p.box[0] = std::min(p.box[0], b[0]), p.box[1] = std::max(p.box[1], b[1]);
    p.box[2] = std::min(p.box[2], b[2]), p.box[3] = std::max(p.box[3], b[3]);
  }
  p.down = p.box[1] - p.box[0] <= reach && p.box[3] - p.box[2] <= reach && p.box[0] >= reach - border &&
           p.box[1] <= border - reach && p.box[2] >= reach - border && p.box[3] <= border - reach &&
           !outside_ && board_.empty(torus(c));
  if (p.down) board_.put(torus(c), player);
  else ++outside_;
  placed_.push_back(p);
}

void Solver::undo() {
  const Placed p = placed_.back();
  placed_.pop_back();
  if (p.down) board_.take(torus(p.cell), p.player, p.before);
  else --outside_;
}

// ---------------------------------------------------------------------------------------------
// Static analysis

void Solver::list(int p, Fours& out) const {
  axes([&]<int axis>() {
    for (Word lines = board_.at.four[p][axis]; lines; lines &= lines - 1) {
      const unsigned i = std::countr_zero(lines);
      const Track& line = board_.lines[axis][i];
      gaps<axis>(i, line.stones[p], line.four(p), out);
    }
    return false;
  });
}

// The fours p would have after adding a and b, without touching the board.
void Solver::after(int p, Id a, Id b, Fours& out) const {
  axes([&]<int axis>() {
    const Spot sa = spot<axis>(a), sb = spot<axis>(b == none ? a : b);
    const Word through = Word{1} << sa.line | Word{1} << sb.line, both = sa.line == sb.line ? view_.two[axis] : 0;
    for (Word lines = view_.four[axis] | (through & (view_.three[axis] | both)); lines; lines &= lines - 1) {
      const unsigned i = std::countr_zero(lines);
      const Track& line = board_.lines[axis][i];
      const Word x = i == sa.line ? holding(sa.at) : 0, y = b != none && i == sb.line ? holding(sb.at) : 0;
      const Word own = line.stones[p] | (x ? Word{1} << sa.at : 0) | (y ? Word{1} << sb.at : 0);
      const Word four = view_.four[axis] >> i & 1 ? line.four(p) : 0;
      gaps<axis>(i, own, four | (line.three(p) & (x | y)) | (line.two(p) & x & y), out);
    }
    return false;
  });
}

// What an attack leaves behind: the open windows with `own` stones that a stone joins on the axes where it makes no
// four. They become threes (own == 2) or twos (own == 1).
template <int own>
int Solver::potential(int p, Id c) const {
  int gain = 0;
  axes([&]<int axis>() {
    const Spot s = spot<axis>(c);
    const Track& line = board_.lines[axis][s.line];
    gain += near(line.three(p), s.at) & six ? 0 : std::popcount(near(own == 2 ? line.two(p) : line.one(p), s.at) & six);
    return false;
  });
  return gain;
}

void Solver::scan(int p) {
  for (int i = 0; i < makers_; ++i) slot_[maker_[i].cell] = absent;
  makers_ = strong_ = 0, crowded_ = partnered_ = false;
  axes([&]<int axis>() {
    for (Word lines = view_.three[axis]; lines; lines &= lines - 1) {
      const unsigned i = std::countr_zero(lines);
      const Track& line = board_.lines[axis][i];
      const Word three = line.three(p);
      crowded_ |= std::popcount(line.stones[p]) >= 6;
      for (Word cells = covered(three) & ~line.stones[p]; cells; cells &= cells - 1) {
        const unsigned at = std::countr_zero(cells);
        const Id c = cell<axis>(i, at);
        const unsigned block = shared(near(three, at) & six, near(line.stones[p], at));
        const std::uint8_t need = block ? 1 : 2;
        std::uint8_t& slot = slot_[c];
        if (slot == absent) {
          if (makers_ == most_makers) continue;
          slot = std::uint8_t(makers_);
          maker_[makers_] = {c, {0, 0, 0}, need, {cell<axis>(i, at - 5 + std::countr_zero(block)), cell<axis>(i, at - 5 + std::bit_width(block) - 1)}, {}};
          maker_[makers_++].need[axis] = need, strong_ += need > 1;
        } else {
          Maker& m = maker_[slot];
          strong_ += m.total == 1, m.need[axis] = need, m.total += need;
        }
      }
    }
    return false;
  });
}

namespace {
// The six windows through a cell on one axis, by how many of them have three, two, one or none of the attacker's stones.
constexpr auto kind_of = [] {
  std::array<std::uint8_t, 7 * 7 * 7 * 7> out{};
  int n = 0;
  for (int a = 0; a < 7; ++a)
    for (int b = 0; a + b < 7; ++b)
      for (int c = 0; a + b + c < 7; ++c)
        for (int d = 0; a + b + c + d < 7; ++d) out[std::size_t(((a * 7 + b) * 7 + c) * 7 + d)] = std::uint8_t(n++);
  return out;
}();
}  // namespace

Solver::Kinds Solver::kinds(int p, Id c) const {
  Kinds out;
  axes([&]<int axis>() {
    const Spot s = spot<axis>(c);
    const Track& line = board_.lines[axis][s.line];
    const auto n = [&](Word windows) { return std::popcount(near(windows, s.at) & six); };
    out[axis] = kind_of[std::size_t(((n(line.three(p)) * 7 + n(line.two(p))) * 7 + n(line.one(p))) * 7 + n(line.none(p)))];
    return false;
  });
  return out;
}

// Names what there is in the position on the board: turns made, lines on which the defender threatens a four, lines with twos,
// makers, and cells that would join twos on two axes or three. Of cells no more than `seen` each count.
template <class See>
void Solver::describe(int p, See&& see) const {
  constexpr int seen = 24;
  see.turns(int(std::min(view_.turns, Word{11})));
  see.danger(std::min(std::popcount(view_.danger[0]) + std::popcount(view_.danger[1]) + std::popcount(view_.danger[2]), 7));
  for (int i = 0; i < makers_ && i < seen; ++i) see.maker(maker_[i].kinds);
  axes([&]<int axis>() {
    for (Word lines = view_.two[axis]; lines; lines &= lines - 1) {
      const unsigned i = std::countr_zero(lines);
      see.line((std::min(std::popcount(board_.lines[axis][i].two(p)), 6) - 1) * 2 + int(wide_apart(board_.lines[axis][i].two(p))));
    }
    return false;
  });
  // Rows are lines of the first axis. The others cross each row once.
  int builders = 0;
  const auto joins = [&]<int axis>(Id c) {
    const Spot s = spot<axis>(c);
    return (near(board_.lines[axis][s.line].two(p), s.at) & six) != 0;
  };
  const auto add = [&](Id c) {
    if (slot_[c] == absent && builders < seen) ++builders, see.builder(kinds(p, c));
  };
  for (Word lines = view_.two[0]; lines; lines &= lines - 1) {
    const unsigned r = std::countr_zero(lines);
    const Word cells = covered(board_.lines[0][r].two(p)) & ~board_.lines[0][r].stones[p];
    for (Word left = cells & (view_.two[1] | std::rotr(view_.two[2], int(r))); left; left &= left - 1) {
      const Id c = cell<0>(r, std::countr_zero(left));
      if (joins.template operator()<1>(c) || joins.template operator()<2>(c)) add(c);
    }
  }
  for (Word lines = view_.two[1]; lines; lines &= lines - 1) {
    const unsigned q = std::countr_zero(lines);
    const Word cells = covered(board_.lines[1][q].two(p)) & ~board_.lines[1][q].stones[p];
    for (Word left = cells & std::rotr(view_.two[2], int(q)); left; left &= left - 1) {
      const Id c = cell<1>(q, std::countr_zero(left));
      if (joins.template operator()<2>(c) && !joins.template operator()<0>(c)) add(c);
    }
  }
}

// The sum of the rows for the position on the board.
void Solver::weigh(int p) {
  struct {
    const Guesses::State& of;
    alignas(32) std::array<std::int16_t, wide> sum;
    void row(const Guesses::Row& r) {
      for (std::size_t i = 0; i < wide; ++i) sum[i] = std::int16_t(sum[i] + r[i]);
    }
    void cell(const Guesses::Row* rows, const Kinds& k) {
      const Guesses::Row &a = rows[k[0]], &b = rows[k[1]], &c = rows[k[2]];
      for (std::size_t i = 0; i < wide; ++i) sum[i] = std::int16_t(sum[i] + std::max(std::int16_t(a[i] + b[i] + c[i]), std::int16_t{0}));
    }
    void turns(int n) { row(of.turns[n]); }
    void danger(int n) { row(of.danger[n]); }
    void line(int n) { row(of.line[n]); }
    void maker(const Kinds& k) { cell(of.maker, k); }
    void builder(const Kinds& k) { cell(of.builder, k); }
  } see{guesses.state[view_.first != none], {}};
  see.sum = see.of.bias;
  for (int i = 0; i < makers_; ++i) maker_[i].kinds = kinds(p, maker_[i].cell);
  describe(p, see);
  sum_ = see.sum;
  weighed_ = view_.hash;
}

namespace {
int judged(const Guesses::Head& head, const Guesses::Row& sum) {
  std::int32_t mid[deep];
  std::copy(head.bias.begin(), head.bias.end(), mid);
  for (std::size_t i = 0; i < wide; ++i) {
    const std::int16_t x = std::max(sum[i], std::int16_t{0});
    for (std::size_t j = 0; j < deep; ++j) mid[j] += std::int32_t(x) * head.in[i][j];
  }
  std::int32_t out = head.base;
  for (std::size_t j = 0; j < deep; ++j) out += (std::max(mid[j], 0) >> 8) * head.out[j];
  return out >> 8;
}
// How far from a win a position seems: the less, the better, and 128 to a factor of e.
std::uint32_t distance(int odds) { return std::uint32_t(std::clamp(2048 - odds / 2, 2, 8192)); }
}  // namespace

Solver::Marks Solver::marks(int p, const Attack& a) const {
  const auto of = [&](Id c) { return slot_[c] == absent ? kinds(p, c) : maker_[slot_[c]].kinds; };
  Marks out{of(a.stone[0]), {}, a.stone[1] != none, 0};
  if (out.two) out.second = of(a.stone[1]);
  a.each([&](Id c) {
    axes([&]<int axis>() {
      const Spot s = spot<axis>(c);
      out.help += (near(board_.lines[axis][s.line].three(!p), s.at) & six) != 0;
      return false;
    });
  });
  out.help = std::min(out.help, 3);
  return out;
}

// What an attack adds to the odds of its position.
int Solver::promise(int p, const Attack& a, Form form) const {
  const Guesses::Tried& of = guesses.attack[view_.first != none];
  const Marks m = marks(p, a);
  int out = of.form[form] + of.help[m.help];
  for (const auto k : m.first) out += of.first[k];
  if (m.two)
    for (const auto k : m.second) out += of.second[k];
  return out;
}

// How many stones a player can have in each window of a line who has had to choose one cell of either group whenever it
// answered an attack, and with `tried` one of the turns on trial besides.
template <int axis>
Count Solver::most(int player, unsigned line, bool tried) const {
  const Word trial = tried_[axis][line];
  Word sure = board_.lines[axis][line].stones[player] & ~trial, groups[2 * deepest];
  int size = 0;
  for (int i = view_.choice[axis] >> line & 1 ? 0 : depth_; i < depth_; ++i) {
    Word windows = 0;
    const auto add = [&](Id c) {
      if (const Spot s = spot<axis>(c); s.line == line) sure &= ~(Word{1} << s.at), windows |= holding(s.at);
    };
    path_[i].first(add);
    if (windows) groups[size++] = windows, windows = 0;
    path_[i].second(add);
    if (windows) groups[size++] = windows;
  }
  Count out = count(sure);
  while (size) out.up(groups[--size]);
  if (tried && trial) {
    const Count n = count(trial);
    out.up(n.low | n.mid | n.high);
    if (turn_ > 1) out.up(n.mid | n.high);
  }
  return out;
}

// What p must answer first: every four the defender may have. False when p cannot.
bool Solver::threat(int p, int stones, Cover& out) const {
  out = {};
  if (!(view_.theirs[0] | view_.theirs[1] | view_.theirs[2])) return true;
  Fours fours;
  if (axes([&]<int axis>() {
        for (Word lines = view_.theirs[axis]; lines; lines &= lines - 1) {
          const unsigned i = std::countr_zero(lines);
          const Line& line = board_.lines[axis][i];
          const Word four = most<axis>(!p, i, true).high & ~meeting(line.stones[p]);
          for (Word left = four; left; left &= left - 1)  // nothing stops one whose cells were all given to the defender
            if (!(~unsigned(std::rotr(line.stones[!p], std::countr_zero(left))) & six)) return true;
          gaps<axis>(i, line.stones[!p], four, fours);
        }
        return false;
      }))
    return false;
  if (fours.full()) return false;
  // A gap past the frame can stand for two cells at once.
  for (const Four f : fours.all())
    if (!inside(f.x) || !inside(f.y)) return false;
  out = cover(fours.all());
  return out.number <= stones;
}

// Calls visit(a, b) for turns of two stones after which p's fours need three blocks, until it returns true. p has no four
// and none to answer. The search is complete. It also notes whether a maker has a partner for an attack on another line.
template <class Visit>
bool Solver::forks(int p, Visit&& visit) {
  const auto test = [&](Id a, Id b) {
    Fours fours;
    after(p, a, b, fours);
    return cover(fours.all()).number > 2 && visit(a, b);
  };
  for (int i = 0; i < makers_; ++i) {
    const Maker& a = maker_[i];
    if (a.total > 2) {  // enough alone; any gap serves as the partner
      Fours fours;
      after(p, a.cell, none, fours);
      if (test(a.cell, fours.at[0].x)) return true;
    }
    // A second stone in a window of two through this one. All fours on that line then hold a, so they need two blocks at
    // the most, and a's other lines have to need some.
    if (axes([&]<int axis>() {
          const int rest = a.total - a.need[axis];
          const Spot s = spot<axis>(a.cell);
          if (!rest || !(view_.two[axis] >> s.line & 1)) return false;
          const Track& line = board_.lines[axis][s.line];
          const unsigned two = near(line.two(p), s.at) & six, three = near(line.three(p), s.at) & six, own = near(line.stones[p], s.at);
          for (unsigned left = spread(two) & ~own & ~centre; left; left &= left - 1) {
            const unsigned k = std::countr_zero(left);
            const Id b = cell<axis>(s.line, s.at + k - 5);
            partnered_ = true;
            if (slot_[b] != absent ? test(a.cell, b) : rest + (shared(three | (two & with[k]), own | 1u << k) ? 1 : 2) > 2 && visit(a.cell, b))
              return true;
          }
          return false;
        }))
      return true;
  }
  if (!strong_ && !crowded_) return false;
  for (int i = 0; i < makers_; ++i)
    for (int j = i + 1; j < makers_; ++j) {
      const Maker& a = maker_[i];
      const Maker& b = maker_[j];
      // Three disjoint gaps on one line take two separate fours around the middle one, and so six stones.
      const bool line = a.total + b.total < 3 || axes([&]<int axis>() {
        return a.need[axis] == a.total && b.need[axis] == b.total && spot<axis>(a.cell).line == spot<axis>(b.cell).line;
      });
      if ((!line || axes([&]<int axis>() {
            const Spot s = spot<axis>(a.cell);
            return a.need[axis] && b.need[axis] && s.line == spot<axis>(b.cell).line &&
                   std::popcount(board_.lines[axis][s.line].stones[p]) >= 6;
          })) && test(a.cell, b.cell))
        return true;
    }
  return false;
}

// Whether p, who has no fork, no four and none to answer, has an attack at all. Asked after `forks`.
bool Solver::alive(int p) const {
  if (partnered_ || strong_ || axes([&]<int axis>() {
        for (Word lines = view_.two[axis]; lines; lines &= lines - 1)
          if (wide_apart(board_.lines[axis][std::countr_zero(lines)].two(p))) return true;
        return false;
      }))
    return true;
  for (int i = 0; i < makers_; ++i)
    for (int j = i + 1; j < makers_; ++j) {
      const Maker& a = maker_[i];
      const Maker& b = maker_[j];
      bool one = false;
      if (axes([&]<int axis>() {
            const Spot s = spot<axis>(a.cell), t = spot<axis>(b.cell);
            if (!a.need[axis] || !b.need[axis] || s.line != t.line) return false;
            one = true;
            Attack out;
            return along<axis>(s.line, board_.lines[axis][s.line], p, s.at, t.at, out);
          }) || !one)
        return true;
    }
  return false;
}

// Calls visit(attack) for every stone that makes fours which one block stops.
template <class Visit>
void Solver::halves(Visit&& visit) const {
  for (int i = 0; i < makers_; ++i)
    if (const Maker& m = maker_[i]; m.total == 1) visit(Attack{{m.cell, none}, {m.block[0], m.block[0] == m.block[1] ? none : m.block[1], none, none, none, none}});
}

// Calls visit(attack, form) for the turns of two stones after which p's fours need two blocks and which are not made of two
// halves: both stones on one line, or one that needs two blocks by itself. p has no fork, no four and none to answer. The list
// is complete but for the free partners of such a stone.
template <class Visit>
void Solver::attacks(int p, Visit&& visit) {
  const auto test = [&](Id a, Id b) {
    Fours fours;
    after(p, a, b, fours);
    const Cover c = cover(fours.all());
    Attack out{{a, b}};
    if (c.number == 2 && out.answers(c)) visit(out, loose);
  };

  // A maker and a second stone on the line of its fours that only together finish a four: b lies in a window of two through a.
  for (int i = 0; i < makers_; ++i) {
    const Maker& a = maker_[i];
    axes([&]<int axis>() {
      if (a.total != a.need[axis]) return false;
      const Spot s = spot<axis>(a.cell);
      const Track& line = board_.lines[axis][s.line];
      const unsigned two = near(line.two(p), s.at) & six, own = near(line.stones[p], s.at);
      for (unsigned left = spread(two) & ~own & ~centre; left; left &= left - 1) {
        const unsigned k = std::countr_zero(left);
        const Id b = cell<axis>(s.line, s.at + k - 5);
        if (slot_[b] != absent) continue;
        Attack out{{a.cell, b}};
        if (along<axis>(s.line, line, p, s.at, s.at + k - 5, out)) visit(out, mixed);
      }
      return true;
    });
  }

  // Two makers of fours on the same line.
  for (int i = 0; i < makers_; ++i)
    for (int j = i + 1; j < makers_; ++j) {
      const Maker& a = maker_[i];
      const Maker& b = maker_[j];
      axes([&]<int axis>() {
        const Spot s = spot<axis>(a.cell), t = spot<axis>(b.cell);
        if (a.need[axis] != a.total || b.need[axis] != b.total || s.line != t.line) return false;
        Attack out{{a.cell, b.cell}};
        if (along<axis>(s.line, board_.lines[axis][s.line], p, s.at, t.at, out)) visit(out, twin);
        return true;
      });
    }

  // Neither stone makes a four alone. Every new four then holds both, so nothing may be left open between them, and both
  // sides need a window of their own.
  axes([&]<int axis>() {
    for (Word lines = view_.two[axis]; lines; lines &= lines - 1) {
      const unsigned i = std::countr_zero(lines);
      const Track& line = board_.lines[axis][i];
      if (!wide_apart(line.two(p))) continue;
      for (Word left = covered(line.two(p)) & ~line.stones[p]; left; left &= left - 1) {
        const unsigned at = std::countr_zero(left);
        const unsigned k = 6 + std::countr_one(std::rotr(line.stones[p], int(at) + 1));
        if (k > 10) continue;
        const unsigned windows = near(line.two(p), at) & six & with[k];
        if (!windows || shared(windows, near(line.stones[p], at) | 1u << k)) continue;
        const Id a = cell<axis>(i, at), b = cell<axis>(i, at + k - 5);
        if (slot_[a] != absent || slot_[b] != absent) continue;
        Attack out{{a, b}};
        if (along<axis>(i, line, p, at, at + k - 5, out)) visit(out, pair);
      }
    }
    return false;
  });

  // A stone that needs two blocks by itself leaves the other one free.
  if (!strong_) return;
  Idle idle;
  develop(p, idle);
  for (int i = 0; i < makers_; ++i)
    if (maker_[i].total == 2)
      for (int k = 0; k < idle.size; ++k) test(maker_[i].cell, idle.at[k].second);
}

// Where a stone the fours do not need does most: the cells that open the most new threes, and after those the ones
// that open the most new twos. A lone open three wins with such a stone and not without.
void Solver::develop(int p, Idle& out) const {
  Cells seen;
  const auto add = [&]<int own>() {
    const int first = out.size;
    axes([&]<int axis>() {
      for (Word lines = own == 2 ? view_.two[axis] : ~Word{0}; lines; lines &= lines - 1) {
        const unsigned i = std::countr_zero(lines);
        const Track& line = board_.lines[axis][i];
        for (Word left = covered(own == 2 ? line.two(p) : line.one(p)) & ~line.stones[p]; left; left &= left - 1) {
          const Id c = cell<axis>(i, std::countr_zero(left));
          if (slot_[c] != absent || seen.has(c)) continue;
          seen.add(c);
          std::pair<int, Id> now{potential<own>(p, c), c};
          for (int k = first; k < out.size; ++k)
            if (now.first > out.at[k].first) std::swap(now, out.at[k]);
          if (out.size < idle_) out.at[out.size++] = now;
        }
      }
      return false;
    });
  };
  add.template operator()<2>();
  if (out.size < idle_) add.template operator()<1>();
}

// One stone left, or fours of the defender's to answer: calls visit(a, b, cover) for the turns after which p's fours need two
// blocks or more, until it returns true. Few turns can do that, and each is tested in full.
template <class Visit>
bool Solver::forced(int p, int stones, const Cover& threat, Visit&& visit) {
  const auto need = [&](Id a, Id b) {
    Fours fours;
    after(p, a, b, fours);
    return cover(fours.all());
  };
  const auto test = [&](Id a, Id b) {
    const Cover c = need(a, b);
    return c.number > 1 && visit(a, b, c);
  };
  const auto free = [&](Id a, const Cells& tried) {  // for when the rest is enough
    Idle idle;
    develop(p, idle);
    for (int k = 0; k < idle.size; ++k)
      if (const Id b = idle.at[k].second; !tried.has(b) && (a == none ? test(b, none) : test(a, b))) return true;
    return false;
  };
  if (stones == 1) {
    if (threat.number) {
      for (int i = 0; i < threat.singles; ++i)
        if (test(threat.single[i], none)) return true;
      return false;
    }
    Cells tried;
    Fours open;
    list(p, open);
    for (const Four f : open.all())
      for (const Id c : {f.x, f.y})
        if (!tried.has(c)) {
          tried.add(c);
          if (test(c, none)) return true;
        }
    for (int i = 0; i < makers_; ++i)
      if ((maker_[i].total > 1 || open.size) && !tried.has(maker_[i].cell) && test(maker_[i].cell, none)) return true;
    return cover(open.all()).number > 1 && free(none, tried);  // the first stone has done it already
  }
  for (int i = 0; i < threat.pairs; ++i)
    if (test(threat.pair[i][0], threat.pair[i][1])) return true;
  for (int i = 0; i < threat.singles; ++i) {
    const Id a = threat.single[i];
    const int alone = slot_[a] == absent ? 0 : maker_[slot_[a]].total;
    Cells tried;
    tried.add(a);
    for (int j = 0; j < makers_; ++j)
      if (const Maker& b = maker_[j]; !tried.has(b.cell)) {
        tried.add(b.cell);
        if ((alone + b.total > 1 || aligned(a, b.cell)) && test(a, b.cell)) return true;
      }
    if (axes([&]<int axis>() {
          const Spot s = spot<axis>(a);
          if (!(view_.two[axis] >> s.line & 1)) return false;
          const Track& line = board_.lines[axis][s.line];
          for (unsigned left = spread(near(line.two(p), s.at) & six) & ~near(line.stones[p], s.at) & view; left; left &= left - 1) {
            const Id b = cell<axis>(s.line, s.at + std::countr_zero(left) - 5);
            if (tried.has(b)) continue;
            tried.add(b);
            if (test(a, b)) return true;
          }
          return false;
        }))
      return true;
    if (need(a, none).number > 1 && free(a, tried)) return true;
  }
  return false;
}

// ---------------------------------------------------------------------------------------------
// Search

constexpr Id trace(const Id* stone) { return Id((stone[0] ^ stone[1]) * 0x9e5u + stone[0] + stone[1]) & 4095; }

// That no attack is left is a verdict on the list of free stones too, so each length has entries of its own.
Word Solver::salt(int p, int stones) const { return mix(Word(age_) << 32 | Word(idle_) << 8 | Word(p) << 1 | Word(stones - 1)); }

Solver::Entry* Solver::find(Word key) {
  Entry* pair = bucket(key);
  return pair[0].key == key ? pair : pair[1].key == key ? pair + 1 : nullptr;
}

// Twice the table. The two entries of a bucket go to the two that take its place, from the last bucket to the first.
void Solver::grow() {
  std::size_t at = table_.size();
  table_.resize(2 * at), --shift_;
  while (at) {
    at -= 2;
    const Entry pair[2] = {table_[at], table_[at + 1]};
    std::fill_n(&table_[2 * at], 4, Entry{});
    for (const Entry& e : pair)
      if (Entry* into = bucket(e.key); e.work) into[into->work != 0] = e;
  }
}

// Two entries to a bucket: the one that took more work, and the latest other.
void Solver::store(const Entry& entry) {
  Entry* into = find(entry.key);
  if (!into) {
    if (++stored_ > table_.size() / 2 && shift_ > 64 - most_) grow();
    Entry* pair = bucket(entry.key);
    if (pair[0].age != age_ || entry.work >= pair[0].work) pair[1] = pair[0], into = pair;
    else pair[0].work -= pair[0].work / 8, into = pair + 1;
  }
  *into = entry;
}

// Every pair has a cell in either group. A cover names the partners of one cell after those of another, so these two are a
// group, unless one of them is a partner of the other. Then the pairs form a chain, and the ends of each go to different groups.
bool Solver::Attack::answers(const Cover& cover) {
  int front = 0, back = 0;
  const auto add = [&](Id* group, int step, int& size, Id c) {
    for (int i = 0; i < size; ++i)
      if (group[i * step] == c) return true;
    return front + back < 5 && (group[size++ * step] = c, true);
  };
  const auto& pair = cover.pair;
  const Id one = pair[0][0], two = pair[cover.pairs - 1][0];
  bool turned = false;  // whether the other cell is a partner of the first
  for (int i = 0; i < cover.pairs; ++i) turned |= pair[i][0] == one && pair[i][1] == two;
  for (int i = 0; i < cover.pairs; ++i) {
    const bool swap = turned && pair[i][0] == two;
    if (!add(answer, 1, front, pair[i][swap]) || !add(answer + 5, -1, back, pair[i][!swap])) return false;
  }
  for (const Id* c = answer; *c != none; ++c)
    for (const Id* d = answer + 5; *d != none; --d)
      if (*c == *d) return false;  // a ring of three
  return true;
}

void Solver::enter(int p) {
  depth_ = 0;
  view_.hash = board_.at.hash, view_.kept = 0, view_.first = none, view_.turns = 0;
  weighed_ = ~view_.hash;
  for (int axis = 0; axis < 3; ++axis) {
    view_.four[axis] = board_.at.four[p][axis], view_.three[axis] = board_.at.three[p][axis], view_.two[axis] = board_.at.two[p][axis];
    view_.theirs[axis] = board_.at.four[!p][axis], view_.danger[axis] = board_.at.three[!p][axis], view_.choice[axis] = 0;
  }
}

Word Solver::hash(const Attack& a, int p) const {
  Word out = view_.hash;
  for (const Id c : a.stone)
    if (c != none) out ^= mix(Word(c) << 1 | Word(p));
  a.each([&](Id c) { out ^= mix(Word(c) << 1 | Word(!p)); });
  return out;
}

// Neither player has a four left from before the turn: the attack stops the defender's, and the answers stop the attacker's.
// What half an attack is answered with goes down at once too, but the defender's fours do not count before the turn is over.
void Solver::make(const Attack& a, int p, Word hash) {
  const bool second = view_.first != none;
  path_[depth_++] = a;
  view_.hash = hash, view_.first = a.half() && !second ? a.stone[0] : none, view_.turns += view_.first == none;
  if (old_.size() < view_.kept + 3 * 8) old_.resize(2 * old_.size() + 3 * 8);
  const Old* next = &old_[view_.kept];  // the lines again, to change them
  Old* old = &old_[view_.kept];
  const auto keep = [&](Id c) {
    axes([&]<int axis>() {
      Track& line = board_.lines[axis][spot<axis>(c).line];
      old->track = line, old->line = &line, ++old;
      return false;
    });
  };
  keep(a.stone[0]);
  if (a.stone[1] != none) keep(a.stone[1]);
  a.each(keep);
  view_.kept = std::size_t(old - old_.data());

  // The lines that change, those through one group of answers, and those on which the defender would have a four with every cell of
  // its answers.
  Word changed[3]{}, group[3]{}, maybe[3]{};
  if (second) std::copy(view_.theirs, view_.theirs + 3, maybe);
  const auto put = [&](Id c) {
    axes([&]<int axis>() {
      const Spot s = spot<axis>(c);
      next++->line->put(p, s.at), changed[axis] |= Word{1} << s.line;
      return false;
    });
  };
  const auto give = [&](Id c) {
    axes([&]<int axis>() {
      const Spot s = spot<axis>(c);
      const Word mark = Word{1} << s.line;
      Track& line = *next++->line;
      line.put(!p, s.at);
      maybe[axis] |= line.four(!p) & holding(s.at) ? mark : 0;
      changed[axis] |= mark, view_.choice[axis] |= group[axis] & mark, group[axis] |= mark;
      return false;
    });
  };
  put(a.stone[0]);
  if (a.stone[1] != none) put(a.stone[1]);
  a.first(give), std::fill(group, group + 3, 0), a.second(give);
  axes([&]<int axis>() {
    Word four = 0, three = 0, two = 0, danger = 0;
    for (Word left = maybe[axis]; left; left &= left - 1) {
      const unsigned i = std::countr_zero(left);
      four |= Word{(most<axis>(!p, i, true).high & ~meeting(board_.lines[axis][i].stones[p])) != 0} << i;
    }
    for (Word left = changed[axis]; left; left &= left - 1) {
      const int i = std::countr_zero(left);
      const Track& line = board_.lines[axis][i];
      three |= Word{line.three(p) != 0} << i, two |= Word{line.two(p) != 0} << i, danger |= Word{line.three(!p) != 0} << i;
    }
    const auto renew = [&](Word& set, Word lines) { set = (set & ~changed[axis]) | lines; };
    renew(view_.three[axis], three), renew(view_.two[axis], two), renew(view_.danger[axis], danger);
    view_.four[axis] = 0, view_.theirs[axis] = four;
    return false;
  });
}

void Solver::take(const View& before) {
  --depth_;
  while (view_.kept > before.kept) {
    const Old& old = old_[--view_.kept];
    *old.line = old.track;
  }
  view_ = before;
}

// What p can do at once: make six, make fours that need three blocks, or only attack.
Solver::Look Solver::look(int p, int stones, std::array<Id, 2>& turn) {
  if (!depth_ && board_.fours(p)) {
    Fours fours;
    list(p, fours);
    for (const Four f : fours.all())
      if (inside(f.x) && inside(f.y) && f.x == f.y) return turn = {f.x, none}, Look::done;
    for (const Four f : fours.all())
      if (stones == 2 && inside(f.x) && inside(f.y)) return turn = {f.x, f.y}, Look::done;
  }
  if (!threat(p, stones, must_)) return Look::lost;
  scan(p), scanned_ = view_.hash;
  const auto win = [&](Id a, Id b) { return inside(a) && (b == none || inside(b)) && (turn = {a, b}, true); };
  bool found = false, more = false;
  if (stones == 2 && !must_.number) found = forks(p, win), more = found || alive(p);
  else found = forced(p, stones, must_, [&](Id a, Id b, const Cover& c) { return more = true, c.number > 2 && win(a, b); });
  return found ? Look::fork : more ? Look::quiet : Look::barren;
}

// The turns on the way to the position on the board, for a win that `finish_` ends.
void Solver::record() {
  length_ = 0, done_ = false;
  Id first = none;
  for (int i = 0; i < depth_; ++i) {
    const Attack& a = path_[i];
    if (!a.half()) line_[length_++] = {a.stone[0], a.stone[1]};
    else if (first == none) first = a.stone[0];
    else line_[length_++] = {first, a.stone[0]}, first = none;
  }
}

// A first look at the position after an attack, or after half of one: then a stone that needs two blocks by itself wins.
std::uint32_t Solver::judge(int p) {
  ++spent_;
  if (const Id first = Id(view_.first); first != none) {
    scan(p), scanned_ = view_.hash;
    for (int i = 0; strong_ && i < makers_; ++i)
      if (maker_[i].total > 1 && inside(maker_[i].cell)) return finish_ = {first, maker_[i].cell}, record(), 0;
    if (makers_ == strong_) return infinite;
  } else {
    const Look now = look(p, 2, finish_);
    if (now == Look::lost || now == Look::barren) return infinite;
    if (now != Look::quiet) return record(), 0;
  }
  weigh(p);
  return distance(judged(guesses.reached[view_.first != none], sum_));
}

// The first stone's fours lie on one line. A second one that makes fours there too is part of an attack on that line, not of this
// kind: false. If a block of the second's lies on it and stops some of the first's fours, whatever stops the others is an answer
// too.
bool Solver::complete(Attack& a, int p) const {
  const Attack& half = path_[depth_ - 1];
  const Maker& m = maker_[slot_[a.stone[0]]];
  return !axes([&]<int axis>() {
    const Spot s = spot<axis>(half.stone[0]);
    if (spot<axis>(half.answer[0]).line != s.line) return false;
    if (m.need[axis] && spot<axis>(m.cell).line == s.line) return true;
    Id* end = a.answer + (a.answer[1] == none ? 1 : 2);
    for (const Id c : m.block) {
      const Spot x = spot<axis>(c);
      if (x.line != s.line) continue;
      Line line = board_.lines[axis][s.line];
      half.first([&](Id b) { line.stones[!p] &= ~(Word{1} << spot<axis>(b).at); });
      const Word fours = line.open(p).four, left = fours & ~holding(x.at);
      if (!left || left == fours) continue;
      for (unsigned rest = shared(near(left, s.at) & six, near(line.stones[p], s.at)); rest; rest &= rest - 1) {
        const Id y = cell<axis>(s.line, s.at + std::countr_zero(rest) - 5);
        if (board_.empty(y) && std::find(a.answer, end, y) == end && end < a.answer + 5) *end++ = y;
      }
    }
    return false;
  });
}

// Calls visit(attack, form) for all attacks from the position on the board, whose makers and fours to answer are known.
template <class Visit>
void Solver::options(int p, int stones, Visit&& visit) {
  if (view_.first != none)
    halves([&](Attack a) {
      if (complete(a, p)) visit(a, rest);
    });
  else if (stones == 2 && !must_.number) halves([&](const Attack& a) { visit(a, start); }), attacks(p, visit);
  else
    forced(p, stones, must_, [&](Id a, Id b, const Cover& c) {
      Attack out{{a, b}};
      if (c.number == 2 && out.answers(c)) visit(out, forced_);
      return false;
    });
}

// Appends the attacks of a position to the pool.
void Solver::expand(int p, int stones) {
  ++spent_;
  if (scanned_ != view_.hash) {  // else the first look at it was the last thing done
    if (view_.first == none && !threat(p, stones, must_)) return;
    scan(p), scanned_ = view_.hash;
  }
  if (weighed_ != view_.hash) weigh(p);
  const int odds = judged(guesses.untried[view_.first != none], sum_);
  options(p, stones, [&](const Attack& a, Form form) {
    pool_.push_back(a);
    value_.push_back(won_.has(trace(a.stone)) ? 1 : distance(odds + promise(p, a, form)));
  });
}

// How much worse than the next best attack one may turn out before the search turns to that one.
constexpr std::uint32_t slack = 128;

// Follows the most hopeful attacks until the position is no nearer to a win than `limit`, and returns how near it is.
std::uint32_t Solver::visit(int p, int stones, std::uint32_t limit) {
  Entry entry{view_.hash ^ (stones == 2 ? salt_ : salt(p, stones)), infinite, 0, 0, 0, age_};
  const std::uint32_t start = spent_;
  std::size_t base = pool_.size(), end = base;
  bool drop = false;
  if (const Entry* e = find(entry.key); e && e->value >= limit) return e->value;
  else if (e && e->count && depth_ < deepest) base = e->first, end = base + e->count;
  else {
    if (depth_ < deepest) expand(p, stones);
    end = pool_.size();
    drop = end > room() || end - base > 0xffff;
  }

  // The attack with the least value, the first of equals, and the least value of the others.
  std::size_t best = base;
  std::uint32_t second = infinite;
  const auto choose = [&] {
    const auto least = [&] {
      std::uint32_t out = infinite;
      for (std::size_t i = base; i < end; ++i) out = std::min(out, value_[i]);
      return out;
    };
    entry.value = least(), best = base;
    if (base == end) return;
    while (value_[best] != entry.value) ++best;
    value_[best] = infinite, second = least(), value_[best] = entry.value;
  };
  choose();
  while (entry.value < limit && spent_ < allowed_) {
    const Attack a = pool_[best];
    bool fits = inside(a.stone[0]) && (a.stone[1] == none || inside(a.stone[1]));
    a.each([&](Id c) { fits = fits && inside(c); });
    std::uint32_t value = infinite;
    if (fits) {
      const Word key = hash(a, p);
      const Entry* known = find(key ^ salt_);
      if (known) value = known->value;
      if (!known || (value && value <= second && value < limit)) {
        const View before = view_;
        make(a, p, key);
        if (!known) value = judge(p), store({key ^ salt_, value, 1, 0, 0, age_});
        if (value && value <= second && value < limit && spent_ < allowed_) value = visit(p, 2, std::min(limit, second + slack));
        take(before);
      }
    }
    if (!value) {
      won_.add(trace(a.stone));
      entry.value = 0;
      break;
    }
    value_[best] = value;
    if (value < second) entry.value = value;
    else choose();
  }
  entry.work = spent_ - start + 1;
  if (drop) pool_.resize(base), value_.resize(base);
  else entry.first = std::uint32_t(base), entry.count = std::uint16_t(end - base);
  store(entry);
  return entry.value;
}

// A few free stones find most wins soonest. When those run dry or have had `ample` nodes, many follow if the budget
// has more. `width` other than zero is the one length to use.
bool Solver::prove(int p, int stones, std::uint32_t nodes, int width) {
  constexpr std::uint32_t ample = 4096;
  const std::uint32_t end = spent_ + nodes;
  const bool widen = !width && nodes >= ample;
  idle_ = width ? width : Idle::few;
  ++spent_, length_ = 0;
  enter(p);
  const Look now = look(p, stones, finish_);
  done_ = now == Look::done;
  if (now != Look::quiet) return now == Look::fork || done_;
  const auto search = [&](int idle, std::uint32_t until) {
    if (!++age_) {
      for (Entry& e : table_) e.age = 0;
      age_ = 1;
    }
    pool_.clear(), value_.clear(), stored_ = 0;
    idle_ = idle, salt_ = salt(p, 2), allowed_ = until;
    return !visit(p, stones, infinite);
  };
  if (search(idle_, widen ? std::min(end, spent_ + ample) : end)) return true;
  return widen && spent_ < end && search(Idle::room, end);
}

// Plays the line just found out on the board, trusting nothing else. Collects what extra defending stones would have to touch.
bool Solver::confirm(int p, int stones, Proof& proof) {
  enter(p);
  const View start = view_;
  Word fresh[3];  // lines on which the defender may have new windows
  for (int axis = 0; axis < 3; ++axis) fresh[axis] = board_.at.four[!p][axis] | board_.at.three[!p][axis] | board_.at.two[!p][axis];
  bool sound = false;
  for (int k = 0; k <= length_; ++k) {
    const std::array<Id, 2> turn = k < length_ ? line_[k] : finish_;
    if (!k) proof.stone[0] = turn[0], proof.stone[1] = turn[1];
    int placed = 0;
    bool fair = true;
    for (const Id s : turn)
      if (s != none) fair = fair && inside(s) && board_.empty(s), proof.zone.cells.add(s), ++placed;
    if (!fair) break;
    proof.plies += placed;
    if (k == length_ && done_) {
      const auto flip = [&] {
        for (const Id s : turn)
          if (s != none) board_.flip(s, p);
      };
      flip(), sound = axes([&]<int axis>() { return board_.lines[axis][spot<axis>(turn[0]).line].six(p); }), flip();
      break;
    }
    Fours fours;
    after(p, turn[0], turn[1], fours);
    const Cover all = cover(fours.all());
    Attack now{{turn[0], turn[1]}};
    if (placed != (k ? 2 : stones) || all.number < 2 || fours.full() || (all.number == 2 && (k == length_ || !now.answers(all)))) break;
    // With these stones down the defender must have no four. An extra stone in a window of three, or two in a window of two,
    // would give it one. Another turn does not have the cells on trial, so they do not count there.
    if (axes([&]<int axis>() {
          for (; fresh[axis]; fresh[axis] &= fresh[axis] - 1) {
            const unsigned i = std::countr_zero(fresh[axis]);
            const Line& line = board_.lines[axis][i];
            Word open = ~meeting(line.stones[p]);
            for (const Id c : turn)
              if (const Spot s = spot<axis>(c); c != none && s.line == i) open &= ~holding(s.at);
            if (most<axis>(!p, i, true).high & open) return true;
            const Count n = most<axis>(!p, i, false);
            for (Word left = covered(n.low & n.mid & open) & ~line.stones[!p]; left; left &= left - 1)
              proof.zone.cells.add(cell<axis>(i, std::countr_zero(left)));
            proof.zone.pairs[axis][i] |= n.mid & ~n.low & open;
          }
          return false;
        }))
      break;
    // Fours the answers do not depend on need no protection. Fewer fours only admit more answers, so an equal count means
    // the same answers.
    for (int i = fours.size; i-- > 0;) {
      const Four f = fours.at[i];
      fours.at[i] = fours.at[--fours.size];
      const Cover fewer = cover(fours.all());
      if (fewer.number != all.number || (all.number == 2 && fewer.pairs != all.pairs))
        fours.at[fours.size++] = fours.at[i], fours.at[i] = f;
    }
    for (const Four f : fours.all()) proof.zone.cells.add(f.x), proof.zone.cells.add(f.y);
    if (all.number == 3) {
      // Any answer leaves a four open; one gap to fill, or two.
      Fours single;
      for (const Four f : fours.all())
        if (f.x == f.y) single.add(f);
      proof.plies += cover(single.all()).number == 3 ? 3 : 4;
      sound = true, length_ = k, finish_ = turn, done_ = false;
      break;
    }
    proof.plies += 2;
    make(now, p, 0);
    axes([&]<int axis>() {
      now.each([&](Id c) { fresh[axis] |= Word{1} << spot<axis>(c).line; });
      return false;
    });
  }
  while (depth_) take(start);
  return sound;
}

bool Solver::settle(int p, int stones, std::uint32_t nodes, Proof& proof, int width) {
  if (!prove(p, stones, nodes, width)) return false;
  proof = {};
  return confirm(p, stones, proof);
}

// ---------------------------------------------------------------------------------------------
// Reports

Report Solver::attack(int player, int remaining, std::uint32_t nodes) {
  Report out;
  spent_ = 0;
  if (outside_) return out;
  frame();
  if (won_.size() > remembered) won_ = {};
  Proof proof;
  if (nodes && settle(player, remaining, nodes, proof)) {
    out.verdict = Verdict::win;
    out.plies = proof.plies;
    for (const Id s : proof.stone)
      if (s != none) out.move[out.stones++] = real(s);
    if (auto c = spell(proof.zone, proof.plies)) out.clauses.push_back(std::move(*c));
  }
  out.nodes = spent_;
  return out;
}

std::vector<std::vector<Cell>> Solver::turns() const {
  std::vector<std::vector<Cell>> out;
  for (int k = 0; k <= length_; ++k) {
    out.emplace_back();
    for (const Id s : k < length_ ? line_[k] : finish_)
      if (s != none) out.back().push_back(real(s));
  }
  return out;
}

std::vector<Cell> Solver::line(int winner, int player, int remaining, int plies, std::uint32_t nodes) {
  std::vector<Cell> out;
  const std::size_t start = placed_.size();
  // What is left of the last win. It still wins, and a search from here may only find a longer way.
  struct {
    std::vector<std::array<Id, 2>> path;
    std::array<Id, 2> finish;
    bool done;
  } rest;
  bool known = false;
  const auto win = [&](int stones, Proof& proof) {
    frame();
    spent_ = 0;
    const bool found = settle(winner, stones, nodes, proof);
    if (!known) return found;
    const auto path = std::to_array(line_);
    const auto finish = finish_;
    const int length = length_;
    const bool done = done_;
    Proof old;
    std::copy(rest.path.begin(), rest.path.end(), line_), length_ = int(rest.path.size()), finish_ = rest.finish, done_ = rest.done;
    if (confirm(winner, stones, old) && !(found && proof.plies <= old.plies)) return proof = old, true;
    std::copy(path.begin(), path.end(), line_), length_ = length, finish_ = finish, done_ = done;
    return found;
  };
  bool over = false;
  for (; !over && !outside_; player = !player, remaining = 2) {
    Proof proof;
    if (player == winner) {
      if (!win(remaining, proof) || proof.plies > plies - int(out.size())) break;
      over = !length_ && done_, known = length_;
      if (known) rest = {{line_ + 1, line_ + length_}, finish_, done_};
      for (const Id s : proof.stone)
        if (s != none) out.push_back(real(s));
      for (std::size_t i = placed_.size(); i < start + out.size(); ++i) play(out[i - start], winner);
      continue;
    }
    frame();
    Fours fours;
    list(winner, fours);
    const Cover all = cover(fours.all());
    if (remaining < 2 || all.number < 2) break;
    Cell answer[2] = {real(fours.at[0].x), real(fours.at[0].y)};
    if (all.number == 2) {
      int longest = 0;
      for (int i = 0; i < all.pairs; ++i) {
        frame();
        const Cell pair[2] = {real(all.pair[i][0]), real(all.pair[i][1])};
        for (const Cell c : pair) play(c, player);
        const int left = win(2, proof = {}) ? proof.plies : 0;
        undo(), undo();
        if (left > longest) longest = left, answer[0] = pair[0], answer[1] = pair[1];
      }
    } else {
      for (const Four f : fours.all())
        if (f.x != fours.at[0].x && f.y != fours.at[0].x) answer[1] = real(f.x);
    }
    for (const Cell c : answer) play(c, player), out.push_back(c);
  }
  while (placed_.size() > start) undo();
  if (!over) out.clear();
  return out;
}

void Solver::suppose(const Cells& cells, int stones, int player) {
  certain_ = board_.at, turn_ = stones;
  cells.each([&](Id c) {
    axes([&]<int axis>() {
      const Spot s = spot<axis>(c);
      tried_[axis][s.line] |= Word{1} << s.at, touched_[axis] |= Word{1} << s.line;
      return false;
    });
    board_.at.hash ^= mix(Word(c) << 1 | Word(player));
  });
  toggle(player);
}

void Solver::dismiss(int player) {
  toggle(player);
  board_.at = certain_, turn_ = 0;
  for (int axis = 0; axis < 3; ++axis)
    for (; touched_[axis]; touched_[axis] &= touched_[axis] - 1) tried_[axis][std::countr_zero(touched_[axis])] = 0;
}

// Puts the cells on trial down or takes them up.
void Solver::toggle(int player) {
  axes([&]<int axis>() {
    for (Word left = touched_[axis]; left; left &= left - 1) {
      const unsigned i = std::countr_zero(left);
      board_.lines[axis][i].stones[player] ^= tried_[axis][i];
      board_.renew(axis, i);
    }
    return false;
  });
}

// None if one of its cells lies past the frame and could be meant on either side.
std::optional<Clause> Solver::spell(const Zone& zone, int plies) const {
  Clause out;
  out.plies = plies, out.low_ = low_;
  const std::span<const Word, 64> sets[4] = {zone.cells.row, zone.pairs[0], zone.pairs[1], zone.pairs[2]};
  for (int k = 0; k < 4; ++k)
    for (int i = 0; i < 64; ++i) out.lines_[k] |= Word{sets[k][i] != 0} << i;
  for (int k = 0; k < 4; ++k)
    for (Word left = out.lines_[k]; left; left &= left - 1) out.parts_.push_back(sets[k][std::countr_zero(left)]);
  if (!out.lies(columns_, rows_)) return {};
  return out;
}

// Adds a win against the whole turn to those that the turn's last `remaining` stones have to stop. False if it does not fit into
// the frame, or if the first stone may have stopped it.
bool Solver::hear(const Clause& c, int remaining) {
  if (!c.lies(common(low_.q, reach + 1, c.low_.q, 64), common(low_.r, reach + 1, c.low_.r, 64))) return false;
  Zone zone;
  if (remaining == 1) {
    const Cell first = placed_.back().cell;
    if (c.has(first)) return false;
    c.partners(first, [&](Cell x) { return zone.cells.add(torus(x)), false; });
  } else {
    const std::span<Word, 64> sets[4] = {zone.cells.row, zone.pairs[0], zone.pairs[1], zone.pairs[2]};
    for (std::size_t k = 0, n = 0; k < 4; ++k)
      for (Word left = c.lines_[k]; left; left &= left - 1) sets[k][std::countr_zero(left)] = c.parts_[n++];
  }
  clauses_.push_back(zone), ends_.push_back(c.plies);
  return true;
}

Report Solver::analyse(int player, int remaining, const Budget& budget, std::span<const Clause> known) {
  Report out = attack(player, remaining, budget.attack);
  if (outside_ || out.verdict == Verdict::win) return out;
  // Six at once, which `attack` had no budget for or which ends past the frame, comes before any threat.
  Fours own;
  if (board_.fours(player)) list(player, own);
  for (const Four f : own.all())
    if (remaining == 2 || f.x == f.y) return out;
  const int other = !player;
  clauses_.clear(), ends_.clear();
  int worst = 0;  // placements after the mover's turn
  int width = Idle::few;  // a turn is refuted the way the threat was found
  Proof proof;
  if (board_.fours(other)) {
    Fours fours;
    list(other, fours);
    if (fours.full()) return out;
    for (const Four f : fours.all()) {
      if (!inside(f.x) || !inside(f.y)) return out;
      Zone zone;
      zone.cells.add(f.x), zone.cells.add(f.y);
      clauses_.push_back(zone), ends_.push_back(2);
    }
    worst = 2;
  }
  for (const Clause& c : known)
    if (clauses_.size() < 48 && hear(c, remaining)) worst = std::max(worst, c.plies);
  const std::size_t given = clauses_.size();
  if (!given) {
    if (!budget.threat) return out;
    if (!settle(other, 2, budget.threat, proof)) return out.nodes = spent_, out;
    worst = proof.plies, width = idle_;
    clauses_.push_back(proof.zone), ends_.push_back(proof.plies);
  }
  Cells core;  // where that win starts
  for (const Id s : proof.stone)
    if (s != none) core.add(s);

  // Trying one turn after the other hardly ever shows a loss or narrows the cells with a small budget, but for two stones
  // against a four.
  constexpr std::uint32_t hopeful = 512;
  const bool pays = budget.defence >= hopeful || (remaining == 2 && board_.fours(other));
  const std::uint32_t stop = spent_ + (pays || remaining == 1 ? budget.defence : 0);
  Cells dead;  // taken, or every turn with it loses
  for (const Placed& p : placed_) dead.add(torus(p.cell));
  // Whether the opponent wins even if the mover gets all of these cells, of which its turn has only so many stones. That refutes
  // every turn among them, and the win is a clause too.
  const auto beaten = [&](const Cells& cells, int stones) {
    if (spent_ >= stop || clauses_.size() >= 64) return false;
    suppose(cells, stones, player);
    const bool lost = settle(other, 2, std::min(stop - spent_, budget.threat), proof, width);
    dismiss(player);
    if (lost) worst = std::max(worst, proof.plies), clauses_.push_back(proof.zone), ends_.push_back(proof.plies);
    return lost;
  };
  const auto loses = [&](Id a, Id b) {
    if (!inside(a) || (b != none && !inside(b))) return false;
    Cells turn;
    for (const Id s : {a, b})
      if (s != none) turn.add(s);
    return beaten(turn, b == none ? 1 : 2);
  };
  // The stones v for which {u, v} satisfies every clause. False when any will do.
  const auto partners = [&](Id u, Cells& v) {
    bool any = true;
    for (int i = 0; i < 64; ++i) v.row[i] = ~dead.row[i];
    for (const Zone& c : clauses_) {
      if (c.cells.has(u)) continue;
      any = false;
      Cells some = c.cells;
      axes([&]<int axis>() {
        const Spot s = spot<axis>(u);
        for (Word left = covered(c.pairs[axis][s.line] & holding(s.at)); left; left &= left - 1)
          some.add(cell<axis>(s.line, std::countr_zero(left)));
        return false;
      });
      v &= some;
    }
    v.drop(u);
    return !any;
  };
  // Every turn worth trying has one of these, whichever clause is asked.
  const auto entries = [&](const Zone& c) {
    Cells all = c.cells;
    if (remaining == 2)
      axes([&]<int axis>() {
        for (unsigned i = 0; i < 64; ++i)
          for (Word left = covered(c.pairs[axis][i]); left; left &= left - 1) all.add(cell<axis>(i, std::countr_zero(left)));
        return false;
      });
    for (int i = 0; i < 64; ++i) all.row[i] &= ~dead.row[i];
    return all;
  };
  // The cell that satisfies the most clauses, or the fewest.
  const auto pick = [&](const Cells& from, int sign) {
    int best = -1000;
    Id at = none;
    from.each([&](Id c) {
      int n = 4 * core.has(c);
      for (const Zone& z : clauses_) n += z.cells.has(c);
      if (sign * n > best) best = sign * n, at = c;
    });
    return at;
  };

  Cells keep;
  if (remaining == 1) {
    keep = clauses_[0].cells;
    for (const Zone& c : clauses_) keep &= c.cells;
    for (int i = 0; i < 64; ++i) keep.row[i] &= ~dead.row[i];
    Cells left;  // those that can go on the board for a trial
    for (int i = 0; i < 64; ++i) left.row[i] = rows_ >> i & 1 ? keep.row[i] & columns_ : 0;
    // A win apart from all of them refutes them together. Else they are tried one by one. Refutations are what sharpens the
    // set, so the likeliest come first.
    if (!left.empty() && beaten(left, 1)) {
      for (int i = 0; i < 64; ++i) keep.row[i] &= ~left.row[i] & proof.zone.cells.row[i];
    } else if (pays && left.size() > 1) {
      for (Id c; spent_ < stop && (c = pick(left, -1)) != none;) {
        left.drop(c);
        if (loses(c, none)) keep.drop(c), keep &= proof.zone.cells, left &= keep;
      }
    }
  } else {
    // One defence that holds ends the hope of a loss, so the likeliest comes first.
    bool held = pays ? spent_ >= stop : clauses_.size() < 3;
    for (Id u; !held && (u = pick(entries(clauses_[0]), 1)) != none;) {
      Cells v;
      const Id w = partners(u, v) ? pick(v, 1) : none;
      if (w == none && v.empty()) dead.add(u);
      else held = !pays || (w == none ? !loses(u, none) : !loses(u, w));
    }
    if (held) {
      int fewest = 4096;
      for (const Zone& c : clauses_) {
        const Cells now = entries(c);
        if (const int n = now.size(); n < fewest) fewest = n, keep = now;
      }
    }
  }
  out.nodes = spent_;
  for (std::size_t i = given; i < clauses_.size(); ++i)
    if (auto c = spell(clauses_[i], ends_[i])) out.clauses.push_back(std::move(*c));
  bool unique = true;  // a cell past the frame could be meant on either side
  keep.each([&](Id c) { unique &= inside(c), out.keep.push_back(real(c)); });
  if (!unique) return out.keep.clear(), out;
  out.threatened = true;
  out.refuted = remaining + worst;
  if (out.keep.empty()) out.verdict = Verdict::loss, out.plies = out.refuted;
  return out;
}

}  // namespace hexo::threat

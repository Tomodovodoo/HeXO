#include "threat_solver.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <utility>

namespace hexo::threat {
namespace {

constexpr std::uint32_t infinite = 1u << 30;
constexpr std::int64_t border = 1'000'000'000'000;  // the rules' coordinate limit
constexpr std::uint8_t absent = 0xff;

constexpr Word mix(Word x) {
  x += 0x9e3779b97f4a7c15;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9;
  x = (x ^ (x >> 27)) * 0x94d049bb133111eb;
  return x ^ (x >> 31);
}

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

constexpr unsigned lane(int axis, Id c) {
  return axis == 0 ? c >> 6 : axis == 1 ? c & 63 : ((c >> 6) + (c & 63)) & 63;
}

// Runs f<axis>() for each axis until one returns true.
template <class F>
bool axes(F&& f) {
  return f.template operator()<0>() || f.template operator()<1>() || f.template operator()<2>();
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

// The empty cells from `first` to `last`, if any.
constexpr Word empties(unsigned first, unsigned last, Word own) {
  return first > last ? 0 : ((Word{2} << last) - (Word{1} << first)) & ~own;
}
// The cells that stop the fours which stones at a and b make on one line, in two groups. False if one cell stops them all, or
// if two do not.
template <int axis, class Attack>
bool along(unsigned line, const Line::Open& open, Word own, unsigned a, unsigned b, Attack& out) {
  if (((b - a) & 63) > 32) std::swap(a, b);
  const unsigned from = a - 5;  // where the cells and windows are counted from
  const Word windows = std::rotr((open.three & (holding(a) | holding(b))) | (open.two & holding(a) & holding(b)), int(from & 63));
  if (!windows) return false;
  own = std::rotr(own | Word{1} << (a & 63) | Word{1} << (b & 63), int(from & 63));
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

void Grid::flip(Id c, int p) {
  axes([&]<int axis>() {
    const Spot s = spot<axis>(c);
    lines[axis][s.line].stones[p] ^= Word{1} << s.at;
    return false;
  });
}

void Board::put(Id c, int p) {
  flip(c, p);
  axes([&]<int axis>() {
    const unsigned i = spot<axis>(c).line;
    const auto mark = [i](Word& set, Word windows) { set = (set & ~(Word{1} << i)) | Word(windows != 0) << i; };
    for (int q = 0; q < 2; ++q) {
      const Line::Open open = lines[axis][i].open(q);
      mark(at.four[q][axis], open.four), mark(at.three[q][axis], open.three), mark(at.two[q][axis], open.two);
    }
    return false;
  });
  at.hash ^= mix(Word(c) << 1 | Word(p));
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
  low_[0] = b[0] - (reach - (b[1] - b[0])) / 2;
  low_[1] = b[2] - (reach - (b[3] - b[2])) / 2;
  columns_ = std::rotl(band, int(low_[0] & 63));
  rows_ = std::rotl(band, int(low_[1] & 63));
}

Cell Solver::real(Id c) const {
  return {low_[0] + (((c & 63) - low_[0]) & 63), low_[1] + (((c >> 6) - low_[1]) & 63)};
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
      const Line& line = board_.lines[axis][i];
      gaps<axis>(i, line.stones[p], line.open(p).four, out);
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
      const Line& line = board_.lines[axis][i];
      const Line::Open open = line.open(p);
      const Word x = i == sa.line ? holding(sa.at) : 0, y = b != none && i == sb.line ? holding(sb.at) : 0;
      const Word own = line.stones[p] | (x ? Word{1} << sa.at : 0) | (y ? Word{1} << sb.at : 0);
      gaps<axis>(i, own, open.four | (open.three & (x | y)) | (open.two & x & y), out);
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
    if (own == 2 && !(view_.two[axis] >> s.line & 1)) return false;
    const Line::Open open = board_.lines[axis][s.line].open(p);
    if (!(near(open.three, s.at) & six)) gain += std::popcount(near(own == 2 ? open.two : open.one, s.at) & six);
    return false;
  });
  return gain;
}

int Solver::gain(int p, Id c) const {
  return c == none ? 0 : slot_[c] == absent ? potential<2>(p, c) : maker_[slot_[c]].gain;
}

void Solver::scan(int p, bool gains) {
  makers_ = strong_ = 0, crowded_ = partnered_ = false;
  axes([&]<int axis>() {
    for (Word lines = view_.three[axis]; lines; lines &= lines - 1) {
      const unsigned i = std::countr_zero(lines);
      const Line& line = board_.lines[axis][i];
      const Word three = line.open(p).three;
      crowded_ |= std::popcount(line.stones[p]) >= 6;
      for (Word cells = covered(three) & ~line.stones[p]; cells; cells &= cells - 1) {
        const unsigned at = std::countr_zero(cells);
        const Id c = cell<axis>(i, at);
        const unsigned block = shared(near(three, at) & six, near(line.stones[p], at));
        std::uint8_t& slot = slot_[c];
        if (slot == absent) {
          if (makers_ == most_makers) continue;
          slot = std::uint8_t(makers_);
          maker_[makers_++] = {c, {0, 0, 0}, 0, 0, {none, none}};
        }
        Maker& m = maker_[slot];
        m.need[axis] = block ? 1 : 2;
        strong_ += m.total < 2 && m.total + m.need[axis] > 1;
        m.total += m.need[axis];
        if (m.total == 1) {
          m.block[0] = cell<axis>(i, at - 5 + std::countr_zero(block));
          m.block[1] = cell<axis>(i, at - 5 + std::bit_width(block) - 1);
        }
      }
    }
    return false;
  });
  if (gains)
    for (int i = 0; i < makers_; ++i) maker_[i].gain = std::uint8_t(potential<2>(p, maker_[i].cell));
}

void Solver::forget() {
  for (int i = 0; i < makers_; ++i) slot_[maker_[i].cell] = absent;
}

// How many stones a player can have in each window of a line who has had to choose one cell of either group whenever it
// answered an attack.
template <int axis>
Count Solver::most(int player, unsigned line) const {
  Word sure = board_.lines[axis][line].stones[player], groups[2 * deepest];
  if (!(view_.choice[axis] >> line & 1)) return count(sure);
  int size = 0;
  for (int i = 0; i < depth_; ++i) {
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
          const Word four = most<axis>(!p, i).high & ~meeting(line.stones[p]);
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
          const Line& line = board_.lines[axis][s.line];
          const Line::Open open = line.open(p);
          const unsigned two = near(open.two, s.at) & six, three = near(open.three, s.at) & six, own = near(line.stones[p], s.at);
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
  if (partnered_ || strong_ || view_.pair[0] | view_.pair[1] | view_.pair[2]) return true;
  for (int i = 0; i < makers_; ++i)
    for (int j = i + 1; j < makers_; ++j) {
      const Maker& a = maker_[i];
      const Maker& b = maker_[j];
      bool one = false;
      if (axes([&]<int axis>() {
            const Spot s = spot<axis>(a.cell), t = spot<axis>(b.cell);
            if (!a.need[axis] || !b.need[axis] || s.line != t.line) return false;
            one = true;
            const Line& line = board_.lines[axis][s.line];
            Attack out;
            return along<axis>(s.line, line.open(p), line.stones[p], s.at, t.at, out);
          }) || !one)
        return true;
    }
  return false;
}

// Calls visit(attack, gain) for the turns of two stones after which p's fours need two blocks, with what they leave behind. p
// has no fork, no four and none to answer. The list is complete but for the free partners of a stone that needs none.
template <class Visit>
void Solver::attacks(int p, Visit&& visit) {
  const auto test = [&](Id a, Id b) {
    Fours fours;
    after(p, a, b, fours);
    const Cover c = cover(fours.all());
    Attack out{{a, b}};
    if (c.number == 2 && out.answers(c)) visit(out, gain(p, a) + gain(p, b));
  };
  // Fours of either stone on a line of its own, each stopped by one of two cells.
  const auto apart = [&](Id a, Id b, const Id (&x)[2], const Id (&y)[2], int gain) {
    visit(Attack{{a, b}, {x[0], x[0] == x[1] ? none : x[1], none, none, y[0] == y[1] ? none : y[1], y[0]}}, gain);
  };

  // A maker and a second stone that only together finish a four: b lies in a window of two through a. All fours on that
  // line then hold a, so `shared` settles them.
  for (int i = 0; i < makers_; ++i) {
    const Maker& a = maker_[i];
    axes([&]<int axis>() {
      const Spot s = spot<axis>(a.cell);
      if (!(view_.two[axis] >> s.line & 1)) return false;
      const Line& line = board_.lines[axis][s.line];
      const Line::Open open = line.open(p);
      const unsigned two = near(open.two, s.at) & six, own = near(line.stones[p], s.at);
      for (unsigned left = spread(two) & ~own & ~centre; left; left &= left - 1) {
        const unsigned k = std::countr_zero(left);
        const Id b = cell<axis>(s.line, s.at + k - 5);
        if (slot_[b] != absent) continue;
        if (a.total == a.need[axis]) {
          Attack out{{a.cell, b}};
          if (along<axis>(s.line, open, line.stones[p], s.at, s.at + k - 5, out)) visit(out, a.gain + gain(p, b));
          continue;
        }
        const unsigned block = shared(two & with[k], own | 1u << k);
        if (a.total > 1 || !block) test(a.cell, b);
        else
          apart(a.cell, b, a.block, {cell<axis>(s.line, s.at - 5 + std::countr_zero(block)), cell<axis>(s.line, s.at - 5 + std::bit_width(block) - 1)},
                a.gain + gain(p, b));
      }
      return false;
    });
  }

  // Two makers. Apart, each with one line that one cell can stop, they need two blocks exactly when no cell stops both. The
  // answers are then one of each, unless a block of one also lies on the line of the other: it may stop some of those fours
  // and leave its partner more choice.
  const auto crosses = [](const Maker& a, const Maker& b) {
    const int axis = b.need[0] ? 0 : b.need[1] ? 1 : 2;
    const unsigned line = lane(axis, b.cell);
    return lane(axis, a.block[0]) == line || lane(axis, a.block[1]) == line;
  };
  for (int i = 0; i < makers_; ++i)
    for (int j = i + 1; j < makers_; ++j) {
      const Maker& a = maker_[i];
      const Maker& b = maker_[j];
      if (axes([&]<int axis>() {
            const Spot s = spot<axis>(a.cell), t = spot<axis>(b.cell);
            if (a.need[axis] != a.total || b.need[axis] != b.total || s.line != t.line) return false;
            const Line& line = board_.lines[axis][s.line];
            Attack out{{a.cell, b.cell}};
            if (along<axis>(s.line, line.open(p), line.stones[p], s.at, t.at, out)) visit(out, a.gain + b.gain);
            return true;
          }))
        continue;
      if (a.total + b.total > 2 || aligned(a.cell, b.cell) || crosses(a, b) || crosses(b, a)) test(a.cell, b.cell);
      else if (a.block[0] != b.block[0] && a.block[0] != b.block[1] && a.block[1] != b.block[0] && a.block[1] != b.block[1])
        apart(a.cell, b.cell, a.block, b.block, a.gain + b.gain);
    }

  // Neither stone makes a four alone. Every new four then holds both, so nothing may be left open between them, and both
  // sides need a window of their own.
  axes([&]<int axis>() {
    for (Word lines = view_.pair[axis]; lines; lines &= lines - 1) {
      const unsigned i = std::countr_zero(lines);
      const Line& line = board_.lines[axis][i];
      const Line::Open open = line.open(p);
      for (Word left = covered(open.two) & ~line.stones[p]; left; left &= left - 1) {
        const unsigned at = std::countr_zero(left);
        const unsigned k = 6 + std::countr_one(std::rotr(line.stones[p], int(at) + 1));
        if (k > 10) continue;
        const unsigned windows = near(open.two, at) & six & with[k];
        if (!windows || shared(windows, near(line.stones[p], at) | 1u << k)) continue;
        const Id a = cell<axis>(i, at), b = cell<axis>(i, at + k - 5);
        if (slot_[a] != absent || slot_[b] != absent) continue;
        Attack out{{a, b}};
        if (along<axis>(i, open, line.stones[p], at, at + k - 5, out)) visit(out, gain(p, a) + gain(p, b));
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
        const Line& line = board_.lines[axis][i];
        const Line::Open open = line.open(p);
        for (Word left = covered(own == 2 ? open.two : open.one) & ~line.stones[p]; left; left &= left - 1) {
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
          const Line& line = board_.lines[axis][s.line];
          for (unsigned left = spread(near(line.open(p).two, s.at) & six) & ~near(line.stones[p], s.at) & view; left; left &= left - 1) {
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

// First guesses at the work left. A position is nearer to a win with more stones that make a four (makers), more of them
// that need two blocks (strong) and more lines with open twos, and further with a four to answer first.
struct Quiet {
  static constexpr int base = 96, maker = 4, strong = 20, twos = 1, answer = 64;
};
// The same for the position after an attack, by the threes that it opens. `known`: it won in a sibling position.
struct Untried {
  static constexpr int base = 16, gain = 13, enough = 6, known = 8;
};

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

// Whether a pair of stones may make fours on both sides, for which it has to join windows of two at least two cells apart.
constexpr bool wide(Word two) { return two & (std::rotr(two, 2) | std::rotr(two, 3) | std::rotr(two, 4)); }

void Solver::enter(int p) {
  depth_ = 0;
  view_.hash = board_.at.hash;
  for (int axis = 0; axis < 3; ++axis) {
    view_.four[axis] = board_.at.four[p][axis], view_.three[axis] = board_.at.three[p][axis], view_.two[axis] = board_.at.two[p][axis];
    view_.theirs[axis] = board_.at.four[!p][axis], view_.pair[axis] = view_.choice[axis] = 0;
    for (Word left = view_.two[axis]; left; left &= left - 1) {
      const int i = std::countr_zero(left);
      view_.pair[axis] |= Word{wide(board_.lines[axis][i].open(p).two)} << i;
    }
  }
}

Word Solver::hash(const Attack& a, int p) const {
  Word out = view_.hash;
  for (const Id c : a.stone)
    if (c != none) out ^= mix(Word(c) << 1 | Word(p));
  a.each([&](Id c) { out ^= mix(Word(c) << 1 | Word(!p)); });
  return out;
}

// Neither player has a four left from before: the attack stops the defender's, and the answers stop the attacker's.
void Solver::make(const Attack& a, int p, Word hash) {
  path_[depth_++] = a;
  view_.hash = hash;
  axes([&]<int axis>() {
    Word ours = 0, theirs = 0, group = 0;  // the lines through the attack, the answers and the cells of one group of these
    for (const Id c : a.stone)
      if (c != none) {
        const Spot s = spot<axis>(c);
        board_.lines[axis][s.line].stones[p] ^= Word{1} << s.at, ours |= Word{1} << s.line;
      }
    const auto give = [&](Id c) {
      const Spot s = spot<axis>(c);
      const Word line = Word{1} << s.line;
      board_.lines[axis][s.line].stones[!p] ^= Word{1} << s.at, theirs |= line, view_.choice[axis] |= group & line, group |= line;
    };
    a.first(give), group = 0, a.second(give);
    Word maybe = 0, four = 0;  // where the defender would have a four with all of these cells
    a.each([&](Id c) {
      const Spot s = spot<axis>(c);
      maybe |= Word{std::popcount(near(board_.lines[axis][s.line].stones[!p], s.at) & view) > 3} << s.line;
    });
    for (; maybe; maybe &= maybe - 1) {
      const unsigned i = std::countr_zero(maybe);
      four |= Word{(most<axis>(!p, i).high & ~meeting(board_.lines[axis][i].stones[p])) != 0} << i;
    }
    view_.four[axis] = 0, view_.theirs[axis] = four;
    // An answer only takes windows away, so of its lines just those matter that have any.
    const Word changed = ours | (theirs & (view_.three[axis] | view_.two[axis]));
    Word three = 0, two = 0, pair = 0;
    for (Word left = changed; left; left &= left - 1) {
      const unsigned i = std::countr_zero(left);
      const Line::Open open = board_.lines[axis][i].open(p);
      three |= Word{open.three != 0} << i, two |= Word{open.two != 0} << i, pair |= Word{wide(open.two)} << i;
    }
    const auto renew = [&](Word& set, Word lines) { set = (set & ~changed) | lines; };
    renew(view_.three[axis], three), renew(view_.two[axis], two), renew(view_.pair[axis], pair);
    return false;
  });
}

void Solver::take(int p, const View& before) {
  const Attack& a = path_[--depth_];
  for (const Id c : a.stone)
    if (c != none) board_.flip(c, p);
  a.each([&](Id c) { board_.flip(c, !p); });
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
  Cover must;
  if (!threat(p, stones, must)) return Look::lost;
  scan(p, false);
  const auto win = [&](Id a, Id b) { return inside(a) && (b == none || inside(b)) && (turn = {a, b}, true); };
  bool found = false, more = false;
  if (stones == 2 && !must.number) found = forks(p, win), more = found || alive(p);
  else found = forced(p, stones, must, [&](Id a, Id b, const Cover& c) { return more = true, c.number > 2 && win(a, b); });
  forget();
  return found ? Look::fork : more ? Look::quiet : Look::barren;
}

// A first look at the position after an attack.
std::uint32_t Solver::judge(int p) {
  ++spent_;
  const Look now = look(p, 2, finish_);
  if (now == Look::lost || now == Look::barren) return infinite;
  if (now != Look::quiet) return length_ = depth_, done_ = now == Look::done, 0;
  int twos = 0;
  for (const Word w : view_.two) twos += std::popcount(w);
  const bool answer = view_.theirs[0] | view_.theirs[1] | view_.theirs[2];
  return std::uint32_t(std::max(1, Quiet::base + Quiet::answer * answer - Quiet::maker * makers_ - Quiet::strong * strong_ - Quiet::twos * twos));
}

// Appends the attacks of a position to the pool.
void Solver::expand(int p, int stones) {
  ++spent_;
  Cover must;
  if (!threat(p, stones, must)) return;
  const auto add = [&](const Attack& a, int gain) {
    pool_.push_back(a);
    value_.push_back(won_.has(trace(a.stone)) ? Untried::known : Untried::base + Untried::gain * (Untried::enough - std::min(gain, Untried::enough)));
  };
  scan(p, true);
  if (stones == 2 && !must.number) attacks(p, add);
  else
    forced(p, stones, must, [&](Id a, Id b, const Cover& c) {
      Attack out{{a, b}};
      if (c.number == 2 && out.answers(c)) add(out, gain(p, a) + gain(p, b));
      return false;
    });
  forget();
}

// Follows the most hopeful attacks until the position is no nearer to a win than `limit`, and returns how near it is.
std::uint32_t Solver::visit(int p, int stones, std::uint32_t limit) {
  Entry entry{view_.hash ^ (stones == 2 ? salt_ : salt(p, stones)), infinite, 0, 0, 0, age_};
  const std::uint32_t start = spent_;
  std::size_t base = pool_.size(), end = base;
  bool drop = false;
  if (const Entry* e = find(entry.key); e && e->value >= limit) return e->value;
  else if (e && e->count) base = e->first, end = base + e->count;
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
      __builtin_prefetch(bucket(key ^ salt_));
      const View before = view_;
      make(a, p, key);
      if (const Entry* e = find(key ^ salt_)) value = e->value;
      else value = judge(p), store({key ^ salt_, value, 1, 0, 0, age_});
      if (value && value <= second && value < limit && spent_ < allowed_) value = visit(p, 2, std::min(limit, second + second / 4 + 1));
      take(p, before);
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
  const Board start = board_;
  enter(p);
  Word fresh[3];  // lines on which the defender may have new windows
  for (int axis = 0; axis < 3; ++axis) fresh[axis] = start.at.four[!p][axis] | start.at.three[!p][axis] | start.at.two[!p][axis];
  bool sound = false;
  for (int k = 0; k <= length_; ++k) {
    const std::array<Id, 2> turn = k < length_ ? std::array{path_[k].stone[0], path_[k].stone[1]} : finish_;
    if (!k) proof.stone[0] = turn[0], proof.stone[1] = turn[1];
    int placed = 0;
    bool fair = true;
    for (const Id s : turn)
      if (s != none) fair = fair && inside(s) && board_.empty(s), proof.zone.cells.add(s), ++placed;
    if (!fair) break;
    proof.plies += placed;
    if (k == length_ && done_) {
      for (const Id s : turn)
        if (s != none) board_.flip(s, p);
      sound = axes([&]<int axis>() { return board_.lines[axis][spot<axis>(turn[0]).line].six(p); });
      break;
    }
    Fours fours;
    after(p, turn[0], turn[1], fours);
    const Cover all = cover(fours.all());
    Attack now{{turn[0], turn[1]}};
    if (placed != (k ? 2 : stones) || all.number < 2 || fours.full() || (all.number == 2 && (k == length_ || !now.answers(all)))) break;
    // With these stones down the defender must have no four. An extra stone in a window of three, or two in a window of two,
    // would give it one. Another turn does not have the stones on trial, so they do not count there.
    if (axes([&]<int axis>() {
          for (; fresh[axis]; fresh[axis] &= fresh[axis] - 1) {
            const unsigned i = std::countr_zero(fresh[axis]);
            const auto over = [&](const std::array<Id, 2>& cells) {  // the windows that hold one of two cells, and both
              Word one = 0, both = 0;
              for (const Id c : cells)
                if (const Spot s = spot<axis>(c); c != none && s.line == i) both |= one & holding(s.at), one |= holding(s.at);
              return std::pair{one, both};
            };
            const Line& line = board_.lines[axis][i];
            const Count n = most<axis>(!p, i);
            const Word open = ~(meeting(line.stones[p]) | over(turn).first), three = n.low & n.mid & open, two = n.mid & ~n.low & open;
            if (n.high & open) return true;
            const auto [one, both] = over(tried_);
            for (Word left = covered(three & ~one) & ~line.stones[!p]; left; left &= left - 1)
              proof.zone.cells.add(cell<axis>(i, std::countr_zero(left)));
            proof.zone.pairs[axis][i] |= (three & one & ~both) | (two & ~one);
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
  board_ = start, depth_ = 0;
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
  }
  out.nodes = spent_;
  return out;
}

std::vector<std::vector<Cell>> Solver::turns() const {
  std::vector<std::vector<Cell>> out;
  for (int k = 0; k <= length_; ++k) {
    out.emplace_back();
    for (const Id s : {k < length_ ? path_[k].stone[0] : finish_[0], k < length_ ? path_[k].stone[1] : finish_[1]})
      if (s != none) out.back().push_back(real(s));
  }
  return out;
}

std::vector<Cell> Solver::line(int winner, int player, int remaining, int plies, std::uint32_t nodes) {
  std::vector<Cell> out;
  const std::size_t start = placed_.size();
  // What is left of the last win. It still wins, and a search from here may only find a longer way.
  struct {
    std::vector<Attack> path;
    std::array<Id, 2> finish;
    bool done;
  } rest;
  bool known = false;
  const auto win = [&](int stones, Proof& proof) {
    frame();
    spent_ = 0;
    const bool found = settle(winner, stones, nodes, proof);
    if (!known) return found;
    const auto path = std::to_array(path_);
    const auto finish = finish_;
    const int length = length_;
    const bool done = done_;
    Proof old;
    std::copy(rest.path.begin(), rest.path.end(), path_), length_ = int(rest.path.size()), finish_ = rest.finish, done_ = rest.done;
    if (confirm(winner, stones, old) && !(found && proof.plies <= old.plies)) return proof = old, true;
    std::copy(path.begin(), path.end(), path_), length_ = length, finish_ = finish, done_ = done;
    return found;
  };
  bool over = false;
  for (; !over && !outside_; player = !player, remaining = 2) {
    Proof proof;
    if (player == winner) {
      if (!win(remaining, proof) || proof.plies > plies - int(out.size())) break;
      over = !length_ && done_, known = length_;
      if (known) rest = {{path_ + 1, path_ + length_}, finish_, done_};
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

Report Solver::analyse(int player, int remaining, const Budget& budget) {
  Report out = attack(player, remaining, budget.attack);
  if (outside_ || out.verdict == Verdict::win) return out;
  // Six at once, which `attack` had no budget for or which ends past the frame, comes before any threat.
  Fours own;
  if (board_.fours(player)) list(player, own);
  for (const Four f : own.all())
    if (remaining == 2 || f.x == f.y) return out;
  const int other = !player;
  clauses_.clear();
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
      clauses_.push_back(zone);
    }
    worst = 2;
  } else {
    if (!budget.threat) return out;
    if (!settle(other, 2, budget.threat, proof)) return out.nodes = spent_, out;
    worst = proof.plies, width = idle_;
    clauses_.push_back(proof.zone);
  }
  Cells core;  // where that win starts
  for (const Id s : proof.stone)
    if (s != none) core.add(s);

  // A turn of two stones against a win deeper than a four: a small budget hardly ever shows a loss or narrows the cells.
  constexpr std::uint32_t hopeful = 512;
  const bool pays = remaining == 1 || board_.fours(other) || budget.defence >= hopeful;
  const std::uint32_t stop = spent_ + (pays ? budget.defence : 0);
  Cells dead;  // taken, or every turn with it loses
  for (const Placed& p : placed_) dead.add(torus(p.cell));
  // Whether the opponent wins once the mover has added these stones; if so that is a clause too.
  const auto loses = [&](Id a, Id b) {
    if (spent_ >= stop || clauses_.size() >= 64 || !inside(a) || (b != none && !inside(b))) return false;
    const Board::Summary before = board_.at;
    tried_ = {a, b};
    for (const Id s : tried_)
      if (s != none) board_.put(s, player);
    const bool lost = settle(other, 2, std::min(stop - spent_, budget.threat), proof, width);
    for (const Id s : tried_)
      if (s != none) board_.flip(s, player);
    tried_ = {none, none};
    board_.at = before;
    if (lost) worst = std::max(worst, proof.plies), clauses_.push_back(proof.zone);
    return lost;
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
    // Refutations are what sharpens the set, so the likeliest come first.
    Cells left = clauses_[0].cells;
    for (const Zone& c : clauses_) left &= c.cells;
    for (int i = 0; i < 64; ++i) left.row[i] &= ~dead.row[i];
    keep = left;
    for (Id c; spent_ < stop && (c = pick(left, -1)) != none;) {
      left.drop(c);
      if (loses(c, none)) keep.drop(c), keep &= proof.zone.cells, left &= keep;
    }
  } else {
    // One defence that holds ends the hope of a loss, so the likeliest comes first.
    bool held = spent_ >= stop;
    for (Id u; !held && (u = pick(entries(clauses_[0]), 1)) != none;) {
      Cells v;
      const Id w = partners(u, v) ? pick(v, 1) : none;
      if (w == none && !v.empty()) held = !loses(u, none);
      else if (w == none) dead.add(u);
      else held = !loses(u, w);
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
  bool unique = true;  // a cell past the frame could be meant on either side
  keep.each([&](Id c) { unique &= inside(c), out.keep.push_back(real(c)); });
  if (!unique) return out.keep.clear(), out;
  out.threatened = true;
  out.refuted = remaining + worst;
  if (out.keep.empty()) out.verdict = Verdict::loss, out.plies = out.refuted;
  return out;
}

}  // namespace hexo::threat

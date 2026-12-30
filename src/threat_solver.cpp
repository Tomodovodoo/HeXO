#include "threat_solver.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <utility>

namespace hexo::threat {
namespace {

constexpr std::uint32_t infinite = 1u << 30;
constexpr int deepest = 48;                         // attacking turns in one line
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

template <int axis>
void gaps(unsigned line, Word own, Word windows, Fours& out) {
  for (; windows; windows &= windows - 1) {
    const unsigned s = std::countr_zero(windows);
    const unsigned hole = ~unsigned(std::rotr(own, int(s))) & six;
    out.add({cell<axis>(line, s + std::countr_zero(hole)), cell<axis>(line, s + std::bit_width(hole) - 1)});
  }
}

}  // namespace

void Board::put(Id c, int p) {
  axes([&]<int axis>() {
    const Spot s = spot<axis>(c);
    Line& line = lines[axis][s.line];
    line.side[p].put(s.at);
    const Word bit = Word{1} << s.line;
    const auto mark = [bit](Word& set, Word windows) { set = windows ? set | bit : set & ~bit; };
    for (int q = 0; q < 2; ++q)
      mark(at.four[q][axis], line.four(q)), mark(at.three[q][axis], line.three(q)), mark(at.two[q][axis], line.two(q));
    return false;
  });
  at.hash ^= mix(Word(c) << 1 | Word(p));
}

void Board::lift(Id c, int p) {
  axes([&]<int axis>() {
    const Spot s = spot<axis>(c);
    lines[axis][s.line].side[p].lift(s.at);
    return false;
  });
}

void Board::put(const Id (&attack)[2], const Id (&answer)[2], int p, Turn& turn) {
  Word touched[3]{};
  const auto add = [&](Id c, int q) {
    axes([&]<int axis>() {
      const Spot s = spot<axis>(c);
      Line::Side& side = lines[axis][s.line].side[q];
      auto& kept = turn.kept[turn.size++];
      static_assert(sizeof side == sizeof kept.was);
      kept.side = &side;
      std::memcpy(kept.was, &side, sizeof side);
      side.put(s.at);
      touched[axis] |= Word{1} << s.line;
      return false;
    });
    at.hash ^= mix(Word(c) << 1 | Word(q));
  };
  for (const Id c : attack)
    if (c != none) add(c, p);
  for (const Id c : answer) add(c, !p);
  axes([&]<int axis>() {
    Word four = 0, three = 0, two = 0, theirs = 0;
    for (Word left = touched[axis]; left; left &= left - 1) {
      const unsigned i = std::countr_zero(left);
      const Line& line = lines[axis][i];
      const Word open = line.side[!p].none();
      four |= Word((line.side[p].four() & open) != 0) << i;
      three |= Word((line.side[p].three() & open) != 0) << i;
      two |= Word((line.side[p].two() & open) != 0) << i;
      theirs |= Word(line.four(!p) != 0) << i;
    }
    const auto renew = [&](Word& set, Word lines) { set = (set & ~touched[axis]) | lines; };
    renew(at.four[p][axis], four), renew(at.three[p][axis], three), renew(at.two[p][axis], two);
    renew(at.four[!p][axis], theirs);
    return false;
  });
}

void Board::take(const Turn& turn) {
  for (int i = turn.size; i-- > 0;) std::memcpy(turn.kept[i].side, turn.kept[i].was, sizeof turn.kept[i].was);
  at = turn.before;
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
  pool_.clear();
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
      gaps<axis>(i, line.side[p].stones, line.four(p), out);
    }
    return false;
  });
}

// The fours p would have after adding a and b, without touching the board.
void Solver::after(int p, Id a, Id b, Fours& out) const {
  axes([&]<int axis>() {
    const Spot sa = spot<axis>(a), sb = spot<axis>(b == none ? a : b);
    for (Word lines = board_.at.four[p][axis] | Word{1} << sa.line | Word{1} << sb.line; lines; lines &= lines - 1) {
      const unsigned i = std::countr_zero(lines);
      const Line& line = board_.lines[axis][i];
      Word own = line.side[p].stones, one = 0, both = 0;
      if (i == sa.line) own |= Word{1} << sa.at, one = holding(sa.at);
      if (i == sb.line && b != none) {
        own |= Word{1} << sb.at;
        both = one & holding(sb.at), one |= holding(sb.at);
      }
      gaps<axis>(i, own, line.four(p) | (line.three(p) & one) | (line.two(p) & both), out);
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
    const Line& line = board_.lines[axis][s.line];
    if (!(near(line.three(p), s.at) & six)) gain += std::popcount(near(own == 2 ? line.two(p) : line.one(p), s.at) & six);
    return false;
  });
  return gain;
}

void Solver::scan(int p, bool gains) {
  makers_ = 0;
  axes([&]<int axis>() {
    for (Word lines = board_.at.three[p][axis]; lines; lines &= lines - 1) {
      const unsigned i = std::countr_zero(lines);
      const Line& line = board_.lines[axis][i];
      const Word three = line.three(p);
      for (Word cells = covered(three) & ~line.side[p].stones; cells; cells &= cells - 1) {
        const unsigned at = std::countr_zero(cells);
        const Id c = cell<axis>(i, at);
        const unsigned block = shared(near(three, at) & six, near(line.side[p].stones, at));
        std::uint8_t& slot = slot_[c];
        if (slot == absent) {
          if (makers_ == most) continue;
          slot = std::uint8_t(makers_);
          maker_[makers_++] = {c, {0, 0, 0}, 0, 0, {none, none}};
        }
        Maker& m = maker_[slot];
        m.need[axis] = block ? 1 : 2;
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

// What p must answer first. False when it cannot.
bool Solver::threat(int p, int stones, Cover& out) const {
  out = {};
  if (!board_.fours(!p)) return true;
  Fours fours;
  list(!p, fours);
  if (fours.full()) return false;
  // A gap past the frame can stand for two cells at once.
  for (const Four f : fours.all())
    if (!inside(f.x) || !inside(f.y)) return false;
  out = cover(fours.all());
  return out.number <= stones;
}

// Calls visit(a, b, cover) for the turns after which p's fours need `want` or more blocks, until
// it returns true. No such turn may already win on the spot. With want == 3 the search is
// complete; with want == 2 it is complete but for the free partners of a stone that needs none.
template <int want, class Visit>
bool Solver::turns(int p, int stones, const Cover& threat, Visit&& visit) {
  scan(p, want == 2);
  const bool found = stones == 2 && !threat.number ? unforced<want>(p, visit) : forced<want>(p, stones, threat, visit);
  forget();
  return found;
}

template <int want, class Visit>
bool Solver::unforced(int p, Visit&& visit) {
  Fours fours;
  const auto test = [&](Id a, Id b) {
    fours.size = 0;
    after(p, a, b, fours);
    const Cover c = cover(fours.all());
    return c.number >= want && visit(a, b, c);
  };

  // A maker and a second stone that only together finish a four: b lies in a window of two
  // through a. All fours on that line then hold a, so `shared` settles them.
  for (int i = 0; i < makers_; ++i) {
    const Maker& a = maker_[i];
    if (a.total > 2) {  // enough alone; any gap serves as the partner
      fours.size = 0;
      after(p, a.cell, none, fours);
      if (test(a.cell, fours.at[0].x)) return true;
    }
    const bool found = axes([&]<int axis>() {
      const int rest = a.total - a.need[axis];
      if (want == 3 && !rest) return false;  // one line never needs more than two around one stone
      const Spot s = spot<axis>(a.cell);
      const Line& line = board_.lines[axis][s.line];
      const unsigned two = near(line.two(p), s.at) & six;
      if (!two) return false;
      const unsigned three = near(line.three(p), s.at) & six, own = near(line.side[p].stones, s.at);
      for (unsigned left = spread(two) & ~own & ~centre; left; left &= left - 1) {
        const unsigned k = std::countr_zero(left);
        const Id b = cell<axis>(s.line, s.at + k - 5);
        if (slot_[b] != absent) {
          if (want == 3 && test(a.cell, b)) return true;
          continue;
        }
        const int need = shared(three | (two & with[k]), own | 1u << k) ? 1 : 2;
        if (rest + need >= want && test(a.cell, b)) return true;
      }
      return false;
    });
    if (found) return true;
  }

  // Two makers. Apart, each with one line that one cell can stop, they need two blocks exactly
  // when no cell stops both. The answers are then one of each, unless a block of one also lies on
  // the line of the other: it may stop some of those fours and leave its partner more choice.
  const auto crosses = [](const Maker& a, const Maker& b) {
    const int axis = b.need[0] ? 0 : b.need[1] ? 1 : 2;
    const unsigned line = lane(axis, b.cell);
    return lane(axis, a.block[0]) == line || lane(axis, a.block[1]) == line;
  };
  for (int i = 0; i < makers_; ++i) {
    const Maker& a = maker_[i];
    for (int j = i + 1; j < makers_; ++j) {
      const Maker& b = maker_[j];
      const bool line = aligned(a.cell, b.cell);
      if (a.total + b.total > 2 || (line && want == 2)) {
        if (test(a.cell, b.cell)) return true;
        continue;
      }
      if (want == 3) {
        // Three disjoint gaps on one line take two separate fours around the middle one.
        if (line && axes([&]<int axis>() {
              const Spot s = spot<axis>(a.cell);
              return a.need[axis] && b.need[axis] && s.line == spot<axis>(b.cell).line &&
                     std::popcount(board_.lines[axis][s.line].side[p].stones) >= 6;
            }) && test(a.cell, b.cell))
          return true;
        continue;
      }
      if (a.block[0] == b.block[0] || a.block[0] == b.block[1] || a.block[1] == b.block[0] || a.block[1] == b.block[1])
        continue;
      if (crosses(a, b) || crosses(b, a)) {
        if (test(a.cell, b.cell)) return true;
        continue;
      }
      Cover c;
      c.number = 2;
      for (int x = 0; x < (a.block[0] == a.block[1] ? 1 : 2); ++x)
        for (int y = 0; y < (b.block[0] == b.block[1] ? 1 : 2); ++y)
          c.pair[c.pairs][0] = a.block[x], c.pair[c.pairs++][1] = b.block[y];
      if (visit(a.cell, b.cell, c)) return true;
    }
  }
  if constexpr (want == 3) return false;

  // Neither stone makes a four alone. Every new four then holds both, so nothing may be left
  // open between them, and both sides need a window of their own.
  if (axes([&]<int axis>() {
        for (Word lines = board_.at.two[p][axis]; lines; lines &= lines - 1) {
          const unsigned i = std::countr_zero(lines);
          const Line& line = board_.lines[axis][i];
          const Word two = line.two(p), stones = line.side[p].stones;
          if (!(two & (std::rotr(two, 2) | std::rotr(two, 3) | std::rotr(two, 4)))) continue;
          for (Word left = covered(two) & ~stones; left; left &= left - 1) {
            const unsigned at = std::countr_zero(left);
            const unsigned k = 6 + std::countr_one(std::rotr(stones, int(at) + 1));
            if (k > 10) continue;
            const unsigned windows = near(two, at) & six & with[k];
            if (!windows || shared(windows, near(stones, at) | 1u << k)) continue;
            const Id a = cell<axis>(i, at), b = cell<axis>(i, at + k - 5);
            if (slot_[a] == absent && slot_[b] == absent && test(a, b)) return true;
          }
        }
        return false;
      }))
    return true;

  // A stone that needs two blocks by itself leaves the other one free.
  if (std::none_of(maker_.begin(), maker_.begin() + makers_, [](const Maker& m) { return m.total == 2; })) return false;
  Idle idle;
  develop(p, idle);
  for (int i = 0; i < makers_; ++i)
    if (maker_[i].total == 2)
      for (int k = 0; k < idle.size; ++k)
        if (test(maker_[i].cell, idle.at[k].second)) return true;
  return false;
}

// Where a stone the fours do not need does most: the cells that open the most new threes, and after those the ones
// that open the most new twos. A lone open three wins with such a stone and not without.
void Solver::develop(int p, Idle& out) const {
  Cells seen;
  const auto add = [&]<int own>() {
    const int first = out.size;
    axes([&]<int axis>() {
      for (Word lines = own == 2 ? board_.at.two[p][axis] : ~Word{0}; lines; lines &= lines - 1) {
        const unsigned i = std::countr_zero(lines);
        const Line& line = board_.lines[axis][i];
        for (Word left = covered(own == 2 ? line.two(p) : line.one(p)) & ~line.side[p].stones; left; left &= left - 1) {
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

// One stone left, or fours of the opponent's to answer: few candidates, each tested in full.
template <int want, class Visit>
bool Solver::forced(int p, int stones, const Cover& threat, Visit&& visit) {
  Fours fours;
  const auto test = [&](Id a, Id b) {
    fours.size = 0;
    after(p, a, b, fours);
    const Cover c = cover(fours.all());
    return c.number >= want && visit(a, b, c);
  };
  if (stones == 1) {
    if (threat.number) {
      for (int i = 0; i < threat.singles; ++i)
        if (test(threat.single[i], none)) return true;
      return false;
    }
    Cells tried;
    if (board_.fours(p)) {
      Fours open;
      list(p, open);
      for (const Four f : open.all())
        for (const Id c : {f.x, f.y})
          if (!tried.has(c)) {
            tried.add(c);
            if (test(c, none)) return true;
          }
    }
    for (int i = 0; i < makers_; ++i)
      if ((maker_[i].total >= want || board_.fours(p)) && !tried.has(maker_[i].cell) && test(maker_[i].cell, none))
        return true;
    if (want == 3 || !board_.fours(p)) return false;
    // The first stone may have done it already.
    fours.size = 0;
    list(p, fours);
    if (cover(fours.all()).number < want) return false;
    Idle idle;
    develop(p, idle);
    for (int k = 0; k < idle.size; ++k)
      if (!tried.has(idle.at[k].second) && test(idle.at[k].second, none)) return true;
    return false;
  }
  for (int i = 0; i < threat.pairs; ++i)
    if (test(threat.pair[i][0], threat.pair[i][1])) return true;
  for (int i = 0; i < threat.singles; ++i) {
    const Id a = threat.single[i];
    Cells tried;
    tried.add(a);
    for (int j = 0; j < makers_; ++j)
      if (!tried.has(maker_[j].cell)) {
        tried.add(maker_[j].cell);
        if (test(a, maker_[j].cell)) return true;
      }
    if (axes([&]<int axis>() {
          const Spot s = spot<axis>(a);
          const Line& line = board_.lines[axis][s.line];
          for (unsigned left = spread(near(line.two(p), s.at) & six) & ~near(line.side[p].stones, s.at) & view; left; left &= left - 1) {
            const Id b = cell<axis>(s.line, s.at + std::countr_zero(left) - 5);
            if (tried.has(b)) continue;
            tried.add(b);
            if (test(a, b)) return true;
          }
          return false;
        }))
      return true;
    if (want == 3) continue;
    fours.size = 0;
    after(p, a, none, fours);
    if (cover(fours.all()).number < want) continue;
    Idle idle;
    develop(p, idle);
    for (int k = 0; k < idle.size; ++k)
      if (!tried.has(idle.at[k].second) && test(a, idle.at[k].second)) return true;
  }
  return false;
}

// ---------------------------------------------------------------------------------------------
// Search

// First guesses at the work left, fitted on 1,878 leaves to win the most within 24 to 400 nodes. A position is nearer to
// a win, and further from having no attacks, with more stones that make a four (makers), more of them that need two
// blocks (strong) and more lines with open twos.
struct Quiet {
  static constexpr int pn = 96, maker = 4, strong = 20, twos = 1, answer = 64;  // answer: must meet a four first
  static constexpr int dn = 16, more_maker = 36, more_strong = 30, more_twos = 10;
};
// The same for each reply to an attack, by the threes that the attack opens. `known`: it won in a sibling position.
struct Reply {
  static constexpr int pn = 16, gain = 13, enough = 6, dn = 1, known_pn = 8, known_dn = 40;
};

constexpr Id trace(const Id* stone) { return Id((stone[0] ^ stone[1]) * 0x9e5u + stone[0] + stone[1]) & 4095; }

// Without attacks left is a verdict on the list of free stones too, so each length has entries of its own.
Word Solver::key(int p, int stones) const {
  return board_.at.hash ^ mix(Word{1} << 32 | Word(idle_) << 8 | Word(p) << 1 | Word(stones - 1));
}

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
    if (entry.work >= pair[0].work) pair[1] = pair[0], into = pair;
    else pair[0].work -= pair[0].work / 8, into = pair + 1;
  }
  *into = entry;
}

Solver::Look Solver::look(int p, int stones, Attack& out) {
  if (board_.fours(p)) {
    Fours fours;
    list(p, fours);
    for (const Four f : fours.all())
      if (inside(f.x) && inside(f.y) && f.x == f.y) return out.stone[0] = f.x, out.stone[1] = none, Look::done;
    for (const Four f : fours.all())
      if (stones == 2 && inside(f.x) && inside(f.y)) return out.stone[0] = f.x, out.stone[1] = f.y, Look::done;
  }
  Cover must;
  if (!threat(p, stones, must)) return Look::lost;
  const bool found = turns<3>(p, stones, must, [&](Id a, Id b, const Cover&) {
    if (!inside(a) || (b != none && !inside(b))) return false;
    out.stone[0] = a, out.stone[1] = b;
    return true;
  });
  return found ? Look::fork : Look::quiet;
}

// First numbers for a position the attacker is to move in, two stones left.
Solver::Numbers Solver::glance(int p) {
  ++spent_;
  if (const Entry* e = find(key(p, 2))) return e->now;
  Attack attack;
  switch (look(p, 2, attack)) {
    case Look::lost: return {infinite, 0};
    case Look::quiet: {
      int strong = 0, twos = 0;
      for (int i = 0; i < makers_; ++i) strong += maker_[i].total > 1;
      for (const Word w : board_.at.two[p]) twos += std::popcount(w);
      const int pn = Quiet::pn + Quiet::answer * board_.fours(!p) - Quiet::maker * makers_ - Quiet::strong * strong - Quiet::twos * twos;
      const int dn = Quiet::dn + Quiet::more_maker * makers_ + Quiet::more_strong * strong + Quiet::more_twos * twos;
      return {std::uint32_t(std::max(1, pn)), std::uint32_t(dn)};
    }
    default: return {0, infinite};
  }
}

// Appends the attacks of a position to the pool.
void Solver::expand(int p, int stones) {
  ++spent_;
  Cover must;
  if (!threat(p, stones, must)) return;
  const auto gain = [&](Id s) { return s == none ? 0 : slot_[s] != absent ? int(maker_[slot_[s]].gain) : potential<2>(p, s); };
  turns<2>(p, stones, must, [&](Id a, Id b, const Cover& c) {
    if (!inside(a) || (b != none && !inside(b))) return false;
    Attack attack{{a, b}, {}, 0, 0, {0, infinite}, {}};
    if (c.number == 2) {
      attack.replies = std::uint8_t(c.pairs);
      const bool known = won_.has(trace(attack.stone));
      const int pn = known ? Reply::known_pn : Reply::pn + Reply::gain * (Reply::enough - std::min(gain(a) + gain(b), Reply::enough));
      for (int i = 0; i < c.pairs; ++i) {
        if (!inside(c.pair[i][0]) || !inside(c.pair[i][1])) return false;
        attack.reply[i][0] = c.pair[i][0], attack.reply[i][1] = c.pair[i][1];
        attack.each[i] = {std::uint32_t(pn), std::uint32_t(known ? Reply::known_dn : Reply::dn)};
      }
      attack.now = {std::uint32_t(pn * c.pairs), attack.each[0].dn};
    }
    pool_.push_back(attack);
    return false;
  });
}

Solver::Numbers Solver::visit(int p, int stones, Numbers limit, int depth) {
  Entry entry{key(p, stones), {infinite, 0}, {none, none}, 0, 0, 0, age_};
  const std::uint32_t start = spent_;
  std::size_t base = pool_.size(), end = base;
  bool kept = false;
  if (const Entry* e = find(entry.key)) {
    if (!e->now.pn || !e->now.dn || e->now.pn >= limit.pn || e->now.dn >= limit.dn) return e->now;
    if (e->count && e->age == age_) base = e->first, end = base + e->count, kept = true;
  }
  if (!kept) {
    if (depth < deepest) expand(p, stones);
    end = pool_.size();
    kept = end <= room() && end - base <= 0xffff;
    if (!kept) entry.age = 0;
  }
  const bool drop = entry.age == 0;

  Numbers& now = entry.now;
  std::size_t best = base;
  while (end > base) {
    std::uint32_t second = infinite;
    std::uint64_t dn = 0;
    now.pn = infinite;
    for (std::size_t i = base; i < end; ++i) {
      const Numbers n = pool_[i].now;
      dn += n.dn;
      if (n.pn < now.pn) second = now.pn, now.pn = n.pn, best = i;
      else second = std::min(second, n.pn);
    }
    now.dn = std::uint32_t(std::min<std::uint64_t>(dn, infinite));
    if (!now.pn || !now.dn || now.pn >= limit.pn || now.dn >= limit.dn || spent_ >= allowed_) break;

    Attack a = pool_[best];  // the pool moves while the search is below
    int i = a.seen;
    Numbers inner{};
    if (i == a.replies) {
      std::uint32_t next = infinite;
      i = 0;
      for (int j = 1; j < a.replies; ++j)
        if (a.each[j].dn < a.each[i].dn) next = a.each[i].dn, i = j;
        else next = std::min(next, a.each[j].dn);
      const std::uint32_t pn = std::min(limit.pn, second + second / 4 + 1);
      const std::uint32_t dnmax = limit.dn >= infinite ? infinite : limit.dn - now.dn + a.now.dn;
      inner = {std::min(infinite, pn - (a.now.pn - a.each[i].pn)), std::min(dnmax, next + next / 4 + 1)};
    }
    Board::Turn turn(board_.at);
    board_.put(a.stone, a.reply[i], p, turn);
    a.each[i] = inner.pn ? visit(p, 2, inner, depth + 1) : (++a.seen, glance(p));
    board_.take(turn);
    a.now = {0, infinite};
    for (int k = 0; k < a.replies; ++k) {
      a.now.pn = std::min(infinite, a.now.pn + a.each[k].pn);
      a.now.dn = std::min(a.now.dn, a.each[k].dn);
    }
    if (!a.now.dn) a.now.pn = infinite;
    if (!a.now.pn) won_.add(trace(a.stone));
    pool_[best] = a;
  }
  if (end > base) entry.stone[0] = pool_[best].stone[0], entry.stone[1] = pool_[best].stone[1];
  entry.work = spent_ - start + 1;
  if (drop) pool_.resize(base);
  else entry.first = std::uint32_t(base), entry.count = std::uint16_t(end - base);
  store(entry);
  return now;
}

// A few free stones find most wins soonest. When those run dry or have had `ample` nodes, many follow if the budget
// has more. `width` other than zero is the one length to use.
bool Solver::prove(int p, int stones, std::uint32_t nodes, int width) {
  constexpr std::uint32_t ample = 4096;
  const std::uint32_t end = spent_ + nodes;
  const bool widen = !width && nodes >= ample;
  idle_ = width ? width : Idle::few;
  Attack attack;
  ++spent_;
  const Look now = look(p, stones, attack);
  if (now != Look::quiet) return now != Look::lost;
  if (pool_.size() > room() / 2) {  // start the pool afresh, which old entries must notice
    pool_.clear();
    if (!++age_) {
      for (Entry& e : table_) e.age = 0;
      age_ = 1;
    }
  }
  allowed_ = widen ? std::min(end, spent_ + ample) : end;
  if (!visit(p, stones, {infinite, infinite}, 0).pn) return true;
  if (!widen || spent_ >= end) return false;
  idle_ = Idle::room, allowed_ = end;
  return !visit(p, stones, {infinite, infinite}, 0).pn;
}

// Plays a proved win out against every answer, trusting nothing but the board. The table only
// suggests the attacks. Collects what extra defending stones would have to touch.
bool Solver::replay(int p, int stones, Proof& proof, int depth) {
  Attack attack;
  ++spent_;
  const Look now = look(p, stones, attack);
  if (now == Look::lost || depth > deepest) return false;
  if (now == Look::quiet) {
    const Word k = key(p, stones);
    const Entry* e = find(k);
    if (!e || e->now.pn || e->stone[0] == none) {  // pushed out of the table: find it again with what is left
      allowed_ = std::max(allowed_, spent_ + 256);
      if (visit(p, stones, {infinite, infinite}, depth).pn) return false;
      e = find(k);
      if (!e || e->now.pn || e->stone[0] == none) return false;
    }
    attack.stone[0] = e->stone[0], attack.stone[1] = e->stone[1];
  }
  if (!depth) proof.stone[0] = attack.stone[0], proof.stone[1] = attack.stone[1];
  int placed = 0;
  for (const Id s : attack.stone)
    if (s != none) {
      if (!board_.empty(s) || !inside(s)) return false;  // the table may know it from another frame
      proof.zone.cells.add(s), ++placed;
    }
  if (now == Look::done) {
    proof.plies = std::max(proof.plies, placed);
    return true;
  }
  if (placed != stones) return false;

  const Board::Summary before = board_.at;
  for (const Id s : attack.stone)
    if (s != none) board_.put(s, p);
  Fours fours;
  list(p, fours);
  const Cover all = cover(fours.all());
  bool sound = all.number >= 2 && !fours.full() && !board_.fours(!p);
  int plies = 0;
  if (sound) {
    // Fours the answers do not depend on need no protection. Fewer fours only admit more answers,
    // so an equal count means the same answers.
    for (int i = fours.size; i-- > 0;) {
      const Four f = fours.at[i];
      fours.at[i] = fours.at[--fours.size];
      const Cover fewer = cover(fours.all());
      if (fewer.number != all.number || (all.number == 2 && fewer.pairs != all.pairs))
        fours.at[fours.size++] = fours.at[i], fours.at[i] = f;
    }
    for (const Four f : fours.all()) proof.zone.cells.add(f.x), proof.zone.cells.add(f.y);
    // An extra stone in a window of three, or two in a window of two, would let the defender win
    // here instead of answering. Another turn does not have the stones on trial, so they do not count.
    axes([&]<int axis>() {
      const auto tried = [&](int k, unsigned line) {
        const Spot s = spot<axis>(tried_[k]);
        return tried_[k] != none && s.line == line ? holding(s.at) : 0;
      };
      for (Word lines = board_.at.three[!p][axis]; lines; lines &= lines - 1) {
        const unsigned i = std::countr_zero(lines);
        const Line& line = board_.lines[axis][i];
        const Word three = line.three(!p), a = tried(0, i), b = tried(1, i);
        for (Word left = covered(three & ~(a | b)) & ~line.side[!p].stones; left; left &= left - 1)
          proof.zone.cells.add(cell<axis>(i, std::countr_zero(left)));
        proof.zone.pairs[axis][i] |= three & (a ^ b);
      }
      for (Word lines = board_.at.two[!p][axis]; lines; lines &= lines - 1) {
        const unsigned i = std::countr_zero(lines);
        proof.zone.pairs[axis][i] |= board_.lines[axis][i].two(!p) & ~(tried(0, i) | tried(1, i));
      }
      return false;
    });
    if (all.number == 3) {
      // Any answer leaves a four open; one gap to fill, or two.
      Fours single;
      for (const Four f : fours.all())
        if (f.x == f.y) single.add(f);
      plies = cover(single.all()).number == 3 ? 3 : 4;
    }
    const int outer = proof.plies;
    for (int i = 0; i < (all.number == 2 ? all.pairs : 0) && sound; ++i) {
      const Board::Summary here = board_.at;
      for (const Id s : all.pair[i]) board_.put(s, !p);
      proof.plies = 0;
      sound = replay(p, 2, proof, depth + 1);
      plies = std::max(plies, 2 + proof.plies);
      for (const Id s : all.pair[i]) board_.lift(s, !p);
      board_.at = here;
    }
    proof.plies = std::max(outer, stones + plies);
  }
  for (const Id s : attack.stone)
    if (s != none) board_.lift(s, p);
  board_.at = before;
  return sound;
}

bool Solver::settle(int p, int stones, std::uint32_t nodes, Proof& proof, int width) {
  const std::uint32_t end = spent_ + nodes;
  if (!prove(p, stones, nodes, width)) return false;
  allowed_ = end;
  proof = {};
  return replay(p, stones, proof, 0);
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

std::vector<Cell> Solver::line(int winner, int player, int remaining, int plies, std::uint32_t nodes) {
  std::vector<Cell> out;
  const std::size_t start = placed_.size();
  const auto put = [&](Cell c, int owner) { play(c, owner), out.push_back(c); };
  bool over = false;
  for (; !over && !outside_; player = !player, remaining = 2) {
    if (player == winner) {
      const Report turn = attack(winner, remaining, nodes);
      if (turn.verdict != Verdict::win || turn.plies > plies - int(out.size())) break;
      for (int i = 0; i < turn.stones; ++i) put(turn.move[i], winner);
      over = turn.plies == turn.stones;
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
        const int left = attack(winner, 2, nodes).plies;
        undo(), undo();
        if (left > longest) longest = left, answer[0] = pair[0], answer[1] = pair[1];
      }
    } else {
      for (const Four f : fours.all())
        if (f.x != fours.at[0].x && f.y != fours.at[0].x) answer[1] = real(f.x);
    }
    for (const Cell c : answer) put(c, player);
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
      if (s != none) board_.lift(s, player);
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

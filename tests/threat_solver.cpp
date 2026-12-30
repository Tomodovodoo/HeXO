// Checks src/threat_solver.cpp piece by piece against the slow rules in threat_reference.hpp.
// threat_solver [seed] [rounds]
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <tuple>
#include <utility>
#include <vector>
#define private public
#include "../src/threat_solver.cpp"
#undef private
#include "threat_reference.hpp"

using namespace hexo::threat;
using namespace reference;

namespace {

Point point(const Solver& s, Id c) {
  const Cell r = s.real(c);
  return {r.q, r.r};
}

// A position that fails a check, for a closer look.
void show(const Position& at) {
  for (const auto& [c, p] : at.order) std::printf("(%lld,%lld,%d) ", c.first, c.second, p);
  std::printf("\n");
}

// ---------------------------------------------------------------------------------------------

bool same(const Board& a, const Board& b) { return !std::memcmp(a.lines, b.lines, sizeof a.lines); }

void board(std::mt19937_64& rng) {
  for (int round = 0; round < 200; ++round) {
    const Position at = scatter(rng, 4 + int(rng() % 40), 6 + int(rng() % 5));
    Solver s(4);
    at.load(s);
    CHECK(s.fits());
    std::map<std::tuple<int, int, int>, int> want[2];
    for (int p = 0; p < 2; ++p)
      at.ref.windows(p, [&](int axis, Point first, int own, const std::vector<Point>&) {
        const unsigned q = first.first & 63, r = first.second & 63;
        const unsigned line = axis == 0 ? r : axis == 1 ? q : (q + r) & 63, bit = axis == 1 ? r : q;
        want[p][{axis, int(line), int(bit)}] = own;
      });
    for (int p = 0; p < 2; ++p)
      for (int axis = 0; axis < 3; ++axis)
        for (int line = 0; line < 64; ++line) {
          const Track& l = s.board_.lines[axis][line];
          const Open open = l.open(p);
          CHECK((s.board_.at.four[p][axis] >> line & 1) == (open.four != 0));
          CHECK((s.board_.at.three[p][axis] >> line & 1) == (open.three != 0));
          CHECK((s.board_.at.two[p][axis] >> line & 1) == (open.two != 0));
          CHECK(l.none(p) == open.none && l.one(p) == open.one && l.two(p) == open.two && l.three(p) == open.three && l.four(p) == open.four);
          CHECK(!l.six(p));
          for (int bit = 0; bit < 64; ++bit) {
            const auto i = want[p].find({axis, line, bit});
            const int own = i == want[p].end() ? 0 : i->second;
            CHECK((open.four >> bit & 1) == (own >= 4));
            CHECK((open.three >> bit & 1) == (own == 3));
            CHECK((open.two >> bit & 1) == (own == 2));
            CHECK((open.one >> bit & 1) == (own == 1));
            CHECK((open.none >> bit & 1) == !(std::rotr(l.stones[0] | l.stones[1], bit) & 63));
          }
        }
    while (!s.placed_.empty()) s.undo();
    CHECK(!s.board_.at.hash && same(s.board_, Board{}));
  }
}

bool same(const Solver::View& a, const Solver::View& b) { return !std::memcmp(&a, &b, sizeof a); }

// Attacks and halves of them with all their answers at once, up to five deep: the board and what a search reads of it against stones put down
// one by one, and the lines where the defender may have a four against every choice it had.
void together(std::mt19937_64& rng) {
  int turns = 0, fours = 0;
  for (int round = 0; round < 6000; ++round) {
    const Position at = scatter(rng, 8 + int(rng() % 24), 4 + int(rng() % 4));
    if (at.ref.six(0) || at.ref.six(1)) continue;
    Solver s(4);
    at.load(s), s.frame();
    const int p = int(rng() % 2), stones = 1 + int(rng() % 2);
    const Board start = s.board_;
    Board one = start;
    s.enter(p);
    std::vector<Solver::View> before;
    for (int depth = 0; depth < 5; ++depth) {
      std::array<Id, 2> turn;
      if (s.view_.first == none && s.look(p, depth ? 2 : stones, turn) != Solver::Look::quiet) break;
      s.pool_.clear(), s.value_.clear(), s.expand(p, depth ? 2 : stones);
      if (s.pool_.empty()) break;
      const auto a = s.pool_[rng() % s.pool_.size()];
      before.push_back(s.view_);
      s.make(a, p, s.hash(a, p));
      for (const Id c : a.stone)
        if (c != none) one.put(c, p);
      a.each([&](Id c) { one.put(c, !p); });
      CHECK(same(one, s.board_) && one.at.hash == s.view_.hash);
      for (int axis = 0; axis < 3; ++axis) {
        CHECK(!one.at.four[p][axis] && !s.view_.four[axis]);
        CHECK(one.at.three[p][axis] == s.view_.three[axis] && one.at.two[p][axis] == s.view_.two[axis]);
        CHECK(one.at.three[!p][axis] == s.view_.danger[axis]);
      }
      axes([&]<int axis>() {
        for (unsigned i = 0; i < 64; ++i) {
          bool four = false;
          for (unsigned first = 0; first < 64; ++first) {
            int own = 0;
            bool open = true;
            for (unsigned k = 0; k < 6; ++k) {
              const unsigned bit = (first + k) & 63;
              own += start.lines[axis][i].stones[!p] >> bit & 1, open = open && !(one.lines[axis][i].stones[p] >> bit & 1);
            }
            for (int d = 0; d < s.depth_; ++d) {
              bool front = false, back = false;
              const auto holds = [&](Id c) { return spot<axis>(c).line == i && ((spot<axis>(c).at - first) & 63) < 6; };
              s.path_[d].first([&](Id c) { front |= holds(c); }), s.path_[d].second([&](Id c) { back |= holds(c); });
              own += front + back;
            }
            four |= open && own > 3;
          }
          CHECK((s.view_.theirs[axis] >> i & 1) == four), fours += four;
        }
        return false;
      });
      ++turns;
    }
    for (; !before.empty(); before.pop_back()) s.take(before.back());
    CHECK(same(start, s.board_) && !std::memcmp(&start.at, &s.board_.at, sizeof start.at));
    const Solver::View now = s.view_;
    s.enter(p);
    CHECK(same(now, s.view_));
  }
  CHECK(turns > 1000 && fours > 100);
}

void covers(std::mt19937_64& rng) {
  for (int round = 0; round < 200000; ++round) {
    const int cells = 2 + int(rng() % 7), n = 1 + int(rng() % 6);
    std::vector<Four> fours;
    std::vector<std::vector<Point>> want;
    for (int i = 0; i < n; ++i) {
      const Id a = Id(rng() % cells), b = Id(rng() % cells);
      fours.push_back({a, b});
      want.push_back(a == b ? std::vector<Point>{{a, 0}} : std::vector<Point>{{a, 0}, {b, 0}});
    }
    const Cover got = cover(fours);
    CHECK(got.number == Reference::number(want));
    std::set<Point> single;
    std::set<std::pair<Point, Point>> pairs;
    for (const auto& [a, b] : Reference::covers(want))
      if (a == b) single.insert(a);
    for (const auto& [a, b] : Reference::covers(want))
      if (!single.count(a) && !single.count(b)) pairs.insert({a, b});
    CHECK(int(single.size()) == got.singles && int(pairs.size()) == got.pairs);
    for (int i = 0; i < got.singles; ++i) CHECK(single.count({got.single[i], 0}));
    for (int i = 0; i < got.pairs; ++i) CHECK(pairs.count(std::minmax(Point{got.pair[i][0], 0}, Point{got.pair[i][1], 0})));
  }
}

struct Tally {
  int positions = 0, forks = 0, turns = 0, wins = 0, losses = 0, zones = 0, outside = 0, deepest = 0, strategies = 0, trials = 0, extra = 0, barren = 0, missed = 0;
};

// The static forks and forcing turns against every pair of cells that could matter.
void turns(std::mt19937_64& rng, int rounds, Tally& tally) {
  for (int round = 0; round < rounds; ++round) {
    const Position at = scatter(rng, 5 + int(rng() % 14), 4 + int(rng() % 3));
    for (int p = 0; p < 2; ++p)
      for (int stones = 1; stones <= 2; ++stones) {
        Solver s(4);
        at.load(s), s.frame();
        const auto own = at.ref.fours(p), other = at.ref.fours(!p);
        const bool done = std::any_of(own.begin(), own.end(), [&](const auto& f) { return int(f.size()) <= stones; });
        std::array<Id, 2> attack;
        s.enter(p);
        const auto look = s.look(p, stones, attack);
        CHECK((look == Solver::Look::done) == done);
        if (done) continue;
        CHECK((look == Solver::Look::lost) == (Reference::number(other) > stones));
        if (look == Solver::Look::lost) continue;
        ++tally.positions;

        std::set<Point> cells;
        at.ref.windows(p, [&](int, Point, int n, const std::vector<Point>& gaps) {
          if (n >= 2) cells.insert(gaps.begin(), gaps.end());
        });
        for (const auto& f : other) cells.insert(f.begin(), f.end());
        std::set<std::pair<Point, Point>> want;
        std::map<Point, int> alone;
        bool fork = false;
        Reference ref = at.ref;
        for (const Point& a : cells) {
          ref.put(a, p);
          alone[a] = Reference::number(ref.fours(p));
          if (stones == 1) {
            if (Reference::number(ref.fours(!p)) == 0) {
              fork |= alone[a] >= 3;
              if (alone[a] == 2) want.insert({a, a});
            }
          } else
            for (const Point& b : cells) {
              if (!(a < b)) continue;
              ref.put(b, p);
              if (Reference::number(ref.fours(!p)) == 0) {
                const int n = Reference::number(ref.fours(p));
                fork |= n >= 3;
                if (n == 2) want.insert({a, b});
              }
              ref.pop();
            }
          ref.pop();
        }
        CHECK((look == Solver::Look::fork) == fork);
        if (fork) {
          ++tally.forks;
          for (const Id c : attack)
            if (c != none) ref.put(point(s, c), p);
          CHECK(Reference::number(ref.fours(p)) == 3 && ref.fours(!p).empty());
          continue;
        }
        // Every turn that is not made of two halves, and every half with each other one that it leaves.
        struct Turn {
          Id a, b;
          std::set<Point> front, back;
          bool half;
        };
        std::vector<Turn> whole;
        const auto cells_of = [&](const Solver::Attack& a, bool second) {
          std::set<Point> out;
          const auto add = [&](Id c) { out.insert(point(s, c)); };
          return second ? a.second(add) : a.first(add), out;
        };
        s.pool_.clear(), s.value_.clear(), s.expand(p, stones);
        for (const auto a : std::vector(s.pool_)) {
          if (!a.half()) {
            whole.push_back({a.stone[0], a.stone[1], cells_of(a, false), cells_of(a, true), false});
            continue;
          }
          const Solver::View before = s.view_;
          s.make(a, p, s.hash(a, p));
          s.pool_.clear(), s.value_.clear(), s.expand(p, 2);
          for (const auto& b : s.pool_) CHECK(b.half()), whole.push_back({a.stone[0], b.stone[0], cells_of(a, false), cells_of(b, false), true});
          s.take(before);
        }
        std::set<std::pair<Point, Point>> got;
        for (auto& [a, b, front, back, half] : whole) {
          const std::pair<Point, Point> turn = std::minmax(point(s, a), point(s, b == none ? a : b));
          const bool two = turn.first != turn.second;
          ref.put(turn.first, p);
          if (two) ref.put(turn.second, p);
          // Every answer has a cell of either group, and every cell is one of an answer, but for halves that stop fewer fours together.
          const auto made = ref.fours(p);
          std::set<Point> used;
          bool fits = ref.fours(!p).empty() && Reference::number(made) >= 2;
          for (const auto& [x, y] : Reference::covers(made))
            fits = fits && ((front.count(x) && back.count(y)) || (front.count(y) && back.count(x))), used.insert(x), used.insert(y);
          if (!half) front.merge(back), fits = fits && Reference::number(made) == 2 && back.empty() && front == used;
          if (!fits) {
            std::printf("player %d: (%lld,%lld) (%lld,%lld) in ", p, turn.first.first, turn.first.second, turn.second.first, turn.second.second), show(at);
            CHECK(!"the answers of an attack differ");
          }
          ref.pop();
          if (two) ref.pop();
          got.insert(turn), ++tally.turns;
        }
        // That there are none is known before they are listed, with few exceptions.
        if (look == Solver::Look::barren) CHECK(got.empty()), ++tally.barren;
        else tally.missed += got.empty();
        // A stone that needs two blocks alone may take any partner; only some are listed. The
        // same holds once the board's own fours need two.
        const bool loose = Reference::number(own) >= 2;
        for (const auto& turn : want)
          if (!got.count(turn)) CHECK(loose || alone[turn.first] >= 2 || alone[turn.second] >= 2);
        for (int c = 0; c < 4096; ++c) CHECK(s.slot_[c] == absent || (s.slot_[c] < s.makers_ && s.maker_[s.slot_[c]].cell == c));
      }
  }
}

std::vector<std::vector<Point>> turns(const Solver& s) {
  std::vector<std::vector<Point>> out;
  for (const auto& turn : s.turns()) {
    out.emplace_back();
    for (const Cell c : turn) out.back().push_back({c.q, c.r});
  }
  return out;
}

// The cells a win reports as its own: any one stone elsewhere, or any two, change nothing. The win may be one against all turns
// of one or two stones among some cells, and the stones elsewhere come in their place.
void zones(std::mt19937_64& rng, int rounds, Tally& tally) {
  for (int round = 0; round < rounds; ++round) {
    const Position all = scatter(rng, 6 + int(rng() % 12), 4 + int(rng() % 3));
    const int p = int(rng() % 2);
    Solver s(18);
    Position at;
    std::vector<Point> trial;
    Cells cells;
    for (const std::size_t size = rng() % 7; const auto& [c, q] : all.order)
      if (q != p && trial.size() < size && rng() % 2) cells.add(torus({c.first, c.second})), trial.push_back(c);
      else at.add(c, q);
    at.load(s), s.frame();
    const Board start = s.board_;
    const int stones = trial.size() < 2 ? 1 : 1 + int(rng() % 2);
    s.suppose(cells, stones, !p);
    Solver::Proof proof;
    const bool won = s.settle(p, 2, 300, proof);
    s.dismiss(!p);
    CHECK(same(start, s.board_) && !std::memcmp(&start.at, &s.board_.at, sizeof start.at));
    if (!won) continue;
    const auto line = turns(s);
    const auto touches = [&](Point x) { return proof.zone.cells.has(torus({x.first, x.second})); };
    const auto together = [&](Point x, Point y) {  // in a window of `pairs`
      for (int axis = 0; axis < 3; ++axis)
        for (int back = 0; back < 6; ++back) {
          const Point first = Reference::step(x, axis, -back);
          const unsigned q = first.first & 63, r = first.second & 63;
          const Word windows = proof.zone.pairs[axis][axis == 0 ? r : axis == 1 ? q : (q + r) & 63];
          for (int k = 0; k < 6; ++k)
            if (Reference::step(first, axis, k) == y && windows >> (axis == 1 ? r : q) & 1) return true;
        }
      return false;
    };
    // The turns on trial have lost, so none must pass for a defence.
    for (const Point& c : trial) {
      CHECK(!touches(c));
      for (const Point& d : trial) CHECK(stones == 1 || c == d || !together(c, d));
    }
    std::vector<Point> near = trial;
    for (const Point& c : at.ref.stones)
      for (int axis = 0; axis < 3; ++axis)
        for (int i = -5; i <= 5; ++i) {
          const Point x = Reference::step(c, axis, i);
          if (at.ref.at(x) < 0 && !touches(x)) near.push_back(x);
        }
    if (near.empty()) continue;
    ++tally.strategies, tally.trials += !trial.empty();
    for (int i = 0; i < 40; ++i) {
      std::vector<Point> extra{trial.empty() || i % 8 > 1 ? near[rng() % near.size()] : trial[rng() % trial.size()]};
      if (i % 2) {
        // Half the time on one line, where the two could share a window of `pairs`.
        const Point x = extra[0], y = i % 4 == 1 ? near[rng() % near.size()] : Reference::step(x, int(rng() % 3), int(rng() % 11) - 5);
        if (y == x || at.ref.at(y) >= 0 || touches(y) || together(x, y)) continue;
        extra.push_back(y);
      }
      for (const Point& c : extra) at.add(c, !p);
      // Finishing six outright is the mover's own win, which comes before any threat.
      const bool six = at.ref.six(!p);
      tally.extra += !six;
      if (!six && !follow(at, p, line, proof.plies)) {
        std::printf("player %d plies %d in ", p, proof.plies), show(at);
        CHECK(!"the line must survive stones outside its zone");
      }
      for (std::size_t k = 0; k < extra.size(); ++k) at.drop();
    }
  }
}

// Every claim of a report, replayed.
void report(Solver& s, Position& at, int player, int remaining, const Budget& budget, std::mt19937_64& rng, Tally& tally) {
  for (int p = 0; p < 2; ++p)
    if (at.ref.six(p)) return;
  at.load(s);
  if (!s.fits()) return;
  const Word hash = s.board_.at.hash;
  const Report r = s.analyse(player, remaining, budget);
  CHECK(s.board_.at.hash == hash);
  if (r.verdict == Verdict::win) {
    ++tally.wins, tally.deepest = std::max(tally.deepest, r.plies);
    CHECK(follow(at, player, turns(s), r.plies));     // the reported line, within its bound
    CHECK(wins(at, player, remaining, 1000, 20000));  // and a win found afresh
    return;
  }
  if (!r.threatened) return;
  std::set<Point> keep;
  for (const Cell c : r.keep) keep.insert({c.q, c.r});
  CHECK(keep.empty() == (r.verdict == Verdict::loss));
  if (keep.empty()) ++tally.losses, tally.deepest = std::max(tally.deepest, r.plies);
  std::set<Point> legal;
  for (const Point& c : at.ref.stones)
    for (int q = -8; q <= 8; ++q)
      for (int d = -8; d <= 8; ++d) {
        const Point x{c.first + q, c.second + d};
        if (distance(x, c) <= 8 && at.ref.at(x) < 0 && !keep.count(x)) legal.insert(x);
      }
  std::vector<Point> rest(legal.begin(), legal.end());
  // The cells near the action are the ones a wrong zone would miss.
  std::shuffle(rest.begin(), rest.end(), rng);
  std::stable_sort(rest.begin(), rest.end(), [&](Point a, Point b) {
    const auto heat = [&](Point x) {
      int n = 0;
      for (int axis = 0; axis < 3; ++axis)
        for (int i = -5; i <= 5; ++i) n += at.ref.at(Reference::step(x, axis, i)) >= 0;
      return n;
    };
    return heat(a) > heat(b);
  });
  ++tally.zones;
  const std::size_t tries = std::min<std::size_t>(rest.size(), 24);
  for (std::size_t i = 0; i < tries; ++i) {
    std::vector<Point> turn{rest[i]};
    if (remaining == 2) turn.push_back(rest[(i + 1 + rng() % (tries - 1)) % tries]);
    for (const Point& c : turn) at.add(c, player);
    CHECK(!at.ref.six(player));
    ++tally.outside;
    if (!wins(at, !player, 2, 1000, 20000)) {
      std::printf("outside (%lld,%lld) player %d remaining %d refuted %d in ", turn[0].first, turn[0].second, player, remaining, r.refuted), show(at);
      CHECK(!"a stone outside the kept cells must lose");
    }
    for (std::size_t k = 0; k < turn.size(); ++k) at.drop();
  }
}

// What a report says of the opponent's threat has to hold without a look at the mover's own chances.
Budget some(std::mt19937_64& rng) { return {rng() % 4 ? 200u : 0u, 200, 2000}; }

// Two groups about as far apart as the torus allows, and the same picture with one of them moved round to the other
// side. One solver sees both, so its table is wrong for one of them.
void seams(std::mt19937_64& rng, int rounds, Tally& tally) {
  Solver s(14);
  for (int round = 0; round < rounds; ++round) {
    const Position near = scatter(rng, 3 + int(rng() % 6), 3), far = scatter(rng, 3 + int(rng() % 6), 3);
    const int axis = int(rng() % 3), gap = 42 + int(rng() % 12), player = int(rng() % 2), remaining = 1 + int(rng() % 2);
    const Point from = far.order[0].first, to = near.order[0].first;
    const bool first = rng() % 2;
    for (const bool wide : {first, !first}) {
      Position at = near;
      bool free = true;
      for (const auto& [c, p] : far.order) {
        const Point x = Reference::step({to.first + c.first - from.first, to.second + c.second - from.second}, axis, wide ? gap : gap - 64);
        if (free = free && at.ref.at(x) < 0; free) at.add(x, p);
      }
      if (wide) at.axis = axis, at.gap = gap;
      if (free) report(s, at, player, remaining, some(rng), rng, tally);
    }
  }
}

// Three stones on one line win on an otherwise empty board, in 22 placements. Every turn up to the last makes a four with
// one stone and puts the other where it threatens nothing yet. The other side can still stop it if it moves first.
void threes(std::mt19937_64& rng, Tally& tally) {
  for (const int third : {2, 3}) {
    Position at;
    for (const Point& c : {Point{0, 0}, {1, 0}, {third, 0}}) at.add(c, 0);
    for (const Point& c : {Point{0, -8}, {-1, -15}}) at.add(c, 1);
    CHECK(wins(at, 0, 2, 22, 20000));
    Solver s(14);
    const int before = tally.zones;
    report(s, at, 1, 2, {64, 8192, 8192}, rng, tally);
    CHECK(tally.zones == before + 1 && !tally.losses);
  }
}

// A win that takes more kinds of free stones than a small budget looks at. Having searched it with one must not hide it.
void widening() {
  Position at;
  for (const auto& [c, p] : std::vector<std::pair<Point, int>>{{{0, 0}, 1}, {{0, -1}, 1}, {{0, -3}, 1}, {{-2, -2}, 0}, {{-3, -1}, 0}, {{2, -6}, 0}})
    at.add(c, p);
  Solver s(14);
  at.load(s);
  const Report small = s.attack(1, 2, 1000);
  CHECK(small.verdict == Verdict::unknown && small.nodes < 1000);
  CHECK(s.attack(1, 2, 20000).verdict == Verdict::win);
  CHECK(wins(at, 1, 2, 30, 20000));
}

// A table that grows keeps what it knows. Long questions take about as many nodes with it as with a table that was large from
// the start, and the next one starts afresh.
void growth(std::mt19937_64& rng) {
  Solver full(4, 5);
  for (int i = 0; i < 100; ++i) {
    Solver::Entry e;
    e.key = rng(), e.work = 1 + std::uint32_t(rng() % 100);
    full.store(e);
  }
  const auto known = full.table_;
  CHECK(known.size() == 32);
  full.grow();
  for (const auto& e : known) CHECK(!e.work || (full.find(e.key) && full.find(e.key)->work == e.work));

  double grown = 0, always = 0;
  for (int found = 0; found < 5;) {
    const Position at = scatter(rng, 10 + int(rng() % 10), 5);
    if (at.ref.six(0) || at.ref.six(1)) continue;
    Solver growing(6, 14), large(14);
    at.load(growing), at.load(large);
    const Report first = growing.attack(0, 2, 4000), same = large.attack(0, 2, 4000);
    if (first.nodes < 1000) continue;
    ++found, grown += first.nodes, always += same.nodes;
    CHECK(growing.table_.size() > 64 && growing.table_.size() <= std::size_t{1} << 14);
    growing.clear_table();
    CHECK(growing.table_.size() == 64 && growing.attack(0, 2, 4000).nodes == first.nodes);
  }
  CHECK(grown < 1.25 * always && always < 1.25 * grown);
}

// Positions wider than the torus can hold are declined, and come back once undone.
void frame() {
  Solver s;
  for (int i = 0; i < 4; ++i) s.play({i, 0}, 0);
  CHECK(s.fits() && s.attack(0, 2, 1).verdict == Verdict::win);
  s.play({70, 0}, 1);
  CHECK(!s.fits() && s.analyse(0, 2).verdict == Verdict::unknown);
  s.play({4, 0}, 1);
  s.undo(), s.undo();
  CHECK(s.fits() && s.attack(0, 2, 1).verdict == Verdict::win);
  s.clear();
  for (int i = 0; i < 4; ++i) s.play({999'999'999'990 + i, 0}, 0);
  CHECK(!s.fits() && s.attack(0, 2, 1).verdict == Verdict::unknown);
  // The same shape gives the same report anywhere, across every seam of the torus.
  for (int q = -70; q < 70; q += 7)
    for (int r = -70; r < 70; r += 9) {
      s.clear();
      for (const Point& c : {Point{0, 0}, {1, 0}, {2, 0}, {0, 1}, {0, 2}}) s.play({q + c.first, r + c.second}, 0);
      const Report report = s.attack(0, 2, 64);
      CHECK(report.verdict == Verdict::win && report.stones == 2);
      for (int i = 0; i < 2; ++i) CHECK(distance({report.move[i].q, report.move[i].r}, {q, r}) <= 7);
    }
  // Moving between games replays only the difference.
  const std::vector<Cell> a{{0, 0}, {0, 5}, {1, 5}, {1, 0}, {2, 0}}, b{{0, 0}, {0, 5}, {3, 3}, {1, 0}};
  Solver t;
  t.sync(a);
  const Word hash = t.board().at.hash;
  t.sync(b), t.sync(a);
  CHECK(t.board().at.hash == hash);
}

}  // namespace

int main(int argc, char** argv) {
  std::mt19937_64 rng(argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1);
  const int rounds = argc > 2 ? std::atoi(argv[2]) : 400;
  frame();
  widening();
  growth(rng);
  board(rng);
  together(rng);
  covers(rng);
  Tally tally;
  turns(rng, rounds, tally);
  std::printf("static: %d nodes, %d forks, %d forcing turns agree; %d nodes without any and %d more only seen when listed\n", tally.positions, tally.forks, tally.turns, tally.barren, tally.missed);
  CHECK(10 * tally.missed <= tally.barren);
  std::fflush(stdout);
  zones(rng, 2 * rounds, tally);
  std::printf("zones: %d strategies, %d against a turn on trial, survive %d sets of other stones\n", tally.strategies, tally.trials, tally.extra);
  std::fflush(stdout);
  const auto show = [&](const char* what) {
    std::printf("%s: %d wins, %d losses, %d zones with %d stones outside, up to %d placements\n", what, tally.wins, tally.losses, tally.zones, tally.outside, tally.deepest);
    std::fflush(stdout);
    tally = {};
  };
  for (int round = 0; round < rounds; ++round) {
    Position at = scatter(rng, 5 + int(rng() % 12), 4 + int(rng() % 3));
    Solver s(14);
    const int player = int(rng() % 2), remaining = 1 + int(rng() % 2);
    report(s, at, player, remaining, some(rng), rng, tally);
  }
  show("proofs");
  threes(rng, tally);
  show("open threes");
  seams(rng, rounds, tally);
  show("seams");
}

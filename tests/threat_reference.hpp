#pragma once
// HeXO's rules written the slow way, sharing no code with src/threat_solver.cpp: a plain grid, windows walked cell by
// cell, and every defending pair tried. Include src/threat_solver.cpp first.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <set>
#include <vector>

namespace reference {

using Point = std::pair<long long, long long>;

[[noreturn]] inline void failed(const char* file, int line, const char* what) {
  std::printf("FAILED %s:%d %s\n", file, line, what), std::exit(1);
}
#define CHECK(x) ((x) ? void() : reference::failed(__FILE__, __LINE__, #x))

const Point axis_of[3] = {{1, 0}, {0, 1}, {1, -1}};

// A plain grid around the first stone.
struct Reference {
  static constexpr int half = 80, side = 2 * half + 1;
  Point origin{};
  std::vector<signed char> grid = std::vector<signed char>(side * side, -1);
  std::vector<Point> stones;

  signed char& slot(Point c) {
    const long long q = c.first - origin.first + half, r = c.second - origin.second + half;
    CHECK(q >= 0 && q < side && r >= 0 && r < side);
    return grid[std::size_t(q * side + r)];
  }
  int at(Point c) const { return stones.empty() ? -1 : const_cast<Reference*>(this)->slot(c); }
  void put(Point c, int p) {
    if (stones.empty()) origin = c;
    CHECK(slot(c) < 0);
    slot(c) = (signed char)p, stones.push_back(c);
  }
  void pop() { slot(stones.back()) = -1, stones.pop_back(); }
  static Point step(Point c, int axis, int n) { return {c.first + n * axis_of[axis].first, c.second + n * axis_of[axis].second}; }

  // f(axis, first cell, stones of p, gaps) for every window with a stone of p and none of the other.
  template <class F>
  void windows(int p, F&& f) const {
    std::vector<Point> gaps;
    for (const Point& c : stones) {
      if (at(c) != p) continue;
      for (int axis = 0; axis < 3; ++axis)
        for (int back = 0; back < 6; ++back) {
          const Point first = step(c, axis, -back);
          gaps.clear();
          int own = 0;
          bool open = true;
          for (int i = 0; i < 6 && open; ++i) {
            const int s = at(step(first, axis, i));
            if (s == p) open = own++ || i == back;  // count a window at its first stone only
            else if (s < 0) gaps.push_back(step(first, axis, i));
            else open = false;
          }
          if (open) f(axis, first, own, gaps);
        }
    }
  }
  std::vector<std::vector<Point>> fours(int p) const {
    std::vector<std::vector<Point>> out;
    windows(p, [&](int, Point, int own, const std::vector<Point>& gaps) {
      if (own >= 4) out.push_back(gaps);
    });
    return out;
  }
  bool six(int p) const {
    bool found = false;
    windows(p, [&](int, Point, int own, const std::vector<Point>&) { found |= own == 6; });
    return found;
  }
  static bool hit(const std::vector<std::vector<Point>>& fours, Point a, Point b) {
    for (const auto& f : fours)
      if (std::find(f.begin(), f.end(), a) == f.end() && std::find(f.begin(), f.end(), b) == f.end()) return false;
    return true;
  }
  // Every unordered pair of gaps that hits all fours; a pair {c, c} means c alone does.
  static std::set<std::pair<Point, Point>> covers(const std::vector<std::vector<Point>>& fours) {
    std::set<Point> cells;
    for (const auto& f : fours) cells.insert(f.begin(), f.end());
    std::set<std::pair<Point, Point>> out;
    for (auto a = cells.begin(); a != cells.end(); ++a)
      for (auto b = a; b != cells.end(); ++b)
        if (hit(fours, *a, *b)) out.insert({*a, *b});
    return out;
  }
  static int number(const std::vector<std::vector<Point>>& fours) {
    if (fours.empty()) return 0;
    const auto all = covers(fours);
    if (all.empty()) return 3;
    for (const auto& [a, b] : all)
      if (a == b) return 1;
    return 2;
  }
};

inline int distance(Point a, Point b) {
  const long long q = a.first - b.first, r = a.second - b.second;
  return int(std::max({std::llabs(q), std::llabs(r), std::llabs(q + r)}));
}

struct Position {
  Reference ref;
  std::vector<std::pair<Point, int>> order;
  // A second group of stones lies `gap` cells away along `axis`, if any. Moving it does not change who wins.
  int axis = 0, gap = 0;
  static constexpr int nearer = 12;

  void add(Point c, int p) { ref.put(c, p), order.push_back({c, p}); }
  void drop() { ref.pop(), order.pop_back(); }
  // Twice how far c is along the axis.
  long long along(Point c) const {
    const Point d{c.first - order[0].first.first, c.second - order[0].first.second};
    return axis == 0 ? 2 * d.first : axis == 1 ? 2 * d.second : d.first - d.second;
  }
  Point pulled(Point c) const { return along(c) > gap ? Reference::step(c, axis, -nearer) : c; }
  Point pushed(Point c) const { return along(c) > gap - nearer ? Reference::step(c, axis, nearer) : c; }
  void load(hexo::threat::Solver& s) const {
    s.clear();
    for (const auto& [c, p] : order) s.play({c.first, c.second}, p);
  }
};

// Stones scattered along a few short lines, so threes and fours are common.
inline Position scatter(std::mt19937_64& rng, int each, int radius) {
  const Point origin{(long long)(rng() % 4001) - 2000, (long long)(rng() % 4001) - 2000};
  Position out;
  int left[2] = {each, each};
  while (left[0] + left[1]) {
    const int p = left[0] && (!left[1] || rng() % 2) ? 0 : 1;
    Point c = origin;
    if (!out.order.empty() && rng() % 4) {
      std::vector<Point> own;
      for (const auto& [s, owner] : out.order)
        if (owner == p) own.push_back(s);
      if (!own.empty()) c = Reference::step(own[rng() % own.size()], int(rng() % 3), int(rng() % 9) - 4);
    } else c = {origin.first + (long long)(rng() % (2 * radius + 1)) - radius, origin.second + (long long)(rng() % (2 * radius + 1)) - radius};
    if (out.ref.at(c) >= 0 || distance(c, origin) > 2 * radius) continue;
    out.add(c, p);
    if (out.ref.six(p)) {
      out.drop();
      continue;
    }
    --left[p];
  }
  return out;
}

// Whether these turns of p's win against every defence within `plies` placements, judged by the rules above.
inline bool follow(Position& at, int p, const std::vector<std::vector<Point>>& turns, int plies, std::size_t k = 0) {
  if (k == turns.size() || int(turns[k].size()) > plies) return false;
  std::size_t down = 0;
  bool ok = true;
  for (; ok && down < turns[k].size(); ++down) {
    if (ok = at.ref.at(turns[k][down]) < 0; !ok) break;
    at.add(turns[k][down], p);
  }
  if (ok && !at.ref.six(p)) {
    const auto theirs = at.ref.fours(!p), ours = at.ref.fours(p);
    ok = theirs.empty() && Reference::number(ours) >= 2;
    // Any answer that misses a four loses to it at once, so only full covers go on.
    if (ok)
      for (const auto& [a, b] : Reference::covers(ours)) {
        at.add(a, !p), at.add(b, !p);
        ok = follow(at, p, turns, plies - int(turns[k].size()) - 2, k + 1);
        at.drop(), at.drop();
        if (!ok) break;
      }
  }
  while (down-- > 0) at.drop();
  return ok;
}

// Whether p wins from here, by turns that the solver suggests. It sees the two groups of a wide board nearer to each other
// when it cannot find a win as they are.
inline bool wins(Position& at, int p, int stones, int plies, std::uint32_t budget) {
  for (int view = 0; view < (at.gap ? 2 : 1); ++view) {
    hexo::threat::Solver s(16);
    for (const auto& [c, q] : at.order) {
      const Point x = view ? at.pulled(c) : c;
      s.play({x.first, x.second}, q);
    }
    const hexo::threat::Report r = s.attack(p, stones, budget);
    if (r.verdict != hexo::threat::Verdict::win || r.plies > plies) continue;
    std::vector<std::vector<Point>> turns;
    for (const auto& turn : s.turns()) {
      turns.emplace_back();
      for (const auto c : turn) turns.back().push_back(view ? at.pushed({c.q, c.r}) : Point{c.q, c.r});
    }
    if (int(turns[0].size()) <= stones && follow(at, p, turns, r.plies)) return true;
  }
  return false;
}

}  // namespace reference

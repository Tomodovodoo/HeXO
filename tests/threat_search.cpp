// The search with a threat solver at its leaves, on plausible games and an evaluator that knows nothing. Every proof in
// the finished tree is checked with the slow rules in threat_reference.hpp, and decided roots are played out.
// threat_search [seed] [rounds]
#include "../src/gumbel.cpp"
#include "../src/gumbel_feed.cpp"
#include "../src/gumbel_batch.cpp"
#include "threat_reference.hpp"

namespace check {

using namespace reference;
using reference::Position;

constexpr int nobody = -1;

struct Tally {
  int searches = 0, wins = 0, losses = 0, forced = 0, edges = 0, played = 0, forgotten = 0, longest = 0;
  int kept = 0, judged = 0, winners = 0, quiet = 0, entered = 0, passed = 0, clauses = 0, left_alone = 0, hopeless = 0;
  long long simulations = 0, evaluations = 0;
};

int owner(std::size_t stone) { return int((stone + 1) / 2 % 2); }
int left(const Position& at) { return at.order.size() % 2 ? 2 : 1; }

// A game in the standard order whose players extend and block lines, stopped before anybody has six.
Position game(std::mt19937_64& rng, int stones) {
  Position out;
  out.add({0, 0}, 0);
  while (int(out.order.size()) < stones) {
    const int p = owner(out.order.size());
    std::vector<Point> near;
    for (const auto& [c, q] : out.order)
      if (q == p || rng() % 3 == 0) near.push_back(c);
    if (near.empty()) near.push_back(out.order.back().first);
    const Point c = Reference::step(near[rng() % near.size()], int(rng() % 3), int(rng() % 7) - 3);
    if (out.ref.at(c) >= 0) continue;
    out.add(c, p);
    if (out.ref.six(p)) out.drop();
  }
  return out;
}

struct Player {
  gumbel::Tree tree;
  std::mt19937_64 rng;
  Player(int mode, std::uint64_t seed, int threats) : tree(seed), rng(seed) {
    CHECK(hxg_tactics(&tree, 1));
    if (mode == 1) CHECK(hxg_graph(&tree, 1));
    if (mode == 2) CHECK(hxg_share(&tree, 64));
    CHECK(hxg_threat_nodes(&tree, threats));
  }
  void at(const Position& p) {
    for (const auto& [c, owner] : p.order) CHECK(hxg_advance(&tree, c.first, c.second));
  }
  // Evaluates the positions of a search together, as many as it has open at a time.
  void run(int simulations, Tally& tally) {
    CHECK(hxg_begin(&tree, simulations, 8));
    ++tally.searches;
    std::vector<int> open;
    for (int guard = 0;; ++guard) {
      CHECK(guard < 100000);
      const int next = hxg_next(&tree);
      CHECK(next != -2);
      if (next > 0) open.push_back(next), gumbel::waits(&tree, next);
      if (next) continue;
      if (open.empty()) break;
      for (const int id : open) {
        const int n = hxg_legal(&tree, id, nullptr);
        std::vector<int64_t> cells(2 * n);
        hxg_legal(&tree, id, cells.data());
        std::vector<double> logits(n), values(n, (double(rng() % 200) - 100) / 1000);
        for (double& x : logits) x = double(rng() % 1000) / 250;
        CHECK(hxg_fulfill(&tree, id, cells.data(), logits.data(), values.data(), n));
        ++tally.evaluations;
      }
      open.clear();
    }
    CHECK(hxg_done(&tree));
    tally.simulations += hxg_completed(&tree);
  }
  Point choice() {
    const int n = hxg_stats(&tree, nullptr, nullptr, nullptr, nullptr);
    std::vector<int64_t> cells(2 * n);
    std::vector<int> visits(n);
    std::vector<double> values(n), scores(n);
    hxg_stats(&tree, cells.data(), visits.data(), values.data(), scores.data());
    const auto best = std::max_element(scores.begin(), scores.end()) - scores.begin();
    CHECK(std::isfinite(scores[best]));
    return {cells[2 * best], cells[2 * best + 1]};
  }
};

// Whether `winner` wins from here with `mover` to play, as far as attacks with fours go. A loss is tried on the
// sharpest turns and some others.
bool holds(Position& at, int mover, int remaining, int winner, std::mt19937_64& rng) {
  if (winner == mover) return wins(at, mover, remaining, 1000, 50000);
  std::vector<Point> cells;
  std::set<Point> seen;
  for (int p = 0; p < 2; ++p)
    at.ref.windows(p, [&](int, Point, int own, const std::vector<Point>& gaps) {
      if (own >= 2)
        for (const Point& c : gaps)
          if (seen.insert(c).second) cells.push_back(c);
    });
  if (cells.size() < 2) return false;
  for (int k = 0; k < 10; ++k) {
    std::vector<Point> turn{cells[rng() % cells.size()]};
    while (int(turn.size()) < remaining)
      if (const Point c = cells[rng() % cells.size()]; c != turn[0]) turn.push_back(c);
    for (const Point& c : turn) at.add(c, mover);
    const bool ok = !at.ref.six(mover) && wins(at, winner, 2, 1000, 50000);
    for (std::size_t i = 0; i < turn.size(); ++i) at.drop();
    if (!ok) return false;
  }
  return true;
}

void show(const Position& at, const char* what) {
  std::printf("%s:", what);
  for (const auto& [c, p] : at.order) std::printf(" %lld,%lld", c.first, c.second);
  std::printf("\n");
}

Point cell(const gumbel::Node& node, int i) { return {node.action(i).q, node.action(i).r}; }

// Two spare stones are a turn that loses.
void spares(const gumbel::Node& node, Position& at, std::mt19937_64& rng, Tally& tally) {
  std::vector<int> spare;
  for (int i = 0; i < node.size(); ++i)
    if (node.state(i).spare) {
      CHECK(node.remaining == 2 && node.state(i).exact_winner < 0 && !node.state(i).eligible);
      spare.push_back(i);
    }
  if (spare.empty()) return;
  ++tally.forced;
  const int p = owner(at.order.size());
  for (int k = 0; k < 4 && spare.size() > 1; ++k) {
    const int first = spare[rng() % spare.size()], second = spare[rng() % spare.size()];
    if (first == second) continue;
    at.add(cell(node, first), p), at.add(cell(node, second), p);
    if (!wins(at, 1 - p, 2, 1000, 50000)) show(at, "a turn of spare stones holds"), CHECK(false);
    at.drop(), at.drop();
  }
}

// Walks the tree. In a plain tree every verdict without searched children comes straight from the solver or the
// one-turn rules, so the reference must be able to confirm it.
void audit(const gumbel::Node& node, Position& at, std::mt19937_64& rng, Tally& tally, int depth) {
  const int p = owner(at.order.size()), remaining = left(at);
  if (depth) CHECK(node.player == p);
  if (at.ref.six(0) || at.ref.six(1) || !node.expanded) return;
  CHECK(node.remaining == remaining);
  spares(node, at, rng, tally);
  int sampled = 0;
  bool all = true, any = false;
  for (int i = 0; i < node.size(); ++i) {
    const auto& s = node.state(i);
    all &= s.exact_winner == 1 - p, any |= s.exact_winner == p;
    const bool same = remaining == 2;
    if (s.child) {
      at.add(cell(node, i), p);
      if (s.child->exact_winner >= 0 && s.child->expanded) CHECK(s.exact_winner == s.child->exact_winner);
      audit(*s.child, at, rng, tally, depth + 1);
      at.drop();
    } else if (s.exact_winner == p || (s.exact_winner == 1 - p && rng() % 64 == 0 && sampled++ < 3)) {
      at.add(cell(node, i), p);
      if (!at.ref.six(p) && !holds(at, same ? p : 1 - p, same ? 1 : 2, s.exact_winner, rng)) show(at, "an edge verdict fails"), CHECK(false);
      ++tally.edges;
      at.drop();
    }
  }
  if (node.exact_winner == p) CHECK(any);
  if (node.exact_winner == 1 - p) CHECK(all);
  if (any) CHECK(node.exact_winner == p);
  if (all) CHECK(node.exact_winner == 1 - p);
}

// In a graph a turn's start knows wins of the opponent's that later positions have shown. Every turn that leaves one of them alone
// has to lose to it.
void clauses(const gumbel::Node& node, Position& at, std::set<const gumbel::Node*>& seen, std::mt19937_64& rng, Tally& tally) {
  if (!node.expanded || at.ref.six(0) || at.ref.six(1) || !seen.insert(&node).second) return;
  const int p = owner(at.order.size());
  CHECK(node.clauses.empty() || left(at) == 2);
  tally.clauses += int(node.clauses.size());
  const auto at_cell = [&](int i) { return hexo::threat::Cell{node.action(i).q, node.action(i).r}; };
  // A first stone is hopeless only if every second one leaves a win alone.
  for (int k = 0; k < 8 && node.clauses.size() > 1; ++k) {
    const int first = int(rng() % node.size());
    if (!gumbel::Tree::hopeless(node.clauses, node.action(first))) continue;
    ++tally.hopeless;
    for (int i = 0; i < node.size(); ++i)
      if (i != first) CHECK(std::any_of(node.clauses.begin(), node.clauses.end(), [&](const auto& c) { return !c.stopped(at_cell(first), at_cell(i)); }));
  }
  for (const auto& c : node.clauses) {
    if (rng() % 8) continue;
    std::vector<Point> near;  // where a stone may matter
    c.entries([&](auto x) { return near.push_back({x.q, x.r}), false; });
    for (int k = 0; k < 40; ++k) {
      const int i = int(rng() % node.size()), j = int(rng() % node.size());
      const bool starts = std::count(near.begin(), near.end(), cell(node, i)) || std::count(near.begin(), near.end(), cell(node, j));
      if (i != j) CHECK(starts || !c.stopped(at_cell(i), at_cell(j)));
    }
    for (int k = 0; k < 3; ++k) {
      Point turn[2];
      for (int tries = 0;; ++tries) {
        if (tries > 1000) return;
        for (Point& x : turn) x = rng() % 3 < unsigned(k) ? near[rng() % near.size()] : cell(node, int(rng() % node.size()));
        if (turn[0] == turn[1] || at.ref.at(turn[0]) >= 0 || at.ref.at(turn[1]) >= 0) continue;
        if (!c.stopped({turn[0].first, turn[0].second}, {turn[1].first, turn[1].second})) break;
      }
      at.add(turn[0], p), at.add(turn[1], p);
      if (!at.ref.six(p) && !wins(at, 1 - p, 2, 1000, 50000)) show(at, "a turn that leaves a win alone holds"), CHECK(false);
      at.drop(), at.drop();
      ++tally.left_alone;
    }
  }
  for (const auto& s : node.states)
    if (s.child) {
      at.add(cell(node, s.action), p);
      clauses(*s.child, at, seen, rng, tally);
      at.drop();
    }
}

// Every move a won root marks as winning has to win: by fours, unless the tree searched it and found a quiet way.
void winners(const Player& side, Position& at, std::mt19937_64& rng, Tally& tally) {
  const auto& root = *side.tree.root;
  const int p = owner(at.order.size());
  const bool same = left(at) == 2;
  for (int i = 0; i < root.size(); ++i) {
    if (root.state(i).exact_winner != p) continue;
    at.add(cell(root, i), p);
    if (!at.ref.six(p) && !holds(at, same ? p : 1 - p, same ? 1 : 2, p, rng)) {
      if (!root.state(i).child) show(at, "a winning move does not win"), CHECK(false);
      ++tally.quiet;
    }
    ++tally.winners;
    at.drop();
  }
}

// Plays a decided root out in the same tree, both sides choosing by its scores. The proof has to survive every move,
// although the loser may pick answers the tree never looked at.
void convert(Player& side, Position at, int winner, Tally& tally) {
  const std::size_t start = at.order.size();
  Tally ignored;
  while (!at.ref.six(winner)) {
    if (at.order.size() - start > 80) show(at, "a won root is not converted"), CHECK(false);
    const Point c = side.choice();
    CHECK(at.ref.at(c) < 0);
    at.add(c, owner(at.order.size()));
    CHECK(hxg_advance(&side.tree, c.first, c.second));
    tally.entered += side.tree.root->expanded;
    CHECK(!at.ref.six(1 - winner));
    if (at.ref.six(winner)) break;
    side.run(24, ignored);
    if (hxg_exact(&side.tree) != winner) {
      ++tally.forgotten;
      if (hxg_exact(&side.tree) == 1 - winner) show(at, "a verdict turned around"), CHECK(false);
      return;
    }
  }
  ++tally.played, tally.longest = std::max(tally.longest, int(at.order.size() - start));
}

// At a turn's start in a plain tree that was looked at with several budgets: a turn of two first stones that the search
// passes over or has refuted without trying them loses, whichever of the opponent's wins each look has gone by.
void passed(const Player& side, Position& at, std::mt19937_64& rng, Tally& tally) {
  const auto& root = *side.tree.root;
  const int p = owner(at.order.size());
  if (left(at) != 2 || root.exact_winner == p) return;
  std::set<Point> named;  // by any look
  for (std::uint32_t nodes = 64; nodes <= 4096; nodes *= 4) {
    hexo::threat::Solver s(12);
    at.load(s);
    for (const auto& c : s.analyse(p, 2, {0, nodes, nodes}).keep) named.insert({c.q, c.r});
  }
  std::vector<Point> cells;
  for (const Point& c : named)
    if (const int i = root.find({c.first, c.second}); i >= 0 && !root.state(i).child && (root.state(i).spare || root.state(i).exact_winner == 1 - p)) cells.push_back(c);
  for (int k = 0; k < 6 && cells.size() > 1; ++k) {
    const Point a = cells[rng() % cells.size()], b = cells[rng() % cells.size()];
    if (a == b) continue;
    at.add(a, p), at.add(b, p);
    if (!at.ref.six(p) && !wins(at, 1 - p, 2, 1000, 50000)) show(at, "a turn that was passed over holds"), CHECK(false);
    at.drop(), at.drop();
    ++tally.passed;
  }
}

// A game searched in one tree throughout, so most roots were expanded before they are searched. Each still has to be
// judged with the root's budget: what a fresh solver finds with a quarter of it is known when the search ends. Half of
// the decided ones are played out, through nodes that were searched before anybody knew the result.
void follow(int mode, std::mt19937_64& rng, Tally& tally) {
  Position at = game(rng, 7 + int(rng() % 12));
  constexpr std::uint32_t leaf = 128, root = leaf * (32 / 4);
  Player search(mode, rng(), leaf);
  search.at(at);
  for (int stones = 0; stones < 24; ++stones) {
    const bool kept = search.tree.root->expanded;
    const int p = owner(at.order.size());
    search.run(32, tally);
    hexo::threat::Solver s(12);
    at.load(s);
    const auto r = s.analyse(p, left(at), {root / 4, root / 4, root / 2});
    tally.kept += kept;
    if (!mode) passed(search, at, rng, tally);
    if (r.verdict != hexo::threat::Verdict::unknown) {
      tally.judged += kept;
      if (hxg_exact(&search.tree) != (r.verdict == hexo::threat::Verdict::win ? p : 1 - p)) show(at, "a root is not judged"), CHECK(false);
    }
    if (const int winner = hxg_exact(&search.tree); winner != nobody && rng() % 2) return convert(search, at, winner, tally);
    // Mostly the search's own choice, with some moves of the random players to keep the fight open.
    Point c = search.choice();
    if (rng() % 3 == 0) {
      const Point x = Reference::step(at.order[rng() % at.order.size()].first, int(rng() % 3), int(rng() % 5) - 2);
      if (at.ref.at(x) < 0) c = x;
    }
    at.add(c, p);
    if (at.ref.six(p)) return;
    CHECK(hxg_advance(&search.tree, c.first, c.second));
  }
}

// Threads that study positions for a search change nothing but who does it: it ends the same with none that answers, with
// one and with several, and its proofs hold.
void helpers(int mode, std::mt19937_64& rng, Tally& tally) {
  static gumbel::Scouts* const crews[] = {new gumbel::Scouts(0), new gumbel::Scouts(1), new gumbel::Scouts(3)};
  Position at = game(rng, 7 + int(rng() % 20));
  const auto seed = rng();
  std::vector<int> first;
  for (auto* crew : crews) {
    Player search(mode, seed, 48);
    search.tree.state->scouts = crew;
    search.tree.puct = 1.8;
    search.at(at);
    search.run(128, tally);
    std::vector<int> visits(hxg_stats(&search.tree, nullptr, nullptr, nullptr, nullptr));
    std::vector<int64_t> cells(2 * visits.size());
    std::vector<double> values(visits.size()), scores(visits.size());
    hxg_stats(&search.tree, cells.data(), visits.data(), values.data(), scores.data());
    visits.push_back(hxg_exact(&search.tree));
    if (first.empty()) first = visits;
    CHECK(visits == first);
    if (!mode) audit(*search.tree.root, at, rng, tally, 0);
  }
}

// Openings where the opponent's win runs through a cell too far from every stone to be played yet.
void reach(std::mt19937_64& rng, Tally& tally) {
  const std::vector<Point> openings[] = {{{0, 0}, {0, 2}, {1, 0}, {-2, 2}, {1, 1}},
                                         {{0, 0}, {0, 1}, {1, -1}, {-1, 2}, {1, 1}, {2, 0}, {2, -2}},
                                         {{0, 0}, {-1, 0}, {1, -1}, {-1, 2}, {-2, 4}, {-2, 2}, {-3, 4}, {1, 2}, {0, 3}, {0, 2}, {2, -1}}};
  for (const auto& opening : openings) {
    Position at;
    for (const Point& c : opening) at.add(c, owner(at.order.size()));
    Player search(0, 1, 384);
    search.at(at);
    search.run(32, tally);
    audit(*search.tree.root, at, rng, tally, 0);
  }
}

}  // namespace check

int main(int argc, char** argv) {
  using namespace check;
  std::mt19937_64 rng(argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1);
  const int rounds = argc > 2 ? std::atoi(argv[2]) : 60;
  Tally tally;
  reach(rng, tally);
  for (int round = 0; round < rounds; ++round) {
    const int mode = round % 3;  // a plain tree, a transposition graph, a shared game graph
    Position at = game(rng, 7 + int(rng() % 30));
    // Mostly games still open at the root, so that the proofs are found below it.
    for (hexo::threat::Solver s; round % 6; at = game(rng, 7 + int(rng() % 30))) {
      at.load(s);
      const auto r = s.analyse(owner(at.order.size()), left(at));
      if (r.verdict == hexo::threat::Verdict::unknown && (round % 2 || r.threatened)) break;
    }
    const int p = owner(at.order.size());
    Player search(mode, rng(), 48);
    search.at(at);
    search.run(96, tally);
    const int winner = hxg_exact(&search.tree);
    tally.wins += winner == p, tally.losses += winner == 1 - p;
    if (!mode) audit(*search.tree.root, at, rng, tally, 0);
    std::set<const gumbel::Node*> seen;
    clauses(*search.tree.root, at, seen, rng, tally);
    if (winner == p) winners(search, at, rng, tally);
    if (winner != nobody) convert(search, at, winner, tally);
  }
  for (int round = 0; round < rounds / 4; ++round) follow(round % 3, rng, tally);
  for (int round = 0; round < rounds / 4; ++round) helpers(round % 3, rng, tally);
  std::printf("%d searches, %lld simulations with %lld evaluations: %d won and %d lost roots\n", tally.searches, tally.simulations, tally.evaluations, tally.wins, tally.losses);
  std::printf("confirmed: %d nodes with spare stones, %d single edges; %d roots played out, longest %d placements, %d moves to positions expanded before, %d proofs lost on the way\n", tally.forced, tally.edges, tally.played, tally.longest, tally.entered, tally.forgotten);
  std::printf("kept roots: %d searched again, %d of them decided, %d turns that were passed over; %d winning moves, %d of them quiet\n", tally.kept, tally.judged, tally.passed, tally.winners, tally.quiet);
  std::printf("wins of the opponent's: %d known at turn starts, %d turns that leave one alone lose, %d first stones leave no hope\n", tally.clauses, tally.left_alone, tally.hopeless);
  CHECK(tally.left_alone);
  // A search may not find a deep proof again where the loser leaves the lines it knew. That is rare.
  CHECK(tally.played && 20 * (tally.forgotten - 1) <= tally.played);
}

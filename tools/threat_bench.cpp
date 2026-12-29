// Micro-benchmarks for src/threat_solver.cpp on the positions tools/threat_corpus.py writes, one a line:
//   name mover remaining n  q r player  q r player ...
// threat_bench validation.txt [attack threat defence]  time and yield per leaf
// threat_bench --solve puzzles.txt [nodes]             one attack search per line
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
#define private public
#include "../src/threat_solver.cpp"
#undef private

using namespace hexo::threat;
using Clock = std::chrono::steady_clock;

struct Position {
  std::string name;
  int mover, remaining;
  std::vector<std::pair<Cell, int>> stones;
};

static double since(Clock::time_point t) { return std::chrono::duration<double, std::nano>(Clock::now() - t).count(); }

static std::vector<Position> read(const char* path) {
  std::ifstream in(path);
  std::vector<Position> out;
  for (std::string line; std::getline(in, line);) {
    std::istringstream s(line);
    Position p;
    std::size_t n = 0;
    if (!(s >> p.name >> p.mover >> p.remaining >> n)) continue;
    p.stones.resize(n);
    for (auto& [c, owner] : p.stones) s >> c.q >> c.r >> owner;
    out.push_back(std::move(p));
  }
  if (out.empty()) std::fprintf(stderr, "no positions in %s\n", path), std::exit(1);
  return out;
}

static void load(Solver& s, const Position& p) {
  s.clear();
  for (const auto& [c, owner] : p.stones) s.play(c, owner);
  s.frame();
}

int main(int argc, char** argv) {
  if (argc > 2 && !std::strcmp(argv[1], "--solve")) {
    const auto all = read(argv[2]);
    const std::uint32_t nodes = argc > 3 ? std::uint32_t(std::atoll(argv[3])) : 100000;
    int won = 0;
    double total = 0;
    std::uint64_t used = 0;
    Solver s(20);
    for (const Position& p : all) {
      for (auto& e : s.table_) e = {};
      load(s, p);
      const auto t = Clock::now();
      const Report r = s.attack(p.mover, p.remaining, nodes);
      const double ns = since(t);
      total += ns, used += r.nodes, won += r.verdict == Verdict::win;
      std::printf("%-36s %-8s plies %3d nodes %8u %10.1f us\n", p.name.c_str(), r.verdict == Verdict::win ? "win" : r.nodes < nodes ? "none" : "budget", r.plies, r.nodes, ns / 1e3);
    }
    std::printf("%d of %zu won, %llu nodes, %.1f ms, %.2f us a node\n", won, all.size(), (unsigned long long)used, total / 1e6, total / 1e3 / double(used));
    return 0;
  }

  const auto all = read(argc > 1 ? argv[1] : "games.txt");
  Budget budget;
  if (argc > 4) budget = {std::uint32_t(std::atoi(argv[2])), std::uint32_t(std::atoi(argv[3])), std::uint32_t(std::atoi(argv[4]))};
  Solver s(14);

  // One placement and its undo on a full board.
  load(s, all.back());
  {
    std::vector<Id> free;
    for (int c = 0; c < 4096; ++c)
      if (s.board_.empty(Id(c))) free.push_back(Id(c));
    const int rounds = 2000;
    const Board::Summary before = s.board_.at;
    const auto t = Clock::now();
    for (int i = 0; i < rounds; ++i)
      for (std::size_t k = i % 7; k < free.size(); k += 7) s.board_.put(free[k], i & 1), s.board_.take(free[k], i & 1, before);
    std::printf("put + take            %8.1f ns\n", since(t) / (rounds * double(free.size()) / 7));
  }

  double sync = 0, look = 0, list = 0;
  std::uint64_t looks = 0, lists = 0, turns = 0, forks = 0, done = 0, lost = 0;
  for (const Position& p : all) {
    auto t = Clock::now();
    load(s, p);
    sync += since(t);
    if (!s.fits()) continue;
    for (int side = 0; side < 2; ++side) {
      Solver::Attack attack;
      Solver::Look found{};
      const int stones = side == p.mover ? p.remaining : 2;
      t = Clock::now();
      for (int i = 0; i < 16; ++i) found = s.look(side, stones, attack);
      look += since(t) / 16, ++looks;
      forks += found == Solver::Look::fork, done += found == Solver::Look::done, lost += found == Solver::Look::lost;
      Cover must;
      if (found != Solver::Look::quiet || !s.threat(side, stones, must)) continue;
      std::uint64_t n = 0;
      t = Clock::now();
      for (int i = 0; i < 16; ++i) s.turns<2>(side, stones, must, [&](Id, Id, const Cover&) { return ++n, false; });
      list += since(t) / 16, ++lists, turns += n / 16;
    }
  }
  std::printf("whole board           %8.1f ns  (%.0f stones)\n", sync / double(all.size()), double([&] { std::size_t n = 0; for (auto& p : all) n += p.stones.size(); return n; }()) / double(all.size()));
  std::printf("static look           %8.1f ns  %llu positions: %llu done, %llu forks, %llu lost\n", look / double(looks), (unsigned long long)looks, (unsigned long long)done, (unsigned long long)forks, (unsigned long long)lost);
  std::printf("list forcing turns    %8.1f ns  %.0f turns each\n", list / double(lists), double(turns) / double(lists));

  struct Kind {
    int n = 0, now = 0, win = 0, loss = 0, zone = 0;
    double ns = 0, kept = 0;
    std::uint64_t nodes = 0;
  } kind[3];
  for (const Position& p : all) {
    load(s, p);
    Kind& k = kind[p.remaining];
    Solver::Attack attack;
    const auto now = s.look(p.mover, p.remaining, attack);
    const auto t = Clock::now();
    const Report r = s.analyse(p.mover, p.remaining, budget);
    k.ns += since(t), ++k.n, k.nodes += r.nodes;
    // What the one-turn check already knows.
    if (now == Solver::Look::done || now == Solver::Look::lost) ++k.now;
    else if (r.verdict == Verdict::win) ++k.win;
    else if (r.verdict == Verdict::loss) ++k.loss;
    else if (r.threatened) ++k.zone, k.kept += double(r.keep.size());
  }
  for (int m = 1; m <= 2; ++m) {
    const Kind& k = kind[m];
    std::printf("%d stone%s left: %5d leaves %7.1f us %5.1f nodes | one-turn %4.1f%% | new wins %4.1f%%, losses %4.1f%% | must-play %4.1f%% with %.1f cells\n", m, m > 1 ? "s" : " ", k.n, k.ns / 1e3 / k.n, double(k.nodes) / k.n,
                100. * k.now / k.n, 100. * k.win / k.n, 100. * k.loss / k.n, 100. * k.zone / k.n, k.zone ? k.kept / k.zone : 0.);
  }
}

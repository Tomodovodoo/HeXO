// Teaches the search of src/threat_solver.cpp what to expect of a position and of an attack (docs/threat-solver.md, "Guesses").
//
//   threat_coach GAMES OUT [key=value ...]
//
// GAMES has a game on every line, its cells "q r q r ..." in playing order for as long as it is open. Every round asks the solver
// for a win of either side in positions of these games. For part of the attacks that a search has tried it then finds out whether a
// search from the position after them wins, and fits the guesses to all that. OUT gets the numbers for src/threat_guesses.inc.
// The last tenth of the games is held out for the tests that are printed.
//
// Keys: rounds, positions (of a round), nodes (of a search), probe (of a search after an attack), part (of the attacks), rounds
// kept (keep), passes over them (epochs), rate (of learning), decay, stray (how many get stones out of turn), seed, threads, fresh=1 to
// forget the present guesses.
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numbers>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>
#define THREAT_COACH
#define private public
#include "../src/threat_solver.cpp"
#undef private

using namespace hexo::threat;

namespace {

constexpr long long numbers[] = {
#include "../src/threat_guesses.inc"
};
constexpr std::size_t size = std::size(numbers);

// ---------------------------------------------------------------------------------------------
// The weights: the numbers of `Guesses` one after another, as real ones.

// Calls f(number, scale) for each.
template <class F>
void each(Guesses& g, F&& f) {
  const auto all = [&](auto& row) {
    for (auto& x : row) f(x, 256.f);
  };
  for (Guesses::State& s : g.state) {
    all(s.bias);
    const auto rows = [&](auto& table) {
      for (Guesses::Row& r : table) all(r);
    };
    rows(s.turns), rows(s.danger), rows(s.line), rows(s.maker), rows(s.builder);
  }
  for (Guesses::Head* h : {&g.reached[0], &g.reached[1], &g.untried[0], &g.untried[1]}) {
    for (auto& r : h->in) all(r);
    for (auto& x : h->bias) f(x, 65536.f);
    all(h->out), f(h->base, 65536.f);
  }
  for (Guesses::Tried& t : g.attack) all(t.first), all(t.second), all(t.form), all(t.help);
}

// Where things are among them.
struct Places {
  int bias[2], turns[2], danger[2], line[2], maker[2], builder[2], in[4], shift[4], out[4], base[4], first[2], second[2], form[2], help[2];
  int all = 0;
  constexpr Places() {
    const auto take = [&](int n) { return std::exchange(all, all + n); };
    for (int k = 0; k < 2; ++k) {
      bias[k] = take(wide), turns[k] = take(12 * wide), danger[k] = take(8 * wide), line[k] = take(12 * wide);
      maker[k] = take(all_kinds * wide), builder[k] = take(all_kinds * wide);
    }
    for (int h = 0; h < 4; ++h) in[h] = take(wide * deep), shift[h] = take(deep), out[h] = take(deep), base[h] = take(1);
    for (int k = 0; k < 2; ++k) first[k] = take(all_kinds), second[k] = take(all_kinds), form[k] = take(7), help[k] = take(4);
  }
};
constexpr Places at;
static_assert(at.all == int(size));
using Weights = std::vector<float>;

void install(const Weights& w) {
  std::size_t i = 0;
  each(guesses, [&](auto& x, float scale) {
    using Number = std::remove_reference_t<decltype(x)>;
    constexpr double most = std::numeric_limits<Number>::max();
    x = Number(std::lround(std::clamp(double(w[i++]) * scale, -most, most)));
  });
}

void save(const char* path) {
  std::FILE* f = std::fopen(path, "wb");
  std::string line;
  each(guesses, [&](auto& x, float) {
    const std::string next = std::to_string(x) + ",";
    if (line.size() + next.size() > 126) std::fprintf(f, "%s\n", line.c_str()), line.clear();
    line += next;
  });
  std::fprintf(f, "%s\n", line.c_str());
  std::fclose(f);
}

// ---------------------------------------------------------------------------------------------
// Lessons: what the guesses see of a position, of an attack from it and of the position after that, and whether that was won

struct Header {
  std::uint8_t kind, turns, danger, lines, makers, builders;
};
struct Lesson {
  std::uint8_t won, open;  // open: the position after the attack needed a guess
  std::uint8_t form, help, two;
  Solver::Kinds first, second;
};

struct Lessons {
  std::vector<std::uint8_t> bytes;
  std::vector<std::size_t> begin;

  void raw(const void* p, std::size_t n) { bytes.insert(bytes.end(), static_cast<const std::uint8_t*>(p), static_cast<const std::uint8_t*>(p) + n); }
  void join(const Lessons& o) {
    const std::size_t base = bytes.size();
    bytes.insert(bytes.end(), o.bytes.begin(), o.bytes.end());
    for (const std::size_t b : o.begin) begin.push_back(base + b);
  }
};

// A position whose makers are weighed.
std::vector<std::uint8_t> picture(const Solver& s, int p) {
  struct {
    Header head{};
    std::vector<std::uint8_t> rest[3];
    void turns(int n) { head.turns = std::uint8_t(n); }
    void danger(int n) { head.danger = std::uint8_t(n); }
    void line(int n) { rest[0].push_back(std::uint8_t(n)), ++head.lines; }
    void maker(const Solver::Kinds& k) { rest[1].insert(rest[1].end(), k.begin(), k.end()), ++head.makers; }
    void builder(const Solver::Kinds& k) { rest[2].insert(rest[2].end(), k.begin(), k.end()), ++head.builders; }
  } see;
  s.describe(p, see);
  see.head.kind = s.view_.first != none;
  std::vector<std::uint8_t> out(sizeof(Header));
  std::memcpy(out.data(), &see.head, sizeof(Header));
  for (const auto& part : see.rest) out.insert(out.end(), part.begin(), part.end());
  return out;
}

struct Dice {
  std::uint64_t state;
  double operator()() { return double((state = state * 6364136223846793005u + 1442695040888963407u) >> 11) * 0x1p-53; }
};

// Whether a search of its own from the position on the board wins within `nodes`.
bool wins(Solver& s, int p, std::uint32_t nodes) {
  std::vector<Solver::Attack> pool;
  std::vector<std::uint32_t> value;
  std::vector<Solver::Entry> table(std::size_t{1} << 10);
  Cells won;
  const auto swap = [&] { pool.swap(s.pool_), value.swap(s.value_), table.swap(s.table_), std::swap(won, s.won_); };
  const auto shift = std::exchange(s.shift_, 64 - 10);
  const auto stored = std::exchange(s.stored_, std::size_t{0});
  const auto spent = std::exchange(s.spent_, 0u), allowed = std::exchange(s.allowed_, nodes);
  s.scanned_ = s.weighed_ = ~s.view_.hash;
  swap();
  const bool found = !s.visit(p, 2, infinite);
  swap();
  s.shift_ = shift, s.stored_ = stored, s.spent_ = spent, s.allowed_ = allowed;
  s.scanned_ = s.weighed_ = ~s.view_.hash;
  return found;
}

// Takes lessons from the attacks that the last search has tried from the position on the board and those after it.
void walk(Solver& s, int p, int stones, std::uint32_t nodes, double part, Dice& dice, std::unordered_set<Word>& seen, Lessons& out) {
  const Solver::Entry* e = s.find(s.view_.hash ^ (stones == 2 ? s.salt_ : s.salt(p, stones)));
  if (!e || !e->count) return;
  if (s.view_.first == none && !s.threat(p, stones, s.must_)) return;
  s.scan(p), s.scanned_ = s.view_.hash, s.weigh(p);
  struct Tried {
    Solver::Attack attack;
    Word key;
    bool taken;
    Lesson lesson;
  };
  std::vector<Tried> tried;
  bool any = false;
  s.options(p, stones, [&](const Solver::Attack& a, Solver::Form form) {
    bool fits = s.inside(a.stone[0]) && (a.stone[1] == none || s.inside(a.stone[1]));
    a.each([&](Id c) { fits = fits && s.inside(c); });
    const Word key = s.hash(a, p);
    if (!fits || !s.find(key ^ s.salt_) || !seen.insert(key).second) return;
    const auto m = s.marks(p, a);
    tried.push_back({a, key, dice() < part, {0, 0, form, std::uint8_t(m.help), m.two, m.first, m.second}});
    any |= tried.back().taken;
  });
  const auto parent = any ? picture(s, p) : std::vector<std::uint8_t>{};
  for (Tried& t : tried) {
    const Solver::View before = s.view_;
    s.make(t.attack, p, t.key);
    if (t.taken) {
      const std::uint32_t value = s.judge(p);
      std::vector<std::uint8_t> child;
      if (value && value < infinite) child = picture(s, p), t.lesson.open = 1, t.lesson.won = wins(s, p, nodes);
      else t.lesson.won = !value;
      out.begin.push_back(out.bytes.size());
      out.raw(&t.lesson, sizeof t.lesson), out.raw(parent.data(), parent.size()), out.raw(child.data(), child.size());
    }
    walk(s, p, 2, nodes, part, dice, seen, out);
    s.take(before);
  }
}

// ---------------------------------------------------------------------------------------------
// Learning

// One position: the sum of its rows and what a head makes of it, forwards and backwards.
struct Pass {
  Header head;
  const std::uint8_t* rest;
  alignas(32) float sum[wide], bent[wide], mid[deep], cells[48][wide];

  const std::uint8_t* load(const std::uint8_t* p) {
    std::memcpy(&head, p, sizeof head);
    rest = p + sizeof head;
    return rest + head.lines + 3 * (head.makers + head.builders);
  }
  // Calls f(row) for every row that counts as it is, and cell(rows, number) for those of three that are bent.
  template <class F, class G>
  void rows(F&& f, G&& cell) const {
    const int k = head.kind;
    f(at.bias[k]), f(at.turns[k] + head.turns * wide), f(at.danger[k] + head.danger * wide);
    const std::uint8_t* p = rest;
    for (int i = 0; i < head.lines; ++i) f(at.line[k] + *p++ * wide);
    for (int i = 0; i < head.makers + head.builders; ++i, p += 3) {
      const int from = i < head.makers ? at.maker[k] : at.builder[k];
      cell(std::array{from + p[0] * wide, from + p[1] * wide, from + p[2] * wide}, i);
    }
  }
  void add(const Weights& w) {
    std::fill_n(sum, wide, 0.f);
    rows([&](int r) { for (int i = 0; i < wide; ++i) sum[i] += w[std::size_t(r + i)]; },
         [&](const std::array<int, 3>& r, int n) {
           for (int i = 0; i < wide; ++i) {
             cells[n][i] = std::max(0.f, w[std::size_t(r[0] + i)] + w[std::size_t(r[1] + i)] + w[std::size_t(r[2] + i)]);
             sum[i] += cells[n][i];
           }
         });
    for (int i = 0; i < wide; ++i) bent[i] = std::max(0.f, sum[i]);
  }
  float out(const Weights& w, int h) {
    for (int j = 0; j < deep; ++j) mid[j] = w[std::size_t(at.shift[h] + j)];
    for (int i = 0; i < wide; ++i)
      for (int j = 0; j < deep; ++j) mid[j] += bent[i] * w[std::size_t(at.in[h] + i * deep + j)];
    float y = w[std::size_t(at.base[h])];
    for (int j = 0; j < deep; ++j) mid[j] = std::max(0.f, mid[j]), y += mid[j] * w[std::size_t(at.out[h] + j)];
    return y;
  }
  // The gradient, given that of what `out` has returned.
  void back(const Weights& w, float* g, int h, float d) const {
    float below[deep], up[wide];
    g[at.base[h]] += d;
    for (int j = 0; j < deep; ++j) {
      g[at.out[h] + j] += d * mid[j], below[j] = mid[j] > 0 ? d * w[std::size_t(at.out[h] + j)] : 0;
      g[at.shift[h] + j] += below[j];
    }
    for (int i = 0; i < wide; ++i) {
      float s = 0;
      for (int j = 0; j < deep; ++j) s += below[j] * w[std::size_t(at.in[h] + i * deep + j)], g[at.in[h] + i * deep + j] += bent[i] * below[j];
      up[i] = sum[i] > 0 ? s : 0;
    }
    rows([&](int r) { for (int i = 0; i < wide; ++i) g[r + i] += up[i]; },
         [&](const std::array<int, 3>& r, int n) {
           for (const int one : r)
             for (int i = 0; i < wide; ++i) g[one + i] += cells[n][i] > 0 ? up[i] : 0;
         });
  }
};

struct Loss {
  double untried = 0, reached = 0;
  long long all = 0, open = 0;
  void operator+=(const Loss& o) { untried += o.untried, reached += o.reached, all += o.all, open += o.open; }
};

// The surprise at what came of a lesson, and with `g` its gradient.
void learn(const Weights& w, const std::uint8_t* p, Loss& loss, float* g) {
  const auto surprise = [](float odds, float won) { return double(std::max(odds, 0.f) - odds * won + std::log1p(std::exp(-std::fabs(odds)))); };
  const auto miss = [](float odds, float won) { return 1 / (1 + std::exp(-odds)) - won; };
  Lesson l;
  std::memcpy(&l, p, sizeof l);
  static thread_local Pass pass;
  p = pass.load(p + sizeof l);
  pass.add(w);
  const int k = pass.head.kind;
  std::array<int, 8> parts{at.form[k] + l.form, at.help[k] + l.help};
  int n = 2;
  for (const auto kind : l.first) parts[std::size_t(n++)] = at.first[k] + kind;
  if (l.two)
    for (const auto kind : l.second) parts[std::size_t(n++)] = at.second[k] + kind;
  float odds = pass.out(w, 2 + k);
  for (int i = 0; i < n; ++i) odds += w[std::size_t(parts[std::size_t(i)])];
  loss.untried += surprise(odds, l.won), ++loss.all;
  if (g) {
    const float d = miss(odds, l.won);
    pass.back(w, g, 2 + k, d);
    for (int i = 0; i < n; ++i) g[parts[std::size_t(i)]] += d;
  }
  if (!l.open) return;
  pass.load(p), pass.add(w);
  const int h = pass.head.kind;
  odds = pass.out(w, h);
  loss.reached += surprise(odds, l.won), ++loss.open;
  if (g) pass.back(w, g, h, miss(odds, l.won));
}

template <class F>
void together(int threads, F&& f) {
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t) pool.emplace_back([&, t] { f(t); });
  for (auto& t : pool) t.join();
}

Loss examine(const Weights& w, const Lessons& on, int threads) {
  std::vector<Loss> part(static_cast<std::size_t>(threads));
  together(threads, [&](int t) {
    for (std::size_t i = std::size_t(t); i < on.begin.size(); i += std::size_t(threads)) learn(w, on.bytes.data() + on.begin[i], part[std::size_t(t)], nullptr);
  });
  Loss out;
  for (const Loss& l : part) out += l;
  return out;
}

// Adam with decay and a learning rate that rises and falls once. The threads share every step.
Loss practise(Weights& w, std::vector<const std::uint8_t*> lessons, double epochs, double rate, double decay, int threads, std::mt19937_64& rng) {
  const int batch = int(std::clamp<std::size_t>(lessons.size(), 1, 4096));
  const long long steps = (long long)(epochs * double(lessons.size()) / batch);
  std::vector<Weights> gradient(static_cast<std::size_t>(threads), Weights(size));
  std::vector<Loss> part(static_cast<std::size_t>(threads));
  Weights mean(size), square(size);
  std::size_t next = lessons.size();
  long long step = 0;
  float now = 0, first = 0, second = 0;
  std::atomic<int> here{0};
  std::atomic<long long> phase{0};
  // Waits for all threads; the last one does `last` before they go on.
  const auto meet = [&](auto&& last) {
    const long long before = phase.load();
    if (++here == threads) last(), here = 0, ++phase;
    else
      for (int k = 0; phase.load() == before; ++k)
        if (k > 1000) std::this_thread::yield();
  };
  const auto prepare = [&] {
    if (step == steps) return void(now = -1);
    if (next + batch > lessons.size()) std::shuffle(lessons.begin(), lessons.end(), rng), next = 0;
    next += batch, ++step;
    const double x = double(step) / double(steps), rise = .2;
    now = float(rate * (x < rise ? .5 - .5 * std::cos(std::numbers::pi * x / rise) : .5 + .5 * std::cos(std::numbers::pi * (x - rise) / (1 - rise))));
    first = float(1 / (1 - std::pow(.9, double(step)))), second = float(1 / (1 - std::pow(.999, double(step))));
  };
  together(threads, [&](int t) {
    Weights& mine = gradient[std::size_t(t)];
    for (;;) {
      meet(prepare);
      if (now < 0) return;
      std::fill(mine.begin(), mine.end(), 0.f);
      for (std::size_t i = next - batch + std::size_t(t); i < next; i += std::size_t(threads)) learn(w, lessons[i], part[std::size_t(t)], mine.data());
      meet([] {});
      for (std::size_t i = size * std::size_t(t) / std::size_t(threads); i < size * std::size_t(t + 1) / std::size_t(threads); ++i) {
        float g = 0;
        for (const Weights& o : gradient) g += o[i];
        g /= batch;
        mean[i] = .9f * mean[i] + .1f * g, square[i] = .999f * square[i] + .001f * g * g;
        w[i] -= now * (mean[i] * first / (std::sqrt(square[i] * second) + 1e-8f) + float(decay) * w[i]);
      }
    }
  });
  Loss out;
  for (const Loss& l : part) out += l;
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) return std::fprintf(stderr, "threat_coach GAMES OUT [key=value ...]\n"), 2;
  std::map<std::string, double> keys{{"rounds", 6}, {"positions", 200000}, {"nodes", 256}, {"probe", 256}, {"part", .3}, {"keep", 3}, {"epochs", 3}, {"rate", .006},
                                     {"decay", .001}, {"stray", .5}, {"seed", 1}, {"threads", std::max(1u, std::thread::hardware_concurrency() / 2)}, {"fresh", 0}};
  for (int i = 3; i < argc; ++i) {
    const std::string s = argv[i];
    const auto e = s.find('=');
    if (e == s.npos || !keys.count(s.substr(0, e))) return std::fprintf(stderr, "%s?\n", argv[i]), 2;
    keys[s.substr(0, e)] = std::atof(s.c_str() + e + 1);
  }
  const int threads = int(keys["threads"]);
  std::vector<std::vector<Cell>> games;
  {
    std::ifstream in(argv[1]);
    for (std::string line; std::getline(in, line);) {
      std::vector<Cell> cells;
      const char* p = line.c_str();
      for (char* end;; p = end) {
        const long long q = std::strtoll(p, &end, 10);
        if (end == p) break;
        p = end;
        cells.push_back({q, std::strtoll(p, &end, 10)});
      }
      if (cells.size() > 5) games.push_back(std::move(cells));
    }
  }
  const std::size_t held = games.size() / 10, open = games.size() - held;
  std::printf("%zu games, %zu of them held out, %zu numbers\n", games.size(), held, size);

  std::mt19937_64 rng(static_cast<std::uint64_t>(keys["seed"]));
  Weights w(size);
  {
    std::size_t i = 0;
    each(guesses, [&](auto& x, float scale) { x = std::remove_reference_t<decltype(x)>(numbers[i]), w[i] = float(double(numbers[i]) / scale), ++i; });
  }
  if (keys["fresh"]) {
    std::normal_distribution<float> normal;
    const auto fill = [&](int from, int n, float scale) { std::generate_n(w.begin() + from, n, [&] { return normal(rng) * scale; }); };
    fill(0, at.in[0], .05f), fill(at.first[0], int(size) - at.first[0], .05f);
    for (int k = 0; k < 2; ++k) std::generate_n(w.begin() + at.bias[k], wide, [&] { return std::uniform_real_distribution<float>(0, .3f)(rng); });
    for (int h = 0; h < 4; ++h) fill(at.in[h], wide * deep, std::sqrt(2.f / wide)), fill(at.shift[h], deep, 0), fill(at.out[h], deep, std::sqrt(1.f / deep)), w[std::size_t(at.base[h])] = -3;
    install(w);
  }

  // A position, the player who is to win and with how many stones. Half of them are among the last thirty of a game, and half of all
  // have a few stones more that the game has later, like the leaves of a search.
  struct Question {
    std::vector<Cell> cells;
    int player, left;
  };
  const double stray = keys["stray"];
  const auto draw = [&](Dice& dice, bool test) {
    const auto& game = games[test ? open + std::size_t(dice() * double(held)) : std::size_t(dice() * double(open))];
    const std::size_t from = dice() < .5 && game.size() > 35 ? game.size() - 30 : 5, n = from + std::size_t(dice() * double(game.size() + 1 - from));
    Question out{{game.begin(), game.begin() + std::ptrdiff_t(n)}, 0, 0};
    if (dice() < stray)
      for (int k = 1 + int(dice() * 3); k--;)
        if (const std::size_t i = n + std::size_t(dice() * 16); i < game.size() && std::ranges::find(out.cells, game[i]) == out.cells.end()) out.cells.push_back(game[i]);
    const int mover = Solver::owner(out.cells.size());
    const bool own = dice() < .5;
    out.player = own ? mover : 1 - mover, out.left = own && out.cells.size() % 2 == 0 ? 1 : 2;
    return out;
  };
  // False if the solver cannot take it or somebody has six.
  const auto put = [](Solver& s, const Question& q) {
    s.sync(q.cells);
    bool over = false;
    for (const auto& axis : s.board().lines)
      for (const Line& line : axis) over |= line.six(0) || line.six(1);
    return !over && s.fits();
  };
  using Clock = std::chrono::steady_clock;
  const auto since = [](Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); };

  // The part of the questions of held out games that few nodes answer.
  const auto test = [&](const char* name) {
    static constexpr std::array<std::uint32_t, 6> budgets{16, 32, 64, 128, 256, 1024};
    constexpr int asked = 40000;
    std::array<std::atomic<int>, budgets.size()> won{};
    std::atomic<int> next = 0;
    together(threads, [&](int) {
      Solver s(12);
      for (int i; (i = next++) < asked;) {
        Dice dice{std::uint64_t(i) * 0x9e3779b97f4a7c15u + 1};
        for (int k = 0; k < 8; ++k) dice();
        const Question q = draw(dice, true);
        for (std::size_t b = put(s, q) ? 0 : budgets.size(); b < budgets.size(); ++b) {
          s.clear_table();
          if (s.attack(q.player, q.left, budgets[b]).verdict != Verdict::win) continue;
          for (; b < budgets.size(); ++b) ++won[b];
        }
      }
    });
    std::printf("%s: won within", name);
    for (std::size_t b = 0; b < budgets.size(); ++b) std::printf(" %u: %.2f%%", budgets[b], 100. * won[b] / asked);
    std::printf("\n"), std::fflush(stdout);
  };
  test("before");

  std::deque<std::unique_ptr<Lessons>> kept;
  for (int round = 0; round < int(keys["rounds"]); ++round) {
    auto began = Clock::now();
    auto lessons = std::make_unique<Lessons>(), exam = std::make_unique<Lessons>();
    std::mutex mutex;
    std::atomic<long long> next = 0;
    const auto count = (long long)(keys["positions"]);
    together(threads, [&](int t) {
      Solver s(12);
      Lessons mine, other;
      Dice dice{(std::uint64_t(round * 1000 + t) + std::uint64_t(keys["seed"]) * 1000003) * 0x9e3779b97f4a7c15u};
      for (long long i; (i = next++) < count + count / 10;) {
        const Question q = draw(dice, i >= count);
        if (!put(s, q)) continue;
        s.clear_table();
        s.attack(q.player, q.left, std::uint32_t(keys["nodes"]));
        std::unordered_set<Word> seen;
        s.enter(q.player), s.won_ = {};
        walk(s, q.player, q.left, std::uint32_t(keys["probe"]), keys["part"], dice, seen, i < count ? mine : other);
      }
      std::lock_guard lock(mutex);
      lessons->join(mine), exam->join(other);
    });
    std::printf("round %d: %zu lessons in %.0f s", round + 1, lessons->begin.size(), since(began)), std::fflush(stdout);
    kept.push_back(std::move(lessons));
    if (kept.size() > std::size_t(keys["keep"])) kept.pop_front();
    std::vector<const std::uint8_t*> all;
    for (const auto& k : kept)
      for (const std::size_t b : k->begin) all.push_back(k->bytes.data() + b);
    began = Clock::now();
    const Loss before = examine(w, *exam, threads), during = practise(w, all, keys["epochs"], keys["rate"] * (round ? .5 : 1), keys["decay"], threads, rng), after = examine(w, *exam, threads);
    std::printf(", %.0f s to learn; surprise at untried attacks and at positions reached: %.4f %.4f, held out %.4f %.4f, before %.4f %.4f\n", since(began), during.untried / double(during.all),
                during.reached / double(during.open), after.untried / double(after.all), after.reached / double(after.open), before.untried / double(before.all), before.reached / double(before.open));
    install(w), save(argv[2]);
    test("  now");
  }
}

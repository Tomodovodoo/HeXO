// Board renderer of the packed replay store (python/replay.py). Plain C interface without global state; calls on
// different output buffers may run on different threads.
//
// A game is a list of placements; ply 0 is player 0's single stone, then the players alternate two-stone turns. A
// request names one ply t of one game and one of the twelve hex symmetries, and is rendered as the position before that
// placement: the box of its stones plus `margin` cells, one byte per cell, with every training target of the position.
// Legal cells outside the box are not drawn; the targets lump them together as "far".
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include "threat_solver.hpp"

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {
constexpr int RADIUS = 8;    // legal placements lie within this hex distance of a stone
constexpr int AXES[3][2] = {{1, 0}, {0, 1}, {1, -1}};
// Cell code bits, as in python/hexstrip.py; LINE marks the six that ended the game.
enum : uint8_t { OWN = 1, OPPONENT = 2, LEGAL = 4, CROP = 8, TURN = 16, PREVIOUS = 32, TWO = 64, LINE = 128 };
enum : uint8_t { WON = 4, LOST = 8 };    // ply flags: a proven result for the side to move (1 and 2 are the sampler's)

struct Store {
    const int64_t *start;     // [games+1] first ply of every game
    const int8_t *winner;     // [games] 0, 1, or -1 without a result
    const int16_t *moves;     // [plies][2] q, r
    const float *root;        // [plies] search value for the side to move, NaN without one
    const uint8_t *flags;     // [plies]
    const int64_t *offset;    // [plies+1] policy entries of every ply
    const int16_t *cell;      // [entries][2] q, r
    const float *prob;        // [entries], summing to 1 per ply
};

struct Request {
    int64_t ply;       // global ply index: start[game] <= ply < start[game+1]
    int32_t game;
    int32_t symmetry;
};

// Per request: the box, the number of policy entries it may write per head, and what it holds.
struct Size {
    int32_t height, width, entries[3];
};
struct Target {
    float far[3];             // target mass on far cells for the policy, partner and reply heads
    float weight[3];          // 1 when that head has a target
    float value[4];           // win probability of the side to move: result, then averages over the given horizons
    float value_weight[4];
    float known[3];           // 1 when the board after 6 and after 20 placements is known; the winning line: +1 own, -1 opponent's
    int32_t far_cells;        // legal cells that are not drawn
    int32_t remaining;        // placements left this turn
    int32_t cells;            // drawn cells
    int32_t x, y;             // the box's first cell in the request's symmetry
};

int player_at(int64_t t) { return int(((t+1)/2) & 1); }
int remaining_at(int64_t t) { return t & 1 ? 2 : 1; }

struct Position {
    const Store &s;
    const int32_t *m;             // (x, y) = (q*m[0] + r*m[2], q*m[1] + r*m[3])
    int64_t first, end, t;        // t counts from the game's start
    int x0, y0, height, width;    // the box: x0 <= x < x0+width
    Position(const Store &store, const Request &r, const int32_t *symmetries, int margin)
        : s(store), m(symmetries+4*r.symmetry), first(s.start[r.game]), end(s.start[r.game+1]), t(r.ply-first) {
        int low[2] = {1 << 30, 1 << 30}, high[2] = {-(1 << 30), -(1 << 30)};
        for (int64_t p = first; p < first+t; ++p) {
            int at[2];
            place(s.moves+2*p, at[0], at[1]);
            for (int k = 0; k < 2; ++k) low[k] = std::min(low[k], at[k]), high[k] = std::max(high[k], at[k]);
        }
        x0 = low[0]-margin, y0 = low[1]-margin;
        width = high[0]-low[0]+1+2*margin, height = high[1]-low[1]+1+2*margin;
    }
    void place(const int16_t *cell, int &x, int &y) const {
        x = cell[0]*m[0]+cell[1]*m[2], y = cell[0]*m[1]+cell[1]*m[3];
    }
    int64_t entries(int64_t p) const { return s.offset[p+1]-s.offset[p]; }
};

// Rows of cells within `radius` of a stone, over a box that reaches at least as far beyond the stones. The hex ball is the sum
// of the segments 0..radius along (1,0), (0,1) and (-1,1), shifted by (0,-radius); each segment takes a few doubling steps.
void reach(std::vector<uint8_t> &grid, std::vector<uint8_t> &line, int height, int width, int radius = RADIUS) {
    for (int covered = 1, k; covered <= radius; covered += k) {
        k = std::min(covered, radius+1-covered);
        for (int y = 0; y < height; ++y) {
            uint8_t *row = &grid[size_t(y)*width];
            std::memcpy(line.data(), row, width);
            for (int x = k; x < width; ++x) row[x] |= line[x-k];
        }
    }
    for (int dx = 0; dx <= 1; ++dx)
        for (int covered = 1, k; covered <= radius; covered += k) {
            k = std::min(covered, radius+1-covered);
            for (int y = height-1; y >= k; --y) {
                uint8_t *row = &grid[size_t(y)*width];
                const uint8_t *from = &grid[size_t(y-k)*width]+dx*k;
                for (int x = 0; x < width-dx*k; ++x) row[x] |= from[x];
            }
        }
}

// The cells of a straight run of at least six stones of `winner` through the last placement, or none.
std::vector<std::pair<int, int>> winning_line(const Store &s, int64_t first, int64_t end, int winner) {
    std::vector<std::pair<int, int>> run;
    if (winner < 0 || end <= first || player_at(end-1-first) != winner) return run;
    std::vector<std::pair<int, int>> stones;
    for (int64_t p = first; p < end; ++p)
        if (player_at(p-first) == winner) stones.push_back({s.moves[2*p], s.moves[2*p+1]});
    const std::pair<int, int> last = stones.back();
    std::sort(stones.begin(), stones.end());
    for (const auto &axis : AXES) {
        run.assign(1, last);
        for (int sign : {1, -1})
            for (int k = 1;; ++k) {
                const std::pair<int, int> at = {last.first+sign*k*axis[0], last.second+sign*k*axis[1]};
                if (!std::binary_search(stones.begin(), stones.end(), at)) break;
                run.push_back(at);
            }
        if (run.size() >= 6) return run;
    }
    run.clear();
    return run;
}
}

API int hxr_request_bytes() { return sizeof(Request); }
API int hxr_target_bytes() { return sizeof(Target); }

// The policy of row i over the native legal order (empty cells within RADIUS of a stone, by q then r) is
// probs[offsets[i]..offsets[i+1]]. Writes its entries of at least `threshold`, at most `limit` of them, renormalised;
// kept[i] counts them and is -1 when the legal list has another length. Returns the total, or -1 when `capacity` is short.
API int64_t hxr_sparse(const int64_t *start, const int16_t *moves, const int32_t *game, const int32_t *ply, int rows,
                       const int64_t *offsets, const float *probs, float threshold, int limit, int64_t capacity,
                       int32_t *kept, int16_t *cells, float *out) {
    int64_t total = 0;
    std::vector<uint8_t> grid, line;
    std::vector<std::pair<float, int32_t>> best;
    for (int i = 0; i < rows; ++i) {
        kept[i] = 0;
        const int64_t n = offsets[i+1]-offsets[i];
        if (!n) continue;
        const int16_t *m = moves+2*start[game[i]];
        int low[2] = {1 << 30, 1 << 30}, high[2] = {-(1 << 30), -(1 << 30)};
        for (int p = 0; p < ply[i]; ++p)
            for (int k = 0; k < 2; ++k) low[k] = std::min<int>(low[k], m[2*p+k]), high[k] = std::max<int>(high[k], m[2*p+k]);
        if (!ply[i]) { kept[i] = -1; continue; }
        const int width = high[0]-low[0]+1+2*RADIUS, height = high[1]-low[1]+1+2*RADIUS;    // x = q, y = r
        grid.assign(size_t(width)*height, 0), line.resize(width);
        for (int p = 0; p < ply[i]; ++p) grid[size_t(m[2*p+1]-low[1])*width+m[2*p]-low[0]+RADIUS] = 1;
        reach(grid, line, height, width);
        for (int p = 0; p < ply[i]; ++p) grid[size_t(m[2*p+1]-low[1]+RADIUS)*width+m[2*p]-low[0]+RADIUS] = 0;
        best.clear();
        int64_t at = 0;
        const float *p = probs+offsets[i];
        for (int x = 0; x < width; ++x)
            for (int y = 0; y < height; ++y)
                if (grid[size_t(y)*width+x]) {
                    if (at < n && p[at] >= threshold) best.push_back({p[at], y*width+x});
                    ++at;
                }
        if (at != n) { kept[i] = -1; continue; }
        if (int(best.size()) > limit) {
            std::nth_element(best.begin(), best.begin()+limit, best.end(), [](auto a, auto b) { return a.first > b.first; });
            best.resize(limit);
        }
        if (total+int64_t(best.size()) > capacity) return -1;
        double sum = 0;
        for (auto &b : best) sum += b.first;
        for (auto &b : best) {
            cells[2*total] = int16_t(b.second%width-RADIUS+low[0]), cells[2*total+1] = int16_t(b.second/width-RADIUS+low[1]);
            out[total++] = float(b.first/sum);
        }
        kept[i] = int(best.size());
    }
    return total;
}

// Whether the threat solver decides the positions before placements `plies`, with nodes[0] nodes for a win of the side to move,
// nodes[1] for the opponent's and nodes[2] for trying defences (Solver::analyse): 1 for a win of the side to move, -1 for a
// loss, 0 otherwise. A position with fewer than two stones is never decided.
API void hxr_settled(const Store *s, const int64_t *plies, const int32_t *game, int n, const uint32_t *nodes, int8_t *out) {
    struct Stone { int64_t q, r; };
    hexo::threat::Solver solver;
    std::vector<Stone> stones;
    for (int i = 0; i < n; ++i) {
        stones.clear();
        for (int64_t p = s->start[game[i]]; p < plies[i]; ++p) stones.push_back({s->moves[2*p], s->moves[2*p+1]});
        out[i] = 0;
        if (stones.size() < 2) continue;
        solver.clear_table();    // the answer depends on the position alone
        solver.sync(stones);
        const int64_t t = int64_t(stones.size());
        const auto verdict = solver.analyse(player_at(t), remaining_at(t), {nodes[0], nodes[1], nodes[2]}).verdict;
        out[i] = verdict == hexo::threat::Verdict::win ? 1 : verdict == hexo::threat::Verdict::loss ? -1 : 0;
    }
}

API void hxr_measure(const Store *s, const Request *requests, int n, const int32_t *symmetries, int margin, Size *sizes) {
    for (int i = 0; i < n; ++i) {
        const Position b(*s, requests[i], symmetries, margin);
        Size &size = sizes[i];
        size.height = b.height, size.width = b.width;
        const int64_t p = requests[i].ply, reply = p+remaining_at(b.t);
        const auto entries = [&](int64_t q) { return int32_t(q >= b.end ? 0 : std::max<int64_t>(1, b.entries(q))); };
        size.entries[0] = int32_t(b.entries(p));
        size.entries[1] = remaining_at(b.t) == 2 ? entries(p+1) : 0;
        size.entries[2] = entries(reply)+entries(reply+1);
    }
}

// Turns every request's symmetry s into the s-th, counted around, of those that draw its position on a box whose longer
// side is shortest. The evaluator (encode in gumbel.cpp) always takes one of these.
API void hxr_tighten(const Store *s, Request *requests, int n, const int32_t *symmetries) {
    for (int i = 0; i < n; ++i) {
        Request r = requests[i];
        int side[12], best = 1 << 30, count = 0;
        for (r.symmetry = 0; r.symmetry < 12; ++r.symmetry) {
            const Position b(*s, r, symmetries, 0);
            const int longer = side[r.symmetry] = std::max(b.width, b.height);
            if (longer < best) best = longer, count = 0;
            count += longer == best;
        }
        int left = requests[i].symmetry%count, k = 0;
        while (side[k] != best || left--) ++k;
        requests[i].symmetry = k;
    }
}

// Renders request i into codes and when from cell first[i] on, (height+1) rows of stride[i] cells. Everything outside the
// box and, with `near`, every cell more than `margin` steps from all stones is not drawn: it is zero in both. when = u - t + 1
// (at most 255) for a drawn cell that placement u of the game's rest fills, 0 for the others.
// Its entries of head h go to entry_cell (index into codes) and entry_prob from entry[3*i+h] on; unused places get
// probability 0. decay[k] weighs successive search values of the k-th temporal average.
API void hxr_render(const Store *s, const Request *requests, int n, const int32_t *symmetries, int margin, int near, const int64_t *first,
                    const int32_t *stride, const int64_t *entry, const float *decay, uint8_t *codes, uint8_t *when,
                    int64_t *entry_cell, float *entry_prob, Target *targets) {
    std::vector<uint8_t> grid, line, close;    // legal cells and the stones; drawn cells
    for (int i = 0; i < n; ++i) {
        const Position b(*s, requests[i], symmetries, margin);
        const int64_t t = b.t, T = b.end-b.first, p = requests[i].ply;
        const int me = player_at(t), remaining = remaining_at(t), w = stride[i], winner = s->winner[requests[i].game];
        Target &out = targets[i];
        std::memset(&out, 0, sizeof out);
        out.remaining = remaining, out.x = b.x0, out.y = b.y0;
        uint8_t *code = codes+first[i], *later = when+first[i];
        std::memset(code, 0, size_t(b.height+1)*w), std::memset(later, 0, size_t(b.height+1)*w);
        const auto inside = [&](int x, int y) { return x >= b.x0 && x < b.x0+b.width && y >= b.y0 && y < b.y0+b.height; };
        const auto index = [&](int x, int y) { return size_t(y-b.y0)*w+(x-b.x0); };

        // Legal cells over the stones' box plus RADIUS; the drawn box lies `inset` cells inside it.
        const int inset = RADIUS-margin, W = b.width+2*inset, H = b.height+2*inset;
        grid.assign(size_t(W)*H, 0), line.resize(W), close.assign(size_t(b.height)*b.width, !near);
        const uint8_t base = CROP | (remaining == 2 ? TWO : 0);
        for (int y = 0; y < b.height; ++y) std::memset(code+size_t(y)*w, base, b.width);
        for (int64_t u = 0; u < T; ++u) {
            int x, y;
            b.place(s->moves+2*(b.first+u), x, y);
            if (u >= t) {
                if (inside(x, y)) later[index(x, y)] = uint8_t(std::min<int64_t>(255, u-t+1));
                continue;
            }
            grid[size_t(y-b.y0+inset-RADIUS)*W+(x-b.x0+inset)] = 1;
            if (near) close[size_t(y-b.y0-margin)*b.width+(x-b.x0)] = 1;
            uint8_t &c = code[index(x, y)];
            c |= player_at(u) == me ? OWN : OPPONENT;
            const int64_t turn = remaining == 2 || !t ? t : t-1;    // the first ply of this turn
            if (u >= turn) c |= TURN;
            else if (u >= turn-2) c |= PREVIOUS;
        }
        reach(grid, line, H, W);
        if (near) reach(close, line, b.height, b.width, margin);
        int total = 0, drawn = 0;
        for (uint8_t g : grid) total += g;
        for (uint8_t c : close) out.cells += c;
        for (int y = 0; y < b.height; ++y)
            for (int x = 0; x < b.width; ++x) {
                const uint8_t g = grid[size_t(y+inset)*W+x+inset] & close[size_t(y)*b.width+x];
                drawn += g;
                uint8_t &c = code[size_t(y)*w+x];
                if (!close[size_t(y)*b.width+x]) c = later[size_t(y)*w+x] = 0;
                if (g && !(c & (OWN | OPPONENT))) c |= LEGAL;
            }
        out.far_cells = total-drawn;    // every stone lies in the box, so both counts hold all of them

        const auto line_cells = winning_line(*s, b.first, b.end, winner);
        for (const auto &c : line_cells) {
            const int16_t cell[2] = {int16_t(c.first), int16_t(c.second)};
            int x, y;
            b.place(cell, x, y);
            if (inside(x, y) && code[index(x, y)]) code[index(x, y)] |= LINE;
        }
        const bool finished = !line_cells.empty();    // otherwise the game was adjudicated or capped before its end
        out.known[0] = finished || t+6 <= T, out.known[1] = finished || t+20 <= T;
        out.known[2] = !finished ? 0.f : winner == me ? 1.f : -1.f;

        // Policies: this stone, the partner stone of this turn, both stones of the opponent's reply. A stone without a
        // stored policy counts as its placement.
        const auto add = [&](int head, int64_t &at, int64_t q, float share) {
            const auto put = [&](const int16_t *cell, float mass) {
                int x, y;
                b.place(cell, x, y);
                const bool drawn_here = inside(x, y) && code[index(x, y)] & LEGAL;
                entry_cell[at] = drawn_here ? int64_t(first[i]+index(x, y)) : first[i];
                entry_prob[at++] = drawn_here ? mass : 0.f;
                if (!inside(x, y) || !(code[index(x, y)] & CROP)) out.far[head] += mass;    // an occupied cell cannot be a target: drop it
            };
            if (b.entries(q))
                for (int64_t e = s->offset[q]; e < s->offset[q+1]; ++e) put(s->cell+2*e, s->prob[e]*share);
            else put(s->moves+2*q, share);
        };
        for (int head = 0; head < 3; ++head) {
            const int64_t from = entry[3*i+head];
            int64_t at = from;
            const int64_t q = p+(head == 0 ? 0 : head == 1 ? 1 : remaining);
            if (head == 0 ? b.entries(p) > 0 : head == 1 ? remaining == 2 && q < b.end : q < b.end) {
                const bool pair = head == 2 && q+1 < b.end;
                add(head, at, q, pair ? .5f : 1.f);
                if (pair) add(head, at, q+1, .5f);
            }
            if (!out.far_cells) out.far[head] = 0.f;
            double sum = out.far[head];
            for (int64_t e = from; e < at; ++e) sum += entry_prob[e];
            out.weight[head] = sum > 1e-3 ? 1.f : 0.f;
            const float scale = sum > 1e-3 ? float(1/sum) : 0.f;
            for (int64_t e = from; e < at; ++e) entry_prob[e] *= scale;
            out.far[head] *= scale;
        }

        // Values. The k-th average weighs the search value j plies ahead by decay^j and the result by the rest; missing
        // values leave the average, and the weight is the share that is known.
        const uint8_t flags = s->flags[p];
        const float result = flags & WON ? 1.f : flags & LOST ? 0.f : winner < 0 ? .5f : float(winner == me);
        out.value[0] = result, out.value_weight[0] = flags & (WON | LOST) || winner >= 0;
        for (int k = 0; k < 3; ++k) {
            double left = 1, sum = 0, known = 0;
            for (int64_t u = t; u < T && left > 1e-3; ++u) {
                const float v = s->root[b.first+u];
                const double share = left*(1-decay[k]);
                if (!std::isnan(v)) sum += share*(1+(player_at(u) == me ? v : -v))/2, known += share;
                left *= decay[k];
            }
            if (winner >= 0) sum += left*(winner == me), known += left;
            out.value[k+1] = known > 0 ? float(sum/known) : .5f, out.value_weight[k+1] = float(known);
        }
    }
}

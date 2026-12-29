// What the native neural queue, its packed batches and its producers hand each other inside the library.
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gumbel {
// Names a position by 128 bits, the sums of scrambled terms of its stones: different positions have different keys, but for
// a chance nobody will meet.
struct Key {uint64_t a=0,b=0;bool operator==(const Key&)const=default;};
// The key of a position's full network context: its stones by colour, the stone placed earlier in this turn and the
// opponent's last turn. It is that of a history of placements, or of a tree's pending request.
Key context(const int64_t* history,int count);
Key context(void* tree,int request);
}
namespace feeding {
using gumbel::Key;
struct KeyHash {size_t operator()(const Key& k)const noexcept {return size_t(k.a);}};
template<class T> using KeyMap=std::unordered_map<Key,T,KeyHash>;

// One evaluation, shared by every request, node, cache and queue that needs it: a logit per legal move in sorted order
// and the mover's value. `actions` and `values` are set only when a caller listed its moves with a value each, which
// the request then checks against its own. No logits: the position has no evaluation. `doubt` is the squared error that the
// network expects of its value as a win probability, 0 from one that does not say.
struct Prediction {
 std::vector<float> logits;double value=0;std::vector<int64_t> actions;std::vector<double> values;double doubt=0;
 // Of complete(): the largest logit and the sum of e^(logit-top), the best move of every `block` moves with the sum of
 // e^(logit-best's) over them, the best moves of all, and the value, or the policy's mean of `values`. Of equal moves the
 // first is the better one.
 static constexpr int block=32;
 struct Block {float mass=0;int best=-1;};
 float top=0;double mass=0;std::vector<Block> blocks;int leaders=0;std::array<uint16_t,16> leading{};double mean=0;
 // Derives the rest from logits and values; throws unless they are finite and the values within [-1, 1].
 void complete();
};
using PredictionPtr=std::shared_ptr<const Prediction>;
// An evaluation in a caller's own arrays.
PredictionPtr listed(const int64_t* actions,const double* logits,const double* values,int64_t count);

// The context of a queued or submitted task.
Key task_context(void* feed,uint64_t task);
// Completes submitted tasks. A prediction without logits stops the trees that asked for it: they are detached and
// returned, for their owner to stop.
std::vector<void*> install(void* feed,const std::vector<uint64_t>& tasks,const std::vector<PredictionPtr>& predictions);
}

namespace packing {
// The network's view of a position: the rectangle around every stone and legal move, in the first of the board's twelve
// orientations that needs the smallest square. Past 256 cells it is `partial`: it keeps the stones with a margin of
// four, and legal moves may lie outside. (left, top) is the oriented cell at its first corner.
struct Crop {int symmetry=0,height=0,width=0;bool partial=false;int64_t left=0,top=0;};
// Height and width of the canvas around a crop: the smallest square bucket, or each side rounded up to a multiple of 8.
std::pair<int,int> canvas(const Crop& crop,bool rectangular);
// Renders a crop's cells (gumbel::draw) as hexcrop's eight planes: the crop in the middle of its canvas, the canvas in
// the first corner of planes of `area` cells with rows `stride` apart, zero elsewhere.
void render(const uint8_t* cells,const Crop& crop,int remaining,int height,int width,uint8_t* planes,size_t area,int stride);
// Stores a batch row's evaluation from finite logits: the policy of every cell of its crop, without the outer `inset` on
// every side and UNSEEN where the network does not see the cell, the policy of all legal cells beyond them together, the win
// and the doubt. Throws on a completed row.
constexpr float UNSEEN=-1e30f;
constexpr float NO_DOUBT=-1e9f;   // as a logit, the doubt of a network without that output: exactly 0
void decode(void* batch,int row,int inset,const float* policy,float far,float win,float doubt=NO_DOUBT);
// A decoded batch's evaluations by row, without logits for a position that could not be encoded.
const std::vector<feeding::PredictionPtr>& predictions(const void* batch);
}
namespace gumbel {
// A legal move. A game starts at the origin and grows by at most eight cells a placement: room for 4096 placements.
struct Move {int16_t q=0,r=0;};
using Moves=std::vector<Move>;
// A pending leaf for a batch row, with its legal moves in sorted order. No crop: the position is too wide to encode.
struct Leaf {std::optional<packing::Crop> crop;int remaining=0;std::shared_ptr<const Moves> moves;};
Leaf leaf(void* tree,int request);
// Tells a search that a pending request waits for the network, so that other threads can study its position (Scouts).
void waits(void* tree,int request);
// Completes a pending request with the evaluation of its position.
void evaluate(void* tree,int request,const feeding::PredictionPtr& prediction);
// Draws a pending leaf into its zeroed crop, a byte per cell: own stone 1, opponent's 2, legal 4, placed this turn 8,
// placed in the opponent's last turn 16. `index` receives each legal move's cell, -1 outside; returns the number outside.
int draw(void* tree,int request,const packing::Crop& crop,uint8_t* cells,int32_t* index);
}

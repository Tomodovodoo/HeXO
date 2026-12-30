// What the native neural queue, its packed batches and its producers hand each other inside the library.
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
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
// the request then checks against its own. No moves: the position has no evaluation. `doubt` is the squared error that the
// network expects of its value as a win probability, 0 from one that does not say.
struct Prediction {
 double value=0;std::vector<int64_t> actions;std::vector<double> values;double doubt=0;
 // Of complete(): the number of moves, the largest logit and the sum of e^(logit-top), the best move of every `block` moves
 // with the sum of e^(logit-best's) over them, the best moves of all, and the value, or the policy's mean of `values`. Of
 // equal moves the first is the better one.
 static constexpr int block=32;
 struct Block {float mass=0;int best=-1;};
 int moves=0;float top=0;double mass=0;std::vector<Block> blocks;int leaders=0;std::array<uint16_t,16> leading{};double mean=0;
 // Takes the logits of all moves and derives the rest. Throws unless they are finite and the values within [-1, 1]. `far` is
 // the logit that the moves beyond the network's view have in common.
 void complete(std::span<const float> all,std::optional<float> far={});
 float logit(int i)const {
  if(apart.empty())return logits[size_t(i)];
  const auto& word=apart[size_t(i)/64];const uint64_t bit=uint64_t(1)<<(i%64);
  return word.moves&bit?logits[size_t(word.before+std::popcount(word.moves&(bit-1)))]:common;
 }
 // Its memory.
 size_t bytes()const {
  return sizeof *this+actions.capacity()*sizeof(int64_t)+values.capacity()*sizeof(double)+blocks.capacity()*sizeof(Block)
   +logits.capacity()*sizeof(float)+apart.capacity()*sizeof(Word);
 }
private:
 // Where many moves have the logit `far`, it is kept once, as `common`. Then `logits` has those of the other moves, in order,
 // and `apart` says which these are: 64 moves to a word, with the number of such moves before them.
 struct Word {uint64_t moves=0;int before=0;};
 std::vector<float> logits;std::vector<Word> apart;float common=0;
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
// The orientations: (q, r) lies at (qq*q+qr*r, rq*q+rr*r).
struct Orientation {int qq,qr,rq,rr;};
inline constexpr std::array<Orientation,12> orientations=[]{
 std::array<Orientation,12> out{};
 for(int k=0;k<12;++k){
  auto turn=[k](int q,int r){if(k>=6)std::swap(q,r);for(int i=0;i<k%6;++i){const int left=-r;r+=q;q=left;}return std::pair{q,r};};
  const auto q=turn(1,0),r=turn(0,1);out[size_t(k)]={q.first,r.first,q.second,r.second};
 }
 return out;
}();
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
// The legal moves of a position in sorted order. Along r they lie in runs of a dozen or so, and only the runs are kept.
class Moves {
 struct Run {Move start;int before;};   // its first move, and how many moves come before that
 std::vector<Run> runs;int count=0;
 int length(size_t k)const {return (k+1<runs.size()?runs[k+1].before:count)-runs[k].before;}
public:
 void reserve(size_t size){runs.reserve(size);}
 // Adds the moves (q, r) to (q, r+size-1), which come after all others.
 void add(int64_t q,int64_t r,int size){runs.push_back({{int16_t(q),int16_t(r)},count});count+=size;}
 int size()const {return count;}
 size_t bytes()const {return sizeof *this+runs.capacity()*sizeof(Run);}
 Move operator[](int i)const {
  const auto& run=*std::prev(std::upper_bound(runs.begin(),runs.end(),i,[](int i,const Run& run){return i<run.before;}));
  return {run.start.q,int16_t(run.start.r+i-run.before)};
 }
 // The number of a move, -1 when it is not legal.
 int find(int64_t q,int64_t r)const {
  const auto after=std::upper_bound(runs.begin(),runs.end(),std::pair(q,r),[](const auto& c,const Run& run){return c<std::pair(int64_t(run.start.q),int64_t(run.start.r));});
  if(after==runs.begin())return -1;
  const size_t k=size_t(after-runs.begin())-1;const int64_t along=r-runs[k].start.r;
  return runs[k].start.q==q && along<length(k)?int(runs[k].before+along):-1;
 }
 // Calls f(first move, its number, size) for every run.
 template<class F> void each(F f)const {for(size_t k=0;k<runs.size();++k)f(runs[k].start,runs[k].before,length(k));}
};
// A pending leaf for a batch row, with its legal moves. No crop: the position is too wide to encode.
struct Leaf {std::optional<packing::Crop> crop;int remaining=0;std::shared_ptr<const Moves> moves;};
Leaf leaf(void* tree,int request);
// Tells a search that a pending request waits for the network, so that other threads can study its position (Scouts).
void waits(void* tree,int request);
// Completes a pending request with the evaluation of its position.
void evaluate(void* tree,int request,const feeding::PredictionPtr& prediction);
// Draws a pending leaf into its zeroed crop, a byte per cell: own stone 1, opponent's 2, legal 4, placed this turn 8,
// placed in the opponent's last turn 16.
void draw(void* tree,int request,const packing::Crop& crop,uint8_t* cells);
}
namespace packing {
// Goes through the legal moves that lie on a part of a position's crop, `width` by `height` cells from (left, top) on. For
// every run of them f(first, size, at, step): the number of its first move, how many there are, the first one's place on the
// part, whose rows are `stride` apart, and how far the next one's is from it.
template<class F> void trace(const gumbel::Moves& moves,const Crop& crop,int left,int top,int width,int height,int64_t stride,F f){
 const auto& o=orientations[size_t(crop.symmetry)];
 // The steps k along a line that starts at x and goes by dx for which it lies within [0, size).
 const auto within=[](int64_t x,int dx,int64_t size,int64_t& from,int64_t& to){
  if(dx){from=std::max(from,dx>0?-x:x-size+1);to=std::min(to,dx>0?size-x:x+1);}else if(x<0 || x>=size)to=from;
 };
 moves.each([&](gumbel::Move m,int first,int size){
  const int64_t x=o.qq*m.q+o.qr*m.r-crop.left-left,y=o.rq*m.q+o.rr*m.r-crop.top-top;int64_t from=0,to=size;
  within(x,o.qr,width,from,to);within(y,o.rr,height,from,to);
  if(from<to)f(first+int(from),int(to-from),(y+from*o.rr)*stride+x+from*o.qr,o.rr*stride+o.qr);
 });
}
}

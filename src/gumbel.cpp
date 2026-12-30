// Native placement-tree scheduling. Algorithm reference: DeepMind mctx.
#include "hexo.cpp"
#include "fastmath.hpp"
#include "gumbel_feed.hpp"
#include "thread_error.hpp"
#include "threat_solver.cpp"
#include "gumbel_board.hpp"
#include "gumbel_scouts.hpp"
#include <atomic>
#include <cstddef>
#include <memory>
#include <memory_resource>
#include <utility>
#include <random>
#include <map>
#include <numeric>
#include <array>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <bitset>
#include <optional>
#ifdef HEXO_RECLAIM_PROFILE
#include <chrono>
#include <cstdio>
#endif
namespace gumbel {
struct Node;
struct Tree;
// What is proven of a legal move: who wins (-1 while nothing is), its distance and bound.
struct Proof {
 int16_t distance=-1;int8_t winner=-1;bool bound=false;
 constexpr Proof()=default;
 constexpr Proof(int won,int plies,bool least):distance(int16_t(plies)),winner(int8_t(won)),bound(least){}
 bool operator==(const Proof&)const=default;
};
struct EdgeProof : Proof {
 Move action;
 EdgeProof(Cell c,int winner,int distance,bool bound):Proof(winner,distance,bound),action{int16_t(c.q),int16_t(c.r)}{}
};
// A proven position: its mover, winner, distance and bound, the stones it holds and the edge proofs gathered from its
// expanded nodes (for a win its winning moves, for a loss each move's resistance). `edges` lists them sorted by action.
// `others` holds for all legal moves that are not listed: a threat may refute a thousand of them alike.
struct Outcome {
 int player=0,winner=-1,distance=-1,stones=0;bool bound=false;std::vector<EdgeProof> edges;Proof others;
 bool witnessed()const {return winner==player && (others.winner==winner || std::any_of(edges.begin(),edges.end(),[&](const EdgeProof& e){return e.winner==winner;}));}
};
// Tightens a proof (winner, distance, bound) to a new one when that is new, contradicts it, or is tighter; true when
// it changed.
template<class Winner,class Distance> bool tighten(int winner,int distance,bool bound,Winner& w,Distance& d,bool& b) {
 if(w>=0 && w==winner && (distance>d || (distance==d && (bound || !b))))return false;
 w=Winner(winner);d=Distance(distance);b=bound;return true;
}
Cell cell(Move m){return {m.q,m.r};}
std::shared_ptr<const Moves> shared_moves(const TreeBoard& board){
 constexpr int64_t most=std::numeric_limits<int16_t>::max()-8;
 if(!board.history.empty())for(int64_t x:board.history.back().box)if(std::abs(x)>most)throw std::runtime_error("Position coordinates out of range");
 auto moves=std::make_shared<Moves>();
 board.legal_runs([&](size_t,size_t runs){moves->reserve(runs);},[&](int64_t q,int64_t r,int size){moves->add(q,r,size);});
 return moves;
}
// A position has two keys: `position` (stones by colour, mover, remaining placements) decides the game value; `context`
// adds the network's turn inputs (the stone placed earlier in this turn, the opponent's previous turn), the same identity
// as dense_selfplay.position_key.
struct KeyHash { size_t operator()(const Key& k)const {return size_t(k.a^mix(k.b));} };
// The x that `mix` turned into y.
constexpr uint64_t unmix(uint64_t y) {
 y=(y^(y>>31)^(y>>62))*0x319642b2d24d8ec3ULL;y=(y^(y>>27)^(y>>54))*0x96de1b173f119089ULL;
 return (y^(y>>30)^(y>>60))-0x9e3779b97f4a7c15ULL;
}
static_assert(unmix(mix(0x123456789abcdefULL))==0x123456789abcdefULL);
// Keys of a position's continuations by one placement. Everything but the new stone's own terms is fixed by the
// position's key and history, so listing every legal continuation neither copies nor hashes the earlier stones.
struct Continuations {
 Key base,turn;uint64_t colour_a,colour_b;bool completes;
 Continuations(Key parent,const std::vector<Cell>& history){
  const size_t n=history.size(),size=n+1;const int player=int((n+1)/2%2),remaining=n==0 || n%2==0?1:2;
  const int next_player=int((size+1)/2%2),next_remaining=size%2==0?1:2;
  colour_a=mix(player+1);colour_b=mix(player+911);completes=size%2;
  base={parent.a-mix(player*3+remaining+17)+mix(next_player*3+next_remaining+17),parent.b-mix(player*3+remaining+71)+mix(next_player*3+next_remaining+71)};
  // The context's last completed turn: the two stones before an unfinished turn, else the new stone and its partner.
  const size_t start=completes?size:n;
  for(size_t i=start>=2?start-2:0;i<std::min(start,n);++i){auto h=CellHash{}(history[i]);turn.a+=mix(h+0x7f1);turn.b+=mix(h+0x3c9);}
 }
 std::pair<Key,Key> operator()(Cell action)const {
  const auto h=CellHash{}(action);const Key position{base.a+mix(h^colour_a),base.b+mix(h+colour_b)};
  if(completes)return {position,{position.a+turn.a+mix(h+0x7f1),position.b+turn.b+mix(h+0x3c9)}};
  return {position,{(position.a^mix(h+0x51))+turn.a,(position.b^mix(h+0x93))+turn.b}};
 }
};
// Removing a possible last placement identifies its predecessor's rule position.
// Neural context is checked separately when that predecessor expands.
Key predecessor(Key child,size_t stones,Cell action) {
 const int mover=int(stones/2%2),player=int((stones+1)/2%2),remaining=stones%2?2:1;
 const int before=stones==1 || stones%2?1:2;auto h=CellHash{}(action);
 return {child.a-mix(player*3+remaining+17)+mix(mover*3+before+17)-mix(h^mix(mover+1)),
         child.b-mix(player*3+remaining+71)+mix(mover*3+before+71)-mix(h+mix(mover+911))};
}
// The term placement i adds to a position key: stone i belongs to player ((i + 1) / 2) % 2.
Key stone_key(Cell cell,size_t i){auto h=CellHash{}(cell);int p=int((i+1)/2%2);return {mix(h^mix(p+1)),mix(h+mix(p+911))};}
// Keys of the first n placements of `history`, given the sum of their stone terms.
std::pair<Key,Key> prefix_key(const std::vector<Cell>& history,size_t n,Key stones) {
 const int player=int((n+1)/2%2),remaining=n==0 || n%2==0?1:2;
 Key position{mix(player*3+remaining+17)+stones.a,mix(player*3+remaining+71)+stones.b};
 Key context=position;const size_t start=n%2 || n==0?n:n-1;
 if(start<n){auto h=CellHash{}(history[start]);context.a^=mix(h+0x51);context.b^=mix(h+0x93);}
 for(size_t i=start>=2?start-2:0;i<start;++i){auto h=CellHash{}(history[i]);context.a+=mix(h+0x7f1);context.b+=mix(h+0x3c9);}
 return {position,context};
}
// The same keys from a placement history, without replaying it.
std::pair<Key,Key> keys(const std::vector<Cell>& history) {
 Key stones;for(size_t i=0;i<history.size();++i){auto s=stone_key(history[i],i);stones.a+=s.a;stones.b+=s.b;}
 return prefix_key(history,history.size(),stones);
}
std::pair<Key,Key> keys(const TreeBoard& board){return keys(board.cells);}
// keys() of every prefix of `history`, the empty one first, in one pass.
std::vector<std::pair<Key,Key>> prefix_keys(const std::vector<Cell>& history) {
 std::vector<std::pair<Key,Key>> out;out.reserve(history.size()+1);Key stones;
 for(size_t n=0;;++n){
  out.push_back(prefix_key(history,n,stones));if(n==history.size())return out;
  auto s=stone_key(history[n],n);stones.a+=s.a;stones.b+=s.b;
 }
}
// What is known of an action besides its prior: a proven winner (-1 for none), its distance and bound, and whether
// search may still select the action. An action without a winner may be `spare`: each turn it starts either loses within
// `distance` or is, with its stones the other way round, a turn that another action starts. Search passes it over.
struct Verdict {
 int16_t distance=-1;int8_t exact_winner=-1;bool bound=false,eligible=true,spare=false;
 constexpr Verdict()=default;
 constexpr Verdict(int winner,int plies,bool least=false,bool selectable=true,bool twin=false):
  distance(int16_t(plies)),exact_winner(int8_t(winner)),bound(least),eligible(selectable),spare(twin){}
 bool operator==(const Verdict&)const=default;
};
// libc++'s pool puts blocks aligned beyond max_align_t on the list it scans, so nodes and states go without lines of their
// own there.
#ifdef _LIBCPP_VERSION
constexpr size_t cache_line=alignof(std::max_align_t);
#else
constexpr size_t cache_line=64;
#endif
// Search state of an action, or of all `count` actions of a node that share one verdict and have no work of their own,
// so a threat that refutes six hundred moves costs one state. An action gets its own state when it receives work.
// Selection reads a node's states and none of its children: a state says whether the child awaits its evaluation
// (`waiting`), whether it has visits (`met`) and what it is then worth to the node's mover. The last two are a copy, `stale`
// once the child has changed (Tree::current).
struct alignas(cache_line) EdgeState : Verdict {
 bool waiting=false,met=false,stale=false;int16_t pending=0;int visits=0;
 double sum=0,prior=0,worth=0;int action=-1;   // `action` is -1 for a shared state
 union {int count=0;Move cell;};               // of a shared state, and where an action places its stone
 std::shared_ptr<Node> child;
 bool shared()const {return action<0;}
 int actions()const {return shared()?count:1;}
 // Neither work nor a verdict: selection knows such an action by its prior alone.
 bool cold()const {return shared() && eligible && exact_winner<0;}
};
// The way to a node: its parent, and the place of the action among the parent's states.
struct Parent {Node* node;int place;EdgeState& edge()const;};
// The nodes of a game's graph by key: each under its context, its position and, in a shared graph, the position before
// every stone that may have been its last. Open addressing, at most three quarters full. A tag is half of a key, so a
// reader checks the whole key at the node.
class Index {
 struct Slot {uint64_t tag=0;Node* node=nullptr;};
 std::vector<Slot> slots=std::vector<Slot>(256);size_t count=0;
 size_t next(size_t i)const {return (i+1)&(slots.size()-1);}
 void put(const Slot& s){size_t i=s.tag&(slots.size()-1);while(slots[i].node)i=next(i);slots[i]=s;}
public:
 enum Kind : uint64_t {Context=0,Position=0x9e3779b97f4a7c15ULL,Before=0xc2b2ae3d27d4eb4fULL};
 static uint64_t tag(Kind kind,const Key& key){return key.a^kind;}
 size_t size()const {return count;}
 void insert(uint64_t tag,Node* node){
  if(4*++count>3*slots.size()){const auto old=std::exchange(slots,std::vector<Slot>(2*slots.size()));for(const Slot& s:old)if(s.node)put(s);}
  put({tag,node});
 }
 void erase(uint64_t tag,const Node* node){
  const size_t mask=slots.size()-1;size_t hole=tag&mask;
  while(slots[hole].node!=node || slots[hole].tag!=tag)hole=next(hole);
  // What follows closes the gap, except for entries whose own place lies behind it.
  for(size_t i=next(hole);slots[i].node;i=next(i))if(((i-slots[i].tag)&mask)>=((i-hole)&mask)){slots[hole]=slots[i];hole=i;}
  slots[hole]={};--count;
 }
 // Calls f for each node with this tag until it returns true.
 template<class F> void each(uint64_t tag,F f)const {
  for(size_t i=tag&(slots.size()-1);slots[i].node;i=next(i))if(slots[i].tag==tag && f(*slots[i].node))return;
 }
};
// `bytes` of every game's memory in this process.
inline std::atomic<int64_t> edge_bytes{0};
// Memory of one game's graph, for the one thread at a time that writes it, and the index of its nodes. `bytes` counts the
// nodes and what they keep alive: their states and slots, and the moves and evaluations they share with others. A node
// retains the memory because it can outlive the GameStore.
struct EdgeMemory {
 struct Counted : std::pmr::memory_resource {
  std::atomic<int64_t> bytes=0;
  void count(int64_t n){bytes.fetch_add(n,std::memory_order_relaxed);edge_bytes.fetch_add(n,std::memory_order_relaxed);}
  void* do_allocate(size_t n,size_t alignment)override {auto p=std::pmr::new_delete_resource()->allocate(n,alignment);count(int64_t(n));return p;}
  void do_deallocate(void* p,size_t n,size_t alignment)override {std::pmr::new_delete_resource()->deallocate(p,n,alignment);count(-int64_t(n));}
  bool do_is_equal(const std::pmr::memory_resource& other)const noexcept override {return this==&other;}
 } counted;
 // libstdc++ doubles the chunk of every block size up to the first number, so a small one leaves little of a game's last
 // chunks unused. libc++ (the browser build) pools a block only up to a quarter of the second number and keeps larger ones
 // on a list it scans on every deallocation, which made freeing a browser graph quadratic in its edge states. Asking
 // for four times the largest block, that of a node, keeps every block pooled there; libstdc++ pools them either way.
 std::pmr::unsynchronized_pool_resource pool{{32,4*1024},&counted};
 Index index;
};
// The number of every action's state (Node::slots). Most actions have none of their own, number 0, so the numbers are kept by
// blocks of actions, and only for a block with another one.
class Slots {
 static constexpr size_t block=32;
 std::pmr::vector<uint16_t> blocks,numbers;   // a block's place among the numbers, counted from 1, or 0
public:
 explicit Slots(std::pmr::memory_resource* memory):blocks(memory),numbers(memory){}
 // Whether every number is 0.
 bool empty()const {return numbers.empty();}
 size_t operator[](int i)const {
  if(numbers.empty())return 0;
  const size_t at=blocks[size_t(i)/block];return at?numbers[(at-1)*block+size_t(i)%block]:0;
 }
 // Sets action i's among `count`.
 void set(int i,uint16_t number,int count){
  if(blocks.empty())blocks.assign((size_t(count)+block-1)/block,0);
  auto& at=blocks[size_t(i)/block];
  if(!at){if(!number)return;numbers.resize(numbers.size()+block);at=uint16_t(numbers.size()/block);}
  numbers[(size_t(at)-1)*block+size_t(i)%block]=number;
 }
 size_t bytes()const {return (blocks.capacity()+numbers.capacity())*sizeof(uint16_t);}
};
// Cold actions share the unknown completed Q. Each small block retains its
// logit-relative mass and best action; removing a dominant prior cannot cancel
// the remaining mass or hide logits whose original exponent underflowed.
struct ColdBlock {float mass=0;int best=-1;bool dirty=false;};
// An archived node must describe its coloured set after an ancestor disappears.
// Shared immutable history links cost one allocation per new searched position,
// only when archival is enabled; no Board or full history is copied per leaf.
struct HistoryLink {std::shared_ptr<const HistoryLink> before;Cell cell;int stones;
 HistoryLink(std::shared_ptr<const HistoryLink> p,Cell c):before(std::move(p)),cell(c),stones(before?before->stones+1:1){}
};
// An exact winner comes with a distance: the placements within which that winner completes six from this position
// (an edge counts its own placement) against any defence, combined by min at the winner's choices and max at the
// loser's. It is exact for terminal and tactical results; `bound` marks an upper bound, which certificates give.
// A node also keeps its visits `n` and its utility `q` for its mover (the MCGS value) in a graph, and its parents. An
// action that loses its child and a node that dies take themselves off that list.
// In a graph `dirty` marks a value that a descendant's statistics have changed since it was computed. In a shared one
// `used` is the last search step that touched the node, and `carried` and `carried_sum` the visits and value sum (for its
// mover) an evicted node of its context had when it left the store, less its own network value, which the node's expansion
// supplies again. A `blind` node was expanded without an evaluation of its own: its value is its moves' alone. The
// threat solver has had `studied` times the least budget for a node, or `attacked` times for its mover's own win, and has
// found neither a win nor a threat in a `calm` one.
struct alignas(cache_line) Node : std::enable_shared_from_this<Node> {
 // A descent and a backup need the first two lines of memory and `states`.
 double q=0,value=0;uint64_t used=0;int n=0,distance=-1;int16_t exact_winner=-1,player=0,remaining=1,studied=0,attacked=0;
 bool expanded=false,pending=false,bound=false,dirty=false,dormant=false,blind=false,calm=false,published=false;
 std::shared_ptr<EdgeMemory> memory;
 // An expanded node's actions are its legal moves, numbered in sorted order. The moves and the network's evaluation of
 // them are immutable and shared; without an evaluation (a proof's expansion) every action has the same prior.
 // At first all actions share the state `untouched`. Later slot i says where action i has its state: 0 for `untouched`, k
 // for place k-1 in `states`. A state never moves to another place.
 std::pmr::vector<EdgeState> states;
 static constexpr int unknown=-2;double fresh_prior=0;int fresh=unknown;   // best_cold(), and its prior
 int stones=0;std::pmr::vector<Parent> parents;Slots slots;std::shared_ptr<const Moves> moves;
 feeding::PredictionPtr prediction;uint64_t losses_seen=0;double carried_sum=0;int carried=0;
 int place=-1;enum : char {unlisted,listed,succeeding} entered=unlisted;   // in the store, and what the index has of the node
 // Selection index: `cold` summarizes the `cold_edges` actions with neither work nor a verdict.
 // `eligibility_changes` counts the actions settle has admitted or excluded.
 bool selective=false,cold_dirty=true;int cold_best=-1,cold_edges=0;double cold_mass=0;uint64_t eligibility_changes=0;
 EdgeState untouched;std::pmr::vector<ColdBlock> cold;
 Cell last,earlier;Key position,context;   // of a graph's node: the last stone, the one before it, and its keys
 std::shared_ptr<const HistoryLink> history;bool* archive_dirty=nullptr;
 // Canonical legal-action order is stable for this context. One bit per move
 // records exclusions already applied to the carried average before eviction.
 std::vector<uint64_t> carried_excluded;
 // At a turn's start: wins of the opponent's that stand after every turn which does not touch them (Tree::absorb).
 std::vector<hexo::threat::Clause> clauses;
 // A queried root's comparison distribution is not its improved playing policy.
 // Retain the last root's own credits separately from shared visits; `published`
 // says that there are any. Sparse canonical indices survive eviction without
 // pinning its expanded children.
 std::vector<std::pair<int,uint64_t>> policy_credits;
 double policy_q=0,policy_floor=0;
 static constexpr int block_size=feeding::Prediction::block;
 explicit Node(std::shared_ptr<EdgeMemory> resource=std::make_shared<EdgeMemory>()):
  memory(std::move(resource)),states(&memory->pool),parents(&memory->pool),slots(&memory->pool),cold(&memory->counted){}
 Node(const Node&)=delete;Node& operator=(const Node&)=delete;
 ~Node(){
  unlist();
  for(auto& s:states)if(s.child)std::erase_if(s.child->parents,[&](const Parent& p){return p.node==this;});
  memory->counted.count(-int64_t(payload()));
 }
 double evaluation()const{return exact_winner>=0?(exact_winner==player?1.:-1.):published?policy_q:q;}
 // Calls f(position, stone) for each stone that may have been the node's last, with the key of the position without it.
 template<class F> void before(F f)const {
  const size_t count=size_t(stones);if(!count)return;
  f(predecessor(position,count,last),last);
  if(count>=3 && count%2)f(predecessor(position,count,earlier),earlier);
 }
 // Enters the node into its graph's index, also as a successor if it belongs to a shared graph, and takes it out.
 void enlist(bool shared){entered=shared?succeeding:listed;each_tag([&](uint64_t tag){memory->index.insert(tag,this);});}
 void unlist(){if(entered)each_tag([&](uint64_t tag){memory->index.erase(tag,this);});entered=unlisted;}
 bool carried_excludes(int i)const{return size_t(i/64)<carried_excluded.size() && (carried_excluded[size_t(i/64)]&(uint64_t(1)<<(i%64)));}
 void archive_changed(){if(archive_dirty)*archive_dirty=true;}

 void expand(std::shared_ptr<const Moves> legal,feeding::PredictionPtr evaluation={}){
  moves=std::move(legal);prediction=std::move(evaluation);untouched.count=size();expanded=true;memory->counted.count(int64_t(payload()));
  blind=!prediction;value=blind?0:prediction->mean;
 }
 // Gives a blind node its evaluation.
 void evaluate(feeding::PredictionPtr evaluation){
  memory->counted.count(-int64_t(payload()));prediction=std::move(evaluation);memory->counted.count(int64_t(payload()));
  blind=selective=false;fresh=unknown;value=prediction->mean;for(auto& s:states)if(!s.shared())s.prior=prior(s.action);archive_changed();
 }
 int size()const {return moves?moves->size():0;}
 // Bytes of the shared moves and logits.
 size_t payload()const {return (moves?moves->bytes():0)+(prediction?prediction->bytes():0);}
 Cell action(int i)const {return cell((*moves)[i]);}
 // The action that places a stone at `c`, -1 when that is not legal.
 int find(Cell c)const {return moves?moves->find(c.q,c.r):-1;}
 // The largest logit is 0.
 double logit(int i)const {return prediction?double(prediction->logit(i))-double(prediction->top):0;}
 double prior(int i)const {return prediction?fastmath::exp(logit(i))/prediction->mass:1./size();}

 const EdgeState& state(int i)const {const size_t slot=slots[i];return slot?states[slot-1]:untouched;}
 // Every state that some action has.
 template<class F> void each_state(F f){if(untouched.count)f(untouched);for(auto& s:states)if(s.actions())f(s);}
 // The actions selection scores one by one: those with work, and eligible ones with a verdict.
 template<class F> void each_listed(F f)const {
  auto proven=[](const EdgeState& s){return s.shared() && s.count && s.eligible && s.exact_winner>=0;};
  // While the node is open its proven actions are not eligible.
  if(exact_winner<0 || !(proven(untouched) || std::any_of(states.begin(),states.end(),proven))){for(const auto& s:states)if(!s.shared())f(s.action,s);}
  else for(int i=0;i<size();++i)if(const auto& s=state(i);!s.shared() || proven(s))f(i,s);
 }
 // The place of the action's own state, -1 when it has none.
 int own(int i)const {return state(i).shared()?-1:int(slots[i])-1;}
 // The same, made from the shared state when the action receives work for the first time.
 int work_place(int i){
  if(state(i).shared()){const uint16_t slot=add(state(i));auto& s=states.back();s.action=i;s.cell=(*moves)[i];s.prior=prior(i);assign(i,slot);}
  return int(slots[i])-1;
 }
 EdgeState& work(int i){return states[size_t(work_place(i))];}
 void verdict(int i,const Verdict& v){
  const EdgeState& known=state(i);const auto same=[&](const Verdict& other){return other==v;};
  if(same(known))return;
  if(!known.shared()){static_cast<Verdict&>(work(i))=v;archive_changed();return;}
  size_t slot=0;if(!same(untouched))do ++slot;while(slot<=states.size() && !(states[slot-1].shared() && same(states[slot-1])));
  assign(i,slot<=states.size()?uint16_t(slot):add(v));
 }
 // tighten() on an action's verdict; true when it changed.
 bool prove(int i,int winner,int distance,bool bound){
  Verdict v=state(i);if(!tighten(winner,distance,bound,v.exact_winner,v.distance,v.bound))return false;
  v.spare=false;verdict(i,v);return true;
 }
 // Gives all actions without a state of their own or a verdict the same verdict.
 void presume(const Verdict& v){static_cast<Verdict&>(untouched)=v;selective=false;fresh=unknown;archive_changed();}
 void admit(EdgeState& s,bool eligible){
  if(s.eligible==eligible)return;
  const bool cold=s.cold();s.eligible=eligible;eligibility_changes+=uint64_t(s.actions());archive_changed();
  if(cold!=s.cold()){selective=false;fresh=unknown;}
 }
 void selection_index(){
  if(selective)return;
  cold.assign(size_t((size()+block_size-1)/block_size),{});cold_dirty=selective=true;cold_edges=0;
  each_state([&](const EdgeState& s){if(s.cold())cold_edges+=s.count;});
  for(int b=0;b<int(cold.size());++b){
   if(prediction)cold[size_t(b)]={prediction->blocks[size_t(b)].mass,prediction->blocks[size_t(b)].best};
   else cold[size_t(b)]={float(std::min(block_size,size()-b*block_size)),b*block_size};
  }
  if(cold_edges<size())for(int i=0;i<size();++i)if(!state(i).cold())cold[size_t(i/block_size)].dirty=true;
 }
 // The action with the largest prior among those with neither work nor a verdict, -1 for none. Its prior is `fresh_prior`.
 int best_cold(){
  if(fresh==unknown){fresh=find_cold();if(fresh>=0)fresh_prior=prior(fresh);}
  return fresh;
 }
 void cold_summary(){
  selection_index();if(!cold_dirty)return;
  cold_best=-1;cold_mass=0;float top=0;
  for(int b=0;b<int(cold.size());++b){auto& block=cold[size_t(b)];
   if(block.dirty){
    const int begin=b*block_size,end=std::min(begin+block_size,size());float logits[block_size];int count=0;block={};
    for(int i=begin;i<end;++i)if(state(i).cold()){
     const float logit=prediction?prediction->logit(i):0;logits[count++]=logit;
     if(block.best<0 || logit>top){block.best=i;top=logit;}
    }
    if(count)block.mass=float(fastmath::exp_sum(logits,count,top));
   }
   if(block.best>=0 && (cold_best<0 || logit(block.best)>logit(cold_best)))cold_best=block.best;
  }
  if(cold_best>=0)for(auto& block:cold)if(block.best>=0)cold_mass+=block.mass*fastmath::exp(logit(block.best)-logit(cold_best));
  cold_dirty=false;
 }
private:
 int find_cold(){
  if(slots.empty())return untouched.cold()?prediction?int(prediction->leading[0]):0:-1;
  if(prediction)for(int k=0;k<prediction->leaders;++k)if(const int i=prediction->leading[size_t(k)];state(i).cold())return i;
  cold_summary();return cold_best;
 }
 template<class F> void each_tag(F f)const {
  f(Index::tag(Index::Context,context));f(Index::tag(Index::Position,position));
  if(entered==succeeding)before([&](const Key& key,Cell){f(Index::tag(Index::Before,key));});
 }
 // The slot of a new shared state. The verdict comes by value, since it may be another state's.
 uint16_t add(Verdict verdict){
  if(states.size()>=std::numeric_limits<uint16_t>::max())throw std::runtime_error("Too many action states");
  static_cast<Verdict&>(states.emplace_back())=verdict;return uint16_t(states.size());
 }
 // Moves an action from its shared state to another.
 void assign(int i,uint16_t slot){
  auto at=[&](uint16_t slot)->EdgeState&{return slot?states[size_t(slot-1)]:untouched;};
  auto& from=at(uint16_t(slots[i]));auto& to=at(slot);--from.count;if(to.shared())++to.count;slots.set(i,slot,size());archive_changed();
  if(from.cold()==to.cold())return;
  if(i==fresh || to.cold())fresh=unknown;
  if(selective){cold_edges+=to.cold()?1:-1;cold[size_t(i/block_size)].dirty=true;cold_dirty=true;}
 }
};
inline EdgeState& Parent::edge()const {return node->states[size_t(place)];}
// A pending leaf: its history, its legal moves in sorted order and, with tactics, the side to move's completions
// (own) and the opponent's (threats), both restricted to fully legal ones, and what the threat solver says (study), or the
// question that another thread may be answering (scout).
struct Path { Node* leaf=nullptr;uint64_t proofs=0;hexo::threat::Report report;std::shared_ptr<Study> study;std::vector<Parent> edges;std::vector<Cell> history;std::shared_ptr<const Moves> legal;int player=0,remaining=1,round_slot=-1,round_id=-1;std::vector<std::vector<Cell>> own,threats; };
std::optional<packing::Crop> crop(const Path& path);
struct Summary { int n=0,count=1;bool blind=false;double q=0,value=0;Key position;std::vector<uint64_t> excluded;std::vector<std::pair<int,uint64_t>> policy_credits;double policy_floor=0,policy_q=0; };
struct ColouredCell {Cell cell;int player;bool operator==(const ColouredCell&)const=default;};
struct ColouredHash {size_t operator()(const ColouredCell& c)const{return CellHash{}(c.cell)^mix(c.player+1);}};
// Dormant nodes hold evidence, not scheduling rights. Each entry owns itself,
// independently of its ancestors. The bounded membership index ranks future
// reconvergence; only the exact neural context key authorizes reactivation.
struct Archive {
 static constexpr size_t slots=256;
 struct Entry {std::shared_ptr<Node> node;size_t bytes=0;};
 std::array<Entry,slots> entries;
 std::unordered_map<Key,size_t,KeyHash> contexts;
 std::unordered_map<ColouredCell,std::bitset<slots>,ColouredHash> membership;
 std::bitset<slots> occupied,compatible,conflicting;
 std::shared_ptr<const HistoryLink> focus;
 size_t limit,bytes=0;bool dirty=false,forward=false;uint64_t retained=0,reused=0,discarded=0;
 explicit Archive(size_t budget):limit(budget){}
 ~Archive(){for(auto& e:entries)if(e.node)e.node->archive_dirty=nullptr;}
 static size_t payload(const Node& n){
  // Charge every history link conservatively even when prefixes are shared.
  return sizeof(Node)+2*sizeof(void*)+n.payload()+n.states.capacity()*sizeof(EdgeState)
   +n.slots.bytes()+n.cold.capacity()*sizeof(ColdBlock)
   +n.carried_excluded.capacity()*sizeof(uint64_t)
   +std::accumulate(n.clauses.begin(),n.clauses.end(),n.clauses.capacity()*sizeof(hexo::threat::Clause),[](size_t sum,const auto& c){return sum+c.bytes();})
   +n.policy_credits.capacity()*sizeof(decltype(n.policy_credits)::value_type)
   +n.parents.capacity()*sizeof(Parent)+size_t(n.stones)*(sizeof(HistoryLink)+2*sizeof(void*));
 }
 size_t index_bytes()const{
  return sizeof(Archive)
   +(contexts.bucket_count()+membership.bucket_count())*sizeof(void*)
   +contexts.size()*(sizeof(decltype(contexts)::value_type)+2*sizeof(void*))
   +membership.size()*(sizeof(decltype(membership)::value_type)+2*sizeof(void*));
 }
 size_t total_bytes()const{return bytes+index_bytes();}
 int focus_stones()const{return focus?focus->stones:0;}
 void set_focus(std::shared_ptr<const HistoryLink> h){
  focus=std::move(h);
  compatible=occupied;conflicting.reset();
  for(auto p=focus;p;p=p->before){int player=(p->stones/2)%2;
   auto same=membership.find({p->cell,player});if(same==membership.end())compatible.reset();else compatible&=same->second;
   if(forward){auto opposite=membership.find({p->cell,1-player});if(opposite!=membership.end())conflicting|=opposite->second;}
   else if(compatible.none())break;
  }
 }
 void refresh(){bytes=0;for(auto& e:entries)if(e.node){e.bytes=payload(*e.node);bytes+=e.bytes;}dirty=false;}
 void insert(const std::shared_ptr<Node>& node){
  size_t slot=0;while(slot<slots && occupied[slot])++slot;
  if(slot==slots)throw std::runtime_error("Dormant archive has no free slot");
  auto& entry=entries[slot];entry={node,payload(*node)};bytes+=entry.bytes;contexts.emplace(node->context,slot);occupied.set(slot);compatible.set(slot);
  for(auto p=node->history;p;p=p->before)membership[{p->cell,(p->stones/2)%2}].set(slot);
  for(auto p=focus;p;p=p->before){int player=(p->stones/2)%2;
   auto same=membership.find({p->cell,player});if(same==membership.end() || !same->second[slot])compatible.reset(slot);
   if(forward){auto opposite=membership.find({p->cell,1-player});if(opposite!=membership.end() && opposite->second[slot])conflicting.set(slot);}
   else if(!compatible[slot])break;
  }
  node->dormant=true;node->archive_dirty=&dirty;++retained;
 }
 std::shared_ptr<Node> remove(size_t slot){
  auto node=std::move(entries[slot].node);node->archive_dirty=nullptr;bytes-=entries[slot].bytes;entries[slot].bytes=0;contexts.erase(node->context);occupied.reset(slot);compatible.reset(slot);conflicting.reset(slot);
  for(auto p=node->history;p;p=p->before){auto found=membership.find({p->cell,(p->stones/2)%2});found->second.reset(slot);if(found->second.none())membership.erase(found);}
  if(occupied.none()){contexts.rehash(0);membership.rehash(0);}
  return node;
 }
 template<class Allowed> size_t victim(Allowed allowed)const{
  size_t chosen=slots;double best=std::numeric_limits<double>::infinity();
  for(size_t i=0;i<slots;++i)if(occupied[i] && allowed(entries[i].node.get())){auto& e=entries[i];
   // Colour containment is necessary for forward reuse, not a reachability
   // proof. Keep incompatible entries less eagerly so undo remains useful.
   double benefit=(compatible[i]?4.:1.)*std::log1p(e.node->n)/(1+std::abs(e.node->stones-focus_stones()));
   double score=benefit/std::max(size_t(1),e.bytes);
   if(chosen==slots || score<best || (score==best && e.node->used<entries[chosen].node->used)){chosen=i;best=score;}
  }
  return chosen;
 }
};
struct GameStore {
 std::shared_ptr<EdgeMemory> memory=std::make_shared<EdgeMemory>();
 std::unordered_map<Key,Outcome,KeyHash> outcomes;uint64_t proofs=0;  // how often an outcome was new or better (Tree::record)
 std::vector<std::shared_ptr<Node>> store;  // each node at its `place`
 std::unordered_map<Key,Summary,KeyHash> evicted_stats;
 std::unique_ptr<Archive> archive;Tree* primary=nullptr;
 std::unique_ptr<hexo::threat::Solver> solver;  // for all views of the game (Tree::study)
 Scouts* scouts=nullptr;  // study new positions while the network evaluates them (Tree::scout)
 size_t limit=0;uint64_t clock=0;int64_t evicted=0;void* scheduler_owner=nullptr;
 size_t expanded=0;  // no less than the expanded nodes in the store; evict counts them when it passes the limit
 // Lost positions of a mover with one stone left: how often one was learnt, the latest of them, number n at n modulo
 // their size, and a bit by key for each (Tree::inherit_half_losses).
 uint64_t half_losses=0;std::array<Key,512> latest_halves{};std::bitset<1<<16> half_lost;
 std::unordered_map<const void*,std::vector<Node*>> pins;
 Tree* debtor=nullptr;  // the one view whose playouts its root's history has yet to count (Tree::credit)
 // A native owner may observe installed evidence, `evidence_game` being its number for this game. Workers never call this.
 void* evidence_owner=nullptr;void (*evidence)(void*,Tree&,const Path&)=nullptr;size_t evidence_game=0;
#ifdef HEXO_RECLAIM_PROFILE
 ~GameStore(){
  using Clock=std::chrono::steady_clock;
  auto ns=[](auto start){return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count());};
  auto start=Clock::now();uint64_t edges=0,children=0,parents=0,bytes=uint64_t(memory->counted.bytes),count=store.size();
  for(auto& node:store){edges+=uint64_t(node->size());parents+=node->parents.size();for(const auto& state:node->states)children+=bool(state.child);}
  auto inventory=ns(start);std::array<uint64_t,4> times;
  start=Clock::now();pins.clear();times[0]=ns(start);
  start=Clock::now();evicted_stats.clear();times[1]=ns(start);
  start=Clock::now();store.clear();times[2]=ns(start);
  start=Clock::now();outcomes.clear();times[3]=ns(start);
  std::fprintf(stderr,"HEXO_RECLAIM {\"component\":\"game_store\",\"nodes\":%llu,\"legal_edges\":%llu,\"child_refs\":%llu,\"parent_refs\":%llu,\"edge_bytes\":%llu,\"inventory_ns\":%llu,\"pins_ns\":%llu,\"summaries_ns\":%llu,\"store_ns\":%llu,\"outcomes_ns\":%llu}\n",
   (unsigned long long)count,(unsigned long long)edges,(unsigned long long)children,(unsigned long long)parents,(unsigned long long)bytes,(unsigned long long)inventory,
   (unsigned long long)times[0],(unsigned long long)times[1],(unsigned long long)times[2],(unsigned long long)times[3]);
 }
#endif
 // The graph's node of a context, null for none.
 Node* find(const Key& context)const {
  Node* found=nullptr;memory->index.each(Index::tag(Index::Context,context),[&](Node& n){if(n.context==context)found=&n;return found!=nullptr;});return found;
 }
 // Calls f for every node of a position.
 template<class F> void each_peer(const Key& position,F f)const {
  memory->index.each(Index::tag(Index::Position,position),[&](Node& n){if(n.position==position)f(n);return false;});
 }
 bool holds(const Key& position)const {bool any=false;each_peer(position,[&](Node&){any=true;});return any;}
 // Puts a node into the store, and gives one back that leaves it.
 void keep(std::shared_ptr<Node> node){node->place=int(store.size());store.push_back(std::move(node));}
 std::shared_ptr<Node> release(Node& n){
  auto node=std::exchange(store[size_t(n.place)],nullptr);
  if(store.back()){store.back()->place=n.place;std::swap(store[size_t(n.place)],store.back());}
  store.pop_back();n.place=-1;return node;
 }
 bool pinned(const Node* node)const {
  for(auto& [view,list]:pins)if(std::find(list.begin(),list.end(),node)!=list.end())return true;
  return false;
 }
};
struct RootEdge { double gumbel=0,noise=0;int epoch=0;uint64_t credits=0; };
struct RootRound {
 std::vector<int> widths,ends,members,counts,limits;std::vector<double> opening;int active=-1;
};
// What a search leaves at its root when the tree moves on, for its return: the seed of its Gumbel draws and what it did to the
// actions it tried. Only a search that is not over needs its noise, its schedule and the whole of its round again.
struct RootSession {
 struct Tried {int action,epoch;uint64_t credits;};
 std::vector<Tried> tried;uint64_t draws=0;bool hold=false;
 int budget=0,started=0,completed=0,samples=0,last=0;uint64_t issued=0,cancelled=0;
 std::vector<Cell> priority;std::map<Cell,double> defence;RootRound round;std::vector<int> sequence;std::vector<double> noise;
};
// How a tree searches. Every view of a game takes its game's settings (Tree::configure).
struct Settings {
 bool tactics=false;
 double range_floor=0;         // least Q range of the completed-Q rescale (transformed)
 double gumbel_scale=1;        // of the root's Gumbel draws; at 0 the best candidates are taken instead of sampled
 double puct=0,urgency=0;      // above 0: PUCT with these constants selects below the root, not the improved policy (select_puct)
 double root_noise=0;          // noise share of the root's candidate sampling distribution (sampling)
 double root_concentration=0;  // 0: uniform noise; > 0: shaped Dirichlet noise of this total concentration (draw_noise)
 double root_temperature=1;    // divides the logits the root's candidate sampling draws on (sampling, draw_noise)
 bool round_barrier=false;     // halving rounds with fixed members that may have several simulations in flight (select_round)
 int round_overlap=0;          // a new halving round may start while at most this many root requests are pending (0: none)
 int in_flight=0;              // a search asks for no further evaluation while this many are pending (0: no limit)
 int threat_nodes=0;           // above 0, with tactics: the threat solver's budget for a position the search comes back to (study)
 bool solves()const {return tactics && threat_nodes;}
};
struct Tree : Settings {
 // Graph search (opt-in): nodes shared by turn-context key, proven outcomes shared by
 // position key. Tree search gives every edge its own child and keeps both tables empty.
 std::shared_ptr<GameStore> state;
 TreeBoard board;std::shared_ptr<Node> root;std::map<int,Path> requests;
 bool graph=false,scheduler_owned=false;
 void owner_access()const {if(state->scheduler_owner && !scheduler_owned)throw std::runtime_error("Search belongs to its native scheduler");}
 decltype(GameStore::outcomes)& outcomes;
 // Shared game graph (opt-in, implies graph): `store` owns every node, one for a turn context, so roots can move to any
 // position (root_at) and back; an edge reads its child's visits and value (current); `limit` bounds the expanded
 // nodes kept (evict); `lineage` holds the stored positions the root's history passes through, each with the edge of
 // that history out of it (-1 when unexpanded), credited with each playout; `version` counts root changes.
 bool shared=false;size_t& limit;uint64_t& clock;int64_t& evicted;
 decltype(GameStore::store)& store;std::vector<std::pair<Node*,int>> lineage;int64_t version=0;
 std::vector<RootEdge> root_edges;bool root_prepared=false;uint64_t draws=0;  // the seed of the root's Gumbel draws
 std::unordered_map<Key,RootSession,KeyHash> root_sessions;
 uint64_t issued=0,cancelled=0,proof_retired=0;int uncounted=0;  // `uncounted` playouts await credit()
 // Shared graph: the visits and value (for its mover) of evicted nodes, by context, for a node created again there;
 // evict keeps at most four times `limit` of them, those with the most visits.
 decltype(GameStore::evicted_stats)& evicted_stats;
 std::mt19937_64 rng;int budget=0,started=0,completed=0,next_id=1,samples=0,last=0;bool hold=false;std::vector<int> sequence;
 // Root actions sampled first in the opening phase of the current search; ordering only (set_priority).
 std::vector<Cell> priority;
 std::map<Cell,double> defence;
 RootRound round;
 void configure(const Settings& settings){static_cast<Settings&>(*this)=settings;}
 double bonus(Cell action)const {if(defence.empty())return 0;auto i=defence.find(action);return i==defence.end()?0:i->second;}
 std::vector<double> work;std::vector<Node*> marking;std::vector<Parent> cleaning;   // scratch
 std::vector<double> opening;uint64_t opening_changes=0;  // opening_logits, and the root's eligibility_changes they hold for
 explicit Tree(uint64_t seed,std::shared_ptr<GameStore> game=std::make_shared<GameStore>()):
  state(std::move(game)),root(make_node()),outcomes(state->outcomes),
  limit(state->limit),clock(state->clock),evicted(state->evicted),store(state->store),evicted_stats(state->evicted_stats),rng(seed){pin();}
 ~Tree(){cancel();if(state->debtor==this)credit();state->pins.erase(this);if(state->primary==this)state->primary=nullptr;}
 Tree(const Tree&)=delete;
 Tree& operator=(const Tree&)=delete;
 void pin(){if(!shared)return;reactivate(root);auto& list=state->pins[this];list.clear();list.push_back(root.get());
  for(auto [node,index]:lineage){reactivate(node->shared_from_this());list.push_back(node);}
 }
 void save_root(){
  if(!shared || !root_prepared)return;
  auto& s=root_sessions[keys(board).second];s={{},draws,hold,budget,started,completed,samples,last,issued,cancelled,priority,defence,{},{},{}};
  for(size_t i=0;i<root_edges.size();++i)if(const auto& e=root_edges[i];e.epoch || e.credits)s.tried.push_back({int(i),e.epoch,e.credits});
  if(done())s.round.members=round.members;
  else{s.round=round;s.sequence=sequence;s.noise.reserve(root_edges.size());for(const auto& e:root_edges)s.noise.push_back(e.noise);}
 }
 void restore_root(){
  root_edges.clear();opening.clear();root_prepared=false;hold=false;budget=started=completed=samples=last=0;issued=cancelled=0;
  sequence.clear();priority.clear();defence.clear();round={};
  if(auto old=root_sessions.find(keys(board).second);old!=root_sessions.end() && root->expanded){
   const auto& s=old->second;root_edges.assign(size_t(root->size()),{});root_prepared=true;draws=s.draws;spread_draws();
   for(size_t i=0;i<s.noise.size();++i)root_edges[i].noise=s.noise[i];
   for(const auto& t:s.tried){auto& e=root_edges[size_t(t.action)];e.epoch=t.epoch;e.credits=t.credits;}
   hold=s.hold;budget=s.budget;started=s.started;completed=s.completed;samples=s.samples;last=s.last;issued=s.issued;cancelled=s.cancelled;
   sequence=s.sequence;priority=s.priority;defence=s.defence;round=s.round;
  }
  if(shared && completed<budget)lineage=prefixes(board.cells);
 }
 void prepare_root(){
  if(!root->expanded || root_prepared)return;
  root_edges.assign(size_t(root->size()),{});opening.clear();
  // Reading a cold view's metrics must not consume its future sampling randomness, and noise follows the network's policy.
  if(!budget || (root->blind && root->exact_winner<0))return;
  draw_gumbels();
  if(root_noise>0 && root_concentration>0)draw_noise();
  root_prepared=true;
  schedule(selectable());
  refresh_root();
 }
 void draw_gumbels(){if(gumbel_scale>0)draws=rng();spread_draws();}
 // Gives every action the draw that `draws` has for it.
 void spread_draws(){
  if(!(gumbel_scale>0))return;
  for(size_t i=0;i<root_edges.size();i+=4){
   const uint64_t a=mix(draws+i),b=mix(draws+i+1);constexpr uint64_t low=(1<<23)-1;
   const fastmath::Ints bits{int32_t(a&low),int32_t(a>>32&low),int32_t(b&low),int32_t(b>>32&low)};
   const auto draws=-fastmath::log(-fastmath::log((__builtin_convertvector(bits,fastmath::Floats)+.5f)*0x1p-23f));
   for(size_t j=0;j<4 && i+j<root_edges.size();++j)root_edges[i+j].gumbel=gumbel_scale*double(draws[j]);
  }
 }
 // The root's actions that search may select, or its legal moves before it is expanded.
 int selectable()const {
  if(!root->expanded)return int(board.legal_moves().size());
  int count=0;root->each_state([&](const EdgeState& e){if(e.eligible)count+=e.actions();});return count;
 }
 // KataGo's shaped Dirichlet noise over the eligible root edges, one draw per search, kept in root_edges[i].noise:
 // half of the concentration is spread evenly, half in proportion to how far each edge's log min(p, 0.01) lies above
 // the eligible edges' mean, p the softmax of the eligible logits divided by root_temperature.
 void draw_noise(){
  const auto& node=*root;const int size=node.size();double maximum=-1e300,total=0,mean=0,excess=0,sum=0;int n=0;
  for(int i=0;i<size;++i)if(node.state(i).eligible){maximum=std::max(maximum,node.logit(i)/root_temperature);++n;}
  if(!n)return;
  for(int i=0;i<size;++i)if(node.state(i).eligible)total+=fastmath::exp(node.logit(i)/root_temperature-maximum);
  std::vector<double> shape(size);
  for(int i=0;i<size;++i)if(node.state(i).eligible){shape[i]=std::log(std::min(.01,fastmath::exp(node.logit(i)/root_temperature-maximum)/total)+1e-20);mean+=shape[i];}
  mean/=n;
  for(int i=0;i<size;++i)if(node.state(i).eligible){shape[i]=std::max(0.,shape[i]-mean);excess+=shape[i];}
  // Gamma(a) draws as log Gamma(a + 1) + log(U) / a, normalized in log space: tiny shapes underflow as plain draws.
  double top=-std::numeric_limits<double>::infinity();
  for(int i=0;i<size;++i)if(node.state(i).eligible){
   double alpha=root_concentration*(excess>0?.5*(shape[i]/excess+1./n):1./n);
   double u=std::max(std::generate_canonical<double,53>(rng),1e-300);
   shape[i]=std::log(std::gamma_distribution<double>(alpha+1,1.)(rng))+std::log(u)/alpha;top=std::max(top,shape[i]);
  }
  for(int i=0;i<size;++i)if(node.state(i).eligible)sum+=root_edges[i].noise=fastmath::exp(shape[i]-top);
  for(int i=0;i<size;++i)if(node.state(i).eligible)root_edges[i].noise/=sum;
 }
 // Keep shared evidence available for halving and reporting without feeding it into nomination.
 void refresh_root(){if(graph)current(*root);}
 bool done()const {return requests.empty() && (board.winner>=0 || (root->expanded && root->exact_winner>=0) || completed>=budget);}
 // Edge value for the node's mover: exact, else in a graph the child's MCGS value (which may come from other
 // parents), else the tree's running mean, else the node's own network value.
 static double value(const Node& node,const EdgeState& e) {
  if(e.exact_winner>=0)return e.exact_winner==node.player?1:-1;
  return e.met?e.worth:e.visits?e.sum/e.visits:node.value;
 }
 static bool known(const EdgeState& e){return e.exact_winner>=0 || e.visits || e.met;}
 // An expanded node's value for its mover after its visits so far. Only a graph keeps it with the node.
 double mean(Node& node) {
  if(graph){if(node.dirty)renew(node);return node.evaluation();}
  double total=node.value;int count=1;
  for(const auto& e:node.states)if(e.eligible && e.visits){total+=e.visits*value(node,e);count+=e.visits;}
  return total/count;
 }
 // A new node in the game's memory.
 std::shared_ptr<Node> make_node()const {
  const auto& memory=state->memory;
  return {std::construct_at(static_cast<Node*>(memory->pool.allocate(sizeof(Node),alignof(Node))),memory),
   [](Node* n){const auto kept=n->memory;std::destroy_at(n);kept->pool.deallocate(n,sizeof(Node),alignof(Node));}};
 }
 void reactivate(const std::shared_ptr<Node>& node){
  if(!node->dormant)return;
  auto& archive=*state->archive;auto found=archive.contexts.find(node->context);
  if(found==archive.contexts.end())throw std::runtime_error("Unowned dormant node");
  archive.remove(found->second);node->dormant=false;state->keep(node);state->expanded+=node->expanded;++archive.reused;node->used=clock;
 }
 // Describes a new node of a graph: the position on `at`, whose keys are `named`.
 static void place(Node& n,const std::pair<Key,Key>& named,const TreeBoard& at){
  n.position=named.first;n.context=named.second;n.player=int16_t(at.player);n.remaining=int16_t(at.remaining);n.stones=int(at.history.size());
  const auto& placed=at.history;if(!placed.empty())n.last=placed.back().c;if(placed.size()>1)n.earlier=placed[placed.size()-2].c;
 }
 // Enters a new node into the graph.
 void enlist(const std::shared_ptr<Node>& n){n->enlist(shared);if(shared)state->keep(n);}
 void archive_focus(){if(state->archive)state->archive->set_focus(root->history);}
 void expand(Node& node,std::shared_ptr<const Moves> legal,feeding::PredictionPtr evaluation={}){node.expand(std::move(legal),std::move(evaluation));++state->expanded;}
 // The node for the tree's board, whose keys are `named`, as a new child: a fresh node, or with graph search the shared
 // node of this turn context, created with any outcome already proven for the position.
 std::shared_ptr<Node> child_here(const std::pair<Key,Key>& named,std::shared_ptr<const HistoryLink> before={},bool descended=false) {
  if(!graph){auto n=make_node();n->player=int16_t(board.player);return n;}
  const auto [position,context]=named;
  if(Node* known=state->find(context)){auto n=known->shared_from_this();reactivate(n);return n;}
  auto n=make_node();place(*n,named,board);
  if(state->archive){
   if(descended)n->history=std::make_shared<HistoryLink>(std::move(before),board.history.back().c);
   else for(Cell c:board.cells)n->history=std::make_shared<HistoryLink>(n->history,c);
  }
  enlist(n);
  if(shared){
   n->used=clock;
   if(auto old=evicted_stats.find(context);old!=evicted_stats.end()){
    auto& o=old->second;n->n=o.n;n->q=o.q;n->value=o.value;n->blind=o.blind;n->carried=o.count-!o.blind;n->carried_sum=o.q*o.count-o.value;n->carried_excluded=std::move(o.excluded);n->policy_credits=std::move(o.policy_credits);n->published=!n->policy_credits.empty();n->policy_floor=o.policy_floor;n->policy_q=o.policy_q;evicted_stats.erase(old);
   }
  }
  if(auto o=outcomes.find(position);o!=outcomes.end())apply(o->second,*n);
  return n;
 }
 // Graph: marks `node`, every ancestor and the edges between them stale. What lies above a stale node is always stale, so
 // the walk stops at a node already marked.
 void stale(Node& node) {
  if(node.dirty)return;
  auto& open=marking;open.clear();
  for(Node* x=&node;;){
   if(!x->dirty){x->dirty=true;for(const Parent& p:x->parents){p.edge().stale=true;if(!p.node->dirty)open.push_back(p.node);}}
   if(open.empty())return;
   x=open.back();open.pop_back();
  }
 }
 // Copies to an edge what its child has become.
 static void read(const Node& node,EdgeState& e){
  const Node& child=*e.child;e.stale=false;e.met=child.n>0;
  if(e.met)e.worth=child.player==node.player?child.evaluation():-child.evaluation();
 }
 // Graph: recomputes every stale node below and including `top`, children first.
 void clean(Node& top) {
  if(!top.dirty)return;
  auto& open=cleaning;open.assign(1,{&top,0});
  while(!open.empty()){
   auto& [x,k]=open.back();
   if(k==int(x->states.size())){refresh(*x);x->dirty=false;open.pop_back();continue;}
   EdgeState& e=x->states[size_t(k)];
   if(e.stale && e.child->dirty){open.push_back({e.child.get(),0});continue;}
   if(e.stale)read(*x,e);
   ++k;
  }
 }
 // Shared graph: the stored positions that the root's history passes through count its playouts too, each on its edge along
 // that history. A view puts this off until another one searches or its own root moves, since nobody looks at those positions
 // before.
 void credit(){
  const int playouts=std::exchange(uncounted,0);state->debtor=nullptr;clean(*root);
  for(auto [x,index]:lineage){
   // Only an edge whose value is known takes the credit, and only its node counts the visits, so no visit enters an
   // edge or a node without a value.
   if(index<0)continue;
   const auto& known=x->state(index);const bool exact=known.exact_winner>=0;
   if(!exact && !(known.child && known.child->n))continue;
   auto& e=x->work(index);e.visits+=playouts;
   if(exact)e.sum=(e.exact_winner==x->player?1:-1)*e.visits;
   else e.sum+=playouts*(e.child->player==x->player?e.child->evaluation():-e.child->evaluation());
   x->archive_changed();x->n+=playouts;stale(*x);
  }
 }
 void settle_debts(){if(state->debtor)state->debtor->credit();}
 // Graph: brings the node's children and what its edges know of them up to date before the edges' values are read. An edge
 // keeps its own visits (the playouts that went through it, and the credits of roots below it on their history) and
 // takes its child's value, so a child reached by both orders of a turn is not weighted twice.
 void current(Node& node) {
  if(state->debtor!=this)settle_debts();
  inherit_half_losses(node);
  if(node.dirty)for(auto& e:node.states)if(e.stale){clean(*e.child);read(node,e);}
 }
 // Losing after A with one stone left proves every A,B continuation lost.
 // At the sibling half-turn after B, mark A without materializing all pairs.
 // A node looks at the losses learnt since it last did. The key of a loss gives the stone that would lead to it from the
 // turn's start, if there is one. When too many were learnt, the node looks up its actions instead.
 void inherit_half_losses(Node& node) {
  if(state->scheduler_owner && !scheduler_owned)return;
  if(!graph || !node.expanded || node.remaining!=1 || !node.stones || node.losses_seen==state->half_losses)return;
  const uint64_t seen=std::exchange(node.losses_seen,state->half_losses);bool changed=false;
  const auto old=CellHash{}(node.last);const int p=node.player;const uint64_t a=mix(p+1),b=mix(p+911);
  const Key before{node.position.a-mix(old^a),node.position.b-mix(old+b)};
  auto inherit=[&](int i,const Key& half){
   auto found=outcomes.find(half);
   if(found==outcomes.end() || found->second.winner==p || found->second.distance<2)return;
   const auto& loss=found->second;
   // The alternate half-turn includes one remaining defender placement, just
   // as this edge does. A different response can only use a shorter distance.
   changed|=node.prove(i,loss.winner,loss.distance,true);
  };
  const auto& latest=state->latest_halves;
  if(node.losses_seen-seen<=latest.size())for(uint64_t n=seen;n<node.losses_seen;++n){
   const Key& half=latest[n%latest.size()];const uint64_t h=unmix(half.a-before.a)^a;
   if(mix(h+b)==half.b-before.b)for(int i=0;i<node.size();++i)if(CellHash{}(node.action(i))==h)inherit(i,half);
  }else for(int i=0;i<node.size();++i){
   const auto h=CellHash{}(node.action(i));const uint64_t other=before.a+mix(h^a);
   if(state->half_lost[other%state->half_lost.size()])inherit(i,{other,before.b+mix(h+b)});
  }
  if(changed){settle(node);learn(node);revise(node);}
 }
 void renew(Node& node) {current(node);refresh(node);node.dirty=false;}
 // Shared graph: the stored positions `history`'s strict prefixes reach, the longest first, each with the index of
 // its edge along `history` (-1 when the node is unexpanded).
 std::vector<std::pair<Node*,int>> prefixes(const std::vector<Cell>& history) {
  std::vector<std::pair<Node*,int>> out;const auto all=prefix_keys(history);
  for(size_t k=history.size();k-->0;){
   const Cell action=history[k];
   if(Node* n=state->find(all[k].second))out.emplace_back(n,n->find(action));
  }
  return out;
 }
 // Makes `child` the child of `parent`'s action `i`, which keeps its visits, and returns the place of its state. An action
 // whose evicted child left no summary (dropped by evict) and whose new child has no visits restarts at zero, so one new
 // sample never stands for the action's history. An exact child settles the action and the parent's verdict reaches its
 // own stored parents (revise); one with visits, or the loss of the action's own, makes the parent's value stale.
 int attach(Node& parent,int i,const std::shared_ptr<Node>& child) {
  const int place=parent.work_place(i);auto& e=parent.states[size_t(place)];bool changed=child->n;
  if(e.visits && !child->n && e.exact_winner<0){e.visits=0;e.sum=0;changed=true;}
  e.child=child;e.waiting=child->pending;parent.archive_changed();child->archive_changed();child->parents.push_back({&parent,place});
  if(!graph)return place;
  if(child->dirty || changed){e.stale=true;stale(parent);}
  if(child->exact_winner>=0 && parent.prove(i,child->exact_winner,child->distance+1,child->bound)){settle(parent);learn(parent);revise(parent);}
  return place;
 }
 // Shared graph: find stored continuations by predecessor position, then check
 // the exact neural context before attaching. Untouched legal actions need no lookup.
 void link(const Path& path,Node& node) {
  state->memory->index.each(Index::tag(Index::Before,node.position),[&](Node& child){
   child.before([&](const Key& position,Cell stone){
    if(position!=node.position || Continuations(node.position,path.history)(stone).second!=child.context)return;
    if(const int i=node.find(stone);i>=0 && !node.state(i).child)attach(node,i,child.shared_from_this());
   });
   return false;
  });
 }
 // Shared graph: attaches `node`, the position after `history`, under the expanded nodes that reach it by its last
 // stone: the position before it and, when the last two stones are one turn, the other order of that turn.
 void adopt(const std::shared_ptr<Node>& node,const std::vector<Cell>& history) {
  const size_t n=history.size();
  auto join=[&](const std::vector<Cell>& before,Cell action){
   Node* parent=state->find(keys(before).second);if(!parent || !parent->expanded)return;
   if(const int i=parent->find(action);i>=0 && !parent->state(i).child)attach(*parent,i,node);
  };
  auto mover=[](size_t i){return (i+1)/2%2;};
  if(!n)return;
  join({history.begin(),history.end()-1},history.back());
  if(n>=2 && mover(n-1)==mover(n-2)){std::vector<Cell> other(history.begin(),history.end()-2);other.push_back(history.back());join(other,history[n-2]);}
 }
 // Drop an archive entry or an ordinary evicted node. Its descendants remain
 // independently owned. Incoming edges freeze the last numerical evidence;
 // exact facts still belong to the rule-position table.
 void discard(const std::shared_ptr<Node>& node){
  clean(*node);
  for(const Parent& p:node->parents){auto& e=p.edge();
   e.sum=(e.exact_winner>=0?(e.exact_winner==p.node->player?1:-1):node->player==p.node->player?node->evaluation():-node->evaluation())*e.visits;
   e.child.reset();e.waiting=e.met=e.stale=false;p.node->archive_changed();
  }
  node->parents.clear();
  // A single visit was the node's own evaluation, and its next one starts with that.
  if(node->n>1 || (node->n && node->exact_winner>=0)){
   // Visit accounting also includes refuted moves. Preserve the denominator
   // of the filtered mean rather than reconstructing it from those credits.
   int count=!node->blind+node->carried;
   auto excluded=node->carried_excluded;
   for(const auto& e:node->states)if(e.eligible && e.visits){
    count+=e.visits;
    // A forgotten proof may have allowed fresh visits on an old exclusion.
    // Those samples enter this mean, so it no longer excludes that action.
    if(const int i=e.action;size_t(i/64)<excluded.size())excluded[size_t(i/64)]&=~(uint64_t(1)<<(i%64));
   }
   bool refuted=false;node->each_state([&](const EdgeState& e){refuted|=!e.eligible;});
   if(refuted)for(int i=0;i<node->size();++i)if(!node->state(i).eligible){
    if(excluded.empty())excluded.resize(size_t((node->size()+63)/64));
    excluded[size_t(i/64)]|=uint64_t(1)<<(i%64);
   }
   evicted_stats[node->context]={node->n,count,node->blind,node->q,node->value,node->position,std::move(excluded),node->policy_credits,node->policy_floor,node->policy_q};
  }
  node->dormant=false;node->unlist();
 }
 void trim_archive(bool need_slot=false,bool refresh=true){
  if(!state->archive)return;
  auto& archive=*state->archive;if(refresh || archive.dirty)archive.refresh();
  auto allowed=[&](const Node* n){return !n->pending && !state->pinned(n);};
  while(archive.occupied.any()){
   size_t slot=Archive::slots;
   // Coloured stones cannot change in forward play. Missing stones can still
   // be supplied by a descendant; only opposite-colour occupation is final.
   if(archive.forward && archive.conflicting.any())for(size_t i=0;i<Archive::slots;++i)
    if(archive.conflicting[i] && allowed(archive.entries[i].node.get())){slot=i;break;}
   if(slot==Archive::slots){
    if(archive.total_bytes()<=archive.limit && !(need_slot && archive.occupied.all()))break;
    slot=archive.victim(allowed);
   }
   if(slot==Archive::slots)break;
   auto node=archive.remove(slot);discard(node);++archive.discarded;if(archive.dirty)archive.refresh();
  }
 }
 // Shared graph: once more than `limit` expanded nodes are stored, removes the least recently used leaves (nodes
 // without a child) other than the root, down to three quarters of the limit, and bounds the summaries and outcomes
 // kept for positions no longer stored. A removed child's last visits and value stay on its parents' edges.
 void evict() {
  if(!shared || !limit || !requests.empty())return;
  trim_archive();
  auto& expanded=state->expanded;
  if(expanded<=limit && evicted_stats.size()<=4*limit && outcomes.size()<=16*limit)return;
  expanded=0;for(const auto& n:store)expanded+=n->expanded;
  const size_t target=expanded>limit?limit-limit/4:expanded;
  std::unordered_set<const Node*> pinned;for(auto& [view,list]:state->pins)pinned.insert(list.begin(),list.end());
  while(expanded>target){
   // Nodes by age, so that only the oldest have to be searched for children.
   std::vector<std::pair<uint64_t,Node*>> aged;aged.reserve(store.size());for(const auto& n:store)if(!n->pending)aged.emplace_back(n->used,n.get());
   std::sort(aged.begin(),aged.end(),[](const auto& x,const auto& y){return x.first!=y.first?x.first<y.first:x.second->context.a<y.second->context.a;});
   std::vector<Node*> leaves;size_t going=0;
   for(const auto& [used,n]:aged){
    if(expanded-going<=target)break;
    if(pinned.contains(n) || std::any_of(n->states.begin(),n->states.end(),[](const auto& e){return e.child && !e.child->dormant;}))continue;
    leaves.push_back(n);going+=n->expanded;
   }
   if(leaves.empty())break;
   for(Node* x:leaves){
    // Keep the incoming links while dormant: exact and numerical improvements
    // must still reach every surviving parent. Only actual discard cuts them.
    auto node=state->release(*x);expanded-=x->expanded;++evicted;
    if(state->archive && node->expanded && Archive::payload(*node)+sizeof(Archive)<=state->archive->limit){
     trim_archive(true,false);
     if(!state->archive->occupied.all()){state->archive->insert(node);trim_archive(false,false);}
     else discard(node);
    }
    else discard(node);
   }
  }
  std::erase_if(root_sessions,[&](const auto& session){return !state->find(session.first);});
  // At most four times `limit` summaries. Beyond that a quarter of them goes, those with the fewest visits.
  if(evicted_stats.size()>4*limit){
   std::vector<std::pair<int,Key>> order;order.reserve(evicted_stats.size());for(auto& [key,stats]:evicted_stats)order.emplace_back(stats.n,key);
   const auto kept=order.begin()+ptrdiff_t(order.size()-3*limit);
   std::nth_element(order.begin(),kept,order.end(),[](const auto& x,const auto& y){return x.first<y.first;});
   for(auto i=order.begin();i!=kept;++i)evicted_stats.erase(i->second);
  }
  // Proven outcomes stay while a stored node or a kept summary holds their position; beyond sixteen times `limit` the
  // others go.
  if(outcomes.size()>16*limit){
   std::unordered_set<Key,KeyHash> summarised;for(auto& [key,stats]:evicted_stats)summarised.insert(stats.position);
   // A surviving winning first stone still needs its second-stone witness,
   // even when the child graph and its numerical summary were discarded.
   // Keep only that half-turn dependency, not an orphan proof's descendants.
   std::unordered_set<Key,KeyHash> needed;
   for(auto& [key,outcome]:outcomes)if((state->holds(key) || summarised.contains(key)) && outcome.winner==outcome.player && outcome.stones>0 && outcome.stones%2){
    const int p=outcome.player;
    for(auto& edge:outcome.edges)if(edge.winner==p && edge.distance==outcome.distance){
     const auto h=CellHash{}(cell(edge.action));
     Key half{key.a-mix(p*3+2+17)+mix(p*3+1+17)+mix(h^mix(p+1)),
              key.b-mix(p*3+2+71)+mix(p*3+1+71)+mix(h+mix(p+911))};
     if(auto child=outcomes.find(half);child!=outcomes.end() && child->second.player==p && child->second.winner==p && child->second.witnessed())needed.insert(half);
    }
   }
   std::erase_if(outcomes,[&](const auto& entry){return !state->holds(entry.first) && !summarised.contains(entry.first) && !needed.contains(entry.first);});
  }
 }
 // Shared graph: moves the root to the position after `history`, a node of the store or a new one attached under
 // its stored parents; every node keeps its statistics.
 void root_at(const std::vector<Cell>& history) {owner_access();
  if(!shared || !requests.empty())throw std::runtime_error("Root changes need a shared graph and no pending requests");
  settle_debts();save_root();if(!board.go(history))throw std::runtime_error("Illegal root history");
  priority.clear();defence.clear();hold=false;budget=started=completed=0;lineage.clear();++version;
  if(!state->primary)state->primary=this;
  root=child_here(keys(board));root->player=int16_t(board.player);root->used=++clock;
  if(state->primary==this)archive_focus();
  restore_root();pin();adopt(root,history);
  evict();
 }
 // Back up the moves the mover can still select. A refuted move keeps its
 // visit credits for accounting, but must not make ancestors expect that blunder.
 void refresh(Node& node) {
  double total=node.value+node.carried_sum;int count=!node.blind+node.carried;
  for(const auto& e:node.states)if(e.eligible && e.visits){total+=e.visits*value(node,e);count+=e.visits;}
  node.q=node.exact_winner>=0?(node.exact_winner==node.player?1:-1):count?total/count:0;
  if(node.expanded && node.exact_winner<0 && node.published){
   uint64_t maximum=0;
   for(auto [i,credits]:node.policy_credits)if(i<node.size() && node.state(i).eligible)maximum=std::max(maximum,credits);
   node.policy_q=policy_value(node,selection_q(node,double(maximum),node.policy_floor));
  }
 }
 // Hands the verdict of a node, if it has one, to its parents other than `skip` (its parent on a backup path): its winner,
 // distance and bound go to each edge to it and the parent is settled, and so on as far as that changes a verdict.
 void propagate(Node& from,const Node* skip) {
  if(from.exact_winner<0)return;
  std::vector<Parent> work;for(const Parent& p:from.parents)if(p.node!=skip)work.push_back(p);
  while(!work.empty()){
   const Parent way=work.back();work.pop_back();Node& p=*way.node;const Node& child=*way.edge().child;
   const int winner=p.exact_winner,distance=p.distance;const bool bound=p.bound;
   if(p.prove(way.edge().action,child.exact_winner,child.distance+1,child.bound)){settle(p);learn(p);}
   stale(p);
   if(p.exact_winner!=winner || p.distance!=distance || p.bound!=bound)work.insert(work.end(),p.parents.begin(),p.parents.end());
  }
 }
 // Records a proven node's outcome for its position (graph search), keeping the shortest bound.
 // A new or better outcome also reaches the live nodes of the same position in other turn contexts.
 void learn(const Node& node) {
  if(!graph || node.exact_winner<0)return;
  Outcome outcome{node.player,node.exact_winner,node.distance,node.stones,node.bound,{},{}};
  if(node.expanded){
   // The proof that most moves share, unless it names one of a win's best moves, which are listed.
   const auto proof=[](const EdgeState& e){return e.exact_winner<0?Proof{}:Proof{e.exact_winner,e.distance,e.bound};};
   int most=0;const auto common=[&](const EdgeState& e){if(e.shared() && e.count>most){most=e.count;outcome.others=proof(e);}};
   common(node.untouched);for(const auto& e:node.states)common(e);
   if(outcome.others.winner==node.player && outcome.others.distance<=node.distance)outcome.others={};
   for(int i=0;i<node.size();++i)if(const Proof p=proof(node.state(i));p!=outcome.others)outcome.edges.push_back({node.action(i),p.winner,p.distance,p.bound});
  }
  if(!record(node.position,outcome))return;
  // Peers take any improvement: a better outcome, or new edge proofs under an unchanged one.
  state->each_peer(node.position,[&](Node& n){if(&n!=&node)share(node,outcomes[node.position],n);});
 }
 // Merges `outcome` into the table entry of `position`: a tighter verdict and any new or tighter edge proof; true when
 // the entry changed.
 bool record(const Key& position,const Outcome& outcome) {
  auto [o,added]=outcomes.try_emplace(position,outcome);
  auto learnt=[&](){
   ++state->proofs;
   if(outcome.winner==outcome.player || outcome.stones<=0 || outcome.stones%2)return;
   state->latest_halves[state->half_losses++%state->latest_halves.size()]=position;
   state->half_lost.set(position.a%state->half_lost.size());
  };
  if(added){learnt();return true;}
  auto& old=o->second;bool changed=false;
  if(old.winner!=outcome.winner){old=outcome;learnt();return true;}
  changed|=tighten(outcome.winner,outcome.distance,outcome.bound,old.winner,old.distance,old.bound);
  // The better of what the two know of each move.
  const auto better=[&](Proof& known,const Proof& p){changed|=p.winner>=0 && tighten(p.winner,p.distance,p.bound,known.winner,known.distance,known.bound);};
  const Proof others=old.others;better(old.others,outcome.others);
  std::vector<EdgeProof> merged;merged.reserve(old.edges.size()+outcome.edges.size());
  auto i=old.edges.cbegin();auto j=outcome.edges.cbegin();
  while(i!=old.edges.cend() || j!=outcome.edges.cend()){
   const bool first=j==outcome.edges.cend() || (i!=old.edges.cend() && cell(i->action)<cell(j->action)),second=i==old.edges.cend() || (j!=outcome.edges.cend() && cell(j->action)<cell(i->action));
   EdgeProof e=second?*j:*i;if(second)static_cast<Proof&>(e)=others;
   better(e,first?outcome.others:*j);if(!first)++j;if(!second)++i;
   if(e!=old.others)merged.push_back(e);
  }
  old.edges.assign(merged.begin(),merged.end());
  if(changed)learnt();
  return changed;
 }
 // Installs a proven outcome on a node of its position: an unexpanded node takes the verdict; an expanded node takes
 // its edge proofs and, for a loss, every still unproven edge as a bounded loss, and is settled. True when anything
 // improved.
 bool apply(const Outcome& o,Node& into) {
  if(!into.expanded)return tighten(o.winner,o.distance,o.bound,into.exact_winner,into.distance,into.bound);
  bool changed=false;auto j=o.edges.begin();
  into.moves->each([&](Move m,int first,int size){
   for(int k=0;k<size;++k){
    const int i=first+k;const Cell action{m.q,m.r+k};const auto& e=into.state(i);
    while(j!=o.edges.end() && cell(j->action)<action)++j;
    if(const Proof& p=j!=o.edges.end() && cell(j->action)==action?*j:o.others;p.winner>=0)changed|=into.prove(i,p.winner,p.distance,p.bound);
    else if(o.winner!=into.player && e.exact_winner<0){into.verdict(i,{o.winner,o.distance,true,e.eligible});changed=true;}
   }
  });
  if(changed)settle(into);
  return changed;
 }
 // Records an outcome and gives it to the live nodes of its position.
 void announce(const Key& position,const Outcome& outcome){
  if(!record(position,outcome))return;
  state->each_peer(position,[&](Node& n){if(apply(outcome,n)){learn(n);revise(n);}});
 }
 // Copies to `into` every edge proof of `from`, another expanded node of the same position (the legal moves and their
 // order are the same), that is new or tighter; true when anything changed. The caller settles `into`.
 bool copy(const Node& from,Node& into) {
  bool changed=false;
  if(from.size()!=into.size())return false;
  for(int i=0;i<from.size();++i)
   if(const auto& f=from.state(i);f.exact_winner>=0 && from.action(i)==into.action(i))changed|=into.prove(i,f.exact_winner,f.distance,f.bound);
  return changed;
 }
 // Gives `into`, a node of the same position in another turn context, the verdicts `from` holds: all its proven edges
 // when both are expanded (the legal moves are the same), else its outcome; then updates its parents.
 void share(const Node& from,const Outcome& outcome,Node& into) {
  bool changed=false;
  if(from.expanded && into.expanded){if((changed=copy(from,into)))settle(into);}
  else changed=apply(outcome,into);
  if(changed)revise(into);
 }
 // After a change of a node's verdict outside a backup, in a graph.
 void revise(Node& node) {stale(node);propagate(node,nullptr);}
 // The value for the node's mover of an action nothing is known of: the network's, blended with the prior-weighted
 // values of the visited eligible actions by their visits. `maximum` receives the largest visit count among them.
 double mixed_value(const Node& node,int& maximum)const {
  double weighted=0,mass=0;int total=0;maximum=0;
  for(const auto& e:node.states)if(e.eligible && e.visits){total+=e.visits;maximum=std::max(maximum,e.visits);weighted+=e.prior*value(node,e);mass+=e.prior;}
  const int own=!node.blind;return own+total?(own*node.value+total*(mass?weighted/mass:node.value))/(own+total):0;
 }
 // Completed Q in value units for the node's mover: each known action's value, the mixed value for the rest.
 // `maximum` receives the largest visit count among eligible actions.
 std::vector<double>& completed_q(const Node& node,int& maximum) {
  const double mixed=mixed_value(node,maximum);auto& q=work;q.assign(size_t(node.size()),mixed);
  if(!node.slots.empty() || known(node.untouched))for(int i=0;i<node.size();++i)if(const auto& e=node.state(i);known(e))q[i]=value(node,e);
  return q;
 }
 // Completed Q (mctx mixed value, min-max rescale, (50 + max visits) * 0.1) over the eligible edges only: proven
 // losses and the non-winning edges of a won node set neither the mixed value, the visit scale nor the range.
 // The rescale divides by max(1e-8, range_floor, hi - lo), so a spread below range_floor is not stretched to the full scale.
 // Entries of ineligible edges are returned on the same scale but every caller discards them.
 std::vector<double>& transformed(Node& node,double comparison_max=-1) {
  int maximum=0;auto& q=completed_q(node,maximum);double lo=1e300,hi=-1e300;
  for(int i=0;i<node.size();++i)if(node.state(i).eligible){lo=std::min(lo,q[i]);hi=std::max(hi,q[i]);}
  if(lo>hi)lo=hi=0;
  double range=std::max(std::max(1e-8,range_floor),hi-lo);
  double maximum_count=comparison_max<0?maximum:comparison_max;
  for(auto& x:q)x=(x-lo)/range*(50+maximum_count)*0.1;
  return q;
 }
 std::vector<double> policy(Node& node,double comparison_max=-1){
  if(graph)current(node);
  auto weights=transformed(node,comparison_max);double maximum=-1e300,total=0;
  for(int i=0;i<node.size();++i){weights[i]=node.state(i).eligible?weights[i]+node.logit(i)+bonus(node.action(i)):-std::numeric_limits<double>::infinity();maximum=std::max(maximum,weights[i]);}
  for(auto& w:weights){w=fastmath::exp(w-maximum);total+=w;}
  for(auto& w:weights)w/=total;return weights;
 }
 // Native owners export an improved policy distinct from the root comparison's
 // visit distribution. Keep the latter's mean/counts and publish the policy value
 // separately so ancestors do not punish a root for exploring poor options.
 void publish_policy(const std::vector<uint64_t>& credits){
  auto& n=*root;if(credits.empty() || !n.expanded || n.exact_winner>=0)return;
  if(int(credits.size())!=n.size())throw std::runtime_error("Policy credits do not match root legal actions");
  n.policy_credits.clear();for(size_t i=0;i<credits.size();++i)if(credits[i])n.policy_credits.emplace_back(int(i),credits[i]);
  n.published=!n.policy_credits.empty();if(!n.published)return;
  n.policy_floor=range_floor;n.archive_changed();stale(n);clean(n);
 }
 // Selection needs individual Qs only for materialized edges. Every cold edge
 // has the same mixed Q; root exports still construct the full legal vector.
 struct SelectionQ {
  const Node* node;double mixed,lo,range,scale;
  double scaled(double q)const {return (q-lo)/range*scale;}
  double operator()(const EdgeState& e)const {return scaled(known(e)?value(*node,e):mixed);}
  double operator[](int i)const {return (*this)(node->state(i));}
  double unknown()const {return scaled(mixed);}
 };
 // The scale of transformed(), for `policy_floor` in place of range_floor unless negative.
 SelectionQ selection_q(Node& node,double comparison_max=-1,double policy_floor=-1){
  node.selection_index();int maximum=0;const double mixed=mixed_value(node,maximum);double lo=1e300,hi=-1e300;
  if(node.cold_edges)lo=hi=mixed;
  node.each_listed([&](int,const EdgeState& e){if(e.eligible){double q=known(e)?value(node,e):mixed;lo=std::min(lo,q);hi=std::max(hi,q);}});
  if(lo>hi)lo=hi=0;
  return {&node,mixed,lo,std::max(std::max(1e-8,policy_floor<0?range_floor:policy_floor),hi-lo),(50+(comparison_max<0?maximum:comparison_max))*.1};
 }
 // The improved policy without the root's bonuses: an action's probability is e^(scaled Q + logit - top) / total.
 struct Improved {double top,total,cold;};   // `cold` is the cold actions' part of the total
 Improved improved(Node& node,const SelectionQ& q){
  node.cold_summary();const double cold=node.cold_best>=0?q.unknown()+node.logit(node.cold_best):-std::numeric_limits<double>::infinity();
  Improved p{cold,0,0};node.each_listed([&](int i,const EdgeState& e){if(e.eligible)p.top=std::max(p.top,q(e)+node.logit(i));});
  if(node.cold_best>=0)p.total=p.cold=node.cold_mass*fastmath::exp(cold-p.top);
  node.each_listed([&](int i,const EdgeState& e){if(e.eligible)p.total+=fastmath::exp(q(e)+node.logit(i)-p.top);});
  return p;
 }
 // The mean completed Q of the improved policy.
 double policy_value(Node& node,const SelectionQ& q){
  const auto p=improved(node,q);double sum=p.cold*q.mixed;
  node.each_listed([&](int i,const EdgeState& e){if(e.eligible)sum+=fastmath::exp(q(e)+node.logit(i)-p.top)*(known(e)?value(node,e):q.mixed);});
  return sum/p.total;
 }
 // The action a visit takes, -1 for none, and the place of its state, -1 while it has none of its own.
 struct Pick {int action=-1,place=-1;};
 // The choice below the root, at a node that is not proven: the action of the improved policy whose share of the visits lags
 // most behind its probability, or PUCT's. An action whose child awaits its evaluation is passed over.
 Pick select_interior(Node& node){return puct>0?select_puct(node):select_improved(node,selection_q(node));}
 // The action with work whose score(state) is the largest, if that beats `best`, the score of the cold action `chosen`; of
 // equals the first.
 template<class F> static Pick select(const Node& node,int cold,double best,F score){
  Pick chosen{cold};
  for(int k=0;k<int(node.states.size());++k){const auto& e=node.states[size_t(k)];if(!e.eligible || e.waiting || e.shared())continue;
   const double x=score(e);if(x>best || (x==best && (chosen.action<0 || e.action<chosen.action))){best=x;chosen={e.action,k};}
  }
  return chosen;
 }
 // PUCT: the largest value + puct * prior * sqrt(1 + visits of the node) / (1 + visits of the action). An action without
 // a value counts as the node's less urgency * sqrt(prior mass of the visited actions), so a visit goes to a new action
 // only when the visited ones disappoint or its prior is large.
 Pick select_puct(Node& node){
  int visits=1;double seen=0;
  for(const auto& e:node.states)if(const int n=e.visits+e.pending){visits+=n;if(e.eligible)seen+=e.prior;}
  const double weight=puct*std::sqrt(double(visits)),fresh=mean(node)-urgency*std::sqrt(seen);
  const int cold=node.best_cold();
  return select(node,cold,cold>=0?fresh+weight*node.fresh_prior:-std::numeric_limits<double>::infinity(),
   [&](const EdgeState& e){return (known(e)?value(node,e):fresh)+weight*e.prior/(1+e.visits+e.pending);});
 }
 Pick select_improved(Node& node,const SelectionQ& q){
  const auto p=improved(node,q);if(!std::isfinite(p.top))return {};
  int visits=0;for(const auto& e:node.states)visits+=e.visits+e.pending;
  const int cold=node.cold_best;
  return select(node,cold,cold>=0?fastmath::exp(q.unknown()+node.logit(cold)-p.top)/p.total:-std::numeric_limits<double>::infinity(),
   [&](const EdgeState& e){return fastmath::exp(q(e)+node.logit(e.action)-p.top)/p.total-double(e.visits+e.pending)/(1+visits);});
 }
 // Root candidate sampling logits: each edge's logit divided by root_temperature, or with root_noise e > 0
 // log((1 - e) p + e d) for the N eligible edges, p the softmax of those tempered logits over the eligible edges and d
 // the noise: 1 / N, or with root_concentration > 0
 // the search's Dirichlet draw (draw_noise) renormalized over the edges still eligible, so proofs that remove edges
 // after the draw leave the noise weight at e. Only the opening phase's Gumbel-top-k draws on these; halving, the final
 // choice, the improved policy and every non-root node use the edge logits.
 std::vector<double> sampling(const Node& node)const {
  std::vector<double> out(size_t(node.size()));double maximum=-1e300,total=0;int n=0;
  for(int i=0;i<node.size();++i){out[i]=node.logit(i)/root_temperature;if(node.state(i).eligible){maximum=std::max(maximum,out[i]);++n;}}
  if(root_noise<=0 || !n)return out;
  double mass=0;
  for(int i=0;i<node.size();++i)if(node.state(i).eligible){total+=fastmath::exp(out[i]-maximum);if(root_concentration>0)mass+=root_edges[i].noise;}
  for(int i=0;i<node.size();++i)if(node.state(i).eligible)
   out[i]=std::log((1-root_noise)*fastmath::exp(out[i]-maximum)/total+root_noise*(mass>0?root_edges[i].noise/mass:1./n));
  return out;
 }
 // sampling() of the root, kept for the current search until a verdict changes which edges are eligible.
 const std::vector<double>& opening_logits(){
  if(opening.empty() || opening_changes!=root->eligibility_changes){opening=sampling(*root);opening_changes=root->eligibility_changes;}
  return opening;
 }
 // `last` is the simulation index where the final candidate count begins (the last halving boundary), or the
 // budget when the schedule never halves.
 void schedule(int count) {
   sequence.clear();round={};last=budget;int m=std::min({std::max(samples,int(defence.size())),budget,count});if(!m)return;
  std::vector<int> v(m);int considered=m,previous=-1,halving=0,rounds=std::max(1,int(std::ceil(std::log2(m))));
   while(int(sequence.size())<budget){
    if(considered!=previous){halving=int(sequence.size());previous=considered;if(round_barrier){round.widths.push_back(considered);round.ends.push_back(halving);}}
    int extra=std::max(1,budget/(rounds*considered));
    for(int k=0;k<extra && int(sequence.size())<budget;++k)for(int i=0;i<considered;++i){
     sequence.push_back(v[i]++);if(int(sequence.size())==budget)break;}
    if(round_barrier)round.ends.back()=int(sequence.size());considered=m==1?1:std::max(2,considered/2);
   }
  if(halving)last=halving;
  }
  // A round owns a fixed sampled set. Its reservations can advance while earlier
  // leaves are in flight; the halving decision waits for completed evidence.
  int select_round(Node& node,const SelectionQ& q,const std::vector<int>& blocked){
   const int phase=int(std::upper_bound(round.ends.begin(),round.ends.end(),started)-round.ends.begin()),width=round.widths[phase];
   if(phase==0 && round.opening.empty())round.opening=sampling(node);
   // Nominate from the sampling prior; inherited Q ranks admitted candidates during halving.
   auto score=[&](int i){const Cell action=node.action(i);bool first=phase==0 && std::find(priority.begin(),priority.end(),action)!=priority.end();
    return root_edges[i].gumbel+(phase?node.logit(i):round.opening[i])+(phase?q[i]:0)+(first?1e6:0)+bonus(action);};
   auto better=[&](int a,int b){bool da=phase==0 && defence.contains(node.action(a)),db=phase==0 && defence.contains(node.action(b));
    if(da!=db)return da;double x=score(a),y=score(b);return x!=y?x>y:a<b;};
   if(round.active!=phase){
    // Pipelined halving: rank on the completed evidence while a few stragglers are still in flight.
    if(int(requests.size())>round_overlap)return -1;
    std::vector<int> rank;
    if(round.active<0){for(int i=0;i<node.size();++i)if(node.state(i).eligible)rank.push_back(i);}
    else for(int i:round.members)if(i>=0 && node.state(i).eligible)rank.push_back(i);
    std::stable_sort(rank.begin(),rank.end(),better);if(rank.size()>size_t(width))rank.resize(width);
    round.members=std::move(rank);round.active=phase;round.counts.assign(width,0);round.limits.assign(width,0);
    const int work=round.ends[phase]-started;
    for(int i=0;i<width;++i)round.limits[i]=work/width+(i<work%width);
   }
   // A refutation replaces a slot's remaining allowance. Completed credits stay
   // on the old action, and cancellation uses the original reservation's slot.
   for(int& i:round.members)if(i>=0 && !node.state(i).eligible)i=-1;
   while(round.members.size()<size_t(width))round.members.push_back(-1);
   for(int& slot:round.members)if(slot<0){
    int best=-1;
    for(int i=0;i<node.size();++i)if(node.state(i).eligible && std::find(round.members.begin(),round.members.end(),i)==round.members.end())
     if(best<0 || root_edges[i].epoch>root_edges[best].epoch || (root_edges[i].epoch==root_edges[best].epoch && better(i,best)))best=i;
    slot=best;
   }
   for(size_t i=0;i<round.members.size();++i)if(round.members[i]<0 && round.counts[i]<round.limits[i]){
    int recipient=-1;for(size_t j=0;j<round.members.size();++j)if(round.members[j]>=0 && (recipient<0 || round.limits[j]<round.limits[recipient]))recipient=int(j);
    if(recipient>=0){round.limits[recipient]+=round.limits[i]-round.counts[i];round.limits[i]=round.counts[i];}
   }
   int chosen=-1,least=std::numeric_limits<int>::max();
   for(size_t slot=0;slot<round.members.size();++slot){int i=round.members[slot];if(i<0 || round.counts[slot]>=round.limits[slot] || std::find(blocked.begin(),blocked.end(),i)!=blocked.end())continue;
    const auto& e=node.state(i);if(!e.eligible || e.waiting)continue;
    if(round.counts[slot]<least || (round.counts[slot]==least && (chosen<0 || better(i,chosen)))){least=round.counts[slot];chosen=i;}
   }return chosen;
  }
  int reserved_round=-1;  // the round of the latest reserve_root, recorded on its path
  int reserve_root(int edge){
   ++root_edges[edge].epoch;++started;++issued;
   if(!round_barrier)return -1;
   reserved_round=round.active;
   auto i=std::find(round.members.begin(),round.members.end(),edge);if(i==round.members.end())throw std::runtime_error("Root work outside its round");
   int slot=int(i-round.members.begin());++round.counts[slot];return slot;
  }
  // Leaf data classify needs, taken while the tree's board stands at the leaf.
 void capture(Path& path) {
  path.legal=shared_moves(board);path.player=board.player;path.remaining=board.remaining;
  if(!tactics)return;
  path.own=board.completions(board.player,board.remaining);path.threats=board.completions(1-board.player);
  auto illegal=[&](const auto& c){return !std::all_of(c.begin(),c.end(),[&](Cell p){return board.legal(p);});};
  std::erase_if(path.own,illegal);std::erase_if(path.threats,illegal);
 }
 // How many replies of a leaf's mover survive the opponent's next turn: 0, 1 for a single move or a single pair in either
 // order, and 2 for more or when nothing threatens.
 int replies(const Path& path)const {
  if(!path.own.empty() || path.threats.empty())return 2;
  std::vector<Cell> cells;for(auto& t:path.threats)for(auto c:t)if(std::find(cells.begin(),cells.end(),c)==cells.end())cells.push_back(c);
  auto survive=[&](Cell a,Cell b){return std::all_of(path.threats.begin(),path.threats.end(),[&](const auto& t){return std::any_of(t.begin(),t.end(),[&](Cell c){return c==a || c==b;});});};
  int count=0;
  for(auto a:cells)if(survive(a,a)){if(path.remaining==2 || ++count==2)return 2;}   // one stone is enough, so the other is free
  if(path.remaining==2)for(size_t i=0;i<cells.size();++i)for(size_t j=i+1;j<cells.size();++j)if(survive(cells[i],cells[j]) && ++count==2)return 2;
  return count;
 }
 void classify(const Path& path,Node& node) {
  const auto& own=path.own;const auto& threats=path.threats;
  if(own.empty() && threats.empty()){if(node.exact_winner>=0)settle(node);return;}
  auto contains=[](const std::vector<Cell>& completion,Cell c){return std::find(completion.begin(),completion.end(),c)!=completion.end();};
  constexpr int none=std::numeric_limits<int>::max();
  // The opponent's fastest completion left open by `a` (and `b`), none when every threat is hit.
  auto open=[&](Cell a,const Cell* b){int k=none;for(auto& t:threats)if(!contains(t,a) && !(b && contains(t,*b)))k=std::min(k,int(t.size()));return k;};
  auto judge=[&](Cell action)->Verdict {
   // Every completion cell is within five of an existing stone, hence legal.
   int win=none;
   for(auto& completion:own){int n=int(completion.size());if(contains(completion,action))win=std::min(win,n);else if(n<path.remaining)win=std::min(win,n+1);}
   if(win!=none)return {path.player,win};
   // A lost edge resists longest with the second stone that leaves the slowest completion open.
   int lost=open(action,nullptr);
   if(lost!=none && path.remaining==2)for(auto& t:threats){for(auto second:t){int k=open(action,&second);lost=std::max(lost,k);if(k==none)break;}if(lost==none)break;}
   return lost==none?Verdict{}:Verdict{1-path.player,path.remaining+lost};
  };
  // An action matters to a completion only as one of its cells, so all actions outside every completion fare alike.
  std::vector<int> inside;
  for(auto* list:{&own,&threats})for(auto& completion:*list)for(auto c:completion)if(const int i=node.find(c);i>=0)inside.push_back(i);
  std::sort(inside.begin(),inside.end());inside.erase(std::unique(inside.begin(),inside.end()),inside.end());
  const Verdict before=node.untouched;
  int outside=0;while(size_t(outside)<inside.size() && inside[outside]==outside)++outside;
  if(outside<node.size())if(const Verdict v=judge(node.action(outside));v.exact_winner>=0)node.presume(v);
  for(int i:inside){const Verdict v=judge(node.action(i));node.verdict(i,v.exact_winner>=0?v:before);}
  settle(node);
 }
 // Node verdict, distance and eligibility from its edges' exact winners. A won node offers its shortest guaranteed
 // wins (least upper bound); its distance is exact when an exact edge attains it and no bounded win could be faster.
 // A lost node offers every loss that may resist longest: those whose distance reaches the largest lower bound among
 // its losses. An exact distance is its own lower bound. When tactics classified the node, a bounded result is not a
 // one-turn result: a bounded win needs the mover's remaining stones, the opponent's turn and one more stone
 // (remaining + 3); a bounded loss also lets the mover play its next turn first (remaining + 5). Without tactics a
 // bound's lower bound is 1. Otherwise only the unproven edges stay eligible.
 void settle(Node& node) {
  // Only expansion installs the complete legal action list. A pending/unexpanded leaf is never a universal proof.
  if(!node.expanded || !node.size())return;
  const int none=std::numeric_limits<int>::max();
  bool winning=false,safe=false,losing=false,attained=false;int fastest=none,slowest=0,longest=0,quickest=none;
  auto lower=[&](const Verdict& e,int turn){return e.bound?std::min<int>(e.distance,tactics?node.remaining+turn:1):int(e.distance);};
  node.each_state([&](const EdgeState& e){
   if(e.exact_winner==node.player){winning=true;fastest=std::min<int>(fastest,e.distance);quickest=std::min(quickest,lower(e,3));}
   else if(e.exact_winner<0)safe|=!e.spare;
   else {losing=true;slowest=std::max<int>(slowest,e.distance);longest=std::max(longest,lower(e,5));}
  });
  node.each_state([&](const EdgeState& e){attained|=e.exact_winner==node.player && !e.bound && e.distance==fastest;});
  // Once the turns that others start are lost, so are those of a spare action.
  if(!winning && !safe)node.each_state([&](EdgeState& e){if(e.exact_winner<0){
   static_cast<Verdict&>(e)={1-node.player,std::max<int>(e.distance,slowest),true,e.eligible};slowest=e.distance;longest=std::max(longest,lower(e,5));node.archive_changed();}});
  node.each_state([&](EdgeState& e){node.admit(e,winning?e.exact_winner==node.player && e.distance==fastest:!safe?e.distance>=longest:e.exact_winner<0 && !e.spare);});
  // Rediscovering an old exclusion leaves the filtered summary valid. A newly
  // refuted move cannot be separated from its unattributed carried average.
  if(!winning && safe && losing && (node.carried || node.carried_sum || !node.carried_excluded.empty())){
   int i=0;while(i<node.size() && (node.state(i).exact_winner<0 || node.carried_excludes(i)))++i;
   if(i<node.size()){node.carried=0;node.carried_sum=0;node.carried_excluded.clear();}
  }
  if(winning){node.exact_winner=node.player;node.distance=fastest;node.bound=!attained || quickest<fastest;}
  else if(!safe){node.exact_winner=int16_t(1-node.player);node.distance=slowest;node.bound=slowest>longest;}
 }
 // Records an externally proven winner of the root edge `action` within `distance` placements (the edge's own
 // included): its value becomes exact (Q = +-1 for the root's mover) and the root is settled, so a lost edge leaves
 // the remaining halving rounds and the final selection. Later proofs may tighten an already settled root.
 // In a shared graph the root's stored parents take the new verdict and value.
 void mark(Cell action,int winner,int distance) {
  if(!root->expanded || (winner!=0 && winner!=1) || distance<1)throw std::runtime_error("Mark needs an expanded root, a winner and a distance");
  const int edge=root->find(action);
  if(edge<0)throw std::runtime_error("Mark action is not a root edge");
  if(root->exact_winner>=0 && root->exact_winner!=winner)return;
  if(!root->prove(edge,winner,distance,true))return;
  if(root->state(edge).visits){auto& e=root->work(edge);e.sum=winner==root->player?e.visits:-e.visits;}
  settle(*root);
  if(graph && root->remaining==2 && winner!=root->player && distance>1){
   const int p=root->player;const auto h=CellHash{}(action);
   const Key half{root->position.a-mix(p*3+2+17)+mix(p*3+1+17)+mix(h^mix(p+1)),
                  root->position.b-mix(p*3+2+71)+mix(p*3+1+71)+mix(h+mix(p+911))};
   announce(half,{p,winner,distance-1,root->stones+1,true,{},{}});
  }
  // A shared graph hands the verdict and the changed value on to the root's stored parents.
  if(shared){learn(*root);revise(*root);trim_archive();}
 }
 void begin(int simulations,int sample) {owner_access();
  if(!requests.empty()||simulations<1||sample<1)throw std::runtime_error("Invalid search budget or pending requests");
  budget=simulations;samples=sample;started=completed=0;issued=cancelled=0;root_edges.clear();opening.clear();root_prepared=false;hold=false;priority.clear();defence.clear();
  if(shared){
   settle_debts();evict();current(*root);
   lineage=prefixes(board.cells);pin();
  }
  if(solves())study_root();
  schedule(selectable());
  prepare_root();
 }
 using Found=hexo::threat::Verdict;using Clause=hexo::threat::Clause;
 // The position before the last stone of `path`, if the graph has it.
 const Node* previous(const Path& path)const {
  if(!path.edges.empty())return path.edges.back().node;
  return !lineage.empty() && lineage.front().first->stones+1==int(path.history.size())?lineage.front().first:nullptr;
 }
 // What the threat solver may spend on the position `path` leads to: `times` threat_nodes for the opponent's win, as many for
 // trying defences, and twice as many for the mover's own win, or four times at a root, whose win decides the move, unless
 // that has had as much before. A stone never helps the other side, so after a position that was calm for as much only the
 // side that just placed one can have a new win, unless one of the opponent's is known (`threatened`).
 hexo::threat::Budget allowance(const Path& path,int times,bool threatened=false)const {
  const uint32_t nodes=uint32_t(threat_nodes)*uint32_t(times),own=(times>1?4:2)*nodes;const Node* before=previous(path);
  const bool calm=before && before->calm && before->studied>=times,same=calm && before->player==path.player;
  return {(calm && !same) || path.leaf->attacked>=2*times?0:own,same && !threatened?0:nodes,nodes};
 }
 // The solver that a game keeps has a small table, which stays in the processor's cache while many games take turns.
 hexo::threat::Solver& solver(){
  auto& kept=state->solver;if(!kept)kept=std::make_unique<hexo::threat::Solver>(Study::bits);return *kept;
 }
 // Asks the threat solver about the position `path` leads to, which nobody can win within this turn: who wins by fours, and
 // which actions stop the opponent from it.
 void study(Path& path,int times){
  const Node* start=path.remaining==2?path.leaf:previous(path);
  std::span<const Clause> known;if(start && start->player==path.player)known=start->clauses;
  const auto ask=[&](hexo::threat::Solver& asked){
   asked.sync(path.history);path.report=asked.analyse(path.player,path.remaining,allowance(path,times,!known.empty()),known);
  };
  if(times==1)ask(solver());else{const Loan large;ask(*large);}
  note(path,times);
 }
 // Has a pending leaf below the root studied by another thread, if there are any. Its evaluation brings the answer (materialize).
 void scout(int request){
  if(!state->scouts || !solves())return;
  auto& path=requests.at(request);if(path.edges.empty())return;
  path.study=std::make_shared<Study>();auto& study=*path.study;
  study.history=path.history;study.player=path.player;study.remaining=path.remaining;study.budget=allowance(path,1);state->scouts->ask(path.study);
 }
 // Takes the solver's report on the position `path` leads to.
 void note(Path& path,int times){
  auto& report=path.report;path.leaf->studied=int16_t(times);path.leaf->calm=report.verdict==Found::unknown && !report.threatened;
  // The solver does not know that a stone needs another within eight cells. A cell out of reach is no action yet, and the
  // turn's first stone may bring it within reach of the second.
  const auto& legal=*path.legal;
  if(std::erase_if(report.keep,[&](auto c){return legal.find(c.q,c.r)<0;})){
   if(path.remaining==2){report.threatened=false;report.keep.clear();}
   else if(report.keep.empty()){report.verdict=Found::loss;report.plies=report.refuted;}
  }
  if(report.verdict==Found::win)remember(path);
 }
 // Tells the graph of the winning turn just found: after either of its stones the other wins.
 void remember(const Path& path){
  if(!graph)return;
  const auto& report=path.report;const Node& node=*path.leaf;const int p=path.player;
  const Cell a{report.move[0].q,report.move[0].r},b{report.move[1].q,report.move[1].r};
  Outcome turn{p,p,report.plies,node.stones,true,{{a,p,report.plies,true}},{}};
  if(report.stones==2){
   turn.edges.push_back({b,p,report.plies,true});if(b<a)std::swap(turn.edges[0],turn.edges[1]);
   const Continuations next(node.position,path.history);
   for(auto [first,second]:{std::pair{a,b},std::pair{b,a}})announce(next(first).first,{p,p,report.plies-1,node.stones+1,true,{{second,p,report.plies-1,true}},{}});
  }
  announce(node.position,turn);
 }
 static hexo::threat::Cell outside(Cell c){return {c.q,c.r};}
 // Gives the actions without a proof that are not among `kept`, which is sorted, this verdict. True if that changed any.
 static bool confine(Node& node,const std::vector<int>& kept,const Verdict& other){
  if(node.states.empty() && node.untouched==Verdict{}){node.presume(other);for(int i:kept)node.verdict(i,{});return int(kept.size())<node.size();}
  bool changed=false;
  for(int i=0;i<node.size();++i)if(const auto& e=node.state(i);e.exact_winner<0 && !std::binary_search(kept.begin(),kept.end(),i)){Verdict v=other;v.eligible=e.eligible;node.verdict(i,v);changed=true;}
  return changed;
 }
 // The actions that place a stone on one of the cells which `each` calls a function with, sorted.
 template<class Each> static std::vector<int> among(const Node& node,Each each){
  std::vector<int> out;each([&](hexo::threat::Cell c){if(const int i=node.find({c.q,c.r});i>=0)out.push_back(i);return false;});
  std::sort(out.begin(),out.end());out.erase(std::unique(out.begin(),out.end()),out.end());return out;
 }
 // With one stone left every action loses that leaves a win of the opponent's alone. The turn's first stone was on the board when
 // the solver found it, or else is `first`. True if that refuted any.
 static bool narrow(Node& node,const Clause& c,const Cell* first=nullptr){
  if(!node.expanded || node.exact_winner>=0 || (first && c.has(outside(*first))))return false;
  const auto kept=among(node,[&](auto f){if(first)c.partners(outside(*first),f);else c.cells(f);});
  return confine(node,kept,{1-node.player,c.plies+1,true});
 }
 // Within how many placements every turn with a stone at `first` loses to one of these wins, 0 if one may hold.
 static int hopeless(const std::vector<Clause>& clauses,Cell first){
  const auto u=outside(first);const Clause* left=nullptr;int plies=0;
  for(const auto& c:clauses)if(!c.has(u)){if(!left)left=&c;plies=std::max(plies,c.plies);}
  const auto holds=[&](auto v){return std::all_of(clauses.begin(),clauses.end(),[&](const auto& c){return c.stopped(u,v);});};
  return !left || left->partners(u,holds)?0:plies+2;
 }
 // Adds a win of the opponent's to what is known at a turn's start. That refutes the first stones that no second one saves, and
 // after each of the others every second stone that leaves a win alone which the first one does not touch.
 void absorb(Node& start,const Clause& c){
  if(!start.expanded || start.exact_winner>=0 || start.remaining!=2)return;
  auto& known=start.clauses;
  for(const auto& old:known)if(old.within(c))return;
  std::erase_if(known,[&](const auto& old){return c.within(old);});
  if(known.size()>=24)return;
  known.push_back(c);bool changed=false,spare=false;
  start.each_state([&](const EdgeState& e){spare|=e.spare;});
  if(!spare){   // the first one: every turn worth playing has a stone on one of these
   const auto kept=among(start,[&](auto f){c.entries(f);});const Verdict other{-1,c.plies+2,false,false,true};
   if(start.states.empty() && start.untouched==Verdict{}){start.presume(other);for(int i:kept)start.verdict(i,{});}
   else for(int i=0;i<start.size();++i)if(const auto& e=start.state(i);e.shared() && e.exact_winner<0 && !std::binary_search(kept.begin(),kept.end(),i))start.verdict(i,other);
   changed=true;
  }
  for(int i=0;i<start.size();++i)if(const auto& e=start.state(i);e.exact_winner<0 && !e.spare)
   if(const int plies=hopeless(known,start.action(i)))changed|=start.prove(i,1-start.player,plies,true);
  if(changed){settle(start);learn(start);revise(start);}
  if(start.exact_winner>=0)return;
  for(size_t k=0;k<start.states.size();++k)if(const auto half=start.states[k].child){
   const Cell first=cell(start.states[k].cell);
   if(narrow(*half,c,&first)){settle(*half);learn(*half);revise(*half);}
  }
 }
 // Applies the wins known at the turn's start to a new position after its first stone.
 void listen(const Path& path,Node& node){
  const Node* start=path.remaining==1?previous(path):nullptr;if(!start || start->player!=node.player)return;
  bool changed=false;for(const auto& c:start->clauses)changed|=narrow(node,c,&path.history.back());
  if(changed)settle(node);
 }
 // Hands the wins that the solver has just found to the turn they stand against.
 void tell(Path& path){
  auto clauses=std::move(path.report.clauses);if(!graph || clauses.empty())return;
  const bool won=path.report.verdict==Found::win;const int loser=won?1-path.player:path.player;
  size_t above=path.edges.size();Node* at=path.leaf;   // a position of the loser's, and the edges on the way there
  if(won){
   // The winner's stones of the same turn have to go down as well.
   for(;above && path.edges[above-1].node->player==path.player;--above){
    const auto own=outside(cell(path.edges[above-1].edge().cell));
    for(auto c=clauses.begin();c!=clauses.end();)if(c->add(own)){++c->plies;++c;}else c=clauses.erase(c);
   }
   if(!above)return;
   at=path.edges[--above].node;bool changed=false;for(const auto& c:clauses)changed|=narrow(*at,c);
   if(changed){settle(*at);learn(*at);revise(*at);}
  }
  if(at->remaining==1){if(!above || path.edges[above-1].node->player!=loser)return;at=path.edges[above-1].node;}
  for(const auto& c:clauses)absorb(*at,c);
 }
 // Installs the solver's report on an expanded node: the winning turn, a loss, or the actions left against a threat. With one
 // stone left every other action loses. With two each turn needs one of them, so the others are spare. An earlier look may have
 // gone by another win of the opponent's: a turn that stops both can have one stone for each, so what one look passes over
 // counts again when a later look asks for it.
 void heed(const Path& path,Node& node){
  const auto& report=path.report;const int p=path.player;const bool lost=report.verdict==Found::loss;
  if(report.verdict==Found::win){for(int k=0;k<report.stones;++k)if(const int i=node.find({report.move[k].q,report.move[k].r});i>=0)node.prove(i,p,report.plies,true);}
  else if(lost || report.threatened){
   const Verdict other=lost?Verdict{1-p,report.plies,true}:path.remaining==1?Verdict{1-p,report.refuted,true}:Verdict{-1,report.refuted,false,false,true};
   std::vector<int> kept;if(!lost)for(auto c:report.keep)kept.push_back(node.find({c.q,c.r}));
   if(node.states.empty() && node.untouched.exact_winner<0){node.presume(other);for(int i:kept)node.verdict(i,{});}
   else{
    std::sort(kept.begin(),kept.end());
    for(int i=0;i<node.size();++i)if(const auto& e=node.state(i);e.exact_winner<0){
     if(!std::binary_search(kept.begin(),kept.end(),i)){Verdict v=other;v.eligible=e.eligible;node.verdict(i,v);}
     else if(e.spare)node.verdict(i,{});
    }
   }
  }else return;
  settle(node);
 }
 // A position goes to the solver when the search comes back to it, before it chooses a move there. Most are visited only once,
 // and what the solver finds narrows those moves or refutes the way there.
 void study_again(Path& path,Node& node){
  path.history=board.cells;path.legal=node.moves;path.player=node.player;path.remaining=node.remaining;
  study(path,1);heed(path,node);
  if(graph && node.exact_winner>=0){learn(node);revise(node);}
  tell(path);path.report={};
 }
 // One of the positions whose evaluation the searches from this root have asked for, each as likely as another: at a node
 // of N visits a walk from the root ends with chance 1/N, else it goes on to a child in proportion to its visits. Returns
 // the stones that lead there, and who has won there if that is proven by now. Without stones the walk has ended at the
 // root, at a position that the graph has forgotten or at one that needed no evaluation.
 std::pair<std::vector<Cell>,int> draw(std::mt19937_64& from)const {
  std::vector<Cell> way;const Node* at=root.get();
  while(at->exact_winner<0){
   uint64_t visits=1;for(const auto& e:at->states)visits+=uint64_t(e.visits);
   uint64_t left=from()%visits;if(!left)break;
   auto e=at->states.begin();for(--left;left>=uint64_t(e->visits);++e)left-=uint64_t(e->visits);
   if(!e->child)return {};
   way.push_back(at->action(e->action));at=e->child.get();
  }
  if(!at->expanded || at->blind || !at->prediction)return {};
  return {std::move(way),at->exact_winner};
 }
 // The root of a search deserves more: the budget of any other position for every fourth simulation, up to 64 times.
 int attention()const {return std::clamp(budget/4,1,64);}
 // An expanded root of an earlier search. Views below the game's position treat theirs like any other position.
 void study_root(){
  const int times=shared && state->primary!=this?1:attention();
  if(!root->expanded || root->studied>=times || root->exact_winner>=0 || board.winner>=0)return;
  Path path;path.leaf=root.get();path.history=board.cells;
  capture(path);study(path,times);heed(path,*root);if(graph){learn(*root);revise(*root);}
  tell(path);
 }
 // A last look at the position after the root's action i, a turn's last stone, before it is played: the question whether the
 // opponent wins there by force, with `times` the budget for a mover's own win, or null when that is known.
 // Many lost games turn on such a stone, and few searches of a usual length see far enough to avoid it.
 std::shared_ptr<Study> doubt(int i,int times)const {
  if(!solves() || root->remaining!=1 || root->state(i).exact_winner>=0)return {};
  if(const auto& next=root->state(i).child;next && next->attacked>=times)return {};
  auto study=std::make_shared<Study>();study->history=board.cells;study->history.push_back(root->action(i));
  study->player=1-root->player;study->remaining=2;study->attack=true;study->budget={2*uint32_t(threat_nodes)*uint32_t(times),0,0};
  return study;
 }
 // Takes the answer: false when the opponent wins, which counts as proven then.
 bool stands(int i,Study& study){
  const Cell action=root->action(i);const auto next=root->state(i).child;
  Path path;path.history=study.history;path.player=study.player;path.remaining=study.remaining;path.report=std::move(study.report);
  if(next){reactivate(next);next->attacked=int16_t(study.budget.attack/(2*uint32_t(threat_nodes)));}
  if(path.report.verdict!=Found::win)return true;
  if(next){path.leaf=next.get();remember(path);}
  if(next && next->expanded){heed(path,*next);learn(*next);revise(*next);}else mark(action,path.player,1+path.report.plies);
  // The same win stands against every other last stone that leaves it alone.
  if(graph){bool changed=false;for(const auto& c:path.report.clauses)changed|=narrow(*root,c);if(changed){settle(*root);learn(*root);revise(*root);}}
  return false;
 }
 // Tree search: each edge keeps the running mean of the values backed up through it. Graph search (MCGS): each node has
 // q = (network value + sum over edges of visits * edge value) / (1 + sum of visits) from its children's current
 // values, so a child shared by several parents is weighted by this node's own edge visits. Here the nodes only count
 // the visit and become stale, for the next reader to renew once after any number of backups. `fresh` counts the leaf as
 // visited; a playout reusing a transposed child's value leaves the child unchanged.
 void backup(Path& path,double value,bool fresh=true) {
  Node* child=path.leaf;
  if(shared && state->debtor!=this){settle_debts();state->debtor=this;}
  if(graph){child->n+=fresh;inherit_half_losses(*child);learn(*child);}
  for(auto i=path.edges.rbegin();i!=path.edges.rend();++i){
   Node* node=i->node;auto& edge=i->edge();
   if(child->player!=node->player)value=-value;
   if(child->exact_winner>=0 && node->prove(edge.action,child->exact_winner,child->distance+1,child->bound))settle(*node);
   ++edge.visits;--edge.pending;
   if(edge.exact_winner>=0){value=edge.exact_winner==node->player?1:-1;edge.sum=value*edge.visits;}
   else edge.sum+=value;
   if(graph){++node->n;inherit_half_losses(*node);learn(*node);}
   child=node;
  }
  if(graph){
   // The verdicts found here also go to the parents off the path.
   stale(fresh || path.edges.empty()?*path.leaf:*path.edges.back().node);
   const Node* above=nullptr;for(const Parent& p:path.edges){propagate(*p.node,above);above=p.node;}
   propagate(*path.leaf,above);
  }
  if(shared)++uncounted;
  if(!path.edges.empty()){++completed;if(const auto first=path.edges.front();first.node==root.get() && first.edge().action<int(root_edges.size()))++root_edges[size_t(first.edge().action)].credits;}
 }
 // Ends a simulation at its leaf's known value without a request; -1, as request() reports it.
 int finish(Path& path,double value,bool fresh=true){
  for(const Parent& p:path.edges)++p.edge().pending;
  path.round_slot=reserve_root(path.edges.front().edge().action);path.round_id=reserved_round;backup(path,value,fresh);return -1;
 }
 // Whether a node awaits its evaluation, for selection at each parent too.
 static void await(Node& node,bool pending){node.pending=pending;for(const Parent& p:node.parents)p.edge().waiting=pending;}
 // Next leaf request id; 0 when nothing can be requested now, -1 after a simulation that ended on an exact edge or
 // node, and -3 while a hold is armed and the search stands, with no request pending, at `last`.
 int request() {owner_access();
  proof_root();if(board.winner>=0 || (root->expanded && root->exact_winner>=0))return 0;
  prepare_root();
  if(hold && started==last)return requests.empty()?-3:0;
  if(started>=budget || (in_flight && int(requests.size())>=in_flight))return 0;
  // Descends by make on the tree's own board; Restore undoes every placement on return.
  Restore restore(board);Node* node=root.get();Path path;path.leaf=node;std::vector<int> blocked;
  if(shared)++clock;
  // Round-barrier descents that end on another descent's pending node (a transposition, such as a turn's
  // two stones in the other order) restart from the root instead of ending the gather: the edge now leads to
  // a pending child, so selection takes another way. A root candidate that keeps meeting pending nodes is
  // blocked for this request after `retry_limit` restarts, as when its subtree has no selectable edge.
  constexpr int retry_limit=4;std::vector<std::pair<int,int>> retries;
  auto back=[&]{for(size_t i=0;i<path.edges.size();++i)board.undo();path.edges.clear();node=root.get();path.leaf=node;};
  auto restart=[&]{
   const int candidate=path.edges.front().edge().action;
   auto found=std::find_if(retries.begin(),retries.end(),[&](const auto& r){return r.first==candidate;});
   if(found==retries.end()){retries.emplace_back(candidate,0);found=retries.end()-1;}
   if(++found->second>retry_limit)blocked.push_back(candidate);
   back();
  };
  int left=2;   // how many replies the leaf's mover has, as far as replies() counts
  for(;;){
  while(node->expanded && !(node==root.get() && node->blind)){
   if(graph)current(*node);
   if(shared)node->used=clock;
   if(solves() && !node->studied && node!=root.get() && node->exact_winner<0)study_again(path,*node);
   // What another way here has taught, or the threat solver, may have proven the node.
   if(node->exact_winner>=0)return node==root.get()?0:finish(path,node->exact_winner==node->player?1:-1);
   Pick pick;
   if(node==root.get()){
    int chosen=-1;
    const auto q=selection_q(*node);double best=-1e300;
    if(round_barrier)chosen=select_round(*node,q,blocked);
    else {
    int considered=sequence[started];
    // Finish each visit layer before its values decide the next halving round.
    if(started && considered!=sequence[started-1] && !requests.empty())return 0;
    const int size=node->size();auto first=[&](Cell action){return std::find(priority.begin(),priority.end(),action)!=priority.end();};
    auto score=[&](int i){return root_edges[i].gumbel+node->logit(i)+q[i]+bonus(node->action(i));};
    bool forced=false;const double* logits=considered?nullptr:opening_logits().data();
    // Only actions with work of their own have been through a visit layer.
    if(considered){for(const auto& e:node->states)if(!e.shared() && e.eligible && root_edges[size_t(e.action)].epoch==considered)
     if(const double x=score(e.action);x>best || (x==best && e.action<chosen)){best=x;chosen=e.action;}}
    else for(int i=0;i<size;++i){if(root_edges[i].epoch || !node->state(i).eligible)continue;
     const Cell action=node->action(i);const bool admit=defence.contains(action);
     const double x=root_edges[i].gumbel+logits[i]+(first(action)?1e6:0)+bonus(action);
     if((admit && !forced) || (admit==forced && x>best)){forced=admit;best=x;chosen=i;}}
    // Marked-lost candidates can leave a round short of candidates; the best of the latest-eliminated ones step in.
    int reached=-1;
    if(chosen<0)for(int i=0;i<size;++i){const int epoch=root_edges[i].epoch;if(epoch>considered || !node->state(i).eligible)continue;
     const double x=score(i);if(epoch>reached || (epoch==reached && x>best)){reached=epoch;best=x;chosen=i;}}
    // Proofs may leave fewer survivors than this round scheduled. If all survivors already finished its
    // layer, continue the least-visited survivor rather than waiting for an eliminated action forever.
    int least=std::numeric_limits<int>::max();
    if(chosen<0)for(int i=0;i<size;++i){const int epoch=root_edges[i].epoch;if(!node->state(i).eligible)continue;
     const double x=score(i);if(epoch<least || (epoch==least && x>best)){least=epoch;best=x;chosen=i;}}
    }
    pick={chosen,chosen<0?-1:node->own(chosen)};
   } else pick=select_interior(*node);
   if(pick.action<0){
    if(!round_barrier || path.edges.empty())return 0;
    blocked.push_back(path.edges.front().edge().action);back();continue;
   }
   const EdgeState* taken=pick.place<0?nullptr:&node->states[size_t(pick.place)];
   if(taken && taken->waiting){if(!round_barrier || path.edges.empty())return 0;restart();continue;}
   const Cell action=taken?cell(taken->cell):node->action(pick.action);
   if(taken && taken->child)board.make(action);
   else{
    std::pair<Key,Key> named;if(graph)named=Continuations(node->position,board.cells)(action);
    board.make(action);pick.place=attach(*node,pick.action,child_here(named,node->history,true));
   }
   path.edges.push_back({node,pick.place});
   const EdgeState& edge=path.edges.back().edge();const Verdict proven=edge;const int through=edge.visits;
   if(shared)reactivate(edge.child);
   node=edge.child.get();path.leaf=node;if(shared)node->used=clock;
   if(board.winner>=0 || proven.exact_winner>=0 || node->exact_winner>=0){
    if(board.winner>=0){node->exact_winner=int16_t(board.winner);node->distance=0;node->bound=false;}
    else if(node->exact_winner<0){node->exact_winner=proven.exact_winner;node->distance=proven.distance-1;node->bound=proven.bound;}
    return finish(path,node->exact_winner==node->player?1:-1);}
   // A transposed child already holds more visits than this edge: take its value without evaluating (MCGS).
   if(graph && node->expanded && node->n>through){renew(*node);return finish(path,node->evaluation(),false);}
  }
  if(node->pending){if(!round_barrier || path.edges.empty())return 0;restart();continue;}
  node->player=int16_t(board.player);path.history=board.cells;capture(path);
  // A mover with one reply plays it: what follows judges the position better than the network or the threat solver could. Only
  // a root is always evaluated, one that a search has passed through by its own first request.
  left=path.edges.empty()?2:replies(path);
  if(left!=1)break;
  materialize(path,{});node->studied=1;
  if(node->exact_winner>=0)return finish(path,node->exact_winner==node->player?1:-1);
  }
  bool immediate=!path.own.empty() || !left;
  // A won root needs no evaluation, only the winning turn.
  if(solves() && !immediate && path.edges.empty() && !node->expanded){study(path,attention());immediate=path.report.verdict==Found::win;}
  // A turn's start that its mover wins needs no evaluation either. Helpers find that out while the network evaluates it.
  if(graph && !state->scouts && solves() && !immediate && !path.edges.empty() && path.remaining==2 && !node->expanded && !node->attacked)
   if(const uint32_t nodes=allowance(path,1).attack){
    solver().sync(path.history);path.report=solver().attack(path.player,2,nodes);node->attacked=2;
    if(path.report.verdict==Found::win){remember(path);tell(path);return finish(path,1);}
    path.report={};
   }
  // The network cannot judge a board wider than its largest crop. Below the root such a position counts as good as the one
  // before it; only a root that wide stops a search. Fewer than 32 stones, each within eight cells of another, always fit.
  if(!immediate && !path.edges.empty() && path.history.size()>=32 && !crop(path)){
   Node& before=*path.edges.back().node;node->value=before.player==node->player?mean(before):-mean(before);
   return finish(path,node->value);
  }
  await(*node,true);
  for(const Parent& p:path.edges)++p.edge().pending;
  if(!path.edges.empty()){path.round_slot=reserve_root(path.edges.front().edge().action);path.round_id=reserved_round;}
  path.proofs=state->proofs;int id=next_id++;requests.emplace(id,std::move(path));
  if(immediate){
   // There is a legal win within this turn, or no reply survives the next one, or the root is won. Materialize the
   // complete legal policy and install its exact evidence through the ordinary fulfillment/backup path, without
   // requesting NN work.
   fulfill(id,nullptr);return -1;
  }
  return id;
 }
 // Exact evidence from another view dominates a late prediction. Finish this view's reservation once.
 bool proof_closed(Path& path){
  // A cold root without a materialized witness still needs its first legal policy. Descendant work and
  // already expanded roots can retire immediately; proof_root() handles retained shared root witnesses.
  // Its way was open when the request was made, and a graph records every proof.
  if((path.edges.empty() && !path.leaf->expanded) || (graph && path.proofs==state->proofs))return false;
  bool exact=path.leaf->exact_winner>=0;
  for(const Parent& p:path.edges)exact|=p.node->exact_winner>=0 || p.edge().exact_winner>=0;
  if(!exact)return false;
  await(*path.leaf,false);for(const Parent& p:path.edges)--p.edge().pending;
  if(!path.edges.empty()){++completed;++root_edges[size_t(path.edges.front().edge().action)].credits;}
  ++proof_retired;return true;
 }
 // A won root needs its winning moves, not another neural evaluation. A lost one asks the network which move to play.
 void proof_root(){
  if(!shared || root->expanded || root->exact_winner!=root->player || board.winner>=0)return;
  auto o=outcomes.find(root->position);
  if(o==outcomes.end() || !o->second.witnessed())return;
  expand(*root,shared_moves(board));root->remaining=int16_t(board.remaining);root_prepared=false;
  root->value=root->q=1;
  apply(o->second,*root);settle(*root);learn(*root);revise(*root);
 }
 // Expands a leaf with its evaluation, if it has one, and brings in every proof already known of its position.
 void materialize(Path& path,const feeding::PredictionPtr& prediction){
  auto& node=*path.leaf;const bool at_root=&node==root.get();
  expand(node,path.legal,prediction);node.remaining=int16_t(path.remaining);
  if(at_root){
   root_edges.assign(size_t(path.legal->size()),{});opening.clear();root_prepared=true;draw_gumbels();
  }
  // A retained proven loss covers every legal continuation even if this node had not needed expansion yet.
  if(node.exact_winner>=0 && node.exact_winner!=node.player)node.presume({node.exact_winner,node.distance,true,true});
  if(tactics)classify(path,node);
  if(path.study){path.report=Scouts::report(*path.study,solver());note(path,1);}
  if(solves()){heed(path,node);listen(path,node);}
  if(at_root && root_noise>0 && root_concentration>0)draw_noise();
  if(graph){
   // A live expanded peer of the position hands over its edge proofs; the shared outcome keeps them when no peer
   // is alive (a win's witnesses, a loss's per-move resistances).
   state->each_peer(node.position,[&](Node& peer){if(&peer!=&node && peer.expanded && copy(peer,node))settle(node);});
   if(auto o=outcomes.find(node.position);o!=outcomes.end())apply(o->second,node);
   inherit_half_losses(node);
   if(shared)link(path,node);
   tell(path);
  }
 }
 // Completes a request with the evaluation of its position or, without one, with what is proven of it: a win within
 // this turn, or by a caller's certificate the winner `exact` within `distance` placements from `witness` on.
 void fulfill(int id,const feeding::PredictionPtr& prediction,int exact=-1,Cell witness={},int distance=-1){
  auto found=requests.find(id);if(found==requests.end())throw std::runtime_error("Unknown request");auto& path=found->second;
  if(exact<0 && proof_closed(path)){requests.erase(found);return;}
  const auto& legal=*path.legal;
  if(!legal.size() || (prediction && prediction->moves!=legal.size()))throw std::runtime_error("Incomplete legal actions");
  if(prediction && !prediction->actions.empty())for(int i=0;i<legal.size();++i)
   if(cell(legal[i])!=Cell{prediction->actions[2*size_t(i)],prediction->actions[2*size_t(i)+1]})throw std::runtime_error("Invalid evaluation");
  // Another proof producer may have expanded this leaf already. A late certificate can tighten it but
  // must not append a duplicate action list or reset this view's root sampling record.
  if(exact>=0 && path.leaf->expanded){
   auto& node=*path.leaf;
   if(node.exact_winner>=0 && node.exact_winner!=exact)throw std::runtime_error("Conflicting leaf proof");
   if(const int i=node.find(witness);i>=0)node.prove(i,exact,distance,true);
   settle(node);learn(node);revise(node);proof_closed(path);if(state->evidence)state->evidence(state->evidence_owner,*this,path);requests.erase(found);return;
  }
  auto& node=*path.leaf;const bool at_root=&node==root.get();
  if(node.expanded){node.evaluate(prediction);prepare_root();}   // a root that a search passed through earlier
  else materialize(path,prediction);
  // A certificate adds its witness as a winning edge; settle keeps any shorter tactical win found by classify.
  if(exact>=0){
   if(const int i=node.find(witness);i>=0)if(const Verdict v=node.state(i);v.exact_winner!=exact || v.distance>distance)node.verdict(i,{exact,distance,true,v.eligible});
   settle(node);
  }
  await(node,false);if(at_root)schedule(selectable());backup(path,node.exact_winner<0?node.value:node.exact_winner==node.player?1:-1);if(at_root)refresh_root();if(state->evidence)state->evidence(state->evidence_owner,*this,path);requests.erase(found);
 }
 // Installs a caller-verified certificate at pending leaf `id`: its first turn `moves` and `turns`, the most attacker
 // turns on any certificate path, which bound the win within move_count + 4 * (turns - 1) placements.
 void prove(int id,const int64_t* history,int count,int player,int remaining,const int64_t* moves,int move_count,int turns){
  auto found=requests.find(id);if(found==requests.end())throw std::runtime_error("Unknown proof request");
  auto& path=found->second;
  if(count!=int(path.history.size()))throw std::runtime_error("Proof history mismatch");
  TreeBoard position;for(int i=0;i<count;++i){Cell c{history[2*i],history[2*i+1]};if(c!=path.history[i])throw std::runtime_error("Proof history mismatch");position.make(c);}
  if(move_count<1 || move_count>remaining || turns<1)throw std::runtime_error("Invalid proof turn");
  const int distance=move_count+4*(turns-1);
  Cell witness{moves[0],moves[1]};
  if(player!=position.player || remaining!=position.remaining || !position.legal(witness))throw std::runtime_error("Proof phase or move mismatch");
  TreeBoard after=position;for(int i=0;i<move_count;++i){Cell c{moves[2*i],moves[2*i+1]};if(!after.legal(c))throw std::runtime_error("Illegal proof turn");after.make(c);}
  if(after.winner<0 && after.player==player)throw std::runtime_error("Incomplete proof turn");
  Node* node=path.leaf;
  if(node->exact_winner>=0 && node->exact_winner!=player)throw std::runtime_error("Conflicting leaf proof");
  fulfill(id,nullptr,player,witness,distance);
  if(move_count==2){
   position.make(witness);
   if(graph){
    // An existing node of this turn context takes the second stone as its witness instead of being replaced.
    auto [p,c]=keys(position);
    if(Node* known=state->find(c)){
     const auto existing=known->shared_from_this();existing->archive_changed();
     const Outcome o{player,player,distance-1,int(position.history.size()),true,{EdgeProof{Cell{moves[2],moves[3]},player,distance-1,true}},{}};
     // The outcome keeps the witness even while the node is unexpanded; its parents and peers take the proof.
     if(apply(o,*existing))revise(*existing);
     record(p,o);
     state->each_peer(p,[&](Node& peer){if(&peer!=known)share(*known,outcomes[p],peer);});
     if(const int i=node->find(witness);i>=0)attach(*node,i,existing);
     return;
    }
   }
   auto child=make_node();child->player=child->exact_winner=int16_t(player);child->remaining=1;child->distance=distance-1;child->bound=true;
   if(state->archive)child->history=std::make_shared<HistoryLink>(node->history,witness);
   expand(*child,shared_moves(position));child->presume({-1,-1,false,false});
   if(const int i=child->find({moves[2],moves[3]});i>=0)child->verdict(i,{player,distance-1,true,true});
   if(graph){place(*child,keys(position),position);child->n=1;child->q=1;enlist(child);learn(*child);}
   if(const int i=node->find(witness);i>=0)attach(*node,i,child);
  }
 }
 void cancel(){
  for(auto& [id,path]:requests){
   await(*path.leaf,false);for(const Parent& p:path.edges)--p.edge().pending;
   if(path.edges.empty())continue;
   --root_edges[size_t(path.edges.front().edge().action)].epoch;--started;++cancelled;
   if(round_barrier && path.round_slot>=0 && path.round_id==round.active)--round.counts[path.round_slot];
  }
  requests.clear();
 }
 void advance(Cell action){owner_access();if(!requests.empty()||!board.legal(action))throw std::runtime_error("Invalid advance");settle_debts();std::shared_ptr<Node> next;int winner=-1,distance=-1;bool bound=false;
  if(const int i=root->find(action);i>=0){const auto& e=root->state(i);winner=e.exact_winner;distance=e.distance;bound=e.bound;next=e.child;}
  save_root();auto before=root->history;board.make(action);root=next?std::move(next):child_here(keys(board),std::move(before),true);reactivate(root);root->player=int16_t(board.player);restore_root();
  // A shared graph keeps the siblings and every earlier position; a new root joins its stored parents.
  if(shared){if(state->primary==this)archive_focus();pin();adopt(root,board.cells);root->used=++clock;++version;}
  if(winner>=0 && winner!=root->player){root->exact_winner=int16_t(winner);root->distance=distance-1;root->bound=bound;}
  // Without a store the nodes that the new root cannot reach are gone. Stones are never removed, so no position with
  // fewer stones than the board can recur.
  if(graph && !shared)std::erase_if(outcomes,[&](const auto& entry){return entry.second.stones<int(board.history.size());});
  // A root won without a known witness (a winning edge classified without a child, or a shared outcome that kept
  // none) needs one. A shared witness is installed when the root expands, which the first request does even for an
  // exact root (only an expanded exact root stops the search); otherwise immediate tactical choices are
  // reconstructed on the actual board, and general certificates retain their two-placement child.
  auto shared=graph?outcomes.find(root->position):outcomes.end();
  const bool witnessed=shared!=outcomes.end() && shared->second.player==root->player && shared->second.witnessed();
  if((winner==root->player || root->exact_winner==root->player) && !root->expanded && board.winner<0 && !witnessed){
   root->exact_winner=-1;
   if(tactics){Path path;capture(path);if(!path.own.empty()){root_prepared=false;expand(*root,path.legal);root->remaining=int16_t(path.remaining);classify(path,*root);}}
  }
 }
};
constinit thread_local Message error;
// The board's twelve orientations: three-axis rotations by k%6 sixths, of the mirrored board for k>=6.
using packing::Crop;using packing::orientations;
// No crop when the stones alone span more than 256 cells.
std::optional<Crop> crop(const Path& path){
 std::array<int64_t,3> low{},high{};bool first=true;
 for(auto c:path.history){const std::array<int64_t,3> v{c.q,c.r,c.q+c.r};
  for(int i=0;i<3;++i){low[i]=first?v[i]:std::min(low[i],v[i]);high[i]=first?v[i]:std::max(high[i],v[i]);}first=false;}
 auto fit=[&](int64_t margin){
  Crop best;int64_t least=std::numeric_limits<int64_t>::max();
  for(int k=0;k<12;++k){const auto& o=orientations[k];
   auto span=[&](int a,int b){const int axis=a&&b?2:b?1:0;return std::pair{((a?a:b)>0?low[axis]:-high[axis])-margin,high[axis]-low[axis]+1+2*margin};};
   const auto [left,width]=span(o.qq,o.qr);const auto [top,height]=span(o.rq,o.rr);
   if(std::max(width,height)<least){least=std::max(width,height);best={k,int(std::min<int64_t>(height,1<<20)),int(std::min<int64_t>(width,1<<20)),false,left,top};}
  }
  return best;
 };
 // Legal moves reach exactly eight cells past the stones along each axis; an empty board has the origin alone.
 auto best=fit(path.history.empty()?0:8);
 if(std::max(best.height,best.width)>256){best=fit(4);best.partial=true;if(std::max(best.height,best.width)>256)return {};}
 return best;
}
void draw(const Path& path,const Crop& crop,uint8_t* bytes){
 const auto& o=orientations[size_t(crop.symmetry)];
 auto place=[&](Cell c){return (o.rq*c.q+o.rr*c.r-crop.top)*crop.width+o.qq*c.q+o.qr*c.r-crop.left;};
 packing::trace(*path.legal,crop,0,0,crop.width,crop.height,crop.width,[&](int,int size,int64_t at,int64_t step){for(int k=0;k<size;++k)bytes[at+k*step]=4;});
 const int n=int(path.history.size()),start=path.remaining==2 || !n?n:n-1;
 for(int i=0;i<n;++i)bytes[place(path.history[i])]=uint8_t((i+1)/2%2==path.player?1:2);
 if(start<n)bytes[place(path.history.back())]|=8;
 for(int i=std::max(0,start-2);i<start;++i)bytes[place(path.history[i])]|=16;
}
// The deterministic hexcrop encoding of a leaf: eight planes on its canvas with the crop in the middle.
int encode(const Path& path,uint8_t* planes,int capacity,int64_t* cells,int64_t* info,bool rectangular=false){
 const auto at=crop(path);if(!at)return -2;
 const auto [height,width]=packing::canvas(*at,rectangular);const int left=(width-at->width)/2,top=(height-at->height)/2;
 int far=path.legal->size();if(cells)std::fill_n(cells,far,-1);   // moves outside the crop
 packing::trace(*path.legal,*at,0,0,at->width,at->height,width,[&](int first,int size,int64_t from,int64_t step){
  far-=size;if(cells)for(int k=0;k<size;++k)cells[first+k]=int64_t(top)*width+left+from+k*step;});
 if(planes){
  if(capacity<8*height*width)throw std::runtime_error("Leaf plane buffer too small");
  std::vector<uint8_t> bytes(size_t(at->height)*at->width);draw(path,*at,bytes.data());
  packing::render(bytes.data(),*at,path.remaining,height,width,planes,size_t(height)*width,width);
 }
 if(info){std::array<int64_t,9> metadata{int64_t(path.legal->size()),path.player,path.remaining,at->symmetry,at->left,at->top,left,top,far};std::copy(metadata.begin(),metadata.end(),info);}
 if(rectangular && info)info[9]=width;
 return height;
}
const Path& pending(void* tree,int request){
 auto& requests=static_cast<Tree*>(tree)->requests;auto found=requests.find(request);
 if(found==requests.end())throw std::runtime_error("Unknown encode request");
 return found->second;
}
Key context(const int64_t* history,int count){
 std::vector<Cell> cells;cells.reserve(size_t(count));for(int i=0;i<count;++i)cells.push_back({history[2*i],history[2*i+1]});
 return keys(cells).second;
}
Key context(void* tree,int request){
 const auto& path=pending(tree,request);return static_cast<Tree*>(tree)->graph?path.leaf->context:keys(path.history).second;
}
Leaf leaf(void* tree,int request){const auto& path=pending(tree,request);return {crop(path),path.remaining,path.legal};}
void waits(void* tree,int request){static_cast<Tree*>(tree)->scout(request);}
void evaluate(void* tree,int request,const feeding::PredictionPtr& prediction){
 auto& t=*static_cast<Tree*>(tree);t.fulfill(request,prediction);t.trim_archive(false,false);
}
void draw(void* tree,int request,const Crop& crop,uint8_t* cells){draw(pending(tree,request),crop,cells);}
}
extern "C" {
HX_API const char* hxg_error(){return gumbel::error.c_str();}
// Returns crop side, -2 for an unencodable span, or 0 on invalid request/buffer. info has nine int64 entries;
// cells has hxg_legal entries, planes has capacity bytes. Null outputs query the required layout.
HX_API int hxg_encode(void* p,int id,uint8_t* planes,int capacity,int64_t* cells,int64_t* info){try{auto& requests=static_cast<gumbel::Tree*>(p)->requests;auto found=requests.find(id);if(found==requests.end())throw std::runtime_error("Unknown encode request");return gumbel::encode(found->second,planes,capacity,cells,info);}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
// Rectangular layout: the same nine metadata entries, followed by width. Return value is height.
HX_API int hxg_encode_rect(void* p,int id,uint8_t* planes,int capacity,int64_t* cells,int64_t* info){try{auto& requests=static_cast<gumbel::Tree*>(p)->requests;auto found=requests.find(id);if(found==requests.end())throw std::runtime_error("Unknown encode request");return gumbel::encode(found->second,planes,capacity,cells,info,true);}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API void* hxg_new(uint64_t seed){try{return new gumbel::Tree(seed);}catch(...){return nullptr;}}
HX_API void hxg_free(void* p){delete static_cast<gumbel::Tree*>(p);}
HX_API int hxg_tactics(void* p,int enabled){auto& t=*static_cast<gumbel::Tree*>(p);if(t.root->expanded || !t.requests.empty())return 0;t.tactics=enabled!=0;return 1;}
// Switches graph search on (enabled != 0) or off before the root is expanded: transposed turn contexts share one node
// and proven outcomes are shared by position.
HX_API int hxg_graph(void* p,int enabled){auto& t=*static_cast<gumbel::Tree*>(p);if(t.root->expanded || !t.requests.empty() || t.state.use_count()>1)return 0;
 t.graph=enabled!=0;t.root->unlist();t.outcomes.clear();
 if(t.graph){t.place(*t.root,gumbel::keys(t.board),t.board);t.enlist(t.root);}
 return 1;}
// Makes the tree a shared game graph (graph search whose store keeps every node until evicted) before the root is
// expanded; `limit` bounds the expanded nodes kept between searches (0: no bound). 0 with the error set otherwise.
HX_API int hxg_share(void* p,int64_t limit){auto& t=*static_cast<gumbel::Tree*>(p);if(t.root->expanded || !t.requests.empty() || limit<0){gumbel::error="A shared graph needs an unexpanded root and a nonnegative limit";return 0;}
 if(!hxg_graph(p,1))return 0;
 t.root->unlist();t.shared=true;t.limit=size_t(limit);t.enlist(t.root);t.state->primary=&t;t.pin();return 1;}
// Optional byte-bounded dormant evidence. Configure once before the first
// expansion so every archived node has its own immutable history descriptor.
HX_API int hxg_archive(void* p,int64_t bytes){try{
 auto& t=*static_cast<gumbel::Tree*>(p);t.owner_access();
 if(!t.shared || t.state->archive || !t.requests.empty() || std::any_of(t.store.begin(),t.store.end(),[](const auto& node){return node->expanded || node->stones;}) || bytes<65536)
  throw std::runtime_error("Archive needs an unexpanded shared graph and at least 64 KiB");
 t.state->archive=std::make_unique<gumbel::Archive>(size_t(bytes));
 t.archive_focus();return 1;
 }catch(const std::exception& e){gumbel::error=e.what();return 0;}}
// Forward-only games can release colour-conflicting dormant nodes without byte
// pressure. Primary focus owns this policy; pending/pinned views delay disposal.
// The default archive keeps incompatible evidence for undo and analysis.
HX_API int hxg_archive_forward(void* p,int enabled){try{
 auto& t=*static_cast<gumbel::Tree*>(p);t.owner_access();
 if(!t.state->archive || t.state->primary!=&t || (enabled!=0 && enabled!=1))
  throw std::runtime_error("Forward retention needs the primary archived graph and a boolean mode");
 auto& a=*t.state->archive;a.forward=enabled;a.set_focus(a.focus);t.trim_archive();return 1;
 }catch(const std::exception& e){gumbel::error=e.what();return 0;}}
// Managed dormant payload and estimated index allocations, not pool residency
// or process RSS. History prefixes are conservatively charged per entry.
HX_API int hxg_archive_stats(void* p,int64_t* out){auto& t=*static_cast<gumbel::Tree*>(p);auto* a=t.state->archive.get();if(!a)return 0;
 t.trim_archive();std::array<int64_t,10> values{int64_t(a->occupied.count()),int64_t(a->total_bytes()),int64_t(a->limit),int64_t(a->retained),int64_t(a->reused),int64_t(a->discarded),int64_t(a->compatible.count()),int64_t(a->index_bytes()),int64_t(a->membership.size()),int64_t(a->focus_stones())};
 std::copy(values.begin(),values.end(),out);return 1;}
// Between searches, on the owner thread: the stored nodes, their legal actions, and the bytes the game's nodes keep
// alive for them (EdgeMemory), nodes outside the store included.
HX_API void hxg_memory(void* p,int64_t* out){auto& t=*static_cast<gumbel::Tree*>(p);int64_t edges=0;
 for(const auto& node:t.store)edges+=node->size();
 out[0]=int64_t(t.store.size());out[1]=edges;out[2]=t.state->memory->counted.bytes;}
// The same bytes for every game in this process.
HX_API int64_t hxg_edge_bytes(){return gumbel::edge_bytes.load();}
// Shared graph: moves the root to the position after `history` (n int64 q/r pairs), keeping every node's statistics
// (Tree::root_at); 0 with the error set for an illegal history, an unshared tree or pending requests.
HX_API int hxg_root_at(void* p,const int64_t* history,int n){try{std::vector<Cell> h;for(int i=0;i<n;++i)h.push_back({history[2*i],history[2*i+1]});static_cast<gumbel::Tree*>(p)->root_at(h);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
// Shared graph: the number of root changes so far (hxg_root_at, hxg_advance), for callers that track the root.
HX_API int64_t hxg_root_version(void* p){return static_cast<gumbel::Tree*>(p)->version;}
// Shared graph store: out = {stored nodes, expanded stored nodes, nodes evicted so far, limit, evicted summaries kept,
// proven outcomes kept}; 0 when unshared.
HX_API int hxg_store(void* p,int64_t* out){auto& t=*static_cast<gumbel::Tree*>(p);if(!t.shared)return 0;int64_t expanded=0;for(const auto& n:t.store)expanded+=n->expanded;
 out[0]=int64_t(t.store.size());out[1]=expanded;out[2]=t.evicted;out[3]=int64_t(t.limit);out[4]=int64_t(t.evicted_stats.size());out[5]=int64_t(t.outcomes.size());return 1;}
// Completed Q in value units for the root's mover, per root edge in hxg_stats order (Tree::completed_q); the edge
// count, 0 before the root is expanded.
HX_API int hxg_q(void* p,double* out){auto& t=*static_cast<gumbel::Tree*>(p);auto& n=*t.root;if(!n.expanded)return 0;if(t.graph)t.current(n);int maximum=0;auto& q=t.completed_q(n,maximum);if(out)std::copy(q.begin(),q.end(),out);t.trim_archive(false,false);return int(q.size());}
// Sets the least Q range of the completed-Q rescale (0, the default, keeps 1e-8) for every later search and target;
// 0 with no change when `floor` is negative or not finite.
HX_API int hxg_q_range_floor(void* p,double floor){if(!std::isfinite(floor) || floor<0){gumbel::error="Invalid Q range floor";return 0;}static_cast<gumbel::Tree*>(p)->range_floor=floor;return 1;}
// Multiplies the root's Gumbel draws of every later search; 1 is the default, at 0 the best candidates are taken.
HX_API int hxg_gumbel_scale(void* p,double scale){if(!(scale>=0 && std::isfinite(scale))){gumbel::error="Invalid Gumbel scale";return 0;}static_cast<gumbel::Tree*>(p)->gumbel_scale=scale;return 1;}
// Selects below the root by PUCT with this constant (Tree::select_puct) from the next selection on; at 0, the default,
// by the improved policy. `urgency` is PUCT's reduction for an action without a value.
HX_API int hxg_puct(void* p,double constant){if(!(constant>=0 && std::isfinite(constant))){gumbel::error="Invalid PUCT constant";return 0;}static_cast<gumbel::Tree*>(p)->puct=constant;return 1;}
// The threat solver's budget for a new leaf of a tree with tactics, in nodes (Tree::study); 0 for no solver.
HX_API int hxg_threat_nodes(void* p,double nodes){if(!(nodes>=0 && nodes<=1<<16)){gumbel::error="Invalid threat solver budget";return 0;}static_cast<gumbel::Tree*>(p)->threat_nodes=int(nodes);return 1;}
// Writes the placements (q, r) that finish an open game of `count` stones which `winner` wins by fours within `plies` more
// (Solver::line) to `out`, which holds as many, and returns how many there are: 0 when the threat solver finds no such line,
// -1 on an error.
HX_API int hxg_forced_line(const int64_t* stones,int count,int winner,int plies,int64_t* out){try{
 std::vector<Cell> history;for(int i=0;i<count;++i)history.push_back({stones[2*i],stones[2*i+1]});
 hexo::threat::Solver solver(16);solver.sync(history);
 const auto line=solver.line(winner,solver.owner(history.size()),count%2?2:1,plies,1<<14);
 for(size_t i=0;i<line.size();++i){out[2*i]=line[i].q;out[2*i+1]=line[i].r;}return int(line.size());
}catch(const std::exception& e){gumbel::error=e.what();return -1;}}
// What the threat solver finds for the open position of `count` stones when it is asked about nothing else (Solver::analyse):
// with nodes[0] nodes for a win of the side to move, nodes[1] for the opponent's should that side pass and nodes[2] for trying
// defences. `out` gets the winner or -1, the placements until the end, the number of stones of the winner's turn, their two
// cells, and the placements within which a turn that ignores a threat loses, 0 without one. The cells that can stop the threat
// go to `keep`, which holds `room`. Returns their number, -1 on an error. Any thread may ask, also while searches run.
HX_API int hxg_threats(const int64_t* stones,int count,const uint32_t* nodes,int64_t* out,int64_t* keep,int room){try{
 std::vector<Cell> history;for(int i=0;i<count;++i)history.push_back({stones[2*i],stones[2*i+1]});
 hexo::threat::Solver solver(16);solver.sync(history);const int player=solver.owner(history.size());
 const auto report=solver.analyse(player,count%2?2:1,{nodes[0],nodes[1],nodes[2]});
 using hexo::threat::Verdict;const bool won=report.verdict==Verdict::win;
 out[0]=won?player:report.verdict==Verdict::loss?1-player:-1;out[1]=report.plies;out[2]=report.stones;
 for(int k=0;k<report.stones;++k){out[3+2*k]=report.move[k].q;out[4+2*k]=report.move[k].r;}
 out[7]=report.threatened?report.refuted:0;out[8]=report.nodes;
 const int cells=report.threatened?int(report.keep.size()):0;if(cells>room)throw std::runtime_error("Too many cells against a threat");
 for(int i=0;i<cells;++i){keep[2*i]=report.keep[size_t(i)].q;keep[2*i+1]=report.keep[size_t(i)].r;}
 return cells;
}catch(const std::exception& e){gumbel::error=e.what();return -1;}}
HX_API int hxg_urgency(void* p,double reduction){if(!(reduction>=0 && std::isfinite(reduction))){gumbel::error="Invalid urgency";return 0;}static_cast<gumbel::Tree*>(p)->urgency=reduction;return 1;}
// Sets the uniform share of the root's candidate sampling (Tree::sampling; 0, the default, samples by the prior)
// for every later search; 0 with no change unless 0 <= `noise` < 1.
HX_API int hxg_round_overlap(void* p,int requests){if(requests<0){gumbel::error="Invalid round overlap";return 0;}static_cast<gumbel::Tree*>(p)->round_overlap=requests;return 1;}
// At most `requests` evaluations of a search may be pending at once; 0, the default, sets no limit.
HX_API int hxg_in_flight(void* p,int requests){if(requests<0){gumbel::error="Invalid limit of pending evaluations";return 0;}static_cast<gumbel::Tree*>(p)->in_flight=requests;return 1;}
HX_API int hxg_round_barrier(void* p,int enabled){try{auto& t=*static_cast<gumbel::Tree*>(p);t.owner_access();
 if((enabled!=0 && enabled!=1) || t.started || !t.requests.empty())throw std::runtime_error("Configure rounds before search work");
 if(t.round_barrier!=bool(enabled))t.root_sessions.clear();t.round_barrier=enabled;if(t.budget)t.schedule(t.selectable());return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxg_root_noise(void* p,double noise){if(!(noise>=0 && noise<1)){gumbel::error="Invalid root noise";return 0;}static_cast<gumbel::Tree*>(p)->root_noise=noise;return 1;}
// Softmax temperature of the root's candidate sampling prior, before noise; 1 keeps the prior. Applies from the next search.
HX_API int hxg_root_temperature(void* p,double temperature){if(!(temperature>0 && std::isfinite(temperature))){gumbel::error="Invalid root temperature";return 0;}static_cast<gumbel::Tree*>(p)->root_temperature=temperature;return 1;}
// Total Dirichlet concentration of the root noise; 0 keeps the uniform share. Applies from the next search.
HX_API int hxg_root_concentration(void* p,double concentration){if(!(concentration>=0 && std::isfinite(concentration))){gumbel::error="Invalid root noise concentration";return 0;}static_cast<gumbel::Tree*>(p)->root_concentration=concentration;return 1;}
// Diagnostic census of the structure reachable from the root: out = {nodes, expanded, exact, expanded nodes whose turn
// context was already expanded elsewhere (tree duplicates; 0 in a graph)}.
HX_API int hxg_census(void* p,int64_t* out){auto& t=*static_cast<gumbel::Tree*>(p);
 std::unordered_map<const gumbel::Node*,int> seen;std::unordered_map<gumbel::Key,int,gumbel::KeyHash> contexts;int64_t nodes=0,expanded=0,exact=0,duplicates=0;
 Restore restore(t.board);
 std::function<void(const gumbel::Node&)> walk=[&](const gumbel::Node& n){
  if(!seen.emplace(&n,1).second)return;
  ++nodes;exact+=n.exact_winner>=0;
  if(!n.expanded)return;
  ++expanded;duplicates+=contexts[gumbel::keys(t.board).second]++>0;
  for(const auto& e:n.states)if(e.child){t.board.make(gumbel::cell(e.cell));walk(*e.child);t.board.undo();}
 };
 walk(*t.root);out[0]=nodes;out[1]=expanded;out[2]=exact;out[3]=duplicates;return 1;}
HX_API int hxg_exact(void* p){auto& t=*static_cast<gumbel::Tree*>(p);return t.board.winner>=0?t.board.winner:t.root->exact_winner;}
// Placements within which hxg_exact's winner completes six from the root (0 on a finished board), -1 when not exact.
HX_API int hxg_distance(void* p){auto& t=*static_cast<gumbel::Tree*>(p);return t.board.winner>=0?0:t.root->exact_winner>=0?t.root->distance:-1;}
// A read-only snapshot of reachable exact positions. Records are int64 words:
// history length, winner, placement upper bound, then q/r pairs. An exact edge
// need not have an allocated child. The caller supplies a bounded buffer; only
// complete records are written. Neural values never enter this snapshot.
HX_API int hxg_facts(void* p,int64_t* out,int capacity){
 auto& t=*static_cast<gumbel::Tree*>(p);int used=0;
 std::unordered_set<const gumbel::Node*> visited;
 std::unordered_set<gumbel::Key,gumbel::KeyHash> emitted;
 std::vector<Cell> history=t.board.cells;
 auto emit=[&](int winner,int distance){
  int size=3+int(2*history.size());
  if(winner<0 || distance<=0 || used+size>capacity || !emitted.insert(gumbel::keys(history).first).second)return;
  out[used++]=int64_t(history.size());out[used++]=winner;out[used++]=distance;
  for(auto c:history){out[used++]=c.q;out[used++]=c.r;}
 };
 std::function<void(const gumbel::Node&)> walk=[&](const gumbel::Node& n){
  if(used+3+int(2*history.size())>capacity || !visited.insert(&n).second)return;
  emit(n.exact_winner,n.distance);
  for(int i=0;i<n.size();++i)if(const auto& e=n.state(i);e.exact_winner>=0 || e.child){
   history.push_back(n.action(i));emit(e.exact_winner,e.distance-1);
   if(e.child)walk(*e.child);
   history.pop_back();
  }
 };
 walk(*t.root);return used;
}
// A verified defender-root certificate settles a loss without visiting every
// legal edge. Parents and rule-equivalent nodes receive it through normal graph
// propagation. No pending search is mutated by this synchronous entry point.
HX_API int hxg_prove_loss(void* p,int winner,int distance){try{
 auto& t=*static_cast<gumbel::Tree*>(p);auto& n=*t.root;
 if(!t.requests.empty() || winner!=1-n.player || distance<1 || (n.exact_winner>=0 && n.exact_winner!=winner))throw std::runtime_error("Invalid root loss proof");
 gumbel::Outcome outcome{n.player,winner,distance,n.stones,true,{},{}};
 t.apply(outcome,n);if(t.graph){t.learn(n);t.revise(n);t.clean(n);}else t.refresh(n);
 t.trim_archive();return 1;
 }catch(const std::exception& e){gumbel::error=e.what();return 0;}}
// The node estimate, for display when the listed candidates are all refuted.
HX_API double hxg_value(void* p){auto& t=*static_cast<gumbel::Tree*>(p);if(t.graph)t.renew(*t.root);t.trim_archive(false,false);return t.root->evaluation();}
// Raw visit-weighted diagnostic, distinct from an owner's evaluated policy.
HX_API double hxg_mean_value(void* p){auto& t=*static_cast<gumbel::Tree*>(p);if(t.graph)t.renew(*t.root);t.trim_archive(false,false);return t.root->q;}
HX_API int hxg_begin(void* p,int simulations,int sample){try{auto& t=*static_cast<gumbel::Tree*>(p);t.begin(simulations,sample);t.trim_archive(false,false);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxg_next(void* p){try{auto& t=*static_cast<gumbel::Tree*>(p);int result=t.request();t.trim_archive(false,false);return result;}catch(const std::exception& e){gumbel::error=e.what();return -2;}}
HX_API int hxg_history(void* p,int id,int64_t* out){auto& h=static_cast<gumbel::Tree*>(p)->requests.at(id).history;if(out)for(int i=0;i<int(h.size());++i){out[2*i]=h[i].q;out[2*i+1]=h[i].r;}return int(h.size());}
// Legal moves of a pending request in sorted (q, r) order, the actions hxg_fulfill must be given.
HX_API int hxg_legal(void* p,int id,int64_t* out){const auto& l=*static_cast<gumbel::Tree*>(p)->requests.at(id).legal;if(out)l.each([&](gumbel::Move m,int first,int size){for(int k=0;k<size;++k){out[2*(first+k)]=m.q;out[2*(first+k)+1]=m.r+k;}});return l.size();}
// Completes a request with the caller's list of the legal moves, which must match hxg_legal, and a logit and value each.
HX_API int hxg_fulfill(void* p,int id,const int64_t* a,const double* logits,const double* q,int n){try{gumbel::evaluate(p,id,feeding::listed(a,logits,q,n));return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
// Caller must independently verify the strategy certificate before this entry.
// Exact history and placement phase prevent applying it to a different request.
HX_API int hxg_prove(void* p,int id,const int64_t* h,int n,int player,int remaining,const int64_t* moves,int count,int turns){try{auto& t=*static_cast<gumbel::Tree*>(p);t.prove(id,h,n,player,remaining,moves,count,turns);t.trim_archive(false,false);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API void hxg_cancel(void* p){static_cast<gumbel::Tree*>(p)->cancel();}
// Closes a queued request that a proof has settled meanwhile: 1 when it is gone, 0 when it still needs its evaluation,
// -1 with the error set. Feeds prune with it between graph phases, before they take encoded snapshots.
HX_API int hxg_retire(void* p,int id){try{
 auto& tree=*static_cast<gumbel::Tree*>(p);auto found=tree.requests.find(id);
 if(found==tree.requests.end())throw std::runtime_error("Unknown queued neural request");
 tree.proof_root();if(!tree.proof_closed(found->second))return 0;
 tree.requests.erase(found);return 1;
}catch(const std::exception& e){gumbel::error=e.what();return -1;}}
HX_API int hxg_advance(void* p,int64_t q,int64_t r){try{auto& t=*static_cast<gumbel::Tree*>(p);t.advance({q,r});t.trim_archive(false,false);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
// Final selection among eligible edges at the highest epoch this search reached; when proofs removed every visited edge
// the unvisited survivors compete. No simulation started (an expired budget) scores nothing.
HX_API int hxg_stats(void* p,int64_t* actions,int* visits,double* values,double* scores){
 auto& t=*static_cast<gumbel::Tree*>(p);t.proof_root();auto& n=*t.root;if(!n.expanded)return 0;
 t.prepare_root();if(t.graph)t.current(n);auto q=t.transformed(n);int max_epoch=0,searched=0;
 bool round_survivor=t.round_barrier && std::any_of(t.round.members.begin(),t.round.members.end(),[&](int i){return i>=0 && n.state(i).eligible;});
 for(int i=0;i<n.size();++i){const int epoch=t.root_edges[i].epoch;searched=std::max(searched,epoch);if(n.state(i).eligible)max_epoch=std::max(max_epoch,epoch);}
 if(actions)for(int i=0;i<n.size();++i){const auto& e=n.state(i);auto& local=t.root_edges[i];const Cell action=n.action(i);
  actions[2*i]=action.q;actions[2*i+1]=action.r;visits[i]=e.visits;values[i]=t.value(n,e);
  bool finalist=round_survivor?std::find(t.round.members.begin(),t.round.members.end(),i)!=t.round.members.end():searched && local.epoch==max_epoch;
  scores[i]=e.eligible && (n.exact_winner>=0 || finalist)?local.gumbel+n.logit(i)+q[i]+t.bonus(action):-std::numeric_limits<double>::infinity();
 }
 t.trim_archive(false,false);return n.size();
}
HX_API int hxg_policy(void* p,double* out){auto& t=*static_cast<gumbel::Tree*>(p);auto& n=*t.root;if(!n.expanded)return 0;auto weights=t.policy(n);if(out)std::copy(weights.begin(),weights.end(),out);t.trim_archive(false,false);return int(weights.size());}
HX_API int hxg_policy_credits(void* p,const uint64_t* credits,int count,double* out){try{auto& t=*static_cast<gumbel::Tree*>(p);auto& n=*t.root;if(count!=n.size() || (count && !credits))throw std::runtime_error("Policy credits do not match root actions");if(!n.expanded)return 0;if(t.graph)t.current(n);uint64_t maximum=0;for(int i=0;i<count;++i)if(n.state(i).eligible)maximum=std::max(maximum,credits[i]);auto weights=t.policy(n,double(maximum));if(out)std::copy(weights.begin(),weights.end(),out);t.trim_archive(false,false);return count;}catch(const std::exception& e){gumbel::error=e.what();return -1;}}
// The root edges' network logits, shifted so the largest is 0, in edge order: the prior the search started from.
// 0 when no network evaluation expanded the root (an immediate win or a proof).
HX_API int hxg_logits(void* p,double* out){auto& n=*static_cast<gumbel::Tree*>(p)->root;if(!n.expanded || !n.prediction)return 0;if(out)for(int i=0;i<n.size();++i)out[i]=n.logit(i);return n.size();}
// Explicit proof/tactical eligibility in hxg_stats edge order. Policy zeros can instead be softmax underflow.
HX_API int hxg_eligible(void* p,int* out){auto& t=*static_cast<gumbel::Tree*>(p);auto& n=*t.root;if(!n.expanded)return 0;if(t.graph)t.current(n);if(out)for(int i=0;i<n.size();++i)out[i]=n.state(i).eligible;return n.size();}
HX_API int hxg_completed(void* p){return static_cast<gumbel::Tree*>(p)->completed;}
// Completion includes an exact root, but never permits advancement while leaf reservations are outstanding.
HX_API int hxg_done(void* p){return static_cast<gumbel::Tree*>(p)->done();}
// Arms (enabled != 0) or clears the hold of the current search: hxg_next returns -3 once the search reaches its last
// halving boundary (the end of the search when it never halves) with no request pending, until the hold is cleared.
HX_API int hxg_hold(void* p,int enabled){static_cast<gumbel::Tree*>(p)->hold=enabled!=0;return 1;}
// Root actions (n cells, int64 q/r pairs) the opening phase of the current search samples before any other.
HX_API int hxg_priority(void* p,const int64_t* cells,int n){auto& t=*static_cast<gumbel::Tree*>(p);t.priority.clear();for(int i=0;i<n;++i)t.priority.push_back({cells[2*i],cells[2*i+1]});return 1;}
// Verified threat-breaking candidates. Search-local bonuses never change stored network logits or exact winners.
HX_API int hxg_defence(void* p,const int64_t* cells,const double* bonuses,int n){try{
 auto& t=*static_cast<gumbel::Tree*>(p);
 if(t.started || !t.requests.empty() || n<0 || n>t.budget)throw std::runtime_error("Defence needs an unstarted search and at most budget candidates");
 for(int i=0;i<n;++i)if(!t.board.legal({cells[2*i],cells[2*i+1]}) || !std::isfinite(bonuses[i]) || bonuses[i]<0)throw std::runtime_error("Invalid defence candidate");
 t.defence.clear();for(int i=0;i<n;++i)t.defence[{cells[2*i],cells[2*i+1]}]=bonuses[i];
 t.schedule(t.selectable());return 1;
 }catch(const std::exception& e){gumbel::error=e.what();return 0;}}
// Caller must hold a verified proof that `winner` wins after root edge (q, r) within `distance` placements, the
// edge's own included; see Tree::mark.
HX_API int hxg_mark_exact(void* p,int64_t q,int64_t r,int winner,int distance){try{static_cast<gumbel::Tree*>(p)->mark({q,r},winner,distance);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
}


// Same-game views share position evidence, never sampling state. All graph APIs have one calling owner thread.
extern "C" HX_API void* hxg_view(void* source,const int64_t* history,int count,uint64_t seed){
 try{
  auto& original=*static_cast<gumbel::Tree*>(source);
  if(!original.shared || count<0)throw std::runtime_error("View needs a shared graph and valid history");
  auto view=std::make_unique<gumbel::Tree>(seed,original.state);view->shared=view->graph=true;view->configure(original);
  std::vector<Cell> h;for(int i=0;i<count;++i)h.push_back({history[2*i],history[2*i+1]});view->root_at(h);
  return view.release();
 }catch(const std::exception& e){gumbel::error=e.what();return nullptr;}
}
// Current-root simulations issued, completed, cancelled; pending requests; retired results since construction;
// live views into this game's store. Root counters and credits resume with the view's saved comparison.
extern "C" HX_API void hxg_view_counters(void* p,uint64_t* out){
 auto& t=*static_cast<gumbel::Tree*>(p);
 out[0]=t.issued;out[1]=t.completed;out[2]=t.cancelled;out[3]=t.requests.size();out[4]=t.proof_retired;out[5]=t.state->pins.size();
}
// Direct completed sampling credits of this root search, in hxg_stats action order. Inherited visits are separate.
extern "C" HX_API int hxg_root_credits(void* p,uint64_t* out){
 auto& t=*static_cast<gumbel::Tree*>(p);t.prepare_root();
 if(out)for(size_t i=0;i<t.root_edges.size();++i)out[i]=t.root_edges[i].credits;
 return int(t.root_edges.size());
}

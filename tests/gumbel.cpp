#include "../src/gumbel.cpp"
#include "../src/gumbel_feed.cpp"
#include "../src/gumbel_batch.cpp"
#include <cassert>
#include <iostream>
#include <functional>
#include <set>
#include <thread>
static std::shared_ptr<feeding::Prediction> evaluation(const std::vector<float>& logits){
 auto p=std::make_shared<feeding::Prediction>();p->complete(logits);return p;
}
static std::shared_ptr<const gumbel::Moves> listed(const std::vector<Cell>& cells){
 auto moves=std::make_shared<gumbel::Moves>();for(auto c:cells)moves->add(c.q,c.r,1);return moves;
}
// Expands a node with these legal moves, given in order, and an evaluation that is its value so far; without logits the
// moves are equally likely.
static void expand(gumbel::Node& n,const std::vector<Cell>& moves,std::vector<float> logits={}){
 logits.resize(moves.size());auto p=evaluation(logits);p->mean=n.value;n.expand(listed(moves),p);
}
static std::vector<Cell> row(int count){std::vector<Cell> out;for(int i=0;i<count;++i)out.push_back({i,0});return out;}
// Completes a request with a logit and a value for every legal move, 0 unless given.
static void fulfill(gumbel::Tree& t,int id,const std::function<double(int,Cell)>& logit={},const std::function<double(int)>& value={}){
 const auto& legal=*t.requests.at(id).legal;std::vector<int64_t> cells;std::vector<double> logits,values;
 for(int i=0;i<int(legal.size());++i){const Cell c=gumbel::cell(legal[size_t(i)]);
  cells.push_back(c.q);cells.push_back(c.r);logits.push_back(logit?logit(i,c):0);values.push_back(value?value(i):0);}
 [[maybe_unused]] const int done=hxg_fulfill(&t,id,cells.data(),logits.data(),values.data(),int(logits.size()));assert(done);
}
// The keys of a position on the rules' board.
namespace gumbel {
static std::pair<Key,Key> keys(const Board& board){std::vector<Cell> history;for(const auto& u:board.history)history.push_back(u.c);return keys(history);}
}
// Moves the root to a position and expands it.
static std::shared_ptr<gumbel::Node> visit(gumbel::Tree& t,const std::vector<Cell>& history){
 t.root_at(history);t.begin(1,1);const int id=t.request();assert(id>0);fulfill(t,id);return t.root;
}
int main(){
 // An evaluation names its best moves, the first of equals first.
 {std::mt19937_64 rng(5);
  for(int count:{1,5,31,32,33,97,400})for(int kinds:{2,40,1<<20}){
   std::vector<float> logits;for(int i=0;i<count;++i)logits.push_back(float(int(rng()%uint64_t(kinds)))/float(kinds)*-9);
   std::vector<int> order(static_cast<size_t>(count));std::iota(order.begin(),order.end(),0);std::stable_sort(order.begin(),order.end(),[&](int a,int b){return logits[size_t(a)]>logits[size_t(b)];});
   const auto p=evaluation(logits);assert(p->leaders==std::min(count,16));for(int k=0;k<p->leaders;++k)assert(p->leading[size_t(k)]==order[size_t(k)]);
  }
 }
 // One that knows the logit of the moves out of the network's view says the same in less memory.
 {std::mt19937_64 rng(7);
  for(int count:{1,63,64,65,900})for(int seen:{0,1,2,100}){
   std::vector<float> logits;for(int i=0;i<count;++i)logits.push_back(int(rng()%100)<seen?float(rng()%1000)/100-9:-3.5f);
   const auto plain=evaluation(logits),shared=std::make_shared<feeding::Prediction>();shared->complete(logits,-3.5f);
   for(int i=0;i<count;++i)assert(plain->logit(i)==logits[size_t(i)] && shared->logit(i)==logits[size_t(i)]);
   assert(shared->moves==count && shared->mass==plain->mass && shared->top==plain->top && shared->leading==plain->leading);
   assert(count<900 || seen>2 || 4*shared->bytes()<plain->bytes());
  }
 }
 // The states of a node's actions are numbered by block, and most blocks have none.
 {std::mt19937_64 rng(9);std::pmr::unsynchronized_pool_resource pool;
  for(int count:{1,32,33,700}){gumbel::Slots slots(&pool);std::vector<uint16_t> plain(size_t(count),0);assert(slots.empty());
   for(int k=0;k<60;++k){const int i=int(rng()%uint64_t(count));const auto number=uint16_t(rng()%9);slots.set(i,number,count);plain[size_t(i)]=number;
    for(int j=0;j<count;++j)assert(slots[j]==plain[size_t(j)]);}
  }
 }
 // Continuation identities include coloured stones, placement phase and the
 // network's last-turn inputs. Incremental keys must identify the actual board.
 {Board board;std::vector<Cell> history;std::mt19937_64 rng(31);
  for(int stones=0;stones<96 && board.winner<0;++stones){
   auto legal=board.legal_moves();auto parent=gumbel::keys(board).first;
   for(size_t i=0;i<std::min(size_t(17),legal.size());++i){auto action=legal[i*legal.size()/std::min(size_t(17),legal.size())];
    Board child=board;child.make(action);
    assert(gumbel::Continuations(parent,history)(action)==gumbel::keys(child));
    assert(gumbel::predecessor(gumbel::keys(child).first,history.size()+1,action)==parent);
   }
   auto action=legal[rng()%legal.size()];board.make(action);history.push_back(action);
  }
 }
 // One pass over a history gives every prefix the keys of its replayed board.
 {Board board;std::vector<Cell> history;std::mt19937_64 rng(37);
  for(int stones=0;stones<80 && board.winner<0;++stones){auto legal=board.legal_moves();auto action=legal[rng()%legal.size()];board.make(action);history.push_back(action);}
  auto all=gumbel::prefix_keys(history);assert(all.size()==history.size()+1);Board replay;
  for(size_t k=0;k<=history.size();++k){
   assert(all[k]==gumbel::keys(replay) && all[k]==gumbel::keys(std::vector<Cell>(history.begin(),history.begin()+k)));
   if(k<history.size())replay.make(history[k]);
  }
 }
 // A board moves between any two positions, and stays where it is when a line has an illegal placement.
 {std::mt19937_64 rng(41);gumbel::TreeBoard board;std::vector<std::vector<Cell>> lines{{}};
  for(int game=0;game<24;++game){
   auto history=lines[rng()%lines.size()];history.resize(rng()%(history.size()+1));Board replay;for(auto c:history)replay.make(c);
   for(int stones=0;stones<20 && replay.winner<0;++stones){auto legal=replay.legal_moves();history.push_back(legal[rng()%legal.size()]);replay.make(history.back());}
   assert(board.go(history) && gumbel::keys(board)==gumbel::keys(replay) && board.legal_moves()==replay.legal_moves());
   auto illegal=history;illegal.resize(illegal.size()/2);illegal.push_back({1,1});illegal.push_back({1,1});
   assert(!board.go(illegal) && gumbel::keys(board)==gumbel::keys(replay) && board.history.size()==history.size());
   lines.push_back(history);
  }
 }
 // A tree's board has its stones on a torus as long as they fit. Its rules, threats and legal moves are those of the full
 // board, also when the stones outgrow the torus and when they come back.
 {std::mt19937_64 rng(43);int threats=0,far=0;
  for(int game=0;game<30;++game){Board full;gumbel::TreeBoard plain;
   for(int step=0;step<150 && full.winner<0;++step){
    if(step%9==8)for(int back=int(rng()%6);back-- && full.history.size()>1;){full.undo();plain.undo();}
    // Next to the last stone, so that lines grow, and in most games ever further along one axis.
    auto near=full.legal_moves();if(!full.history.empty()){const Cell last=full.history.back().c;const int drift=game%3;
     std::erase_if(near,[&](Cell c){return std::max({std::abs(c.q-last.q),std::abs(c.r-last.r),std::abs(c.q+c.r-last.q-last.r)})>2 || (drift==1 && c.q<last.q) || (drift==2 && c.r>last.r);});}
    if(near.empty())break;
    const Cell c=near[rng()%near.size()];full.make(c);plain.make(c);
    const auto& box=plain.history.back().box;far+=std::max(box[1]-box[0],box[3]-box[2])>hexo::threat::reach;
    assert(plain.winner==full.winner && plain.player==full.player && plain.remaining==full.remaining && plain.legal_moves()==full.legal_moves());
    for(int side:{0,1})for(int stones:{1,2}){const auto found=full.completions(side,stones);assert(plain.completions(side,stones)==found);threats+=!found.empty();}
    const auto moves=gumbel::shared_moves(plain);const auto legal=full.legal_moves();assert(moves->size()==int(legal.size()));
    for(int i=0;i<moves->size();++i)assert(gumbel::cell((*moves)[i])==legal[size_t(i)] && moves->find(legal[size_t(i)].q,legal[size_t(i)].r)==i);
    for(int k=0;k<8;++k){const Cell x{c.q+int64_t(rng()%23)-11,c.r+int64_t(rng()%23)-11};assert(plain.at(x)==full.at(x) && plain.legal(x)==full.legal(x) && (moves->find(x.q,x.r)>=0)==full.legal(x));}
   }
  }
  assert(threats>100 && far>100);
 }
 // What a position's outcome knows of its moves is the best of what its nodes have proven, whether they share a proof with most
 // moves or have one of their own.
 {std::mt19937_64 rng(47);const auto cells=row(40);int shared=0;
  const auto known=[&](const gumbel::Outcome& o,int i){for(const auto& e:o.edges)if(gumbel::cell(e.action)==cells[size_t(i)])return gumbel::Proof(e);return o.others;};
  for(int game=0;game<200;++game){gumbel::Tree t(3);t.graph=true;const gumbel::Key position{uint64_t(game),1};std::vector<gumbel::Proof> best(cells.size());
   for(int node=0;node<3;++node){gumbel::Node n;n.player=0;n.position=position;n.stones=8;expand(n,cells);
    // A lost position: every move loses, most of them within the same distance.
    const int usual=2+2*int(rng()%4);n.exact_winner=1;n.distance=usual+20;
    for(int i=0;i<n.size();++i){const int distance=rng()%8?usual:2+2*int(rng()%9);const bool bound=rng()%2;n.verdict(i,{1,distance,bound});
     auto& b=best[size_t(i)];gumbel::tighten(1,distance,bound,b.winner,b.distance,b.bound);}
    t.learn(n);
   }
   const auto& o=t.outcomes.at(position);shared+=o.edges.size()<cells.size();
   for(int i=0;i<int(cells.size());++i)assert(known(o,i)==best[size_t(i)]);
   gumbel::Node other;other.player=0;other.position=position;expand(other,cells);t.apply(o,other);
   for(int i=0;i<other.size();++i){const auto& e=other.state(i);assert(e.exact_winner==1 && e.distance==best[size_t(i)].distance && e.bound==best[size_t(i)].bound);}
  }
  assert(shared>100);
 }
 // Discarding a child graph must not discard the second stone of a retained
 // winning turn. Orphan proof records do not keep their own descendants alive.
 {gumbel::Tree t(29);assert(hxg_share(&t,1));t.tactics=true;
  std::vector<Cell> history{{0,0},{0,5},{1,5},{1,0},{2,0},{3,5},{4,5},{3,0},{-1,1},{6,6},{7,7}};
  t.root_at(history);gumbel::Path path;t.capture(path);t.root->expand(path.legal);
  t.classify(path,*t.root);t.learn(*t.root);assert(t.root->exact_winner==0);
  Cell first{-2,0},second{-1,0};auto half=t.board;half.make(first);
  auto key=gumbel::keys(half).first;
  t.record(key,{0,0,1,int(half.history.size()),false,{{second,0,1,false}}});
  auto finished=half;finished.make(second);assert(finished.winner==0);
  gumbel::Key orphan{11,12},orphan_half=gumbel::Continuations(orphan,history)(first).first;
  t.outcomes[orphan]={0,0,2,int(history.size()),false,{{first,0,2,false}}};
  t.outcomes[orphan_half]={0,0,1,int(half.history.size()),false,{{second,0,1,false}}};
  for(uint64_t i=100;i<132;++i)t.outcomes[{i,i+1234}]={};
  t.evict();assert(t.outcomes.contains(key) && !t.outcomes.contains(orphan) && !t.outcomes.contains(orphan_half));
  assert(t.outcomes.size()==2);t.advance(first);t.proof_root();
  assert(t.root->expanded && t.root->exact_winner==0);
  const int edge=t.root->find(second);assert(edge>=0 && t.root->state(edge).eligible && t.root->state(edge).exact_winner==0);
 }
 // A discarded node leaves every index at once, also outside an eviction as when the archive discards it.
 {gumbel::Tree t(29);assert(hxg_share(&t,64));t.root_at({{0,0},{1,0}});t.root_at({});
  const auto [position,context]=gumbel::keys(std::vector<Cell>{{0,0},{1,0}});auto* node=t.state->find(context);
  assert(node && t.state->holds(position) && t.store.size()==2 && t.state->memory->index.size()==5);   // the empty board has no predecessor
  t.discard(t.state->release(*node));
  assert(!t.state->find(context) && !t.state->holds(position) && t.store.size()==1 && t.state->memory->index.size()==2);
 }
 // Stored continuations reconnect through both legal orders of a turn, but
 // rule-position identity alone cannot alias different neural turn inputs.
 {gumbel::Tree t(19);assert(hxg_share(&t,256));
  auto expand=[&](const std::vector<Cell>& h){t.root_at(h);t.begin(1,1);int id=t.request();assert(id>0);
   auto logit=[](int i,Cell){return -double(i)/17;};auto worth=[](int i){return i%2?.7:-.4;};fulfill(t,id,logit,worth);
   const auto legal=t.board.legal_moves();assert(t.root->size()==int(legal.size()));
   double mass=0,value=0;for(int i=0;i<t.root->size();++i){double w=std::exp(logit(i,{}));mass+=w;value+=w*worth(i);}
   // A node keeps its logits in single precision.
   assert(std::abs(t.root->value-value/mass)<1e-6);
   for(int i=0;i<t.root->size();++i)assert(t.root->action(i)==legal[size_t(i)] && t.root->find(legal[size_t(i)])==i && std::abs(t.root->prior(i)-std::exp(logit(i,{}))/mass)<1e-6);
   return t.root;
  };
  auto edge=[](auto& n,Cell action)->const gumbel::EdgeState&{const int i=n->find(action);assert(i>=0);return n->state(i);};
  auto completed=expand({{0,0},{1,0},{2,0}});
  auto first=expand({{0,0},{1,0}});assert(edge(first,{2,0}).child==completed);
  auto reversed=expand({{0,0},{2,0}});assert(edge(reversed,{1,0}).child==completed);
  t.root_at({{0,0},{1,0},{2,0}});t.mark(t.root->action(0),t.root->player,5);
  assert(edge(first,{2,0}).exact_winner==completed->player && edge(reversed,{1,0}).exact_winner==completed->player);
  std::vector<Cell> a{{0,0},{1,0},{2,0},{0,1},{0,2},{1,1},{2,1},{1,2},{2,2}};
  std::vector<Cell> b{{0,0},{1,0},{2,0},{1,2},{2,2},{1,1},{2,1},{0,1},{0,2}};
  auto middle=a;middle.push_back({3,0});auto child=expand(middle);
  auto wrong=expand(b);assert(wrong->position==gumbel::keys(a).first && !edge(wrong,{3,0}).child);
  auto right=expand(a);assert(edge(right,{3,0}).child==child);
  middle.push_back({4,0});auto whole=expand(middle);
  auto other=b;other.push_back({3,0});auto peer=expand(other);
  assert(peer->position==child->position && peer->context!=child->context);
  assert(edge(peer,{4,0}).child==whole && edge(child,{4,0}).child==whole);
 }
 // Round sampling remains explicit while useful work crosses visit layers.
 for(bool shared:{false,true}){gumbel::Tree t(23);if(shared)assert(hxg_share(&t,256));t.advance({0,0});t.begin(128,8);
  fulfill(t,t.request());assert(hxg_round_barrier(&t,1));std::vector<int> first;for(int i=0;i<8;++i){int id=t.request();assert(id>0);first.push_back(id);}
  assert(t.request()==0 && t.round.active==0 && t.started==8 && t.completed==0);
  fulfill(t,first[0]);int next=t.request();assert(next>0 && t.round.active==0 && t.started==9 && t.completed==1);
  // An in-flight refutation may replace its slot, but it never transfers credit.
  int old=t.requests.at(first[1]).edges.front().edge().action;uint64_t credits=t.root_edges[old].credits;
  t.mark(t.root->action(old),1-t.root->player,4);
  int replacement=t.request();assert(replacement>0 && t.round.active==0);
  assert(std::find(t.round.members.begin(),t.round.members.end(),old)==t.round.members.end());
  assert(t.root_edges[old].credits==credits);
  fulfill(t,first[1]);assert(t.root_edges[old].credits==credits+1);
  assert(!t.root->state(old).child->expanded);
  // Cancelling old and replacement reservations releases exactly their slots.
  t.cancel();assert(t.started==t.completed && t.requests.empty());
  for(int c:t.round.counts)assert(c>=0);
  int loops=0;while(!t.done()){
   assert(++loops<256);std::vector<int> pending;
   for(int i=0;i<128;++i){int before=t.round.active;size_t outstanding=t.requests.size();int id=t.request();if(id>0)pending.push_back(id);else if(id==0)break;
    if(t.round.active!=before)assert(outstanding==0);}
   assert(!pending.empty() || t.done());for(auto i=pending.rbegin();i!=pending.rend();++i)fulfill(t,*i);
   for(size_t i=0;i<t.round.counts.size();++i)assert(t.round.counts[i]>=0 && t.round.counts[i]<=t.round.limits[i]);
  }
  uint64_t completed=0;for(auto& e:t.root_edges)completed+=e.credits;assert(completed==128 && t.completed==128 && t.started==128);
  assert(t.requests.empty());for(int i=0;i<t.root->size();++i)assert(t.root->state(i).pending==0);
  std::vector<double> scores(size_t(t.root->size())),values(scores.size());std::vector<int> visits(scores.size());std::vector<int64_t> actions(2*scores.size());
  hxg_stats(&t,actions.data(),visits.data(),values.data(),scores.data());
  for(size_t i=0;i<scores.size();++i)if(std::isfinite(scores[i]))assert(t.root->state(int(i)).eligible && std::find(t.round.members.begin(),t.round.members.end(),int(i))!=t.round.members.end());
 }
 // Changing sampling contracts invalidates old comparison sessions, not graph evidence.
 {gumbel::Tree t(23);assert(hxg_share(&t,96));t.root_at({{0,0}});t.begin(16,4);
  fulfill(t,t.request());int pending=t.request();assert(pending>0);t.cancel();auto original=t.root;
  t.root_at({{0,0},{2,0}});assert(hxg_round_barrier(&t,1));t.root_at({{0,0}});
  assert(t.root==original && t.root->expanded && t.budget==0 && t.started==0);
  t.begin(16,4);assert(t.request()>0);t.cancel();
 }
 // Existing own-turn completions settle before any neural request. Both stones
 // stay legal, the full action list remains present, and no reservation survives.
 for(bool shared:{false,true}){gumbel::Tree t(7);if(shared)assert(hxg_share(&t,16));t.tactics=true;
  std::vector<Cell> h{{0,0},{0,3},{1,3},{1,0},{2,0},{2,3},{3,3},{3,0},{7,4},{4,3},{5,4}};
  for(auto c:h)t.advance(c);t.begin(32,8);assert(t.request()==-1 && t.done());
  assert(t.requests.empty() && !t.root->pending && t.root->exact_winner==0 && t.root->distance==2);
  assert(t.completed==0 && t.issued==0 && t.root->size()==int(t.board.legal_moves().size()));
  for(int stone=0;stone<2;++stone){
   int i=0;while(i<t.root->size() && !t.root->state(i).eligible)++i;
   assert(i<t.root->size() && t.root->state(i).exact_winner==0 && t.board.legal(t.root->action(i)));
   t.advance(t.root->action(i));t.begin(32,8);assert(t.request()<=0 && t.requests.empty());
  }
  assert(t.board.winner==0);
 }
 // An immediate interior win completes one selected simulation and comparison
 // credit. It refutes that move, not the unresolved parent, after the mover flips.
 {gumbel::Tree t(7);assert(hxg_share(&t,16));
  std::vector<Cell> h{{0,0},{0,3},{1,3},{1,0},{2,0},{2,3},{3,3},{3,0},{7,4},{4,3}};
  for(auto c:h)t.advance(c);t.begin(1,1);int id=t.request();assert(id>0);
  fulfill(t,id,[](int,Cell c){return c==Cell{5,4}?100.:-100.;});t.tactics=true;
  assert(t.request()==-1 && t.done() && t.completed==1 && t.issued==1 && t.requests.empty());
  const int won=t.root->find({5,4});assert(won>=0);const auto& e=t.root->state(won);
  assert(e.visits==1 && e.pending==0 && e.exact_winner==0 && e.distance==3 && e.child->distance==2);
  assert(t.root_edges[size_t(won)].credits==1 && t.root->exact_winner<0);
 }
 // A shared proof gives the legal moves of dormant peer contexts their verdicts.
 // In a full archive that growth must be trimmed at delivery, without losing the exact outcome.
 for(bool leaf_proof:{false,true}){gumbel::Tree t(7);assert(hxg_share(&t,1));assert(hxg_archive(&t,65536));
  std::vector<Cell> original{{0,0},{1,1},{2,1},{2,0},{0,3},{0,2},{1,2},{-1,2},{3,1},{-1,0},{0,-1}};
  auto first=visit(t,original);auto second_history=original;
  std::swap(second_history[5],second_history[9]);std::swap(second_history[6],second_history[10]);
  auto second=visit(t,second_history);auto third_history=original;
  std::swap(third_history[1],third_history[9]);std::swap(third_history[2],third_history[10]);
  auto peer=visit(t,third_history);t.evict();
  int request=0;
  if(leaf_proof){third_history=original;std::swap(third_history[5],third_history[9]);
   t.root_at(third_history);t.begin(1,1);request=t.request();assert(request>0);peer=t.root;}
  assert(first->dormant && second->dormant);
  auto& archive=*t.state->archive;archive.limit=archive.total_bytes();auto discarded=archive.discarded;
  int winner=leaf_proof?peer->player:1-peer->player;
  if(leaf_proof){std::vector<int64_t> history;for(auto c:third_history){history.push_back(c.q);history.push_back(c.r);}
   const auto& legal=*t.requests.at(request).legal;int64_t moves[4]{legal[0].q,legal[0].r,legal[1].q,legal[1].r};
   assert(hxg_prove(&t,request,history.data(),int(third_history.size()),peer->player,peer->remaining,moves,2,2));
  }else assert(hxg_prove_loss(&t,winner,7));
  assert(!archive.dirty && archive.total_bytes()<=archive.limit && archive.discarded>discarded);
  int64_t counts[10];assert(hxg_archive_stats(&t,counts) && counts[1]<=counts[2]);
  t.root_at(original);assert(t.root->exact_winner==winner);
 }
 // A long active history must not consume an empty dormant archive's byte
 // allowance. Consecutive cells alternate colours in pairs and cannot win.
 {gumbel::Archive archive(65536);std::shared_ptr<const gumbel::HistoryLink> history;
  for(int i=0;i<4096;++i)history=std::make_shared<gumbel::HistoryLink>(history,Cell{i,0});
  archive.set_focus(history);assert(archive.focus_stones()==4096 && archive.total_bytes()<=archive.limit);
  archive.focus.reset();while(history){auto before=history->before;history.reset();history=std::move(before);}
 }
 // Dormant descendants survive a cut ancestor. Proofs propagate through
 // retained links, and beginning a descendant comparison promotes/pins its
 // lineage so another view cannot free a raw backup pointer.
 {gumbel::Tree t(7);assert(hxg_share(&t,1));assert(hxg_archive(&t,65536));
  auto a=visit(t,{{0,0}}),b=visit(t,{{0,0},{1,0}}),c=visit(t,{{0,0},{1,0},{2,0}});
  t.root_at({{0,0}});assert(b->dormant && c->dormant);
  {gumbel::Tree view(11,t.state);view.shared=view.graph=true;view.root_at({{0,0},{1,0},{2,0}});view.begin(4,2);
   assert(!b->dormant && t.state->pinned(b.get()));t.evict();t.trim_archive();
   assert(t.state->find(b->context)==b.get() && t.state->pinned(b.get()));
  }
  t.evict();assert(b->dormant && c->dormant);
  c->exact_winner=1;c->distance=3;t.learn(*c);t.revise(*c);
  assert(b->exact_winner==1 && a->exact_winner==1);
  auto& archive=*t.state->archive;
  auto cut=archive.remove(archive.contexts.at(b->context));t.discard(cut);cut.reset();b.reset();
  assert(archive.contexts.contains(c->context));
  t.root_at({{0,0},{1,0},{2,0}});assert(t.root==c && !c->dormant && c->exact_winner==1);
  assert(c->size()==int(t.board.legal_moves().size()));
  assert(archive.total_bytes()<=archive.limit);
 }
 // Only opposite colours prevent forward reconvergence. Test both directions,
 // including a conflict after a missing focus cell, new archive insertions,
 // safe deferral for pending/pinned nodes, and independently retained facts.
 for(bool forward:{false,true})for(bool opposite:{false,true}){
  gumbel::Tree t(7);assert(hxg_share(&t,1));assert(hxg_archive(&t,65536));assert(hxg_archive_forward(&t,forward));
  auto a=visit(t,{{0,0}}),b=visit(t,{{0,0},{1,0},{2,0}}),c=visit(t,{{0,0},{1,0},{2,0},{3,0}});
  t.root_at({{0,0}});auto& archive=*t.state->archive;assert(b->dormant && c->dormant && archive.total_bytes()<archive.limit);
  c->exact_winner=1;c->distance=5;t.learn(*c);auto position=c->position;
  if(opposite)t.root_at({{0,0},{4,0},{5,0},{1,0}});else t.root_at({{0,0},{3,0}});
  assert(archive.contexts.contains(c->context)==!forward);
  assert(archive.contexts.contains(b->context)==!(forward && opposite));
  assert(t.outcomes.at(position).winner==1);
  if(forward && !opposite){b->pending=true; // A late waiter must not lose its node.
   t.root_at({{0,0},{4,0},{5,0},{1,0}});assert(archive.contexts.contains(b->context));
   b->pending=false;t.trim_archive();assert(!archive.contexts.contains(b->context));
  }
  assert(archive.total_bytes()<=archive.limit);
 }
 {gumbel::Tree t(7);assert(hxg_share(&t,1));assert(hxg_archive(&t,65536));assert(hxg_archive_forward(&t,1));
  visit(t,{{0,0}});auto b=visit(t,{{0,0},{1,0},{2,0}});t.root_at({{0,0}});assert(b->dormant);
  {gumbel::Tree view(11,t.state);view.shared=view.graph=true;view.root_at({{0,0},{1,0},{2,0}});view.begin(4,2);int request=view.request();assert(request>0);
   auto before=t.state->archive->focus;assert(!hxg_archive_forward(&view,0));assert(t.state->archive->forward);
   t.root_at({{0,0},{4,0},{5,0},{1,0}});assert(t.state->pinned(b.get()) && view.requests.contains(request));
   view.cancel();assert(view.requests.empty());assert(t.state->archive->focus!=before);
  }
  visit(t,{{0,0},{4,0},{5,0},{1,0}});t.evict();t.trim_archive();assert(!t.state->archive->contexts.contains(b->context));
  // New conflicts arriving from the active store are discarded on insertion.
  assert(!t.state->find(b->context) && !b->dormant);
 }
 // Sparse selection maximizes the complete legal stable-softmax score. Cold
 // mass remains available after dominant priors are refuted, including weights
 // that underflowed at expansion. Pending children still contribute mass but
 // cannot be selected; shared child evidence changes Q without a new edge visit.
 for(bool graph:{false,true})for(double gap:{-2.,-710.,-744.,-1000.})for(double floor:{0.,.1}){
  gumbel::Tree t(0);t.graph=graph;t.range_floor=floor;gumbel::Node n;n.player=0;n.value=.3;
  std::vector<float> logits;for(int i=0;i<97;++i)logits.push_back(i?float(gap+(i*17%23)*.01):0.f);expand(n,row(97),logits);
  auto played=[&](int i,int visits,double sum){auto& e=n.work(i);e.visits=visits;e.sum=sum;};
  played(1,7,-.7);n.verdict(2,{1,-1,false,false});
  auto shared=std::make_shared<gumbel::Node>(),waiting=std::make_shared<gumbel::Node>();shared->player=1;shared->n=11;shared->q=.6;waiting->pending=true;
  if(graph)t.attach(n,4,shared);
  t.attach(n,5,waiting);n.work(5).pending=3;
  played(10,100,70);n.verdict(31,{-1,-1,false,false});n.work(32).pending=2;
  for(int stage=0;stage<5;++stage){
   if(stage==1)n.verdict(0,{1,-1,false,false});
   if(stage==2){played(64,2,-1.);n.work(65).pending=1;}
   if(stage==3){t.await(*waiting,false);n.work(5).pending=0;if(graph){shared->value=-.8;t.stale(*shared);}}
   if(stage==4)played(10,10000,-9999.);
   if(graph)t.current(n);
   auto full=t.transformed(n);auto sparse=t.selection_q(n);
   for(int i=0;i<int(full.size());++i)assert(std::abs(full[i]-sparse[i])<=1e-12*std::max(1.,std::abs(full[i])));
   double maximum=-std::numeric_limits<double>::infinity(),mass=0;int visits=0;
   for(int i=0;i<int(full.size());++i){const auto& e=n.state(i);visits+=e.visits+e.pending;if(e.eligible)maximum=std::max(maximum,full[i]+n.logit(i));}
   for(int i=0;i<int(full.size());++i)if(n.state(i).eligible)mass+=std::exp(full[i]+n.logit(i)-maximum);
   // The improved policy's value from the listed actions and the cold ones' summary is that over every legal move, also for
   // a visit scale and a range floor of its own.
   for(auto [count,least]:{std::pair{-1.,-1.},{40.,.5}}){
    int most=0;const auto q=t.completed_q(n,most);double low=2,high=-2,top=-std::numeric_limits<double>::infinity(),weight=0,value=0;
    for(int i=0;i<97;++i)if(n.state(i).eligible){low=std::min(low,q[i]);high=std::max(high,q[i]);}
    auto score=[&](int i){return (q[i]-low)/std::max(least<0?std::max(floor,1e-8):least,high-low)*(50+(count<0?most:count))*.1+n.logit(i);};
    for(int i=0;i<97;++i)if(n.state(i).eligible)top=std::max(top,score(i));
    for(int i=0;i<97;++i)if(n.state(i).eligible){const double w=std::exp(score(i)-top);weight+=w;value+=w*q[i];}
    assert(std::abs(t.policy_value(n,t.selection_q(n,count,least))-value/weight)<=1e-6);
   }
   std::vector<double> scores(full.size(),-std::numeric_limits<double>::infinity());double best=-std::numeric_limits<double>::infinity();
   for(int i=0;i<int(full.size());++i){const auto& e=n.state(i);if(!e.eligible || (e.child && e.child->pending))continue;scores[i]=std::exp(full[i]+n.logit(i)-maximum)/mass-double(e.visits+e.pending)/(1+visits);best=std::max(best,scores[i]);}
   int chosen=t.select_improved(n,sparse).action;assert(chosen>=0 && std::isfinite(scores[chosen]) && best-scores[chosen]<=1e-6);   // the cold mass is summed in single precision
   for(double urgency:{0.,.7}){
    t.puct=1.5;t.urgency=urgency;double seen=0,total=n.value;int backed=1;visits=1;best=-std::numeric_limits<double>::infinity();
    for(int i=0;i<int(full.size());++i){const auto& e=n.state(i);const int k=e.visits+e.pending;visits+=k;if(k && e.eligible)seen+=n.prior(i);
     if(e.eligible){total+=e.visits*t.value(n,e);backed+=e.visits;}}
    if(graph)t.refresh(n);
    auto worth=[&](int i){const auto& e=n.state(i);if(!e.eligible || (e.child && e.child->pending))return -std::numeric_limits<double>::infinity();
     return (t.known(e)?t.value(n,e):total/backed-urgency*std::sqrt(seen))+1.5*n.prior(i)*std::sqrt(double(visits))/(1+e.visits+e.pending);};
    for(int i=0;i<int(full.size());++i)best=std::max(best,worth(i));
    chosen=t.select_interior(n).action;assert(chosen>=0 && std::abs(best-worth(chosen))<=1e-9);
   }
   t.puct=0;
   assert(n.cold_best>=0 && n.state(n.cold_best).cold() && n.cold_mass>=1 && std::isfinite(n.cold_mass));
   int cold=0;for(int i=0;i<97;++i)cold+=n.state(i).cold();assert(cold==n.cold_edges);
  }
 }
 // Exhaust all player-transition patterns up to four edges and terminal values.
 for(int depth=1;depth<=4;++depth)for(int mask=0;mask<(1<<(depth+1));++mask)for(double value:{-1.,-.25,0.,.75,1.}){
  gumbel::Tree tree(0);std::vector<gumbel::Node> nodes(depth+1);gumbel::Path path;
  for(int i=0;i<=depth;++i)nodes[i].player=(mask>>i)&1;
  path.leaf=&nodes.back();for(int i=0;i<depth;++i){expand(nodes[i],row(1));nodes[i].work(0).pending=1;path.edges.emplace_back(&nodes[i],0);}
  tree.backup(path,value);
  for(int i=0;i<depth;++i){const auto& e=nodes[i].state(0);assert(e.visits==1 && e.pending==0);assert(e.sum==(nodes[i].player==nodes.back().player?value:-value));}
 }
 // Independently enumerate partial binary proof trees. A numerical +-1 is deliberately used for every
 // UNKNOWN leaf; it must never supply a proof. Include consecutive placements by the same player and
 // late, outstanding backups after an ancestor has already become exact.
 for(int depth=1;depth<=3;++depth)for(int players=0;players<(1<<(depth+1));++players){
  int leaves=1<<depth,states=1;for(int i=0;i<leaves;++i)states*=3;
  const auto moves=listed(row(2));
  for(int assignment=0;assignment<states;++assignment){
   gumbel::Tree t(0);std::vector<gumbel::Node*> level{t.root.get()};std::vector<std::vector<gumbel::Parent>> paths(1);
   for(int d=0;d<depth;++d){std::vector<gumbel::Node*> next;std::vector<std::vector<gumbel::Parent>> next_paths;
    for(int i=0;i<int(level.size());++i){auto* node=level[i];node->player=(players>>d)&1;node->expand(moves);
     for(int j=0;j<2;++j){auto child=std::make_shared<gumbel::Node>(node->memory);next.push_back(child.get());auto p=paths[i];p.push_back({node,t.attach(*node,j,child)});next_paths.push_back(std::move(p));}
    }level=std::move(next);paths=std::move(next_paths);
   }
   std::vector<int> observed(leaves,-1);int encoded=assignment;
   // (winner, distance): the shortest win at the winner's choice, the longest resistance at the loser's.
   std::function<std::pair<int,int>(int,int)> expected=[&](int d,int offset)->std::pair<int,int>{
    if(d==depth)return {observed[offset],observed[offset]<0?-1:offset%3};int player=(players>>d)&1;
    auto a=expected(d+1,offset),b=expected(d+1,offset+(1<<(depth-d-1)));
    if(a.first==player || b.first==player)return {player,1+std::min(a.first==player?a.second:1<<20,b.first==player?b.second:1<<20)};
    if(a.first==1-player && b.first==1-player)return {1-player,1+std::max(a.second,b.second)};
    return {-1,-1};
   };
   for(int i=0;i<leaves;++i){int verdict=encoded%3-1;encoded/=3;observed[i]=verdict;level[i]->player=(players>>depth)&1;level[i]->exact_winner=verdict;level[i]->distance=verdict<0?-1:i%3;
    gumbel::Path p;p.leaf=level[i];p.edges=paths[i];for(const auto& way:p.edges)++way.edge().pending;
    t.backup(p,i%2?1:-1);auto want=expected(0,0);assert(t.root->exact_winner==want.first);if(want.first>=0)assert(t.root->distance==want.second);
    for(const auto& way:p.edges){const auto& e=way.edge();assert(e.pending==0);assert(e.exact_winner==e.child->exact_winner);if(e.exact_winner>=0)assert(e.sum==(e.exact_winner==way.node->player?e.visits:-e.visits));}
   }
  }
 }
 // Neither an empty nor an unexpanded action list can certify a loss.
 {gumbel::Tree t(0);gumbel::Node node;node.player=0;t.settle(node);assert(node.exact_winner==-1);expand(node,row(1));node.verdict(0,{1,1});node.expanded=false;t.settle(node);assert(node.exact_winner==-1);}
 // A lost node keeps every loss that may resist longest. With tactics a bounded loss outlasts every one-turn loss
 // (at least remaining + 5 placements); without tactics a bound may hide a faster loss, so it only drops losses
 // that are certainly shorter.
 for(bool tactics:{true,false}){gumbel::Tree t(0);t.tactics=tactics;gumbel::Node n;n.player=0;n.remaining=1;expand(n,row(4));
  int d[]={3,2,20,7};bool b[]={false,false,true,true};for(int i=0;i<4;++i)n.verdict(i,{1,d[i],b[i]});
  t.settle(n);assert(n.exact_winner==1 && n.distance==20 && n.bound);
  assert(n.state(0).eligible==!tactics && !n.state(1).eligible && n.state(2).eligible && n.state(3).eligible);}
 // A won node's distance is exact when an exact edge attains it and no bounded win could be faster.
 for(int slow:{20,4}){gumbel::Tree t(0);t.tactics=true;gumbel::Node n;n.player=0;n.remaining=1;expand(n,row(2));
  int d[]={2,slow};bool b[]={false,true};
  for(int i=0;i<2;++i)n.verdict(i,{0,d[i],b[i]});
  t.settle(n);assert(n.exact_winner==0 && n.distance==2 && !n.bound && n.state(0).eligible && !n.state(1).eligible);}
 {gumbel::Tree t(0);t.tactics=true;gumbel::Node n;n.player=0;n.remaining=1;expand(n,row(2));
  int d[]={9,20};bool b[]={false,true};
  for(int i=0;i<2;++i)n.verdict(i,{0,d[i],b[i]});
  t.settle(n);assert(n.distance==9 && n.bound);}
 // Graph search: both orders of each turn meet in one node; another turn partition of the same stones is another
 // context but inherits the proven outcome of the position.
 {gumbel::Tree t(0);t.graph=true;
  auto play=[&](std::vector<Cell> moves){t.board=gumbel::TreeBoard{};for(auto c:moves)t.board.make(c);return t.child_here(gumbel::keys(t.board));};
  auto first=play({{0,0},{1,0},{2,0},{0,1},{0,2},{3,0},{4,0}});
  auto live=play({{0,0},{1,0},{3,0},{0,1},{0,2},{2,0},{4,0}});
  first->exact_winner=1;first->distance=3;t.learn(*first);
  assert(live!=first && live->exact_winner==1 && live->distance==3);   // an existing context learns it too
  assert(play({{0,0},{2,0},{1,0},{0,2},{0,1},{4,0},{3,0}})==first);
  auto other=play({{0,0},{3,0},{4,0},{0,1},{0,2},{1,0},{2,0}});
  assert(other!=first && other->exact_winner==1 && other->distance==3);}
 // A shared outcome installs its witness on an expanded node of the position, and an exact distance refines a
 // same-distance bound on an unexpanded one.
 {gumbel::Tree t(0);t.graph=true;gumbel::Node n;n.player=0;expand(n,{{0,1},{1,1}});
  gumbel::Outcome won{0,0,5,3,true,{{{1,1},0,5,true}}};
  assert(t.apply(won,n) && n.exact_winner==0 && n.distance==5 && !n.state(0).eligible && n.state(1).eligible);
  gumbel::Node u;u.player=1;u.exact_winner=0;u.distance=4;u.bound=true;
  assert(t.apply(gumbel::Outcome{1,0,4,3,false},u) && !u.bound && !t.apply(gumbel::Outcome{1,0,6,3,false},u));}
 // Advancing into another context of a position proven won with a witness keeps the verdict; the root still expands
 // on the first request, which installs the witness as its only eligible move.
 {gumbel::Tree u(0);u.graph=true;
  for(auto c:std::vector<Cell>{{0,0},{1,0},{3,0},{0,1},{0,2},{4,0}})u.advance(c);
  u.board.make({2,0});auto position=gumbel::keys(u.board).first;u.board.undo();
  u.outcomes[position]=gumbel::Outcome{0,0,3,7,true,{{{5,0},0,3,true}}};u.advance({2,0});
  assert(!u.root->expanded && u.root->exact_winner==0);
  u.begin(8,4);int id=u.request();assert(id>0 && u.requests.at(id).edges.empty());
  fulfill(u,id);assert(u.done() && u.root->exact_winner==0);
  for(int i=0;i<u.root->size();++i)assert(u.root->state(i).eligible==(u.root->action(i)==Cell{5,0}));}
 // A second equally short win proven in one expanded context reaches an expanded peer, though the outcome is unchanged.
 {gumbel::Tree t(0);t.graph=true;
  auto make=[&](std::vector<Cell> moves){t.board=gumbel::TreeBoard{};for(auto c:moves)t.board.make(c);auto n=t.child_here(gumbel::keys(t.board));expand(*n,{{9,0},{9,1},{9,2}});return n;};
  auto one=make({{0,0},{1,0},{2,0},{0,1},{0,2},{3,0},{4,0}}),two=make({{0,0},{1,0},{3,0},{0,1},{0,2},{2,0},{4,0}});
  for(int i:{0,1}){one->verdict(i,{0,2});t.settle(*one);t.learn(*one);}
  assert(two->exact_winner==0 && two->state(0).eligible && two->state(1).eligible && !two->state(2).eligible);}
 // A two-stone certificate whose witness context already has a node gives that node the second stone.
 {gumbel::Tree t(0);t.graph=true;t.root->position=gumbel::keys(t.board).first;
  for(auto c:std::vector<Cell>{{0,0},{1,0},{2,0}})t.advance(c);
  t.board.make({3,3});auto existing=t.child_here(gumbel::keys(t.board));t.board.undo();
  t.begin(4,2);int id=t.request();auto h=t.requests.at(id).history;std::vector<int64_t> hist;for(auto c:h){hist.push_back(c.q);hist.push_back(c.r);}
  int64_t moves[]={3,3,3,4};t.prove(id,hist.data(),int(h.size()),0,2,moves,2,2);
  assert(t.root->state(t.root->find({3,3})).child==existing && existing->exact_winner==0 && existing->distance==5 && existing->bound);
  // Playing the first stone keeps the verdict, and the first request expands the root with the second stone.
  t.advance({3,3});assert(t.root==existing && t.root->exact_winner==0);
  t.begin(4,2);fulfill(t,t.request());
  for(int i=0;i<t.root->size();++i)assert(t.root->state(i).eligible==(t.root->action(i)==Cell{3,4}));}
 // Expanding another context of a proven loss takes a live peer's exact resistances, not only the shared bound.
 {gumbel::Tree t(0);t.graph=true;
  for(auto c:std::vector<Cell>{{0,0},{1,0},{2,0},{0,1},{0,2},{3,0}})t.advance(c);
  t.board.make({4,0});auto peer=t.child_here(gumbel::keys(t.board));auto legal=t.board.legal_moves();t.board.undo();
  expand(*peer,legal);peer->remaining=2;for(int i=0;i<peer->size();++i)peer->verdict(i,{1,i==0?9:3});
  t.settle(*peer);t.learn(*peer);assert(peer->exact_winner==1 && peer->distance==9 && !peer->bound);
  // With the peer alive, and after it is gone (the shared outcome keeps the per-move resistances).
  for(bool alive:{true,false}){
   gumbel::Tree u(0,alive?t.state:std::make_shared<gumbel::GameStore>());u.graph=true;if(!alive)u.outcomes=t.outcomes;
   for(auto c:std::vector<Cell>{{0,0},{1,0},{3,0},{0,1},{0,2},{2,0},{4,0}})u.advance(c);
   assert(u.root->exact_winner==1 && !u.root->expanded);
   u.begin(4,2);fulfill(u,u.request());
   assert(u.root->distance==9 && !u.root->bound && u.root->state(0).eligible && !u.root->state(1).eligible);
  }}
 // A longer proof from a shared child never loosens a tighter proof already on an incoming edge.
 {gumbel::Tree t(0);t.graph=true;auto p=std::make_shared<gumbel::Node>(),c=std::make_shared<gumbel::Node>();
  p->player=0;c->player=1;c->expanded=true;expand(*p,row(1));t.attach(*p,0,c);p->verdict(0,{0,3,true});
  c->exact_winner=0;c->distance=9;t.propagate(*c,nullptr);
  assert(p->state(0).distance==3 && p->state(0).bound);}
 // MCGS backup: a node's value is recomputed from its edges' visits and its children's current values; a playout
 // reusing a transposed child's value leaves that child unchanged.
 {gumbel::Tree t(0);t.graph=true;gumbel::Node r;r.player=0;r.value=.2;expand(r,row(2));
  auto child=std::make_shared<gumbel::Node>();child->player=1;child->expanded=true;child->n=3;child->q=.5;
  for(int i=0;i<2;++i)t.attach(r,i,child);
  gumbel::Path p;p.leaf=child.get();p.edges={{&r,0}};++r.work(0).pending;t.backup(p,.5,false);t.renew(r);
  assert(r.state(0).visits==1 && std::abs(r.q-(.2-.5)/2)<1e-12 && child->n==3 && r.n==1);
  assert(std::abs(t.value(r,r.state(1))+.5)<1e-12);}
 // A backup through one parent of a shared child also brings the child's other parents up to date, verdicts included.
 {gumbel::Tree t(0);t.graph=true;
  auto r=std::make_shared<gumbel::Node>(),a=std::make_shared<gumbel::Node>(),b=std::make_shared<gumbel::Node>(),c=std::make_shared<gumbel::Node>();
  r->player=0;a->player=b->player=1;c->player=0;c->expanded=true;c->n=1;c->q=.2;
  expand(*r,row(2));t.attach(*r,0,a);t.attach(*r,1,b);
  for(auto x:{a,b}){expand(*x,row(1));t.attach(*x,0,c);x->work(0).visits=1;t.renew(*x);}
  assert(std::abs(b->q+.1)<1e-12);
  c->exact_winner=0;c->distance=1;
  gumbel::Path p;p.leaf=c.get();p.edges={{r.get(),0},{a.get(),0}};for(const auto& way:p.edges)++way.edge().pending;t.backup(p,1);t.renew(*r);
  // b's only edge leads to the proven win for player 0, so b is proven lost like a.
  assert(c->q==1 && a->q==-1 && b->q==-1 && b->exact_winner==0 && b->state(0).exact_winner==0 && b->state(0).distance==2);}
 // A rarely selected legal edge keeps its weight after eviction, restarts when
 // its retained summary is absent, and receives proofs after reattachment.
 {gumbel::Tree t(3);t.graph=true;t.board.make({0,0});auto p=t.root;p->player=t.board.player;p->value=.25;
  expand(*p,t.board.legal_moves());const int last=p->size()-1;
  auto child=std::make_shared<gumbel::Node>(p->memory);child->player=p->player;child->n=3;child->q=.5;
  const int place=t.attach(*p,last,child);auto& edge=p->work(last);edge.visits=2;edge.sum=1;t.renew(*p);
  assert(std::abs(p->q-1.25/3)<1e-12);
  t.discard(child);t.renew(*p);assert(!edge.child && std::abs(p->q-1.25/3)<1e-12);
  child=std::make_shared<gumbel::Node>(p->memory);child->player=p->player;t.attach(*p,last,child);t.renew(*p);
  assert(edge.visits==0 && edge.sum==0 && p->q==.25);
  gumbel::Path path;path.leaf=child.get();path.edges={{p.get(),place}};edge.pending=1;child->value=.8;t.backup(path,child->value);t.renew(*p);
  assert(edge.visits==1 && edge.pending==0 && std::abs(p->q-.525)<1e-12);
  child->exact_winner=1-p->player;child->distance=3;t.propagate(*child,nullptr);
  assert(edge.exact_winner==child->exact_winner && edge.distance==4 && !edge.eligible && p->exact_winner==-1);
  // One touched losing edge cannot exhaust the untouched legal replies.
  for(int i=0;i<=last;++i)assert(p->state(i).eligible==(i!=last));
  for(int i=0;i<last;++i)p->verdict(i,{child->exact_winner,2});
  t.settle(*p);assert(p->exact_winner==child->exact_winner && p->distance==4);
 }
 // The search asks for no evaluation where the mover has one reply or none to the opponent's threats: it plays the reply
 // and judges what follows, so the position passed through counts for nothing itself. A root is always evaluated, also
 // one that an earlier search passed through.
 for(int mode:{0,1,2}){   // a tree, a graph, a shared graph that evicts
  gumbel::Tree t(5);t.tactics=true;if(mode==1)assert(hxg_graph(&t,1));if(mode==2)assert(hxg_share(&t,24));
  for(auto c:std::vector<Cell>{{0,0},{0,5},{5,-5},{1,0},{2,0},{-5,5},{0,-5}})t.advance(c);
  auto cornered=[](Board board){   // fewer than two of the mover's replies leave the opponent no win next turn
   const int opponent=1-board.player;const auto threats=board.completions(opponent);if(threats.empty())return false;
   std::set<std::pair<Cell,Cell>> replies;const bool pair=board.remaining==2;
   for(Cell a:threats[0]){board.make(a);
    if(!pair){if(board.completions(opponent).empty())replies.insert({a,a});}
    else for(Cell b:board.legal_moves()){board.make(b);if(board.completions(opponent).empty())replies.insert(std::minmax(a,b));board.undo();}
    board.undo();}
   return replies.size()<2;
  };
  auto play=[&]{
   while(!t.done()){
    const int id=t.request();if(id<=0)continue;
    const auto& path=t.requests.at(id);Board board;for(auto c:path.history)board.make(c);
    if(!path.edges.empty())assert(board.completions(board.player,board.remaining).empty() && !cornered(board));
    const double value=board.player==0?.5:-.5;
    fulfill(t,id,[](int,Cell c){return c.r==0 && std::abs(c.q)<8?4.:0.;},[&](int){return value;});
   }};
  t.begin(200,8);play();
  std::vector<Cell> passed,line;std::set<const gumbel::Node*> seen;
  std::function<void(const gumbel::Node&)> walk=[&](const gumbel::Node& node){
   if(!node.expanded || node.exact_winner>=0 || !seen.insert(&node).second)return;
   if(mode)assert(!node.dirty && std::abs(std::abs(node.q)-.5)<1e-9);
   if(node.blind){assert(&node!=t.root.get() && !node.prediction);passed=line;}
   for(const auto& e:node.states)if(e.child){line.push_back(node.action(e.action));walk(*e.child);line.pop_back();}
  };
  if(mode)t.renew(*t.root);
  walk(*t.root);assert(!passed.empty());
  for(auto c:passed)t.advance(c);
  assert(t.root->blind);t.begin(16,2);const int id=t.request();
  assert(id>0 && t.requests.at(id).edges.empty() && t.request()==0);
  fulfill(t,id);assert(!t.root->blind && t.root->prediction);play();assert(t.completed==16 || t.root->exact_winner>=0);
 }
 {gumbel::Tree t(5);t.tactics=true;   // two open fours leave no reply
  for(auto c:std::vector<Cell>{{0,0},{3,4},{5,-3},{1,0},{2,0},{-4,6},{-5,3},{0,1},{0,2},{4,-6},{-3,-4},{3,0}})t.advance(c);
  t.begin(4,1);fulfill(t,t.request(),[](int,Cell c){return c==Cell{0,3}?9.:0.;});
  assert(t.request()==-1 && t.requests.empty() && t.root->exact_winner==0 && t.root->distance==5);}
 // A board wider than the network's largest crop is judged by the position before it: the search asks for no evaluation
 // there and goes on.
 for(int mode:{0,1,2}){gumbel::Tree t(5);if(mode==1)assert(hxg_graph(&t,1));if(mode==2)assert(hxg_share(&t,24));
  for(int k=0;k<31;++k)t.advance({8*k,0});
  t.begin(64,4);int asked=0;
  while(!t.done()){const int id=t.request();if(id<=0)continue;
   ++asked;assert(gumbel::crop(t.requests.at(id)));const double value=t.requests.at(id).player==t.root->player?.5:-.5;
   fulfill(t,id,[](int,Cell c){return c==Cell{248,0}?9.:0.;},[&](int){return value;});}
  const int widest=t.root->find({248,0});assert(widest>=0 && t.completed==64 && asked<64);
  if(mode)t.current(*t.root);
  const auto& e=t.root->state(widest);assert(e.visits>1 && !e.child->expanded && std::abs(t.value(*t.root,e)-.5)<1e-9);
 }
 gumbel::Tree tree(1);tree.advance({0,0});tree.begin(16,4);
 assert(tree.sequence==std::vector<int>({0,0,0,0,1,1,1,1,2,2,3,3,4,4,5,5}));
 gumbel::Node n;n.value=.2;expand(n,row(3));n.work(0).visits=2;n.work(0).sum=1;
 auto q=tree.transformed(n);assert(std::abs(q[0]-5.2)<1e-10 && q[1]==0 && q[2]==0);
 // A proven loss (ineligible, Q -1 with more visits) sets neither the range, the mixed value nor the visit scale.
 {gumbel::Node m;m.value=.2;m.player=0;expand(m,row(3));
  for(int i=0;i<3;++i){auto& e=m.work(i);e.visits=i<2?2:9;e.sum=i==0?1.:-1.;}
  m.verdict(2,{1,-1,false,false});
  auto r=tree.transformed(m);assert(std::abs(r[0]-5.2)<1e-10 && std::abs(r[1])<1e-12);}
 // The search's own exp and log follow the library's over the ranges it uses.
 {std::mt19937_64 rng(3);std::uniform_real_distribution<float> power(-80,80);
  for(int i=0;i<20000;++i){const float x=power(rng),y=std::exp(x);
   const auto e=fastmath::exp(fastmath::Floats{x,x/9,0,-x/90}),l=fastmath::log(fastmath::Floats{y,1+x/1e6f,1,1-std::ldexp(1.f,-24)});
   assert(std::abs(e[0]/y-1)<1e-5 && std::abs(e[1]/std::exp(x/9)-1)<1e-6 && e[2]==1);
   assert(std::abs(l[0]-std::log(y))<=2e-7*std::max(1.f,std::abs(x)) && std::abs(l[1]-std::log1p(double(1+x/1e6f)-1))<1e-11+2e-7*std::abs(x/1e6) && l[2]==0 && l[3]<0);}}
 // The root's Gumbel noise: its mean, its variance and its tails, drawn anew for every search.
 {gumbel::Tree t(11);t.gumbel_scale=2;t.root_edges.assign(200001,{});t.draw_gumbels();
  double mean=0,square=0;int below=0,above=0;for(const auto& e:t.root_edges){const double x=e.gumbel/2;mean+=x;square+=x*x;below+=x<0;above+=x>4;}
  const double n=double(t.root_edges.size());mean/=n;
  assert(std::abs(mean-.5772)<.012 && std::abs(square/n-mean*mean-1.6449)<.04 && std::abs(below/n-.3679)<.005 && std::abs(above/n-.01815)<.0015);
  const auto first=t.root_edges;t.draw_gumbels();int same=0;for(size_t i=0;i<first.size();++i)same+=first[i].gumbel==t.root_edges[i].gumbel;assert(same<100);}
 // Final selection excludes eliminated actions despite a larger stale score.
 tree.root->value=0;expand(*tree.root,{{0,1},{1,1}},{100,0});
 tree.prepare_root();tree.root_edges[0].epoch=1;tree.root_edges[1].epoch=4;
 int64_t actions[4];int visits[2];double values[2],scores[2];
 hxg_stats(&tree,actions,visits,values,scores);
 assert(!std::isfinite(scores[0]) && std::isfinite(scores[1]));
 // Reused estimates must not change the initial policy Gumbel sample.
 tree.root->prediction=evaluation({1,0});
 for(int i=0;i<2;++i){auto& e=tree.root->work(i);e.visits=10000;e.sum=i?10000:-10000;tree.root_edges[size_t(i)].gumbel=0;tree.root_edges[size_t(i)].epoch=0;}
 int request=tree.request();assert(request>0 && tree.requests.at(request).edges.front().edge().action==0);tree.cancel();
 // Returning after advance resumes the source comparison's priority, bonuses and hold as well as its credits.
 {gumbel::Tree view(3);assert(hxg_share(&view,32));view.root_at({{0,0}});view.begin(8,4);
  fulfill(view,view.request());Cell action=view.root->action(0);view.priority={action};view.defence[action]=2.;view.hold=true;
  view.advance(action);view.root_at({{0,0}});
  assert(view.hold && view.priority==std::vector<Cell>{action} && view.defence.at(action)==2. && view.budget==8);
 }
 // A native thread that reported an error can end without harm (thread_error.hpp).
 for(int round=0;round<250;++round){
  std::vector<std::thread> threads;
  for(int i=0;i<8;++i)threads.emplace_back([]{[[maybe_unused]] void* batch=hxgp_new_rect(nullptr,nullptr,0,0);assert(!batch && std::strlen(hxg_error())>15);});
  for(auto& thread:threads)thread.join();
 }
 std::cout<<"Exhaustive backup signs and partial proof trees, sequential-halving schedule and mixed-Q transform passed\n";
}

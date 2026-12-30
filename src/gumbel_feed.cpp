#include "hexo.hpp"
#include "gumbel_feed.hpp"
#include "thread_error.hpp"
#include "gumbel_parallel.hpp"
#include "fastmath.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <deque>
#include <list>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <memory>
#include <atomic>
#ifdef HEXO_RECLAIM_PROFILE
#include <cstdio>
#endif

extern "C" {
int hxg_next(void*);
int hxg_history(void*,int,int64_t*);
int hxg_retire(void*,int);
void hxg_cancel(void*);
}

namespace feeding {
struct Timer {
 uint64_t* total;
 std::chrono::steady_clock::time_point start;
 explicit Timer(uint64_t* target):total(target){if(total)start=std::chrono::steady_clock::now();}
 ~Timer(){if(total)*total+=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count());}
};
struct Subscriber { void* tree;int request; };
// Rule-equivalent boards with a different first stone or prior turn do not share predictions.
struct Task { Key key;std::vector<Subscriber> subscribers;bool submitted=false; };
struct Cached { PredictionPtr prediction;std::list<Key>::iterator recency; };
struct Root { Key key;double value=0;bool known=false; };
void Prediction::complete(std::span<const float> all,std::optional<float> far) {
 auto valid=[](double value){return fastmath::finite(value) && std::abs(value)<=1;};
 bool sound=!all.empty() && valid(value);const int count=moves=int(all.size());
 for(float logit:all)sound&=fastmath::finite(logit);
 for(double v:values)sound&=valid(v);
 if(!sound)throw std::runtime_error("Invalid evaluation");
 blocks.resize(size_t((count+block-1)/block));top=all[0];
 for(int first=0;auto& b:blocks){
  const int last=std::min(first+block,count);b.best=int(std::max_element(all.begin()+first,all.begin()+last)-all.begin());
  b.mass=float(fastmath::exp_sum(all.data()+first,last-first,all[size_t(b.best)]));top=std::max(top,all[size_t(b.best)]);first=last;
 }
 mass=0;for(const auto& b:blocks)mass+=b.mass*fastmath::exp(double(all[size_t(b.best)])-top);
 // The best move is a block's best. The block's next one, after it in this order, takes its place.
 std::vector<float> heads;std::vector<int> best;heads.reserve(blocks.size());best.reserve(blocks.size());
 for(const auto& b:blocks){heads.push_back(all[size_t(b.best)]);best.push_back(b.best);}
 leaders=std::min(count,int(leading.size()));
 for(int k=0;k<leaders;++k){
  const size_t b=size_t(std::max_element(heads.begin(),heads.end())-heads.begin());const int taken=best[b];const float head=heads[b];
  leading[size_t(k)]=uint16_t(taken);
  const int first=int(b)*block,last=std::min(first+block,count);float next=-std::numeric_limits<float>::infinity();int move=-1;
  for(int i=first;i<last;++i)if(const float x=all[size_t(i)];(x<head || (x==head && i>taken)) && x>next){next=x;move=i;}
  heads[b]=next;best[b]=move;
 }
 mean=value;
 if(!values.empty()){double weighted=0,total=0;for(int i=0;i<count;++i){const double weight=fastmath::exp(double(all[size_t(i)])-top);total+=weight;weighted+=weight*values[size_t(i)];}mean=weighted/total;}
 const auto alike=far?std::count(all.begin(),all.end(),*far):0;
 if(16*alike<=count){logits.assign(all.begin(),all.end());return;}   // the words take as much as one logit in sixteen
 common=*far;logits.resize(size_t(count-alike));apart.resize(size_t(count+63)/64);
 for(int i=0,n=0;auto& word:apart){
  word.before=n;
  for(const int end=std::min(i+64,count),first=i;i<end;++i)if(all[size_t(i)]!=common){word.moves|=uint64_t(1)<<(i-first);logits[size_t(n++)]=all[size_t(i)];}
 }
}
PredictionPtr listed(const int64_t* actions,const double* logits,const double* values,int64_t count) {
 if(count<1 || !actions || !logits || !values)throw std::runtime_error("Missing feed predictions");
 auto p=std::make_shared<Prediction>();p->value=values[0];p->actions.assign(actions,actions+2*count);p->values.assign(values,values+count);
 p->complete(std::vector<float>(logits,logits+count));return p;
}
struct Feed {
 std::mutex mutex;
 std::unique_ptr<Workers> workers=std::make_unique<Workers>();
 void* (*group)(void*)=nullptr;
 size_t capacity;
 uint64_t next=1;
 std::map<uint64_t,Task> tasks;
 KeyMap<uint64_t> pending;
 std::deque<uint64_t> ready;
 KeyMap<Cached> cache;
 std::list<Key> recency;
 std::unordered_map<void*,Root> roots;
 int64_t new_rows=0,joins=0,hits=0,installed=0;
 uint64_t proof_requests=0,proof_rows=0,prune_ns=0;
 std::atomic<int64_t> queued=0;
 bool profile=
#ifdef HEXO_RECLAIM_PROFILE
 true;
#else
 false;
#endif
 uint64_t select_ns=0,identity_ns=0,cached_ns=0,install_ns=0;
 explicit Feed(int limit):capacity(limit) { if(limit<0)throw std::runtime_error("Negative feed cache capacity"); }
#ifdef HEXO_RECLAIM_PROFILE
 ~Feed(){
  using Clock=std::chrono::steady_clock;
  auto ns=[](auto start){return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count());};
  uint64_t elements=0,bytes=0;auto cached=cache.size();int count=workers?workers->size():0;
  for(auto& [key,row]:cache){elements+=uint64_t(row.prediction->moves);bytes+=row.prediction->bytes();}
  auto start=Clock::now();roots.clear();recency.clear();cache.clear();auto cache_ns=ns(start);
  start=Clock::now();ready.clear();pending.clear();tasks.clear();auto tasks_ns=ns(start);
  start=Clock::now();workers.reset();auto workers_ns=ns(start);
  std::fprintf(stderr,"HEXO_RECLAIM {\"component\":\"feed\",\"cached_positions\":%llu,\"cached_policy_elements\":%llu,\"cached_capacity_bytes\":%llu,\"workers\":%d,\"cache_ns\":%llu,\"tasks_ns\":%llu,\"workers_ns\":%llu,\"selection_ns\":%llu,\"identity_ns\":%llu,\"cached_install_ns\":%llu,\"install_ns\":%llu}\n",
   (unsigned long long)cached,(unsigned long long)elements,(unsigned long long)bytes,count,(unsigned long long)cache_ns,(unsigned long long)tasks_ns,(unsigned long long)workers_ns,
   (unsigned long long)select_ns,(unsigned long long)identity_ns,(unsigned long long)cached_ns,(unsigned long long)install_ns);
 }
#endif
 PredictionPtr get(const Key& key) {
  auto found=cache.find(key);if(found==cache.end())return {};
  recency.splice(recency.begin(),recency,found->second.recency);return found->second.prediction;
 }
 void root_value(void* tree,const Key& key,const Prediction& p) {
  if(auto root=roots.find(tree);root!=roots.end() && root->second.key==key){
   root->second.value=p.value;root->second.known=true;
  }
 }
 void fulfill(Subscriber subscriber,const Key& key,const PredictionPtr& p) {
  gumbel::evaluate(subscriber.tree,subscriber.request,p);
  std::lock_guard lock(mutex);
  root_value(subscriber.tree,key,*p);++installed;
 }
 // Cache payloads are immutable; a producer keeps its snapshot through a
 // concurrent eviction without copying every legal action and prediction.
 void put(const Key& key,PredictionPtr p) {
  if(!capacity)return;
  if(auto found=cache.find(key);found!=cache.end()){
   found->second.prediction=std::move(p);recency.splice(recency.begin(),recency,found->second.recency);return;
  }
  recency.push_front(key);cache.emplace(key,Cached{std::move(p),recency.begin()});
  while(cache.size()>capacity){cache.erase(recency.back());recency.pop_back();}
 }
 void begin(void* tree,const int64_t* history,int n) {
  if(!tree || n<0 || (n&&!history))throw std::runtime_error("Invalid feed root");
  Root root{gumbel::context(history,n)};
  std::lock_guard lock(mutex);
  if(auto p=get(root.key)){root.value=p->value;root.known=true;}
  roots[tree]=std::move(root);
 }
 // Drain to the existing tree barrier. Splitting a visit layer here changes interior selection.
 int gather(void* tree,int64_t* out) {
  {std::lock_guard lock(mutex);if(!roots.contains(tree) || !out)throw std::runtime_error("Invalid feed gather");}
  int added=0,joined=0,cached_hits=0;bool progress=false;
  uint64_t selection=0,identity=0,cached_work=0;
  int status=0;
  while(true){
   int request;
   {Timer clock(profile?&selection:nullptr);request=hxg_next(tree);}
   if(request==-2)throw std::runtime_error(gumbel::error);
   if(request==-1){progress=true;continue;}
   if(request<=0){status=request;break;}
   Key key;PredictionPtr cached;
   {Timer clock(profile?&identity:nullptr);
    key=gumbel::context(tree,request);std::lock_guard lock(mutex);cached=get(key);
    if(!cached){
     if(auto existing=pending.find(key);existing!=pending.end()){
      tasks.at(existing->second).subscribers.push_back({tree,request});++joins;++joined;
     }else{
      if(next==0)throw std::runtime_error("Feed task identity exhausted");
      uint64_t id=next++;pending.emplace(key,id);
      tasks.emplace(id,Task{key,{{tree,request}}});ready.push_back(id);
      ++added;++new_rows;++queued;
     }
    }else {++hits;++cached_hits;}
   }
   if(cached){Timer clock(profile?&cached_work:nullptr);fulfill({tree,request},key,cached);progress=true;}
   else gumbel::waits(tree,request);
  }
  {std::lock_guard lock(mutex);select_ns+=selection;identity_ns+=identity;cached_ns+=cached_work;}
  out[0]=added;out[1]=cached_hits;out[2]=joined;out[3]=progress;
  return status;
 }
 std::vector<uint64_t> batch(int limit)const {
  std::vector<uint64_t> ids;
  for(auto id:ready)if(auto t=tasks.find(id);t!=tasks.end() && !t->second.submitted){
   ids.push_back(id);if(int(ids.size())==limit)break;
  }
  return ids;
 }
 int prune(){
  Timer clock(&prune_ns);int retired=0;
  for(auto id:ready){
   auto found=tasks.find(id);if(found==tasks.end() || found->second.submitted)continue;
   auto& task=found->second;
   std::erase_if(task.subscribers,[&](Subscriber subscriber){
    int result=hxg_retire(subscriber.tree,subscriber.request);
    if(result<0)throw std::runtime_error(gumbel::error);
    if(result){++retired;++proof_requests;}return result!=0;
   });
   if(task.subscribers.empty()){forget(task.key,id);tasks.erase(found);--queued;++proof_rows;}
  }
  // A cancelled/settled row leaves no queued identity to inspect next time.
  std::erase_if(ready,[&](uint64_t id){auto it=tasks.find(id);return it==tasks.end() || it->second.submitted;});
  return retired;
 }
 int retire(uint64_t id){
  auto found=tasks.find(id);if(found==tasks.end() || !found->second.submitted)throw std::runtime_error("Unknown snapshot task");
  auto& subscribers=found->second.subscribers;
  std::erase_if(subscribers,[&](Subscriber subscriber){
   int result=hxg_retire(subscriber.tree,subscriber.request);
   if(result<0)throw std::runtime_error(gumbel::error);if(result)++proof_requests;return result!=0;
  });
  // Keep the submitted ID/snapshot, but do not let a new generation subscribe
  // after an empty completion has already been queued for this task.
  if(subscribers.empty())forget(found->second.key,id);
  return int(subscribers.size());
 }
 void forget(const Key& key,uint64_t id){auto it=pending.find(key);if(it!=pending.end() && it->second==id)pending.erase(it);}
 // Completes submitted tasks and returns the trees whose rows have no evaluation, already detached.
 std::vector<void*> install(const uint64_t* ids,const PredictionPtr* predictions,int count) {
  Timer clock(profile?&install_ns:nullptr);
  std::set<void*> failures;std::set<uint64_t> seen;
  for(int i=0;i<count;++i){
   auto found=tasks.find(ids[i]);
   if(found==tasks.end() || !found->second.submitted || !seen.insert(ids[i]).second || !predictions[i])throw std::runtime_error("Invalid feed completion");
   if(!predictions[i]->moves)for(auto s:found->second.subscribers)failures.insert(s.tree);
  }
  for(auto tree:failures)detach(tree);
  struct Completion {Subscriber subscriber;const Key* key;const PredictionPtr* prediction;};
  std::vector<std::vector<Completion>> groups;std::map<void*,size_t> by_game;
  for(int i=0;i<count;++i){
   auto& task=tasks.find(ids[i])->second;if(!predictions[i]->moves)continue;
   for(auto subscriber:task.subscribers){
    if(workers->size()==1){fulfill(subscriber,task.key,predictions[i]);continue;}
    void* identity=group?group(subscriber.tree):subscriber.tree;
    auto [entry,inserted]=by_game.emplace(identity,groups.size());if(inserted)groups.emplace_back();
    groups[entry->second].push_back({subscriber,&task.key,&predictions[i]});
   }
  }
  // Each group owns one graph. Shared cache/task maps are changed only after
  // all graph workers return; immutable predictions may serve several games.
  struct Work {Feed* feed;std::vector<std::vector<Completion>>* groups;} work{this,&groups};
  if(!groups.empty())workers->run(int(groups.size()),[](void* data,int index){auto& w=*static_cast<Work*>(data);
   for(auto& result:(*w.groups)[index])w.feed->fulfill(result.subscriber,*result.key,*result.prediction);
  },&work);
  for(int i=0;i<count;++i){
   auto found=tasks.find(ids[i]);auto& task=found->second;
   if(predictions[i]->moves)put(task.key,predictions[i]);
   forget(task.key,ids[i]);tasks.erase(found);
  }
  return {failures.begin(),failures.end()};
 }
 int install(const uint64_t* ids,const PredictionPtr* predictions,int count,void** stopped,int capacity) {
  if(capacity<0 || (capacity&&!stopped))throw std::runtime_error("Invalid feed result buffers");
  const auto failures=install(ids,predictions,count);
  if(int(failures.size())>capacity)throw std::runtime_error("Feed stopped-tree buffer too small");
  std::copy(failures.begin(),failures.end(),stopped);return int(failures.size());
 }
 void detach(void* tree) {
  // Detach before freeing or advancing a cancelled tree. Submitted rows retain no tree ownership.
  bool attached;{std::lock_guard lock(mutex);attached=roots.erase(tree)!=0;}
  if(attached)hxg_cancel(tree);
  std::lock_guard lock(mutex);
  for(auto it=tasks.begin();it!=tasks.end();){
   auto& t=it->second;
   std::erase_if(t.subscribers,[&](Subscriber s){return s.tree==tree;});
   if(t.subscribers.empty())forget(t.key,it->first);
   if(t.subscribers.empty()&&!t.submitted){--queued;it=tasks.erase(it);}else ++it;
  }
 }
};
Key task_context(void* feed,uint64_t task) {return static_cast<Feed*>(feed)->tasks.at(task).key;}
std::vector<void*> install(void* feed,const std::vector<uint64_t>& tasks,const std::vector<PredictionPtr>& predictions) {
 if(tasks.empty() || tasks.size()!=predictions.size())throw std::runtime_error("Invalid feed result buffers");
 return static_cast<Feed*>(feed)->install(tasks.data(),predictions.data(),int(tasks.size()));
}
}

extern "C" {
HX_API void* hxgf_new(int capacity){try{return new feeding::Feed(capacity);}catch(const std::exception& e){gumbel::error=e.what();return nullptr;}}
// Trees must be detached while still alive. No tree is dereferenced by the destructor.
HX_API void hxgf_free(void* p){delete static_cast<feeding::Feed*>(p);}
HX_API int hxgf_workers(void* p,int count,void* (*group)(void*)){try{
 auto& f=*static_cast<feeding::Feed*>(p);auto workers=std::make_unique<feeding::Workers>(count);
 f.workers=std::move(workers);f.group=group;return 1;
}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxgf_parallel(void* p,int count,void (*work)(void*,int),void* data,bool (*admit)(void*,int)){try{
 static_cast<feeding::Feed*>(p)->workers->run(count,work,data,admit);return 1;
}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxgf_begin(void* p,void* tree,const int64_t* history,int n){try{static_cast<feeding::Feed*>(p)->begin(tree,history,n);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxgf_seed(void* p,void* tree,const int64_t* actions,const double* logits,const double* values,int count){try{
 auto& f=*static_cast<feeding::Feed*>(p);std::lock_guard lock(f.mutex);auto root=f.roots.find(tree);
 if(root==f.roots.end())throw std::runtime_error("Invalid feed root prediction");
 auto prediction=feeding::listed(actions,logits,values,count);
 f.root_value(tree,root->second.key,*prediction);f.put(root->second.key,std::move(prediction));return 1;
}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxgf_gather(void* p,void* tree,int64_t* out){try{return static_cast<feeding::Feed*>(p)->gather(tree,out);}catch(const std::exception& e){gumbel::error=e.what();return -2;}}
// Layout query and take are serialized on the graph-owner thread; no tree is re-rooted between them.
HX_API int hxgf_layout(void* p,int limit,int64_t* out){try{
 if(limit<1 || !out)throw std::runtime_error("Invalid feed batch limit");
 auto& f=*static_cast<feeding::Feed*>(p);f.prune();auto ids=f.batch(limit);int64_t size=0;
 for(auto id:ids){auto s=f.tasks.at(id).subscribers.front();size+=hxg_history(s.tree,s.request,nullptr);}
 out[0]=int64_t(ids.size());out[1]=size;return 1;
}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxgf_take(void* p,int count,uint64_t* ids,void** trees,int* requests,int64_t* offsets,int64_t* history,int64_t capacity){try{
 bool handles_only=!offsets && !history && capacity==0;
 if(count<1 || !ids || !trees || !requests || (!handles_only&&!offsets) || capacity<0 || (capacity&&!history))throw std::runtime_error("Invalid feed batch buffers");
 auto& f=*static_cast<feeding::Feed*>(p);auto batch=f.batch(count);
 if(int(batch.size())!=count)throw std::runtime_error("Changed feed batch layout");
 int64_t size=0;
 if(!handles_only)for(auto id:batch){auto s=f.tasks.at(id).subscribers.front();size+=hxg_history(s.tree,s.request,nullptr);}
 if(size>capacity)throw std::runtime_error("Feed history buffer too small");
 size=0;
 for(int i=0;i<count;++i){
  auto& task=f.tasks.at(batch[i]);auto subscriber=task.subscribers.front();
  ids[i]=batch[i];trees[i]=subscriber.tree;requests[i]=subscriber.request;
  if(!handles_only){offsets[i]=size;size+=hxg_history(subscriber.tree,subscriber.request,history?history+2*size:nullptr);}
  task.submitted=true;--f.queued;
 }
 if(!handles_only)offsets[count]=size;
 while(!f.ready.empty()){
  auto it=f.tasks.find(f.ready.front());if(it!=f.tasks.end()&&!it->second.submitted)break;f.ready.pop_front();
 }
 return 1;
}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
// Both installs complete `count` submitted tasks and return how many trees were stopped for want of an evaluation, with
// the trees in `stopped`; -1 with the error set. The first takes contiguous arrays, a task without moves having no
// evaluation, the second a decoded packed batch with a row per task.
HX_API int hxgf_install(void* p,const uint64_t* ids,int count,const int64_t* offsets,const int64_t* actions,
 const double* logits,const double* values,void** stopped,int stopped_capacity){try{
 if(count<1 || !ids || !offsets || offsets[0]!=0)throw std::runtime_error("Invalid feed result buffers");
 if(offsets[count] && (!actions||!logits||!values))throw std::runtime_error("Missing feed predictions");
 std::vector<feeding::PredictionPtr> predictions(count);
 for(int i=0;i<count;++i){const int64_t first=offsets[i],size=offsets[i+1]-first;
  if(size<0)throw std::runtime_error("Invalid feed completion");
  predictions[i]=size?feeding::listed(actions+2*first,logits+first,values+first,size):std::make_shared<feeding::Prediction>();
 }
 return static_cast<feeding::Feed*>(p)->install(ids,predictions.data(),count,stopped,stopped_capacity);
}catch(const std::exception& e){gumbel::error=e.what();return -1;}}
HX_API int hxgf_install_rows(void* p,const uint64_t* ids,int count,const void* batch,void** stopped,int stopped_capacity){try{
 if(!ids || !batch)throw std::runtime_error("Invalid feed result buffers");
 const auto& predictions=packing::predictions(batch);
 if(count!=int(predictions.size()))throw std::runtime_error("Incomplete feed batch");
 return static_cast<feeding::Feed*>(p)->install(ids,predictions.data(),count,stopped,stopped_capacity);
}catch(const std::exception& e){gumbel::error=e.what();return -1;}}
HX_API void hxgf_detach(void* p,void* tree){static_cast<feeding::Feed*>(p)->detach(tree);}
HX_API int hxgf_root_value(void* p,void* tree,double* value){
 auto& f=*static_cast<feeding::Feed*>(p);std::lock_guard lock(f.mutex);auto root=f.roots.find(tree);
 if(root!=f.roots.end() && !root->second.known)if(auto cached=f.get(root->second.key)){
  root->second.value=cached->value;root->second.known=true;
 }
 if(root==f.roots.end()||!root->second.known)return 0;
 *value=root->second.value;return 1;
}
HX_API void hxgf_stats(void* p,int64_t* out){
 auto& f=*static_cast<feeding::Feed*>(p);int64_t subscribers=0;for(auto& [id,t]:f.tasks)subscribers+=t.subscribers.size();
 out[0]=f.new_rows;out[1]=f.joins;out[2]=f.hits;out[3]=f.installed;out[4]=int64_t(f.tasks.size());out[5]=subscribers;
}
// Distinct neural rows ready to launch, excluding submitted work and subscribers.
HX_API int64_t hxgf_queued(void* p){return static_cast<feeding::Feed*>(p)->queued;}
HX_API int hxgf_prune(void* p){try{return static_cast<feeding::Feed*>(p)->prune();}catch(const std::exception& e){gumbel::error=e.what();return -1;}}
HX_API int hxgf_retire(void* p,uint64_t id){try{return static_cast<feeding::Feed*>(p)->retire(id);}catch(const std::exception& e){gumbel::error=e.what();return -1;}}
HX_API void hxgf_pruning(void* p,uint64_t* out){auto& f=*static_cast<feeding::Feed*>(p);out[0]=f.proof_requests;out[1]=f.proof_rows;out[2]=f.prune_ns;}
HX_API void hxgf_profile(void* p,int enabled){static_cast<feeding::Feed*>(p)->profile=enabled!=0;}
HX_API void hxgf_times(void* p,uint64_t* out){auto& f=*static_cast<feeding::Feed*>(p);out[0]=f.select_ns;out[1]=f.identity_ns;out[2]=f.cached_ns;out[3]=f.install_ns;}
}

// Cancelled subscribers are detached before this call. Caller has fenced any GPU reads.
extern "C" HX_API int hxgf_abandon_all(void* p){try{
 auto& f=*static_cast<feeding::Feed*>(p);for(auto& [id,t]:f.tasks)if(!t.subscribers.empty())throw std::runtime_error("Detach all subscribers before abandoning tasks");
 f.tasks.clear();f.pending.clear();f.ready.clear();f.queued=0;return 1;
}catch(const std::exception& e){gumbel::error=e.what();return 0;}}

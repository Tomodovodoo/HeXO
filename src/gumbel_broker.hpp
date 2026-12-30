#pragma once
#include "sync.hpp"
#include <atomic>
#include <thread>
#include <sstream>
#include <iomanip>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <time.h>
#endif

extern "C" {
void* hxgp_new_rect(void* const*,const int*,int,int);
void* hxgp_combine(void* const*,const int*,int,int);
void hxgp_free(void*);
int hxgp_outputs(void*,void**);
int hxgf_layout(void*,int,int64_t*);
int64_t hxgf_queued(void*);
int hxgf_take(void*,int,uint64_t*,void**,int*,int64_t*,int64_t*,int64_t);
int hxgf_retire(void*,uint64_t);
int hxgf_abandon_all(void*);
void hxp_cancel(void*);
void hxp_resume(void*);
int hxp_drain(void*);
uint64_t hxp_generation(void*,int);
const char* hxp_release(void*,int);
}

namespace inference {
using Clock=std::chrono::steady_clock;
// CPU time of the calling thread. Windows charges whole scheduler ticks of
// about 15.6 ms, so only sums over many seconds are meaningful.
inline uint64_t thread_cpu_ns(){
#if defined(__EMSCRIPTEN__)
 return 0;
#elif defined(_WIN32)
 FILETIME created,exited,kernel,user;
 if(!GetThreadTimes(GetCurrentThread(),&created,&exited,&kernel,&user))return 0;
 auto ticks=[](const FILETIME& f){return uint64_t(f.dwHighDateTime)<<32|f.dwLowDateTime;};
 return 100*(ticks(kernel)+ticks(user));
#else
 timespec t{};clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);return uint64_t(t.tv_sec)*1000000000ULL+uint64_t(t.tv_nsec);
#endif
}
using feeding::Prediction;using feeding::PredictionPtr;
// A position of one model. Equal positions of different models never share a forward.
struct RowKey {int model;gumbel::Key context;bool operator==(const RowKey&)const=default;};
struct RowHash {size_t operator()(const RowKey& k)const noexcept {return size_t(k.context.a+uint64_t(k.model)*0x9e3779b97f4a7c15ULL);}};
struct SnapshotDeleter {void operator()(void* p)const{if(p)hxgp_free(p);}};
struct Producer;
struct Job {
 std::shared_ptr<Producer> owner;std::unique_ptr<void,SnapshotDeleter> snapshot;
 std::vector<uint64_t> ids;std::vector<gumbel::Key> keys;
 std::vector<PredictionPtr> results;
 std::vector<bool> installed;
 int remaining=0;bool completion_queued=false;Clock::time_point published{};
};
struct Completion {std::shared_ptr<Job> job;std::vector<int> rows;bool finished;Clock::time_point published;};
struct Subscriber {std::shared_ptr<Job> job;int row;};
struct Task {
 RowKey key;int row;std::shared_ptr<Job> representative;
 std::vector<Subscriber> subscribers;Clock::time_point queued;uint64_t order=0;bool flight=false,live=true;
};
struct Broker;
// Completed roots own their numeric records. Consumers never borrow a graph,
// and the large legal-action table need not pass through an ASCII formatter.
struct RootEvent {
  std::string text;std::vector<double> edges;bool has_edges=false;
  Clock::time_point built{},published{};
  RootEvent()=default;RootEvent(std::string value):text(std::move(value)){}
  void timing(const char* name,double ms){text.pop_back();text+=",\""+std::string(name)+"\":"+std::to_string(ms)+'}';}
};
struct Command {int game,samples,views;uint64_t token,work;double ms,noise,concentration,temperature;std::vector<int64_t> cells;
 int kind=0;std::shared_ptr<gumbel::GameStore> replacement;gumbel::Settings settings;uint64_t seed=0;Clock::time_point queued{};
 int in_flight=-1,keep=-1;};   // the root's limit of pending evaluations from now on, and the graph's of nodes for this move; below 0 what they have
struct Producer:std::enable_shared_from_this<Producer> {
 Broker& broker;owner::Pool& pool;int model,index,worker_request=0;
 std::atomic<bool> retiring=false;
 std::thread thread;std::deque<std::shared_ptr<Job>> completed;
 std::vector<std::shared_ptr<Job>> outstanding;bool done=false;uint64_t pause_ack=0;
 std::deque<Command> commands;std::vector<uint64_t> epochs;size_t retirement_reserved=0;
 std::vector<bool> requested,reported,released;
 std::vector<RootEvent> progress;std::vector<uint64_t> progress_sequence;
 const std::shared_ptr<owner::Signal> signal;bool nudged=false;   // what its thread sleeps on, and whether Broker::nudge woke it
 Producer(Broker& b,owner::Pool& p,int m,int i,std::shared_ptr<locks::Mutex> mutex):broker(b),pool(p),model(m),index(i),epochs(p.games.size()),requested(p.games.size()),reported(p.games.size(),true),released(p.games.size()),progress(p.games.size()),progress_sequence(p.games.size()),signal(std::make_shared<owner::Signal>(std::move(mutex))){}
 void run()noexcept;
 RootEvent result(int index,uint64_t token,uint64_t sequence=0);
 RootEvent unsearched(const Command& command);
};
// The service owns only immutable snapshots and prediction messages. Producers
// exclusively mutate their pools. No GPU callback dereferences a graph node.
struct Broker {
 const std::shared_ptr<locks::Mutex> shared=std::make_shared<locks::Mutex>();locks::Mutex& mutex=*shared;
 // Everyone sleeps on what concerns them alone, for waking a thread costs more than most messages do: a producer on its signal, a
 // launcher that cannot take a batch on `launchable`, a caller on `news`, the reclaimer on `waste`.
 locks::Condition launchable,news,waste;std::atomic<int> listeners=0;   // launchers whose caller handles root events too
 // The launcher that watches the clock does so without the mutex, and looks again once `changes` has moved.
 std::atomic<uint64_t> changes=0;bool watched=false;int batch_rows=1;   // the last launcher's limit
 // Stable registry slots; old immutable jobs can retain a joined producer.
 // Model IDs never change identity, even after its last producer retires.
 std::vector<std::shared_ptr<Producer>> producers{16};std::map<int,std::string> models;
 std::unordered_map<RowKey,std::shared_ptr<Task>,RowHash> tasks;
 // Rows waiting for a device batch by model, oldest first. A withdrawn row stays, dead, until it reaches the front.
 struct Queue {std::deque<std::shared_ptr<Task>> rows;int live=0;};
 std::map<int,Queue> ready;
 // Batches under way. One that has landed is computed, and its predictions are being decoded.
 struct Flight {std::vector<std::shared_ptr<Task>> rows;bool landed=false;};
 std::map<uint64_t,Flight> flights;
 int quantum,pending,merge_cells,flight_limit=2;double latency_ms;
 // Queued neural rows at which a producer's owner stops gathering views until it exports (0: 2*quantum). A low
 // limit splits one round of view leaves into several smaller batches that can be in flight together.
 int ready_row_limit=0;
 uint64_t flight_high_water=0;
 // Optional repeated admission observations and owner wall spans, not occupancy.
 bool profile_enabled=false,interleave_feedback=false,progress_enabled=false;std::array<uint64_t,38> schedule{};
 std::atomic<bool> cancelled=false;Clock::time_point cancelled_at{};
 bool started=false,joined=false,continuous=false,paused=false;uint64_t pause_epoch=0;
 std::atomic<uint64_t> pausing=0;   // the pause epoch while paused, else 0; producers read it without the mutex
 uint64_t next=0,created=0,coalesced=0,launched=0,delivered=0,withdrawn=0,batches=0,high_water=0;
 std::atomic<uint64_t> installed_messages=0;
 // Supply clocks, always on: time with a free flight slot and no ready row
 // (inference waits for producers), with no flight at all, and with every
 // slot in flight and ready rows waiting (producers wait for inference).
 // Paused, cancelled or unstarted time counts in none. Producers add their
 // wall, waiting and thread CPU time; detached producers keep their share.
 enum Supply {Starved=1,Unflown=2,Backlog=4};
 uint64_t starved_ns=0,unflown_ns=0,backlog_ns=0;int supply_state=0;Clock::time_point supply_mark{};
 std::atomic<uint64_t> producer_wall_ns=0,producer_wait_ns=0,producer_cpu_ns=0;
 std::string error;
 struct Retired {std::unique_ptr<owner::Pool> pool;std::unique_ptr<owner::Owner> game;};
 std::vector<Retired> garbage;std::thread reclaimer;
 bool reclaiming=false,reclaim_stop=false;uint64_t reclaimed=0,reclaim_ns=0;
 bool reclaiming_owner=false;size_t retirement_reserved=0;
 uint64_t reclaimed_owners=0,owner_reclaim_ns=0,retirement_deferred=0;
 struct Event {Producer* producer;int game;RootEvent data;};
 // Events wait in `events` until the caller comes for all of them at once. It alone sees `taken`, one after the other.
 std::deque<Event> events,taken;RootEvent last_data,last_progress;std::string last_event;
 Broker(int q,int p,int merge,double latency):quantum(q),pending(p),merge_cells(merge),latency_ms(latency){
  if(q<1 || q>128 || p<1 || p>64 || merge<0 || !std::isfinite(latency) || latency<0 || latency>20)
   throw std::runtime_error("Invalid native inference service limits");
  garbage.reserve(2);
 }
 void configure_flights(int count){
  std::lock_guard lock(mutex);
  if(started || count<1 || count>8)throw std::runtime_error("Configure 1 to 8 inference batch flights before starting");
  flight_limit=count;
 }
 void configure_profile(bool enabled){
  std::lock_guard lock(mutex);if(started)throw std::runtime_error("Configure scheduler profiling before starting");
  profile_enabled=enabled;
 }
 void configure_feedback(bool enabled){
  std::lock_guard lock(mutex);if(started)throw std::runtime_error("Configure interleaved solver feedback before starting");
  interleave_feedback=enabled;
 }
 void configure_progress(bool enabled){
  std::lock_guard lock(mutex);if(started)throw std::runtime_error("Configure root progress before starting");
  progress_enabled=enabled;
 }
 // How many batches the device still has to compute.
 int aloft()const{return int(std::count_if(flights.begin(),flights.end(),[](const auto& f){return !f.second.landed;}));}
 bool ready_rows()const{return std::any_of(ready.begin(),ready.end(),[](const auto& q){return q.second.live>0;});}
 // The queue whose first row has waited longest, null when no row waits.
 Queue* oldest(){
  Queue* best=nullptr;
  for(auto& [model,queue]:ready){auto& rows=queue.rows;
   while(!rows.empty() && !rows.front()->live)rows.pop_front();
   if(!rows.empty() && (!best || rows.front()->order<best->rows.front()->order))best=&queue;
  }
  return best;
 }
 // Charge the elapsed span to the previous supply state, then classify the current one. Hold the mutex.
 void supply(Clock::time_point now=Clock::now()){
  now=std::max(now,supply_mark);
  if(supply_state){auto ns=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(now-supply_mark).count());
   if(supply_state&Starved)starved_ns+=ns;if(supply_state&Unflown)unflown_ns+=ns;if(supply_state&Backlog)backlog_ns+=ns;}
  supply_mark=now;supply_state=0;
  if(!started || paused || cancelled || joined)return;
  bool rows=ready_rows(),free=flights.size()<size_t(flight_limit);
  supply_state=(free && !rows?Starved:0)|(flights.empty()?Unflown:0)|(!free && rows?Backlog:0);
 }
 void collected(Clock::time_point start,uint64_t proofs){
  if(!profile_enabled)return;
  auto ns=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count());
  std::lock_guard lock(mutex);++schedule[33];schedule[34]+=ns;schedule[35]=std::max(schedule[35],ns);
  schedule[36]+=proofs!=0;schedule[37]+=proofs;
 }
 void sample_admission(int limit,Clock::time_point now){
  if(!profile_enabled)return;
  ++schedule[0];bool capped=flights.size()>=size_t(flight_limit);schedule[1]+=capped;
  auto* queue=oldest();if(!queue)return;
  const Task* head=queue->rows.front().get();const int count=queue->live;
  ++schedule[2];for(auto& [model,other]:ready)schedule[3]+=other.live;
  auto age=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(now-head->queued).count());
  schedule[4]+=age;schedule[5]=std::max(schedule[5],age);
  if(count>=limit)return;++schedule[6];
  if(capped || flights.empty() || std::chrono::duration<double,std::milli>(now-head->queued).count()>=latency_ms)return;
  bool full=false,larger=false;
  for(auto& [model,other]:ready)if(&other!=queue){full|=other.live>=limit;larger|=other.live>count;}
  schedule[7]+=full;schedule[8]+=larger;
 }
 void installed(int rows,Clock::time_point start,Clock::time_point published,bool proof_ready){
  uint64_t elapsed=0,age=0;
  if(profile_enabled){auto now=Clock::now();elapsed=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(now-start).count());
   age=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(start-published).count());}
  installed_messages+=rows;if(!profile_enabled)return;
  std::lock_guard lock(mutex);
  ++schedule[15];schedule[16]+=rows;schedule[17]+=age;schedule[18]=std::max(schedule[18],age);
  schedule[19]+=elapsed;schedule[20]=std::max(schedule[20],elapsed);schedule[21]+=proof_ready;
  if(proof_ready)schedule[22]+=elapsed;
 }
 void installed_burst(size_t packets,Clock::time_point start,bool proof_ready){
  if(!profile_enabled || !packets)return;
  auto ns=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count());
  std::lock_guard lock(mutex);++schedule[23];schedule[24]=std::max(schedule[24],uint64_t(packets));
  schedule[25]+=ns;schedule[26]=std::max(schedule[26],ns);schedule[27]+=proof_ready;if(proof_ready)schedule[28]+=ns;
 }
 void snapshot_gate(int64_t rows){
  if(!profile_enabled)return;
  std::lock_guard lock(mutex);++schedule[29];if(rows<=0)return;
  ++schedule[30];schedule[31]+=uint64_t(rows);schedule[32]=std::max(schedule[32],uint64_t(rows));
 }
 int attach(owner::Pool& pool,int model){
  std::lock_guard lock(mutex);
  if((started && !continuous) || cancelled || joined || model<0 || pool.inference_owner || pool.stopped)
   throw std::runtime_error("Attach an idle unused pool to the inference service");
  auto vacant=std::find(producers.begin(),producers.end(),nullptr);
  if(vacant==producers.end())throw std::runtime_error("Native inference producer capacity reached");
  int index=int(vacant-producers.begin());
  int64_t feed[6];hxgf_stats(pool.feed,feed);if(feed[4])throw std::runtime_error("Drain prior neural work before attaching a producer");
  if(auto found=models.find(model);found!=models.end() && found->second!=pool.model)
   throw std::runtime_error("Inference model identity conflict");
  auto producer=std::make_shared<Producer>(*this,pool,model,index,shared);
  if(started){pool.ready_limit=ready_row_limit?ready_row_limit:2*quantum;pool.stop();if(pool.proof_owner)hxp_resume(pool.proof_owner);}
  models[model]=pool.model;*vacant=producer;pool.inference_owner=this;
  if(pool.proof_listen)pool.proof_listen(pool.proof_owner,producer->signal);
  pool.listen(producer->signal);
  try{if(started)producer->thread=std::thread([producer]{producer->run();});}
  catch(...){if(pool.proof_listen)pool.proof_listen(pool.proof_owner,{});pool.listen({});vacant->reset();pool.inference_owner=nullptr;throw;}
  return index;
 }
 void detach(int index){
  std::shared_ptr<Producer> producer;
  {std::lock_guard lock(mutex);
   if(!continuous || !started || cancelled || index<0 || index>=int(producers.size()) || !producers[index])
    throw std::runtime_error("Invalid producer retirement");
   producer=producers[index];
   if(producer->retiring || producer->worker_request || !producer->commands.empty() ||
      std::any_of(producer->requested.begin(),producer->requested.end(),[](bool b){return b;}) ||
      std::any_of(producer->released.begin(),producer->released.end(),[](bool b){return !b;}) ||
      std::any_of(producer->reported.begin(),producer->reported.end(),[](bool b){return !b;}))
    throw std::runtime_error("Consume every game retirement before detaching its producer");
   for(auto& game:producer->pool.games)if(std::any_of(game->game->pins.begin(),game->game->pins.end(),[&](const auto& pin){
       return std::none_of(game->views.begin(),game->views.end(),[&](const auto& view){return pin.first==view.tree.get();});}))
    throw std::runtime_error("Close retired caller trees before detaching their producer");
   producer->retiring=true;nudge(*producer);
  }
  producer->thread.join();
  std::lock_guard lock(mutex);if(producer->pool.proof_listen)producer->pool.proof_listen(producer->pool.proof_owner,{});producer->pool.listen({});producers[index].reset();producer->pool.inference_owner=nullptr;
 }
 bool model_pending(int model){
  std::lock_guard lock(mutex);
  return std::any_of(producers.begin(),producers.end(),[&](const auto& p){return p && p->model==model;}) ||
         std::any_of(tasks.begin(),tasks.end(),[&](const auto& task){return task.first.model==model;});
 }
 bool retirement_room()const{return garbage.size()+reclaiming+retirement_reserved<2;}
 bool commands_ready(const Producer& p)const{
  return std::any_of(p.commands.begin(),p.commands.end(),[&](const auto& c){return c.kind!=2 || retirement_room();});
 }
 // These need the mutex. `nudge` has a producer go through its loop once more although nothing is addressed to it; `room` wakes
 // those whose commands wait for retirement_room().
 void nudge(Producer& p){p.nudged=true;p.signal->wake.notify_one();}
 void nudge(){for(auto& p:producers)if(p)nudge(*p);}
 void room(){for(auto& p:producers)if(p && !p->commands.empty())p->signal->wake.notify_one();}
 void start_reclaimer(){
  if(reclaimer.joinable())return;
  reclaimer=std::thread([this]{
   for(;;){Retired retired;bool owner=false;
    {std::unique_lock lock(mutex);waste.wait(lock,[&]{return reclaim_stop || !garbage.empty();});
     if(garbage.empty() && reclaim_stop)return;
     retired=std::move(garbage.front());garbage.erase(garbage.begin());reclaiming=true;
     owner=reclaiming_owner=bool(retired.game);
    }
    auto start=Clock::now();retired.game.reset();retired.pool.reset();
    {std::lock_guard lock(mutex);reclaiming=false;reclaiming_owner=false;
     auto elapsed=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count());
     if(owner){++reclaimed_owners;owner_reclaim_ns+=elapsed;}else{++reclaimed;reclaim_ns+=elapsed;}
     room();}
   }
  });
 }
 bool reclaim_ready(){std::lock_guard lock(mutex);return continuous && started && !joined && retirement_room() && !reclaim_stop && !cancelled;}
 void reclaim(owner::Pool* pool){
  std::lock_guard lock(mutex);
  if(!continuous || !started || joined || !retirement_room() || reclaim_stop || cancelled || pool->inference_owner || pool->proof_owner)
   throw std::runtime_error("Retired pool reclamation is unavailable");
  int64_t feed[6];hxgf_stats(pool->feed,feed);
  if(feed[4])throw std::runtime_error("Drain retired neural work before reclamation");
  for(auto& game:pool->games){
   if(!game->stopped || std::any_of(game->game->pins.begin(),game->game->pins.end(),[&](const auto& pin){
      return std::none_of(game->views.begin(),game->views.end(),[&](const auto& view){return pin.first==view.tree.get();});}))
    throw std::runtime_error("Close retired caller trees before reclamation");
  }
  start_reclaimer();
  // Allocate the queue entry before taking ownership, preserving the caller's
  // pool if deque growth throws.
  garbage.emplace_back();garbage.back().pool.reset(pool);waste.notify_one();
 }
 void reclaim_owner(Producer& p,std::unique_ptr<owner::Owner> game){
  std::lock_guard lock(mutex);
  if(!p.retirement_reserved || !game || !game->stopped)throw std::runtime_error("Missing retired owner reservation");
  // The released event drained proofs, detached neural subscribers and rejected
  // external caller pins. No producer can access this old graph after exchange.
  garbage.emplace_back();garbage.back().game=std::move(game);
  --p.retirement_reserved;--retirement_reserved;waste.notify_one();
 }
 void workers(int index,int count){
  std::unique_lock lock(mutex);
  if(!continuous || !started || cancelled || index<0 || index>=int(producers.size()) ||
     !producers[index] || count<1 || count>16)throw std::runtime_error("Invalid native host allocation");
  auto p=producers[index];
  if(p->done || p->retiring || p->worker_request)throw std::runtime_error("Producer is unavailable for host allocation");
  p->worker_request=count;p->signal->wake.notify_one();
  news.wait(lock,[&]{return !p->worker_request || cancelled || p->done;});
  if(!error.empty())throw std::runtime_error(error);
  if(p->worker_request)throw std::runtime_error("Host allocation cancelled before acknowledgement");
 }
 void workers_ready(Producer& p){std::lock_guard lock(mutex);p.worker_request=0;news.notify_all();}
 void fail(const std::string& message){
  {std::lock_guard lock(mutex);if(error.empty())error=message;}cancel();
 }
 void cancel(){
  auto when=Clock::now();
  {std::lock_guard lock(mutex);
   if(!cancelled){cancelled_at=when;cancelled=true;}
   supply(when);
   for(auto& p:producers)if(p && p->pool.proof_owner)hxp_cancel(p->pool.proof_owner);
   nudge();
  }
  ++changes;launchable.notify_all();news.notify_all();
 }
 Clock::time_point stop_time(){std::lock_guard lock(mutex);return cancelled?cancelled_at:Clock::now();}
 void start(double ms){
  std::unique_lock lock(mutex);
  if(started || std::none_of(producers.begin(),producers.end(),[](const auto& p){return bool(p);}) || !std::isfinite(ms) || ms<0)throw std::runtime_error("Invalid inference service start");
  started=true;auto now=Clock::now();supply(now);
  try{
   for(auto& p:producers)if(p){auto& pool=p->pool;pool.ready_limit=ready_row_limit?ready_row_limit:2*quantum;
    if(continuous)pool.stop();
    if(ms)for(auto& game:pool.games){game->time_limit_ms=ms;game->work_limit=0;game->started=now;game->deadline=false;}
    if(pool.proof_owner)hxp_resume(pool.proof_owner);
   }
   for(auto& p:producers)if(p)p->thread=std::thread([source=p]{source->run();});
  }catch(...){lock.unlock();cancel();for(auto& p:producers)if(p && p->thread.joinable())p->thread.join();throw;}
 }
 void retarget(int producer,int game,uint64_t expected,const int64_t* cells,int count,uint64_t work,double ms,int samples,int views,double noise,double concentration,double temperature,gumbel::Tree* source=nullptr,const char* version=nullptr,uint64_t seed=0,int in_flight=-1,int keep=-1){
  auto queued=Clock::now();
  if(!continuous || !started || cancelled || producer<0 || producer>=int(producers.size()) || count<0 || (count && !cells) ||
     (!work && !(ms>0) && !source) || !std::isfinite(ms) || ms<0 || samples<1 || samples>1024 || views<1 || views>64 || !std::isfinite(noise) || noise<0 || noise>1 || !std::isfinite(concentration) || concentration<0 || !std::isfinite(temperature) || !(temperature>0))
   throw std::runtime_error("Invalid continuous search command");
  Command command{game,samples,views,expected+1,work,ms,noise,concentration,temperature,{}};command.queued=queued;command.in_flight=in_flight;command.keep=keep;if(count)command.cells.assign(cells,cells+2*count);
  std::unique_lock lock(mutex);if(!producers[producer])throw std::runtime_error("Producer is retired");auto& p=*producers[producer];
  if(game<0 || game>=int(p.epochs.size()) || p.done || p.retiring || p.requested[game] || expected!=p.epochs[game] || !p.reported[game])
   throw std::runtime_error("Consume the matching game completion before retargeting");
  if(p.released[game]!=(source!=nullptr))throw std::runtime_error("Release the previous game before replacing its slot");
  if(source){
   auto& old=*p.pool.games[game];
   if(std::any_of(old.game->pins.begin(),old.game->pins.end(),[&](const auto& pin){
       return std::none_of(old.views.begin(),old.views.end(),[&](const auto& view){return pin.first==view.tree.get();});}))
    throw std::runtime_error("Close retired caller trees before replacing their slot");
   if(!version || p.pool.model!=version || !source->shared || source->state->scheduler_owner || !source->requests.empty() || count!=int(source->board.history.size()) ||
      std::any_of(source->state->pins.begin(),source->state->pins.end(),[&](const auto& pin){return pin.first!=source;}))
    throw std::runtime_error("Replacement requires a fresh graph of the slot's frozen model");
   for(int i=0;i<count;++i)if(source->board.cells[i]!=Cell{cells[2*i],cells[2*i+1]})throw std::runtime_error("Replacement history mismatch");
   command.kind=2;command.replacement=source->state;command.settings=*source;command.seed=seed;
  }
  p.commands.push_back(std::move(command));p.requested[game]=true;p.progress[game]={};
  // A successful replacement transfers the source Tree. Destroy its caller
  // pin before the producer can mutate the retained store; shared ownership
  // alone would not prevent concurrent unordered_map mutation on close().
  if(source)delete source;
  lock.unlock();p.signal->wake.notify_one();
 }
 void release(int producer,int game,uint64_t expected){
  std::lock_guard lock(mutex);
  if(!continuous || !started || cancelled || producer<0 || producer>=int(producers.size()))throw std::runtime_error("Invalid continuous release");
  if(!producers[producer])throw std::runtime_error("Producer is retired");auto& p=*producers[producer];
  if(game<0 || game>=int(p.epochs.size()) || p.done || p.retiring || p.requested[game] || !p.reported[game] || p.released[game] || expected!=p.epochs[game])
   throw std::runtime_error("Consume the matching root completion before releasing its game");
  Command command{};command.game=game;command.token=expected+1;command.kind=1;
  p.requested[game]=true;p.commands.push_back(std::move(command));p.signal->wake.notify_one();
 }
 void pause(bool value){
  std::lock_guard lock(mutex);
  if(!continuous || !started || cancelled)throw std::runtime_error("Resumable pause requires a running continuous inference service");
  if(paused!=value){paused=value;++pause_epoch;pausing=paused?pause_epoch:0;}supply();nudge();++changes;launchable.notify_all();
 }
 bool admission(uint64_t& epoch){epoch=pausing;return !epoch;}
 void acknowledge(Producer& p,uint64_t epoch){
  if(!epoch)return;std::lock_guard lock(mutex);if(!paused || epoch!=pause_epoch || !p.completed.empty())return;
  for(auto& job:p.outstanding)for(size_t row=0;row<job->results.size();++row)if(job->results[row] && !job->installed[row])return;
  p.pause_ack=epoch;
 }
 bool fenced(){
  std::lock_guard lock(mutex);if(!error.empty())throw std::runtime_error(error);
  return paused && flights.empty() && std::all_of(producers.begin(),producers.end(),[&](const auto& p){return !p || p->done || (p->pause_ack==pause_epoch && p->completed.empty());});
 }
 // Everything addressed to a producer since its last turn, in the order it handles them.
 struct Inbox {int workers=0;std::vector<Completion> completions;std::vector<Command> commands;};
 Inbox inbox(Producer& p){std::lock_guard lock(mutex);return {p.worker_request,completions(p),commands(p)};}
 std::vector<Command> commands(Producer& p){   // with the mutex held
  std::vector<Command> out;out.reserve(p.commands.size());
  for(auto i=p.commands.begin();i!=p.commands.end();){
   if(i->kind==2){
    if(!retirement_room()){++retirement_deferred;++i;continue;}
    start_reclaimer();
   }
   out.push_back(std::move(*i));
   if(out.back().kind==2){++retirement_reserved;++p.retirement_reserved;}
   i=p.commands.erase(i);
  }
  return out;
 }
 void publish(Producer& p,int game,uint64_t token,RootEvent event,bool released=false){
  std::lock_guard lock(mutex);stamp(event);p.progress[game]={};p.epochs[game]=token;p.reported[game]=false;p.requested[game]=false;p.released[game]=released;events.push_back({&p,game,std::move(event)});news.notify_all();if(listeners){++changes;launchable.notify_all();}
 }
 void publish_progress(Producer& p,int game,uint64_t sequence,RootEvent event){
  std::lock_guard lock(mutex);stamp(event);p.progress_sequence[game]=sequence;p.progress[game]=std::move(event);
 }
 void stamp(RootEvent& event){
  if(event.built==Clock::time_point{})return;
  event.published=Clock::now();event.timing("publish_delay_ms",std::chrono::duration<double,std::milli>(event.published-event.built).count());
 }
 bool progress_rows(int producer,int game,uint64_t token,uint64_t after,const char** text,const double** edges,int* count){
  std::lock_guard lock(mutex);if(!error.empty())throw std::runtime_error(error);
  if(producer<0 || producer>=int(producers.size()) || !producers[producer])throw std::runtime_error("Unknown progress producer");
  auto& p=*producers[producer];if(game<0 || game>=int(p.epochs.size()))throw std::runtime_error("Unknown progress game");
  if(!p.requested[game] || token!=p.epochs[game]+1 || p.progress_sequence[game]<=after || p.progress[game].text.empty())return false;
  // Observation cannot acknowledge a completion or permit another command.
  // Own the copy separately from the final event's borrowed ABI records.
  last_progress=p.progress[game];if(last_progress.published!=Clock::time_point{})last_progress.timing("observation_age_ms",std::chrono::duration<double,std::milli>(Clock::now()-last_progress.published).count());
  *text=last_progress.text.c_str();*edges=last_progress.edges.data();*count=int(last_progress.edges.size()/9);return true;
 }
 // Block a consumer until a root event, a failure or the end of all producers.
 bool wait_event(double ms){
  if(!taken.empty())return true;
  std::unique_lock lock(mutex);
  news.wait_for(lock,std::chrono::duration<double,std::milli>(ms),[&]{return !events.empty() || !error.empty() || cancelled || done_locked();});
  return !events.empty();
 }
 bool next_event(){
  if(taken.empty()){
   std::lock_guard lock(mutex);if(!error.empty())throw std::runtime_error(error);
   taken.swap(events);for(auto& event:taken)event.producer->reported[event.game]=true;
  }
  if(taken.empty())return false;
  last_data=std::move(taken.front().data);taken.pop_front();
  if(last_data.published!=Clock::time_point{})last_data.timing("event_queue_ms",std::chrono::duration<double,std::milli>(Clock::now()-last_data.published).count());return true;
 }
 bool event_rows(const char** text,const double** edges,int* count){
  if(!next_event())return false;
  *text=last_data.text.c_str();*edges=last_data.edges.data();*count=last_data.has_edges?int(last_data.edges.size()/9):-1;return true;
 }
 const char* event(){
  if(!next_event())return nullptr;
  last_event=last_data.text;
  if(last_data.has_edges){
   // Preserve the explicit JSON API, but pay its formatting cost only when
   // requested. The actor's bulk path consumes the owned numeric table.
   std::ostringstream out;out<<std::setprecision(17);out<<",\"edges\":[";
   for(size_t i=0;i<last_data.edges.size();i+=9){if(i)out<<',';out<<'[';for(size_t j=0;j<9;++j){if(j)out<<',';out<<last_data.edges[i+j];}out<<']';}
   out<<"]}";last_event.pop_back();last_event+=out.str();
  }
  return last_event.c_str();
 }
 void finish_row(const Subscriber& s,PredictionPtr prediction){
  if(s.job->results[s.row])return;
  s.job->results[s.row]=std::move(prediction);
  s.job->owner->pause_ack=0;
  --s.job->remaining;
  // A snapshot can span device batches. Wake its native owner after any
  // returned row, without waiting for unrelated rows or queueing it twice.
  if(!s.job->completion_queued){s.job->completion_queued=true;if(profile_enabled)s.job->published=Clock::now();s.job->owner->completed.push_back(s.job);}
 }
 void enqueue(const std::shared_ptr<Job>& job){
  std::vector<std::shared_ptr<Task>> fresh;fresh.reserve(job->keys.size());const auto now=Clock::now();
  for(auto& context:job->keys){
   auto& task=*fresh.emplace_back(std::make_shared<Task>());
   task.key={job->owner->model,context};task.row=int(fresh.size())-1;task.representative=job;task.subscribers.push_back({job,task.row});task.queued=now;
  }
  bool leaves=false;
  {std::lock_guard lock(mutex);auto& queue=ready[job->owner->model];
   for(auto& task:fresh){
    auto [found,added]=tasks.try_emplace(task->key,task);
    if(!added){found->second->subscribers.push_back(task->subscribers.front());++coalesced;continue;}
    task->order=created++;queue.rows.push_back(task);++queue.live;
   }
   high_water=std::max(high_water,uint64_t(tasks.size()));supply();++changes;
   leaves=!watched && (queue.live>=batch_rows || aloft()<2);
  }
  if(leaves)launchable.notify_one();
 }
 void withdraw(const std::shared_ptr<Job>& job,int row){
  std::lock_guard lock(mutex);if(job->results[row])return;
  auto found=tasks.find({job->owner->model,job->keys[row]});if(found==tasks.end()){
   if(!cancelled)throw std::runtime_error("Missing inference subscriber");
   finish_row({job,row},std::make_shared<Prediction>());return;
  }
  auto task=found->second;
  std::erase_if(task->subscribers,[&](const Subscriber& s){return s.job==job && s.row==row;});
  finish_row({job,row},std::make_shared<Prediction>());
  if(task->subscribers.empty() && !task->flight){task->live=false;--ready[task->key.model].live;tasks.erase(found);++withdrawn;}
  supply();
 }
 std::vector<Completion> completions(Producer& producer){   // with the mutex held
  std::vector<std::shared_ptr<Job>> jobs(producer.completed.begin(),producer.completed.end());
  producer.completed.clear();
  std::vector<Completion> out;
  for(auto& job:jobs){job->completion_queued=false;Completion c{job,{},job->remaining==0,job->published};
   for(size_t row=0;row<job->results.size();++row)if(job->results[row] && !job->installed[row]){c.rows.push_back(int(row));job->installed[row]=true;}
   if(!c.rows.empty() || c.finished)out.push_back(std::move(c));
  }
  if(!out.empty())producer.pause_ack=0;return out;
 }
 // Puts a producer to sleep until something is addressed to it. Clocks and solver workers need a look every millisecond.
 void wait(Producer& producer){
  auto& pool=producer.pool;const bool often=pool.proof_owner || std::any_of(pool.games.begin(),pool.games.end(),[](const auto& game){return !game->stopped && game->time_limit_ms>0;});
  std::unique_lock lock(mutex);
  producer.signal->wake.wait_for(lock,std::chrono::milliseconds(often?1:50),[&]{return cancelled || std::exchange(producer.nudged,false) || producer.worker_request || !producer.completed.empty() ||
   commands_ready(producer) || pool.answered->exchange(false) || (pool.proof_ready && pool.proof_ready(pool.proof_owner));});
 }
 bool done_locked()const{return started && std::all_of(producers.begin(),producers.end(),[](const auto& p){return !p || p->done;}) && flights.empty();}
 // The rows of the next device batch, packed; 0 after `wait_ms`, or earlier while root events wait for a caller that
 // handles them too.
 int take(int limit,double wait_ms,uint64_t* token,int* model,void** snapshot,bool events_too=true){
  if(limit<1 || limit>1024 || !std::isfinite(wait_ms) || wait_ms<0 || wait_ms>1000)throw std::runtime_error("Invalid service batch request");
  auto until=Clock::now()+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double,std::milli>(wait_ms));
  struct Listener {std::atomic<int>& count;const int one;Listener(std::atomic<int>& c,bool listens):count(c),one(listens){count+=one;}~Listener(){count-=one;}} listener(listeners,events_too);
  std::unique_lock lock(mutex);batch_rows=limit;
  const auto called=[&]{return events_too && !(events.empty() && taken.empty());};
  for(;;){
   if(!error.empty())throw std::runtime_error(error);
   if(cancelled || paused)return 0;
   if(profile_enabled)sample_admission(limit,Clock::now());
   auto* queue=flights.size()<size_t(flight_limit)?oldest():nullptr;
   if(!queue){
    if(called() || !wait_ms || done_locked() || Clock::now()>=until)return 0;
    launchable.wait_until(lock,until);continue;
   }
   const int selected=queue->rows.front()->key.model;
   const auto due=queue->rows.front()->queued+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double,std::milli>(latency_ms));
   // The device takes about as long for a small batch as for a larger one. So one that is not full waits while two others
   // are aloft: the device goes on, and this one leaves when the first of them lands. Behind a single one it waits for
   // `latency_ms`, and with none it goes at once.
   const int ahead=aloft();
   if(queue->live>=limit || !ahead || (ahead<2 && (Clock::now()>=due || (wait_ms>0 && Clock::now()>=until)))){
    std::vector<std::shared_ptr<Task>> batch;
    while(!queue->rows.empty() && int(batch.size())<limit){
     auto task=std::move(queue->rows.front());queue->rows.pop_front();if(!task->live)continue;
     task->flight=true;--queue->live;batch.push_back(std::move(task));
    }
    if(profile_enabled){++schedule[9];if(int(batch.size())>=limit)++schedule[13];
     else {++schedule[10];schedule[11]+=!ahead;schedule[12]+=Clock::now()>=due;}}
    uint64_t id=++next;flights[id].rows=batch;flight_high_water=std::max(flight_high_water,uint64_t(flights.size()));launched+=batch.size();++batches;supply();
    if(flights.size()<size_t(flight_limit) && ready_rows())launchable.notify_one();
    lock.unlock();std::vector<void*> sources;std::vector<int> rows;
    for(auto& task:batch){sources.push_back(task->representative->snapshot.get());rows.push_back(task->row);}
    auto packed=hxgp_combine(sources.data(),rows.data(),int(rows.size()),merge_cells);
    if(!packed){std::string message=gumbel::error;lock.lock();flights.erase(id);
     for(auto it=batch.rbegin();it!=batch.rend();++it){auto& task=*it;task->flight=false;
      if(task->subscribers.empty()){task->live=false;tasks.erase(task->key);}else {queue->rows.push_front(task);++queue->live;}}
     supply();
     throw std::runtime_error(message);
    }
    *token=id;*model=selected;*snapshot=packed;return int(rows.size());
   }
   // Control events do not wait for a batch that is accumulating behind
   // an existing flight. An idle queue has already dispatched above.
   if(profile_enabled)++schedule[14];
   if(called() || !wait_ms)return 0;
   if(ahead>1 || watched){if(Clock::now()>=until)return 0;launchable.wait_until(lock,until);continue;}
   // A timed wait here can end a tick of the Windows timer late, which is 16 ms.
   watched=true;const uint64_t seen=changes;lock.unlock();
   for(const auto end=std::min(due,until);changes==seen && Clock::now()<end;)std::this_thread::yield();
   lock.lock();watched=false;
  }
 }
 // The device has computed a batch, whose predictions follow.
 void landed(uint64_t id){
  {std::lock_guard lock(mutex);auto found=flights.find(id);if(found==flights.end())throw std::runtime_error("Unknown inference completion");found->second.landed=true;}
  ++changes;launchable.notify_one();
 }
 // Hands a device batch's evaluations, one per row, to every subscriber.
 void complete(uint64_t id,const std::vector<PredictionPtr>& predictions){
  std::vector<std::shared_ptr<Task>> batch;std::vector<std::shared_ptr<owner::Signal>> sleepers;
  {std::lock_guard lock(mutex);auto found=flights.find(id);
   if(found==flights.end())throw std::runtime_error("Unknown inference completion");
   if(predictions.size()!=found->second.rows.size())throw std::runtime_error("Invalid inference outputs");
   batch=std::move(found->second.rows);flights.erase(found);
   for(size_t i=0;i<batch.size();++i){auto& task=batch[i];
    for(auto& s:task->subscribers){finish_row(s,predictions[i]);++delivered;}
    task->live=false;tasks.erase(task->key);
   }
   supply();
   for(auto& p:producers)if(p && !p->completed.empty())sleepers.push_back(p->signal);
   if(done_locked())news.notify_all();
  }
  for(auto& signal:sleepers)signal->wake.notify_one();
  ++changes;launchable.notify_one();
 }
 size_t rows(uint64_t id){
  std::lock_guard lock(mutex);auto found=flights.find(id);if(found==flights.end())throw std::runtime_error("Unknown inference completion");
  return found->second.rows.size();
 }
 void abort(uint64_t id){complete(id,std::vector<PredictionPtr>(rows(id),std::make_shared<Prediction>()));}
 void join(){
  cancel();for(auto& p:producers)if(p && p->thread.joinable())p->thread.join();
  {std::lock_guard lock(mutex);if(!flights.empty())throw std::runtime_error("Fence and complete service batches before joining");reclaim_stop=true;waste.notify_all();}
  if(reclaimer.joinable())reclaimer.join();
  std::lock_guard lock(mutex);joined=true;
 }
};
inline void Producer::run()noexcept{
 std::vector<uint64_t> active;
 // Supply clocks: this thread's wall, its waits for work and its CPU time.
 auto mark=Clock::now();uint64_t cpu=thread_cpu_ns();
 auto clocks=[&](uint64_t waited){
  auto now=Clock::now();uint64_t used=thread_cpu_ns();
  broker.producer_wall_ns+=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(now-mark).count());
  broker.producer_wait_ns+=waited;broker.producer_cpu_ns+=used-cpu;mark=now;cpu=used;
 };
 try{
  active.resize(pool.games.size());std::vector<uint64_t> retiring(pool.games.size()),progress_passes(pool.games.size());
  while(!broker.cancelled && (broker.continuous || pool.admit())){
   auto inbox=broker.inbox(*this);
   if(const int count=inbox.workers){
    // The preceding graph/feed phase has joined. Caller threads never resize
    // worker storage while selection or installation is using it.
    if(!hxgf_workers(pool.feed,count,[](void* tree)->void*{return static_cast<gumbel::Tree*>(tree)->state.get();}))throw std::runtime_error(gumbel::error);
    pool.host_workers=count;broker.workers_ready(*this);
   }
   auto burst_start=broker.profile_enabled?Clock::now():Clock::time_point{};
   bool burst_proof=broker.profile_enabled && pool.proof_ready && pool.proof_ready(pool.proof_owner);
   for(auto& completion:inbox.completions){
    // Joined neural install phases and this producer are the graph's only
    // writers. Collect urgent facts/endpoints without frontier admission or
    // waiting for a running solver. Late predictions retain their leases.
    if(broker.interleave_feedback && pool.proof_collect && pool.proof_ready && pool.proof_ready(pool.proof_owner)){
     auto start=broker.profile_enabled?Clock::now():Clock::time_point{};
     auto proofs=pool.proof_collect(pool.proof_owner);broker.collected(start,proofs);
    }
    auto install_start=broker.profile_enabled?Clock::now():Clock::time_point{};
    bool install_proof=broker.profile_enabled && pool.proof_ready && pool.proof_ready(pool.proof_owner);
    auto& job=completion.job;std::vector<uint64_t> ids;std::vector<PredictionPtr> predictions;
    for(int row:completion.rows){ids.push_back(job->ids[row]);predictions.push_back(job->results[row]);}
    if(!ids.empty()){
     pool.install(ids,predictions);
     broker.installed(int(ids.size()),install_start,completion.published,install_proof);
    }
    if(completion.finished)std::erase(outstanding,job);
   }
   broker.installed_burst(inbox.completions.size(),burst_start,burst_proof);
    for(auto& command:inbox.commands){
     progress_passes[command.game]=0;
    if(broker.cancelled){
     if(command.kind!=1 && (command.work || command.ms))
      broker.publish(*this,command.game,command.token,unsearched(command));
     continue;
    }
    if(command.kind==1){
     pool.games[command.game]->stop();
     if(pool.proof_retarget)pool.proof_retarget(pool.proof_owner,command.game);
     retiring[command.game]=command.token;continue;
    }
    if(command.kind==2){
     gumbel::Tree source(command.seed,command.replacement);source.shared=source.graph=true;source.configure(command.settings);
     std::vector<Cell> history;for(size_t i=0;i<command.cells.size();i+=2)history.push_back({command.cells[i],command.cells[i+1]});source.root_at(history);
     auto retired=pool.replace(command.game,source,command.samples,command.views,command.work,command.ms,command.noise,command.concentration,command.temperature,command.seed);
     broker.reclaim_owner(*this,std::move(retired));
     auto& o=*pool.games[command.game];
     if(command.ms){o.started=command.queued;if(o.expired()){o.deadline=true;o.stop();}}
     if(!command.work && !command.ms){
      int producer=index;
      broker.publish(*this,command.game,command.token,"{\"kind\":\"replaced\",\"producer\":"+std::to_string(producer)+",\"model\":"+std::to_string(model)+",\"game\":"+std::to_string(command.game)+",\"token\":"+std::to_string(command.token)+'}');
     }else active[command.game]=command.token;
     continue;
    }
    auto& o=*pool.games[command.game];o.sample_limit=command.samples;o.max_views=command.views;
    if(command.in_flight>=0)o.views[0].tree->in_flight=command.in_flight;
    auto& limit=o.views[0].tree->limit;const size_t standing=limit;if(command.keep>=0)limit=size_t(std::max(1,command.keep));
    o.views[0].tree->root_noise=command.noise;o.views[0].tree->root_concentration=command.concentration;o.views[0].tree->root_temperature=command.temperature;
    pool.retarget(command.game,command.cells.data(),int(command.cells.size()/2),command.work,command.ms);limit=standing;
    // Queueing and root preparation consume this command's clock. An expired
    // prepared root is stopped before either proof or neural frontier admission.
    if(command.ms){o.started=command.queued;if(o.expired()){o.deadline=true;o.stop();}}
    active[command.game]=command.token;
   }
   if(broker.cancelled)break;
   uint64_t pause_token=0;bool neural=broker.admission(pause_token);
   int progress=pool.step(neural);
   for(auto& job:outstanding)for(size_t row=0;row<job->ids.size();++row){
    if(job->installed[row])continue;
    int remaining=hxgf_retire(pool.feed,job->ids[row]);if(remaining<0)throw std::runtime_error(gumbel::error);
    if(!remaining)broker.withdraw(job,int(row));
   }
   for(size_t i=0;i<retiring.size();++i)if(retiring[i]){
    const char* effort=pool.proof_owner?hxp_release(pool.proof_owner,int(i)):"[]";
    if(!effort)continue;
    int producer=index;
    std::string event="{\"kind\":\"released\",\"producer\":"+std::to_string(producer)+",\"model\":"+std::to_string(model)+",\"game\":"+std::to_string(i)+",\"token\":"+std::to_string(retiring[i])+",\"effort\":"+effort+'}';
    broker.publish(*this,int(i),retiring[i],std::move(event),true);retiring[i]=0;progress=1;
   }
   if(broker.continuous)for(size_t i=0;i<active.size();++i)if(active[i] && pool.games[i]->stopped){
    auto token=active[i];auto event=result(int(i),token);active[i]=0;broker.publish(*this,int(i),token,std::move(event));progress=1;
   }
   if(broker.profile_enabled && neural && !pool.stopped && int(outstanding.size())>=broker.pending)broker.snapshot_gate(hxgf_queued(pool.feed));
   // Export work already prepared by the joined owner phase without running
   // another proof/selection pass for each available snapshot slot.
   while(neural && int(outstanding.size())<broker.pending && !pool.stopped && !broker.cancelled && !this->retiring){
    neural=broker.admission(pause_token);if(!neural)break;
    bool proof_changed=false;
    if(pool.proof_collect && pool.proof_ready && pool.proof_ready(pool.proof_owner)){
     auto start=broker.profile_enabled?Clock::now():Clock::time_point{};
     auto proofs=pool.proof_collect(pool.proof_owner);broker.collected(start,proofs);proof_changed=proofs!=0;
    }
    bool any_active=false;
    for(size_t i=0;i<pool.games.size();++i){
     auto& game=pool.games[i];
     if(!game->stopped && proof_changed){
      auto& root=*game->views[0].tree;root.proof_root();
      if(root.board.winner>=0 || (root.root->expanded && root.root->exact_winner>=0))game->stop();
     }
     if(!game->stopped && game->expired()){game->deadline=true;game->stop();}
     if(game->stopped && broker.continuous && active[i]){
      auto token=active[i];auto event=result(int(i),token);active[i]=0;broker.publish(*this,int(i),token,std::move(event));progress=1;
     }
     any_active|=!game->stopped;
    }
    pool.stopped=!any_active;if(pool.stopped)break;
    int64_t layout[2];if(!hxgf_layout(pool.feed,broker.quantum,layout))throw std::runtime_error(gumbel::error);
    int count=int(layout[0]);if(!count)break;
     auto job=std::make_shared<Job>();job->owner=shared_from_this();job->ids.resize(count);job->results.resize(count);job->installed.resize(count);job->remaining=count;
     std::vector<void*> trees(count);std::vector<int> requests(count);
     if(!hxgf_take(pool.feed,count,job->ids.data(),trees.data(),requests.data(),nullptr,nullptr,0))throw std::runtime_error(gumbel::error);
     job->snapshot.reset(hxgp_new_rect(trees.data(),requests.data(),count,0));if(!job->snapshot)throw std::runtime_error(gumbel::error);
     job->keys.reserve(count);for(auto id:job->ids)job->keys.push_back(feeding::task_context(pool.feed,id));
     outstanding.push_back(job);broker.enqueue(job);progress=1;
   }
   if(broker.progress_enabled)for(size_t i=0;i<active.size();++i)if(active[i]){
    auto& root=pool.games[i]->views[0];
    if(root.passes && uint64_t(root.passes)!=progress_passes[i]){
     uint64_t sequence;
     {std::lock_guard lock(broker.mutex);sequence=progress_sequence[i]+1;}
     auto event=result(int(i),active[i],sequence);
     progress_passes[i]=root.passes;broker.publish_progress(*this,int(i),sequence,std::move(event));
    }
   }
   broker.acknowledge(*this,pause_token);
   if(this->retiring && outstanding.empty())break;
   uint64_t waited=0;
   if(!progress){auto start=Clock::now();broker.wait(*this);waited=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count());}
   clocks(waited);
  }
 }catch(const std::exception& e){broker.fail(e.what());}catch(...){broker.fail("Native inference producer failed");}
 try{
  pool.stop();
  // Joined owner phases are the only graph writers. Publish their final choice
  // before slow proof drainage or device snapshot cleanup, exactly once.
  if(broker.continuous){
    for(size_t i=0;i<active.size();++i)if(active[i]){
     auto token=active[i];auto event=result(int(i),token);
     active[i]=0;broker.publish(*this,int(i),token,std::move(event));
    }
    std::deque<Command> waiting;
    {std::lock_guard lock(broker.mutex);waiting.swap(commands);}
    for(auto& c:waiting)if(c.kind!=1 && (c.work || c.ms))
     broker.publish(*this,c.game,c.token,unsearched(c));
  }
  if(pool.proof_owner){hxp_cancel(pool.proof_owner);if(!hxp_drain(pool.proof_owner))throw std::runtime_error(gumbel::error);}
  for(auto& job:outstanding)for(size_t row=0;row<job->ids.size();++row)broker.withdraw(job,int(row));
  // GPU readers own copied snapshots, never this feed's trees or request table.
  if(!hxgf_abandon_all(pool.feed))throw std::runtime_error(gumbel::error);
 }catch(const std::exception& e){broker.fail(e.what());}catch(...){broker.fail("Native producer teardown failed");}
  {std::lock_guard lock(broker.mutex);completed.clear();outstanding.clear();for(auto& frame:progress)frame={};
  broker.retirement_reserved-=retirement_reserved;retirement_reserved=0;done=true;broker.room();
 }++broker.changes;broker.launchable.notify_all();broker.news.notify_all();
}
inline RootEvent Producer::unsearched(const Command& command){
 // This command never became a root. Its completion must carry its own history,
 // not statistics or actions borrowed from the previous generation.
 std::ostringstream out;
 bool expired=command.ms>0 && std::chrono::duration<double,std::milli>(broker.stop_time()-command.queued).count()>=command.ms;
 out<<"{\"producer\":"<<index<<",\"model\":"<<model<<",\"game\":"<<command.game<<",\"token\":"<<command.token<<",\"error\":\""<<(expired?"deadline":"cancelled")<<"\",\"history\":[";
 for(size_t i=0;i<command.cells.size();i+=2){if(i)out<<',';out<<'['<<command.cells[i]<<','<<command.cells[i+1]<<']';}
 out<<"]}";return out.str();
}
// Copy a complete winning turn while the producer owns the graph. No consumer
// needs to re-root mutable search or ask the network for a certified second stone.
inline std::vector<Cell> winning_turn(owner::Owner& owner,Cell first){
 auto& t=*owner.views[0].tree;auto& root=*t.root;const int side=t.board.player;
 if(root.exact_winner!=side)return {};
 if(const int i=root.find(first);i<0 || root.state(i).exact_winner!=side)return {};
 auto& after=t.board;if(!after.legal(first))return {};Restore restore(after);after.make(first);
 if(after.winner>=0 || after.player!=side)return {first};
 if(after.remaining!=1)return {};
 for(auto& completion:after.completions(side,1))if(completion.size()==1 && after.legal(completion[0]))return {first,completion[0]};
 auto found=owner.game->outcomes.find(gumbel::keys(after).first);
 if(found==owner.game->outcomes.end() || found->second.player!=side || found->second.winner!=side)return {};
 const gumbel::EdgeProof* second=nullptr;
 for(auto& e:found->second.edges)if(e.winner==side && after.legal(gumbel::cell(e.action)) && (!second || e.distance<second->distance))second=&e;
 return second?std::vector<Cell>{first,gumbel::cell(second->action)}:std::vector<Cell>{};
}
inline RootEvent Producer::result(int index,uint64_t token,uint64_t sequence){
 auto build_start=broker.progress_enabled?Clock::now():Clock::time_point{};
 auto& o=*pool.games[index];auto& t=*o.views[0].tree;t.proof_root();auto& n=*t.root;
 // Only the owner reads root clocks. Late owner work or teardown must not turn
 // an explicit stop into a deadline, including when cancellation is repeated.
 if(!sequence && o.stopped && broker.cancelled)
  o.deadline=o.time_limit_ms>0 && std::chrono::duration<double,std::milli>(broker.stop_time()-o.started).count()>=o.time_limit_ms;
 auto finish=[&](RootEvent result){
  if(broker.progress_enabled){result.built=Clock::now();result.timing("result_build_ms",std::chrono::duration<double,std::milli>(result.built-build_start).count());result.timing("result_ready_elapsed_ms",o.elapsed());}
  return result;
 };
 if(pool.failed[index] || (!n.expanded && o.stopped)){
  int producer=this->index;
  std::string reason=pool.failed[index]?"span":o.deadline?"deadline":"cancelled";
  std::string out="{\"producer\":"+std::to_string(producer)+",\"model\":"+std::to_string(model)+",\"game\":"+std::to_string(index)+",\"token\":"+std::to_string(token)+",\"error\":\""+reason+"\",\"history\":[";
   for(size_t i=0;i<o.focus.size();++i){if(i)out+=',';out+='['+std::to_string(o.focus[i].q)+','+std::to_string(o.focus[i].r)+']';}return finish(out+"]}");
 }
 if(!n.expanded || !n.size())throw std::runtime_error("Continuous root has no legal search result");
 t.renew(n);int ignored=0;auto q=t.completed_q(n,ignored);
 auto weights=o.policy();
 int64_t action[2];if(!o.choice(action))throw std::runtime_error("Continuous root cannot select a move");
 double raw=o.root_raw;bool raw_known=o.root_raw_known;const auto prefixes=gumbel::prefix_keys(o.focus);auto key=prefixes.back().second;
 int producer=this->index;
 std::ostringstream out;out<<std::setprecision(17);
 auto cells=[&](const std::vector<Cell>& h){out<<'[';for(size_t j=0;j<h.size();++j){if(j)out<<',';out<<'['<<h[j].q<<','<<h[j].r<<']';}out<<']';};
  out<<"{\"producer\":"<<producer<<",\"model\":"<<model<<",\"game\":"<<index<<",\"token\":"<<token<<",\"history\":";cells(o.focus);
 if(sequence)out<<",\"kind\":\"progress\",\"snapshot_sequence\":"<<sequence<<",\"comparison_passes\":"<<o.views[0].passes<<",\"credit_source\":\"completed_comparisons\"";
 out<<",\"action\":["<<action[0]<<','<<action[1]<<"],\"exact_winner\":"<<n.exact_winner<<",\"proof_plies\":"<<n.distance<<",\"completed\":"<<o.completed<<",\"issued\":"<<o.issued<<",\"root_completed\":"<<o.views[0].completed<<",\"elapsed_ms\":"<<o.elapsed()<<",\"node_value\":"<<n.evaluation()<<",\"mean_value\":"<<n.q<<",\"network_value\":";
 if(raw_known)out<<raw;else out<<"null";
 RootEvent result;result.has_edges=true;result.edges.reserve(9*size_t(n.size()));
 for(int i=0;i<n.size();++i){const auto& e=n.state(i);const Cell move=n.action(i);
  result.edges.insert(result.edges.end(),{double(move.q),double(move.r),n.logit(i),q[i],t.value(n,e),weights[i],double(e.visits),double(o.direct_credit(size_t(i))),double(e.eligible)});}
 out<<",\"winning_turn\":";cells(winning_turn(o,{action[0],action[1]}));
 out<<",\"solver_generation\":"<<(pool.proof_owner?hxp_generation(pool.proof_owner,index):0)<<",\"context\":["<<key.a<<','<<key.b<<"],\"exact_prefixes\":[";size_t count=0;
 for(size_t ply=0;ply<o.focus.size();++ply){auto fact=o.game->outcomes.find(prefixes[ply].first);if(fact!=o.game->outcomes.end()){
  if(count++)out<<',';out<<'['<<ply<<','<<fact->second.winner<<','<<fact->second.distance<<",[";size_t actions=0;
  for(auto& edge:fact->second.edges)if(edge.winner==fact->second.winner && edge.distance==fact->second.distance){if(actions++)out<<',';out<<'['<<edge.action.q<<','<<edge.action.r<<']';}out<<"]]";}}
 // Two positions from within a search of some size, which self-play searches by themselves (dense_selfplay.Branches).
 out<<"],\"drawn\":[";
 if(!sequence && n.exact_winner<0 && o.views[0].completed>=64){
  std::mt19937_64 from(key.a^token);size_t listed=0;
  for(int i=0;i<2;++i)if(const auto [way,winner]=t.draw(from);!way.empty()){if(listed++)out<<',';out<<'['<<winner<<',';cells(way);out<<']';}
 }
 out<<"]}";result.text=out.str();
 return finish(std::move(result));
}
}
extern "C" {
HX_API void* hxb_new(int quantum,int pending,int merge,double latency){try{return new inference::Broker(quantum,pending,merge,latency);}catch(const std::exception& e){gumbel::error=e.what();return nullptr;}}
HX_API int hxb_ready_rows(void* p,int rows){try{auto& b=*static_cast<inference::Broker*>(p);if(b.started || rows<0 || rows>16384)throw std::runtime_error("Set the ready-row limit to 0..16384 before starting");b.ready_row_limit=rows;return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxb_flights(void* p,int count){try{static_cast<inference::Broker*>(p)->configure_flights(count);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API void hxb_flight_stats(void* p,uint64_t* out){auto& b=*static_cast<inference::Broker*>(p);std::lock_guard lock(b.mutex);
 std::array<uint64_t,3> values{uint64_t(b.flight_limit),b.flight_high_water,uint64_t(b.pending)};std::copy(values.begin(),values.end(),out);}
HX_API int hxb_profile(void* p,int enabled){try{static_cast<inference::Broker*>(p)->configure_profile(enabled!=0);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxb_feedback(void* p,int enabled){try{static_cast<inference::Broker*>(p)->configure_feedback(enabled!=0);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxb_progress(void* p,int enabled){try{static_cast<inference::Broker*>(p)->configure_progress(enabled!=0);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxb_progress_rows(void* p,int producer,int game,uint64_t token,uint64_t after,const char** text,const double** edges,int* count){try{return static_cast<inference::Broker*>(p)->progress_rows(producer,game,token,after,text,edges,count)?1:0;}catch(const std::exception& e){gumbel::error=e.what();return -1;}}
// out: steady-clock now, starved, unflown and backlog ns, ready rows, oldest ready row age ns, flights,
// producer wall, wait and thread CPU ns. Clocks are cumulative; callers difference two readings.
HX_API void hxb_supply(void* p,uint64_t* out){auto& b=*static_cast<inference::Broker*>(p);std::lock_guard lock(b.mutex);auto now=inference::Clock::now();b.supply(now);
 uint64_t rows=0,age=0;for(auto& [model,queue]:b.ready)rows+=queue.live;
 if(auto* queue=b.oldest())age=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(now-queue->rows.front()->queued).count());
 std::array<uint64_t,10> v{uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count()),b.starved_ns,b.unflown_ns,b.backlog_ns,rows,age,uint64_t(b.flights.size()),
  b.producer_wall_ns.load(),b.producer_wait_ns.load(),b.producer_cpu_ns.load()};std::copy(v.begin(),v.end(),out);}
HX_API void hxb_schedule_stats(void* p,uint64_t* out){auto& b=*static_cast<inference::Broker*>(p);std::lock_guard lock(b.mutex);out[0]=b.profile_enabled;std::copy(b.schedule.begin(),b.schedule.end(),out+1);}
HX_API int hxb_attach(void* p,void* pool,int model){try{return static_cast<inference::Broker*>(p)->attach(*static_cast<owner::Pool*>(pool),model)+1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxb_detach(void* p,int producer){try{static_cast<inference::Broker*>(p)->detach(producer);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxb_model_pending(void* p,int model){return static_cast<inference::Broker*>(p)->model_pending(model);}
HX_API int hxb_workers(void* p,int producer,int count){try{static_cast<inference::Broker*>(p)->workers(producer,count);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxb_reclaim_ready(void* p){return static_cast<inference::Broker*>(p)->reclaim_ready();}
HX_API int hxb_reclaim(void* p,void* pool){try{static_cast<inference::Broker*>(p)->reclaim(static_cast<owner::Pool*>(pool));return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API void hxb_reclaim_stats(void* p,uint64_t* out){auto& b=*static_cast<inference::Broker*>(p);std::lock_guard lock(b.mutex);std::array<uint64_t,4> values{uint64_t(b.garbage.size()),uint64_t(b.reclaiming),b.reclaimed,b.reclaim_ns};std::copy(values.begin(),values.end(),out);}
HX_API void hxb_owner_reclaim_stats(void* p,uint64_t* out){auto& b=*static_cast<inference::Broker*>(p);std::lock_guard lock(b.mutex);
 std::array<uint64_t,6> values{uint64_t(std::count_if(b.garbage.begin(),b.garbage.end(),[](const auto& r){return bool(r.game);})),uint64_t(b.reclaiming_owner),b.reclaimed_owners,b.owner_reclaim_ns,uint64_t(b.retirement_reserved),b.retirement_deferred};std::copy(values.begin(),values.end(),out);}
HX_API int hxb_start(void* p,double ms){try{static_cast<inference::Broker*>(p)->start(ms);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxb_continuous(void* p){auto& b=*static_cast<inference::Broker*>(p);if(b.started){gumbel::error="Configure continuous mode before starting";return 0;}b.continuous=true;return 1;}
HX_API int hxb_retarget(void* p,int producer,int game,uint64_t expected,const int64_t* cells,int count,uint64_t work,double ms,int samples,int views,double noise,double concentration,double temperature,int in_flight,int keep){try{static_cast<inference::Broker*>(p)->retarget(producer,game,expected,cells,count,work,ms,samples,views,noise,concentration,temperature,nullptr,nullptr,0,in_flight,keep);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxb_release(void* p,int producer,int game,uint64_t expected){try{static_cast<inference::Broker*>(p)->release(producer,game,expected);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxb_replace(void* p,int producer,int game,uint64_t expected,void* source,const char* version,const int64_t* cells,int count,uint64_t work,double ms,int samples,int views,double noise,double concentration,double temperature,uint64_t seed){try{if(!source)throw std::runtime_error("Missing replacement graph");static_cast<inference::Broker*>(p)->retarget(producer,game,expected,cells,count,work,ms,samples,views,noise,concentration,temperature,static_cast<gumbel::Tree*>(source),version,seed);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxb_wait_event(void* p,double ms){return static_cast<inference::Broker*>(p)->wait_event(ms);}
HX_API const char* hxb_event(void* p){try{return static_cast<inference::Broker*>(p)->event();}catch(const std::exception& e){gumbel::error=e.what();return nullptr;}}
// Borrowed immutable storage lasts until the next event or service destruction.
// Copy it before continuing. count=-1 denotes a metadata-only lifecycle/error.
HX_API int hxb_event_rows(void* p,const char** text,const double** edges,int* count){try{return static_cast<inference::Broker*>(p)->event_rows(text,edges,count)?1:0;}catch(const std::exception& e){gumbel::error=e.what();return -1;}}
HX_API int hxb_pause(void* p,int paused){try{static_cast<inference::Broker*>(p)->pause(paused!=0);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxb_paused(void* p){try{return static_cast<inference::Broker*>(p)->fenced();}catch(const std::exception& e){gumbel::error=e.what();return -1;}}
HX_API uint64_t hxb_installed(void* p){return static_cast<inference::Broker*>(p)->installed_messages;}
HX_API void hxb_cancel(void* p){static_cast<inference::Broker*>(p)->cancel();}
HX_API int hxb_take(void* p,int limit,double wait,uint64_t* token,int* model,void** snapshot){try{return static_cast<inference::Broker*>(p)->take(limit,wait,token,model,snapshot);}catch(const std::exception& e){gumbel::error=e.what();return -1;}}
// As hxb_take, for a caller that does not handle root events.
HX_API int hxb_take_rows(void* p,int limit,double wait,uint64_t* token,int* model,void** snapshot){try{return static_cast<inference::Broker*>(p)->take(limit,wait,token,model,snapshot,false);}catch(const std::exception& e){gumbel::error=e.what();return -1;}}
// Says that the device has computed a taken batch, whose predictions are still to be decoded, so that the next one may leave.
HX_API int hxb_landed(void* p,uint64_t token){try{static_cast<inference::Broker*>(p)->landed(token);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
// Completes a taken batch from its own decoded rows, or from arrays laid out like hxgp_outputs.
HX_API int hxb_complete_rows(void* p,uint64_t token,void* batch){try{static_cast<inference::Broker*>(p)->complete(token,packing::predictions(batch));return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxb_complete(void* p,uint64_t token,const int64_t* offsets,const int64_t* actions,const double* logits,const double* values){try{
 auto& b=*static_cast<inference::Broker*>(p);if(!offsets || offsets[0]!=0)throw std::runtime_error("Invalid inference outputs");
 std::vector<feeding::PredictionPtr> predictions(b.rows(token));
 for(size_t i=0;i<predictions.size();++i){const int64_t first=offsets[i],size=offsets[i+1]-first;
  if(size<0)throw std::runtime_error("Invalid inference outputs");
  predictions[i]=size?feeding::listed(actions+2*first,logits+first,values+first,size):std::make_shared<feeding::Prediction>();
 }
 b.complete(token,predictions);return 1;
}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxb_abort(void* p,uint64_t token){try{static_cast<inference::Broker*>(p)->abort(token);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxb_done(void* p){auto& b=*static_cast<inference::Broker*>(p);std::lock_guard lock(b.mutex);if(!b.error.empty()){gumbel::error=b.error;return -1;}return b.done_locked();}
HX_API int hxb_join(void* p){try{static_cast<inference::Broker*>(p)->join();return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxb_free(void* p){auto& b=*static_cast<inference::Broker*>(p);if(b.started && !b.joined){gumbel::error="Join the native inference service before freeing it";return 0;}for(auto& producer:b.producers)if(producer){auto& pool=producer->pool;if(pool.proof_listen)pool.proof_listen(pool.proof_owner,{});pool.listen({});pool.inference_owner=nullptr;}delete &b;return 1;}
HX_API void hxb_stats(void* p,uint64_t* out){auto& b=*static_cast<inference::Broker*>(p);std::lock_guard lock(b.mutex);
 std::array<uint64_t,10> v{b.created,b.coalesced,b.launched,b.delivered,b.withdrawn,b.batches,b.high_water,uint64_t(b.tasks.size()),uint64_t(b.flights.size()),uint64_t(std::count_if(b.producers.begin(),b.producers.end(),[](const auto& p){return p && !p->done;}))};std::copy(v.begin(),v.end(),out);
}
}

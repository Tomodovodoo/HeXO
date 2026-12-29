#pragma once
#include "threat_solver.hpp"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace gumbel {
// A question to the threat solver and, once it is done, the answer, which depends on nothing but the question.
struct Study {
 enum State {waiting,taken,done};
 static constexpr int bits=9;   // of the table of a solver that answers
 std::vector<Cell> history;int player=0,remaining=1;hexo::threat::Budget budget;hexo::threat::Report report;
 std::atomic<int> state=waiting;
 bool take(){int expected=waiting;return state.compare_exchange_strong(expected,taken);}
 void answer(hexo::threat::Solver& solver){
  solver.clear_table();solver.sync(history);report=solver.analyse(player,remaining,budget);state.store(done,std::memory_order_release);
 }
};
// Threads that answer such questions for a search with a thread to itself, while the network evaluates the positions.
class Scouts {
 std::mutex mutex;std::condition_variable wake;std::deque<std::shared_ptr<Study>> open;int asleep=0;
 void work(){
  hexo::threat::Solver solver(Study::bits);
  for(std::shared_ptr<Study> study;;){
   {std::unique_lock lock(mutex);++asleep;wake.wait(lock,[&]{return !open.empty();});--asleep;study=std::move(open.front());open.pop_front();}
   if(study->take())study->answer(solver);
  }
 }
public:
 // The threads never end, so the object has to live as long as the process.
 explicit Scouts(int count){for(int i=0;i<count;++i)std::thread([this]{work();}).detach();}
 Scouts(const Scouts&)=delete;Scouts& operator=(const Scouts&)=delete;
 // Those of this process: a quarter of its processors but at most four, or null on a small machine.
 static Scouts* common(){
#ifdef __EMSCRIPTEN__
  return nullptr;
#else
  static Scouts* const scouts=[]{const int count=int(std::min(4u,std::thread::hardware_concurrency()/4));return count?new Scouts(count):nullptr;}();
  return scouts;
#endif
 }
 void ask(std::shared_ptr<Study> study){
  bool sleeper;{std::lock_guard lock(mutex);open.push_back(std::move(study));sleeper=asleep;}
  if(sleeper)wake.notify_one();
 }
 // Hands over the report on a question: from the thread that has taken it, else from `solver` here and now.
 static hexo::threat::Report report(Study& study,hexo::threat::Solver& solver){
  if(study.take())study.answer(solver);
  while(study.state.load(std::memory_order_acquire)!=Study::done)std::this_thread::yield();
  return std::move(study.report);
 }
};
}

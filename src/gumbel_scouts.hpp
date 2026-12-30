#pragma once
#include "threat_solver.hpp"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace gumbel {
// A solver on loan for a question of many nodes. Its table grows to 4 MB if need be, and making one takes longer than most
// answers, so it comes back afterwards. A process gets as many as its threads need at once.
class Loan {
 struct Shelf {std::mutex mutex;std::vector<std::unique_ptr<hexo::threat::Solver>> solvers;};
 static Shelf& shelf(){static Shelf& all=*new Shelf;return all;}   // threads may outlive the static objects of a library
 std::unique_ptr<hexo::threat::Solver> solver;
public:
 Loan(){
  auto& all=shelf();
  {std::lock_guard lock(all.mutex);if(!all.solvers.empty()){solver=std::move(all.solvers.back());all.solvers.pop_back();}}
  if(solver)solver->clear_table();else solver=std::make_unique<hexo::threat::Solver>(10,16);
 }
 ~Loan(){auto& all=shelf();std::lock_guard lock(all.mutex);all.solvers.push_back(std::move(solver));}
 Loan(const Loan&)=delete;Loan& operator=(const Loan&)=delete;
 hexo::threat::Solver& operator*()const{return *solver;}
};
// A question to the threat solver and, once it is done, the answer, which depends on nothing but the question.
struct Study {
 enum State {waiting,taken,done};
 static constexpr int bits=9;   // of the table of a solver that answers
 std::vector<Cell> history;int player=0,remaining=1;hexo::threat::Budget budget;hexo::threat::Report report;
 bool attack=false;             // asks only whether the player wins by force, with many nodes
 std::function<void()> told;    // called once it is done
 std::atomic<int> state=waiting;
 bool take(){int expected=waiting;return state.compare_exchange_strong(expected,taken);}
 void answer(hexo::threat::Solver& solver){
  if(attack){const Loan large;(*large).sync(history);report=(*large).attack(player,remaining,budget.attack);}
  else {solver.clear_table();solver.sync(history);report=solver.analyse(player,remaining,budget);}
  state.store(done,std::memory_order_release);
 }
 bool answered()const {return state.load(std::memory_order_acquire)==done;}
};
// Threads that answer such questions while the network evaluates the positions of a search with a thread to itself, and that
// take the last look (Owner::confirm) for games that share theirs.
class Scouts {
 std::mutex mutex;std::condition_variable wake;std::deque<std::shared_ptr<Study>> open;int asleep=0;
 void work(){
  hexo::threat::Solver solver(Study::bits);
  for(std::shared_ptr<Study> study;;){
   {std::unique_lock lock(mutex);++asleep;wake.wait(lock,[&]{return !open.empty();});--asleep;study=std::move(open.front());open.pop_front();}
   if(study->take()){study->answer(solver);if(study->told)study->told();}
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
  while(!study.answered())std::this_thread::yield();
  return std::move(study.report);
 }
};
}

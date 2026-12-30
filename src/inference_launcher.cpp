// Keeps an inference service running without the interpreter. As many threads as the broker lets batches fly at once
// each take a batch, launch it on its model's flat engine, wait for it, decode it and hand its predictions back. So one
// packs or decodes while the device computes for another, and none waits for a lock that Python threads pass around or
// for another launcher thread to wake up, which takes long on a busy machine.
#include "hexo.hpp"
#include "thread_error.hpp"
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

extern "C" {
int hxb_take_rows(void*,int,double,uint64_t*,int*,void**);
int hxb_landed(void*,uint64_t);
int hxb_complete_rows(void*,uint64_t,void*);
int hxb_abort(void*,uint64_t);
void hxb_cancel(void*);
int hxf_submit(void*,void*);
int hxf_wait(void*,int);
int hxf_collect(void*,int,int);
void hxgp_free(void*);
}

namespace launching {
using Clock=std::chrono::steady_clock;
// Computes and completes a batch that has no engine or a board too wide for its kernels: 1, or 0 when it failed.
using Fallback=int(*)(uint64_t token,int model,void* batch,int rows);

class Launcher {
 void* const broker;const int limit,flights;const Fallback fallback;
 std::mutex mutex,modules;std::condition_variable wake;
 std::vector<void*> engines;bool halted=false;std::string failure;uint64_t batches=0,full=0;
 std::vector<std::thread> threads;

 void fail(const std::string& message){
  {std::lock_guard lock(mutex);if(failure.empty())failure=message.empty()?"The inference launcher failed":message;halted=true;}
  wake.notify_all();hxb_cancel(broker);
 }
 bool compute(void* engine,uint64_t token,int model,void* batch,int rows){
  const int flight=engine?hxf_submit(engine,batch):-1;
  if(flight<0){std::lock_guard lock(modules);return fallback(token,model,batch,rows)!=0;}
  return flight && hxf_wait(engine,flight) && hxb_landed(broker,token) && hxf_collect(engine,flight,1) && hxb_complete_rows(broker,token,batch);
 }
 void run(){
#ifdef _WIN32
  // Every search waits for these threads, which sleep most of the time.
  SetThreadPriority(GetCurrentThread(),THREAD_PRIORITY_HIGHEST);
#endif
  for(;;){
   {std::lock_guard lock(mutex);if(halted)return;}
   uint64_t token=0;int model=0;void *batch=nullptr,*engine=nullptr;
   const auto began=Clock::now();const int rows=hxb_take_rows(broker,limit,2.,&token,&model,&batch);
   if(rows<0){fail(gumbel::error);return;}
   if(!rows){
    // The broker returns before the wait is over while the service is paused, cancelled or done.
    if(Clock::now()-began<std::chrono::milliseconds(1)){std::unique_lock lock(mutex);wake.wait_for(lock,std::chrono::milliseconds(1),[&]{return halted;});}
    continue;
   }
   {std::lock_guard lock(mutex);++batches;full+=rows==limit;if(size_t(model)<engines.size())engine=engines[model];}
   gumbel::error="";
   if(compute(engine,token,model,batch,rows)){hxgp_free(batch);continue;}
   const std::string message=gumbel::error;
   hxb_abort(broker,token);hxgp_free(batch);fail(message);return;
  }
 }

public:
 Launcher(void* broker_,int limit_,int flights_,Fallback fallback_):broker(broker_),limit(limit_),flights(flights_),fallback(fallback_){}
 ~Launcher(){stop();}
 void start(){for(int i=0;i<flights;++i)threads.emplace_back([this]{run();});}
 // Lands every flight and joins the threads.
 void stop(){
  {std::lock_guard lock(mutex);halted=true;}wake.notify_all();
  for(auto& t:threads)t.join();
  threads.clear();
 }
 void engine(int model,void* pointer){
  std::lock_guard lock(mutex);if(model<0)throw std::runtime_error("Invalid model of an inference launcher");
  if(size_t(model)>=engines.size())engines.resize(size_t(model)+1);
  engines[model]=pointer;
 }
 void check(){std::lock_guard lock(mutex);if(!failure.empty())throw std::runtime_error(failure);}
 void counts(uint64_t* out){std::lock_guard lock(mutex);out[0]=batches;out[1]=full;}
};
}

extern "C" {
// A launcher for batches of at most `limit` rows, `flights` at a time. The broker, the engines and the fallback, which
// one thread at a time calls, must outlive it.
HX_API void* hxl_new(void* broker,int limit,int flights,launching::Fallback fallback){return new launching::Launcher(broker,limit,flights,fallback);}
// The flat engine of a model, or null to leave its batches to the fallback. At any time.
HX_API int hxl_engine(void* p,int model,void* engine){try{static_cast<launching::Launcher*>(p)->engine(model,engine);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
HX_API int hxl_start(void* p){try{static_cast<launching::Launcher*>(p)->start();return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
// Whether it runs without a failure; 0 with the error set.
HX_API int hxl_check(void* p){try{static_cast<launching::Launcher*>(p)->check();return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
// Batches launched and those of `limit` rows.
HX_API void hxl_counts(void* p,uint64_t* out){static_cast<launching::Launcher*>(p)->counts(out);}
HX_API void hxl_stop(void* p){static_cast<launching::Launcher*>(p)->stop();}
HX_API void hxl_free(void* p){delete static_cast<launching::Launcher*>(p);}
}

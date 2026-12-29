// Keeps an inference service running without the interpreter: one thread takes batches from the broker and launches them
// on their model's flat engine, a second one waits for them in order, decodes them and hands their predictions back. So
// packing, forward and decoding overlap, and none of them waits for a lock that Python threads pass around.
#include "hexo.hpp"
#include "thread_error.hpp"
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

extern "C" {
int hxb_take_rows(void*,int,double,uint64_t*,int*,void**);
int hxb_complete_rows(void*,uint64_t,void*);
int hxb_abort(void*,uint64_t);
void hxb_cancel(void*);
int hxf_submit(void*,void*);
int hxf_collect(void*,int,int);
void hxgp_free(void*);
}

namespace launching {
// Computes and completes a batch that has no engine or a board too wide for its kernels: 1, or 0 when it failed.
using Fallback=int(*)(uint64_t token,int model,void* batch,int rows);
struct Flight { uint64_t token;void *engine,*batch;int id; };

class Launcher {
 void* const broker;const int limit;const Fallback fallback;
 std::mutex mutex;std::condition_variable wake;
 std::vector<void*> engines;std::deque<Flight> flights;
 bool halted=false,landed=false;   // `landed`: no flight will follow
 std::string failure;uint64_t batches=0,full=0;
 std::thread launcher,collector;

 void fail(const std::string& message){
  {std::lock_guard lock(mutex);if(failure.empty())failure=message.empty()?"The inference launcher failed":message;halted=true;}
  wake.notify_all();hxb_cancel(broker);
 }
 void launch(){
  for(;;){
   uint64_t token=0;int model=0;void *batch=nullptr,*engine=nullptr;
   {std::lock_guard lock(mutex);if(halted)break;}
   const int rows=hxb_take_rows(broker,limit,2.,&token,&model,&batch);
   if(rows<0){fail(gumbel::error);break;}
   if(!rows){std::unique_lock lock(mutex);wake.wait_for(lock,std::chrono::milliseconds(1),[&]{return halted;});continue;}
   {std::lock_guard lock(mutex);++batches;full+=rows==limit;if(size_t(model)<engines.size())engine=engines[model];}
   const int id=engine?hxf_submit(engine,batch):-1;
   if(id>0){std::lock_guard lock(mutex);flights.push_back({token,engine,batch,id});}
   else {
    std::string message;if(!id)message=gumbel::error;
    const bool done=id<0 && fallback(token,model,batch,rows);
    hxgp_free(batch);if(!done){hxb_abort(broker,token);fail(message);break;}
   }
   wake.notify_all();
  }
  {std::lock_guard lock(mutex);landed=true;}wake.notify_all();
 }
 void collect(){
  for(;;){
   Flight flight;bool usable;
   {std::unique_lock lock(mutex);wake.wait(lock,[&]{return !flights.empty() || landed;});
    if(flights.empty())return;
    flight=flights.front();flights.pop_front();usable=failure.empty();}
   if(!hxf_collect(flight.engine,flight.id,usable) || !usable || !hxb_complete_rows(broker,flight.token,flight.batch)){
    if(usable)fail(gumbel::error);
    hxb_abort(broker,flight.token);
   }
   hxgp_free(flight.batch);
  }
 }

public:
 Launcher(void* broker_,int limit_,Fallback fallback_):broker(broker_),limit(limit_),fallback(fallback_){}
 ~Launcher(){stop();}
 void start(){launcher=std::thread([this]{launch();});collector=std::thread([this]{collect();});}
 // Lands every flight and joins both threads.
 void stop(){
  {std::lock_guard lock(mutex);halted=true;}wake.notify_all();
  if(launcher.joinable())launcher.join();
  if(collector.joinable())collector.join();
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
// A launcher for batches of at most `limit` rows. The broker, the engines and the fallback must outlive it.
HX_API void* hxl_new(void* broker,int limit,launching::Fallback fallback){return new launching::Launcher(broker,limit,fallback);}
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

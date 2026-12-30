// The HexNet engines: packed search batches through the kernels of hexnet_flat.cu or hexnet_solo.cu, launched by the CUDA
// driver.
//
// submit() copies a batch's crop rectangles into pinned memory, queues every kernel on a stream of the engine's own and
// returns; collect() waits for that flight and decodes it into the batch. Neither touches Python, so a caller that
// releases its interpreter lock keeps the device fed while other threads run. The caller allocates the weights, and
// Flat's activations, in device memory and keeps them for the engine's lifetime.
//
// The driver library is resolved at run time: building needs no CUDA toolkit, and hosts without a GPU only fail when
// they construct an engine.
#include "hexo.hpp"
#include "gumbel_feed.hpp"
#include "thread_error.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

extern "C" int hxgp_rows(void*);
extern "C" const uint8_t* hxgp_crop(void*,int,int*);

namespace flat {
using Address=unsigned long long;   // CUdeviceptr
using Clock=std::chrono::steady_clock;

struct Driver {
 int (*init)(unsigned);
 int (*get_device)(int*,int);
 int (*device_attribute)(int*,int,int);
 int (*set_function_attribute)(void*,int,int);
 int (*retain)(void**,int);
 int (*release)(int);
 int (*push)(void*);
 int (*pop)(void**);
 int (*load_module)(void**,const void*);
 int (*unload_module)(void*);
 int (*get_function)(void**,void*,const char*);
 int (*launch)(void*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**);
 int (*create_stream)(void**,unsigned);
 int (*destroy_stream)(void*);
 int (*synchronize_stream)(void*);
 int (*create_event)(void**,unsigned);
 int (*destroy_event)(void*);
 int (*record_event)(void*,void*);
 int (*query_event)(void*);
 int (*synchronize_event)(void*);
 int (*allocate_host)(void**,size_t,unsigned);
 int (*free_host)(void*);
 int (*allocate)(Address*,size_t);
 int (*release_memory)(Address);
 int (*upload)(Address,const void*,size_t,void*);
 int (*download)(void*,Address,size_t,void*);
 int (*error_name)(int,const char**);

 static const Driver& get(){static const Driver driver;return driver;}
 void check(int status) const {
  if(!status)return;
  const char* name=nullptr;error_name(status,&name);
  throw std::runtime_error(std::string("CUDA driver: ")+(name?name:"unknown error"));
 }
private:
 template<class F> static void resolve(F& function,const char* name){
#ifdef _WIN32
  static HMODULE library=LoadLibraryA("nvcuda.dll");
  void* found=library?reinterpret_cast<void*>(GetProcAddress(library,name)):nullptr;
#else
  static void* library=dlopen("libcuda.so.1",RTLD_NOW);
  void* found=library?dlsym(library,name):nullptr;
#endif
  if(!found)throw std::runtime_error(std::string("The CUDA driver does not provide ")+name);
  std::memcpy(&function,&found,sizeof found);
 }
 Driver(){
  resolve(init,"cuInit");resolve(get_device,"cuDeviceGet");resolve(device_attribute,"cuDeviceGetAttribute");
  resolve(set_function_attribute,"cuFuncSetAttribute");
  resolve(retain,"cuDevicePrimaryCtxRetain");resolve(release,"cuDevicePrimaryCtxRelease_v2");
  resolve(push,"cuCtxPushCurrent_v2");resolve(pop,"cuCtxPopCurrent_v2");
  resolve(load_module,"cuModuleLoadData");resolve(unload_module,"cuModuleUnload");resolve(get_function,"cuModuleGetFunction");
  resolve(launch,"cuLaunchKernel");
  resolve(create_stream,"cuStreamCreate");resolve(destroy_stream,"cuStreamDestroy_v2");resolve(synchronize_stream,"cuStreamSynchronize");
  resolve(create_event,"cuEventCreate");resolve(destroy_event,"cuEventDestroy_v2");resolve(record_event,"cuEventRecord");
  resolve(query_event,"cuEventQuery");resolve(synchronize_event,"cuEventSynchronize");
  resolve(allocate_host,"cuMemHostAlloc");resolve(free_host,"cuMemFreeHost");
  resolve(allocate,"cuMemAlloc_v2");resolve(release_memory,"cuMemFree_v2");
  resolve(upload,"cuMemcpyHtoDAsync_v2");resolve(download,"cuMemcpyDtoHAsync_v2");resolve(error_name,"cuGetErrorName");
 }
};

constexpr int CHANNEL_BYTES=96*2,GROUPS=12,FEATURE_BYTES=32*2,CONTEXT_BYTES=4*128,REACH=5,ALIGN=256;   // hexnet_flat.cu's layout, a context of at most 128
// Bytes of a pass's logits: the policy of every cell, the far logit of every position, then each one's win and doubt.
constexpr int64_t logits(int64_t cells,int64_t positions){return 4*(cells+3*positions);}
constexpr int64_t aligned(int64_t bytes){return (bytes+ALIGN-1)/ALIGN*ALIGN;}
struct Position { uint32_t offset,height,width,remaining; };   // a table entry of either file
// The kernels' block shapes, as hexnet_flat.py compiled them, and how many cells of a batch's crops the network leaves out
// on every side.
struct Shape { int conv_cells,conv_threads,run,line_threads,inset; };

// Device buffers of one pass. Passes run in stream order, so all flights share them.
struct Arena {
 int64_t table,geo,features,trunk,inner,lines,biases,contexts,output,bytes;
 Arena(int64_t cell_limit,int64_t position_limit){
  int64_t at=0;auto take=[&](int64_t size){int64_t start=at;at+=aligned(size);return start;};
  // Uploaded in one copy: the table's count+1 entries, then the cells.
  table=take((position_limit+1)*int64_t(sizeof(Position))+cell_limit);
  geo=take(4*cell_limit);features=take(FEATURE_BYTES*cell_limit);
  trunk=take(CHANNEL_BYTES*cell_limit);inner=take(CHANNEL_BYTES*cell_limit);lines=take(CHANNEL_BYTES*cell_limit);
  biases=take(CHANNEL_BYTES*position_limit);contexts=take(CONTEXT_BYTES*position_limit);
  output=take(logits(cell_limit,position_limit));
  bytes=at;
 }
};

struct Pass { int first,count,cells,width;int64_t input,output; };   // offsets into the flight's pinned buffers

struct Flight {
 uint8_t *input=nullptr,*output=nullptr;size_t input_bytes=0,output_bytes=0;
 void *stream=nullptr;Address memory=0;size_t memory_bytes=0;   // Solo's: a stream and device memory for every flight
 void *event=nullptr,*batch=nullptr;bool busy=false;
 // The rows of the batch, the first cell of each one's part of its crop, and the width of that crop.
 std::vector<int> rows;std::vector<const uint8_t*> cells;std::vector<int> strides;std::vector<Position> positions;std::vector<Pass> passes;
};

// A frozen network on one device. A subclass lays a batch out in passes and launches one.
class Engine {
protected:
 const Driver& cuda=Driver::get();
 int device=0;void *context=nullptr,*module=nullptr;
 std::mutex mutex;std::vector<std::unique_ptr<Flight>> flights;
 int64_t batches=0,rows=0,cells=0,passes=0,submit_ns=0,wait_ns=0,decode_ns=0;
 const int inset;   // cells of a batch's crops the network leaves out on every side

 struct Current {   // The calling thread uses the device's primary context within this scope.
  const Driver& cuda;
  Current(const Driver& driver,void* context):cuda(driver){cuda.check(cuda.push(context));}
  ~Current(){void* previous;cuda.pop(&previous);}
 };
 // The stream of a flight's passes, where each one's table and cells go, and where its logits come from.
 struct Place { void* stream;Address memory,input,output; };

 template<class... Arguments> void launch(void* function,void* stream,int blocks,int threads,int shared,Arguments... arguments){
  void* pointers[]={&arguments...};
  cuda.check(cuda.launch(function,unsigned(blocks),1,1,unsigned(threads),1,1,unsigned(shared),stream,pointers,nullptr));
 }
 void* function(const char* name,int shared){
  void* found=nullptr;cuda.check(cuda.get_function(&found,module,name));
  if(shared)cuda.check(cuda.set_function_attribute(found,8,shared));   // MAX_DYNAMIC_SHARED_SIZE_BYTES, 48 KB otherwise
  return found;
 }

 // Splits the batch's encodable rows into passes; false when the kernels cannot take a row.
 virtual bool layout(Flight& flight,void* batch) const=0;
 virtual Place place(Flight& flight)=0;
 virtual void run(const Place& place,const Pass& pass)=0;

 // The part of a row's crop that the network sees; false for a row that was not encoded.
 bool board(void* batch,int row,Position& at,const uint8_t*& cells,int& stride) const {
  int extent[3];const auto* crop=hxgp_crop(batch,row,extent);if(!crop)return false;
  int height=extent[0]-2*inset,width=extent[1]-2*inset;if(height<1 || width<1)height=width=0;
  at={0,uint32_t(height),uint32_t(width),uint32_t(extent[2])};cells=crop+size_t(inset)*(extent[1]+1);stride=extent[1];return true;
 }
 // Adds a row of `size` cells to the flight's last pass, or to a new one behind it when a limit is reached.
 static void add(Flight& flight,int row,Position at,const uint8_t* cells,int stride,int size,int cell_limit,int position_limit){
  auto& passes=flight.passes;
  if(passes.empty() || passes.back().cells+size>cell_limit || passes.back().count==position_limit){
   Pass next{int(flight.rows.size()),0,0,0,0,0};
   if(!passes.empty()){const auto& p=passes.back();
    next.input=p.input+aligned((p.count+1)*int64_t(sizeof(Position))+p.cells);next.output=p.output+aligned(logits(p.cells,p.count));}
   passes.push_back(next);
  }
  auto& pass=passes.back();at.offset=uint32_t(pass.cells);
  flight.rows.push_back(row);flight.cells.push_back(cells);flight.strides.push_back(stride);flight.positions.push_back(at);
  ++pass.count;pass.cells+=size;pass.width=std::max(pass.width,int(at.width));
 }

 void reserve(uint8_t*& buffer,size_t& capacity,size_t bytes){
  if(bytes<=capacity)return;
  if(buffer){void* old=buffer;buffer=nullptr;capacity=0;cuda.check(cuda.free_host(old));}
  size_t size=1<<16;while(size<bytes)size*=2;
  void* fresh=nullptr;cuda.check(cuda.allocate_host(&fresh,size,0));buffer=static_cast<uint8_t*>(fresh);capacity=size;
 }

 Flight& available(int& id){
  for(id=0;id<int(flights.size());++id)if(!flights[id]->busy)return *flights[id];
  auto flight=std::make_unique<Flight>();cuda.check(cuda.create_event(&flight->event,1|2));   // blocking wait, no timing
  flights.push_back(std::move(flight));return *flights.back();
 }

 Engine(const void* image,int inset_,int ordinal):inset(inset_){
  cuda.check(cuda.init(0));cuda.check(cuda.get_device(&device,ordinal));cuda.check(cuda.retain(&context,device));
  try{Current current(cuda,context);cuda.check(cuda.load_module(&module,image));}
  catch(...){close(nullptr);throw;}
 }
 // Waits for the device and frees everything on it. A subclass calls it while its own members still exist.
 void close(void* stream) noexcept {
  if(!context)return;
  if(cuda.push(context)==0){
   if(stream)cuda.synchronize_stream(stream);
   for(auto& f:flights){
    if(f->stream){cuda.synchronize_stream(f->stream);cuda.destroy_stream(f->stream);}
    if(f->event)cuda.destroy_event(f->event);if(f->input)cuda.free_host(f->input);if(f->output)cuda.free_host(f->output);if(f->memory)cuda.release_memory(f->memory);
   }
   flights.clear();
   if(stream)cuda.destroy_stream(stream);
   if(module)cuda.unload_module(module);
   void* previous;cuda.pop(&previous);
  }
  cuda.release(device);context=nullptr;
 }

public:
 Engine(const Engine&)=delete;
 virtual ~Engine()=default;

 // The flight's id, or -1 when the kernels cannot take a row. The batch must outlive its flight.
 int submit(void* batch){
  std::lock_guard<std::mutex> lock(mutex);const auto began=Clock::now();
  Current current(cuda,context);
  int id;Flight& flight=available(id);
  flight.rows.clear();flight.cells.clear();flight.strides.clear();flight.positions.clear();flight.passes.clear();
  if(!layout(flight,batch))return -1;
  size_t input=0,output=0;
  if(!flight.passes.empty()){const auto& last=flight.passes.back();
   input=size_t(last.input+(last.count+1)*int64_t(sizeof(Position))+last.cells);output=size_t(last.output+logits(last.cells,last.count));}
  reserve(flight.input,flight.input_bytes,input);reserve(flight.output,flight.output_bytes,output);
  const Place at=place(flight);
  flight.batch=batch;flight.busy=true;
  try {
   for(const auto& pass:flight.passes){
    auto* table=flight.input+pass.input;auto* bytes=table+(pass.count+1)*sizeof(Position);
    std::memcpy(table,flight.positions.data()+pass.first,pass.count*sizeof(Position));
    const Position end{uint32_t(pass.cells),0,0,0};std::memcpy(table+pass.count*sizeof(Position),&end,sizeof end);
    for(int i=pass.first;i<pass.first+pass.count;++i){const auto& p=flight.positions[i];const size_t size=size_t(p.height)*p.width;auto* to=bytes+p.offset;
     if(!inset)std::memcpy(to,flight.cells[i],size);
     else for(uint32_t y=0;y<p.height;++y)std::memcpy(to+size_t(y)*p.width,flight.cells[i]+size_t(y)*flight.strides[i],p.width);
     const size_t end=i+1<pass.first+pass.count?flight.positions[i+1].offset:pass.cells;std::memset(to+size,0,end-p.offset-size);}
    cuda.check(cuda.upload(at.input,table,(pass.count+1)*sizeof(Position)+pass.cells,at.stream));
    run(at,pass);
    cuda.check(cuda.download(flight.output+pass.output,at.output,size_t(logits(pass.cells,pass.count)),at.stream));
    cells+=pass.cells;
   }
   cuda.check(cuda.record_event(flight.event,at.stream));
  } catch(...){
   // Queued work may still use the pinned buffers.
   cuda.synchronize_stream(at.stream);flight.busy=false;throw;
  }
  ++batches;rows+=int64_t(flight.rows.size());passes+=int64_t(flight.passes.size());
  submit_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-began).count();
  return id;
 }

 bool ready(int id){
  void* event=claim(id).event;Current current(cuda,context);
  const int status=cuda.query_event(event);if(status==600)return false;   // CUDA_ERROR_NOT_READY
  cuda.check(status);return true;
 }

 void wait(int id){
  void* event=claim(id).event;const auto began=Clock::now();
  {Current current(cuda,context);cuda.check(cuda.synchronize_event(event));}
  std::lock_guard<std::mutex> lock(mutex);wait_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-began).count();
 }

 // Waits for the flight, then decodes it into its batch unless it is abandoned, and frees it.
 void collect(int id,bool decode){
  Flight& flight=claim(id);const auto began=Clock::now();
  {Current current(cuda,context);cuda.check(cuda.synchronize_event(flight.event));}
  const auto landed=Clock::now();
  struct Free { Engine& engine;Flight& flight;~Free(){std::lock_guard<std::mutex> lock(engine.mutex);flight.batch=nullptr;flight.busy=false;} } free{*this,flight};
  if(decode)for(const auto& pass:flight.passes){
   const auto* policy=reinterpret_cast<const float*>(flight.output+pass.output),*far_logits=policy+pass.cells,*value_logits=far_logits+pass.count;
   int bad=0;
   for(int64_t i=0;i<logits(pass.cells,pass.count)/4;++i){uint32_t bits;std::memcpy(&bits,policy+i,4);bad|=(bits&0x7f800000u)==0x7f800000u;}
   if(bad)throw std::runtime_error("Nonfinite dense model predictions");
   for(int i=0;i<pass.count;++i)
    packing::decode(flight.batch,flight.rows[pass.first+i],inset,policy+flight.positions[pass.first+i].offset,far_logits[i],value_logits[2*i],value_logits[2*i+1]);
  }
  const auto done=Clock::now();std::lock_guard<std::mutex> lock(mutex);
  wait_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(landed-began).count();
  decode_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(done-landed).count();
 }

 void stats(int64_t* out){std::lock_guard<std::mutex> lock(mutex);const int64_t v[]={batches,rows,cells,passes,submit_ns,wait_ns,decode_ns};std::copy(std::begin(v),std::end(v),out);}

private:
 Flight& claim(int id){
  std::lock_guard<std::mutex> lock(mutex);
  if(id<0 || id>=int(flights.size()) || !flights[id]->busy)throw std::runtime_error("Unknown inference flight");
  return *flights[id];
 }
};

// hexnet_flat.cu: a launch for every layer, over the cells of all positions. Every flight uses the same stream and buffers.
class Flat:public Engine {
 enum Kernel { EXPAND,STEM,CONV,CONV_ADD,LINE,LINE_BIAS,POOL,VALUE,POLICY,KERNELS };
 // Where a block's weights start; `pool` only means something when the block is `pooled`.
 struct Block { Address norm1,conv1,pool,line,norm2,conv2;bool pooled; };
 void *functions[KERNELS]={},*stream=nullptr;
 const Address base;const Arena arena;const int cell_limit,position_limit;const Shape shape;int shared_limit=0;
 Address stem=0,norm=0,policy=0,policy_tail=0,value=0;std::vector<Block> blocks;

 template<class... Arguments> void launch(Kernel kernel,int blocks_x,int threads,int shared,Arguments... arguments){Engine::launch(functions[kernel],stream,blocks_x,threads,shared,arguments...);}

 // Shared memory per block for crops up to `width`: the cells a block's outputs can see, sixteen bytes per cell and
 // group, or the block's outputs where those need more.
 int stride(int width) const {return shape.conv_cells+2*width+1;}
 int conv_bytes(int groups,int width) const {return 16*std::max(groups*stride(width),GROUPS*shape.conv_cells);}
 int reach(int width) const {return REACH*(width+1);}
 int line_bytes(int width) const {return 16*(shape.run*shape.line_threads+2*reach(width));}

 bool layout(Flight& flight,void* batch) const override {
  for(int row=0,count=hxgp_rows(batch);row<count;++row){
   Position at;const uint8_t* cells;int step;if(!board(batch,row,at,cells,step))continue;
   const int width=int(at.width),size=std::max(int(at.height)*width,shape.run);   // short positions get filler cells
   if(size>cell_limit || (width<shape.run && at.height>1) || conv_bytes(GROUPS,width)>shared_limit || line_bytes(width)>shared_limit)return false;
   add(flight,row,at,cells,step,size,cell_limit,position_limit);
  }
  return true;
 }
 Place place(Flight&) override {return {stream,base,base+arena.table,base+arena.output};}

 void run(const Place&,const Pass& pass) override {
  const int n=pass.cells,count=pass.count;auto blocks_of=[n](int cells){return (n+cells-1)/cells;};
  const int tiles=blocks_of(shape.conv_cells),lines=GROUPS*blocks_of(shape.run*shape.line_threads),step=stride(pass.width);
  const Address table=base+arena.table,input=table+(count+1)*sizeof(Position),geo=base+arena.geo,features=base+arena.features;
  const Address x=base+arena.trunk,y=base+arena.inner,z=base+arena.lines,biases=base+arena.biases,output=base+arena.output;
  const Address far_logits=output+4*Address(n),value_logits=far_logits+4*Address(count),contexts=base+arena.contexts,none=0;
  const int narrow=conv_bytes(FEATURE_BYTES/16,pass.width),wide=conv_bytes(GROUPS,pass.width),slab=line_bytes(pass.width);
  launch(EXPAND,blocks_of(256),256,0,input,table,count,geo,features);
  launch(STEM,tiles,shape.conv_threads,narrow,features,stem,none,geo,x,n,step);
  for(const auto& block:blocks){
   launch(CONV,tiles,shape.conv_threads,wide,x,block.conv1,block.norm1,geo,y,n,step);
   if(block.pooled)launch(POOL,count,384,0,y,block.pool,table,biases);
   launch(block.pooled?LINE_BIAS:LINE,lines,shape.line_threads,slab,y,block.line,biases,geo,z,n,reach(pass.width));
   launch(CONV_ADD,tiles,shape.conv_threads,wide,z,block.conv2,block.norm2,geo,x,n,step);
  }
  launch(VALUE,count,384,0,x,norm,value,table,far_logits,value_logits,contexts);
  launch(POLICY,blocks_of(128),256,0,x,norm,policy,policy_tail,geo,contexts,output,n);
 }

public:
 // `offsets` name the weight blob's parts in launch order: stem; norm1, conv1, pool (-1 without), line, norm2, conv2
 // for each block; norm, policy, policy_tail, value.
 Flat(const void* image,Address weights,const int64_t* offsets,int count,Address memory,int cells_,int positions_,Shape shape_,int ordinal):
  Engine(image,shape_.inset,ordinal),base(memory),arena(cells_,positions_),cell_limit(cells_),position_limit(positions_),shape(shape_){
  try {
   Current current(cuda,context);
   // The neighbour slabs grow with the widest crop.
   cuda.check(cuda.device_attribute(&shared_limit,97,device));   // MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
   const char* names[KERNELS]={"expand","conv_stem","conv","conv_add","line","line_bias","pool","value_head","policy_head"};
   for(int i=0;i<KERNELS;++i)functions[i]=function(names[i],i>=STEM && i<=LINE_BIAS?shared_limit:0);
   cuda.check(cuda.create_stream(&stream,1));
  } catch(...){close(stream);throw;}
  auto next=[&]{return weights+Address(*offsets++);};
  stem=next();
  for(int i=0;i<count;++i){Block b{};b.norm1=next();b.conv1=next();b.pooled=*offsets>=0;b.pool=next();b.line=next();b.norm2=next();b.conv2=next();blocks.push_back(b);}
  norm=next();policy=next();policy_tail=next();value=next();
 }
 ~Flat() override {close(stream);}
};

// hexnet_solo.cu: one launch for a batch, a block for every position. Every flight has its own stream and buffers, so that
// the positions of the next one start while the last ones of this one run.
class Solo:public Engine {
 static constexpr int SCRATCH=512,WIDEST=199,MOST=48000;   // bytes a cell; the kernel's bands need narrow rows, and its cells have numbers of 16 bits
 void* kernel=nullptr;const Address weights;const int cell_limit,shared;

 bool layout(Flight& flight,void* batch) const override {
  struct Row { int row;Position at;const uint8_t* cells;int stride,size; };
  std::vector<Row> found;
  for(int row=0,count=hxgp_rows(batch);row<count;++row){
   Row r{row,{},nullptr,0,0};if(!board(batch,row,r.at,r.cells,r.stride))continue;
   r.size=int(aligned16(int64_t(r.at.height)*r.at.width));
   if(int(r.at.width)>WIDEST || int64_t(r.at.height)*(r.at.width+REACH)>MOST || r.size>cell_limit)return false;
   found.push_back(r);
  }
  // The largest boards first: the small ones fill the end of the launch.
  std::stable_sort(found.begin(),found.end(),[](const Row& a,const Row& b){return a.size>b.size;});
  for(const auto& r:found)add(flight,r.row,r.at,r.cells,r.stride,r.size,cell_limit,1<<20);
  return true;
 }
 static int64_t aligned16(int64_t cells){return (cells+15)/16*16;}
 Place place(Flight& flight) override {
  int64_t input=0,scratch=0,output=0;
  for(const auto& p:flight.passes){input=std::max(input,aligned((p.count+1)*int64_t(sizeof(Position))+p.cells));scratch=std::max(scratch,aligned(int64_t(SCRATCH)*p.cells));output=std::max(output,logits(p.cells,p.count));}
  if(!flight.stream)cuda.check(cuda.create_stream(&flight.stream,1));
  if(const size_t bytes=size_t(input+scratch+output);bytes>flight.memory_bytes){
   if(flight.memory){const Address old=flight.memory;flight.memory=0;flight.memory_bytes=0;cuda.check(cuda.release_memory(old));}
   size_t size=1<<20;while(size<bytes)size+=size/2;
   cuda.check(cuda.allocate(&flight.memory,size));flight.memory_bytes=size;
  }
  return {flight.stream,flight.memory+Address(input),flight.memory,flight.memory+Address(input+scratch)};
 }
 void run(const Place& at,const Pass& pass) override {
  const Address codes=at.input+(pass.count+1)*sizeof(Position),far_logits=at.output+4*Address(pass.cells),value_logits=far_logits+4*Address(pass.count);
  launch(kernel,at.stream,pass.count,256,shared,codes,at.input,weights,at.memory,at.output,far_logits,value_logits);
 }

public:
 Solo(const void* image,Address weights_,int cells_,int shared_,int inset_,int ordinal):Engine(image,inset_,ordinal),weights(weights_),cell_limit(cells_),shared(shared_){
  try{Current current(cuda,context);kernel=function("solo",shared);}catch(...){close(nullptr);throw;}
 }
 ~Solo() override {close(nullptr);}
};

// What a caller holds: an engine and, once it has one, a second for its small batches. A flight's number tells whose it is.
class Handle {
 const std::unique_ptr<Engine> own;Handle* few=nullptr;int most=0;
 Engine& of(int flight)const {return flight&1?*few->own:*own;}
public:
 explicit Handle(Engine* engine):own(engine){}
 // Batches of up to `rows` go to `other`, which must outlive this one's flights.
 void beside(Handle* other,int rows){few=other;most=rows;}
 int submit(void* batch){
  if(few && hxgp_rows(batch)<=most)if(const int id=few->own->submit(batch);id>=0)return 2*id+1;
  const int id=own->submit(batch);return id<0?id:2*id;
 }
 bool ready(int flight){return of(flight).ready(flight/2);}
 void wait(int flight){of(flight).wait(flight/2);}
 void collect(int flight,bool decode){of(flight).collect(flight/2,decode);}
 void stats(int64_t* out){own->stats(out);if(few){int64_t more[7];few->own->stats(more);for(int i=0;i<7;++i)out[i]+=more[i];}}
};
}

extern "C" {
// Device bytes an engine needs for passes of at most `cells` crop cells and `positions` rows.
HX_API int64_t hxf_arena(int cells,int positions){return flat::Arena(cells,positions).bytes;}
// `shape`: cells and threads of a convolution block, cells per thread and threads of a line block, cells to leave out on
// every side of a crop.
HX_API void* hxf_new(const void* image,uint64_t weights,const int64_t* offsets,int blocks,uint64_t arena,int cells,int positions,const int* shape,int device){
 try{return new flat::Handle(new flat::Flat(image,weights,offsets,blocks,arena,cells,positions,{shape[0],shape[1],shape[2],shape[3],shape[4]},device));}
 catch(const std::exception& e){gumbel::error=e.what();return nullptr;}}
// An engine on hexnet_solo.cu, whose blocks take `shared` bytes of shared memory, for passes of at most `cells` cells.
HX_API void* hxf_solo(const void* image,uint64_t weights,int cells,int shared,int inset,int device){
 try{return new flat::Handle(new flat::Solo(image,weights,cells,shared,inset,device));}
 catch(const std::exception& e){gumbel::error=e.what();return nullptr;}}
HX_API void hxf_free(void* p){delete static_cast<flat::Handle*>(p);}
// Sends the batches of up to `rows` that `p` gets to the engine `few`, which stays the caller's and must live longer. Not while
// flights are under way.
HX_API void hxf_beside(void* p,void* few,int rows){static_cast<flat::Handle*>(p)->beside(static_cast<flat::Handle*>(few),rows);}
// A flight id from 1; -1 when the kernels cannot take a row, leaving the batch untouched; 0 with the error set.
HX_API int hxf_submit(void* p,void* batch){try{int id=static_cast<flat::Handle*>(p)->submit(batch);return id<0?-1:id+1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
// 1 when the flight's predictions have landed, 0 before, -1 with the error set.
HX_API int hxf_ready(void* p,int flight){try{return static_cast<flat::Handle*>(p)->ready(flight-1);}catch(const std::exception& e){gumbel::error=e.what();return -1;}}
// Waits for the predictions without decoding them; 0 with the error set.
HX_API int hxf_wait(void* p,int flight){try{static_cast<flat::Handle*>(p)->wait(flight-1);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
// Waits, decodes into the batch (or, with decode 0, only waits) and releases the flight; 0 with the error set.
HX_API int hxf_collect(void* p,int flight,int decode){try{static_cast<flat::Handle*>(p)->collect(flight-1,decode!=0);return 1;}catch(const std::exception& e){gumbel::error=e.what();return 0;}}
// Batches, rows, crop cells, passes, then nanoseconds in submit, waiting and decoding.
HX_API void hxf_stats(void* p,int64_t* out){static_cast<flat::Handle*>(p)->stats(out);}
}

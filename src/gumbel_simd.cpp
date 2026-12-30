// Browser inference for a packed 96-channel HexNet2 (python/export_web.py).
// One board per worker. Only the cells that the network draws enter the trunk.
#include "gumbel_feed.hpp"
#include "thread_error.hpp"
#include <wasm_simd128.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
constexpr int channels=96, inputs=32, taps=7, reach=5, lines=3*(2*reach+1);
constexpr int tile=4, outputs=12;

struct Reader {
 const uint8_t* data;
 size_t left;
 template<class T> const T* take(size_t count){
  if(count>left/sizeof(T))throw std::runtime_error("Truncated Bubble SIMD weights");
  auto* p=reinterpret_cast<const T*>(data);
  data+=count*sizeof(T);left-=count*sizeof(T);return p;
 }
};

struct Affine {
 const float *scale,*bias;
 explicit Affine(Reader& r):scale(r.take<float>(channels)),bias(r.take<float>(channels)){}
};

struct Linear {
 const float *weight,*bias;
 int in,out;
 Linear(Reader& r,int in,int out):weight(r.take<float>(in*out)),bias(r.take<float>(out)),in(in),out(out){}
 void apply(const float* x,float* y,const float* context=nullptr,bool relu=false)const {
  for(int i=0;i<out;++i){
   auto sum=wasm_f32x4_splat(0);
   for(int j=0;j<in;j+=4)
    sum=wasm_f32x4_add(sum,wasm_f32x4_mul(wasm_v128_load(x+j),wasm_v128_load(weight+i*in+j)));
   float v=wasm_f32x4_extract_lane(sum,0)+wasm_f32x4_extract_lane(sum,1)
          +wasm_f32x4_extract_lane(sum,2)+wasm_f32x4_extract_lane(sum,3)+bias[i];
   if(context)v+=context[i];
   y[i]=relu?std::max(0.f,v):v;
  }
 }
};

using Neighbours=std::array<int,taps>;
using Line=std::array<int,lines>;

struct Conv {
 const int16_t* weight;
 const float* scale;
 explicit Conv(Reader& r,int in):weight(r.take<int16_t>(channels*taps*in)),scale(r.take<float>(channels)){}

 // Four cells by twelve output channels. One splat broadcasts a pair of
 // inputs, each dot adds two products per lane. The export bounds each
 // filter's L1 norm so all partial sums fit in int32, even at peak input.
 template<int in,bool residual>
 void apply(int cells,const Neighbours* neighbours,const int16_t* x,float step,float* y)const {
  constexpr int k=taps*in;
  alignas(16) int16_t patch[tile][k];
  for(int first=0;first<cells;first+=tile){
   for(int i=0;i<tile;++i)for(int t=0;t<taps;++t)
    std::memcpy(patch[i]+t*in,x+neighbours[first+i][t]*in,in*sizeof(int16_t));
   for(int o=0;o<channels;o+=outputs){
    v128_t acc[tile][outputs/4]={};
    const auto* w=weight+o*k;
    for(int j=0;j<k;j+=2,w+=2*outputs){
     const auto a=wasm_v128_load(w),b=wasm_v128_load(w+8),c=wasm_v128_load(w+16);
     #pragma clang loop unroll(full)
     for(int i=0;i<tile;++i){
      const auto pair=wasm_v128_load32_splat(patch[i]+j);
      acc[i][0]=wasm_i32x4_add(acc[i][0],wasm_i32x4_dot_i16x8(pair,a));
      acc[i][1]=wasm_i32x4_add(acc[i][1],wasm_i32x4_dot_i16x8(pair,b));
      acc[i][2]=wasm_i32x4_add(acc[i][2],wasm_i32x4_dot_i16x8(pair,c));
     }
    }
    for(int j=0;j<outputs/4;++j){
     const auto factor=wasm_f32x4_mul(wasm_v128_load(scale+o+4*j),wasm_f32x4_splat(step));
     for(int i=0;i<tile;++i){
      auto* dest=y+(first+i)*channels+o+4*j;
      auto value=wasm_f32x4_mul(wasm_f32x4_convert_i32x4(acc[i][j]),factor);
      if(residual)value=wasm_f32x4_add(value,wasm_v128_load(dest));
      wasm_v128_store(dest,value);
     }
    }
   }
  }
 }
};

struct Block {
 Affine norm1;
 Conv conv1;
 const float* line;
 Linear pool;
 Affine norm2;
 Conv conv2;
 Block(Reader& r,bool pooled):norm1(r),conv1(r,channels),line(r.take<float>(lines*channels)),
  pool(r,2*channels,pooled?channels:0),norm2(r),conv2(r,channels){}
};

struct Network {
 int inset,near;    // a crop without `inset` cells on every side, or only those of its cells within `near` steps of a stone
 Conv stem;
 std::vector<Block> blocks;
 Affine norm;
 Linear context,hidden,policy,far,valueHidden,value;
 std::vector<float> x,y,z,result;
 std::vector<int16_t> q,drawing;
 std::vector<int> cells,index;    // the drawn cells of the box, and for every cell of the box its number among them
 std::vector<Neighbours> neighbours;
 std::vector<Line> line;

 static std::vector<Block> trunk(Reader& r,int count,uint32_t pools){
  std::vector<Block> blocks;
  for(int i=0;i<count;++i)blocks.emplace_back(r,(pools>>i)&1);
  return blocks;
 }
 Network(Reader& r,const uint32_t* h,int near):inset(h[1]),near(near),stem(r,inputs),blocks(trunk(r,h[2],h[3])),norm(r),
  context(r,2*channels,h[4]),hidden(r,channels,h[4]),policy(r,h[4],1),far(r,2*channels,1),
  valueHidden(r,2*channels,h[5]),value(r,h[5],1){
  if(r.left)throw std::runtime_error("Unexpected Bubble SIMD weights");
 }

 // Which cells of the box `board`, with rows `stride` apart, the network draws: returns how many. One index past them is a
 // zero cell. Build the neighbourhoods once for all blocks, including the three 11-cell depthwise lines.
 int layout(const uint8_t* board,int stride,int w,int h){
  index.assign(w*h,near?0:1);cells.clear();
  if(near)for(int b=0;b<h;++b)for(int a=0;a<w;++a)if(board[b*stride+a]&3)
   for(int d=std::max(-near,-b);d<=std::min(near,h-1-b);++d)
    for(int e=std::max({-near,-near-d,-a});e<=std::min({near,near-d,w-1-a});++e)index[(b+d)*w+a+e]=1;
  for(int i=0;i<w*h;++i)if(index[i])cells.push_back(i);
  const int n=int(cells.size()),padded=(n+tile-1)/tile*tile;
  std::replace(index.begin(),index.end(),0,n);
  for(int i=0;i<n;++i)index[cells[i]]=i;
  x.resize(padded*channels);y.resize((padded+1)*channels);z.resize(padded*channels);
  q.resize((padded+1)*channels);result.resize(w*h+2);
  neighbours.resize(padded);line.resize(n);
  auto at=[&](int a,int b){return unsigned(a)<unsigned(w) && unsigned(b)<unsigned(h)?index[b*w+a]:n;};
  for(int i=0;i<n;++i){
   const int a=cells[i]%w,b=cells[i]/w;
   neighbours[i]={at(a,b-1),at(a+1,b-1),at(a-1,b),i,at(a+1,b),at(a-1,b+1),at(a,b+1)};
   for(int d=-reach;d<=reach;++d){
    line[i][5+d]=at(a+d,b);line[i][16+d]=at(a,b+d);line[i][27+d]=at(a+d,b-d);
   }
  }
  for(int i=n;i<padded;++i)neighbours[i].fill(n);
  return n;
 }

 // All 26 nonzero input features are multiples of 1/18. Count each
 // open six-window of drawn cells once, crediting every cell it covers (hexstrip.features).
 void features(const uint8_t* board,int stride,int w,int h,int remaining){
  constexpr int unit=18;const int n=int(cells.size());
  drawing.assign(w*h*inputs,0);
  for(int i:cells){
   const auto bits=board[i/w*stride+i%w];
   auto* f=drawing.data()+i*inputs;
   f[0]=(bits&1)*unit;f[1]=((bits>>1)&1)*unit;f[2]=((bits>>2)&1)*unit;
   f[3]=unit;f[remaining+3]=unit;f[6]=((bits>>3)&1)*unit;f[7]=((bits>>4)&1)*unit;
  }
  for(int axis=0;axis<3;++axis){
   const int dx=axis!=1,dy=axis==0?0:axis==1?1:-1,step=(dy*w+dx)*inputs;
   for(int b=0;b<h;++b)if(unsigned(b+5*dy)<unsigned(h))for(int a=0;a+5*dx<w;++a){
    auto* f=drawing.data()+(b*w+a)*inputs;
    int own=0,other=0,drawn=0;
    for(int t=0;t<6;++t){own+=f[t*step];other+=f[t*step+1];drawn+=f[t*step+3];}
    if((own==0)==(other==0) || drawn!=6*unit)continue;
    const int side=other!=0,count=(own+other)/unit;
    for(int t=0;t<6;++t){
     auto* cell=f+t*step;
     auto& best=cell[8+3*side+axis];best=std::max(best,int16_t(count*3));
     if(!cell[0] && !cell[1]){
      if(count>=4)cell[14+side]=unit;
      if(count>=5)cell[16+side]=unit;
     }
     for(int k=2;k<=5 && k<=count;++k)++cell[18+4*side+k-2];
    }
   }
  }
  for(int i=0;i<n;++i)std::copy_n(drawing.data()+cells[i]*inputs,inputs,q.data()+i*inputs);
  std::fill_n(q.data()+n*inputs,inputs,0);
 }

 // Affine + ReLU, with a board-local scale (independent of batch order).
 float activate(const float* in,int n,const Affine& norm,bool quantize){
  auto peak=wasm_f32x4_splat(1e-12f);
  for(int i=0;i<n*channels;i+=channels)for(int c=0;c<channels;c+=4){
   auto v=wasm_f32x4_add(wasm_f32x4_mul(wasm_v128_load(in+i+c),wasm_v128_load(norm.scale+c)),wasm_v128_load(norm.bias+c));
   v=wasm_f32x4_pmax(wasm_f32x4_splat(0),v);
   wasm_v128_store(z.data()+i+c,v);
   if(quantize)peak=wasm_f32x4_pmax(peak,v);
  }
  if(!quantize)return 0;
  const float step=std::max({wasm_f32x4_extract_lane(peak,0),wasm_f32x4_extract_lane(peak,1),
                             wasm_f32x4_extract_lane(peak,2),wasm_f32x4_extract_lane(peak,3)})/4095;
  const auto scale=wasm_f32x4_splat(1/step);
  auto pack=[&](int i){return wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_add(wasm_f32x4_mul(wasm_v128_load(z.data()+i),scale),wasm_f32x4_splat(.5f)));};
  for(int i=0;i<n*channels;i+=8)wasm_v128_store(q.data()+i,wasm_i16x8_narrow_i32x4(pack(i),pack(i+4)));
  std::fill_n(q.data()+n*channels,channels,0);
  return step;
 }

 void pool(const float* in,int n,float* out){
  std::fill_n(out,2*channels,0.f);
  for(int i=0;i<n*channels;i+=channels)for(int c=0;c<channels;c+=4){
   auto v=wasm_f32x4_pmax(wasm_f32x4_splat(0),wasm_v128_load(in+i+c));
   wasm_v128_store(out+c,wasm_f32x4_add(wasm_v128_load(out+c),v));
   wasm_v128_store(out+c+channels,wasm_f32x4_pmax(wasm_v128_load(out+c+channels),v));
  }
  for(int c=0;c<channels;++c)out[c]/=std::max(n,1);
 }

 void filter(const float* weights,int n){
  std::fill_n(y.data()+n*channels,channels,0.f);
  for(int i=0;i<n;++i){
   float* dest=z.data()+i*channels;
   std::copy_n(y.data()+i*channels,channels,dest);
   for(int t=0;t<lines;++t){
    const int j=line[i][t];if(j==n)continue;
    for(int c=0;c<channels;c+=4){
     auto v=wasm_f32x4_mul(wasm_v128_load(y.data()+j*channels+c),wasm_v128_load(weights+t*channels+c));
     wasm_v128_store(dest+c,wasm_f32x4_add(wasm_v128_load(dest+c),v));
    }
   }
  }
 }

 const float* forward(const uint8_t* crop,int height,int width,int remaining){
  if(!crop || width<1 || height<1 || width>256 || height>256 || (remaining!=1 && remaining!=2))
   throw std::runtime_error("Invalid Bubble SIMD crop");
  const int w=std::max(0,width-2*inset),h=std::max(0,height-2*inset);
  const auto* board=crop+inset*width+inset;
  const int n=layout(board,width,w,h);
  features(board,width,w,h,remaining);
  stem.apply<inputs,false>(n,neighbours.data(),q.data(),1.f/18,x.data());
  float pooled[2*channels],bias[channels],ctx[256],temp[512];
  for(auto& block:blocks){
   float step=activate(x.data(),n,block.norm1,true);
   block.conv1.apply<channels,false>(n,neighbours.data(),q.data(),step,y.data());
   if(block.pool.out){
    pool(y.data(),n,pooled);block.pool.apply(pooled,bias);
    for(int i=0;i<n*channels;i+=channels)for(int c=0;c<channels;++c)y[i+c]+=bias[c];
   }
   filter(block.line,n);
   step=activate(z.data(),n,block.norm2,true);
   block.conv2.apply<channels,true>(n,neighbours.data(),q.data(),step,x.data());
  }
  activate(x.data(),n,norm,false);
  pool(z.data(),n,pooled);
  far.apply(pooled,result.data());
  valueHidden.apply(pooled,temp,nullptr,true);value.apply(temp,result.data()+1);
  context.apply(pooled,ctx);
  std::fill(result.begin()+2,result.end(),packing::UNSEEN);
  for(int i=0;i<n;++i){
   hidden.apply(z.data()+i*channels,temp,ctx,true);
   policy.apply(temp,result.data()+2+cells[i]);
  }
  for(float v:result)if(!std::isfinite(v))throw std::runtime_error("Nonfinite Bubble SIMD prediction");
  return result.data();
 }
};
}

// The caller keeps the packed weights alive. Results are borrowed until the next forward.
extern "C" {
void* hxnet_new(const uint8_t* data,size_t bytes){
 try {
  Reader r{data,bytes};auto* h=r.take<uint32_t>(6);
  // The second format is that of networks which draw only the cells near stones: it says how near.
  const uint32_t near=h[0]==0x32535848?*r.take<uint32_t>(1):0;
  if((h[0]!=0x31535848 && !near) || near>8 || h[1]>6 || !h[2] || h[2]>32 || !h[4] || h[4]>256 || h[4]%4 || !h[5] || h[5]>512 || h[5]%4)
   throw std::runtime_error("Invalid Bubble SIMD weights");
  return new Network(r,h,int(near));
 }catch(const std::exception& e){gumbel::error=e.what();return nullptr;}
}
void hxnet_free(void* p){delete static_cast<Network*>(p);}
const float* hxnet_forward(void* p,const uint8_t* crop,int height,int width,int remaining){
 try{return static_cast<Network*>(p)->forward(crop,height,width,remaining);}
 catch(const std::exception& e){gumbel::error=e.what();return nullptr;}
}
}

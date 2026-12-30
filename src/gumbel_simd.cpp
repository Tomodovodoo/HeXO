// Browser inference for a packed 96-channel HexNet2 (python/export_web.py).
// One board per worker. Only the cells that the network draws enter the trunk.
#include "gumbel_feed.hpp"
#include "thread_error.hpp"
#include <wasm_simd128.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>

namespace {
constexpr int channels=96, inputs=32, taps=7, reach=5, lines=3*(2*reach+1);
constexpr int tile=4, outputs=12, maxSide=256;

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
 // Reuse each input vector across four independent dot products. The
 // reduction within an output stays in the same order as the scalar head.
 template<int rows>
 void group(int first,const float* x,float* y,const float* context,bool relu)const {
  v128_t sums[rows]={};
  for(int j=0;j<in;j+=4){
   auto input=wasm_v128_load(x+j);
   #pragma clang loop unroll(full)
   for(int k=0;k<rows;++k)
    sums[k]=wasm_f32x4_add(sums[k],wasm_f32x4_mul(input,wasm_v128_load(weight+(first+k)*in+j)));
  }
  #pragma clang loop unroll(full)
  for(int k=0;k<rows;++k){
   const auto sum=sums[k];
   float v=wasm_f32x4_extract_lane(sum,0)+wasm_f32x4_extract_lane(sum,1)
          +wasm_f32x4_extract_lane(sum,2)+wasm_f32x4_extract_lane(sum,3)+bias[first+k];
   if(context)v+=context[first+k];
   y[first+k]=relu?std::max(0.f,v):v;
  }
 }
 void apply(const float* x,float* y,const float* context=nullptr,bool relu=false)const {
  if(out==1){group<1>(0,x,y,context,relu);return;}
  for(int i=0;i<out;i+=4)group<4>(i,x,y,context,relu);
 }
};

using Neighbours=std::array<int,taps>;
using Line=std::array<int,lines>;

struct Conv {
 const int16_t* weight;
 const float* scale;
 explicit Conv(Reader& r,int in):weight(r.take<int16_t>(channels*taps*in)),scale(r.take<float>(channels)){}

 // One output panel (15.75 KiB for 96 inputs) stays hot while we walk
 // the board. Read the four rows straight from the active cells rather
 // than copying a 4 x 7 x 96 patch. Each splat broadcasts two inputs.
 // The export bounds each filter's L1 norm to keep partial sums in i32.
 template<int in,bool residual>
 void apply(int cells,const Neighbours* neighbours,const int16_t* x,float step,float* y)const {
  constexpr int active=in==inputs?26:in;  // the stem's last six channels are always zero
  for(int o=0;o<channels;o+=outputs){
   v128_t factor[outputs/4];
   for(int j=0;j<outputs/4;++j)
    factor[j]=wasm_f32x4_mul(wasm_v128_load(scale+o+4*j),wasm_f32x4_splat(step));
   for(int first=0;first<cells;first+=tile){
    v128_t acc[tile][outputs/4]={};
    for(int t=0;t<taps;++t){
     const int16_t* row[tile];
     #pragma clang loop unroll(full)
     for(int i=0;i<tile;++i)row[i]=x+neighbours[first+i][t]*in;
     const auto* zero=x+cells*in;
     if(row[0]==zero && row[1]==zero && row[2]==zero && row[3]==zero)continue;
     const auto* w=weight+(o*taps+t*outputs)*in;
     for(int j=0;j<active;j+=2,w+=2*outputs){
      const auto a=wasm_v128_load(w),b=wasm_v128_load(w+8),c=wasm_v128_load(w+16);
      #pragma clang loop unroll(full)
      for(int i=0;i<tile;++i){
       const auto pair=wasm_v128_load32_splat(row[i]+j);
       acc[i][0]=wasm_i32x4_add(acc[i][0],wasm_i32x4_dot_i16x8(pair,a));
       acc[i][1]=wasm_i32x4_add(acc[i][1],wasm_i32x4_dot_i16x8(pair,b));
       acc[i][2]=wasm_i32x4_add(acc[i][2],wasm_i32x4_dot_i16x8(pair,c));
      }
     }
    }
    #pragma clang loop unroll(full)
    for(int j=0;j<outputs/4;++j){
     #pragma clang loop unroll(full)
     for(int i=0;i<tile;++i){
      auto* dest=y+(first+i)*channels+o+4*j;
      auto value=wasm_f32x4_mul(wasm_f32x4_convert_i32x4(acc[i][j]),factor[j]);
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
 int room=0;    // cells of the largest board that the arena holds
 std::unique_ptr<std::byte[]> arena;
 float *x,*y,*result;
 int16_t* q;
 int *cells,*index;    // drawn cells in crop order, and the inverse map
 Neighbours* neighbours;
 Line* line;

 static std::vector<Block> trunk(Reader& r,int count,uint32_t pools){
  std::vector<Block> blocks;
  blocks.reserve(count);
  for(int i=0;i<count;++i)blocks.emplace_back(r,(pools>>i)&1);
  return blocks;
 }
 Network(Reader& r,const uint32_t* h,int near):inset(h[1]),near(near),stem(r,inputs),blocks(trunk(r,h[2],h[3])),norm(r),
  context(r,2*channels,h[4]),hidden(r,channels,h[4]),policy(r,h[4],1),far(r,2*channels,1),
  valueHidden(r,2*channels,h[5]),value(r,h[5],1){
  if(r.left)throw std::runtime_error("Unexpected Bubble SIMD weights");
 }

 // One uninitialised allocation for a board of `cells` cells, kept for all that are no larger. 1,024 cells take 1.3 MB.
 void reserve(int cells){
  if(room && cells<=room)return;
  constexpr size_t row=(2*channels+1)*sizeof(float)+2*channels*sizeof(int16_t)
                       +2*sizeof(int)+sizeof(Neighbours)+sizeof(Line);
  room=int(std::bit_ceil(unsigned(std::max(cells,1024))));
  const int count=room;
  arena.reset();arena.reset(new std::byte[count*row+2*sizeof(float)]);
  auto* cursor=arena.get();
  auto take=[&]<class T>(T*& p,size_t size){
   p=::new (cursor) T[size];
   cursor+=size*sizeof(T);
  };
  take(x,count*channels);take(y,count*channels);
  take(q,2*count*channels);   // also covers (n+1)*channels including the zero sentinel
  take(neighbours,count);take(line,count);take(this->cells,count);take(index,count);
  take(result,count+2);
 }

 // Union the hex disks as row bitsets. Each clipped span is at most 17
 // cells, hence intersects at most two words. Enumerate set bits in row
 // order so floating point pools see exactly the original sequence.
 int draw(const uint8_t* board,int stride,int w,int h){
  if(!near){
   for(int i=0;i<w*h;++i)cells[i]=index[i]=i;
   return w*h;
  }
  const int words=(w+31)/32;
  uint32_t mask[maxSide*(maxSide/32)];
  std::fill_n(mask,words*h,0u);
  int top=h,bottom=-1,left=w,right=-1;
  for(int b=0;b<h;++b)for(int a=0;a<w;++a)if(board[b*stride+a]&3){
   const int first=std::max(-near,-b),last=std::min(near,h-1-b);
   top=std::min(top,b+first);bottom=std::max(bottom,b+last);
   left=std::min(left,std::max(0,a-near));right=std::max(right,std::min(w-1,a+near));
   for(int d=first;d<=last;++d){
    const int lo=std::max(0,a-near-std::min(0,d)),hi=std::min(w-1,a+near-std::max(0,d));
    auto* row=mask+(b+d)*words;
    const auto from=~0u<<(lo&31),to=~0u>>(31-(hi&31));
    if((lo>>5)==(hi>>5))row[lo>>5]|=from&to;
    else {row[lo>>5]|=from;row[hi>>5]|=to;}
   }
  }
  int n=0;
  for(int b=top;b<=bottom;++b)for(int word=left>>5;word<=right>>5;++word)
   for(auto bits=mask[b*words+word];bits;bits&=bits-1)
    cells[n++]=b*w+32*word+std::countr_zero(bits);
  std::fill_n(index,w*h,n);
  for(int i=0;i<n;++i)index[cells[i]]=i;
  return n;
 }

 // One index past the drawn cells is a zero neighbour. The three
 // 11-cell lines also encode all seven local convolution offsets.
 int layout(const uint8_t* board,int stride,int w,int h){
  const int n=draw(board,stride,w,h),padded=(n+tile-1)/tile*tile;
  auto at=[&](int a,int b){return unsigned(a)<unsigned(w) && unsigned(b)<unsigned(h)?index[b*w+a]:n;};
  for(int i=0;i<n;++i){
   const int a=cells[i]%w,b=cells[i]/w;
   for(int d=-reach;d<=reach;++d){
    line[i][5+d]=at(a+d,b);line[i][16+d]=at(a,b+d);line[i][27+d]=at(a+d,b-d);
   }
   const auto& l=line[i];
   neighbours[i]={l[15],l[28],l[4],i,l[6],l[26],l[17]};
  }
  for(int i=n;i<padded;++i)neighbours[i].fill(n);
  return n;
 }

 // All 26 nonzero input features are multiples of 1/18. Count each
 // open six-window of drawn cells once, crediting every cell it covers (hexstrip.features).
 void features(const uint8_t* board,int stride,int w,int n,int remaining){
  constexpr int unit=18;
  std::fill_n(q,(n+1)*inputs,int16_t(0));
  for(int i=0;i<n;++i){
   const auto bits=board[cells[i]/w*stride+cells[i]%w];
   auto* f=q+i*inputs;
   f[0]=(bits&1)*unit;f[1]=((bits>>1)&1)*unit;f[2]=((bits>>2)&1)*unit;
   f[3]=unit;f[remaining+3]=unit;f[6]=((bits>>3)&1)*unit;f[7]=((bits>>4)&1)*unit;
  }
  for(int i=0;i<n;++i){
   for(int axis=0;axis<3;++axis){
    const auto* ids=line[i].data()+axis*11+5;
    if(ids[5]==n)continue;
    int own=0,other=0,drawn=0;
    for(int t=0;t<6;++t){const auto* f=q+ids[t]*inputs;own+=f[0];other+=f[1];drawn+=f[3];}
    if((own==0)==(other==0) || drawn!=6*unit)continue;
    const int side=other!=0,count=(own+other)/unit;
    for(int t=0;t<6;++t){
     auto* cell=q+ids[t]*inputs;
     auto& best=cell[8+3*side+axis];best=std::max(best,int16_t(count*3));
     if(!cell[0] && !cell[1]){
      if(count>=4)cell[14+side]=unit;
      if(count>=5)cell[16+side]=unit;
     }
     for(int k=2;k<=5 && k<=count;++k)++cell[18+4*side+k-2];
    }
   }
  }
 }

 static v128_t relu(v128_t v){return wasm_f32x4_pmax(wasm_f32x4_splat(0),v);}
 static v128_t activate(v128_t v,const Affine& norm,int c){
  return relu(wasm_f32x4_add(wasm_f32x4_mul(v,wasm_v128_load(norm.scale+c)),wasm_v128_load(norm.bias+c)));
 }

 // Quantise ReLU outputs with a board-local scale. q first holds raw
 // f32x4 vectors (two shorts per float). Packing forwards in place reads
 // both source vectors before writing the corresponding short vector.
 float quantize(int n,v128_t peak){
  const float step=std::max({wasm_f32x4_extract_lane(peak,0),wasm_f32x4_extract_lane(peak,1),
                             wasm_f32x4_extract_lane(peak,2),wasm_f32x4_extract_lane(peak,3)})/4095;
  const auto scale=wasm_f32x4_splat(1/step);
  auto pack=[&](int i){return wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_add(wasm_f32x4_mul(wasm_v128_load(q+2*i),scale),wasm_f32x4_splat(.5f)));};
  for(int i=0;i<n*channels;i+=8)wasm_v128_store(q+i,wasm_i16x8_narrow_i32x4(pack(i),pack(i+4)));
  std::fill_n(q+n*channels,channels,int16_t(0));
  return step;
 }

 float prepare(int n,const Affine& norm){
  auto peak=wasm_f32x4_splat(1e-12f);
  for(int i=0;i<n*channels;i+=channels)for(int c=0;c<channels;c+=4){
   const auto v=activate(wasm_v128_load(x+i+c),norm,c);
   wasm_v128_store(q+2*(i+c),v);
   peak=wasm_f32x4_pmax(peak,v);
  }
  return quantize(n,peak);
 }

 // Sum and max stay in registers for 16 channels at a time. At the head
 // the same pass applies the final norm in place for the spatial MLP.
 template<bool head>
 void pool(float* in,int n,float* out){
  const auto count=wasm_f32x4_splat(float(std::max(n,1)));
  for(int c=0;c<channels;c+=16){
   v128_t sum[4]={},high[4]={};
   for(int i=0;i<n*channels;i+=channels){
    #pragma clang loop unroll(full)
    for(int k=0;k<4;++k){
     const int j=c+4*k;
     auto v=wasm_v128_load(in+i+j);
     if constexpr(head){v=activate(v,norm,j);wasm_v128_store(in+i+j,v);}
     else v=relu(v);
     sum[k]=wasm_f32x4_add(sum[k],v);
     high[k]=wasm_f32x4_pmax(high[k],v);
    }
   }
   for(int k=0;k<4;++k){
    wasm_v128_store(out+c+4*k,wasm_f32x4_div(sum[k],count));
    wasm_v128_store(out+channels+c+4*k,high[k]);
   }
  }
 }

 // Pull only valid taps, still in x/y/diagonal order. Keep 16 sums live
 // through the residual line filter and its norm, writing q just once.
 float filter(const Block& block,int n){
  auto peak=wasm_f32x4_splat(1e-12f);
  struct Term {const float *row,*weight;} terms[lines];
  for(int i=0;i<n;++i){
   int count=0;
   for(int t=0;t<lines;++t){
    const int j=line[i][t];
    if(j!=n)terms[count++]={y+j*channels,block.line+t*channels};
   }
   for(int c=0;c<channels;c+=16){
    auto* out=q+2*(i*channels+c);
    v128_t sum[4];
    #pragma clang loop unroll(full)
    for(int k=0;k<4;++k)sum[k]=wasm_v128_load(y+i*channels+c+4*k);
    for(int t=0;t<count;++t){
     const auto* row=terms[t].row+c;
     const auto* weight=terms[t].weight+c;
     #pragma clang loop unroll(full)
     for(int k=0;k<4;++k)
      sum[k]=wasm_f32x4_add(sum[k],wasm_f32x4_mul(wasm_v128_load(row+4*k),wasm_v128_load(weight+4*k)));
    }
    #pragma clang loop unroll(full)
    for(int k=0;k<4;++k){
     auto v=activate(sum[k],block.norm2,c+4*k);
     wasm_v128_store(out+8*k,v);
     peak=wasm_f32x4_pmax(peak,v);
    }
   }
  }
  return quantize(n,peak);
 }

 const float* forward(const uint8_t* crop,int height,int width,int remaining){
  if(!crop || width<1 || height<1 || width>maxSide || height>maxSide || (remaining!=1 && remaining!=2))
   throw std::runtime_error("Invalid Bubble SIMD crop");
  const int w=std::max(0,width-2*inset),h=std::max(0,height-2*inset);
  const auto* board=w && h?crop+inset*width+inset:crop;
  reserve(w*h);
  const int n=layout(board,width,w,h);
  features(board,width,w,n,remaining);
  stem.apply<inputs,false>(n,neighbours,q,1.f/18,x);
  float pooled[2*channels],bias[channels],ctx[256],temp[512];
  if(n)for(const auto& block:blocks){
   float step=prepare(n,block.norm1);
   block.conv1.apply<channels,false>(n,neighbours,q,step,y);
   if(block.pool.out){
    pool<false>(y,n,pooled);block.pool.apply(pooled,bias);
    for(int i=0;i<n*channels;i+=channels)for(int c=0;c<channels;c+=4)
     wasm_v128_store(y+i+c,wasm_f32x4_add(wasm_v128_load(y+i+c),wasm_v128_load(bias+c)));
   }
   step=filter(block,n);
   block.conv2.apply<channels,true>(n,neighbours,q,step,x);
  }
  pool<true>(x,n,pooled);
  far.apply(pooled,result);
  valueHidden.apply(pooled,temp,nullptr,true);value.apply(temp,result+1);
  if(!std::isfinite(result[0]) || !std::isfinite(result[1]))throw std::runtime_error("Nonfinite Bubble SIMD prediction");
  if(n)context.apply(pooled,ctx);
  if(n<w*h)std::fill_n(result+2,w*h,packing::UNSEEN);
  for(int i=0;i<n;++i){
   hidden.apply(x+i*channels,temp,ctx,true);
   auto* logit=result+2+cells[i];
   policy.apply(temp,logit);
   if(!std::isfinite(*logit))throw std::runtime_error("Nonfinite Bubble SIMD prediction");
  }
  return result;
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
  if((h[0]!=0x31535848 && !near) || h[1]>6 || (near && near!=8-h[1]) || !h[2] || h[2]>32 ||
     (h[2]<32 && h[3]>>h[2]) || !h[4] || h[4]>256 || h[4]%4 || !h[5] || h[5]>512 || h[5]%4)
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

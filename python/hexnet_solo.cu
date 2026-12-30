// HexNet2 inference with one position per thread block, from the codes of its cells to its logits.
//
// hexnet_flat.cu computes a batch layer by layer: every layer is a launch that waits for the one before it, and its blocks
// see 128 cells each. Here a block keeps one position through all layers, so that nothing waits for the rest of the batch,
// a small batch costs little more than its share of a large one, and a batch is one launch.
//
// The seven-tap convolutions run on 8-bit integers (mma.m16n8k32), twice the rate of binary16: activations relu(x*scale+bias)
// as unsigned bytes with a fixed range for each channel, weights as signed bytes with a gain for each output, 32-bit sums.
// The trunk, the line convolutions and the heads stay in binary16 and binary32.
//
// The network sees every cell of a position's rectangle, or only those near a stone. `survey` numbers the ones it sees row by row,
// and the arrays hold just them: [channel group][stride][8 binary16] in global memory, the bytes of activations as [plane of
// 16 channels][stride], with `stride` the cells of the rectangle rounded up to 16. A block loads what a phase needs into its shared
// memory, all its warps work on that, and the results go back. Two blocks share an SM: while one loads, the other multiplies.
#ifndef HOST
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
#define INLINE __device__ __forceinline__
// ---- packed binary16 arithmetic ----
INLINE u32 fma2(u32 a,u32 b,u32 c){u32 r;asm("fma.rn.f16x2 %0,%1,%2,%3;":"=r"(r):"r"(a),"r"(b),"r"(c));return r;}
INLINE u32 fma_relu2(u32 a,u32 b,u32 c){u32 r;asm("fma.rn.relu.f16x2 %0,%1,%2,%3;":"=r"(r):"r"(a),"r"(b),"r"(c));return r;}
INLINE u32 fma_sat2(u32 a,u32 b,u32 c){u32 r;asm("fma.rn.sat.f16x2 %0,%1,%2,%3;":"=r"(r):"r"(a),"r"(b),"r"(c));return r;}
INLINE u32 add2(u32 a,u32 b){u32 r;asm("add.rn.f16x2 %0,%1,%2;":"=r"(r):"r"(a),"r"(b));return r;}
INLINE u32 max2(u32 a,u32 b){u32 r;asm("max.f16x2 %0,%1,%2;":"=r"(r):"r"(a),"r"(b));return r;}
INLINE u32 pack2(float a,float b){u32 r;asm("{.reg .f16 x,y;cvt.rn.f16.f32 x,%1;cvt.rn.f16.f32 y,%2;mov.b32 %0,{x,y};}":"=r"(r):"f"(a),"f"(b));return r;}
INLINE float low2(u32 a){float r;asm("{.reg .f16 x,y;mov.b32 {x,y},%1;cvt.f32.f16 %0,x;}":"=f"(r):"r"(a));return r;}
INLINE float high2(u32 a){float r;asm("{.reg .f16 x,y;mov.b32 {x,y},%1;cvt.f32.f16 %0,y;}":"=f"(r):"r"(a));return r;}
// Bytes 0 and 2 of a, then of b.
INLINE u32 even_bytes(u32 a,u32 b){u32 r;asm("prmt.b32 %0,%1,%2,0x6420;":"=r"(r):"r"(a),"r"(b));return r;}
// ---- tensor cores: PTX ISA 9.7.16.5.10 (mma.m16n8k32 fragments), 9.7.16.5.9 (m16n8k16) and ldmatrix.m8n8.x4 ----
INLINE void mma8(int (&c)[4],const u32 (&a)[4],u32 b0,u32 b1){
 asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
  :"+r"(c[0]),"+r"(c[1]),"+r"(c[2]),"+r"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}
INLINE void mma16(float (&c)[4],const u32 (&a)[4],u32 b0,u32 b1){
 asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
  :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}
// The A fragment of a tile of 16 rows whose lane l names the shared address of row l%16, bytes 16*(l/16)..+15.
INLINE void ldmatrix(u32 (&a)[4],u32 address){
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]):"r"(address));
}
INLINE u32 shared_address(const void* p){u32 r;asm("{.reg .u64 s;cvta.to.shared.u64 s,%1;cvt.u32.u64 %0,s;}":"=r"(r):"l"(p));return r;}
INLINE float as_float(int a){return __int_as_float(a);}
#define SOLO __launch_bounds__(THREADS,RESIDENT)
#endif
INLINE uint4 fma8(uint4 a,uint4 b,uint4 c){return {fma2(a.x,b.x,c.x),fma2(a.y,b.y,c.y),fma2(a.z,b.z,c.z),fma2(a.w,b.w,c.w)};}
INLINE uint4 fma_relu8(uint4 a,uint4 b,uint4 c){return {fma_relu2(a.x,b.x,c.x),fma_relu2(a.y,b.y,c.y),fma_relu2(a.z,b.z,c.z),fma_relu2(a.w,b.w,c.w)};}
INLINE uint4 add8(uint4 a,uint4 b){return {add2(a.x,b.x),add2(a.y,b.y),add2(a.z,b.z),add2(a.w,b.w)};}
INLINE uint4 max8(uint4 a,uint4 b){return {max2(a.x,b.x),max2(a.y,b.y),max2(a.z,b.z),max2(a.w,b.w)};}

// hexnet_solo.py compiles this file with POLICY_HIDDEN and VALUE_HIDDEN, the channels between the layers of the network's heads,
// SHARED_BYTES, the shared memory of a block, and RESIDENT, the blocks that share an SM.
#if !defined(POLICY_HIDDEN) || !defined(VALUE_HIDDEN) || !defined(SHARED_BYTES) || !defined(RESIDENT)
#error "Compile hexnet_solo.cu through hexnet_solo.kernels"
#endif
constexpr int CHANNELS=96,GROUPS=CHANNELS/8,PLANES=CHANNELS/16;    // a group is eight binary16 channels, a plane sixteen bytes
constexpr int REACH=5,RUN=9;             // cells a line reaches to each side; neighbours that a line thread computes
constexpr int THREADS=256,WARPS=THREADS/32;
constexpr int SHARED=SHARED_BYTES/16,SIDE=48,ROOM=SHARED-SIDE;    // uint4 of shared memory: a phase's data, then sums or a bias
constexpr int SUM=0x4B400000;            // 1.5*2^23 in binary32: a sum that starts here is, read as a float, 12582912 more than its value
constexpr int UNIT=36;                   // of a feature's byte: the largest common step of flags, sixths and eighteenths
constexpr u32 NOWHERE=0xFFFF;            // instead of the number of a cell that the network does not see
constexpr float UNSEEN=-1e30f;           // its policy: gumbel_feed.hpp
extern __shared__ uint4 shared[];

template<int V> struct Int { static constexpr int value=V; };
template<int N,int I=0,class F> INLINE void each(F&& f){if constexpr(I<N){f(Int<I>());each<N,I+1>(f);}}

struct Position { u32 offset,height,width,remaining; };
struct Board { int height,width,stride,cells,runs; };    // a rectangle, the cells of it that the network sees and the runs that hold them
// Input byte of a cell: own stone, opponent stone, legal, stone placed this turn, stone of the opponent's last turn; `survey` adds SEEN.
enum { OWN=1,OPPONENT=2,LEGAL=4,THIS_TURN=8,LAST_TURN=16,SEEN=32 };
// What `survey` finds, in halves of 32 bits. where[number]: the numbers of a cell's neighbours in the order of the taps, two in each of x, y and z;
// in w its place in the rectangle and that in the rectangle with REACH more columns. runs[i]: RUN neighbours of a row, of which the first is seen, as its
// place in the wider rectangle and its number, then a bit for every one that is seen. before[place]: how many cells before it are seen. codes[place].
struct Map { uint4* where;uint2* runs;u16* before;u8* codes; };
// Where a block's weights start, in uint4 of the blob; `pool` is negative for a block without pooling.
struct Layer { int quant1,conv1,gain1,pool,taps,quant2,conv2,gain2; };
// `reach`: how far from a stone the network sees, 0 for the whole rectangle.
struct Plan { int stem,stem_gain,blocks,norm,policy,policy_tail,value,reach;Layer layers[1]; };

// use(plane,cell,load(plane,cell)) for `planes` times the cells low..high-1. A warp takes 32 neighbouring cells of a plane and
// has AHEAD loads under way; those past the end repeat the last cell's.
template<int AHEAD,class Load,class Use> INLINE void spread(int planes,int low,int high,Load load,Use use){
 const int chunks=(high-low+31)>>5,step=WARPS/chunks,rest=WARPS-step*chunks;    // the warp's next chunk is WARPS further
 int plane=int(threadIdx.x>>5)/chunks,cell=low+int(threadIdx.x)-plane*chunks*32;
 while(plane<planes){
  decltype(load(0,0)) v[AHEAD];int p[AHEAD],c[AHEAD];
  each<AHEAD>([&](auto a){constexpr int A=a.value;
   p[A]=plane;c[A]=cell;v[A]=load(min(plane,planes-1),min(cell,high-1));
   plane+=step;cell+=rest*32;if(cell>=low+chunks*32){cell-=chunks*32;++plane;}});
  each<AHEAD>([&](auto a){constexpr int A=a.value;if(p[A]<planes && c[A]<high)use(p[A],c[A],v[A]);});
 }
}

// v*scale+bias of eight channels as bytes, 0 for zero and less, 255 for one and more. 1536 leaves an integer in the low byte.
INLINE uint2 bytes(uint4 v,uint4 scale,uint4 bias){
 auto byte=[](u32 x,u32 a,u32 b){return fma2(fma_sat2(x,a,b),0x5BF85BF8u,0x66006600u);};
 return {even_bytes(byte(v.x,scale.x,bias.x),byte(v.y,scale.y,bias.y)),even_bytes(byte(v.z,scale.z,bias.z),byte(v.w,scale.w,bias.w))};
}

// Numbers the cells that the network sees and fills the map; the others get their policy here.
INLINE void survey(Board& b,const Map& map,const u8* codes,int reach,float* policy){
 const int thread=threadIdx.x,w=b.width,h=b.height,all=w*h,words=(all+31)>>5;
 u32* bits=reinterpret_cast<u32*>(shared);int* before=reinterpret_cast<int*>(bits+words),*runs=before+words+1;    // a bit for every cell, and how many come before each word
 for(int i=thread;i<words;i+=THREADS)bits[i]=reach?0:i<all>>5?~0u:(1u<<(all&31))-1;
 if(thread==0)*runs=0;
 __syncthreads();
 if(reach){
  for(int c=thread;c<all;c+=THREADS)if(codes[c]&(OWN|OPPONENT)){
   const int y=c/w,x=c-y*w;
   for(int d=max(-reach,-y);d<=min(reach,h-1-y);++d){
    const int first=(y+d)*w+max(0,x-reach-min(d,0)),last=(y+d)*w+min(w-1,x+reach-max(d,0)),i=first>>5,j=last>>5;
    const u32 from=~0u<<(first&31),to=~0u>>(31-(last&31));
    atomicOr(bits+i,i==j?from&to:from);if(i!=j)atomicOr(bits+j,to);
   }
  }
  __syncthreads();
 }
 for(int i=thread;i<=words;i+=THREADS){int n=0;for(int j=0;j<i;++j)n+=__popc(bits[j]);before[i]=n;}
 __syncthreads();
 auto seen=[&](int c){return bits[c>>5]>>(c&31)&1;};
 auto number=[&](int c){return u32(before[c>>5]+__popc(bits[c>>5]&~(~0u<<(c&31))));};
 for(int c=thread;c<b.stride;c+=THREADS){
  const bool here=c<all && seen(c);
  if(!here)policy[c]=UNSEEN;
  if(c<all){map.before[c]=u16(number(c));map.codes[c]=u8(codes[c]|(here?SEEN:0));}
  if(!here)continue;
  const int y=c/w,x=c-y*w;const bool up=y>0,down=y<h-1,left=x>0,right=x<w-1;
  auto at=[&](bool inside,int other){return inside && seen(other)?number(other):NOWHERE;};
  map.where[number(c)]={at(up,c-w)|at(up && right,c-w+1)<<16,at(left,c-1)|at(right,c+1)<<16,at(down && left,c+w-1)|at(down,c+w)<<16,u32(c)|u32(c+y*REACH)<<16};
 }
 for(int y=thread;y<h;y+=THREADS)for(int x=0;x<w;){
  const int c=y*w+x;if(!seen(c)){++x;continue;}
  u32 mask=0;for(int i=0;i<RUN && x+i<w;++i)mask|=seen(c+i)<<i;
  map.runs[atomicAdd(runs,1)]={u32(c+y*REACH)|number(c)<<16,mask};x+=RUN;
 }
 __syncthreads();
 b.cells=before[words];b.runs=*runs;
 __syncthreads();
}

// The features of a cell in hexnet's stem order as bytes, UNIT for one: see hexnet_flat.cu's `expand`.
INLINE void features(const u8* codes,const Board& b,int remaining,int cell,uint4& a,uint4& c){
 const int w=b.width,h=b.height,y=cell/w,x=cell-y*w;
 const int e=min(REACH,w-1-x),o=min(REACH,x),s=min(REACH,h-1-y),n=min(REACH,y);
 const u32 here=codes[cell];
 const int step[3]={1,w,1-w},ahead[3]={e,s,min(e,n)},behind[3]={o,n,min(o,s)};
 int best[2][3],windows[2][4]={{0,0,0,0},{0,0,0,0}};
 each<3>([&](auto axis_){
  constexpr int axis=axis_.value;u32 stones[2]={0,0},seen=0;
  for(int i=-behind[axis];i<=ahead[axis];++i){
   const u32 q=codes[cell+i*step[axis]];const int at=i+REACH;stones[0]|=(q&1)<<at;stones[1]|=(q>>1&1)<<at;seen|=(q>>5&1)<<at;}
  best[0][axis]=best[1][axis]=0;
  // Window j covers offsets j-5..j, and counts only when the network sees all of it.
  each<6>([&](auto j_){constexpr int j=j_.value;if((seen>>j&63)==63){
   const int mine=__popc(stones[0]>>j&63),theirs=__popc(stones[1]>>j&63);
   if(!theirs)best[0][axis]=max(best[0][axis],mine);
   if(!mine)best[1][axis]=max(best[1][axis],theirs);
   each<4>([&](auto k_){constexpr int k=k_.value;windows[0][k]+=!theirs && mine>=k+2;windows[1][k]+=!mine && theirs>=k+2;});
  }});
 });
 const int mine=max(best[0][0],max(best[0][1],best[0][2])),theirs=max(best[1][0],max(best[1][1],best[1][2]));
 const bool empty=!(here&(OWN|OPPONENT));
 auto flags=[](bool p,bool q,bool r,bool t){return u32(p)*UNIT|u32(q)*UNIT<<8|u32(r)*UNIT<<16|u32(t)*UNIT<<24;};
 auto parts=[](int p,int q,int r,int t,int unit){return u32(p*unit|q*unit<<8|r*unit<<16)|u32(t*unit)<<24;};
 a={flags(here&OWN,here&OPPONENT,here&LEGAL,true),flags(remaining==1,remaining!=1,here&THIS_TURN,here&LAST_TURN),
    parts(best[0][0],best[0][1],best[0][2],best[1][0],UNIT/6),u32((best[1][1]|best[1][2]<<8)*(UNIT/6))|flags(false,false,empty && mine>=4,empty && theirs>=4)};
 c={flags(empty && mine>=5,empty && theirs>=5,false,false)|u32((windows[0][0]<<16)*(UNIT/18))|u32(windows[0][1]*(UNIT/18))<<24,
    parts(windows[0][2],windows[0][3],windows[1][0],windows[1][1],UNIT/18),u32((windows[1][2]|windows[1][3]<<8)*(UNIT/18)),0};
}

// The seven-tap hex convolution of 32*KS byte channels into CHANNELS sums. fill(low,high,stride) loads the bytes of cells
// low..high-1 as shared[plane*stride+cell-low]; emit(cell,half,last,sum) takes the sums of the 32 cells from `cell` for one half
// of the outputs: sum[m][j] is the fragment of cells cell+16*m.. and outputs 48*half+8*j.. (PTX: rows lane/4 and lane/4+8,
// columns 2*(lane%4) and the next), each SUM more than its value; cells from `last` on are not the band's.
// weights: the bytes of mma's B fragments [2 halves][7 taps][KS][3 pairs of tiles][32 lanes]. A board that shared memory cannot hold
// passes in bands, each with the neighbours of its cells.
template<int KS,class Fill,class Emit>
INLINE void convolve(const Board& b,const Map& map,const uint4* weights,Fill fill,Emit emit){
 constexpr int STRIDE=ROOM/(2*KS),OUTSIDE=STRIDE-1;    // the last slot stands for every cell that the network does not see
 const int thread=threadIdx.x,lane=thread&31,w=b.width;
 for(int first=0,last;first<b.cells;first=last){
  int low=0,high=b.cells;last=b.cells;
  if(b.cells>OUTSIDE){
   last=min(b.cells,first+(OUTSIDE-2*w)/32*32);
   const int top=int(map.where[first].w&NOWHERE)-w,bottom=int(map.where[last-1].w&NOWHERE)+w+1;
   if(top>0)low=map.before[top];
   if(bottom<b.height*w)high=map.before[bottom];
  }
  fill(low,high,STRIDE);
  if(thread<2*KS)shared[thread*STRIDE+OUTSIDE]={0,0,0,0};
  __syncthreads();
  const u32 base=shared_address(shared)+(lane>>4)*STRIDE*16;
  auto address=[&](u32 number){return base+16*min(number-u32(low),u32(OUTSIDE));};    // NOWHERE is far beyond
  for(int unit=thread>>5;unit<(last-first+31)/32*2;unit+=WARPS){
   const int cell=first+(unit>>1)*32,half=unit&1;u32 at[2][7];
   each<2>([&](auto m){
    const int c=cell+16*m.value+(lane&15);uint4 v={~0u,~0u,~0u,~0u};if(c<last)v=map.where[c];
    u32* a=at[m.value];a[0]=address(v.x&NOWHERE);a[1]=address(v.x>>16);a[2]=address(v.y&NOWHERE);a[3]=address(c<last?u32(c):NOWHERE);
    a[4]=address(v.y>>16);a[5]=address(v.z&NOWHERE);a[6]=address(v.z>>16);
   });
   // The 32 channels of one tap at a time: their bytes and weights, those of the next step under way while this one multiplies.
   constexpr int STEPS=7*KS;const uint4* packed=weights+half*(STEPS*3*32)+lane;
   struct Step { u32 a[2][4];uint4 f[3]; } now,next;
   auto load=[&](auto i,Step& s){
    each<3>([&](auto j){s.f[j.value]=packed[(i.value*3+j.value)*32];});
    each<2>([&](auto m){ldmatrix(s.a[m.value],at[m.value][i.value/KS]+i.value%KS*2*16*STRIDE);});
   };
   int sum[2][6][4];each<2>([&](auto m){each<6>([&](auto j){each<4>([&](auto i){sum[m.value][j.value][i.value]=SUM;});});});
   load(Int<0>(),now);
   each<STEPS>([&](auto i){
    if constexpr(i.value+1<STEPS)load(Int<i.value+1>(),next);
    each<2>([&](auto m){each<3>([&](auto j){const uint4 v=now.f[j.value];
     mma8(sum[m.value][2*j.value],now.a[m.value],v.x,v.y);mma8(sum[m.value][2*j.value+1],now.a[m.value],v.z,v.w);});});
    if constexpr(i.value+1<STEPS)now=next;
   });
   emit(cell,half,last,sum);
  }
  __syncthreads();
 }
}
INLINE float value_of(int sum){return as_float(sum)-12582912.f;}
// The two channels of a fragment that lane holds, of eight times `group` channels in the array x at a cell.
INLINE u32* pair_at(uint4* x,const Board& b,int group,int cell){return reinterpret_cast<u32*>(x+group*b.stride+cell)+(threadIdx.x&3);}

// out (+)= sums*gain as binary16. With TOTALS the sums and maxima of the positive sums go to the end of shared memory: unsigned
// eighths of the former, [CHANNELS] each.
template<bool ADD,bool TOTALS> INLINE void store(const Board& b,uint4* out,const float* gain,int cell,int half,int last,int (&sum)[2][6][4]){
 const int lane=threadIdx.x&31,row=lane>>2;const float* g=gain+half*48+2*(lane&3);
 float scale[6][2];each<6>([&](auto j){const float2 v=*reinterpret_cast<const float2*>(g+8*j.value);scale[j.value][0]=v.x;scale[j.value][1]=v.y;});
 u32 old[2][6][2];
 if(ADD)each<2>([&](auto m){if(cell+16*m.value<last)each<6>([&](auto j){each<2>([&](auto r){
  old[m.value][j.value][r.value]=*pair_at(out,b,half*6+j.value,cell+16*m.value+row+8*r.value);});});});
 each<2>([&](auto m){if(cell+16*m.value<last)each<6>([&](auto j){each<2>([&](auto r){
  const int* v=sum[m.value][j.value]+2*r.value;u32 pair=pack2(value_of(v[0])*scale[j.value][0],value_of(v[1])*scale[j.value][1]);
  if(ADD)pair=add2(pair,old[m.value][j.value][r.value]);
  *pair_at(out,b,half*6+j.value,cell+16*m.value+row+8*r.value)=pair;});});});
 if(TOTALS){
  int* totals=reinterpret_cast<int*>(shared+ROOM),*tops=totals+CHANNELS;
  each<6>([&](auto j){each<2>([&](auto i){
   int total=0,top=0;
   each<2>([&](auto m){each<2>([&](auto r){const int v=max(0,sum[m.value][j.value][2*r.value+i.value]-SUM);total+=v;top=max(top,v);});});
   for(int d=4;d<32;d*=2){total+=__shfl_xor_sync(0xffffffffu,total,d);top=max(top,__shfl_xor_sync(0xffffffffu,top,d));}
   if(lane<4){const int channel=half*48+8*j.value+2*lane+i.value;atomicAdd(totals+channel,total>>3);atomicMax(tops+channel,top);}
  });});
 }
}

// Part `slot` of PARTS of the product of a row of 2*CHANNELS weights and the values in shared memory.
template<int PARTS> INLINE float product(const float* row,const float4* value,int slot){
 constexpr int N=2*CHANNELS/4,AHEAD=6;static_assert(N%(AHEAD*PARTS)==0,"whole rounds");
 float sum=0;const float4* weights=reinterpret_cast<const float4*>(row);
 for(int i=slot;i<N;i+=AHEAD*PARTS){
  float4 w[AHEAD];
  each<AHEAD>([&](auto k){w[k.value]=weights[i+k.value*PARTS];});
  each<AHEAD>([&](auto k){const float4 v=value[i+k.value*PARTS],u=w[k.value];sum+=u.x*v.x+u.y*v.y+u.z*v.z+u.w*v.w;});
 }
 return sum;
}

// From the totals of `store` to a bias of each channel, at the end of shared memory: linear(mean, max) of relu(y).
// weights: binary32 [CHANNELS][2*CHANNELS], then the CHANNELS biases.
INLINE void pooled_bias(const Board& b,const float* gain,const float* weights){
 const int thread=threadIdx.x;const int* totals=reinterpret_cast<const int*>(shared+ROOM),*tops=totals+CHANNELS;
 float* value=reinterpret_cast<float*>(shared),*part=value+2*CHANNELS;
 if(thread<CHANNELS){const float g=gain[thread];value[thread]=float(u32(totals[thread]))*8.f*g/float(b.cells);value[CHANNELS+thread]=float(tops[thread])*g;}
 __syncthreads();
 if(thread<2*CHANNELS)part[thread]=product<2>(weights+(thread>>1)*2*CHANNELS,reinterpret_cast<const float4*>(value),thread&1);
 __syncthreads();
 if(thread<CHANNELS/2){
  const float2 bias=reinterpret_cast<const float2*>(weights+CHANNELS*2*CHANNELS)[thread];const float* p=part+4*thread;
  reinterpret_cast<u32*>(shared+ROOM)[thread]=pack2(p[0]+p[1]+bias.x,p[2]+p[3]+bias.y);
 }
 __syncthreads();
}

// z = bytes(v+lines(v)), v = y (+ the bias at the end of shared memory): hexnet.LineConv, eleven taps along each of the three axes.
// taps: [31][GROUPS]; ten per axis (offsets -5..-1, 1..5) for (1,0), (0,1), (1,-1), then the centre taps' sum plus one.
// Shared memory holds as many groups at a time as fit, each on a slab of the whole rectangle with zeros for the cells not seen, in REACH more
// columns and in REACH rows above and below it, which neighbouring slabs share: so every tap of a cell reads its value or zero. A rectangle
// that does not fit passes in bands of rows. A thread computes one run of a group. The cells it needs from a row above or below are one
// stretch: those of the vertical taps and those of the diagonal taps, shifted by the row distance, overlap.
INLINE void lines(const Board& b,const Map& map,const uint4* y,const uint4* taps,const uint4* quant,bool biased,uint4* z){
 constexpr int LONG=RUN+2*REACH;
 const int thread=threadIdx.x,w=b.width+REACH,tall=ROOM/w;const bool whole=b.height+2*REACH<=tall;
 const int rows=whole?b.height:tall-2*REACH,slab=(rows+REACH)*w,most=whole?min(GROUPS,(ROOM-REACH*w)/slab):1;
 for(int from=0;from<GROUPS;from+=most)for(int top=0;top<b.height;top+=rows){
  const int groups=min(most,GROUPS-from),shift=(REACH-top)*w;
  if(from==0 || !whole){
   for(int i=thread;i<REACH*w+groups*slab;i+=THREADS)shared[i]={0,0,0,0};
   __syncthreads();
  }
  struct Placed { uint4 v;int at; };
  spread<4>(groups,0,b.cells,[&](int g,int c){return Placed{y[(from+g)*b.stride+c],int(map.where[c].w>>16)+shift};},
   [&](int g,int c,Placed p){if(whole || (p.at>=0 && p.at<REACH*w+slab))shared[g*slab+p.at]=biased?add8(p.v,shared[ROOM+from+g]):p.v;});
  __syncthreads();
  for(int item=thread;item<groups*b.runs;item+=THREADS){
   const int g=item%groups,group=from+g;const uint2 run=map.runs[item/groups];const int place=int(run.x&NOWHERE)+shift;
   if(!whole && (place<REACH*w || place>=slab))continue;
   const uint4* cell=shared+g*slab+place;uint4 sum[RUN];
   {
    uint4 v[LONG];
    each<LONG>([&](auto i){v[i.value]=cell[i.value-REACH];});
    const uint4 centre=taps[30*GROUPS+group];
    each<RUN>([&](auto c){sum[c.value]=fma8(v[c.value+REACH],centre,{0,0,0,0});});
    each<2*REACH>([&](auto i){
     constexpr int I=i.value,D=I<REACH?I-REACH:I-REACH+1;const uint4 tap=taps[I*GROUPS+group];
     each<RUN>([&](auto c){sum[c.value]=fma8(v[c.value+REACH+D],tap,sum[c.value]);});
    });
   }
   each<2*REACH>([&](auto i){
    // The row at y+D holds the vertical taps at offset D and the diagonal ones at offset -D.
    constexpr int I=i.value,D=I<REACH?I-REACH:I-REACH+1,FAR=D<0?-D:D;
    const uint4* row=cell+D*w-(D>0?D:0);uint4 v[RUN+FAR];
    each<RUN+FAR>([&](auto j){v[j.value]=row[j.value];});
    const uint4 vertical=taps[(2*REACH+I)*GROUPS+group],diagonal=taps[(4*REACH+(D>0?REACH-D:REACH-1-D))*GROUPS+group];
    each<RUN>([&](auto c){constexpr int X=c.value;sum[X]=fma8(v[X+(D>0?0:FAR)],diagonal,fma8(v[X+(D>0?D:0)],vertical,sum[X]));});
   });
   const uint4 scale=quant[group],bias=quant[GROUPS+group];uint2* out=reinterpret_cast<uint2*>(z+(group>>1)*b.stride+(run.x>>16))+(group&1);
   each<RUN>([&](auto c){if(run.y>>c.value&1){*out=bytes(sum[c.value],scale,bias);out+=2;}});
  }
  __syncthreads();
 }
}

// The heads. The far logit, the win and the doubt come from the trunk's normalized pooled mean and max, and so does a bias of each
// hidden channel of the policy. value weights, binary32: far [192], far bias and three unused; hidden [VALUE_HIDDEN][192], hidden biases
// [VALUE_HIDDEN]; win and doubt [2][VALUE_HIDDEN], their biases and two unused; context [POLICY_HIDDEN][192].
// Policy weights: binary16 B fragments [CHANNELS/16][POLICY_HIDDEN/16][32 lanes]; tail, binary32: hidden biases [POLICY_HIDDEN], policy
// weights [POLICY_HIDDEN], policy bias.
INLINE void heads(const Board& b,const Map& map,const uint4* x,const uint4* norm,const uint4* policy_weights,const float* tail,const float* weights,float* policy,float* far,float* values){
 constexpr int ROWS=THREADS/GROUPS,AHEAD=6,CONTEXT=POLICY_HIDDEN,HIDDEN=VALUE_HIDDEN,OUTPUTS=HIDDEN+1+CONTEXT;
 static_assert(CONTEXT<=THREADS && CONTEXT<=4*SIDE,"the context lies where a pooled block's bias does");
 const int thread=threadIdx.x,lane=thread&31,warp=thread>>5,n=b.cells;
 {
  float (*part)[2][CHANNELS]=reinterpret_cast<float(*)[2][CHANNELS]>(shared);
  const int row=thread/GROUPS,group=thread%GROUPS;
  if(row<ROWS){
   const uint4 scale=norm[group],bias=norm[GROUPS+group];uint4 top={0,0,0,0};float sum[8]={0,0,0,0,0,0,0,0};
   for(int c=row;c<n;c+=AHEAD*ROWS){
    uint4 v[AHEAD];
    each<AHEAD>([&](auto i){v[i.value]=x[group*b.stride+min(c+i.value*ROWS,n-1)];});
    each<AHEAD>([&](auto i){if(c+i.value*ROWS<n){
     const uint4 a=fma_relu8(v[i.value],scale,bias);top=max8(top,a);
     sum[0]+=low2(a.x);sum[1]+=high2(a.x);sum[2]+=low2(a.y);sum[3]+=high2(a.y);sum[4]+=low2(a.z);sum[5]+=high2(a.z);sum[6]+=low2(a.w);sum[7]+=high2(a.w);
    }});
   }
   const u32 peak[4]={top.x,top.y,top.z,top.w};
   each<8>([&](auto i){constexpr int I=i.value;part[row][0][group*8+I]=sum[I];part[row][1][group*8+I]=I&1?high2(peak[I/2]):low2(peak[I/2]);});
  }
  __syncthreads();
  float* value=reinterpret_cast<float*>(part+ROWS);
  if(thread<2*CHANNELS){
   const int c=thread%CHANNELS,kind=thread/CHANNELS;float total=0;
   for(int r=0;r<ROWS;++r)total=kind?max(total,part[r][1][c]):total+part[r][0][c];
   value[thread]=kind?total:total/float(max(1,n));
  }
  __syncthreads();
  float* output=reinterpret_cast<float*>(shared);    // output HIDDEN is the far logit, those after it the context
  const float* matrix=weights+2*CHANNELS+4,*biases=matrix+HIDDEN*2*CHANNELS,*win=biases+HIDDEN,*doubt=win+HIDDEN,*last=doubt+HIDDEN,*context=last+4;
  static_assert(2*OUTPUTS<=ROWS*2*CHANNELS,"the products lie before the values");
  for(int i=thread;i<OUTPUTS;i+=THREADS)
   output[i]=product<1>(i<HIDDEN?matrix+i*2*CHANNELS:i==HIDDEN?weights:context+(i-HIDDEN-1)*2*CHANNELS,reinterpret_cast<const float4*>(value),0);
  __syncthreads();
  float* sums=output+OUTPUTS;
  {
   float a=0,d=0;for(int i=thread;i<HIDDEN;i+=THREADS){const float unit=max(0.f,output[i]+biases[i]);a+=unit*win[i];d+=unit*doubt[i];}
   for(int s=1;s<32;s*=2){a+=__shfl_xor_sync(0xffffffffu,a,s);d+=__shfl_xor_sync(0xffffffffu,d,s);}
   if(lane==0){sums[2*warp]=a;sums[2*warp+1]=d;}
  }
  if(thread<CONTEXT)reinterpret_cast<float*>(shared+ROOM)[thread]=output[HIDDEN+1+thread];
  __syncthreads();
  if(thread==0){
   float a=last[0],d=last[1];for(int i=0;i<WARPS;++i){a+=sums[2*i];d+=sums[2*i+1];}
   values[2*blockIdx.x]=a;values[2*blockIdx.x+1]=d;far[blockIdx.x]=output[HIDDEN]+weights[2*CHANNELS];
  }
  __syncthreads();
 }
 // Each cell's policy logit: relu(norm) -> 1x1 to POLICY_HIDDEN (+ the context) -> relu -> 1x1 to one. A warp computes 16 cells at a time.
 constexpr int TILES=POLICY_HIDDEN/8;
 uint4 (*slab)[16]=reinterpret_cast<uint4(*)[16]>(shared+warp*GROUPS*16);
 const float* context=reinterpret_cast<const float*>(shared+ROOM);
 const u32 base=shared_address(slab)+(lane>>4)*256+(lane&15)*16;
 float hidden_bias[TILES][2],weight[TILES][2];
 each<TILES>([&](auto j){each<2>([&](auto i){const int c=8*j.value+2*(lane&3)+i.value;hidden_bias[j.value][i.value]=tail[c]+context[c];weight[j.value][i.value]=tail[POLICY_HIDDEN+c];});});
 for(int first=16*warp;first<n;first+=16*WARPS){
  uint4 v[6];
  each<6>([&](auto i){const int unit=lane+32*i.value,group=unit>>4,cell=first+(unit&15);v[i.value]={0,0,0,0};if(cell<n)v[i.value]=x[group*b.stride+cell];});
  each<6>([&](auto i){const int unit=lane+32*i.value,group=unit>>4,cell=first+(unit&15);
   slab[group][unit&15]=cell<n?fma_relu8(v[i.value],norm[group],norm[GROUPS+group]):v[i.value];});
  __syncwarp();
  float sum[TILES][4]={};
  each<CHANNELS/16>([&](auto k){
   u32 a[4];ldmatrix(a,base+k.value*512);
   each<TILES/2>([&](auto j){const uint4 f=policy_weights[(k.value*(TILES/2)+j.value)*32+lane];mma16(sum[2*j.value],a,f.x,f.y);mma16(sum[2*j.value+1],a,f.z,f.w);});
  });
  float logit[2]={0,0};
  each<TILES>([&](auto j){each<4>([&](auto i){logit[i.value/2]+=max(0.f,sum[j.value][i.value]+hidden_bias[j.value][i.value&1])*weight[j.value][i.value&1];});});
  each<2>([&](auto r){
   float total=logit[r.value];total+=__shfl_xor_sync(0xffffffffu,total,1);total+=__shfl_xor_sync(0xffffffffu,total,2);
   const int cell=first+(lane>>2)+8*r.value;if((lane&3)==0 && cell<n)policy[map.where[cell].w&NOWHERE]=total+tail[2*POLICY_HIDDEN];
  });
 }
}

// Block i takes positions[i]: the bytes of its cells from codes+offset, 512 bytes of scratch a cell from scratch+512*offset; its policy
// logits go to policy+offset, UNSEEN for the cells that the network does not see, its far logit to far[i] and the logits of its win and doubt to
// values[2*i]. Offsets are multiples of 16, and a position's arrays end at the next one. `weights` starts with the Plan.
extern "C" __global__ void SOLO solo(const u8* codes,const Position* positions,const uint4* weights,uint4* scratch,float* policy,float* far,float* values){
 const Position at=positions[blockIdx.x];const int cells=int(at.height*at.width);
 Board b={int(at.height),int(at.width),(cells+15)&~15,0,0};
 const Plan& plan=*reinterpret_cast<const Plan*>(weights);
 uint4* x=scratch+at.offset*32,*y=x+GROUPS*b.stride,*z=y+GROUPS*b.stride;
 Map map;map.where=z+PLANES*b.stride;map.runs=reinterpret_cast<uint2*>(map.where+b.stride);map.before=reinterpret_cast<u16*>(map.runs+b.stride);
 map.codes=reinterpret_cast<u8*>(map.before+b.stride);
 if(cells){
  survey(b,map,codes+at.offset,plan.reach,policy+at.offset);
  {
   const float* gain=reinterpret_cast<const float*>(weights+plan.stem_gain);const int remaining=int(at.remaining);
   convolve<1>(b,map,weights+plan.stem,[&](int low,int high,int stride){
     for(int c=low+int(threadIdx.x);c<high;c+=THREADS)features(map.codes,b,remaining,int(map.where[c].w&NOWHERE),shared[c-low],shared[stride+c-low]);
    },[&](int cell,int half,int last,int (&sum)[2][6][4]){store<false,false>(b,x,gain,cell,half,last,sum);});
  }
  for(int i=0;i<plan.blocks;++i){
   const Layer& layer=plan.layers[i];const bool pooled=layer.pool>=0;
   const uint4* quant=weights+layer.quant1;const float* gain=reinterpret_cast<const float*>(weights+layer.gain1);
   if(pooled && threadIdx.x<SIDE)shared[ROOM+threadIdx.x]={0,0,0,0};
   struct Two { uint4 a,b; };
   convolve<3>(b,map,weights+layer.conv1,[&](int low,int high,int stride){
     spread<3>(PLANES,low,high,[&](int p,int c){return Two{x[2*p*b.stride+c],x[(2*p+1)*b.stride+c]};},[&](int p,int c,Two v){
      const uint2 l=bytes(v.a,quant[2*p],quant[GROUPS+2*p]),r=bytes(v.b,quant[2*p+1],quant[GROUPS+2*p+1]);
      shared[p*stride+c-low]={l.x,l.y,r.x,r.y};});
    },[&](int cell,int half,int last,int (&sum)[2][6][4]){
     if(pooled)store<false,true>(b,y,gain,cell,half,last,sum);else store<false,false>(b,y,gain,cell,half,last,sum);
    });
   if(pooled)pooled_bias(b,gain,reinterpret_cast<const float*>(weights+layer.pool));
   lines(b,map,y,weights+layer.taps,weights+layer.quant2,pooled,z);
   gain=reinterpret_cast<const float*>(weights+layer.gain2);
   convolve<3>(b,map,weights+layer.conv2,[&](int low,int high,int stride){
     spread<6>(PLANES,low,high,[&](int p,int c){return z[p*b.stride+c];},[&](int p,int c,uint4 v){shared[p*stride+c-low]=v;});
    },[&](int cell,int half,int last,int (&sum)[2][6][4]){store<true,false>(b,x,gain,cell,half,last,sum);});
  }
 }
 heads(b,map,x,weights+plan.norm,weights+plan.policy,reinterpret_cast<const float*>(weights+plan.policy_tail),reinterpret_cast<const float*>(weights+plan.value),policy+at.offset,far,values);
}

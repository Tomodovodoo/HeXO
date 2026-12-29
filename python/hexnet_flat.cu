// Flat HexNet and HexNet2 inference for one batch of positions of any crop sizes.
//
// Only crop cells exist: every position contributes its height*width crop rectangle row by row, and the positions of
// a batch follow each other. The crop of a HexNet2 is its board, the stones' box and the margin around it. An activation is [cells][CHANNELS] binary16, so there is no canvas or batch padding and
// no mask. Cells outside a crop read as zero in every convolution, as in hexnet.HexNet. A position with fewer than
// LINE_RUN cells, none on a HexNet2's board without stones, is followed by filler cells up to that number, which no cell
// sees and whose outputs mean nothing.
//
// A cell's `geo` word holds its crop width, its distance to each crop edge and its position's index, which is all a
// kernel needs to find neighbours by flat index: (x+dx, y+dy) is cell + dy*width + dx.
//
// Convolutions run on tensor cores (mma.m16n8k16 with binary16 operands and accumulators). A block loads the
// contiguous run of cells its outputs can see into shared memory once, and ldmatrix gathers each tap's rows from
// there by address, so neighbourhoods are never copied out.
typedef unsigned char u8;
typedef unsigned int u32;
#define INLINE __device__ __forceinline__

constexpr int CHANNELS=96,GROUPS=CHANNELS/8;   // a group is the eight binary16 channels of one uint4
constexpr int INPUTS=32;                       // the input features, zero-padded to whole tensor-core tiles
constexpr int REACH=5;                         // cells a line kernel extends to each side

// hexnet_flat.py compiles this file with the block shapes it packs weights for and src/hexnet_cuda.cpp launches:
// TILES, the last four arguments of `convolve` before its flags, and LINE_RUN, the cells of a line kernel thread. The
// network gives POLICY_HIDDEN and VALUE_HIDDEN, the channels between the layers of its heads, and HEXNET2, whether it has
// what hexnet2 adds: eight more input features, and a bias of the policy's hidden channels from the pooled board.
#if !defined(TILES) || !defined(LINE_RUN) || !defined(POLICY_HIDDEN) || !defined(VALUE_HIDDEN) || !defined(HEXNET2)
#error "Compile hexnet_flat.cu through hexnet_flat.kernels"
#endif

// ---- packed binary16 arithmetic ----
INLINE u32 fma2(u32 a,u32 b,u32 c){u32 r;asm("fma.rn.f16x2 %0,%1,%2,%3;":"=r"(r):"r"(a),"r"(b),"r"(c));return r;}
INLINE u32 fma_relu2(u32 a,u32 b,u32 c){u32 r;asm("fma.rn.relu.f16x2 %0,%1,%2,%3;":"=r"(r):"r"(a),"r"(b),"r"(c));return r;}
INLINE u32 add2(u32 a,u32 b){u32 r;asm("add.rn.f16x2 %0,%1,%2;":"=r"(r):"r"(a),"r"(b));return r;}
INLINE u32 max2(u32 a,u32 b){u32 r;asm("max.f16x2 %0,%1,%2;":"=r"(r):"r"(a),"r"(b));return r;}
INLINE u32 pack2(float a,float b){u32 r;asm("{.reg .f16 x,y;cvt.rn.f16.f32 x,%1;cvt.rn.f16.f32 y,%2;mov.b32 %0,{x,y};}":"=r"(r):"f"(a),"f"(b));return r;}
INLINE float low2(u32 a){float r;asm("{.reg .f16 x,y;mov.b32 {x,y},%1;cvt.f32.f16 %0,x;}":"=f"(r):"r"(a));return r;}
INLINE float high2(u32 a){float r;asm("{.reg .f16 x,y;mov.b32 {x,y},%1;cvt.f32.f16 %0,y;}":"=f"(r):"r"(a));return r;}
INLINE uint4 fma8(uint4 a,uint4 b,uint4 c){return {fma2(a.x,b.x,c.x),fma2(a.y,b.y,c.y),fma2(a.z,b.z,c.z),fma2(a.w,b.w,c.w)};}
INLINE uint4 fma_relu8(uint4 a,uint4 b,uint4 c){return {fma_relu2(a.x,b.x,c.x),fma_relu2(a.y,b.y,c.y),fma_relu2(a.z,b.z,c.z),fma_relu2(a.w,b.w,c.w)};}
INLINE uint4 add8(uint4 a,uint4 b){return {add2(a.x,b.x),add2(a.y,b.y),add2(a.z,b.z),add2(a.w,b.w)};}
INLINE uint4 max8(uint4 a,uint4 b){return {max2(a.x,b.x),max2(a.y,b.y),max2(a.z,b.z),max2(a.w,b.w)};}

// ---- tensor cores: PTX ISA 8.5, 9.7.13.4 (mma.m16n8k16 fragments, ldmatrix.m8n8.x4) ----
INLINE void mma(float (&c)[4],const u32 (&a)[4],u32 b0,u32 b1){
 asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
  :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}
// Binary16 accumulators: twice the rate of binary32 ones on GeForce tensor cores.
INLINE void mma(u32 (&c)[2],const u32 (&a)[4],u32 b0,u32 b1){
 asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
  :"+r"(c[0]),"+r"(c[1]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}
// The A fragment of a 16x16 tile whose lane l names the shared address of row l%16, columns 8*(l/16)..+7.
INLINE void ldmatrix(u32 (&a)[4],u32 address){
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]):"r"(address));
}
INLINE u32 shared_address(const void* p){u32 r;asm("{.reg .u64 s;cvta.to.shared.u64 s,%1;cvt.u32.u64 %0,s;}":"=r"(r):"l"(p));return r;}

// ---- geometry ----
INLINE int width_of(u32 geo){return int(geo&511);}
INLINE int east(u32 geo){return int(geo>>9&7);}     // cells to the crop's edge, at most REACH
INLINE int west(u32 geo){return int(geo>>12&7);}
INLINE int south(u32 geo){return int(geo>>15&7);}
INLINE int north(u32 geo){return int(geo>>18&7);}
INLINE int position_of(u32 geo){return int(geo>>21);}

// f(Int<0>), ..., f(Int<N-1>): a loop whose index is a constant in every copy of its body, so that the arrays it
// indexes stay in registers.
template<int V> struct Int { static constexpr int value=V; };
template<int N,int I=0,class F> INLINE void each(F&& f){if constexpr(I<N){f(Int<I>());each<N,I+1>(f);}}

struct Position {
 u32 offset,height,width,remaining;
 INLINE int first()const {return int(offset);}
 INLINE int last()const {return int(offset+height*width);}
};
// Input byte of a cell: own stone, opponent stone, legal, stone placed this turn, stone of the opponent's last turn.
enum { OWN=1,OPPONENT=2,LEGAL=4,THIS_TURN=8,LAST_TURN=16 };

// Per cell: the geo word and the input features in hexnet's stem order: the eight hexcrop planes, then
// hexnet.LineFeatures (best open six-window counts over 6 for own and opponent on each axis, then four threat planes),
// then hexnet2's: the open windows with at least 2, 3, 4 and 5 own stones, then opponent stones, over 18.
// `positions` has count+1 entries; the last offset is the number of cells, filler included.
extern "C" __global__ void expand(const u8* cells,const Position* positions,int count,u32* geo,uint4* features){
 const int cell=blockIdx.x*blockDim.x+threadIdx.x;
 if(cell>=int(positions[count].offset))return;
 int first=0,last=count;
 while(last-first>1){int middle=(first+last)/2;if(int(positions[middle].offset)<=cell)first=middle;else last=middle;}
 const Position at=positions[first];
 uint4* out=features+cell*(INPUTS/8);
 if(cell>=at.last()){geo[cell]=at.width|u32(first)<<21;out[0]=out[1]=out[2]=out[3]={0,0,0,0};return;}
 const int w=int(at.width),h=int(at.height),local=cell-at.first(),y=local/w,x=local-y*w;
 const int e=min(REACH,w-1-x),o=min(REACH,x),s=min(REACH,h-1-y),n=min(REACH,y);
 geo[cell]=u32(w)|u32(e)<<9|u32(o)<<12|u32(s)<<15|u32(n)<<18|u32(first)<<21;
 const u32 here=cells[cell];
 const int step[3]={1,w,1-w},ahead[3]={e,s,min(e,n)},behind[3]={o,n,min(o,s)};
 int best[2][3],windows[2][4]={{0,0,0,0},{0,0,0,0}};
 for(int axis=0;axis<3;++axis){
  u32 stones[2]={0,0};
  for(int i=-behind[axis];i<=ahead[axis];++i){
   const u32 c=cells[cell+i*step[axis]];
   stones[0]|=(c&1)<<(i+REACH);stones[1]|=(c>>1&1)<<(i+REACH);
  }
  best[0][axis]=best[1][axis]=0;
  // Window j covers offsets j-5..j, and counts only when it lies inside the crop.
  for(int j=0;j<6;++j)if(j<=ahead[axis] && REACH-j<=behind[axis]){
   const int mine=__popc(stones[0]>>j&63),theirs=__popc(stones[1]>>j&63);
   if(!theirs)best[0][axis]=max(best[0][axis],mine);
   if(!mine)best[1][axis]=max(best[1][axis],theirs);
   if(HEXNET2)
    #pragma unroll
    for(int k=0;k<4;++k){windows[0][k]+=!theirs && mine>=k+2;windows[1][k]+=!mine && theirs>=k+2;}
  }
 }
 const int mine=max(best[0][0],max(best[0][1],best[0][2])),theirs=max(best[1][0],max(best[1][1],best[1][2]));
 const bool empty=!(here&(OWN|OPPONENT));
 auto bit=[&](u32 flag){return here&flag?1.f:0.f;};
 auto test=[&](bool value){return value?1.f:0.f;};
 out[0]={pack2(bit(OWN),bit(OPPONENT)),pack2(bit(LEGAL),1.f),pack2(test(at.remaining==1),test(at.remaining!=1)),pack2(bit(THIS_TURN),bit(LAST_TURN))};
 out[1]={pack2(best[0][0]/6.f,best[0][1]/6.f),pack2(best[0][2]/6.f,best[1][0]/6.f),pack2(best[1][1]/6.f,best[1][2]/6.f),
  pack2(test(empty && mine>=4),test(empty && theirs>=4))};
 auto share=[&](int side,int k){return pack2(windows[side][k]/18.f,windows[side][k+1]/18.f);};
 out[2]={pack2(test(empty && mine>=5),test(empty && theirs>=5)),share(0,0),share(0,2),share(1,0)};
 out[3]={share(1,2),0,0,0};
}

// out = conv(relu(in*scale+bias)) (+ out), the seven-tap hex convolution of [cells][INPUT] into [cells][CHANNELS].
// Without NORM the input is used as it is. A warp accumulates 16*M cells by 8*N outputs; MW by NW warps make a block.
// weights: binary16 in mma B-fragment order [NW][7 taps][INPUT/16][N/2][32 lanes]. norm: scale then bias, one uint4
// per group. `stride` is the shared capacity of a group in cells: at least the block's cells, twice the widest crop
// and one more, which stays zero and stands for every cell outside a crop.
template<int INPUT,int M,int N,int MW,int NW,bool NORM,bool ADD>
INLINE void convolve(const uint4* in,const uint4* weights,const uint4* norm,const u32* geo,uint4* out,int cells,int stride){
 extern __shared__ uint4 shared[];
 constexpr int BLOCK=16*M*MW,THREADS=32*MW*NW,PLANES=INPUT/8,ROWS=THREADS/PLANES,AHEAD=4;
 static_assert(8*N*NW==CHANNELS && N%2==0 && INPUT%16==0,"tiles must cover the convolution");
 const int thread=threadIdx.x,lane=thread&31,warp=thread>>5;
 const int first=blockIdx.x*BLOCK,last=min(first+BLOCK,cells);
 const int low=max(0,first-width_of(geo[first])),high=min(cells,last+width_of(geo[last-1]));
 if(thread<ROWS*PLANES){
  const int plane=thread%PLANES;
  uint4 scale,bias;if(NORM){scale=norm[plane];bias=norm[PLANES+plane];}
  for(int c=low+thread/PLANES;c<high;c+=AHEAD*ROWS){
   // Issue several loads before the first use: a thread waits for memory once per AHEAD rows.
   uint4 v[AHEAD];
   #pragma unroll
   for(int i=0;i<AHEAD;++i)if(c+i*ROWS<high)v[i]=in[(c+i*ROWS)*PLANES+plane];
   #pragma unroll
   for(int i=0;i<AHEAD;++i)if(c+i*ROWS<high)shared[plane*stride+c+i*ROWS-low]=NORM?fma_relu8(v[i],scale,bias):v[i];
  }
 }
 if(thread<PLANES)shared[thread*stride+stride-1]={0,0,0,0};
 __syncthreads();

 // Lane l addresses row l%16 of each tile, and its low or high eight channels.
 const int start=first+(warp%MW)*16*M+(lane&15);
 int width[M],index[M];u32 open[M];
 #pragma unroll
 for(int m=0;m<M;++m){
  const int c=start+16*m;const u32 g=c<last?geo[c]:0;
  const bool e=east(g),w=west(g),s=south(g),n=north(g);
  width[m]=width_of(g);index[m]=c-low;
  open[m]=c<last?u32(n)|u32(n&&e)<<1|u32(w)<<2|1u<<3|u32(e)<<4|u32(s&&w)<<5|u32(s)<<6:0;
 }
 const u32 base=shared_address(shared)+(lane>>4)*stride*16;
 const uint4* packed=weights+(warp/MW)*(7*(INPUT/16)*(N/2)*32)+lane;
 u32 sum[M][N][2];
 #pragma unroll
 for(int m=0;m<M;++m)
  #pragma unroll
  for(int j=0;j<N;++j)sum[m][j][0]=sum[m][j][1]=0;
 for(int tap=0;tap<7;++tap){
  const int dy=(tap+1)/3-1,dx=(tap+1)%3-1;
  u32 address[M];
  #pragma unroll
  for(int m=0;m<M;++m)address[m]=base+16*(open[m]>>tap&1?index[m]+dy*width[m]+dx:stride-1);
  #pragma unroll
  for(int k=0;k<INPUT/16;++k){
   uint4 b[N/2];u32 a[M][4];
   #pragma unroll
   for(int j=0;j<N/2;++j)b[j]=packed[j*32];
   packed+=N/2*32;
   #pragma unroll
   for(int m=0;m<M;++m){ldmatrix(a[m],address[m]);address[m]+=2*16*stride;}
   #pragma unroll
   for(int m=0;m<M;++m)
    #pragma unroll
    for(int j=0;j<N/2;++j){mma(sum[m][2*j],a[m],b[j].x,b[j].y);mma(sum[m][2*j+1],a[m],b[j].z,b[j].w);}
  }
 }
 __syncthreads();

 // Transpose through shared memory: fragments hold channel pairs, global memory wants whole groups.
 u32* pairs=reinterpret_cast<u32*>(shared);
 #pragma unroll
 for(int m=0;m<M;++m){
  const int row=(warp%MW)*16*M+16*m+(lane>>2);
  #pragma unroll
  for(int j=0;j<N;++j){
   const int pair=(warp/MW)*4*N+4*j+(lane&3);
   pairs[row*(CHANNELS/2)+pair]=sum[m][j][0];pairs[(row+8)*(CHANNELS/2)+pair]=sum[m][j][1];
  }
 }
 __syncthreads();
 constexpr int ROUNDS=(BLOCK*GROUPS+THREADS-1)/THREADS;
 const int size=(last-first)*GROUPS;uint4* target=out+first*GROUPS;uint4 old[ROUNDS];
 if(ADD){
  #pragma unroll
  for(int i=0;i<ROUNDS;++i)if(thread+i*THREADS<size)old[i]=target[thread+i*THREADS];
 }
 #pragma unroll
 for(int i=0;i<ROUNDS;++i)if(thread+i*THREADS<size){
  const uint4 v=shared[thread+i*THREADS];target[thread+i*THREADS]=ADD?add8(v,old[i]):v;
 }
}

extern "C" __global__ void conv_stem(const uint4* in,const uint4* weights,const uint4* norm,const u32* geo,uint4* out,int cells,int stride){
 convolve<INPUTS,TILES,false,false>(in,weights,norm,geo,out,cells,stride);
}
extern "C" __global__ void conv(const uint4* in,const uint4* weights,const uint4* norm,const u32* geo,uint4* out,int cells,int stride){
 convolve<CHANNELS,TILES,true,false>(in,weights,norm,geo,out,cells,stride);
}
extern "C" __global__ void conv_add(const uint4* in,const uint4* weights,const uint4* norm,const u32* geo,uint4* out,int cells,int stride){
 convolve<CHANNELS,TILES,true,true>(in,weights,norm,geo,out,cells,stride);
}

// out = v + lines(v), v = in (+ the position's bias): hexnet.LineConv, eleven taps along each of the three axes.
// taps: [31][GROUPS]; ten per axis (offsets -5..-1, 1..5) for (1,0), (0,1), (1,-1), then the centre taps' sum plus one.
//
// A block computes one group for blockDim.x runs of LINE_RUN cells, a run per thread. It first loads every cell those
// runs can see into shared memory, all at once: reading rows from global memory as the taps need them would wait for
// each. `reach` is REACH*(widest crop+1), so whatever a run's position, its neighbours lie in the block's slab of
// blockDim.x*LINE_RUN+2*reach cells. Runs of an odd length keep the lanes of a warp on different shared banks.
//
// The cells a run needs from a row above or below are one stretch: those of the vertical taps and those of the diagonal
// taps, shifted by the row distance, overlap. A crop must be at least LINE_RUN wide or a single row.
template<bool BIAS>
INLINE void lines(const uint4* in,const uint4* taps,const uint4* biases,const u32* geo,uint4* out,int cells,int reach){
 extern __shared__ uint4 shared[];
 constexpr int RUN=LINE_RUN,AHEAD=9;
 static_assert(RUN%2==1,"an even run length makes shared banks collide");
 const int run=threadIdx.x,runs=blockDim.x,group=blockIdx.x%GROUPS;
 const int first=blockIdx.x/GROUPS*runs*RUN,last=min(first+runs*RUN,cells),origin=first-reach;
 const int low=max(0,first-REACH*width_of(geo[first])),high=min(cells,last+REACH*width_of(geo[last-1]));
 for(int c=low+run;c<high;c+=AHEAD*runs){
  uint4 v[AHEAD];u32 at[AHEAD];
  each<AHEAD>([&](auto i){const int cell=c+i.value*runs;if(cell<high){v[i.value]=in[cell*GROUPS+group];if(BIAS)at[i.value]=geo[cell];}});
  each<AHEAD>([&](auto i){const int cell=c+i.value*runs;if(cell<high)shared[cell-origin]=BIAS?add8(v[i.value],biases[position_of(at[i.value])*GROUPS+group]):v[i.value];});
 }
 const int start=first+run*RUN;
 u32 at[RUN];uint4 sum[RUN];
 each<RUN>([&](auto c){at[c.value]=start+c.value<cells?geo[start+c.value]:0;});
 __syncthreads();
 if(start>=cells)return;
 // A run that meets two positions holds the end of the first one's last row and the start of the second one's first
 // row: whatever lies above belongs to the first and whatever lies below to the second.
 const u32 head=at[0],tail=start+RUN<=cells?at[RUN-1]:geo[cells-1];
 {
  const uint4* row=shared+start-REACH-origin;uint4 v[RUN+2*REACH];
  each<RUN+2*REACH>([&](auto i){v[i.value]=row[i.value];});
  const uint4 centre=taps[30*GROUPS+group];
  each<RUN>([&](auto c){sum[c.value]=fma8(v[c.value+REACH],centre,{0,0,0,0});});
  each<2*REACH>([&](auto i){
   constexpr int I=i.value,D=I<REACH?I-REACH:I-REACH+1;const uint4 tap=taps[I*GROUPS+group];
   each<RUN>([&](auto c){constexpr int X=c.value;if((D<0?west(at[X]):east(at[X]))>=(D<0?-D:D))sum[X]=fma8(v[X+REACH+D],tap,sum[X]);});
  });
 }
 each<2*REACH>([&](auto i){
  // The row at y+D holds the vertical taps at offset D and the diagonal ones at offset -D.
  constexpr int I=i.value,D=I<REACH?I-REACH:I-REACH+1,FAR=D<0?-D:D;
  const uint4* row=shared+start+D*width_of(D<0?head:tail)-(D>0?D:0)-origin;uint4 v[RUN+FAR];
  each<RUN+FAR>([&](auto j){v[j.value]=row[j.value];});
  const uint4 vertical=taps[(2*REACH+I)*GROUPS+group],diagonal=taps[(4*REACH+(D>0?REACH-D:REACH-1-D))*GROUPS+group];
  each<RUN>([&](auto c){
   constexpr int X=c.value;
   if((D<0?north(at[X]):south(at[X]))>=FAR){
    sum[X]=fma8(v[X+(D>0?D:0)],vertical,sum[X]);
    if((D<0?east(at[X]):west(at[X]))>=FAR)sum[X]=fma8(v[X+(D>0?0:FAR)],diagonal,sum[X]);
   }
  });
 });
 each<RUN>([&](auto c){if(start+c.value<cells)out[(start+c.value)*GROUPS+group]=sum[c.value];});
}
extern "C" __global__ void line(const uint4* in,const uint4* taps,const uint4* biases,const u32* geo,uint4* out,int cells,int reach){
 lines<false>(in,taps,biases,geo,out,cells,reach);
}
extern "C" __global__ void line_bias(const uint4* in,const uint4* taps,const uint4* biases,const u32* geo,uint4* out,int cells,int reach){
 lines<true>(in,taps,biases,geo,out,cells,reach);
}

// Mean and maximum over a position's cells of relu(in) or, with NORM, relu(in*scale+bias): value[0..95], value[96..191]
// in shared memory for all threads afterwards. One block per position, POOL_ROWS*GROUPS threads.
constexpr int POOL_ROWS=32;
template<bool NORM>
INLINE float* pooled(const uint4* in,const uint4* norm,const Position* positions){
 constexpr int AHEAD=4;
 __shared__ float part[POOL_ROWS][2][CHANNELS];
 __shared__ float value[2*CHANNELS];
 const int row=threadIdx.x/GROUPS,group=threadIdx.x%GROUPS;
 const int first=positions[blockIdx.x].first(),last=positions[blockIdx.x].last();
 uint4 scale,bias,top={0,0,0,0};if(NORM){scale=norm[group];bias=norm[GROUPS+group];}
 float sum[8]={0,0,0,0,0,0,0,0};
 for(int c=first+row;c<last;c+=AHEAD*POOL_ROWS){
  uint4 v[AHEAD];
  #pragma unroll
  for(int i=0;i<AHEAD;++i){v[i]={0,0,0,0};if(c+i*POOL_ROWS<last)v[i]=in[(c+i*POOL_ROWS)*GROUPS+group];}
  #pragma unroll
  for(int i=0;i<AHEAD;++i)if(c+i*POOL_ROWS<last){
   const uint4 a=NORM?fma_relu8(v[i],scale,bias):max8(v[i],{0,0,0,0});
   top=max8(top,a);
   sum[0]+=low2(a.x);sum[1]+=high2(a.x);sum[2]+=low2(a.y);sum[3]+=high2(a.y);
   sum[4]+=low2(a.z);sum[5]+=high2(a.z);sum[6]+=low2(a.w);sum[7]+=high2(a.w);
  }
 }
 const u32 peak[4]={top.x,top.y,top.z,top.w};
 #pragma unroll
 for(int i=0;i<8;++i){part[row][0][group*8+i]=sum[i];part[row][1][group*8+i]=i&1?high2(peak[i/2]):low2(peak[i/2]);}
 __syncthreads();
 if(threadIdx.x<2*CHANNELS){
  const int c=threadIdx.x%CHANNELS,kind=threadIdx.x/CHANNELS;float total=0;
  for(int r=0;r<POOL_ROWS;++r)total=kind?max(total,part[r][1][c]):total+part[r][0][c];
  value[threadIdx.x]=kind?total:total/float(max(1,last-first));
 }
 __syncthreads();
 return value;
}

// Each position's bias for a pooled block: linear(mean, max) of relu(in), as binary16 [positions][CHANNELS].
// weights: binary32 [CHANNELS][2*CHANNELS], then the CHANNELS biases.
extern "C" __global__ void pool(const uint4* in,const float4* weights,const Position* positions,uint4* biases){
 constexpr int PARTS=4;
 __shared__ float part[CHANNELS][PARTS];__shared__ u32 result[CHANNELS/2];
 const float4* value=reinterpret_cast<const float4*>(pooled<false>(in,nullptr,positions));
 const int output=threadIdx.x/PARTS,slot=threadIdx.x%PARTS;
 if(output<CHANNELS){
  float sum=0;const float4* row=weights+output*(2*CHANNELS/4);
  #pragma unroll 4
  for(int i=slot;i<2*CHANNELS/4;i+=PARTS){const float4 w=row[i],v=value[i];sum+=w.x*v.x+w.y*v.y+w.z*v.z+w.w*v.w;}
  part[output][slot]=sum;
 }
 __syncthreads();
 const int pair=threadIdx.x;
 if(pair<CHANNELS/2){
  const float* bias=reinterpret_cast<const float*>(weights)+CHANNELS*2*CHANNELS+2*pair;
  const float (&a)[PARTS]=part[2*pair],(&b)[PARTS]=part[2*pair+1];
  result[pair]=pack2(a[0]+a[1]+a[2]+a[3]+bias[0],b[0]+b[1]+b[2]+b[3]+bias[1]);
 }
 __syncthreads();
 if(threadIdx.x<GROUPS)biases[blockIdx.x*GROUPS+threadIdx.x]=reinterpret_cast<uint4*>(result)[threadIdx.x];
}

// The far logit of each position and the logits of its win and doubt [positions][2] from the trunk's normalized pooled mean
// and max, and with HEXNET2 the bias of each hidden channel of its policy [positions][POLICY_HIDDEN]. weights, binary32:
// far [192], far bias and three unused; hidden [VALUE_HIDDEN][192], hidden biases [VALUE_HIDDEN]; win and doubt
// [2][VALUE_HIDDEN], their biases and two unused; context [POLICY_HIDDEN][192].
extern "C" __global__ void value_head(const uint4* in,const uint4* norm,const float* weights,const Position* positions,float* far,float* values,float* contexts){
 constexpr int HIDDEN=VALUE_HIDDEN,CONTEXT=HEXNET2?POLICY_HIDDEN:0,OUTPUTS=HIDDEN+1+CONTEXT,PARTS=2*OUTPUTS<=POOL_ROWS*GROUPS?2:1;
 static_assert(OUTPUTS<=POOL_ROWS*GROUPS && HIDDEN%4==0,"a thread computes at most one output");
 __shared__ float hidden[OUTPUTS][PARTS];
 const float4* value=reinterpret_cast<const float4*>(pooled<true>(in,norm,positions));
 const int output=threadIdx.x/PARTS,slot=threadIdx.x%PARTS;   // output HIDDEN is the far logit, those after it the context
 const float* matrix=weights+2*CHANNELS+4,*biases=matrix+HIDDEN*2*CHANNELS,*win=biases+HIDDEN,*doubt=win+HIDDEN,*last=doubt+HIDDEN,*context=last+4;
 if(output<OUTPUTS){
  float sum=0;const float4* row=reinterpret_cast<const float4*>(output<HIDDEN?matrix+output*2*CHANNELS:output==HIDDEN?weights:context+(output-HIDDEN-1)*2*CHANNELS);
  #pragma unroll 4
  for(int i=slot;i<2*CHANNELS/4;i+=PARTS){const float4 w=row[i],v=value[i];sum+=w.x*v.x+w.y*v.y+w.z*v.z+w.w*v.w;}
  hidden[output][slot]=sum;
 }
 __syncthreads();
 auto total=[&](int i){float sum=hidden[i][0];for(int part=1;part<PARTS;++part)sum+=hidden[i][part];return sum;};
 if(threadIdx.x==0){
  float sum=last[0],error=last[1];
  for(int i=0;i<HIDDEN;++i){const float unit=max(0.f,total(i)+biases[i]);sum+=unit*win[i];error+=unit*doubt[i];}
  values[2*blockIdx.x]=sum;values[2*blockIdx.x+1]=error;far[blockIdx.x]=total(HIDDEN)+weights[2*CHANNELS];
 }
 if(threadIdx.x<CONTEXT)contexts[blockIdx.x*CONTEXT+threadIdx.x]=total(HIDDEN+1+threadIdx.x);
}

// Each cell's policy logit from the trunk: relu(norm) -> 1x1 to POLICY_HIDDEN (+ value_head's contexts) -> relu -> 1x1 to
// one. A warp computes 16 cells. weights: binary16 B fragments [CHANNELS/16][POLICY_HIDDEN/16][32 lanes]; tail, binary32:
// hidden biases [POLICY_HIDDEN], policy weights [POLICY_HIDDEN], policy bias.
extern "C" __global__ void policy_head(const uint4* in,const uint4* norm,const uint4* weights,const float* tail,const u32* geo,const float* contexts,float* policy,int cells){
 constexpr int WARPS=8,ROWS=16,TILES_N=POLICY_HIDDEN/8;
 __shared__ uint4 slab[WARPS][GROUPS][ROWS];
 const int lane=threadIdx.x&31,warp=threadIdx.x>>5,first=(blockIdx.x*WARPS+warp)*ROWS;
 if(first>=cells)return;
 #pragma unroll
 for(int i=0;i<GROUPS*ROWS/32;++i){
  const int unit=lane+32*i,row=unit/GROUPS,group=unit%GROUPS;
  uint4 v={0,0,0,0};
  if(first+row<cells)v=fma_relu8(in[(first+row)*GROUPS+group],norm[group],norm[GROUPS+group]);
  slab[warp][group][row]=v;
 }
 __syncwarp();
 float sum[TILES_N][4]={};
 const u32 base=shared_address(slab[warp][lane>>4]+(lane&15));
 #pragma unroll
 for(int k=0;k<CHANNELS/16;++k){
  u32 a[4];ldmatrix(a,base+k*2*ROWS*16);
  #pragma unroll
  for(int j=0;j<TILES_N/2;++j){const uint4 b=weights[(k*(TILES_N/2)+j)*32+lane];mma(sum[2*j],a,b.x,b.y);mma(sum[2*j+1],a,b.z,b.w);}
 }
 float logit[2]={0,0};const float* context[2];
 if(HEXNET2)
  #pragma unroll
  for(int i=0;i<2;++i)context[i]=contexts+position_of(geo[min(first+(lane>>2)+8*i,cells-1)])*POLICY_HIDDEN;
 #pragma unroll
 for(int j=0;j<TILES_N;++j)
  #pragma unroll
  for(int i=0;i<4;++i){
   const int channel=8*j+2*(lane&3)+(i&1);const float bias=HEXNET2?tail[channel]+context[i/2][channel]:tail[channel];
   logit[i/2]+=max(0.f,sum[j][i]+bias)*tail[POLICY_HIDDEN+channel];
  }
 #pragma unroll
 for(int i=0;i<2;++i){
  float total=logit[i];
  total+=__shfl_xor_sync(0xffffffffu,total,1);total+=__shfl_xor_sync(0xffffffffu,total,2);
  const int cell=first+(lane>>2)+8*i;
  if((lane&3)==0 && cell<cells)policy[cell]=total+tail[2*POLICY_HIDDEN];
 }
}

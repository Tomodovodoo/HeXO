// Fused kernels of the strip network (hexcuda.py compiles them, hexstrip.py calls them). Activations are channels-last
// [cells, channels]: bf16 for training, whose gradients need its range, and fp16 (HALF) for inference, because rounding
// the residual stream to bf16 is by far the largest error of the outputs. Sums and parameters are fp32. The convolutions
// multiply in fp16 on the tensor cores.
//
// Strip. A batch is one strip of N = rows*width cells in row-major order, its samples stacked vertically. The last
// column and the last row of every sample are padding (mask 0). A cell's hex neighbours are then plain linear offsets:
// a step across a sample's edge lands on a padding cell of this or the previous sample, which reads as zero, so the
// convolutions test no edges. Outputs on padding cells are junk unless stated; every reader applies the mask.
//
// Taps of a hex convolution, as (dy, dx): 0 (-1,0)  1 (-1,1)  2 (0,-1)  3 (0,0)  4 (0,1)  5 (1,-1)  6 (1,0). Tap 6-t is
// the opposite of tap t. Line axes step by (dx, dy) = (1,0), (0,1), (1,-1), that is by 1, width and 1-width cells.
//
// Each kernel is compiled on its own (-DCONV=1, -DWGRAD=1, ...) with its tile sizes and channel counts as constants.
typedef unsigned int u32;
typedef unsigned char u8;
#define UNROLL _Pragma("unroll")
#ifndef RESIDENT
#define RESIDENT 1    // blocks that must fit on a multiprocessor at once: bounds the registers of the tensor core kernels
#endif
#ifndef HALF
#define HALF 0
#endif
// Shared memory serves 32 banks of 4 bytes per clock. Rows of ldmatrix lie an odd number of 16-byte units apart, so that
// the rows of one instruction spread over all banks; rows 64 or 128 bytes apart would take two or four times as long.
#define PITCH(channels) ((channels)/8 | 1)

__device__ __forceinline__ float low(u32 v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float high(u32 v) { return __uint_as_float(v & 0xffff0000u); }
__device__ __forceinline__ u32 bf16x2(float l, float h) {    // round to nearest even; cvt packs its first operand high
    u32 d;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(h), "f"(l));
    return d;
}
__device__ __forceinline__ u32 shared_address(const void *p) {
    u32 a;
    asm("{ .reg .u64 s; cvta.to.shared.u64 s, %1; cvt.u32.u64 %0, s; }" : "=r"(a) : "l"(p));
    return a;
}
__device__ __forceinline__ u32 fp16x2(float l, float h) {
    u32 d;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(h), "f"(l));
    return d;
}
__device__ __forceinline__ float2 fp16(u32 v) {
    float2 f;
    asm("{ .reg .f16 l, h; mov.b32 {l, h}, %2; cvt.f32.f16 %0, l; cvt.f32.f16 %1, h; }" : "=f"(f.x), "=f"(f.y) : "r"(v));
    return f;
}
__device__ __forceinline__ u32 relu_fp16x2(float l, float h) {    // .relu passes NaN on, unlike fmaxf
    u32 d;
    asm("cvt.rn.relu.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(h), "f"(l));
    return d;
}
__device__ __forceinline__ u32 relu_bf16x2(float l, float h) {
    u32 d;
    asm("cvt.rn.relu.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(h), "f"(l));
    return d;
}
// Packed fp16 arithmetic.
__device__ __forceinline__ u32 fma_fp16x2(u32 a, u32 b, u32 c) {
    u32 d;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
__device__ __forceinline__ u32 relu_fma_fp16x2(u32 a, u32 b, u32 c) {
    u32 d;
    asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
__device__ __forceinline__ u32 add_fp16x2(u32 a, u32 b) {
    u32 d;
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}
// A stored pair of activations as floats, and back.
__device__ __forceinline__ float2 unpack(u32 v) { return HALF ? fp16(v) : make_float2(low(v), high(v)); }
__device__ __forceinline__ u32 stored(float l, float h) { return HALF ? fp16x2(l, h) : bf16x2(l, h); }
// Eight stored channels v as v*scale + bias, converted by `pair`; S and B point at the first of them.
template<u32 (*pair)(float, float)>
__device__ __forceinline__ uint4 affine(uint4 v, const float4 *S, const float4 *B) {
    const float4 s = S[0], t = S[1], b = B[0], c = B[1];
    const float2 f[4] = {unpack(v.x), unpack(v.y), unpack(v.z), unpack(v.w)};
    return make_uint4(pair(fmaf(f[0].x, s.x, b.x), fmaf(f[0].y, s.y, b.y)), pair(fmaf(f[1].x, s.z, b.z), fmaf(f[1].y, s.w, b.w)),
                      pair(fmaf(f[2].x, t.x, c.x), fmaf(f[2].y, t.y, c.y)), pair(fmaf(f[3].x, t.z, c.z), fmaf(f[3].y, t.w, c.w)));
}
// relu(v*s + b) of eight channels, all in fp16.
__device__ __forceinline__ uint4 relu_affine_fp16(uint4 v, uint4 s, uint4 b) {
    return make_uint4(relu_fma_fp16x2(v.x, s.x, b.x), relu_fma_fp16x2(v.y, s.y, b.y), relu_fma_fp16x2(v.z, s.z, b.z),
                      relu_fma_fp16x2(v.w, s.w, b.w));
}
__device__ __forceinline__ uint4 scaled(uint4 v, float s) {    // eight bf16 values times s, in fp16
    return make_uint4(fp16x2(low(v.x)*s, high(v.x)*s), fp16x2(low(v.y)*s, high(v.y)*s), fp16x2(low(v.z)*s, high(v.z)*s),
                      fp16x2(low(v.w)*s, high(v.w)*s));
}
// The power of two that takes values whose largest magnitude is *Peak into fp16's range: the peak lands in [2, 4), which
// leaves sums a factor of 2^14 and keeps full precision down to 2^-15 of the peak. 1 without a peak or for a zero tensor;
// 0 for a non-finite peak, so that 0*inf = NaN shows up in the result.
__device__ __forceinline__ float gain(const u32 *Peak) {
    const u32 e = Peak ? *Peak >> 23 & 255 : 0;
    return e ? __uint_as_float((255-e) << 23) : 1.f;
}
__device__ __forceinline__ float inverse_gain(const u32 *Peak) {
    const u32 e = Peak ? *Peak >> 23 & 255 : 0;
    return e ? __uint_as_float((e-1) << 23) : 1.f;
}

// d [16 rows, 8 columns] += a [16, 16] b [16, 8] on one warp. Fragments, with g = lane/4 and t = lane%4 (PTX ISA, matrix
// fragments of mma.m16n8k16): a = rows g, g+8, g, g+8 at columns 2t, 2t, 2t+8, 2t+8 (two columns per register);
// b = rows 2t, 2t+8 at column g; d = (g, 2t) (g, 2t+1) (g+8, 2t) (g+8, 2t+1), a pair per register in fp16.
// GeForce tensor cores accumulate in fp16 at twice the rate of fp32 (GA104: 46 and 23 T products/s at 1.9 GHz), and fp16
// factors round eight times finer than bf16, but their range is small: `gain` keeps gradients inside it.
__device__ __forceinline__ void mma(u32 *d, const u32 *a, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma(float *d, const u32 *a, u32 b0, u32 b1) {    // bf16 factors
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Four 8x8 matrices, eight lanes giving the row addresses of each: r[i] holds matrix i at (row g, columns 2t, 2t+1),
// or its transpose (stored rows 2t, 2t+1, column g).
__device__ __forceinline__ void ldmatrix(u32 *r, u32 address) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address));
}
__device__ __forceinline__ void ldmatrix_t(u32 *r, u32 address) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address));
}

__device__ __forceinline__ float quad_sum(float v) {    // over the four lanes that hold a row of mma's d
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v+__shfl_xor_sync(0xffffffffu, v, 2);
}
// Top[0] = max(Top[0], every lane's v), as the bits of a float; v holds the magnitude bits of a bf16.
__device__ __forceinline__ void record(u32 *Top, u32 v) {
    if (!Top) return;
    UNROLL for (int d = 16; d; d /= 2) v = max(v, __shfl_down_sync(0xffffffffu, v, d));
    if (!(threadIdx.x & 31)) atomicMax(Top, v << 16);
}
__device__ __forceinline__ u32 magnitude(u32 v) { return max(v & 0x7fffu, v >> 16 & 0x7fffu); }    // of a bf16 pair

#ifdef PEAK
// Records the largest |X| of N cells in Out.
extern "C" __global__ void __launch_bounds__(256) peak(const uint4 *__restrict__ X, u32 *__restrict__ Out, const int N) {
    const int octets = N*(C/8);
    u32 top = 0;
    for (int i = blockIdx.x*256+threadIdx.x; i < octets; i += gridDim.x*256) {
        const uint4 v = X[i];
        top = max(top, max(max(magnitude(v.x), magnitude(v.y)), max(magnitude(v.z), magnitude(v.w))));
    }
    record(Out, top);
}
#endif

#ifdef PACK
// Out = the weight W [CO, TAPS, CI] as conv (seven taps) and policy (one) read it: fp16 pairs [CO/16, CI/16, TAPS, 32 lanes,
// 4], the b fragments of mma for output columns 0-7 (registers 0, 1) and 8-15 (2, 3). With TRANSPOSED, W is [CI, TAPS, CO],
// the weight of a forward convolution, and Out that of its input gradient: channels swap and tap t becomes TAPS-1-t. Grid
// ceil(CO*CI*TAPS/2/256).
extern "C" __global__ void __launch_bounds__(256) pack(const float *__restrict__ W, u32 *__restrict__ Out) {
    const int i = blockIdx.x*256+threadIdx.x, r = i & 3, lane = i >> 2 & 31, t = (i >> 7)%TAPS, k = (i >> 7)/TAPS;
    const int o = k/(CI/16)*16+(r >> 1)*8+(lane >> 2), c = k%(CI/16)*16+(r & 1)*8+(lane & 3)*2;
    if (i >= CO*CI*TAPS/2) return;
#if TRANSPOSED
    Out[i] = fp16x2(W[(c*TAPS+TAPS-1-t)*CO+o], W[((c+1)*TAPS+TAPS-1-t)*CO+o]);
#else
    Out[i] = fp16x2(W[(o*TAPS+t)*CI+c], W[(o*TAPS+t)*CI+c+1]);
#endif
}
#endif

#ifdef CONV
// Y = conv(in(X), W). A block computes 64 cells by all CO output channels, one warp 32 channels, reading the input 32
// channels at a time. Grid ceil(N/64).
//   INPUT  0: X*gain(Peak), X zero on padding            1: relu(X*Scale + Bias)*mask, Scale and Bias [CI], fp16 if HALF
//   OUTPUT 0: Y                                          1: Y + R
//          2: input gradient of a forward convolution with INPUT 1 whose input was A [N, CO] and whose Scale and Bias
//             are given: Y = g*Scale with g = conv(X, W)*[A*Scale + Bias > 0]*mask, and Partial[block][2][CO] receives
//             the sums over the block's cells of g (Bias gradient) and g*A (Scale gradient); zero on padding; records the
//             peak of Y in Top if given
//          3: as 2, plus R in Y
//   W is a weight from `pack`: a lane reads its 16 bytes of 16 input by 16 output channels directly.
//   SPAN >= 64 + 2*width bounds the cells a block reads: the taps are fixed offsets, so they form one range.
// HALF concerns X, R and Y and goes with OUTPUT 0 and 1 and no Peak.
#define ITEMS ((SPAN*4+CO-1)/CO)
extern "C" __global__ void __launch_bounds__(CO, RESIDENT)
conv(const uint4 *__restrict__ X, const u8 *__restrict__ M, const float *__restrict__ Scale, const float *__restrict__ Bias,
     const u32 *__restrict__ Peak, const uint4 *__restrict__ W, const u32 *__restrict__ R, const u32 *__restrict__ A,
     float *__restrict__ Partial, u32 *__restrict__ Y, u32 *__restrict__ Top, const int N, const int width) {
    __shared__ __align__(16) uint4 patch[SPAN*PITCH(32)];    // [cell p0-width+i][32 channels]
    const int tid = threadIdx.x, lane = tid & 31, column = tid >> 5, p0 = blockIdx.x*64, octet = tid & 3;
    // ldmatrix rows of a [16 cells, 16 channels] fragment: lanes 0-7 cells 0-7, 8-15 cells 8-15, 16-31 channels 8-15.
    // rows[i] is that of the first tap of row i-1, for cell p0.
    const int step = PITCH(32)*16;    // bytes from cell to cell
    const u32 row = shared_address(patch)+((lane & 7)+((lane >> 3) & 1)*8)*step+(lane >> 4)*16;
    const u32 rows[3] = {row, row+(width-1)*step, row+(2*width-1)*step};
    // This thread's part of the patch: cell p0-width+(tid + i*CO)/4, read from X[at[i] + channels/8].
    int at[ITEMS];
    UNROLL for (int i = 0; i < ITEMS; ++i) {
        const int slot = (tid+i*CO)/4, p = p0-width+slot;
        const bool inside = slot < 64+2*width && p >= 0 && p < N;
        at[i] = inside && (INPUT == 0 || M[inside ? p : 0]) ? p*(CI/8)+octet : -1;
    }
    u32 acc[4][4][2];
    UNROLL for (int i = 0; i < 32; ++i) acc[i/8][i/2%4][i%2] = 0;
    // The weights of the next tap are always in flight.
    const uint4 *w = W+column*2*(CI/16)*7*32+lane;
    uint4 next[2] = {w[0], w[(CI/16)*7*32]};
#if INPUT == 0
    const float factor = gain(Peak);
#endif
    for (int kc = 0; kc < CI; kc += 32) {
        uint4 v[ITEMS];
        UNROLL for (int i = 0; i < ITEMS; ++i) if (at[i] >= 0) v[i] = X[at[i]+kc/8];
#if INPUT == 1 && HALF
        const uint4 s = ((const uint4 *)Scale)[kc/8+octet], b = ((const uint4 *)Bias)[kc/8+octet];
        const auto prepare = [&](uint4 u) { return relu_affine_fp16(u, s, b); };
#elif INPUT == 1
        const float4 *S = (const float4 *)(Scale+kc+octet*8), *B = (const float4 *)(Bias+kc+octet*8);
        const float4 s4[2] = {S[0], S[1]}, b4[2] = {B[0], B[1]};
        const auto prepare = [&](uint4 u) { return affine<relu_fp16x2>(u, s4, b4); };
#else
        const auto prepare = [&](uint4 u) { return HALF ? u : scaled(u, factor); };
#endif
        UNROLL for (int i = 0; i < ITEMS; ++i)
            if (tid+i*CO < SPAN*4) patch[(tid+i*CO)/4*PITCH(32)+octet] = at[i] >= 0 ? prepare(v[i]) : make_uint4(0, 0, 0, 0);
        __syncthreads();
        for (int k = 0; k < 2; ++k)
            UNROLL for (int t = 0; t < 7; ++t) {
                const uint4 b[2] = {next[0], next[1]};
                const int following = (kc/16+k)*7+t+1;
                UNROLL for (int n = 0; n < 2; ++n) if (following < CI/16*7) next[n] = w[(n*(CI/16)*7+following)*32];
                const u32 cells = rows[t < 2 ? 0 : t < 5 ? 1 : 2]+(t < 2 ? t : t < 5 ? t-2 : t-5)*step+k*32;
                UNROLL for (int m = 0; m < 4; ++m) {
                    u32 a[4];
                    ldmatrix(a, cells+m*16*step);
                    UNROLL for (int n = 0; n < 2; ++n) mma(acc[m][n*2], a, b[n].x, b[n].y), mma(acc[m][n*2+1], a, b[n].z, b[n].w);
                }
            }
        __syncthreads();
    }
    const int c0 = column*32+(lane & 3)*2;    // this lane's channels: c0+8n and c0+8n+1
#if OUTPUT >= 2
    float sums[4][4];
    u32 top = 0;
    UNROLL for (int i = 0; i < 16; ++i) sums[i/4][i%4] = 0.f;
#endif
#if INPUT == 0
    const float back = inverse_gain(Peak);
#else
    const float back = 1.f;
#endif
    UNROLL for (int n = 0; n < 4; ++n) {
#if OUTPUT >= 2
        const float2 s = *(const float2 *)(Scale+c0+n*8), b = *(const float2 *)(Bias+c0+n*8);
#endif
        UNROLL for (int m = 0; m < 4; ++m)
            UNROLL for (int e = 0; e < 2; ++e) {
                const int p = p0+m*16+(lane >> 2)+e*8, to = (p*CO+c0+n*8)/2;
                if (p >= N) continue;
#if HALF
                Y[to] = OUTPUT & 1 ? add_fp16x2(acc[m][n][e], R[to]) : acc[m][n][e];
#else
                float2 y = fp16(acc[m][n][e]);
                y.x *= back, y.y *= back;
#if OUTPUT >= 2
                const float l = low(A[to]), h = high(A[to]);
                y.x = M[p] && fmaf(l, s.x, b.x) > 0.f ? y.x : 0.f;
                y.y = M[p] && fmaf(h, s.y, b.y) > 0.f ? y.y : 0.f;
                sums[n][0] += y.x, sums[n][1] += y.y, sums[n][2] += y.x*l, sums[n][3] += y.y*h;
                y.x *= s.x, y.y *= s.y;
#endif
#if OUTPUT & 1
                y.x += low(R[to]), y.y += high(R[to]);
#endif
                const u32 out = bf16x2(y.x, y.y);
                Y[to] = out;
#if OUTPUT >= 2
                top = max(top, magnitude(out));
#endif
#endif
            }
    }
#if OUTPUT >= 2
    record(Top, top);
    UNROLL for (int n = 0; n < 4; ++n)
        UNROLL for (int i = 0; i < 4; ++i) {
            UNROLL for (int d = 16; d >= 4; d /= 2) sums[n][i] += __shfl_down_sync(0xffffffffu, sums[n][i], d);
            if (lane < 4) Partial[(blockIdx.x*2+i/2)*CO+c0+n*8+i%2] = sums[n][i];
        }
#endif
}
#endif

#ifdef WGRAD
// Weight gradient of conv: Partial[slab][CO][7][CI] = sum over the slab's cells p of G[p][o]*in(X)[p + tap][c], with in()
// as conv's INPUT without a gain, and G, zero on padding, with the largest magnitude *Peak. Grid (CI/32, CO/WIDE, slabs) of
// `slab` cells each (a multiple of CHUNK). A warp holds one tap of 32 input by WIDE output channels. `act` is a ring over
// cells (slot = cell % RING, with RING >= CHUNK + 2*width + 1 a power of two), so a block loads every cell once.
#define OCTETS (WIDE/8)
#define NEW ((CHUNK*4+223)/224)          // loads per thread and chunk: input octets
#define NEWG ((CHUNK*OCTETS+223)/224)    // and output gradient octets
extern "C" __global__ void __launch_bounds__(224, RESIDENT)
wgrad(const uint4 *__restrict__ X, const u8 *__restrict__ M, const float *__restrict__ Scale, const float *__restrict__ Bias,
      const uint4 *__restrict__ G, const u32 *__restrict__ Peak, float *__restrict__ Partial, const int N, const int width,
      const int slab) {
    __shared__ __align__(16) uint4 act[RING*PITCH(32)], grad[CHUNK*PITCH(WIDE)];
    const int tid = threadIdx.x, lane = tid & 31, tap = tid >> 5, octet = tid & 3;
    const int first = blockIdx.z*slab, last = min(first+slab, N), c0 = blockIdx.x*32, o0 = blockIdx.y*WIDE;
    const int shift = tap < 2 ? tap-width : tap < 5 ? tap-3 : tap+width-6;    // the tap's cell offset
    // Rows of the transposed ldmatrix: lanes 0-15 give cells 0-7, 16-31 cells 8-15, each of channels 0-7 then 8-15.
    const int cell = (lane & 7)+(lane >> 4)*8;
    const u32 side = ((lane >> 3) & 1)*16, rows_a = shared_address(act)+side, rows_b = shared_address(grad)+cell*PITCH(WIDE)*16+side;
    u32 acc[2][OCTETS][2];
    UNROLL for (int i = 0; i < OCTETS*4; ++i) acc[i/(OCTETS*2)][i/2%OCTETS][i%2] = 0;
    const float factor = gain(Peak);
#if INPUT == 1
    const float4 *S = (const float4 *)(Scale+c0+octet*8), *B = (const float4 *)(Bias+c0+octet*8);
    const float4 s4[2] = {S[0], S[1]}, b4[2] = {B[0], B[1]};
#endif
    const auto place = [&](int slot, uint4 v, bool inside) {
#if INPUT == 1
        act[slot] = inside ? affine<relu_fp16x2>(v, s4, b4) : make_uint4(0, 0, 0, 0);
#else
        act[slot] = inside ? scaled(v, 1.f) : make_uint4(0, 0, 0, 0);
#endif
    };
    const auto within = [&](int q) { const bool in = q >= 0 && q < N; return in && (INPUT == 0 || M[in ? q : 0]); };
    // Cells first-width .. first+width fill the ring at the start; every chunk adds CHUNK cells.
    for (int j = tid; j < (2*width+1)*4; j += 224) {
        const int q = first-width+j/4;
        const bool inside = within(q);
        place((q & (RING-1))*PITCH(32)+octet, inside ? X[q*(CI/8)+c0/8+octet] : make_uint4(0, 0, 0, 0), inside);
    }
    uint4 held[NEW], heldg[NEWG];
    bool inside[NEW];
#define FETCH(p) { \
        UNROLL for (int i = 0; i < NEW; ++i) { \
            const int j = tid+i*224, q = (p)+width+1+j/4; \
            inside[i] = j < CHUNK*4 && within(q); \
            if (inside[i]) held[i] = X[q*(CI/8)+c0/8+octet]; \
        } \
        UNROLL for (int i = 0; i < NEWG; ++i) { \
            const int j = tid+i*224, q = (p)+j/OCTETS; \
            heldg[i] = j < CHUNK*OCTETS && q < last ? G[q*(CO/8)+o0/8+j%OCTETS] : make_uint4(0, 0, 0, 0); \
        } }
    FETCH(first)
    for (int p = first; p < last; p += CHUNK) {
        UNROLL for (int i = 0; i < NEW; ++i)
            if (tid+i*224 < CHUNK*4) place(((p+width+1+(tid+i*224)/4) & (RING-1))*PITCH(32)+octet, held[i], inside[i]);
        UNROLL for (int i = 0; i < NEWG; ++i)
            if (tid+i*224 < CHUNK*OCTETS) grad[(tid+i*224)/OCTETS*PITCH(WIDE)+(tid+i*224)%OCTETS] = scaled(heldg[i], factor);
        __syncthreads();
        if (p+CHUNK < last) FETCH(p+CHUNK)    // in flight while this chunk computes
        UNROLL for (int k = 0; k < CHUNK; k += 16) {
            u32 b[OCTETS/2][4];
            UNROLL for (int n = 0; n < OCTETS/2; ++n) ldmatrix_t(b[n], rows_b+k*PITCH(WIDE)*16+n*32);
            const u32 at = rows_a+((p+k+shift+cell) & (RING-1))*PITCH(32)*16;
            UNROLL for (int m = 0; m < 2; ++m) {
                u32 a[4];
                ldmatrix_t(a, at+m*32);
                UNROLL for (int n = 0; n < OCTETS; ++n) mma(acc[m][n], a, b[n/2][n%2], b[n/2][2+n%2]);
            }
        }
        __syncthreads();
    }
    const float back = inverse_gain(Peak);
    UNROLL for (int m = 0; m < 2; ++m)
        UNROLL for (int n = 0; n < OCTETS; ++n)
            UNROLL for (int e = 0; e < 2; ++e) {
                const int c = c0+m*16+e*8+(lane >> 2), o = o0+n*8+(lane & 3)*2;
                const float2 v = fp16(acc[m][n][e]);
                Partial[((blockIdx.z*CO+o)*7+tap)*CI+c] = v.x*back, Partial[((blockIdx.z*CO+o+1)*7+tap)*CI+c] = v.y*back;
            }
}
#endif

#if defined LINE || defined LINEGRAD
// The line kernels read v = (Y + Bias[sample])*mask (BIAS 1) or Y*mask (BIAS 0) in fp16 from a tile of 16 channels: up to
// ROWS rows of one sample, five halo rows on both sides, and four columns after the padding column. What lies outside the
// sample is zero, so taps need no edge tests. Tiles[t] = (first row, sample, the sample's first row, its end).
// A warp takes four of the rows; a lane takes one pair of channels in SPREAD neighbouring columns of them, so that it loads
// a cell once for all the taps that read it. SPREAD is odd: the lanes' cells, 32 bytes each, then lie in different banks.
#define STRIDE (WIDTH+4)
#define SPREAD ((WIDTH+3)/4 | 1)
#define TILE (((ROWS+10)*STRIDE+8)*2)    // lanes may read up to 8 cells beyond the last row, for columns that do not exist
#define THREADS (ROWS*8)
#define ITEMS ((TILE+THREADS-1)/THREADS)
__device__ __forceinline__ void load_tile(uint4 *tile, const uint4 *Y, const u8 *M, const float *Bias, const int4 where,
                                          const int c0, const float factor) {
    const int tid = threadIdx.x, octet = tid & 1;
    uint4 held[ITEMS];
    bool inside[ITEMS];
    UNROLL for (int i = 0; i < ITEMS; ++i) {
        const int j = tid+i*THREADS, x = j/2%STRIDE, r = where.x-5+j/2/STRIDE, p = r*WIDTH+x;
        const bool in = j < TILE && x < WIDTH && r >= where.z && r < where.w;
        inside[i] = in && M[in ? p : 0];
        if (inside[i]) held[i] = Y[p*(C/8)+c0/8+octet];
    }
#if BIAS
    const float4 *b = (const float4 *)(Bias+where.y*C+c0+octet*8), l = b[0], h = b[1];
#endif
#if BIAS && HALF
    const uint4 add = make_uint4(fp16x2(l.x, l.y), fp16x2(l.z, l.w), fp16x2(h.x, h.y), fp16x2(h.z, h.w));
#endif
    UNROLL for (int i = 0; i < ITEMS; ++i) {
        uint4 v = held[i];
#if BIAS && HALF
        v = make_uint4(add_fp16x2(v.x, add.x), add_fp16x2(v.y, add.y), add_fp16x2(v.z, add.z), add_fp16x2(v.w, add.w));
#elif BIAS
        v = make_uint4(fp16x2(low(v.x)+l.x, high(v.x)+l.y), fp16x2(low(v.y)+l.z, high(v.y)+l.w),
                       fp16x2(low(v.z)+h.x, high(v.z)+h.y), fp16x2(low(v.w)+h.z, high(v.w)+h.w));
#elif !HALF
        v = scaled(v, factor);
#endif
        if (tid+i*THREADS < TILE) tile[tid+i*THREADS] = inside[i] ? v : make_uint4(0, 0, 0, 0);
    }
}
// Calls body(v, r, c, a, i) for every tap: v is the pair at tap i (offset i-5) of axis a from the lane's cell (r, c), whose
// cell (0, 0) lies at `cell`. Cells at (q, x) serve row q-d along the columns for tap d, and along the diagonal for tap -d.
template<class F> __device__ __forceinline__ void each_tap(const u32 *cell, F body) {
    UNROLL for (int q = -5; q < 9; ++q)
        UNROLL for (int x = -5; x < SPREAD+5; ++x) {
            const u32 v = cell[(q*STRIDE+x)*8];
            UNROLL for (int r = 0; r < 4; ++r) {
                const int d = q-r;
                if (d < -5 || d > 5) continue;
                if (d == 0) UNROLL for (int c = 0; c < SPREAD; ++c) if (x-c >= -5 && x-c <= 5) body(v, r, c, 0, x-c+5);
                if (x >= 0 && x < SPREAD) body(v, r, x, 1, d+5);
                if (x+d >= 0 && x+d < SPREAD) body(v, r, x+d, 2, 5-d);
            }
        }
}
#endif

#ifdef LINE
// Z[p][c] = v[p][c] + sum over axes a and d = -5..5 of Taps[a][d+5][c]*v[p + d*step(a)][c], Taps in fp16. With REVERSE the
// taps flip (d -> -d), Z is masked and its peak recorded in Top: the input gradient of the same layer, for Y with the peak
// *Peak. Grid (C/16, tiles).
extern "C" __global__ void __launch_bounds__(THREADS, RESIDENT)
line(const uint4 *__restrict__ Y, const u8 *__restrict__ M, const int4 *__restrict__ Tiles, const float *__restrict__ Bias,
     const u32 *__restrict__ Peak, const u32 *__restrict__ Taps, u32 *__restrict__ Z, u32 *__restrict__ Top) {
    __shared__ __align__(16) uint4 tile[TILE];
    const int lane = threadIdx.x & 31, band = threadIdx.x >> 5, pair = lane & 7, x0 = (lane >> 3)*SPREAD, c0 = blockIdx.x*16;
    const int4 where = Tiles[blockIdx.y];
    const int r0 = where.x+band*4;
    u32 w[3][11], acc[4][SPREAD];
    UNROLL for (int i = 0; i < 33; ++i) w[i/11][REVERSE ? 10-i%11 : i%11] = Taps[(i*C+c0)/2+pair];
    load_tile(tile, Y, M, Bias, where, c0, gain(Peak));
    __syncthreads();
    if (r0 >= where.w) return;
    const u32 *cell = (const u32 *)tile+((band*4+5)*STRIDE+x0)*8+pair;
    UNROLL for (int i = 0; i < 4*SPREAD; ++i) acc[i/SPREAD][i%SPREAD] = 0;
    each_tap(cell, [&](u32 v, int r, int c, int a, int i) { acc[r][c] = fma_fp16x2(v, w[a][i], acc[r][c]); });
    const float back = inverse_gain(Peak);
    u32 top = 0;
    UNROLL for (int r = 0; r < 4; ++r)
        UNROLL for (int c = 0; c < SPREAD; ++c) {
            const int x = x0+c, p = (r0+r)*WIDTH+x;
            if (r0+r >= where.w || x >= WIDTH) continue;
#if HALF
            Z[(p*C+c0)/2+pair] = add_fp16x2(cell[(r*STRIDE+c)*8], acc[r][c]);
#else
            const float2 v = fp16(cell[(r*STRIDE+c)*8]), sum = fp16(acc[r][c]);
            const u32 z = !REVERSE || M[p] ? bf16x2((v.x+sum.x)*back, (v.y+sum.y)*back) : 0u;
            Z[(p*C+c0)/2+pair] = z;
            if (REVERSE) top = max(top, magnitude(z));
#endif
        }
    if (REVERSE) record(Top, top);
}
#endif

#ifdef LINEGRAD
// Tap gradient of line: Partial[tile][3][11][C] = sums over the tile's cells p of G[p][c]*v[p + d*step(a)][c], G zero on
// padding and with the peak *Peak. Grid (C/16, tiles).
extern "C" __global__ void __launch_bounds__(THREADS, RESIDENT)
line_grad(const uint4 *__restrict__ Y, const u8 *__restrict__ M, const int4 *__restrict__ Tiles, const float *__restrict__ Bias,
          const u32 *__restrict__ G, const u32 *__restrict__ Peak, float *__restrict__ Partial) {
    __shared__ __align__(16) uint4 tile[TILE > ROWS*33 ? TILE : ROWS*33];
    float2 (*const parts)[33][8] = (float2 (*)[33][8])tile;    // [band][tap][pair], after the tile has served
    const int lane = threadIdx.x & 31, band = threadIdx.x >> 5, pair = lane & 7, x0 = (lane >> 3)*SPREAD, c0 = blockIdx.x*16;
    const int4 where = Tiles[blockIdx.y];
    const int r0 = where.x+band*4;
    const float factor = gain(Peak);
    u32 g[4][SPREAD], acc[3][11];
    UNROLL for (int r = 0; r < 4; ++r)
        UNROLL for (int c = 0; c < SPREAD; ++c) {
            const int x = x0+c;
            const u32 v = r0+r < where.w && x < WIDTH ? G[(((r0+r)*WIDTH+x)*C+c0)/2+pair] : 0u;
            g[r][c] = fp16x2(low(v)*factor, high(v)*factor);
        }
    load_tile(tile, Y, M, Bias, where, c0, 1.f);
    __syncthreads();
    UNROLL for (int i = 0; i < 33; ++i) acc[i/11][i%11] = 0;
    each_tap((const u32 *)tile+((band*4+5)*STRIDE+x0)*8+pair,
             [&](u32 v, int r, int c, int a, int i) { acc[a][i] = fma_fp16x2(v, g[r][c], acc[a][i]); });
    __syncthreads();
    UNROLL for (int i = 0; i < 33; ++i) {
        float2 v = fp16(acc[i/11][i%11]);
        UNROLL for (int d = 16; d >= 8; d /= 2)
            v.x += __shfl_down_sync(0xffffffffu, v.x, d), v.y += __shfl_down_sync(0xffffffffu, v.y, d);
        if (lane < 8) parts[band][i][pair] = v;
    }
    __syncthreads();
    if (threadIdx.x >= 8) return;
    const float back = inverse_gain(Peak);
    for (int i = 0; i < 33; ++i) {
        float2 v = make_float2(0.f, 0.f);
        UNROLL for (int b = 0; b < ROWS/4; ++b) v.x += parts[b][i][pair].x, v.y += parts[b][i][pair].y;
        *(float2 *)(Partial+(blockIdx.y*33+i)*C+c0+pair*2) = make_float2(v.x*back, v.y*back);
    }
}
#endif

#ifdef ACTIVATE
// BACK 0: Y = relu(X*Scale + Bias)*mask, without the relu when LINEAR; grid ceil(N*C/8/256), one thread per cell and
//         octet of channels.
// BACK 1: its input gradient Y = g*Scale, g = G*[X*Scale + Bias > 0]*mask (G*mask when LINEAR), plus R if given, and
//         Partial[part][2][C] = sums over cells of g and of g*X; grid (C/8, ceil(N/2048)), eight parts per block, one per warp.
extern "C" __global__ void __launch_bounds__(256)
activate(const uint4 *__restrict__ X, const u8 *__restrict__ M, const float *__restrict__ Scale, const float *__restrict__ Bias,
         const uint4 *__restrict__ G, const uint4 *__restrict__ R, float *__restrict__ Partial, uint4 *__restrict__ Y, const int N) {
#if BACK
    const int c0 = blockIdx.x*8, first = blockIdx.y*2048, last = min(first+2048, N), lane = threadIdx.x & 31;
    float scale[8], bias[8], sums[2][8];
    UNROLL for (int i = 0; i < 8; ++i) scale[i] = Scale[c0+i], bias[i] = Bias[c0+i], sums[0][i] = sums[1][i] = 0.f;
    for (int p = first+threadIdx.x; p < last; p += 256) {
        const int at = p*(C/8)+blockIdx.x;
        const uint4 x4 = X[at], g4 = G[at], r4 = R ? R[at] : make_uint4(0, 0, 0, 0);
        const u32 x2[4] = {x4.x, x4.y, x4.z, x4.w}, g2[4] = {g4.x, g4.y, g4.z, g4.w}, r2[4] = {r4.x, r4.y, r4.z, r4.w};
        const bool in = M[p];
        u32 y[4];
        UNROLL for (int i = 0; i < 4; ++i) {
            const float x[2] = {low(x2[i]), high(x2[i])};
            float g[2] = {low(g2[i]), high(g2[i])};
            UNROLL for (int e = 0; e < 2; ++e) {
                const int c = i*2+e;
                g[e] = in && (LINEAR || fmaf(x[e], scale[c], bias[c]) > 0.f) ? g[e] : 0.f;
                sums[0][c] += g[e], sums[1][c] += g[e]*x[e];
            }
            y[i] = bf16x2(g[0]*scale[i*2]+low(r2[i]), g[1]*scale[i*2+1]+high(r2[i]));
        }
        Y[at] = make_uint4(y[0], y[1], y[2], y[3]);
    }
    UNROLL for (int k = 0; k < 2; ++k)
        UNROLL for (int i = 0; i < 8; ++i) {
            UNROLL for (int d = 16; d; d /= 2) sums[k][i] += __shfl_down_sync(0xffffffffu, sums[k][i], d);
            if (!lane) Partial[((blockIdx.y*8+(threadIdx.x >> 5))*2+k)*C+c0+i] = sums[k][i];
        }
#else
    const int at = blockIdx.x*256+threadIdx.x, p = at/(C/8), c = at%(C/8)*8;
    if (p < N) Y[at] = M[p] ? affine<HALF ? relu_fp16x2 : LINEAR ? bf16x2 : relu_bf16x2>(X[at], (const float4 *)(Scale+c),
                                                                                         (const float4 *)(Bias+c)) : make_uint4(0, 0, 0, 0);
#endif
}
#endif

#ifdef POOL
// Reductions over the masked cells First[s] <= p < First[s+1] of every sample; grid (C/32, samples), 128 threads.
//   MAX 1: Out[s] = [sum of relu(X)/Count[s], max of relu(X)] and Ties[s] = the cells holding each max, if wanted
//   MAX 0: Out[s] = sum of X
// With NORM, X*Scale + Bias takes the place of X, all three in fp16.
extern "C" __global__ void __launch_bounds__(128)
pool(const uint4 *__restrict__ X, const u8 *__restrict__ M, const int *__restrict__ First, const float *__restrict__ Count,
     float *__restrict__ Out, float *__restrict__ Ties
#if NORM
     , const uint4 *__restrict__ Scale, const uint4 *__restrict__ Bias
#endif
     ) {
    __shared__ float parts[MAX ? 3 : 1][32][32];
    const int tid = threadIdx.x, octet = tid & 3, stream = tid >> 2, s = blockIdx.y, c0 = blockIdx.x*32;
#if NORM
    const uint4 scale = Scale[c0/8+octet], bias = Bias[c0/8+octet];
#endif
    float sum[8], top[8], ties[8];
    UNROLL for (int i = 0; i < 8; ++i) sum[i] = top[i] = ties[i] = 0.f;
    for (int p = First[s]+stream; p < First[s+1]; p += 32) {
        uint4 v = X[p*(C/8)+c0/8+octet];
        if (!M[p]) continue;
#if NORM
        v = relu_affine_fp16(v, scale, bias);
#endif
        const float2 f[4] = {unpack(v.x), unpack(v.y), unpack(v.z), unpack(v.w)};
        const float x[8] = {f[0].x, f[0].y, f[1].x, f[1].y, f[2].x, f[2].y, f[3].x, f[3].y};
        UNROLL for (int i = 0; i < 8; ++i) {
#if MAX
            const float a = fmaxf(x[i], 0.f);
            sum[i] += a;
            ties[i] = a > top[i] ? 1.f : a == top[i] ? ties[i]+1.f : ties[i];
            top[i] = fmaxf(top[i], a);
#else
            sum[i] += x[i];
#endif
        }
    }
    UNROLL for (int i = 0; i < 8; ++i) {
        parts[0][octet*8+i][stream] = sum[i];
#if MAX
        parts[1][octet*8+i][stream] = top[i], parts[2][octet*8+i][stream] = ties[i];
#endif
    }
    __syncthreads();
    if (tid >= 32) return;
    float total = 0.f, best = 0.f, held = 0.f;
    for (int i = 0; i < 32; ++i) {
        total += parts[0][tid][i];
#if MAX
        const float t = parts[1][tid][i], n = parts[2][tid][i];
        held = t > best ? n : t == best ? held+n : held;
        best = fmaxf(best, t);
#endif
    }
#if MAX
    Out[s*2*C+c0+tid] = total/Count[s], Out[s*2*C+C+c0+tid] = best;
    if (Ties) Ties[s*C+c0+tid] = held;
#else
    Out[s*C+c0+tid] = total;
#endif
}
#endif

#ifdef POOLGRAD
// Adds the input gradient of pool with MAX 1 to G: G[p][c] += [X > 0]*mask*(D[s][c]/Count[s] + [X == top]*D[s][C+c]/Ties[s][c]),
// where Out holds the tops (a tied max shares its gradient equally); records the peak of G in Top. Grid (C/32, samples).
extern "C" __global__ void __launch_bounds__(256)
pool_grad(const uint4 *__restrict__ X, const u8 *__restrict__ M, const int *__restrict__ First, const float *__restrict__ Count,
          const float *__restrict__ Out, const float *__restrict__ Ties, const float *__restrict__ D, uint4 *__restrict__ G,
          u32 *__restrict__ Top) {
    const int octet = threadIdx.x & 3, s = blockIdx.y, c0 = blockIdx.x*32+octet*8;
    float mean[8], top[8], peak[8];
    u32 most = 0;
    UNROLL for (int i = 0; i < 8; ++i)
        mean[i] = D[s*2*C+c0+i]/Count[s], top[i] = Out[s*2*C+C+c0+i], peak[i] = D[s*2*C+C+c0+i]/fmaxf(Ties[s*C+c0+i], 1.f);
    for (int p = First[s]+(threadIdx.x >> 2); p < First[s+1]; p += 64) {
        const int at = p*(C/8)+c0/8;
        const uint4 x4 = X[at], g4 = G[at];
        if (!M[p]) continue;
        const u32 x2[4] = {x4.x, x4.y, x4.z, x4.w}, g2[4] = {g4.x, g4.y, g4.z, g4.w};
        u32 y[4];
        UNROLL for (int i = 0; i < 4; ++i) {
            const float v[2] = {low(x2[i]), high(x2[i])};
            float g[2] = {low(g2[i]), high(g2[i])};
            UNROLL for (int e = 0; e < 2; ++e)
                if (v[e] > 0.f) g[e] += mean[i*2+e]+(v[e] == top[i*2+e] ? peak[i*2+e] : 0.f);
            y[i] = bf16x2(g[0], g[1]);
        }
        G[at] = make_uint4(y[0], y[1], y[2], y[3]);
        most = max(most, max(max(magnitude(y[0]), magnitude(y[1])), max(magnitude(y[2]), magnitude(y[3]))));
    }
    record(Top, most);
}
#endif

#ifdef DENSE
// A linear layer on one vector per sample: Out[s][o] = sum over i < CI of In[s][i]*W[i][o] + B[o], with relu(In) if RELU;
// the vectors In lie FROM floats apart. Grid (ceil(CO/32), ceil(samples/8)), a warp per sample.
extern "C" __global__ void __launch_bounds__(256)
dense(const float4 *__restrict__ In, const float *__restrict__ W, const float *__restrict__ B, float *__restrict__ Out,
      const int samples) {
    const int s = blockIdx.y*8+(threadIdx.x >> 5), o = blockIdx.x*32+(threadIdx.x & 31);
    if (s >= samples || o >= CO) return;
    float sum = B[o];
    for (int i = 0; i < CI; i += 4) {
        float4 v = In[(s*FROM+i)/4];
        if (RELU) v = make_float4(fmaxf(v.x, 0.f), fmaxf(v.y, 0.f), fmaxf(v.z, 0.f), fmaxf(v.w, 0.f));
        sum += v.x*W[i*CO+o]+v.y*W[(i+1)*CO+o]+v.z*W[(i+2)*CO+o]+v.w*W[(i+3)*CO+o];
    }
    Out[s*CO+o] = sum;
}
#endif

#ifdef POLICY
// The policy logit of every cell, junk on padding: Out[p] = sum over h < H of relu(relu(X[p]*Scale + Bias).W[h] +
// Context[s][h])*V[h] + *Shift for a cell of sample s = Owner[row]. X, Scale and Bias are fp16, W comes from `pack` with one
// tap, the vectors Context lie FROM floats apart. Grid ceil(N/64), a warp per 16 cells.
extern "C" __global__ void __launch_bounds__(128)
policy(const uint4 *__restrict__ X, const uint4 *__restrict__ Scale, const uint4 *__restrict__ Bias, const uint4 *__restrict__ W,
       const float *__restrict__ Context, const int *__restrict__ Owner, const float *__restrict__ V,
       const float *__restrict__ Shift, float *__restrict__ Out, const int N, const int width) {
    __shared__ __align__(16) uint4 patch[64*PITCH(32)];
    const int tid = threadIdx.x, lane = tid & 31, octet = tid & 3, p0 = blockIdx.x*64;
    const u32 row = shared_address(patch)+((tid >> 5)*16+(lane & 7)+((lane >> 3) & 1)*8)*PITCH(32)*16+(lane >> 4)*16;    // as in conv
    u32 acc[H/8][2];
    UNROLL for (int i = 0; i < H/4; ++i) acc[i/2][i%2] = 0;
    for (int kc = 0; kc < C; kc += 32) {
        const uint4 s = Scale[kc/8+octet], b = Bias[kc/8+octet];
        UNROLL for (int i = 0; i < 2; ++i) {
            const int cell = tid/4+i*32, p = p0+cell;
            patch[cell*PITCH(32)+octet] = p < N ? relu_affine_fp16(X[p*(C/8)+kc/8+octet], s, b) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        UNROLL for (int k = 0; k < 2; ++k) {
            u32 a[4];
            ldmatrix(a, row+k*32);
            UNROLL for (int n = 0; n < H/16; ++n) {
                const uint4 w = W[(n*(C/16)+kc/16+k)*32+lane];
                mma(acc[n*2], a, w.x, w.y), mma(acc[n*2+1], a, w.z, w.w);
            }
        }
        __syncthreads();
    }
    UNROLL for (int e = 0; e < 2; ++e) {
        const int p = p0+(tid >> 5)*16+(lane >> 2)+e*8;
        const float *context = Context+(p < N ? Owner[p/width] : 0)*FROM+(lane & 3)*2, *v = V+(lane & 3)*2;
        float sum = 0.f;
        UNROLL for (int n = 0; n < H/8; ++n) {
            const float2 u = fp16(acc[n][e]), h = fp16(relu_fp16x2(u.x+context[n*8], u.y+context[n*8+1]));
            sum += h.x*v[n*8]+h.y*v[n*8+1];
        }
        sum = quad_sum(sum);
        if (!(lane & 3) && p < N) Out[p] = sum+*Shift;
    }
}
#endif

#ifdef TOKENS
// The cells of every sample whose code has one of `bits`, ascending: Tokens[First[s] .. First[s]+Count[s]). Grid (samples).
extern "C" __global__ void __launch_bounds__(256)
tokens(const u8 *__restrict__ Code, const int *__restrict__ First, int *__restrict__ Tokens, int *__restrict__ Count, const int bits) {
    __shared__ int counts[256];
    const int s = blockIdx.x, tid = threadIdx.x, first = First[s], n = First[s+1]-first, step = (n+255)/256;
    const int begin = first+min(n, tid*step), end = first+min(n, (tid+1)*step);
    int at = 0;
    for (int p = begin; p < end; ++p) at += (Code[p] & bits) != 0;
    counts[tid] = at;
    __syncthreads();
    at = 0;
    for (int t = 0; t < tid; ++t) at += counts[t];
    for (int p = begin; p < end; ++p) if (Code[p] & bits) Tokens[first+at++] = p;
    if (tid == 255) Count[s] = at;
}
#endif

#ifdef ROTATE
// Rotary position code, in place: pair j < 15 of the 16 channel pairs of a head turns by sign*Frequency[j/3]*u with u the
// cell's column, row or column + row (its three hex axes) for j%3 = 0, 1, 2; pair 15 stays. Grid ceil(N*C/8/256).
extern "C" __global__ void __launch_bounds__(256)
rotate(uint4 *__restrict__ X, const int4 *__restrict__ Rows, const float *__restrict__ Frequency, const int N, const int width,
       const float sign) {
    const int at = blockIdx.x*256+threadIdx.x, p = at/(C/8), first = at%4*4;
    if (p >= N) return;
    const int x = p%width, y = Rows[p/width].w;
    const uint4 v = X[at];
    u32 pair[4] = {v.x, v.y, v.z, v.w};
    UNROLL for (int i = 0; i < 4; ++i) {
        const int j = first+i;
        if (j == 15) break;
        float sine, cosine;
        sincosf(sign*Frequency[j/3]*float(j%3 == 0 ? x : j%3 == 1 ? y : x+y), &sine, &cosine);
        const float l = low(pair[i]), h = high(pair[i]);
        pair[i] = bf16x2(l*cosine-h*sine, l*sine+h*cosine);
    }
    X[at] = make_uint4(pair[0], pair[1], pair[2], pair[3]);
}
#endif

#if defined ATTEND || defined ATTENDQ || defined ATTENDKV
// Attention of every cell of a sample to its tokens, heads of 32 channels: O[i] = sum_j p[i][j]*V[j], p = softmax over
// the tokens j of SCALE*Q[i].K[j]. Tiles of 64 by 64, one warp per 16 rows (M), 64 columns (N); a tile side is an array of
// 32-channel rows in shared memory. The accumulators of a score tile lie in registers as the fragments of the
// left factor of the next product, so p and its gradient never pass through memory.
//   Tiles[t] = (first, number, sample, 0): cells for `attend` and `attend_q`, positions in the token list for `attend_kv`.
typedef uint4 Side[64*PITCH(32)];
#define PLACE(j) ((j)/4*PITCH(32)+(j)%4)    // of octet j%4 of row j/4 in a Side
#define ROW (PITCH(32)*16)                  // bytes from row to row
#define SCALE 0.17677669529663687f    // 1/sqrt(32)
#define NEVER -1e30f
__device__ __forceinline__ int plain_row() { const int l = threadIdx.x & 31; return ((l & 7)+((l >> 3) & 1)*8)*ROW+(l >> 4)*16; }
__device__ __forceinline__ int turned_row() { const int l = threadIdx.x & 31; return ((l & 7)+(l >> 4)*8)*ROW+((l >> 3) & 1)*16; }
// Left factor: the 16 rows of this warp by 32 channels.
__device__ __forceinline__ void load_left(u32 a[2][4], const uint4 *side) {
    const u32 at = shared_address(side)+(threadIdx.x >> 5)*16*ROW+plain_row();
    ldmatrix(a[0], at), ldmatrix(a[1], at+32);
}
// s[n] = a*b^T for the 64 rows of `side`; s[n] holds columns 8n..8n+7 as mma leaves them.
__device__ __forceinline__ void times_rows(float s[8][4], const u32 a[2][4], const uint4 *side) {
    const u32 at = shared_address(side)+plain_row();
    UNROLL for (int n = 0; n < 8; ++n) UNROLL for (int i = 0; i < 4; ++i) s[n][i] = 0.f;
    UNROLL for (int e = 0; e < 2; ++e)
        UNROLL for (int n = 0; n < 8; n += 2) {
            u32 b[4];
            ldmatrix(b, at+n*8*ROW+e*32);
            mma(s[n], a[e], b[0], b[2]), mma(s[n+1], a[e], b[1], b[3]);
        }
}
// o[f] += p*b for the 64 rows of `side`, o[f] holding channels 8f..8f+7.
__device__ __forceinline__ void add_product(float o[4][4], const float p[8][4], const uint4 *side) {
    const u32 at = shared_address(side)+turned_row();
    UNROLL for (int n = 0; n < 8; n += 2) {
        const u32 a[4] = {bf16x2(p[n][0], p[n][1]), bf16x2(p[n][2], p[n][3]), bf16x2(p[n+1][0], p[n+1][1]), bf16x2(p[n+1][2], p[n+1][3])};
        UNROLL for (int f = 0; f < 4; f += 2) {
            u32 b[4];
            ldmatrix_t(b, at+n*8*ROW+f*16);
            mma(o[f], a, b[0], b[2]), mma(o[f+1], a, b[1], b[3]);
        }
    }
}
__device__ __forceinline__ void clear(float o[4][4]) { UNROLL for (int i = 0; i < 16; ++i) o[i/4][i%4] = 0.f; }
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
#define NONE make_uint4(0, 0, 0, 0)
#endif

#ifdef ATTEND
// L[i][head] = log sum_j exp(SCALE*Q[i].K[j]). Grid (C/32, tiles).
extern "C" __global__ void __launch_bounds__(128)
attend(const uint4 *__restrict__ Q, const uint4 *__restrict__ K, const uint4 *__restrict__ V, const int *__restrict__ Tokens,
       const int *__restrict__ First, const int *__restrict__ Count, const int4 *__restrict__ Tiles, u32 *__restrict__ O,
       float *__restrict__ L) {
    __shared__ __align__(16) Side q, k, v;
    const int tid = threadIdx.x, g = (tid & 31) >> 2, t = tid & 3, head = blockIdx.x;
    const int4 tile = Tiles[blockIdx.y];
    const int count = Count[tile.z], *list = Tokens+First[tile.z];
    uint4 hq[2], hk[2], hv[2];
    const auto fetch = [&](int base) {
        UNROLL for (int i = 0; i < 2; ++i) {
            const int j = tid+i*128;
            if (base+j/4 < count) {
                const int at = list[base+j/4]*(C/8)+head*4+j%4;
                hk[i] = K[at], hv[i] = V[at];
            } else hk[i] = hv[i] = NONE;
        }
    };
    UNROLL for (int i = 0; i < 2; ++i) {
        const int j = tid+i*128;
        hq[i] = j/4 < tile.y ? Q[(tile.x+j/4)*(C/8)+head*4+j%4] : NONE;
    }
    fetch(0);
    q[PLACE(tid)] = hq[0], q[PLACE(tid+128)] = hq[1];
    __syncthreads();
    u32 left[2][4];
    load_left(left, q);
    float o[4][4], m[2] = {NEVER, NEVER}, l[2] = {0.f, 0.f};
    clear(o);
    for (int base = 0; base < count; base += 64) {
        k[PLACE(tid)] = hk[0], k[PLACE(tid+128)] = hk[1], v[PLACE(tid)] = hv[0], v[PLACE(tid+128)] = hv[1];
        __syncthreads();
        if (base+64 < count) fetch(base+64);
        float s[8][4], top[2] = {NEVER, NEVER}, ratio[2];
        times_rows(s, left, k);
        UNROLL for (int n = 0; n < 8; ++n)
            UNROLL for (int i = 0; i < 4; ++i) {
                s[n][i] = base+n*8+t*2+(i & 1) < count ? s[n][i]*SCALE : NEVER;
                top[i/2] = fmaxf(top[i/2], s[n][i]);
            }
        UNROLL for (int r = 0; r < 2; ++r) {
            const float highest = fmaxf(m[r], quad_max(top[r]));
            ratio[r] = expf(m[r]-highest), m[r] = highest, l[r] *= ratio[r];
        }
        UNROLL for (int n = 0; n < 8; ++n)
            UNROLL for (int i = 0; i < 4; ++i) s[n][i] = expf(s[n][i]-m[i/2]), l[i/2] += s[n][i];
        UNROLL for (int f = 0; f < 4; ++f) UNROLL for (int i = 0; i < 4; ++i) o[f][i] *= ratio[i/2];
        add_product(o, s, v);
        __syncthreads();
    }
    UNROLL for (int r = 0; r < 2; ++r) {
        const float sum = quad_sum(l[r]), share = sum > 0.f ? 1.f/sum : 0.f;
        const int row = (tid >> 5)*16+g+r*8, p = tile.x+row;
        if (row >= tile.y) continue;
        if (!t) L[p*(C/32)+head] = sum > 0.f ? m[r]+logf(sum) : 0.f;
        UNROLL for (int f = 0; f < 4; ++f)
            O[(p*C+head*32+f*8)/2+t] = bf16x2(o[f][r*2]*share, o[f][r*2+1]*share);
    }
}
#endif

#ifdef ATTENDQ
// dQ from the output gradient G, and D[i][head] = G[i].O[i], which attend_kv needs. Grid (C/32, tiles).
extern "C" __global__ void __launch_bounds__(128)
attend_q(const uint4 *__restrict__ Q, const uint4 *__restrict__ K, const uint4 *__restrict__ V, const uint4 *__restrict__ O,
         const float *__restrict__ L, const uint4 *__restrict__ G, const int *__restrict__ Tokens, const int *__restrict__ First,
         const int *__restrict__ Count, const int4 *__restrict__ Tiles, u32 *__restrict__ DQ, float *__restrict__ D) {
    __shared__ __align__(16) Side q, k, v, grad;
    __shared__ float dots[64*4], lse[64];
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = tid & 3, head = blockIdx.x;
    const int4 tile = Tiles[blockIdx.y];
    const int count = Count[tile.z], *list = Tokens+First[tile.z];
    uint4 hk[2], hv[2];
    const auto fetch = [&](int base) {
        UNROLL for (int i = 0; i < 2; ++i) {
            const int j = tid+i*128;
            if (base+j/4 < count) {
                const int at = list[base+j/4]*(C/8)+head*4+j%4;
                hk[i] = K[at], hv[i] = V[at];
            } else hk[i] = hv[i] = NONE;
        }
    };
    if (tid < 64) lse[tid] = tid < tile.y ? L[(tile.x+tid)*(C/32)+head] : 0.f;
    UNROLL for (int i = 0; i < 2; ++i) {
        const int j = tid+i*128, at = (tile.x+j/4)*(C/8)+head*4+j%4;
        uint4 a = NONE, b = NONE, c = NONE;
        if (j/4 < tile.y) a = Q[at], b = G[at], c = O[at];
        q[PLACE(j)] = a, grad[PLACE(j)] = b;
        dots[j] = low(b.x)*low(c.x)+high(b.x)*high(c.x)+low(b.y)*low(c.y)+high(b.y)*high(c.y)
                 +low(b.z)*low(c.z)+high(b.z)*high(c.z)+low(b.w)*low(c.w)+high(b.w)*high(c.w);
    }
    fetch(0);
    __syncthreads();
    const int row = (tid >> 5)*16+g;
    float dot[2], most[2];
    UNROLL for (int r = 0; r < 2; ++r) {
        const float *d = dots+(row+r*8)*4;
        dot[r] = d[0]+d[1]+d[2]+d[3], most[r] = lse[row+r*8];
        if (!t && row+r*8 < tile.y) D[(tile.x+row+r*8)*(C/32)+head] = dot[r];
    }
    u32 left[2][4], right[2][4];
    load_left(left, q), load_left(right, grad);
    float o[4][4];
    clear(o);
    for (int base = 0; base < count; base += 64) {
        k[PLACE(tid)] = hk[0], k[PLACE(tid+128)] = hk[1], v[PLACE(tid)] = hv[0], v[PLACE(tid+128)] = hv[1];
        __syncthreads();
        if (base+64 < count) fetch(base+64);
        float s[8][4], d[8][4];
        times_rows(s, left, k), times_rows(d, right, v);
        UNROLL for (int n = 0; n < 8; ++n)
            UNROLL for (int i = 0; i < 4; ++i)
                s[n][i] = base+n*8+t*2+(i & 1) < count ? expf(s[n][i]*SCALE-most[i/2])*(d[n][i]-dot[i/2]) : 0.f;
        add_product(o, s, k);
        __syncthreads();
    }
    UNROLL for (int r = 0; r < 2; ++r)
        if (row+r*8 < tile.y)
            UNROLL for (int f = 0; f < 4; ++f)
                DQ[((tile.x+row+r*8)*C+head*32+f*8)/2+t] = bf16x2(o[f][r*2]*SCALE, o[f][r*2+1]*SCALE);
}
#endif

#ifdef ATTENDKV
// dK and dV at the tokens' cells (other cells keep what they hold). Grid (C/32, tiles), tiles over the token lists.
extern "C" __global__ void __launch_bounds__(128)
attend_kv(const uint4 *__restrict__ Q, const uint4 *__restrict__ K, const uint4 *__restrict__ V, const float *__restrict__ L,
          const uint4 *__restrict__ G, const float *__restrict__ D, const int *__restrict__ Tokens, const int *__restrict__ First,
          const int4 *__restrict__ Tiles, u32 *__restrict__ DK, u32 *__restrict__ DV) {
    __shared__ __align__(16) Side q, k, v, grad;
    __shared__ float lse[64], dot[64];
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = tid & 3, head = blockIdx.x;
    const int4 tile = Tiles[blockIdx.y];
    const int first = First[tile.z], last = First[tile.z+1], *list = Tokens+first+tile.x;
    uint4 hq[2], hg[2];
    float hl = 0.f, hd = 0.f;
    const auto fetch = [&](int from) {
        UNROLL for (int i = 0; i < 2; ++i) {
            const int j = tid+i*128, at = (from+j/4)*(C/8)+head*4+j%4;
            if (from+j/4 < last) hq[i] = Q[at], hg[i] = G[at];
            else hq[i] = hg[i] = NONE;
        }
        if (tid < 64 && from+tid < last) hl = L[(from+tid)*(C/32)+head], hd = D[(from+tid)*(C/32)+head];
    };
    fetch(first);
    UNROLL for (int i = 0; i < 2; ++i) {
        const int j = tid+i*128;
        uint4 a = NONE, b = NONE;
        if (j/4 < tile.y) {
            const int at = list[j/4]*(C/8)+head*4+j%4;
            a = K[at], b = V[at];
        }
        k[PLACE(j)] = a, v[PLACE(j)] = b;
    }
    __syncthreads();
    u32 left[2][4], right[2][4];
    load_left(left, k), load_left(right, v);
    float dk[4][4], dv[4][4];
    clear(dk), clear(dv);
    for (int from = first; from < last; from += 64) {
        q[PLACE(tid)] = hq[0], q[PLACE(tid+128)] = hq[1], grad[PLACE(tid)] = hg[0], grad[PLACE(tid+128)] = hg[1];
        if (tid < 64) lse[tid] = hl, dot[tid] = hd;
        __syncthreads();
        if (from+64 < last) fetch(from+64);
        float s[8][4], d[8][4];
        times_rows(s, left, q), times_rows(d, right, grad);
        UNROLL for (int n = 0; n < 8; ++n)
            UNROLL for (int i = 0; i < 4; ++i) {
                const int column = n*8+t*2+(i & 1);
                s[n][i] = from+column < last ? expf(s[n][i]*SCALE-lse[column]) : 0.f;
                d[n][i] = s[n][i]*(d[n][i]-dot[column]);
            }
        add_product(dv, s, grad), add_product(dk, d, q);
        __syncthreads();
    }
    UNROLL for (int r = 0; r < 2; ++r) {
        const int row = (tid >> 5)*16+g+r*8;
        if (row >= tile.y) continue;
        const int p = list[row];
        UNROLL for (int f = 0; f < 4; ++f) {
            DK[(p*C+head*32+f*8)/2+t] = bf16x2(dk[f][r*2]*SCALE, dk[f][r*2+1]*SCALE);
            DV[(p*C+head*32+f*8)/2+t] = bf16x2(dv[f][r*2], dv[f][r*2+1]);
        }
    }
}
#endif

#ifdef FEATURES
// The 32 input channels of every cell from its code byte: 1 own stone, 2 opponent stone, 4 legal, 8 inside the crop,
// 16 the stone placed earlier this turn, 32 a stone of the opponent's previous turn, 64 two placements left (else one).
//   0-7    hexcrop.PLANES
//   8-13   for own then opponent stones and each axis, the most stones in a live window (six cells in the crop without an
//          enemy stone) through the cell, over 6
//   14-17  empty cells where that maximum over the axes is >= 4 (own, opponent), >= 5 (own, opponent)
//   18-25  live windows through the cell with at least 2, 3, 4, 5 own stones, then opponent stones, over 18
// A window that leaves the sample contains a padding cell, so lines need no edge tests.
extern "C" __global__ void features(const u8 *__restrict__ Code, u32 *__restrict__ Out, const int N, const int width) {
    const int p = blockIdx.x*blockDim.x+threadIdx.x;
    if (p >= N) return;
    float f[32];
    UNROLL for (int i = 0; i < 32; ++i) f[i] = 0.f;
    const int code = Code[p];
    if (code & 8) {
        UNROLL for (int i = 0; i < 4; ++i) f[i] = code >> i & 1;
        f[4] = code & 64 ? 0.f : 1.f, f[5] = code & 64 ? 1.f : 0.f, f[6] = code >> 4 & 1, f[7] = code >> 5 & 1;
        int most[2] = {0, 0}, windows[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        UNROLL for (int a = 0; a < 3; ++a) {
            const int step = a == 0 ? 1 : a == 1 ? width : 1-width;
            u32 stones[2] = {0, 0}, inside = 0;
            UNROLL for (int i = 0; i < 11; ++i) {
                const int q = p+(i-5)*step;
                const u32 c = q >= 0 && q < N ? Code[q] : 0;
                stones[0] |= (c & 1) << i, stones[1] |= (c >> 1 & 1) << i, inside |= (c >> 3 & 1) << i;
            }
            int best[2] = {0, 0};
            UNROLL for (int i = 0; i < 6; ++i) {
                const u32 window = 0x3fu << i;
                if ((inside & window) != window) continue;
                const int n[2] = {__popc(stones[0] & window), __popc(stones[1] & window)};
                UNROLL for (int e = 0; e < 2; ++e)
                    if (!n[1-e]) {
                        best[e] = max(best[e], n[e]);
                        UNROLL for (int k = 0; k < 4; ++k) windows[e][k] += n[e] >= k+2;
                    }
            }
            f[8+a] = best[0]/6.f, f[11+a] = best[1]/6.f;
            most[0] = max(most[0], best[0]), most[1] = max(most[1], best[1]);
        }
        if (!(code & 3)) f[14] = most[0] >= 4, f[15] = most[1] >= 4, f[16] = most[0] >= 5, f[17] = most[1] >= 5;
        UNROLL for (int k = 0; k < 4; ++k) f[18+k] = windows[0][k]/18.f, f[22+k] = windows[1][k]/18.f;
    }
    UNROLL for (int i = 0; i < 16; ++i) Out[p*16+i] = stored(f[2*i], f[2*i+1]);
}
#endif

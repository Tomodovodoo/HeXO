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
// BACK 0: Y = relu(X*Scale + Bias)*mask; grid ceil(N*C/8/256), one thread per cell and octet of channels.
// BACK 1: its input gradient Y = g*Scale, g = G*[X*Scale + Bias > 0]*mask, and Partial[part][2][C] = sums over cells of g and
//         of g*X; grid (C/8, ceil(N/2048)), eight parts per block, one per warp.
extern "C" __global__ void __launch_bounds__(256)
activate(const uint4 *__restrict__ X, const u8 *__restrict__ M, const float *__restrict__ Scale, const float *__restrict__ Bias,
         const uint4 *__restrict__ G, float *__restrict__ Partial, uint4 *__restrict__ Y, const int N) {
#if BACK
    const int c0 = blockIdx.x*8, first = blockIdx.y*2048, last = min(first+2048, N), lane = threadIdx.x & 31;
    float scale[8], bias[8], sums[2][8];
    UNROLL for (int i = 0; i < 8; ++i) scale[i] = Scale[c0+i], bias[i] = Bias[c0+i], sums[0][i] = sums[1][i] = 0.f;
    for (int p = first+threadIdx.x; p < last; p += 256) {
        const int at = p*(C/8)+blockIdx.x;
        const uint4 x4 = X[at], g4 = G[at];
        const u32 x2[4] = {x4.x, x4.y, x4.z, x4.w}, g2[4] = {g4.x, g4.y, g4.z, g4.w};
        const bool in = M[p];
        u32 y[4];
        UNROLL for (int i = 0; i < 4; ++i) {
            const float x[2] = {low(x2[i]), high(x2[i])};
            float g[2] = {low(g2[i]), high(g2[i])};
            UNROLL for (int e = 0; e < 2; ++e) {
                const int c = i*2+e;
                g[e] = in && fmaf(x[e], scale[c], bias[c]) > 0.f ? g[e] : 0.f;
                sums[0][c] += g[e], sums[1][c] += g[e]*x[e];
            }
            y[i] = bf16x2(g[0]*scale[i*2], g[1]*scale[i*2+1]);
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
    if (p < N) Y[at] = M[p] ? affine<HALF ? relu_fp16x2 : relu_bf16x2>(X[at], (const float4 *)(Scale+c), (const float4 *)(Bias+c))
                            : make_uint4(0, 0, 0, 0);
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

#ifdef OBJECTIVE
// strip_learn.objective and its gradients: the losses of every sample and what each output adds to their sum. A block takes a
// sample. Spatial [N, OUTPUTS] holds the logits of POLICIES moves and then of six maps, Far [samples, POLICIES] and Value
// [samples, 5] the other heads; D... get their gradients. Entries[3*s + h] is the first of the moves Cell with probabilities Prob
// that a search gave head h of sample s, in ascending order of s and h. With LESSON a teacher's KEPT likeliest moves come on top, with
// probability 0 where there are fewer, and that of the legal cells outside the board and its value. Parts
// [samples, PARTS + 1, 2] gets every part's loss times its weight, and the weight, then the sum of the losses with their scales.
#define POLICIES 5    // of this stone, the partner stone, the reply, this stone softened, this stone if things go well
#define OUTPUTS (POLICIES+6)
#define LEGAL 4
#define CROP 8
#define SIX 128       // the cells of the six that ended the game
struct Target { float far[3], weight[3], value[4], value_weight[4], known[3]; int far_cells, remaining, cells, x, y; };    // replay.TARGET
enum { POLICY, PARTNER, REPLY, SOFT, OPTIMISTIC, VALUE, AVERAGES, DOUBT, OCCUPANCY, LINE_, TEACHER, TEACHER_SOFT, TEACHER_VALUE, PARTS };
struct Settings { float scale[PARTS], own, bootstrap; };
__device__ __forceinline__ float over_warp(float v, bool most) {    // the sum or the maximum
    UNROLL for (int d = 16; d; d /= 2) { const float w = __shfl_xor_sync(0xffffffffu, v, d); v = most ? fmaxf(v, w) : v+w; }
    return v;
}
__device__ __forceinline__ float sigmoid(float x) { return 1.f/(1.f+expf(-x)); }
__device__ __forceinline__ float softplus(float x) { return fmaxf(x, 0.f)+log1pf(expf(-fabsf(x))); }
__device__ __forceinline__ float binary(float x, float target) { return softplus(x)-x*target; }    // cross entropy of logit x
__device__ __forceinline__ float entropy(float p) { return p > 0.f ? -p*logf(p) : 0.f; }
__device__ __forceinline__ float fourth_root(float p) { return sqrtf(sqrtf(p)); }
__device__ __forceinline__ float softened(float p) { return p < 1e-4f ? 0.f : fourth_root(p); }    // of a teacher's probability

extern "C" __global__ void __launch_bounds__(256)
objective(const float *__restrict__ Spatial, const float *__restrict__ Far, const float *__restrict__ Value, const u8 *__restrict__ Code,
          const u8 *__restrict__ When, const int *__restrict__ First, const Target *__restrict__ Targets, const float *__restrict__ Weights,
          const int *__restrict__ Entries, const int *__restrict__ Cell, const float *__restrict__ Prob, const int *__restrict__ TaughtCell,
          const float *__restrict__ TaughtProb, const float *__restrict__ TaughtFar, const float *__restrict__ TaughtValue,
          float *__restrict__ DSpatial, float *__restrict__ DFar, float *__restrict__ DValue, float *__restrict__ Parts, const Settings settings) {
    __shared__ float tops[8][POLICIES], sums[8][OUTPUTS], given[8][6+5], normaliser[POLICIES], pull[POLICIES], softness[2];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, s = blockIdx.x, first = First[s]+tid, last = First[s+1];
    const Target t = Targets[s];
    const bool outside = t.far_cells > 0;    // legal cells that share one logit
    const float *far = Far+s*POLICIES, *scale = settings.scale, winner = t.known[2];
    const float map_weight[3] = {scale[OCCUPANCY]*t.known[0]/100.f, scale[OCCUPANCY]*t.known[1]/100.f, scale[LINE_]*fabsf(winner)/100.f};

    float top[POLICIES];
    UNROLL for (int j = 0; j < POLICIES; ++j) top[j] = -1e9f;
    for (int p = first; p < last; p += 256)
        if (Code[p] & LEGAL) UNROLL for (int j = 0; j < POLICIES; ++j) top[j] = fmaxf(top[j], Spatial[p*OUTPUTS+j]);
    UNROLL for (int j = 0; j < POLICIES; ++j) {
        top[j] = over_warp(top[j], true);
        if (!lane) tops[warp][j] = top[j];
    }
    __syncthreads();
    UNROLL for (int j = 0; j < POLICIES; ++j) {
        UNROLL for (int i = 0; i < 8; ++i) top[j] = fmaxf(top[j], tops[i][j]);
        if (outside) top[j] = fmaxf(top[j], far[j]);
    }

    // The policies' normalisers, and the maps with their gradients.
    float sum[OUTPUTS];
    UNROLL for (int j = 0; j < OUTPUTS; ++j) sum[j] = 0.f;
    for (int p = first; p < last; p += 256) {
        const int code = Code[p], when = When[p], later = when-t.remaining-1;
        const float *l = Spatial+p*OUTPUTS;
        if (code & LEGAL) UNROLL for (int j = 0; j < POLICIES; ++j) sum[j] += expf(l[j]-top[j]);
        const bool mine = later < 0 || (later & 3) >= 2;    // my remaining stones, then two of the opponent, two of mine, ...
        UNROLL for (int k = 0; k < 6; ++k) {
            const bool here = k < 4 ? (code & (3 | CROP)) == CROP : (code & CROP) != 0;    // cells empty now, or all cells
            const bool hit = k < 4 ? when > 0 && when <= (k < 2 ? 6 : 20) && mine == !(k & 1) : (code & SIX) && (k == 4 ? winner > 0.f : winner < 0.f);
            const float x = l[POLICIES+k], target = hit ? 1.f : 0.f;
            if (here) sum[POLICIES+k] += binary(x, target);
            DSpatial[p*OUTPUTS+POLICIES+k] = here ? map_weight[k/2]*(sigmoid(x)-target) : 0.f;
        }
    }
    UNROLL for (int j = 0; j < OUTPUTS; ++j) {
        sum[j] = over_warp(sum[j], false);
        if (!lane) sums[warp][j] = sum[j];
    }

    // The searched moves: probability times logit for each head, then for the first the softened probability, that times the
    // softened policy's logit and probability times the optimistic policy's; the same of a teacher's, and their entropies.
    float move[6+5];
    UNROLL for (int j = 0; j < 6+5; ++j) move[j] = 0.f;
    UNROLL for (int h = 0; h < 3; ++h)
        for (int e = Entries[s*3+h]+tid, end = Entries[s*3+h+1]; e < end; e += 256) {
            const float *l = Spatial+Cell[e]*OUTPUTS, q = Prob[e];
            move[h] += q*l[h];
            if (h == 0) {
                const float r = fourth_root(q);
                move[3] += r, move[4] += r*l[SOFT], move[5] += q*l[OPTIMISTIC];
            }
        }
#if LESSON
    if (tid < KEPT) {
        const float *l = Spatial+TaughtCell[s*KEPT+tid]*OUTPUTS, q = TaughtProb[s*KEPT+tid], r = softened(q);
        move[6] = q*l[POLICY], move[7] = entropy(q), move[8] = r, move[9] = r*l[SOFT], move[10] = entropy(r);
    }
#endif
    UNROLL for (int j = 0; j < 6+5*LESSON; ++j) {
        move[j] = over_warp(move[j], false);
        if (!lane) given[warp][j] = move[j];
    }
    __syncthreads();

    if (tid == 0) {
        float part[PARTS][2], norm[POLICIES], weight[POLICIES], against[POLICIES], rest[POLICIES], d_value[5];    // pull: loss weights
        UNROLL for (int j = 0; j < OUTPUTS; ++j) { sum[j] = 0.f; UNROLL for (int i = 0; i < 8; ++i) sum[j] += sums[i][j]; }
        UNROLL for (int j = 0; j < 6+5*LESSON; ++j) { move[j] = 0.f; UNROLL for (int i = 0; i < 8; ++i) move[j] += given[i][j]; }
        UNROLL for (int i = 0; i < PARTS; ++i) part[i][0] = part[i][1] = 0.f;
        const float policy_scale = Weights[s*3], value_scale = Weights[s*3+1], taught = Weights[s*3+2];

        const float *x = Value+s*5, finished = t.value_weight[0];
        const bool searched = t.value_weight[1] > .99f;
        float result = t.value[0];
        if (t.value_weight[3] > .3f) result += settings.bootstrap*(t.value[3]-result);
        if (searched) result = t.value[1]+(1.f-settings.own)*finished*(result-t.value[1]);
        UNROLL for (int i = 0; i < 4; ++i) {
            const float target = i ? t.value[i] : result, w = value_scale*(i ? t.value_weight[i] : fmaxf(finished, searched ? 1.f : 0.f));
            const int kind = i ? AVERAGES : VALUE;
            part[kind][0] += w*binary(x[i], target), part[kind][1] += w;
            d_value[i] = scale[kind]*w*(sigmoid(x[i])-target);
        }
        const float excess = t.value[1]-sigmoid(x[1]), doubt = softplus(x[4]), off = doubt-excess*excess, w = value_scale*t.value_weight[1];
        part[DOUBT][0] = w*(fabsf(off) <= .4f ? .5f*off*off : .4f*(fabsf(off)-.2f)), part[DOUBT][1] = w;    // Huber's loss
        d_value[4] = scale[DOUBT]*w*fminf(fmaxf(off, -.4f), .4f)*sigmoid(x[4]);
        const float hope = sigmoid((excess/sqrtf(doubt+1e-3f)-1.5f)*3.f)*t.value_weight[1];

        const float root = fourth_root(t.far[0]), mass = fmaxf(root+move[3], 1e-9f);
        weight[POLICY] = weight[SOFT] = t.weight[0]*policy_scale, weight[OPTIMISTIC] = weight[POLICY]*hope;
        weight[PARTNER] = t.weight[1], weight[REPLY] = t.weight[2];
        against[POLICY] = move[0], against[PARTNER] = move[1], against[REPLY] = move[2], against[SOFT] = move[4]/mass, against[OPTIMISTIC] = move[5];
        rest[POLICY] = rest[OPTIMISTIC] = t.far[0], rest[PARTNER] = t.far[1], rest[REPLY] = t.far[2], rest[SOFT] = root/mass;
        softness[0] = 1.f/mass;
        UNROLL for (int j = 0; j < POLICIES; ++j) {
            norm[j] = top[j]+logf(fmaxf(sum[j]+(outside ? expf(far[j]-top[j]) : 0.f), 1e-30f));
            part[j][0] = weight[j]*(norm[j]-against[j]-(rest[j] > 0.f ? (outside ? far[j] : -1e9f)*rest[j] : 0.f)), part[j][1] = weight[j];
            pull[j] = scale[j]*weight[j], normaliser[j] = norm[j];
            DFar[s*POLICIES+j] = outside ? pull[j]*(expf(far[j]-norm[j])-rest[j]) : 0.f;
        }
#if LESSON
        // Divergences from the teacher. The entropy of r/m is (that of r)/m + log(m) times the sum of r over m.
        const float beyond = outside ? TaughtFar[s] : 0.f, r = softened(beyond), m = fmaxf(r+move[8], 1e-9f);
        softness[1] = 1.f/m;
        const float cross[2] = {norm[POLICY]-move[6]-far[POLICY]*beyond-entropy(beyond)-move[7],
                                norm[SOFT]-(move[9]+far[SOFT]*r+entropy(r)+move[10])/m-logf(m)*(r+move[8])/m};
        UNROLL for (int i = 0; i < 2; ++i) {
            const int j = i ? SOFT : POLICY, kind = i ? TEACHER_SOFT : TEACHER;
            part[kind][0] = taught*cross[i], part[kind][1] = taught;
            if (outside) DFar[s*POLICIES+j] += scale[kind]*taught*(expf(far[j]-norm[j])-(i ? r/m : beyond));
        }
        const float judged = TaughtValue[s];
        part[TEACHER_VALUE][0] = taught*(binary(x[0], judged)-entropy(judged)-entropy(1.f-judged)), part[TEACHER_VALUE][1] = taught;
        d_value[0] += scale[TEACHER_VALUE]*taught*(sigmoid(x[0])-judged);
#endif
        UNROLL for (int k = 0; k < 6; ++k) {
            const int kind = k < 4 ? OCCUPANCY : LINE_;
            const float w = k < 4 ? t.known[k/2] : fabsf(winner);
            part[kind][0] += w*sum[POLICIES+k]/100.f, part[kind][1] += w;
        }
        UNROLL for (int i = 0; i < 5; ++i) DValue[s*5+i] = d_value[i];
        float total = 0.f, *out = Parts+s*(PARTS+1)*2;
        UNROLL for (int i = 0; i < PARTS; ++i) out[2*i] = part[i][0], out[2*i+1] = part[i][1], total += scale[i]*part[i][0];
        out[2*PARTS] = total, out[2*PARTS+1] = 0.f;
    }
    __syncthreads();

    // The policies' gradients: their weight times what the softmax gives a cell more than the target does.
    float lesson[2] = {0.f, 0.f}, norm[POLICIES], weight[POLICIES];
#if LESSON
    lesson[0] = scale[TEACHER]*Weights[s*3+2], lesson[1] = scale[TEACHER_SOFT]*Weights[s*3+2];
#endif
    UNROLL for (int j = 0; j < POLICIES; ++j) norm[j] = normaliser[j], weight[j] = pull[j]+(j == POLICY ? lesson[0] : j == SOFT ? lesson[1] : 0.f);
    for (int p = first; p < last; p += 256) {
        const bool legal = Code[p] & LEGAL;
        UNROLL for (int j = 0; j < POLICIES; ++j) DSpatial[p*OUTPUTS+j] = legal ? weight[j]*expf(Spatial[p*OUTPUTS+j]-norm[j]) : 0.f;
    }
    __syncthreads();
    UNROLL for (int h = 0; h < 3; ++h)
        for (int e = Entries[s*3+h]+tid, end = Entries[s*3+h+1]; e < end; e += 256) {
            float *d = DSpatial+Cell[e]*OUTPUTS;
            const float q = Prob[e];
            atomicAdd(d+h, -pull[h]*q);    // a reply can hold the same cell twice
            if (h == 0) d[SOFT] -= pull[SOFT]*softness[0]*fourth_root(q), d[OPTIMISTIC] -= pull[OPTIMISTIC]*q;
        }
#if LESSON
    __syncthreads();
    if (tid < KEPT) {
        float *d = DSpatial+TaughtCell[s*KEPT+tid]*OUTPUTS;
        const float q = TaughtProb[s*KEPT+tid];
        if (q > 0.f) d[POLICY] -= lesson[0]*q, d[SOFT] -= lesson[1]*softness[1]*softened(q);
    }
#endif
}
#endif

// Fused kernels of the strip network (hexcuda.py compiles them, hexstrip.py calls them). Activations are channels-last
// bf16 [cells, channels]; sums and parameters are fp32.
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
// relu(v*scale + bias) of eight channels; S and B point at the first of them.
__device__ __forceinline__ uint4 activation(uint4 v, const float4 *S, const float4 *B) {
    const float4 s = S[0], t = S[1], b = B[0], c = B[1];
    v.x = bf16x2(fmaxf(fmaf(low(v.x), s.x, b.x), 0.f), fmaxf(fmaf(high(v.x), s.y, b.y), 0.f));
    v.y = bf16x2(fmaxf(fmaf(low(v.y), s.z, b.z), 0.f), fmaxf(fmaf(high(v.y), s.w, b.w), 0.f));
    v.z = bf16x2(fmaxf(fmaf(low(v.z), t.x, c.x), 0.f), fmaxf(fmaf(high(v.z), t.y, c.y), 0.f));
    v.w = bf16x2(fmaxf(fmaf(low(v.w), t.z, c.z), 0.f), fmaxf(fmaf(high(v.w), t.w, c.w), 0.f));
    return v;
}

// d [16 rows, 8 columns] += a [16, 16] b [16, 8] on one warp. Fragments, with g = lane/4 and t = lane%4 (PTX ISA, matrix
// fragments of mma.m16n8k16): a = rows g, g+8, g, g+8 at columns 2t, 2t, 2t+8, 2t+8 (two columns per register);
// b = rows 2t, 2t+8 at column g; d = (g, 2t) (g, 2t+1) (g+8, 2t) (g+8, 2t+1).
__device__ __forceinline__ void mma(float *d, const u32 *a, u32 b0, u32 b1) {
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

#ifdef CONV
// Y = conv(in(X), W). A block computes CELLS cells (64 or 128) by OUTS output channels, one warp 64 cells by 16 channels,
// the input PASS (32 or 64) channels at a time. Grid (CO/OUTS, ceil(N/CELLS)): neighbours in the grid share their input.
//   INPUT  0: X, zero on padding            1: relu(X*Scale + Bias)*mask, Scale and Bias [CI]
//   OUTPUT 0: Y                             1: Y + R
//          2: input gradient of a forward convolution with INPUT 1 whose input was A [N, CO] and whose Scale and Bias
//             are given: Y = g*Scale with g = conv(X, W)*[A*Scale + Bias > 0]*mask, and Partial[row][2][CO] receives
//             each warp row's sums over cells of g (Bias gradient) and g*A (Scale gradient); zero on padding
//          3: as 2, plus R in Y
//   W holds bf16 pairs in fragment order, [CO/16, CI/16, 7, 32 lanes, 4]: the b fragments of output columns 0-7 and 8-15
//   (hexstrip.pack), so a lane reads its 16 bytes directly.
#define SLOTS (3*CELLS+4)
#define WARPS ((CELLS/64)*(OUTS/16))
#define THREADS (WARPS*32)
extern "C" __global__ void __launch_bounds__(THREADS)
conv(const uint4 *__restrict__ X, const u8 *__restrict__ M, const float *__restrict__ Scale, const float *__restrict__ Bias,
     const uint4 *__restrict__ W, const u32 *__restrict__ R, const u32 *__restrict__ A, float *__restrict__ Partial,
     u32 *__restrict__ Y, const int N, const int width) {
    // [slot][channel]: three segments of cells, rows -1, 0, +1, from p0-width, p0-1, p0+width-1 on, of CELLS+1, CELLS+2
    // and CELLS+1 slots.
    __shared__ __align__(16) uint4 patch[SLOTS*PASS/8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, half = warp%(CELLS/64);
    const int p0 = blockIdx.y*CELLS, cells = half*64, column = blockIdx.x*(OUTS/16)+warp/(CELLS/64);
    const int octet = tid%(PASS/8);    // THREADS is a multiple of PASS/8, so a thread loads one octet of channels
    // ldmatrix rows of a [16 cells, 16 channels] fragment: lanes 0-7 cells 0-7, 8-15 cells 8-15, 16-31 channels 8-15.
    const u32 row = shared_address(patch)+(cells+(lane & 7)+((lane >> 3) & 1)*8)*PASS*2+(lane >> 4)*16;
    static const int start[7] = {0, 1, CELLS+1, CELLS+2, CELLS+3, 2*CELLS+3, 2*CELLS+4};    // slot of cell p0 under each tap
    float acc[4][2][4];
    UNROLL for (int m = 0; m < 4; ++m)
        UNROLL for (int i = 0; i < 4; ++i) acc[m][0][i] = acc[m][1][i] = 0.f;
    const uint4 *w = W+(column*(CI/16)*7)*32+lane;
    uint4 next = w[0];
    for (int kc = 0; kc < CI; kc += PASS) {
        for (int j = tid; j < SLOTS*(PASS/8); j += THREADS) {
            const int slot = j/(PASS/8);
            const int p = p0+(slot < CELLS+1 ? slot-width : slot < 2*CELLS+3 ? slot-(CELLS+1)-1 : slot-(2*CELLS+3)+width-1);
            uint4 v = make_uint4(0, 0, 0, 0);
#if INPUT == 1
            if (p >= 0 && p < N && M[p])
                v = activation(X[p*(CI/8)+kc/8+octet], (const float4 *)(Scale+kc+octet*8), (const float4 *)(Bias+kc+octet*8));
#else
            if (p >= 0 && p < N) v = X[p*(CI/8)+kc/8+octet];
#endif
            patch[j] = v;
        }
        __syncthreads();
        for (int k = 0; k < PASS/16; ++k)
            UNROLL for (int t = 0; t < 7; ++t) {
                const uint4 b = next;
                const int following = ((kc/16+k)*7+t+1)*32;
                if (following < (CI/16)*7*32) next = w[following];
                UNROLL for (int m = 0; m < 4; ++m) {
                    u32 a[4];
                    ldmatrix(a, row+((start[t]+m*16)*PASS+k*16)*2);
                    mma(acc[m][0], a, b.x, b.y);
                    mma(acc[m][1], a, b.z, b.w);
                }
            }
        __syncthreads();
    }
    const int c0 = column*16+(lane & 3)*2;    // this lane's channels: c0, c0+1, c0+8, c0+9
#if OUTPUT >= 2
    float sums[8];
    UNROLL for (int i = 0; i < 8; ++i) sums[i] = 0.f;
    const float2 s[2] = {*(const float2 *)(Scale+c0), *(const float2 *)(Scale+c0+8)};
    const float2 b[2] = {*(const float2 *)(Bias+c0), *(const float2 *)(Bias+c0+8)};
#endif
    UNROLL for (int m = 0; m < 4; ++m)
        UNROLL for (int e = 0; e < 2; ++e) {
            const int p = p0+cells+m*16+(lane >> 2)+e*8;
            if (p < N)
                UNROLL for (int n = 0; n < 2; ++n) {
                    const int at = (p*CO+c0+n*8)/2;
                    float l = acc[m][n][e*2], h = acc[m][n][e*2+1];
#if OUTPUT >= 2
                    const float al = low(A[at]), ah = high(A[at]);
                    l = M[p] && fmaf(al, s[n].x, b[n].x) > 0.f ? l : 0.f;
                    h = M[p] && fmaf(ah, s[n].y, b[n].y) > 0.f ? h : 0.f;
                    sums[n*4] += l, sums[n*4+1] += h, sums[n*4+2] += l*al, sums[n*4+3] += h*ah;
                    l *= s[n].x, h *= s[n].y;
#endif
#if OUTPUT & 1
                    l += low(R[at]), h += high(R[at]);
#endif
                    Y[at] = bf16x2(l, h);
                }
        }
#if OUTPUT >= 2
    UNROLL for (int i = 0; i < 8; ++i)
        UNROLL for (int d = 16; d >= 4; d /= 2) sums[i] += __shfl_down_sync(0xffffffffu, sums[i], d);
    if (lane < 4)
        UNROLL for (int n = 0; n < 2; ++n)
            UNROLL for (int g = 0; g < 2; ++g) {
                float *out = Partial+((blockIdx.y*(CELLS/64)+half)*2+g)*CO+c0+n*8;
                out[0] = sums[n*4+g*2], out[1] = sums[n*4+g*2+1];
            }
#endif
}
#endif

#ifdef WGRAD
// Weight gradient of conv: Partial[slab][CO][7][CI] = sum over the slab's cells p of G[p][o]*in(X)[p + tap][c], with in()
// as conv's INPUT and G zero on padding. Grid (CI/(32*GROUPS), CO/32, slabs) of `slab` cells each (a multiple of CHUNK).
// A warp holds one tap of 32 input by 32 output channels. `act` is a ring over cells (slot = cell % RING, with RING >=
// CHUNK + 2*width + 1 a power of two), so a block loads every cell once.
#define THREADS (7*GROUPS*32)
extern "C" __global__ void __launch_bounds__(THREADS)
wgrad(const uint4 *__restrict__ X, const u8 *__restrict__ M, const float *__restrict__ Scale, const float *__restrict__ Bias,
      const uint4 *__restrict__ G, float *__restrict__ Partial, const int N, const int width, const int slab) {
    __shared__ __align__(16) uint4 act[RING*GROUPS*4], grad[CHUNK*4];
    const int tid = threadIdx.x, lane = tid & 31, tap = (tid >> 5)%7, group = (tid >> 5)/7;
    const int first = blockIdx.z*slab, last = min(first+slab, N), c0 = blockIdx.x*GROUPS*32, o0 = blockIdx.y*32;
    const int shift = tap < 2 ? tap-width : tap < 5 ? tap-3 : tap+width-6;    // the tap's cell offset
    // Rows of the transposed ldmatrix: lanes 0-15 give cells 0-7, 16-31 cells 8-15, each of channels 0-7 then 8-15.
    const int cell = (lane & 7)+(lane >> 4)*8;
    const u32 side = ((lane >> 3) & 1)*16;
    const u32 rows_a = shared_address(act)+group*64+side, rows_b = shared_address(grad)+cell*64+side;
    float acc[2][4][4];
    UNROLL for (int m = 0; m < 2; ++m)
        UNROLL for (int n = 0; n < 4; ++n)
            UNROLL for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.f;
    int have = first-width;    // the first cell not yet in the ring
    for (int p = first; p < last; p += CHUNK) {
        const int until = p+CHUNK+width+1;
        for (int j = tid; j < (until-have)*GROUPS*4; j += THREADS) {
            const int q = have+j/(GROUPS*4), octet = c0/8+j%(GROUPS*4);
            uint4 v = make_uint4(0, 0, 0, 0);
#if INPUT == 1
            if (q >= 0 && q < N && M[q])
                v = activation(X[q*(CI/8)+octet], (const float4 *)(Scale+octet*8), (const float4 *)(Bias+octet*8));
#else
            if (q >= 0 && q < N) v = X[q*(CI/8)+octet];
#endif
            act[(q & (RING-1))*GROUPS*4+j%(GROUPS*4)] = v;
        }
        for (int j = tid; j < CHUNK*4; j += THREADS)
            grad[j] = p+j/4 < last ? G[(p+j/4)*(CO/8)+o0/8+j%4] : make_uint4(0, 0, 0, 0);
        have = until;
        __syncthreads();
        UNROLL for (int k = 0; k < CHUNK; k += 16) {
            u32 a[4], b[2][4];
            ldmatrix_t(b[0], rows_b+k*64);
            ldmatrix_t(b[1], rows_b+k*64+32);
            const u32 at = rows_a+((p+k+shift+cell) & (RING-1))*GROUPS*64;
            UNROLL for (int m = 0; m < 2; ++m) {
                ldmatrix_t(a, at+m*32);
                UNROLL for (int n = 0; n < 4; ++n) mma(acc[m][n], a, b[n/2][n%2], b[n/2][2+n%2]);
            }
        }
        __syncthreads();
    }
    UNROLL for (int m = 0; m < 2; ++m)
        UNROLL for (int n = 0; n < 4; ++n)
            UNROLL for (int i = 0; i < 4; ++i) {
                const int c = c0+group*32+m*16+(i/2)*8+(lane >> 2), o = o0+n*8+(lane & 3)*2+i%2;
                Partial[((blockIdx.z*CO+o)*7+tap)*CI+c] = acc[m][n][i];
            }
}
#endif

#if defined LINE || defined LINEGRAD
// The line kernels read v = (Y + Bias[sample])*mask (BIAS 1) or Y*mask (BIAS 0) from a tile of ROWS rows plus five
// halo rows on both sides, 16 channels. Four zero columns after the padding column stop horizontal and diagonal taps
// at the edges; vertical reach is limited by Rows[row] = (sample, lowest, highest row offset inside the sample, 0).
#define STRIDE (WIDTH+4)
#define STEPS ((WIDTH+3)/4)
#define TILE ((ROWS+10)*STRIDE*2)
__device__ __forceinline__ void load_tile(uint4 *tile, const uint4 *Y, const u8 *M, const int4 *Rows, const float *Bias,
                                          int r0, int c0, int rows, int tid, int threads) {
    for (int j = tid; j < TILE; j += threads) {
        const int x = j/2%STRIDE, r = r0-5+j/(2*STRIDE), p = r*WIDTH+x, octet = c0/8+(j & 1);
        uint4 v = make_uint4(0, 0, 0, 0);
        if (x < WIDTH && r >= 0 && r < rows && M[p]) {
            v = Y[p*(C/8)+octet];
#if BIAS
            const float4 *b = (const float4 *)(Bias+Rows[r].x*C+octet*8);
            const float4 l = b[0], h = b[1];
            v.x = bf16x2(low(v.x)+l.x, high(v.x)+l.y), v.y = bf16x2(low(v.y)+l.z, high(v.y)+l.w);
            v.z = bf16x2(low(v.z)+h.x, high(v.z)+h.y), v.w = bf16x2(low(v.w)+h.z, high(v.w)+h.w);
#endif
        }
        tile[j] = v;
    }
}
#endif

#ifdef LINE
// Z[p][c] = v[p][c] + sum over axes a and d = -5..5 of Taps[a][d+5][c]*v[p + d*step(a)][c]. With REVERSE the taps flip
// (d -> -d) and Z is masked: the input gradient of the same layer. Grid (C/16, ceil(rows/ROWS)), one warp per row.
#define THREADS (ROWS*32)
extern "C" __global__ void __launch_bounds__(THREADS)
line(const uint4 *__restrict__ Y, const u8 *__restrict__ M, const int4 *__restrict__ Rows, const float *__restrict__ Bias,
     const float *__restrict__ Taps, u32 *__restrict__ Z, const int rows) {
    __shared__ __align__(16) uint4 tile[TILE];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r0 = blockIdx.y*ROWS, c0 = blockIdx.x*16;
    load_tile(tile, Y, M, Rows, Bias, r0, c0, rows, tid, THREADS);
    __syncthreads();
    const int row = r0+warp, pair = lane & 7, x0 = lane >> 3;    // a lane computes cells x0, x0+4, ... of one channel pair
    if (row >= rows) return;
    const int4 reach = Rows[row];
    const u32 *centre = (const u32 *)tile+((warp+5)*STRIDE+x0)*8+pair;
    float acc[STEPS][2];
    UNROLL for (int s = 0; s < STEPS; ++s) acc[s][0] = low(centre[s*32]), acc[s][1] = high(centre[s*32]);
    UNROLL for (int a = 0; a < 3; ++a)
        UNROLL for (int d = -5; d <= 5; ++d) {
            const int dy = a == 0 ? 0 : a == 1 ? d : -d;
            if (dy < reach.y || dy > reach.z) continue;
            const float2 w = *(const float2 *)(Taps+(a*11+(REVERSE ? 5-d : 5+d))*C+c0+pair*2);
            const int offset = (a == 0 ? d : a == 1 ? d*STRIDE : d*(1-STRIDE))*8;
            UNROLL for (int s = 0; s < STEPS; ++s) {
                const u32 v = centre[s*32+offset];
                acc[s][0] = fmaf(low(v), w.x, acc[s][0]);
                acc[s][1] = fmaf(high(v), w.y, acc[s][1]);
            }
        }
    UNROLL for (int s = 0; s < STEPS; ++s) {
        const int x = x0+s*4, p = row*WIDTH+x;
        if (x >= WIDTH) break;
        const bool keep = !REVERSE || M[p];
        Z[p*(C/2)+c0/2+pair] = keep ? bf16x2(acc[s][0], acc[s][1]) : 0u;
    }
}
#endif

#ifdef LINEGRAD
// Tap gradient of line: Partial[part][3][11][C] = sums over cells p of G[p][c]*v[p + d*step(a)][c], G zero on padding.
// Grid (C/16, slabs) of `tiles` row tiles; warp = axis*4 + stream takes every fourth row of a tile, part = slab*4 +
// stream, so no two warps share an accumulator and the result is reproducible.
#define THREADS 384
extern "C" __global__ void __launch_bounds__(THREADS)
line_grad(const uint4 *__restrict__ Y, const u8 *__restrict__ M, const int4 *__restrict__ Rows, const float *__restrict__ Bias,
          const u32 *__restrict__ G, float *__restrict__ Partial, const int rows, const int tiles) {
    __shared__ __align__(16) uint4 tile[TILE];
    const int tid = threadIdx.x, lane = tid & 31, axis = (tid >> 5)/4, stream = (tid >> 5)%4, c0 = blockIdx.x*16;
    const int pair = lane & 7, x0 = lane >> 3, step = (axis == 0 ? 1 : axis == 1 ? STRIDE : 1-STRIDE)*8;
    float acc[11][2];
    UNROLL for (int i = 0; i < 11; ++i) acc[i][0] = acc[i][1] = 0.f;
    for (int t = 0; t < tiles; ++t) {
        const int r0 = (blockIdx.y*tiles+t)*ROWS;
        if (r0 >= rows) break;
        load_tile(tile, Y, M, Rows, Bias, r0, c0, rows, tid, THREADS);
        __syncthreads();
        for (int i = stream; i < ROWS && r0+i < rows; i += 4) {
            const int4 reach = Rows[r0+i];
            const u32 *centre = (const u32 *)tile+((i+5)*STRIDE+x0)*8+pair;
            const u32 *g = G+((r0+i)*WIDTH+x0)*(C/2)+c0/2+pair;
            for (int x = x0; x < WIDTH; x += 4, centre += 32, g += 4*(C/2)) {
                const float l = low(*g), h = high(*g);
                const u32 *at = centre-5*step;
                UNROLL for (int d = -5; d <= 5; ++d, at += step) {
                    const int dy = axis == 0 ? 0 : axis == 1 ? d : -d;
                    if (dy < reach.y || dy > reach.z) continue;
                    acc[d+5][0] = fmaf(low(*at), l, acc[d+5][0]);
                    acc[d+5][1] = fmaf(high(*at), h, acc[d+5][1]);
                }
            }
        }
        __syncthreads();
    }
    UNROLL for (int i = 0; i < 11; ++i) {
        UNROLL for (int e = 0; e < 2; ++e) {
            acc[i][e] += __shfl_down_sync(0xffffffffu, acc[i][e], 16);
            acc[i][e] += __shfl_down_sync(0xffffffffu, acc[i][e], 8);
        }
        if (lane < 8) {
            float *out = Partial+(((blockIdx.y*4+stream)*3+axis)*11+i)*C+c0+pair*2;
            out[0] = acc[i][0], out[1] = acc[i][1];
        }
    }
}
#endif

#ifdef ACTIVATE
// BACK 0: Y = relu(X*Scale + Bias)*mask; grid ceil(N*C/8/256), one thread per cell and octet of channels.
// BACK 1: its input gradient Y = g*Scale, g = G*[X*Scale + Bias > 0]*mask, and Partial[part][2][C] = sums over cells of g
//         and of g*X; grid (C/8, ceil(N/2048)) blocks of eight parts, one per warp.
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
    if (p < N) Y[at] = M[p] ? activation(X[at], (const float4 *)(Scale+c), (const float4 *)(Bias+c)) : make_uint4(0, 0, 0, 0);
#endif
}
#endif

#ifdef POOL
// Reductions over the masked cells First[s] <= p < First[s+1] of every sample; grid (C/32, samples), 128 threads.
//   MAX 1: Out[s] = [sum of relu(X)/Count[s], max of relu(X)] and Ties[s] = the cells holding each max
//   MAX 0: Out[s] = sum of X
extern "C" __global__ void __launch_bounds__(128)
pool(const uint4 *__restrict__ X, const u8 *__restrict__ M, const int *__restrict__ First, const float *__restrict__ Count,
     float *__restrict__ Out, float *__restrict__ Ties) {
    __shared__ float parts[MAX ? 3 : 1][32][32];
    const int tid = threadIdx.x, octet = tid & 3, stream = tid >> 2, s = blockIdx.y, c0 = blockIdx.x*32;
    float sum[8], top[8], ties[8];
    UNROLL for (int i = 0; i < 8; ++i) sum[i] = top[i] = ties[i] = 0.f;
    for (int p = First[s]+stream; p < First[s+1]; p += 32) {
        if (!M[p]) continue;
        const uint4 v = X[p*(C/8)+c0/8+octet];
        const float x[8] = {low(v.x), high(v.x), low(v.y), high(v.y), low(v.z), high(v.z), low(v.w), high(v.w)};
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
    Out[s*2*C+c0+tid] = total/Count[s], Out[s*2*C+C+c0+tid] = best, Ties[s*C+c0+tid] = held;
#else
    Out[s*C+c0+tid] = total;
#endif
}
#endif

#ifdef POOLGRAD
// Adds the input gradient of pool with MAX 1 to G: G[p][c] += [X > 0]*mask*(D[s][c]/Count[s] + [X == top]*D[s][C+c]/Ties[s][c]),
// where Out holds the tops (a tied max shares its gradient equally). One thread per cell and octet of channels.
extern "C" __global__ void __launch_bounds__(256)
pool_grad(const uint4 *__restrict__ X, const u8 *__restrict__ M, const int4 *__restrict__ Rows, const float *__restrict__ Count,
          const float *__restrict__ Out, const float *__restrict__ Ties, const float *__restrict__ D, uint4 *__restrict__ G,
          const int N, const int width) {
    const int at = blockIdx.x*blockDim.x+threadIdx.x, p = at/(C/8), c0 = at%(C/8)*8;
    if (p >= N || !M[p]) return;
    const int s = Rows[p/width].x;
    const uint4 x4 = X[at], g4 = G[at];
    const u32 x2[4] = {x4.x, x4.y, x4.z, x4.w};
    u32 g2[4] = {g4.x, g4.y, g4.z, g4.w};
    const float share = 1.f/Count[s];
    UNROLL for (int i = 0; i < 4; ++i) {
        float v[2] = {low(x2[i]), high(x2[i])}, g[2] = {low(g2[i]), high(g2[i])};
        UNROLL for (int e = 0; e < 2; ++e)
            if (v[e] > 0.f) {
                const int c = c0+i*2+e;
                g[e] += D[s*2*C+c]*share;
                if (v[e] == Out[s*2*C+C+c]) g[e] += D[s*2*C+C+c]/Ties[s*C+c];
            }
        g2[i] = bf16x2(g[0], g[1]);
    }
    G[at] = make_uint4(g2[0], g2[1], g2[2], g2[3]);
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
    UNROLL for (int i = 0; i < 16; ++i) Out[p*16+i] = bf16x2(f[2*i], f[2*i+1]);
}
#endif

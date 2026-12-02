/* Weight gradient, one slab of output planes at a time (the workspace holds a slab, not the window): a pre-pass re-blocks gy and the three x-shifted views of relu(x) from voxel-major MX4 into per-(channel,
   32 x of an output row) MX4 blocks (the operand quantisation of NETSPEC 3), then a GEMM over those blocks with m16n8k64 mxf4
   MMAs: K = two blocks, A = gy (16 co), B = x (8 ci). One block of 9 warps per SM (per (ci, co) block pair) walks a fixed set of
   row pairs; warp (kz, ky) accumulates the three kx taps of 32 co x 32 ci, its operands staged by cp.async two K-steps deep.
   The per-block partials are summed in block order. */
#include "ultra.h"
#include "wgrad.h"
#include "mx.cuh"
#include <cuda_runtime_api.h>

enum { NCH = 256, GBR = 256, SEG = 64, WST = 5120, SLAB = 48 };

/* Operand tensor: per block b = R nxb + xb (R = z H + y) and 32 channels, 512 B: word w (values 32 xb + 8 w ..) of channel c at
   word ((c & 7) 4 + w) 4 + (c >> 3), so lane (g, t) of an MMA reads channels g, g + 8, g + 16, g + 24 of word t as one uint4;
   then the scale bytes, channel c of the 32 at (c & 7) 4 + (c >> 3). */
__device__ __forceinline__ int perm(int c) { return (c & 7) * 4 + (c >> 3); }
__device__ __forceinline__ void cp_async4(void *s, const void *g, bool ok)
{
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(smem_u32(s)), "l"(g), "r"(ok ? 4 : 0) : "memory");
}

/* CTA = (output row R, segment of SEG x, channel block j): the gy voxels of the segment and the x voxels it sees through the three
   shifts are decoded once into fp32 smem ([x][33]); warp 0 writes gy block j, warps 1 .. 3 the x views kx = 0 .. 2 (shift kx - 1)
   of x block j. Value i of block xb = u[R][32 xb + i + shift] (0 past W or outside), relu'd for x when relu. gy: exact SR with word
   w keyed ((c D + z) H + y) W + 32 xb + 8 w, and the segment sum into gbp[R nseg + seg][c]; x: RN */
/* SK: with the skip mask (sf); without it the kernel is the unmasked one, instruction for instruction */
template <bool SK>
__global__ void __launch_bounds__(128) prep_k(const uint8_t *__restrict__ gy, int co, const uint8_t *__restrict__ x, const uint8_t *__restrict__ x1, int xh,
                                              int ci, int D, int H, int W, int relu,
                                              uint32_t seed, int zx, int Dx, int zg, int Dg, uint8_t *__restrict__ gq, uint8_t *__restrict__ xq,
                                              double *__restrict__ gbp, const uint8_t *__restrict__ sf)
{
    /* the workspace holds planes zx .. zx + Dx - 1 (row Rl of it = row R of the window); gy only of planes zg .. zg + Dg - 1 */
    extern __shared__ float fs[];
    const int nseg = (W + SEG - 1) / SEG, Rl = blockIdx.x / nseg, R = Rl + zx * H, sg = blockIdx.x - Rl * nseg, x0 = sg * SEG, j = blockIdx.y;
    const int nbo = co / 32, nbi = ci / 32, nxb = (W + 31) / 32, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int z = R / H, y = R - z * H;
    const size_t V = (size_t)D * H * W, NB = (size_t)Dx * H * nxb, r0 = (size_t)R * W;
    /* slots of 32 fp32 at stride 33: gy voxel x0 + i at slot i, x voxel x0 - 1 + i at slot SEG + i (0 outside the window), then
       a zero slot */
    const int ngy = j < nbo && z >= zg && z < zg + Dg ? SEG : 0, nxx = j < nbi ? SEG + 2 : 0, zs = (2 * SEG + 2) * 33;
    if (threadIdx.x < 32) fs[zs + threadIdx.x] = 0.f;
    /* every voxel the block reads (x0 - 1 .. x0 + SEG) is in the skip mask or outside the row: zero blocks, nothing decoded */
    const bool dead = SK && sf[(size_t)R * nseg + sg];
    for (int i = threadIdx.x; i < (dead ? 0 : ngy + nxx); i += 128) {
        const bool g = i < ngy;
        const int xx = g ? x0 + i : x0 - 1 + i - ngy;
        float *f = fs + (g ? i : SEG + i - ngy) * 33;
        if (xx < 0 || xx >= W) {
#pragma unroll
            for (int k = 0; k < 32; k++) f[k] = 0.f;
            continue;
        }
        const bool lo = g || j < xh;   /* x: blocks < xh in x, the rest a tensor of their own (x1) */
        const uint8_t *t = g ? gy : lo ? x : x1;
        const size_t v = (size_t)(lo ? j : j - xh) * V + r0 + xx;
        const uint4 q = __ldg((const uint4 *)(t + v * 16));
        const float s = mx_scale(t[(size_t)(g ? nbo : lo ? xh : nbi - xh) * V * 16 + v]);
        const unsigned w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int k = 0; k < 16; k++) {
            float lo, hi;
            e2m1_dec2(w[k >> 2] >> 8 * (k & 3), lo, hi);
            lo *= s; hi *= s;
            f[2 * k] = !g && relu ? fmaxf(lo, 0.f) : lo;
            f[2 * k + 1] = !g && relu ? fmaxf(hi, 0.f) : hi;
        }
    }
    __syncthreads();
    const bool isg = warp == 0;
    if (isg ? !ngy : !nxx) return;
    const int xs = isg ? 0 : warp - 2, C = isg ? co : ci, c = j * 32 + lane;
    const int so = isg ? -x0 * 33 : (SEG - x0 + 1) * 33;
    uint8_t *o = isg ? gq : xq + (size_t)(warp - 1) * NB * ci * 17;
    float sum = 0.f;   /* the segment sum of gy: 64 values in fp32, in whatever order fast math leaves (e2m1 values: exact in any order
                          while the voxel scales of a segment span less than 2^13, else within 64 ulp of the sum of their magnitudes); double from the segments on. fp64 here costs 45 % of a training step */
    for (int xb = x0 / 32; xb < nxb && xb < (x0 + SEG) / 32; xb++) {
        const int lim = W - 32 * xb;   /* values i >= lim are past W: the zero slot */
        if (dead) {
            unsigned *ow = (unsigned *)(o + (((size_t)Rl * nxb + xb) * C + j * 32) * 16);
#pragma unroll
            for (int k = 0; k < 4; k++) ow[((lane & 7) * 4 + k) * 4 + (lane >> 3)] = 0u;
            o[NB * C * 16 + ((size_t)Rl * nxb + xb) * C + j * 32 + perm(lane)] = (uint8_t)(mx_exp(0.f) + 127);
            continue;
        }
        float v[32];
        unsigned am = 0;
#pragma unroll
        for (int i = 0; i < 32; i++) {
            const int xx = 32 * xb + i, xi = xx + xs;
            const float f = fs[(i < lim ? so + xi * 33 : zs) + lane];
            if (isg) sum += f;
            v[i] = f;
            am = amax_u(am, f);
        }
        const int e = mx_exp(__uint_as_float(am));
        const float m = exp2i(-e);
        const size_t b = (size_t)Rl * nxb + xb;
        unsigned *ow = (unsigned *)(o + (b * C + j * 32) * 16);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            if (isg) {
                uint32_t hh[4];
                sr_hash4(seed, (((uint64_t)c * D + z) * H + y) * W + 32 * xb + 8 * k, hh);
                ow[((lane & 7) * 4 + k) * 4 + (lane >> 3)] = sr_e2m1_word(v + 8 * k, m, hh);
            } else ow[((lane & 7) * 4 + k) * 4 + (lane >> 3)] = cvt_e2m1x8(v + 8 * k, m);
        }
        o[NB * C * 16 + b * C + j * 32 + perm(lane)] = (uint8_t)(e + 127);
    }
    if (isg) gbp[((size_t)(R - zg * H) * nseg + sg) * co + c] = (double)sum;
}

/* The skip mask of a grid as the weight gradient reads it (wgrad_mask; once per window and level):
   fl[group], group = a pair of rows (z, 2 yp), (z, 2 yp + 1) as wg_k walks them: bit s = the gy blocks of its K-step s (entries 2 s,
   2 s + 1 of its blocks in row order) are all masked: gy is zero there and the product skips the step (rows of more than 32 steps,
   W > 1024: no step is skipped);
   then sf[row R][segment of SEG x] = every voxel prep_k's block reads there (x0 - 1 .. x0 + SEG) is masked or outside the row */
__global__ void gflag_k(const uint8_t *__restrict__ mk, int D, int H, int W, int nxb, unsigned *__restrict__ fl)
{
    const int gi = blockIdx.x * blockDim.x + threadIdx.x, gpp = (H + 1) / 2;
    if (gi >= D * gpp) return;
    const int z = gi / gpp, y = 2 * (gi - z * gpp), ne = min(2, H - y) * nxb;
    unsigned w = 0;
    for (int e = 0; e < ne && ne <= 64; e += 2) {
        unsigned a = 1;
        for (int q = e; a && q < e + 2 && q < ne; q++) {
            const size_t r = ((size_t)z * H + y + q / nxb) * W;
            for (int x = 32 * (q % nxb); a && x < 32 * (q % nxb) + 32 && x < W; x++) a &= mk[r + x] != 0;
        }
        w |= a << (e >> 1);
    }
    fl[gi] = w;
}
__global__ void sflag_k(const uint8_t *__restrict__ mk, size_t rows, int W, uint8_t *__restrict__ sf)
{
    const int nseg = (W + SEG - 1) / SEG;
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * nseg) return;
    const size_t R = i / nseg;
    const int x0 = (int)(i - R * nseg) * SEG;
    unsigned a = 1;
    for (int x = max(x0 - 1, 0); a && x <= x0 + SEG && x < W; x++) a &= mk[R * W + x] != 0;
    sf[i] = (uint8_t)a;
}
static size_t mgroups(const int n[3]) { return (size_t)n[0] * ((n[1] + 1) / 2); }
ULTRA_C size_t wgrad_maskbytes(const int n[3]) { return mgroups(n) * 4 + (size_t)n[0] * n[1] * ((n[2] + SEG - 1) / SEG); }
ULTRA_C void wgrad_mask(const uint8_t *mk, const int n[3], void *wm)
{
    gflag_k<<<(unsigned)((mgroups(n) + 255) / 256), 256>>>(mk, n[0], n[1], n[2], (n[2] + 31) / 32, (unsigned *)wm);
    const size_t rows = (size_t)n[0] * n[1];
    sflag_k<<<(unsigned)((rows * ((n[2] + SEG - 1) / SEG) + 255) / 256), 256>>>(mk, rows, n[2], (uint8_t *)wm + mgroups(n) * 4);
}
/* part[chunk][co blk][ci blk][27][32 ci][32 co] */
/* D output planes, plane z of them = plane z + zo of the workspace's Dx */
/* SK: with the skip mask (fl) */
template <bool SK>
__global__ void __launch_bounds__(288, 1) wg_k(const uint8_t *__restrict__ gq, int Co, const uint8_t *__restrict__ xq, int C, int D, int H,
                                               int nxb, int nch, int zo, int Dx, float *__restrict__ part, const unsigned *__restrict__ fl)
{
    extern __shared__ __align__(16) uint8_t wsm[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int dz = warp / 3 - 1, dy = warp % 3 - 1, cbi = blockIdx.y, cbo = blockIdx.z;
    const int NB = Dx * H * nxb;
    const uint8_t *ga = gq + cbo * 512 + lane * 16, *gs = gq + (size_t)NB * Co * 16 + cbo * 32 + g * 4;
    const uint8_t *xa[3], *xs[3];
#pragma unroll
    for (int k = 0; k < 3; k++) {
        xa[k] = xq + (size_t)k * NB * C * 17 + cbi * 512 + lane * 16;
        xs[k] = xq + (size_t)k * NB * C * 17 + (size_t)NB * C * 16 + cbi * 32 + g * 4;
    }
    /* groups = pairs of output rows of one plane, planes in order, so the three planes an input plane serves (kz) come one
       after another while it is in L2; block c takes groups c, c + nch, .. */
    const int gpp = (H + 1) / 2, ng = D * gpp;
    int gi = blockIdx.x, z = 0, y = 0, xb = 0, e = 0, ne = 0;
    unsigned gm = 0;   /* the group's K-steps from the next on that have only masked gy (gflag_k), bit 0 the next */
    auto group = [&]() {
        if (gi >= ng) return;
        z = gi / gpp; y = 2 * (gi - z * gpp); xb = 0; e = 0; ne = min(2, H - y) * nxb;
        if constexpr (SK) gm = fl[gi];
    };
    group();
    /* past the K-steps whose gy blocks are all in the skip mask (zero products); the same for every warp of every block */
    auto skip = [&]() {
        if constexpr (!SK) {
            if (e >= ne) { gi += nch; group(); }
        } else while (gi < ng) {
            if (e >= ne) { gi += nch; group(); continue; }
            if (!(gm & 1u)) break;
            if (++xb == nxb) { xb = 0; y++; }
            if (e + 1 < ne && ++xb == nxb) { xb = 0; y++; }
            e += 2;
            gm >>= 1;
        }
    };
    skip();
    auto next = [&]() {   /* the input block of entry (z, y, xb) under this warp's (dz, dy), or -1; advance the entry */
        const int zz = z + zo + dz, yy = y + dy, b = zz >= 0 && zz < Dx && yy >= 0 && yy < H ? (zz * H + yy) * nxb + xb : -1;
        if (++xb == nxb) { xb = 0; y++; }
        return b;
    };
    /* two stages per warp of the K-step operands, each lane's own: uint4 slots A0 A1 B00 B01 B10 B11 B20 B21 at k 512 + 16 lane,
       u32 slots S0 S1 T00 .. T21 at 4096 + k 128 + 4 lane */
    uint8_t *my = wsm + warp * 2 * WST;
    auto issue = [&](int st) {   /* the K-step of entries e, e + 1 of the group */
        const bool e1 = e + 1 < ne;
        const int a0 = ((z + zo) * H + y) * nxb + xb, b0 = next(), a1 = ((z + zo) * H + y) * nxb + xb, b1 = e1 ? next() : -1;
        uint8_t *q = my + st * WST;
        cp_async16(q + lane * 16, ga + (size_t)a0 * Co * 16, true);
        cp_async16(q + 512 + lane * 16, ga + (size_t)a1 * Co * 16, e1);
        cp_async4(q + 4096 + lane * 4, gs + (size_t)a0 * Co, true);
        cp_async4(q + 4096 + 128 + lane * 4, gs + (size_t)a1 * Co, e1);
#pragma unroll
        for (int k = 0; k < 6; k++) {
            const int bk = k & 1 ? b1 : b0;
            cp_async16(q + (2 + k) * 512 + lane * 16, xa[k >> 1] + (size_t)(bk < 0 ? 0 : bk) * C * 16, bk >= 0);
            cp_async4(q + 4096 + (2 + k) * 128 + lane * 4, xs[k >> 1] + (size_t)(bk < 0 ? 0 : bk) * C, bk >= 0);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        e += 2;
        if constexpr (SK) gm >>= 1;
        skip();
    };
    float acc[3][2][4][4];
#pragma unroll
    for (int a = 0; a < 3; a++)
#pragma unroll
        for (int m = 0; m < 2; m++)
#pragma unroll
            for (int q = 0; q < 4; q++)
#pragma unroll
                for (int k = 0; k < 4; k++) acc[a][m][q][k] = 0.f;
    bool more = gi < ng;
    if (more) issue(0);
    for (int st = 0; more; st ^= 1) {   /* the next K-step's copies are in flight during this one's MMAs */
        more = gi < ng;
        if (more) {
            issue(st ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        const uint8_t *q = my + st * WST;
        const uint4 A0 = *(const uint4 *)(q + lane * 16), A1 = *(const uint4 *)(q + 512 + lane * 16);
        const unsigned S0 = *(const unsigned *)(q + 4096 + lane * 4), S1 = *(const unsigned *)(q + 4096 + 128 + lane * 4);
        const unsigned a[2][4] = {{A0.x, A0.y, A1.x, A1.y}, {A0.z, A0.w, A1.z, A1.w}};
        const unsigned sa[2] = {__byte_perm(S0, S1, (t & 1) | ((t & 1) + 4) << 4), __byte_perm(S0, S1, (2 + (t & 1)) | (6 + (t & 1)) << 4)};
#pragma unroll
        for (int kx = 0; kx < 3; kx++) {
            const uint4 B0 = *(const uint4 *)(q + (2 + 2 * kx) * 512 + lane * 16), B1 = *(const uint4 *)(q + (3 + 2 * kx) * 512 + lane * 16);
            const unsigned T0 = *(const unsigned *)(q + 4096 + (2 + 2 * kx) * 128 + lane * 4), T1 = *(const unsigned *)(q + 4096 + (3 + 2 * kx) * 128 + lane * 4);
            const unsigned b[4][2] = {{B0.x, B1.x}, {B0.y, B1.y}, {B0.z, B1.z}, {B0.w, B1.w}};
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const unsigned sb = __byte_perm(T0, T1, nt | (nt + 4) << 4);
#pragma unroll
                for (int m = 0; m < 2; m++) mma_f4<0, 0, 0, 0>(acc[kx][m][nt], a[m], b[nt], sa[m], sb);
            }
        }
    }
    float *P = part + (((size_t)blockIdx.x * gridDim.z + cbo) * gridDim.y + cbi) * 27 * 1024;
#pragma unroll
    for (int kx = 0; kx < 3; kx++)
#pragma unroll
        for (int m = 0; m < 2; m++)
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int k = 0; k < 4; k++)
                    P[(warp * 3 + kx) * 1024 + (nt * 8 + 2 * t + (k & 1)) * 32 + m * 16 + g + 8 * (k >> 1)] = acc[kx][m][nt][k];
}

__global__ void wred_k(const float *__restrict__ part, int C, int Co, int nch, int add, float *__restrict__ G)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 27 * C * Co) return;
    const int co = i % Co, ci = i / Co % C, tp = i / Co / C, nbi = C / 32, nbo = Co / 32;
    const size_t o = (((size_t)(co / 32) * nbi + ci / 32) * 27 + tp) * 1024 + (ci % 32) * 32 + co % 32, st = (size_t)nbo * nbi * 27 * 1024;
    float s = 0.f;
    for (int k = 0; k < nch; k++) s += part[o + k * st];
    G[i] = add ? G[i] + s : s;
}
/* gbq[j][c] = sum of rows j GBR .. j GBR + GBR - 1; then gb[c] = sum over j (32 channels per block) */
__global__ void gbr_k(const double *__restrict__ gbp, int Co, int rows, double *__restrict__ gbq)
{
    const int c = blockIdx.y * 32 + threadIdx.x, j = blockIdx.x;
    double s = 0;
    for (int r = j * GBR; r < rows && r < (j + 1) * GBR; r++) s += gbp[(size_t)r * Co + c];
    gbq[(size_t)j * Co + c] = s;
}
__global__ void gbs_k(const double *__restrict__ gbq, int Co, int nj, int add, double *__restrict__ gb)
{
    const int c = blockIdx.x * 32 + threadIdx.x;
    double s = 0;
    for (int j = 0; j < nj; j++) s += gbq[(size_t)j * Co + c];
    gb[c] = add ? gb[c] + s : s;
}

/* blocks of the GEMM per (ci, co) block pair: one wave over the SMs (fixed per device model), at most NCH partials in all
   unless there are more pairs than that */
static int nchunk(int ci, int co)
{
    static int nsm[64];
    int dev;
    GPU_CK(cudaGetDevice(&dev));
    if (!nsm[dev]) GPU_CK(cudaDeviceGetAttribute(&nsm[dev], cudaDevAttrMultiProcessorCount, dev));
    const int p = ci / 32 * (co / 32), k = (nsm[dev] < NCH ? nsm[dev] : NCH) / p;
    return k < 1 ? 1 : k;
}
/* Slabs: at most SLAB output planes each, the workspace holding them and one input plane either side (prepared again by the
   next slab: 2 / SLAB more pre-pass work). Measured, training step at 256^3 on a PRO 6000 slice: one slab 340 ms, 96 planes 343,
   48 planes 341 - 346, 24 planes 348; the weight gradients alone at 288^3: 11 planes + 4 %, 5 planes + 15 % */
typedef struct { int ns, Dg, Dx; size_t NB, rows; } slabs;   /* count, output planes, workspace planes, their blocks and gy segments */
static slabs plan(int ci, int co, const int n[3])
{
    (void)ci; (void)co;
    slabs p;
    p.ns = (n[0] + SLAB - 1) / SLAB;
    p.Dg = (n[0] + p.ns - 1) / p.ns;
    p.Dx = p.Dg + 2 < n[0] ? p.Dg + 2 : n[0];
    p.NB = (size_t)p.Dx * n[1] * ((n[2] + 31) / 32);
    p.rows = (size_t)p.Dg * n[1] * ((n[2] + SEG - 1) / SEG);
    return p;
}
typedef struct { uint8_t *gq, *xq; double *gbp, *gbq; float *part; } wsp;
static wsp split(void *ws, int ci, int co, const slabs *p)
{
    wsp w;
    w.gq = (uint8_t *)ws;
    w.xq = w.gq + ((p->NB * co * 17 + 255) & ~(size_t)255);
    w.gbp = (double *)(w.xq + ((3 * p->NB * ci * 17 + 255) & ~(size_t)255));
    w.gbq = w.gbp + p->rows * co;
    w.part = (float *)(w.gbq + (p->rows + GBR - 1) / GBR * co);
    return w;
}
/* slab s: output planes zg .. zg + Dg - 1, workspace planes zx .. zx + Dx - 1 */
static void slab(const slabs *p, const int n[3], int s, int *zg, int *Dg, int *zx, int *Dx)
{
    *zg = s * p->Dg;
    *Dg = *zg + p->Dg < n[0] ? p->Dg : n[0] - *zg;
    *zx = *zg ? *zg - 1 : 0;
    *Dx = (*zg + *Dg + 1 < n[0] ? *zg + *Dg + 1 : n[0]) - *zx;
}
ULTRA_C int wgrad_slabs(int ci, int co, const int n[3]) { return plan(ci, co, n).ns; }
ULTRA_C size_t wgrad_ws(int ci, int co, const int n[3])
{
    const slabs q = plan(ci, co, n);
    const size_t p = (size_t)(ci / 32) * (co / 32);
    return q.NB * co * 17 + 3 * q.NB * ci * 17 + (q.rows + (q.rows + GBR - 1) / GBR) * co * 8 + (p > NCH ? p : NCH) * 27 * 4096 + 1024;
}
ULTRA_C void wgrad_prep(const uint8_t *gy, int co, const uint8_t *x, const uint8_t *x1, int xh, int ci, int relu, const int n[3], uint32_t seed,
                        void *ws, int s, const void *wm)
{
    const slabs p = plan(ci, co, n);
    const wsp w = split(ws, ci, co, &p);
    int zg, Dg, zx, Dx;
    slab(&p, n, s, &zg, &Dg, &zx, &Dx);
    const dim3 gr((unsigned)(Dx * n[1] * ((n[2] + SEG - 1) / SEG)), (unsigned)(co > ci ? co / 32 : ci / 32));
    const size_t sm = ((2 * SEG + 2) * 33 + 32) * 4;
    if (wm) prep_k<true><<<gr, 128, sm>>>(gy, co, x, x1, xh ? xh / 32 : ci / 32, ci, n[0], n[1], n[2], relu, seed, zx, Dx, zg, Dg, w.gq, w.xq, w.gbp,
                                         (const uint8_t *)wm + mgroups(n) * 4);
    else prep_k<false><<<gr, 128, sm>>>(gy, co, x, x1, xh ? xh / 32 : ci / 32, ci, n[0], n[1], n[2], relu, seed, zx, Dx, zg, Dg, w.gq, w.xq, w.gbp, nullptr);
}
ULTRA_C void wgrad_mm(int co, int ci, const int n[3], void *ws, float *G, double *gb, int s, const void *wm)
{
    const slabs p = plan(ci, co, n);
    const wsp w = split(ws, ci, co, &p);
    int zg, Dg, zx, Dx;
    slab(&p, n, s, &zg, &Dg, &zx, &Dx);
    const int H = n[1], rows = Dg * H * ((n[2] + SEG - 1) / SEG), nj = (rows + GBR - 1) / GBR, nch = nchunk(ci, co);
    static int attr[64];
    int dev;
    GPU_CK(cudaGetDevice(&dev));
    if (!attr[dev]) {
        GPU_CK(cudaFuncSetAttribute((const void *)wg_k<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 18 * WST));
        GPU_CK(cudaFuncSetAttribute((const void *)wg_k<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 18 * WST));
    }
    attr[dev] = 1;
    const dim3 gr((unsigned)nch, (unsigned)(ci / 32), (unsigned)(co / 32));
    if (wm) wg_k<true><<<gr, 288, 18 * WST>>>(w.gq, co, w.xq, ci, Dg, H, (n[2] + 31) / 32, nch, zg - zx, Dx, w.part, (const unsigned *)wm + (size_t)zg * ((H + 1) / 2));
    else wg_k<false><<<gr, 288, 18 * WST>>>(w.gq, co, w.xq, ci, Dg, H, (n[2] + 31) / 32, nch, zg - zx, Dx, w.part, nullptr);
    wred_k<<<(unsigned)((27 * ci * co + 255) / 256), 256>>>(w.part, ci, co, nch, s > 0, G);
    gbr_k<<<dim3((unsigned)nj, (unsigned)(co / 32)), 32>>>(w.gbp, co, rows, w.gbq);
    gbs_k<<<(unsigned)(co / 32), 32>>>(w.gbq, co, nj, s > 0, gb);
}

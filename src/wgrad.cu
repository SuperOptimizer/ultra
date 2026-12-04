/* Weight gradient, one slab of output planes at a time (the workspace holds a slab, not the window): a pre-pass re-blocks gy and
   the three x-shifted views of relu(x) from voxel-major MX4 into per-(channel, 32 x of an output row) MX4 blocks (the operand
   quantisation of NETSPEC 3), stored as pairs of blocks along x, then a GEMM over those pairs with m16n8k64 mxf4 MMAs: K = one
   pair, A = gy (16 co), B = x (8 ci); per (ci, co) block pair a wave of CTAs sweeps columns of rows (wg_k). The per-CTA
   partials are summed in CTA order. */
#include "ultra.h"
#include "wgrad.h"
#include "mx.cuh"
#include <cuda_runtime_api.h>
#include <stdlib.h>

/* wg_k's unit depth in planes and prefetch distance in rows (smem: (3 + PD) (LZ + 2) 3 + (1 + PD) LZ pairs of 1088 B) */
#ifndef WG_NCH
#define WG_NCH 512   /* partials at most (with more block pairs: one each); 27 x 4 KiB each */
#endif
#ifndef WG_LZ
#define WG_LZ 4
#endif
#ifndef WG_PD
#define WG_PD 1
#endif
enum { NCH = WG_NCH, GBR = 2048, SEG = 64, SLAB = 48 };

/* Operand tensor: per pair b2 = R np + p (R = z H + y, np = ceil(W / 64)) of 32-x blocks xb = 2 p + h and 32 channels, 1024 B
   then (after all pairs) 64 scale bytes. Word w (values 32 xb + 8 w ..) of channel c, lane L = (c & 7) 4 + w, slot q = c >> 3:
   u32 (q >> 1) 128 + 4 L + (gy) 2 h + (q & 1), (x) 2 (q & 1) + h. So lane (g, t) of an MMA reads its whole A fragment of m-tile
   m (rows g, g + 8 of 16 m .., both blocks) as the uint4 at 512 m + 16 lane, and the B fragments of n-tiles 2 j, 2 j + 1 as the
   uint4 at 512 j + 16 lane. Scale byte of channel c of block h at 32 h + (c & 7) 4 + (c >> 3). */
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
                                              uint32_t seed, int Dk, int zo, int zx, int Dx, int zg, int Dg, uint8_t *__restrict__ gq, uint8_t *__restrict__ xq,
                                              double *__restrict__ gbp, const uint8_t *__restrict__ sf, int s2wl)
{
    /* the workspace holds planes zx .. zx + Dx - 1 (row Rl of it = row R of the window); gy only of planes zg .. zg + Dg - 1 */
    extern __shared__ float fs[];
    const int nseg = (W + SEG - 1) / SEG, Rl = blockIdx.x / nseg, R = Rl + zx * H, sg = blockIdx.x - Rl * nseg, x0 = sg * SEG, j = blockIdx.y;
    const int nbo = co / 32, nbi = ci / 32, np = (W + 63) / 64, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int z = R / H, y = R - z * H;
    const size_t V = (size_t)D * H * W, NB = (size_t)Dx * H * 2 * np, r0 = (size_t)R * W;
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
    /* stride-2 e_la: view kx = 2 is never multiplied, kx = 0 only for phases with the x sub-voxel bit (wg_k kxm): not written */
    if (!isg && s2wl && (warp == 3 || (warp == 1 && !((j / s2wl) & 1)))) return;
    const int xs = isg ? 0 : warp - 2, C = isg ? co : ci, c = j * 32 + lane;
    const int so = isg ? -x0 * 33 : (SEG - x0 + 1) * 33;
    uint8_t *o = isg ? gq : xq + (size_t)(warp - 1) * NB * ci * 17;
    float sum = 0.f;   /* the segment sum of gy: 64 values in fp32, in whatever order fast math leaves (e2m1 values: exact in any order
                          while the voxel scales of a segment span less than 2^13, else within 64 ulp of the sum of their magnitudes); double from the segments on. fp64 here costs 45 % of a training step */
    for (int xb = x0 / 32; xb < 2 * np && xb < (x0 + SEG) / 32; xb++) {   /* (a block past W, the second of a pair: zeros) */
        const int lim = W - 32 * xb;   /* values i >= lim are past W: the zero slot */
        /* pair b2 = Rl np + xb / 2, half h = xb & 1: word k of lane L = (c & 7) 4 + k, slot q = c >> 3, at u32 (q >> 1) 128 + L 4 +
           (gy) h 2 + (q & 1), (x) (q & 1) 2 + h; the scale byte at h 32 + perm(c) of the pair's 64 */
        const size_t b2 = (size_t)Rl * np + (xb >> 1);
        const int h = xb & 1, q = lane >> 3;
        unsigned *ow = (unsigned *)(o + (b2 * C + j * 32) * 32) + (q >> 1) * 128 + (isg ? h * 2 + (q & 1) : (q & 1) * 2 + h);
        uint8_t *os = o + NB * C * 16 + (b2 * C + j * 32) * 2 + h * 32 + perm(lane);
        if (dead) {
#pragma unroll
            for (int k = 0; k < 4; k++) ow[((lane & 7) * 4 + k) * 4] = 0u;
            *os = (uint8_t)(mx_exp(0.f) + 127);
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
#pragma unroll
        for (int k = 0; k < 4; k++) {
            if (isg) {
                uint32_t hh[4];
                sr_hash4(seed, (((uint64_t)c * Dk + z + zo) * H + y) * W + 32 * xb + 8 * k, hh);   /* the larger window's (Dk, zo) */
                ow[((lane & 7) * 4 + k) * 4] = sr_e2m1_word(v + 8 * k, m, hh);
            } else ow[((lane & 7) * 4 + k) * 4] = cvt_e2m1x8(v + 8 * k, m);
        }
        *os = (uint8_t)(e + 127);
    }
    if (isg) gbp[((size_t)(R - zg * H) * nseg + sg) * co + c] = (double)sum;
}

/* The skip mask of a grid as the weight gradient reads it (wgrad_mask; once per window and level): bf (below), then
   sf[row R][segment of SEG x] = every voxel prep_k's block reads there (x0 - 1 .. x0 + SEG) is masked or outside the row */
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
static size_t mseg(const int n[3]) { return (size_t)n[0] * n[1] * ((n[2] + SEG - 1) / SEG); }
static size_t mpairs(const int n[3]) { return (size_t)n[0] * n[1] * ((n[2] + 63) / 64); }
/* bf[(z H + y) np + p] = the 64 x of pair p of row (z, y) are all masked (or past W): gy is zero there and the GEMM skips them */
__global__ void bflag_k(const uint8_t *__restrict__ mk, size_t rows, int W, int np, uint8_t *__restrict__ bf)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * np) return;
    const size_t R = i / np;
    const int x0 = (int)(i - R * np) * 64;
    unsigned a = 1;
    for (int x = x0; a && x < x0 + 64 && x < W; x++) a &= mk[R * W + x] != 0;
    bf[i] = (uint8_t)a;
}
ULTRA_C size_t wgrad_maskbytes(const int n[3]) { return mseg(n) + mpairs(n); }
ULTRA_C void wgrad_mask(const uint8_t *mk, const int n[3], void *wm)
{
    const size_t rows = (size_t)n[0] * n[1];
    const int np = (n[2] + 63) / 64;
    sflag_k<<<(unsigned)((rows * ((n[2] + SEG - 1) / SEG) + 255) / 256), 256>>>(mk, rows, n[2], (uint8_t *)wm);
    bflag_k<<<(unsigned)((rows * np + 255) / 256), 256>>>(mk, rows, n[2], np, (uint8_t *)wm + mseg(n));
}

/* The GEMM: G[t][ci][co] partials from the operand pairs, the operands staged once per CTA.
   A unit is a column of the slab: LZ output planes z0 .. z0 + LZ - 1, one pair p of 32-x blocks (64 x, one K-step of
   m16n8k64), rows y0 .. y1 - 1, swept in y. The CTA keeps a ring of x rows in smem (slot of row r: the three kx views of the
   pairs (z0 - 1 + i, r, p), i = 0 .. LZ + 1) and a ring of gy rows ((z0 + i, r, p), i < LZ). Step y multiplies gy row y with
   x rows y - 1 .. y + 1. Warp (kz, ky, h) takes x row y + ky - 1 at planes + kz - 1, the three kx and n-tiles 2 h, 2 h + 1:
   18 warps, so the 4 schedulers of an SM get 4 or 5 each (9 warps gave one of them 3 and the others 2: -26 % measured).
   Per y step a CTA reads (LZ + 2) 3 x pairs and LZ gy pairs from L2 for 216 LZ MMAs (the former GEMM: every warp its own
   copies, 9 reads of each gy block). The pair layout gives each lane its A and B fragments as whole uint4s (no register moves).
   Rows are loaded PD steps ahead (cp.async). Partials: part[chunk][co blk][ci blk][27][32 ci][32 co]. */
enum { LZ = WG_LZ, PD = WG_PD, XSL = 3 + PD, GSL = 1 + PD, BLK = 1088, XROW = (LZ + 2) * 3 * BLK, GROW = LZ * BLK, NCP = XROW / 16 + GROW / 16 };
enum { WG_SM = XSL * XROW + GSL * GROW, WG_T = 576 };
static_assert(WG_SM <= 99 * 1024, "wg_k: more smem than a CTA may have on sm_120");
template <bool SK>
__global__ void __launch_bounds__(576, 1) wg_k(const uint8_t *__restrict__ gq, int Co, const uint8_t *__restrict__ xq, int C, int D, int H,
                                               int np, int nch, int zo, int Dx, int ys_len, float *__restrict__ part, const uint8_t *__restrict__ bf, int s2wl)
{
    extern __shared__ __align__(16) uint8_t wsm[];
    uint8_t *xs = wsm, *gs = wsm + XSL * XROW;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int w9 = warp % 9, nh = warp / 9, dz = w9 / 3 - 1, dy = w9 % 3 - 1, cbi = blockIdx.y, cbo = blockIdx.z;
    const size_t NB = (size_t)Dx * H * 2 * np;   /* blocks of the workspace (two a pair) */
    const uint8_t *gd = gq + (size_t)cbo * 1024, *gsc = gq + NB * Co * 16 + cbo * 64;
    const uint8_t *xd = xq + (size_t)cbi * 1024, *xsc = xq + NB * C * 16 + cbi * 64;
    const size_t vst = NB * C * 17;   /* between the kx views */
    const int nzs = (D + LZ - 1) / LZ, nys = (H + ys_len - 1) / ys_len, nu = nzs * nys * np;
    /* stride-2 e_la: the warp's live kx of its (dz, dy) for the input block's phase s (gpack.cu GPK_S2: per axis index 2 dead, index 0
       live only with the sub-voxel bit) */
    unsigned kxm = 7u;
    const unsigned kxv = s2wl ? 2u | ((unsigned)(cbi / s2wl) & 1u) : 7u;   /* the x views any warp multiplies */
    if (s2wl) {
        const int s = cbi / s2wl, d0 = dz + 1, d1 = dy + 1;
        const bool ok = d0 != 2 && (d0 || (s >> 2 & 1)) && d1 != 2 && (d1 || (s >> 1 & 1));
        kxm = ok ? (2u | (s & 1u)) : 0u;
    }
    float acc[3][2][2][4];   /* kx, m, n-tile 2 nh + j */
#pragma unroll
    for (int a = 0; a < 3; a++)
#pragma unroll
        for (int m = 0; m < 2; m++)
#pragma unroll
            for (int q = 0; q < 2; q++)
#pragma unroll
                for (int k = 0; k < 4; k++) acc[a][m][q][k] = 0.f;
    for (int u = blockIdx.x; u < nu; u += nch) {
        const int p = u % np, ysg = u / np % nys, zsg = u / np / nys, z0 = zsg * LZ, y0 = ysg * ys_len, y1 = min(H, y0 + ys_len);
        /* load r: x row r into its slot, gy row r - 1 into its slot (zeros outside the window / the slab's planes); x rows past y1
           and gy rows outside y0 .. y1 - 1 are not needed and not loaded */
        auto load = [&](int r) {
            const bool lx = r <= y1, lg = r - 1 >= y0 && r - 1 < y1;
            uint8_t *xr = xs + ((r + XSL) % XSL) * XROW, *gr = gs + ((r - 1 + GSL) % GSL) * GROW;
            for (int i = threadIdx.x; i < NCP; i += WG_T) {
                if (i < XROW / 16) {
                    if (!lx) continue;
                    const int bk = i / 68, w = i - bk * 68, pl = bk / 3, k = bk - pl * 3, zw = z0 - 1 + pl + zo;
                    if (!(kxv >> k & 1)) continue;   /* a view no warp multiplies (stride-2 e_la) */
                    const bool ok = r >= 0 && r < H && zw >= 0 && zw < Dx;
                    const size_t b2 = ok ? ((size_t)zw * H + r) * np + p : 0;
                    const uint8_t *src = w < 64 ? xd + k * vst + b2 * C * 32 + w * 16 : xsc + k * vst + b2 * C * 2 + (w - 64) * 16;
                    cp_async16(xr + bk * BLK + w * 16, src, ok);
                } else {
                    if (!lg) break;
                    const int jj = i - XROW / 16, bk = jj / 68, w = jj - bk * 68, z = z0 + bk, rr = r - 1;
                    const bool ok = z < D;
                    const size_t b2 = ok ? ((size_t)(z + zo) * H + rr) * np + p : 0;
                    const uint8_t *src = w < 64 ? gd + b2 * Co * 32 + w * 16 : gsc + b2 * Co * 2 + (w - 64) * 16;
                    cp_async16(gr + bk * BLK + w * 16, src, ok);
                }
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        };
        __syncthreads();   /* the previous unit's last step is done with every slot */
        for (int r = y0 - 1; r <= y0 + PD; r++) load(r);   /* x rows y0 - 1 .. y0 + PD, gy rows .. y0 + PD - 1 */
        for (int y = y0; y < y1; y++) {
            asm volatile("cp.async.wait_group %0;\n" :: "n"(PD - 1) : "memory");   /* load(y + 1) is in */
            __syncthreads();
            load(y + PD + 1);
            if constexpr (SK) {
                bool skip = true;
                for (int i = 0; i < LZ && z0 + i < D; i++) skip = skip && bf[((size_t)(z0 + i) * H + y) * np + p];
                if (skip) continue;
            }
            if (!kxm) continue;   /* every tap of the warp dead (stride-2 e_la) */
            const uint8_t *xr = xs + ((y + dy + XSL) % XSL) * XROW + lane * 16, *gr = gs + (y % GSL) * GROW + lane * 16;
#pragma unroll
            for (int i = 0; i < LZ; i++) {
                const uint8_t *ap = gr + i * BLK;
                const uint4 A0 = *(const uint4 *)ap, A1 = *(const uint4 *)(ap + 512);
                const unsigned S0 = *(const unsigned *)(ap - lane * 16 + 1024 + g * 4), S1 = *(const unsigned *)(ap - lane * 16 + 1056 + g * 4);
                const unsigned a[2][4] = {{A0.x, A0.y, A0.z, A0.w}, {A1.x, A1.y, A1.z, A1.w}};
                const unsigned sa[2] = {__byte_perm(S0, S1, (t & 1) | ((t & 1) + 4) << 4), __byte_perm(S0, S1, (2 + (t & 1)) | (6 + (t & 1)) << 4)};
                const uint8_t *bp = xr + ((i + dz + 1) * 3) * BLK;
#pragma unroll
                for (int kx = 0; kx < 3; kx++) {
                    if (!(kxm >> kx & 1)) continue;
                    const uint4 B = *(const uint4 *)(bp + kx * BLK + nh * 512);
                    const unsigned T0 = *(const unsigned *)(bp - lane * 16 + kx * BLK + 1024 + g * 4), T1 = *(const unsigned *)(bp - lane * 16 + kx * BLK + 1056 + g * 4);
                    const unsigned b[2][2] = {{B.x, B.y}, {B.z, B.w}};
#pragma unroll
                    for (int jn = 0; jn < 2; jn++) {
                        const int nt = 2 * nh + jn;
                        const unsigned sb = __byte_perm(T0, T1, nt | (nt + 4) << 4);
#pragma unroll
                        for (int m = 0; m < 2; m++) mma_f4<0, 0, 0, 0>(acc[kx][m][jn], a[m], b[jn], sa[m], sb);
                    }
                }
            }
        }
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    float *P = part + (((size_t)blockIdx.x * gridDim.z + cbo) * gridDim.y + cbi) * 27 * 1024;
#pragma unroll
    for (int kx = 0; kx < 3; kx++)
#pragma unroll
        for (int m = 0; m < 2; m++)
#pragma unroll
            for (int jn = 0; jn < 2; jn++)
#pragma unroll
                for (int k = 0; k < 4; k++)
                    P[(w9 * 3 + kx) * 1024 + ((2 * nh + jn) * 8 + 2 * t + (k & 1)) * 32 + m * 16 + g + 8 * (k >> 1)] = acc[kx][m][jn][k];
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
/* gbq[j][c] = sum of rows j GBR .. j GBR + GBR - 1 (32 channels per CTA, 8 warps on interleaved rows, each lane 4 independent
   sums: the loads in flight at once, where one thread a channel walked its 256 rows one load after another, 27 % of the GEMM's
   time at level 0); then gb[c] = sum over j */
__global__ void __launch_bounds__(256) gbr_k(const double *__restrict__ gbp, int Co, int rows, double *__restrict__ gbq)
{
    __shared__ double red[8][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, c = blockIdx.y * 32 + lane, j = blockIdx.x, r1 = min(rows, (j + 1) * GBR);
    double s[4] = {0, 0, 0, 0};
    for (int r = j * GBR + warp; r < r1; r += 32)
#pragma unroll
        for (int k = 0; k < 4; k++)
            if (r + 8 * k < r1) s[k] += gbp[(size_t)(r + 8 * k) * Co + c];
    red[warp][lane] = (s[0] + s[1]) + (s[2] + s[3]);
    __syncthreads();
    if (warp) return;
    double a = 0;
    for (int w = 0; w < 8; w++) a += red[w][lane];
    gbq[(size_t)j * Co + c] = a;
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
    const int dev = gpu_dev_index(64);   /* a per-device table of 64 */
    if (!nsm[dev]) GPU_CK(cudaDeviceGetAttribute(&nsm[dev], cudaDevAttrMultiProcessorCount, dev));
    const int p = ci / 32 * (co / 32), n = nsm[dev], km = NCH / p < 1 ? 1 : NCH / p;
    /* the chunk count whose CTAs (p of them a chunk) fill their waves best, within the partials' budget (p k <= max(p, NCH)) and three
       waves; ties to fewer chunks. One chunk a pair left the wide deep convs a fraction of a wave (82 SMs: e2a, u1 48 CTAs, 59 %; e3a,
       u2 96, two waves, 59 %; measured there: e2a 2.06 -> 1.60 ms, u1 2.08 -> 1.52, e3a, u2 1.06 -> 0.82) */
    int best = 1;
    double be = 0;
    for (int k = 1; k <= km && (k == 1 || p * k <= 3 * n); k++) {   /* at most three waves: more chunks only cut the units shorter */
        const double e = (double)p * k / ((double)((p * k + n - 1) / n) * n);
        if (e > be + 1e-9) be = e, best = k;
    }
    return best;
}
/* Slabs: at most SLAB output planes each, the workspace holding them and one input plane either side (prepared again by the
   next slab: 2 / SLAB more pre-pass work). Measured, training step at 256^3 on a PRO 6000 slice: one slab 340 ms, 96 planes 343,
   48 planes 341 - 346, 24 planes 348; the weight gradients alone at 288^3: 11 planes + 4 %, 5 planes + 15 % */
typedef struct { int ns, Dg, Dx; size_t NB, rows; } slabs;   /* count, output planes, workspace planes, their blocks and gy segments */
/* output planes that count: zlo .. zhi - 1 */
static void range(const int n[3], const wgrad_glob *gl, int *zlo, int *zhi)
{
    *zlo = gl ? gl->zlo : 0;
    *zhi = gl && gl->zhi ? gl->zhi : n[0];
}
static slabs plan(int ci, int co, const int n[3], const wgrad_glob *gl)
{
    (void)ci; (void)co;
    slabs p;
    int zlo, zhi;
    range(n, gl, &zlo, &zhi);
    const int L = zhi > zlo ? zhi - zlo : 1;
    p.ns = (L + SLAB - 1) / SLAB;
    p.Dg = (L + p.ns - 1) / p.ns;
    p.Dx = p.Dg + 2 < n[0] ? p.Dg + 2 : n[0];
    p.NB = (size_t)p.Dx * n[1] * 2 * ((n[2] + 63) / 64);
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
/* chunk s: output planes zg .. zg + Dg - 1, workspace planes zx .. zx + Dx - 1 */
static void slab(const slabs *p, const int n[3], const wgrad_glob *gl, int s, int *zg, int *Dg, int *zx, int *Dx)
{
    int zlo, zhi;
    range(n, gl, &zlo, &zhi);
    *zg = zlo + s * p->Dg;
    *Dg = *zg + p->Dg < zhi ? p->Dg : zhi - *zg;
    *zx = *zg ? *zg - 1 : 0;
    *Dx = (*zg + *Dg + 1 < n[0] ? *zg + *Dg + 1 : n[0]) - *zx;
}
ULTRA_C int wgrad_slabs_g(int ci, int co, const int n[3], const wgrad_glob *gl) { return plan(ci, co, n, gl).ns; }
ULTRA_C int wgrad_slabs(int ci, int co, const int n[3]) { return wgrad_slabs_g(ci, co, n, nullptr); }
ULTRA_C size_t wgrad_ws_g(int ci, int co, const int n[3], const wgrad_glob *gl)
{
    const slabs q = plan(ci, co, n, gl);
    const size_t p = (size_t)(ci / 32) * (co / 32);
    return q.NB * co * 17 + 3 * q.NB * ci * 17 + (q.rows + (q.rows + GBR - 1) / GBR) * co * 8 + (p > NCH ? p : NCH) * 27 * 4096 + 1024;   /* device-free bound (the planner): nchunk keeps p k <= max(p, NCH) */
}
ULTRA_C size_t wgrad_ws(int ci, int co, const int n[3]) { return wgrad_ws_g(ci, co, n, nullptr); }
ULTRA_C void wgrad_prep_g(const uint8_t *gy, int co, const uint8_t *x, const uint8_t *x1, int xh, int ci, int relu, const int n[3], uint32_t seed,
                          void *ws, int s, const void *wm, const wgrad_glob *gl)
{
    const slabs p = plan(ci, co, n, gl);
    const wsp w = split(ws, ci, co, &p);
    int zg, Dg, zx, Dx;
    slab(&p, n, gl, s, &zg, &Dg, &zx, &Dx);
    const int Dk = gl && gl->Dg ? gl->Dg : n[0], zo = gl && gl->Dg ? gl->z0 : 0;
    const dim3 gr((unsigned)(Dx * n[1] * ((n[2] + SEG - 1) / SEG)), (unsigned)(co > ci ? co / 32 : ci / 32));
    const size_t sm = ((2 * SEG + 2) * 33 + 32) * 4;
    if (wm) prep_k<true><<<gr, 128, sm>>>(gy, co, x, x1, xh ? xh / 32 : ci / 32, ci, n[0], n[1], n[2], relu, seed, Dk, zo, zx, Dx, zg, Dg, w.gq, w.xq, w.gbp,
                                         (const uint8_t *)wm, gl ? gl->s2wl : 0);
    else prep_k<false><<<gr, 128, sm>>>(gy, co, x, x1, xh ? xh / 32 : ci / 32, ci, n[0], n[1], n[2], relu, seed, Dk, zo, zx, Dx, zg, Dg, w.gq, w.xq, w.gbp, nullptr, gl ? gl->s2wl : 0);
}
ULTRA_C void wgrad_prep(const uint8_t *gy, int co, const uint8_t *x, const uint8_t *x1, int xh, int ci, int relu, const int n[3], uint32_t seed,
                        void *ws, int s, const void *wm)
{
    wgrad_prep_g(gy, co, x, x1, xh, ci, relu, n, seed, ws, s, wm, nullptr);
}
ULTRA_C void wgrad_mm_g(int co, int ci, const int n[3], void *ws, float *G, double *gb, int s, const void *wm, const wgrad_glob *gl)
{
    const slabs p = plan(ci, co, n, gl);
    const wsp w = split(ws, ci, co, &p);
    int zg, Dg, zx, Dx;
    slab(&p, n, gl, s, &zg, &Dg, &zx, &Dx);
    const int add = s > 0 || (gl && gl->acc);
    const int H = n[1], rows = Dg * H * ((n[2] + SEG - 1) / SEG), nj = (rows + GBR - 1) / GBR, nch = nchunk(ci, co);
    static int attr[64];
    const int dev = gpu_dev_index(64);   /* a per-device table of 64 */
    if (!attr[dev]) {
        GPU_CK(cudaFuncSetAttribute((const void *)wg_k<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, WG_SM));
        GPU_CK(cudaFuncSetAttribute((const void *)wg_k<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, WG_SM));
        attr[dev] = 1;
    }
    const dim3 gr((unsigned)nch, (unsigned)(ci / 32), (unsigned)(co / 32));
    /* rows per unit: the whole column, halved while there are fewer than 4 units per CTA (the one wave balanced within a quarter
       of a unit) and a unit keeps 8 rows or more (its two halo rows cost (2 + ys) / ys) */
    const int np = (n[2] + 63) / 64, nzs = (Dg + LZ - 1) / LZ;
    int ys = H;
    while (ys > 8 && (long)nzs * np * ((H + ys - 1) / ys) < 4L * nch) ys = (ys + 1) / 2;
    if (wm) wg_k<true><<<gr, WG_T, WG_SM>>>(w.gq, co, w.xq, ci, Dg, H, np, nch, zg - zx, Dx, ys, w.part, (const uint8_t *)wm + mseg(n) + (size_t)zg * H * np, gl ? gl->s2wl : 0);
    else wg_k<false><<<gr, WG_T, WG_SM>>>(w.gq, co, w.xq, ci, Dg, H, np, nch, zg - zx, Dx, ys, w.part, nullptr, gl ? gl->s2wl : 0);
    wred_k<<<(unsigned)((27 * ci * co + 255) / 256), 256>>>(w.part, ci, co, nch, add, G);
    gbr_k<<<dim3((unsigned)nj, (unsigned)(co / 32)), 256>>>(w.gbp, co, rows, w.gbq);
    gbs_k<<<(unsigned)(co / 32), 32>>>(w.gbq, co, nj, add, gb);
}
ULTRA_C void wgrad_mm(int co, int ci, const int n[3], void *ws, float *G, double *gb, int s, const void *wm)
{
    wgrad_mm_g(co, ci, n, ws, G, gb, s, wm, nullptr);
}

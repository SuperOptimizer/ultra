#include "ultra.h"
#include "elem.h"
#include "mx.cuh"
#include "lg16.cuh"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <cuda_runtime_api.h>

static unsigned nblk(size_t n) { return (unsigned)((n + 255) / 256); }

__global__ void expand_k(const uint8_t *__restrict__ ct, size_t V, uint8_t *__restrict__ x)
{
    const size_t v = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= V) return;
    const int c = ct[v];
    if (!c) {   /* mask (NETSPEC 5): a zero block */
        *(uint4 *)(x + v * 16) = make_uint4(0u, 0u, 0u, 0u);
        x[V * 16 + v] = (uint8_t)(mx_exp(0.f) + 127);
        return;
    }
    unsigned w[4] = {0, 0, 0, 0};
#pragma unroll
    for (int k = 0; k < 32; k++) {
        const int e = c - 8 * k, q = (e < 0 ? 0 : e > 8 ? 8 : e);
        const unsigned n = (unsigned)(0x65420acdeull >> (4 * q)) & 15u;   /* code q - 4: -4..4 -> e, d, c, a, 0, 2, 4, 5, 6 */
        w[k >> 3] |= n << (4 * (k & 7));
    }
    *(uint4 *)(x + v * 16) = make_uint4(w[0], w[1], w[2], w[3]);
    x[V * 16 + v] = 127;
}
ULTRA_C void expand(const uint8_t *ct, size_t V, uint8_t *x) { expand_k<<<nblk(V), 256>>>(ct, V, x); }

/* one block of one voxel: d (nd blocks of Vd voxels) block db voxel dv <- s block sb voxel sv */
__device__ __forceinline__ void blk(uint8_t *d, int nd, size_t Vd, int db, size_t dv, const uint8_t *s, int ns, size_t Vs, int sb, size_t sv)
{
    *(uint4 *)(d + ((size_t)db * Vd + dv) * 16) = __ldg((const uint4 *)(s + ((size_t)sb * Vs + sv) * 16));
    d[(size_t)nd * Vd * 16 + (size_t)db * Vd + dv] = __ldg(s + (size_t)ns * Vs * 16 + (size_t)sb * Vs + sv);
}
/* thread per (block b of the C channels, fine voxel): fine D x H x W, coarse half of it */
/* the skip mask (NETSPEC 5), one byte per cell, non-zero = masked: level 0 is ct == 0, a coarser cell when its eight children are */
__global__ void mask0_k(const uint8_t *__restrict__ ct, size_t V, uint8_t *__restrict__ m)
{
    const size_t v = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (v < V) m[v] = !ct[v];
}
__global__ void maskdn_k(const uint8_t *__restrict__ f, int D, int H, int W, uint8_t *__restrict__ c)   /* D x H x W: the coarse grid */
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)D * H * W) return;
    const size_t zy = i / W;
    const int x = (int)(i - zy * W), z = (int)(zy / H), y = (int)(zy - (size_t)z * H);
    unsigned a = 1;
#pragma unroll
    for (int s = 0; s < 8; s++) a &= f[((size_t)(2 * z + (s >> 2)) * 2 * H + 2 * y + (s >> 1 & 1)) * 2 * W + 2 * x + (s & 1)];
    c[i] = (uint8_t)a;
}
ULTRA_C void masks(const uint8_t *ct, const int n[3], uint8_t *const m[6])
{
    mask0_k<<<nblk((size_t)n[0] * n[1] * n[2]), 256>>>(ct, (size_t)n[0] * n[1] * n[2], m[0]);
    for (int l = 1; l < 6; l++)   /* a slab window's deep grids may be empty */
        if ((size_t)(n[0] >> l) * (n[1] >> l) * (n[2] >> l)) maskdn_k<<<nblk((size_t)(n[0] >> l) * (n[1] >> l) * (n[2] >> l)), 256>>>(m[l - 1], n[0] >> l, n[1] >> l, n[2] >> l, m[l]);
}
/* fl[t] = 1: every cell of tile t is masked (the convs write zeros there and do nothing else); 2: some are; 0: none */
__global__ void tskip_k(const tile *__restrict__ tl, size_t nt, const uint8_t *__restrict__ m, int H, int W, uint8_t *__restrict__ fl, unsigned *cnt)
{
    const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nt) return;
    const tile q = tl[t];
    const int bz = q.b & 1023, by = q.b >> 10 & 1023, bx = q.b >> 20;
    unsigned a = 1, o = 0;
    for (int z = q.z; z < q.z + bz; z++)
        for (int y = q.y; y < q.y + by; y++)
            for (int x = q.x; x < q.x + bx; x++) { const unsigned k = m[((size_t)z * H + y) * W + x] != 0; a &= k; o |= k; }
    fl[t] = (uint8_t)(a ? 1 : o ? 2 : 0);
    if (o) atomicAdd(cnt + (a ? 0 : 1), 1u);
}
ULTRA_C void mask_tiles(const tile *tl, size_t nt, const uint8_t *m, const int n[3], uint8_t *fl, unsigned *cnt)
{
    tskip_k<<<nblk(nt), 256>>>(tl, nt, m, n[1], n[2], fl, cnt);
}
/* the masked voxels of the tiles that have some (fl = 2) set to zero blocks in blocks b0 .. b0 + nbk - 1 of the MX4 tensor y (nb
   blocks); thread per (tile, block). f: fp32 planes [nbk][V] instead */
__global__ void mzmx_k(uint8_t *__restrict__ y, int nb, int b0, int nbk, const uint8_t *__restrict__ m, const tile *__restrict__ tl, size_t nt,
                       const uint8_t *__restrict__ fl, int H, int W, size_t V, uint16_t *__restrict__ f)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x, t = i / nbk;
    if (t >= nt || fl[t] != 2) return;
    const int b = b0 + (int)(i - t * nbk);
    const tile q = tl[t];
    const int bz = q.b & 1023, by = q.b >> 10 & 1023, bx = q.b >> 20;
    for (int z = q.z; z < q.z + bz; z++)
        for (int yy = q.y; yy < q.y + by; yy++)
            for (int x = q.x; x < q.x + bx; x++) {
                const size_t v = ((size_t)z * H + yy) * W + x;
                if (!m[v]) continue;
                if (f) f[(size_t)b * V + v] = 0;   /* fp16 logit planes: +0 */
                else {
                    *(uint4 *)(y + ((size_t)b * V + v) * 16) = make_uint4(0u, 0u, 0u, 0u);
                    y[(size_t)nb * V * 16 + (size_t)b * V + v] = (uint8_t)(mx_exp(0.f) + 127);
                }
            }
}
ULTRA_C void mzero_mx(uint8_t *y, int C, int cb, int Ck, const uint8_t *m, const tile *tl, size_t nt, const uint8_t *fl, const int n[3])
{
    mzmx_k<<<nblk(nt * (Ck / 32)), 256>>>(y, C / 32, cb, Ck / 32, m, tl, nt, fl, n[1], n[2], (size_t)n[0] * n[1] * n[2], nullptr);
}
ULTRA_C void mzero_f(uint16_t *y, int K, const uint8_t *m, const tile *tl, size_t nt, const uint8_t *fl, const int n[3])
{
    mzmx_k<<<nblk(nt * K), 256>>>(nullptr, 0, 0, K, m, tl, nt, fl, n[1], n[2], (size_t)n[0] * n[1] * n[2], y);
}
/* planes [k][V] of bytes set to 0 at the masked voxels (loss weights, probabilities) */
__global__ void mzero8_k(uint8_t *__restrict__ p, const uint8_t *__restrict__ m, size_t V, int planes)
{
    const size_t v = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= V || !m[v]) return;
    for (int k = 0; k < planes; k++) p[(size_t)k * V + v] = 0;
}
ULTRA_C void mzero8(uint8_t *p, const uint8_t *m, size_t V, int planes) { mzero8_k<<<nblk(V), 256>>>(p, m, V, planes); }
/* mk (unfold only, or nullptr): the fine grid's mask; a masked fine voxel gets a zero block */
__global__ void fold_k(uint8_t *f, int nf, int fb, int nb, int D, int H, int W, uint8_t *c, int nc, int cb, int un, const uint8_t *mk)
{
    const size_t Vf = (size_t)D * H * W, i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Vf * nb) return;
    const int b = (int)(i / Vf);
    const size_t fv = i - (size_t)b * Vf, zy = fv / W;
    const int x = (int)(fv - zy * W), z = (int)(zy / H), y = (int)(zy - (size_t)z * H);
    const int s = (z & 1) * 4 + (y & 1) * 2 + (x & 1);
    const size_t Vc = Vf / 8, cv = ((size_t)(z >> 1) * (H >> 1) + (y >> 1)) * (W >> 1) + (x >> 1);
    if (un && mk && mk[fv]) {
        *(uint4 *)(f + ((size_t)(fb + b) * Vf + fv) * 16) = make_uint4(0u, 0u, 0u, 0u);
        f[(size_t)nf * Vf * 16 + (size_t)(fb + b) * Vf + fv] = (uint8_t)(mx_exp(0.f) + 127);
    } else if (un) blk(f, nf, Vf, fb + b, fv, c, nc, Vc, cb + s * nb + b, cv);
    else blk(c, nc, Vc, cb + s * nb + b, cv, f, nf, Vf, fb + b, fv);
}
ULTRA_C void fold(const uint8_t *f, int Cf, int fb, int C, const int n[3], uint8_t *c, int Cc, int cb)
{
    fold_k<<<nblk((size_t)n[0] * n[1] * n[2] * (C / 32)), 256>>>((uint8_t *)f, Cf / 32, fb, C / 32, n[0], n[1], n[2], c, Cc / 32, cb, 0, nullptr);
}
ULTRA_C void unfold_m(const uint8_t *c, int Cc, int cb, int C, const int n[3], uint8_t *f, int Cf, int fb, const uint8_t *mk)
{
    fold_k<<<nblk((size_t)n[0] * n[1] * n[2] * (C / 32)), 256>>>(f, Cf / 32, fb, C / 32, n[0], n[1], n[2], (uint8_t *)c, Cc / 32, cb, 1, mk);
}
ULTRA_C void unfold(const uint8_t *c, int Cc, int cb, int C, const int n[3], uint8_t *f, int Cf, int fb) { unfold_m(c, Cc, cb, C, n, f, Cf, fb, nullptr); }
__global__ void copy_k(const uint8_t *s, int ns, int sb, uint8_t *d, int nd, int db, int nb, size_t V)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= V * nb) return;
    const int b = (int)(i / V);
    blk(d, nd, V, db + b, i - (size_t)b * V, s, ns, V, sb + b, i - (size_t)b * V);
}
ULTRA_C void mxcopy(const uint8_t *s, int Cs, int sb, uint8_t *d, int Cd, int db, int C, size_t V)
{
    copy_k<<<nblk(V * (C / 32)), 256>>>(s, Cs / 32, sb, d, Cd / 32, db, C / 32, V);
}
ULTRA_C void concat(const uint8_t *a, const uint8_t *b, int C, size_t V, uint8_t *y)
{
    mxcopy(a, C, 0, y, 2 * C, 0, C, V);
    mxcopy(b, C, 0, y, 2 * C, C / 32, C, V);
}
ULTRA_C void split(const uint8_t *y, int C, size_t V, uint8_t *a, uint8_t *b)
{
    mxcopy(y, 2 * C, 0, a, C, 0, C, V);
    mxcopy(y, 2 * C, C / 32, b, C, 0, C, V);
}

/* thread per (block, voxel, half of 16 channels): lane pairs share the block scale */
__device__ __forceinline__ void dec16(const uint8_t *q, unsigned s, int h, size_t row, float *v)
{
    const uint2 w = __ldg((const uint2 *)(q + row * 16) + h);
    const float sc = mx_scale(s);
#pragma unroll
    for (int j = 0; j < 16; j += 2) {
        e2m1_dec2((j < 8 ? w.x : w.y) >> (4 * (j & 7)), v[j], v[j + 1]);
        v[j] *= sc; v[j + 1] *= sc;
    }
}
__global__ void add_k(const uint8_t *a, const uint8_t *b, size_t n, size_t sofs, uint32_t seed, uint8_t *y)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x, row = i >> 1;
    const int h = (int)(i & 1);
    const bool ok = row < n;
    float va[16], vb[16];
    unsigned am = 0;
    if (ok) {
        dec16(a, a[sofs + row], h, row, va);
        dec16(b, b[sofs + row], h, row, vb);
#pragma unroll
        for (int j = 0; j < 16; j++) {
            va[j] += vb[j];
            if (fabsf(va[j]) < 1.17549435e-38f) va[j] = copysignf(0.f, va[j]);   /* mx_amax's flush, as the host */
            am = amax_u(am, va[j]);
        }
    }
    am = max(am, __shfl_xor_sync(0xffffffffu, am, 1));
    if (!ok) return;
    const int e = mx_exp(__uint_as_float(am));
    unsigned w[2];
    mx4_enc16(va, exp2i(-e), seed, row * 4 + 2 * h, w);
    *(uint2 *)(y + row * 16 + 8 * h) = make_uint2(w[0], w[1]);
    if (!h) y[sofs + row] = (uint8_t)(e + 127);
}
ULTRA_C void add(const uint8_t *a, const uint8_t *b, int C, size_t V, uint32_t seed, uint8_t *y)
{
    const size_t n = V * (C / 32);
    add_k<<<nblk(2 * n), 256>>>(a, b, n, n * 16, seed, y);
}

/* MX4 (C channels, V cells) <-> fp32 [V][C] (cell-major, ref.h's tensors): thread per (block, cell, half of 16 channels) */
__global__ void mxdec_k(const uint8_t *__restrict__ q, size_t V, int nb, float *__restrict__ f)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x, row = i >> 1;
    if (row >= V * nb) return;
    const int h = (int)(i & 1);
    const size_t b = row / V, v = row - b * V;
    float t[16];
    dec16(q, q[V * nb * 16 + row], h, row, t);
    float *o = f + (v * nb + b) * 32 + 16 * h;
#pragma unroll
    for (int j = 0; j < 16; j++) o[j] = t[j];
}
ULTRA_C void mxdec_f(const uint8_t *q, int C, size_t V, float *f) { mxdec_k<<<nblk(2 * V * (C / 32)), 256>>>(q, V, C / 32, f); }
__global__ void mxenc_k(const float *__restrict__ f, size_t V, int nb, uint32_t seed, const uint8_t *__restrict__ mk, uint8_t *__restrict__ q)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x, row = i >> 1;
    const int h = (int)(i & 1);
    const bool ok = row < V * nb;
    float va[16];
    unsigned am = 0;
    if (ok) {
        const size_t b = row / V, v = row - b * V;
        const float *s = f + (v * nb + b) * 32 + 16 * h;
        const bool live = !mk || !mk[v];
#pragma unroll
        for (int j = 0; j < 16; j++) {
            va[j] = live ? s[j] : 0.f;
            if (fabsf(va[j]) < 1.17549435e-38f) va[j] = copysignf(0.f, va[j]);   /* mx_amax's flush, as the host */
            am = amax_u(am, va[j]);
        }
    }
    am = max(am, __shfl_xor_sync(0xffffffffu, am, 1));
    if (!ok) return;
    const int e = mx_exp(__uint_as_float(am));
    unsigned w[2];
    mx4_enc16(va, exp2i(-e), seed, row * 4 + 2 * h, w);
    *(uint2 *)(q + row * 16 + 8 * h) = make_uint2(w[0], w[1]);
    if (!h) q[V * nb * 16 + row] = (uint8_t)(e + 127);
}
ULTRA_C void mxenc_f(const float *f, int C, size_t V, uint32_t seed, const uint8_t *mk, uint8_t *q)
{
    mxenc_k<<<nblk(2 * V * (C / 32)), 256>>>(f, V, C / 32, seed, mk, q);
}

__global__ void wsum_k(const uint8_t *w, size_t V, unsigned long long *sum)
{
    __shared__ unsigned r[256];
    const size_t v = (size_t)blockIdx.x * 256 + threadIdx.x;
    r[threadIdx.x] = v < V ? w[v] : 0u;
    __syncthreads();
    for (int o = 128; o; o >>= 1) {
        if (threadIdx.x < o) r[threadIdx.x] += r[threadIdx.x + o];
        __syncthreads();
    }
    if (!threadIdx.x) atomicAdd(sum, (unsigned long long)r[0]);   /* integers: any order is exact */
}
/* per voxel ref.c's loss in fp32: log-sum-exp over all classes and over S, each with its own max; each exp once. Only the first
   word of the gradient block is non-zero (NK <= 8 classes of 32 channels) and only it is rounded. The window's loss: one double
   atomic per block of 256 voxels. A weighted voxel whose set holds none of the NK classes (a labelling error) is skipped with a
   zero gradient and counted in *none: the host then refuses the loss, as ref.c does */
__global__ void __launch_bounds__(256) loss_k(const uint16_t *__restrict__ lg, const uint8_t *__restrict__ set, const uint8_t *__restrict__ wt,
                                              size_t V, const unsigned long long *sw, uint32_t seed, uint8_t *__restrict__ g, double *__restrict__ sum,
                                              unsigned long long *none, size_t vlo, size_t vhi, size_t voff)
{
    __shared__ float r[256];
    const size_t v = (size_t)blockIdx.x * 256 + threadIdx.x;
    const float nrm = 1.f / fmaxf((float)*sw, 1.f);
    float loss = 0.f;
    if (v < V) {
        float gz[8];
        const unsigned S = set[v], w = wt[v];
        float z[NK], e[NK], es[NK], m = -3.4028235e38f, ms = -3.4028235e38f, Z = 0.f, ZS = 0.f;   /* no infinity under fast math */
#pragma unroll
        for (int k = 0; k < 8; k++) gz[k] = 0.f;
#pragma unroll
        for (int k = 0; k < NK; k++) {
            z[k] = lg_ld(lg, (size_t)k * V + v);
            m = fmaxf(m, z[k]);
            if (S >> k & 1) ms = fmaxf(ms, z[k]);
        }
        const bool empty = w && !(S & ((1u << NK) - 1));
        if (empty) atomicAdd(none, 1ull);
        if (w && !empty) {   /* with P = the probability outside S: loss = -log(1 - P), dL/dz_k = p_k outside S, -p(k | S) P inside: no cancellation */
            float ZN = 0.f;
#pragma unroll
            for (int k = 0; k < NK; k++) {
                Z += (e[k] = expf(z[k] - m));
                ZS += (es[k] = S >> k & 1 ? expf(z[k] - ms) : 0.f);
                if (!(S >> k & 1)) ZN += e[k];
            }
            const float iz = 1.f / Z, pn = ZN * iz, ps = pn / ZS, wn = (float)w * nrm;
            loss = v >= vlo && v < vhi ? (float)w * (pn < 0.5f ? -log1pf(-pn) : (m - ms) + (logf(Z) - logf(ZS))) : 0.f;
            const bool all = (S & ((1u << NK) - 1)) == (1u << NK) - 1;   /* S = every class: the gradient is +0, as the host's */
#pragma unroll
            for (int k = 0; k < NK; k++) {
                const bool in = S >> k & 1;
                const float q = all ? 0.f : in ? -(wn * es[k] * ps) : wn * e[k] * iz;
                /* mx_amax's flush, with the sign the host's double result has (the sign is a code of its own in e2m1) */
                gz[k] = fabsf(q) < 1.17549435e-38f ? __uint_as_float(in && !all ? 0x80000000u : 0u) : q;
            }
        }
        unsigned am = 0;
#pragma unroll
        for (int k = 0; k < NK; k++) am = amax_u(am, gz[k]);
        const int ex = mx_exp(__uint_as_float(am));
        uint32_t hh[4];
        sr_hash4(seed, (v + voff) * 4, hh);
        *(uint4 *)(g + v * 16) = make_uint4(sr_e2m1_word(gz, exp2i(-ex), hh), 0u, 0u, 0u);
        g[V * 16 + v] = (uint8_t)(ex + 127);
    }
    r[threadIdx.x] = loss;
    __syncthreads();
    for (int o = 128; o; o >>= 1) {
        if (threadIdx.x < o) r[threadIdx.x] += r[threadIdx.x + o];
        __syncthreads();
    }
    if (!threadIdx.x) atomicAdd(sum, (double)r[0]);
}
ULTRA_C unsigned long long setloss_wsum(const uint8_t *weight, size_t V)
{
    const size_t mark = gpu_mark();
    unsigned long long *d = (unsigned long long *)gpu_alloc(8), h;
    GPU_CK(cudaMemsetAsync(d, 0, 8, 0));
    wsum_k<<<(unsigned)nblk(V), 256>>>(weight, V, d);
    gpu_down(&h, d, 8);
    gpu_reset(mark);
    return h;
}
ULTRA_C double setloss(const uint16_t *logit, const uint8_t *set, const uint8_t *weight, size_t V, uint32_t seed, uint8_t *g)
{
    return setloss_r(logit, set, weight, V, seed, g, -1, 0, V, 0);
}
ULTRA_C double setloss_r(const uint16_t *logit, const uint8_t *set, const uint8_t *weight, size_t V, uint32_t seed, uint8_t *g, long long sw,
                         size_t vlo, size_t vhi, size_t voff)
{
    const size_t nb = nblk(V), mark = gpu_mark();
    struct { unsigned long long sw; double sum; unsigned long long none; } *d = (decltype(d))gpu_alloc(24), h;
    GPU_CK(cudaMemsetAsync(d, 0, 24, 0));
    if (sw < 0) wsum_k<<<(unsigned)nb, 256>>>(weight, V, &d->sw);
    else {
        const unsigned long long s = (unsigned long long)sw;
        gpu_up(&d->sw, &s, 8);
    }
    loss_k<<<(unsigned)nb, 256>>>(logit, set, weight, V, &d->sw, seed, g, &d->sum, &d->none, vlo, vhi, voff);
    gpu_down(&h, d, 24);
    gpu_reset(mark);
    if (h.none) {   /* not a number: the caller sees a non-finite loss. Those voxels have no gradient and the rest is finite, so the optimiser would
                       step: train.c skips the step itself on a non-finite labelled loss (counted in skip.step; health's nonfinite rule fails on it) */
        fprintf(stderr, "setloss: loss refused: %llu weighted voxels have a class set with none of the %d classes in it\n", h.none, (int)NK);
        const unsigned long long inf = 0x7ff0000000000000ull;   /* by its bits: fast math may assume no infinity */
        double r;
        memcpy(&r, &inf, 8);
        return r;
    }
    return h.sum * (1 / fmax((double)h.sw, 1));
}

__global__ void probs_k(const uint16_t *__restrict__ lg, size_t V, uint8_t *__restrict__ prob)
{
    const size_t v = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= V) return;
    float z[NK], m = -3.4028235e38f, Z = 0.f;
#pragma unroll
    for (int k = 0; k < NK; k++) m = fmaxf(m, z[k] = lg_ld(lg, (size_t)k * V + v));
#pragma unroll
    for (int k = 0; k < NK; k++) Z += (z[k] = expf(z[k] - m));
    const float s = 255.f / Z;
#pragma unroll
    for (int k = 0; k < NK; k++) prob[k * V + v] = (uint8_t)(s * z[k] + 0.5f);
}
ULTRA_C void probs(const uint16_t *logit, size_t V, uint8_t *prob) { probs_k<<<nblk(V), 256>>>(logit, V, prob); }

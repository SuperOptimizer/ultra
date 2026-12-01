#include "ultra.h"
#include "elem.h"
#include "mx.cuh"
#include <stdlib.h>
#include <cuda_runtime_api.h>

static unsigned nblk(size_t n) { return (unsigned)((n + 255) / 256); }

__global__ void expand_k(const uint8_t *__restrict__ ct, size_t V, uint8_t *__restrict__ x)
{
    const size_t v = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= V) return;
    const int c = ct[v];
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
__global__ void fold_k(uint8_t *f, int nf, int fb, int nb, int D, int H, int W, uint8_t *c, int nc, int cb, int un)
{
    const size_t Vf = (size_t)D * H * W, i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Vf * nb) return;
    const int b = (int)(i / Vf);
    const size_t fv = i - (size_t)b * Vf, zy = fv / W;
    const int x = (int)(fv - zy * W), z = (int)(zy / H), y = (int)(zy - (size_t)z * H);
    const int s = (z & 1) * 4 + (y & 1) * 2 + (x & 1);
    const size_t Vc = Vf / 8, cv = ((size_t)(z >> 1) * (H >> 1) + (y >> 1)) * (W >> 1) + (x >> 1);
    if (un) blk(f, nf, Vf, fb + b, fv, c, nc, Vc, cb + s * nb + b, cv);
    else blk(c, nc, Vc, cb + s * nb + b, cv, f, nf, Vf, fb + b, fv);
}
ULTRA_C void fold(const uint8_t *f, int Cf, int fb, int C, const int n[3], uint8_t *c, int Cc, int cb)
{
    fold_k<<<nblk((size_t)n[0] * n[1] * n[2] * (C / 32)), 256>>>((uint8_t *)f, Cf / 32, fb, C / 32, n[0], n[1], n[2], c, Cc / 32, cb, 0);
}
ULTRA_C void unfold(const uint8_t *c, int Cc, int cb, int C, const int n[3], uint8_t *f, int Cf, int fb)
{
    fold_k<<<nblk((size_t)n[0] * n[1] * n[2] * (C / 32)), 256>>>(f, Cf / 32, fb, C / 32, n[0], n[1], n[2], (uint8_t *)c, Cc / 32, cb, 1);
}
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
/* per voxel as ref.c's loss: log-sum-exp over all classes and over S, each with its own max; each exp once */
__global__ void __launch_bounds__(256) loss_k(const float *__restrict__ lg, const uint8_t *__restrict__ set, const uint8_t *__restrict__ wt,
                                              size_t V, const unsigned long long *sw, uint32_t seed, uint8_t *__restrict__ g, double *__restrict__ part)
{
    __shared__ double r[256];
    const size_t v = (size_t)blockIdx.x * 256 + threadIdx.x;
    const double nrm = 1 / fmax((double)*sw, 1);
    double loss = 0;
    if (v < V) {
        float gz[32];
        const unsigned S = set[v], w = wt[v];
        double z[NK], e[NK], es[NK], m = -INFINITY, ms = -INFINITY, Z = 0, ZS = 0;
#pragma unroll
        for (int k = 0; k < 32; k++) gz[k] = 0.f;
#pragma unroll
        for (int k = 0; k < NK; k++) {
            z[k] = lg[k * V + v];
            m = fmax(m, z[k]);
            if (S >> k & 1) ms = fmax(ms, z[k]);
        }
        if (w) {
#pragma unroll
            for (int k = 0; k < NK; k++) {
                Z += (e[k] = exp(z[k] - m));
                ZS += (es[k] = S >> k & 1 ? exp(z[k] - ms) : 0);
            }
            loss = w * ((m + log(Z)) - (ms + log(ZS)));
#pragma unroll
            for (int k = 0; k < NK; k++) {
                const float q = (float)(w * (e[k] / Z - es[k] / ZS) * nrm);
                gz[k] = fabsf(q) < 1.17549435e-38f ? copysignf(0.f, q) : q;   /* mx_amax's flush, as the host */
            }
        }
        unsigned am = 0;
#pragma unroll
        for (int k = 0; k < 32; k++) am = amax_u(am, gz[k]);
        const int ex = mx_exp(__uint_as_float(am));
        unsigned q[4];
        mx4_enc16(gz, exp2i(-ex), seed, v * 4, q);
        mx4_enc16(gz + 16, exp2i(-ex), seed, v * 4 + 2, q + 2);
        *(uint4 *)(g + v * 16) = make_uint4(q[0], q[1], q[2], q[3]);
        g[V * 16 + v] = (uint8_t)(ex + 127);
    }
    r[threadIdx.x] = loss;
    __syncthreads();
    for (int o = 128; o; o >>= 1) {
        if (threadIdx.x < o) r[threadIdx.x] += r[threadIdx.x + o];
        __syncthreads();
    }
    if (!threadIdx.x) part[blockIdx.x] = r[0];
}
ULTRA_C double setloss(const float *logit, const uint8_t *set, const uint8_t *weight, size_t V, uint32_t seed, uint8_t *g)
{
    const size_t nb = nblk(V), mark = gpu_mark();
    unsigned long long *sw = (unsigned long long *)gpu_alloc(8), hs;
    double *part = (double *)gpu_alloc(nb * 8), *h = (double *)malloc(nb * 8), loss = 0;
    GPU_CK(cudaMemset(sw, 0, 8));
    wsum_k<<<(unsigned)nb, 256>>>(weight, V, sw);
    loss_k<<<(unsigned)nb, 256>>>(logit, set, weight, V, sw, seed, g, part);
    gpu_down(h, part, nb * 8);
    gpu_down(&hs, sw, 8);
    for (size_t i = 0; i < nb; i++) loss += h[i];
    free(h);
    gpu_reset(mark);
    return loss * (1 / fmax((double)hs, 1));
}

__global__ void probs_k(const float *__restrict__ lg, size_t V, uint8_t *__restrict__ prob)
{
    const size_t v = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= V) return;
    double z[NK], m = -INFINITY, Z = 0;
#pragma unroll
    for (int k = 0; k < NK; k++) m = fmax(m, z[k] = lg[k * V + v]);
#pragma unroll
    for (int k = 0; k < NK; k++) Z += (z[k] = exp(z[k] - m));
#pragma unroll
    for (int k = 0; k < NK; k++) prob[k * V + v] = (uint8_t)round(255 * z[k] / Z);
}
ULTRA_C void probs(const float *logit, size_t V, uint8_t *prob) { probs_k<<<nblk(V), 256>>>(logit, V, prob); }

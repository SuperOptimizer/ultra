/* wpack.c on the device (gpack.h). */
#include "ultra.h"
#include "gpack.h"
#include "conv.h"
#include "mx.cuh"
#include <cuda_runtime_api.h>

/* the block's sum of v, to every thread (sh: 8 shared doubles; blocks of 256) */
__device__ __forceinline__ double btot(double v, double *sh)
{
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (!(threadIdx.x & 31)) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    const double t = sh[0] + sh[1] + sh[2] + sh[3] + sh[4] + sh[5] + sh[6] + sh[7];
    __syncthreads();
    return t;
}
/* Spec-variant masks (A/B emulation with today's kernels and shapes; vm = 0: every weight live, as NETSPEC):
   GPK_C   centre tap only (1x1x1 conv);
   GPK_S2  a stride-2 3^3 conv from the unfolded input: of the fold conv's (coarse offset d, sub-voxel bit) per axis only
           (-1, 1), (0, 0), (0, 1) live, i.e. fine offsets -1, 0, 1 (input k = s wl + c, s = (z & 1) 4 + (y & 1) 2 + (x & 1));
   GPK_TIE rows s wl + c share row c's masters (an up conv whose 8 sub-voxel rows are one: nearest up-sampling after it);
   GPK_O16 rows with (o & 31) >= 16 zero (level-0 width 16), GPK_I16 inputs with (k & 31) >= 16 dead.
   Standardisation is over the live weights of a row (N = their count). */
__device__ __forceinline__ bool live(const gpack_cv &c, int k, int t)
{
    if ((c.vm & GPK_C) && t != 13) return false;
    if ((c.vm & GPK_I16) && (k & 31) >= 16) return false;
    if (c.vm & GPK_S2) {
        const int s = k / c.wl, d[3] = {t / 9, t / 3 % 3, t % 3}, b[3] = {s >> 2 & 1, s >> 1 & 1, s & 1};
#pragma unroll
        for (int a = 0; a < 3; a++)
            if (d[a] == 2 || (d[a] == 0 && !b[a])) return false;
    }
    return true;
}
__device__ __forceinline__ bool rdead(const gpack_cv &c, int o) { return (c.vm & GPK_O16) && (o & 31) >= 16; }
__device__ __forceinline__ int canon(const gpack_cv &c, int o) { return (c.vm & GPK_TIE) ? o % c.wl : o; }
/* live weights of a row (the same for every live row of a conv) */
__device__ int nlive(const gpack_cv &c)
{
    if (!c.vm) return 27 * c.ci;
    int n = 0;
    for (int j = 0; j < 27 * c.ci; j++) n += live(c, j / 27, j % 27);
    return n;
}
/* block = output row o: its statistics and its bias */
__global__ void __launch_bounds__(256) wstat_k(gpack_cv c, const float *__restrict__ P, double *__restrict__ st, float *__restrict__ bias)
{
    __shared__ double sh[8];
    const int o = blockIdx.x, N = 27 * c.ci, r = canon(c, o);
    const double s = c.s >= 0 ? (double)P[c.s] : 1.0;
    if (o >= c.rows || rdead(c, o)) {
        if (!threadIdx.x) { st[3 * o] = st[3 * o + 1] = st[3 * o + 2] = 0; bias[o] = 0.f; }
        return;
    }
    const int nl = nlive(c);
    const float *x = P + c.w + (size_t)r * N;
    double a = 0, v = 0;
    for (int j = threadIdx.x; j < N; j += 256) a += live(c, j / 27, j % 27) ? (double)x[j] : 0.0;
    const double mu = btot(a, sh) / nl;
    for (int j = threadIdx.x; j < N; j += 256) { const double d = (double)x[j] - mu; v += live(c, j / 27, j % 27) ? d * d : 0.0; }
    const double is = 1 / sqrt(btot(v, sh) / nl);
    if (threadIdx.x) return;
    st[3 * o] = mu; st[3 * o + 1] = is; st[3 * o + 2] = s * (double)P[c.g + r] * c.k * sqrt((double)N / nl);
    bias[o] = (float)(s * (double)P[c.b + r]);
}
/* thread = (segment, row r of its 32, tap t of 28): 32 values (conv_wpack) */
__global__ void __launch_bounds__(256) pack_k(gpack_cv c, const float *__restrict__ P, const double *__restrict__ st, int bwd, uint8_t *__restrict__ out)
{
    const int ki = (bwd ? c.co : c.ci) / 32, ko = (bwd ? c.ci : c.co) / 32;
    const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    const int sg = (int)(idx / (28 * 32)), r = (int)(idx / 28 & 31), t = (int)(idx % 28);
    if (sg >= ki * ko) return;
    const int cb = sg / ki, ch = sg - cb * ki, o = cb * 32 + r;
    const float *W = P + c.w;
    uint8_t *seg = out + (size_t)sg * CONV_WSEG, *ss = seg + 14 * 1024;
    {
        float v[32];
        unsigned am = 0;
#pragma unroll
        for (int i = 0; i < 32; i++) {
            const int k = ch * 32 + i, row = bwd ? k : o;
            float x = 0.f;
            if (t < 27 && row < c.rows && !rdead(c, row) && live(c, bwd ? o : k, bwd ? 26 - t : t)) {
                const double *q = st + 3 * row;
                const float w = bwd ? W[((size_t)canon(c, k) * c.ci + o) * 27 + 26 - t] : W[((size_t)canon(c, o) * c.ci + k) * 27 + t];
                x = (float)(q[2] * (((double)w - q[0]) * q[1]));
            }
            if (fabsf(x) < 1.17549435e-38f) x = copysignf(0.f, x);   /* mx_amax's flush, as the host */
            v[i] = x;
            am = amax_u(am, x);
        }
        const int e = mx_exp(__uint_as_float(am)), pp = t >> 1, h = t & 1;
        unsigned w[4];
        mx4_enc16(v, exp2i(-e), 0, 0, w);
        mx4_enc16(v + 16, exp2i(-e), 0, 0, w + 2);
        *(uint4 *)(seg + pp * 1024 + r * 32 + ((h ^ (r >> 2 & 1)) << 4)) = make_uint4(w[0], w[1], w[2], w[3]);
        ss[(pp * 32 + r) * 2 + h] = (uint8_t)(e + 127);
    }
}
ULTRA_C void gpack_fwd(const gpack_cv *c, const float *P, double *st, uint8_t *w, uint8_t *wb, float *bias)
{
    const unsigned nb = (unsigned)(((size_t)(c->ci / 32) * (c->co / 32) * 32 * 28 + 255) / 256);
    wstat_k<<<(unsigned)c->co, 256>>>(*c, P, st, bias);
    pack_k<<<nb, 256>>>(*c, P, st, 0, w);
    if (wb) pack_k<<<nb, 256>>>(*c, P, st, 1, wb);
}
/* block = output row o: ws_bwd of the row and wpack_grad's gain, bias and scale gradients */
__global__ void __launch_bounds__(256) wsb_k(gpack_cv c, const float *__restrict__ P, const double *__restrict__ st, const float *__restrict__ G,
                                             const double *__restrict__ gb, float *__restrict__ g)
{
    __shared__ double sh[8];
    const int o = blockIdx.x, N = 27 * c.ci;
    float *dw = g + c.w + (size_t)o * N;
    const bool tie = c.vm & GPK_TIE;
    if (o >= c.rows || rdead(c, o) || (tie && o >= c.wl)) {   /* (a tied row's gradient goes to its first row) */
        for (int j = threadIdx.x; j < N; j += 256) dw[j] = 0.f;
        if (!threadIdx.x && o < c.rows) { g[c.g + o] = 0.f; g[c.b + o] = 0.f; }
        return;
    }
    const int nl = nlive(c), ns = tie ? 8 : 1;
    const float *x = P + c.w + (size_t)o * N;
    const double mu = st[3 * o], is = st[3 * o + 1], a = st[3 * o + 2];
    auto gd = [&](int j) {
        const int k = j / 27, t = j - 27 * k;
        double d = 0;
        for (int q = 0; q < ns; q++) d += (double)__ldg(G + ((size_t)t * c.ci + k) * c.co + o + q * c.wl);
        return live(c, k, t) ? d : 0.0;
    };
    double sd = 0, sdh = 0;
    for (int j = threadIdx.x; j < N; j += 256) {
        const double d = gd(j);
        sd += d; sdh += d * (((double)x[j] - mu) * is);
    }
    sd = btot(sd, sh); sdh = btot(sdh, sh);
    const double md = a * sd / nl, mdh = a * sdh / nl;
    for (int j = threadIdx.x; j < N; j += 256) {
        const double d = gd(j), h = ((double)x[j] - mu) * is;
        dw[j] = live(c, j / 27, j % 27) ? (float)((a * d - md - h * mdh) * is) : 0.f;
    }
    if (threadIdx.x) return;
    const double s = c.s >= 0 ? (double)P[c.s] : 1.0, ke = c.k * sqrt((double)N / nl);
    double gbo = 0;
    for (int q = 0; q < ns; q++) gbo += gb[o + q * c.wl];
    g[c.g + o] = (float)(s * ke * sdh);
    g[c.b + o] = (float)(s * gbo);
    if (c.s >= 0) atomicAdd(g + c.s, (float)((double)P[c.g + o] * ke * sdh + (double)P[c.b + o] * gbo));
}
ULTRA_C void gpack_grad(const gpack_cv *c, const float *P, const double *st, const float *G, const double *gb, float *g)
{
    wsb_k<<<(unsigned)c->co, 256>>>(*c, P, st, G, gb, g);
}

/* ssl_ln.h on the device and the host reference: one thread per cell, the channels in a loop (C <= 192) */
#include "ultra.h"
#include "ssl_ln.h"
#include "gpu.h"
#include "fp.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* mean, 1 / sqrt(var + eps) of relu(x) over C channels; 0, 0 for an all-zero cell */
__host__ __device__ static inline void ln_stats(const float *x, int C, float *mu, float *is)
{
    float s = 0.f, s2 = 0.f;
    for (int c = 0; c < C; c++) { const float y = x[c] > 0.f ? x[c] : 0.f; s += y, s2 += y * y; }
    if (!(s2 > 0.f)) { *mu = 0.f, *is = 0.f; return; }
    const float m = s / C, v = fmaxf(s2 / C - m * m, 0.f) + (float)SSL_LN_EPS * (s2 / C);
    *mu = m, *is = 1.f / sqrtf(v);
}
__host__ __device__ static inline void ln_fwd1(const float *x, float *u, int C)
{
    float mu, is;
    ln_stats(x, C, &mu, &is);
    for (int c = 0; c < C; c++) u[c] = is > 0.f ? ((x[c] > 0.f ? x[c] : 0.f) - mu) * is : 0.f;
}
__host__ __device__ static inline void ln_bwd1(const float *x, float *g, int C)
{
    float mu, is;
    ln_stats(x, C, &mu, &is);
    if (!(is > 0.f)) { for (int c = 0; c < C; c++) g[c] = 0.f; return; }
    float mg = 0.f, mug = 0.f;
    for (int c = 0; c < C; c++) {
        const float u = ((x[c] > 0.f ? x[c] : 0.f) - mu) * is;
        mg += g[c], mug += u * g[c];
    }
    mg /= C, mug /= C;
    for (int c = 0; c < C; c++) {
        const float u = ((x[c] > 0.f ? x[c] : 0.f) - mu) * is;
        g[c] = x[c] > 0.f ? (g[c] - mg - u * mug) * is : 0.f;
    }
}
void ssl_ln_host(const float *x, float *u, size_t V, int C)
{
    for (size_t v = 0; v < V; v++) ln_fwd1(x + v * C, u + v * C, C);
}
void ssl_ln_bwd_host(const float *x, float *g, size_t V, int C)
{
    for (size_t v = 0; v < V; v++) ln_bwd1(x + v * C, g + v * C, C);
}
__global__ void ln_fwd_k(const float *x, float *u, size_t V, int C)
{
    const size_t v = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (v < V) ln_fwd1(x + v * C, u + v * C, C);
}
__global__ void ln_bwd_k(const float *x, float *g, size_t V, int C)
{
    const size_t v = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (v < V) ln_bwd1(x + v * C, g + v * C, C);
}
void ssl_ln_dev(const float *x, float *u, size_t V, int C)
{
    if (!V) return;
    ln_fwd_k<<<(unsigned)((V + 127) / 128), 128>>>(x, u, V, C);
    GPU_CK(cudaGetLastError());
}
void ssl_ln_bwd_dev(const float *x, float *g, size_t V, int C)
{
    if (!V) return;
    ln_bwd_k<<<(unsigned)((V + 127) / 128), 128>>>(x, g, V, C);
    GPU_CK(cudaGetLastError());
}

/* sslln: the backward against central differences of a scalar loss sum(w u) (double), the forward's invariances (a cell scaled by
   a > 0 gives the same u; an all-zero cell gives 0), and the gradient's orthogonality to the cell's own feature (sum_c g_c relu(x)_c
   = 0 up to eps) */
static int test_sslln(void)
{
    enum { V = 6, C = 24 };
    float x[V * C], u[V * C], u2[V * C], g[V * C], w[V * C];
    uint64_t s = 11;
    for (int i = 0; i < V * C; i++) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        x[i] = (float)(((double)(s >> 11) * 0x1p-53 - 0.4) * 3.0);
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        w[i] = (float)((double)(s >> 11) * 0x1p-53 - 0.5);
    }
    for (int c = 0; c < C; c++) x[5 * C + c] = -fabsf(x[5 * C + c]);   /* cell 5: no live channel */
    for (int i = 0; i < V * C; i++) if (fabsf(x[i]) < 0.02f) x[i] = 0.05f;   /* away from the kink */
    ssl_ln_host(x, u, V, C);
    memcpy(g, w, sizeof g);
    ssl_ln_bwd_host(x, g, V, C);
    double err = 0, mag = 0, orth = 0;
    for (int i = 0; i < V * C; i++) {
        const float o = x[i];
        const double h = 1e-3;
        double lp = 0, lm = 0;
        x[i] = (float)(o + h), ssl_ln_host(x, u2, V, C);
        for (int j = 0; j < V * C; j++) lp += (double)w[j] * u2[j];
        x[i] = (float)(o - h), ssl_ln_host(x, u2, V, C);
        for (int j = 0; j < V * C; j++) lm += (double)w[j] * u2[j];
        x[i] = o;
        err = fmax(err, fabs((lp - lm) / (2 * h) - g[i])), mag = fmax(mag, fabs(g[i]));
    }
    for (int v = 0; v < V; v++) {
        double d = 0, n1 = 0, n2 = 0;
        for (int c = 0; c < C; c++) { const double y = x[v * C + c] > 0 ? x[v * C + c] : 0; d += y * g[v * C + c], n1 += y * y, n2 += (double)g[v * C + c] * g[v * C + c]; }
        if (n1 > 0 && n2 > 0) orth = fmax(orth, fabs(d) / sqrt(n1 * n2));
    }
    float xs[V * C];
    for (int i = 0; i < V * C; i++) xs[i] = 7.5f * x[i];
    ssl_ln_host(xs, u2, V, C);
    double inv = 0, zc = 0;
    for (int i = 0; i < V * C; i++) inv = fmax(inv, fabs((double)u2[i] - u[i]));
    for (int c = 0; c < C; c++) zc = fmax(zc, fabs(u[5 * C + c]) + fabs(g[5 * C + c]));
    printf("  ssl_ln: backward vs central differences max |err| %.2e of %.2e; |cos(g, relu x)| <= %.2e; scale x7.5 changes u by %.2e; dead cell %.0e\n",
           err, mag, orth, inv, zc);
    return !(err < 1e-2 * mag) || !(orth < 1e-3) || !(inv < 1e-5) || zc != 0;
}
ULTRA_TEST(sslln);
/* gsslln: the device kernels equal the host reference */
static int test_gsslln(void)
{
    GPU_TEST_DEV(dev);
    GPU_CK(cudaSetDevice(dev));
    enum { V = 4096, C = 192 };
    float *x = (float *)malloc(V * C * 4), *u = (float *)malloc(V * C * 4), *g = (float *)malloc(V * C * 4), *hu = (float *)malloc(V * C * 4), *hg = (float *)malloc(V * C * 4);
    uint64_t s = 3;
    for (int i = 0; i < V * C; i++) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        x[i] = (float)(((double)(s >> 11) * 0x1p-53 - 0.45) * 4.0);
        g[i] = (float)((double)((s >> 7) & 1023) / 512.0 - 1.0);
    }
    for (int c = 0; c < C; c++) x[7 * C + c] = 0.f;
    ssl_ln_host(x, hu, V, C);
    memcpy(hg, g, (size_t)V * C * 4);
    ssl_ln_bwd_host(x, hg, V, C);
    float *dx, *du, *dg;
    GPU_CK(cudaMalloc((void **)&dx, V * C * 4)), GPU_CK(cudaMalloc((void **)&du, V * C * 4)), GPU_CK(cudaMalloc((void **)&dg, V * C * 4));
    gpu_up(dx, x, V * C * 4), gpu_up(dg, g, V * C * 4);
    ssl_ln_dev(dx, du, V, C);
    ssl_ln_bwd_dev(dx, dg, V, C);
    gpu_down(u, du, V * C * 4), gpu_down(g, dg, V * C * 4);
    double eu = 0, eg = 0, mg = 0;
    for (int i = 0; i < V * C; i++) eu = fmax(eu, fabs((double)u[i] - hu[i])), eg = fmax(eg, fabs((double)g[i] - hg[i])), mg = fmax(mg, fabs(hg[i]));
    printf("  device vs host: u max |err| %.2e, gradient %.2e of %.2e\n", eu, eg, mg);
    cudaFree(dx), cudaFree(du), cudaFree(dg);
    free(x), free(u), free(g), free(hu), free(hg);
    return !(eu < 1e-4) || !(eg < 1e-4 * mg);
}
ULTRA_TEST(gsslln);

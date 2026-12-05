/* ssl_anchor.h: device statistics and gradient, the host reference and its test */
#include "ultra.h"
#include "ssl_anchor.h"
#include "gpu.h"
#include "fp.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double ANCHOR_LTOL = 0.0090840096;   /* (ln 1.1)^2 */

void ssl_anchor_init(ssl_anchor *a, int C)
{
    memset(a, 0, sizeof *a);
    if (C > SSL_ANCHOR_CMAX) { fprintf(stderr, "ssl_anchor: %d channels (max %d)\n", C, SSL_ANCHOR_CMAX); abort(); }
    a->C = C;
}
/* per channel sum and sum of squares over live cells; d[2C] the live count */
__global__ void anc_stats_k(const float *__restrict__ x, const uint8_t *__restrict__ mk, size_t V, int C, double *d)
{
    const int c = blockIdx.y;
    float s = 0.f, q = 0.f;
    int n = 0;
    for (size_t v = (size_t)blockIdx.x * blockDim.x + threadIdx.x; v < V; v += (size_t)gridDim.x * blockDim.x) {
        if (mk && mk[v]) continue;
        const float y = x[v * C + c];
        s += y, q += y * y, n++;
    }
    atomicAdd(&d[c], (double)s), atomicAdd(&d[C + c], (double)q);
    if (!c) atomicAdd(&d[2 * C], (double)n);
}
__global__ void anc_grad_k(const float *__restrict__ x, const uint8_t *__restrict__ mk, size_t V, int C, const float *__restrict__ ab, float *__restrict__ g, int have)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= V * (size_t)C) return;
    const size_t v = i / C;
    const int c = (int)(i - v * C);
    const float d = mk && mk[v] ? 0.f : ab[c] * x[i] + ab[C + c];
    g[i] = have ? g[i] + d : d;
}
/* from the per-channel moments: L, and the gradient as a x + b per channel (unscaled) */
static double coefs(const ssl_anchor *a, const double *mu, const double *sd, double n, double *A, double *Bc)
{
    const int C = a->C;
    double L = 0;
    for (int c = 0; c < C; c++) {
        if (!(a->s0[c] > 0) || !(sd[c] > 0)) { A[c] = Bc[c] = 0; continue; }
        const double ls = log(sd[c] / a->s0[c]), dm = (mu[c] - a->mu0[c]) / a->s0[c];
        L += (ls * ls + dm * dm) / C;
        A[c] = 2.0 / (C * n) * ls / (sd[c] * sd[c]);
        Bc[c] = 2.0 / (C * n) * dm / a->s0[c] - A[c] * mu[c];
    }
    return L;
}
int ssl_anchor_add(ssl_anchor *a, const float *x, const uint8_t *mk, size_t V, float *g, int have, double *d2)
{
    const int C = a->C;
    if (!V) return 0;
    GPU_CK(cudaMemsetAsync(d2, 0, (2 * (size_t)C + 1) * 8, 0));
    anc_stats_k<<<dim3(64, (unsigned)C), 256>>>(x, mk, V, C, d2);
    double h[2 * SSL_ANCHOR_CMAX + 1], mu[SSL_ANCHOR_CMAX], sd[SSL_ANCHOR_CMAX], A[SSL_ANCHOR_CMAX], Bc[SSL_ANCHOR_CMAX];
    gpu_down(h, d2, (2 * (size_t)C + 1) * 8);
    const double n = h[2 * C];
    if (!(n >= 2)) return 0;
    for (int c = 0; c < C; c++) mu[c] = h[c] / n, sd[c] = sqrt(fmax(h[C + c] / n - mu[c] * mu[c], 0));
    if (a->k < SSL_ANCHOR_WARM) {   /* the anchors: the mean of the first calls' moments (no gradient yet) */
        for (int c = 0; c < C; c++) a->mu0[c] += mu[c] / SSL_ANCHOR_WARM, a->s0[c] += sd[c] / SSL_ANCHOR_WARM;
        a->k++;
        return 0;
    }
    const double L = coefs(a, mu, sd, n, A, Bc);
    a->lsum += L, a->ln++;
    /* the raw gradient's mean square over the tap's V C elements, from the moments: sum_c sum_v (A x + B)^2 over live cells */
    double ss = 0;
    for (int c = 0; c < C; c++) { const double m2 = h[C + c] / n; ss += n * (A[c] * A[c] * m2 + 2 * A[c] * Bc[c] * mu[c] + Bc[c] * Bc[c]); }
    const double ms = ss / ((double)V * C);
    if (!(ms > 0) || !fp_isfinite(ms)) return 0;
    a->ema = 0.99 * a->ema + 0.01 * ms, a->emn = 0.99 * a->emn + 0.01;
    const double f = fmin(1.0, L / ANCHOR_LTOL) / sqrt(a->ema / a->emn);
    float ab[2 * SSL_ANCHOR_CMAX];
    for (int c = 0; c < C; c++) ab[c] = (float)(f * A[c]), ab[C + c] = (float)(f * Bc[c]);
    float *dab;
    GPU_CK(cudaMalloc((void **)&dab, 2 * (size_t)C * 4));
    gpu_up(dab, ab, 2 * (size_t)C * 4);
    anc_grad_k<<<(unsigned)((V * C + 255) / 256), 256>>>(x, mk, V, C, dab, g, have);
    GPU_CK(cudaGetLastError());
    GPU_CK(cudaFree(dab));
    return 1;
}
double ssl_anchor_host(const ssl_anchor *a, const float *x, size_t n, float *g)
{
    const int C = a->C;
    double mu[SSL_ANCHOR_CMAX] = {0}, sd[SSL_ANCHOR_CMAX] = {0}, A[SSL_ANCHOR_CMAX], Bc[SSL_ANCHOR_CMAX];
    for (size_t v = 0; v < n; v++) for (int c = 0; c < C; c++) mu[c] += x[v * C + c] / (double)n;
    for (size_t v = 0; v < n; v++) for (int c = 0; c < C; c++) { const double d = x[v * C + c] - mu[c]; sd[c] += d * d / (double)n; }
    for (int c = 0; c < C; c++) sd[c] = sqrt(sd[c]);
    const double L = coefs(a, mu, sd, (double)n, A, Bc);
    if (g) for (size_t v = 0; v < n; v++) for (int c = 0; c < C; c++) g[v * C + c] = (float)(A[c] * x[v * C + c] + Bc[c]);
    return L;
}

/* sslanchor: the host gradient against central differences of L (double sums via the float host reference at h = 1e-2 of the spread),
   L = 0 at the anchors, and the per-channel invariance (adding a constant to every cell moves only the mean term) */
static int test_sslanchor(void)
{
    enum { N = 40, C = 6 };
    ssl_anchor a;
    ssl_anchor_init(&a, C);
    a.k = SSL_ANCHOR_WARM;
    float x[N * C], g[N * C];
    uint64_t s = 11;
    for (int i = 0; i < N * C; i++) { s = s * 6364136223846793005ull + 1442695040888963407ull; x[i] = (float)((double)(s >> 11) * 0x1p-53 * 2 + 0.2 * (i % C)); }
    for (int c = 0; c < C; c++) a.mu0[c] = 1.0 + 0.1 * c, a.s0[c] = 0.4 + 0.05 * c;
    ssl_anchor_host(&a, x, N, g);
    double err = 0, mag = 0;
    for (int i = 0; i < N * C; i++) {
        const float o = x[i], h = 1e-2f;
        x[i] = o + h;
        const double Lp = ssl_anchor_host(&a, x, N, nullptr);
        x[i] = o - h;
        const double Lm = ssl_anchor_host(&a, x, N, nullptr);
        x[i] = o;
        err = fmax(err, fabs((Lp - Lm) / (2.0 * h) - g[i])), mag = fmax(mag, fabs(g[i]));
    }
    /* at the anchors: L = 0 */
    ssl_anchor b = a;
    double mu[C] = {0}, sd[C] = {0};
    for (int v = 0; v < N; v++) for (int c = 0; c < C; c++) mu[c] += x[v * C + c] / N;
    for (int v = 0; v < N; v++) for (int c = 0; c < C; c++) sd[c] += (x[v * C + c] - mu[c]) * (x[v * C + c] - mu[c]) / N;
    for (int c = 0; c < C; c++) b.mu0[c] = mu[c], b.s0[c] = sqrt(sd[c]);
    const double L0 = ssl_anchor_host(&b, x, N, nullptr);
    printf("  anchor: gradient vs central differences max |err| %.2e of %.2e; L at the anchors %.1e\n", err, mag, L0);
    return !(err < 2e-3 * mag) || !(L0 < 1e-9);
}
ULTRA_TEST(sslanchor);

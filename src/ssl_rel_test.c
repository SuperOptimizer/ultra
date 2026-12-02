/* ssl_rel tests: srelgrad (numerical gradient of the head and of the tap through the pools), srelfit (the head learns an offset that the
   tokens carry, and the controls read chance: a shuffled partner, and tokens that carry no position), srelcross (sheets crossed on planar
   sheets), gsrel (device pools and spread against the reference) */
#include "ssl_rel_k.h"
#include "ultra.h"
#include "fp.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(c, ...) do { if (!(c)) { printf("  FAIL: " __VA_ARGS__); printf("\n"); bad++; } } while (0)
static uint64_t rs = 0x2545F4914F6CDD1Dull;
static double ur(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (double)(rs >> 11) * 0x1p-53; }
static double gn(void) { double u = ur(), v = ur(); return sqrt(-2 * log(u + 1e-300)) * cos(6.283185307179586 * v); }

/* a tap whose cells carry their position through C plane waves (pos = 1) or plain noise (pos = 0) */
static void field(float *t, const int n[3], int C, int pos)
{
    double k[64][3], ph[64];
    for (int c = 0; c < C; c++) { for (int a = 0; a < 3; a++) k[c][a] = 0.6 * gn() / n[a] * 4; ph[c] = 6.283 * ur(); }
    for (int z = 0; z < n[0]; z++)
        for (int y = 0; y < n[1]; y++)
            for (int x = 0; x < n[2]; x++) {
                const size_t v = ((size_t)z * n[1] + y) * n[2] + x;
                for (int c = 0; c < C; c++) t[v * C + c] = pos ? (float)sin(k[c][0] * z + k[c][1] * y + k[c][2] * x + ph[c]) : (float)gn();
            }
}
/* np pairs of side-S boxes, the targets their offset / S and a fake crossing count from it */
static void pairs(srel_pair *p, int np, const int n[3], int S)
{
    for (int i = 0; i < np; i++) {
        for (int a = 0; a < 3; a++) {
            p[i].a[a] = (int)(ur() * (n[a] - S + 1)), p[i].b[a] = (int)(ur() * (n[a] - S + 1));
            p[i].a[3 + a] = p[i].b[3 + a] = S;
            p[i].d[a] = (float)((p[i].b[a] - p[i].a[a]) / (double)S);
        }
        p[i].s = (float)log2(1 + fabs((double)p[i].d[0]) * 2);
    }
}

int test_srelgrad(void)
{
    int bad = 0;
    const int n[3] = {8, 8, 8}, C = 8;
    const size_t V = 512;
    srel_cfg c = {.cg = C, .hid = 12, .lr = 1e-3f};
    srel *q = srel_open(&c, -1, 3);
    float *t = malloc(V * C * 4), *g = calloc(V * C, 4);
    uint8_t mk[512];
    for (size_t v = 0; v < V; v++) mk[v] = ur() < 0.2;
    field(t, n, C, 1);
    srel_pair p[5];
    pairs(p, 5, n, 3);
    p[2].s = -1;
    /* fixed normalisers: run once to set the variance EMA, then compare against finite differences of srel_eval (no EMA update) */
    srel_loss(q, nullptr, t, mk, n, p, 5, g, nullptr);
    memset(q->g, 0, q->np * 4), memset(g, 0, V * C * 4);
    const double L0 = srel_loss(q, nullptr, t, mk, n, p, 5, g, nullptr);
    double e = 0, m = 0;
    for (int k = 0; k < 12; k++) {   /* head parameters */
        const size_t i = (size_t)(ur() * q->np);
        const float s = q->p[i];
        const double hstep = 1e-3;
        q->p[i] = (float)(s + hstep);
        const double lp = srel_eval(q, t, mk, n, p, 5, 0, nullptr);
        q->p[i] = (float)(s - hstep);
        const double lm = srel_eval(q, t, mk, n, p, 5, 0, nullptr);
        q->p[i] = s;
        const double num = (lp - lm) / (2 * hstep);
        e = fmax(e, fabs(num - q->g[i])), m = fmax(m, fabs(num));
    }
    double et = 0, mt = 0;
    for (int k = 0; k < 12; k++) {   /* tap values inside the pools */
        const srel_pair *pp = &p[k % 5];
        const size_t v = ((size_t)(pp->a[0] + 1) * n[1] + pp->a[1] + 1) * n[2] + pp->a[2] + (k % 3);
        const size_t i = v * C + (size_t)(k % C);
        const float s = t[i];
        const double hstep = 1e-2;
        t[i] = (float)(s + hstep);
        const double lp = srel_eval(q, t, mk, n, p, 5, 0, nullptr);
        t[i] = (float)(s - hstep);
        const double lm = srel_eval(q, t, mk, n, p, 5, 0, nullptr);
        t[i] = s;
        const double num = (lp - lm) / (2 * hstep);
        et = fmax(et, fabs(num - g[i])), mt = fmax(mt, fabs(num));
    }
    printf("  loss %.5f; head: max |numerical - analytic| %.2e of %.2e; tap: %.2e of %.2e\n", L0, e, m, et, mt);
    CHECK(fp_lt(e, 2e-3 * m + 1e-7) && fp_lt(et, 2e-3 * mt + 1e-7) && m > 0 && mt > 0, "gradient");
    srel_close(q);
    free(t), free(g);
    return bad;
}
ULTRA_TEST(srelgrad);

int test_srelfit(void)
{
    int bad = 0;
    const int n[3] = {16, 16, 16}, C = 24, S = 3, B = 32;
    const size_t V = 4096;
    float *t = malloc(V * C * 4), *g = malloc(V * C * 4);
    srel_pair p[B], h[256];
    double res[2][3];
    for (int pos = 1; pos >= 0; pos--) {
        rs = 99 + (uint64_t)pos;
        field(t, n, C, pos);
        srel_cfg c = {.cg = C, .hid = 64, .lr = 3e-3f};
        srel *q = srel_open(&c, -1, 5);
        for (int it = 0; it < 1500; it++) {
            pairs(p, B, n, S);
            srel_loss(q, nullptr, t, nullptr, n, p, B, g, nullptr);
            srel_apply(q);
        }
        pairs(h, 256, n, S);
        double o[2], os[2];
        srel_eval(q, t, nullptr, n, h, 256, 0, o);
        srel_eval(q, t, nullptr, n, h, 256, 1, os);
        res[pos][0] = o[0], res[pos][1] = os[0], res[pos][2] = o[1];
        printf("  tokens %s: held-out offset 1 - R^2 %.3f (shuffled partner %.3f), crossings %.3f (shuffled %.3f)\n",
               pos ? "carrying position" : "of noise", o[0], os[0], o[1], os[1]);
        srel_close(q);
    }
    CHECK(fp_lt(res[1][0], 0.3), "the head does not learn an offset the tokens carry");
    CHECK(res[1][1] > 0.8 && res[0][0] > 0.8, "a control below chance: shuffled %.3f, noise tokens %.3f", res[1][1], res[0][0]);
    free(t), free(g);
    return bad;
}
ULTRA_TEST(srelfit);

int test_srelcross(void)
{
    int bad = 0;
    enum { N = 96 };
    const size_t V = (size_t)N * N * N;
    float *sdf = malloc(V * 4);
    uint8_t *D = malloc(V);
    const double P = 10, T = 4;   /* sheets of thickness 4 every 10 voxels along z: material where z mod 10 < 4 */
    for (size_t v = 0; v < V; v++) {
        const double z = (double)(v / (N * N)), u = fmod(z, P);
        sdf[v] = (float)(u < T ? fmin(u + 0.5, T - u - 0.5) : -fmin(u - T + 0.5, P - u - 0.5)), D[v] = 1;
    }
    int ok = 1, tried = 0;
    for (int k = 0; k < 200; k++) {
        double a[3] = {5 + ur() * 86, 5 + ur() * 86, 5 + ur() * 86}, b[3] = {5 + ur() * 86, 5 + ur() * 86, 5 + ur() * 86};
        /* expected: steps of at most half a voxel visit every integer z between the rounded ends; a sheet is two material boundaries */
        const int c = srel_crossings(sdf, D, (const int[3]){N, N, N}, a, b);
        const long z0 = lrint(fmin(a[0], b[0])), z1 = lrint(fmax(a[0], b[0]));
        int ch = 0;
        for (long z = z0; z < z1; z++) ch += (fmod((double)z, P) < T) != (fmod((double)z + 1, P) < T);
        tried++;
        if (c != (ch + 1) / 2) { if (ok) printf("  z %.1f -> %.1f: %d crossings, expected %d\n", a[0], b[0], c, (ch + 1) / 2); ok = 0; }
    }
    D[(size_t)48 * N * N + 48 * N + 48] = 0;
    const int none = srel_crossings(sdf, D, (const int[3]){N, N, N}, (const double[3]){40, 48, 48}, (const double[3]){56, 48, 48});
    printf("  %d random segments through planar sheets: %s; a segment through a voxel without data: %d\n", tried, ok ? "all counts exact" : "COUNTS DIFFER", none);
    CHECK(ok && none == -1, "crossings");
    free(sdf), free(D);
    return bad;
}
ULTRA_TEST(srelcross);

#include <cuda_runtime_api.h>
int test_gsrel(void)
{
    GPU_TEST_DEV(dev);
    GPU_CK(cudaSetDevice(dev));
    int bad = 0;
    const int n[3] = {12, 14, 16}, C = 192;
    const size_t V = 12 * 14 * 16;
    float *t = malloc(V * C * 4), *gh = malloc(V * C * 4), *gd = malloc(V * C * 4), *dt, *dg;
    uint8_t *mk = malloc(V), *dm;
    for (size_t i = 0; i < V * C; i++) t[i] = (float)gn(), gh[i] = (float)(0.1 * gn());
    for (size_t v = 0; v < V; v++) mk[v] = ur() < 0.25;
    GPU_CK(cudaMalloc((void **)&dt, V * C * 4)), GPU_CK(cudaMalloc((void **)&dg, V * C * 4)), GPU_CK(cudaMalloc((void **)&dm, V));
    gpu_up(dt, t, V * C * 4), gpu_up(dg, gh, V * C * 4), gpu_up(dm, mk, V);
    srel_pair p[16];
    pairs(p, 16, n, 4);
    srel_cfg c = srel_defaults();
    srel *qh = srel_open(&c, -1, 7), *qd = srel_open(&c, dev, 7);
    double lh = 0, ld = 0, oh[2], od[2];
    for (int k = 0; k < 2; k++) {
        lh = srel_loss(qh, nullptr, t, mk, n, p, 16, gh, oh);
        ld = srel_loss(qd, nullptr, dt, dm, n, p, 16, dg, od);
    }
    gpu_down(gd, dg, V * C * 4);
    double e = 0, m = 0, ex = 0;
    for (size_t i = 0; i < V * C; i++) e = fmax(e, fabs(gd[i] - gh[i])), m = fmax(m, fabs(gh[i]));
    for (size_t i = 0; i < (size_t)32 * C; i++) ex = fmax(ex, fabs(qd->x[i] - qh->x[i]));
    int cs = 1;
    for (int i = 0; i < 32; i++) cs &= qd->cnt[i] == qh->cnt[i];
    printf("  16 pairs of 4^3 boxes, 25 %% masked cells: tokens max |diff| %.2e, counts %s; loss %.6f / %.6f; tap gradient max |diff| %.2e of %.2e\n",
           ex, cs ? "equal" : "DIFFER", ld, lh, e, m);
    CHECK(fp_lt(ex, 1e-5) && cs && fp_lt(fabs(ld - lh), 1e-5 * lh) && fp_lt(e, 1e-5 * m), "device off the reference");
    srel_close(qh), srel_close(qd);
    cudaFree(dt), cudaFree(dg), cudaFree(dm);
    free(t), free(gh), free(gd), free(mk);
    return bad;
}
ULTRA_TEST(gsrel);

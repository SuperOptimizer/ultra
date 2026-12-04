/* ssl_aux.h: the vic term (host) and the d_1 grey head (host reference, state, Adam; the arena pass on the device in ssl_aux.cu) */
#include "ssl_aux.h"
#include "ultra.h"
#include "fp.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- vic ---- */
double ssl_aux_vic(const float *x, int n, int C, double *gamma, float *g)
{
    memset(g, 0, (size_t)n * C * 4);
    if (n < 2 || C < 2) return 0;
    double *mu = calloc((size_t)C, 8), *s = calloc((size_t)C, 8), *R = calloc((size_t)C * C, 8), *G = calloc((size_t)n * C, 8);
    for (int v = 0; v < n; v++) for (int c = 0; c < C; c++) mu[c] += x[(size_t)v * C + c];
    for (int c = 0; c < C; c++) mu[c] /= n;
    double sm = 0;
    for (int v = 0; v < n; v++) for (int c = 0; c < C; c++) { const double y = x[(size_t)v * C + c] - mu[c]; s[c] += y * y; }
    for (int c = 0; c < C; c++) sm += sqrt(s[c] / n);
    if (!(*gamma > 0)) *gamma = sm / C > 0 ? sm / C : 1;
    const double ga = *gamma, eps = 1e-4 * ga * ga;
    for (int c = 0; c < C; c++) s[c] = sqrt(s[c] / n + eps);
    /* z = y / s; R = z^T z / n */
    double *z = malloc((size_t)n * C * 8);
    for (int v = 0; v < n; v++) for (int c = 0; c < C; c++) z[(size_t)v * C + c] = (x[(size_t)v * C + c] - mu[c]) / s[c];
    for (int v = 0; v < n; v++) {
        const double *zv = z + (size_t)v * C;
        for (int a = 0; a < C; a++) for (int b = a; b < C; b++) R[(size_t)a * C + b] += zv[a] * zv[b];
    }
    for (int a = 0; a < C; a++) for (int b = a; b < C; b++) R[(size_t)a * C + b] /= n, R[(size_t)b * C + a] = R[(size_t)a * C + b];
    double Lv = 0, Lc = 0;
    for (int c = 0; c < C; c++) { const double l = log(s[c] / ga); Lv += l * l; }
    Lv /= C;
    const double k = 1.0 / ((double)C * (C - 1));
    for (int a = 0; a < C; a++) for (int b = 0; b < C; b++) if (a != b) Lc += R[(size_t)a * C + b] * R[(size_t)a * C + b];
    Lc *= k;
    /* the correlation term's gradient at z: dL/dz_va = 4 k / n sum_{b != a} R_ab z_vb; then through z = y / s (s from y) and the mean */
    for (int v = 0; v < n; v++) {
        const double *zv = z + (size_t)v * C;
        for (int a = 0; a < C; a++) {
            double t = 0;
            for (int b = 0; b < C; b++) if (b != a) t += R[(size_t)a * C + b] * zv[b];
            G[(size_t)v * C + a] = 4 * k / n * t;
        }
    }
    for (int a = 0; a < C; a++) {
        double gz = 0;
        for (int v = 0; v < n; v++) gz += G[(size_t)v * C + a] * z[(size_t)v * C + a];
        gz /= n;
        const double lv = 2.0 / C * log(s[a] / ga);   /* dLv/ds_a = lv / s_a; ds_a/dy_va = z_va / (n) */
        double gm = 0;
        for (int v = 0; v < n; v++) {
            const size_t i = (size_t)v * C + a;
            const double dy = (G[i] - z[i] * gz) / s[a] + lv * z[i] / (n * s[a]);
            G[i] = dy, gm += dy;
        }
        gm /= n;
        for (int v = 0; v < n; v++) g[(size_t)v * C + a] = (float)(G[(size_t)v * C + a] - gm);
    }
    free(mu), free(s), free(R), free(G), free(z);
    return Lv + Lc;
}

/* ---- the d_1 grey head ---- */
struct ssl_mgm1 {
    int gpu;
    float W[MGM1_OUT * MGM1_C], b[MGM1_OUT];
    float dW[MGM1_OUT * MGM1_C], db[MGM1_OUT];
    float m[MGM1_OUT * (MGM1_C + 1)], v[MGM1_OUT * (MGM1_C + 1)];
    long t;
    double ema, emac;   /* the balancer: EMA of the d_1 gradient's mean square and its bias correction */
    void *dev;          /* ssl_aux.cu's state */
};
void *ssl_mgm1_dev_open(void);
void ssl_mgm1_dev_close(void *);
double ssl_mgm1_dev_arena(void *, const float *W, const float *b, int fresh, const float *tap1, const uint8_t *target, const uint8_t *mask, const int n[3],
                          double w, float *g1, float *dW, float *db);
double ssl_mgm1_dev_ms(void *, float *g1, size_t n, float scale);

static double gauss(uint64_t *s)
{
    double a = 0;
    for (int i = 0; i < 12; i++) { *s = *s * 6364136223846793005ull + 1442695040888963407ull; a += (double)(*s >> 11) * 0x1p-53; }
    return a - 6;
}
ssl_mgm1 *ssl_mgm1_open(int gpu, uint64_t seed)
{
    ssl_mgm1 *h = calloc(1, sizeof *h);
    h->gpu = gpu;
    uint64_t s = seed * 0x9e3779b97f4a7c15ull + 77;
    for (int i = 0; i < MGM1_OUT * MGM1_C; i++) h->W[i] = (float)(gauss(&s) * sqrt(2.0 / MGM1_C));
    if (gpu >= 0) h->dev = ssl_mgm1_dev_open();
    return h;
}
void ssl_mgm1_close(ssl_mgm1 *h)
{
    if (!h) return;
    if (h->dev) ssl_mgm1_dev_close(h->dev);
    free(h);
}
double ssl_mgm1_ref(const float *W, const float *b, const float *tap1, const uint8_t *target, const uint8_t *mask, const int n[3], double w,
                    float *dW, float *db, float *g1)
{
    const int m[3] = {n[0] / 2, n[1] / 2, n[2] / 2};
    const size_t V1 = (size_t)m[0] * m[1] * m[2];
    memset(g1, 0, V1 * MGM1_C * 4);
    double L = 0;
    long cnt = 0;
    for (int pass = 0; pass < 2; pass++)   /* the count first: every gradient is w / count */
        for (int z = 0; z < n[0]; z++)
            for (int y = 0; y < n[1]; y++)
                for (int x = 0; x < n[2]; x++) {
                    const size_t v = ((size_t)z * n[1] + y) * n[2] + x;
                    if (!(mask[v] && target[v])) continue;
                    if (!pass) { cnt++; continue; }
                    const size_t c = ((size_t)(z / 2) * m[1] + y / 2) * m[2] + x / 2;
                    const int sub = (z & 1) * 4 + (y & 1) * 2 + (x & 1), bin = target[v] >> 4;
                    const float *f = tap1 + c * MGM1_C;
                    double lg[16], mx = -1e300, Z = 0;
                    for (int k = 0; k < 16; k++) {
                        const float *wr = W + (size_t)(sub * 16 + k) * MGM1_C;
                        double a = b[sub * 16 + k];
                        for (int i = 0; i < MGM1_C; i++) a += (double)wr[i] * (f[i] > 0 ? f[i] : 0);
                        lg[k] = a, mx = fmax(mx, a);
                    }
                    for (int k = 0; k < 16; k++) Z += exp(lg[k] - mx);
                    L += -(lg[bin] - mx - log(Z));
                    const double sc = w / cnt;
                    for (int k = 0; k < 16; k++) {
                        const double d = sc * (exp(lg[k] - mx) / Z - (k == bin));
                        const int o = sub * 16 + k;
                        db[o] += (float)d;
                        for (int i = 0; i < MGM1_C; i++) {
                            const float r = f[i] > 0 ? f[i] : 0;
                            dW[(size_t)o * MGM1_C + i] += (float)(d * r);
                            if (f[i] > 0) g1[c * MGM1_C + i] += (float)(d * W[(size_t)o * MGM1_C + i]);
                        }
                    }
                }
    return cnt ? w * L / cnt : 0;
}
double ssl_mgm1_arena(ssl_mgm1 *h, const float *tap1, const uint8_t *target, const uint8_t *mask, const int n[3], double w, float *g1)
{
    if (h->dev) return ssl_mgm1_dev_arena(h->dev, h->W, h->b, 0, tap1, target, mask, n, w, g1, h->dW, h->db);
    return ssl_mgm1_ref(h->W, h->b, tap1, target, mask, n, w, h->dW, h->db, g1);
}
void ssl_mgm1_balance(ssl_mgm1 *h, float *g1, size_t n)
{
    double ms = 0;
    if (h->dev) ms = ssl_mgm1_dev_ms(h->dev, g1, n, 1.f);
    else { for (size_t i = 0; i < n; i++) ms += (double)g1[i] * g1[i]; ms /= n ? n : 1; }
    if (!(ms > 0) || !fp_isfinite(ms)) return;
    h->ema = 0.99 * h->ema + 0.01 * ms, h->emac = 0.99 * h->emac + 0.01;
    const float sc = (float)(1 / sqrt(h->ema / h->emac));
    if (h->dev) ssl_mgm1_dev_ms(h->dev, g1, n, sc);
    else for (size_t i = 0; i < n; i++) g1[i] *= sc;
}
void ssl_mgm1_step(ssl_mgm1 *h, double lr)
{
    const double b1 = 0.9, b2 = 0.999, e = 1e-8;
    h->t++;
    const double c1 = 1 - pow(b1, (double)h->t), c2 = 1 - pow(b2, (double)h->t);
    const int NW = MGM1_OUT * MGM1_C;
    for (int i = 0; i < NW + MGM1_OUT; i++) {
        float *p = i < NW ? &h->W[i] : &h->b[i - NW];
        const float gr = i < NW ? h->dW[i] : h->db[i - NW];
        if (!fp_isfinite(gr)) continue;
        h->m[i] = (float)(b1 * h->m[i] + (1 - b1) * gr), h->v[i] = (float)(b2 * h->v[i] + (1 - b2) * gr * gr);
        *p -= (float)(lr * (h->m[i] / c1) / (sqrt(h->v[i] / c2) + e));
    }
    memset(h->dW, 0, sizeof h->dW), memset(h->db, 0, sizeof h->db);
}
void ssl_mgm1_save(const ssl_mgm1 *h, ckpt *k)
{
    const int NW = MGM1_OUT * MGM1_C, NP = NW + MGM1_OUT;
    float *f = malloc(sizeof(float) * (3 * (size_t)NP + 4));
    memcpy(f, h->W, NW * 4), memcpy(f + NW, h->b, MGM1_OUT * 4), memcpy(f + NP, h->m, NP * 4), memcpy(f + 2 * NP, h->v, NP * 4);
    const double tt = (double)h->t;
    memcpy(f + 3 * NP, &tt, 8), f[3 * NP + 2] = (float)h->ema, f[3 * NP + 3] = (float)h->emac;
    ckpt_add(k, "mgm1", (int[]){3 * NP + 4}, 1, f);
    free(f);
}
int ssl_mgm1_load(ssl_mgm1 *h, const ckpt *k)
{
    const int NW = MGM1_OUT * MGM1_C, NP = NW + MGM1_OUT;
    const ckpt_t *t = ckpt_get(k, "mgm1");
    if (!t || t->n != (size_t)(3 * NP + 4)) return -1;
    memcpy(h->W, t->d, NW * 4), memcpy(h->b, t->d + NW, MGM1_OUT * 4), memcpy(h->m, t->d + NP, NP * 4), memcpy(h->v, t->d + 2 * NP, NP * 4);
    double tt;
    memcpy(&tt, t->d + 3 * NP, 8);
    h->t = (long)tt, h->ema = t->d[3 * NP + 2], h->emac = t->d[3 * NP + 3];
    return 0;
}

/* ---- tests ---- */
/* vic: the gradient against central differences (double-precision loss), the anchor taken from the first call, a correlated sample's
   correlation term well above an independent one's, and the loss 0 at the anchor scale with independent channels (up to sampling) */
static int test_sslvic(void)
{
    enum { N = 200, C = 6 };
    float x[N * C], g[N * C], g0[N * C];
    uint64_t s = 3;
    for (int v = 0; v < N; v++) {
        const double c = gauss(&s);
        for (int k = 0; k < C; k++) x[v * C + k] = (float)(2.0 + 1.5 * (k < 3 ? c + 0.5 * gauss(&s) : gauss(&s)) * (1 + 0.2 * k));
    }
    double gam = 0;
    const double L0 = ssl_aux_vic(x, N, C, &gam, g0);
    double err = 0, mag = 0;
    for (int i = 0; i < N * C; i += 7) {
        const float o = x[i];
        const double h = 1e-2;
        double g1 = gam, g2 = gam;
        x[i] = (float)(o + h);
        const double Lp = ssl_aux_vic(x, N, C, &g1, g);
        x[i] = (float)(o - h);
        const double Lm = ssl_aux_vic(x, N, C, &g2, g);
        x[i] = o;
        const double fd = (Lp - Lm) / (2 * h);
        err = fmax(err, fabs(fd - g0[i])), mag = fmax(mag, fabs(g0[i]));
    }
    /* independent channels at the anchor scale: only sampling noise remains */
    float y[N * C];
    for (int i = 0; i < N * C; i++) y[i] = (float)(5 + gauss(&s));
    double ga = 1.0;
    const double Li = ssl_aux_vic(y, N, C, &ga, g);
    printf("  vic: anchor %.3f (the first call's mean channel std), loss %.4f; gradient vs central differences max |err| %.2e of max |g| %.2e; independent channels at the anchor: loss %.4f\n",
           gam, L0, err, mag, Li);
    return !(gam > 0) || !(err < 0.02 * mag) || !(Li < 0.05) || !(L0 > 5 * Li);
}
ULTRA_TEST(sslvic);

/* mgm_d1: the host reference's gradients (head and d_1) against central differences, and the Adam step lowering the loss */
static int test_sslmgm1(void)
{
    const int n[3] = {8, 8, 8};
    enum { V = 512, V1 = 64 };
    static float tap[V1 * MGM1_C], g1[V1 * MGM1_C], gt[V1 * MGM1_C];
    static uint8_t tg[V], mk[V];
    uint64_t s = 9;
    for (int i = 0; i < V1 * MGM1_C; i++) tap[i] = (float)gauss(&s);
    for (int v = 0; v < V; v++) tg[v] = (uint8_t)(v * 37 % 256), mk[v] = v % 3 != 0;
    ssl_mgm1 *h = ssl_mgm1_open(-1, 4);
    static float dW[MGM1_OUT * MGM1_C], db[MGM1_OUT], t1[MGM1_OUT * MGM1_C], t2[MGM1_OUT];
    const double w = 0.7, L = ssl_mgm1_ref(h->W, h->b, tap, tg, mk, n, w, dW, db, g1);
    double e1 = 0, m1 = 0, e2 = 0, m2 = 0;
    for (int i = 0; i < V1 * MGM1_C; i += 13) {   /* d_1: away from the ReLU kink */
        if (fabsf(tap[i]) < 0.05f) continue;
        const float o = tap[i];
        const double hh = 1e-3;
        tap[i] = (float)(o + hh);
        const double Lp = ssl_mgm1_ref(h->W, h->b, tap, tg, mk, n, w, t1, t2, gt);
        tap[i] = (float)(o - hh);
        const double Lm = ssl_mgm1_ref(h->W, h->b, tap, tg, mk, n, w, t1, t2, gt);
        tap[i] = o;
        e1 = fmax(e1, fabs((Lp - Lm) / (2 * hh) - g1[i])), m1 = fmax(m1, fabs(g1[i]));
    }
    for (int i = 0; i < MGM1_OUT * MGM1_C; i += 31) {
        const float o = h->W[i];
        const double hh = 1e-3;
        h->W[i] = (float)(o + hh);
        const double Lp = ssl_mgm1_ref(h->W, h->b, tap, tg, mk, n, w, t1, t2, gt);
        h->W[i] = (float)(o - hh);
        const double Lm = ssl_mgm1_ref(h->W, h->b, tap, tg, mk, n, w, t1, t2, gt);
        h->W[i] = o;
        e2 = fmax(e2, fabs((Lp - Lm) / (2 * hh) - dW[i])), m2 = fmax(m2, fabs(dW[i]));
    }
    /* the Adam step through the public path */
    double La = 0;
    for (int it = 0; it < 30; it++) { La = ssl_mgm1_arena(h, tap, tg, mk, n, 1.0, g1); ssl_mgm1_step(h, 1e-2); }
    ckpt *k = ckpt_new();
    ssl_mgm1_save(h, k);
    ssl_mgm1 *h2 = ssl_mgm1_open(-1, 99);
    const int ld = ssl_mgm1_load(h2, k);
    const int same = !ld && !memcmp(h->W, h2->W, sizeof h->W) && h2->t == h->t;
    ckpt_free(k);
    printf("  mgm_d1: loss %.4f (log 16 = %.4f); d_1 gradient vs differences max |err| %.2e of %.2e, head %.2e of %.2e; 30 Adam steps: %.4f; save / load %s\n",
           L / w, log(16.0), e1, m1, e2, m2, La, same ? "identical" : "DIFFER");
    ssl_mgm1_close(h), ssl_mgm1_close(h2);
    return !(e1 < 0.02 * m1) || !(e2 < 0.02 * m2) || !(La < 0.8 * L / w) || !same;
}
ULTRA_TEST(sslmgm1);

/* the device's arena pass equals the host reference (loss, d_1 gradient, head gradient), and the balancer's mean square */
#include "gpu.h"
#include <cuda_runtime_api.h>
static int test_gsslmgm1(void)
{
    GPU_TEST_DEV(dev);
    const int n[3] = {32, 32, 32};
    enum { V = 32768, V1 = 4096 };
    static float tap[V1 * MGM1_C], g1[V1 * MGM1_C], gr[V1 * MGM1_C];
    static uint8_t tg[V], mk[V];
    uint64_t s = 5;
    for (int i = 0; i < V1 * MGM1_C; i++) tap[i] = (float)gauss(&s);
    for (int v = 0; v < V; v++) tg[v] = (uint8_t)(v % 11 ? v * 37 % 256 : 0), mk[v] = v % 3 != 0;
    ssl_mgm1 *h = ssl_mgm1_open(dev, 4);
    static float dW[MGM1_OUT * MGM1_C], db[MGM1_OUT];
    const double Lr = ssl_mgm1_ref(h->W, h->b, tap, tg, mk, n, 0.6, dW, db, gr);
    float *dt, *dg;
    uint8_t *dtg, *dmk;
    GPU_CK(cudaMalloc((void **)&dt, sizeof tap)), GPU_CK(cudaMalloc((void **)&dg, sizeof g1)), GPU_CK(cudaMalloc((void **)&dtg, V)), GPU_CK(cudaMalloc((void **)&dmk, V));
    gpu_up(dt, tap, sizeof tap), gpu_up(dtg, tg, V), gpu_up(dmk, mk, V);
    const double Ld = ssl_mgm1_arena(h, dt, dtg, dmk, n, 0.6, dg);
    gpu_down(g1, dg, sizeof g1);
    double e1 = 0, m1 = 0, e2 = 0, m2 = 0;
    for (int i = 0; i < V1 * MGM1_C; i++) e1 = fmax(e1, fabs(g1[i] - gr[i])), m1 = fmax(m1, fabs(gr[i]));
    for (int i = 0; i < MGM1_OUT * MGM1_C; i++) e2 = fmax(e2, fabs(h->dW[i] - dW[i])), m2 = fmax(m2, fabs(dW[i]));
    double ms = 0;
    for (int i = 0; i < V1 * MGM1_C; i++) ms += (double)g1[i] * g1[i];
    const double msd = ssl_mgm1_dev_ms(h->dev, dg, V1 * MGM1_C, 1.f);
    printf("  device vs host: loss %.6f / %.6f; d_1 gradient max |err| %.2e of %.2e; head %.2e of %.2e; mean square %.4e / %.4e\n", Ld, Lr, e1, m1, e2, m2, msd, ms / (V1 * MGM1_C));
    cudaFree(dt), cudaFree(dg), cudaFree(dtg), cudaFree(dmk);
    ssl_mgm1_close(h);
    return !(fabs(Ld / Lr - 1) < 1e-4) || !(e1 < 1e-4 * m1 + 1e-9) || !(e2 < 1e-3 * m2) || !(fabs(msd / (ms / (V1 * MGM1_C)) - 1) < 1e-4);
}
ULTRA_TEST(gsslmgm1);

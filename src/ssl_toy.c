/* ssltoy (A5 of the SSL programme; ssl-audit 2026-12-04): does the self-distillation objective, as the trainer runs it (ssl_train.c's
   step on the real net, heads at ssl_head's sizes, Muon, the balancer, the teacher), learn structure planted in synthetic volumes, and
   does it keep the backbone's activations healthy?

   Volumes: papyrus-like sheets (bright bands of pitch 10-16 voxels along a random normal, per place) carrying in-sheet "fibres" of a
   period that is the place's hidden class (4 classes: 3, 4.5, 7, 11 voxels; direction in the sheet plane at random per place). Every
   view gets its own nuisance: contrast x0.6-1.5, offset +-20 grey, white noise sigma 2-16. Two views of a place share its class, its
   sheets and its fibres, never their nuisance: the class is what SSL should keep, the nuisance what it should drop.
   A step: P places, each 2 globals of 96^3 (offsets on the 8-voxel grid, cell map between them, block masks 2^3 tokens over ~30 % of
   the tokens, filled with the view's median grey) and 4 locals of 32^3, through ssl_train_toy_step.

   Read-outs, on 64 held places (16 per class, one view each, fixed seed), from the student's masters:
   - linear probe of the class (ridge one-vs-rest on z-scored features, ridge weight by 4-fold CV on the fit half, scored on the other
     half; also a 4-per-class few-shot fit): features pooled d_5 (192) and pooled d_3 (128), stored pre-activation as `ultra feat`
     dumps them, and their relu means; against the same net at step 0 (the untrained control) and grey statistics of the view;
   - the act record's statistics (docs/MONITOR.md) of every conv against step 0: RMS ratio, ReLU-active share of d_0a, effective rank.
   `ultra ssltoy [--steps N] [--places P] [--arms LIST] [--seed S]` (GPU 0 unless --gpu); arms: base (w_sd), hn (w_sd + ssl_headnorm),
   mgm (w_sd + w_mgm), hnmgm, vic, hnvic, mgm1 (w_sd + w_mgm + mgm_d1), hnmgm1. The test gssltoy runs the arms the acceptance names. */
#include "ssl_train.h"
#include "ssl_ln.h"
#include "ssl_data.h"
#include "ssl_head.h"
#include "net_gpu.h"
#include "actstat.h"
#include "intro.h"
#include "cfg.h"
#include "ref.h"
#include "gpu.h"
#include "ultra.h"
#include "fp.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>

int ssl_train_toy_step(ssl_train *, ssld_sample *, int P, uint64_t step, ssl_stats *);

enum { TG = 96, TL = 32, TR = 128, NLOC = 4, NCLS = 4, NEVAL = 64, TOKS = TG / SSLD_TOK };
static const double CLS_LAM[NCLS] = {3.0, 4.5, 7.0, 11.0};
static double tnow(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint64_t sm64(uint64_t *s) { uint64_t z = (*s += 0x9e3779b97f4a7c15ull); z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ull; z = (z ^ z >> 27) * 0x94d049bb133111ebull; return z ^ z >> 31; }
static double u01(uint64_t *s) { return ((double)(sm64(s) >> 11) + 0.5) * 0x1p-53; }
static double gau(uint64_t *s) { return sqrt(-2 * log(u01(s))) * cos(6.283185307179586 * u01(s)); }
/* a cheap unit normal for the views' noise: Irwin-Hall of 4 bytes of one draw (sd of the sum 147.8) */
static double gau4(uint64_t *s) { const uint64_t r = sm64(s); return ((double)(r & 255) + (double)(r >> 8 & 255) + (double)(r >> 16 & 255) + (double)(r >> 24 & 255) - 510.0) / 147.8; }

typedef struct { int cls; double o[3], n[3], f[3], pitch, phase, lam, psi; } tplace;
typedef struct { double c, off, sig; } tlook;
static void unit(double *v) { const double q = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); for (int a = 0; a < 3; a++) v[a] /= q; }
static tplace place_new(int cls, uint64_t *s)
{
    tplace p = {.cls = cls};
    for (int a = 0; a < 3; a++) p.o[a] = 1e4 * u01(s), p.n[a] = gau(s);
    unit(p.n);
    double r[3] = {gau(s), gau(s), gau(s)}, d = r[0] * p.n[0] + r[1] * p.n[1] + r[2] * p.n[2];
    for (int a = 0; a < 3; a++) p.f[a] = r[a] - d * p.n[a];   /* a fibre direction in the sheet plane */
    unit(p.f);
    p.pitch = 10 + 6 * u01(s), p.phase = u01(s), p.lam = CLS_LAM[cls], p.psi = 6.283185307179586 * u01(s);
    return p;
}
/* the clean grey at region position (z, y, x): air 30, sheets up to 200, fibres +-40 % of the sheet */
static double clean(const tplace *p, double z, double y, double x)
{
    const double X[3] = {p->o[0] + z, p->o[1] + y, p->o[2] + x};
    const double sn = (p->n[0] * X[0] + p->n[1] * X[1] + p->n[2] * X[2]) / p->pitch + p->phase;
    double h = cos(6.283185307179586 * sn);
    h = h > 0 ? h * h * h * h : 0;
    const double fb = cos(6.283185307179586 * (p->f[0] * X[0] + p->f[1] * X[1] + p->f[2] * X[2]) / p->lam + p->psi);
    return 30 + 170 * h * (1 + 0.4 * fb);
}
static tlook look_new(uint64_t *s) { return (tlook){exp(log(0.6) + (log(1.5) - log(0.6)) * u01(s)), -20 + 40 * u01(s), 2 + 14 * u01(s)}; }
static uint8_t q8(double v) { return (uint8_t)(v < 1 ? 1 : v > 255 ? 255 : v + 0.5); }
/* the clean region TR^3 of a place */
static float *region(const tplace *p)
{
    float *r = malloc((size_t)TR * TR * TR * 4);
    for (int z = 0; z < TR; z++) for (int y = 0; y < TR; y++) for (int x = 0; x < TR; x++) r[((size_t)z * TR + y) * TR + x] = (float)clean(p, z, y, x);
    return r;
}
/* a view of side n at region offset o: tch (with the look), ref (clean) */
static void view_make(const float *rg, const int o[3], int n, const tlook *lk, uint64_t *s, uint8_t *tch, uint8_t *ref)
{
    for (int z = 0; z < n; z++)
        for (int y = 0; y < n; y++)
            for (int x = 0; x < n; x++) {
                const size_t i = ((size_t)z * n + y) * n + x;
                const double c = rg[((size_t)(o[0] + z) * TR + o[1] + y) * TR + o[2] + x];
                if (ref) ref[i] = q8(c);
                tch[i] = q8(30 + lk->off + lk->c * (c - 30) + lk->sig * gau4(s));
            }
}
static uint8_t median(const uint8_t *v, size_t n)
{
    size_t h[256] = {0}, acc = 0;
    for (size_t i = 0; i < n; i++) h[v[i]]++;
    for (int g = 1; g < 256; g++) if ((acc += h[g]) * 2 >= n) return (uint8_t)g;
    return 128;
}
/* one place's sample: 2 globals (masked, cell map, scored tokens at least 2 tokens inside both) and NLOC locals */
static void sample_make(ssld_sample *sm, const tplace *p, uint64_t *s)
{
    float *rg = region(p);
    memset(sm, 0, sizeof *sm);
    sm->nv = 2 + NLOC, sm->ng = 2;
    const int T = TOKS, nt = T * T * T, E = 2;
    int og[2][3];
    for (int a = 0; a < 2; a++)
        for (int k = 0; k < 3; k++) og[a][k] = 8 * (int)(sm64(s) % 3);
    for (int a = 0; a < sm->nv; a++) {
        ssld_view *v = &sm->v[a];
        const int n = a < 2 ? TG : TL;
        const size_t V = (size_t)n * n * n;
        int o[3];
        for (int k = 0; k < 3; k++) o[k] = a < 2 ? og[a][k] : 8 * (int)(sm64(s) % ((TR - TL) / 8 + 1));
        v->n = n, v->global = a < 2;
        for (int k = 0; k < 3; k++) v->o[k] = o[k];
        const tlook lk = look_new(s);
        v->ct = malloc(V);
        if (a >= 2) { view_make(rg, o, n, &lk, s, v->ct, nullptr); continue; }
        v->tch = malloc(V), v->ref = malloc(V), v->mask = calloc((size_t)nt, 1);
        view_make(rg, o, n, &lk, s, v->tch, v->ref);
        v->masked = 1, v->fill = median(v->tch, V);
        for (int bz = 0; bz < T; bz += 2)   /* 2^3-token blocks, 30 % of them */
            for (int by = 0; by < T; by += 2)
                for (int bx = 0; bx < T; bx += 2) {
                    if (u01(s) >= 0.3) continue;
                    for (int dz = 0; dz < 2; dz++) for (int dy = 0; dy < 2; dy++) for (int dx = 0; dx < 2; dx++)
                        v->mask[((bz + dz) * T + by + dy) * T + bx + dx] = 1;
                }
        for (int u = 0; u < nt; u++) v->nmask += v->mask[u];
        v->ratio = (double)v->nmask / nt;
        memcpy(v->ct, v->tch, V);
        for (size_t i = 0; i < V; i++) {
            const size_t z = i / ((size_t)n * n), y = i / n % n, x = i % n;
            if (v->mask[(z / SSLD_TOK * T + y / SSLD_TOK) * T + x / SSLD_TOK]) v->ct[i] = v->fill;
        }
    }
    for (int a = 0; a < 2; a++) {
        sm->map[a] = malloc((size_t)nt * 4), sm->score[a] = calloc((size_t)nt, 1);
        const int d[3] = {(og[a][0] - og[1 - a][0]) / 8, (og[a][1] - og[1 - a][1]) / 8, (og[a][2] - og[1 - a][2]) / 8};
        for (int u = 0; u < nt; u++) {
            const int t[3] = {u / (T * T), u / T % T, u % T}, q[3] = {t[0] + d[0], t[1] + d[1], t[2] + d[2]};
            int in = 1, inner = 1;
            for (int k = 0; k < 3; k++) {
                in &= q[k] >= 0 && q[k] < T;
                inner &= t[k] >= E && t[k] < T - E && q[k] >= E && q[k] < T - E;
            }
            sm->map[a][u] = in ? (q[0] * T + q[1]) * T + q[2] : -1;
            sm->score[a][u] = in && inner && sm->v[a].mask[u];
            sm->nscore[a] += sm->score[a][u];
        }
    }
    free(rg);
}
typedef struct { ssld_sample *sm; tplace p; uint64_t s; } tjob;
static void *sample_th(void *a) { tjob *j = a; sample_make(j->sm, &j->p, &j->s); return nullptr; }
/* P places of a step, one thread each */
static void step_samples(ssld_sample *sm, int P, uint64_t *s)
{
    tjob j[16];
    pthread_t th[16];
    for (int p = 0; p < P; p++) j[p] = (tjob){&sm[p], place_new((int)(sm64(s) % NCLS), s), sm64(s)};
    for (int p = 0; p < P; p++) ultra_spawn(&th[p], sample_th, &j[p], "ssltoy");
    for (int p = 0; p < P; p++) pthread_join(th[p], nullptr);
}

/* ---- read-outs ---- */
typedef struct { int dim; float *x; } tfeat;   /* x [NEVAL][dim] */
typedef struct { double rms[REF_HEAD], pos[REF_HEAD], erank[REF_HEAD]; } tact;
typedef struct { gnet *g; double *dacc; size_t off[REF_HEAD + 1]; } thook;
static void act_cb(void *ctx, int what, int i, const uint8_t *d)
{
    thook *h = ctx;
    if (what != 4 || i < 0 || i >= REF_HEAD) return;
    const refcv *c = &h->g->r->cv[i];
    const size_t V = (size_t)(h->g->n[0] >> c->lev) * (size_t)(h->g->n[1] >> c->lev) * (size_t)(h->g->n[2] >> c->lev);
    act_mx(d, c->co, V, V > 65536 ? V / 65536 : 1, h->dacc + h->off[i]);
}
enum { F5, F3, F5R, F3R, F5N, F3N, FGREY, NF };   /* F5N / F3N: the mean of LN(relu(tap)) per cell (ssl_ln.h), what cfg ssl_headnorm's heads pool */
static const char *FNAME[NF] = {"d5", "d3", "relu d5", "relu d3", "LN d5", "LN d3", "grey"};
/* features and activation statistics of the eval views at masters P (host) */
static void readout(gnet *g, const float *P, uint8_t *const *ev, tfeat *F, tact *A)
{
    const int n[3] = {TG, TG, TG}, n5 = TG / 32, n3 = TG / 8;
    const size_t V = (size_t)TG * TG * TG, V5 = (size_t)n5 * n5 * n5, V3 = (size_t)n3 * n3 * n3;
    const int dims[NF] = {192, 128, 192, 128, 192, 128, 7};
    for (int f = 0; f < NF; f++) F[f].dim = dims[f], F[f].x = calloc((size_t)NEVAL * dims[f], 4);
    uint8_t *prob = malloc(32 * V);
    float *d5, *d3, *h5 = malloc(V5 * 192 * 4), *h3 = malloc(V3 * 128 * 4);
    GPU_CK(cudaMalloc((void **)&d5, V5 * 192 * 4)), GPU_CK(cudaMalloc((void **)&d3, V3 * 128 * 4));
    thook h = {g, nullptr, {0}};
    for (int i = 0; i < REF_HEAD; i++) h.off[i + 1] = h.off[i] + act_acc_n(g->r->cv[i].co);
    GPU_CK(cudaMalloc((void **)&h.dacc, h.off[REF_HEAD] * sizeof(double)));
    GPU_CK(cudaMemset(h.dacc, 0, h.off[REF_HEAD] * sizeof(double)));
    void (*tp)(void *, int, int, const uint8_t *) = g->tap;
    void *tc = g->tctx;
    for (int e = 0; e < NEVAL; e++) {
        g->tap = e < 8 ? act_cb : tp, g->tctx = e < 8 ? (void *)&h : tc;   /* the act statistics on the first 8 views */
        gnet_stale(g);
        gnet_infer(g, P, ev[e], n, prob);
        g->tap = tp, g->tctx = tc;
        gnet_tap(g, 5, d5), gnet_tap(g, 3, d3);
        gpu_down(h5, d5, V5 * 192 * 4), gpu_down(h3, d3, V3 * 128 * 4);
        for (size_t v = 0; v < V5; v++)
            for (int c = 0; c < 192; c++) {
                const float x = h5[v * 192 + c];
                F[F5].x[(size_t)e * 192 + c] += x / (float)V5, F[F5R].x[(size_t)e * 192 + c] += (x > 0 ? x : 0) / (float)V5;
            }
        for (size_t v = 0; v < V3; v++)
            for (int c = 0; c < 128; c++) {
                const float x = h3[v * 128 + c];
                F[F3].x[(size_t)e * 128 + c] += x / (float)V3, F[F3R].x[(size_t)e * 128 + c] += (x > 0 ? x : 0) / (float)V3;
            }
        ssl_ln_host(h5, h5, V5, 192), ssl_ln_host(h3, h3, V3, 128);
        for (size_t v = 0; v < V5; v++) for (int c = 0; c < 192; c++) F[F5N].x[(size_t)e * 192 + c] += h5[v * 192 + c] / (float)V5;
        for (size_t v = 0; v < V3; v++) for (int c = 0; c < 128; c++) F[F3N].x[(size_t)e * 128 + c] += h3[v * 128 + c] / (float)V3;
        /* grey statistics: mean, std, 5 quantiles */
        size_t hh[256] = {0};
        double m = 0, m2 = 0;
        for (size_t i = 0; i < V; i++) hh[ev[e][i]]++, m += ev[e][i], m2 += (double)ev[e][i] * ev[e][i];
        m /= V;
        float *gx = F[FGREY].x + (size_t)e * 7;
        gx[0] = (float)m, gx[1] = (float)sqrt(fmax(m2 / V - m * m, 0));
        const double qs[5] = {0.1, 0.25, 0.5, 0.75, 0.9};
        size_t acc = 0;
        for (int gq = 0, k = 0; gq < 256 && k < 5; gq++) { acc += hh[gq]; while (k < 5 && acc >= qs[k] * V) gx[2 + k++] = (float)gq; }
    }
    gnet_stale(g);
    double *a = malloc(h.off[REF_HEAD] * sizeof(double));
    gpu_down(a, h.dacc, h.off[REF_HEAD] * sizeof(double));
    for (int i = 0; i < REF_HEAD; i++) act_fin(a + h.off[i], g->r->cv[i].co, &A->rms[i], &A->pos[i], &A->erank[i]);
    free(a), free(prob), free(h5), free(h3);
    cudaFree(d5), cudaFree(d3), cudaFree(h.dacc);
}
/* Cholesky solve of (A + lam I) X = B in place, A [d][d] SPD, B [d][k]; returns -1 when not positive */
static int chol_solve(double *A, int d, double lam, double *B, int k)
{
    for (int i = 0; i < d; i++) A[(size_t)i * d + i] += lam;
    for (int j = 0; j < d; j++) {
        double s = A[(size_t)j * d + j];
        for (int p = 0; p < j; p++) s -= A[(size_t)j * d + p] * A[(size_t)j * d + p];
        if (!(s > 0)) return -1;
        const double l = sqrt(s);
        A[(size_t)j * d + j] = l;
        for (int i = j + 1; i < d; i++) {
            double t = A[(size_t)i * d + j];
            for (int p = 0; p < j; p++) t -= A[(size_t)i * d + p] * A[(size_t)j * d + p];
            A[(size_t)i * d + j] = t / l;
        }
    }
    for (int c = 0; c < k; c++) {
        for (int i = 0; i < d; i++) { double t = B[(size_t)i * k + c]; for (int p = 0; p < i; p++) t -= A[(size_t)i * d + p] * B[(size_t)p * k + c]; B[(size_t)i * k + c] = t / A[(size_t)i * d + i]; }
        for (int i = d - 1; i >= 0; i--) { double t = B[(size_t)i * k + c]; for (int p = i + 1; p < d; p++) t -= A[(size_t)p * d + i] * B[(size_t)p * k + c]; B[(size_t)i * k + c] = t / A[(size_t)i * d + i]; }
    }
    return 0;
}
/* ridge one-vs-rest (targets +-1, intercept by centring) on rows fit[] (z-scored with the fit rows' statistics), accuracy on rows te[];
   lam relative to the mean diagonal of X^T X */
static double ridge_acc(const tfeat *F, const int *cls, const int *fit, int nf, const int *te, int nte, double lam)
{
    const int d = F->dim;
    double *mu = calloc(d, 8), *sd = calloc(d, 8), *A = calloc((size_t)d * d, 8), *B = calloc((size_t)d * NCLS, 8), ym[NCLS] = {0}, *z = malloc((size_t)d * 8);
    for (int r = 0; r < nf; r++) for (int j = 0; j < d; j++) mu[j] += F->x[(size_t)fit[r] * d + j] / nf;
    for (int r = 0; r < nf; r++) for (int j = 0; j < d; j++) { const double t = F->x[(size_t)fit[r] * d + j] - mu[j]; sd[j] += t * t / nf; }
    for (int j = 0; j < d; j++) sd[j] = sd[j] > 0 ? sqrt(sd[j]) : 1;
    for (int r = 0; r < nf; r++) ym[cls[fit[r]]] += 1.0 / nf;
    double tr = 0;
    for (int r = 0; r < nf; r++) {
        for (int j = 0; j < d; j++) z[j] = (F->x[(size_t)fit[r] * d + j] - mu[j]) / sd[j];
        for (int i = 0; i < d; i++) {
            for (int j = 0; j <= i; j++) A[(size_t)i * d + j] += z[i] * z[j];
            for (int c = 0; c < NCLS; c++) B[(size_t)i * NCLS + c] += z[i] * ((cls[fit[r]] == c ? 1.0 : -1.0) - (2 * ym[c] - 1));
        }
    }
    for (int i = 0; i < d; i++) { tr += A[(size_t)i * d + i] / d; for (int j = 0; j < i; j++) A[(size_t)j * d + i] = A[(size_t)i * d + j]; }
    int ok = 0;
    if (chol_solve(A, d, lam * (tr > 0 ? tr : 1), B, NCLS) == 0)
        for (int r = 0; r < nte; r++) {
            double best = -1e300;
            int bc = 0;
            for (int j = 0; j < d; j++) z[j] = (F->x[(size_t)te[r] * d + j] - mu[j]) / sd[j];
            for (int c = 0; c < NCLS; c++) {
                double s = 2 * ym[c] - 1;
                for (int j = 0; j < d; j++) s += z[j] * B[(size_t)j * NCLS + c];
                if (s > best) best = s, bc = c;
            }
            ok += bc == cls[te[r]];
        }
    free(mu), free(sd), free(A), free(B), free(z);
    return nte ? (double)ok / nte : 0;
}
/* the probe: lam by 4-fold CV on the fit rows (grid 1e-3 .. 1e3), then fit on all of them, accuracy on the test rows */
static double probe(const tfeat *F, const int *cls, const int *fit, int nf, const int *te, int nte, double *lam_out)
{
    double bl = 1, ba = -1;
    for (double lam = 1e-3; lam < 2e3; lam *= 10) {
        double a = 0;
        for (int k = 0; k < 4; k++) {
            int f2[NEVAL], t2[NEVAL], n2 = 0, m2 = 0;
            for (int r = 0; r < nf; r++) { if (r % 4 == k) t2[m2++] = fit[r]; else f2[n2++] = fit[r]; }
            a += ridge_acc(F, cls, f2, n2, t2, m2, lam) / 4;
        }
        if (a > ba + 1e-9) ba = a, bl = lam;
    }
    if (lam_out) *lam_out = bl;
    return ridge_acc(F, cls, fit, nf, te, nte, bl);
}
typedef struct { double half[NF], few[NF]; } tprobe;
static tprobe probes(const tfeat *F, const int *cls)
{
    tprobe o;
    int fit[NEVAL], te[NEVAL], nf = 0, nt = 0, ff[NEVAL], nff = 0, seen[NCLS] = {0};
    for (int e = 0; e < NEVAL; e++) { if (e % 2) te[nt++] = e; else fit[nf++] = e; }   /* places alternate classes: both halves balanced */
    for (int r = 0; r < nf; r++) if (seen[cls[fit[r]]] < 4) seen[cls[fit[r]]]++, ff[nff++] = fit[r];
    for (int f = 0; f < NF; f++) {
        o.half[f] = probe(&F[f], cls, fit, nf, te, nt, nullptr);
        o.few[f] = ridge_acc(&F[f], cls, ff, nff, te, nt, 1.0);   /* few-shot: 16 rows cannot choose lam by CV; lam = 1 x mean diagonal */
    }
    return o;
}

typedef struct { const char *name; int w_mgm, headnorm, vic, mgm_d1; } tarm;
static const tarm ARMS[] = {{"base", 0, 0, 0, 0}, {"hn", 0, 1, 0, 0}, {"mgm", 1, 0, 0, 0}, {"hnmgm", 1, 1, 0, 0}, {"vic", 0, 0, 1, 0}, {"hnvic", 0, 1, 1, 0},
                            {"mgm1", 1, 0, 0, 1}, {"hnmgm1", 1, 1, 0, 1}};
typedef struct { tprobe p0, p1; double rms_x_max, d0a_pos, d0a_pos0, erank_bb_x, erank_d3_x, l0[3], l1[3], sec; int rms_x_conv, trips, skips; } tres;
/* one arm: train `steps` steps of P places from the net's step 0, the read-outs before and after */
static int arm_run(int dev, const tarm *a, int steps, int P, uint64_t seed, uint8_t *const *ev, const int *ecls, tres *R)
{
    char txt[256];
    snprintf(txt, sizeof txt, "seed %llu\nw_sd 1\nw_mgm %d\nplaces %d\nssl_headnorm %d\nvic %d\nmgm_d1 %d\n", (unsigned long long)seed, a->w_mgm, P, a->headnorm, a->vic, a->mgm_d1);
    cfg *c = cfg_parse(txt);
    if (!c) { fprintf(stderr, "ssltoy: cfg %s refused\n", a->name); return -1; }
    net *m;
    GPU_CK(cudaSetDevice(dev));
    ssl_train *t = ssl_train_toy_open(dev, c, &m);
    gnet *g = ssl_train_gnet(t);
    const size_t np = g->r->np;
    float *P0 = malloc(np * 4), *P1 = malloc(np * 4);
    gpu_down(P0, g->dP, np * 4);
    tfeat F0[NF], F1[NF];
    tact A0, A1;
    readout(g, P0, ev, F0, &A0);
    R->p0 = probes(F0, ecls);
    memset(R->l0, 0, sizeof R->l0), memset(R->l1, 0, sizeof R->l1);
    R->trips = 0, R->skips = 0;
    uint64_t s = seed * 0x9e3779b97f4a7c15ull + 1;
    ssld_sample *sm = calloc((size_t)P, sizeof *sm);
    const double t0 = tnow();
    double la[3] = {0}, tg = 0;
    int ln = 0;
    printf("  [%s] step   DINO+KoLeo  iBOT     MGM      | ent_g_t/max ent_d_t/max agree  emb_std trip | s/step (gen)\n", a->name);
    for (int st = 0; st < steps; st++) {
        const double g0 = tnow();
        step_samples(sm, P, &s);
        tg += tnow() - g0;
        ssl_stats ss = {};
        const int r = ssl_train_toy_step(t, sm, P, (uint64_t)st, &ss);
        for (int p = 0; p < P; p++) ssld_free(&sm[p]);
        if (r < 0) { fprintf(stderr, "ssltoy: step %d failed\n", st); break; }
        R->skips += r == 1;
        la[0] += ss.dino, la[1] += ss.ibot, la[2] += ss.mgm, ln++;
        if (st < 10) R->l0[0] += ss.dino / 10, R->l0[1] += ss.ibot / 10, R->l0[2] += ss.mgm / 10;
        if (st >= steps - 10) R->l1[0] += ss.dino / 10, R->l1[1] += ss.ibot / 10, R->l1[2] += ss.mgm / 10;
        if ((st + 1) % 25 == 0 || st == steps - 1) {
            ssl_mon mo;
            ssl_monitor(ssl_train_heads(t), &mo);
            R->trips |= mo.trip;
            printf("  [%s] %5d  %.4f      %.4f   %.4f   | %6.3f/%-6.3f %6.3f/%-6.3f %.3f  %.3f   %d    | %.2f (%.2f)\n", a->name, st + 1, la[0] / ln, la[1] / ln, la[2] / ln,
                   mo.ent_g_t, mo.ent_g_max, mo.ent_d_t, mo.ent_d_max, mo.agree, mo.emb_std, mo.trip, (tnow() - t0) / (st + 1), tg / (st + 1));
            fflush(stdout);
            la[0] = la[1] = la[2] = 0, ln = 0;
        }
    }
    R->sec = tnow() - t0;
    free(sm);
    gpu_down(P1, g->dP, np * 4);
    readout(g, P1, ev, F1, &A1);
    R->p1 = probes(F1, ecls);
    R->rms_x_max = 0, R->rms_x_conv = -1;
    for (int i = 0; i < REF_HEAD; i++) {
        const double x = A1.rms[i] / A0.rms[i];
        if (fp_isfinite(x) && x > R->rms_x_max) R->rms_x_max = x, R->rms_x_conv = i;
    }
    R->d0a_pos = A1.pos[41], R->d0a_pos0 = A0.pos[41];
    R->erank_bb_x = A1.erank[27] / A0.erank[27], R->erank_d3_x = A1.erank[33] / A0.erank[33];
    printf("  [%s] act (trained / step 0) per conv: rms", a->name);
    for (int i = 0; i < REF_HEAD; i++) printf(" %s %.2f", intro_name(i), A1.rms[i] / A0.rms[i]);
    printf("\n  [%s] act erank (trained / step 0): e5b %.1f/%.1f bottleneck %.1f/%.1f d3b %.1f/%.1f d1b %.1f/%.1f d0a %.1f/%.1f; ReLU-active d0a %.3f/%.3f\n", a->name,
           A1.erank[11], A0.erank[11], A1.erank[27], A0.erank[27], A1.erank[33], A0.erank[33], A1.erank[39], A0.erank[39], A1.erank[41], A0.erank[41], A1.pos[41], A0.pos[41]);
    for (int f = 0; f < NF; f++) free(F0[f].x), free(F1[f].x);
    free(P0), free(P1);
    ssl_train_close(t);
    net_close(m);
    cfg_free(c);
    return 0;
}
/* the held places' views (fixed seed, independent of the arms' training draws) */
static void eval_make(uint8_t **ev, int *cls)
{
    uint64_t s = 0xe7a1ull;
    for (int e = 0; e < NEVAL; e++) {
        cls[e] = (e / 2) % NCLS;   /* alternating halves (probes()) both hold every class equally */
        const tplace p = place_new(cls[e], &s);
        const tlook lk = look_new(&s);
        const int o[3] = {16, 16, 16};
        ev[e] = malloc((size_t)TG * TG * TG);
        float *rg = region(&p);
        view_make(rg, o, TG, &lk, &s, ev[e], nullptr);
        free(rg);
    }
}
/* the acceptance (A3's warn band for the act record; the probe well above the untrained net): returns 0 when arm r passes */
static int accept(const tres *r, double *gain)
{
    double g = -1;
    for (int f = F5; f < FGREY; f++) g = fmax(g, r->p1.half[f] - r->p0.half[f]);
    *gain = g;
    return !(g >= 0.15) || !(r->rms_x_max < 3) || !(r->d0a_pos > 0.15) || !(r->erank_bb_x > 0.5) || !(r->erank_d3_x > 0.5) || r->skips;
}
static int toy(int dev, const char *arms, int steps, int P, uint64_t seed)
{
    uint8_t *ev[NEVAL];
    int ecls[NEVAL];
    eval_make(ev, ecls);
    tres R[sizeof ARMS / sizeof *ARMS];
    int ran[sizeof ARMS / sizeof *ARMS] = {0}, bad = 0;
    char *list = strdup(arms), *sv = nullptr;
    for (char *w = strtok_r(list, ",", &sv); w; w = strtok_r(nullptr, ",", &sv)) {
        int k = -1;
        for (int i = 0; i < (int)(sizeof ARMS / sizeof *ARMS); i++) if (!strcmp(w, ARMS[i].name)) k = i;
        if (k < 0) { fprintf(stderr, "ssltoy: no arm %s\n", w); bad = 1; continue; }
        if (arm_run(dev, &ARMS[k], steps, P, seed, ev, ecls, &R[k])) { bad = 1; continue; }
        ran[k] = 1;
    }
    free(list);
    printf("\n  ssltoy: %d steps x %d places (96^3 globals, 32^3 locals), probe on %d held places (4 classes, chance 0.25), ridge, test half; few-shot 4/class\n", steps, P, NEVAL);
    printf("  arm     | feature  untrained half/few  trained half/few | act rms_x_max (conv)  d0a active (step 0)  erank_x bb d3 | losses first10 -> last10 (DINO iBOT MGM) | trips skips | verdict\n");
    for (int k = 0; k < (int)(sizeof ARMS / sizeof *ARMS); k++) {
        if (!ran[k]) continue;
        const tres *r = &R[k];
        double gain;
        const int fail = accept(r, &gain);
        for (int f = 0; f < NF; f++)
            printf("  %-7s | %-8s %.3f / %.3f        %.3f / %.3f%s\n", ARMS[k].name, FNAME[f], r->p0.half[f], r->p0.few[f], r->p1.half[f], r->p1.few[f],
                   f == FGREY ? "   (grey statistics: no net; the same both columns)" : "");
        printf("  %-7s | act %.2f (%s)  d0a %.3f (%.3f)  erank_x %.2f %.2f | %.3f %.3f %.3f -> %.3f %.3f %.3f | %d %d | best probe gain %+.3f: %s (%.0f s)\n", ARMS[k].name,
               r->rms_x_max, r->rms_x_conv >= 0 ? intro_name(r->rms_x_conv) : "-", r->d0a_pos, r->d0a_pos0, r->erank_bb_x, r->erank_d3_x, r->l0[0], r->l0[1], r->l0[2],
               r->l1[0], r->l1[1], r->l1[2], r->trips, r->skips, gain, fail ? "FAIL" : "pass", r->sec);
    }
    for (int e = 0; e < NEVAL; e++) free(ev[e]);
    return bad;
}
/* ssltoygen (CPU): the generator. A step's samples take under a second; the cell maps pair tokens at the same place (the clean region
   is the same there); tokens are scored; grey statistics alone do not tell the class (probe <= 0.45, chance 0.25), the class is in the
   fibre band: per class, the power of the clean views' grey along the fibre at the class period, against the other periods */
static int test_ssltoygen(void)
{
    uint64_t s = 5;
    ssld_sample *sm = calloc(4, sizeof *sm);   /* about 0.3 MB each (the views' filters): not on the stack */
    const double t0 = tnow();
    step_samples(sm, 4, &s);
    const double dt = tnow() - t0;
    int bad = 0, sc = 0, same = 0, tot = 0;
    for (int p = 0; p < 4; p++) {
        const ssld_sample *q = &sm[p];
        sc += q->nscore[0] + q->nscore[1];
        const int T = TOKS;
        for (int u = 0; u < T * T * T; u++) {
            const int w = q->map[0][u];
            if (w < 0) continue;
            /* token u of view 0 and token w of view 1: their first voxels' clean grey (ref) */
            const int z = u / (T * T) * 8, y = u / T % T * 8, x = u % T * 8, zq = w / (T * T) * 8, yq = w / T % T * 8, xq = w % T * 8;
            tot++, same += q->v[0].ref[((size_t)z * TG + y) * TG + x] == q->v[1].ref[((size_t)zq * TG + yq) * TG + xq];
        }
    }
    for (int p = 0; p < 4; p++) ssld_free(&sm[p]);
    free(sm);
    uint8_t *ev[NEVAL];
    int cls[NEVAL];
    eval_make(ev, cls);
    tfeat F = {7, calloc((size_t)NEVAL * 7, 4)};
    for (int e = 0; e < NEVAL; e++) {
        const size_t V = (size_t)TG * TG * TG;
        size_t hh[256] = {0};
        double m = 0, m2 = 0;
        for (size_t i = 0; i < V; i++) hh[ev[e][i]]++, m += ev[e][i], m2 += (double)ev[e][i] * ev[e][i];
        m /= V;
        float *gx = F.x + (size_t)e * 7;
        gx[0] = (float)m, gx[1] = (float)sqrt(fmax(m2 / V - m * m, 0));
        const double qs[5] = {0.1, 0.25, 0.5, 0.75, 0.9};
        size_t acc = 0;
        for (int gq = 0, k = 0; gq < 256 && k < 5; gq++) { acc += hh[gq]; while (k < 5 && acc >= qs[k] * V) gx[2 + k++] = (float)gq; }
    }
    tfeat FF[NF];
    for (int f = 0; f < NF; f++) FF[f] = F;   /* probes() reads NF feature sets: the grey statistics in every slot */
    const tprobe pr = probes(FF, cls);
    for (int e = 0; e < NEVAL; e++) free(ev[e]);
    free(F.x);
    printf("  sizeof ssld_sample %zu; 4 places: %.2f s; scored tokens %d; mapped tokens with the same clean grey %d of %d; grey-statistics probe %.3f (few-shot %.3f; chance 0.25)\n",
           sizeof(ssld_sample), dt, sc, same, tot, pr.half[FGREY], pr.few[FGREY]);
    bad |= !(dt < 2.0) || sc < 40 || same != tot || !(pr.half[FGREY] <= 0.45);
    return bad;
}
ULTRA_TEST(ssltoygen);

/* sslmeanpatch (CPU, F1 of the audit): the DINO global token's gradient is the same vector g_b in every cell of crop b, so e5b's weight
   gradient from it is sum_b g_b (x) S_b, S_b the sum over the crop's cells of the relu(e5a) 3^3 patches e5b reads (27 x 192 values).
   On 8 toy views (4 classes, 2 places each) at a random init (REF_F32, seed 1), how alike are the S_b: the mean pairwise cosine, and
   the share of sum_b |S_b|^2 in its first singular direction. Near 1: whatever the crops, every row of e5b is pushed along one input
   pattern (the crops' mean), and NorMuon gives that direction a full step */
static int test_sslmeanpatch(void)
{
    enum { NV = 8, C = 192, D = 27 * C };
    const int n[3] = {TG, TG, TG}, m = TG / 32;
    uint8_t *ev[NEVAL];
    int cls[NEVAL];
    eval_make(ev, cls);
    ref *r = ref_open(REF_F32, 1, 0);
    double *S = calloc((size_t)NV * D, 8);
    uint8_t *prob = malloc((size_t)TG * TG * TG * REF_K);
    for (int b = 0; b < NV; b++) {
        ref_infer(r, ev[b * 2 + (b & 1)], n, prob);   /* the forward; the stored tensors stay in r->a */
        const float *a = r->a[10].f;   /* e5a's stored output on the level-5 grid, [V][C] */
        for (int z = 0; z < m; z++) for (int y = 0; y < m; y++) for (int x = 0; x < m; x++)
            for (int t = 0; t < 27; t++) {
                const int zz = z + t / 9 - 1, yy = y + t / 3 % 3 - 1, xx = x + t % 3 - 1;
                if (zz < 0 || zz >= m || yy < 0 || yy >= m || xx < 0 || xx >= m) continue;
                const float *p = a + (((size_t)zz * m + yy) * m + xx) * C;
                for (int c = 0; c < C; c++) S[(size_t)b * D + t * C + c] += p[c] > 0 ? p[c] : 0;
            }
    }
    double cs = 0, np = 0, G[NV * NV], tr = 0;
    for (int i = 0; i < NV; i++)
        for (int j = 0; j < NV; j++) {
            double d = 0;
            for (int k = 0; k < D; k++) d += S[(size_t)i * D + k] * S[(size_t)j * D + k];
            G[i * NV + j] = d;
        }
    for (int i = 0; i < NV; i++) tr += G[i * NV + i];
    for (int i = 0; i < NV; i++) for (int j = i + 1; j < NV; j++) cs += G[i * NV + j] / sqrt(G[i * NV + i] * G[j * NV + j]), np++;
    /* the largest eigenvalue of the Gram by power iteration: the first singular direction's share of the energy */
    double v[NV], l = 0;
    for (int i = 0; i < NV; i++) v[i] = 1;
    for (int it = 0; it < 200; it++) {
        double w[NV], q = 0;
        for (int i = 0; i < NV; i++) { w[i] = 0; for (int j = 0; j < NV; j++) w[i] += G[i * NV + j] * v[j]; q += w[i] * w[i]; }
        q = sqrt(q), l = q;
        for (int i = 0; i < NV; i++) v[i] = w[i] / q;
    }
    printf("  e5b input patch sums S_b of %d toy crops (random init): mean pairwise cosine %.4f; first singular direction %.4f of the energy\n", NV, cs / np, l / tr);
    ref_close(r);
    free(S), free(prob);
    for (int e = 0; e < NEVAL; e++) free(ev[e]);
    return !(cs / np > 0);
}
ULTRA_TEST(sslmeanpatch);

/* the arms the acceptance names: every listed arm must pass (the first pod run measures which do; see docs/SSL.md "ssltoy") */
#define SSLTOY_ARMS "base,hn"
static int test_gssltoy(void)
{
    GPU_TEST_DEV(dev);
    return toy(dev, SSLTOY_ARMS, 300, 4, 1);
}
ULTRA_TEST(gssltoy);
static int cmd_ssltoy(int argc, char **argv)
{
    const char *arms = SSLTOY_ARMS;
    int steps = 300, P = 4, gpu = 0;
    unsigned long long seed = 1;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--arms")) arms = argv[i + 1];
        else if (!strcmp(argv[i], "--steps")) steps = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--places")) P = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--gpu")) gpu = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--seed")) seed = strtoull(argv[i + 1], nullptr, 10);
        else { fprintf(stderr, "ssltoy: unknown %s\n", argv[i]); return 2; }
    }
    if (argc % 2 == 0 || steps < 1 || P < 1 || P > 16) { fprintf(stderr, "usage: ultra ssltoy [--steps N] [--places P (1-16)] [--arms LIST] [--seed S] [--gpu G]\n"); return 2; }
    return toy(gpu, arms, steps, P, seed);
}
ULTRA_CMD(ssltoy, cmd_ssltoy, "the A5 toy: SSL on synthetic planted-class volumes, linear probe and act statistics against step 0 (--arms base,hn,mgm,hnmgm,vic,hnvic,mgm1,hnmgm1)");

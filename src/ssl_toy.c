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
   mgm (w_sd + w_mgm), hnmgm, vic, hnvic, mgmd1 (w_sd + w_mgm + mgm_d1), vicd1, hnmgmd1, hnvicd1. The test gssltoy runs the arms the acceptance names. */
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
#include "feat.h"
#include "zarr.h"
#include "ssl_watch.h"
#include <sys/stat.h>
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
/* toy_dec 1 (arms "...dec"): the views of a place share only the class and the place's phases. The sheet pitch is fixed and the sheet
   normal and fibre are signed axes, so with each view's random cube symmetry (production's perm x flip, ssld_view) the orientation tells
   nothing about the place either. toy_dec 0: pitch 10..16 and a random orientation per place, the same in both views (test toyviews:
   orientation alone finds a view's partner among 64 places every time) */
static int toy_dec;
static tplace place_new(int cls, uint64_t *s)
{
    tplace p = {.cls = cls};
    if (toy_dec) {
        for (int a = 0; a < 3; a++) p.o[a] = 1e4 * u01(s);
        const int an = (int)(sm64(s) % 3), af = (an + 1 + (int)(sm64(s) % 2)) % 3;
        p.n[an] = sm64(s) & 1 ? 1 : -1, p.f[af] = sm64(s) & 1 ? 1 : -1;
        p.pitch = 13, p.phase = u01(s), p.lam = CLS_LAM[cls], p.psi = 6.283185307179586 * u01(s);
        return p;
    }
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
/* dst = src seen through cube symmetry (perm, flip) as ssld_view: output axis a reads source axis ssld_perm[perm][a], reversed if bit a */
static void sym_apply(const uint8_t *src, uint8_t *dst, int n, int perm, int flip)
{
    const int *P = ssld_perm[perm];
    int i[3];
    for (i[0] = 0; i[0] < n; i[0]++) for (i[1] = 0; i[1] < n; i[1]++) for (i[2] = 0; i[2] < n; i[2]++) {
        int c[3];
        for (int a = 0; a < 3; a++) c[P[a]] = flip >> a & 1 ? n - 1 - i[a] : i[a];
        dst[((size_t)i[0] * n + i[1]) * n + i[2]] = src[((size_t)c[0] * n + c[1]) * n + c[2]];
    }
}
static void sample_make(ssld_sample *sm, const tplace *p, uint64_t *s)
{
    uint8_t *sy = toy_dec ? malloc((size_t)TG * TG * TG) : nullptr;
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
        if (toy_dec) v->perm = (int)(sm64(s) % 6), v->flip = (int)(sm64(s) % 8);
        const tlook lk = look_new(s);
        v->ct = malloc(V);
        if (a >= 2) {
            view_make(rg, o, n, &lk, s, v->ct, nullptr);
            if (toy_dec) sym_apply(v->ct, sy, n, v->perm, v->flip), memcpy(v->ct, sy, V);
            continue;
        }
        v->tch = malloc(V), v->ref = malloc(V), v->mask = calloc((size_t)nt, 1);
        view_make(rg, o, n, &lk, s, v->tch, v->ref);
        if (toy_dec) {
            sym_apply(v->tch, sy, n, v->perm, v->flip), memcpy(v->tch, sy, V);
            sym_apply(v->ref, sy, n, v->perm, v->flip), memcpy(v->ref, sy, V);
        }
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
        ssld_cellmap(&sm->v[a], &sm->v[1 - a], sm->map[a]);   /* tokens at the same place, through both views' symmetries */
        for (int u = 0; u < nt; u++) {
            const int w = sm->map[a][u], t[3] = {u / (T * T), u / T % T, u % T}, q[3] = {w / (T * T), w / T % T, w % T};
            const int in = w >= 0;
            int inner = 1;
            for (int k = 0; k < 3; k++) inner &= t[k] >= E && t[k] < T - E && q[k] >= E && q[k] < T - E;
            sm->score[a][u] = in && inner && sm->v[a].mask[u];
            sm->nscore[a] += sm->score[a][u];
        }
    }
    free(rg), free(sy);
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
enum { F5, F3, F5R, F3R, F5N, F3N, F3S, F3F, F2R, F2S, F2F, F1R, F1S, FGREY, NF };   /* F2* / F1*: relu(d_2), relu(d_1) pooled mean, std, |FFT| (d_2 only): the levels that resolve the fibre periods */   /* F3S: per-channel std of relu(d3); F3F: log mean |DFT|^2 of relu(d3) per channel in radial bins |k| = 1, 2, 3, >= 4 (phase-free spatial structure) */   /* F5N / F3N: the mean of LN(relu(tap)) per cell (ssl_ln.h), what cfg ssl_headnorm's heads pool */
static const char *FNAME[NF] = {"d5", "d3", "relu d5", "relu d3", "LN d5", "LN d3", "std d3", "|FFT| d3", "relu d2", "std d2", "|FFT| d2", "relu d1", "std d1", "grey"};
/* relu(d3) [n^3][128]: per channel its std, and log(1 + mean |DFT|^2) over the frequencies of radial bins |k| = 1, 2, 3, >= 4 (k the
   signed integer frequency per axis, |k| its Euclidean norm rounded; DC left out: the mean is F3R). Separable DFT, one axis at a time */
static void tap_spec(const float *h, int n, int C, float *sd, float *bins)
{
    const size_t V = (size_t)n * n * n;
    double *re = malloc(V * 8), *im = malloc(V * 8), *tr = malloc(V * 8), *ti = malloc(V * 8), cs[64], sn[64];
    for (int k = 0; k < n; k++) cs[k] = cos(6.283185307179586 * k / n), sn[k] = sin(6.283185307179586 * k / n);
    for (int c = 0; c < C; c++) {
        double m = 0, m2 = 0;
        for (size_t v = 0; v < V; v++) { const double x = h[v * C + c] > 0 ? h[v * C + c] : 0; re[v] = x, im[v] = 0, m += x, m2 += x * x; }
        m /= V;
        sd[c] = (float)sqrt(fmax(m2 / V - m * m, 0));
        for (int ax = 0; ax < 3; ax++) {
            const size_t st = ax == 0 ? (size_t)n * n : ax == 1 ? (size_t)n : 1;
            for (size_t v = 0; v < V; v++) {
                const int i = (int)(v / st % n);
                const size_t b = v - (size_t)i * st;
                double a = 0, bb = 0;
                for (int j = 0; j < n; j++) {
                    const int q = i * j % n;
                    a += re[b + j * st] * cs[q] + im[b + j * st] * sn[q], bb += im[b + j * st] * cs[q] - re[b + j * st] * sn[q];
                }
                tr[v] = a, ti[v] = bb;
            }
            memcpy(re, tr, V * 8), memcpy(im, ti, V * 8);
        }
        double acc[4] = {0}, cnt[4] = {0};
        for (size_t v = 0; v < V; v++) {
            int k[3] = {(int)(v / ((size_t)n * n)), (int)(v / n % n), (int)(v % n)};
            for (int a = 0; a < 3; a++) if (k[a] > n / 2) k[a] -= n;
            const int r = (int)lround(sqrt((double)k[0] * k[0] + k[1] * k[1] + k[2] * k[2]));
            if (r == 0) continue;
            const int bi = r > 4 ? 3 : r - 1;
            acc[bi] += (re[v] * re[v] + im[v] * im[v]) / V, cnt[bi]++;
        }
        for (int b = 0; b < 4; b++) bins[b * C + c] = (float)log1p(cnt[b] ? acc[b] / cnt[b] : 0);
    }
    free(re), free(im), free(tr), free(ti);
}
/* features and activation statistics of the eval views at masters P (host) */
static void readout(gnet *g, const float *P, uint8_t *const *ev, tfeat *F, tact *A)
{
    const int n[3] = {TG, TG, TG}, n5 = TG / 32, n3 = TG / 8;
    const size_t V = (size_t)TG * TG * TG, V5 = (size_t)n5 * n5 * n5, V3 = (size_t)n3 * n3 * n3;
    const int c2 = gnet_tap_ch(g, 2), c1 = gnet_tap_ch(g, 1), n2 = TG / 4, n1 = TG / 2;
    const size_t V2 = (size_t)n2 * n2 * n2, V1 = (size_t)n1 * n1 * n1;
    const int dims[NF] = {192, 128, 192, 128, 192, 128, 128, 512, c2, c2, 4 * c2, c1, c1, 7};
    const int tm0 = g->tapm;
    gnet_taps(g, tm0 | 1 << 1 | 1 << 2 | 1 << 3 | 1 << 5);
    float *d2, *d1, *h2 = malloc(V2 * c2 * 4), *h1 = malloc(V1 * c1 * 4);
    GPU_CK(cudaMalloc((void **)&d2, V2 * c2 * 4)), GPU_CK(cudaMalloc((void **)&d1, V1 * c1 * 4));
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
        tap_spec(h3, n3, 128, F[F3S].x + (size_t)e * 128, F[F3F].x + (size_t)e * 512);
        gnet_tap(g, 2, d2), gnet_tap(g, 1, d1);
        gpu_down(h2, d2, V2 * c2 * 4), gpu_down(h1, d1, V1 * c1 * 4);
        tap_spec(h2, n2, c2, F[F2S].x + (size_t)e * c2, F[F2F].x + (size_t)e * 4 * c2);
        for (size_t v = 0; v < V2; v++) for (int c = 0; c < c2; c++) { const float x = h2[v * c2 + c]; F[F2R].x[(size_t)e * c2 + c] += (x > 0 ? x : 0) / (float)V2; }
        {
            double *m = calloc(c1, 8), *q = calloc(c1, 8);
            for (size_t v = 0; v < V1; v++) for (int c = 0; c < c1; c++) { const double x = h1[v * c1 + c] > 0 ? h1[v * c1 + c] : 0; m[c] += x, q[c] += x * x; }
            for (int c = 0; c < c1; c++) {
                const double mu = m[c] / V1;
                F[F1R].x[(size_t)e * c1 + c] = (float)mu, F[F1S].x[(size_t)e * c1 + c] = (float)sqrt(fmax(q[c] / V1 - mu * mu, 0));
            }
            free(m), free(q);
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
    free(a), free(prob), free(h5), free(h3), free(h2), free(h1);
    cudaFree(d5), cudaFree(d3), cudaFree(d2), cudaFree(d1), cudaFree(h.dacc);
    gnet_taps(g, tm0);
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

typedef struct { const char *name; int w_mgm, headnorm, vic, mgm_d1, cap, sup, rd, anc, dec, nosd; } tarm;   /* nosd: w_sd 0 (MGM alone) */   /* sup 1: the ink set, 2: the class (supcls) */
static const tarm ARMS[] = {{"base", 0, 0, 0, 0}, {"hn", 0, 1, 0, 0}, {"mgm", 1, 0, 0, 0}, {"hnmgm", 1, 1, 0, 0}, {"vic", 0, 0, 1, 0}, {"hnvic", 0, 1, 1, 0},
                            {"mgmd1", 1, 0, 0, 1}, {"vicd1", 1, 0, 1, 1}, {"hnmgmd1", 1, 1, 0, 1}, {"hnvicd1", 1, 1, 1, 1},
                            {"basecap", 0, 0, 0, 0, 1}, {"hncap", 0, 1, 0, 0, 1}, {"mgmd1cap", 1, 0, 0, 1, 1}, {"hnmgmd1cap", 1, 1, 0, 1, 1},
                            {"sup", 0, 0, 0, 0, 0, 1}, {"baserd", 0, 0, 0, 0, 0, 0, 1}, {"mgmd1rd", 1, 0, 0, 1, 0, 0, 1}, {"hnmgmd1rd", 1, 1, 0, 1, 0, 0, 1}, {"vicd1rd", 1, 0, 1, 1, 0, 0, 1},
                            {"mgmd1anc", 1, 0, 0, 1, 0, 0, 0, 62}, {"hnmgmd1anc", 1, 1, 0, 1, 0, 0, 0, 62}, {"vicd1anc", 1, 0, 1, 1, 0, 0, 0, 62},
                            {"supcls", 0, 0, 0, 0, 0, 2}, {"supclsdec", 0, 0, 0, 0, 0, 2, 0, 0, 1}, {"basedec", 0, 0, 0, 0, 0, 0, 0, 0, 1},
                            {"hnvicd1dec", 1, 1, 1, 1, 0, 0, 0, 0, 1}, {"mgmd1dec", 1, 0, 0, 1, 0, 0, 0, 0, 1}, {"vicd1ancdec", 1, 0, 1, 1, 0, 0, 0, 62, 1},
                            {"mgmd1ancdec", 1, 0, 0, 1, 0, 0, 0, 62, 1}, {"mgmonlyancdec", 1, 0, 0, 1, 0, 0, 0, 62, 1, 1}};
/* *anc: cfg anchor_levels (ssl_anchor.h) on d_1 .. d_5 */
/* *rd: after every step each conv's activation RMS on 2 held views (net_actrms) is compared with its step-0 value; when any conv has drifted by
   more than 10 % (net_restd's own "off" bound) every conv is brought back through its gain and bias (net_restd, LSUV in forward order) and the
   heads' teacher rescaled by the same factors: a data-dependent scale control outside the forward, triggered by the measured drift */
/* sup: the supervised control, no SSL: the ordinary class-set loss (NETSPEC 4, net_grad) on one 96^3 view per place, target "ink" =
   the fibre crests on the sheets (sheet profile h > 0.25 and fibre wave > 0.5: their spacing is the place's class), class 0 elsewhere */
/* *cap: after every step each conv's standardised weight W^ (rows zero-mean, unit-variance, as ref.c's WS) has its top singular value held
   at most at its step-0 value (spec_cap): W^ -= (sigma - sigma_0) u v^T, mapped back through each row's mean and std. An experiment of
   the weight-alignment finding (the rows aligning with the input's dominant pattern), host-side, one power iteration a step per conv */   /* *d1: mgm_d1 on, as production */
typedef struct { tprobe p0, p1; double rms_x_max, d0a_pos, d0a_pos0, erank_bb_x, erank_d3_x, l0[3], l1[3], sec; int rms_x_conv, trips, skips; } tres;
/* one arm: train `steps` steps of P places from the net's step 0, the read-outs before and after */
/* ---- spectral concentration of the standardised conv weights (the alignment finding) ---- */
typedef struct { double *u[REF_NCONV], *v[REF_NCONV], s0[REF_NCONV]; } tspec;
/* row r of conv i standardised into w (N values); returns the row's std (mean in *mu) */
static double wrow(const float *P, const refcv *c, int r, double *w, double *mu)
{
    const size_t N = 27 * (size_t)c->ci;
    const float *x = P + c->w + (size_t)r * N;
    double m = 0, q = 0;
    for (size_t k = 0; k < N; k++) m += x[k];
    m /= N;
    for (size_t k = 0; k < N; k++) q += (x[k] - m) * (x[k] - m);
    const double sd = sqrt(q / N);
    for (size_t k = 0; k < N; k++) w[k] = sd > 0 ? (x[k] - m) / sd : 0;
    *mu = m;
    return sd;
}
/* `it` power iterations on W^ W^T of conv i from S->u (warm start); returns sigma_max of W^ and leaves u, v (unit) in S */
static double wpow(const float *P, const refcv *c, tspec *S, int i, int it, double *Wb)
{
    const int co = c->co;
    const size_t N = 27 * (size_t)c->ci;
    double mu;
    for (int r = 0; r < co; r++) wrow(P, c, r, Wb + (size_t)r * N, &mu);
    double *u = S->u[i], *v = S->v[i], sg = 0;
    for (int k = 0; k < it; k++) {
        memset(v, 0, N * 8);
        for (int r = 0; r < co; r++) { const double a = u[r]; const double *w = Wb + (size_t)r * N; for (size_t j = 0; j < N; j++) v[j] += a * w[j]; }
        double nv = 0;
        for (size_t j = 0; j < N; j++) nv += v[j] * v[j];
        nv = sqrt(nv);
        for (size_t j = 0; j < N; j++) v[j] /= nv > 0 ? nv : 1;
        double nu = 0;
        for (int r = 0; r < co; r++) { const double *w = Wb + (size_t)r * N; double a = 0; for (size_t j = 0; j < N; j++) a += w[j] * v[j]; u[r] = a, nu += a * a; }
        sg = sqrt(nu);
        for (int r = 0; r < co; r++) u[r] /= sg > 0 ? sg : 1;
    }
    return sg;
}
static void spec_open(tspec *S, const ref *R)
{
    for (int i = 0; i < REF_HEAD; i++) {
        S->u[i] = malloc(sizeof(double) * R->cv[i].co), S->v[i] = malloc(sizeof(double) * 27 * (size_t)R->cv[i].ci);
        for (int r = 0; r < R->cv[i].co; r++) S->u[i][r] = 1.0 / sqrt(R->cv[i].co) * (1 + 0.01 * (r % 7));
    }
}
static void spec_close(tspec *S) { for (int i = 0; i < REF_HEAD; i++) free(S->u[i]), free(S->v[i]); }
/* kappa_i = sigma_max(W^)^2 / N: 1 for rows spread over orthogonal directions, co when all rows are one direction (rank 1) */
static void spec_all(const float *P, const ref *R, tspec *S, int it, double *sig)
{
    size_t mx = 0;
    for (int i = 0; i < REF_HEAD; i++) mx = mx > (size_t)R->cv[i].co * 27 * R->cv[i].ci ? mx : (size_t)R->cv[i].co * 27 * R->cv[i].ci;
    double *Wb = malloc(mx * 8);
    for (int i = 0; i < REF_HEAD; i++) sig[i] = wpow(P, &R->cv[i], S, i, it, Wb);
    free(Wb);
}
/* the cap: per conv with sigma > s0, W^ -= (sigma - s0) u v^T, each row mapped back through its own mean and std; P on the host */
static int spec_cap(float *P, const ref *R, tspec *S)
{
    size_t mx = 0;
    int n = 0;
    for (int i = 0; i < REF_HEAD; i++) mx = mx > (size_t)R->cv[i].co * 27 * R->cv[i].ci ? mx : (size_t)R->cv[i].co * 27 * R->cv[i].ci;
    size_t mN = 0;
    for (int i = 0; i < REF_HEAD; i++) mN = mN > 27 * (size_t)R->cv[i].ci ? mN : 27 * (size_t)R->cv[i].ci;
    double *Wb = malloc(mx * 8), *row = malloc(mN * 8);
    for (int i = 0; i < REF_HEAD; i++) {
        const refcv *c = &R->cv[i];
        const size_t N = 27 * (size_t)c->ci;
        int hit = 0;
        for (int rep = 0; rep < 6; rep++) {   /* WS re-standardises the rows after the cut, which raises sigma again: repeat while above */
            const double sg = wpow(P, c, S, i, rep ? 2 : 1, Wb);
            if (!(sg > S->s0[i] * 1.01)) break;
            const double d = sg - S->s0[i];
            for (int r = 0; r < c->co; r++) {
                double mu;
                const double sd = wrow(P, c, r, row, &mu);
                float *x = P + c->w + (size_t)r * N;
                for (size_t j = 0; j < N; j++) x[j] = (float)(mu + sd * (row[j] - d * S->u[i][r] * S->v[i][j]));
            }
            hit = 1;
        }
        n += hit;
    }
    free(Wb), free(row);
    return n;
}
/* the supervised control's step: P places, one view each with its own look, target from the clean field; returns net_apply's 0 / 1 */
static int sup_step(net *m, int P, uint64_t *s, uint64_t step, double *loss, int kind)
{
    const int n[3] = {TG, TG, TG};
    const size_t V = (size_t)TG * TG * TG;
    uint8_t *ct = malloc(V), *set = malloc(V), *wt = malloc(V);
    memset(wt, 255, V);
    net_accum(m, 0);
    *loss = 0;
    for (int q = 0; q < P; q++) {
        const tplace p = place_new((int)(sm64(s) % NCLS), s);
        float *rg = region(&p);
        const tlook lk = look_new(s);
        int o[3];
        for (int a = 0; a < 3; a++) o[a] = 8 * (int)(sm64(s) % ((TR - TG) / 8 + 1));
        view_make(rg, o, TG, &lk, s, ct, nullptr);
        for (int z = 0; z < TG; z++) for (int y = 0; y < TG; y++) for (int x = 0; x < TG; x++) {
            const double X[3] = {p.o[0] + o[0] + z, p.o[1] + o[1] + y, p.o[2] + o[2] + x};
            const double sn = (p.n[0] * X[0] + p.n[1] * X[1] + p.n[2] * X[2]) / p.pitch + p.phase;
            double h = cos(6.283185307179586 * sn);
            h = h > 0 ? h * h * h * h : 0;
            const double fb = cos(6.283185307179586 * (p.f[0] * X[0] + p.f[1] * X[1] + p.f[2] * X[2]) / p.lam + p.psi);
            const size_t i = ((size_t)z * TG + y) * TG + x;
            if (kind == 2) {   /* the class on sheet voxels, rows 0..2 for classes 0..2; class 3 and air carry no loss */
                set[i] = p.cls < 3 ? (uint8_t)(1 << p.cls) : 1, wt[i] = h > 0.25 && p.cls < 3 ? 255 : 0;
            } else set[i] = h > 0.25 && fb > 0.5 ? 2 : 1;
        }
        free(rg);
        *loss += net_grad(m, ct, set, wt, n, step * 64 + (uint64_t)q) / P;
        net_accum(m, 1);
    }
    net_accum(m, 2);
    free(ct), free(set), free(wt);
    return net_apply(m);
}
static int arm_run(int dev, const tarm *a, int steps, int P, uint64_t seed, uint8_t *const *ev, const int *ecls, tres *R)
{
    char txt[256];
    snprintf(txt, sizeof txt, "seed %llu\nw_sd %d\nw_mgm %d\nplaces %d\nssl_headnorm %d\nvic %d\nmgm_d1 %d\nanchor_levels %d\n", (unsigned long long)seed, !a->nosd, a->w_mgm, P, a->headnorm, a->vic,
             a->mgm_d1, a->anc);
    cfg *c = cfg_parse(txt);
    if (!c) { fprintf(stderr, "ssltoy: cfg %s refused\n", a->name); return -1; }
    net *m;
    GPU_CK(cudaSetDevice(dev));
    ssl_train *t = a->sup ? nullptr : ssl_train_toy_open(dev, c, &m);
    if (a->sup) m = net_open_k(dev, seed, REF_K);
    gnet *g = a->sup ? net_gnet(m) : ssl_train_gnet(t);
    const size_t np = g->r->np;
    float *P0 = malloc(np * 4), *P1 = malloc(np * 4);
    gpu_down(P0, g->dP, np * 4);
    tspec S;
    double sig0[REF_NCONV], sig1[REF_NCONV];
    spec_open(&S, g->r);
    spec_all(P0, g->r, &S, 300, sig0);
    for (int i = 0; i < REF_HEAD; i++) S.s0[i] = sig0[i];
    float *Pc = a->cap ? malloc(np * 4) : nullptr;
    double rd0[REF_NCONV] = {0}, rdf[REF_NCONV], rdmax = 1;
    int rdn = 0, rdoff = 0;
    const int en[2][3] = {{TG, TG, TG}, {TG, TG, TG}};
    const uint8_t *const eh[2] = {ev[0], ev[NEVAL / 2]};
    if (a->rd) net_actrms(m, eh, en, 2, rd0);
    long ncap = 0;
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
        if (!a->sup) step_samples(sm, P, &s);
        tg += tnow() - g0;
        ssl_stats ss = {};
        int r;
        if (a->sup) {
            r = sup_step(m, P, &s, (uint64_t)st, &ss.mgm, a->sup) ? 0 : 1;   /* its loss shown in the MGM column */
        } else {
            r = ssl_train_toy_step(t, sm, P, (uint64_t)st, &ss);
            for (int p = 0; p < P; p++) ssld_free(&sm[p]);
        }
        if (r < 0) { fprintf(stderr, "ssltoy: step %d failed\n", st); break; }
        int rdgo = 0;
        if (a->rd) {
            double cur[REF_NCONV];
            net_actrms(m, eh, en, 2, cur);
            for (int i = 0; i < REF_HEAD; i++) rdgo |= cur[i] > 0 && rd0[i] > 0 && fabs(log(cur[i] / rd0[i])) > log(1.10);
        }
        if (rdgo) {
            rdoff += net_restd(m, eh, en, 2, rd0, rdf);
            if (t) {   /* the teacher: the same factors on its gains and biases */
                float *T = malloc(np * 4);
                gteacher_down(g, T);
                for (int i = 0; i < REF_HEAD; i++) {
                    const refcv *c = &g->r->cv[i];
                    for (int k = 0; k < c->rows; k++) T[c->g + k] = (float)(T[c->g + k] * rdf[i]), T[c->b + k] = (float)(T[c->b + k] * rdf[i]);
                }
                gteacher_up(g, T);
                free(T);
            }
            double fm = 1;
            int fi = 0;
            for (int i = 0; i < REF_HEAD; i++) if (fmax(rdf[i], 1 / rdf[i]) > fm) fm = fmax(rdf[i], 1 / rdf[i]), fi = i;
            rdmax = fmax(rdmax, fm);
            rdn++;
            printf("  [%s] restd at step %d: largest factor %.3f (%s)\n", a->name, st + 1, rdf[fi], intro_name(fi));   /* settling or a permanent fight */
        }
        if (Pc) {   /* the spectral cap on the masters (the teacher follows by its EMA) */
            gpu_down(Pc, g->dP, np * 4);
            const int k = spec_cap(Pc, g->r, &S);
            if (k) gpu_up(g->dP, Pc, np * 4), gnet_stale(g);
            ncap += k;
        }
        R->skips += r == 1;
        la[0] += ss.dino, la[1] += ss.ibot, la[2] += ss.mgm, ln++;
        if (st < 10) R->l0[0] += ss.dino / 10, R->l0[1] += ss.ibot / 10, R->l0[2] += ss.mgm / 10;
        if (st >= steps - 10) R->l1[0] += ss.dino / 10, R->l1[1] += ss.ibot / 10, R->l1[2] += ss.mgm / 10;
        if ((st + 1) % 25 == 0 || st == steps - 1) {
            ssl_mon mo = {0};
            if (t) ssl_monitor(ssl_train_heads(t), &mo);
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
    spec_all(P1, g->r, &S, 30, sig1);
    {
        const ref *rr = g->r;
        printf("  [%s] kappa = sigma_max(W^)^2 / N trained (step 0) per conv%s:", a->name, Pc ? ", capped at step 0's sigma" : "");
        for (int i = 0; i < REF_HEAD; i++) {
            const double N = 27.0 * rr->cv[i].ci;
            printf(" %s %.2f(%.2f)", intro_name(i), sig1[i] * sig1[i] / N, sig0[i] * sig0[i] / N);
        }
        if (Pc) printf("; caps applied %ld (conv-steps)", ncap);
        if (a->rd) printf("; restd %d times, largest factor %.3g, convs left > 10 %% off %d", rdn, rdmax, rdoff);
        printf("\n");
    }
    free(Pc);
    spec_close(&S);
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
    {   /* (a): the per-conv gains and biases (Adam-moved vectors) and the residual scales, trained against step 0 */
        const ref *rr = g->r;
        printf("  [%s] gain mean|g| trained/step0 (max|g|) per conv:", a->name);
        for (int i = 0; i < REF_HEAD; i++) {
            const refcv *c = &rr->cv[i];
            double m0 = 0, m1 = 0, mx = 0;
            for (int o = 0; o < c->co; o++) m0 += fabs(P0[c->g + o]) / c->co, m1 += fabs(P1[c->g + o]) / c->co, mx = fmax(mx, fabs(P1[c->g + o]));
            printf(" %s %.2f(%.2f)", intro_name(i), m0 > 0 ? m1 / m0 : NAN, mx);
        }
        printf("\n  [%s] bias RMS trained (step 0) per conv:", a->name);
        for (int i = 0; i < REF_HEAD; i++) {
            const refcv *c = &rr->cv[i];
            double b0 = 0, b1 = 0;
            for (int o = 0; o < c->co; o++) b0 += (double)P0[c->b + o] * P0[c->b + o] / c->co, b1 += (double)P1[c->b + o] * P1[c->b + o] / c->co;
            printf(" %s %.3g(%.2g)", intro_name(i), sqrt(b1), sqrt(b0));
        }
        printf("\n  [%s] residual s[8] trained:", a->name);
        for (int q = 0; q < 8; q++) printf(" %.4g", P1[rr->soff + q]);
        printf("\n");
    }
    for (int f = 0; f < NF; f++) free(F0[f].x), free(F1[f].x);
    free(P0), free(P1);
    if (t) ssl_train_close(t);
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
        toy_dec = ARMS[k].dec;
        uint8_t *evd[NEVAL];
        int ecd[NEVAL];
        if (toy_dec) eval_make(evd, ecd);   /* the held places as the arm's own generator makes them (fixed pitch, axis orientations) */
        const int rr = arm_run(dev, &ARMS[k], steps, P, seed, toy_dec ? evd : ev, toy_dec ? ecd : ecls, &R[k]);
        if (toy_dec) for (int e = 0; e < NEVAL; e++) free(evd[e]);
        toy_dec = 0;
        if (rr) { bad = 1; continue; }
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
    int bad = 0;
    {   /* toy_dec: views through cube symmetries; mapped tokens hold the same clean voxels (their sums agree) */
        toy_dec = 1;
        ssld_sample *sd = calloc(4, sizeof *sd);
        step_samples(sd, 4, &s);
        toy_dec = 0;
        int ok = 0, n = 0, sc = 0;
        const int T = TOKS;
        for (int p = 0; p < 4; p++) {
            const ssld_sample *q = &sd[p];
            sc += q->nscore[0] + q->nscore[1];
            for (int u = 0; u < T * T * T; u++) {
                const int w = q->map[0][u];
                if (w < 0) continue;
                long a = 0, b = 0;
                for (int dz = 0; dz < 8; dz++) for (int dy = 0; dy < 8; dy++) for (int dx = 0; dx < 8; dx++) {
                    a += q->v[0].ref[((size_t)(u / (T * T) * 8 + dz) * TG + u / T % T * 8 + dy) * TG + u % T * 8 + dx];
                    b += q->v[1].ref[((size_t)(w / (T * T) * 8 + dz) * TG + w / T % T * 8 + dy) * TG + w % T * 8 + dx];
                }
                n++, ok += a == b;
            }
            ssld_free(&sd[p]);
        }
        free(sd);
        printf("  toy_dec: mapped tokens with the same clean grey sum %d of %d; scored %d\n", ok, n, sc);
        bad |= ok != n || n == 0 || sc < 40;
    }
    ssld_sample *sm = calloc(4, sizeof *sm);   /* about 0.3 MB each (the views' filters): not on the stack */
    const double t0 = tnow();
    step_samples(sm, 4, &s);
    const double dt = tnow() - t0;
    int sc = 0, same = 0, tot = 0;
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
ULTRA_CMD(ssltoy, cmd_ssltoy, "the A5 toy: SSL on synthetic planted-class volumes, linear probe and act statistics against step 0 (--arms base,hn,mgm,hnmgm,vic,hnvic,mgmd1,vicd1,hnmgmd1,hnvicd1)");

/* toyspec: the toy's spectral tools on a random-init net (CPU): kappa at init (printed); conv e3b pushed
   toward one direction (every row + 3 x a shared pattern) has kappa well above, and one spec_cap brings its sigma back to the init
   value within 5 % (repeated cuts: WS re-standardisation raises it after each) and leaves the other convs alone */
static int test_toyspec(void)
{
    ref *r = ref_open(REF_F32, 1, 0);
    tspec S;
    double s0[REF_NCONV], s1[REF_NCONV], s2[REF_NCONV];
    spec_open(&S, r);
    spec_all(r->p, r, &S, 300, s0);
    for (int i = 0; i < REF_HEAD; i++) S.s0[i] = s0[i];
    const int e = 7;   /* e3b */
    const refcv *c = &r->cv[e];
    const size_t N = 27 * (size_t)c->ci;
    double kmax = 0;
    for (int i = 0; i < REF_HEAD; i++) kmax = fmax(kmax, s0[i] * s0[i] / (27.0 * r->cv[i].ci));
    uint64_t z = 3;
    float *pat = malloc(N * 4);
    double q = 0;
    for (size_t j = 0; j < N; j++) pat[j] = (float)gau(&z), q += (double)pat[j] * pat[j];
    double rs = 0;
    for (size_t j = 0; j < N; j++) rs += (double)r->p[c->w + j] * r->p[c->w + j];
    const float a = (float)(3 * sqrt(rs / q));
    for (int row = 0; row < c->co; row++) for (size_t j = 0; j < N; j++) r->p[c->w + (size_t)row * N + j] += a * pat[j];
    spec_all(r->p, r, &S, 40, s1);
    const int n = spec_cap(r->p, r, &S);
    spec_all(r->p, r, &S, 40, s2);
    const double k0 = s0[e] * s0[e] / N, k1 = s1[e] * s1[e] / N, k2 = s2[e] * s2[e] / N;
    printf("  kappa at init: max over convs %.2f; e3b %.2f -> pushed %.2f -> capped %.2f (sigma %.1f -> %.1f -> %.1f); convs capped %d\n", kmax, k0, k1, k2, s0[e], s1[e], s2[e], n);
    free(pat), spec_close(&S), ref_close(r);
    return !(k1 > 10 * k0) || !(s2[e] / s0[e] < 1.05) || n != 1;
}
ULTRA_TEST(toyspec);

/* toyprobe: is the toy's learning readout (probes(): ridge on 32 fit / 32 test held views, 4 classes) able to see the planted class at all?
   Features that carry it by construction: (a) the oracle, the normalised autocorrelation of each view along its own place's fibre
   direction at lags 1..14 (the period is the class); (b) blind, the same along 13 fixed directions (axes, face and body diagonals),
   per lag the max and the mean over directions (28 features). Prints both; passes when the oracle scores >= 0.9 (the readout works) */
static void acf_dir(const uint8_t *v, const double d[3], double *out)
{
    const int n = TG, m = 16, hi = n - m;
    double mu = 0, var = 0;
    size_t cnt = 0;
    for (int z = m; z < hi; z++) for (int y = m; y < hi; y++) for (int x = m; x < hi; x++) mu += v[((size_t)z * n + y) * n + x], cnt++;
    mu /= cnt;
    for (int z = m; z < hi; z++) for (int y = m; y < hi; y++) for (int x = m; x < hi; x++) { const double a = v[((size_t)z * n + y) * n + x] - mu; var += a * a; }
    var /= cnt;
    for (int l = 1; l <= 14; l++) {
        double s = 0;
        for (int z = m; z < hi; z += 2) for (int y = m; y < hi; y += 2) for (int x = m; x < hi; x += 2) {
            const int z2 = z + (int)lrint(l * d[0]), y2 = y + (int)lrint(l * d[1]), x2 = x + (int)lrint(l * d[2]);
            s += (v[((size_t)z * n + y) * n + x] - mu) * (v[((size_t)z2 * n + y2) * n + x2] - mu);
        }
        out[l - 1] = s / ((double)cnt / 8) / (var > 0 ? var : 1);
    }
}
static int test_toyprobe(void)
{
    uint8_t *ev[NEVAL];
    int cls[NEVAL];
    eval_make(ev, cls);
    tfeat FO = {14, calloc((size_t)NEVAL * 14, 4)}, FB = {28, calloc((size_t)NEVAL * 28, 4)};
    uint64_t s = 0xe7a1ull;   /* eval_make's stream: the same places, to read their fibre directions */
    static const double D[13][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 0}, {1, -1, 0}, {1, 0, 1}, {1, 0, -1}, {0, 1, 1}, {0, 1, -1}, {1, 1, 1}, {1, 1, -1}, {1, -1, 1}, {-1, 1, 1}};
    for (int e = 0; e < NEVAL; e++) {
        const tplace p = place_new(cls[e], &s);
        (void)look_new(&s);
        for (size_t i = 0; i < (size_t)TG * TG * TG; i++) (void)gau4(&s);   /* view_make's noise draws */
        double o[14];
        acf_dir(ev[e], p.f, o);
        for (int l = 0; l < 14; l++) FO.x[(size_t)e * 14 + l] = (float)o[l];
        double mx[14], mn[14];
        for (int l = 0; l < 14; l++) mx[l] = -1e9, mn[l] = 0;
        for (int k = 0; k < 13; k++) {
            double u[3] = {D[k][0], D[k][1], D[k][2]}, q = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
            for (int a = 0; a < 3; a++) u[a] /= q;
            acf_dir(ev[e], u, o);
            for (int l = 0; l < 14; l++) mx[l] = fmax(mx[l], o[l]), mn[l] += o[l] / 13;
        }
        for (int l = 0; l < 14; l++) FB.x[(size_t)e * 28 + l] = (float)mx[l], FB.x[(size_t)e * 28 + 14 + l] = (float)mn[l];
    }
    tfeat F1[NF], F2[NF];
    for (int f = 0; f < NF; f++) F1[f] = FO, F2[f] = FB;
    const tprobe po = probes(F1, cls), pb = probes(F2, cls);
    printf("  readout check (chance 0.25): oracle fibre-axis autocorrelation half %.3f few %.3f; blind 13-direction autocorrelation half %.3f few %.3f\n",
           po.half[0], po.few[0], pb.half[0], pb.few[0]);
    free(FO.x), free(FB.x);
    for (int e = 0; e < NEVAL; e++) free(ev[e]);
    return !(po.half[0] >= 0.9);
}
ULTRA_TEST(toyprobe);

/* toyviews: what do the two global views of one place share besides the class? For 64 places (16 per class), two views each as
   sample_make makes them (own look, offsets on the 8-voxel grid), retrieval of a view's partner among the 64 other-view candidates by the
   nearest neighbour (z-scored features, Euclidean) on: grey statistics (mean, std, 5 quantiles), the structure tensor (orientation: the 6
   entries of the mean gradient outer product, normalised by its trace), and the blind 13-direction autocorrelation. Chance 1/64. A cue that
   retrieves the partner far above chance lets DINO match the views without the period (the class) */
static void stens(const uint8_t *v, double *o)
{
    const int n = TG;
    double S[6] = {0};
    for (int z = 1; z < n - 1; z += 2) for (int y = 1; y < n - 1; y += 2) for (int x = 1; x < n - 1; x += 2) {
        const double gz = v[((size_t)(z + 1) * n + y) * n + x] - (double)v[((size_t)(z - 1) * n + y) * n + x];
        const double gy = v[((size_t)z * n + y + 1) * n + x] - (double)v[((size_t)z * n + y - 1) * n + x];
        const double gx = v[((size_t)z * n + y) * n + x + 1] - (double)v[((size_t)z * n + y) * n + x - 1];
        S[0] += gz * gz, S[1] += gy * gy, S[2] += gx * gx, S[3] += gz * gy, S[4] += gz * gx, S[5] += gy * gx;
    }
    const double tr = S[0] + S[1] + S[2];
    for (int k = 0; k < 6; k++) o[k] = tr > 0 ? S[k] / tr : 0;
}
static void greyst(const uint8_t *v, double *o)
{
    const size_t V = (size_t)TG * TG * TG;
    size_t hh[256] = {0};
    double m = 0, m2 = 0;
    for (size_t i = 0; i < V; i++) hh[v[i]]++, m += v[i], m2 += (double)v[i] * v[i];
    m /= V;
    o[0] = m, o[1] = sqrt(fmax(m2 / V - m * m, 0));
    const double qs[5] = {0.1, 0.25, 0.5, 0.75, 0.9};
    size_t acc = 0;
    for (int g = 0, k = 0; g < 256 && k < 5; g++) { acc += hh[g]; while (k < 5 && acc >= qs[k] * V) o[2 + k++] = g; }
}
static double retrieve(const double *A, const double *Bv, int n, int d)
{
    double *mu = calloc(d, 8), *sd = calloc(d, 8);   /* d: any width (net taps 192) */
    for (int j = 0; j < d; j++) {
        for (int i = 0; i < n; i++) mu[j] += (A[i * d + j] + Bv[i * d + j]) / (2.0 * n);
        for (int i = 0; i < n; i++) sd[j] += ((A[i * d + j] - mu[j]) * (A[i * d + j] - mu[j]) + (Bv[i * d + j] - mu[j]) * (Bv[i * d + j] - mu[j])) / (2.0 * n);
        sd[j] = sqrt(sd[j]) + 1e-12;
    }
    int hit = 0;
    for (int i = 0; i < n; i++) {
        double best = 1e300;
        int bi = -1;
        for (int k = 0; k < n; k++) {
            double s = 0;
            for (int j = 0; j < d; j++) { const double t = (A[i * d + j] - Bv[k * d + j]) / sd[j]; s += t * t; }
            if (s < best) best = s, bi = k;
        }
        hit += bi == i;
    }
    free(mu), free(sd);
    return (double)hit / n;
}
static void sort3(double *v) { for (int a = 0; a < 2; a++) for (int b = 0; b < 2 - a; b++) if (v[b] > v[b + 1]) { const double t = v[b]; v[b] = v[b + 1]; v[b + 1] = t; } }
/* eigenvalues of the symmetric 3x3 (S0 S1 S2 diagonal, S3 01, S4 02, S5 12), sorted */
static void eig3(const double *S, double *e)
{
    double A[3][3] = {{S[0], S[3], S[4]}, {S[3], S[1], S[5]}, {S[4], S[5], S[2]}};
    for (int sw = 0; sw < 30; sw++)
        for (int p = 0; p < 2; p++) for (int q = p + 1; q < 3; q++) {
            if (fabs(A[p][q]) < 1e-15) continue;
            const double th = 0.5 * atan2(2 * A[p][q], A[q][q] - A[p][p]), c = cos(th), s = sin(th);
            for (int k = 0; k < 3; k++) { const double x = A[k][p], y = A[k][q]; A[k][p] = c * x - s * y, A[k][q] = s * x + c * y; }
            for (int k = 0; k < 3; k++) { const double x = A[p][k], y = A[q][k]; A[p][k] = c * x - s * y, A[q][k] = s * x + c * y; }
        }
    for (int k = 0; k < 3; k++) e[k] = A[k][k];
    sort3(e);
}
/* retrieval among one class's places only (places p % NCLS == c; chance NCLS / n): what the cue knows beyond the class */
static double retrieve_in(const double *A, const double *Bv, int n, int d)
{
    const int m = n / NCLS;
    double *a = malloc(sizeof(double) * m * d), *b = malloc(sizeof(double) * m * d), r = 0;
    for (int c = 0; c < NCLS; c++) {
        for (int i = 0; i < m; i++) memcpy(a + i * d, A + (i * NCLS + c) * d, sizeof(double) * d), memcpy(b + i * d, Bv + (i * NCLS + c) * d, sizeof(double) * d);
        r += retrieve(a, b, m, d) / NCLS;
    }
    free(a), free(b);
    return r;
}
static double retrieve3(const double *A, const double *Bv, int n)
{
    double *a = malloc(sizeof(double) * n * 3), *b = malloc(sizeof(double) * n * 3);
    for (int i = 0; i < n; i++) for (int j = 0; j < 3; j++) a[i * 3 + j] = A[i * 6 + j], b[i * 3 + j] = Bv[i * 6 + j];
    const double r = retrieve(a, b, n, 3);
    free(a), free(b);
    return r;
}
static int test_toyviews(void)
{
    enum { NP = 64 };
    static const double D[13][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 0}, {1, -1, 0}, {1, 0, 1}, {1, 0, -1}, {0, 1, 1}, {0, 1, -1}, {1, 1, 1}, {1, 1, -1}, {1, -1, 1}, {-1, 1, 1}};
    uint8_t *v = malloc((size_t)TG * TG * TG), *w = malloc((size_t)TG * TG * TG);
    for (int mode = 0; mode < 3; mode++) {
        const int sym = mode > 0;
        toy_dec = mode == 2;
        uint64_t s = 0x51e5ull;
        double *G[2], *T[2], *I[2], *Ac[2];
        for (int a = 0; a < 2; a++)
            G[a] = malloc(sizeof(double) * NP * 7), T[a] = malloc(sizeof(double) * NP * 6), I[a] = malloc(sizeof(double) * NP * 6), Ac[a] = malloc(sizeof(double) * NP * 28);
        for (int p = 0; p < NP; p++) {
            const tplace pl = place_new(p % NCLS, &s);
            float *rg = region(&pl);
            for (int a = 0; a < 2; a++) {
                const tlook lk = look_new(&s);
                int o[3];
                for (int k = 0; k < 3; k++) o[k] = 8 * (int)(sm64(&s) % 3);
                view_make(rg, o, TG, &lk, &s, v, nullptr);
                uint8_t *x = v;
                if (sym) sym_apply(v, w, TG, (int)(sm64(&s) % 6), (int)(sm64(&s) % 8)), x = w;
                greyst(x, G[a] + p * 7);
                double *t = T[a] + p * 6, *iv = I[a] + p * 6;
                stens(x, t);
                eig3(t, iv);
                iv[3] = fabs(t[3]), iv[4] = fabs(t[4]), iv[5] = fabs(t[5]);
                sort3(iv + 3);
                double mx[14], mn[14], q[14];
                for (int l = 0; l < 14; l++) mx[l] = -1e9, mn[l] = 0;
                for (int k = 0; k < 13; k++) {
                    double u[3] = {D[k][0], D[k][1], D[k][2]}, qq = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
                    for (int c = 0; c < 3; c++) u[c] /= qq;
                    acf_dir(x, u, q);
                    for (int l = 0; l < 14; l++) mx[l] = fmax(mx[l], q[l]), mn[l] += q[l] / 13;
                }
                for (int l = 0; l < 14; l++) Ac[a][p * 28 + l] = mx[l], Ac[a][p * 28 + 14 + l] = mn[l];
            }
            free(rg);
        }
        printf("  %s: partner retrieval among %d places (chance %.3f): grey statistics %.3f, structure tensor %.3f, its eigenvalues + sorted |off-diagonals| %.3f, eigenvalues alone %.3f, blind autocorrelation %.3f\n",
               mode == 2 ? "toy_dec (fixed pitch, axis orientations, each view a random cube symmetry)" : sym ? "each view a random cube symmetry (production's perm x flip)" : "views as the toy makes them", NP, 1.0 / NP, retrieve(G[0], G[1], NP, 7), retrieve(T[0], T[1], NP, 6),
               retrieve(I[0], I[1], NP, 6), retrieve3(I[0], I[1], NP), retrieve(Ac[0], Ac[1], NP, 28));
        printf("    within one class (chance %.3f): structure tensor %.3f, eigenvalues + sorted |off-diagonals| %.3f, blind autocorrelation %.3f\n", (double)NCLS / NP,
               retrieve_in(T[0], T[1], NP, 6), retrieve_in(I[0], I[1], NP, 6), retrieve_in(Ac[0], Ac[1], NP, 28));
        for (int a = 0; a < 2; a++) free(G[a]), free(T[a]), free(I[a]), free(Ac[a]);
    }
    toy_dec = 0;
    free(v), free(w);
    return 0;
}
ULTRA_TEST(toyviews);

/* ---- viewshare (desk CPU): what two global crops of one real place share, on the probe spec's Paris4 boxes ----
   Per box (the spec's fit78 + test78 lists, 256^3), the 384^3 box about its centre (production's SSLD_SHAPE_STD box): its central
   256^3 are the probe's own bytes (sslw_read_box: zfilled, equalised as the watch reads them), the 64-voxel shell around them is crop
   context read raw from the spec's ct78 (zarr_read, cached under --cache). Two 224^3 globals are cut per offset mode: 0 the same offset (only the looks and symmetries differ),
   1 offsets drawn as the loader draws them (uniform on the 8-voxel grid in [0, 160]), 2 opposite corners (0 and 160 on every axis). Each
   view: a random cube symmetry (perm x flip, ssld_view) and an affine look with noise on the data voxels (CT 0 stays 0; the loader's eq
   filters and blur draws are not modelled). Features per view: G geometry (structure tensor 6 and its symmetry invariants 6; the grey
   autocorrelation along the sheet normal, lags 1..40, and its first peak), S grey statistics, I the ink-scale residual (ct - its 5^3
   mean: std and |r| quantiles), and per net (random init by seed or a checkpoint's EMA weights) the pooled relu taps of the bottleneck
   and d_3 (LN(relu) when the checkpoint ran ssl_headnorm). Measures: partner retrieval among the boxes (nearest neighbour, z-scored,
   chance 1/B), within geometry strata (k-means on the boxes' G invariants: candidates in the true partner's stratum), and the share
   of each net feature's variance that G + S explain (ridge, 4-fold CV over boxes) */
enum { VS_BOX = 384, VS_G = 224, VS_ACF = 40, VS_T = 6, VS_TI = 6, VS_S = 7, VS_I = 4 };
enum { VS_GDIM = VS_T + VS_TI + VS_ACF + 1, VS_GIDIM = VS_TI + VS_ACF + 1 };
static void eig3v(const double *S, double *e, double V[3][3])   /* eigenvalues ascending, V[k] the eigenvector of e[k] */
{
    double A[3][3] = {{S[0], S[3], S[4]}, {S[3], S[1], S[5]}, {S[4], S[5], S[2]}}, R[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int sw = 0; sw < 30; sw++)
        for (int p = 0; p < 2; p++) for (int q = p + 1; q < 3; q++) {
            if (fabs(A[p][q]) < 1e-15) continue;
            const double th = 0.5 * atan2(2 * A[p][q], A[q][q] - A[p][p]), c = cos(th), s = sin(th);
            for (int k = 0; k < 3; k++) { const double x = A[k][p], y = A[k][q]; A[k][p] = c * x - s * y, A[k][q] = s * x + c * y; }
            for (int k = 0; k < 3; k++) { const double x = A[p][k], y = A[q][k]; A[p][k] = c * x - s * y, A[q][k] = s * x + c * y; }
            for (int k = 0; k < 3; k++) { const double x = R[k][p], y = R[k][q]; R[k][p] = c * x - s * y, R[k][q] = s * x + c * y; }
        }
    int o[3] = {0, 1, 2};
    for (int a = 0; a < 2; a++) for (int b = 0; b < 2 - a; b++) if (A[o[b]][o[b]] > A[o[b + 1]][o[b + 1]]) { const int t = o[b]; o[b] = o[b + 1]; o[b + 1] = t; }
    for (int k = 0; k < 3; k++) { e[k] = A[o[k]][o[k]]; for (int a = 0; a < 3; a++) V[k][a] = R[a][o[k]]; }
}
/* G, S, I of one n^3 view (0 = no data) */
static void vs_hand(const uint8_t *v, int n, double *G, double *S, double *I)
{
    const size_t V = (size_t)n * n * n;
    double T[6] = {0};
    for (int z = 1; z < n - 1; z += 2) for (int y = 1; y < n - 1; y += 2) for (int x = 1; x < n - 1; x += 2) {
        const size_t i = ((size_t)z * n + y) * n + x;
        if (!v[i]) continue;
        const double gz = v[i + (size_t)n * n] - (double)v[i - (size_t)n * n], gy = v[i + n] - (double)v[i - n], gx = v[i + 1] - (double)v[i - 1];
        T[0] += gz * gz, T[1] += gy * gy, T[2] += gx * gx, T[3] += gz * gy, T[4] += gz * gx, T[5] += gy * gx;
    }
    const double tr = T[0] + T[1] + T[2];
    for (int k = 0; k < 6; k++) T[k] = tr > 0 ? T[k] / tr : 0;
    double e[3], E[3][3];
    eig3v(T, e, E);
    for (int k = 0; k < 6; k++) G[k] = T[k];
    for (int k = 0; k < 3; k++) G[6 + k] = e[k];
    double off[3] = {fabs(T[3]), fabs(T[4]), fabs(T[5])};
    sort3(off);
    for (int k = 0; k < 3; k++) G[9 + k] = off[k];
    /* autocorrelation along the normal (the largest eigenvalue's vector: the gradient crosses the sheets), nearest-voxel samples on a
       stride-4 interior grid; both points data */
    const double *nv = E[2];
    double mu = 0, cnt = 0;
    for (size_t i = 0; i < V; i += 7) if (v[i]) mu += v[i], cnt++;
    mu = cnt ? mu / cnt : 0;
    double ac[VS_ACF + 1] = {0}, an[VS_ACF + 1] = {0};
    const int m = VS_ACF + 1;
    for (int z = m; z < n - m; z += 4) for (int y = m; y < n - m; y += 4) for (int x = m; x < n - m; x += 4) {
        const uint8_t a = v[((size_t)z * n + y) * n + x];
        if (!a) continue;
        for (int l = 0; l <= VS_ACF; l++) {
            const int zz = z + (int)lround(l * nv[0]), yy = y + (int)lround(l * nv[1]), xx = x + (int)lround(l * nv[2]);
            const uint8_t b = v[((size_t)zz * n + yy) * n + xx];
            if (!b) continue;
            ac[l] += (a - mu) * (b - mu), an[l]++;
        }
    }
    const double a0 = an[0] && ac[0] > 0 ? ac[0] / an[0] : 1;
    int peak = 0;
    for (int l = 1; l <= VS_ACF; l++) {
        G[12 + l - 1] = an[l] ? ac[l] / an[l] / a0 : 0;
        if (!peak && l >= 3 && l < VS_ACF && G[12 + l - 1] > G[12 + l - 2] && an[l + 1] && G[12 + l - 1] >= ac[l + 1] / an[l + 1] / a0) peak = l;
    }
    G[12 + VS_ACF] = peak;
    /* S: data voxels' grey */
    size_t hh[256] = {0}, nd = 0;
    double s1 = 0, s2 = 0;
    for (size_t i = 0; i < V; i++) if (v[i]) hh[v[i]]++, nd++, s1 += v[i], s2 += (double)v[i] * v[i];
    const double mm = nd ? s1 / nd : 0;
    S[0] = mm, S[1] = nd ? sqrt(fmax(s2 / nd - mm * mm, 0)) : 0;
    const double qs[5] = {0.1, 0.25, 0.5, 0.75, 0.9};
    size_t acc = 0;
    for (int k = 0; k < 5; k++) S[2 + k] = 0;
    for (int g = 1, k = 0; g < 256 && k < 5; g++) { acc += hh[g]; while (k < 5 && acc >= qs[k] * nd) S[2 + k++] = g; }
    /* I: r = v - 5^3 mean on a stride-3 grid of interior data voxels */
    size_t rh[256] = {0}, nr = 0;
    double r2 = 0;
    for (int z = 2; z < n - 2; z += 3) for (int y = 2; y < n - 2; y += 3) for (int x = 2; x < n - 2; x += 3) {
        const size_t i = ((size_t)z * n + y) * n + x;
        if (!v[i]) continue;
        double s = 0;
        for (int dz = -2; dz <= 2; dz++) for (int dy = -2; dy <= 2; dy++) for (int dx = -2; dx <= 2; dx++) s += v[i + ((ptrdiff_t)dz * n + dy) * n + dx];
        const double r = v[i] - s / 125;
        r2 += r * r, nr++, rh[(int)fmin(fabs(r), 255)]++;
    }
    I[0] = nr ? sqrt(r2 / nr) : 0;
    const double rq[3] = {0.5, 0.9, 0.99};
    acc = 0;
    for (int k = 0; k < 3; k++) I[1 + k] = 0;
    for (int g = 0, k = 0; g < 256 && k < 3; g++) { acc += rh[g]; while (k < 3 && acc >= rq[k] * nr) I[1 + k++] = g; }
}
/* view (box b, mode, side a): offsets, symmetry and look from a stream keyed by (seed, b, mode, a) */
static void vs_view(const uint8_t *box, int b, int mode, int a, uint64_t seed, uint8_t *out, uint8_t *tmp)
{
    uint64_t s = seed * 0x9e3779b97f4a7c15ull ^ (uint64_t)(b + 1) * 0xd1b54a32d192ed03ull ^ (uint64_t)(mode * 2 + a + 1) * 0x94d049bb133111ebull;
    for (int k = 0; k < 4; k++) sm64(&s);
    const int R = VS_BOX - VS_G, n = VS_G;
    int o[3];
    for (int k = 0; k < 3; k++) o[k] = mode == 0 ? R / 2 : mode == 2 ? (a ? R : 0) : 8 * (int)(sm64(&s) % (R / 8 + 1));
    const int perm = (int)(sm64(&s) % 6), flip = (int)(sm64(&s) % 8);
    const double c = exp(log(0.6) + (log(1.5) - log(0.6)) * u01(&s)), off = -20 + 40 * u01(&s), sig = 2 + 14 * u01(&s);
    for (int z = 0; z < n; z++) for (int y = 0; y < n; y++) for (int x = 0; x < n; x++) {
        const uint8_t g = box[((size_t)(o[0] + z) * VS_BOX + o[1] + y) * VS_BOX + o[2] + x];
        tmp[((size_t)z * n + y) * n + x] = g ? q8(30 + off + c * (g - 30.0) + sig * gau4(&s)) : 0;
    }
    sym_apply(tmp, out, n, perm, flip);
}
/* within strata: boxes grouped by k-means (k, 20 iterations, seeded by the first k boxes) on z-scored X [B][d]; retrieval of A's partner
   among B-views of the boxes in its own stratum; *chance the mean of 1 / stratum size */
static double vs_strata(const double *A, const double *Bv, int B, int d, const double *X, int dx, int k, double *chance)
{
    int *lab = calloc(B, sizeof *lab);
    double *mu = calloc(dx, 8), *sd = calloc(dx, 8), *C = calloc((size_t)k * dx, 8), *Z = malloc(sizeof(double) * B * dx);
    for (int j = 0; j < dx; j++) {
        for (int i = 0; i < B; i++) mu[j] += X[i * dx + j] / B;
        for (int i = 0; i < B; i++) sd[j] += (X[i * dx + j] - mu[j]) * (X[i * dx + j] - mu[j]) / B;
        sd[j] = sqrt(sd[j]) + 1e-12;
        for (int i = 0; i < B; i++) Z[i * dx + j] = (X[i * dx + j] - mu[j]) / sd[j];
    }
    for (int c = 0; c < k; c++) memcpy(C + c * dx, Z + (size_t)(c * B / k) * dx, sizeof(double) * dx);
    for (int it = 0; it < 20; it++) {
        for (int i = 0; i < B; i++) {
            double best = 1e300;
            for (int c = 0; c < k; c++) { double s = 0; for (int j = 0; j < dx; j++) s += (Z[i * dx + j] - C[c * dx + j]) * (Z[i * dx + j] - C[c * dx + j]); if (s < best) best = s, lab[i] = c; }
        }
        for (int c = 0; c < k; c++) {
            int nc = 0;
            for (int j = 0; j < dx; j++) C[c * dx + j] = 0;
            for (int i = 0; i < B; i++) if (lab[i] == c) { nc++; for (int j = 0; j < dx; j++) C[c * dx + j] += Z[i * dx + j]; }
            for (int j = 0; j < dx; j++) C[c * dx + j] = nc ? C[c * dx + j] / nc : 0;
        }
    }
    double r = 0, ch = 0;
    int nq = 0;
    for (int c = 0; c < k; c++) {
        int m = 0;
        for (int i = 0; i < B; i++) m += lab[i] == c;
        if (m < 2) continue;
        double *a = malloc(sizeof(double) * m * d), *b = malloc(sizeof(double) * m * d);
        for (int i = 0, q = 0; i < B; i++) if (lab[i] == c) memcpy(a + (size_t)q * d, A + (size_t)i * d, 8 * d), memcpy(b + (size_t)q * d, Bv + (size_t)i * d, 8 * d), q++;
        r += retrieve(a, b, m, d) * m, ch += 1.0, nq += m;
        free(a), free(b);
    }
    *chance = nq ? ch / nq : 0;   /* sum over strata of (m / nq) (1 / m) */
    free(lab), free(mu), free(sd), free(C), free(Z);
    return nq ? r / nq : 0;
}
/* the share of Y's variance [B][dy] that ridge on X [B][dx] explains out of fold (4 folds by box index; lam by the fit folds' mean
   diagonal x 1 .. 1e3, the best on the held fold reported: an upper bound of 4 choices) */
static double vs_r2(const double *X, int dx, const double *Y, int dy, int B)
{
    double best = -1e9;
    for (double lam = 1e-2; lam < 2e3; lam *= 10) {
        double sse = 0, sst = 0;
        for (int f = 0; f < 4; f++) {
            int fit[256], te[256], nf = 0, nt = 0;
            for (int i = 0; i < B; i++) { if (i % 4 == f) te[nt++] = i; else fit[nf++] = i; }
            double *mx = calloc(dx, 8), *sx = calloc(dx, 8), *my = calloc(dy, 8), *A = calloc((size_t)dx * dx, 8), *Bm = calloc((size_t)dx * dy, 8), *z = malloc(8 * dx);
            for (int r = 0; r < nf; r++) { for (int j = 0; j < dx; j++) mx[j] += X[fit[r] * dx + j] / nf; for (int j = 0; j < dy; j++) my[j] += Y[fit[r] * dy + j] / nf; }
            for (int r = 0; r < nf; r++) for (int j = 0; j < dx; j++) sx[j] += (X[fit[r] * dx + j] - mx[j]) * (X[fit[r] * dx + j] - mx[j]) / nf;
            for (int j = 0; j < dx; j++) sx[j] = sqrt(sx[j]) + 1e-12;
            for (int r = 0; r < nf; r++) {
                for (int j = 0; j < dx; j++) z[j] = (X[fit[r] * dx + j] - mx[j]) / sx[j];
                for (int i = 0; i < dx; i++) {
                    for (int j = 0; j < dx; j++) A[(size_t)i * dx + j] += z[i] * z[j];
                    for (int c = 0; c < dy; c++) Bm[(size_t)i * dy + c] += z[i] * (Y[fit[r] * dy + c] - my[c]);
                }
            }
            double tr = 0;
            for (int i = 0; i < dx; i++) tr += A[(size_t)i * dx + i] / dx;
            if (chol_solve(A, dx, lam * (tr > 0 ? tr : 1), Bm, dy) == 0)
                for (int r = 0; r < nt; r++) {
                    for (int j = 0; j < dx; j++) z[j] = (X[te[r] * dx + j] - mx[j]) / sx[j];
                    for (int c = 0; c < dy; c++) {
                        double p = my[c];
                        for (int j = 0; j < dx; j++) p += z[j] * Bm[(size_t)j * dy + c];
                        const double t = Y[te[r] * dy + c];
                        sse += (t - p) * (t - p), sst += (t - my[c]) * (t - my[c]);
                    }
                }
            free(mx), free(sx), free(my), free(A), free(Bm), free(z);
        }
        if (sst > 0 && 1 - sse / sst > best) best = 1 - sse / sst;
    }
    return best;
}
/* features of a feature set for both sides of every box: F[a][b * d + j] */
typedef struct { const char *name; int d; double *F[2]; } vsset;
static void vs_report(const char *mode, vsset *S, int ns, int B, const double *Gi, int gid, const double *GS, int gsd)
{
    printf("  mode %s: partner retrieval among %d boxes (chance %.3f) | within %d geometry strata (chance) | R^2 of the set by G+S (4-fold CV)\n", mode, B, 1.0 / B, 6);
    for (int k = 0; k < ns; k++) {
        double ch = 0;
        const double r = retrieve(S[k].F[0], S[k].F[1], B, S[k].d), rs = vs_strata(S[k].F[0], S[k].F[1], B, S[k].d, Gi, gid, 6, &ch);
        const double se = sqrt(r * (1 - r) / B);
        double *Y = malloc(sizeof(double) * B * S[k].d);
        for (int i = 0; i < B * S[k].d; i++) Y[i] = S[k].F[0][i];
        const double r2 = vs_r2(GS, gsd, Y, S[k].d, B);
        free(Y);
        printf("    %-22s d %4d   %.3f +- %.3f   | %.3f (%.3f) | %.3f\n", S[k].name, S[k].d, r, se, rs, ch, r2);
    }
}
static int vs_boxes(const char *path, int64_t (*lo)[3], int max)
{
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "viewshare: cannot read %s\n", path); return -1; }
    char line[512];
    int n = 0;
    while (n < max && fgets(line, sizeof line, f)) {
        if (line[0] == '#') continue;
        long long z, y, x;
        if (sscanf(line, "%lld %lld %lld", &z, &y, &x) == 3) lo[n][0] = z, lo[n][1] = y, lo[n][2] = x, n++;
    }
    fclose(f);
    return n;
}
static int vs_kv(const char *spec, const char *key, char *out, size_t n)
{
    FILE *f = fopen(spec, "r");
    if (!f) return -1;
    char line[2048];
    int rc = -1;
    const size_t kl = strlen(key);
    while (fgets(line, sizeof line, f))
        if (!strncmp(line, key, kl) && (line[kl] == ' ' || line[kl] == '\t')) {
            char *v = line + kl;
            while (*v == ' ' || *v == '\t') v++;
            v[strcspn(v, "\r\n")] = 0;
            snprintf(out, n, "%s", v), rc = 0;
            break;
        }
    fclose(f);
    return rc;
}
enum { VS_MAXB = 128, VS_MAXN = 8, VS_NF = 2 };   /* per net: the bottleneck's and d_3's pooled relu (or LN) taps */
static int cmd_viewshare(int argc, char **argv)
{
    const char *spec = nullptr, *cache = "/data/ssl-audit/viewshare", *nets[VS_MAXN];
    const char *modes = "0,1,2", *nmodes = "1";
    int nn = 0, maxb = VS_MAXB;
    unsigned long long seed = 1;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--spec")) spec = argv[i + 1];
        else if (!strcmp(argv[i], "--cache")) cache = argv[i + 1];
        else if (!strcmp(argv[i], "--net") && nn < VS_MAXN) nets[nn++] = argv[i + 1];
        else if (!strcmp(argv[i], "--modes")) modes = argv[i + 1];
        else if (!strcmp(argv[i], "--net-modes")) nmodes = argv[i + 1];
        else if (!strcmp(argv[i], "--boxes")) maxb = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--seed")) seed = strtoull(argv[i + 1], nullptr, 10);
        else { fprintf(stderr, "viewshare: unknown %s\n", argv[i]); return 2; }
    }
    if (!spec || argc % 2 == 0 || maxb < 8 || maxb > VS_MAXB) {
        fprintf(stderr, "usage: ultra viewshare --spec SPEC [--net init:SEED | --net CKPT]... [--modes 0,1,2] [--net-modes 1] [--boxes N] [--cache DIR] [--seed S]\n");
        return 2;
    }
    char ct[1024], fl[1024], tl[1024];
    if (vs_kv(spec, "ct78", ct, sizeof ct) || vs_kv(spec, "fit78", fl, sizeof fl) || vs_kv(spec, "test78", tl, sizeof tl)) { fprintf(stderr, "viewshare: %s needs ct78, fit78, test78\n", spec); return 2; }
    int64_t lo[VS_MAXB][3];
    int B = vs_boxes(fl, lo, maxb);
    if (B < 0) return 1;
    const int nt = vs_boxes(tl, lo + B, maxb - B);
    if (nt < 0) return 1;
    const int nfit = B;
    B += nt;
    uint8_t *pbox = malloc((size_t)256 * 256 * 256);
    size_t pdiff = 0;
    int hm[3] = {0}, nm[3] = {0};
    for (const char *c = modes; *c; c++) if (*c >= '0' && *c <= '2') hm[*c - '0'] = 1;
    for (const char *c = nmodes; *c; c++) if (*c >= '0' && *c <= '2') nm[*c - '0'] = hm[*c - '0'] = 1;
    net *M[VS_MAXN];
    int hn[VS_MAXN];
    char tag[VS_MAXN][64];
    for (int k = 0; k < nn; k++) {
        const int init = !strncmp(nets[k], "init:", 5);
        M[k] = nullptr;   /* opened one at a time below: a CPU net's 224^3 forward holds ~50 GB */
        hn[k] = init ? 0 : feat_headnorm(nets[k]);
        if (init) snprintf(tag[k], sizeof tag[k], "init seed %s", nets[k] + 5);
        else { const char *b = strrchr(nets[k], '/'); const char *e = b; while (e > nets[k] && e[-1] != '/') e--; snprintf(tag[k], sizeof tag[k], "%.*s", (int)(b ? b - e : 40), b ? e : nets[k]); }
    }
    char cmd[1100];
    snprintf(cmd, sizeof cmd, "%s", cache);
    mkdir(cmd, 0775);
    zarr *z = zarr_open(ct, nullptr, 0);
    if (!z) { fprintf(stderr, "viewshare: cannot open %s\n", ct); return 1; }
    const size_t BV = (size_t)VS_BOX * VS_BOX * VS_BOX, GV = (size_t)VS_G * VS_G * VS_G;
    uint8_t *box = malloc(BV), *v = malloc(GV), *tmp = malloc(GV);
    double *G[3][2], *S[3][2], *I[3][2], *N[3][VS_MAXN][VS_NF][2];
    const int nd[VS_NF] = {net_feat_ch[0], net_feat_ch[1]};
    for (int m = 0; m < 3; m++) for (int a = 0; a < 2; a++) {
        G[m][a] = calloc((size_t)B * VS_GDIM, 8), S[m][a] = calloc((size_t)B * VS_S, 8), I[m][a] = calloc((size_t)B * VS_I, 8);
        for (int k = 0; k < nn; k++) for (int f = 0; f < VS_NF; f++) N[m][k][f][a] = calloc((size_t)B * nd[f], 8);
    }
    const int gn[3] = {VS_G, VS_G, VS_G};
    float *ft[NET_FEATS];
    for (int f = 0; f < NET_FEATS; f++) ft[f] = malloc(feat_bytes(f, gn));
    const double t0 = tnow();
    for (int b = 0; b < B; b++) {
        char cp[1200];
        snprintf(cp, sizeof cp, "%s/box-%lld-%lld-%lld-%d.u8", cache, (long long)lo[b][0], (long long)lo[b][1], (long long)lo[b][2], VS_BOX);
        FILE *f = fopen(cp, "rb");
        const int have = f && fread(box, 1, BV, f) == BV;
        if (f) fclose(f);
        if (!have) {
            const int64_t o[3] = {lo[b][0] + 128 - VS_BOX / 2, lo[b][1] + 128 - VS_BOX / 2, lo[b][2] + 128 - VS_BOX / 2}, n3[3] = {VS_BOX, VS_BOX, VS_BOX};
            if (zarr_read(z, o, n3, box)) { fprintf(stderr, "viewshare: read error, box %d\n", b); return 1; }
            f = fopen(cp, "wb");
            if (f) fwrite(box, 1, BV, f), fclose(f);
        }
        {   /* the central 256^3: the probe's bytes */
            int64_t pl[3];
            int side = 0;
            const char *set = b < nfit ? "fit78" : "test78";
            const int bi = b < nfit ? b : b - nfit;
            if (sslw_read_box(spec, set, bi, nullptr, nullptr, nullptr, pl, &side) || side != 256 || pl[0] != lo[b][0] || pl[1] != lo[b][1] || pl[2] != lo[b][2]) {
                fprintf(stderr, "viewshare: %s box %d: sslw_read_box disagrees with the list (side %d)\n", set, bi, side);
                return 1;
            }
            if (sslw_read_box(spec, set, bi, nullptr, pbox, nullptr, pl, &side)) { fprintf(stderr, "viewshare: %s box %d unreadable or off the array\n", set, bi); return 1; }
            const int c0 = VS_BOX / 2 - 128;
            size_t diff = 0;
            for (int zz = 0; zz < 256; zz++) for (int yy = 0; yy < 256; yy++) for (int xx = 0; xx < 256; xx++) {
                uint8_t *q = &box[((size_t)(zz + c0) * VS_BOX + yy + c0) * VS_BOX + xx + c0];
                const uint8_t w = pbox[((size_t)zz * 256 + yy) * 256 + xx];
                diff += *q != w, *q = w;
            }
            pdiff += diff;
        }
        if (nn) {
            char pp[1200];
            snprintf(pp, sizeof pp, "%s/box-%lld-%lld-%lld-%d.p.u8", cache, (long long)lo[b][0], (long long)lo[b][1], (long long)lo[b][2], VS_BOX);
            FILE *g = fopen(pp, "wb");
            if (!g || fwrite(box, 1, BV, g) != BV) { fprintf(stderr, "viewshare: cannot write %s\n", pp); return 1; }
            fclose(g);
        }
        for (int m = 0; m < 3; m++) {
            if (!hm[m]) continue;
            for (int a = 0; a < 2; a++) {
                vs_view(box, b, m, a, seed, v, tmp);
                vs_hand(v, VS_G, G[m][a] + (size_t)b * VS_GDIM, S[m][a] + (size_t)b * VS_S, I[m][a] + (size_t)b * VS_I);
            }
        }
        fprintf(stderr, "viewshare: box %d of %d at %.0f s\n", b + 1, B, tnow() - t0);
    }
    for (int k = 0; k < nn; k++) {
        const int init = !strncmp(nets[k], "init:", 5);
        M[k] = feat_net(init ? nullptr : nets[k], init ? strtoull(nets[k] + 5, nullptr, 10) : 1, -1, nullptr);
        if (!M[k]) return 1;
        for (int b = 0; b < B; b++) {
            char cp[1200];
            snprintf(cp, sizeof cp, "%s/box-%lld-%lld-%lld-%d.p.u8", cache, (long long)lo[b][0], (long long)lo[b][1], (long long)lo[b][2], VS_BOX);
            FILE *f = fopen(cp, "rb");
            const int have = f && fread(box, 1, BV, f) == BV;
            if (f) fclose(f);
            if (!have) { fprintf(stderr, "viewshare: %s missing\n", cp); return 1; }
            for (int m = 0; m < 3; m++) {
                if (!nm[m]) continue;
                for (int a = 0; a < 2; a++) {
                    vs_view(box, b, m, a, seed, v, tmp);
                    net_feat(M[k], v, gn, ft);
                    if (hn[k]) feat_headnorm_apply(ft, gn);
                    for (int fi = 0; fi < VS_NF; fi++) {
                        const size_t cells = feat_cells(fi, gn);
                        double *o = N[m][k][fi][a] + (size_t)b * nd[fi];
                        for (size_t c = 0; c < cells; c++)
                            for (int ch = 0; ch < nd[fi]; ch++) { const float x = ft[fi][c * nd[fi] + ch]; o[ch] += (hn[k] ? x : (x > 0 ? x : 0)) / cells; }
                    }
                }
            }
            fprintf(stderr, "viewshare: net %d of %d, box %d of %d at %.0f s\n", k + 1, nn, b + 1, B, tnow() - t0);
        }
        net_close(M[k]), M[k] = nullptr;
    }
    zarr_close(z);
    free(pbox);
    printf("  viewshare: %s, %d boxes (384^3 about the spec's 256^3 boxes; the central 256^3 the probe's bytes, which differ from the raw read in %zu voxels), 224^3 globals, %d nets; looks are affine + noise (no eq filter or blur draws)\n", ct, B, pdiff, nn);
    static const char *MN[3] = {"0 (same offset)", "1 (loader offsets)", "2 (opposite corners)"};
    for (int m = 0; m < 3; m++) {
        if (!hm[m]) continue;
        /* sets from the per-view arrays */
        double *Tr[2], *Ti[2], *Ac[2], *Gi[2];
        for (int a = 0; a < 2; a++) {
            Tr[a] = malloc(sizeof(double) * B * VS_T), Ti[a] = malloc(sizeof(double) * B * VS_TI), Ac[a] = malloc(sizeof(double) * B * (VS_ACF + 1)), Gi[a] = malloc(sizeof(double) * B * VS_GIDIM);
            for (int b = 0; b < B; b++) {
                const double *g = G[m][a] + (size_t)b * VS_GDIM;
                memcpy(Tr[a] + b * VS_T, g, 8 * VS_T), memcpy(Ti[a] + b * VS_TI, g + VS_T, 8 * VS_TI), memcpy(Ac[a] + b * (VS_ACF + 1), g + VS_T + VS_TI, 8 * (VS_ACF + 1));
                memcpy(Gi[a] + b * VS_GIDIM, g + VS_T, 8 * VS_GIDIM);
            }
        }
        double *Gm = malloc(sizeof(double) * B * VS_GIDIM), *GS = malloc(sizeof(double) * B * (VS_GIDIM + VS_S));
        for (int b = 0; b < B; b++) {
            for (int j = 0; j < VS_GIDIM; j++) Gm[b * VS_GIDIM + j] = (Gi[0][b * VS_GIDIM + j] + Gi[1][b * VS_GIDIM + j]) / 2, GS[b * (VS_GIDIM + VS_S) + j] = Gi[0][b * VS_GIDIM + j];
            for (int j = 0; j < VS_S; j++) GS[b * (VS_GIDIM + VS_S) + VS_GIDIM + j] = S[m][0][b * VS_S + j];
        }
        vsset st[6 + 2 * VS_MAXN];
        int ns = 0;
        st[ns++] = (vsset){"G structure tensor", VS_T, {Tr[0], Tr[1]}};
        st[ns++] = (vsset){"G tensor invariants", VS_TI, {Ti[0], Ti[1]}};
        st[ns++] = (vsset){"G normal acf + peak", VS_ACF + 1, {Ac[0], Ac[1]}};
        st[ns++] = (vsset){"G invariants (all)", VS_GIDIM, {Gi[0], Gi[1]}};
        st[ns++] = (vsset){"S grey statistics", VS_S, {S[m][0], S[m][1]}};
        st[ns++] = (vsset){"I ink-scale residual", VS_I, {I[m][0], I[m][1]}};
        char nm2[VS_MAXN][VS_NF][96];
        if (nm[m])
            for (int k = 0; k < nn; k++) for (int f = 0; f < VS_NF; f++) {
                snprintf(nm2[k][f], sizeof nm2[k][f], "N %s %s%s", tag[k], f ? "d3" : "bb", hn[k] ? " LN" : "");
                st[ns++] = (vsset){nm2[k][f], nd[f], {N[m][k][f][0], N[m][k][f][1]}};
            }
        vs_report(MN[m], st, ns, B, Gm, VS_GIDIM, GS, VS_GIDIM + VS_S);
        for (int a = 0; a < 2; a++) free(Tr[a]), free(Ti[a]), free(Ac[a]), free(Gi[a]);
        free(Gm), free(GS);
    }
    return 0;
}
ULTRA_CMD(viewshare, cmd_viewshare, "desk: what two global crops of one place share, on a probe spec's Paris4 boxes: partner retrieval from geometry / grey / ink-scale / net features (--spec SPEC --net init:SEED|CKPT ...)");

/* toymgmgap (CPU): what MGM's loss says about the fibres. On the decorrelated toy's masked voxels (target ref >> 4, 16 bins, as ssl_train),
   the cross-entropy of three predictors: the marginal (knows nothing), the sheet oracle (knows the clean sheet field h exactly, not the
   fibre: the bin distribution over a uniform fibre phase) and the full oracle (knows the clean grey: 0). A trained MGM loss at the sheet
   oracle's value means the net predicts sheets and nothing of the fibres (the class) */
static int test_toymgmgap(void)
{
    toy_dec = 1;
    uint64_t s = 77;
    double cnt[16] = {0}, tot = 0, ce_sheet = 0;
    enum { NPH = 64 };
    static double mh[NPH];
    for (int i = 0; i < NPH; i++) mh[i] = cos(6.283185307179586 * (i + 0.5) / NPH);
    double *hs = malloc(sizeof(double) * TG * TG * TG);
    uint8_t *bins = malloc((size_t)TG * TG * TG);
    for (int pl = 0; pl < 16; pl++) {
        const tplace p = place_new(pl % NCLS, &s);
        /* the masked voxels of one view at offset 16: the sheet field h and the target bin per voxel (no symmetry: bins are symmetric-free) */
        const int o = 16;
        size_t nm = 0;
        for (int z = 0; z < TG; z++) for (int y = 0; y < TG; y++) for (int x = 0; x < TG; x++) {
            if (((z / 16) * 7 + (y / 16) * 3 + (x / 16)) % 10 >= 3) continue;   /* ~30 % of 16^3 blocks, as the toy's 2^3-token mask blocks */
            const double X[3] = {p.o[0] + o + z, p.o[1] + o + y, p.o[2] + o + x};
            const double sn = (p.n[0] * X[0] + p.n[1] * X[1] + p.n[2] * X[2]) / p.pitch + p.phase;
            double h = cos(6.283185307179586 * sn);
            h = h > 0 ? h * h * h * h : 0;
            hs[nm] = h, bins[nm] = q8(clean(&p, o + z, o + y, o + x)) >> 4, nm++;
        }
        for (size_t i = 0; i < nm; i++) {
            cnt[bins[i]]++, tot++;
            double pb[16] = {0};
            for (int k = 0; k < NPH; k++) pb[q8(30 + 170 * hs[i] * (1 + 0.4 * mh[k])) >> 4] += 1.0 / NPH;
            ce_sheet += -log(fmax(pb[bins[i]], 1e-9));
        }
    }
    toy_dec = 0;
    double ce_marg = 0;
    for (int b = 0; b < 16; b++) if (cnt[b] > 0) ce_marg += -cnt[b] / tot * log(cnt[b] / tot);
    ce_sheet /= tot;
    const double eps = 0.0;
    printf("  MGM cross-entropy on the masked voxels (16 bins, target the clean grey): marginal %.3f, sheet oracle (h known, fibre phase not) %.3f, full oracle %.3f\n", ce_marg, ce_sheet, eps);
    free(hs), free(bins);
    return !(ce_sheet < ce_marg);
}
ULTRA_TEST(toymgmgap);

/* ---- mgmfloor (desk CPU): reference cross-entropies for MGM's loss (target ref >> 4, 16 bins, masked data voxels) ----
   A ladder of oracle predictors, each a conditional histogram p(bin | one value at the voxel), fit on half of the crops and scored on the
   other half: L0 the marginal; L1(R) the sheet field, ref averaged over a disc of radius R in the local sheet plane (the structure
   tensor's two smaller eigenvectors; gradient on ref blurred sigma 1, tensor integrated sigma 4), across-sheet profile kept, in-plane
   texture (fibres, ink, cracks) averaged out: the real-data analogue of the toy's sheet oracle (toymgmgap 0.51); L2(s) ref blurred
   isotropically at sigma s (1, 2): the sub-sheet structure kept, voxel noise lost. A run's MGM above L1 models sheets at most */
enum { MF_NR = 3, MF_NI = 2, MF_NW = MF_NR, MF_NF = 1 + MF_NR + MF_NI + MF_NW, MF_PER = 20000 };   /* MF_NW: the sheet field oriented by winding labels (--wind) */
static const int MF_R[MF_NR] = {3, 5, 8};   /* in-plane Gaussian sigma (voxels); points to 2.5 sigma */
static double mf_gsig = 2;   /* the gradient blur of the structure tensor */
static const double MF_S[MF_NI] = {1, 2};
typedef struct { double h[2][MF_NF][256][16]; } mfhist;   /* [fit / test][predictor][feature value][bin] */
static void blur1(float *a, int n, double sig, float *tmp)   /* separable Gaussian in place, zero outside */
{
    const int r = (int)ceil(3 * sig);
    double k[64], ks = 0;
    for (int i = -r; i <= r; i++) ks += k[i + r] = exp(-0.5 * i * i / (sig * sig));
    for (int i = 0; i <= 2 * r; i++) k[i] /= ks;
    const size_t st[3] = {(size_t)n * n, (size_t)n, 1}, V = (size_t)n * n * n;
    for (int ax = 0; ax < 3; ax++) {
        for (size_t v = 0; v < V; v++) {
            const int c = (int)(v / st[ax] % n);
            double s = 0;
            for (int i = -r; i <= r; i++) { const int q = c + i; if (q >= 0 && q < n) s += k[i + r] * a[v + (ptrdiff_t)i * (ptrdiff_t)st[ax]]; }
            tmp[v] = (float)s;
        }
        memcpy(a, tmp, V * 4);
    }
}
static double tril(const uint8_t *v, int n, double z, double y, double x, int *ok)
{
    const int z0 = (int)floor(z), y0 = (int)floor(y), x0 = (int)floor(x);
    if (z0 < 0 || y0 < 0 || x0 < 0 || z0 >= n - 1 || y0 >= n - 1 || x0 >= n - 1) { *ok = 0; return 0; }
    const double fz = z - z0, fy = y - y0, fx = x - x0;
    double s = 0;
    for (int c = 0; c < 8; c++) {
        const uint8_t g = v[((size_t)(z0 + (c >> 2)) * n + y0 + (c >> 1 & 1)) * n + x0 + (c & 1)];
        if (!g) { *ok = 0; return 0; }
        s += g * ((c >> 2) ? fz : 1 - fz) * ((c >> 1 & 1) ? fy : 1 - fy) * ((c & 1) ? fx : 1 - fx);
    }
    *ok = 1;
    return s;
}
/* one crop: ref n^3 (0 = no data), sel[v] = 1 where MGM scores (masked data voxels); into H[part] */
/* in-plane Gaussian average of ref about voxel (z, y, x) in the plane of eigenvectors E[0], E[1] */
static int mf_disc(const uint8_t *ref, int n, int z, int y, int x, double E[3][3], double sg, int fallback)
{
    double sum = 0, cnt = 0;
    const int R = (int)ceil(2.5 * sg);
    for (int a = -R; a <= R; a++) for (int b = -R; b <= R; b++) {
        if (a * a + b * b > R * R) continue;
        int ok;
        const double g = tril(ref, n, z + a * E[0][0] + b * E[1][0], y + a * E[0][1] + b * E[1][1], x + a * E[0][2] + b * E[1][2], &ok);
        const double w = exp(-0.5 * (a * a + b * b) / (sg * sg));
        if (ok) sum += w * g, cnt += w;
    }
    return cnt ? (int)lround(sum / cnt) : fallback;
}
/* wph, wkn (or nullptr): the winding labels on the crop's grid (wind-1's wphase, wknown): a second sheet plane from the structure tensor of
   the phase field (cos, sin of 2 pi wphase / 252 where bit 1 is set and bit 128, sheet voxel, is not), integrated sigma 4; with them only
   voxels where that tensor is defined are scored, so L1 and L1w read the same voxels */
static void mf_crop(const uint8_t *ref, const uint8_t *sel, int n, uint64_t seed, mfhist *H, int part, const uint8_t *wph, const uint8_t *wkn)
{
    const size_t V = (size_t)n * n * n;
    float *b1 = malloc(V * 4), *b2 = malloc(V * 4), *tmp = malloc(V * 4), *T[6];
    float *bg = malloc(V * 4);
    for (size_t v = 0; v < V; v++) b1[v] = ref[v], b2[v] = ref[v], bg[v] = ref[v];
    blur1(b1, n, MF_S[0], tmp), blur1(b2, n, MF_S[1], tmp), blur1(bg, n, mf_gsig, tmp);
    for (int k = 0; k < 6; k++) T[k] = calloc(V, 4);
    for (int z = 1; z < n - 1; z++) for (int y = 1; y < n - 1; y++) for (int x = 1; x < n - 1; x++) {
        const size_t v = ((size_t)z * n + y) * n + x;
        const double gz = (bg[v + (size_t)n * n] - bg[v - (size_t)n * n]) / 2, gy = (bg[v + n] - bg[v - n]) / 2, gx = (bg[v + 1] - bg[v - 1]) / 2;
        T[0][v] = (float)(gz * gz), T[1][v] = (float)(gy * gy), T[2][v] = (float)(gx * gx), T[3][v] = (float)(gz * gy), T[4][v] = (float)(gz * gx), T[5][v] = (float)(gy * gx);
    }
    for (int k = 0; k < 6; k++) blur1(T[k], n, 4, tmp);
    float *Tw[7] = {0};
    if (wph) {
        float *cs = malloc(V * 4), *sn = malloc(V * 4);
        uint8_t *ok = malloc(V);
        for (size_t v = 0; v < V; v++) {
            ok[v] = (wkn[v] & 1) && !(wkn[v] & 128) && wph[v] < 252;
            cs[v] = ok[v] ? (float)cos(6.283185307179586 * wph[v] / 252) : 0, sn[v] = ok[v] ? (float)sin(6.283185307179586 * wph[v] / 252) : 0;
        }
        for (int k = 0; k < 7; k++) Tw[k] = calloc(V, 4);
        for (int z = 1; z < n - 1; z++) for (int y = 1; y < n - 1; y++) for (int x = 1; x < n - 1; x++) {
            const size_t v = ((size_t)z * n + y) * n + x, st[3] = {(size_t)n * n, (size_t)n, 1};
            int good = ok[v];
            for (int a = 0; a < 3 && good; a++) good = ok[v + st[a]] && ok[v - st[a]];
            if (!good) continue;
            double gc[3], gs[3];
            for (int a = 0; a < 3; a++) gc[a] = (cs[v + st[a]] - cs[v - st[a]]) / 2, gs[a] = (sn[v + st[a]] - sn[v - st[a]]) / 2;
            Tw[0][v] = (float)(gc[0] * gc[0] + gs[0] * gs[0]), Tw[1][v] = (float)(gc[1] * gc[1] + gs[1] * gs[1]), Tw[2][v] = (float)(gc[2] * gc[2] + gs[2] * gs[2]);
            Tw[3][v] = (float)(gc[0] * gc[1] + gs[0] * gs[1]), Tw[4][v] = (float)(gc[0] * gc[2] + gs[0] * gs[2]), Tw[5][v] = (float)(gc[1] * gc[2] + gs[1] * gs[2]);
            Tw[6][v] = 1;
        }
        for (int k = 0; k < 7; k++) blur1(Tw[k], n, 4, tmp);
        free(cs), free(sn), free(ok);
    }
    size_t ns = 0;
    for (size_t v = 0; v < V; v++) ns += sel[v] && ref[v] && (!wph || Tw[6][v] > 0.05f);
    const double keep = ns > MF_PER ? (double)MF_PER / ns : 1;
    uint64_t s = seed;
    for (size_t v = 0; v < V; v++) {
        if (!sel[v] || !ref[v] || (wph && !(Tw[6][v] > 0.05f)) || u01(&s) >= keep) continue;
        const int z = (int)(v / ((size_t)n * n)), y = (int)(v / n % n), x = (int)(v % n), bin = ref[v] >> 4;
        int f[MF_NF];
        f[0] = 0;
        const double S[6] = {T[0][v], T[1][v], T[2][v], T[3][v], T[4][v], T[5][v]};
        double e[3], E[3][3];
        eig3v(S, e, E);
        for (int r = 0; r < MF_NR; r++) f[1 + r] = mf_disc(ref, n, z, y, x, E, MF_R[r], ref[v]);
        f[1 + MF_NR] = (int)lround(b1[v]), f[2 + MF_NR] = (int)lround(b2[v]);
        int nk = 1 + MF_NR + MF_NI;
        if (wph) {
            const double Sw[6] = {Tw[0][v], Tw[1][v], Tw[2][v], Tw[3][v], Tw[4][v], Tw[5][v]};
            double ew[3], Ew[3][3];
            eig3v(Sw, ew, Ew);
            for (int r = 0; r < MF_NW; r++) f[nk + r] = mf_disc(ref, n, z, y, x, Ew, MF_R[r], ref[v]);
            nk += MF_NW;
        }
        for (int k = 0; k < nk; k++) H->h[part][k][f[k] < 0 ? 0 : f[k] > 255 ? 255 : f[k]][bin]++;
    }
    for (int k = 0; k < 6; k++) free(T[k]);
    for (int k = 0; k < 7; k++) free(Tw[k]);
    free(b1), free(b2), free(bg), free(tmp);
}
/* test cross-entropy of predictor k: p(bin | f) from the fit counts (add-alpha 0.1 over 16 bins; a feature value unseen in fit falls
   back to the fit marginal) */
static double mf_ce(const mfhist *H, int k, double *nt)
{
    /* p(bin | f): fit counts pooled over the feature values within +-4 of f (a kernel of 9 grey levels: the conditional is smooth in f, and
       unpooled 256 x 16 cells over-fit the fit half), add-0.5; a pool with no fit voxel falls back to the fit marginal */
    double marg[16] = {0}, mt = 0, ce = 0, n = 0;
    for (int f = 0; f < 256; f++) for (int b = 0; b < 16; b++) marg[b] += H->h[0][k][f][b], mt += H->h[0][k][f][b];
    for (int f = 0; f < 256; f++) {
        double pc[16] = {0}, fs = 0;
        for (int g = f - 4; g <= f + 4; g++) if (g >= 0 && g < 256) for (int b = 0; b < 16; b++) pc[b] += H->h[0][k][g][b], fs += H->h[0][k][g][b];
        for (int b = 0; b < 16; b++) {
            const double c = H->h[1][k][f][b];
            if (!c) continue;
            const double p = fs > 0 ? (pc[b] + 0.5) / (fs + 8) : (marg[b] + 0.5) / (mt + 8);
            ce += -c * log(p), n += c;
        }
    }
    if (nt) *nt = n;
    return n ? ce / n : NAN;
}
static void mf_print(const char *what, const mfhist *H)
{
    double n;
    const double l0 = mf_ce(H, 0, &n);
    printf("  %s: %.0f scored voxels (test half); L0 marginal %.3f | L1 sheet field in-plane sigma", what, n, l0);
    for (int r = 0; r < MF_NR; r++) printf(" %d: %.3f", MF_R[r], mf_ce(H, 1 + r, nullptr));
    printf(" | L2 isotropic sigma");
    for (int i = 0; i < MF_NI; i++) printf(" %.0f: %.3f", MF_S[i], mf_ce(H, 1 + MF_NR + i, nullptr));
    double nw;
    mf_ce(H, 1 + MF_NR + MF_NI, &nw);
    if (nw > 0) {
        printf(" | L1w sheet field from the winding labels, sigma");
        for (int r = 0; r < MF_NW; r++) printf(" %d: %.3f", MF_R[r], mf_ce(H, 1 + MF_NR + MF_NI + r, nullptr));
    }
    printf("\n");
}

/* toymgmfloor (CPU): the ladder on toy_dec views (made here without symmetry; MGM's masks as the toy draws them), with the exact sheet
   field h as one more feature through the same histogram estimator. The estimator's own bias (finite places: exact h through it against
   the uniform-phase analytic oracle) is printed; the structure-tensor sheet field L1 must come within 0.05 of the exact h through the
   same estimator at some sigma, else it is not good enough for real data */
static int test_toymgmfloor(void)
{
    toy_dec = 1;
    uint64_t s = 93;
    mfhist *H = calloc(1, sizeof *H);
    static double hx[2][256][16];
    memset(hx, 0, sizeof hx);
    double ana = 0, nana = 0;
    const int n = TG, T = n / SSLD_TOK;
    const size_t V = (size_t)n * n * n;
    uint8_t *ref = malloc(V), *tch = malloc(V), *sel = malloc(V);
    for (int pl = 0; pl < 128; pl++) {
        const tplace p = place_new(pl % NCLS, &s);
        float *rg = region(&p);
        const tlook lk = look_new(&s);
        const int o[3] = {16, 16, 16};
        view_make(rg, o, n, &lk, &s, tch, ref);
        uint8_t mk[1728];
        for (int u = 0; u < T * T * T; u++) mk[u] = 0;
        for (int bz = 0; bz < T; bz += 2) for (int by = 0; by < T; by += 2) for (int bx = 0; bx < T; bx += 2) {
            if (u01(&s) >= 0.3) continue;
            for (int d = 0; d < 8; d++) mk[((bz + (d >> 2)) * T + by + (d >> 1 & 1)) * T + bx + (d & 1)] = 1;
        }
        for (size_t i = 0; i < V; i++) {
            const int z = (int)(i / ((size_t)n * n)), y = (int)(i / n % n), x = (int)(i % n);
            sel[i] = mk[(z / SSLD_TOK * T + y / SSLD_TOK) * T + x / SSLD_TOK];
            if (!sel[i]) continue;
            const double X[3] = {p.o[0] + o[0] + z, p.o[1] + o[1] + y, p.o[2] + o[2] + x};
            const double sn = (p.n[0] * X[0] + p.n[1] * X[1] + p.n[2] * X[2]) / p.pitch + p.phase;
            double h = cos(6.283185307179586 * sn);
            h = h > 0 ? h * h * h * h : 0;
            hx[pl >> 2 & 1][(int)lround(h * 255)][ref[i] >> 4]++;   /* halves by place groups of 4: both hold every class */
            {
                double pb[16] = {0};
                for (int k = 0; k < 64; k++) pb[q8(30 + 170 * h * (1 + 0.4 * cos(6.283185307179586 * (k + 0.5) / 64))) >> 4] += 1.0 / 64;
                ana += -log(fmax(pb[ref[i] >> 4], 1e-9)), nana++;
            }
        }
        mf_crop(ref, sel, n, s + (uint64_t)pl, H, pl >> 2 & 1, nullptr, nullptr);
        free(rg);
    }
    toy_dec = 0;
    mf_print("toy_dec, no symmetry", H);
    /* the exact oracle through the same histogram estimator (all masked voxels, not subsampled) */
    mfhist *E = calloc(1, sizeof *E);
    for (int a = 0; a < 2; a++) for (int f = 0; f < 256; f++) for (int b = 0; b < 16; b++) E->h[a][0][f][b] = hx[a][f][b];
    printf("  exact h through the histogram estimator: %.3f; the uniform-phase analytic oracle on the same voxels: %.3f\n", mf_ce(E, 0, nullptr), ana / nana);
    double best = 1e9;
    const double ex = mf_ce(E, 0, nullptr);
    for (int r = 0; r < MF_NR; r++) best = fmin(best, fabs(mf_ce(H, 1 + r, nullptr) - ex));
    free(H), free(E), free(ref), free(tch), free(sel);
    return !(best < 0.05);
}
ULTRA_TEST(toymgmfloor);
/* ultra mgmfloor: the ladder on (a) a run's own training draws (--cfg: its roots, eq, norm, exclude, global side; host views; MGM's
   scored voxels = masked tokens' data voxels of each global's ref), per volume and pooled, halves by draw parity; or (b) a probe spec's
   Paris4 boxes (--spec: sslw_read_box fit78 + test78; two 160^3 crops per box at offsets on the 8-voxel grid; every data voxel, as an
   unconditional predictor does not depend on which voxels a mask picks), halves by box parity */
static int cmd_mgmfloor(int argc, char **argv)
{
    const char *cf = nullptr, *spec = nullptr, *roots = nullptr, *eq = nullptr, *norm = nullptr, *index = nullptr, *wind = nullptr, *sense = nullptr;
    int draws = 200, side = 160;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--cfg")) cf = argv[i + 1];
        else if (!strcmp(argv[i], "--spec")) spec = argv[i + 1];
        else if (!strcmp(argv[i], "--roots")) roots = argv[i + 1];
        else if (!strcmp(argv[i], "--eq")) eq = argv[i + 1];
        else if (!strcmp(argv[i], "--norm")) norm = argv[i + 1];
        else if (!strcmp(argv[i], "--index")) index = argv[i + 1];
        else if (!strcmp(argv[i], "--draws")) draws = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--side")) side = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--wind")) wind = argv[i + 1];
        else if (!strcmp(argv[i], "--sense")) sense = argv[i + 1];
        else { fprintf(stderr, "mgmfloor: unknown %s\n", argv[i]); return 2; }
    }
    if (argc % 2 == 0 || !!cf == !!spec || draws < 2 || side < 64 || side > 256 || side % 32) {
        fprintf(stderr, "usage: ultra mgmfloor --cfg CFG [--roots R] [--eq EQ] [--norm DIR] [--index IX] [--draws N] | --spec SPEC [--side 160]\n");
        return 2;
    }
    if (spec) {
        mfhist *H = calloc(1, sizeof *H);
        /* --wind DIR --sense TSV: wind-1's winding labels on the CT's grid; only boxes whose overlapping sense boxes (each overlapping by
           at least 10 % of the probe box) all have q_sense >= 0.95 over >= 1000 pairs (radial order not under review) */
        zarr *zph = nullptr, *zkn = nullptr;
        int64_t (*sb)[6] = nullptr;
        double (*sq)[2] = nullptr;
        int nsb = 0, skipped = 0;
        if (!!wind != !!sense) { fprintf(stderr, "mgmfloor: --wind and --sense go together\n"); return 2; }
        if (wind) {
            char pth[1024];
            snprintf(pth, sizeof pth, "%s/wphase", wind), zph = zarr_open(pth, nullptr, 0);
            snprintf(pth, sizeof pth, "%s/wknown", wind), zkn = zarr_open(pth, nullptr, 0);
            FILE *f = fopen(sense, "r");
            if (!zph || !zkn || !f) { fprintf(stderr, "mgmfloor: cannot open %s or %s\n", wind, sense); return 1; }
            sb = malloc(sizeof *sb * 65536), sq = malloc(sizeof *sq * 65536);
            char line[512];
            while (nsb < 65536 && fgets(line, sizeof line, f)) {
                long long a[6];
                double q, np;
                if (sscanf(line, "%lld %lld %lld %lld %lld %lld %lf %lf", &a[0], &a[1], &a[2], &a[3], &a[4], &a[5], &q, &np) == 8) {
                    for (int k = 0; k < 6; k++) sb[nsb][k] = a[k];
                    sq[nsb][0] = q, sq[nsb][1] = np, nsb++;
                }
            }
            fclose(f);
        }
        uint8_t *wph = nullptr, *wkn = nullptr, *cph = nullptr, *ckn = nullptr;
        int64_t lo[3];
        int sd = 0, nb = 0;
        uint8_t *box = nullptr, *crop = malloc((size_t)side * side * side), *sel = malloc((size_t)side * side * side);
        memset(sel, 1, (size_t)side * side * side);
        uint64_t s = 5;
        for (int set = 0; set < 2; set++)
            for (int b = 0;; b++) {
                const char *sn = set ? "test78" : "fit78";
                if (sslw_read_box(spec, sn, b, nullptr, nullptr, nullptr, lo, &sd) < 0 || sd < side) break;
                if (!box) box = malloc((size_t)sd * sd * sd);
                if (sslw_read_box(spec, sn, b, nullptr, box, nullptr, lo, &sd)) { fprintf(stderr, "mgmfloor: %s box %d unreadable, left out\n", sn, b); continue; }
                if (wind) {
                    int good = 1, any = 0;
                    for (int q = 0; q < nsb; q++) {
                        double ov = 1;
                        for (int k = 0; k < 3; k++) ov *= fmax(0, (double)(fmin(lo[k] + sd, sb[q][k] + sb[q][3 + k]) - fmax(lo[k], sb[q][k])));
                        if (ov < 0.1 * sd * sd * sd) continue;
                        any = 1, good &= sq[q][0] >= 0.95 && sq[q][1] >= 1000;
                    }
                    if (!any || !good) { skipped++; continue; }
                    if (!wph) wph = malloc((size_t)sd * sd * sd), wkn = malloc((size_t)sd * sd * sd), cph = malloc((size_t)side * side * side), ckn = malloc((size_t)side * side * side);
                    const int64_t nn[3] = {sd, sd, sd};
                    if (zarr_read(zph, lo, nn, wph) || zarr_read(zkn, lo, nn, wkn)) { fprintf(stderr, "mgmfloor: wind read error\n"); return 1; }
                }
                for (int a = 0; a < 2; a++) {
                    int o[3];
                    for (int k = 0; k < 3; k++) o[k] = 8 * (int)(sm64(&s) % ((sd - side) / 8 + 1));
                    for (int z = 0; z < side; z++) for (int y = 0; y < side; y++) {
                        const size_t d = ((size_t)z * side + y) * side, r = ((size_t)(o[0] + z) * sd + o[1] + y) * sd + o[2];
                        memcpy(crop + d, box + r, side);
                        if (wind) memcpy(cph + d, wph + r, side), memcpy(ckn + d, wkn + r, side);
                    }
                    mf_crop(crop, sel, side, s + (uint64_t)(nb * 2 + a), H, nb & 1, wind ? cph : nullptr, wind ? ckn : nullptr);
                }
                nb++;
                fprintf(stderr, "mgmfloor: box %d\n", nb);
            }
        char what[256];
        snprintf(what, sizeof what, "%s, %d boxes%s, %d^3 crops", spec, nb, wind ? " (winding sense >= 0.95)" : "", side);
        if (wind) printf("  mgmfloor: %d boxes left out (sense < 0.95, < 1000 pairs, or no sense box)\n", skipped);
        mf_print(what, H);
        free(H), free(box), free(crop), free(sel), free(wph), free(wkn), free(cph), free(ckn), free(sb), free(sq);
        if (zph) zarr_close(zph), zarr_close(zkn);
        return nb ? 0 : 1;
    }
    cfg *c = cfg_load(cf);
    if (!c) return 1;
    ssld_opt o = {.roots = roots ? roots : c->ssl_roots, .index = index ? index : nullptr, .norm_dir = norm ? norm : c->ssl_norm, .eq_json = eq ? eq : c->ssl_eq,
                  .exclude = c->ssl_exclude, .held = c->ssl_held, .seed = c->seed, .views_gpu = 0};
    ssld_scale(&o, c->ssl_global);
    ssld_src *S = ssld_open(&o);
    if (!S) return 1;
    const int nv = ssld_nvol(S);
    mfhist *H = calloc((size_t)nv + 1, sizeof *H);
    ssld_sample sm;
    int got = 0;
    for (int i = 0; i < draws; i++) {
        memset(&sm, 0, sizeof sm);
        if (ssld_draw_views(S, (uint64_t)i, &sm)) { ssld_free(&sm); continue; }
        for (int a = 0; a < sm.ng && a < 2; a++) {
            const ssld_view *v = &sm.v[a];
            if (!v->ref || !v->mask) continue;
            const int n = v->n, T = n / SSLD_TOK;
            const size_t V = (size_t)n * n * n;
            uint8_t *sel = malloc(V);
            for (size_t q = 0; q < V; q++) {
                const int z = (int)(q / ((size_t)n * n)), y = (int)(q / n % n), x = (int)(q % n);
                sel[q] = v->mask[(z / SSLD_TOK * T + y / SSLD_TOK) * T + x / SSLD_TOK];
            }
            mf_crop(v->ref, sel, n, (uint64_t)i * 2 + a + 1, &H[sm.vol], i & 1, nullptr, nullptr);
            mf_crop(v->ref, sel, n, (uint64_t)i * 2 + a + 1, &H[nv], i & 1, nullptr, nullptr);
            free(sel);
        }
        got++;
        ssld_free(&sm);
        fprintf(stderr, "mgmfloor: draw %d of %d\n", i + 1, draws);
    }
    printf("  mgmfloor: %s, %d draws (host views, MGM's masked data voxels of the two globals)\n", cf, got);
    for (int k = 0; k <= nv; k++) {
        double n;
        mf_ce(&H[k], 0, &n);
        if (n < 1000) continue;
        int lv;
        double um, vox, p;
        int64_t zl;
        const char *path = k < nv ? ssld_vol(S, k, &lv, &um, &vox, &p, &zl) : "all volumes";
        const char *bn = strrchr(path, '/');
        mf_print(bn ? bn + 1 : path, &H[k]);
    }
    free(H);
    ssld_close(S);
    cfg_free(c);
    return 0;
}
ULTRA_CMD(mgmfloor, cmd_mgmfloor, "desk: reference cross-entropies for MGM's loss (marginal, sheet field, isotropic blur) on a run's training draws (--cfg) or a probe spec's boxes (--spec)");

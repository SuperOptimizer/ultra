/* Tests and measurements of the GPU net (net_gpu.h): golden parity with the CPU reference in FP4 mode, end to end and per operation
   on the GPU's own inputs; GPU 0 against GPU 1; the net.c interface on the GPU; step / inference timing and memory (gbench); training
   on a planted synthetic window (goverfit). */
#include "lg16.h"
#include "bf16.h"
#include "gplan.h"
#include "net_gpu.h"
#include "gopt.h"
#include "wpack.h"
#include "mx.h"
#include "elem.h"
#include "ultra.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include "fp.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint64_t rng(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static size_t vol(const int n[3]) { return (size_t)n[0] * n[1] * n[2]; }
static void grid(const int n[3], int l, int m[3]) { for (int k = 0; k < 3; k++) m[k] = n[k] >> l; }
static uint8_t *down(const void *d, size_t bytes) { uint8_t *h = malloc(bytes); gpu_down(h, d, bytes); return h; }

/* a window with structure: a tilted sheet of material over air, noise, a zero (mask) corner; random class sets and weights */
static void window(const int n[3], uint64_t s, uint8_t *ct, uint8_t *set, uint8_t *wt)
{
    for (int z = 0; z < n[0]; z++)
        for (int y = 0; y < n[1]; y++)
            for (int x = 0; x < n[2]; x++) {
                const size_t v = ((size_t)z * n[1] + y) * n[2] + x;
                const double d = fabs(z - n[0] * 0.5 - 0.3 * (y - n[1] * 0.5) - 0.2 * sin(x * 0.2) * 4);
                const int c = (int)(40 + 150 * exp(-d * d / 30) + (double)(rng(&s) % 40));
                /* mask: a corner box inside one tile, and a column through z (32 x 32 where the window allows: whole cells of every
                   level) with one live voxel in it */
                const int cy = n[1] > 32 ? 32 : n[1] / 2, cx = n[2] > 32 ? 32 : n[2] / 2;
                const int mk = (z < 4 && y < 8 && x < 8) || (y >= n[1] - cy && x >= n[2] - cx && !(z == n[0] - 3 && y == n[1] - 5 && x == n[2] - 9));
                ct[v] = mk ? 0 : (uint8_t)(c > 255 ? 255 : c);
                set[v] = (uint8_t)(1 + rng(&s) % 7);
                wt[v] = rng(&s) % 5 ? (uint8_t)(rng(&s) % 256) : 0;
            }
}
/* values of two MX4 tensors that differ after decoding (-0 = +0, NaN = NaN); worst |diff| over the block amax of want */
typedef struct { size_t n, nd; double worst; } cmpr;
static cmpr cmpmx(const uint8_t *got, const uint8_t *want, int C, size_t V)
{
    float *a = malloc(V * C * 4), *b = malloc(V * C * 4);
    ref_mxdec(got, C, V, a);
    ref_mxdec(want, C, V, b);
    cmpr r = {V * C, 0, 0};
    for (size_t i = 0; i < V * C; i += 32) {
        float m = 0;
        for (int c = 0; c < 32; c++) m = fmaxf(m, fabsf(b[i + c]));
        for (int c = 0; c < 32; c++)
            if (fp_isnan(a[i + c]) || fp_isnan(b[i + c]) ? !(fp_isnan(a[i + c]) && fp_isnan(b[i + c])) : a[i + c] != b[i + c]) {   /* NaN equals NaN and nothing else */
                r.nd++;
                r.worst = fmax(r.worst, fabs((double)a[i + c] - b[i + c]) / (m > 0 ? m : 1));
            }
    }
    free(a); free(b);
    return r;
}
static double relerr(const double *a, const double *b, size_t n)   /* |a - b| / |b| (L2) */
{
    double d = 0, s = 0;
    for (size_t i = 0; i < n; i++) d += (a[i] - b[i]) * (a[i] - b[i]), s += b[i] * b[i];
    return s > 0 ? sqrt(d / s) : sqrt(d);
}

/* captured gradient tensors of one gnet_grad (tap): [0][i] dL/da[i], [1][l] gc[l], [2][l] gf[l], [3][0] gz */
/* sb[i]: the bf16 planes [co][V] of the tower's stream (NETSPEC 3) that conv i's forward wrote (ref_stream(i) >= 0) */
typedef struct { const ref *r; int n[3]; uint8_t *t[5][REF_HEAD]; float *lg; uint16_t *sb[REF_HEAD]; } capt;
/* bf16 planes [C][V] against values [V][C] (-0 = +0, NaN = NaN): the values that differ, and the worst |diff| over max(|want|, the
   tensor's RMS / 16) (a value far below the tensor's scale may come out of a sum the tensor cores order otherwise) */
static cmpr cmpbf(const uint16_t *got, const float *want, int C, size_t V)
{
    cmpr r = {V * C, 0, 0};
    double ss = 0;
    for (size_t k = 0; k < V * C; k++) ss += (double)want[k] * want[k];
    const double fl = sqrt(ss / (double)(V * C + 1)) / 16;
    for (int c = 0; c < C; c++)
        for (size_t v = 0; v < V; v++) {
            const float a = bf16_to_f32(got[(size_t)c * V + v]), b = want[v * C + c];
            if (fp_isnan(a) || fp_isnan(b) ? fp_isnan(a) && fp_isnan(b) : a == b) continue;
            r.nd++;
            r.worst = fmax(r.worst, fabs((double)a - b) / fmax(fabs((double)b), fl));
        }
    return r;
}
/* the logits of a training call: they live in a gradient slot until the loss (tap what 6); the device keeps them as fp16 planes
   (lg16.h), widened to fp32 here (bytes: the fp32 copy's) */
typedef struct { float *lg; size_t bytes; } lgc;
static void lg_widen(const uint8_t *dev, float *out, size_t n)
{
    uint16_t *h = malloc(n * 2);
    gpu_down(h, dev, n * 2);
    for (size_t i = 0; i < n; i++) out[i] = lg16_to_f32(h[i]);
    free(h);
}
static void lgtap(void *c_, int what, int i, const uint8_t *dev)
{
    lgc *c = c_;
    (void)i;
    if (what == 6) lg_widen(dev, c->lg, c->bytes / 4);
}
static void cap(void *c_, int what, int i, const uint8_t *dev)
{
    capt *c = c_;
    if (what == 6) { free(c->lg); c->lg = malloc(REF_K * vol(c->n) * 4); lg_widen(dev, c->lg, REF_K * vol(c->n)); return; }
    const int act = what == 0 || what == 4;
    const refcv *cv = &c->r->cv[act ? i : what == 3 ? 0 : 2 * i];
    int m[3];
    grid(c->n, act ? cv->lev : what == 3 ? 0 : i, m);
    const int C = act ? cv->co : what == 1 || what == 5 ? 2 * cv->co : what == 2 ? cv->ci : 32;
    if (what == 1 || what == 5) {   /* dL/dconcat_i arrives as its up part, then its skip part */
        uint8_t *h = down(dev, ref_mxbytes(C / 2, vol(m)));
        if (what == 1) { free(c->t[1][i]); c->t[1][i] = h; return; }
        uint8_t *both = malloc(ref_mxbytes(C, vol(m)));
        ref_concat(c->t[1][i], h, C / 2, vol(m), both);
        free(h); free(c->t[1][i]);
        c->t[1][i] = both;
        return;
    }
    free(c->t[what][i]);
    c->t[what][i] = down(dev, ref_mxbytes(C, vol(m)));
    if (what == 4 && ref_stream(c->r, i) >= 0) {   /* the stream's bf16 planes after the MX4 bytes (gplan.h GT_A) */
        free(c->sb[i]);
        c->sb[i] = (uint16_t *)down(dev + gplan_mxb(C, c->n, cv->lev), (size_t)C * vol(m) * 2);
    }
}
/* the stored input of conv i built on the host from the GPU's tensors (a: GPU's a[], x) */
static uint8_t *hinput(const ref *r, int i, const int n[3], uint8_t *const *a, const uint8_t *x, const uint8_t *mk)
{
    const refcv *c = &r->cv[i];
    int m[3], f[3];
    grid(n, c->lev, m);
    grid(n, c->lev ? c->lev - 1 : 0, f);
    uint8_t *b = malloc(ref_mxbytes(c->ci, vol(m)));
    if (c->src < 0) memcpy(b, x, ref_mxbytes(32, vol(m)));
    else if (c->kind == RK_EA) ref_fold(a[c->src], c->ci / 8, f, b);
    else if (c->kind == RK_DA) {
        uint8_t *u = malloc(ref_mxbytes(c->co, vol(m)));
        ref_unfold(a[i - 1], c->co, m, u);
        if (mk) ref_mzero(u, c->co, vol(m), mk);   /* the up part is zero at masked voxels (NETSPEC 5) */
        ref_concat(u, a[2 * c->l + 1], c->co, vol(m), b);
        free(u);
    } else memcpy(b, a[c->src], ref_mxbytes(c->ci, vol(m)));
    return b;
}

/* one window: the reference R and the GPU net (gnet on Q, same seed) from the same parameters; every stored tensor, the logits, the
   loss and the gradient compared end to end, and every conv, backward-data and weight gradient recomputed by ref.c from the GPU's
   own inputs (local). mix: parameters off their initial values (weights scaled by 1 +- 0.5, gains 1 +- 0.5, biases +- 0.2, residual
   scales +- 1), so that residual convs are live and fp32 sums inexact */
static int parity(const int n[3], int gpu, uint64_t seed, uint64_t step, int mix, double *loss_out, double **g_out, float **logit_out)
{
    const size_t V = vol(n);
    uint8_t *ct = malloc(V), *set = malloc(V), *wt = malloc(V);
    window(n, seed + 11, ct, set, wt);
    ref *R = ref_open(REF_FP4, seed, 0), *Q = ref_open(REF_FP4, seed, 0);
    uint64_t z = seed;
    for (size_t k = 0; k < R->np && mix; k++) {
        const double u = (double)(rng(&z) >> 11) * 0x1p-53 - 0.5;
        R->p[k] = Q->p[k] = k < R->nw ? R->p[k] * (float)(1 + u) : k >= R->soff ? (float)(2 * u) : R->p[k] + (float)(R->p[k] == 1 ? u : 0.4 * u);
    }
    double t = now();
    const double lr = ref_grad(R, ct, set, wt, n, step);
    const double tr = now() - t;
    gnet *g = gnet_open(Q, gpu);
    capt C = {Q, {n[0], n[1], n[2]}, {{0}}, nullptr, {0}};
    g->tap = cap;
    g->tctx = &C;
    t = now();
    const double lg = gnet_grad(g, Q->p, ct, set, wt, n, step);
    const double tg = now() - t;
    uint8_t *x = down(g->x, ref_mxbytes(32, V)), **a = C.t[4];   /* the activations as the forward left them (the backward reuses some) */
    float *lgt = C.lg;
    int bad = memcmp(x, R->x.q, ref_mxbytes(32, V)) != 0;
    double lmax = 0, ldiff = 0;
    size_t lnd = 0;
    for (size_t k = 0; k < REF_K * V; k++) {
        lmax = fmax(lmax, fabs(R->logit[k]));
        ldiff = fmax(ldiff, fabs((double)lgt[k] - R->logit[k]));
        lnd += lgt[k] != R->logit[k];
    }
    printf("  window %dx%dx%d, GPU %d, %s parameters: ref %.2f s, gpu %.2f s (first call)\n", n[0], n[1], n[2], gpu, mix ? "mixed" : "initial", tr, tg);
    printf("  x: %s; loss gpu %.17g ref %.17g (rel %.2e); logits %zu of %zu differ, max |diff| %.3g (max |logit| %.3g)\n",
           bad ? "DIFFERS" : "identical", lg, lr, fabs(lg - lr) / fabs(lr), lnd, (size_t)REF_K * V, ldiff, lmax);
    printf("  conv  ci->co  lev | a: e2e diff  local diff | dL/d(input): e2e diff  local diff | G local rel   gb local rel | dL/dW e2e rel\n");
    size_t tot[4] = {0}, nval[2] = {0};
    double worst[4] = {0}, gwl = 0, gbl = 0;
    int sbad = 0;
    for (int i = 0; i < REF_NCONV; i++) {
        const refcv *c = &Q->cv[i];
        int m[3], f[3];
        grid(n, c->lev, m);
        grid(n, c->lev ? c->lev - 1 : 0, f);
        const size_t Vl = vol(m);
        uint8_t *u = hinput(Q, i, n, a, x, R->mk[c->lev]);
        const uint8_t *msk = R->mk[c->lev];   /* the local references get the mask's zeros as the device's outputs have them */
        const float *W = (const float *)R->weff + c->w, *bias = g->hb + wpack_boff(Q, i);
        /* forward */
        cmpr fe = {0}, fl = {0};
        char fs[64];
        if (i < REF_HEAD) {
            uint8_t *y = malloc(ref_mxbytes(c->co, Vl));
            const int sk = ref_stream(Q, i);   /* the tower's stream: r_kb's residual is m_{k-1}'s bf16 planes; e5b and r_kb write m_k's */
            uint16_t *yb = sk >= 0 ? malloc((size_t)c->co * Vl * 2) : nullptr;
            ref_conv(&(ref_conv_p){u, nullptr, nullptr, W, bias, y, c->ci, c->co, c->rows, 0, c->relu, 0, 0, {m[0], m[1], m[2]},
                                   c->kind == RK_RB ? C.sb[Q->cv[i - 1].src] : nullptr, yb}, 0);
            ref_mzero(y, c->co, Vl, msk);
            fe = cmpmx(a[i], R->a[i].q, c->co, Vl);
            fl = cmpmx(a[i], y, c->co, Vl);
            if (sk >= 0) {   /* bf16: local against ref_conv from the device's own m_{k-1}; end to end against the reference's carried m_k */
                float *lv = malloc((size_t)c->co * Vl * 4);
                for (int k = 0; k < c->co; k++)
                    for (size_t v = 0; v < Vl; v++) lv[v * c->co + k] = msk[v] ? 0.f : bf16_to_f32(yb[(size_t)k * Vl + v]);
                const cmpr sl = cmpbf(C.sb[i], lv, c->co, Vl), se = cmpbf(C.sb[i], R->mb[sk], c->co, Vl);
                printf("  stream m_%d bf16: local %zu of %zu differ (worst rel %.2g), e2e %zu (worst rel %.2g)\n", sk, sl.nd, sl.n, sl.worst, se.nd, se.worst);
                sbad |= sl.nd > 4 + sl.n / 100000 || sl.worst > 0x1p-6;   /* a sum ordered otherwise: one or two bf16 steps, rarely */
                free(lv); free(yb);
            }
            free(y);
            snprintf(fs, sizeof fs, "%7zu %5.3f %4zu %5.3f", fe.nd, fe.worst, fl.nd, fl.worst);
            nval[0] += fe.n;
        } else {
            float *y = malloc(REF_K * V * 4);
            ref_conv(&(ref_conv_p){u, nullptr, nullptr, W, bias, y, c->ci, c->co, c->rows, 0, c->relu, REF_K, 0, {m[0], m[1], m[2]}}, 0);
            double d = 0;
            for (size_t k = 0; k < REF_K * V; k++) d = fmax(d, fabs((double)lgt[k] - (msk[k % V] ? 0 : y[k])));
            free(y);
            snprintf(fs, sizeof fs, "logits local max|diff| %.2g", d);
        }
        tot[0] += fe.nd; tot[1] += fl.nd; worst[0] = fmax(worst[0], fe.worst); worst[1] = fmax(worst[1], fl.worst);
        /* backward-data */
        const uint8_t *gy = i == REF_HEAD ? C.t[3][0] : C.t[0][i];
        cmpr be = {0}, bl = {0};
        if (i) {
            const uint8_t *res = c->kind == RK_RA ? C.t[0][i + 1] : nullptr, *got = c->kind == RK_DA ? C.t[1][c->l] : c->kind == RK_EA ? C.t[2][c->l] : C.t[0][i - 1];
            const uint8_t *want = c->kind == RK_DA ? R->gc[c->l].q : c->kind == RK_EA ? R->gf[c->l].q : R->ga[i - 1].q;
            uint8_t *tmp = nullptr;
            if (c->kind == RK_EA) {   /* the folded skip half of gc[l - 1] */
                const int w = c->ci / 8;
                uint8_t *h0 = malloc(ref_mxbytes(w, vol(f))), *h1 = malloc(ref_mxbytes(w, vol(f)));
                ref_split(C.t[1][c->l - 1], w, vol(f), h0, h1);
                res = tmp = malloc(ref_mxbytes(c->ci, Vl));
                ref_fold(h1, w, f, tmp);
                free(h0); free(h1);
            }
            uint8_t *y = malloc(ref_mxbytes(c->ci, Vl));
            ref_conv(&(ref_conv_p){gy, res, u, W, nullptr, y, c->ci, c->co, c->rows, 1, 0, 0, mx_seed(Q->run, step, i, 1), {m[0], m[1], m[2]}}, 0);
            ref_mzero(y, c->ci, Vl, msk);
            be = cmpmx(got, want, c->ci, Vl);
            bl = cmpmx(got, y, c->ci, Vl);
            free(y); free(tmp);
            tot[2] += be.nd; tot[3] += bl.nd; worst[2] = fmax(worst[2], be.worst); worst[3] = fmax(worst[3], bl.worst);
            nval[1] += be.n;
        }
        /* weight gradient */
        const size_t ng = 27 * (size_t)c->ci * c->co;
        float *G = malloc(ng * 4);
        double gb[1280], gbd[1280], Gd = 0, Gs = 0, bd = 0, bs = 0;
        ref_wgrad(gy, c->co, u, c->ci, c->relu, m, mx_seed(Q->run, step, i, 2), G, gb, 0);
        const float *hg = g->hG + c->wo;
        for (size_t k = 0; k < ng; k++) Gd = fmax(Gd, fabs((double)hg[k] - G[k])), Gs = fmax(Gs, fabs((double)G[k]));
        memcpy(gbd, g->hgb + wpack_boff(Q, i), c->co * 8);
        for (int k = 0; k < c->co; k++) bd = fmax(bd, fabs(gbd[k] - gb[k])), bs = fmax(bs, fabs(gb[k]));
        free(G);
        const double ge = relerr(Q->g + c->w, R->g + c->w, (size_t)c->rows * 27 * c->ci);
        gwl = fmax(gwl, Gs > 0 ? Gd / Gs : Gd); gbl = fmax(gbl, bs > 0 ? bd / bs : bd);
        printf("  %4d %4d->%-4d %d | %s | %7zu %5.3f %4zu %5.3f | %.2e     %.2e | %.2e\n", i, c->ci, c->co, c->lev, fs, be.nd, be.worst, bl.nd, bl.worst,
               Gs > 0 ? Gd / Gs : Gd, bs > 0 ? bd / bs : bd, ge);
        free(u);
    }
    const double gall = relerr(Q->g, R->g, Q->np);
    size_t gzd = 0;   /* fp32 loss on the device: a gradient value on an SR boundary may round the other way */
    for (size_t i = 0; i < ref_mxbytes(32, V); i++) gzd += C.t[3][0][i] != R->gz.q[i];
    const int gzs = gzd <= 4 + V / 10000;
    /* the scale of an end-to-end difference: the reference against itself with the SR draws of the next step */
    double *g0 = malloc(R->np * 8);
    memcpy(g0, R->g, R->np * 8);
    ref_grad(R, ct, set, wt, n, step + 1);
    const double noise = relerr(R->g, g0, R->np);
    free(g0);
    printf("  totals: activations %zu values, e2e %zu differ (worst %.3f of the block amax), local %zu (worst %.3f); gradients %zu values, e2e %zu (%.3f), "
           "local %zu (%.3f); G local max rel %.2e, gb %.2e; dL/dP e2e rel %.2e (the reference's own SR noise: %.2e); gz %zu bytes differ%s\n",
           nval[0], tot[0], worst[0], tot[1], worst[1], nval[1], tot[2], worst[2], tot[3], worst[3], gwl, gbl, gall, noise,
           gzd, gzs ? "" : " (TOO MANY)");
    /* local parity: rare one-step moves of a sum the tensor cores order differently (NETSPEC, conv.cu); fp32 G within summation error.
       End to end, such a move changes the SR rounding of everything downstream in the backward: the gradient may then differ from the
       reference's by no more than two draws of the reference's own SR differ */
    bad |= tot[1] > 4 + nval[0] / 100000 || worst[1] > 0.34 || tot[3] > 4 + nval[1] / 100000 || worst[3] > 0.34 || gwl > 1e-5 || gbl > 1e-6;   /* gb: fp32 sums per 64 x (measured up to 7.8e-9) */
    bad |= fabs(lg - lr) > 1e-7 * fabs(lr) || gall > noise || !gzs || R->bad || Q->bad || sbad;
    *loss_out = lg;
    *g_out = malloc(Q->np * 8);
    memcpy(*g_out, Q->g, Q->np * 8);
    *logit_out = lgt;
    for (int k = 0; k < 5; k++) for (int i = 0; i < REF_HEAD; i++) free(C.t[k][i]);
    for (int i = 0; i < REF_HEAD; i++) free(C.sb[i]);
    free(x); free(ct); free(set); free(wt);
    gnet_close(g);
    ref_close(R); ref_close(Q);
    return bad;
}
static int test_gparity(void)
{
    GPU_TEST_DEV(dev);
    const int na[3] = {64, 32, 96}, nb[3] = {32, 96, 64};
    double l1, l0, lb, *g1, *g0, *gb;
    float *z1, *z0, *zb;
    int bad = parity(na, dev, 5, 3, 0, &l1, &g1, &z1);
    bad |= parity(nb, dev, 77, 0, 0, &lb, &gb, &zb);
    free(gb); free(zb);
    bad |= parity(nb, dev, 78, 2, 1, &lb, &gb, &zb);
    /* the same step on GPU 0 (no tap: the call as in training): identical bits */
    ref *Q = ref_open(REF_FP4, 5, 0);
    const size_t V = vol(na);
    uint8_t *ct = malloc(V), *set = malloc(V), *wt = malloc(V);
    window(na, 5 + 11, ct, set, wt);
    gnet *g = gnet_open(Q, 0);
    z0 = malloc(REF_K * V * 4);
    lgc L = {z0, REF_K * V * 4};   /* the only tap: the logits */
    g->tap = lgtap;
    g->tctx = &L;
    l0 = gnet_grad(g, Q->p, ct, set, wt, na, 3);
    g0 = Q->g;
    const int same = fabs(l0 - l1) <= 1e-12 * l1 && !memcmp(z0, z1, REF_K * V * 4) && !memcmp(g0, g1, Q->np * 8);   /* the loss: atomics */
    printf("  GPU 0 against GPU %d (%dx%dx%d): loss, logits and dL/dP %s\n", dev, na[0], na[1], na[2], same ? "bit-identical" : "DIFFER");
    gnet_close(g);
    ref_close(Q);
    free(ct); free(set); free(wt); free(z0); free(z1); free(zb); free(g1); free(gb);
    return bad || !same;
}
ULTRA_TEST(gparity);

/* net.c on the GPU: save, load into a net of another seed, and both continue alike (the loss of the next step to the bit: the same
   masters give the same packed weights; the step after it within 3e-5 of max |p|, measured 3.3e-6: the device optimiser sums by
   atomics and Newton-Schulz amplifies the order of the sums); planes of
   each voxel sum to 255; an all-zero crop gives zero; the GPU's first loss agrees with the CPU net's */
static int ckdiff(const char *what, const ckpt *a, const ckpt *b, double tol);
static int test_gnet(void)
{
    GPU_TEST_DEV(dev);
    const int s[3] = {64, 32, 32};
    enum { V = 64 * 32 * 32 };
    static uint8_t ct[V], set[V], wt[V], pa[3 * V];
    window(s, 3, ct, set, wt);
    net *a = net_open(dev, 7);
    const double l0 = net_grad(a, ct, set, wt, s, 0);
    net_apply(a);
    ckpt *c = ckpt_new();
    net_save(a, c);
    const double la = net_grad(a, ct, set, wt, s, 1);
    net_apply(a);
    ckpt *ca = ckpt_new();
    net_save(a, ca);
    net_infer(a, ct, s, pa);
    net_close(a);
    net *b = net_open(dev, 99);
    net_load(b, c);
    const double lb = net_grad(b, ct, set, wt, s, 1);
    net_apply(b);
    ckpt *cb = ckpt_new();
    net_save(b, cb);
    int bad = la != lb || ca->nt != cb->nt || ckdiff("continued / loaded and continued", ca, cb, 3e-5);
    int sum = 0;
    for (size_t v = 0; v < V; v++) { const int t = pa[v] + pa[V + v] + pa[2 * V + v]; sum += ct[v] ? t < 253 || t > 257 : t != 0; }   /* masked voxels: 0 */
    memset(ct, 0, V);
    memset(pa, 1, sizeof pa);
    net_infer(b, ct, s, pa);
    for (size_t i = 0; i < 3 * V; i++) bad |= pa[i] != 0;
    net_close(b);
    window(s, 3, ct, set, wt);
    net *r = net_open(-1, 7);
    const double lr = net_grad(r, ct, set, wt, s, 0);
    net_close(r);
    printf("  GPU net: loss %.6f (CPU net %.6f, rel %.1e) then %.6f; save / load / continue %s; %d voxels whose planes do not sum to 255 +- 2 (0 in the mask)\n", l0, lr,
           fabs(l0 - lr) / lr, la, bad ? "DIFFER" : "alike", sum);
    ckpt_free(c); ckpt_free(ca); ckpt_free(cb);
    return bad || sum || fabs(l0 - lr) > 1e-3 * lr;
}
ULTRA_TEST(gnet);


/* N steps of net.c on the GPU against N steps of the CPU net (same seed, same windows); then the checkpoints interchanged: the
   CPU's loaded into a GPU net and the GPU's into a CPU net and a GPU net, one more step each. Measured tolerances (2026-12-01):
   one step from the same state: the loss within 1e-7 relative (setloss is fp32, measured 6e-9), p and ema within 3e-5 of max |p| (measured
   3.8e-6: the device optimiser's fp16 Newton-Schulz products, about 1e-3 of the update, and its atomics; a lost momentum or row
   EMA would show as 1e-3). Later steps of two nets part: a master that rounds to another e2m1 code, or a backward-data sum that
   rounds one step differently (gparity), changes what the SR roundings downstream do, the gradients differ by about the SR noise
   (gfull's twin) and the trajectories separate: there only the loss is held, within 5 % (measured 1e-4, 6e-3).
   The interchange from the GPU's checkpoint G is a first step from one state, but G changes from run to run (the GPU's atomics),
   and about 1 run in 50 inside a full suite G holds a value within fp32 summation-order noise of an SR or e2m1 boundary: the CPU
   and GPU sums round it apart and the step parts by the full twin distance (9.8e-4; gpuopt-2's analysis, 3 sightings in suites,
   0 in 150 runs alone). So that check takes a second draw (another window and step, the same G) when the first fails and passes
   if either is within 3e-5: a boundary flip fails both at about p^2, a real fault (a lost momentum or row EMA, ~1e-3) fails both,
   which the test shows with the CPU net's optimiser state dropped after the load */
static double one(net *m, const int s[3], uint64_t k)
{
    const size_t V = vol(s);
    uint8_t *ct = malloc(V), *set = malloc(V), *wt = malloc(V);
    window(s, 100 + k, ct, set, wt);
    const double l = net_grad(m, ct, set, wt, s, k);
    net_apply(m);
    free(ct); free(set); free(wt);
    return l;
}
static ckpt *snap(const net *m) { ckpt *c = ckpt_new(); net_save(m, c); return c; }
/* checkpoints a, b: values of p, ema, opt that differ; the worst |diff| of p and ema over max |p| (fails above tol) */
static int ckdiff(const char *what, const ckpt *a, const ckpt *b, double tol)
{
    size_t nd[3] = {0};
    double d = 0, m = 0;
    const char *nm[3] = {"p", "ema", "opt"};
    for (int k = 0; k < 3; k++) {
        const ckpt_t *x = ckpt_get(a, nm[k]), *y = ckpt_get(b, nm[k]);
        for (size_t i = 0; i < x->n; i++) {
            nd[k] += memcmp(&x->d[i], &y->d[i], 4) != 0;
            if (k < 2) d = fmax(d, fabs((double)x->d[i] - y->d[i])), m = fmax(m, fabs((double)x->d[i]));
        }
    }
    printf("  %s: p %zu, ema %zu, optimiser state %zu values differ; worst |diff| %.2e of max |p|\n", what, nd[0], nd[1], nd[2], d / m);
    return !fp_le(d, tol * m);
}
/* the interchange from the GPU's checkpoint G: a CPU net and a GPU net loaded from it, one step on window and step k each (the GPU
   net is the thread's only one while it lives); drop: the CPU net's optimiser state is dropped after the load. 1: p or ema beyond
   3e-5 of max |p| apart, or the loss beyond 1e-7 */
static int xstep(int dev, const ckpt *G, const int s[3], uint64_t k, int drop, const char *tag)
{
    net *cg = net_open(-1, 99), *gg = net_open(dev, 98);
    net_load(cg, G);
    net_load(gg, G);
    if (drop) net_opt(cg, 2);   /* a fresh optimiser of net_open's kind: momentum and row statistics gone */
    const double l1 = one(cg, s, k), l3 = one(gg, s, k);
    ckpt *b = snap(cg), *f = snap(gg);
    char what[192];
    snprintf(what, sizeof what, "%s, window %d: CPU net from the GPU's checkpoint / GPU net from it (loss %.9f / %.9f)", tag, (int)k, l1, l3);
    const int bad = ckdiff(what, b, f, 3e-5) || fabs(l1 - l3) > 1e-7 * l3;
    ckpt_free(b); ckpt_free(f);
    net_close(cg); net_close(gg);
    return bad;
}
static int test_gsteps(void)
{
    GPU_TEST_DEV(dev);
    enum { N = 3 };
    const int s[3] = {32, 64, 32};
    net *g = net_open(dev, 7), *c = net_open(-1, 7);
    int bad = 0;
    for (int k = 0; k < N; k++) {
        const double lg = one(g, s, k), lc = one(c, s, k);
        ckpt *a = snap(g), *b = snap(c);
        char what[64];
        snprintf(what, sizeof what, "step %d GPU / CPU (loss %.6f, rel %.1e)", k, lg, fabs(lg - lc) / lc);
        bad |= ckdiff(what, a, b, k ? 1 : 3e-5) || fabs(lg - lc) > (k ? 5e-2 : 1e-7) * lc;
        ckpt_free(a); ckpt_free(b);
    }
    ckpt *G = snap(g), *C = snap(c);
    net_close(g);   /* one GPU net per thread (the arena of gpu.h) */
    net *gc = net_open(dev, 99);
    net_load(gc, C);
    const double l0 = one(c, s, N), l2 = one(gc, s, N);
    ckpt *a = snap(c), *e = snap(gc);
    net_close(gc);
    printf("  step %d after the interchange: loss CPU %.9f, GPU from the CPU's checkpoint %.9f\n", N, l0, l2);
    bad |= ckdiff("GPU net from the CPU's checkpoint / CPU net", e, a, 3e-5) || fabs(l2 - l0) > 1e-7 * l0;
    int x = xstep(dev, G, s, N, 0, "first draw");
    if (x) {
        printf("  the first draw is off: a second draw from the same checkpoint\n");
        x = xstep(dev, G, s, N + 1, 0, "second draw");
    }
    bad |= x;
    /* the fault the retry must not hide: both draws fail */
    const int d1 = xstep(dev, G, s, N, 1, "optimiser state dropped"), d2 = xstep(dev, G, s, N + 1, 1, "optimiser state dropped");
    printf("  a dropped optimiser state: %s\n", d1 && d2 ? "caught by both draws" : "MISSED");
    bad |= !(d1 && d2);
    ckpt_free(G); ckpt_free(C); ckpt_free(a); ckpt_free(e);
    net_close(c);
    return bad;
}
ULTRA_TEST(gsteps);

/* ---------------- gfull: the device path against the host path of the same GPU net ----------------
   Host path: wpack.c, r->g through wpack_grad, opt.c. Device path: gnet_opt (gpack.h, gopt.h). Same seed, windows and SR draws, each
   optimiser kind, N steps; after each step |p_dev - p_host| / |p_host - p_0|. The first step sees the same weights and the same
   gradient up to fp32 sums, so it must agree closely. Later steps need not: one master that rounds to another e2m1 code changes
   the SR draws' effect downstream (gsteps), so the yardstick there is the host path against itself with other SR draws (twin). */
static float *href;   /* the host run's parameters after each step */
static void fsteps(int gpu, int kind, int mode, int nst, const int s[3], float *p0, double *err, double *loss)   /* mode 0 host, 1 host twin, 2 device */
{
    ref *r = ref_open(REF_FP4, 7, 0);
    const size_t np = r->np, V = vol(s);
    gnet *g = gnet_open(r, gpu);
    opt_seg seg[REF_NCONV + 1];
    opt *o = mode < 2 ? opt_open(kind, seg, ref_segs(r, seg), np, 1) : nullptr;
    float *ema = malloc(np * 4), *gf = malloc(np * 4);
    uint8_t *ct = malloc(V), *set = malloc(V), *wt = malloc(V);
    memcpy(ema, r->p, np * 4);
    memcpy(p0, r->p, np * 4);
    if (mode == 2) gnet_opt(g, kind, r->p, ema);
    for (int k = 0; k < nst; k++) {
        window(s, 100 + (uint64_t)k, ct, set, wt);
        loss[k] = gnet_grad(g, mode == 2 ? nullptr : r->p, ct, set, wt, s, (uint64_t)k + (mode == 1 ? 1000 : 0));
        if (mode == 2) {
            gnet_apply(g);
            gnet_down(g, r->p, ema);
        } else {
            for (size_t i = 0; i < np; i++) gf[i] = (float)r->g[i];
            opt_step(o, r->p, gf, ema);
        }
        float *h = href + (size_t)k * np;
        double d = 0, m = 0;
        if (!mode) memcpy(h, r->p, np * 4);
        for (size_t i = 0; i < np; i++) d += ((double)r->p[i] - h[i]) * ((double)r->p[i] - h[i]), m += ((double)h[i] - p0[i]) * ((double)h[i] - p0[i]);
        err[k] = sqrt(d / m);
    }
    free(ema); free(gf); free(ct); free(set); free(wt);
    opt_close(o);
    gnet_close(g);
    ref_close(r);
}
static int test_gfull(void)
{
    GPU_TEST_DEV(dev);
    enum { N = 3 };
    const int s[3] = {32, 64, 32};
    ref *r = ref_open(REF_FP4, 7, 0);
    const size_t np = r->np;
    ref_close(r);
    href = malloc(N * np * 4);
    float *p0 = malloc(np * 4);
    int bad = 0;
    for (int kind = 0; kind < 3; kind++) {
        double e[3][N], l[3][N];
        for (int mode = 0; mode < 3; mode++) fsteps(dev, kind, mode, N, s, p0, e[mode], l[mode]);
        printf("  kind %d:", kind);
        for (int k = 0; k < N; k++) {
            printf(" step %d loss %.6f / %.6f, device %.1e (twin %.1e)%s", k, l[0][k], l[2][k], e[2][k], e[1][k], k + 1 < N ? ";" : "\n");
            bad |= !(e[2][k] <= (k ? fmax(2e-3, 1.5 * e[1][k]) : 2e-3)) || (!k && fabs(l[2][k] - l[0][k]) > 1e-6 * fabs(l[0][k]));
        }
    }
    free(href); free(p0);
    return bad;
}
ULTRA_TEST(gfull);

/* ---------------- goverfit: training on one planted synthetic window, the smoke test that the device trains ----------------
   A sheet of material (bright, Gaussian profile) tilted through the window over air; in its core (|d| < 4) ink on a checkerboard of
   16-voxel squares in (x, y), 30 grey levels brighter. Targets: void beyond |d| > 10, ink / papyrus in the core, {papyrus, ink}
   between; weight 255, 0 in a zero (mask) corner. */
static void planted(const int n[3], uint8_t *ct, uint8_t *set, uint8_t *wt)
{
    uint64_t s = 1;
    for (int z = 0; z < n[0]; z++)
        for (int y = 0; y < n[1]; y++)
            for (int x = 0; x < n[2]; x++) {
                const size_t v = ((size_t)z * n[1] + y) * n[2] + x;
                const double d = z - n[0] * 0.5 - 0.25 * (y - n[1] * 0.5), ad = fabs(d);
                const int ink = ad < 4 && ((x / 16 + y / 16) & 1);
                const int c = (int)(40 + 150 * exp(-d * d / 30) + (double)(rng(&s) % 30)) + 30 * ink;
                const int mask = z < 4 && y < 8 && x < 8;
                ct[v] = mask ? 0 : (uint8_t)(c > 255 ? 255 : c);
                set[v] = mask ? 7 : ad > 10 ? 1 : ad < 4 ? (ink ? 4 : 2) : 6;
                wt[v] = mask ? 0 : 255;
            }
}
/* steps of net.c on the GPU; the loss every `every` steps; returns the last loss over the first */
static double overfit(int gpu, int side, int steps, int every)
{
    const int n[3] = {side, side, side};
    const size_t V = vol(n);
    uint8_t *ct = malloc(V), *set = malloc(V), *wt = malloc(V);
    planted(n, ct, set, wt);
    net *m = net_open(gpu, 1);
    double l0 = 0, l = 0;
    const double t0 = now();
    for (int s = 0; s < steps; s++) {
        l = net_grad(m, ct, set, wt, n, (uint64_t)s);
        net_apply(m);
        if (!s) l0 = l;
        if (s % every == 0 || s + 1 == steps) printf("  step %4d loss %.6f  %.1f s\n", s, l, now() - t0), fflush(stdout);
    }
    net_close(m);
    free(ct); free(set); free(wt);
    return l / l0;
}
/* the same on the gnet with optimiser kind and a trace per step: the controllers (kind 2), the gains and residual scales, the size of
   the logits, the update: where a loss spike comes from */
static void overfit_trace(int gpu, int side, int steps, int kind, double lr)
{
    const int n[3] = {side, side, side};
    const size_t V = vol(n);
    uint8_t *ct = malloc(V), *set = malloc(V), *wt = malloc(V);
    planted(n, ct, set, wt);
    ref *r = ref_open(REF_FP4, 1, 0);
    const size_t no = r->np - r->nw;
    float *ema = malloc(r->np * 4), *q = malloc(no * 4), *q0 = malloc(no * 4), *lg = malloc(REF_K * V * 4), *W = malloc(r->nw * 4), *W0 = malloc(r->nw * 4);
    memcpy(ema, r->p, r->np * 4);
    memcpy(q0, r->p + r->nw, no * 4);
    memcpy(W0, r->p, r->nw * 4);
    gnet *g = gnet_open(r, gpu);
    gnet_opt(g, kind, r->p, ema);
    gopt_lr(g->go, lr);
    lgc L = {lg, REF_K * V * 4};
    g->tap = lgtap;
    g->tctx = &L;
    printf("# step loss eta/eta0 kappa cool | logit rms max | gain mean min max | bias rms | s rms max | weights: rel step, rel distance from init (all, e5a, u4)\n");
    for (int s = 0; s < steps; s++) {
        const double l = gnet_grad(g, nullptr, ct, set, wt, n, (uint64_t)s);
        gnet_apply(g);
        double eta, kap, cool, l2 = 0, lm = 0, gm = 0, glo = 1e30, ghi = -1e30, b2 = 0, s2 = 0, sm = 0, d2 = 0, w2 = 0, dd[3] = {0}, ww[3] = {0};
        gopt_ctl(g->go, &eta, &kap, &cool);
        for (size_t i = 0; i < REF_K * V; i++) l2 += (double)lg[i] * lg[i], lm = fmax(lm, fabs(lg[i]));
        gpu_down(q, g->dP + r->nw, no * 4);
        size_t ng = 0, nb = 0;
        for (int i = 0; i < REF_NCONV; i++)
            for (int k = 0; k < r->cv[i].rows; k++) {
                const double gg = q[r->cv[i].g - r->nw + k], bb = q[r->cv[i].b - r->nw + k];
                gm += gg; glo = fmin(glo, gg); ghi = fmax(ghi, gg); ng++;
                b2 += bb * bb; nb++;
            }
        for (int k = 0; k < 8; k++) s2 += (double)q[r->soff - r->nw + k] * q[r->soff - r->nw + k], sm = fmax(sm, fabs(q[r->soff - r->nw + k]));
        float *Wp = malloc(r->nw * 4);
        gpu_down(Wp, g->dP, r->nw * 4);
        for (int i = 0; i < REF_NCONV; i++) {
            const refcv *c = &r->cv[i];
            const int which = i == 10 ? 1 : i == 28 ? 2 : 0;   /* e5a, u_4 */
            for (size_t j = c->w, e = c->w + (size_t)c->co * 27 * c->ci; j < e; j++) {
                const double a = (double)Wp[j] - W0[j], b = (double)Wp[j] - (s ? W[j] : W0[j]);
                dd[0] += a * a; ww[0] += (double)W0[j] * W0[j]; d2 += b * b;
                if (which) dd[which] += a * a, ww[which] += (double)W0[j] * W0[j];
            }
        }
        w2 = ww[0];
        memcpy(W, Wp, r->nw * 4);
        free(Wp);
        printf("%4d %.6f %.4f %.3f %.3g | %.3f %.2f | %.4f %.4f %.4f | %.4f | %.4f %.4f | %.4f %.3f %.3f %.3f\n", s, l, eta, kap, cool, sqrt(l2 / (REF_K * V)), lm, gm / ng, glo, ghi,
               sqrt(b2 / nb), sqrt(s2 / 8), sm, sqrt(d2 / w2), sqrt(dd[0] / ww[0]), sqrt(dd[1] / ww[1]), sqrt(dd[2] / ww[2]));
        fflush(stdout);
    }
    gnet_close(g);
    ref_close(r);
    free(ema); free(q); free(q0); free(lg); free(W); free(W0); free(ct); free(set); free(wt);
}
static int test_goverfit(void)
{
    GPU_TEST_DEV(dev);
    /* 24 steps: with the matrices' relative step and signal ratio (opt.c: 0.1 % of a row per step at the default rate, times q, which
       warms up over about 45 steps) the loss is at 0.255 of the first after 24 steps (0.07 after 48, 0.016 after 100) */
    const double q = overfit(dev, 64, 24, 8);
    printf("  64^3 planted window, 24 steps: loss down to %.3f of the first\n", q);
    return !fp_lt(q, 0.35);
}
ULTRA_TEST(goverfit);
static int goverfit(int argc, char **argv)
{
    int dev = gpu_test_dev(), side = 128, steps = 300, kind = -1;
    double lr = 1e-3;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 < argc && !strcmp(argv[i], "--gpu")) dev = atoi(argv[i + 1]);
        else if (i + 1 < argc && !strcmp(argv[i], "--n")) side = atoi(argv[i + 1]);
        else if (i + 1 < argc && !strcmp(argv[i], "--steps")) steps = atoi(argv[i + 1]);
        else if (i + 1 < argc && !strcmp(argv[i], "--trace")) kind = atoi(argv[i + 1]);
        else if (i + 1 < argc && !strcmp(argv[i], "--lr")) lr = atof(argv[i + 1]);
        else { fprintf(stderr, "usage: ultra goverfit [--gpu G] [--n SIDE] [--steps N] [--trace KIND [--lr LR]]\n"); return 2; }
    }
    if (kind >= 0) overfit_trace(dev, side, steps, kind, lr);
    else printf("loss down to %.4f of the first\n", overfit(dev, side, steps, 10));
    return 0;
}
ULTRA_CMD(goverfit, goverfit, "GPU net (net.c, its optimiser) trained on one planted synthetic window, loss curve: goverfit [--gpu G] [--n SIDE] [--steps N]; "
          "--trace KIND [--lr LR]: optimiser KIND with a per-step trace of its controllers, the gains, the logits and the weights' movement");

/* ---------------- gbench: optimiser kinds, step time and its split, device memory per window; inference per 288^3 ---------------- */
#include <sys/resource.h>
static const char *GN[NG_N] = {"elem", "conv fwd", "loss", "wgrad prep", "wgrad mm", "conv bwd-data", "upload", "download", "standardise + pack", "gradient through it"};
static int gbench(int argc, char **argv)
{
    int dev = gpu_test_dev(), host = 0;
    double mask = 0;   /* --mask F: the first F of the window's z planes are mask (ct = 0), for the timing of the skip (NETSPEC 5) */
    const char *mfile = nullptr;   /* --maskfile FILE: a real window's mask (ultra maskstat --dump), a bit per voxel; only that size is timed */
    uint8_t *mbits = nullptr;
    int mside = 0;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 < argc && !strcmp(argv[i], "--gpu")) dev = atoi(argv[i + 1]);
        else if (i + 1 < argc && !strcmp(argv[i], "--host")) host = atoi(argv[i + 1]);
        else if (i + 1 < argc && !strcmp(argv[i], "--mask")) mask = atof(argv[i + 1]);
        else if (i + 1 < argc && !strcmp(argv[i], "--maskfile")) mfile = argv[i + 1];
        else { fprintf(stderr, "usage: ultra gbench [--gpu G] [--host 1] [--mask F | --maskfile FILE]\n"); return 2; }
    }
    if (mfile) {
        FILE *fp = fopen(mfile, "rb");
        if (!fp) { fprintf(stderr, "gbench: cannot read %s\n", mfile); return 1; }
        fseek(fp, 0, SEEK_END);
        const long nb = ftell(fp);
        rewind(fp);
        while ((long)mside * mside * mside / 8 < nb) mside += 32;
        mbits = malloc((size_t)nb);
        if ((long)mside * mside * mside / 8 != nb || fread(mbits, 1, (size_t)nb, fp) != (size_t)nb) { fprintf(stderr, "gbench: %s is not the mask of a cubic window\n", mfile); return 1; }
        fclose(fp);
    }
    ref *r = ref_open(REF_FP4, 1, 0);
    opt_seg seg[REF_NCONV + 1];
    const int nseg = ref_segs(r, seg);
    float *P = malloc(r->np * 4), *ema = malloc(r->np * 4), *gf = malloc(r->np * 4);
    uint64_t z = 3;
    for (size_t i = 0; i < r->np; i++) gf[i] = (float)((double)(rng(&z) >> 11) * 0x1p-53 - 0.5) * 1e-3f;
    printf("optimiser step on %zu parameters (mean of 3 after one), host, %d threads:", r->np, r->threads);
    for (int kind = 0; kind < 3; kind++) {
        opt *o = opt_open(kind, seg, nseg, r->np, 1);
        memcpy(P, r->p, r->np * 4);
        memcpy(ema, r->p, r->np * 4);
        double t = 0;
        for (int s = 0; s < 4; s++) {
            const double t0 = now();
            opt_step(o, P, gf, ema);
            if (s) t += (now() - t0) / 3;
        }
        printf(" kind %d %.0f ms%s", kind, 1e3 * t, kind < 2 ? "," : "\n");
        opt_close(o);
    }
    size_t f0, tot, f1;
    GPU_CK(cudaSetDevice(dev));
    {
        float *d;
        GPU_CK(cudaMalloc((void **)&d, r->np * 12));
        printf("optimiser step on the device (GPU %d):", dev);
        for (int kind = 0; kind < 3; kind++) {
            gopt *o = gopt_open(kind, seg, nseg, r->np);
            gpu_up(d, r->p, r->np * 4);
            gpu_up(d + r->np, r->p, r->np * 4);
            double t = 0;
            for (int s = 0; s < 4; s++) {
                gpu_up(d + 2 * r->np, gf, r->np * 4);
                gpu_sync();
                const double t0 = now();
                gopt_step(o, d, d + 2 * r->np, d + r->np);
                gpu_sync();
                if (s) t += (now() - t0) / 3;
            }
            printf(" kind %d %.1f ms (state %.2f GB)%s", kind, 1e3 * t, gopt_bytes(kind, OM_QUINTIC, seg, nseg, r->np) * 1e-9, kind < 2 ? "," : "\n");
            gopt_close(o);
        }
        GPU_CK(cudaFree(d));
    }
    opt *o = host ? opt_open(2, seg, nseg, r->np, 1) : nullptr;   /* net.c's kind */
    memcpy(ema, r->p, r->np * 4);
    GPU_CK(cudaMemGetInfo(&f0, &tot));
    gnet *g = gnet_open(r, dev);
    const size_t ob = host ? 0 : gnet_obytes(r, 2, OM_QUINTIC);
    if (!host) gnet_opt(g, 2, r->p, ema);
    int sz[4] = {128, 192, 256}, ns = 3, big = 256;
    while (gnet_bytes(r, (const int[3]){big + 32, big + 32, big + 32}, 1, 0) + ob + ((size_t)400 << 20) < f0) big += 32;
    if (big > 256) sz[ns++] = big;
    if (mfile) { sz[0] = mside; ns = 1; }
    printf("GPU %d: %.2f of %.2f GB free with this process's context; training steps with optimiser kind 2 (net.c's), %s\n", dev, f0 * 1e-9, tot * 1e-9,
           host ? "the host path (wpack.c, opt.c)" : "masters, gradient and optimiser on the device");
    for (int k = 0; k < ns; k++) {
        const int n[3] = {sz[k], sz[k], sz[k]};
        const size_t V = vol(n);
        uint8_t *ct = malloc(V), *set = malloc(V), *wt = malloc(V);
        window(n, 9, ct, set, wt);
        size_t nz = 0;
        for (size_t v = 0; v < V; v++) {
            if (mbits) ct[v] = mbits[v >> 3] >> (v & 7) & 1 ? 0 : ct[v] ? ct[v] : 1;   /* exactly the file's mask */
            else if (mask < 0) ct[v] = ct[v] ? ct[v] : 1;   /* --mask -1: no mask at all */
            else if (v < (size_t)(mask * n[0]) * n[1] * n[2]) ct[v] = 0;
            nz += !ct[v];
        }
        printf("\nwindow %d^3: %.1f %% of the voxels are mask (ct == 0)", sz[k], 100.0 * nz / V);
        double ms[NG_N] = {0}, hs[NH_N] = {0}, tg = 0, ta = 0;
        enum { REP = 3 };
        for (int s = 0; s <= REP; s++) {
            const double t0 = now();
            gnet_grad(g, host ? r->p : nullptr, ct, set, wt, n, (uint64_t)s);
            const double t1 = now();
            if (host) {
                for (size_t i = 0; i < r->np; i++) gf[i] = (float)r->g[i];
                opt_step(o, r->p, gf, ema);
            } else {
                gnet_apply(g);
                gpu_sync();
            }
            if (!s) continue;   /* the first call sizes the arena */
            tg += (t1 - t0) / REP, ta += (now() - t1) / REP;
            for (int c = 0; c < NG_N; c++) ms[c] += g->ms[c] / REP;
            for (int c = 0; c < NH_N; c++) hs[c] += g->hs[c] / REP;
        }
        GPU_CK(cudaMemGetInfo(&f1, &tot));
        double gs = 0;
        for (int c = 0; c < NG_N; c++) gs += ms[c];
        printf("\ntraining step %d^3 (%.1f Mvox): %.3f s = net_grad %.3f s + optimiser %.3f s; %.2f Mvox/s\n", sz[k], V * 1e-6, tg + ta, tg, ta, V / (tg + ta) * 1e-6);
        printf("  device: arena %.2f GB (layout %.2f GB, %.0f bytes/voxel) + masters, gradient and optimiser %.2f GB; the process holds %.2f GB of the card\n",
               g->cap * 1e-9, g->used * 1e-9, (double)g->used / V, ob * 1e-9, (f0 - f1) * 1e-9);
        printf("  GPU %.0f ms:", gs);
        for (int c = 0; c < NG_N; c++) if (ms[c] > 0.05) printf(" %s %.1f,", GN[c], ms[c]);
        printf(" net_grad's wall time beyond it %.0f ms", 1e3 * tg - gs - hs[NH_PACK]);
        if (host) printf("; host: standardise + pack %.0f ms, gradient through the standardisation %.0f ms busy (overlapped with the GPU's backward)", hs[NH_PACK], hs[NH_WSB]);
        printf("\n");
        free(ct); free(set); free(wt);
    }
    const int n[3] = {288, 288, 288};
    const size_t V = vol(n);
    uint8_t *ct = malloc(V), *set = malloc(V), *wt = malloc(V), *prob = malloc(3 * V);
    window(n, 9, ct, set, wt);
    gnet_stale(g);
    double t = now();
    gnet_infer(g, host ? ema : nullptr, ct, n, prob);
    const double tp = now() - t, pk = host ? g->hs[NH_PACK] : g->ms[NG_PACK];
    double ms[NG_N] = {0}, ti = 0;
    for (int s = 0; s < 3; s++) {
        t = now();
        gnet_infer(g, host ? ema : nullptr, ct, n, prob);
        ti += (now() - t) / 3;
        for (int c = 0; c < NG_N; c++) ms[c] += g->ms[c] / 3;
    }
    printf("\ninference 288^3: %.3f s per window with the packed weights reused (the first %.3f s, of it %.0f ms standardise + pack); layout %.2f GB\n  GPU:",
           ti, tp, pk, g->used * 1e-9);
    for (int c = 0; c < NG_N; c++) if (ms[c] > 0.05) printf(" %s %.0f ms", GN[c], ms[c]);
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    printf("\nhost: peak RSS of this process %.2f GB\nlayout model (training arena):", ru.ru_maxrss * 1e-6);
    for (int s = 128; s <= 512; s += 64) printf(" %d^3 %.2f GB%s", s, gnet_bytes(r, (const int[3]){s, s, s}, 1, 0) * 1e-9, s < 512 ? "," : "\n");
    free(ct); free(set); free(wt); free(prob);
    gnet_close(g);
    opt_close(o);
    ref_close(r);
    free(P); free(ema); free(gf);
    return 0;
}
ULTRA_CMD(gbench, gbench, "GPU net timing and memory: optimiser kinds (host, device), training step at 128^3, 192^3, 256^3 and the largest cube that fits, inference at 288^3: gbench [--gpu G] [--host 1: the host path]");

/* Head row groups on the device (ref.h): K = 19 (ink + grey) against K = 3, same seed, the ink loss alone. Loss and ink logits
   identical, no gradient beyond the ink rows, the shared gradient within one step's SR noise (netrows says why it is not
   identical); the grey logits are the CPU reference's; arena bytes of a training window at 256^3 and 512^3 */
static int test_grows(void)
{
    GPU_TEST_DEV(dev);
    const int n[3] = {64, 32, 96};
    const size_t V = vol(n);
    uint8_t *ct = malloc(V), *set = malloc(V), *wt = malloc(V);
    window(n, 16, ct, set, wt);
    ref *Q[2] = {ref_open_k(REF_FP4, 5, 0, 3), ref_open_k(REF_FP4, 5, 0, 19)};
    float *lg[2];
    double l[2], *G[2], *G5 = malloc(Q[0]->np * 8);
    for (int k = 0; k < 2; k++) {
        const int K = Q[k]->K;
        lg[k] = malloc((size_t)K * V * 4);
        lgc L = {lg[k], (size_t)K * V * 4};
        gnet *g = gnet_open(Q[k], dev);
        g->tap = lgtap;
        g->tctx = &L;
        if (!k) { gnet_grad(g, Q[0]->p, ct, set, wt, n, 8); memcpy(G5, Q[0]->g, Q[0]->np * 8); }   /* the noise reference */
        l[k] = gnet_grad(g, Q[k]->p, ct, set, wt, n, 3);
        G[k] = malloc(Q[k]->np * 8);
        memcpy(G[k], Q[k]->g, Q[k]->np * 8);
        gnet_close(g);
    }
    const refcv *h0 = &Q[0]->cv[REF_HEAD], *h1 = &Q[1]->cv[REF_HEAD];
    const size_t N = 27 * (size_t)h0->ci;
    double dk = 0, ds = 0, gg = 0;
    size_t gzero = 0;
    for (size_t i = 0; i < Q[0]->np; i++) {
        size_t j = i;
        if (i >= h0->w + 3 * N && i < h0->w + 32 * N) continue;   /* the 3-row head's padding rows */
        if (i >= h0->g && i < h0->g + 3) j = h1->g + (i - h0->g);
        else if (i >= Q[0]->soff) j = Q[1]->soff + (i - Q[0]->soff);
        dk += (G[0][i] - G[1][j]) * (G[0][i] - G[1][j]); ds += (G[0][i] - G5[i]) * (G[0][i] - G5[i]); gg += G[0][i] * G[0][i];
    }
    for (size_t j = h1->w + 3 * N; j < h1->w + 32 * N; j++) gzero += G[1][j] != 0;
    for (int k = 3; k < 19; k++) gzero += (G[1][h1->b + k] != 0) + (G[1][h1->g + k] != 0);
    const int lsame = !memcmp(lg[0], lg[1], 3 * V * 4);
    /* the grey logits against the CPU reference, measured as the ink logits are */
    ref *R = ref_open_k(REF_FP4, 5, 0, 19);
    ref_grad(R, ct, set, wt, n, 3);
    double di = 0, dg = 0, mi = 0, mg = 0;
    for (size_t i = 0; i < 19 * V; i++) {
        const double d = fabs((double)lg[1][i] - R->logit[i]), m = fabs((double)R->logit[i]);
        if (i < 3 * V) { di = fmax(di, d); mi = fmax(mi, m); } else { dg = fmax(dg, d); mg = fmax(mg, m); }
    }
    const int s2[3] = {256, 256, 256}, s5[3] = {512, 512, 512};
    const double b2[2] = {(double)gnet_bytes(Q[0], s2, 1, 0) / 1073741824.0, (double)gnet_bytes(Q[1], s2, 1, 0) / 1073741824.0};
    const double b5[2] = {(double)gnet_bytes(Q[0], s5, 1, 0) / 1073741824.0, (double)gnet_bytes(Q[1], s5, 1, 0) / 1073741824.0};
    const double bi = (double)gnet_bytes(Q[1], s5, 0, 0) / 1073741824.0, bi3 = (double)gnet_bytes(Q[0], s5, 0, 0) / 1073741824.0;
    printf("  GPU %d, %dx%dx%d, K = 19 against K = 3: loss %.17g / %.17g; ink logits %s; %zu non-zero gradients beyond the ink rows; "
           "|g19 - g3| / |g3| %.2e against one step's SR noise %.2e\n", dev, n[0], n[1], n[2], l[1], l[0], lsame ? "identical" : "DIFFER", gzero, sqrt(dk / gg), sqrt(ds / gg));
    printf("  logits against the CPU reference (K = 19): ink max |diff| %.3g of max |z| %.3g, grey %.3g of %.3g\n", di, mi, dg, mg);
    printf("  training arena: 256^3 %.2f GB (K = 3) / %.2f GB (K = 19); 512^3 %.2f / %.2f GB; inference 512^3 %.2f / %.2f GB (the ink rows only)\n",
           b2[0], b2[1], b5[0], b5[1], bi3, bi);
    const int bad = !fp_le(fabs(l[0] - l[1]), 1e-12 * l[0]) || !lsame || gzero || !fp_le(dk, ds) || !fp_le(dg, fmax(di, 1e-6 * mg)) || bi != bi3;
    ref_close(R); ref_close(Q[0]); ref_close(Q[1]);
    free(lg[0]); free(lg[1]); free(G[0]); free(G[1]); free(G5); free(ct); free(set); free(wt);
    return bad;
}
ULTRA_TEST(grows);

/* every rung of the recompute ladder (gplan.h; host copies, split d_la backward-data, level-0 / level-1 recompute) trains alike to
   rung 0, which stores everything: the first loss to the bit (the forward is the same), the weights after one step within 3e-5 of
   max |p| (the device optimiser's atomics, as gnet: rung 0 against itself shows the floor; measured 4-6e-8 for every rung). The
   second step's loss is printed only: rung 0 against itself moves it up to 3e-3 relative (FP4 rounding flips amplify the atomics); the knob itself (gnet_recompute) at its last rung and at auto */
static int test_grecompute(void)
{
    GPU_TEST_DEV(dev);
    const int s[3] = {64, 64, 64};
    enum { V = 64 * 64 * 64 };
    static uint8_t ct[V], set[V], wt[V];
    window(s, 5, ct, set, wt);
    net *a = net_open(dev, 7);
    const gp_call c = {{s[0], s[1], s[2]}, 1, -1, 0, 0x3f, net_gnet(a)->r->K};
    gp_pol rung[GP_RUNGS];
    const int nr = gplan_ladder(net_gnet(a)->r, &c, nullptr, rung, GP_RUNGS);
    net_close(a);
    double l0[2] = {0};
    ckpt *c0 = nullptr;
    int bad = nr < 3;
    for (int k = -1; k < nr + 2; k++) {   /* -1, 0: rung 0 twice; nr: the knob at its last rung, nr + 1: the knob at auto */
        net *m = net_open(dev, 7);
        gnet *g = net_gnet(m);
        if (k < nr) g->pol = rung[k < 0 ? 0 : k];
        else gnet_recompute(g, k == nr ? 99 : -1);
        double l[2];
        l[0] = net_grad(m, ct, set, wt, s, 0);
        net_apply(m);
        ckpt *ck = ckpt_new();
        net_save(m, ck);
        l[1] = net_grad(m, ct, set, wt, s, 1);
        gplan P;
        gplan_make(&P, g->r, &c, &g->pol);
        if (k < 0) {
            c0 = ck;
            l0[0] = l[0], l0[1] = l[1];
            printf("  rung 0 (reference): peak %.1f MB; losses %.6f %.6f\n", P.peak * 1e-6, l[0], l[1]);
        } else {
            char what[64];
            if (k < nr) snprintf(what, sizeof what, "rung %d", k);
            else snprintf(what, sizeof what, "knob %s: rung %d of %d", k == nr ? "last" : "auto", g->rung, g->nrung);
            printf("  %s: peak %.1f MB, host %.1f MB, moved %.1f MB; losses %.6f %.6f\n", what, P.peak * 1e-6, P.host * 1e-6, P.hmove * 1e-6, l[0], l[1]);
            const int d = (l[0] != l0[0]) | ckdiff(what, c0, ck, 3e-5);
            if (d) printf("    DIFFERS\n");
            bad |= d;
            ckpt_free(ck);
        }
        net_close(m);
    }
    ckpt_free(c0);
    return bad;
}
ULTRA_TEST(grecompute);

/* ---------------- grungs: device memory and step time per rung of the recompute ladder ---------------- */
/* per rung (the ladder of the cube's call, gplan_ladder with the model costs): at --win N, and at the largest cube (multiple of 32)
   whose arena + optimiser fit the device memory free now, the training step's time (mean of 3 after one), the arena, the host copies */
static int grungs(int argc, char **argv)
{
    int dev = 0, win = 384, lw = 0;
    uint64_t only = ~0ull;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--gpu") && i + 1 < argc) dev = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--win") && i + 1 < argc) win = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ladder") && i + 1 < argc) lw = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--rungs") && i + 1 < argc) {
            only = 0;
            for (const char *q = argv[++i]; *q; q += *q == ',') only |= 1ull << strtol(q, (char **)&q, 10);
        } else { fprintf(stderr, "usage: ultra grungs [--gpu G] [--win N] [--ladder N: the ladder of N^3 (default --win)] [--rungs a,b,..]\n"); return 2; }
    }
    if (!lw) lw = win;
    ref *r = ref_open(REF_FP4, 1, 0);
    GPU_CK(cudaSetDevice(dev));
    size_t f0, tot;
    GPU_CK(cudaMemGetInfo(&f0, &tot));
    float *ema = malloc(r->np * 4);
    memcpy(ema, r->p, r->np * 4);
    const size_t ob = gnet_obytes(r, 2, OM_QUINTIC);
    const gp_call c = {{lw, lw, lw}, 1, -1, 0, 0x3f, r->K};
    gp_pol rung[GP_RUNGS];
    const int nr = gplan_ladder(r, &c, nullptr, rung, GP_RUNGS);
    printf("GPU %d: %.2f of %.2f GB free; optimiser (kind 2) %.2f GB; %d rungs\n", dev, f0 * 1e-9, tot * 1e-9, ob * 1e-9, nr);
    for (int k = 0; k < nr; k++) {
        if (!(only >> k & 1)) continue;
        int big = 64;
        while (gnet_bytes_pol(r, (const int[3]){big + 32, big + 32, big + 32}, 1, -1, 0, 0x3f, &rung[k]) + ob + ((size_t)400 << 20) < f0) big += 32;
        const int sz[2] = {win, big};
        for (int q = 0; q < 2; q++) {
            const int n[3] = {sz[q], sz[q], sz[q]};
            if (gnet_bytes_pol(r, n, 1, -1, 0, 0x3f, &rung[k]) + ob + ((size_t)400 << 20) >= f0) { printf("rung %d at %d^3: does not fit\n", k, sz[q]); continue; }
            const size_t V = vol(n);
            uint8_t *ct = malloc(V), *set = malloc(V), *wt = malloc(V);
            window(n, 9, ct, set, wt);
            gnet *g = gnet_open(r, dev);
            gnet_opt(g, 2, r->p, ema);
            g->pol = rung[k];
            double tg = 0, ms[NG_N] = {0};
            for (int s = 0; s <= 3; s++) {
                const double t0 = now();
                gnet_grad(g, nullptr, ct, set, wt, n, (uint64_t)s);
                gnet_apply(g);
                gpu_sync();
                if (s) {
                    tg += (now() - t0) / 3;
                    for (int e = 0; e < NG_N; e++) ms[e] += g->ms[e] / 3;
                }
            }
            size_t f1;
            GPU_CK(cudaMemGetInfo(&f1, &tot));
            printf("rung %d at %d^3: %.3f s/step (%.1f Mvox/s); arena %.2f GB (%.1f B/voxel), host copies %.2f GB at %.1f GB/s; process holds %.2f GB; GPU",
                   k, sz[q], tg, V / tg * 1e-6, g->cap * 1e-9, (double)g->used / V, g->pl->host * 1e-9, g->bw, (f0 - f1) * 1e-9);
            for (int e = 0; e < NG_N; e++) if (ms[e] > 0.05) printf(" %s %.0f", GN[e], ms[e]);
            printf(" ms\n");
            fflush(stdout);
            gnet_close(g);
            free(ct); free(set); free(wt);
            if (big == win) break;
        }
    }
    free(ema);
    ref_close(r);
    return 0;
}
ULTRA_CMD(grungs, grungs, "GPU training memory and time per rung of the recompute ladder (gplan.h), at --win N and at the largest cube each rung fits: grungs [--gpu G] [--win N]");

/* inference in z-slabs (gnet_infer_slab) gives gnet_infer's probabilities to the bit (the forward rounds to nearest, and every kept
   plane's convs see the same inputs as in the window), with the planted mask, for slabs of 8, 32 and 48 planes and one slab; the
   device memory model against the window's */
static int ginfslab(int dev, int sv)
{
    const int n[3] = {160, 64, 64};
    enum { V = 160 * 64 * 64 };
    static uint8_t ct[V], set[V], wt[V], p0[3 * V], p1[3 * V];
    window(n, 7, ct, set, wt);
    net *m = net_open(dev, 11);
    net_set_spec(m, sv);   /* spec_var 2: stride-2 e_la (dead taps skipped) */
    printf(" spec_var %d\n", sv);
    gnet *g = net_gnet(m);
    gnet_infer(g, nullptr, ct, n, p0);
    int bad = 0;
    const int Ss[4] = {8, 32, 48, 0};
    for (int k = 0; k < 4; k++) {
        memset(p1, 7, sizeof p1);
        gnet_infer_slab(g, nullptr, ct, n, p1, Ss[k]);
        size_t nd = 0;
        for (size_t v = 0; v < 3 * (size_t)V; v++) nd += p0[v] != p1[v];
        printf("  slabs of %d planes: %zu of %d probabilities differ; device %.1f MB (window %.1f MB)\n", Ss[k], nd, 3 * V,
               gnet_bytes_slab(g->r, n, Ss[k]) * 1e-6, gnet_bytes_call(g->r, n, 0, -1, 0, 0) * 1e-6);
        bad |= nd != 0;
    }
    gnet_infer(g, nullptr, ct, n, p1);   /* an ordinary call after the slabs plans again */
    for (size_t v = 0; v < 3 * (size_t)V; v++) bad |= p0[v] != p1[v];
    net_close(m);
    return bad;
}
static int test_ginfslab(void)
{
    GPU_TEST_DEV(dev);
    return ginfslab(dev, 0) | ginfslab(dev, 2);
}
ULTRA_TEST(ginfslab);

/* training in z-slabs (gnet_grad_slab) against gnet_grad on the window, with the planted mask, for slabs of 16 and 48 planes and
   one slab: the slabs draw the window's SR keys and see the window's inputs at every plane they count, so the loss agrees to its
   summation order (1e-7 relative) and every conv's parameter gradient to the weight gradient's fp32 summation order (relative L2
   distance 1e-4). For scale: gnet_grad's own distance at another step (other SR draws) is printed per conv */
static double gdist(const float *a, const float *b, size_t n)
{
    double d = 0, s = 0;
    for (size_t k = 0; k < n; k++) d += (double)(a[k] - b[k]) * (a[k] - b[k]), s += (double)b[k] * b[k];
    return s > 0 ? sqrt(d / s) : sqrt(d);
}
static int gtrainslab(int dev, int sv)
{
    const int n[3] = {128, 64, 64};
    enum { V = 128 * 64 * 64 };
    static uint8_t ct[V], set[V], wt[V];
    window(n, 7, ct, set, wt);
    ref *r = ref_open(REF_FP4, 1, 0);
    r->spec = sv;   /* spec_var 2: stride-2 e_la (dead taps skipped), before the first pack */
    printf(" spec_var %d\n", sv);
    gnet *g = gnet_open(r, dev);
    gnet_opt(g, 2, r->p, r->p);
    const size_t np = r->np;
    float *d0 = malloc(np * 4), *d1 = malloc(np * 4), *d2 = malloc(np * 4);
    const double l0 = gnet_grad(g, nullptr, ct, set, wt, n, 3);
    gpu_down(d0, g->dg, np * 4);
    const double l1 = gnet_grad(g, nullptr, ct, set, wt, n, 4);
    gpu_down(d1, g->dg, np * 4);
    double ref[REF_NCONV];
    for (int i = 0; i < REF_NCONV; i++) {
        const refcv *c = &r->cv[i];
        ref[i] = gdist(d1 + c->w, d0 + c->w, 27 * (size_t)c->ci * c->rows);
    }
    printf("  window: loss %.7f (step 4: %.7f)\n", l0, l1);
    int bad = 0;
    const int Ss[3] = {16, 48, 0};
    for (int k = 0; k < 3; k++) {
        const double l = gnet_grad_slab(g, ct, set, wt, n, 3, Ss[k]);
        gpu_down(d2, g->dg, np * 4);
        double worst = 0;
        int wi = -1;
        for (int i = 0; i < REF_NCONV; i++) {
            const refcv *c = &r->cv[i];
            const double d = gdist(d2 + c->w, d0 + c->w, 27 * (size_t)c->ci * c->rows);
            if (d > worst || !fp_isfinite(d)) worst = fp_isfinite(d) ? d : 1e30, wi = i;
            if (i < 3 || i >= 40) printf("    conv %d: %.3g (step-4 reference %.3g)\n", i, d, ref[i]);
        }
        const double rl = fabs(l - l0) / fabs(l0);
        printf("  slabs of %d: loss %.9f (relative %.2g); worst conv %d at %.3g; %.1f MB (window %.1f MB)\n", Ss[k], l, rl, wi, worst,
               gnet_bytes_gslab(r, n, Ss[k]) * 1e-6, gnet_bytes_call(r, n, 1, -1, 0, 0x3f) * 1e-6);
        bad |= rl > 1e-7 || worst > 1e-4 || !fp_isfinite(l);
    }
    const double l2 = gnet_grad(g, nullptr, ct, set, wt, n, 3);   /* an ordinary call after the slabs plans again */
    gpu_down(d2, g->dg, np * 4);
    printf("  window again: loss %.7f, gradient %.3g from the first\n", l2, gdist(d2, d0, np));
    bad |= l2 != l0;
    free(d0); free(d1); free(d2);
    gnet_close(g);
    ref_close(r);
    return bad;
}
static int test_gtrainslab(void)
{
    GPU_TEST_DEV(dev);
    return gtrainslab(dev, 0) | gtrainslab(dev, 2);
}
ULTRA_TEST(gtrainslab);

/* ---------------- gslabs: inference time and device memory, whole window against z-slabs ---------------- */
static int gslabs(int argc, char **argv)
{
    int dev = 0, win = 384, ns = 0, Ss[16];
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--gpu") && i + 1 < argc) dev = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--win") && i + 1 < argc) win = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--s") && i + 1 < argc)
            for (const char *q = argv[++i]; *q && ns < 16; q += *q == ',') Ss[ns++] = (int)strtol(q, (char **)&q, 10);
        else { fprintf(stderr, "usage: ultra gslabs [--gpu G] [--win N] [--s a,b,..: slab planes, 0 the whole window in one slab]\n"); return 2; }
    }
    if (!ns) Ss[0] = 32, Ss[1] = 64, Ss[2] = 128, ns = 3;
    ref *r = ref_open(REF_FP4, 1, 0);
    GPU_CK(cudaSetDevice(dev));
    size_t f0, tot;
    GPU_CK(cudaMemGetInfo(&f0, &tot));
    const int n[3] = {win, win, win};
    const size_t V = vol(n);
    uint8_t *ct = malloc(V), *set = malloc(V), *wt = malloc(V), *p0 = malloc(3 * V), *p1 = malloc(3 * V);
    window(n, 9, ct, set, wt);
    gnet *g = gnet_open(r, dev);
    float *ema = malloc(r->np * 4);
    memcpy(ema, r->p, r->np * 4);
    printf("GPU %d: %.2f GB free; window %d^3\n", dev, f0 * 1e-9, win);
    const size_t bw = gnet_bytes_call(r, n, 0, -1, 0, 0);
    if (bw + ((size_t)400 << 20) < f0) {
        double t = 0;
        for (int s = 0; s <= 3; s++) { const double t0 = now(); gnet_infer(g, ema, ct, n, p0); if (s) t += (now() - t0) / 3; }
        printf("whole window: %.3f s (%.1f Mvox/s), arena %.2f GB (%.1f B/voxel)\n", t, V / t * 1e-6, bw * 1e-9, (double)bw / V);
    } else printf("whole window: does not fit (%.2f GB)\n", bw * 1e-9), memset(p0, 0, 3 * V);
    for (int k = 0; k < ns; k++) {
        const size_t b = gnet_bytes_slab(r, n, Ss[k]);
        if (b + ((size_t)400 << 20) >= f0) { printf("slabs of %d: does not fit (%.2f GB)\n", Ss[k], b * 1e-9); continue; }
        double t = 0, ms[NG_N] = {0};
        for (int s = 0; s <= 3; s++) {
            const double t0 = now();
            gnet_infer_slab(g, ema, ct, n, p1, Ss[k]);
            if (s) { t += (now() - t0) / 3; for (int e = 0; e < NG_N; e++) ms[e] += g->ms[e] / 3; }
        }
        size_t nd = 0;
        for (size_t v = 0; v < 3 * V; v++) nd += p0[v] != p1[v];
        printf("slabs of %d: %.3f s (%.1f Mvox/s), device %.2f GB (%.1f B/voxel); %zu probabilities differ from the window; GPU", Ss[k], t, V / t * 1e-6, b * 1e-9, (double)b / V, nd);
        for (int e = 0; e < NG_N; e++) if (ms[e] > 0.05) printf(" %s %.0f", GN[e], ms[e]);
        printf(" ms\n");
        fflush(stdout);
    }
    gnet_close(g);
    free(ct); free(set); free(wt); free(p0); free(p1); free(ema);
    ref_close(r);
    return 0;
}
ULTRA_CMD(gslabs, gslabs, "GPU inference in z-slabs against the whole window: time, device memory, parity: gslabs [--gpu G] [--win N] [--s a,b,..]");

/* training in z-slabs (gnet_grad_slab) against gnet_grad at its default policy: step time (mean of 3 after one, with gnet_apply),
   device memory, loss; then the largest cube each slab size fits */
static int gtslabs(int argc, char **argv)
{
    int dev = 0, win = 384, ns = 0, Ss[16];
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--gpu") && i + 1 < argc) dev = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--win") && i + 1 < argc) win = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--s") && i + 1 < argc)
            for (const char *q = argv[++i]; *q && ns < 16; q += *q == ',') Ss[ns++] = (int)strtol(q, (char **)&q, 10);
        else { fprintf(stderr, "usage: ultra gtslabs [--gpu G] [--win N] [--s a,b,..: slab planes]\n"); return 2; }
    }
    if (!ns) Ss[0] = 32, Ss[1] = 64, Ss[2] = 128, ns = 3;
    ref *r = ref_open(REF_FP4, 1, 0);
    GPU_CK(cudaSetDevice(dev));
    size_t f0, tot;
    GPU_CK(cudaMemGetInfo(&f0, &tot));
    const size_t ob = gnet_obytes(r, 2, OM_QUINTIC), mg = ob + ((size_t)400 << 20);
    printf("GPU %d: %.2f GB free; optimiser %.2f GB\n", dev, f0 * 1e-9, ob * 1e-9);
    for (int k = -1; k < ns; k++) {
        const int S = k < 0 ? -1 : Ss[k];
        int big = 64;
        while ((S < 0 ? gnet_bytes(r, (const int[3]){big + 32, big + 32, big + 32}, 1, 0) : gnet_bytes_gslab(r, (const int[3]){big + 32, big + 32, big + 32}, S)) + mg < f0) big += 32;
        const int sz[2] = {win, big};
        for (int q = 0; q < 2; q++) {
            const int n[3] = {sz[q], sz[q], sz[q]};
            const size_t V = vol(n), b = S < 0 ? gnet_bytes(r, n, 1, 0) : gnet_bytes_gslab(r, n, S);
            char what[48];
            if (S < 0) snprintf(what, sizeof what, "window");
            else snprintf(what, sizeof what, "slabs of %d", S);
            if (b + mg >= f0) { printf("%s at %d^3: does not fit (%.2f GB)\n", what, sz[q], b * 1e-9); continue; }
            uint8_t *ct = malloc(V), *set = malloc(V), *wt = malloc(V);
            window(n, 9, ct, set, wt);
            gnet *g = gnet_open(r, dev);
            gnet_opt(g, 2, r->p, r->p);
            double t = 0, ms[NG_N] = {0}, l = 0;
            for (int s = 0; s <= 3; s++) {
                const double t0 = now();
                l = S < 0 ? gnet_grad(g, nullptr, ct, set, wt, n, (uint64_t)s) : gnet_grad_slab(g, ct, set, wt, n, (uint64_t)s, S);
                gnet_apply(g);
                gpu_sync();
                if (s) { t += (now() - t0) / 3; for (int e = 0; e < NG_N; e++) ms[e] += g->ms[e] / 3; }
            }
            printf("%s at %d^3: %.3f s/step (%.1f Mvox/s), device %.2f GB (%.1f B/voxel), last loss %.5f; GPU", what, sz[q], t, V / t * 1e-6, b * 1e-9, (double)b / V, l);
            for (int e = 0; e < NG_N; e++) if (ms[e] > 0.05) printf(" %s %.0f", GN[e], ms[e]);
            printf(" ms\n");
            fflush(stdout);
            gnet_close(g);
            free(ct); free(set); free(wt);
            if (big == win) break;
        }
    }
    ref_close(r);
    return 0;
}
ULTRA_CMD(gtslabs, gtslabs, "GPU training in z-slabs against the whole window: step time, device memory, largest cube: gtslabs [--gpu G] [--win N] [--s a,b,..]");

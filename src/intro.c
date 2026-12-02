/* Introspection of the device net (intro.h). */
#include "intro.h"
#include "gpu.h"
#include "fp.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *const intro_field[INTRO_NF] = {"act_rms", "act_zero", "act_top", "act_empty", "act_nonfinite", "grad_rms", "grad_zero",
                                           "grad_top", "grad_empty", "grad_nonfinite", "w_norm", "g_norm", "upd_ratio"};
enum { F_ARMS, F_AZ, F_AT, F_AE, F_ANF, F_GRMS, F_GZ, F_GT, F_GE, F_GNF, F_WN, F_GN, F_UR };

struct intro {
    gnet *g;
    double *dacc;                 /* device [2][REF_NCONV][6]: activations, gradients */
    double out[REF_NCONV][INTRO_NF];
    double ms[NG_N];              /* the last step's GPU ms per class, from a step without the hook */
    float *p0, *p1, *gr;          /* host: masters before / after, the step's gradient */
    double tot[3];                /* |W|, |G|, |dW| over all conv weights */
    int on, have_ms, ncount;   /* ncount: tensors counted since intro_begin */
    void (*prev)(void *, int, int, const uint8_t *);
    void *pctx;
};

static char names[REF_NCONV][8];
const char *intro_name(int i)
{
    if (!names[0][0]) {
        for (int k = 0; k < 12; k++) snprintf(names[k], 8, "e%d%c", k / 2, k & 1 ? 'b' : 'a');
        for (int k = 12; k < 28; k++) snprintf(names[k], 8, "r%d%c", (k - 12) / 2 + 1, k & 1 ? 'b' : 'a');
        for (int l = 4; l >= 0; l--) {
            const int b = 28 + 3 * (4 - l);
            snprintf(names[b], 8, "u%d", l), snprintf(names[b + 1], 8, "d%da", l), snprintf(names[b + 2], 8, "d%db", l);
        }
        snprintf(names[REF_HEAD], 8, "head");
    }
    return i >= 0 && i < REF_NCONV ? names[i] : "?";
}

/* the hook: what 4 = a[i] after its conv, what 0 = dL/da[i]; both co_i channels on the grid of conv i's level */
static void hook(void *ctx, int what, int i, const uint8_t *d)
{
    intro *t = ctx;
    if (t->prev) t->prev(t->pctx, what, i, d);
    gnet *g = t->g;
    if (g->fst != 1 || (what != 4 && what != 0) || i < 0 || i >= REF_HEAD) return;   /* the student's training forward / backward only */
    const refcv *c = &g->r->cv[i];
    const size_t V = (size_t)(g->n[0] >> c->lev) * (size_t)(g->n[1] >> c->lev) * (size_t)(g->n[2] >> c->lev);
    intro_mxstat(d, c->co, V, t->dacc + ((what == 0) * REF_NCONV + i) * 6);
    t->ncount++;
}

intro *intro_open(gnet *g)
{
    if (!g) return nullptr;
    intro *t = calloc(1, sizeof *t);
    t->g = g;
    GPU_CK(cudaMalloc((void **)&t->dacc, 2 * REF_NCONV * 6 * sizeof(double)));
    return t;
}
void intro_close(intro *t)
{
    if (!t) return;
    if (t->on) t->g->tap = t->prev, t->g->tctx = t->pctx;
    GPU_CK(cudaFree(t->dacc));
    free(t->p0), free(t->p1), free(t->gr);
    free(t);
}

void intro_begin(intro *t)
{
    if (!t || t->on) return;
    GPU_CK(cudaMemsetAsync(t->dacc, 0, 2 * REF_NCONV * 6 * sizeof(double), 0));
    t->prev = t->g->tap, t->pctx = t->g->tctx;
    t->g->tap = hook, t->g->tctx = t;
    t->on = 1;
    t->ncount = 0;
    for (int i = 0; i < REF_NCONV; i++) for (int f = 0; f < INTRO_NF; f++) t->out[i][f] = NAN;
}

void intro_pre_apply(intro *t)
{
    if (!t || !t->on || !t->g->go) return;
    const size_t np = t->g->r->np;
    if (!t->p0) t->p0 = malloc(np * 4), t->p1 = malloc(np * 4), t->gr = malloc(np * 4);
    gpu_sync();
    gpu_down(t->p0, t->g->dP, np * 4);
    gpu_down(t->gr, t->g->dg, np * 4);
}

static void stats(const double *a, double *o)
{
    /* a: blocks, empty, zero codes, top codes, sum of squares, non-finite blocks */
    const double live = a[0] - a[1] - a[5], vals = 32 * live;
    o[0] = vals > 0 ? sqrt(a[4] / vals) : a[0] > 0 ? 0 : NAN;
    o[1] = vals > 0 ? a[2] / vals : NAN;
    o[2] = vals > 0 ? a[3] / vals : NAN;
    o[3] = a[0] > 0 ? a[1] / a[0] : NAN;
    o[4] = a[0] > 0 ? a[5] : NAN;
}

void intro_post_apply(intro *t)
{
    if (!t || !t->on) return;
    gpu_sync();
    gnet *g = t->g;
    t->g->tap = t->prev, t->g->tctx = t->pctx;
    t->on = 0;
    double acc[2][REF_NCONV][6];
    gpu_down(acc, t->dacc, sizeof acc);
    for (int i = 0; i < REF_HEAD; i++) {
        stats(acc[0][i], &t->out[i][F_ARMS]);
        if (acc[1][i][0] > 0) stats(acc[1][i], &t->out[i][F_GRMS]);   /* no stored gradient (e.g. convs after a stopped forward only): NaN */
    }
    memset(t->tot, 0, sizeof t->tot);
    if (!g->go || !t->p0) return;
    const size_t np = g->r->np;
    gpu_down(t->p1, g->dP, np * 4);
    for (int i = 0; i < REF_NCONV; i++) {
        const refcv *c = &g->r->cv[i];
        const size_t n = (size_t)c->co * c->ci * 27;
        double w = 0, gg = 0, d = 0;
        for (size_t k = 0; k < n; k++) {
            const double a = t->p0[c->w + k], b = t->p1[c->w + k], x = t->gr[c->w + k];
            w += a * a, gg += x * x, d += (b - a) * (b - a);
        }
        t->out[i][F_WN] = sqrt(w), t->out[i][F_GN] = sqrt(gg), t->out[i][F_UR] = w > 0 ? sqrt(d / w) : NAN;
        t->tot[0] += w, t->tot[1] += gg, t->tot[2] += d;
    }
}

void intro_write(intro *t, mon *m, int step)
{
    if (!t || !m) return;
    const char *nm[REF_NCONV];
    double v[REF_NCONV];
    for (int i = 0; i < REF_NCONV; i++) nm[i] = intro_name(i);
    mon_arr_begin(m, "intro", nm, REF_NCONV);
    for (int f = 0; f < INTRO_NF; f++) {
        for (int i = 0; i < REF_NCONV; i++) v[i] = t->out[i][f];
        mon_arr(m, "intro", intro_field[f], v, REF_NCONV);
    }
    if (t->p0) {
        mon_put(m, "intro", "intro.w_norm", sqrt(t->tot[0]));
        mon_put(m, "intro", "intro.g_norm", sqrt(t->tot[1]));
        mon_put(m, "intro", "intro.upd_ratio", t->tot[0] > 0 ? sqrt(t->tot[2] / t->tot[0]) : NAN);
    }
    mon_row(m, "intro", step);
}
const double *intro_vals(const intro *t, int i) { return t->out[i]; }
int intro_ncount(const intro *t) { return t->ncount; }

void intro_ms(intro *t)
{
    if (!t || t->on) return;
    memcpy(t->ms, t->g->ms, sizeof t->ms);
    t->have_ms = 1;
}
void intro_put_ms(intro *t, mon *m)
{
    if (!t || !t->have_ms) return;
    const double *s = t->ms;
    const double other = s[NG_ELEM] + s[NG_LOSS] + s[NG_UP] + s[NG_DOWN] + s[NG_PACK] + s[NG_WSB];
    mon_put(m, "step", "dev.ms.fwd", s[NG_FWD]);
    mon_put(m, "step", "dev.ms.bwd", s[NG_BWD]);
    mon_put(m, "step", "dev.ms.wgrad", s[NG_WPREP] + s[NG_WMM]);
    mon_put(m, "step", "dev.ms.other", other);
}

/* ---------------- test: the statistics kernel against the host, and a device step's record ---------------- */
#include "ultra.h"
#include "ref.h"
#include "mx.h"
static uint64_t rz(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull, z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static double un(uint64_t *s) { return (rz(s) >> 11) * 0x1p-53; }
typedef struct { int n; } cnt;
static void count(void *ctx, int, int, const uint8_t *) { ((cnt *)ctx)->n++; }
static int test_intro(void)
{
    GPU_TEST_DEV(dev);
    GPU_CK(cudaSetDevice(dev));
    int bad = 0;
    /* 1. intro_mxstat against a host count on an MX4 tensor with empty blocks, a non-finite block and a wide range of scales */
    const int C = 64;
    const size_t V = 4099;
    float *x = malloc(V * C * 4), *y = malloc(V * C * 4);
    uint64_t s = 7;
    for (size_t v = 0; v < V; v++)
        for (int c = 0; c < C; c++) x[v * C + c] = v % 17 == 3 ? 0.f : (float)((un(&s) - 0.5) * exp2(-8 + 16 * un(&s)) * (un(&s) < 0.2 ? 0 : 1));
    uint8_t *q = malloc(ref_mxbytes(C, V));
    ref_mxenc(x, C, V, 0, q);
    q[(size_t)C / 32 * V * 16 + 5] = 0xFF;   /* block row 5 (block 0, cell 5): a non-finite scale */
    ref_mxdec(q, C, V, y);
    double h[6] = {0};
    for (size_t r = 0; r < (size_t)C / 32 * V; r++) {
        const size_t b = r / V, v = r % V;
        const uint8_t *w = q + r * 16, sb = q[(size_t)C / 32 * V * 16 + r];
        int z = 1;
        for (int k = 0; k < 16; k++) z &= !w[k];
        h[0]++;
        if (sb == 0xFF) { h[5]++; continue; }
        if (z) { h[1]++; continue; }
        for (int k = 0; k < 32; k++) {
            const unsigned m = w[k >> 1] >> (4 * (k & 1)) & 7u;
            h[2] += m == 0, h[3] += m == 7;
            const double f = y[v * C + b * 32 + k];
            h[4] += f * f;
        }
    }
    uint8_t *dq;
    double *da, d[6];
    GPU_CK(cudaMalloc((void **)&dq, ref_mxbytes(C, V)));
    GPU_CK(cudaMalloc((void **)&da, 48));
    gpu_up(dq, q, ref_mxbytes(C, V));
    GPU_CK(cudaMemset(da, 0, 48));
    intro_mxstat(dq, C, V, da);
    gpu_down(d, da, 48);
    printf("  mxstat: blocks %.0f/%.0f empty %.0f/%.0f zero codes %.0f/%.0f top %.0f/%.0f sumsq %.6g/%.6g non-finite %.0f/%.0f (device/host)\n", d[0], h[0], d[1], h[1], d[2], h[2], d[3],
           h[3], d[4], h[4], d[5], h[5]);
    for (int k = 0; k < 6; k++) bad |= k == 4 ? !fp_le(fabs(d[k] - h[k]), 1e-5 * h[k]) : d[k] != h[k];
    bad |= h[1] < 1 || h[5] != 1 || h[2] < 1 || h[3] < 1;
    free(x), free(y), free(q);
    GPU_CK(cudaFree(dq)), GPU_CK(cudaFree(da));
    /* 2. the third device step (64^3) with the hook: every conv's fields filled, the teacher's forward not counted, a hook of the caller's
       still called */
    const int n[3] = {64, 64, 64};
    const size_t W = 64 * 64 * 64;
    uint8_t *ct = malloc(W), *set = malloc(W), *wt = malloc(W);
    for (size_t v = 0; v < W; v++) {
        const int z = (int)(v / 4096);
        const double dd = z - 32 - 6 * sin((double)(v % 64) * 0.1);
        ct[v] = (v % 64 < 8 && v / 64 % 64 < 8) ? 0 : (uint8_t)(40 + 150 * exp(-dd * dd / 30) + rz(&s) % 30);
        set[v] = (uint8_t)(1 + rz(&s) % 7);
        wt[v] = (uint8_t)(rz(&s) % 256);
    }
    int counted[2];
    for (int pass = 0; pass < 2; pass++) {
        ref *r = ref_open(REF_FP4, 3, 0);
        float *ema = malloc(r->np * 4);
        memcpy(ema, r->p, r->np * 4);
        gnet *g = gnet_open(r, dev);
        gnet_opt(g, 2, r->p, ema);
        cnt k = {0};
        g->tap = count, g->tctx = &k;
        intro *t = intro_open(g);
        /* two plain steps first: the residual scales start at 0 (NETSPEC 2), so at the first step no gradient reaches r_ka and r_kb's
           weights; health.c's fp4 rule knows this */
        for (int st = 0; st < 2; st++) gnet_grad(g, nullptr, ct, set, wt, n, 9 + (uint64_t)st), gnet_apply(g);
        intro_begin(t);
        if (pass) { gteacher_update(g, 0.f); gteacher_fwd(g, ct, n, 3); }   /* must not change the student's numbers */
        gnet_grad(g, nullptr, ct, set, wt, n, 11);
        intro_pre_apply(t);
        gnet_apply(g);
        intro_post_apply(t);
        counted[pass] = intro_ncount(t);
        int nfill = 0;
        for (int i = 0; i < REF_NCONV; i++) {
            const double *o = intro_vals(t, i);
            const int act = i < REF_HEAD;
            const int ok = (!act || (o[F_ARMS] > 0 && o[F_AZ] >= 0 && o[F_AZ] < 1 && o[F_AT] > 0 && o[F_AT] < 0.5 && o[F_AE] >= 0 && o[F_AE] < 1 && o[F_ANF] == 0 &&
                                     o[F_GRMS] > 0 && o[F_GZ] >= 0 && o[F_GZ] < 1 && o[F_GNF] == 0)) && o[F_WN] > 0 && o[F_GN] > 0 && o[F_UR] > 0 && o[F_UR] < 1;
            nfill += ok;
            if (!ok) printf("  pass %d conv %s: act %g %g %g %g %g grad %g %g %g %g %g w %g g %g upd %g\n", pass, intro_name(i), o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7], o[8], o[9], o[10], o[11], o[12]);
        }
        if (!pass) {
            const double *e = intro_vals(t, 10), *h0 = intro_vals(t, REF_HEAD);
            printf("  step: %d of %d convs filled; e5a act rms %.3g zero %.3f top %.4f empty %.3f, grad rms %.3g; head w %.3g upd/w %.3g; caller's hook %d calls\n", nfill, REF_NCONV, e[F_ARMS],
                   e[F_AZ], e[F_AT], e[F_AE], e[F_GRMS], h0[F_WN], h0[F_UR], k.n);
        }
        bad |= nfill != REF_NCONV || k.n < 2 * REF_HEAD || g->tap != count;
        intro_close(t);
        gnet_close(g);
        ref_close(r);
        free(ema);
    }
    printf("  tensors counted: %d without a teacher forward in the step, %d with\n", counted[0], counted[1]);
    bad |= counted[0] != counted[1] || counted[0] < 2 * REF_HEAD - 2;
    free(ct), free(set), free(wt);
    return bad;
}
ULTRA_TEST(intro);

/* Tests of the device optimiser (gopt.h) and the device side of wpack (gpack.h) against the host's (opt.c, wpack.c): tolerances, not
   bits (NETSPEC 3). Device: ultra test --gpu N (default 1). */
#include "gopt.h"
#include "gpack.h"
#include "net_gpu.h"
#include "wpack.h"
#include "ultra.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include "fp.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint64_t rs;
static double ur(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (double)(rs >> 11) * 0x1p-53 - 0.5; }
static int dev(void) { return gpu_test_dev(); }   /* --gpu N; -1: none given, or no such device */
static void *dnew(size_t bytes) { void *p; GPU_CK(cudaMalloc(&p, bytes)); return p; }
static double rel(const float *a, const float *b, const float *base, size_t n)   /* |a - b| / |b - base| (L2; base nullptr: |b|) */
{
    double d = 0, s = 0;
    for (size_t i = 0; i < n; i++) { const double x = (double)a[i] - b[i], y = (double)b[i] - (base ? base[i] : 0); d += x * x; s += y * y; }
    return s > 0 ? sqrt(d / s) : sqrt(d);
}
#define CHECK(c, ...) do { if (!(c)) { printf("  FAIL: " __VA_ARGS__); printf("\n"); bad++; } } while (0)

/* the network's matrix shapes: the stem, an encoder conv, u_0, a 192-channel conv, e5a (the longest fan-in), u_4 (the most rows), a
   head (rows >= 3 zero), and a run of Adam parameters */
enum { NM = 7, NS = NM + 1, NA = 1000 };
static size_t shapes(opt_seg *s)
{
    const int sh[NM][2] = {{32, 864}, {64, 1728}, {256, 1728}, {192, 5184}, {192, 34560}, {1280, 5184}, {32, 864}};
    size_t off = 0;
    for (int i = 0; i < NM; i++) { s[i] = (opt_seg){1, sh[i][0], sh[i][1], off, 0}; off += (size_t)sh[i][0] * sh[i][1]; }
    s[NM] = (opt_seg){0, 0, 0, off, NA};
    return off + NA;
}
/* step t's gradient: noise, a part that persists over the steps and a strong rank-one term per matrix (a wide spectrum) */
static void grad(const opt_seg *s, size_t n, const float *fix, float *g, int t)
{
    rs = 77 + (uint64_t)t;
    for (size_t i = 0; i < n; i++) g[i] = (float)(1e-3 * (ur() + 0.7 * fix[i]));
    for (int i = 0; i < NM; i++) {
        float *a = malloc(s[i].co * 4), *b = malloc(s[i].k * 4);
        for (int r = 0; r < s[i].co; r++) a[r] = (float)ur();
        for (int j = 0; j < s[i].k; j++) b[j] = (float)ur();
        for (int r = 0; r < s[i].co; r++)
            for (int j = 0; j < s[i].k; j++) g[s[i].off + (size_t)r * s[i].k + j] += 2e-2f * a[r] * b[j];
        free(a); free(b);
    }
    memset(g + s[NM - 1].off + 3 * (size_t)s[NM - 1].k, 0, (size_t)(s[NM - 1].co - 3) * s[NM - 1].k * 4);
}
/* the float arrays of two opt_state buffers: the worst relative L2 difference of a section; the scalars' worst relative difference */
static double stcmp(const void *a, const void *b, size_t sz, int kind, size_t n, double *sc)
{
    enum { HD = 23 + NS };   /* opt.c: kind, n, t, lr, S[19], then the EMA of |g|^2 per segment */
    const double *ha = a, *hb = b;
    *sc = 0;
    for (int i = 0; i < HD; i++) *sc = fmax(*sc, fabs(ha[i] - hb[i]) / fmax(fabs(hb[i]), 1e-300));
    const float *fa = (const float *)(ha + HD), *fb = (const float *)(hb + HD);
    const size_t nf = (sz - HD * 8) / 4, np = kind == 2 ? (n + 63) / 64 : 0, tail = kind == 2 ? n + 4 * np : 0;
    const size_t cut[5] = {0, n, nf - tail, kind == 2 ? nf - 4 * np : nf, nf};   /* m | v, rows | x0 | probe */
    double w = 0;
    for (int k = 0; k < 4; k++) if (cut[k + 1] > cut[k]) w = fmax(w, rel(fa + cut[k], fb + cut[k], nullptr, cut[k + 1] - cut[k]));
    return w;
}
static int test_gopt(void)
{
    if (dev() < 0) return ULTRA_SKIP;
    int bad = 0;
    enum { T = 6 };
    opt_seg s[NS];
    const size_t n = shapes(s);
    GPU_CK(cudaSetDevice(dev()));
    float *p0 = malloc(n * 4), *fix = malloc(n * 4), *g = malloc(n * 4), *ph = malloc(n * 4), *eh = malloc(n * 4), *pd = malloc(n * 4), *ed = malloc(n * 4);
    float *dp = dnew(n * 4), *dg = dnew(n * 4), *de = dnew(n * 4);
    rs = 5;
    for (size_t i = 0; i < n; i++) { p0[i] = (float)(0.1 * ur()); fix[i] = (float)ur(); }
    printf("  %d matrices (32x864 .. 192x34560, 1280x5184, a head with 3 live rows) and %d Adam values: %zu parameters, GPU %d; lr 3e-3\n", NM, NA, n, dev());
    const int km[7][2] = {{0, OM_QUINTIC}, {1, OM_QUINTIC}, {2, OM_QUINTIC}, {1, OM_PE}, {2, OM_PE}, {1, OM_ORC}, {2, OM_ORC}};   /* kind, the matrices' polar map */
    for (int c = 0; c < 7; c++) {
        const int kind = km[c][0], map = km[c][1];
        opt *h = opt_open(kind, s, NS, n, 1);
        gopt *d = gopt_open(kind, s, NS, n);
        opt_lr(h, 3e-3); gopt_lr(d, 3e-3);
        if (kind) { opt_map(h, map); gopt_map(d, map); }
        memcpy(ph, p0, n * 4); memcpy(eh, p0, n * 4);
        gpu_up(dp, p0, n * 4); gpu_up(de, p0, n * 4);
        const size_t sz = opt_state(h, nullptr);
        void *sh = malloc(sz), *sd = malloc(sz), *sd2 = malloc(sz);
        double th = 0, td = 0, worst = 0, sc;
        CHECK(sz == gopt_state(d, nullptr), "kind %d: the state sizes differ", kind);
        printf("  kind %d%s: |p_dev - p_host| / |p_host - p_0| after each step:", kind, map == OM_PE ? " Polar Express" : map == OM_ORC ? " orc" : "");
        for (int t = 0; t < T; t++) {
            if (t == 2) {   /* a non-finite gradient: nothing on the device may change */
                grad(s, n, fix, g, t);
                g[n / 3] = NAN;
                gopt_state(d, sd);
                gpu_down(ed, de, n * 4);
                gpu_up(dg, g, n * 4);
                const int ok = gopt_step(d, dp, dg, de);
                gopt_state(d, sd2);
                gpu_down(g, dp, n * 4);
                CHECK(!ok && !memcmp(g, pd, n * 4) && !memcmp(sd, sd2, sz), "kind %d: a non-finite gradient changed the device state", kind);
                gpu_down(g, de, n * 4);
                CHECK(!memcmp(g, ed, n * 4), "kind %d: a non-finite gradient changed the EMA", kind);
            }
            grad(s, n, fix, g, t);
            double t0 = now();
            opt_step(h, ph, g, eh);
            th += now() - t0;
            gpu_up(dg, g, n * 4);
            gpu_sync();
            t0 = now();
            const int ok = gopt_step(d, dp, dg, de);
            gpu_sync();
            td += now() - t0;
            gpu_down(pd, dp, n * 4);
            const double e = rel(pd, ph, p0, n);
            printf(" %.1e", e);
            worst = fmax(worst, e);
            CHECK(ok, "kind %d: step %d skipped", kind, t);
        }
        gpu_down(ed, de, n * 4);
        opt_state(h, sh); gopt_state(d, sd);
        const double se = stcmp(sd, sh, sz, kind, n, &sc), ee = rel(ed, eh, p0, n);   /* of the EMA's movement from p0: it is the running mean of the steps' weights (opt_k.h ema_rate), so off as the steps are */
        printf("\n    host %.0f ms, device %.1f ms per step; EMA %.1e; state arrays %.1e, scalars %.1e", 1e3 * th / T, 1e3 * td / T, ee, se, sc);
        double eta, kap, cool;
        gopt_ctl(d, &eta, &kap, &cool);
        if (kind == 2) printf("; eta / eta0 %.6f (host %.6f), kappa %.4f (host %.4f)", eta, ((const double *)sh)[4 + 2] / 3e-3, kap, ((const double *)sh)[4 + 6]);
        printf("\n    per matrix:");
        for (int i = 0; i < NS; i++) {
            const size_t len = s[i].matrix ? (size_t)s[i].co * s[i].k : s[i].n;
            const double e = rel(pd + s[i].off, ph + s[i].off, p0 + s[i].off, len);
            if (s[i].matrix) printf(" %dx%d %.1e", s[i].co, s[i].k, e); else printf(" adam %.1e\n", e);
            worst = fmax(worst, e);
        }
        for (size_t j = s[NM - 1].off + 3 * (size_t)s[NM - 1].k; j < s[NM].off; j++) if (pd[j] != p0[j]) { CHECK(0, "kind %d: a zero row of the head moved", kind); break; }
        /* (fp16 operands in the Newton-Schulz products: about 1e-3 of the update; AdamW: fp32 rounding only. Polar Express's first
           stage has slope 8.24 at 0 where the quintic's has 3.44: the rounding of the small singular directions comes out about
           2.5x larger, 5.6e-3 of the step on the head's 3 live rows, PRO 4500, 2026-12-04) */
        CHECK(worst < (map == OM_QUINTIC ? 5e-3 : 1.5e-2) && ee < (map == OM_QUINTIC ? 5e-3 : 1.5e-2) && (kind || ee < 1e-5) && se < 5e-3 && sc < 5e-3 && (kind || worst < 1e-5), "kind %d: device off the host (worst %.1e, EMA %.1e, state %.1e, scalars %.1e)", kind, worst, ee, se, sc);
        /* the states interchanged: the device's into a host optimiser, the host's into a device optimiser, one more step each */
        opt *h2 = opt_open(kind, s, NS, n, 1);
        gopt *d2 = gopt_open(kind, s, NS, n);
        if (kind) { opt_map(h2, map); gopt_map(d2, map); }
        float *p2 = malloc(n * 4), *e2 = malloc(n * 4), *q = malloc(n * 4);
        float *dp2 = dnew(n * 4), *de2 = dnew(n * 4);
        opt_restore(h2, sd, sz); gopt_restore(d2, sh, sz);
        memcpy(p2, pd, n * 4); memcpy(e2, ed, n * 4);
        gpu_up(dp2, ph, n * 4); gpu_up(de2, eh, n * 4);
        grad(s, n, fix, g, T);
        opt_step(h2, p2, g, e2);        /* host from the device's state: against the device's own next step */
        opt_step(h, ph, g, eh);
        gpu_up(dg, g, n * 4); gopt_step(d, dp, dg, de);
        gpu_up(dg, g, n * 4); gopt_step(d2, dp2, dg, de2);   /* device from the host's state: against the host's own next step */
        gpu_down(q, dp, n * 4);
        const double e1 = rel(p2, q, pd, n);
        gpu_down(q, dp2, n * 4);
        const double e3 = rel(q, ph, pd, n);
        printf("    step %d from the other side's state: host from the device's %.1e, device from the host's %.1e (of the step)\n", T, e1, e3);
        CHECK(e1 < 5e-3 && e3 < 5e-3, "kind %d: the states are not interchangeable", kind);
        opt_close(h); opt_close(h2); gopt_close(d); gopt_close(d2);
        GPU_CK(cudaFree(dp2)); GPU_CK(cudaFree(de2));
        free(sh); free(sd); free(sd2); free(p2); free(e2); free(q);
    }
    GPU_CK(cudaFree(dp)); GPU_CK(cudaFree(dg)); GPU_CK(cudaFree(de));
    free(p0); free(fix); free(g); free(ph); free(eh); free(pd); free(ed);
    return bad;
}
ULTRA_TEST(gopt);

/* the device's standardise + pack and gradient map against wpack.c, the whole net at mixed parameters (weights x 1 +- 0.5, gains
   1 +- 0.5, biases +- 0.2, residual scales +- 1) */
static int test_gpack(void)
{
    if (dev() < 0) return ULTRA_SKIP;
    int bad = 0;
    GPU_CK(cudaSetDevice(dev()));
    ref *r = ref_open(REF_FP4, 5, 0);
    rs = 9;
    for (size_t k = 0; k < r->np; k++) { const double u = ur(); r->p[k] = k < r->nw ? r->p[k] * (float)(1 + u) : k >= r->soff ? (float)(2 * u) : r->p[k] + (float)(r->p[k] == 1 ? u : 0.4 * u); }
    const size_t nw = wpack_woff(r, REF_NCONV), nb = wpack_boff(r, REF_NCONV);
    uint8_t *hw = malloc(2 * nw), *gw = malloc(2 * nw), *dw = dnew(2 * nw);
    float *hb = malloc(nb * 4), *gbias = malloc(nb * 4), *dbias = dnew(nb * 4), *dP = dnew(r->np * 4), *dG = dnew(r->nwq * 4), *dg = dnew(r->np * 4);
    double *dst = dnew(nb * 24), *dgb = dnew(nb * 8);
    double t0 = now();
    wpack(r, r->p, hw, hw + nw, hb);
    const double th = now() - t0;
    gpu_up(dP, r->p, r->np * 4);
    gpu_sync();
    t0 = now();
    for (int i = 0; i < REF_NCONV; i++) {
        const gpack_cv c = gnet_pcv(r, i);
        gpack_fwd(&c, dP, dst + 3 * wpack_boff(r, i), dw + wpack_woff(r, i), dw + nw + wpack_woff(r, i), dbias + wpack_boff(r, i));
    }
    gpu_sync();
    const double td = now() - t0;
    gpu_down(gw, dw, 2 * nw); gpu_down(gbias, dbias, nb * 4);
    size_t nd[2] = {0};
    for (size_t i = 0; i < 2 * nw; i++) nd[i >= nw] += hw[i] != gw[i];
    double be = 0;
    for (size_t i = 0; i < nb; i++) be = fmax(be, fabs((double)hb[i] - gbias[i]));
    printf("  standardise + pack, 44 convs: host %.0f ms, device %.2f ms; bytes that differ: forward %zu, backward-data %zu of %zu each; bias max |diff| %.1e\n",
           1e3 * th, 1e3 * td, nd[0], nd[1], nw, be);
    CHECK(nd[0] <= nw / 1000000 && nd[1] <= nw / 1000000 && be < 1e-6, "the device's packed weights are not the host's");
    /* the gradient map */
    float *G = malloc(r->nwq * 4), *gd = malloc(r->np * 4), *gh = malloc(r->np * 4);
    double *gb = malloc(nb * 8), *gr = calloc(r->np, 8);
    for (size_t i = 0; i < r->nwq; i++) G[i] = (float)(1e-3 * ur());
    for (size_t i = 0; i < nb; i++) gb[i] = 1e-2 * ur();
    t0 = now();
    for (int i = 0; i < REF_NCONV; i++) wpack_grad(r, r->p, i, G + r->cv[i].wo, gb + wpack_boff(r, i), gr);
    const double tgh = now() - t0;
    for (size_t i = 0; i < r->np; i++) gh[i] = (float)gr[i];
    gpu_up(dG, G, r->nwq * 4); gpu_up(dgb, gb, nb * 8);
    GPU_CK(cudaMemset(dg, 0xff, r->np * 4));   /* every value must be written (NaN otherwise) */
    GPU_CK(cudaMemset(dg + r->soff, 0, 32));
    gpu_sync();
    t0 = now();
    for (int i = 0; i < REF_NCONV; i++) {
        const gpack_cv c = gnet_pcv(r, i);
        gpack_grad(&c, dP, dst + 3 * wpack_boff(r, i), dG + r->cv[i].wo, dgb + wpack_boff(r, i), dg);
    }
    gpu_sync();
    const double tgd = now() - t0;
    gpu_down(gd, dg, r->np * 4);
    const double ew = rel(gd, gh, nullptr, r->nw), eo = rel(gd + r->nw, gh + r->nw, nullptr, r->soff - r->nw), es = rel(gd + r->soff, gh + r->soff, nullptr, 8);
    printf("  gradient through the standardisation: host %.0f ms, device %.2f ms; relative L2 difference: weights %.1e, gains and biases %.1e, residual scales %.1e\n",
           1e3 * tgh, 1e3 * tgd, ew, eo, es);
    CHECK(ew < 1e-5 && eo < 1e-5 && es < 1e-5, "the device's mapped gradient is not the host's");
    GPU_CK(cudaFree(dw)); GPU_CK(cudaFree(dbias)); GPU_CK(cudaFree(dP)); GPU_CK(cudaFree(dG)); GPU_CK(cudaFree(dg)); GPU_CK(cudaFree(dst)); GPU_CK(cudaFree(dgb));
    free(hw); free(gw); free(hb); free(gbias); free(G); free(gd); free(gh); free(gb); free(gr);
    ref_close(r);
    return bad;
}
ULTRA_TEST(gpack);

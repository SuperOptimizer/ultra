/* Soft targets (docs/DATA.md 7, "Soft targets in the loader") at the loss and at the net. The loader turns a teacher probability p into
   a draw per window: {ink} with probability p, else {papyrus} (data_targets); the loss kernels are the class-set loss of NETSPEC 4, unchanged.
   Tested here: the draw's expected loss and gradient are the weighted soft cross-entropy's, on the reference (softgrad) and on the
   device (gsoft, with CPU / GPU parity of the loss kernel and of a whole training step on a soft window); a net trained on redrawn
   targets predicts the probability instead of saturating (softfit on the reference, gsoftfit on the device). `ultra softexp` is the
   experiment behind the choice of the draw over a second target channel: the same training with the exact two-term loss. */
#include "lg16.h"
#include "data.h"
#include "ref.h"
#include "net_gpu.h"
#include "gopt.h"
#include "elem.h"
#include "mx.h"
#include "opt.h"
#include "fp.h"
#include <math.h>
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
static double unif(uint64_t *s) { return ((rng(s) >> 11) + 0.5) * 0x1p-53; }
static double gauss(uint64_t *s) { return sqrt(-2 * log(unif(s))) * cos(2 * M_PI * unif(s)); }
static const uint8_t SETS[T_N] = {7, 1, 2, 4, 6, 7};   /* as data.c: the class set of a kind */
static double soft_p(int b) { return (b - 1) / 254.0; }

/* The loss the draw stands for, in double, of logits z[K][V]: a voxel with a soft byte b has the two terms cw_ink p (-log q_ink) and
   cw_papyrus (1 - p) (-log q_papyrus), any other voxel its kind's cw (-log sum over its set); over max(sum of the weights, 1) as NETSPEC 4.
   g (or nullptr): dL/dz [K][V]. skip (or nullptr): voxels that carry no loss (the mask) */
static double soft_ce(const double *z, const uint8_t *kind, const uint8_t *soft, const uint8_t *skip, const double *cw, size_t V, double *g)
{
    double W = 0, L = 0;
    for (size_t v = 0; v < V; v++)
        if (!(skip && skip[v])) W += soft && soft[v] ? cw[T_INK] * soft_p(soft[v]) + cw[T_PAP] * (1 - soft_p(soft[v])) : cw[kind[v]];
    const double nrm = 1 / fmax(W, 1);
    for (size_t v = 0; v < V; v++) {
        double q[REF_K], m = -DBL_MAX, Z = 0;
        for (int k = 0; k < REF_K; k++) m = fmax(m, z[k * V + v]);
        for (int k = 0; k < REF_K; k++) Z += (q[k] = exp(z[k * V + v] - m));
        for (int k = 0; k < REF_K; k++) q[k] /= Z;
        if (g) for (int k = 0; k < REF_K; k++) g[k * V + v] = 0;
        if (skip && skip[v]) continue;
        const int sf = soft && soft[v];
        const double w[2] = {sf ? cw[T_INK] * soft_p(soft[v]) : cw[kind[v]], sf ? cw[T_PAP] * (1 - soft_p(soft[v])) : 0};
        const unsigned S[2] = {sf ? SETS[T_INK] : SETS[kind[v]], SETS[T_PAP]};
        for (int t = 0; t < 2; t++) {
            if (!(w[t] > 0)) continue;
            double P = 0;
            for (int k = 0; k < REF_K; k++) if (S[t] >> k & 1) P += q[k];
            L += w[t] * -log(P);
            if (g) for (int k = 0; k < REF_K; k++) g[k * V + v] += w[t] * (q[k] - (S[t] >> k & 1 ? q[k] / P : 0)) * nrm;
        }
    }
    return L * nrm;
}

/* random logits, kinds and soft bytes (on 6 voxels of 10; among them the ends 1 and 255), and class weights of the size the fragments
   give (docs/DATA.md 6: void 0.15, papyrus 12, ink 255, other material 0.14), so that the weight dither is at work as well */
static const double CWT[T_N] = {0, 0.1456, 12.15, 255, 0.1428, 0};
static void rnd_case(size_t V, uint64_t s, float *lg, uint8_t *kind, uint8_t *soft)
{
    for (size_t i = 0; i < REF_K * V; i++) lg[i] = (float)(2 * gauss(&s));
    for (size_t v = 0; v < V; v++) {
        kind[v] = (uint8_t)(rng(&s) % T_OUT);
        const unsigned u = (unsigned)(rng(&s) % 10), b = (unsigned)(rng(&s) % 320);
        soft[v] = u < 6 ? (uint8_t)(b < 255 ? 1 + b : b < 290 ? 1 : 255) : 0;
        if (soft[v]) kind[v] = T_PAP + (uint8_t)(rng(&s) % 2);   /* what the kind is under a soft byte does not matter */
    }
}
typedef struct { double loss, proj, rel; } drawres;
/* sg, sl, sw: sums over draws of W_d g_d, W_d L_d and W_d (each draw's loss is over its own weight sum W_d; the ratio of the sums has the
   expectation without the ratio's bias) against the analytic loss L and gradient g: relative loss error, the mean gradient's component
   along g over |g|, and its relative L2 distance from g */
static drawres draw_cmp(const double *sg, double sl, double sw, double L, const double *g, size_t n)
{
    double gg = 0, dg = 0, dd = 0;
    for (size_t i = 0; i < n; i++) {
        const double e = sg[i] / sw;
        gg += g[i] * g[i], dg += e * g[i], dd += (e - g[i]) * (e - g[i]);
    }
    return (drawres){fabs(sl / sw - L) / L, dg / gg, sqrt(dd / gg)};
}

/* The reference path. (1) soft_ce's gradient is its loss's derivative: central differences along the gradient, fp64. (2) Over D draws of
   data_targets, ref_loss (the fp32 class-set loss with its MX4 SR gradient, as a training step computes it) has that loss and that
   gradient as its mean: the loss within 1 %, the mean gradient's component along the analytic one within 1 % of 1, and the distance of
   the mean from the analytic gradient falls as 1 / sqrt(D) (64 draws against 16: half; a bias would not fall) */
static int test_softgrad(void)
{
    enum { V = 32768, D0 = 16, D1 = 64 };
    float *lg = malloc(REF_K * V * 4), *gf = malloc((size_t)V * 32 * 4);
    uint8_t *kind = malloc(V), *soft = malloc(V), *set = malloc(V), *wt = malloc(V), *gm = malloc(ref_mxbytes(32, V));
    double *z = malloc(REF_K * V * 8), *z1 = malloc(REF_K * V * 8), *g = malloc(REF_K * V * 8), *sg = calloc(REF_K * V, 8);
    rnd_case(V, 3, lg, kind, soft);
    for (size_t i = 0; i < REF_K * V; i++) z[i] = lg[i];
    const double L = soft_ce(z, kind, soft, nullptr, CWT, V, g);
    double nn = 0, best = DBL_MAX;
    for (size_t i = 0; i < REF_K * V; i++) nn += g[i] * g[i];
    nn = sqrt(nn);
    for (int k = 0; k < 3; k++) {
        const double h = pow(10, -2 - k);
        double sv[2];
        for (int sgn = 0; sgn < 2; sgn++) {
            for (size_t i = 0; i < REF_K * V; i++) z1[i] = z[i] + (sgn ? -h : h) * g[i] / nn;
            sv[sgn] = soft_ce(z1, kind, soft, nullptr, CWT, V, nullptr);
        }
        best = fmin(best, fabs((sv[0] - sv[1]) / (2 * h) - nn) / nn);
    }
    printf("  softgrad: soft cross-entropy %.6f over %d voxels; fp64 central differences along its gradient: relative error %.1e\n", L, V, best);
    int bad = !fp_lt(best, 1e-7);
    double sl = 0, sw = 0;
    drawres r0 = {}, r1 = {};
    for (int d = 0; d < D1; d++) {
        data_targets(CWT, 0x51ed0000 + (uint64_t)d, V, kind, soft, set, wt);
        double W = 0;
        for (size_t v = 0; v < V; v++) W += wt[v];
        const double l = ref_loss(lg, set, wt, V, mx_seed(7, (uint64_t)d, REF_NCONV, 1), gm);
        ref_mxdec(gm, 32, V, gf);
        for (int k = 0; k < REF_K; k++) for (size_t v = 0; v < V; v++) sg[k * V + v] += W * gf[v * 32 + k];
        sl += W * l, sw += W;
        if (d + 1 == D0) r0 = draw_cmp(sg, sl, sw, L, g, REF_K * V);
    }
    r1 = draw_cmp(sg, sl, sw, L, g, REF_K * V);
    printf("  softgrad: mean of the drawn class-set loss (ref_loss, fp32 + SR) against it: %d draws: loss rel %.1e, gradient along %.4f, distance %.3f; "
           "%d draws: loss rel %.1e, along %.4f, distance %.3f (ratio %.2f; 0.50 for pure noise)\n", D0, r0.loss, r0.proj, r0.rel, D1, r1.loss, r1.proj, r1.rel, r1.rel / r0.rel);
    bad += !fp_lt(r1.loss, 0.01) || !fp_lt(fabs(r1.proj - 1), 0.01) || !fp_lt(r1.rel, 0.6 * r0.rel);
    free(lg); free(gf); free(kind); free(soft); free(set); free(wt); free(gm); free(z); free(z1); free(g); free(sg);
    return bad;
}
ULTRA_TEST(softgrad);

/* ---- a window with soft targets: a tilted sheet of material over air; in its core (|d| < 4) squares of 16 voxels in (x, y), on one
   colour of the checkerboard the teacher says 0.3 (byte 77: 76 / 254), on the other 0.7 (byte 179) and the CT is 30 grey levels brighter;
   void beyond |d| > 10, other material between, a zero (mask) corner. Ink and papyrus have the same mass, so their class weights are
   equal and the class-balanced posterior the net is trained towards is the teacher's probability itself. cw: inverse frequency of the
   masses, the rarest at 255, as data_open computes them (nullptr: not wanted). sd 1 is the scene as described; any other seed moves and
   tilts the sheet and shifts the checkerboard (the experiment's fresh window per step) ---- */
enum { SOFT_A = 77, SOFT_B = 179 };
static void scene(const int n[3], uint64_t sd, uint8_t *ct, uint8_t *kind, uint8_t *soft, double *cw)
{
    uint64_t s = sd;
    double cnt[T_N] = {}, mn = DBL_MAX, off = 0, tilt = 0.25;
    int px = 0, py = 0;
    if (sd != 1) off = n[0] * 0.2 * (unif(&s) - 0.5), tilt = 0.7 * (unif(&s) - 0.5), px = (int)(rng(&s) % 32), py = (int)(rng(&s) % 32);
    for (int z = 0; z < n[0]; z++)
        for (int y = 0; y < n[1]; y++)
            for (int x = 0; x < n[2]; x++) {
                const size_t v = ((size_t)z * n[1] + y) * n[2] + x;
                const double d = z - n[0] * 0.5 - off - tilt * (y - n[1] * 0.5), ad = fabs(d);
                const int hi = ((x + px) / 16 + (y + py) / 16) & 1, core = ad < 4, mask = z < 4 && y < 8 && x < 8;
                const int c = (int)(40 + 150 * exp(-d * d / 30) + (double)(rng(&s) % 30)) + 30 * (core && hi);
                ct[v] = mask ? 0 : (uint8_t)(c > 255 ? 255 : c);
                kind[v] = mask ? T_IGN : ad > 10 ? T_VOID : core ? T_PAP : T_MAT;
                soft[v] = !mask && core ? (hi ? SOFT_B : SOFT_A) : 0;
                if (soft[v]) cnt[T_INK] += soft_p(soft[v]), cnt[T_PAP] += 1 - soft_p(soft[v]);
                else cnt[kind[v]]++;
            }
    for (int k = T_VOID; k <= T_MAT; k++) if (cnt[k] > 0 && cnt[k] < mn) mn = cnt[k];
    for (int k = 0; k < T_N && cw; k++) cw[k] = k >= T_VOID && k <= T_MAT && cnt[k] > 0 ? 255 * mn / cnt[k] : 0;
}

typedef struct { double pa, pb, sat, rms, pv, ce, floor, loss0, loss; } fitres;
/* p_ink (bytes / 255) on the soft voxels: its mean where the teacher says 0.3 and where it says 0.7, the share of them at either end
   (p_ink < 0.05 or > 0.95: what a net trained on thresholded targets gives), the RMS distance from the teacher, the mean p_void there */
static void fit_stats(const uint8_t *prob, const uint8_t *soft, size_t V, fitres *r)
{
    double sa = 0, na = 0, sb = 0, nb = 0, st = 0, sq = 0, sv = 0;
    for (size_t v = 0; v < V; v++) {
        if (!soft[v]) continue;
        const double p = prob[2 * V + v] / 255.0;
        if (soft[v] == SOFT_A) sa += p, na++;
        else sb += p, nb++;
        st += p < 0.05 || p > 0.95, sq += (p - soft_p(soft[v])) * (p - soft_p(soft[v])), sv += prob[v] / 255.0;
    }
    r->pa = sa / na, r->pb = sb / nb, r->sat = st / (na + nb), r->rms = sqrt(sq / (na + nb)), r->pv = sv / (na + nb);
}
/* Train on the scene with the targets redrawn every step (data_targets on the step's hash, as the loader redraws them per window).
   gpu < 0: the reference in `mode` with the host optimiser `kind` at rate lr (0: its default); gpu >= 0: the device net and optimiser.
   exact (host only, the experiment): no draw; the two-term loss itself, as two passes whose gradients add (pass 1: every soft voxel {ink}
   with weight b - 1 and every other voxel its set; pass 2: every soft voxel {papyrus} with weight 255 - b), which is the same sum of
   weights as the draw's. Then, and in the drawn run it is compared with (intw), ink and papyrus weigh 254 and the other kinds the nearest
   integer of their class weight on that scale, so that the only difference between the two runs is the draw of the target.
   fresh (host only): every step trains on another scene (seed 1000 seed + step) and the statistics are those of the scene of seed 1, which
   is never trained on: the regime of a real run, where no window comes twice and the net cannot remember a voxel.
   every > 0: a line of the true soft cross-entropy and the statistics every so many steps (host: one more forward) */
static fitres fit(int mode, int gpu, int side, int steps, int kind, double lr, int exact, int intw, int fresh, uint64_t seed, int every)
{
    const int n[3] = {side, side, side};
    const size_t V = (size_t)side * side * side;
    uint8_t *ct = malloc(V), *knd = malloc(V), *soft = malloc(V), *set = malloc(2 * V), *wt = malloc(2 * V), *prob = malloc(REF_K * V), *mask = malloc(V);
    double cw[T_N], *z = malloc(REF_K * V * 8);
    uint8_t *tct = fresh ? malloc(V) : ct, *tk = fresh ? malloc(V) : knd, *ts = fresh ? malloc(V) : soft;   /* the window trained on */
    scene(n, 1, ct, knd, soft, cw);
    if (intw) for (int k = 0; k < T_N; k++) cw[k] = k == T_INK || k == T_PAP ? 254 : cw[k] > 0 ? fmax(1, round(254 * cw[k] / cw[T_INK])) : 0;
    for (size_t v = 0; v < V; v++) mask[v] = !ct[v];
    ref *r = ref_open(mode, seed, 0);
    float *ema = malloc(r->np * 4), *g = malloc(r->np * 4);
    double *ga = exact ? malloc(r->np * 8) : nullptr;
    memcpy(ema, r->p, r->np * 4);
    opt *o = nullptr;
    gnet *gn = nullptr;
    if (gpu >= 0) gn = gnet_open(r, gpu), gnet_opt(gn, kind, r->p, ema);
    else {
        opt_seg seg[REF_NCONV + 1];
        o = opt_open(kind, seg, ref_segs(r, seg), r->np, seed);
        if (lr > 0) opt_lr(o, lr);
    }
    fitres f = {.floor = 0};
    {   /* the least the soft cross-entropy can be: every soft voxel predicted at its probability, everything else certain */
        double W = 0, H = 0;
        for (size_t v = 0; v < V; v++) {
            if (mask[v]) continue;
            const double p = soft[v] ? soft_p(soft[v]) : 0;
            W += soft[v] ? cw[T_INK] * p + cw[T_PAP] * (1 - p) : cw[knd[v]];
            if (soft[v]) H += cw[T_INK] * p * -log(p) + cw[T_PAP] * (1 - p) * -log(1 - p);
        }
        f.floor = H / W;
    }
    const double t0 = now();
    for (int s = 0; s <= steps; s++) {
        if (every > 0 && !gn && (s % every == 0 || s == steps)) {
            ref_infer(r, ct, n, prob);   /* leaves the logits */
            for (size_t i = 0; i < REF_K * V; i++) z[i] = r->logit[i];
            f.ce = soft_ce(z, knd, soft, mask, cw, V, nullptr);
            fit_stats(prob, soft, V, &f);
            printf("    step %4d: soft cross-entropy %.4f (floor %.4f); p_ink where the teacher says 0.3: %.3f, 0.7: %.3f; rms %.3f; %.1f s\n", s, f.ce, f.floor, f.pa, f.pb,
                   f.rms, now() - t0);
            fflush(stdout);
        }
        if (s == steps) break;
        double l;
        if (fresh) scene(n, 1000 * seed + (uint64_t)s, tct, tk, ts, nullptr);
        if (exact) {
            double W[2] = {0, 0}, ls[2];
            for (size_t v = 0; v < V; v++) {
                set[v] = ts[v] ? SETS[T_INK] : SETS[tk[v]], wt[v] = ts[v] ? (uint8_t)(ts[v] - 1) : (uint8_t)cw[tk[v]];
                set[V + v] = ts[v] ? SETS[T_PAP] : 7, wt[V + v] = ts[v] ? (uint8_t)(255 - ts[v]) : 0;
                if (tct[v]) W[0] += wt[v], W[1] += wt[V + v];
            }
            ls[0] = ref_grad(r, tct, set, wt, n, (uint64_t)s);
            memcpy(ga, r->g, r->np * 8);
            ls[1] = ref_grad(r, tct, set + V, wt + V, n, (uint64_t)s + 0x100000);   /* its own SR draws in fp4 */
            for (size_t i = 0; i < r->np; i++) g[i] = (float)((W[0] * ga[i] + W[1] * r->g[i]) / (W[0] + W[1]));
            l = (W[0] * ls[0] + W[1] * ls[1]) / (W[0] + W[1]);
            opt_step(o, r->p, g, ema);
        } else {
            data_targets(cw, seed * 0x9e3779b97f4a7c15ull ^ (uint64_t)s * 0xd6e8feb86659fd93ull, V, tk, ts, set, wt);
            if (gn) l = gnet_grad(gn, nullptr, tct, set, wt, n, (uint64_t)s), gnet_apply(gn);
            else {
                l = ref_grad(r, tct, set, wt, n, (uint64_t)s);
                for (size_t i = 0; i < r->np; i++) g[i] = (float)r->g[i];
                opt_step(o, r->p, g, ema);
            }
        }
        if (!s) f.loss0 = l;
        f.loss = l;
    }
    if (gn) {   /* the masters, not the EMA: a short run */
        gnet_down(gn, r->p, ema);
        gnet_stale(gn);
        gnet_infer(gn, r->p, ct, n, prob);
    } else ref_infer(r, ct, n, prob);
    fit_stats(prob, soft, V, &f);
    for (size_t v = 0; v < V; v++)   /* the mask: probabilities 0 (NETSPEC 5) */
        if (mask[v] && (prob[v] || prob[V + v] || prob[2 * V + v])) f.sat = 1;
    gnet_close(gn);
    opt_close(o);
    ref_close(r);
    if (fresh) free(tct), free(tk), free(ts);
    free(ct); free(knd); free(soft); free(set); free(wt); free(prob); free(mask); free(z); free(ema); free(g); free(ga);
    return f;
}
/* what a fit must show: p_ink near 0.3 and 0.7 on the two populations (their means within TOL of the teacher's), in that order, and
   no voxel pushed to an end. TOL 0.1: a quarter of the gap between the two targets; a net fitted to thresholded targets sits at 0 and 1,
   0.3 away from both */
static int fit_ok(const fitres *f)
{
    const double TOL = 0.1;
    return fp_lt(fabs(f->pa - soft_p(SOFT_A)), TOL) && fp_lt(fabs(f->pb - soft_p(SOFT_B)), TOL) && fp_lt(f->sat, 0.02) && fp_lt(f->pv, 0.05);
}
static void fit_print(const char *what, int steps, const fitres *f)
{
    printf("  %s, %d steps on redrawn targets: loss %.4f -> %.4f (floor %.4f); p_ink where the teacher says 0.3: %.3f, where 0.7: %.3f; rms from the teacher %.3f; "
           "share of soft voxels below 0.05 or above 0.95: %.4f; mean p_void there %.3f\n", what, steps, f->loss0, f->loss, f->floor, f->pa, f->pb, f->rms, f->sat, f->pv);
}
/* the reference in fp4 on a 32^3 scene, AdamW 3e-4 as refoverfit */
static int test_softfit(void)
{
    const fitres f = fit(REF_FP4, -1, 32, 80, 0, 3e-4, 0, 0, 0, 1, 0);
    fit_print("softfit: reference fp4 32^3", 80, &f);
    return !fit_ok(&f);
}
ULTRA_TEST(softfit);
/* the device net and its optimiser (adaptive Muon, as a training run) on a 64^3 scene. 300 steps: its step size warms up over the first
   45 (goverfit), and after 150 the 0.7 population still sits at 0.63-0.66 over three seeds (0.645-0.66 after 300; `ultra softexp --gpu`) */
static int test_gsoftfit(void)
{
    GPU_TEST_DEV(dev);
    const fitres f = fit(REF_FP4, dev, 64, 300, 2, 0, 0, 0, 0, 1, 0);
    fit_print("gsoftfit: device 64^3", 300, &f);
    return !fit_ok(&f);
}
ULTRA_TEST(gsoftfit);

/* ---- CPU / GPU parity on soft targets ---- */
static void *up(const void *h, size_t bytes) { void *d = gpu_alloc(bytes); gpu_up(d, h, bytes); return d; }
static double relerr(const double *a, const double *b, size_t n)
{
    double d = 0, s = 0;
    for (size_t i = 0; i < n; i++) d += (a[i] - b[i]) * (a[i] - b[i]), s += b[i] * b[i];
    return s > 0 ? sqrt(d / s) : sqrt(d);
}
/* (1) the loss kernel on drawn soft windows: setloss against ref_loss, draw by draw (the loss within 1e-6; a gradient byte may differ
   where the fp32 value sits on an SR boundary of the double one, as test loss allows), and the device's mean over the draws against the
   analytic soft cross-entropy, as softgrad. (2) a whole training step on the scene with drawn targets and parameters off their initial
   values: gnet_grad against ref_grad in fp4: the loss within 1e-6, dL/dP no farther from the reference's than the reference's own
   gradient moves between two SR draws (gparity's criterion) */
static int test_gsoft(void)
{
    GPU_TEST_DEV(dev);
    enum { V = 32768, D = 32 };
    float *lg = malloc(REF_K * V * 4), *gf = malloc((size_t)V * 32 * 4);
    uint8_t *kind = malloc(V), *soft = malloc(V), *set = malloc(V), *wt = malloc(V), *want = malloc(ref_mxbytes(32, V)), *got = malloc(ref_mxbytes(32, V));
    double *z = malloc(REF_K * V * 8), *g = malloc(REF_K * V * 8), *sg = calloc(REF_K * V, 8), sl = 0, sw = 0, lworst = 0;
    rnd_case(V, 3, lg, kind, soft);
    uint16_t *l16 = malloc(REF_K * V * 2);   /* setloss reads the net's fp16 logit planes (lg16.h): every side gets those values */
    for (size_t i = 0; i < REF_K * V; i++) lg[i] = lg16_to_f32(l16[i] = lg16_from_f32(lg[i]));
    for (size_t i = 0; i < REF_K * V; i++) z[i] = lg[i];
    const double L = soft_ce(z, kind, soft, nullptr, CWT, V, g);
    size_t gd = 0;
    gpu_open(dev, (size_t)1 << 28);
    const uint16_t *dl = up(l16, REF_K * V * 2);
    free(l16);
    uint8_t *dg = gpu_alloc(ref_mxbytes(32, V));
    for (int d = 0; d < D; d++) {
        data_targets(CWT, 0x51ed0000 + (uint64_t)d, V, kind, soft, set, wt);
        double W = 0;
        for (size_t v = 0; v < V; v++) W += wt[v];
        const uint32_t seed = mx_seed(7, (uint64_t)d, REF_NCONV, 1);
        const double lr = ref_loss(lg, set, wt, V, seed, want);
        const size_t mark = gpu_mark();
        const double ld = setloss(dl, up(set, V), up(wt, V), V, seed, dg);
        gpu_reset(mark);
        gpu_down(got, dg, ref_mxbytes(32, V));
        for (size_t i = 0; i < ref_mxbytes(32, V); i++) gd += got[i] != want[i];
        lworst = fmax(lworst, fp_isfinite(ld) ? fabs(ld - lr) / lr : 1);
        ref_mxdec(got, 32, V, gf);
        for (int k = 0; k < REF_K; k++) for (size_t v = 0; v < V; v++) sg[k * V + v] += W * gf[v * 32 + k];
        sl += W * ld, sw += W;
    }
    gpu_close();
    const drawres r = draw_cmp(sg, sl, sw, L, g, REF_K * V);
    printf("  gsoft: loss kernel on %d drawn soft windows of %d voxels: setloss against ref_loss: worst rel %.1e, %zu of %zu gradient bytes differ; the device's "
           "mean against the soft cross-entropy: loss rel %.1e, gradient along %.4f, distance %.3f\n", D, V, lworst, gd, (size_t)D * ref_mxbytes(32, V), r.loss, r.proj, r.rel);
    int bad = !fp_lt(lworst, 1e-6) || gd > D * (4 + V / 10000) || !fp_lt(r.loss, 0.01) || !fp_lt(fabs(r.proj - 1), 0.015);
    free(lg); free(gf); free(kind); free(soft); free(set); free(wt); free(want); free(got); free(z); free(g); free(sg);
    /* (2) */
    const int n[3] = {32, 64, 64};
    const size_t Vn = (size_t)n[0] * n[1] * n[2];
    uint8_t *ct = malloc(Vn), *knd = malloc(Vn), *sf = malloc(Vn), *st = malloc(Vn), *w = malloc(Vn);
    double cw[T_N];
    scene(n, 1, ct, knd, sf, cw);
    data_targets(cw, 99, Vn, knd, sf, st, w);
    size_t nsoft = 0, nink = 0;
    for (size_t v = 0; v < Vn; v++) nsoft += sf[v] != 0, nink += sf[v] && st[v] == SETS[T_INK];
    ref *R = ref_open(REF_FP4, 21, 0), *Q = ref_open(REF_FP4, 21, 0);
    uint64_t zz = 21;
    for (size_t k = 0; k < R->np; k++) {   /* as gparity's mixed parameters */
        const double u = (double)(rng(&zz) >> 11) * 0x1p-53 - 0.5;
        R->p[k] = Q->p[k] = k < R->nw ? R->p[k] * (float)(1 + u) : k >= R->soff ? (float)(2 * u) : R->p[k] + (float)(R->p[k] == 1 ? u : 0.4 * u);
    }
    const double lr = ref_grad(R, ct, st, w, n, 2);
    gnet *gn = gnet_open(Q, dev);
    const double lgp = gnet_grad(gn, Q->p, ct, st, w, n, 2);
    const double ge = relerr(Q->g, R->g, R->np);
    double *g0 = malloc(R->np * 8);
    memcpy(g0, R->g, R->np * 8);
    ref_grad(R, ct, st, w, n, 3);
    const double noise = relerr(R->g, g0, R->np);
    printf("  gsoft: training step on a %dx%dx%d soft window (%zu soft voxels, %zu drawn ink): loss gpu %.9g ref %.9g (rel %.1e); dL/dP rel %.2e (the reference's "
           "own SR noise: %.2e)\n", n[0], n[1], n[2], nsoft, nink, lgp, lr, fabs(lgp - lr) / fabs(lr), ge, noise);
    bad += !fp_lt(fabs(lgp - lr), 1e-6 * fabs(lr)) || !fp_le(ge, noise) || R->bad || Q->bad || !nink || nink == nsoft;
    gnet_close(gn);
    ref_close(R); ref_close(Q);
    free(g0); free(ct); free(knd); free(sf); free(st); free(w);
    return bad;
}
ULTRA_TEST(gsoft);

/* the experiment: the drawn target against the exact two-term loss, the same scene, seeds, optimiser and weights (see fit) */
static int softexp(int argc, char **argv)
{
    int side = 32, steps = 120, seeds = 2, every = 20, kind = 0, modes = 3, gpu = -1, fresh = 0;
    double lr = 3e-4;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--side")) side = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--steps")) steps = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--seeds")) seeds = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--every")) every = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--opt")) kind = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--lr")) lr = atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--modes")) modes = atoi(argv[i + 1]);   /* bit 0 fp32, bit 1 fp4 */
        else if (!strcmp(argv[i], "--fresh")) fresh = atoi(argv[i + 1]);   /* 1: another scene every step, statistics on one never trained on */
        else if (!strcmp(argv[i], "--gpu")) gpu = atoi(argv[i + 1]);       /* the device net and optimiser on drawn targets (gsoftfit at any size and length) */
        else { fprintf(stderr, "softexp: unknown option %s\n", argv[i]); return 2; }
    }
    for (int s = 1; s <= seeds && gpu >= 0; s++) {
        const fitres f = fit(REF_FP4, gpu, side, steps, 2, 0, 0, 0, 0, (uint64_t)s, 0);
        char what[64];
        snprintf(what, sizeof what, "softexp device %d^3 seed %d", side, s);
        fit_print(what, steps, &f);
    }
    for (int m = REF_F32; m <= REF_FP4 && gpu < 0; m++)
        for (int s = 1; s <= seeds && (modes >> (m - REF_F32) & 1); s++)
            for (int exact = 0; exact < 2; exact++) {
                printf("softexp %s seed %d %s:\n", m == REF_F32 ? "fp32" : "fp4", s, exact ? "exact two-term loss" : "drawn target");
                const fitres f = fit(m, -1, side, steps, kind, lr, exact, 1, fresh, (uint64_t)s, every);
                printf("softexp %s seed %d %-19s: soft cross-entropy %.4f (floor %.4f, excess %.4f); p_ink %.3f / %.3f; rms %.3f; ends %.4f\n", m == REF_F32 ? "fp32" : "fp4",
                       s, exact ? "exact two-term loss" : "drawn target", f.ce, f.floor, f.ce - f.floor, f.pa, f.pb, f.rms, f.sat);
            }
    return 0;
}
ULTRA_CMD(softexp, softexp, "soft targets on the CPU reference, drawn target against the exact two-term loss: --side 32 --steps 120 --seeds 2 --every 20 --opt 0 --lr 3e-4 --modes 3 --fresh 0 | --gpu G --side 64 --steps 150 (drawn only)");

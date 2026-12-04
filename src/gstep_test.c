/* Tests and timing of the step in parts (net_gpu.h, docs/SSL.md 4a): gradients summed over arenas (gaccum), a packed crop against
   the crop alone (gtile), the taps and their gradients against the CPU reference (gtap; reftap: the reference's own injection
   against a numerical fp64 derivative), the teacher (gteacher); sbench: what the parts cost against a plain step. */
#include "net_gpu.h"
#include "arena.h"
#include "elem.h"
#include "gopt.h"
#include "mx.h"
#include "ultra.h"
#include <cuda_runtime_api.h>
#include <float.h>
#include <math.h>
#include "opt_k.h"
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
static double uni(uint64_t *s) { return (double)(rng(s) >> 11) * 0x1p-53 - 0.5; }
static size_t vol(const int n[3]) { return (size_t)n[0] * n[1] * n[2]; }
static size_t cells(const int n[3], int l) { return (size_t)(n[0] >> l) * (n[1] >> l) * (n[2] >> l); }
/* a window with structure (net_gpu_test.c's): a tilted sheet over air, noise, a zero corner and a zero column with one live voxel;
   random class sets and weights, weight 0 in the mask */
static void window(const int n[3], uint64_t s, uint8_t *ct, uint8_t *set, uint8_t *wt)
{
    for (int z = 0; z < n[0]; z++)
        for (int y = 0; y < n[1]; y++)
            for (int x = 0; x < n[2]; x++) {
                const size_t v = ((size_t)z * n[1] + y) * n[2] + x;
                const double d = fabs(z - n[0] * 0.5 - 0.3 * (y - n[1] * 0.5) - 0.2 * sin(x * 0.2) * 4);
                const int c = (int)(40 + 150 * exp(-d * d / 30) + (double)(rng(&s) % 40));
                const int cy = n[1] > 32 ? 32 : n[1] / 2, cx = n[2] > 32 ? 32 : n[2] / 2;
                const int mk = (z < 4 && y < 8 && x < 8) || (y >= n[1] - cy && x >= n[2] - cx && !(z == n[0] - 3 && y == n[1] - 5 && x == n[2] - 9));
                ct[v] = mk ? 0 : (uint8_t)(c > 255 ? 255 : c);
                set[v] = (uint8_t)(1 + rng(&s) % 7);
                wt[v] = !mk && rng(&s) % 5 ? (uint8_t)(rng(&s) % 256) : 0;
            }
}
/* parameters off their initial values (gparity's mix): residual convs live, fp32 sums inexact */
static void mixp(ref *r, uint64_t z)
{
    for (size_t k = 0; k < r->np; k++) {
        const double u = uni(&z);
        r->p[k] = k < r->nw ? r->p[k] * (float)(1 + u) : k >= r->soff ? (float)(2 * u) : r->p[k] + (float)(r->p[k] == 1 ? u : 0.4 * u);
    }
}
static double relerr(const double *a, const double *b, size_t n)   /* |a - b| / |b| (L2) */
{
    double d = 0, s = 0;
    for (size_t i = 0; i < n; i++) d += (a[i] - b[i]) * (a[i] - b[i]), s += b[i] * b[i];
    return s > 0 ? sqrt(d / s) : sqrt(d);
}
static double norm2(const double *a, size_t n) { double s = 0; for (size_t i = 0; i < n; i++) s += a[i] * a[i]; return sqrt(s); }
static void *dmal(size_t bytes) { void *p; GPU_CK(cudaMalloc(&p, bytes ? bytes : 1)); return p; }
/* the tap of a level on the host */
static float *htap(gnet *g, int level)
{
    const size_t b = cells(g->n, level) * gnet_tap_ch(g, level) * 4;
    float *d = dmal(b), *h = malloc(b);
    gnet_tap(g, level, d);
    gpu_down(h, d, b);
    GPU_CK(cudaFree(d));
    return h;
}
static void tapgrad(gnet *g, int level, const float *h)
{
    const size_t b = cells(g->n, level) * gnet_tap_ch(g, level) * 4;
    float *d = dmal(b);
    gpu_up(d, h, b);
    gnet_tap_grad(g, level, d);
    gpu_sync();
    GPU_CK(cudaFree(d));
}
/* fp32 tensors [cells][C]: values that differ; the worst |diff| over the amax of want's 32-channel block */
typedef struct { size_t n, nd; double worst; } cmpr;
static cmpr cmpf(const float *got, const float *want, size_t n)
{
    cmpr r = {n, 0, 0};
    for (size_t i = 0; i < n; i += 32) {
        float m = 0;
        for (int c = 0; c < 32; c++) m = fmaxf(m, fabsf(want[i + c]));
        for (int c = 0; c < 32; c++)
            if (!fp_isfinite(got[i + c]) || got[i + c] != want[i + c]) {
                r.nd++;
                r.worst = fmax(r.worst, fp_isfinite(got[i + c]) ? fabs((double)got[i + c] - want[i + c]) / (m > 0 ? m : 1) : DBL_MAX);
            }
    }
    return r;
}
static float *devg(gnet *g) { float *h = malloc(g->r->np * 4); gpu_down(h, g->dg, g->r->np * 4); return h; }

/* ---------------- gaccum: the gradient accumulated over two arenas is the sum of the two alone ----------------
   Device path, two windows of different shapes. The same calls with the same seeds on one device give the same gradients, so the
   accumulated one is the fp32 sum of the two: within 1e-6 of it (L2; measured 0, bit for bit). Against the CPU reference's sum the
   yardstick is the reference against itself with other SR draws (gparity). And the step taken on the sum moves the parameters. */
static int test_gaccum(void)
{
    GPU_TEST_DEV(dev);
    const int na[3] = {64, 32, 32}, nb[3] = {32, 64, 64};
    const uint64_t sa = 5, sb = 5 + (1ull << 40);
    uint8_t *ct[2], *set[2], *wt[2];
    for (int k = 0; k < 2; k++) {
        const size_t V = vol(k ? nb : na);
        ct[k] = malloc(V), set[k] = malloc(V), wt[k] = malloc(V);
        window(k ? nb : na, 21 + (uint64_t)k, ct[k], set[k], wt[k]);
    }
    ref *r = ref_open(REF_FP4, 7, 0), *R = ref_open(REF_FP4, 7, 0);
    mixp(r, 3);
    memcpy(R->p, r->p, r->np * 4);
    const size_t np = r->np;
    gnet *g = gnet_open(r, dev);
    gnet_opt(g, 2, r->p, r->p);
    const double la = gnet_grad(g, nullptr, ct[0], set[0], wt[0], na, sa);
    float *ga = devg(g);
    const double lb = gnet_grad(g, nullptr, ct[1], set[1], wt[1], nb, sb);
    float *gb = devg(g);
    gnet_grad_accum(g, GA_BEGIN);
    const double la2 = gnet_grad(g, nullptr, ct[0], set[0], wt[0], na, sa);
    gnet_grad_accum(g, GA_ADD);
    const double lb2 = gnet_grad(g, nullptr, ct[1], set[1], wt[1], nb, sb);
    gnet_grad_accum(g, GA_ADD);
    gnet_grad_accum(g, GA_END);
    float *gs = devg(g);
    double *sum = malloc(np * 8), *acc = malloc(np * 8), *rs = malloc(np * 8), *rn = malloc(np * 8);
    size_t nd = 0;
    for (size_t i = 0; i < np; i++) sum[i] = (double)ga[i] + gb[i], acc[i] = gs[i], nd += gs[i] != (float)sum[i];
    const double e = relerr(acc, sum, np);
    /* the reference's sum, and its own SR noise (the same sum with the draws of other steps) */
    for (int pass = 0; pass < 2; pass++) {
        double *d = pass ? rn : rs;
        ref_grad(R, ct[0], set[0], wt[0], na, sa + (uint64_t)pass);
        memcpy(d, R->g, np * 8);
        ref_grad(R, ct[1], set[1], wt[1], nb, sb + (uint64_t)pass);
        for (size_t i = 0; i < np; i++) d[i] += R->g[i];
    }
    const double er = relerr(acc, rs, np), noise = relerr(rn, rs, np);
    float *p0 = malloc(np * 4), *p1 = malloc(np * 4), *ema = malloc(np * 4);
    gnet_down(g, p0, ema);
    const int took = gnet_apply(g);
    gnet_down(g, p1, ema);
    size_t moved = 0;
    for (size_t i = 0; i < np; i++) moved += p0[i] != p1[i];
    printf("  arenas %dx%dx%d + %dx%dx%d, %d added: losses %.6f %.6f (alone %.6f %.6f); accumulated against the sum of singles: rel %.2e, %zu of %zu values differ; "
           "against the reference's sum: rel %.2e (the reference's own SR noise %.2e); the step on the sum: %s, %zu parameters moved\n",
           na[0], na[1], na[2], nb[0], nb[1], nb[2], g->nacc, la2, lb2, la, lb, e, nd, np, er, noise, took ? "taken" : "SKIPPED", moved);
    const int bad = !fp_le(e, 1e-6) || !fp_le(fabs(la2 - la), 1e-9 * la) || !fp_le(fabs(lb2 - lb), 1e-9 * lb) || !fp_le(er, noise) || !took || moved < np / 2 || g->nacc != 2;
    gnet_close(g);
    ref_close(r); ref_close(R);
    for (int k = 0; k < 2; k++) { free(ct[k]); free(set[k]); free(wt[k]); }
    free(ga); free(gb); free(gs); free(sum); free(acc); free(rs); free(rn); free(p0); free(p1); free(ema);
    return bad;
}
ULTRA_TEST(gaccum);

/* ---------------- gtile: a crop packed into an arena against the same crop alone ----------------
   Two crops of one size, packed by arena_pack (the second at a non-zero origin behind the separator). Forward: the taps of levels
   5, 3 and 0 of each crop's cells are the crop's own (RN activations: the same bytes but for a conv sum the tensor cores order
   differently, gparity's local tolerance), and the separator's cells are skipped. Backward: the arena's loss and gradient are the
   weight-sum mix of the crops' own (one normalisation over the arena, NETSPEC 4); the SR keys of a packed crop differ (they hold
   the voxel index), so the yardstick is the mix of the crops alone against itself with other draws. Control: the same two crops
   abutting, without the separator, do differ in the forward. */
typedef struct { double loss, *g; float *t[3]; uint8_t *mk; } trun;
static const int TL[3] = {5, 3, 0};
static trun tile_run(gnet *g, ref *r, const uint8_t *ct, const uint8_t *set, const uint8_t *wt, const int n[3], uint64_t step, int bwd)
{
    trun t = {0};
    gnet_fwd(g, r->p, ct, set, wt, n, step, -1);
    for (int k = 0; k < 3; k++) t.t[k] = htap(g, TL[k]);
    uint8_t *d = dmal(cells(n, 5));
    gnet_tap_mask(g, 5, d);
    t.mk = malloc(cells(n, 5));
    gpu_down(t.mk, d, cells(n, 5));
    GPU_CK(cudaFree(d));
    if (!bwd) return t;
    t.loss = gnet_bwd(g);
    t.g = malloc(r->np * 8);
    memcpy(t.g, r->g, r->np * 8);
    return t;
}
static void tfree(trun *t) { free(t->g); free(t->mk); for (int k = 0; k < 3; k++) free(t->t[k]); }
static int test_gtile(void)
{
    GPU_TEST_DEV(dev);
    const uint64_t step = 9;
    acrop c[2] = {{{64, 64, 32}}, {{64, 64, 32}}};
    int an[2][3];
    if (arena_pack(c, 2, (size_t)1 << 30, an) != 1) return 1;
    const size_t V = vol(c[0].n), VA = vol(an[0]);
    ref *r = ref_open(REF_FP4, 13, 0);
    mixp(r, 4);
    const size_t np = r->np;
    gnet *g = gnet_open(r, dev);
    uint8_t *ct[2], *set[2], *wt[2], *act = calloc(VA, 1), *aset = malloc(VA), *awt = calloc(VA, 1);
    memset(aset, 7, VA);
    double W[2] = {0, 0};
    trun one[2], two[2];
    for (int k = 0; k < 2; k++) {
        ct[k] = malloc(V), set[k] = malloc(V), wt[k] = malloc(V);
        window(c[k].n, 31 + (uint64_t)k, ct[k], set[k], wt[k]);
        for (size_t v = 0; v < V; v++) W[k] += wt[k][v];
        arena_put(act, an[0], ct[k], c[k].n, c[k].o);
        arena_put(aset, an[0], set[k], c[k].n, c[k].o);
        arena_put(awt, an[0], wt[k], c[k].n, c[k].o);
        one[k] = tile_run(g, r, ct[k], set[k], wt[k], c[k].n, step, 1);
        two[k] = tile_run(g, r, ct[k], set[k], wt[k], c[k].n, step + 1, 1);
    }
    trun ar = tile_run(g, r, act, aset, awt, an[0], step, 1);
    /* forward: each crop's cells of the arena's taps */
    int bad = 0;
    size_t tot = 0, totd = 0, sep = 0, sepm = 0;
    double worst = 0;
    printf("  crops %dx%dx%d at (%d %d %d) and (%d %d %d) of arena %dx%dx%d\n", c[0].n[0], c[0].n[1], c[0].n[2], c[0].o[0], c[0].o[1], c[0].o[2], c[1].o[0], c[1].o[1], c[1].o[2],
           an[0][0], an[0][1], an[0][2]);
    for (int k = 0; k < 2; k++)
        for (int j = 0; j < 3; j++) {
            const int C = gnet_tap_ch(g, TL[j]);
            const size_t nv = cells(c[k].n, TL[j]) * C;
            float *sub = malloc(nv * 4);
            arena_tap(ar.t[j], an[0], TL[j], C, c[k].n, c[k].o, sub);
            const cmpr q = cmpf(sub, one[k].t[j], nv);
            printf("  crop %d level %d (%d channels): %zu of %zu values differ from the crop alone, worst %.3f of the block amax\n", k, TL[j], C, q.nd, q.n, q.worst);
            tot += q.n, totd += q.nd, worst = fmax(worst, q.worst);
            free(sub);
        }
    for (size_t i = 0; i < cells(an[0], 5); i++) {   /* the cells of no crop are skipped */
        const int z = (int)(i / ((an[0][1] >> 5) * (an[0][2] >> 5))) << 5, y = (int)(i / (an[0][2] >> 5) % (an[0][1] >> 5)) << 5, x = (int)(i % (an[0][2] >> 5)) << 5;
        int in = 0;
        for (int k = 0; k < 2; k++) in |= z >= c[k].o[0] && z < c[k].o[0] + c[k].n[0] && y >= c[k].o[1] && y < c[k].o[1] + c[k].n[1] && x >= c[k].o[2] && x < c[k].o[2] + c[k].n[2];
        if (!in) sep++, sepm += ar.mk[i] != 0;
    }
    bad |= totd > 4 + tot / 100000 || worst > 0.34 || sep == 0 || sepm != sep;
    /* backward: the weight-sum mix of the crops alone */
    double *mix = malloc(np * 8), *mix2 = malloc(np * 8);
    for (size_t i = 0; i < np; i++) {
        mix[i] = (W[0] * one[0].g[i] + W[1] * one[1].g[i]) / (W[0] + W[1]);
        mix2[i] = (W[0] * two[0].g[i] + W[1] * two[1].g[i]) / (W[0] + W[1]);
    }
    const double lmix = (W[0] * one[0].loss + W[1] * one[1].loss) / (W[0] + W[1]), e = relerr(ar.g, mix, np), noise = relerr(mix2, mix, np);
    printf("  %zu separator cells of the coarsest grid, %zu skipped; loss %.9f, the crops' weight-sum mix %.9f (rel %.1e); dL/dP against the mix: rel %.3e "
           "(the mix against itself with other SR draws: %.3e)\n", sep, sepm, ar.loss, lmix, fabs(ar.loss - lmix) / lmix, e, noise);
    /* 1.1: two independent draws on either side (the arena's and the mix's; the mix's and its twin's), each of 54 M values: the
       ratio is 1 but for the two sides' sampling (measured 1.00); a gradient leaking between the crops would add to it */
    bad |= !fp_le(fabs(ar.loss - lmix), 1e-6 * lmix) || !fp_le(e, 1.1 * noise);
    /* control: no separator */
    const int bn[3] = {c[0].n[0], c[0].n[1], 2 * c[0].n[2]}, bo[3] = {0, 0, c[0].n[2]};
    uint8_t *bct = calloc(vol(bn), 1);
    arena_put(bct, bn, ct[0], c[0].n, (int[3]){0, 0, 0});
    arena_put(bct, bn, ct[1], c[1].n, bo);
    trun ab = tile_run(g, r, bct, bct, bct, bn, step, 0);
    const int C5 = gnet_tap_ch(g, 5);
    float *sub = malloc(cells(c[0].n, 5) * C5 * 4);
    arena_tap(ab.t[0], bn, 5, C5, c[0].n, (int[3]){0, 0, 0}, sub);
    const cmpr q = cmpf(sub, one[0].t[0], cells(c[0].n, 5) * C5);
    printf("  control, the crops abutting (no separator): %zu of %zu bottleneck values of crop 0 differ, worst %.3f\n", q.nd, q.n, q.worst);
    bad |= q.nd < q.n / 10;   /* the test can tell */
    free(sub); free(bct); free(mix); free(mix2); free(act); free(aset); free(awt);
    tfree(&ar); tfree(&ab);
    for (int k = 0; k < 2; k++) { tfree(&one[k]); tfree(&two[k]); free(ct[k]); free(set[k]); free(wt[k]); }
    gnet_close(g);
    ref_close(r);
    return bad;
}
ULTRA_TEST(gtile);

/* ---------------- reftap: the reference's tap gradient against a numerical derivative (fp64) ----------------
   L' = L + sum_l <c_l, d_l> for fixed random c_5, c_3, c_1: dL'/dd_l = dL/dd_l + c_l, which is what tg[l] = c_l makes ref_grad
   compute. Directional derivative along the analytic gradient per parameter group, as refgrad. */
static double tapterm(const ref *r, float *const c[6])
{
    double s = 0;
    for (int l = 1; l < 6; l++) {
        if (!c[l]) continue;
        const ref_t *t = &r->a[ref_tap(r, l)];
        const double *d = t->f;
        for (size_t i = 0; i < t->V * t->C; i++) s += (double)c[l][i] * d[i];
    }
    return s;
}
static int test_reftap(void)
{
    const int n[3] = {32, 32, 32};
    enum { V = 32 * 32 * 32 };
    static uint8_t ct[V], set[V], wt[V];
    window(n, 5, ct, set, wt);
    ref *r = ref_open(REF_F64, 11, 0);
    uint64_t z = 12;
    mixp(r, 12);
    ref_sync(r);
    float *c[6] = {0};
    for (int l = 1; l < 6; l += 2) {
        const size_t m = cells(n, l) * r->cv[ref_tap(r, l)].co;
        c[l] = malloc(m * 4);
        for (size_t i = 0; i < m; i++) c[l][i] = (float)(uni(&z) * 2e-2 / sqrt((double)m));   /* about the head loss's own gradient there */
        r->tg[l] = c[l];
    }
    ref_grad(r, ct, set, wt, n, 0);
    double *an = malloc(r->np * 8), *p0 = malloc(r->np * 8);
    memcpy(an, r->g, r->np * 8);
    memcpy(p0, r->pd, r->np * 8);
    for (int l = 0; l < 6; l++) r->tg[l] = nullptr;
    ref_grad(r, ct, set, wt, n, 0);
    const double share = relerr(an, r->g, r->np);   /* how much of the gradient the taps are */
    static const int cs[] = {0, 1, 6, 11, 12, 27, 28, 30, 33, 34, 37, 39, 40, 43};
    enum { NC = sizeof cs / sizeof *cs };
    int bad = 0, probes = 0;
    double worst = 0;
    for (int j = 0; j <= NC; j++)
        for (int kind = 0; kind < (j < NC ? 3 : 1); kind++) {
            size_t a, e;
            if (j == NC) { a = r->soff; e = r->np; }
            else {
                const refcv *cv = &r->cv[cs[j]];
                a = kind == 0 ? cv->w : kind == 1 ? cv->b : cv->g;
                e = a + (kind ? (size_t)cv->rows : (size_t)cv->co * 27 * cv->ci);
            }
            const double nn = norm2(an + a, e - a);
            double best = DBL_MAX, bfd = 0;
            for (int k = 0; k < 4 && nn > 0; k++) {
                const double h = pow(10, -4 - k);
                double sv[2];
                for (int sg = 0; sg < 2; sg++) {
                    for (size_t i = a; i < e; i++) r->pd[i] = p0[i] + (sg ? -h : h) * an[i] / nn;
                    sv[sg] = ref_eval(r, ct, set, wt, n);
                    sv[sg] += tapterm(r, c);
                }
                const double fd = (sv[0] - sv[1]) / (2 * h), err = fabs(fd - nn) / nn;
                if (err < best) { best = err; bfd = fd; }
            }
            memcpy(r->pd + a, p0 + a, (e - a) * 8);
            probes++;
            worst = fmax(worst, best);
            const int fail = !fp_lt(best, 3e-4);   /* refgrad's bound */
            bad += fail;
            if (fail) fprintf(stderr, "  conv %d %c: |g| %.9g fd %.9g rel %.1e\n", j < NC ? cs[j] : -1, j == NC ? 's' : "Wbg"[kind], nn, bfd, best);
        }
    printf("  reftap: fp64 32^3, tap gradients at levels 5, 3, 1 (they change the gradient by %.2f of itself); %d groups, worst relative error %.2e\n", share, probes, worst);
    bad |= !fp_lt(0.05, share);
    for (int l = 0; l < 6; l++) free(c[l]);
    free(an); free(p0);
    ref_close(r);
    return bad;
}
ULTRA_TEST(reftap);

/* ---------------- gtap: taps and tap gradients on the device against the CPU reference (FP4) ----------------
   Forward: the taps of levels 5, 3, 1, 0 and their skip masks against ref.c's stored tensors (gparity's end-to-end activations:
   the same bytes but for rare one-step moves). Backward, host path (r->g): (a) tap gradients only (weights 0), (b) the head loss
   and tap gradients of about its size; each against ref_grad with tg, the yardstick the reference's own SR noise. A forward
   stopped at level 5 and at level 3 against the whole net with weights 0: the same gradient before the stop, zero after. */
static double *grun(gnet *g, ref *r, const uint8_t *ct, const uint8_t *set, const uint8_t *wt, const int n[3], uint64_t step, int lev, float *const c[6], double sc, double *loss)
{
    gnet_fwd(g, r->p, ct, set, wt, n, step, lev);
    for (int l = 1; l < 6; l++) {
        if (!c[l]) continue;
        const size_t m = cells(n, l) * gnet_tap_ch(g, l);
        float *s = malloc(m * 4);
        for (size_t i = 0; i < m; i++) s[i] = (float)(sc * c[l][i]);
        tapgrad(g, l, s);
        free(s);
    }
    const double L = gnet_bwd(g);
    if (loss) *loss = L;
    double *d = malloc(r->np * 8);
    memcpy(d, r->g, r->np * 8);
    return d;
}
static double *rrun(ref *R, const uint8_t *ct, const uint8_t *set, const uint8_t *wt, const int n[3], uint64_t step, float *const c[6], double sc, double *loss)
{
    float *s[6] = {0};
    for (int l = 1; l < 6; l++) {
        if (!c[l]) continue;
        const size_t m = cells(n, l) * R->cv[ref_tap(R, l)].co;
        s[l] = malloc(m * 4);
        for (size_t i = 0; i < m; i++) s[l][i] = (float)(sc * c[l][i]);
        R->tg[l] = s[l];
    }
    const double L = ref_grad(R, ct, set, wt, n, step);
    if (loss) *loss = L;
    double *d = malloc(R->np * 8);
    memcpy(d, R->g, R->np * 8);
    for (int l = 1; l < 6; l++) { free(s[l]); R->tg[l] = nullptr; }
    return d;
}
static int test_gtap(void)
{
    GPU_TEST_DEV(dev);
    const int n[3] = {64, 32, 96};
    const size_t V = vol(n);
    const uint64_t step = 4;
    uint8_t *ct = malloc(V), *set = malloc(V), *wt = malloc(V), *w0 = calloc(V, 1);
    window(n, 41, ct, set, wt);
    ref *R = ref_open(REF_FP4, 17, 0), *Q = ref_open(REF_FP4, 17, 0);
    mixp(R, 6);
    memcpy(Q->p, R->p, R->np * 4);
    const size_t np = R->np;
    gnet *g = gnet_open(Q, dev);
    gnet_taps(g, 1 << 5 | 1 << 3);
    uint64_t z = 8;
    float *c[6] = {0}, *c5[6] = {0};
    for (int l = 3; l < 6; l += 2) {
        const size_t m = cells(n, l) * gnet_tap_ch(g, l);
        c[l] = malloc(m * 4);
        for (size_t i = 0; i < m; i++) c[l][i] = (float)uni(&z);
    }
    c5[5] = c[5];
    float *none[6] = {0};
    int bad = 0;
    /* forward */
    double lr, lg;
    double *rh = rrun(R, ct, set, wt, n, step, none, 0, &lr);
    gnet_fwd(g, Q->p, ct, set, wt, n, step, -1);
    for (int l = 5; l >= 0; l -= l > 1 ? 2 : 1) {
        float *t = htap(g, l);
        const int i = ref_tap(Q, l);
        const size_t m = cells(n, l) * gnet_tap_ch(g, l);
        const cmpr q = cmpf(t, R->a[i].f, m);
        uint8_t *d = dmal(cells(n, l)), *h = malloc(cells(n, l));
        gnet_tap_mask(g, l, d);
        gpu_down(h, d, cells(n, l));
        size_t md = 0, mn = 0;
        for (size_t k = 0; k < cells(n, l); k++) md += !h[k] != !R->mk[l][k], mn += h[k] != 0;
        printf("  tap level %d (conv %d, %d channels, %zu cells of which %zu skipped): %zu of %zu values differ from the reference, worst %.3f of the block amax; mask %s\n",
               l, i, gnet_tap_ch(g, l), cells(n, l), mn, q.nd, q.n, q.worst, md ? "DIFFERS" : "identical");
        bad |= q.nd > 4 + q.n / 1000 || q.worst > 0.34 || md;   /* end to end: a one-step move upstream moves values downstream (gparity prints the same count) */
        GPU_CK(cudaFree(d));
        free(h); free(t);
    }
    lg = gnet_bwd(g);
    bad |= !fp_le(fabs(lg - lr), 1e-7 * lr);
    /* (a) taps only */
    double *ra = rrun(R, ct, set, w0, n, step, c, 1, nullptr), *ra2 = rrun(R, ct, set, w0, n, step + 1, c, 1, nullptr);
    double *ga = grun(g, Q, ct, set, w0, n, step, -1, c, 1, nullptr);
    const double ea = relerr(ga, ra, np), na = relerr(ra2, ra, np);
    /* (b) head loss + taps scaled to the head gradient's norm */
    const double sc = norm2(rh, np) / norm2(ra, np);
    double lb, lbr;
    double *rb = rrun(R, ct, set, wt, n, step, c, sc, &lbr), *rb2 = rrun(R, ct, set, wt, n, step + 1, c, sc, nullptr);
    double *gb = grun(g, Q, ct, set, wt, n, step, -1, c, sc, &lb);
    const double eb = relerr(gb, rb, np), nb = relerr(rb2, rb, np), share = relerr(rb, rh, np);
    printf("  tap gradients at levels 5 and 3, no head loss: dL/dP against the reference rel %.3e (the reference's own SR noise %.3e)\n", ea, na);
    printf("  head loss + tap gradients (they change the gradient by %.2f of itself): loss %.9f (reference %.9f), dL/dP rel %.3e (noise %.3e)\n", share, lb, lbr, eb, nb);
    bad |= !fp_le(ea, na) || !fp_le(eb, nb) || !fp_le(fabs(lb - lbr), 1e-7 * lbr) || !fp_lt(0.3, share) || Q->bad || R->bad;
    /* the caller's own head loss: setloss called from outside into gnet_gz gives the gradient of the plain call */
    gnet_fwd(g, Q->p, ct, set, wt, n, step, -1);
    const uint16_t *lgd = gnet_logits(g);
    const double lx = setloss(lgd, g->set, g->wt, V, mx_seed(Q->run, step, REF_NCONV, 1), gnet_gz(g));
    const double l0 = gnet_bwd(g);
    double *gz = malloc(np * 8);
    memcpy(gz, Q->g, np * 8);
    double *gx = grun(g, Q, ct, set, wt, n, step, -1, none, 0, nullptr);
    const double ex = relerr(gz, gx, np);
    free(gz);
    printf("  dL/dlogits written by the caller (gnet_gz): loss %.9f, gnet_bwd returns %g, dL/dP against the plain call rel %.2e\n", lx, l0, ex);
    bad |= !fp_le(ex, 1e-6) || l0 != 0 || !fp_le(fabs(lx - lr), 1e-7 * lr);
    free(gx);
    /* stopped forwards */
    for (int lev = 5; lev >= 3; lev -= 2) {
        float *const *cc = lev == 5 ? c5 : c;
        double *full = grun(g, Q, ct, set, w0, n, step, -1, cc, 1, nullptr), *part = grun(g, Q, ct, nullptr, nullptr, n, step, lev, cc, 1, nullptr);
        const size_t cut = Q->cv[ref_tap(Q, lev) + 1].w;   /* the matrices of the convs after the stop */
        double after = 0, fa = 0;
        for (int i = ref_tap(Q, lev) + 1; i < REF_NCONV; i++) {
            const refcv *v = &Q->cv[i];
            after += norm2(part + v->w, (size_t)v->co * 27 * v->ci) + norm2(part + v->b, v->rows) + norm2(part + v->g, v->rows);
            fa += norm2(full + v->w, (size_t)v->co * 27 * v->ci);
        }
        const double e = relerr(part, full, cut), t0 = now();
        free(grun(g, Q, ct, nullptr, nullptr, n, step, lev, cc, 1, nullptr));
        const double tp = now() - t0, t1 = now();
        free(grun(g, Q, ct, set, w0, n, step, -1, cc, 1, nullptr));
        printf("  forward stopped at level %d (conv %d): matrices before the stop against the whole net rel %.2e; gradient norm after the stop %.3g (whole net: %.3g); %.2f s against %.2f s\n",
               lev, ref_tap(Q, lev), e, after, fa, tp, now() - t1);
        bad |= !fp_le(e, 1e-6) || after != 0;
        free(full); free(part);
    }
    free(rh); free(ra); free(ra2); free(ga); free(rb); free(rb2); free(gb);
    free(c[3]); free(c[5]); free(ct); free(set); free(wt); free(w0);
    gnet_close(g);
    ref_close(R); ref_close(Q);
    return bad;
}
ULTRA_TEST(gtap);

/* ---------------- gteacher: the teacher's update against a host computation, its forward against the reference ----------------
   After two optimiser steps with an update each: T = rate T + (1 - rate) P on the host from the downloaded masters, within fp32
   rounding (2 ulp of max |p|: one product-sum, contracted or not); the masters and the inference EMA are not touched by it. The
   teacher's forward (stopped at level 3) gives the taps of the reference run at the host's T. */
static int test_gteacher(void)
{
    GPU_TEST_DEV(dev);
    const int n[3] = {64, 32, 32};
    const size_t V = vol(n);
    const float rate = TEMA;
    uint8_t *ct = malloc(V), *set = malloc(V), *wt = malloc(V);
    ref *r = ref_open(REF_FP4, 23, 0);
    mixp(r, 9);
    const size_t np = r->np;
    float *p = malloc(np * 4), *ema = malloc(np * 4), *ema2 = malloc(np * 4), *p2 = malloc(np * 4), *T = malloc(np * 4), *dT = malloc(np * 4);
    memcpy(T, r->p, np * 4);   /* the teacher starts as the student */
    gnet *g = gnet_open(r, dev);
    gnet_opt(g, 2, r->p, r->p);
    gteacher_update(g, rate);   /* the first call: a copy */
    gteacher_down(g, dT);
    int bad = memcmp(dT, T, np * 4) != 0;
    double pm = 0, worst = 0, moved = 0;
    for (int s = 0; s < 2; s++) {
        window(n, 51 + (uint64_t)s, ct, set, wt);
        gnet_grad(g, nullptr, ct, set, wt, n, (uint64_t)s);
        bad |= !gnet_apply(g);
        gnet_down(g, p, ema);
        gteacher_update(g, rate);
        gnet_down(g, p2, ema2);
        bad |= memcmp(p, p2, np * 4) || memcmp(ema, ema2, np * 4);
        for (size_t i = 0; i < np; i++) T[i] = rate * T[i] + (1.f - rate) * p[i];
    }
    gteacher_down(g, dT);
    for (size_t i = 0; i < np; i++) {
        pm = fmax(pm, fabs((double)p[i]));
        worst = fmax(worst, fabs((double)dT[i] - T[i]));
        moved += fabs((double)T[i] - p[i]) > 0;
    }
    size_t de = 0;
    for (size_t i = 0; i < np; i++) de += dT[i] != ema[i];
    printf("  teacher after 2 steps at rate %.3f: worst |device - host| %.2e of max |p| (%.0f of %zu values differ from the masters, %zu from the inference EMA); masters and EMA untouched: %s\n",
           (double)rate, worst / pm, moved, np, de, bad ? "NO" : "yes");
    bad |= !fp_le(worst, 2 * FLT_EPSILON * pm) || moved < np / 2 || de < np / 2;
    gteacher_up(g, T);   /* the checkpoint path: up, then down */
    gteacher_down(g, dT);
    bad |= memcmp(dT, T, np * 4) != 0;
    /* its forward */
    ref *R = ref_open(REF_FP4, 23, 0);
    memcpy(R->p, T, np * 4);
    ref_eval(R, ct, set, wt, n);
    gteacher_fwd(g, ct, n, 3);
    for (int l = 5; l >= 3; l -= 2) {
        float *t = htap(g, l);
        const size_t m = cells(n, l) * gnet_tap_ch(g, l);
        const cmpr q = cmpf(t, R->a[ref_tap(R, l)].f, m);
        printf("  teacher forward, tap level %d: %zu of %zu values differ from the reference at the host's teacher, worst %.3f of the block amax\n", l, q.nd, q.n, q.worst);
        bad |= q.nd > 4 + q.n / 1000 || q.worst > 0.34;
        free(t);
    }
    /* the student's next step is not disturbed: its loss is the reference's at the masters */
    memcpy(R->p, p, np * 4);
    const double lr = ref_eval(R, ct, set, wt, n), lg = gnet_grad(g, nullptr, ct, set, wt, n, 7);
    printf("  student step after a teacher forward: loss %.9f (reference at the masters %.9f)\n", lg, lr);
    bad |= !fp_le(fabs(lg - lr), 1e-6 * lr);
    /* the inference path's taps (ssl-d): after gnet_infer(P = nullptr) they are the inference EMA's features */
    uint8_t *prob = malloc(V * REF_K);
    memcpy(R->p, ema, np * 4);
    ref_eval(R, ct, set, wt, n);
    gnet_infer(g, nullptr, ct, n, prob);
    for (int l = 5; l >= 0; l -= l == 3 ? 3 : 2) {
        float *t = htap(g, l);
        const size_t m = cells(n, l) * gnet_tap_ch(g, l);
        const cmpr q = cmpf(t, R->a[ref_tap(R, l)].f, m);
        printf("  after gnet_infer, tap level %d: %zu of %zu values differ from the reference at the inference EMA, worst %.3f of the block amax\n", l, q.nd, q.n, q.worst);
        bad |= q.nd > 4 + q.n / 1000 || q.worst > 0.34;
        free(t);
    }
    free(prob);
    gnet_close(g);
    ref_close(r); ref_close(R);
    free(p); free(ema); free(ema2); free(p2); free(T); free(dT); free(ct); free(set); free(wt);
    return bad;
}
ULTRA_TEST(gteacher);

/* gfwddev: the forwards with ct on the device (ssl_views' arenas) are the forwards with ct from the host: the same head loss of a whole
   gnet_fwd, and the same teacher taps at levels 3 and 5, bit for bit (the window is the same bytes, only copied from elsewhere) */
static int test_gfwddev(void)
{
    GPU_TEST_DEV(dev);
    const int n[3] = {64, 32, 32};
    const size_t V = vol(n);
    uint8_t *ct = malloc(V), *set = malloc(V), *wt = malloc(V), *dct = dmal(V);
    ref *r = ref_open(REF_FP4, 23, 0);
    mixp(r, 9);
    gnet *g = gnet_open(r, dev);
    gnet_opt(g, 2, r->p, r->p);
    gteacher_update(g, TEMA);
    window(n, 61, ct, set, wt);
    gpu_up(dct, ct, V);
    gnet_fwd(g, nullptr, ct, set, wt, n, 5, -1);
    const double l1 = gnet_bwd(g);
    gnet_fwd_dev(g, nullptr, dct, set, wt, n, 5, -1);
    const double l2 = gnet_bwd(g);
    int bad = l1 != l2 || !(l1 > 0);
    for (int l = 5; l >= 3; l -= 2) {
        gteacher_fwd(g, ct, n, l);
        float *a = htap(g, l);
        gteacher_fwd_dev(g, dct, n, l);
        float *b = htap(g, l);
        bad |= memcmp(a, b, cells(n, l) * gnet_tap_ch(g, l) * 4) != 0;
        free(a), free(b);
    }
    printf("  device ct: head loss %.9f against %.9f from the host; teacher taps 3 and 5 %s\n", l2, l1, bad ? "DIFFER" : "identical");
    gnet_close(g);
    ref_close(r);
    GPU_CK(cudaFree(dct));
    free(ct), free(set), free(wt);
    return bad;
}
ULTRA_TEST(gfwddev);

/* ---------------- sbench: the parts of a self-distillation step against a plain step ---------------- */
static int sbench(int argc, char **argv)
{
    int dev = gpu_test_dev(), side = 224;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 < argc && !strcmp(argv[i], "--gpu")) dev = atoi(argv[i + 1]);
        else if (i + 1 < argc && !strcmp(argv[i], "--n")) side = atoi(argv[i + 1]);
        else { fprintf(stderr, "usage: ultra sbench [--gpu G] [--n SIDE]\n"); return 2; }
    }
    if (dev < 0 || side < 32 || side % 32) return 2;
    const int n[3] = {side, side, side};
    const size_t V = vol(n);
    enum { REP = 3 };
    uint8_t *ct = malloc(V), *set = malloc(V), *wt = malloc(V);
    window(n, 9, ct, set, wt);
    for (size_t v = 0; v < V; v++) ct[v] = ct[v] ? ct[v] : 1;   /* no mask: the dense cost */
    ref *r = ref_open(REF_FP4, 1, 0);
    const size_t np = r->np;
    gnet *g = gnet_open(r, dev);
    gnet_opt(g, 2, r->p, r->p);
    gnet_taps(g, 1 << 5 | 1 << 3);
    float *d5 = dmal(cells(n, 5) * 192 * 4), *d3 = dmal(cells(n, 3) * 128 * 4);
    GPU_CK(cudaMemset(d5, 0, cells(n, 5) * 192 * 4));
    GPU_CK(cudaMemset(d3, 0, cells(n, 3) * 128 * 4));
    double tg = 0, ta = 0, tt = 0, tt5 = 0, tpk = 0, tacc = 0, tup = 0, ttap = 0, t5 = 0, t3 = 0, tinf = 0;
    uint8_t *prob = malloc(3 * V);
    for (int s = 0; s <= REP; s++) {
        const double q = s ? 1.0 / REP : 0;   /* the first round sizes the arena */
        double t = now();
        gnet_grad(g, nullptr, ct, set, wt, n, (uint64_t)s);
        gpu_sync();
        tg += q * (now() - t), t = now();
        gnet_apply(g);
        gpu_sync();
        ta += q * (now() - t), t = now();
        gteacher_update(g, TEMA);
        gpu_sync();
        tup += q * (now() - t), t = now();
        gteacher_fwd(g, ct, n, 3);   /* packs: the teacher has just changed */
        gpu_sync();
        tpk += q * g->ms[NG_PACK] * 1e-3;
        tt += q * (now() - t - g->ms[NG_PACK] * 1e-3), t = now();
        gteacher_fwd(g, ct, n, 5);
        gpu_sync();
        tt5 += q * (now() - t), t = now();
        gnet_infer(g, nullptr, ct, n, prob);   /* packs the EMA */
        t = now();
        gnet_infer(g, nullptr, ct, n, prob);
        gpu_sync();
        tinf += q * (now() - t), t = now();
        gnet_grad_accum(g, GA_BEGIN);
        gnet_grad_accum(g, GA_ADD);
        gnet_grad_accum(g, GA_ADD);
        gnet_grad_accum(g, GA_END);
        gpu_sync();
        tacc += q * (now() - t), t = now();
        gnet_fwd(g, nullptr, ct, set, wt, n, (uint64_t)s, -1);
        gpu_sync();
        const double tf = now();
        gnet_tap(g, 5, d5); gnet_tap(g, 3, d3);
        gnet_tap_grad(g, 5, d5); gnet_tap_grad(g, 3, d3);
        gpu_sync();
        ttap += q * (now() - tf);
        gnet_bwd(g);
        gpu_sync();
        t = now();
        gnet_fwd(g, nullptr, ct, nullptr, nullptr, n, (uint64_t)s, 5);
        gnet_tap_grad(g, 5, d5);
        gnet_bwd(g);
        gpu_sync();
        t5 += q * (now() - t), t = now();
        gnet_fwd(g, nullptr, ct, nullptr, nullptr, n, (uint64_t)s, 3);
        gnet_tap_grad(g, 5, d5); gnet_tap_grad(g, 3, d3);
        gnet_bwd(g);
        gpu_sync();
        t3 += q * (now() - t);
    }
    const double st = tg + ta;
    printf("GPU %d, window %d^3 (%.1f Mvox, no mask), optimiser kind 2, mean of %d after one:\n", dev, side, V * 1e-6, REP);
    printf("  plain step                              %8.1f ms = gradient %.1f + optimiser %.1f\n", 1e3 * st, 1e3 * tg, 1e3 * ta);
    printf("  teacher forward to level 3              %8.1f ms  %.3f of a step, %.3f of a gradient (to level 5: %.1f ms, %.3f of a step; whole inference forward %.1f ms)\n",
           1e3 * tt, tt / st, tt / tg, 1e3 * tt5, tt5 / st, 1e3 * tinf);
    printf("  teacher weights packed (once per update)%8.1f ms  %.3f of a step\n", 1e3 * tpk, tpk / st);
    printf("  teacher update                          %8.1f ms  %.4f of a step\n", 1e3 * tup, tup / st);
    printf("  accumulation: begin, 2 adds, end        %8.1f ms  %.4f of a step (%.1f ms per arena added)\n", 1e3 * tacc, tacc / st, 1e3 * tacc / 4);
    printf("  taps 5 and 3 read + their gradients in  %8.1f ms  %.4f of a step\n", 1e3 * ttap, ttap / st);
    printf("  gradient of a forward stopped at level 5%8.1f ms  %.3f of a gradient; at level 3: %.1f ms, %.3f\n", 1e3 * t5, t5 / tg, 1e3 * t3, t3 / tg);
    printf("  device memory beyond a plain run: accumulator and teacher %.2f GB, tap gradient buffers %.3f GB\n", 2 * np * 4e-9,
           (cells(n, 5) * 192 + cells(n, 3) * 128) / 32 * 17e-9);
    GPU_CK(cudaFree(d5)); GPU_CK(cudaFree(d3));
    gnet_close(g);
    ref_close(r);
    free(ct); free(set); free(wt); free(prob);
    return 0;
}
ULTRA_CMD(sbench, sbench, "the parts of a self-distillation step (docs/SSL.md 4a) timed against a plain step: teacher forward and update, accumulation, taps, stopped forwards: sbench [--gpu G] [--n SIDE]");

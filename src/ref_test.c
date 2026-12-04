/* Tests and measurements of the CPU reference (ref.h). */
#include "lg16.h"
#include "ultra.h"
#include "ref.h"
#include "bf16.h"
#include "mx.h"
#include "ws.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "fp.h"
#include <time.h>

static uint64_t rng(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static double unif(uint64_t *s) { return ((rng(s) >> 11) + 0.5) * 0x1p-53; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

/* random window: ct, a non-empty class set, weights (a quarter zero) */
static void rnd_data(uint8_t *ct, uint8_t *set, uint8_t *wt, size_t V, uint64_t s)
{
    for (size_t i = 0; i < V; i++) {
        ct[i] = (uint8_t)(1 + rng(&s) % 255);   /* no mask (ct == 0): refmask and refgrad plant theirs */
        set[i] = (uint8_t)(1 + rng(&s) % 7);
        wt[i] = rng(&s) % 4 ? (uint8_t)(1 + rng(&s) % 255) : 0;
    }
}
/* a mask (ct = 0) planted in a cubic window of side n: a slab that cuts through cells of every level, a quadrant that masks whole
   coarse cells, and one live voxel inside the quadrant */
static void plant_mask(uint8_t *ct, int n)
{
    for (int z = 0; z < n; z++)
        for (int y = 0; y < n; y++)
            for (int x = 0; x < n; x++)
                if (z < 3 * n / 8 - 1 || (y >= n / 2 && x >= n / 2)) ct[((size_t)z * n + y) * n + x] = 0;
    ct[((size_t)(n - 5) * n + n - 7) * n + n - 3] = 200;
}
/* nonzero biases, gains around 1, residual scales around 0.5, so every parameter kind matters */
static void perturb(ref *r, uint64_t s)
{
    for (int i = 0; i < REF_NCONV; i++)
        for (int k = 0; k < r->cv[i].rows; k++) {
            r->p[r->cv[i].b + k] = (float)(0.2 * (unif(&s) - 0.5));
            r->p[r->cv[i].g + k] = (float)(0.7 + 0.6 * unif(&s));
        }
    for (int k = 0; k < 8; k++) r->p[r->soff + k] = (float)(0.3 + 0.4 * unif(&s));
    if (r->pd) ref_sync(r);
}

static int refbench(int argc, char **argv)
{
    (void)argc; (void)argv;
    for (int m = 1; m <= 2; m++)
        for (int sz = 32; sz <= 64; sz *= 2) {
            const int n[3] = {sz, sz, sz};
            const size_t V = (size_t)sz * sz * sz;
            uint8_t *ct = malloc(V), *set = malloc(V), *wt = malloc(V);
            rnd_data(ct, set, wt, V, 1);
            ref *r = ref_open(m, 1, 0);
            ref_grad(r, ct, set, wt, n, 0);
            const double t0 = now();
            double l = 0;
            for (int k = 0; k < 2; k++) l = ref_grad(r, ct, set, wt, n, k + 1);
            const double t1 = now();
            ref_eval(r, ct, set, wt, n);
            const double t2 = now();
            printf("refbench %s %d^3: training step %.2f s, forward %.2f s (loss %.4f, %d threads)\n", m == 1 ? "fp32" : "fp4", sz,
                   (t1 - t0) / 2, t2 - t1, l, r->threads);
            ref_close(r);
            free(ct); free(set); free(wt);
        }
    return 0;
}
ULTRA_CMD(refbench, refbench, "CPU reference: time per training step at 32^3 and 64^3, fp32 and fp4");

/* the skip mask (NETSPEC 5; ct == 0, a coarse cell when all its children): with biases, gains and scales away from their initial
   values, every stored tensor and every gradient tensor is exactly zero at the masked cells of its level, in values and in MX4
   bytes; live cells next to the mask are not (the mask is not wider than stated); the labels and weights inside the mask change
   neither the loss nor the gradient; probabilities are 0 exactly at the masked voxels */
static int test_refmask(void)
{
    enum { N = 64, V = N * N * N };
    const int n[3] = {N, N, N};
    int bad = 0;
    uint8_t *ct = malloc(V), *set = malloc(V), *wt = malloc(V), *pr = malloc((size_t)V * REF_K);
    for (int mode = REF_F32; mode <= REF_FP4; mode++) {
        rnd_data(ct, set, wt, V, 21);
        for (size_t v = 0; v < V; v++) if (!ct[v]) ct[v] = 1;   /* no stray zeros: the mask is the planted one */
        plant_mask(ct, N);
        ref *r = ref_open(mode, 3, 0);
        perturb(r, 4);
        const double l0 = ref_grad(r, ct, set, wt, n, 7);
        double *g0 = malloc(r->np * 8);
        memcpy(g0, r->g, r->np * 8);
        size_t nz = 0, cells = 0, live0 = 0, nt = 0;
        const ref_t *ts[4 * REF_HEAD + 16];
        ts[nt++] = &r->x; ts[nt++] = &r->gz;
        for (int i = 0; i < REF_HEAD; i++) { ts[nt++] = &r->a[i]; ts[nt++] = &r->ga[i]; }
        for (int l = 0; l < 5; l++) ts[nt++] = &r->gc[l];
        for (int l = 1; l < 6; l++) ts[nt++] = &r->gf[l];
        for (size_t k = 0; k < nt; k++) {
            const ref_t *t = ts[k];
            int l = 0;
            while (t->n[0] << l < N) l++;
            const uint8_t *m = r->mk[l];
            const int nb = t->C / 32;
            size_t lz = 0, lv = 0;
            for (size_t v = 0; v < t->V; v++) {
                int any = 0;
                for (int c = 0; c < t->C; c++) any |= ((const float *)t->f)[v * t->C + c] != 0;
                if (t->q) for (int b = 0; b < nb; b++) for (int j = 0; j < 16; j++) any |= m[v] && t->q[((size_t)b * t->V + v) * 16 + j];
                if (m[v]) { cells++; nz += any; } else { lv++; lz += !any; }
            }
            if (k >= 2 && k < 2 + 2 * REF_HEAD && !(k & 1) && lv && lz == lv) live0++;   /* an activation with no live value at all */
        }
        size_t mc[6];
        for (int l = 0; l < 6; l++) { mc[l] = 0; for (size_t v = 0; v < (size_t)V >> 3 * l; v++) mc[l] += r->mk[l][v] != 0; }
        for (size_t v = 0; v < V; v++) if (!ct[v]) { set[v] = (uint8_t)(1 + (v * 5 + 3) % 7); wt[v] = (uint8_t)(1 + v % 255); }
        const double l1 = ref_grad(r, ct, set, wt, n, 7);
        double dg = 0, gg = 0;
        for (size_t i = 0; i < r->np; i++) { dg += (r->g[i] - g0[i]) * (r->g[i] - g0[i]); gg += g0[i] * g0[i]; }
        ref_infer(r, ct, n, pr);
        size_t pbad = 0;
        for (size_t v = 0; v < V; v++) {
            int sum = 0;
            for (int k = 0; k < REF_K; k++) sum += pr[(size_t)k * V + v];
            pbad += ct[v] ? sum < 250 : sum != 0;
        }
        printf("  refmask %s 64^3: masked cells per level %zu %zu %zu %zu %zu %zu of %d %d %d %d %d %d; %zu masked cells over %zu tensors, %zu not zero; "
               "labels inside the mask: loss %.9g -> %.9g, gradient moved %.1e of itself; %zu voxels with wrong probabilities\n",
               mode == REF_FP4 ? "fp4" : "fp32", mc[0], mc[1], mc[2], mc[3], mc[4], mc[5], V, V >> 3, V >> 6, V >> 9, V >> 12, V >> 15, cells, nt, nz,
               l0, l1, sqrt(dg / gg), pbad);
        bad += nz != 0 || live0 != 0 || !mc[5] || mc[5] == 8 || !fp_isfinite(l0) || !fp_le(fabs(l1 - l0), 1e-12 * fabs(l0)) || !fp_le(sqrt(dg / gg), 1e-12) || pbad != 0;
        free(g0);
        ref_close(r);
    }
    free(ct); free(set); free(wt); free(pr);
    return bad;
}
ULTRA_TEST(refmask);

/* fp64 finite differences at 32^3 for every parameter kind: per group (W, b, g of a conv; all 8 residual scales) the derivative
   along the normalised analytic gradient d (= |g|) by central differences, the best of four step sizes 1e-4 .. 1e-7 (relu kinks favour small
   steps, roundoff large ones). Convs: e0a e0b e1a e3a e5b, r1a r1b r8b, u4 u1 u0, d0a d0b, head */
static int test_refgrad(void)
{
    const int n[3] = {32, 32, 32};
    enum { V = 32 * 32 * 32 };
    static uint8_t ct[V], set[V], wt[V];
    rnd_data(ct, set, wt, V, 5);
    plant_mask(ct, 32);   /* the skip mask's forced zeros are part of the function that is differentiated */
    ref *r = ref_open(REF_F64, 11, 0);
    perturb(r, 12);
    const double t0 = now();
    ref_grad(r, ct, set, wt, n, 0);
    const double t1 = now();
    double *an = malloc(r->np * 8), *p0 = malloc(r->np * 8);
    memcpy(an, r->g, r->np * 8);
    memcpy(p0, r->pd, r->np * 8);
    static const int cs[] = {0, 1, 2, 6, 11, 12, 13, 27, 28, 37, 40, 41, 42, 43};
    enum { NC = sizeof cs / sizeof *cs };
    int bad = 0, probes = 0;
    double worst = 0;
    for (int j = 0; j <= NC; j++)
        for (int kind = 0; kind < (j < NC ? 3 : 1); kind++) {
            size_t a, e;
            if (j == NC) { a = r->soff; e = r->np; }
            else {
                const refcv *c = &r->cv[cs[j]];
                a = kind == 0 ? c->w : kind == 1 ? c->b : c->g;
                e = a + (kind ? (size_t)c->rows : (size_t)c->co * 27 * c->ci);
            }
            double nn = 0;
            for (size_t i = a; i < e; i++) nn += an[i] * an[i];
            nn = sqrt(nn);
            double best = DBL_MAX, bfd = 0;
            for (int k = 0; k < 4 && nn > 0; k++) {
                const double h = pow(10, -4 - k);
                double sv[2];
                for (int sg = 0; sg < 2; sg++) {
                    for (size_t i = a; i < e; i++) r->pd[i] = p0[i] + (sg ? -h : h) * an[i] / nn;
                    sv[sg] = ref_eval(r, ct, set, wt, n);
                }
                const double fd = (sv[0] - sv[1]) / (2 * h), err = fabs(fd - nn) / nn;
                if (err < best) { best = err; bfd = fd; }
            }
            memcpy(r->pd + a, p0 + a, (e - a) * 8);
            probes++;
            worst = fmax(worst, best);
            const int fail = !fp_lt(best, 3e-4);   /* e0a and e0b W: 1.2e-4 and 1.7e-5 at h 1e-7, still falling with h (relu kinks of the whole net) */
            bad += fail;
            if (fail) fprintf(stderr, "  conv %d %c: |g| %.9g fd %.9g rel %.1e\n", j < NC ? cs[j] : -1, j == NC ? 's' : "Wbg"[kind], nn, bfd, best);
        }
    printf("  refgrad: fp64 32^3 gradient %.1f s; %d groups, worst relative error %.2e\n", t1 - t0, probes, worst);
    free(an); free(p0);
    ref_close(r);
    return bad;
}
ULTRA_TEST(refgrad);

/* ---- naive NETSPEC, written from the spec for the fp4 checks ---- */
static int lvn(const ref *r, int lev, int k) { return r->x.n[k] >> lev; }
/* the relu'd input (e0a: expand(ct)) of conv i at (z, y, x) of its grid, channel ch; 0 outside */
static float nin(const ref *r, const uint8_t *ct, int i, int z, int y, int x, int ch)
{
    const refcv *c = &r->cv[i];
    const int D = lvn(r, c->lev, 0), H = lvn(r, c->lev, 1), W = lvn(r, c->lev, 2);
    if (z < 0 || y < 0 || x < 0 || z >= D || y >= H || x >= W) return 0;
    float v;
    if (c->src < 0) {
        const int e = ct[((size_t)z * H + y) * W + x] - 8 * ch;
        return (float)((e < 0 ? 0 : e > 8 ? 8 : e) - 4);
    }
    if (c->kind == RK_EA) {   /* fold: channel s w + k from the fine grid */
        const ref_t *e = &r->a[c->src];
        const int w = e->C, s = ch / w, k = ch % w;
        const int fz = 2 * z + (s >> 2), fy = 2 * y + (s >> 1 & 1), fx = 2 * x + (s & 1);
        v = ((const float *)e->f)[(((size_t)fz * e->n[1] + fy) * e->n[2] + fx) * w + k];
    } else if (c->kind == RK_DA) {   /* [unfold(u_l) | e_l] */
        const int w = c->ci / 2;
        if (ch < w) {
            const ref_t *u = &r->a[i - 1];
            const int s = (z & 1) * 4 + (y & 1) * 2 + (x & 1);
            v = ((const float *)u->f)[(((size_t)(z / 2) * u->n[1] + y / 2) * u->n[2] + x / 2) * u->C + s * w + ch];
        } else v = ((const float *)r->a[2 * c->l + 1].f)[(((size_t)z * H + y) * W + x) * w + ch - w];
    } else v = ((const float *)r->a[c->src].f)[(((size_t)z * H + y) * W + x) * c->ci + ch];
    return v > 0 ? v : 0.f;
}
/* effective weights of conv i [rows][ci][27] (fp32, standardised, s folded) and bias'; from the master parameters */
static void neff(const ref *r, int i, float *W, float *b)
{
    const refcv *c = &r->cv[i];
    const int N = 27 * c->ci;
    const double s = c->kind == RK_RB ? r->p[r->soff + c->l - 1] : 1, gain = c->src < 0 ? 1 : sqrt(2 / (1 - 1 / M_PI));
    for (int o = 0; o < c->rows; o++) {
        const float *w = r->p + c->w + (size_t)o * N;
        double m = 0, q = 0;
        for (int j = 0; j < N; j++) m += w[j];
        m /= N;
        for (int j = 0; j < N; j++) q += (w[j] - m) * (w[j] - m);
        const double sd = sqrt(q / N), a = s * r->p[c->g + o] * gain / sqrt((double)N);
        for (int j = 0; j < N; j++) W[(size_t)o * N + j] = (float)(a * ((w[j] - m) / sd));
        b[o] = (float)(s * r->p[c->b + o]);
    }
}
static int cmpblk(const float *a, const float *b, int *diff)
{
    int d = 0;
    for (int k = 0; k < 32; k++) d += a[k] != b[k];
    *diff += d;
    return d;
}

/* FP4 forward and backward of every conv against the naive evaluation on 48 sampled voxels each (32^3, step 7): stored activations
   (RN), logits, stored gradients (SR, same seeds and keys) and one full row of each conv's parameter gradient (operands quantised
   per (channel, 32 x), gy SR; standardisation backward written out) */
static int test_reffp4(void)
{
    const int n[3] = {32, 32, 32};
    enum { V = 32 * 32 * 32 };
    static uint8_t ct[V], set[V], wt[V];
    rnd_data(ct, set, wt, V, 21);
    ref *r = ref_open(REF_FP4, 23, 0);
    perturb(r, 24);
    const uint64_t step = 7;
    ref_grad(r, ct, set, wt, n, step);
    uint64_t rs = 5;
    int bad = 0, fd = 0, fn = 0, bd = 0, bn = 0, sd = 0, sn = 0;
    double lerr = 0, werr = 0;
    for (int i = 0; i < REF_NCONV; i++) {
        const refcv *c = &r->cv[i];
        const int D = lvn(r, c->lev, 0), H = lvn(r, c->lev, 1), W = lvn(r, c->lev, 2), N = 27 * c->ci;
        const size_t Vl = (size_t)D * H * W;
        float *We = malloc((size_t)c->rows * N * 4), *be = malloc(c->rows * 4), *wq = malloc((size_t)c->co * N * 4);
        neff(r, i, We, be);
        for (int o = 0; o < c->co; o++)   /* forward weights, RN per (t, o, 32 ci) */
            for (int t = 0; t < 27; t++)
                for (int k0 = 0; k0 < c->ci; k0 += 32) {
                    float b[32];
                    for (int k = 0; k < 32; k++) b[k] = o < c->rows ? We[((size_t)o * c->ci + k0 + k) * 27 + t] : 0.f;
                    mx4_qdq(b, 0, 0, 0);
                    for (int k = 0; k < 32; k++) wq[((size_t)o * c->ci + k0 + k) * 27 + t] = b[k];
                }
        for (int sm = 0; sm < 48; sm++) {
            const int z = sm ? (int)(rng(&rs) % D) : 0, y = sm ? (int)(rng(&rs) % H) : 0, x = sm ? (int)(rng(&rs) % W) : 0;
            const size_t v = ((size_t)z * H + y) * W + x;
            for (int o0 = 0; o0 < c->co; o0 += 32) {
                float blk[32];
                for (int o = o0; o < o0 + 32; o++) {
                    double s = 0;
                    for (int t = 0; t < 27; t++)
                        for (int k = 0; k < c->ci; k++)
                            s += (double)wq[((size_t)o * c->ci + k) * 27 + t] * nin(r, ct, i, z + t / 9 - 1, y + t / 3 % 3 - 1, x + t % 3 - 1, k);
                    /* r_kb adds m_{k-1} as carried: bf16 (NETSPEC 3) */
                    const float res = c->kind == RK_RB ? r->mb[c->l - 1][v * c->co + o] : 0.f;
                    blk[o - o0] = (float)(s + (o < c->rows ? be[o] : 0) + res);
                    if (ref_stream(r, i) >= 0) {   /* the carried m_k: bf16 of the same sum, within one bf16 step (sum order) */
                        const float want = bf16_round(blk[o - o0]), got = r->mb[ref_stream(r, i)][v * c->co + o];
                        sn++;
                        sd += got != want && !fp_le(fabs(got - want), 0x1p-7 * fabs(want) + 1e-6);
                    }
                }
                if (i == REF_HEAD) {
                    for (int k = 0; k < REF_K; k++)   /* the reference's logits are fp16 (lg16.h): the naive sum rounded the same way */
                        lerr = fmax(lerr, fabs(lg16_to_f32(lg16_from_f32(blk[k])) - r->logit[(size_t)k * V + v]) / (fabs(blk[k]) + 1e-3));
                    continue;
                }
                mx4_qdq(blk, 0, 0, 0);
                fn += 32;
                cmpblk(blk, (const float *)r->a[i].f + v * c->co + o0, &fd);
            }
        }
        /* backward-data: du[v][k] = res + (u > 0) sum_t sum_j W'q[j][k][t] gy[v - off_t][j], W' RN per (t, k, 32 j) */
        const ref_t *gt = i == REF_HEAD ? &r->gz : &r->ga[i];
        const float *gy = gt->f;
        if (i) {
            const ref_t *o = c->kind == RK_EA ? &r->gf[c->l] : c->kind == RK_DA ? &r->gc[c->l] : &r->ga[c->src];
            float *wb = malloc((size_t)c->co * N * 4);
            for (int k = 0; k < c->ci; k++)
                for (int t = 0; t < 27; t++)
                    for (int j0 = 0; j0 < c->co; j0 += 32) {
                        float b[32];
                        for (int j = 0; j < 32; j++) b[j] = j0 + j < c->rows ? We[((size_t)(j0 + j) * c->ci + k) * 27 + t] : 0.f;
                        mx4_qdq(b, 0, 0, 0);
                        for (int j = 0; j < 32; j++) wb[((size_t)(j0 + j) * c->ci + k) * 27 + t] = b[j];
                    }
            for (int sm = 0; sm < 48; sm++) {
                const int z = (int)(rng(&rs) % D), y = (int)(rng(&rs) % H), x = (int)(rng(&rs) % W);
                const size_t v = ((size_t)z * H + y) * W + x;
                for (int k0 = 0; k0 < c->ci; k0 += 32) {
                    float blk[32];
                    for (int k = k0; k < k0 + 32; k++) {
                        double s = 0;
                        for (int t = 0; t < 27; t++) {
                            const int zz = z - (t / 9 - 1), yy = y - (t / 3 % 3 - 1), xx = x - (t % 3 - 1);
                            if (zz < 0 || yy < 0 || xx < 0 || zz >= D || yy >= H || xx >= W) continue;
                            for (int j = 0; j < c->co; j++) s += (double)wb[((size_t)j * c->ci + k) * 27 + t] * gy[(((size_t)zz * H + yy) * W + xx) * c->co + j];
                        }
                        float res = 0;
                        if (c->kind == RK_RA) res = ((const float *)r->ga[i + 1].f)[v * c->ci + k];
                        if (c->kind == RK_EA) {   /* skip half of concat_{l-1}'s gradient, at the fine voxel of sub-voxel s */
                            const ref_t *g = &r->gc[c->l - 1];
                            const int w = g->C / 2, s2 = k / w, kk = k % w;
                            const int fz = 2 * z + (s2 >> 2), fy = 2 * y + (s2 >> 1 & 1), fx = 2 * x + (s2 & 1);
                            res = ((const float *)g->f)[(((size_t)fz * g->n[1] + fy) * g->n[2] + fx) * g->C + w + kk];
                        }
                        blk[k - k0] = (float)(res + (nin(r, ct, i, z, y, x, k) > 0 ? s : 0));
                    }
                    mx4_qdq(blk, mx_seed(r->run, step, i, 1), ((uint64_t)(k0 / 32) * Vl + v) * 4, 1);
                    bn += 32;
                    cmpblk(blk, (const float *)o->f + v * c->ci + k0, &bd);
                }
            }
            free(wb);
        }
        /* one row co of the parameter gradient */
        const int co = (int)(rng(&rs) % c->rows);
        double *G = calloc(N, 8), gb = 0;
        float *gq = malloc(Vl * 4), *uq = malloc(Vl * 4);
        for (int row = 0; row < D * H; row++)   /* gy operand of channel co: SR per 32 x of the row */
            for (int x0 = 0; x0 < W; x0 += 32) {
                float b[32] = {0};
                for (int k = 0; k < 32 && x0 + k < W; k++) b[k] = gy[((size_t)row * W + x0 + k) * c->co + co];
                mx4_qdq(b, mx_seed(r->run, step, i, 2), ((uint64_t)co * D * H + row) * W + x0, 8);
                for (int k = 0; k < 32 && x0 + k < W; k++) gq[(size_t)row * W + x0 + k] = b[k];
            }
        for (size_t v = 0; v < Vl; v++) gb += gy[v * c->co + co];
        for (int k = 0; k < c->ci; k++)
            for (int kx = 0; kx < 3; kx++) {
                for (int z = 0; z < D; z++)   /* x operand of channel k seen through the x shift kx - 1: RN per 32 x */
                    for (int y = 0; y < H; y++)
                        for (int x0 = 0; x0 < W; x0 += 32) {
                            float b[32] = {0};
                            for (int q = 0; q < 32 && x0 + q < W; q++) b[q] = nin(r, ct, i, z, y, x0 + q + kx - 1, k);
                            mx4_qdq(b, 0, 0, 0);
                            for (int q = 0; q < 32 && x0 + q < W; q++) uq[((size_t)z * H + y) * W + x0 + q] = b[q];
                        }
                for (int kz = 0; kz < 3; kz++)
                    for (int ky = 0; ky < 3; ky++) {
                        double s = 0;
                        for (int z = 0; z < D; z++)
                            for (int y = 0; y < H; y++) {
                                const int zz = z + kz - 1, yy = y + ky - 1;
                                if (zz < 0 || yy < 0 || zz >= D || yy >= H) continue;
                                for (int x = 0; x < W; x++) s += (double)gq[((size_t)z * H + y) * W + x] * uq[((size_t)zz * H + yy) * W + x];
                            }
                        G[k * 27 + (kz * 3 + ky) * 3 + kx] = s;
                    }
            }
        /* through the standardisation: W' = a (w - m) / sd */
        const float *w = r->p + c->w + (size_t)co * N;
        const double s = c->kind == RK_RB ? r->p[r->soff + c->l - 1] : 1, gain = c->src < 0 ? 1 : sqrt(2 / (1 - 1 / M_PI));
        double m = 0, q = 0, sg = 0, sgh = 0, e2 = 0, n2 = 0;
        for (int j = 0; j < N; j++) m += w[j];
        m /= N;
        for (int j = 0; j < N; j++) q += (w[j] - m) * (w[j] - m);
        const double sd = sqrt(q / N), a = s * r->p[c->g + co] * gain / sqrt((double)N);
        for (int j = 0; j < N; j++) { sg += G[j]; sgh += G[j] * (w[j] - m) / sd; }
        for (int j = 0; j < N; j++) {
            const double dw = a * (G[j] - sg / N - (w[j] - m) / sd * sgh / N) / sd, got = r->g[c->w + (size_t)co * N + j];
            e2 += (dw - got) * (dw - got); n2 += dw * dw;
        }
        const double dg = s * gain / sqrt((double)N) * sgh, db = s * gb;
        e2 += (dg - r->g[c->g + co]) * (dg - r->g[c->g + co]) + (db - r->g[c->b + co]) * (db - r->g[c->b + co]);
        n2 += dg * dg + db * db;
        const double we = n2 > 0 ? sqrt(e2 / n2) : sqrt(e2);
        werr = fmax(werr, we);
        if (!fp_lt(we, 1e-4)) { fprintf(stderr, "  conv %d row %d: parameter gradient relative error %.2e (|g| %.3g)\n", i, co, we, sqrt(n2)); bad++; }
        free(G); free(gq); free(uq); free(We); free(be); free(wq);
    }
    printf("  reffp4 vs naive: forward %d of %d stored values differ, bf16 stream %d of %d beyond one step, logits %.1e rel, backward-data %d of %d differ, "
           "parameter-gradient rows worst %.2e\n", fd, fn, sd, sn, lerr, bd, bn, werr);
    ref_close(r);
    return bad + (fd > fn / 200) + (sd != 0) + (bd > bn / 200) + !fp_lt(lerr, 1e-4);
}
ULTRA_TEST(reffp4);

/* the primitives reproduce the net's stored tensors byte for byte (FP4, 32^3): expand, the loss gradient, conv forward through
   fold / concat / residual / head, backward-data with mask and residual, the weight gradient through the standardisation; and
   fold / unfold, concat / split round trips */
static int test_refprim(void)
{
    const int n[3] = {32, 32, 32};
    enum { V = 32 * 32 * 32 };
    static uint8_t ct[V], set[V], wt[V];
    rnd_data(ct, set, wt, V, 31);
    ref *r = ref_open(REF_FP4, 33, 0);
    perturb(r, 34);
    const uint64_t step = 3;
    ref_grad(r, ct, set, wt, n, step);
    int bad = 0;
    uint8_t *m = malloc(ref_mxbytes(64, V)), *m2 = malloc(ref_mxbytes(64, V)), *m3 = malloc(ref_mxbytes(64, V)), *m4 = malloc(ref_mxbytes(64, V));
    ref_expand(ct, V, m);
    bad += memcmp(m, r->x.q, ref_mxbytes(32, V)) != 0;
    for (size_t v = 0; v < V; v++) bad += m[32 / 32 * V * 16 + v] != 127;
    ref_loss(r->logit, set, wt, V, mx_seed(r->run, step, REF_NCONV, 1), m);
    if (memcmp(m, r->gz.q, ref_mxbytes(32, V))) { fprintf(stderr, "  loss gradient\n"); bad++; }
    static const int cs[] = {0, 2, 13, 12, 28, 29, 30, 41, 43};
    for (int j = 0; j < (int)(sizeof cs / sizeof *cs); j++) {
        const int i = cs[j];
        const refcv *c = &r->cv[i];
        const int nl[3] = {n[0] >> c->lev, n[1] >> c->lev, n[2] >> c->lev};
        const size_t Vl = (size_t)nl[0] * nl[1] * nl[2];
        uint8_t *x = malloc(ref_mxbytes(c->ci, Vl)), *y = malloc(ref_mxbytes(c->ci > c->co ? c->ci : c->co, Vl));
        if (c->src < 0) memcpy(x, r->x.q, ref_mxbytes(32, Vl));
        else if (c->kind == RK_EA) ref_fold(r->a[c->src].q, r->a[c->src].C, r->a[c->src].n, x);
        else if (c->kind == RK_DA) {
            ref_unfold(r->a[i - 1].q, c->ci / 2, nl, m);
            ref_concat(m, r->a[2 * c->l + 1].q, c->ci / 2, Vl, x);
        } else memcpy(x, r->a[c->src].q, ref_mxbytes(c->ci, Vl));
        float bias[1280];
        const float s = c->kind == RK_RB ? r->p[r->soff + c->l - 1] : 1.f;
        for (int k = 0; k < c->rows; k++) bias[k] = (float)((double)s * r->p[c->b + k]);
        /* the tower's stream (NETSPEC 3): r_kb adds m_{k-1} as carried (bf16), e5b and r_kb write m_k's bf16 planes too */
        const int sk = ref_stream(r, i);
        uint16_t *rb = nullptr, *yb = sk >= 0 ? malloc((size_t)c->co * Vl * 2) : nullptr;
        if (c->kind == RK_RB) {
            rb = malloc((size_t)c->co * Vl * 2);
            for (int k = 0; k < c->co; k++) for (size_t v = 0; v < Vl; v++) rb[(size_t)k * Vl + v] = bf16_from_f32(r->mb[sk - 1][v * c->co + k]);
        }
        ref_conv_p p = {x, nullptr, nullptr, (const float *)r->weff + c->w, bias, y, c->ci, c->co, c->rows, 0, c->src >= 0, i == REF_HEAD ? REF_K : 0, 0,
                        {nl[0], nl[1], nl[2]}, rb, yb};
        ref_conv(&p, 0);
        if (sk >= 0) {
            size_t nd = 0;
            for (int k = 0; k < c->co; k++) for (size_t v = 0; v < Vl; v++) nd += yb[(size_t)k * Vl + v] != bf16_from_f32(r->mb[sk][v * c->co + k]);
            if (nd) { fprintf(stderr, "  conv %d forward: %zu values of the bf16 stream m_%d\n", i, nd, sk); bad++; }
        }
        free(rb); free(yb);
        if (i == REF_HEAD)   /* the net keeps the logits as fp16 planes (lg16.h) */
            for (size_t k = 0; k < (size_t)REF_K * V; k++) ((float *)y)[k] = lg16_to_f32(lg16_from_f32(((float *)y)[k]));
        if (i == REF_HEAD ? memcmp(y, r->logit, (size_t)REF_K * V * 4) : memcmp(y, r->a[i].q, ref_mxbytes(c->co, Vl))) {
            fprintf(stderr, "  conv %d forward\n", i); bad++;
        }
        const ref_t *gt = i == REF_HEAD ? &r->gz : &r->ga[i];
        if (i) {   /* backward-data: mask = the stored input (relu'd or not: only > 0 matters), res for r_ka and e_la */
            const ref_t *o = c->kind == RK_EA ? &r->gf[c->l] : c->kind == RK_DA ? &r->gc[c->l] : &r->ga[c->src];
            const uint8_t *res = c->kind == RK_RA ? r->ga[i + 1].q : nullptr;
            if (c->kind == RK_EA) {
                const ref_t *g = &r->gc[c->l - 1];
                ref_split(g->q, g->C / 2, g->V, m3, m4);
                ref_fold(m4, g->C / 2, g->n, m2);
                res = m2;
            }
            ref_conv_p b = {gt->q, res, x, (const float *)r->weff + c->w, nullptr, y, c->ci, c->co, c->rows, 1, 0, 0,
                            mx_seed(r->run, step, i, 1), {nl[0], nl[1], nl[2]}};
            ref_conv(&b, 0);
            if (memcmp(y, o->q, ref_mxbytes(c->ci, Vl))) { fprintf(stderr, "  conv %d backward-data\n", i); bad++; }
        }
        /* weight gradient -> the parameter gradient rows through ws_bwd, equal to the net's */
        const int N = 27 * c->ci;
        float *G = malloc((size_t)N * c->co * 4), *d = malloc(N * 4), *dw = malloc(N * 4);
        double gb[1280];
        ref_wgrad(gt->q, c->co, x, c->ci, c->src >= 0, nl, mx_seed(r->run, step, i, 2), G, gb, 0);
        for (int o = 0; o < c->rows; o++) {
            for (int k = 0; k < c->ci; k++)
                for (int t = 0; t < 27; t++) d[k * 27 + t] = G[((size_t)t * c->ci + k) * c->co + o];
            ws_bwd(r->p + c->w + (size_t)o * N, N, ws_a(s, r->p[c->g + o], ws_gain(c->src >= 0), N), d, dw);
            int off = s * gb[o] != r->g[c->b + o];
            for (int k = 0; k < N; k++) off += (double)dw[k] != r->g[c->w + (size_t)o * N + k];
            if (off) { fprintf(stderr, "  conv %d weight gradient row %d: %d values differ\n", i, o, off); bad++; break; }
        }
        free(G); free(d); free(dw); free(x); free(y);
    }
    for (int l = 0; l < 5; l++) {   /* the gradient copies: ga[u_l] = fold(up half of gc[l]), ga[e_lb] = unfold(gf[l + 1]) */
        const ref_t *g = &r->gc[l], *u = &r->ga[28 + 3 * (4 - l)], *e = &r->ga[2 * l + 1];
        ref_split(g->q, g->C / 2, g->V, m3, m4);
        ref_fold(m3, g->C / 2, g->n, m2);
        bad += memcmp(m2, u->q, ref_mxbytes(u->C, u->V)) != 0;
        ref_unfold(r->gf[l + 1].q, e->C, e->n, m2);
        bad += memcmp(m2, e->q, ref_mxbytes(e->C, e->V)) != 0;
    }
    /* round trips on random bytes */
    uint64_t rs = 9;
    for (size_t k = 0; k < ref_mxbytes(64, V); k++) m[k] = (uint8_t)rng(&rs);
    ref_fold(m, 64, n, m2);
    ref_unfold(m2, 64, n, m3);
    bad += memcmp(m, m3, ref_mxbytes(64, V)) != 0;
    ref_split(m, 32, V, m2, m3);
    ref_concat(m2, m3, 32, V, m4);
    bad += memcmp(m, m4, ref_mxbytes(64, V)) != 0;
    printf("  refprim: expand, loss, conv forward / backward-data and weight gradient of %d convs reproduce the net bit for bit: %s\n",
           (int)(sizeof cs / sizeof *cs), bad ? "NO" : "yes");
    free(m); free(m2); free(m3); free(m4);
    ref_close(r);
    {   /* a weighted voxel whose set holds none of the classes: refused (non-finite loss, message), not log(0); fine with weight 0 */
        const float lg[REF_K * 2] = {0.5f, -1, 2, 0, 1, -0.25f};
        uint8_t g2[4096] = {};
        const double l0 = ref_loss(lg, (uint8_t[2]){1, 8}, (uint8_t[2]){255, 0}, 2, 0, g2);
        const double l1 = ref_loss(lg, (uint8_t[2]){1, 8}, (uint8_t[2]){255, 9}, 2, 0, g2);
        const double l2 = ref_loss(lg, (uint8_t[2]){1, 0}, (uint8_t[2]){255, 9}, 2, 0, g2);
        bad += !fp_isfinite(l0) || !(l0 > 0) || fp_isfinite(l1) || fp_isfinite(l2);
    }
    return bad;
}
ULTRA_TEST(refprim);

/* mx.h: round trips at every scale, RN = nearest with ties to even, non-finite blocks, SR only to the two neighbours and unbiased,
   the device's SR formula, the expand code exact at scale byte 127 */
static int test_refmx(void)
{
    int bad = 0;
    static const float grid[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    for (int e = -126; e <= 125; e++)   /* every representable value round-trips at every scale with a finite amax (6 * 2^e) */
        for (int k = 0; k < 16; k++) {
            float v[32] = {0};
            v[0] = 6.f * exp2i(e);   /* fixes the block scale at e */
            v[1] = fp_setsign32(grid[k & 7] * exp2i(e), k & 8);   /* k = 8 is -0, by its bit */
            for (int sr = 0; sr < 2; sr++) {
                float w[32];
                memcpy(w, v, sizeof w);
                uint8_t q[16];
                const unsigned s = mx4_enc(w, sr ? 12345u : 0u, 77, 1, q);
                mx4_dec(q, s, w);
                const float want = fabsf(v[1]) < FLT_MIN ? fp_setsign32(0.f, fp_signbit(v[1])) : v[1];   /* subnormals flush (device FTZ) */
                if (s != (unsigned)(e + 127) || w[0] != v[0] || w[1] != want || fp_signbit(w[1]) != fp_signbit(want)) {
                    if (bad++ < 5) fprintf(stderr, "  round trip e %d k %d sr %d: s %u %g -> %g\n", e, k, sr, s, v[1], w[1]);
                }
            }
        }
    uint64_t rs = 1;
    for (int i = 0; i < 2000000; i++) {   /* RN = nearest grid point, ties to the even code; saturation; NaN */
        const float x = (float)((unif(&rs) * 2 - 1) * (i % 3 ? 7.0 : 0.3));
        const float y = i % 997 ? x : (float)((i / 997 % 31) * 0.25 - 3.75);   /* exact ties and grid points */
        const float a = fabsf(y);
        int best = 0;
        for (int k = 1; k < 8; k++) {
            const float dk = fabsf(a - grid[k]), db = fabsf(a - grid[best]);
            if (dk < db || (dk == db && !(k & 1))) best = k;
        }
        const unsigned want = (unsigned)best | (fp_signbit(y) ? 8u : 0u), got = e2m1_rn(y);
        if (got != want && bad++ < 5) fprintf(stderr, "  rn %.9g: %u want %u\n", y, got, want);
    }
    if (e2m1_rn(INFINITY) != 7 || e2m1_rn(-INFINITY) != 15 || e2m1_rn(NAN) != 7 || e2m1_rn(-NAN) != 7 || e2m1_rn(1e30f) != 7) {
        fprintf(stderr, "  rn non-finite\n"); bad++;
    }
    {   /* non-finite blocks: scale 0xFF */
        float v[32] = {1.f, NAN};
        uint8_t q[16];
        float w[32]; memcpy(w, v, sizeof w);
        if (mx4_enc(w, 0, 0, 1, q) != 255) { fprintf(stderr, "  NaN block scale\n"); bad++; }
        v[1] = INFINITY; memcpy(w, v, sizeof w);
        if (mx4_enc(w, 9, 0, 1, q) != 255) { fprintf(stderr, "  inf block scale\n"); bad++; }
        float z[32] = {0};
        if (mx4_enc(z, 0, 0, 1, q) != 1 || mx_exp(6.f, 1.f / 6.f) != 0 || mx_exp(6.0001f, 1.f / 6.f) != 1 || mx_exp(3.f, 1.f / 6.f) != -1) {
            fprintf(stderr, "  mx_exp\n"); bad++;
        }
    }
    for (int i = 0; i < 4000; i++) {   /* SR: only the two neighbours, unbiased */
        const float x = (float)((unif(&rs) * 2 - 1) * 6.5);
        const float a = fminf(fabsf(x), 6.f);
        int lo = 0;
        while (lo < 7 && grid[lo + 1] <= a) lo++;
        const int hi = lo < 7 && grid[lo] < a ? lo + 1 : lo;
        double sum = 0;
        const int nd = 4096;
        for (int k = 0; k < nd; k++) {
            const unsigned nib = e2m1_sr(x, (unsigned)(sr_hash(0xabcdu, (uint64_t)i * nd + k) & 0xffff));
            const int m = (int)(nib & 7);
            if ((m != lo && m != hi) || (m && (nib >> 3) != (unsigned)fp_signbit(x))) {
                if (bad++ < 5) fprintf(stderr, "  sr %g -> %u (lo %d hi %d)\n", x, nib, lo, hi);
            }
            sum += e2m1_dec(nib);
        }
        const double gap = grid[hi] - grid[lo], p = gap > 0 ? (a - grid[lo]) / gap : 0;
        const double sd = gap * sqrt(p * (1 - p) / nd), want = fp_setsign64(a, fp_signbit(x)), err = fabs(sum / nd - want);
        if (err > 5 * sd + 2.0 * gap / 65536) { if (bad++ < 5) fprintf(stderr, "  sr mean %g: %g (sd %g)\n", x, sum / nd, sd); }
    }
    {   /* whole blocks through mx4_qdq: the magnitude error sum(err sign v) must be within 5 sigma of 0 */
        double se = 0, s2 = 0;
        for (int i = 0; i < 200000; i++) {
            float v[32], w[32];
            for (int c = 0; c < 32; c++) v[c] = (float)((unif(&rs) * 2 - 1) * exp(4 * unif(&rs)));
            memcpy(w, v, sizeof w);
            mx4_qdq(w, mx_seed(3, i, 1, 0), (uint64_t)i * 4, 1);
            for (int c = 0; c < 32; c++) { const double e = ((double)w[c] - v[c]) * (v[c] < 0 ? -1 : 1); se += e; s2 += e * e; }
        }
        const double zs = se / sqrt(s2);
        printf("  mx: block SR magnitude bias %.2f sigma over 6.4M values\n", zs);
        if (fabs(zs) > 5) bad++;
    }
    for (int i = 0; i < 4000000; i++) {   /* e2m1_sr against the device's sr_e2m1_nib written literally */
        const float x = i % 1000 ? (float)((unif(&rs) * 2 - 1) * 7) : i % 3000 ? INFINITY : -INFINITY;
        const unsigned u16 = (unsigned)(rng(&rs) & 0xffff);
        const float a = fabsf(x), tt = fminf(fminf(a + a, a + 2.f), fmaf(a, 0.5f, 4.f)), s = tt + (u2f(0x3f800000u | (u16 << 7)) - 1.f);
        const unsigned want = (s >= 7.f ? 7u : (unsigned)s) | (f2u(x) >> 28 & 8u);
        if (e2m1_sr(x, u16) != want && bad++ < 5) fprintf(stderr, "  sr literal %.9g %u\n", x, u16);
    }
    for (int v = 0; v < 256; v++) {   /* expand code is exact on the grid at scale byte 127 */
        int sum = 0;
        for (int k = 0; k < 32; k++) {
            const int c = (v - 8 * k < 0 ? 0 : v - 8 * k > 8 ? 8 : v - 8 * k) - 4;
            if (e2m1_dec(e2m1_rn((float)c)) != (float)c) bad++;
            sum += c + 4;
        }
        if (sum != v) bad++;
    }
    return bad;
}
ULTRA_TEST(refmx);

/* fp32 against fp64 on the same parameters (32^3). The gradient bound is loose: a relu mask that flips between the two precisions
   changes one of ~1e6 equal-size terms of a level-0 gradient */
static int test_ref32(void)
{
    const int n[3] = {32, 32, 32};
    enum { V = 32 * 32 * 32 };
    static uint8_t ct[V], set[V], wt[V];
    rnd_data(ct, set, wt, V, 7);
    ref *a = ref_open(REF_F64, 21, 0), *b = ref_open(REF_F32, 21, 0);
    perturb(a, 22); perturb(b, 22);
    const double la = ref_grad(a, ct, set, wt, n, 0), lb = ref_grad(b, ct, set, wt, n, 0);
    double dn = 0, gn = 0, lg = 0;
    for (size_t i = 0; i < a->np; i++) { dn += (a->g[i] - b->g[i]) * (a->g[i] - b->g[i]); gn += a->g[i] * a->g[i]; }
    for (size_t i = 0; i < (size_t)REF_K * V; i++) lg = fmax(lg, fabs(a->logit[i] - b->logit[i]));
    const double rl = fabs(la - lb) / la, rg = sqrt(dn / gn);
    size_t flips = 0, nact = 0;   /* stored pre-activations whose sign (the relu mask) differs */
    for (int i = 0; i < REF_HEAD; i++)
        for (size_t k = 0; k < a->a[i].V * a->a[i].C; k++) {
            flips += (((const double *)a->a[i].f)[k] > 0) != (((const float *)b->a[i].f)[k] > 0);
            nact++;
        }
    printf("  ref32: fp32 vs fp64: loss %.3e rel, gradient %.3e rel (L2), logits %.3e max abs; relu masks differ at %zu of %zu "
           "stored values (each flip moves the gradient by ~1e-3 relative)\n", rl, rg, lg, flips, nact);
    ref_close(a); ref_close(b);
    return !(fp_lt(rl, 1e-5) && fp_lt(rg, 1e-2) && fp_lt(lg, 1e-3));
}
ULTRA_TEST(ref32);

/* refused calls (rev2-views 12): no class sets, no weights, a window side that is not a multiple of 32 give a message, NaN, bad set
   and a zero gradient (before: 0 with the last window's gradient left, a null dereference, exit(1)); ref_infer returns -1 there.
   The buffers of the last good window stay: the same window again gives the same loss */
static int test_refnull(void)
{
    const int n[3] = {32, 32, 32}, odd[3] = {32, 48, 40};
    enum { V = 32 * 32 * 32 };
    static uint8_t ct[V], set[V], wt[V], prob[REF_K * 32 * 48 * 40], ct2[32 * 48 * 40];
    rnd_data(ct, set, wt, V, 9);
    memset(ct2, 100, sizeof ct2);
    ref *r = ref_open(REF_F32, 5, 0);
    int bad = 0;
    const double l0 = ref_grad(r, ct, set, wt, n, 0);
    bad += !fp_isfinite(l0) || r->bad;
    const double ls = ref_grad(r, ct, nullptr, wt, n, 0);
    int gz = 1;
    for (size_t i = 0; i < r->np; i++) gz &= r->g[i] == 0;
    printf("  no class sets: loss %g, bad %d, gradient %s\n", ls, r->bad, gz ? "zero" : "left (wrong)");
    bad += fp_isfinite(ls) || !r->bad || !gz;
    const double lw = ref_eval(r, ct, set, nullptr, n);
    printf("  no weights: loss %g, bad %d\n", lw, r->bad);
    bad += fp_isfinite(lw) || !r->bad;
    const double lo = ref_grad(r, ct2, ct2, ct2, odd, 0);
    printf("  window 32x48x40: loss %g, bad %d\n", lo, r->bad);
    bad += fp_isfinite(lo) || !r->bad;
    const int ri = ref_infer(r, ct2, odd, prob);
    printf("  ref_infer on 32x48x40: %d\n", ri);
    bad += ri != -1;
    const double l1 = ref_grad(r, ct, set, wt, n, 0);
    printf("  the first window again: loss %.9g (first %.9g), bad %d\n", l1, l0, r->bad);
    bad += l1 != l0 || r->bad;
    ref_close(r);
    return bad;
}
ULTRA_TEST(refnull);

/* fp32 and fp4. With the residual scales s held at 0: every residual block is the identity, every up conv nearest-neighbour (all 8
   sub-voxels of a channel equal), the residual convs' W, b, g get zero gradient and the scales s do not. At the initialisation itself
   (s = 1/sqrt(8), NETSPEC 2): every s is that value, no block is the identity (fp4 too: the bf16 stream keeps
   every addition, where the former MX4 stream left 2 of 8 blocks unchanged) and every block's convs get gradient */
static int test_refinit(void)
{
    const int n[3] = {32, 32, 64};
    enum { V = 32 * 32 * 64 };
    static uint8_t ct[V], set[V], wt[V];
    rnd_data(ct, set, wt, V, 8);
    int bad = 0;
    for (int m = REF_F32; m <= REF_FP4; m++)
        for (int z = 1; z >= 0; z--) {   /* z: the scales zeroed */
            ref *r = ref_open(m, 5, 0);
            int sv = 0;
            for (int k = 0; k < 8; k++) {
                sv += r->p[r->soff + k] != (float)(1.0 / sqrt(8.0));
                if (z) r->p[r->soff + k] = 0;
            }
            ref_grad(r, ct, set, wt, n, 1);
            int id = 0, nn = 0, zg = 0, sg = 0, ng = 0;
            for (int k = 1; k <= 8; k++) {
                const ref_t *y = &r->a[11 + 2 * k], *x = &r->a[r->cv[10 + 2 * k].src];
                int d = 0;   /* by value: a stored -0 comes back +0 ((0 + res) + 0, as the device). FP4: the stream as carried (bf16, NETSPEC 3;
                                m_1's MX4 is that of bf16(m_0), not of m_0's fp32 value) */
                const float *yf = m == REF_FP4 ? r->mb[k] : (const float *)y->f, *xf = m == REF_FP4 ? r->mb[k - 1] : (const float *)x->f;
                for (size_t i = 0; i < y->V * y->C; i++) d += yf[i] != xf[i];
                id += d == 0;
                const refcv *ca = &r->cv[10 + 2 * k], *cb = &r->cv[11 + 2 * k];
                int gk = 0;
                for (size_t i = ca->w; i < cb->w + (size_t)cb->co * 27 * cb->ci; i++) gk += r->g[i] != 0;
                for (int o = 0; o < 192; o++) gk += (r->g[ca->b + o] != 0) + (r->g[ca->g + o] != 0) + (r->g[cb->b + o] != 0) + (r->g[cb->g + o] != 0);
                zg += gk;
                ng += gk == 0;
                sg += !(r->g[r->soff + k - 1] != 0 && fp_isfinite(r->g[r->soff + k - 1]));
            }
            for (int l = 0; l < 5; l++) {
                const ref_t *u = &r->a[28 + 3 * (4 - l)];
                const int w = u->C / 8;
                for (size_t v = 0; v < u->V; v++)
                    for (int s = 1; s < 8; s++) nn += memcmp((const float *)u->f + v * u->C + s * w, (const float *)u->f + v * u->C, w * 4) != 0;
            }
            printf("  refinit %s, s %s: s not 1/sqrt(8) at open %d of 8; residual blocks the identity %d of 8, up-conv voxels not "
                   "nearest-neighbour %d, nonzero residual W/b/g gradients %d (blocks without any %d), zero s gradients %d\n",
                   m == REF_F32 ? "fp32" : "fp4", z ? "zeroed" : "at init", sv, id, nn, zg, ng, sg);
            bad += sv + nn + sg + (z ? (8 - id) + zg : id + ng);
            ref_close(r);
        }
    return bad;
}
ULTRA_TEST(refinit);

/* FP4 is deterministic and independent of the thread count; SR changes with the step */
static int test_refdet(void)
{
    const int n[3] = {32, 32, 32};
    enum { V = 32 * 32 * 32 };
    static uint8_t ct[V], set[V], wt[V];
    rnd_data(ct, set, wt, V, 9);
    ref *a = ref_open(REF_FP4, 41, 3), *b = ref_open(REF_FP4, 41, 0);
    perturb(a, 42); perturb(b, 42);
    const double la = ref_grad(a, ct, set, wt, n, 5), lb = ref_grad(b, ct, set, wt, n, 5);
    int bad = la != lb || memcmp(a->g, b->g, a->np * 8) != 0;
    for (int i = 0; i < REF_HEAD; i++) bad += memcmp(a->ga[i].q, b->ga[i].q, ref_mxbytes(a->ga[i].C, a->ga[i].V)) != 0;
    ref_grad(b, ct, set, wt, n, 6);
    double d = 0, s = 0;
    for (size_t i = 0; i < a->np; i++) { d += (a->g[i] - b->g[i]) * (a->g[i] - b->g[i]); s += a->g[i] * a->g[i]; }
    printf("  refdet: 3 threads vs %d: %s; step 5 vs 6 gradient change %.3f (L2 rel)\n", b->threads, bad ? "DIFFER" : "identical", sqrt(d / s));
    bad += !fp_lt(0, d);
    ref_close(a); ref_close(b);
    return bad;
}
ULTRA_TEST(refdet);

/* receptive field at 64^3: which input voxels influence the logits of the corner voxel (0, 0, 0) (fp32, d logit / d expand(ct)),
   at initialisation and with nonzero residual scales */
static int test_refrf(void)
{
    const int n[3] = {64, 64, 64};
    enum { V = 64 * 64 * 64 };
    uint8_t *ct = malloc(V), *set = malloc(V), *wt = calloc(V, 1);
    rnd_data(ct, set, wt, V, 10);
    memset(wt, 0, V);
    wt[0] = 255;
    set[0] = 1;
    int bad = 0;
    for (int pass = 0; pass < 2; pass++) {
        ref *r = ref_open(REF_F32, 51, 0);
        if (pass) perturb(r, 52);
        r->want_gx = 1;
        ref_grad(r, ct, set, wt, n, 0);
        size_t nz = 0;
        int far = 0;
        for (size_t v = 0; v < V; v++) {
            int any = 0;
            for (int k = 0; k < 32; k++) any |= ((const float *)r->gx.f)[v * 32 + k] != 0;
            if (!any) continue;
            nz++;
            const int z = (int)(v / (64 * 64)), y = (int)(v / 64 % 64), x = (int)(v % 64), d = z > y ? (z > x ? z : x) : (y > x ? y : x);
            far = d > far ? d : far;
        }
        printf("  refrf %s: %zu of %d input voxels influence the corner voxel's logits (%.1f%%), farthest at Chebyshev distance %d\n",
               pass ? "perturbed" : "at init", nz, V, 100.0 * nz / V, far);
        bad += nz != V;
        ref_close(r);
    }
    free(ct); free(set); free(wt);
    return bad;
}
ULTRA_TEST(refrf);

/* ---- planted classes: a curved papyrus sheet in air with ink blobs on its upper face (2-voxel band), ink a little brighter ---- */
static void plant(const int n[3], uint64_t s, uint8_t *ct, uint8_t *set, uint8_t *wt)
{
    const int D = n[0], H = n[1], W = n[2];
    const double z0 = D * (0.3 + 0.2 * unif(&s)), a = 2 + 3 * unif(&s), b = 1 + 2 * unif(&s), px = 4 + 4 * unif(&s), py = 4 + 4 * unif(&s);
    const double ph = 6.3 * unif(&s), th = 6 + 4 * unif(&s);
    double bx[6], by[6], br[6];
    for (int k = 0; k < 6; k++) { bx[k] = W * unif(&s); by[k] = H * unif(&s); br[k] = 3 + 5 * unif(&s); }
    size_t cnt[3] = {0};
    for (int z = 0; z < D; z++)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                const size_t v = ((size_t)z * H + y) * W + x;
                const double dz = z - (z0 + a * sin(x / px + ph) + b * cos(y / py));
                int ink = 0;
                for (int k = 0; k < 6; k++) ink |= (x - bx[k]) * (x - bx[k]) + (y - by[k]) * (y - by[k]) < br[k] * br[k];
                const int in = dz >= 0 && dz < th, cls = !in ? 0 : ink && dz < 2 ? 2 : 1;
                const double g = (cls == 0 ? 25 : cls == 1 ? 120 : 150) + (cls ? 15 : 10) * (2 * unif(&s) - 1) * 1.7;
                ct[v] = (uint8_t)(g < 1 ? 1 : g > 255 ? 255 : g);
                set[v] = (uint8_t)(1 << cls);
                cnt[cls]++;
            }
    size_t mn = (size_t)-1;   /* inverse class frequency, the rarest class at 255 */
    for (int k = 0; k < 3; k++) if (cnt[k] && cnt[k] < mn) mn = cnt[k];
    for (size_t v = 0; v < (size_t)D * H * W; v++) {
        const int k = set[v] == 1 ? 0 : set[v] == 2 ? 1 : 2;
        wt[v] = (uint8_t)fmax(1, round(255.0 * mn / cnt[k]));
    }
}
/* class recall of the argmax over the logits and the ink IoU */
static void score(const ref *r, const uint8_t *set, size_t V, double rec[3], double *iou)
{
    size_t hit[3] = {0}, tot[3] = {0}, in = 0, un = 0;
    for (size_t v = 0; v < V; v++) {
        int am = 0;
        for (int k = 1; k < REF_K; k++) if (r->logit[k * V + v] > r->logit[am * V + v]) am = k;
        const int t = set[v] == 1 ? 0 : set[v] == 2 ? 1 : 2;
        tot[t]++; hit[t] += am == t;
        in += am == 2 && t == 2; un += am == 2 || t == 2;
    }
    for (int k = 0; k < 3; k++) rec[k] = tot[k] ? (double)hit[k] / tot[k] : 0;
    *iou = un ? (double)in / un : 0;
}
/* train the reference on planted windows with an optimiser of opt.h: fixed: one window (overfit), else a fresh window per step and
   a held-out evaluation; returns the final training (fixed) or evaluation loss */
static double plant_run(int mode, int size, int steps, int fixed, int kind, double lr, uint64_t seed, int every, double *first)
{
    const int n[3] = {size, size, size};
    const size_t V = (size_t)size * size * size;
    uint8_t *ct = malloc(V), *set = malloc(V), *wt = malloc(V), *ect = malloc(4 * V), *eset = malloc(4 * V), *ewt = malloc(4 * V);
    ref *r = ref_open(mode, seed, 0);
    opt_seg seg[REF_NCONV + 1];
    opt *o = opt_open(kind, seg, ref_segs(r, seg), r->np, seed);
    opt_lr(o, lr);
    float *g = malloc(r->np * 4), *ema = malloc(r->np * 4);
    memcpy(ema, r->p, r->np * 4);
    for (int k = 0; k < 4; k++) plant(n, 1000 + k, ect + k * V, eset + k * V, ewt + k * V);
    plant(n, seed * 7919, ct, set, wt);
    double l = 0, out = 0;
    const char *name = mode == REF_FP4 ? "fp4 " : "fp32";
    for (int t = 0; t <= steps; t++) {
        if (!fixed && t < steps) plant(n, seed * 7919 + t, ct, set, wt);
        l = t < steps ? ref_grad(r, ct, set, wt, n, t) : ref_eval(r, ct, set, wt, n);
        if (!t) *first = l;
        if (t % every == 0 || t == steps) {
            if (fixed) printf("    %s seed %d step %4d: loss %.4f\n", name, (int)seed, t, l);
            else {
                double el = 0, rec[3], iou, ri = 0, ii = 0;
                for (int k = 0; k < 4; k++) {
                    el += ref_eval(r, ect + k * V, eset + k * V, ewt + k * V, n) / 4;
                    score(r, eset + k * V, V, rec, &iou);
                    ri += rec[2] / 4; ii += iou / 4;
                }
                printf("    %s seed %d step %4d: train loss %.4f, held-out loss %.4f, ink recall %.3f, ink IoU %.3f\n", name, (int)seed, t, l, el, ri, ii);
                out = el;
            }
            fflush(stdout);
        }
        if (t == steps) break;
        for (size_t i = 0; i < r->np; i++) g[i] = (float)r->g[i];
        opt_step(o, r->p, g, ema);
    }
    opt_close(o);
    ref_close(r);
    free(ct); free(set); free(wt); free(ect); free(eset); free(ewt); free(g); free(ema);
    return fixed ? l : out;
}
/* overfit one 32^3 planted window, fp32 and fp4, AdamW 3e-4 (1e-3 spikes in fp32), 60 steps: the loss must fall below 5% of its start */
static int test_refoverfit(void)
{
    int bad = 0;
    for (int m = REF_F32; m <= REF_FP4; m++) {
        double l0;
        const double l = plant_run(m, 32, 60, 1, 0, 3e-4, 1, 10, &l0);
        printf("  refoverfit %s: loss %.4f -> %.4f\n", m == REF_F32 ? "fp32" : "fp4", l0, l);
        bad += !fp_lt(l, 0.05 * l0);
    }
    return bad;
}
ULTRA_TEST(refoverfit);
static int refplant(int argc, char **argv)
{
    int size = 32, steps = 300, seeds = 3, fixed = 0, kind = 0, every = 25;
    double lr = 1e-3;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--size")) size = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--steps")) steps = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--seeds")) seeds = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--fixed")) fixed = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--opt")) kind = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--every")) every = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--lr")) lr = atof(argv[i + 1]);
        else { fprintf(stderr, "refplant: unknown option %s\n", argv[i]); return 2; }
    }
    for (int s = 1; s <= seeds; s++)
        for (int m = REF_F32; m <= REF_FP4; m++) {
            double l0;
            const double l = plant_run(m, size, steps, fixed, kind, lr, (uint64_t)s, every, &l0);
            printf("refplant %s seed %d: %s loss %.4f -> %.4f\n", m == REF_F32 ? "fp32" : "fp4 ", s, fixed ? "train" : "held-out", l0, l);
        }
    return 0;
}
ULTRA_CMD(refplant, refplant, "CPU reference on planted ink, fp32 vs fp4: --size 32 --steps 300 --seeds 3 --fixed 0|1 --opt 0 --lr 1e-3 --every 25");

/* the tower's residual stream carried in bf16 (NETSPEC 3, user 2026-12-04). Every block's residual scale set so that its addition
   add_k = s (conv(relu(m_{k-1})) + b) has 2 % of the stream's RMS (64^3, no mask). Kept = <stored m_k - m_{k-1}, add_k> / |add_k|^2,
   per block and over the tower (m_8 - m_0 against the sum of the additions):
     bf16  the reference as it runs (ref.mb): must keep > 0.95 of every addition and of their sum;
     MX4   the same additions under the former storage, m_k = MX4(MX4(m_{k-1}) + add_k) (additions below an e2m1 step, 33-50 % of a
           value, round away): must lose a visible part of them (kept < 0.9 over the tower);
     SR    the gradient path's rounding (MX4 exact SR, unchanged): MX4 SR(MX4(m_{k-1}) + add_k) keeps each addition on average over
           256 draws (unbiased; |kept - 1| < 0.1) */
static double dotf(const float *a, const float *b, size_t n) { double s = 0; for (size_t i = 0; i < n; i++) s += (double)a[i] * b[i]; return s; }
static int test_resbf16(void)
{
    const int n[3] = {64, 64, 64}, C = 192;
    enum { V = 64 * 64 * 64, V5 = 8, NV = V5 * 192, ND = 256 };
    static uint8_t ct[V], set[V], wt[V], prob[REF_K * V];
    rnd_data(ct, set, wt, V, 51);
    ref *r = ref_open(REF_FP4, 53, 0);
    perturb(r, 54);
    float *add = malloc((size_t)8 * NV * 4), *pl = malloc(NV * 4), *x = malloc(NV * 4), *y = malloc(NV * 4), *m0 = malloc(NV * 4);
    double kb[8], km[8], ks[8], ratio[8];
    int bad = 0;
    for (int pass = 0; pass < 2; pass++) {
        ref_infer(r, ct, n, prob);
        for (int k = 1; k <= 8; k++) {
            const int i = 11 + 2 * k, ia = i - 1;
            const refcv *c = &r->cv[i];
            const float s = r->p[r->soff + k - 1];
            float bias[192];
            for (int o = 0; o < C; o++) bias[o] = (float)((double)s * r->p[c->b + o]);
            /* the addition as the forward computed it: the conv of relu(MX4 r_ka's output) with the effective weights (s folded), plus s b */
            ref_conv(&(ref_conv_p){r->a[ia].q, nullptr, nullptr, (const float *)r->weff + c->w, bias, pl, C, C, C, 0, 1, C, 0, {2, 2, 2}}, 1);
            float *a = add + (size_t)(k - 1) * NV;
            for (int o = 0; o < C; o++) for (size_t v = 0; v < V5; v++) a[v * C + o] = pl[(size_t)o * V5 + v];
            const double aa = dotf(a, a, NV), mm = dotf(r->mb[k - 1], r->mb[k - 1], NV);
            ratio[k - 1] = sqrt(aa / mm);
            if (!pass) { r->p[r->soff + k - 1] = (float)(s * 0.02 / ratio[k - 1]); continue; }
            for (size_t j = 0; j < NV; j++) y[j] = r->mb[k][j] - r->mb[k - 1][j];
            kb[k - 1] = dotf(y, a, NV) / aa;
            memcpy(x, r->mb[k - 1], NV * 4);
            for (size_t j = 0; j < NV; j += 32) mx4_qdq(x + j, 0, 0, 1);   /* MX4(m_{k-1}), RN */
            for (size_t j = 0; j < NV; j++) y[j] = x[j] + a[j];
            for (size_t j = 0; j < NV; j += 32) mx4_qdq(y + j, 0, 0, 1);
            for (size_t j = 0; j < NV; j++) y[j] -= x[j];
            km[k - 1] = dotf(y, a, NV) / aa;
            double sk = 0;
            for (int d = 0; d < ND; d++) {
                for (size_t j = 0; j < NV; j++) y[j] = x[j] + a[j];
                for (size_t j = 0; j < NV; j += 32) mx4_qdq(y + j, mx_seed(r->run, (uint64_t)d, i, 1), j / 32 * 4, 1);
                for (size_t j = 0; j < NV; j++) y[j] -= x[j];
                sk += dotf(y, a, NV) / aa;
            }
            ks[k - 1] = sk / ND;
        }
    }
    /* over the tower: bf16 as run; MX4 the chain of the same additions */
    float *sa = calloc(NV, 4);
    for (int k = 0; k < 8; k++) for (size_t j = 0; j < NV; j++) sa[j] += add[(size_t)k * NV + j];
    const double ss = dotf(sa, sa, NV);
    for (size_t j = 0; j < NV; j++) y[j] = r->mb[8][j] - r->mb[0][j];
    const double tb = dotf(y, sa, NV) / ss;
    memcpy(m0, r->mb[0], NV * 4);
    for (size_t j = 0; j < NV; j += 32) mx4_qdq(m0 + j, 0, 0, 1);
    memcpy(x, m0, NV * 4);
    for (int k = 0; k < 8; k++) {
        for (size_t j = 0; j < NV; j++) x[j] += add[(size_t)k * NV + j];
        for (size_t j = 0; j < NV; j += 32) mx4_qdq(x + j, 0, 0, 1);
    }
    for (size_t j = 0; j < NV; j++) y[j] = x[j] - m0[j];
    const double tm = dotf(y, sa, NV) / ss;
    printf("  resbf16 64^3: per block |add| / |m|, then kept by the bf16 stream / by MX4 storage / by the gradient's SR (mean of %d draws)\n", ND);
    for (int k = 0; k < 8; k++) {
        printf("    r%db  %.4f   bf16 %.4f   mx4 %.4f   sr %.4f\n", k + 1, ratio[k], kb[k], km[k], ks[k]);
        bad += !fp_lt(0.95, kb[k]) || !fp_lt(fabs(ks[k] - 1), 0.1) || !fp_lt(ratio[k], 0.04) || !fp_lt(0.01, ratio[k]);
    }
    printf("    tower: bf16 keeps %.4f of the summed additions, MX4 storage %.4f\n", tb, tm);
    bad += !fp_lt(0.95, tb) || !fp_lt(tm, 0.9);
    free(add); free(pl); free(x); free(y); free(m0); free(sa);
    ref_close(r);
    return bad;
}
ULTRA_TEST(resbf16);

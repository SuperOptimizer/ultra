/* `ultra probe` (docs/SSL.md 4d and 6): how much of a target volume a frozen net's features carry, measured in C with no other tool.

   Inputs: a CT array and a target array on the same grid (u8; --tenc 0: p = v / 255; --tenc 1: 0 = no target, p = (v - 1) / 254, the
   `soft` encoding of ultra xfer), a net (--ckpt, or --seed for a random-init net, or --raw 1 for no net at all).
   Boxes: cubes of --win voxels on a grid of that pitch, in a hashed order, kept when at least --live of their voxels are not mask.
   A box wholly inside --test-z is a test box, a box wholly outside is a fit box, the rest are dropped (the held-out z range of a
   scroll: fit outside, test inside). Voxels: --per-box live voxels per box, drawn by a hash of the box origin (the same voxels for
   every net, so two runs are paired), at least --margin voxels from the box faces (zero padding, SSL.md 2). With --tvoid T
   (the scan's T_void, NETSPEC 4) only material voxels, ct >= T, are drawn: ink against papyrus, the domain of the soft-target
   loss; without it every live voxel is, and the air inside the scroll makes any grey-value arm look better than it is.
   Row of a voxel: ct / 255, the 5^3 mean of ct / 255, then the bottleneck (192), d_3 (128) and d_0 (32) values of the cell holding
   the voxel (feat.h). Arms (column subsets): prior (intercept only), ct, ct+mean5, bottleneck, d3, d0, all (the three tensors).
   Probe: logistic regression on the soft target (soft cross-entropy), columns standardised on the fit rows, Newton steps with
   step halving to convergence; the only constant is a ridge of 1e-6 of the Hessian's mean diagonal, which keeps a dead or
   duplicated column from making the system singular and does not act as a regulariser at this size.
   Scores against the teacher on the test voxels:
     AUC          teacher binarised at 0.5, ties half; over all pairs of test voxels
     AUC in box   the same over pairs of voxels of one box only: what a box-wide quantity (its median grey, its mean ink) cannot give
     soft CE      mean of -t log p - (1 - t) log(1 - p), nats; the prior arm's is the yardstick
     prec@frac    precision among the top-scored voxels, as many as the teacher calls ink (>= 0.5): precision = recall there
   each with a spatial block jackknife standard error: block = test box, delete one box at a time. It is the error of the test
   sample; the fit sample's is not in it. --out writes the delete-one values, and --compare A.tsv:arm B.tsv:arm gives the paired
   difference of two arms or two runs on the same boxes with its jackknife error (the promotion test of SSL.md 6 rung 1).
   Long range (SSL.md 1, 4d), on test boxes:
     --holes h,..  a cube of side h at the box centre is filled with the box's median grey (the masking of SSL.md 1: fill, not 0);
                   the probes are scored on voxels of the central (h/2)^3 of the hole, with and without the fill
     --occl N      on the first N test boxes: the shell of voxels at Chebyshev distance [r, r + 16) from the centre is filled the
                   same way, r = 16, 32, ..; reported per r: the change of each arm's soft CE on the central 32^3, and the relative
                   change of each tensor there (RMS of the difference over RMS of the value)
   Position leak (SSL.md 2, 6): --target @edge needs no target volume: the target of a voxel is 1 when it lies in the outer half
   (by volume) of the scored cube, the part nearer the window faces, 0 in the inner half. A probe that beats chance there reads the
   place in the crop off the features (zero padding); the within-box AUC is the number, chance is 0.5.
   Low label: --nfit limits the fit boxes; --finetune N runs N optimiser steps of the whole net on the fit boxes first (class set of a
   voxel drawn per step: {ink} with probability t, else {void, papyrus}: an unbiased draw of the soft cross-entropy's gradient
   through the existing class-set loss), then copies the masters into the EMA (the 0.999 EMA lags a short run) and adds the arm
   p_ink, the net's own output, to every table; --save-ckpt keeps the tuned net (for --ckpt of a later --load run). */
#include "feat.h"
#include "probe.h"
#include "ref.h"
#include "zarr.h"
#include "fill.h"
#include "fp.h"
#include <ftw.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { NC = PROBE_NC, MAXH = 4, MAXR = 32, CEN = 16 /* half side of the occlusion curve's centre cube */, SHELL = 16 };
typedef struct { const char *name; int c0, c1; } arm_t;
static const arm_t ARM[] = {{"prior", 0, 0}, {"ct", 0, 1}, {"ct+mean5", 0, 2}, {"bottleneck", 2, 194}, {"d3", 194, 322}, {"d0", 322, 354}, {"all", 2, 354}, {"p_ink", 0, 0}};
enum { NARM = 7, A_NET = 3, A_PINK = 7, NA = 8 };
static const int FCOL[NET_FEATS + 1] = {2, 194, 322, 354};

typedef struct { double b[NARM], w[NARM][NC]; } probe;   /* score of arm a = b[a] + sum over its columns of w[a][j] x[j] */

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint64_t mix(uint64_t z)
{
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static uint64_t rng(uint64_t *s) { return mix((*s += 0x9e3779b97f4a7c15ull)); }
static double softplus(double a) { return (a > 0 ? a : 0) + log1p(exp(a > 0 ? -a : a)); }
static double sigm(double a) { return a >= 0 ? 1 / (1 + exp(-a)) : exp(a) / (1 + exp(a)); }

/* ---------------- metrics and the block jackknife ----------------
   Exact rank metrics on the scores themselves (no binning: weak arms span a narrow logit range, and a histogram's ties pulled them
   toward 0.5): AUC = Mann-Whitney U / (P N) with ties counted half, the teacher binarised at 0.5; precision among the P top-scored
   voxels, a tie group that straddles the cut taken in proportion. The delete-one-block values come from the pairs each block takes
   part in (U without block g = U - A_g - B_g + W_g: its positives against every negative, every positive against its negatives,
   less the pairs inside it counted twice), so the jackknife costs O(N log N), and the precision's from one pass over the sorted
   scores per block. */
typedef struct { double *s; float *t; size_t n, cap; double ce; } mblk;   /* one block's test voxels under one arm: scores, targets */
typedef struct { double auc, ce, prec, aucw, n, npos; } mres;
enum { M_AUC, M_CE, M_PREC, M_AUCW, NMET };
static const char *const MET[NMET] = {"auc", "ce", "prec", "aucw"};
static double mget(const mres *r, int k) { return k == M_AUC ? r->auc : k == M_CE ? r->ce : k == M_PREC ? r->prec : r->aucw; }

static void m_add(mblk *b, double a, double t)
{
    if (!fp_isfinite(a)) a = 0;
    if (b->n == b->cap) {
        b->cap = b->cap ? 2 * b->cap : 256;
        b->s = realloc(b->s, sizeof *b->s * b->cap), b->t = realloc(b->t, sizeof *b->t * b->cap);
    }
    b->s[b->n] = a, b->t[b->n] = (float)t, b->n++;
    b->ce += softplus(a) - t * a;
}
static void m_free(mblk *b, size_t n)
{
    for (size_t i = 0; i < n; i++) free(b[i].s), free(b[i].t), b[i] = (mblk){};
}
static int cmpd(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
/* in v[0..n) (ascending): how many are below x, and how many equal it */
static void below_eq(const double *v, size_t n, double x, size_t *lo, size_t *eq)
{
    size_t a = 0, b = n;
    while (a < b) { const size_t m = (a + b) / 2; if (v[m] < x) a = m + 1; else b = m; }
    size_t c = a, d = n;
    while (c < d) { const size_t m = (c + d) / 2; if (v[m] <= x) c = m + 1; else d = m; }
    *lo = a, *eq = c - a;
}
typedef struct { double s; int g, pos; } mrow;
static int cmp_row(const void *a, const void *b) { const double x = ((const mrow *)a)->s, y = ((const mrow *)b)->s; return (x < y) - (x > y); }   /* descending */
/* the precision among the top P' voxels of r[0..n) (descending), block `skip` left out (-1: none); P' its positives */
static double prec_top(const mrow *r, size_t n, int skip, double P)
{
    double need = P, tp = 0;
    for (size_t i = 0; i < n && need > 0;) {
        size_t j = i;
        double c = 0, cp = 0;
        for (; j < n && r[j].s == r[i].s; j++) if (r[j].g != skip) c++, cp += r[j].pos;
        if (c > 0) { const double take = c < need ? c : need; tp += cp * take / c; need -= take; }
        i = j;
    }
    return P > 0 ? tp / P : NAN;
}
/* G blocks: the estimate on all of them, its delete-one-block jackknife standard error sqrt((G - 1) / G sum (th_(g) - mean)^2),
   and with loo the delete-one values [NMET][G]. A metric that is undefined on some delete-one sample has no error (NaN). */
static void m_jack(const mblk *b, int G, mres *est, double se[NMET], double *loo)
{
    size_t n = 0, P = 0, N = 0;
    double CE = 0;
    for (int g = 0; g < G; g++) {
        n += b[g].n, CE += b[g].ce;
        for (size_t i = 0; i < b[g].n; i++) P += b[g].t[i] >= 0.5f;
    }
    N = n - P;
    double *ps = malloc(sizeof(double) * (P + 1)), *ns = malloc(sizeof(double) * (N + 1));
    mrow *rw = malloc(sizeof *rw * (n + 1));
    size_t ip = 0, in = 0, ir = 0;
    for (int g = 0; g < G; g++)
        for (size_t i = 0; i < b[g].n; i++) {
            const int pos = b[g].t[i] >= 0.5f;
            if (pos) ps[ip++] = b[g].s[i];
            else ns[in++] = b[g].s[i];
            rw[ir++] = (mrow){b[g].s[i], g, pos};
        }
    qsort(ps, P, sizeof *ps, cmpd), qsort(ns, N, sizeof *ns, cmpd), qsort(rw, n, sizeof *rw, cmp_row);
    /* U over all pairs; per block A_g, B_g, W_g (W_g: the pairs inside the block, its within-box AUC's numerator) */
    double U = 0;
    double *A = calloc((size_t)G + 1, 8), *B = calloc((size_t)G + 1, 8), *W = calloc((size_t)G + 1, 8), *Pg = calloc((size_t)G + 1, 8), *Ng = calloc((size_t)G + 1, 8);
    double *bn = nullptr;
    size_t bcap = 0;
    for (int g = 0; g < G; g++) {
        size_t nb = 0;
        for (size_t i = 0; i < b[g].n; i++) if (b[g].t[i] < 0.5f) nb++;
        if (nb + 1 > bcap) bcap = nb + 1, bn = realloc(bn, sizeof *bn * bcap);
        nb = 0;
        for (size_t i = 0; i < b[g].n; i++) if (b[g].t[i] < 0.5f) bn[nb++] = b[g].s[i];
        qsort(bn, nb, sizeof *bn, cmpd);
        for (size_t i = 0; i < b[g].n; i++) {
            size_t lo, eq;
            if (b[g].t[i] >= 0.5f) {
                below_eq(ns, N, b[g].s[i], &lo, &eq), A[g] += lo + 0.5 * eq;
                below_eq(bn, nb, b[g].s[i], &lo, &eq), W[g] += lo + 0.5 * eq;
                Pg[g]++;
            } else {
                below_eq(ps, P, b[g].s[i], &lo, &eq), B[g] += (double)(P - lo - eq) + 0.5 * eq;
                Ng[g]++;
            }
        }
        U += A[g];
    }
    free(bn);
    *est = (mres){.auc = P && N ? U / ((double)P * N) : NAN, .ce = n ? CE / n : NAN, .prec = prec_top(rw, n, -1, (double)P), .aucw = NAN, .n = (double)n, .npos = (double)P};
    double Uw = 0, PNw = 0;
    for (int g = 0; g < G; g++) Uw += W[g], PNw += Pg[g] * Ng[g];
    est->aucw = PNw > 0 ? Uw / PNw : NAN;
    double *v = malloc(sizeof(double) * NMET * (size_t)(G > 0 ? G : 1));
    /* a block with no voxels (a test box carried off a crop scan) is left out of the jackknife: its delete-one value would be the estimate
       itself, a zero deviation that shrinks the SE; its loo values are NaN. Ge: the blocks with voxels */
    int Ge = 0;
    for (int g = 0; g < G; g++) Ge += b[g].n > 0;
    for (int g = 0; g < G; g++) {
        const double p = (double)P - Pg[g], q = (double)N - Ng[g], m = (double)n - b[g].n, pn = PNw - Pg[g] * Ng[g];
        if (!b[g].n) { for (int k = 0; k < NMET; k++) v[(size_t)k * G + g] = NAN; continue; }
        v[(size_t)M_AUC * G + g] = p > 0 && q > 0 ? (U - A[g] - B[g] + W[g]) / (p * q) : NAN;
        v[(size_t)M_CE * G + g] = m > 0 ? (CE - b[g].ce) / m : NAN;
        v[(size_t)M_PREC * G + g] = prec_top(rw, n, g, p);
        v[(size_t)M_AUCW * G + g] = pn > 0 ? (Uw - W[g]) / pn : NAN;
    }
    for (int k = 0; k < NMET; k++) {
        double m = 0, s = 0;
        int ok = Ge > 1;
        for (int g = 0; g < G; g++) ok = ok && (!b[g].n || fp_isfinite(v[(size_t)k * G + g]));
        for (int g = 0; ok && g < G; g++) if (b[g].n) m += v[(size_t)k * G + g] / Ge;
        for (int g = 0; ok && g < G; g++) if (b[g].n) s += (v[(size_t)k * G + g] - m) * (v[(size_t)k * G + g] - m);
        se[k] = ok ? sqrt((Ge - 1.0) / Ge * s) : NAN;
    }
    if (loo) memcpy(loo, v, sizeof(double) * NMET * (size_t)G);
    free(v); free(ps); free(ns); free(rw); free(A); free(B); free(W); free(Pg); free(Ng);
}

/* ---------------- the logistic probe ---------------- */
typedef struct {
    const float *X, *t;
    const uint8_t *use;          /* rows with use[i] 0 are left out (a cross-validation fold); nullptr: all */
    size_t i0, i1;
    int c0, d;
    const double *mu, *is, *w;   /* w[d] the intercept */
    double loss, *g, *H;         /* g[d + 1], H[(d + 1)^2] upper triangle */
    int want_h;
} facc;
static void *facc_run(void *a_)
{
    facc *a = a_;
    const int d = a->d, D = d + 1;
    double *z = malloc(sizeof(double) * (size_t)D);
    memset(a->g, 0, sizeof(double) * (size_t)D);
    if (a->want_h) memset(a->H, 0, sizeof(double) * (size_t)D * D);
    a->loss = 0;
    for (size_t i = a->i0; i < a->i1; i++) {
        if (a->use && !a->use[i]) continue;
        const float *x = a->X + i * NC + a->c0;
        double s = a->w[d];
        for (int j = 0; j < d; j++) z[j] = ((double)x[j] - a->mu[j]) * a->is[j], s += a->w[j] * z[j];
        z[d] = 1;
        const double p = sigm(s), t = a->t[i], e = p - t, h = p * (1 - p);
        a->loss += softplus(s) - t * s;
        for (int j = 0; j < D; j++) a->g[j] += e * z[j];
        if (!a->want_h) continue;
        for (int j = 0; j < D; j++) {
            const double hj = h * z[j];
            double *H = a->H + (size_t)j * D;
            for (int k = j; k < D; k++) H[k] += hj * z[k];
        }
    }
    free(z);
    return nullptr;
}
/* loss (sum over rows), gradient and Hessian at w, over `threads` workers */
static double accum(const float *X, const float *t, const uint8_t *use, size_t N, int c0, int d, const double *mu, const double *is, const double *w, double *g, double *H, int threads)
{
    const int D = d + 1;
    if ((size_t)threads > N / 1024 + 1) threads = (int)(N / 1024 + 1);
    facc *a = calloc((size_t)threads, sizeof *a);
    pthread_t *th = malloc(sizeof *th * (size_t)threads);
    for (int k = 0; k < threads; k++) {
        a[k] = (facc){X, t, use, N * (size_t)k / threads, N * (size_t)(k + 1) / threads, c0, d, mu, is, w, 0, calloc((size_t)D, 8), H ? calloc((size_t)D * D, 8) : nullptr, H != nullptr};
        if (k) ultra_spawn(&th[k], facc_run, &a[k], "probe");
    }
    facc_run(&a[0]);
    double loss = 0;
    memset(g, 0, sizeof(double) * (size_t)D);
    if (H) memset(H, 0, sizeof(double) * (size_t)D * D);
    for (int k = 0; k < threads; k++) {
        if (k) pthread_join(th[k], nullptr);
        loss += a[k].loss;
        for (int j = 0; j < D; j++) g[j] += a[k].g[j];
        if (H) for (size_t j = 0; j < (size_t)D * D; j++) H[j] += a[k].H[j];
        free(a[k].g); free(a[k].H);
    }
    free(a); free(th);
    return loss;
}
/* H x = g by Cholesky (H: upper triangle given, destroyed); 0, or -1 when H is not positive definite */
static int chol_solve(double *H, const double *g, double *x, int D)
{
    for (int j = 0; j < D; j++) {
        double s = H[(size_t)j * D + j];
        for (int k = 0; k < j; k++) s -= H[(size_t)k * D + j] * H[(size_t)k * D + j];
        if (!fp_isfinite(s) || s <= 0) return -1;
        const double r = sqrt(s);
        H[(size_t)j * D + j] = r;
        for (int i = j + 1; i < D; i++) {
            double u = H[(size_t)j * D + i];
            for (int k = 0; k < j; k++) u -= H[(size_t)k * D + j] * H[(size_t)k * D + i];
            H[(size_t)j * D + i] = u / r;
        }
    }
    for (int i = 0; i < D; i++) {   /* R^T y = g */
        double s = g[i];
        for (int k = 0; k < i; k++) s -= H[(size_t)k * D + i] * x[k];
        x[i] = s / H[(size_t)i * D + i];
    }
    for (int i = D - 1; i >= 0; i--) {   /* R x = y */
        double s = x[i];
        for (int k = i + 1; k < D; k++) s -= H[(size_t)i * D + k] * x[k];
        x[i] = s / H[(size_t)i * D + i];
    }
    return 0;
}
/* arm a fitted on rows X [N][NC] with soft targets t (only rows with use[i], use nullptr: all), ridge lam: a penalty lam n |w|^2 / 2
   on the standardised weights (n: the rows used; not the intercept); returns the mean soft CE on the fit rows, the Newton steps in *its */
static double fit_arm_l(const float *X, const float *t, const uint8_t *use, size_t N, int a, double lam, probe *P, int threads, int *its)
{
    const int c0 = ARM[a].c0, d = ARM[a].c1 - c0, D = d + 1;
    double *mu = calloc((size_t)D, 8), *is = calloc((size_t)D, 8), *w = calloc((size_t)D, 8), *wp = calloc((size_t)D, 8), *dl = calloc((size_t)D, 8),
           *g = calloc((size_t)D, 8), *H = calloc((size_t)D * D, 8);
    double mt = 0, nu = 0;
    for (size_t i = 0; i < N; i++) {
        if (use && !use[i]) continue;
        mt += t[i], nu++;
        for (int j = 0; j < d; j++) mu[j] += X[i * NC + c0 + j];
    }
    if (nu < 1) nu = 1;
    for (int j = 0; j < d; j++) mu[j] /= nu;
    for (size_t i = 0; i < N; i++)
        if (!use || use[i])
            for (int j = 0; j < d; j++) { const double e = X[i * NC + c0 + j] - mu[j]; is[j] += e * e; }
    for (int j = 0; j < d; j++) is[j] = is[j] > 0 ? 1 / sqrt(is[j] / nu) : 0;   /* a constant column drops out */
    mt /= nu;
    mt = mt < 1e-9 ? 1e-9 : mt > 1 - 1e-9 ? 1 - 1e-9 : mt;
    w[d] = log(mt / (1 - mt));
    double prev = DBL_MAX, step = 1;
    int it = 0;
    for (; it < 100; it++) {
        double loss = accum(X, t, use, N, c0, d, mu, is, w, g, H, threads);
        for (int j = 0; j < d; j++) loss += 0.5 * lam * nu * w[j] * w[j], g[j] += lam * nu * w[j], H[(size_t)j * D + j] += lam * nu;
        if (!fp_isfinite(loss) || loss > prev * (1 + 1e-12)) {   /* overshoot: half the last step from the last good point */
            step *= 0.5;
            if (step < 1e-6) { memcpy(w, wp, sizeof(double) * (size_t)D); break; }
            for (int j = 0; j < D; j++) w[j] = wp[j] - step * dl[j];
            continue;
        }
        const int done = prev - loss <= 1e-9 * loss + 1e-12 * nu;
        prev = loss;
        if (done) break;
        double tr = 0;
        for (int j = 0; j < D; j++) tr += H[(size_t)j * D + j];
        for (int j = 0; j < D; j++) H[(size_t)j * D + j] += 1e-6 * tr / D;
        if (chol_solve(H, g, dl, D)) { fprintf(stderr, "probe: arm %s: the Hessian is not positive definite, stopping at step %d\n", ARM[a].name, it); break; }
        memcpy(wp, w, sizeof(double) * (size_t)D);
        step = 1;
        for (int j = 0; j < D; j++) w[j] -= dl[j];
    }
    P->b[a] = w[d];
    memset(P->w[a], 0, sizeof P->w[a]);
    for (int j = 0; j < d; j++) P->w[a][c0 + j] = w[j] * is[j], P->b[a] -= w[j] * is[j] * mu[j];
    if (its) *its = it;
    free(mu); free(is); free(w); free(wp); free(dl); free(g); free(H);
    return prev / nu;
}
static double score(const probe *P, int a, const float *x);
/* the ridge of arm a chosen by K-fold cross-validation over the fit boxes (blk[i]: the box of row i; a box's rows stay in one fold, so a
   box's own voxels never judge a fit that saw it): each grid value fitted on K - 1 folds and scored by the soft CE of the held-out
   fold, summed over folds; the value with the least held-out CE, then the fit on every row at it. Grid: 0 (the old fit) and
   1e-4 .. 1 per row in decades (the curvature of a standardised column is about p (1 - p) ~ 0.06 per row on Paris4 ink: 1e-1 more
   than doubles it, 1 makes the fit little more than the prior; a choice at either end of the grid is printed by ultra probe). An arm of at most 2 columns, or fewer than 2 boxes, is fitted with 0. *lam: the value chosen. Returns fit_arm's */
enum { CV_K = 4, CV_NL = 6 };
static const double CV_LAM[CV_NL] = {0, 1e-4, 1e-3, 1e-2, 1e-1, 1};
static double fit_arm_cv(const float *X, const float *t, const int *blk, size_t N, int a, probe *P, int threads, int *its, double *lam, double cvce[CV_NL])
{
    int nb = 0;
    for (size_t i = 0; blk && i < N; i++) nb = blk[i] + 1 > nb ? blk[i] + 1 : nb;
    double best = 0, bce = DBL_MAX;
    for (int l = 0; l < CV_NL; l++) cvce[l] = NAN;
    if (blk && nb >= 2 && ARM[a].c1 - ARM[a].c0 > 2) {
        const int K = nb < CV_K ? nb : CV_K;
        uint8_t *use = malloc(N);
        probe *Q = calloc(1, sizeof *Q);
        for (int l = 0; l < CV_NL; l++) {
            double ce = 0, n = 0;
            for (int k = 0; k < K; k++) {
                for (size_t i = 0; i < N; i++) use[i] = blk[i] % K != k;
                fit_arm_l(X, t, use, N, a, CV_LAM[l], Q, threads, nullptr);
                for (size_t i = 0; i < N; i++)
                    if (!use[i]) { const double sc = score(Q, a, X + i * NC); ce += softplus(sc) - t[i] * sc, n++; }
            }
            cvce[l] = n > 0 ? ce / n : NAN;
            if (cvce[l] < bce) bce = cvce[l], best = CV_LAM[l];
        }
        free(use); free(Q);
    }
    *lam = best;
    return fit_arm_l(X, t, nullptr, N, a, best, P, threads, its);
}
static double fit_arm(const float *X, const float *t, size_t N, int a, probe *P, int threads, int *its) { return fit_arm_l(X, t, nullptr, N, a, 0, P, threads, its); }
static double score(const probe *P, int a, const float *x)
{
    double s = P->b[a];
    for (int j = ARM[a].c0; j < ARM[a].c1; j++) s += P->w[a][j] * (double)x[j];
    return s;
}
int probe_quick(const float *Xf, const float *tf, const int *bf, size_t Nf, int a, int threads, probe_test *T, int nt)
{
    for (int k = 0; k < nt; k++) for (int m = 0; m < 6; m++) T[k].out[m] = NAN;
    if (a < 0 || a >= NARM || !Nf) return -1;
    probe *P = calloc(1, sizeof *P);
    double lam, cv[CV_NL];
    fit_arm_cv(Xf, tf, bf, Nf, a, P, threads, nullptr, &lam, cv);
    for (int k = 0; k < nt; k++) T[k].lam = lam;
    for (int k = 0; k < nt; k++) {
        const int G = T[k].G;
        if (G < 1 || !T[k].N) continue;
        mblk *b = calloc((size_t)G, sizeof *b);
        for (size_t i = 0; i < T[k].N; i++)
            if (T[k].blk[i] >= 0 && T[k].blk[i] < G) m_add(&b[T[k].blk[i]], score(P, a, T[k].X + i * NC), T[k].t[i]);
        mres r;
        double se[NMET], *loo = malloc(sizeof(double) * NMET * (size_t)G);
        m_jack(b, G, &r, se, loo);
        double *o = T[k].out;
        o[0] = r.auc, o[1] = se[M_AUC], o[2] = r.aucw, o[3] = se[M_AUCW], o[4] = r.ce, o[5] = se[M_CE];
        if (T[k].loo) memcpy(T[k].loo, loo + (size_t)M_AUC * G, sizeof(double) * (size_t)G);
        m_free(b, (size_t)G);
        free(loo); free(b);
    }
    free(P);
    return 0;
}
static int probe_save(const probe *P, const char *path, const char *note)
{
    FILE *f = fopen(path, "w");
    if (!f) { perror(path); return -1; }
    fprintf(f, "ultra-probe 1 arms %d columns %d\n# %s\n", NARM, NC, note);
    for (int a = 0; a < NARM; a++) {
        fprintf(f, "%s %d %d %.17g", ARM[a].name, ARM[a].c0, ARM[a].c1, P->b[a]);
        for (int j = ARM[a].c0; j < ARM[a].c1; j++) fprintf(f, " %.9g", P->w[a][j]);
        fprintf(f, "\n");
    }
    return fclose(f) ? -1 : 0;
}
static int probe_load(probe *P, const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); return -1; }
    int na, nc, bad = 0;
    char nm[64];
    memset(P, 0, sizeof *P);
    if (fscanf(f, "ultra-probe 1 arms %d columns %d\n", &na, &nc) != 2 || na != NARM || nc != NC) bad = 1;
    for (int ch; !bad && (ch = fgetc(f)) != '\n';) if (ch == EOF) bad = 1;   /* the note line */
    for (int a = 0; a < NARM && !bad; a++) {
        int c0, c1;
        if (fscanf(f, "%63s %d %d %lf", nm, &c0, &c1, &P->b[a]) != 4 || strcmp(nm, ARM[a].name) || c0 != ARM[a].c0 || c1 != ARM[a].c1) { bad = 1; break; }
        for (int j = c0; j < c1; j++) if (fscanf(f, "%lf", &P->w[a][j]) != 1) bad = 1;
    }
    fclose(f);
    if (bad) fprintf(stderr, "probe: %s is not a probe file of this build (arms, columns)\n", path);
    return -bad;
}

/* ---------------- boxes, rows ---------------- */
typedef struct { int z, y, x; } pt;
typedef struct {
    zarr *zc, *zt;
    net *m;                      /* nullptr: raw arms only */
    int win, margin, S, tenc, threads, pink, tvoid, opt, edge, hn;   /* hn: feat_headnorm of the checkpoint */
    double live;
    uint64_t seed;
    float *q[NET_FEATS];
    uint8_t *prob;
} pctx;

static inline int tvalid(const pctx *c, uint8_t v) { return !c->tenc || v; }
static inline double tval(const pctx *c, uint8_t v) { return c->tenc ? (v - 1) / 254.0 : v / 255.0; }

/* the box at lo: ct (repaired) and target; the share of live voxels, or -1 on a read error */
static double box_load(const pctx *c, const int64_t lo[3], uint8_t *ct, uint8_t *tg)
{
    const int64_t n[3] = {c->win, c->win, c->win};
    const int nn[3] = {c->win, c->win, c->win};
    if (zarr_read(c->zc, lo, n, ct) || (!c->edge && zarr_read(c->zt, lo, n, tg))) return -1;
    zfill(ct, nn);
    const size_t V = (size_t)c->win * c->win * c->win;
    if (c->edge) {   /* the position target: is the voxel in the outer half (by volume) of the scored cube? */
        const int w = c->win, thr = c->margin + (int)lrint(0.5 * (w - 2 * c->margin) * (1 - cbrt(0.5)));
        for (int z = 0; z < w; z++)
            for (int y = 0; y < w; y++)
                for (int x = 0; x < w; x++) {
                    const int dz = z < w - 1 - z ? z : w - 1 - z, dy = y < w - 1 - y ? y : w - 1 - y, dx = x < w - 1 - x ? x : w - 1 - x, d = dz < dy ? (dz < dx ? dz : dx) : (dy < dx ? dy : dx);
                    tg[((size_t)z * w + y) * w + x] = d < thr ? 255 : 0;
                }
    }
    size_t live = 0;
    for (size_t v = 0; v < V; v++) live += ct[v] != 0;
    return (double)live / (double)V;
}
/* a cheap look before the full read: the share of live voxels in the central 32^3 */
static double box_peek(const pctx *c, const int64_t lo[3])
{
    uint8_t b[32 * 32 * 32];
    const int64_t l[3] = {lo[0] + c->win / 2 - 16, lo[1] + c->win / 2 - 16, lo[2] + c->win / 2 - 16}, n[3] = {32, 32, 32};
    if (zarr_read(c->zc, l, n, b)) return -1;
    size_t live = 0;
    for (size_t v = 0; v < sizeof b; v++) live += b[v] != 0;
    return (double)live / sizeof b;
}
/* up to S live voxels with a target in [lo, hi) per axis of the window, drawn (with replacement) by the hash stream of seed */
static int draw(const pctx *c, const uint8_t *ct, const uint8_t *tg, int lo, int hi, int S, uint64_t seed, pt *out)
{
    const int w = c->win;
    int n = 0;
    for (int tries = 0; n < S && tries < 16 * S; tries++) {
        const uint64_t r = rng(&seed);
        const pt p = {lo + (int)((r & 0xfffff) * (uint64_t)(hi - lo) >> 20), lo + (int)((r >> 20 & 0xfffff) * (uint64_t)(hi - lo) >> 20), lo + (int)((r >> 40 & 0xfffff) * (uint64_t)(hi - lo) >> 20)};
        const size_t v = ((size_t)p.z * w + p.y) * w + p.x;
        if (ct[v] >= c->tvoid && tvalid(c, tg[v])) out[n++] = p;
    }
    return n;
}
/* the forward of a window: the taps into c->q and, with pink, the probability planes into c->prob */
static void forward(pctx *c, const uint8_t *ct)
{
    if (!c->m) return;
    const int n[3] = {c->win, c->win, c->win};
    net_feat(c->m, ct, n, c->q);
    if (c->hn) feat_headnorm_apply(c->q, n);
    if (c->pink) net_infer(c->m, ct, n, c->prob);
}
void probe_row(const uint8_t *ct, int w, const float *const f[NET_FEATS], int z0, int y0, int x0, float *X)
{
    const int n[3] = {w, w, w};
    X[0] = ct[((size_t)z0 * w + y0) * w + x0] / 255.f;
    int s = 0, k = 0;
    for (int z = z0 - 2; z <= z0 + 2; z++)
        for (int y = y0 - 2; y <= y0 + 2; y++)
            for (int x = x0 - 2; x <= x0 + 2; x++)
                if (z >= 0 && y >= 0 && x >= 0 && z < w && y < w && x < w) s += ct[((size_t)z * w + y) * w + x], k++;
    X[1] = (float)s / (255.f * (float)k);
    for (int i = 0; i < NET_FEATS; i++)   /* a tensor not given: zeros (a constant column drops out of the fit) */
        if (f && f[i]) feat_at(f[i], i, n, z0, y0, x0, X + FCOL[i]);
        else memset(X + FCOL[i], 0, (size_t)(FCOL[i + 1] - FCOL[i]) * sizeof *X);
}
static void row(const pctx *c, const uint8_t *ct, pt p, float *X)
{
    probe_row(ct, c->win, c->m ? (const float *const *)c->q : nullptr, p.z, p.y, p.x, X);
}
/* the logit of the net's own p_ink at p (the probability byte b as (b + 0.5) / 256) */
static double pink(const pctx *c, pt p)
{
    const size_t V = (size_t)c->win * c->win * c->win;
    const double b = c->prob[2 * V + ((size_t)p.z * c->win + p.y) * c->win + p.x];
    return log((b + 0.5) / (255.5 - b));
}
/* the box's median grey over live voxels */
static uint8_t median(const uint8_t *ct, size_t V)
{
    size_t h[256] = {0}, n = 0, s = 0;
    for (size_t v = 0; v < V; v++) h[ct[v]]++;
    for (int i = 1; i < 256; i++) n += h[i];
    for (int i = 1; i < 256; i++) if ((s += h[i]) * 2 >= n) return (uint8_t)i;
    return 1;
}
/* dst = src with the voxels at Chebyshev distance [r0, r1) from the window centre set to val (r0 = 0: the cube of half side r1);
   mask voxels (0) stay mask. Returns the voxels changed. */
static size_t shell_fill(const uint8_t *src, int w, int r0, int r1, uint8_t val, uint8_t *dst)
{
    const int c = w / 2;
    size_t n = 0;
    memcpy(dst, src, (size_t)w * w * w);
    for (int z = c - r1 < 0 ? 0 : c - r1; z < w && z < c + r1; z++)
        for (int y = c - r1 < 0 ? 0 : c - r1; y < w && y < c + r1; y++)
            for (int x = c - r1 < 0 ? 0 : c - r1; x < w && x < c + r1; x++) {
                if (z >= c - r0 && z < c + r0 && y >= c - r0 && y < c + r0 && x >= c - r0 && x < c + r0) continue;
                const size_t v = ((size_t)z * w + y) * w + x;
                if (src[v]) dst[v] = val, n++;
            }
    return n;
}

typedef struct { int64_t lo[3]; uint64_t key; } pbox;
static int cmp_box(const void *a, const void *b) { const uint64_t x = ((const pbox *)a)->key, y = ((const pbox *)b)->key; return x < y ? -1 : x > y; }
/* the grid boxes of pitch win inside [lo, hi) (per axis) that are test (test = 1: wholly inside zt) or fit (wholly outside zt), hashed order */
static pbox *candidates(int win, const int64_t lo[3], const int64_t hi[3], const int64_t zt[2], int test, uint64_t seed, size_t *n)
{
    size_t cap = 1;
    for (int a = 0; a < 3; a++) cap *= (size_t)((hi[a] - lo[a]) / win + 1);
    pbox *b = malloc(cap * sizeof *b);
    *n = 0;
    for (int64_t z = lo[0]; z + win <= hi[0]; z += win) {
        const int in = z >= zt[0] && z + win <= zt[1], outz = z + win <= zt[0] || z >= zt[1];
        if (test ? !in : !outz) continue;
        for (int64_t y = lo[1]; y + win <= hi[1]; y += win)
            for (int64_t x = lo[2]; x + win <= hi[2]; x += win)
                b[(*n)++] = (pbox){{z, y, x}, mix(mix(mix(mix(seed) ^ (uint64_t)z) ^ (uint64_t)y) ^ (uint64_t)x)};
    }
    qsort(b, *n, sizeof *b, cmp_box);
    return b;
}
static uint64_t box_seed(const pctx *c, const int64_t lo[3]) { return mix(mix(mix(mix(c->seed + 77) ^ (uint64_t)lo[0]) ^ (uint64_t)lo[1]) ^ (uint64_t)lo[2]); }

/* ---------------- the run ---------------- */
typedef struct {
    const char *ct, *target, *ckpt, *load, *save, *out, *boxes, *wboxes, *wfboxes, *save_ckpt;
    int gpu, raw, win, margin, S, tenc, tvoid, nfit, ntest, nh, holes[MAXH], nocc, finetune, threads, quiet, ridge_cv;
    double live;
    uint64_t seed, net_seed;
    int64_t zt[2], reg[6], freg[6];   /* reg, freg: z0, z1, y0, y1, x0, x1 of the test and of the fit boxes' region (z1 = 0: the array) */
    /* results for the tests */
    mres res[1 + 2 * MAXH][NA];
    double se[1 + 2 * MAXH][NA][NMET], occ[MAXR][NA], focc[MAXR][NET_FEATS];
    probe P;
    int nr, G, nfit_got;
    double fit_share;
} prun;

/* N steps of the whole net on cached fit boxes (the header has why and how); the masters become the EMA */
static void finetune(pctx *c, const prun *o, uint8_t **cts, uint8_t **tgs, int nb)
{
    const int w = c->win, n[3] = {w, w, w};
    const size_t V = (size_t)w * w * w;
    uint8_t *set = malloc(V), *wt = malloc(V);
    uint64_t s = mix(c->seed + 991);
    for (int k = 0; k < o->finetune; k++) {
        const uint8_t *ct = cts[k % nb], *tg = tgs[k % nb];
        for (size_t v = 0; v < V; v++) {
            const int ok = ct[v] >= c->tvoid && tvalid(c, tg[v]);
            wt[v] = ok ? 255 : 0;
            set[v] = !ok ? 7 : (double)(rng(&s) >> 11) * 0x1p-53 < tval(c, tg[v]) ? 4 : 3;
        }
        const double l = net_grad(c->m, ct, set, wt, n, (uint64_t)k);
        net_apply(c->m);
        if (!o->quiet && (k < 5 || k % 10 == 9 || k == o->finetune - 1)) printf("probe: fine-tune step %d (box %d of %d): loss %.4f\n", k + 1, k % nb + 1, nb, l), fflush(stdout);
    }
    ckpt *ck = ckpt_new();
    net_save(c->m, ck);
    const ckpt_t *p = ckpt_get(ck, "p"), *e = ckpt_get(ck, "ema");
    memcpy(e->d, p->d, p->n * 4);
    net_load(c->m, ck);
    if (o->save_ckpt) {   /* a header ultra feat / probe / eval can open: the optimiser kind and the net version */
        char h[8192];
        snprintf(h, sizeof h, "step %d\nopt %d\nnet %d\nmcc %s\nprobe_finetune from %s on %d boxes of %s against %s\ncfg\n", o->finetune, c->opt, NET_VERSION, ckpt_mcc(),
                 o->ckpt ? o->ckpt : "random init", nb, o->ct, o->target);
        ck->header = strdup(h);
        if (ckpt_write(ck, o->save_ckpt)) fprintf(stderr, "probe: cannot write %s\n", o->save_ckpt);
    }
    ckpt_free(ck);
    free(set); free(wt);
}

static int probe_run(prun *o)
{
    pctx c = {.win = o->win, .margin = o->margin, .S = o->S, .tenc = o->tenc, .tvoid = o->tvoid < 1 ? 1 : o->tvoid, .threads = o->threads, .live = o->live, .seed = o->seed, .pink = o->finetune > 0, .edge = !strcmp(o->target, "@edge")};
    const int w = o->win, n3[3] = {w, w, w}, nv = 1 + 2 * o->nh;
    const size_t V = (size_t)w * w * w;
    if (w < 32 || w % 32 || o->margin < 0 || 2 * o->margin >= w) { fprintf(stderr, "probe: --win must be a multiple of 32 and larger than twice --margin\n"); return 2; }
    for (int h = 0; h < o->nh; h++)
        if (o->holes[h] % 16 || o->holes[h] < 16 || o->holes[h] >= w) { fprintf(stderr, "probe: a hole side must be a multiple of 16 below --win\n"); return 2; }
    if (o->nocc && w < 2 * (CEN + SHELL)) { fprintf(stderr, "probe: --occl needs --win >= %d\n", 2 * (CEN + SHELL)); return 2; }
    if (o->finetune && (o->raw || o->load)) { fprintf(stderr, "probe: --finetune needs a net and fit boxes\n"); return 2; }
    c.zc = zarr_open(o->ct, nullptr, 0);
    c.zt = c.edge ? nullptr : zarr_open(o->target, nullptr, 0);
    if (!c.zc || (!c.edge && !c.zt)) return 1;
    if (c.edge) c.tenc = 0;
    const int64_t *sh = zarr_shape(c.zc), *st = c.edge ? sh : zarr_shape(c.zt);
    if (sh[0] != st[0] || sh[1] != st[1] || sh[2] != st[2]) {
        fprintf(stderr, "probe: the CT array is %lld x %lld x %lld and the target %lld x %lld x %lld: they must be one grid\n", (long long)sh[0], (long long)sh[1], (long long)sh[2],
                (long long)st[0], (long long)st[1], (long long)st[2]);
        return 1;
    }
    if (!o->raw) {
        c.m = feat_net(o->ckpt, o->net_seed, o->gpu, &c.opt);
        if (!c.m) return 1;
        c.hn = feat_headnorm(o->ckpt);
        for (int k = 0; k < NET_FEATS; k++) c.q[k] = malloc(feat_bytes(k, n3));
        c.prob = malloc(3 * V);
    }
    const int na = o->raw ? A_NET : NARM;
    uint8_t *ct = malloc(V), *tg = malloc(V), *ct2 = malloc(V);
    pt *pts = malloc(sizeof(pt) * (size_t)o->S);
    const double t0 = now();
    int bad = 0;

    /* ---- fit ---- */
    o->nfit_got = 0;
    if (o->load) { if (probe_load(&o->P, o->load)) return 1; }
    else {
        size_t nc, N = 0, zerot = 0;
        const int64_t flo[3] = {o->freg[1] ? o->freg[0] : 0, o->freg[1] ? o->freg[2] : 0, o->freg[1] ? o->freg[4] : 0};
        const int64_t fhi[3] = {o->freg[1] ? o->freg[1] : sh[0], o->freg[1] ? o->freg[3] : sh[1], o->freg[1] ? o->freg[5] : sh[2]};
        pbox *cand = candidates(w, flo, fhi, o->zt, 0, o->seed, &nc);
        float *X = malloc(sizeof(float) * NC * (size_t)o->S * (size_t)(o->nfit > 0 ? o->nfit : 1)), *T = malloc(sizeof(float) * (size_t)o->S * (size_t)(o->nfit > 0 ? o->nfit : 1));
        int *FB = malloc(sizeof(int) * (size_t)o->S * (size_t)(o->nfit > 0 ? o->nfit : 1));   /* the box of each fit row (the ridge's folds) */
        uint8_t **fct = nullptr, **ftg = nullptr;
        int ncache = 0;
        /* fine-tune first, on the first boxes (at most 64 kept in memory), so that the rows are the tuned net's */
        if (o->finetune) {
            fct = calloc(64, sizeof *fct), ftg = calloc(64, sizeof *ftg);
            for (size_t i = 0; i < nc && ncache < o->nfit && ncache < 64; i++) {
                if (box_peek(&c, cand[i].lo) < o->live || box_load(&c, cand[i].lo, ct, tg) < o->live) continue;
                fct[ncache] = malloc(V), ftg[ncache] = malloc(V);
                memcpy(fct[ncache], ct, V), memcpy(ftg[ncache], tg, V);
                ncache++;
            }
            if (!ncache) { fprintf(stderr, "probe: no fit box to fine-tune on\n"); return 1; }
            finetune(&c, o, fct, ftg, ncache);
        }
        double st1 = 0;
        FILE *wf = o->wfboxes ? fopen(o->wfboxes, "w") : nullptr;
        if (wf) fprintf(wf, "# fit boxes of ultra probe: origin z y x in voxels of %s, side %d\n", o->ct, w);
        for (size_t i = 0; i < nc && o->nfit_got < o->nfit; i++) {
            if (box_peek(&c, cand[i].lo) < o->live) continue;
            const double lv = box_load(&c, cand[i].lo, ct, tg);
            if (lv < 0) { bad = 1; break; }
            if (lv < o->live) continue;
            forward(&c, ct);
            const int k = draw(&c, ct, tg, o->margin, w - o->margin, o->S, box_seed(&c, cand[i].lo), pts);
            double s = 0;
            for (int j = 0; j < k; j++) {
                row(&c, ct, pts[j], X + (N + (size_t)j) * NC);
                T[N + (size_t)j] = (float)tval(&c, tg[((size_t)pts[j].z * w + pts[j].y) * w + pts[j].x]);
                FB[N + (size_t)j] = o->nfit_got;
                s += T[N + (size_t)j];
            }
            st1 += s;
            zerot += s == 0;
            N += (size_t)k;
            o->nfit_got++;
            if (wf) fprintf(wf, "%lld %lld %lld\n", (long long)cand[i].lo[0], (long long)cand[i].lo[1], (long long)cand[i].lo[2]);
            if (!o->quiet) printf("probe: fit box %d at z %lld y %lld x %lld: %.2f live, %d voxels, mean target %.4f (%.0f s)\n", o->nfit_got, (long long)cand[i].lo[0],
                                  (long long)cand[i].lo[1], (long long)cand[i].lo[2], lv, k, k ? s / k : 0, now() - t0), fflush(stdout);
        }
        free(cand);
        if (wf) fclose(wf);
        for (int i = 0; i < ncache; i++) free(fct[i]), free(ftg[i]);
        free(fct); free(ftg);
        if (bad || N < 16) { fprintf(stderr, "probe: %s\n", bad ? "read error in a fit box" : "fewer than 16 fit voxels: nothing to fit (check --test-z, --live)"); return 1; }
        o->fit_share = st1 / (double)N;
        if (st1 <= 0 || st1 >= (double)N) {
            fprintf(stderr, "probe: the target is %s at every fit voxel (%zu voxels, %d boxes): nothing to fit. Is the target volume complete there?\n", st1 <= 0 ? "0" : "1", N, o->nfit_got);
            return 1;
        }
        if (!o->quiet) printf("probe: fit rows: %zu voxels in %d boxes, mean target %.5f, %zu boxes with an all-zero target\n", N, o->nfit_got, o->fit_share, zerot);
        memset(&o->P, 0, sizeof o->P);
        for (int a = 0; a < na; a++) {
            int its;
            double lam, cv[CV_NL];
            const double t1 = now(), ce = fit_arm_cv(X, T, o->ridge_cv ? FB : nullptr, N, a, &o->P, o->threads, &its, &lam, cv);
            if (!o->quiet) {
                printf("probe: fitted %-10s %3d columns, %2d Newton steps, fit soft CE %.5f, ridge %g", ARM[a].name, ARM[a].c1 - ARM[a].c0, its, ce, lam);
                if (fp_isfinite(cv[0])) {
                    printf(" (held-out CE");
                    for (int l = 0; l < CV_NL; l++) printf(" %g: %.5f", CV_LAM[l], cv[l]);
                    printf(")");
                }
                printf(" (%.1f s)\n", now() - t1), fflush(stdout);
            }
        }
        free(X); free(T); free(FB);
        if (o->save) {
            char note[4200];
            snprintf(note, sizeof note, "ct %s target %s net %s fit voxels %zu boxes %d", o->ct, o->target, o->raw ? "none" : o->ckpt ? o->ckpt : "random init", N, o->nfit_got);
            if (probe_save(&o->P, o->save, note)) return 1;
        }
    }

    /* ---- test ---- */
    pbox *tb = nullptr;
    size_t ntb = 0;
    if (o->boxes) {
        FILE *f = fopen(o->boxes, "r");
        if (!f) { perror(o->boxes); return 1; }
        long long z, y, x;
        char line[256];
        while (fgets(line, sizeof line, f)) {
            if (line[0] == '#' || sscanf(line, "%lld %lld %lld", &z, &y, &x) != 3) continue;
            tb = realloc(tb, (ntb + 1) * sizeof *tb);
            tb[ntb++] = (pbox){{z, y, x}, 0};
        }
        fclose(f);
    } else {
        const int64_t lo[3] = {o->reg[1] ? o->reg[0] : 0, o->reg[1] ? o->reg[2] : 0, o->reg[1] ? o->reg[4] : 0};
        const int64_t hi[3] = {o->reg[1] ? o->reg[1] : sh[0], o->reg[1] ? o->reg[3] : sh[1], o->reg[1] ? o->reg[5] : sh[2]};
        const int64_t all[2] = {0, sh[0]};
        tb = candidates(w, lo, hi, o->zt[1] ? o->zt : all, 1, o->seed + 1, &ntb);
    }
    const int Gmax = o->boxes ? (int)ntb : o->ntest;
    mblk *M = calloc((size_t)nv * NA * (size_t)(Gmax > 0 ? Gmax : 1), sizeof *M);
#define MB(v, a, g) (&M[((size_t)(v) * NA + (size_t)(a)) * (size_t)Gmax + (size_t)(g)])
    float *X0 = malloc(sizeof(float) * NC * (size_t)o->S), *X1 = malloc(sizeof(float) * NC * (size_t)o->S);
    double osum[MAXR][NA] = {{0}}, osq[MAXR][NA] = {{0}}, fsum[MAXR][NET_FEATS] = {{0}}, fsq[MAXR][NET_FEATS] = {{0}};
    int G = 0, nocc = 0, nr = 0;
    size_t zerot = 0, NT = 0;
    double tsum = 0;
    FILE *wb = o->wboxes ? fopen(o->wboxes, "w") : nullptr;
    if (wb) fprintf(wb, "# test boxes of ultra probe: origin z y x in voxels of %s, side %d\n", o->ct, w);
    for (int r = CEN; r + SHELL <= w / 2 && nr < MAXR; r += SHELL) nr++;
    for (size_t i = 0; i < ntb && G < Gmax; i++) {
        if (tb[i].lo[0] < 0 || tb[i].lo[1] < 0 || tb[i].lo[2] < 0 || tb[i].lo[0] + w > sh[0] || tb[i].lo[1] + w > sh[1] || tb[i].lo[2] + w > sh[2]) continue;
        if (box_peek(&c, tb[i].lo) < o->live) continue;
        const double lv = box_load(&c, tb[i].lo, ct, tg);
        if (lv < 0) { bad = 1; break; }
        if (lv < o->live) continue;
        const uint64_t bs = box_seed(&c, tb[i].lo);
        forward(&c, ct);
        const int k = draw(&c, ct, tg, o->margin, w - o->margin, o->S, bs, pts);
        if (!k) continue;
        double s = 0;
        for (int j = 0; j < k; j++) {
            const double t = tval(&c, tg[((size_t)pts[j].z * w + pts[j].y) * w + pts[j].x]);
            row(&c, ct, pts[j], X0);
            for (int a = 0; a < na; a++) m_add(MB(0, a, G), score(&o->P, a, X0), t);
            if (c.pink) m_add(MB(0, A_PINK, G), pink(&c, pts[j]), t);
            s += t;
        }
        tsum += s, NT += (size_t)k, zerot += s == 0;
        if (wb) fprintf(wb, "%lld %lld %lld\n", (long long)tb[i].lo[0], (long long)tb[i].lo[1], (long long)tb[i].lo[2]);
        const uint8_t med = median(ct, V);
        /* holes: the probes at the centre of a filled cube, and at the same voxels without the fill (the forward above) */
        for (int h = 0; h < o->nh; h++) {
            const int hs = o->holes[h], kk = draw(&c, ct, tg, w / 2 - hs / 4, w / 2 + hs / 4, o->S, bs + 1 + (uint64_t)h, pts);
            for (int j = 0; j < kk; j++) {
                row(&c, ct, pts[j], X0);
                const double t = tval(&c, tg[((size_t)pts[j].z * w + pts[j].y) * w + pts[j].x]);
                for (int a = 0; a < na; a++) m_add(MB(1 + 2 * h, a, G), score(&o->P, a, X0), t);
                if (c.pink) m_add(MB(1 + 2 * h, A_PINK, G), pink(&c, pts[j]), t);
            }
            shell_fill(ct, w, 0, hs / 2, med, ct2);
            forward(&c, ct2);
            for (int j = 0; j < kk; j++) {
                row(&c, ct2, pts[j], X0);
                const double t = tval(&c, tg[((size_t)pts[j].z * w + pts[j].y) * w + pts[j].x]);
                for (int a = 0; a < na; a++) m_add(MB(2 + 2 * h, a, G), score(&o->P, a, X0), t);
                if (c.pink) m_add(MB(2 + 2 * h, A_PINK, G), pink(&c, pts[j]), t);
            }
            if (h + 1 < o->nh || nocc < o->nocc) forward(&c, ct);
        }
        /* occlusion curve: the central cube's soft CE and tensors as a shell at distance r is filled */
        if (nocc < o->nocc) {
            const int kk = draw(&c, ct, tg, w / 2 - CEN, w / 2 + CEN, o->S, bs + 100, pts);
            if (kk) {
                double ce0[NA] = {0}, pk0[1] = {0};
                float *tt = malloc(sizeof(float) * (size_t)kk);
                for (int j = 0; j < kk; j++) {
                    row(&c, ct, pts[j], X0 + (size_t)j * NC);
                    tt[j] = (float)tval(&c, tg[((size_t)pts[j].z * w + pts[j].y) * w + pts[j].x]);
                    for (int a = 0; a < na; a++) { const double sc = score(&o->P, a, X0 + (size_t)j * NC); ce0[a] += (softplus(sc) - tt[j] * sc) / kk; }
                    if (c.pink) { const double sc = pink(&c, pts[j]); pk0[0] += (softplus(sc) - tt[j] * sc) / kk; }
                }
                for (int ri = 0; ri < nr; ri++) {
                    const int r = CEN + ri * SHELL;
                    shell_fill(ct, w, r, r + SHELL, med, ct2);
                    forward(&c, ct2);
                    double ce1[NA] = {0}, d2[NET_FEATS] = {0}, v2[NET_FEATS] = {0};
                    for (int j = 0; j < kk; j++) {
                        row(&c, ct2, pts[j], X1);
                        const float *x0 = X0 + (size_t)j * NC;
                        for (int a = 0; a < na; a++) { const double sc = score(&o->P, a, X1); ce1[a] += (softplus(sc) - tt[j] * sc) / kk; }
                        if (c.pink) { const double sc = pink(&c, pts[j]); ce1[A_PINK] += (softplus(sc) - tt[j] * sc) / kk; }
                        for (int f = 0; f < NET_FEATS; f++)
                            for (int q = FCOL[f]; q < FCOL[f + 1]; q++) d2[f] += ((double)X1[q] - x0[q]) * ((double)X1[q] - x0[q]), v2[f] += (double)x0[q] * x0[q];
                    }
                    ce0[A_PINK] = pk0[0];
                    for (int a = 0; a < NA; a++) { const double d = ce1[a] - ce0[a]; osum[ri][a] += d, osq[ri][a] += d * d; }
                    for (int f = 0; f < NET_FEATS; f++) { const double d = v2[f] > 0 ? sqrt(d2[f] / v2[f]) : 0; fsum[ri][f] += d, fsq[ri][f] += d * d; }
                }
                free(tt);
                nocc++;
            }
        }
        G++;
        if (!o->quiet) printf("probe: test box %d at z %lld y %lld x %lld: %.2f live, %d voxels, mean target %.4f (%.0f s)\n", G, (long long)tb[i].lo[0], (long long)tb[i].lo[1],
                              (long long)tb[i].lo[2], lv, k, s / k, now() - t0), fflush(stdout);
    }
    if (wb) fclose(wb);
    free(tb);
    if (bad || !G) { fprintf(stderr, "probe: %s\n", bad ? "read error in a test box" : "no test box (check --test-z, --region, --live)"); return 1; }

    /* ---- report ---- */
    FILE *out = o->out ? fopen(o->out, "w") : nullptr;
    if (o->out && !out) { perror(o->out); return 1; }
    if (out) fprintf(out, "# ultra probe: ct %s target %s net %s\n# R variant arm n npos auc auc_se ce ce_se prec prec_se aucw aucw_se; J variant arm metric G full delete-one values\n", o->ct, o->target,
                     o->raw ? "none" : o->ckpt ? o->ckpt : "random init");
    if (!o->quiet) printf("\nprobe: test rows: %zu voxels in %d boxes (block = box), mean target %.5f, %zu boxes with an all-zero target\n", NT, G, tsum / (double)NT, zerot);
    double *loo = malloc(sizeof(double) * NMET * (size_t)G);
    mblk *tmp = malloc(sizeof *tmp * (size_t)G);
    for (int v = 0; v < nv; v++) {
        char vn[64];
        if (!v) snprintf(vn, sizeof vn, "plain");
        else snprintf(vn, sizeof vn, "hole%d-%s", o->holes[(v - 1) / 2], v % 2 ? "open" : "filled");
        mres pr = {0};
        if (!o->quiet) {
            if (!v) printf("\nall sampled test voxels:\n");
            else printf("\nthe central %d^3 of a %d^3 hole, %s:\n", o->holes[(v - 1) / 2] / 2, o->holes[(v - 1) / 2], v % 2 ? "not filled (same voxels)" : "filled with the median grey");
            printf("  %-11s %9s %7s   %10s %7s   %8s %7s  %8s   %9s %7s   %9s %9s\n", "arm", "AUC", "se", "AUC in box", "se", "soft CE", "se", "CE/prior", "prec@frac", "se", "voxels", "teacher+");
        }
        for (int a = 0; a < NA; a++) {
            if (a == A_PINK ? !c.pink : a >= na) continue;
            for (int g = 0; g < G; g++) tmp[g] = *MB(v, a, g);
            m_jack(tmp, G, &o->res[v][a], o->se[v][a], loo);
            const mres *r = &o->res[v][a];
            if (!a) pr = *r;
            if (!o->quiet) printf("  %-11s %9.4f %7.4f   %10.4f %7.4f   %8.5f %7.5f  %8.4f   %9.4f %7.4f   %9.0f %9.0f\n", ARM[a].name, r->auc, o->se[v][a][M_AUC], r->aucw, o->se[v][a][M_AUCW],
                                  r->ce, o->se[v][a][M_CE], r->ce / pr.ce, r->prec, o->se[v][a][M_PREC], r->n, r->npos);
            if (!out) continue;
            fprintf(out, "R\t%s\t%s\t%.0f\t%.0f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\n", vn, ARM[a].name, r->n, r->npos, r->auc, o->se[v][a][M_AUC], r->ce, o->se[v][a][M_CE], r->prec,
                    o->se[v][a][M_PREC], r->aucw, o->se[v][a][M_AUCW]);
            for (int k = 0; k < NMET; k++) {
                fprintf(out, "J\t%s\t%s\t%s\t%d\t%.9g", vn, ARM[a].name, MET[k], G, mget(r, k));
                for (int g = 0; g < G; g++) fprintf(out, "\t%.9g", loo[(size_t)k * G + g]);
                fprintf(out, "\n");
            }
        }
    }
    free(loo); free(tmp);
    o->nr = nocc ? nr : 0;
    o->G = G;
    if (nocc) {
        if (!o->quiet) {
            printf("\nocclusion curve over %d test boxes: a shell [r, r + %d) voxels (Chebyshev) from the centre filled with the median grey;\n"
                   "change of the soft CE on the central %d^3 (mean +- se over boxes), and the relative change of each tensor there:\n  %5s", nocc, SHELL, 2 * CEN, "r");
            for (int a = 1; a < NA; a++) if (a == A_PINK ? c.pink : a < na) printf("  %19s", ARM[a].name);
            if (c.m) for (int f = 0; f < NET_FEATS; f++) printf("  |d %-10s|", feat_name[f]);
            printf("\n");
        }
        for (int ri = 0; ri < nr; ri++) {
            if (!o->quiet) printf("  %5d", CEN + ri * SHELL);
            for (int a = 0; a < NA; a++) {
                const double m = osum[ri][a] / nocc, se = nocc > 1 ? sqrt(fmax(osq[ri][a] / nocc - m * m, 0) / (nocc - 1)) : NAN;
                o->occ[ri][a] = m;
                if (!a || (a == A_PINK ? !c.pink : a >= na)) continue;
                if (!o->quiet) printf("  %+9.5f +-%7.5f", m, se);
                if (out) fprintf(out, "O\t%d\t%s\t%d\t%.7f\t%.7f\n", CEN + ri * SHELL, ARM[a].name, nocc, m, se);
            }
            for (int f = 0; f < NET_FEATS; f++) {
                const double m = fsum[ri][f] / nocc, se = nocc > 1 ? sqrt(fmax(fsq[ri][f] / nocc - m * m, 0) / (nocc - 1)) : NAN;
                o->focc[ri][f] = m;
                if (!c.m) continue;
                if (!o->quiet) printf("  %7.4f+-%6.4f", m, se);
                if (out) fprintf(out, "F\t%d\t%s\t%d\t%.7f\t%.7f\n", CEN + ri * SHELL, feat_name[f], nocc, m, se);
            }
            if (!o->quiet) printf("\n");
        }
    }
    if (out && fclose(out)) { perror(o->out); return 1; }
#undef MB
    m_free(M, (size_t)nv * NA * (size_t)(Gmax > 0 ? Gmax : 1));
    free(M); free(X0); free(X1); free(ct); free(tg); free(ct2); free(pts);
    for (int k = 0; k < NET_FEATS; k++) free(c.q[k]);
    free(c.prob);
    net_close(c.m);
    zarr_close(c.zc);
    if (c.zt) zarr_close(c.zt);
    return 0;
}

/* ---- --compare A.tsv:arm[:variant] B.tsv:arm[:variant]: A - B per metric with the paired delete-one-block jackknife error ---- */
static double *jrow(const char *spec, const char *met, int *G, double *full)
{
    char path[4096], arm[64] = "", var[64] = "plain";
    snprintf(path, sizeof path, "%s", spec);
    char *c1 = strchr(path, ':');
    if (!c1) { fprintf(stderr, "probe --compare: %s is not FILE:arm[:variant]\n", spec); return nullptr; }
    *c1 = 0;
    char *c2 = strchr(c1 + 1, ':');
    if (c2) { *c2 = 0; snprintf(var, sizeof var, "%s", c2 + 1); }
    snprintf(arm, sizeof arm, "%s", c1 + 1);
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); return nullptr; }
    size_t cap = 1 << 22;
    char *line = malloc(cap);
    double *v = nullptr;
    while (fgets(line, (int)cap, f)) {
        char a[64], vn[64], m[16];
        int n = 0, g;
        if (sscanf(line, "J\t%63s\t%63s\t%15s\t%d\t%lf%n", vn, a, m, &g, full, &n) != 5 || strcmp(a, arm) || strcmp(vn, var) || strcmp(m, met)) continue;
        v = malloc(sizeof(double) * (size_t)g);
        *G = g;
        const char *p = line + n;
        for (int i = 0; i < g; i++) {
            char *e;
            v[i] = strtod(p, &e);
            if (e == p) v[i] = NAN;
            p = e;
        }
        break;
    }
    fclose(f);
    free(line);
    if (!v) fprintf(stderr, "probe --compare: no delete-one row for arm %s, variant %s, metric %s in %s\n", arm, var, met, path);
    return v;
}
static int compare(const char *A, const char *B)
{
    printf("%s  minus  %s (paired delete-one-block jackknife)\n", A, B);
    for (int k = 0; k < NMET; k++) {
        int ga = 0, gb = 0;
        double fa = 0, fb = 0, *a = jrow(A, MET[k], &ga, &fa), *b = jrow(B, MET[k], &gb, &fb);
        if (!a || !b) return 1;
        if (ga != gb) { fprintf(stderr, "probe --compare: %d and %d blocks: the two runs are not on the same test boxes\n", ga, gb); return 1; }
        double m = 0, s = 0;
        int ok = ga > 1;
        for (int g = 0; g < ga; g++) ok = ok && fp_isfinite(a[g]) && fp_isfinite(b[g]);
        for (int g = 0; ok && g < ga; g++) m += (a[g] - b[g]) / ga;
        for (int g = 0; ok && g < ga; g++) s += (a[g] - b[g] - m) * (a[g] - b[g] - m);
        const double se = ok ? sqrt((ga - 1.0) / ga * s) : NAN;
        printf("  %-5s %9.5f - %9.5f = %+9.5f +- %.5f  (%+.1f se, %d blocks)\n", MET[k], fa, fb, fa - fb, se, fp_lt(0, se) ? (fa - fb) / se : 0, ga);
        free(a); free(b);
    }
    return 0;
}

static int cmd_probe(int argc, char **argv)
{
    prun *o = calloc(1, sizeof *o);
    *o = (prun){.gpu = -1, .win = 256, .margin = 32, .S = 4096, .nfit = 64, .ntest = 64, .live = 0.5, .seed = 1, .net_seed = 1, .threads = ultra_threads() < 8 ? ultra_threads() : 8, .ridge_cv = 1};
    const char *cmpa = nullptr, *cmpb = nullptr;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) goto usage;
        const char *k = argv[i], *v = argv[i + 1];
        long long r[6];
        if (!strcmp(k, "--ct")) o->ct = v;
        else if (!strcmp(k, "--target")) o->target = v;
        else if (!strcmp(k, "--ckpt")) o->ckpt = v;
        else if (!strcmp(k, "--seed")) o->net_seed = strtoull(v, nullptr, 10);
        else if (!strcmp(k, "--raw")) o->raw = atoi(v);
        else if (!strcmp(k, "--gpu")) o->gpu = atoi(v);
        else if (!strcmp(k, "--win")) o->win = atoi(v);
        else if (!strcmp(k, "--margin")) o->margin = atoi(v);
        else if (!strcmp(k, "--per-box")) o->S = atoi(v);
        else if (!strcmp(k, "--tenc")) o->tenc = atoi(v);
        else if (!strcmp(k, "--tvoid")) o->tvoid = atoi(v);
        else if (!strcmp(k, "--nfit")) o->nfit = atoi(v);
        else if (!strcmp(k, "--ntest")) o->ntest = atoi(v);
        else if (!strcmp(k, "--live")) o->live = atof(v);
        else if (!strcmp(k, "--box-seed")) o->seed = strtoull(v, nullptr, 10);
        else if (!strcmp(k, "--ridge-cv")) o->ridge_cv = atoi(v);
        else if (!strcmp(k, "--threads")) o->threads = atoi(v);
        else if (!strcmp(k, "--load")) o->load = v;
        else if (!strcmp(k, "--save")) o->save = v;
        else if (!strcmp(k, "--save-ckpt")) o->save_ckpt = v;
        else if (!strcmp(k, "--out")) o->out = v;
        else if (!strcmp(k, "--boxes")) o->boxes = v;
        else if (!strcmp(k, "--write-boxes")) o->wboxes = v;
        else if (!strcmp(k, "--write-fit-boxes")) o->wfboxes = v;
        else if (!strcmp(k, "--occl")) o->nocc = atoi(v);
        else if (!strcmp(k, "--finetune")) o->finetune = atoi(v);
        else if (!strcmp(k, "--test-z")) { if (sscanf(v, "%lld,%lld", &r[0], &r[1]) != 2) goto usage; o->zt[0] = r[0], o->zt[1] = r[1]; }
        else if (!strcmp(k, "--fit-region")) { if (sscanf(v, "%lld,%lld,%lld,%lld,%lld,%lld", &r[0], &r[1], &r[2], &r[3], &r[4], &r[5]) != 6) goto usage; for (int a = 0; a < 6; a++) o->freg[a] = r[a]; }
        else if (!strcmp(k, "--region")) { if (sscanf(v, "%lld,%lld,%lld,%lld,%lld,%lld", &r[0], &r[1], &r[2], &r[3], &r[4], &r[5]) != 6) goto usage; for (int a = 0; a < 6; a++) o->reg[a] = r[a]; }
        else if (!strcmp(k, "--holes")) {
            for (const char *p = v; *p && o->nh < MAXH;) { o->holes[o->nh++] = atoi(p); p += strcspn(p, ","); p += *p == ','; }
        } else if (!strcmp(k, "--compare")) { cmpa = v; if (i + 2 >= argc) goto usage; cmpb = argv[i + 2]; i++; }
        else goto usage;
    }
    if (cmpa) return compare(cmpa, cmpb);
    if (!o->ct || !o->target || o->S < 1 || o->threads < 1 || (!o->load && !o->zt[1]) || (!o->load && o->nfit < 1) || (!o->boxes && o->ntest < 1)) goto usage;
    const int r = probe_run(o);
    free(o);
    return r;
usage:
    fprintf(stderr, "usage: ultra probe --ct ARRAY --target ARRAY|@edge --test-z Z0,Z1 [--ckpt CKPT | --seed S | --raw 1] [--gpu G]\n"
                    "         [--win 256] [--margin 32] [--per-box 4096] [--nfit 64] [--ntest 64] [--live 0.5] [--tenc 0|1] [--tvoid T] [--box-seed 1] [--threads T] [--ridge-cv 1|0]\n"
                    "         [--region z0,z1,y0,y1,x0,x1 (test boxes)] [--fit-region ... (fit boxes)] [--boxes FILE (test box origins)] [--write-boxes FILE] [--write-fit-boxes FILE]\n"
                    "         [--holes 64,128] [--occl N] [--finetune STEPS [--save-ckpt CKPT]] [--save PROBE] [--load PROBE (no fit)] [--out TSV]\n"
                    "       ultra probe --compare A.tsv:arm[:variant] B.tsv:arm[:variant]\n"
                    "  coordinates are voxels of the arrays given (z, y, x); src/probe.c's header has the definitions\n");
    return 2;
}
ULTRA_CMD(probe, cmd_probe, "probe: --ct ARRAY --target ARRAY --test-z Z0,Z1 [--ckpt CKPT | --seed S | --raw 1] ...: logistic probes of frozen features against a target volume (AUC, soft CE, prec@frac, block jackknife), holes, occlusion curve");

/* ---------------- tests ---------------- */
static double gauss(uint64_t *s)
{
    const double u = ((double)(rng(s) >> 11) + 0.5) * 0x1p-53, v = ((double)(rng(s) >> 11) + 0.5) * 0x1p-53;
    return sqrt(-2 * log(u)) * cos(6.283185307179586 * v);
}
/* a planted linear signal is recovered: soft targets t = sigmoid(b* + w* . x) on correlated columns of unequal scale, one dead column */
static int test_probe_fit(void)
{
    enum { N = 20000 };
    float *X = calloc((size_t)N * NC, sizeof *X), *T = malloc(sizeof *T * N);
    uint64_t s = 3;
    const int a = 4, c0 = ARM[a].c0, d = ARM[a].c1 - c0;   /* the d3 arm: 128 columns */
    double wt[128], bt = -2.5;
    for (int j = 0; j < d; j++) wt[j] = j == 7 ? 0 : 0.05 * gauss(&s) / (1 + j % 5);
    for (int i = 0; i < N; i++) {
        double z = bt, sh = gauss(&s);
        for (int j = 0; j < d; j++) {
            const double x = j == 7 ? 3 : (1 + j % 5) * (gauss(&s) + 0.5 * sh) + 1;
            X[(size_t)i * NC + c0 + j] = (float)x;
            z += wt[j] * (double)(float)x;
        }
        T[i] = (float)sigm(z);
    }
    probe *P = calloc(1, sizeof *P);
    int its, its1;
    const double ce = fit_arm(X, T, N, a, P, 4, &its), ce1 = fit_arm(X, T, N, a, P + 0, 1, &its1);
    double e = 0, floor_ = 0;
    for (int j = 0; j < d; j++) e = fmax(e, fabs(P->w[a][c0 + j] - wt[j]));
    for (int i = 0; i < N; i++) floor_ += -(T[i] * log(T[i]) + (1 - T[i]) * log(1 - (double)T[i])) / N;
    /* the dead column's weight is not identified: its product with the column belongs to the intercept */
    const double be = fabs(P->b[a] + 3 * P->w[a][c0 + 7] - bt);
    printf("  probe_fit: %d columns, %d rows, %d Newton steps: worst weight error %.2e, intercept error %.2e, fit CE %.6f against the targets' entropy %.6f\n", d, N, its, e, be, ce, floor_);
    const int bad = !fp_le(e, 2e-3) || !fp_le(be, 2e-2) || !fp_le(fabs(ce - floor_), 1e-5) || !fp_le(fabs(ce - ce1), 1e-9) || its > 30;
    free(X); free(T); free(P);
    return bad;
}
ULTRA_TEST(probe_fit);

/* the jackknife on known cases: (1) the soft CE of equal blocks is a mean of block means, whose delete-one jackknife error is exactly
   their standard deviation over sqrt(G); (2) AUC of scores N(mu y, 1): the estimate is Phi(mu / sqrt 2) and the jackknife error
   agrees with the spread of the estimate over independent replicates; (3) prec@frac of a perfect and of a constant score */
static int test_probe_jack(void)
{
    enum { G = 60, NB = 150, R = 120 };
    mblk *b = malloc(sizeof *b * G);
    uint64_t s = 9;
    mres est;
    double se[NMET], bm[G], m = 0, v = 0;
    memset(b, 0, sizeof *b * G);
    for (int g = 0; g < G; g++) {
        const double sh = 0.5 * gauss(&s);   /* a block effect: voxels of a block are correlated */
        for (int i = 0; i < NB; i++) m_add(&b[g], gauss(&s) + sh, (rng(&s) & 255) / 255.0);
        bm[g] = b[g].ce / b[g].n;
        m += bm[g] / G;
    }
    for (int g = 0; g < G; g++) v += (bm[g] - m) * (bm[g] - m) / (G - 1);
    m_jack(b, G, &est, se, nullptr);
    const double want = sqrt(v / G);
    int bad = !fp_le(fabs(se[M_CE] - want), 1e-9 * want) || !fp_le(fabs(est.ce - m), 1e-12);
    printf("  probe_jack: soft CE %.5f, jackknife se %.6f, block standard deviation / sqrt(G) %.6f\n", est.ce, se[M_CE], want);
    const double mu = 1.2, truth = 0.5 * erfc(-mu / 2);   /* Phi(mu / sqrt 2) */
    double am = 0, a2 = 0, sem = 0, pm = 0, p2 = 0, psem = 0;
    for (int r = 0; r < R; r++) {
        m_free(b, G);
        for (int g = 0; g < G; g++) {
            const double sh = 0.7 * gauss(&s);
            for (int i = 0; i < NB; i++) { const int y = rng(&s) % 10 < 3; m_add(&b[g], mu * y + gauss(&s) + sh * 0.3, y); }
        }
        m_jack(b, G, &est, se, nullptr);
        am += est.auc / R, a2 += est.auc * est.auc / R, sem += se[M_AUC] / R;
        pm += est.prec / R, p2 += est.prec * est.prec / R, psem += se[M_PREC] / R;
    }
    const double sd = sqrt(a2 - am * am), psd = sqrt(p2 - pm * pm), mu_e = mu / sqrt(1 + 0.09 * 0.49);   /* the block effect widens both classes */
    const double truth_e = 0.5 * erfc(-mu_e / 2);
    printf("  probe_jack: AUC %.4f (theory %.4f; %.4f without the block effect), spread over %d replicates %.5f, mean jackknife se %.5f; prec@frac spread %.5f, jackknife %.5f\n",
           am, truth_e, truth, R, sd, sem, psd, psem);
    bad |= !fp_le(fabs(am - truth_e), 4 * sd / sqrt(R) + 2e-3) || !fp_le(fabs(sem / sd - 1), 0.25) || !fp_le(fabs(psem / psd - 1), 0.35);
    m_free(b, G);   /* a perfect score, then a constant one, 20 % positives */
    for (int g = 0; g < G; g++) for (int i = 0; i < NB; i++) m_add(&b[g], i % 5 ? -3 : 3, i % 5 == 0);
    m_jack(b, G, &est, se, nullptr);
    bad |= !fp_le(fabs(est.auc - 1), 1e-12) || !fp_le(fabs(est.prec - 1), 1e-12) || !fp_le(fabs(est.aucw - 1), 1e-12);
    m_free(b, G);
    for (int g = 0; g < G; g++) for (int i = 0; i < NB; i++) m_add(&b[g], -1, i % 5 == 0);
    m_jack(b, G, &est, se, nullptr);
    bad |= !fp_le(fabs(est.auc - 0.5), 1e-12) || !fp_le(fabs(est.prec - 0.2), 1e-12);
    /* a score that only knows the block (its share of positives): above chance over all pairs, exactly chance within a block */
    m_free(b, G);
    for (int g = 0; g < G; g++) for (int i = 0; i < NB; i++) m_add(&b[g], g % 2 ? 1 : -1, i % (g % 2 ? 3 : 9) == 0);
    m_jack(b, G, &est, se, nullptr);
    printf("  probe_jack: a block-level score: AUC %.4f over all pairs, %.4f within blocks\n", est.auc, est.aucw);
    bad |= !fp_lt(0.6, est.auc) || !fp_le(fabs(est.aucw - 0.5), 1e-12);
    /* exact against brute force: scores in a range of 1e-4 (a histogram over +-12 put them in one bin: AUC 0.5), with ties; the AUC
       and its delete-one values over all P N pairs */
    m_free(b, G);
    for (int g = 0; g < G; g++)
        for (int i = 0; i < 20; i++) { const int y = rng(&s) % 4 == 0; m_add(&b[g], 1e-4 * ((double)(rng(&s) % 50) + 20 * y) / 70, y); }
    double loo[NMET * G];
    m_jack(b, G, &est, se, loo);
    double worst = 0;
    for (int h = -1; h < G; h++) {   /* h: the block left out (-1: none) */
        double u = 0, np = 0, nn = 0;
        for (int g = 0; g < G; g++)
            for (size_t i = 0; i < b[g].n; i++) {
                if (g == h || b[g].t[i] < 0.5f) continue;
                np++;
                for (int k = 0; k < G; k++)
                    for (size_t j = 0; j < b[k].n; j++)
                        if (k != h && b[k].t[j] < 0.5f) u += b[g].s[i] > b[k].s[j] ? 1 : b[g].s[i] == b[k].s[j] ? 0.5 : 0;
            }
        for (int g = 0; g < G; g++) if (g != h) for (size_t i = 0; i < b[g].n; i++) nn += b[g].t[i] < 0.5f;
        const double want = u / (np * nn), got = h < 0 ? est.auc : loo[(size_t)M_AUC * G + h];
        worst = fmax(worst, fabs(got - want));
    }
    {   /* empty blocks (boxes off a crop scan) change neither the estimate nor its SE */
        mres e2;
        double se2[NMET];
        mblk *b2 = calloc((size_t)G + 3, sizeof *b2);
        for (int g = 0; g < G; g++) b2[g + (g >= G / 2 ? 3 : 0)] = b[g];
        m_jack(b2, G + 3, &e2, se2, nullptr);
        printf("  probe_jack: 3 empty blocks among %d: AUC %.6f / %.6f, se %.6f / %.6f\n", G, est.auc, e2.auc, se[M_AUC], se2[M_AUC]);
        bad |= !fp_le(fabs(e2.auc - est.auc), 1e-12) || !fp_le(fabs(se2[M_AUC] - se[M_AUC]), 1e-12) || !fp_le(fabs(se2[M_CE] - se[M_CE]), 1e-12);
        free(b2);
    }
    printf("  probe_jack: scores within 1e-4: AUC %.4f, largest difference from brute force over the estimate and %d delete-one values %.1e\n", est.auc, G, worst);
    bad |= !fp_le(worst, 1e-12) || !fp_lt(0.6, est.auc);
    m_free(b, G);
    free(b);
    return bad;
}
ULTRA_TEST(probe_jack);

/* the fills of the long-range measures: a shell changes exactly its voxels, leaves the centre and the mask alone */
static int test_probe_shell(void)
{
    enum { W = 64 };
    uint8_t *a = malloc(W * W * W), *b = malloc(W * W * W);
    for (size_t v = 0; v < W * W * W; v++) a[v] = (uint8_t)(1 + v % 200);
    a[((size_t)40 * W + 40) * W + 40] = 0;   /* a mask voxel inside the shell 8 .. 16 */
    int bad = 0;
    const size_t n1 = shell_fill(a, W, 8, 16, 255, b), n2 = shell_fill(a, W, 0, 16, 255, b), n3 = shell_fill(a, W, 24, 40, 255, b);
    bad |= n1 != 32 * 32 * 32 - 16 * 16 * 16 - 1 || n2 != 32 * 32 * 32 - 1 || n3 != W * W * W - 48 * 48 * 48;   /* the last is clipped by the window */
    shell_fill(a, W, 8, 16, 255, b);
    for (int z = 0; z < W; z++) for (int y = 0; y < W; y++) for (int x = 0; x < W; x++) {
        const size_t v = ((size_t)z * W + y) * W + x;
        const int dz = z < 32 ? 31 - z : z - 32, dy = y < 32 ? 31 - y : y - 32, dx = x < 32 ? 31 - x : x - 32, d = dz > dy ? (dz > dx ? dz : dx) : (dy > dx ? dy : dx);
        bad |= b[v] != (d >= 8 && d < 16 && a[v] ? 255 : a[v]);
    }
    bad |= median(a, W * W * W) != 100 && median(a, W * W * W) != 101;
    free(a); free(b);
    return bad;
}
ULTRA_TEST(probe_shell);

static int rm_cb(const char *p, const struct stat *, int, struct FTW *) { return remove(p); }
/* the whole chain on a planted volume. CT: random greys, a masked slab; target: t = sigmoid(12 ct / 255 - 6), a function of the
   voxel's own grey. So: the ct arm recovers the planted weights and ranks perfectly, the prior arm is at chance with the base rate
   as precision, the ct arm at the centre of a filled hole is at chance (a constant input per box: exactly 0.5 within a box, near it over all pairs,
   where the boxes' medians differ a little) while the same voxels unfilled are not,
   and filling a shell changes the ct arm nowhere and the 5^3-mean arm only in the first shell (the one that touches the centre).
   Then a saved probe scores the same on reload, --compare of a run with itself is zero, a random-init net's arms and the
   fine-tune hook run on the CPU reference and give finite scores. */
static int test_probe(void)
{
    char d[64], pc[96], pt_[96], ps[96], po[96];
    snprintf(d, sizeof d, "/tmp/ultra_test_probe.%d", (int)getpid());
    mkdir(d, 0777);
    snprintf(pc, sizeof pc, "%s/ct", d), snprintf(pt_, sizeof pt_, "%s/t", d), snprintf(ps, sizeof ps, "%s/probe.txt", d), snprintf(po, sizeof po, "%s/out.tsv", d);
    const int64_t sh[3] = {448, 128, 128};
    const int ch[3] = {64, 64, 64};
    zarr *zc = zarr_create(pc, 0, sh, ch, 0, 9.6, nullptr), *zt = zarr_create(pt_, 0, sh, ch, 0, 9.6, nullptr);
    if (!zc || !zt) return 1;
    uint8_t *c = malloc(64 * 128 * 128), *t = malloc(64 * 128 * 128);
    uint64_t s = 21;
    for (int64_t z0 = 0; z0 < sh[0]; z0 += 64) {
        for (size_t v = 0; v < 64 * 128 * 128; v++) {
            c[v] = (uint8_t)(20 + rng(&s) % 220);
            if (v / (128 * 128) < 3 && z0 == 0) c[v] = 0;   /* a masked slab: no row may come from it */
            t[v] = c[v] ? (uint8_t)lrint(255 * sigm(12 * c[v] / 255.0 - 6)) : 255;
        }
        const int64_t lo[3] = {z0, 0, 0}, n[3] = {64, 128, 128};
        if (zarr_write(zc, lo, n, c) || zarr_write(zt, lo, n, t)) return 1;
    }
    zarr_close(zc); zarr_close(zt);
    free(c); free(t);
    prun *o = calloc(1, sizeof *o);
    const prun base = {.ct = pc, .target = pt_, .gpu = -1, .raw = 1, .win = 64, .margin = 8, .S = 2000, .nfit = 100, .ntest = 100, .live = 0.5, .seed = 1, .net_seed = 5, .threads = 2,
                       .quiet = 1, .zt = {128, 320}, .nh = 1, .holes = {32}, .nocc = 4, .save = ps, .out = po};
    *o = base;
    int bad = probe_run(o) != 0;
    const mres *r = o->res[0];
    printf("  probe: %d fit and %d test boxes; ct arm: weight %.3f (planted 12), intercept %.3f (planted -6), AUC %.5f +- %.5f, soft CE %.5f against the prior's %.5f\n", o->nfit_got, o->G,
           o->P.w[1][0], o->P.b[1], r[1].auc, o->se[0][1][M_AUC], r[1].ce, r[0].ce);
    bad |= o->nfit_got != 16 || o->G != 12 || !fp_le(fabs(o->P.w[1][0] - 12), 0.15) || !fp_le(fabs(o->P.b[1] + 6), 0.1) || !fp_le(0.9999, r[1].auc) || !fp_le(fabs(r[0].auc - 0.5), 1e-12) ||
           !fp_lt(r[1].ce, 0.8 * r[0].ce) || !fp_le(fabs(r[0].prec - r[0].npos / r[0].n), 1e-9) || !fp_le(0.999, r[1].prec) || !fp_le(fabs(o->P.w[2][1]), 1) ||
           !fp_isfinite(o->se[0][1][M_CE]) || !fp_lt(0, o->se[0][1][M_CE]);
    printf("  probe: centre of a 32^3 hole, ct arm: AUC %.4f unfilled, %.4f filled; occlusion: ct arm's CE change %.2e\n", o->res[1][1].auc,
           o->res[2][1].auc, o->occ[0][1]);
    bad |= !fp_le(0.9999, o->res[1][1].auc) || !fp_le(fabs(o->res[2][1].auc - 0.5), 0.03) || !fp_le(fabs(o->res[2][1].aucw - 0.5), 1e-12) || !fp_le(0.9999, o->res[0][1].aucw) || o->nr != 1;   /* 64 window: one shell (16 .. 32) */
    bad |= !fp_le(fabs(o->occ[0][1]), 1e-12);
    const double auc0 = r[1].auc, ce0 = r[2].ce;
    /* reload: no fit, the same test boxes, the same scores */
    *o = base;
    o->load = ps, o->save = nullptr, o->out = nullptr, o->nh = 0, o->nocc = 0;
    bad |= probe_run(o) != 0 || !fp_le(fabs(o->res[0][1].auc - auc0), 1e-9) || !fp_le(fabs(o->res[0][2].ce - ce0), 1e-7) || o->nfit_got != 0;
    char sa[128], sb[128];
    snprintf(sa, sizeof sa, "%s:ct", po), snprintf(sb, sizeof sb, "%s:ct+mean5", po);
    int ga = 0, gb = 0;
    double fa, fb, *ja = jrow(sa, "ce", &ga, &fa), *jb = jrow(sb, "ce", &gb, &fb);
    bad |= !ja || !jb || ga != 12 || gb != 12 || !fp_le(fabs(fb - ce0), 1e-6);
    free(ja); free(jb);
    /* a wider window so that the curve has three shells, and a probe on the 5^3 mean alone: the mean reaches the first shell only */
    probe *Q = calloc(1, sizeof *Q);
    *Q = o->P;
    Q->w[2][0] = 0, Q->w[2][1] = 10, Q->b[2] = -5;
    bad |= probe_save(Q, ps, "test") != 0;
    free(Q);
    *o = base;
    o->win = 128, o->margin = 16, o->nh = 0, o->nocc = 2, o->save = nullptr, o->out = nullptr, o->load = ps;
    bad |= probe_run(o) != 0 || o->nr != 3 || !fp_le(fabs(o->occ[0][1]), 1e-12) || !fp_le(fabs(o->occ[1][1]), 1e-12) || !fp_lt(1e-5, fabs(o->occ[0][2])) || !fp_le(fabs(o->occ[1][2]), 1e-12) ||
           !fp_le(fabs(o->occ[2][2]), 1e-12);
    printf("  probe: 128 window: %d shells; CE change of a probe on the 5^3 mean %.2e, %.2e, %.2e at r = 16, 32, 48; of the ct arm %.2e\n", o->nr, o->occ[0][2], o->occ[1][2], o->occ[2][2], o->occ[0][1]);
    /* the position target: grey values carry no position, so the raw arms are at chance; half the voxels are positive */
    *o = base;
    o->target = "@edge", o->nh = 0, o->nocc = 0, o->save = nullptr, o->out = nullptr;
    bad |= probe_run(o) != 0 || !fp_le(fabs(o->res[0][1].aucw - 0.5), 0.02) || !fp_le(fabs(o->res[0][0].npos / o->res[0][0].n - 0.5), 0.03);
    printf("  probe: position target: %.3f of the voxels in the outer half, ct arm's AUC in box %.4f\n", o->res[0][0].npos / o->res[0][0].n, o->res[0][1].aucw);
    /* a random-init net on the CPU reference, with two fine-tune steps: every arm scores, finitely */
    *o = base;
    o->raw = 0, o->win = 32, o->margin = 0, o->S = 300, o->nfit = 3, o->ntest = 3, o->nh = 1, o->holes[0] = 16, o->nocc = 0, o->save = nullptr, o->out = nullptr, o->finetune = 2;
    bad |= probe_run(o) != 0;
    for (int a = 0; a < NA; a++) bad |= !fp_isfinite(o->res[0][a].ce) || !fp_isfinite(o->res[2][a].ce) || !fp_isfinite(o->res[0][a].auc);
    printf("  probe: random-init net + 2 fine-tune steps (CPU reference, 32^3): soft CE prior %.4f, bottleneck %.4f, d3 %.4f, d0 %.4f, all %.4f, p_ink %.4f\n", o->res[0][0].ce, o->res[0][3].ce,
           o->res[0][4].ce, o->res[0][5].ce, o->res[0][6].ce, o->res[0][7].ce);
    free(o);
    nftw(d, rm_cb, 8, FTW_DEPTH | FTW_PHYS);
    return bad;
}
ULTRA_TEST(probe);

/* probe_quick against the same fit scored by hand: arm ct on rows whose target rises with column 0, two test sets, the second the
   first with column 0 negated (AUC 1 - a), paired delete-one values returned */
static int test_probe_quick(void)
{
    enum { NF = 4000, NT = 2000, G = 20 };
    float *Xf = calloc((size_t)NF * NC, 4), *tf = malloc(NF * 4), *Xt = calloc((size_t)NT * NC, 4), *Xn = calloc((size_t)NT * NC, 4), *tt = malloc(NT * 4);
    int *blk = malloc(NT * sizeof *blk);
    uint64_t s = 5;
    for (int i = 0; i < NF + NT; i++) {
        const double x = gauss(&s), p = sigm(1.5 * x);
        const float t = (float)((rng(&s) >> 11) / 9007199254740992.0 < p);
        if (i < NF) Xf[(size_t)i * NC] = (float)x, tf[i] = t;
        else { const int j = i - NF; Xt[(size_t)j * NC] = (float)x, Xn[(size_t)j * NC] = (float)-x, tt[j] = t, blk[j] = j % G; }
    }
    double l0[G], l1[G];
    probe_test T[2] = {{Xt, tt, blk, NT, G, {0}, l0}, {Xn, tt, blk, NT, G, {0}, l1}};
    const int r = probe_quick(Xf, tf, nullptr, NF, PROBE_CT, 2, T, 2);
    printf("  probe_quick: AUC %.4f +- %.4f, negated %.4f +- %.4f, within-box %.4f\n", T[0].out[0], T[0].out[1], T[1].out[0], T[1].out[1], T[0].out[2]);
    int bad = r || !(T[0].out[0] > 0.75) || !fp_le(fabs(T[0].out[0] + T[1].out[0] - 1), 1e-3) || !(T[0].out[1] > 0 && T[0].out[1] < 0.05);
    for (int g = 0; g < G; g++) bad |= !fp_le(fabs(l0[g] + l1[g] - 1), 1e-3);
    free(Xf); free(tf); free(Xt); free(Xn); free(tt); free(blk);
    return bad;
}
ULTRA_TEST(probe_quick);

/* the cross-validated ridge: 352 columns, one informative, few fit rows (16 boxes x 100): the unpenalised fit overfits, the folds over
   boxes choose a ridge, and the held-out test set scores better with it */
static int test_probe_ridge(void)
{
    enum { NB = 16, PB = 100, NF = NB * PB, NT = 4000 };
    float *Xf = calloc((size_t)NF * NC, 4), *tf = malloc(NF * 4), *Xt = calloc((size_t)NT * NC, 4), *tt = malloc(NT * 4);
    int *bf = malloc(NF * sizeof *bf), *bt = malloc(NT * sizeof *bt);
    uint64_t s = 11;
    for (int i = 0; i < NF + NT; i++) {
        float *x = i < NF ? Xf + (size_t)i * NC : Xt + (size_t)(i - NF) * NC;
        for (int j = 2; j < NC; j++) x[j] = (float)gauss(&s);
        const double p = sigm(-1.5 + 1.0 * x[FCOL[2]]);   /* the first d0 column carries the target */
        const float t = (float)((rng(&s) >> 11) / 9007199254740992.0 < p);
        if (i < NF) tf[i] = t, bf[i] = i / PB;
        else tt[i - NF] = t, bt[i - NF] = (i - NF) % 20;
    }
    probe_test A = {Xt, tt, bt, NT, 20, {0}, nullptr, 0}, B = A;
    probe_quick(Xf, tf, nullptr, NF, PROBE_ALL, 2, &A, 1);
    probe_quick(Xf, tf, bf, NF, PROBE_ALL, 2, &B, 1);
    printf("  probe_ridge: 352 columns, %d fit rows: no ridge AUC %.4f soft CE %.4f; cross-validated ridge %g: AUC %.4f soft CE %.4f\n", NF, A.out[0], A.out[4], B.lam, B.out[0], B.out[4]);
    const int bad = !(B.lam > 0) || !(B.out[4] < A.out[4]) || !(B.out[0] > A.out[0]);
    free(Xf); free(tf); free(Xt); free(tt); free(bf); free(bt);
    return bad;
}
ULTRA_TEST(probe_ridge);

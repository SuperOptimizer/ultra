/* Winding, side and envelope labels from published surfaces: the grid, the fields and the rows-3-4 loss reference (wind.h). */
#include "wind.h"
#include "ultra.h"
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#define QNONE (-1e30f)   /* no winding: invalid vertex, no sheet, a conflict (fast math: no NaN tests anywhere) */
static inline int qok(float q) { return q > -1e29f && q < 1e29f; }
static inline int fbits_bad(float v) { uint32_t b; memcpy(&b, &v, 4); return (b & 0x7f800000u) == 0x7f800000u; }   /* NaN / inf by bits */

struct wind_grid {
    int n[3];
    size_t V;
    float *q;          /* winding of the sheet voxel; QNONE none or conflict */
    uint8_t *grp;      /* group, 255 none */
    uint8_t *src;      /* source id of the first sample */
    int8_t *nrm;       /* [3][V] the sheet normal x 127 */
    uint8_t *ref;      /* 1: written by a reference (non-yielding) source */
    int8_t *off;       /* [3][V] the sheet point nearest the voxel centre among the samples, x 254 (sub-voxel position) */
    int32_t *site;     /* nearest sheet voxel (wind_fields), -1 none */
    float *d2;         /* squared distance from the voxel centre to its site's (wind_fields; an integer, exact), >= 1e30 none */
};

/* ---- a small parallel for (at most 8 workers: the desk's CPU rule) ---- */
typedef struct { void (*fn)(void *, long, long); void *u; long n, chunk; _Atomic long next; } pjob;
static void *pwork(void *a)
{
    pjob *j = a;
    for (;;) {
        const long b = atomic_fetch_add(&j->next, j->chunk);
        if (b >= j->n) break;
        j->fn(j->u, b, b + j->chunk < j->n ? b + j->chunk : j->n);
    }
    return nullptr;
}
#include <time.h>
double wnow(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
static void pfor(long n, long chunk, void (*fn)(void *, long, long), void *u);
void wind_pfor(long n, long chunk, void (*fn)(void *, long, long), void *u) { pfor(n, chunk, fn, u); }
static void pfor(long n, long chunk, void (*fn)(void *, long, long), void *u)
{
    int T = ultra_threads();   /* the process's CPUs (affinity, cgroup quota) */
    if (T > 64) T = 64;
    if (T > (n + chunk - 1) / chunk) T = (int)((n + chunk - 1) / chunk);
    pjob j = {fn, u, n, chunk, 0};
    if (T <= 1) { pwork(&j); return; }
    pthread_t t[64];
    for (int i = 0; i < T; i++) ultra_spawn(&t[i], pwork, &j, "wind");
    for (int i = 0; i < T; i++) pthread_join(t[i], nullptr);
}

wind_grid *wind_grid_new(const int n[3])
{
    wind_grid *g = calloc(1, sizeof *g);
    if (!g) return nullptr;
    memcpy(g->n, n, sizeof g->n);
    g->V = (size_t)n[0] * n[1] * n[2];
    g->q = malloc(g->V * 4), g->grp = malloc(g->V), g->src = malloc(g->V), g->nrm = calloc(3 * g->V, 1), g->off = calloc(3 * g->V, 1), g->ref = calloc(g->V, 1), g->site = nullptr;
    if (!g->q || !g->grp || !g->src || !g->nrm || !g->off || !g->ref) { wind_grid_free(g); return nullptr; }
    for (size_t v = 0; v < g->V; v++) g->q[v] = QNONE;
    memset(g->grp, 255, g->V), memset(g->src, 255, g->V);
    return g;
}
void wind_grid_free(wind_grid *g)
{
    if (!g) return;
    free(g->q), free(g->grp), free(g->src), free(g->nrm), free(g->off), free(g->ref), free(g->site), free(g->d2), free(g);
}
const float *wind_grid_q(const wind_grid *g) { return g->q; }
const uint8_t *wind_grid_group(const wind_grid *g) { return g->grp; }
const uint8_t *wind_grid_src(const wind_grid *g) { return g->src; }
const int8_t *wind_grid_normal(const wind_grid *g) { return g->nrm; }
const int32_t *wind_grid_site(const wind_grid *g) { return g->site; }

/* the samples of a sheet whose voxel lies in grid planes z0 <= z < z1: the threads take one z range each, every one walking the quads in
   the same order, so each voxel sees its samples in the serial order (the result does not depend on the thread count) */
typedef struct { wind_grid *g; const float *zyx, *q; int w, h, group, src, yield, parts; _Atomic long in, drop; } addjob;
static void add_part(void *u, long pb, long pe)
{
    addjob *A = u;
    wind_grid *g = A->g;
    const float *zyx = A->zyx, *q = A->q;
    const int w = A->w, h = A->h, group = A->group, src = A->src, yield = A->yield;
    const int *n = g->n;
    for (long part = pb; part < pe; part++) {
    const long z0 = (long)n[0] * part / A->parts, z1 = (long)n[0] * (part + 1) / A->parts;
    long in = 0, drop = 0;
    for (int r = 0; r + 1 < h; r++)
        for (int c = 0; c + 1 < w; c++) {
            const size_t i[4] = {(size_t)r * w + c, (size_t)r * w + c + 1, (size_t)(r + 1) * w + c, (size_t)(r + 1) * w + c + 1};
            float qq[4], lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f}, qmn = 1e30f, qmx = -1e30f;
            int ok = 1;
            for (int k = 0; k < 4 && ok; k++) {
                qq[k] = q[i[k]];
                ok = !fbits_bad(qq[k]) && qok(qq[k]);
                for (int a = 0; a < 3 && ok; a++) {
                    const float v = zyx[3 * i[k] + a];
                    ok = !fbits_bad(v);
                    if (v < lo[a]) lo[a] = v;
                    if (v > hi[a]) hi[a] = v;
                }
                if (qq[k] < qmn) qmn = qq[k];
                if (qq[k] > qmx) qmx = qq[k];
            }
            if (!ok || qmx - qmn > 0.25f) continue;
            if (hi[0] < -1 || hi[1] < -1 || hi[2] < -1 || lo[0] > n[0] || lo[1] > n[1] || lo[2] > n[2]) continue;
            if (hi[0] < (float)z0 - 1 || lo[0] > (float)z1) continue;   /* no sample of it rounds into this part's planes */
            const float *P00 = zyx + 3 * i[0], *P01 = zyx + 3 * i[1], *P10 = zyx + 3 * i[2], *P11 = zyx + 3 * i[3];
            double lu = 0, lv = 0, e[4][3];
            for (int a = 0; a < 3; a++) e[0][a] = P01[a] - P00[a], e[1][a] = P11[a] - P10[a], e[2][a] = P10[a] - P00[a], e[3][a] = P11[a] - P01[a];
            for (int k = 0; k < 2; k++) {
                const double a = sqrt(e[k][0] * e[k][0] + e[k][1] * e[k][1] + e[k][2] * e[k][2]), b = sqrt(e[k + 2][0] * e[k + 2][0] + e[k + 2][1] * e[k + 2][1] + e[k + 2][2] * e[k + 2][2]);
                if (a > lu) lu = a;
                if (b > lv) lv = b;
            }
            const int mu = (int)ceil(lu / 0.5), mv = (int)ceil(lv / 0.5);
            if (mu > 256 || mv > 256) continue;   /* a quad over 128 voxels across: a broken mesh cell, not a sheet */
            double nz = e[0][1] * e[2][2] - e[0][2] * e[2][1], ny = e[0][2] * e[2][0] - e[0][0] * e[2][2], nx = e[0][0] * e[2][1] - e[0][1] * e[2][0];
            const double nl = sqrt(nz * nz + ny * ny + nx * nx);
            int8_t nn[3] = {0, 0, 0};
            if (nl > 0) nn[0] = (int8_t)lrint(127 * nz / nl), nn[1] = (int8_t)lrint(127 * ny / nl), nn[2] = (int8_t)lrint(127 * nx / nl);
            for (int a = 0; a <= mv; a++)
                for (int b = 0; b <= mu; b++) {
                    const double s = mu ? (double)b / mu : 0, t = mv ? (double)a / mv : 0, w00 = (1 - s) * (1 - t), w01 = s * (1 - t), w10 = (1 - s) * t, w11 = s * t;
                    long p[3];
                    double f[3], f2 = 0;
                    int inside = 1;
                    for (int k = 0; k < 3; k++) {
                        const double c = w00 * P00[k] + w01 * P01[k] + w10 * P10[k] + w11 * P11[k];
                        p[k] = lrint(c), f[k] = c - (double)p[k], f2 += f[k] * f[k];
                        inside &= p[k] >= 0 && p[k] < n[k];
                    }
                    if (!inside || p[0] < z0 || p[0] >= z1) continue;
                    in++;
                    const float qs = (float)(w00 * qq[0] + w01 * qq[1] + w10 * qq[2] + w11 * qq[3]);
                    const size_t v = ((size_t)p[0] * n[1] + (size_t)p[1]) * n[2] + (size_t)p[2];
                    int8_t *of = g->off;
                    const size_t V = g->V;
                    const double o2 = ((double)of[v] * of[v] + (double)of[V + v] * of[V + v] + (double)of[2 * V + v] * of[2 * V + v]) / (254.0 * 254.0);
                    if (yield && g->ref[v] && g->grp[v] == group) {
                        /* a reference voxel (ufsm): a sample of another wrap (|dq| >= 1/2) is dropped (wind-assign's disagreeing cells), one
                           within 4/18 turn is the same wrap (codes-merge keeps the first), one between makes the voxel a conflict */
                        if (!qok(g->q[v])) continue;
                        const float d = fabsf(g->q[v] - qs);
                        if (d >= 0.5f) drop++;
                        else if (d > 4.f / 18) g->q[v] = QNONE;
                        continue;
                    }
                    if (g->grp[v] == 255 || (g->grp[v] == group && qok(g->q[v]) && fabsf(g->q[v] - qs) <= 0.25f && f2 < o2)) {
                        /* a new sheet voxel, or a sample of the same wrap nearer its centre */
                        g->grp[v] = (uint8_t)group, g->src[v] = (uint8_t)src, g->q[v] = qs, g->ref[v] = !yield;
                        for (int k = 0; k < 3; k++) g->nrm[k * V + v] = nn[k], of[k * V + v] = (int8_t)lrint(254 * f[k]);
                    } else if (g->grp[v] == group && qok(g->q[v]) && fabsf(g->q[v] - qs) > 0.25f) g->q[v] = QNONE;   /* two wraps in one voxel */
                }
        }
    atomic_fetch_add(&A->in, in), atomic_fetch_add(&A->drop, drop);
    }
}
long wind_grid_add(wind_grid *g, const float *zyx, const float *q, int w, int h, int group, int src, int yield, long *dropped)
{
    if (group < 0 || group >= WIND_GROUPS) return -1;
    int T = ultra_threads();
    if (T > 64) T = 64;
    if (T > g->n[0]) T = g->n[0];
    if (T < 1) T = 1;
    addjob A = {g, zyx, q, w, h, group, src, yield, T, 0, 0};
    pfor(T, 1, add_part, &A);
    if (dropped) *dropped = atomic_load(&A.drop);
    return atomic_load(&A.in);
}

/* ---- exact Euclidean feature transform (Felzenszwalb and Huttenlocher), one axis at a time carrying the site ---- */
typedef struct { wind_grid *g; float *D; int32_t *s2; int ax; } edtjob;
static void edt_lines(void *u, long b, long e)
{
    edtjob *J = u;
    const int *n = J->g->n, ax = J->ax, a1 = ax == 0 ? 1 : 0, a2 = ax == 2 ? 1 : 2, L = n[ax];
    const size_t st[3] = {(size_t)n[1] * n[2], (size_t)n[2], 1};
    double *f = malloc((size_t)L * 8), *zz = malloc((size_t)(L + 1) * 8);
    int *vv = malloc((size_t)L * 4);
    for (long li = b; li < e; li++) {
        const size_t base = (size_t)(li / n[a2]) * st[a1] + (size_t)(li % n[a2]) * st[a2];
        int k = -1;
        for (int q = 0; q < L; q++) {
            f[q] = J->D[base + q * st[ax]];
            if (!(f[q] < 1e30)) continue;
            double s;
            while (k >= 0 && (s = ((f[q] + (double)q * q) - (f[vv[k]] + (double)vv[k] * vv[k])) / (2.0 * q - 2.0 * vv[k])) <= zz[k]) k--;
            if (k < 0) vv[0] = q, zz[0] = -1e300, k = 0;
            else k++, vv[k] = q, zz[k] = s;
            zz[k + 1] = 1e300;
        }
        if (k < 0) continue;   /* no site on this line yet: stays infinite */
        int j = 0;
        for (int q = 0; q < L; q++) {
            while (zz[j + 1] < q) j++;
            const size_t o = base + q * st[ax];
            J->D[o] = (float)((double)(q - vv[j]) * (q - vv[j]) + f[vv[j]]);
            J->g->site[o] = J->s2[base + vv[j] * st[ax]];
        }
    }
    free(f), free(zz), free(vv);
}
static int edt(wind_grid *g)
{
    const size_t V = g->V;
    float *D = g->d2 ? g->d2 : malloc(V * 4);
    int32_t *s2 = malloc(V * 4);
    if (!g->site) g->site = malloc(V * 4);
    if (!D || !s2 || !g->site) { if (D != g->d2) free(D); free(s2); return -1; }
    g->d2 = D;   /* kept: the rays step on it */
    for (size_t v = 0; v < V; v++) {
        const int s = g->grp[v] != 255;
        D[v] = s ? 0.f : 1e31f, g->site[v] = s ? (int32_t)v : -1;
    }
    for (int ax = 2; ax >= 0; ax--) {
        memcpy(s2, g->site, V * 4);
        edtjob J = {g, D, s2, ax};
        const int a1 = ax == 0 ? 1 : 0, a2 = ax == 2 ? 1 : 2;
        pfor((long)g->n[a1] * g->n[a2], 256, edt_lines, &J);
    }
    free(s2);
    return 0;
}

/* ---- rays ---- */
enum { M_HIT, M_EDGE, M_FAR, M_SAME, M_CONF, M_GROUP, M_OFFEDGE };
static inline void coords(const wind_grid *g, size_t v, double p[3])
{
    p[2] = (double)(v % g->n[2]), p[1] = (double)((v / g->n[2]) % g->n[1]), p[0] = (double)(v / ((size_t)g->n[1] * g->n[2]));
}
static inline void sheetpos(const wind_grid *g, size_t v, double p[3])   /* the sheet point of a sheet voxel (centre + sub-voxel offset) */
{
    coords(g, v, p);
    for (int k = 0; k < 3; k++) p[k] += g->off[k * g->V + v] / 254.0;
}
/* sphere tracing from x along u: the first sheet voxel of another wrap within one voxel of the ray. Same-wrap sheet voxels are passed
   for the first 2 voxels (leaving the own sheet), later they end the ray (a fold: the wrap seen again) */
static int march(const wind_grid *g, const double x[3], const double u[3], int ga, float qa, double rmax, int32_t *hit)
{
    const int *n = g->n;
    double tau = 0;
    for (;;) {
        long iy[3];
        for (int k = 0; k < 3; k++) {
            iy[k] = lrint(x[k] + tau * u[k]);
            if (iy[k] < 0 || iy[k] >= n[k]) return M_EDGE;
        }
        const size_t v = ((size_t)iy[0] * n[1] + (size_t)iy[1]) * n[2] + (size_t)iy[2];
        const float d2 = g->d2[v];   /* the squared distance to the site, an integer: the site itself is read only near a sheet */
        if (!(d2 < 1e30f)) return M_FAR;
        const double D = sqrt((double)d2);
        if (D <= 1.0) {
            const int32_t f = g->site[v];
            const float qf = g->q[f];
            const int same = g->grp[f] == ga && qok(qf) && fabsf(qf - qa) < 0.5f;
            if (!same) { *hit = f; return g->grp[f] != ga ? M_GROUP : !qok(qf) ? M_CONF : M_HIT; }
            if (tau > 2.0) return M_SAME;
        }
        double st = D - 0.87;   /* the nearest sheet to the ray point is at least D - sqrt(3)/2 away */
        if (st < 0.5) st = 0.5;
        tau += st;
        if (tau > rmax) return M_FAR;
    }
}

enum { C_SHEET, C_CONFL, C_BRACK, C_PHASE, C_MOD4, C_DENS, C_SIDE, C_ENV1, C_ENV0, C_NOSITE, C_EDGE, C_SAME, C_SKIP, C_ODD, C_GROUP, C_CONFHIT, C_FAR,
       C_SENSEN, C_SENSEOUT, C_OFFEDGE, C_SKIPCT, C_AIR, C_AIRSHEET, C_SENSEN0, C_SENSEOUT0, C_SKMEMO, C_SKVOX, C_SENSENC, C_BIN0, C_N = C_BIN0 + 60 };
typedef struct {
    wind_grid *g;
    const wind_params *p;
    int lo[3], m[3];
    wind_out *o;
    double rmax;
    float *sv;                     /* spacing per crop voxel for the medians (0: none) */
    _Atomic int8_t *memo;          /* skip test per sheet voxel and side of its normal (2 v + side): -1 not yet, 0 / 1, 2 no gap that way */
    _Atomic size_t cnt[C_N];
} fjob;

static inline uint8_t mod4code(double W)
{
    double r = fmod(W, 4.0);
    if (r < 0) r += 4.0;
    long c = lrint(63.0 * r);
    return (uint8_t)(c % WIND_PERIOD);
}
static inline uint8_t denscode(double s)
{
    long c = lrint(32.0 * log2(s));
    return (uint8_t)(c < 1 ? 1 : c > 254 ? 254 : c);
}
/* is x outward of the sheet point p (radially, about the axis at p's z)? 1 / 0, -1 no axis */
/* the skip test of sheet voxel a's gap on one side of its normal (side 1: along +n), once per sheet voxel and side (memo): the gap from
   a's voxel centre along the normal to the next wrap (one turn apart), the layer test on the segment between the two sheet positions
   (inner first). 2: no such gap that way */
static int gap_skip(const fjob *J, size_t a, int side)
{
    const int8_t had = atomic_load_explicit(&J->memo[2 * a + side], memory_order_relaxed);
    if (had >= 0) return had;
    const wind_grid *g = J->g;
    const wind_params *P = J->p;
    double na[3], nl = 0, x[3], pa[3];
    for (int k = 0; k < 3; k++) na[k] = g->nrm[k * g->V + a] / 127.0, nl += na[k] * na[k];
    int r = 2;
    if (nl > 0 && qok(g->q[a])) {
        nl = sqrt(nl);
        const size_t P2 = (size_t)g->n[1] * g->n[2];
        x[0] = (double)(a / P2), x[1] = (double)((a % P2) / g->n[2]), x[2] = (double)(a % g->n[2]);
        const double uu[3] = {(side ? 1 : -1) * na[0] / nl, (side ? 1 : -1) * na[1] / nl, (side ? 1 : -1) * na[2] / nl};
        int32_t h;
        if (march(g, x, uu, g->grp[a], g->q[a], J->rmax, &h) == M_HIT) {
            const double dq = g->q[h] - g->q[a];
            if (fabs(fabs(dq) - 1) <= 0.25) {
                double pb[3];
                sheetpos(g, a, pa), sheetpos(g, (size_t)h, pb);
                r = P->skip(P->skip_ud, dq > 0 ? pa : pb, dq > 0 ? pb : pa) ? 1 : 0;
                atomic_fetch_add_explicit((_Atomic size_t *)&J->cnt[C_SKMEMO], 1, memory_order_relaxed);
            }
        }
    }
    atomic_store_explicit(&J->memo[2 * a + side], (int8_t)r, memory_order_relaxed);
    return r;
}

static int outward(const wind_params *P, const double p[3], const double x[3])
{
    if (!P->axis) return -1;
    double cy, cx;
    P->axis(P->axis_ud, p[0], &cy, &cx);
    return (x[1] - p[1]) * (p[1] - cy) + (x[2] - p[2]) * (p[2] - cx) > 0;
}

static void fields_rows(void *u, long b, long e)
{
    fjob *J = u;
    wind_grid *g = J->g;
    const wind_params *P = J->p;
    const int *m = J->m;
    size_t c[C_N] = {0};
    for (long li = b; li < e; li++) {   /* one (z, y) row of the crop */
        const int cz = (int)(li / m[1]), cy = (int)(li % m[1]);
        if (P->row_step > 1 && (cz % P->row_step || cy % P->row_step)) continue;   /* a check: a subsample of the rows */
        for (int cx = 0; cx < m[2]; cx++) {
            const size_t o = ((size_t)cz * m[1] + cy) * m[2] + cx;
            const double x[3] = {(double)(cz + J->lo[0]), (double)(cy + J->lo[1]), (double)(cx + J->lo[2])};
            const size_t v = ((size_t)(cz + J->lo[0]) * g->n[1] + (size_t)(cy + J->lo[1])) * g->n[2] + (size_t)(cx + J->lo[2]);
            uint8_t ph = WIND_UNK, m4 = WIND_UNK, cp = WIND_UNK, ds = 0, sd = WIND_UNK, en = WIND_UNK, kn = 0;
            J->sv[o] = 0;
            const int32_t a = g->site[v];
            if (a < 0) { c[C_NOSITE]++; goto store; }
            {
                double pa[3], da = 0, na[3];
                sheetpos(g, (size_t)a, pa);
                for (int k = 0; k < 3; k++) da += (x[k] - pa[k]) * (x[k] - pa[k]), na[k] = g->nrm[k * g->V + a] / 127.0;
                da = sqrt(da);
                const int ga = g->grp[a];
                const float qa = g->q[a];
                const double nl = sqrt(na[0] * na[0] + na[1] * na[1] + na[2] * na[2]);
                if (nl > 0) for (int k = 0; k < 3; k++) na[k] /= nl;
                if ((size_t)a == v) {   /* a sheet voxel */
                    kn |= WK_SHEET, c[C_SHEET]++;
                    en = 1;
                    if (!qok(qa)) { c[C_CONFL]++; goto store; }
                    if (P->air && P->air[g->src[a]]) { c[C_AIRSHEET]++; goto store; }   /* a sheet on no papyrus: no winding labels */
                    ph = 0, m4 = mod4code(qa), cp = (uint8_t)ga, kn |= WK_PHASE | WK_MOD4;
                    if (nl > 0) {   /* the spacing: the gaps either way along the normal */
                        double sum = 0, gap_out = 0;
                        int k2 = 0;
                        for (int sg = -1; sg <= 1; sg += 2) {
                            const double uu[3] = {sg * na[0], sg * na[1], sg * na[2]};
                            int32_t h;
                            if (march(g, x, uu, ga, qa, J->rmax, &h) != M_HIT) continue;
                            const double dq = g->q[h] - qa;
                            if (fabs(fabs(dq) - 1) > 0.25) continue;
                            if (P->air && P->air[g->src[h]]) continue;   /* the next wrap's sheet lies on no papyrus: not a spacing */
                            double ph2[3], d2 = 0;
                            sheetpos(g, (size_t)h, ph2);
                            if (P->skip) {   /* a gap that skips CT layers: once per sheet voxel and side */
                                const int sk = gap_skip(J, (size_t)a, sg > 0);
                                if (sk == 2) c[C_SKVOX]++;
                                if (sk == 1 || (sk == 2 && P->skip(P->skip_ud, dq > 0 ? pa : ph2, dq > 0 ? ph2 : pa))) continue;
                            }
                            for (int k = 0; k < 3; k++) d2 += (ph2[k] - x[k]) * (ph2[k] - x[k]);
                            d2 = sqrt(d2), sum += d2, k2++;
                            if (dq > 0) gap_out = d2;
                        }
                        if (k2) {
                            const double s = gap_out > 0 ? gap_out : sum / k2;
                            ds = denscode(s), kn |= WK_DENS, J->sv[o] = (float)s;
                        }
                    }
                    goto store;
                }
                /* off the sheets: the ray from x away from a. Along a's normal when x lies within 45 degrees of it (or within 2 voxels of
                   a: the rasterised sheet's lattice steps); else x is beyond the edge of a's sheet (or a has no normal): the ray x - a, no
                   bracket (the voxel is not between two sheets) */
                double uu[3], dot = 0;
                for (int k = 0; k < 3; k++) dot += na[k] * (x[k] - pa[k]);
                const int along = nl > 0 && (fabs(dot) >= 0.7071 * da || da <= 2);   /* next to a sheet: always along its normal */
                for (int k = 0; k < 3; k++) uu[k] = along ? (dot > 0 ? na[k] : -na[k]) : (x[k] - pa[k]) / da;
                int32_t h = -1;
                int r = march(g, x, uu, ga, qa, J->rmax, &h);
                if (!qok(qa)) r = M_CONF;
                if (r == M_HIT && !along) r = M_OFFEDGE;
                double dq = 0;
                if (r == M_HIT) {
                    dq = g->q[h] - qa;
                    const double ad = fabs(dq);
                    if (ad > 1.25) { c[ad >= 1.75 ? C_SKIP : C_ODD]++; r = -1; }
                    else if (ad < 0.75) { c[C_ODD]++; r = -1; }
                }
                if (r == M_HIT) {
                    double pb[3], db = 0;
                    sheetpos(g, (size_t)h, pb);
                    for (int k = 0; k < 3; k++) db += (x[k] - pb[k]) * (x[k] - pb[k]);
                    db = sqrt(db);
                    const int a_in = dq > 0;
                    const double din = a_in ? da : db, dout = a_in ? db : da, qin = a_in ? qa : g->q[h], qout = a_in ? g->q[h] : qa, s = din + dout, t = din / s;
                    const double W = qin + t * (qout - qin);
                    int ow = -1, binix = -1, owb = 0;
                    if (P->axis && (o & (P->row_step > 1 ? 3u : 63u)) == 0) {   /* the q sense, on a subsample (a check: denser): every pair (SENSEN0), and below the pairs that keep labels */
                        const double *pin = a_in ? pa : pb, *pout = a_in ? pb : pa;
                        /* checkable only when the pair's direction is near the radial line about the axis (|cos| >= sense_cos): where the
                           sheets run along it (a squashed scroll, or the axis off) the radial test has no sign */
                        double cyx, cxx;
                        P->axis(P->axis_ud, pin[0], &cyx, &cxx);
                        const double d0 = pout[0] - pin[0], d1 = pout[1] - pin[1], d2 = pout[2] - pin[2], r1 = pin[1] - cyx, r2 = pin[2] - cxx;
                        const double dl = sqrt(d0 * d0 + d1 * d1 + d2 * d2), rl = sqrt(r1 * r1 + r2 * r2);
                        const double cs = dl > 0 && rl > 0 ? fabs(d1 * r1 + d2 * r2) / (dl * rl) : 0;
                        const int ow0 = outward(P, pin, pout), kind = g->ref[a] && g->ref[h] ? 0 : g->ref[a] != g->ref[h] ? 1 : 2;
                        const int bin = cs >= 1 ? 9 : (int)(cs * 10);
                        binix = C_BIN0 + 2 * (10 * kind + bin), owb = ow0 == 1;   /* counted below when the pair keeps its labels */
                        if (cs >= P->sense_cos) {
                        ow = ow0;
                        c[C_SENSEN0]++, c[C_SENSEOUT0] += ow == 1;
                        if (P->mix && g->ref[a] != g->ref[h]) {   /* a yielding sheet against a reference one */
                            const int sy = g->ref[a] ? g->src[h] : g->src[a];
                            atomic_fetch_add_explicit(&P->mix[sy], 1, memory_order_relaxed);
                            if (ow == 1) atomic_fetch_add_explicit(&P->mix[255 + sy], 1, memory_order_relaxed);
                        }
                        } else c[C_SENSENC]++;
                    }
                    int skp = 0;
                    if (P->skip) {   /* the gap's test, once per sheet voxel and side of a (the voxel's own segment where a has none that way) */
                        const int sk = gap_skip(J, (size_t)a, dot > 0);
                        c[C_SKVOX] += sk == 2;
                        skp = sk == 1 || (sk == 2 && P->skip(P->skip_ud, a_in ? pa : pb, a_in ? pb : pa));
                    }
                    if (skp) {   /* the pair skips CT layers: no winding labels */
                        en = 1, kn |= WK_ENV, c[C_SKIPCT]++;
                        goto store;
                    }
                    if (P->air && (P->air[g->src[a]] || P->air[g->src[h]])) {   /* a sheet of the pair lies on no papyrus: no winding labels */
                        en = 1, kn |= WK_ENV, c[C_AIR]++;
                        goto store;
                    }
                    if (ow >= 0) c[C_SENSEN]++, c[C_SENSEOUT] += ow == 1;
                    if (binix >= 0) c[binix]++, c[binix + 1] += owb;
                    long pc = lrint(WIND_PERIOD * t);
                    ph = (uint8_t)(pc % WIND_PERIOD), m4 = mod4code(W), cp = (uint8_t)ga, ds = denscode(s), en = 1;
                    kn |= WK_PHASE | WK_MOD4 | WK_DENS | WK_ENV;
                    J->sv[o] = (float)s;
                    c[C_BRACK]++;
                    goto store;
                }
                /* not bracketed: the envelope from the axis and what lies beyond */
                if (r == M_EDGE) c[C_EDGE]++;
                else if (r == M_FAR) c[C_FAR]++;
                else if (r == M_SAME) c[C_SAME]++;
                else if (r == M_CONF) c[C_CONFHIT]++;
                else if (r == M_GROUP) c[C_GROUP]++;
                else if (r == M_OFFEDGE) c[C_OFFEDGE]++;
                const int beyond = r == -1 || r == M_SAME || r == M_CONF || r == M_GROUP || r == M_OFFEDGE;   /* a sheet on the far side */
                const int ow = outward(P, pa, x);
                if (beyond || ow == 0) en = 1;
                else if (ow == 1 && qok(qa)) {
                    const double qm = P->qmax ? P->qmax[ga] : 1e30;
                    if (qa <= qm - 1) en = 1;   /* a wrap of the group lies further out at this azimuth */
                    else if (P->outer_complete) en = 254;   /* outside the outermost wrap if far enough: the second pass */
                }
            }
        store:
            if (en == 1) kn |= WK_ENV;
            J->o->phase[o] = ph, J->o->mod4[o] = m4, J->o->comp[o] = cp, J->o->dens[o] = ds, J->o->side[o] = sd, J->o->env[o] = en, J->o->known[o] = kn;
        }
    }
    for (int k = 0; k < C_N; k++) if (c[k]) atomic_fetch_add(&J->cnt[k], c[k]);
}

/* the second pass: outward of the outermost wrap, farther than half the group's median spacing -> outside, nearer -> unknown */
typedef struct { fjob *J; const double *smed; } ejob;
static void env_rows(void *u, long b, long e)
{
    ejob *E = u;
    fjob *J = E->J;
    wind_grid *g = J->g;
    const int *m = J->m;
    size_t n0 = 0;
    for (long li = b; li < e; li++) {
        const int cz = (int)(li / m[1]), cy = (int)(li % m[1]);
        for (int cx = 0; cx < m[2]; cx++) {
            const size_t o = ((size_t)cz * m[1] + cy) * m[2] + cx;
            if (J->o->env[o] != 254) continue;
            const size_t v = ((size_t)(cz + J->lo[0]) * g->n[1] + (size_t)(cy + J->lo[1])) * g->n[2] + (size_t)(cx + J->lo[2]);
            const int32_t a = g->site[v];
            double pa[3], da = 0;
            sheetpos(g, (size_t)a, pa);
            const double x[3] = {(double)(cz + J->lo[0]), (double)(cy + J->lo[1]), (double)(cx + J->lo[2])};
            for (int k = 0; k < 3; k++) da += (x[k] - pa[k]) * (x[k] - pa[k]);
            const double sm = E->smed[g->grp[a]];
            if (sm > 0 && sqrt(da) > 0.5 * sm) J->o->env[o] = 0, J->o->known[o] |= WK_ENV, n0++;
            else J->o->env[o] = WIND_UNK;
        }
    }
    if (n0) atomic_fetch_add(&J->cnt[C_ENV0], n0);
}
static int cmpf(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }

int wind_fields(wind_grid *g, const wind_params *p, const int lo[3], const int m[3], wind_out *o, wind_info *info)
{
    memset(info, 0, sizeof *info);
    for (int k = 0; k < 3; k++) if (lo[k] < 0 || m[k] <= 0 || lo[k] + m[k] > g->n[k]) return -1;
    double t0 = wnow();
    if (edt(g)) return -1;
    info->t_edt = wnow() - t0, t0 = wnow();
    const size_t M = (size_t)m[0] * m[1] * m[2];
    fjob *J = calloc(1, sizeof *J);
    if (!J) return -1;
    J->g = g, J->p = p, J->o = o;
    memcpy(J->lo, lo, sizeof J->lo), memcpy(J->m, m, sizeof J->m);
    J->rmax = p->rmax > 0 ? p->rmax : sqrt((double)g->n[0] * g->n[0] + (double)g->n[1] * g->n[1] + (double)g->n[2] * g->n[2]);
    double qm[WIND_GROUPS];
    wind_params P = *p;
    if (!P.qmax) {   /* the grid's own largest q per group */
        for (int k = 0; k < WIND_GROUPS; k++) qm[k] = -1e30;
        for (size_t v = 0; v < g->V; v++) if (g->grp[v] < WIND_GROUPS && qok(g->q[v]) && g->q[v] > qm[g->grp[v]]) qm[g->grp[v]] = g->q[v];
        P.qmax = qm;
    }
    J->p = &P;
    J->sv = malloc(M * 4);
    J->memo = P.skip ? malloc(2 * g->V) : nullptr;
    if (!J->sv || (P.skip && !J->memo)) { free(J->sv), free((void *)J->memo), free(J); return -1; }
    if (J->memo) memset((void *)J->memo, 0xff, 2 * g->V);
    pfor((long)m[0] * m[1], 16, fields_rows, J);
    info->t_rays = wnow() - t0, t0 = wnow();
    /* the median spacing per group (bracketed and sheet voxels) */
    size_t *cntg = calloc(WIND_GROUPS, sizeof *cntg);
    for (size_t i = 0; i < M; i++) if (J->sv[i] > 0 && o->comp[i] < WIND_GROUPS) cntg[o->comp[i]]++;
    for (int k = 0; k < WIND_GROUPS; k++) {
        if (!cntg[k]) continue;
        info->groups++;
        const size_t step = cntg[k] / 200000 + 1;   /* a subsample is enough for a median */
        float *s = malloc((cntg[k] / step + 1) * 4);
        size_t ns = 0, seen = 0;
        for (size_t i = 0; i < M; i++)
            if (J->sv[i] > 0 && o->comp[i] == k && seen++ % step == 0) s[ns++] = J->sv[i];
        qsort(s, ns, 4, cmpf);
        info->s_med[k] = ns ? s[ns / 2] : 0;
        free(s);
    }
    free(cntg);
    ejob E = {J, info->s_med};
    pfor((long)m[0] * m[1], 16, env_rows, &E);
    info->t_env = wnow() - t0;
    for (size_t i = 0; i < M; i++) {
        info->phase += (o->known[i] & WK_PHASE) != 0, info->mod4 += (o->known[i] & WK_MOD4) != 0, info->dens += (o->known[i] & WK_DENS) != 0;
        info->side += (o->known[i] & WK_SIDE) != 0, info->env1 += o->env[i] == 1;
    }
    info->voxels = M;
    info->sheet = J->cnt[C_SHEET], info->conflict = J->cnt[C_CONFL], info->bracketed = J->cnt[C_BRACK], info->env0 = J->cnt[C_ENV0];
    info->no_site = J->cnt[C_NOSITE], info->edge = J->cnt[C_EDGE], info->same_wrap = J->cnt[C_SAME], info->skipped_wrap = J->cnt[C_SKIP];
    info->odd_step = J->cnt[C_ODD], info->other_group = J->cnt[C_GROUP], info->conflict_hit = J->cnt[C_CONFHIT], info->far = J->cnt[C_FAR];
    info->off_edge = J->cnt[C_OFFEDGE], info->skip_ct = J->cnt[C_SKIPCT], info->sense_n = J->cnt[C_SENSEN], info->sense_out = J->cnt[C_SENSEOUT];
    info->sense_nc = J->cnt[C_SENSENC];
    for (int k = 0; k < 3; k++)
        for (int b2 = 0; b2 < 10; b2++)
            for (int e2 = 0; e2 < 2; e2++) info->sense_bins[k][b2][e2] = J->cnt[C_BIN0 + 2 * (10 * k + b2) + e2];
    info->skip_calls_memo = J->cnt[C_SKMEMO], info->skip_calls_vox = J->cnt[C_SKVOX];
    info->air = J->cnt[C_AIR], info->air_sheet = J->cnt[C_AIRSHEET], info->sense_n_all = J->cnt[C_SENSEN0], info->sense_out_all = J->cnt[C_SENSEOUT0];
    free(J->sv), free((void *)J->memo), free(J);
    return 0;
}

void wind_known_bits(uint8_t *known, const uint8_t *ct, const int m[3], long z_off, long z_res)
{
    const size_t P = (size_t)m[1] * m[2];
    for (int z = 0; z < m[0]; z++) {
        const int res = z_res >= 0 && z + z_off >= z_res;
        for (size_t i = 0; i < P; i++) {
            const size_t v = (size_t)z * P + i;
            if (ct && !ct[v]) known[v] |= WK_CT0;
            if (res) known[v] |= WK_RES;
        }
    }
}

double wind_mod4_loss(const float *zc, const float *zs, const uint8_t *mod4, const uint8_t *comp, const float *w, size_t n, float *gc, float *gs, double *den)
{
    double S[WIND_GROUPS][6];   /* sum w, sum w |z|^2, X, Y (sum w z conj u), U, V (sum w u) */
    memset(S, 0, sizeof S);
    for (size_t i = 0; i < n; i++) {
        if (mod4[i] >= WIND_PERIOD || comp[i] >= WIND_GROUPS) continue;
        const double wi = w ? w[i] : 1;
        if (!(wi > 0)) continue;
        const double th = 2 * M_PI * mod4[i] / (double)WIND_PERIOD, uc = cos(th), us = sin(th);
        double *s = S[comp[i]];
        s[0] += wi, s[1] += wi * ((double)zc[i] * zc[i] + (double)zs[i] * zs[i]);
        s[2] += wi * (zc[i] * uc + zs[i] * us), s[3] += wi * (zs[i] * uc - zc[i] * us), s[4] += wi * uc, s[5] += wi * us;
    }
    double L = 0, Dn = 0, G[WIND_GROUPS][2];
    for (int c = 0; c < WIND_GROUPS; c++) {
        const double *s = S[c];
        G[c][0] = 1, G[c][1] = 0;
        if (!(s[0] > 0)) continue;
        const double R = sqrt(s[2] * s[2] + s[3] * s[3]);
        L += s[1] + s[0] - 2 * R;
        Dn += s[0] - (s[4] * s[4] + s[5] * s[5]) / s[0];
        if (R > 0) G[c][0] = s[2] / R, G[c][1] = s[3] / R;
    }
    if (den) *den = Dn;
    const double inv = Dn > 0 ? 1 / Dn : 0;
    if (gc || gs)
        for (size_t i = 0; i < n; i++) {
            float a = 0, b = 0;
            if (mod4[i] < WIND_PERIOD && comp[i] < WIND_GROUPS) {
                const double wi = w ? w[i] : 1;
                if (wi > 0) {
                    const double th = 2 * M_PI * mod4[i] / (double)WIND_PERIOD, uc = cos(th), us = sin(th), gx = G[comp[i]][0], gy = G[comp[i]][1];
                    const double tc = gx * uc - gy * us, ts = gx * us + gy * uc;   /* g u */
                    a = (float)(2 * wi * (zc[i] - tc) * inv), b = (float)(2 * wi * (zs[i] - ts) * inv);
                }
            }
            if (gc) gc[i] = a;
            if (gs) gs[i] = b;
        }
    return L * inv;
}

/* Row 6: the depth through the papyrus sheet from its recto face (wind.h wind_side_depth) */
typedef struct {
    const wind_grid *g;
    const uint8_t *ct;
    const int *lo, *m;
    double iso;
    const double *reach;
    int recto;
    void (*axis)(void *, double, double *, double *);
    void *ud;
    uint8_t *side;
    _Atomic size_t n;
} sjob;
static double ctlin(const uint8_t *ct, const int *n, const double p[3], int *ok)
{
    const int z0 = (int)floor(p[0]), y0 = (int)floor(p[1]), x0 = (int)floor(p[2]);
    if (z0 < 0 || y0 < 0 || x0 < 0 || z0 + 1 >= n[0] || y0 + 1 >= n[1] || x0 + 1 >= n[2]) { *ok = 0; return 0; }
    const double fz = p[0] - z0, fy = p[1] - y0, fx = p[2] - x0;
    double s = 0;
    for (int c = 0; c < 8; c++) {
        const int dz = c >> 2, dy = (c >> 1) & 1, dx = c & 1;
        const uint8_t v = ct[((size_t)(z0 + dz) * n[1] + (y0 + dy)) * n[2] + (x0 + dx)];
        if (!v) { *ok = 0; return 0; }   /* no data: no face can be placed */
        s += (dz ? fz : 1 - fz) * (dy ? fy : 1 - fy) * (dx ? fx : 1 - fx) * v;
    }
    return s;
}
/* distance from x along u to the first iso crossing (linear between half-voxel samples), -1 if none within reach or no data */
static double face(const uint8_t *ct, const int *n, const double x[3], const double u[3], double iso, double reach)
{
    double prev = 0;
    for (int k = 0; 0.5 * k <= reach; k++) {
        const double d = 0.5 * k, p[3] = {x[0] + d * u[0], x[1] + d * u[1], x[2] + d * u[2]};
        int ok = 1;
        const double c = ctlin(ct, n, p, &ok);
        if (!ok) return -1;
        if (c < iso) return k ? d - 0.5 * (iso - c) / (prev - c) : 0;
        prev = c;
    }
    return -1;
}
static void side_rows(void *u, long b, long e)
{
    sjob *J = u;
    const wind_grid *g = J->g;
    const int *m = J->m, *n = g->n;
    size_t cnt = 0;
    for (long li = b; li < e; li++) {
        const int cz = (int)(li / m[1]), cy = (int)(li % m[1]);
        for (int cx = 0; cx < m[2]; cx++) {
            const size_t o = ((size_t)cz * m[1] + cy) * m[2] + cx;
            const double x[3] = {(double)(cz + J->lo[0]), (double)(cy + J->lo[1]), (double)(cx + J->lo[2])};
            const size_t v = ((size_t)(cz + J->lo[0]) * n[1] + (size_t)(cy + J->lo[1])) * n[2] + (size_t)(cx + J->lo[2]);
            J->side[o] = WIND_UNK;
            if (!J->ct[v] || J->ct[v] < J->iso) continue;   /* papyrus voxels only: CT 0 is no data, below iso is void */
            const int32_t a = g->site[v];
            if (a < 0 || g->grp[a] >= WIND_GROUPS) continue;
            double pa[3], na[3], nl = 0;
            sheetpos(g, (size_t)a, pa);
            for (int k = 0; k < 3; k++) na[k] = g->nrm[k * g->V + a] / 127.0, nl += na[k] * na[k];
            if (!(nl > 0.25)) continue;
            nl = sqrt(nl);
            double cy0, cx0;
            J->axis(J->ud, pa[0], &cy0, &cx0);
            const double sg = na[1] * (pa[1] - cy0) + na[2] * (pa[2] - cx0) >= 0 ? 1 : -1;   /* outward */
            double uo[3], ui[3];
            for (int k = 0; k < 3; k++) uo[k] = sg * na[k] / nl, ui[k] = -uo[k];
            const double reach = J->reach[g->grp[a]] > 0 ? J->reach[g->grp[a]] : 32;
            const double dz = x[0] - pa[0], dy = x[1] - pa[1], dx = x[2] - pa[2];
            if (dz * dz + dy * dy + dx * dx > 4 * reach * reach) continue;   /* the sheet's normal is local: within one spacing of it */
            const double di = face(J->ct, n, x, ui, J->iso, reach), dout = face(J->ct, n, x, uo, J->iso, reach);
            if (di < 0 || dout < 0 || di + dout <= 0) continue;
            const double t = (J->recto > 0 ? di : dout) / (di + dout);
            J->side[o] = (uint8_t)lrint(254 * t);
            cnt++;
        }
    }
    if (cnt) atomic_fetch_add(&J->n, cnt);
}
size_t wind_side_depth(const wind_grid *g, const uint8_t *ct, const int lo[3], const int m[3], double iso, const double *reach, int recto,
                       void (*axis)(void *, double, double *, double *), void *ud, uint8_t *side)
{
    if (!g->site || !axis || !recto) {
        memset(side, WIND_UNK, (size_t)m[0] * m[1] * m[2]);
        return 0;
    }
    sjob J = {g, ct, lo, m, iso, reach, recto, axis, ud, side, 0};
    pfor((long)m[0] * m[1], 16, side_rows, &J);
    return J.n;
}

/* a CT layer between two sheet positions (wind.h wind_ct_layer) */
int wind_ct_layer(const uint8_t *ct, const int n[3], const double a[3], const double b[3], double iso, int minrun)
{
    const double len = sqrt((b[0] - a[0]) * (b[0] - a[0]) + (b[1] - a[1]) * (b[1] - a[1]) + (b[2] - a[2]) * (b[2] - a[2]));
    const int N = (int)(len / 0.5) + 1;
    if (N < 4 || N > 4096) return 0;
    float pr[4096];
    /* trilinear in float along the segment; a sample whose cell leaves the CT or touches CT 0 ends the test (0) */
    const float a0 = (float)a[0], a1 = (float)a[1], a2 = (float)a[2], d0 = (float)((b[0] - a[0]) / (N - 1)), d1 = (float)((b[1] - a[1]) / (N - 1)),
                d2 = (float)((b[2] - a[2]) / (N - 1));
    const size_t sy = (size_t)n[2], sz = (size_t)n[1] * n[2];
    for (int i = 0; i < N; i++) {
        const float pz = a0 + (float)i * d0, py = a1 + (float)i * d1, px = a2 + (float)i * d2;
        if (!(pz >= 0 && py >= 0 && px >= 0)) return 0;
        const int z0 = (int)pz, y0 = (int)py, x0 = (int)px;
        if (z0 + 1 >= n[0] || y0 + 1 >= n[1] || x0 + 1 >= n[2]) return 0;
        const uint8_t *c = ct + (size_t)z0 * sz + (size_t)y0 * sy + (size_t)x0;
        const float v000 = c[0], v001 = c[1], v010 = c[sy], v011 = c[sy + 1], v100 = c[sz], v101 = c[sz + 1], v110 = c[sz + sy], v111 = c[sz + sy + 1];
        if (!(c[0] && c[1] && c[sy] && c[sy + 1] && c[sz] && c[sz + 1] && c[sz + sy] && c[sz + sy + 1])) return 0;   /* no data: not tested */
        const float fz = pz - (float)z0, fy = py - (float)y0, fx = px - (float)x0;
        const float c00 = v000 + fx * (v001 - v000), c01 = v010 + fx * (v011 - v010), c10 = v100 + fx * (v101 - v100), c11 = v110 + fx * (v111 - v110);
        const float c0 = c00 + fy * (c01 - c00), c1 = c10 + fy * (c11 - c10);
        pr[i] = c0 + fz * (c1 - c0);
    }
    static const float gk[9] = {1.f, 0.8824969f, 0.6065307f, 0.3246525f, 0.1353353f, 0.0439369f, 0.0111090f, 0.0021875f, 0.0003355f};   /* exp(-k^2 / 8) */
    float sw = 0;
    for (int k = -8; k <= 8; k++) sw += gk[k < 0 ? -k : k];
    const float thr = (float)iso * sw;   /* smoothed >= iso  <=>  the weighted sum >= iso times the weights' sum */
    /* smoothed lazily, the runs followed as it goes: the first interior run long enough ends the test. Reflected ends (scipy's default) */
    int run0 = -1;
    for (int i = 0; i < N; i++) {
        float sv = 0;
        if (i >= 8 && i + 8 < N)
            for (int k = -8; k <= 8; k++) sv += gk[k < 0 ? -k : k] * pr[i + k];
        else
            for (int k = -8; k <= 8; k++) {
                int j = i + k;
                j = j < 0 ? -j - 1 : j >= N ? 2 * N - 1 - j : j;
                if (j < 0) j = 0;
                if (j >= N) j = N - 1;
                sv += gk[k < 0 ? -k : k] * pr[j];
            }
        const int up = sv >= thr;
        if (up && run0 < 0) run0 = i;
        else if (!up && run0 >= 0) {
            if (run0 > 0 && i - run0 >= minrun) return 1;
            run0 = -1;
        }
    }
    return 0;
}

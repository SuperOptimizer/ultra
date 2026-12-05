/* ultra wind: published surfaces + a CT box -> a winding label group (wind.h; design note /home/forrest/wind-work/DESIGN.txt).
   Surfaces: tifxyz directories ({x,y,z}.tif in level-0 voxels of the scan, -1 = invalid vertex) with a winding per vertex from q.tif
   beside them, or rebuilt from a seed record (ufsm wind_seed: q = off + dir phi, phi the azimuth about the axis / 2 pi unwrapped along
   the grid by breadth-first search from the first valid vertex, the largest 4-connected component only; off from q_start at the start
   column, the start being the end column the q grows from). */
#include "ultra.h"
#include "wind.h"
#include "data.h"
#include "json.h"
#include "mon.h"
#include "tiff.h"
#include "zarr.h"
#include "png.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct { int n; double *z, *y, *x; } waxis;   /* control points, level-0 voxels, sorted by z */
static int axis_cmp(const void *a, const void *b) { const double *p = a, *q = b; return (p[0] > q[0]) - (p[0] < q[0]); }
static int axis_load(const char *path, waxis *A)
{
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    const long L = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *t = malloc((size_t)L + 1);
    const size_t got = fread(t, 1, (size_t)L, f);
    fclose(f);
    json *j = json_parse(t, got);
    free(t);
    const json *cp = json_get(j, "control_points");
    if (!cp || cp->type != J_ARR || !cp->n) { json_free(j); return -1; }
    double *p = malloc(cp->n * 3 * sizeof *p);
    for (size_t i = 0; i < cp->n; i++) {
        const json *e = json_at(cp, i);
        p[3 * i] = json_num(json_get(e, "z"), 0), p[3 * i + 1] = json_num(json_get(e, "y"), 0), p[3 * i + 2] = json_num(json_get(e, "x"), 0);
        json_get(e, "score");
    }
    json_free(j);
    qsort(p, cp->n, 3 * sizeof *p, axis_cmp);
    A->n = (int)cp->n, A->z = malloc(A->n * 8), A->y = malloc(A->n * 8), A->x = malloc(A->n * 8);
    for (int i = 0; i < A->n; i++) A->z[i] = p[3 * i], A->y[i] = p[3 * i + 1], A->x[i] = p[3 * i + 2];
    free(p);
    return 0;
}
static void axis_at(const waxis *A, double z, double *cy, double *cx)   /* linear in z, constant beyond the ends */
{
    if (z <= A->z[0]) { *cy = A->y[0], *cx = A->x[0]; return; }
    if (z >= A->z[A->n - 1]) { *cy = A->y[A->n - 1], *cx = A->x[A->n - 1]; return; }
    int i = 0;
    while (i + 2 < A->n && A->z[i + 1] < z) i++;
    const double f = A->z[i + 1] > A->z[i] ? (z - A->z[i]) / (A->z[i + 1] - A->z[i]) : 0;
    *cy = A->y[i] + f * (A->y[i + 1] - A->y[i]), *cx = A->x[i] + f * (A->x[i + 1] - A->x[i]);
}
/* grid <-> level-0: a level-L voxel j is centred at level-0 2^L j + (2^L - 1) / 2 */
typedef struct { const waxis *A; int L; double org[3]; } gaxis;   /* org: the grid's first voxel in level voxels */
static double to_l0(double g, double org, int L) { const double s = (double)(1 << L); return (g + org) * s + 0.5 * (s - 1); }
static double from_l0(double v, double org, int L) { const double s = (double)(1 << L); return (v - 0.5 * (s - 1)) / s - org; }
static void gaxis_fn(void *ud, double z, double *cy, double *cx)
{
    const gaxis *G = ud;
    double y0, x0;
    axis_at(G->A, to_l0(z, G->org[0], G->L), &y0, &x0);
    *cy = from_l0(y0, G->org[1], G->L), *cx = from_l0(x0, G->org[2], G->L);
}

static float *read_tif(const char *dir, const char *name, int *w, int *h)   /* a float32 single-page tif, nullptr if absent */
{
    char p[PATH_MAX];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    struct stat st;
    if (stat(p, &st)) return nullptr;
    tiff *t = tiff_open_file(p);
    tiff_page pg;
    if (!t || tiff_page_info(t, 0, &pg) || pg.bits != 32 || pg.fmt != 3 || pg.spp != 1) {
        fprintf(stderr, "wind: %s: not a float32 tif (%s)\n", p, tiff_error());
        if (t) tiff_close(t);
        return nullptr;
    }
    float *o = malloc((size_t)pg.w * pg.h * 4);
    if (!o || tiff_read_page(t, 0, o)) { fprintf(stderr, "wind: %s: cannot read\n", p); free(o), o = nullptr; }
    tiff_close(t);
    *w = pg.w, *h = pg.h;
    return o;
}
static int fnan(float v)   /* NaN or inf, by the bits (fast math: no NaN compares) */
{
    uint32_t b;
    memcpy(&b, &v, 4);
    return (b & 0x7f800000u) == 0x7f800000u;
}
static json *read_json(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    const long L = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *t = malloc((size_t)L + 1);
    const size_t got = fread(t, 1, (size_t)L, f);
    fclose(f);
    json *j = json_parse(t, got);
    free(t);
    return j;
}

static void jesc(char *o, size_t n, const char *v)
{
    size_t k = 0;
    for (; *v && k + 3 < n; v++) {
        if ((unsigned char)*v < 0x20) continue;
        if (*v == '"' || *v == '\\') o[k++] = '\\';
        o[k++] = *v;
    }
    o[k] = 0;
}

static int cmpf_cmd(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
/* phi = azimuth about the axis / 2 pi, unwrapped along the grid by breadth-first search from the first valid vertex of each 4-connected
   component (ufsm wind_seed / wind_assign); comp: the component per vertex (-1 invalid); returns the largest component, -1 none, -2 memory */
static int phi_unwrap(const float *xyz, int w, int h, const waxis *A, double *phi, int32_t *comp)
{
    const size_t N = (size_t)w * h;
    int32_t *queue = malloc(N * 4);
    if (!queue) return -2;
    for (size_t i = 0; i < N; i++) comp[i] = -1;
    int nc = 0, best = -1;
    size_t bsize = 0;
    for (size_t s = 0; s < N; s++) {
        if (xyz[3 * s] < 0 || comp[s] >= 0) continue;
        double cy, cx;
        axis_at(A, xyz[3 * s + 2], &cy, &cx);
        size_t qh = 0, qt = 0, cs = 0;
        queue[qt++] = (int32_t)s, comp[s] = nc, phi[s] = atan2(xyz[3 * s + 1] - cy, xyz[3 * s] - cx) / (2 * M_PI);
        while (qh < qt) {
            const int32_t i = queue[qh++];
            const int r = i / w, c = i % w;
            cs++;
            const int nb[4][2] = {{r - 1, c}, {r + 1, c}, {r, c - 1}, {r, c + 1}};
            double cyi, cxi;
            axis_at(A, xyz[3 * (size_t)i + 2], &cyi, &cxi);
            const double ti = atan2(xyz[3 * (size_t)i + 1] - cyi, xyz[3 * (size_t)i] - cxi);
            for (int k = 0; k < 4; k++) {
                const int rr = nb[k][0], cc = nb[k][1];
                if (rr < 0 || rr >= h || cc < 0 || cc >= w) continue;
                const size_t j = (size_t)rr * w + cc;
                if (xyz[3 * j] < 0 || comp[j] >= 0) continue;
                double cyj, cxj;
                axis_at(A, xyz[3 * j + 2], &cyj, &cxj);
                double d = atan2(xyz[3 * j + 1] - cyj, xyz[3 * j] - cxj) - ti;
                d -= 2 * M_PI * round(d / (2 * M_PI));
                phi[j] = phi[i] + d / (2 * M_PI), comp[j] = nc, queue[qt++] = (int32_t)j;
            }
        }
        if (cs > bsize) bsize = cs, best = nc;
        nc++;
    }
    free(queue);
    return best;
}
/* ufsm wind_seed (the first generation's own gauge): q = off + dir phi on the largest component, q = q_start at the start column (the end
   column q grows from); *span the rebuilt span (turns) */
static int q_from_seed(const float *xyz, int w, int h, const waxis *A, int dir, double q_start, float *q, double *span)
{
    const size_t N = (size_t)w * h;
    double *phi = malloc(N * 8);
    int32_t *comp = malloc(N * 4);
    const int best = phi && comp ? phi_unwrap(xyz, w, h, A, phi, comp) : -2;
    if (best < 0) { free(phi), free(comp); return -1; }
    int c0 = w, c1 = -1;
    for (size_t i = 0; i < N; i++)
        if (comp[i] == best) {
            const int c = (int)(i % w);
            if (c < c0) c0 = c;
            if (c > c1) c1 = c;
        }
    double sp[2] = {0, 0};
    size_t se[2] = {0, 0};
    for (size_t i = 0; i < N; i++) {
        if (comp[i] != best) continue;
        const int c = (int)(i % w);
        if (c == c0) sp[0] += phi[i], se[0]++;
        else if (c == c1) sp[1] += phi[i], se[1]++;
    }
    for (int e = 0; e < 2; e++) if (se[e]) sp[e] /= (double)se[e];
    const int st = dir * (sp[1] - sp[0]) >= 0 ? 0 : 1;
    const double off = q_start - dir * sp[st];
    *span = dir * (sp[1 - st] - sp[st]);
    for (size_t i = 0; i < N; i++) q[i] = comp[i] == best ? (float)(off + dir * phi[i]) : -1e30f;
    free(phi), free(comp);
    return 0;
}
/* ufsm wind_assign / wind-assign's q.tif (a later generation in the reference's gauge, qB): q = K + dir phi on component 0 (the largest;
   assign.jsonl lists the components of >= 1 % of the vertices, here only it), K the reference's winding mod 14 (its codes' period).
   *med: the median q (a subsample) */
static int cmpf_q(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
static int q_from_assign(const float *xyz, int w, int h, const waxis *A, int dir, int K, float *q, double *med)
{
    const size_t N = (size_t)w * h;
    double *phi = malloc(N * 8);
    int32_t *comp = malloc(N * 4);
    const int best = phi && comp ? phi_unwrap(xyz, w, h, A, phi, comp) : -2;
    if (best < 0) { free(phi), free(comp); return -1; }
    size_t nb = 0;
    for (size_t i = 0; i < N; i++) {
        q[i] = comp[i] == best ? (float)(K + dir * phi[i]) : -1e30f;
        nb += comp[i] == best;
    }
    const size_t stride = nb / 65536 + 1;
    float *v = malloc((nb / stride + 2) * 4);
    size_t nv = 0, k = 0;
    for (size_t i = 0; i < N; i++) if (comp[i] == best && k++ % stride == 0) v[nv++] = q[i];
    qsort(v, nv, 4, cmpf_q);
    *med = v[nv / 2];
    free(v), free(phi), free(comp);
    return 0;
}
/* the windings a segment's name gives (.../<id>-wAAA-BBB/...): their middle (AAA + BBB + 1) / 2; -1 none */
static int name_mid(const char *path, double *mid)
{
    for (const char *p = path; (p = strstr(p, "-w")); p += 2) {
        int a, b, k = 0;
        if (sscanf(p, "-w%d-%d%n", &a, &b, &k) == 2 && k > 0 && b >= a) { *mid = 0.5 * (a + b + 1); return 0; }
    }
    return -1;
}
static json *read_jsonl(const char *path)   /* one object per line, as a J_ARR */
{
    FILE *f = fopen(path, "r");
    if (!f) return nullptr;
    char *line = nullptr;
    size_t cap = 0, cnt = 0;
    json **arr = nullptr;
    ssize_t r;
    while ((r = getline(&line, &cap, f)) > 0) {
        json *e = json_parse(line, (size_t)r);
        if (!e) continue;
        arr = realloc(arr, (cnt + 1) * sizeof *arr), arr[cnt++] = e;
    }
    free(line), fclose(f);
    json *j = calloc(1, sizeof *j);
    j->type = J_ARR, j->items = arr, j->n = cnt;
    return j;
}
static const json *rec_for(const json *l, const char *base)
{
    for (size_t k = 0; l && k < l->n; k++)
        if (!strcmp(json_str(json_get(l->items[k], "surface"), ""), base)) return l->items[k];
    return nullptr;
}

/* a source kept in memory between the two rasterisations: vertices in grid voxels (z, y, x), q */
enum { WMAXS = 254, LIFT_TODO = -1000000, LIFT_NONE = -2000000 };
typedef struct {
    char path[PATH_MAX];
    int group, yield, w, h, lift, lift_chk;   /* lift_chk: lifted by its name, to be checked on the box's reference sheets */
    char kind[20];
    float *zyx, *q;
    long samples, dropped;
    int air;                 /* its sheet lies on no papyrus in the box (profile peak under the iso): not moved */
    long mixn;               /* yielding: subsampled pairs with a reference sheet checked against the axis; mixs their outward share */
    double mixs;
    int ydrop;               /* yielding: left out by --yield-floor (its pairs with the reference sheets in reverse) */
    double span_rec, span_got, qmin, qmax, shift;   /* shift: voxels moved along the outward normal (the CT anchor) */
    size_t voxels;
} wsrc;

enum { PROF_R = 12, PROF_N = 4 * PROF_R + 1 };
static double trilin(const uint8_t *ct, const int n[3], double z, double y, double x, int *ok)
{
    const int z0 = (int)floor(z), y0 = (int)floor(y), x0 = (int)floor(x);
    if (z0 < 0 || y0 < 0 || x0 < 0 || z0 + 1 >= n[0] || y0 + 1 >= n[1] || x0 + 1 >= n[2]) { *ok = 0; return 0; }
    const double fz = z - z0, fy = y - y0, fx = x - x0;
    double s = 0;
    for (int c = 0; c < 8; c++) {
        const int dz = c >> 2, dy = (c >> 1) & 1, dx = c & 1;
        const uint8_t v = ct[((size_t)(z0 + dz) * n[1] + (y0 + dy)) * n[2] + (x0 + dx)];
        if (!v) { *ok = 0; return 0; }
        s += (dz ? fz : 1 - fz) * (dy ? fy : 1 - fy) * (dx ? fx : 1 - fx) * v;
    }
    return s;
}
/* per source, the mean CT profile along the outward normal (-R..R voxels in halves) over a fifth of its sheet voxels in the crop */
typedef struct { double sum[PROF_N]; size_t n[PROF_N]; } wprof;
/* in blocks of PROF_BZ crop planes on the threads, each block its own partial sums, added in block order (the result does not depend on
   the thread count) */
enum { PROF_BZ = 8 };
typedef struct { const wind_grid *g; const uint8_t *ctb; const int *n, *m; int pad; const gaxis *GA; wprof *part; size_t *vox; } pjob_t;
static void prof_blocks(void *u, long b, long e)
{
    const pjob_t *J = u;
    const int *n = J->n, *m = J->m, pad = J->pad;
    const size_t NV = (size_t)n[0] * n[1] * n[2];
    const float *gq = wind_grid_q(J->g);
    const uint8_t *gs = wind_grid_src(J->g);
    const int8_t *gn = wind_grid_normal(J->g);
    for (long blk = b; blk < e; blk++) {
        wprof *pr = J->part + (size_t)blk * WMAXS;
        size_t *vox = J->vox + (size_t)blk * WMAXS;
        const int z1 = (int)(blk + 1) * PROF_BZ < m[0] ? (int)(blk + 1) * PROF_BZ : m[0];
        for (int z = (int)blk * PROF_BZ; z < z1; z++)
            for (int y = 0; y < m[1]; y++)
                for (int x = 0; x < m[2]; x++) {
                    const size_t v = ((size_t)(z + pad) * n[1] + (y + pad)) * n[2] + (x + pad);
                    if (gs[v] >= WMAXS || !(gq[v] > -1e29f)) continue;
                    vox[gs[v]]++;
                    if ((z * 7 + y * 3 + x) % 5) continue;
                    double nv[3] = {gn[v] / 127.0, gn[NV + v] / 127.0, gn[2 * NV + v] / 127.0};
                    const double nl = sqrt(nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2]);
                    if (!(nl > 0.5)) continue;
                    const double p[3] = {(double)(z + pad), (double)(y + pad), (double)(x + pad)};
                    double cy, cx;
                    gaxis_fn((void *)J->GA, p[0], &cy, &cx);
                    if (nv[1] * (p[1] - cy) + nv[2] * (p[2] - cx) < 0) nv[0] = -nv[0], nv[1] = -nv[1], nv[2] = -nv[2];
                    for (int k = 0; k < PROF_N; k++) {
                        const double d = 0.5 * (k - 2 * PROF_R) / nl;
                        int ok = 1;
                        const double c = trilin(J->ctb, n, p[0] + d * nv[0], p[1] + d * nv[1], p[2] + d * nv[2], &ok);
                        if (ok) pr[gs[v]].sum[k] += c, pr[gs[v]].n[k]++;
                    }
                }
    }
}
static int profiles(const wind_grid *g, const uint8_t *ctb, const int n[3], int pad, const int m[3], const gaxis *GA, wprof *pr, wsrc *src)
{
    const long nb = (m[0] + PROF_BZ - 1) / PROF_BZ;
    pjob_t J = {g, ctb, n, m, pad, GA, calloc((size_t)nb * WMAXS, sizeof(wprof)), calloc((size_t)nb * WMAXS, sizeof(size_t))};
    if (!J.part || !J.vox) { free(J.part), free(J.vox); return -1; }
    wind_pfor(nb, 1, prof_blocks, &J);
    memset(pr, 0, WMAXS * sizeof *pr);
    for (int s = 0; s < WMAXS; s++) src[s].voxels = 0;
    for (long blk = 0; blk < nb; blk++)
        for (int s = 0; s < WMAXS; s++) {
            const wprof *q = J.part + (size_t)blk * WMAXS + s;
            src[s].voxels += J.vox[(size_t)blk * WMAXS + s];
            for (int k = 0; k < PROF_N; k++) pr[s].sum[k] += q->sum[k], pr[s].n[k] += q->n[k];
        }
    free(J.part), free(J.vox);
    return 0;
}
/* the peak of a mean profile nearest the surface (parabolic between the half-voxel samples), voxels outward of it; *lo the profile's
   minimum, *hi the peak's value. -1: no profile or no interior peak */
static int prof_peak(const wprof *p, double *peak, double *lo, double *hi)
{
    double v[PROF_N];
    int bk = -1;
    *lo = 1e30, *hi = -1e30;
    for (int k = 0; k < PROF_N; k++) {
        if (!p->n[k]) return -1;
        v[k] = p->sum[k] / p->n[k];
        if (v[k] < *lo) *lo = v[k];
        if (v[k] > *hi) *hi = v[k];
    }
    /* the sheet's own peak: the local maximum nearest the surface (the window reaches the neighbouring wraps) */
    for (int r = 0; r <= 2 * PROF_R && bk < 0; r++)
        for (int sg = -1; sg <= 1 && bk < 0; sg += 2) {
            const int k = 2 * PROF_R + sg * r;
            if (k > 0 && k < PROF_N - 1 && v[k] >= v[k - 1] && v[k] > v[k + 1]) bk = k;
        }
    if (bk < 0) return -1;
    *hi = v[bk];
    double f = 0;
    if (bk > 0 && bk < PROF_N - 1) {
        const double a = v[bk - 1] - 2 * v[bk] + v[bk + 1];
        if (a < 0) f = 0.5 * (v[bk - 1] - v[bk + 1]) / a;
    }
    *peak = 0.5 * (bk + f - 2 * PROF_R);
    return 0;
}
/* every vertex moved by d voxels along its outward mesh normal (central differences on the grid; one-sided at holes and edges) */
static void shift_sheet(wsrc *s, const gaxis *GA, double d)
{
    const int w = s->w, h = s->h;
    float *o = malloc((size_t)w * h * 12);
    memcpy(o, s->zyx, (size_t)w * h * 12);
    for (int r = 0; r < h; r++)
        for (int c = 0; c < w; c++) {
            const size_t i = (size_t)r * w + c;
            if (!(s->q[i] > -1e29f)) continue;
            const size_t cl = c > 0 && s->q[i - 1] > -1e29f ? i - 1 : i, cr = c + 1 < w && s->q[i + 1] > -1e29f ? i + 1 : i;
            const size_t ru = r > 0 && s->q[i - w] > -1e29f ? i - w : i, rd = r + 1 < h && s->q[i + w] > -1e29f ? i + w : i;
            if (cl == cr || ru == rd) continue;
            double a[3], b[3];
            for (int k = 0; k < 3; k++) a[k] = s->zyx[3 * cr + k] - s->zyx[3 * cl + k], b[k] = s->zyx[3 * rd + k] - s->zyx[3 * ru + k];
            double nv[3] = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
            const double nl = sqrt(nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2]);
            if (!(nl > 0)) continue;
            double cy, cx;
            const float *p = s->zyx + 3 * i;
            gaxis_fn((void *)GA, p[0], &cy, &cx);
            const double sg = nv[1] * (p[1] - cy) + nv[2] * (p[2] - cx) >= 0 ? 1 : -1;
            for (int k = 0; k < 3; k++) o[3 * i + k] = (float)(p[k] + d * sg * nv[k] / nl);
        }
    free(s->zyx);
    s->zyx = o;
}
static wind_grid *rasterise(const int n[3], wsrc *src, int ns, int refs_only)
{
    wind_grid *g = wind_grid_new(n);
    if (!g) return nullptr;
    for (int pass = 0; pass < 2 - refs_only; pass++)   /* the reference sources first, then the yielding ones */
        for (int s = 0; s < ns; s++)
            if (src[s].yield == pass && src[s].lift != LIFT_NONE)
                src[s].samples = wind_grid_add(g, src[s].zyx, src[s].q, src[s].w, src[s].h, src[s].group, s, src[s].yield, &src[s].dropped);
    return g;
}
/* .wsl: one z slab of a source (ultra windslice), so a box reads only its slab. "WSL2": the head (int32 w, h, lift, float bbox[6]
   (level-0 x, y, z min then max), double qmin, qmax (the whole surface's), char kind[20]), int32 cb, nb, float bb[nb][6] (each block of
   cb columns' bbox, as bbox; min > max: no valid vertex), then the vertices column by column: float x y z (-1 invalid) [w][h], float q
   [w][h]. A box reads only the column blocks near it (wwin). "WSL1" (read only): the head, then x y z and q row by row [h][w] */
typedef struct { char magic[4]; int32_t w, h, lift; float bbox[6]; double qmin, qmax; char kind[20]; } wsl_head;
enum { WSL_CB = 16 };
typedef struct { double org[3]; int n[3], level; } wwin;   /* a padded box: the columns within 16 of its voxels are read */
static int wsl_is(const char *path) { const size_t l = strlen(path); return l > 4 && !strcmp(path + l - 4, ".wsl"); }
static int wsl_head_read(FILE *f, wsl_head *H)
{
    return fread(H, sizeof *H, 1, f) == 1 && (!memcmp(H->magic, "WSL1", 4) || !memcmp(H->magic, "WSL2", 4)) && H->w > 0 && H->h > 0 ? 0 : -1;
}
static int wsl_miss(const char *path, const double org[3], const int n[3], int level)   /* 1: the slice's bbox misses the padded box */
{
    FILE *f = fopen(path, "rb");
    wsl_head H;
    const int bad = !f || wsl_head_read(f, &H);
    if (f) fclose(f);
    if (bad) return 0;   /* read (and fail) later */
    int miss = 0;
    for (int a = 0; a < 3; a++) miss |= from_l0(H.bbox[5 - a], org[a], level) < -2 || from_l0(H.bbox[2 - a], org[a], level) > n[a] + 1;
    return miss;
}
static int wsl_near(const float bb[6], const wwin *W)   /* a column block's bbox within 16 voxels of the window (plus a voxel's rounding) */
{
    if (!(bb[0] <= bb[3])) return 0;
    for (int a = 0; a < 3; a++)
        if (from_l0(bb[5 - a], W->org[a], W->level) < -17 || from_l0(bb[2 - a], W->org[a], W->level) > W->n[a] + 16) return 0;
    return 1;
}
static int wsl_read(const char *path, wsrc *s, float **pxyz, float **pq, const wwin *W)
{
    FILE *f = fopen(path, "rb");
    wsl_head H;
    if (!f || wsl_head_read(f, &H)) { if (f) fclose(f); return -1; }
    float *xyz = nullptr, *q = nullptr;
    int ok = 0, w = H.w;
    const int h = H.h;
    if (!memcmp(H.magic, "WSL1", 4)) {
        const size_t N = (size_t)H.w * H.h;
        xyz = malloc(N * 12), q = malloc(N * 4);
        ok = xyz && q && fread(xyz, 12, N, f) == N && fread(q, 4, N, f) == N;
    } else {
        int32_t cb_nb[2];
        float *bb = nullptr;
        uint8_t *keep = nullptr;
        if (fread(cb_nb, 4, 2, f) == 2 && cb_nb[0] > 0 && cb_nb[1] == (H.w + cb_nb[0] - 1) / cb_nb[0]) {
            const int cb = cb_nb[0], nb = cb_nb[1];
            bb = malloc((size_t)nb * 24), keep = calloc((size_t)nb + 2, 1);
            if (bb && keep && fread(bb, 24, (size_t)nb, f) == (size_t)nb) {
                /* the blocks near the window and their neighbours (the crop keeps two columns of margin; the mesh normals read the next) */
                for (int b = 0; b < nb; b++)
                    if (!W || wsl_near(bb + 6 * b, W)) keep[b] = 1, keep[b + 1] |= 2, b > 0 ? keep[b - 1] |= 2 : 0;
                w = 0;
                int runs = 0;
                for (int b = 0; b < nb; b++)
                    if (keep[b]) w += (b + 1) * cb < H.w ? cb : H.w - b * cb, runs += b == 0 || !keep[b - 1];
                if (!runs) w = 1;   /* nothing near: one invalid column */
                else w += runs - 1;  /* an invalid column between runs (no quad across it) */
                const long off_xyz = (long)sizeof H + 8 + 24L * nb, off_q = off_xyz + 12L * H.w * H.h;
                xyz = malloc((size_t)w * h * 12), q = malloc((size_t)w * h * 4);
                float *tx = malloc((size_t)H.w < (size_t)cb * nb ? (size_t)cb * nb * h * 12 : (size_t)H.w * h * 12), *tq = nullptr;
                ok = xyz && q && tx;
                if (ok) tq = tx;   /* reused: q after xyz, per run */
                int k = 0;
                for (int b = 0; b < nb && ok;) {
                    if (!keep[b]) { b++; continue; }
                    int e = b;
                    while (e < nb && keep[e]) e++;
                    const int c0 = b * cb, c1 = e * cb < H.w ? e * cb : H.w, nc = c1 - c0;
                    if (k) {   /* the separator */
                        for (int r = 0; r < h; r++) {
                            const size_t o = (size_t)r * w + k;
                            xyz[3 * o] = xyz[3 * o + 1] = xyz[3 * o + 2] = -1, q[o] = -1e30f;
                        }
                        k++;
                    }
                    ok = fseek(f, off_xyz + 12L * c0 * h, SEEK_SET) == 0 && fread(tx, 12, (size_t)nc * h, f) == (size_t)nc * h;
                    for (int c = 0; c < nc && ok; c++)
                        for (int r = 0; r < h; r++) memcpy(xyz + 3 * ((size_t)r * w + k + c), tx + 3 * ((size_t)c * h + r), 12);
                    ok = ok && fseek(f, off_q + 4L * c0 * h, SEEK_SET) == 0 && fread(tq, 4, (size_t)nc * h, f) == (size_t)nc * h;
                    for (int c = 0; c < nc && ok; c++)
                        for (int r = 0; r < h; r++) q[(size_t)r * w + k + c] = tq[(size_t)c * h + r];
                    k += nc, b = e;
                }
                if (ok && !runs)
                    for (int r = 0; r < h; r++) xyz[3 * r] = xyz[3 * r + 1] = xyz[3 * r + 2] = -1, q[r] = -1e30f;
                free(tx);
            }
        }
        free(bb), free(keep);
    }
    fclose(f);
    if (!ok) { free(xyz), free(q); return -1; }
    s->w = w, s->h = h, s->lift = H.lift, s->qmin = H.qmin, s->qmax = H.qmax;
    snprintf(s->kind, sizeof s->kind, "wsl:%.15s", H.kind);
    *pxyz = xyz, *pq = q;
    return 0;
}
static int wsl_write(const char *path, const wsrc *s, const float *xyz, const float *q, int w, int h, const float bbox[6])
{
    wsl_head H = {{'W', 'S', 'L', '2'}, w, h, s->lift, {0}, s->qmin, s->qmax, {0}};
    memcpy(H.bbox, bbox, sizeof H.bbox);
    snprintf(H.kind, sizeof H.kind, "%s", s->kind);
    const int cb = WSL_CB, nb = (w + cb - 1) / cb;
    const size_t N = (size_t)w * h;
    float *bb = malloc((size_t)nb * 24), *cx = malloc(N * 12), *cq = malloc(N * 4);
    if (!bb || !cx || !cq) { free(bb), free(cx), free(cq); return -1; }
    for (int b = 0; b < nb; b++) bb[6 * b] = bb[6 * b + 1] = bb[6 * b + 2] = 1e30f, bb[6 * b + 3] = bb[6 * b + 4] = bb[6 * b + 5] = -1e30f;
    for (int c = 0; c < w; c++)
        for (int r = 0; r < h; r++) {
            const size_t i = (size_t)r * w + c, o = (size_t)c * h + r;
            memcpy(cx + 3 * o, xyz + 3 * i, 12), cq[o] = q[i];
            if (!(q[i] > -1e29f) || xyz[3 * i] < 0) continue;
            float *B = bb + 6 * (c / cb);
            for (int k = 0; k < 3; k++) {
                if (xyz[3 * i + k] < B[k]) B[k] = xyz[3 * i + k];
                if (xyz[3 * i + k] > B[3 + k]) B[3 + k] = xyz[3 * i + k];
            }
        }
    char tmp[PATH_MAX + 8];
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    int ok = f != nullptr;
    const int32_t cbnb[2] = {cb, nb};
    ok = ok && fwrite(&H, sizeof H, 1, f) == 1 && fwrite(cbnb, 4, 2, f) == 2 && fwrite(bb, 24, (size_t)nb, f) == (size_t)nb && fwrite(cx, 12, N, f) == N &&
         fwrite(cq, 4, N, f) == N;
    if (f) ok &= fclose(f) == 0;
    free(bb), free(cx), free(cq);
    return ok && !rename(tmp, path) ? 0 : -1;
}

/* a source's vertices (x, y, z level-0 voxels; -1 invalid) and q (-1e30 none), from a tifxyz dir (q.tif, or a --seeds / --assign
   record) or a .wsl slice of ultra windslice; s gets its kind, size, lift and q range. 0, or -1 with a message */
static int src_read(const char *path, int grp, const char *role, const json *sj, const json *aj, const waxis *Ax, wsrc *s, float **pxyz, float **pq,
                    const wwin *W)
{
    const waxis A = *Ax;
    memset(s, 0, sizeof *s);
    if (wsl_is(path)) {
        if (wsl_read(path, s, pxyz, pq, W)) { fprintf(stderr, "wind: cannot read %s\n", path); return -1; }
        snprintf(s->path, sizeof s->path, "%s", path), s->group = grp, s->yield = !strcmp(role, "yield");
        s->lift_chk = s->yield;   /* a yielding slice is checked on the box's reference sheets (its lift is already in q) */
        return 0;
    }
    int w = 0, h = 0, w2, h2;
    float *X = read_tif(path, "x.tif", &w, &h), *Y = read_tif(path, "y.tif", &w2, &h2), *Z = read_tif(path, "z.tif", &w2, &h2);
    if (!X || !Y || !Z) { fprintf(stderr, "wind: %s: no x/y/z.tif\n", path); return -1; }
    const size_t N = (size_t)w * h;
    float *xyz = malloc(N * 12);
    for (size_t i = 0; i < N; i++) {
        const int bad = fnan(X[i]) || fnan(Y[i]) || fnan(Z[i]) || X[i] < 0 || Y[i] < 0 || Z[i] < 0 || X[i] > 1e7f || Y[i] > 1e7f || Z[i] > 1e7f;
        xyz[3 * i] = bad ? -1.f : X[i], xyz[3 * i + 1] = bad ? -1.f : Y[i], xyz[3 * i + 2] = bad ? -1.f : Z[i];
    }
    free(X), free(Y), free(Z);
    snprintf(s->path, sizeof s->path, "%s", path), s->group = grp, s->yield = !strcmp(role, "yield"), s->w = w, s->h = h;
    float *q = read_tif(path, "q.tif", &w2, &h2);
    s->lift = 0;
    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;
    const json *sr = rec_for(sj, base), *ar = rec_for(aj, base);
    if (q) {
        snprintf(s->kind, sizeof s->kind, "tifxyz+q");
        for (size_t i = 0; i < N; i++) if (fnan(q[i]) || xyz[3 * i] < 0) q[i] = -1e30f;
    } else if (sr) {
        q = malloc(N * 4);
        snprintf(s->kind, sizeof s->kind, "tifxyz+seed");
        s->span_rec = json_num(json_get(sr, "span"), 0);
        if (q_from_seed(xyz, w, h, &A, (int)json_num(json_get(sr, "dir"), 1), json_num(json_get(sr, "q_start"), 0), q, &s->span_got)) {
            fprintf(stderr, "wind: %s: no valid vertex\n", path);
            return -1;
        }
    } else if (ar) {
        if (json_num(json_get(ar, "comp"), 0) != 0 || !s->yield) { fprintf(stderr, "wind: %s: an assign record must be component 0 of a 'yield' sheet\n", path); return -1; }
        q = malloc(N * 4);
        snprintf(s->kind, sizeof s->kind, "tifxyz+assign");
        double med, mid;
        if (q_from_assign(xyz, w, h, &A, (int)json_num(json_get(ar, "dir"), 1), (int)json_num(json_get(ar, "K"), 0), q, &med)) {
            fprintf(stderr, "wind: %s: no valid vertex\n", path);
            return -1;
        }
        if (name_mid(path, &mid)) s->lift = LIFT_TODO;   /* no wAAA-BBB name: the box's reference sheets alone */
        else {   /* the whole surface's median onto the middle of the windings its name gives; checked on the box's reference sheets */
            s->lift = 14 * (int)lround((mid - med) / 14), s->lift_chk = 1;
            for (size_t i = 0; i < N; i++) if (q[i] > -1e29f) q[i] += (float)s->lift;
        }
    } else {
        fprintf(stderr, "wind: %s has no q.tif and no record in --seeds / --assign\n", path);
        return -1;
    }
    s->qmin = 1e30, s->qmax = -1e30;
    for (size_t i = 0; i < N; i++) {
        if (!(q[i] > -1e29f)) continue;
        if (q[i] < s->qmin) s->qmin = q[i];
        if (q[i] > s->qmax) s->qmax = q[i];
    }
    *pxyz = xyz, *pq = q;
    return 0;
}

/* the multiple of 14 turns that puts an assign source (q known mod 14) on its group's reference sheets in the box: the most common
   round((q_ref - q) / 14) over its vertices on a reference voxel within 1/2 turn of it, at least 64 of them and 4/5 on that multiple.
   A source lifted by its name (lift_chk) is checked: a clear vote for another multiple leaves it out (LIFT_NONE), no clear vote keeps
   it. An unnamed one is lifted by the vote, left out without one. Returns the vertices that voted */
static long lift_mod14(const wind_grid *g, const int n[3], wsrc *s)
{
    const float *gq = wind_grid_q(g);
    const uint8_t *gg = wind_grid_group(g);
    long votes[9] = {0}, nv = 0;
    for (size_t i = 0; i < (size_t)s->w * s->h; i++) {
        if (!(s->q[i] > -1e29f)) continue;
        const long z = lrintf(s->zyx[3 * i]), y = lrintf(s->zyx[3 * i + 1]), x = lrintf(s->zyx[3 * i + 2]);
        if (z < 0 || y < 0 || x < 0 || z >= n[0] || y >= n[1] || x >= n[2]) continue;
        const size_t v = ((size_t)z * n[1] + (size_t)y) * n[2] + (size_t)x;
        if (gg[v] != s->group || !(gq[v] > -1e29f)) continue;
        const double d = gq[v] - s->q[i];
        const long j = lround(d / 14);
        if (fabs(d - 14.0 * j) >= 0.5 || j < -4 || j > 4) continue;
        votes[j + 4]++, nv++;
    }
    int bj = 0;
    for (int k = 1; k < 9; k++) if (votes[k] > votes[bj]) bj = k;
    const int clear = nv >= 64 && votes[bj] * 5 >= nv * 4;
    if (s->lift_chk) {
        if (clear && bj != 4) s->lift = LIFT_NONE;
        return nv;
    }
    if (!clear) { s->lift = LIFT_NONE; return nv; }
    s->lift = 14 * (bj - 4);
    for (size_t i = 0; i < (size_t)s->w * s->h; i++) if (s->q[i] > -1e29f) s->q[i] += (float)s->lift;
    s->qmin += s->lift, s->qmax += s->lift;
    return nv;
}

/* the skipped-layer test (wind_params skip; lead for the user 2026-12-04): along the straight segment between a sheet pair's positions
   (inner, outer; the CT anchored centres), the CT at --skip-level in half-voxel steps (trilinear), smoothed by a Gaussian of sigma one
   voxel; a run above iso of minrun samples or more that touches neither end is a CT layer the labels skip. No data (CT 0) on the way:
   not tested (kept) */
typedef struct { uint8_t *ct; int n[3], L, L1, minrun; double org[3], gorg[3], um, iso; } wskip;
static int skip_fn(void *ud, const double in[3], const double out[3])
{
    const wskip *K = ud;
    double a[3], b[3];
    for (int k = 0; k < 3; k++) {   /* grid voxels of level L -> level-0 -> voxels of the skip box */
        a[k] = from_l0(to_l0(in[k], K->gorg[k], K->L), K->org[k], K->L1), b[k] = from_l0(to_l0(out[k], K->gorg[k], K->L), K->org[k], K->L1);
    }
    return wind_ct_layer(K->ct, K->n, a, b, K->iso, K->minrun);
}

/* the q-sense summary of one fields pass: per pair kind and |cos| tenth (n, outward share), then the checkable pairs' sense */
static void sense_print(const char *when, const wind_info *I, double cut)
{
    static const char *kn[3] = {"ref-ref", "mixed", "yield-yield"};
    for (int k = 0; k < 3; k++) {
        printf("wind: q sense %sby |cos| tenth, %s pairs that keep labels (outward/n):", when, kn[k]);
        for (int b = 0; b < 10; b++) {
            const size_t n = I->sense_bins[k][b][0], o = I->sense_bins[k][b][1];
            printf(" %zu/%zu", o, n);
        }
        printf("\n");
    }
    printf("wind: q sense %s(|cos| >= %.2f): outward in %.4f of %zu checkable pairs that keep labels (%.4f of %zu before the skip and air "
           "tests), %zu not checkable\n", when, cut, I->sense_n ? (double)I->sense_out / I->sense_n : -1, I->sense_n,
           I->sense_n_all ? (double)I->sense_out_all / I->sense_n_all : -1, I->sense_n_all, I->sense_nc);
}
static int cmd_wind(int argc, char **argv)
{
    const char *ct = nullptr, *source = nullptr, *out = nullptr, *surfs = nullptr, *seeds = nullptr, *assign = nullptr, *axisp = nullptr, *box = nullptr,
               *recto = "inward", *pngp = nullptr, *anchor = "ct", *skipct = nullptr;
    int level = -1, outer = -1, pad = 64, saw = -1, skiplev = -1, into = 0, airdrop = 1;   /* user 2026-12-05: labels between sheets in air are dropped */
    /* --sense-floor: a box whose kept pairs' q sense is under it (with at least --sense-min-pairs checked pairs: the binomial standard
       error then <= 0.016) loses its winding rows; 0: off. Measured from the full build's distribution, not fixed here */
    double sense_floor = 0;
    long sense_min = 1000;
    /* --yield-floor: a yielding source whose pairs with the box's reference sheets have the outer sheet radially outward in a share under
       it (over at least --yield-min-pairs subsampled pairs: standard error <= 0.05) is left out of the box; 0: off */
    double yield_floor = 0;
    /* --sense-cos: the q-sense check's cutoff on |cos| between a pair's direction and the radial line (wind_params sense_cos); measured
       from the June-only pairs' order against |cos| over the Paris4 boxes (DESIGN 11) */
    double sense_cos = 0.5;   /* the lowest |cos| tenth where June-June and July-July pairs are >= 0.99 outward (0.9945, 0.9959; 1023 boxes) */
    int check_only = 0;
    /* --air-ratio: a source is on no papyrus when its profile's peak is under this share of the box's iso. 0.625: the valley between the
       air mode (~0.45) and the papyrus mode (~1.02) of peak / iso over 9787 source profiles of 1023 Paris4 boxes (DESIGN 11) */
    double air_ratio = 0.625;   /* --check-only 1: the q-sense check alone (no skip test, no side, nothing written; every 4th crop row) */
    long yield_min = 100;
    double skipum = 28.8;   /* lead for the user, 2026-12-04: a skipped layer is a CT run >= 28.8 um thick (6 voxels at 4.8 um) */
    double rmax = 0, iso = 0, iso_def = 0;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) goto usage;
        const char *k = argv[i], *v = argv[i + 1];
        if (!strcmp(k, "--ct")) ct = v;
        else if (!strcmp(k, "--level")) level = atoi(v);
        else if (!strcmp(k, "--source")) source = v;
        else if (!strcmp(k, "--out")) out = v;
        else if (!strcmp(k, "--surfs")) surfs = v;
        else if (!strcmp(k, "--seeds")) seeds = v;
        else if (!strcmp(k, "--assign")) assign = v;
        else if (!strcmp(k, "--axis")) axisp = v;
        else if (!strcmp(k, "--box")) box = v;
        else if (!strcmp(k, "--recto")) recto = v;
        else if (!strcmp(k, "--skip-ct")) skipct = v;
        else if (!strcmp(k, "--into")) into = !strcmp(v, "1") ? 1 : !strcmp(v, "0") ? 0 : -1;
        else if (!strcmp(k, "--skip-level")) skiplev = atoi(v);
        else if (!strcmp(k, "--skip-um")) skipum = atof(v);
        else if (!strcmp(k, "--anchor")) anchor = v;
        else if (!strcmp(k, "--iso")) iso = atof(v);
        else if (!strcmp(k, "--iso-default")) iso_def = atof(v);
        else if (!strcmp(k, "--outer-complete")) outer = !strcmp(v, "1") ? 1 : !strcmp(v, "0") ? 0 : -1;
        else if (!strcmp(k, "--pad")) pad = atoi(v);
        else if (!strcmp(k, "--rmax")) rmax = atof(v);
        else if (!strcmp(k, "--png")) pngp = v;
        else if (!strcmp(k, "--air-drop")) airdrop = !strcmp(v, "1") ? 1 : !strcmp(v, "0") ? 0 : -1;
        else if (!strcmp(k, "--sense-floor")) sense_floor = atof(v);
        else if (!strcmp(k, "--sense-min-pairs")) sense_min = atol(v);
        else if (!strcmp(k, "--yield-floor")) yield_floor = atof(v);
        else if (!strcmp(k, "--yield-min-pairs")) yield_min = atol(v);
        else if (!strcmp(k, "--sense-cos")) sense_cos = atof(v);
        else if (!strcmp(k, "--air-ratio")) air_ratio = atof(v);
        else if (!strcmp(k, "--check-only")) check_only = !strcmp(v, "1") ? 1 : !strcmp(v, "0") ? 0 : -1;
        else if (!strcmp(k, "--saw-reserved")) saw = !strcmp(v, "1") ? 1 : !strcmp(v, "0") ? 0 : -1;
        else goto usage;
    }
    long bx[6];
    if (!ct || !source || !out || !surfs || !box || !axisp || level < 0 || level > 8 || outer < 0 || saw < 0 || pad < 0 ||
        (skipct && (skiplev < 0 || skiplev > level || !(skipum > 0))) || into < 0 || airdrop < 0 || !(sense_floor >= 0 && sense_floor <= 1) ||
        sense_min < 1 || !(yield_floor >= 0 && yield_floor <= 1) || yield_min < 1 || !(sense_cos >= 0 && sense_cos <= 1) || check_only < 0 || !(air_ratio >= 0 && air_ratio <= 2) ||
        (strcmp(anchor, "ct") && strcmp(anchor, "surface")) || sscanf(box, "%ld,%ld,%ld,%ld,%ld,%ld", &bx[0], &bx[1], &bx[2], &bx[3], &bx[4], &bx[5]) != 6)
        goto usage;
    const int rec = !strcmp(recto, "inward") ? 1 : !strcmp(recto, "outward") ? -1 : !strcmp(recto, "unknown") ? 0 : 9, anc = !strcmp(anchor, "ct");
    if (rec == 9) goto usage;
    waxis A = {0};
    if (axis_load(axisp, &A)) { fprintf(stderr, "wind: cannot read the axis %s (control_points)\n", axisp); return 1; }
    zarr *zc = zarr_open(ct, nullptr, 0);
    if (!zc) { fprintf(stderr, "wind: cannot open %s\n", ct); return 1; }
    const int64_t *S0 = zarr_shape(zc), S[3] = {S0[0], S0[1], S0[2]};   /* kept: the mosaic arrays take it after the close */
    for (int a = 0; a < 3; a++)
        if (bx[a] < 0 || bx[3 + a] <= 0 || bx[a] + bx[3 + a] > S[a]) { fprintf(stderr, "wind: the box leaves %s\n", ct); return 1; }
    const double um = zarr_voxel_um(zc);
    const int m[3] = {(int)bx[3], (int)bx[4], (int)bx[5]}, n[3] = {m[0] + 2 * pad, m[1] + 2 * pad, m[2] + 2 * pad}, lo[3] = {pad, pad, pad};
    const double org[3] = {(double)(bx[0] - pad), (double)(bx[1] - pad), (double)(bx[2] - pad)};
    const size_t M = (size_t)m[0] * m[1] * m[2], NV = (size_t)n[0] * n[1] * n[2];
    printf("wind: box z %ld+%d y %ld+%d x %ld+%d of %s (level %d, %.4g um), pad %d: grid %d x %d x %d\n", bx[0], m[0], bx[1], m[1], bx[2], m[2], ct, level, um, pad, n[0],
           n[1], n[2]);
    const double T0 = wnow();
    uint8_t *ctb = malloc(NV);   /* the padded CT box */
    {
        int64_t l[3], nn[3];
        for (int a = 0; a < 3; a++) l[a] = (int64_t)org[a], nn[a] = n[a];
        if (!ctb || zarr_read(zc, l, nn, ctb)) { fprintf(stderr, "wind: cannot read the CT box\n"); return 1; }
    }
    zarr_close(zc);
    const double Tct = wnow() - T0, Tsrc0 = wnow();
    json *sj = seeds ? read_jsonl(seeds) : nullptr, *aj = assign ? read_jsonl(assign) : nullptr;
    if ((seeds && !sj) || (assign && !aj)) { fprintf(stderr, "wind: cannot read %s\n", sj ? assign : seeds); return 1; }
    gaxis GA = {&A, level, {org[0], org[1], org[2]}};
    wsrc *src = calloc(WMAXS, sizeof *src);
    int ns = 0;
    double qmax[WIND_GROUPS];
    for (int k = 0; k < WIND_GROUPS; k++) qmax[k] = -1e30;
    FILE *lf = fopen(surfs, "r");
    if (!lf) { fprintf(stderr, "wind: cannot read %s\n", surfs); return 1; }
    char line[PATH_MAX + 64];
    while (fgets(line, sizeof line, lf)) {   /* PATH [GROUP [ref|yield]] */
        char path[PATH_MAX], role[16] = "ref";
        int grp = 0;
        if (line[0] == '#' || sscanf(line, "%4095s %d %15s", path, &grp, role) < 1) continue;
        if (ns >= WMAXS || grp < 0 || grp >= WIND_GROUPS || (strcmp(role, "ref") && strcmp(role, "yield"))) {
            fprintf(stderr, "wind: too many sources, or a bad group / role (%s)\n", path);
            return 1;
        }
        char mp[PATH_MAX + 16];
        snprintf(mp, sizeof mp, "%s/meta.json", path);
        json *meta = wsl_is(path) ? nullptr : read_json(mp);
        const json *bb = json_get(meta, "bbox");
        if (bb && bb->n == 2) {   /* level-0 [[x, y, z], [x, y, z]] against the padded box */
            int miss = 0;
            for (int a = 0; a < 3; a++) {
                const double l0 = json_num(json_at(json_at(bb, 0), (size_t)(2 - a)), 0), h0 = json_num(json_at(json_at(bb, 1), (size_t)(2 - a)), 0);
                miss |= from_l0(h0, org[a], level) < -2 || from_l0(l0, org[a], level) > n[a] + 1;
            }
            if (miss) { json_free(meta); continue; }
        }
        json_free(meta);
        if (wsl_is(path) && wsl_miss(path, org, n, level)) continue;
        wsrc *s = &src[ns];
        float *xyz = nullptr, *q = nullptr;
        const wwin win = {{org[0], org[1], org[2]}, {n[0], n[1], n[2]}, level};
        if (src_read(path, grp, role, sj, aj, &A, s, &xyz, &q, &win)) return 1;
        const size_t N = (size_t)s->w * s->h;
        const int w = s->w, h = s->h;
        if (s->qmax > qmax[grp]) qmax[grp] = s->qmax;
        long inside = 0;
        for (size_t i = 0; i < N; i++) {   /* to grid voxels (z, y, x) */
            if (xyz[3 * i] < 0) { q[i] = -1e30f; continue; }
            const float x0 = xyz[3 * i], y0 = xyz[3 * i + 1], z0 = xyz[3 * i + 2];
            xyz[3 * i] = (float)from_l0(z0, org[0], level), xyz[3 * i + 1] = (float)from_l0(y0, org[1], level), xyz[3 * i + 2] = (float)from_l0(x0, org[2], level);
            inside += xyz[3 * i] > -4 && xyz[3 * i] < n[0] + 3 && xyz[3 * i + 1] > -4 && xyz[3 * i + 1] < n[1] + 3 && xyz[3 * i + 2] > -4 && xyz[3 * i + 2] < n[2] + 3;
        }
        printf("wind: source %s (%s, group %d%s): %d x %d vertices, q %.3f..%.3f", path, s->kind, grp, s->yield ? ", yields" : "", w, h, s->qmin, s->qmax);
        if (s->span_rec) printf(", span %.4f (seed record %.4f)", s->span_got, s->span_rec);
        if (s->lift_chk) printf(", lifted %+d turns", s->lift);
        printf(", %ld vertices near the grid\n", inside);
        if (!inside) { free(xyz), free(q); continue; }   /* read, but nothing of it here: not kept */
        {   /* only the vertex rows and the runs of columns near the grid (a quad is at most a few voxels across; 16 voxels of margin): a
               source crossing the box once per wrap keeps one run of columns per crossing, two columns of margin each side (the mesh
               normals read the next column), runs apart joined by one invalid column (no quad across it) */
            int r0 = h, r1 = -1;
            uint8_t *cn = calloc((size_t)w, 1);
            for (int r = 0; r < h; r++)
                for (int c = 0; c < w; c++) {
                    const size_t i = (size_t)r * w + c;
                    if (!(q[i] > -1e29f)) continue;
                    const float *v = xyz + 3 * i;
                    if (v[0] < -16 || v[1] < -16 || v[2] < -16 || v[0] > n[0] + 15 || v[1] > n[1] + 15 || v[2] > n[2] + 15) continue;
                    if (r < r0) r0 = r;
                    if (r > r1) r1 = r;
                    cn[c] = 1;
                }
            if (r1 < 0) { free(cn), free(xyz), free(q); continue; }
            r0 = r0 > 0 ? r0 - 1 : 0, r1 = r1 + 1 < h ? r1 + 1 : r1;
            /* the kept columns: within 2 of a near one */
            uint8_t *keep = calloc((size_t)w, 1);
            for (int c = 0; c < w; c++)
                if (cn[c])
                    for (int d = -2; d <= 2; d++) if (c + d >= 0 && c + d < w) keep[c + d] = 1;
            int cw = 0;
            for (int c = 0; c < w; c++) cw += keep[c];
            /* the runs, one separator column between consecutive runs */
            int nrun = 0;
            for (int c = 0; c < w; c++) nrun += keep[c] && (c == 0 || !keep[c - 1]);
            cw += nrun - 1;
            const int ch = r1 - r0 + 1;
            if (cw < w || ch < h) {
                float *nx = malloc((size_t)cw * ch * 12), *nq = malloc((size_t)cw * ch * 4);
                for (int r = 0; r < ch; r++) {
                    int k = 0;
                    for (int c = 0; c < w; c++) {
                        if (!keep[c]) continue;
                        if (k && c > 0 && !keep[c - 1]) {   /* a separator column */
                            const size_t o = (size_t)r * cw + k++;
                            nx[3 * o] = nx[3 * o + 1] = nx[3 * o + 2] = -1e30f, nq[o] = -1e30f;
                        }
                        const size_t o = (size_t)r * cw + k++, i = (size_t)(r + r0) * w + c;
                        memcpy(nx + 3 * o, xyz + 3 * i, 12), nq[o] = q[i];
                    }
                }
                free(xyz), free(q);
                xyz = nx, q = nq;
                s->w = cw, s->h = ch;
            }
            free(cn), free(keep);
        }
        s->zyx = xyz, s->q = q;
        ns++;
    }
    fclose(lf);
    const double Tsrc = wnow() - Tsrc0, Tlift0 = wnow();
    if (!ns) { fprintf(stderr, "wind: no source reaches the box\n"); return 1; }
    /* pass 1 starts with the reference sheets alone: the yielding sources' multiple of 14 is checked on them, then they are added */
    wind_grid *g = rasterise(n, src, ns, 1);
    if (!g) { fprintf(stderr, "wind: out of memory\n"); return 1; }
    {
        int todo = 0;
        for (int s = 0; s < ns; s++) todo |= src[s].lift == LIFT_TODO || src[s].lift_chk;
        if (todo) {
            const wind_grid *g0 = g;
            for (int s = 0; s < ns; s++) {
                if (src[s].lift != LIFT_TODO && !src[s].lift_chk) continue;
                const int named = src[s].lift_chk, before = src[s].lift;
                const long nv = lift_mod14(g0, n, &src[s]);
                if (named && src[s].lift == LIFT_NONE)
                    printf("wind: source %d: lifted %+d turns by its name, but its %ld vertices on the reference sheets vote another multiple of 14: left out\n", s, before, nv);
                else if (named) printf("wind: source %d: lifted %+d turns by its name (%ld vertices on the reference sheets, none against it)\n", s, before, nv);
                else if (src[s].lift == LIFT_NONE) printf("wind: source %d: %ld vertices on its group's reference sheets, no clear multiple of 14 turns: left out\n", s, nv);
                else printf("wind: source %d: lifted by %+d turns (%ld vertices on its group's reference sheets)\n", s, src[s].lift, nv);
            }
        }
        for (int k = 0; k < WIND_GROUPS; k++) qmax[k] = -1e30;
        for (int s = 0; s < ns; s++) if (src[s].lift != LIFT_NONE && src[s].qmax > qmax[src[s].group]) qmax[src[s].group] = src[s].qmax;
    }
    const double Tlift = wnow() - Tlift0, Tr1s = wnow();
    /* pass 1: the surfaces as published (the yielding ones now); the CT profile per source; the iso of the CT (middle of the pooled
       profile's extremes) */
    for (int s = 0; s < ns; s++)
        if (src[s].yield && src[s].lift != LIFT_NONE)
            src[s].samples = wind_grid_add(g, src[s].zyx, src[s].q, src[s].w, src[s].h, src[s].group, s, 1, &src[s].dropped);
    static wprof pr[WMAXS];
    if (profiles(g, ctb, n, pad, m, &GA, pr, src)) { fprintf(stderr, "wind: out of memory\n"); return 1; }
    double peak0[WMAXS] = {0}, phi0[WMAXS], plo0[WMAXS];
    int hasp[WMAXS] = {0};
    wprof pool = {0};
    for (int s = 0; s < ns; s++) {
        if (prof_peak(&pr[s], &peak0[s], &plo0[s], &phi0[s])) { peak0[s] = 0; continue; }
        hasp[s] = 1;
        for (int k = 0; k < PROF_N; k++) pool.sum[k] += pr[s].sum[k], pool.n[k] += pr[s].n[k];
        printf("wind: source %d: %zu sheet voxels in the box; mean CT profile along the outward normal peaks at %+.2f voxels (%.1f; min %.1f)\n", s, src[s].voxels,
               peak0[s], phi0[s], plo0[s]);
    }
    /* the iso: the middle of the pooled profile of the sources on papyrus (their peak at or above the middle of all sources' pooled
       profile); a source whose peak stays below the iso lies on no papyrus here (a fit strip through air): it is not moved */
    double ppk, plo, phi_;
    double iso_m = -1;
    if (prof_peak(&pool, &ppk, &plo, &phi_)) {   /* no sheet voxel of the crop has CT on its profile (sheets through no-data regions) */
        if (!(iso > 0) && !(iso_def > 0)) { fprintf(stderr, "wind: no sheet voxel with a CT profile in the box (--iso-default V builds it anyway)\n"); return 1; }
        if (!(iso > 0)) iso = iso_def;
        printf("wind: no sheet voxel with a CT profile in the box: no source moved, iso %.1f (given)\n", iso);
    } else {
        const double iso0 = 0.5 * (plo + phi_);
        wprof pp = {0};
        int npap = 0;
        for (int s = 0; s < ns; s++)
            if (hasp[s] && phi0[s] >= iso0) {
                npap++;
                for (int k = 0; k < PROF_N; k++) pp.sum[k] += pr[s].sum[k], pp.n[k] += pr[s].n[k];
            }
        if (npap && !prof_peak(&pp, &ppk, &plo, &phi_)) iso_m = 0.5 * (plo + phi_);
        else iso_m = iso0;
        if (!(iso > 0)) iso = iso_m;
        printf("wind: CT iso %.1f (%s; the papyrus sources' pooled profile's middle is %.1f, all sources' %.1f)\n", iso, iso == iso_m ? "measured" : "given", iso_m,
               iso0);
    }
    for (int s = 0; s < ns; s++)
        if (hasp[s] && phi0[s] < air_ratio * iso) {
            printf("wind: source %d: its profile's peak %.1f is under %.3f of the iso: on no papyrus here, not moved\n", s, phi0[s], air_ratio);
            src[s].air = 1;
        }
    const double Tr1 = wnow() - Tr1s, Tr2s = wnow();
    /* pass 2 (anchor ct): each source moved along its outward normal by its measured offset, so phase 0 is the CT sheet centre */
    double resid[WMAXS] = {0};
    if (anc) {
        wind_grid_free(g);
        for (int s = 0; s < ns; s++) if (src[s].voxels && !src[s].air) src[s].shift = peak0[s], shift_sheet(&src[s], &GA, peak0[s]);
        g = rasterise(n, src, ns, 0);
        if (!g) { fprintf(stderr, "wind: out of memory\n"); return 1; }
        if (profiles(g, ctb, n, pad, m, &GA, pr, src)) { fprintf(stderr, "wind: out of memory\n"); return 1; }
        for (int s = 0; s < ns; s++) {
            double lo_, hi_;
            if (!prof_peak(&pr[s], &resid[s], &lo_, &hi_)) printf("wind: source %d moved %+.2f voxels: its profile now peaks at %+.2f\n", s, src[s].shift, resid[s]);
        }
    }
    const double Tr2 = wnow() - Tr2s;
    wind_params P = {.rmax = rmax, .outer_complete = outer, .qmax = qmax, .axis = gaxis_fn, .axis_ud = &GA};
    uint8_t airv[255] = {0};
    int nair = 0;
    if (airdrop) {   /* lead for the user, 2026-12-05 (a switch): pairs with a sheet on no papyrus (src air) lose their winding labels */
        for (int s = 0; s < ns && s < 255; s++) airv[s] = (uint8_t)src[s].air, nair += src[s].air;
        P.air = airv;
    }
    double Tsk = wnow();
    wskip SK = {0};
    P.sense_cos = sense_cos, P.row_step = check_only ? 4 : 1;
    if (check_only) skipct = nullptr;
    if (skipct) {   /* the CT layer count between sheet pairs, on the padded box at --skip-level */
        zarr *zs = zarr_open(skipct, nullptr, 0);
        if (!zs) { fprintf(stderr, "wind: cannot open %s\n", skipct); return 1; }
        const int f = 1 << (level - skiplev);
        int64_t l[3], nn[3];
        const int64_t *S2 = zarr_shape(zs);
        for (int a = 0; a < 3; a++) {
            l[a] = (int64_t)org[a] * f, nn[a] = (int64_t)n[a] * f;
            if (l[a] < 0) l[a] = 0;
            if (l[a] + nn[a] > S2[a]) nn[a] = S2[a] - l[a];
            SK.n[a] = (int)nn[a], SK.org[a] = (double)l[a];
        }
        SK.ct = malloc((size_t)SK.n[0] * SK.n[1] * SK.n[2]);
        if (!SK.ct || zarr_read(zs, l, nn, SK.ct)) { fprintf(stderr, "wind: cannot read the --skip-ct box\n"); return 1; }
        SK.um = zarr_voxel_um(zs);
        zarr_close(zs);
        SK.L = level, SK.L1 = skiplev, SK.iso = iso, SK.minrun = (int)ceil(2 * skipum / SK.um - 1e-9);
        for (int a = 0; a < 3; a++) SK.gorg[a] = org[a];
        P.skip = skip_fn, P.skip_ud = &SK;
        printf("wind: skip test on %s (level %d, %.4g um, box %d x %d x %d): a gap with a CT run >= %.4g um (%d half-voxel samples) above iso %.1f "
               "inside it loses its winding labels\n", skipct, skiplev, SK.um, SK.n[0], SK.n[1], SK.n[2], skipum, SK.minrun, iso);
    }
    uint8_t *buf = malloc(7 * M);
    if (!buf) { fprintf(stderr, "wind: out of memory\n"); return 1; }
    wind_out o = {buf, buf + M, buf + 2 * M, buf + 3 * M, buf + 4 * M, buf + 5 * M, buf + 6 * M};
    wind_info inf;
    Tsk = wnow() - Tsk;
    _Atomic size_t mix[2 * 255];
    for (int k = 0; k < 2 * 255; k++) atomic_init(&mix[k], 0);
    P.mix = mix;
    if (wind_fields(g, &P, lo, m, &o, &inf)) { fprintf(stderr, "wind: out of memory\n"); return 1; }
    sense_print("", &inf, sense_cos);
    {   /* the yielding sources against the reference sheets (the q sense of their mixed pairs); --yield-floor leaves out the reversed ones */
        int nd = 0;
        for (int s = 0; s < ns && s < 255; s++) {
            if (!src[s].yield) continue;
            src[s].mixn = (long)atomic_load(&mix[s]), src[s].mixs = src[s].mixn ? (double)atomic_load(&mix[255 + s]) / src[s].mixn : -1;
            if (!src[s].mixn) continue;
            const int drop = yield_floor > 0 && src[s].mixn >= yield_min && src[s].mixs < yield_floor && src[s].lift != LIFT_NONE;
            printf("wind: source %d (yields): %ld pairs with the reference sheets, outer sheet radially outward in %.4f%s\n", s, src[s].mixn, src[s].mixs,
                   drop ? ": under the yield floor, left out" : "");
            if (drop) src[s].ydrop = 1, src[s].lift = LIFT_NONE, nd++;
        }
        if (nd) {   /* the fields again without them */
            wind_grid_free(g);
            g = rasterise(n, src, ns, 0);
            if (!g) { fprintf(stderr, "wind: out of memory\n"); return 1; }
            P.mix = nullptr;
            if (wind_fields(g, &P, lo, m, &o, &inf)) { fprintf(stderr, "wind: out of memory\n"); return 1; }
            sense_print("after the yield floor ", &inf, sense_cos);
        }
    }
    if (check_only) { printf("wind: check only: nothing written\n"); return 0; }
    const double Tside0 = wnow();
    /* row 6: depth from the recto face through every papyrus voxel */
    double reach[WIND_GROUPS];
    for (int k = 0; k < WIND_GROUPS; k++) reach[k] = inf.s_med[k] / 2;
    const size_t nside = wind_side_depth(g, ctb, lo, m, iso, reach, rec, gaxis_fn, &GA, o.side);
    const double Tside = wnow() - Tside0;
    /* CT 0 (no data): no envelope and no side label there; the winding rows keep theirs (user, 2026-12-04); the reserved range */
    uint8_t *ctc = malloc(M);
    for (int z = 0; z < m[0]; z++)
        for (int y = 0; y < m[1]; y++) memcpy(ctc + ((size_t)z * m[1] + y) * m[2], ctb + ((size_t)(z + pad) * n[1] + (y + pad)) * n[2] + pad, (size_t)m[2]);
    size_t pap = 0, env1 = 0, env0 = 0;
    for (size_t i = 0; i < M; i++) {
        if (o.side[i] != WIND_UNK) o.known[i] |= WK_SIDE;
        if (!ctc[i]) o.env[i] = WIND_UNK, o.known[i] &= (uint8_t)~WK_ENV, o.side[i] = WIND_UNK, o.known[i] &= (uint8_t)~WK_SIDE;
        pap += ctc[i] >= iso, env1 += o.env[i] == 1, env0 += o.env[i] == 0;
    }
    const double b0[6] = {(double)(bx[0] << level), (double)((bx[0] + m[0]) << level), (double)(bx[1] << level), (double)((bx[1] + m[1]) << level),
                          (double)(bx[2] << level), (double)((bx[2] + m[2]) << level)};
    char why[512] = "";
    const int hit = data_reserved_hit(source, b0, why, sizeof why);
    long zres = -1;
    if (hit) {   /* the first level plane that reaches the reserved range */
        long a = bx[0], b = bx[0] + m[0];
        char w2[512];
        double bb[6];
        memcpy(bb, b0, sizeof bb);
        bb[1] = (double)((a + 1) << level);
        if (data_reserved_hit(source, bb, w2, sizeof w2)) zres = a;
        else {
            while (b - a > 1) {
                const long mid = (a + b) / 2;
                bb[1] = (double)(mid << level);
                if (data_reserved_hit(source, bb, w2, sizeof w2)) b = mid;
                else a = mid;
            }
            zres = b - 1;
        }
    }
    wind_known_bits(o.known, ctc, m, bx[0], zres);
    size_t ct0 = 0, ct0k = 0, resv = 0;
    for (size_t i = 0; i < M; i++) ct0 += !ctc[i], ct0k += !ctc[i] && (o.known[i] & WK_PHASE), resv += (o.known[i] & WK_RES) != 0;
    const double sense = inf.sense_n ? (double)inf.sense_out / inf.sense_n : -1, sense_all = inf.sense_n_all ? (double)inf.sense_out_all / inf.sense_n_all : -1;
    size_t sense_drop = 0;
    const int sdrop = sense_floor > 0 && (long)inf.sense_n >= sense_min && sense < sense_floor;
    if (sdrop) {   /* the box's sheet order disagrees with the axis: no phase / mod 4 / density anywhere in it */
        for (size_t i = 0; i < M; i++) {
            if (o.known[i] & WK_PHASE && !(o.known[i] & WK_SHEET)) sense_drop++;
            o.phase[i] = WIND_UNK, o.mod4[i] = WIND_UNK, o.comp[i] = WIND_UNK, o.dens[i] = 0, o.known[i] &= (uint8_t)~(WK_PHASE | WK_MOD4 | WK_DENS);
        }
    }
    printf("wind: crop %zu voxels: sheet %zu (conflict %zu), bracketed %zu; known phase %.4f dens %.4f; side %zu of %zu papyrus voxels (%.4f); env1 %.4f env0 %.4f\n", M,
           inf.sheet, inf.conflict, inf.bracketed, (double)inf.phase / M, (double)inf.dens / M, nside, pap, pap ? (double)nside / pap : 0, (double)env1 / M,
           (double)env0 / M);
    printf("wind: not bracketed: no sheet %zu, edge %zu, beyond reach %zu, same wrap %zu, skipped wrap %zu, odd step %zu, other group %zu, conflict %zu, "
           "off a sheet's edge %zu\n", inf.no_site, inf.edge, inf.far, inf.same_wrap, inf.skipped_wrap, inf.odd_step, inf.other_group, inf.conflict_hit,
           inf.off_edge);
    if (skipct) printf("wind: skip tests run: %zu per sheet voxel and side, %zu per voxel\n", inf.skip_calls_memo, inf.skip_calls_vox);
    if (skipct) printf("wind: skipped CT layers: %zu voxels between a sheet pair lose their winding labels (%.4f of the pair voxels; kept %.4f)\n", inf.skip_ct,
                       inf.skip_ct + inf.bracketed ? (double)inf.skip_ct / (inf.skip_ct + inf.bracketed) : 0,
                       inf.skip_ct + inf.bracketed ? (double)inf.bracketed / (inf.skip_ct + inf.bracketed) : 0);
    if (airdrop) printf("wind: sheets on no papyrus (%d sources): %zu voxels between a sheet pair and %zu sheet voxels lose their winding labels\n", nair, inf.air,
                        inf.air_sheet);
    printf("wind: q sense: outer sheet radially outward in %.4f of %zu checked pairs that keep labels (%.4f of %zu pairs before the skip and air tests)\n", sense,
           inf.sense_n, sense_all, inf.sense_n_all);
    if (sdrop) printf("wind: q sense %.4f under the floor %.4f: the box's winding rows dropped (%zu pair voxels)\n", sense, sense_floor, sense_drop);
    printf("wind: CT 0 voxels %zu (%.4f of the crop), of them phase-labelled %zu; reserved: %s%s (voxels %zu)\n", ct0, (double)ct0 / M, ct0k, hit ? "HIT, " : "none",
           hit ? why : "", resv);
    for (int k = 0; k < WIND_GROUPS; k++) if (inf.s_med[k] > 0) printf("wind: group %d median spacing %.2f voxels (%.1f um)\n", k, inf.s_med[k], inf.s_med[k] * um);
    char *srcj = malloc(400000);
    size_t sl = (size_t)snprintf(srcj, 400000, "[");
    for (int s = 0; s < ns; s++) {
        char ep[PATH_MAX * 2];
        jesc(ep, sizeof ep, src[s].path);
        if (src[s].yield || src[s].dropped) printf("wind: source %d: %ld samples in the grid, %ld dropped on the reference (another wrap)\n", s, src[s].samples, src[s].dropped);
        sl += (size_t)snprintf(srcj + sl, 400000 - sl,
                               "%s{\"path\":\"%s\",\"kind\":\"%s\",\"group\":%d,\"role\":\"%s\",\"q_min\":%.4f,\"q_max\":%.4f,\"lift_turns\":%d,\"samples_in_grid\":%ld,"
                               "\"dropped\":%ld,\"sheet_voxels_in_box\":%zu,\"span_rebuilt\":%.4f,\"span_seed\":%.4f,\"profile_peak_published\":%.3f,"
                               "\"shift_outward\":%.3f,\"profile_peak_after\":%.3f,\"on_papyrus\":%d,\"yield_pairs\":%ld,\"yield_sense\":%.4f,\"yield_dropped\":%d}",
                               s ? "," : "", ep, src[s].kind, src[s].group, src[s].yield ? "yield" : "ref", src[s].qmin, src[s].qmax, src[s].lift == LIFT_NONE ? -999 : src[s].lift == LIFT_TODO ? 0 : src[s].lift, src[s].samples,
                               src[s].dropped, src[s].voxels, src[s].span_got, src[s].span_rec, peak0[s], src[s].shift, resid[s], !src[s].air, src[s].mixn, src[s].mixs, src[s].ydrop);
        if (sl > 400000 - 6000) break;
    }
    snprintf(srcj + sl, 400000 - sl, "]");
    const double Tw = wnow();
    /* the group: arrays first, attributes last. --into 1: the box goes into the mosaic group's whole-level arrays at its place, and its
       attributes become a line of GROUP/boxes.jsonl (ultra windmerge writes the group's own) */
    char p[PATH_MAX + 64];
    snprintf(p, sizeof p, "%s/.zattrs", out);
    if (!into) unlink(p);
    if ((!into || access(p, F_OK)) && zarr_group_create(out, 0, "{}")) return 1;
    if (!into) {
        char rp[PATH_MAX];
        struct stat st;
        snprintf(p, sizeof p, "%s/ct", out);
        if (!lstat(p, &st)) unlink(p);
        if (!realpath(ct, rp) || symlink(rp, p)) { fprintf(stderr, "wind: cannot link %s\n", p); return 1; }
    }
    const char *names[7] = {"wphase", "wmod4", "wcomp", "wdens", "wside", "wenv", "wknown"};
    const uint8_t *arrs[7] = {o.phase, o.mod4, o.comp, o.dens, o.side, o.env, o.known};
    const int64_t sh[3] = {m[0], m[1], m[2]}, z0[3] = {0, 0, 0}, bo[3] = {bx[0], bx[1], bx[2]};
    const int ch[3] = {128, 128, 128};
    for (int k = 0; k < 7; k++) {
        snprintf(p, sizeof p, "%s/%s", out, names[k]);
        char zp[PATH_MAX + 80];
        snprintf(zp, sizeof zp, "%s/.zarray", p);
        zarr *za = into && !access(zp, F_OK) ? zarr_open(p, nullptr, 0) : zarr_create(p, 0, into ? S : sh, ch, 1, um, nullptr);
        if (!za || zarr_write(za, into ? bo : z0, sh, arrs[k])) { fprintf(stderr, "wind: cannot write %s\n", p); return 1; }
        zarr_close(za);
    }
    char es[4096], ea[4096], ew[600], ecmd[8192], eskip[4096];
    jesc(es, sizeof es, source), jesc(ea, sizeof ea, axisp), jesc(ew, sizeof ew, why), jesc(eskip, sizeof eskip, skipct ? skipct : "");
    size_t cl = 0;
    ecmd[0] = 0;
    for (int i = 0; i < argc && cl + 2 < sizeof ecmd; i++) {
        char t[4096];
        jesc(t, sizeof t, argv[i]);
        cl += (size_t)snprintf(ecmd + cl, sizeof ecmd - cl, "%s%s", i ? " " : "", t);
    }
    const int sawr = saw || hit;
    const size_t AL = 400000 + 20000;
    char *attrs = malloc(AL);
    snprintf(attrs, AL,
             "{\"saw_reserved\":%d,\"source_url\":\"%s\",\"voxel_size_um\":%.6g,\"level\":%d,\"ct_origin\":[%ld,%ld,%ld],"
             "\"box_level0\":[[%.0f,%.0f],[%.0f,%.0f],[%.0f,%.0f]],\"targets\":\"wind\",\"reserved\":{\"hit\":%d,\"why\":\"%s\",\"z_level\":%ld,\"voxels\":%zu},"
             "\"wind\":{\"version\":2,\"codes\":{\"wphase\":\"round(252 t) mod 252, t = 0 on a sheet (its CT centre with anchor ct), 255 unknown\","
             "\"wmod4\":\"round(63 W) mod 252 (W mod 4), 255 unknown\",\"wcomp\":\"gauge group, 255 none\","
             "\"wdens\":\"round(32 log2 s), s in voxels of this level, 0 unknown\","
             "\"wside\":\"round(254 t), t = d_recto / (d_recto + d_verso) through the papyrus sheet (CT >= iso), 255 unknown\","
             "\"wenv\":\"1 inside, 0 outside the outermost labelled wrap (outer_complete), 255 unknown (also at CT 0)\","
             "\"wknown\":\"1 phase 2 mod4 4 dens 8 side 16 env 32 CT0 64 reserved 128 sheet\"},"
             "\"recto\":\"%s\",\"anchor\":\"%s\",\"iso\":%.2f,\"outer_complete\":%d,\"axis\":\"%s\",\"pad\":%d,\"rmax\":%.6g,\"q_sense_outward\":%.4f,"
             "\"q_sense_pairs\":%zu,\"q_sense_all\":%.4f,\"q_sense_all_pairs\":%zu,\"air_drop\":%d,\"sense_floor\":%.4f,\"sense_min_pairs\":%ld,\"yield_floor\":%.4f,\"yield_min_pairs\":%ld,\"counts\":{\"voxels\":%zu,\"sheet\":%zu,\"conflict\":%zu,\"bracketed\":%zu,\"phase\":%zu,\"papyrus\":%zu,\"side\":%zu,"
             "\"env1\":%zu,\"env0\":%zu,\"ct0\":%zu,\"ct0_phase\":%zu,\"no_sheet\":%zu,\"edge\":%zu,\"beyond_reach\":%zu,\"same_wrap\":%zu,\"skipped_wrap\":%zu,"
             "\"odd_step\":%zu,\"other_group\":%zu,\"conflict_hit\":%zu,\"off_edge\":%zu,\"skip_ct\":%zu,\"air\":%zu,\"air_sheet\":%zu,\"sense_drop\":%zu},\"skip\":{\"ct\":\"%s\",\"level\":%d,\"um\":%.4g},\"sources\":%s},\"git\":\"%s\",\"command\":\"%s\",\"complete\":true}",
             sawr, es, um, level, bx[0], bx[1], bx[2], b0[0], b0[1], b0[2], b0[3], b0[4], b0[5], hit, ew, zres, resv, recto, anchor, iso, outer, ea, pad, rmax,
             sense, inf.sense_n, sense_all, inf.sense_n_all, airdrop, sense_floor, sense_min, yield_floor, yield_min, M, inf.sheet, inf.conflict, inf.bracketed, inf.phase, pap, nside, env1, env0, ct0, ct0k, inf.no_site, inf.edge, inf.far,
             inf.same_wrap, inf.skipped_wrap, inf.odd_step, inf.other_group, inf.conflict_hit, inf.off_edge, inf.skip_ct, inf.air, inf.air_sheet, sense_drop, eskip, skipct ? skiplev : -1, skipct ? skipum : 0.0,
             srcj, mon_git(), ecmd);
    if (into) {   /* one line per box, appended in one write */
        snprintf(p, sizeof p, "%s/boxes.jsonl", out);
        const int fd = open(p, O_WRONLY | O_CREAT | O_APPEND, 0644);
        const size_t al = strlen(attrs);
        attrs[al] = '\n';
        const int ok = fd >= 0 && write(fd, attrs, al + 1) == (ssize_t)(al + 1);
        attrs[al] = 0;
        if (fd >= 0) close(fd);
        if (!ok) { fprintf(stderr, "wind: cannot append to %s\n", p); return 1; }
        printf("wind: box written into %s (saw_reserved %d)\n", out, sawr);
    } else {
        if (zarr_group_create(out, 0, attrs)) return 1;
        printf("wind: wrote %s (saw_reserved %d)\n", out, sawr);
    }
    printf("wind: time %.2f s: CT box %.2f, sources %.2f, lift check %.2f, rasterise + profiles %.2f + %.2f, level-1 CT %.2f, EDT %.2f, rays %.2f, envelope %.2f, side %.2f, write %.2f\n", wnow() - T0, Tct, Tsrc, Tlift, Tr1, Tr2, Tsk, inf.t_edt, inf.t_rays, inf.t_env, Tside, wnow() - Tw);
    if (pngp) {   /* the middle z plane: CT | phase | W mod 4 | spacing | side | known bits, gray panels; then CT with the sheets | CT, twice the size */
        const int W = 6 * m[2], H = m[1], zm = m[0] / 2;
        uint8_t *im = malloc((size_t)W * H);
        for (int y = 0; y < H; y++)
            for (int x = 0; x < m[2]; x++) {
                const size_t i = ((size_t)zm * m[1] + y) * m[2] + x;
                const uint8_t v[6] = {ctc[i], o.phase[i] < WIND_PERIOD ? (uint8_t)(o.phase[i] + 2) : 0, o.mod4[i] < WIND_PERIOD ? (uint8_t)(o.mod4[i] + 2) : 0,
                                      o.dens[i], o.side[i] < WIND_UNK ? (uint8_t)(o.side[i] + 1) : 0, o.known[i]};
                for (int k = 0; k < 6; k++) im[(size_t)y * W + k * m[2] + x] = v[k];
            }
        if (!png_write_gray(pngp, im, W, H)) printf("wind: %s: z plane %d of the box: CT | phase | W mod 4 | spacing | side depth | known bits\n", pngp, zm);
        free(im);
        const int W2 = 4 * m[2], H2 = 2 * m[1];
        im = malloc((size_t)W2 * H2);
        for (int y = 0; y < H2; y++)
            for (int x = 0; x < 2 * m[2]; x++) {
                const size_t i = ((size_t)zm * m[1] + y / 2) * m[2] + x / 2;
                im[(size_t)y * W2 + x] = (o.known[i] & WK_SHEET) ? 255 : ctc[i];
                im[(size_t)y * W2 + 2 * m[2] + x] = ctc[i];
            }
        char p2[PATH_MAX + 16];
        snprintf(p2, sizeof p2, "%s.sheets.png", pngp);
        if (!png_write_gray(p2, im, W2, H2)) printf("wind: %s: the same plane, CT with the sheets (white) | CT\n", p2);
        free(im);
    }
    for (int s = 0; s < ns; s++) free(src[s].zyx), free(src[s].q);
    free(attrs), free(srcj), free(buf), free(ctc), free(ctb), free(src), free(SK.ct), wind_grid_free(g);
    json_free(sj), json_free(aj);
    return 0;
usage:
    fprintf(stderr,
            "usage: ultra wind --ct ARRAY --level L --source URL --box Z0,Y0,X0,NZ,NY,NX --surfs LIST --axis AXIS.json --out GROUP.zarr\n"
            "       --outer-complete 0|1 --saw-reserved 0|1 [--recto inward|outward|unknown] [--anchor ct|surface] [--iso V | --iso-default V] [--seeds SEEDS.jsonl]\n"
            "       [--assign ASSIGN.jsonl] [--skip-ct ARRAY --skip-level L1 [--skip-um 28.8]] [--into 0|1] [--pad P] [--rmax R] [--png FILE]\n"
            "       [--air-drop 0|1] [--air-ratio R] [--sense-floor F [--sense-min-pairs N]] [--yield-floor F [--yield-min-pairs N]]\n"
            "       [--sense-cos C] [--check-only 1]\n"
            "  ARRAY: the scan's CT at level L (whole level; linked as the group's ct, the box at ct_origin). --box: in voxels of level L.\n"
            "  LIST: lines 'TIFXYZ_DIR [GROUP [ref|yield]]': GROUP 0..253 (sheets numbered together); a 'yield' sheet gives way to the group's 'ref'\n"
            "  sheets (ufsm qB: a later generation in the first's gauge). Each dir has x/y/z.tif (level-0 voxels) and q.tif, or a record in --seeds\n"
            "  (ufsm seed.jsonl: q_start, dir) or --assign (ufsm assign.jsonl: K mod 14, dir; 'yield' sheets; lifted by the multiple of 14 that puts\n"
            "  the surface's median q in its name's wAAA-BBB, checked on the box's reference sheets; unnamed: from them alone).\n"
            "  AXIS: the umbilicus (control_points, level-0 voxels). --anchor ct (default): each source is moved along its outward normal by its measured\n"
            "  CT-profile peak, so phase 0 is the sheet centre; surface: as published. --iso: the papyrus level (default: measured, the middle of the\n"
            "  sheets' mean CT profile; --iso-default: only where the box has no sheet on CT, e.g. a neighbouring box's measured iso). --recto: which way the recto face looks (row 6, the depth from it; default inward, the user's\n"
            "  rule for every scroll; unknown: none). --skip-ct: the scan's CT at level L1 <= L: a sheet pair whose gap holds a CT layer\n"
            "  >= --skip-um thick loses its winding labels (phase, mod 4, density). --outer-complete 1: the\n"
            "  outermost labelled wrap bounds the scroll (envelope 0 outside it). --saw-reserved: the sources saw reserved data (OR-ed with the box's\n"
            "  own overlap, which is recorded, not refused). --pad: grid margin in voxels (default 64). --rmax: ray reach (default: the grid).\n"
            "  --png FILE: the box's middle z plane as gray panels. --into 1: GROUP is a mosaic of the whole level (arrays of the CT's shape, the\n"
            "  box at its place, its attributes a line of GROUP/boxes.jsonl; ultra windmerge finishes the group).\n"
            "  --air-drop 1 (default; anchor ct): a source whose CT-profile peak stays under the iso lies on no papyrus in the box; its sheet voxels and\n"
            "  every gap with it on either side lose their winding labels (user 2026-12-05; 0: kept as published; such a source is never moved).\n"
            "  --sense-floor F: when the box's kept pairs have the outer sheet radially outward in a share under F (over at least N checked\n"
            "  pairs, default 1000), the box loses its winding rows (default 0: off). --yield-floor F: a yielding source whose pairs with\n"
            "  the reference sheets have the outer sheet radially outward in a share under F (over at least N subsampled pairs, default 100)\n"
            "  is left out of the box (a July sheet in another turn's gauge than June's here; default 0: off). --air-ratio: a source is on\n"
            "  no papyrus when its CT-profile peak is under R x the iso (default 0.625, measured). --sense-cos: the q-sense check counts a\n"
            "  pair only when its direction and the radial line have |cos| >= C (default 0.5, measured; others not checkable).\n"
            "  --check-only 1: the q-sense check alone (no skip test, no side, nothing written).\n");
    return 2;
}
ULTRA_CMD(wind, cmd_wind, "winding / side / envelope labels from published surfaces on a CT box: wind --ct ARRAY --level L --source URL --box ... --surfs LIST --axis AXIS --out GROUP");

/* ultra windslice: each source's q computed once over the whole surface (seeds / assign / q.tif, the name lift) and cut into z slabs
   of one box height, so the boxes of a full build (ultra wind --surfs DIR/sKKKK/list.txt) read only their slab: DIR/sKKKK/NNN.wsl per
   source reaching it, DIR/sKKKK/list.txt (PATH GROUP ROLE), DIR/sKKKK/tiles.txt (the level-L box origins z y x of the slab's boxes
   holding vertices, and their vertex count) */
static int cmd_wind_slice(int argc, char **argv)
{
    const char *surfs = nullptr, *seeds = nullptr, *assign = nullptr, *axisp = nullptr, *out = nullptr;
    int level = -1, tile = 256, pad = 64;
    long z0 = -1, z1 = -1;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) goto usage;
        const char *k = argv[i], *v = argv[i + 1];
        if (!strcmp(k, "--surfs")) surfs = v;
        else if (!strcmp(k, "--seeds")) seeds = v;
        else if (!strcmp(k, "--assign")) assign = v;
        else if (!strcmp(k, "--axis")) axisp = v;
        else if (!strcmp(k, "--out")) out = v;
        else if (!strcmp(k, "--level")) level = atoi(v);
        else if (!strcmp(k, "--tile")) tile = atoi(v);
        else if (!strcmp(k, "--pad")) pad = atoi(v);
        else if (!strcmp(k, "--z0")) z0 = atol(v);
        else if (!strcmp(k, "--z1")) z1 = atol(v);
        else goto usage;
    }
    if (!surfs || !axisp || !out || level < 0 || level > 8 || tile < 16 || pad < 0 || z0 < 0 || z1 <= z0) goto usage;
    waxis A = {0};
    if (axis_load(axisp, &A)) { fprintf(stderr, "windslice: cannot read the axis %s\n", axisp); return 1; }
    json *sj = seeds ? read_jsonl(seeds) : nullptr, *aj = assign ? read_jsonl(assign) : nullptr;
    if ((seeds && !sj) || (assign && !aj)) { fprintf(stderr, "windslice: cannot read %s\n", sj ? assign : seeds); return 1; }
    const long nsl = (z1 - z0 + tile - 1) / tile, sc = 1L << level;
    enum { TMAX = 256 };
    char **lists = calloc((size_t)nsl, sizeof *lists);
    size_t *llen = calloc((size_t)nsl, sizeof *llen);
    long *occ = calloc((size_t)nsl * TMAX * TMAX, sizeof *occ);
    if (!lists || !llen || !occ || (mkdir(out, 0755) && errno != EEXIST)) { fprintf(stderr, "windslice: cannot make %s\n", out); return 1; }
    FILE *lf = fopen(surfs, "r");
    if (!lf) { fprintf(stderr, "windslice: cannot read %s\n", surfs); return 1; }
    char line[PATH_MAX + 64];
    int idx = 0;
    while (fgets(line, sizeof line, lf)) {
        char path[PATH_MAX], role[16] = "ref";
        int grp = 0;
        if (line[0] == '#' || sscanf(line, "%4095s %d %15s", path, &grp, role) < 1) continue;
        wsrc S;
        float *xyz = nullptr, *q = nullptr;
        if (src_read(path, grp, role, sj, aj, &A, &S, &xyz, &q, nullptr)) return 1;
        if (S.lift == LIFT_TODO) { fprintf(stderr, "windslice: %s: an assign source needs a wAAA-BBB name here\n", path); return 1; }
        const int w = S.w, h = S.h;
        long kept = 0;
        int *rb = malloc((size_t)nsl * 4 * sizeof *rb);   /* per slab the vertex rows / columns it holds: r0 r1 c0 c1 */
        for (long k = 0; k < nsl; k++) rb[4 * k] = h, rb[4 * k + 1] = -1, rb[4 * k + 2] = w, rb[4 * k + 3] = -1;
        for (int r = 0; r < h; r++)   /* one pass: each vertex into the slabs whose margins hold it */
            for (int c = 0; c < w; c++) {
                const size_t i = (size_t)r * w + c;
                if (xyz[3 * i] < 0 || !(q[i] > -1e29f)) continue;
                const double zl = (xyz[3 * i + 2] - 0.5 * (sc - 1)) / sc - z0;   /* level-L plane, from z0 */
                long ka = (long)floor((zl - pad - 2) / tile), kb = (long)floor((zl + pad + 2) / tile);
                if (ka < 0) ka = 0;
                if (kb >= nsl) kb = nsl - 1;
                for (long k = ka; k <= kb; k++) {
                    int *R = rb + 4 * k;
                    if (r < R[0]) R[0] = r;
                    if (r > R[1]) R[1] = r;
                    if (c < R[2]) R[2] = c;
                    if (c > R[3]) R[3] = c;
                }
            }
        for (long k = 0; k < nsl; k++) {
            const double lo = (double)((z0 + k * tile - pad - 2) * sc), hi = (double)((z0 + (k + 1) * tile + pad + 2) * sc);   /* level-0 z */
            int r0 = rb[4 * k], r1 = rb[4 * k + 1], c0 = rb[4 * k + 2], c1 = rb[4 * k + 3];
            if (r1 < 0) continue;
            r0 = r0 > 0 ? r0 - 1 : 0, c0 = c0 > 0 ? c0 - 1 : 0, r1 = r1 + 1 < h ? r1 + 1 : r1, c1 = c1 + 1 < w ? c1 + 1 : c1;   /* the quads across the edge */
            const int cw = c1 - c0 + 1, ch = r1 - r0 + 1;
            float *cx = malloc((size_t)cw * ch * 12), *cq = malloc((size_t)cw * ch * 4), bb[6] = {1e30f, 1e30f, 1e30f, -1e30f, -1e30f, -1e30f};
            const double lo2 = lo - 2 * sc, hi2 = hi + 2 * sc;
            for (int r = 0; r < ch; r++)
                for (int c = 0; c < cw; c++) {
                    const size_t i = (size_t)(r + r0) * w + (c + c0), j = (size_t)r * cw + c;
                    const int ok = xyz[3 * i] >= 0 && q[i] > -1e29f && xyz[3 * i + 2] >= lo2 && xyz[3 * i + 2] < hi2;
                    for (int a = 0; a < 3; a++) {
                        cx[3 * j + a] = ok ? xyz[3 * i + a] : -1.f;
                        if (ok && xyz[3 * i + a] < bb[a]) bb[a] = xyz[3 * i + a];
                        if (ok && xyz[3 * i + a] > bb[3 + a]) bb[3 + a] = xyz[3 * i + a];
                    }
                    cq[j] = ok ? q[i] : -1e30f;
                    if (ok && xyz[3 * i + 2] >= (double)((z0 + k * tile) * sc) && xyz[3 * i + 2] < (double)((z0 + (k + 1) * tile) * sc)) {
                        const long ty = (long)floor(from_l0(xyz[3 * i + 1], 0, level) / tile), tx = (long)floor(from_l0(xyz[3 * i], 0, level) / tile);
                        if (ty >= 0 && ty < TMAX && tx >= 0 && tx < TMAX) occ[((size_t)k * TMAX + ty) * TMAX + tx]++;
                    }
                }
            char d[PATH_MAX], fp[PATH_MAX + 32];
            snprintf(d, sizeof d, "%s/s%04ld", out, k);
            if (mkdir(d, 0755) && errno != EEXIST) { fprintf(stderr, "windslice: cannot make %s\n", d); return 1; }
            snprintf(fp, sizeof fp, "%s/%03d.wsl", d, idx);
            if (wsl_write(fp, &S, cx, cq, cw, ch, bb)) { fprintf(stderr, "windslice: cannot write %s\n", fp); return 1; }
            free(cx), free(cq);
            char ent[PATH_MAX + 64];
            const int el = snprintf(ent, sizeof ent, "%s %d %s\n", fp, grp, role);
            lists[k] = realloc(lists[k], llen[k] + (size_t)el + 1), memcpy(lists[k] + llen[k], ent, (size_t)el + 1), llen[k] += (size_t)el;
            kept++;
        }
        free(rb);
        printf("windslice: %s (%s, group %d, %s): q %.3f..%.3f, lift %+d, in %ld slabs\n", path, S.kind, grp, role, S.qmin, S.qmax, S.lift, kept);
        fflush(stdout);
        free(xyz), free(q);
        idx++;
    }
    fclose(lf);
    long tiles = 0, slabs = 0;
    for (long k = 0; k < nsl; k++) {
        if (!llen[k]) continue;
        char fp[PATH_MAX + 32];
        snprintf(fp, sizeof fp, "%s/s%04ld/list.txt", out, k);
        FILE *f = fopen(fp, "w");
        if (!f || fputs(lists[k], f) < 0 || fclose(f)) { fprintf(stderr, "windslice: cannot write %s\n", fp); return 1; }
        snprintf(fp, sizeof fp, "%s/s%04ld/tiles.txt", out, k);
        f = fopen(fp, "w");
        if (!f) { fprintf(stderr, "windslice: cannot write %s\n", fp); return 1; }
        for (int ty = 0; ty < TMAX; ty++)
            for (int tx = 0; tx < TMAX; tx++) {
                const long c = occ[((size_t)k * TMAX + ty) * TMAX + tx];
                if (c) fprintf(f, "%ld %ld %ld %ld\n", z0 + k * tile, (long)ty * tile, (long)tx * tile, c), tiles++;
            }
        fclose(f);
        slabs++;
    }
    printf("windslice: %d sources, %ld slabs of %d planes (level %d) from z %ld, %ld boxes holding vertices -> %s\n", idx, slabs, tile, level, z0, tiles, out);
    for (long k = 0; k < nsl; k++) free(lists[k]);
    free(lists), free(llen), free(occ);
    json_free(sj), json_free(aj);
    return 0;
usage:
    fprintf(stderr, "usage: ultra windslice --surfs LIST --axis AXIS.json [--seeds SEEDS.jsonl] [--assign ASSIGN.jsonl] --level L --z0 Z0 --z1 Z1 --out DIR\n"
                    "       [--tile T] [--pad P]\n"
                    "  LIST as ultra wind's. Slabs of T planes (default 256) of level L from Z0 to Z1, each with the margin of ultra wind's --pad (64).\n");
    return 2;
}
ULTRA_CMD(windslice, cmd_wind_slice, "a full winding-label build's sources cut into z slabs: windslice --surfs LIST --axis AXIS --level L --z0 Z0 --z1 Z1 --out DIR");

/* ultra windmerge: finish a mosaic group of ultra wind --into 1: the counts of its boxes (GROUP/boxes.jsonl) summed, the ct link (the
   whole level, ct_origin 0 0 0) and the group's attributes written last ("complete": true); per level-0 z band of --bands the winding
   labels kept by the skip test */
static int cmd_windmerge(int argc, char **argv)
{
    const char *g = nullptr, *ct = nullptr, *source = nullptr, *bands = "";
    int level = -1;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) goto usage;
        const char *k = argv[i], *v = argv[i + 1];
        if (!strcmp(k, "--into")) g = v;
        else if (!strcmp(k, "--ct")) ct = v;
        else if (!strcmp(k, "--source")) source = v;
        else if (!strcmp(k, "--level")) level = atoi(v);
        else if (!strcmp(k, "--bands")) bands = v;
        else goto usage;
    }
    if (!g || !ct || !source || level < 0) goto usage;
    char p[PATH_MAX + 64];
    snprintf(p, sizeof p, "%s/boxes.jsonl", g);
    json *B = read_jsonl(p);
    if (!B || !B->n) { fprintf(stderr, "windmerge: no boxes in %s\n", p); return 1; }
    enum { NB = 16 };
    double edge[NB + 1];
    int ne = 0;
    for (const char *c = bands; *c && ne <= NB;) {   /* "Z1,Z2,...": band edges, level-0 z */
        edge[ne++] = atof(c);
        const char *n2 = strchr(c, ',');
        if (!n2) break;
        c = n2 + 1;
    }
    static const char *ck[] = {"voxels", "sheet", "conflict", "bracketed", "phase", "papyrus", "side", "env1", "env0", "ct0", "ct0_phase", "skip_ct", "air",
                               "air_sheet", "sense_drop"};
    enum { NC = sizeof ck / sizeof *ck };
    double sum[NC] = {0}, bb[NB + 1][4] = {{0}};
    size_t nsdrop = 0;
    int saw = 0, hit = 0;
    size_t nbox = 0, ndup = 0;
    const json *first = nullptr;
    /* a box built twice (a rerun) counts once: its last line */
    int64_t *key = malloc(B->n * 3 * sizeof *key);
    size_t *ord = malloc(B->n * sizeof *ord);
    uint8_t *skip = calloc(B->n, 1);
    for (size_t i = 0; i < B->n; i++) {
        const json *o = json_get(B->items[i], "ct_origin");
        for (int k = 0; k < 3; k++) key[3 * i + k] = (int64_t)json_num(json_at(o, (size_t)k), -1);
        ord[i] = i;
    }
    for (size_t i = 1; i < B->n; i++)   /* insertion sort by (key, line): equal keys stay in line order */
        for (size_t j = i; j > 0; j--) {
            const int64_t *x = key + 3 * ord[j - 1], *y = key + 3 * ord[j];
            const int gt = x[0] != y[0] ? x[0] > y[0] : x[1] != y[1] ? x[1] > y[1] : x[2] > y[2];
            if (!gt) break;
            const size_t t = ord[j]; ord[j] = ord[j - 1], ord[j - 1] = t;
        }
    for (size_t i = 0; i + 1 < B->n; i++)
        if (!memcmp(key + 3 * ord[i], key + 3 * ord[i + 1], 3 * sizeof *key)) skip[ord[i]] = 1, ndup++;
    for (size_t i = 0; i < B->n; i++) {
        const json *a = B->items[i], *c = json_get(json_get(a, "wind"), "counts");
        if (!c || skip[i]) continue;
        if (!first) first = a;
        nbox++;
        saw |= (int)json_num(json_get(a, "saw_reserved"), 0) != 0, hit |= (int)json_num(json_get(json_get(a, "reserved"), "hit"), 0) != 0;
        for (int k = 0; k < NC; k++) sum[k] += json_num(json_get(c, ck[k]), 0);
        const double zc = 0.5 * (json_num(json_at(json_at(json_get(a, "box_level0"), 0), 0), 0) + json_num(json_at(json_at(json_get(a, "box_level0"), 0), 1), 0));
        int b = 0;
        while (b < ne && zc >= edge[b]) b++;
        bb[b][0] += json_num(json_get(c, "bracketed"), 0), bb[b][1] += json_num(json_get(c, "skip_ct"), 0), bb[b][2] += json_num(json_get(c, "air"), 0),
            bb[b][3] += json_num(json_get(c, "sense_drop"), 0);
        nsdrop += json_num(json_get(c, "sense_drop"), 0) > 0;
    }
    free(key), free(ord), free(skip);
    if (!first) { fprintf(stderr, "windmerge: no box with counts in %s\n", p); return 1; }
    if (ndup) printf("windmerge: %zu lines of boxes built again (their last line counts)\n", ndup);
    const double pairs = sum[3] + sum[11] + sum[12], kept = sum[3] - sum[14];   /* bracketed counts the pairs that passed the skip and air tests */
    printf("windmerge: %zu boxes, %.0f voxels; sheet %.0f, between a sheet pair %.0f, of them kept %.0f (%.4f), dropped by the skip test %.0f, by sheets "
           "on no papyrus %.0f (and %.0f sheet voxels), by the q-sense floor %.0f (%zu boxes); phase known %.0f; side %.0f of %.0f papyrus; env1 %.0f env0 %.0f; "
           "CT 0 %.0f\n", nbox, sum[0], sum[1], pairs, kept, pairs > 0 ? kept / pairs : 0, sum[11], sum[12], sum[13], sum[14], nsdrop, sum[4], sum[6], sum[5],
           sum[7], sum[8], sum[9]);
    for (int b = 0; b <= ne; b++) {
        const double t = bb[b][0] + bb[b][1] + bb[b][2];
        char lo[32] = "start", hi[32] = "end";
        if (b) snprintf(lo, sizeof lo, "%.0f", edge[b - 1]);
        if (b < ne) snprintf(hi, sizeof hi, "%.0f", edge[b]);
        printf("windmerge: level-0 z %s..%s: between a sheet pair %.0f, kept %.0f (%.4f); skip test %.0f, no papyrus %.0f, q-sense floor %.0f\n", lo, hi, t,
               bb[b][0] - bb[b][3], t > 0 ? (bb[b][0] - bb[b][3]) / t : 0, bb[b][1], bb[b][2], bb[b][3]);
    }
    zarr *zc = zarr_open(ct, nullptr, 0);
    if (!zc) { fprintf(stderr, "windmerge: cannot open %s\n", ct); return 1; }
    const int64_t *S = zarr_shape(zc);
    const double um = zarr_voxel_um(zc), sc = (double)(1L << level);
    const double L0[3] = {S[0] * sc, S[1] * sc, S[2] * sc};
    zarr_close(zc);
    {
        char rp[PATH_MAX];
        struct stat st;
        snprintf(p, sizeof p, "%s/ct", g);
        if (!lstat(p, &st)) unlink(p);
        if (!realpath(ct, rp) || symlink(rp, p)) { fprintf(stderr, "windmerge: cannot link %s\n", p); return 1; }
    }
    char es[4096], cnt[2048];
    jesc(es, sizeof es, source);
    size_t cl = (size_t)snprintf(cnt, sizeof cnt, "{");
    for (int k = 0; k < NC; k++) cl += (size_t)snprintf(cnt + cl, sizeof cnt - cl, "%s\"%s\":%.0f", k ? "," : "", ck[k], sum[k]);
    snprintf(cnt + cl, sizeof cnt - cl, "}");
    const json *w = json_get(first, "wind");
    char er[64], ea[4096], ean[64], esk[4096];
    jesc(er, sizeof er, json_str(json_get(w, "recto"), "")), jesc(ea, sizeof ea, json_str(json_get(w, "axis"), "")), jesc(ean, sizeof ean, json_str(json_get(w, "anchor"), ""));
    jesc(esk, sizeof esk, json_str(json_get(json_get(w, "skip"), "ct"), ""));
    char *attrs = malloc(32768);
    snprintf(attrs, 32768,
             "{\"saw_reserved\":%d,\"source_url\":\"%s\",\"voxel_size_um\":%.6g,\"level\":%d,\"ct_origin\":[0,0,0],"
             "\"box_level0\":[[0,%.0f],[0,%.0f],[0,%.0f]],\"targets\":\"wind\",\"reserved\":{\"hit\":%d},"
             "\"wind\":{\"version\":2,\"mosaic\":{\"boxes\":%zu,\"detail\":\"boxes.jsonl\",\"absent\":\"chunks never written read as 0: wknown 0, so nothing is known there\"},"
             "\"codes\":{\"wphase\":\"round(252 t) mod 252, t = 0 on a sheet (its CT centre with anchor ct), 255 unknown\","
             "\"wmod4\":\"round(63 W) mod 252 (W mod 4), 255 unknown\",\"wcomp\":\"gauge group, 255 none\","
             "\"wdens\":\"round(32 log2 s), s in voxels of this level, 0 unknown\","
             "\"wside\":\"round(254 t), t = d_recto / (d_recto + d_verso) through the papyrus sheet (CT >= iso), 255 unknown\","
             "\"wenv\":\"1 inside, 0 outside the outermost labelled wrap (outer_complete), 255 unknown (also at CT 0)\","
             "\"wknown\":\"1 phase 2 mod4 4 dens 8 side 16 env 32 CT0 64 reserved 128 sheet\"},"
             "\"recto\":\"%s\",\"anchor\":\"%s\",\"axis\":\"%s\",\"skip\":{\"ct\":\"%s\",\"level\":%d,\"um\":%.4g},\"counts\":%s},\"git\":\"%s\",\"complete\":true}",
             saw || hit, es, um, level, L0[0], L0[1], L0[2], hit, nbox, er, ean, ea, esk, (int)json_num(json_get(json_get(w, "skip"), "level"), -1),
             json_num(json_get(json_get(w, "skip"), "um"), 0), cnt, mon_git());
    if (zarr_group_create(g, 0, attrs)) return 1;
    printf("windmerge: wrote %s/.zattrs (complete)\n", g);
    free(attrs), json_free(B);
    return 0;
usage:
    fprintf(stderr, "usage: ultra windmerge --into GROUP --ct ARRAY --level L --source URL [--bands Z1,Z2,...]\n");
    return 2;
}
/* ultra windwsl2 LIST: each .wsl of a slab list (first column) rewritten as WSL2 in place (a WSL2 file is left as it is) */
static int cmd_wind_wsl2(int argc, char **argv)
{
    if (argc != 2) { fprintf(stderr, "usage: ultra windwsl2 LIST.txt (a windslice slab's list: its .wsl files become WSL2)\n"); return 2; }
    FILE *lf = fopen(argv[1], "r");
    if (!lf) { fprintf(stderr, "windwsl2: cannot read %s\n", argv[1]); return 1; }
    char line[PATH_MAX + 64];
    int nconv = 0, nkept = 0;
    while (fgets(line, sizeof line, lf)) {
        char path[PATH_MAX];
        if (line[0] == '#' || sscanf(line, "%4095s", path) != 1 || !wsl_is(path)) continue;
        FILE *f = fopen(path, "rb");
        wsl_head H;
        if (!f || wsl_head_read(f, &H)) { if (f) fclose(f); fprintf(stderr, "windwsl2: cannot read %s\n", path); return 1; }
        fclose(f);
        if (!memcmp(H.magic, "WSL2", 4)) { nkept++; continue; }
        wsrc S = {0};
        float *xyz, *q;
        if (wsl_read(path, &S, &xyz, &q, nullptr)) { fprintf(stderr, "windwsl2: cannot read %s\n", path); return 1; }
        snprintf(S.kind, sizeof S.kind, "%s", H.kind);
        if (wsl_write(path, &S, xyz, q, S.w, S.h, H.bbox)) { fprintf(stderr, "windwsl2: cannot write %s\n", path); return 1; }
        free(xyz), free(q);
        nconv++;
    }
    fclose(lf);
    printf("windwsl2: %s: %d converted, %d already WSL2\n", argv[1], nconv, nkept);
    return 0;
}
ULTRA_CMD(windwsl2, cmd_wind_wsl2, "rewrite a windslice slab's .wsl files in the column-block format (WSL2): windwsl2 LIST.txt");

ULTRA_CMD(windmerge, cmd_windmerge, "finish a winding-label mosaic of ultra wind --into 1: windmerge --into GROUP --ct ARRAY --level L --source URL [--bands Z1,Z2]");

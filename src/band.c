/* `ultra band`: recto-surface band targets from traced surface patches (ATLAS-15k, docs/SSL.md 4b, NETSPEC 4 surface group rows 19-20).

   Input: a patch file (scripts/atlas_patches.py): per patch a rows x cols grid of float32 xyz node positions in level-0 voxels of the scan,
   about 2 voxels apart, NaN where the patch has no node. Output: one u8 array on the CT grid of level L (same shape, same voxel size as
   the CT level, so a descriptor's tgt_level equals its level):

     0       unlabelled (loss weight 0)
     1 + k   distance k / 2 level-0 voxels to the nearest patch surface, measured along the perpendicular to a mesh triangle, only where
             the foot point lies inside the patch (never beyond its edge: the sheet goes on there, unlabelled), for distances up to the
             shell radius R. Voxels at or below the band half-width H are the surface (class "recto face"); H < d <= R is a labelled
             "not the recto face" shell; beyond R unlabelled.

   H and R are measured, not set: the mean CT profile along the grid normal over a sample of patches, folded about the surface (the grid
   normal has no side convention, tests in docs/ATLAS.txt), gives H = half of the full width at half maximum of the peak above the median,
   R = the offset of the minimum of the folded profile beyond H (the gap next to the bright layer). At level L the band half-width is at
   least half a voxel of that level.
   The array's attrs record H, R, the level, the source, and the patch count. */
#include "ultra.h"
#include "zarr.h"
#include "json.h"
#include "data.h"
#include "fp.h"
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { char id[64]; int rows, cols; float *p; /* [rows * cols][3] x y z, NaN = none */ } patch;
typedef struct { patch *a; int n; } patches;

static void patches_free(patches *s)
{
    for (int i = 0; i < s->n; i++) free(s->a[i].p);
    free(s->a);
    *s = (patches){};
}

/* file: "ATLP1\0\0\0", then per patch: char id[64], int32 rows, int32 cols, float xyz[rows*cols*3] */
static int patches_read(const char *path, patches *s)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "band: cannot open %s\n", path); return -1; }
    char m[8];
    if (fread(m, 1, 8, f) != 8 || memcmp(m, "ATLP1\0\0\0", 8)) { fprintf(stderr, "band: %s is not a patch file\n", path); fclose(f); return -1; }
    int cap = 0;
    for (;;) {
        patch q = {};
        int32_t rc[2];
        if (fread(q.id, 1, 64, f) != 64) break;
        if (fread(rc, 4, 2, f) != 2 || rc[0] < 2 || rc[1] < 2 || (int64_t)rc[0] * rc[1] > (1 << 24)) { fprintf(stderr, "band: bad patch header\n"); fclose(f); return -1; }
        q.rows = rc[0], q.cols = rc[1];
        const size_t n = (size_t)q.rows * q.cols * 3;
        q.p = malloc(n * sizeof(float));
        if (!q.p || fread(q.p, sizeof(float), n, f) != n) { free(q.p); fprintf(stderr, "band: truncated patch file\n"); fclose(f); return -1; }
        if (s->n == cap) { cap = cap ? cap * 2 : 256; s->a = realloc(s->a, (size_t)cap * sizeof *s->a); }
        s->a[s->n++] = q;
    }
    fclose(f);
    return 0;
}

static int valid(const float *v) { return v[0] == v[0] && v[1] == v[1] && v[2] == v[2]; }

/* ---- geometry ---- */
typedef struct { float x, y, z; } v3;
static v3 sub(v3 a, v3 b) { return (v3){a.x - b.x, a.y - b.y, a.z - b.z}; }
static float dot(v3 a, v3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static v3 cross(v3 a, v3 b) { return (v3){a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static v3 node(const patch *q, int r, int c) { const float *v = q->p + ((size_t)r * q->cols + c) * 3; return (v3){v[0], v[1], v[2]}; }

/* unit normal of the grid at (r, c) from central differences; false at the border or next to a missing node */
static int grid_normal(const patch *q, int r, int c, v3 *out)
{
    if (r < 1 || c < 1 || r >= q->rows - 1 || c >= q->cols - 1) return 0;
    if (!valid(q->p + ((size_t)r * q->cols + c - 1) * 3) || !valid(q->p + ((size_t)r * q->cols + c + 1) * 3) ||
        !valid(q->p + ((size_t)(r - 1) * q->cols + c) * 3) || !valid(q->p + ((size_t)(r + 1) * q->cols + c) * 3) || !valid(q->p + ((size_t)r * q->cols + c) * 3)) return 0;
    const v3 n = cross(sub(node(q, r, c + 1), node(q, r, c - 1)), sub(node(q, r + 1, c), node(q, r - 1, c)));
    const float l = sqrtf(dot(n, n));
    if (!(l > 1e-6f)) return 0;
    *out = (v3){n.x / l, n.y / l, n.z / l};
    return 1;
}

/* perpendicular distance of p to the triangle plane when the foot point lies inside the triangle (with a small tolerance that closes the
   cracks between neighbouring triangles); -1 otherwise */
static float tri_perp(v3 p, v3 a, v3 b, v3 c)
{
    const v3 e0 = sub(b, a), e1 = sub(c, a), n = cross(e0, e1);
    const float nn = dot(n, n);
    if (!(nn > 1e-12f)) return -1;
    const v3 w = sub(p, a);
    const float t = dot(w, n) / nn;                 /* signed distance / |n| */
    const v3 q = {w.x - t * n.x, w.y - t * n.y, w.z - t * n.z};
    const float d00 = dot(e0, e0), d01 = dot(e0, e1), d11 = dot(e1, e1), d20 = dot(q, e0), d21 = dot(q, e1);
    const float den = d00 * d11 - d01 * d01;
    if (!(fabsf(den) > 1e-12f)) return -1;
    const float u = (d11 * d20 - d01 * d21) / den, v = (d00 * d21 - d01 * d20) / den;
    const float eps = -0.02f;
    if (u < eps || v < eps || u + v > 1.f - eps) return -1;
    return fabsf(t) * sqrtf(nn);
}

/* ---- measuring H and R ---- */
static int patch_box(const patch *q, const int w[4], int pad, const int64_t *shape, int64_t o[3], int64_t n[3]);
#define PROF 24   /* offsets -PROF .. PROF */
typedef struct { double H, R; int n; } band_par;

/* mean CT along the grid normal over up to `want` patches; folds, then reads H and R */
static int measure(zarr *ct0, const patches *s, int want, band_par *out)
{
    double sum[2 * PROF + 1] = {}, cnt[2 * PROF + 1] = {};
    const int step = s->n > want ? s->n / want : 1;
    int used = 0;
    for (int k = 0; k < s->n && used < want; k += step) {
        const patch *q = &s->a[k];
        /* a window of 64 x 64 nodes about the middle (about 130 voxels a side): the whole patch's box costs more to decode than the profile is worth */
        const int w0 = q->rows > 64 ? q->rows / 2 - 32 : 0, w1 = q->cols > 64 ? q->cols / 2 - 32 : 0;
        const int win[4] = {w0, q->rows > 64 ? w0 + 64 : q->rows, w1, q->cols > 64 ? w1 + 64 : q->cols};
        int64_t o[3], n[3];                         /* z y x */
        if (!patch_box(q, win, PROF + 2, zarr_shape(ct0), o, n)) continue;
        if (n[0] * n[1] * n[2] > (int64_t)1 << 28) continue;
        uint8_t *buf = malloc((size_t)(n[0] * n[1] * n[2]));
        if (!buf) return -1;
        if (zarr_read(ct0, o, n, buf)) { free(buf); return -1; }
        for (int r = win[0] < 1 ? 1 : win[0]; r < win[1] && r < q->rows - 1; r += 3)
            for (int c = win[2] < 1 ? 1 : win[2]; c < win[3] && c < q->cols - 1; c += 3) {
                v3 nm;
                if (!grid_normal(q, r, c, &nm)) continue;
                const v3 p = node(q, r, c);
                for (int t = -PROF; t <= PROF; t++) {
                    const int64_t z = llroundf(p.z + nm.z * t) - o[0], y = llroundf(p.y + nm.y * t) - o[1], x = llroundf(p.x + nm.x * t) - o[2];
                    if (z < 0 || y < 0 || x < 0 || z >= n[0] || y >= n[1] || x >= n[2]) continue;
                    sum[t + PROF] += buf[(z * n[1] + y) * n[2] + x];
                    cnt[t + PROF] += 1;
                }
            }
        free(buf);
        used++;
    }
    if (used < 3) { fprintf(stderr, "band: measure: only %d usable patches\n", used); return -1; }
    double f[PROF + 1];                              /* folded profile at |offset| */
    for (int t = 0; t <= PROF; t++) {
        const double a = cnt[PROF + t], b = cnt[PROF - t];
        f[t] = (sum[PROF + t] + (t ? sum[PROF - t] : 0)) / ((a + (t ? b : 0)) > 0 ? a + (t ? b : 0) : 1);
    }
    double srt[PROF + 1];
    memcpy(srt, f, sizeof srt);
    for (int i = 1; i <= PROF; i++) { const double v = srt[i]; int j = i - 1; while (j >= 0 && srt[j] > v) { srt[j + 1] = srt[j]; j--; } srt[j + 1] = v; }
    const double base = srt[PROF / 2];
    int pk = 0;
    for (int t = 0; t <= 4; t++) if (f[t] > f[pk]) pk = t;
    const double half = base + (f[pk] - base) / 2;
    if (!(f[pk] > base + 4)) { fprintf(stderr, "band: measure: no peak above the median (peak %.1f, median %.1f)\n", f[pk], base); return -1; }
    double h = pk;
    while (h < PROF && f[(int)h + 1] > half) h++;
    /* interpolate the half-maximum crossing */
    if (h < PROF) h += (f[(int)h] - half) / (f[(int)h] - f[(int)h + 1] + 1e-9);
    int mn = (int)ceil(h) + 1;
    for (int t = mn; t <= PROF / 2; t++) if (f[t] < f[mn]) mn = t;
    out->H = h;
    out->R = mn;
    out->n = used;
    fprintf(stderr, "band: measured over %d patches: peak %.1f at |o| %d, median %.1f, H = %.2f, R = %d (profile", used, f[pk], pk, base, out->H, mn);
    for (int t = 0; t <= 12; t++) fprintf(stderr, " %.0f", f[t]);
    fprintf(stderr, ")\n");
    return 0;
}

/* ---- rasterising ---- */

/* codes of one patch into the box [o, o + n) of level L (z y x order) in buf (u8, 0 = nothing), keeping the smaller distance code.
   A quad is taken as the parallelogram of its mean plane (nodes are 2 voxels apart on a smooth sheet): foot point inside the quad
   (small tolerance that closes cracks) and distance = |plane offset|. Slabs of z [za, zb) are independent, so threads split them. */
typedef struct { const patch *q; int L; double R0; const int64_t *o, *n; uint8_t *buf, *side; int sigma; int64_t za, zb; } rjob;
static void *raster_slab(void *arg)
{
    const rjob *j = arg;
    const patch *q = j->q;
    const int L = j->L;
    const int64_t *o = j->o, *n = j->n;
    const float sc = (float)(1 << L), inv = 1.f / sc, R0 = (float)j->R0, eps = 0.04f;
    for (int r = 0; r + 1 < q->rows; r++)
        for (int c = 0; c + 1 < q->cols; c++) {
            const float *v00 = q->p + ((size_t)r * q->cols + c) * 3, *v01 = v00 + 3, *v10 = v00 + (size_t)q->cols * 3, *v11 = v10 + 3;
            if (!valid(v00) || !valid(v01) || !valid(v10) || !valid(v11)) continue;
            const v3 a = {v00[0], v00[1], v00[2]}, b = {v01[0], v01[1], v01[2]}, d = {v10[0], v10[1], v10[2]}, e = {v11[0], v11[1], v11[2]};
            const v3 e0 = {(b.x - a.x + e.x - d.x) * .5f, (b.y - a.y + e.y - d.y) * .5f, (b.z - a.z + e.z - d.z) * .5f};   /* mean column step */
            const v3 e1 = {(d.x - a.x + e.x - b.x) * .5f, (d.y - a.y + e.y - b.y) * .5f, (d.z - a.z + e.z - b.z) * .5f};   /* mean row step */
            const v3 ct = {(a.x + b.x + d.x + e.x) * .25f, (a.y + b.y + d.y + e.y) * .25f, (a.z + b.z + d.z + e.z) * .25f};
            v3 nn = cross(e0, e1);
            const float nl = sqrtf(dot(nn, nn));
            if (!(nl > 1e-9f)) continue;
            nn = (v3){nn.x / nl, nn.y / nl, nn.z / nl};
            const float d00 = dot(e0, e0), d01 = dot(e0, e1), d11 = dot(e1, e1), den = d00 * d11 - d01 * d01;
            if (!(fabsf(den) > 1e-9f)) continue;
            const float idn = 1.f / den;
            const float nk[3] = {fabsf(nn.x), fabsf(nn.y), fabsf(nn.z)};     /* x y z */
            const float xs[4] = {a.x, b.x, d.x, e.x}, ys[4] = {a.y, b.y, d.y, e.y}, zs[4] = {a.z, b.z, d.z, e.z};
            const float *cs[3] = {xs, ys, zs};
            int64_t i0[3], i1[3];                    /* z y x */
            for (int k = 0; k < 3; k++) {
                float lo = cs[k][0], hi = cs[k][0];
                for (int m = 1; m < 4; m++) { lo = fminf(lo, cs[k][m]); hi = fmaxf(hi, cs[k][m]); }
                const int ax = 2 - k, ext = (int)ceilf(R0 * nk[k] * inv) + 1;
                i0[ax] = (int64_t)floorf((lo + .5f) * inv - .5f) - ext - o[ax];
                i1[ax] = (int64_t)ceilf((hi + .5f) * inv - .5f) + ext - o[ax];
                if (i0[ax] < 0) i0[ax] = 0;
                if (i1[ax] > n[ax] - 1) i1[ax] = n[ax] - 1;
            }
            if (i0[0] < j->za) i0[0] = j->za;
            if (i1[0] > j->zb - 1) i1[0] = j->zb - 1;
            for (int64_t z = i0[0]; z <= i1[0]; z++)
                for (int64_t y = i0[1]; y <= i1[1]; y++)
                    for (int64_t x = i0[2]; x <= i1[2]; x++) {
                        const v3 w = {((float)(x + o[2]) + .5f) * sc - .5f - ct.x, ((float)(y + o[1]) + .5f) * sc - .5f - ct.y,
                                      ((float)(z + o[0]) + .5f) * sc - .5f - ct.z};
                        const float t = dot(w, nn);
                        if (fabsf(t) > R0) continue;
                        const float p0 = dot(w, e0), p1 = dot(w, e1);       /* the foot point's coordinates from the quad centre, in quad steps */
                        const float u = (d11 * p0 - d01 * p1) * idn, v = (d00 * p1 - d01 * p0) * idn;
                        if (fabsf(u) > .5f + eps || fabsf(v) > .5f + eps) continue;
                        const int code = 1 + (int)lroundf(2 * fabsf(t));
                        uint8_t *tp = j->buf + (z * n[1] + y) * n[2] + x;
                        if (!*tp || code < *tp) {
                            *tp = (uint8_t)code;
                            /* side: 1 = the recto (gap) side of the face, 2 = the body side; sigma = +1 / -1 the recto direction against the grid normal, 0 unknown */
                            if (j->side) j->side[tp - j->buf] = !j->sigma ? 0 : (t * (float)j->sigma > 0 ? 1 : 2);
                        }
                    }
        }
    return nullptr;
}
static void raster_patch(const patch *q, int L, double R0, const int64_t o[3], const int64_t n[3], uint8_t *buf, uint8_t *side, int sigma)
{
    enum { T = 8 };
    int nt = ultra_threads();
    if (nt > T) nt = T;
    if (nt > n[0]) nt = (int)n[0];
    if (nt < 1) nt = 1;
    rjob jb[T];
    pthread_t th[T];
    for (int i = 0; i < nt; i++) {
        jb[i] = (rjob){q, L, R0, o, n, buf, side, sigma, n[0] * i / nt, n[0] * (i + 1) / nt};
        if (i) ultra_spawn(&th[i], raster_slab, &jb[i], "band raster");
    }
    raster_slab(&jb[0]);
    for (int i = 1; i < nt; i++) pthread_join(th[i], nullptr);
}

/* The side of a patch's labelled face: A = mean over nodes of (mean CT at +3..+5 along the grid normal) - (mean at -3..-5). The sheet's body is the
   brighter side close to the face (a window farther out reaches the neighbouring sheets, pitch about 12 voxels), the gap the darker one, so the recto
   normal (body to gap) is -sign(A) times the grid normal. crop: CT of box [o, o + n) (z y x). Returns the nodes used (0: none); A in grey levels. */
static int patch_side(const patch *q, const int w[4], const uint8_t *crop, const int64_t o[3], const int64_t n[3], double *A)
{
    double sum = 0;
    int used = 0;
    for (int r = w[0] < 1 ? 1 : w[0]; r < w[1] && r < q->rows - 1; r += 3)
        for (int c = w[2] < 1 ? 1 : w[2]; c < w[3] && c < q->cols - 1; c += 3) {
            v3 nm;
            if (!grid_normal(q, r, c, &nm)) continue;
            const v3 p = node(q, r, c);
            double v[2] = {};
            int ok = 1;
            for (int sd = 0; sd < 2 && ok; sd++)
                for (int t = 3; t <= 5; t++) {
                    const float tt = sd ? -(float)t : (float)t;
                    const int64_t z = llroundf(p.z + nm.z * tt) - o[0], y = llroundf(p.y + nm.y * tt) - o[1], x = llroundf(p.x + nm.x * tt) - o[2];
                    if (z < 0 || y < 0 || x < 0 || z >= n[0] || y >= n[1] || x >= n[2]) { ok = 0; break; }
                    v[sd] += crop[(z * n[1] + y) * n[2] + x] / 3.;
                }
            if (!ok) continue;
            sum += v[0] - v[1];
            used++;
        }
    if (used) *A = sum / used;
    return used;
}

/* the level-0 box around a patch plus pad (z y x), clipped to shape; 0 if empty */
static int patch_box(const patch *q, const int w[4], int pad, const int64_t *shape, int64_t o[3], int64_t n[3])
{
    float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
    for (int r = w[0]; r < w[1]; r++)
        for (int c = w[2]; c < w[3]; c++) {
            const float *v = q->p + ((size_t)r * q->cols + c) * 3;
            if (!valid(v)) continue;
            for (int d = 0; d < 3; d++) { lo[d] = fminf(lo[d], v[d]); hi[d] = fmaxf(hi[d], v[d]); }
        }
    if (lo[0] > hi[0]) return 0;
    for (int a = 0; a < 3; a++) {
        int64_t l = (int64_t)floorf(lo[2 - a]) - pad, h = (int64_t)ceilf(hi[2 - a]) + pad + 1;
        if (l < 0) l = 0;
        if (h > shape[a]) h = shape[a];
        o[a] = l, n[a] = h - l;
        if (n[a] < 1) return 0;
    }
    return 1;
}

/* radial direction cosine of a unit vector against the umbilicus at the patch centre: umb rows (z y x), already in level-0 voxels */
typedef struct { double *p; int n; } umb;
static int umb_read(const char *path, double scale, umb *u)
{
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    const long len = ftell(f);
    rewind(f);
    char *b = malloc((size_t)len + 1);
    if (!b || fread(b, 1, (size_t)len, f) != (size_t)len) { free(b); fclose(f); return -1; }
    fclose(f);
    json *j = json_parse(b, (size_t)len);
    free(b);
    const json *cp = j ? json_get(j, "control_points") : nullptr;
    if (!cp || cp->n < 2) { json_free(j); return -1; }
    u->p = malloc(cp->n * 3 * sizeof(double));
    u->n = (int)cp->n;
    for (size_t i = 0; i < cp->n; i++) {
        const json *c = json_at(cp, i);
        u->p[i * 3] = json_num(json_get(c, "z"), 0) / scale, u->p[i * 3 + 1] = json_num(json_get(c, "y"), 0) / scale, u->p[i * 3 + 2] = json_num(json_get(c, "x"), 0) / scale;
    }
    json_free(j);
    for (int i = 1; i < u->n; i++)                      /* sort by z (insertion) */
        for (int k = i; k > 0 && u->p[k * 3] < u->p[(k - 1) * 3]; k--)
            for (int d = 0; d < 3; d++) { const double t = u->p[k * 3 + d]; u->p[k * 3 + d] = u->p[(k - 1) * 3 + d]; u->p[(k - 1) * 3 + d] = t; }
    return 0;
}
static void umb_at(const umb *u, double z, double *y, double *x)
{
    int i = 0;
    while (i + 2 < u->n && u->p[(i + 1) * 3] < z) i++;
    double t = (z - u->p[i * 3]) / (u->p[(i + 1) * 3] - u->p[i * 3] + 1e-12);
    t = t < 0 ? 0 : t > 1 ? 1 : t;
    *y = u->p[i * 3 + 1] + t * (u->p[(i + 1) * 3 + 1] - u->p[i * 3 + 1]);
    *x = u->p[i * 3 + 2] + t * (u->p[(i + 1) * 3 + 2] - u->p[i * 3 + 2]);
}

/* all patches into the output arrays; reads back what is there and keeps the smaller distance code (and its side), so patches may overlap.
   side may be nullptr (no CT: ct0 nullptr); tsv gets one line per patch: id, A, nodes, sigma, cos of the recto normal with the radial direction
   (nan without an umbilicus), agree (1 recto faces the umbilicus, 0 not, -1 unknown / |cos| < 0.7) */
static int raster(const patches *s, zarr *out, zarr *sideout, zarr *ct0, const umb *um, FILE *tsv, int L, double R0, double Amin)
{
    const int64_t *sh = zarr_shape(out);
    const float sc = (float)(1 << L);
    for (int k = 0; k < s->n; k++) {
        const patch *q = &s->a[k];
        int64_t o[3], n[3];
        float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
        for (size_t i = 0; i < (size_t)q->rows * q->cols; i++) {
            const float *v = q->p + i * 3;
            if (!valid(v)) continue;
            for (int d = 0; d < 3; d++) { lo[d] = fminf(lo[d], v[d]); hi[d] = fmaxf(hi[d], v[d]); }
        }
        if (lo[0] > hi[0]) continue;
        const int ext = (int)ceil(R0 / sc) + 2;
        for (int a = 0; a < 3; a++) {
            const int k3 = 2 - a;
            int64_t l = (int64_t)floorf((lo[k3] + .5f) / sc - .5f) - ext, h = (int64_t)ceilf((hi[k3] + .5f) / sc - .5f) + ext + 1;
            if (l < 0) l = 0;
            if (h > sh[a]) h = sh[a];
            o[a] = l, n[a] = h - l;
        }
        if (n[0] < 1 || n[1] < 1 || n[2] < 1) continue;
        /* the side of the face from the CT near it */
        int sigma = 0, nodes = 0;
        double A = NAN, cosr = NAN;
        int agree = -1;
        if (ct0) {
            int64_t co[3], cn[3];
            /* the CT is read for a window of 64 x 64 nodes about the middle only (about 130 voxels a side): a decode of the whole box costs more than the raster */
            const int w0 = q->rows > 64 ? q->rows / 2 - 32 : 0, w1 = q->cols > 64 ? q->cols / 2 - 32 : 0, win[4] = {w0, q->rows > 64 ? w0 + 64 : q->rows, w1, q->cols > 64 ? w1 + 64 : q->cols};
            if (patch_box(q, win, 8, zarr_shape(ct0), co, cn) && cn[0] * cn[1] * cn[2] <= (int64_t)1 << 28) {
                uint8_t *crop = malloc((size_t)(cn[0] * cn[1] * cn[2]));
                if (!crop) return -1;
                if (zarr_read(ct0, co, cn, crop)) { free(crop); return -1; }
                nodes = patch_side(q, win, crop, co, cn, &A);
                free(crop);
                if (nodes >= 10 && fabs(A) > Amin) sigma = A > 0 ? -1 : 1;    /* recto = gap side = away from the brighter body */
            }
            if (um && sigma) {
                /* mean grid normal and centre of the patch */
                v3 nm = {}, cen = {};
                int cnt = 0;
                for (int r = 1; r < q->rows - 1; r += 3)
                    for (int c = 1; c < q->cols - 1; c += 3) {
                        v3 g;
                        if (!grid_normal(q, r, c, &g)) continue;
                        const v3 p = node(q, r, c);
                        nm = (v3){nm.x + g.x, nm.y + g.y, nm.z + g.z}, cen = (v3){cen.x + p.x, cen.y + p.y, cen.z + p.z}, cnt++;
                    }
                if (cnt) {
                    double uy, ux;
                    umb_at(um, cen.z / cnt, &uy, &ux);
                    double rx = cen.x / cnt - ux, ry = cen.y / cnt - uy;
                    const double rl = sqrt(rx * rx + ry * ry) + 1e-9, nl = sqrt(dot(nm, nm)) + 1e-9;
                    cosr = sigma * (nm.x * rx + nm.y * ry) / (rl * nl);
                    agree = fabs(cosr) < 0.7 ? -1 : cosr < 0;             /* the recto normal points to the umbilicus when cos < 0 */
                }
            }
        }
        if (tsv) fprintf(tsv, "%s\t%.2f\t%d\t%d\t%.3f\t%d\n", q->id, A, nodes, sigma, cosr, agree);
        const size_t nv = (size_t)(n[0] * n[1] * n[2]);
        uint8_t *buf = calloc(nv, 1), *old = malloc(nv), *sb = sideout ? calloc(nv, 1) : nullptr, *so = sideout ? malloc(nv) : nullptr;
        if (!buf || !old || (sideout && (!sb || !so))) { free(buf); free(old); free(sb); free(so); return -1; }
        raster_patch(q, L, R0, o, n, buf, sb, sigma);
        int rc = zarr_read(out, o, n, old) || (sideout && zarr_read(sideout, o, n, so));
        if (!rc) {
            for (size_t i = 0; i < nv; i++)
                if (old[i] && (!buf[i] || old[i] < buf[i])) { buf[i] = old[i]; if (sb) sb[i] = so[i]; }
            rc = zarr_write(out, o, n, buf) || (sideout && zarr_write(sideout, o, n, sb));
        }
        free(buf); free(old); free(sb); free(so);
        if (rc) return -1;
        if ((k + 1) % 200 == 0) fprintf(stderr, "band: %d / %d patches\n", k + 1, s->n);
    }
    return 0;
}

/* whether the patches reach a reserved z of the CT's scan (data_reserved_hit on their level-0 bounding box grown by the shell R, which is how
   far the labels reach): the band computes it rather than trusting the caller. 1: reserved (why filled), 0: not */
static int patches_reserved(const patches *s, const char *src, double R, char *why, size_t n)
{
    double b[6] = {DBL_MAX, -DBL_MAX, DBL_MAX, -DBL_MAX, DBL_MAX, -DBL_MAX};   /* z, y, x */
    for (int k = 0; k < s->n; k++)
        for (size_t i = 0; i < (size_t)s->a[k].rows * s->a[k].cols; i++) {
            const float *v = s->a[k].p + i * 3;
            if (!fp_isfinite(v[0]) || !fp_isfinite(v[1]) || !fp_isfinite(v[2])) continue;
            for (int d = 0; d < 3; d++) b[2 * d] = fmin(b[2 * d], v[2 - d] - R), b[2 * d + 1] = fmax(b[2 * d + 1], v[2 - d] + R);
        }
    return data_reserved_hit(src, b[0] <= b[1] ? b : nullptr, why, n);
}
/* the group's and arrays' attributes: source_url and box_level0 of the CT (the loader and the guard key on them), saw_reserved a boolean */
static void band_attrs(char *at, size_t n, const char *url, const int64_t s0[3], double um, int L, int reserved, double H, double Hl, double R, int patches, const char *prov)
{
    snprintf(at, n,
             "{\"kind\": \"surface-band\", \"source_url\": \"%s\", \"box_level0\": [[0, %ld], [0, %ld], [0, %ld]], \"voxel_size_um\": %g, \"level\": %d, "
             "\"saw_reserved\": %s, \"half_l0\": %.3f, \"half\": %.3f, \"shell_l0\": %.3f, \"patches\": %d, \"provenance\": \"%s\", "
             "\"surf_code\": \"0 unlabelled; 1 + k = distance k/2 level-0 voxels to the nearest patch\", "
             "\"side_code\": \"0 unknown; 1 recto (gap) side of the face; 2 body side; set by the CT 3..5 voxels each side of the face\"}",
             url, s0[0], s0[1], s0[2], um, L, reserved ? "true" : "false", H, Hl, R, patches, prov);
}

static int band_cmd(int argc, char **argv)
{
    const char *pf = nullptr, *ct = nullptr, *out = nullptr, *src = "", *url = nullptr, *umbf = nullptr;
    int L = 0, want = 200, reserved = -1;
    double H = 0, R = 0, umbscale = 4, Amin = 2;
    for (int i = 1; i + 1 < argc; i += 2) {
        const char *k = argv[i], *v = argv[i + 1];
        if (!strcmp(k, "--patches")) pf = v;
        else if (!strcmp(k, "--ct")) ct = v;
        else if (!strcmp(k, "--out")) out = v;
        else if (!strcmp(k, "--level")) L = atoi(v);
        else if (!strcmp(k, "--half")) H = atof(v);
        else if (!strcmp(k, "--shell")) R = atof(v);
        else if (!strcmp(k, "--measure-n")) want = atoi(v);
        else if (!strcmp(k, "--source")) src = v;
        else if (!strcmp(k, "--source-url")) url = v;
        else if (!strcmp(k, "--saw-reserved")) reserved = atoi(v);
        else if (!strcmp(k, "--umbilicus")) umbf = v;
        else if (!strcmp(k, "--umbilicus-scale")) umbscale = atof(v);
        else if (!strcmp(k, "--side-min")) Amin = atof(v);
        else { fprintf(stderr, "band: unknown option %s\n", k); return 2; }
    }
    if (!pf || !ct || L < 0 || L > 6 || (argc % 2 == 0) || (out && reserved < 0)) {
        fprintf(stderr, "usage: ultra band --patches FILE.apt --ct GROUP [--level L] [--out GROUP.zarr --saw-reserved 0|1] [--half H --shell R] [--measure-n N]\n"
                        "         [--source TEXT] [--source-url URL] [--umbilicus FILE.json --umbilicus-scale S] [--side-min GREY]\n"
                        "  without --out: measure H and R only (CT = the group, level 0 read)\n"
                        "  --out: a group with arrays surf (distance codes) and side (0 unknown, 1 recto / gap side, 2 body side) and patches.tsv;\n"
                        "  --saw-reserved says whether the patches include any that reach a reserved z (group attribute, a boolean)\n");
        return 2;
    }
    patches s = {};
    if (patches_read(pf, &s)) return 1;
    char path[4096];
    snprintf(path, sizeof path, "%s/0", ct);
    zarr *c0 = zarr_open(path, nullptr, 0);
    if (!c0) { patches_free(&s); return 1; }
    int rc = 0;
    if (!(H > 0 && R > H)) {
        band_par bp;
        if (measure(c0, &s, want, &bp)) rc = 1;
        else { H = bp.H; R = bp.R; }
    }
    if (!rc && out) {
        snprintf(path, sizeof path, "%s/%d", ct, L);
        zarr *cl = L ? zarr_open(path, nullptr, 0) : nullptr;     /* a level the store lacks: level 0 coarsened by 2^L (the pyramid's box mean, ceil at the edge) */
        const int64_t *s0 = zarr_shape(c0);
        int64_t shape[3];
        for (int d = 0; d < 3; d++) shape[d] = cl ? zarr_shape(cl)[d] : (s0[d] + (1 << L) - 1) >> L;
        const double um = cl ? zarr_voxel_um(cl) : zarr_voxel_um(c0) * (1 << L);
        if (cl) zarr_close(cl);
        const double Hl = fmax(H, 0.5 * (1 << L));
        char at[4096], p2[4200], why[600];
        if (patches_reserved(&s, url ? url : ct, R, why, sizeof why)) {   /* the patches' own z against the reserved table */
            if (!reserved) {
                fprintf(stderr, "band: --saw-reserved 0, but the patches reach a reserved region (%s): refused\n", why);
                zarr_close(c0);
                patches_free(&s);
                return 1;
            }
        } else if (reserved) printf("band: --saw-reserved 1 kept, although the patches reach no reserved z of %s\n", url ? url : ct);
        band_attrs(at, sizeof at, url ? url : ct, s0, um, L, reserved, H, Hl, R, s.n, src);
        int bad = zarr_group_create(out, 0, at);
        snprintf(p2, sizeof p2, "%s/surf", out);
        zarr *so = bad ? nullptr : zarr_create(p2, 0, shape, (const int[3]){128, 128, 128}, 1, um, at);
        snprintf(p2, sizeof p2, "%s/side", out);
        zarr *sd = bad ? nullptr : zarr_create(p2, 0, shape, (const int[3]){128, 128, 128}, 1, um, at);
        umb u = {};
        if (umbf && umb_read(umbf, umbscale, &u)) { fprintf(stderr, "band: cannot read umbilicus %s\n", umbf); bad = 1; }
        snprintf(p2, sizeof p2, "%s/patches.tsv", out);
        FILE *tsv = bad ? nullptr : fopen(p2, "w");
        if (tsv) fprintf(tsv, "id\tA\tnodes\tsigma\tcos_recto_radial\tagree\n");
        if (bad || !so || !sd || !tsv) rc = 1;
        else rc = raster(&s, so, sd, c0, umbf ? &u : nullptr, tsv, L, R, Amin);
        if (tsv) fclose(tsv);
        free(u.p);
        if (so) zarr_close(so);
        if (sd) zarr_close(sd);
        if (!rc) printf("wrote %s (level %d, half %.2f, shell %.1f, %d patches, saw_reserved %d)\n", out, L, H, R, s.n, reserved);
    } else if (!rc) printf("half %.3f shell %.1f\n", H, R);
    zarr_close(c0);
    patches_free(&s);
    return rc;
}
ULTRA_CMD(band, band_cmd, "recto-surface band + side targets from traced patches: band --patches FILE.apt --ct GROUP [--level L --out GROUP.zarr --saw-reserved 0|1] (docs/ATLAS.txt)");

/* ---- test: a plane mesh ---- */
int test_band(void)
{
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)
    /* a tilted plane z = 32 + 0.25 (x - 30) over x, y in [10, 50], nodes 2 apart, patch edge at x = 10 and 50 */
    patch q = {"plane", 21, 21, calloc(21 * 21 * 3, sizeof(float))};
    CHECK(q.p);
    for (int r = 0; r < 21; r++)
        for (int c = 0; c < 21; c++) {
            float *v = q.p + ((size_t)r * 21 + c) * 3;
            v[0] = 10 + 2 * c, v[1] = 10 + 2 * r, v[2] = 32 + .25f * (v[0] - 30);
        }
    const int64_t n[3] = {64, 64, 64}, o[3] = {0, 0, 0};
    uint8_t *buf = calloc(64 * 64 * 64, 1), *side = calloc(64 * 64 * 64, 1), *ct = calloc(64 * 64 * 64, 1);
    CHECK(buf && side && ct);
    /* the grid normal here: cross(column step, row step) = (2, 0, .5) x (0, 2, 0) = (-1, 0, 4) / ..., it points to +z */
    const double cs = 1 / sqrt(1 + .25 * .25);   /* perpendicular distance per unit z offset */
    /* a synthetic CT with the body on the -z side: a bright face (120) within 1.5 voxels, body 90 behind it, gap 60 in front */
    for (int z = 0; z < 64; z++)
        for (int y = 0; y < 64; y++)
            for (int x = 0; x < 64; x++) {
                const double d = (z - (32 + .25 * (x - 30))) * cs;          /* signed along the +z grid normal */
                ct[((size_t)z * 64 + y) * 64 + x] = (uint8_t)(fabs(d) <= 1.5 ? 120 : d < 0 ? 90 : 60);
            }
    double A = 0;
    const int used = patch_side(&q, (const int[4]){0, 21, 0, 21}, ct, o, n, &A);
    printf("  side: A = %.1f from %d nodes\n", A, used);
    CHECK(used >= 10 && A < -25 && A > -35);                                  /* mean(+3..+5) 60 - mean(-3..-5) 90 = -30 */
    const int sigma = A > 0 ? -1 : 1;                                          /* recto = gap = away from the body: +z */
    CHECK(sigma == 1);
    raster_patch(&q, 0, 5, o, n, buf, side, sigma);
    int bad = 0, band = 0, shell = 0, out = 0, wrongside = 0;
    for (int z = 0; z < 64; z++)
        for (int y = 0; y < 64; y++)
            for (int x = 0; x < 64; x++) {
                const size_t i = ((size_t)z * 64 + y) * 64 + x;
                const uint8_t t = buf[i];
                if (x < 12 || x > 48 || y < 12 || y > 48) { if (x < 8 || x > 52 || y < 8 || y > 52) bad += t != 0; continue; }   /* near the patch edge the foot point may leave the mesh */
                if (x < 14 || x > 46 || y < 14 || y > 46) continue;
                const double sd = (z - (32 + .25 * (x - 30))) * cs, d = fabs(sd);
                if (d > 5.6) { bad += t != 0; out++; }
                else if (d < 4.4) {
                    if (t == 0) { bad++; continue; }
                    bad += fabs((t - 1) / 2. - d) > 0.3 + 1e-9;
                    if (d <= 2) band++; else shell++;
                    if (d > 0.7) wrongside += side[i] != (sd > 0 ? 1 : 2);   /* +z is the recto (gap) side */
                }
            }
    printf("  plane: %d band voxels, %d shell voxels, %d outside, %d wrong, %d wrong side\n", band, shell, out, bad, wrongside);
    CHECK(bad == 0 && band > 1000 && shell > 1500 && out > 1000 && wrongside == 0);
    /* an unknown side (sigma 0) writes side 0 */
    memset(buf, 0, 64 * 64 * 64), memset(side, 9, 64 * 64 * 64);
    raster_patch(&q, 0, 5, o, n, buf, side, 0);
    CHECK(side[((size_t)34 * 64 + 30) * 64 + 30] == 0);
    /* nothing beyond the patch edge: the sheet goes on there */
    CHECK(buf[((size_t)32 * 64 + 30) * 64 + 3] == 0 && buf[((size_t)32 * 64 + 3) * 64 + 30] == 0);
    /* attributes: saw_reserved is a JSON boolean (true / false as asked), source_url and box_level0 are there and right */
    for (int rsv = 0; rsv < 2; rsv++) {
        char at[4096];
        band_attrs(at, sizeof at, "/x/PHerc0000/20250101000000-9um.zarr", (const int64_t[3]){100, 200, 300}, 9.362, 0, rsv, 1.7, 1.7, 5, 3, "prov");
        json *j = json_parse(at, strlen(at));
        CHECK(j);
        const json *r = json_get(j, "saw_reserved");
        CHECK(r && r->type == J_BOOL && (r->num != 0) == rsv);
        CHECK(!strcmp(json_str(json_get(j, "source_url"), ""), "/x/PHerc0000/20250101000000-9um.zarr"));
        CHECK(json_num(json_path(j, "box_level0.0.1"), 0) == 100 && json_num(json_path(j, "box_level0.2.1"), 0) == 300);
        json_free(j);
    }
    /* the reserved check: the plane patch (z 27..37, shell 5) on PHerc0191's prize volume (reserved from z 12652) is clear; moved up to z
       12650 it reaches the range (the shell too: 12648 + 5 > 12652); any z of a non-prize scan is clear */
    {
        patches ps = {&q, 1};
        char why[600];
        const char *gp = "/v/PHerc0191/volumes/20250821151635-7.91um.zarr";
        CHECK(!patches_reserved(&ps, gp, 5, why, sizeof why));
        for (int i = 0; i < 21 * 21; i++) q.p[i * 3 + 2] += 12648 - 32;
        CHECK(patches_reserved(&ps, gp, 5, why, sizeof why));
        printf("  reserved: %s\n", why);
        CHECK(!patches_reserved(&ps, "/v/PHerc0139/volumes/20250108000005-9um.zarr", 5, why, sizeof why));
    }
    free(buf), free(side), free(ct);
    free(q.p);
    return 0;
}
ULTRA_TEST(band);

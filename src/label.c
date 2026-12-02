/* ultra label: a training sample (ct, ink, dep) from a registered fragment label on a scan mesh; ultra audit: the band's raw-CT
   ink signal by depth. See docs/LABEL.md. Coordinates are (z, y, x) in voxels of the CT level; the mesh is in level-0 voxels. */
#include "ultra.h"
#include "label.h"
#include "json.h"
#include "norm.h"
#include "tiff.h"
#include "zarr.h"
#include <math.h>
#include "fp.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <zlib.h>

enum {
    CH = 128,            /* work chunk side */
    BLO = -32, BHI = 96, /* written band: quarter-voxels from the face, [-8, +24) voxels */
    NS = 69,             /* face profile samples t = -10 + 0.5 i (voxels from the mesh along the papyrus normal) */
    MARGIN = 48,         /* CT box margin around the mesh, voxels: face <= +19.5, band < +24 */
};
#define NONE 0xFFFF
#define REACH(J) ((J)->reach > 1 ? (J)->reach : 1)

typedef struct { double px, ink, fpx, fink, wpx[5], zb[8][2]; int64_t n, nf; } rowstat;   /* wpx: no-face mm2 by find_face's why (1..4), [0]: CT 0 at the mesh point; zb: labelled, no-face mm2 by z eighth of the box */
typedef struct {
    const float *g[3]; int gw, gh; double s;       /* tifxyz x, y, z (level-0 voxels, < 0 unset); canvas px (r, c) = grid (c s, r s) */
    const uint8_t *lab, *msk; int W, H;            /* canvas */
    const uint8_t *ct; int64_t lo[3], n[3];        /* CT box at the level, origin lo */
    int level; double um0;                         /* level-0 voxel size */
    int side; double air, pap, iso;
    int reach;                                     /* --reach K (0 and 1: none): the mesh lies within K times the usual distance of the face */
    float *face;                                   /* per canvas px: face t, NAN = none */
    _Atomic(_Atomic uint16_t *) *work; int64_t nc[3];  /* per voxel: dist2 * 20 << 12 | ink << 8 | dep, min wins; NONE = untouched */
    rowstat *rs;
} job;

typedef struct { void (*fn)(int, void *); void *u; int n; atomic_int next; } pjob;
static void *pmain(void *a)
{
    pjob *j = a;
    for (int i; (i = atomic_fetch_add(&j->next, 1)) < j->n;) j->fn(i, j->u);
    return nullptr;
}
static void par(int n, void (*fn)(int, void *), void *u)
{
    pjob j = {fn, u, n};
    atomic_init(&j.next, 0);
    pthread_t t[64];
    int nt = ultra_threads();
    nt = nt < 1 ? 1 : nt > 64 ? 64 : nt;
    for (int i = 0; i < nt; i++) pthread_create(&t[i], nullptr, pmain, &j);
    for (int i = 0; i < nt; i++) pthread_join(t[i], nullptr);
}
static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static float tri(const job *J, double z, double y, double x)
{
    const int64_t *n = J->n;
    if (!fp_isfinite(z) || !fp_isfinite(y) || !fp_isfinite(x) || z < 0 || y < 0 || x < 0 || z > n[0] - 1 || y > n[1] - 1 || x > n[2] - 1) return 0;
    int64_t z0 = (int64_t)z, y0 = (int64_t)y, x0 = (int64_t)x;
    int64_t z1 = z0 + (z0 < n[0] - 1), y1 = y0 + (y0 < n[1] - 1), x1 = x0 + (x0 < n[2] - 1);
    float fz = (float)(z - z0), fy = (float)(y - y0), fx = (float)(x - x0);
    const uint8_t *c = J->ct;
#define V(a, b, d) (float)c[((a) * n[1] + (b)) * n[2] + (d)]
    float c00 = V(z0, y0, x0) + fx * (V(z0, y0, x1) - V(z0, y0, x0)), c01 = V(z0, y1, x0) + fx * (V(z0, y1, x1) - V(z0, y1, x0));
    float c10 = V(z1, y0, x0) + fx * (V(z1, y0, x1) - V(z1, y0, x0)), c11 = V(z1, y1, x0) + fx * (V(z1, y1, x1) - V(z1, y1, x0));
#undef V
    float a = c00 + fy * (c01 - c00), b = c10 + fy * (c11 - c10);
    return a + fz * (b - a);
}
static float tri_at(const job *J, const double P[3], const double N[3], double t)
{
    return tri(J, P[0] + t * N[0], P[1] + t * N[1], P[2] + t * N[2]);
}
static int masked_at(const job *J, const double P[3], const double N[3], double t)   /* nearest voxel 0 (the scan's mask) or outside the box */
{
    int64_t v[3];
    for (int d = 0; d < 3; d++) {
        v[d] = (int64_t)floor(P[d] + t * N[d] + 0.5);
        if (v[d] < 0 || v[d] >= J->n[d]) return 1;
    }
    return !J->ct[(v[0] * J->n[1] + v[1]) * J->n[2] + v[2]];
}

/* canvas px (r, c): point P (box coords at the level), unit normal N = side * du x dv, area in mm2; 0 when the grid cell is valid */
static int pn(const job *J, int r, int c, double P[3], double N[3], double *mm2)
{
    double gu = c * J->s, gv = r * J->s;
    int w = J->gw, h = J->gh, c0 = (int)gu, r0 = (int)gv;
    if (gu < 0 || gv < 0 || gu > w - 1 || gv > h - 1) return -1;
    if (c0 >= w - 1) c0 = w - 2;
    if (r0 >= h - 1) r0 = h - 2;
    double fu = gu - c0, fv = gv - r0, du[3], dv[3], sc = 1.0 / (1 << J->level);
    size_t i00 = (size_t)r0 * w + c0, i01 = i00 + 1, i10 = i00 + w, i11 = i10 + 1;
    for (int d = 0; d < 3; d++) {
        const float *A = J->g[2 - d];
        double a = A[i00], b = A[i01], e = A[i10], f = A[i11];
        if (a < 0 || b < 0 || e < 0 || f < 0) return -1;
        P[d] = ((1 - fv) * ((1 - fu) * a + fu * b) + fv * ((1 - fu) * e + fu * f) + 0.5) * sc - 0.5 - J->lo[d];
        du[d] = (1 - fv) * (b - a) + fv * (f - e);
        dv[d] = (1 - fu) * (e - a) + fu * (f - b);
    }
    N[0] = du[1] * dv[2] - du[2] * dv[1], N[1] = du[2] * dv[0] - du[0] * dv[2], N[2] = du[0] * dv[1] - du[1] * dv[0];
    double nl = sqrt(N[0] * N[0] + N[1] * N[1] + N[2] * N[2]);
    if (nl < 1e-12) return -1;
    for (int d = 0; d < 3; d++) N[d] *= J->side / nl;
    *mm2 = nl * J->s * J->s * J->um0 * J->um0 * 1e-6;
    return 0;
}

static int fcmp(const void *a, const void *b) { return fp_cmp(*(const float *)a, *(const float *)b); }
static double median(float *v, size_t n)
{
    qsort(v, n, sizeof *v, fcmp);
    return n ? v[n / 2] : NAN;
}

/* papyrus side from the mean CT profile along du x dv (t = -16 .. 16) over a subset of labelled columns; air and papyrus levels
   = medians at -16 .. -10 and +4 .. +10 voxels on the papyrus side; iso = their midpoint */
static int levels(job *J)
{
    int64_t nm = 0;
    for (size_t i = 0; i < (size_t)J->W * J->H; i++) nm += J->msk[i] > 127;
    int st = (int)sqrt(nm / 20000.0);
    st = st < 1 ? 1 : st;
    size_t nmax = ((size_t)J->H / st + 1) * ((size_t)J->W / st + 1), nc = 0;
    float *v = malloc(nmax * 33 * sizeof *v), *a = malloc(nmax * 7 * sizeof *a), *p = malloc(nmax * 7 * sizeof *p);
    double mean[33] = {0}, P[3], N[3], mm2;
    J->side = 1;
    for (int r = st / 2; r < J->H; r += st)
        for (int c = st / 2; c < J->W; c += st) {
            if (J->msk[(size_t)r * J->W + c] <= 127 || pn(J, r, c, P, N, &mm2)) continue;
            for (int t = -16; t <= 16; t++) mean[t + 16] += v[nc * 33 + t + 16] = tri_at(J, P, N, t * REACH(J));
            nc++;
        }
    if (!nc) {
        free(v), free(a), free(p);
        return -1;
    }
    double neg = 0, pos = 0;
    for (int t = 1; t <= 16; t++) neg += mean[16 - t], pos += mean[16 + t];
    J->side = pos > neg ? 1 : -1;
    for (size_t i = 0; i < nc; i++)
        for (int k = 0; k < 7; k++) a[i * 7 + k] = v[i * 33 + 16 - J->side * (10 + k)], p[i * 7 + k] = v[i * 33 + 16 + J->side * (4 + k)];
    J->air = median(a, nc * 7), J->pap = median(p, nc * 7), J->iso = (J->air + J->pap) / 2;
    printf("mean CT profile over %zu columns, t = -16..16 x %d voxels along du x dv:", nc, REACH(J));
    for (int t = 0; t < 33; t++) printf(" %.0f", mean[t] / nc);
    printf("\npapyrus side %+d, air %.1f, papyrus %.1f, iso %.1f\n", J->side, J->air, J->pap, J->iso);
    free(v), free(a), free(p);
    return J->pap > J->air + 10 ? 0 : -1;
}

static float gk[13];
/* first upward iso crossing of the smoothed profile with 1 voxel below and 2 voxels above it, t in [-6.5, 19.5]; NAN if none. The search
   stops at mask voxels (0): the crossing, its checks and their smoothing support lie in the first unmasked run of the profile.
   *why: NF_MASK if the profile touches the mask, else for no face NF_DARK (the searched profile stays below iso), NF_BRIGHT (stays at or
   above iso) or NF_OTHER (crossings that fail the checks), else 0 */
enum { NF_MASK = 1, NF_DARK, NF_BRIGHT, NF_OTHER, NF_N };
/* the search on samples t = c + K (-10 + 0.5 i): K = 1, c = 0 is the rule above. near < 0: the first crossing; else the crossing nearest
   sample `near` among samples i0..i1 */
static double face_scan(const job *J, const double P[3], const double N[3], int *why, double c, int K, int i0, int i1, int near)
{
    float raw[NS], g[NS];
    int lo = 0, hi = NS;
    for (int i = 0; i < NS; i++) {
        raw[i] = tri_at(J, P, N, c + K * (-10 + 0.5 * i));
        if (masked_at(J, P, N, c + K * (-10 + 0.5 * i))) {
            if (i == lo) lo++;
            else if (hi == NS) hi = i;
        }
    }
    *why = lo > 0 || hi < NS ? NF_MASK : 0;
    for (int i = 6; i < NS - 6; i++) {
        float s = 0;
        for (int k = 0; k < 13; k++) s += gk[k] * raw[i + k - 6];
        g[i] = s;
    }
    float iso = (float)J->iso, gmin = FLT_MAX, gmax = -FLT_MAX;
    double best = NAN;
    int bd = INT_MAX;
    i0 = i0 > lo + 8 ? i0 : lo + 8, i0 = i0 > 8 ? i0 : 8, i1 = i1 < hi - 10 ? i1 : hi - 10;
    for (int i = i0; i <= i1; i++) {
        if (g[i - 2] < iso && g[i - 1] < iso && g[i] >= iso && g[i + 1] >= iso && g[i + 2] >= iso && g[i + 3] >= iso) {
            const double t = c + K * (-10 + 0.5 * (i - 1) + 0.5 * (iso - g[i - 1]) / (g[i] - g[i - 1]));
            if (near < 0) return t;
            if (abs(i - near) < bd) bd = abs(i - near), best = t;
        }
        gmin = g[i] < gmin ? g[i] : gmin, gmax = g[i] > gmax ? g[i] : gmax;
    }
    if (!*why && fp_isnan(best)) *why = gmax < iso ? NF_DARK : gmin >= iso ? NF_BRIGHT : NF_OTHER;
    return best;
}
/* --reach K (a mesh made on another scan or coarser than this one: the face is up to K times as far from it): the same search on samples
   K times as far apart (t in [-6.5 K, 19.5 K], smoothing sigma K voxels, K voxels below and 2 K above), then the usual search within 2 K
   voxels of that crossing, the crossing nearest it; the coarse one where the fine search finds none */
static double find_face(const job *J, const double P[3], const double N[3], int *why)
{
    const int K = REACH(J);
    const double tc = face_scan(J, P, N, why, 0, K, 0, NS, -1);
    if (K == 1 || fp_isnan(tc)) return tc;
    int w2;
    const double tf = face_scan(J, P, N, &w2, tc, 1, 20 - 4 * K, 20 + 4 * K, 20);
    return fp_isnan(tf) ? tc : tf;
}

static _Atomic uint16_t *wchunk(job *J, size_t ci)
{
    _Atomic uint16_t *p = atomic_load(&J->work[ci]);
    if (p) return p;
    _Atomic uint16_t *q = malloc(sizeof(uint16_t) * CH * CH * CH);
    memset((void *)q, 0xFF, sizeof(uint16_t) * CH * CH * CH);
    if (atomic_compare_exchange_strong(&J->work[ci], &p, q)) return q;
    free((void *)q);
    return p;
}

/* one canvas row: face per labelled px, then the band samples every 0.25 voxel along the normal; each voxel keeps the sample nearest
   its centre, with the depth of the centre itself projected on that column's normal */
static void row(int r, void *u)
{
    job *J = u;
    rowstat *S = &J->rs[r];
    for (int c = 0; c < J->W; c++) {
        size_t i = (size_t)r * J->W + c;
        double P[3], N[3], a;
        J->face[i] = NAN;
        if (J->msk[i] <= 127 || pn(J, r, c, P, N, &a)) continue;
        int ink = J->lab[i] > 127;
        const int zb = (int)(8 * P[0] / J->n[0]) < 0 ? 0 : (int)(8 * P[0] / J->n[0]) > 7 ? 7 : (int)(8 * P[0] / J->n[0]);
        S->n++, S->px += a, S->ink += ink * a, S->zb[zb][0] += a;
        int why;
        double tf = find_face(J, P, N, &why);
        if (fp_isnan(tf)) {
            S->wpx[why] += a, S->wpx[0] += (why == NF_MASK && masked_at(J, P, N, 0)) * a, S->zb[zb][1] += a;
            continue;
        }
        J->face[i] = (float)tf;
        S->nf++, S->fpx += a, S->fink += ink * a;
        for (int k = BLO; k < BHI; k++) {
            double t = tf + k * 0.25, d2 = 0, dn = 0;
            int64_t v[3];
            int in = 1;
            for (int d = 0; d < 3; d++) {
                double q = P[d] + t * N[d];
                v[d] = (int64_t)floor(q + 0.5);
                in &= v[d] >= 0 && v[d] < J->n[d];
                d2 += (v[d] - q) * (v[d] - q), dn += (v[d] - q) * N[d];
            }
            if (!in) continue;
            long dep = LABEL_DEP0 + lround(k + 4 * dn);
            dep = dep < 1 ? 1 : dep > 255 ? 255 : dep;
            uint16_t w = (uint16_t)((int)(d2 * 20) << 12 | ink << 8 | (int)dep);
            _Atomic uint16_t *ch = wchunk(J, (size_t)(((v[0] / CH) * J->nc[1] + v[1] / CH) * J->nc[2] + v[2] / CH));
            _Atomic uint16_t *e = &ch[((v[0] % CH) * CH + v[1] % CH) * CH + v[2] % CH];
            uint16_t o = atomic_load_explicit(e, memory_order_relaxed);
            while (w < o && !atomic_compare_exchange_weak_explicit(e, &o, w, memory_order_relaxed, memory_order_relaxed));
        }
    }
}

static uint16_t work_at(const job *J, int64_t z, int64_t y, int64_t x)
{
    _Atomic uint16_t *ch = J->work[((z / CH) * J->nc[1] + y / CH) * J->nc[2] + x / CH];
    return ch ? ch[((z % CH) * CH + y % CH) * CH + x % CH] : NONE;
}

static int build(job *J)
{
    for (int k = 0; k < 13; k++) gk[k] = (float)exp(-(k - 6) * (k - 6) / 8.0);
    float gs = 0;
    for (int k = 0; k < 13; k++) gs += gk[k];
    for (int k = 0; k < 13; k++) gk[k] /= gs;
    if (levels(J)) return -1;
    for (int d = 0; d < 3; d++) J->nc[d] = (J->n[d] + CH - 1) / CH;
    J->work = calloc(J->nc[0] * J->nc[1] * J->nc[2], sizeof *J->work);
    J->face = malloc(sizeof(float) * J->W * J->H);
    J->rs = calloc(J->H, sizeof *J->rs);
    par(J->H, row, J);
    return 0;
}
static void unbuild(job *J)
{
    for (int64_t i = 0; i < J->nc[0] * J->nc[1] * J->nc[2]; i++) free((void *)J->work[i]);
    free(J->work), free(J->face), free(J->rs);
}

/* ---- overlays ---- */
static void pchunk(FILE *f, const char *type, const uint8_t *d, uint32_t n)
{
    uint8_t h[8] = {n >> 24, n >> 16, n >> 8, n, type[0], type[1], type[2], type[3]};
    uint32_t c = (uint32_t)crc32(crc32(0, h + 4, 4), d, n);
    uint8_t cb[4] = {c >> 24, c >> 16, c >> 8, c};
    fwrite(h, 1, 8, f), fwrite(d, 1, n, f), fwrite(cb, 1, 4, f);
}
static int png_rgb(const char *path, const uint8_t *px, int w, int h)
{
    size_t rl = (size_t)w * 3 + 1;
    uint8_t *raw = malloc(rl * h), ih[13] = {w >> 24, w >> 16, w >> 8, w, h >> 24, h >> 16, h >> 8, h, 8, 2, 0, 0, 0};
    for (int y = 0; y < h; y++) raw[y * rl] = 0, memcpy(raw + y * rl + 1, px + (size_t)y * w * 3, (size_t)w * 3);
    uLongf zn = compressBound(rl * h);
    uint8_t *z = malloc(zn);
    FILE *f = fopen(path, "wb");
    int bad = !f || compress2(z, &zn, raw, rl * h, 6) != Z_OK;
    if (!bad) {
        fwrite("\x89PNG\r\n\x1a\n", 1, 8, f);
        pchunk(f, "IHDR", ih, 13), pchunk(f, "IDAT", z, (uint32_t)zn), pchunk(f, "IEND", nullptr, 0);
    }
    bad |= f && fclose(f);
    free(raw), free(z);
    return bad ? -1 : 0;
}
static uint8_t gray(double v)
{
    double g = 1.5 * v;
    return (uint8_t)(g < 0 ? 0 : g > 255 ? 255 : g);
}
typedef struct { job *J; uint8_t *img; int w; } rjob;
static void render_row(int i, void *u)
{
    rjob *R = u;
    const job *J = R->J;
    for (int j = 0; j < R->w; j++) {
        int r = 4 * i + 2 < J->H ? 4 * i + 2 : J->H - 1, c = 4 * j + 2 < J->W ? 4 * j + 2 : J->W - 1;
        size_t k = (size_t)r * J->W + c;
        uint8_t *o = R->img + ((size_t)i * R->w + j) * 3;
        double P[3], N[3], a;
        if (pn(J, r, c, P, N, &a)) continue;
        double t0 = fp_isnan(J->face[k]) ? 0 : J->face[k], s = 0;
        for (int q = 1; q <= 4; q++) s += tri_at(J, P, N, t0 + 0.5 * q);
        uint8_t g = gray(s / 4);
        if (J->msk[k] > 127 && fp_isnan(J->face[k])) o[0] = o[1] = g / 2, o[2] = (uint8_t)(g / 2 + 100);
        else o[0] = o[1] = o[2] = g;
    }
}
/* slab render along the found face (+0.5 .. +2 voxels; mesh t = 0 where no face) at 4 canvas px per px: label mask outline yellow,
   no face tinted blue, ink label edges red */
static int render_slab(job *J, const char *path)
{
    int w = J->W / 4, h = J->H / 4;
    rjob R = {J, calloc((size_t)w * h * 3, 1), w};
    par(h, render_row, &R);
    uint8_t *ink = malloc((size_t)w * h), *msk = malloc((size_t)w * h);
    for (int i = 0; i < h; i++)
        for (int j = 0; j < w; j++) {
            size_t k = (size_t)(4 * i + 2 < J->H ? 4 * i + 2 : J->H - 1) * J->W + (4 * j + 2 < J->W ? 4 * j + 2 : J->W - 1);
            msk[(size_t)i * w + j] = J->msk[k] > 127;
            ink[(size_t)i * w + j] = J->lab[k] > 127 && msk[(size_t)i * w + j];
        }
#define EDGE(m) (m[k] && (!i || !m[k - w] || i == h - 1 || !m[k + w] || !j || !m[k - 1] || j == w - 1 || !m[k + 1]))
    for (int i = 0; i < h; i++)
        for (int j = 0; j < w; j++) {
            size_t k = (size_t)i * w + j;
            if (EDGE(msk)) R.img[k * 3] = R.img[k * 3 + 1] = 255, R.img[k * 3 + 2] = 0;
            else if (EDGE(ink)) R.img[k * 3] = 255, R.img[k * 3 + 1] = R.img[k * 3 + 2] = 0;
        }
#undef EDGE
    int rc = png_rgb(path, R.img, w, h);
    free(R.img), free(ink), free(msk);
    return rc;
}
/* slice ax at a through the box, and a 320 px crop around (ca, cb) at 2x: CT gray; written band blue-tinted; [-1, +2] voxels from the
   face red (ink) or green (no ink) */
static int slice(const job *J, int ax, int64_t at, int64_t ca, int64_t cb, const char *base, char tag)
{
    int A = ax ? 0 : 1, B = ax == 2 ? 1 : 2;
    int64_t h = J->n[A], w = J->n[B];
    uint8_t *img = malloc((size_t)w * h * 3);
    for (int64_t i = 0; i < h; i++)
        for (int64_t j = 0; j < w; j++) {
            int64_t v[3];
            v[ax] = at, v[A] = i, v[B] = j;
            uint8_t g = gray(J->ct[(v[0] * J->n[1] + v[1]) * J->n[2] + v[2]]), *o = img + (i * w + j) * 3;
            uint16_t s = work_at(J, v[0], v[1], v[2]);
            int q = (s & 255) - LABEL_DEP0;
            o[0] = o[1] = o[2] = g;
            if (s != NONE) o[2] = (uint8_t)(g * 3 / 4 + 64), o[0] = o[1] = (uint8_t)(g * 3 / 4);
            if (s != NONE && q >= -4 && q <= 8) o[0] = s >> 8 & 1 ? 255 : g / 3, o[1] = s >> 8 & 1 ? g / 3 : 255, o[2] = g / 3;
        }
    char p[4200];
    snprintf(p, sizeof p, "%s_%c.png", base, tag);
    int rc = png_rgb(p, img, (int)w, (int)h);
    enum { CS = 320 };
    uint8_t *cr = calloc(CS * CS * 12, 1);
    for (int i = 0; i < 2 * CS; i++)
        for (int j = 0; j < 2 * CS; j++) {
            int64_t y = ca - CS / 2 + i / 2, x = cb - CS / 2 + j / 2;
            if (y >= 0 && y < h && x >= 0 && x < w) memcpy(cr + ((size_t)i * 2 * CS + j) * 3, img + (y * w + x) * 3, 3);
        }
    snprintf(p, sizeof p, "%s_%cc.png", base, tag);
    rc |= png_rgb(p, cr, 2 * CS, 2 * CS);
    free(img), free(cr);
    return rc;
}
/* slices through the found face at the densest ink (64 x 64 level-2 window) */
static int slices(const job *J, const char *base)
{
    int w = J->W / 4, h = J->H / 4, W = 64, bi = -1, bj = -1;
    int64_t best = -1, *I = calloc((size_t)(w + 1) * (h + 1), sizeof *I);
    for (int i = 0; i < h; i++)
        for (int j = 0; j < w; j++) {
            size_t k = (size_t)(4 * i + 2) * J->W + 4 * j + 2;
            I[(size_t)(i + 1) * (w + 1) + j + 1] = (J->lab[k] > 127 && !fp_isnan(J->face[k])) + I[(size_t)i * (w + 1) + j + 1] +
                                                   I[(size_t)(i + 1) * (w + 1) + j] - I[(size_t)i * (w + 1) + j];
        }
    for (int i = 0; i + W <= h; i++)
        for (int j = 0; j + W <= w; j++) {
            int64_t s = I[(size_t)(i + W) * (w + 1) + j + W] - I[(size_t)i * (w + 1) + j + W] - I[(size_t)(i + W) * (w + 1) + j] + I[(size_t)i * (w + 1) + j];
            if (s > best && !fp_isnan(J->face[(size_t)(4 * (i + W / 2) + 2) * J->W + 4 * (j + W / 2) + 2])) best = s, bi = i + W / 2, bj = j + W / 2;
        }
    free(I);
    int64_t v[3] = {J->n[0] / 2, J->n[1] / 2, J->n[2] / 2};
    double P[3], N[3], a;
    if (bi >= 0 && !pn(J, 4 * bi + 2, 4 * bj + 2, P, N, &a)) {
        double t = J->face[(size_t)(4 * bi + 2) * J->W + 4 * bj + 2] + 1;
        for (int d = 0; d < 3; d++) v[d] = (int64_t)floor(P[d] + t * N[d] + 0.5);
    }
    printf("slices through box voxel (%ld, %ld, %ld)\n", v[0], v[1], v[2]);
    return slice(J, 0, v[0], v[1], v[2], base, 'z') | slice(J, 1, v[1], v[0], v[2], base, 'y') | slice(J, 2, v[2], v[0], v[1], base, 'x');
}

/* ---- ultra label ---- */
static float *read_f32(const char *dir, char k, int *w, int *h)
{
    char p[4200];
    snprintf(p, sizeof p, "%s/%c.tif", dir, k);
    tiff *t = tiff_open_file(p);
    tiff_page pi;
    float *g = nullptr;
    if (t && !tiff_page_info(t, 0, &pi) && pi.bits == 32 && pi.fmt == 3 && pi.spp == 1) {
        g = malloc((size_t)pi.w * pi.h * 4), *w = pi.w, *h = pi.h;
        if (tiff_read_page(t, 0, g)) free(g), g = nullptr;
    }
    if (t) tiff_close(t);
    if (!g) fprintf(stderr, "label: cannot read %s\n", p);
    return g;
}
static uint8_t *read_u8(const char *p, int w, int h)
{
    tiff *t = tiff_open_file(p);
    tiff_page pi;
    uint8_t *g = nullptr;
    if (t && !tiff_page_info(t, 0, &pi) && pi.bits == 8 && pi.spp == 1 && pi.w == w && pi.h == h) {
        g = malloc((size_t)w * h);
        if (tiff_read_page(t, 0, g)) free(g), g = nullptr;
    }
    if (t) tiff_close(t);
    if (!g) fprintf(stderr, "label: cannot read %s as a %d x %d u8 image\n", p, w, h);
    return g;
}
static void read_line(const char *p, char *out, size_t cap)
{
    FILE *f = fopen(p, "r");
    out[0] = 0;
    if (f && fgets(out, (int)cap, f)) out[strcspn(out, "\r\n")] = 0;
    if (f) fclose(f);
}
/* the commit of the checkout the executable was built in (<repo>/build/ultra), "unknown" if not found */
static void commit(char *out, size_t cap)
{
    char e[4096], p[4400], h[512];
    ssize_t n = readlink("/proc/self/exe", e, sizeof e - 1);
    snprintf(out, cap, "unknown");
    if (n <= 0) return;
    e[n] = 0;
    for (int k = 0; k < 2; k++)
        if (strrchr(e, '/')) *strrchr(e, '/') = 0;
    snprintf(p, sizeof p, "%s/.git/HEAD", e);
    read_line(p, h, sizeof h);
    if (!strncmp(h, "ref: ", 5)) snprintf(p, sizeof p, "%s/.git/%s", e, h + 5), read_line(p, h, sizeof h);
    if (strlen(h) == 40) snprintf(out, cap, "%s", h);
}

typedef struct { const job *J; int64_t cz, nz; uint8_t *bi, *bd; } wjob;
static void write_chunk(int c, void *u)   /* chunk (cz, c) of the work into the slab buffers */
{
    wjob *S = u;
    const job *J = S->J;
    int64_t y0 = c / J->nc[2] * CH, x0 = c % J->nc[2] * CH;
    int64_t ny = J->n[1] - y0 < CH ? J->n[1] - y0 : CH, nx = J->n[2] - x0 < CH ? J->n[2] - x0 : CH;
    _Atomic uint16_t *ch = J->work[S->cz * J->nc[1] * J->nc[2] + c];
    for (int64_t z = 0; z < S->nz; z++)
        for (int64_t y = 0; y < ny; y++)
            for (int64_t x = 0; x < nx; x++) {
                uint16_t s = ch ? ch[(z * CH + y) * CH + x] : NONE;
                size_t k = ((size_t)z * J->n[1] + y0 + y) * J->n[2] + x0 + x;
                S->bi[k] = s == NONE ? LABEL_UNK : s >> 8 & 1 ? LABEL_INK : LABEL_NO;
                S->bd[k] = s == NONE ? 0 : (uint8_t)s;
            }
}
static int write_labels(const job *J, zarr *zi, zarr *zd)
{
    size_t sl = (size_t)CH * J->n[1] * J->n[2];
    wjob S = {J, 0, 0, malloc(sl), malloc(sl)};
    int rc = 0;
    for (; !rc && S.cz < J->nc[0]; S.cz++) {
        S.nz = J->n[0] - S.cz * CH < CH ? J->n[0] - S.cz * CH : CH;
        par((int)(J->nc[1] * J->nc[2]), write_chunk, &S);
        int64_t lo[3] = {S.cz * CH, 0, 0}, n[3] = {S.nz, J->n[1], J->n[2]};
        rc = zarr_write(zi, lo, n, S.bi) || zarr_write(zd, lo, n, S.bd);
    }
    free(S.bi), free(S.bd);
    return rc;
}

static int target_of(const char *normp, const char *source, norm_scan *ns);
static int set_target(const char *sp, const char *normp, const norm_scan *ns);
static int label(int argc, char **argv)
{
    const char *ct = nullptr, *mesh = nullptr, *labp = nullptr, *mskp = nullptr, *out = nullptr, *normp = nullptr;
    int level = 0, reach = 0;   /* reach 0: from the voxel size */
    const char *ctof = nullptr;
    for (int i = 1; i < argc; i += 2) {
        const char *k = argv[i], *v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (!v) goto usage;
        if (!strcmp(k, "--ct")) ct = v;
        else if (!strcmp(k, "--mesh")) mesh = v;
        else if (!strcmp(k, "--label")) labp = v;
        else if (!strcmp(k, "--mask")) mskp = v;
        else if (!strcmp(k, "--out")) out = v;
        else if (!strcmp(k, "--level")) level = atoi(v);
        else if (!strcmp(k, "--reach")) reach = atoi(v) > 1 ? atoi(v) : 1;
        else if (!strcmp(k, "--ct-of")) ctof = v;
        else if (!strcmp(k, "--norm")) normp = v;
        else goto usage;
    }
    if (!ct || !mesh || !labp || !mskp || !out || !normp || level < 0 || level > 5) goto usage;
    norm_scan ns;
    if (target_of(normp, ct, &ns)) return 1;
    double t0 = now();
    job J = {.level = level, .reach = reach};
    char p[4200];
    snprintf(p, sizeof p, "%s/meta.json", mesh);
    FILE *f = fopen(p, "rb");
    char m[65536];
    size_t mn = f ? fread(m, 1, sizeof m - 1, f) : 0;
    if (f) fclose(f);
    json *mj = json_parse(m, mn);
    J.s = json_num(json_at(json_get(mj, "scale"), 0), 0);
    json_free(mj);
    float *g[3] = {nullptr, nullptr, nullptr};
    int gw = 0, gh = 0, ok = J.s > 0;
    for (int k = 0; k < 3 && ok; k++) {
        int w, h;
        g[k] = read_f32(mesh, "xyz"[k], &w, &h);
        ok = g[k] && (!k || (w == gw && h == gh)) && w >= 2 && h >= 2;
        gw = w, gh = h;
    }
    if (!ok) {
        fprintf(stderr, "label: bad mesh %s\n", mesh);
        return 1;
    }
    J.g[0] = g[0], J.g[1] = g[1], J.g[2] = g[2], J.gw = gw, J.gh = gh;
    J.W = (int)nearbyint((gw - 1) / J.s) + 1, J.H = (int)nearbyint((gh - 1) / J.s) + 1;
    uint8_t *lab = read_u8(labp, J.W, J.H), *msk = read_u8(mskp, J.W, J.H);
    if (!lab || !msk) return 1;
    J.lab = lab, J.msk = msk;
    char url[4200], energy[16] = "unknown", mirror[4400];
    snprintf(url, sizeof url, "%s", ct);
    for (size_t n = strlen(url); n > 1 && url[n - 1] == '/';) url[--n] = 0;
    const char *kev = strstr(url, "keV");
    for (const char *e = kev; e && e > url && e[-1] >= '0' && e[-1] <= '9';) snprintf(energy, sizeof energy, "%.*s", (int)(kev - --e), e);
    const char *vc = strstr(url, "/volcomp/");
    snprintf(mirror, sizeof mirror, "%s%s", vc ? "https://dl.ash2txt.org/community-uploads/forrest/volcomp/" : "", vc ? vc + 9 : url);
    snprintf(p, sizeof p, "%s/%d", url, level);
    zarr *z = zarr_open(p, nullptr, 0);
    if (!z) return 1;
    const int64_t *shape = zarr_shape(z);
    double um = zarr_voxel_um(z);
    J.um0 = um / (1 << level);
    /* the search distances are voxels of the 8.64 um scans they were set on: on a finer level the same physical reach is K voxels per voxel */
    if (!reach) reach = um > 0 && lrint(8.64 / um) > 1 ? (int)lrint(8.64 / um) : 1;
    J.reach = reach;
    double mn3[3] = {DBL_MAX, DBL_MAX, DBL_MAX}, mx3[3] = {-DBL_MAX, -DBL_MAX, -DBL_MAX};
    for (size_t i = 0; i < (size_t)gw * gh; i++)
        for (int d = 0; d < 3 && g[0][i] >= 0 && g[1][i] >= 0 && g[2][i] >= 0; d++) {
            double v = (g[2 - d][i] + 0.5) / (1 << level) - 0.5;
            mn3[d] = v < mn3[d] ? v : mn3[d], mx3[d] = v > mx3[d] ? v : mx3[d];
        }
    for (int d = 0; d < 3; d++) {
        const int none = mn3[d] > mx3[d];   /* no mesh point in the volume: the seeds are as they were, and not cast */
        int64_t a = none ? 0 : (int64_t)floor(mn3[d]) - MARGIN * reach, b = none ? 0 : (int64_t)ceil(mx3[d]) + MARGIN * reach + 1;
        a = a < 0 ? 0 : a, b = b > shape[d] ? shape[d] : b;
        if (um <= 0 || b <= a) {
            fprintf(stderr, "label: the mesh misses %s (or no voxel size)\n", p);
            return 1;
        }
        J.lo[d] = a, J.n[d] = b - a;
    }
    size_t nv = (size_t)J.n[0] * J.n[1] * J.n[2];
    printf("CT %s %s, %g um, %s keV; box lo (%ld, %ld, %ld) n (%ld, %ld, %ld) = %.2f Gvox; canvas %d x %d\n", p, zarr_codec(z), um, energy,
           J.lo[0], J.lo[1], J.lo[2], J.n[0], J.n[1], J.n[2], nv / 1e9, J.W, J.H);
    printf("face search reach %d (8.64 um / voxel size, or --reach)\n", reach);
    char ctlink[4200] = "";
    if (ctof) {   /* another label on the same mesh piece: this sample's ct is that sample's (same level, same box), linked, not written again */
        char a[4300], zt[65536];
        snprintf(a, sizeof a, "%s/.zattrs", ctof);
        FILE *zf = fopen(a, "rb");
        const size_t zn = zf ? fread(zt, 1, sizeof zt - 1, zf) : 0;
        if (zf) fclose(zf);
        json *zj = json_parse(zt, zn);
        const json *bx = json_get(zj, "box");
        int same = zj && (int)json_num(json_get(zj, "level"), -1) == level;
        for (int d = 0; d < 3 && same; d++)
            same = (int64_t)json_num(json_at(json_at(bx, d), 0), -1) == J.lo[d] && (int64_t)json_num(json_at(json_at(bx, d), 1), -1) == J.lo[d] + J.n[d];
        json_free(zj);
        snprintf(a, sizeof a, "%s/ct", ctof);
        if (!same || !realpath(a, ctlink)) {
            fprintf(stderr, "label: --ct-of %s: not a sample of this level and box (the same mesh piece is needed)\n", ctof);
            return 1;
        }
    }
    uint8_t *ctb = malloc(nv);
    if (!ctb || zarr_read(z, J.lo, J.n, ctb)) {
        fprintf(stderr, "label: CT read failed\n");
        return 1;
    }
    J.ct = ctb;
    zarr_close(z);
    printf("read CT %.1f s\n", now() - t0);
    if (build(&J)) {
        fprintf(stderr, "label: no labelled column / no papyrus contrast\n");
        return 1;
    }
    rowstat T = {0};
    for (int r = 0; r < J.H; r++) {
        T.n += J.rs[r].n, T.nf += J.rs[r].nf, T.px += J.rs[r].px, T.ink += J.rs[r].ink, T.fpx += J.rs[r].fpx, T.fink += J.rs[r].fink;
        for (int k = 0; k < 8; k++) T.wpx[k % 5] += k < 5 ? J.rs[r].wpx[k] : 0, T.zb[k][0] += J.rs[r].zb[k][0], T.zb[k][1] += J.rs[r].zb[k][1];
    }
    int64_t nb = 0, ni = 0;
    for (int64_t c = 0; c < J.nc[0] * J.nc[1] * J.nc[2]; c++)
        for (size_t i = 0; J.work[c] && i < (size_t)CH * CH * CH; i++) {
            uint16_t s = J.work[c][i];
            nb += s != NONE, ni += s != NONE && s >> 8 & 1;
        }
    printf("labelled %ld px = %.2f mm2 (ink %.2f mm2); face found %ld px = %.1f %% = %.2f mm2 (ink %.2f mm2); band voxels %ld (ink %ld); %.1f s\n"
           "no face, mm2: profile reaches the mask (CT 0) %.2f (CT 0 at the mesh point itself %.2f), stays below iso %.2f, stays at or above iso %.2f, crossings fail the checks %.2f\n",
           T.n, T.px, T.ink, T.nf, 100.0 * T.nf / (T.n ? T.n : 1), T.fpx, T.fink, nb, ni, now() - t0, T.wpx[1], T.wpx[0], T.wpx[2], T.wpx[3], T.wpx[4]);
    printf("no face share by z eighth of the box (level-L z from %ld):", J.lo[0]);
    for (int k = 0; k < 8; k++) printf(" %ld: %.1f %% of %.1f mm2;", J.lo[0] + k * J.n[0] / 8, 100 * T.zb[k][1] / (T.zb[k][0] > 0 ? T.zb[k][0] : 1), T.zb[k][0]);
    printf("\n");
    char at[20000], cm[64];
    commit(cm, sizeof cm);
    int64_t s0 = 1 << level;
    snprintf(at, sizeof at,
             "{\"tool\": \"ultra label\", \"commit\": \"%s\", \"source_url\": \"%s/%d\", \"source_local\": \"%s/%d\", \"level\": %d,"
             " \"box\": [[%ld, %ld], [%ld, %ld], [%ld, %ld]], \"box_level0\": [[%ld, %ld], [%ld, %ld], [%ld, %ld]], \"voxel_size_um\": %.15g,"
             " \"energy_kev\": \"%s\", \"mesh\": \"%s\", \"label\": \"%s\", \"mask\": \"%s\", \"labelled_mm2\": %.4f, \"ink_mm2\": %.4f,"
             " \"face_mm2\": %.4f, \"face_ink_mm2\": %.4f, \"face_share\": %.5f, \"papyrus_side\": %d, \"air\": %.2f, \"papyrus\": %.2f,"
              " \"iso\": %.2f, \"no_face_mask_mm2\": %.4f, \"band_voxels\": [%d, %d],"
             " \"band_voxel_count\": %ld, \"band_ink_voxel_count\": %ld,"
             " \"encoding\": {\"ink\": \"0 no ink, 255 ink, 128 not labelled\", \"dep\": \"128 + 4 * depth of the voxel centre below the CT-found"
             " papyrus face along the mesh normal (voxels, + into papyrus), 0 = no face\"}}",
             cm, mirror, level, url, level, level, J.lo[0], J.lo[0] + J.n[0], J.lo[1], J.lo[1] + J.n[1], J.lo[2], J.lo[2] + J.n[2],
             J.lo[0] * s0, (J.lo[0] + J.n[0]) * s0, J.lo[1] * s0, (J.lo[1] + J.n[1]) * s0, J.lo[2] * s0, (J.lo[2] + J.n[2]) * s0, um, energy,
             mesh, labp, mskp, T.px, T.ink, T.fpx, T.fink, T.px > 0 ? T.fpx / T.px : 0.0, J.side, J.air, J.pap, J.iso, T.wpx[1], BLO / 4,
             BHI / 4, nb, ni);
    int rc = zarr_group_create(out, 0, at) || set_target(out, normp, &ns);
    const int ch[3] = {CH, CH, CH};
    zarr *zc, *zi, *zd;
    snprintf(p, sizeof p, "%s/ct", out);
    if (*ctlink) zc = nullptr, rc = rc || symlink(ctlink, p);
    else zc = rc ? nullptr : zarr_create(p, 0, J.n, ch, 1, um, nullptr);
    snprintf(p, sizeof p, "%s/ink", out), zi = rc ? nullptr : zarr_create(p, 0, J.n, ch, 1, um, nullptr);
    snprintf(p, sizeof p, "%s/dep", out), zd = rc ? nullptr : zarr_create(p, 0, J.n, ch, 1, um, nullptr);
    rc = rc || (!*ctlink && (!zc || zarr_write(zc, (int64_t[3]){0, 0, 0}, J.n, ctb))) || !zi || !zd || write_labels(&J, zi, zd);
    if (zc) zarr_close(zc);
    zarr_close(zi), zarr_close(zd);
    printf("%s %s%s%s, %.1f s\n", rc ? "FAILED writing" : "wrote", out, *ctlink ? ", ct linked to " : "", ctlink, now() - t0);
    char base[4200];
    snprintf(base, sizeof base, "%s", out);
    if (strlen(base) > 5 && !strcmp(base + strlen(base) - 5, ".zarr")) base[strlen(base) - 5] = 0;
    snprintf(p, sizeof p, "%s_slab.png", base);
    rc |= render_slab(&J, p) || slices(&J, base);
    printf("overlays %s_{slab,z,zc,y,yc,x,xc}.png, %.1f s\n", base, now() - t0);
    unbuild(&J);
    free(ctb), free(lab), free(msk), free(g[0]), free(g[1]), free(g[2]);
    return rc;
usage:
    fprintf(stderr, "usage: ultra label --ct VOLUME.zarr --mesh TIFXYZ --label TIF --mask TIF --norm SCAN.json --out SAMPLE.zarr [--level L] [--reach K] [--ct-of SAMPLE.zarr]\n");
    return 2;
}
ULTRA_CMD(label, label, "training sample from a registered fragment label: label --ct ZARR --mesh TIFXYZ --label TIF --mask TIF --norm SCAN.json --out SAMPLE.zarr [--level L] [--reach K] [--ct-of SAMPLE.zarr]");

/* ---- ultra audit: raw-CT AUC of ink vs no-ink voxels per 1-voxel depth bin from the found face ---- */
enum { AB0 = -6, AB1 = 12, NAB = AB1 - AB0 + 1 };
static double auc(const uint64_t *a, const uint64_t *b)   /* P(ink CT > no-ink CT), ties 1/2 */
{
    double na = 0, nb = 0, s = 0, below = 0;
    for (int v = 0; v < 256; v++) na += a[v], nb += b[v];
    for (int v = 0; v < 256; v++) s += a[v] * (below + 0.5 * b[v]), below += b[v];
    return na && nb ? s / (na * nb) : NAN;
}
static double hmean(const uint64_t *a)
{
    double n = 0, s = 0;
    for (int v = 0; v < 256; v++) n += a[v], s += (double)a[v] * v;
    return n ? s / n : NAN;
}
/* the label band: the run of depth bins around the AUC peak whose excess over 1/2 is at least half the peak's (full width at half maximum,
   no tuned number) */
static void band_of(const double *A, int pk, int *lo, int *hi)
{
    const double half = 0.5 + (A[pk] - 0.5) / 2;
    for (*lo = pk; *lo > 0 && A[*lo - 1] >= half;) --*lo;
    for (*hi = pk; *hi < NAB - 1 && A[*hi + 1] >= half;) ++*hi;
}
/* attributes "key": value (JSON text) into the sample group's .zattrs, each replacing an earlier one */
static int set_attrs(const char *sp, int n, const char *const *key, const char *const *val)
{
    char p[4200];
    snprintf(p, sizeof p, "%s/.zattrs", sp);
    FILE *f = fopen(p, "rb");
    char *t = calloc(1, 1 << 20);
    size_t len = f ? fread(t, 1, (1 << 20) - 1, f) : 0;
    if (f) fclose(f);
    for (int i = 0; i < n && len; i++) {
        char k[80];
        snprintf(k, sizeof k, "\"%s\":", key[i]);
        char *o = strstr(t, k);
        if (!o) continue;
        char *e = o + strlen(k);   /* past the value: a bracketed array, a string or a number */
        while (*e == ' ') e++;
        if (*e == '[') e = strchr(e, ']') + 1;
        else if (*e == '"') e = strchr(e + 1, '"') + 1;
        else e += strcspn(e, ",}");
        char *b = o;   /* from the separating comma before the key */
        while (b > t && (b[-1] == ' ' || b[-1] == ',')) b--;
        memmove(b, e, strlen(e) + 1);
    }
    char *e = strrchr(t, '}');
    if (!len || !e) {
        fprintf(stderr, "cannot read %s\n", p);
        free(t);
        return 1;
    }
    for (int i = 0; i < n; i++) e += snprintf(e, 4096, ", \"%s\": %s", key[i], val[i]);
    snprintf(e, 4, "}");
    f = fopen(p, "wb");
    int bad = !f || fputs(t, f) < 0;
    bad |= f && fclose(f);
    free(t);
    return bad;
}
static int set_band(const char *sp, int lo, int hi)
{
    char v[64];
    snprintf(v, sizeof v, "[%d, %d]", lo, hi);
    return set_attrs(sp, 1, (const char *[]){"band"}, (const char *const[]){v});
}

/* ---- ultra target: T_void, R_void and the scan's levels from the scan's `ultra norm` measurement (docs/LABEL.md) ---- */
/* R_void: the distance from material beyond which the blurred edge (a step of papyrus - air through a Gaussian of the scan's blur sigma)
   adds less than the scan's noise sigma: blur * z with 1 - Phi(z) = noise / (papyrus - air); no hand-set number */
static int rvoid_of(double air, double pap, double noise, double blur)
{
    double lo = 0, hi = 40;
    for (int i = 0; i < 100; i++) {
        const double m = (lo + hi) / 2;
        if (0.5 * erfc(m / M_SQRT2) > noise / (pap - air)) lo = m;
        else hi = m;
    }
    return (int)ceil(blur * hi);
}
/* the measurement of the scan the sample was cut from (its volume id in the JSON's file name) with an air/papyrus valley */
static int target_of(const char *normp, const char *source, norm_scan *ns)
{
    const char *v = strstr(source, "/volumes/"), *f = strrchr(normp, '/');
    char id[64];
    snprintf(id, sizeof id, "%.14s", v ? v + 9 : "");
    const int dls = v && !strncmp(v + 9, "dls-", 4);   /* a DLS store written by ultra resample (docs/SCANS.md): its name to ".zarr" stands for the volume id */
    if (dls) snprintf(id, sizeof id, "%.*s", (int)strcspn(v + 9, "/") - (strstr(v + 9, ".zarr") && strstr(v + 9, ".zarr") < v + 9 + strcspn(v + 9, "/") ? 5 : 0), v + 9);
    if ((strlen(id) != 14 && !dls) || !*id || !strstr(f ? f : normp, id)) {
        fprintf(stderr, "target: %s is not the measurement of %s (volume id %s)\n", normp, source, id);
        return 1;
    }
    if (norm_load(normp, ns)) {
        fprintf(stderr, "target: cannot read the measurement %s\n", normp);
        return 1;
    }
    if (!fp_isfinite(ns->tvoid) || !fp_isfinite(ns->air) || !fp_isfinite(ns->pap) || !fp_isfinite(ns->noise) || !fp_isfinite(ns->blur) ||   /* NaN: not measured */
        ns->pap <= ns->air || ns->noise <= 0 || ns->blur <= 0 || ns->tvoid < 0 || ns->tvoid > 255) {
        fprintf(stderr, "target: %s has no air/papyrus valley (T_void) or no levels; this scan cannot be a training sample yet\n", normp);
        return 1;
    }
    return 0;
}
static int set_target(const char *sp, const char *normp, const norm_scan *ns)
{
    char v[7][4200];
    const int tv = (int)lround(ns->tvoid), rv = rvoid_of(ns->air, ns->pap, ns->noise, ns->blur);
    snprintf(v[0], sizeof v[0], "%d", tv);
    snprintf(v[1], sizeof v[1], "%d", rv);
    snprintf(v[2], sizeof v[2], "%.2f", ns->air);
    snprintf(v[3], sizeof v[3], "%.2f", ns->pap);
    snprintf(v[4], sizeof v[4], "%.3f", ns->noise);
    snprintf(v[5], sizeof v[5], "%.3f", ns->blur);
    snprintf(v[6], sizeof v[6], "\"%s\"", normp);
    printf("%s: void_below %d, void_radius %d (blur %.3f, noise %.3f, papyrus - air %.2f), scan air %.2f papyrus %.2f, from %s\n", sp, tv, rv, ns->blur, ns->noise,
           ns->pap - ns->air, ns->air, ns->pap, normp);
    return set_attrs(sp, 7, (const char *[]){"void_below", "void_radius", "scan_air", "scan_papyrus", "scan_noise", "scan_blur", "norm"},
                     (const char *const[]){v[0], v[1], v[2], v[3], v[4], v[5], v[6]});
}
static int target(int argc, char **argv)
{
    const char *sp = nullptr, *normp = nullptr;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--sample")) sp = argv[i + 1];
        else if (!strcmp(argv[i], "--norm")) normp = argv[i + 1];
        else sp = nullptr, i = argc;
    }
    if (!sp || !normp || argc != 5) {
        fprintf(stderr, "usage: ultra target --sample SAMPLE.zarr --norm SCAN.json\n");
        return 2;
    }
    json *a = zarr_attrs(sp);
    const char *src = json_str(json_get(a, "source_url"), nullptr);
    norm_scan ns;
    const int r = !src || target_of(normp, src, &ns) || set_target(sp, normp, &ns);
    json_free(a);
    return r;
}
ULTRA_CMD(target, target, "T_void, R_void and the scan levels of a training sample from its scan's ultra norm JSON: target --sample SAMPLE.zarr --norm SCAN.json");

static int audit(int argc, char **argv)
{
    const char *sp = (argc == 3 || argc == 5) && !strcmp(argv[1], "--sample") ? argv[2] : nullptr;
    int fb[2], fixed = 0;
    if (sp && argc == 5) fixed = !strcmp(argv[3], "--band") && sscanf(argv[4], "%d:%d", &fb[0], &fb[1]) == 2 && fb[0] <= fb[1], sp = fixed ? sp : nullptr;
    if (!sp) {
        fprintf(stderr, "usage: ultra audit --sample SAMPLE.zarr [--band LO:HI]\n"
                        "  --band: write this band instead of the audit's own (pieces of one sheet take the band of the sheet's audit)\n");
        return 2;
    }
    char p[4200];
    zarr *z[3];
    for (int k = 0; k < 3; k++) {
        snprintf(p, sizeof p, "%s/%s", sp, (const char *[]){"ct", "ink", "dep"}[k]);
        if (!(z[k] = zarr_open(p, nullptr, 0))) return 1;
    }
    const int64_t *n = zarr_shape(z[0]);
    size_t sl = (size_t)CH * n[1] * n[2];
    uint8_t *b[3] = {malloc(sl), malloc(sl), malloc(sl)};
    uint64_t(*h)[2][256] = calloc(NAB, sizeof *h);
    int rc = 0;
    for (int64_t z0 = 0; !rc && z0 < n[0]; z0 += CH) {
        int64_t lo[3] = {z0, 0, 0}, bn[3] = {n[0] - z0 < CH ? n[0] - z0 : CH, n[1], n[2]};
        for (int k = 0; k < 3 && !rc; k++) rc = zarr_read(z[k], lo, bn, b[k]);
        for (size_t i = 0, e = (size_t)bn[0] * n[1] * n[2]; !rc && i < e; i++) {
            if (!b[2][i] || b[1][i] == LABEL_UNK) continue;
            int q = b[2][i] - LABEL_DEP0, k = (q + 2 + 4 * 64) / 4 - 64;
            if (k >= AB0 && k <= AB1) h[k - AB0][b[1][i] == LABEL_INK][b[0][i]]++;
        }
    }
    for (int k = 0; k < 3; k++) zarr_close(z[k]);
    if (rc) {
        fprintf(stderr, "audit: read failed\n");
        return 1;
    }
    printf("band audit %s: raw CT, ink vs no-ink voxels by depth below the found face (1-voxel bins, dep quarter-voxels [4k-2, 4k+1])\n", sp);
    printf("%6s %12s %12s %9s %9s %7s\n", "depth", "n_no_ink", "n_ink", "mean_no", "mean_ink", "AUC");
    double A[NAB];
    /* DLS samples (docs/LABEL.md, "DLS fragments"): the peak is looked for at the surface only, depths 0 .. the ESRF samples' band depth (+3 voxels of
       9.362 um) in this sample's voxels, because a traced label that follows the thick parts of a thin sheet has its largest AUC deep below the face */
    json *at = zarr_attrs(sp);
    const char *src = json_str(json_get(at, "source_url"), "");
    const double sum = json_num(json_get(at, "voxel_size_um"), 0);
    const int surf = strstr(src, "/volumes/dls-") && sum > 0, k0 = surf ? -AB0 : 0, k1 = surf ? (int)ceil(3 * 9.362 / sum) - AB0 : NAB - 1;
    json_free(at);
    int pk = k0;
    for (int k = 0; k < NAB; k++) {
        uint64_t a = 0, c = 0;
        for (int v = 0; v < 256; v++) a += h[k][1][v], c += h[k][0][v];
        A[k] = auc(h[k][1], h[k][0]);
        pk = k >= k0 && k <= k1 && k < NAB && A[k] > A[pk] ? k : pk;
        printf("%+6d %12lu %12lu %9.2f %9.2f %7.4f\n", k + AB0, c, a, hmean(h[k][0]), hmean(h[k][1]), A[k]);
    }
    free(h), free(b[0]), free(b[1]), free(b[2]);
    int lo, hi;
    band_of(A, pk, &lo, &hi);
    printf("label band: depth %+d .. %+d voxels (AUC excess over 1/2 at least half its peak %.4f at %+d); written to %s/.zattrs \"band\"\n", lo + AB0,
           hi + AB0, A[pk], pk + AB0, sp);
    if (fixed) printf("label band given: depth %+d .. %+d voxels written instead\n", fb[0], fb[1]);
    return fixed ? set_band(sp, fb[0], fb[1]) : set_band(sp, lo + AB0, hi + AB0);
}
ULTRA_CMD(audit, audit, "band audit of a training sample: audit --sample SAMPLE.zarr [--band LO:HI]");

/* analytic tilted plane: CT step at sd = 0 (tanh), mesh 3 voxels into the air with du x dv pointing to the air; dep must equal the
   signed distance to within a quarter voxel, the band must be filled over sd in [-8, 24) under the mask, nothing elsewhere */
int test_label(void)
{
    enum { B = 80, G = 9 };
    const double c0[3] = {30, 40, 40}, sp = 2.4;
    double nv[3] = {1, 0.3, -0.5}, nl = sqrt(1 + 0.09 + 0.25), u[3], v[3];
    for (int d = 0; d < 3; d++) nv[d] /= nl;
    u[0] = nv[1], u[1] = -nv[0], u[2] = 0;   /* n x (0, 0, 1) */
    nl = sqrt(u[0] * u[0] + u[1] * u[1]);
    u[0] /= nl, u[1] /= nl;
    v[0] = nv[1] * u[2] - nv[2] * u[1], v[1] = nv[2] * u[0] - nv[0] * u[2], v[2] = nv[0] * u[1] - nv[1] * u[0];   /* n x u, u x v = n */
    float *g[3];
    for (int k = 0; k < 3; k++) g[k] = malloc(sizeof(float) * G * G);
    for (int i = 0; i < G; i++)       /* row: along u; column: along v, so du x dv = v x u = -n */
        for (int j = 0; j < G; j++)
            for (int d = 0; d < 3; d++) g[2 - d][i * G + j] = (float)(c0[d] - 3 * nv[d] + (i - 4) * sp * u[d] + (j - 4) * sp * v[d]);
    uint8_t *ct = malloc(B * B * B);
    for (int z = 0; z < B; z++)
        for (int y = 0; y < B; y++)
            for (int x = 0; x < B; x++) {
                double sd = (z - c0[0]) * nv[0] + (y - c0[1]) * nv[1] + (x - c0[2]) * nv[2];
                ct[(z * B + y) * B + x] = (uint8_t)lround(100 + 80 * tanh(sd / 1.5));
            }
    job J = {.g = {g[0], g[1], g[2]}, .gw = G, .gh = G, .s = 0.2, .W = 41, .H = 41, .ct = ct, .n = {B, B, B}, .um0 = 8};
    uint8_t lab[41 * 41], msk[41 * 41];
    for (int i = 0; i < 41 * 41; i++) lab[i] = i % 41 < 20 ? 255 : 0, msk[i] = i / 41 < 4 ? 0 : 255;
    J.lab = lab, J.msk = msk;
    int bad = build(&J) || J.side != -1 || fabs(J.iso - 100) > 3;
    int64_t nlab = 0, nface = 0, wrong = 0, holes = 0, extra = 0, inkbad = 0, nw = 0;
    for (int r = 0; r < 41; r++) nlab += J.rs[r].n, nface += J.rs[r].nf;
    double emax = 0;
    for (int z = 0; z < B; z++)
        for (int y = 0; y < B; y++)
            for (int x = 0; x < B; x++) {
                double p[3] = {z - c0[0] + 3 * nv[0], y - c0[1] + 3 * nv[1], x - c0[2] + 3 * nv[2]}, sd = -3, a = 0, b = 0;
                for (int d = 0; d < 3; d++) sd += p[d] * nv[d], a += p[d] * u[d], b += p[d] * v[d];
                double r = (a / sp + 4) / 0.2, c = (b / sp + 4) / 0.2;
                uint16_t s = work_at(&J, z, y, x);
                if (s == NONE) {
                    holes += sd >= -7.5 && sd < 23.5 && r >= 6 && r <= 38 && c >= 2 && c <= 38;
                    continue;
                }
                nw++;
                double e = fabs(((s & 255) - LABEL_DEP0) / 4.0 - sd);
                emax = e > emax ? e : emax;
                wrong += e > 0.25;
                extra += sd < -8.87 || sd > 24.62 || r < 2.19 || r > 41.81 || c < -1.81 || c > 41.81;   /* a sample reaches 0.866 voxel = 1.8 px */
                inkbad += (c < 17 && !(s >> 8 & 1)) || (c > 22 && (s >> 8 & 1));
            }
    printf("label test: side %+d iso %.2f; faces %ld / %ld px; written %ld voxels, dep max error %.3f voxel, >1/4: %ld, holes %ld, "
           "outside the band %ld, wrong ink %ld\n", J.side, J.iso, nface, nlab, nw, emax, wrong, holes, extra, inkbad);
    bad |= nface != nlab || nlab != 37 * 41 || wrong || holes || extra || inkbad || nw < 10000;
    /* the face search stops at the mask: CT 0 right in front of the face (sd < -1) leaves no face; CT 0 deep in the papyrus (sd > 6) does
       not matter */
    for (int cs = 0; cs < 2; cs++) {
        uint8_t *m = malloc(B * B * B);
        for (int z = 0; z < B; z++)
            for (int y = 0; y < B; y++)
                for (int x = 0; x < B; x++) {
                    double sd = (z - c0[0]) * nv[0] + (y - c0[1]) * nv[1] + (x - c0[2]) * nv[2];
                    m[(z * B + y) * B + x] = (cs ? sd > 6 : sd < -1) ? 0 : ct[(z * B + y) * B + x];
                }
        J.ct = m;
        int found = 0, mk = 0, n = 0;
        for (int r = 4; r < 41; r++)
            for (int c = 0; c < 41; c++) {
                double P[3], N[3], a;
                if (pn(&J, r, c, P, N, &a)) continue;
                int k;
                n++, found += !fp_isnan(find_face(&J, P, N, &k)), mk += k == NF_MASK;
            }
        printf("label test, mask %s: faces %d / %d, profiles touching the mask %d\n", cs ? "sd > 6" : "sd < -1", found, n, mk);
        bad |= mk != n || found != (cs ? n : 0);
        J.ct = ct;
        free(m);
    }
    int lo, hi;
    band_of((const double[NAB]){0.51, 0.5, 0.49, 0.44, 0.40, 0.46, 0.57, 0.59, 0.56, 0.54, 0.54, 0.6}, 7, &lo, &hi);
    bad |= lo != 6 || hi != 8;
    unbuild(&J);
    free(ct), free(g[0]), free(g[1]), free(g[2]);
    return bad;
}
ULTRA_TEST(label);

/* ultra target: R_void from the two fragment scans' measurements (2 and 2), attributes replaced in either spacing, wrong or valley-less
   measurements refused */
static int test_target(void)
{
    int bad = rvoid_of(55.57, 138.77, 0.434, 0.775) != 2 || rvoid_of(52.01, 134.23, 0.351, 0.642) != 2 || rvoid_of(50, 150, 1, 1.5) != 4;
    char d[96], g[160], j[160];
    snprintf(d, sizeof d, "/tmp/ultra_test_target.%d", (int)getpid());
    snprintf(g, sizeof g, "%s/s.zarr", d);
    snprintf(j, sizeof j, "%s/PHerc0343P__20250521134555-8.640um.json", d);
    mkdir(d, 0777);
    bad |= zarr_group_create(g, 0, "{\"source_url\":\"x/PHerc0343P/volumes/20250521134555-8.640um/0\",\"void_below\":80,\"void_radius\": 2, \"band\": [1, 3],\"z\":1}");
    FILE *f = fopen(j, "w");
    fprintf(f, "{\"scan\": \"s\", \"level_um\": 8.64, \"air\": {\"v\": 55.57}, \"papyrus\": {\"v\": 138.77}, \"noise\": {\"v\": 0.434}, \"blur\": {\"v\": 0.775}, \"tvoid\": {\"v\": 72.0}, \"window\": {\"lo\": -0.03, \"hi\": 0.145}}");
    fclose(f);
    char *av[] = {"target", "--sample", g, "--norm", j};
    bad |= target(5, av);
    json *a = zarr_attrs(g);
    bad |= !a || json_num(json_get(a, "void_below"), 0) != 72 || json_num(json_get(a, "void_radius"), 0) != 2 || json_num(json_get(a, "scan_air"), 0) != 55.57 ||
           json_num(json_get(a, "scan_blur"), 0) != 0.775 || json_num(json_at(json_get(a, "band"), 1), 0) != 3 || json_num(json_get(a, "z"), 0) != 1 ||
           strcmp(json_str(json_get(a, "norm"), ""), j);
    json_free(a);
    bad |= set_band(g, 2, 4) || target(5, av);   /* again: still one of each key */
    char p[200], x[160];
    snprintf(x, sizeof x, "%s/x.json", d);
    snprintf(p, sizeof p, "%s/.zattrs", g);
    f = fopen(p, "r");
    char t[4096] = {};
    bad |= !f || !fread(t, 1, sizeof t - 1, f);
    if (f) fclose(f);
    const char *k = strstr(t, "\"void_below\"");
    bad |= !k || strstr(k + 1, "\"void_below\"") || !strstr(t, "\"band\": [2, 4]") || strstr(t, "\"band\": [1, 3]");
    norm_scan ns;
    bad |= !target_of(x, "x/PHerc0343P/volumes/20250521134555-8.640um/0", &ns);   /* the JSON names another volume */
    snprintf(j, sizeof j, "%s/PHerc0500P2__20250820143440-9.362um.json", d);
    f = fopen(j, "w");
    fprintf(f, "{\"scan\": \"s\", \"level_um\": 8.64, \"air\": {\"v\": 52}, \"papyrus\": {\"v\": 134}, \"noise\": {\"v\": 0.3}, \"blur\": {\"v\": 0.6}, \"tvoid\": {\"v\": null}, \"window\": {\"lo\": -0.03, \"hi\": 0.145}}");
    fclose(f);
    bad |= !target_of(j, "x/PHerc0500P2/volumes/20250820143440-9.362um/0", &ns);   /* no valley */
    printf("target test: %s\n", bad ? "FAILED" : "R_void 2 and 2 on the fragment scans; attributes replaced; refusals");
    remove(p), remove(j);
    snprintf(j, sizeof j, "%s/PHerc0343P__20250521134555-8.640um.json", d);
    remove(j);
    snprintf(p, sizeof p, "%s/.zgroup", g), remove(p), remove(g), remove(d);
    return bad;
}
ULTRA_TEST(target);

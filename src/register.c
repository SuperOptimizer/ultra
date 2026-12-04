/* ultra register: the published 2-D infrared label canvas onto a scan mesh's canvas (port of fragir reg2d.py, warp_label.py,
   regmap.py). See docs/REGISTER.md. All 2-D work is at "level 2" = 4 canvas px per px. */
#include "ultra.h"
#include "register.h"
#include "json.h"
#include "png.h"
#include "tiff.h"
#include <fcntl.h>
#include <math.h>
#include "fp.h"
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>

typedef struct { int h, w; float *p; } img;
#define AT(a, y, x) (a).p[(size_t)(y) * (a).w + (x)]
static img mk(int h, int w) { return (img){h, w, calloc((size_t)h * w, sizeof(float))}; }

typedef struct { void (*fn)(int, void *); void *u; int n; atomic_int next; } job;
static void *worker(void *a)
{
    job *j = a;
    for (int i; (i = atomic_fetch_add(&j->next, 1)) < j->n;) j->fn(i, j->u);
    return nullptr;
}
static void par(int n, void (*fn)(int, void *), void *u)
{
    job j = {fn, u, n};
    atomic_init(&j.next, 0);
    pthread_t t[64];
    int nt = ultra_threads();
    nt = nt < 1 ? 1 : nt > 64 ? 64 : nt;
    for (int i = 0; i < nt; i++) ultra_spawn(&t[i], worker, &j, "register");
    for (int i = 0; i < nt; i++) pthread_join(t[i], nullptr);
}

static FILE *rep;
static int quiet;   /* the test: no per-level log */
static void say(const char *f, ...)
{
    va_list a;
    if (!quiet) va_start(a, f), vprintf(f, a), va_end(a);
    if (rep) va_start(a, f), vfprintf(rep, f, a), va_end(a);
    fflush(stdout);
}

static int dcmp(const void *a, const void *b) { return fp_cmp(*(const double *)a, *(const double *)b); }
static double pct(const double *v, int n, double q)   /* numpy percentile (linear); v is sorted in place */
{
    if (n <= 0) return NAN;
    qsort((void *)v, n, sizeof *v, dcmp);
    double r = q / 100 * (n - 1);
    int i = (int)r;
    return i + 1 < n ? v[i] + (r - i) * (v[i + 1] - v[i]) : v[n - 1];
}

/* ---- images: scipy gaussian_filter (reflect, truncate 4), DoG, pooling, bilinear ---- */
typedef struct { img a, o; const float *k; int r, dir; } gctx;
static int refl(int i, int n) { for (;;) { if (i < 0) i = -i - 1; else if (i >= n) i = 2 * n - i - 1; else return i; } }
static void gline(int i, void *u)
{
    gctx *c = u;
    int n = c->dir ? c->a.h : c->a.w;
    size_t s = c->dir ? (size_t)c->a.w : 1, b = c->dir ? (size_t)i : (size_t)i * c->a.w;
    for (int x = 0; x < n; x++) {
        float acc = 0;
        for (int t = -c->r; t <= c->r; t++) acc += c->k[t + c->r] * c->a.p[b + refl(x + t, n) * s];
        c->o.p[b + x * s] = acc;
    }
}
static img gauss(img a, double s)
{
    int r = (int)(4 * s + 0.5);
    float k[256];
    double z = 0;
    for (int t = -r; t <= r; t++) z += k[t + r] = (float)exp(-0.5 * t * t / (s * s));
    for (int t = 0; t <= 2 * r; t++) k[t] = (float)(k[t] / z);
    img m = mk(a.h, a.w), o = mk(a.h, a.w);
    gctx c = {a, m, k, r, 0};
    par(a.h, gline, &c);
    c = (gctx){m, o, k, r, 1};
    par(a.w, gline, &c);
    free(m.p);
    return o;
}
static img dog(img a, double s, double s2, int masked)
{
    img g1 = gauss(a, s), g2 = gauss(a, s2);
    for (size_t i = 0; i < (size_t)a.h * a.w; i++) g1.p[i] = masked && a.p[i] <= 0 ? 0 : g1.p[i] - g2.p[i];
    free(g2.p);
    return g1;
}
static img pool(img a, int P, int bin)   /* bin: pool (a > 0) instead of a */
{
    img o = mk(a.h / P, a.w / P);
    for (int y = 0; y < o.h * P; y++)
        for (int x = 0; x < o.w * P; x++) AT(o, y / P, x / P) += bin ? AT(a, y, x) > 0 : AT(a, y, x);
    for (size_t i = 0; i < (size_t)o.h * o.w; i++) o.p[i] /= P * P;
    return o;
}
static double bil0(const float *a, int h, int w, double y, double x)   /* scipy order 1, mode constant 0 */
{
    if (!fp_isfinite(y) || !fp_isfinite(x) || y < 0 || x < 0 || y > h - 1 || x > w - 1) return 0;
    int y0 = (int)y, x0 = (int)x, y1 = y0 + (y0 < h - 1), x1 = x0 + (x0 < w - 1);
    double fy = y - y0, fx = x - x0;
    return (1 - fy) * ((1 - fx) * a[(size_t)y0 * w + x0] + fx * a[(size_t)y0 * w + x1]) + fy * ((1 - fx) * a[(size_t)y1 * w + x0] + fx * a[(size_t)y1 * w + x1]);
}
static double bilc(img a, double y, double x)   /* scipy order 1, mode nearest */
{
    return bil0(a.p, a.h, a.w, fmin(fmax(y, 0), a.h - 1), fmin(fmax(x, 0), a.w - 1));
}

/* ---- the 2-D map: canvas level-2 px (v, u) -> mesh level-2 px (v + dz, u + dx) ---- */
typedef struct { int n; double (*K)[6]; double rad, g[2]; } pmap;   /* tiles (v, u, dz, dx, ncc, margin) */
static void pred(const pmap *m, double v, double u, double out[2])
{
    if (!m->n) { out[0] = m->g[0], out[1] = m->g[1]; return; }
    double A[3][5] = {0}, sw = 0, s0 = 0, s1 = 0, s2 = 2 * (m->rad / 2) * (m->rad / 2);
    int big = 0;
    for (int i = 0; i < m->n; i++) {
        const double *k = m->K[i], a[3] = {1, k[0] - v, k[1] - u};
        double w = exp(-(a[1] * a[1] + a[2] * a[2]) / s2) * k[4] + 1e-12;
        big += w > 1e-3, sw += w, s0 += w * k[2], s1 += w * k[3];
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) A[r][c] += w * a[r] * a[c];
            A[r][3] += w * a[r] * k[2], A[r][4] += w * a[r] * k[3];
        }
    }
    if (big < 6) { out[0] = s0 / sw, out[1] = s1 / sw; return; }
    /* local affine fit (weighted least squares), the intercept; the tiny ridge stands in for lstsq's minimum norm when the
       tiles are collinear */
    double ridge = 1e-9 * (A[1][1] + A[2][2]) + 1e-12;
    A[1][1] += ridge, A[2][2] += ridge;
    for (int c = 0; c < 3; c++) {
        int p = c;
        for (int r = c + 1; r < 3; r++) if (fabs(A[r][c]) > fabs(A[p][c])) p = r;
        for (int j = 0; j < 5; j++) { double t = A[c][j]; A[c][j] = A[p][j], A[p][j] = t; }
        for (int r = 0; r < 3; r++)
            if (r != c) { double f = A[r][c] / A[c][c]; for (int j = c; j < 5; j++) A[r][j] -= f * A[c][j]; }
    }
    out[0] = A[0][3] / A[0][0], out[1] = A[0][4] / A[0][0];
}

typedef struct { img Rp, Cp, Cv; int P, T, t, W; const pmap *pr; int (*vu)[2]; double (*out)[6]; uint8_t *ok; } lctx;
static void tile(int i, void *u)
{
    lctx *c = u;
    int v = c->vu[i][0], uu = c->vu[i][1], P = c->P, t = c->t, W = c->W, n2 = 2 * W + 1, tv = v / P, tu = uu / P, cnt = 0;
    double mean = 0, tt2 = 0;
    for (int y = 0; y < t; y++)
        for (int x = 0; x < t; x++) if (AT(c->Cv, tv + y, tu + x) > 0.5) cnt++, mean += AT(c->Cp, tv + y, tu + x);
    if (cnt < 0.4 * t * t) return;
    double p[2];
    pred(c->pr, v + c->T / 2.0, uu + c->T / 2.0, p);
    if (!fp_isfinite(p[0]) || !fp_isfinite(p[1]) || fabs(p[0]) >= 1e6 || fabs(p[1]) >= 1e6) return;
    int z0 = (int)nearbyint((v + p[0]) / P) - W, x0 = (int)nearbyint((uu + p[1]) / P) - W;
    if (z0 < 0 || x0 < 0 || z0 + t + 2 * W > c->Rp.h || x0 + t + 2 * W > c->Rp.w) return;
    mean /= cnt;
    float *tm = malloc(sizeof(float) * 2 * t * t), *mm = tm + t * t;
    double *cc = malloc(sizeof(double) * n2 * n2);
    for (int y = 0; y < t; y++)
        for (int x = 0; x < t; x++) {
            mm[y * t + x] = AT(c->Cv, tv + y, tu + x) > 0.5;
            tm[y * t + x] = (float)((AT(c->Cp, tv + y, tu + x) - mean) * mm[y * t + x]);
            tt2 += (double)tm[y * t + x] * tm[y * t + x];
        }
    int bi = 0;
    for (int a = 0; a < n2; a++)
        for (int b = 0; b < n2; b++) {
            double num = 0, s1 = 0, s2 = 0;
            for (int y = 0; y < t; y++) {
                const float *I = &AT(c->Rp, z0 + a + y, x0 + b), *tr = tm + y * t, *M = mm + y * t;
                float a1 = 0, a2 = 0, a3 = 0;
                for (int x = 0; x < t; x++) a1 += I[x] * tr[x], a2 += I[x] * M[x], a3 += I[x] * I[x] * M[x];
                num += a1, s1 += a2, s2 += a3;
            }
            cc[a * n2 + b] = num / sqrt(fmax(s2 - s1 * s1 / cnt, 1e-6) * tt2 + 1e-9);
            if (cc[a * n2 + b] > cc[bi]) bi = a * n2 + b;
        }
    int ia = bi / n2, ib = bi % n2;
    double pk = cc[bi], sec = -1, sy = 0, sx = 0;
    for (int a = 0; a < n2; a++)
        for (int b = 0; b < n2; b++) if ((a < ia - 4 || a > ia + 4 || b < ib - 4 || b > ib + 4) && cc[a * n2 + b] > sec) sec = cc[a * n2 + b];
    if (ia > 0 && ia < n2 - 1 && ib > 0 && ib < n2 - 1) {
        double dy = cc[bi - n2] - 2 * pk + cc[bi + n2], dx = cc[bi - 1] - 2 * pk + cc[bi + 1];
        sy = dy < 0 ? 0.5 * (cc[bi - n2] - cc[bi + n2]) / dy : 0;
        sx = dx < 0 ? 0.5 * (cc[bi - 1] - cc[bi + 1]) / dx : 0;
    }
    double *o = c->out[i];
    o[0] = v + c->T / 2.0, o[1] = uu + c->T / 2.0, o[2] = (z0 + ia + sy) * P - v, o[3] = (x0 + ib + sx) * P - uu, o[4] = pk, o[5] = pk - sec;
    c->ok[i] = 1;
    free(tm), free(cc);
}

static double median(double *v, int n) { return pct(v, n, 50); }
/* robust: keep tiles whose shift agrees with the median of their neighbours within rad (reg2d.py smooth) */
static int smooth(double (*M)[6], int n, double rad, double tol, double (*K)[6])
{
    double *a = malloc(sizeof(double) * n), *b = malloc(sizeof(double) * n);
    int nk = 0;
    for (int i = 0; i < n; i++) {
        int c = 0;
        for (int j = 0; j < n; j++)
            if (hypot(M[j][0] - M[i][0], M[j][1] - M[i][1]) < rad && M[j][5] > 0.03) a[c] = M[j][2], b[c++] = M[j][3];
        if (c >= 4 && M[i][5] > 0.03 && hypot(M[i][2] - median(a, c), M[i][3] - median(b, c)) < tol) memcpy(K[nk++], M[i], sizeof *K);
    }
    free(a), free(b);
    return nk;
}

/* whole-image NCC of the pooled canvas against the pooled render for every shift, 4 flips: the start guess */
typedef struct { img C, R; int f; double *best; } gsctx;
static void gshift(int i, void *u)
{
    gsctx *c = u;
    int dy = i / (c->C.w + c->R.w) - c->C.h, dx = i % (c->C.w + c->R.w) - c->C.w, cm = 0;
    double n = 0, sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
    for (int y = 0; y < c->C.h; y++)
        for (int x = 0; x < c->C.w; x++) {
            int yy = c->f & 1 ? c->C.h - 1 - y : y, xx = c->f & 2 ? c->C.w - 1 - x : x;
            double a = AT(c->C, yy, xx);
            if (a == 0) continue;
            cm++;
            int ry = y + dy, rx = x + dx;
            if (ry < 0 || rx < 0 || ry >= c->R.h || rx >= c->R.w || AT(c->R, ry, rx) == 0) continue;
            double b = AT(c->R, ry, rx);
            n++, sa += a, sb += b, saa += a * a, sbb += b * b, sab += a * b;
        }
    c->best[i] = n < 0.3 * cm ? -2 : (sab - sa * sb / n) / sqrt((saa - sa * sa / n) * (sbb - sb * sb / n) + 1e-12);
}

/* flip the top-left h x w of an image with row stride s (elements of es bytes): f & 1 rows, f & 2 columns */
static void flip(void *p, int h, int w, int s, size_t es, int f)
{
    if (!f) return;
    uint8_t *a = p, *t = malloc((size_t)h * w * es);
    for (int y = 0; y < h; y++) memcpy(t + (size_t)y * w * es, a + (size_t)y * s * es, w * es);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            memcpy(a + ((size_t)y * s + x) * es, t + ((size_t)(f & 1 ? h - 1 - y : y) * w + (f & 2 ? w - 1 - x : x)) * es, es);
    free(t);
}

typedef struct { int nv, nu, flip; float *dz, *dx; int nk; double (*K)[6]; double res50, res90, fl[4]; int ntile, nkept; } map2;   /* fl: the start NCC of each flip; ntile, nkept: pool 1's matched and kept tiles */
typedef struct { const pmap *pm; map2 *m; } dctx;
static void dense(int i, void *u)
{
    dctx *c = u;
    for (int j = 0; j < c->m->nu; j++) {
        double p[2];
        pred(c->pm, 16.0 * i, 16.0 * j, p);
        c->m->dz[(size_t)i * c->m->nu + j] = (float)p[0], c->m->dx[(size_t)i * c->m->nu + j] = (float)p[1];
    }
}

/* reg2d.py: R = the mesh render, C = the canvas reference (both level 2, 0 = no data). C is flipped in place to the chosen flip. */
static int reg2d(img R, img C, map2 *m, double pxum)
{
    const int GP = 32;
    img Cq0 = pool(C, GP, 0), Rq0 = pool(R, GP, 0), Cq = dog(Cq0, 1, 5, 1), Rq = dog(Rq0, 1, 5, 1);
    int ns = (Cq.h + Rq.h) * (Cq.w + Rq.w), bf = 0, bi = 0;
    double *sc = malloc(sizeof(double) * ns), bs = -3;
    for (int f = 0; f < 4; f++) {
        gsctx g = {Cq, Rq, f, sc};
        par(ns, gshift, &g);
        int k = 0;
        for (int i = 1; i < ns; i++) if (sc[i] > sc[k]) k = i;
        say("start search: flip %s ncc %.3f\n", (const char *[]){"none", "v", "u", "v+u"}[f], sc[k]);
        m->fl[f] = sc[k];
        if (sc[k] > bs) bs = sc[k], bf = f, bi = k;
    }
    free(sc), free(Cq0.p), free(Rq0.p), free(Cq.p), free(Rq.p);
    m->flip = bf;
    flip(C.p, C.h, C.w, C.w, sizeof(float), bf);
    pmap pm = {0, nullptr, 0, {GP * (double)(bi / (Cq.w + Rq.w) - Cq.h), GP * (double)(bi % (Cq.w + Rq.w) - Cq.w)}};
    say("start: flip %d, shift dz %.0f dx %.0f level-2 px\n", bf, pm.g[0], pm.g[1]);
    static const double L[4][7] = {{8, 1024, 256, 40, 1.0, 1200, 80}, {4, 512, 128, 24, 1.0, 600, 24}, {2, 256, 64, 16, 1.0, 400, 10}, {1, 128, 64, 10, 1.5, 300, 5}};
    double (*K)[6] = nullptr;
    for (int l = 0; l < 4; l++) {
        int P = (int)L[l][0], T = (int)L[l][1], st = (int)L[l][2], n = 0;
        img Rp0 = P > 1 ? pool(R, P, 0) : R, Cp0 = P > 1 ? pool(C, P, 0) : C;
        lctx c = {dog(Rp0, L[l][4], 5 * L[l][4], 1), dog(Cp0, L[l][4], 5 * L[l][4], 1), pool(C, P, 1), P, T, T / P, (int)L[l][3], &pm};
        if (P > 1) free(Rp0.p), free(Cp0.p);
        c.vu = malloc(sizeof(int[2]) * ((C.h / st + 1) * (C.w / st + 1)));
        for (int v = 0; v + T <= C.h; v += st)
            for (int u = 0; u + T <= C.w; u += st) c.vu[n][0] = v, c.vu[n++][1] = u;
        c.out = malloc(sizeof(double[6]) * (n + 1)), c.ok = calloc(n + 1, 1);
        par(n, tile, &c);
        int nm = 0;
        for (int i = 0; i < n; i++) if (c.ok[i]) memcpy(c.out[nm++], c.out[i], sizeof *c.out);
        double (*K2)[6] = malloc(sizeof(double[6]) * (nm + 1));
        int nk = smooth(c.out, nm, L[l][5], L[l][6], K2);
        free(c.Rp.p), free(c.Cp.p), free(c.Cv.p), free(c.vu), free(c.ok);
        if (nk < 3) { say("pool %d: %d tiles, kept %d: registration failed\n", P, nm, nk); free(c.out), free(K2), free(K); return 1; }
        double *a = malloc(sizeof(double) * nm), *b = malloc(sizeof(double) * nk), *z = malloc(sizeof(double) * nk), *x = malloc(sizeof(double) * nk);
        for (int i = 0; i < nm; i++) a[i] = c.out[i][4];
        for (int i = 0; i < nk; i++) b[i] = K2[i][4], z[i] = K2[i][2], x[i] = K2[i][3];
        say("pool %d tile %d: %d tiles, kept %d; ncc p50 %.3f kept p50 %.3f; shift z %.0f..%.0f (median %.1f) x %.0f..%.0f (median %.1f) level-2 px\n",
            P, T, nm, nk, median(a, nm), median(b, nk), pct(z, nk, 0), pct(z, nk, 100), median(z, nk), pct(x, nk, 0), pct(x, nk, 100), median(x, nk));
        free(a), free(b), free(z), free(x), free(c.out), free(K);
        m->ntile = nm, m->nkept = nk;   /* the last level's (pool 1) */
        K = K2, pm = (pmap){nk, K, L[l][5], {0, 0}};
    }
    m->nv = (C.h + 15) / 16, m->nu = (C.w + 15) / 16, m->K = K, m->nk = pm.n;
    m->dz = malloc(sizeof(float) * m->nv * m->nu), m->dx = malloc(sizeof(float) * m->nv * m->nu);
    dctx d = {&pm, m};
    par(m->nv, dense, &d);
    double *r = malloc(sizeof(double) * pm.n);
    for (int i = 0; i < pm.n; i++) {
        double p[2];
        pred(&pm, K[i][0], K[i][1], p);
        r[i] = hypot(K[i][2] - p[0], K[i][3] - p[1]);
    }
    m->res50 = pct(r, pm.n, 50), m->res90 = pct(r, pm.n, 90);
    say("final: kept-tile residual to the smooth map p50 %.1f um p90 %.1f um\n", m->res50 * pxum, m->res90 * pxum);
    free(r);
    return 0;
}

/* mesh level-2 px (16-px grid, nr x nc from 0) -> canvas level-2 px: inverse of the map by fixed-point iteration (warp_label.py) */
static void invgrid(const map2 *m, int nr, int nc, img *V, img *U)
{
    img dz = {m->nv, m->nu, m->dz}, dx = {m->nv, m->nu, m->dx};
    *V = mk(nr, nc), *U = mk(nr, nc);
    for (int i = 0; i < nr; i++)
        for (int j = 0; j < nc; j++) {
            double v = 16.0 * i, u = 16.0 * j;
            for (int k = 0; k < 12; k++) {
                double a = bilc(dz, v / 16, u / 16), b = bilc(dx, v / 16, u / 16);
                v = 16.0 * i - a, u = 16.0 * j - b;
            }
            AT(*V, i, j) = (float)v, AT(*U, i, j) = (float)u;
        }
}

/* ---- inputs: tifxyz mesh, CT box, transform ---- */
static json *jload(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    char *s = malloc(n + 1);
    rewind(f);
    n = (long)fread(s, 1, n, f);
    fclose(f);
    json *j = json_parse(s, n);
    free(s);
    return j;
}

typedef struct { int gh, gw, H, W; double sc; float *g[3], *ok; } mesh;
static int mesh_open(mesh *m, const char *dir)
{
    char p[4096];
    snprintf(p, sizeof p, "%s/meta.json", dir);
    json *j = jload(p);
    if (!j) return 1;
    m->sc = json_num(json_at(json_get(j, "scale"), 0), 0);
    json_free(j);
    for (int k = 0; k < 3; k++) {
        snprintf(p, sizeof p, "%s/%c.tif", dir, "xyz"[k]);
        tiff *t = tiff_open_file(p);
        tiff_page pi;
        if (!t || tiff_page_info(t, 0, &pi) || pi.bits != 32 || pi.fmt != 3 || pi.spp != 1) return 1;
        m->gh = pi.h, m->gw = pi.w, m->g[k] = malloc((size_t)pi.w * pi.h * 4);
        if (tiff_read_page(t, 0, m->g[k])) return 1;
        tiff_close(t);
    }
    if (m->sc <= 0) return 1;
    m->ok = malloc(sizeof(float) * m->gh * m->gw);
    for (size_t i = 0; i < (size_t)m->gh * m->gw; i++) m->ok[i] = m->g[0][i] > 0;
    m->H = (int)nearbyint((m->gh - 1) / m->sc) + 1, m->W = (int)nearbyint((m->gw - 1) / m->sc) + 1;
    return 0;
}
/* the surface at grid position (gy, gx): render_mesh.py's okf (bilinear valid > 0.999) and the bilinear point */
static int surf(const mesh *m, double gy, double gx, double S[3])
{
    if (bil0(m->ok, m->gh, m->gw, gy, gx) <= 0.999) return 0;
    for (int k = 0; k < 3; k++) S[k] = bil0(m->g[k], m->gh, m->gw, gy, gx);
    return 1;
}

typedef struct { const uint8_t *v; size_t len; int lo[3], n[3], level; } ctbox;
static int ct_open(ctbox *c, const char *path)
{
    json *j = jload(path);
    if (!j) return 1;
    for (int k = 0; k < 3; k++) c->lo[k] = (int)json_num(json_at(json_get(j, "lo"), k), 0), c->n[k] = (int)json_num(json_at(json_get(j, "n"), k), 0);
    c->level = (int)json_num(json_get(j, "level"), -1);
    int fd = open(json_str(json_get(j, "raw"), ""), O_RDONLY);
    json_free(j);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) || (size_t)st.st_size != (size_t)c->n[0] * c->n[1] * c->n[2] || c->level < 0) return 1;
    c->len = st.st_size, c->v = mmap(nullptr, c->len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    return c->v == MAP_FAILED;
}
static double ct_at(const ctbox *c, const double S[3])   /* S level-0 (x, y, z); trilinear, clamped to the box */
{
    double V = 1 << c->level, q[3];
    int i0[3], i1[3];
    for (int k = 0; k < 3; k++) {
        q[k] = fmin(fmax((S[2 - k] + 0.5) / V - 0.5 - c->lo[k], 0), c->n[k] - 1);
        i0[k] = (int)q[k], i1[k] = i0[k] + (i0[k] < c->n[k] - 1), q[k] -= i0[k];
    }
    double r = 0;
    for (int b = 0; b < 8; b++) {
        size_t z = b & 4 ? i1[0] : i0[0], y = b & 2 ? i1[1] : i0[1], x = b & 1 ? i1[2] : i0[2];
        r += (b & 4 ? q[0] : 1 - q[0]) * (b & 2 ? q[1] : 1 - q[1]) * (b & 1 ? q[2] : 1 - q[2]) * c->v[(z * c->n[1] + y) * c->n[2] + x];
    }
    return r;
}
typedef struct { const mesh *m; const ctbox *c; img R; } rctx;
static void rrow(int i, void *u)
{
    rctx *c = u;
    for (int j = 0; j < c->R.w; j++) {
        double S[3];
        AT(c->R, i, j) = surf(c->m, (i * 4 + 1.5) * c->m->sc, (j * 4 + 1.5) * c->m->sc, S) ? (float)ct_at(c->c, S) : 0;
    }
}

static double fnum(const json *a, int i) { return json_num(json_at(a, i), NAN); }
int xform_open(xform *x, const char *dir)
{
    char p[4096];
    snprintf(p, sizeof p, "%s/transform.json", dir);
    json *t = jload(p);
    snprintf(p, sizeof p, "%s/field.json", dir);
    json *f = jload(p);
    int bad = !t || !f;
    for (int r = 0; r < 3 && !bad; r++)
        for (int c = 0; c < 4; c++) x->T[r][c] = fnum(json_at(json_get(t, "transformation_matrix"), r), c);
    for (int k = 0; k < 3 && !bad; k++) x->n[k] = fp_int(fnum(json_get(f, "shape"), k), 1, 1 << 20, 0), x->o[k] = fnum(json_get(f, "origin_xyz"), k);
    x->h = bad ? 0 : json_num(json_get(f, "spacing"), 0);
    json_free(t), json_free(f);
    size_t n = bad ? 0 : (size_t)x->n[0] * x->n[1] * x->n[2] * 3;
    snprintf(p, sizeof p, "%s/field.f32", dir);
    FILE *fp = bad ? nullptr : fopen(p, "rb");
    x->D = malloc(sizeof(float) * (n + 1));
    bad = !fp || !n || fread(x->D, sizeof(float), n, fp) != n || x->h <= 0;
    for (int r = 0; r < 3 && !bad; r++)
        for (int c = 0; c < 4; c++) bad |= !fp_isfinite(x->T[r][c]) || !fp_isfinite(x->o[r]);   /* NaN: an entry the file does not have */
    if (fp) fclose(fp);
    return bad;
}
void xform_close(xform *x) { free(x->D); }
static void field(const xform *x, const double p[3], double d[3])
{
    double g[3];
    int i0[3], i1[3];
    for (int k = 0; k < 3; k++) {   /* k: x, y, z; grid axis 2 - k */
        int n = x->n[2 - k];
        g[k] = fmin(fmax((p[k] - x->o[k]) / x->h, 0), n - 1), i0[k] = (int)g[k], i1[k] = i0[k] + (i0[k] < n - 1), g[k] -= i0[k];
    }
    d[0] = d[1] = d[2] = 0;
    for (int b = 0; b < 8; b++) {
        size_t xi = b & 1 ? i1[0] : i0[0], yi = b & 2 ? i1[1] : i0[1], zi = b & 4 ? i1[2] : i0[2];
        double w = (b & 1 ? g[0] : 1 - g[0]) * (b & 2 ? g[1] : 1 - g[1]) * (b & 4 ? g[2] : 1 - g[2]);
        const float *D = x->D + ((zi * x->n[1] + yi) * x->n[2] + xi) * 3;
        for (int k = 0; k < 3; k++) d[k] += w * D[k];
    }
}
void xform_m2f(const xform *x, const double m[3], double p[3])
{
    double t[3], d[3];
    for (int r = 0; r < 3; r++) t[r] = x->T[r][0] * m[0] + x->T[r][1] * m[1] + x->T[r][2] * m[2] + x->T[r][3], p[r] = t[r];
    for (int it = 0; it < 8; it++) {
        field(x, p, d);
        for (int r = 0; r < 3; r++) p[r] = t[r] - d[r];
    }
}

int tif_write(const char *path, const void *px, int w, int h, int bits)
{
    FILE *f = fopen(path, "wb");
    if (!f) return 1;
    size_t row = (size_t)w * bits / 8;
    int rps = 64, ns = (h + rps - 1) / rps;
    uint32_t *off = malloc(8 * ns), *cnt = off + ns, pos = 8;
    uLong cap = compressBound(row * rps);
    uint8_t *buf = malloc(cap);
    fwrite("II*\0\0\0\0\0", 1, 8, f);
    for (int s = 0; s < ns; s++) {
        uLongf n = cap;
        int r = h - s * rps < rps ? h - s * rps : rps;
        compress2(buf, &n, (const uint8_t *)px + (size_t)s * rps * row, row * r, 6);
        fwrite(buf, 1, n, f);
        off[s] = pos, cnt[s] = (uint32_t)n, pos += (uint32_t)n;
    }
    if (pos & 1) fputc(0, f), pos++;
    fwrite(off, 4, 2 * (size_t)ns, f);
    uint32_t ao = pos, ac = pos + 4 * ns, ifd = pos + 8 * ns;
    const uint32_t e[10][3] = {{256, 4, w}, {257, 4, h}, {258, 3, bits}, {259, 3, 8}, {262, 3, 1}, {273, 4, ns > 1 ? ao : off[0]},
                               {277, 3, 1}, {278, 4, rps}, {279, 4, ns > 1 ? ac : cnt[0]}, {339, 3, bits == 32 ? 3 : 1}};
    uint16_t ne = 10;
    fwrite(&ne, 2, 1, f);
    for (int i = 0; i < 10; i++) {
        uint16_t tg[2] = {(uint16_t)e[i][0], (uint16_t)e[i][1]};
        uint32_t c = e[i][0] == 273 || e[i][0] == 279 ? ns : 1;
        fwrite(tg, 2, 2, f), fwrite(&c, 4, 1, f), fwrite(&e[i][2], 4, 1, f);
    }
    uint32_t z = 0;
    fwrite(&z, 4, 1, f);
    fseek(f, 4, SEEK_SET), fwrite(&ifd, 4, 1, f);
    int bad = ferror(f) | fclose(f) | (pos > 0xF0000000u);
    free(off), free(buf);
    return bad;
}

/* label / mask / layer PNG -> one channel (warp_label.py chan: RGB max, or alpha when RGB is all 0) */
static uint8_t *chan(const char *path, int *w, int *h)
{
    int ch;
    uint8_t *a = png_read(path, w, h, &ch);
    if (!a || ch == 1) return a;
    size_t n = (size_t)*w * *h;
    int nc = ch < 3 ? ch : 3, mx = 0;
    for (size_t i = 0; i < n; i++)
        for (int k = 0; k < nc; k++) mx = a[i * ch + k] > mx ? a[i * ch + k] : mx;
    for (size_t i = 0; i < n; i++) {
        uint8_t v = 0;
        for (int k = 0; k < nc; k++) v = a[i * ch + k] > v ? a[i * ch + k] : v;
        a[i] = !mx && ch == 4 ? a[i * 4 + 3] : v;
    }
    return realloc(a, n);
}

/* city-block distance to the nearest pixel with b[i] == val (outside the image counts as 0) */
static int *cdist(const uint8_t *b, int h, int w, int val)
{
    int *d = malloc(sizeof(int) * h * w);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            int o = val ? 1 << 28 : 1 + (y < x ? y : x), e = val ? 1 << 28 : (h - y < w - x ? h - y : w - x);
            int v = b[(size_t)y * w + x] == val ? 0 : o < e ? o : e;
            if (y && d[(size_t)(y - 1) * w + x] + 1 < v) v = d[(size_t)(y - 1) * w + x] + 1;
            if (x && d[(size_t)y * w + x - 1] + 1 < v) v = d[(size_t)y * w + x - 1] + 1;
            d[(size_t)y * w + x] = v;
        }
    for (int y = h - 1; y >= 0; y--)
        for (int x = w - 1; x >= 0; x--) {
            int *v = &d[(size_t)y * w + x];
            if (y < h - 1 && d[(size_t)(y + 1) * w + x] + 1 < *v) *v = d[(size_t)(y + 1) * w + x] + 1;
            if (x < w - 1 && d[(size_t)y * w + x + 1] + 1 < *v) *v = d[(size_t)y * w + x + 1] + 1;
        }
    return d;
}

/* full-res warp: mesh canvas px -> label canvas px (warp_label.py) */
typedef struct { const mesh *m; img V, U; const uint8_t *L, *M, *conf, *okg; int Wl, Hl, cw, ch, st; uint8_t *Lo, *Mo; } wctx;
static void wrow(int r, void *u)
{
    wctx *c = u;
    for (int x = 0; x < c->m->W; x++) {
        double r2 = (r + 0.5) / 4 - 0.5, c2 = (x + 0.5) / 4 - 0.5, v2 = bilc(c->V, r2 / 16, c2 / 16), u2 = bilc(c->U, r2 / 16, c2 / 16);
        double vf = (v2 + 0.5) * 4 - 0.5, uf = (u2 + 0.5) * 4 - 0.5, lw = 0;
        int vi = (int)floor(vf + 0.5), ui = (int)floor(uf + 0.5), ci = (int)floor(v2 + 0.5), cj = (int)floor(u2 + 0.5);
        if (vf >= 0 && uf >= 0 && vf <= c->Hl - 1 && uf <= c->Wl - 1) {
            int y0 = (int)vf, x0 = (int)uf, y1 = y0 + (y0 < c->Hl - 1), x1 = x0 + (x0 < c->Wl - 1);
            double fy = vf - y0, fx = uf - x0;
            const uint8_t *L = c->L;
            size_t W = c->Wl;
            lw = (1 - fy) * ((1 - fx) * L[y0 * W + x0] + fx * L[y0 * W + x1]) + fy * ((1 - fx) * L[y1 * W + x0] + fx * L[y1 * W + x1]);
        }
        int mw = vi >= 0 && ui >= 0 && vi < c->Hl && ui < c->Wl && c->M[(size_t)vi * c->Wl + ui] > 127;
        int cf = ci >= 0 && cj >= 0 && ci < c->ch && cj < c->cw && c->conf[(size_t)ci * c->cw + cj];
        int ok = c->okg[(size_t)(r / c->st) * c->m->gw + x / c->st];
        size_t o = (size_t)r * c->m->W + x;
        c->Mo[o] = mw && cf && ok ? 255 : 0;
        c->Lo[o] = c->Mo[o] && lw > 127 ? 255 : 0;
    }
}

/* the check (verify.py / xscan.py): 96-px tiles of the render vs the warped canvas reference, DoG(1, 6), best of +-6 px shifts */
typedef struct { img A, B, m; int (*ij)[2]; double (*o)[4]; } cctx;
static double ncc(img a, img b, int ia, int ja, int ib, int jb, int T)
{
    double sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0, n = (double)T * T;
    for (int y = 0; y < T; y++)
        for (int x = 0; x < T; x++) {
            double p = AT(a, ia + y, ja + x), q = AT(b, ib + y, jb + x);
            sa += p, sb += q, saa += p * p, sbb += q * q, sab += p * q;
        }
    return (sab - sa * sb / n) / sqrt((saa - sa * sa / n) * (sbb - sb * sb / n) + 1e-9);
}
static void ctile(int k, void *u)
{
    cctx *c = u;
    int i = c->ij[k][0], j = c->ij[k][1], by = 0, bx = 0;
    double best = -2;
    for (int dy = -6; dy <= 6; dy++)
        for (int dx = -6; dx <= 6; dx++) {
            double v = ncc(c->A, c->B, i, j, i + dy, j + dx, 96);
            if (v > best) best = v, by = dy, bx = dx;
        }
    c->o[k][0] = by, c->o[k][1] = bx, c->o[k][2] = best, c->o[k][3] = ncc(c->A, c->B, i, j, i, j, 96);
}

/* the acceptance gate: every measure at least as good as the worst registration in use, else the registration is refused (no inklabels_raw,
   mask_raw or tifxyz_raw; the label and mask go to *_rejected.tif for a look) unless --accept-low 1. The thresholds are the envelope of the
   two fragment registrations the labels come from (report.txt of /vesuvius/ultra/fragir/PHerc0343P-8.64um-116keV and
   PHerc0500P2-9.362um-113keV, the same numbers in every re-run on disk), each the worse of the two with half a printed digit of slack, since
   the reports print rounded values. Two accepted runs are all there is to measure: the gate sends anything outside them to the user, it does
   not say such a registration is wrong.
   - start NCC (the chosen flip's whole-image NCC): 0343P 0.703, 0500P2 0.615 -> at least 0.6145
   - start margin (the chosen flip's NCC over the best other flip's, the same images unrelated: the run's own chance level; a wrong flip
     reached 0.166 .. 0.254): 0343P 0.703 / 0.254 = 2.77, 0500P2 0.615 / 0.177 = 3.47 -> at least 0.7025 / 0.2545 = 2.76
   - kept-tile share at pool 1 (kept / matched tiles): 0343P 694 / 1064 = 0.652, 0500P2 3156 / 3790 = 0.833 -> at least 694 / 1064
   - check-tile NCC(DoG) p50 at the best shift: 0343P 0.522, 0500P2 0.682 -> at least 0.5215
   - kept-tile residual to the smooth map, p90: 0343P 27.7 um, 0500P2 21.6 um -> at most 27.75 um
   Returns the number of failed measures; why: their description */
typedef struct { double fl[4]; int flip, ntile, nkept; double chk50, res90um; } regq;
static int reg_gate(const regq *q, char *why, size_t cap)
{
    double run = -2;
    for (int f = 0; f < 4; f++) if (f != q->flip && q->fl[f] > run) run = q->fl[f];
    const double st = q->fl[q->flip], kept = q->ntile > 0 ? (double)q->nkept / q->ntile : 0;
    int n = 0;
    size_t k = 0;
    why[0] = 0;
#define GATE(bad, ...) do { if (bad) { n++; if (k < cap) k += (size_t)snprintf(why + k, cap - k, __VA_ARGS__); } } while (0)
    GATE(!(st >= 0.6145), "start NCC %.3f < 0.615; ", st);
    GATE(!(st >= 2.76 * run), "start NCC %.3f not 2.76x the best other flip's %.3f; ", st, run);
    GATE(!(kept >= 694.0 / 1064), "kept tiles %d of %d (%.3f) < 0.652; ", q->nkept, q->ntile, kept);
    GATE(!(q->chk50 >= 0.5215), "check NCC p50 %.3f < 0.522; ", q->chk50);
    GATE(!(q->res90um <= 27.75), "residual p90 %.1f um > 27.7 um; ", q->res90um);
#undef GATE
    return n;
}
/* the gate on the two fragments' own reports (both pass), a wrong flip that wins by a little, a sparse match, a loose map */
static int test_reggate(void)
{
    char w[512];
    const regq ok[2] = {{{0.703, 0.254, 0.181, 0.211}, 0, 1064, 694, 0.522, 27.7}, {{0.615, 0.171, 0.177, 0.166}, 0, 3790, 3156, 0.682, 21.6}};
    int bad = 0;
    for (int i = 0; i < 2; i++) bad |= reg_gate(&ok[i], w, sizeof w) != 0;
    const regq no[4] = {{{0.30, 0.26, 0.2, 0.2}, 0, 1000, 900, 0.6, 20}, {{0.7, 0.2, 0.2, 0.2}, 0, 1000, 400, 0.6, 20},
                        {{0.7, 0.2, 0.2, 0.2}, 0, 1000, 900, 0.40, 20}, {{0.7, 0.2, 0.2, 0.2}, 0, 1000, 900, 0.6, 40}};
    const int want[4] = {2, 1, 1, 1};
    for (int i = 0; i < 4; i++) {
        const int n = reg_gate(&no[i], w, sizeof w);
        printf("  reggate: case %d: %d failed (want %d): %s\n", i, n, want[i], w);
        bad |= n != want[i];
    }
    return bad;
}
ULTRA_TEST(reggate);

static int usage(void)
{
    fprintf(stderr, "usage: ultra register --label PNG --mask PNG --ref PNG --mesh TIFXYZ --mesh-um U --ct BOX.json --out DIR [--xform DIR --um U] [--accept-low 1]\n"
                    "  --accept-low 1: write the outputs although the acceptance gate refuses the registration (recorded in tifxyz_raw/meta.json)\n");
    return 2;
}

static int cmd_register(int argc, char **argv)
{
    static const char *key[] = {"--label", "--mask", "--ref", "--mesh", "--mesh-um", "--ct", "--out", "--xform", "--um", "--accept-low"};
    const char *a[10] = {0};
    for (int i = 1; i < argc; i += 2) {
        int k = 0;
        while (k < 10 && strcmp(argv[i], key[k])) k++;
        if (k == 10 || i + 1 >= argc) return usage();
        a[k] = argv[i + 1];
    }
    for (int k = 0; k < 7; k++) if (!a[k]) return usage();
    if (!a[7] != !a[8] || (a[9] && strcmp(a[9], "0") && strcmp(a[9], "1"))) return usage();
    const int acceptlow = a[9] && !strcmp(a[9], "1");
    double mum = atof(a[4]), pxum = 4 * mum;
    char p[4096];
    snprintf(p, sizeof p, "%s/tifxyz_raw", a[6]);
    mkdir(a[6], 0775), mkdir(p, 0775);
    {   /* an earlier run's outputs go first: a run that fails or is refused leaves none that ultra label could take */
        static const char *stale[] = {"inklabels_raw.tif", "mask_raw.tif", "inklabels_rejected.tif", "mask_rejected.tif", "tifxyz_raw/x.tif", "tifxyz_raw/y.tif",
                                      "tifxyz_raw/z.tif", "tifxyz_raw/meta.json"};
        char q[4200];
        for (int k = 0; k < 8; k++) snprintf(q, sizeof q, "%s/%s", a[6], stale[k]), unlink(q);
    }
    snprintf(p, sizeof p, "%s/report.txt", a[6]);
    rep = fopen(p, "w");
    mesh m;
    if (mesh_open(&m, a[3])) return fprintf(stderr, "register: cannot read the tifxyz %s\n", a[3]), 1;
    say("mesh %s: grid %d x %d, canvas %d x %d px\n", a[3], m.gw, m.gh, m.W, m.H);
    ctbox ct;
    if (ct_open(&ct, a[5])) {
        double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {-1e30, -1e30, -1e30}, S[3];
        for (int i = 0; i < m.H / 4; i++)
            for (int j = 0; j < m.W / 4; j++)
                if (surf(&m, (i * 4 + 1.5) * m.sc, (j * 4 + 1.5) * m.sc, S))
                    for (int k = 0; k < 3; k++) { double q = (S[k] + 0.5) / 4 - 0.5; lo[k] = fmin(lo[k], q), hi[k] = fmax(hi[k], q); }
        int l[3], n[3];
        for (int k = 0; k < 3; k++) l[k] = (int)floor(lo[2 - k]) - 24, l[k] = l[k] < 0 ? 0 : l[k], n[k] = (int)ceil(hi[2 - k]) + 24 - l[k];
        fprintf(stderr, "register: no CT box %s; the mesh needs (level 2, clamp hi to the level's shape, u8 raw z y x):\n"
                        "{\"raw\": \"PATH\", \"lo\": [%d, %d, %d], \"n\": [%d, %d, %d], \"level\": 2}\n", a[5], l[0], l[1], l[2], n[0], n[1], n[2]);
        return 1;
    }
    img R = mk(m.H / 4, m.W / 4);
    rctx rc = {&m, &ct, R};
    par(R.h, rrow, &rc);
    int Wl, Hl, w2, h2, w3, h3;
    uint8_t *L = chan(a[0], &Wl, &Hl), *M = chan(a[1], &w2, &h2), *F = chan(a[2], &w3, &h3);
    if (!L || !M || !F || w2 != Wl || h2 != Hl || w3 != Wl || h3 != Hl) return fprintf(stderr, "register: label / mask / ref missing or of different sizes\n"), 1;
    img C = mk(Hl / 4, Wl / 4), Mq = mk(Hl / 4, Wl / 4);
    for (int y = 0; y < C.h * 4; y++)
        for (int x = 0; x < C.w * 4; x++) AT(C, y / 4, x / 4) += F[(size_t)y * Wl + x] / 16.f, AT(Mq, y / 4, x / 4) += M[(size_t)y * Wl + x] / 16.f;
    for (size_t i = 0; i < (size_t)C.h * C.w; i++) C.p[i] = Mq.p[i] > 127 ? C.p[i] : 0;
    free(F), free(Mq.p);
    say("canvas %s: %d x %d px; reference %s\n", a[0], Wl, Hl, a[2]);
    map2 mp;
    if (reg2d(R, C, &mp, pxum)) return 1;
    flip(L, C.h * 4, C.w * 4, Wl, 1, mp.flip);   /* the pooled part, so canvas px stay on the level-2 lattice */
    flip(M, C.h * 4, C.w * 4, Wl, 1, mp.flip);

    /* matched-tile support: 128-px squares about each kept tile, closed by 160 px so rejected tiles inside the
       fragment are filled from the smooth map; only unmatched edge regions wider than that are dropped */
    int cw = Wl / 4 + 1, chh = Hl / 4 + 1, st = (int)nearbyint(1 / m.sc);
    uint8_t *conf = calloc((size_t)cw * chh, 1), *okg = calloc((size_t)m.gw * m.gh, 1);
    for (int k = 0; k < mp.nk; k++)
        for (int y = (int)mp.K[k][0] - 64 < 0 ? 0 : (int)mp.K[k][0] - 64; y < (int)mp.K[k][0] + 64 && y < chh; y++)
            for (int x = (int)mp.K[k][1] - 64 < 0 ? 0 : (int)mp.K[k][1] - 64; x < (int)mp.K[k][1] + 64 && x < cw; x++) conf[(size_t)y * cw + x] = 1;
    int *d = cdist(conf, chh, cw, 1);
    for (size_t i = 0; i < (size_t)cw * chh; i++) conf[i] = d[i] <= 160;
    free(d), d = cdist(conf, chh, cw, 0);
    for (size_t i = 0; i < (size_t)cw * chh; i++) conf[i] = d[i] > 160;
    free(d);
    for (int y = 0; y < m.gh; y++)
        for (int x = 0; x < m.gw; x++) {
            int ok = 1;
            for (int q = 0; q < 5; q++) {
                int yy = y + (q == 1) - (q == 2), xx = x + (q == 3) - (q == 4);
                ok &= yy >= 0 && xx >= 0 && yy < m.gh && xx < m.gw && m.g[0][(size_t)yy * m.gw + xx] > 0;
            }
            okg[(size_t)y * m.gw + x] = ok;
        }
    img V, U;
    invgrid(&mp, (int)ceil((m.H / 4.0 + 16) / 16), (int)ceil((m.W / 4.0 + 16) / 16), &V, &U);
    uint8_t *Lo = malloc((size_t)m.W * m.H), *Mo = malloc((size_t)m.W * m.H);
    wctx wc = {&m, V, U, L, M, conf, okg, Wl, Hl, cw, chh, st, Lo, Mo};
    par(m.H, wrow, &wc);
    size_t pm = 0, pl = 0, om = 0, ol = 0;
    for (size_t i = 0; i < (size_t)Wl * Hl; i++) pm += M[i] > 127, pl += L[i] > 127;
    for (size_t i = 0; i < (size_t)m.W * m.H; i++) om += Mo[i] > 0, ol += Lo[i] > 0;
    double mm2 = mum * mum / 1e6;
    say("published mask %.1f mm2 ink %.1f mm2 -> on the mesh: mask %.1f mm2, ink %.1f mm2 (at %.3f um per px)\n", pm * mm2, pl * mm2, om * mm2, ol * mm2, mum);
    /* check: render vs the warped canvas reference on the mesh's level-2 grid */
    img Bw = mk(R.h, R.w);
    for (int i = 0; i < R.h; i++)
        for (int j = 0; j < R.w; j++) AT(Bw, i, j) = (float)bil0(C.p, C.h, C.w, bilc(V, i / 16.0, j / 16.0), bilc(U, i / 16.0, j / 16.0));
    cctx cc = {dog(R, 1, 6, 0), dog(Bw, 1, 6, 0)};
    int nt = 0, T = 96;
    cc.ij = malloc(sizeof(int[2]) * (R.h / T + 1) * (R.w / T + 1)), cc.o = malloc(sizeof(double[4]) * (R.h / T + 1) * (R.w / T + 1));
    for (int i = 8; i < R.h - T - 8; i += T)
        for (int j = 8; j < R.w - T - 8; j += T) {
            int g = 0;
            for (int y = 0; y < T; y++)
                for (int x = 0; x < T; x++) g += AT(R, i + y, j + x) > 0 && AT(Bw, i + y, j + x) > 0;
            if (g >= 0.9 * T * T) cc.ij[nt][0] = i, cc.ij[nt++][1] = j;
        }
    par(nt, ctile, &cc);
    double *s0 = malloc(sizeof(double) * (nt + 1) * 3), *s1 = s0 + nt + 1, *sd = s1 + nt + 1;
    int in1 = 0;
    for (int k = 0; k < nt; k++) s0[k] = cc.o[k][3], s1[k] = cc.o[k][2], sd[k] = hypot(cc.o[k][0], cc.o[k][1]) * pxum, in1 += sd[k] <= pxum * 1.01;
    say("check vs the warped canvas: tiles %d (96 level-2 px); NCC(DoG) at zero shift p50 %.3f, best p50 %.3f; best-shift |d| p50 %.1f um p90 %.1f um; within 1 px %.0f %%\n",
        nt, pct(s0, nt, 50), pct(s1, nt, 50), pct(sd, nt, 50), pct(sd, nt, 90), nt ? 100.0 * in1 / nt : 0.0);
    say("map: kept tiles %d, residual p50 %.1f um p90 %.1f um, flip %d\n", mp.nk, mp.res50 * pxum, mp.res90 * pxum, mp.flip);
    /* the acceptance gate (reg_gate). Refused: the label and mask as *_rejected.tif, no inklabels_raw / mask_raw / tifxyz_raw, the overlay
       and report as usual, exit 3 */
    regq gq = {{mp.fl[0], mp.fl[1], mp.fl[2], mp.fl[3]}, mp.flip, mp.ntile, mp.nkept, 0, mp.res90 * pxum};
    gq.chk50 = nt ? pct(s1, nt, 50) : -2;
    char gwhy[1024];
    const int gfail = reg_gate(&gq, gwhy, sizeof gwhy), refuse = gfail && !acceptlow;
    if (gfail) say("acceptance gate: %s%s\n", gwhy, acceptlow ? "accepted by hand (--accept-low 1)" : "REFUSED: no inklabels_raw / mask_raw / tifxyz_raw written");
    else say("acceptance gate: passed (start NCC, start margin, kept tiles, check NCC, residual within the accepted registrations' envelope)\n");
    snprintf(p, sizeof p, "%s/%s.tif", a[6], refuse ? "inklabels_rejected" : "inklabels_raw");
    int bad = tif_write(p, Lo, m.W, m.H, 8);
    snprintf(p, sizeof p, "%s/%s.tif", a[6], refuse ? "mask_rejected" : "mask_raw");
    bad |= tif_write(p, Mo, m.W, m.H, 8);

    /* the output mesh: the mesh itself, or mapped to the coarse scan through the transform (regmap.py) */
    double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {-1e30, -1e30, -1e30};
    float *o[3];
    xform xf;
    if (!refuse && a[7] && xform_open(&xf, a[7])) return fprintf(stderr, "register: cannot read the transform %s\n", a[7]), 1;
    for (int k = 0; k < 3; k++) o[k] = malloc(sizeof(float) * m.gw * m.gh);
    for (size_t i = 0; !refuse && i < (size_t)m.gw * m.gh; i++) {
        double q[3] = {m.g[0][i], m.g[1][i], m.g[2][i]}, r[3];
        if (a[7] && q[0] > 0) xform_m2f(&xf, q, r);
        else memcpy(r, q, sizeof r);
        for (int k = 0; k < 3; k++) {
            o[k][i] = (float)(a[7] && q[0] <= 0 ? -1 : r[k]);
            if (q[0] > 0) lo[k] = fmin(lo[k], r[k]), hi[k] = fmax(hi[k], r[k]);
        }
    }
    for (int k = 0; k < 3; k++) {
        snprintf(p, sizeof p, "%s/tifxyz_raw/%c.tif", a[6], "xyz"[k]);
        if (!refuse) bad |= tif_write(p, o[k], m.gw, m.gh, 32);
        free(o[k]);
    }
    if (!refuse && a[7]) xform_close(&xf);
    snprintf(p, sizeof p, "%s/tifxyz_raw/meta.json", a[6]);
    FILE *mf = refuse ? nullptr : fopen(p, "w");
    const char *nm = strrchr(a[6], '/') && strrchr(a[6], '/')[1] ? strrchr(a[6], '/') + 1 : a[6];
    bad |= !refuse && (!mf || json_fprintf(mf, "{\"format\": \"tifxyz\", \"type\": \"seg\", \"uuid\": \"%s\", \"scale\": [%.17g, %.17g], \"bbox\": [[%.6f, %.6f, %.6f], [%.6f, %.6f, %.6f]], "
                                   "\"voxel_size_um\": %g, \"label_px_um\": %g, \"source\": \"ultra register: %s%s%s\", \"registration_gate\": \"%s%s\"}\n",
                               nm, m.sc, m.sc, lo[0], lo[1], lo[2], hi[0], hi[1], hi[2], a[7] ? atof(a[8]) : mum, mum, a[3], a[7] ? " through " : "", a[7] ? a[7] : "",
                               gfail ? "accepted by hand (--accept-low 1): " : "passed", gfail ? gwhy : "") < 0);
    if (mf) fclose(mf);

    /* label pixel size evidence: the mesh canvas px in 3-D, and the global affine scale canvas -> mesh */
    double *e = malloc(sizeof(double) * m.gw * m.gh * 2);
    int ne[2] = {0, 0};
    for (int dir = 0; dir < 2; dir++)
        for (int y = 0; y + dir < m.gh; y++)
            for (int x = 0; x + !dir < m.gw; x++) {
                size_t i = (size_t)y * m.gw + x, j = i + (dir ? m.gw : 1);
                if (m.g[0][i] > 0 && m.g[0][j] > 0)
                    e[(size_t)dir * m.gw * m.gh + ne[dir]++] = sqrt(pow(m.g[0][i] - m.g[0][j], 2) + pow(m.g[1][i] - m.g[1][j], 2) + pow(m.g[2][i] - m.g[2][j], 2)) * m.sc;
            }
    double eu = pct(e, ne[0], 50), ev = pct(e + (size_t)m.gw * m.gh, ne[1], 50), N[3][3] = {0}, B[3][2] = {0};
    free(e);
    for (int k = 0; k < mp.nk; k++) {
        double r[3] = {1, mp.K[k][0], mp.K[k][1]}, t[2] = {mp.K[k][0] + mp.K[k][2], mp.K[k][1] + mp.K[k][3]};
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) N[i][j] += r[i] * r[j];
            B[i][0] += r[i] * t[0], B[i][1] += r[i] * t[1];
        }
    }
    double det = N[0][0] * (N[1][1] * N[2][2] - N[1][2] * N[2][1]) - N[0][1] * (N[1][0] * N[2][2] - N[1][2] * N[2][0]) + N[0][2] * (N[1][0] * N[2][1] - N[1][1] * N[2][0]), A[2][2];
    for (int q = 0; q < 2; q++)
        for (int c = 1; c < 3; c++) {   /* Cramer: coefficient c of output q */
            double X[3][3];
            memcpy(X, N, sizeof X);
            for (int i = 0; i < 3; i++) X[i][c] = B[i][q];
            A[q][c - 1] = (X[0][0] * (X[1][1] * X[2][2] - X[1][2] * X[2][1]) - X[0][1] * (X[1][0] * X[2][2] - X[1][2] * X[2][0]) + X[0][2] * (X[1][0] * X[2][1] - X[1][1] * X[2][0])) / det;
        }
    say("mesh canvas px in 3-D (median edge / step): along u %.4f, along v %.4f mesh voxels = %.3f, %.3f um\n", eu, ev, eu * mum, ev * mum);
    say("global affine canvas -> mesh canvas: [[%.4f %.4f] [%.4f %.4f]] (v, u); area scale %.4f -> label px = %.3f um if the mesh px is %.3f um\n",
        A[0][0], A[0][1], A[1][0], A[1][1], sqrt(fabs(A[0][0] * A[1][1] - A[0][1] * A[1][0])), sqrt(fabs(A[0][0] * A[1][1] - A[0][1] * A[1][0])) * sqrt(eu * ev) * mum, sqrt(eu * ev) * mum);

    double *vals = malloc(sizeof(double) * R.h * R.w);
    int nv = 0;
    for (size_t i = 0; i < (size_t)R.h * R.w; i++) if (R.p[i] > 0) vals[nv++] = R.p[i];
    double q1 = pct(vals, nv, 1), q99 = pct(vals, nv, 99);
    uint8_t *ov = malloc((size_t)R.h * R.w), *l4 = calloc((size_t)R.h * R.w, 1);   /* l4: bit 0 ink, bit 1 mask in the 4 x 4 block */
    for (int y = 0; y < R.h * 4; y++)
        for (int x = 0; x < R.w * 4; x++) l4[(size_t)(y / 4) * R.w + x / 4] |= (Lo[(size_t)y * m.W + x] > 0) | (Mo[(size_t)y * m.W + x] > 0) << 1;
    for (int i = 0; i < R.h; i++)
        for (int j = 0; j < R.w; j++) {
            size_t k = (size_t)i * R.w + j;
            int edge = (l4[k] & 1) && (!i || !j || i == R.h - 1 || j == R.w - 1 || !(l4[k - 1] & l4[k + 1] & l4[k - R.w] & l4[k + R.w] & 1));
            double g = fmin(fmax((R.p[k] - q1) / (q99 - q1 + 1e-9), 0), 1) * 200;
            ov[k] = edge ? 255 : (uint8_t)(l4[k] & 2 ? g : g / 3);
        }
    free(l4);
    snprintf(p, sizeof p, "%s/overlay.png", a[6]);
    bad |= png_write_gray(p, ov, R.w, R.h);
    say(refuse ? "wrote %s/{inklabels_rejected.tif, mask_rejected.tif, overlay.png, report.txt}; registration refused\n" : "wrote %s/{inklabels_raw.tif, mask_raw.tif, tifxyz_raw/, overlay.png, report.txt}\n", a[6]);
    if (rep) fclose(rep), rep = nullptr;
    free(vals), free(ov), free(s0), free(cc.ij), free(cc.o), free(cc.A.p), free(cc.B.p), free(Bw.p), free(Lo), free(Mo), free(conf), free(okg);
    free(V.p), free(U.p), free(L), free(M), free(C.p), free(R.p), free(mp.dz), free(mp.dx), free(mp.K);
    munmap((void *)ct.v, ct.len);
    for (int k = 0; k < 3; k++) free(m.g[k]);
    free(m.ok);
    return bad ? 1 : refuse ? 3 : 0;
}
ULTRA_CMD(register, cmd_register, "infrared label canvas -> scan mesh canvas: register --label --mask --ref --mesh --mesh-um --ct --out [--xform --um]");

/* synthetic: a textured canvas seen through a known scale + smooth warp must be recovered */
int test_register(void)
{
    enum { N = 3072 };
    img C = mk(N, N), R = mk(N, N), n0 = mk(N, N);
    uint64_t s = 0x9E3779B97F4A7C15u;
    for (size_t i = 0; i < (size_t)N * N; i++) s ^= s << 13, s ^= s >> 7, s ^= s << 17, n0.p[i] = (float)((s >> 40) / 16777216.0 - 0.5);
    img n1 = gauss(n0, 1.5), n2 = gauss(n0, 12);
    double sd = 0;
    for (size_t i = 0; i < (size_t)N * N; i++) sd += (double)n1.p[i] * n1.p[i];
    sd = sqrt(sd / ((double)N * N));
    for (size_t i = 0; i < (size_t)N * N; i++) C.p[i] = (float)fmin(fmax(128 + 30 * n1.p[i] / sd + 600 * n2.p[i], 1), 255);
    /* mesh px p -> canvas px g(p) = c + 0.97 (p - c) + (20 sin(2 pi y / 6000), 15 cos(2 pi x / 5000)) + (35, -50) */
#define GV(y, x) (1536 + 0.97 * ((y) - 1536) + 20 * sin(2 * M_PI * (y) / 6000) + 35)
#define GU(y, x) (1536 + 0.97 * ((x) - 1536) + 15 * cos(2 * M_PI * (x) / 5000) - 50)
    for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++) AT(R, y, x) = (float)bil0(C.p, N, N, GV(y, x), GU(y, x));
    map2 mp;
    quiet = 1;
    int fail = reg2d(R, C, &mp, 1);
    quiet = 0;
    if (fail) return 1;
    img V, U;
    invgrid(&mp, N / 16, N / 16, &V, &U);
    double *e = malloc(sizeof(double) * N / 16 * N / 16), mx = 0;
    int n = 0;
    for (int i = 0; i < N / 16; i++)
        for (int j = 0; j < N / 16; j++) {
            double gv = GV(16.0 * i, 16.0 * j), gu = GU(16.0 * i, 16.0 * j);
            if (gv < 160 || gu < 160 || gv > N - 160 || gu > N - 160) continue;
            e[n] = hypot(AT(V, i, j) - gv, AT(U, i, j) - gu), mx = fmax(mx, e[n++]);
        }
    double p50 = pct(e, n, 50), p90 = pct(e, n, 90);
    printf("  register synthetic: %d grid points, error p50 %.3f p90 %.3f max %.3f px (tolerance p90 < 0.5, max < 2)\n", n, p50, p90, mx);
    int bad = mp.flip || !(fp_lt(p90, 0.5) && fp_lt(mx, 2));
    /* the transform's own worked example: moving_m -> fixed_p */
    xform xf;
    if (!xform_open(&xf, "/vesuvius/nas/volcomp/PHerc0343P/transforms/20260304131111_to_20250521134555")) {
        double mv[3] = {11336.3913, 7007.4931, 2270.0498}, fp[3] = {3749.13, 2640.70, 415.50}, q[3];
        xform_m2f(&xf, mv, q);
        double d = hypot(hypot(q[0] - fp[0], q[1] - fp[1]), q[2] - fp[2]);
        printf("  transform worked example: |m2f(moving_m) - fixed_p| = %.5f voxels\n", d);
        bad |= !fp_lt(d, 1e-3);
        xform_close(&xf);
    }
    const char *tp = "/tmp/ultra_test_reg.tif";
    uint8_t px[300 * 7];
    for (int i = 0; i < 300 * 7; i++) px[i] = (uint8_t)(i * 37);
    tiff *t = tif_write(tp, px, 300, 7, 8) ? nullptr : tiff_open_file(tp);
    uint8_t back[300 * 7];
    bad |= !t || tiff_read_page(t, 0, back) || memcmp(px, back, sizeof px);
    if (t) tiff_close(t);
    remove(tp);
    free(e), free(V.p), free(U.p), free(mp.dz), free(mp.dx), free(mp.K), free(C.p), free(R.p), free(n0.p), free(n1.p), free(n2.p);
    return bad;
}
ULTRA_TEST(register);

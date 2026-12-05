/* Scan equalisation: ultra eq (docs/NORM.md, "Equalisation"). See equal.h for the transform. */
#include "equal.h"
#include "json.h"
#include "norm.h"
#include "ultra.h"
#include "zarr.h"
#include <dirent.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

/* ---------------------------------------------------------------- the filter family ---------------------------------------------------------------- */

enum { KMAX = 64 };                 /* largest kernel radius: sigma up to 16 voxels */
static const double SMIN = 0.05;   /* below this a sampled Gaussian is the identity to 1e-80 */

/* taps k[0 .. 2R] of the sampled Gaussian, normalised to sum 1; returns R (0: identity) */
static int taps(double sig, float *k)
{
    if (sig < SMIN) { k[0] = 1; return 0; }
    int R = (int)ceil(4 * sig);
    if (R > KMAX) R = KMAX;
    double s = 0;
    for (int q = -R; q <= R; q++) s += exp(-0.5 * q * q / (sig * sig));
    for (int q = -R; q <= R; q++) k[q + R] = (float)(exp(-0.5 * q * q / (sig * sig)) / s);
    return R;
}
double eq_gauss_resp(double sig, double f)
{
    float k[2 * KMAX + 1];
    const int R = taps(sig, k);
    double r = 0;
    for (int q = -R; q <= R; q++) r += (double)k[q + R] * cos(2 * M_PI * f * q);
    return r;
}
double eq_resp(const eq_filter *e, double f) { return e->g * eq_gauss_resp(e->sb, f) * (1 + e->c * (1 - eq_gauss_resp(e->su, f))); }
int eq_radius(const eq_filter *e)
{
    float k[2 * KMAX + 1];
    return taps(e->sb, k) + (e->c != 0 ? taps(e->su, k) : 0);
}

/* out = in convolved with k along one axis; voxels outside the box contribute nothing (the caller divides by the same filter of the weights) */
static void conv_axis(const float *in, float *out, const int n[3], int ax, const float *k, int R)
{
    const size_t W = (size_t)n[2], HW = (size_t)n[1] * W, N = (size_t)n[0] * HW;
    memset(out, 0, N * sizeof(float));
    if (ax == 2) {
        for (size_t r = 0; r < (size_t)n[0] * (size_t)n[1]; r++) {
            const float *a = in + r * W;
            float *o = out + r * W;
            for (int q = -R; q <= R; q++) {
                const float w = k[q + R];
                const int x0 = q < 0 ? -q : 0, x1 = q > 0 ? n[2] - q : n[2];
                for (int x = x0; x < x1; x++) o[x] += w * a[x + q];
            }
        }
        return;
    }
    const int L = n[ax];                                  /* lines along z or y: whole rows (ax 1) or planes (ax 0) are added at once */
    const size_t step = ax == 1 ? W : HW, span = step, outer = N / (step * (size_t)L);
    for (size_t b = 0; b < outer; b++)
        for (int i = 0; i < L; i++) {
            float *o = out + b * step * (size_t)L + (size_t)i * step;
            for (int q = -R; q <= R; q++) {
                if (i + q < 0 || i + q >= L) continue;
                const float w = k[q + R], *a = in + b * step * (size_t)L + (size_t)(i + q) * step;
                for (size_t x = 0; x < span; x++) o[x] += w * a[x];
            }
        }
}
/* normalised Gaussian of v over the known voxels (m: 1 known, 0 unknown, as float); v must be 0 where m is 0. t, d: scratch. In place. */
static void nblur(float *v, const float *m, const int n[3], double sig, float *t, float *d)
{
    float k[2 * KMAX + 1];
    const int R = taps(sig, k);
    if (!R) return;
    const size_t N = (size_t)n[0] * (size_t)n[1] * (size_t)n[2];
    conv_axis(v, t, n, 2, k, R); conv_axis(t, v, n, 1, k, R); conv_axis(v, t, n, 0, k, R);   /* numerator in t */
    conv_axis(m, d, n, 2, k, R); conv_axis(d, v, n, 1, k, R); conv_axis(v, d, n, 0, k, R);   /* weights in d */
    for (size_t i = 0; i < N; i++) v[i] = m[i] != 0 ? t[i] / d[i] : 0;   /* a known voxel's weight holds its own tap: d > 0 */
}
int eq_apply(const eq_filter *e, const uint8_t *in, const int n[3], uint8_t *out)
{
    const size_t N = (size_t)n[0] * (size_t)n[1] * (size_t)n[2];
    if (e->sb < SMIN && e->c == 0) {   /* levels only */
        for (size_t i = 0; i < N; i++) {
            const double x = rint(e->g * in[i] + e->o);
            out[i] = in[i] ? (uint8_t)(x < 1 ? 1 : x > 255 ? 255 : x) : 0;
        }
        return 0;
    }
    float *v = malloc(N * sizeof(float)), *m = malloc(N * sizeof(float)), *t = malloc(N * sizeof(float)), *d = malloc(N * sizeof(float)), *u = nullptr;
    if (!v || !m || !t || !d) { free(v); free(m); free(t); free(d); return -1; }
    for (size_t i = 0; i < N; i++) { v[i] = in[i]; m[i] = in[i] != 0; }
    nblur(v, m, n, e->sb, t, d);
    if (e->c != 0) {
        u = malloc(N * sizeof(float));
        if (!u) { free(v); free(m); free(t); free(d); return -1; }
        memcpy(u, v, N * sizeof(float));
        nblur(u, m, n, e->su, t, d);
        const float c = (float)e->c;
        for (size_t i = 0; i < N; i++) v[i] += c * (v[i] - u[i]);
    }
    const float g = (float)e->g, o = (float)e->o;
    for (size_t i = 0; i < N; i++) {
        const float x = rintf(g * v[i] + o);
        out[i] = in[i] ? (uint8_t)(x < 1 ? 1 : x > 255 ? 255 : x) : 0;
    }
    free(v); free(m); free(t); free(d); free(u);
    return 0;
}

/* ---------------------------------------------------------------- edge profile and its transfer function ---------------------------------------------------------------- */

enum { EW = 10 };   /* least run of one class on each side of an edge: the unsharp halo of the recipe has settled by then (docs/NORM.md) */
void eq_esf_add(eq_esf *A, const uint8_t *v, int n, int T) { eq_esf_add_axes(A, nullptr, v, n, T); }
void eq_esf_add_axes(eq_esf *A, eq_esf ax3[3], const uint8_t *v, int n, int T)
{
    const ptrdiff_t st[3] = {1, n, (ptrdiff_t)n * n};
    for (int ax = 0; ax < 3; ax++) {
        const ptrdiff_t s = st[ax], s1 = st[(ax + 1) % 3], s2 = st[(ax + 2) % 3];
        for (int u = 1; u < n - 1; u++) for (int w = 1; w < n - 1; w++) {
            const uint8_t *L = v + u * s1 + w * s2;
            for (int i = EW - 1; i + EW < n; i++) {
                const int a = L[i * s], b = L[(i + 1) * s];
                if ((a < T) == (b < T) || !a || !b) continue;
                int ok = 1;
                for (int q = 0; q < EW && ok; q++) {
                    const int lo = L[(i - q) * s], hi = L[(i + 1 + q) * s];
                    ok = lo && hi && (lo < T) == (a < T) && (hi < T) == (b < T);
                }
                if (!ok) continue;
                const uint8_t *c0 = L + i * s, *c1 = c0 + s;
                const double g0 = 0.5 * ((c0[s] - c0[-s]) + (c1[s] - c1[-s])), g1 = 0.5 * ((c0[s1] - c0[-s1]) + (c1[s1] - c1[-s1])),
                             g2 = 0.5 * ((c0[s2] - c0[-s2]) + (c1[s2] - c1[-s2])), gg = g0 * g0 + g1 * g1 + g2 * g2;
                if (g0 * g0 < 0.9 * gg) continue;   /* cos^2 of 18.4 degrees: the profile along the axis is at most 5.4 % wider than along the normal */
                const double cs = fabs(g0) / sqrt(gg), x0 = i + (double)(T - a) / (double)(b - a), sgn = b >= T ? 1 : -1;
                eq_esf *X = ax3 ? &ax3[2 - ax] : nullptr;   /* ax 0 runs along x (stride 1): z y x order in ax3 */
                for (int q = -EW + 1; q <= EW; q++) {
                    const int bin = (int)floor((((i + q) - x0) * cs * sgn + 10) * 4);
                    if (bin < 0 || bin >= EQ_NE) continue;
                    A->s[bin] += L[(i + q) * s]; A->n[bin]++;
                    if (X) X->s[bin] += L[(i + q) * s], X->n[bin]++;
                }
                A->edges++;
                if (X) X->edges++;
            }
        }
    }
}
int eq_mtf(const eq_esf *A, double mtf[EQ_NF], double *air, double *pap)
{
    double e[EQ_NE], x[EQ_NE], a = 0, p = 0;
    int na = 0, np = 0;
    for (int b = 0; b < EQ_NE; b++) {
        if (A->n[b] < 1) return -1;
        e[b] = A->s[b] / A->n[b]; x[b] = -10 + 0.25 * (b + 0.5);
        if (x[b] >= -8 && x[b] <= -6) a += e[b], na++;
        if (x[b] >= 6 && x[b] <= 8) p += e[b], np++;
    }
    a /= na; p /= np;
    if (p - a < 1) return -1;
    if (air) *air = a;
    if (pap) *pap = p;
    /* line spread = derivative of the profile, tapered to zero between 6 and 8.5 voxels (beyond the runs the next sheet begins) */
    double l[EQ_NE] = {0}, m0 = 0;
    for (int b = 1; b < EQ_NE - 1; b++) {
        const double ax = fabs(x[b]), w = ax <= 6 ? 1 : ax >= 8.5 ? 0 : 0.5 * (1 + cos(M_PI * (ax - 6) / 2.5));
        l[b] = w * (e[b + 1] - e[b - 1]) / (p - a);   /* times 1 / (2 dx) * dx = 1/2, applied below */
        m0 += l[b];
    }
    if (m0 <= 0) return -1;
    for (int i = 0; i < EQ_NF; i++) {
        double re = 0, im = 0;
        for (int b = 1; b < EQ_NE - 1; b++) { re += l[b] * cos(2 * M_PI * eq_freq(i) * x[b]); im += l[b] * sin(2 * M_PI * eq_freq(i) * x[b]); }
        /* the 0.25-voxel bins average the profile and the central difference spans two bins: both are known low-passes, divided out */
        const double a1 = M_PI * eq_freq(i) * 0.25, a2 = M_PI * eq_freq(i) * 0.5;
        mtf[i] = sqrt(re * re + im * im) / m0 / ((sin(a1) / a1) * (sin(a2) / a2));
    }
    return 0;
}

/* ---------------------------------------------------------------- fit ---------------------------------------------------------------- */

static double fit_err(const double *F, const double *lr, const double *w)
{
    double s = 0, sw = 0;
    for (int i = 0; i < EQ_NF; i++) if (w[i] > 0) { const double d = log(F[i]) - lr[i]; s += w[i] * d * d; sw += w[i]; }
    return sqrt(s / sw);
}
double eq_fit(const double ratio[EQ_NF], const double weight[EQ_NF], double tol, eq_filter *e)
{
    enum { NSB = 41, NC = 41, NSU = 13 };   /* sb 0 .. 2 by 0.05; c 0 .. 4 by 0.1; su 0.6 .. 3 by 0.2 */
    double lr[EQ_NF], F[EQ_NF], gmax = 1;
    int used = 0;
    for (int i = 0; i < EQ_NF; i++) {
        lr[i] = weight[i] > 0 ? log(ratio[i]) : 0;
        if (weight[i] > 0) { used++; if (ratio[i] > gmax) gmax = ratio[i]; }
    }
    *e = EQ_IDENTITY;
    if (!used) return 0;
    gmax *= exp(tol);   /* no frequency is amplified beyond the largest measured deficit (within its repeatability) */
    static double B[NSB][EQ_NF], S[NSU][EQ_NF];
    static _Atomic int ready;
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&mu);
    if (!ready) {
        for (int a = 0; a < NSB; a++) for (int i = 0; i < EQ_NF; i++) B[a][i] = eq_gauss_resp(0.05 * a, eq_freq(i));
        for (int a = 0; a < NSU; a++) for (int i = 0; i < EQ_NF; i++) S[a][i] = 1 - eq_gauss_resp(0.6 + 0.2 * a, eq_freq(i));
        ready = 1;
    }
    pthread_mutex_unlock(&mu);
    for (int i = 0; i < EQ_NF; i++) F[i] = 1;
    const double e0 = fit_err(F, lr, weight);
    double e1 = e0, e2 = e0;
    eq_filter f1 = EQ_IDENTITY, f2 = EQ_IDENTITY;
    for (int a = 1; a < NSB; a++) {
        const double er = fit_err(B[a], lr, weight);
        if (er < e1) { e1 = er; f1.sb = 0.05 * a; }
    }
    e2 = e1; f2 = f1;
    for (int a = 0; a < NSB; a++) for (int s = 0; s < NSU; s++) for (int c = 1; c < NC; c++) {
        double mx = 0;
        for (int i = 0; i < EQ_NF; i++) { F[i] = B[a][i] * (1 + 0.1 * c * S[s][i]); if (F[i] > mx) mx = F[i]; }
        if (mx > gmax) break;   /* the response grows with c */
        const double er = fit_err(F, lr, weight);
        if (er < e2) { e2 = er; f2 = (eq_filter){1, 0, 0.05 * a, 0.1 * c, 0.6 + 0.2 * s}; }
    }
    const double thr = sqrt(tol * tol + e2 * e2);   /* the simplest model that is within the repeatability of the best */
    if (e0 <= thr) return e0;
    if (e1 <= thr) { *e = f1; return e1; }
    *e = f2;
    return e2;
}

/* ---------------------------------------------------------------- constants file ---------------------------------------------------------------- */

static char *slurp(const char *p, size_t *len)
{
    FILE *f = fopen(p, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = malloc((size_t)n + 1);
    if (!b || fread(b, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(b); return nullptr; }
    fclose(f);
    b[n] = 0;
    *len = (size_t)n;
    return b;
}
int eq_same_scan(const char *a, const char *b)
{
    const char *u = strstr(a, "__"), *w = strstr(b, "__");
    if (!u || !w) return !strcmp(a, b);
    const size_t la = (size_t)(strchr(u + 2, '-') ? strchr(u + 2, '-') - a : (long)strlen(a)), lb = (size_t)(strchr(w + 2, '-') ? strchr(w + 2, '-') - b : (long)strlen(b));
    return la == lb && !strncmp(a, b, la);
}
int eq_load(const char *path, const char *scan, eq_filter *e)
{
    size_t len;
    char *t = slurp(path, &len);
    if (!t) { perror(path); return -1; }
    json *j = json_parse(t, len);
    free(t);
    const json *s = json_get(j, "scans");
    int rc = -1;
    for (size_t i = 0; s && i < s->n && rc; i++) {
        const json *o = json_at(s, i);
        const char *nm = json_str(json_get(o, "name"), "");
        if (!eq_same_scan(scan, nm)) continue;
        *e = (eq_filter){json_num(json_get(o, "g"), 1), json_num(json_get(o, "o"), 0), json_num(json_get(o, "sb"), 0), json_num(json_get(o, "c"), 0), json_num(json_get(o, "su"), 0)};
        rc = 0;
    }
    json_free(j);
    return rc;
}

/* ---------------------------------------------------------------- ultra eq --measure ---------------------------------------------------------------- */

enum { MB = 64, NTMAX = 64 };   /* block side (the profile needs 2 EW + margin; 64 holds five sheet periods); most worker threads */
static int nthreads(void) { const int t = ultra_threads(); return t < 1 ? 1 : t > NTMAX ? NTMAX : t; }   /* affinity and cgroup quota */

static void edt_1d(const float *f, float *d, int n, int *v, float *z)
{
    int k = 0;
    v[0] = 0; z[0] = -1e30f; z[1] = 1e30f;
    for (int q = 1; q < n; q++) {
        float s;
        for (;;) {
            s = ((f[q] + (float)q * q) - (f[v[k]] + (float)v[k] * v[k])) / (2.0f * (q - v[k]));
            if (s <= z[k] && k > 0) k--; else break;
        }
        if (s <= z[k]) { v[0] = q; z[1] = 1e30f; k = 0; continue; }
        k++; v[k] = q; z[k] = s; z[k + 1] = 1e30f;
    }
    k = 0;
    for (int q = 0; q < n; q++) { while (z[k + 1] < (float)q) k++; d[q] = (float)(q - v[k]) * (q - v[k]) + f[v[k]]; }
}
/* squared distance to the nearest voxel with feat != 0, capped (1e6 if none in the cube) */
static void edt3(const uint8_t *feat, float *d, int n)
{
    const size_t N = (size_t)n * n * n, st[3] = {1, (size_t)n, (size_t)n * n};
    float f[MB], o[MB], z[MB + 1];
    int v[MB];
    for (size_t i = 0; i < N; i++) d[i] = feat[i] ? 0 : 1e6f;
    for (int ax = 0; ax < 3; ax++)
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
            float *p = d + (size_t)i * st[(ax + 1) % 3] + (size_t)j * st[(ax + 2) % 3];
            for (int t = 0; t < n; t++) f[t] = p[(size_t)t * st[ax]];
            edt_1d(f, o, n, v, z);
            for (int t = 0; t < n; t++) p[(size_t)t * st[ax]] = o[t];
        }
}
typedef struct { eq_esf half[2], ax[3]; double air_s, air_n, pap_s, pap_n; } macc;   /* ax: the edges along z, y, x */
typedef struct { const uint8_t *blk; int nb, T; macc acc[NTMAX]; _Atomic int next; _Atomic int tid; } mjob;
/* level plateaus: ridge voxels (local maxima of the distance to the other class) of air at least 6 voxels from papyrus, and of papyrus 4 to 6 voxels
   from air: where the thickness law (docs/NORM.md) is flat */
static void ridge_levels(const uint8_t *v, int T, macc *a)
{
    const int n = MB;
    const size_t N = (size_t)n * n * n, sy = (size_t)n, sz = (size_t)n * n;
    uint8_t *m = malloc(N);
    float *d = malloc(N * sizeof(float));
    for (int cls = 0; cls < 2; cls++) {   /* 0: papyrus ridges (distance to air), 1: air ridges */
        for (size_t i = 0; i < N; i++) m[i] = cls ? v[i] >= T : v[i] < T;   /* the other class, zeros included: a ridge next to the mask is not used */
        edt3(m, d, n);
        const float lo = cls ? 36 : 16, hi = cls ? 1e5f : 36;
        for (int z = 10; z < n - 10; z++) for (int y = 10; y < n - 10; y++) for (int x = 10; x < n - 10; x++) {
            const size_t k = (size_t)z * sz + (size_t)y * sy + (size_t)x;
            const float c = d[k];
            if (c < lo || c > hi || c < d[k - 1] || c < d[k + 1] || c < d[k - sy] || c < d[k + sy] || c < d[k - sz] || c < d[k + sz]) continue;
            if (cls) a->air_s += v[k], a->air_n++; else a->pap_s += v[k], a->pap_n++;
        }
    }
    free(m); free(d);
}
static void *measure_thr(void *u)
{
    mjob *J = u;
    macc *a = &J->acc[J->tid++];
    for (;;) {
        const int i = J->next++;
        if (i >= J->nb) break;
        const uint8_t *v = J->blk + (size_t)i * MB * MB * MB;
        eq_esf_add_axes(&a->half[i & 1], a->ax, v, MB, J->T);
        ridge_levels(v, J->T, a);
    }
    return nullptr;
}
static int otsu(const double *h)   /* h[1 .. 255]: the first level of the upper class */
{
    double tot = 0, sum = 0, w = 0, s = 0, best = -1;
    int T = 128;
    for (int v = 1; v < 256; v++) tot += h[v], sum += h[v] * v;
    for (int v = 1; v < 255; v++) {
        w += h[v]; s += h[v] * v;
        if (w <= 0 || w >= tot) continue;
        const double m0 = s / w, m1 = (sum - s) / (tot - w), b = w * (tot - w) * (m0 - m1) * (m0 - m1);
        if (b > best) best = b, T = v + 1;
    }
    return T;
}
static uint64_t rnd(uint64_t *s) { *s += 0x9E3779B97F4A7C15ull; uint64_t z = *s; z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull; z = (z ^ z >> 27) * 0x94D049BB133111EBull; return z ^ z >> 31; }
static void merge(eq_esf *d, const eq_esf *s) { for (int b = 0; b < EQ_NE; b++) d->s[b] += s->s[b], d->n[b] += s->n[b]; d->edges += s->edges; }

typedef struct { zarr *z; const char *url; int level, n; int64_t (*org)[3]; uint8_t *ok, *blk; _Atomic int next, err; } rjob;
static void *read_thr(void *u)
{
    rjob *R = u;
    for (;;) {
        const int i = R->next++;
        if (i >= R->n || R->err) break;
        uint8_t *v = R->blk + (size_t)i * MB * MB * MB;
        const int64_t nn[3] = {MB, MB, MB};
        if (norm_read(R->z, R->url, R->level, R->org[i], nn, v)) { R->err = 1; break; }
        size_t zero = 0;
        for (size_t k = 0; k < (size_t)MB * MB * MB; k++) zero += !v[k];
        R->ok[i] = zero * 1000 <= (size_t)MB * MB * MB;   /* not where the mask reaches into the block (isolated zeros, about 10 per million, pass) */
    }
    return nullptr;
}
static int measure_cmd(const char *in, const char *name, int level, int nb, const char *out)
{
    char p[4096], p5[4096];
    snprintf(p, sizeof p, "%s/%d", in, level);
    snprintf(p5, sizeof p5, "%s/5", in);
    zarr *z = zarr_open(p, nullptr, 0), *z5 = zarr_open(p5, nullptr, 0);
    if (!z || !z5) return 1;
    const int64_t *sh = zarr_shape(z), *s5 = zarr_shape(z5);
    const int64_t zlim = norm_z_limit(p, level, sh), sc = 32 >> level;
    if (level > 5 || zlim < 4 * MB || sh[1] < 2 * MB || sh[2] < 2 * MB) { fprintf(stderr, "eq: %s: too small at level %d\n", in, level); return 1; }
    /* the level-5 footprint, allowed z only */
    const int64_t g5 = norm_z_limit(p5, 5, s5), zl5 = zlim / sc < g5 ? zlim / sc : g5, n5[3] = {zl5 < s5[0] ? zl5 : s5[0], s5[1], s5[2]}, l0[3] = {0, 0, 0};
    uint8_t *m5 = malloc((size_t)(n5[0] * n5[1] * n5[2]));
    if (norm_read(z5, p5, 5, l0, n5, m5)) return 1;
    /* candidates: z stratified over the allowed range, y and x uniform, centre inside the level-5 footprint; read on the worker threads, the first nb whole ones kept */
    const int nc = 2 * nb;
    rjob R = {.z = z, .url = p, .level = level, .n = nc};
    R.org = malloc((size_t)nc * sizeof *R.org);
    R.ok = calloc((size_t)nc, 1);
    R.blk = malloc((size_t)nc * MB * MB * MB);
    if (!R.org || !R.ok || !R.blk) { fprintf(stderr, "eq: no memory\n"); return 1; }
    uint64_t seed = 0x65717561;   /* fixed: the measurement is a function of the store */
    int made = 0;
    for (int tries = 0; tries < 400 * nc && made < nc; tries++) {
        const int64_t zc = (int64_t)(((double)(tries % nb) + (double)(rnd(&seed) >> 11) / 9007199254740992.0) / nb * (double)(zlim - MB)),
                      yc = (int64_t)(rnd(&seed) % (uint64_t)(sh[1] - MB)), xc = (int64_t)(rnd(&seed) % (uint64_t)(sh[2] - MB));
        const int64_t cz = (zc + MB / 2) / sc, cy = (yc + MB / 2) / sc, cx = (xc + MB / 2) / sc;
        if (cz >= n5[0] || cy >= n5[1] || cx >= n5[2] || !m5[(size_t)((cz * n5[1] + cy) * n5[2] + cx)]) continue;
        R.org[made][0] = zc; R.org[made][1] = yc; R.org[made][2] = xc; made++;
    }
    R.n = made;
    const int nt = nthreads();
    pthread_t rt[NTMAX];
    for (int t = 0; t < nt; t++) ultra_spawn(&rt[t], read_thr, &R, "equal read");
    for (int t = 0; t < nt; t++) pthread_join(rt[t], nullptr);
    if (R.err) return 1;
    uint8_t *blk = R.blk;
    double hist[256] = {0};
    int got = 0;
    for (int i = 0; i < made && got < nb; i++) {
        if (!R.ok[i]) continue;
        if (got != i) memcpy(blk + (size_t)got * MB * MB * MB, blk + (size_t)i * MB * MB * MB, (size_t)MB * MB * MB);
        const uint8_t *v = blk + (size_t)got * MB * MB * MB;
        for (size_t k = 0; k < (size_t)MB * MB * MB; k++) hist[v[k]]++;
        got++;
    }
    free(R.org); free(R.ok);
    if (got < 16) { fprintf(stderr, "eq: %s: only %d usable blocks\n", in, got); return 1; }
    mjob *J = calloc(1, sizeof *J);
    J->blk = blk; J->nb = got; J->T = otsu(hist);
    pthread_t th[NTMAX];
    for (int t = 0; t < nt; t++) ultra_spawn(&th[t], measure_thr, J, "equal measure");
    for (int t = 0; t < nt; t++) pthread_join(th[t], nullptr);
    eq_esf h[2] = {{{0}}, {{0}}}, all = {{0}}, ax[3] = {{{0}}, {{0}}, {{0}}};
    double as = 0, an = 0, ps = 0, pn = 0;
    for (int t = 0; t < nt; t++) {
        merge(&h[0], &J->acc[t].half[0]); merge(&h[1], &J->acc[t].half[1]);
        for (int a = 0; a < 3; a++) merge(&ax[a], &J->acc[t].ax[a]);
        as += J->acc[t].air_s; an += J->acc[t].air_n; ps += J->acc[t].pap_s; pn += J->acc[t].pap_n;
    }
    merge(&all, &h[0]); merge(&all, &h[1]);
    double mtf[EQ_NF], m0[EQ_NF], m1[EQ_NF], ea, ep;
    if (eq_mtf(&all, mtf, &ea, &ep) || eq_mtf(&h[0], m0, nullptr, nullptr) || eq_mtf(&h[1], m1, nullptr, nullptr) || an < 100 || pn < 100) {
        fprintf(stderr, "eq: %s: too few clean edges (%.0f) or plateau voxels (air %.0f, papyrus %.0f) in %d blocks\n", in, all.edges, an, pn, got);
        return 1;
    }
    FILE *f = fopen(out, "w");
    if (!f) { perror(out); return 1; }
    json_fprintf(f, "{\n \"name\": \"%s\",\n \"store\": \"%s\",\n \"level\": %d,\n \"voxel_um\": %.4f,\n \"eval\": %d,\n \"z_limit\": %lld,\n \"blocks\": %d,\n \"threshold\": %d,\n", name, p, level,
                 zarr_voxel_um(z) * (double)(1 << level), norm_is_eval(p), (long long)zlim, got, J->T);
    json_fprintf(f, " \"edges\": %.0f,\n \"air_wide\": %.3f,\n \"papyrus_thick\": %.3f,\n \"air_wide_voxels\": %.0f,\n \"papyrus_thick_voxels\": %.0f,\n \"esf_air\": %.3f,\n \"esf_papyrus\": %.3f,\n", all.edges,
                 as / an, ps / pn, an, pn, ea, ep);
    json_fprintf(f, " \"mtf\": [");
    for (int i = 0; i < EQ_NF; i++) json_fprintf(f, "%s%.5f", i ? ", " : "", mtf[i]);
    json_fprintf(f, "],\n \"mtf_half\": [[");
    for (int i = 0; i < EQ_NF; i++) json_fprintf(f, "%s%.5f", i ? ", " : "", m0[i]);
    json_fprintf(f, "], [");
    for (int i = 0; i < EQ_NF; i++) json_fprintf(f, "%s%.5f", i ? ", " : "", m1[i]);
    json_fprintf(f, "]],\n \"esf\": [");
    for (int b = 0; b < EQ_NE; b++) json_fprintf(f, "%s%.3f", b ? ", " : "", all.s[b] / all.n[b]);
    json_fprintf(f, "],\n \"mtf_axis\": [");   /* per axis of the edge normal (z, y, x; edges within 18 degrees of it; null: too few): the filter is isotropic, this says how far the scan is not */
    double max3[3] = {NAN, NAN, NAN};
    for (int a = 0; a < 3; a++) {
        double ma[EQ_NF];
        if (eq_mtf(&ax[a], ma, nullptr, nullptr)) { json_fprintf(f, "%snull", a ? ", " : ""); continue; }
        max3[a] = ma[7];
        json_fprintf(f, "%s[", a ? ", " : "");
        for (int i = 0; i < EQ_NF; i++) json_fprintf(f, "%s%.5f", i ? ", " : "", ma[i]);
        json_fprintf(f, "]");
    }
    json_fprintf(f, "],\n \"edges_axis\": [%.0f, %.0f, %.0f]\n}\n", ax[0].edges, ax[1].edges, ax[2].edges);
    fclose(f);
    printf("eq %s: %d blocks, threshold %d, %.0f edges; wide air %.2f, thick papyrus %.2f; MTF at 0.1 / 0.2 / 0.3: %.3f / %.3f / %.3f; at 0.2 by axis z / y / x: %.3f / %.3f / %.3f\n",
           name, got, J->T, all.edges, as / an, ps / pn, mtf[3], mtf[7], mtf[11], max3[0], max3[1], max3[2]);
    free(blk); free(m5); free(J);
    return 0;
}

/* ---------------------------------------------------------------- ultra eq --table ---------------------------------------------------------------- */

typedef struct { char name[160]; int eval; double um, air, pap, mtf[EQ_NF], rep[EQ_NF], edges; eq_filter f; double err0, err; } tscan;
static int cmpd(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static double median(double *x, int n) { qsort(x, (size_t)n, sizeof(double), cmpd); return n & 1 ? x[n / 2] : 0.5 * (x[n / 2 - 1] + x[n / 2]); }
static int by_name(const void *a, const void *b) { return strcmp(((const tscan *)a)->name, ((const tscan *)b)->name); }

static int table_load(const char *path, tscan *s)
{
    size_t len;
    char *t = slurp(path, &len);
    if (!t) return -1;
    json *j = json_parse(t, len);
    free(t);
    const json *m = json_get(j, "mtf"), *h = json_get(j, "mtf_half");
    if (!m || m->n != EQ_NF || !h) { json_free(j); return -1; }
    snprintf(s->name, sizeof s->name, "%s", json_str(json_get(j, "name"), ""));
    s->eval = (int)json_num(json_get(j, "eval"), 0) && norm_is_eval(json_str(json_get(j, "store"), ""));   /* files written before norm_is_eval: by the guard's limit */
    s->um = json_num(json_get(j, "voxel_um"), 0);
    s->air = json_num(json_get(j, "air_wide"), 0); s->pap = json_num(json_get(j, "papyrus_thick"), 0);
    s->edges = json_num(json_get(j, "edges"), 0);
    for (int i = 0; i < EQ_NF; i++) {
        const double floor = 1e-4;   /* a transfer below this is not distinguishable from 0 in an 8-bit profile */
        double a = json_num(json_at(json_at(h, 0), (size_t)i), 0), b = json_num(json_at(json_at(h, 1), (size_t)i), 0);
        s->mtf[i] = json_num(json_at(m, (size_t)i), 0);
        if (s->mtf[i] < floor) s->mtf[i] = floor;
        if (a < floor) a = floor;
        if (b < floor) b = floor;
        s->rep[i] = 0.5 * fabs(log(a / b));   /* the whole sample's error is about half the difference of its halves */
    }
    json_free(j);
    return 0;
}
static int table_cmd(const char *dir, double fmax, const char *out, const char *tname)
{
    DIR *d = opendir(dir);
    if (!d) { perror(dir); return 1; }
    tscan *S = calloc(512, sizeof *S);
    int n = 0, ne = 0;
    for (struct dirent *e; (e = readdir(d)) && n < 512;) {
        const size_t l = strlen(e->d_name);
        if (l < 9 || strcmp(e->d_name + l - 8, ".eq.json")) continue;
        char p[4400];
        snprintf(p, sizeof p, "%s/%s", dir, e->d_name);
        if (table_load(p, &S[n])) { fprintf(stderr, "eq: %s: not a measurement\n", p); continue; }
        ne += S[n].eval; n++;
    }
    closedir(d);
    if (!ne) { fprintf(stderr, "eq: no evaluation scan among the %d measurements in %s: no target\n", n, dir); return 1; }
    qsort(S, (size_t)n, sizeof *S, by_name);
    int ti = -1;   /* --target: one scan, named whole or by scroll and id (a substring such as "PHerc0268" matched several and the last won) */
    if (tname) {
        int nt = 0;
        const size_t tl = strlen(tname);
        for (int k = 0; k < n; k++) {
            const char *u = strstr(S[k].name, "__");
            const int by_scroll = !strstr(tname, "__") && u && (size_t)(u - S[k].name) == tl && !strncmp(S[k].name, tname, tl);
            if (!strcmp(S[k].name, tname) || by_scroll || (strstr(tname, "__") && eq_same_scan(S[k].name, tname))) ti = k, nt++;
        }
        if (nt != 1) { fprintf(stderr, "eq: --target %s names %d of the measured scans (a scroll with one scan, or <scroll>__<volume id>)\n", tname, nt); return 1; }
    }
    /* target: per frequency the median over the evaluation scans; levels likewise */
    double T[EQ_NF], Trep[EQ_NF], tmp[512], Ta, Tp;
    for (int i = 0; i < EQ_NF; i++) {
        int k = 0;
        for (int s = 0; s < n; s++) if (S[s].eval) tmp[k++] = S[s].mtf[i];
        T[i] = median(tmp, k);
        if (ti >= 0) T[i] = S[ti].mtf[i];   /* --target: one scan's response instead of the median (levels and the repeatability stay the medians) */
        k = 0;
        for (int s = 0; s < n; s++) if (S[s].eval) tmp[k++] = S[s].rep[i];
        Trep[i] = median(tmp, k);
    }
    { int k = 0; for (int s = 0; s < n; s++) if (S[s].eval) tmp[k++] = S[s].air; Ta = median(tmp, k); k = 0; for (int s = 0; s < n; s++) if (S[s].eval) tmp[k++] = S[s].pap; Tp = median(tmp, k); }
    FILE *f = fopen(out, "w");
    if (!f) { perror(out); return 1; }
    json_fprintf(f, "{\n \"what\": \"per-scan equalisation constants (ultra eq --table): out = g * U(B(v)) + o, B = Gaussian sb, U = x + c (x - Gaussian(su) x); docs/NORM.md\",\n \"fmax\": %.3f,\n", fmax);
    json_fprintf(f, " \"target\": {\"air\": %.3f, \"papyrus\": %.3f, \"evaluation_scans\": %d, \"response\": \"%s\", \"mtf\": [", Ta, Tp, ne, tname ? tname : "median");
    for (int i = 0; i < EQ_NF; i++) json_fprintf(f, "%s%.5f", i ? ", " : "", T[i]);
    json_fprintf(f, "]},\n \"scans\": [\n");
    printf("target (median of %d evaluation scans): wide air %.2f, thick papyrus %.2f; MTF at 0.05 0.10 0.15 0.20 0.25 0.30: %.3f %.3f %.3f %.3f %.3f %.3f; used up to f = %.3f\n\n", ne, Ta, Tp, T[1],
           T[3], T[5], T[7], T[9], T[11], fmax);
    printf("| scan | eval | um | wide air | thick papyrus | MTF 0.10 | 0.15 | 0.20 | repeatability | g | o | sb | c | su | log error before | after | largest gain |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n");
    for (int s = 0; s < n; s++) {
        tscan *x = &S[s];
        double ratio[EQ_NF], w[EQ_NF], tol = 0, sw = 0;
        for (int i = 0; i < EQ_NF; i++) {
            ratio[i] = T[i] / x->mtf[i];
            const double lo = T[i] < x->mtf[i] ? T[i] : x->mtf[i];
            w[i] = eq_freq(i) <= fmax + 1e-9 ? lo * lo : 0;   /* by transferred power: a frequency neither scan carries does not steer the fit */
            tol += w[i] * (x->rep[i] * x->rep[i] + Trep[i] * Trep[i] / ne); sw += w[i];
        }
        tol = sw > 0 ? sqrt(tol / sw) : 0;
        x->err = eq_fit(ratio, w, tol, &x->f);
        { double lr = 0; for (int i = 0; i < EQ_NF; i++) if (w[i] > 0) lr += w[i] * log(ratio[i]) * log(ratio[i]); x->err0 = sw > 0 ? sqrt(lr / sw) : 0; }
        x->f.g = (Tp - Ta) / (x->pap - x->air); x->f.o = Ta - x->f.g * x->air;
        double mx = 0;
        for (int i = 0; i < EQ_NF; i++) { const double r = eq_resp(&x->f, eq_freq(i)) / x->f.g; if (r > mx) mx = r; }
        printf("| %s | %s | %.3f | %.2f | %.2f | %.3f | %.3f | %.3f | %.3f | %.4f | %+.2f | %.2f | %.1f | %.1f | %.3f | %.3f | %.2f |\n", x->name, x->eval ? "yes" : "", x->um, x->air, x->pap, x->mtf[3], x->mtf[5],
               x->mtf[7], tol, x->f.g, x->f.o, x->f.sb, x->f.c, x->f.su, x->err0, x->err, mx);
        json_fprintf(f, "  {\"name\": \"%s\", \"eval\": %d, \"voxel_um\": %.4f, \"air_wide\": %.3f, \"papyrus_thick\": %.3f, \"g\": %.5f, \"o\": %.3f, \"sb\": %.2f, \"c\": %.1f, \"su\": %.1f, \"log_error_before\": %.4f, \"log_error_after\": %.4f}%s\n",
                     x->name, x->eval, x->um, x->air, x->pap, x->f.g, x->f.o, x->f.sb, x->f.c, x->f.su, x->err0, x->err, s + 1 < n ? "," : "");
    }
    json_fprintf(f, " ]\n}\n");
    fclose(f);
    free(S);
    return 0;
}

/* ---------------------------------------------------------------- ultra eq --apply ---------------------------------------------------------------- */

enum { TILE = 128 };
typedef struct { zarr *in, *out; const char *url; int level; eq_filter f; int R; int64_t sh[3], nt[3]; _Atomic int64_t next; _Atomic int err; } ajob;
static void *apply_thr(void *u)
{
    ajob *J = u;
    const int64_t total = J->nt[0] * J->nt[1] * J->nt[2];
    uint8_t *a = nullptr, *b = nullptr, *c = malloc((size_t)TILE * TILE * TILE);
    size_t cap = 0;
    for (;;) {
        const int64_t i = J->next++;
        if (i >= total || J->err) break;
        const int64_t t[3] = {i / (J->nt[1] * J->nt[2]), i / J->nt[2] % J->nt[1], i % J->nt[2]};
        int64_t lo[3], n[3], in0[3], on[3];
        int nn[3];
        for (int k = 0; k < 3; k++) {
            const int64_t o0 = t[k] * TILE, o1 = o0 + TILE < J->sh[k] ? o0 + TILE : J->sh[k];
            lo[k] = o0 - J->R < 0 ? 0 : o0 - J->R;   /* the halo stops at the array: beyond it nothing is known, as for a crop */
            const int64_t hi = o1 + J->R > J->sh[k] ? J->sh[k] : o1 + J->R;
            n[k] = hi - lo[k]; nn[k] = (int)n[k]; in0[k] = o0 - lo[k]; on[k] = o1 - o0;
        }
        const size_t N = (size_t)(n[0] * n[1] * n[2]);
        if (N > cap) { free(a); free(b); a = malloc(N); b = malloc(N); cap = N; }
        if (!a || !b || zarr_read(J->in, lo, n, a)) { J->err = 1; break; }
        int any = 0;
        for (int64_t z = 0; z < on[0] && !any; z++) for (int64_t y = 0; y < on[1] && !any; y++) {
            const uint8_t *r = a + (size_t)(((in0[0] + z) * n[1] + in0[1] + y) * n[2] + in0[2]);
            for (int64_t x = 0; x < on[2]; x++) if (r[x]) { any = 1; break; }
        }
        if (!any) continue;   /* an all-mask tile is not stored */
        if (eq_apply(&J->f, a, nn, b)) { J->err = 1; break; }
        for (int64_t z = 0; z < on[0]; z++) for (int64_t y = 0; y < on[1]; y++)
            memcpy(c + (size_t)((z * on[1] + y) * on[2]), b + (size_t)(((in0[0] + z) * n[1] + in0[1] + y) * n[2] + in0[2]), (size_t)on[2]);
        const int64_t wl[3] = {t[0] * TILE, t[1] * TILE, t[2] * TILE};
        if (zarr_write(J->out, wl, on, c)) { J->err = 1; break; }
    }
    free(a); free(b); free(c);
    return nullptr;
}
static int apply_cmd(const char *in, const char *eqf, const char *scan, const char *out, int thr)
{
    ajob *J = calloc(1, sizeof *J);
    if (eq_load(eqf, scan, &J->f)) { fprintf(stderr, "eq: no entry for %s in %s\n", scan, eqf); return 1; }
    J->in = zarr_open(in, nullptr, 0);
    if (!J->in) return 1;
    memcpy(J->sh, zarr_shape(J->in), sizeof J->sh);
    /* the reserved third of an evaluation volume is transformed like the rest (the constants were measured below it); nothing is measured here */
    const int chunk[3] = {TILE, TILE, TILE};
    char attrs[5000];   /* source_url and level: the derived store keeps its source's name for the name-based guard and provenance */
    snprintf(attrs, sizeof attrs, "{\"source_url\": \"%s\", \"level\": %d, \"equalised\": {\"scan\": \"%s\", \"g\": %.5f, \"o\": %.3f, \"sb\": %.2f, \"c\": %.1f, \"su\": %.1f}}",
             in, norm_level_of(in), scan, J->f.g, J->f.o, J->f.sb, J->f.c, J->f.su);
    J->out = zarr_create(out, 0, J->sh, chunk, 1, zarr_voxel_um(J->in), attrs);
    if (!J->out) return 1;
    J->R = eq_radius(&J->f);
    for (int k = 0; k < 3; k++) J->nt[k] = (J->sh[k] + TILE - 1) / TILE;
    if (thr < 1) thr = 1;
    if (thr > 64) thr = 64;
    pthread_t th[64];
    for (int t = 0; t < thr; t++) ultra_spawn(&th[t], apply_thr, J, "equal apply");
    for (int t = 0; t < thr; t++) pthread_join(th[t], nullptr);
    const int err = J->err;
    zarr_close(J->in); zarr_close(J->out);
    if (err) { fprintf(stderr, "eq: failed\n"); return 1; }
    printf("eq %s -> %s: g %.4f o %+.2f sb %.2f c %.1f su %.1f (context %d voxels)\n", in, out, J->f.g, J->f.o, J->f.sb, J->f.c, J->f.su, J->R);
    free(J);
    return 0;
}

#include <time.h>
/* voxels per second of eq_apply on one thread, for three kinds of constants */
static int bench_cmd(int n)
{
    const int nn[3] = {n, n, n};
    const size_t N = (size_t)n * n * n;
    uint8_t *a = malloc(N), *b = malloc(N);
    uint64_t s = 1;
    for (size_t i = 0; i < N; i++) a[i] = (uint8_t)(40 + rnd(&s) % 160);
    const eq_filter f[3] = {{1.02, -1, 0, 0, 0}, {1.02, -1, 0.6, 0, 0}, {1.02, -1, 0.5, 2.0, 0.8}};
    const char *nm[3] = {"levels only", "blur 0.6", "blur 0.5 + unsharp 2.0 / 0.8"};
    for (int k = 0; k < 3; k++) {
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        if (eq_apply(&f[k], a, nn, b)) return 1;
        clock_gettime(CLOCK_MONOTONIC, &t1);
        const double dt = (double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec);
        printf("eq bench %d^3, %s: %.2f s, %.1f million voxels / s on one thread (%.1f thread-hours per 10^12 voxels)\n", n, nm[k], dt, (double)N / dt / 1e6, 1e12 / ((double)N / dt) / 3600);
    }
    free(a); free(b);
    return 0;
}
static int eq_main(int argc, char **argv)
{
    const char *in = nullptr, *out = nullptr, *name = nullptr, *table = nullptr, *eqf = nullptr, *scan = nullptr, *tname = nullptr;
    int level = 0, nb = 480, measure = 0, apply = 0, thr = ultra_threads();
    double fmax = 0.5;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--measure")) { measure = 1; continue; }
        if (!strcmp(argv[i], "--apply")) { apply = 1; continue; }
        if (i + 1 >= argc) { fprintf(stderr, "eq: %s needs a value\n", argv[i]); return 1; }
        if (!strcmp(argv[i], "--in")) in = argv[++i];
        else if (!strcmp(argv[i], "--out")) out = argv[++i];
        else if (!strcmp(argv[i], "--name")) name = argv[++i];
        else if (!strcmp(argv[i], "--level")) level = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--blocks")) nb = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--table")) table = argv[++i];
        else if (!strcmp(argv[i], "--fmax")) fmax = atof(argv[++i]);
        else if (!strcmp(argv[i], "--target")) tname = argv[++i];
        else if (!strcmp(argv[i], "--eq")) eqf = argv[++i];
        else if (!strcmp(argv[i], "--scan")) scan = argv[++i];
        else if (!strcmp(argv[i], "--threads")) thr = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bench")) return bench_cmd(atoi(argv[++i]));
        else { fprintf(stderr, "eq: unknown option %s\n", argv[i]); return 1; }
    }
    if (measure && in && name && out && nb >= 16) return measure_cmd(in, name, level, nb, out);
    if (table && out) return table_cmd(table, fmax, out, tname);
    if (apply && in && eqf && scan && out) return apply_cmd(in, eqf, scan, out, thr);
    fprintf(stderr, "eq --measure --in ZARR_GROUP --name SCAN [--level L] [--blocks 480] --out DIR/SCAN.eq.json\n"
                    "eq --table DIR [--fmax 0.5] [--target SCAN] --out eq.json        (--fmax: the highest frequency the stores measured are faithful to)\n"
                    "eq --apply --in ARRAY --eq eq.json --scan SCAN --out ARRAY [--threads N]\n"
                    "eq --bench N                                      (speed of the transform on an N^3 box)\n");
    return 1;
}
ULTRA_CMD(eq, eq_main, "scan equalisation (edge response and levels onto the evaluation scans' median): eq --measure | --table | --apply");

/* ---------------------------------------------------------------- tests ---------------------------------------------------------------- */

/* amplitude of a plane wave along x after the transform is the response at its frequency (interior voxels; rounding to u8 costs up to 0.5) */
int test_eq_resp(void)
{
    const int n[3] = {8, 8, 160};
    const size_t N = (size_t)n[0] * (size_t)n[1] * (size_t)n[2];
    uint8_t *a = malloc(N), *b = malloc(N);
    const eq_filter fs[4] = {{1, 0, 0.8, 0, 0}, {1, 0, 0, 1.5, 1.2}, {0.9, 10, 0.5, 2.0, 0.8}, {1.1, -5, 0.3, 0, 0}};
    for (int k = 0; k < 4; k++) for (int j = 0; j < 3; j++) {
        const double f = j == 0 ? 0.05 : j == 1 ? 0.125 : 0.2, A = 40;
        for (size_t i = 0; i < N; i++) a[i] = (uint8_t)rint(120 + A * cos(2 * M_PI * f * (double)(i % (size_t)n[2])));
        CHECK(!eq_apply(&fs[k], a, n, b));
        double re = 0, im = 0, m = 0;
        const int x0 = 40, x1 = 120;   /* 80 voxels: whole periods of all three frequencies */
        for (int x = x0; x < x1; x++) { const double v = b[(size_t)(4 * n[1] + 4) * (size_t)n[2] + (size_t)x]; re += v * cos(2 * M_PI * f * x); im += v * sin(2 * M_PI * f * x); m += v; }
        const double amp = 2 * sqrt(re * re + im * im) / (x1 - x0), want = A * eq_resp(&fs[k], f);
        CHECK(fabs(amp - want) < 0.6);
        CHECK(fabs(m / (x1 - x0) - (fs[k].g * 120 + fs[k].o)) < 0.6);   /* unit gain at zero frequency before the level map */
    }
    CHECK(fabs(eq_gauss_resp(0.01, 0.3) - 1) < 1e-12 && fabs(eq_gauss_resp(1.5, 0) - 1) < 1e-6);
    CHECK(fabs(eq_gauss_resp(1.5, 0.1) - exp(-2 * M_PI * M_PI * 2.25 * 0.01)) < 2e-3);   /* a wide sampled Gaussian is the continuous one */
    CHECK(eq_gauss_resp(0.4, 0.25) > exp(-2 * M_PI * M_PI * 0.16 * 0.0625) + 0.02);        /* a narrow one is not: the fit uses the sampled response */
    free(a); free(b);
    return 0;
}
ULTRA_TEST(eq_resp);

/* mask and box borders: 0 stays 0, a real voxel never becomes 0, a constant stays the constant up to the mask and the faces, the identity is the identity */
int test_eq_mask(void)
{
    const int n[3] = {40, 44, 48};
    const size_t N = (size_t)n[0] * (size_t)n[1] * (size_t)n[2];
    uint8_t *a = malloc(N), *b = malloc(N);
    const eq_filter f = {1, 0, 0.9, 2.0, 1.4}, id = EQ_IDENTITY, dark = {0.2, -30, 0.5, 0, 0};
    uint64_t s = 7;
    for (size_t i = 0; i < N; i++) {
        const int z = (int)(i / ((size_t)n[1] * (size_t)n[2])), x = (int)(i % (size_t)n[2]);
        a[i] = (z < 9 && x > 30) || rnd(&s) % 500 == 0 ? 0 : 100;
    }
    CHECK(!eq_apply(&f, a, n, b));
    for (size_t i = 0; i < N; i++) CHECK(a[i] ? b[i] == 100 : b[i] == 0);
    for (size_t i = 0; i < N; i++) if (a[i]) a[i] = (uint8_t)(1 + rnd(&s) % 255);
    CHECK(!eq_apply(&id, a, n, b) && !memcmp(a, b, N));
    CHECK(!eq_apply(&dark, a, n, b));
    for (size_t i = 0; i < N; i++) CHECK((a[i] == 0) == (b[i] == 0));
    CHECK(!eq_apply(&f, a, n, b));
    for (size_t i = 0; i < N; i++) CHECK((a[i] == 0) == (b[i] == 0));
    free(a); free(b);
    return 0;
}
ULTRA_TEST(eq_mask);

/* a tile with eq_radius voxels of context equals the same voxels of the whole box (what the ingest tiles and an inference crop's interior rely on) */
int test_eq_tile(void)
{
    const int n[3] = {72, 72, 72};
    const size_t N = (size_t)n[0] * (size_t)n[1] * (size_t)n[2];
    uint8_t *a = malloc(N), *b = malloc(N);
    const eq_filter f = {1.05, -3, 0.6, 1.5, 1.0};
    uint64_t s = 11;
    for (size_t i = 0; i < N; i++) a[i] = (uint8_t)(i % 97 == 0 ? 0 : 40 + rnd(&s) % 160);
    CHECK(!eq_apply(&f, a, n, b));
    const int R = eq_radius(&f), t0 = 24, tn = 24, lo = t0 - R, m = tn + 2 * R, mm[3] = {m, m, m};
    CHECK(R == 3 + 4 && lo >= 0 && lo + m <= 72);
    uint8_t *c = malloc((size_t)m * m * m), *d = malloc((size_t)m * m * m);
    for (int z = 0; z < m; z++) for (int y = 0; y < m; y++) memcpy(c + ((size_t)z * m + y) * m, a + ((size_t)(lo + z) * 72 + (size_t)(lo + y)) * 72 + (size_t)lo, (size_t)m);
    CHECK(!eq_apply(&f, c, mm, d));
    int worst = 0;
    for (int z = 0; z < tn; z++) for (int y = 0; y < tn; y++) for (int x = 0; x < tn; x++) {
        const int df = abs(d[((size_t)(z + R) * m + (size_t)(y + R)) * m + (size_t)(x + R)] - b[((size_t)(t0 + z) * 72 + (size_t)(t0 + y)) * 72 + (size_t)(t0 + x)]);
        if (df > worst) worst = df;
    }
    CHECK(worst <= 1);   /* the sums are taken in another order near the tile's faces: a rounding tie may fall the other way */
    free(a); free(b); free(c); free(d);
    return 0;
}
ULTRA_TEST(eq_tile);

/* sheets 24 voxels thick, 24 apart, normal 10 degrees off x, edge blurred by a Gaussian of sigma (point sampled), levels 56 / 138, noise +-0.5 */
static void synth(uint8_t *v, int n, double sigma, uint64_t seed)
{
    const double ny = 0.15, nz = 0.10, cs = 1 / sqrt(1 + ny * ny + nz * nz);
    for (int z = 0; z < n; z++) for (int y = 0; y < n; y++) for (int x = 0; x < n; x++) {
        const double u = fmod(x + ny * y + nz * z + 4800.25, 48.0);   /* papyrus for u in [12, 36) */
        const double p = 0.5 * (erf((u - 12) * cs / (sigma * M_SQRT2)) - erf((u - 36) * cs / (sigma * M_SQRT2)));
        const double val = 56 + 82 * p + ((double)(rnd(&seed) >> 11) / 9007199254740992.0 - 0.5);
        v[((size_t)z * n + y) * n + x] = (uint8_t)rint(val);
    }
}
int test_eq_esf(void)
{
    const int n = 96;
    uint8_t *v = malloc((size_t)n * n * n);
    for (int k = 0; k < 2; k++) {
        const double sig = k ? 1.3 : 0.8;
        synth(v, n, sig, 3);
        eq_esf a = {{0}};
        eq_esf_add(&a, v, n, 97);
        double m[EQ_NF], air, pap;
        CHECK(a.edges > 10000 && !eq_mtf(&a, m, &air, &pap));
        CHECK(fabs(air - 56) < 0.5 && fabs(pap - 138) < 0.5);
        for (int i = 0; i < EQ_NF; i++) {
            const double want = exp(-2 * M_PI * M_PI * sig * sig * eq_freq(i) * eq_freq(i));
            if (want > 0.1) CHECK(fabs(m[i] / want - 1) < 0.05);   /* 0.25-voxel bins and the 18 degree tolerance cost a few per cent */
        }
    }
    free(v);
    return 0;
}
ULTRA_TEST(eq_esf);

int test_eq_fit(void)
{
    double r[EQ_NF], w[EQ_NF];
    eq_filter f;
    /* a sharper scan (0.8) onto a blurrier target (1.2): blur alone, sigma sqrt(1.44 - 0.64) = 0.894 */
    for (int i = 0; i < EQ_NF; i++) { const double q = eq_freq(i); r[i] = exp(-2 * M_PI * M_PI * (1.44 - 0.64) * q * q); w[i] = q <= 0.3 ? 1 : 0; }
    double err = eq_fit(r, w, 0.01, &f);
    CHECK(f.c == 0 && fabs(f.sb - 0.894) < 0.06 && err < 0.02);
    /* the reverse: sharpening; in the band the response follows the ratio, and nowhere does it exceed the largest ratio in the band */
    double gmax = 0;
    for (int i = 0; i < EQ_NF; i++) { r[i] = 1 / r[i]; if (w[i] > 0 && r[i] > gmax) gmax = r[i]; }
    err = eq_fit(r, w, 0.01, &f);
    CHECK(f.c > 0 && err < 0.12);
    for (int i = 0; i < EQ_NF; i++) CHECK(eq_resp(&f, eq_freq(i)) <= gmax * exp(0.01) * (1 + 1e-9));
    CHECK(eq_resp(&f, 0.15) > 1.2 && eq_resp(&f, 0.15) < r[5] * 1.15);
    /* a ratio within its repeatability of 1: nothing is done */
    for (int i = 0; i < EQ_NF; i++) r[i] = 1 + (i & 1 ? 0.01 : -0.01);
    eq_fit(r, w, 0.02, &f);
    CHECK(f.sb == 0 && f.c == 0);
    /* no usable frequency: nothing */
    for (int i = 0; i < EQ_NF; i++) w[i] = 0;
    eq_fit(r, w, 0.02, &f);
    CHECK(f.sb == 0 && f.c == 0);
    return 0;
}
ULTRA_TEST(eq_fit);

/* end to end on synthetic scans: a sharp scan (0.7) and a blurred one (1.3) are both brought to a target (1.0); their measured responses then agree */
int test_eq_end(void)
{
    const int n = 96, nn[3] = {n, n, n};
    const size_t N = (size_t)n * n * n;
    uint8_t *v = malloc(N), *o = malloc(N);
    double mt[EQ_NF], m[2][EQ_NF], after[2][EQ_NF], w[EQ_NF];
    synth(v, n, 1.0, 5);
    eq_esf a = {{0}};
    eq_esf_add(&a, v, n, 97);
    CHECK(!eq_mtf(&a, mt, nullptr, nullptr));
    for (int k = 0; k < 2; k++) {
        synth(v, n, k ? 1.3 : 0.7, 9 + (uint64_t)k);
        eq_esf b = {{0}};
        eq_esf_add(&b, v, n, 97);
        CHECK(!eq_mtf(&b, m[k], nullptr, nullptr));
        double r[EQ_NF];
        for (int i = 0; i < EQ_NF; i++) { r[i] = mt[i] / m[k][i]; const double lo = mt[i] < m[k][i] ? mt[i] : m[k][i]; w[i] = eq_freq(i) <= 0.3 ? lo * lo : 0; }
        eq_filter f;
        eq_fit(r, w, 0.01, &f);
        CHECK(k ? f.c > 0 : (f.c == 0 && fabs(f.sb - sqrt(1.0 - 0.49)) < 0.1));
        CHECK(!eq_apply(&f, v, nn, o));
        eq_esf c = {{0}};
        eq_esf_add(&c, o, n, 97);
        double air, pap;
        CHECK(!eq_mtf(&c, after[k], &air, &pap) && fabs(air - 56) < 1 && fabs(pap - 138) < 1);
    }
    for (int i = 0; i < 8; i++) {   /* up to f = 0.2 (target response 0.45): before, the two differ by a factor 1.1 to 2.6 */
        CHECK(fabs(after[0][i] / mt[i] - 1) < 0.06);
        CHECK(fabs(after[1][i] / mt[i] - 1) < 0.12);
        if (i >= 3) CHECK(m[0][i] / m[1][i] > 1.2);
    }
    free(v); free(o);
    return 0;
}
ULTRA_TEST(eq_end);

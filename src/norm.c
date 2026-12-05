#include "norm.h"
#include "data.h"
#include "http.h"
#include "ultra.h"
#include <dirent.h>
#include <ftw.h>
#include <math.h>
#include "fp.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define B 128
#define NBLK 48
enum { NTMAX = 64 };   /* worker threads: ultra_threads() (affinity and cgroup quota), at most this */

/* vol: the volume the z values belong to (data.c's reserved[] has the same ids) */
static const struct { const char *name; int64_t Z, res; const char *vol; } EVAL[13] = {
    {"PHerc0125", 20840, 13894, "20250821151825"}, {"PHerc0191", 18977, 12652, "20250821151635"}, {"PHerc0211", 19416, 12944, "20250821151803"},
    {"PHerc0257", 18872, 12582, "20250821151750"}, {"PHerc0358", 14744, 9830, "20250821151737"}, {"PHerc0813", 16993, 11329, "20250821151723"},
    {"PHerc0826", 16920, 11280, "20250821151701"}, {"PHerc1203", 18977, 12652, "20250820131727"}, {"PHerc1545", 20961, 13974, "20250821151648"},
    {"PHerc0268", 14833, 9889, "20251110183117"}, {"PHerc0800", 24298, 16199, "20250521135224"}, {"PHerc1218", 23247, 15498, "20250521120456"},
    {"PHerc1447", 24297, 16198, "20250521151220"}};
/* PHerc1203's 2.403 um scan, the one other scan of a prize scroll with a limit of its own (data.c's reserved[]: registered, wholly below the
   reserved range of 20250820131727; 10092 is on its own grid and stricter than needed) */
static const char FINE1203[] = "20260319130212";
enum { FINE1203_RES = 10092 };
/* a volume id in the url: "/20YYMMDDhhmmss" (14 digits after a slash), or nullptr */
static const char *vol_id(const char *url)
{
    for (const char *p = url; (p = strstr(p, "/20")); p++) {
        int k = 1;
        while (k < 15 && p[k] >= '0' && p[k] <= '9') k++;
        if (k == 15 && (p[15] < '0' || p[15] > '9')) return p + 1;
    }
    return nullptr;
}

static int eval_index_by(const char *url, int level, const int64_t shape[3], int *by_name)
{
    *by_name = 1;
    for (int i = 0; i < 13; i++) {
        const char *p = url;
        while ((p = strstr(p, EVAL[i].name))) {
            char c = p[strlen(EVAL[i].name)];
            if (c < '0' || c > '9') return i;
            p++;
        }
    }
    *by_name = 0;
    for (int i = 0; i < 13; i++) {
        int64_t z = (EVAL[i].Z + (1 << level) - 1) >> level;
        if (shape[0] >= z - 1 && shape[0] <= z + 1) return i;
    }
    return -1;
}
int norm_level_of(const char *url)
{
    size_t n = strlen(url);
    while (n > 1 && url[n - 1] == '/') n--;
    return n >= 2 && url[n - 2] == '/' && url[n - 1] >= '0' && url[n - 1] <= '5' ? url[n - 1] - '0' : 0;
}
int norm_is_eval(const char *url)
{
    const int64_t none[3] = {-9, -9, -9};   /* no z size matches: by name only */
    int by_name;
    const int i = eval_index_by(url, 0, none, &by_name);
    if (i < 0 || !by_name) return 0;
    const char *id = vol_id(url);
    return !id || !strncmp(id, EVAL[i].vol, 14);
}

int64_t norm_z_reserved(const char *url, int level, const int64_t shape[3])
{
    int by_name;
    const int i = eval_index_by(url, level, shape, &by_name);
    if (i < 0) return shape[0];
    /* the table's z is the listed volume's. A url that names the scroll with another volume id is another scan, on another grid, where that z
       means nothing: nothing of it may be read (limit 0) until it is registered and given a limit of its own, as PHerc1203's fine scan has.
       A url without a volume id (a renamed copy, a crop) is taken as the listed volume, as before. A url matched by its z size only, with a
       volume id that is none of the listed ones, is another scroll's scan of the same height (PHerc0139's pag0 / pag50 have PHerc1545's
       20961): not reserved */
    const char *id = vol_id(url);
    if (!by_name && id) {
        int listed = !strncmp(id, FINE1203, 14);
        for (int k = 0; k < 13; k++) listed |= !strncmp(id, EVAL[k].vol, 14);
        if (!listed) return shape[0];
    }
    if (id && !strncmp(id, FINE1203, 14)) return FINE1203_RES >> level;
    if (id && strncmp(id, EVAL[i].vol, 14)) return 0;
    return EVAL[i].res >> level;
}
int64_t norm_z_limit(const char *url, int level, const int64_t shape[3])
{
    return data_reserved_allow() ? shape[0] : norm_z_reserved(url, level, shape);
}

int norm_read(zarr *z, const char *url, int level, const int64_t lo[3], const int64_t n[3], uint8_t *dst)
{
    int64_t lim = norm_z_reserved(url, level, zarr_shape(z));
    if (lo[0] + n[0] > lim) {
        char why[600];
        snprintf(why, sizeof why, "z %ld..%ld of %s at level %d reaches the reserved range (z < %ld allowed)", (long)lo[0], (long)(lo[0] + n[0]), url, level, (long)lim);
        if (!data_reserved_allow()) { fprintf(stderr, "norm: refused: %s\n", why); return -2; }
        data_saw_mark(why);
    }
    return zarr_read(z, lo, n, dst);
}

/* ---- per-block measures ---- */

typedef struct { double air, pap, noise, blur, tv, zeros, iso, sat, satmax, satrad, satsolid; } bstat;

static double hist_median(const int *h, int n, double step, double lo, double total)
{
    double c = 0;
    for (int i = 0; i < n; i++) {
        if (c + h[i] >= total / 2) return lo + (i + (total / 2 - c) / h[i]) * step;
        c += h[i];
    }
    return NAN;
}

static double hist_u8_median(const int *h)
{
    int64_t t = 0;
    for (int i = 0; i < 256; i++) t += h[i];
    return t < 2000 ? NAN : hist_median(h, 256, 1, -0.5, (double)t);
}

static float dither(size_t i)
{
    uint64_t x = i * 0x9E3779B97F4A7C15ull;
    x ^= x >> 29, x *= 0xBF58476D1CE4E5B9ull, x ^= x >> 32;
    return (float)(x & 0xFFFFFF) / 16777216.f - 0.5f;
}

/* white-equivalent sigma: robust sd of the mixed third difference (zero for planar edges) over cells that are flat in all 8 corners */
static double noise_of(const uint8_t *v, const uint8_t *flat)
{
    enum { HN = 2 * 2048 * 16 };
    int *h = calloc(HN, sizeof *h), *a = calloc(2048 * 16, sizeof *a);
    int16_t *dd = malloc((size_t)B * B * B * sizeof *dd);
    size_t n = 0;
    for (int z = 1; z < B; z++)
        for (int y = 1; y < B; y++)
            for (int x = 1; x < B; x++) {
                size_t i = ((size_t)z * B + y) * B + x, s = (size_t)B * B;
                if (!(flat[i] & flat[i - 1] & flat[i - B] & flat[i - B - 1] & flat[i - s] & flat[i - s - 1] & flat[i - s - B] & flat[i - s - B - 1])) continue;
                dd[n++] = (int16_t)(v[i] - v[i - 1] - v[i - B] + v[i - B - 1] - v[i - s] + v[i - s - 1] + v[i - s - B] - v[i - s - B - 1]);
            }
    double sd = NAN;
    if (n > 20000) {
        for (size_t i = 0; i < n; i++) h[(int)floorf((dd[i] + dither(i) + 2048) * 16.f)]++;
        double m = hist_median(h, HN, 1. / 16, -2048, (double)n);
        for (size_t i = 0; i < n; i++) a[(int)fminf(fabsf(dd[i] + dither(i) - (float)m) * 16.f, 2048 * 16 - 1)]++;
        double mad = hist_median(a, 2048 * 16, 1. / 16, 0, (double)n);
        sd = sqrt(fmax(pow(1.4826 * mad, 2) - 1. / 12, 0) / 8);
    }
    free(h), free(a), free(dd);
    return sd;
}

/* cube erosion of a 0/1 mask, radius r (outside the block counts as set) */
static void erode(uint8_t *m, int r)
{
    uint8_t *t = malloc((size_t)B * B * B);
    for (int ax = 0; ax < 3; ax++) {
        int st = ax == 0 ? B * B : ax == 1 ? B : 1;
        for (size_t i = 0; i < (size_t)B * B * B; i++) {
            int c = ax == 0 ? i / (B * B) : ax == 1 ? i / B % B : i % B;
            uint8_t k = 1;
            for (int d = -r; d <= r; d++) k &= c + d < 0 || c + d >= B || m[i + d * st];
            t[i] = k;
        }
        memcpy(m, t, (size_t)B * B * B);
    }
    free(t);
}

/* ---- exact squared Euclidean distance to the nearest feature voxel (Felzenszwalb), and the edge profile ---- */
#define NBIN 18   /* 1-voxel bins from -10 to 8 about the surface */

static void edt1(float *f)
{
    int v[B], k = 0;
    float z[B + 1], g[B];
    v[0] = 0, z[0] = -1e30f, z[1] = 1e30f;
    for (int q = 1; q < B; q++) {
        float s;
        for (;;) {
            int p = v[k];
            s = ((f[q] + q * q) - (f[p] + p * p)) / (2.f * (q - p));
            if (s > z[k]) break;
            k--;
        }
        v[++k] = q, z[k] = s, z[k + 1] = 1e30f;
    }
    k = 0;
    for (int q = 0; q < B; q++) {
        while (z[k + 1] < q) k++;
        g[q] = (float)((q - v[k]) * (q - v[k])) + f[v[k]];
    }
    memcpy(f, g, sizeof g);
}
static void edt3(const uint8_t *feat, float *d)
{
    float col[B];
    for (size_t i = 0; i < (size_t)B * B * B; i++) d[i] = feat[i] ? 0.f : 1e20f;
    for (size_t r = 0; r < (size_t)B * B; r++) edt1(d + r * B);
    for (int z = 0; z < B; z++)
        for (int x = 0; x < B; x++) {
            float *p = d + (size_t)z * B * B + x;
            for (int y = 0; y < B; y++) col[y] = p[y * B];
            edt1(col);
            for (int y = 0; y < B; y++) p[y * B] = col[y];
        }
    for (int y = 0; y < B; y++)
        for (int x = 0; x < B; x++) {
            float *p = d + (size_t)y * B + x;
            for (int z = 0; z < B; z++) col[z] = p[(size_t)z * B * B];
            edt1(col);
            for (int z = 0; z < B; z++) p[(size_t)z * B * B] = col[z];
        }
}
static double esf_width(const double *sum, const double *cnt, double cmin)
{
    double e[NBIN], a = 0, p = 0;
    int na = 0, np = 0;
    for (int i = 0; i < NBIN; i++) e[i] = cnt[i] >= cmin ? sum[i] / cnt[i] : NAN;
    for (int i = 0; i < 5; i++) na += !fp_isnan(e[i]), a += fp_isnan(e[i]) ? 0 : e[i];
    for (int i = 13; i < 16; i++) np += !fp_isnan(e[i]), p += fp_isnan(e[i]) ? 0 : e[i];
    if (!na || !np || p / np - a / na < 10) return NAN;
    a /= na, p /= np;
    double c[2];
    for (int k = 0; k < 2; k++) {
        double t = k ? 0.9 : 0.1;
        c[k] = NAN;
        for (int i = 7; i < 15; i++) {
            if (fp_isnan(e[i]) || fp_isnan(e[i + 1])) continue;   /* a sparse bin: no crossing is read from it */
            double l = (e[i] - a) / (p - a), r = (e[i + 1] - a) / (p - a);
            if (l < t && t <= r) { c[k] = i + (t - l) / (r - l); break; }
        }
    }
    return fp_isnan(c[0]) || fp_isnan(c[1]) ? NAN : c[1] - c[0];
}
/* edge spread: mean grey by signed distance to the Otsu surface (1-voxel bins, air negative), 10-90 width as a Gaussian sigma (w / 2.563) */
static double blur_of(const uint8_t *v, int T)
{
    size_t N = (size_t)B * B * B;
    uint8_t *pap = malloc(N), *air = malloc(N);
    float *dpap = malloc(N * sizeof(float)), *dair = malloc(N * sizeof(float));
    double esf[NBIN] = {0}, cnt[NBIN] = {0};
    for (size_t i = 0; i < N; i++) pap[i] = v[i] >= T, air[i] = v[i] > 0 && v[i] < T;
    edt3(pap, dpap), edt3(air, dair);   /* to the nearest papyrus / air voxel; masked zeros are neither */
    for (int z = 2; z < B - 2; z++)
        for (int y = 2; y < B - 2; y++)
            for (int x = 2; x < B - 2; x++) {
                size_t i = ((size_t)z * B + y) * B + x;
                if (!v[i]) continue;
                float d = pap[i] ? sqrtf(dair[i]) : sqrtf(dpap[i]);
                int b = (int)floorf((pap[i] ? d - 0.5f : -(d - 0.5f)) + 10);
                if (b >= 0 && b < NBIN) esf[b] += v[i], cnt[b]++;
            }
    free(pap), free(air), free(dpap), free(dair);
    return esf_width(esf, cnt, 50) / 2.563;
}

/* air/papyrus histogram valley: the lowest point of the smoothed histogram (1 4 6 4 1) between the highest bins below and from T up (T: Otsu), NAN unless it
   is an interior minimum (peaks 10 bins apart, valley 3 bins from either). The dip is shallow in real scans (0.88 of the air peak at 9.362 um). */
static double valley(const int64_t h[256], int T)
{
    double s[256] = {0};
    static const int k[5] = {1, 4, 6, 4, 1};
    for (int i = 3; i < 254; i++)
        for (int d = -2; d <= 2; d++) s[i] += k[d + 2] * (double)h[i + d] / 16;
    int a = 3, p = T;
    for (int i = 3; i < T; i++) a = s[i] > s[a] ? i : a;
    for (int i = T; i < 254; i++) p = s[i] > s[p] ? i : p;
    if (p - a < 10) return NAN;
    int m = a;
    for (int i = a; i <= p; i++) m = s[i] < s[m] ? i : m;
    return m - a >= 3 && p - m >= 3 ? m : NAN;
}

/* shape of the voxels at 255: the largest 6-connected component, the largest inscribed radius (voxels from a 255 voxel to the nearest other voxel) over them,
   and the voxels in components whose inscribed radius is at least 3 (solid bodies; a papyrus sheet is thinner or about as thick as the blur) */
static void sat_shape(const uint8_t *v, bstat *s)
{
    size_t N = (size_t)B * B * B;
    uint8_t *feat = malloc(N), *seen = calloc(N, 1);
    float *d = malloc(N * sizeof(float));
    int32_t *st = malloc(N * sizeof(int32_t));
    for (size_t i = 0; i < N; i++) feat[i] = v[i] != 255;
    edt3(feat, d);
    for (size_t i0 = 0; i0 < N; i0++) {
        if (v[i0] != 255 || seen[i0]) continue;
        size_t n = 0;
        float md = 0;
        int sp = 0;
        st[sp++] = (int32_t)i0, seen[i0] = 1;
        while (sp) {
            int32_t i = st[--sp];
            int c[3] = {i / (B * B), i / B % B, i % B};
            n++, md = d[i] > md ? d[i] : md;
            for (int a = 0; a < 3; a++)
                for (int sgn = -1; sgn <= 1; sgn += 2) {
                    int cc = c[a] + sgn;
                    int32_t j = i + sgn * (a == 0 ? B * B : a == 1 ? B : 1);
                    if (cc >= 0 && cc < B && v[j] == 255 && !seen[j]) seen[j] = 1, st[sp++] = j;
                }
        }
        s->satmax = fmax(s->satmax, (double)n), s->satrad = fmax(s->satrad, sqrt(md));
        if (md >= 9) s->satsolid += (double)n;
    }
    free(feat), free(seen), free(d), free(st);
}

static void block_measure(const uint8_t *v, int T, bstat *s)
{
    size_t N = (size_t)B * B * B;
    uint8_t *air = malloc(N), *pap = malloc(N), *flat = malloc(N);
    for (size_t i = 0; i < N; i++) pap[i] = v[i] >= T, air[i] = v[i] > 0 && v[i] < T;
    erode(air, 4), erode(pap, 3);
    int ha[256] = {0}, hp[256] = {0};
    for (size_t i = 0; i < N; i++) {
        flat[i] = air[i] | pap[i];
        ha[v[i]] += air[i] && v[i], hp[v[i]] += pap[i];
    }
    double a = hist_u8_median(ha), p = hist_u8_median(hp);
    s->air = a, s->pap = p;
    s->noise = noise_of(v, flat);
    s->blur = blur_of(v, T);
    int64_t h[256] = {0};
    s->zeros = s->iso = 0;
    for (size_t i = 0; i < N; i++) h[v[i]]++;
    for (int z = 3; z < B - 3; z++)     /* isolated: no other exact-0 voxel within the 7^3 cube (not part of a mask edge) */
        for (int y = 3; y < B - 3; y++)
            for (int x = 3; x < B - 3; x++) {
                if (v[((size_t)z * B + y) * B + x]) continue;
                int n = 0;
                for (int dz = -3; dz <= 3; dz++)
                    for (int dy = -3; dy <= 3; dy++)
                        for (int dx = -3; dx <= 3; dx++) n += !v[((size_t)(z + dz) * B + y + dy) * B + x + dx];
                s->iso += n == 1;
            }
    s->zeros = (double)h[0], s->sat = (double)h[255], s->tv = valley(h, T);
    s->satmax = s->satrad = s->satsolid = 0;
    if (h[255]) sat_shape(v, s);
    free(air), free(pap), free(flat);
}

static int dcmp(const void *a, const void *b) { return fp_cmp(*(const double *)a, *(const double *)b); }

/* median and 1.4826 MAD of the finite values */
static void robust(const double *x, int n, double *med, double *sd)
{
    double *t = malloc(n * sizeof *t);
    int k = 0;
    for (int i = 0; i < n; i++)
        if (fp_isfinite(x[i])) t[k++] = x[i];
    qsort(t, k, sizeof *t, dcmp);
    *med = k ? t[k / 2] : NAN;
    for (int i = 0; i < k; i++) t[i] = fabs(t[i] - *med);
    qsort(t, k, sizeof *t, dcmp);
    *sd = k ? 1.4826 * t[k / 2] : NAN;
    free(t);
}

static int otsu(const int64_t *h)   /* h[1..255]; the first level of the upper class */
{
    double tot = 0, sum = 0, w0 = 0, m0 = 0, best = -1;
    int T = 128;
    for (int i = 1; i < 256; i++) tot += h[i], sum += (double)i * h[i];
    for (int i = 1; i < 255; i++) {
        w0 += h[i], m0 += (double)i * h[i];
        if (w0 <= 0 || tot - w0 <= 0) continue;
        double d = m0 / w0 - (sum - m0) / (tot - w0), s = w0 * (tot - w0) * d * d;
        if (s > best) best = s, T = i + 1;
    }
    return T;
}


/* ---- robust trends ---- */

/* Theil-Sen line through the finite pairs: slope per unit x and its standard error (robust residual sd / (sqrt(n) sd(x))) */
static void tsen(const double *x, const double *y, int n, double *slope, double *se)
{
    double *xs = malloc((n + 1) * sizeof *xs), *ys = malloc((n + 1) * sizeof *ys), *sl = malloc(((size_t)n * n / 2 + 1) * sizeof *sl), *r = malloc((n + 1) * sizeof *r);
    int m = 0, k = 0;
    for (int i = 0; i < n; i++)
        if (fp_isfinite(x[i]) && fp_isfinite(y[i])) xs[m] = x[i], ys[m++] = y[i];
    *slope = *se = NAN;
    if (m >= 8) {
        for (int i = 0; i < m; i++)
            for (int j = i + 1; j < m; j++)
                if (fabs(xs[j] - xs[i]) > 1e-9) sl[k++] = (ys[j] - ys[i]) / (xs[j] - xs[i]);
        qsort(sl, k, sizeof *sl, dcmp);
        double b = sl[k / 2], a, sd, mx = 0, vx = 0;
        for (int i = 0; i < m; i++) r[i] = ys[i] - b * xs[i];
        robust(r, m, &a, &sd);
        for (int i = 0; i < m; i++) r[i] = ys[i] - a - b * xs[i];
        robust(r, m, &a, &sd);
        for (int i = 0; i < m; i++) mx += xs[i] / m;
        for (int i = 0; i < m; i++) vx += (xs[i] - mx) * (xs[i] - mx) / m;
        *slope = b, *se = sd / (sqrt((double)m) * sqrt(vx));
    }
    free(xs), free(ys), free(sl), free(r);
}

/* amplitude of the least-squares sinusoid of period P through (z, y) */
static double sin_amp(const double *z, const double *y, int n, double P)
{
    double cc = 0, ss = 0, cs = 0, yc = 0, ys = 0;
    for (int i = 0; i < n; i++) {
        double a = 6.283185307179586 * z[i] / P, c = cos(a), s = sin(a);
        cc += c * c, ss += s * s, cs += c * s, yc += y[i] * c, ys += y[i] * s;
    }
    double d = cc * ss - cs * cs;
    return fabs(d) < 1e-9 ? NAN : hypot((yc * ss - ys * cs) / d, (ys * cc - yc * cs) / d);
}

/* a level profile along z (z in level-0 voxels; NAN = missing): total drift over the sampled range, the robust sd about the trend, the strongest
   sinusoidal component over a log grid of periods (6 sample spacings .. half the range) with the median amplitude of the grid as its floor, and the
   amplitude at the period pmeta (NAN when pmeta is 0 or off the grid) */
typedef struct { double drift, drift_se, sd, band, period, floor, meta; } zstat;

static void zanalyse(const double *z, const double *y, int n, double pmeta, zstat *o)
{
    double *x = malloc(n * sizeof *x), *zz = malloc(n * sizeof *zz), *r = malloc(n * sizeof *r);
    int m = 0;
    double zmin = DBL_MAX, zmax = -DBL_MAX;
    for (int i = 0; i < n; i++)
        if (fp_isfinite(y[i])) zmin = fmin(zmin, z[i]), zmax = fmax(zmax, z[i]);
    *o = (zstat){NAN, NAN, NAN, NAN, NAN, NAN, NAN};
    if (zmax > zmin) {
        double sl, se, a, sd;
        int k = 0;
        for (int i = 0; i < n; i++)
            if (fp_isfinite(y[i])) x[k] = (z[i] - zmin) / (zmax - zmin), zz[k] = z[i], r[k++] = y[i];
        m = k;
        if (m >= 64) {
            double *yy = malloc(m * sizeof *yy);
            memcpy(yy, r, m * sizeof *yy);
            tsen(x, yy, m, &sl, &se);
            for (int i = 0; i < m; i++) r[i] = yy[i] - sl * x[i];
            robust(r, m, &a, &sd);
            for (int i = 0; i < m; i++) r[i] -= a;
            o->drift = sl, o->drift_se = se, o->sd = sd;
            const int NG = 240;
            double pmin = 6 * (zmax - zmin) / m, pmax = (zmax - zmin) / 2, amp[240];
            for (int g = 0; g < NG; g++) amp[g] = sin_amp(zz, r, m, pmin * pow(pmax / pmin, g / (NG - 1.)));
            int best = 0;
            for (int g = 0; g < NG; g++) best = amp[g] > amp[best] ? g : best;
            o->band = amp[best], o->period = pmin * pow(pmax / pmin, best / (NG - 1.));
            robust(amp, NG, &o->floor, &sd);
            if (pmeta >= pmin && pmeta <= pmax) o->meta = sin_amp(zz, r, m, pmeta);
            free(yy);
        }
    }
    free(x), free(zz), free(r);
}

/* ---- per-scan statistics ---- */

typedef struct {
    int T, nb, nvalley;
    double air, pap, noise, blur, air_sd, pap_sd, noise_sd, blur_sd;
    double tv, tv_sd, vox, zeros, iso, sat, zblocks, satblocks, satmax, satrad, satsolid, satr;
    double rad[2], rad_se[2], rmin, rmax;
} measure_out;

/* the scan axis in the array: centre (cy, cx) and radius `rad` (voxels at the measured level) */
typedef struct { double cy, cx, rad; } geom;

typedef struct { const uint8_t *blk; int T, nb; bstat *s; } mjob;

static void par_run(int n, void (*fn)(int, void *), void *u);

static void measure_one(int i, void *u)
{
    mjob *j = u;
    block_measure(j->blk + (size_t)i * B * B * B, j->T, j->s + i);
}

static void measure(const uint8_t *blk, int nb, const int64_t (*org)[3], const geom *g, measure_out *o)
{
    int64_t h[256] = {0};
    for (size_t i = 0; i < (size_t)nb * B * B * B; i++) h[blk[i]]++;
    o->T = otsu(h), o->nb = nb;
    bstat *s = malloc(nb * sizeof *s);
    mjob j = {blk, o->T, nb, s};
    par_run(nb, measure_one, &j);
    double *x = malloc(nb * sizeof *x), *r = malloc(nb * sizeof *r), *ya = malloc(nb * sizeof *ya), *yp = malloc(nb * sizeof *yp);
    for (int f = 0; f < 5; f++) {
        for (int i = 0; i < nb; i++) x[i] = f == 0 ? s[i].air : f == 1 ? s[i].pap : f == 2 ? s[i].noise : f == 3 ? s[i].blur : s[i].tv;
        double *m = f == 0 ? &o->air : f == 1 ? &o->pap : f == 2 ? &o->noise : f == 3 ? &o->blur : &o->tv;
        double *d = f == 0 ? &o->air_sd : f == 1 ? &o->pap_sd : f == 2 ? &o->noise_sd : f == 3 ? &o->blur_sd : &o->tv_sd;
        robust(x, nb, m, d);
    }
    /* T_void of the scan: the valley of the pooled histogram (its spread: over the blocks) */
    double tvp = valley(h, o->T);
    o->nvalley = 0;
    for (int i = 0; i < nb; i++) o->nvalley += fp_isfinite(s[i].tv);
    o->tv = tvp;
    o->vox = (double)nb * B * B * B, o->zeros = o->iso = o->sat = o->zblocks = o->satblocks = o->satmax = o->satrad = o->satsolid = o->satr = 0;
    o->rmin = DBL_MAX, o->rmax = -DBL_MAX;
    for (int i = 0; i < nb; i++) {
        o->zeros += s[i].zeros, o->iso += s[i].iso, o->sat += s[i].sat, o->zblocks += s[i].zeros > 0, o->satblocks += s[i].sat > 0;
        o->satmax = fmax(o->satmax, s[i].satmax), o->satrad = fmax(o->satrad, s[i].satrad), o->satsolid += s[i].satsolid;
        r[i] = hypot(org[i][1] + B / 2. - g->cy, org[i][2] + B / 2. - g->cx) / g->rad;
        o->satr += s[i].sat * r[i];
        o->rmin = fmin(o->rmin, r[i]), o->rmax = fmax(o->rmax, r[i]);
        ya[i] = s[i].air, yp[i] = s[i].pap;
    }
    o->satr = o->sat > 0 ? o->satr / o->sat : NAN;
    if (o->rmin > o->rmax) o->rmin = o->rmax = NAN;   /* no block: no radius (null in the file) */
    tsen(r, ya, nb, &o->rad[0], &o->rad_se[0]);
    tsen(r, yp, nb, &o->rad[1], &o->rad_se[1]);
    free(x), free(r), free(ya), free(yp), free(s);
}
/* ---- threads ---- */

typedef struct { void (*fn)(int, void *); void *u; int n, t, nt; } pjob;

static void *par_main(void *a)
{
    pjob *p = a;
    for (int i = p->t; i < p->n; i += p->nt) p->fn(i, p->u);
    return nullptr;
}

static void par_run(int n, void (*fn)(int, void *), void *u)
{
    const int u0 = ultra_threads(), nt = u0 < 1 ? 1 : u0 > NTMAX ? NTMAX : u0;
    pthread_t th[NTMAX];
    pjob j[NTMAX];
    for (int t = 0; t < nt; t++) {
        j[t] = (pjob){fn, u, n, t, nt};
        ultra_spawn(&th[t], par_main, &j[t], "norm");
    }
    for (int t = 0; t < nt; t++) pthread_join(th[t], nullptr);
}


/* ---- ultra norm ---- */

static uint64_t rnd(uint64_t *s)
{
    *s ^= *s << 13, *s ^= *s >> 7, *s ^= *s << 17;
    return *s;
}

typedef struct { zarr *z; const char *url; int level; int64_t (*o)[3]; uint8_t *blk; int fail; } rjob;

static void read_one(int i, void *u)
{
    rjob *j = u;
    int64_t n[3] = {B, B, B};
    if (norm_read(j->z, j->url, j->level, j->o[i], n, j->blk + (size_t)i * B * B * B)) j->fail = 1;
}

/* the number written just before the first "unit" that follows a digit in the store's name */
static double num_before(const char *url, const char *unit)
{
    for (const char *p = strstr(url, unit); p; p = strstr(p + 1, unit)) {
        if (p == url || p[-1] < '0' || p[-1] > '9') continue;
        const char *q = p;
        while (q > url && ((q[-1] >= '0' && q[-1] <= '9') || q[-1] == '.')) q--;
        return atof(q);
    }
    return 0;
}

/* z profile: NZP patches of B x B x PZ, one per z stratum, each the accepted footprint nearest the array centre; level of papyrus (>= T) and air */
#define NZP 256
#define PZ 2

typedef struct {
    zarr *z;
    const char *url;
    int level, sh, T, Tc;
    const uint8_t *c;
    int64_t cn[3], zlo, zspan;
    geom g;
    double *zpos, *pap, *air;
} zjob;

static void patch_one(int i, void *u)
{
    zjob *j = u;
    const int64_t *sh = zarr_shape(j->z);
    int64_t zl = j->zlo + (int64_t)((i + 0.5) * (double)(j->zspan - PZ) / NZP), best[3] = {-1, 0, 0};
    int fp = (B >> j->sh) + 1, step = fp / 2 > 0 ? fp / 2 : 1;
    double bd = DBL_MAX;
    j->zpos[i] = (double)((zl + PZ / 2) << j->level), j->pap[i] = j->air[i] = NAN;
    for (int64_t oy = 0; oy + B <= sh[1]; oy += (int64_t)step << j->sh)
        for (int64_t ox = 0; ox + B <= sh[2]; ox += (int64_t)step << j->sh) {
            double d = hypot(oy + B / 2. - j->g.cy, ox + B / 2. - j->g.cx);
            if (d >= bd) continue;
            int64_t a[3] = {zl >> j->sh, oy >> j->sh, ox >> j->sh}, b[3] = {(zl + PZ - 1) >> j->sh, (oy + B - 1) >> j->sh, (ox + B - 1) >> j->sh}, tot = 0, hi = 0;
            int ok = 1;
            for (int64_t zz = a[0]; ok && zz <= b[0]; zz++)
                for (int64_t yy = a[1]; ok && yy <= b[1]; yy++)
                    for (int64_t xx = a[2]; xx <= b[2]; xx++) {
                        uint8_t q = j->c[(zz * j->cn[1] + yy) * j->cn[2] + xx];
                        if (!q) { ok = 0; break; }
                        tot++, hi += q >= j->Tc;
                    }
            if (ok && hi * 4 >= tot) bd = d, best[0] = zl, best[1] = oy, best[2] = ox;
        }
    if (best[0] < 0) return;
    uint8_t *v = malloc((size_t)PZ * B * B);
    int64_t n[3] = {PZ, B, B};
    int ha[256] = {0}, hp[256] = {0};
    if (!norm_read(j->z, j->url, j->level, best, n, v)) {
        int na = 0, np = 0;
        for (size_t k = 0; k < (size_t)PZ * B * B; k++) {
            if (v[k] >= j->T) hp[v[k]]++, np++;
            else if (v[k]) ha[v[k]]++, na++;
        }
        if (np >= 1000) j->pap[i] = hist_median(hp, 256, 1, -0.5, np);
        if (na >= 1000) j->air[i] = hist_median(ha, 256, 1, -0.5, na);
    }
    free(v);
}

typedef struct {
    measure_out m;
    int level, zvalid;
    double q, period_meta;
    int64_t zmin, zmax, lim;
    zstat zp[2];
    int eval;
    double l5_ge250, l5_n, l5_r;      /* level-5 voxels >= 250 / nonzero, and their mean r */
} scan_res;

static int measure_store(const char *url, int level, const int64_t zr[2], const norm_win *w, double um, scan_res *R)
{
    char arr[4200];
    if (level < 0 || level > 5) return fprintf(stderr, "norm: --level 0..5\n"), 2;
    int sh = 5 - level;
    snprintf(arr, sizeof arr, "%s/%d", url, level);
    zarr *z = zarr_open(arr, nullptr, 0);
    snprintf(arr, sizeof arr, "%s/5", url);
    zarr *zc = zarr_open(arr, nullptr, 0);
    if (!z || !zc) return fprintf(stderr, "norm: cannot open %s levels %d and 5\n", url, level), 1;
    const int64_t *sh_l = zarr_shape(z), *sh5 = zarr_shape(zc);
    int64_t lim = norm_z_limit(url, level, sh_l), lim5 = norm_z_limit(url, 5, sh5);
    int64_t zlo = zr[0] < 0 ? 0 : zr[0], zhi = zr[1] < 0 ? lim : zr[1];
    if (zhi > lim && zr[1] >= 0) {
        fprintf(stderr, "norm: refused: --z reaches %ld, past the reserved start (z < %ld allowed at level %d)\n", zhi, lim, level);
        return 3;
    }
    if (zhi > (lim5 << sh)) zhi = lim5 << sh;
    if (zhi - zlo < B || sh_l[1] < B || sh_l[2] < B) return fprintf(stderr, "norm: the allowed z range is smaller than a block\n"), 1;

    int64_t cn[3] = {lim5, sh5[1], sh5[2]}, c0[3] = {0, 0, 0};
    uint8_t *c = malloc((size_t)cn[0] * cn[1] * cn[2]);
    if (norm_read(zc, url, 5, c0, cn, c)) return 1;
    int64_t hc[256] = {0};
    for (size_t i = 0; i < (size_t)cn[0] * cn[1] * cn[2]; i++) hc[c[i]]++;
    int Tc = otsu(hc);
    R->l5_n = R->l5_ge250 = R->l5_r = 0;
    for (int64_t zz = 0; zz < cn[0]; zz++)
        for (int64_t y = 0; y < cn[1]; y++)
            for (int64_t x = 0; x < cn[2]; x++) {
                uint8_t q = c[(zz * cn[1] + y) * cn[2] + x];
                R->l5_n += q > 0;
                if (q >= 250) R->l5_ge250++, R->l5_r += hypot(y + .5 - cn[1] / 2., x + .5 - cn[2] / 2.) / (fmin((double)cn[1], (double)cn[2]) / 2);
            }
    R->l5_r = R->l5_ge250 > 0 ? R->l5_r / R->l5_ge250 : NAN;

    int64_t (*org)[3] = malloc(NBLK * sizeof *org);
    int nb = 0;
    uint64_t rs = 0x2545F4914F6CDD1Dull;
    for (int i = 0; i < NBLK; i++) {
        double span = (double)(zhi - zlo - B + 1) / NBLK;
        for (int tries = 0; tries < 20000; tries++) {
            int64_t o[3] = {zlo + (int64_t)((i + (rnd(&rs) >> 11) / 9007199254740992.0) * span), (int64_t)(rnd(&rs) % (sh_l[1] - B + 1)),
                            (int64_t)(rnd(&rs) % (sh_l[2] - B + 1))};
            int64_t a[3], b[3], tot = 0, hi = 0;
            for (int d = 0; d < 3; d++) a[d] = o[d] >> sh, b[d] = (o[d] + B - 1) >> sh;
            int ok = 1;
            for (int64_t zz = a[0]; ok && zz <= b[0]; zz++)
                for (int64_t yy = a[1]; ok && yy <= b[1]; yy++)
                    for (int64_t xx = a[2]; xx <= b[2]; xx++) {
                        uint8_t q = c[(zz * cn[1] + yy) * cn[2] + xx];
                        if (!q) { ok = 0; break; }
                        tot++, hi += q >= Tc;
                    }
            if (ok && hi * 4 >= tot) {
                memcpy(org[nb++], o, sizeof o);
                break;
            }
        }
    }
    if (nb < NBLK / 2) return fprintf(stderr, "norm: only %d blocks lie inside the material\n", nb), 1;
    uint8_t *blk = malloc((size_t)nb * B * B * B);
    rjob rj = {z, url, level, org, blk, 0};
    par_run(nb, read_one, &rj);
    if (rj.fail) return 1;
    geom g = {sh_l[1] / 2., sh_l[2] / 2., fmin((double)sh_l[1], (double)sh_l[2]) / 2};
    measure(blk, nb, (const int64_t(*)[3])org, &g, &R->m);
    R->zmin = R->zmax = org[0][0];
    for (int i = 0; i < nb; i++) R->zmin = org[i][0] < R->zmin ? org[i][0] : R->zmin, R->zmax = org[i][0] > R->zmax ? org[i][0] : R->zmax;
    R->level = level, R->lim = lim, R->eval = norm_is_eval(url);
    R->q = 0;
    sscanf(strstr(zarr_codec(z), "q=") ? strstr(zarr_codec(z), "q=") : "q=0", "q=%lf", &R->q);
    free(blk), free(org);

    /* z profile and banding; the metadata's pass spacing z_step (mm) is a period in level-0 voxels */
    double zpos[NZP], pap[NZP], air[NZP];
    zjob zj = {z, url, level, sh, R->m.T, Tc, c, {cn[0], cn[1], cn[2]}, zlo, zhi - zlo, g, zpos, pap, air};
    par_run(NZP, patch_one, &zj);
    R->period_meta = w->zstep > 0 && um > 0 ? w->zstep * 1000 / um : 0;
    zanalyse(zpos, air, NZP, R->period_meta, &R->zp[0]);
    zanalyse(zpos, pap, NZP, R->period_meta, &R->zp[1]);
    R->zvalid = 0;
    for (int i = 0; i < NZP; i++) R->zvalid += fp_isfinite(pap[i]) && fp_isfinite(air[i]);
    free(c);
    zarr_close(z), zarr_close(zc);
    return 0;
}

static int measure_cmd(const char *in, int level, const int64_t zr[2], const char *meta, const char *out, double um_o, double kev_o)
{
    char url[4096], scroll[64] = "?";
    snprintf(url, sizeof url, "%s", in);
    for (size_t n = strlen(url); n > 1 && url[n - 1] == '/';) url[--n] = 0;
    if (strstr(url, "/PHerc")) sscanf(strstr(url, "/PHerc") + 1, "%63[^/]", scroll);
    double um = um_o > 0 ? um_o : num_before(url, "um"), kev = kev_o > 0 ? kev_o : num_before(url, "keV");
    if (!(um > 0)) {   /* the store's own level-0 voxel size (zarr attributes) when the path names none */
        char a0[4200];
        snprintf(a0, sizeof a0, "%s/0", url);
        zarr *z0 = zarr_open(a0, nullptr, 0);
        if (z0) um = zarr_voxel_um(z0), zarr_close(z0);
    }
    /* every consumer drops a file with um 0 (norm_load needs level_um > 0) and reads keV 0 as off-recipe: refuse instead of writing one */
    if (!(um > 0)) return fprintf(stderr, "norm: no voxel size: the path has no \"<n>um\" and the store no voxel size; pass --um\n"), 2;
    if (!(kev > 0)) return fprintf(stderr, "norm: no energy: the path has no \"<n>keV\"; pass --kev\n"), 2;
    norm_win w;
    if (norm_meta(meta, &w)) return fprintf(stderr, "norm: cannot read the metadata %s\n", meta), 1;
    scan_res R;
    int rc = measure_store(url, level, zr, &w, um, &R);
    if (rc) return rc;
    const measure_out *m = &R.m;
    FILE *f = fopen(out, "w");
    if (!f) return perror(out), 1;
    json_fprintf(f, "{\n \"scan\": \"%s\",\n \"scroll\": \"%s\",\n \"eval\": %s,\n \"um\": %g,\n \"keV\": %g,\n \"level\": %d,\n \"level_um\": %g,\n \"q\": %g,\n",
                 url, scroll, R.eval ? "true" : "false", um, kev, level, um * (1 << level), R.q);
    json_fprintf(f, " \"blocks\": %d,\n \"otsu\": %d,\n \"z_level0\": [%ld, %ld],\n \"z_limit_level0\": %ld,\n", m->nb, m->T, R.zmin << level,
                 (R.zmax + B) << level, R.eval ? R.lim << level : -1L);
    json_fprintf(f, " \"window\": {\"lo\": %.6g, \"hi\": %.6g, \"u16_lo\": %d, \"u16_hi\": %d, \"dmin\": %.9g, \"dmax\": %.9g, \"z_step\": %g, \"nb_scans\": %g},\n", w.lo, w.hi,
                 w.u0, w.u1, w.dmin, w.dmax, w.zstep, w.nb_scans);
    json_fprintf(f, " \"air\": {\"v\": %.2f, \"sd\": %.2f},\n \"papyrus\": {\"v\": %.2f, \"sd\": %.2f},\n \"noise\": {\"v\": %.3f, \"sd\": %.3f},\n",
                 m->air, m->air_sd, m->pap, m->pap_sd, m->noise, m->noise_sd);
    json_fprintf(f, " \"blur\": {\"v\": %.3f, \"sd\": %.3f},\n", m->blur, m->blur_sd);
    json_fprintf(f, " \"tvoid\": {\"v\": %.1f, \"sd\": %.2f, \"blocks\": %d},\n", m->tv, m->tv_sd, m->nvalley);
    json_fprintf(f, " \"zeros\": {\"voxels\": %.0f, \"n\": %.0f, \"isolated\": %.0f, \"blocks\": %.0f},\n \"sat\": {\"n255\": %.0f, \"blocks\": %.0f, \"largest\": %.0f, \"rmax\": %.2f, \"solid\": %.0f, \"r\": %.2f,\n  \"l5_ge250\": %.0f, \"l5_voxels\": %.0f, \"l5_r\": %.2f},\n", m->vox, m->zeros, m->iso,
                 m->zblocks, m->sat, m->satblocks, m->satmax, m->satrad, m->satsolid, m->satr, R.l5_ge250, R.l5_n, R.l5_r);
    json_fprintf(f, " \"radial\": {\"air\": %.3f, \"air_se\": %.3f, \"pap\": %.3f, \"pap_se\": %.3f, \"r\": [%.2f, %.2f]},\n", m->rad[0], m->rad_se[0], m->rad[1], m->rad_se[1],
                 m->rmin, m->rmax);
    json_fprintf(f, " \"z\": {\"patches\": %d, \"period_meta\": %.1f,\n", R.zvalid, R.period_meta);
    for (int k = 0; k < 2; k++) {
        const zstat *s = &R.zp[k];
        json_fprintf(f, "  \"%s\": {\"drift\": %.3f, \"drift_se\": %.3f, \"sd\": %.3f, \"band\": %.3f, \"period\": %.1f, \"floor\": %.3f, \"band_meta\": %.3f}%s\n",
                     k ? "pap" : "air", s->drift, s->drift_se, s->sd, s->band, s->period, s->floor, s->meta, k ? "" : ",");
    }
    json_fprintf(f, " }\n}\n");
    fclose(f);
    printf("%s level %d: %d blocks, air %.1f papyrus %.1f noise %.2f blur %.2f, T_void %.0f, z0 %ld..%ld, q %g\n", scroll, level, m->nb, m->air, m->pap, m->noise,
           m->blur, m->tv, R.zmin << level, (R.zmax + B) << level, R.q);
    return 0;
}

/* ---- export window ---- */

/* The published formulas, to the bit: one IEEE division, one product, ties to even. FP_STRICT: fast-math would take the
   division for a product with 1 / (hi - lo) in a loop over f, which moves the exact halves (and with them a grey level). */
FP_STRICT uint8_t norm_window_u8(double f, double lo, double hi)
{
    if (fp_isnan(f)) return 0;
    double t = (f - lo) / (hi - lo);
    if (fp_isnan(t) || t <= 0) return 0;     /* below the window (and an empty window) */
    return (uint8_t)rint((t > 1 ? 1 : t) * 255);
}

FP_STRICT void norm_window_u16(double lo, double hi, double dmin, double dmax, int *u0, int *u1)
{
    *u0 = (int)rint((lo - dmin) / (dmax - dmin) * 65535), *u1 = (int)rint((hi - dmin) / (dmax - dmin) * 65535);
}

FP_STRICT void norm_rewindow(double lo, double hi, double lo2, double hi2, uint8_t lut[256])
{
    lut[0] = 0;
    for (int v = 1; v < 256; v++) {
        uint8_t u = norm_window_u8(lo + v / 255. * (hi - lo), lo2, hi2);
        lut[v] = u ? u : 1;     /* 0 is the mask */
    }
}

int norm_meta(const char *path, norm_win *w)
{
    uint8_t *d;
    int64_t n = http_get(path, &d);
    json *j = n > 0 ? json_parse((const char *)d, n) : nullptr;
    free(d);
    if (!j) return -1;
    const json *e = json_path(j, "zarr_export"), *c = json_path(j, "scan.tomo.processing.postprocessing.32BitsConversion"), *a = json_path(j, "scan.tomo.acquisition");
    w->lo = json_num(json_get(e, "target_window_f32_min"), NAN), w->hi = json_num(json_get(e, "target_window_f32_max"), NAN);
    w->u0 = (int)json_num(json_get(e, "window_u16_min"), 0), w->u1 = (int)json_num(json_get(e, "window_u16_max"), 0);
    w->dmin = json_num(json_get(c, "dataset_used_min"), NAN), w->dmax = json_num(json_get(c, "dataset_used_max"), NAN);
    w->zstep = json_num(json_get(a, "z_step"), 0), w->nb_scans = json_num(json_get(a, "nb_scans"), 0);
    json_free(j);
    return fp_isfinite(w->lo) && fp_isfinite(w->hi) && w->hi > w->lo ? 0 : -1;
}

/* ---- recipe maths ---- */

int norm_load(const char *path, norm_scan *s)
{
    uint8_t *d;
    int64_t n = http_get(path, &d);
    json *j = n > 0 ? json_parse((const char *)d, n) : nullptr;
    free(d);
    if (!j) return -1;
    memset(s, 0, sizeof *s);
    snprintf(s->name, sizeof s->name, "%s", json_str(json_get(j, "scan"), ""));
    s->eval = json_get(j, "eval") && json_get(j, "eval")->num != 0 && norm_is_eval(s->name);   /* files written before norm_is_eval flagged by z size */
    s->um = json_num(json_get(j, "um"), 0), s->level_um = json_num(json_get(j, "level_um"), 0), s->kev = json_num(json_get(j, "keV"), 0);
    s->q = json_num(json_get(j, "q"), 0);
    s->air = json_num(json_path(j, "air.v"), NAN), s->air_sd = json_num(json_path(j, "air.sd"), NAN);
    s->pap = json_num(json_path(j, "papyrus.v"), NAN), s->pap_sd = json_num(json_path(j, "papyrus.sd"), NAN);
    s->noise = json_num(json_path(j, "noise.v"), NAN), s->noise_sd = json_num(json_path(j, "noise.sd"), NAN);
    s->blur = json_num(json_path(j, "blur.v"), NAN), s->blur_sd = json_num(json_path(j, "blur.sd"), NAN);
    s->z0 = (int64_t)json_num(json_path(j, "z_level0.0"), 0), s->z1 = (int64_t)json_num(json_path(j, "z_level0.1"), 0);
    norm_win *w = &s->win;
    w->lo = json_num(json_path(j, "window.lo"), NAN), w->hi = json_num(json_path(j, "window.hi"), NAN);
    w->u0 = (int)json_num(json_path(j, "window.u16_lo"), 0), w->u1 = (int)json_num(json_path(j, "window.u16_hi"), 0);
    w->dmin = json_num(json_path(j, "window.dmin"), NAN), w->dmax = json_num(json_path(j, "window.dmax"), NAN);
    w->zstep = json_num(json_path(j, "window.z_step"), 0), w->nb_scans = json_num(json_path(j, "window.nb_scans"), 0);
    s->tvoid = json_num(json_path(j, "tvoid.v"), NAN), s->tvoid_sd = json_num(json_path(j, "tvoid.sd"), NAN);
    s->vox = json_num(json_path(j, "zeros.voxels"), NAN), s->zeros = json_num(json_path(j, "zeros.n"), NAN);
    s->zeros_iso = json_num(json_path(j, "zeros.isolated"), NAN), s->sat = json_num(json_path(j, "sat.n255"), NAN);
    s->sat_blocks = json_num(json_path(j, "sat.blocks"), NAN), s->sat_largest = json_num(json_path(j, "sat.largest"), NAN), s->sat_rmax = json_num(json_path(j, "sat.rmax"), NAN);
    s->sat_solid = json_num(json_path(j, "sat.solid"), NAN), s->sat_r = json_num(json_path(j, "sat.r"), NAN);
    const double l5n = json_num(json_path(j, "sat.l5_ge250"), NAN), l5v = json_num(json_path(j, "sat.l5_voxels"), NAN);
    s->sat_l5 = fp_isfinite(l5n) && fp_isfinite(l5v) && l5v > 0 ? 1e6 * l5n / l5v : NAN, s->sat_l5_r = json_num(json_path(j, "sat.l5_r"), NAN);
    s->rad[0] = json_num(json_path(j, "radial.air"), NAN), s->rad_se[0] = json_num(json_path(j, "radial.air_se"), NAN);
    s->rad[1] = json_num(json_path(j, "radial.pap"), NAN), s->rad_se[1] = json_num(json_path(j, "radial.pap_se"), NAN);
    s->period_meta = json_num(json_path(j, "z.period_meta"), 0);
    for (int k = 0; k < 2; k++) {
        const char *p = k ? "z.pap." : "z.air.";
        char q[32];
        snprintf(q, sizeof q, "%sdrift", p), s->zdrift[k] = json_num(json_path(j, q), NAN);
        snprintf(q, sizeof q, "%ssd", p), s->zsd[k] = json_num(json_path(j, q), NAN);
        snprintf(q, sizeof q, "%sband", p), s->band[k] = json_num(json_path(j, q), NAN);
        snprintf(q, sizeof q, "%sfloor", p), s->band_floor[k] = json_num(json_path(j, q), NAN);
        snprintf(q, sizeof q, "%sband_meta", p), s->band_meta[k] = json_num(json_path(j, q), NAN);
        snprintf(q, sizeof q, "%speriod", p), s->band_period = json_num(json_path(j, q), NAN);
    }
    json_free(j);
    return s->level_um > 0 && fp_isfinite(s->air) && fp_isfinite(s->pap) && fp_isfinite(w->lo) && fp_isfinite(w->hi) ? 0 : -1;
}

static int eval_recipe(const norm_scan *s)
{
    return (fabs(s->um - 8.64) < 0.01 && s->kev == 116) || (fabs(s->um - 9.362) < 0.01 && s->kev == 113);
}

void norm_target(const norm_scan *e, int n, double um, norm_recipe *t, norm_jitter *j)
{
    double *v = malloc((size_t)(n > 0 ? n : 1) * sizeof *v), sd;
    int k;
    norm_range *r[4] = {&j->air, &j->pap, &j->noise, &j->blur};
    double *o[4] = {&t->air, &t->pap, &t->noise, &t->blur};
    t->um = um;
    for (int f = 0; f < 4; f++) {
        double lo = DBL_MAX, hi = -DBL_MAX;
        k = 0;
        for (int i = 0; i < n; i++) {
            double x = f == 0 ? e[i].air : f == 1 ? e[i].pap : f == 2 ? e[i].noise : e[i].blur;
            if (fp_isfinite(x)) lo = fmin(lo, x), hi = fmax(hi, x);   /* a scan without this measure is not in the range */
            if (um == 0 || fabs(e[i].um - um) < 0.01 * um) v[k++] = x;
        }
        robust(v, k, o[f], &sd);
        *r[f] = lo <= hi ? (norm_range){lo, hi} : (norm_range){NAN, NAN};   /* no scan has it */
    }
    free(v);
}

void norm_map(const norm_scan *s, const norm_recipe *t, uint8_t lut[256], double *xb, double *xn)
{
    *xb = *xn = 0;
    for (int v = 0; v < 256; v++) lut[v] = v;
    if (eval_recipe(s)) return;
    norm_rewindow(s->win.lo, s->win.hi, NORM_LO, NORM_HI, lut);
    double g = (s->win.hi - s->win.lo) / (NORM_HI - NORM_LO), r = t->um / s->level_um;   /* u8 grey levels scale by g */
    double bs = pow(s->blur * s->level_um, 2) + (r > 1 ? (t->um * t->um - s->level_um * s->level_um) / 12 : 0);
    double db = pow(t->blur * t->um, 2) - bs;
    *xb = fp_isfinite(db) && db > 0 ? sqrt(db) / t->um : 0;   /* nothing to add when either side has no blur measured */
    double ns = g * s->noise / (r > 1 ? pow(r, 1.5) : 1), dn = t->noise * t->noise - ns * ns;
    *xn = fp_isfinite(dn) && dn > 0 ? sqrt(dn) : 0;
}

/* ---- ultra norm --table DIR ---- */

/* ESRF BM18 2025-2026: the volume id (the file name's leading digits) is a date from 2025 on; the DLS scans are not used */
static int esrf(const norm_scan *s)
{
    const char *p = strrchr(s->name, '/');
    return p && atol(p + 1) / 1000000L >= 20250101L;
}

static int by_name(const void *a, const void *b)
{
    const norm_scan *x = a, *y = b;
    if (x->eval != y->eval) return y->eval - x->eval;
    if (x->um != y->um) return x->um < y->um ? -1 : 1;
    return strcmp(x->name, y->name);
}

static const char *short_name(const norm_scan *s, int *len)
{
    const char *p = strstr(s->name, "PHerc");
    p = p ? p : s->name;
    *len = (int)strcspn(p, "/");
    return p;
}

/* one summary row: min, 10 %, median, 90 %, max over the finite values, and the spread of the median (1.4826 MAD) */
static void range_row(const char *name, const double *x, int n, const char *unit)
{
    double *t = malloc(n * sizeof *t), med, sd;
    int k = 0;
    for (int i = 0; i < n; i++)
        if (fp_isfinite(x[i])) t[k++] = x[i];
    robust(t, k, &med, &sd);
    qsort(t, k, sizeof *t, dcmp);
    if (k) printf("| %s | %s | %d | %.4g | %.4g | %.4g (%.3g) | %.4g | %.4g |\n", name, unit, k, t[0], t[(int)(0.1 * (k - 1) + 0.5)], med, sd, t[(int)(0.9 * (k - 1) + 0.5)], t[k - 1]);
    free(t);
}

static void ranges(const norm_scan *s, int n)
{
    double *x = malloc(n * sizeof *x);
    printf("| measure | unit | scans | min | 10 % | median (sd) | 90 % | max |\n|---|---|---|---|---|---|---|---|\n");
#define ROW(name, unit, expr) do { for (int i = 0; i < n; i++) x[i] = (expr); range_row(name, x, n, unit); } while (0)
/* a row computed from two measures: only where the scan has both (nothing is computed from a missing one) */
#define ROW2(name, unit, a, b, expr) do { for (int i = 0; i < n; i++) x[i] = fp_isfinite(a) && fp_isfinite(b) ? (expr) : NAN; range_row(name, x, n, unit); } while (0)
    ROW("air level", "u8", s[i].air);
    ROW("papyrus level", "u8", s[i].pap);
    ROW2("papyrus - air", "u8", s[i].pap, s[i].air, s[i].pap - s[i].air);
    ROW("T_void", "u8", s[i].tvoid);
    ROW("T_void spread over blocks", "u8", s[i].tvoid_sd);
    ROW("noise sigma", "u8", s[i].noise);
    ROW("edge blur sigma", "voxels", s[i].blur);
    ROW2("exact-0 voxels, no other exact-0 within 3 voxels", "per 1e6 voxels", s[i].zeros_iso, s[i].vox, 1e6 * s[i].zeros_iso / s[i].vox);
    ROW2("exact-0 voxels, any", "per 1e6 voxels", s[i].zeros, s[i].vox, 1e6 * s[i].zeros / s[i].vox);
    ROW2("voxels = 255", "per 1e6 voxels", s[i].sat, s[i].vox, 1e6 * s[i].sat / s[i].vox);
    ROW("level-5 voxels >= 250 (solid bodies >= 32 voxels across)", "per 1e6 voxels", s[i].sat_l5);
    ROW2("voxels = 255 in solid bodies (inscribed radius >= 3)", "per 1e6 voxels", s[i].sat_solid, s[i].vox, 1e6 * s[i].sat_solid / s[i].vox);
    ROW("radial change of air, axis to r = 1", "u8", s[i].rad[0]);
    ROW("radial change of papyrus, axis to r = 1", "u8", s[i].rad[1]);
    ROW("z drift of air over the scan", "u8", s[i].zdrift[0]);
    ROW("z drift of papyrus over the scan", "u8", s[i].zdrift[1]);
    ROW("z sd of air about the trend", "u8", s[i].zsd[0]);
    ROW("z sd of papyrus about the trend", "u8", s[i].zsd[1]);
    ROW("z band amplitude, air (strongest period)", "u8", s[i].band[0]);
    ROW("z band amplitude, papyrus (strongest period)", "u8", s[i].band[1]);
    ROW2("z band amplitude / floor, papyrus", "ratio", s[i].band[1], s[i].band_floor[1], s[i].band[1] / s[i].band_floor[1]);
    ROW("z band amplitude at the z_step period, papyrus", "u8", s[i].band_meta[1]);
    ROW2("z band amplitude at the z_step period / floor, papyrus", "ratio", s[i].band_meta[1], s[i].band_floor[1], s[i].band_meta[1] / s[i].band_floor[1]);
    free(x);
#undef ROW
}

static int table_cmd(const char *dir)
{
    DIR *d = opendir(dir);
    if (!d) return perror(dir), 1;
    norm_scan *all = malloc(512 * sizeof *all), *s = malloc(512 * sizeof *s);
    int na = 0, n = 0;
    for (struct dirent *e; (e = readdir(d)) && na < 512;) {
        char p[4400];
        size_t l = strlen(e->d_name);
        snprintf(p, sizeof p, "%s/%s", dir, e->d_name);
        if (l > 5 && !strcmp(e->d_name + l - 5, ".json") && strcmp(e->d_name, "target.json") && !norm_load(p, &all[na])) na++;
    }
    closedir(d);
    for (int i = 0; i < na; i++)
        if (esrf(&all[i])) s[n++] = all[i];
    free(all);
    qsort(s, n, sizeof *s, by_name);
    printf("## Levels (ESRF BM18 2025-2026, %d scans)\n\nMedian over the sampled blocks with the spread (1.4826 MAD) in brackets; T_void: histogram valley of the pooled blocks "
           "(spread over blocks).\n\n| scan | eval | um | keV | air | papyrus | noise | blur | T_void | z range (level 0) | q |\n|---|---|---|---|---|---|---|---|---|---|---|\n", n);
    for (int i = 0; i < n; i++) {
        int l;
        const char *p = short_name(&s[i], &l);
        printf("| %.*s | %s | %g | %g | %.1f (%.1f) | %.1f (%.1f) | %.2f (%.2f) | %.2f (%.2f) | %.0f (%.1f) | %ld-%ld | %g |\n", l, p, s[i].eval ? "yes" : "", s[i].um,
               s[i].kev, s[i].air, s[i].air_sd, s[i].pap, s[i].pap_sd, s[i].noise, s[i].noise_sd, s[i].blur, s[i].blur_sd, s[i].tvoid, s[i].tvoid_sd, s[i].z0, s[i].z1, s[i].q);
    }
    printf("\n## Zeros, saturation, trends\n\nzeros: exact-0 voxels per million in the sampled blocks (iso: no other exact-0 voxel within 3 voxels); 255: voxels at 255 per million; radial: level change from the "
           "axis to r = 1 (r = distance / half the array width) +- se; z drift: level change over the allowed z range +- se; band: strongest z periodicity amplitude (period in "
           "level-0 voxels) and the median amplitude over all periods (floor); at z_step: amplitude at the metadata's pass spacing (period in level-0 voxels).\n\n"
           "| scan | zeros | iso | 255 | radial air | radial papyrus | z drift air | z drift papyrus | z sd air / papyrus | band air / papyrus (period, floor) | at z_step (period) |\n"
           "|---|---|---|---|---|---|---|---|---|---|---|\n");
    for (int i = 0; i < n; i++) {
        int l;
        const char *p = short_name(&s[i], &l);
        printf("| %.*s | %.1f | %.1f | %.1f | %+.1f (%.1f) | %+.1f (%.1f) | %+.1f | %+.1f | %.2f / %.2f | %.2f / %.2f (%.0f, %.2f) | %.2f (%.0f) |\n", l, p, 1e6 * s[i].zeros / s[i].vox,
               1e6 * s[i].zeros_iso / s[i].vox, 1e6 * s[i].sat / s[i].vox, s[i].rad[0], s[i].rad_se[0], s[i].rad[1], s[i].rad_se[1], s[i].zdrift[0], s[i].zdrift[1], s[i].zsd[0],
               s[i].zsd[1], s[i].band[0], s[i].band[1], s[i].band_period, s[i].band_floor[1], s[i].band_meta[1], s[i].period_meta);
    }
    printf("\n## Voxels at 255\n\nIn the sampled blocks: voxels at 255 per million, blocks with any (of the sampled), the largest 6-connected component (voxels), the largest inscribed radius "
           "(voxels), voxels in solid bodies (inscribed radius >= 3) per million, the 255-weighted mean r; and over the whole level-5 volume (32^3 means): voxels >= 250 per million and their mean r.\n\n"
           "| scan | 255 | blocks | largest | radius | solid | r | level 5 >= 250 | r |\n|---|---|---|---|---|---|---|---|---|\n");
    for (int i = 0; i < n; i++) {
        int l;
        const char *p = short_name(&s[i], &l);
        printf("| %.*s | %.0f | %.0f | %.0f | %.2f | %.0f | %.2f | %.1f | %.2f |\n", l, p, 1e6 * s[i].sat / s[i].vox, s[i].sat_blocks, s[i].sat_largest, s[i].sat_rmax,
               1e6 * s[i].sat_solid / s[i].vox, s[i].sat_r, s[i].sat_l5, s[i].sat_l5_r);
    }
    norm_scan *e = malloc(n * sizeof *e);
    int ne = 0;
    for (int i = 0; i < n; i++)
        if (s[i].eval) e[ne++] = s[i];
    printf("\n## Ranges for augmentation\n\nOver all %d scans:\n\n", n);
    ranges(s, n);
    if (ne) printf("\nOver the %d evaluation scrolls:\n\n", ne), ranges(e, ne);

    printf("\n## Export windows and the re-window onto %g..%g\n\n`window` is from each volume's metadata.json; u16 check: the u16 window recomputed from dataset_used_min/max against the "
           "recorded one (n/a where the metadata has no dataset range). lut[air] / lut[papyrus]: the re-window of the scan's own measured levels; `target` is the median of the "
           "13 evaluation scans (the data's view); `data gain` is (target papyrus - target air) / (papyrus - air).\n\n"
           "| scan | um | keV | window | u16 window | recomputed | slope | lut[air] | lut[papyrus] | data gain | air - target | papyrus - target |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n", NORM_LO, NORM_HI);
    norm_recipe t96, t;
    norm_jitter j;
    norm_target(e, ne, 9.362, &t96, &j), norm_target(e, ne, 0, &t, &j);
    for (int i = 0; i < n; i++) {
        uint8_t lut[256];
        int l, u0 = 0, u1 = 0;
        const char *p = short_name(&s[i], &l);
        const norm_win *w = &s[i].win;
        norm_rewindow(w->lo, w->hi, NORM_LO, NORM_HI, lut);
        const norm_recipe *tg = &t;
        int has = fp_isfinite(w->dmin) && fp_isfinite(w->dmax);
        if (has) norm_window_u16(w->lo, w->hi, w->dmin, w->dmax, &u0, &u1);
        printf("| %.*s | %g | %g | %g..%g | %d..%d | ", l, p, s[i].um, s[i].kev, w->lo, w->hi, w->u0, w->u1);
        if (has) printf("%d..%d%s", u0, u1, u0 == w->u0 && u1 == w->u1 ? "" : " DIFF");
        else printf("n/a");
        printf(" | %.3f | %d | %d | %.2f | %+d | %+d |\n", (w->hi - w->lo) / (NORM_HI - NORM_LO), lut[(int)lround(s[i].air)], lut[(int)lround(s[i].pap)],
               (tg->pap - tg->air) / (s[i].pap - s[i].air), lut[(int)lround(s[i].air)] - (int)lround(tg->air), lut[(int)lround(s[i].pap)] - (int)lround(tg->pap));
    }
    printf("\n## Target recipe and jitter\n\n");
    for (int k = 0; k < 3; k++) {
        double ums[3] = {8.64, 9.362, 0};
        norm_recipe tk;
        norm_target(e, ne, ums[k], &tk, &j);
        if (ne) printf("target um %g (%s): air %.1f papyrus %.1f noise %.2f blur %.2f\n\n", ums[k], k < 2 ? "recipe" : "all 13", tk.air, tk.pap, tk.noise, tk.blur);
        if (k == 2 && ne)
            printf("jitter (min..max over the %d evaluation scans): air %.1f..%.1f papyrus %.1f..%.1f noise %.2f..%.2f blur %.2f..%.2f\n", ne, j.air.lo, j.air.hi, j.pap.lo,
                   j.pap.hi, j.noise.lo, j.noise.hi, j.blur.lo, j.blur.hi);
    }
    printf("\n## Mapping every scan onto the 9.362 um recipe (extra blur / noise sigma in target voxels)\n\n| scan | um | keV | lut[air] | lut[papyrus] | extra blur | extra noise |\n"
           "|---|---|---|---|---|---|---|\n");
    for (int i = 0; i < n; i++) {
        uint8_t lut[256];
        double xb, xn;
        int l;
        const char *p = short_name(&s[i], &l);
        norm_map(&s[i], &t96, lut, &xb, &xn);
        printf("| %.*s | %g | %g | %d | %d | %.2f | %.2f |\n", l, p, s[i].um, s[i].kev, lut[(int)lround(s[i].air)], lut[(int)lround(s[i].pap)], xb, xn);
    }
    free(s), free(e);
    return 0;
}

static int norm_main(int argc, char **argv)
{
    const char *in = nullptr, *out = nullptr, *table = nullptr, *meta = nullptr;
    int level = 0;
    double um_o = 0, kev_o = 0;
    int64_t z[2] = {-1, -1};
    for (int i = 1; i < argc; i += 2) {
        const char *k = argv[i], *v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (!v) goto usage;
        if (!strcmp(k, "--in")) in = v;
        else if (!strcmp(k, "--out")) out = v;
        else if (!strcmp(k, "--table")) table = v;
        else if (!strcmp(k, "--meta")) meta = v;
        else if (!strcmp(k, "--level")) level = atoi(v);
        else if (!strcmp(k, "--um")) um_o = atof(v);
        else if (!strcmp(k, "--kev")) kev_o = atof(v);
        else if (!strcmp(k, "--z")) {
            if (sscanf(v, "%ld:%ld", &z[0], &z[1]) != 2) goto usage;
        } else goto usage;
    }
    if (table) return table_cmd(table);
    if (in && out && meta) return measure_cmd(in, level, z, meta, out, um_o, kev_o);
usage:
    fprintf(stderr, "usage: ultra norm --in ZARR_GROUP --meta METADATA_JSON [--level L] [--z A:B] [--um UM] [--kev KEV] --out FILE.json | --table DIR\n");
    return 2;
}
ULTRA_CMD(norm, norm_main, "measure a scan (levels, noise, blur, T_void, trends): norm --in ZARR --meta METADATA.json [--level L] [--z A:B] --out FILE.json | --table DIR");

/* ---- tests ---- */

static double gauss(uint64_t *s)
{
    double u = ((rnd(s) >> 11) + 1) / 9007199254740993.0, v = (rnd(s) >> 11) / 9007199254740992.0;
    return sqrt(-2 * log(u)) * cos(6.283185307179586 * v);
}

/* tilted sheets (pitch 30, thickness 10) of Gaussian edge sigma sb between air a and papyrus p, white noise sn */
static void synth(uint8_t *v, double a, double p, double sb, double sn, double ph, uint64_t seed)
{
    const double nz = 0.8, ny = 0.5, nx = 0.33, k = 1 / sqrt(nz * nz + ny * ny + nx * nx);
    uint64_t rs = seed;
    for (int z = 0; z < B; z++)
        for (int y = 0; y < B; y++)
            for (int x = 0; x < B; x++) {
                double s = (nz * z + ny * y + nx * x) * k + ph, m = fmod(s, 30), t = 0;
                for (int e = -1; e <= 1; e++) {
                    double c = m + 30 * e;
                    t += 0.5 * (erf((c - 10) / (sb * sqrt(2))) - erf((c - 20) / (sb * sqrt(2))));
                }
                double u = a + (p - a) * t + sn * gauss(&rs);
                v[((size_t)z * B + y) * B + x] = (uint8_t)fmin(fmax(floor(u + 0.5), 1), 255);
            }
}

int test_norm_synth(void)
{
    const double sb = 1.0, sn = 3.0;
    uint8_t *blk = malloc(4 * (size_t)B * B * B);
    int64_t org[4][3] = {{0, 0, 0}, {0, 0, 128}, {0, 128, 0}, {0, 128, 128}};
    geom g = {128, 128, 128};
    for (int i = 0; i < 4; i++) synth(blk + (size_t)i * B * B * B, 55, 145, sb, sn, 3.7 * i, 7 + i);
    measure_out m;
    measure(blk, 4, (const int64_t(*)[3])org, &g, &m);
    printf("synthetic air %.2f papyrus %.2f noise %.3f (3.0) blur %.3f (%.1f) T %d T_void %.0f (100) zeros %.0f\n", m.air, m.pap, m.noise, m.blur, sb, m.T, m.tv, m.zeros);
    free(blk);
    int bad = fabs(m.air - 55) > 1 || fabs(m.pap - 145) > 1 || fabs(m.noise - sn) > 0.15 * sn || fabs(m.blur - sb) > 0.2 * sb;
    bad |= !fp_le(fabs(m.tv - 100), 6) || m.zeros != 0 || m.iso != 0 || m.sat != 0;   /* the valley of two peaks at 55 and 145 lies at their middle */
    if (bad) fprintf(stderr, "FAIL norm_synth: outside tolerance\n");
    return bad;
}
ULTRA_TEST(norm_synth);

/* exact zeros: 30 isolated voxels and a 4^3 cube of masked voxels (no voxel of the cube is isolated); 255s counted */
int test_norm_zeros(void)
{
    uint8_t *v = malloc((size_t)B * B * B);
    synth(v, 55, 145, 1.0, 3.0, 0, 3);
    uint64_t rs = 99;
    for (int i = 0; i < 30; i++) v[((size_t)(4 * i + 5) * B + (rnd(&rs) % 100 + 10)) * B + (rnd(&rs) % 100 + 10)] = 0;   /* one per z plane 4 apart: never adjacent */
    for (int z = 60; z < 64; z++)
        for (int y = 60; y < 64; y++)
            for (int x = 60; x < 64; x++) v[((size_t)z * B + y) * B + x] = 0;
    for (int i = 0; i < 7; i++) v[i * 3] = 255;
    for (int z = 90; z < 98; z++)
        for (int y = 90; y < 98; y++)
            for (int x = 90; x < 98; x++) v[((size_t)z * B + y) * B + x] = 255;      /* a solid 8^3 body: inscribed radius 4 */
    for (int z = 20; z < 22; z++)
        for (int y = 20; y < 61; y++)
            for (int x = 20; x < 61; x++) v[((size_t)z * B + y) * B + x] = 255;      /* a sheet 2 thick: 3362 voxels, radius 1 */
    bstat s;
    block_measure(v, 100, &s);
    free(v);
    printf("zeros %.0f (94) isolated %.0f (30) 255: %.0f (3881) largest %.0f (3362) radius %.2f (4) solid %.0f (512)\n", s.zeros, s.iso, s.sat, s.satmax, s.satrad, s.satsolid);
    int bad = s.zeros != 94 || s.iso != 30 || s.sat != 7 + 512 + 3362 || s.satmax != 3362 || s.satrad != 4 || s.satsolid != 512;
    if (bad) fprintf(stderr, "FAIL norm_zeros\n");
    return bad;
}
ULTRA_TEST(norm_zeros);

/* Theil-Sen, the z analysis (drift, band, floor) and the radial slope on profiles with known answers */
int test_norm_trend(void)
{
    uint64_t rs = 5;
    double x[256], y[256], z[256], yz[256], yn[256];
    for (int i = 0; i < 256; i++) {
        x[i] = (i + 0.5) / 256, y[i] = 100 + 20 * x[i] + 0.7 * gauss(&rs);
        z[i] = 100000. * (i + 0.2 + 0.6 * ((rnd(&rs) >> 11) / 9007199254740992.0)) / 256;
        yz[i] = 140 - 8 * z[i] / 100000 + 5 * sin(6.283185307179586 * z[i] / 4000) + 0.7 * gauss(&rs);
        yn[i] = 140 + 0.7 * gauss(&rs);
    }
    yz[17] = yz[200] = NAN;
    double sl, se;
    tsen(x, y, 256, &sl, &se);
    zstat a, b;
    zanalyse(z, yz, 256, 4000, &a);
    zanalyse(z, yn, 256, 0, &b);
    printf("tsen slope %.2f (20) se %.2f | drift %.2f (-8) sd %.2f band %.2f (5) period %.0f (4000) floor %.2f meta %.2f | noise only: band %.2f floor %.2f ratio %.1f\n", sl, se,
           a.drift, a.sd, a.band, a.period, a.floor, a.meta, b.band, b.floor, b.band / b.floor);
    int bad = fabs(sl - 20) > 3 * se + 0.1 || se > 0.5 || fabs(a.drift + 8) > 0.5 || fabs(a.band - 5) > 0.5 || fabs(a.period - 4000) > 120 || fabs(a.meta - 5) > 0.5;
    bad |= !fp_lt(6, a.band / a.floor) || !fp_lt(b.band / b.floor, 4) || !fp_isnan(b.meta) || fabs(b.drift) > 0.5 || fabs(a.sd - 5.2) > 0.6;   /* sd about the trend: the sinusoid's 1.4826 MAD, 5 * 1.0 */
    if (bad) fprintf(stderr, "FAIL norm_trend\n");
    return bad;
}
ULTRA_TEST(norm_trend);

FP_STRICT int test_norm_window(void)   /* the test's own halves are exact only in IEEE arithmetic */
{
    /* docs/SCANS.md: Paris 4 */
    int u0, u1, bad = 0;
    norm_window_u16(-0.04, 0.22, -0.055924028158187866, 0.32707345485687256, &u0, &u1);
    printf("Paris 4 u16 window %d %d (2725 47214)\n", u0, u1);
    bad |= u0 != 2725 || u1 != 47214;
    bad |= norm_window_u8(-0.03, -0.03, 0.145) != 0 || norm_window_u8(0.145, -0.03, 0.145) != 255 || norm_window_u8(-5, -0.03, 0.145) != 0;
    bad |= norm_window_u8(5, -0.03, 0.145) != 255 || norm_window_u8(NAN, -0.03, 0.145) != 0 || norm_window_u8(INFINITY, -0.03, 0.145) != 255;
    bad |= norm_window_u8(-INFINITY, -0.03, 0.145) != 0;
    bad |= norm_window_u8(0.5, 0, 1) != 128 || norm_window_u8(0.5 / 255, 0, 1) != 0;     /* ties go to even: 127.5 -> 128, 0.5 -> 0 */
    bad |= norm_window_u8(1.5 / 255, 0, 1) != 2 || norm_window_u8(2.5 / 255, 0, 1) != 2;
    /* a mid value: f = 0.0575 is exactly the middle of -0.03..0.145 -> 127.5 -> 128 */
    bad |= norm_window_u8(0.0575, -0.03, 0.145) != 128;
    for (int v = 0; v < 256; v++) bad |= norm_window_u8(-0.03 + v / 255. * 0.175, -0.03, 0.145) != v;
    if (bad) fprintf(stderr, "FAIL norm_window\n");
    return bad;
}
ULTRA_TEST(norm_window);

FP_STRICT int test_norm_lut(void)
{
    uint8_t lut[256], id[256];
    int bad = 0;
    const double w[][2] = {{-0.03, 0.145}, {-0.03, 0.21}, {-0.03, 0.22}, {-0.04, 0.22}, {-0.03, 0.19}, {0, 0.1}};
    norm_rewindow(-0.03, 0.145, -0.03, 0.145, id);
    for (int v = 0; v < 256; v++) bad |= id[v] != v;     /* equal windows: identity */
    norm_rewindow(-0.04, 0.22, -0.04, 0.22, id);
    for (int v = 0; v < 256; v++) bad |= id[v] != v;
    for (int i = 0; i < 6; i++) {
        norm_rewindow(w[i][0], w[i][1], NORM_LO, NORM_HI, lut);
        bad |= lut[0] != 0;
        for (int v = 1; v < 256; v++) bad |= lut[v] < 1 || (v > 1 && lut[v] < lut[v - 1]);   /* monotone, no real voxel becomes the mask */
        /* against the formula, evaluated in the other order (through the float value) */
        for (int v = 1; v < 256; v++) {
            double f = w[i][0] + v / 255. * (w[i][1] - w[i][0]), t = (f - NORM_LO) / (NORM_HI - NORM_LO);
            int e = (int)rint(fmin(fmax(t, 0), 1) * 255);
            bad |= lut[v] != (e ? e : 1);
        }
    }
    norm_rewindow(-0.03, 0.21, NORM_LO, NORM_HI, lut);   /* v = 100 -> f = 0.0641 -> 137.1 */
    bad |= lut[100] != 137 || lut[255] != 255 || lut[200] != 255;
    printf("lut -0.03..0.21 -> recipe: lut[42] %d lut[100] %d lut[127] %d lut[170] %d lut[255] %d\n", lut[42], lut[100], lut[127], lut[170], lut[255]);
    if (bad) fprintf(stderr, "FAIL norm_lut\n");
    return bad;
}
ULTRA_TEST(norm_lut);

static int rm_cb(const char *p, const struct stat *st, int f, struct FTW *w) { return (void)st, (void)f, (void)w, remove(p); }

int test_norm_guard(void)
{
    char d[96], p[160];
    snprintf(d, sizeof d, "/tmp/ultra_norm_%d", (int)getpid());
    snprintf(p, sizeof p, "%s/PHerc0125/vol-9.362um-1.2m-113keV.zarr/0", d);
    int64_t sh[3] = {300, 200, 200}, lo[3] = {13894 - 64, 0, 0}, n[3] = {128, 8, 8}, ok[3] = {13894 - 128, 0, 0};
    int bad = 0;
    bad |= norm_z_limit(p, 0, sh) != 13894 || norm_z_limit(p, 2, sh) != 13894 >> 2 || norm_z_limit("/x/PHerc1218/y/0", 0, sh) != 15498;
    bad |= norm_z_limit("/x/PHerc01250/y", 0, sh) != 300 || norm_z_limit("/x/PHerc0343P/y", 0, sh) != 300;
    int64_t shz[3] = {18977, 9, 9};
    bad |= norm_z_limit("/renamed/copy", 0, shz) != 12652 || norm_z_limit("/renamed/copy", 3, (int64_t[3]){2373, 9, 9}) != 12652 >> 3;
    /* by volume id: the listed volume keeps its limit; another scan of a prize scroll may not be read at all; PHerc1203's fine scan has its own */
    bad |= norm_z_limit("/x/PHerc0125/volumes/20250821151825-9.362um.zarr/0", 0, sh) != 13894 || norm_z_limit("/x/PHerc0125/volumes/20260101120000-2.400um.zarr/2", 2, sh) != 0;
    bad |= norm_z_limit("/x/PHerc1203/20260319130212-2.403um.zarr/0", 0, sh) != 10092 || norm_z_limit("/x/PHerc1203/20260319130212-2.403um.zarr/1", 1, sh) != 5046 ||
           norm_z_limit("/x/PHerc1203/20250820131727-9.362um.zarr/0", 0, sh) != 12652 || norm_z_limit("/x/PHercParis4/20260411134726-2.400um.zarr/2", 2, sh) != 300;
    /* matched by z size only (PHerc1545's 20961) with a volume id of its own: another scroll's scan (PHerc0139 pag0), not reserved; the same
       size without an id is still taken as the listed volume */
    const int64_t s1545[3] = {20961, 9, 9};
    bad |= norm_z_limit("/x/PHerc0139/volumes/20251107132835-9.362um-pag0.zarr/0", 0, s1545) != 20961 || norm_z_limit("/renamed/copy", 0, s1545) != 13974;
    char cmd[200];
    snprintf(cmd, sizeof cmd, "%s/PHerc0125", d);
    zarr_group_create(d, 0, nullptr), zarr_group_create(cmd, 0, nullptr);
    snprintf(cmd, sizeof cmd, "%s/PHerc0125/vol-9.362um-1.2m-113keV.zarr", d);
    zarr_group_create(cmd, 0, nullptr);
    zarr *z = zarr_create(p, 0, sh, (const int[3]){32, 32, 32}, 0, 9.362, nullptr);
    uint8_t *b = malloc(128 * 64);
    bad |= !z || norm_read(z, p, 0, lo, n, b) != -2 || norm_read(z, p, 0, ok, n, b) != 0;
    bad |= norm_read(z, "/x/PHerc0343P/y", 0, (int64_t[3]){100, 0, 0}, n, b) != 0;
    free(b);
    zarr_close(z);
    nftw(d, rm_cb, 8, FTW_DEPTH | FTW_PHYS);
    if (bad) fprintf(stderr, "FAIL norm_guard\n");
    return bad;
}
ULTRA_TEST(norm_guard);

/* the evaluation flag: by scroll name and the listed volume id, never by z size; and norm_target's medians over however many scans it is given */
int test_norm_eval(void)
{
    static const char *yes[] = {"/vesuvius/ufsm/v2/ct/PHerc1545/20250821151648-9.362um-1.2m-113keV-masked.zarr",
                                "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0268/volumes/20251110183117-8.640um-1.2m-116keV-masked.zarr",
                                "/x/PHerc1203/volumes/20250820131727-9.362um.zarr/0", "/renamed/PHerc0125/copy.zarr"};
    static const char *no[] = {"/x/PHerc0139/volumes/20251107132835-9.362um-pag0.zarr/0", "/x/PHerc1203/20260319130212-2.403um.zarr/0",
                               "/x/PHerc0125/volumes/20260101120000-2.400um.zarr/2", "/renamed/copy", "/x/PHerc01250/y", "/x/PHerc0343P/volumes/20250521134555-8.640um.zarr", ""};
    int bad = 0;
    for (size_t i = 0; i < sizeof yes / sizeof *yes; i++) if (!norm_is_eval(yes[i])) bad = 1, fprintf(stderr, "FAIL norm_eval: %s not eval\n", yes[i]);
    for (size_t i = 0; i < sizeof no / sizeof *no; i++) if (norm_is_eval(no[i])) bad = 1, fprintf(stderr, "FAIL norm_eval: %s eval\n", no[i]);
    /* 20 scans at one voxel size: every one in the median and the range (the old fixed array kept the first 13: median 7, range to 13) */
    enum { N = 20 };
    norm_scan e[N];
    for (int i = 0; i < N; i++) memset(&e[i], 0, sizeof e[i]), e[i].um = 9.362, e[i].air = e[i].pap = e[i].noise = e[i].blur = i + 1;
    norm_recipe t;
    norm_jitter j;
    norm_target(e, N, 0, &t, &j);
    bad |= t.air != 11 || t.noise != 11 || j.air.lo != 1 || j.air.hi != N || j.blur.hi != N;
    printf("norm_eval: %zu urls eval and %zu not, as listed; median of %d scans %g (11), range %g..%g\n", sizeof yes / sizeof *yes, sizeof no / sizeof *no, N, t.air,
           j.air.lo, j.air.hi);
    return bad;
}
ULTRA_TEST(norm_eval);

/* rev2-norm 6: a path with no "<n>um" or "<n>keV" is refused before anything is written (a file with um 0 was dropped by every consumer);
   norm_level_of reads the level of an array url */
int test_norm_units(void)
{
    char d[96], out[200];
    snprintf(d, sizeof d, "/tmp/ultra_norm_units_%d", (int)getpid());
    snprintf(out, sizeof out, "%s.json", d);
    const int64_t z[2] = {-1, -1};
    const int r1 = measure_cmd("/nowhere/PHercX/volumes/scan.zarr", 0, z, "/nowhere/meta.json", out, 0, 0);
    const int r2 = measure_cmd("/nowhere/PHercX/volumes/scan-9.362um.zarr", 0, z, "/nowhere/meta.json", out, 0, 0);
    const int wrote = !access(out, F_OK);
    const int l[5] = {norm_level_of("/x/a.zarr/2"), norm_level_of("/x/a.zarr/0/"), norm_level_of("/x/a.zarr"), norm_level_of("/x/a.zarr/12"), norm_level_of("2")};
    int bad = r1 != 2 || r2 != 2 || wrote || l[0] != 2 || l[1] != 0 || l[2] != 0 || l[3] != 0 || l[4] != 0;
    printf("norm_units: no um rc %d (2), no keV rc %d (2), file written %d (0); levels %d %d %d %d %d (2 0 0 0 0)\n", r1, r2, wrote, l[0], l[1], l[2], l[3], l[4]);
    if (wrote) remove(out);
    return bad;
}
ULTRA_TEST(norm_units);

/* the guard also covers what the new measurements read: measure_store on a reserved z range is refused, and the sampled blocks / patches end below the start */
int test_norm_guard_store(void)
{
    char d[96], g[160], p[200];
    snprintf(d, sizeof d, "/tmp/ultra_norm_g_%d", (int)getpid());
    snprintf(g, sizeof g, "%s/PHerc0125", d);
    snprintf(p, sizeof p, "%s/0", g);
    int64_t sh[3] = {20840, 128, 128};   /* the level-0 Z of PHerc0125: the guard recognises it by its path */
    zarr_group_create(d, 0, nullptr), zarr_group_create(g, 0, nullptr);
    zarr *z = zarr_create(p, 0, sh, (const int[3]){128, 128, 128}, 0, 9.362, nullptr);
    uint8_t *b = malloc((size_t)128 * 128 * 128);
    for (size_t i = 0; i < (size_t)128 * 128 * 128; i++) b[i] = i / 128 % 128 < 64 ? 60 : 150;   /* two grey levels, so the coarse levels have an Otsu split */
    for (int64_t z0 = 0; z0 + 128 <= 13894 + 128; z0 += 128)   /* material up to just past the reserved start, nothing after */
        zarr_write(z, (int64_t[3]){z0, 0, 0}, (int64_t[3]){128, 128, 128}, b);
    free(b);
    zarr_close(z);
    zarr_pyramid(g, 6);
    norm_win w = {-0.03, 0.145, 0, 65535, NAN, NAN, 0, 0};
    scan_res R;
    int64_t all[2] = {-1, -1}, bad_z[2] = {13000, 14500};
    int rc = measure_store(g, 0, bad_z, &w, 9.362, &R), bad = rc != 3;
    int rc2 = measure_store(g, 0, all, &w, 9.362, &R);   /* the whole store: it must measure (rc 0), and only below the reserved start */
    bad |= rc2 != 0 || R.zmax <= 0 || R.zmax + B > 13894;   /* any other return (1: too few blocks) would not have exercised the sampling guard */
    printf("guard: reserved --z rc %d (3); full range rc %d zmax %ld (< 13894)\n", rc, rc2, rc2 ? -1L : (long)R.zmax);
    nftw(d, rm_cb, 8, FTW_DEPTH | FTW_PHYS);
    if (bad) fprintf(stderr, "FAIL norm_guard_store\n");
    return bad;
}
ULTRA_TEST(norm_guard_store);

int test_norm_map(void)
{
    norm_scan e = {.um = 8.64, .level_um = 8.64, .kev = 116, .air = 50, .pap = 150, .noise = 1.2, .blur = 0.9, .win = {.lo = -0.03, .hi = 0.145}};
    norm_scan s = {.um = 2.4, .level_um = 9.6, .kev = 78, .air = 44, .pap = 94, .noise = 0.5, .blur = 0.7, .win = {.lo = -0.03, .hi = 0.21}};
    norm_recipe t = {8.64, 56, 146, 1.2, 0.9};
    uint8_t lut[256], ref[256];
    double xb, xn;
    norm_map(&e, &t, lut, &xb, &xn);
    int bad = xb || xn;
    for (int v = 0; v < 256; v++) bad |= lut[v] != v;
    norm_map(&s, &t, lut, &xb, &xn);
    norm_rewindow(-0.03, 0.21, NORM_LO, NORM_HI, ref);
    for (int v = 0; v < 256; v++) bad |= lut[v] != ref[v];
    double g = 0.24 / 0.175;   /* u8 levels of the source scale by this; the target is not coarser than the source's 9.6 um level (r < 1): no averaging gain */
    bad |= fabs(xb - sqrt(pow(0.9 * 8.64, 2) - pow(0.7 * 9.6, 2)) / 8.64) > 1e-9 || fabs(xn - sqrt(1.2 * 1.2 - pow(g * 0.5, 2))) > 1e-9;
    if (bad) fprintf(stderr, "FAIL norm_map\n");
    return bad;
}
ULTRA_TEST(norm_map);

/* ---- a synthetic store with known trends ---- */

enum { SZ = 256, SY = 512, SBAND = 40 };
static double erf_lut[513];

static double profile(double c)   /* Gaussian edge, sigma 1 */
{
    double f = (c + 8) * 32;
    if (f <= 0) return 0;
    if (f >= 512) return 1;
    int i = (int)f;
    return erf_lut[i] + (f - i) * (erf_lut[i + 1] - erf_lut[i]);
}

/* sheets (pitch 30, thickness 10) inside r < 0.88, air around, mask beyond r = 0.97; papyrus 145 + 20 r + 6 sin(2 pi z / 40), air 55 + 10 z / SZ, noise 3,
   isolated exact zeros at a density 1e-4 inside the sheets */
static void syn_slab(uint8_t *v, int64_t z0, int nz)
{
    const double nzv = 0.8, ny = 0.5, nx = 0.33, k = 1 / sqrt(nzv * nzv + ny * ny + nx * nx);
    uint64_t rs = 11 + z0;
    for (int i = 0; i < 513; i++) erf_lut[i] = 0.5 * (1 + erf((i / 32. - 8) / sqrt(2.)));
    for (int zi = 0; zi < nz; zi++)
        for (int y = 0; y < SY; y++)
            for (int x = 0; x < SY; x++) {
                double zz = z0 + zi, r = hypot(y - SY / 2., x - SY / 2.) / (SY / 2.), air = 55 + 10 * zz / SZ, u;
                size_t i = ((size_t)zi * SY + y) * SY + x;
                double noise = 3 * sqrt(3.) * ((rnd(&rs) >> 11) / 9007199254740992.0 + (rnd(&rs) >> 11) / 9007199254740992.0 + (rnd(&rs) >> 11) / 9007199254740992.0 +
                                                (rnd(&rs) >> 11) / 9007199254740992.0 - 2) / 2;
                if (r > 0.97) { v[i] = 0; continue; }
                if (r > 0.88) u = air + noise;
                else {
                    double m = fmod((nzv * zz + ny * y + nx * x) * k, 30), t = 0, pap = 145 + 20 * r + 6 * sin(6.283185307179586 * zz / SBAND);
                    for (int e = -1; e <= 1; e++) t += profile(m + 30 * e - 10) - profile(m + 30 * e - 20);
                    u = air + (pap - air) * t + noise;
                }
                v[i] = (uint8_t)fmin(fmax(floor(u + 0.5), 1), 255);
                if (r <= 0.88 && (rnd(&rs) >> 40) % 10000 == 0) v[i] = 0;
            }
}

int test_norm_store(void)
{
    char d[96], g[160], p[200];
    snprintf(d, sizeof d, "/tmp/ultra_norm_s_%d", (int)getpid());
    snprintf(g, sizeof g, "%s/syn", d);
    snprintf(p, sizeof p, "%s/0", g);
    int64_t sh[3] = {SZ, SY, SY};
    zarr_group_create(d, 0, nullptr), zarr_group_create(g, 0, nullptr);
    zarr *z = zarr_create(p, 0, sh, (const int[3]){128, 128, 128}, 0, 1, nullptr);
    uint8_t *slab = malloc((size_t)128 * SY * SY);
    for (int64_t z0 = 0; z0 < SZ; z0 += 128) {
        syn_slab(slab, z0, 128);
        zarr_write(z, (int64_t[3]){z0, 0, 0}, (int64_t[3]){128, SY, SY}, slab);
    }
    free(slab);
    zarr_close(z);
    zarr_pyramid(g, 6);
    norm_win w = {-0.03, 0.145, 0, 65535, NAN, NAN, 0.04, 1};     /* z_step 0.04 mm at 1 um: a 40-voxel period */
    scan_res R;
    int64_t all[2] = {-1, -1};
    int rc = measure_store(g, 0, all, &w, 1, &R);
    nftw(d, rm_cb, 8, FTW_DEPTH | FTW_PHYS);
    if (rc) return fprintf(stderr, "FAIL norm_store: rc %d\n", rc), 1;
    const measure_out *m = &R.m;
    double iso = m->iso / m->vox, mid = (m->air + m->pap) / 2;
    printf("store: %d blocks air %.1f papyrus %.1f T_void %.0f (mid %.1f) radial air %+.1f (0) papyrus %+.1f (+20 less the smearing of a 128-voxel block over r +- 0.25: 11..21) se %.1f | z: %d patches drift air %+.1f (+10) pap %+.1f (0) band pap %.2f (6) "
           "period %.0f (40) floor %.2f meta %.2f | iso %.2e (8.3e-5) sat %.0f\n",
           m->nb, m->air, m->pap, m->tv, mid, m->rad[0], m->rad[1], m->rad_se[1], R.zvalid, R.zp[0].drift, R.zp[1].drift, R.zp[1].band, R.zp[1].period, R.zp[1].floor,
           R.zp[1].meta, iso, m->sat);
    int bad = m->nb < 24 || !fp_le(fabs(m->tv - mid), 8) || !fp_lt(11, m->rad[1]) || !fp_lt(m->rad[1], 21) || !fp_le(fabs(m->rad[0]), 3 * m->rad_se[0] + 1) || R.zvalid < 128;
    bad |= fabs(R.zp[0].drift - 10) > 1.5 || fabs(R.zp[1].drift) > 2 || fabs(R.zp[1].band - 6) > 1.5 || fabs(R.zp[1].period - SBAND) > 4 || fabs(R.zp[1].meta - 6) > 1.5;
    bad |= !fp_lt(4, R.zp[1].band / R.zp[1].floor) || !fp_le(fabs(iso / 8.34e-5 - 1), 0.1);   /* 1e-4 less the cube-mates (7^3 * 1e-4) and the 3-voxel margin of each block, (122 / 128)^3 */
    if (bad) fprintf(stderr, "FAIL norm_store: outside tolerance\n");
    return bad;
}
ULTRA_TEST(norm_store);

/* The test exclusion and the shard check (holdout.h; docs/DATA.md 10). */
#include "holdout.h"
#include "ultra.h"
#include "zarr.h"
#include "json.h"
#include "http.h"
#include "label.h"
#include "fp.h"
#include <ftw.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <dirent.h>
#include <zlib.h>

void hx_scan_key(const char *source, char *key, size_t n)
{
    const char *v = strstr(source, "/volumes/");
    if (!v) {   /* no volumes component: the URL without its trailing level */
        size_t l = strlen(source);
        while (l && source[l - 1] == '/') l--;
        size_t e = l;
        while (e && source[e - 1] >= '0' && source[e - 1] <= '9') e--;
        if (e < l && e && source[e - 1] == '/') l = e - 1;
        snprintf(key, n, "%.*s", (int)l, source);
        return;
    }
    const char *o = v;
    while (o > source && o[-1] != '/') o--;
    const char *id = v + 9, *ie = id;
    while (*ie >= '0' && *ie <= '9') ie++;
    if (ie - id < 8) {   /* not a time-stamped id (a DLS store): the whole component, without .zarr */
        ie = id + strcspn(id, "/");
        if (ie - id > 5 && !strncmp(ie - 5, ".zarr", 5)) ie -= 5;
    }
    snprintf(key, n, "%.*s/%.*s", (int)(v - o), o, (int)(ie - id), id);
}

/* ---- the keys of a local array ---- */
static _Thread_local struct { int64_t (*c)[3]; size_t n, cap, root; char sep; int pre; } W;
static int walk_cb(const char *p, const struct stat *, int type, struct FTW *)
{
    if (type != FTW_F) return 0;
    const char *r = p + W.root;
    while (*r == '/') r++;
    const char *b = strrchr(r, '/');
    b = b ? b + 1 : r;
    if (!strcmp(b, "zarr.json") || !strcmp(b, ".zarray") || !strcmp(b, ".zattrs") || !strcmp(b, ".zgroup") || strstr(b, ".tmp")) return 0;
    if (W.pre) {
        if (r[0] != 'c' || r[1] != W.sep) return 0;
        r += 2;
    }
    int64_t c[3];
    for (int a = 0; a < 3; a++) {
        char *e;
        c[a] = strtoll(r, &e, 10);
        if (e == r || c[a] < 0 || (a < 2 ? *e != W.sep : *e != 0)) return 0;
        r = e + 1;
    }
    if (W.n == W.cap) W.cap = W.cap ? 2 * W.cap : 256, W.c = realloc(W.c, W.cap * sizeof *W.c);
    memcpy(W.c[W.n++], c, sizeof c);
    return 0;
}
int hx_chunks(const char *arr, int64_t ch[3], int64_t (**out)[3], size_t *n)
{
    *out = nullptr, *n = 0;
    char rp[PATH_MAX], f[PATH_MAX + 16];
    if (strstr(arr, "://") || !realpath(arr, rp)) return -1;
    uint8_t *raw;
    int v3 = 1;
    snprintf(f, sizeof f, "%s/zarr.json", rp);
    int64_t len = http_get(f, &raw);
    if (len < 0) {
        v3 = 0;
        snprintf(f, sizeof f, "%s/.zarray", rp);
        if ((len = http_get(f, &raw)) < 0) return -1;
    }
    json *j = json_parse((const char *)raw, (size_t)len);
    free(raw);
    if (!j) return -1;
    const json *cs = v3 ? json_path(j, "chunk_grid.configuration.chunk_shape") : json_get(j, "chunks");
    const char *enc = v3 ? json_str(json_path(j, "chunk_key_encoding.name"), "default") : "v2";
    const char *sep = v3 ? json_str(json_path(j, "chunk_key_encoding.configuration.separator"), strcmp(enc, "v2") ? "/" : ".")
                         : json_str(json_get(j, "dimension_separator"), ".");
    int ok = cs && json_at(cs, 2) && !json_at(cs, 3) && (*sep == '/' || *sep == '.');
    for (int a = 0; a < 3 && ok; a++) ch[a] = (int64_t)json_num(json_at(cs, a), 0), ok = ch[a] > 0;
    W = (typeof(W)){.root = strlen(rp), .sep = *sep, .pre = !strcmp(enc, "default")};
    json_free(j);
    if (!ok) return -1;
    nftw(rp, walk_cb, 16, FTW_PHYS);
    *out = W.c, *n = W.n;
    W.c = nullptr;
    return 0;
}

/* ---- a set of chunk coordinates ---- */
typedef struct { uint64_t *k; size_t m; } cset;
static uint64_t ckey(const int64_t c[3]) { return (uint64_t)c[0] << 42 | (uint64_t)c[1] << 21 | (uint64_t)c[2]; }   /* < 2^21 chunks an axis */
static uint64_t cmix(uint64_t z) { z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
static void cset_make(cset *s, int64_t (*c)[3], size_t n)
{
    s->m = 16;
    while (s->m < 2 * n + 16) s->m *= 2;
    s->k = malloc(s->m * 8);
    memset(s->k, 0xff, s->m * 8);
    for (size_t i = 0; i < n; i++) {
        const uint64_t k = ckey(c[i]);
        size_t h = cmix(k) & (s->m - 1);
        while (s->k[h] != UINT64_MAX && s->k[h] != k) h = (h + 1) & (s->m - 1);
        s->k[h] = k;
    }
}
static int cset_has(const cset *s, const int64_t c[3])
{
    const uint64_t k = ckey(c);
    for (size_t h = cmix(k) & (s->m - 1);; h = (h + 1) & (s->m - 1)) {
        if (s->k[h] == k) return 1;
        if (s->k[h] == UINT64_MAX) return 0;
    }
}

int64_t hx_missing(const char *ref, const char *arr) { return hx_missing_z(ref, arr, 0, 0, 0); }
/* the shards of ref whose z extent meets the used range (inside [zlo, zhi), or outside it) and that arr lacks */
int64_t hx_missing_z(const char *ref, const char *arr, int64_t zlo, int64_t zhi, int inside)
{
    int64_t cr[3], ca[3], (*a)[3], (*b)[3];
    size_t na, nb;
    if (hx_chunks(ref, cr, &a, &na)) return -1;
    if (hx_chunks(arr, ca, &b, &nb)) { free(a); return -1; }
    cset s;
    cset_make(&s, b, nb);
    int64_t miss = 0;
    for (size_t i = 0; i < na; i++) {
        const int64_t z0 = a[i][0] * cr[0], z1 = z0 + cr[0];
        const int meets = inside ? z0 < zhi && z1 > zlo : !(zhi > zlo && z0 >= zlo && z1 <= zhi);
        if (!meets) continue;
        int64_t lo[3], hi[3], c[3];
        for (int d = 0; d < 3; d++) lo[d] = a[i][d] * cr[d] / ca[d], hi[d] = ((a[i][d] + 1) * cr[d] - 1) / ca[d];
        int all = 1;
        for (c[0] = lo[0]; c[0] <= hi[0] && all; c[0]++)
            for (c[1] = lo[1]; c[1] <= hi[1] && all; c[1]++)
                for (c[2] = lo[2]; c[2] <= hi[2] && all; c[2]++) all = cset_has(&s, c);
        miss += !all;
    }
    free(s.k), free(a), free(b);
    return miss;
}

/* ---- footprints ---- */
void hx_foot_box(hfoot *f, const int64_t lo0[3], const int64_t hi0[3])
{
    if (f->n == f->cap) f->cap = f->cap ? 2 * f->cap : 1024, f->b = realloc(f->b, f->cap * sizeof *f->b);
    hbox *b = &f->b[f->n++];
    memcpy(b->lo, lo0, sizeof b->lo), memcpy(b->hi, hi0, sizeof b->hi);
}
void hx_foot_free(hfoot *f) { free(f->b); *f = (hfoot){}; }
int hx_each_dep(const char *group, void (*cb)(void *u, const int64_t v[3]), void *u)
{
    char p[PATH_MAX];
    snprintf(p, sizeof p, "%s/dep", group);
    int64_t ch[3], (*c)[3];
    size_t nc;
    if (hx_chunks(p, ch, &c, &nc)) return -1;
    zarr *z = zarr_open(p, nullptr, 0);
    if (!z) { free(c); return -1; }
    const int64_t *S = zarr_shape(z);
    enum { ZS = 32 };
    uint8_t *buf = malloc((size_t)(ch[1] * ch[2] * ZS));
    int bad = 0;
    for (size_t i = 0; i < nc && !bad; i++) {
        int64_t lo[3], n[3];
        for (int a = 0; a < 3; a++) lo[a] = c[i][a] * ch[a], n[a] = lo[a] >= S[a] ? 0 : S[a] - lo[a] < ch[a] ? S[a] - lo[a] : ch[a];
        for (int64_t z0 = 0; z0 < n[0] && n[1] && n[2] && !bad; z0 += ZS) {
            const int64_t nz = n[0] - z0 < ZS ? n[0] - z0 : ZS;
            if (zarr_read(z, (int64_t[3]){lo[0] + z0, lo[1], lo[2]}, (int64_t[3]){nz, n[1], n[2]}, buf)) { bad = 1; break; }
            for (int64_t zz = 0; zz < nz; zz++)
                for (int64_t y = 0; y < n[1]; y++)
                    for (int64_t x = 0; x < n[2]; x++)
                        if (buf[(zz * n[1] + y) * n[2] + x]) cb(u, (const int64_t[3]){lo[0] + z0 + zz, lo[1] + y, lo[2] + x});
        }
    }
    free(buf), free(c);
    zarr_close(z);
    return bad ? -1 : 0;
}

int hx_foot_group(const char *group, const int64_t org[3], int level, hfoot *f)
{
    char p[PATH_MAX];
    snprintf(p, sizeof p, "%s/dep", group);
    int64_t ch[3], (*c)[3];
    size_t nc;
    if (hx_chunks(p, ch, &c, &nc)) { fprintf(stderr, "holdout: %s: cannot list the chunks of its dep array (a local array is needed)\n", group); return -1; }
    zarr *z = zarr_open(p, nullptr, 0);
    if (!z) { free(c); return -1; }
    const int64_t *S = zarr_shape(z);
    enum { ZS = 32 };   /* z planes a read */
    int64_t mx = ch[1] * ch[2] * ZS;
    uint8_t *buf = malloc((size_t)mx), *mark = malloc((size_t)((ch[1] + HX_FOOT) / HX_FOOT * ((ch[2] + HX_FOOT) / HX_FOOT) * (ZS / HX_FOOT)));
    int bad = 0;
    static_assert(ZS % HX_FOOT == 0, "whole footprint cells per read");
    for (size_t i = 0; i < nc && !bad; i++) {
        int64_t lo[3], n[3];
        for (int a = 0; a < 3; a++) lo[a] = c[i][a] * ch[a], n[a] = lo[a] >= S[a] ? 0 : S[a] - lo[a] < ch[a] ? S[a] - lo[a] : ch[a];
        if (!n[0] || !n[1] || !n[2] || ch[0] % HX_FOOT || ch[1] % HX_FOOT || ch[2] % HX_FOOT) { bad = n[0] && n[1] && n[2]; continue; }
        const int64_t my = (n[1] + HX_FOOT - 1) / HX_FOOT, mxx = (n[2] + HX_FOOT - 1) / HX_FOOT;
        for (int64_t z0 = 0; z0 < n[0] && !bad; z0 += ZS) {
            const int64_t nz = n[0] - z0 < ZS ? n[0] - z0 : ZS, mz = (nz + HX_FOOT - 1) / HX_FOOT;
            if (zarr_read(z, (int64_t[3]){lo[0] + z0, lo[1], lo[2]}, (int64_t[3]){nz, n[1], n[2]}, buf)) { bad = 1; break; }
            memset(mark, 0, (size_t)(mz * my * mxx));
            for (int64_t zz = 0; zz < nz; zz++)
                for (int64_t y = 0; y < n[1]; y++) {
                    const uint8_t *r = buf + (zz * n[1] + y) * n[2];
                    for (int64_t x = 0; x < n[2]; x++)
                        if (r[x]) mark[((zz / HX_FOOT) * my + y / HX_FOOT) * mxx + x / HX_FOOT] = 1, f->vox++;
                }
            for (int64_t q = 0; q < mz * my * mxx; q++) {
                if (!mark[q]) continue;
                const int64_t v[3] = {lo[0] + z0 + q / (my * mxx) * HX_FOOT, lo[1] + q / mxx % my * HX_FOOT, lo[2] + q % mxx * HX_FOOT};
                int64_t a0[3], a1[3];
                for (int a = 0; a < 3; a++) a0[a] = (org[a] + v[a]) << level, a1[a] = (org[a] + v[a] + HX_FOOT) << level;
                hx_foot_box(f, a0, a1);
            }
        }
    }
    if (bad) fprintf(stderr, "holdout: %s: cannot read its dep array\n", group);
    free(buf), free(mark), free(c);
    zarr_close(z);
    return bad ? -1 : 0;
}

/* ---- the exclusion grid ---- */
/* squared distance transform of one line (Felzenszwalb and Huttenlocher): f in, d out, n samples at unit spacing */
static void dt1(const float *f, int64_t n, float *d, int64_t *v, float *z)
{
    int64_t k = 0;
    v[0] = 0, z[0] = -3.4e38f, z[1] = 3.4e38f;
    for (int64_t q = 1; q < n; q++) {
        if (f[q] >= 1e30f) continue;   /* an empty sample adds no parabola */
        if (f[v[k]] >= 1e30f) { v[k] = q; continue; }
        float s;
        for (;;) {
            s = ((f[q] + (float)(q * q)) - (f[v[k]] + (float)(v[k] * v[k]))) / (float)(2 * q - 2 * v[k]);
            if (s > z[k] || !k) break;
            k--;
        }
        if (s <= z[k]) { v[k] = q, z[k + 1] = 3.4e38f; continue; }
        k++, v[k] = q, z[k] = s, z[k + 1] = 3.4e38f;
    }
    if (f[v[0]] >= 1e30f) { for (int64_t q = 0; q < n; q++) d[q] = 1e31f; return; }
    k = 0;
    for (int64_t q = 0; q < n; q++) {
        while (z[k + 1] < (float)q) k++;
        d[q] = (float)((q - v[k]) * (q - v[k])) + f[v[k]];
    }
}
int hx_grid(const hfoot *const *f, int nf, const int64_t org[3], int level, const int64_t S[3], double margin, hxgrid *x)
{
    *x = (hxgrid){};
    const int64_t C = HX_CELL, P = (int64_t)ceil(margin / C) + 2;
    int64_t N[3], n[3];
    for (int a = 0; a < 3; a++) n[a] = (S[a] + C - 1) / C, N[a] = n[a] + 2 * P;
    const size_t V = (size_t)N[0] * N[1] * N[2];
    float *D = malloc(V * 4);
    if (!D) return -1;
    for (size_t i = 0; i < V; i++) D[i] = 1e31f;
    int64_t marked = 0;
    for (int k = 0; k < nf; k++)
        for (size_t i = 0; i < f[k]->n; i++) {
            const hbox *b = &f[k]->b[i];
            int64_t c0[3], c1[3];
            int out = 0;
            for (int a = 0; a < 3 && !out; a++) {
                const int64_t g0 = (b->lo[a] >> level) - org[a], g1 = ((b->hi[a] + ((int64_t)1 << level) - 1) >> level) - org[a];   /* sample voxels [g0, g1) */
                c0[a] = (g0 + P * C) / C, c1[a] = (g1 - 1 + P * C) / C;
                if (g1 - 1 + P * C < 0 || c0[a] >= N[a]) out = 1;
                c0[a] = c0[a] < 0 || g0 + P * C < 0 ? 0 : c0[a], c1[a] = c1[a] >= N[a] ? N[a] - 1 : c1[a];
            }
            if (out) continue;
            for (int64_t zc = c0[0]; zc <= c1[0]; zc++)
                for (int64_t yc = c0[1]; yc <= c1[1]; yc++)
                    for (int64_t xc = c0[2]; xc <= c1[2]; xc++) {
                        float *d = &D[((size_t)zc * N[1] + yc) * N[2] + xc];
                        marked += *d != 0, *d = 0;
                    }
        }
    if (!marked) { free(D); return 0; }
    /* the squared distance in cells along x, y, z */
    const int64_t L = N[0] > N[1] ? (N[0] > N[2] ? N[0] : N[2]) : (N[1] > N[2] ? N[1] : N[2]);
    float *fi = malloc(L * 4), *fo = malloc(L * 4), *zz = malloc((L + 1) * 4);
    int64_t *vv = malloc(L * 8);
    for (int ax = 2; ax >= 0; ax--) {
        const int64_t st = ax == 2 ? 1 : ax == 1 ? N[2] : N[1] * N[2], len = N[ax];
        for (size_t base = 0; base < V; base++) {
            const int64_t c[3] = {(int64_t)(base / ((size_t)N[1] * N[2])), (int64_t)(base / N[2] % N[1]), (int64_t)(base % N[2])};
            if (c[ax]) continue;   /* a line starts at coordinate 0 of its axis */
            for (int64_t q = 0; q < len; q++) fi[q] = D[base + q * st];
            dt1(fi, len, fo, vv, zz);
            for (int64_t q = 0; q < len; q++) D[base + q * st] = fo[q];
        }
    }
    free(fi), free(fo), free(zz), free(vv);
    /* a cell is out when a point of it can lie within the margin of a marked cell: centre distance - one cell diagonal <= margin */
    const double lim = margin + C * sqrt(3.0);
    x->g = calloc((size_t)n[0] * n[1] * n[2], 1);
    memcpy(x->n, n, sizeof x->n);
    for (int64_t zc = 0; zc < n[0]; zc++)
        for (int64_t yc = 0; yc < n[1]; yc++)
            for (int64_t xc = 0; xc < n[2]; xc++) {
                const float d = D[((size_t)(zc + P) * N[1] + yc + P) * N[2] + xc + P];
                const int o = d < 1e30f && sqrt((double)d) * C <= lim;
                x->g[(zc * n[1] + yc) * n[2] + xc] = (uint8_t)o, x->ncell += o;
            }
    free(D);
    if (!x->ncell) { free(x->g), x->g = nullptr; return 0; }
    uLong h = crc32(0, x->g, (uInt)(n[0] * n[1] * n[2]));
    x->sig = (uint64_t)h << 32 ^ (uint64_t)n[0] << 40 ^ (uint64_t)n[1] << 20 ^ (uint64_t)n[2] ^ (uint64_t)x->ncell * 0x9e3779b97f4a7c15ull;
    return 0;
}
void hx_grid_free(hxgrid *x) { free(x->g); *x = (hxgrid){}; }
void hx_grid_or(hxgrid *x, hxgrid *y)
{
    if (y->g && !x->g) *x = *y, *y = (hxgrid){};
    else if (y->g) {
        const size_t V = (size_t)x->n[0] * x->n[1] * x->n[2];
        x->ncell = 0;
        for (size_t i = 0; i < V; i++) x->g[i] |= y->g[i], x->ncell += x->g[i];
        x->sig = (uint64_t)crc32(0, x->g, (uInt)V) << 32 ^ (uint64_t)x->n[0] << 40 ^ (uint64_t)x->n[1] << 20 ^ (uint64_t)x->n[2] ^ (uint64_t)x->ncell * 0x9e3779b97f4a7c15ull;
    }
    hx_grid_free(y);
}

int64_t hx_clear(const hxgrid *x, const int64_t lo[3], const int64_t m[3], uint8_t *ink, uint8_t *dep, uint8_t *soft)
{
    if (!x || !x->g) return 0;
    const int64_t C = HX_CELL, *n = x->n;
    int64_t cl = 0;
    for (int64_t z = 0; z < m[0]; z++) {
        const int64_t gz = lo[0] + z;
        if (gz < 0 || gz >= n[0] * C) continue;
        for (int64_t y = 0; y < m[1]; y++) {
            const int64_t gy = lo[1] + y;
            if (gy < 0 || gy >= n[1] * C) continue;
            const uint8_t *row = x->g + ((gz / C) * n[1] + gy / C) * n[2];
            const size_t ob = (size_t)((z * m[1] + y) * m[2]);
            int64_t x0 = lo[2] < 0 ? 0 : lo[2];
            const int64_t xe = lo[2] + m[2] < n[2] * C ? lo[2] + m[2] : n[2] * C;
            while (x0 < xe) {
                const int64_t x1 = (x0 / C + 1) * C < xe ? (x0 / C + 1) * C : xe;
                if (row[x0 / C]) {
                    const size_t a = ob + (size_t)(x0 - lo[2]), k = (size_t)(x1 - x0);
                    if (dep) for (size_t i = 0; i < k; i++) cl += dep[a + i] != 0;
                    if (dep) memset(dep + a, 0, k);
                    if (ink) memset(ink + a, LABEL_UNK, k);
                    if (soft) memset(soft + a, 0, k);
                }
                x0 = x1;
            }
        }
    }
    return cl;
}

/* ---- test: the grid against brute force, the clear, the key and the shard check ---- */
/* ---- across scans ---- */
void hx_scan_scroll(const char *key, char *scroll, size_t n)
{
    const char *s = strrchr(key, '/');
    size_t d = 0;
    while (s && s[1 + d] >= '0' && s[1 + d] <= '9') d++;
    if (!s || strstr(key, "://") || d < 8 || s[1 + d] || strchr(key, '/') != s) snprintf(scroll, n, "%s", key);
    else snprintf(scroll, n, "%.*s", (int)(s - key), key);
}

/* the Paris4 slab (docs/DATA.md 9): level-0 z 28080..56316 of the 78 keV scan, the z extent of the 1.129 um crop scan rounded out to whole
   level-2 planes (it holds the 137 keV crop too), every y and x of the scan (75784 x 32693 x 32693 at level 0). The yardstick of the
   generalisation number and the crop scans' transfer number: no training run trains on it, on any scan of the scroll */
static const struct { const char *scan; hbox b; const char *why; } HELD[] = {
    {"PHercParis4/20260411134726", {{28080, 0, 0}, {56316, 32693, 32693}}, "the Paris4 held-out slab (docs/DATA.md 9)"},
};
int hx_held(int i, const char **scan, hbox *b, const char **why)
{
    if (i < 0 || i >= (int)(sizeof HELD / sizeof *HELD)) return -1;
    *scan = HELD[i].scan, *b = HELD[i].b, *why = HELD[i].why;
    return 0;
}

static double field_max(const xreg *r)
{
    double m = 0;
    if (!r->D) return 0;
    const size_t cnt = (size_t)r->n[0] * r->n[1] * r->n[2] * 3;
    for (size_t i = 0; i < cnt; i++) {
        const double v = fabs((double)r->D[i]);
        if (fp_isfinite(v) && v > m) m = v;
        else if (!fp_isfinite(v)) return INFINITY;   /* a bad field: nothing is bounded */
    }
    return m;
}
static int map_step(hxmap *m, const char *dir, int fwd)
{
    const int k = m->n;
    if (xreg_load(&m->r[k], dir)) { free(m->r[k].D); m->r[k].D = nullptr; return -1; }
    m->dm[k] = field_max(&m->r[k]);
    if (!fp_isfinite(m->dm[k])) { free(m->r[k].D); m->r[k].D = nullptr; return -1; }
    m->fwd[k] = fwd;
    snprintf(m->dir[k], sizeof m->dir[k], "%s", dir);
    m->n++;
    return 0;
}
int hx_map_open(const char *root, const char *a, const char *b, hxmap *m)
{
    *m = (hxmap){};
    char sa[256], sb[256], d[1024], t[1024];
    hx_scan_scroll(a, sa, sizeof sa), hx_scan_scroll(b, sb, sizeof sb);
    if (strcmp(sa, sb) || !strcmp(sa, a) || !strcmp(a, b)) return 1;
    const char *ia = a + strlen(sa) + 1, *ib = b + strlen(sb) + 1;
    struct stat st;
    snprintf(d, sizeof d, "%s/%s/transforms/%s_to_%s", root, sa, ia, ib);   /* a moving, b fixed */
    if (!stat(d, &st)) return map_step(m, d, 1);
    snprintf(d, sizeof d, "%s/%s/transforms/%s_to_%s", root, sa, ib, ia);   /* b moving, a fixed */
    if (!stat(d, &st)) return map_step(m, d, 0);
    /* both moving onto one fixed scan F: a -> F -> b */
    snprintf(d, sizeof d, "%s/%s/transforms", root, sa);
    DIR *dd = opendir(d);
    if (!dd) return 1;
    const struct dirent *e;
    const size_t la = strlen(ia);
    int r = 1;
    while (r == 1 && (e = readdir(dd))) {
        if (strncmp(e->d_name, ia, la) || strncmp(e->d_name + la, "_to_", 4)) continue;
        const char *f = e->d_name + la + 4;
        snprintf(t, sizeof t, "%s/%s_to_%s", d, ib, f);
        if (stat(t, &st)) continue;
        char ta[1100];
        snprintf(ta, sizeof ta, "%s/%s", d, e->d_name);
        r = map_step(m, ta, 1) || map_step(m, t, 0) ? -1 : 0;
    }
    closedir(dd);
    if (r) hx_map_close(m);
    return r;
}
void hx_map_close(hxmap *m)
{
    for (int k = 0; k < 2; k++) free(m->r[k].D);
    *m = (hxmap){};
}
/* one step on a continuous box (x y z, level-0 coordinates) */
static void step_box(const xreg *r, int fwd, double dm, double lo[3], double hi[3])
{
    const double (*A)[4] = fwd ? r->T : r->Ti;
    if (!fwd) for (int a = 0; a < 3; a++) lo[a] -= dm, hi[a] += dm;   /* fixed -> moving: p + D(p), then T^-1 */
    double nl[3] = {INFINITY, INFINITY, INFINITY}, nh[3] = {-INFINITY, -INFINITY, -INFINITY};
    for (int c = 0; c < 8; c++) {
        const double p[3] = {c & 1 ? hi[0] : lo[0], c & 2 ? hi[1] : lo[1], c & 4 ? hi[2] : lo[2]};
        for (int a = 0; a < 3; a++) {
            const double q = A[a][0] * p[0] + A[a][1] * p[1] + A[a][2] * p[2] + A[a][3];
            nl[a] = q < nl[a] ? q : nl[a], nh[a] = q > nh[a] ? q : nh[a];
        }
    }
    for (int a = 0; a < 3; a++) lo[a] = nl[a], hi[a] = nh[a];
    if (fwd) for (int a = 0; a < 3; a++) lo[a] -= dm, hi[a] += dm;   /* moving -> fixed: p = T m - D(p) */
}
void hx_map_box(const hxmap *m, const hbox *in, hbox *out)
{
    /* voxel v covers [v - 0.5, v + 0.5): the box [lo, hi) is [lo - 0.5, hi - 0.5] in x y z */
    double lo[3], hi[3];
    for (int a = 0; a < 3; a++) lo[a] = (double)in->lo[2 - a] - 0.5, hi[a] = (double)in->hi[2 - a] - 0.5;
    for (int k = 0; k < m->n; k++) step_box(&m->r[k], m->fwd[k], m->dm[k], lo, hi);
    for (int a = 0; a < 3; a++) out->lo[2 - a] = (int64_t)floor(lo[a] + 0.5) - 1, out->hi[2 - a] = (int64_t)ceil(hi[a] + 0.5) + 1;   /* one voxel more: rounding */
}
void hx_map_foot(const hxmap *m, const hfoot *in, hfoot *out)
{
    *out = (hfoot){.vox = in->vox};
    for (size_t i = 0; i < in->n; i++) {
        hbox b;
        hx_map_box(m, &in->b[i], &b);
        hx_foot_box(out, b.lo, b.hi);
    }
}

#include <unistd.h>
static int rm_cb(const char *p, const struct stat *, int, struct FTW *) { return remove(p); }
static int test_holdout(void)
{
    int bad = 0;
    char k[200];
    hx_scan_key("https://x/volcomp/PHerc1667/volumes/20251208130119-2.4um.zarr/2", k, sizeof k);
    bad |= strcmp(k, "PHerc1667/20251208130119");
    hx_scan_key("/vesuvius/nas/volcomp/PHerc1667/volumes/20251208130119-2.4um-other.zarr/0", k, sizeof k);
    bad |= strcmp(k, "PHerc1667/20251208130119");
    hx_scan_key("/d/PHercParis2Fr47/volumes/dls-7.91um.zarr/1", k, sizeof k);
    bad |= strcmp(k, "PHercParis2Fr47/dls-7.91um");
    /* a footprint box in a sample at level 1 (org 10, 0, 0): every cell within the margin of it is excluded, none beyond margin + a diagonal */
    hfoot f = {};
    hx_foot_box(&f, (const int64_t[3]){2 * (10 + 40), 2 * 30, 2 * 30}, (const int64_t[3]){2 * (10 + 44), 2 * 34, 2 * 34});   /* sample voxels [40,44) [30,34)^2 */
    const hfoot *fp = &f;
    const int64_t S[3] = {160, 96, 128};
    for (int mi = 0; mi < 3; mi++) {
        const double M = (double[]){0, 10, 37}[mi];
        hxgrid x;
        bad |= hx_grid(&fp, 1, (const int64_t[3]){10, 0, 0}, 1, S, M, &x) || !x.g;
        int64_t wrong = 0, out = 0;
        for (int64_t zc = 0; x.g && zc < x.n[0]; zc++)
            for (int64_t yc = 0; yc < x.n[1]; yc++)
                for (int64_t xc = 0; xc < x.n[2]; xc++) {
                    /* brute force: the least and the greatest distance from the cell's points to the box */
                    double lo2 = 0;
                    const int64_t c[3] = {zc, yc, xc}, b0[3] = {40, 30, 30}, b1[3] = {44, 34, 34};
                    for (int a = 0; a < 3; a++) {
                        const double p0 = c[a] * HX_CELL, p1 = p0 + HX_CELL;
                        const double g = p1 <= b0[a] ? b0[a] - p1 : p0 >= b1[a] ? p0 - b1[a] : 0;
                        lo2 += g * g;
                    }
                    const int ex = x.g[(zc * x.n[1] + yc) * x.n[2] + xc];
                    out += ex;
                    wrong += sqrt(lo2) <= M && !ex;                                              /* within the margin and kept: a leak */
                    wrong += sqrt(lo2) > M + 2 * HX_CELL * sqrt(3.0) && ex;                        /* far and excluded: more than the rounding */
                }
        /* the clear: a box of the sample, every dep voxel in an excluded cell zeroed and counted, the rest kept */
        enum { B = 64 };
        static uint8_t dp[B * B * B], ik[B * B * B];
        memset(dp, 1, sizeof dp), memset(ik, 255, sizeof ik);
        const int64_t lo[3] = {20, 10, -8};
        const int64_t cl = hx_clear(&x, lo, (const int64_t[3]){B, B, B}, ik, dp, nullptr);
        int64_t zero = 0, cbad = 0;
        for (int64_t i = 0; i < B * B * B; i++) {
            const int64_t v[3] = {lo[0] + i / (B * B), lo[1] + i / B % B, lo[2] + i % B};
            const int in = v[2] >= 0 && x.g[((v[0] / HX_CELL) * x.n[1] + v[1] / HX_CELL) * x.n[2] + v[2] / HX_CELL];
            zero += !dp[i], cbad += in != !dp[i] || in != (ik[i] == LABEL_UNK);
        }
        printf("  holdout: margin %g: %lld of %lld cells excluded, %lld wrong; clear %lld voxels (%lld zeroed, %lld wrong)\n", M, (long long)out,
               (long long)(x.n[0] * x.n[1] * x.n[2]), (long long)wrong, (long long)cl, (long long)zero, (long long)cbad);
        bad |= wrong || cl != zero || cbad || !out;
        hx_grid_free(&x);
    }
    /* a footprint outside the margin: no grid */
    hfoot far = {};
    hx_foot_box(&far, (const int64_t[3]){2 * 1000, 0, 0}, (const int64_t[3]){2 * 1004, 4, 4});
    const hfoot *ffar = &far;
    hxgrid xf;
    bad |= hx_grid(&ffar, 1, (const int64_t[3]){10, 0, 0}, 1, S, 37, &xf) || xf.g;
    hx_foot_free(&f), hx_foot_free(&far);
    /* the footprint of a group's dep array, and the shard check of one array against another */
    char d[96], p[160];
    snprintf(d, sizeof d, "/tmp/ultra_test_holdout.%d", (int)getpid());
    nftw(d, rm_cb, 16, FTW_DEPTH | FTW_PHYS);
    mkdir(d, 0777);
    snprintf(p, sizeof p, "%s/dep", d);
    zarr *z = zarr_create(p, 0, (const int64_t[3]){64, 64, 64}, (const int[3]){32, 32, 32}, 0, 1.0, nullptr);
    static uint8_t one[4 * 4 * 4];
    memset(one, 140, sizeof one);
    bad |= !z || zarr_write(z, (const int64_t[3]){36, 4, 8}, (const int64_t[3]){4, 4, 4}, one);
    zarr_close(z);
    hfoot g = {};
    bad |= hx_foot_group(d, (const int64_t[3]){100, 0, 0}, 2, &g) || g.n != 1 || g.vox != 64 || g.b[0].lo[0] != (100 + 36 / HX_FOOT * HX_FOOT) * 4 ||
           g.b[0].hi[2] != (8 / HX_FOOT * HX_FOOT + HX_FOOT) * 4;
    hx_foot_free(&g);
    snprintf(p, sizeof p, "%s/a", d);
    z = zarr_create(p, 0, (const int64_t[3]){64, 64, 64}, (const int[3]){32, 32, 32}, 0, 1.0, nullptr);
    static uint8_t full[64 * 64 * 64];
    memset(full, 7, sizeof full);
    bad |= !z || zarr_write(z, (const int64_t[3]){0, 0, 0}, (const int64_t[3]){64, 64, 64}, full);
    zarr_close(z);
    char q[160];
    snprintf(q, sizeof q, "%s/b", d);
    z = zarr_create(q, 0, (const int64_t[3]){64, 64, 64}, (const int[3]){32, 32, 32}, 0, 1.0, nullptr);
    bad |= !z || zarr_write(z, (const int64_t[3]){0, 0, 0}, (const int64_t[3]){32, 64, 64}, full);   /* the z 32.. half unwritten */
    zarr_close(z);
    const int64_t m0 = hx_missing(p, q), m1 = hx_missing_z(p, q, 32, 64, 0), m2 = hx_missing_z(p, q, 0, 32, 1), m3 = hx_missing(p, p);
    printf("  holdout: shards missing: %lld of 8 (4 expected), training outside z 32:64 %lld (0), testing inside z 0:32 %lld (0), itself %lld (0)\n", (long long)m0,
           (long long)m1, (long long)m2, (long long)m3);
    bad |= m0 != 4 || m1 != 0 || m2 != 0 || m3 != 0 || hx_missing("https://x/y.zarr", p) != -1;
    /* a v3 array's keys ("c/z/y/x"): against the v2 one of the same grid */
    char r3[160];
    snprintf(r3, sizeof r3, "%s/v3", d);
    z = zarr_create(r3, 1, (const int64_t[3]){64, 64, 64}, (const int[3]){32, 32, 32}, 0, 1.0, nullptr);
    bad |= !z || zarr_write(z, (const int64_t[3]){32, 0, 0}, (const int64_t[3]){32, 64, 64}, full);   /* the z 0.. half unwritten */
    zarr_close(z);
    int64_t c3[3], (*k3)[3];
    size_t n3 = 0;
    const int l3 = hx_chunks(r3, c3, &k3, &n3);
    const int64_t m4 = hx_missing(p, r3), m5 = hx_missing(r3, p);
    printf("  holdout: v3 keys: %zu chunks listed (4), %lld of the v2 array's missing in it (4), %lld of its in the v2 one (0)\n", n3, (long long)m4, (long long)m5);
    bad |= l3 || n3 != 4 || c3[0] != 32 || m4 != 4 || m5 != 0;
    free(k3);
    nftw(d, rm_cb, 16, FTW_DEPTH | FTW_PHYS);
    return bad;
}
ULTRA_TEST(holdout);

/* holdmap: boxes carried across scans of one scroll. Records under a temporary root: B_to_A (scale 0.5, a shear and a shift, a field of
   displacements up to 3.2 voxels) and C_to_A (a shift). Points drawn in a box of one scan and mapped exactly (xreg_map / xreg_inv, each step)
   all lie in hx_map_box's box on the other scan, which is at most the field's and the rounding's few voxels larger than the corners' hull;
   A -> B, B -> A, B -> C (through A); no record between scrolls or for an unknown scan; the scroll of a key; the held-region table */
static void put(const char *path, const void *b, size_t n)
{
    FILE *f = fopen(path, "wb");
    if (f) fwrite(b, 1, n, f), fclose(f);
}
static int test_holdmap(void)
{
    int bad = 0;
    char sc[256], d[200], q[300];
    hx_scan_scroll("PHercParis4/20260411134726", sc, sizeof sc), bad |= strcmp(sc, "PHercParis4");
    hx_scan_scroll("https://x/y/1", sc, sizeof sc), bad |= strcmp(sc, "https://x/y/1");
    hx_scan_scroll("PHercParis2Fr47/dls-7.91um", sc, sizeof sc), bad |= strcmp(sc, "PHercParis2Fr47/dls-7.91um");
    const char *hs, *why;
    hbox hb;
    bad |= hx_held(0, &hs, &hb, &why) || strcmp(hs, "PHercParis4/20260411134726") || hb.lo[0] != 28080 || hb.hi[0] != 56316 || hx_held(1, &hs, &hb, &why) != -1;
    snprintf(d, sizeof d, "/tmp/ultra_test_holdmap.%d", (int)getpid());
    nftw(d, rm_cb, 16, FTW_DEPTH | FTW_PHYS);
    const char *mk[] = {"", "/PHercT", "/PHercT/transforms", "/PHercT/transforms/20250000000002_to_20250000000001", "/PHercT/transforms/20250000000003_to_20250000000001"};
    for (int i = 0; i < 5; i++) snprintf(q, sizeof q, "%s%s", d, mk[i]), mkdir(q, 0700);
    snprintf(q, sizeof q, "%s%s/transform.json", d, mk[3]);
    const char *t1 = "{\"transformation_matrix\": [[0.5, 0.01, 0.002, 300], [-0.012, 0.5, 0.003, 120.5], [0.001, -0.004, 0.5, 2000]]}";
    put(q, t1, strlen(t1));
    snprintf(q, sizeof q, "%s%s/field.json", d, mk[3]);
    const char *f1 = "{\"shape\": [3, 3, 3, 3], \"origin_xyz\": [200, 100, 1900], \"spacing\": 300}";
    put(q, f1, strlen(f1));
    float D[81];
    for (int i = 0; i < 81; i++) D[i] = (float)(((i * 37) % 17) - 8) * 0.4f;   /* -3.2 .. 3.2 */
    snprintf(q, sizeof q, "%s%s/field.f32", d, mk[3]);
    put(q, D, sizeof D);
    snprintf(q, sizeof q, "%s%s/transform.json", d, mk[4]);
    const char *t2 = "{\"transformation_matrix\": [[1, 0, 0, -50], [0, 1, 0, 0], [0, 0, 1, 700]]}";
    put(q, t2, strlen(t2));
    const char *A = "PHercT/20250000000001", *B = "PHercT/20250000000002", *C = "PHercT/20250000000003";
    xreg rb = {}, rc = {};
    char rd[300];
    snprintf(rd, sizeof rd, "%s%s", d, mk[3]), bad |= xreg_load(&rb, rd);
    snprintf(rd, sizeof rd, "%s%s", d, mk[4]), bad |= xreg_load(&rc, rd);
    /* from -> to: 0 A->B, 1 B->A, 2 B->C */
    const char *fr[3] = {A, B, B}, *to[3] = {B, A, C};
    const hbox in[3] = {{{2100, 150, 250}, {2400, 500, 700}}, {{100, 40, 80}, {300, 400, 500}}, {{100, 40, 80}, {300, 400, 500}}};
    uint64_t rs = 7;
    for (int t = 0; t < 3 && !bad; t++) {
        hxmap m;
        const int r = hx_map_open(d, fr[t], to[t], &m);
        bad |= r != 0 || m.n != (t == 2 ? 2 : 1);
        if (r) break;
        hbox o;
        hx_map_box(&m, &in[t], &o);
        int64_t miss = 0;
        double el[3] = {1e30, 1e30, 1e30}, eh[3] = {-1e30, -1e30, -1e30};   /* the points' hull, z y x */
        for (int i = 0; i < 4000; i++) {
            double p[3], x[3], y[3];
            for (int a = 0; a < 3; a++) p[a] = (double)in[t].lo[2 - a] - 0.5 + (double)((rs = cmix(rs + 0x9e3779b97f4a7c15ull)) >> 11) * 0x1p-53 * (double)(in[t].hi[2 - a] - in[t].lo[2 - a]);
            if (i < 8) for (int a = 0; a < 3; a++) p[a] = (double)(i >> a & 1 ? in[t].hi[2 - a] : in[t].lo[2 - a]) - 0.5;
            if (t == 0) xreg_map(&rb, p, x);                                      /* A fixed -> B moving */
            else if (t == 1) xreg_inv(&rb, p, x);                                 /* B moving -> A fixed */
            else xreg_inv(&rb, p, y), xreg_map(&rc, y, x);                        /* B -> A -> C */
            for (int a = 0; a < 3; a++) {
                const int64_t v = (int64_t)floor(x[a] + 0.5);
                miss += v < o.lo[2 - a] || v >= o.hi[2 - a];
                el[2 - a] = x[a] < el[2 - a] ? x[a] : el[2 - a], eh[2 - a] = x[a] > eh[2 - a] ? x[a] : eh[2 - a];
            }
        }
        double slack = 0;   /* how far the box reaches past the points' hull */
        for (int a = 0; a < 3; a++) {
            const double s0 = el[a] + 0.5 - (double)o.lo[a], s1 = (double)o.hi[a] - (eh[a] + 0.5);
            slack = s0 > slack ? s0 : slack, slack = s1 > slack ? s1 : slack;
        }
        printf("  holdmap: %s -> %s: box z %lld..%lld y %lld..%lld x %lld..%lld, %lld of 4000 points outside it (0), reaching %.1f voxels past them\n", fr[t], to[t],
               (long long)o.lo[0], (long long)o.hi[0], (long long)o.lo[1], (long long)o.hi[1], (long long)o.lo[2], (long long)o.hi[2], (long long)miss, slack);
        bad |= miss != 0 || slack > (t == 0 ? 2 * 3.2 * 2 + 3 : 2 * 3.2 + 3) + 0.05 * (in[t].hi[0] - in[t].lo[0]);   /* the field both ways, rounding, the shear's hull */
        hx_map_close(&m);
    }
    hxmap m;
    bad |= hx_map_open(d, A, "PHercU/20250000000002", &m) != 1 || hx_map_open(d, A, "PHercT/20250000000009", &m) != 1 || hx_map_open(d, A, A, &m) != 1;
    free(rb.D), free(rc.D);
    nftw(d, rm_cb, 16, FTW_DEPTH | FTW_PHYS);
    return bad;
}
ULTRA_TEST(holdmap);

#include "ssl_data.h"
#include "data.h"
#include "json.h"
#include "norm.h"
#include "ultra.h"
#include "zarr.h"
#include "ssl_views.h"
#include "xreg.h"
#include <dirent.h>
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
#include <zstd.h>

/* Every number below has a source; none is tuned here.
   docs/NORM.md, "What the transform does not remove" (measured inside the 13 evaluation scans after one filter per scan): */
static const double LEV_SD[2] = {3.7, 5.7};   /* air, papyrus level: two blocks one window apart differ by this sd; a view gets 1 / sqrt 2 of it, so two views differ by it */
static const double RESP_SD = 0.10;           /* sd of the log edge response at RESP_F between parts of one scan */
static const double RESP_F = 0.20;            /* cycles / voxel */
/* Noise sigma min..max: the corpus as stored (docs/NORM.md, "Ranges for augmentation", all 39 scans on the q 8 stores: min 0.351) and the 13
   evaluation scans as the prize model reads them (ultra norm on the published lossless arrays, non-reserved z, 2026-12-04: 0.677-1.109, median 0.897;
   the q 8 stores read 0.396-0.631 for the same scans). The corpus medians below are for a scan without an ultra norm measurement (its store's). */
static const double NOISE_R[2] = {0.351, 1.109};
static const double MED_AIR = 54.91, MED_PAP = 138, MED_NOISE = 0.547;
/* docs/NORM.md, the same table: edge blur sigma (voxels of the measured level), the median over all 39 scans (a scan without a measurement) and
   over the 13 evaluation scans (whose median response is the equalisation target, so an equalised scan has it) */
static const double MED_BLUR = 0.823, MED_BLUR_EVAL = 0.805;
/* docs/SSL.md 1 "Masking" (upstream: applied with probability 0.5, ratio 0.1-0.5; blocks of 16-32 and 64-128 voxels, 128-256 in 512^3 globals) */
static const double MASK_P = 0.5, MASK_R[2] = {0.1, 0.5};
static const int MASK_B[3][2] = {{16 / SSLD_TOK, 32 / SSLD_TOK}, {64 / SSLD_TOK, 128 / SSLD_TOK}, {128 / SSLD_TOK, 256 / SSLD_TOK}};   /* tokens */
static const double UM_LO = 7.99, UM_HI = 10;   /* "the 8-9 um level": 8.0 (0.5 um x 16) .. 9.6 (2.4 um x 4), as ultra norm measures the fine scans */

const int ssld_perm[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};

typedef struct {
    char path[384], scroll[48], id[16];
    char rd[384];              /* the local copy the voxels are read from (corpus_root); "": path itself. path stays the identity (guard, norm,
                                  index, manifest) */
    int level;
    double um;                 /* voxel size at the level */
    int64_t S[3], zlim;        /* shape at the level; exclusive z limit the draws keep to (z_use: rlim, or the volume's z under ALLOW) */
    int64_t rlim;              /* the REFUSE limit: norm_z_reserved and the reserved table, whichever is lower, and a GP partner's (gp_limits);
                                  under ALLOW a draw or read past it marks the run (data_saw_mark) */
    int64_t czlim;             /* read from a local copy: the z limit it was copied to (its shards end at or above it); 0: not a copy */
    int64_t cn[3];             /* cells of SSLD_CELL voxels */
    uint8_t *fill;             /* per cell: share of its level-5 voxels that are not mask, x 255 rounded up; 0 for cells not wholly below zlim */
    double *zc, tot, p;        /* inclusive prefix of the fill over cell planes; non-mask voxels; draw probability */
    double noise, lev[2];      /* the scan's white-equivalent noise sigma; air and papyrus levels after its equalisation */
    double blur;               /* the edge blur sigma of its base grey (what a view's ref has), voxels of its level */
    eq_filter eq;
    int has_norm, has_eq;
    zarr *z;
} svol;
typedef struct { int mov, fix; char dir[400]; xreg r; double w, p; } spair;   /* a registration record between two corpus volumes; w: min of their non-mask voxels */
struct ssld_src {
    ssld_opt o;
    ssld_shape std, lng;
    int nv;
    svol *v;
    double *cum;
    int npr;
    spair *pr;
    double *pcum;
};

static uint64_t rng(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static double unif(uint64_t *s) { return (double)(rng(s) >> 11) * 0x1p-53; }
static double gaus(uint64_t *s)
{
    const double u1 = unif(s), u2 = unif(s);
    return sqrt(-2 * log(1 - u1)) * cos(2 * M_PI * u2);
}
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + (double)t.tv_nsec * 1e-9; }
static int identity(const eq_filter *e) { return e->g == 1 && e->o == 0 && e->sb < 0.05 && e->c == 0; }
static int test_noiseless;   /* tests: every view drawn without noise (the plan sets it, so ssld_load's second plan keeps it) */
/* views made on the device (ssld_opt.views_gpu), unless this thread's draw asks for host views (ssld_draw_views) */
struct ssld_src;
static _Thread_local int host_views;
static int vgpu_of(const struct ssld_src *S);

/* ---- the held-out list: scans and scrolls that stay out of training whole, as yardsticks (docs/SSL.md, "Ink target order" 2 and "Yardsticks,
   ranked" 2; the leave-one-scroll-out scroll, "Ink target order" 3). Matched like the reserved table, by scroll directory and volume id in the
   path, so every scan of a held-out scroll is refused, wherever it is stored. An entry with a volume id matches that id anywhere in the path
   (a store copied or renamed out of its scroll directory keeps its id); held_real also resolves a local path's links (rev-data 11). ---- */
int ssld_held(const char *list, const char *path, char *why, size_t n)
{
    if (!list) list = SSLD_HELD;
    for (const char *p = list; path && *p;) {
        const char *e = strchr(p, ',');
        const size_t L = e ? (size_t)(e - p) : strlen(p);
        char ent[96], d[80];
        if (L && L < 64) {
            memcpy(ent, p, L), ent[L] = 0;
            char *id = strchr(ent, '/');
            if (id) *id++ = 0;
            const size_t ls = strlen(ent);
            snprintf(d, sizeof d, "/%s/", ent);
            const int sc = ls && (strstr(path, d) || (!strncmp(path, ent, ls) && path[ls] == '/'));
            if ((sc && (!id || !*id || strstr(path, id))) || (id && strlen(id) >= 8 && strstr(path, id))) {
                if (why) snprintf(why, n, "%s is held out (%s%s%s on the held-out list)", path, ent, id ? "/" : "", id ? id : "");
                return 1;
            }
        }
        p = e ? e + 1 : p + L;
    }
    return 0;
}

/* ssld_held of a path or, for a local path, of where its links lead (a store linked in under another name) */
static int held_real(const char *held, const char *path)
{
    if (ssld_held(held, path, nullptr, 0)) return 1;
    char *r = path[0] == '/' ? realpath(path, nullptr) : nullptr;
    const int h = r && strcmp(r, path) && ssld_held(held, r, nullptr, 0);
    free(r);
    return h;
}
/* ---- the guard: the exclusive z limit of a volume at a level, and the check every read goes through ---- */
static int64_t z_limit(const char *held, const char *path, int level, const int64_t S[3])   /* the REFUSE limit, whatever the mode (svol rlim) */
{
    if (held_real(held, path)) return 0;
    int64_t lim = norm_z_reserved(path, level, S);
    if (lim > S[0]) lim = S[0];
    if (lim < 0) lim = 0;
    char why[200];
    int64_t lo = 0, hi = lim;   /* the largest z1 <= lim whose box [0, z1) the reserved table accepts (it knows the reserved volumes by id, norm by scroll) */
    while (lo < hi) {
        const int64_t m = (lo + hi + 1) / 2;
        const double box[6] = {0, (double)(m << level), 0, 1, 0, 1};
        if (data_reserved_hit(path, box, why, sizeof why)) hi = m - 1; else lo = m;
    }
    return lo;
}
/* the limit draws keep to: the REFUSE limit under REFUSE; under ALLOW the volume's own z (a held-out volume stays at 0: held out is not reserved) */
static int64_t z_use(const char *held, const char *path, int64_t rlim, const int64_t S[3])
{
    return data_reserved_allow() && !held_real(held, path) ? S[0] : rlim;
}
/* nonzero (and why) unless z0..z1 at the level lies wholly in the allowed range of the volume */
static int guard(const char *held, const char *path, int level, const int64_t S[3], int64_t z0, int64_t z1, char *why, size_t n)
{
    const double box[6] = {(double)(z0 << level), (double)(z1 << level), 0, 1, 0, 1};
    if (ssld_held(held, path, why, n) || data_guard(path, box, why, n)) return 1;
    const int64_t lim = norm_z_limit(path, level, S);
    if (z0 < 0 || z1 > lim) return snprintf(why, n, "z %ld..%ld at level %d is outside the allowed 0..%ld", (long)z0, (long)z1, level, (long)lim), 1;
    return 0;
}

/* ---- corpus: volumes, their level, the non-mask cell tables ---- */
static int listed(const char *list, const char *path)   /* a comma list of substrings: does one occur in path */
{
    for (const char *p = list; p && *p;) {
        const char *e = strchr(p, ',');
        const size_t n = e ? (size_t)(e - p) : strlen(p);
        char t[256];
        if (n && n < sizeof t) { memcpy(t, p, n), t[n] = 0; if (strstr(path, t)) return 1; }
        p = e ? e + 1 : nullptr;
    }
    return 0;
}
static int is_dir(const char *p) { struct stat st; return !stat(p, &st) && S_ISDIR(st.st_mode); }
static int by_vol(const void *a, const void *b)
{
    const svol *x = a, *y = b;
    const int c = strcmp(x->scroll, y->scroll);
    return c ? c : strcmp(strrchr(x->path, '/'), strrchr(y->path, '/'));
}
/* "<14 digits>-<um>um-..." of an ESRF BM18 2025-2026 volume (docs/SCANS.md): its id, and the level whose voxel is 8-9 um; 0 if it is one */
static int parse_vol(const char *name, char id[16], int *level, double *um)
{
    for (int i = 0; i < 14; i++) if (name[i] < '0' || name[i] > '9') return -1;
    if (name[14] != '-' || (strncmp(name, "2025", 4) && strncmp(name, "2026", 4))) return -1;
    char *e;
    const double u = strtod(name + 15, &e);
    if (e == name + 15 || strncmp(e, "um", 2) || !fp_lt(0, u)) return -1;
    memcpy(id, name, 14), id[14] = 0;
    for (int L = 0; L <= 5; L++)
        if (u * (1 << L) >= UM_LO && u * (1 << L) < UM_HI) { *level = L, *um = u * (1 << L); return 0; }
    return -1;
}
/* the local copy of a volume under the corpus root (<corpus>/<scroll>/<name>, written by the corpus copy with a ".copied" line "SRC LEVEL ZLIM
   BYTES" once its size check passed): 1 and its path and copied z limit (exclusive, level voxels) when complete for this level, else 0. A copy
   without the marker (in progress) is not used: its missing shards would read as 0 */
static int local_copy(const char *corpus, const char *scroll, const char *name, int level, char *path, size_t n, int64_t *czlim)
{
    if (!corpus || !*corpus || (size_t)snprintf(path, n, "%s/%s/%s", corpus, scroll, name) >= n) return 0;
    char m[700], a[700], b[700], src[600];
    snprintf(m, sizeof m, "%s/.copied", path), snprintf(a, sizeof a, "%s/%d", path, level), snprintf(b, sizeof b, "%s/5", path);
    FILE *f = fopen(m, "r");
    if (!f) return 0;
    int L = -1;
    long long z = -1;
    const int ok = fscanf(f, "%599s %d %lld", src, &L, &z) == 3 && L == level && z > 0 && is_dir(a) && is_dir(b);
    fclose(f);
    *czlim = ok ? (int64_t)z : 0;
    return ok;
}
static void scan_root(const char *root, const char *exclude, const char *held, const char *corpus, svol **v, int *nv)
{
    DIR *d = opendir(root);
    if (!d) { fprintf(stderr, "ssl: cannot list %s\n", root); return; }
    for (struct dirent *e; (e = readdir(d));) {
        if (e->d_name[0] == '.' || strlen(e->d_name) >= sizeof (*v)->scroll) continue;
        for (int sub = 0; sub < 2; sub++) {
            char dir[300];
            snprintf(dir, sizeof dir, sub ? "%s/%s" : "%s/%s/volumes", root, e->d_name);
            DIR *q = opendir(dir);
            if (!q) continue;
            for (struct dirent *f; (f = readdir(q));) {
                svol s = {};
                const size_t L = strlen(f->d_name);
                if (L < 6 || strcmp(f->d_name + L - 5, ".zarr") || parse_vol(f->d_name, s.id, &s.level, &s.um)) continue;
                if ((size_t)snprintf(s.path, sizeof s.path, "%s/%s", dir, f->d_name) >= sizeof s.path || listed(exclude, s.path)) continue;
                char why[600];
                if (ssld_held(held, s.path, why, sizeof why)) { fprintf(stderr, "ssl: %s, left out\n", why); continue; }
                char a[420], b[420], lp[384];
                int64_t cz;
                snprintf(a, sizeof a, "%s/%d", s.path, s.level), snprintf(b, sizeof b, "%s/5", s.path);
                if (!is_dir(a) || !is_dir(b)) continue;   /* this root lacks the levels: a later one may have them (and is the copy's source) */
                if (local_copy(corpus, e->d_name, f->d_name, s.level, lp, sizeof lp, &cz)) snprintf(s.rd, sizeof s.rd, "%s", lp), s.czlim = cz;
                snprintf(s.scroll, sizeof s.scroll, "%s", e->d_name);
                int dup = 0;
                for (int k = 0; k < *nv; k++) dup |= !strcmp((*v)[k].scroll, s.scroll) && !strcmp(strrchr((*v)[k].path, '/') + 1, f->d_name);
                if (dup) continue;   /* an earlier root has it */
                *v = realloc(*v, (size_t)(*nv + 1) * sizeof **v);
                (*v)[(*nv)++] = s;
            }
            closedir(q);
        }
    }
    closedir(d);
}

static int vol_index(svol *v)
{
    char arr[420];
    snprintf(arr, sizeof arr, "%s/5", v->rd[0] ? v->rd : v->path);
    zarr *z5 = zarr_open(arr, nullptr, 0);
    if (!z5) return fprintf(stderr, "ssl: cannot open %s\n", arr), -1;
    const int64_t *S5 = zarr_shape(z5), k = (int64_t)1 << v->level, ncz = v->zlim / SSLD_CELL, cs = k >= 64 ? 1 : 64 / k;   /* k: level-5 voxels per cell side */
    const int64_t C = v->cn[1] * v->cn[2];
    uint32_t *cnt = malloc((size_t)C * sizeof *cnt);
    uint8_t *slab = malloc((size_t)(cs * k) * (size_t)S5[1] * (size_t)S5[2]);
    int rc = 0;
    for (int64_t cz0 = 0; cz0 < ncz && !rc; cz0 += cs) {
        const int64_t lo[3] = {cz0 * k, 0, 0};
        int64_t n[3] = {(cz0 + cs > ncz ? ncz - cz0 : cs) * k, S5[1], S5[2]};
        if (lo[0] >= S5[0]) break;
        if (lo[0] + n[0] > S5[0]) n[0] = S5[0] - lo[0];
        /* the guard here is the volume's own limit, in level-0 planes: norm_read would know a level-5 array only by its z size within 1, which at
           this level matches unreserved scans too (PHerc0139, 0814, 0841) */
        if (((lo[0] + n[0]) * 32) > (v->zlim << v->level) || zarr_read(z5, lo, n, slab)) { rc = -1; break; }
        for (int64_t z = 0; z < n[0]; z++) {
            if (z % k == 0) memset(cnt, 0, (size_t)C * sizeof *cnt);
            for (int64_t y = 0; y < n[1]; y++) {
                const uint8_t *row = slab + (size_t)((z * n[1] + y) * n[2]);
                uint32_t *c = cnt + (y / k) * v->cn[2];
                for (int64_t x = 0; x < n[2]; x++) c[x / k] += row[x] != 0;
            }
            if (z % k == k - 1 || z == n[0] - 1) {
                uint8_t *f = v->fill + (size_t)((cz0 + z / k) * C);
                for (int64_t q = 0; q < C; q++) f[q] = (uint8_t)((cnt[q] * 255 + k * k * k - 1) / (k * k * k));
            }
        }
    }
    free(cnt), free(slab);
    zarr_close(z5);
    return rc;
}
static void vol_sums(svol *v)
{
    const int64_t C = v->cn[1] * v->cn[2];
    free(v->zc);
    v->zc = malloc((size_t)v->cn[0] * sizeof *v->zc);
    double t = 0;
    for (int64_t z = 0; z < v->cn[0]; z++) {
        int64_t s = 0;
        for (int64_t q = 0; q < C; q++) s += v->fill[z * C + q];
        v->zc[z] = t += (double)s;
    }
    v->tot = t / 255 * SSLD_CELL * SSLD_CELL * SSLD_CELL;
}

/* index cache: "ULSSLIX1", count, then per volume its key (path, level, shape, limit) and the zstd-compressed fill table */
typedef struct { char path[384]; int32_t level, pad; int64_t S[3], zlim, n, zn; } ixrec;
static void index_load(const char *file, svol *v, int nv, int *have)
{
    FILE *f = fopen(file, "rb");
    char mg[8];
    int32_t n = 0;
    if (!f) return;
    if (fread(mg, 1, 8, f) == 8 && !memcmp(mg, "ULSSLIX1", 8) && fread(&n, 4, 1, f) == 1)
        for (int i = 0; i < n; i++) {
            ixrec r;
            if (fread(&r, sizeof r, 1, f) != 1 || r.zn <= 0 || r.zn > ((int64_t)1 << 32)) break;
            int k = 0;
            while (k < nv && (have[k] || strcmp(v[k].path, r.path) || v[k].level != r.level || memcmp(v[k].S, r.S, sizeof r.S) || v[k].zlim != r.zlim ||
                              v[k].cn[0] * v[k].cn[1] * v[k].cn[2] != r.n)) k++;
            if (k == nv) { fseek(f, (long)r.zn, SEEK_CUR); continue; }
            void *zb = malloc((size_t)r.zn);
            if (fread(zb, 1, (size_t)r.zn, f) == (size_t)r.zn && ZSTD_decompress(v[k].fill, (size_t)r.n, zb, (size_t)r.zn) == (size_t)r.n) have[k] = 1;
            free(zb);
        }
    fclose(f);
}
static void index_save(const char *file, const svol *v, int nv)
{
    char tmp[600];
    snprintf(tmp, sizeof tmp, "%s.tmp%d", file, (int)getpid());
    FILE *f = fopen(tmp, "wb");
    if (!f) { fprintf(stderr, "ssl: cannot write %s (the index is not kept)\n", tmp); return; }
    const int32_t n = nv;
    fwrite("ULSSLIX1", 1, 8, f), fwrite(&n, 4, 1, f);
    for (int k = 0; k < nv; k++) {
        ixrec r = {.level = v[k].level, .zlim = v[k].zlim, .n = v[k].cn[0] * v[k].cn[1] * v[k].cn[2]};
        snprintf(r.path, sizeof r.path, "%s", v[k].path), memcpy(r.S, v[k].S, sizeof r.S);
        const size_t cap = ZSTD_compressBound((size_t)r.n);
        void *zb = malloc(cap);
        r.zn = (int64_t)ZSTD_compress(zb, cap, v[k].fill, (size_t)r.n, 3);
        fwrite(&r, sizeof r, 1, f), fwrite(zb, 1, (size_t)r.zn, f);
        free(zb);
    }
    if (fclose(f) || rename(tmp, file)) fprintf(stderr, "ssl: cannot write %s\n", file), remove(tmp);
}
typedef struct { svol *v; int nv, *have, fail; atomic_int next; } ixjob;
static void *ix_thread(void *a)
{
    ixjob *j = a;
    for (int k; (k = atomic_fetch_add(&j->next, 1)) < j->nv;)
        if (!j->have[k] && vol_index(&j->v[k])) j->fail = 1;
    return nullptr;
}

/* the scan's measurements: noise and levels from ultra norm (measured at this level), the equalisation constants and the levels they aim at.
   A scan the norm directory or the constants file has no entry for gets the corpus medians or no equalisation: said once, here (the scan is
   opened once per source) */
/* the norm file of a scan: DIR/<scroll>__<volume id>-<um>um.json, found by scroll and id whatever the voxel size's digits (9.362 / 9.3620 /
   9.36): the first such file in the directory; p gets the name looked for when there is none */
static void norm_file(const char *dir, const svol *v, const char *name, char *p, size_t n)
{
    char pre[80];
    snprintf(pre, sizeof pre, "%s__%s-", v->scroll, v->id);
    snprintf(p, n, "%s/%s.json", dir, name);
    if (!access(p, R_OK)) return;
    DIR *d = opendir(dir);
    for (struct dirent *e; d && (e = readdir(d));) {
        const size_t l = strlen(e->d_name);
        if (!strncmp(e->d_name, pre, strlen(pre)) && l > 7 && !strcmp(e->d_name + l - 7, "um.json")) { snprintf(p, n, "%s/%s", dir, e->d_name); break; }
    }
    if (d) closedir(d);
}
static void vol_look(svol *v, const ssld_opt *o, const double eqt[2])
{
    v->noise = MED_NOISE, v->lev[0] = MED_AIR, v->lev[1] = MED_PAP, v->eq = EQ_IDENTITY, v->blur = MED_BLUR;
    char name[160], p[600];
    const double um0 = v->um / (1 << v->level);
    snprintf(name, sizeof name, "%s__%s-%.3fum", v->scroll, v->id, um0);
    if (o->norm_dir) {
        norm_scan s;
        norm_file(o->norm_dir, v, name, p, sizeof p);
        if (!access(p, R_OK) && !norm_load(p, &s) && fabs(s.level_um / v->um - 1) < 0.01 && fp_isfinite(s.noise)) {
            v->has_norm = 1, v->noise = s.noise, v->lev[0] = s.air, v->lev[1] = s.pap;
            if (fp_isfinite(s.blur) && s.blur > 0) v->blur = s.blur;   /* norm measures it at this level */
        }
        if (!v->has_norm) fprintf(stderr, "ssl: warning: %s: no usable ultra norm measurement %s, corpus medians used (noise %.3f, air %.1f, papyrus %.1f)\n", v->path, p, MED_NOISE, MED_AIR, MED_PAP);
    }
    if (o->eq_json && !eq_load(o->eq_json, name, &v->eq)) v->has_eq = 1, v->lev[0] = eqt[0], v->lev[1] = eqt[1], v->blur = MED_BLUR_EVAL;
    else if (o->eq_json) fprintf(stderr, "ssl: warning: %s: no equalisation constants for %s in %s, its own look used\n", v->path, name, o->eq_json);
}
static int eq_target(const char *file, double t[2])
{
    FILE *f = fopen(file, "rb");
    if (!f) return -1;
    char *b = malloc(1 << 22);
    const size_t n = fread(b, 1, 1 << 22, f);
    fclose(f);
    json *j = json_parse(b, n);
    free(b);
    t[0] = json_num(json_path(j, "target.air"), NAN), t[1] = json_num(json_path(j, "target.papyrus"), NAN);
    json_free(j);
    return fp_isfinite(t[0]) && fp_isfinite(t[1]) && fp_lt(t[0], t[1]) ? 0 : -1;
}

/* draw probabilities: a scroll in proportion to its non-mask voxels (the largest of its volumes: several scans of one scroll are one scroll), a
   volume of the scroll in proportion to its own */
static int src_finish(ssld_src *S)
{
    double W = 0;
    for (int k = 0; k < S->nv; k++) vol_sums(&S->v[k]);
    for (int k = 0; k < S->nv; k++) {
        double mx = 0, sum = 0;
        int first = 1;
        for (int j = 0; j < S->nv; j++)
            if (!strcmp(S->v[j].scroll, S->v[k].scroll)) {
                if (j < k) first = 0;
                sum += S->v[j].tot;
                if (S->v[j].tot > mx) mx = S->v[j].tot;
            }
        S->v[k].p = sum > 0 ? mx * S->v[k].tot / sum : 0;
        if (first) W += mx;
    }
    if (!fp_lt(0, W)) return fprintf(stderr, "ssl: no non-mask voxels in the %d volumes\n", S->nv), -1;
    S->cum = malloc((size_t)S->nv * sizeof *S->cum);
    double c = 0;
    for (int k = 0; k < S->nv; k++) S->v[k].p /= W, S->cum[k] = c += S->v[k].p;
    return 0;
}
static void shapes(ssld_src *S, const ssld_opt *o)
{
    S->o = *o;
    S->std = o->std.box ? o->std : SSLD_SHAPE_STD, S->lng = o->lng.box ? o->lng : SSLD_SHAPE_LONG;
}
static int shape_ok(const ssld_shape *s)
{
    return s->box > 0 && s->box % 32 == 0 && s->global > 0 && s->global % 32 == 0 && s->global <= s->box && s->nglobal >= 2 && s->nlocal >= 0 &&
           (!s->nlocal || (s->local > 0 && s->local % 32 == 0 && s->local <= s->box)) && s->nglobal + s->nlocal <= SSLD_MAXV;
}

/* ---- registered pairs: every record <xforms>/<scroll>/transforms/<moving id>_to_<fixed id> whose two scans are both in the corpus (so neither is
   held out, excluded or without an 8-9 um level). Drawn like volumes: a scroll in proportion to its largest pair weight, a pair of the scroll in
   proportion to its own; the weight is the smaller of the two scans' non-mask voxels (the overlap is at most that). The records of a scroll with
   a Grand Prize volume are read even without pairs: they set its partner scans' limits (gp_limits). ---- */
static int by_dir(const void *a, const void *b) { return strcmp(((const spair *)a)->dir, ((const spair *)b)->dir); }
static int find_vol(const ssld_src *S, const char *scroll, const char *id)
{
    for (int k = 0; k < S->nv; k++) if (!strcmp(S->v[k].scroll, scroll) && !strcmp(S->v[k].id, id)) return k;
    return -1;
}
/* a Grand Prize volume as the reserved table knows it, at whatever level the corpus holds it (norm_is_eval: by scroll and volume id, never by
   z size; the table's extra 2.403 um PHerc1203 row is not one), limited */
static int gp_scan(const svol *v) { return norm_is_eval(v->path) && v->rlim < v->S[0]; }
static void records_open(ssld_src *S)
{
    const char *root = S->o.xforms ? S->o.xforms : SSLD_XFORMS;
    for (int k = 0; k < S->nv; k++) {
        int first = 1, gp = 0;
        for (int j = 0; j < S->nv; j++) {
            if (strcmp(S->v[j].scroll, S->v[k].scroll)) continue;
            if (j < k) first = 0;
            gp |= gp_scan(&S->v[j]);
        }
        if (!first || (S->o.pair_every <= 0 && !gp)) continue;
        char dir[300];
        snprintf(dir, sizeof dir, "%s/%s/transforms", root, S->v[k].scroll);
        DIR *d = opendir(dir);
        if (!d) continue;
        for (struct dirent *e; (e = readdir(d));) {
            char a[16] = {}, b[16] = {};
            if (strlen(e->d_name) != 32 || strncmp(e->d_name + 14, "_to_", 4)) continue;
            memcpy(a, e->d_name, 14), memcpy(b, e->d_name + 18, 14);
            const int mi = find_vol(S, S->v[k].scroll, a), fi = find_vol(S, S->v[k].scroll, b);
            if (mi < 0 || fi < 0) continue;
            spair p = {.mov = mi, .fix = fi};
            snprintf(p.dir, sizeof p.dir, "%s/%s", dir, e->d_name);
            if (xreg_load(&p.r, p.dir)) { fprintf(stderr, "ssl: cannot read the record %s, left out\n", p.dir); free(p.r.D); continue; }
            S->pr = realloc(S->pr, (size_t)(S->npr + 1) * sizeof *S->pr);
            S->pr[S->npr++] = p;
        }
        closedir(d);
    }
    if (S->npr) qsort(S->pr, (size_t)S->npr, sizeof *S->pr, by_dir);
}
static int pairs_weigh(ssld_src *S)
{
    if (!S->npr)
        return fprintf(stderr, "ssl: no registration record under %s/<scroll>/transforms joins two volumes of the corpus\n", S->o.xforms ? S->o.xforms : SSLD_XFORMS), -1;
    double W = 0;
    for (int k = 0; k < S->npr; k++) S->pr[k].w = fmin(S->v[S->pr[k].mov].tot, S->v[S->pr[k].fix].tot);
    for (int k = 0; k < S->npr; k++) {
        const char *sc = S->v[S->pr[k].mov].scroll;
        double mx = 0, sum = 0;
        int first = 1;
        for (int j = 0; j < S->npr; j++)
            if (!strcmp(S->v[S->pr[j].mov].scroll, sc)) {
                if (j < k) first = 0;
                sum += S->pr[j].w;
                if (S->pr[j].w > mx) mx = S->pr[j].w;
            }
        S->pr[k].p = sum > 0 ? mx * S->pr[k].w / sum : 0;
        if (first) W += mx;
    }
    if (!fp_lt(0, W)) return fprintf(stderr, "ssl: the %d registered pairs have no non-mask voxels\n", S->npr), -1;
    free(S->pcum);
    S->pcum = malloc((size_t)S->npr * sizeof *S->pcum);
    double c = 0;
    for (int k = 0; k < S->npr; k++) S->pr[k].p /= W, S->pcum[k] = c += S->pr[k].p;
    return 0;
}
/* a point of one volume of pair p at its level (z, y, x) -> the same physical point in the other volume at its level; from_fix: the point is on
   the fixed scan */
static void pair_pt(const ssld_src *S, const spair *p, int from_fix, const double a[3], double b[3])
{
    const svol *va = &S->v[from_fix ? p->fix : p->mov], *vb = &S->v[from_fix ? p->mov : p->fix];
    const double sa = (double)(1 << va->level), sb = (double)(1 << vb->level);
    const double x[3] = {(a[2] + 0.5) * sa - 0.5, (a[1] + 0.5) * sa - 0.5, (a[0] + 0.5) * sa - 0.5};
    double y[3];
    if (from_fix) xreg_map(&p->r, x, y);
    else xreg_inv(&p->r, x, y);
    b[0] = (y[2] + 0.5) / sb - 0.5, b[1] = (y[1] + 0.5) / sb - 0.5, b[2] = (y[0] + 0.5) / sb - 0.5;
}
/* the level-5 fill (x 255) of a volume about a point at its level (z, y, x): 0 outside it, or in a cell not wholly below its z limit */
static int fill_at(const svol *v, const double c[3])
{
    int64_t q[3];
    for (int a = 0; a < 3; a++) {
        if (!(c[a] >= 0)) return 0;
        q[a] = (int64_t)(c[a] / SSLD_CELL);
        if (q[a] >= v->cn[a]) return 0;
    }
    return v->fill[(q[0] * v->cn[1] + q[1]) * v->cn[2] + q[2]];
}

/* The prize rule reserves the top-z third of each Grand Prize volume "plus any other scan covering the same physical region". The reserved table
   gives a limit for the GP scans (and a z third of its own for PHerc1203's 2.403 um scan); for any other scan joined to a GP scan by a record, the
   physical region is carried through the record: the partner's limit becomes the largest z (at its level) below which every point maps into the
   GP scan below the GP limit, over (y, x) columns every SSLD_CELL voxels across the partner (edges included), less a margin: one cell, or the
   largest change of the crossing between neighbouring columns where that is more (a record's field varies over its node spacing, so a coarse
   grid could step over a local dip of the plane: rev-data 9). A partner whose z runs against the GP scan's z (its reserved part would lie
   at its low z) is refused whole (limit 0). Applied to the volume itself, so its standard draws keep it too. Returns the new limit. */
static int64_t gp_partner_limit(const ssld_src *S, const spair *p, int part_fix)
{
    const svol *P = &S->v[part_fix ? p->fix : p->mov], *R = &S->v[part_fix ? p->mov : p->fix];
    const double rl = (double)R->rlim - 0.5;   /* R voxel z rounds to rlim or more from here */
    const int64_t ny = (P->S[1] - 1 + SSLD_CELL - 1) / SSLD_CELL, nx = (P->S[2] - 1 + SSLD_CELL - 1) / SSLD_CELL;   /* intervals of at most a cell */
    int64_t *cl = malloc((size_t)((ny + 1) * (nx + 1)) * sizeof *cl), lim = P->S[0];   /* each column's first z at or past the GP limit (S[0]: none) */
    for (int64_t a = 0; a <= ny; a++)
        for (int64_t b = 0; b <= nx; b++) {
            const double y = ny ? (double)(P->S[1] - 1) * (double)a / (double)ny : 0, x = nx ? (double)(P->S[2] - 1) * (double)b / (double)nx : 0;
            double q0[3], q1[3];
            cl[a * (nx + 1) + b] = P->S[0];
            pair_pt(S, p, part_fix, (const double[3]){0, y, x}, q0);
            pair_pt(S, p, part_fix, (const double[3]){(double)(P->S[0] - 1), y, x}, q1);
            if (!(q1[0] > q0[0])) { free(cl); return 0; }
            if (q1[0] < rl) continue;   /* the whole column lies below the GP limit */
            int64_t lo = 0, hi = P->S[0] - 1;
            while (lo < hi) {
                const int64_t m = (lo + hi) / 2;
                double q[3];
                pair_pt(S, p, part_fix, (const double[3]){(double)m, y, x}, q);
                if (q[0] >= rl) hi = m; else lo = m + 1;
            }
            cl[a * (nx + 1) + b] = lo;
            if (lo < lim) lim = lo;
        }
    /* the margin: a cell, or the largest step of the crossing between neighbouring columns where that is more (the plane can dip that much
       between two columns: a field that varies within a cell, rev-data 9) */
    int64_t mg = SSLD_CELL;
    for (int64_t a = 0; a <= ny; a++)
        for (int64_t b = 0; b <= nx; b++) {
            const int64_t u = cl[a * (nx + 1) + b];
            if (u >= P->S[0]) continue;
            if (b < nx && cl[a * (nx + 1) + b + 1] < P->S[0]) { const int64_t d = llabs(u - cl[a * (nx + 1) + b + 1]); if (d > mg) mg = d; }
            if (a < ny && cl[(a + 1) * (nx + 1) + b] < P->S[0]) { const int64_t d = llabs(u - cl[(a + 1) * (nx + 1) + b]); if (d > mg) mg = d; }
        }
    free(cl);
    if (lim < P->S[0]) lim = lim > mg ? lim - mg : 0;
    return lim;
}
static void vol_cut(svol *v, int64_t lim)   /* lower v's limit to lim: cells not wholly below it leave the non-mask table */
{
    if (lim >= v->zlim) return;
    v->zlim = lim;
    const int64_t C = v->cn[1] * v->cn[2], z0 = lim / SSLD_CELL;
    if (z0 < v->cn[0]) memset(v->fill + z0 * C, 0, (size_t)((v->cn[0] - z0) * C));
}
static void gp_limits(ssld_src *S)
{
    for (int k = 0; k < S->npr; k++) {
        const spair *p = &S->pr[k];
        for (int side = 0; side < 2; side++) {   /* side 0: the moving scan is the partner of a GP fixed scan; 1: the reverse */
            svol *P = &S->v[side ? p->fix : p->mov], *R = &S->v[side ? p->mov : p->fix];
            if (!gp_scan(R) || gp_scan(P)) continue;
            const int64_t lim = gp_partner_limit(S, p, side);
            if (lim < P->rlim) {
                fprintf(stderr, "ssl: %s limited to z < %ld at level %d (was %ld): the reserved third of %s carried through %s%s\n", P->path, (long)lim, P->level,
                        (long)P->rlim, R->path, p->dir, data_reserved_allow() ? " (reserved allow: draws past it mark the run)" : "");
                P->rlim = lim;
            }
            if (!data_reserved_allow()) vol_cut(P, lim);
        }
    }
}

ssld_src *ssld_open(const ssld_opt *o)
{
    ssld_src *S = calloc(1, sizeof *S);
    shapes(S, o);
    if (!shape_ok(&S->std) || !shape_ok(&S->lng)) { fprintf(stderr, "ssl: crop sides must be multiples of 32 inside the box, with two globals\n"); free(S); return nullptr; }
    const int need = o->long_every > 0 && S->lng.box > S->std.box ? S->lng.box : S->std.box;
    for (const char *p = o->roots; p && *p;) {
        const char *e = strchr(p, ',');
        char root[300];
        snprintf(root, sizeof root, "%.*s", (int)(e ? e - p : (long)strlen(p)), p);
        scan_root(root, o->exclude, o->held, o->corpus_root, &S->v, &S->nv);
        p = e ? e + 1 : nullptr;
    }
    if (S->nv) qsort(S->v, (size_t)S->nv, sizeof *S->v, by_vol);
    double eqt[2] = {MED_AIR, MED_PAP};
    if (o->eq_json && eq_target(o->eq_json, eqt)) { fprintf(stderr, "ssl: %s has no target levels\n", o->eq_json); ssld_close(S); return nullptr; }
    int n = 0;
    for (int k = 0; k < S->nv; k++) {
        svol *v = &S->v[k];
        char arr[420];
        snprintf(arr, sizeof arr, "%s/%d", v->rd[0] ? v->rd : v->path, v->level);
        if (!(v->z = zarr_open(arr, nullptr, 0))) { fprintf(stderr, "ssl: cannot open %s, left out\n", arr); continue; }
        memcpy(v->S, zarr_shape(v->z), sizeof v->S);
        v->rlim = z_limit(o->held, v->path, v->level, v->S), v->zlim = z_use(o->held, v->path, v->rlim, v->S);
        if (v->czlim && v->zlim > v->czlim) {   /* never past what was copied (missing shards would read as 0) */
            if (data_reserved_allow()) {   /* reserved allow: the copy stops short (at the refuse limit), the root has the rest */
                zarr_close(v->z), v->rd[0] = 0, v->czlim = 0;
                snprintf(arr, sizeof arr, "%s/%d", v->path, v->level);
                if (!(v->z = zarr_open(arr, nullptr, 0))) { fprintf(stderr, "ssl: cannot open %s, left out\n", arr); continue; }
            } else v->zlim = v->czlim;
        }
        zarr_partial(v->z, 1);   /* a box cuts most chunks it touches: decode only their substreams holding its rows (zarr.h) */
        if (v->zlim < need || v->S[1] < need || v->S[2] < need) {
            fprintf(stderr, "ssl: %s level %d (%ld x %ld x %ld, z < %ld allowed) is smaller than the %d box, left out\n", v->path, v->level, (long)v->S[0], (long)v->S[1],
                    (long)v->S[2], (long)v->zlim, need);
            zarr_close(v->z);
            continue;
        }
        for (int a = 0; a < 3; a++) v->cn[a] = (v->S[a] + SSLD_CELL - 1) / SSLD_CELL;
        v->fill = calloc((size_t)(v->cn[0] * v->cn[1] * v->cn[2]), 1);
        vol_look(v, o, eqt);
        S->v[n++] = *v;
    }
    S->nv = n;
    if (!n) { fprintf(stderr, "ssl: no volume with an 8-9 um level under %s\n", o->roots ? o->roots : "(no roots)"); ssld_close(S); return nullptr; }
    {
        int nn = 0, ne = 0;
        for (int k = 0; k < n; k++) nn += !S->v[k].has_norm, ne += !S->v[k].has_eq;
        if ((o->norm_dir && nn) || (o->eq_json && ne))
            fprintf(stderr, "ssl: warning: of %d scans, %d without a norm measurement%s, %d without equalisation constants%s (above)\n", n, o->norm_dir ? nn : 0,
                    o->norm_dir ? "" : " (no norm dir)", o->eq_json ? ne : 0, o->eq_json ? "" : " (no constants file)");
    }
    int *have = calloc((size_t)n, sizeof *have), miss = 0;
    if (o->index) index_load(o->index, S->v, n, have);
    for (int k = 0; k < n; k++) miss += !have[k];
    if (miss) {
        ixjob j = {S->v, n, have, 0, 0};
        int T = o->threads > 0 ? o->threads : ultra_threads();
        T = T > 8 ? 8 : T > miss ? miss : T;
        pthread_t th[8];
        const double t0 = now();
        for (int i = 1; i < T; i++) ultra_spawn(&th[i], ix_thread, &j, "ssl index");
        ix_thread(&j);
        for (int i = 1; i < T; i++) pthread_join(th[i], nullptr);
        fprintf(stderr, "ssl: non-mask tables of %d volumes from their level-5 arrays in %.0f s\n", miss, now() - t0);
        if (j.fail) { fprintf(stderr, "ssl: reading a level-5 array failed\n"); free(have); ssld_close(S); return nullptr; }
        if (o->index) index_save(o->index, S->v, n);
    }
    free(have);
    records_open(S);
    gp_limits(S);
    if (src_finish(S) || (o->pair_every > 0 && pairs_weigh(S))) { ssld_close(S); return nullptr; }
    if (o->pair_every <= 0) {   /* the records were read for the GP partner limits only */
        for (int k = 0; k < S->npr; k++) free(S->pr[k].r.D);
        free(S->pr), S->pr = nullptr, S->npr = 0;
    }
    return S;
}
void ssld_close(ssld_src *S)
{
    if (!S) return;
    for (int k = 0; k < S->nv; k++) {
        if (S->v[k].z) zarr_close(S->v[k].z);
        free(S->v[k].fill), free(S->v[k].zc);
    }
    for (int k = 0; k < S->npr; k++) free(S->pr[k].r.D);
    free(S->v), free(S->cum), free(S->pr), free(S->pcum), free(S);
}
int ssld_nvol(const ssld_src *S) { return S->nv; }
int ssld_npair(const ssld_src *S) { return S->npr; }
const char *ssld_pair(const ssld_src *S, int k, int *mov, int *fix, double *p)
{
    const spair *q = &S->pr[k];
    if (mov) *mov = q->mov;
    if (fix) *fix = q->fix;
    if (p) *p = q->p;
    return q->dir;
}
const char *ssld_vol(const ssld_src *S, int k, int *level, double *um, double *voxels, double *p, int64_t *zlim)
{
    const svol *v = &S->v[k];
    if (level) *level = v->level;
    if (um) *um = v->um;
    if (voxels) *voxels = v->tot;
    if (p) *p = v->p;
    if (zlim) *zlim = v->zlim;
    return v->path;
}

/* ---- a view's look ---- */
/* Catmull-Rom weights for a sample d voxels from a voxel centre (|d| <= 0.5): taps at base - 1 .. base + 2 */
static void cr_w(double d, int *base, double w[4])
{
    const double t = d >= 0 ? d : d + 1;
    *base = d >= 0 ? 0 : -1;
    w[0] = (-t * t * t + 2 * t * t - t) / 2, w[1] = (3 * t * t * t - 5 * t * t + 2) / 2, w[2] = (-3 * t * t * t + 4 * t * t + t) / 2, w[3] = (t * t * t - t * t) / 2;
}
/* What rounding to u8 adds to the variance of a value carrying Gaussian noise of sigma s, as a local difference sees it: the variance of
   round(c + n) about its own mean, less s^2, averaged over the fraction c. 1/12 once s is about half a grey level, 0 for a noiseless value (whose
   rounding error is a fixed pattern of the image, not noise). */
static double round_var(double s)
{
    if (s < 1e-3) return 0;
    double acc = 0;
    for (int ic = 0; ic < 16; ic++) {
        const double c = (ic + 0.5) / 16;
        double m1 = 0, m2 = 0;
        for (int k = -6; k <= 7; k++) {
            const double p = 0.5 * (erf((k + 0.5 - c) / (s * M_SQRT2)) - erf((k - 0.5 - c) / (s * M_SQRT2)));
            m1 += p * k, m2 += p * k * k;
        }
        acc += m2 - m1 * m1;
    }
    return fmax(acc / 16 - s * s, 0);
}
/* The white-equivalent sigma, as ultra norm measures it (mixed third difference), of what is left of a scan's white noise ns after the filter e
   and the shift (both in float: one rounding, at the end): the mean over frequency of ns^2 |H|^2 |C|^2 weighted by the third difference's own
   response. *plain: the same without that weight (the sigma itself). */
static double noise_left(const eq_filter *e, const double sh[3], double ns, double *plain)
{
    enum { NQ = 12 };
    double B[NQ], U[NQ], D[NQ], C[3][NQ];
    for (int j = 0; j < NQ; j++) {
        const double f = (j + 0.5) / (2.0 * NQ), s = sin(M_PI * f);
        B[j] = eq_gauss_resp(e->sb, f), U[j] = e->c != 0 ? eq_gauss_resp(e->su, f) : 1, D[j] = s * s;
        for (int a = 0; a < 3; a++) {
            double w[4], re = 0, im = 0;
            int base;
            cr_w(sh[a], &base, w);
            for (int k = 0; k < 4; k++) re += w[k] * cos(2 * M_PI * f * (base - 1 + k)), im += w[k] * sin(2 * M_PI * f * (base - 1 + k));
            C[a][j] = fabs(sh[a]) < 1e-9 ? 1 : re * re + im * im;
        }
    }
    double num = 0, den = 0, pn = 0;
    for (int i = 0; i < NQ; i++)
        for (int j = 0; j < NQ; j++)
            for (int k = 0; k < NQ; k++) {
                const double H = e->g * B[i] * B[j] * B[k] * (1 + e->c * (1 - U[i] * U[j] * U[k])), d = D[i] * D[j] * D[k];
                const double x = ns * ns * H * H * C[0][i] * C[1][j] * C[2][k];
                num += x * d, den += d, pn += x;
            }
    *plain = sqrt(pn / (NQ * NQ * NQ));
    return sqrt(num / den);
}
/* the Gaussian sigma whose sampled response at RESP_F is R (eq_gauss_resp falls with sigma); 0 for R >= 1 */
static double sigma_for(double R)
{
    if (R >= 1) return 0;
    double lo = 0.05, hi = 8;
    for (int i = 0; i < 40; i++) {
        const double m = (lo + hi) / 2;
        if (eq_gauss_resp(m, RESP_F) > R) lo = m; else hi = m;
    }
    return (lo + hi) / 2;
}
/* Level, edge response and noise of one view: the scan's equalisation (identity without constants) with
   - the two levels moved by independent normal draws (LEV_SD / sqrt 2 each),
   - the blur changed so that the response at RESP_F is a base response times exp(normal draw, RESP_SD). The base lies, in log, a uniform share
     d_raw of the way from the equalised response to the scan's own: the prize model reads raw scans, and the evaluation scans' own responses
     at 0.2 cycles / voxel span 0.29-0.65 against the equalised 0.29 (docs/NORM.md), a gap the within-scan jitter (RESP_SD) does not cover; each
     scan's range is its own measured one, nothing is set here. A sharper draw takes blur away from the scan's own equalisation and is capped at
     none (nothing is ever amplified beyond the constants' own unsharp term),
   - white noise added up to a total drawn from the corpus range, allowing for what the filter, the rounding and the shift leave of the scan's own. */
static void look_draw(const svol *v, uint64_t *r, ssld_view *w)
{
    const eq_filter e0 = v->eq;
    const double A = v->lev[0], P = v->lev[1];
    w->d_air = gaus(r) * LEV_SD[0] * M_SQRT1_2, w->d_pap = gaus(r) * LEV_SD[1] * M_SQRT1_2, w->d_resp = gaus(r) * RESP_SD, w->d_raw = unif(r);
    const double k = fmax((P - A + w->d_pap - w->d_air) / (P - A), 0.1), off = A + w->d_air - k * A;
    w->look = (eq_filter){k * e0.g, k * e0.o + off, sigma_for(exp((1 - w->d_raw) * log(eq_gauss_resp(e0.sb, RESP_F)) + w->d_resp)), e0.c, e0.su};
    w->noise_total = NOISE_R[0] + (NOISE_R[1] - NOISE_R[0]) * unif(r);
    double plain;
    const double left = noise_left(&w->look, w->shift, v->noise, &plain);
    double lo = 0, hi = 2;   /* the added sigma a for which left^2 + a^2 + the view's own rounding (which the measured sigmas include) is the total^2 */
    for (int i = 0; i < 40; i++) {
        const double a = (lo + hi) / 2;
        if (left * left + a * a + round_var(sqrt(plain * plain + a * a)) < w->noise_total * w->noise_total) lo = a; else hi = a;
    }
    w->noise = lo < 1e-6 ? 0 : (lo + hi) / 2;
}

/* ---- masks and the cell map ---- */
/* blocks on the token grid until `ratio` of the tokens are covered: a drawn share of it by long blocks first, the rest by texture blocks; a block
   that would take the mask past the largest ratio is not placed. sc (nullptr: none) marks the scorable tokens (docs/SSL.md, "Changes after the
   first measurements" 2). The scorable tokens form a box (the overlap of two views less the edge band of each); while less than half of the
   masked tokens are scorable and some scorable token is unmasked, a block is placed uniformly among the positions that keep it inside that box,
   or, on an axis where the block is the longer, among those where it covers the box; otherwise uniformly. *nsc: masked scorable tokens. */
static int mask_draw(uint64_t *r, int T, int long_range, double scale, double ratio, const uint8_t *sc, uint8_t *m, int *nsc)
{
    int lo[3] = {T, T, T}, hi[3] = {-1, -1, -1};
    int64_t nsl = 0;
    for (int64_t t = 0; sc && t < (int64_t)T * T * T; t++)
        if (sc[t]) {
            const int c[3] = {(int)(t / ((int64_t)T * T)), (int)(t / T % T), (int)(t % T)};
            for (int a = 0; a < 3; a++) lo[a] = c[a] < lo[a] ? c[a] : lo[a], hi[a] = c[a] > hi[a] ? c[a] : hi[a];
            nsl++;
        }
    const int64_t V = (int64_t)T * T * T, target = llrint(ratio * (double)V), cap = (int64_t)(MASK_R[1] * (double)V);
    const double share = long_range ? 1 : unif(r);
    int64_t cnt = 0, cs = 0;
    for (int pass = 0; pass < (long_range ? 1 : 2); pass++) {
        const int *B0 = MASK_B[long_range ? 2 : 1 - pass];
        int B[2];   /* ssld_opt.mask_scale: the sides in proportion to smaller globals, at least one token */
        for (int k = 0; k < 2; k++) { B[k] = long_range || scale <= 0 ? B0[k] : (int)lround(B0[k] * scale); if (B[k] < 1) B[k] = 1; }
        const int64_t goal = pass || long_range ? target : llrint(share * (double)target);
        for (int tries = 0; cnt < goal && tries < 4096; tries++) {
            const int bias = cs < nsl && 2 * cs < cnt + (cnt == 0);
            int b[3], o[3];
            for (int a = 0; a < 3; a++) {
                b[a] = B[0] + (int)(rng(r) % (uint64_t)(B[1] - B[0] + 1));
                if (b[a] > T) b[a] = T;
                if (bias) {
                    const int w = hi[a] - lo[a] + 1, o0 = b[a] <= w ? lo[a] : hi[a] + 1 - b[a];
                    o[a] = o0 + (int)(rng(r) % (uint64_t)((b[a] <= w ? w - b[a] : b[a] - w) + 1));
                    if (o[a] < 0) o[a] = 0;
                    if (o[a] > T - b[a]) o[a] = T - b[a];
                } else o[a] = (int)(rng(r) % (uint64_t)(T - b[a] + 1));
            }
            int64_t add = 0, adds = 0;
            for (int z = o[0]; z < o[0] + b[0]; z++)
                for (int y = o[1]; y < o[1] + b[1]; y++)
                    for (int x = o[2]; x < o[2] + b[2]; x++) {
                        const int64_t t = ((int64_t)z * T + y) * T + x;
                        add += !m[t], adds += !m[t] && sc && sc[t];
                    }
            if (cnt + add > cap) continue;
            for (int z = o[0]; z < o[0] + b[0]; z++)
                for (int y = o[1]; y < o[1] + b[1]; y++) memset(m + ((int64_t)z * T + y) * T + o[2], 1, (size_t)b[2]);
            cnt += add, cs += adds;
        }
    }
    *nsc = (int)cs;
    return (int)cnt;
}
void ssld_cellmap(const ssld_view *a, const ssld_view *b, int32_t *map)
{
    const int Ta = a->n / SSLD_TOK, Tb = b->n / SSLD_TOK, *Pa = ssld_perm[a->perm], *Pb = ssld_perm[b->perm];
    for (int t0 = 0; t0 < Ta; t0++)
        for (int t1 = 0; t1 < Ta; t1++)
            for (int t2 = 0; t2 < Ta; t2++) {
                const int t[3] = {t0, t1, t2};
                int64_t s[3];   /* the token's low corner in the volume */
                for (int k = 0; k < 3; k++) s[Pa[k]] = a->o[Pa[k]] + SSLD_TOK * (a->flip >> k & 1 ? Ta - 1 - t[k] : t[k]);
                int32_t u = 0;
                for (int k = 0; k < 3 && u >= 0; k++) {
                    const int64_t d = s[Pb[k]] - b->o[Pb[k]];
                    if (d < 0 || d >= b->n || d % SSLD_TOK) { u = -1; break; }
                    const int q = (int)(d / SSLD_TOK);
                    u = u * Tb + (b->flip >> k & 1 ? Tb - 1 - q : q);
                }
                map[((int64_t)t0 * Ta + t1) * Ta + t2] = u;
            }
}
static int r32(double x, int lo) { const int v = (int)lround(x / 32) * 32; return v < lo ? lo : v; }
void ssld_scale(ssld_opt *o, int g)
{
    const ssld_shape s = SSLD_SHAPE_STD;
    if (g <= 0 || g == s.global) return;
    const double f = (double)g / s.global;
    int e = (int)lround(f * SSLD_EDGE / SSLD_TOK) * SSLD_TOK;
    if (e < SSLD_TOK) e = SSLD_TOK;
    o->std = (ssld_shape){r32(f * s.box, g + 32), g, s.nglobal, r32(f * s.local, 32), s.nlocal, 0};
    o->edge = e;
    o->mask_scale = f;
}
/* host bytes of a loader with `threads` threads and `cap` draws in flight, at most: each draw's sample (the box and its context as read, a
   pair's other-scan region, each global's three planes ct / tch / ref, each local) and each thread's scratch (the box read, a pair's read
   and resampling). The larger of the standard and (with long_every) the long-range shapes */
static int64_t shape_bytes(const ssld_shape *h, int64_t *scr)
{
    const int64_t B = h->box + 2 * SSLD_PAD, G = h->global + 2 * SSLD_PAD, g = h->global, l = h->local;
    *scr = B * B * B + 2 * G * G * G;
    return B * B * B + G * G * G + (int64_t)h->nglobal * 3 * g * g * g + (int64_t)h->nlocal * l * l * l + ((int64_t)1 << 20);
}
int64_t ssld_loader_bytes(const struct ssld_src *S, int threads, int cap)
{
    int64_t sa, sb, a = shape_bytes(&S->std, &sa), b = S->o.long_every > 0 ? shape_bytes(&S->lng, &sb) : 0;
    if (b > a) a = b;
    if (S->o.long_every > 0 && sb > sa) sa = sb;
    return (int64_t)cap * a + (int64_t)threads * sa;
}
int ssld_loader_threads(const struct ssld_src *S, int want, int64_t room)
{
    int th = want < 1 ? 1 : want;
    if (th > ULTRA_LOADERS_MAX) {
        fprintf(stderr, "ssl: loaders %d, at most %d for the SSL loader\n", th, ULTRA_LOADERS_MAX);
        th = ULTRA_LOADERS_MAX;
    }
    const int asked = th;
    while (room >= 0 && th > 1 && ssld_loader_bytes(S, th, th + 2) > room) th--;
    if (room >= 0 && ssld_loader_bytes(S, th, th + 2) > room) {
        fprintf(stderr, "ssl: refused: one SSL loader thread and its 3 samples in flight need about %.1f GB of host RAM, this process may take %.1f GB "
                "more (16 GB stay for the machine); wait for other jobs or use smaller crops (ssl_global)\n", ssld_loader_bytes(S, th, th + 2) / 1e9, room / 1e9);
        return 0;
    }
    if (th < asked)
        fprintf(stderr, "ssl: %d SSL loaders (asked %d): %d with %d samples in flight need about %.1f GB of host RAM, this process may take %.1f GB\n", th, asked, asked,
                asked + 2, ssld_loader_bytes(S, asked, asked + 2) / 1e9, room / 1e9);
    return th;
}
int ssld_edge(const struct ssld_src *S) { return S && S->o.edge ? S->o.edge : SSLD_EDGE; }   /* nullptr (a trainer without a loader: tests): SSLD_EDGE */
static int tok_inner(int32_t t, int T, int e)   /* e tokens (SSLD_EDGE / SSLD_TOK, or ssld_opt.edge's) from every face */
{
    const int c[3] = {t / (T * T), t / T % T, t % T};
    return c[0] >= e && c[0] < T - e && c[1] >= e && c[1] < T - e && c[2] >= e && c[2] < T - e;
}

/* the low corner of token t of view w in the volume (z, y, x at the level) */
static void tok_corner(const ssld_view *w, int64_t t, int64_t s[3])
{
    const int T = w->n / SSLD_TOK, *P = ssld_perm[w->perm], c[3] = {(int)(t / ((int64_t)T * T)), (int)(t / T % T), (int)(t % T)};
    for (int k = 0; k < 3; k++) s[P[k]] = w->o[P[k]] + SSLD_TOK * (w->flip >> k & 1 ? T - 1 - c[k] : c[k]);
}
/* a non-mask cell of v by its fill (z, y, x cell indices) */
static void cell_pick(const svol *v, uint64_t *r, int64_t c[3])
{
    const double u = unif(r) * v->zc[v->cn[0] - 1];
    int64_t lo = 0, hi = v->cn[0] - 1;
    while (lo < hi) { const int64_t m = (lo + hi) / 2; if (v->zc[m] > u) hi = m; else lo = m + 1; }
    const int64_t C = v->cn[1] * v->cn[2];
    const uint8_t *pl = v->fill + lo * C;
    double left = u - (lo ? v->zc[lo - 1] : 0);
    int64_t q = 0, last = 0;
    for (; q < C; q++) {
        if (!pl[q]) continue;
        last = q;
        if ((left -= pl[q]) < 0) break;
    }
    if (q == C) q = last;
    c[0] = lo, c[1] = q / v->cn[2], c[2] = q % v->cn[2];
}
/* the box placed uniformly among the positions that hold the cell-sized cube at cs (low corner, voxels), moved inside v and below its limit */
static void box_place(const svol *v, const ssld_shape *sh, const int64_t cs[3], uint64_t *r, int64_t bo[3])
{
    const int64_t lim[3] = {v->zlim, v->S[1], v->S[2]};
    for (int a = 0; a < 3; a++) {
        bo[a] = cs[a] + SSLD_CELL - sh->box + (int64_t)(rng(r) % (uint64_t)(sh->box - SSLD_CELL + 1));
        if (bo[a] > lim[a] - sh->box) bo[a] = lim[a] - sh->box;
        if (bo[a] < 0) bo[a] = 0;
    }
}
/* Where the data is, inside a box: live voxels (not 0) per block of SSLD_TOK^3 on the box's token grid, as a summed-area table, so the live
   voxels of any crop on that grid are one query. From the voxels read (ssld_load: exact) or, before any read, from the non-mask table (the
   plan alone: each block takes its level-5 cell's share; the stores' coarse levels can mark data where level 0 has none, so ssld_load plans
   the views again from the voxels). A crop's offset is drawn among the token-grid offsets in the box in proportion to its live voxels: a crop
   with none is never drawn, and nothing here is a hand-set share. */
typedef struct { int nb; double *sat; } livegrid;   /* nb blocks a side; sat: (nb + 1)^3, sat[0][*][*] = 0 */
static double *lg_at(const livegrid *L, int a, int b, int c) { return L->sat + ((size_t)a * (L->nb + 1) + (size_t)b) * (L->nb + 1) + (size_t)c; }
static void lg_finish(livegrid *L)   /* the blocks' counts at [1..nb] into inclusive prefix sums */
{
    const int N = L->nb;
    for (int a = 1; a <= N; a++)
        for (int b = 1; b <= N; b++)
            for (int c = 1; c <= N; c++)
                *lg_at(L, a, b, c) += *lg_at(L, a - 1, b, c) + *lg_at(L, a, b - 1, c) + *lg_at(L, a, b, c - 1) - *lg_at(L, a - 1, b - 1, c) - *lg_at(L, a - 1, b, c - 1) -
                                      *lg_at(L, a, b - 1, c - 1) + *lg_at(L, a - 1, b - 1, c - 1);
}
static int lg_init(livegrid *L, int box)
{
    L->nb = box / SSLD_TOK;
    L->sat = calloc((size_t)(L->nb + 1) * (L->nb + 1) * (L->nb + 1), sizeof *L->sat);
    return L->sat ? 0 : -1;
}
/* the plan's guess: each block the live voxels its level-5 cell's fill says */
static int lg_table(livegrid *L, const svol *v, const int64_t bo[3], int box)
{
    if (lg_init(L, box)) return -1;
    const double B3 = SSLD_TOK * SSLD_TOK * SSLD_TOK / 255.0;
    for (int a = 0; a < L->nb; a++)
        for (int b = 0; b < L->nb; b++)
            for (int c = 0; c < L->nb; c++) {
                const double q[3] = {bo[0] + a * SSLD_TOK + SSLD_TOK / 2.0, bo[1] + b * SSLD_TOK + SSLD_TOK / 2.0, bo[2] + c * SSLD_TOK + SSLD_TOK / 2.0};
                *lg_at(L, a + 1, b + 1, c + 1) = fill_at(v, q) * B3;
            }
    lg_finish(L);
    return 0;
}
/* exact: the voxels read (region at vo of sides vm; outside it nothing is live) */
static int lg_vox(livegrid *L, const int64_t bo[3], int box, const uint8_t *vox, const int64_t vo[3], const int64_t vm[3])
{
    if (lg_init(L, box)) return -1;
    for (int64_t z = 0; z < box; z++) {
        const int64_t sz = bo[0] + z - vo[0];
        if (sz < 0 || sz >= vm[0]) continue;
        for (int64_t y = 0; y < box; y++) {
            const int64_t sy = bo[1] + y - vo[1];
            if (sy < 0 || sy >= vm[1]) continue;
            const uint8_t *p = vox + ((size_t)sz * (size_t)vm[1] + (size_t)sy) * (size_t)vm[2];
            double *row = lg_at(L, (int)(z / SSLD_TOK) + 1, (int)(y / SSLD_TOK) + 1, 1);
            for (int64_t x = 0; x < box; x++) {
                const int64_t sx = bo[2] + x - vo[2];
                if (sx >= 0 && sx < vm[2] && p[sx]) row[x / SSLD_TOK] += 1;
            }
        }
    }
    lg_finish(L);
    return 0;
}
static double lg_sum(const livegrid *L, const int q[3], int m)   /* live voxels of the crop at blocks q .. q + m */
{
    const int a0 = q[0], b0 = q[1], c0 = q[2], a1 = q[0] + m, b1 = q[1] + m, c1 = q[2] + m;
    return *lg_at(L, a1, b1, c1) - *lg_at(L, a0, b1, c1) - *lg_at(L, a1, b0, c1) - *lg_at(L, a1, b1, c0) + *lg_at(L, a0, b0, c1) + *lg_at(L, a0, b1, c0) +
           *lg_at(L, a1, b0, c0) - *lg_at(L, a0, b0, c0);
}
/* w's offset on the token grid inside the box: in proportion to its crop's live voxels (L), uniform without L or when the box has none.
   Returns the crop's live share (1 without L) */
static double view_offsets(ssld_view *w, const ssld_shape *sh, const int64_t bo[3], uint64_t *r, const livegrid *L)
{
    const int span = (sh->box - w->n) / SSLD_TOK + 1, m = w->n / SSLD_TOK;   /* offsets on the token grid: the tokens of two views coincide */
    double tot = 0;
    if (L) {
        for (int a = 0; a < span; a++)
            for (int b = 0; b < span; b++)
                for (int c = 0; c < span; c++) tot += lg_sum(L, (const int[3]){a, b, c}, m);
    }
    if (!(tot > 0)) {
        for (int a = 0; a < 3; a++) w->o[a] = bo[a] + SSLD_TOK * (int64_t)(rng(r) % (uint64_t)span);
        return L ? 0 : 1;
    }
    double u = unif(r) * tot;
    int q[3] = {span - 1, span - 1, span - 1};
    double got = 0;
    for (int a = 0; a < span && u >= 0; a++)
        for (int b = 0; b < span && u >= 0; b++)
            for (int c = 0; c < span && u >= 0; c++) {
                const double x = lg_sum(L, (const int[3]){a, b, c}, m);
                if (x > 0 && (u -= x) < 0) q[0] = a, q[1] = b, q[2] = c, got = x;
            }
    if (!(got > 0)) got = lg_sum(L, q, m);   /* rounding at the end of the sum: the last offset */
    for (int a = 0; a < 3; a++) w->o[a] = bo[a] + SSLD_TOK * q[a];
    return got / ((double)w->n * w->n * w->n);
}
/* pairs: valid[t] for the tokens of global 1 (resampled from the other scan): each of its 8 corners maps into the other scan at least one voxel
   inside it and below its z limit (the trilinear neighbours exist), in a level-5 cell at least half non-mask. The corners are the token lattice
   o + k SSLD_TOK, k = 0 .. T, in the volume's axes, shared by neighbouring tokens (the far corner one voxel past the token: conservative) */
static void pair_valid(const ssld_src *S, const ssld_sample *s, uint8_t *valid)
{
    const ssld_view *w = &s->v[1];
    const spair *p = &S->pr[s->rec];
    const svol *o = &S->v[s->ovol];
    const int T = w->n / SSLD_TOK, K = T + 1;
    const double lim[3] = {(double)o->zlim - 2, (double)o->S[1] - 2, (double)o->S[2] - 2};
    uint8_t *ok = malloc((size_t)K * K * K);
    for (int a = 0; a < K; a++)
        for (int b = 0; b < K; b++)
            for (int c = 0; c < K; c++) {
                const double g[3] = {(double)(w->o[0] + a * SSLD_TOK), (double)(w->o[1] + b * SSLD_TOK), (double)(w->o[2] + c * SSLD_TOK)};
                double q[3];
                pair_pt(S, p, s->gside == 0, g, q);
                ok[((size_t)a * K + b) * K + c] = q[0] >= 0 && q[1] >= 0 && q[2] >= 0 && q[0] <= lim[0] && q[1] <= lim[1] && q[2] <= lim[2] && fill_at(o, q) >= 128;
            }
    for (int64_t t = 0; t < (int64_t)T * T * T; t++) {
        int64_t c[3];
        tok_corner(w, t, c);
        const int k0 = (int)((c[0] - w->o[0]) / SSLD_TOK), k1 = (int)((c[1] - w->o[1]) / SSLD_TOK), k2 = (int)((c[2] - w->o[2]) / SSLD_TOK);
        int v = 1;
        for (int e = 0; e < 8 && v; e++) v = ok[((size_t)(k0 + (e >> 2)) * K + (size_t)(k1 + (e >> 1 & 1))) * K + (size_t)(k2 + (e & 1))];
        valid[t] = (uint8_t)v;
    }
    free(ok);
}
/* the blur of scan o resampled (trilinear) onto the grid of g, in g's voxels: o's own, and the interpolation's 1/6 of an o voxel squared per
   axis (the variance t (1 - t) of linear interpolation, averaged over the offset t) */
static double pair_blur(const svol *o, const svol *g) { return sqrt(o->blur * o->blur + 1.0 / 6) * o->um / g->um; }
double ssld_blur_max(const ssld_src *S)
{
    double m = 0;
    for (int k = 0; k < S->nv; k++) m = fmax(m, S->v[k].blur);
    for (int k = 0; k < S->npr; k++)
        m = fmax(m, fmax(pair_blur(&S->v[S->pr[k].mov], &S->v[S->pr[k].fix]), pair_blur(&S->v[S->pr[k].fix], &S->v[S->pr[k].mov])));
    return m;
}
/* token t of view w (on v's grid) has data by v's level-5 fill table: its 32^3 cell is at least half non-mask. The plan's guess, before voxels;
   ssld_load checks the voxels (score_data) */
static int tok_data(const svol *v, const ssld_view *w, int64_t t)
{
    int64_t c[3];
    tok_corner(w, t, c);
    const double q[3] = {c[0] + SSLD_TOK / 2.0 - 0.5, c[1] + SSLD_TOK / 2.0 - 0.5, c[2] + SSLD_TOK / 2.0 - 0.5};
    return fill_at(v, q) >= 128;
}

/* ---- the draw ---- */
static int plan_k(const ssld_src *S, uint64_t i, int k, const uint8_t *vox, const int64_t vo[3], const int64_t vm[3], ssld_sample *s);
int ssld_plan(const ssld_src *S, uint64_t i, ssld_sample *s) { return plan_k(S, i, 0, nullptr, nullptr, nullptr, s); }
/* try k of draw i: k = 0 is the draw itself; k > 0 another stream of the same (seed, i), for a draw placed again (ssld_draw) */
static int plan_k(const ssld_src *S, uint64_t i, int k, const uint8_t *vox, const int64_t vo[3], const int64_t vm[3], ssld_sample *s)
{
    *s = (ssld_sample){.seed = S->o.seed, .i = i, .replaced = k};
    const int lng = S->o.long_every > 0 && i % (uint64_t)S->o.long_every == (uint64_t)S->o.long_every - 1;
    const int pair = !lng && S->npr > 0 && S->o.pair_every > 0 && i % (uint64_t)S->o.pair_every == (uint64_t)S->o.pair_every - 1;
    const ssld_shape *sh = lng ? &S->lng : &S->std;
    uint64_t r = S->o.seed * 0x9e3779b97f4a7c15ull ^ i * 0xd6e8feb86659fd93ull;
    r = rng(&r) ^ i;
    if (k) r ^= (uint64_t)k * 0xa24baed4963ee407ull, r = rng(&r);
    const spair *pp = nullptr;
    int an = -1;   /* pairs: the volume the cell is drawn from (the smaller scan, whose data the other mostly covers) */
    if (pair) {
        const double u = unif(&r);
        int k = 0;
        while (k < S->npr - 1 && S->pcum[k] <= u) k++;
        while (k > 0 && S->pr[k].p <= 0) k--;
        pp = &S->pr[k];
        s->pair = 1, s->rec = k, s->gside = (int)(rng(&r) & 1);
        s->vol = s->gside ? pp->mov : pp->fix, s->ovol = s->gside ? pp->fix : pp->mov;
        an = S->v[pp->mov].tot <= S->v[pp->fix].tot ? pp->mov : pp->fix;
    } else {
        const double u = unif(&r);
        int k = 0;
        while (k < S->nv - 1 && S->cum[k] <= u) k++;
        while (k > 0 && S->v[k].p <= 0) k--;
        s->vol = k;
    }
    const svol *v = &S->v[s->vol];
    s->ng = sh->nglobal, s->nv = sh->nglobal + (pair ? 0 : sh->nlocal);   /* a pair has globals only (the cross-scan loss reads globals) */
    int ns = 0;
    /* a pair whose second global holds no scorable token after the offset redraws is placed again (a cell of the other scan can map near the
       edge of this one) */
    for (int place = 0; place < (pair ? 16 : 1) && !ns; place++) {
        int64_t c[3], cs[3], bo[3];
        cell_pick(pair ? &S->v[an] : v, &r, c);
        if (!pair || an == s->vol) for (int a = 0; a < 3; a++) cs[a] = c[a] * SSLD_CELL;
        else {   /* the cell's centre on the grid of the box's volume */
            const double m[3] = {(c[0] + 0.5) * SSLD_CELL - 0.5, (c[1] + 0.5) * SSLD_CELL - 0.5, (c[2] + 0.5) * SSLD_CELL - 0.5};
            double g[3];
            pair_pt(S, pp, an == pp->fix, m, g);
            for (int a = 0; a < 3; a++) cs[a] = (int64_t)floor(g[a] + 0.5) - SSLD_CELL / 2;
        }
        box_place(v, sh, cs, &r, bo);
        snprintf(s->src.ct, sizeof s->src.ct, "%s", v->path);
        s->src.level = s->src.tgt_level = v->level, s->src.kind = WK_NONE;   /* tgt_level = level always (docs/SSL.md 4b) */
        for (int a = 0; a < 3; a++) s->src.box[2 * a] = bo[a], s->src.box[2 * a + 1] = bo[a] + sh->box;
        /* where the data is in the box: from the voxels when ssld_load has them (a pair reads only global 0's region: the table), else the table */
        livegrid LG = {};
        const int lgok = !(vox && !pair ? lg_vox(&LG, bo, sh->box, vox, vo, vm) : lg_table(&LG, v, bo, sh->box));
        s->live_min = 1;
        for (int j = 0; j < s->nv; j++) {
            ssld_view *w = &s->v[j];
            w->global = j < s->ng, w->n = w->global ? sh->global : sh->local;
            s->live_min = fmin(s->live_min, view_offsets(w, sh, bo, &r, lgok ? &LG : nullptr));
            w->perm = (int)(rng(&r) % 6), w->flip = (int)(rng(&r) % 8);
            for (int a = 0; a < 3; a++) w->shift[a] = unif(&r) - 0.5;
            const svol *lv = pair && j == 1 ? &S->v[s->ovol] : v;
            look_draw(lv, &r, w);   /* a pair's second global has the other scan's look */
            if (test_noiseless) w->noise = 0;
            w->air = lv->lev[0], w->pap = lv->lev[1], w->blur = lv == v ? v->blur : pair_blur(lv, v);
        }
        /* the cell map between the first two globals, then the masks: the scorable tokens (mapped, SSLD_EDGE from every face of both, with data
           by the level-5 fill table (tok_data), and for a pair inside the other scan's data) steer them; a pair with no scorable token has the second global's offsets redrawn (docs/SSL.md,
           "Changes after the first measurements" 2) */
        const int ed = (!sh->long_range && !pair && S->o.edge ? S->o.edge : SSLD_EDGE) / SSLD_TOK;   /* pairs keep SSLD_EDGE */
        for (int k = 0; k < 64 && !ns; k++) {
            if (k) s->redraw_off++, view_offsets(&s->v[1], sh, bo, &r, lgok ? &LG : nullptr);
            if (pair) {
                const int T1 = s->v[1].n / SSLD_TOK;
                if (!s->valid) s->valid = malloc((size_t)T1 * T1 * T1);
                pair_valid(S, s, s->valid);
            }
            for (int a = 0; a < 2; a++) {
                const ssld_view *x = &s->v[a], *y = &s->v[1 - a];
                const int T = x->n / SSLD_TOK, Ty = y->n / SSLD_TOK;
                const int64_t N = (int64_t)T * T * T;
                if (!s->map[a]) s->map[a] = malloc((size_t)N * sizeof(int32_t)), s->score[a] = calloc((size_t)N, 1);
                ssld_cellmap(x, y, s->map[a]);
                for (int64_t t = 0; t < N; t++) {
                    const int32_t u = s->map[a][t];
                    ns += s->score[a][t] = u >= 0 && tok_inner((int32_t)t, T, ed) && tok_inner(u, Ty, ed) && (!pair || s->valid[a ? t : u]) && tok_data(v, x, t);
                }
            }
        }
        free(LG.sat);
    }
    if (pair && !ns) return -1;
    for (int j = 0; j < s->ng; j++) {
        ssld_view *w = &s->v[j];
        const int T = w->n / SSLD_TOK;
        const int64_t N = (int64_t)T * T * T;
        const uint8_t *sc = j < 2 ? s->score[j] : nullptr;
        int nsl = 0;
        for (int64_t t = 0; sc && t < N; t++) nsl += sc[t];
        w->mask = calloc((size_t)N, 1);
        w->masked = unif(&r) < MASK_P && (!pair || S->o.pair_mask);
        w->ratio = MASK_R[0] + (MASK_R[1] - MASK_R[0]) * unif(&r);
        int nsc = 0;
        /* a masked global with no scored token has its masks redrawn (docs/SSL.md, "Changes after the first measurements" 2); with a scorable
           token the first block covers one, so this only repeats when the cap refused every block placed there */
        for (int k = 0; w->masked && k < 16 && (k == 0 || (nsl > 0 && nsc == 0)); k++) {
            s->redraw_mask += k > 0;
            memset(w->mask, 0, (size_t)N);
            w->nmask = mask_draw(&r, T, sh->long_range, S->o.mask_scale, w->ratio, sc, w->mask, &nsc);
        }
        if (j >= 2) continue;
        if (pair && !w->masked) { s->nscore[j] = nsl; continue; }   /* an unmasked pair view: every scorable token is scored */
        for (int64_t t = 0; t < N; t++) s->score[j][t] &= w->mask[t];
        s->nscore[j] = nsc;
    }
    return 0;
}
void ssld_free(ssld_sample *s)
{
    for (int j = 0; j < s->nv; j++) {
        ssld_view *w = &s->v[j];
        if (w->tch != w->ct) free(w->tch);
        free(w->ct), free(w->ref), free(w->mask);
    }
    for (int a = 0; a < 2; a++) free(s->map[a]), free(s->score[a]);
    free(s->valid), free(s->raw), free(s->raw1);
    *s = (ssld_sample){};
}
int ssld_manifest(const ssld_sample *s, char *line, size_t n)
{
    int k = snprintf(line, n, "ssl\t%llu\t%llu\t%s\t%d\t%ld %ld %ld\t%d\t%d %d %d %.3f", (unsigned long long)s->i, (unsigned long long)s->seed, s->src.ct, s->src.level,
                     (long)s->src.box[0], (long)s->src.box[2], (long)s->src.box[4], (int)(s->src.box[1] - s->src.box[0]), s->redraw_off, s->redraw_mask, s->replaced, s->live_min);
    if (!s->pair || k < 0 || (size_t)k >= n) return k;
    /* the record's name from the two volumes' ids: <moving id>_to_<fixed id> under <xforms>/<scroll>/transforms (the head names xforms) */
    const char *g = strrchr(s->src.ct, '/'), *o = strrchr(s->src2.ct, '/');
    g = g ? g + 1 : s->src.ct, o = o ? o + 1 : s->src2.ct;
    const char *mv = s->gside ? g : o, *fx = s->gside ? o : g;
    const int64_t *b = s->src2.box;
    return k + snprintf(line + k, n - (size_t)k, "\tpair\t%s\t%d\t%.14s_to_%.14s\t%d\t%ld %ld %ld %ld %ld %ld", s->src2.ct, s->src2.level, mv, fx, s->gside,
                        (long)b[0], (long)b[1], (long)b[2], (long)b[3], (long)b[4], (long)b[5]);
}
int ssld_manifest_head(const ssld_src *S, char *line, size_t n)
{
    return snprintf(line, n, "ssld_head\tseed %llu\theld %s\texclude %s\teq %s\tlong_every %d\tcorpus_root %s\tpair_every %d\txforms %s\tpair_mask %d",
                    (unsigned long long)S->o.seed, S->o.held ? S->o.held : SSLD_HELD, S->o.exclude ? S->o.exclude : "", S->o.eq_json ? S->o.eq_json : "",
                    S->o.long_every, S->o.corpus_root ? S->o.corpus_root : "", S->o.pair_every, S->o.xforms ? S->o.xforms : SSLD_XFORMS, S->o.pair_mask);
}
int ssld_manifest_pair(const ssld_src *S, int k, char *line, size_t n)
{
    const spair *p = &S->pr[k];
    const svol *m = &S->v[p->mov], *f = &S->v[p->fix];
    return snprintf(line, n, "ssld_pair\t%s\t%s\t%s\t%d\t%ld\t%s\t%s\t%d\t%ld\t%.6g\t%.6f", p->dir, m->id, m->path, m->level, (long)m->zlim, f->id, f->path, f->level,
                    (long)f->zlim, p->w, p->p);
}

/* ---- voxels ---- */
typedef struct { uint8_t *v; int64_t o[3], m[3]; } sbuf;   /* a read box: origin and size in the volume at the level; everything outside it is unknown (0) */

/* The filter of eq_apply (docs/NORM.md: out = g U(B(v)) + o, unknown voxels left out of every kernel) kept in float: the view is rounded once, after
   its shift and noise. Same sampled kernels as equal.c (eq_gauss_resp is their response). */
static int gtaps(double sig, float *k)
{
    if (sig < 0.05) { k[0] = 1; return 0; }
    int R = (int)ceil(4 * sig);
    if (R > 64) R = 64;
    double t = 0;
    for (int q = -R; q <= R; q++) t += exp(-0.5 * q * q / (sig * sig));
    for (int q = -R; q <= R; q++) k[q + R] = (float)(exp(-0.5 * q * q / (sig * sig)) / t);
    return R;
}
/* per-thread scratch reused across draws (a draw's float regions are ~70 MB a global: allocating them fresh cost about a fifth of a draw in page
   faults and zeroing, measured with perf). Slots: 0 region u8, 1-2 float planes, 3 the box read, 4-5 a pair's read and resampled region. Kept for
   the thread's life: about 0.25 GB per loader thread at the standard shapes */
enum { SCR_RG, SCR_F, SCR_G, SCR_BOX, SCR_PREAD, SCR_PRES, SCR_PL, SCR_N };
static _Thread_local struct { void *p[SCR_N]; size_t n[SCR_N]; } scr;
static void *scratch(int k, size_t n)
{
    if (scr.n[k] < n) {
        free(scr.p[k]);
        scr.p[k] = malloc(n), scr.n[k] = scr.p[k] ? n : 0;
    }
    return scr.p[k];
}
/* o[x] (=, or += unless set) w0 a0[x] + .. + w3 a3[x], x < L: four taps a pass, so o is read and written once per four taps, not per tap */
static inline void taps4(float *restrict o, const float *restrict a0, const float *restrict a1, const float *restrict a2, const float *restrict a3,
                         float w0, float w1, float w2, float w3, size_t L, int set)
{
    if (set) for (size_t x = 0; x < L; x++) o[x] = w0 * a0[x] + w1 * a1[x] + w2 * a2[x] + w3 * a3[x];
    else for (size_t x = 0; x < L; x++) o[x] += w0 * a0[x] + w1 * a1[x] + w2 * a2[x] + w3 * a3[x];
}
/* o[x] = sum over j < n of k[j] a[j st + x], x < L; the last pass's missing taps weigh 0 (and read row 0 again) */
static inline void taps(float *restrict o, const float *a, size_t st, const float *k, int n, size_t L)
{
    for (int j = 0; j < n; j += 4) {
        const float *r[4];
        float w[4];
        for (int u = 0; u < 4; u++) r[u] = a + (size_t)(j + u < n ? j + u : j) * st, w[u] = j + u < n ? k[j + u] : 0.f;
        taps4(o, r[0], r[1], r[2], r[3], w[0], w[1], w[2], w[3], L, j == 0);
    }
}
/* One row (x) of the separable Gaussian, every output written once: the edges with the taps inside the row, the interior tap by tap */
static inline void conv_row(const float *restrict a, float *restrict o, int m, const float *k, int R)
{
    for (int x = 0; x < m && x < R; x++) {
        float s = 0;
        for (int q = -x; q <= R && x + q < m; q++) s += k[q + R] * a[x + q];
        o[x] = s;
    }
    for (int x = m - R > R ? m - R : R; x < m; x++) {
        float s = 0;
        for (int q = -R; x + q < m; q++) s += k[q + R] * a[x + q];
        o[x] = s;
    }
    if (m <= 2 * R) return;
    taps(o + R, a, 1, k, 2 * R + 1, (size_t)(m - 2 * R));   /* o[R + x] = sum_j k[j] a[x + j] */
}
/* rows i of the output (n floats apart, rows of L floats from x0) along an axis of m rows of stride st: the 2 R + 1 input rows of a strip of
   CONV_STRIP floats stay in L1 */
enum { CONV_STRIP = 512 };
static void conv_rows(const float *restrict in, float *restrict out, int m, size_t st, size_t len, const float *k, int R)
{
    for (size_t x0 = 0; x0 < len; x0 += CONV_STRIP) {
        const size_t L = len - x0 < CONV_STRIP ? len - x0 : CONV_STRIP;
        for (int i = 0; i < m; i++) {
            float *o = out + (size_t)i * st + x0;
            const int q0 = i - R < 0 ? -i : -R, q1 = i + R >= m ? m - 1 - i : R;
            taps(o, in + (size_t)(i + q0) * st + x0, st, k + q0 + R, q1 - q0 + 1, L);
        }
    }
}
/* out = the separable Gaussian of in along one axis (2: x, 1: y, 0: z) over a cube of side m, zero outside the cube */
static void conv_ax(const float *restrict in, float *restrict out, int m, int ax, const float *k, int R)
{
    const size_t W = (size_t)m, HW = W * W;
    if (ax == 2) { for (size_t r = 0; r < HW; r++) conv_row(in + r * W, out + r * W, m, k, R); return; }
    if (ax == 1) { for (int z = 0; z < m; z++) conv_rows(in + z * HW, out + z * HW, m, W, W, k, R); return; }
    conv_rows(in, out, m, HW, HW, k, R);
}
/* out = the 3D Gaussian of the cube src (src8: of src8 != 0 instead), x and y plane by plane (a plane stays in L2), then z in strips: the cube
   streams through memory twice rather than six times. pl: scratch of a plane. out may not be src */
static void blur3(const float *src, const uint8_t *src8, float *restrict t, float *out, int m, const float *k, int R, float *restrict pl)
{
    const size_t W = (size_t)m, HW = W * W;
    for (int z = 0; z < m; z++) {
        if (src8) {
            float *a = out + z * HW;   /* out's plane z as the row source: it is written by the z pass only after every plane is done */
            for (size_t i = 0; i < HW; i++) a[i] = src8[z * HW + i] != 0;
            for (size_t r = 0; r < W; r++) conv_row(a + r * W, pl + r * W, m, k, R);
        } else for (size_t r = 0; r < W; r++) conv_row(src + z * HW + r * W, pl + r * W, m, k, R);
        conv_rows(pl, t + z * HW, m, W, W, k, R);
    }
    conv_rows(t, out, m, HW, HW, k, R);
}

/* normalised Gaussian of v over the known voxels (in != 0), in place; t, d: scratch. d = nullptr: every voxel of the cube is known, and the result
   is exact from the kernel radius inwards */
static void nblur3(float *v, const uint8_t *in, int m, double sig, float *t, float *d)
{
    float k[129];
    const int R = gtaps(sig, k);
    const size_t N = (size_t)m * (size_t)m * (size_t)m;
    if (!R) return;
    float *pl = scratch(SCR_PL, (size_t)m * (size_t)m * sizeof(float));
    blur3(v, nullptr, t, v, m, k, R, pl);   /* v -> t (x, y) -> v (z): the z pass reads only t */
    if (!d) return;
    blur3(nullptr, in, t, d, m, k, R, pl);
    for (size_t i = 0; i < N; i++) v[i] = in[i] ? v[i] / d[i] : 0;
}
/* v = g U(B(in)) + o over a cube of side m; t: scratch; nullptr (no memory): -1 */
static int look_apply(const eq_filter *e, const uint8_t *in, int m, float *v, float *t)
{
    const size_t N = (size_t)m * (size_t)m * (size_t)m;
    const int blur = e->sb >= 0.05 || e->c != 0;
    float *d = blur && memchr(in, 0, N) ? malloc(N * sizeof(float)) : nullptr, *u = e->c != 0 ? malloc(N * sizeof(float)) : nullptr;
    if ((blur && memchr(in, 0, N) && !d) || (e->c != 0 && !u)) { free(d), free(u); return -1; }
    for (size_t i = 0; i < N; i++) v[i] = in[i];
    nblur3(v, in, m, e->sb, t, d);
    if (u) {
        memcpy(u, v, N * sizeof(float));
        nblur3(u, in, m, e->su, t, d);
        const float c = (float)e->c;
        for (size_t i = 0; i < N; i++) v[i] += c * (v[i] - u[i]);
    }
    const float g = (float)e->g, o = (float)e->o;
    for (size_t i = 0; i < N; i++) v[i] = g * v[i] + o;
    free(d), free(u);
    return 0;
}
/* out(i) = in sampled d voxels further along the axis: Catmull-Rom over 4 taps where all four are known voxels (mk != 0), unchanged elsewhere */
static void shift_axis(const float *in, float *out, const uint8_t *mk, int m, int ax, double d)
{
    double wd[4];
    int base;
    cr_w(d, &base, wd);
    const float w0 = (float)wd[0], w1 = (float)wd[1], w2 = (float)wd[2], w3 = (float)wd[3];
    const int64_t st = ax == 0 ? (int64_t)m * m : ax == 1 ? m : 1, o0 = (base - 1) * st;
    const int x0 = ax == 2 ? 1 - base : 0, x1 = ax == 2 ? m - base - 2 : m;
    for (int q0 = 0; q0 < m; q0++)
        for (int q1 = 0; q1 < m; q1++) {
            const int64_t p = ((int64_t)q0 * m + q1) * m;
            const int l = ax == 0 ? q0 : q1;
            memcpy(out + p, in + p, (size_t)m * sizeof(float));
            if (ax != 2 && (l + base - 1 < 0 || l + base + 2 >= m)) continue;
            for (int x = x0; x < x1; x++) {
                const int64_t a = p + x + o0;
                if (mk[a] && mk[a + st] && mk[a + 2 * st] && mk[a + 3 * st]) out[p + x] = w0 * in[a] + w1 * in[a + st] + w2 * in[a + 2 * st] + w3 * in[a + 3 * st];
            }
        }
}
/* the view's n^3 voxels out of a region of side m = n + 2 rad about it (u8 `z8`, or float `F` where given; z8 == 0 is the mask), under its symmetry,
   with white noise of sigma sn (stream h) and one rounding; a real voxel never becomes 0 */
static void gather(const ssld_view *w, int rad, const uint8_t *z8, const float *F, double sn, uint64_t h, uint8_t *out)
{
    const int n = w->n, m = n + 2 * rad, *P = ssld_perm[w->perm];
    const int64_t st[3] = {(int64_t)m * m, m, 1};
    int64_t step[3], start = 0;
    for (int a = 0; a < 3; a++) {
        const int rev = w->flip >> a & 1;
        step[a] = (rev ? -1 : 1) * st[P[a]], start += (rad + (rev ? n - 1 : 0)) * st[P[a]];
    }
    const float s = (float)(sn * sqrt(3.0) / 65536);   /* the sum of four 16-bit uniforms has sd 65536 / sqrt 3 */
    for (int i0 = 0; i0 < n; i0++) {
        uint64_t q = h ^ (uint64_t)(i0 + 1) * 0xd6e8feb86659fd93ull;
        for (int i1 = 0; i1 < n; i1++) {
            const int64_t b = start + i0 * step[0] + i1 * step[1];
            uint8_t *o = out + ((size_t)i0 * (size_t)n + (size_t)i1) * (size_t)n;
            for (int i2 = 0; i2 < n; i2++) {
                const int64_t p = b + i2 * step[2];
                if (!z8[p]) { o[i2] = 0; continue; }
                float x = F ? F[p] : (float)z8[p];
                if (sn > 0) {
                    const uint64_t g = rng(&q);
                    x += s * (float)((int64_t)((g & 0xffff) + (g >> 16 & 0xffff) + (g >> 32 & 0xffff) + (g >> 48)) - 131070);
                }
                x = rintf(x);
                o[i2] = (uint8_t)(x < 1 ? 1 : x > 255 ? 255 : x);
            }
        }
    }
}
static int view_make(const sbuf *b, const eq_filter *base, ssld_view *w, uint64_t h)
{
    const int n = w->n, rb = eq_radius(base), rl = eq_radius(&w->look), rad = (rb > rl ? rb : rl) + 2, m = n + 2 * rad;
    if (rad > SSLD_PAD) return fprintf(stderr, "ssl: a filter of radius %d needs more context than the %d read about the box\n", rad, SSLD_PAD), -1;
    const size_t M = (size_t)m * (size_t)m * (size_t)m, V = (size_t)n * (size_t)n * (size_t)n;
    uint8_t *rg = scratch(SCR_RG, M), *out = malloc(V);
    float *F = scratch(SCR_F, M * sizeof(float)), *G = scratch(SCR_G, M * sizeof(float));
    if (!rg || !out || !F || !G) { free(out); return -1; }
    memset(rg, 0, M);
    const int64_t ro[3] = {w->o[0] - rad, w->o[1] - rad, w->o[2] - rad};
    const int64_t xa = ro[2] > b->o[2] ? ro[2] : b->o[2], xb = ro[2] + m < b->o[2] + b->m[2] ? ro[2] + m : b->o[2] + b->m[2];
    for (int z = 0; z < m && xa < xb; z++) {
        const int64_t sz = ro[0] + z - b->o[0];
        if (sz < 0 || sz >= b->m[0]) continue;
        for (int y = 0; y < m; y++) {
            const int64_t sy = ro[1] + y - b->o[1];
            if (sy < 0 || sy >= b->m[1]) continue;
            memcpy(rg + ((size_t)z * (size_t)m + (size_t)y) * (size_t)m + (size_t)(xa - ro[2]), b->v + (sz * b->m[1] + sy) * b->m[2] + (xa - b->o[2]), (size_t)(xb - xa));
        }
    }
    int rc = look_apply(&w->look, rg, m, F, G);
    for (int a = 0; a < 3 && !rc; a++) {
        if (fabs(w->shift[a]) <= 1e-9) continue;
        shift_axis(F, G, rg, m, a, w->shift[a]);
        float *t = F; F = G, G = t;
    }
    if (!rc) gather(w, rad, rg, F, w->noise, h, out);
    int64_t hist[256] = {}, tot = 0, acc = 0;
    for (size_t i = 0; i < V && !rc; i++) hist[out[i]]++;
    for (int g = 1; g < 256; g++) tot += hist[g];
    w->fill = 1;
    for (int g = 1; g < 256 && tot; g++)
        if ((acc += hist[g]) * 2 >= tot) { w->fill = (uint8_t)g; break; }
    if (!rc && w->global) {
        w->ref = malloc(V);
        if (!w->ref) rc = -1;
        else if (identity(base)) gather(w, rad, rg, nullptr, 0, 0, w->ref);
        else if (!(rc = look_apply(base, rg, m, F, G))) gather(w, rad, rg, F, 0, 0, w->ref);
    }
    if (rc) { free(out); return rc; }
    w->ct = out;
    if (!w->global) return 0;
    w->tch = out;
    if (w->masked && w->nmask) {
        w->ct = malloc(V);
        if (!w->ct) { w->ct = out; return -1; }
        memcpy(w->ct, out, V);
        const int T = n / SSLD_TOK;
        for (int t0 = 0; t0 < T; t0++)
            for (int t1 = 0; t1 < T; t1++)
                for (int t2 = 0; t2 < T; t2++) {
                    if (!w->mask[((size_t)t0 * (size_t)T + (size_t)t1) * (size_t)T + (size_t)t2]) continue;
                    for (int z = 0; z < SSLD_TOK; z++)
                        for (int y = 0; y < SSLD_TOK; y++) {
                            uint8_t *p = w->ct + ((size_t)(t0 * SSLD_TOK + z) * (size_t)n + (size_t)(t1 * SSLD_TOK + y)) * (size_t)n + (size_t)(t2 * SSLD_TOK);
                            for (int x = 0; x < SSLD_TOK; x++) if (p[x]) p[x] = w->fill;
                        }
                }
    }
    return 0;
}
/* a pair's second global: the other scan resampled (trilinear) onto the grid of the box's volume over the view and SSLD_PAD about it, then made
   like any view (its look, shift, noise and symmetry; the other scan's equalisation as the base). The map from the grid to the other scan is
   evaluated exactly on a lattice of PAIR_Q voxels and interpolated in between (the record is an affine plus a displacement field on nodes
   187 level-0 voxels apart, so the lattice adds no visible error). A voxel is 0 (unknown) where any of its 8 neighbours in the other scan is 0
   or outside what was read; the read stops below the other scan's z limit and passes the guard. src2 gets the other scan and the box read. */
enum { PAIR_Q = 8 };
static int quiet_refusal;   /* tests that provoke a refusal */
static int pair_view(const ssld_src *S, ssld_sample *s, uint64_t h)
{
    const spair *p = &S->pr[s->rec];
    const svol *o = &S->v[s->ovol];
    ssld_view *w = &s->v[1];
    const int M = w->n + 2 * SSLD_PAD, NL = (M - 1) / PAIR_Q + 2;
    const int64_t ro[3] = {w->o[0] - SSLD_PAD, w->o[1] - SSLD_PAD, w->o[2] - SSLD_PAD};
    double *L = malloc((size_t)NL * NL * NL * 3 * sizeof *L), mn[3] = {1e300, 1e300, 1e300}, mx[3] = {-1e300, -1e300, -1e300}, mxi = -1e300;
    if (!L) return -1;
    for (int a = 0; a < NL; a++)
        for (int b = 0; b < NL; b++)
            for (int c = 0; c < NL; c++) {
                const double g[3] = {(double)(ro[0] + a * PAIR_Q), (double)(ro[1] + b * PAIR_Q), (double)(ro[2] + c * PAIR_Q)};
                double *q = L + (((size_t)a * NL + b) * NL + c) * 3;
                pair_pt(S, p, s->gside == 0, g, q);
                for (int k = 0; k < 3; k++) mn[k] = fmin(mn[k], q[k]), mx[k] = fmax(mx[k], q[k]);
                int in = 1;   /* a lattice point within a lattice step of the view itself (not its context): the view's own reach */
                for (int k = 0; k < 3; k++) { const int u = (k == 0 ? a : k == 1 ? b : c) * PAIR_Q; in &= u >= SSLD_PAD - PAIR_Q && u <= SSLD_PAD + w->n + PAIR_Q; }
                if (in) mxi = fmax(mxi, q[0]);
            }
    sbuf ob = {};
    /* as read_range: a view whose own reach stays below the other scan's reserved limit reads its context only up to it (rev-data 7) */
    const int64_t lim[3] = {(int64_t)ceil(mxi) + 2 <= o->rlim && o->rlim < o->zlim ? o->rlim : o->zlim, o->S[1], o->S[2]};
    for (int k = 0; k < 3; k++) {
        ob.o[k] = (int64_t)floor(mn[k]) - 1;
        int64_t hi = (int64_t)ceil(mx[k]) + 2;
        if (ob.o[k] < 0) ob.o[k] = 0;
        if (hi > lim[k]) hi = lim[k];
        ob.m[k] = hi - ob.o[k];
    }
    snprintf(s->src2.ct, sizeof s->src2.ct, "%s", o->path);
    s->src2.level = s->src2.tgt_level = o->level, s->src2.kind = WK_NONE;
    for (int k = 0; k < 3; k++) s->src2.box[2 * k] = ob.o[k], s->src2.box[2 * k + 1] = ob.o[k] + ob.m[k];
    char why[240];
    if (ob.m[0] <= 0 || ob.m[1] <= 0 || ob.m[2] <= 0 || guard(S->o.held, o->path, o->level, o->S, ob.o[0], ob.o[0] + ob.m[0], why, sizeof why)) {
        if (!quiet_refusal) fprintf(stderr, "ssl: pair draw %llu refused: %s\n", (unsigned long long)s->i, ob.m[0] <= 0 || ob.m[1] <= 0 || ob.m[2] <= 0 ? "nothing of the other scan" : why);
        free(L);
        return -2;
    }
    const size_t RN = (size_t)ob.m[0] * (size_t)ob.m[1] * (size_t)ob.m[2], MM = (size_t)M * M * M;
    ob.v = scratch(SCR_PREAD, RN);
    uint8_t *rs = scratch(SCR_PRES, MM);
    if (rs) memset(rs, 0, MM);
    double *row = malloc((size_t)NL * 3 * sizeof *row);
    if (ob.o[0] + ob.m[0] > o->rlim) {   /* only under ALLOW: the other scan's read passes what REFUSE keeps out */
        snprintf(why, sizeof why, "pair draw %llu reads z %ld..%ld of %s at level %d, past the reserved limit %ld", (unsigned long long)s->i, (long)ob.o[0],
                 (long)(ob.o[0] + ob.m[0]), o->path, o->level, (long)o->rlim);
        data_saw_mark(why);
    }
    int rc = !ob.v || !rs || !row || !o->z ? -1 : norm_read(o->z, o->path, o->level, ob.o, ob.m, ob.v);
    const int64_t sy = ob.m[2], sz = ob.m[1] * ob.m[2];
    for (int z = 0; z < M && !rc; z++) {
        const int az = z / PAIR_Q;
        const double fz = (double)(z % PAIR_Q) / PAIR_Q;
        for (int y = 0; y < M; y++) {
            const int ay = y / PAIR_Q;
            const double fy = (double)(y % PAIR_Q) / PAIR_Q;
            for (int c = 0; c < NL; c++)   /* the lattice row at (z, y), bilinear in z and y */
                for (int k = 0; k < 3; k++) {
                    const double *q = L + (((size_t)az * NL + ay) * NL + c) * 3 + k;
                    const size_t dy = (size_t)NL * 3, dz = (size_t)NL * NL * 3;
                    row[c * 3 + k] = (1 - fz) * ((1 - fy) * q[0] + fy * q[dy]) + fz * ((1 - fy) * q[dz] + fy * q[dz + dy]);
                }
            uint8_t *out = rs + ((size_t)z * M + y) * M;
            for (int x = 0; x < M; x++) {
                const int ax = x / PAIR_Q;
                const double fx = (double)(x % PAIR_Q) / PAIR_Q;
                double t[3];
                for (int k = 0; k < 3; k++) t[k] = (1 - fx) * row[ax * 3 + k] + fx * row[(ax + 1) * 3 + k] - (double)ob.o[k];
                const int64_t i0 = (int64_t)floor(t[0]), i1 = (int64_t)floor(t[1]), i2 = (int64_t)floor(t[2]);
                if (i0 < 0 || i1 < 0 || i2 < 0 || i0 + 1 >= ob.m[0] || i1 + 1 >= ob.m[1] || i2 + 1 >= ob.m[2]) continue;
                const uint8_t *q = ob.v + i0 * sz + i1 * sy + i2;
                if (!q[0] || !q[1] || !q[sy] || !q[sy + 1] || !q[sz] || !q[sz + 1] || !q[sz + sy] || !q[sz + sy + 1]) continue;
                const double g0 = t[0] - (double)i0, g1 = t[1] - (double)i1, g2 = t[2] - (double)i2;
                const double v = (1 - g0) * ((1 - g1) * ((1 - g2) * q[0] + g2 * q[1]) + g1 * ((1 - g2) * q[sy] + g2 * q[sy + 1])) +
                                 g0 * ((1 - g1) * ((1 - g2) * q[sz] + g2 * q[sz + 1]) + g1 * ((1 - g2) * q[sz + sy] + g2 * q[sz + sy + 1]));
                const long r = lrint(v);
                out[x] = (uint8_t)(r < 1 ? 1 : r > 255 ? 255 : r);
            }
        }
    }
    free(L), free(row);
    w->src = 1, w->base = o->eq, w->h = h;
    if (!rc && vgpu_of(S)) {   /* the device makes the view: keep the resampled region */
        const size_t MM3 = (size_t)M * M * M;
        if (!(s->raw1 = malloc(MM3))) return -1;
        memcpy(s->raw1, rs, MM3);
        for (int k = 0; k < 3; k++) s->raw1_o[k] = ro[k], s->raw1_m[k] = M;
        return 0;
    }
    if (!rc) {
        const sbuf rb = {rs, {ro[0], ro[1], ro[2]}, {M, M, M}};
        rc = view_make(&rb, &o->eq, w, h);
    }
    return rc;
}
static int views_make(const ssld_src *S, const sbuf *b, const eq_filter *base, ssld_sample *s)
{
    for (int j = 0; j < s->nv; j++) {
        uint64_t h = s->seed * 0xa0761d6478bd642full ^ s->i * 0xe7037ed1a0b428dbull ^ (uint64_t)(j + 1) * 0x8ebc6af09c88c6e3ull;
        const uint64_t hj = rng(&h);
        if (s->pair && j == 1) { const int rc = pair_view(S, s, hj); if (rc) return rc; continue; }
        ssld_view *w = &s->v[j];
        w->src = 0, w->base = *base, w->h = hj;
        if (vgpu_of(S)) continue;   /* made on the device (ssl_views) */
        const int rc = view_make(b, base, w, hj);
        if (rc) return rc;
    }
    return 0;
}
/* the voxels of token t of view w's ref that are data (not 0) */
static int tok_nz(const ssld_view *w, int64_t t)
{
    const int T = w->n / SSLD_TOK, c[3] = {(int)(t / ((int64_t)T * T)), (int)(t / T % T), (int)(t % T)};
    int nz = 0;
    for (int z = 0; z < SSLD_TOK; z++)
        for (int y = 0; y < SSLD_TOK; y++) {
            const uint8_t *p = w->ref + ((size_t)(c[0] * SSLD_TOK + z) * (size_t)w->n + (size_t)(c[1] * SSLD_TOK + y)) * (size_t)w->n + (size_t)(c[2] * SSLD_TOK);
            for (int x = 0; x < SSLD_TOK; x++) nz += p[x] != 0;
        }
    return nz;
}
/* a scored token must have data in both views: at least half its voxels non-zero in each view's ref (the masked grey model scores the
   non-zero voxels of the same tokens, so a token iBOT scores always carries MGM's too). The plan's fill-table guess (tok_data) misses the
   mask's edges inside a half-filled cell and the parts of a pair's second global outside the other scan; this cuts them */
/* the same count from the region the view is cut from (views_gpu: no ref on the host). ref's zeros are the region's: its filter keeps 0 at 0
   and never makes a real voxel 0, and ref has no shift */
static int tok_nz_raw(const ssld_sample *s, const ssld_view *w, int64_t t)
{
    const int T = w->n / SSLD_TOK, *P = ssld_perm[w->perm], c[3] = {(int)(t / ((int64_t)T * T)), (int)(t / T % T), (int)(t % T)};
    const uint8_t *r = w->src ? s->raw1 : s->raw;
    const int64_t *ro = w->src ? s->raw1_o : s->raw_o, *rm = w->src ? s->raw1_m : s->raw_m;
    if (!r) return 0;
    int nz = 0;
    for (int z = 0; z < SSLD_TOK; z++)
        for (int y = 0; y < SSLD_TOK; y++)
            for (int x = 0; x < SSLD_TOK; x++) {
                const int i[3] = {c[0] * SSLD_TOK + z, c[1] * SSLD_TOK + y, c[2] * SSLD_TOK + x};
                int64_t v[3];
                for (int a = 0; a < 3; a++) v[P[a]] = w->o[P[a]] + (w->flip >> a & 1 ? w->n - 1 - i[a] : i[a]) - ro[P[a]];
                if (v[0] < 0 || v[1] < 0 || v[2] < 0 || v[0] >= rm[0] || v[1] >= rm[1] || v[2] >= rm[2]) continue;
                nz += r[(v[0] * rm[1] + v[1]) * rm[2] + v[2]] != 0;
            }
    return nz;
}
int ssld_tok_real(const ssld_sample *s, int j, int64_t t)
{
    const ssld_view *w = &s->v[j];
    return w->ref ? tok_nz(w, t) : tok_nz_raw(s, w, t);
}
static void score_data(ssld_sample *s)
{
    for (int a = 0; a < 2; a++) {
        const ssld_view *x = &s->v[a], *y = &s->v[1 - a];
        const int host = x->ref && y->ref, dev = !host && s->raw;
        if ((!host && !dev) || !s->score[a]) continue;
        const int T = x->n / SSLD_TOK, H = SSLD_TOK * SSLD_TOK * SSLD_TOK / 2;
        int n = 0;
        for (int64_t t = 0; t < (int64_t)T * T * T; t++) {
            if (!s->score[a][t]) continue;
            const int nx = host ? tok_nz(x, t) : tok_nz_raw(s, x, t), ny = host ? tok_nz(y, s->map[a][t]) : tok_nz_raw(s, y, s->map[a][t]);
            if (nx < H || ny < H) s->score[a][t] = 0, s->cut_data++;
            else n++;
        }
        s->nscore[a] = n;
    }
}
/* a crop the net can pool: one live voxel (not 0) is enough, since the net skips a level-5 cell only when every voxel is 0 and a token pooled
   over no cell is fix1's tok_empty. Offsets are drawn by live voxels, so this fails only for a box with none (ssld_draw places it again).
   views_gpu: no view on the host; the crop's voxels in the region it is cut from (raw, or a pair's raw1) are the view's zeros */
static int view_live(const ssld_sample *s, const ssld_view *w)
{
    const uint8_t *p = w->ref ? w->ref : w->ct;
    if (p) {
        const size_t V = (size_t)w->n * w->n * w->n;
        for (size_t k = 0; k < V; k++) if (p[k]) return 1;
        return 0;
    }
    const uint8_t *r = w->src ? s->raw1 : s->raw;
    const int64_t *ro = w->src ? s->raw1_o : s->raw_o, *rm = w->src ? s->raw1_m : s->raw_m;
    if (!r) return 1;
    for (int64_t z = 0; z < w->n; z++) {
        const int64_t a = w->o[0] + z - ro[0];
        if (a < 0 || a >= rm[0]) continue;
        for (int64_t y = 0; y < w->n; y++) {
            const int64_t b = w->o[1] + y - ro[1];
            if (b < 0 || b >= rm[1]) continue;
            const uint8_t *q = r + ((size_t)a * (size_t)rm[1] + (size_t)b) * (size_t)rm[2];
            for (int64_t x = 0; x < w->n; x++) {
                const int64_t c = w->o[2] + x - ro[2];
                if (c >= 0 && c < rm[2] && q[c]) return 1;
            }
        }
    }
    return 0;
}
/* what ssld_load reads for a draw: the box and SSLD_PAD of context, cut to the volume and to its z limit. A pair cuts only global 0 from the
   box's volume (global 1 is the other scan's, and a pair has no locals), so it reads that view and its context, not the whole box */
static void read_range(const svol *v, const ssld_sample *s, int64_t lo[3], int64_t n[3])
{
    /* a draw wholly below the reserved limit reads its context only up to it (ALLOW: zlim passes rlim): the padding alone never reads, or marks
       the run for, reserved voxels (rev-data 7); past the read the views see 0, as at the volume's end */
    const int64_t end = s->pair ? s->v[0].o[0] + s->v[0].n : s->src.box[1];
    const int64_t lim[3] = {end <= v->rlim && v->rlim < v->zlim ? v->rlim : v->zlim, v->S[1], v->S[2]};
    for (int a = 0; a < 3; a++) {
        lo[a] = (s->pair ? s->v[0].o[a] : s->src.box[2 * a]) - SSLD_PAD;
        int64_t hi = (s->pair ? s->v[0].o[a] + s->v[0].n : s->src.box[2 * a + 1]) + SSLD_PAD;
        if (lo[a] < 0) lo[a] = 0;
        if (hi > lim[a]) hi = lim[a];
        n[a] = hi - lo[a];
    }
}
int ssld_load(const ssld_src *S, ssld_sample *s)
{
    const svol *v = &S->v[s->vol];
    sbuf b = {};
    char why[240];
    read_range(v, s, b.o, b.m);
    if (s->src.box[1] > v->zlim) snprintf(why, sizeof why, "z %ld..%ld at level %d passes the volume's limit %ld", (long)s->src.box[0], (long)s->src.box[1], v->level, (long)v->zlim);
    if (b.m[0] <= 0 || s->src.box[1] > v->zlim || guard(S->o.held, s->src.ct, s->src.level, v->S, s->src.box[0], s->src.box[1], why, sizeof why) ||
        guard(S->o.held, v->path, v->level, v->S, b.o[0], b.o[0] + b.m[0], why, sizeof why)) {
        if (!quiet_refusal) fprintf(stderr, "ssl: draw %llu refused: %s\n", (unsigned long long)s->i, b.m[0] <= 0 ? "empty box" : why);
        return -2;
    }
    const size_t BN = (size_t)b.m[0] * (size_t)b.m[1] * (size_t)b.m[2];
    b.v = vgpu_of(S) ? malloc(BN) : scratch(SCR_BOX, BN);   /* views_gpu: the sample keeps it (raw) for the device */
    if (!b.v || !v->z) { if (vgpu_of(S)) free(b.v); return -1; }
    if (b.o[0] + b.m[0] > v->rlim) {   /* only under ALLOW (zlim > rlim): the draw saw what REFUSE keeps out */
        snprintf(why, sizeof why, "draw %llu reads z %ld..%ld of %s at level %d, past the reserved limit %ld", (unsigned long long)s->i, (long)b.o[0],
                 (long)(b.o[0] + b.m[0]), v->path, v->level, (long)v->rlim);
        data_saw_mark(why);
    }
    int rc = norm_read(v->z, v->path, v->level, b.o, b.m, b.v);
    if (!rc && !s->pair) {   /* the views again, placed by the voxels read (the box and every draw before the views are the same: one stream) */
        const uint64_t i = s->i;
        const int k = s->replaced;
        ssld_free(s);
        rc = plan_k(S, i, k, b.v, b.o, b.m, s);
    }
    if (vgpu_of(S)) {   /* the region goes with the sample (made on the device by ssl_views), after the plan that frees the sample */
        s->raw = b.v;
        for (int a = 0; a < 3; a++) s->raw_o[a] = b.o[a], s->raw_m[a] = b.m[a];
    }
    if (!rc) rc = views_make(S, &b, &v->eq, s);
    if (!rc) score_data(s);
    for (int j = 0; j < s->nv && !rc; j++) if (!view_live(s, &s->v[j])) rc = SSLD_EMPTY;   /* only when the whole box is empty */
    static atomic_uint_fast64_t gens;
    s->gen = atomic_fetch_add(&gens, 1) + 1;
    return rc;
}
int ssld_draw_k(const ssld_src *S, uint64_t i, int k, ssld_sample *s)
{
    const int rc = plan_k(S, i, k, nullptr, nullptr, nullptr, s);
    return rc ? rc : ssld_load(S, s);
}
int ssld_draw(const ssld_src *S, uint64_t i, ssld_sample *s)
{
    int rc = SSLD_EMPTY;
    for (int k = 0; k <= SSLD_REPLACE && rc == SSLD_EMPTY; k++) {
        if (k) ssld_free(s);
        rc = ssld_draw_k(S, i, k, s);
    }
    return rc;
}
static int vgpu_of(const struct ssld_src *S) { return S && S->o.views_gpu && !host_views; }
int ssld_draw_views(const ssld_src *S, uint64_t i, ssld_sample *s)
{
    host_views = 1;
    const int rc = ssld_draw(S, i, s);
    host_views = 0;
    return rc;
}

/* ---- loader: draws in order, made ahead by threads ---- */
struct ssld_loader {
    const ssld_src *S;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    pthread_t *th;
    int nth, cap, stop;
    uint64_t head, next;
    ssld_sample *slot;
    int *rc;
    char *ready;
    double wait;
};
static void *lworker(void *a)
{
    ssld_loader *l = a;
    for (;;) {
        pthread_mutex_lock(&l->mu);
        while (!l->stop && l->next >= l->head + (uint64_t)l->cap) pthread_cond_wait(&l->cv, &l->mu);
        if (l->stop) { pthread_mutex_unlock(&l->mu); return nullptr; }
        const uint64_t i = l->next++;
        pthread_mutex_unlock(&l->mu);
        ssld_sample s;
        const int rc = ssld_draw(l->S, i, &s);
        pthread_mutex_lock(&l->mu);
        l->slot[i % (uint64_t)l->cap] = s, l->rc[i % (uint64_t)l->cap] = rc, l->ready[i % (uint64_t)l->cap] = 1;
        pthread_cond_broadcast(&l->cv);
        pthread_mutex_unlock(&l->mu);
    }
}
ssld_loader *ssld_loader_open(const ssld_src *S, uint64_t first, int threads, int cap)
{
    ssld_loader *l = calloc(1, sizeof *l);
    l->S = S, l->cap = cap < threads ? threads : cap, l->nth = threads, l->head = l->next = first;
    pthread_mutex_init(&l->mu, nullptr);
    pthread_cond_init(&l->cv, nullptr);
    l->slot = calloc((size_t)l->cap, sizeof *l->slot), l->rc = calloc((size_t)l->cap, sizeof *l->rc), l->ready = calloc((size_t)l->cap, 1);
    l->th = calloc((size_t)threads, sizeof *l->th);
    for (int i = 0; i < threads; i++) ultra_spawn(&l->th[i], lworker, l, "ssl loader");
    return l;
}
int ssld_loader_next(ssld_loader *l, ssld_sample *s)
{
    const double t0 = now();
    pthread_mutex_lock(&l->mu);
    const uint64_t k = l->head % (uint64_t)l->cap;
    while (!l->ready[k]) pthread_cond_wait(&l->cv, &l->mu);
    *s = l->slot[k];
    const int rc = l->rc[k];
    l->ready[k] = 0, l->head++;
    pthread_cond_broadcast(&l->cv);
    pthread_mutex_unlock(&l->mu);
    l->wait += now() - t0;
    return rc;
}
double ssld_loader_wait(const ssld_loader *l) { return l->wait; }
void ssld_loader_close(ssld_loader *l)
{
    pthread_mutex_lock(&l->mu);
    l->stop = 1;
    pthread_cond_broadcast(&l->cv);
    pthread_mutex_unlock(&l->mu);
    for (int i = 0; i < l->nth; i++) pthread_join(l->th[i], nullptr);
    for (int i = 0; i < l->cap; i++) if (l->ready[i]) ssld_free(&l->slot[i]);
    free(l->th), free(l->slot), free(l->rc), free(l->ready), free(l);
}

/* ---- ultra ssl ---- */
static int ssld_main(int argc, char **argv)
{
    ssld_opt o = {.roots = "/vesuvius/ufsm/v2/ct,/vesuvius/nas/volcomp", .norm_dir = "/vesuvius/ultra/norm", .seed = 1};
    const char *manifest = nullptr;
    int list = 0, bench = 0, threads = 4, plan = 0, cap = 0, verify = 0, vgpu = 0, global = 0;
    uint64_t first = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--list")) { list = 1; continue; }
        if (i + 1 >= argc) { fprintf(stderr, "ssl: %s needs a value\n", argv[i]); return 1; }
        if (!strcmp(argv[i], "--roots")) o.roots = argv[++i];
        else if (!strcmp(argv[i], "--index")) o.index = argv[++i];
        else if (!strcmp(argv[i], "--norm")) o.norm_dir = argv[++i];
        else if (!strcmp(argv[i], "--eq")) o.eq_json = argv[++i];
        else if (!strcmp(argv[i], "--exclude")) o.exclude = argv[++i];
        else if (!strcmp(argv[i], "--corpus-root")) o.corpus_root = argv[++i];
        else if (!strcmp(argv[i], "--held")) o.held = argv[++i];
        else if (!strcmp(argv[i], "--seed")) o.seed = strtoull(argv[++i], nullptr, 10);
        else if (!strcmp(argv[i], "--long-every")) o.long_every = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--pair-every")) o.pair_every = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--xforms")) o.xforms = argv[++i];
        else if (!strcmp(argv[i], "--pair-mask")) o.pair_mask = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--views") && i + 1 < argc && (!strcmp(argv[i + 1], "cpu") || !strcmp(argv[i + 1], "gpu"))) o.views_gpu = argv[++i][0] == 'g';
        else if (!strcmp(argv[i], "--gpu")) vgpu = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--global")) global = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bench")) bench = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--plan")) plan = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--first")) first = strtoull(argv[++i], nullptr, 10);
        else if (!strcmp(argv[i], "--threads")) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cap")) cap = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--verify")) verify = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--manifest")) manifest = argv[++i];
        else { fprintf(stderr, "ssl: unknown option %s\n", argv[i]); return 1; }
    }
    if (!list && bench <= 0 && plan <= 0 && verify <= 0) {
        fprintf(stderr, "ssl [--roots DIR,DIR] [--index FILE] [--norm DIR] [--eq eq.json] [--exclude SUBSTR,SUBSTR] [--corpus-root DIR] [--seed N] [--long-every K]\n"
                        "    [--pair-every K [--xforms DIR] [--pair-mask 0|1]]   every K-th draw a registered pair (two scans of one place)\n"
                        "    [--global G]                the globals' side (cfg ssl_global; box, locals, edge and masks in proportion)\n"
                        "    --list                      the volumes found, their level, non-mask non-reserved voxels and draw probability (and the pairs)\n"
                        "    --plan N                    N draws without reading voxels: volumes drawn, masked and scored tokens\n"
                        "    --bench N [--threads T] [--cap C] [--first I] [--manifest FILE] [--views cpu|gpu [--gpu G]]   N draws through the loader: draws per second\n"
                        "    --verify K                  each local copy against its root: K random 128^3 boxes of the level and level 5, byte for byte\n");
        return 1;
    }
    if (threads < 1 || threads > 8) { fprintf(stderr, "ssl: --threads 1..8\n"); return 1; }
    ssld_scale(&o, global);   /* cfg ssl_global's draw (0: the standard 224) */
    ssld_src *S = ssld_open(&o);
    if (!S) return 1;
    if (list) {
        double tot = 0;
        printf("| volume | level | um | z size | z limit | non-mask voxels | draw share | noise | eq |\n|---|---|---|---|---|---|---|---|---|\n");
        for (int k = 0; k < S->nv; k++) {
            const svol *v = &S->v[k];
            const char *b = strrchr(v->path, '/');
            printf("| %s/%.*s | %d | %.3f | %ld | %ld | %.4g | %.4f | %.3f%s | %s |\n", v->scroll, 15 + (int)strcspn(b + 16, "-"), b + 1, v->level, v->um, (long)v->S[0], (long)v->zlim, v->tot, v->p, v->noise,
                   v->has_norm ? "" : " (median)", v->has_eq ? "yes" : "-");
            tot += v->tot;
        }
        printf("%d volumes, %.4g non-mask non-reserved voxels\n", S->nv, tot);
        if (S->npr) printf("\n| pair record | moving | fixed | weight (voxels) | draw share |\n|---|---|---|---|---|\n");
        for (int k = 0; k < S->npr; k++) {
            const spair *p = &S->pr[k];
            printf("| %s/%s | %s %d | %s %d | %.4g | %.4f |\n", S->v[p->mov].scroll, strrchr(p->dir, '/') + 1, S->v[p->mov].id, S->v[p->mov].level, S->v[p->fix].id,
                   S->v[p->fix].level, p->w, p->p);
        }
        if (S->npr) printf("%d registered pairs\n", S->npr);
    }
    if (plan > 0) {
        double sc = 0, mk = 0, nm = 0, psc = 0;
        int *cnt = calloc((size_t)S->nv, sizeof *cnt), *pcnt = calloc((size_t)S->npr + 1, sizeof *pcnt), np = 0, nfail = 0;
        for (int i = 0; i < plan; i++) {
            ssld_sample s;
            if (ssld_plan(S, first + (uint64_t)i, &s)) { nfail++, ssld_free(&s); continue; }
            cnt[s.vol]++;
            if (s.pair) np++, pcnt[s.rec]++, psc += s.nscore[0] + s.nscore[1];
            for (int a = 0; a < 2; a++) sc += s.nscore[a], mk += s.v[a].nmask, nm += s.v[a].masked;
            ssld_free(&s);
        }
        for (int k = 0; k < S->nv; k++) printf("%s\t%d\t%.4f\t%.4f\n", S->v[k].path, cnt[k], (double)cnt[k] / plan, S->v[k].p);
        for (int k = 0; k < S->npr; k++) printf("pair %s\t%d\t%.4f\t%.4f\n", S->pr[k].dir, pcnt[k], np ? (double)pcnt[k] / np : 0, S->pr[k].p);
        printf("%d draws: %.3f of the globals masked, %.0f masked tokens per masked global, %.1f scored tokens per draw; %d pairs, %.1f scored tokens per pair; "
               "%d plans failed\n", plan, nm / (2.0 * plan), nm > 0 ? mk / nm : 0, sc / plan, np, np ? psc / np : 0, nfail);
        free(cnt), free(pcnt);
    }
    if (verify > 0) {   /* each local copy against its root: `verify` random 128^3 boxes of the level below the z limit, and the whole level 5 below it */
        int nbad = 0, nloc = 0;
        double cmp = 0, nzv = 0;
        for (int k = 0; k < S->nv; k++) {
            const svol *v = &S->v[k];
            if (!v->rd[0]) continue;
            nloc++;
            int vb = 0;
            for (int lev = 0; lev < 2; lev++) {
                const int L = lev ? 5 : v->level;
                char a[420], b[420];
                snprintf(a, sizeof a, "%s/%d", v->rd, L), snprintf(b, sizeof b, "%s/%d", v->path, L);
                zarr *za = zarr_open(a, nullptr, 0), *zb = zarr_open(b, nullptr, 0);
                if (!za || !zb) { vb++; if (za) zarr_close(za); if (zb) zarr_close(zb); continue; }
                const int64_t *SA = zarr_shape(za), zl = lev ? (v->zlim << v->level) >> 5 : v->zlim;
                uint64_t rs = 0x5eed ^ (uint64_t)k;
                for (int q = 0; q < (lev ? 1 : verify); q++) {
                    int64_t lo[3], n[3];
                    for (int x = 0; x < 3; x++) {
                        const int64_t hi = x ? SA[x] : (zl < SA[0] ? zl : SA[0]);
                        n[x] = lev ? hi : (hi < 128 ? hi : 128);
                        lo[x] = lev || hi <= 128 ? 0 : 128 * (int64_t)(rng(&rs) % (uint64_t)(hi / 128));
                        if (lo[x] + n[x] > hi) lo[x] = hi - n[x];
                    }
                    const size_t V = (size_t)n[0] * (size_t)n[1] * (size_t)n[2];
                    uint8_t *ba = malloc(V), *bb = malloc(V);
                    const int e = !ba || !bb || zarr_read(za, lo, n, ba) || zarr_read(zb, lo, n, bb) || memcmp(ba, bb, V);
                    vb += e;
                    if (!e) { cmp += (double)V; for (size_t t = 0; t < V; t++) nzv += ba[t] != 0; }
                    free(ba), free(bb);
                }
                zarr_close(za), zarr_close(zb);
            }
            nbad += vb != 0;
            printf("verify\t%s\t%s\n", v->rd, vb ? "DIFFERS" : "ok");
        }
        printf("%d local copies, %d differ from their roots (%d boxes of 128^3 of the level each, and level 5 below the limit; %.3g voxels compared, %.3g "
               "not 0)\n", nloc, nbad, verify, cmp, nzv);
        ssld_close(S);
        return nbad != 0;
    }
    if (bench > 0) {
        FILE *mf = manifest ? fopen(manifest, "w") : nullptr;
        if (mf) {
            char head[1200];
            ssld_manifest_head(S, head, sizeof head), fprintf(mf, "%s\n", head);
            for (int k = 0; k < S->npr; k++) ssld_manifest_pair(S, k, head, sizeof head), fprintf(mf, "%s\n", head);
        }
        /* --views gpu: the loader reads and plans, and every view is made on device vgpu (into a scratch view, not downloaded) */
        sviews *sv = o.views_gpu ? sviews_open(vgpu) : nullptr;
        if (o.views_gpu && !sv) { fprintf(stderr, "ssl: --views gpu needs a device (--gpu %d)\n", vgpu); ssld_close(S); return 1; }
        ssld_loader *l = ssld_loader_open(S, first, threads, cap > 0 ? cap : threads + 2);
        const double t0 = now();
        double vox = 0, first_t = 0, tdev = 0;
        int bad = 0, crops = 0, empty = 0, placed = 0;
        double lmin = 0, lsum = 0;
        long lq = 0, ln = 0;
        for (int i = 0; i < bench; i++) {
            ssld_sample s;
            char line[700];
            bad += ssld_loader_next(l, &s) != 0;
            if (!i) first_t = now() - t0;
            ssld_manifest(&s, line, sizeof line);
            if (mf) fprintf(mf, "%s\n", line);
            for (int j = 0; j < s.nv; j++) vox += (double)s.v[j].n * s.v[j].n * s.v[j].n, crops++;
            for (int j = 0; j < s.nv; j++) {   /* each crop's live share: from ct on the host path (views_gpu: view_live checks the region) */
                empty += !view_live(&s, &s.v[j]);
                if (!s.v[j].ct) continue;
                const size_t Vj = (size_t)s.v[j].n * s.v[j].n * s.v[j].n;
                size_t lv = 0;
                for (size_t q = 0; q < Vj; q++) lv += s.v[j].ct[q] != 0;
                const double sh = (double)lv / (double)Vj;
                lsum += sh, lq += sh < 0.25, ln++;
            }
            lmin += s.live_min;
            placed += s.replaced > 0;
            if (sv) {
                const double td = now();
                for (int j = 0; j < s.nv; j++) bad += sviews_host(sv, &s, j, nullptr, nullptr, nullptr) != 0;
                sviews_sync();
                tdev += now() - td;
            }
            ssld_free(&s);
        }
        const double dt = now() - t0;
        printf("%d draws (%d crops, %.3g voxels) on %d threads in %.1f s: %.2f draws / s, %.2f s per draw, first after %.1f s; %d failed; %d crops without a live "
               "voxel, %d draws placed again, mean smallest crop live share %.3f", bench, crops, vox, threads, dt, bench / dt, dt / bench, first_t, bad, empty, placed,
               lmin / bench);
        if (ln) printf("; crops live %.3f on average, %.3f of them under a quarter", lsum / ln, (double)lq / ln);
        if (sv) printf("; views on device %d: %.1f ms per draw (upload and kernels, synchronised)", vgpu, 1e3 * tdev / bench);
        printf("\n");
        sviews_close(sv);
        ssld_loader_close(l);
        if (mf) fclose(mf);
    }
    ssld_close(S);
    return 0;
}
ULTRA_CMD(ssl, ssld_main, "unlabelled two-view loader (docs/SSL.md): ssl --list | --plan N | --bench N [--threads T] [--held LIST]");

/* ---------------------------------------------------------------- tests ---------------------------------------------------------------- */

/* a corpus without stores: every cell of every volume non-mask */
typedef struct { const char *path; int level; int64_t S[3]; } fvol;
static ssld_src *src_fake(const fvol *f, int n, const ssld_opt *o)
{
    ssld_src *S = calloc(1, sizeof *S);
    shapes(S, o);
    S->nv = n, S->v = calloc((size_t)n, sizeof *S->v);
    for (int k = 0; k < n; k++) {
        svol *v = &S->v[k];
        snprintf(v->path, sizeof v->path, "%s", f[k].path), snprintf(v->scroll, sizeof v->scroll, "s%d", k), snprintf(v->id, sizeof v->id, "%d", k);
        v->level = f[k].level, v->um = 9, memcpy(v->S, f[k].S, sizeof v->S);
        v->rlim = z_limit(o->held, v->path, v->level, v->S), v->zlim = z_use(o->held, v->path, v->rlim, v->S);
        v->noise = MED_NOISE, v->lev[0] = MED_AIR, v->lev[1] = MED_PAP, v->eq = EQ_IDENTITY, v->blur = MED_BLUR;
        for (int a = 0; a < 3; a++) v->cn[a] = (v->S[a] + SSLD_CELL - 1) / SSLD_CELL;
        v->fill = calloc((size_t)(v->cn[0] * v->cn[1] * v->cn[2]), 1);
        memset(v->fill, 255, (size_t)(v->zlim / SSLD_CELL * v->cn[1] * v->cn[2]));
    }
    if (src_finish(S)) { ssld_close(S); return nullptr; }
    return S;
}
static void view_coord(const ssld_view *w, const int i[3], int64_t c[3])   /* the volume voxel an output voxel shows */
{
    for (int a = 0; a < 3; a++) c[ssld_perm[w->perm][a]] = w->o[ssld_perm[w->perm][a]] + (w->flip >> a & 1 ? w->n - 1 - i[a] : i[a]);
}

/* The cell map against the voxels: a box whose every voxel carries a hash of its own position; view A in each of the 48 symmetries against a
   randomly placed and turned view B, and the reverse. Mapped tokens must hold the same set of voxel values (their sums of value and of value
   squared agree), map B -> A must invert map A -> B, and the mapped tokens must be exactly the tokens of A that lie inside B. */
static uint8_t pos_val(int64_t z, int64_t y, int64_t x)
{
    uint64_t h = (uint64_t)z * 0x9e3779b97f4a7c15ull ^ (uint64_t)y * 0xd6e8feb86659fd93ull ^ (uint64_t)x * 0xa0761d6478bd642full;
    return (uint8_t)(1 + rng(&h) % 255);
}
static void tok_sums(const ssld_view *w, int32_t t, int64_t *s1, int64_t *s2)
{
    const int T = w->n / SSLD_TOK, c[3] = {t / (T * T), t / T % T, t % T};
    *s1 = *s2 = 0;
    for (int z = 0; z < SSLD_TOK; z++)
        for (int y = 0; y < SSLD_TOK; y++)
            for (int x = 0; x < SSLD_TOK; x++) {
                const int v = w->tch[((size_t)(c[0] * SSLD_TOK + z) * (size_t)w->n + (size_t)(c[1] * SSLD_TOK + y)) * (size_t)w->n + (size_t)(c[2] * SSLD_TOK + x)];
                *s1 += v, *s2 += v * v;
            }
}
int test_ssld_cellmap(void)
{
    enum { BX = 160, N = 96, T = N / SSLD_TOK };
    sbuf b = {.o = {1000, 2000, 3000}, .m = {BX, BX, BX}};
    b.v = malloc((size_t)BX * BX * BX);
    for (int z = 0; z < BX; z++)
        for (int y = 0; y < BX; y++)
            for (int x = 0; x < BX; x++) b.v[((size_t)z * BX + y) * BX + x] = pos_val(b.o[0] + z, b.o[1] + y, b.o[2] + x);
    uint64_t r = 7;
    int bad = 0;
    int64_t mapped = 0, whole = 0;
    const eq_filter id = EQ_IDENTITY;
    for (int k = 0; k < 96 && !bad; k++) {
        ssld_sample s = {.nv = 2, .ng = 2};
        for (int j = 0; j < 2; j++) {
            ssld_view *w = &s.v[j];
            *w = (ssld_view){.n = N, .global = 1, .look = id, .perm = (int)(rng(&r) % 6), .flip = (int)(rng(&r) % 8)};
            for (int a = 0; a < 3; a++) w->o[a] = b.o[a] + SSLD_TOK * (int64_t)(rng(&r) % ((BX - N) / SSLD_TOK + 1));
            w->mask = calloc(T * T * T, 1);
        }
        s.v[k / 48].perm = k % 48 / 8, s.v[k / 48].flip = k % 8;   /* all 48 for A, then all 48 for B */
        if (views_make(nullptr, &b, &id, &s)) return 1;
        int32_t *ab = malloc(sizeof(int32_t) * T * T * T), *ba = malloc(sizeof(int32_t) * T * T * T);
        ssld_cellmap(&s.v[0], &s.v[1], ab), ssld_cellmap(&s.v[1], &s.v[0], ba);
        int64_t n = 1, got = 0;
        for (int a = 0; a < 3; a++) {
            const int64_t d = s.v[0].o[a] - s.v[1].o[a];
            n *= (N - (d < 0 ? -d : d)) / SSLD_TOK;
        }
        for (int32_t t = 0; t < T * T * T; t++) {
            if (ab[t] < 0) continue;
            int64_t a1, a2, b1, b2;
            tok_sums(&s.v[0], t, &a1, &a2), tok_sums(&s.v[1], ab[t], &b1, &b2);
            got++;
            if (ab[t] >= T * T * T || ba[ab[t]] != t || a1 != b1 || a2 != b2) bad++;
        }
        for (int32_t t = 0; t < T * T * T; t++) bad += ba[t] >= 0 && ab[ba[t]] != t;
        if (got != n) bad++;
        /* the views themselves: every voxel is the box voxel view_coord names */
        for (int q = 0; q < 2000; q++) {
            const int j = q & 1, i[3] = {(int)(rng(&r) % N), (int)(rng(&r) % N), (int)(rng(&r) % N)};
            int64_t c[3];
            view_coord(&s.v[j], i, c);
            bad += s.v[j].tch[((size_t)i[0] * N + i[1]) * N + i[2]] != pos_val(c[0], c[1], c[2]) || s.v[j].ref[((size_t)i[0] * N + i[1]) * N + i[2]] != pos_val(c[0], c[1], c[2]);
        }
        mapped += got, whole += T * T * T;
        if (bad) fprintf(stderr, "FAIL ssld_cellmap: pair %d (perm %d flip %d against perm %d flip %d): %d errors, %ld mapped of %ld expected\n", k, s.v[0].perm, s.v[0].flip, s.v[1].perm,
                         s.v[1].flip, bad, (long)got, (long)n);
        free(ab), free(ba);
        ssld_free(&s);
    }
    free(b.v);
    printf("ssld_cellmap: 96 pairs (each of the 48 symmetries on either side), %ld of %ld tokens mapped, round trip and voxel content agree\n", (long)mapped, (long)whole);
    return bad != 0 || mapped == 0;
}
ULTRA_TEST(ssld_cellmap);

/* the reserved table (docs/DATA.md 1), written out again here: scroll, volume id, level-0 shape, first reserved level-0 z */
static const struct { const char *scroll, *id; int64_t S[3], res; double um; } RES[14] = {
    {"PHerc0125", "20250821151825", {20840, 8387, 8387}, 13894, 9.362}, {"PHerc0191", "20250821151635", {18977, 8387, 8387}, 12652, 9.362},
    {"PHerc0211", "20250821151803", {19416, 7948, 7948}, 12944, 9.362}, {"PHerc0257", "20250821151750", {18872, 8388, 8388}, 12582, 9.362},
    {"PHerc0358", "20250821151737", {14744, 7783, 7783}, 9830, 9.362},  {"PHerc0813", "20250821151723", {16993, 7947, 7947}, 11329, 9.362},
    {"PHerc0826", "20250821151701", {16920, 8169, 8169}, 11280, 9.362}, {"PHerc1203", "20250820131727", {18977, 6844, 6844}, 12652, 9.362},
    {"PHerc1545", "20250821151648", {20961, 7506, 7506}, 13974, 9.362}, {"PHerc0268", "20251110183117", {14833, 12145, 12145}, 9889, 8.64},
    {"PHerc0800", "20250521135224", {24298, 9867, 9867}, 16199, 8.64},  {"PHerc1218", "20250521120456", {23247, 7593, 7593}, 15498, 8.64},
    {"PHerc1447", "20250521151220", {24297, 8343, 8343}, 16198, 8.64},  {"PHerc1203", "20260319130212", {15137, 26493, 26493}, 10092, 2.403},
};
/* No draw reaches a reserved z: 14 store-less volumes with the published shapes (the 2.403 um scan of PHerc1203 at level 2), standard and 512^3
   draws. Checked per draw against the table above, in level-0 planes: the source box, every view, and the range ssld_load would read (box + context).
   A draw moved into the reserved range is refused by ssld_load before anything is opened. */
int test_ssld_reserved(void)
{
    char path[14][384];
    fvol f[14];
    for (int k = 0; k < 14; k++) {
        const int L = RES[k].um < 5 ? 2 : 0;
        snprintf(path[k], sizeof path[k], "/nowhere/%s/volumes/%s-%.3fum-masked.zarr", RES[k].scroll, RES[k].id, RES[k].um);
        f[k] = (fvol){path[k], L, {RES[k].S[0] >> L, RES[k].S[1] >> L, RES[k].S[2] >> L}};
    }
    ssld_opt o = {.seed = 3, .long_every = 4};
    ssld_src *S = src_fake(f, 14, &o);
    if (!S) return 1;
    int bad = 0, near[14] = {}, cnt[14] = {};
    int64_t top[14] = {};
    for (int k = 0; k < 14; k++)
        if (S->v[k].zlim << S->v[k].level > RES[k].res || (S->v[k].zlim + 1) << S->v[k].level <= RES[k].res) bad++, fprintf(stderr, "FAIL ssld_reserved: %s limit %ld at level %d, reserved from %ld\n", path[k], (long)S->v[k].zlim, S->v[k].level, (long)RES[k].res);
    enum { ND = 60000 };
    for (uint64_t i = 0; i < ND && !bad; i++) {
        ssld_sample s;
        ssld_plan(S, i, &s);
        const int k = s.vol, L = S->v[k].level;
        int64_t lo[3], n[3], hi = s.src.box[1];
        read_range(&S->v[k], &s, lo, n);
        if (lo[0] + n[0] > hi) hi = lo[0] + n[0];
        for (int j = 0; j < s.nv; j++) {
            if (s.v[j].o[0] + s.v[j].n > hi) hi = s.v[j].o[0] + s.v[j].n;
            for (int a = 0; a < 3; a++) bad += s.v[j].o[a] < s.src.box[2 * a] || s.v[j].o[a] + s.v[j].n > s.src.box[2 * a + 1];
        }
        char why[200];
        const double box[6] = {(double)(s.src.box[0] << L), (double)(s.src.box[1] << L), (double)(s.src.box[2] << L), (double)(s.src.box[3] << L), (double)(s.src.box[4] << L), (double)(s.src.box[5] << L)};
        if (hi << L > RES[k].res || strcmp(s.src.ct, path[k]) || s.src.level != L || s.src.tgt[0] || s.src.tgt_level != L || s.src.kind != WK_NONE || data_guard(s.src.ct, box, why, sizeof why) || s.src.box[0] < 0) {
            bad++;
            fprintf(stderr, "FAIL ssld_reserved: draw %lu of %s reaches level-0 z %ld, reserved from %ld\n", (unsigned long)i, path[k], (long)(hi << L), (long)RES[k].res);
        }
        cnt[k]++, near[k] += RES[k].res - (hi << L) < (64 << L);
        if (hi << L > top[k]) top[k] = hi << L;
        if (i < 14) {   /* the same draw pushed past the limit: refused */
            const int64_t d = (RES[k].res >> L) + 1 - s.src.box[1];
            s.src.box[0] += d, s.src.box[1] += d;
            quiet_refusal = 1;
            const int rc = ssld_load(S, &s);
            quiet_refusal = 0;
            if (rc != -2) bad++, fprintf(stderr, "FAIL ssld_reserved: a box ending at z %ld of %s was not refused (%d)\n", (long)s.src.box[1], path[k], rc);
        }
        ssld_free(&s);
    }
    int nnear = 0, minc = ND;
    for (int k = 0; k < 14; k++) nnear += near[k], minc = cnt[k] < minc ? cnt[k] : minc;
    printf("ssld_reserved: %d draws over 14 reserved volumes (at least %d each), %d end within 64 voxels of the limit, none past it:", ND, minc, nnear);
    for (int k = 0; k < 14; k++) printf(" %ld/%ld", (long)top[k], (long)RES[k].res);
    printf("\n");
    for (int k = 0; k < 14; k++) bad += !near[k];   /* the limit is reached from below in every volume, so the test has teeth */
    ssld_close(S);
    return bad != 0;
}
ULTRA_TEST(ssld_reserved);

/* The held-out list: the names it must and must not match; a corpus holding the held-out volumes never draws them, and a draw moved into one is
   refused by ssld_load. (test_ssl_draw checks that the corpus scan leaves them out.) */
int test_ssld_held(void)
{
    static const char *yes[] = {
        "/vesuvius/nas/volcomp/PHercParis4/volumes/20260323153942-2.400um-masked.zarr", "/x/PHercParis4/20260323153942-2.400um-masked.zarr",
        "PHercParis4/volumes/20260323153942-2.400um-masked.zarr/2", "/vesuvius/nas/volcomp/PHerc0841/volumes/20250821151531-9.366um-masked.zarr",
        "/x/PHerc0841/20260319124803-2.403um-masked.zarr", "https://example.org/data/PHerc0841/volumes/any.zarr", "PHerc0841/a.zarr",
        "/vesuvius/nas/volcomp/PHercParis4/volumes/20260608103018-1.129um-masked.zarr",
        /* the 78 keV scan with the ink-probe boxes, under each name it is stored by */
        "/vesuvius/nas/volcomp/PHercParis4/volumes/20260411134726-2.400um-masked.zarr",
        "/vesuvius/ufsm/v2/ct/PHercParis4/20260411134726-2.400um-0.2m-78keV-masked.zarr", "/data/ultra-corpus/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2",
    };
    static const char *no[] = {
        "/x/PHercParis3/volumes/20260608103018-1.129um-masked.zarr", "/x/PHercParis40/volumes/20260411134726-2.400um-masked.zarr",
        "/x/PHerc08410/volumes/20250821151531-9.366um-masked.zarr", "/x/PHerc0814/volumes/20250804134230-9.362um-masked.zarr", "/x/XPHerc0841/a.zarr",
        "/x/PHercParis3/volumes/20260323153942-2.400um-masked.zarr",
    };
    int bad = 0;
    char why[600];
    for (size_t k = 0; k < sizeof yes / sizeof *yes; k++) if (!ssld_held(nullptr, yes[k], why, sizeof why)) bad++, fprintf(stderr, "FAIL ssld_held: %s not held out\n", yes[k]);
    for (size_t k = 0; k < sizeof no / sizeof *no; k++) if (ssld_held(nullptr, no[k], why, sizeof why)) bad++, fprintf(stderr, "FAIL ssld_held: %s held out: %s\n", no[k], why);
    /* a configured list replaces the default; "" holds nothing out */
    bad += !ssld_held("PHerc0139/20250728140407,PHerc1667", "/x/PHerc0139/volumes/20250728140407-9.362um-masked.zarr", nullptr, 0) ||
           ssld_held("PHerc0139/20250728140407,PHerc1667", "/x/PHerc0139/volumes/20251107132835-9.362um-masked.zarr", nullptr, 0) ||
           !ssld_held("PHerc0139/20250728140407,PHerc1667", "/x/PHerc1667/volumes/20251217075048-2.399um-masked.zarr", nullptr, 0) ||
           ssld_held("PHerc0139/20250728140407,PHerc1667", yes[3], nullptr, 0) || ssld_held("", yes[3], nullptr, 0);
    fvol f[3] = {{"/nowhere/PHercParis4/volumes/20260323153942-2.400um-masked.zarr", 2, {1657, 4000, 4000}},
                 {"/nowhere/PHerc0841/volumes/20250821151531-9.366um-masked.zarr", 0, {19400, 7703, 7703}},
                 {"/nowhere/PHerc0814/volumes/20250804134230-9.362um-masked.zarr", 0, {19390, 7703, 7703}}};
    ssld_opt o = {.seed = 5, .long_every = 4};
    ssld_src *S = src_fake(f, 3, &o);
    if (!S) return 1;
    bad += S->v[0].zlim != 0 || S->v[1].zlim != 0 || S->v[2].zlim != 19390 || S->v[0].p != 0 || S->v[1].p != 0;
    enum { ND = 20000 };
    int drawn[3] = {}, refused = 0;
    for (uint64_t i = 0; i < ND; i++) {
        ssld_sample s;
        ssld_plan(S, i, &s);
        drawn[s.vol]++;
        bad += ssld_held(nullptr, s.src.ct, nullptr, 0);
        if (i < 8) {   /* the same draw pointed at a held-out volume, below any reserved z: refused before anything is opened */
            const int k = (int)(i & 1);
            s.vol = k, snprintf(s.src.ct, sizeof s.src.ct, "%s", f[k].path);
            for (int a = 0; a < 3; a++) s.src.box[2 * a + 1] -= s.src.box[2 * a], s.src.box[2 * a] = 0;
            quiet_refusal = 1;
            refused += ssld_load(S, &s) == -2;
            quiet_refusal = 0;
        }
        ssld_free(&s);
    }
    bad += drawn[0] || drawn[1] || drawn[2] != ND || refused != 8;
    ssld_held(nullptr, f[1].path, why, sizeof why);
    printf("ssld_held: %zu names held out and %zu not, as listed; %d draws from a corpus of the two held-out volumes and one other: %d, %d, %d; %d of 8 loads "
           "moved into them refused (%s)\n", sizeof yes / sizeof *yes, sizeof no / sizeof *no, ND, drawn[0], drawn[1], drawn[2], refused, why);
    ssld_close(S);
    return bad != 0;
}
ULTRA_TEST(ssld_held);

/* rev2-norm 5: a scan's norm file and equalisation entry are found by scroll and volume id, whatever the voxel size's digits */
int test_ssld_lookkey(void)
{
    char d[96], p[600], f[300];
    snprintf(d, sizeof d, "/tmp/ultra_lookkey_%d", (int)getpid());
    mkdir(d, 0700);
    snprintf(f, sizeof f, "%s/PHercX__20250101000000-9.3620um.json", d);
    FILE *o = fopen(f, "w");
    if (o) fputs("{}\n", o), fclose(o);
    svol v = {.scroll = "PHercX", .id = "20250101000000"};
    norm_file(d, &v, "PHercX__20250101000000-9.362um", p, sizeof p);
    const int found = !strcmp(p, f);
    svol w = {.scroll = "PHercX", .id = "20250101000001"};
    char p2[600];
    norm_file(d, &w, "PHercX__20250101000001-9.362um", p2, sizeof p2);
    const int other = access(p2, F_OK) != 0;
    const int same = eq_same_scan("PHercX__20250101000000-9.362um", "PHercX__20250101000000-9.3620um") && !eq_same_scan("PHercX__20250101000000-9.362um", "PHercX__20250101000001-9.362um") &&
                     !eq_same_scan("PHercX__20250101000000-9.362um", "PHercXY__20250101000000-9.362um") && eq_same_scan("a", "a") && !eq_same_scan("a", "b");
    remove(f), rmdir(d);
    printf("ssld_lookkey: norm file by scroll and id %d (1), another id not found %d (1), equalisation names %d (1)\n", found, other, same);
    return !found || !other || !same;
}
ULTRA_TEST(ssld_lookkey);

/* Scored tokens: masked, and at least SSLD_EDGE voxels from every face of both views. The distance is taken from the voxels: the token's own
   position in its view, and the volume coordinates of its two opposite corner voxels against the other view's box. */
int test_ssld_edge(void)
{
    fvol f[2] = {{"/nowhere/PHerc0343P/volumes/20250521134555-8.640um-masked.zarr", 0, {5398, 5057, 5057}},
                 {"/nowhere/PHerc0814/volumes/20250804134230-9.362um-masked.zarr", 0, {19390, 7703, 7703}}};
    ssld_opt o = {.seed = 11, .long_every = 4};
    ssld_src *S = src_fake(f, 2, &o);
    if (!S) return 1;
    int bad = 0;
    double sc[2] = {}, nd[2] = {}, zero = 0, mk = 0, nm = 0, sm = 0, half = 0, noreg = 0, bound = 0, roff = 0, rmask = 0;
    for (uint64_t i = 0; i < 400; i++) {
        ssld_sample s;
        ssld_plan(S, i, &s);
        const int lng = s.v[0].n == 512;
        for (int a = 0; a < 2; a++) {
            const ssld_view *x = &s.v[a], *y = &s.v[1 - a];
            const int T = x->n / SSLD_TOK;
            int n = 0, nmask = 0, reg = 0;
            for (int32_t t = 0; t < T * T * T; t++) {
                nmask += x->mask[t];
                const int c[3] = {t / (T * T), t / T % T, t % T};
                int64_t dmin = 1 << 30;
                for (int e = 0; e < 3; e++) {
                    const int64_t d0 = (int64_t)c[e] * SSLD_TOK, d1 = x->n - (int64_t)(c[e] + 1) * SSLD_TOK;
                    dmin = d0 < dmin ? d0 : dmin, dmin = d1 < dmin ? d1 : dmin;
                }
                const int i0[3] = {c[0] * SSLD_TOK, c[1] * SSLD_TOK, c[2] * SSLD_TOK}, i1[3] = {i0[0] + SSLD_TOK - 1, i0[1] + SSLD_TOK - 1, i0[2] + SSLD_TOK - 1};
                int64_t p[3], q[3];
                view_coord(x, i0, p), view_coord(x, i1, q);
                for (int e = 0; e < 3; e++) {
                    const int64_t lo = p[e] < q[e] ? p[e] : q[e], hi = (p[e] < q[e] ? q[e] : p[e]) + 1, d0 = lo - y->o[e], d1 = y->o[e] + y->n - hi;
                    dmin = d0 < dmin ? d0 : dmin, dmin = d1 < dmin ? d1 : dmin;
                }
                reg += dmin >= SSLD_EDGE;
                const int want = x->mask[t] && dmin >= SSLD_EDGE;
                if (want != s.score[a][t] || (want && s.map[a][t] < 0)) bad++;
                n += s.score[a][t];
            }
            if (n != s.nscore[a] || nmask != x->nmask || (!x->masked && nmask) || (double)nmask > MASK_R[1] * T * T * T) bad++;
            sc[lng] += n, mk += lng ? 0 : nmask, nm += lng ? 0 : x->masked, sm += lng ? 0 : n;
            bound += !lng && x->masked ? (reg < nmask ? reg : nmask) : 0;
            zero += !lng && x->masked && !n, noreg += !lng && x->masked && !reg, half += !lng && x->masked && 2 * n >= nmask;
            bad += !reg;   /* the offsets were redrawn until the pair has a scorable token */
            if (x->masked && reg && !n) bad++, fprintf(stderr, "FAIL ssld_edge: draw %lu global %d masked with %d scorable tokens, none scored\n", (unsigned long)i, a, reg);
        }
        nd[lng]++, roff += s.redraw_off, rmask += s.redraw_mask;
        ssld_free(&s);
    }
    printf("ssld_edge: 400 draws, scored tokens checked against voxel distances; per draw %.0f scored (224^3 pairs; %.0f masked tokens per masked global, %.0f%% of "
           "them scored where at most %.0f%% can be, %.0f of %.0f masked globals at least half scored, %.0f score none, %.0f of them with no scorable token; redraws: %.0f of offsets, %.0f of masks), %.0f (512^3 pairs)\n",
           sc[0] / nd[0], nm > 0 ? mk / nm : 0, mk > 0 ? 100 * sm / mk : 0, mk > 0 ? 100 * bound / mk : 0, half, nm, zero, noreg, roff, rmask, sc[1] / nd[1]);
    ssld_close(S);
    return bad != 0 || sc[0] == 0 || sc[1] == 0 || sm < 0.75 * bound;   /* the placement takes most of what the overlap allows */
}
ULTRA_TEST(ssld_edge);

/* conv_ax against the plain sum (zero outside the cube) on every axis, sides and radii around the corpus's (sb ~ 1: R 4..5, wide su: R up to 12),
   edge cases m <= 2 R included; relative error under 1e-5 */
static void conv_ref(const float *in, double *out, int m, int ax, const float *k, int R)
{
    const size_t st[3] = {(size_t)m * m, (size_t)m, 1};
    for (int z = 0; z < m; z++)
        for (int y = 0; y < m; y++)
            for (int x = 0; x < m; x++) {
                const int c[3] = {z, y, x};
                double s = 0;
                for (int q = -R; q <= R; q++) {
                    const int j = c[ax] + q;
                    if (j < 0 || j >= m) continue;
                    s += (double)k[q + R] * in[(size_t)z * st[0] + (size_t)y * st[1] + x + (size_t)((ptrdiff_t)q * (ptrdiff_t)st[ax])];
                }
                out[((size_t)z * m + y) * m + x] = s;
            }
}
int test_ssld_conv(void)
{
    static const int ms[] = {1, 5, 9, 37, 241}, Rs[] = {1, 4, 5, 12};
    int bad = 0;
    uint64_t r = 3;
    for (int a = 0; a < 5; a++)
        for (int b = 0; b < 4; b++) {
            const int m = ms[a], R = Rs[b];
            if (m > 100 && R != 4) continue;
            const size_t N = (size_t)m * m * m;
            float *in = malloc(N * 4), *out = malloc(N * 4), k[129];
            double *ref = malloc(N * 8);
            gtaps(R / 4.0, k);
            for (size_t i = 0; i < N; i++) in[i] = (float)(unif(&r) * 255);
            for (int ax = 0; ax < 3; ax++) {
                conv_ax(in, out, m, ax, k, R);
                conv_ref(in, ref, m, ax, k, R);
                double e = 0;
                for (size_t i = 0; i < N; i++) e = fmax(e, fabs(out[i] - ref[i]) / (fabs(ref[i]) + 1));
                if (e > 1e-5) { printf("  m %d R %d axis %d: relative error %.2g\n", m, R, ax, e); bad++; }
            }
            {   /* blur3 (the plane-fused passes, also of the mask in != 0) against the three passes of conv_ax */
                float *t = malloc(N * 4), *o3 = malloc(N * 4), *pl = malloc((size_t)m * m * 4);
                uint8_t *u8 = malloc(N);
                for (size_t i = 0; i < N; i++) u8[i] = unif(&r) < 0.3 ? 0 : 1;
                double e = 0;
                for (int mode = 0; mode < 2; mode++) {
                    if (mode) for (size_t i = 0; i < N; i++) in[i] = u8[i] != 0;
                    conv_ax(in, t, m, 2, k, R), conv_ax(t, out, m, 1, k, R), conv_ax(out, t, m, 0, k, R);
                    blur3(mode ? nullptr : in, mode ? u8 : nullptr, out, o3, m, k, R, pl);
                    for (size_t i = 0; i < N; i++) e = fmax(e, fabs(o3[i] - t[i]) / (fabs(t[i]) + 1));
                }
                if (e > 1e-5) { printf("  m %d R %d blur3: relative error %.2g\n", m, R, e); bad++; }
                if (m > 100) {   /* the time at a global's region size, best of 7 */
                    double tb = 1e9, tc = 1e9;
                    for (int rep = 0; rep < 7; rep++) {
                        double t0 = now();
                        blur3(in, nullptr, out, o3, m, k, R, pl);
                        tb = fmin(tb, now() - t0);
                        t0 = now();
                        conv_ax(in, t, m, 2, k, R), conv_ax(t, out, m, 1, k, R), conv_ax(out, t, m, 0, k, R);
                        tc = fmin(tc, now() - t0);
                    }
                    printf("  m %d R %d: blur3 %.1f ms, three conv_ax passes %.1f ms\n", m, R, 1e3 * tb, 1e3 * tc);
                }
                free(t), free(o3), free(pl), free(u8);
            }
            free(in), free(out), free(ref);
        }
    printf("  conv_ax: %s\n", bad ? "FAIL" : "ok");
    return bad;
}
ULTRA_TEST(ssld_conv);

/* The look draws and what they do to voxels.
   (1) 4000 views: level draws have sd LEV_SD / sqrt 2, the log response draw sd RESP_SD, the base share d_raw uniform in [0, 1), and the blur chosen
       gives that response (the base times the draw); the bases span the scan's equalised to its own response; every noise total lies in NOISE_R.
   (2) A flat field with white noise of the corpus median sigma, through whole views (filter, shift, noise, symmetry): the noise sigma measured on the
       view as ultra norm measures it (mixed third difference) is the total aimed at, so inside NOISE_R whenever the scan's own is; the level is the look's. */
int test_ssld_degrade(void)
{
    svol v = {.noise = MED_NOISE, .lev = {MED_AIR, MED_PAP}, .eq = {1.02, -0.6, 0.9, 0.1, 0.6}};   /* an equalisation like the table's */
    uint64_t r = 5;
    double s2[3] = {}, mx = 0, nlo = 9, nhi = 0, um = 0, rlo = 9, rhi = 0;
    int bad = 0, capped = 0, raw = 0;
    enum { NV = 4000 };
    for (int i = 0; i < NV; i++) {
        ssld_view w = {.shift = {unif(&r) - 0.5, unif(&r) - 0.5, unif(&r) - 0.5}};
        look_draw(&v, &r, &w);
        s2[0] += w.d_air * w.d_air, s2[1] += w.d_pap * w.d_pap, s2[2] += w.d_resp * w.d_resp;
        const double R0 = eq_gauss_resp(v.eq.sb, RESP_F), R = eq_gauss_resp(w.look.sb, RESP_F), T = (1 - w.d_raw) * log(R0) + w.d_resp, e = fabs(log(R) - T);
        if (T >= 0) capped++; else mx = e > mx ? e : mx;
        um += w.d_raw, raw += w.look.sb == 0, rlo = R < rlo ? R : rlo, rhi = R > rhi ? R : rhi;
        bad += w.d_raw < 0 || w.d_raw >= 1;
        nlo = w.noise_total < nlo ? w.noise_total : nlo, nhi = w.noise_total > nhi ? w.noise_total : nhi;
        /* the level map: the equalised air and papyrus levels land d_air and d_pap away */
        const double a = (MED_AIR - v.eq.o) / v.eq.g, p = (MED_PAP - v.eq.o) / v.eq.g;
        bad += fabs(w.look.g * a + w.look.o - MED_AIR - w.d_air) > 1e-6 || fabs(w.look.g * p + w.look.o - MED_PAP - w.d_pap) > 1e-6;
    }
    const double sd[3] = {sqrt(s2[0] / NV), sqrt(s2[1] / NV), sqrt(s2[2] / NV)};
    bad += fabs(sd[0] / (LEV_SD[0] * M_SQRT1_2) - 1) > 0.05 || fabs(sd[1] / (LEV_SD[1] * M_SQRT1_2) - 1) > 0.05 || fabs(sd[2] / RESP_SD - 1) > 0.05 || mx > 1e-3 ||
           nlo < NOISE_R[0] || nhi > NOISE_R[1] || abs(capped - raw) > NV / 1000;
    /* the bases: d_raw's mean 1/2 (sd of the mean 0.0046), the responses from below the equalised one to the scan's own (1: no blur added), and
       the views at the scan's own response are the capped draws (a base within the jitter of 1: here, sb 0.9, about 6 %) */
    const double R0 = eq_gauss_resp(v.eq.sb, RESP_F);
    bad += fabs(um / NV - 0.5) > 0.02 || rlo > R0 || fabs(rhi - 1) > 1e-6 || raw < NV / 100 || raw > NV / 10;
    printf("ssld_degrade: %d looks: level sd %.2f / %.2f (%.2f / %.2f), log response sd %.3f (%.2f, largest error of the blur chosen %.1e, %d capped at the scan's own, %d views unblurred), "
           "base share mean %.3f, response at %.2f relative to the scan's %.3f..%.3f (equalised %.3f), noise totals %.3f..%.3f (%.3f..%.3f)\n",
           NV, sd[0], sd[1], LEV_SD[0] * M_SQRT1_2, LEV_SD[1] * M_SQRT1_2, sd[2], RESP_SD, mx, capped, raw, um / NV, RESP_F, rlo, rhi, R0, nlo, nhi, NOISE_R[0], NOISE_R[1]);
    {   /* the view's float filter is eq_apply before its rounding: sheets with a mask corner, three constant sets */
        enum { M = 48 };
        uint8_t *in = malloc(M * M * M), *ref = malloc(M * M * M);
        float *F = malloc(sizeof(float) * M * M * M), *G = malloc(sizeof(float) * M * M * M);
        for (int i = 0; i < M * M * M; i++) {
            const int z = i / (M * M), y = i / M % M, x = i % M;
            in[i] = z + y + x < 30 ? 0 : (uint8_t)lrint(((z + 2 * y + 3 * x) % 17 < 6 ? 140 : 56) + 3 * gaus(&r));
        }
        const eq_filter E[3] = {{1.03, -1.5, 0.9, 0, 0}, {0.95, 4, 1.1, 0.2, 0.6}, {1.07, -6.3, 0, 0, 0}};
        int64_t off = 0, far = 0;
        for (int k = 0; k < 3; k++) {
            if (eq_apply(&E[k], in, (const int[3]){M, M, M}, ref) || look_apply(&E[k], in, M, F, G)) return 1;
            for (int i = 0; i < M * M * M; i++) {
                const float x = rintf(F[i]);
                const int q = in[i] ? (int)(x < 1 ? 1 : x > 255 ? 255 : x) : 0, e = abs(q - ref[i]);
                off += e != 0, far += e > 1;
            }
        }
        printf("ssld_degrade: the float filter against eq_apply: %ld of %d voxels differ, %ld by more than 1\n", (long)off, 3 * M * M * M, (long)far);
        bad += far != 0 || off > 3 * M * M * M / 1000;
        free(in), free(ref), free(F), free(G);
    }
    enum { BX = 112, N = 64 };
    sbuf b = {.m = {BX, BX, BX}};
    b.v = malloc((size_t)BX * BX * BX);
    const double s0 = sqrt(MED_NOISE * MED_NOISE - 1 / 12.0);   /* the measured sigma includes the u8 rounding */
    double worst = 0, own = 0, wlev[2] = {}, lo = 9, hi = 0;
    int in = 0, nw = 0;
    /* two fields, both a linear ramp (the third difference sees none of it) plus the noise: a gentle one for the noise, where rounding a filtered
       value adds what round_var says (the fixed pattern of rounding a smooth ramp is not noise), and a steep one for the levels, where the roundings see every grey level */
    for (int fi = 0; fi < 2; fi++) {
        const double ramp = fi ? 0.3 : 0.02;
        for (size_t i = 0; i < (size_t)BX * BX * BX; i++) b.v[i] = (uint8_t)lrint(100 + ramp * (double)(i / (BX * BX) + i / BX % BX + i % BX) + s0 * gaus(&r));
        for (int k = 0; k < 24; k++) {
            const eq_filter base = k < 12 ? v.eq : EQ_IDENTITY;
            svol u = v;
            u.eq = base;
            ssld_view w = {.n = N, .o = {24, 24, 24}, .perm = k % 6, .flip = k % 8, .shift = {unif(&r) - 0.5, unif(&r) - 0.5, unif(&r) - 0.5}};
            look_draw(&u, &r, &w);
            if (view_make(&b, &base, &w, rng(&r))) return 1;
            double m = 0, d2 = 0, plain;
            int64_t nd = 0;
            for (int z = 0; z < N; z++)
                for (int y = 0; y < N; y++)
                    for (int x = 0; x < N; x++) {
                        const uint8_t *p = w.ct + ((size_t)z * N + y) * N + x;
                        m += *p;
                        if (z == N - 1 || y == N - 1 || x == N - 1) continue;
                        const double d = (p[N * N + N + 1] - p[N * N + N]) - (p[N * N + 1] - p[N * N]) - (p[N + 1] - p[N]) + (p[1] - p[0]);
                        d2 += d * d, nd++;
                    }
            m /= (double)N * N * N;
            const double got = sqrt(d2 / (double)nd / 8), left = noise_left(&w.look, w.shift, u.noise, &plain),
                         want = sqrt(left * left + w.noise * w.noise + round_var(sqrt(plain * plain + w.noise * w.noise))),
                         lev = w.look.g * (100 + ramp * (3 * (24 + (N - 1) / 2.0) + w.shift[0] + w.shift[1] + w.shift[2])) + w.look.o, el = fabs(m - lev), en = fabs(got / want - 1);
            const int lut = w.look.sb < 0.05 && w.look.c == 0;   /* levels only: a look-up table on u8, exact to half a grey level per level */
            bad += w.noise > 0 && fabs(want / w.noise_total - 1) > 1e-3;   /* where noise is added, the model's total is the draw */
            if (fi) wlev[lut] = el > wlev[lut] ? el : wlev[lut];
            else if (w.noise <= 0) own = en > own ? en : own, lo = got < lo ? got : lo, hi = got > hi ? got : hi, in += got >= NOISE_R[0] * 0.95 && got <= NOISE_R[1] * 1.05, nw++;
            else worst = en > worst ? en : worst, lo = got < lo ? got : lo, hi = got > hi ? got : hi, in += got >= NOISE_R[0] * 0.95 && got <= NOISE_R[1] * 1.05, nw++;
            free(w.ct);
        }
    }
    free(b.v);
    printf("ssld_degrade: 24 views of a noisy ramp (the corpus median noise %.3f): measured noise %.3f..%.3f, %d of %d inside the measured spread %.3f..%.3f, largest error against the "
           "total aimed at %.1f %% (%.1f %% against the model where the scan's own noise is already above the draw and none is added); level error %.2f filtered, %.2f levels only\n",
           MED_NOISE, lo, hi, in, nw, NOISE_R[0], NOISE_R[1], 100 * worst, 100 * own, wlev[0], wlev[1]);
    /* worst: an unfiltered view (sb 0) of a scan without constants, shifted, its own noise 0.39 of a 0.55 total, reads 3.9 % above the model (the
       shift's interpolation noise is modelled, not exact); views with a filter stay within 1 % (2026-12-04, look base draw) */
    bad += worst > 0.05 || own > 0.1 || wlev[0] > 0.15 || wlev[1] > 0.5 || in != nw;
    {   /* a look whose filter needs more context than SSLD_PAD (sb 4: radius 16, + 2 for the shift) is refused, not cut from unknown voxels */
        enum { BW = 64 };
        sbuf bb = {.m = {BW, BW, BW}};
        bb.v = calloc((size_t)BW * BW * BW, 1);
        memset(bb.v, 100, (size_t)BW * BW * BW);
        ssld_view w = {.n = 32, .o = {16, 16, 16}, .look = {1, 0, 4, 0, 0}};
        const int rc = view_make(&bb, &EQ_IDENTITY, &w, 1);
        printf("ssld_degrade: a look of radius %d (context %d): view_make %d (-1)\n", eq_radius(&w.look) + 2, SSLD_PAD, rc);
        bad += rc != -1;
        if (!rc) free(w.ct);
        free(bb.v);
    }
    return bad != 0;
}
ULTRA_TEST(ssld_degrade);

/* End to end on a small store on disk (sheets, a mask rim, an empty half): the corpus is found by its name and level, the non-mask table steers the
   draws into material, a draw is the same bytes whether made twice directly, through the loader on one thread or on three, and with the index
   read back from its cache; different draws differ; the two views of a draw differ voxel by voxel but agree as images of one place. */
static void rm_tree(const char *p)   /* the test's own directory (nftw with a removing callback left parts of this 9-deep tree behind) */
{
    struct stat st;
    if (lstat(p, &st)) return;
    if (S_ISDIR(st.st_mode)) {
        for (int again = 1, k = 0; again && k < 1000000; k++) {   /* a directory stream is not trusted across removals: reopened until it is empty */
            DIR *d = opendir(p);
            again = 0;
            if (!d) break;
            for (struct dirent *e; (e = readdir(d));) {
                if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
                char q[1024];
                if ((size_t)snprintf(q, sizeof q, "%s/%s", p, e->d_name) < sizeof q) rm_tree(q), again = 1;
                break;
            }
            closedir(d);
        }
        rmdir(p);
    } else unlink(p);
}
static void mix(uint64_t *h, const void *p, size_t n)
{
    for (size_t q = 0; q < n; q++) *h = (*h ^ ((const uint8_t *)p)[q]) * 1099511628211ull;
}
static uint64_t sample_sum(const ssld_sample *s)
{
    uint64_t h = 1469598103934665603ull;
    mix(&h, &s->src, sizeof s->src);
    for (int j = 0; j < s->nv; j++) {
        const ssld_view *w = &s->v[j];
        const size_t V = (size_t)w->n * (size_t)w->n * (size_t)w->n, T = V / (SSLD_TOK * SSLD_TOK * SSLD_TOK);
        mix(&h, w->ct, V), mix(&h, w->o, sizeof w->o), mix(&h, w->shift, sizeof w->shift), mix(&h, &w->look, sizeof w->look), mix(&h, &w->fill, 1);
        if (w->global) mix(&h, w->tch, V), mix(&h, w->ref, V), mix(&h, w->mask, T);
    }
    for (int a = 0; a < 2; a++) {
        const size_t T = (size_t)(s->v[a].n / SSLD_TOK);
        mix(&h, s->map[a], T * T * T * sizeof(int32_t)), mix(&h, s->score[a], T * T * T);
    }
    return h;
}
int test_ssld_draw(void)
{
    enum { SZ = 256, SY = 320, ND = 10 };
    char d[96], g[300], p[320], ix[160], roots[120];
    snprintf(d, sizeof d, "/tmp/ultra_ssld_%d", (int)getpid());
    snprintf(roots, sizeof roots, "%s/a", d);
    snprintf(g, sizeof g, "%s/a/PHercTEST1/volumes/20250101000000-9.000um-masked.zarr", d);
    snprintf(p, sizeof p, "%s/0", g), snprintf(ix, sizeof ix, "%s/ssl.index", d);
    char t[300];
    snprintf(t, sizeof t, "%s/a/PHercTEST1/volumes", d);
    mkdir(d, 0700);
    { char q[300]; snprintf(q, sizeof q, "%s/a", d), mkdir(q, 0700); snprintf(q, sizeof q, "%s/a/PHercTEST1", d), mkdir(q, 0700); mkdir(t, 0700); }
    /* held-out volumes with their level directories, which the corpus scan must leave out (test_ssl_held) */
    static const char *hv[][3] = {{"PHerc0841", "20250821151531-9.366um-masked.zarr", "0"}, {"PHercParis4", "20260323153942-2.400um-masked.zarr", "2"}};
    for (int k = 0; k < 2; k++) {
        char q[400];
        snprintf(q, sizeof q, "%s/a/%s", d, hv[k][0]), mkdir(q, 0700);
        snprintf(q, sizeof q, "%s/a/%s/volumes", d, hv[k][0]), mkdir(q, 0700);
        snprintf(q, sizeof q, "%s/a/%s/volumes/%s", d, hv[k][0], hv[k][1]), mkdir(q, 0700);
        snprintf(q, sizeof q, "%s/a/%s/volumes/%s/%s", d, hv[k][0], hv[k][1], hv[k][2]), mkdir(q, 0700);
        snprintf(q, sizeof q, "%s/a/%s/volumes/%s/5", d, hv[k][0], hv[k][1]), mkdir(q, 0700);
    }
    zarr_group_create(g, 0, nullptr);
    const int64_t sh[3] = {SZ, SY, SY};
    zarr *z = zarr_create(p, 0, sh, (const int[3]){64, 64, 64}, 0, 9, nullptr);
    uint8_t *vol = malloc((size_t)SZ * SY * SY);
    uint64_t r = 21;
    for (int zz = 0; zz < SZ; zz++)
        for (int y = 0; y < SY; y++)
            for (int x = 0; x < SY; x++) {
                const double rad = hypot(y - SY / 2., x - SY / 2.) / (SY / 2.), m = fmod(0.8 * zz + 0.5 * y + 0.33 * x, 24);
                vol[((size_t)zz * SY + y) * SY + x] = rad > 0.95 || x < SY / 2 - 96 ? 0 : (uint8_t)lrint((m > 8 && m < 16 ? 140 : 56) + 2 * gaus(&r));   /* the low-x part is mask */
            }
    int rc = !z || zarr_write(z, (int64_t[3]){0, 0, 0}, sh, vol);
    if (z) zarr_close(z);
    rc = rc || zarr_pyramid(g, 6);
    int nscan = 0;
    {
        svol *sv = nullptr;
        scan_root(roots, nullptr, nullptr, nullptr, &sv, &nscan);
        free(sv);
    }
    ssld_opt o = {.roots = roots, .index = ix, .seed = 9, .std = {96, 64, 2, 32, 3, 0}, .lng = {128, 128, 2, 0, 0, 1}, .long_every = 5, .threads = 2};
    ssld_src *S = rc ? nullptr : ssld_open(&o);
    int bad = !S;
    uint64_t sum[ND] = {};
    double mask = 0, vox = 0, diff = 0, same = 0, corr = 0, store_mask = 0;
    int npair = 0;
    if (S) {
        {
            char head[1200];
            ssld_manifest_head(S, head, sizeof head);
            bad += !strstr(head, "\theld " SSLD_HELD "\t");
        }
        bad += nscan != 1 || S->nv != 1 || S->v[0].level != 0 || S->v[0].zlim != SZ || fabs(S->v[0].um - 9) > 1e-9;
        int64_t nz = 0;
        for (size_t i = 0; i < (size_t)SZ * SY * SY; i++) nz += vol[i] != 0;
        store_mask = 1 - (double)nz / ((double)SZ * SY * SY);
        bad += S->v[0].tot < (double)nz || S->v[0].tot > 1.3 * (double)nz;   /* the table counts whole level-5 voxels (32^3): this small store's rim is a fifth of it */
        printf("ssld_draw: store %d x %d x %d, %ld non-mask voxels, table %.0f\n", SZ, SY, SY, (long)nz, S->v[0].tot);
        for (int i = 0; i < ND && !bad; i++) {
            ssld_sample s, s2;
            if (ssld_draw(S, (uint64_t)i, &s) || ssld_draw(S, (uint64_t)i, &s2)) { bad++; break; }
            sum[i] = sample_sum(&s);
            bad += sum[i] != sample_sum(&s2) || s.v[0].n != (i % 5 == 4 ? 128 : 64) || s.nv != (i % 5 == 4 ? 2 : 5);
            for (int j = 0; j < i; j++) bad += sum[j] == sum[i];
            char line[700], want[700];
            ssld_manifest(&s, line, sizeof line);
            snprintf(want, sizeof want, "ssl\t%d\t9\t%s\t0\t%ld %ld %ld\t%d\t%d %d %d %.3f", i, g, (long)s.src.box[0], (long)s.src.box[2], (long)s.src.box[4], i % 5 == 4 ? 128 : 96,
                     s.redraw_off, s.redraw_mask, s.replaced, s.live_min);
            bad += strcmp(line, want) != 0;
            /* the two globals: unmasked teacher views of one place. Through the cell map their token means agree (same material), voxel by voxel
               the views are not copies of each other (own look, shift, noise) */
            const ssld_view *A = &s.v[0], *B = &s.v[1];
            const int T = A->n / SSLD_TOK;
            double sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
            int64_t n = 0;
            for (int32_t tk = 0; tk < T * T * T; tk++) {
                if (s.map[0][tk] < 0) continue;
                int64_t a1, a2, b1, b2;
                tok_sums(A, tk, &a1, &a2), tok_sums(B, s.map[0][tk], &b1, &b2);
                sa += (double)a1, sb += (double)b1, saa += (double)a1 * (double)a1, sbb += (double)b1 * (double)b1, sab += (double)a1 * (double)b1, n++;
                if (a1 || b1) diff += a1 != b1 || a2 != b2, same++;   /* not the tokens that are mask in both */
            }
            if (n > 8) corr += (sab - sa * sb / (double)n) / sqrt((saa - sa * sa / (double)n) * (sbb - sb * sb / (double)n) + 1e-9), npair++;
            for (int j = 0; j < s.nv; j++) {
                const ssld_view *w = &s.v[j];
                const size_t V = (size_t)w->n * (size_t)w->n * (size_t)w->n;
                for (size_t q = 0; q < V; q++) mask += w->ct[q] == 0;
                vox += (double)V;
                if (!w->global) continue;
                /* masked tokens hold the fill (or the CT mask) in the student input and nothing else differs from the teacher's */
                const int Tw = w->n / SSLD_TOK;
                for (size_t q = 0; q < V; q++) {
                    const size_t zq = q / ((size_t)w->n * (size_t)w->n), yq = q / (size_t)w->n % (size_t)w->n, xq = q % (size_t)w->n;
                    const int mk = w->mask[(zq / SSLD_TOK * (size_t)Tw + yq / SSLD_TOK) * (size_t)Tw + xq / SSLD_TOK];
                    bad += mk ? w->ct[q] != (w->tch[q] ? w->fill : 0) : w->ct[q] != w->tch[q];
                    bad += (w->tch[q] == 0) != (w->ref[q] == 0);
                }
            }
            ssld_free(&s), ssld_free(&s2);
        }
        for (int th = 1; th <= 3 && !bad; th += 2) {
            ssld_loader *l = ssld_loader_open(S, 0, th, 4);
            for (int i = 0; i < ND; i++) {
                ssld_sample s;
                bad += ssld_loader_next(l, &s) != 0 || sample_sum(&s) != sum[i];
                ssld_free(&s);
            }
            ssld_loader_close(l);
        }
        ssld_close(S);
        o.index = ix, o.roots = roots;
        S = ssld_open(&o);   /* now from the index cache */
        ssld_sample s;
        bad += !S || access(ix, R_OK) || ssld_draw(S, 3, &s) || sample_sum(&s) != sum[3];
        if (S) ssld_free(&s), ssld_close(S);
    }
    free(vol);
    rm_tree(d);
    if (rc) return fprintf(stderr, "FAIL ssld_draw: cannot make the store\n"), 1;
    printf("ssld_draw: %d draws identical when repeated, through the loader on 1 and 3 threads and from the cached index; mask share of the crops %.3f (store %.3f); "
           "mapped tokens of the two globals: %.3f differ, correlation of their means %.3f\n", ND, mask / vox, store_mask, diff / (same + 1e-9), npair ? corr / npair : 0);
    bad += mask / vox > 0.35 || diff / (same + 1e-9) < 0.99 || !npair || corr / npair < 0.9;
    return bad != 0;
}
ULTRA_TEST(ssld_draw);

/* The local corpus copy: a volume found under the roots is read from <corpus_root>/<scroll>/<name> only when that copy has a ".copied" marker for
   its level; its identity (the manifest's ct) stays the root's path; the draws are then the same voxels as from the root; the z limit never passes
   the marker's; without a marker, or with one for another level, the root's store is used. A copy that differs from the root (bias) gives other
   voxels: the copy is what is read. */
static int corpus_store(const char *g, int SZ, int SY, int bias)
{
    char p[400];
    snprintf(p, sizeof p, "%s/0", g);
    if (zarr_group_create(g, 0, nullptr)) return 1;
    const int64_t sh[3] = {SZ, SY, SY};
    zarr *z = zarr_create(p, 0, sh, (const int[3]){64, 64, 64}, 0, 9, nullptr);
    uint8_t *vol = malloc((size_t)SZ * SY * SY);
    uint64_t r = 5;
    for (int zz = 0; zz < SZ; zz++)
        for (int y = 0; y < SY; y++)
            for (int x = 0; x < SY; x++) {
                const double m = fmod(0.8 * zz + 0.5 * y + 0.33 * x, 24);
                vol[((size_t)zz * SY + y) * SY + x] = hypot(y - SY / 2., x - SY / 2.) > 0.95 * SY / 2 ? 0 : (uint8_t)lrint((m > 8 && m < 16 ? 140 : 56) + bias + 2 * gaus(&r));
            }
    int rc = !z || zarr_write(z, (int64_t[3]){0, 0, 0}, sh, vol);
    if (z) zarr_close(z);
    free(vol);
    return rc || zarr_pyramid(g, 6);
}
static int views_equal(const ssld_sample *a, const ssld_sample *b)
{
    if (a->nv != b->nv || memcmp(a->src.box, b->src.box, sizeof a->src.box)) return 0;
    for (int j = 0; j < a->nv; j++) {
        const ssld_view *x = &a->v[j], *y = &b->v[j];
        const size_t V = (size_t)x->n * (size_t)x->n * (size_t)x->n;
        if (x->n != y->n || memcmp(x->ct, y->ct, V) || (x->global && (memcmp(x->tch, y->tch, V) || memcmp(x->ref, y->ref, V)))) return 0;
    }
    return 1;
}
int test_ssld_corpus(void)
{
    enum { SZ = 192, SY = 224, ND = 6, NC = 5 };
    static const char *NAME = "20250101000000-9.000um-masked.zarr";
    char d[96], g[400], lg[400], lg2[400], roots[200], corpus[200], corpus2[200], q[600];
    snprintf(d, sizeof d, "/tmp/ultra_ssld_corpus_%d", (int)getpid());
    snprintf(roots, sizeof roots, "%s/a", d), snprintf(corpus, sizeof corpus, "%s/local", d), snprintf(corpus2, sizeof corpus2, "%s/other", d);
    snprintf(g, sizeof g, "%s/PHercTEST2/volumes/%s", roots, NAME), snprintf(lg, sizeof lg, "%s/PHercTEST2/%s", corpus, NAME);
    snprintf(lg2, sizeof lg2, "%s/PHercTEST2/%s", corpus2, NAME);
    mkdir(d, 0700), mkdir(roots, 0700), mkdir(corpus, 0700), mkdir(corpus2, 0700);
    snprintf(q, sizeof q, "%s/PHercTEST2", roots), mkdir(q, 0700);
    snprintf(q, sizeof q, "%s/PHercTEST2/volumes", roots), mkdir(q, 0700);
    snprintf(q, sizeof q, "%s/PHercTEST2", corpus), mkdir(q, 0700);
    snprintf(q, sizeof q, "%s/PHercTEST2", corpus2), mkdir(q, 0700);
    int bad = corpus_store(g, SZ, SY, 0) || corpus_store(lg, SZ, SY, 0) || corpus_store(lg2, SZ, SY, 20);
    char mk[700], mk2[700];
    snprintf(mk, sizeof mk, "%s/.copied", lg), snprintf(mk2, sizeof mk2, "%s/.copied", lg2);
    ssld_opt o = {.roots = roots, .corpus_root = corpus, .seed = 4, .std = {96, 64, 2, 32, 3, 0}, .threads = 1};
    /* marker: none, another level, this level and the whole z range, this level and z < 128; then the differing copy, whole */
    static const char *mark[NC] = {nullptr, "%s 1 %d 1\n", "%s 0 %d 1\n", "%s 0 128 1\n", "%s 0 %d 1\n"};
    int local[NC] = {}, eq = 0, ne = 0;
    int64_t zl[NC] = {};
    ssld_sample ref[ND] = {};
    { FILE *f = fopen(mk2, "w"); if (!f) bad++; else fprintf(f, mark[4], g, SZ), fclose(f); }
    for (int c = 0; c < NC && !bad; c++) {
        unlink(mk);
        if (mark[c] && c < 4) { FILE *f = fopen(mk, "w"); if (!f) { bad++; break; } fprintf(f, mark[c], g, SZ); fclose(f); }
        o.corpus_root = c == 4 ? corpus2 : corpus;
        ssld_src *S = ssld_open(&o);
        if (!S) { bad++; break; }
        local[c] = S->v[0].rd[0] != 0, zl[c] = S->v[0].zlim;
        bad += !!strcmp(S->v[0].path, g);
        for (int i = 0; i < ND && (c == 0 || c == 2 || c == 4); i++) {
            ssld_sample s;
            if (ssld_draw(S, (uint64_t)i, &s)) { bad++; break; }
            bad += !!strcmp(s.src.ct, g);
            if (c == 0) ref[i] = s;
            else (c == 2 ? (eq += views_equal(&ref[i], &s)) : (ne += !views_equal(&ref[i], &s))), ssld_free(&s);
        }
        ssld_close(S);
    }
    for (int i = 0; i < ND; i++) if (ref[i].nv) ssld_free(&ref[i]);
    /* reserved allow: a copy that stops short of the volume's z (z < 128 here) is passed over for the root, whose z is all usable */
    int allow_root = 0;
    if (!bad) {
        FILE *f = fopen(mk, "w");
        if (f) fprintf(f, "%s 0 128 1\n", g), fclose(f);
        o.corpus_root = corpus;
        data_reserved_set(1);
        ssld_src *S = ssld_open(&o);
        allow_root = S && !S->v[0].rd[0] && S->v[0].zlim == SZ;
        ssld_close(S);
        data_reserved_set(0), data_saw_reset();
    }
    bad += local[0] || local[1] || !local[2] || !local[3] || !local[4] || zl[0] != SZ || zl[2] != SZ || zl[3] != 128 || eq != ND || ne != ND || !allow_root;
    printf("ssld_corpus: local copy used %d %d %d %d %d (no marker, other level, whole, z < 128, differing copy), z limits %ld %ld %ld %ld; %d of %d draws "
           "from the copy equal those from the root, %d of %d from the differing copy differ; under reserved allow the short copy gives way to the root: %d\n",
           local[0], local[1], local[2], local[3], local[4], (long)zl[0], (long)zl[1], (long)zl[2], (long)zl[3], eq, ND, ne, ND, allow_root);
    rm_tree(d);
    return bad != 0;
}
ULTRA_TEST(ssld_corpus);

/* Registered pairs on a synthetic scroll with a known record: a fixed scan (9 um at level 0, 256^3) and a moving scan (4.5 um, 384^3, so 9 um at
   level 1) of one physical field f, related by fixed = 0.5 moving + t - D (affine t and a constant displacement field D, through transform.json and
   field.json / field.f32 as ufsm writes them). For every scored token of a pair, global 0's token and its cell-map partner in global 1 cover the
   same physical place: their mean grey levels (the views' ref, no look or noise) agree, and a neighbouring token does not. Both grid sides occur.
   With a local copy marker that cuts the moving scan's z limit (150 of 192 at level 1), no pair reads it at or past the limit. A held-out moving
   scan leaves no pair. */
static double pair_f(double x, double y, double z)   /* fixed level-0 voxels; 8..248 */
{
    return 128 + 45 * sin(2 * M_PI * x / 41 + 0.3) + 35 * sin(2 * M_PI * y / 47 + 1.1) + 30 * sin(2 * M_PI * z / 53 + 2) + 10 * sin(2 * M_PI * (x + y + z) / 31);
}
static const double PAIR_T[3] = {37.3, 21.6, 30.4}, PAIR_D[3] = {1.25, -0.75, 0.5};   /* x y z */
static int pair_store(const char *g, int S, int moving)
{
    char p[400];
    snprintf(p, sizeof p, "%s/0", g);
    if (zarr_group_create(g, 0, nullptr)) return 1;
    const int64_t sh[3] = {S, S, S};
    zarr *z = zarr_create(p, 0, sh, (const int[3]){64, 64, 64}, 0, moving ? 4.5 : 9, nullptr);
    uint8_t *vol = malloc((size_t)S * S * S);
    if (!z || !vol) { if (z) zarr_close(z); free(vol); return 1; }
    for (int k = 0; k < S; k++)
        for (int j = 0; j < S; j++)
            for (int i = 0; i < S; i++) {
                /* the moving voxel m holds f at the fixed point p = T(m) - D, T(m) = 0.5 m + t */
                const double x = moving ? 0.5 * i + PAIR_T[0] - PAIR_D[0] : i, y = moving ? 0.5 * j + PAIR_T[1] - PAIR_D[1] : j, zz = moving ? 0.5 * k + PAIR_T[2] - PAIR_D[2] : k;
                vol[((size_t)k * S + j) * S + i] = (uint8_t)lrint(pair_f(x, y, zz));
            }
    const int rc = zarr_write(z, (int64_t[3]){0, 0, 0}, sh, vol);
    zarr_close(z);
    free(vol);
    return rc || zarr_pyramid(g, 6);
}
static double tok_mean(const ssld_view *w, int64_t t)
{
    const int T = w->n / SSLD_TOK, c[3] = {(int)(t / ((int64_t)T * T)), (int)(t / T % T), (int)(t % T)};
    double s = 0;
    for (int z = 0; z < SSLD_TOK; z++)
        for (int y = 0; y < SSLD_TOK; y++)
            for (int x = 0; x < SSLD_TOK; x++)
                s += w->ref[((size_t)(c[0] * SSLD_TOK + z) * (size_t)w->n + (size_t)(c[1] * SSLD_TOK + y)) * (size_t)w->n + (size_t)(c[2] * SSLD_TOK + x)];
    return s / (SSLD_TOK * SSLD_TOK * SSLD_TOK);
}
int test_ssld_pair(void)
{
    enum { SF = 256, SM = 384, ND = 24, ZL = 150 };
    static const char *FN = "20250101000000-9.000um-masked.zarr", *MN = "20250202000000-4.500um-masked.zarr";
    char d[96], q[700], gf[400], gm[400], roots[200], xf[200], corpus[200];
    snprintf(d, sizeof d, "/tmp/ultra_ssld_pair_%d", (int)getpid());
    snprintf(roots, sizeof roots, "%s/a", d), snprintf(xf, sizeof xf, "%s/x", d), snprintf(corpus, sizeof corpus, "%s/c", d);
    mkdir(d, 0700), mkdir(roots, 0700), mkdir(xf, 0700), mkdir(corpus, 0700);
    snprintf(q, sizeof q, "%s/PHercTEST3", roots), mkdir(q, 0700);
    snprintf(q, sizeof q, "%s/PHercTEST3/volumes", roots), mkdir(q, 0700);
    snprintf(q, sizeof q, "%s/PHercTEST3", xf), mkdir(q, 0700);
    snprintf(q, sizeof q, "%s/PHercTEST3/transforms", xf), mkdir(q, 0700);
    snprintf(q, sizeof q, "%s/PHercTEST3/transforms/20250202000000_to_20250101000000", xf), mkdir(q, 0700);
    snprintf(q, sizeof q, "%s/PHercTEST3", corpus), mkdir(q, 0700);
    snprintf(gf, sizeof gf, "%s/PHercTEST3/volumes/%s", roots, FN), snprintf(gm, sizeof gm, "%s/PHercTEST3/volumes/%s", roots, MN);
    int bad = pair_store(gf, SF, 0) || pair_store(gm, SM, 1);
    /* the record: transform.json (moving -> fixed), a constant field D on 2^3 nodes */
    char rd[600];
    snprintf(rd, sizeof rd, "%s/PHercTEST3/transforms/20250202000000_to_20250101000000", xf);
    snprintf(q, sizeof q, "%s/transform.json", rd);
    FILE *f = fopen(q, "w");
    if (f) fprintf(f, "{\"transformation_matrix\": [[0.5, 0, 0, %g], [0, 0.5, 0, %g], [0, 0, 0.5, %g]]}\n", PAIR_T[0], PAIR_T[1], PAIR_T[2]), fclose(f); else bad++;
    snprintf(q, sizeof q, "%s/field.json", rd);
    if ((f = fopen(q, "w"))) fprintf(f, "{\"shape\": [2, 2, 2, 3], \"origin_xyz\": [0, 0, 0], \"spacing\": 1000}\n"), fclose(f); else bad++;
    snprintf(q, sizeof q, "%s/field.f32", rd);
    if ((f = fopen(q, "wb"))) { for (int k = 0; k < 8; k++) for (int a = 0; a < 3; a++) { const float v = (float)PAIR_D[a]; fwrite(&v, 4, 1, f); } fclose(f); } else bad++;
    ssld_opt o = {.roots = roots, .xforms = xf, .held = "", .seed = 6, .std = {128, 96, 2, 32, 2, 0}, .pair_every = 1, .threads = 2};
    int side[2] = {}, ntok = 0, nctl = 0, nlim = 0, fails = 0, blurbad = 0;
    double err = 0, emax = 0, ctl = 0;
    for (int c = 0; c < 2 && !bad; c++) {   /* c = 1: the moving scan read from a local copy whose marker cuts its limit to ZL */
        if (c == 1) {
            char lk[700], mk[800];
            snprintf(lk, sizeof lk, "%s/PHercTEST3/%s", corpus, MN);
            if (symlink(gm, lk)) { bad++; break; }
            snprintf(mk, sizeof mk, "%s/.copied", lk);
            if (!(f = fopen(mk, "w"))) { bad++; break; }
            fprintf(f, "%s 1 %d 1\n", gm, ZL), fclose(f);
            o.corpus_root = corpus;
        }
        ssld_src *S = ssld_open(&o);
        if (!S || S->npr != 1) { bad++; ssld_close(S); break; }
        const int mi = S->pr[0].mov;
        /* the views' ref blur and levels: no norm measurement, so the corpus median blur and levels; the second global adds the trilinear
           resampling's 1/6 (both scans 9 um at their level, so no scale) */
        const double b1 = sqrt(MED_BLUR * MED_BLUR + 1.0 / 6);
        blurbad += fabs(ssld_blur_max(S) - b1) > 1e-12;
        if (c == 1 && S->v[mi].zlim != ZL) bad++;
        for (int i = 0; i < ND; i++) {
            ssld_sample s;
            const int rc = ssld_draw(S, (uint64_t)(i + 100 * c), &s);
            if (rc || !s.pair) { fails++, ssld_free(&s); continue; }
            side[s.gside]++;
            blurbad += s.v[0].blur != MED_BLUR || fabs(s.v[1].blur - b1) > 1e-12 || s.v[0].air != MED_AIR || s.v[1].pap != MED_PAP;
            /* nothing of the moving scan at or past its limit: the box when it is the grid, the read of the other scan when it is not */
            if (c == 1) nlim += s.vol == mi ? s.src.box[1] > ZL : s.src2.box[1] > ZL;
            for (int64_t t = 0; t < (int64_t)(s.v[0].n / SSLD_TOK) * (s.v[0].n / SSLD_TOK) * (s.v[0].n / SSLD_TOK); t++) {
                if (!s.score[0][t]) continue;
                const int32_t u = s.map[0][t];
                const double e = fabs(tok_mean(&s.v[0], t) - tok_mean(&s.v[1], u));
                err += e, emax = fmax(emax, e), ntok++;
                const int T1 = s.v[1].n / SSLD_TOK;
                if (u % T1 + 1 < T1) ctl += fabs(tok_mean(&s.v[0], t) - tok_mean(&s.v[1], u + 1)), nctl++;
            }
            ssld_free(&s);
        }
        ssld_close(S);
    }
    /* a held-out moving scan: no pair */
    o.held = "PHercTEST3/20250202000000", o.corpus_root = nullptr;
    quiet_refusal = 1;
    ssld_src *H = bad ? nullptr : ssld_open(&o);
    quiet_refusal = 0;
    const int held_ok = !bad && !H;
    ssld_close(H);
    err = ntok ? err / ntok : 1e9, ctl = nctl ? ctl / nctl : 0;
    bad += fails || !side[0] || !side[1] || ntok < ND || err > 1.0 || emax > 4 || ctl < 10 * err || ctl < 5 || nlim || !held_ok || blurbad;
    if (blurbad) fprintf(stderr, "FAIL ssld_pair: %d views with a wrong ref blur or level, or a wrong ssld_blur_max\n", blurbad);
    printf("ssld_pair: %d pair draws (%d on the fixed grid, %d on the moving), %d failed; %d scored tokens: mean |token mean difference| %.3f (largest %.3f), "
           "%.2f against the neighbouring token; %d reads past the cut limit; held-out moving scan leaves no pair: %s\n", side[0] + side[1], side[0], side[1],
           fails, ntok, err, emax, ctl, nlim, held_ok ? "yes" : "no");
    rm_tree(d);
    return bad != 0;
}
ULTRA_TEST(ssld_pair);

/* The reserved third through a record (prize rule: the top-z third of a GP volume "plus any other scan covering the same physical region"):
   PHerc1203's GP scan (9.362 um, level 0, reserved from z 12652) and its 2.403 um scan (level 2, the table's own limit 2523) at their published
   shapes, store-less, joined by a record like the real one but moved up in z (fixed z = 0.2566 moving z + 10500, level 0), so that the 2.403 um
   scan's own limit lies above the GP scan's reserved plane (moving level-0 z 8387, level 2 z 2096). gp_limits must cut the 2.403 um scan to below
   2096; then no draw, standard or pair, on either grid, has a view (with the context read about it) or a box whose any corner lies at or past the
   GP plane in the GP scan's level-0 z. Without gp_limits the same draws do cross it (the test bites). */
static void gp_fake_pair(ssld_src *S)
{
    spair p = {.mov = 1, .fix = 0};
    snprintf(p.dir, sizeof p.dir, "/nowhere/PHerc1203/transforms/20260319130212_to_20250820131727");
    const double s = 0.2566, t[3] = {-21.6, 24.3, 10500};
    for (int a = 0; a < 3; a++) {
        p.r.T[a][a] = s, p.r.T[a][3] = t[a];
        p.r.Ti[a][a] = 1 / s, p.r.Ti[a][3] = -t[a] / s;
    }
    S->pr = calloc(1, sizeof *S->pr), S->pr[0] = p, S->npr = 1;
}
static int gp_cross(const ssld_src *S, const ssld_sample *s, double plane)   /* views (with SSLD_PAD) or box reaching the GP plane */
{
    const spair *p = &S->pr[0];
    int bad = 0;
    for (int j = 0; j <= s->nv; j++) {
        int64_t lo[3], hi[3];
        for (int a = 0; a < 3; a++) {
            if (j < s->nv) lo[a] = s->v[j].o[a] - SSLD_PAD, hi[a] = s->v[j].o[a] + s->v[j].n + SSLD_PAD - 1;
            else lo[a] = s->src.box[2 * a], hi[a] = s->src.box[2 * a + 1] - 1;   /* the box itself */
        }
        if (hi[0] > S->v[s->vol].zlim - 1) hi[0] = S->v[s->vol].zlim - 1;   /* the context read stops below the grid volume's limit (read_range) */
        for (int c = 0; c < 8; c++) {
            const double g[3] = {(double)(c & 4 ? hi[0] : lo[0]), (double)(c & 2 ? hi[1] : lo[1]), (double)(c & 1 ? hi[2] : lo[2])};
            double q[3];
            if (s->vol == p->fix) memcpy(q, g, sizeof q);
            else pair_pt(S, p, 0, g, q);
            bad += q[0] >= plane - 0.5;
        }
    }
    return bad;
}
int test_ssld_pair_gp(void)
{
    enum { N = 4000 };
    const fvol f[2] = {{"/nowhere/PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr", 0, {18977, 6844, 6844}},
                       {"/nowhere/PHerc1203/volumes/20260319130212-2.403um-0.2m-77keV-masked.zarr", 2, {3785, 6624, 6624}}};
    int bad = 0, cross[2] = {}, npair[2] = {}, nside[2] = {};
    int64_t lim[2] = {};
    for (int c = 0; c < 2; c++) {   /* c = 0: without gp_limits (the control), 1: with */
        ssld_opt o = {.seed = 3, .held = "", .pair_every = 2};
        ssld_src *S = src_fake(f, 2, &o);
        if (!S) return 1;
        gp_fake_pair(S);
        if (c) gp_limits(S);
        free(S->cum);
        if (src_finish(S) || pairs_weigh(S)) { ssld_close(S); return 1; }
        lim[c] = S->v[1].zlim;
        if (S->v[0].zlim != 12652) bad++;
        for (int i = 0; i < N; i++) {
            ssld_sample s;
            if (ssld_plan(S, (uint64_t)i, &s)) { ssld_free(&s); continue; }
            npair[c] += s.pair;
            if (c && s.pair) nside[s.gside]++;
            cross[c] += gp_cross(S, &s, 12652) > 0;
            ssld_free(&s);
        }
        ssld_close(S);
    }
    bad += lim[0] != 2523 || lim[1] > 2096 || lim[1] < 2096 - SSLD_CELL - 1 || cross[1] || !cross[0] || npair[1] < N / 3 || !nside[0] || !nside[1];
    printf("ssld_pair_gp: the 2.403 um scan's limit %ld at level 2 without the record, %ld with it (the GP plane at 2096); draws reaching the GP plane: "
           "%d of %d without, %d of %d with (%d pairs, %d on the GP grid, %d on the other)\n", (long)lim[0], (long)lim[1], cross[0], N, cross[1], N, npair[1],
           nside[0], nside[1]);
    return bad != 0;
}
ULTRA_TEST(ssld_pair_gp);

/* Scored tokens carry data: on a store whose low-x side and rim are mask (0), every token scored in a draw has at least half its voxels non-zero
   in both views' ref (the set the masked grey model scores), nscore counts them, and the draws reach the mask (some globals hold mask voxels and
   some tokens are cut at load), so the check bites. Pairs are covered by the same ssld_load path. */
int test_ssld_scoredata(void)
{
    enum { SZ = 224, SY = 288, ND = 30 };
    char d[96], g[400], roots[200], q[500];
    snprintf(d, sizeof d, "/tmp/ultra_ssld_sdata_%d", (int)getpid());
    snprintf(roots, sizeof roots, "%s/a", d);
    snprintf(g, sizeof g, "%s/PHercTEST4/volumes/20250101000000-9.000um-masked.zarr", roots);
    mkdir(d, 0700), mkdir(roots, 0700);
    snprintf(q, sizeof q, "%s/PHercTEST4", roots), mkdir(q, 0700);
    snprintf(q, sizeof q, "%s/PHercTEST4/volumes", roots), mkdir(q, 0700);
    snprintf(q, sizeof q, "%s/0", g);
    int bad = zarr_group_create(g, 0, nullptr);
    const int64_t sh[3] = {SZ, SY, SY};
    zarr *z = bad ? nullptr : zarr_create(q, 0, sh, (const int[3]){64, 64, 64}, 0, 9, nullptr);
    uint8_t *vol = malloc((size_t)SZ * SY * SY);
    uint64_t r = 17;
    for (int zz = 0; zz < SZ; zz++)
        for (int y = 0; y < SY; y++)
            for (int x = 0; x < SY; x++) {
                const double m = fmod(0.8 * zz + 0.5 * y + 0.33 * x, 24);
                vol[((size_t)zz * SY + y) * SY + x] = hypot(y - SY / 2., x - SY / 2.) > 0.95 * SY / 2 || x < SY / 2 - 40 ? 0 : (uint8_t)lrint((m > 8 && m < 16 ? 140 : 56) + 2 * gaus(&r));
            }
    bad = bad || !z || zarr_write(z, (int64_t[3]){0, 0, 0}, sh, vol);
    if (z) zarr_close(z);
    free(vol);
    bad = bad || zarr_pyramid(g, 6);
    ssld_opt o = {.roots = roots, .held = "", .seed = 12, .std = {160, 128, 2, 32, 2, 0}, .threads = 1};
    ssld_src *S = bad ? nullptr : ssld_open(&o);
    bad += !S;
    int scored = 0, nodata = 0, miscount = 0, withmask = 0, cut = 0, drawn = 0;
    for (int i = 0; i < ND && S; i++) {
        ssld_sample s;
        if (ssld_draw(S, (uint64_t)i, &s)) { bad++; ssld_free(&s); continue; }
        drawn++, cut += s.cut_data;
        for (int a = 0; a < 2; a++) {
            const ssld_view *x = &s.v[a], *y = &s.v[1 - a];
            const int T = x->n / SSLD_TOK;
            const size_t V = (size_t)x->n * x->n * x->n;
            int n = 0, zero = 0;
            for (size_t k = 0; k < V; k++) zero += !x->ref[k];
            withmask += zero > 0;
            for (int64_t t = 0; t < (int64_t)T * T * T; t++) {
                if (!s.score[a][t]) continue;
                n++, scored++;
                nodata += tok_nz(x, t) < 256 || tok_nz(y, s.map[a][t]) < 256;
            }
            miscount += n != s.nscore[a];
        }
        ssld_free(&s);
    }
    ssld_close(S);
    bad += drawn != ND || nodata || miscount || !scored || !withmask;
    printf("ssld_scoredata: %d draws, %d scored tokens, %d of them under half data (must be 0), nscore off in %d views; %d globals hold mask voxels, "
           "%d tokens cut at load\n", drawn, scored, nodata, miscount, withmask, cut);
    rm_tree(d);
    return bad != 0;
}
ULTRA_TEST(ssld_scoredata);

/* The device views (ssl_views.cu) against view_make. One store with a mask side; the same plans loaded on the host and, with views_gpu, made on
   the device. Without noise ct, tch and ref agree within one grey level, and almost every voxel exactly (fp32 sums in another order can flip a
   rounding); with noise the differences have the spread of two independent noises of the view's sigma. Twice: the scan without equalisation
   (ref is the region itself) and with constants that blur, sharpen (unsharp), scale and shift (ref through the base filter). --gpu 0 on the desk. */
#include "gpu.h"
#include "ssl_views.h"
int test_gviews(void)
{
    GPU_TEST_DEV(dev);
    sviews *V = sviews_open(dev);
    if (!V) return 1;
    enum { SZ = 224, SY = 288, ND = 6 };
    char d[96], g[400], roots[200], q[500];
    snprintf(d, sizeof d, "/tmp/ultra_gviews_%d", (int)getpid());
    snprintf(roots, sizeof roots, "%s/a", d);
    snprintf(g, sizeof g, "%s/PHercTEST5/volumes/20250101000000-9.000um-masked.zarr", roots);
    mkdir(d, 0700), mkdir(roots, 0700);
    snprintf(q, sizeof q, "%s/PHercTEST5", roots), mkdir(q, 0700);
    snprintf(q, sizeof q, "%s/PHercTEST5/volumes", roots), mkdir(q, 0700);
    snprintf(q, sizeof q, "%s/0", g);
    int bad = zarr_group_create(g, 0, nullptr);
    const int64_t sh[3] = {SZ, SY, SY};
    zarr *z = bad ? nullptr : zarr_create(q, 0, sh, (const int[3]){64, 64, 64}, 0, 9, nullptr);
    uint8_t *vol = malloc((size_t)SZ * SY * SY);
    uint64_t r = 23;
    for (int zz = 0; zz < SZ; zz++)
        for (int y = 0; y < SY; y++)
            for (int x = 0; x < SY; x++) {
                const double m = fmod(0.8 * zz + 0.5 * y + 0.33 * x, 24);
                vol[((size_t)zz * SY + y) * SY + x] = hypot(y - SY / 2., x - SY / 2.) > 0.95 * SY / 2 || x < SY / 2 - 60 ? 0 : (uint8_t)lrint((m > 8 && m < 16 ? 140 : 56) + 2 * gaus(&r));
            }
    bad = bad || !z || zarr_write(z, (int64_t[3]){0, 0, 0}, sh, vol);
    if (z) zarr_close(z);
    free(vol);
    bad = bad || zarr_pyramid(g, 6);
    ssld_opt oc = {.roots = roots, .held = "", .seed = 31, .std = {160, 128, 2, 64, 2, 0}, .threads = 1}, og = oc;
    og.views_gpu = 1;
    ssld_src *Sc = bad ? nullptr : ssld_open(&oc), *Sg = bad ? nullptr : ssld_open(&og);
    bad += !Sc || !Sg;
    static const eq_filter EQ = {1.1, -3, 0.8, 0.6, 1.6};
    long long nvox = 0, ndiff = 0, nbig = 0, views = 0;
    double sratio_lo = 1e9, sratio_hi = 0, mean_hi = 0;
    for (int c = 0; c < 2 && !bad; c++) {
        Sc->v[0].eq = Sg->v[0].eq = c ? EQ : EQ_IDENTITY;
        for (int nz = 0; nz < 2 && !bad; nz++)
            for (int i = 0; i < ND && !bad; i++) {
                ssld_sample a, b;
                if (ssld_plan(Sc, (uint64_t)i, &a) || ssld_plan(Sg, (uint64_t)i, &b)) { bad++; break; }
                test_noiseless = !nz;   /* ssld_load plans the views again: the flag keeps them noiseless */
                for (int j = 0; j < a.nv && !nz; j++) a.v[j].noise = b.v[j].noise = 0;
                if (ssld_load(Sc, &a) || ssld_load(Sg, &b)) { bad++, ssld_free(&a), ssld_free(&b); break; }
                for (int j = 0; j < a.nv; j++) {
                    const ssld_view *w = &a.v[j];
                    const size_t Vn = (size_t)w->n * w->n * w->n;
                    uint8_t *ct = malloc(Vn), *tch = malloc(Vn), *ref = malloc(Vn);
                    if (sviews_host(V, &b, j, ct, w->global ? tch : nullptr, w->global ? ref : nullptr)) { bad++; free(ct), free(tch), free(ref); break; }
                    const uint8_t *hc[3] = {w->ct, w->global ? w->tch : nullptr, w->global ? w->ref : nullptr}, *gc[3] = {ct, tch, ref};
                    views++;
                    if (!nz) {   /* exact up to a flipped rounding */
                        for (int k = 0; k < 3; k++)
                            for (size_t x = 0; hc[k] && x < Vn; x++) {
                                const int dd = abs((int)hc[k][x] - (int)gc[k][x]);
                                nvox++, ndiff += dd != 0, nbig += dd > 1;
                            }
                    } else if (w->noise > 0.3) {   /* the unmasked view: two independent noises of sigma w->noise */
                        const uint8_t *h1 = w->global ? w->tch : w->ct, *g1 = w->global ? tch : ct;
                        double s1 = 0, s2 = 0, k = 0;
                        for (size_t x = 0; x < Vn; x++) if (h1[x] && g1[x] > 1 && g1[x] < 255) { const double dd = (double)g1[x] - h1[x]; s1 += dd, s2 += dd * dd, k++; }
                        const double mean = s1 / k, sd = sqrt(s2 / k - mean * mean), want = sqrt(2 * (w->noise * w->noise + round_var(w->noise)));   /* each side rounded once */
                        sratio_lo = fmin(sratio_lo, sd / want), sratio_hi = fmax(sratio_hi, sd / want), mean_hi = fmax(mean_hi, fabs(mean));
                    }
                    free(ct), free(tch), free(ref);
                }
                ssld_free(&a), ssld_free(&b);
            }
    }
    /* a sample reloaded at the same address with the same draw index and seed (rev2-views 5): the device must cut the new region, inside a
       step and outside one; before the load key (gen) it reused the earlier sample's region. Noiseless, so the host view is the reference */
    long long stale = 0;
    for (int st = 0; st < 2 && !bad; st++) {
        ssld_sample b;
        test_noiseless = 1;
        if (st) sviews_step(V);
        for (int i = 0; i < 2 && !bad; i++) {
            ssld_sample a;
            if (ssld_plan(Sc, (uint64_t)(2 + i), &a) || ssld_plan(Sg, (uint64_t)(2 + i), &b) || ssld_load(Sc, &a) || ssld_load(Sg, &b)) { bad++; break; }
            b.i = 2;   /* the second sample poses as the first */
            const ssld_view *w = &a.v[0];
            const size_t Vn = (size_t)w->n * w->n * w->n;
            uint8_t *ct = malloc(Vn);
            if (sviews_host(V, &b, 0, ct, nullptr, nullptr)) bad++;
            for (size_t x = 0; x < Vn; x++) stale += abs((int)w->ct[x] - (int)ct[x]) > 1;
            free(ct);
            ssld_free(&a), ssld_free(&b);
        }
        if (st) sviews_end(V);
    }
    test_noiseless = 0;
    printf("gviews: a sample reloaded under the same address, index and seed: %lld voxels off by more than 1 (0)\n", stale);
    bad += stale != 0;
    ssld_close(Sc), ssld_close(Sg);
    /* pairs: global 1 cut from the other scan's resampled region (raw1); the synthetic pair of ssld_pair, noise off */
    long long pvox = 0, pdiff = 0, pbig = 0;
    {
        char pr[200], px[200], pf[400], pm[400], rd[600];
        snprintf(pr, sizeof pr, "%s/p", d), snprintf(px, sizeof px, "%s/x", d);
        mkdir(pr, 0700), mkdir(px, 0700);
        snprintf(q, sizeof q, "%s/PHercTEST3", pr), mkdir(q, 0700);
        snprintf(q, sizeof q, "%s/PHercTEST3/volumes", pr), mkdir(q, 0700);
        snprintf(q, sizeof q, "%s/PHercTEST3", px), mkdir(q, 0700);
        snprintf(q, sizeof q, "%s/PHercTEST3/transforms", px), mkdir(q, 0700);
        snprintf(rd, sizeof rd, "%s/PHercTEST3/transforms/20250202000000_to_20250101000000", px), mkdir(rd, 0700);
        snprintf(pf, sizeof pf, "%s/PHercTEST3/volumes/20250101000000-9.000um-masked.zarr", pr);
        snprintf(pm, sizeof pm, "%s/PHercTEST3/volumes/20250202000000-4.500um-masked.zarr", pr);
        bad += bad ? 0 : pair_store(pf, 256, 0) || pair_store(pm, 384, 1);
        snprintf(q, sizeof q, "%s/transform.json", rd);
        FILE *f = fopen(q, "w");
        if (f) fprintf(f, "{\"transformation_matrix\": [[0.5, 0, 0, %g], [0, 0.5, 0, %g], [0, 0, 0.5, %g]]}\n", PAIR_T[0], PAIR_T[1], PAIR_T[2]), fclose(f); else bad++;
        ssld_opt pc = {.roots = pr, .xforms = px, .held = "", .seed = 8, .std = {128, 96, 2, 32, 2, 0}, .pair_every = 1, .threads = 1}, pg = pc;
        pg.views_gpu = 1;
        ssld_src *Pc = bad ? nullptr : ssld_open(&pc), *Pg = bad ? nullptr : ssld_open(&pg);
        bad += !Pc || !Pg;
        for (int i = 0; i < ND && !bad; i++) {
            ssld_sample a, b;
            if (ssld_plan(Pc, (uint64_t)i, &a) || ssld_plan(Pg, (uint64_t)i, &b)) { bad++; break; }
            for (int j = 0; j < a.nv; j++) a.v[j].noise = b.v[j].noise = 0;
            if (ssld_load(Pc, &a) || ssld_load(Pg, &b) || !b.raw1) { bad++, ssld_free(&a), ssld_free(&b); break; }
            for (int j = 0; j < a.nv; j++) {
                const ssld_view *w = &a.v[j];
                const size_t Vn = (size_t)w->n * w->n * w->n;
                uint8_t *ct = malloc(Vn), *tch = malloc(Vn), *ref = malloc(Vn);
                if (sviews_host(V, &b, j, ct, tch, ref)) bad++;
                const uint8_t *hc[3] = {w->ct, w->tch, w->ref}, *gc[3] = {ct, tch, ref};
                for (int k = 0; k < 3 && !bad; k++)
                    for (size_t x = 0; x < Vn; x++) { const int dd = abs((int)hc[k][x] - (int)gc[k][x]); pvox++, pdiff += dd != 0, pbig += dd > 1; }
                free(ct), free(tch), free(ref);
            }
            ssld_free(&a), ssld_free(&b);
        }
        ssld_close(Pc), ssld_close(Pg);
    }
    bad += !pvox || pbig != 0 || (double)pdiff / (double)(pvox ? pvox : 1) > 0.01;
    printf("gviews: pairs, without noise %lld voxels compared, %.2e differ by one grey level, %lld by more\n", pvox, pvox ? (double)pdiff / pvox : 1.0, pbig);
    sviews_close(V);
    rm_tree(d);
    const double fdiff = nvox ? (double)ndiff / nvox : 1;
    bad += nbig != 0 || fdiff > 0.01 || sratio_lo < 0.85 || sratio_hi > 1.15 || mean_hi > 0.15;
    printf("gviews: %lld views; without noise %lld voxels compared, %.2e differ by one grey level, %lld by more; with noise the difference's sd is "
           "%.3f..%.3f of sqrt 2 sigma, |mean| at most %.3f\n", views, nvox, fdiff, nbig, sratio_lo, sratio_hi, mean_hi);
    return bad != 0;
}
ULTRA_TEST(gviews);
/* No crop comes out empty: a store whose level 0 was zeroed over a slab after its pyramid was built (its level 5 still says data there, as the
   desk's ufsm-path stores do near their masks: PHerc0846A level 5 29 % real over a box where level 0 is 0), so the non-mask table places
   boxes in nothing. Every crop (globals and locals) of 40 draws has a live voxel (offsets drawn by live voxels; boxes with none placed again), and
   the manifest line carries the count and the smallest live share. */
int test_ssld_noempty(void)
{
    enum { SZ = 224, SY = 256, ND = 40 };
    char d[96], g[400], roots[200], q[500];
    snprintf(d, sizeof d, "/tmp/ultra_ssld_noempty_%d", (int)getpid());
    snprintf(roots, sizeof roots, "%s/a", d);
    snprintf(g, sizeof g, "%s/PHercTEST6/volumes/20250101000000-9.000um-masked.zarr", roots);
    mkdir(d, 0700), mkdir(roots, 0700);
    snprintf(q, sizeof q, "%s/PHercTEST6", roots), mkdir(q, 0700);
    snprintf(q, sizeof q, "%s/PHercTEST6/volumes", roots), mkdir(q, 0700);
    snprintf(q, sizeof q, "%s/0", g);
    int bad = zarr_group_create(g, 0, nullptr);
    const int64_t sh[3] = {SZ, SY, SY};
    zarr *z = bad ? nullptr : zarr_create(q, 0, sh, (const int[3]){32, 32, 32}, 0, 9, nullptr);
    uint8_t *vol = malloc((size_t)SZ * SY * SY);
    uint64_t r = 29;
    for (size_t k = 0; k < (size_t)SZ * SY * SY; k++) vol[k] = (uint8_t)(60 + (rng(&r) & 63));
    bad = bad || !z || zarr_write(z, (int64_t[3]){0, 0, 0}, sh, vol);
    if (z) zarr_close(z);
    bad = bad || zarr_pyramid(g, 6);
    /* level 0 zeroed over x < 160 after the pyramid: level 5 keeps saying data there */
    for (int zz = 0; zz < SZ; zz++)
        for (int y = 0; y < SY; y++) memset(vol + ((size_t)zz * SY + y) * SY, 0, 160);
    z = bad ? nullptr : zarr_open(q, nullptr, 0);
    bad = bad || !z || zarr_write(z, (int64_t[3]){0, 0, 0}, sh, vol);
    if (z) zarr_close(z);
    free(vol);
    ssld_opt o = {.roots = roots, .held = "", .seed = 17, .std = {160, 128, 2, 32, 2, 0}, .threads = 1};
    ssld_src *S = bad ? nullptr : ssld_open(&o);
    bad += !S;
    int empty = 0, replaced = 0, drawn = 0, inline_ok = 0;
    double lowest = 1;
    for (int i = 0; i < ND && S; i++) {
        ssld_sample s;
        if (ssld_draw(S, (uint64_t)i, &s)) { bad++; ssld_free(&s); continue; }
        drawn++, replaced += s.replaced > 0;
        for (int j = 0; j < s.nv; j++) empty += !view_live(&s, &s.v[j]), lowest = fmin(lowest, s.live_min);
        char line[700], want[16];
        ssld_manifest(&s, line, sizeof line), snprintf(want, sizeof want, " %d", s.replaced);
        inline_ok += strstr(line, want) != nullptr;
        ssld_free(&s);
    }
    ssld_close(S);
    rm_tree(d);
    bad += drawn != ND || empty || inline_ok != ND || !(lowest > 0);
    printf("ssld_noempty: %d draws, %d crops (globals and locals) without a live voxel (must be 0), smallest crop live share %.3f, %d draws placed again, "
           "the manifest carries the count in %d\n", drawn, empty, lowest, replaced, inline_ok);
    return bad != 0;
}
ULTRA_TEST(ssld_noempty);
/* ssld_scale: the standard draw at globals of 224 (unchanged), 160 and 128: box, locals, scoring edge and mask scale in proportion */
static int test_ssldscale(void)
{
    int bad = 0;
    const int g[3] = {224, 160, 128}, want[3][4] = {{384, 96, SSLD_EDGE, 0}, {288, 64, 24, 1}, {224, 64, 16, 1}};
    for (int i = 0; i < 3; i++) {
        ssld_opt o = {0};
        ssld_scale(&o, g[i]);
        const ssld_shape s = o.std.box ? o.std : SSLD_SHAPE_STD;
        const int e = o.edge ? o.edge : SSLD_EDGE;
        printf("  globals %d: box %d, locals %d x %d, scoring edge %d voxels, mask blocks x %.3f\n", g[i], s.box, s.nlocal, s.local, e, o.mask_scale ? o.mask_scale : 1.0);
        bad |= s.global != g[i] || s.box != want[i][0] || s.local != want[i][1] || e != want[i][2] || (o.mask_scale != 0) != want[i][3] || s.nglobal != 2;
    }
    return bad;
}
ULTRA_TEST(ssldscale);

/* ---- fix round 3 (rev-data 7, 8, 9, 11; rev2-new 4) ---- */
/* rev-data 7: under ALLOW a draw wholly below the reserved limit reads its context only up to it (no read of, and no mark for, reserved voxels
   through the padding); a draw that itself passes the limit reads to the volume's own z */
int test_ssld_padcut(void)
{
    int bad = 0;
    const int was = data_reserved_allow();
    data_reserved_set(1);
    data_saw_reset();
    svol v = {.S = {1000, 512, 512}, .rlim = 600, .zlim = 1000};
    ssld_sample s = {};
    s.src.box[0] = 400, s.src.box[1] = 596, s.src.box[2] = 0, s.src.box[3] = 196, s.src.box[4] = 0, s.src.box[5] = 196;
    int64_t lo[3], n[3];
    read_range(&v, &s, lo, n);
    const int64_t e1 = lo[0] + n[0];
    s.src.box[1] = 610, s.src.box[0] = 414;
    read_range(&v, &s, lo, n);
    const int64_t e2 = lo[0] + n[0];
    data_reserved_set(was);
    printf("ssld_padcut: reserved limit 600: a draw ending at z 596 reads to %ld (want 600, not 612); one ending at 610 reads to %ld (want 626)\n", (long)e1, (long)e2);
    bad |= e1 != 600 || e2 != 626;
    return bad;
}
ULTRA_TEST(ssld_padcut);

/* rev-data 8: a GP scan the corpus holds at level 1 (not 0) still carries its reserved third to its partner (gp_scan by name, not by level) */
int test_ssld_gplevel(void)
{
    const fvol f[2] = {{"/nowhere/PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr", 1, {9489, 3422, 3422}},
                       {"/nowhere/PHerc1203/volumes/20260319130212-2.403um-0.2m-77keV-masked.zarr", 2, {3785, 6624, 6624}}};
    ssld_opt o = {.seed = 3, .held = "", .pair_every = 2};
    ssld_src *S = src_fake(f, 2, &o);
    if (!S) return 1;
    gp_fake_pair(S);
    const int gp0 = gp_scan(&S->v[0]), gp1 = gp_scan(&S->v[1]);
    gp_limits(S);
    const int64_t lim = S->v[1].rlim;
    ssld_close(S);
    printf("ssld_gplevel: the GP scan at level 1 is a GP scan: %d (its partner: %d); the 2.403 um scan's limit %ld at level 2 (want at most 2096, "
           "the GP plane)\n", gp0, gp1, (long)lim);
    return !gp0 || gp1 || lim > 2096 || lim < 2096 - SSLD_CELL - 2;
}
ULTRA_TEST(ssld_gplevel);

/* rev-data 9: a record whose field dips the plane between the old 17 x 17 columns (a 256-voxel bump of -300 level-0 voxels in fixed z, centred
   between two of them): the partner's limit must take the dip, and no column every 8 voxels may cross the GP plane below the limit */
int test_ssld_gpfield(void)
{
    const fvol f[2] = {{"/nowhere/PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr", 0, {18977, 6844, 6844}},
                       {"/nowhere/PHerc1203/volumes/20260319130212-2.403um-0.2m-77keV-masked.zarr", 2, {3785, 6624, 6624}}};
    ssld_opt o = {.seed = 3, .held = "", .pair_every = 2};
    ssld_src *S = src_fake(f, 2, &o);
    if (!S) return 1;
    gp_fake_pair(S);
    xreg *r = &S->pr[0].r;
    r->org[0] = r->org[1] = 0, r->org[2] = 10000, r->sp = 128, r->n[0] = 50, r->n[1] = 56, r->n[2] = 56;
    r->D = calloc((size_t)50 * 56 * 56 * 3, 4);
    for (int z = 0; z < 50; z++) r->D[(((size_t)z * 56 + 28) * 56 + 28) * 3 + 2] = -300;   /* fixed (x, y) = (3584, 3584) */
    const int64_t lim = gp_partner_limit(S, &S->pr[0], 0);
    int cross = 0;
    for (int64_t y = 0; y < 6624; y += 8)
        for (int64_t x = 0; x < 6624; x += 8) {
            double q[3];
            pair_pt(S, &S->pr[0], 0, (const double[3]){(double)lim - 1, (double)y, (double)x}, q);
            cross += q[0] >= 12652 - 0.5;
        }
    ssld_close(S);
    printf("ssld_gpfield: with a local dip of the plane between the old grid's columns the partner's limit is %ld (no dip: about 2064); columns every "
           "8 voxels crossing the GP plane at the limit: %d\n", (long)lim, cross);
    return lim > 2096 - 250 || cross;
}
ULTRA_TEST(ssld_gpfield);

/* rev-data 11: a held entry with a volume id matches a store moved out of its scroll directory; a store linked in under another name is held through
   its link (held_real); the scroll match is a whole path component (PHerc0500 does not hold PHerc0500P2) */
int test_ssld_heldmatch(void)
{
    int bad = 0;
    char d[96], a[200], b[200], c[200];
    snprintf(d, sizeof d, "/tmp/ultra_ssld_held_%d", (int)getpid());
    snprintf(a, sizeof a, "%s/PHercParis4", d), snprintf(b, sizeof b, "%s/PHercParis4/x.zarr", d), snprintf(c, sizeof c, "%s/renamed.zarr", d);
    mkdir(d, 0700), mkdir(a, 0700), mkdir(b, 0700);
    const int ln = symlink(b, c);
    const int moved = ssld_held("PHercParis4/20260411134726", "/elsewhere/scans/20260411134726-9.6um.zarr", nullptr, 0);
    const int other = ssld_held("PHercParis4/20260411134726", "/elsewhere/scans/20260411134727-9.6um.zarr", nullptr, 0);
    const int plain = ssld_held("PHercParis4", c, nullptr, 0), linked = held_real("PHercParis4", c);
    const int p2 = ssld_held("PHerc0500", "/r/PHerc0500P2/volumes/x.zarr", nullptr, 0);
    printf("ssld_heldmatch: id outside its scroll directory held %d (want 1), another id %d (want 0); a link named otherwise: by name %d, through the "
           "link %d (want 1); PHerc0500 holds PHerc0500P2: %d (want 0)\n", moved, other, plain, linked, p2);
    bad |= !moved || other || ln || !linked || p2;
    unlink(c), rmdir(b), rmdir(a), rmdir(d);
    return bad;
}
ULTRA_TEST(ssld_heldmatch);

/* rev2-new 4: the SSL loader's threads: a cfg's 16 (data.c's measured value) is cut to what the host RAM allows, never above ULTRA_LOADERS_MAX;
   a room too small for one thread refuses (0); an unknown room (-1) keeps the asked count */
int test_ssld_loaders(void)
{
    const fvol f[1] = {{"/nowhere/s/v.zarr", 0, {2000, 2000, 2000}}};
    ssld_opt o = {.seed = 3, .held = ""};
    ssld_src *S = src_fake(f, 1, &o);
    if (!S) return 1;
    const int64_t one = ssld_loader_bytes(S, 1, 3), six = ssld_loader_bytes(S, 6, 8);
    const int a = ssld_loader_threads(S, 16, six), b = ssld_loader_threads(S, 40, -1), z = ssld_loader_threads(S, 2, one - 1), u = ssld_loader_threads(S, 3, -1);
    S->o.long_every = 4;
    const int64_t lng = ssld_loader_bytes(S, 1, 3);
    ssld_close(S);
    printf("ssld_loaders: bytes of 1 thread with 3 draws %.2f GB (with long-range draws %.2f GB); 16 asked in the room of 6: %d; 40 asked, room unknown: %d; "
           "a room below one thread: %d; 3 asked, room unknown: %d\n", one / 1e9, lng / 1e9, a, b, z, u);
    return a != 6 || b != ULTRA_LOADERS_MAX || z != 0 || u != 3 || !(lng > one);
}
ULTRA_TEST(ssld_loaders);

#include "data.h"
#include "ultra.h"
#include "http.h"
#include "json.h"
#include "zarr.h"
#include "label.h"
#include <ftw.h>
#include <math.h>
#include "fp.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <zlib.h>

enum {
    BS = 32,          /* sampler block side: a window is placed around a block drawn by its weight mass */
    SLAB = 64,        /* z planes per step of the streaming pass (a multiple of BS) */
    CACHE_V = 1,      /* sampler cache format: bump when anything the cache holds is computed differently */
};
/* The split is the cfg's: a `train` sample is trained on over its whole labelled extent, a `test` sample is evaluated whole and never trained on.
   There is no held-out block inside a training sample (user, 2026-12-01: the fragments give as much training data as they have). */
enum { SPLIT_MODE = 2 };   /* enters the sampler cache key: 1 was the per-sample held-out block (15 % of the labelled extent, guard 160 voxels) */
static const uint8_t SETS[T_N] = {7, 1, 2, 4, 6, 7};   /* allowed-class bitmask per kind; 7 (loss 0) where the weight is 0 */
static const int64_t ZCACHE = (int64_t)512 << 20;      /* zarr RAM chunk cache: windows rarely share chunks, so it only needs the chunks of a read */
static const int64_t KEEP = 16000000000;               /* bytes of RAM that must stay available to the rest of the machine (the user's rule) */
/* intensity augmentation: min..max over the 39 ESRF scans, docs/NORM.md "Ranges for augmentation" (ultra norm --table, 2026-12-01) */
static const double AUG[6][2] = {
    {-15.46, 5.899},   /* radial change of air, scan axis to r = 1 (u8) */
    {-16.41, 21.81},   /* radial change of papyrus */
    {-25.98, 42.26},   /* z drift of air over the scan */
    {-19.11, 9.882},   /* z drift of papyrus */
    {0.351, 1.021},    /* noise sigma (u8) */
    {0.578, 1.332},    /* edge blur sigma (voxels) */
};

typedef struct {
    char id[64], *object, *source;
    double voxel_um, mm2, box[6], air, pap, noise, blur;   /* air .. blur: the scan's measured levels and sigmas (ultra target) */
    uint32_t crc;
    int64_t S[3];
    zarr *z[3];                    /* ct, ink, dep: windows are read on demand */
    int test, ax, tvoid, rvoid, band[2], ec[3], en[3];   /* ec: evaluation crop per axis, en: its window (ec padded to 32) */
    int64_t ex_lo, ex_hi, hold_lo, hold_hi, lab_lo[3], lab_hi[3];   /* along ax: eval zone [hold_lo, hold_hi), no training in [ex_lo, ex_hi): both the whole
                                                                       sample for a test sample, both empty (0, 0) for a training sample */
    int64_t bn[3], b0;             /* sampler blocks per axis; offset of the first in data.cum */
    int32_t (*bc)[T_N];            /* training-zone kind counts per block */
    double cnt[T_N];
    int64_t (*to)[3], nto;         /* evaluation tile origins */
} sample;
struct data {
    const cfg *c;
    int n[3], ns, ne;
    sample *s;
    struct { int s; int64_t o[3]; } *ev;
    double cnt[T_N], cw[T_N], *cum;   /* cum: inclusive prefix of block weight mass over all samples' blocks */
    int64_t nb;
};

static uint64_t rng(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static double unif(uint64_t *s) { return (rng(s) >> 11) * 0x1p-53; }
static int nthreads(void) { const int n = ultra_threads(); return n > 64 ? 64 : n; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

void win_free(win *w) { free(w->ct); free(w->set); free(w->wt); free(w->kind); free(w->ink); free(w->dep); *w = (win){}; }

/* ---- the guard ---- */
static const struct { const char *scroll, *vol; int z; } reserved[] = {
    {"PHerc0125", "20250821151825", 13894}, {"PHerc0191", "20250821151635", 12652}, {"PHerc0211", "20250821151803", 12944},
    {"PHerc0257", "20250821151750", 12582}, {"PHerc0358", "20250821151737", 9830}, {"PHerc0813", "20250821151723", 11329},
    {"PHerc0826", "20250821151701", 11280}, {"PHerc1203", "20250820131727", 12652}, {"PHerc1545", "20250821151648", 13974},
    {"PHerc0268", "20251110183117", 9889}, {"PHerc0800", "20250521135224", 16199}, {"PHerc1218", "20250521120456", 15498},
    {"PHerc1447", "20250521151220", 16198}, {"PHerc1203", "20260319130212", 10092},
};
static int names(const char *src, const char *scroll)   /* the scroll id, not followed by a digit */
{
    for (const char *p = src; (p = strstr(p, scroll)); p++)
        if (p[strlen(scroll)] < '0' || p[strlen(scroll)] > '9') return 1;
    return 0;
}
int data_guard(const char *source, const double box[6], char *why, size_t n)
{
    const int N = sizeof reserved / sizeof *reserved;
    for (int i = 0; i < N; i++) {
        int hit = strstr(source, reserved[i].vol) != nullptr;
        if (!hit && names(source, reserved[i].scroll)) {
            hit = 1;
            for (int j = 0; j < N; j++) if (!strcmp(reserved[j].scroll, reserved[i].scroll) && strstr(source, reserved[j].vol)) hit = 0;
        }
        if (!hit) continue;
        if (!box || box[1] > reserved[i].z) {
            snprintf(why, n, "%s reserved from z %d, sample box reaches z %.0f", reserved[i].scroll, reserved[i].z, box ? box[1] : -1.);
            return 1;
        }
    }
    return 0;
}
/* an ESRF BM18 2025-2026 volume: ".../volumes/2025MMDD..." or 2026 (docs/SCANS.md) */
static int esrf(const char *source)
{
    const char *v = strstr(source, "/volumes/");
    if (!v) return 0;
    v += 9;
    for (int i = 0; i < 14; i++) if (v[i] < '0' || v[i] > '9') return 0;
    return !strncmp(v, "2025", 4) || !strncmp(v, "2026", 4);
}
/* a DLS fragment scan (Frag1-6, 2023) put on ultra's form by ultra resample: ".../<volpkg sample>/volumes/dls-..." (docs/SCANS.md, "DLS fragment
   scans"). Accepted by the sample's name and the store's name, not by a volume id: the ids of two of the six are not on record locally. */
static int dls(const char *source)
{
    static const char *const frag[6] = {"PHercParis2Fr47", "PHercParis2Fr143", "PHercParis1Fr34", "PHercParis1Fr39", "PHerc1667Cr1Fr3", "PHerc51Cr4Fr8"};
    const char *v = strstr(source, "/volumes/dls-");
    if (!v) return 0;
    const char *e = v;
    while (e > source && e[-1] != '/') e--;
    for (int i = 0; i < 6; i++)
        if ((size_t)(v - e) == strlen(frag[i]) && !strncmp(e, frag[i], (size_t)(v - e))) return 1;
    return 0;
}

/* ---- threads ---- */
typedef struct { void (*fn)(void *, int64_t); void *ctx; int64_t n; atomic_llong next; } job;
static void *pworker(void *a)
{
    job *j = a;
    for (int64_t i; (i = atomic_fetch_add(&j->next, 1)) < j->n;) j->fn(j->ctx, i);
    return nullptr;
}
static void par(int64_t n, void (*fn)(void *, int64_t), void *ctx)
{
    job j = {fn, ctx, n, 0};
    pthread_t t[64];
    const int k = n < nthreads() ? (int)n : nthreads();
    for (int i = 1; i < k; i++) pthread_create(&t[i], nullptr, pworker, &j);
    pworker(&j);
    for (int i = 1; i < k; i++) pthread_join(t[i], nullptr);
}

/* ---- memory: refuse to start when the machine would be left with less than KEEP available ---- */
static int64_t mem_available(const char *meminfo)   /* bytes, -1 if unknown */
{
    FILE *f = fopen(meminfo, "r");
    char l[256];
    long long kb = -1;
    while (f && fgets(l, sizeof l, f)) if (sscanf(l, "MemAvailable: %lld kB", &kb) == 1) break;
    if (f) fclose(f);
    return kb < 0 ? -1 : kb * 1024;
}
/* host bytes of the data side: per loader thread one box being read (ct and distances padded by R_void <= 9, then ct, kind, ink, dep), the
   windows in flight (ct, set, weight; queue + consumer), the zarr chunk cache and the tables */
static int64_t mem_need(const int n[3], int loaders)
{
    const int64_t V = (int64_t)n[0] * n[1] * n[2], PV = (int64_t)(n[0] + 18) * (n[1] + 18) * (n[2] + 18);
    return loaders * (2 * PV + 4 * V) + (loaders + 2) * 3 * V + ZCACHE + ((int64_t)1 << 30);
}
/* what this process's control group still allows: the least of memory.max - memory.current over the group named in `self`
   (/proc/self/cgroup, the "0::/path" line of cgroup v2) and each group above it under `root` (/sys/fs/cgroup); -1 when none of them
   has a limit ("max") or nothing can be read. A limit is a wall of its own: past it this process is killed whatever the machine has. */
static int64_t cgroup_headroom(const char *self, const char *root)
{
    char l[4096], path[4096] = "", p[8300];
    FILE *f = fopen(self, "r");
    while (f && fgets(l, sizeof l, f))
        if (!strncmp(l, "0::/", 4)) { l[strcspn(l, "\n")] = 0; snprintf(path, sizeof path, "%s", l + 3); break; }
    if (f) fclose(f);
    int64_t room = -1;
    for (size_t n = strlen(path); n > 0;) {   /* "/a/b/c", "/a/b", "/a" */
        long long mx = -1, cur = -1;
        snprintf(p, sizeof p, "%s%s/memory.max", root, path);
        if ((f = fopen(p, "r"))) { if (fscanf(f, "%lld", &mx) != 1) mx = -1; fclose(f); }   /* "max": no number, no limit */
        snprintf(p, sizeof p, "%s%s/memory.current", root, path);
        if ((f = fopen(p, "r"))) { if (fscanf(f, "%lld", &cur) != 1) cur = -1; fclose(f); }
        if (mx >= 0 && cur >= 0) { const int64_t r = mx > cur ? mx - cur : 0; room = room < 0 || r < room ? r : room; }
        while (n > 0 && path[n - 1] != '/') n--;
        if (n > 0) path[--n] = 0;
    }
    return room;
}
/* the machine must keep KEEP available after this process has what it needs, and the process must fit under its group's limit */
static int mem_refuse2(int64_t need, int64_t avail, int64_t room)
{
    if (avail >= 0 && avail - need >= KEEP && (room < 0 || need <= room)) return 0;
    if (room >= 0 && need > room) {
        fprintf(stderr, "data: refused: this process needs about %.1f GB of host RAM and its control group allows %.1f GB more (memory.max less "
                "memory.current): it would be killed; raise the limit or use fewer loaders / a smaller window\n", need / 1e9, room / 1e9);
        return 1;
    }
    fprintf(stderr, "data: refused: this process needs about %.1f GB of host RAM, MemAvailable is %.1f GB, and at least %.0f GB must stay available "
            "for the rest of the machine; wait for other jobs or use fewer loaders / a smaller window\n", need / 1e9, avail / 1e9, KEEP / 1e9);
    return 1;
}
static int mem_refuse(int64_t need, int64_t avail) { return mem_refuse2(need, avail, -1); }

/* ---- targets ---- */
/* a box of the sample read through zarr (zero outside the sample) with its target kinds. The squared distance to the nearest material voxel
   (CT >= T_void), truncated at (R_void + 1)^2, by an exact separable min-plus over |k| <= R on the box padded by R on every side: the same
   kinds as the transform over the whole sample (only distances <= R_void^2 decide a kind, and those come from within the padding) */
typedef struct { int64_t lo[3], m[3]; uint8_t *ct, *kind, *ink, *dep; } box;
static void box_free(box *b) { free(b->ct), free(b->kind), free(b->ink), free(b->dep); }

typedef struct { const sample *s; const uint8_t *ct; uint8_t *d; int64_t P[3]; int ax; } edt_ctx;
static void edt_x(void *c_, int64_t zy)
{
    const edt_ctx *c = c_;
    const int64_t X = c->P[2], R1 = c->s->rvoid + 1;
    const uint8_t *ct = c->ct + zy * X;
    uint8_t *d = c->d + zy * X;
    int64_t last = -R1;
    for (int64_t x = 0; x < X; x++) { if (ct[x] >= c->s->tvoid) last = x; d[x] = (uint8_t)(x - last < R1 ? x - last : R1); }
    last = X - 1 + R1;
    for (int64_t x = X - 1; x >= 0; x--) {
        if (ct[x] >= c->s->tvoid) last = x;
        const int64_t e = last - x < d[x] ? last - x : d[x];
        d[x] = (uint8_t)(e * e);
    }
}
/* along y (one z plane, i = z) or z (one y row of planes, i = y): rows of X contiguous voxels, L rows at stride st */
static void edt_yz(void *c_, int64_t i)
{
    const edt_ctx *c = c_;
    const int64_t *P = c->P, X = P[2], L = P[c->ax], st = c->ax == 1 ? X : P[1] * X, R = c->s->rvoid, cap = (R + 1) * (R + 1);
    uint8_t *base = c->d + (c->ax == 1 ? i * P[1] * X : i * X), *t = malloc((size_t)L * X);
    for (int64_t l = 0; l < L; l++) memcpy(t + l * X, base + l * st, X);
    for (int64_t l = 0; l < L; l++) {
        uint8_t *o = base + l * st;
        for (int64_t x = 0; x < X; x++) o[x] = (uint8_t)cap;
        for (int64_t k = -R; k <= R; k++) {
            if (l + k < 0 || l + k >= L) continue;
            const uint8_t *q = t + (l + k) * X;
            /* a running minimum in 8 bits, saturating, so that it is byte lanes (0.12 ns a voxel; 0.56 as a 64-bit compare and
               a conditional store). The same result: R <= 9 (load), so k * k <= 81 and o starts at cap <= 100; a sum above
               255 could never be below that, and 255 is not either. */
            const unsigned kk = (unsigned)(k * k);
            for (int64_t x = 0; x < X; x++) {
                const unsigned s = q[x] + kk;
                const uint8_t v = (uint8_t)(s > 255 ? 255 : s);
                o[x] = v < o[x] ? v : o[x];
            }
        }
    }
    free(t);
}
typedef struct { const sample *s; const uint8_t *cp, *d; box *b; } kind_ctx;
static void kind_row(void *c_, int64_t zy)   /* row (z, y) of the box: kinds from the padded CT and distances */
{
    const kind_ctx *c = c_;
    const sample *s = c->s;
    const box *b = c->b;
    const int64_t R = s->rvoid, *m = b->m, P1 = m[1] + 2 * R, P2 = m[2] + 2 * R, z = zy / m[1], y = zy % m[1];
    const int64_t pb = ((z + R) * P1 + y + R) * P2 + R, ob = zy * m[2], b2 = 4 * s->band[0] - 2, b3 = 4 * s->band[1] + 1;
    const int R2 = s->rvoid * s->rvoid;
    for (int64_t x = 0; x < m[2]; x++) {
        const int ct = c->cp[pb + x], ink = b->ink[ob + x], dep = b->dep[ob + x], q = dep - LABEL_DEP0;
        b->ct[ob + x] = (uint8_t)ct;
        b->kind[ob + x] = !ct ? T_IGN
                        : ink != LABEL_UNK && dep && q >= b2 && q <= b3 ? (ink == LABEL_INK ? T_INK : T_PAP)
                        : ct < s->tvoid ? (c->d[pb + x] > R2 ? T_VOID : T_IGN)
                        : T_MAT;
    }
}
static void box_read(const sample *s, const int64_t lo[3], const int64_t m[3], box *b)
{
    const int64_t R = s->rvoid, plo[3] = {lo[0] - R, lo[1] - R, lo[2] - R}, P[3] = {m[0] + 2 * R, m[1] + 2 * R, m[2] + 2 * R};
    const size_t V = (size_t)m[0] * m[1] * m[2];
    *b = (box){.lo = {lo[0], lo[1], lo[2]}, .m = {m[0], m[1], m[2]}, .ct = malloc(V), .kind = malloc(V), .ink = malloc(V), .dep = malloc(V)};
    uint8_t *cp = malloc((size_t)P[0] * P[1] * P[2]), *d = malloc((size_t)P[0] * P[1] * P[2]);
    if (zarr_read(s->z[0], plo, P, cp) || zarr_read(s->z[1], lo, m, b->ink) || zarr_read(s->z[2], lo, m, b->dep)) {
        fprintf(stderr, "data: %s: read failed\n", s->id);
        exit(1);
    }
    edt_ctx e = {s, cp, d, {P[0], P[1], P[2]}, 0};
    par(P[0] * P[1], edt_x, &e);
    e.ax = 1, par(P[0], edt_yz, &e);
    e.ax = 0, par(P[1], edt_yz, &e);
    kind_ctx k = {s, cp, d, b};
    par(m[0] * m[1], kind_row, &k);
    free(cp), free(d);
}

/* ---- the streaming pass: the labelled box, the hold-out, per-block kind counts and the evaluation tiles, once per sample (cached) ---- */
typedef struct { sample *s; const uint8_t *ink; int64_t z0, *hist[3]; pthread_mutex_t mu; } lab_ctx;
static void lab_plane(void *c_, int64_t z)   /* plane z0 + z: labelled box and ink voxels per coordinate */
{
    lab_ctx *c = c_;
    sample *s = c->s;
    const int64_t *S = s->S;
    int64_t *h = calloc(S[1] + S[2], 8), lo[3] = {S[0], S[1], S[2]}, hi[3] = {0, 0, 0}, nz = 0, any = 0;
    for (int64_t y = 0; y < S[1]; y++)
        for (int64_t x = 0; x < S[2]; x++) {
            const uint8_t v = c->ink[(z * S[1] + y) * S[2] + x];
            if (v == LABEL_UNK) continue;
            lo[1] = y < lo[1] ? y : lo[1], hi[1] = y + 1 > hi[1] ? y + 1 : hi[1], lo[2] = x < lo[2] ? x : lo[2], hi[2] = x + 1 > hi[2] ? x + 1 : hi[2];
            any = 1;
            if (v == LABEL_INK) h[y]++, h[S[1] + x]++, nz++;
        }
    pthread_mutex_lock(&c->mu);
    if (any) {
        const int64_t gz = c->z0 + z;
        lo[0] = gz, hi[0] = gz + 1;
        for (int a = 0; a < 3; a++) s->lab_lo[a] = lo[a] < s->lab_lo[a] ? lo[a] : s->lab_lo[a], s->lab_hi[a] = hi[a] > s->lab_hi[a] ? hi[a] : s->lab_hi[a];
        c->hist[0][gz] += nz;
        for (int64_t i = 0; i < S[1]; i++) c->hist[1][i] += h[i];
        for (int64_t i = 0; i < S[2]; i++) c->hist[2][i] += h[S[1] + i];
    }
    pthread_mutex_unlock(&c->mu);
    free(h);
}
/* evaluation tiles: crops of ec voxels stepping over the evaluation zone (a test sample: all of it; a training sample: none) within the labelled
   box (tlo..thi), kept if they hold labelled band voxels; nt tiles per axis */
typedef struct { int64_t tlo[3], thi[3], nt[3]; } tgrid;
static void tile_grid(const sample *s, tgrid *g)
{
    for (int a = 0; a < 3; a++) g->tlo[a] = s->lab_lo[a], g->thi[a] = s->lab_hi[a];
    g->tlo[s->ax] = s->hold_lo > g->tlo[s->ax] ? s->hold_lo : g->tlo[s->ax];
    g->thi[s->ax] = s->hold_hi < g->thi[s->ax] ? s->hold_hi : g->thi[s->ax];
    for (int a = 0; a < 3; a++) g->nt[a] = g->thi[a] > g->tlo[a] ? (g->thi[a] - g->tlo[a] + s->ec[a] - 1) / s->ec[a] : 0;
}
typedef struct { sample *s; const box *b; const tgrid *g; _Atomic uint8_t *flag; int64_t bz0; } count_ctx;
static void count_block(void *c_, int64_t i)   /* block i of the slab: training-zone kind counts; band voxels mark their tile */
{
    const count_ctx *c = c_;
    sample *s = c->s;
    const box *b = c->b;
    const int64_t *S = s->S, bz = c->bz0 + i / (s->bn[1] * s->bn[2]), by = i / s->bn[2] % s->bn[1], bx = i % s->bn[2], *g0 = c->g->tlo, *g1 = c->g->thi;
    int32_t *o = s->bc[(bz * s->bn[1] + by) * s->bn[2] + bx];
    for (int64_t z = bz * BS; z < (bz + 1) * BS && z < S[0]; z++)
        for (int64_t y = by * BS; y < (by + 1) * BS && y < S[1]; y++)
            for (int64_t x = bx * BS; x < (bx + 1) * BS && x < S[2]; x++) {
                const int64_t p[3] = {z, y, x};
                const int k = b->kind[((z - b->lo[0]) * S[1] + y) * S[2] + x];
                if (p[s->ax] < s->ex_lo || p[s->ax] >= s->ex_hi) o[k]++;
                if ((k == T_INK || k == T_PAP) && z >= g0[0] && z < g1[0] && y >= g0[1] && y < g1[1] && x >= g0[2] && x < g1[2])
                    atomic_store_explicit(&c->flag[(((z - g0[0]) / s->ec[0]) * c->g->nt[1] + (y - g0[1]) / s->ec[1]) * c->g->nt[2] + (x - g0[2]) / s->ec[2]], 1,
                                          memory_order_relaxed);
            }
}
static int stream(sample *s)
{
    const int64_t *S = s->S, P = S[1] * S[2];
    uint8_t *ink = malloc(SLAB * P);
    int64_t *hist[3] = {calloc(S[0], 8), calloc(S[1], 8), calloc(S[2], 8)};
    for (int a = 0; a < 3; a++) s->lab_lo[a] = S[a], s->lab_hi[a] = 0;
    lab_ctx L = {s, ink, 0, {hist[0], hist[1], hist[2]}, PTHREAD_MUTEX_INITIALIZER};
    int bad = 0;
    for (int64_t z0 = 0; !bad && z0 < S[0]; z0 += SLAB) {
        const int64_t nz = S[0] - z0 < SLAB ? S[0] - z0 : SLAB;
        L.z0 = z0;
        if (!(bad = zarr_read(s->z[1], (int64_t[3]){z0, 0, 0}, (int64_t[3]){nz, S[1], S[2]}, ink))) par(nz, lab_plane, &L);
    }
    free(ink);
    if (bad) { fprintf(stderr, "data: %s: read failed\n", s->id); return -1; }
    if (s->lab_hi[0] <= s->lab_lo[0]) { fprintf(stderr, "data: %s: no labelled voxels\n", s->id); return -1; }
    int64_t ext = 0;
    for (int a = 0; a < 3; a++) if (s->lab_hi[a] - s->lab_lo[a] > ext) ext = s->lab_hi[a] - s->lab_lo[a], s->ax = a;
    s->hold_lo = s->ex_lo = 0, s->hold_hi = s->ex_hi = s->test ? S[s->ax] : 0;   /* test: all of it evaluated, none trained on; train: the reverse */
    for (int a = 0; a < 3; a++) free(hist[a]);
    tgrid g;
    tile_grid(s, &g);
    _Atomic uint8_t *flag = calloc(g.nt[0] * g.nt[1] * g.nt[2] + 1, 1);
    const int64_t nb = s->bn[0] * s->bn[1] * s->bn[2];
    s->bc = calloc(nb, sizeof *s->bc);
    for (int64_t z0 = 0; z0 < S[0]; z0 += SLAB) {
        box b;
        box_read(s, (int64_t[3]){z0, 0, 0}, (int64_t[3]){S[0] - z0 < SLAB ? S[0] - z0 : SLAB, S[1], S[2]}, &b);
        count_ctx c = {s, &b, &g, flag, z0 / BS};
        par((b.m[0] + BS - 1) / BS * s->bn[1] * s->bn[2], count_block, &c);
        box_free(&b);
    }
    for (int64_t t = 0; t < g.nt[0] * g.nt[1] * g.nt[2]; t++) {
        if (!flag[t]) continue;
        s->to = realloc(s->to, (s->nto + 1) * sizeof *s->to);
        const int64_t ti[3] = {t / (g.nt[1] * g.nt[2]), t / g.nt[2] % g.nt[1], t % g.nt[2]};
        for (int a = 0; a < 3; a++) s->to[s->nto][a] = g.tlo[a] + ti[a] * s->ec[a];
        s->nto++;
    }
    free(flag);
    return 0;
}

/* the cache beside the sample ("X.zarr" -> "X.sampler", "X.test.sampler" when it is a test sample): keyed by the sample's attributes, the size and time of every file of its arrays,
   the hold-out mode, the evaluation crop and the cache format */
static _Thread_local uint64_t dsig;
static _Thread_local size_t droot;
static int dsig_cb(const char *p, const struct stat *st, int type, struct FTW *)
{
    if (type != FTW_F) return 0;
    uint64_t h = crc32(0, (const Bytef *)p + droot, (uInt)strlen(p + droot)) ^ (uint64_t)st->st_size << 32;
    h ^= rng(&(uint64_t){(uint64_t)st->st_mtim.tv_sec * 1000000000ull + (uint64_t)st->st_mtim.tv_nsec});
    dsig += rng(&h);   /* a sum: independent of the walk order */
    return 0;
}
static uint64_t cache_key(const sample *s, const char *path)
{
    char p[1100];
    uint64_t k = CACHE_V;
    for (int a = 0; a < 3; a++) {
        snprintf(p, sizeof p, "%s/%s", path, (const char *[]){"ct", "ink", "dep"}[a]);
        dsig = 0, droot = strlen(path);
        nftw(p, dsig_cb, 16, FTW_PHYS);
        k = rng(&k) ^ dsig;
    }
    const int64_t v[] = {s->crc, s->test, s->ec[0], s->ec[1], s->ec[2], s->tvoid, s->rvoid, s->band[0], s->band[1], BS, SPLIT_MODE};
    for (size_t i = 0; i < sizeof v / sizeof *v; i++) k = rng(&k) ^ (uint64_t)v[i];
    return k;
}
/* one file per way a sample is opened: a training sample's X.sampler, a test sample's X.test.sampler (its hold-out is the whole
   sample, so its tables are others). One file for both made each kind of run rebuild the other's, a streaming pass every time. */
static void cache_name(const char *path, int test, char *f, size_t n)
{
    snprintf(f, n, "%s", path);
    size_t l = strlen(f);
    while (l > 1 && f[l - 1] == '/') f[--l] = 0;
    if (l > 5 && !strcmp(f + l - 5, ".zarr")) f[l - 5] = 0;
    strncat(f, test ? ".test.sampler" : ".sampler", n - strlen(f) - 1);
}
typedef struct { uint8_t *p; size_t n, cap; } buf;
static void put(buf *b, const void *d, size_t n)
{
    if (b->n + n > b->cap) b->cap = 2 * (b->n + n), b->p = realloc(b->p, b->cap);
    memcpy(b->p + b->n, d, n), b->n += n;
}
static int get(const uint8_t **p, const uint8_t *e, void *d, size_t n)
{
    if ((size_t)(e - *p) < n) return -1;
    memcpy(d, *p, n), *p += n;
    return 0;
}
static int cache_save(const sample *s, const char *f, uint64_t key)
{
    buf b = {};
    const int64_t nb = s->bn[0] * s->bn[1] * s->bn[2], h[] = {s->ax, s->hold_lo, s->hold_hi, s->ex_lo, s->ex_hi, s->lab_lo[0], s->lab_lo[1], s->lab_lo[2],
                                                               s->lab_hi[0], s->lab_hi[1], s->lab_hi[2], nb, s->nto};
    put(&b, "ULTRASMP", 8), put(&b, &key, 8), put(&b, h, sizeof h), put(&b, s->cnt, sizeof s->cnt), put(&b, s->bc, nb * sizeof *s->bc);
    put(&b, s->to, s->nto * sizeof *s->to);
    const uint32_t crc = (uint32_t)crc32(0, b.p, (uInt)b.n);
    put(&b, &crc, 4);
    char t[1200];
    snprintf(t, sizeof t, "%s.%d.tmp", f, (int)getpid());
    FILE *o = fopen(t, "wb");
    int bad = !o || fwrite(b.p, 1, b.n, o) != b.n;
    bad |= o && fclose(o);
    bad = bad || rename(t, f);
    if (bad) unlink(t), fprintf(stderr, "data: %s: cannot write the sampler cache %s (continuing without it)\n", s->id, f);
    free(b.p);
    return bad;
}
static int cache_load(sample *s, const char *f, uint64_t key)
{
    uint8_t *raw;
    const int64_t n = http_get(f, &raw);
    if (n < 0) return -1;
    const uint8_t *p = raw, *e = raw + n - 4;
    uint64_t k;
    int64_t h[13];
    uint32_t crc;
    int bad = n < 20 || memcmp(raw, "ULTRASMP", 8) || (memcpy(&crc, e, 4), crc != (uint32_t)crc32(0, raw, (uInt)(n - 4)));
    p += 8;
    bad = bad || get(&p, e, &k, 8) || k != key || get(&p, e, h, sizeof h) || h[11] != s->bn[0] * s->bn[1] * s->bn[2] || get(&p, e, s->cnt, sizeof s->cnt);
    if (!bad) {
        s->ax = (int)h[0], s->hold_lo = h[1], s->hold_hi = h[2], s->ex_lo = h[3], s->ex_hi = h[4];
        for (int a = 0; a < 3; a++) s->lab_lo[a] = h[5 + a], s->lab_hi[a] = h[8 + a];
        s->bc = malloc(h[11] * sizeof *s->bc), s->nto = h[12], s->to = malloc((h[12] + 1) * sizeof *s->to);
        bad = get(&p, e, s->bc, h[11] * sizeof *s->bc) || get(&p, e, s->to, h[12] * sizeof *s->to) || p != e;
    }
    free(raw);
    if (bad) free(s->bc), free(s->to), s->bc = nullptr, s->to = nullptr, s->nto = 0, memset(s->cnt, 0, sizeof s->cnt);
    return bad ? -1 : 0;
}

/* ---- opening a sample ---- */
static char *str(const json *j, const char *k) { const char *v = json_str(json_get(j, k), nullptr); return v ? strdup(v) : nullptr; }
static int load(const char *path, int test, const int n[3], sample *s)
{
    *s = (sample){.test = test};
    json *a = zarr_attrs(path);
    if (!a) { fprintf(stderr, "data: %s: no group attributes\n", path); return -1; }
    s->source = str(a, "source_url");
    s->voxel_um = json_num(json_get(a, "voxel_size_um"), 0);
    s->mm2 = json_num(json_get(a, "labelled_mm2"), 0);
    s->tvoid = (int)json_num(json_get(a, "void_below"), -1);
    s->rvoid = (int)json_num(json_get(a, "void_radius"), -1);
    s->air = json_num(json_get(a, "scan_air"), NAN), s->pap = json_num(json_get(a, "scan_papyrus"), NAN);
    s->noise = json_num(json_get(a, "scan_noise"), NAN), s->blur = json_num(json_get(a, "scan_blur"), NAN);
    const json *b = json_get(a, "box_level0"), *bd = json_get(a, "band");
    const int hasbox = b && b->n == 3, hasband = bd && bd->n == 2;
    for (int i = 0; i < 6 && hasbox; i++) s->box[i] = json_num(json_at(json_at(b, i / 2), i % 2), 0);
    for (int i = 0; i < 2 && hasband; i++) s->band[i] = (int)json_num(json_at(bd, i), 0);
    json_free(a);
    if (s->source) {   /* the object is the path component before "/volumes/" */
        const char *v = strstr(s->source, "/volumes/");
        if (v) {
            const char *e = v;
            while (e > s->source && e[-1] != '/') e--;
            s->object = strndup(e, v - e);
        }
    }
    char why[200];
    if (!s->source || !*s->source) { fprintf(stderr, "data: %s: refused, no \"source_url\" attribute (provenance is required)\n", path); return -1; }
    if (data_guard(s->source, hasbox ? s->box : nullptr, why, sizeof why)) { fprintf(stderr, "data: %s: refused: %s\n", path, why); return -1; }
    if (!esrf(s->source) && !dls(s->source)) {
        fprintf(stderr, "data: %s: refused, %s is neither an ESRF BM18 2025-2026 volume nor a resampled DLS fragment store\n", path, s->source);
        return -1;
    }
    if (s->tvoid < 1 || s->rvoid < 0 || s->rvoid > 9 || !hasband || s->band[1] < s->band[0] ||
        !fp_isfinite(s->air) || !fp_isfinite(s->pap) || !fp_isfinite(s->noise) || !fp_isfinite(s->blur) ||   /* NaN: the attribute is absent */
        s->pap <= s->air || s->noise < 0 || s->blur < 0) {
        fprintf(stderr, "data: %s: no void_below / void_radius / scan_* attributes (ultra target) or no band (ultra audit)\n", path);
        return -1;
    }
    if (!(s->voxel_um > 0)) { fprintf(stderr, "data: %s: no voxel_size_um attribute\n", path); return -1; }
    const char *sl = strrchr(path, '/');
    snprintf(s->id, sizeof s->id, "%s", sl && sl[1] ? sl + 1 : path);
    char f[1100];
    uint8_t *raw;
    snprintf(f, sizeof f, "%s/.zattrs", path);
    const int64_t rn = http_get(f, &raw);
    s->crc = rn < 0 ? 0 : (uint32_t)crc32(crc32(0, nullptr, 0), raw, (uInt)rn);
    if (rn >= 0) free(raw);
    for (int k = 0; k < 3; k++) {
        snprintf(f, sizeof f, "%s/%s", path, (const char *[]){"ct", "ink", "dep"}[k]);
        if (!(s->z[k] = zarr_open(f, nullptr, 0))) { fprintf(stderr, "data: %s: cannot open array %s\n", path, f); return -1; }
        for (int d = 0; d < 3; d++) {
            if (!k) s->S[d] = zarr_shape(s->z[0])[d];
            if (zarr_shape(s->z[k])[d] != s->S[d]) { fprintf(stderr, "data: %s: array shapes differ\n", path); return -1; }
        }
    }
    /* the inference crop (NETSPEC 5: 2.5 mm, the largest multiple of 8 voxels within it: 288 at 8.64 um, 264 at 9.362 um) on a window padded to
       a multiple of 32; tests with a smaller training window use that */
    const int crop = 8 * (int)floor(2500 / (8 * s->voxel_um)), side = (crop + 31) / 32 * 32;
    for (int a = 0; a < 3; a++) s->ec[a] = side <= n[a] ? crop : n[a], s->en[a] = side <= n[a] ? side : n[a];
    for (int a = 0; a < 3; a++) s->bn[a] = (s->S[a] + BS - 1) / BS;
    cache_name(path, s->test, f, sizeof f);
    const uint64_t key = cache_key(s, path);
    if (!cache_load(s, f, key)) return 0;
    const double t0 = now();
    if (stream(s)) return -1;
    const int64_t nb = s->bn[0] * s->bn[1] * s->bn[2];
    for (int64_t i = 0; i < nb; i++) for (int k = 0; k < T_N; k++) s->cnt[k] += s->bc[i][k];
    fprintf(stderr, "data: %s: streaming pass %.1f s, cached in %s\n", s->id, now() - t0, f);
    cache_save(s, f, key);
    return 0;
}

static void sfree(sample *s)
{
    for (int k = 0; k < 3; k++) zarr_close(s->z[k]);
    free(s->object), free(s->source), free(s->bc), free(s->to);
}
void data_close(data *d)
{
    if (!d) return;
    for (int i = 0; i < d->ns; i++) sfree(&d->s[i]);
    free(d->s), free(d->ev), free(d->cum), free(d);
}

data *data_open(const cfg *c, const int n[3])
{
    for (int a = 0; a < 3; a++) if (n[a] < 32 || n[a] % 32) { fprintf(stderr, "data: window sides must be multiples of 32\n"); return nullptr; }
    if (mem_refuse2(mem_need(n, c->loaders), mem_available("/proc/meminfo"), cgroup_headroom("/proc/self/cgroup", "/sys/fs/cgroup"))) return nullptr;
    zarr_cache_cap(ZCACHE);
    data *d = calloc(1, sizeof *d);
    d->c = c;
    memcpy(d->n, n, sizeof d->n);
    d->s = calloc(c->nsamples ? c->nsamples : 1, sizeof *d->s);
    for (int i = 0; i < c->nsamples; i++) {
        const int r = load(c->samples[i].path, c->samples[i].test, n, &d->s[d->ns]);
        d->ns++;
        if (r) { data_close(d); return nullptr; }
        for (int k = 0; k < T_N; k++) d->cnt[k] += d->s[i].cnt[k];
    }
    /* class weights: inverse kind frequency in the training zones, the rarest supervised kind at 255 */
    double mn = DBL_MAX;
    for (int k = T_VOID; k <= T_MAT; k++) if (d->cnt[k] > 0 && d->cnt[k] < mn) mn = d->cnt[k];
    for (int k = T_VOID; k <= T_MAT; k++) d->cw[k] = d->cnt[k] > 0 ? 255 * mn / d->cnt[k] : 0;
    for (int i = 0; i < d->ns; i++) d->s[i].b0 = d->nb, d->nb += d->s[i].bn[0] * d->s[i].bn[1] * d->s[i].bn[2];
    d->cum = malloc((d->nb ? d->nb : 1) * sizeof *d->cum);
    double acc = 0;
    for (int i = 0; i < d->ns; i++)
        for (int64_t b = 0; b < d->s[i].bn[0] * d->s[i].bn[1] * d->s[i].bn[2]; b++) {
            for (int k = T_VOID; k <= T_MAT; k++) acc += d->cw[k] * d->s[i].bc[b][k];
            d->cum[d->s[i].b0 + b] = acc;
        }
    if (!(acc > 0)) { fprintf(stderr, "data: no supervised voxels in the training zones\n"); data_close(d); return nullptr; }
    for (int i = 0; i < d->ns; i++)
        for (int64_t t = 0; t < d->s[i].nto; t++) {
            d->ev = realloc(d->ev, (d->ne + 1) * sizeof *d->ev);
            d->ev[d->ne].s = i, memcpy(d->ev[d->ne++].o, d->s[i].to[t], sizeof d->ev->o);
        }
    return d;
}
const double *data_class_weight(const data *d) { return d->cw; }
const double *data_kind_count(const data *d) { return d->cnt; }
int data_neval(const data *d) { return d->ne; }

char *data_manifest(const data *d)
{
    char *out = malloc(4096 * (d->ns + 2));
    size_t len = 0;
    for (int i = 0; i < d->ns; i++) {
        const sample *s = &d->s[i];
        char split[160];
        if (s->test) snprintf(split, sizeof split, "test (whole sample)");
        else snprintf(split, sizeof split, "train (whole labelled extent)");
        len += snprintf(out + len, 4096, "sample\t%s\t%08x\t%s\t%s\t%.2000s\t%g\t%.0f:%.0f %.0f:%.0f %.0f:%.0f\t%g\n"
                        "target\t%s\tt_void %d\tr_void %d\tband %d %d\tair %g\tpapyrus %g\tnoise %g\tblur %g\n",
                        s->id, s->crc, split, s->object ? s->object : "?", s->source, s->voxel_um, s->box[0], s->box[1], s->box[2], s->box[3], s->box[4],
                        s->box[5], s->mm2, s->id, s->tvoid, s->rvoid, s->band[0], s->band[1], s->air, s->pap, s->noise, s->blur);
    }
    len += snprintf(out + len, 4096, "class_weight %.6g %.6g %.6g %.6g\nwindow %d %d %d\naugment", d->cw[T_VOID], d->cw[T_PAP], d->cw[T_INK], d->cw[T_MAT],
                    d->n[0], d->n[1], d->n[2]);
    for (int k = 0; k < 6; k++)
        len += snprintf(out + len, 4096, " %s %g %g", (const char *[]){"radial_air", "radial_papyrus", "z_air", "z_papyrus", "noise", "blur"}[k], AUG[k][0], AUG[k][1]);
    snprintf(out + len, 4096, "\n");
    return out;
}

/* ---- windows ---- */
static const int perms[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};

/* output window n (output axis a reads source axis perms[perm][a], reversed if bit a of flip) of the box b (read at the source box at o of
   the output extent lim <= n): ct and kind, zero (mask) outside the sample and at output positions >= lim; kinds only inside (inside = 1) or
   only outside (0) the zone [zlo, zhi) along the sample's axis, T_OUT elsewhere; ext: ink / dep too (128 / 0 outside the zone) */
static void gather(const sample *s, const box *b, const int n[3], const int lim[3], int perm, int flip, int64_t zlo, int64_t zhi, int inside, int ext, win *w)
{
    const size_t V = (size_t)n[0] * n[1] * n[2];
    w->ct = calloc(V, 1), w->kind = calloc(V, 1);
    if (ext) w->ink = malloc(V), memset(w->ink, LABEL_UNK, V), w->dep = calloc(V, 1);
    memcpy(w->n, n, sizeof w->n);
    const int *P = perms[perm];
    const int64_t *S = s->S, st[3] = {b->m[1] * b->m[2], b->m[2], 1};
    int64_t base[3];
    int dir[3], za = 0;
    for (int a = 0; a < 3; a++) dir[a] = flip >> a & 1 ? -1 : 1, base[a] = b->lo[P[a]] + (dir[a] < 0 ? lim[a] - 1 : 0), za = P[a] == s->ax ? a : za;
    for (int i0 = 0; i0 < lim[0]; i0++) {
        const int64_t c0 = base[0] + dir[0] * i0;
        if (c0 < 0 || c0 >= S[P[0]]) continue;
        for (int i1 = 0; i1 < lim[1]; i1++) {
            const int64_t c1 = base[1] + dir[1] * i1;
            if (c1 < 0 || c1 >= S[P[1]]) continue;
            const int64_t rb = (c0 - b->lo[P[0]]) * st[P[0]] + (c1 - b->lo[P[1]]) * st[P[1]];
            const size_t ob = ((size_t)i0 * n[1] + i1) * n[2];
            const int rz = za == 0 ? (c0 >= zlo && c0 < zhi) == inside : za == 1 ? (c1 >= zlo && c1 < zhi) == inside : 1;
            for (int i2 = 0; i2 < lim[2]; i2++) {
                const int64_t c2 = base[2] + dir[2] * i2;
                if (c2 < 0 || c2 >= S[P[2]]) continue;
                const int64_t sv = rb + (c2 - b->lo[P[2]]) * st[P[2]];
                w->ct[ob + i2] = b->ct[sv];
                if (!rz || (za == 2 && (c2 >= zlo && c2 < zhi) != inside)) { w->kind[ob + i2] = T_OUT; continue; }
                w->kind[ob + i2] = b->kind[sv];
                if (ext) w->ink[ob + i2] = b->ink[sv], w->dep[ob + i2] = b->dep[sv];
            }
        }
    }
}
static void cut(const sample *s, const int64_t o[3], const int n[3], const int lim[3], int perm, int flip, int64_t zlo, int64_t zhi, int inside, int ext, win *w)
{
    int64_t m[3];
    for (int a = 0; a < 3; a++) m[perms[perm][a]] = lim[a];
    box b;
    box_read(s, o, m, &b);
    gather(s, &b, n, lim, perm, flip, zlo, zhi, inside, ext, w);
    box_free(&b);
}

/* training window i: sample and block by weight mass, the window placed uniformly around the block, one of the 48 cube symmetries; za: the
   output axis that reads the sample's z */
static uint64_t draw(const data *d, uint64_t i, win *w, int *za)
{
    uint64_t r = d->c->seed * 0x9e3779b97f4a7c15ull ^ i * 0xd6e8feb86659fd93ull;
    r = rng(&r) ^ i;
    const double u = unif(&r) * d->cum[d->nb - 1];
    int64_t lo = 0, hi = d->nb - 1;
    while (lo < hi) { const int64_t m = (lo + hi) / 2; if (d->cum[m] > u) hi = m; else lo = m + 1; }
    int si = d->ns - 1;
    while (d->s[si].b0 > lo) si--;
    const sample *s = &d->s[si];
    const int64_t b = lo - s->b0, bp[3] = {b / (s->bn[1] * s->bn[2]) * BS, b / s->bn[2] % s->bn[1] * BS, b % s->bn[2] * BS};
    const int perm = (int)(rng(&r) % 6), flip = (int)(rng(&r) % 8);
    int m[3];
    int64_t o[3];
    for (int a = 0; a < 3; a++) m[perms[perm][a]] = d->n[a];
    for (int a = 0; a < 3; a++) o[a] = bp[a] + BS - m[a] + (int64_t)(rng(&r) % (uint64_t)(m[a] - BS + 1));
    for (int a = 0; a < 3; a++) if (!perms[perm][a]) *za = a;
    *w = (win){.sample = si};
    cut(s, o, d->n, d->n, perm, flip, s->ex_lo, s->ex_hi, 0, 0, w);
    return r;
}

/* ---- intensity augmentation of a training window's ct (NETSPEC 6: ranges measured by ultra norm), deterministic from the window's stream ----
   The scan's levels are moved by two smooth linear ramps, each changing by a drawn amount across the window: "radial" along a random direction
   with the air and papyrus changes drawn from the radial ranges, "z" along the axis that was the sample's z with the z drift ranges (the whole
   scan's change put across one window: the ranges are upper bounds, docs/NORM.md); grey values between air and papyrus move by the interpolated
   amount (clamped outside). Then blur and white noise are added up to totals drawn from the corpus ranges (nothing when the scan already has
   more). Mask voxels (0) stay 0, the blur ignores them (normalised convolution), a real voxel never becomes 0. */
typedef struct { double dr[2], dz[2], u[3], sb, sn; uint64_t h; } augp;
static void aug_draw(const sample *s, uint64_t r, augp *p)
{
    uint64_t h = r ^ 0xa0761d6478bd642full;
    double x[6];
    for (int k = 0; k < 6; k++) x[k] = AUG[k][0] + (AUG[k][1] - AUG[k][0]) * unif(&h);
    const double uz = 2 * unif(&h) - 1, ph = 2 * M_PI * unif(&h), ur = sqrt(1 - uz * uz);
    *p = (augp){.dr = {x[0], x[1]}, .dz = {x[2], x[3]}, .u = {uz, ur * cos(ph), ur * sin(ph)}, .sn = sqrt(fmax(x[4] * x[4] - s->noise * s->noise, 0)),
                .sb = sqrt(fmax(x[5] * x[5] - s->blur * s->blur, 0)), .h = rng(&h)};
}
typedef struct { uint16_t *v, *m; const int *n; int ax, K; const float *wk; } blur_ctx;
static void blur_line(void *c_, int64_t i)   /* one pass of the normalised Gaussian along ax: value (x256) and mask mass (x65535) */
{
    const blur_ctx *c = c_;
    const int64_t n1 = c->n[1], n2 = c->n[2], L = c->n[c->ax], st = c->ax == 2 ? 1 : c->ax == 1 ? n2 : n1 * n2, X = c->ax == 2 ? 1 : n2,
                  b = c->ax == 2 ? i * n2 : c->ax == 1 ? i * n1 * n2 : i * n2;
    float *num = malloc(L * X * 4), *den = malloc(L * X * 4), W = c->wk[0];
    for (int k = 1; k <= c->K; k++) W += 2 * c->wk[k];
    for (int64_t l = 0; l < L; l++)
        for (int64_t x = 0; x < X; x++) {
            const int64_t q = b + l * st + x;
            const float m = c->m[q] / 65535.f;
            den[l * X + x] = m, num[l * X + x] = c->v[q] / 256.f * m;
        }
    for (int64_t l = 0; l < L; l++)
        for (int64_t x = 0; x < X; x++) {
            float sn = 0, sd = 0;
            for (int k = -c->K; k <= c->K; k++)
                if (l + k >= 0 && l + k < L) sn += c->wk[abs(k)] * num[(l + k) * X + x], sd += c->wk[abs(k)] * den[(l + k) * X + x];
            const int64_t q = b + l * st + x;
            c->v[q] = (uint16_t)lrintf(sd > 0 ? sn / sd * 256 : 0), c->m[q] = (uint16_t)lrintf(sd / W * 65535);
        }
    free(num), free(den);
}
typedef struct { const sample *s; const augp *p; uint8_t *ct; const uint16_t *v; const int *n; int za; } aug_ctx;
static void aug_plane(void *c_, int64_t z)
{
    const aug_ctx *c = c_;
    const augp *p = c->p;
    const int *n = c->n;
    for (int64_t y = 0; y < n[1]; y++)
        for (int64_t x = 0; x < n[2]; x++) {
            const size_t q = ((size_t)z * n[1] + y) * n[2] + x;
            if (!c->ct[q]) continue;
            const double t[3] = {(z + 0.5) / n[0] - 0.5, (y + 0.5) / n[1] - 0.5, (x + 0.5) / n[2] - 0.5}, rho = p->u[0] * t[0] + p->u[1] * t[1] + p->u[2] * t[2];
            const double v = c->v ? c->v[q] / 256.0 : c->ct[q], f = fmin(fmax((v - c->s->air) / (c->s->pap - c->s->air), 0), 1);
            const double A = p->dr[0] * rho + p->dz[0] * t[c->za], B = p->dr[1] * rho + p->dz[1] * t[c->za];
            double g = 0;
            if (p->sn > 0) {
                uint64_t h = p->h ^ q * 0xd6e8feb86659fd93ull;
                const double u1 = (rng(&h) >> 11) * 0x1p-53, u2 = (rng(&h) >> 11) * 0x1p-53;
                g = p->sn * sqrt(-2 * log(1 - u1)) * cos(2 * M_PI * u2);
            }
            const double o = rint(v + A + (B - A) * f + g);
            c->ct[q] = (uint8_t)(o < 1 ? 1 : o > 255 ? 255 : o);
        }
}
static void aug_apply(const sample *s, const augp *p, uint8_t *ct, const int n[3], int za)
{
    const size_t V = (size_t)n[0] * n[1] * n[2];
    uint16_t *v = nullptr, *m = nullptr;
    if (p->sb > 0) {   /* taps while the weight is at least 1/256 of the centre's (u8 resolution) */
        float wk[64];
        const int K = (int)fmin(ceil(p->sb * sqrt(2 * log(256.0))), 63);
        for (int k = 0; k <= K; k++) wk[k] = (float)exp(-k * k / (2 * p->sb * p->sb));
        v = malloc(V * 2), m = malloc(V * 2);
        for (size_t q = 0; q < V; q++) v[q] = (uint16_t)(ct[q] << 8), m[q] = ct[q] ? 65535 : 0;
        for (int a = 2; a >= 0; a--) {
            blur_ctx b = {v, m, n, a, K, wk};
            par(a == 2 ? (int64_t)n[0] * n[1] : a == 1 ? n[0] : n[1], blur_line, &b);
        }
        free(m);
    }
    aug_ctx c = {s, p, ct, v, n, za};
    par(n[0], aug_plane, &c);
    free(v);
}

void data_window(const data *d, uint64_t i, win *w)
{
    int za;
    uint64_t r = draw(d, i, w, &za);
    const size_t V = (size_t)w->n[0] * w->n[1] * w->n[2];
    w->set = w->kind, w->kind = nullptr, w->wt = malloc(V);
    float cw[T_N];
    for (int k = 0; k < T_N; k++) cw[k] = (float)d->cw[k];
    for (size_t v = 0; v < V; v++) {   /* weight: the class weight dithered to an integer, unbiased */
        const int k = w->set[v];
        uint64_t h = r ^ v * 0x9e3779b97f4a7c15ull;
        const float x = floorf(cw[k] + (float)(rng(&h) >> 40) * 0x1p-24f);
        w->wt[v] = (uint8_t)(x > 255 ? 255 : x);
        w->set[v] = SETS[k];
    }
    augp p;
    aug_draw(&d->s[w->sample], r, &p);
    aug_apply(&d->s[w->sample], &p, w->ct, w->n, za);
}

/* evaluation tile k: the crop at its origin, zero-padded to the evaluation window (a test sample: kinds everywhere in it) */
void data_eval(const data *d, int k, win *w)
{
    const sample *s = &d->s[d->ev[k].s];
    *w = (win){.sample = d->ev[k].s};
    cut(s, d->ev[k].o, s->en, s->ec, 0, 0, s->hold_lo, s->hold_hi, 1, 1, w);
}

/* ---- loader ---- */
struct loader {
    const data *d;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    pthread_t *th;
    int nth, cap, stop;
    uint64_t head, next;
    win *slot;
    char *ready;
    double wait;
};
static void *lworker(void *a)
{
    loader *l = a;
    for (;;) {
        pthread_mutex_lock(&l->mu);
        while (!l->stop && l->next >= l->head + l->cap) pthread_cond_wait(&l->cv, &l->mu);
        if (l->stop) { pthread_mutex_unlock(&l->mu); return nullptr; }
        const uint64_t i = l->next++;
        pthread_mutex_unlock(&l->mu);
        win w = {};
        data_window(l->d, i, &w);
        pthread_mutex_lock(&l->mu);
        l->slot[i % l->cap] = w;
        l->ready[i % l->cap] = 1;
        pthread_cond_broadcast(&l->cv);
        pthread_mutex_unlock(&l->mu);
    }
}
loader *loader_open(const data *d, uint64_t first, int threads, int cap)
{
    loader *l = calloc(1, sizeof *l);
    l->d = d, l->cap = cap, l->nth = threads, l->head = l->next = first;
    pthread_mutex_init(&l->mu, nullptr);
    pthread_cond_init(&l->cv, nullptr);
    l->slot = calloc(cap, sizeof *l->slot);
    l->ready = calloc(cap, 1);
    l->th = calloc(threads, sizeof *l->th);
    for (int i = 0; i < threads; i++) pthread_create(&l->th[i], nullptr, lworker, l);
    return l;
}
void loader_next(loader *l, win *w)
{
    const double t0 = now();
    pthread_mutex_lock(&l->mu);
    while (!l->ready[l->head % l->cap]) pthread_cond_wait(&l->cv, &l->mu);
    *w = l->slot[l->head % l->cap];
    l->ready[l->head % l->cap] = 0;
    l->head++;
    pthread_cond_broadcast(&l->cv);
    pthread_mutex_unlock(&l->mu);
    l->wait += now() - t0;
}
double loader_wait(const loader *l) { return l->wait; }
void loader_close(loader *l)
{
    pthread_mutex_lock(&l->mu);
    l->stop = 1;
    pthread_cond_broadcast(&l->cv);
    pthread_mutex_unlock(&l->mu);
    for (int i = 0; i < l->nth; i++) pthread_join(l->th[i], nullptr);
    for (int i = 0; i < l->cap; i++) if (l->ready[i]) win_free(&l->slot[i]);
    free(l->th), free(l->slot), free(l->ready), free(l);
}

/* ---- ultra windows: what a training window is made of ---- */
static int cmd_windows(int argc, char **argv)
{
    const char *cf = nullptr;
    int nw = 64, side = WIN;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) goto usage;
        if (!strcmp(argv[i], "--cfg")) cf = argv[i + 1];
        else if (!strcmp(argv[i], "--count")) nw = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--side")) side = atoi(argv[i + 1]);
        else goto usage;
    }
    if (!cf || nw < 1) goto usage;
    const double t0 = now();
    cfg *c = cfg_load(cf);
    data *d = c ? data_open(c, (int[3]){side, side, side}) : nullptr;
    if (!d) return 1;
    const double t1 = now();
    printf("training-zone voxels: void %.0f, papyrus %.0f, ink %.0f, other material %.0f, ignored %.0f\nclass weights: void %.4g, papyrus %.4g, ink %.4g, "
           "other material %.4g\nevaluation tiles: %d\n", d->cnt[T_VOID], d->cnt[T_PAP], d->cnt[T_INK], d->cnt[T_MAT], d->cnt[T_IGN], d->cw[T_VOID], d->cw[T_PAP],
           d->cw[T_INK], d->cw[T_MAT], d->ne);
    enum { MASK, VOID, NEAR, MAT, PAP, INK, OUT, NC };
    double f[CFG_SAMPLES][NC + 1] = {}, wm[CFG_SAMPLES][NC] = {}, tw = 0;
    for (int i = 0; i < nw; i++) {
        win w = {};
        int za;
        draw(d, (uint64_t)i, &w, &za);
        if (!i) tw = now() - t1;
        const size_t V = (size_t)side * side * side;
        for (size_t v = 0; v < V; v++) {
            const int k = w.kind[v], cl = !w.ct[v] ? MASK : k == T_OUT ? OUT : k == T_VOID ? VOID : k == T_IGN ? NEAR : k == T_MAT ? MAT : k == T_PAP ? PAP : INK;
            f[w.sample][cl]++;
            wm[w.sample][cl] += d->cw[k];
        }
        f[w.sample][NC]++;
        win_free(&w);
    }
    printf("opened in %.1f s, first window %.2f s later, %.2f s per window\n", t1 - t0, tw, (now() - t1) / nw);
    printf("%d windows of %d^3; per sample: share of window voxels (share of the loss weight)\n%-36s %7s %15s %15s %15s %15s %15s %15s %15s\n", nw, side,
           "sample", "windows", "mask", "void", "near face (w0)", "unlab. mat.", "lab. papyrus", "lab. ink", "held-out zone");
    for (int i = 0; i < d->ns; i++) {
        double t = 0, tm = 0;
        for (int k = 0; k < NC; k++) t += f[i][k], tm += wm[i][k];
        printf("%-36s %7.0f", d->s[i].id, f[i][NC]);
        for (int k = 0; k < NC; k++) printf("  %5.2f%% (%4.1f%%)", t ? 100 * f[i][k] / t : 0, tm ? 100 * wm[i][k] / tm : 0);
        printf("\n");
    }
    data_close(d);
    cfg_free(c);
    return 0;
usage:
    fprintf(stderr, "usage: ultra windows --cfg FILE [--count N] [--side S]\n");
    return 2;
}
ULTRA_CMD(windows, cmd_windows, "windows --cfg FILE [--count N] [--side S]: class weights and the make-up of training windows per sample");

/* ---------------- tests ---------------- */
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

static int rm_cb(const char *p, const struct stat *, int, struct FTW *) { return remove(p); }
static void rmrf(const char *p) { nftw(p, rm_cb, 16, FTW_DEPTH | FTW_PHYS); }

enum { SZ = 64, SY = 64, SX = 448 };
/* SZ x SY x SX: a papyrus sheet (CT 150 +- 5) 8 voxels thick with its face at z = 20 + x / 64, void (CT 20 +- 5) on both sides, the mask
   (CT 0) from z = 56; label mask y in [4, 60); ink (ink stripes x / 24 even, y in [10, 40)) adds 40 at depths 1..3. ink / dep are written
   as `ultra label` does: only within [-8, 24) voxels of the face under the label mask. T_void 80, R_void 2, band [1, 3]; scan levels as
   `ultra target` writes them (air 20, papyrus 150, noise 3.2, blur 0.5) */
static int sface(int x) { return 20 + x / 64; }
static int sink(int y, int x) { return y >= 10 && y < 40 && (x / 24) % 2 == 0; }
static uint8_t sct(int z, int y, int x)
{
    const int d = z - sface(x), lab = y >= 4 && y < 60 && d >= -8 && d < 24;
    uint64_t h = (((uint64_t)z * SY + y) * SX + x) * 0x9e3779b97f4a7c15ull;
    return z >= 56 ? 0 : (uint8_t)((d >= 0 && d < 8 ? 150 : 20) + (int)(rng(&h) % 11) - 5 + (lab && sink(y, x) && d >= 1 && d <= 3) * 40);
}
int data_synth(const char *dir, const char *source, int zoff)
{
    const int64_t shape[3] = {SZ, SY, SX};
    const int chunk[3] = {32, 32, 64};
    const size_t V = (size_t)SZ * SY * SX;
    uint8_t *a[3] = {malloc(V), malloc(V), malloc(V)};
    for (int z = 0; z < SZ; z++)
        for (int y = 0; y < SY; y++)
            for (int x = 0; x < SX; x++) {
                const size_t v = ((size_t)z * SY + y) * SX + x;
                const int d = z - sface(x), lab = y >= 4 && y < 60 && d >= -8 && d < 24;
                a[0][v] = sct(z, y, x);
                a[1][v] = !lab ? LABEL_UNK : sink(y, x) ? LABEL_INK : LABEL_NO;
                a[2][v] = lab ? (uint8_t)(LABEL_DEP0 + 4 * d) : 0;
            }
    char attrs[800], p[1100];
    snprintf(attrs, sizeof attrs, "{\"source_url\":\"%s\",\"voxel_size_um\":8.64,\"labelled_mm2\":0.5,\"void_below\":80,\"void_radius\":2,\"band\":[1,3],"
             "\"scan_air\":20,\"scan_papyrus\":150,\"scan_noise\":3.2,\"scan_blur\":0.5,\"box_level0\":[[%d,%d],[0,%d],[0,%d]]}", source, zoff, zoff + SZ, SY, SX);
    int bad = zarr_group_create(dir, 0, attrs);
    for (int k = 0; k < 3 && !bad; k++) {
        snprintf(p, sizeof p, "%s/%s", dir, (const char *[]){"ct", "ink", "dep"}[k]);
        zarr *z = zarr_create(p, 0, shape, chunk, 1, 0, nullptr);
        bad |= !z || zarr_write(z, (int64_t[3]){0, 0, 0}, shape, a[k]);
        zarr_close(z);
    }
    for (int k = 0; k < 3; k++) free(a[k]);
    return bad ? -1 : 0;
}

static cfg *tcfg(const char *dir, const char *extra)
{
    char t[2048];
    snprintf(t, sizeof t, "sample %s train\nseed 5\n%s", dir, extra);
    return cfg_parse(t);
}
static const char *syn_path(void)   /* per process: test runs of other builds share /tmp */
{
    static char p[64];
    snprintf(p, sizeof p, "/tmp/ultra_test_synth.%d.zarr", (int)getpid());
    return p;
}
static void syn_rm(void)
{
    char f[1100];
    rmrf(syn_path());
    cache_name(syn_path(), 0, f, sizeof f);
    unlink(f);
    cache_name(syn_path(), 1, f, sizeof f);
    unlink(f);
}
#define SYN syn_path()
#define SRC "PHerc0343P/volumes/20250521134555-8.640um"

static int brute_kind(int z, int y, int x)   /* the target rule, brute force on the planted sample (T_void 80, R_void 2, band 1..3) */
{
    const int dd = z - sface(x), lab = y >= 4 && y < 60 && dd >= -8 && dd < 24, ct = sct(z, y, x);
    if (!ct) return T_IGN;
    if (lab && dd >= 1 && dd <= 3) return sink(y, x) ? T_INK : T_PAP;
    if (ct >= 80) return T_MAT;
    for (int a = -2; a <= 2; a++)
        for (int b = -2; b <= 2; b++)
            for (int e = -2; e <= 2; e++) {
                const int zz = z + a, yy = y + b, xx = x + e;
                if (a * a + b * b + e * e > 4 || zz < 0 || zz >= SZ || yy < 0 || yy >= SY || xx < 0 || xx >= SX) continue;
                if (sct(zz, yy, xx) >= 80) return T_IGN;
            }
    return T_VOID;
}
static int test_targets(void)
{
    syn_rm();
    CHECK(!data_synth(SYN, SRC, 0));
    cfg *c = tcfg(SYN, "");
    data *d = data_open(c, (int[3]){32, 32, 64});
    CHECK(d && d->ns == 1);
    const sample *s = &d->s[0];
    /* every kind of the whole sample read as one box, and of boxes reaching past the sample, against the brute-force rule */
    static uint8_t K[SZ][SY][SX];
    int64_t n[T_N] = {}, bad = 0;
    for (int z = 0; z < SZ; z++) for (int y = 0; y < SY; y++) for (int x = 0; x < SX; x++) n[K[z][y][x] = (uint8_t)brute_kind(z, y, x)]++;
    box b;
    box_read(s, (int64_t[3]){0, 0, 0}, (int64_t[3]){SZ, SY, SX}, &b);
    for (size_t v = 0; v < (size_t)SZ * SY * SX; v++) bad += b.kind[v] != (&K[0][0][0])[v];
    box_free(&b);
    const int64_t bl[3][3] = {{-5, -3, 100}, {40, 50, 400}, {17, 1, -9}};
    for (int t = 0; t < 3; t++) {
        box_read(s, bl[t], (int64_t[3]){33, 20, 70}, &b);
        for (int z = 0; z < 33; z++)
            for (int y = 0; y < 20; y++)
                for (int x = 0; x < 70; x++) {
                    const int64_t g[3] = {bl[t][0] + z, bl[t][1] + y, bl[t][2] + x};
                    const int in = g[0] >= 0 && g[0] < SZ && g[1] >= 0 && g[1] < SY && g[2] >= 0 && g[2] < SX;
                    bad += b.kind[(z * 20 + y) * 70 + x] != (in ? K[g[0]][g[1]][g[2]] : T_IGN);
                }
        box_free(&b);
    }
    printf("  kinds: ignored %ld, void %ld, papyrus %ld, ink %ld, material %ld; mismatches %ld\n", (long)n[T_IGN], (long)n[T_VOID], (long)n[T_PAP],
           (long)n[T_INK], (long)n[T_MAT], (long)bad);
    CHECK(!bad && n[T_VOID] > 0 && n[T_PAP] > 0 && n[T_INK] > 0 && n[T_MAT] > 0);
    /* a training sample: no held-out block and no guard, every labelled voxel is in the training zone, no evaluation tile */
    CHECK(s->ax == 2 && s->hold_lo == 0 && s->hold_hi == 0 && s->ex_lo == 0 && s->ex_hi == 0 && s->crc && d->ne == 0 && data_neval(d) == 0);
    /* the streaming pass's block counts and class weights: inverse frequency over the training zone, the rarest at 255 */
    double cnt[T_N] = {}, mn = DBL_MAX;
    for (int z = 0; z < SZ; z++)
        for (int y = 0; y < SY; y++)
            for (int x = 0; x < SX; x++) {
                if (x >= s->ex_lo && x < s->ex_hi) continue;
                cnt[K[z][y][x]]++;
                const int32_t *bc = s->bc[((z / BS) * s->bn[1] + y / BS) * s->bn[2] + x / BS];
                CHECK(bc[K[z][y][x]] > 0);
            }
    for (int k = 0; k < T_N; k++) CHECK(cnt[k] == d->cnt[k]);
    for (int k = T_VOID; k <= T_MAT; k++) mn = cnt[k] < mn ? cnt[k] : mn;
    for (int k = T_VOID; k <= T_MAT; k++) CHECK(fabs(d->cw[k] - 255 * mn / cnt[k]) < 1e-9);
    CHECK(d->cw[T_INK] == 255 && d->cw[T_IGN] == 0);
    printf("  class weights: void %.3f papyrus %.3f ink %.3f material %.3f\n", d->cw[T_VOID], d->cw[T_PAP], d->cw[T_INK], d->cw[T_MAT]);
    /* weights in windows: never inside the excluded zone; dithered means match the class weights */
    double sw[T_N] = {}, nk[T_N] = {};
    for (int i = 0; i < 40; i++) {
        win w, k;
        int za;
        data_window(d, (uint64_t)i, &w);
        draw(d, (uint64_t)i, &k, &za);
        for (size_t v = 0; v < (size_t)32 * 32 * 64; v++) {
            CHECK(!w.ct[v] == !k.ct[v] && w.set[v] == SETS[k.kind[v]] && ((k.kind[v] != T_OUT && k.kind[v] != T_IGN) || !w.wt[v]));
            CHECK(fabsf((float)w.wt[v] - (float)d->cw[k.kind[v]]) < 1);
            sw[k.kind[v]] += w.wt[v], nk[k.kind[v]]++;
        }
        win_free(&w), win_free(&k);
    }
    for (int k = T_VOID; k <= T_MAT; k++) if (nk[k] > 1000) CHECK(fabs(sw[k] / nk[k] - d->cw[k]) < 0.05 * d->cw[k] + 0.01);
    /* evaluation tiles come from `test` samples only: the same sample a second time as a test sample. The crops (here the window, 32 x 32 x 64)
       step over its whole labelled box, exactly those holding band voxels; kinds, ink and dep as in the sample; the training zone is unchanged */
    char ex[1200];
    snprintf(ex, sizeof ex, "sample %s test\n", SYN);
    cfg *c2 = tcfg(SYN, ex);
    data *d2 = data_open(c2, (int[3]){32, 32, 64});
    CHECK(d2 && d2->ns == 2 && !d2->s[0].test && d2->s[1].test && d2->cum[d2->nb - 1] == d->cum[d->nb - 1]);
    const sample *e2 = &d2->s[1];
    CHECK(e2->hold_lo == 0 && e2->hold_hi == SX && e2->ex_lo == 0 && e2->ex_hi == SX);
    int want = 0;
    CHECK(e2->lab_lo[0] == 12 && e2->lab_hi[0] == 50 && e2->lab_lo[1] == 4 && e2->lab_hi[1] == 60 && e2->lab_lo[2] == 0 && e2->lab_hi[2] == SX);
    for (int64_t z = 12; z < 50; z += 32)   /* the labelled box: z 12..50 (faces 20..26, labels -8..24), y 4..60, x 0..448 */
        for (int64_t y = 4; y < 60; y += 32)
            for (int64_t x = e2->hold_lo; x < e2->hold_hi; x += 64) {
                int any = 0;
                for (int64_t zz = z; zz < z + 32 && zz < 50; zz++)
                    for (int64_t yy = y; yy < y + 32 && yy < 60; yy++)
                        for (int64_t xx = x; xx < x + 64 && xx < e2->hold_hi; xx++) any |= K[zz][yy][xx] == T_INK || K[zz][yy][xx] == T_PAP;
                CHECK(!any || (want < d2->ne && d2->ev[want].o[0] == z && d2->ev[want].o[1] == y && d2->ev[want].o[2] == x));
                want += any;
            }
    CHECK(want == d2->ne && d2->ne > 0);
    for (int e = 0; e < data_neval(d2); e++) {
        win w = {};
        data_eval(d2, e, &w);
        const int64_t *o = d2->ev[e].o;
        CHECK(w.n[0] == 32 && w.n[1] == 32 && w.n[2] == 64);
        for (int z = 0; z < 32; z++)
            for (int y = 0; y < 32; y++)
                for (int x = 0; x < 64; x++) {
                    const size_t ov = ((size_t)z * 32 + y) * 64 + x;
                    const int64_t gz = o[0] + z, gy = o[1] + y, gx = o[2] + x;
                    if (gz >= SZ || gy >= SY || gx >= SX) { CHECK(!w.ct[ov] && w.ink[ov] == LABEL_UNK); continue; }
                    const int in = gx >= e2->hold_lo && gx < e2->hold_hi;
                    CHECK(w.ct[ov] == sct((int)gz, (int)gy, (int)gx) && w.kind[ov] == (in ? K[gz][gy][gx] : T_OUT));
                    const int dd = (int)gz - sface((int)gx), lab = gy >= 4 && gy < 60 && dd >= -8 && dd < 24;
                    CHECK(w.ink[ov] == (in && lab ? (sink((int)gy, (int)gx) ? LABEL_INK : LABEL_NO) : LABEL_UNK));
                    CHECK(w.dep[ov] == (in && lab ? LABEL_DEP0 + 4 * dd : 0));
                }
        win_free(&w);
    }
    char *m2 = data_manifest(d2);
    CHECK(strstr(m2, "\ttrain (whole labelled extent)\t") && strstr(m2, "\ttest (whole sample)\t"));
    free(m2);
    data_close(d2);
    cfg_free(c2);
    char *m = data_manifest(d);
    CHECK(strstr(m, "\tt_void 80\tr_void 2\tband 1 3\tair 20\tpapyrus 150\tnoise 3.2\tblur 0.5\n") && strstr(m, "class_weight ") &&
          strstr(m, "window 32 32 64\naugment radial_air -15.46 5.899 ") && strstr(m, " blur 0.578 1.332\n"));
    free(m);
    data_close(d);
    cfg_free(c);
    syn_rm();
    return 0;
}
ULTRA_TEST(targets);

/* the sampler cache: written by the first open, used by the next (same tables), rebuilt when the attributes or the arrays change; a 9.362 um
   sample's evaluation crop is 264 voxels padded to 288 */
static int test_cache(void)
{
    syn_rm();
    CHECK(!data_synth(SYN, SRC, 0));
    cfg *c = tcfg(SYN, "");
    char f[1100];
    cache_name(SYN, 0, f, sizeof f);
    struct stat st;
    data *a = data_open(c, (int[3]){32, 32, 64});
    CHECK(a && !stat(f, &st));
    const struct timespec t0 = st.st_mtim;
    data *b = data_open(c, (int[3]){32, 32, 64});
    CHECK(b && !stat(f, &st) && st.st_mtim.tv_sec == t0.tv_sec && st.st_mtim.tv_nsec == t0.tv_nsec);   /* read, not rewritten */
    const sample *p = &a->s[0], *q = &b->s[0];
    const int64_t nb = p->bn[0] * p->bn[1] * p->bn[2];
    CHECK(!memcmp(p->bc, q->bc, nb * sizeof *p->bc) && !memcmp(p->cnt, q->cnt, sizeof p->cnt) && p->nto == q->nto && !memcmp(p->to, q->to, p->nto * sizeof *p->to));
    CHECK(p->hold_lo == q->hold_lo && p->ex_hi == q->ex_hi && p->ax == q->ax && !memcmp(p->lab_hi, q->lab_hi, sizeof p->lab_hi) && a->cum[a->nb - 1] == b->cum[b->nb - 1]);
    for (int i = 0; i < 6; i++) {
        win u, v;
        data_window(a, (uint64_t)i, &u), data_window(b, (uint64_t)i, &v);
        CHECK(!memcmp(u.ct, v.ct, 32 * 32 * 64) && !memcmp(u.wt, v.wt, 32 * 32 * 64));
        win_free(&u), win_free(&v);
    }
    data_close(b);
    {   /* the same sample opened as a test sample has a cache file of its own: neither kind of run rebuilds the other's */
        char ft[1100], t[2048];
        struct stat s2;
        cache_name(SYN, 1, ft, sizeof ft);
        snprintf(t, sizeof t, "sample %s train\nsample %s test\nseed 5\n", SYN, SYN);   /* (a run needs a training sample) */
        cfg *ct = cfg_parse(t);
        data *e = data_open(ct, (int[3]){32, 32, 64});
        CHECK(e && strcmp(f, ft) && !stat(ft, &s2) && !stat(f, &st) && st.st_mtim.tv_sec == t0.tv_sec && st.st_mtim.tv_nsec == t0.tv_nsec);
        const struct timespec tt = s2.st_mtim;
        data_close(e);
        b = data_open(c, (int[3]){32, 32, 64}), e = data_open(ct, (int[3]){32, 32, 64});
        CHECK(b && e && e->ns == 2 && e->s[1].test && !stat(f, &st) && st.st_mtim.tv_sec == t0.tv_sec && st.st_mtim.tv_nsec == t0.tv_nsec && !stat(ft, &s2) && s2.st_mtim.tv_sec == tt.tv_sec &&
              s2.st_mtim.tv_nsec == tt.tv_nsec);
        data_close(b), data_close(e);
        cfg_free(ct);
    }
    /* a changed T_void (attributes) and a rewritten chunk (arrays) each rebuild it */
    char at[1100];
    snprintf(at, sizeof at, "%s/.zattrs", SYN);
    FILE *o = fopen(at, "r+");
    char t[2000] = {};
    CHECK(o && fread(t, 1, sizeof t - 1, o) > 0);
    char *k = strstr(t, "\"void_below\":80");
    CHECK(k);
    k[14] = '1';   /* 81 */
    rewind(o), fputs(t, o), fclose(o);
    b = data_open(c, (int[3]){32, 32, 64});
    CHECK(b && b->s[0].tvoid == 81 && !stat(f, &st) && (st.st_mtim.tv_sec != t0.tv_sec || st.st_mtim.tv_nsec != t0.tv_nsec));
    const struct timespec t1 = st.st_mtim;
    data_close(b);
    snprintf(at, sizeof at, "%s/ct", SYN);
    zarr *z = zarr_open(at, nullptr, 0);
    uint8_t blk[8] = {200, 200, 200, 200, 200, 200, 200, 200};
    CHECK(z && !zarr_write(z, (int64_t[3]){5, 5, 5}, (int64_t[3]){2, 2, 2}, blk));
    zarr_close(z);
    b = data_open(c, (int[3]){32, 32, 64});
    CHECK(b && !stat(f, &st) && (st.st_mtim.tv_sec != t1.tv_sec || st.st_mtim.tv_nsec != t1.tv_nsec));
    data_close(b);
    /* the evaluation crop and window at 9.362 um with a full-size window */
    snprintf(at, sizeof at, "%s/.zattrs", SYN);
    o = fopen(at, "w");
    fprintf(o, "{\"source_url\":\"%s\",\"voxel_size_um\":9.362,\"void_below\":80,\"void_radius\":2,\"band\":[1,3],\"scan_air\":20,\"scan_papyrus\":150,"
            "\"scan_noise\":3.2,\"scan_blur\":0.5,\"box_level0\":[[0,64],[0,64],[0,448]]}", "PHerc0500P2/volumes/20250820143440-9.362um");
    fclose(o);
    char ex[1200];
    snprintf(ex, sizeof ex, "sample %s test\nloaders 1\n", SYN);   /* evaluation tiles come from test samples: the sample once more, as one */
    cfg *c2 = tcfg(SYN, ex);
    b = data_open(c2, (int[3]){512, 512, 512});
    CHECK(b && b->ns == 2 && b->s[1].test && b->s[1].ec[0] == 264 && b->s[1].en[2] == 288 && b->ne == 2 && b->ev[0].s == 1);   /* 448 voxels of x: two crops of 264 */
    win w = {};
    data_eval(b, 0, &w);
    CHECK(w.n[0] == 288 && w.n[1] == 288 && w.n[2] == 288);
    for (int zz = 0; zz < 288; zz++)   /* nothing at or past the crop, everything of the sample inside it */
        for (int y = 0; y < 288; y++)
            for (int x = 0; x < 288; x++) {
                const size_t v = ((size_t)zz * 288 + y) * 288 + x;
                const int64_t g[3] = {b->ev[0].o[0] + zz, b->ev[0].o[1] + y, b->ev[0].o[2] + x};
                if (zz >= 264 || y >= 264 || x >= 264 || g[0] >= SZ || g[1] >= SY || g[2] >= SX) CHECK(!w.ct[v] && w.ink[v] == LABEL_UNK);
                else {
                    const int in = g[0] >= 5 && g[0] < 7 && g[1] >= 5 && g[1] < 7 && g[2] >= 5 && g[2] < 7;
                    CHECK(w.ct[v] == (in ? 200 : sct((int)g[0], (int)g[1], (int)g[2])));
                }
            }
    win_free(&w);
    data_close(b);
    cfg_free(c2);
    data_close(a);
    cfg_free(c);
    syn_rm();
    return 0;
}
ULTRA_TEST(cache);

/* the memory refusal: MemAvailable from a meminfo file; refused below 16 GB left */
static int test_memguard(void)
{
    char p[64];
    snprintf(p, sizeof p, "/tmp/ultra_test_meminfo.%d", (int)getpid());
    FILE *f = fopen(p, "w");
    fprintf(f, "MemTotal:       190000000 kB\nMemFree:         1000 kB\nMemAvailable:   20971520 kB\nBuffers: 1 kB\n");
    fclose(f);
    const int64_t a = mem_available(p);
    unlink(p);
    CHECK(a == (int64_t)20 << 30 && mem_available("/nonexistent/meminfo") == -1);
    CHECK(!mem_refuse(a - KEEP, a) && mem_refuse(a - KEEP + 1, a) && mem_refuse(0, -1));
    {   /* a control group tree: /a (no limit) / b (4 GiB, 1 used) / c (2 GiB, 512 MiB used): 1.5 GiB of room, the least */
        char d[64], q[200], s[100];
        snprintf(d, sizeof d, "/tmp/ultra_test_cg.%d", (int)getpid());
        const char *dirs[] = {"", "/a", "/a/b", "/a/b/c"}, *mx[] = {nullptr, "max\n", "4294967296\n", "2147483648\n"}, *cur[] = {nullptr, "9000000000\n", "1073741824\n", "536870912\n"};
        for (int i = 0; i < 4; i++) {
            snprintf(q, sizeof q, "%s%s", d, dirs[i]), mkdir(q, 0700);
            for (int k = 0; k < 2 && mx[i]; k++) {
                snprintf(q, sizeof q, "%s%s/%s", d, dirs[i], k ? "memory.current" : "memory.max");
                FILE *g = fopen(q, "w");
                fputs(k ? cur[i] : mx[i], g), fclose(g);
            }
        }
        snprintf(s, sizeof s, "%s/self", d);
        FILE *g = fopen(s, "w");
        fputs("0::/a/b/c\n", g), fclose(g);
        const int64_t room = cgroup_headroom(s, d);
        g = fopen(s, "w"), fputs("0::/a\n", g), fclose(g);
        const int64_t none = cgroup_headroom(s, d), missing = cgroup_headroom("/nonexistent/cgroup", d);
        for (int i = 3; i >= 0; i--) {
            for (int k = 0; k < 2; k++) snprintf(q, sizeof q, "%s%s/%s", d, dirs[i], k ? "memory.current" : "memory.max"), unlink(q);
            snprintf(q, sizeof q, "%s%s", d, dirs[i]), i ? rmdir(q) : 0;
        }
        unlink(s), rmdir(d);
        CHECK(room == ((int64_t)3 << 29) && none == -1 && missing == -1);
        const int64_t big = (int64_t)100 << 30;   /* a machine with plenty: only the group decides */
        CHECK(!mem_refuse2(room, big, room) && mem_refuse2(room + 1, big, room) && !mem_refuse2(room + 1, big, -1) && mem_refuse2(1, big, 0));
        printf("  this process's control group allows %.1f GB more (-0.0: no limit)\n", cgroup_headroom("/proc/self/cgroup", "/sys/fs/cgroup") / 1e9);
    }
    const int64_t need = mem_need((int[3]){512, 512, 512}, 4);
    printf("  data side of a 512^3 run with 4 loaders: about %.1f GB\n", need / 1e9);
    CHECK(need > (int64_t)4 << 30 && need < (int64_t)8 << 30);
    cfg *c = tcfg("/nonexistent.zarr", "loaders 64\n");
    CHECK(!data_open(c, (int[3]){2048, 2048, 2048}));   /* 64 loaders of 2048^3 windows: refused before anything is read */
    cfg_free(c);
    return 0;
}
ULTRA_TEST(memguard);

/* augmentation: parameters within the measured ranges and covering them; noise, blur and the ramps do what they say; the mask stays 0 */
static int test_augment(void)
{
    sample s = {.air = 20, .pap = 150, .noise = 0, .blur = 0};
    double lo[6], hi[6];
    for (int k = 0; k < 6; k++) lo[k] = DBL_MAX, hi[k] = -DBL_MAX;
    for (uint64_t r = 0; r < 2000; r++) {
        augp p;
        aug_draw(&s, r, &p);
        const double x[6] = {p.dr[0], p.dr[1], p.dz[0], p.dz[1], p.sn, p.sb};
        for (int k = 0; k < 6; k++) {
            CHECK(x[k] >= AUG[k][0] && x[k] <= AUG[k][1]);
            lo[k] = fmin(lo[k], x[k]), hi[k] = fmax(hi[k], x[k]);
        }
        CHECK(fabs(p.u[0] * p.u[0] + p.u[1] * p.u[1] + p.u[2] * p.u[2] - 1) < 1e-9);
    }
    for (int k = 0; k < 6; k++) CHECK(hi[k] - lo[k] > 0.95 * (AUG[k][1] - AUG[k][0]));
    s.noise = 2, s.blur = 2;   /* a scan noisier and blurrier than every target: nothing is added */
    augp p;
    aug_draw(&s, 7, &p);
    CHECK(p.sn == 0 && p.sb == 0);
    enum { N = 64 };
    const int n[3] = {N, N, N};
    static uint8_t ct[N * N * N];
    /* noise alone on a flat field: sd 2 */
    p = (augp){.sn = 2, .h = 11};
    for (int v = 0; v < N * N * N; v++) ct[v] = v % 7 ? 100 : 0;
    aug_apply(&s, &p, ct, n, 0);
    double m = 0, q = 0, k = 0;
    for (int v = 0; v < N * N * N; v++) {
        if (v % 7 == 0) { CHECK(!ct[v]); continue; }
        m += ct[v], q += (double)ct[v] * ct[v], k++;
    }
    m /= k;
    const double sd = sqrt(q / k - m * m);
    printf("  noise 2: mean %.3f sd %.3f\n", m, sd);
    CHECK(fabs(m - 100) < 0.05 && fabs(sd - sqrt(4 + 1 / 12.0)) < 0.05);
    /* blur alone on a step along x (40 | 140) next to a mask half-space (z < 8): the 10-90 % width / 2.563 is the sigma, the mask does not
       darken its neighbours */
    p = (augp){.sb = 1.5};
    for (int z = 0; z < N; z++) for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) ct[(z * N + y) * N + x] = z < 8 ? 0 : x < 32 ? 40 : 140;
    aug_apply(&s, &p, ct, n, 0);
    double x10 = 0, x90 = 0;
    for (int x = 1; x < N; x++) {
        const double a = ct[(32 * N + 32) * N + x - 1], b = ct[(32 * N + 32) * N + x];
        if (a < 50 && b >= 50) x10 = x - 1 + (50 - a) / (b - a);
        if (a < 130 && b >= 130) x90 = x - 1 + (130 - a) / (b - a);
    }
    printf("  blur 1.5: measured sigma %.3f; next to the mask %d %d\n", (x90 - x10) / 2.563, ct[(8 * N + 32) * N + 5], ct[(8 * N + 32) * N + 60]);
    CHECK(fabs((x90 - x10) / 2.563 - 1.5) < 0.15 && ct[(8 * N + 32) * N + 5] == 40 && ct[(8 * N + 32) * N + 60] == 140 && !ct[(7 * N + 32) * N + 5]);
    /* the z ramp alone: air (20) moves by dz[0] across the axis za, papyrus (150) by dz[1], halfway between by the mean */
    p = (augp){.dz = {10, -20}};
    for (int z = 0; z < N; z++) for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) ct[(z * N + y) * N + x] = y < 20 ? 20 : y < 40 ? 85 : 150;
    aug_apply(&s, &p, ct, n, 2);
    const int x0 = ct[(5 * N + 10) * N + 0], x1 = ct[(5 * N + 10) * N + N - 1], m0 = ct[(5 * N + 30) * N + 0], m1 = ct[(5 * N + 30) * N + N - 1],
              p0 = ct[(5 * N + 50) * N + 0], p1 = ct[(5 * N + 50) * N + N - 1];
    printf("  z ramp: air %d..%d papyrus %d..%d middle %d..%d\n", x0, x1, p0, p1, m0, m1);
    const double t0 = 0.5 / N - 0.5, t1 = 0.5 - 0.5 / N;   /* the voxel centres at the two ends of the axis */
    CHECK(x0 == rint(20 + 10 * t0) && x1 == rint(20 + 10 * t1) && p0 == rint(150 - 20 * t0) && p1 == rint(150 - 20 * t1) && m0 == rint(85 - 5 * t0) &&
          m1 == rint(85 - 5 * t1) && ct[(5 * N + 10) * N + N / 2] == 20);
    return 0;
}
ULTRA_TEST(augment);

static int test_guard(void)
{
    char why[200];
    const double ok[6] = {0, 13894, 0, 10, 0, 10}, bad[6] = {0, 13895, 0, 10, 0, 10};
    CHECK(!data_guard("https://x/PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr/", ok, why, sizeof why));
    CHECK(data_guard("https://x/PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr/", bad, why, sizeof why));
    CHECK(data_guard("PHerc0125", nullptr, why, sizeof why));
    CHECK(data_guard("scan 20250521135224 level 1", (double[6]){0, 16200, 0, 1, 0, 1}, why, sizeof why));   /* the volume id alone names PHerc0800 */
    CHECK(!data_guard("PHerc0800/volumes/20250521135224", (double[6]){0, 16199, 0, 1, 0, 1}, why, sizeof why));
    CHECK(data_guard("PHerc1203 2.4um 20260319130212", (double[6]){0, 10093, 0, 1, 0, 1}, why, sizeof why));
    CHECK(!data_guard("PHerc1203 2.4um 20260319130212", (double[6]){0, 10092, 0, 1, 0, 1}, why, sizeof why));
    CHECK(!data_guard("PHerc0343P/volumes/20250521134555", bad, why, sizeof why));
    CHECK(!data_guard("PHerc01255", bad, why, sizeof why) && !data_guard("PHerc0841/20250821151531", bad, why, sizeof why));
    CHECK(esrf("https://x/PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr/0") && esrf(SRC));
    CHECK(dls("/s/ct/PHercParis2Fr47/volumes/dls-54keV-8.640um.zarr/0") && dls("PHerc51Cr4Fr8/volumes/dls-53keV-3.240um.zarr") && !dls("PHerc0172/volumes/dls-x") &&
          !dls("XPHercParis2Fr47/volumes/dls-x") && !dls("PHercParis2Fr47/volumes/54keV_3.24um.zarr") && !dls(SRC));
    CHECK(!esrf("Frag1/PHercParis2Fr47.volpkg/volumes_zarr/54keV_3.24um_.zarr") && !esrf("PHerc0172/volumes/20241024131839-7.910um") && !esrf("x"));
    /* data_open refuses a sample reaching the reserved range (z1 = 12652 + 1) and a non-ESRF one, accepts z1 = 12652 */
    const struct { const char *src; int zoff, ok; } cs[] = {{"PHerc0191/volumes/20250821151635-9.362um", 12652 - SZ + 1, 0},
                                                           {"PHerc0191/volumes/20250821151635-9.362um", 12652 - SZ, 1},
                                                           {"PHerc0172/volumes/20241024131839-7.910um", 0, 0}};
    for (int k = 0; k < 3; k++) {
        syn_rm();
        CHECK(!data_synth(SYN, cs[k].src, cs[k].zoff));
        cfg *c = tcfg(SYN, "");
        data *d = data_open(c, (int[3]){32, 32, 32});
        CHECK(cs[k].ok == (d != nullptr));
        data_close(d);
        cfg_free(c);
    }
    syn_rm();
    return 0;
}
ULTRA_TEST(guard);

static uint32_t wcrc(const win *w)
{
    const size_t V = (size_t)w->n[0] * w->n[1] * w->n[2];
    uint32_t c = (uint32_t)crc32(0, (const Bytef *)w->n, sizeof w->n);
    c = (uint32_t)crc32(c, w->ct, (uInt)V);
    c = (uint32_t)crc32(c, w->set, (uInt)V);
    return (uint32_t)crc32(c, w->wt, (uInt)V);
}
static int test_sampler(void)
{
    syn_rm();
    CHECK(!data_synth(SYN, SRC, 0));
    cfg *c = tcfg(SYN, "");
    data *d = data_open(c, (int[3]){32, 64, 32});
    CHECK(d);
    enum { N = 12 };
    uint32_t ref[N];
    int nz = 0, perm[6] = {};
    for (int i = 0; i < N; i++) {
        win w, w2;
        data_window(d, 100 + i, &w);
        data_window(d, 100 + i, &w2);
        ref[i] = wcrc(&w);
        CHECK(ref[i] == wcrc(&w2) && w.n[0] == 32 && w.n[1] == 64 && w.n[2] == 32);
        for (size_t v = 0; v < (size_t)32 * 64 * 32; v++) nz += w.wt[v] > 0;
        win_free(&w), win_free(&w2);
    }
    CHECK(nz > 0);
    for (int i = 1; i < N; i++) CHECK(ref[i] != ref[0]);
    for (int i = 0; i < 600; i++) {   /* every permutation is drawn */
        uint64_t r = d->c->seed * 0x9e3779b97f4a7c15ull ^ (uint64_t)i * 0xd6e8feb86659fd93ull;
        r = rng(&r) ^ (uint64_t)i;
        unif(&r);
        perm[rng(&r) % 6]++;
    }
    for (int p = 0; p < 6; p++) CHECK(perm[p] > 60);
    const int cfgs[3][2] = {{1, 1}, {4, 3}, {7, 9}};
    for (int k = 0; k < 3; k++) {
        loader *l = loader_open(d, 100, cfgs[k][0], cfgs[k][1]);
        for (int i = 0; i < N; i++) {
            win w = {};
            loader_next(l, &w);
            CHECK(wcrc(&w) == ref[i]);
            win_free(&w);
        }
        loader_close(l);
    }
    data_close(d);
    cfg_free(c);
    syn_rm();
    return 0;
}
ULTRA_TEST(sampler);

static int test_symmetry(void)
{
    enum { S = 5, V = S * S * S };
    sample s = {.S = {S, S, S}, .ax = 0};
    box b = {.m = {S, S, S}, .ct = malloc(V), .kind = malloc(V), .ink = malloc(V), .dep = malloc(V)};
    for (int v = 0; v < V; v++) b.ct[v] = (uint8_t)(v + 1), b.kind[v] = (uint8_t)(v % 5), b.ink[v] = (uint8_t)(255 - v), b.dep[v] = (uint8_t)(v * 2 + 1);
    const int n[3] = {S, S, S};
    static uint8_t seen[48][V];
    int proper = 0;
    uint32_t crcs[48];
    for (int p = 0; p < 6; p++)
        for (int f = 0; f < 8; f++) {
            win w = {};
            gather(&s, &b, n, n, p, f, 0, S, 1, 1, &w);
            int ok = 1;
            for (int v = 0; v < V; v++) {
                const int src = w.ct[v] - 1;
                ok &= src >= 0 && src < V && !seen[p * 8 + f][src] && w.kind[v] == b.kind[src] && w.ink[v] == b.ink[src] && w.dep[v] == b.dep[src];
                if (src >= 0 && src < V) seen[p * 8 + f][src] = 1;
            }
            for (int z = 0; z < S && ok; z++)   /* neighbouring output voxels are neighbouring source voxels along one axis */
                for (int y = 0; y < S; y++)
                    for (int x = 0; x < S; x++) {
                        const int a = w.ct[(z * S + y) * S + x] - 1;
                        const int c[3] = {z + 1 < S ? w.ct[((z + 1) * S + y) * S + x] - 1 : a, y + 1 < S ? w.ct[(z * S + y + 1) * S + x] - 1 : a,
                                          x + 1 < S ? w.ct[(z * S + y) * S + x + 1] - 1 : a};
                        for (int k = 0; k < 3; k++) { const int dd = abs(c[k] - a); ok &= dd == 0 || dd == 1 || dd == S || dd == S * S; }
                    }
            CHECK(ok);
            int pr = 0;
            for (int i = 0; i < 3; i++) for (int j = i + 1; j < 3; j++) pr ^= perms[p][i] > perms[p][j];
            for (int a = 0; a < 3; a++) pr ^= f >> a & 1;
            proper += !pr;
            crcs[p * 8 + f] = (uint32_t)crc32(0, w.ct, V);
            win_free(&w);
        }
    CHECK(proper == 24);
    for (int i = 0; i < 48; i++) for (int j = 0; j < i; j++) CHECK(crcs[i] != crcs[j]);   /* the 48 outputs are pairwise different */
    /* a box reaching past the sample is zero (mask) outside it, kinds too; the output keeps its shape; output positions past lim are zero */
    box_free(&b);
    win w = {};
    b = (box){.lo = {-2, 3, -1}, .m = {6, 7, 4}};   /* source extents of an output 7 x 4 x 6 through perm 3 (output axes read source 1, 2, 0) */
    const size_t bv = 6 * 7 * 4;
    b.ct = malloc(bv), b.kind = malloc(bv), b.ink = malloc(bv), b.dep = malloc(bv);
    for (size_t v = 0; v < bv; v++) b.ct[v] = (uint8_t)(v + 1), b.kind[v] = 1 + v % 4, b.ink[v] = 0, b.dep[v] = 0;
    gather(&s, &b, (int[3]){7, 4, 6}, (int[3]){7, 4, 6}, 3, 5, 0, S, 1, 0, &w);
    int ctn = 0;
    for (int v = 0; v < 7 * 4 * 6; v++) {
        ctn += w.ct[v] != 0;
        CHECK(w.ct[v] || !w.kind[v]);
    }
    CHECK(w.n[0] == 7 && ctn > 0 && ctn < 7 * 4 * 6);
    win_free(&w);
    box_free(&b);
    b = (box){.m = {S, S, S}, .ct = malloc(V), .kind = malloc(V), .ink = malloc(V), .dep = malloc(V)};
    for (int v = 0; v < V; v++) b.ct[v] = (uint8_t)(v + 1), b.kind[v] = (uint8_t)(v % 5), b.ink[v] = (uint8_t)(255 - v), b.dep[v] = (uint8_t)(v * 2 + 1);
    gather(&s, &b, (int[3]){8, 8, 8}, n, 0, 0, 2, 4, 1, 1, &w);   /* inside the zone z 2..4 only; a 5^3 crop in an 8^3 window */
    for (int z = 0; z < 8; z++)
        for (int y = 0; y < 8; y++)
            for (int x = 0; x < 8; x++) {
                const int o = (z * 8 + y) * 8 + x, v = (z * S + y) * S + x, in = z >= 2 && z < 4;
                if (z >= S || y >= S || x >= S) { CHECK(!w.ct[o] && !w.kind[o] && w.ink[o] == LABEL_UNK && !w.dep[o]); continue; }
                CHECK(w.ct[o] == b.ct[v] && w.kind[o] == (in ? b.kind[v] : T_OUT) && w.ink[o] == (in ? b.ink[v] : LABEL_UNK));
            }
    win_free(&w);
    box_free(&b);
    return 0;
}
ULTRA_TEST(symmetry);

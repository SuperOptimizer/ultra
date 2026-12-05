#include "data.h"
#include <sys/statvfs.h>
#include "ultra.h"
#include "http.h"
#include "json.h"
#include "zarr.h"
#include "label.h"
#include "mon.h"
#include "norm.h"
#include "holdout.h"
#include "ssl_data.h"
#include <ftw.h>
#include <limits.h>
#include <math.h>
#include "fp.h"
#include <pthread.h>
#include <stdarg.h>
#include <sys/resource.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <time.h>
#include <unistd.h>
#include <zlib.h>

enum {
    BS = 32,          /* sampler block side: a window is placed around a block drawn by its weight mass */
    SLAB = 64,        /* z planes per step of the streaming pass (a multiple of BS) */
    CACHE_V = 2,      /* sampler cache format: bump when anything the cache holds is computed differently (2: block counts in units of 1 / SOFT_U voxel) */
    SOFT_U = 254,     /* a soft target byte b != 0 is the ink probability (b - 1) / SOFT_U (ultra xfer's coding, docs/DATA.md 7): block counts are kept in
                         these units, so a voxel's ink and papyrus shares are integers */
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
    zarr *z[4];                    /* ct, ink, dep, soft (nullptr: the sample has no soft targets): windows are read on demand */
    zarr *zv;                      /* "cov" (ultra carry's coverage, linked by ultra pair; u8 on the sample's grid): 0 = the teacher has no target there,
                                      so material there is no target (T_IGN, soft 0); nullptr: no coverage array, everything covered */
    zarr *zt[2];                   /* a volume pair's table arrays: its ct and soft, or coarser levels of them (ct_tab, soft_tab), 2^kt times coarser */
    int vol, kt[2];                /* vol: a volume pair (docs/DATA.md 9): ct and soft only, the soft byte b is p = b / 255 on every material voxel */
    int64_t zr[2];                 /* the cfg's z range of a volume pair (zr[1] <= zr[0]: none) */
    int64_t co[3];                 /* "ct_origin" (ultra label --link-ct): ct is the scan's whole level, the sample's voxel v is ct voxel v + co */
    int lk;                        /* ct_origin given: ct is a link to the scan's level, ink and dep are sparse (absent chunks read as 0) */
    char *path;                    /* the sample group as the cfg names it */
    int level;                     /* a volume pair's level of its CT volume (attribute "level"; 0 without) */
    char *cturl;                   /* "ct_url", else "source_url": where ct is read from when the group's ct link is absent (ct_open) */
    char *softurl[2];              /* "soft_url", "soft_tab_url": where soft / soft_tab are read from when the group's link does not resolve (arr_at) */
    char *softat;                  /* where soft was read from (the link's target, or soft_url), for the manifest */
    char *teacher;                 /* a soft sample's "soft_fine" attribute (the probability volume ultra xfer read), for the manifest */
    int deep[2];                   /* "band_deep" (ultra label --face sheet): labelled voxels at these depths are {papyrus} whatever the label; deep[1] < deep[0]: none */
    int test, ax, tvoid, rvoid, band[2], ec[3], en[3];   /* ec: evaluation crop per axis, en: its window (ec padded to 32) */
    int64_t ex_lo, ex_hi, hold_lo, hold_hi, lab_lo[3], lab_hi[3];   /* along ax: eval zone [hold_lo, hold_hi), no training in [ex_lo, ex_hi): both the whole
                                                                       sample for a test sample, both empty (0, 0) for a training sample */
    int64_t bn[3], b0;             /* sampler blocks per axis; offset of the first in data.cum */
    int32_t (*bc)[T_N];            /* training-zone kind counts per block, in units of 1 / SOFT_U voxel (a soft voxel: b - 1 to ink, 255 - b to papyrus) */
    double cnt[T_N];
    int64_t (*to)[3], nto;         /* evaluation tile origins */
    hxgrid xg;                     /* the test exclusion (holdout.h): cells of a training sample whose labels are taken out (xg.g nullptr: none) */
    int64_t xcl;                   /* band voxels the exclusion took out (the streaming pass; 0 from the sampler cache) */
} sample;
struct data {
    const cfg *c;
    int n[3], ns, ne, loaders;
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

void win_free(win *w) { free(w->ct); free(w->set); free(w->wt); free(w->kind); free(w->ink); free(w->dep); free(w->soft); *w = (win){}; }

/* ---- the guard ---- */
static const struct { const char *scroll, *vol; int z; } reserved[] = {
    {"PHerc0125", "20250821151825", 13894}, {"PHerc0191", "20250821151635", 12652}, {"PHerc0211", "20250821151803", 12944},
    {"PHerc0257", "20250821151750", 12582}, {"PHerc0358", "20250821151737", 9830}, {"PHerc0813", "20250821151723", 11329},
    {"PHerc0826", "20250821151701", 11280}, {"PHerc1203", "20250820131727", 12652}, {"PHerc1545", "20250821151648", 13974},
    {"PHerc0268", "20251110183117", 9889}, {"PHerc0800", "20250521135224", 16199}, {"PHerc1218", "20250521120456", 15498},
    /* PHerc1203's 2.403 um scan: 10092 is this scan's own grid. Its registration record puts the whole scan at z 7935..11820 of the prize volume
       20250820131727, below that volume's reserved start 12652 (agent ssl, 2026-12-02): no part of it is reserved, and the limit is only stricter
       than it needs to be */
    {"PHerc1447", "20250521151220", 16198}, {"PHerc1203", "20260319130212", 10092},
};
static int names(const char *src, const char *scroll)   /* the scroll id, not followed by a digit */
{
    for (const char *p = src; (p = strstr(p, scroll)); p++)
        if (p[strlen(scroll)] < '0' || p[strlen(scroll)] > '9') return 1;
    return 0;
}
/* would REFUSE refuse this (whatever the mode): source names one of the 13 evaluation scrolls (or the table's extra PHerc1203 scan) and box
   reaches its reserved z range, or there is no box */
int data_reserved_hit(const char *source, const double box[6], char *why, size_t n)
{
    const int N = sizeof reserved / sizeof *reserved;
    for (int i = 0; i < N; i++) {
        const int hit = strstr(source, reserved[i].vol) != nullptr;
        if (!hit && names(source, reserved[i].scroll)) {
            /* the scroll, but none of its listed volumes: another scan, on a grid of its own. A z of that grid says nothing about the listed
               volume's reserved range (the rule reserves the physical region in every scan), so nothing of it is accepted until the scan is
               registered to the listed volume and entered in the table with its own limit */
            int other = 0;
            for (int j = 0; j < N; j++) other |= !strcmp(reserved[j].scroll, reserved[i].scroll) && strstr(source, reserved[j].vol) != nullptr;
            if (other) continue;
            snprintf(why, n, "%s is a prize scroll and this is none of its listed volumes: a scan on another grid, whose z cannot be compared with the reserved "
                     "range of %s (from z %d); register it to that volume and list it in data.c first", reserved[i].scroll, reserved[i].vol, reserved[i].z);
            return 1;
        }
        if (!hit) continue;
        if (!box || box[1] > reserved[i].z) {
            snprintf(why, n, "%s reserved from z %d, sample box reaches z %.0f", reserved[i].scroll, reserved[i].z, box ? box[1] : -1.);
            return 1;
        }
    }
    return 0;
}
/* ---- the reserved switch (data.h) ---- */
static _Atomic int res_allow, res_saw;
void data_reserved_set(int allow) { res_allow = !!allow; }
int data_reserved_allow(void) { return res_allow; }
int reserved_saw(void) { return res_saw; }
void data_saw_reset(void) { res_saw = 0; }
void data_saw_mark(const char *why)
{
    if (!atomic_exchange(&res_saw, 1)) fprintf(stderr, "reserved: this run now carries saw_reserved = 1: %s\n", why ? why : "");
}
int data_guard(const char *source, const double box[6], char *why, size_t n)
{
    if (!data_reserved_hit(source, box, why, n)) return 0;
    if (!res_allow) return 1;
    data_saw_mark(why);
    return 0;
}
int reserved_begin(const cfg *c, const char *init_saw, mon *m)
{
    const int allow = c && c->reserved;
    data_reserved_set(allow);
    res_saw = 0;   /* a run starts clean; its init checkpoint's flag is carried below */
    if (allow) {
        static const char *L = "RESERVED REGIONS ALLOWED (cfg reserved allow): this run may train on the top-z third of the 13 Grand Prize volumes; "
                               "its weights are not eligible for the 3D ink prize";
        printf("%s\n", L), fflush(stdout);
        if (m) mon_event(m, -1, "reserved", "%s", L);
    } else if (m) mon_event(m, -1, "reserved", "reserved refuse: no read reaches a reserved range");
    if (init_saw && atoi(init_saw)) {
        if (!allow) return fprintf(stderr, "reserved: refused: the checkpoint the weights come from (resumed or init) saw reserved regions (saw_reserved 1) and this run is reserved refuse\n"), 1;
        data_saw_mark("the checkpoint the weights come from (resumed or init) saw reserved regions");
    }
    return 0;
}
/* an attributes object (a sample group, its target or teacher record) that says it saw reserved data: "saw_reserved": true (or 1), at its top
   level or in a "teacher" object */
static int attrs_saw(const json *a)
{
    const json *v = json_get(a, "saw_reserved"), *t = json_get(json_get(a, "teacher"), "saw_reserved");
    return (v && (v->type == J_BOOL || v->type == J_NUM) && v->num != 0) || (t && (t->type == J_BOOL || t->type == J_NUM) && t->num != 0);
}
/* completion (ultra pair, xfer, carry write "complete": true after their arrays, attributes last): "complete": false is a store whose writer
   did not finish (unwritten chunks read 0, which a pair's soft table takes as confident papyrus): refused (-1). Absent on a teacher-derived
   group (targets "volume", or a soft_fine record: pair / xfer output): an older store, taken with a warning (1); label groups (ultra label)
   do not write it: 0 */
static int attrs_complete(const json *a, const char *path)
{
    const json *c = json_get(a, "complete");
    if (c && (c->type == J_BOOL || c->type == J_NUM) && c->num == 0) {
        fprintf(stderr, "data: %s: refused: \"complete\": false (its writer did not finish; unwritten chunks would read as targets)\n", path);
        return -1;
    }
    if (c) return 0;
    if (!strcmp(json_str(json_get(a, "targets"), ""), "volume") || json_get(a, "soft_fine")) {
        fprintf(stderr, "data: %s: warning: no \"complete\" attribute (written before pair / xfer recorded completion): not known to be finished\n", path);
        return 1;
    }
    return 0;
}
static int test_complete(void)
{
    static const char *t[] = {"{\"complete\": true, \"targets\": \"volume\"}", "{\"complete\": false}", "{\"targets\": \"volume\"}",
                              "{\"soft_fine\": \"x\"}", "{\"band\": [-1, 2]}", "{\"complete\": 0, \"soft_fine\": \"x\"}"};
    static const int want[] = {0, -1, 1, 1, 0, -1};
    int bad = 0;
    for (int i = 0; i < 6; i++) {
        json *a = json_parse(t[i], strlen(t[i]));
        const int r = a ? attrs_complete(a, "test") : 9;
        printf("  complete: %-44s -> %+d (want %+d)\n", t[i], r, want[i]);
        bad |= r != want[i];
        json_free(a);
    }
    return bad;
}
ULTRA_TEST(complete);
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
    for (int i = 1; i < k; i++) ultra_spawn(&t[i], pworker, &j, "data par");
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
/* host bytes of the data side: per loader thread one box being read (ct and distances padded by R_void <= 9, then ct, kind, ink, dep, soft)
   and the soft targets of the window being made, the windows in flight (ct, set, weight; queue + consumer), the zarr chunk cache and the tables */
static int64_t mem_need(const int n[3], int loaders)
{
    const int64_t V = (int64_t)n[0] * n[1] * n[2], PV = (int64_t)(n[0] + 18) * (n[1] + 18) * (n[2] + 18);
    return loaders * (2 * PV + 6 * V) + (loaders + 2) * 3 * V + ZCACHE + ((int64_t)1 << 30);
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
int64_t data_host_room(void)
{
    const int64_t avail = mem_available("/proc/meminfo"), room = cgroup_headroom("/proc/self/cgroup", "/sys/fs/cgroup");
    if (avail < 0) return room;
    const int64_t a = avail - KEEP;
    return room >= 0 && room < a ? room : a;
}
/* loader threads: the cfg's `loaders`, or with 0 (the default) ultra_loaders' a third of the cores this process may use, at most 16, lowered
   until the data side fits host RAM. Measured on 24 cores, 256^3 windows of a volume pair (lw.cfg, winbench, a loaded machine): 1 / 2 / 4 /
   8 / 12 loaders 1.08 / 0.66 / 0.47 / 0.39 / 0.32 s per window, a second series flat from 8 to 16; each loader's own steps already run on
   every core (par), so past a third of them more loaders only queue. */
static int loaders_for(const cfg *c, const int n[3])
{
    int k = ultra_loaders(c->loaders, "data");
    if (c->loaders > 0) return k;
    const int64_t avail = mem_available("/proc/meminfo"), room = cgroup_headroom("/proc/self/cgroup", "/sys/fs/cgroup");
    while (k > 1 && !(avail >= 0 && avail - mem_need(n, k) >= KEEP && (room < 0 || mem_need(n, k) <= room))) k--;
    return k;
}
int data_loaders(const data *d) { return d->loaders; }

/* ---- targets ---- */
/* a box of the sample read through zarr (zero outside the sample) with its target kinds. The squared distance to the nearest material voxel
   (CT >= T_void), truncated at (R_void + 1)^2, by an exact separable min-plus over |k| <= R on the box padded by R on every side: the same
   kinds as the transform over the whole sample (only distances <= R_void^2 decide a kind, and those come from within the padding) */
typedef struct { int64_t lo[3], m[3]; uint8_t *ct, *kind, *ink, *dep, *soft, *cov; int64_t xcl; } box;   /* cov: the coverage (nullptr: none) */   /* soft: nullptr when the sample has none; xcl: band voxels
                                                                                                   the test exclusion took out */
static void box_free(box *b) { free(b->ct), free(b->kind), free(b->ink), free(b->dep), free(b->soft), free(b->cov); }

typedef struct { const sample *s; const uint8_t *ct; uint8_t *d; int64_t P[3]; int ax; } edt_ctx;
/* along x: the same min-plus as edt_yz over a row of 0 (material) / 255 bytes, so that it is byte lanes too (the scan for the last
   material voxel either side was a branch a voxel, 5 % of loader CPU) */
static void edt_x(void *c_, int64_t zy)
{
    const edt_ctx *c = c_;
    const int64_t X = c->P[2], R = c->s->rvoid;
    const uint8_t *ct = c->ct + zy * X, cap = (uint8_t)((R + 1) * (R + 1));
    const int tv = c->s->tvoid;
    uint8_t *d = c->d + zy * X, m[X];
    for (int64_t x = 0; x < X; x++) m[x] = (uint8_t)(-(ct[x] < tv)), d[x] = cap;   /* 255 off material */
    for (int64_t k = -R; k <= R; k++) {
        const unsigned kk = (unsigned)(k * k);
        const int64_t x0 = k < 0 ? -k : 0, x1 = k > 0 ? X - k : X;
        for (int64_t x = x0; x < x1; x++) {
            const unsigned v = m[x + k] + kk;
            const uint8_t u = (uint8_t)(v > 255 ? 255 : v);
            d[x] = u < d[x] ? u : d[x];
        }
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
/* general: no fast path (the test); kt, st, mt: a volume pair's tables (kind_tables) */
typedef struct { const sample *s; const uint8_t *cp, *d; box *b; int general; uint8_t kt[512], st[256], mt[256]; } kind_ctx;
static void kind_tables(kind_ctx *k)   /* kt[ct | far << 8]: the kind of a CT value, far: no material within R_void; st: the soft byte on
                                          material; mt: 255 on material CT values, else 0 */
{
    const int tv = k->s->tvoid;
    for (int ct = 0; ct < 256; ct++) {
        for (int far = 0; far < 2; far++) k->kt[ct | far << 8] = (uint8_t)(!ct ? T_IGN : ct < tv ? (far ? T_VOID : T_IGN) : T_MAT);
        k->mt[ct] = ct && ct >= tv ? 255 : 0;
        k->st[ct] = (uint8_t)(1 + (ct * SOFT_U + 127) / 255);
    }
}
/* the teacher's coverage (ultra carry's "cov", 0 = no target): an uncovered voxel that would be a target (ink, papyrus, material) has none
   (T_IGN, soft 0); void stays void (it is the CT's, not the teacher's). n voxels from ob */
static void kind_cov(const box *b, int64_t ob, int64_t n)
{
    if (!b->cov) return;
    const uint8_t *restrict cv = b->cov + ob;
    uint8_t *restrict kd = b->kind + ob, *restrict sf = b->soft ? b->soft + ob : nullptr;
    for (int64_t x = 0; x < n; x++)
        if (!cv[x] && kd[x] != T_VOID) {
            kd[x] = T_IGN;
            if (sf) sf[x] = 0;
        }
}
static void kind_row(void *c_, int64_t zy)   /* row (z, y) of the box: kinds from the padded CT and distances */
{
    const kind_ctx *c = c_;
    const sample *s = c->s;
    const box *b = c->b;
    const int64_t R = s->rvoid, *m = b->m, P1 = m[1] + 2 * R, P2 = m[2] + 2 * R, z = zy / m[1], y = zy % m[1];
    const int64_t pb = ((z + R) * P1 + y + R) * P2 + R, ob = zy * m[2], b2 = 4 * s->band[0] - 2, b3 = 4 * s->band[1] + 1;
    const int64_t d2 = 4 * s->deep[0] - 2, d3 = 4 * s->deep[1] + 1;
    const int R2 = s->rvoid * s->rvoid;
    if (s->vol && !b->ink && !b->dep && !c->general) {   /* a volume pair: kinds from the CT alone, the soft byte through a table */
        const uint8_t *restrict cp = c->cp + pb, *restrict dd = c->d + pb, *restrict kt = c->kt, *restrict st = c->st, *restrict mt = c->mt;
        uint8_t *restrict kd = b->kind + ob, *restrict sf = b->soft ? b->soft + ob : nullptr;
        const int64_t n = m[2];
        memcpy(b->ct + ob, cp, (size_t)n);
        for (int64_t x = 0; x < n; x++) kd[x] = kt[cp[x] | (dd[x] > R2) << 8];
        if (sf) for (int64_t x = 0; x < n; x++) sf[x] = st[sf[x]] & mt[cp[x]];
        kind_cov(b, ob, n);
        return;
    }
    for (int64_t x = 0; x < m[2]; x++) {
        const int ct = c->cp[pb + x], ink = b->ink ? b->ink[ob + x] : LABEL_UNK, dep = b->dep ? b->dep[ob + x] : 0, q = dep - LABEL_DEP0;
        b->ct[ob + x] = (uint8_t)ct;
        b->kind[ob + x] = !ct ? T_IGN
                        : ink != LABEL_UNK && dep && q >= b2 && q <= b3 ? (ink == LABEL_INK ? T_INK : T_PAP)
                        : ink != LABEL_UNK && dep && q >= d2 && q <= d3 ? T_PAP
                        : ct < s->tvoid ? (c->d[pb + x] > R2 ? T_VOID : T_IGN)
                        : T_MAT;
        /* a soft target counts on the band voxels of live CT, the voxels a hard label counts on; anywhere else the byte is cleared and the
           kind above (today's rule) stands. Where it stays, training takes the target from it and not from the kind (data_targets) */
        if (s->vol) b->soft[ob + x] = b->kind[ob + x] == T_MAT ? (uint8_t)(1 + (b->soft[ob + x] * SOFT_U + 127) / 255) : 0;   /* a volume pair: p = b / 255 on material */
        else if (b->soft && !(ct && dep && q >= b2 && q <= b3)) b->soft[ob + x] = 0;
    }
    kind_cov(b, ob, m[2]);
}
static void box_read(const sample *s, const int64_t lo[3], const int64_t m[3], box *b)
{
    const int64_t R = s->rvoid, plo[3] = {lo[0] - R, lo[1] - R, lo[2] - R}, P[3] = {m[0] + 2 * R, m[1] + 2 * R, m[2] + 2 * R};
    const size_t V = (size_t)m[0] * m[1] * m[2];
    *b = (box){.lo = {lo[0], lo[1], lo[2]}, .m = {m[0], m[1], m[2]}, .ct = malloc(V), .kind = malloc(V), .ink = s->z[1] ? malloc(V) : nullptr,
               .dep = s->z[2] ? malloc(V) : nullptr, .soft = s->z[3] ? malloc(V) : nullptr, .cov = s->zv ? malloc(V) : nullptr};
    uint8_t *cp = malloc((size_t)P[0] * P[1] * P[2]), *d = malloc((size_t)P[0] * P[1] * P[2]);
    if (zarr_read(s->z[0], (int64_t[3]){plo[0] + s->co[0], plo[1] + s->co[1], plo[2] + s->co[2]}, P, cp) || (s->z[1] && zarr_read(s->z[1], lo, m, b->ink)) || (s->z[2] && zarr_read(s->z[2], lo, m, b->dep)) ||
        (s->z[3] && zarr_read(s->z[3], lo, m, b->soft)) || (s->zv && zarr_read(s->zv, lo, m, b->cov))) {
        fprintf(stderr, "data: %s: read failed\n", s->id);
        exit(1);
    }
    b->xcl = hx_clear(&s->xg, lo, m, b->ink, b->dep, b->soft);   /* the test exclusion: no target in its cells (dep 0) */
    edt_ctx e = {s, cp, d, {P[0], P[1], P[2]}, 0};
    par(P[0] * P[1], edt_x, &e);
    e.ax = 1, par(P[0], edt_yz, &e);
    e.ax = 0, par(P[1], edt_yz, &e);
    kind_ctx k = {s, cp, d, b};
    kind_tables(&k);
    par(m[0] * m[1], kind_row, &k);
    free(cp), free(d);
}

/* ---- the streaming pass: the labelled box, the hold-out, per-block kind counts and the evaluation tiles, once per sample (cached) ---- */
typedef struct { sample *s; const uint8_t *ink, *soft, *dep; int64_t z0, *hist[3]; pthread_mutex_t mu; } lab_ctx;   /* soft, dep: nullptr without */
static void lab_plane(void *c_, int64_t z)   /* plane z0 + z: labelled box and ink voxels per coordinate */
{
    lab_ctx *c = c_;
    sample *s = c->s;
    const int64_t *S = s->S;
    int64_t *h = calloc(S[1] + S[2], 8), lo[3] = {S[0], S[1], S[2]}, hi[3] = {0, 0, 0}, nz = 0, any = 0;
    for (int64_t y = 0; y < S[1]; y++)
        for (int64_t x = 0; x < S[2]; x++) {
            const size_t q = (size_t)((z * S[1] + y) * S[2] + x);
            const uint8_t v = c->ink[q];
            /* a label needs a face (dep != 0), as kind_row has it: a sparse ink array's absent chunks read as 0 = no ink, and counted as labelled
               they stretched the labelled box over the whole array (rev2-label 9). A soft target is a label too */
            if ((v == LABEL_UNK || (c->dep && !c->dep[q])) && !(c->soft && c->soft[q])) continue;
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
                const size_t q = (size_t)(((z - b->lo[0]) * S[1] + y) * S[2] + x);
                const int k = b->kind[q], sf = b->soft ? b->soft[q] : 0;
                if (p[s->ax] < s->ex_lo || p[s->ax] >= s->ex_hi) {
                    if (sf) o[T_INK] += sf - 1, o[T_PAP] += SOFT_U + 1 - sf;   /* counts become masses: p to ink, 1 - p to papyrus */
                    else o[k] += SOFT_U;
                }
                if ((k == T_INK || k == T_PAP || sf) && z >= g0[0] && z < g1[0] && y >= g0[1] && y < g1[1] && x >= g0[2] && x < g1[2])
                    atomic_store_explicit(&c->flag[(((z - g0[0]) / s->ec[0]) * c->g->nt[1] + (y - g0[1]) / s->ec[1]) * c->g->nt[2] + (x - g0[2]) / s->ec[2]], 1,
                                          memory_order_relaxed);
            }
}
static int stream(sample *s)
{
    const int64_t *S = s->S, P = S[1] * S[2];
    uint8_t *ink = malloc(SLAB * P), *soft = s->z[3] ? malloc(SLAB * P) : nullptr, *dep = s->z[2] ? malloc(SLAB * P) : nullptr;
    int64_t *hist[3] = {calloc(S[0], 8), calloc(S[1], 8), calloc(S[2], 8)};
    for (int a = 0; a < 3; a++) s->lab_lo[a] = S[a], s->lab_hi[a] = 0;
    lab_ctx L = {s, ink, soft, dep, 0, {hist[0], hist[1], hist[2]}, PTHREAD_MUTEX_INITIALIZER};
    int bad = 0;
    for (int64_t z0 = 0; !bad && z0 < S[0]; z0 += SLAB) {
        const int64_t nz = S[0] - z0 < SLAB ? S[0] - z0 : SLAB;
        L.z0 = z0;
        bad = zarr_read(s->z[1], (int64_t[3]){z0, 0, 0}, (int64_t[3]){nz, S[1], S[2]}, ink) || (soft && zarr_read(s->z[3], (int64_t[3]){z0, 0, 0}, (int64_t[3]){nz, S[1], S[2]}, soft)) ||
              (dep && zarr_read(s->z[2], (int64_t[3]){z0, 0, 0}, (int64_t[3]){nz, S[1], S[2]}, dep));
        if (!bad) par(nz, lab_plane, &L);
    }
    free(ink), free(soft), free(dep);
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
        s->xcl += b.xcl;
        box_free(&b);
    }
    if (s->xg.g) fprintf(stderr, "data: %s: the test exclusion took %lld band voxels out of its targets\n", s->id, (long long)s->xcl);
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

/* ---- a volume pair's tables (docs/DATA.md 9): the same per-block masses and evaluation tiles, from the pair's table arrays instead of a pass
   over every voxel (a scroll at 9.6 um is 1.3e12 of them). A table array is the ct or the soft array itself (kt 0) or a level of the same
   pyramid 2^kt times coarser, each of its voxels standing for 8^kt. Per 32^3 block: live = table CT > 0, material = table CT >= T_void, ink
   mass = the sum of b / 255 over material (the two arrays on one grid) or over everything, capped at the material (different grids);
   papyrus = material - ink, void = live - material. What the table does not resolve: the ring within R_void of material, which a window
   ignores, is counted as void here, and a coarse CT voxel is one value for 8^kt. These masses set the class weights and the draw of
   windows; the targets of a window are computed from the full-resolution arrays, exactly ---- */
enum { TAB = 256 };
/* the min over each 2^k cube of a T^3 u8 block: (T >> k)^3 values */
static uint8_t *cov_min(const uint8_t *f, int64_t T, int k)
{
    const int64_t m = T >> k, e = (int64_t)1 << k;
    uint8_t *o = malloc((size_t)(m * m * m));
    memset(o, 255, (size_t)(m * m * m));
    for (int64_t z = 0; z < T; z++)
        for (int64_t y = 0; y < T; y++)
            for (int64_t x = 0; x < T; x++) {
                uint8_t *q = o + ((z / e) * m + y / e) * m + x / e;
                const uint8_t v = f[(z * T + y) * T + x];
                *q = v < *q ? v : *q;
            }
    return o;
}   /* fine voxels per axis of one task: 8 blocks; (TAB >> kt)^3 table voxels are read at a time */
typedef struct { sample *s; const tgrid *g; _Atomic uint8_t *flag; int64_t tn[3]; } tab_ctx;
static void tab_tile(void *c_, int64_t i)
{
    const tab_ctx *c = c_;
    sample *s = c->s;
    const int64_t *S = s->S, t0[3] = {i / (c->tn[1] * c->tn[2]) * TAB, i / c->tn[2] % c->tn[1] * TAB, i % c->tn[2] * TAB}, *g0 = c->g->tlo, *g1 = c->g->thi;
    const int nb = TAB / BS;
    double (*acc)[4] = calloc((size_t)nb * nb * nb, sizeof *acc);   /* per block of the task, in fine voxels: live, material, ink mass, uncovered material */
    uint8_t *v[2] = {nullptr, nullptr};
    int64_t m[2];
    for (int a = 0; a < 2; a++) {
        m[a] = TAB >> s->kt[a];
        v[a] = malloc((size_t)(m[a] * m[a] * m[a]));
        if (a && s->test) continue;   /* a test sample has no training masses: its tiles need the CT only */
        const int64_t lo[3] = {t0[0] >> s->kt[a], t0[1] >> s->kt[a], t0[2] >> s->kt[a]}, n[3] = {m[a], m[a], m[a]};
        if (zarr_read(s->zt[a], lo, n, v[a])) { fprintf(stderr, "data: %s: read failed\n", s->id); exit(1); }
    }
    const int same = s->kt[0] == s->kt[1];
    /* the coverage at each table's grid: a table voxel is covered when every fine voxel under it is (cov read at the fine grid, the min over
       each 2^kt cube; nullptr: no coverage array) */
    uint8_t *cv[2] = {nullptr, nullptr};
    if (s->zv) {
        uint8_t *fine = malloc((size_t)TAB * TAB * TAB);
        if (zarr_read(s->zv, t0, (int64_t[3]){TAB, TAB, TAB}, fine)) { fprintf(stderr, "data: %s: read failed\n", s->id); exit(1); }
        for (int a = 0; a < 2; a++) cv[a] = cov_min(fine, TAB, s->kt[a]);
        free(fine);
    }
    for (int a = 0; a < 2 && !s->test; a++) {   /* the whole volume: a training range is taken out of the blocks when the sample is opened (vol_zone) */
        const int k = s->kt[a];
        const double w = (double)((int64_t)1 << 3 * k);
        for (int64_t z = 0; z < m[a]; z++) {
            if (t0[0] + (z << k) >= S[0]) continue;
            for (int64_t y = 0; y < m[a]; y++)
                for (int64_t x = 0; x < m[a]; x++) {
                    const size_t q = (size_t)((z * m[a] + y) * m[a] + x);
                    double *o = acc[(((z << k) / BS) * nb + (y << k) / BS) * nb + (x << k) / BS];
                    const int cov = !cv[a] || cv[a][q];
                    if (!a) o[0] += v[0][q] ? w : 0, o[cov ? 1 : 3] += v[0][q] >= s->tvoid ? w : 0;
                    else if (cov && (!same || v[0][q] >= s->tvoid)) o[2] += w * v[1][q] * (1 / 255.0);
                }
        }
    }
    for (int64_t z = 0; z < m[0]; z++)   /* evaluation tiles: those with material in the evaluation zone */
        for (int64_t y = 0; y < m[0]; y++)
            for (int64_t x = 0; x < m[0]; x++) {
                const int64_t f[3] = {t0[0] + (z << s->kt[0]), t0[1] + (y << s->kt[0]), t0[2] + (x << s->kt[0])};
                if (v[0][(z * m[0] + y) * m[0] + x] < s->tvoid || (cv[0] && !cv[0][(z * m[0] + y) * m[0] + x]) || f[0] < g0[0] || f[0] >= g1[0] || f[1] < g0[1] || f[1] >= g1[1] || f[2] < g0[2] || f[2] >= g1[2]) continue;
                atomic_store_explicit(&c->flag[(((f[0] - g0[0]) / s->ec[0]) * c->g->nt[1] + (f[1] - g0[1]) / s->ec[1]) * c->g->nt[2] + (f[2] - g0[2]) / s->ec[2]], 1,
                                      memory_order_relaxed);
            }
    for (int bz = 0; bz < nb; bz++)
        for (int by = 0; by < nb; by++)
            for (int bx = 0; bx < nb; bx++) {
                const int64_t B[3] = {t0[0] / BS + bz, t0[1] / BS + by, t0[2] / BS + bx};
                if (B[0] >= s->bn[0] || B[1] >= s->bn[1] || B[2] >= s->bn[2]) continue;
                const double *a = acc[(bz * nb + by) * nb + bx], full = (double)BS * BS * BS, live = fmin(a[0], full), mat = fmin(a[1], live), ink = fmin(a[2], mat),
                             unc = fmin(a[3], live - mat);   /* uncovered material: no target, neither papyrus nor void */
                int32_t *o = s->bc[(B[0] * s->bn[1] + B[1]) * s->bn[2] + B[2]];
                o[T_INK] = (int32_t)lrint(ink * SOFT_U), o[T_PAP] = (int32_t)lrint(mat * SOFT_U) - o[T_INK], o[T_VOID] = (int32_t)lrint((live - mat - unc) * SOFT_U);
            }
    free(acc), free(v[0]), free(v[1]), free(cv[0]), free(cv[1]);
}
/* a volume pair's zones from the cfg's z range, and (training) the range taken out of the cached whole-volume block masses: each block
   keeps the share of its z extent that lies outside the range. The table of a training pair therefore does not depend on the range, and
   moving the held-out slab costs no new pass */
static void vol_zone(sample *s, int cut)
{
    const int64_t *S = s->S;
    for (int a = 0; a < 3; a++) s->lab_lo[a] = 0, s->lab_hi[a] = S[a];
    s->ax = 0;
    const int ranged = s->zr[1] > s->zr[0];
    const int64_t r0 = ranged ? s->zr[0] : 0, r1 = ranged ? (s->zr[1] < S[0] ? s->zr[1] : S[0]) : S[0];
    if (s->test) s->ex_lo = 0, s->ex_hi = S[0], s->hold_lo = r0, s->hold_hi = r1;     /* evaluated inside the range (all of it without one), never trained on */
    else s->ex_lo = ranged ? r0 : 0, s->ex_hi = ranged ? r1 : 0, s->hold_lo = s->hold_hi = 0;   /* trained on outside the range */
    if (!cut || s->test || s->ex_hi <= s->ex_lo) return;
    for (int64_t bz = 0; bz < s->bn[0]; bz++) {
        const int64_t a = bz * BS > s->ex_lo ? bz * BS : s->ex_lo, e = (bz + 1) * BS < s->ex_hi ? (bz + 1) * BS : s->ex_hi, in = e > a ? e - a : 0;
        if (!in) continue;
        for (int64_t i = bz * s->bn[1] * s->bn[2]; i < (bz + 1) * s->bn[1] * s->bn[2]; i++)
            for (int k = 0; k < T_N; k++) s->bc[i][k] = (int32_t)((int64_t)s->bc[i][k] * (BS - in) / BS);
    }
}
static int table(sample *s)
{
    const int64_t *S = s->S;
    vol_zone(s, 0);
    tgrid g;
    tile_grid(s, &g);
    _Atomic uint8_t *flag = calloc(g.nt[0] * g.nt[1] * g.nt[2] + 1, 1);
    s->bc = calloc(s->bn[0] * s->bn[1] * s->bn[2], sizeof *s->bc);
    tab_ctx c = {s, &g, flag, {(S[0] + TAB - 1) / TAB, (S[1] + TAB - 1) / TAB, (S[2] + TAB - 1) / TAB}};
    par(c.tn[0] * c.tn[1] * c.tn[2], tab_tile, &c);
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
/* a linked ct (ct_origin: the scan's whole level, read only inside the box): its resolved path and array metadata (.zarray / zarr.json, size
   and time), not a walk over every chunk of the scan level (rev-data 12: minutes on the NAS, for an array no build changes) */
static uint64_t link_sig(const char *rp)
{
    uint64_t h = crc32(0, (const Bytef *)rp, (uInt)strlen(rp));
    for (int k = 0; k < 2; k++) {
        char m[PATH_MAX + 16];
        struct stat st;
        snprintf(m, sizeof m, "%s/%s", rp, k ? "zarr.json" : ".zarray");
        if (stat(m, &st)) continue;
        h = rng(&h) ^ (uint64_t)st.st_size ^ ((uint64_t)st.st_mtim.tv_sec * 1000000000ull + (uint64_t)st.st_mtim.tv_nsec) * 31;
    }
    return h;
}
static uint64_t cache_key(const sample *s, const char *path)
{
    char p[1100];
    uint64_t k = CACHE_V;
    for (int a = 0; a < 6; a++) {   /* an array may be a link to another sample's (ultra xfer links ct and dep): the files it resolves to */
        char rp[PATH_MAX];
        snprintf(p, sizeof p, "%s/%s", path, (const char *[]){"ct", "ink", "dep", "soft", "ct_tab", "soft_tab"}[a]);
        dsig = 0;
        if (realpath(p, rp)) {
            if (!a && s->lk) dsig = link_sig(rp);
            else droot = strlen(rp), nftw(rp, dsig_cb, 16, FTW_PHYS);
        }
        k = rng(&k) ^ dsig;
    }
    if (s->lk) k = rng(&k) ^ 0x6c6b32;   /* ct_origin samples: the labelled box needs dep != 0 since 2026-12-04 (rev2-label 9): their caches re-stream once */
    if (s->zv) {   /* the coverage (only when there is one: other samples keep their caches) */
        char rp[PATH_MAX];
        snprintf(p, sizeof p, "%s/cov", path);
        dsig = 0;
        if (realpath(p, rp)) droot = strlen(rp), nftw(rp, dsig_cb, 16, FTW_PHYS);
        k = rng(&k) ^ dsig ^ 0x636f76;
    }
    const int64_t v[] = {s->crc, s->test, s->ec[0], s->ec[1], s->ec[2], s->tvoid, s->rvoid, s->band[0], s->band[1], s->deep[0], s->deep[1], BS, SPLIT_MODE, s->z[3] != nullptr, SOFT_U,
                         s->vol, s->kt[0], s->kt[1], s->test ? s->zr[0] : 0, s->test ? s->zr[1] : 0,   /* a training pair's table is the whole volume's */
                         (int64_t)s->xg.sig, s->xg.n[0], s->xg.n[1], s->xg.n[2]};   /* the test exclusion's cells */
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
/* the group's ct array; where the local link is absent (a group shipped without its CT, e.g. to a pod) the array at the sample's URL:
   attribute "ct_url", else "source_url" (a labelled group's source_url names the CT level it links, a pair's the level it pairs; a
   "file://" prefix is a local path). Reads go through the zarr chunk cache; with the cfg key `zarr_cache DIR` the fetched objects are also
   kept on disk there, up to half the free space of DIR at the first open (one budget for all arrays: zarr.h) */
static const char *zcache_dir;   /* the cfg's zarr_cache, set by data_open */
static zarr *ct_open(const sample *s, const char *f)
{
    struct stat st;
    if (!lstat(f, &st) && !stat(f, &st)) return zarr_open(f, nullptr, 0);   /* the link (or array) is there and resolves */
    const char *u = s->cturl && *s->cturl ? s->cturl : s->source;
    if (!u || !*u) return nullptr;
    if (!strncmp(u, "file://", 7)) u += 7;
    const char *cd = zcache_dir;
    struct statvfs fs;
    static int64_t cap0 = -1;   /* once a process: later opens would see the free space the cache itself took */
    if (cap0 < 0 && cd && *cd) cap0 = !statvfs(cd, &fs) ? (int64_t)fs.f_bavail * (int64_t)fs.f_frsize / 2 : 0;
    const int64_t cap = cd && *cd && cap0 > 0 ? cap0 : 0;
    zarr *z = zarr_open(u, cap > 0 ? cd : nullptr, cap);
    fprintf(stderr, "data: %s absent: ct from %s%s%s\n", f, u, cap > 0 ? ", disk cache " : "", cap > 0 ? cd : "");
    return z;
}
/* the array NAME of group PATH: the group's own entry (a link, usually to a local copy) where it resolves, else the URL the attribute
   NAME_url gives (a local path, file:// or https; e.g. a pair's soft targets linked to the desk's /data copy, the NAS store as the
   fallback). Writes the path to open into f; 0 when neither is there */
static int arr_at(const char *path, const char *name, const char *url, char *f, size_t n)
{
    struct stat st;
    snprintf(f, n, "%s/%s", path, name);
    if (!stat(f, &st)) return 1;
    if (!url || !*url) return 0;
    snprintf(f, n, "%s", strncmp(url, "file://", 7) ? url : url + 7);
    fprintf(stderr, "data: %s/%s absent: %s from %s\n", path, name, name, f);
    return 1;
}
/* The guard on what the sample reads, not only on what its attributes say (rev-data 4): every array it opens (the ct link's target or the URL
   ct_open falls back to, ct_url, soft's link or soft_url, soft_tab_url, the table links), against a box that also holds where ct_origin and
   the arrays' shape put the sample (a ct_origin group, a volume pair); a box_level0 that disagrees with them (stale after a re-link) is
   refused. REFUSE refuses a hit; ALLOW marks the run for a training sample. 0 / -1 */
static int guard_reads(const sample *s, const char *path, int lk, int hasbox, int test)
{
    const int64_t f = (int64_t)1 << s->level;
    double hb[6];
    int known = lk || s->vol;
    for (int a = 0; a < 3; a++) {
        /* a pair's arrays start at its box (pair.c: 0, the whole level): their shape gives the extent */
        const double o = s->vol ? (hasbox ? s->box[2 * a] : 0) : (double)(s->co[a] * f);
        hb[2 * a] = o, hb[2 * a + 1] = o + (double)(s->S[a] * f);
        if (known && hasbox && (hb[2 * a] < s->box[2 * a] - f || hb[2 * a + 1] > s->box[2 * a + 1] + f)) {
            fprintf(stderr, "data: %s: refused: box_level0 axis %d is %.0f..%.0f, but %s put the sample at %.0f..%.0f (level-0 voxels): stale attributes\n", path, a,
                    s->box[2 * a], s->box[2 * a + 1], s->vol ? "the arrays' shape" : "ct_origin and the arrays' shape", hb[2 * a], hb[2 * a + 1]);
            return -1;
        }
        if (known && hasbox) hb[2 * a] = fmin(hb[2 * a], s->box[2 * a]), hb[2 * a + 1] = fmax(hb[2 * a + 1], s->box[2 * a + 1]);
        else if (hasbox) hb[2 * a] = s->box[2 * a], hb[2 * a + 1] = s->box[2 * a + 1];
    }
    known |= hasbox;
    char rp[6][PATH_MAX], f2[1100];
    const char *what[9] = {}, *nm[9] = {};
    int nw = 0;
    snprintf(f2, sizeof f2, "%s/ct", path);
    if (realpath(f2, rp[0])) what[nw] = rp[0], nm[nw++] = "the ct link's target";
    else what[nw] = s->cturl && *s->cturl ? s->cturl : s->source, nm[nw++] = "the ct URL read";
    what[nw] = s->cturl, nm[nw++] = "ct_url";
    what[nw] = s->softurl[0], nm[nw++] = "soft_url";
    what[nw] = s->softurl[1], nm[nw++] = "soft_tab_url";
    what[nw] = s->softat, nm[nw++] = "the soft array read";
    for (int k = 0; k < 2; k++) {
        snprintf(f2, sizeof f2, "%s/%s", path, k ? "soft_tab" : "ct_tab");
        if (realpath(f2, rp[1 + k])) what[nw] = rp[1 + k], nm[nw++] = k ? "the soft_tab link's target" : "the ct_tab link's target";
    }
    for (int i = 0; i < nw; i++) {
        if (!what[i] || !*what[i]) continue;
        char why[400];
        if (!data_reserved_hit(what[i], known ? hb : nullptr, why, sizeof why)) continue;
        if (!data_reserved_allow()) { fprintf(stderr, "data: %s: refused: %s %s: %s\n", path, nm[i], what[i], why); return -1; }
        if (!test) data_saw_mark(why);
    }
    return 0;
}

static int load(const char *path, int test, const int64_t zr[2], const int n[3], sample *s, hxgrid *xg)
{
    *s = (sample){.test = test, .zr = {zr[0], zr[1]}};
    if (xg) s->xg = *xg, *xg = (hxgrid){};   /* the test exclusion's cells (data_open): the sample's now */
    json *a = zarr_attrs(path);
    if (!a) { fprintf(stderr, "data: %s: no group attributes\n", path); return -1; }
    s->source = str(a, "source_url");
    s->voxel_um = json_num(json_get(a, "voxel_size_um"), 0);
    s->mm2 = json_num(json_get(a, "labelled_mm2"), 0);
    s->tvoid = (int)json_num(json_get(a, "void_below"), -1);
    s->rvoid = (int)json_num(json_get(a, "void_radius"), -1);
    s->air = json_num(json_get(a, "scan_air"), NAN), s->pap = json_num(json_get(a, "scan_papyrus"), NAN);
    s->noise = json_num(json_get(a, "scan_noise"), NAN), s->blur = json_num(json_get(a, "scan_blur"), NAN);
    s->teacher = str(a, "soft_fine");
    s->cturl = str(a, "ct_url"), s->softurl[0] = str(a, "soft_url"), s->softurl[1] = str(a, "soft_tab_url");
    s->path = strdup(path), s->level = (int)json_num(json_get(a, "level"), 0);
    s->vol = !strcmp(json_str(json_get(a, "targets"), ""), "volume");
    const json *b = json_get(a, "box_level0"), *bd = json_get(a, "band"), *co = json_get(a, "ct_origin");
    const int lk = co && co->n == 3;
    s->lk = lk;
    for (int d = 0; d < 3 && lk; d++) s->co[d] = (int64_t)json_num(json_at(co, d), 0);
    const int hasbox = b && b->n == 3, hasband = bd && bd->n == 2;
    for (int i = 0; i < 6 && hasbox; i++) s->box[i] = json_num(json_at(json_at(b, i / 2), i % 2), 0);
    for (int i = 0; i < 2 && hasband; i++) s->band[i] = (int)json_num(json_at(bd, i), 0);
    const int saw = attrs_saw(a);   /* the target or its teacher saw reserved data */
    if (attrs_complete(a, path) < 0) {
        json_free(a);
        return -1;
    }
    const json *dd = json_get(a, "band_deep");
    s->deep[0] = 1, s->deep[1] = 0;
    for (int i = 0; i < 2 && dd && dd->n == 2; i++) s->deep[i] = (int)json_num(json_at(dd, i), 0);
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
    /* the reserved switch: REFUSE refuses; ALLOW takes it, and a training sample marks the run (an evaluation sample is only run on, which
       the prize rule allows) */
    if (data_reserved_hit(s->source, hasbox ? s->box : nullptr, why, sizeof why)) {
        if (!data_reserved_allow()) { fprintf(stderr, "data: %s: refused: %s\n", path, why); return -1; }
        if (!test) data_saw_mark(why);
    }
    if (saw) {
        if (!data_reserved_allow()) { fprintf(stderr, "data: %s: refused: its attributes say saw_reserved (reserved refuse)\n", path); return -1; }
        if (!test) data_saw_mark("a training sample's target or teacher saw reserved data");
    }
    if (!esrf(s->source) && !dls(s->source)) {
        fprintf(stderr, "data: %s: refused, %s is neither an ESRF BM18 2025-2026 volume nor a resampled DLS fragment store\n", path, s->source);
        return -1;
    }
    if (s->tvoid < 1 || s->rvoid < 0 || s->rvoid > 9 || (!s->vol && (!hasband || s->band[1] < s->band[0])) ||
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
    if (zr[1] > zr[0] && !s->vol) { fprintf(stderr, "data: %s: a z range in the cfg is for volume pairs (\"targets\": \"volume\") only\n", path); return -1; }
    for (int k = 0; k < 3; k++) {
        if (s->vol && k) continue;   /* a volume pair has no ink and no dep: its targets are its soft array's */
        snprintf(f, sizeof f, "%s/%s", path, (const char *[]){"ct", "ink", "dep"}[k]);
        if (!(s->z[k] = k ? zarr_open(f, nullptr, 0) : ct_open(s, f))) { fprintf(stderr, "data: %s: cannot open array %s\n", path, f); return -1; }
    }
    for (int k = 0; k < 3; k++) {   /* with ct_origin the box is ink's and ct holds it at the origin */
        if (s->vol && k) continue;
        for (int d = 0; d < 3; d++) {
            if (!k) s->S[d] = zarr_shape(s->z[lk && !s->vol ? 1 : 0])[d];
            const int64_t e = zarr_shape(s->z[k])[d];
            if (lk && !k ? s->co[d] < 0 || s->co[d] + s->S[d] > e : e != s->S[d]) { fprintf(stderr, "data: %s: array shapes differ\n", path); return -1; }
        }
    }
    /* soft targets (ultra xfer, docs/DATA.md 7) are optional: read when the group has an array "soft". The guard above has already passed on
       the group's source and box, which is all it looks at: a soft sample is refused exactly where a hard one is */
    char sa[1100];
    const int has_soft = arr_at(path, "soft", s->softurl[0], sa, sizeof sa);
    for (int v3 = 0; v3 < 2 && !s->z[3] && has_soft; v3++) {
        snprintf(f, sizeof f, "%s/%s", sa, v3 ? "zarr.json" : ".zarray");
        const int64_t mn = http_get(f, &raw);
        if (mn < 0) continue;
        free(raw);
        snprintf(f, sizeof f, "%s", sa);
        char rp[PATH_MAX];
        s->softat = strdup(realpath(sa, rp) ? rp : sa);
        if (!(s->z[3] = zarr_open(f, nullptr, 0))) { fprintf(stderr, "data: %s: cannot open array %s\n", path, f); return -1; }
        for (int d = 0; d < 3; d++) if (zarr_shape(s->z[3])[d] != s->S[d]) { fprintf(stderr, "data: %s: array shapes differ\n", path); return -1; }
    }
    /* the teacher's coverage (ultra carry via ultra pair: the link "cov"; 0 = no target): optional, on the sample's grid */
    char cvp[1100];
    if (arr_at(path, "cov", nullptr, cvp, sizeof cvp)) {
        if (!(s->zv = zarr_open(cvp, nullptr, 0))) { fprintf(stderr, "data: %s: cannot open array %s\n", path, cvp); return -1; }
        for (int d = 0; d < 3; d++) if (zarr_shape(s->zv)[d] != s->S[d]) { fprintf(stderr, "data: %s: cov is not on the sample's grid\n", path); return -1; }
        zarr_partial(s->zv, 1);
    }
    /* windows rarely share chunks: a box's edge chunks decode only the volcomp substreams it needs (zarr_partial) */
    for (int k = 0; k < 4; k++) if (s->z[k]) zarr_partial(s->z[k], 1);
    if (guard_reads(s, path, lk, hasbox, test)) return -1;
    /* a volume pair's soft store must be whole where the sample is used (rev-data 3): its unwritten shards read as fill 0, which is p = 0 (confident
       papyrus) on every material voxel. A shard of ct with no soft shard over it, in the training zone (outside the z range) of a training pair
       or the evaluation zone (inside it) of a test pair, refuses the sample; a remote store (https) is not listed. Only a sharded soft store is
       checked: a teacher's store is written shard by shard, every shard (the published ones and their copies hold a shard wherever ct has one),
       while an unsharded array written by zarr_write leaves all-zero chunks out, so an absent chunk there is zeros, not unwritten */
    if (s->vol && s->z[3] && strstr(zarr_codec(s->z[3]), "sharding")) {
        snprintf(f, sizeof f, "%s/ct", path);
        const int ranged = zr[1] > zr[0];
        const int64_t miss = hx_missing_z(f, sa, ranged ? zr[0] : 0, ranged ? zr[1] : 0, test && ranged);
        if (miss > 0) {
            fprintf(stderr, "data: %s: refused: %lld shards of its ct have no shard of soft (%s) in the %s zone: a store still being written?\n", path, (long long)miss, sa,
                    test ? "evaluation" : "training");
            return -1;
        }
        if (miss < 0) fprintf(stderr, "data: %s: the completeness of soft (%s) against ct is not checked (not both local arrays)\n", path, sa);
    }
    /* the inference crop (NETSPEC 5: 2.5 mm, the largest multiple of 8 voxels within it: 288 at 8.64 um, 264 at 9.362 um) on a window padded to
       a multiple of 32; tests with a smaller training window use that */
    const int crop = 8 * (int)floor(2500 / (8 * s->voxel_um)), side = (crop + 31) / 32 * 32;
    for (int a = 0; a < 3; a++) s->ec[a] = side <= n[a] ? crop : n[a], s->en[a] = side <= n[a] ? side : n[a];
    for (int a = 0; a < 3; a++) s->bn[a] = (s->S[a] + BS - 1) / BS;
    char tabp[2][1100] = {};   /* the table arrays opened */
    if (s->vol) {
        if (!s->z[3]) { fprintf(stderr, "data: %s: a volume pair needs an array soft\n", path); return -1; }
        for (int a = 0; a < 2; a++) {   /* the table arrays: ct_tab / soft_tab if the group has them, else the arrays themselves */
            char ta[1100];
            int64_t mn = -1;
            if (arr_at(path, a ? "soft_tab" : "ct_tab", a ? s->softurl[1] : nullptr, ta, sizeof ta)) {
                snprintf(f, sizeof f, "%s/zarr.json", ta);
                mn = http_get(f, &raw);
                if (mn < 0) snprintf(f, sizeof f, "%s/.zarray", ta), mn = http_get(f, &raw);
                if (mn >= 0) free(raw);
            }
            if (mn >= 0) snprintf(f, sizeof f, "%s", ta);
            else if (a) snprintf(f, sizeof f, "%s", sa);
            else snprintf(f, sizeof f, "%s/ct", path);
            snprintf(tabp[a], sizeof tabp[a], "%s", f);
            if (!(s->zt[a] = zarr_open(f, nullptr, 0))) { fprintf(stderr, "data: %s: cannot open array %s\n", path, f); return -1; }
            for (s->kt[a] = 0; s->kt[a] < 4; s->kt[a]++) {   /* 2^kt times coarser, the last plane rounded up or down */
                int ok = 1;
                for (int d = 0; d < 3; d++) { const int64_t t = zarr_shape(s->zt[a])[d]; ok &= t == s->S[d] >> s->kt[a] || t == (s->S[d] + ((int64_t)1 << s->kt[a]) - 1) >> s->kt[a]; }
                if (ok) break;
            }
            if (s->kt[a] == 4) { fprintf(stderr, "data: %s: %s is not the array's grid nor 2, 4 or 8 times coarser\n", path, f); return -1; }
        }
        /* the training masses come from the soft table: whole over ct's table in the training zone, as soft is over ct above */
        if (!test && s->kt[0] == s->kt[1] && strcmp(tabp[1], sa) && strstr(zarr_codec(s->zt[1]), "sharding")) {
            const int ranged = zr[1] > zr[0], k = s->kt[0];
            const int64_t miss = hx_missing_z(tabp[0], tabp[1], ranged ? zr[0] >> k : 0, ranged ? (zr[1] + ((int64_t)1 << k) - 1) >> k : 0, 0);
            if (miss > 0) {
                fprintf(stderr, "data: %s: refused: %lld shards of its ct table (%s) have no shard of its soft table (%s): a store still being written?\n", path,
                        (long long)miss, tabp[0], tabp[1]);
                return -1;
            }
        }
    }
    cache_name(path, s->test, f, sizeof f);
    const uint64_t key = cache_key(s, path);
    const int64_t nb = s->bn[0] * s->bn[1] * s->bn[2];
    const int cached = !cache_load(s, f, key);
    if (cached && !s->vol) return 0;
    const double t0 = now();
    if (!cached) {
        if (s->vol ? table(s) : stream(s)) return -1;
        fprintf(stderr, "data: %s: %s %.1f s, cached in %s\n", s->id, s->vol ? "table pass" : "streaming pass", now() - t0, f);
        if (s->vol) cache_save(s, f, key);   /* before the range is taken out */
    }
    if (s->vol) vol_zone(s, 1);
    int64_t u[T_N] = {};
    for (int64_t i = 0; i < nb; i++) for (int k = 0; k < T_N; k++) u[k] += s->bc[i][k];
    for (int k = 0; k < T_N; k++) s->cnt[k] = (double)(u[k] / SOFT_U) + (double)(u[k] % SOFT_U) / SOFT_U;   /* voxels; whole numbers stay exact */
    if (!s->vol) cache_save(s, f, key);
    return 0;
}

static void sfree(sample *s)
{
    for (int k = 0; k < 4; k++) if (s->z[k]) zarr_close(s->z[k]);
    for (int k = 0; k < 2; k++) if (s->zt[k]) zarr_close(s->zt[k]);
    if (s->zv) zarr_close(s->zv);
    free(s->object), free(s->source), free(s->cturl), free(s->softurl[0]), free(s->softurl[1]), free(s->softat), free(s->path), free(s->teacher), free(s->bc), free(s->to);
    hx_grid_free(&s->xg);
}
void data_close(data *d)
{
    if (!d) return;
    for (int i = 0; i < d->ns; i++) sfree(&d->s[i]);
    free(d->s), free(d->ev), free(d->cum), free(d);
}

/* ---- the test exclusion (holdout.h, docs/DATA.md 10) ----
   Where a cfg trains and tests on one scan, the test label groups' labelled voxels (dep != 0) plus cfg test_margin_um, and the test volume
   pairs' evaluation zones (their z range as the cfg draws it: the slab's edge is the user's, no margin), are taken out of every training label
   group on that scan (its targets there are none), and a training volume pair on it must hold all of them inside its own held-out z range.
   A sample's place on the scan: ct_origin, else box_level0, at its level */
typedef struct { char scan[256]; int ok, vol, level; int64_t org[3], S[3]; double um, box[6]; } xinfo;
static int xinfo_read(const char *path, xinfo *I)
{
    *I = (xinfo){};
    json *a = zarr_attrs(path);
    if (!a) return -1;
    const char *src = json_str(json_get(a, "source_url"), nullptr);
    const json *co = json_get(a, "ct_origin"), *b = json_get(a, "box_level0");
    I->vol = !strcmp(json_str(json_get(a, "targets"), ""), "volume");
    I->level = (int)json_num(json_get(a, "level"), 0);
    I->um = json_num(json_get(a, "voxel_size_um"), 0);
    const int hasbox = b && b->n == 3;
    for (int i = 0; i < 6 && hasbox; i++) I->box[i] = json_num(json_at(json_at(b, i / 2), i % 2), 0);
    for (int d = 0; d < 3; d++) I->org[d] = co && co->n == 3 ? (int64_t)json_num(json_at(co, d), 0) : hasbox ? (int64_t)I->box[2 * d] >> I->level : 0;
    I->ok = src && *src && (co && co->n == 3 || hasbox) && I->um > 0;
    if (src) hx_scan_key(src, I->scan, sizeof I->scan);
    json_free(a);
    if (!I->ok || I->vol) return 0;
    char p[1100];
    snprintf(p, sizeof p, "%s/dep", path);
    zarr *z = zarr_open(p, nullptr, 0);
    if (!z) return I->ok = 0, 0;
    memcpy(I->S, zarr_shape(z), sizeof I->S);
    zarr_close(z);
    return 0;
}
/* where the scans' registration records are (ssl_data.h SSLD_XFORMS; the tests point it at their own) */
static const char *excl_xforms = SSLD_XFORMS;
/* what is held out of training: a test sample's footprint (label groups: band voxels, with the margin; pairs: the evaluation zone, without), or a
   region of holdout.c's table (without), each on its own scan */
typedef struct { char scan[256], scroll[256]; hfoot F; int margin; char name[200]; } xitem;
typedef struct { char scan[256]; int item, st; hfoot F; } xmapped;   /* an item carried to another scan (st: hx_map_open's) */
/* xg[i]: sample i's exclusion grid (training label groups); 0, or -1 with a message (a refusal) */
static int excl_plan(const cfg *c, hxgrid *xg)
{
    const double t0 = now();
    const int N = c->nsamples;
    xinfo *I = calloc(N ? N : 1, sizeof *I);
    char (*scroll)[256] = calloc(N ? N : 1, sizeof *scroll);
    int bad = 0;
    for (int i = 0; i < N; i++) xinfo_read(c->samples[i].path, &I[i]), hx_scan_scroll(I[i].scan, scroll[i], sizeof scroll[i]);   /* an unreadable group: load refuses it */
    /* the items: every test sample with a training sample on its scroll, and the held regions of the scrolls trained on */
    xitem *X = calloc((size_t)N + 16, sizeof *X);
    int nx = 0;
    for (int j = 0; j < N && !bad; j++) {
        if (!c->samples[j].test || !*I[j].scan) continue;
        int ntr = 0;
        for (int k = 0; k < N; k++) ntr += !c->samples[k].test && !strcmp(scroll[k], scroll[j]);
        if (!ntr) continue;
        if (!I[j].ok) {
            fprintf(stderr, "data: %s: refused: a test sample on the scroll of training samples (%s) whose place on its scan (ct_origin or box_level0, level, "
                    "voxel_size_um%s) is not known: the test exclusion needs it\n", c->samples[j].path, scroll[j], I[j].vol ? "" : ", a local dep array");
            bad = 1;
            break;
        }
        xitem *x = &X[nx];
        snprintf(x->scan, sizeof x->scan, "%s", I[j].scan), snprintf(x->scroll, sizeof x->scroll, "%s", scroll[j]);
        const char *sl = strrchr(c->samples[j].path, '/');
        snprintf(x->name, sizeof x->name, "the test sample %s", sl ? sl + 1 : c->samples[j].path);
        if (I[j].vol) {   /* a test pair: its evaluation zone (the z range, else the whole volume) */
            const int64_t L = I[j].level, b0 = (int64_t)I[j].box[0];   /* the z range is in the pair's own voxels: from its box's level-0 z */
            const int64_t z0 = c->samples[j].z1 > c->samples[j].z0 ? b0 + (c->samples[j].z0 << L) : b0,
                          z1 = c->samples[j].z1 > c->samples[j].z0 ? b0 + (c->samples[j].z1 << L) : (int64_t)I[j].box[1];
            hx_foot_box(&x->F, (const int64_t[3]){z0, (int64_t)I[j].box[2], (int64_t)I[j].box[4]}, (const int64_t[3]){z1, (int64_t)I[j].box[3], (int64_t)I[j].box[5]});
        } else if (hx_foot_group(c->samples[j].path, I[j].org, I[j].level, &x->F)) { bad = 1; break; }
        else x->margin = 1;
        nx++;
    }
    for (int r = 0; c->held_regions && !bad; r++) {
        const char *sc, *why;
        hbox hb;
        if (hx_held(r, &sc, &hb, &why)) break;
        xitem *x = &X[nx];
        snprintf(x->scan, sizeof x->scan, "%s", sc), hx_scan_scroll(sc, x->scroll, sizeof x->scroll);
        int ntr = 0;
        for (int k = 0; k < N; k++) ntr += !c->samples[k].test && !strcmp(scroll[k], x->scroll);
        if (!ntr) continue;
        snprintf(x->name, sizeof x->name, "%s", why);
        hx_foot_box(&x->F, hb.lo, hb.hi);
        nx++;
    }
    /* every training sample against the items of its scroll: on its own scan as they are, on another scan through the registration records */
    xmapped *M = nullptr;
    int nm = 0;
    const hfoot **fp = calloc((size_t)nx + 1, sizeof *fp), **fz = calloc((size_t)nx + 1, sizeof *fz);
    for (int j = 0; j < N && !bad; j++) {
        if (c->samples[j].test || !*I[j].scan) continue;
        int nf = 0, nz = 0;
        char names[1024] = "";
        const char *sl = strrchr(c->samples[j].path, '/');
        sl = sl ? sl + 1 : c->samples[j].path;
        for (int k = 0; k < nx && !bad; k++) {
            if (strcmp(X[k].scroll, scroll[j])) continue;
            if (!I[j].ok) {
                fprintf(stderr, "data: %s: refused: %s is on its scroll and its place on its scan (ct_origin or box_level0, level, voxel_size_um%s) is not known: "
                        "the test exclusion needs it\n", c->samples[j].path, X[k].name, I[j].vol ? "" : ", a local dep array");
                bad = 1;
                break;
            }
            const hfoot *f = &X[k].F;
            if (strcmp(X[k].scan, I[j].scan)) {   /* another scan of the scroll */
                int q = 0;
                while (q < nm && (M[q].item != k || strcmp(M[q].scan, I[j].scan))) q++;
                if (q == nm) {
                    M = realloc(M, (size_t)(nm + 1) * sizeof *M);
                    M[nm] = (xmapped){.item = k};
                    snprintf(M[nm].scan, sizeof M[nm].scan, "%s", I[j].scan);
                    hxmap mp;
                    M[nm].st = hx_map_open(excl_xforms, X[k].scan, I[j].scan, &mp);
                    if (!M[nm].st) {
                        hx_map_foot(&mp, &X[k].F, &M[nm].F);
                        fprintf(stderr, "data: %s carried from scan %s to scan %s through %s%s%s\n", X[k].name, X[k].scan, I[j].scan, mp.dir[0], mp.n > 1 ? " and " : "", mp.n > 1 ? mp.dir[1] : "");
                    }
                    hx_map_close(&mp);
                    nm++;
                }
                if (M[q].st) {
                    fprintf(stderr, "data: %s: refused: %s is on scan %s of its scroll, and %s under %s/%s/transforms joins that scan to this sample's %s: "
                            "where it lies here is not known\n", c->samples[j].path, X[k].name, X[k].scan, M[q].st > 0 ? "no registration record" : "a registration record that cannot be read",
                            excl_xforms, scroll[j], I[j].scan);
                    bad = 1;
                    break;
                }
                f = &M[q].F;
            }
            if (X[k].margin) fp[nf++] = f;
            else fz[nz++] = f;
            snprintf(names + strlen(names), sizeof names - strlen(names), "%s%s", *names ? ", " : "", X[k].name);
        }
        if (bad || !(nf + nz)) continue;
        const double m = c->test_margin_um / I[j].um;   /* voxels of the sample's level */
        if (!I[j].vol) {
            hxgrid zg = {};
            if (hx_grid(fp, nf, I[j].org, I[j].level, I[j].S, m, &xg[j]) || hx_grid(fz, nz, I[j].org, I[j].level, I[j].S, 0, &zg)) {
                fprintf(stderr, "data: %s: no memory for its exclusion grid\n", c->samples[j].path);
                hx_grid_free(&zg);
                bad = 1;
                break;
            }
            hx_grid_or(&xg[j], &zg);
            if (xg[j].g) fprintf(stderr, "data: %s: test exclusion: %lld cells of %d^3 voxels take no targets (labels within %d um of %s)\n",
                                 sl, (long long)xg[j].ncell, HX_CELL, c->test_margin_um, names);
            continue;
        }
        /* a training pair trains everywhere but its z range: every item (a label footprint widened by the margin) that meets the pair's own
           extent must lie inside that range */
        const int64_t L = I[j].level, ml = (int64_t)ceil(c->test_margin_um / (I[j].um / (double)((int64_t)1 << L)));   /* the margin in level-0 voxels */
        const int ranged = c->samples[j].z1 > c->samples[j].z0;
        const int64_t b0 = (int64_t)I[j].box[0], h0 = ranged ? b0 + (c->samples[j].z0 << L) : 0, h1 = ranged ? b0 + (c->samples[j].z1 << L) : 0;
        for (int k = 0; k < nf + nz && !bad; k++)
            for (size_t q = 0; q < (k < nf ? fp[k] : fz[k - nf])->n && !bad; q++) {
                const hbox *hb = &(k < nf ? fp[k] : fz[k - nf])->b[q];
                const int64_t mz = k < nf ? ml : 0;
                int64_t lo[3], hi[3], in = 1;
                for (int a = 0; a < 3; a++) {   /* the part on the pair's own box */
                    lo[a] = hb->lo[a] - mz > (int64_t)I[j].box[2 * a] ? hb->lo[a] - mz : (int64_t)I[j].box[2 * a];
                    hi[a] = hb->hi[a] + mz < (int64_t)I[j].box[2 * a + 1] ? hb->hi[a] + mz : (int64_t)I[j].box[2 * a + 1];
                    in &= lo[a] < hi[a];
                }
                if (in && (lo[0] < h0 || hi[0] > h1)) {
                    fprintf(stderr, "data: %s: refused: a training volume pair that meets level-0 z %lld..%lld of %s (with test_margin_um %d for labels) outside its held-out z "
                            "range%s: give the pair a z range that holds it\n", sl, (long long)lo[0], (long long)hi[0], names, (int)(k < nf ? c->test_margin_um : 0),
                            ranged ? "" : " (it has none)");
                    bad = 1;
                }
            }
    }
    for (int k = 0; k < nx; k++) hx_foot_free(&X[k].F);
    for (int q = 0; q < nm; q++) hx_foot_free(&M[q].F);
    free(M), free(X), free(fp), free(fz), free(scroll), free(I);
    int ng = 0;
    for (int i = 0; i < N; i++) ng += xg[i].g != nullptr;
    if (ng) fprintf(stderr, "data: the test exclusion of %d training samples planned in %.1f s\n", ng, now() - t0);
    return bad ? -1 : 0;
}

/* ultra holdout --cfg FILE [--margin-um M,...]: the overlap table of a cfg's samples. For each scan with test and training label groups: every
   training group's band voxels (dep != 0), the voxels of them that are band voxels of a test group (exactly, groups of one level), and what the
   loader's test exclusion takes out of it at each margin (its cells: rounded out) */
typedef struct { uint64_t *k; size_t m; } vset;
static uint64_t vkey(const int64_t v[3]) { return (uint64_t)v[0] << 42 | (uint64_t)v[1] << 21 | (uint64_t)v[2]; }
static void vset_add(vset *s, uint64_t k)
{
    size_t h = (size_t)(rng(&(uint64_t){k}) & (s->m - 1));
    while (s->k[h] != UINT64_MAX && s->k[h] != k) h = (h + 1) & (s->m - 1);
    s->k[h] = k;
}
static int vset_has(const vset *s, uint64_t k)
{
    for (size_t h = (size_t)(rng(&(uint64_t){k}) & (s->m - 1));; h = (h + 1) & (s->m - 1)) {
        if (s->k[h] == k) return 1;
        if (s->k[h] == UINT64_MAX) return 0;
    }
}
typedef struct { const int64_t *org; vset *set; int64_t n; } vfill;
static void vfill_cb(void *u_, const int64_t v[3])
{
    vfill *u = u_;
    u->n++;
    if (u->set) vset_add(u->set, vkey((const int64_t[3]){u->org[0] + v[0], u->org[1] + v[1], u->org[2] + v[2]}));
}
enum { HM = 8 };   /* margins of one table */
typedef struct { const int64_t *org; const vset *t[64]; int nt, lv[64], level; int64_t n, hit[64], any; const hxgrid *g[HM]; int ng; int64_t ex[HM]; } vcount;
static void vcount_cb(void *u_, const int64_t v[3])
{
    vcount *u = u_;
    u->n++;
    const uint64_t k = vkey((const int64_t[3]){u->org[0] + v[0], u->org[1] + v[1], u->org[2] + v[2]});
    int any = 0;
    for (int i = 0; i < u->nt; i++) if (u->t[i] && u->lv[i] == u->level && vset_has(u->t[i], k)) u->hit[i]++, any = 1;
    u->any += any;
    for (int m = 0; m < u->ng; m++) {
        const hxgrid *g = u->g[m];
        u->ex[m] += g->g && g->g[((v[0] / HX_CELL) * g->n[1] + v[1] / HX_CELL) * g->n[2] + v[2] / HX_CELL];
    }
}
static int cmd_holdout(int argc, char **argv)
{
    const char *cp = nullptr, *ms = nullptr;
    int plan = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--plan")) plan = 1;
        else if (i + 1 < argc && !strcmp(argv[i], "--cfg")) cp = argv[++i];
        else if (i + 1 < argc && !strcmp(argv[i], "--margin-um")) ms = argv[++i];
        else goto usage;
    }
    if (!cp) goto usage;
    cfg *c = cfg_load(cp);
    if (!c) return 1;
    if (plan) {   /* the loader's own step (data_open), nothing read beyond it: which training samples lose which cells, at the cfg's margin */
        hxgrid *xg = calloc(c->nsamples ? c->nsamples : 1, sizeof *xg);
        const int r = excl_plan(c, xg);
        printf("# training sample\tcells excluded (of %d^3 voxels)\tits band voxels (dep != 0)\tof them excluded\n", HX_CELL);
        for (int i = 0; i < c->nsamples && !r; i++) {
            if (xg[i].g) {
                vcount u = {.org = (const int64_t[3]){}, .g = {&xg[i]}, .ng = 1};
                hx_each_dep(c->samples[i].path, vcount_cb, &u);
                printf("%s\t%lld\t%lld\t%lld (%.2f%%)\n", c->samples[i].path, (long long)xg[i].ncell, (long long)u.n, (long long)u.ex[0], u.n ? 100.0 * u.ex[0] / u.n : 0.0);
                fflush(stdout);
            }
            hx_grid_free(&xg[i]);
        }
        for (int i = 0; i < c->nsamples; i++) hx_grid_free(&xg[i]);
        free(xg), cfg_free(c);
        return r ? 1 : 0;
    }
    double mg[HM];
    int nm = 0;
    char mb[256];
    snprintf(mb, sizeof mb, "%s", ms ? ms : "0,500,2500");
    for (char *t = strtok(mb, ","); t && nm < HM; t = strtok(nullptr, ",")) mg[nm++] = atof(t);
    const int N = c->nsamples;
    xinfo *I = calloc(N ? N : 1, sizeof *I);
    for (int i = 0; i < N; i++) xinfo_read(c->samples[i].path, &I[i]);
    char *done = calloc(N ? N : 1, 1);
    printf("# ultra holdout %s: per scan with test and training label groups. band: voxels with dep != 0. exact: band voxels that are band voxels of a test group\n"
           "# (one level). excluded@M: band voxels in the test exclusion's cells at test_margin_um M (what the loader takes out)\n", cp);
    for (int i = 0; i < N; i++) {
        if (done[i] || !*I[i].scan) continue;
        int nt = 0, ntr = 0;
        for (int j = i; j < N; j++)
            if (!strcmp(I[j].scan, I[i].scan)) done[j] = 1, nt += c->samples[j].test && !I[j].vol, ntr += !c->samples[j].test && !I[j].vol;
        if (!nt || !ntr) continue;
        printf("\n## scan %s\n", I[i].scan);
        vset *T = calloc(N, sizeof *T);
        hfoot *F = calloc(N, sizeof *F);
        const hfoot **fp = calloc(N, sizeof *fp);
        int tj[64], ntj = 0;
        for (int j = i; j < N; j++) {
            if (strcmp(I[j].scan, I[i].scan) || !c->samples[j].test || I[j].vol || !I[j].ok || ntj == 64) continue;
            vfill vf = {I[j].org, nullptr, 0};
            if (hx_each_dep(c->samples[j].path, vfill_cb, &vf)) { printf("  %s: cannot read its dep array\n", c->samples[j].path); continue; }
            T[j].m = 16;
            while (T[j].m < 2 * (size_t)vf.n + 16) T[j].m *= 2;
            T[j].k = malloc(T[j].m * 8);
            memset(T[j].k, 0xff, T[j].m * 8);
            vf.set = &T[j], vf.n = 0;
            hx_each_dep(c->samples[j].path, vfill_cb, &vf);
            hx_foot_group(c->samples[j].path, I[j].org, I[j].level, &F[j]);
            fp[ntj] = &F[j], tj[ntj++] = j;
            const char *sl = strrchr(c->samples[j].path, '/');
            printf("test\t%s\tband %lld\n", sl ? sl + 1 : c->samples[j].path, (long long)vf.n);
        }
        printf("train\tband");
        for (int k = 0; k < ntj; k++) { const char *sl = strrchr(c->samples[tj[k]].path, '/'); printf("\texact:%s", sl ? sl + 1 : c->samples[tj[k]].path); }
        printf("\texact:any");
        for (int m = 0; m < nm; m++) printf("\texcluded@%g", mg[m]);
        printf("\n");
        for (int j = i; j < N; j++) {
            if (strcmp(I[j].scan, I[i].scan) || c->samples[j].test || I[j].vol || !I[j].ok) continue;
            hxgrid g[HM] = {};
            vcount vc = {.org = I[j].org, .nt = ntj, .level = I[j].level, .ng = nm};
            for (int k = 0; k < ntj; k++) vc.t[k] = &T[tj[k]], vc.lv[k] = I[tj[k]].level;
            for (int m = 0; m < nm; m++) hx_grid(fp, ntj, I[j].org, I[j].level, I[j].S, mg[m] / I[j].um, &g[m]), vc.g[m] = &g[m];
            const char *sl = strrchr(c->samples[j].path, '/');
            if (hx_each_dep(c->samples[j].path, vcount_cb, &vc)) { printf("%s\tcannot read its dep array\n", sl ? sl + 1 : c->samples[j].path); continue; }
            printf("%s\t%lld", sl ? sl + 1 : c->samples[j].path, (long long)vc.n);
            for (int k = 0; k < ntj; k++) printf("\t%lld (%.2f%%)", (long long)vc.hit[k], vc.n ? 100.0 * vc.hit[k] / vc.n : 0);
            printf("\t%lld (%.2f%%)", (long long)vc.any, vc.n ? 100.0 * vc.any / vc.n : 0);
            for (int m = 0; m < nm; m++) printf("\t%lld (%.2f%%)", (long long)vc.ex[m], vc.n ? 100.0 * vc.ex[m] / vc.n : 0), hx_grid_free(&g[m]);
            printf("\n");
            fflush(stdout);
        }
        for (int j = 0; j < N; j++) free(T[j].k), hx_foot_free(&F[j]);
        free(T), free(F), free(fp);
    }
    free(done), free(I);
    cfg_free(c);
    return 0;
usage:
    fprintf(stderr, "usage: ultra holdout --cfg FILE [--margin-um M,M,... (default 0,500,2500)] [--plan (the loader's exclusion at the cfg's test_margin_um)]\n");
    return 2;
}
ULTRA_CMD(holdout, cmd_holdout, "holdout: --cfg FILE [--margin-um M,...]: train/test overlap of label groups on one scan, and the test exclusion's take");

data *data_open(const cfg *c, const int n[3])
{
    for (int a = 0; a < 3; a++) if (n[a] < 32 || n[a] % 32) { fprintf(stderr, "data: window sides must be multiples of 32\n"); return nullptr; }
    const int nl = loaders_for(c, n);
    if (mem_refuse2(mem_need(n, nl), mem_available("/proc/meminfo"), cgroup_headroom("/proc/self/cgroup", "/sys/fs/cgroup"))) return nullptr;
    zarr_cache_cap(ZCACHE);
    zcache_dir = c->zarr_cache && *c->zarr_cache ? c->zarr_cache : nullptr;
    data *d = calloc(1, sizeof *d);
    d->c = c, d->loaders = nl;
    memcpy(d->n, n, sizeof d->n);
    d->s = calloc(c->nsamples ? c->nsamples : 1, sizeof *d->s);
    hxgrid *xg = calloc(c->nsamples ? c->nsamples : 1, sizeof *xg);
    if (excl_plan(c, xg)) {
        for (int i = 0; i < c->nsamples; i++) hx_grid_free(&xg[i]);
        free(xg), free(d->s), free(d);
        return nullptr;
    }
    for (int i = 0; i < c->nsamples; i++) {
        const int r = load(c->samples[i].path, c->samples[i].test, (int64_t[2]){c->samples[i].z0, c->samples[i].z1}, n, &d->s[d->ns], &xg[i]);
        d->ns++;
        if (r) {
            for (int j = i + 1; j < c->nsamples; j++) hx_grid_free(&xg[j]);
            free(xg), data_close(d);
            return nullptr;
        }
        for (int k = 0; k < T_N; k++) d->cnt[k] += d->s[i].cnt[k];
    }
    free(xg);
    /* class weights: inverse kind frequency in the training zones, the rarest supervised kind at 255 */
    double mn = DBL_MAX;
    for (int k = T_VOID; k <= T_MAT; k++) if (d->cnt[k] > 0 && d->cnt[k] < mn) mn = d->cnt[k];
    for (int k = T_VOID; k <= T_MAT; k++) d->cw[k] = d->cnt[k] > 0 ? 255 * mn / d->cnt[k] : 0;
    /* the rarest kind sets every weight (rev-train 10): one with fewer voxels than one window holds gets a third of the draw mass from
       those few voxels, and the others' weights shrink with it (dithered, a voxel in 1 / w carries one). Said, not changed: what counts as
       too few is the user's call (each kind an equal share is the design; ink below a window's worth is normal on a small group) */
    const double V = (double)n[0] * n[1] * n[2];
    static const char *const KN[T_N] = {[T_VOID] = "void", [T_PAP] = "papyrus", [T_INK] = "ink", [T_MAT] = "other material"};
    for (int k = T_VOID; k <= T_MAT; k++)
        if (d->cnt[k] > 0 && d->cnt[k] < V)
            fprintf(stderr, "data: warning: %s has %.0f voxels in the training zones, fewer than one %dx%dx%d window holds, and sets the class weights "
                    "(void %.4g, papyrus %.4g, ink %.4g, other material %.4g)\n", KN[k], d->cnt[k], n[0], n[1], n[2], d->cw[T_VOID], d->cw[T_PAP], d->cw[T_INK], d->cw[T_MAT]);
    for (int i = 0; i < d->ns; i++) d->s[i].b0 = d->nb, d->nb += d->s[i].bn[0] * d->s[i].bn[1] * d->s[i].bn[2];
    d->cum = malloc((d->nb ? d->nb : 1) * sizeof *d->cum);
    double acc = 0;
    for (int i = 0; i < d->ns; i++)
        for (int64_t b = 0; b < d->s[i].bn[0] * d->s[i].bn[1] * d->s[i].bn[2]; b++) {
            for (int k = T_VOID; k <= T_MAT; k++) acc += d->cw[k] * d->s[i].bc[b][k] * (1.0 / SOFT_U);
            d->cum[d->s[i].b0 + b] = acc;
        }
    if (!(acc > 0)) { fprintf(stderr, "data: no supervised voxels in the training zones\n"); data_close(d); return nullptr; }
    for (int i = 0; i < d->ns; i++)
        for (int64_t t = 0; t < d->s[i].nto; t++) {
            d->ev = realloc(d->ev, (d->ne + 1) * sizeof *d->ev);
            d->ev[d->ne].s = i, memcpy(d->ev[d->ne++].o, d->s[i].to[t], sizeof d->ev->o);
        }
    if (c->eval_tiles > 0 && d->ne > c->eval_tiles) {   /* the cfg's cap: tiles at even steps through the list (a scroll's held-out slab has thousands) */
        for (int i = 0; i < c->eval_tiles; i++) d->ev[i] = d->ev[(int64_t)i * d->ne / c->eval_tiles];
        d->ne = c->eval_tiles;
    }
    return d;
}
const double *data_class_weight(const data *d) { return d->cw; }
double data_ink_prior(const data *d)
{
    const double i = d->cnt[T_INK], p = d->cnt[T_PAP];
    return i + p > 0 ? i / (i + p) : NAN;
}
const double *data_kind_count(const data *d) { return d->cnt; }
int data_neval(const data *d) { return d->ne; }

/* text appended to a growing buffer (the manifest: a sample's lines had a fixed 4096 bytes each, and the length of a truncated line was
   added as if written) */
typedef struct { char *b; size_t n, cap; } sbuf;
static void sb_printf(sbuf *s, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void sb_printf(sbuf *s, const char *fmt, ...)
{
    va_list a, a2;
    va_start(a, fmt);
    va_copy(a2, a);
    const int k = vsnprintf(nullptr, 0, fmt, a);
    va_end(a);
    if (k > 0 && s->n + (size_t)k + 1 > s->cap) {
        size_t c = s->cap ? s->cap : 4096;
        while (c < s->n + (size_t)k + 1) c *= 2;
        char *nb = realloc(s->b, c);
        if (!nb) { fprintf(stderr, "data: out of memory\n"); exit(1); }
        s->b = nb, s->cap = c;
    }
    if (k > 0) vsnprintf(s->b + s->n, s->cap - s->n, fmt, a2), s->n += (size_t)k;
    va_end(a2);
}

char *data_manifest(const data *d)
{
    sbuf o = {};
    for (int i = 0; i < d->ns; i++) {
        const sample *s = &d->s[i];
        char split[160];
        if (s->vol && s->zr[1] > s->zr[0]) snprintf(split, sizeof split, "%s z %ld:%ld", s->test ? "test, only" : "train, all but", (long)s->zr[0], (long)s->zr[1]);
        else if (s->test) snprintf(split, sizeof split, "test (whole sample)");
        else snprintf(split, sizeof split, "train (whole labelled extent)");
        sb_printf(&o, "sample\t%s\t%08x\t%s\t%s\t%.2000s\t%g\t%.0f:%.0f %.0f:%.0f %.0f:%.0f\t%g\n"
                        "target\t%s\tt_void %d\tr_void %d\tband %d %d\tair %g\tpapyrus %g\tnoise %g\tblur %g\n",
                        s->id, s->crc, split, s->object ? s->object : "?", s->source, s->voxel_um, s->box[0], s->box[1], s->box[2], s->box[3], s->box[4],
                        s->box[5], s->mm2, s->id, s->tvoid, s->rvoid, s->band[0], s->band[1], s->air, s->pap, s->noise, s->blur);
        if (s->z[3]) sb_printf(&o, "soft\t%s\t%.3000s\n", s->id, s->teacher ? s->teacher : "?");   /* the teacher's volume, as ultra xfer recorded it */
        if (s->z[3]) sb_printf(&o, "soft_read\t%s\t%.3000s\n", s->id, s->softat ? s->softat : "?");   /* the store this run read it from */
        if (s->xg.g)   /* the test exclusion: what of its labels this run did not train on */
            sb_printf(&o, "exclude\t%s\t%lld cells of %d^3 voxels within test_margin_um %d of the test samples' labels on its scan\n", s->id,
                      (long long)s->xg.ncell, HX_CELL, d->c->test_margin_um);
    }
    sb_printf(&o, "class_weight %.6g %.6g %.6g %.6g\nink_prior %.9g\nwindow %d %d %d\naugment", d->cw[T_VOID], d->cw[T_PAP], d->cw[T_INK],
                    d->cw[T_MAT], data_ink_prior(d), d->n[0], d->n[1], d->n[2]);
    for (int k = 0; k < 6; k++)
        sb_printf(&o, " %s %g %g", (const char *[]){"radial_air", "radial_papyrus", "z_air", "z_papyrus", "noise", "blur"}[k], AUG[k][0], AUG[k][1]);
    sb_printf(&o, "\n");
    return o.b;
}

/* ---- windows ---- */
static const int perms[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};

/* output window n (output axis a reads source axis perms[perm][a], reversed if bit a of flip) of the box b (read at the source box at o of
   the output extent lim <= n): ct and kind, zero (mask) outside the sample and at output positions >= lim; kinds only inside (inside = 1) or
   only outside (0) the zone [zlo, zhi) along the sample's axis, T_OUT elsewhere; soft targets with the kinds (0 where the kind is T_OUT);
   ext: ink / dep too (128 / 0 outside the zone) */
/* one plane i0 of the output: plain strided copies (the planes run on every core: a permuted source is a cache miss a voxel, and the
   window's other steps already use them all) */
typedef struct { const sample *s; const box *b; const int *n, *lim, *P; int64_t st[3], base[3], zlo, zhi; int dir[3], za, inside, ext; win *w; } gather_ctx;
static void gather_plane(void *c_, int64_t i0)
{
    const gather_ctx *g = c_;
    const sample *s = g->s;
    const box *b = g->b;
    const int *n = g->n, *lim = g->lim, *P = g->P, *dir = g->dir, za = g->za, inside = g->inside, ext = g->ext;
    const int64_t *S = s->S, *st = g->st, *base = g->base, zlo = g->zlo, zhi = g->zhi;
    win *w = g->w;
    const int64_t c0 = base[0] + dir[0] * i0;
    if (c0 < 0 || c0 >= S[P[0]]) return;
    for (int i1 = 0; i1 < lim[1]; i1++) {
        const int64_t c1 = base[1] + dir[1] * i1;
        if (c1 < 0 || c1 >= S[P[1]]) continue;
        const int64_t rb = (c0 - b->lo[P[0]]) * st[P[0]] + (c1 - b->lo[P[1]]) * st[P[1]];
        const size_t ob = ((size_t)i0 * n[1] + i1) * n[2];
        const int rz = za == 0 ? (c0 >= zlo && c0 < zhi) == inside : za == 1 ? (c1 >= zlo && c1 < zhi) == inside : 1;
        /* the row: output i2 reads source c2 = base + dir i2, inside the sample for i2 in [a0, a1); along the zone axis the voxels of
           [k0, k1) are in the zone (c2 in [zlo, zhi)). Plain strided copies over those ranges */
        const int64_t B2 = base[2], S2 = S[P[2]], ss = dir[2] * st[P[2]], sv0 = rb + (B2 - b->lo[P[2]]) * st[P[2]];
        const int64_t a0 = dir[2] > 0 ? (B2 < 0 ? -B2 : 0) : (B2 - S2 + 1 > 0 ? B2 - S2 + 1 : 0);
        int64_t a1 = dir[2] > 0 ? S2 - B2 : B2 + 1;
        if (a1 > lim[2]) a1 = lim[2];
        if (a0 >= a1) continue;
        int64_t k0 = a0, k1 = a1;   /* the in-zone part of [a0, a1) along a zone axis 2 */
        if (za == 2) {
            const int64_t e0 = dir[2] > 0 ? zlo - B2 : B2 - zhi + 1, e1 = dir[2] > 0 ? zhi - B2 : B2 - zlo + 1;
            k0 = e0 > a0 ? e0 : a0, k0 = k0 < a1 ? k0 : a1;
            k1 = e1 > k0 ? e1 : k0, k1 = k1 < a1 ? k1 : a1;
        }
        uint8_t *oc = w->ct + ob, *ok = w->kind + ob;
        const uint8_t *bc = b->ct + sv0, *bk = b->kind + sv0;
        for (int64_t i2 = a0; i2 < a1; i2++) oc[i2] = bc[i2 * ss];
        /* the kinds' ranges: [a0, k0) and [k1, a1) are out of the zone along axis 2, [k0, k1) in it (all of [a0, a1) unless za == 2) */
        const int in2 = za != 2 || inside;   /* do voxels of [k0, k1) take the source kind (with rz) */
        for (int r = 0; r < 3; r++) {
            const int64_t f = r == 0 ? a0 : r == 1 ? k0 : k1, t = r == 0 ? k0 : r == 1 ? k1 : a1;
            const int take = rz && (r == 1 ? in2 : za == 2 && !inside);
            if (!take) { for (int64_t i2 = f; i2 < t; i2++) ok[i2] = T_OUT; continue; }
            for (int64_t i2 = f; i2 < t; i2++) ok[i2] = bk[i2 * ss];
            if (b->soft) { uint8_t *os = w->soft + ob; const uint8_t *bs = b->soft + sv0; for (int64_t i2 = f; i2 < t; i2++) os[i2] = bs[i2 * ss]; }
            if (ext) {
                uint8_t *oi = w->ink + ob, *od = w->dep + ob;
                const uint8_t *bi = b->ink + sv0, *bd = b->dep + sv0;
                for (int64_t i2 = f; i2 < t; i2++) oi[i2] = bi[i2 * ss], od[i2] = bd[i2 * ss];
            }
        }
    }
}
static void gather(const sample *s, const box *b, const int n[3], const int lim[3], int perm, int flip, int64_t zlo, int64_t zhi, int inside, int ext, win *w)
{
    const size_t V = (size_t)n[0] * n[1] * n[2];
    w->ct = calloc(V, 1), w->kind = calloc(V, 1), w->soft = b->soft ? calloc(V, 1) : nullptr;
    ext = ext && b->ink && b->dep;   /* a volume pair has neither */
    if (ext) w->ink = malloc(V), memset(w->ink, LABEL_UNK, V), w->dep = calloc(V, 1);
    memcpy(w->n, n, sizeof w->n);
    gather_ctx g = {s, b, n, lim, perms[perm], {b->m[1] * b->m[2], b->m[2], 1}, {0, 0, 0}, zlo, zhi, {0, 0, 0}, 0, inside, ext, w};
    for (int a = 0; a < 3; a++)
        g.dir[a] = flip >> a & 1 ? -1 : 1, g.base[a] = b->lo[g.P[a]] + (g.dir[a] < 0 ? lim[a] - 1 : 0), g.za = g.P[a] == s->ax ? a : g.za;
    par(lim[0], gather_plane, &g);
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
/* training window i's place: sample, origin in sample voxels (extent d->n permuted by perm), symmetry, and the stream after them */
typedef struct { int si, perm, flip, m[3]; int64_t o[3], blk; uint64_t r; } place;   /* blk: the block drawn (index into d->cum) */
static void pick(const data *d, uint64_t i, place *p)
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
    p->si = si, p->blk = lo, p->perm = (int)(rng(&r) % 6), p->flip = (int)(rng(&r) % 8);
    for (int a = 0; a < 3; a++) p->m[perms[p->perm][a]] = d->n[a];
    for (int a = 0; a < 3; a++) p->o[a] = bp[a] + BS - p->m[a] + (int64_t)(rng(&r) % (uint64_t)(p->m[a] - BS + 1));
    p->r = r;
}
static uint64_t draw(const data *d, uint64_t i, win *w, int *za)
{
    place p;
    pick(d, i, &p);
    for (int a = 0; a < 3; a++) if (!perms[p.perm][a]) *za = a;
    *w = (win){.sample = p.si};
    cut(&d->s[p.si], p.o, d->n, d->n, p.perm, p.flip, d->s[p.si].ex_lo, d->s[p.si].ex_hi, 0, 0, w);
    return p.r;
}
void data_desc(const data *d, uint64_t i, wdesc *w)
{
    place p;
    pick(d, i, &p);
    const sample *s = &d->s[p.si];
    *w = (wdesc){.level = s->vol ? s->level : 0, .tgt_level = s->vol ? s->level : 0, .kind = s->vol ? WK_INK : WK_SAMPLE};
    snprintf(w->ct, sizeof w->ct, "%s", s->vol ? s->source : s->path);
    if (s->vol && s->teacher) snprintf(w->tgt, sizeof w->tgt, "%s", s->teacher);
    for (int a = 0; a < 3; a++) {   /* a pair's array is a whole level (box_level0 from 0); a sample's box is in its own voxels */
        const int64_t b0 = s->vol ? (int64_t)s->box[2 * a] >> s->level : 0;
        w->box[2 * a] = b0 + p.o[a], w->box[2 * a + 1] = b0 + p.o[a] + p.m[a];
    }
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
    /* the sums of an output row (X > 1: taps outer, the row inner) or of the whole line (X == 1: taps outer, the line inner, each
       tap over the outputs it reaches): no bounds test per tap; values >= 0, so rounding is + 0.5 and truncation */
    const int64_t A = X == 1 ? L : X;
    float *an = malloc(A * 8), *ad = an + A;
    const float iw = 65535 / W;
    if (X == 1) {
        for (int64_t l = 0; l < L; l++) an[l] = c->wk[0] * num[l], ad[l] = c->wk[0] * den[l];
        for (int k = 1; k <= c->K && k < L; k++) {
            const float w = c->wk[k];
            for (int64_t l = 0; l < L - k; l++) an[l] += w * num[l + k], ad[l] += w * den[l + k];   /* tap +k */
            for (int64_t l = k; l < L; l++) an[l] += w * num[l - k], ad[l] += w * den[l - k];       /* tap -k */
        }
        uint16_t *v = c->v + b, *m = c->m + b;
        for (int64_t l = 0; l < L; l++) {
            const float sn = an[l], sd = ad[l];
            v[l] = (uint16_t)(sd > 0 ? sn / sd * 256 + 0.5f : 0), m[l] = (uint16_t)(sd * iw + 0.5f);
        }
    } else
        for (int64_t l = 0; l < L; l++) {
            const int k0 = l < c->K ? (int)-l : -c->K, k1 = L - 1 - l < c->K ? (int)(L - 1 - l) : c->K;
            {
                const float w = c->wk[abs(k0)], *pn = num + (l + k0) * X, *pd = den + (l + k0) * X;
                for (int64_t x = 0; x < X; x++) an[x] = w * pn[x], ad[x] = w * pd[x];
            }
            for (int k = k0 + 1; k <= k1; k++) {
                const float w = c->wk[abs(k)], *pn = num + (l + k) * X, *pd = den + (l + k) * X;
                for (int64_t x = 0; x < X; x++) an[x] += w * pn[x], ad[x] += w * pd[x];
            }
            uint16_t *v = c->v + b + l * st, *m = c->m + b + l * st;
            for (int64_t x = 0; x < X; x++) {
                const float sn = an[x], sd = ad[x];
                v[x] = (uint16_t)(sd > 0 ? sn / sd * 256 + 0.5f : 0), m[x] = (uint16_t)(sd * iw + 0.5f);
            }
        }
    free(an), free(num), free(den);
}
typedef struct { const sample *s; const augp *p; uint8_t *ct; const uint16_t *v; const int *n; int za; } aug_ctx;
/* aug_plane's white noise, in float and branch-free so a row vectorises: a 32-bit counter hash per voxel (lowbias32) for the two
   uniforms of Box-Muller, ln and cos by polynomials (relative error ~1e-6 over the ranges used; the noise only needs its law) */
static inline uint32_t hash32(uint32_t x)
{
    x ^= x >> 16, x *= 0x7feb352du, x ^= x >> 15, x *= 0x846ca68bu, x ^= x >> 16;
    return x;
}
static inline float ln01(float u)   /* ln u, u in (0, 1] */
{
    union { float f; uint32_t i; } b = {.f = u};
    const float e = (float)((int32_t)(b.i >> 23) - 127);
    b.i = (b.i & 0x007fffffu) | 0x3f800000u;   /* m in [1, 2) */
    const float t = (b.f - 1) / (b.f + 1), t2 = t * t;   /* ln m = 2 atanh t, t in [0, 1/3) */
    return e * 0.69314718f + 2 * t * (1 + t2 * (1.f / 3 + t2 * (1.f / 5 + t2 * (1.f / 7 + t2 * (1.f / 9)))));
}
static inline float cos2pi(float u)   /* cos(2 pi u), u in [0, 1): cos of pi (2u - 1) negated, an even polynomial on [-pi, pi] */
{
    const float a = 3.14159265f * (2 * u - 1), r = a * a;
    /* cos a on [-pi, pi] by a minimax-like Taylor to a^16 */
    const float c = 1 + r * (-1.f / 2 + r * (1.f / 24 + r * (-1.f / 720 + r * (1.f / 40320 + r * (-1.f / 3628800 + r * (1.f / 479001600
                     + r * (-1.f / 87178291200.f + r * (1.f / 20922789888000.f))))))));
    return -c;
}
static void aug_plane(void *c_, int64_t z)
{
    const aug_ctx *c = c_;
    const augp *p = c->p;
    const int *n = c->n;
    const float air = (float)c->s->air, ipa = (float)(1 / (c->s->pap - c->s->air)), sn = (float)p->sn, u2 = (float)p->u[2], ix = 1.f / n[2];
    const float dr0 = (float)p->dr[0], dr1 = (float)p->dr[1], dz0 = (float)p->dz[0], dz1 = (float)p->dz[1];
    const uint32_t h0 = (uint32_t)p->h, h1 = (uint32_t)(p->h >> 32) ^ 0x9e3779b9u;
    const double tz = (z + 0.5) / n[0] - 0.5;
    for (int64_t y = 0; y < n[1]; y++) {
        const double ty = (y + 0.5) / n[1] - 0.5;
        const float r0 = (float)(p->u[0] * tz + p->u[1] * ty), tzy = (float)(c->za == 0 ? tz : ty);
        const size_t q0 = ((size_t)z * n[1] + y) * n[2];
        uint8_t *ct = c->ct + q0;
        const uint16_t *v16 = c->v ? c->v + q0 : nullptr;
        for (int64_t x = 0; x < n[2]; x++) {
            const float tx = (x + 0.5f) * ix - 0.5f, rho = r0 + u2 * tx, ta = c->za == 2 ? tx : tzy;
            const float v = v16 ? v16[x] * (1.f / 256) : ct[x];
            float f = (v - air) * ipa;
            f = f < 0 ? 0 : f > 1 ? 1 : f;
            const float A = dr0 * rho + dz0 * ta, B = dr1 * rho + dz1 * ta;
            const uint32_t k = hash32((uint32_t)(q0 + x) ^ h0), k2 = hash32(k ^ h1);   /* the second uniform chained from the first */
            const float a = ((k >> 8) + 0.5f) * 0x1p-24f, b = (k2 >> 8) * 0x1p-24f;
            const float g = sn * sqrtf(-2 * ln01(a)) * cos2pi(b);
            float o = v + A + (B - A) * f + g;
            o = o < 1 ? 1 : o > 255 ? 255 : o;
            ct[x] = ct[x] ? (uint8_t)(o + 0.5f) : 0;
        }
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

/* The window's class sets and weights from its kinds, each voxel by its own hash of (r, v): the class weight of the kind dithered to an
   integer (unbiased), and before that, on a voxel with a soft target b, the kind itself drawn: ink with probability p = (b - 1) / SOFT_U,
   else papyrus. The loss is linear in the target, so the expected loss and gradient of the draw are those of the weighted soft cross-entropy
   cw_ink p (-log q_ink) + cw_papyrus (1 - p) (-log q_papyrus), and the loss kernel and the window format stay as they are (docs/DATA.md 7,
   "Soft targets in the loader"). The two draws are the first and second value of the voxel's stream: independent, and a window without soft
   targets is what it was before they existed. kind and set may be the same array. */
void data_targets(const double *cwd, uint64_t r, size_t V, const uint8_t *kind, const uint8_t *soft, uint8_t *set, uint8_t *wt)
{
    float cw[T_N];
    for (int k = 0; k < T_N; k++) cw[k] = (float)cwd[k];
    for (size_t v = 0; v < V; v++) {
        int k = kind[v];
        uint64_t h = r ^ v * 0x9e3779b97f4a7c15ull;
        const float u = (float)(rng(&h) >> 40) * 0x1p-24f;
        if (soft && soft[v]) k = (rng(&h) >> 40) * SOFT_U < (uint64_t)(soft[v] - 1) << 24 ? T_INK : T_PAP;   /* integers: p = 0 never, p = 1 always */
        const float x = floorf(cw[k] + u);
        wt[v] = (uint8_t)(x > 255 ? 255 : x);
        set[v] = SETS[k];
    }
}

void data_window(const data *d, uint64_t i, win *w)
{
    int za;
    uint64_t r = draw(d, i, w, &za);
    const size_t V = (size_t)w->n[0] * w->n[1] * w->n[2];
    w->set = w->kind, w->kind = nullptr, w->wt = malloc(V);
    data_targets(d->cw, r, V, w->set, w->soft, w->set, w->wt);
    free(w->soft), w->soft = nullptr;   /* it is in the sets now */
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
    for (int i = 0; i < threads; i++) ultra_spawn(&l->th[i], lworker, l, "data loader");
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
            if (w.soft && w.soft[v]) {   /* a soft target: its shares of ink and papyrus */
                const double pi = (w.soft[v] - 1) / (double)SOFT_U;
                f[w.sample][INK] += pi, f[w.sample][PAP] += 1 - pi;
                wm[w.sample][INK] += pi * d->cw[T_INK], wm[w.sample][PAP] += (1 - pi) * d->cw[T_PAP];
                continue;
            }
            f[w.sample][cl]++;
            wm[w.sample][cl] += d->cw[k];
        }
        f[w.sample][NC]++;
        win_free(&w);
    }
    printf("opened in %.1f s, first window %.2f s later, %.2f s per window\n", t1 - t0, tw, (now() - t1) / nw);
    printf("%d windows of %d^3; per sample: share of window voxels (share of the loss weight)\n%-36s %7s %15s %15s %15s %15s %15s %15s %15s\n", nw, side,
           "sample", "windows", "mask", "void", "near face (w0)", "unlab. mat.", "lab. papyrus", "lab. ink", "test zone");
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
/* ---- ultra winbench: the training loader's throughput (windows with targets and augmentation, as train gets them) ---- */
static int cmd_winbench(int argc, char **argv)
{
    const char *cf = nullptr;
    int nw = 32, th = 8, side = WIN;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) goto usage;
        if (!strcmp(argv[i], "--cfg")) cf = argv[i + 1];
        else if (!strcmp(argv[i], "--count")) nw = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--threads")) th = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--side")) side = atoi(argv[i + 1]);
        else goto usage;
    }
    if (!cf || nw < 1 || th < 1) goto usage;
    cfg *c = cfg_load(cf);
    data *d = c ? data_open(c, (int[3]){side, side, side}) : nullptr;
    if (!d) return 1;
    struct rusage u0, u1;
    getrusage(RUSAGE_SELF, &u0);
    const double t0 = now();
    loader *l = loader_open(d, 0, th, th + 1);
    double t1 = 0;
    for (int i = 0; i < nw; i++) {
        win w = {};
        loader_next(l, &w);
        if (!i) t1 = now();
        win_free(&w);
    }
    const double t2 = now();
    getrusage(RUSAGE_SELF, &u1);
    const double cpu = (double)(u1.ru_utime.tv_sec - u0.ru_utime.tv_sec) + 1e-6 * (double)(u1.ru_utime.tv_usec - u0.ru_utime.tv_usec);
    printf("winbench: %d windows of %d^3 on %d threads: first after %.2f s, then %.3f s per window (%.2f windows / s); %.2f CPU s per window (user, the loader's threads)\n", nw, side, th,
           t1 - t0, (t2 - t1) / (nw > 1 ? nw - 1 : 1), (nw > 1 ? nw - 1 : 1) / (t2 - t1), cpu / nw);
    loader_close(l);
    data_close(d);
    cfg_free(c);
    return 0;
usage:
    fprintf(stderr, "usage: ultra winbench --cfg FILE [--count N] [--threads T] [--side S]\n");
    return 2;
}
ULTRA_CMD(winbench, cmd_winbench, "winbench --cfg FILE [--count N] [--threads T] [--side S]: the training loader's windows per second (targets and augmentation included)");
ULTRA_CMD(windows, cmd_windows, "windows --cfg FILE [--count N] [--side S]: class weights and the make-up of training windows per sample");

/* ---- ultra pairstat: where a volume pair's teacher puts its ink, by the kinds the CT gives (docs/DATA.md 9) ---- */
static int cmd_pairstat(int argc, char **argv)
{
    const char *path = nullptr;
    int count = 16, side = 256;
    uint64_t seed = 1;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) goto usage;
        if (!strcmp(argv[i], "--pair")) path = argv[i + 1];
        else if (!strcmp(argv[i], "--count")) count = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--side")) side = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--seed")) seed = strtoull(argv[i + 1], nullptr, 10);
        else goto usage;
    }
    if (!path || count < 1 || side < 32 || side % 32) goto usage;
    char t[4200];
    snprintf(t, sizeof t, "sample %s train\nseed %llu\n", path, (unsigned long long)seed);
    cfg *c = cfg_parse(t);
    data *d = c ? data_open(c, (int[3]){side, side, side}) : nullptr;
    if (!d) return 1;
    const sample *s = &d->s[0];
    if (!s->vol) { fprintf(stderr, "pairstat: %s is not a volume pair\n", path); return 1; }
    enum { MASK, VOID, RING, MAT, NC };
    double n[NC] = {}, nz[NC] = {}, hi[NC] = {}, mass[NC] = {}, tm = 0;
    const size_t V = (size_t)side * side * side;
    uint8_t *raw = malloc(V);
    for (int i = 0; i < count; i++) {   /* boxes as training windows are drawn (by block mass), unrotated */
        uint64_t r = seed * 0x9e3779b97f4a7c15ull ^ (uint64_t)i * 0xd6e8feb86659fd93ull;
        const double u = unif(&r) * d->cum[d->nb - 1];
        int64_t lo = 0, hb = d->nb - 1;
        while (lo < hb) { const int64_t m = (lo + hb) / 2; if (d->cum[m] > u) hb = m; else lo = m + 1; }
        const int64_t o[3] = {lo / (s->bn[1] * s->bn[2]) * BS + BS / 2 - side / 2, lo / s->bn[2] % s->bn[1] * BS + BS / 2 - side / 2, lo % s->bn[2] * BS + BS / 2 - side / 2},
                      m[3] = {side, side, side};
        box b;
        box_read(s, o, m, &b);
        if (zarr_read(s->z[3], o, m, raw)) return 1;
        for (size_t v = 0; v < V; v++) {
            const int k = b.kind[v], cl = !b.ct[v] ? MASK : k == T_VOID ? VOID : k == T_IGN ? RING : MAT;
            n[cl]++, nz[cl] += raw[v] > 0, hi[cl] += raw[v] >= 128, mass[cl] += raw[v] / 255.0, tm += raw[v] / 255.0;
        }
        box_free(&b);
    }
    printf("%d boxes of %d^3 drawn as training windows are (T_void %d, R_void %d):\n%-34s %14s %9s %12s %12s %12s\n", count, side, s->tvoid, s->rvoid, "kind by the CT", "voxels", "share",
           "teacher > 0", "teacher>=.5", "of its mass");
    const char *nm[NC] = {"mask (CT 0)", "void (CT < T_void, far)", "ring (CT < T_void, near material)", "material (CT >= T_void)"};
    for (int k = 0; k < NC; k++)
        printf("%-34s %14.0f %8.3f%% %11.4f%% %11.4f%% %11.3f%%\n", nm[k], n[k], 100 * n[k] / ((double)V * count), n[k] ? 100 * nz[k] / n[k] : 0, n[k] ? 100 * hi[k] / n[k] : 0,
               tm > 0 ? 100 * mass[k] / tm : 0);
    free(raw);
    data_close(d);
    cfg_free(c);
    return 0;
usage:
    fprintf(stderr, "usage: ultra pairstat --pair GROUP.zarr [--count 16] [--side 256] [--seed 1]\n");
    return 2;
}
ULTRA_CMD(pairstat, cmd_pairstat, "pairstat --pair GROUP.zarr [--count N] [--side S]: a volume pair's teacher mass by the kinds its CT gives");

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
/* the soft fixture's target byte: wherever ink / dep are written (as ultra xfer writes it wherever dep != 0, in and out of the band), every
   value 1..255, and 0 (no target: the hard label stands) on every 16th column */
static uint8_t ssoft(int z, int y, int x)
{
    const int d = z - sface(x), lab = y >= 4 && y < 60 && d >= -8 && d < 24;
    return !lab || x % 16 == 15 ? 0 : (uint8_t)(1 + (x * 37 + y * 11 + z * 5) % 255);
}
static int synth(const char *dir, const char *source, int zoff, int soft)
{
    const int64_t shape[3] = {SZ, SY, SX};
    const int chunk[3] = {32, 32, 64};
    const size_t V = (size_t)SZ * SY * SX;
    uint8_t *a[4] = {malloc(V), malloc(V), malloc(V), malloc(V)};
    for (int z = 0; z < SZ; z++)
        for (int y = 0; y < SY; y++)
            for (int x = 0; x < SX; x++) {
                const size_t v = ((size_t)z * SY + y) * SX + x;
                const int d = z - sface(x), lab = y >= 4 && y < 60 && d >= -8 && d < 24;
                a[0][v] = sct(z, y, x);
                a[1][v] = !lab ? LABEL_UNK : sink(y, x) ? LABEL_INK : LABEL_NO;
                a[2][v] = lab ? (uint8_t)(LABEL_DEP0 + 4 * d) : 0;
                a[3][v] = ssoft(z, y, x);
            }
    char attrs[900], p[1100];
    snprintf(attrs, sizeof attrs, "{\"source_url\":\"%s\",\"voxel_size_um\":8.64,\"labelled_mm2\":0.5,\"void_below\":80,\"void_radius\":2,\"band\":[1,3],"
             "\"scan_air\":20,\"scan_papyrus\":150,\"scan_noise\":3.2,\"scan_blur\":0.5,\"box_level0\":[[%d,%d],[0,%d],[0,%d]]%s}", source, zoff, zoff + SZ, SY, SX,
             soft ? ",\"soft_fine\":\"teacher/ink-2.215um.zarr/0\"" : "");
    int bad = zarr_group_create(dir, 0, attrs);
    for (int k = 0; k < 3 + soft && !bad; k++) {
        snprintf(p, sizeof p, "%s/%s", dir, (const char *[]){"ct", "ink", "dep", "soft"}[k]);
        zarr *z = zarr_create(p, 0, shape, chunk, 1, 0, nullptr);
        bad |= !z || zarr_write(z, (int64_t[3]){0, 0, 0}, shape, a[k]);
        zarr_close(z);
    }
    for (int k = 0; k < 4; k++) free(a[k]);
    return bad ? -1 : 0;
}
/* the pair fixture's teacher byte (p = b / 255): strong on the planted ink, a faint speckle through the sheet, and some of it in the air above
   the face, where it must not become a target */
static uint8_t vsoft(int z, int y, int x)
{
    const int d = z - sface(x);
    if (z >= 56) return 0;
    if (d == -5) return x % 16 == 0 ? 100 : 0;
    if (d < 0 || d >= 8) return 0;
    return sink(y, x) && d >= 1 && d <= 3 ? (uint8_t)(200 + x % 50) : (x * 7 + y) % 23 == 0 ? 30 : 0;
}
/* a volume pair of the planted sample: ct and soft (vsoft), no ink, no dep, no band; tab: also ct_tab and soft_tab, the 2x means */
int data_synth_pair(const char *dir, const char *source, int zoff, int tab)
{
    const int64_t shape[3] = {SZ, SY, SX}, half[3] = {SZ / 2, SY / 2, SX / 2};
    const int chunk[3] = {32, 32, 64};
    const size_t V = (size_t)SZ * SY * SX;
    uint8_t *a[4] = {malloc(V), malloc(V), calloc(V / 8, 1), calloc(V / 8, 1)};
    for (int z = 0; z < SZ; z++)
        for (int y = 0; y < SY; y++)
            for (int x = 0; x < SX; x++) a[0][((size_t)z * SY + y) * SX + x] = sct(z, y, x), a[1][((size_t)z * SY + y) * SX + x] = vsoft(z, y, x);
    for (int k = 0; k < 2; k++)
        for (int z = 0; z < SZ / 2; z++)
            for (int y = 0; y < SY / 2; y++)
                for (int x = 0; x < SX / 2; x++) {
                    int t = 4;
                    for (int c = 0; c < 8; c++) t += a[k][((size_t)(2 * z + (c >> 2)) * SY + 2 * y + (c >> 1 & 1)) * SX + 2 * x + (c & 1)];
                    a[2 + k][((size_t)z * (SY / 2) + y) * (SX / 2) + x] = (uint8_t)(t / 8);
                }
    char attrs[900], p[1100];
    snprintf(attrs, sizeof attrs, "{\"source_url\":\"%s\",\"voxel_size_um\":9.6,\"targets\":\"volume\",\"void_below\":80,\"void_radius\":2,\"scan_air\":20,\"scan_papyrus\":150,"
             "\"scan_noise\":3.2,\"scan_blur\":0.5,\"box_level0\":[[%d,%d],[0,%d],[0,%d]],\"soft_fine\":\"teacher/ink3d.zarr/2\"}", source, zoff, zoff + SZ, SY, SX);
    int bad = zarr_group_create(dir, 0, attrs);
    for (int k = 0; k < (tab ? 4 : 2) && !bad; k++) {
        snprintf(p, sizeof p, "%s/%s", dir, (const char *[]){"ct", "soft", "ct_tab", "soft_tab"}[k]);
        zarr *z = zarr_create(p, 0, k < 2 ? shape : half, chunk, 1, 0, nullptr);
        bad |= !z || zarr_write(z, (int64_t[3]){0, 0, 0}, k < 2 ? shape : half, a[k]);
        zarr_close(z);
    }
    for (int k = 0; k < 4; k++) free(a[k]);
    return bad ? -1 : 0;
}
int data_synth(const char *dir, const char *source, int zoff) { return synth(dir, source, zoff, 0); }
int data_synth_soft(const char *dir, const char *source, int zoff) { return synth(dir, source, zoff, 1); }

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
static const char *syn2_path(void)   /* the same planted sample on another scan (SRC2): a test sample that shares no scan with SYN */
{
    static char p[64];
    snprintf(p, sizeof p, "/tmp/ultra_test_synth2.%d.zarr", (int)getpid());
    return p;
}
static void syn_rm(void)
{
    char f[1100];
    for (int k = 0; k < 2; k++) {
        const char *s = k ? syn2_path() : syn_path();
        rmrf(s);
        cache_name(s, 0, f, sizeof f);
        unlink(f);
        cache_name(s, 1, f, sizeof f);
        unlink(f);
    }
}
#define SYN syn_path()
#define SRC "PHerc0343P/volumes/20250521134555-8.640um"
#define SYN2 syn2_path()
#define SRC2 "PHercTEST2/volumes/20250521134556-8.640um"   /* another scroll: scans of one scroll are matched through their records */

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
/* band_deep (ultra label --face sheet): labelled voxels 4..6 voxels deep are {papyrus} whatever the label; the band and everything
   else as before (the planted sample, its whole box against the brute-force rule extended by the deep band) */
static int test_deep(void)
{
    syn_rm();
    CHECK(!data_synth(SYN, SRC, 0));
    cfg *c = tcfg(SYN, "");
    data *d = data_open(c, (int[3]){32, 32, 64});
    CHECK(d && d->ns == 1);
    sample s2 = d->s[0];
    s2.deep[0] = 4, s2.deep[1] = 6;
    box b;
    box_read(&s2, (int64_t[3]){0, 0, 0}, (int64_t[3]){SZ, SY, SX}, &b);
    int64_t bad = 0, nd = 0;
    for (int z = 0; z < SZ; z++)
        for (int y = 0; y < SY; y++)
            for (int x = 0; x < SX; x++) {
                const int dd = z - sface(x), lab = y >= 4 && y < 60 && dd >= -8 && dd < 24, ct = sct(z, y, x);
                const int k = ct && lab && dd >= 4 && dd <= 6 ? T_PAP : brute_kind(z, y, x);
                nd += ct && lab && dd >= 4 && dd <= 6;
                bad += b.kind[((size_t)z * SY + y) * SX + x] != k;
            }
    box_free(&b);
    printf("  deep band 4..6: %lld voxels {papyrus}, mismatches %lld\n", (long long)nd, (long long)bad);
    data_close(d), cfg_free(c), syn_rm();
    return bad || !nd;
}
ULTRA_TEST(deep);

/* ct_open: a group shipped without its ct (the array moved elsewhere) opens through its "ct_url" attribute (a file:// URL here; an https
   URL takes the same path through zarr_open) and gives the same windows; without the attribute and without the array it is refused */
static int test_cturl(void)
{
    syn_rm();
    CHECK(!data_synth(SYN, SRC, 0));
    cfg *c = tcfg(SYN, "");
    data *d = data_open(c, (int[3]){32, 32, 64});
    CHECK(d);
    win w0[3] = {};
    for (int i = 0; i < 3; i++) data_window(d, (uint64_t)i, &w0[i]);
    data_close(d);
    char ct[1100], moved[1100], za[1100], cachef[1100];
    snprintf(ct, sizeof ct, "%s/ct", SYN), snprintf(moved, sizeof moved, "%s.ctstore", SYN), snprintf(za, sizeof za, "%s/.zattrs", SYN);
    cache_name(SYN, 0, cachef, sizeof cachef);
    unlink(cachef);   /* the table is rebuilt from the moved array */
    CHECK(!rename(ct, moved));
    d = data_open(c, (int[3]){32, 32, 64});
    const int refused = d == nullptr;   /* no ct, no ct_url: source_url (a name, not an array) does not open */
    if (d) data_close(d);
    FILE *f = fopen(za, "r");
    char txt[16384];
    const size_t n = f ? fread(txt, 1, sizeof txt - 1, f) : 0;
    if (f) fclose(f);
    txt[n] = 0;
    char *b = strchr(txt, '{');
    CHECK(b);
    char out[17500];
    snprintf(out, sizeof out, "{\"ct_url\": \"file://%s\", %s", moved, b + 1);
    f = fopen(za, "w");
    CHECK(f);
    fputs(out, f), fclose(f);
    d = data_open(c, (int[3]){32, 32, 64});
    int same = d != nullptr;
    for (int i = 0; i < 3 && d; i++) {
        win w = {};
        data_window(d, (uint64_t)i, &w);
        same &= !memcmp(w.ct, w0[i].ct, (size_t)32 * 32 * 64) && !memcmp(w.set, w0[i].set, (size_t)32 * 32 * 64);
        win_free(&w);
    }
    if (d) data_close(d);
    for (int i = 0; i < 3; i++) win_free(&w0[i]);
    printf("  cturl: without ct and ct_url %s; through ct_url (file://) %s\n", refused ? "refused" : "OPENED (wrong)", same ? "the same windows" : "DIFFERENT or failed");
    rmrf(moved);
    cfg_free(c);
    syn_rm();
    return !refused || !same;
}
ULTRA_TEST(cturl);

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
    /* the same sample a second time as a test sample: the test exclusion takes every label of the training sample out (it is the test sample's),
       and the run has no supervised voxels; with test_margin_um 0 too */
    char ex[1200];
    for (int k = 0; k < 2; k++) {
        snprintf(ex, sizeof ex, "sample %s test\n%s", SYN, k ? "test_margin_um 0\n" : "");
        cfg *cs = tcfg(SYN, ex);
        data *ds = data_open(cs, (int[3]){32, 32, 64});
        CHECK(ds && ds->cnt[T_INK] == 0 && ds->cnt[T_PAP] == 0 && ds->s[0].xg.g && d->cnt[T_INK] > 0 && d->cnt[T_PAP] > 0);   /* void and material stay */
        char *mx = data_manifest(ds);
        CHECK(strstr(mx, "\nexclude\t"));
        free(mx);
        for (int i = 0; i < 8; i++) {   /* and no window of it has a band target */
            win w;
            data_window(ds, (uint64_t)i, &w);
            for (size_t v = 0; v < (size_t)32 * 32 * 64; v++) CHECK(!w.wt[v] || (w.set[v] != SETS[T_INK] && w.set[v] != SETS[T_PAP]));
            win_free(&w);
        }
        data_close(ds);
        cfg_free(cs);
    }
    /* evaluation tiles come from `test` samples only: the same sample on another scan as a test sample. The crops (here the window, 32 x 32 x 64)
       step over its whole labelled box, exactly those holding band voxels; kinds, ink and dep as in the sample; the training zone is unchanged */
    CHECK(!data_synth(SYN2, SRC2, 0));
    snprintf(ex, sizeof ex, "sample %s test\n", SYN2);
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

/* holdscan: the test exclusion across scans of one scroll and the held regions (rev-data 5, 6). A test sample on another scan of the training
   sample's scroll: refused with no registration record; with a record (an identity, here) the training sample loses its labels as on one
   scan, and through two records to a common fixed scan too. The Paris4 slab: a training group inside it has no band target (held_regions 0:
   all of them), one above it keeps them; a group on the 137 keV scan placed by its record inside the slab loses them, refused with no record;
   a training pair inside it is refused without a z range that holds it */
static char hsd[4][64];
static void hs_clean(void) { for (int i = 0; i < 4; i++) rmrf(hsd[i]); }
static void hs_rec(const char *root, const char *scroll, const char *mv, const char *fx, double tz)
{
    char q[400];
    snprintf(q, sizeof q, "%s/%s", root, scroll), mkdir(q, 0700);
    snprintf(q, sizeof q, "%s/%s/transforms", root, scroll), mkdir(q, 0700);
    snprintf(q, sizeof q, "%s/%s/transforms/%s_to_%s", root, scroll, mv, fx), mkdir(q, 0700);
    snprintf(q, sizeof q, "%s/%s/transforms/%s_to_%s/transform.json", root, scroll, mv, fx);
    FILE *f = fopen(q, "w");
    if (f) fprintf(f, "{\"transformation_matrix\": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, %.1f]]}\n", tz), fclose(f);
}
static int64_t hs_band(const char *extra, int *ok)   /* ink + papyrus voxels of a cfg's training data; ok: data_open took it */
{
    cfg *c = cfg_parse(extra);
    data *d = c ? data_open(c, (int[3]){32, 32, 64}) : nullptr;
    *ok = d != nullptr;
    const int64_t n = d ? (int64_t)(d->cnt[T_INK] + d->cnt[T_PAP]) : -1;
    data_close(d), cfg_free(c);
    return n;
}
static int test_holdscan(void)
{
    atexit(hs_clean);
    const char *nm[4] = {"a", "b", "c", "x"};
    for (int i = 0; i < 4; i++) snprintf(hsd[i], sizeof hsd[i], "/tmp/ultra_test_hs_%s.%d", nm[i], (int)getpid());
    hs_clean();
    mkdir(hsd[3], 0700);
    const char *keep = excl_xforms;
    excl_xforms = hsd[3];
    char t[1024];
    int ok;
    /* a: train on scan ...555 of PHercTEST3; b: the same labels as a test sample on scan ...557 */
    CHECK(!data_synth(hsd[0], "PHercTEST3/volumes/20250521134555-8.640um", 0) && !data_synth(hsd[1], "PHercTEST3/volumes/20250521134557-8.640um", 0));
    snprintf(t, sizeof t, "sample %s train\nseed 5\n", hsd[0]);
    const int64_t all = hs_band(t, &ok);
    snprintf(t, sizeof t, "sample %s train\nsample %s test\nseed 5\n", hsd[0], hsd[1]);
    const int64_t n0 = hs_band(t, &ok);
    const int r0 = ok;
    hs_rec(hsd[3], "PHercTEST3", "20250521134557", "20250521134555", 0);
    const int64_t n1 = hs_band(t, &ok);
    const int r1 = ok;
    /* two records to a common fixed scan ...559 */
    char q[400];
    snprintf(q, sizeof q, "%s/PHercTEST3/transforms/20250521134557_to_20250521134555", hsd[3]);
    rmrf(q);
    hs_rec(hsd[3], "PHercTEST3", "20250521134557", "20250521134559", 0);
    hs_rec(hsd[3], "PHercTEST3", "20250521134555", "20250521134559", 0);
    const int64_t n2 = hs_band(t, &ok);
    const int r2 = ok;
    printf("  holdscan: band voxels trained on: alone %lld; with the test sample on another scan: no record %s, one record %lld, two records %lld\n",
           (long long)all, r0 ? "taken" : "refused", (long long)n1, (long long)n2);
    CHECK(all > 0 && !r0 && n0 == -1 && r1 && n1 == 0 && r2 && n2 == 0);
    /* the Paris4 slab (level-0 z 28080..56316 of the 78 keV scan) */
    rmrf(hsd[0]), rmrf(hsd[1]);
    const char *P78 = "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/0", *P137 = "PHercParis4/volumes/20260323153942-2.400um-0.2m-137keV-masked.zarr/0";
    CHECK(!data_synth(hsd[0], P78, 40000) && !data_synth(hsd[1], P78, 60000) && !data_synth(hsd[2], P137, 0));
    int64_t s[6];
    int k[6];
    snprintf(t, sizeof t, "sample %s train\nseed 5\n", hsd[0]), s[0] = hs_band(t, &k[0]);                       /* inside: nothing */
    snprintf(t, sizeof t, "sample %s train\nseed 5\nheld_regions 0\n", hsd[0]), s[1] = hs_band(t, &k[1]);      /* the switch off */
    snprintf(t, sizeof t, "sample %s train\nseed 5\n", hsd[1]), s[2] = hs_band(t, &k[2]);                       /* above it: all */
    snprintf(t, sizeof t, "sample %s train\nseed 5\n", hsd[2]), s[3] = hs_band(t, &k[3]);                       /* 137 keV, no record: refused */
    hs_rec(hsd[3], "PHercParis4", "20260323153942", "20260411134726", 42124);
    s[4] = hs_band(t, &k[4]);                                                                                   /* placed at z 42124: nothing */
    rmrf(hsd[0]);
    CHECK(!data_synth_pair(hsd[0], P78, 40000, 0));
    snprintf(t, sizeof t, "sample %s train\nseed 5\n", hsd[0]), hs_band(t, &k[5]);                               /* a pair in it, no z range */
    /* a pair across the slab's end (level-0 z 56284..56348): refused without a z range, taken with z 0..32 held (56284..56316) */
    rmrf(hsd[0]);
    CHECK(!data_synth_pair(hsd[0], P78, 56316 - 32, 0));
    int ke;
    snprintf(t, sizeof t, "sample %s train\nseed 5\n", hsd[0]), hs_band(t, &ke);
    snprintf(t, sizeof t, "sample %s train 0 32\nseed 5\n", hsd[0]);
    int pr;
    hs_band(t, &pr);
    pr &= !ke;
    printf("  holdscan: Paris4 slab: inside %lld (%s), held_regions 0 %lld, above %lld; 137 keV no record %s, through its record %lld; a pair inside %s, "
           "across its end with z 0..32 held %s (and without, refused)\n", (long long)s[0], k[0] ? "taken" : "refused", (long long)s[1], (long long)s[2], k[3] ? "taken" : "refused",
           (long long)s[4], k[5] ? "taken" : "refused", pr ? "taken" : "refused");
    CHECK(k[0] && s[0] == 0 && k[1] && s[1] == all && k[2] && s[2] == all && !k[3] && k[4] && s[4] == 0 && !k[5] && pr);
    excl_xforms = keep;
    hs_clean();
    return 0;
}
ULTRA_TEST(holdscan);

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
        CHECK(!data_synth(SYN2, SRC2, 0));
        snprintf(t, sizeof t, "sample %s train\nsample %s test\nseed 5\n", SYN2, SYN);   /* (a run needs a training sample: on another scan, which the test sample's labels do not change) */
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
/* a --link-ct sample (ct_origin): (rev2-label 9) ink 0 with dep 0, which is what an absent chunk of its sparse ink and dep arrays reads as, is
   not labelled: the labelled box stays the labels'; (rev-data 12) the cache key does not walk the linked ct's chunks, so a chunk written
   there keeps the key, while its metadata changing changes it */
static int test_linkkey(void)
{
    syn_rm();
    CHECK(!data_synth(SYN, SRC, 0));
    char za[1100], txt[16384], out[17500], f[1100];
    snprintf(za, sizeof za, "%s/.zattrs", SYN);
    FILE *o = fopen(za, "r");
    const size_t n = o ? fread(txt, 1, sizeof txt - 1, o) : 0;
    if (o) fclose(o);
    txt[n] = 0;
    char *b = strchr(txt, '{');
    CHECK(b);
    snprintf(out, sizeof out, "{\"ct_origin\": [0, 0, 0], %s", b + 1);
    o = fopen(za, "w");
    CHECK(o);
    fputs(out, o), fclose(o);
    cfg *c = tcfg(SYN, "");
    data *d = data_open(c, (int[3]){32, 32, 64});
    CHECK(d && d->s[0].lk);
    int64_t lo[3], hi[3];
    memcpy(lo, d->s[0].lab_lo, sizeof lo), memcpy(hi, d->s[0].lab_hi, sizeof hi);
    data_close(d);
    /* a corner outside the labelled box written as an absent chunk reads: ink 0, dep 0 */
    const int64_t clo[3] = {SZ - 4, SY - 4, SX - 8}, cn[3] = {4, 4, 8};
    int outside = 0;
    for (int a = 0; a < 3; a++) outside |= clo[a] >= hi[a] || clo[a] + cn[a] <= lo[a];
    uint8_t zb[128] = {0};
    for (int k = 1; k < 3; k++) {
        snprintf(f, sizeof f, "%s/%s", SYN, k == 1 ? "ink" : "dep");
        zarr *z = zarr_open(f, nullptr, 0);
        CHECK(z && !zarr_write(z, clo, cn, zb));
        zarr_close(z);
    }
    cache_name(SYN, 0, f, sizeof f);
    unlink(f);
    d = data_open(c, (int[3]){32, 32, 64});
    CHECK(d);
    const int same = !memcmp(lo, d->s[0].lab_lo, sizeof lo) && !memcmp(hi, d->s[0].lab_hi, sizeof hi);
    printf("  linkkey: labelled box z %lld..%lld y %lld..%lld x %lld..%lld; after an absent corner chunk (outside it: %d) z %lld..%lld y %lld..%lld x %lld..%lld (%s)\n",
           (long long)lo[0], (long long)hi[0], (long long)lo[1], (long long)hi[1], (long long)lo[2], (long long)hi[2], outside, (long long)d->s[0].lab_lo[0],
           (long long)d->s[0].lab_hi[0], (long long)d->s[0].lab_lo[1], (long long)d->s[0].lab_hi[1], (long long)d->s[0].lab_lo[2], (long long)d->s[0].lab_hi[2],
           same ? "the same" : "STRETCHED");
    const uint64_t k0 = cache_key(&d->s[0], SYN);
    data_close(d);
    /* a ct chunk rewritten: the key holds; the ct metadata touched: it changes */
    snprintf(f, sizeof f, "%s/ct", SYN);
    zarr *z = zarr_open(f, nullptr, 0);
    uint8_t blk[8] = {200, 200, 200, 200, 200, 200, 200, 200};
    CHECK(z && !zarr_write(z, (int64_t[3]){5, 5, 5}, (int64_t[3]){2, 2, 2}, blk));
    zarr_close(z);
    d = data_open(c, (int[3]){32, 32, 64});
    CHECK(d);
    const uint64_t k1 = cache_key(&d->s[0], SYN);
    snprintf(f, sizeof f, "%s/ct/.zarray", SYN);
    struct stat st;
    const int v2 = stat(f, &st);
    if (v2) snprintf(f, sizeof f, "%s/ct/zarr.json", SYN);
    const struct timespec ts[2] = {{0, UTIME_OMIT}, {12345, 0}};
    CHECK(!utimensat(AT_FDCWD, f, ts, 0));
    const uint64_t k2 = cache_key(&d->s[0], SYN);
    data_close(d);
    printf("  linkkey: cache key after a ct chunk write %s, after the ct metadata changed %s\n", k1 == k0 ? "the same" : "CHANGED", k2 != k1 ? "changed" : "THE SAME");
    cfg_free(c);
    syn_rm();
    return !outside || !same || k1 != k0 || k2 == k1;
}
ULTRA_TEST(linkkey);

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
    /* the noise's law: Gaussian before the rounding (sd 8: kurtosis 3, the tail beyond 16.5 as the normal's), and aug_plane's
       ln and cos against libm */
    p = (augp){.sn = 8, .h = 12};
    for (int v = 0; v < N * N * N; v++) ct[v] = 100;
    aug_apply(&s, &p, ct, n, 0);
    double m2 = 0, m4 = 0, out = 0;
    for (int v = 0; v < N * N * N; v++) {
        const double d = ct[v] - 100.0;
        m2 += d * d, m4 += d * d * d * d, out += fabs(d) > 16.5;
    }
    m2 /= N * N * N, m4 /= N * N * N, out /= N * N * N;
    printf("  noise 8: sd %.3f kurtosis %.3f beyond 16.5 %.2f %%\n", sqrt(m2), m4 / (m2 * m2), 100 * out);
    CHECK(fabs(sqrt(m2) - 8) < 0.05 && fabs(m4 / (m2 * m2) - 3) < 0.05 && fabs(out - erfc(16.5 / (sqrt(64 + 1 / 12.0) * M_SQRT2))) < 0.003);
    double el = 0, ec = 0;
    for (int i = 1; i <= 100000; i++) {
        const float u = i / 100000.f, w = (i - 1) / 100000.f;
        el = fmax(el, fabs(ln01(u) - log(u)) / fmax(1, fabs(log(u)))), ec = fmax(ec, fabs(cos2pi(w) - cos(2 * M_PI * w)));
    }
    printf("  ln01 error %.2g, cos2pi error %.2g\n", el, ec);
    CHECK(el < 1e-5 && ec < 1e-5);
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
    /* a prize scroll's scan that is not a listed volume is refused whatever its box (its z is on another grid); the listed ones keep their limits */
    CHECK(data_guard("PHerc0125/volumes/20260101120000-2.400um", (double[6]){0, 10, 0, 10, 0, 10}, why, sizeof why) && strstr(why, "another grid"));
    CHECK(data_guard("https://x/PHerc1203/volumes/20251231000000-4.8um/", (double[6]){0, 1, 0, 1, 0, 1}, why, sizeof why));
    CHECK(data_guard("PHerc0800 overview", (double[6]){0, 1, 0, 1, 0, 1}, why, sizeof why));
    CHECK(!data_guard("PHerc1203/volumes/20250820131727-9.362um", (double[6]){0, 12652, 0, 1, 0, 1}, why, sizeof why));
    CHECK(!data_guard("PHerc1203/volumes/20260319130212-2.403um", (double[6]){0, 10092, 0, 1, 0, 1}, why, sizeof why));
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
    /* the guard on what is read (guard_reads): a clean source_url whose ct_url names a prize volume past its limit, whose ct link resolves into a
       prize scroll's unlisted scan, or whose box_level0 disagrees with its ct_origin: refused under refuse; under allow the ct_url one trains and
       marks the run */
    char gd[96], gp[300], gl[1100];
    snprintf(gd, sizeof gd, "/tmp/ultra_test_gpath.%d", (int)getpid());
    for (int k = 0; k < 4; k++) {
        syn_rm();
        rmrf(gd);
        CHECK(!data_synth(SYN, SRC, k == 2 ? 100 : 12652 - SZ + 1));
        snprintf(gl, sizeof gl, "%s/.zattrs", SYN);
        uint8_t *raw;
        const int64_t rn = http_get(gl, &raw);
        CHECK(rn > 1);
        const char *ins = k == 2 ? "\"ct_origin\":[0,0,0]," : k == 1 ? "" : "\"ct_url\":\"https://x/PHerc0191/volumes/20250821151635-9.362um.zarr/0\",";
        FILE *f = fopen(gl, "w");
        CHECK(f);
        fprintf(f, "{%s%.*s", ins, (int)(rn - 1), (const char *)raw + 1);
        fclose(f);
        free(raw);
        if (k == 1) {   /* ct moved under a prize scroll's unlisted scan, the group's ct a link to it */
            snprintf(gp, sizeof gp, "%s/PHerc0125/volumes/20260101120000-2.400um.zarr", gd);
            char mk[400];
            snprintf(mk, sizeof mk, "%s/PHerc0125", gd), mkdir(gd, 0777), mkdir(mk, 0777);
            snprintf(mk, sizeof mk, "%s/PHerc0125/volumes", gd), mkdir(mk, 0777), mkdir(gp, 0777);
            snprintf(gl, sizeof gl, "%s/ct", SYN);
            snprintf(mk, sizeof mk, "%s/0", gp);
            CHECK(!rename(gl, mk) && !symlink(mk, gl));
        }
        if (k == 3) data_reserved_set(1), data_saw_reset();   /* the ct_url case under allow */
        cfg *c = tcfg(SYN, "");
        data *d = data_open(c, (int[3]){32, 32, 32});
        printf("  guard_reads: %s: %s\n", (const char *[]){"ct_url past the limit", "ct link into an unlisted prize scan", "stale box_level0", "ct_url under allow"}[k],
               d ? (reserved_saw() ? "taken, the run marked" : "taken") : "refused");
        CHECK(k == 3 ? d && reserved_saw() : !d);
        data_close(d);
        cfg_free(c);
        data_reserved_set(0), data_saw_reset();
    }
    rmrf(gd);
    syn_rm();
    return 0;
}
ULTRA_TEST(guard);

/* soft targets (docs/DATA.md 7, "Soft targets in the loader"): the fixture's soft array through the loader. The target byte survives exactly
   on band voxels of live CT and nowhere else; kinds are today's everywhere; counts are masses (p to ink, 1 - p to papyrus) and the class
   weights their inverse frequency; in training windows a soft voxel is {ink} in the share p of its draws and {papyrus} in the rest, weighted
   by the class it drew, and every other voxel is what its kind says; a test sample's windows carry the bytes beside the hard kinds */
static int test_soft(void)
{
    syn_rm();
    CHECK(!data_synth_soft(SYN, SRC, 0));
    cfg *c = tcfg(SYN, "");
    data *d = data_open(c, (int[3]){32, 32, 64});
    CHECK(d && d->ns == 1 && d->s[0].z[3]);
    const sample *s = &d->s[0];
    static uint8_t K[SZ][SY][SX], E[SZ][SY][SX];   /* brute force: the hard kind; the soft byte that counts */
    double cnt[T_N] = {}, mn = DBL_MAX;
    int64_t nsoft = 0, nhard = 0, bad = 0;
    for (int z = 0; z < SZ; z++)
        for (int y = 0; y < SY; y++)
            for (int x = 0; x < SX; x++) {
                const int k = K[z][y][x] = (uint8_t)brute_kind(z, y, x), dd = z - sface(x);
                const int e = E[z][y][x] = sct(z, y, x) && dd >= 1 && dd <= 3 ? ssoft(z, y, x) : 0;
                if (e) cnt[T_INK] += (e - 1) / 254.0, cnt[T_PAP] += (255 - e) / 254.0, nsoft++;
                else cnt[k]++, nhard += k == T_INK || k == T_PAP;
            }
    box b;
    box_read(s, (int64_t[3]){0, 0, 0}, (int64_t[3]){SZ, SY, SX}, &b);
    CHECK(b.soft);
    for (size_t v = 0; v < (size_t)SZ * SY * SX; v++) bad += b.kind[v] != (&K[0][0][0])[v] || b.soft[v] != (&E[0][0][0])[v];
    box_free(&b);
    CHECK(!bad && nsoft > 10000 && nhard > 500);   /* every 16th column of the band keeps its hard label */
    for (int k = T_VOID; k <= T_MAT; k++) {
        CHECK(fabs(d->cnt[k] - cnt[k]) < 1e-6 * cnt[k] + 1e-9);
        mn = cnt[k] < mn ? cnt[k] : mn;
    }
    CHECK(fabs(d->cnt[T_INK] - round(d->cnt[T_INK])) > 1e-3);   /* a mass, not a count */
    for (int k = T_VOID; k <= T_MAT; k++) CHECK(fabs(d->cw[k] - 255 * mn / cnt[k]) < 1e-6 * d->cw[k]);
    printf("  soft: %ld band voxels with a soft target, %ld with a hard label; masses: papyrus %.1f, ink %.1f; class weights: void %.3f papyrus %.3f ink %.3f "
           "material %.3f\n", (long)nsoft, (long)nhard, d->cnt[T_PAP], d->cnt[T_INK], d->cw[T_VOID], d->cw[T_PAP], d->cw[T_INK], d->cw[T_MAT]);
    /* windows: per target byte, the share of {ink} draws; the mean weight of each drawn class; hard voxels as ever */
    static double n[256], ni[256];
    double sw[2] = {}, nw[2] = {}, chi = 0, hn[T_N] = {}, hw[T_N] = {};
    memset(n, 0, sizeof n), memset(ni, 0, sizeof ni);
    for (int i = 0; i < 400; i++) {
        win w, k, w2;
        int za;
        data_window(d, (uint64_t)i, &w);
        draw(d, (uint64_t)i, &k, &za);
        CHECK(!w.soft && !w.kind && k.soft);
        if (i < 4) { data_window(d, (uint64_t)i, &w2); CHECK(!memcmp(w.set, w2.set, 32 * 32 * 64) && !memcmp(w.wt, w2.wt, 32 * 32 * 64)); win_free(&w2); }
        for (size_t v = 0; v < (size_t)32 * 32 * 64; v++) {
            const int e = k.soft[v], ink = w.set[v] == SETS[T_INK];
            if (!e) {
                CHECK(w.set[v] == SETS[k.kind[v]] && fabsf((float)w.wt[v] - (float)d->cw[k.kind[v]]) < 1);
                hn[k.kind[v]]++, hw[k.kind[v]] += w.wt[v];
                continue;
            }
            CHECK(k.ct[v] && k.kind[v] != T_OUT && (ink || w.set[v] == SETS[T_PAP]) && !(e == 1 && ink) && !(e == 255 && !ink));
            CHECK(fabsf((float)w.wt[v] - (float)d->cw[ink ? T_INK : T_PAP]) < 1);
            n[e]++, ni[e] += ink, sw[ink] += w.wt[v], nw[ink]++;
        }
        win_free(&w), win_free(&k);
    }
    double worst = 0, tot = 0, dev = 0;
    int bins = 0;
    for (int e = 1; e < 256; e++) {
        if (n[e] < 200) continue;
        const double p = (e - 1) / 254.0, q = ni[e] / n[e], sd = sqrt(p * (1 - p) / n[e]);
        if (sd > 0) chi += (q - p) * (q - p) / (sd * sd), bins++;
        worst = fmax(worst, fabs(q - p)), tot += n[e], dev += n[e] * (q - p);
    }
    printf("  soft: %.0f soft voxels in 400 windows over %d target values: ink share of the draws against p: worst |diff| %.4f, mean signed %.5f, chi2 / bins %.2f; "
           "mean weight drawn ink %.2f, drawn papyrus %.3f\n", tot, bins, worst, dev / tot, chi / bins, sw[1] / nw[1], sw[0] / nw[0]);
    /* unbiased: the share is p within its binomial spread at every value (chi2 per bin about 1; 2 would be a 30-sigma excess over >= 200 bins) */
    CHECK(bins >= 200 && fp_lt(chi / bins, 2) && fp_lt(fabs(dev / tot), 0.002));
    CHECK(fp_lt(fabs(sw[1] / nw[1] - d->cw[T_INK]), 0.02 * d->cw[T_INK] + 0.01) && fp_lt(fabs(sw[0] / nw[0] - d->cw[T_PAP]), 0.02 * d->cw[T_PAP] + 0.01));
    CHECK(hn[T_INK] > 0 && hn[T_PAP] > 0 && hn[T_VOID] > 0);   /* hard-labelled band voxels and void are still there */
    /* data_targets: without soft bytes it is the hard rule, bit for bit, whether soft is absent or all zero */
    {
        enum { V = 4096 };
        static uint8_t kd[V], z0[V], s1[V], w1[V], s2[V], w2[V];
        for (int v = 0; v < V; v++) kd[v] = (uint8_t)(v % T_N);
        data_targets(d->cw, 77, V, kd, nullptr, s1, w1), data_targets(d->cw, 77, V, kd, z0, s2, w2);
        CHECK(!memcmp(s1, s2, V) && !memcmp(w1, w2, V));
        for (int v = 0; v < V; v++) CHECK(s1[v] == SETS[kd[v]]);
    }
    char *m = data_manifest(d);
    CHECK(strstr(m, "\nsoft\t") && strstr(m, "\tteacher/ink-2.215um.zarr/0\n"));
    free(m);
    /* the cache of a soft sample is read back; taking the soft array away rebuilds it and gives the hard sample's counts */
    char f[1100], sp[1100];
    struct stat st;
    cache_name(SYN, 0, f, sizeof f);
    CHECK(!stat(f, &st));
    const struct timespec t0 = st.st_mtim;
    data *d1 = data_open(c, (int[3]){32, 32, 64});
    CHECK(d1 && !stat(f, &st) && st.st_mtim.tv_sec == t0.tv_sec && st.st_mtim.tv_nsec == t0.tv_nsec && d1->cnt[T_INK] == d->cnt[T_INK] && d1->cum[d1->nb - 1] == d->cum[d->nb - 1]);
    data_close(d1);
    /* as a test sample: evaluation windows carry the soft bytes beside the hard kinds (evaluation scores the kinds) */
    char ex[1200];
    snprintf(ex, sizeof ex, "sample %s test\n", SYN);
    cfg *c2 = tcfg(SYN, ex);
    data *d2 = data_open(c2, (int[3]){32, 32, 64});
    CHECK(d2 && d2->ne > 0);
    int64_t es = 0;
    for (int e = 0; e < d2->ne; e++) {
        win w = {};
        data_eval(d2, e, &w);
        const int64_t *o = d2->ev[e].o;
        CHECK(w.soft && w.kind && w.ink);
        for (int z = 0; z < 32; z++)
            for (int y = 0; y < 32; y++)
                for (int x = 0; x < 64; x++) {
                    const size_t ov = ((size_t)z * 32 + y) * 64 + x;
                    const int64_t gz = o[0] + z, gy = o[1] + y, gx = o[2] + x;
                    if (gz >= SZ || gy >= SY || gx >= SX) { CHECK(!w.soft[ov]); continue; }
                    CHECK(w.soft[ov] == E[gz][gy][gx] && w.kind[ov] == K[gz][gy][gx]);
                    es += w.soft[ov] != 0;
                }
        win_free(&w);
    }
    CHECK(es > 0);
    data_close(d2);
    cfg_free(c2);
    data_close(d);
    snprintf(sp, sizeof sp, "%s/soft/.zarray", SYN);   /* the array is gone for the loader */
    CHECK(!unlink(sp));
    d = data_open(c, (int[3]){32, 32, 64});
    CHECK(d && !d->s[0].z[3] && d->cnt[T_INK] == round(d->cnt[T_INK]) && !stat(f, &st) && (st.st_mtim.tv_sec != t0.tv_sec || st.st_mtim.tv_nsec != t0.tv_nsec));
    char *m0 = data_manifest(d);
    CHECK(!strstr(m0, "\nsoft\t"));
    free(m0);
    data_close(d);
    cfg_free(c);
    syn_rm();
    return 0;
}
ULTRA_TEST(soft);

/* the reserved-region guard on soft-target samples: it reads the group's source and box, never its arrays, so a sample with teacher
   probabilities is refused exactly where one with hard labels is: for each of the reserved volumes, a box reaching one voxel into the
   reserved z range is refused and the box ending at it is opened (with its soft array); no box at all is refused */
static int test_softguard(void)
{
    const int N = sizeof reserved / sizeof *reserved;
    int refused = 0, opened = 0;
    for (int i = 0; i < N; i++)
        for (int over = 0; over < 2; over++) {
            char src[160];
            snprintf(src, sizeof src, "%s/volumes/%s-9.362um", reserved[i].scroll, reserved[i].vol);
            syn_rm();
            CHECK(!data_synth_soft(SYN, src, reserved[i].z - SZ + over));
            cfg *c = tcfg(SYN, "");
            data *d = data_open(c, (int[3]){32, 32, 32});
            /* the same boxes with hard labels only: the same answer */
            syn_rm();
            CHECK(!data_synth(SYN, src, reserved[i].z - SZ + over));
            data *h = data_open(c, (int[3]){32, 32, 32});
            CHECK((d != nullptr) == !over && (h != nullptr) == !over && (!d || d->s[0].z[3]));
            refused += !d, opened += d != nullptr;
            data_close(d), data_close(h);
            cfg_free(c);
        }
    /* a soft sample whose attributes lost the box: refused (a reserved scroll with no box is always refused) */
    syn_rm();
    CHECK(!data_synth_soft(SYN, "PHerc0125/volumes/20250821151825-9.362um", 0));
    char at[1100], t[2000] = {};
    snprintf(at, sizeof at, "%s/.zattrs", SYN);
    FILE *o = fopen(at, "r+");
    CHECK(o && fread(t, 1, sizeof t - 1, o) > 0);
    char *k = strstr(t, "\"box_level0\"");
    CHECK(k);
    memcpy(k, "\"box_levelX\"", 12);
    rewind(o), fputs(t, o), fclose(o);
    cfg *c = tcfg(SYN, "");
    CHECK(!data_open(c, (int[3]){32, 32, 32}));
    cfg_free(c);
    printf("  softguard: %d reserved volumes: soft samples reaching the reserved range refused %d, ending at it opened %d; without a box refused\n", N, refused, opened);
    CHECK(refused == N && opened == N);
    syn_rm();
    return 0;
}
ULTRA_TEST(softguard);

/* volume pairs (docs/DATA.md 9): a CT array and a teacher volume on its grid, no labels. Kinds come from the CT alone; the teacher's byte is
   the target on material and nowhere else (its ink in the air above the face is not a target); the tables' masses are the brute-force ones
   (the ring counted as void); windows draw {ink} in the share p; a z range in the cfg is trained around and evaluated inside; coarser table
   arrays give nearly the same masses; eval_tiles caps the tiles; the guard reads a pair as any sample */
static int vkind(int z, int y, int x)   /* brute force: 0 mask, T_VOID, T_IGN (the ring), T_MAT */
{
    const int ct = sct(z, y, x);
    if (!ct) return T_IGN;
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
/* files, then directories: a pair written after another must not find the other's table arrays */
static int prm_cb(const char *p, const struct stat *, int, struct FTW *) { return unlink(p) && rmdir(p); }
static void pair_rm(void)
{
    char f[1100];
    nftw(syn_path(), prm_cb, 16, FTW_DEPTH | FTW_PHYS);
    for (int t = 0; t < 2; t++) cache_name(syn_path(), t, f, sizeof f), unlink(f);
}
static int test_pair(void)
{
    static uint8_t K[SZ][SY][SX], E[SZ][SY][SX];
    enum { Z0 = 32, Z1 = 64 };   /* block-aligned: the range is taken out of the block masses by the share of each block's z extent */
    double cnt[2][T_N] = {}, air = 0;   /* masses as the table counts them, whole and outside z Z0..Z1 */
    for (int z = 0; z < SZ; z++)
        for (int y = 0; y < SY; y++)
            for (int x = 0; x < SX; x++) {
                const int k = K[z][y][x] = (uint8_t)vkind(z, y, x), b = vsoft(z, y, x), ct = sct(z, y, x);
                E[z][y][x] = k == T_MAT ? (uint8_t)(1 + (b * 254 + 127) / 255) : 0;
                air += k != T_MAT && b;
                for (int r = 0; r < 2; r++) {
                    if (r && z >= Z0 && z < Z1) continue;
                    if (k == T_MAT) cnt[r][T_INK] += b / 255.0, cnt[r][T_PAP] += 1 - b / 255.0;
                    else if (ct) cnt[r][T_VOID]++;
                }
            }
    CHECK(air > 100);
    for (int tab = 0; tab < 2; tab++) {
        pair_rm();
        CHECK(!data_synth_pair(SYN, "PHercParis4/volumes/20260411134726-2.400um", 0, tab));
        char t[2400];
        snprintf(t, sizeof t, "sample %s train\nseed 5\n", SYN);
        cfg *c = cfg_parse(t);
        data *d = data_open(c, (int[3]){32, 32, 64});
        CHECK(d && d->s[0].vol && !d->s[0].z[1] && !d->s[0].z[2] && d->s[0].kt[0] == tab && d->s[0].kt[1] == tab && d->ne == 0);
        const sample *s = &d->s[0];
        double worst = 0;
        for (int k = T_VOID; k <= T_INK; k++) worst = fmax(worst, fabs(d->cnt[k] - cnt[0][k]) / cnt[0][k]);
        printf("  pair: tables %s: void %.0f papyrus %.1f ink %.1f (brute force %.0f %.1f %.1f; worst relative difference %.4f); class weights %.3f %.3f %.3f\n",
               tab ? "from the 2x coarser arrays" : "from the arrays", d->cnt[T_VOID], d->cnt[T_PAP], d->cnt[T_INK], cnt[0][T_VOID], cnt[0][T_PAP], cnt[0][T_INK], worst,
               d->cw[T_VOID], d->cw[T_PAP], d->cw[T_INK]);
        CHECK(fp_lt(worst, tab ? 0.2 : 1e-3) && d->cnt[T_MAT] == 0 && d->cw[T_MAT] == 0 && fabs(d->cw[T_INK] - 255) < 1e-9);
        if (!tab) {
            int64_t bad = 0;
            box b;
            box_read(s, (int64_t[3]){0, 0, 0}, (int64_t[3]){SZ, SY, SX}, &b);
            CHECK(!b.ink && !b.dep && b.soft);
            for (size_t v = 0; v < (size_t)SZ * SY * SX; v++) bad += b.kind[v] != (&K[0][0][0])[v] || b.soft[v] != (&E[0][0][0])[v] || (b.soft[v] && b.kind[v] != T_MAT);
            box_free(&b);
            CHECK(!bad);
            double ni = 0, np = 0, ep = 0, nv = 0;
            for (int i = 0; i < 200; i++) {
                win w, k;
                int za;
                data_window(d, (uint64_t)i, &w);
                draw(d, (uint64_t)i, &k, &za);
                wdesc e;   /* the descriptor names the same voxels: its box's CT sum is the unaugmented window's */
                data_desc(d, (uint64_t)i, &e);
                CHECK(e.kind == WK_INK && !strcmp(e.ct, "PHercParis4/volumes/20260411134726-2.400um") && !strcmp(e.tgt, "teacher/ink3d.zarr/2") && !e.level);
                CHECK((e.box[1] - e.box[0]) * (e.box[3] - e.box[2]) * (e.box[5] - e.box[4]) == 32 * 32 * 64);
                int64_t sb = 0, sw = 0;
                for (int64_t z = e.box[0]; z < e.box[1]; z++)
                    for (int64_t y = e.box[2]; y < e.box[3]; y++)
                        for (int64_t x = e.box[4]; x < e.box[5]; x++) sb += z >= 0 && z < SZ && y >= 0 && y < SY && x >= 0 && x < SX ? sct((int)z, (int)y, (int)x) : 0;
                for (size_t v = 0; v < (size_t)32 * 32 * 64; v++) sw += k.ct[v];
                CHECK(sb == sw);
                for (size_t v = 0; v < (size_t)32 * 32 * 64; v++) {
                    if (k.kind[v] == T_MAT) {
                        CHECK(k.soft[v] && (w.set[v] == SETS[T_INK] || w.set[v] == SETS[T_PAP]));
                        ni += w.set[v] == SETS[T_INK], np++, ep += (k.soft[v] - 1) / 254.0;
                    } else CHECK(!k.soft[v] && w.set[v] == SETS[k.kind[v]] && (k.kind[v] == T_VOID || !w.wt[v]));
                    nv += k.kind[v] == T_VOID;
                }
                win_free(&w), win_free(&k);
            }
            printf("  pair: 200 windows: %.0f material voxels, drawn ink %.4f of them (the teacher's mean probability there %.4f); %.0f void voxels\n", np, ni / np, ep / np, nv);
            CHECK(np > 100000 && nv > 100000 && fp_lt(fabs(ni - ep), 5 * sqrt(np * 0.25)));
        }
        data_close(d);
        cfg_free(c);
        /* a z range: trained on outside it, evaluated inside it */
        snprintf(t, sizeof t, "sample %s train %d %d\nsample %s test %d %d\nseed 5\n", SYN, Z0, Z1, SYN, Z0, Z1);
        c = cfg_parse(t);
        d = data_open(c, (int[3]){32, 32, 64});
        CHECK(d && d->ns == 2);
        worst = 0;
        for (int k = T_VOID; k <= T_INK; k++) worst = fmax(worst, fabs(d->cnt[k] - cnt[1][k]) / cnt[1][k]);
        if (tab) printf("  pair: the same outside z %d:%d (the sheet's lower voxels are held out): worst relative difference %.4f\n", Z0, Z1, worst);
        CHECK(fp_lt(worst, tab ? 0.5 : 1e-3));
        if (!tab) {
            int64_t nout = 0;
            for (int i = 0; i < 40; i++) {
                win w, k;
                int za;
                data_window(d, (uint64_t)i, &w);
                draw(d, (uint64_t)i, &k, &za);
                CHECK(k.sample == 0);
                for (size_t v = 0; v < (size_t)32 * 32 * 64; v++) {
                    nout += k.kind[v] == T_OUT;
                    CHECK(k.kind[v] != T_OUT || (!w.wt[v] && !k.soft[v]));
                }
                win_free(&w), win_free(&k);
            }
            CHECK(nout > 0);
            const sample *e2 = &d->s[1];
            CHECK(e2->test && e2->hold_lo == Z0 && e2->hold_hi == Z1 && e2->ex_lo == 0 && e2->ex_hi == SZ && d->ne > 0);
            int64_t es = 0;
            for (int e = 0; e < d->ne; e++) {
                win w = {};
                data_eval(d, e, &w);
                const int64_t *o = d->ev[e].o;
                CHECK(o[0] >= Z0 && o[0] < Z1 && !w.ink && !w.dep && w.soft && w.kind);
                for (int z = 0; z < 32; z++)
                    for (int y = 0; y < 32; y++)
                        for (int x = 0; x < 64; x++) {
                            const size_t ov = ((size_t)z * 32 + y) * 64 + x;
                            const int64_t gz = o[0] + z, gy = o[1] + y, gx = o[2] + x;
                            if (gz >= SZ || gy >= SY || gx >= SX) { CHECK(!w.soft[ov] && !w.ct[ov]); continue; }
                            const int in = gz >= Z0 && gz < Z1;
                            CHECK(w.kind[ov] == (in ? K[gz][gy][gx] : T_OUT) && w.soft[ov] == (in ? E[gz][gy][gx] : 0));
                            es += w.soft[ov] != 0;
                        }
                win_free(&w);
            }
            CHECK(es > 0);
            char *m = data_manifest(d);
            CHECK(strstr(m, "\ttrain, all but z 32:64\t") && strstr(m, "\ttest, only z 32:64\t") && strstr(m, "\nsoft\t"));
            free(m);
            const int all = d->ne;
            data_close(d);
            cfg_free(c);
            snprintf(t, sizeof t, "sample %s train %d %d\nsample %s test %d %d\nseed 5\neval_tiles 3\n", SYN, Z0, Z1, SYN, Z0, Z1);
            c = cfg_parse(t);
            d = data_open(c, (int[3]){32, 32, 64});
            CHECK(d && all > 3 && d->ne == 3);
        }
        data_close(d);
        cfg_free(c);
    }
    /* the guard: a pair of a prize volume reaching its reserved range is refused, one ending at it is opened; a z range on a labelled sample is refused */
    for (int over = 0; over < 2; over++) {
        pair_rm();
        CHECK(!data_synth_pair(SYN, "PHerc0191/volumes/20250821151635-9.362um", 12652 - SZ + over, 0));
        cfg *c = tcfg(SYN, "");
        data *d = data_open(c, (int[3]){32, 32, 32});
        CHECK((d != nullptr) == !over);
        data_close(d);
        cfg_free(c);
    }
    pair_rm();
    CHECK(!data_synth(SYN, SRC, 0));
    char t[2400];
    snprintf(t, sizeof t, "sample %s train 8 16\nseed 5\n", SYN);
    cfg *c = cfg_parse(t);
    CHECK(c && !data_open(c, (int[3]){32, 32, 32}));
    cfg_free(c);
    pair_rm();
    return 0;
}
ULTRA_TEST(pair);

/* a volume pair with the teacher's coverage (ultra carry's cov, linked by ultra pair): cov 0 on x < XC. There, material is no target (T_IGN, soft
   0) and void stays void: the windows' kinds, the block masses (from the arrays and from the 2x coarser tables) and the evaluation tiles (none
   wholly in the uncovered half) follow; the masses equal a brute force over the planted sample */
static int test_paircov(void)
{
    enum { XC = SX / 2 };
    double cnt[T_N] = {};
    for (int z = 0; z < SZ; z++)
        for (int y = 0; y < SY; y++)
            for (int x = 0; x < SX; x++) {
                const int k = vkind(z, y, x), b = vsoft(z, y, x);
                if (k == T_MAT && x >= XC) cnt[T_INK] += b / 255.0, cnt[T_PAP] += 1 - b / 255.0;
                else if (k != T_MAT && sct(z, y, x)) cnt[T_VOID]++;
            }
    const size_t V = (size_t)SZ * SY * SX;
    uint8_t *cv = malloc(V);
    for (size_t v = 0; v < V; v++) cv[v] = v % SX < XC ? 0 : 255;
    for (int tab = 0; tab < 2; tab++) {
        pair_rm();
        CHECK(!data_synth_pair(SYN, "PHercParis4/volumes/20260411134726-2.400um", 0, tab));
        char p[1100], t[2400];
        snprintf(p, sizeof p, "%s/cov", SYN);
        zarr *z = zarr_create(p, 0, (int64_t[3]){SZ, SY, SX}, (int[3]){32, 32, 64}, 1, 0, nullptr);
        CHECK(z && !zarr_write(z, (int64_t[3]){0, 0, 0}, (int64_t[3]){SZ, SY, SX}, cv));
        zarr_close(z);
        snprintf(t, sizeof t, "sample %s train\nseed 5\n", SYN);
        cfg *c = cfg_parse(t);
        data *d = data_open(c, (int[3]){32, 32, 64});
        CHECK(d && d->s[0].vol && d->s[0].zv);
        double worst = 0;
        for (int k = T_VOID; k <= T_INK; k++) worst = fmax(worst, fabs(d->cnt[k] - cnt[k]) / cnt[k]);
        printf("  paircov: tables %s: void %.0f papyrus %.1f ink %.1f (brute force %.0f %.1f %.1f; worst relative difference %.4f)\n", tab ? "from the 2x coarser arrays" : "from the arrays",
               d->cnt[T_VOID], d->cnt[T_PAP], d->cnt[T_INK], cnt[T_VOID], cnt[T_PAP], cnt[T_INK], worst);
        CHECK(fp_lt(worst, tab ? 0.2 : 1e-3));
        box b;
        int64_t bad = 0, unc = 0;
        box_read(&d->s[0], (int64_t[3]){0, 0, 0}, (int64_t[3]){SZ, SY, SX}, &b);
        for (int zz = 0; zz < SZ; zz++)
            for (int y = 0; y < SY; y++)
                for (int x = 0; x < SX; x++) {
                    const size_t v = ((size_t)zz * SY + y) * SX + x;
                    const int k = vkind(zz, y, x), want = k == T_MAT && x < XC ? T_IGN : k;
                    bad += b.kind[v] != want || (x < XC && b.soft[v]) || (x >= XC && k == T_MAT && !b.soft[v]);
                    unc += k == T_MAT && x < XC;
                }
        box_free(&b);
        printf("  paircov: box kinds: %lld voxels differ (%lld material voxels uncovered)\n", (long long)bad, (long long)unc);
        CHECK(!bad && unc > 10000);
        data_close(d);
        cfg_free(c);
        snprintf(t, sizeof t, "sample %s train 32 64\nsample %s test 32 64\nseed 5\n", SYN, SYN);   /* as test_pair: evaluated inside z 32..64 */
        c = cfg_parse(t);
        d = data_open(c, (int[3]){32, 32, 64});
        CHECK(d && d->ns == 2 && d->s[1].test && d->s[1].nto > 0);
        int64_t inunc = 0;
        for (int64_t i = 0; i < d->s[1].nto; i++) inunc += d->s[1].to[i][2] + d->s[1].ec[2] <= XC;
        printf("  paircov: test: %lld evaluation tiles, %lld wholly in the uncovered half\n", (long long)d->s[1].nto, (long long)inunc);
        CHECK(!inunc);
        data_close(d);
        cfg_free(c);
    }
    free(cv);
    pair_rm();
    return 0;
}
ULTRA_TEST(paircov);

/* arr_at: a pair whose soft / soft_tab links do not resolve (the local copy absent) opens them through "soft_url" / "soft_tab_url"
   (a local path and a file:// URL here) and gives the same windows (the soft targets are their set / wt); without the attributes it is refused */
static int test_softurl(void)
{
    pair_rm();
    CHECK(!data_synth_pair(SYN, "PHercParis4/volumes/20260411134726-2.400um", 0, 1));
    char t[2400];
    snprintf(t, sizeof t, "sample %s train\nseed 5\n", SYN);
    cfg *c = cfg_parse(t);
    data *d = data_open(c, (int[3]){32, 32, 64});
    CHECK(d);
    win w0[3] = {};
    for (int i = 0; i < 3; i++) data_window(d, (uint64_t)i, &w0[i]);
    data_close(d);
    char sf[2][1100], mv[2][1100], za[1100], cf[1100];
    for (int a = 0; a < 2; a++) {
        snprintf(sf[a], sizeof sf[a], "%s/%s", SYN, a ? "soft_tab" : "soft"), snprintf(mv[a], sizeof mv[a], "%s.%s", SYN, a ? "softtabstore" : "softstore");
        CHECK(!rename(sf[a], mv[a]));
    }
    cache_name(SYN, 0, cf, sizeof cf);
    unlink(cf);
    d = data_open(c, (int[3]){32, 32, 64});
    const int refused = d == nullptr;
    if (d) data_close(d);
    snprintf(za, sizeof za, "%s/.zattrs", SYN);
    FILE *f = fopen(za, "r");
    char txt[16384];
    const size_t n = f ? fread(txt, 1, sizeof txt - 1, f) : 0;
    if (f) fclose(f);
    txt[n] = 0;
    char *b = strchr(txt, '{');
    CHECK(b);
    char out[19000];
    snprintf(out, sizeof out, "{\"soft_url\": \"%s\", \"soft_tab_url\": \"file://%s\", %s", mv[0], mv[1], b + 1);
    f = fopen(za, "w");
    CHECK(f);
    fputs(out, f), fclose(f);
    d = data_open(c, (int[3]){32, 32, 64});
    int same = d != nullptr;
    if (d) {   /* the manifest names the store read */
        char *m = data_manifest(d), want[1200];
        snprintf(want, sizeof want, "\nsoft_read\t");
        same &= strstr(m, want) && strstr(m, ".softstore\n");
        free(m);
    }
    for (int i = 0; i < 3 && d; i++) {
        win w = {};
        data_window(d, (uint64_t)i, &w);
        const size_t V = (size_t)32 * 32 * 64;
        same &= !memcmp(w.ct, w0[i].ct, V) && !memcmp(w.set, w0[i].set, V) && !memcmp(w.wt, w0[i].wt, V);   /* a pair's soft targets are in set / wt */
        win_free(&w);
    }
    if (d) data_close(d);
    for (int i = 0; i < 3; i++) win_free(&w0[i]);
    printf("  softurl: without soft links and urls %s; through soft_url / soft_tab_url %s\n", refused ? "refused" : "OPENED (wrong)", same ? "the same windows" : "DIFFERENT or failed");
    for (int a = 0; a < 2; a++) rmrf(mv[a]);
    cfg_free(c);
    pair_rm();
    return !refused || !same;
}
ULTRA_TEST(softurl);
/* The reserved switch (data.h). REFUSE (the process default) refuses and marks nothing; ALLOW refuses nothing and marks the run for what REFUSE
   would have refused: a box past the limit (data_guard), a read past it (norm_read), a training sample reaching it, a training sample whose
   attributes (or their "teacher") say saw_reserved; an evaluation sample past it is taken unmarked. reserved_begin: the mode from cfg, the init
   checkpoint's flag refused under REFUSE and carried under ALLOW, and the flag reset at a run's start. */
static int test_reserved(void)
{
    char why[200];
    const double bad[6] = {0, 13895, 0, 1, 0, 1};
    const char *src = "https://x/PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr/";
    int res[32] = {}, k = 0;
    data_reserved_set(0), data_saw_reset();
    res[k++] = data_guard(src, bad, why, sizeof why) == 1 && !reserved_saw() && data_reserved_hit(src, bad, why, sizeof why);
    data_reserved_set(1);
    res[k++] = data_guard(src, bad, why, sizeof why) == 0 && reserved_saw() && data_reserved_hit(src, bad, why, sizeof why);
    data_saw_reset();
    res[k++] = data_guard(src, (const double[6]){0, 13894, 0, 1, 0, 1}, why, sizeof why) == 0 && !reserved_saw();   /* below the limit: no mark */
    /* norm_read past the limit of a store named for PHerc0125 (level 7: the limit 13894 >> 7 = 108 of 160) */
    char g[96];
    snprintf(g, sizeof g, "/tmp/ultra_test_res.%d.PHerc0125.zarr", (int)getpid());
    zarr *z = zarr_create(g, 0, (const int64_t[3]){160, 8, 8}, (const int[3]){32, 8, 8}, 0, 0, nullptr);
    uint8_t buf[64 * 64];
    CHECK(z);
    data_reserved_set(0), data_saw_reset();
    res[k++] = norm_read(z, g, 7, (const int64_t[3]){100, 0, 0}, (const int64_t[3]){32, 8, 8}, buf) == -2 && !reserved_saw() &&
               norm_z_limit(g, 7, zarr_shape(z)) == 108;
    data_reserved_set(1);
    res[k++] = norm_read(z, g, 7, (const int64_t[3]){100, 0, 0}, (const int64_t[3]){32, 8, 8}, buf) == 0 && reserved_saw() &&
               norm_z_limit(g, 7, zarr_shape(z)) == 160 && norm_z_reserved(g, 7, zarr_shape(z)) == 108;
    zarr_close(z);
    rmrf(g);
    /* data_open: a training sample reaching the limit, the same as an evaluation sample, a clean sample with saw_reserved in its attributes or
       its teacher's: REFUSE refuses each, ALLOW opens each and marks all but the evaluation sample */
    const struct { const char *src; int zoff, test; const char *attr; } cs[] = {
        {"PHerc0191/volumes/20250821151635-9.362um", 12652 - SZ + 1, 0, nullptr}, {"PHerc0191/volumes/20250821151635-9.362um", 12652 - SZ + 1, 1, nullptr},
        {"PHerc0343P/volumes/20250521134555-8.640um", 0, 0, "\"saw_reserved\":true"}, {"PHerc0343P/volumes/20250521134555-8.640um", 0, 0, "\"teacher\":{\"saw_reserved\":1}"}};
    char cl[96];
    snprintf(cl, sizeof cl, "/tmp/ultra_test_res_clean.%d.zarr", (int)getpid());
    rmrf(cl);
    CHECK(!data_synth(cl, "PHerc0343P/volumes/20250521134555-8.640um", 0));
    for (int i = 0; i < 4; i++)
        for (int allow = 0; allow < 2; allow++) {
            syn_rm();
            CHECK(!data_synth(SYN, cs[i].src, cs[i].zoff));
            if (cs[i].attr) {   /* the attribute added to the group's .zattrs */
                char p[300], t[2000];
                snprintf(p, sizeof p, "%s/.zattrs", SYN);
                FILE *f = fopen(p, "r");
                CHECK(f);
                const size_t n = fread(t, 1, sizeof t - 1, f);
                fclose(f);
                t[n] = 0;
                char *e = strrchr(t, '}');
                CHECK(e);
                snprintf(e, sizeof t - (size_t)(e - t), ",%s}", cs[i].attr);
                CHECK((f = fopen(p, "w")) && fputs(t, f) >= 0 && !fclose(f));
            }
            char t[600];   /* an evaluation sample goes with a clean training sample (class weights come from the training zones) */
            snprintf(t, sizeof t, "sample %s %s\n%s%s%sseed 5\n", SYN, cs[i].test ? "test" : "train", cs[i].test ? "sample " : "", cs[i].test ? cl : "",
                     cs[i].test ? " train\n" : "");
            cfg *c = cfg_parse(t);
            CHECK(c);
            data_reserved_set(allow), data_saw_reset();
            data *d = data_open(c, (int[3]){32, 32, 32});
            res[k++] = allow ? d && reserved_saw() == !cs[i].test : !d && !reserved_saw();
            data_close(d);
            cfg_free(c);
        }
    syn_rm(), rmrf(cl);
    /* refuse: an unregistered other scan of a prize scroll (named scroll, unlisted volume id) is refused whole, by the reserved table and by
       norm's limit (0), whatever its box; a registered and listed one (PHerc1203's 2.403 um scan) keeps its own limit. A scan of another scroll
       whose z size only happens to equal a prize volume's (PHerc0139 pag0 has PHerc1545's 20961) is not reserved; the same size with neither
       a scroll name nor an id (a renamed copy) is still taken as the prize volume */
    data_reserved_set(0), data_saw_reset();
    const char *other = "/x/PHerc0125/volumes/20260101120000-2.400um-0.2m-78keV-masked.zarr";
    const int64_t sh125[3] = {300, 9, 9}, s1545[3] = {20961, 9, 9};
    res[k++] = data_guard(other, (const double[6]){0, 1, 0, 1, 0, 1}, why, sizeof why) == 1 && norm_z_limit(other, 2, sh125) == 0 &&
               norm_z_limit("/x/PHerc1203/volumes/20260319130212-2.403um.zarr", 0, (const int64_t[3]){15137, 9, 9}) == 10092 &&
               norm_z_limit("/x/PHerc0139/volumes/20251107132835-9.362um-1.2m-113keV-pag0-masked.zarr", 0, s1545) == 20961 &&
               norm_z_limit("/renamed/copy", 0, s1545) == 13974 && !reserved_saw();
    /* reserved_begin */
    cfg *ca = cfg_parse("seed 1\n"), *cr = cfg_parse("reserved refuse\n");
    CHECK(ca && cr && ca->reserved == 1 && cr->reserved == 0);
    data_saw_mark("a test mark from before the run");
    res[k++] = reserved_begin(cr, "1", nullptr) != 0 && !data_reserved_allow();
    res[k++] = reserved_begin(cr, "0", nullptr) == 0 && !reserved_saw();
    res[k++] = reserved_begin(ca, "1", nullptr) == 0 && data_reserved_allow() && reserved_saw();
    res[k++] = reserved_begin(ca, nullptr, nullptr) == 0 && !reserved_saw();
    cfg_free(ca), cfg_free(cr);
    data_reserved_set(0), data_saw_reset();
    int nok = 0;
    for (int i = 0; i < k; i++) nok += res[i];
    printf("reserved: %d of %d switch checks hold:", nok, k);
    for (int i = 0; i < k; i++) printf(" %d", res[i]);
    printf("\n");
    CHECK(nok == k);
    return 0;
}
ULTRA_TEST(reserved);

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
    {   /* pick itself: blocks drawn in proportion to their weight mass (d->cum), each in its own sample, the window around its block and
           inside the sample's extent, every permutation and flip drawn */
        enum { ND = 20000 };
        int flip[8] = {}, badb = 0, zero = 0;
        int64_t *cnt = calloc((size_t)d->nb, sizeof *cnt);
        for (int i = 0; i < ND; i++) {
            place p;
            pick(d, (uint64_t)i, &p);
            const sample *s = &d->s[p.si];
            const int64_t b = p.blk - s->b0, bp[3] = {b / (s->bn[1] * s->bn[2]) * BS, b / s->bn[2] % s->bn[1] * BS, b % s->bn[2] * BS};
            int ok = p.blk >= s->b0 && (p.si == d->ns - 1 || p.blk < d->s[p.si + 1].b0);
            for (int a = 0; a < 3; a++) ok &= p.o[a] <= bp[a] && p.o[a] + p.m[a] >= bp[a] + BS;
            badb += !ok;
            cnt[p.blk]++, perm[p.perm]++, flip[p.flip]++;
        }
        double worst = 0;
        for (int64_t k = 0; k < d->nb; k++) {
            const double w = d->cum[k] - (k ? d->cum[k - 1] : 0), q = w / d->cum[d->nb - 1], e = ND * q;
            if (w <= 0) { zero += cnt[k] != 0; continue; }
            const double z = fabs((double)cnt[k] - e) / sqrt(e * (1 - q) + 1);
            worst = z > worst ? z : worst;
        }
        printf("  sampler: %d samples, %lld blocks; %d draws: worst |count - expected| %.2f sd, %d draws on weightless blocks, %d outside their "
               "block or sample\n", d->ns, (long long)d->nb, ND, worst, zero, badb);
        free(cnt);
        CHECK(!badb && !zero && worst < 5.5);
        if (d->ns < 2) printf("  sampler: one sample (the sample choice is checked by sampler2)\n");
        for (int p = 0; p < 6; p++) CHECK(perm[p] > ND / 6 * 8 / 10);
        for (int f = 0; f < 8; f++) CHECK(flip[f] > ND / 8 * 8 / 10);
    }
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

/* two samples (a synthetic volume pair whole, and again trained outside z 16:48): pick's sample choice follows the blocks' weight mass */
static int test_sampler2(void)
{
    pair_rm();
    CHECK(!data_synth_pair(SYN, "PHercParis4/volumes/20260411134726-2.400um", 0, 1));
    char extra[300];
    snprintf(extra, sizeof extra, "sample %s train 16 48\n", SYN);
    cfg *c = tcfg(SYN, extra);
    data *d = c ? data_open(c, (int[3]){32, 32, 32}) : nullptr;
    CHECK(d && d->ns == 2);
    enum { ND = 20000 };
    int n1 = 0, bad = 0;
    for (int i = 0; i < ND; i++) {
        place p;
        pick(d, (uint64_t)i, &p);
        n1 += p.si == 1;
        bad += p.blk < d->s[p.si].b0 || (p.si == 0 && p.blk >= d->s[1].b0);
    }
    const double q = (d->cum[d->nb - 1] - d->cum[d->s[1].b0 - 1]) / d->cum[d->nb - 1], z = fabs(n1 - ND * q) / sqrt(ND * q * (1 - q));
    printf("  sampler2: second sample's weight share %.4f, drawn %.4f (%.2f sd), %d draws outside their sample's blocks\n", q, (double)n1 / ND, z, bad);
    CHECK(q > 0.05 && q < 0.95 && z < 5 && !bad);
    data_close(d);
    cfg_free(c);
    pair_rm();
    return 0;
}
ULTRA_TEST(sampler2);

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
static void gather_ref(const sample *s, const box *b, const int n[3], const int lim[3], int perm, int flip, int64_t zlo, int64_t zhi, int inside, int ext, win *w)
{
    const size_t V = (size_t)n[0] * n[1] * n[2];
    w->ct = calloc(V, 1), w->kind = calloc(V, 1), w->soft = b->soft ? calloc(V, 1) : nullptr;
    ext = ext && b->ink && b->dep;   /* a volume pair has neither */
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
                if (b->soft) w->soft[ob + i2] = b->soft[sv];
                if (ext) w->ink[ob + i2] = b->ink[sv], w->dep[ob + i2] = b->dep[sv];
            }
        }
    }
}
/* gather's row copies against the per-voxel form: every symmetry, the zone axis on each output axis (sample ax 0..2), in and out of the
   zone, a box partly outside the sample, soft and ext arrays */
static int test_gathers(void)
{
    enum { S0 = 9, S1 = 7, S2 = 8 };
    sample s = {.S = {S0, S1, S2}};
    const int64_t V = (int64_t)S0 * S1 * S2;
    box b = {.lo = {-2, 1, -1}, .m = {S0 + 3, S1 - 1, S2 + 2}};
    const int64_t BV = b.m[0] * b.m[1] * b.m[2];
    b.ct = malloc(BV), b.kind = malloc(BV), b.ink = malloc(BV), b.dep = malloc(BV), b.soft = malloc(BV);
    for (int64_t v = 0; v < BV; v++) b.ct[v] = (uint8_t)(v * 7 + 1), b.kind[v] = (uint8_t)(1 + v % 5), b.ink[v] = (uint8_t)(v * 3), b.dep[v] = (uint8_t)(v + 9), b.soft[v] = (uint8_t)(v * 11);
    (void)V;
    int bad = 0, cases = 0;
    const int n[3] = {9, 9, 9};
    for (int ax = 0; ax < 3; ax++)
        for (int perm = 0; perm < 6; perm++)
            for (int flip = 0; flip < 8; flip++)
                for (int inside = 0; inside < 2; inside++) {
                    s.ax = ax;
                    int lim[3];
                    for (int a = 0; a < 3; a++) lim[a] = (int)b.m[perms[perm][a]];
                    for (int a = 0; a < 3; a++) if (lim[a] > n[a]) lim[a] = n[a];
                    win w1 = {}, w2 = {};
                    gather(&s, &b, n, lim, perm, flip, 2, 6, inside, 1, &w1);
                    gather_ref(&s, &b, n, lim, perm, flip, 2, 6, inside, 1, &w2);
                    const size_t N = (size_t)n[0] * n[1] * n[2];
                    bad += memcmp(w1.ct, w2.ct, N) || memcmp(w1.kind, w2.kind, N) || memcmp(w1.soft, w2.soft, N) || memcmp(w1.ink, w2.ink, N) || memcmp(w1.dep, w2.dep, N);
                    cases++;
                    win_free(&w1), win_free(&w2);
                }
    box_free(&b);
    printf("  gather: %d of %d cases differ from the per-voxel form\n", bad, cases);
    return bad;
}
ULTRA_TEST(gathers);
static void blur_line_ref(void *c_, int64_t i)   /* one pass of the normalised Gaussian along ax: value (x256) and mask mass (x65535) */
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
/* blur_line against the per-voxel form on every axis, odd sides, masked voxels, radii 1 .. 6: values within one unit of 1/256 */
static int test_blurline(void)
{
    const int n[3] = {13, 9, 11};
    const size_t V = (size_t)n[0] * n[1] * n[2];
    uint16_t *v1 = malloc(V * 2), *m1 = malloc(V * 2), *v2 = malloc(V * 2), *m2 = malloc(V * 2);
    uint64_t r = 7;
    int bad = 0;
    for (int K = 1; K <= 6; K++) {
        float wk[64];
        for (int k = 0; k <= K; k++) wk[k] = (float)exp(-k * k / (2.0 * K * K / 4));
        for (size_t q = 0; q < V; q++) { const int c = (int)(rng(&r) % 256); v1[q] = v2[q] = (uint16_t)(c << 8), m1[q] = m2[q] = c < 30 ? 0 : 65535; }
        for (int a = 2; a >= 0; a--) {
            blur_ctx b1 = {v1, m1, n, a, K, wk}, b2 = {v2, m2, n, a, K, wk};
            const int64_t lines = a == 2 ? (int64_t)n[0] * n[1] : a == 1 ? n[0] : n[1];
            for (int64_t i = 0; i < lines; i++) blur_line(&b1, i), blur_line_ref(&b2, i);
        }
        for (size_t q = 0; q < V; q++) bad += abs(v1[q] - v2[q]) > 1 || abs(m1[q] - m2[q]) > 1;
    }
    printf("  blur_line: %d voxels differ by more than one unit\n", bad);
    free(v1), free(m1), free(v2), free(m2);
    return bad;
}
ULTRA_TEST(blurline);

/* the distances (edt_x, edt_yz) against the brute-force minimum of dz^2 + dy^2 + dx^2 over material in the cube |d| <= R, capped at (R + 1)^2,
   at radii 0 .. 9 and thresholds 0, 1, 100, 256; and a volume pair's fast kind_row against the general one: same CT, kinds and soft bytes */
static int test_kindfast(void)
{
    const int64_t m[3] = {7, 9, 23};
    uint64_t r = 11;
    int bad = 0, badk = 0;
    for (int R = 0; R <= 9; R++)
        for (int ti = 0; ti < 4; ti++) {
            const int tv = (int[]){0, 1, 100, 256}[ti];
            const int64_t P[3] = {m[0] + 2 * R, m[1] + 2 * R, m[2] + 2 * R}, PV = P[0] * P[1] * P[2], V = m[0] * m[1] * m[2];
            uint8_t *cp = malloc(PV), *d = malloc(PV);
            for (int64_t q = 0; q < PV; q++) { const uint64_t u = rng(&r) % 100; cp[q] = (uint8_t)(u < 10 ? 0 : u < 85 ? rng(&r) % 100 : 100 + rng(&r) % 156); }
            sample sm = {.vol = 1, .tvoid = tv, .rvoid = R, .band = {1, 0}, .deep = {1, 0}};
            edt_ctx e = {&sm, cp, d, {P[0], P[1], P[2]}, 0};
            for (int64_t i = 0; i < P[0] * P[1]; i++) edt_x(&e, i);
            e.ax = 1;
            for (int64_t i = 0; i < P[0]; i++) edt_yz(&e, i);
            e.ax = 0;
            for (int64_t i = 0; i < P[1]; i++) edt_yz(&e, i);
            const int cap = (R + 1) * (R + 1);
            for (int64_t z = 0; z < P[0]; z++)
                for (int64_t y = 0; y < P[1]; y++)
                    for (int64_t x = 0; x < P[2]; x++) {
                        int best = cap;
                        for (int dz = -R; dz <= R; dz++)
                            for (int dy = -R; dy <= R; dy++)
                                for (int dx = -R; dx <= R; dx++) {
                                    const int64_t zz = z + dz, yy = y + dy, xx = x + dx;
                                    if (zz < 0 || yy < 0 || xx < 0 || zz >= P[0] || yy >= P[1] || xx >= P[2] || cp[(zz * P[1] + yy) * P[2] + xx] < tv) continue;
                                    const int v = dz * dz + dy * dy + dx * dx;
                                    best = v < best ? v : best;
                                }
                        bad += d[(z * P[1] + y) * P[2] + x] != best;
                    }
            box b1 = {.m = {m[0], m[1], m[2]}, .ct = malloc(V), .kind = malloc(V), .soft = malloc(V)}, b2 = b1;
            b2.ct = malloc(V), b2.kind = malloc(V), b2.soft = malloc(V);
            for (int64_t q = 0; q < V; q++) b1.soft[q] = b2.soft[q] = (uint8_t)rng(&r);
            kind_ctx k1 = {&sm, cp, d, &b1, 0}, k2 = {&sm, cp, d, &b2, 1};
            kind_tables(&k1);
            for (int64_t i = 0; i < m[0] * m[1]; i++) kind_row(&k1, i), kind_row(&k2, i);
            badk += memcmp(b1.ct, b2.ct, V) || memcmp(b1.kind, b2.kind, V) || memcmp(b1.soft, b2.soft, V);
            box_free(&b1), box_free(&b2), free(cp), free(d);
        }
    printf("  edt: %d voxels differ from the brute-force distance; kind_row: %d boxes differ between the volume-pair path and the general one\n", bad, badk);
    return bad || badk;
}
ULTRA_TEST(kindfast);

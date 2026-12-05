#include "zarr.h"
#include "http.h"
#include "ultra.h"
#include <blosc.h>
#include <errno.h>
#include <fcntl.h>
#include <ftw.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <zstd.h>
#include "../third_party/volcomp.h"

/* blosc zstd level of every u8 array written: 3 (measured on a 0.8 Gvox p_ink box: 5 took 52-70 s of CPU for 268 MB, 3 18 s for
   277 MB, 1 8-9 s for 292 MB); the metadata names the same level */
#define ZCLEVEL 3
#define ZSTR2(x) #x
#define ZSTR(x) ZSTR2(x)
#define ZCLEVEL_S ZSTR(ZCLEVEL)

enum { RAW, BLOSC, ZSTD, VOLCOMP };
static const char *codec_name[] = {"raw", "blosc", "zstd", "volcomp"};

struct zarr {
    char *url, *cache;
    int local, v3, sharded, codec, chunk[3], shard[3], r2;   /* r2: a 2-D array (y, x), read as one plane z = 0 */
    int partial;                                              /* zarr_partial */
    char sep;
    uint8_t fill;
    float q;
    int64_t shape[3];
    struct dcache *dc;   /* the disk cache of directory cache (shared by every array opened with it) */
    double um;
    uint64_t id;
    pthread_mutex_t mu;
    char desc[96];
    char *meta;          /* local: the metadata file read at open; its absence later means the array (or its mount) has gone */
};

static int bad(const char *what, const char *url)
{
    fprintf(stderr, "zarr: %s: %s\n", url, what);
    return -1;
}

static int mkdirs(const char *path)
{
    char t[4096];
    snprintf(t, sizeof t, "%s", path);
    for (char *p = t + 1; *p; p++)
        if (*p == '/') {
            *p = 0;
            if (mkdir(t, 0755) && errno != EEXIST) return -1;
            *p = '/';
        }
    return mkdir(t, 0755) && errno != EEXIST ? -1 : 0;
}

/* via a temporary file and rename; sync: fsync before the rename, so that after a crash the name holds the whole object or the old one
   (cache objects and metadata; the chunks a local array write stores are not synced: a torn one fails its decode loudly) */
static int write_file(const char *path, const void *b, size_t n, int sync)
{
    char d[4096], t[4200];
    snprintf(d, sizeof d, "%s", path);
    char *s = strrchr(d, '/');
    if (s) *s = 0;
    if (s && mkdirs(d)) return -1;
    snprintf(t, sizeof t, "%s.tmp%d.%lx", path, (int)getpid(), (unsigned long)pthread_self());
    FILE *f = fopen(t, "wb");
    if (!f) return -1;
    int ok = fwrite(b, 1, n, f) == n;
    if (sync) ok = ok && !fflush(f) && !fsync(fileno(f));
    ok &= !fclose(f);
    if (!ok || rename(t, path)) { unlink(t); return -1; }
    return 0;
}

/* ---------- disk object cache (https only): <cache>/<url without scheme>; an object the server said is absent (404): <that>.absent,
   empty, trusted for ZARR_ABSENT_TTL after it was written (its mtime: never touched on use), then asked for again (a store still being
   filled, or corrected, shows the chunk within a day; one 404 request a day for each absent chunk read is the cost). Every object is written via a synced temporary file, so an empty file at an object's own name is a torn write or a cache from
   before the marker (then an empty file meant absent, and a 403 or an empty 200 body could make one): it is fetched again. ---------- */

#define DC_COUNTER ".ultra-cache-bytes"   /* <cache>/: the directory's byte count, shared by every process under flock */

typedef struct { char *p; int64_t n; struct timespec t; } cfile;
static _Thread_local cfile *walk_v;
static _Thread_local size_t walk_n, walk_cap;
static _Thread_local int64_t walk_sum;

static int walk_cb(const char *p, const struct stat *s, int type, struct FTW *f)
{
    if (type != FTW_F || (f->level == 1 && !strcmp(p + f->base, DC_COUNTER))) return 0;
    walk_sum += s->st_size;
    if (walk_n == walk_cap) {
        walk_cap = walk_cap ? 2 * walk_cap : 1024;
        walk_v = realloc(walk_v, walk_cap * sizeof *walk_v);
    }
    walk_v[walk_n++] = (cfile){strdup(p), s->st_size, s->st_mtim};
    return 0;
}

static int64_t walk(const char *dir)
{
    walk_sum = 0;
    walk_n = 0;
    nftw(dir, walk_cb, 16, FTW_PHYS);
    return walk_sum;
}

static void walk_free(void)
{
    for (size_t i = 0; i < walk_n; i++) free(walk_v[i].p);
    free(walk_v);
    walk_v = nullptr;
    walk_n = walk_cap = 0;
}

static int by_time(const void *a, const void *b)
{
    const struct timespec *x = &((const cfile *)a)->t, *y = &((const cfile *)b)->t;
    double d = (double)(x->tv_sec - y->tv_sec) + 1e-9 * (double)(x->tv_nsec - y->tv_nsec);
    return (d > 0) - (d < 0);
}

static const char *noscheme(const char *u) { const char *s = strstr(u, "://"); return s ? s + 3 : u; }

/* One byte budget per cache directory: every array opened with the directory counts its objects against it and eviction (oldest first,
   to 90 %) walks the whole directory; each open sets the directory's cap. Per array, a cap derived from the free space at each open
   (data.c ct_open, half of it) granted each array half of what the ones before it left, and a few arrays together filled the disk (A/B
   pods 2026-12-04: a 20 GB container disk full at step 1000, the checkpoint write failed). The count lives in <dir>/.ultra-cache-bytes,
   read and added to under flock by every process writing to the directory (a count per process let N processes fill N caps); a process
   resets it from a walk when it first opens the directory, and the evicting walk sets it. Without that file (a read-only directory) the
   count is the process's own. */
typedef struct dcache { char *dir; int64_t cap, bytes; int fd; pthread_mutex_t mu; } dcache;   /* cap, bytes: under mu */
enum { NDC = 64 };
static dcache DC[NDC];
static int ndc;
static pthread_mutex_t dc_mu = PTHREAD_MUTEX_INITIALIZER;

static void dc_open(dcache *d, const char *dir)
{
    char p[4200];
    d->dir = strdup(dir);
    mkdirs(dir);
    snprintf(p, sizeof p, "%s/" DC_COUNTER, dir);
    d->fd = open(p, O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (d->fd >= 0) flock(d->fd, LOCK_EX);
    d->bytes = walk(dir);
    walk_free();
    if (d->fd >= 0) pwrite(d->fd, &d->bytes, 8, 0), flock(d->fd, LOCK_UN);
    pthread_mutex_init(&d->mu, nullptr);
}

/* n bytes more written to the directory; evicts when the count passes the cap */
static void dc_add(dcache *d, int64_t n)
{
    pthread_mutex_lock(&d->mu);
    const int sh = d->fd >= 0 && !flock(d->fd, LOCK_EX);
    int64_t b = d->bytes;
    if (sh && pread(d->fd, &b, 8, 0) != 8) b = INT64_MAX;   /* unreadable count: walk */
    b = b > INT64_MAX - n ? INT64_MAX : b + n;
    if (b > d->cap) {
        b = walk(d->dir);
        qsort(walk_v, walk_n, sizeof *walk_v, by_time);
        for (size_t i = 0; i < walk_n && b > d->cap / 10 * 9; i++)
            if (!unlink(walk_v[i].p)) b -= walk_v[i].n;
        walk_free();
    }
    d->bytes = b;
    if (sh) pwrite(d->fd, &b, 8, 0), flock(d->fd, LOCK_UN);
    pthread_mutex_unlock(&d->mu);
}

static dcache *dc_get(const char *dir, int64_t cap)
{
    pthread_mutex_lock(&dc_mu);
    dcache *d = nullptr;
    for (int i = 0; i < ndc && !d; i++)
        if (!strcmp(DC[i].dir, dir)) d = &DC[i];
    if (!d && ndc < NDC) dc_open(d = &DC[ndc++], dir);
    else if (!d) fprintf(stderr, "zarr: more than %d disk cache directories in one process: %s is not used as a cache\n", NDC, dir);
    if (d) pthread_mutex_lock(&d->mu), d->cap = cap, pthread_mutex_unlock(&d->mu);
    pthread_mutex_unlock(&dc_mu);
    return d;
}

/* -2 from a local read under the array: absent if the array's metadata file is still there; if it has gone (a dropped NAS or /vesuvius
   mount turns every chunk into ENOENT after the open) an error, not a volume of fill */
static int64_t local_absent(const zarr *z)
{
    if (!z->meta || !access(z->meta, F_OK)) return -2;
    fprintf(stderr, "zarr: %s: a chunk is missing and so is the array's metadata %s (mount gone?)\n", z->url, z->meta);
    return -1;
}

enum { ZARR_ABSENT_TTL = 24 * 3600 };   /* seconds */
static int64_t obj_get(zarr *z, const char *key, uint8_t **out)
{
    if (!z->cache) {
        const int64_t n = http_get(key, out);
        return n == -2 && z->local ? local_absent(z) : n;
    }
    char p[4096], a[4112];
    snprintf(p, sizeof p, "%s/%s", z->cache, noscheme(key));
    snprintf(a, sizeof a, "%s.absent", p);
    int64_t n = http_get(p, out);
    if (n > 0) {
        utimensat(AT_FDCWD, p, nullptr, 0);
        return n;
    }
    const int empty = n == 0;
    if (empty) free(*out), *out = nullptr;
    else if (n == -2) {   /* a marker younger than the TTL: absent (not touched: its mtime is its age; at 0 bytes the LRU does not need it) */
        struct stat st;
        if (!stat(a, &st) && (double)(time(nullptr) - st.st_mtim.tv_sec) < ZARR_ABSENT_TTL) return -2;
    }
    n = http_get(key, out);
    if (n == -1) return -1;
    if (write_file(n == -2 ? a : p, *out, n < 0 ? 0 : (size_t)n, 1)) return n;
    if (n == -2 && empty) unlink(p);
    if (n >= 0) unlink(a);   /* an expired marker of an object that came since */
    if (z->dc) dc_add(z->dc, n < 0 ? 0 : n);
    return n;
}

/* ---------- RAM cache: decoded chunks (kind 0) and whole https shards (kind 1), LRU, byte cap ---------- */

typedef struct ent {
    struct ent *hnext, *prev, *next;
    uint64_t id;
    int64_t c[3], len;
    int kind, ref, ready;
    int orphan;     /* dropped (cdrop) while a reader held it or was loading it: out of the table and the LRU, freed at the last cput */
    uint8_t *buf;   /* nullptr: absent (fill) */
} ent;

enum { NB = 1 << 16 };
static struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    ent *b[NB], *head, *tail;
    int64_t bytes, cap;
} C = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, .cap = (int64_t)2 << 30};

void zarr_cache_cap(int64_t bytes) { C.cap = bytes; }
void zarr_partial(zarr *z, int on) { z->partial = on; }

static unsigned hash(uint64_t id, int kind, const int64_t c[3])
{
    uint64_t h = id * 0x9e3779b97f4a7c15ull ^ (uint64_t)c[0] * 0xbf58476d1ce4e5b9ull ^ (uint64_t)c[1] * 0x94d049bb133111ebull ^
                 (uint64_t)c[2] * 0xd6e8feb86659fd93ull ^ (uint64_t)kind;
    return (unsigned)((h ^ h >> 31) & (NB - 1));
}

static void lru_out(ent *e)
{
    if (e->prev) e->prev->next = e->next; else C.head = e->next;
    if (e->next) e->next->prev = e->prev; else C.tail = e->prev;
    e->prev = e->next = nullptr;
}

static void lru_in(ent *e)
{
    e->next = C.head;
    if (C.head) C.head->prev = e; else C.tail = e;
    C.head = e;
}

static void unlink_ent(ent *e)
{
    ent **p = &C.b[hash(e->id, e->kind, e->c)];
    while (*p != e) p = &(*p)->hnext;
    *p = e->hnext;
    lru_out(e);
    if (e->ready) C.bytes -= e->len + 64;
}

static void evict(void)
{
    for (ent *e = C.tail, *p; e && C.bytes > C.cap; e = p) {
        p = e->prev;
        if (e->ref || !e->ready) continue;
        unlink_ent(e);
        free(e->buf);
        free(e);
    }
}

static int64_t load(zarr *z, int kind, const int64_t c[3], uint8_t **out);

static ent *cget(zarr *z, int kind, const int64_t c[3])
{
    unsigned h = hash(z->id, kind, c);
    pthread_mutex_lock(&C.mu);
    ent *e;
    for (;;) {
        for (e = C.b[h]; e && !(e->id == z->id && e->kind == kind && !memcmp(e->c, c, sizeof e->c)); e = e->hnext) {}
        if (!e) break;
        if (!e->ready) { pthread_cond_wait(&C.cv, &C.mu); continue; }
        e->ref++;
        lru_out(e);
        lru_in(e);
        pthread_mutex_unlock(&C.mu);
        return e;
    }
    e = calloc(1, sizeof *e);
    *e = (ent){.hnext = C.b[h], .id = z->id, .c = {c[0], c[1], c[2]}, .kind = kind, .ref = 1};
    C.b[h] = e;
    lru_in(e);
    pthread_mutex_unlock(&C.mu);
    uint8_t *buf = nullptr;
    int64_t n = load(z, kind, c, &buf);
    pthread_mutex_lock(&C.mu);
    if (n == -1) {
        if (!e->orphan) unlink_ent(e);
        free(e);
        e = nullptr;
    } else {
        e->buf = n >= 0 ? buf : nullptr;
        e->len = n >= 0 ? n : 0;
        e->ready = 1;
        if (!e->orphan) C.bytes += e->len + 64, evict();
    }
    pthread_cond_broadcast(&C.cv);
    pthread_mutex_unlock(&C.mu);
    return e;
}

static void cput(ent *e)
{
    pthread_mutex_lock(&C.mu);
    if (!--e->ref && e->orphan) free(e->buf), free(e);
    evict();
    pthread_mutex_unlock(&C.mu);
}

/* c nullptr: every entry of the array. An entry a reader holds (or is still loading) cannot be freed: it leaves the table and the LRU now
   (no later read finds the old bytes, a waiter loads again) and is freed by its last cput */
static void cdrop(uint64_t id, const int64_t *c)
{
    pthread_mutex_lock(&C.mu);
    for (ent *e = c ? C.b[hash(id, 0, c)] : C.head, *n; e; e = n) {
        n = c ? e->hnext : e->next;
        if (e->id != id || (c && (e->kind || memcmp(e->c, c, sizeof e->c)))) continue;
        unlink_ent(e);   /* (a loading entry is not ready: its bytes were never counted, and its loader sees orphan) */
        if (e->ref) e->orphan = 1;
        else free(e->buf), free(e);
    }
    pthread_cond_broadcast(&C.cv);
    pthread_mutex_unlock(&C.mu);
}

/* ---------- chunks ---------- */

static void okey(const zarr *z, const int64_t c[3], char *b, size_t n)   /* the object holding chunk / shard c */
{
    char s = z->sep;
    long long a = c[0], b2 = c[1], c2 = c[2];
    if (z->r2 && z->v3) snprintf(b, n, "%s/c%c%lld%c%lld", z->url, s, b2, s, c2);
    else if (z->r2) snprintf(b, n, "%s/%lld%c%lld", z->url, b2, s, c2);
    else if (z->v3) snprintf(b, n, "%s/c%c%lld%c%lld%c%lld", z->url, s, a, s, b2, s, c2);
    else snprintf(b, n, "%s/%lld%c%lld%c%lld", z->url, a, s, b2, s, c2);
}

static uint32_t crc_t[256];
static pthread_once_t t_once = PTHREAD_ONCE_INIT;
static void t_init(void)
{
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) c = c & 1 ? 0x82F63B78u ^ c >> 1 : c >> 1;
        crc_t[i] = c;
    }
}

static uint32_t crc32c(const uint8_t *b, size_t n)
{
    pthread_once(&t_once, t_init);
    uint32_t c = UINT32_MAX;
    while (n--) c = crc_t[(c ^ *b++) & 255] ^ c >> 8;
    return ~c;
}

/* encoded bytes of storage chunk c: length, -2 absent, -1 error */
static int64_t enc_get(zarr *z, const int64_t c[3], uint8_t **out)
{
    char k[4096];
    if (!z->sharded) {
        okey(z, c, k, sizeof k);
        return obj_get(z, k, out);
    }
    int64_t s[3], g[3];
    for (int d = 0; d < 3; d++) g[d] = z->shard[d] / z->chunk[d], s[d] = c[d] / g[d];
    int64_t nc = g[0] * g[1] * g[2], i = (c[0] % g[0] * g[1] + c[1] % g[1]) * g[2] + c[2] % g[2];
    size_t il = (size_t)nc * 16 + 4;   /* nc <= 2^24 (zarr_open) */
    uint8_t *ix = malloc(il), *sh = nullptr;
    if (!ix) return bad("out of memory", z->url);
    int64_t size = 0, r = -1;
    int fd = -1;
    ent *e = nullptr;
    okey(z, s, k, sizeof k);
    if (z->local) {
        struct stat st;
        if ((fd = open(k, O_RDONLY)) < 0) { free(ix); return errno == ENOENT || errno == ENOTDIR ? local_absent(z) : bad("cannot open shard", k); }
        if (fstat(fd, &st) || (size = st.st_size) < (int64_t)il || pread(fd, ix, il, size - (int64_t)il) != (ssize_t)il) goto out;
    } else {
        if (!(e = cget(z, 1, s))) goto out;
        if (!e->buf) { r = -2; goto out; }
        sh = e->buf;
        if ((size = e->len) < (int64_t)il) goto out;
        memcpy(ix, sh + size - il, il);
    }
    uint32_t want;
    memcpy(&want, ix + il - 4, 4);
    if (crc32c(ix, il - 4) != want) goto out;
    uint64_t off, len;
    memcpy(&off, ix + i * 16, 8);
    memcpy(&len, ix + i * 16 + 8, 8);
    if (off == UINT64_MAX && len == UINT64_MAX) { r = -2; goto out; }
    if (off > (uint64_t)size - il || len > (uint64_t)size - il - off || !(*out = malloc(len + 1))) goto out;
    if (sh) memcpy(*out, sh + off, len);
    else if (pread(fd, *out, len, (off_t)off) != (ssize_t)len) { free(*out); *out = nullptr; goto out; }
    r = (int64_t)len;
out:
    if (r == -1) bad("bad shard", k);
    if (fd >= 0) close(fd);
    if (e) cput(e);
    free(ix);
    return r;
}

static int64_t load(zarr *z, int kind, const int64_t c[3], uint8_t **out)
{
    if (kind) {
        char k[4096];
        okey(z, c, k, sizeof k);
        return obj_get(z, k, out);
    }
    uint8_t *e;
    int64_t n = enc_get(z, c, &e);
    if (n < 0) return n;
    size_t cv = (size_t)z->chunk[0] * z->chunk[1] * z->chunk[2];
    if (z->codec == RAW && (size_t)n == cv) {
        *out = e;
        return n;
    }
    uint8_t *d = malloc(cv);
    if (!d) { free(e); return bad("out of memory", z->url); }
    int ok = 0;
    switch (z->codec) {
    case BLOSC: ok = blosc_decompress_ctx(e, d, cv, 1) == (int)cv; break;
    case ZSTD: ok = ZSTD_decompress(d, cv, e, (size_t)n) == cv; break;
    case VOLCOMP: ok = cv == VOLCOMP_CHUNK_VOXELS && volcomp_decode(e, (size_t)n, d, cv) == VOLCOMP_OK; break;
    }
    free(e);
    if (!ok) {
        free(d);
        return bad("cannot decode a chunk", z->url);
    }
    *out = d;
    return (int64_t)cv;
}

/* ---------- open ---------- */

static json *get_json(const char *url)
{
    uint8_t *b;
    int64_t n = http_get(url, &b);
    if (n < 0) return nullptr;
    json *j = json_parse((char *)b, (size_t)n);
    free(b);
    return j;
}

/* metadata bounds: what the readers' arithmetic holds (a chunk's voxels in an int for blosc, a shard index of at most 2^24 chunks) */
enum : int64_t { MAX_SHAPE = (int64_t)1 << 40, MAX_CHUNK = 1 << 20, MAX_CHUNK_VOX = 1 << 30, MAX_SHARD_CHUNKS = 1 << 24 };

static int dims(const json *a, int64_t *o, int64_t max)   /* 3 integers in [1, max], or 2 as (1, y, x); 0 ok */
{
    if (!a || (a->n != 3 && a->n != 2)) return 1;
    const int k = a->n == 2;
    for (int d = 0; d < 3; d++) {
        const double v = d < k ? 1 : json_num(json_at(a, (size_t)(d - k)), 0);
        if (!(v >= 1 && v <= (double)max) || v != floor(v)) return 1;
        o[d] = (int64_t)v;
    }
    return 0;
}

static int fill_u8(const json *v, uint8_t *o)   /* a u8 fill value (absent or not a number: 0); 0 ok */
{
    const double f = json_num(v, 0);
    if (!(f >= 0 && f <= 255) || f != floor(f)) return 1;
    *o = (uint8_t)f;
    return 0;
}

static int chain(zarr *z, const json *cs)
{
    for (size_t i = 0; cs && i < cs->n; i++) {
        const json *c = json_at(cs, i), *cf = json_get(c, "configuration");
        const char *nm = json_str(json_get(c, "name"), "");
        if (!strcmp(nm, "bytes")) continue;
        if (!strcmp(nm, "blosc")) z->codec = BLOSC;
        else if (!strcmp(nm, "zstd")) z->codec = ZSTD;
        else if (!strcmp(nm, "volcomp")) z->codec = VOLCOMP, z->q = (float)json_num(json_get(cf, "q"), 0);
        else if (!strcmp(nm, "sharding_indexed") && !z->sharded && cs->n == 1) {
            const json *ic = json_get(cf, "index_codecs");
            int64_t ch[3];
            if (dims(json_get(cf, "chunk_shape"), ch, MAX_CHUNK) || strcmp(json_str(json_get(cf, "index_location"), "end"), "end") || !ic || ic->n != 2 ||
                strcmp(json_str(json_get(json_at(ic, 0), "name"), ""), "bytes") || strcmp(json_str(json_get(json_at(ic, 1), "name"), ""), "crc32c"))
                return -1;
            z->sharded = 1;
            for (int d = 0; d < 3; d++) {
                z->chunk[d] = (int)ch[d];
                if (z->shard[d] % z->chunk[d]) return -1;
            }
            if (chain(z, json_get(cf, "codecs"))) return -1;
        } else return -1;
    }
    return 0;
}

/* "<x>um" in the parent group's name times this level's multiscales scale relative to the first level's
   (the volcomp mirror and the published volumes store relative scales, some local copies micrometres) */
static double group_um(const char *url)
{
    char p[4096];
    snprintf(p, sizeof p, "%s", url);
    char *s = strrchr(p, '/'), *g, *u;
    if (!s) return 0;
    *s = 0;
    g = strrchr(p, '/');
    double um = 0, s0 = 0, sl = 0;
    for (u = strstr(g ? g : p, "um"); u && !um; u = strstr(u + 2, "um")) {
        char *b = u;
        while (b > p && ((b[-1] >= '0' && b[-1] <= '9') || b[-1] == '.')) b--;
        if (b < u) um = strtod(b, nullptr);
    }
    json *a = um ? zarr_attrs(p) : nullptr;
    const json *ds = json_path(a, "ome.multiscales.0.datasets");
    if (!ds) ds = json_path(a, "multiscales.0.datasets");
    /* s0: the level-0 scale. A store need not list level 0 (the ufsm v2 mirrors start at path "1", with scales in um), so it is taken from
       the first dataset with a numeric path k as its scale / 2^k (the pyramid halves per level), and from path "0" itself when listed */
    for (size_t i = 0; ds && i < ds->n; i++) {
        const double v = json_num(json_path(json_at(ds, i), "coordinateTransformations.0.scale.0"), 0);
        const char *path = json_str(json_get(json_at(ds, i), "path"), "");
        char *e;
        const long k = strtol(path, &e, 10);
        if (e != path && !*e && k >= 0 && k < 31 && v > 0 && (!s0 || k == 0)) s0 = v / (double)(1L << k);
        if (!strcmp(path, s + 1)) sl = v;
    }
    json_free(a);
    return s0 > 0 ? um * sl / s0 : 0;
}

zarr *zarr_open(const char *url, const char *cache_dir, int64_t cache_bytes)
{
    static _Atomic uint64_t ids = 1;
    char p[4096];
    zarr *z = calloc(1, sizeof *z);
    z->url = strdup(url);
    for (size_t n = strlen(z->url); n > 1 && z->url[n - 1] == '/';) z->url[--n] = 0;
    z->local = !strstr(z->url, "://");
    z->id = atomic_fetch_add(&ids, 1);
    pthread_mutex_init(&z->mu, nullptr);
    snprintf(p, sizeof p, "%s/zarr.json", z->url);
    json *j = get_json(p);
    int64_t sh[3], ch[3];
    if (j) {
        z->v3 = 1;
        const json *ke = json_get(j, "chunk_key_encoding");
        z->sep = *json_str(json_path(ke, "configuration.separator"), "/");
        if (strcmp(json_str(json_get(j, "node_type"), ""), "array") || strcmp(json_str(json_get(j, "data_type"), ""), "uint8") ||
            strcmp(json_str(json_path(j, "chunk_grid.name"), ""), "regular") || strcmp(json_str(json_get(ke, "name"), ""), "default") ||
            dims(json_get(j, "shape"), sh, MAX_SHAPE) || dims(json_path(j, "chunk_grid.configuration.chunk_shape"), ch, MAX_CHUNK))
            goto fail;
        z->r2 = json_get(j, "shape")->n == 2;
        for (int d = 0; d < 3; d++) z->shape[d] = sh[d], z->shard[d] = z->chunk[d] = (int)ch[d];
        if (chain(z, json_get(j, "codecs"))) goto fail;
        z->um = json_num(json_path(j, "attributes.voxel_size_um"), 0);
        if (fill_u8(json_get(j, "fill_value"), &z->fill)) goto fail;
    } else {
        snprintf(p, sizeof p, "%s/.zarray", z->url);
        if (!(j = get_json(p))) goto fail;
        const char *dt = json_str(json_get(j, "dtype"), ""), *id = json_str(json_path(j, "compressor.id"), "");
        const json *f = json_get(j, "filters");
        z->sep = *json_str(json_get(j, "dimension_separator"), ".");
        if ((strcmp(dt, "|u1") && strcmp(dt, "<u1") && strcmp(dt, "u1")) || strcmp(json_str(json_get(j, "order"), "C"), "C") ||
            (f && f->n) || dims(json_get(j, "shape"), sh, MAX_SHAPE) || dims(json_get(j, "chunks"), ch, MAX_CHUNK))
            goto fail;
        z->r2 = json_get(j, "shape")->n == 2;
        for (int d = 0; d < 3; d++) z->shape[d] = sh[d], z->shard[d] = z->chunk[d] = (int)ch[d];
        const json *cp = json_get(j, "compressor");
        z->codec = !cp || cp->type == J_NULL ? RAW : !strcmp(id, "blosc") ? BLOSC : !strcmp(id, "zstd") ? ZSTD : -1;
        if (z->codec < 0) goto fail;
        if (fill_u8(json_get(j, "fill_value"), &z->fill)) goto fail;
        json_free(j);
        snprintf(p, sizeof p, "%s/.zattrs", z->url);
        j = get_json(p);
        z->um = json_num(json_get(j, "voxel_size_um"), 0);
    }
    json_free(j);
    j = nullptr;
    if ((int64_t)z->chunk[0] * z->chunk[1] * z->chunk[2] > MAX_CHUNK_VOX ||
        (int64_t)(z->shard[0] / z->chunk[0]) * (z->shard[1] / z->chunk[1]) * (z->shard[2] / z->chunk[2]) > MAX_SHARD_CHUNKS)
        goto fail;
    if (z->local) {   /* the metadata file a missing chunk checks for (local_absent) */
        snprintf(p, sizeof p, "%s/%s", z->url, z->v3 ? "zarr.json" : ".zarray");
        z->meta = strdup(p);
    }
    if (!z->um) z->um = group_um(z->url);
    int o = snprintf(z->desc, sizeof z->desc, "v%d ", z->v3 ? 3 : 2);
    if (z->sharded) o += snprintf(z->desc + o, sizeof z->desc - o, "shards %dx%dx%d / ", z->shard[0], z->shard[1], z->shard[2]);
    o += snprintf(z->desc + o, sizeof z->desc - o, "%s", codec_name[z->codec]);
    if (z->codec == VOLCOMP) snprintf(z->desc + o, sizeof z->desc - o, " q=%g", z->q);
    if (cache_dir && !z->local && cache_bytes > 0 && (z->dc = dc_get(cache_dir, cache_bytes))) z->cache = strdup(cache_dir);   /* a cap of 0: no disk cache (each write would evict everything) */
    return z;
fail:
    json_free(j);
    bad("not an openable 3-D u8 zarr array", url);
    zarr_close(z);
    return nullptr;
}

void zarr_close(zarr *z)
{
    if (!z) return;
    cdrop(z->id, nullptr);
    pthread_mutex_destroy(&z->mu);
    free(z->url);
    free(z->cache);
    free(z->meta);
    free(z);
}

const int64_t *zarr_shape(const zarr *z) { return z->shape; }
const int *zarr_chunks(const zarr *z) { return z->chunk; }
double zarr_voxel_um(const zarr *z) { return z->um; }
const char *zarr_codec(const zarr *z) { return z->desc; }

/* ---------- box read / write ---------- */

typedef struct {
    zarr *z;
    int64_t lo[3], n[3], c0[3], nc[3];
    uint8_t *buf;
    int wr;
    _Atomic int64_t next;
    _Atomic int fail;
} box;

static int store(zarr *z, const int64_t c[3], const uint8_t *t, size_t cv)
{
    char k[4096];
    okey(z, c, k, sizeof k);
    size_t i = 0;
    while (i < cv && t[i] == z->fill) i++;
    if (i == cv) return unlink(k) && errno != ENOENT ? -1 : 0;
    if (z->codec == RAW) return write_file(k, t, cv, 0);
    uint8_t *e = malloc(cv + BLOSC_MAX_OVERHEAD);
    if (!e) return -1;
    int n = blosc_compress_ctx(ZCLEVEL, BLOSC_SHUFFLE, 1, cv, t, e, cv + BLOSC_MAX_OVERHEAD, "zstd", 0, 1);
    int r = n > 0 ? write_file(k, e, (size_t)n, 0) : -1;
    free(e);
    return r;
}

/* rows z0..z1, y0..y1 (chunk coordinates) of a volcomp chunk into d: only the substreams that hold them are decoded (a lossy or
   coded chunk is 32 independent substreams of 16 blocks: 16 z x 32 y x 128 x each); other modes decode whole. 0 / -1 */
static_assert(VF_NSUB == 32 && VF_BLOCKS_PER_SUB == 16 && VF_BLOCKS_AXIS == 8, "volcomp substream geometry");
static int vc_rows(const uint8_t *e, size_t n, uint8_t *d, int64_t z0, int64_t z1, int64_t y0, int64_t y1)
{
    uint32_t mode;
    if (vll_chunk_mode(e, n, &mode) != VOLCOMP_OK) return -1;
    if (mode != VLL_MODE_LOSSY && mode != VLL_MODE_CODED) return volcomp_decode(e, n, d, VOLCOMP_CHUNK_VOXELS) == VOLCOMP_OK ? 0 : -1;
    vf_parsed p;
    vll_parsed lp;
    if (mode == VLL_MODE_LOSSY ? vf_parse(e, n, &p) != VOLCOMP_OK : vll_parse(e, n, &lp) != VOLCOMP_OK) return -1;
    for (uint32_t s = 0; s < VF_NSUB; s++) {
        const int64_t sz = 16 * (s >> 2), sy = 32 * (s & 3);
        if (sz >= z1 || sz + 16 <= z0 || sy >= y1 || sy + 32 <= y0) continue;
        if ((mode == VLL_MODE_LOSSY ? vf_decode_sub(&p, s, d, -1, nullptr) : vll_decode_sub(&lp, s, d, -1, nullptr)) != VOLCOMP_OK) return -1;
    }
    return 0;
}

static int chunk_io(box *b, int64_t i)
{
    zarr *z = b->z;
    int64_t c[3] = {b->c0[0] + i / (b->nc[1] * b->nc[2]), b->c0[1] + i / b->nc[2] % b->nc[1], b->c0[2] + i % b->nc[2]};
    int64_t o[3], a[3], e[3];
    int full = 1;
    for (int d = 0; d < 3; d++) {
        o[d] = c[d] * z->chunk[d];
        int64_t ce = o[d] + z->chunk[d] < z->shape[d] ? o[d] + z->chunk[d] : z->shape[d];
        a[d] = o[d] > b->lo[d] ? o[d] : b->lo[d];
        e[d] = ce < b->lo[d] + b->n[d] ? ce : b->lo[d] + b->n[d];
        full &= a[d] == o[d] && e[d] == ce;
    }
    const size_t cv = (size_t)z->chunk[0] * z->chunk[1] * z->chunk[2], w = (size_t)(e[2] - a[2]);
    uint8_t *t = nullptr;
    ent *en = nullptr;
    if (!b->wr && !full && z->partial && z->codec == VOLCOMP && cv == VOLCOMP_CHUNK_VOXELS) {   /* zarr_partial: past the cache */
        uint8_t *enc = nullptr;
        const int64_t n = enc_get(z, c, &enc);
        if (n == -1) return -1;
        if (n >= 0) {
            if (!(t = malloc(cv))) { free(enc); return bad("out of memory", z->url); }
            const int r = vc_rows(enc, (size_t)n, t, a[0] - o[0], e[0] - o[0], a[1] - o[1], e[1] - o[1]);
            free(enc);
            if (r) { free(t); return bad("cannot decode a chunk", z->url); }
        }
        for (int64_t zz = a[0]; zz < e[0]; zz++)
            for (int64_t yy = a[1]; yy < e[1]; yy++) {
                uint8_t *bp = b->buf + ((zz - b->lo[0]) * b->n[1] + yy - b->lo[1]) * b->n[2] + a[2] - b->lo[2];
                if (t) memcpy(bp, t + (size_t)(((zz - o[0]) * z->chunk[1] + yy - o[1]) * z->chunk[2] + a[2] - o[2]), w);
                else memset(bp, z->fill, w);
            }
        free(t);
        return 0;
    }
    /* a partial write reads the chunk, merges and stores it: under an flock of <array>/.ultra-wlock (other processes and other threads
       doing a partial write of the array wait; whole-chunk writes take no lock), read from the store, not from a RAM copy that another
       process's write has made stale. (One lock an array: a lock a chunk, an fcntl OFD byte range, fails under microc's libc, whose fcntl
       passes the struct pointer for F_GETLK / F_SETLK / F_SETLKW only) */
    int lk = -1;
    if (b->wr && !full) {
        char lp[4200];
        snprintf(lp, sizeof lp, "%s/.ultra-wlock", z->url);
        if ((lk = open(lp, O_RDWR | O_CREAT | O_CLOEXEC, 0644)) < 0) return bad("cannot open the write lock", lp);
        int lr;
        while ((lr = flock(lk, LOCK_EX)) && errno == EINTR) {}
        if (lr) { close(lk); return bad("cannot lock the chunk for a partial write", lp); }
        cdrop(z->id, c);
    }
    if (!b->wr || !full) {
        if (!(en = cget(z, 0, c))) { if (lk >= 0) close(lk); return -1; }
        t = en->buf;
    }
    if (b->wr) {
        uint8_t *u = malloc(cv);
        if (u && t) memcpy(u, t, cv); else if (u) memset(u, z->fill, cv);
        if (en) cput(en);
        if (!(t = u)) { if (lk >= 0) close(lk); return bad("out of memory", z->url); }
    }
    for (int64_t zz = a[0]; zz < e[0]; zz++)
        for (int64_t yy = a[1]; yy < e[1]; yy++) {
            uint8_t *bp = b->buf + ((zz - b->lo[0]) * b->n[1] + yy - b->lo[1]) * b->n[2] + a[2] - b->lo[2];
            size_t co = (size_t)(((zz - o[0]) * z->chunk[1] + yy - o[1]) * z->chunk[2] + a[2] - o[2]);
            if (b->wr) memcpy(t + co, bp, w);
            else if (t) memcpy(bp, t + co, w);
            else memset(bp, z->fill, w);
        }
    if (!b->wr) {
        cput(en);
        return 0;
    }
    int r = store(z, c, t, cv);
    free(t);
    cdrop(z->id, c);
    if (lk >= 0) close(lk);   /* releases the lock */
    return r;
}

static void *box_main(void *a)
{
    box *b = a;
    for (int64_t i, n = b->nc[0] * b->nc[1] * b->nc[2]; !b->fail && (i = atomic_fetch_add(&b->next, 1)) < n;)
        if (chunk_io(b, i)) b->fail = 1;
    return nullptr;
}

static int box_io(zarr *z, const int64_t lo[3], const int64_t n[3], uint8_t *buf, int wr, int threads)
{
    box b = {.z = z, .buf = buf, .wr = wr};
    int out = 0;
    for (int d = 0; d < 3; d++) {
        b.lo[d] = lo[d];
        b.n[d] = n[d];
        if (n[d] < 1) return bad("empty box", z->url);
        int64_t a = lo[d] > 0 ? lo[d] : 0, e = lo[d] + n[d] < z->shape[d] ? lo[d] + n[d] : z->shape[d];
        if (wr && (a != lo[d] || e != lo[d] + n[d])) return bad("write outside the array", z->url);
        out |= a != lo[d] || e != lo[d] + n[d];
        if (e <= a) {
            memset(buf, z->fill, (size_t)n[0] * n[1] * n[2]);
            return 0;
        }
        b.c0[d] = a / z->chunk[d];
        b.nc[d] = (e - 1) / z->chunk[d] - b.c0[d] + 1;
    }
    if (out) memset(buf, z->fill, (size_t)n[0] * n[1] * n[2]);
    int64_t nch = b.nc[0] * b.nc[1] * b.nc[2];
    int nt = nch < threads ? (int)nch : threads;
    pthread_t th[16];
    int started = 1;
    while (started < nt && !pthread_create(&th[started], nullptr, box_main, &b)) started++;
    if (started < nt) b.fail = 1;
    else box_main(&b);
    for (int t = 1; t < started; t++) pthread_join(th[t], nullptr);
    if (started < nt) return bad("cannot create a thread", z->url);
    return b.fail ? -1 : 0;
}

static int nthreads(void)
{
    long n = ultra_threads();
    return n < 1 ? 1 : n > 16 ? 16 : (int)n;
}

int zarr_read(zarr *z, const int64_t lo[3], const int64_t n[3], uint8_t *dst) { return box_io(z, lo, n, dst, 0, nthreads()); }
int zarr_write(zarr *z, const int64_t lo[3], const int64_t n[3], const uint8_t *src)
{
    if (!z->local || z->sharded || z->codec > BLOSC) return bad("not writable", z->url);
    return box_io(z, lo, n, (uint8_t *)src, 1, nthreads());
}

/* ---------- create, attributes, pyramid ---------- */

static int put_text(const char *dir, const char *name, const char *text)
{
    char p[4096];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    return write_file(p, text, strlen(text), 1);
}

/* attrs object text with voxel_size_um added (malloc'd); nullptr if attrs is not an object */
static char *attr_text(double um, const char *attrs)
{
    json *j = attrs ? json_parse(attrs, strlen(attrs)) : nullptr;
    int obj = j && j->type == J_OBJ, empty = !j || !j->n;
    json_free(j);
    if (attrs && !obj) return nullptr;
    const char *in = attrs ? strchr(attrs, '{') + 1 : "}";
    char *t = malloc(strlen(in) + 64);
    if (um > 0) sprintf(t, "{\"voxel_size_um\": %.15g%s%s", um, empty ? "}" : ", ", empty ? "" : in);
    else sprintf(t, "{%s", in);
    return t;
}

zarr *zarr_create(const char *path, int v3, const int64_t s[3], const int c[3], int blosc, double um, const char *attrs)
{
    char *a = attr_text(um, attrs), *m = a ? malloc(strlen(a) + 2048) : nullptr;   /* the attributes and 2 KB of fixed text */
    const size_t mn = a ? strlen(a) + 2048 : 0;
    if (!a || !m || mkdirs(path)) {
        free(m);
        free(a);
        bad("cannot create", path);
        return nullptr;
    }
    int r;
    if (v3)
        snprintf(m, mn,
                 "{\"zarr_format\": 3, \"node_type\": \"array\", \"shape\": [%lld, %lld, %lld], \"data_type\": \"uint8\",\n"
                 " \"chunk_grid\": {\"name\": \"regular\", \"configuration\": {\"chunk_shape\": [%d, %d, %d]}},\n"
                 " \"chunk_key_encoding\": {\"name\": \"default\", \"configuration\": {\"separator\": \"/\"}}, \"fill_value\": 0,\n"
                 " \"codecs\": [{\"name\": \"bytes\"}%s], \"dimension_names\": [\"z\", \"y\", \"x\"], \"attributes\": %s}\n",
                 (long long)s[0], (long long)s[1], (long long)s[2], c[0], c[1], c[2],
                 blosc ? ", {\"name\": \"blosc\", \"configuration\": {\"cname\": \"zstd\", \"clevel\": " ZCLEVEL_S ", \"shuffle\": \"shuffle\", \"typesize\": 1, \"blocksize\": 0}}" : "",
                 a);
    else
        snprintf(m, mn,
                 "{\"chunks\": [%d, %d, %d], \"compressor\": %s, \"dimension_separator\": \"/\", \"dtype\": \"|u1\", \"fill_value\": 0,"
                 " \"filters\": null, \"order\": \"C\", \"shape\": [%lld, %lld, %lld], \"zarr_format\": 2}\n",
                 c[0], c[1], c[2], blosc ? "{\"blocksize\": 0, \"clevel\": " ZCLEVEL_S ", \"cname\": \"zstd\", \"id\": \"blosc\", \"shuffle\": 1}" : "null",
                 (long long)s[0], (long long)s[1], (long long)s[2]);
    r = put_text(path, v3 ? "zarr.json" : ".zarray", m);
    if (!r && !v3 && strcmp(a, "{}")) r = put_text(path, ".zattrs", a);
    free(a);
    free(m);
    return r ? (bad("cannot write metadata", path), nullptr) : zarr_open(path, nullptr, 0);
}

json *zarr_attrs(const char *url)
{
    char p[4096];
    int n = (int)strlen(url);
    while (n > 1 && url[n - 1] == '/') n--;
    snprintf(p, sizeof p, "%.*s/zarr.json", n, url);
    json *j = get_json(p);
    if (!j) {
        snprintf(p, sizeof p, "%.*s/.zattrs", n, url);
        return get_json(p);
    }
    json *a = nullptr;
    for (size_t i = 0; j->type == J_OBJ && i < j->n; i++)
        if (!strcmp(j->keys[i], "attributes")) a = j->items[i], j->items[i] = nullptr;
    json_free(j);
    return a;
}

int zarr_group_create(const char *path, int v3, const char *attrs)
{
    char *a = attr_text(0, attrs);
    int r = !a || mkdirs(path);
    if (!r && v3) {
        char *m = malloc(strlen(a) + 80);
        sprintf(m, "{\"zarr_format\": 3, \"node_type\": \"group\", \"attributes\": %s}\n", a);
        r = put_text(path, "zarr.json", m);
        free(m);
    } else if (!r) r = put_text(path, ".zgroup", "{\"zarr_format\": 2}\n") || (strcmp(a, "{}") && put_text(path, ".zattrs", a));
    free(a);
    return r ? bad("cannot create group", path) : 0;
}

typedef struct { zarr *s, *d; _Atomic int64_t next; _Atomic int fail; } pyr;

static int any_chunk(zarr *z, const int64_t lo[3], const int64_t n[3])
{
    int64_t c0[3], c1[3], c[3];
    char k[4096];
    for (int d = 0; d < 3; d++) c0[d] = lo[d] / z->chunk[d], c1[d] = (lo[d] + n[d] - 1) / z->chunk[d];
    for (c[0] = c0[0]; c[0] <= c1[0]; c[0]++)
        for (c[1] = c0[1]; c[1] <= c1[1]; c[1]++)
            for (c[2] = c0[2]; c[2] <= c1[2]; c[2]++) {
                okey(z, c, k, sizeof k);
                if (!access(k, F_OK)) return 1;
            }
    return 0;
}

static void *pyr_main(void *a)
{
    pyr *p = a;
    const int *ch = p->d->chunk;
    int64_t g[3], i;
    for (int d = 0; d < 3; d++) g[d] = (p->d->shape[d] + ch[d] - 1) / ch[d];
    size_t cv = (size_t)ch[0] * ch[1] * ch[2];
    uint8_t *in = malloc(8 * cv), *out = malloc(cv);
    while (!p->fail && (i = atomic_fetch_add(&p->next, 1)) < g[0] * g[1] * g[2]) {
        int64_t c[3] = {i / (g[1] * g[2]), i / g[2] % g[1], i % g[2]}, lo[3], n[3], sl[3], sn[3];
        for (int d = 0; d < 3; d++) {
            lo[d] = c[d] * ch[d];
            n[d] = lo[d] + ch[d] < p->d->shape[d] ? ch[d] : p->d->shape[d] - lo[d];
            sl[d] = 2 * lo[d];
            sn[d] = sl[d] + 2 * n[d] < p->s->shape[d] ? 2 * n[d] : p->s->shape[d] - sl[d];
        }
        if (!any_chunk(p->s, sl, sn)) {
            if (local_absent(p->s) == -1) { p->fail = 1; break; }
            continue;
        }
        if (box_io(p->s, sl, sn, in, 0, 1)) { p->fail = 1; break; }
        for (int64_t z = 0; z < n[0]; z++)
            for (int64_t y = 0; y < n[1]; y++)
                for (int64_t x = 0; x < n[2]; x++) {
                    unsigned s = 0, k = 0;
                    for (int64_t dz = 2 * z; dz < 2 * z + 2 && dz < sn[0]; dz++)
                        for (int64_t dy = 2 * y; dy < 2 * y + 2 && dy < sn[1]; dy++)
                            for (int64_t dx = 2 * x; dx < 2 * x + 2 && dx < sn[2]; dx++) s += in[(dz * sn[1] + dy) * sn[2] + dx], k++;
                    out[(z * n[1] + y) * n[2] + x] = (uint8_t)((s + k / 2) / k);
                }
        if (box_io(p->d, lo, n, out, 1, 1)) p->fail = 1;
    }
    free(in);
    free(out);
    return nullptr;
}

int zarr_pyramid(const char *g, int nl)
{
    char p[4096], m[4096];
    snprintf(p, sizeof p, "%s/0", g);
    zarr *s = zarr_open(p, nullptr, 0);
    if (!s || s->v3 || !s->local) { zarr_close(s); return bad("needs a local v2 level 0", g); }
    int o = snprintf(m, sizeof m, "{\"multiscales\": [{\"axes\": [{\"name\": \"z\", \"type\": \"space\"}, {\"name\": \"y\", \"type\": \"space\"}, "
                                  "{\"name\": \"x\", \"type\": \"space\"}],\n \"datasets\": [");
    for (int l = 0; l < nl; l++) {
        double f = (double)(1 << l);
        o += snprintf(m + o, sizeof m - o, "%s\n  {\"coordinateTransformations\": [{\"scale\": [%.1f, %.1f, %.1f], \"type\": \"scale\"}], \"path\": \"%d\"}",
                      l ? "," : "", f, f, f, l);
        if (!l) continue;
        int64_t sh[3] = {(s->shape[0] + 1) / 2, (s->shape[1] + 1) / 2, (s->shape[2] + 1) / 2};
        snprintf(p, sizeof p, "%s/%d", g, l);
        pyr y = {.s = s, .d = zarr_create(p, 0, sh, s->chunk, s->codec == BLOSC, s->um ? s->um * 2 : 0, nullptr)};
        if (!y.d) { zarr_close(s); return -1; }
        int nt = nthreads(), started = 0;
        pthread_t th[16];
        while (started < nt && !pthread_create(&th[started], nullptr, pyr_main, &y)) started++;
        if (started < nt) y.fail = 1, bad("cannot create a thread", p);
        for (int t = 0; t < started; t++) pthread_join(th[t], nullptr);
        zarr_close(s);
        s = y.d;
        if (y.fail) { zarr_close(s); return bad("pyramid level failed", p); }
    }
    zarr_close(s);
    snprintf(m + o, sizeof m - o, "],\n \"name\": \"/\", \"version\": \"0.4\"}]}\n");
    return put_text(g, ".zgroup", "{\"zarr_format\": 2}\n") || put_text(g, ".zattrs", m) ? bad("cannot write group metadata", g) : 0;
}

/* ---------- tests ---------- */

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

static uint64_t wsum(const uint8_t *b, size_t n)
{
    uint64_t s = 0;
    for (size_t i = 0; i < n; i++) s += (uint64_t)b[i] * (i % 251 + 1);
    return s;
}

static int rm_cb(const char *p, const struct stat *, int, struct FTW *) { return remove(p); }
static void rmtree(const char *d) { nftw(d, rm_cb, 16, FTW_DEPTH | FTW_PHYS); }

static void ref_box(const uint8_t *a, const int64_t s[3], const int64_t lo[3], const int64_t n[3], uint8_t *o, int wr)
{
    for (int64_t z = 0; z < n[0]; z++)
        for (int64_t y = 0; y < n[1]; y++)
            for (int64_t x = 0; x < n[2]; x++) {
                int64_t p[3] = {lo[0] + z, lo[1] + y, lo[2] + x}, i = (z * n[1] + y) * n[2] + x;
                int in = p[0] >= 0 && p[1] >= 0 && p[2] >= 0 && p[0] < s[0] && p[1] < s[1] && p[2] < s[2];
                uint8_t *v = (uint8_t *)a + (in ? (p[0] * s[1] + p[1]) * s[2] + p[2] : 0);
                if (wr) *v = o[i];
                else o[i] = in ? *v : 0;
            }
}

static int exists(const char *d, const char *k)
{
    char p[512];
    snprintf(p, sizeof p, "%s/%s", d, k);
    return !access(p, F_OK);
}

int test_zarr_rt(void)
{
    const int64_t S[3] = {37, 50, 61}, V = 37 * 50 * 61;
    const int CH[3] = {16, 20, 13};
    const int64_t wb[][2][3] = {{{10, 21, 14}, {20, 29, 47}}, {{25, 0, 0}, {12, 50, 61}}, {{12, 17, 29}, {5, 9, 11}}, {{32, 0, 0}, {5, 20, 13}}};
    const int64_t rb[][2][3] = {{{-5, -7, -3}, {50, 60, 70}}, {{3, 11, 29}, {17, 23, 31}}, {{36, 49, 60}, {1, 1, 1}}, {{40, 0, 0}, {3, 3, 3}}};
    uint8_t *ref = malloc(V), *buf = malloc(50 * 60 * 70), *want = malloc(50 * 60 * 70);
    char root[128], d[160];
    snprintf(root, sizeof root, "/tmp/ultra_zarr_rt_%d", (int)getpid());
    for (int v3 = 0; v3 < 2; v3++)
        for (int bl = 0; bl < 2; bl++) {
            snprintf(d, sizeof d, "%s/a%d%d", root, v3, bl);
            zarr *z = zarr_create(d, v3, S, CH, bl, 7.91, "{\"note\": \"x\", \"k\": [1, 2]}");
            CHECK(z);
            memset(ref, 0, V);
            for (int k = 0; k < 4; k++) {
                const int64_t *lo = wb[k][0], *n = wb[k][1];
                for (int64_t i = 0; i < n[0] * n[1] * n[2]; i++) buf[i] = k == 3 ? 0 : (uint8_t)((i * 2654435761u >> 13) + k);
                CHECK(!zarr_write(z, lo, n, buf));
                ref_box(ref, S, lo, n, buf, 1);
            }
            CHECK(!exists(d, v3 ? "c/0/0/0" : "0/0/0") && !exists(d, v3 ? "c/2/0/0" : "2/0/0") && exists(d, v3 ? "c/1/1/1" : "1/1/1"));
            for (int pass = 0; pass < 2; pass++) {
                if (pass) {
                    zarr_close(z);
                    z = zarr_open(d, nullptr, 0);
                }
                CHECK(z && zarr_voxel_um(z) == 7.91 && zarr_chunks(z)[2] == 13 && zarr_shape(z)[1] == 50);
                for (int k = 0; k < 4; k++) {
                    const int64_t *lo = rb[k][0], *n = rb[k][1];
                    memset(buf, 77, (size_t)(n[0] * n[1] * n[2]));
                    CHECK(!zarr_read(z, lo, n, buf));
                    ref_box(ref, S, lo, n, want, 0);
                    CHECK(!memcmp(buf, want, (size_t)(n[0] * n[1] * n[2])));
                }
            }
            zarr_close(z);
            json *a = zarr_attrs(d);
            CHECK(!strcmp(json_str(json_get(a, "note"), ""), "x") && json_num(json_path(a, "k.1"), 0) == 2 &&
                  json_num(json_get(a, "voxel_size_um"), 0) == 7.91);
            json_free(a);
        }
    /* zstd chunks written by hand (zarr_create does not write zstd) */
    for (int v3 = 0; v3 < 2; v3++) {
        snprintf(d, sizeof d, "%s/zs%d", root, v3);
        mkdirs(d);
        CHECK(!put_text(d, v3 ? "zarr.json" : ".zarray",
                        v3 ? "{\"zarr_format\": 3, \"node_type\": \"array\", \"shape\": [20, 21, 22], \"data_type\": \"uint8\", \"chunk_grid\": {\"name\": "
                             "\"regular\", \"configuration\": {\"chunk_shape\": [8, 8, 8]}}, \"chunk_key_encoding\": {\"name\": \"default\"}, "
                             "\"fill_value\": 0, \"codecs\": [{\"name\": \"bytes\"}, {\"name\": \"zstd\", \"configuration\": {\"level\": 3}}]}"
                           : "{\"zarr_format\": 2, \"shape\": [20, 21, 22], \"chunks\": [8, 8, 8], \"dtype\": \"|u1\", \"compressor\": {\"id\": "
                             "\"zstd\", \"level\": 3}, \"fill_value\": 0, \"order\": \"C\", \"filters\": null}"));
        uint8_t c[512], e[1024];
        for (int i = 0; i < 512; i++) c[i] = (uint8_t)(i * 7 + 1);
        size_t en = ZSTD_compress(e, sizeof e, c, 512, 3);
        char p[256];
        snprintf(p, sizeof p, v3 ? "%s/c/1/1/2" : "%s/1.1.2", d);
        CHECK(!write_file(p, e, en, 0));
        zarr *z = zarr_open(d, nullptr, 0);
        CHECK(z && !zarr_read(z, (int64_t[]){6, 6, 14}, (int64_t[]){4, 4, 4}, buf));
        for (int i = 0; i < 64; i++) {
            int zz = 6 + i / 16, yy = 6 + i / 4 % 4, xx = 14 + i % 4;
            int in = zz >= 8 && yy >= 8 && xx >= 16;
            CHECK(buf[i] == (in ? c[((zz - 8) * 8 + yy - 8) * 8 + xx - 16] : 0));
        }
        zarr_close(z);
    }
    rmtree(root);
    free(ref);
    free(buf);
    free(want);
    return 0;
}
ULTRA_TEST(zarr_rt);

/* a write while a reader holds the chunk's decoded copy (rev-io 17): the copy leaves the cache with the write, a later read gets the new
   bytes, and the held copy stays valid until it is put back */
int test_zarr_heldwrite(void)
{
    char root[96];
    snprintf(root, sizeof root, "/tmp/ultra_zheld_%d", (int)getpid());
    zarr *z = zarr_create(root, 0, (const int64_t[3]){32, 32, 32}, (const int[3]){32, 32, 32}, 1, 9, nullptr);
    if (!z) return 1;
    enum { V = 32 * 32 * 32 };
    uint8_t *a = malloc(V), *got = malloc(V);
    const int64_t lo[3] = {0, 0, 0}, n[3] = {32, 32, 32}, c[3] = {0, 0, 0};
    memset(a, 1, V);
    int bad = zarr_write(z, lo, n, a);
    ent *e = cget(z, 0, c);   /* a reader's copy: ones */
    bad |= !e || !e->buf || e->buf[0] != 1;
    memset(a, 2, V);
    bad |= zarr_write(z, lo, n, a);
    bad |= zarr_read(z, lo, n, got) || memcmp(got, a, V);
    const int held_ok = e && e->buf && e->buf[V - 1] == 1;
    if (e) cput(e);
    bad |= zarr_read(z, lo, n, got) || memcmp(got, a, V) || !held_ok;
    printf("  zarr: a write while a reader holds the chunk: later reads %s, the held copy %s\n", bad ? "STALE or wrong" : "new", held_ok ? "intact" : "BROKEN");
    zarr_close(z);
    rmtree(root);
    free(a), free(got);
    return bad;
}
ULTRA_TEST(zarr_heldwrite);

/* two processes writing different rows of the same chunks (rev-io 18): each row a partial read-modify-write of its chunk; no row is lost */
#include <sys/wait.h>
int test_zarr_rmw2(void)
{
    char root[96];
    snprintf(root, sizeof root, "/tmp/ultra_zrmw_%d", (int)getpid());
    enum { NCH = 8, S = 64 };
    zarr *z = zarr_create(root, 0, (const int64_t[3]){S, S, NCH * S}, (const int[3]){S, S, S}, 1, 9, nullptr);
    if (!z) return 1;
    zarr_close(z);
    pid_t pid[2];
    for (int k = 0; k < 2; k++) {
        if ((pid[k] = fork()) == 0) {
            zarr *w = zarr_open(root, nullptr, 0);
            uint8_t row[NCH * S];
            memset(row, 1 + k, sizeof row);
            int r = !w;
            for (int y = k; y < S && !r; y += 2)   /* rows y of every z plane... one row of every chunk at a time */
                for (int zz = 0; zz < 4 && !r; zz++) r = zarr_write(w, (const int64_t[3]){zz, y, 0}, (const int64_t[3]){1, 1, NCH * S}, row);
            if (w) zarr_close(w);
            _exit(r);
        }
    }
    int bad = 0;
    for (int k = 0; k < 2; k++) {
        int st = 0;
        bad |= pid[k] < 0 || waitpid(pid[k], &st, 0) != pid[k] || !WIFEXITED(st) || WEXITSTATUS(st);
    }
    zarr *r = zarr_open(root, nullptr, 0);
    uint8_t *got = malloc((size_t)4 * S * NCH * S);
    bad |= !r || zarr_read(r, (const int64_t[3]){0, 0, 0}, (const int64_t[3]){4, S, NCH * S}, got);
    long lost = 0;
    for (int zz = 0; zz < 4 && !bad; zz++)
        for (int y = 0; y < S; y++)
            for (int x = 0; x < NCH * S; x++) lost += got[((size_t)zz * S + y) * NCH * S + x] != 1 + (y & 1);
    printf("  zarr: two processes, %d rows each over %d chunks, partial writes: %ld voxels lost\n", 4 * S / 2, NCH, lost);
    if (r) zarr_close(r);
    free(got);
    rmtree(root);
    return bad || lost;
}
ULTRA_TEST(zarr_rmw2);

typedef struct { zarr *z; const uint8_t *a; int bad; } racer;
static void *race(void *u)
{
    racer *r = u;
    const int64_t lo[3] = {5, 7, 9}, n[3] = {50, 100, 80};
    uint8_t *b = malloc(50 * 100 * 80);
    r->bad = zarr_read(r->z, lo, n, b);
    for (int64_t i = 0; i < 50 * 100 * 80; i++) r->bad |= b[i] != r->a[((5 + i / 8000) * 128 + 7 + i / 80 % 100) * 96 + 9 + i % 80];
    free(b);
    return nullptr;
}

int test_zarr_cache(void)
{
    char d[128];
    snprintf(d, sizeof d, "/tmp/ultra_zarr_cache_%d", (int)getpid());
    const int64_t S[3] = {64, 128, 96}, V = 64 * 128 * 96, lo0[3] = {0, 0, 0};
    uint8_t *a = malloc(V), *b = malloc(V);
    for (int64_t i = 0; i < V; i++) a[i] = (uint8_t)(i % 253 + 1);
    zarr *z = zarr_create(d, 1, S, (const int[3]){32, 32, 32}, 1, 0, nullptr);
    CHECK(z && !zarr_write(z, lo0, S, a));
    const int64_t cap = 3 * (32 * 32 * 32 + 64);
    zarr_cache_cap(cap);
    for (int rep = 0; rep < 2; rep++)
        for (int64_t c = 0; c < 2 * 4 * 3; c++) {
            int64_t lo[3] = {c / 12 * 32, c / 3 % 4 * 32, c % 3 * 32}, n[3] = {32, 32, 32};
            CHECK(!zarr_read(z, lo, n, b));
            for (int64_t i = 0; i < 32 * 32 * 32; i++) CHECK(b[i] == a[((lo[0] + i / 1024) * 128 + lo[1] + i / 32 % 32) * 96 + lo[2] + i % 32]);
            CHECK(C.bytes <= cap);
        }
    memset(b, 0, V);
    CHECK(!zarr_read(z, lo0, S, b) && !memcmp(a, b, V) && C.bytes <= cap);
    for (int k = 0; k < 2; k++) {
        zarr_cache_cap(k ? cap : (int64_t)2 << 30);
        zarr_close(z);
        z = zarr_open(d, nullptr, 0);
        pthread_t th[8];
        racer r[8];
        for (int t = 0; t < 8; t++) r[t] = (racer){z, a, 0}, pthread_create(&th[t], nullptr, race, &r[t]);
        for (int t = 0; t < 8; t++) pthread_join(th[t], nullptr);
        for (int t = 0; t < 8; t++) CHECK(!r[t].bad);
    }
    zarr_cache_cap((int64_t)2 << 30);
    zarr_close(z);
    rmtree(d);
    free(a);
    free(b);
    return 0;
}
ULTRA_TEST(zarr_cache);

int test_zarr_pyramid(void)
{
    char g[128], p[160];
    snprintf(g, sizeof g, "/tmp/ultra_zarr_pyr_%d", (int)getpid());
    snprintf(p, sizeof p, "%s/0", g);
    const int64_t S[3] = {37, 50, 61}, V = 37 * 50 * 61, lo0[3] = {0, 0, 0};
    uint8_t *a = calloc(V, 1), *b = malloc(V), *c = malloc(V);
    for (int64_t i = 0; i < V; i++)
        if (i / (50 * 61) >= 32) a[i] = (uint8_t)(i * 2654435761u >> 11);
    zarr *z = zarr_create(p, 0, S, (const int[3]){16, 16, 16}, 1, 2.0, nullptr);
    CHECK(z && !zarr_write(z, lo0, S, a));
    zarr_close(z);
    CHECK(!zarr_pyramid(g, 3));
    int64_t s[3] = {37, 50, 61};
    for (int l = 1; l < 3; l++) {
        int64_t t[3] = {(s[0] + 1) / 2, (s[1] + 1) / 2, (s[2] + 1) / 2};
        for (int64_t zz = 0; zz < t[0]; zz++)
            for (int64_t y = 0; y < t[1]; y++)
                for (int64_t x = 0; x < t[2]; x++) {
                    unsigned sum = 0, k = 0;
                    for (int64_t dz = 2 * zz; dz < 2 * zz + 2 && dz < s[0]; dz++)
                        for (int64_t dy = 2 * y; dy < 2 * y + 2 && dy < s[1]; dy++)
                            for (int64_t dx = 2 * x; dx < 2 * x + 2 && dx < s[2]; dx++) sum += a[(dz * s[1] + dy) * s[2] + dx], k++;
                    c[(zz * t[1] + y) * t[2] + x] = (uint8_t)((sum + k / 2) / k);
                }
        snprintf(p, sizeof p, "%s/%d", g, l);
        z = zarr_open(p, nullptr, 0);
        CHECK(z && !memcmp(zarr_shape(z), t, sizeof t) && zarr_voxel_um(z) == 2.0 * (1 << l));
        CHECK(!zarr_read(z, lo0, t, b) && !memcmp(b, c, (size_t)(t[0] * t[1] * t[2])));
        zarr_close(z);
        memcpy(a, c, (size_t)(t[0] * t[1] * t[2]));
        memcpy(s, t, sizeof s);
    }
    snprintf(p, sizeof p, "%s/1/0/0/0", g);
    CHECK(access(p, F_OK));
    json *m = zarr_attrs(g);
    CHECK(!strcmp(json_str(json_path(m, "multiscales.0.version"), ""), "0.4") && !strcmp(json_str(json_path(m, "multiscales.0.name"), ""), "/"));
    CHECK(!strcmp(json_str(json_path(m, "multiscales.0.datasets.2.path"), ""), "2") &&
          json_num(json_path(m, "multiscales.0.datasets.2.coordinateTransformations.0.scale.1"), 0) == 4 &&
          !strcmp(json_str(json_path(m, "multiscales.0.axes.2.name"), ""), "x"));
    json_free(m);
    rmtree(g);
    free(a);
    free(b);
    free(c);
    return 0;
}
ULTRA_TEST(zarr_pyramid);

/* A level's voxel size from the group's name and multiscales when the level array carries none: with level 0 listed (scales as factors), and
   without it (the ufsm v2 mirrors: datasets from path "1", scales in um; ultra fetch printed 4.798 for level 2 of a 2.399 um scan, one level off) */
int test_zarr_group_um(void)
{
    char d[96], g[200], p[260];
    snprintf(d, sizeof d, "/tmp/ultra_zarr_gum_%d", (int)getpid());
    mkdir(d, 0700);
    static const char *ms[2] = {
        "{\"multiscales\": [{\"datasets\": [{\"path\": \"0\", \"coordinateTransformations\": [{\"type\": \"scale\", \"scale\": [1, 1, 1]}]},"
        " {\"path\": \"1\", \"coordinateTransformations\": [{\"type\": \"scale\", \"scale\": [2, 2, 2]}]},"
        " {\"path\": \"2\", \"coordinateTransformations\": [{\"type\": \"scale\", \"scale\": [4, 4, 4]}]}]}]}",
        "{\"ome\": {\"multiscales\": [{\"datasets\": [{\"path\": \"1\", \"coordinateTransformations\": [{\"type\": \"scale\", \"scale\": [4.798, 4.798, 4.798]}]},"
        " {\"path\": \"2\", \"coordinateTransformations\": [{\"type\": \"scale\", \"scale\": [9.596, 9.596, 9.596]}]},"
        " {\"path\": \"3\", \"coordinateTransformations\": [{\"type\": \"scale\", \"scale\": [19.192, 19.192, 19.192]}]}]}]}}"};
    double got[2][3] = {};
    for (int c = 0; c < 2; c++) {
        snprintf(g, sizeof g, "%s/s%d/20251217075048-2.399um-0.2m-78keV-masked.zarr", d, c);
        snprintf(p, sizeof p, "%s/s%d", d, c), mkdir(p, 0700);
        CHECK(!zarr_group_create(g, 1, ms[c]));
        for (int l = 1; l <= 2; l++) {
            snprintf(p, sizeof p, "%s/%d", g, l);
            zarr *z = zarr_create(p, 1, (const int64_t[3]){8, 8, 8}, (const int[3]){8, 8, 8}, 0, 0, nullptr);   /* no voxel_size_um of its own */
            CHECK(z);
            zarr_close(z);
            z = zarr_open(p, nullptr, 0);
            CHECK(z);
            got[c][l] = zarr_voxel_um(z);
            zarr_close(z);
        }
    }
    printf("zarr_group_um: 2.399 um scan, levels 1 and 2: %g %g (level 0 listed, factors), %g %g (from path 1, um)\n", got[0][1], got[0][2], got[1][1], got[1][2]);
    for (int c = 0; c < 2; c++) CHECK(fabs(got[c][1] - 4.798) < 1e-9 && fabs(got[c][2] - 9.596) < 1e-9);
    rmtree(d);
    return 0;
}
ULTRA_TEST(zarr_group_um);

#define VC343 "PHerc0343P/volumes/20250521134555-8.640um-1.2m-116keV-masked.zarr"
/* boxes read with the frozen ufsm binary (ufsm.3a9335f2 read, CPU and GPU decode agree): sum of v[i] * (i % 251 + 1) */
static const struct { int level; int64_t lo[3], n[3]; uint64_t sum; } vc_ref[] = {
    {0, {2000, 2000, 2000}, {200, 150, 170}, 62674770090ull},
    {0, {5300, 4990, 5000}, {98, 67, 57}, 0},
    {1, {1000, 1100, 1200}, {130, 140, 150}, 30446227395ull},
    {3, {0, 0, 0}, {675, 633, 633}, 178281483952ull},
};

static int vc_check2(const char *root, int i, const char *cache, int64_t cap, int partial)
{
    char p[512];
    snprintf(p, sizeof p, "%s/" VC343 "/%d", root, vc_ref[i].level);
    zarr *z = zarr_open(p, cache, cap);
    if (z) zarr_partial(z, partial);
    const int64_t *n = vc_ref[i].n;
    uint8_t *b = malloc((size_t)(n[0] * n[1] * n[2]));
    int r = !z || zarr_read(z, vc_ref[i].lo, n, b) || wsum(b, (size_t)(n[0] * n[1] * n[2])) != vc_ref[i].sum;
    free(b);
    zarr_close(z);
    return r;
}
static int vc_check(const char *root, int i, const char *cache, int64_t cap) { return vc_check2(root, i, cache, cap, 0); }

int test_zarr_volcomp(void)
{
    if (access("/vesuvius/nas/volcomp/" VC343, F_OK)) {
        printf("  skip: /vesuvius/nas/volcomp/%s absent\n", VC343);
        return ULTRA_SKIP;
    }
    for (int i = 0; i < 4; i++) CHECK(!vc_check("/vesuvius/nas/volcomp", i, nullptr, 0));
    zarr_cache_cap(0);   /* nothing decoded whole above may serve the partial reads */
    for (int i = 0; i < 4; i++) CHECK(!vc_check2("/vesuvius/nas/volcomp", i, nullptr, 0, 1));
    zarr_cache_cap((int64_t)2 << 30);
    return 0;
}
ULTRA_TEST(zarr_volcomp);

/* vc_rows against a whole decode: a smooth chunk with noise encoded lossy (q 4) and lossless (the coded mode), and a constant one; rows
   of 40 random z / y ranges (cut anywhere, not on substream edges) agree byte for byte */
int test_zarr_partial(void)
{
    const size_t V = VOLCOMP_CHUNK_VOXELS;
    uint8_t *src = malloc(V), *enc = malloc(VOLCOMP_ENCODE_BOUND), *whole = malloc(V), *part = malloc(V);
    uint64_t r = 5;
    int bad = 0;
    for (int m = 0; m < 3; m++) {
        for (size_t i = 0; i < V; i++) {
            r = r * 6364136223846793005ull + 1442695040888963407ull;
            const int z = (int)(i >> 14), y = (int)(i >> 7 & 127), x = (int)(i & 127);
            src[i] = m == 2 ? 77 : (uint8_t)(100 + 40 * sinf(z * 0.11f + y * 0.07f) * cosf(x * 0.05f) + (r >> 61));
        }
        size_t n = 0;
        if (volcomp_encode(src, m == 1 ? VOLCOMP_Q_LOSSLESS : 4.0f, enc, VOLCOMP_ENCODE_BOUND, &n) != VOLCOMP_OK ||
            volcomp_decode(enc, n, whole, V) != VOLCOMP_OK) { bad++; continue; }
        for (int k = 0; k < 40; k++) {
            r = r * 6364136223846793005ull + 1442695040888963407ull;
            const int64_t z0 = (int64_t)(r >> 57), z1 = z0 + 1 + (int64_t)(r >> 40 & 127) % (128 - z0),
                          y0 = (int64_t)(r >> 33 & 127), y1 = y0 + 1 + (int64_t)(r >> 20 & 127) % (128 - y0);
            memset(part, 0xa5, V);
            if (vc_rows(enc, n, part, z0, z1, y0, y1)) { bad++; continue; }
            for (int64_t z = z0; z < z1; z++)
                for (int64_t y = y0; y < y1; y++) bad += memcmp(part + (z * 128 + y) * 128, whole + (z * 128 + y) * 128, 128) != 0;
        }
    }
    printf("  zarr_partial: %d rows differ from the whole decode (lossy, coded, constant chunks)\n", bad);
    free(src), free(enc), free(whole), free(part);
    return bad;
}
ULTRA_TEST(zarr_partial);

int test_zarr_https(void)
{
    const char *mir = "https://dl.ash2txt.org/community-uploads/forrest/volcomp",
               *pub = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/" VC343 "/2";
    uint8_t *b;
    char p[512], d[128];
    snprintf(p, sizeof p, "%s/" VC343 "/zarr.json", mir);
    int64_t r = http_get(p, &b);
    if (r == -1) {
        printf("SKIP zarr_https: offline (GET %s failed)\n", p);
        return 0;
    }
    free(b);
    CHECK(r > 0);
    snprintf(d, sizeof d, "/tmp/ultra_zarr_https_%d", (int)getpid());
    snprintf(p, sizeof p, "%s/%s/" VC343 "/3/c/0/0/0", d, mir + 8);
    CHECK(!vc_check(mir, 3, d, 1) && access(p, F_OK));                 /* fetched, then evicted (cap 1 byte) */
    CHECK(!vc_check(mir, 3, d, (int64_t)1 << 30) && !access(p, F_OK));
    CHECK(!vc_check(mir, 3, d, (int64_t)1 << 30));                       /* from the disk cache */
    zarr *z = zarr_open(pub, d, (int64_t)1 << 30);
    CHECK(z && zarr_voxel_um(z) == 34.56);
    b = malloc(128 * 128 * 128);
    CHECK(!zarr_read(z, (int64_t[]){640, 512, 512}, (int64_t[]){128, 128, 128}, b) && wsum(b, 128 * 128 * 128) == 25808868458ull);
    memset(b, 1, 64);
    CHECK(!zarr_read(z, (int64_t[]){0, 0, 0}, (int64_t[]){4, 4, 4}, b) && !wsum(b, 64));   /* 404: absent */
    struct stat st;
    snprintf(p, sizeof p, "%s/%s/0/0/0.absent", d, pub + 8);   /* the absence marker */
    CHECK(!stat(p, &st) && st.st_size == 0);
    free(b);
    zarr_close(z);
    rmtree(d);
    return 0;
}
ULTRA_TEST(zarr_https);

/* A local array whose directory goes away after the open (a dropped mount): a missing chunk is an error, not fill; back in place, an
   absent chunk reads as fill again. v2 and v3, sharded too (a v3 array with a sharding codec written by hand). */
int test_zarr_gone(void)
{
    char root[128], d[160], moved[160];
    snprintf(root, sizeof root, "/tmp/ultra_zarr_gone_%d", (int)getpid());
    snprintf(moved, sizeof moved, "%s_moved", root);
    const int64_t S[3] = {32, 32, 32}, lo[3] = {0, 0, 0}, n[3] = {16, 16, 16};
    uint8_t *a = malloc(32 * 32 * 32), *b = malloc(32 * 32 * 32);
    memset(a, 0, 32 * 32 * 32);
    for (int i = 0; i < 16 * 16 * 16; i++) a[((i >> 8) * 32 + (i >> 4 & 15)) * 32 + (i & 15) + 16] = (uint8_t)(i | 1);   /* chunk (0,0,1) only */
    for (int v3 = 0; v3 < 2; v3++) {
        snprintf(d, sizeof d, "%s/a%d", root, v3);
        zarr *z = zarr_create(d, v3, S, (const int[3]){16, 16, 16}, 1, 0, nullptr);
        CHECK(z && !zarr_write(z, lo, S, a));
        zarr_close(z);
        z = zarr_open(d, nullptr, 0);
        CHECK(z && !zarr_read(z, lo, n, b));                     /* chunk (0,0,0): absent, fill */
        for (int i = 0; i < 16 * 16 * 16; i++) CHECK(!b[i]);
        CHECK(!rename(root, moved));
        fprintf(stderr, "  (zarr_gone: the next 'mount gone?' lines are expected)\n");
        CHECK(zarr_read(z, (const int64_t[3]){16, 0, 0}, n, b) == -1);    /* chunk (1,0,0), absent, but the array is gone */
        CHECK(zarr_read(z, (const int64_t[3]){0, 0, 16}, n, b) == -1);    /* chunk (0,0,1), present on the moved disk */
        CHECK(!rename(moved, root));
        CHECK(!zarr_read(z, (const int64_t[3]){0, 16, 0}, n, b) && !b[0] && !zarr_read(z, (const int64_t[3]){0, 0, 16}, n, b) && b[0] == 1);
        zarr_close(z);
    }
    /* sharded v3: shards of 32^3 holding 16^3 chunks; no shard written: absent, then gone */
    snprintf(d, sizeof d, "%s/s", root);
    mkdirs(d);
    CHECK(!put_text(d, "zarr.json",
                    "{\"zarr_format\": 3, \"node_type\": \"array\", \"shape\": [32, 32, 32], \"data_type\": \"uint8\", \"chunk_grid\": {\"name\": "
                    "\"regular\", \"configuration\": {\"chunk_shape\": [32, 32, 32]}}, \"chunk_key_encoding\": {\"name\": \"default\"}, "
                    "\"fill_value\": 7, \"codecs\": [{\"name\": \"sharding_indexed\", \"configuration\": {\"chunk_shape\": [16, 16, 16], "
                    "\"codecs\": [{\"name\": \"bytes\"}], \"index_codecs\": [{\"name\": \"bytes\"}, {\"name\": \"crc32c\"}], \"index_location\": \"end\"}}]}"));
    zarr *z = zarr_open(d, nullptr, 0);
    CHECK(z && !zarr_read(z, lo, n, b) && b[0] == 7);
    CHECK(!rename(root, moved));
    CHECK(zarr_read(z, (const int64_t[3]){16, 0, 0}, n, b) == -1);
    CHECK(!rename(moved, root));
    zarr_close(z);
    /* metadata the readers' arithmetic cannot hold is refused at the open */
    static const char *badmeta[] = {
        "[4294967296, 16, 16], \"chunks\": [4294967296, 16, 16]", "[16, 16, 16], \"chunks\": [0, 16, 16]", "[16, 16, 16], \"chunks\": [2048, 2048, 2048]",
        "[16, 16, 16], \"chunks\": [1.5, 16, 16]", "[16, 16, 16], \"chunks\": [16, 16, 16], \"fill_value\": 300, \"x\": [16]"};
    for (int i = 0; i < 5; i++) {
        char m[512];
        snprintf(d, sizeof d, "%s/m%d", root, i);
        mkdirs(d);
        snprintf(m, sizeof m, "{\"zarr_format\": 2, \"shape\": %s, \"dtype\": \"|u1\", \"compressor\": null, \"order\": \"C\", \"filters\": null}", badmeta[i]);
        CHECK(!put_text(d, ".zarray", m));
        CHECK(!zarr_open(d, nullptr, 0));
    }
    rmtree(root);
    free(a), free(b);
    return 0;
}
ULTRA_TEST(zarr_gone);

/* The cache byte budget holds across processes: two directory handles (two processes' views: their own counts, their own lock file
   descriptions) adding to one directory keep it under the cap together; each alone would see half. */
int test_zarr_budget(void)
{
    char d[128], p[200];
    snprintf(d, sizeof d, "/tmp/ultra_zarr_budget_%d", (int)getpid());
    dcache A = {}, B = {};
    dc_open(&A, d), dc_open(&B, d);
    A.cap = B.cap = 10000;
    uint8_t blk[1000] = {1};
    int64_t most = 0;
    for (int i = 0; i < 40; i++) {
        snprintf(p, sizeof p, "%s/x/%d", d, i);
        CHECK(!write_file(p, blk, sizeof blk, 0));
        dc_add(i & 1 ? &A : &B, sizeof blk);
        const int64_t t = walk(d);
        walk_free();
        most = t > most ? t : most;
    }
    snprintf(p, sizeof p, "%s/" DC_COUNTER, d);
    printf("  zarr_budget: two handles, cap 10000 B, 40 objects of 1000 B: at most %lld B on disk\n", (long long)most);
    CHECK(most <= 10000 && !access(p, F_OK));
    close(A.fd), close(B.fd);
    pthread_mutex_destroy(&A.mu), pthread_mutex_destroy(&B.mu);
    free(A.dir), free(B.dir);
    rmtree(d);
    return 0;
}
ULTRA_TEST(zarr_budget);

/* ---------- the disk cache against a local HTTP server: what is absent and what is an error ---------- */
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>

typedef struct { int fd; _Atomic int hits, h010, h011, late; } tsrv;   /* late: chunks 0/0/1 and 1/0/0 uploaded since */

static void chunk_bytes(const char *key, uint8_t *o)   /* 512 nonzero bytes per key */
{
    unsigned h = 7;
    for (const char *k = key; *k; k++) h = h * 31 + (unsigned char)*k;
    for (int i = 0; i < 512; i++) o[i] = (uint8_t)((h + (unsigned)i * 13) | 1);
}

static void *tsrv_main(void *u)
{
    tsrv *S = u;
    for (int c; (c = accept(S->fd, nullptr, nullptr)) >= 0; close(c)) {
        char rq[2048], path[512] = "", hd[256];
        size_t got = 0;
        for (ssize_t r; got < sizeof rq - 1 && (r = recv(c, rq + got, sizeof rq - 1 - got, 0)) > 0;) {
            got += (size_t)r, rq[got] = 0;
            if (strstr(rq, "\r\n\r\n")) break;
        }
        rq[got] = 0;
        sscanf(rq, "GET %511s", path);
        S->hits++;
        static const char meta[] = "{\"zarr_format\": 3, \"node_type\": \"array\", \"shape\": [16, 16, 16], \"data_type\": \"uint8\", \"chunk_grid\": "
                                   "{\"name\": \"regular\", \"configuration\": {\"chunk_shape\": [8, 8, 8]}}, \"chunk_key_encoding\": {\"name\": "
                                   "\"default\"}, \"fill_value\": 0, \"codecs\": [{\"name\": \"bytes\"}]}";
        uint8_t body[512];
        const char *k = strstr(path, "/a/");
        int st = 404;
        size_t bn = 0;
        if (k && !strcmp(k, "/a/zarr.json")) st = 200, bn = sizeof meta - 1, memcpy(body, meta, bn);
        else if (k && (!strcmp(k, "/a/c/0/0/0") || !strcmp(k, "/a/c/1/1/1") || (S->late && (!strcmp(k, "/a/c/0/0/1") || !strcmp(k, "/a/c/1/0/0"))) || (!strcmp(k, "/a/c/0/1/0") && S->h010++) ||
                       (!strcmp(k, "/a/c/0/1/1") && S->h011++)))
            st = 200, bn = 512, chunk_bytes(k, body);
        else if (k && !strcmp(k, "/a/c/0/1/0")) st = 403;    /* the first time: a refusal */
        else if (k && !strcmp(k, "/a/c/0/1/1")) st = 200;    /* the first time: an empty body */
        const int hn = snprintf(hd, sizeof hd, "HTTP/1.1 %d X\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n", st, bn);
        send(c, hd, (size_t)hn, MSG_NOSIGNAL), send(c, body, bn, MSG_NOSIGNAL);
    }
    return nullptr;
}

int test_zarr_absent(void)
{
    tsrv S = {.fd = socket(AF_INET, SOCK_STREAM, 0)};
    struct sockaddr_in sa = {.sin_family = AF_INET, .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
    socklen_t sl = sizeof sa;
    CHECK(S.fd >= 0 && !bind(S.fd, (struct sockaddr *)&sa, sizeof sa) && !listen(S.fd, 64) && !getsockname(S.fd, (struct sockaddr *)&sa, &sl));
    pthread_t th;
    CHECK(!pthread_create(&th, nullptr, tsrv_main, &S));
    char url[128], d[128], host[64], p[400];
    snprintf(host, sizeof host, "127.0.0.1:%d", ntohs(sa.sin_port));
    snprintf(url, sizeof url, "http://%s/a", host);
    snprintf(d, sizeof d, "/tmp/ultra_zarr_absent_%d", (int)getpid());
    snprintf(p, sizeof p, "%s/%s/a/c/1/1/1", d, host);
    CHECK(!write_file(p, "", 0, 0));    /* a cache from before the marker: an empty file for an object the server holds */
    uint8_t *b = malloc(16 * 16 * 16), want[512];
    chunk_bytes("/a/c/0/0/0", want);
    const uint8_t want0 = want[0];
    int bad = 0;
    for (int pass = 0; pass < 2; pass++) {
        const int h0 = S.hits;
        zarr *z = zarr_open(url, d, (int64_t)1 << 30);
        CHECK(z);
        memset(b, 0xee, 16 * 16 * 16);
        CHECK(!zarr_read(z, (const int64_t[3]){0, 0, 0}, (const int64_t[3]){16, 16, 16}, b));
        for (int c = 0; c < 8; c++) {
            char k[32];
            snprintf(k, sizeof k, "/a/c/%d/%d/%d", c >> 2, c >> 1 & 1, c & 1);
            const int data = c == 0 || c == 2 || c == 3 || c == 7;
            chunk_bytes(k, want);
            for (int i = 0; i < 512; i++) {
                const int zz = (c >> 2) * 8 + i / 64, yy = (c >> 1 & 1) * 8 + i / 8 % 8, xx = (c & 1) * 8 + i % 8;
                bad += b[(zz * 16 + yy) * 16 + xx] != (data ? want[i] : 0);
            }
        }
        zarr_close(z);
        printf("  zarr_absent pass %d: %d server requests, %d wrong voxels\n", pass, S.hits - h0, bad);
        CHECK(!bad);
        if (pass) CHECK(S.hits - h0 == 1);   /* the metadata only: data and absence both from the disk cache */
    }
    struct stat st;
    const char *chk[][2] = {{"0/0/1.absent", "0"}, {"1/1/1", "512"}, {"0/1/0", "512"}, {"0/1/1", "512"}, {"1/0/0.absent", "0"}};
    for (int i = 0; i < 5; i++) {
        snprintf(p, sizeof p, "%s/%s/a/c/%s", d, host, chk[i][0]);
        CHECK(!stat(p, &st) && st.st_size == atoi(chk[i][1]));
    }
    snprintf(p, sizeof p, "%s/%s/a/c/0/0/1", d, host);
    CHECK(access(p, F_OK));    /* no object file for an absent chunk */
    /* both absent chunks uploaded since; the marker of 0/0/1 is older than the TTL (asked again: data), that of 1/0/0 is not (absent still) */
    S.late = 1;
    snprintf(p, sizeof p, "%s/%s/a/c/0/0/1.absent", d, host);
    const struct timespec old[2] = {{time(nullptr) - ZARR_ABSENT_TTL - 60, 0}, {time(nullptr) - ZARR_ABSENT_TTL - 60, 0}};
    CHECK(!utimensat(AT_FDCWD, p, old, 0));
    {
        const int h0 = S.hits;
        zarr *z = zarr_open(url, d, (int64_t)1 << 30);
        CHECK(z && !zarr_read(z, (const int64_t[3]){0, 0, 0}, (const int64_t[3]){16, 16, 16}, b));
        zarr_close(z);
        chunk_bytes("/a/c/0/0/1", want);
        int got001 = 1, zero100 = 1;
        for (int i = 0; i < 512; i++) {
            got001 &= b[((i / 64) * 16 + i / 8 % 8) * 16 + 8 + i % 8] == want[i];
            zero100 &= !b[((8 + i / 64) * 16 + i / 8 % 8) * 16 + i % 8];
        }
        printf("  zarr_absent: after the uploads, %d server requests; the expired marker's chunk %s, the fresh marker's chunk %s\n", S.hits - h0,
               got001 ? "read" : "STILL ABSENT", zero100 ? "absent (trusted)" : "READ");
        CHECK(got001 && zero100 && S.hits - h0 == 2);
        CHECK(access(p, F_OK));   /* the expired marker removed with the object's write */
        snprintf(p, sizeof p, "%s/%s/a/c/0/0/1", d, host);
        CHECK(!stat(p, &st) && st.st_size == 512);
    }
    {   /* a cap of 0 (data.c's free-space share on a full disk): read past the disk cache, nothing written to it */
        char d0[160];
        snprintf(d0, sizeof d0, "%s_cap0", d);
        zarr *z = zarr_open(url, d0, 0);
        CHECK(z && !zarr_read(z, (const int64_t[3]){0, 0, 0}, (const int64_t[3]){16, 16, 16}, b) && b[0] == want0);
        zarr_close(z);
        CHECK(access(d0, F_OK));
    }
    shutdown(S.fd, SHUT_RDWR), close(S.fd);
    pthread_join(th, nullptr);
    rmtree(d);
    free(b);
    return 0;
}
ULTRA_TEST(zarr_absent);

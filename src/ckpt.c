#include "ultra.h"
#include <math.h>
#include "fp.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <libgen.h>
#include <unistd.h>
#include <zlib.h>

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "checkpoints are little endian");

#ifndef MCC_REV
#define MCC_REV "unknown"
#endif

const char *ckpt_mcc(void)
{
    return MCC_REV; /* the Makefile passes the compiler's VERSION file */
}

ckpt *ckpt_new(void) { return calloc(1, sizeof(ckpt)); }
void ckpt_free(ckpt *c)
{
    if (!c) return;
    for (int i = 0; i < c->nt; i++) free(c->t[i].d);
    free(c->t);
    free(c->header);
    free(c);
}
void ckpt_add(ckpt *c, const char *name, const int *dims, int nd, const float *src)
{
    ckpt_t *nt = realloc(c->t, (c->nt + 1) * sizeof *c->t);
    if (!nt) { fprintf(stderr, "ckpt: out of memory adding %s\n", name); exit(1); }   /* a checkpoint missing a tensor must not go on */
    c->t = nt;
    ckpt_t *t = &c->t[c->nt++];
    *t = (ckpt_t){.nd = nd, .n = 1};
    snprintf(t->name, sizeof t->name, "%s", name);
    for (int i = 0; i < nd; i++) t->n *= (size_t)(t->dim[i] = dims[i]);
    if (!(t->d = malloc(t->n ? t->n * 4 : 1))) { fprintf(stderr, "ckpt: out of memory for %s (%zu floats)\n", name, t->n); exit(1); }
    memcpy(t->d, src, t->n * 4);
}
const ckpt_t *ckpt_get(const ckpt *c, const char *name)
{
    for (int i = 0; i < c->nt; i++) if (!strcmp(c->t[i].name, name)) return &c->t[i];
    return nullptr;
}
const char *ckpt_key(const ckpt *c, const char *key)
{
    const size_t k = strlen(key);
    for (const char *p = c->header; p && *p; p = strchr(p, '\n') ? strchr(p, '\n') + 1 : nullptr) {
        if (!strncmp(p, "cfg\n", 4)) return nullptr;
        if (!strncmp(p, key, k) && p[k] == ' ') return p + k + 1;
    }
    return nullptr;
}
const char *ckpt_cfg(const ckpt *c)
{
    const char *p = strstr(c->header, "\ncfg\n");
    return p ? p + 5 : strncmp(c->header, "cfg\n", 4) ? nullptr : c->header + 4;
}

int ckpt_write(const ckpt *c, const char *path)
{
    /* the temporary name: the process, the thread and a count (two threads of one process, or two writes of one thread to the same path,
       never share a temporary file); a path too long for it is refused, not truncated into another name */
    static _Atomic unsigned seq;
    char tmp[1024];
    if ((size_t)snprintf(tmp, sizeof tmp, "%s.tmp%d.%lx.%u", path, (int)getpid(), (unsigned long)pthread_self(), seq++) >= sizeof tmp) return -1;
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    uLong crc = crc32(0, nullptr, 0);
    int ok = 1;
#define PUT(p, n) do { ok &= fwrite(p, 1, n, f) == (size_t)(n); crc = crc32_z(crc, (const Bytef *)(p), (z_size_t)(n)); } while (0)
    const uint32_t hl = (uint32_t)strlen(c->header), nt = (uint32_t)c->nt;
    PUT("ULTRACK1", 8);
    PUT(&hl, 4);
    PUT(c->header, hl);
    PUT(&nt, 4);
    for (int i = 0; i < c->nt; i++) {
        const ckpt_t *t = &c->t[i];
        const uint8_t nl = (uint8_t)strlen(t->name), nd = (uint8_t)t->nd;
        PUT(&nl, 1);
        PUT(t->name, nl);
        PUT(&nd, 1);
        for (int j = 0; j < t->nd; j++) { const uint32_t d = (uint32_t)t->dim[j]; PUT(&d, 4); }
        PUT(t->d, t->n * 4);
    }
    const uint32_t cr = (uint32_t)crc;
    ok &= fwrite(&cr, 4, 1, f) == 1;
    /* on disk before the rename, and the rename itself on disk after it: a power cut or a pod kill leaves the old checkpoint or the
       new one, never a renamed file whose blocks were not written yet */
    ok &= fflush(f) == 0 && fsync(fileno(f)) == 0;
    ok &= fclose(f) == 0;
    if (!ok || rename(tmp, path)) { remove(tmp); return -1; }
    char dir[1024];
    snprintf(dir, sizeof dir, "%s", path);
    const int dfd = open(dirname(dir), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd >= 0) fsync(dfd), close(dfd);   /* a directory that cannot be synced (some network filesystems): the file itself is */
    return 0;
}

ckpt *ckpt_read(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    const long sz = fseek(f, 0, SEEK_END) ? -1 : ftell(f);   /* -1: not seekable (a pipe) or an error */
    uint8_t *b = sz > 0 && !fseek(f, 0, SEEK_SET) ? malloc((size_t)sz) : nullptr;
    const int rd = b && fread(b, 1, (size_t)sz, f) == (size_t)sz;
    fclose(f);
    if (sz > 0 && !b) fprintf(stderr, "ckpt: %s: no memory for %ld bytes\n", path, sz);
    ckpt *c = nullptr;
    uint32_t cr;
    if (!rd || sz < 20) goto bad;
    memcpy(&cr, b + sz - 4, 4);
    if (cr != (uint32_t)crc32_z(crc32(0, nullptr, 0), b, (z_size_t)(sz - 4)) || memcmp(b, "ULTRACK1", 8)) goto bad;   /* crc32_z: files over 4 GiB */
    const uint8_t *p = b + 8, *e = b + sz - 4;
#define NEED(n) if ((size_t)(e - p) < (size_t)(n)) goto bad
    uint32_t hl, nt;
    NEED(4); memcpy(&hl, p, 4); p += 4;
    NEED(hl);
    if (!(c = ckpt_new()) || !(c->header = malloc((size_t)hl + 1))) goto bad;
    memcpy(c->header, p, hl); c->header[hl] = 0; p += hl;
    NEED(4); memcpy(&nt, p, 4); p += 4;
    for (uint32_t i = 0; i < nt; i++) {
        NEED(1); const int nl = *p++;
        NEED(nl + 1); char name[256]; memcpy(name, p, nl); name[nl] = 0; p += nl;
        const int nd = *p++;
        int dim[4];
        if (nd > 4 || nl >= (int)sizeof c->t[0].name) goto bad;
        size_t n = 1;
        for (int j = 0; j < nd; j++) {   /* each dim an int, the product bounded by what is left of the file (no wrap past NEED) */
            uint32_t d; NEED(4); memcpy(&d, p, 4); p += 4;
            if (d > INT32_MAX || (d && n > (size_t)(e - p) / 4 / d)) goto bad;
            dim[j] = (int)d; n *= d;
        }
        NEED(n * 4);
        ckpt_add(c, name, dim, nd, (const float *)p);
        p += n * 4;
    }
    if (p != e) goto bad;
    free(b);
    return c;
bad:
    ckpt_free(c);
    free(b);
    return nullptr;
}

/* the file at path, changed by fn, CRC trailer recomputed when fix: read back must fail */
static int corrupt_refused(const char *path, const char *copy, void (*fn)(uint8_t *, long *), int fix)
{
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    uint8_t b[4096];
    long n = (long)fread(b, 1, sizeof b, f);
    fclose(f);
    fn(b, &n);
    if (fix && n >= 4) { const uint32_t cr = (uint32_t)crc32(crc32(0, nullptr, 0), b, (uInt)(n - 4)); memcpy(b + n - 4, &cr, 4); }
    f = fopen(copy, "wb");
    if (!f || fwrite(b, 1, (size_t)n, f) != (size_t)n) { if (f) fclose(f); return 0; }
    fclose(f);
    ckpt *r = ckpt_read(copy);
    remove(copy);
    if (r) ckpt_free(r);
    return !r;
}
static void cut_tail(uint8_t *b, long *n) { (void)b; *n -= 5; }
static void flip_crc(uint8_t *b, long *n) { b[*n - 2] ^= 0x10; }
static void flip_body(uint8_t *b, long *n) { (void)n; b[40] ^= 0x55; }
static void big_hl(uint8_t *b, long *n) { (void)n; const uint32_t h = 1u << 30; memcpy(b + 8, &h, 4); }
static void big_nt(uint8_t *b, long *n)   /* the tensor count past the header: one more tensor than the file holds */
{
    (void)n;
    uint32_t hl, nt;
    memcpy(&hl, b + 8, 4), memcpy(&nt, b + 12 + hl, 4), nt++, memcpy(b + 12 + hl, &nt, 4);
}
static void bad_magic(uint8_t *b, long *n) { (void)n; b[3] = 'X'; }
static void extra(uint8_t *b, long *n) { b[*n] = b[*n - 1]; b[*n - 1] = 0; ++*n; }   /* a byte between the last tensor and the trailer */
typedef struct { const ckpt *c; const char *path; int rc; } wjob;
static void *wjob_run(void *u) { wjob *j = u; for (int i = 0; i < 20 && !j->rc; i++) j->rc = ckpt_write(j->c, j->path); return nullptr; }

int test_ckpt(void)
{
    char path[96], copy[112];
    snprintf(path, sizeof path, "/tmp/ultra_test_%d.ckpt", (int)getpid());   /* concurrent runs of the test do not share it */
    snprintf(copy, sizeof copy, "%s.bad", path);
    ckpt *c = ckpt_new();
    c->header = strdup("step 12\nseed 3\nmcc x\ncfg\nchannels 32\nsteps 5\n");
    float a[24], b[5] = {NAN, -0.f, 1e-40f, 3.5f, -INFINITY};
    for (int i = 0; i < 24; i++) a[i] = (float)i * 0.37f - 2.f;
    ckpt_add(c, "a", (int[]){2, 3, 4}, 3, a);
    ckpt_add(c, "b", (int[]){5}, 1, b);
    int bad = ckpt_write(c, path) != 0;
    ckpt *r = ckpt_read(path);
    bad |= !r || strcmp(r->header, c->header) || r->nt != 2 || memcmp(ckpt_get(r, "a")->d, a, sizeof a) || memcmp(ckpt_get(r, "b")->d, b, sizeof b) ||
           ckpt_get(r, "a")->dim[2] != 4 || ckpt_get(r, "a")->nd != 3 || !ckpt_get(r, "b") || ckpt_get(r, "zz") || strncmp(ckpt_key(r, "seed"), "3\n", 2) ||
           strcmp(ckpt_cfg(r), "channels 32\nsteps 5\n") || ckpt_key(r, "channels");
    ckpt_free(r);
    /* refused: a truncated file, a flipped CRC, a flipped body byte, a wrong magic, and with the CRC made right again a header length past
       the file, a tensor count past the file, a stray byte before the trailer */
    const struct { const char *what; void (*fn)(uint8_t *, long *); int fix; } cs[] = {
        {"truncated", cut_tail, 0}, {"crc flipped", flip_crc, 0}, {"body flipped", flip_body, 0}, {"magic", bad_magic, 1},
        {"header length", big_hl, 1}, {"tensor count", big_nt, 1}, {"stray byte", extra, 1}};
    int refused = 0;
    for (size_t i = 0; i < sizeof cs / sizeof *cs; i++) {
        const int ok = corrupt_refused(path, copy, cs[i].fn, cs[i].fix);
        if (!ok) printf("  ckpt: %s NOT refused\n", cs[i].what);
        refused += ok;
    }
    printf("  ckpt: %d of %zu corruptions refused\n", refused, sizeof cs / sizeof *cs);
    bad |= refused != (int)(sizeof cs / sizeof *cs);
    /* two threads writing the same path at once: each write whole (own temporary file), the result readable */
    wjob j[2] = {{c, path, 0}, {c, path, 0}};
    pthread_t th[2];
    for (int i = 0; i < 2; i++) ultra_spawn(&th[i], wjob_run, &j[i], "test ckpt writer");
    for (int i = 0; i < 2; i++) pthread_join(th[i], nullptr);
    r = ckpt_read(path);
    printf("  ckpt: two concurrent writers: rc %d %d, the file %s\n", j[0].rc, j[1].rc, r ? "reads" : "UNREADABLE");
    bad |= j[0].rc || j[1].rc || !r;
    ckpt_free(r);
    remove(path);
    ckpt_free(c);
    return bad || strlen(ckpt_mcc()) < 6;
}
ULTRA_TEST(ckpt);

/* Minimal HDF5 reader for the ESRF BLISS / LIMA detector files: superblock v0, v1 object headers, v1 symbol-table groups,
   a chunked (layout message v3, v1 chunk B-tree) or contiguous, unfiltered fixed-point dataset. Reads a whole file image in memory. */
#include "h5.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

typedef struct { const uint8_t *b; uint64_t n; } img;
static uint64_t le(const uint8_t *p, int k) { uint64_t v = 0; for (int i = k - 1; i >= 0; i--) v = v << 8 | p[i]; return v; }
#define NEED(a, k) do { if ((a) > F->n || (k) > F->n - (a)) return -1; } while (0)

/* walk the messages of a v1 object header at a, calling fn(type, data, size) for each (continuations followed) */
typedef int (*msg_fn)(void *, int, const uint8_t *, uint64_t);
static int messages(const img *F, uint64_t a, msg_fn fn, void *u)
{
    NEED(a, 16);
    const uint8_t *h = F->b + a;
    if (!memcmp(h, "OHDR", 4)) {                               /* version 2 object header */
        const int fl = h[5];
        uint64_t p = a + 6 + (fl & 0x20 ? 16 : 0) + (fl & 0x10 ? 4 : 0);
        NEED(p, 8);
        const int cw = 1 << (fl & 3);
        uint64_t blk[64][2] = {{p + cw, le(F->b + p, cw)}};
        int nb = 1;
        for (int k = 0; k < nb; k++) {
            uint64_t q = blk[k][0];
            const uint64_t e = blk[k][0] + blk[k][1] - (k ? 4 : 0);   /* continuation blocks: "OCHK" ... checksum */
            NEED(blk[k][0], blk[k][1]);
            if (k) q += 4;
            while (q + 4 + (fl & 4 ? 2 : 0) <= e) {
                const uint8_t *m = F->b + q;
                const int t = m[0], mf = m[3], hs = 4 + (fl & 4 ? 2 : 0);
                const uint64_t sz = le(m + 1, 2);
                if (q + hs + sz > e) break;                        /* gap before the checksum */
                (void)mf;
                if (t == 0x10) {
                    if (nb == 64 || sz < 16) return -1;
                    blk[nb][0] = le(m + hs, 8), blk[nb][1] = le(m + hs + 8, 8), nb++;
                } else if (t && fn(u, t, m + hs, sz)) return -1;
                q += hs + sz;
            }
        }
        return 0;
    }
    if (h[0] != 1) return -1;
    uint64_t blk[64][2] = {{a + 16, le(h + 8, 4)}};
    int nb = 1, left = (int)le(h + 2, 2);
    for (int k = 0; k < nb && left > 0; k++) {
        uint64_t p = blk[k][0], e = blk[k][0] + blk[k][1];
        NEED(p, blk[k][1]);
        while (p + 8 <= e && left > 0) {
            const uint8_t *m = F->b + p;
            const int t = (int)le(m, 2);
            const uint64_t sz = le(m + 2, 2);
            if (p + 8 + sz > e) return -1;
            left--;
            if (t == 0x10) {
                if (nb == 64 || sz < 16) return -1;
                blk[nb][0] = le(m + 8, 8), blk[nb][1] = le(m + 16, 8), nb++;
            } else if (fn(u, t, m + 8, sz)) return -1;
            p += 8 + sz;
        }
    }
    return 0;
}

/* a link message (0x6): its name and hard-link target; returns its length, 0 if not a valid hard link */
static uint64_t link_msg(const uint8_t *d, uint64_t sz, const char **nm, uint64_t *nl, uint64_t *addr)
{
    if (sz < 4 || d[0] != 1) return 0;
    const int fl = d[1];
    uint64_t p = 2;
    const int type = fl & 8 ? d[p++] : 0;
    if (fl & 4) p += 8;
    if (fl & 0x10) p++;
    const int ls = 1 << (fl & 3);
    if (p + ls > sz) return 0;
    *nl = le(d + p, ls), p += ls;
    if (p + *nl > sz) return 0;
    *nm = (const char *)d + p, p += *nl;
    if (type != 0 || p + 8 > sz) return 0;
    *addr = le(d + p, 8);
    return p + 8;
}
typedef struct { const img *F; const char *name; uint64_t found; uint64_t btree, heap, fheap; int hit; } look;
static int sym_msg(void *u, int t, const uint8_t *d, uint64_t sz)
{
    look *L = u;
    const char *nm;
    uint64_t nl, ad;
    if (t == 0x11 && sz >= 16) L->btree = le(d, 8), L->heap = le(d + 8, 8);
    if (t == 0x6 && link_msg(d, sz, &nm, &nl, &ad) && nl == strlen(L->name) && !memcmp(nm, L->name, nl)) L->found = ad, L->hit = 1;
    if (t == 0x2 && sz >= 18 && d[0] == 0) L->fheap = le(d + 2 + (d[1] & 1 ? 8 : 0), 8);
    return 0;
}
/* dense links: scan the link messages packed in the fractal heap's direct blocks (written once, no deletions: objects are contiguous
   from each block's data start, the free tail is zero). Root block direct, or indirect with direct children only. */
static int scan_block(const img *F, uint64_t a, uint64_t size, int hdr, look *L)
{
    NEED(a, size);
    const uint8_t *b = F->b + a;
    if (memcmp(b, "FHDB", 4)) return -1;
    for (uint64_t p = (uint64_t)hdr; p < size;) {
        const char *nm;
        uint64_t nl, ad, k = link_msg(b + p, size - p, &nm, &nl, &ad);
        if (!k) break;
        if (nl == strlen(L->name) && !memcmp(nm, L->name, nl)) return L->found = ad, L->hit = 1, 0;
        p += k;
    }
    return 0;
}
static int dense_find(const img *F, look *L)
{
    const uint64_t a = L->fheap;
    NEED(a, 160);
    const uint8_t *h = F->b + a;
    if (memcmp(h, "FRHP", 4) || le(h + 7, 2)) return -1;   /* no I/O filters */
    const int fl = h[9], width = (int)le(h + 110, 2), maxbits = (int)le(h + 128, 2), rows = (int)le(h + 140, 2);
    const uint64_t start = le(h + 112, 8), maxd = le(h + 120, 8), root = le(h + 132, 8);
    const int hdr = 5 + 8 + (maxbits + 7) / 8 + (fl & 2 ? 4 : 0);
    if (!rows) return scan_block(F, root, start, hdr, L);
    NEED(root, 16);
    if (memcmp(F->b + root, "FHIB", 4)) return -1;
    uint64_t p = root + 5 + 8 + (uint64_t)(maxbits + 7) / 8, bs = start;
    for (int r = 0; r < rows && !L->hit; r++) {
        if (r >= 2) bs *= 2;
        if (bs > maxd) return -1;                                 /* indirect rows: not used by these files */
        for (int c = 0; c < width && !L->hit; c++, p += 8) {
            NEED(p, 8);
            const uint64_t ca = le(F->b + p, 8);
            if (ca != ~0ull && scan_block(F, ca, bs, hdr, L)) return -1;
        }
    }
    return 0;
}
/* find name in a v1 group B-tree (node type 0) */
static int group_find(const img *F, uint64_t node, const uint8_t *heap, uint64_t hn, const char *name, uint64_t *ohdr, int depth)
{
    NEED(node, 24);
    const uint8_t *t = F->b + node;
    if (memcmp(t, "TREE", 4) || t[4] != 0 || depth > 16) return -1;
    const int lvl = t[5], n = (int)le(t + 6, 2);
    NEED(node, 24 + (uint64_t)(2 * n + 1) * 8);
    for (int i = 0; i < n; i++) {
        const uint64_t child = le(t + 24 + 8 + 16 * (uint64_t)i, 8);
        if (lvl) {
            if (!group_find(F, child, heap, hn, name, ohdr, depth + 1)) return 0;
            continue;
        }
        NEED(child, 8);
        const uint8_t *s = F->b + child;
        if (memcmp(s, "SNOD", 4)) return -1;
        const int ns = (int)le(s + 6, 2);
        NEED(child, 8 + (uint64_t)ns * 40);
        for (int j = 0; j < ns; j++) {
            const uint8_t *e = s + 8 + 40 * j;
            const uint64_t no = le(e, 8);
            if (no < hn && !strncmp((const char *)heap + no, name, hn - no) && strlen(name) < hn - no) {
                *ohdr = le(e + 8, 8);
                return 0;
            }
        }
    }
    return -1;
}
static int child_of(const img *F, uint64_t ohdr, const char *name, uint64_t *out)
{
    look L = {F, name, 0, ~0ull, ~0ull, ~0ull, 0};
    if (messages(F, ohdr, sym_msg, &L)) return -1;
    if (L.hit) return *out = L.found, 0;
    if (L.fheap != ~0ull) return dense_find(F, &L) || !L.hit ? -1 : (*out = L.found, 0);
    if (L.btree == ~0ull) return -1;
    NEED(L.heap, 32);
    const uint8_t *h = F->b + L.heap;
    if (memcmp(h, "HEAP", 4)) return -1;
    const uint64_t hn = le(h + 8, 8), ha = le(h + 24, 8);
    NEED(ha, hn);
    return group_find(F, L.btree, F->b + ha, hn, name, out, 0);
}

typedef struct { h5ds *D; uint64_t btree; int lay, filt, cls, nfilt, fid[8]; const uint8_t *base; } dsinfo;
static int ds_msg(void *u, int t, const uint8_t *d, uint64_t sz)
{
    dsinfo *I = u;
    h5ds *D = I->D;
    if (t == 0x1) {                                           /* dataspace v1 / v2 */
        const int v = d[0], nd = d[1], o = v == 1 ? 8 : 4;
        if (nd > 4 || sz < (uint64_t)o + 8 * nd) return -1;
        D->ndim = nd;
        for (int i = 0; i < nd; i++) D->dim[i] = le(d + o + 8 * i, 8);
    } else if (t == 0x3) {                                    /* datatype: fixed point (class 0) or IEEE float (class 1) */
        I->cls = d[0] & 15;
        if ((I->cls != 0 && I->cls != 1) || (d[1] & 1)) return -1;   /* little endian */
        D->esize = (int)le(d + 4, 4), D->sign = I->cls == 0 ? d[1] >> 3 & 1 : 1;
        if (I->cls == 1 && D->esize != 4 && D->esize != 8) return -1;
    } else if (t == 0x8) {                                    /* layout v3: contiguous or chunked */
        if (d[0] != 3) return -1;
        I->lay = d[1];
        if (d[1] == 0) D->addr = (uint64_t)(d + 4 - I->base), D->csize = le(d + 2, 2);
        else if (d[1] == 1) D->addr = le(d + 2, 8), D->csize = le(d + 10, 8);
        else if (d[1] == 2) {
            const int nd = d[2];
            if (nd > 5) return -1;
            I->btree = le(d + 3, 8);
            for (int i = 0; i < nd; i++) D->chunk[i] = (uint32_t)le(d + 11 + 4 * i, 4);
        } else return -1;
    } else if (t == 0xB) {                                    /* filter pipeline v1 / v2: the filter ids */
        I->filt = 1;
        const int v = d[0], nf = d[1];
        uint64_t p = v == 1 ? 8 : 2;
        for (int i = 0; i < nf && i < 8; i++) {
            if (p + 6 > sz) return -1;
            const int id = (int)le(d + p, 2);
            uint64_t q = p + 2, nl = 0;
            if (v == 1 || id >= 256) nl = le(d + q, 2), q += 2;
            const uint64_t ncv = le(d + q + 2, 2);
            q += 4;
            if (v == 1) nl = (nl + 7) & ~7ull;
            q += nl + 4 * ncv;
            if (v == 1 && (ncv & 1)) q += 4;
            I->fid[I->nfilt++] = id;
            p = q;
        }
    }
    return 0;
}
/* collect chunk addresses of a chunk B-tree (node type 1) whose chunks span all dims but the first (one chunk per frame) */
static int chunks(const img *F, uint64_t node, h5ds *D, int depth)
{
    NEED(node, 24);
    const uint8_t *t = F->b + node;
    if (memcmp(t, "TREE", 4) || t[4] != 1 || depth > 32) return -1;
    const int lvl = t[5], n = (int)le(t + 6, 2), ks = 8 + 8 * (D->ndim + 1);
    NEED(node, 24 + (uint64_t)n * (ks + 8) + ks);
    for (int i = 0; i < n; i++) {
        const uint8_t *k = t + 24 + (uint64_t)i * (ks + 8);
        const uint64_t child = le(k + ks, 8);
        if (lvl) {
            if (chunks(F, child, D, depth + 1)) return -1;
            continue;
        }
        const uint64_t f0 = le(k + 8, 8), sz = le(k, 4);
        if (!D->chunk[0] || le(k + 4, 4) || f0 % D->chunk[0] || f0 >= D->dim[0] || sz != D->csize) return -1;   /* filtered or odd chunk */
        for (uint64_t f = f0; f < f0 + D->chunk[0] && f < D->dim[0]; f++) D->frame[f] = child + (f - f0) * (sz / D->chunk[0]);
    }
    return 0;
}

static int open_path(const img *F, const char *path, uint64_t *out)
{
    const uint8_t *b = F->b;
    if (F->n < 96 || memcmp(b, "\x89HDF\r\n\x1a\n", 8) || b[8] != 0 || b[13] != 8 || b[14] != 8) return -1;
    uint64_t o = le(b + 56 + 8, 8);
    char nm[256];
    for (const char *p = path; *p;) {
        while (*p == '/') p++;
        const size_t k = strcspn(p, "/");
        if (!k) break;
        if (k >= sizeof nm) return -1;
        memcpy(nm, p, k), nm[k] = 0, p += k;
        if (child_of(F, o, nm, &o)) return -1;
    }
    *out = o;
    return 0;
}

int h5_int(const uint8_t *b, uint64_t n, const char *path, int64_t *v)
{
    img Fi = {b, n}, *F = &Fi;
    static thread_local h5ds D;
    memset(&D, 0, sizeof D);
    uint64_t o;
    dsinfo I = {.D = &D, .btree = ~0ull, .lay = -1, .base = b};
    if (open_path(F, path, &o) || messages(F, o, ds_msg, &I) || I.filt || I.cls || (I.lay != 0 && I.lay != 1) || D.esize < 1 || D.esize > 8) return -1;
    for (int i = 0; i < D.ndim; i++)
        if (D.dim[i] != 1) return -1;
    NEED(D.addr, (uint64_t)D.esize);
    *v = (int64_t)le(b + D.addr, D.esize);
    if (D.sign && D.esize < 8 && *v >> (8 * D.esize - 1)) *v -= (int64_t)1 << 8 * D.esize;
    return 0;
}

int h5_dataset(const uint8_t *b, uint64_t n, const char *path, h5ds *D)
{
    img Fi = {b, n}, *F = &Fi;
    memset(D, 0, sizeof *D);
    uint64_t o;
    if (open_path(F, path, &o)) return -1;
    dsinfo I = {.D = D, .btree = ~0ull, .base = b};
    if (messages(F, o, ds_msg, &I) || I.filt || I.cls || !D->ndim || !D->esize) return -1;
    uint64_t fb = (uint64_t)D->esize;
    for (int i = 1; i < D->ndim; i++) fb *= D->dim[i];
    D->fbytes = fb;
    if (D->dim[0] > H5_MAXF) return -1;
    if (I.lay == 1) {
        for (uint64_t f = 0; f < D->dim[0]; f++) D->frame[f] = D->addr + f * fb;
    } else {
        for (int i = 1; i < D->ndim; i++)
            if (D->chunk[i] != D->dim[i]) return -1;
        if ((int)D->chunk[D->ndim] != D->esize) return -1;
        D->csize = fb * D->chunk[0];
        for (uint64_t f = 0; f < D->dim[0]; f++) D->frame[f] = ~0ull;   /* unallocated */
        if (chunks(F, I.btree, D, 0)) return -1;
    }
    for (uint64_t f = 0; f < D->dim[0]; f++) D->ok[f] = D->frame[f] != ~0ull && D->frame[f] <= n && fb <= n - D->frame[f];
    return 0;
}

/* collect every chunk of a chunk B-tree: (logical offset along dim 0 in elements, address, stored size, filter mask) */
typedef struct { uint64_t off, addr, size; uint32_t mask; } chunkref;
static int all_chunks(const img *F, uint64_t node, int ndim, chunkref *c, int *nc, int cap, int depth)
{
    NEED(node, 24);
    const uint8_t *t = F->b + node;
    if (memcmp(t, "TREE", 4) || t[4] != 1 || depth > 32) return -1;
    const int lvl = t[5], n = (int)le(t + 6, 2), ks = 8 + 8 * (ndim + 1);
    NEED(node, 24 + (uint64_t)n * (ks + 8) + ks);
    for (int i = 0; i < n; i++) {
        const uint8_t *k = t + 24 + (uint64_t)i * (ks + 8);
        const uint64_t child = le(k + ks, 8);
        if (lvl) {
            if (all_chunks(F, child, ndim, c, nc, cap, depth + 1)) return -1;
            continue;
        }
        if (*nc >= cap) return -1;
        c[*nc].off = le(k + 8, 8), c[*nc].addr = child, c[*nc].size = le(k, 4), c[*nc].mask = (uint32_t)le(k + 4, 4);
        (*nc)++;
    }
    return 0;
}
static double elem(const uint8_t *p, int cls, int es, int sign)
{
    if (cls == 1) {
        if (es == 4) { float f; memcpy(&f, p, 4); return f; }
        double d; memcpy(&d, p, 8); return d;
    }
    uint64_t v = le(p, es);
    if (sign && es < 8 && v >> (8 * es - 1)) return (double)((int64_t)v - ((int64_t)1 << 8 * es));
    return sign ? (double)(int64_t)v : (double)v;
}
double *h5_read(const uint8_t *b, uint64_t n, const char *path, uint64_t *count)
{
    img Fi = {b, n}, *F = &Fi;
    h5ds *D = calloc(1, sizeof *D);
    uint64_t o;
    dsinfo I = {.D = D, .btree = ~0ull, .lay = -1, .base = b};
    double *out = nullptr;
    uint8_t *raw = nullptr, *tmp = nullptr;
    chunkref *c = nullptr;
    if (!D || open_path(F, path, &o) || messages(F, o, ds_msg, &I) || !D->esize) goto fail;
    uint64_t N = 1, bytes;
    for (int i = 0; i < D->ndim; i++)
        if (__builtin_mul_overflow(N, D->dim[i], &N)) goto fail;
    if (__builtin_mul_overflow(N, (uint64_t)D->esize, &bytes)) goto fail;
    if (bytes > n * 64 + (1u << 20)) goto fail;   /* implausible for this file */
    raw = malloc(bytes + 1);
    if (!raw) goto fail;
    if (I.lay == 0 || I.lay == 1) {
        if (I.filt || D->csize < bytes || D->addr > n || bytes > n - D->addr) goto fail;
        memcpy(raw, b + D->addr, bytes);
    } else if (I.lay == 2) {
        if (D->ndim != 1) goto fail;   /* chunked: 1-D arrays only (motor and counter arrays) */
        for (int i = 0; i < I.nfilt; i++)
            if (I.fid[i] != 1 && I.fid[i] != 2) goto fail;   /* deflate and shuffle */
        const uint64_t ce = D->chunk[0], cb = ce * (uint64_t)D->esize;
        if (!ce || D->dim[0] / ce > (1u << 24)) goto fail;
        const int cap = (int)(D->dim[0] / ce) + 2;
        c = malloc(sizeof *c * (size_t)cap);
        tmp = malloc(2 * cb + 2);
        int nc = 0;
        if (!c || !tmp || !ce || all_chunks(F, I.btree, 1, c, &nc, cap, 0)) goto fail;
        memset(raw, 0, bytes);
        for (int k = 0; k < nc; k++) {
            if (c[k].addr > n || c[k].size > n - c[k].addr || c[k].off >= D->dim[0]) goto fail;
            const uint8_t *src = b + c[k].addr;
            uint8_t *buf = raw + c[k].off * (uint64_t)D->esize;
            const uint64_t want = (D->dim[0] - c[k].off < ce ? D->dim[0] - c[k].off : ce) * (uint64_t)D->esize;
            uint64_t got = c[k].size;
            const uint8_t *cur = src;
            for (int f = I.nfilt - 1; f >= 0; f--) {   /* filters undone in reverse order, ping-pong between two buffers */
                if (c[k].mask >> f & 1) continue;
                uint8_t *dec = cur == tmp ? tmp + cb + 1 : tmp;
                if (I.fid[f] == 1) {
                    uLongf dl = (uLongf)cb;
                    if (uncompress(dec, &dl, cur, (uLong)got) != Z_OK) goto fail;
                    got = dl;
                } else {                                /* shuffle: byte planes back to elements */
                    if (got > cb) goto fail;            /* a stored chunk larger than the buffer half (shuffle undone first) */
                    const int es = D->esize;
                    const uint64_t ne = got / es;
                    for (uint64_t e = 0; e < ne; e++)
                        for (int j = 0; j < es; j++) dec[e * es + j] = cur[j * ne + e];
                }
                cur = dec;
            }
            if (got < want) goto fail;
            memcpy(buf, cur, want);
        }
    } else goto fail;
    out = malloc(sizeof *out * (N ? N : 1));
    if (!out) goto fail;
    for (uint64_t i = 0; i < N; i++) out[i] = elem(raw + i * D->esize, I.cls, D->esize, D->sign);
    *count = N;
fail:
    free(D), free(raw), free(tmp), free(c);
    return out;
}
int h5_double(const uint8_t *b, uint64_t n, const char *path, double *v)
{
    uint64_t k = 0;
    double *a = h5_read(b, n, path, &k);
    const int ok = a && k == 1;
    if (ok) *v = a[0];
    free(a);
    return ok ? 0 : -1;
}

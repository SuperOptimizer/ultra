/* ultra proj / unproj / pcodec: raw projection acquisitions (ESRF BLISS HDF5) from the open-data bucket into pcodec containers, back to
   HDF5, and the codec measurement (docs/PCODEC.md) */
#include "h5.h"
#include "pcodec.h"
#include "ultra.h"
#include <curl/curl.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>
#include <zlib.h>
#include <zstd.h>

static const char *BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com";
static const char *DET = "/entry_0000/instrument/det3/data";
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

/* ---------------- MD5 (RFC 1321) and the S3 ETag ---------------- */
static const uint32_t MK[64] = {
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1,
    0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453,
    0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942,
    0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05,
    0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d,
    0x85845dd1, 0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391};
static const uint8_t MR[16] = {7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21};
static void md5_block(uint32_t h[4], const uint8_t *p)
{
    uint32_t w[16], a = h[0], b = h[1], c = h[2], d = h[3];
    memcpy(w, p, 64);
    for (int i = 0; i < 64; i++) {
        const int r = i >> 4;
        const uint32_t f = r == 0 ? (b & c) | (~b & d) : r == 1 ? (d & b) | (~d & c) : r == 2 ? b ^ c ^ d : c ^ (b | ~d);
        const int g = r == 0 ? i : r == 1 ? (5 * i + 1) & 15 : r == 2 ? (3 * i + 5) & 15 : (7 * i) & 15, s = MR[r * 4 + (i & 3)];
        const uint32_t x = a + f + MK[i] + w[g], t = d;
        d = c, c = b, b += x << s | x >> (32 - s), a = t;
    }
    h[0] += a, h[1] += b, h[2] += c, h[3] += d;
}
static void md5(const uint8_t *p, size_t n, uint8_t out[16])
{
    uint32_t h[4] = {0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476};
    size_t i = 0;
    for (; i + 64 <= n; i += 64) md5_block(h, p + i);
    uint8_t t[128] = {};
    const size_t r = n - i, k = r < 56 ? 64 : 128;
    const uint64_t bits = (uint64_t)n * 8;
    memcpy(t, p + i, r), t[r] = 0x80, memcpy(t + k - 8, &bits, 8);
    md5_block(h, t);
    if (k == 128) md5_block(h, t + 64);
    memcpy(out, h, 16);
}
/* the ETag S3 gives an object of n bytes: MD5, or for an etag ending "-N" the MD5 of the N part MD5s, parts of a whole number of MiB
   (8 MiB, the AWS clients' default, tried first) */
static int etag_ok(const uint8_t *p, size_t n, const char *etag)
{
    const char *dash = strchr(etag, '-');
    const int parts = dash ? atoi(dash + 1) : 0;
    char hex[33];
    uint8_t d[16];
    for (int mib = 8, tries = 0; tries < 64; tries++, mib = tries) {
        const size_t part = (size_t)mib << 20;
        if (parts && (mib < 1 || (n + part - 1) / part != (size_t)parts)) continue;
        if (!parts) md5(p, n, d);
        else {
            uint8_t *cat = malloc((size_t)parts * 16);
            for (int i = 0; i < parts; i++) md5(p + (size_t)i * part, (size_t)(i + 1) * part <= n ? part : n - (size_t)i * part, cat + 16 * i);
            md5(cat, (size_t)parts * 16, d);
            free(cat);
        }
        for (int i = 0; i < 16; i++) snprintf(hex + 2 * i, 3, "%02x", d[i]);
        if (!strncmp(hex, etag, 32)) return 1;
        if (!parts) return 0;
    }
    return 0;
}

/* ---------------- HTTP: anonymous GET into a buffer ---------------- */
typedef struct { uint8_t *b; size_t n, cap; int grow; } sinkbuf;
static size_t sink(char *p, size_t sz, size_t nm, void *u)
{
    sinkbuf *o = u;
    const size_t k = sz * nm;
    if (o->n + k > o->cap) {
        if (!o->grow) return 0;   /* more bytes than the listing said: abort the transfer */
        size_t c = (o->n + k) * 2;
        uint8_t *nb = realloc(o->b, c);
        if (!nb) return 0;
        o->b = nb, o->cap = c;
    }
    memcpy(o->b + o->n, p, k), o->n += k;
    return k;
}
static pthread_once_t curl_once = PTHREAD_ONCE_INIT;
static void curl_init(void) { curl_global_init(CURL_GLOBAL_DEFAULT); }
/* GET url; size >= 0: exactly that many bytes into a buffer of that size; size < 0: any length. Returns the length or -1. */
static int64_t get(const char *url, int64_t size, uint8_t **out)
{
    pthread_once(&curl_once, curl_init);
    CURL *c = curl_easy_init();
    if (!c) return -1;
    int64_t r = -1;
    for (int attempt = 0; attempt < 6 && r < 0; attempt++) {
        sinkbuf o = {size >= 0 ? malloc((size_t)size + 1) : malloc(1 << 16), 0, size >= 0 ? (size_t)size : 1 << 16, size < 0};
        curl_easy_reset(c);
        curl_easy_setopt(c, CURLOPT_URL, url);
        curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, sink);
        curl_easy_setopt(c, CURLOPT_WRITEDATA, &o);
        curl_easy_setopt(c, CURLOPT_USERAGENT, "curl");
        curl_easy_setopt(c, CURLOPT_CONNECTTIMEOUT, 30L);
        curl_easy_setopt(c, CURLOPT_LOW_SPEED_TIME, 60L);
        curl_easy_setopt(c, CURLOPT_LOW_SPEED_LIMIT, 16384L);
        curl_easy_setopt(c, CURLOPT_NOSIGNAL, 1L);
        const CURLcode e = curl_easy_perform(c);
        long st = 0;
        curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &st);
        if (e == CURLE_OK && st == 200 && (size < 0 || (int64_t)o.n == size)) *out = o.b, r = (int64_t)o.n;
        else {
            free(o.b);
            fprintf(stderr, "proj: GET %s: %s (HTTP %ld), attempt %d\n", url, curl_easy_strerror(e), st, attempt + 1);
            if (st == 403 || st == 404) break;
            nanosleep(&(struct timespec){.tv_sec = 1L << attempt}, nullptr);
        }
    }
    curl_easy_cleanup(c);
    return r;
}

/* ---------------- listing ---------------- */
typedef struct { char *key; int64_t size; char etag[48]; } obj;
static char *xml_field(const char *s, const char *e, const char *tag, char *out, size_t cap)
{
    char a[64], b[64];
    snprintf(a, sizeof a, "<%s>", tag), snprintf(b, sizeof b, "</%s>", tag);
    const char *p = strstr(s, a);
    if (!p || p > e) return nullptr;
    p += strlen(a);
    const char *q = strstr(p, b);
    if (!q || q > e) return nullptr;
    size_t k = 0;
    for (; p < q && k + 1 < cap; p++) {   /* unescape the five XML entities */
        static const char *ent[5][2] = {{"&amp;", "&"}, {"&quot;", "\""}, {"&lt;", "<"}, {"&gt;", ">"}, {"&apos;", "'"}};
        int hit = 0;
        for (int i = 0; i < 5 && !hit; i++)
            if (!strncmp(p, ent[i][0], strlen(ent[i][0]))) out[k++] = ent[i][1][0], p += strlen(ent[i][0]) - 1, hit = 1;
        if (!hit) out[k++] = *p;
    }
    out[k] = 0;
    return out;
}
static void urlenc(const char *s, char *o, size_t cap, int slash)
{
    size_t k = 0;
    for (; *s && k + 4 < cap; s++) {
        const unsigned char c = (unsigned char)*s;
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || strchr("-_.~", c) || (slash && c == '/')) o[k++] = (char)c;
        else k += (size_t)snprintf(o + k, cap - k, "%%%02X", c);
    }
    o[k] = 0;
}
static int list(const char *prefix, obj **out)
{
    int n = 0, cap = 0;
    char token[2048] = "", url[8192], ep[2048], et[2048];
    for (;;) {
        urlenc(prefix, ep, sizeof ep, 0), urlenc(token, et, sizeof et, 0);
        snprintf(url, sizeof url, "%s/?list-type=2&prefix=%s%s%s", BUCKET, ep, *token ? "&continuation-token=" : "", et);
        uint8_t *b;
        const int64_t len = get(url, -1, &b);
        if (len < 0) return -1;
        b[len] = 0;
        const char *s = (const char *)b;
        char tmp[2048];
        for (const char *p = strstr(s, "<Contents>"); p; p = strstr(p + 1, "<Contents>")) {
            const char *e = strstr(p, "</Contents>");
            if (!e) break;
            if (n == cap) *out = realloc(*out, sizeof(obj) * (cap = cap ? 2 * cap : 1024));
            obj *o = &(*out)[n];
            if (!xml_field(p, e, "Key", tmp, sizeof tmp)) continue;
            o->key = strdup(tmp);
            o->size = xml_field(p, e, "Size", tmp, sizeof tmp) ? atoll(tmp) : -1;
            xml_field(p, e, "ETag", tmp, sizeof tmp);
            snprintf(o->etag, sizeof o->etag, "%s", tmp + (tmp[0] == '"'));
            if (strchr(o->etag, '"')) *strchr(o->etag, '"') = 0;
            n++;
        }
        const int more = strstr(s, "<IsTruncated>true</IsTruncated>") != nullptr;
        if (!more || !xml_field(s, s + len, "NextContinuationToken", token, sizeof token)) {
            free(b);
            return n;
        }
        free(b);
    }
}

/* ---------------- container ----------------
   "UPF1" | u32 text bytes | text ("key value" lines: source, size, etag, kind, step) | u64 skeleton bytes | skeleton: zstd of the source
   file with the frames' bytes cut out (kind file: the whole file) | u32 n | u64 frame offset[n] | u32 CRC-32 of each source frame[n] |
   u64 stream bytes | pcodec stream | u32 CRC-32 of everything before | "UPFE" */
typedef struct { uint8_t *b; size_t n, cap; } wbuf;
static void put(wbuf *w, const void *p, size_t k)
{
    if (w->n + k > w->cap) w->b = realloc(w->b, w->cap = (w->n + k) * 2);
    memcpy(w->b + w->n, p, k), w->n += k;
}
static void put32(wbuf *w, uint32_t v) { put(w, &v, 4); }
static void put64(wbuf *w, uint64_t v) { put(w, &v, 8); }
static int cmpu64(const void *a, const void *b) { const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return (x > y) - (x < y); }

enum { K_FILE, K_DARK, K_FLAT, K_PROJ };
static const char *KIND[] = {"file", "dark", "flat", "proj"};
/* pack one source object; step < 0: lossless pcodec for its frames; a file that is not a detector file is stored whole */
static int pack(const obj *o, const uint8_t *b, int kind, float step, const pc_noise *m, wbuf *w, double *t_enc)
{
    static thread_local h5ds D;
    const int det = kind != K_FILE && !h5_dataset(b, (uint64_t)o->size, DET, &D) && D.ndim == 3 && D.esize == 2 && D.dim[0] >= 1;
    int ok = det;
    for (uint64_t f = 0; ok && f < D.dim[0]; f++) ok = D.ok[f] && D.frame[f] % 2 == 0;
    if (!ok) kind = K_FILE;
    const int n = ok ? (int)D.dim[0] : 0;
    const float st = kind == K_PROJ && step > 0 ? step : 0;
    char text[4096];
    const int tl = snprintf(text, sizeof text, "source %s\nsize %ld\netag %s\nkind %s\nstep %g\n", o->key, (long)o->size, o->etag, KIND[kind], st);
    w->n = 0;
    put(w, "UPF1", 4), put32(w, (uint32_t)tl), put(w, text, (size_t)tl);
    /* skeleton */
    uint64_t *off = malloc(sizeof(uint64_t) * (n + 1));
    for (int f = 0; f < n; f++) off[f] = D.frame[f];
    qsort(off, (size_t)n, 8, cmpu64);
    uint8_t *sk = malloc((size_t)o->size + 1);
    size_t sl = 0, a = 0;
    for (int f = 0; f <= n; f++) {
        const size_t e = f < n ? off[f] : (size_t)o->size;
        memcpy(sk + sl, b + a, e - a), sl += e - a, a = f < n ? e + D.fbytes : a;
    }
    const size_t zc = ZSTD_compressBound(sl);
    uint8_t *z = malloc(zc);
    const size_t zl = ZSTD_compress(z, zc, sk, sl, 19);
    if (ZSTD_isError(zl)) return free(off), free(sk), free(z), -1;
    put64(w, zl), put(w, z, zl), free(z), free(sk), free(off);
    put32(w, (uint32_t)n);
    for (int f = 0; f < n; f++) put64(w, D.frame[f]);
    for (int f = 0; f < n; f++) put32(w, (uint32_t)crc32(0, b + D.frame[f], (uInt)D.fbytes));
    if (n) {
        const uint16_t **fp = malloc(sizeof *fp * n);
        for (int f = 0; f < n; f++) fp[f] = (const uint16_t *)(b + D.frame[f]);
        const int H = (int)D.dim[1], W = (int)D.dim[2];
        uint8_t *e = malloc(pc_bound(H, W, n));
        const double t0 = now();
        const size_t el = pc_encode(fp, n, H, W, st, m, e);
        *t_enc += now() - t0;
        put64(w, el), put(w, e, el), free(e), free(fp);
    } else put64(w, 0);
    put32(w, (uint32_t)crc32(0, w->b, (uInt)w->n)), put(w, "UPFE", 4);
    return kind;
}
/* the text value of key in a container */
static int field(const uint8_t *c, size_t n, const char *key, char *out, size_t cap)
{
    if (n < 8 || memcmp(c, "UPF1", 4)) return -1;
    uint32_t tl;
    memcpy(&tl, c + 4, 4);
    if (tl > n - 8) return -1;
    const size_t kl = strlen(key);
    for (const char *p = (const char *)c + 8, *e = p + tl; p < e;) {
        const char *nl = memchr(p, '\n', (size_t)(e - p));
        if (!nl) break;
        if ((size_t)(nl - p) > kl && !strncmp(p, key, kl) && p[kl] == ' ') {
            snprintf(out, cap, "%.*s", (int)(nl - p - (ptrdiff_t)kl - 1), p + kl + 1);
            return 0;
        }
        p = nl + 1;
    }
    return -1;
}
static int container_ok(const uint8_t *c, size_t n) { uint32_t v; return n >= 16 && !memcmp(c + n - 4, "UPFE", 4) && (memcpy(&v, c + n - 8, 4), v == (uint32_t)crc32(0, c, (uInt)(n - 8))); }
/* rebuild the source file (out != nullptr) or only check the container (out == nullptr); *lossless = every frame matched its stored
   CRC (then the rebuilt bytes are the source's). f32 != nullptr: also the frames' float decode (the cell values a reconstruction should
   read; for lossy frames the u16 in the rebuilt file are those values rounded), *nfr frames of *fh x *fw in dataset order. 0 ok, -1 corrupt */
static int unpack(const uint8_t *c, size_t n, uint8_t **out, size_t *on, int *lossless, float **f32, uint32_t *nfr, int *fh, int *fw)
{
    char v[64];
    if (!container_ok(c, n) || field(c, n, "size", v, sizeof v)) return -1;
    const size_t size = (size_t)atoll(v);
    uint32_t tl, nf;
    uint64_t zl, el;
    memcpy(&tl, c + 4, 4);
    size_t p = 8 + tl;
    memcpy(&zl, c + p, 8), p += 8;
    if (zl > n - p) return -1;
    const uint8_t *z = c + p;
    const unsigned long long sl = ZSTD_getFrameContentSize(z, zl);
    if (sl == ZSTD_CONTENTSIZE_ERROR || sl == ZSTD_CONTENTSIZE_UNKNOWN || sl > size) return -1;
    p += zl;
    memcpy(&nf, c + p, 4), p += 4;
    if ((uint64_t)nf * 12 + 8 > n - p) return -1;
    const uint8_t *offs = c + p, *crcs = c + p + (size_t)nf * 8;
    p += (size_t)nf * 12;
    memcpy(&el, c + p, 8), p += 8;
    int H = 0, W = 0, nn = 0, rc = -1;
    float st;
    if (nf && (el > n - p || pc_info(c + p, el, &H, &W, &nn, &st) || nn != (int)nf)) return -1;
    const size_t fb = (size_t)H * W * 2;
    if (sl + nf * fb != size) return -1;
    uint8_t *sk = out ? malloc(sl + 1) : nullptr, *f = out ? malloc(size + 1) : nullptr;
    uint16_t *fr = nf ? malloc(fb * nf) : nullptr;
    float *fl = nullptr;
    uint64_t *o = malloc(8 * (size_t)nf + 8), *so = malloc(8 * (size_t)nf + 8);
    memcpy(o, offs, 8 * (size_t)nf), memcpy(so, o, 8 * (size_t)nf);
    qsort(so, nf, 8, cmpu64);
    if ((out && ZSTD_decompress(sk, sl, z, zl) != sl) || (nf && pc_decode(c + p, el, nn, f32 ? (fl = malloc(fb * 2 * nf)) : nullptr, fr))) goto done;
    for (uint32_t i = 0; i < nf; i++)
        if (so[i] + fb > size || (i && so[i] < so[i - 1] + fb)) goto done;
    *lossless = 1;
    for (uint32_t i = 0; i < nf; i++) {
        uint32_t want;
        memcpy(&want, crcs + 4 * i, 4);
        *lossless &= want == (uint32_t)crc32(0, (const uint8_t *)(fr + (size_t)i * fb / 2), (uInt)fb);
    }
    if (out) {
        size_t a = 0, s = 0;   /* skeleton runs between the frames, then each frame at its offset */
        for (uint32_t i = 0; i <= nf; i++) {
            const size_t e = i < nf ? so[i] : size;
            memcpy(f + a, sk + s, e - a), s += e - a, a = e + fb;
        }
        for (uint32_t i = 0; i < nf; i++) memcpy(f + o[i], fr + (size_t)i * fb / 2, fb);
        *out = f, *on = size, f = nullptr;
    }
    if (f32) *f32 = fl, *nfr = nf, *fh = H, *fw = W, fl = nullptr;
    rc = 0;
done:
    free(sk), free(f), free(fr), free(o), free(so), free(fl);
    return rc;
}
static int write_file(const char *path, const uint8_t *b, size_t n)
{
    char tmp[4200], dir[4200];
    snprintf(dir, sizeof dir, "%s", path);
    for (char *s = strchr(dir + 1, '/'); s; s = strchr(s + 1, '/')) *s = 0, mkdir(dir, 0775), *s = '/';
    snprintf(tmp, sizeof tmp, "%s.tmp%d", path, (int)gettid());
    FILE *f = fopen(tmp, "wb");
    int bad = !f || fwrite(b, 1, n, f) != n;
    bad |= f && fclose(f);
    if (bad || rename(tmp, path)) return unlink(tmp), -1;
    return 0;
}
static uint8_t *read_file(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    fseeko(f, 0, SEEK_END);
    *n = (size_t)ftello(f);
    fseeko(f, 0, SEEK_SET);
    uint8_t *b = malloc(*n + 1);
    if (fread(b, 1, *n, f) != *n) free(b), b = nullptr;
    fclose(f);
    return b;
}

/* ---------------- ingest ---------------- */
typedef struct { char dir[1024]; int kind[64]; pc_noise m; int have_m; } acq;   /* kind by scan number */
typedef struct {
    obj *o;
    int no, nacq, *job, nj, limit;
    acq *A;
    int *acq_of, *scan_of;
    const char *prefix, *out;
    float step;
    _Atomic int next, stop, nfail;
    _Atomic int64_t in, outb, done;
    int64_t had, max_out;   /* bytes of containers already under --out (resumed runs), the output budget (0: none) */
    double min_free;        /* stop taking files when the output file system's free fraction falls below this */
    int fail[256];
    pthread_mutex_t mu;
    double t0;
} ingest;
static void out_path(const ingest *G, const obj *o, char *p, size_t cap) { snprintf(p, cap, "%s/%s.upc", G->out, o->key + strlen(G->prefix)); }
static int done_already(const ingest *G, const obj *o)
{
    /* the header's ETag and the end marker; a full check (every CRC) is what unproj does */
    char p[4200], e[64];
    uint8_t h[4096], t[4];
    out_path(G, o, p, sizeof p);
    FILE *f = fopen(p, "rb");
    if (!f) return 0;
    const size_t n = fread(h, 1, sizeof h, f);
    const int ok = !fseeko(f, -4, SEEK_END) && fread(t, 1, 4, f) == 4 && !memcmp(t, "UPFE", 4) && !field(h, n, "etag", e, sizeof e) && !strcmp(e, o->etag);
    const int64_t sz = ok ? (int64_t)ftello(f) : 0;
    fclose(f);
    ((ingest *)G)->had += sz;
    return ok;
}
/* fetch, verify, pack, write one object; keep (or nullptr): hand the verified source bytes back */
static int one(ingest *G, int i, uint8_t **keep)
{
    obj *o = &G->o[i];
    char url[8192], ek[4096], p[4200];
    urlenc(o->key, ek, sizeof ek, 1);
    snprintf(url, sizeof url, "%s/%s", BUCKET, ek);
    const double t0 = now();
    uint8_t *b;
    if (get(url, o->size, &b) != o->size) return fprintf(stderr, "proj: %s: download failed\n", o->key), -1;
    const double t1 = now();
    if (!etag_ok(b, (size_t)o->size, o->etag)) return fprintf(stderr, "proj: %s: ETag mismatch\n", o->key), free(b), -1;
    const int a = G->acq_of[i], sc = G->scan_of[i];
    int kind = sc < 0 ? K_FILE : sc < 64 && a >= 0 ? G->A[a].kind[sc] : K_PROJ;
    if (kind == K_PROJ && (a < 0 || !G->A[a].have_m)) kind = K_FLAT;   /* no noise model: store losslessly */
    wbuf w = {};
    double te = 0;
    kind = pack(o, b, kind, G->step, a >= 0 ? &G->A[a].m : nullptr, &w, &te);
    /* verify by decoding: lossless frames must match their CRCs */
    int ll = 0;
    const int bad = kind < 0 || unpack(w.b, w.n, nullptr, nullptr, &ll, nullptr, nullptr, nullptr, nullptr) || (kind != K_PROJ && !ll);
    out_path(G, o, p, sizeof p);
    if (bad || write_file(p, w.b, w.n)) {
        fprintf(stderr, "proj: %s: %s\n", o->key, bad ? "round trip failed" : "write failed");
        free(w.b), free(b);
        return -1;
    }
    G->in += o->size, G->outb += (int64_t)w.n, G->done++;
    pthread_mutex_lock(&G->mu);
    const double el = now() - G->t0;
    printf("%s %s %.1f MB -> %.1f MB (%.2fx) fetch %.1f s (%.1f MB/s) encode %.1f s | total %ld files %.2f GB in %.0f s = %.1f MB/s\n", KIND[kind], o->key + strlen(G->prefix),
           o->size / 1e6, w.n / 1e6, (double)o->size / w.n, t1 - t0, o->size / 1e6 / (t1 - t0), te, (long)G->done, G->in / 1e9, el, G->in / 1e6 / el);
    fflush(stdout);
    pthread_mutex_unlock(&G->mu);
    free(w.b);
    if (keep) *keep = b;
    else free(b);
    return 0;
}
/* the guards, before each file: the output budget (with one source's size per stream in flight as the bound of what is still being
   written) and the free space of the output file system. Either stops the run; nothing is skipped. */
static int guard(ingest *G, int streams)
{
    if (G->stop) return 1;
    struct statvfs v;
    const int64_t out = G->had + G->outb + (int64_t)streams * 606767024 / 2;
    if (G->max_out && out > G->max_out) {
        if (!atomic_exchange(&G->stop, 1)) printf("STOP: output %.1f GB (with files in flight) would pass the budget %.1f GB\n", out / 1e9, G->max_out / 1e9);
        return 1;
    }
    if (!statvfs(G->out, &v) && v.f_blocks && (double)v.f_bavail / v.f_blocks < G->min_free) {
        if (!atomic_exchange(&G->stop, 1)) printf("STOP: %s has %.1f %% free, below %.1f %%\n", G->out, 100.0 * v.f_bavail / v.f_blocks, 100 * G->min_free);
        return 1;
    }
    return 0;
}
static int nstreams;
/* a failed file is retried once, then listed (and the run exits non-zero); never skipped silently */
static void one_retry(ingest *G, int i)
{
    if (!one(G, i, nullptr)) return;
    fprintf(stderr, "proj: %s: retrying once\n", G->o[i].key);
    if (!one(G, i, nullptr)) return;
    const int k = atomic_fetch_add(&G->nfail, 1);
    if (k < 256) G->fail[k] = i;
    printf("FAILED %s (twice)\n", G->o[i].key), fflush(stdout);
}
static void *worker(void *u)
{
    ingest *G = u;
    for (int k; !guard(G, nstreams) && (k = atomic_fetch_add(&G->next, 1)) < G->nj;) one_retry(G, G->job[k]);
    return nullptr;
}
static void run_jobs(ingest *G, int streams)
{
    G->next = 0, nstreams = streams;
    pthread_t th[64];
    for (int t = 0; t < streams; t++) pthread_create(&th[t], nullptr, worker, G);
    for (int t = 0; t < streams; t++) pthread_join(th[t], nullptr);
}
/* scan number of ".../scanNNNN/det3_..." (-1: not a detector file), and its acquisition directory (the key up to "/scanNNNN/") */
static int scan_of(const char *key, char *dir, size_t cap)
{
    const char *s = strstr(key, "/scan");
    if (!s || !strstr(s, "/det3_") || !strstr(key, ".h5")) return -1;
    snprintf(dir, cap, "%.*s", (int)(s - key), key);
    return atoi(s + 5);
}
static int cmd_proj(int argc, char **argv)
{
    ingest G = {.step = 1};
    int streams = 8, dry = 0, limit = -1;
    const char *only = nullptr;
    G.min_free = 0.10;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--prefix")) G.prefix = argv[i + 1];
        else if (!strcmp(argv[i], "--out")) G.out = argv[i + 1];
        else if (!strcmp(argv[i], "--streams")) streams = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--step")) G.step = (float)atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--limit")) limit = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--dry")) dry = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--only")) only = argv[i + 1];
        else if (!strcmp(argv[i], "--max-out-gb")) G.max_out = (int64_t)(atof(argv[i + 1]) * 1e9);
        else if (!strcmp(argv[i], "--min-free")) G.min_free = atof(argv[i + 1]);
        else G.prefix = nullptr, i = argc;
    }
    if (!G.prefix || !G.out || argc % 2 == 0 || streams < 1 || streams > 64 || G.step < 0) {
        fprintf(stderr, "usage: ultra proj --prefix BUCKET_PREFIX/ --out DIR [--streams 8] [--step 1] [--limit N] [--only KEY_SUBSTRING] [--max-out-gb GB] [--min-free 0.1] [--dry 1]\n");
        return 2;
    }
    pthread_mutex_init(&G.mu, nullptr);
    G.no = list(G.prefix, &G.o);
    if (G.no <= 0) return fprintf(stderr, "proj: nothing listed under %s\n", G.prefix), 1;
    int64_t tot = 0;
    G.acq_of = malloc(sizeof(int) * G.no), G.scan_of = malloc(sizeof(int) * G.no), G.job = malloc(sizeof(int) * G.no), G.A = calloc(G.no, sizeof(acq));
    for (int i = 0; i < G.no; i++) {
        char d[1024];
        tot += G.o[i].size;
        G.scan_of[i] = scan_of(G.o[i].key, d, sizeof d), G.acq_of[i] = -1;
        if (G.scan_of[i] < 0) continue;
        int a = 0;
        while (a < G.nacq && strcmp(G.A[a].dir, d)) a++;
        if (a == G.nacq) {
            snprintf(G.A[a].dir, sizeof G.A[a].dir, "%s", d), G.nacq++;
            for (int s = 0; s < 64; s++) G.A[a].kind[s] = K_PROJ;
        }
        G.acq_of[i] = a;
    }
    printf("%s: %d objects, %.3f TB, %d acquisitions; step %g sigma, %d streams\n", G.prefix, G.no, tot / 1e12, G.nacq, G.step, streams);
    if (dry) return 0;
    G.t0 = now();
    /* 1. every file that is not a detector file (the masters among them), then each acquisition's scan kinds from its master */
    G.nj = 0;
    for (int i = 0; i < G.no; i++)
        if (G.scan_of[i] < 0 && !done_already(&G, &G.o[i])) G.job[G.nj++] = i;
    run_jobs(&G, streams);
    if (G.nfail || G.stop) return printf("stopped after phase 1\n"), 1;
    for (int a = 0; a < G.nacq; a++) {
        const char *base = strrchr(G.A[a].dir, '/');
        char mk[2048], p[4200];
        snprintf(mk, sizeof mk, "%s/%s.h5", G.A[a].dir, base ? base + 1 : G.A[a].dir);
        int mi = 0;
        while (mi < G.no && strcmp(G.o[mi].key, mk)) mi++;
        if (mi == G.no) { printf("%s: no master file, every scan is treated as projections\n", G.A[a].dir); continue; }
        out_path(&G, &G.o[mi], p, sizeof p);
        size_t cn, mn;
        uint8_t *c = read_file(p, &cn), *mb = nullptr;
        int ll;
        if (!c || unpack(c, cn, &mb, &mn, &ll, nullptr, nullptr, nullptr, nullptr)) { free(c); printf("%s: master unreadable\n", G.A[a].dir); continue; }
        printf("%s: scans", G.A[a].dir);
        for (int s = 1; s < 64; s++) {
            char path[64];
            int64_t key;
            snprintf(path, sizeof path, "/%d.1/technique/image_key", s);
            if (!h5_int(mb, mn, path, &key)) G.A[a].kind[s] = key == 2 ? K_DARK : key == 1 ? K_FLAT : K_PROJ, printf(" %d:%s", s, KIND[G.A[a].kind[s]]);
        }
        printf("\n");
        free(c), free(mb);
    }
    /* 2. each acquisition's noise model from its first dark file and first flat file (both stored losslessly) */
    for (int a = 0; a < G.nacq; a++) {
        char mp[4200];
        snprintf(mp, sizeof mp, "%s/%s/noise.txt", G.out, G.A[a].dir + strlen(G.prefix));
        FILE *f = fopen(mp, "r");
        if (f) {
            G.A[a].have_m = fscanf(f, "gain %f offset %f rvar %f", &G.A[a].m.gain, &G.A[a].m.offset, &G.A[a].m.rvar) == 3;
            fclose(f);
            if (G.A[a].have_m) continue;
        }
        int pick[2] = {-1, -1};
        for (int i = 0; i < G.no; i++)
            for (int k = 0; k < 2; k++)
                if (G.acq_of[i] == a && G.scan_of[i] < 64 && G.A[a].kind[G.scan_of[i]] == (k ? K_FLAT : K_DARK) &&
                    (pick[k] < 0 || strcmp(G.o[i].key, G.o[pick[k]].key) < 0))
                    pick[k] = i;
        if (pick[0] < 0 || pick[1] < 0) { printf("%s: no dark or flat file: projections stored losslessly\n", G.A[a].dir); continue; }
        uint8_t *b[2] = {};
        static h5ds D[2];
        int ok = 1;
        for (int k = 0; k < 2 && ok; k++) ok = !one(&G, pick[k], &b[k]) && !h5_dataset(b[k], (uint64_t)G.o[pick[k]].size, DET, &D[k]);
        if (ok && D[0].dim[1] == D[1].dim[1] && D[0].dim[2] == D[1].dim[2]) {
            const int H = (int)D[0].dim[1], W = (int)D[0].dim[2], nd = (int)D[0].dim[0], nf = (int)D[1].dim[0];
            const size_t N = (size_t)H * W;
            uint16_t *dk = malloc(N * 2 * nd), *fl = malloc(N * 2 * nf);
            for (int i = 0; i < nd; i++) memcpy(dk + i * N, b[0] + D[0].frame[i], N * 2);
            for (int i = 0; i < nf; i++) memcpy(fl + i * N, b[1] + D[1].frame[i], N * 2);
            G.A[a].m = pc_measure(dk, nd, fl, nf, H, W), G.A[a].have_m = 1;
            char t[256];
            const int tl = snprintf(t, sizeof t, "gain %.6f offset %.4f rvar %.5f\n", G.A[a].m.gain, G.A[a].m.offset, G.A[a].m.rvar);
            write_file(mp, (const uint8_t *)t, (size_t)tl);
            printf("%s: noise model from %d darks and %d flats: gain %.4f ADU per photon, dark %.2f ADU, read noise %.3f ADU\n", G.A[a].dir, nd, nf, G.A[a].m.gain,
                   G.A[a].m.offset, sqrt(G.A[a].m.rvar));
            free(dk), free(fl);
        }
        free(b[0]), free(b[1]);
    }
    /* 3. every other detector file */
    G.nj = 0;
    for (int i = 0; i < G.no && (limit < 0 || G.nj < limit); i++)
        if (G.scan_of[i] >= 0 && (!only || strstr(G.o[i].key, only)) && !done_already(&G, &G.o[i])) G.job[G.nj++] = i;
    printf("phase 3: %d detector files to do; %.1f GB of containers already under %s\n", G.nj, G.had / 1e9, G.out), fflush(stdout);
    run_jobs(&G, streams);
    const double el = now() - G.t0;
    printf("%s: %ld files, %.3f GB in, %.3f GB out (%.2fx), %.0f s, %.1f MB/s in\n", G.stop ? "stopped" : "done", (long)G.done, G.in / 1e9, G.outb / 1e9,
           (double)G.in / fmax(G.outb, 1), el, G.in / 1e6 / el);
    for (int k = 0; k < G.nfail && k < 256; k++) printf("FAILED %s\n", G.o[G.fail[k]].key);
    if (G.nfail) printf("%d files failed verification twice\n", G.nfail);
    return G.nfail || G.stop ? 1 : 0;
}
ULTRA_CMD(proj, cmd_proj, "raw projections from the open-data bucket into pcodec containers: proj --prefix BUCKET_PREFIX/ --out DIR [--streams 8] [--step 1] [--limit N] [--only KEY_SUBSTRING] [--max-out-gb GB] [--min-free 0.1] [--dry 1]");

/* the source file back, byte-exact (ETag checked) when every frame was stored losslessly. Lossy frames are not the original: the
   rebuilt HDF5 then holds the decoded values rounded to u16, which is refused without --lossy 1; a reconstruction should read the
   float decode (--f32: n x H x W little-endian float32, dataset order) instead. */
static int cmd_unproj(int argc, char **argv)
{
    const char *in = nullptr, *out = nullptr, *fo = nullptr;
    int allow = 0, check = 0;
    for (int i = 1; i + 1 < argc; i += 2)
        if (!strcmp(argv[i], "--in")) in = argv[i + 1];
        else if (!strcmp(argv[i], "--out")) out = argv[i + 1];
        else if (!strcmp(argv[i], "--f32")) fo = argv[i + 1];
        else if (!strcmp(argv[i], "--lossy")) allow = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--check")) check = atoi(argv[i + 1]);
        else in = nullptr, i = argc;
    if (!in || (!out && !fo && !check) || !(argc & 1)) {
        fprintf(stderr, "usage: ultra unproj --in FILE.upc [--out FILE] [--f32 FRAMES.f32] [--lossy 1] [--check 1]\n");
        return 2;
    }
    size_t n, on = 0;
    uint8_t *c = read_file(in, &n), *o = nullptr;
    int ll = 0, H = 0, W = 0;
    uint32_t nf = 0;
    float *fl = nullptr;
    char e[64] = "";
    if (!c || unpack(c, n, out || check ? &o : nullptr, &on, &ll, fo ? &fl : nullptr, &nf, &H, &W)) return fprintf(stderr, "unproj: %s: corrupt or unreadable\n", in), 1;
    int rc = 0;
    if (check) {   /* every CRC and the decode were checked by unpack; a lossless container must also rebuild its source's ETag */
        field(c, n, "etag", e, sizeof e);
        const int et = ll && etag_ok(o, on, e);
        printf("%s: %s\n", in, ll ? (et ? "OK lossless, source ETag verified" : "ETAG MISMATCH") : "OK lossy (stream CRCs and decode verified)");
        rc |= ll && !et;
    }
    if (fo) {
        rc |= write_file(fo, (const uint8_t *)fl, (size_t)nf * H * W * 4);
        printf("%s: %u frames of %d x %d float32%s\n", fo, nf, H, W, ll ? " (exact)" : " (lossy: the decoded cell values)");
    }
    if (out && !ll && !allow) {
        fprintf(stderr, "unproj: %s holds lossy frames: the rebuilt file would not be the original (its u16 are the decoded values rounded). "
                        "Use --f32 for reconstruction, or --lossy 1 to write it anyway.\n", in);
        rc = 1;
    } else if (out) {
        field(c, n, "etag", e, sizeof e);
        const int et = ll && etag_ok(o, on, e);
        printf("%s: %zu bytes, %s\n", out, on, ll ? (et ? "every frame equals the source, source ETag verified" : "ETAG MISMATCH")
                                                  : "NOT THE ORIGINAL: lossy frames, decoded values rounded to u16");
        rc |= write_file(out, o, on) || (ll && !et);
    }
    free(c), free(o), free(fl);
    return rc;
}
ULTRA_CMD(unproj, cmd_unproj, "rebuild a pcodec container's source file (byte-exact if lossless; lossy needs --lossy 1) or its float frames: unproj --in FILE.upc [--out FILE] [--f32 FRAMES.f32] [--lossy 1] [--check 1]");

/* ---------------- ultra pcodec: the codec on one acquisition's sample files ---------------- */
static uint16_t *frames_of(const char *p, int *n, int *H, int *W)
{
    size_t sz;
    uint8_t *b = read_file(p, &sz);
    static h5ds D;
    if (!b || h5_dataset(b, sz, DET, &D) || D.ndim != 3 || D.esize != 2) return free(b), nullptr;
    *n = (int)D.dim[0], *H = (int)D.dim[1], *W = (int)D.dim[2];
    uint16_t *o = malloc(D.fbytes * *n);
    for (int i = 0; i < *n; i++) memcpy((uint8_t *)o + D.fbytes * i, b + D.frame[i], D.fbytes);
    free(b);
    return o;
}
/* the instruction counter through perf_event_open, declared here (the C library carries no linux/ headers): the version-0 attribute
   (64 bytes), x86-64 syscall 298, ioctls _IO('$', 0 / 3) */
struct perf_attr0 { uint32_t type, size; uint64_t config, period, sample_type, read_format, flags; uint32_t wakeup, bp_type; uint64_t bp_addr; };
enum { PERF_HW = 0, PERF_INSTRUCTIONS = 1, PERF_ENABLE = 0x2400, PERF_RESET = 0x2403 };
static int perf_open(void)
{
    struct perf_attr0 a = {.type = PERF_HW, .size = sizeof a, .config = PERF_INSTRUCTIONS, .flags = 1u | 1u << 5 | 1u << 6};   /* disabled, exclude kernel, hv */
    static_assert(sizeof a == 64);
    return (int)syscall(298, &a, 0, -1, -1, 0);
}
static int64_t perf_read(int fd) { int64_t v = -1; return fd >= 0 && read(fd, &v, 8) == 8 ? v : -1; }
static double cpu(void) { struct timespec t; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
typedef struct { const uint16_t *const *fp; int n, H, W; float step; const pc_noise *m; uint8_t *e; size_t len; } encjob;
static void *enc_thread(void *u) { encjob *j = u; j->len = pc_encode(j->fp, j->n, j->H, j->W, j->step, j->m, j->e); return nullptr; }

static int cmd_pcodec(int argc, char **argv)
{
    const char *dp = nullptr, *fp_ = nullptr, *pp = nullptr;
    int nfr = 100;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--dark")) dp = argv[i + 1];
        else if (!strcmp(argv[i], "--flat")) fp_ = argv[i + 1];
        else if (!strcmp(argv[i], "--proj")) pp = argv[i + 1];
        else if (!strcmp(argv[i], "--frames")) nfr = atoi(argv[i + 1]);
        else dp = nullptr, i = argc;
    }
    if (!dp || !fp_ || !pp || argc % 2 == 0) {
        fprintf(stderr, "usage: ultra pcodec --dark DET3.h5 --flat DET3.h5 --proj DET3.h5 [--frames 100]\n");
        return 2;
    }
    int nd, nf, np, H, W, H2, W2, H3, W3;
    uint16_t *d = frames_of(dp, &nd, &H, &W), *fl = frames_of(fp_, &nf, &H2, &W2), *p = frames_of(pp, &np, &H3, &W3);
    if (!d || !fl || !p || H != H2 || H != H3 || W != W2 || W != W3) return fprintf(stderr, "pcodec: cannot read the three detector files\n"), 1;
    np = np < nfr ? np : nfr;
    const size_t N = (size_t)H * W;
    const pc_noise m = pc_measure(d, nd, fl, nf, H, W);
    printf("%s\n%d x %d, %d projections; noise model from %d darks, %d flats: gain %.4f ADU per photon, dark %.2f ADU, read noise %.3f ADU\n", pp, W, H, np, nd, nf,
           m.gain, m.offset, sqrt(m.rvar));
    float *fm = calloc(N, 4);
    for (int i = 0; i < nf; i++)
        for (size_t q = 0; q < N; q++) fm[q] += (fl[i * N + q] - m.offset) / nf;
    uint8_t *reg = malloc(N);
    size_t nreg[3] = {};
    for (size_t q = 0; q < N; q++) {
        const float t = (p[q] - m.offset) / fm[q];
        reg[q] = t < 0.5f ? 1 : t > 0.9f ? 2 : 0, nreg[reg[q]]++;
    }
    const uint16_t **fpp = malloc(sizeof *fpp * np);
    for (int f = 0; f < np; f++) fpp[f] = p + f * N;
    uint8_t *e = malloc(pc_bound(H, W, np));
    float *o = malloc(N * np * 4);
    const int pf = perf_open();
    printf("object: T < 0.5 (%.1f %%), air: T > 0.9 (%.1f %%) in frame 0; bias = decoded - source of the %d-frame mean, by mean level (ADU over dark) "
           "with its standard error\n", 100.0 * nreg[1] / N, 100.0 * nreg[2] / N, np);
    printf("%5s %6s %6s | %7s %7s %9s %9s | %8s %8s %7s | %9s %9s %9s %9s\n", "step", "bpp", "ratio", "enc MB/s", "dec MB/s", "enc ins/px", "dec ins/px", "max ADU",
           "rms ADU", "max/st", "lnT rms o", "lnT rms a", "lnTmean o", "lnTmean a");
    for (int s = 0; s < 5; s++) {
        const float step = (const float[]){0, 0.25f, 0.5f, 1, 2}[s];
        if (pf >= 0) ioctl(pf, PERF_RESET, 0), ioctl(pf, PERF_ENABLE, 0);
        double t0 = cpu();
        const size_t len = pc_encode(fpp, np, H, W, step, &m, e);
        double t1 = cpu();
        const int64_t i1 = perf_read(pf);
        if (pf >= 0) ioctl(pf, PERF_RESET, 0);
        const int rc = pc_decode(e, len, np, o, nullptr);
        double t2 = cpu();
        const int64_t i2 = perf_read(pf);
        if (rc) return fprintf(stderr, "pcodec: decode failed\n"), 1;
        double emax = 0, se = 0, smax = 0, lr[2] = {}, lm[2] = {};
        double *mo = calloc(N, 8), *mr = calloc(N, 8);
        for (int f = 0; f < np; f++)
            for (size_t q = 0; q < N; q++) {
                const size_t i = f * N + q;
                const double z = p[i], v = o[i], er = fabs(v - z);
                emax = fmax(emax, er), se += er * er, mo[q] += z, mr[q] += v;
                if (step > 0) {
                    const double g = m.gain, uz = 2 / g * sqrt(fmax(g * (z - m.offset) + 0.375 * g * g + m.rvar, 0));
                    smax = fmax(smax, fabs(uz - rint(uz / step) * step) / step);
                }
                if (reg[q] && f % 10 == 0) {
                    const double a = -log(fmax(z - m.offset, 0.5) / fm[q]), b = -log(fmax(v - m.offset, 0.5) / fm[q]);
                    lr[reg[q] - 1] += (a - b) * (a - b);
                }
            }
        enum { NB = 12 };
        double bs[NB] = {}, bq[NB] = {}, bn[NB] = {};
        for (size_t q = 0; q < N; q++) {
            if (reg[q]) lm[reg[q] - 1] += -log(fmax(mr[q] / np - m.offset, 0.5) / fm[q]) + log(fmax(mo[q] / np - m.offset, 0.5) / fm[q]);
            const double lv = mo[q] / np - m.offset, b = (mr[q] - mo[q]) / np;
            const int k = lv < 512 ? 0 : (int)fmin(NB - 1, log2(lv / 512) * 2 + 1);
            bs[k] += b, bq[k] += b * b, bn[k]++;
        }
        const double n = (double)N * np, mb = n * 2 / 1e6, nfr10 = (np + 9) / 10;
        printf("%5g %6.3f %6.2f | %7.1f %7.1f %9.1f %9.1f | %8.2f %8.3f %7.3f | %9.2e %9.2e %9.2e %9.2e\n", step, len * 8.0 / n, n * 2 / len, mb / (t1 - t0), mb / (t2 - t1),
               i1 > 0 ? (double)i1 / n : NAN, i2 > 0 ? (double)i2 / n : NAN, emax, sqrt(se / n), smax, sqrt(lr[0] / (nreg[1] * nfr10)), sqrt(lr[1] / (nreg[2] * nfr10)),
               lm[0] / nreg[1], lm[1] / nreg[2]);
        if (step > 0) {
            printf("      bias:");
            for (int k = 0; k < NB; k++)
                if (bn[k] > 100) {
                    const double mu = bs[k] / bn[k], sd = sqrt(fmax(bq[k] / bn[k] - mu * mu, 0) / bn[k]);
                    printf(" [%s%.0f: %+.3f +- %.3f]", k ? ">" : "<", k ? 512 * pow(2, (k - 1) / 2.0) : 512.0, mu, sd);
                }
            printf("\n");
        }
        fflush(stdout);
        free(mo), free(mr);
    }
    /* throughput of 8 groups encoded at once (one per thread) at step 1 */
    {
        enum { T = 8 };
        encjob J[T];
        pthread_t th[T];
        const double t0 = now();
        for (int t = 0; t < T; t++) J[t] = (encjob){fpp, np, H, W, 1, &m, malloc(pc_bound(H, W, np)), 0}, pthread_create(&th[t], nullptr, enc_thread, &J[t]);
        for (int t = 0; t < T; t++) pthread_join(th[t], nullptr);
        const double el = now() - t0;
        printf("8 groups on 8 threads at step 1: %.1f s, %.0f MB/s total, %.1f MB/s per thread\n", el, T * N * np * 2 / 1e6 / el, N * np * 2 / 1e6 / el);
        for (int t = 0; t < T; t++) free(J[t].e);
    }
    return 0;
}
ULTRA_CMD(pcodec, cmd_pcodec, "measure the projection codec on one acquisition: pcodec --dark DET3.h5 --flat DET3.h5 --proj DET3.h5 [--frames 100]");

/* ---------------- tests ---------------- */
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)
static int test_proj_md5(void)
{
    uint8_t d[16];
    char h[33];
    const char *in[3] = {"", "abc", "12345678901234567890123456789012345678901234567890123456789012345678901234567890"};
    const char *want[3] = {"d41d8cd98f00b204e9800998ecf8427e", "900150983cd24fb0d6963f7d28e17f72", "57edf4a22be3c955ac49da2e2107b67a"};
    for (int i = 0; i < 3; i++) {
        md5((const uint8_t *)in[i], strlen(in[i]), d);
        for (int k = 0; k < 16; k++) snprintf(h + 2 * k, 3, "%02x", d[k]);
        CHECK(!strcmp(h, want[i]));
    }
    /* multipart: 20 MiB + 5 bytes in 8 MiB parts = 3 parts */
    const size_t n = (20u << 20) + 5;
    uint8_t *b = malloc(n), cat[48];
    for (size_t i = 0; i < n; i++) b[i] = (uint8_t)(i * 7 + (i >> 13));
    for (int k = 0; k < 3; k++) md5(b + ((size_t)k << 23), k < 2 ? (size_t)8 << 20 : n - ((size_t)16 << 20), cat + 16 * k);
    md5(cat, 48, d);
    char e[48];
    for (int k = 0; k < 16; k++) snprintf(e + 2 * k, 3, "%02x", d[k]);
    strcat(e, "-3");
    CHECK(etag_ok(b, n, e));
    b[5] ^= 1;
    CHECK(!etag_ok(b, n, e));
    free(b);
    return 0;
}
ULTRA_TEST(proj_md5);

/* the sample acquisition files on the desk, if present: the HDF5 reader against libhdf5's chunk offsets (recorded), and container round
   trips (lossless byte-exact with the ETag, lossy within the cell).
   The directory holding the downloaded sample is given by the environment variable ULTRA_PROJ_SAMPLES (skipped when unset). */
static const char *SAMPLE = "PHerc0306B_projections_20250510062844_HA_SCROLLS_TA_HEL_4.320um_1.0m_116keV_binmean_2_PHerc0306B_HA_0001";
static int test_proj_sample(void)
{
    char p[1024];
    const char *dir = getenv("ULTRA_PROJ_SAMPLES");
    if (!dir) return printf("proj_sample: ULTRA_PROJ_SAMPLES unset\n"), ULTRA_SKIP;
    snprintf(p, sizeof p, "%s/%s_scan0002_det3_0001.h5", dir, SAMPLE);
    size_t n;
    uint8_t *b = read_file(p, &n);
    if (!b) return printf("proj_sample: no sample files on this machine\n"), ULTRA_SKIP;
    static h5ds D;
    CHECK(!h5_dataset(b, n, DET, &D) && D.dim[0] == 100 && D.dim[1] == 1200 && D.dim[2] == 2528 && D.esize == 2);
    CHECK(D.frame[0] == 40152 && D.frame[64] == 388340952 && D.frame[65] == 394414424 && D.frame[99] == 600699224);   /* H5Dget_chunk_info */
    const obj o = {p, (int64_t)n, "06ac628c08edfe82b1c4b217bdcca104-73"};
    CHECK(etag_ok(b, n, o.etag));
    wbuf w = {};
    double te = 0;
    const pc_noise m = {1.5634f, 293.33f, 23.39f};
    for (int k = 0; k < 2; k++) {
        CHECK(pack(&o, b, k ? K_PROJ : K_DARK, 1, &m, &w, &te) == (k ? K_PROJ : K_DARK));
        uint8_t *r;
        size_t rn;
        int ll;
        CHECK(!unpack(w.b, w.n, &r, &rn, &ll, nullptr, nullptr, nullptr, nullptr) && rn == n && ll == !k);
        printf("proj_sample: %s %.1f MB -> %.1f MB\n", k ? "as projections, step 1" : "lossless", n / 1e6, w.n / 1e6);
        if (!k) CHECK(!memcmp(r, b, n));
        else {   /* the non-frame bytes are the source's, the frames lie within their cells */
            for (int f = 0; f < 100; f += 33) {
                const uint16_t *a = (const uint16_t *)(b + D.frame[f]), *c = (const uint16_t *)(r + D.frame[f]);
                for (size_t i = 0; i < 1200 * 2528; i++) {   /* within half a step, widened by the rounding of the rebuilt u16 */
#define U(z) (2 / m.gain * sqrtf(fmaxf(m.gain * ((z) - m.offset) + 0.375f * m.gain * m.gain + m.rvar, 0)))
                    const float u = U(a[i]), lo = U(c[i] - 0.5f), hi = U(c[i] + 0.5f);
                    CHECK(u >= lo - 0.51f && u <= hi + 0.51f);
#undef U
                }
            }
            CHECK(!memcmp(r, b, D.frame[0]));
            float *fl = nullptr;   /* the float decode: every frame, the rebuilt u16 are its values rounded */
            uint32_t nf;
            int fh, fw;
            CHECK(!unpack(w.b, w.n, nullptr, nullptr, &ll, &fl, &nf, &fh, &fw) && nf == 100 && fh == 1200 && fw == 2528 && !ll);
            for (int f = 0; f < 100; f += 33) {
                const uint16_t *c = (const uint16_t *)(r + D.frame[f]);
                for (size_t i = 0; i < 1200 * 2528; i++) CHECK(fabsf(fl[(size_t)f * 1200 * 2528 + i] - c[i]) <= 0.5f);
            }
            free(fl);
        }
        free(r);
        w.b[w.n / 3] ^= 4;
        CHECK(unpack(w.b, w.n, &r, &rn, &ll, nullptr, nullptr, nullptr, nullptr) == -1);
    }
    free(w.b), free(b);
    return 0;
}
ULTRA_TEST(proj_sample);

/* ---------------- ultra pctomo: how coarse can the step go? A synthetic parallel-beam scan with the measured noise model of PHerc0306B,
   reconstructed by filtered backprojection from the source frames and from the decoded frames ---------------- */
static uint64_t rng(uint64_t *s) { *s += 0x9E3779B97F4A7C15ull; uint64_t z = *s; z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull; z = (z ^ z >> 27) * 0x94D049BB133111EBull; return z ^ z >> 31; }
static double gauss(uint64_t *s) { const double u = ((rng(s) >> 11) + 0.5) / 9007199254740992.0, v = (rng(s) >> 11) / 9007199254740992.0; return sqrt(-2 * log(u)) * cos(6.283185307179586 * v); }
enum { TW = 512, TR = 4 };   /* detector width, rows reconstructed (independent noise realisations of the same slice) */
typedef struct { const float *sino; int na; float *rec; } fbp_job;
static void *fbp(void *u)
{
    fbp_job *j = u;
    const int na = j->na;
    float *f = malloc(sizeof(float) * na * TW), h[2 * TW];
    for (int k = -TW + 1; k < TW; k++) h[k + TW] = k == 0 ? 0.25f : k & 1 ? -1 / (float)(M_PI * M_PI * k * k) : 0;   /* Ram-Lak */
    for (int a = 0; a < na; a++)
        for (int c = 0; c < TW; c++) {
            double s = 0;
            for (int k = 0; k < TW; k++) s += j->sino[a * TW + k] * h[c - k + TW];
            f[a * TW + c] = (float)s;
        }
    const double ctr = (TW - 1) / 2.0;
    memset(j->rec, 0, sizeof(float) * TW * TW);
    for (int a = 0; a < na; a++) {
        const double th = M_PI * a / na, cs = cos(th), sn = sin(th);
        for (int y = 0; y < TW; y++)
            for (int x = 0; x < TW; x++) {
                const double t = (x - ctr) * cs + (y - ctr) * sn + ctr;
                const int i = (int)floor(t);
                if (i < 0 || i >= TW - 1) continue;
                const double w = t - i;
                j->rec[y * TW + x] += (float)((1 - w) * f[a * TW + i] + w * f[a * TW + i + 1]);
            }
    }
    for (int i = 0; i < TW * TW; i++) j->rec[i] *= (float)(M_PI / na);
    free(f);
    return nullptr;
}
static double chord(double R, double t) { return fabs(t) < R ? 2 * sqrt(R * R - t * t) : 0; }
/* line integral (in 1/pixel units) of the phantom at detector offset t, angle th: 18 papyrus sheets 6 px thick 4 px apart (a scroll
   cross-section) and three dense inclusions */
static double phantom(double t, double th)
{
    double p = 0;
    for (int k = 0; k < 18; k++) p += 0.0088 * (chord(40 + 10 * k + 6, t) - chord(40 + 10 * k, t));
    const double inc[3][3] = {{60, 20, 4}, {-110, 70, 6}, {30, -160, 3}};
    for (int k = 0; k < 3; k++) p += 0.05 * chord(inc[k][2], t - (inc[k][0] * cos(th) + inc[k][1] * sin(th)));
    return p;
}
static int cmd_pctomo(int argc, char **argv)
{
    int na = 2000;
    for (int i = 1; i + 1 < argc; i += 2)
        if (!strcmp(argv[i], "--angles")) na = atoi(argv[i + 1]);
    const double g = 1.5634, dark = 293.33, rd = 4.836, F0 = 22737;   /* PHerc0306B's measured model and flat level */
    const size_t N = (size_t)TR * TW;
    uint64_t s = 77;
    float flat[TW], *truth = malloc(sizeof(float) * na * TW);
    for (int c = 0; c < TW; c++) flat[c] = (float)(F0 * (1 + 0.03 * sin(0.37 * c) + 0.02 * (((rng(&s) >> 11) * 0x1p-53) - 0.5)));   /* fixed pattern */
    for (int a = 0; a < na; a++)
        for (int c = 0; c < TW; c++) {
            double p = 0;
            for (int q = 0; q < 4; q++) p += phantom(c + (q + 0.5) / 4 - 0.5 - (TW - 1) / 2.0, M_PI * a / na) / 4;
            truth[a * TW + c] = (float)p;
        }
    /* darks, flats (64 each) and the projections, frames of TR x TW in ADU */
    const int nd = 64, nfl = 64;
    uint16_t *dk = malloc(N * 2 * nd), *fl = malloc(N * 2 * nfl), *pr = malloc(N * 2 * na);
#define DET(lam) (uint16_t)fmin(fmax(rint(dark + g * ((lam) + sqrt(lam) * gauss(&s)) + rd * gauss(&s)), 0), 65535)
    for (int i = 0; i < nd; i++) for (size_t p = 0; p < N; p++) dk[i * N + p] = DET(0.0);
    for (int i = 0; i < nfl; i++) for (size_t p = 0; p < N; p++) fl[i * N + p] = DET(flat[p % TW] / g);
    for (int a = 0; a < na; a++) for (size_t p = 0; p < N; p++) pr[a * N + p] = DET(flat[p % TW] / g * exp(-truth[a * TW + p % TW]));
#undef DET
    const pc_noise m = pc_measure(dk, nd, fl, nfl, TR, TW);
    double Dm[TW] = {}, Fm[TW] = {};
    for (int i = 0; i < nd; i++) for (size_t p = 0; p < N; p++) Dm[p % TW] += dk[i * N + p] / (double)(nd * TR);
    for (int i = 0; i < nfl; i++) for (size_t p = 0; p < N; p++) Fm[p % TW] += fl[i * N + p] / (double)(nfl * TR);
    printf("synthetic scan: %d angles over 180 deg, %d px detector, %d rows; flat %.0f ADU, gain %.4f, dark %.2f, read %.3f (measured back: %.4f, %.2f, %.3f)\n",
           na, TW, TR, F0, g, dark, rd, m.gain, m.offset, sqrt(m.rvar));
    /* reconstructions: truth (noiseless), source frames, and decoded frames per step; groups of 100 frames */
    const float steps[] = {-1, 0.5f, 1, 2, 3, 4};
    float *rec[6][TR], *rtrue = malloc(sizeof(float) * TW * TW), *sino = malloc(sizeof(float) * na * TW * TR), *dec = malloc(sizeof(float) * N * na);
    {
        fbp_job J = {truth, na, rtrue};
        fbp(&J);
    }
    uint8_t *e = malloc(pc_bound(TR, TW, 100));
    const uint16_t *fp[100];
    for (int k = 0; k < 6; k++) {
        for (int a0 = 0; a0 < na; a0 += 100) {
            const int n = na - a0 < 100 ? na - a0 : 100;
            for (int f = 0; f < n; f++) fp[f] = pr + (size_t)(a0 + f) * N;
            if (k == 0) { for (size_t i = 0; i < N * n; i++) dec[a0 * N + i] = pr[a0 * N + i]; continue; }
            const size_t len = pc_encode(fp, n, TR, TW, steps[k], &m, e);
            if (pc_decode(e, len, n, dec + a0 * N, nullptr)) return fprintf(stderr, "pctomo: decode failed\n"), 1;
        }
        for (int r = 0; r < TR; r++)
            for (int a = 0; a < na; a++)
                for (int c = 0; c < TW; c++)
                    sino[(size_t)r * na * TW + a * TW + c] = (float)-log(fmax(dec[a * N + r * TW + c] - Dm[c], 0.5) / (Fm[c] - Dm[c]));
        fbp_job J[TR];
        pthread_t th[TR];
        for (int r = 0; r < TR; r++) rec[k][r] = malloc(sizeof(float) * TW * TW), J[r] = (fbp_job){sino + (size_t)r * na * TW, na, rec[k][r]}, pthread_create(&th[r], nullptr, fbp, &J[r]);
        for (int r = 0; r < TR; r++) pthread_join(th[r], nullptr);
        if (k == 0) {
            printf("%5s | %9s %9s | %10s %10s %9s | %9s %9s %9s\n", "step", "noise rms", "diff rms", "diff mean", "+- se", "papyr bias", "ring rms", "noise ring", "ring/noise");
            continue;
        }
        /* inside r < 225: noise = source rec - truth; diff = decoded rec - source rec; rings = radial mean profile, 1 px bins r 10..220 */
        double nn = 0, dd = 0, ds = 0, pb = 0, cnt = 0, pcnt = 0, ring[2][256] = {}, rn[256] = {}, sec[16] = {}, secn[16] = {};
        for (int r = 0; r < TR; r++)
            for (int y = 0; y < TW; y++)
                for (int x = 0; x < TW; x++) {
                    const double X = x - (TW - 1) / 2.0, Y = y - (TW - 1) / 2.0, R = sqrt(X * X + Y * Y);
                    if (R >= 225) continue;
                    const int i = y * TW + x, b = (int)R, sc = (int)((atan2(Y, X) + M_PI) / (2 * M_PI) * 16) & 15;
                    const double n0 = rec[0][r][i] - rtrue[i], d = rec[k][r][i] - rec[0][r][i];
                    nn += n0 * n0, dd += d * d, ds += d, cnt++, sec[sc] += d, secn[sc]++;
                    ring[0][b] += d, ring[1][b] += n0, rn[b]++;
                    const double rr = R - 40;   /* papyrus: inside a sheet */
                    if (rr > 0 && rr < 180 && fmod(rr, 10) > 1 && fmod(rr, 10) < 5) pb += d, pcnt++;
                }
        double rr0 = 0, rr1 = 0, nb = 0, sm = 0, sq = 0;
        for (int b = 10; b <= 220; b++) rr0 += pow(ring[0][b] / rn[b], 2), rr1 += pow(ring[1][b] / rn[b], 2), nb++;
        for (int q = 0; q < 16; q++) sm += sec[q] / secn[q], sq += pow(sec[q] / secn[q], 2);
        const double se = sqrt(fmax(sq / 16 - pow(sm / 16, 2), 0) / 15);
        printf("%5g | %9.2e %9.2e | %+10.2e %10.2e %+9.2e | %9.2e %9.2e %9.2f\n", steps[k], sqrt(nn / cnt), sqrt(dd / cnt), ds / cnt, se,
               pb / pcnt, sqrt(rr0 / nb), sqrt(rr1 / nb), sqrt(rr0 / rr1));
        fflush(stdout);
    }
    printf("papyrus attenuation 8.8e-3 per pixel; diff = decoded-frame reconstruction minus source-frame reconstruction, mean over r < 225 (se from 16 "
           "sectors); ring rms = rms over radii 10..220 of the angular mean of diff (noise ring: the same for source minus truth)\n");
    return 0;
}
ULTRA_CMD(pctomo, cmd_pctomo, "synthetic tomography with the measured noise model: reconstruction from decoded vs source frames per step: pctomo [--angles 2000]");

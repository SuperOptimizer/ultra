#include "ultra.h"
#include "json.h"
#include "png.h"
#include "tiff.h"
#include <math.h>
#include "fp.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

#define SEG "/vesuvius/ufsm/ufsm2/fragir/src/PHerc0343P-8.64um-116keV/"
#define FRAG "/vesuvius/nas/fragments/Frag1/PHercParis2Fr47.volpkg/working/54keV_exposed_surface/"

/* the desk's data: a test whose input is absent (a pod) SKIPs with the path */
static int absent(const char *p) { if (!access(p, R_OK)) return 0; printf("  skip: %s absent\n", p); return 1; }
static uint64_t sum8(const uint8_t *p, size_t n) { uint64_t s = 0; while (n--) s += *p++; return s; }

int test_png(void)
{
    const char *p = "/tmp/ultra_test.png";
    enum { W = 300, H = 211 };
    static uint8_t px[W * H];
    for (int i = 0; i < W * H; i++) px[i] = (uint8_t)(i % W * 3 + i / W * 5 + (i * 2654435761u >> 28));
    int w, h, ch;
    CHECK(!png_write_gray(p, px, W, H));
    uint8_t *r = png_read(p, &w, &h, &ch);
    CHECK(r && w == W && h == H && ch == 1 && !memcmp(r, px, sizeof px));
    free(r);
    remove(p);
    /* independent decode (PIL, palette indices): sums of the pixel values */
    if (absent(FRAG "inklabels.png") || absent(FRAG "mask.png")) return ULTRA_SKIP;   /* (the round trip above passed) */
    r = png_read(FRAG "inklabels.png", &w, &h, &ch);
    CHECK(r && w == 6330 && h == 8181 && ch == 1 && sum8(r, (size_t)w * h) == 5339364);
    free(r);
    r = png_read(FRAG "mask.png", &w, &h, &ch);
    CHECK(r && w == 6330 && h == 8181 && ch == 1 && sum8(r, (size_t)w * h) == 29142840);
    free(r);
    return 0;
}
ULTRA_TEST(png);

int test_tiff(void)
{
    const char *names[] = {SEG "tifxyz_raw/x.tif", SEG "tifxyz_raw/y.tif", SEG "tifxyz_raw/z.tif"};
    const double hi[] = {3422.5847, 2802.7278, 3755.3985}, sx = 537267302.8725586;
    for (int k = 0; k < 3; k++) if (absent(names[k])) return ULTRA_SKIP;
    for (int k = 0; k < 3; k++) {
        tiff *t = tiff_open_file(names[k]);
        tiff_page pi;
        CHECK(t && !tiff_page_info(t, 0, &pi) && pi.w == 401 && pi.h == 671 && pi.bits == 32 && pi.spp == 1 && pi.fmt == 3);
        float *v = malloc((size_t)pi.w * pi.h * 4);
        CHECK(!tiff_read_page(t, 0, v));
        double s = 0, mx = -1e30, mn = 1e30;
        for (int i = 0; i < pi.w * pi.h; i++) { s += v[i]; mx = fmax(mx, v[i]); mn = fmin(mn, v[i]); }
        CHECK(mn == -1.0 && fabs(mx - hi[k]) < 1e-3);
        if (!k) CHECK(fabs(s - sx) < 1e-6 * sx);
        free(v);
        tiff_close(t);
    }
    tiff *t = tiff_open_lazy(SEG "inklabels_raw.tif");
    tiff_page pi;
    CHECK(t && !tiff_page_info(t, 0, &pi) && pi.w == 8001 && pi.h == 13401 && pi.bits == 8 && pi.spp == 1);
    uint8_t *v = malloc((size_t)pi.w * pi.h);
    CHECK(!tiff_read_page(t, 0, v));
    CHECK(sum8(v, (size_t)pi.w * pi.h) == 795937875);
    free(v);
    tiff_close(t);
    return 0;
}
ULTRA_TEST(tiff);

int test_json(void)
{
    if (absent(SEG "tifxyz_raw/meta.json")) return ULTRA_SKIP;
    FILE *f = fopen(SEG "tifxyz_raw/meta.json", "rb");
    CHECK(f);
    char buf[4096];
    size_t n = fread(buf, 1, sizeof buf, f);
    fclose(f);
    json *j = json_parse(buf, n);
    CHECK(j);
    CHECK(!strcmp(json_str(json_get(j, "format"), ""), "tifxyz"));
    CHECK(json_num(json_get(j, "voxel_size_um"), 0) == 8.64);
    CHECK(fabs(json_num(json_path(j, "scale.1"), 0) - 0.05) < 1e-6);
    CHECK(fabs(json_num(json_path(j, "bbox.0.2"), 0) - 698.2672409868524) < 1e-9);
    json_free(j);
    return 0;
}
ULTRA_TEST(json);

/* ---- crafted TIFFs: a short strip, a truncated or short strip table, a BigTIFF entry count that wraps are errors, not zeros ---- */
#include <zlib.h>
typedef struct { uint16_t tag, type; uint32_t count, val; } tent;
static size_t mk_tiff(uint8_t *b, const tent *e, int ne, const uint8_t *data, size_t dn)   /* little-endian, one IFD at 8, data after it */
{
    size_t p = 8, d = 8 + 2 + 12 * (size_t)ne + 4;
    memcpy(b, "II*\0", 4);
    uint32_t v = 8;
    memcpy(b + 4, &v, 4);
    uint16_t n16 = (uint16_t)ne;
    memcpy(b + p, &n16, 2), p += 2;
    for (int i = 0; i < ne; i++) {
        memcpy(b + p, &e[i].tag, 2), memcpy(b + p + 2, &e[i].type, 2), memcpy(b + p + 4, &e[i].count, 4);
        v = e[i].val == 0xFFFFFFFFu ? (uint32_t)d : e[i].val;   /* 0xFFFFFFFF: the data's offset */
        memcpy(b + p + 8, &v, 4), p += 12;
    }
    memset(b + p, 0, 4);
    memcpy(b + d, data, dn);
    return d + dn;
}

int test_tiff_bad(void)
{
    uint8_t px[16], z[64], b[512], out[16];
    for (int i = 0; i < 16; i++) px[i] = (uint8_t)(i * 9 + 1);
    uLongf zn = sizeof z, zs = sizeof z;
    CHECK(compress(z, &zn, px, 16) == Z_OK && compress(z + 32, &zs, px, 10) == Z_OK && zs <= 32);
    /* {w, h, bits, compression, strip offsets, rows per strip, byte counts} */
#define T(comp, cnt, rps, ocount) {{256, 3, 1, 4}, {257, 3, 1, 4}, {258, 3, 1, 8}, {259, 3, 1, comp}, {273, 4, ocount, 0xFFFFFFFFu}, {278, 3, 1, rps}, {279, 4, 1, cnt}}
    const struct { tent e[7]; const uint8_t *d; size_t dn; int open_ok, read_ok; const char *what; } cs[] = {
        {T(1, 16, 4, 1), px, 16, 1, 1, "uncompressed"},
        {T(1, 10, 4, 1), px, 16, 1, 0, "uncompressed, byte count 10 of 16"},
        {T(8, 0, 4, 1), z, 0, 1, 1, "deflate"},
        {T(8, 0, 4, 1), z + 32, 0, 1, 0, "deflate of 10 of 16 bytes"},
        {T(1, 16, 2, 1), px, 16, 0, 0, "2 rows per strip, 1 strip"},
        {T(1, 16, 4, 2), px, 4, 0, 0, "2 strip offsets past the end, 1 byte count"},
    };
    for (size_t i = 0; i < sizeof cs / sizeof *cs; i++) {
        tent e[7];
        memcpy(e, cs[i].e, sizeof e);
        const uint8_t *d = cs[i].d;
        size_t dn = cs[i].dn;
        if (d == z || d == z + 32) dn = d == z ? zn : zs, e[6].val = (uint32_t)dn;
        const size_t n = mk_tiff(b, e, 7, d, dn);
        tiff *t = tiff_open_mem(b, n);
        int r = t ? tiff_read_page(t, 0, memset(out, 0xee, 16)) : -1;
        printf("  tiff_bad: %s: open %s, read %s%s%s\n", cs[i].what, t ? "ok" : "refused", t ? (r ? "refused" : "ok") : "-", t && !r ? "" : ": ",
               t && !r ? "" : tiff_error());
        CHECK(!!t == cs[i].open_ok && (!t || !r == cs[i].read_ok));
        if (t && !r) CHECK(!memcmp(out, px, 16));
        tiff_close(t);
    }
#undef T
    /* BigTIFF whose entry count times 20 wraps */
    memset(b, 0, 64);
    memcpy(b, "II+\0\x08\0\0\0", 8);
    b[8] = 16;
    const uint64_t ne = 0xCCCCCCCCCCCCCCCDull;   /* x 20 = 4 (mod 2^64) */
    memcpy(b + 16, &ne, 8);
    CHECK(!tiff_open_mem(b, 64));
    return 0;
}
ULTRA_TEST(tiff_bad);

/* a PNG header whose size wraps a size_t, and JSON nested past the depth limit: refused, no crash */
int test_io_limits(void)
{
    const char *p = "/tmp/ultra_test_big.png";
    static const uint8_t png[] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n', 0, 0, 0, 13, 'I', 'H', 'D', 'R', 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                                  8, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 'I', 'E', 'N', 'D', 0, 0, 0, 0};
    FILE *f = fopen(p, "wb");
    CHECK(f && fwrite(png, 1, sizeof png, f) == sizeof png && !fclose(f));
    int w, h, ch;
    CHECK(!png_read(p, &w, &h, &ch));
    remove(p);
    enum { D = 100000 };
    char *s = malloc(2 * D);
    for (int i = 0; i < D; i++) s[i] = '[', s[2 * D - 1 - i] = ']';
    CHECK(!json_parse(s, 2 * D));
    json *j = json_parse(s + D - 200, 400);   /* 200 deep: fine */
    CHECK(j && j->type == J_ARR);
    json_free(j);
    free(s);
    return 0;
}
ULTRA_TEST(io_limits);

/* a checkpoint whose tensor dims multiply past 2^64 (wrapping to a small element count) is refused, not read as a tiny tensor */
#include "ckpt.h"
int test_ckpt_dims(void)
{
    char p[96];
    snprintf(p, sizeof p, "/tmp/ultra_test_ckdims.%d", (int)getpid());
    uint8_t b[128];
    size_t n = 0;
    const char hd[] = "step 1\n";
    uint32_t u = sizeof hd - 1;
    memcpy(b, "ULTRACK1", 8), n = 8;
    memcpy(b + n, &u, 4), n += 4, memcpy(b + n, hd, u), n += u;
    u = 1, memcpy(b + n, &u, 4), n += 4;
    b[n++] = 1, b[n++] = 'w', b[n++] = 4;
    for (int j = 0; j < 4; j++) u = 65536, memcpy(b + n, &u, 4), n += 4;   /* 2^64 elements: n wraps to 0 */
    u = (uint32_t)crc32(crc32(0, nullptr, 0), b, (uInt)n), memcpy(b + n, &u, 4), n += 4;
    FILE *f = fopen(p, "wb");
    CHECK(f && fwrite(b, 1, n, f) == n && !fclose(f));
    ckpt *k = ckpt_read(p);
    remove(p);
    CHECK(!k);
    return 0;
}
ULTRA_TEST(ckpt_dims);

/* http_get's retry rule against a local server: 404 absent at once; 403 retried twice (three requests, about 1.5 s) then an error, not
   absent; a 503 then a 200 retried into the data; a malformed URL refused with one attempt and no wait */
#include "http.h"
#include <netinet/in.h>
#include <pthread.h>
#include <sys/socket.h>
#include <time.h>
typedef struct { int fd, n503, hits[3]; } hsrv;
static void *hsrv_run(void *a)
{
    hsrv *s = a;
    for (;;) {
        const int c = accept(s->fd, nullptr, nullptr);
        if (c < 0) return nullptr;
        char q[1024];
        const ssize_t k = recv(c, q, sizeof q - 1, 0);
        q[k > 0 ? k : 0] = 0;
        const char *r;
        if (!strncmp(q, "GET /quit", 9)) { close(c); return nullptr; }
        if (!strncmp(q, "GET /p403", 9)) s->hits[0]++, r = "HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        else if (!strncmp(q, "GET /p404", 9)) s->hits[1]++, r = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        else r = s->hits[2]++ < s->n503 ? "HTTP/1.1 503 Busy\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                                          : "HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello";
        if (send(c, r, strlen(r), MSG_NOSIGNAL) < 0) {}
        close(c);
    }
}
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int test_http_retry(void)
{
    hsrv s = {.n503 = 1};
    s.fd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in a = {.sin_family = AF_INET, .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
    socklen_t al = sizeof a;
    CHECK(s.fd >= 0 && !bind(s.fd, (struct sockaddr *)&a, sizeof a) && !listen(s.fd, 8) && !getsockname(s.fd, (struct sockaddr *)&a, &al));
    pthread_t th;
    ultra_spawn(&th, hsrv_run, &s, "test http server");
    char u[96];
    uint8_t *b = nullptr;
    const int port = ntohs(a.sin_port);
    snprintf(u, sizeof u, "http://127.0.0.1:%d/p404", port);
    const int64_t r404 = http_get(u, &b);
    snprintf(u, sizeof u, "http://127.0.0.1:%d/p403", port);
    double t = now_s();
    const int64_t r403 = http_get(u, &b);
    const double t403 = now_s() - t;
    const int a403 = http_attempts;
    snprintf(u, sizeof u, "http://127.0.0.1:%d/data", port);
    const int64_t r200 = http_get(u, &b);
    const int ok = r200 == 5 && b && !memcmp(b, "hello", 5), a200 = http_attempts;
    free(b);
    t = now_s();
    const int64_t rbad = http_get("http://[::1/x", &b);
    const double tbad = now_s() - t;
    const int abad = http_attempts;
    snprintf(u, sizeof u, "http://127.0.0.1:%d/quit", port);
    if (http_get(u, &b) > 0) free(b);
    pthread_join(th, nullptr);
    close(s.fd);
    printf("  http: 404 -> %lld (%d request); 403 -> %lld after %d requests in %.1f s; 503 then 200 -> %lld in %d; malformed URL -> %lld after %d in %.2f s\n",
           (long long)r404, s.hits[1], (long long)r403, s.hits[0], t403, (long long)r200, a200, (long long)rbad, abad, tbad);
    CHECK(r404 == -2 && s.hits[1] == 1);
    CHECK(r403 == -1 && s.hits[0] == 3 && a403 == 3 && t403 < 5);
    CHECK(ok && a200 == 2);
    CHECK(rbad == -1 && abad == 1 && tbad < 0.5);
    return 0;
}
ULTRA_TEST(http_retry);

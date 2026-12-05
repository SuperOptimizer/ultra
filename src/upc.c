/* Reader for the projection containers (.upc) written by the ingest (format: ultra docs/PCODEC.md, "Container .upc"; this is the
   float-decoding half of src/proj.c unpack, reading whole frames or row bands; used by the reconstruction project). "UPF1" | u32 text length | text header | u64 zl | zstd HDF5 skeleton | u32 nf |
   u64 frame offsets[nf] | u32 frame CRC-32s[nf] | u64 stream length | pcodec stream | u32 CRC-32 of everything before | "UPFE". Since 2026-12-04 the text header's last line is
   "hcrc <8 hex digits>": CRC-32 of the text before that line and of the bytes from the skeleton length through the stream length. */
#include "upc.h"
#include "pcodec.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <zlib.h>
#include <zstd.h>

static int container_ok(const uint8_t *c, size_t n)
{
    uint32_t v;
    return n >= 16 && !memcmp(c, "UPF1", 4) && !memcmp(c + n - 4, "UPFE", 4) && (memcpy(&v, c + n - 8, 4), v == (uint32_t)crc32(0, c, (uInt)(n - 8)));
}

int upc_field(const uint8_t *c, size_t n, const char *key, char *out, size_t cap)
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

uint8_t *upc_skeleton(const uint8_t *c, size_t n, size_t *len)
{
    if (!container_ok(c, n)) return nullptr;
    uint32_t tl;
    uint64_t zl;
    memcpy(&tl, c + 4, 4);
    size_t p = 8 + tl;
    memcpy(&zl, c + p, 8), p += 8;
    if (zl > n - p) return nullptr;
    const unsigned long long sl = ZSTD_getFrameContentSize(c + p, zl);
    if (sl == ZSTD_CONTENTSIZE_ERROR || sl == ZSTD_CONTENTSIZE_UNKNOWN || sl > (1ull << 34)) return nullptr;
    uint8_t *s = malloc(sl + 1);
    if (!s || ZSTD_decompress(s, sl, c + p, zl) != sl) return free(s), nullptr;
    s[sl] = 0;
    *len = sl;
    return s;
}

/* the container's layout up to the pcodec stream: tl, nf, and the offsets of the stream length (*pel) and the stream (*ps). 0 / -1 */
static int layout(const uint8_t *c, size_t n, uint32_t *tl, uint32_t *nf, size_t *pel, size_t *ps)
{
    if (n < 16 || memcmp(c, "UPF1", 4) || memcmp(c + n - 4, "UPFE", 4)) return -1;
    uint64_t zl;
    memcpy(tl, c + 4, 4);
    if (*tl > n - 16) return -1;
    size_t p = 8 + *tl;
    memcpy(&zl, c + p, 8), p += 8;
    if (zl > n - p || n - p - zl < 4) return -1;
    p += zl;
    memcpy(nf, c + p, 4), p += 4;
    if ((uint64_t)*nf * 12 + 8 > n - p) return -1;
    p += (size_t)*nf * 12;
    *pel = p, *ps = p + 8;
    return 0;
}

uint32_t upc_hcrc_of(const uint8_t *c, size_t tl, size_t ps)
{
    const uint32_t h = (uint32_t)crc32(0, c + 8, (uInt)(tl - UPC_HCRC_LINE));
    return (uint32_t)crc32(h, c + 8 + tl, (uInt)(ps - 8 - tl));
}

int upc_hcrc(const uint8_t *c, size_t n)
{
    uint32_t tl, nf;
    size_t pel, ps;
    if (layout(c, n, &tl, &nf, &pel, &ps)) return -1;
    /* without the tag: a container from before the header CRC only if its text ends as every one of those did, with the "step" line
       (proj.c wrote source, size, etag, kind, step); anything else is a damaged tag, length or text (neither the tag nor tl is under the
       CRC: read as "old" it would skip every check on a band or prefix decode) */
    const uint8_t *l = tl >= UPC_HCRC_LINE ? c + 8 + tl - UPC_HCRC_LINE : nullptr;
    if (!l || memcmp(l, "hcrc ", 5)) {
        if (!tl || c[8 + tl - 1] != '\n') return -1;
        size_t b = tl - 1;
        while (b > 0 && c[8 + b - 1] != '\n') b--;
        return tl - b > 5 && !memcmp(c + 8 + b, "step ", 5) ? 0 : -1;
    }
    if ((tl > UPC_HCRC_LINE && l[-1] != '\n') || l[UPC_HCRC_LINE - 1] != '\n') return -1;
    uint32_t v = 0;
    for (int i = 5; i < 13; i++) {
        const int d = l[i] >= '0' && l[i] <= '9' ? l[i] - '0' : l[i] >= 'a' && l[i] <= 'f' ? l[i] - 'a' + 10 : -1;
        if (d < 0) return -1;
        v = v << 4 | (uint32_t)d;
    }
    return v == upc_hcrc_of(c, tl, ps) ? 1 : -1;
}

/* The header CRC (upc_hcrc) covers the text header, skeleton and frame tables in microseconds; the pcodec stream checks its own header
   CRC and each decoded frame's CRC. A container from before the header CRC has only the whole-container CRC, a second pass over the file:
   checked on a whole decode (measured on a 97.6 MB PHerc0306B container: 0.6 % of the decode), not on a band or a frame prefix (3.7 % of a
   64-row band); `ultra unproj --check 1` verifies such a container whole. */
int upc_decode(const uint8_t *c, size_t n, upc_frames *F, int upto, int r0, int r1)
{
    memset(F, 0, sizeof *F);
    uint32_t tl, nf;
    uint64_t el;
    size_t pel, p;
    const int hc = upc_hcrc(c, n);
    if (layout(c, n, &tl, &nf, &pel, &p) || hc < 0) return -1;
    memcpy(&el, c + pel, 8);
    float step;
    int H, W, nn;
    if (!nf || el > n - p || pc_info(c + p, el, &H, &W, &nn, &step) || nn != (int)nf) return -1;
    if (upto <= 0 || upto > nn) upto = nn;
    const int band = r1 > r0;
    if (!hc && !band && upto == nn && !container_ok(c, n)) return -1;
    if (band && (r0 < 0 || r1 > H)) return -1;
    const int rows = band ? r1 - r0 : H;
    F->f = malloc((size_t)upto * rows * W * sizeof(float));
    if (!F->f || (band ? pc_decode_rows(c + p, el, upto, r0, r1, F->f) : pc_decode(c + p, el, upto, F->f, nullptr)))
        return free(F->f), F->f = nullptr, -1;
    F->n = upto, F->H = rows, F->W = W, F->step = step, F->Hfull = H;
    return 0;
}

static uint8_t *load(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    uint8_t *b = nullptr;
    if (!fseeko(f, 0, SEEK_END)) {
        const off_t sz = ftello(f);
        if (sz >= 0 && !fseeko(f, 0, SEEK_SET) && (b = malloc((size_t)sz + 1)) && fread(b, 1, (size_t)sz, f) != (size_t)sz) free(b), b = nullptr;
        if (b) b[sz] = 0, *n = (size_t)sz;
    }
    fclose(f);
    return b;
}

int upc_read(const char *path, upc_frames *F, int upto, int r0, int r1)
{
    size_t n;
    uint8_t *c = load(path, &n);
    if (!c) return memset(F, 0, sizeof *F), -1;
    const int rc = upc_decode(c, n, F, upto, r0, r1);
    free(c);
    return rc;
}

/* ---------- tests ---------- */
#include "ultra.h"
#include <math.h>
#include <time.h>

static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

/* A real container from before the header CRC (decodes, upc_hcrc 0) and the same rewritten with one: decodes to the same floats, and a
   flipped bit in the text header, the skeleton or the frame tables is refused (in the old form only by a whole decode). Prints the decode times (full and a 64-row band) with and
   without the header check and what a whole-container CRC pass would cost. */
#define UPC_SAMPLE "/data/recon-upc-cache/~home~forrest~nas~ultra-proj~PHerc0306B~HA~SCROLLS_TA_HEL_4.320um_1.0m_116keV_binmean_2_PHerc0306B_HA_0001~scan0005~det3_0654.h5.upc"
int test_upc_hcrc(void)
{
    size_t n;
    uint8_t *c = load(UPC_SAMPLE, &n);
    if (!c) { printf("  skip: %s absent\n", UPC_SAMPLE); return ULTRA_SKIP; }
    uint32_t tl, nf, tl2, v;
    size_t pel, ps;
    int bad = layout(c, n, &tl, &nf, &pel, &ps) || upc_hcrc(c, n) != 0;
    /* the new form: text + "hcrc xxxxxxxx\n", the rest shifted, the whole-container CRC recomputed */
    const size_t m = n + UPC_HCRC_LINE;
    uint8_t *d = malloc(m);
    tl2 = tl + UPC_HCRC_LINE;
    memcpy(d, c, 4), memcpy(d + 4, &tl2, 4), memcpy(d + 8, c + 8, tl), memcpy(d + 8 + tl2, c + 8 + tl, n - 8 - tl);
    char hx[16];
    snprintf(hx, sizeof hx, "hcrc %08x\n", upc_hcrc_of(d, tl2, ps + UPC_HCRC_LINE));
    memcpy(d + 8 + tl, hx, UPC_HCRC_LINE);
    v = (uint32_t)crc32(0, d, (uInt)(m - 8)), memcpy(d + m - 8, &v, 4);
    bad |= upc_hcrc(d, m) != 1;
    double t[2][2] = {{1e9, 1e9}, {1e9, 1e9}}, tc = 1e9;
    for (int rep = 0; rep < 3; rep++)
        for (int k = 0; k < 2; k++) {
            upc_frames F, G;
            double t0 = now_s();
            bad |= upc_decode(k ? d : c, k ? m : n, &F, 0, 0, 0);
            double t1 = now_s();
            bad |= upc_decode(k ? d : c, k ? m : n, &G, 0, 100, 164);
            double t2 = now_s();
            if (!rep && k) {   /* the same floats as the original's */
                upc_frames R;
                bad |= upc_decode(c, n, &R, 0, 0, 0) || R.n != F.n || memcmp(R.f, F.f, (size_t)F.n * F.H * F.W * sizeof(float));
                free(R.f);
            }
            free(F.f), free(G.f);
            t[k][0] = fmin(t[k][0], t1 - t0), t[k][1] = fmin(t[k][1], t2 - t1);
            if (k) {
                t0 = now_s();
                v ^= (uint32_t)crc32(0, d, (uInt)(m - 8));
                tc = fmin(tc, now_s() - t0);
            }
        }
    const size_t flip[] = {9, 8 + tl / 2, 8 + tl2 + 20, 8 + tl2 + 1000, ps + UPC_HCRC_LINE - 30, ps + UPC_HCRC_LINE - 3};   /* text, skeleton, tables, el */
    for (size_t i = 0; i < sizeof flip / sizeof *flip; i++) {
        upc_frames F;
        d[flip[i]] ^= 0x10;
        const int r = upc_decode(d, m, &F, 0, 0, 0);
        if (!r) free(F.f);
        bad |= r != -1 || upc_hcrc(d, m) != -1;
        d[flip[i]] ^= 0x10;
    }
    {   /* the old form: a flipped text byte is refused by a whole decode (the whole-container CRC), not by a band */
        upc_frames F;
        c[9] ^= 0x10;
        int r = upc_decode(c, n, &F, 0, 0, 0);
        if (!r) free(F.f);
        bad |= r != -1;
        r = upc_decode(c, n, &F, 0, 100, 164);
        if (!r) free(F.f);
        bad |= r != 0;
        c[9] ^= 0x10;
    }
    printf("  upc_hcrc: %zu bytes; full decode %.3f s old form, %.3f s with the header check; 64-row band %.3f / %.3f s; a whole-container "
           "CRC pass would be %.4f s (%.1f %% / %.1f %%) [%x]\n", n, t[0][0], t[1][0], t[0][1], t[1][1], tc, 100 * tc / t[0][0], 100 * tc / t[0][1], v);
    free(c), free(d);
    return bad;
}
ULTRA_TEST(upc_hcrc);

/* A container built here (no file needed): synthetic frames through pcodec, lossless and lossy, in the layout proj.c writes, with and
   without the header CRC. Decodes agree with the stream's own decode (lossless: the source frames exactly) whole, as a row band and as a
   frame prefix; the text field and the skeleton read back; a flipped byte in each part and a truncated container are refused. */
static size_t mk_upc(uint8_t *c, const uint16_t *const *fr, int n, int H, int W, float step, int hcrc, const uint8_t *sk, size_t skn, size_t *ps)
{
    static const pc_noise m = {1.5f, 300, 25};
    char text[256];
    const int tl = snprintf(text, sizeof text, "source synth/x.h5\nsize %d\netag 0\nkind %s\nstep %g\n%s", n * H * W * 2 + (int)skn,
                            step > 0 ? "proj" : "dark", step, hcrc ? "hcrc 00000000\n" : "");
    size_t p = 0;
    uint32_t u;
    uint64_t q;
    memcpy(c, "UPF1", 4), p = 4;
    u = (uint32_t)tl, memcpy(c + p, &u, 4), p += 4;
    memcpy(c + p, text, (size_t)tl), p += (size_t)tl;
    const size_t zl = ZSTD_compress(c + p + 8, ZSTD_compressBound(skn), sk, skn, 3);
    q = zl, memcpy(c + p, &q, 8), p += 8 + zl;
    u = (uint32_t)n, memcpy(c + p, &u, 4), p += 4;
    for (int f = 0; f < n; f++) q = (uint64_t)(1000 + f * H * W * 2), memcpy(c + p, &q, 8), p += 8;
    for (int f = 0; f < n; f++) u = (uint32_t)crc32(0, (const uint8_t *)fr[f], (uInt)(H * W * 2)), memcpy(c + p, &u, 4), p += 4;
    const size_t el = pc_encode(fr, n, H, W, step, &m, c + p + 8);
    q = el, memcpy(c + p, &q, 8), p += 8;
    *ps = p;
    if (hcrc) {
        char hx[9];
        snprintf(hx, sizeof hx, "%08x", upc_hcrc_of(c, (size_t)tl, p));
        memcpy(c + 8 + tl - 9, hx, 8);
    }
    p += el;
    u = (uint32_t)crc32(0, c, (uInt)p), memcpy(c + p, &u, 4), p += 4;
    memcpy(c + p, "UPFE", 4);
    return p + 4;
}

int test_upc_synth(void)
{
    enum { N = 5, H = 37, W = 53 };
    uint16_t *src = malloc(sizeof *src * N * H * W);
    const uint16_t *fr[N];
    uint64_t r = 7;
    for (int i = 0; i < N * H * W; i++) {
        r = r * 6364136223846793005ull + 1442695040888963407ull;
        const int f = i / (H * W), y = i / W % H, x = i % W;
        src[i] = (uint16_t)(2000 + 800 * sin(0.2 * x + 0.1 * f) * cos(0.15 * y) + (int)(r >> 59));
    }
    for (int f = 0; f < N; f++) fr[f] = src + f * H * W;
    uint8_t sk[3000];
    for (int i = 0; i < 3000; i++) sk[i] = (uint8_t)(i * 31 >> 3);
    const size_t cap = 4096 + ZSTD_compressBound(sizeof sk) + pc_bound(H, W, N);
    uint8_t *c = malloc(cap);
    float *ref = malloc(sizeof *ref * N * H * W);
    int bad = 0, nchk = 0;
    for (int lossy = 0; lossy < 2; lossy++)
        for (int hc = 0; hc < 2; hc++) {
            size_t ps;
            const size_t n = mk_upc(c, fr, N, H, W, lossy ? 1.0f : 0, hc, sk, sizeof sk, &ps);
            uint64_t el;
            memcpy(&el, c + ps - 8, 8);
            bad |= pc_decode(c + ps, el, N, ref, nullptr);
            if (!lossy)
                for (int i = 0; i < N * H * W; i++) bad |= ref[i] != src[i];
            upc_frames F;
            /* whole, a band, a prefix */
            int r0 = upc_decode(c, n, &F, 0, 0, 0);
            bad |= r0 || F.n != N || F.H != H || F.W != W || memcmp(F.f, ref, sizeof *ref * N * H * W);
            if (!r0) free(F.f);
            r0 = upc_decode(c, n, &F, 0, 5, 20);
            for (int f = 0; !r0 && f < N; f++) bad |= memcmp(F.f + (size_t)f * 15 * W, ref + ((size_t)f * H + 5) * W, sizeof *ref * 15 * W) != 0;
            bad |= r0 || F.H != 15 || F.Hfull != H;
            if (!r0) free(F.f);
            r0 = upc_decode(c, n, &F, 2, 0, 0);
            bad |= r0 || F.n != 2 || memcmp(F.f, ref, sizeof *ref * 2 * H * W);
            if (!r0) free(F.f);
            char v[32];
            size_t sl = 0;
            uint8_t *s = upc_skeleton(c, n, &sl);
            bad |= upc_field(c, n, "kind", v, sizeof v) || strcmp(v, lossy ? "proj" : "dark") || !s || sl != sizeof sk || memcmp(s, sk, sl);
            free(s);
            bad |= upc_hcrc(c, n) != hc;
            {   /* the tag: a flipped letter of "hcrc" (with a CRC) or of the old last line's "step" (without): refused, also on a band decode
                   (before, a container whose tag was damaged read as one from before the CRC, and a band decode checked nothing) */
                uint32_t tl0;
                memcpy(&tl0, c + 4, 4);
                size_t ls = 8 + tl0 - 1;
                while (ls > 8 && c[ls - 1] != '\n') ls--;   /* the text's last line */
                c[ls + 1] ^= 0x01;
                upc_frames G;
                const int th = upc_hcrc(c, n), tb = upc_decode(c, n, &G, 0, 5, 20);
                if (!tb) free(G.f);
                c[ls + 1] ^= 0x01;
                bad |= th != -1 || tb != -1;
                nchk++;
            }
            /* corrupt: the text, the skeleton, the frame table, the stream length, a payload byte near the end, the footer; truncated */
            uint32_t tl;
            memcpy(&tl, c + 4, 4);
            const size_t at[] = {10, 8 + tl - 20, 8 + tl + 20, 8 + tl + 300, ps - 20, ps - 3, n - 40, n - 2};
            for (size_t k = 0; k < sizeof at / sizeof *at; k++) {
                c[at[k]] ^= 0x10;
                const int rr = upc_decode(c, n, &F, 0, 0, 0);
                if (!rr) free(F.f);
                bad |= rr != -1;
                c[at[k]] ^= 0x10;
                nchk++;
            }
            const int rt = upc_decode(c, n - 9, &F, 0, 0, 0);
            if (!rt) free(F.f);
            bad |= rt != -1;
            nchk++;
        }
    printf("  upc_synth: lossless and lossy containers with and without the header CRC: whole, band and prefix decodes agree, %d corruptions "
           "refused: %s\n", nchk, bad ? "NO" : "yes");
    free(src), free(c), free(ref);
    return bad;
}
ULTRA_TEST(upc_synth);

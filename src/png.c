#include "png.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

static uint32_t be32(const uint8_t *p) { return (uint32_t)p[0] << 24 | p[1] << 16 | p[2] << 8 | p[3]; }

static int paeth(int a, int b, int c)
{
    int p = a + b - c, pa = abs(p - a), pb = abs(p - b), pc = abs(p - c);
    return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

uint8_t *png_read(const char *path, int *w, int *h, int *ch)
{
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    rewind(f);
    uint8_t *buf = n >= 0 ? malloc((size_t)n + 1) : nullptr, *raw = nullptr, *out = nullptr;
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(buf); return nullptr; }
    fclose(f);
    if (n < 33 || memcmp(buf, "\x89PNG\r\n\x1a\n", 8) || memcmp(buf + 12, "IHDR", 4)) goto fail;
    uint32_t W = be32(buf + 16), H = be32(buf + 20);
    int depth = buf[24], ct = buf[25];
    int nc = ct == 0 || ct == 3 ? 1 : ct == 4 ? 2 : ct == 2 ? 3 : ct == 6 ? 4 : 0;
    int bpp = nc * depth / 8 ? nc * depth / 8 : 1;
    if (!nc || buf[28] || !W || !H || (depth != 8 && !((ct == 0 || ct == 3) && (depth == 1 || depth == 2 || depth == 4)) && !(depth == 16 && ct == 0))) goto fail;
    /* W, H < 2^31 (the PNG limit, and the int outputs); the row bytes, the filtered image and the output must fit a size_t */
    if (W > INT32_MAX || H > INT32_MAX) goto fail;
    size_t stride = ((size_t)W * nc * depth + 7) / 8;
    if (stride + 1 > SIZE_MAX / H || (size_t)W * H > SIZE_MAX / (size_t)nc) goto fail;
    raw = malloc((stride + 1) * H);
    if (!raw) goto fail;
    z_stream z = {0};
    if (inflateInit(&z) != Z_OK) goto fail;
    size_t total = (stride + 1) * H, done = 0;
    int zr = Z_OK;
    for (long p = 8; p + 12 <= n && zr == Z_OK;) {
        uint32_t len = be32(buf + p);
        if ((long)len > n - p - 12) break;
        if (!memcmp(buf + p + 4, "IDAT", 4)) {
            z.next_in = buf + p + 8;
            z.avail_in = len;
            while (z.avail_in && zr == Z_OK) {
                z.next_out = raw + done;
                z.avail_out = (uInt)(total - done < 1u << 30 ? total - done : 1u << 30);
                uInt before = z.avail_out;
                zr = inflate(&z, Z_NO_FLUSH);
                done += before - z.avail_out;
                if (!before) break;
            }
        }
        p += 12 + len;
    }
    inflateEnd(&z);
    if (done != total) goto fail;
    for (uint32_t y = 0; y < H; y++) {
        uint8_t *r = raw + y * (stride + 1) + 1, *up = y ? r - stride - 1 : nullptr, ft = r[-1];
        for (size_t x = 0; x < stride; x++) {
            int a = x >= (size_t)bpp ? r[x - bpp] : 0, b = up ? up[x] : 0, c = up && x >= (size_t)bpp ? up[x - bpp] : 0;
            switch (ft) {
            case 0: break;
            case 1: r[x] += a; break;
            case 2: r[x] += b; break;
            case 3: r[x] += (a + b) / 2; break;
            case 4: r[x] += paeth(a, b, c); break;
            default: goto fail;
            }
        }
    }
    size_t on = (size_t)W * H * nc;
    out = malloc(on);
    if (!out) goto fail;
    for (uint32_t y = 0; y < H; y++) {
        const uint8_t *r = raw + y * (stride + 1) + 1;
        if (depth < 8) for (uint32_t x = 0; x < W; x++) {
            int v = r[x * depth / 8] >> (8 - depth - x * depth % 8) & ((1 << depth) - 1);
            out[(size_t)y * W + x] = ct == 3 ? v : v * 255 / ((1 << depth) - 1);
        }
        else if (depth == 16) for (uint32_t x = 0; x < W; x++) out[(size_t)y * W + x] = r[2 * x];
        else memcpy(out + (size_t)y * stride, r, stride);
    }
    *w = (int)W; *h = (int)H; *ch = nc;
    free(buf); free(raw);
    return out;
fail:
    free(buf); free(raw); free(out);
    return nullptr;
}

static void chunk(FILE *f, const char *type, const uint8_t *d, uint32_t n)
{
    uint8_t hd[8] = {n >> 24, n >> 16, n >> 8, n, type[0], type[1], type[2], type[3]};
    fwrite(hd, 1, 8, f);
    if (n) fwrite(d, 1, n, f);
    uint32_t c = (uint32_t)crc32(crc32(0, hd + 4, 4), d, n);
    uint8_t cb[4] = {c >> 24, c >> 16, c >> 8, c};
    fwrite(cb, 1, 4, f);
}

int png_write_gray(const char *path, const uint8_t *pix, int w, int h)
{
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    fwrite("\x89PNG\r\n\x1a\n", 1, 8, f);
    uint8_t ih[13] = {w >> 24, w >> 16, w >> 8, w, h >> 24, h >> 16, h >> 8, h, 8, 0, 0, 0, 0};
    chunk(f, "IHDR", ih, 13);
    static uint8_t ob[1 << 16];
    uint8_t zero = 0;
    z_stream z = {0};
    deflateInit(&z, 6);
    for (int y = 0; y <= h; y++) {
        for (int part = 0; part < 2 && !(y == h && part); part++) {
            if (y < h) {
                z.next_in = part ? (uint8_t *)pix + (size_t)y * w : &zero;
                z.avail_in = part ? (uInt)w : 1;
            } else z.avail_in = 0;
            int fl = y == h ? Z_FINISH : Z_NO_FLUSH;
            do {
                z.next_out = ob;
                z.avail_out = sizeof ob;
                deflate(&z, fl);
                if (z.avail_out < sizeof ob) chunk(f, "IDAT", ob, (uint32_t)(sizeof ob - z.avail_out));
            } while (z.avail_out == 0);
        }
    }
    deflateEnd(&z);
    chunk(f, "IEND", nullptr, 0);
    return fclose(f) ? -1 : 0;
}

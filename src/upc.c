/* Reader for the projection containers (.upc) written by the ingest (format: ultra docs/PCODEC.md, "Container .upc"; this is the
   float-decoding half of src/proj.c unpack, reading whole frames or row bands; used by the reconstruction project). "UPF1" | u32 text length | text header | u64 zl | zstd HDF5 skeleton | u32 nf |
   u64 frame offsets[nf] | u32 frame CRC-32s[nf] | u64 stream length | pcodec stream | u32 CRC-32 of everything before | "UPFE". */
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

/* no container CRC here: the pcodec stream checks its header CRC and each decoded frame's CRC, which cover every byte the decode reads;
   the container CRC would be a second pass over the whole file */
int upc_decode(const uint8_t *c, size_t n, upc_frames *F, int upto, int r0, int r1)
{
    memset(F, 0, sizeof *F);
    if (n < 16 || memcmp(c, "UPF1", 4) || memcmp(c + n - 4, "UPFE", 4)) return -1;
    uint32_t tl, nf;
    uint64_t zl, el;
    memcpy(&tl, c + 4, 4);
    if (tl > n - 16) return -1;
    size_t p = 8 + tl;
    memcpy(&zl, c + p, 8), p += 8;
    if (zl > n - p || n - p - zl < 4) return -1;
    p += zl;
    memcpy(&nf, c + p, 4), p += 4;
    if ((uint64_t)nf * 12 + 8 > n - p) return -1;
    p += (size_t)nf * 12;
    memcpy(&el, c + p, 8), p += 8;
    float step;
    int H, W, nn;
    if (!nf || el > n - p || pc_info(c + p, el, &H, &W, &nn, &step) || nn != (int)nf) return -1;
    if (upto <= 0 || upto > nn) upto = nn;
    const int band = r1 > r0;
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

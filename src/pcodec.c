#include "pcodec.h"
#include "ultra.h"
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

enum { NT = 13, NCTX = 16, NTOK = 56, SB = 12, TOT = 1 << SB, RL = 1 << 23, WS = 12 };   /* taps, contexts, tokens, rANS scale */
static const int TAP_USE[3] = {6, 11, 12};   /* spatial taps used by frame 0, + t-1 by frame 1, + t-2 from frame 2 on */
#define HDR(n, ncell) (4 + 4 + 12 + 16 + 3 * NT * 4 + 4 + (size_t)(ncell) * 4 + (size_t)((n) + 1) * 8 + (size_t)(n) * 4 + 4)

static void put32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static uint32_t get32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static int bitlen(uint32_t v) { return v ? 32 - __builtin_clz(v) : 0; }

/* ---------- the transform ---------- */
static float gat(float z, const pc_noise *m) { return 2 / m->gain * sqrtf(fmaxf(m->gain * (z - m->offset) + 0.375f * m->gain * m->gain + m->rvar, 0)); }

/* ---------- prediction: causal taps of frame c (row y), previous frames p1, p2 ---------- */
static void taps(const uint16_t *c, const uint16_t *p1, const uint16_t *p2, int W, int x, int64_t *t)
{
    const uint16_t *u = c - W;
    t[0] = c[x - 1], t[1] = u[x], t[2] = u[x - 1], t[3] = u[x + 1], t[4] = c[x - 2], t[5] = u[x - W];
    t[6] = p1 ? p1[x] : 0, t[7] = p1 ? p1[x - 1] : 0, t[8] = p1 ? p1[x + 1] : 0, t[9] = p1 ? p1[x - W] : 0, t[10] = p1 ? p1[x + W] : 0;
    t[11] = p2 ? p2[x] : 0;
}
static int predict(const uint16_t *c, const uint16_t *p1, const uint16_t *p2, int H, int W, int y, int x, const int32_t *w, int qmax)
{
    if (y < 2 || x < 2 || x >= W - 2 || (p1 && y >= H - 1)) return p1 ? p1[x] : x ? c[x - 1] : y ? c[x - W] : 0;
    int64_t t[NT], s = w[NT - 1];   /* all weights, the constant too, in units of 1/4096 */
    taps(c, p1, p2, W, x, t);
    for (int i = 0; i < NT - 1; i++) s += w[i] * t[i];
    s = (s + (1 << (WS - 1))) >> WS;
    return s < 0 ? 0 : s > qmax ? qmax : (int)s;
}
/* least squares over a subsample of the group's interior pixels: weights of taps 0..k-1 and the constant, x 4096 */
static void fit(const uint16_t *const *q, int n, int H, int W, int set, int32_t *w)
{
    const int k = TAP_USE[set];
    double A[NT][NT] = {}, b[NT] = {};
    const int f0 = set, step = n > 12 ? n / 12 : 1;
    for (int f = f0; f < n; f += set == 0 ? step : (set == 1 ? n : step)) {
        const uint16_t *c = q[f], *p1 = set ? q[f - 1] : nullptr, *p2 = set == 2 ? q[f - 2] : nullptr;
        for (int y = 2; y < H - 1; y += 3)
            for (int x = 2 + y % 5; x < W - 2; x += 5) {
                int64_t ti[NT];
                taps(c + (size_t)y * W, p1 ? p1 + (size_t)y * W : nullptr, p2 ? p2 + (size_t)y * W : nullptr, W, x, ti);
                double t[NT];
                for (int i = 0; i < k; i++) t[i] = (double)ti[i];
                t[k] = 1;
                const double v = c[(size_t)y * W + x];
                for (int i = 0; i <= k; i++) {
                    b[i] += t[i] * v;
                    for (int j = 0; j <= k; j++) A[i][j] += t[i] * t[j];
                }
            }
    }
    for (int i = 0; i <= k; i++) A[i][i] += 1e-6 * (A[i][i] + 1);
    for (int i = 0; i <= k; i++) {   /* Gauss-Jordan with partial pivoting */
        int p = i;
        for (int r = i + 1; r <= k; r++) if (fabs(A[r][i]) > fabs(A[p][i])) p = r;
        for (int j = 0; j <= k; j++) { const double t = A[i][j]; A[i][j] = A[p][j], A[p][j] = t; }
        const double t = b[i]; b[i] = b[p], b[p] = t;
        for (int r = 0; r <= k; r++) {
            if (r == i || A[i][i] == 0) continue;
            const double m = A[r][i] / A[i][i];
            for (int j = 0; j <= k; j++) A[r][j] -= m * A[i][j];
            b[r] -= m * b[i];
        }
    }
    memset(w, 0, NT * 4);
    for (int i = 0; i < k; i++) w[i] = A[i][i] ? (int32_t)lrint(b[i] / A[i][i] * (1 << WS)) : 0;
    w[NT - 1] = A[k][k] ? (int32_t)lrint(fmax(fmin(b[k] / A[k][k] * (1 << WS), 1e9), -1e9)) : 0;
}

/* ---------- tokens: zigzag residual, 32 direct values, then exponent + next bit with raw extra bits ---------- */
static int token(int r, uint32_t *extra, int *ne)
{
    const uint32_t z = r >= 0 ? 2u * (uint32_t)r : 2u * (uint32_t)-r - 1;
    if (z < 32) return *ne = 0, (int)z;
    const int n = bitlen(z) - 1;
    *ne = n - 1, *extra = z & ((1u << (n - 1)) - 1);
    return 32 + 2 * (n - 5) + (int)(z >> (n - 1) & 1);
}
static int ctx_of(const int32_t *rc, const int32_t *ru, int x, int W)
{
    const int a = abs(x ? rc[x - 1] : 0) + abs(ru[x]) + ((abs(x ? ru[x - 1] : 0) + abs(x + 1 < W ? ru[x + 1] : 0)) >> 1);
    const int c = bitlen((uint32_t)a);
    return c < NCTX ? c : NCTX - 1;
}
/* counts -> 12-bit frequencies, every used token >= 1 */
static void normalise(const uint32_t *cnt, uint16_t *f)
{
    uint64_t n = 0;
    for (int i = 0; i < NTOK; i++) n += cnt[i];
    if (!n) { memset(f, 0, NTOK * 2); return; }
    int sum = 0, big = 0;
    for (int i = 0; i < NTOK; i++) {
        f[i] = cnt[i] ? (uint16_t)fmax(1, floor((double)cnt[i] * TOT / n)) : 0;
        sum += f[i], big = f[i] > f[big] ? i : big;
    }
    while (sum != TOT) {   /* fix the rounding on the largest entries that can take it */
        int d = TOT - sum, best = -1;
        for (int i = 0; i < NTOK; i++)
            if (f[i] && (d > 0 || f[i] > 1) && (best < 0 || f[i] > f[best])) best = i;
        const int a = d > 0 ? d : (f[best] - 1 < -d ? f[best] - 1 : -d);
        f[best] = (uint16_t)(f[best] + (d > 0 ? a : -a)), sum += d > 0 ? a : -a;
    }
}

size_t pc_bound(int H, int W, int n)
{
    /* worst case per pixel: token <= 2 bytes of rANS + 16 extra bits */
    return HDR(n, 1 << 17) + (size_t)n * (NCTX * NTOK * 2 + 8 + (size_t)H * W * 4 + 16);
}

/* ---------- encoder ---------- */
static size_t enc_frame(const uint16_t *c, const uint16_t *p1, const uint16_t *p2, int H, int W, const int32_t *w, int qmax, uint8_t *dst, void *scratch)
{
    const size_t N = (size_t)H * W;
    uint8_t *tok = scratch, *cx = tok + N;
    int32_t *rr = (int32_t *)(tok + ((2 * N + 15) & ~(size_t)7));
    uint32_t cnt[NCTX][NTOK] = {};
    /* extra bits go straight after the frequency table + rANS block, which are placed once known: stage them at the end of dst */
    uint8_t *eb = dst + NCTX * NTOK * 2 + 4 + N * 2 + 16, *e = eb;
    uint64_t acc = 0;
    int na = 0;
    memset(rr, 0, (size_t)W * 8);
    for (int y = 0; y < H; y++) {
        int32_t *rc = rr + (size_t)(y & 1) * W, *ru = rr + (size_t)(~y & 1) * W;
        const uint16_t *cr = c + (size_t)y * W, *a1 = p1 ? p1 + (size_t)y * W : nullptr, *a2 = p2 ? p2 + (size_t)y * W : nullptr;
        for (int x = 0; x < W; x++) {
            const int r = cr[x] - predict(cr, a1, a2, H, W, y, x, w, qmax), k = ctx_of(rc, ru, x, W);
            uint32_t ex = 0;
            int ne;
            const int t = token(r, &ex, &ne);
            rc[x] = r, tok[(size_t)y * W + x] = (uint8_t)t, cx[(size_t)y * W + x] = (uint8_t)k, cnt[k][t]++;
            for (acc |= (uint64_t)ex << na, na += ne; na >= 8; na -= 8) *e++ = (uint8_t)acc, acc >>= 8;
        }
    }
    if (na) *e++ = (uint8_t)acc;
    uint16_t f[NCTX][NTOK], cum[NCTX][NTOK];
    for (int k = 0; k < NCTX; k++) {
        normalise(cnt[k], f[k]);
        for (int t = 0, s = 0; t < NTOK; t++) cum[k][t] = (uint16_t)s, s += f[k][t];
    }
    /* rANS, backwards into the space before the extra bits */
    uint8_t *end = eb, *p = end;
    uint32_t x = RL;
    for (size_t i = N; i-- > 0;) {
        const int k = cx[i], t = tok[i];
        const uint32_t fq = f[k][t], xm = ((RL >> SB) << 8) * fq;
        while (x >= xm) *--p = (uint8_t)x, x >>= 8;
        x = (x / fq << SB) + x % fq + cum[k][t];
    }
    p -= 4, put32(p, x);
    const size_t rl = (size_t)(end - p), el = (size_t)(e - eb);
    memcpy(dst, f, sizeof f);
    put32(dst + sizeof f, (uint32_t)rl);
    memmove(dst + sizeof f + 4, p, rl);
    memmove(dst + sizeof f + 4 + rl, eb, el);
    return sizeof f + 4 + rl + el;
}

/* the raw fallback (mode 2): the group's source frames as little-endian u16, so no input expands by more than the header.
   Chosen when the coded group would be larger; it is lossless whatever step was asked for. */
static size_t enc_raw(const uint16_t *const *frames, int n, int H, int W, uint8_t *dst)
{
    const size_t N = (size_t)H * W;
    memset(dst, 0, HDR(n, 0));
    memcpy(dst, "UPC1", 4), dst[4] = 1, dst[5] = 2;
    put32(dst + 8, (uint32_t)H), put32(dst + 12, (uint32_t)W), put32(dst + 16, (uint32_t)n);
    uint8_t *o = dst + 36 + 3 * NT * 4 + 4, *crc = o + (size_t)(n + 1) * 8, *pay = crc + (size_t)n * 4 + 4;
    for (int f = 0; f <= n; f++) {
        const uint64_t a = (uint64_t)f * N * 2;
        memcpy(o + (size_t)f * 8, &a, 8);
        if (f == n) break;
        uint8_t *d = pay + a;
        for (size_t i = 0; i < N; i++) d[2 * i] = (uint8_t)frames[f][i], d[2 * i + 1] = (uint8_t)(frames[f][i] >> 8);
        put32(crc + (size_t)f * 4, (uint32_t)crc32(0, d, (uInt)(N * 2)));
    }
    put32(crc + (size_t)n * 4, (uint32_t)crc32(0, dst, (uInt)(crc + (size_t)n * 4 - dst)));
    return (size_t)(pay - dst) + (size_t)n * N * 2;
}

size_t pc_encode(const uint16_t *const *frames, int n, int H, int W, float step, const pc_noise *m, uint8_t *dst)
{
    const size_t N = (size_t)H * W;
    const int lossy = step > 0;
    int qmax = 65535, ncell = 0;
    if (lossy) {   /* q is u16 and the decoder takes at most 2^17 cells (pc_info): a step too fine for the model is refused, not wrapped */
        const double qm = gat(65535, m) / step + 1;
        if (!(qm < 65535 && qm + 1 <= 1 << 17)) {
            fprintf(stderr, "pcodec: step %g is too fine for the noise model (gain %g): %.0f levels, at most 65534\n", step, m->gain, qm);
            return 0;
        }
        qmax = (int)lrintf(gat(65535, m) / step) + 1, ncell = qmax + 1;
    }
    const uint16_t **q = malloc(sizeof *q * n);
    uint16_t *qb = lossy ? malloc(N * n * 2) : nullptr;
    float *cell = lossy ? malloc((size_t)ncell * 4) : nullptr;
    int32_t *lo = lossy ? malloc((size_t)ncell * 4) : nullptr, *hi = lossy ? malloc((size_t)ncell * 4) : nullptr;
    void *scratch = malloc(N * 2 + 16 + (size_t)W * 8 + 64);
    if (!q || !scratch || (lossy && (!qb || !cell || !lo || !hi))) {
        fprintf(stderr, "pcodec: out of memory for %d frames of %d x %d\n", n, H, W);
        free(q), free(qb), free(cell), free(lo), free(hi), free(scratch);
        return 0;
    }
    for (int f = 0; f < n; f++) q[f] = frames[f];
    if (lossy) {
        for (int f = 0; f < n; f++) {
            q[f] = qb + f * N;
            for (size_t i = 0; i < N; i++) qb[f * N + i] = (uint16_t)lrintf(gat(frames[f][i], m) / step);
        }
        /* decoded value of a cell: the midpoint of the source integers in it, minus g step^2 / 12. The noise (about one step wide in u)
           spreads each pixel over several cells; the error of the midpoint has mean (w^2 - 1)/12 slope-weighted, w the cell width in ADU,
           which grows as w^2 = step^2 (g (z - offset) + ...): E[midpoint - z] = d(w^2)/dz / 12 = g step^2 / 12. The integer midpoint
           matters: the inverse transform of the cell centre is off by up to 1/2 ADU per cell, which does not average out at a fixed level. */
        for (int i = 0; i < ncell; i++) lo[i] = -1;
        for (int z = 0; z < 65536; z++) {
            const int i = (int)lrintf(gat((float)z, m) / step);
            if (lo[i] < 0) lo[i] = z;
            hi[i] = z;
        }
        for (int i = 0; i < ncell; i++) {
            const double g = m->gain, a = g * i * step / 2;
            cell[i] = (float)(lo[i] < 0 ? (a * a - 0.375 * g * g - m->rvar) / g + m->offset : (lo[i] + hi[i]) / 2.0 - g * step * step / 12);
        }
    }
    free(lo), free(hi);
    int32_t w[3][NT];
    for (int k = 0; k < 3; k++) fit(q, n, H, W, k, w[k]);
    uint8_t *h = dst;
    memcpy(h, "UPC1", 4), h[4] = 1, h[5] = (uint8_t)lossy, h[6] = h[7] = 0;
    put32(h + 8, (uint32_t)H), put32(h + 12, (uint32_t)W), put32(h + 16, (uint32_t)n);
    const float pf[4] = {step, lossy ? m->gain : 0, lossy ? m->offset : 0, lossy ? m->rvar : 0};
    memcpy(h + 20, pf, 16), memcpy(h + 36, w, sizeof w);
    uint8_t *o = h + 36 + sizeof w;
    put32(o, (uint32_t)ncell);
    if (ncell) memcpy(o + 4, cell, (size_t)ncell * 4);
    o += 4 + (size_t)ncell * 4;
    uint64_t *off = (uint64_t *)o;   /* aligned enough for memcpy-free use on x86; written via memcpy below for portability */
    uint8_t *crc = o + (size_t)(n + 1) * 8, *pay = crc + (size_t)n * 4 + 4, *wp = pay;
    for (int f = 0; f < n; f++) {
        const uint64_t a = (uint64_t)(wp - pay);
        memcpy(o + (size_t)f * 8, &a, 8);
        const size_t l = enc_frame(q[f], f ? q[f - 1] : nullptr, f > 1 ? q[f - 2] : nullptr, H, W, w[f < 2 ? f : 2], qmax, wp, scratch);
        put32(crc + (size_t)f * 4, (uint32_t)crc32(0, wp, (uInt)l));
        wp += l;
    }
    const uint64_t a = (uint64_t)(wp - pay);
    memcpy(o + (size_t)n * 8, &a, 8);
    (void)off;
    put32(crc + (size_t)n * 4, (uint32_t)crc32(0, h, (uInt)(crc + (size_t)n * 4 - h)));
    free(scratch), free(cell);
    free(qb), free(q);
    const size_t len = (size_t)(wp - dst);
    return len > HDR(n, 0) + N * 2 * n ? enc_raw(frames, n, H, W, dst) : len;
}

/* ---------- decoder ---------- */
int pc_info(const uint8_t *s, size_t len, int *H, int *W, int *n, float *step)
{
    if (len < HDR(0, 0) || memcmp(s, "UPC1", 4) || s[4] != 1 || s[5] > 2) return -1;
    *H = (int)get32(s + 8), *W = (int)get32(s + 12), *n = (int)get32(s + 16);
    memcpy(step, s + 20, 4);
    const uint32_t nc = get32(s + 36 + 3 * NT * 4);
    if (*H < 1 || *W < 1 || *n < 1 || *H > 1 << 16 || *W > 1 << 16 || *n > 1 << 20 || nc > 1 << 17 || len < HDR(*n, nc)) return -1;
    if ((s[5] == 1 && !(*step > 0)) || (s[5] != 1 && nc) || (s[5] == 2 && *step != 0)) return -1;
    return get32(s + HDR(*n, nc) - 4) == (uint32_t)crc32(0, s, (uInt)(HDR(*n, nc) - 4)) ? 0 : -1;
}

typedef struct { const uint8_t *p, *e; uint64_t acc; int na; } bitr;
/* k <= 25 */
static inline uint32_t bits(bitr *b, int k)
{
    if (b->na < k) {
        if (b->e - b->p >= 8) {   /* refill whole bytes from one 8-byte load */
            uint64_t v;
            memcpy(&v, b->p, 8);
            const int take = (63 - b->na) >> 3;
            b->acc |= v << b->na, b->p += take, b->na += take * 8;
        } else
            while (b->na < k) b->acc |= (uint64_t)(b->p < b->e ? *b->p++ : 0) << b->na, b->na += 8;
    }
    const uint32_t v = (uint32_t)(b->acc & ((1ull << k) - 1));
    b->acc >>= k, b->na -= k;
    return v;
}
enum { TBAD = 63 };   /* the token of an empty context's slots: no valid stream reaches it */
typedef struct { uint32_t x; const uint8_t *p, *pe; bitr b; int bad; } rstate;
/* the zigzag residual of a token >= 32 (its extra bits) */
static uint32_t extra(rstate *S, uint32_t t)
{
    S->bad |= t >= NTOK;
    const int nn = ((int)t - 32) / 2 + 5;
    return 1u << nn | (t & 1) << (nn - 1) | bits(&S->b, nn - 1);
}
/* one symbol in context k: the rANS step (sym: slot -> token per context; fc: freq | cum << 16 per context and token) */
#define DSYM(k, x, p, z, RENORM)                                                                                                       \
    do {                                                                                                                               \
        const uint32_t sl_ = x & (TOT - 1), t_ = sym[(k) * TOT + sl_], e_ = fc[(k) * 64 + t_];                                         \
        x = (e_ & 0xffff) * (x >> SB) + sl_ - (e_ >> 16);                                                                              \
        RENORM();                                                                                                                      \
        z = t_ < 32 ? t_ : extra(&S, t_);                                                                                              \
    } while (0)
/* at most two bytes: x >= 2^11 after a step; the caller guarantees two readable bytes per symbol */
#define RENORM_FAST()                                                                                                                  \
    do {                                                                                                                               \
        const uint32_t nb_ = (x < RL) + (x < (RL >> 8)), two_ = (uint32_t)p[0] << 8 | p[1];                                            \
        x = x << (8 * nb_) | two_ >> (16 - 8 * nb_);                                                                                   \
        p += nb_;                                                                                                                      \
    } while (0)
#define RENORM_SAFE() while (x < RL && p < S.pe) x = x << 8 | *p++
/* context of pixel q (q[0]: the row-above part) after a pixel of magnitude prev; then decode it into q[1] (|r|) and q[2] (r) */
#define ENT(q, RENORM)                                                                                                                 \
    do {                                                                                                                               \
        const uint32_t a_ = (uint32_t)(prev + (q)[0]), ka_ = a_ ? 32 - (uint32_t)__builtin_clz(a_) : 0, k_ = ka_ < NCTX ? ka_ : NCTX - 1; \
        uint32_t z_;                                                                                                                   \
        DSYM(k_, x, p, z_, RENORM);                                                                                                    \
        prev = (int)((z_ + 1) >> 1), (q)[1] = prev, (q)[2] = (int)(z_ >> 1) ^ -(int)(z_ & 1);                                          \
    } while (0)

/* the row-only part of row y's prediction for columns [2, W - 2) (rounding included), int32 (exact when `small`) or int64 */
static void prep_row(const uint16_t *cr, const uint16_t *a1, const uint16_t *a2, int W, const int32_t *w, int small, int32_t *s32, int64_t *sp)
{
    const uint16_t *u = cr - W, *u2 = u - W;
    if (small) {
        const int32_t c0 = w[NT - 1] + (1 << (WS - 1)), w1 = w[1], w2 = w[2], w3 = w[3], w5 = w[5];
        for (int x = 2; x < W - 2; x++) s32[x] = c0 + w1 * u[x] + w2 * u[x - 1] + w3 * u[x + 1] + w5 * u2[x];
        if (a1) {
            const int32_t w6 = w[6], w7 = w[7], w8 = w[8], w9 = w[9], w10 = w[10];
            const uint16_t *a1u = a1 - W, *a1d = a1 + W;
            for (int x = 2; x < W - 2; x++) s32[x] += w6 * a1[x] + w7 * a1[x - 1] + w8 * a1[x + 1];
            for (int x = 2; x < W - 2; x++) s32[x] += w9 * a1u[x] + w10 * a1d[x];
        }
        if (a2) {
            const int32_t w11 = w[11];
            for (int x = 2; x < W - 2; x++) s32[x] += w11 * a2[x];
        }
    } else {
        const int64_t c0 = w[NT - 1] + (1 << (WS - 1)), w1 = w[1], w2 = w[2], w3 = w[3], w5 = w[5];
        for (int x = 2; x < W - 2; x++) sp[x] = c0 + w1 * u[x] + w2 * u[x - 1] + w3 * u[x + 1] + w5 * u2[x];
        if (a1) {
            const int64_t w6 = w[6], w7 = w[7], w8 = w[8], w9 = w[9], w10 = w[10];
            for (int x = 2; x < W - 2; x++) sp[x] += w6 * a1[x] + w7 * a1[x - 1] + w8 * a1[x + 1] + w9 * a1[x - W] + w10 * a1[x + W];
        }
        if (a2) {
            const int64_t w11 = w[11];
            for (int x = 2; x < W - 2; x++) sp[x] += w11 * a2[x];
        }
    }
}
/* columns [x0, x1) of row y by the generic predictor; residuals rs (stride 3). Nonzero: a value out of range */
static int recon_generic(uint16_t *cr, const uint16_t *a1, const uint16_t *a2, int H, int W, int y, const int32_t *w, int qmax, const int32_t *rs, int x0, int x1)
{
    int bad = 0;
    for (int x = x0; x < x1; x++) {
        const int v = predict(cr, a1, a2, H, W, y, x, w, qmax) + rs[3 * x];
        bad |= v < 0 || v > qmax, cr[x] = (uint16_t)v;
    }
    return bad;
}
/* a whole row */
static int recon_row(uint16_t *cr, const uint16_t *a1, const uint16_t *a2, int H, int W, int y, const int32_t *w, int qmax, const int32_t *rs, int small,
                     int32_t *s32, int64_t *sp)
{
    if (y < 2 || W <= 4 || (a1 && y >= H - 1)) return recon_generic(cr, a1, a2, H, W, y, w, qmax, rs, 0, W);
    int bad = recon_generic(cr, a1, a2, H, W, y, w, qmax, rs, 0, 2);
    prep_row(cr, a1, a2, W, w, small, s32, sp);
    if (small) {
        const int32_t w0 = w[0], w4 = w[4];
        int32_t c1 = cr[1], c2 = cr[0];
        for (int x = 2; x < W - 2; x++) {
            const int32_t t = (s32[x] + w0 * c1 + w4 * c2) >> WS, pr = t < 0 ? 0 : t > qmax ? qmax : t, v = pr + rs[3 * x];
            bad |= (uint32_t)v > (uint32_t)qmax, cr[x] = (uint16_t)v, c2 = c1, c1 = v;
        }
    } else {
        const int64_t w0 = w[0], w4 = w[4];
        int64_t c1 = cr[1], c2 = cr[0];
        for (int x = 2; x < W - 2; x++) {
            const int64_t t = (sp[x] + w0 * c1 + w4 * c2) >> WS;
            const int pr = t < 0 ? 0 : t > qmax ? qmax : (int)t, v = pr + rs[3 * x];
            bad |= v < 0 || v > qmax, cr[x] = (uint16_t)v, c2 = c1, c1 = v;
        }
    }
    return bad | recon_generic(cr, a1, a2, H, W, y, w, qmax, rs, W - 2, W);
}
/* Frame decode. The entropy stage (rANS, contexts, extra bits) never depends on pixel values, only on residuals, so it runs one row ahead
   of the reconstruction: row y's symbols and row y - 1's prediction share one loop, and their two serial chains overlap.
   ylim < H: stop after row ylim - 1 (the rest of the stream is not read and its end checks are skipped; the container's CRC covers it).
   o (non-null): rows [r0, r1) as float into o (row stride W): the cell value (lossy, cell non-null) or the integer.
   rr: (8 W + 32) ints of scratch. */
static int dec_frame(const uint8_t *s, size_t len, uint16_t *c, const uint16_t *p1, const uint16_t *p2, int H, int W, const int32_t *w, int qmax, int32_t *rr,
                     int ylim, float *o, int r0, int r1, const float *cell)
{
    uint16_t f[NCTX][NTOK];
    if (len < sizeof f + 8) return -1;
    memcpy(f, s, sizeof f);
    static thread_local uint8_t sym[NCTX * TOT];
    uint32_t fc[NCTX * 64];
    for (int k = 0; k < NCTX; k++) {
        int sum = 0;
        for (int t = 0; t < NTOK; t++) {
            const int fq = f[k][t];
            fc[k * 64 + t] = (uint32_t)fq | (uint32_t)sum << 16;
            if (sum < TOT) memset(sym + k * TOT + sum, t, (size_t)(fq < TOT - sum ? fq : TOT - sum));
            sum += fq;
        }
        for (int t = NTOK; t < 64; t++) fc[k * 64 + t] = 1;
        if (sum && sum != TOT) return -1;
        if (!sum) memset(sym + k * TOT, TBAD, TOT);
    }
    const uint32_t rl = get32(s + sizeof f);
    if (rl < 4 || rl > len - sizeof f - 4) return -1;
    rstate S = {get32(s + sizeof f + 4), s + sizeof f + 8, s + sizeof f + 4 + rl, {s + sizeof f + 4 + rl, s + len, 0, 0}, 0};
    /* two rows of (row-above part of the context, |residual|, residual) per pixel with a zero pixel on each side; the prediction's row part */
    int32_t *qa = rr + 3, *qb = rr + 3 * W + 9, *s32 = rr + 6 * W + 10;
    int64_t *sp = (int64_t *)(rr + 6 * W + 12) - 2;
    memset(rr, 0, (size_t)(6 * W + 12) * 4);
    int64_t wsum = 0;   /* int32 is exact when the largest possible partial sum fits */
    for (int i = 0; i < NT - 1; i++) wsum += llabs(w[i]);
    const int small = (int64_t)qmax * wsum + llabs(w[NT - 1]) + (1 << WS) < (1ll << 31);
    const int32_t w0 = w[0], w4 = w[4];
    for (int y = 0; y <= ylim; y++) {
        int32_t *rq = y & 1 ? qb : qa, *rp = y & 1 ? qa : qb;   /* row y's and row y - 1's */
        const int ry = y - 1;   /* the row reconstructed in this pass */
        uint16_t *cp = c + (size_t)ry * W;
        const uint16_t *b1 = p1 ? p1 + (size_t)ry * W : nullptr, *b2 = p2 ? p2 + (size_t)ry * W : nullptr;
        int bad = 0, done = ry < 0;
        if (y < ylim) {
            for (int x = 0; x < W; x++) rq[3 * x] = rp[3 * x + 1] + ((rp[3 * x - 2] + rp[3 * x + 4]) >> 1);
            uint32_t x = S.x;
            const uint8_t *p = S.p;
            int prev = 0;
            if (S.pe - p >= 2 * (ptrdiff_t)W + 2) {
                int32_t *q = rq;
                if (!done && small && ry >= 2 && W > 4 && !(p1 && ry >= H - 1)) {   /* the fused loop */
                    bad |= recon_generic(cp, b1, b2, H, W, ry, w, qmax, rp + 2, 0, 2);
                    prep_row(cp, b1, b2, W, w, 1, s32, sp);
                    ENT(q, RENORM_FAST);
                    q += 3;
                    ENT(q, RENORM_FAST);
                    q += 3;
                    int32_t c1 = cp[1], c2 = cp[0];
                    const int32_t *rs = rp + 2 + 6;
                    for (int xx = 2; xx < W - 2; xx++, q += 3, rs += 3) {
                        ENT(q, RENORM_FAST);
                        const int32_t t = (s32[xx] + w0 * c1 + w4 * c2) >> WS, pr = t < 0 ? 0 : t > qmax ? qmax : t, v = pr + *rs;
                        bad |= (uint32_t)v > (uint32_t)qmax, cp[xx] = (uint16_t)v, c2 = c1, c1 = v;
                    }
                    ENT(q, RENORM_FAST);
                    q += 3;
                    ENT(q, RENORM_FAST);
                    bad |= recon_generic(cp, b1, b2, H, W, ry, w, qmax, rp + 2, W - 2, W);
                    done = 1;
                } else
                    for (const int32_t *qe = q + 3 * W; q < qe; q += 3) ENT(q, RENORM_FAST);
            } else
                for (int32_t *q = rq, *qe = rq + 3 * W; q < qe; q += 3) ENT(q, RENORM_SAFE);
            S.x = x, S.p = p;
            if (S.bad) return -1;
        }
        if (!done) bad |= recon_row(cp, b1, b2, H, W, ry, w, qmax, rp + 2, small, s32, sp);
        if (bad) return -1;
        if (o && ry >= r0 && ry < r1) {
            float *orow = o + (size_t)(ry - r0) * W;
            if (cell)
                for (int x = 0; x < W; x++) orow[x] = cell[cp[x]];
            else
                for (int x = 0; x < W; x++) orow[x] = cp[x];
        }
    }
    return ylim < H || (S.x == RL && S.p == S.pe) ? 0 : -1;
}

/* frames 0 .. upto-1 into f32 / u16 (full frames), or with r1 > r0 only rows [r0, r1) of each frame into f32 (frame stride (r1 - r0) W) */
static int decode(const uint8_t *s, size_t len, int upto, float *f32, uint16_t *u16, int r0, int r1)
{
    int H, W, n;
    float step;
    if (pc_info(s, len, &H, &W, &n, &step) || upto > n) return -1;
    const size_t N = (size_t)H * W;
    const int band = r1 > r0;
    if (band && (r0 < 0 || r1 > H || u16)) return -1;
    const size_t i0 = band ? (size_t)r0 * W : 0, i1 = band ? (size_t)r1 * W : N, NO = i1 - i0;
    const int lossy = s[5] == 1;
    int32_t w[3][NT];
    memcpy(w, s + 36, sizeof w);
    const uint8_t *o = s + 36 + sizeof w;
    const uint32_t nc = get32(o);
    float *cell = malloc((size_t)nc * 4 + 4);
    memcpy(cell, o + 4, (size_t)nc * 4);
    o += 4 + (size_t)nc * 4;
    const uint8_t *crc = o + (size_t)(n + 1) * 8, *pay = crc + (size_t)n * 4 + 4;
    const size_t plen = len - (size_t)(pay - s);
    const int qmax = lossy ? (int)nc - 1 : 65535;
    uint16_t *ring = malloc(N * 2 * 3);
    int32_t *rr = malloc((size_t)(8 * W + 32) * 4);
    int rc = 0;
    for (int f = 0; f < upto && !rc; f++) {
        uint64_t a, b;
        memcpy(&a, o + (size_t)f * 8, 8), memcpy(&b, o + (size_t)(f + 1) * 8, 8);
        if (a > b || b > plen || get32(crc + (size_t)f * 4) != (uint32_t)crc32(0, pay + a, (uInt)(b - a))) { rc = -1; break; }
        if (s[5] == 2) {   /* raw fallback */
            if (b - a != N * 2) { rc = -1; break; }
            const uint8_t *d = pay + a;
            for (size_t i = i0; i < i1; i++) {
                const uint16_t v = (uint16_t)(d[2 * i] | d[2 * i + 1] << 8);
                if (f32) f32[f * NO + i - i0] = v;
                if (u16) u16[f * NO + i - i0] = v;
            }
            continue;
        }
        uint16_t *c = ring + (size_t)(f % 3) * N, *p1 = f ? ring + (size_t)((f + 2) % 3) * N : nullptr, *p2 = f > 1 ? ring + (size_t)((f + 1) % 3) * N : nullptr;
        /* a band: frame f's row y predicts from row y + 1 of frame f - 1, so frame f needs rows below r1 + (upto - 1 - f) only */
        const int ylim = band && r1 + (upto - f) < H ? r1 + (upto - f) : H;
        rc = dec_frame(pay + a, b - a, c, p1, p2, H, W, w[f < 2 ? f : 2], qmax, rr, ylim, f32 ? f32 + f * NO : nullptr, band ? r0 : 0, band ? r1 : H,
                       lossy ? cell : nullptr);
        for (size_t i = i0; !rc && u16 && i < i1; i++) u16[f * NO + i - i0] = lossy ? (uint16_t)lrintf(fminf(fmaxf(cell[c[i]], 0), 65535)) : c[i];
    }
    free(ring), free(rr), free(cell);
    return rc;
}

int pc_decode(const uint8_t *s, size_t len, int upto, float *f32, uint16_t *u16) { return decode(s, len, upto, f32, u16, 0, 0); }
int pc_decode_rows(const uint8_t *s, size_t len, int upto, int r0, int r1, float *f32) { return r1 > r0 ? decode(s, len, upto, f32, nullptr, r0, r1) : -1; }

int pc_check(const uint16_t *const *frames, int n, int H, int W, const uint8_t *s, size_t len, const pc_noise *m)
{
    int h, w, nn;
    float step;
    if (pc_info(s, len, &h, &w, &nn, &step) || h != H || w != W || nn != n) return -1;
    const size_t N = (size_t)H * W;
    float *d = malloc(N * (size_t)n * sizeof *d);
    if (!d) return -1;
    int bad = pc_decode(s, len, n, d, nullptr) != 0;
    const int lossy = s[5] == 1;
    for (int f = 0; f < n && !bad; f++)
        for (size_t i = 0; i < N && !bad; i++) {
            const float z = frames[f][i], v = d[(size_t)f * N + i];
            /* lossless: exact; lossy: the decoded value in the source's cell or a neighbour (the cell's midpoint, less g step^2 / 12) */
            bad = lossy ? fabsf(gat(v, m) - gat(z, m)) > 1.5f * step + 1e-3f : v != z;
        }
    free(d);
    return bad ? -1 : 0;
}

/* ---------- noise model ---------- */
static int cmpf(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
pc_noise pc_measure(const uint16_t *dark, int nd, const uint16_t *flat, int nf, int H, int W)
{
    const size_t N = (size_t)H * W;
    float *dm = malloc(N * 4), *dv = malloc(N * 4), *r = malloc(N * 4);
    double *g = malloc(sizeof(double) * nf), dmean = 0, gm = 0;
    for (size_t p = 0; p < N; p++) {
        double s = 0, q = 0;
        for (int i = 0; i < nd; i++) { const double x = dark[i * N + p]; s += x, q += x * x; }
        dm[p] = (float)(s / nd), dv[p] = (float)((q - s * s / nd) / (nd - 1)), dmean += s / nd;
    }
    dmean /= N;
    for (int i = 0; i < nf; i++) {
        double s = 0;
        for (size_t p = 0; p < N; p++) s += flat[i * N + p];
        g[i] = s / N - dmean, gm += g[i] / nf;
    }
    for (size_t p = 0; p < N; p++) {
        double s = 0, q = 0;
        for (int i = 0; i < nf; i++) { const double x = (flat[i * N + p] - dm[p]) * gm / g[i]; s += x, q += x * x; }
        const double mean = s / nf, var = (q - s * s / nf) / (nf - 1);
        r[p] = mean > 0 ? (float)((var - dv[p]) / mean) : 0;
    }
    pc_noise m;
    qsort(r, N, 4, cmpf), m.gain = r[N / 2];
    qsort(dv, N, 4, cmpf), m.rvar = dv[N / 2];
    qsort(dm, N, 4, cmpf), m.offset = dm[N / 2];
    free(dm), free(dv), free(r), free(g);
    return m;
}

/* ---------- tests ---------- */
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)
static uint64_t rng(uint64_t *s) { *s += 0x9E3779B97F4A7C15ull; uint64_t z = *s; z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull; z = (z ^ z >> 27) * 0x94D049BB133111EBull; return z ^ z >> 31; }
static double gauss(uint64_t *s) { const double u = ((rng(s) >> 11) + 0.5) / 9007199254740992.0, v = (rng(s) >> 11) / 9007199254740992.0; return sqrt(-2 * log(u)) * cos(6.283185307179586 * v); }
/* synthetic detector frames: flat field with a fixed pattern, an object with edges that moves by a fraction of a pixel per frame,
   Poisson-Gaussian noise of gain g and read sd r around dark level d; optional saturated and zero pixels */
static void synth(uint16_t *z, int n, int H, int W, double g, double d, double r, uint64_t seed, int extremes)
{
    uint64_t s = seed;
    for (int f = 0; f < n; f++)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                const double fl = 20000 * (1 + 0.05 * sin(0.3 * x) * cos(0.2 * y)), cx = x - W / 2.0 - 0.4 * f, t = fabs(cx) < W / 4.0 ? 0.2 + 0.1 * sin(0.7 * cx + y) : 1;
                const double lam = fl * t, v = d + lam + sqrt(g * lam + r * r) * gauss(&s);
                z[((size_t)f * H + y) * W + x] = (uint16_t)fmin(fmax(rint(v), 0), 65535);
            }
    if (extremes)
        for (size_t i = 0; i < (size_t)n * H * W; i += 97) z[i] = rng(&s) & 1 ? 65535 : 0;
}
static int trip(const uint16_t *z, int n, int H, int W, float step, const pc_noise *m, double *bpp)
{
    const size_t N = (size_t)H * W;
    const uint16_t **fp = malloc(sizeof *fp * n);
    for (int f = 0; f < n; f++) fp[f] = z + f * N;
    uint8_t *e = malloc(pc_bound(H, W, n));
    float *o = malloc(N * n * 4);
    uint16_t *o16 = malloc(N * n * 2);
    const size_t len = pc_encode(fp, n, H, W, step, m, e);
    CHECK(len <= pc_bound(H, W, n) && !pc_decode(e, len, n, o, o16));
    *bpp = 8.0 * len / ((double)N * n);
    for (size_t i = 0; i < N * n; i++) {
        if (step == 0) CHECK(o16[i] == z[i] && o[i] == z[i]);
        else {   /* the decoded value is its cell's: same q as the source */
            const float uz = gat(z[i], m) / step, uo = gat(o[i], m) / step;
            CHECK(fabsf(uo - rintf(uz)) <= 0.5f * (uz > 2 ? 0.1f : 1) || rintf(uo) == rintf(uz));
        }
    }
    int H2, W2, n2;
    float s2;
    CHECK(!pc_info(e, len, &H2, &W2, &n2, &s2) && H2 == H && W2 == W && n2 == n && (s2 == step || (s2 == 0 && e[5] == 2)));   /* tiny frames: raw */
    if (n > 1) CHECK(!pc_decode(e, len, 1, o, nullptr));                 /* a prefix of the frames */
    CHECK(pc_decode(e, len - 1, n, o, nullptr) == -1);                    /* truncated */
    e[len / 2] ^= 0x10;                                                   /* corrupt payload or header */
    CHECK(pc_decode(e, len, n, o, nullptr) == -1);
    e[len / 2] ^= 0x10, e[2] ^= 1;
    CHECK(pc_decode(e, len, n, o, nullptr) == -1);
    free(fp), free(e), free(o), free(o16);
    return 0;
}
static int test_pcodec(void)
{
    const pc_noise m = {1.5f, 300, 25};
    const int sz[][3] = {{6, 40, 64}, {3, 37, 53}, {1, 1, 1}, {2, 2, 3}, {4, 5, 1}, {1, 1, 7}};
    double bpp;
    for (int k = 0; k < 6; k++) {
        const int n = sz[k][0], H = sz[k][1], W = sz[k][2];
        uint16_t *z = malloc((size_t)n * H * W * 2);
        for (int ex = 0; ex < 2; ex++) {
            synth(z, n, H, W, m.gain, m.offset, 5, 11 + k, ex);
            for (int s = 0; s < 5; s++) CHECK(!trip(z, n, H, W, (const float[]){0, 0.25f, 0.5f, 1, 2}[s], &m, &bpp));
        }
        uint64_t r = 5;   /* white full-range noise, lossless */
        for (size_t i = 0; i < (size_t)n * H * W; i++) z[i] = (uint16_t)rng(&r);
        CHECK(!trip(z, n, H, W, 0, &m, &bpp));   /* full-range white noise: the raw fallback, at most 16 bits + the header */
        CHECK(bpp <= 16 + 8.0 * HDR(n, 0) / ((double)n * H * W));
        if (k == 0) printf("pcodec: full-range white noise %.2f bits per pixel (raw fallback; coded it would be ~22)\n", bpp);
        free(z);
    }
    return 0;
}
ULTRA_TEST(pcodec);

/* bias: the mean over many frames of decoded pixels with a fixed expected value, against the mean of the sources, at several levels */
static int test_pcodec_bias(void)
{
    const pc_noise m = {1.5f, 300, 25};
    enum { F = 64, H = 16, W = 256 };
    const size_t N = (size_t)H * W;
    uint16_t *z = malloc(N * F * 2);
    float *o = malloc(N * F * 4);
    uint8_t *e = malloc(pc_bound(H, W, F));
    const uint16_t *fp[F];
    for (int f = 0; f < F; f++) fp[f] = z + f * N;
    uint64_t s = 3;
    for (int st = 0; st < 3; st++) {
        const float step = (const float[]){0.5f, 1, 2}[st];
        for (int lv = 0; lv < 4; lv++) {
            const double lam = (const double[]){200, 2000, 9000, 30000}[lv];
            for (size_t i = 0; i < N * F; i++) z[i] = (uint16_t)rint(m.offset + lam + sqrt(m.gain * lam + m.rvar) * gauss(&s));
            CHECK(!pc_decode(e, pc_encode(fp, F, H, W, step, &m, e), F, o, nullptr));
            double d = 0, q = 0;
            for (size_t i = 0; i < N * F; i++) { const double x = o[i] - z[i]; d += x, q += x * x; }
            const double mean = d / (N * F), se = sqrt((q / (N * F) - mean * mean) / (N * F));
            /* the first-order correction leaves 0.003 sigma at 200 ADU and 1 sigma steps (docs/PCODEC.md); allow 4 standard errors + 0.005 sigma */
            const double tol = 4 * se + 0.005 * sqrt(m.gain * lam + m.rvar);
            printf("pcodec_bias: step %.2f level %5.0f ADU: bias %+.4f ADU, standard error %.4f\n", step, lam, mean, se);
            CHECK(fabs(mean) < tol);
        }
    }
    free(z), free(o), free(e);
    return 0;
}
ULTRA_TEST(pcodec_bias);

static int test_pcodec_noise(void)
{
    enum { F = 40, H = 64, W = 96 };
    const size_t N = (size_t)H * W;
    uint16_t *d = malloc(N * F * 2), *fl = malloc(N * F * 2);
    uint64_t s = 9;
    const double g = 1.3, r = 4, off = 290;
    for (int f = 0; f < F; f++) {
        const double beam = 1 + 0.01 * sin(f);   /* the beam's frame-to-frame drift, which the measurement must remove */
        for (size_t p = 0; p < N; p++) {
            const double lam = 18000 * beam * (1 + 0.1 * sin(0.05 * p)), dp = off + 3 * sin(0.3 * p);
            d[f * N + p] = (uint16_t)rint(dp + r * gauss(&s));
            fl[f * N + p] = (uint16_t)rint(dp + lam + sqrt(g * lam + r * r) * gauss(&s));
        }
    }
    const pc_noise m = pc_measure(d, F, fl, F, H, W);
    printf("pcodec_noise: gain %.4f (1.3), read sd %.3f (4), offset %.2f (290)\n", m.gain, sqrt(m.rvar), m.offset);
    CHECK(fabs(m.gain / g - 1) < 0.03 && fabs(sqrt(m.rvar) / r - 1) < 0.05 && fabs(m.offset - off) < 1);
    free(d), free(fl);
    return 0;
}
ULTRA_TEST(pcodec_noise);

/* a row band decodes to the same values as the full frames */
static int test_pcodec_rows(void)
{
    const int H = 37, W = 53, n = 5;
    uint16_t *fr = malloc(sizeof *fr * (size_t)H * W * n);
    const uint16_t *fp[5];
    uint64_t s = 99;
    for (int i = 0; i < H * W * n; i++) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        fr[i] = (uint16_t)(3000 + (i % W) * 40 + (s >> 58));
    }
    for (int f = 0; f < n; f++) fp[f] = fr + (size_t)f * H * W;
    const pc_noise m = {1.5f, 290.0f, 23.0f};
    int bad = 0;
    for (int lossy = 0; lossy < 2; lossy++) {
        uint8_t *e = malloc(pc_bound(H, W, n));
        const size_t len = pc_encode(fp, n, H, W, lossy ? 1.0f : 0.0f, &m, e);
        float *full = malloc(sizeof(float) * H * W * n), *band = malloc(sizeof(float) * H * W * n);
        bad |= pc_decode(e, len, n, full, nullptr) != 0;
        const int r0 = 5, r1 = 19;
        bad |= pc_decode_rows(e, len, n, r0, r1, band) != 0;
        for (int f = 0; f < n && !bad; f++)
            for (int r = r0; r < r1; r++)
                bad |= memcmp(band + ((size_t)f * (r1 - r0) + r - r0) * W, full + ((size_t)f * H + r) * W, sizeof(float) * W) != 0;
        free(e), free(full), free(band);
    }
    free(fr);
    return bad;
}
ULTRA_TEST(pcodec_rows);

/* the encoder's bounds and the value check (rev2-norm 8): a step too fine for the model (over 65534 cells: q would wrap in u16) is refused
   with 0, not encoded into a stream the decoder rejects or reads wrong; pc_check passes a lossless and a lossy stream and fails both
   once a payload value differs (a stream re-encoded from other frames with valid CRCs) */
int test_pcodec_bounds(void)
{
    enum { H = 24, W = 40, n = 3 };
    const pc_noise m = {1.2f, 100, 4};
    uint16_t *a = malloc(sizeof *a * H * W * n), *b = malloc(sizeof *b * H * W * n);
    const uint16_t *fa[n], *fb[n];
    uint64_t r = 5;
    for (int i = 0; i < H * W * n; i++) r = r * 6364136223846793005ull + 1442695040888963407ull, a[i] = b[i] = (uint16_t)(400 + (r >> 33) % 3000);
    b[H * W + 17] += 900;   /* one pixel of frame 1 far off */
    for (int f = 0; f < n; f++) fa[f] = a + f * H * W, fb[f] = b + f * H * W;
    uint8_t *e = malloc(pc_bound(H, W, n));
    const size_t tiny = pc_encode(fa, n, H, W, 1e-3f, &m, e);   /* gat(65535) / 1e-3 ~ 4e5 levels */
    int bad = tiny != 0;
    const float steps[2] = {0, 1};
    int ok[2], off[2];
    for (int k = 0; k < 2; k++) {
        const size_t l = pc_encode(fa, n, H, W, steps[k], &m, e);
        ok[k] = l && !pc_check(fa, n, H, W, e, l, &m);
        off[k] = l && pc_check(fb, n, H, W, e, l, &m) != 0;
        bad |= !ok[k] || !off[k];
    }
    printf("  pcodec: step 1e-3 refused %s; check passes lossless %d lossy %d, catches a changed pixel lossless %d lossy %d\n", tiny ? "NO" : "yes", ok[0],
           ok[1], off[0], off[1]);
    free(a), free(b), free(e);
    return bad;
}
ULTRA_TEST(pcodec_bounds);

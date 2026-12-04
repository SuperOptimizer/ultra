/* GPU conv and element kernels against ref.c's primitives (tests), and `ultra bench` (timing of every conv of NETSPEC 2) */
#include "lg16.h"
#include "bf16.h"
#include "ultra.h"
#include "conv.h"
#include "elem.h"
#include "ref.h"
#include "mx.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "fp.h"
#include <cuda_runtime_api.h>

static uint64_t rng(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static double unif(uint64_t *s) { return ((rng(s) >> 11) + 0.5) * 0x1p-53; }
static double gauss(uint64_t *s) { return sqrt(-2 * log(unif(s))) * cos(6.283185307179586 * unif(s)); }
static_assert(NK == REF_K);
static size_t vol(const int n[3]) { return (size_t)n[0] * n[1] * n[2]; }
static uint8_t *up(const void *h, size_t bytes) { uint8_t *d = gpu_alloc(bytes); gpu_up(d, h, bytes); return d; }
static uint8_t *down(const void *d, size_t bytes) { uint8_t *h = malloc(bytes); gpu_down(h, d, bytes); return h; }
static const tile *tl_up(const int n[3], size_t *nt)
{
    *nt = tiles_make(n, nullptr);
    tile *h = malloc(*nt * sizeof *h);
    tiles_make(n, h);
    const tile *t = (const tile *)up(h, *nt * sizeof *h);
    free(h);
    return t;
}

/* MX4 test tensors. exact: random nibbles at scale byte 127 (values on the e2m1 grid). Otherwise RN of gaussians whose
   magnitude varies by 2^-12 .. 2^12 per (voxel, block), times g */
static uint8_t *mx_rand(int C, size_t V, int exact, double g, uint64_t s)
{
    const size_t nb = C / 32 * V;
    uint8_t *m = malloc(nb * 17);
    if (exact) {
        for (size_t i = 0; i < nb * 16; i++) m[i] = (uint8_t)rng(&s);
        memset(m + nb * 16, 127, nb);
        return m;
    }
    float *x = malloc(V * C * 4);
    for (size_t v = 0; v < V; v++)
        for (int b = 0; b < C / 32; b++) {
            const double a = g * exp2((double)(rng(&s) % 25) - 12);
            for (int c = 0; c < 32; c++) x[v * C + 32 * b + c] = (float)(a * gauss(&s));
        }
    ref_mxenc(x, C, V, 0, m);
    free(x);
    return m;
}
/* effective weights W[rows][ci][27]. exact: e2m1 grid values times 2^-4 with +-6 2^-4 wherever ci % 32 == row % 32, so every
   (tap, out, 32-in) and (tap, in, 32-out) block keeps its scale and RN is lossless; then every conv sum is an exact fp32 number
   (products: multiples of 2^-6, |sum| < 27 1280 36 2^-4 < 2^17). Otherwise He-like gaussians */
static float *w_rand(int rows, int ci, int exact, uint64_t s)
{
    float *W = malloc((size_t)rows * ci * 27 * 4);
    const double sd = sqrt(2.0 / (27.0 * ci));
    for (int o = 0; o < rows; o++)
        for (int k = 0; k < ci; k++)
            for (int t = 0; t < 27; t++) {
                const uint64_t r = rng(&s);
                W[((size_t)o * ci + k) * 27 + t] = !exact ? (float)(sd * gauss(&s))
                                                          : (float)((r & 8 ? -1 : 1) * e2m1_dec(k % 32 == o % 32 ? 7 : r & 7) / 16);
            }
    return W;
}
static float *b_rand(int co, int rows, int exact, uint64_t s)
{
    float *b = calloc(co, 4);
    for (int k = 0; k < rows; k++) b[k] = exact ? (float)((int)(rng(&s) % 512) - 256) / 64 : (float)(0.2 * gauss(&s));
    return b;
}

/* the kernel choices a conv is run with (conv_p kern, grid; conv2_k's weight reuse holds with grid ncbp, not with ncbp + 1) and a
   tile skip mask, or none */
typedef struct { int kern, grid; const char *name; } kvar;
static int kvars(int ci, int co, size_t nt, kvar *k)
{
    int n = 0;
    k[n++] = (kvar){1, 0, "conv_k"};
    if (co % 64 || ci < 64) return n;
    const int ncbp = co / 64;
    k[n++] = (kvar){2, 0, "conv2_k"};
    if (nt * (size_t)ncbp > (size_t)ncbp + 1) {
        k[n++] = (kvar){2, ncbp, "conv2_k reuse"};
        k[n++] = (kvar){2, ncbp + 1, "conv2_k no reuse"};
    }
    return n;
}
/* one conv on the GPU, arguments as ref_conv_p (W the effective weights of the forward conv), kernel kv, tile skip flags tsk
   (device, or nullptr); dresb, dyb: the bf16 stream (conv.h resb, yb) or nullptr */
static void gconv_k(const ref_conv_p *r, const uint8_t *dx, const uint8_t *dres, const uint8_t *dmask, void *dy, const kvar *kv,
                    const uint8_t *tsk, const uint16_t *dresb, uint16_t *dyb)
{
    const size_t mark = gpu_mark(), wb = conv_wbytes(r->ci, r->co);
    uint8_t *w = malloc(wb);
    conv_wpack(r->W, r->ci, r->co, r->rows, r->bwd, w);
    conv_p p = {.x = dx, .w = up(w, wb), .bias = r->bias ? (const float *)up(r->bias, r->co * 4) : nullptr, .res = dres, .mask = dmask,
                .y = dy, .ci = r->bwd ? r->co : r->ci, .co = r->bwd ? r->ci : r->co, .K = r->K, .relu = r->relu, .seed = r->seed,
                .n = {r->n[0], r->n[1], r->n[2]}, .kern = kv ? kv->kern : 0, .grid = kv ? kv->grid : 0, .tskip = tsk, .resb = dresb, .yb = dyb};
    p.tl = tl_up(r->n, &p.nt);
    conv(&p);
    gpu_sync();
    free(w);
    gpu_reset(mark);
}
static void gconv(const ref_conv_p *r, const uint8_t *dx, const uint8_t *dres, const uint8_t *dmask, void *dy)
{
    gconv_k(r, dx, dres, dmask, dy, nullptr, nullptr, nullptr, nullptr);
}
/* the codes a value f may take at scale exponent e when the device's fp32 sum differs from the reference's by at most d: from the code
   of f - d to that of f + d (rounding is monotone), RN or SR with the reference's random bits u16; as decoded values lo .. hi */
static void code_range(float f, float d, int e, uint32_t seed, unsigned u16, float *lo, float *hi)
{
    const float m = exp2i(-e), a = (f - d) * m, b = (f + d) * m;
    const float x = e2m1_dec(seed ? e2m1_sr(a, u16) : e2m1_rn(a)), y = e2m1_dec(seed ? e2m1_sr(b, u16) : e2m1_rn(b));
    *lo = fminf(x, y);
    *hi = fmaxf(x, y);
}
/* GPU MX4 tensor dev vs ref bytes. exact: any differing byte fails. Otherwise, with f the reference's fp32 values before rounding
   ([C][V], conv_test's ref_conv with K = C) and the device's own sums within d = 1e-4 of the block's amax of them: each block's
   scale is one that an amax within d gives, and each value one that a sum within d of f rounds to (RN, or SR with the same key and
   bits: seed). A wrong tap, scale or halo read in one voxel fails it. Also fails on more than 1e-3 of the values differing */
static int cmpx_f(const char *what, const uint8_t *dev, const uint8_t *want, const float *f, uint32_t seed, int C, size_t V, int exact)
{
    uint8_t *got = down(dev, ref_mxbytes(C, V));
    float *a = malloc(V * C * 4), *r = malloc(V * C * 4);
    ref_mxdec(got, C, V, a);
    ref_mxdec(want, C, V, r);
    size_t nd = 0, nblk = 0, nbyte = 0, nout = 0, nself = 0;
    double worst = 0;
    for (size_t i = 0; i < ref_mxbytes(C, V); i++) nbyte += got[i] != want[i];
    const uint8_t *gs = got + (size_t)C / 32 * V * 16;
    for (int b = 0; b < C / 32; b++)
        for (size_t v = 0; v < V; v++) {
            const float *x = a + v * C + 32 * b, *y = r + v * C + 32 * b;
            float am = 0, fa = 0;
            int bd = 0;
            for (int c = 0; c < 32; c++) am = fmaxf(am, fabsf(y[c]));
            if (f) for (int c = 0; c < 32; c++) fa = fmaxf(fa, fabsf(f[(size_t)(32 * b + c) * V + v]));
            const float d = 1e-4f * fa;
            const int eg = (int)gs[(size_t)b * V + v] - 127;
            const int scale_ok = !f || eg == mx_exp(fa, 1.f / 6.f) || eg == mx_exp(fa - d, 1.f / 6.f) || eg == mx_exp(fa + d, 1.f / 6.f);
            uint32_t hh[4][4];
            if (f && seed)
                for (int w = 0; w < 4; w++) sr_hash4(seed, ((uint64_t)b * V + v) * 4 + (uint64_t)w, hh[w]);
            for (int c = 0; c < 32; c++) {
                const unsigned u16 = f && seed ? hh[c >> 3][(c & 7) >> 1] >> (16 * (c & 1)) & 0xffffu : 0;
                if (f && !fp_isnan(y[c])) {   /* the checker itself: the reference's own value is in its range at its own scale */
                    float lo, hi;
                    const int ew = (int)want[(size_t)C / 32 * V * 16 + (size_t)b * V + v] - 127;
                    code_range(f[(size_t)(32 * b + c) * V + v], d, ew, seed, u16, &lo, &hi);
                    const float yw = y[c] * exp2i(-ew);
                    nself += !(lo <= yw && yw <= hi);
                }
                if (fp_isnan(x[c]) || fp_isnan(y[c]) ? fp_isnan(x[c]) && fp_isnan(y[c]) : x[c] == y[c]) continue;   /* NaN equals NaN and nothing else */
                nd++; bd = 1;
                const double e = am > 0 ? fabs(x[c] - y[c]) / am : DBL_MAX;
                if (!fp_le(e, worst)) worst = e;
                if (f) {
                    float lo, hi;
                    code_range(f[(size_t)(32 * b + c) * V + v], d, eg, seed, u16, &lo, &hi);
                    const float xg = x[c] * exp2i(-eg);
                    nout += !scale_ok || fp_isnan(x[c]) || !(lo <= xg && xg <= hi);
                }
            }
            nblk += bd;
        }
    printf("  %-34s %7zu of %9zu values differ (%zu blocks, %zu bytes), worst |diff| / amax %.3f", what, nd, V * C, nblk, nbyte, worst);
    if (f) printf(", %zu beyond the fp32 sums' rounding%s", nout, nself ? " (the checker disagrees with ref.c: wrong)" : "");
    printf("\n");
    free(a); free(r); free(got);
    return exact ? nbyte != 0 : nd * 1000 > V * C || worst > 2.0 / 6 + 1e-6 || nout || nself;
}
static int cmpx(const char *what, const uint8_t *dev, const uint8_t *want, int C, size_t V, int exact)
{
    return cmpx_f(what, dev, want, nullptr, 0, C, V, exact);
}

/* every voxel in exactly one tile, boxes and halos within bounds */
static int test_tiles(void)
{
    static const int sz[][3] = {{37, 50, 61}, {1, 1, 401}, {288, 288, 288}, {9, 9, 9}, {18, 18, 18}, {5, 9, 37}, {64, 3, 100}, {1, 1, 1}};
    int bad = 0;
    for (size_t i = 0; i < sizeof sz / sizeof *sz; i++) {
        const int *n = sz[i];
        const size_t V = vol(n), nt = tiles_make(n, nullptr);
        tile *t = malloc(nt * sizeof *t);
        tiles_make(n, t);
        uint8_t *seen = calloc(V, 1);
        for (size_t k = 0; k < nt; k++) {
            const int bz = t[k].b & 1023, by = t[k].b >> 10 & 1023, bx = t[k].b >> 20;
            if (bz * by * bx > TILE_P || (bz + 2) * (by + 2) * (bx + 2) > TILE_H || !bz || !by || !bx) bad++;
            for (int z = 0; z < bz; z++)
                for (int y = 0; y < by; y++)
                    for (int x = 0; x < bx; x++) {
                        const int zz = t[k].z + z, yy = t[k].y + y, xx = t[k].x + x;
                        if (zz >= n[0] || yy >= n[1] || xx >= n[2]) { bad++; continue; }
                        seen[((size_t)zz * n[1] + yy) * n[2] + xx]++;
                    }
        }
        for (size_t v = 0; v < V; v++) bad += seen[v] != 1;
        printf("  %dx%dx%d: %zu tiles, %.1f %% of the MMA slots used\n", n[0], n[1], n[2], nt, 100.0 * V / (nt * (double)TILE_P));
        free(t); free(seen);
    }
    return bad;
}
ULTRA_TEST(tiles);

/* expand, fold, unfold, concat, split, block copies at offsets, add: bytes against ref.c */
static int test_elem(void)
{
    GPU_TEST_DEV(dev);
    const int n[3] = {6, 10, 14}, h[3] = {3, 5, 7}, C = 96;
    const size_t V = vol(n), Vh = V / 8;
    int bad = 0;
    gpu_open(dev, (size_t)1 << 28);
    uint8_t *ct = malloc(V);
    uint64_t s = 3;
    for (size_t v = 0; v < V; v++) ct[v] = (uint8_t)(v < 256 ? v : rng(&s));
    uint8_t *want = malloc(ref_mxbytes(32, V)), *dx = gpu_alloc(ref_mxbytes(32, V));
    ref_expand(ct, V, want);
    expand(up(ct, V), V, dx);
    bad += cmpx("expand", dx, want, 32, V, 1);
    free(want);
    /* fold and unfold of a C-channel tensor; concat and split; then the offset forms the net uses: unfold into the up half of a
       concat, the skip copied in, and the fold of the skip half of a 2C tensor */
    uint8_t *f = mx_rand(C, V, 0, 1, 5), *e = mx_rand(C, V, 0, 1, 6), *c8 = mx_rand(8 * C, Vh, 0, 1, 7);
    uint8_t *df = up(f, ref_mxbytes(C, V)), *de = up(e, ref_mxbytes(C, V)), *dc8 = up(c8, ref_mxbytes(8 * C, Vh));
    uint8_t *w1 = malloc(ref_mxbytes(8 * C, Vh)), *w2 = malloc(ref_mxbytes(2 * C, V)), *w3 = malloc(ref_mxbytes(C, V)), *w4 = malloc(ref_mxbytes(C, V));
    uint8_t *g1 = gpu_alloc(ref_mxbytes(8 * C, Vh)), *g2 = gpu_alloc(ref_mxbytes(2 * C, V)), *g3 = gpu_alloc(ref_mxbytes(C, V)), *g4 = gpu_alloc(ref_mxbytes(C, V));
    ref_fold(f, C, n, w1);
    fold(df, C, 0, C, n, g1, 8 * C, 0);
    bad += cmpx("fold", g1, w1, 8 * C, Vh, 1);
    ref_unfold(c8, C, n, w3);
    unfold(dc8, 8 * C, 0, C, n, g3, C, 0);
    bad += cmpx("unfold", g3, w3, C, V, 1);
    ref_concat(w3, e, C, V, w2);
    unfold(dc8, 8 * C, 0, C, n, g2, 2 * C, 0);
    mxcopy(de, C, 0, g2, 2 * C, C / 32, C, V);
    bad += cmpx("unfold + copy into a concat", g2, w2, 2 * C, V, 1);
    concat(g3, de, C, V, g2);
    bad += cmpx("concat", g2, w2, 2 * C, V, 1);
    ref_split(w2, C, V, w3, w4);
    split(g2, C, V, g3, g4);
    bad += cmpx("split (first)", g3, w3, C, V, 1);
    bad += cmpx("split (second)", g4, w4, C, V, 1);
    ref_fold(w4, C, n, w1);
    fold(g2, 2 * C, C / 32, C, n, g1, 8 * C, 0);
    bad += cmpx("fold of the second half", g1, w1, 8 * C, Vh, 1);
    /* add: ref = mxenc(dec(a) + dec(b)) */
    for (int sr = 0; sr < 2; sr++) {
        float *a = malloc(V * C * 4), *b = malloc(V * C * 4);
        ref_mxdec(f, C, V, a);
        ref_mxdec(e, C, V, b);
        for (size_t i = 0; i < V * C; i++) a[i] += b[i];
        const uint32_t seed = sr ? mx_seed(7, 1, 3, 1) : 0;
        ref_mxenc(a, C, V, seed, w3);
        add(df, de, C, V, seed, g3);
        bad += cmpx(sr ? "add SR" : "add RN", g3, w3, C, V, 1);
        free(a); free(b);
    }
    gpu_sync();
    gpu_close();
    free(ct); free(f); free(e); free(c8); free(w1); free(w2); free(w3); free(w4);
    return bad;
}
ULTRA_TEST(elem);

/* every conv shape of NETSPEC 2 (ci -> co; rows; relu of the input; residual in the forward, in the backward-data) */
typedef struct { const char *name; int ci, co, rows, relu, fres, bres; } shape;
static const shape SH[] = {
    {"e0a", 32, 32, 32, 0, 0, 0},     {"e0b", 32, 32, 32, 1, 0, 0},     {"e1a", 256, 64, 64, 1, 0, 1},    {"e1b", 64, 64, 64, 1, 0, 0},
    {"e2a", 512, 96, 96, 1, 0, 1},    {"e2b", 96, 96, 96, 1, 0, 0},     {"e3a", 768, 128, 128, 1, 0, 1},  {"e3b", 128, 128, 128, 1, 0, 0},
    {"e4a", 1024, 160, 160, 1, 0, 1}, {"e4b", 160, 160, 160, 1, 0, 0},  {"e5a", 1280, 192, 192, 1, 0, 1}, {"e5b", 192, 192, 192, 1, 0, 0},
    {"r_a", 192, 192, 192, 1, 0, 1},  {"r_b", 192, 192, 192, 1, 1, 0},
    {"u4", 192, 1280, 1280, 1, 0, 0}, {"d4a", 320, 160, 160, 1, 0, 0},  {"d4b", 160, 160, 160, 1, 0, 0},
    {"u3", 160, 1024, 1024, 1, 0, 0}, {"d3a", 256, 128, 128, 1, 0, 0},  {"d3b", 128, 128, 128, 1, 0, 0},
    {"u2", 128, 768, 768, 1, 0, 0},   {"d2a", 192, 96, 96, 1, 0, 0},    {"d2b", 96, 96, 96, 1, 0, 0},
    {"u1", 96, 512, 512, 1, 0, 0},    {"d1a", 128, 64, 64, 1, 0, 0},    {"d1b", 64, 64, 64, 1, 0, 0},
    {"u0", 64, 256, 256, 1, 0, 0},    {"d0a", 64, 32, 32, 1, 0, 0},     {"d0b", 32, 32, 32, 1, 0, 0},
    {"head", 32, 32, REF_K, 1, 0, 0},
};
enum { NSH = sizeof SH / sizeof *SH };

/* the bf16 planes of the stream (conv.h yb) against the reference's: exact data bit for bit; else each value one that a sum within
   d = 1e-4 of its 32-channel block's amax of the reference's fp32 sums f rounds to (RN) */
static int cmpb(const char *what, const uint16_t *dyb, const uint16_t *wantb, const float *f, int C, size_t V, int exact)
{
    uint16_t *got = (uint16_t *)down(dyb, V * C * 2);
    size_t ne = 0, nb = 0;
    for (size_t v = 0; v < V; v++)
        for (int b = 0; b < C / 32; b++) {
            float fa = 0;
            if (f) for (int c = 32 * b; c < 32 * b + 32; c++) fa = fmaxf(fa, fabsf(f[(size_t)c * V + v]));
            for (int c = 32 * b; c < 32 * b + 32; c++) {
                const size_t k = (size_t)c * V + v;
                if (got[k] == wantb[k]) continue;
                ne++;
                if (f) {
                    const float lo = bf16_to_f32(bf16_from_f32(f[k] - 1e-4f * fa)), hi = bf16_to_f32(bf16_from_f32(f[k] + 1e-4f * fa)), a = bf16_to_f32(got[k]);
                    nb += !(lo <= a && a <= hi);
                }
            }
        }
    printf("  %-34s bf16 planes: %zu of %zu not identical, %zu beyond the fp32 sums' rounding\n", what, ne, V * C, nb);
    free(got);
    return exact ? ne != 0 : nb != 0;
}
/* a conv with MX4 output (C channels) under every kernel choice, then with a tile skip mask (every other tile whole, one tile
   half masked; conv_p tskip, mzero_mx after) under each again: against want (and with random data f, the reference's fp32 values).
   With r->yb (the bf16 stream, wantb the reference's planes; dresb its bf16 residual or nullptr) the planes too (mzero_f after tskip) */
static int conv_vars(const char *what0, const ref_conv_p *r, const uint8_t *dx, const uint8_t *dres, const uint8_t *dmask,
                     const uint16_t *dresb, const uint8_t *want, const uint16_t *wantb, int exact)
{
    const int C = r->bwd ? r->ci : r->co, Cin = r->bwd ? r->co : r->ci;
    const size_t V = vol(r->n), bo = ref_mxbytes(C, V);
    float *f = nullptr;
    if (!exact) {   /* the reference's sums before rounding */
        ref_conv_p q = *r;
        f = malloc(V * C * 4);
        q.y = f; q.K = C; q.yb = nullptr;
        ref_conv(&q, 16);
    }
    const size_t mark = gpu_mark();
    size_t nt;
    const tile *dtl = tl_up(r->n, &nt);
    kvar kv[4];
    const int nk = kvars(Cin, C, nt, kv);
    uint8_t *dy = gpu_alloc(bo);
    uint16_t *dyb = wantb ? gpu_alloc(V * C * 2) : nullptr;
    char what[96];
    int bad = 0;
    for (int k = 0; k < nk; k++) {
        GPU_CK(cudaMemset(dy, 0xa5, bo));
        if (dyb) GPU_CK(cudaMemset(dyb, 0xa5, V * C * 2));
        gconv_k(r, dx, dres, dmask, dy, &kv[k], nullptr, dresb, dyb);
        snprintf(what, sizeof what, "%s %s", what0, kv[k].name);
        bad += cmpx_f(what, dy, want, f, r->seed, C, V, exact);
        if (dyb) bad += cmpb("", dyb, wantb, f, C, V, exact);
    }
    /* the skip mask */
    tile *ht = malloc(nt * sizeof *ht);
    tiles_make(r->n, ht);
    uint8_t *m = calloc(V, 1);
    int half = -1;
    for (size_t t = 0; t < nt; t++) {
        const int bz = ht[t].b & 1023, by = ht[t].b >> 10 & 1023, bx = ht[t].b >> 20;
        if (t % 2 && half >= 0) continue;
        if (t % 2) half = (int)t;
        for (int z = 0; z < bz; z++)
            for (int y = 0; y < by; y++)
                for (int x = 0; x < bx; x++)
                    if (!(t % 2) || (x + y + z) % 2) m[((size_t)(ht[t].z + z) * r->n[1] + ht[t].y + y) * r->n[2] + ht[t].x + x] = 1;
    }
    uint8_t *wm = malloc(bo);
    memcpy(wm, want, bo);
    ref_mzero(wm, C, V, m);
    uint16_t *wmb = nullptr;
    if (wantb) {
        wmb = malloc(V * C * 2);
        for (size_t k = 0; k < V * (size_t)C; k++) wmb[k] = m[k % V] ? 0 : wantb[k];
    }
    if (f) for (int c = 0; c < C; c++) for (size_t v = 0; v < V; v++) if (m[v]) f[(size_t)c * V + v] = 0;
    uint8_t *dm = up(m, V), *dfl = gpu_alloc(nt);
    unsigned *dcnt = (unsigned *)gpu_alloc(8), cnt[2];
    GPU_CK(cudaMemset(dcnt, 0, 8));
    mask_tiles(dtl, nt, dm, r->n, dfl, dcnt);
    gpu_down(cnt, dcnt, 8);
    for (int k = 0; k < nk; k++) {
        GPU_CK(cudaMemset(dy, 0xa5, bo));
        if (dyb) GPU_CK(cudaMemset(dyb, 0xa5, V * C * 2));
        gconv_k(r, dx, dres, dmask, dy, &kv[k], dfl, dresb, dyb);
        mzero_mx(dy, C, 0, C, dm, dtl, nt, dfl, r->n);
        if (dyb) mzero_f(dyb, C, dm, dtl, nt, dfl, r->n);   /* +0 in fp16 and bf16 alike */
        snprintf(what, sizeof what, "%s %s tskip %u+%u", what0, kv[k].name, cnt[0], cnt[1]);
        bad += cmpx_f(what, dy, wm, f, r->seed, C, V, exact);
        if (dyb) bad += cmpb("", dyb, wmb, f, C, V, exact);
    }
    bad += !cnt[0];   /* the mask has whole tiles */
    gpu_reset(mark);
    free(ht); free(m); free(wm); free(wmb); free(f);
    return bad;
}

/* one shape on window n: forward (RN; the head: fp32 logits) and backward-data (SR, masked by the stored input, residual where the
   net has one; not for e0a, whose input gradient the net never needs) */
static int conv_case(const shape *c, const int n[3], int exact, uint64_t s)
{
    const size_t V = vol(n), bi = ref_mxbytes(c->ci, V), bo = ref_mxbytes(c->co, V);
    const int head = c->rows < c->co;
    int bad = 0;
    char what[80];
    const size_t mark = gpu_mark();
    float *W = w_rand(c->rows, c->ci, exact, s), *bias = b_rand(c->co, c->rows, exact, s + 1);
    uint8_t *x = mx_rand(c->ci, V, exact, 1, s + 2), *res = mx_rand(c->co, V, exact, 1, s + 3);
    uint8_t *gy = mx_rand(c->co, V, exact, 1e-4, s + 4), *gres = mx_rand(c->ci, V, exact, 1e-4, s + 5);
    if (head)   /* the logit gradient: rows >= K = 3 zero */
        for (size_t v = 0; v < V; v++) { gy[v * 16 + 1] &= 15; memset(gy + v * 16 + 2, 0, 14); }
    uint8_t *dx = up(x, bi), *dres = up(res, bo), *dgy = up(gy, bo), *dgres = up(gres, bi);
    /* forward */
    ref_conv_p p = {x, c->fres ? res : nullptr, nullptr, W, bias, nullptr, c->ci, c->co, c->rows, 0, c->relu, head ? REF_K : 0, 0,
                    {n[0], n[1], n[2]}};
    if (head) {   /* the head's logits are fp16 planes (lg16.h): the device's against the reference's fp32 sums rounded the same way */
        float *want = malloc(V * REF_K * 4);
        void *dy = gpu_alloc(V * REF_K * 2);
        p.y = want;
        ref_conv(&p, 16);
        gconv(&p, dx, nullptr, nullptr, dy);
        uint16_t *got = (uint16_t *)down(dy, V * REF_K * 2);
        size_t ne = 0, nb = 0;
        double md = 0, ma = 0;
        for (size_t i = 0; i < V * REF_K; i++) {
            const uint16_t w16 = lg16_from_f32(want[i]);
            const double gv = lg16_to_f32(got[i]), wv = lg16_to_f32(w16), d = fabs(gv - wv);
            ne += got[i] != w16;
            md = fmax(md, d); ma = fmax(ma, fabs(want[i]));
            nb += d > 0x1p-10 * fabs(wv) + 1e-5 * fabs(want[i]);   /* more than one fp16 step (the fp32 sums differ near a rounding boundary) */
        }
        printf("  %-4s %4d -> %4d fwd fp16 logits        %7zu of %9zu not identical, max |diff| %.3g (max |logit| %.3g), beyond one fp16 step %zu\n",
               c->name, c->ci, c->co, ne, V * REF_K, md, ma, nb);
        bad += exact ? ne != 0 : nb != 0;
        free(want); free(got);
    } else {
        uint8_t *want = malloc(bo);
        p.y = want;
        ref_conv(&p, 16);
        snprintf(what, sizeof what, "%-4s %4d -> %4d fwd RN%s", c->name, c->ci, c->co, c->fres ? " + res" : "");
        bad += conv_vars(what, &p, dx, c->fres ? dres : nullptr, nullptr, nullptr, want, nullptr, exact);
        free(want);
    }
    /* backward-data: gy (co channels) -> ci channels, mask = the stored input x */
    if (strcmp(c->name, "e0a")) {
        uint8_t *want = malloc(bi);
        ref_conv_p b = {gy, c->bres ? gres : nullptr, x, W, nullptr, want, c->ci, c->co, c->rows, 1, 0, 0, mx_seed(9, 2, (int)(s & 63), 1),
                        {n[0], n[1], n[2]}};
        ref_conv(&b, 16);
        snprintf(what, sizeof what, "%-4s %4d -> %4d bwd-data SR%s", c->name, c->co, c->ci, c->bres ? " + res" : "");
        bad += conv_vars(what, &b, dgy, c->bres ? dgres : nullptr, dx, nullptr, want, nullptr, exact);
        free(want);
    }
    gpu_reset(mark);
    free(W); free(bias); free(x); free(res); free(gy); free(gres);
    return bad;
}
/* the tower's bf16 stream (NETSPEC 3; conv.h yb / resb): e5b (resid 0: yb written) and r_kb (resid 1: the residual from bf16 planes),
   forward RN, under every kernel choice and with skipped tiles (conv_vars): the MX4 output as cmpx_f, the bf16 planes as cmpb */
static int stream_case(int resid, const int n[3], int exact, uint64_t s)
{
    const int C = 192;
    const size_t V = vol(n), bo = ref_mxbytes(C, V);
    const size_t mark = gpu_mark();
    float *W = w_rand(C, C, exact, s), *bias = b_rand(C, C, exact, s + 1);
    uint8_t *x = mx_rand(C, V, exact, 1, s + 2);
    uint16_t *rb = malloc(V * C * 2), *wantb = malloc(V * C * 2);
    uint64_t z = s + 3;
    for (size_t k = 0; k < V * C; k++)
        rb[k] = bf16_from_f32(exact ? (float)((int)(rng(&z) % 512) - 256) / 64 : (float)(exp2((double)(rng(&z) % 9) - 4) * gauss(&z)));
    uint8_t *want = malloc(bo), *dx = up(x, ref_mxbytes(C, V));
    const uint16_t *drb = (const uint16_t *)up(rb, V * C * 2);
    ref_conv_p p = {x, nullptr, nullptr, W, bias, want, C, C, C, 0, 1, 0, 0, {n[0], n[1], n[2]}, resid ? rb : nullptr, wantb};
    ref_conv(&p, 16);
    char what[96];
    snprintf(what, sizeof what, "%s 192 -> 192 fwd RN, bf16 stream%s (%dx%dx%d)", resid ? "r_b " : "e5b ", resid ? " + res" : "", n[0], n[1], n[2]);
    const int bad = conv_vars(what, &p, dx, nullptr, nullptr, resid ? drb : nullptr, want, wantb, exact);
    gpu_reset(mark);
    free(W); free(bias); free(x); free(rb); free(wantb); free(want);
    return bad;
}
/* every shape; 32-channel shapes on a larger window (several tiles), the wide ones on a small non-cubic window */
static int conv_all(int exact)
{
    GPU_TEST_DEV(dev);
    const int big[3] = {13, 22, 37}, small[3] = {5, 9, 23};
    printf("  windows: %dx%dx%d for 32 -> 32 and the head, %dx%dx%d for the rest; %s\n", big[0], big[1], big[2], small[0], small[1],
           small[2], exact ? "exact data (every fp32 sum exact): bytes must match"
                           : "random data, block magnitudes 2^-12 .. 2^12: the GPU's fp32 sums run in another order than ref.c's and may round\n"
                             "  differently; a differing sum can move one value by one e2m1 step (or a logit by an fp32 ulp)");
    gpu_open(dev, (size_t)1 << 30);
    int bad = 0;
    for (int i = 0; i < NSH; i++) bad += conv_case(&SH[i], SH[i].ci == 32 && SH[i].co == 32 ? big : small, exact, 100 + 10 * (uint64_t)i);
    const int wide[3] = {16, 32, 64};   /* enough tiles for conv2_k (one item a SM), as the small window runs conv_k */
    for (int k = 0; k < 4; k++) bad += stream_case(k & 1, k < 2 ? small : wide, exact, 900 + 10 * (uint64_t)k);
    gpu_close();
    return bad;
}
static int test_convx(void) { return conv_all(1); }
ULTRA_TEST(convx);
static int test_conv(void) { return conv_all(0); }
ULTRA_TEST(conv);

/* setloss and probs (on fp16 logit planes) against ref_loss and the reference's rounding of the probabilities (double): the loss within 1e-7,
   a gradient value or a probability byte moves one step where the fp32 result sits on a rounding boundary of the double one */
static int test_loss(void)
{
    GPU_TEST_DEV(dev);
    const size_t V = 100003;
    float *lg = malloc(V * REF_K * 4);
    uint8_t *set = malloc(V), *wt = malloc(V), *prob = malloc(V * REF_K), *want = malloc(ref_mxbytes(32, V));
    uint64_t s = 11;
    for (size_t i = 0; i < V * REF_K; i++) lg[i] = (float)(i % 997 == 0 ? 60 * (unif(&s) - 0.5) : 3 * gauss(&s));
    for (size_t v = 0; v < V; v++) {
        set[v] = (uint8_t)(1 + rng(&s) % 7 | (rng(&s) % 5 == 0 ? 0xF0 : 0));   /* bits above K are ignored */
        wt[v] = rng(&s) % 4 ? (uint8_t)(1 + rng(&s) % 255) : 0;
    }
    uint16_t *l16 = malloc(V * REF_K * 2);   /* setloss and probs read fp16 logit planes (lg16.h): the reference gets the same values */
    for (size_t i = 0; i < V * REF_K; i++) lg[i] = lg16_to_f32(l16[i] = lg16_from_f32(lg[i]));
    const uint32_t seed = mx_seed(3, 4, REF_NCONV, 1);
    const double lr = ref_loss(lg, set, wt, V, seed, want);
    gpu_open(dev, (size_t)1 << 28);
    const uint16_t *dl = (const uint16_t *)up(l16, V * REF_K * 2);
    free(l16);
    uint8_t *dg = gpu_alloc(ref_mxbytes(32, V)), *dp = gpu_alloc(V * REF_K);
    const double lg_ = setloss(dl, up(set, V), up(wt, V), V, seed, dg);
    printf("  loss %.15f ref %.15f (rel %.2e)\n", lg_, lr, fabs(lg_ - lr) / lr);
    int bad = !fp_le(fabs(lg_ - lr), 1e-7 * lr);
    uint8_t *got = malloc(ref_mxbytes(32, V));
    gpu_down(got, dg, ref_mxbytes(32, V));
    size_t gd = 0;
    for (size_t i = 0; i < ref_mxbytes(32, V); i++) gd += got[i] != want[i];
    printf("  dL/dlogits (SR): %zu of %zu bytes differ\n", gd, ref_mxbytes(32, V));
    bad += gd > 4 + V / 10000;
    free(got);
    probs(dl, V, dp);
    gpu_down(prob, dp, V * REF_K);
    size_t nd = 0;
    for (size_t v = 0; v < V; v++) {   /* as ref_infer */
        double z[REF_K], m = -DBL_MAX, Z = 0;
        for (int k = 0; k < REF_K; k++) { z[k] = lg[k * V + v]; m = fmax(m, z[k]); }
        for (int k = 0; k < REF_K; k++) Z += (z[k] = exp(z[k] - m));
        for (int k = 0; k < REF_K; k++) nd += prob[k * V + v] != (uint8_t)round(255 * z[k] / Z);
    }
    printf("  probs: %zu of %zu differ\n", nd, V * REF_K);
    {   /* a weighted voxel whose set holds none of the classes: refused as ref.c refuses it (non-finite loss; the voxel's gradient zero) */
        size_t e = 0;
        while (!wt[e]) e++;
        set[e] = 0xF0;
        const double le = setloss(dl, up(set, V), up(wt, V), V, seed, dg);
        uint8_t gb[16];
        gpu_down(gb, dg + e * 16, 16);
        int nzg = 0;
        for (int j = 0; j < 16; j++) nzg |= gb[j];
        printf("  empty class set: loss %s, gradient bytes of that voxel %s\n", fp_isfinite(le) ? "finite (wrong)" : "refused", nzg ? "non-zero (wrong)" : "zero");
        bad += fp_isfinite(le) || nzg;
    }
    gpu_close();
    free(lg); free(set); free(wt); free(prob); free(want);
    return bad + (nd > 4 + V / 10000);
}
ULTRA_TEST(loss);

/* ---- ultra bench ---- */
static const int WID[6] = {32, 64, 96, 128, 160, 192};
/* the 44 convs: shape index into SH, level of its grid */
static void net_convs(int *sh, int *lev)
{
    int k = 0;
    for (int l = 0; l <= 5; l++) { sh[k] = 2 * l; lev[k++] = l; sh[k] = 2 * l + 1; lev[k++] = l; }
    for (int r = 0; r < 8; r++) { sh[k] = 12; lev[k++] = 5; sh[k] = 13; lev[k++] = 5; }
    for (int l = 4; l >= 0; l--) for (int j = 0; j < 3; j++) { sh[k] = 14 + 3 * (4 - l) + j; lev[k++] = j ? l : l + 1; }
    sh[k] = 29; lev[k] = 0;
}
/* training footprint on an N^3 window (bytes): every stored tensor MX4 (x, the 43 conv outputs, fold_l, concat_l), two gradient
   tensors of the widest level-0 size and the logit gradient, logits, ct / set / weight, plus 2 GB for parameters, optimiser state
   and packed weights (54M parameters x fp32 x {p, ema, grad, 2 moments, workspace}: 1.3 GB, rounded up) */
static double train_bytes(int N)
{
    const double V = (double)N * N * N, mx = 17.0 / 32;
    double ch = 32;   /* x, in channels x level-0 voxels */
    int sh[44], lev[44];
    net_convs(sh, lev);
    for (int i = 0; i < 43; i++) ch += SH[sh[i]].co / pow(8, lev[i]);
    for (int l = 1; l <= 5; l++) ch += 8 * WID[l - 1] / pow(8, l);
    for (int l = 0; l <= 4; l++) ch += 2 * WID[l] / pow(8, l);
    ch += 2 * 64 + 32;
    return V * (ch * mx + 4 * REF_K + 3) + 2e9;
}
/* device bytes from a 16 MB random pattern (random data keeps the tensor cores' power draw realistic) */
static void fill(void *d, size_t bytes)
{
    const size_t P = (size_t)16 << 20;
    uint8_t *h = malloc(P);
    uint64_t s = 1;
    for (size_t i = 0; i < P; i += 8) { const uint64_t r = rng(&s); memcpy(h + i, &r, 8); }
    for (size_t o = 0; o < bytes; o += P) gpu_up((uint8_t *)d + o, h, bytes - o < P ? bytes - o : P);
    free(h);
}

/* ultra bench [--gpu G]: every conv of NETSPEC 2 at its grid for a 288^3 window and the largest window that trains in 16 GB */
static int bench(int argc, char **argv)
{
    int dev = gpu_test_dev();
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 < argc && !strcmp(argv[i], "--gpu")) dev = atoi(argv[i + 1]);
        else { fprintf(stderr, "usage: ultra bench [--gpu G]\n"); return 2; }
    }
    int Nmax = 32;
    while (train_bytes(Nmax + 32) <= 16e9) Nmax += 32;
    int sh[44], lev[44];
    net_convs(sh, lev);
    for (int pass = 0; pass < 2; pass++) {
        const int N = pass ? Nmax : 288;
        printf("window %d^3 (training footprint model %.1f GB)\n", N, train_bytes(N) * 1e-9);
        printf("  conv  ci -> co    grid | fwd ms   Mvox/s TFLOP/s | bwd ms TFLOP/s | tiles  slots used   (e0a: no backward-data)\n");
        /* buffers: the widest input and output at the largest grid of any conv */
        size_t bx = 0;
        for (int i = 0; i < 44; i++) {
            const size_t V = (size_t)(N >> lev[i]) * (N >> lev[i]) * (N >> lev[i]);
            const size_t a = ref_mxbytes(SH[sh[i]].ci, V), b = ref_mxbytes(SH[sh[i]].co, V);
            bx = a > bx ? a : bx; bx = b > bx ? b : bx;
        }
        gpu_open(dev, 4 * bx + ((size_t)256 << 20));
        uint8_t *x = gpu_alloc(bx), *y = gpu_alloc(bx), *r = gpu_alloc(bx), *m = gpu_alloc(bx);
        fill(x, bx); fill(r, bx); fill(m, bx);
        double tf = 0, tb = 0, msf[NSH] = {0}, msb[NSH] = {0};
        for (int i = 0; i < 44; i++) {
            const shape *c = &SH[sh[i]];
            const int g = N >> lev[i], n[3] = {g, g, g};
            const size_t V = vol(n), mark = gpu_mark();
            if (msf[sh[i]] > 0 && c->name[0] == 'r') {   /* r2 .. r8: as r1 */
                tf += msf[sh[i]]; tb += msb[sh[i]];
                continue;
            }
            uint8_t *w = gpu_alloc(conv_wbytes(c->ci, c->co));
            float *bias = (float *)gpu_alloc(c->co * 4);
            fill(w, conv_wbytes(c->ci, c->co));
            GPU_CK(cudaMemset(bias, 0, c->co * 4));
            conv_p p = {.x = x, .w = w, .bias = bias, .res = c->fres ? r : nullptr, .y = y, .ci = c->ci, .co = c->co,
                        .K = c->rows < c->co ? REF_K : 0, .relu = c->relu, .n = {g, g, g}};
            p.tl = tl_up(n, &p.nt);
            conv(&p);
            const int reps = V > 1000000 ? 3 : 10;
            gpu_t0();
            for (int k = 0; k < reps; k++) conv(&p);
            const double ms = gpu_ms() / reps;
            conv_p q = {.x = x, .w = w, .res = c->bres ? r : nullptr, .mask = m, .y = y, .ci = c->co, .co = c->ci, .seed = 12345,
                        .tl = p.tl, .nt = p.nt, .n = {g, g, g}};
            double mb = 0;
            if (i) {
                conv(&q);
                gpu_t0();
                for (int k = 0; k < reps; k++) conv(&q);
                mb = gpu_ms() / reps;
            }
            gpu_sync();
            const double fl = 2.0 * 27 * c->ci * c->co * V * 1e-9;
            printf("  %-4s %4d -> %4d %4d^3 | %7.2f %8.0f %7.1f | %6.2f %7.1f | %5zu %5.1f %%%s\n", c->name, c->ci, c->co, g, ms, V / ms * 1e-3,
                   fl / ms, mb, mb > 0 ? fl / mb : 0, p.nt, 100.0 * V / (p.nt * (double)TILE_P), c->name[0] == 'r' ? "   (x8)" : "");
            tf += ms; tb += mb; msf[sh[i]] = ms; msb[sh[i]] = mb;
            gpu_reset(mark);
        }
        /* element kernels of one inference (expand, 5 folds, 5 unfolds + skip copies, probabilities) and the training loss */
        const size_t V0 = (size_t)N * N * N;
        double te[5];
        gpu_t0();
        expand(x, V0, y);
        te[0] = gpu_ms();
        gpu_t0();
        for (int l = 1; l <= 5; l++) {
            const int nf[3] = {N >> (l - 1), N >> (l - 1), N >> (l - 1)};
            fold(x, WID[l - 1], 0, WID[l - 1], nf, y, 8 * WID[l - 1], 0);
        }
        te[1] = gpu_ms();
        gpu_t0();
        for (int l = 4; l >= 0; l--) {
            const int nf[3] = {N >> l, N >> l, N >> l};
            unfold(x, 8 * WID[l], 0, WID[l], nf, y, 2 * WID[l], 0);
            mxcopy(r, WID[l], 0, y, 2 * WID[l], WID[l] / 32, WID[l], vol(nf));
        }
        te[2] = gpu_ms();
        GPU_CK(cudaMemset(x, 0, V0 * REF_K * 2));   /* finite logits (fp16 planes) */
        gpu_t0();
        probs((const uint16_t *)x, V0, y);
        te[3] = gpu_ms();
        gpu_t0();
        setloss((const uint16_t *)x, r, r + V0, V0, 777, y);
        te[4] = gpu_ms();
        gpu_close();
        const double ti = te[0] + te[1] + te[2] + te[3];
        printf("  totals: forward %.1f ms (%.1f Mvox/s), backward-data %.1f ms\n", tf, V0 / tf * 1e-3, tb);
        printf("  element kernels: expand %.2f, folds %.2f, unfolds + skip copies %.2f, probs %.2f ms (inference %.1f ms); setloss %.2f ms\n",
               te[0], te[1], te[2], te[3], ti, te[4]);
        printf("  projected inference per %d^3 window (forward convs + element kernels): %.0f ms\n", N, tf + ti);
    }
    return 0;
}
ULTRA_CMD(bench, bench, "conv timing: every conv of the net at 288^3 and the largest training window of 16 GB: bench [--gpu G]");

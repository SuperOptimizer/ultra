/* `ultra test s2`: stride-2 e_la (spec_var 2): conv forward, backward-data (conv_p s2wl) and wgrad (wgrad_glob s2wl) skipping the
   taps dead for each fold block's sub-voxel phase, against the dense kernels on the same weights (zero at the dead taps, as gpack.cu
   GPK_S2 packs them): conv outputs byte for byte; G equal at the live taps and zero at the dead ones; gb equal */
#include "ultra.h"
#include "conv.h"
#include "wgrad.h"
#include "tiles.h"
#include "gpu.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static uint8_t *mxr(int C, size_t V, uint64_t s)
{
    const size_t nb = (size_t)C / 32;
    uint8_t *q = malloc(V * nb * 17);
    for (size_t i = 0; i < V * nb * 16; i++) q[i] = (uint8_t)rng(&s);
    for (size_t i = 0; i < V * nb; i++) q[V * nb * 16 + i] = (uint8_t)(126 + rng(&s) % 3);
    return q;
}
static void *dup_up(const void *h, size_t b) { void *d = gpu_alloc(b); gpu_up(d, h, b); return d; }
static const tile *tl_up(const int n[3], size_t *nt)
{
    *nt = tiles_make(n, nullptr);
    tile *h = malloc(*nt * sizeof *h);
    tiles_make(n, h);
    const tile *t = dup_up(h, *nt * sizeof *h);
    free(h);
    return t;
}
/* gpack.cu GPK_S2: input k of a fold of width wl, tap t */
static int live(int k, int wl, int t)
{
    const int s = k / wl, d[3] = {t / 9, t / 3 % 3, t % 3};
    for (int a = 0; a < 3; a++)
        if (d[a] == 2 || (d[a] == 0 && !(s >> (2 - a) & 1))) return 0;
    return 1;
}

static int conv_case(int ci, int co, const int n[3])
{
    const int wl = ci / 8;
    const size_t V = (size_t)n[0] * n[1] * n[2];
    uint64_t s = 3 + ci + co;
    float *W = malloc(27 * (size_t)ci * co * 4);
    for (int o = 0; o < co; o++)
        for (int k = 0; k < ci; k++)
            for (int t = 0; t < 27; t++)
                W[((size_t)o * ci + k) * 27 + t] = live(k, wl, t) ? (float)((int)(rng(&s) % 13) - 6) * 0.5f : 0.f;
    uint8_t *w = malloc(conv_wbytes(ci, co)), *wb = malloc(conv_wbytes(ci, co));
    conv_wpack(W, ci, co, co, 0, w);
    conv_wpack(W, ci, co, co, 1, wb);
    int bad = 0, sms;
    GPU_CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    for (int bwd = 0; bwd < 2; bwd++) {
        const int a = bwd ? co : ci, b = bwd ? ci : co;
        const size_t mark = gpu_mark(), yb = V * b / 32 * 17;
        uint8_t *hx = mxr(a, V, s + 7 * bwd), *y[2] = {malloc(yb), malloc(yb)};
        conv_p p = {.x = dup_up(hx, V * a / 32 * 17), .w = dup_up(bwd ? wb : w, conv_wbytes(ci, co)), .y = gpu_alloc(yb), .ci = a, .co = b,
                    .relu = !bwd, .seed = 999, .s2bwd = bwd, .n = {n[0], n[1], n[2]}};
        p.tl = tl_up(n, &p.nt);
        for (int k = 0; k < 2; k++) {
            p.s2wl = k ? wl / 32 : 0;
            GPU_CK(cudaMemset(p.y, 0x55, yb));
            conv(&p);
            gpu_sync();
            gpu_down(y[k], p.y, yb);
        }
        const int k2 = b % 64 == 0 && a >= 64 && p.nt * (size_t)(b / 64) >= (size_t)sms;
        const int d = memcmp(y[0], y[1], yb) != 0;
        printf("  conv %s %4d -> %4d %3dx%3dx%3d (%s): %s\n", bwd ? "bwd" : "fwd", a, b, n[0], n[1], n[2], k2 ? "conv2_k" : "conv_k",
               d ? "DIFFERS from the dense kernel" : "byte-equal to the dense kernel");
        bad += d;
        gpu_reset(mark);
        free(hx); free(y[0]); free(y[1]);
    }
    free(W); free(w); free(wb);
    return bad;
}

static int wgrad_case(int ci, int co, const int n[3])
{
    const int wl = ci / 8;
    const size_t V = (size_t)n[0] * n[1] * n[2], nG = 27 * (size_t)ci * co;
    uint64_t s = 17 + ci;
    uint8_t *hg = mxr(co, V, s), *hx = mxr(ci, V, s + 1);
    float *G[2] = {malloc(nG * 4), malloc(nG * 4)};
    double *gb[2] = {malloc(co * 8), malloc(co * 8)};
    const size_t mark = gpu_mark();
    const uint8_t *dg = dup_up(hg, V * co / 32 * 17), *dx = dup_up(hx, V * ci / 32 * 17);
    void *ws = gpu_alloc(wgrad_ws(ci, co, n));
    float *dG = gpu_alloc(nG * 4);
    double *dgb = gpu_alloc(co * 8);
    for (int k = 0; k < 2; k++) {
        const wgrad_glob gl = {.s2wl = k ? wl / 32 : 0};
        GPU_CK(cudaMemset(dG, 0x7f, nG * 4));
        GPU_CK(cudaMemset(ws, 0xff, wgrad_ws(ci, co, n)));   /* NaN-like bytes where a skipped x view is not written: must stay unread */
        for (int j = 0, nk = wgrad_slabs(ci, co, n); j < nk; j++) {
            wgrad_prep_g(dg, co, dx, nullptr, 0, ci, 1, n, 4321, ws, j, nullptr, &gl);   /* s2: dead x views not written */
            wgrad_mm_g(co, ci, n, ws, dG, dgb, j, nullptr, &gl);
        }
        gpu_sync();
        gpu_down(G[k], dG, nG * 4);
        gpu_down(gb[k], dgb, co * 8);
    }
    gpu_reset(mark);
    size_t dl = 0, dd = 0, nl = 0;
    for (int t = 0; t < 27; t++)
        for (int k = 0; k < ci; k++)
            for (int o = 0; o < co; o++) {
                const size_t i = ((size_t)t * ci + k) * co + o;
                if (live(k, wl, t)) nl++, dl += G[1][i] != G[0][i];
                else dd += G[1][i] != 0.f;
            }
    const int gbd = memcmp(gb[0], gb[1], co * 8) != 0;
    printf("  wgrad %4d -> %4d %3dx%3dx%3d: %zu of %zu live entries differ from the dense G, %zu dead entries non-zero, gb %s\n", ci, co, n[0],
           n[1], n[2], dl, nl, dd, gbd ? "DIFFERS" : "equal");
    free(hg); free(hx); free(G[0]); free(G[1]); free(gb[0]); free(gb[1]);
    return dl || dd || gbd || !nl;
}

static int test_s2(void)
{
    GPU_TEST_DEV(dev);
    gpu_open(dev, (size_t)3 << 30);
    int bad = 0;
    bad += conv_case(256, 64, (const int[3]){40, 64, 64});   /* e1a: fold of 32 (a phase a block); conv2_k both ways */
    bad += conv_case(256, 64, (const int[3]){9, 13, 30});    /* conv_k */
    bad += conv_case(512, 96, (const int[3]){24, 32, 32});   /* e2a: a phase two blocks */
    bad += conv_case(768, 128, (const int[3]){12, 16, 16});  /* e3a */
    bad += wgrad_case(256, 64, (const int[3]){12, 17, 70});
    bad += wgrad_case(512, 96, (const int[3]){9, 8, 40});
    bad += wgrad_case(768, 128, (const int[3]){6, 8, 20});
    gpu_close();
    return bad;
}
ULTRA_TEST(s2);

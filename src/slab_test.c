/* Training slabs (vram-2's r6 b): a window done as slabs of planes with a halo against the whole window. conv (conv_p z0, Vg):
   the slab's interior output planes byte for byte the whole window's (exact operands: the sums are exact, so only the SR keys
   decide); wgrad (wgrad_glob): G and gb summed over the slabs against the whole window's (exact sums: equal; span 2^8: fp32 order);
   setloss_r: g at the interior voxels byte for byte, the slab losses summing to the window's within fp32 order */
#include "ultra.h"
#include "conv.h"
#include "wgrad.h"
#include "elem.h"
#include "tiles.h"
#include "lg16.h"
#include "mx.h"
#include "gpu.h"
#include "fp.h"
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
/* MX4 [C] of V voxels: random nibbles, scale bytes 127 - sp .. 127 + sp */
static uint8_t *mxr(int C, size_t V, uint64_t s, int sp)
{
    const size_t nb = (size_t)C / 32;
    uint8_t *q = malloc(V * nb * 17);
    for (size_t i = 0; i < V * nb * 16; i++) q[i] = (uint8_t)rng(&s);
    for (size_t i = 0; i < V * nb; i++) q[V * nb * 16 + i] = (uint8_t)(127 - sp + (int)(rng(&s) % (2 * sp + 1)));
    return q;
}
/* planes z0 .. z0 + nz - 1 of an MX4 [C] tensor of grid n */
static uint8_t *mxsub(const uint8_t *q, int C, const int n[3], int z0, int nz)
{
    const size_t P = (size_t)n[1] * n[2], V = n[0] * P, Vs = nz * P, nb = (size_t)C / 32;
    uint8_t *o = malloc(Vs * nb * 17);
    for (size_t b = 0; b < nb; b++) {
        memcpy(o + b * Vs * 16, q + (b * V + z0 * P) * 16, Vs * 16);
        memcpy(o + Vs * nb * 16 + b * Vs, q + V * nb * 16 + b * V + z0 * P, Vs);
    }
    return o;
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
/* slab k of ns over D planes: output planes a .. b - 1, window planes w0 .. w1 - 1 (a plane of halo where the window has one) */
static void cut(int D, int ns, int k, int *a, int *b, int *w0, int *w1)
{
    *a = D * k / ns; *b = D * (k + 1) / ns;
    *w0 = *a ? *a - 1 : 0; *w1 = *b < D ? *b + 1 : D;
}

static int conv_case(int ci, int co, const int n[3], int ns)
{
    const size_t P = (size_t)n[1] * n[2], V = n[0] * P;
    uint64_t s = 7 + ci + co;
    float *W = malloc(27 * (size_t)ci * co * 4);
    static const float g[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    for (size_t i = 0; i < 27 * (size_t)ci * co; i++) { const uint64_t r = rng(&s); W[i] = (r & 8 ? -1.f : 1.f) * g[r & 7]; }
    uint8_t *w = malloc(conv_wbytes(ci, co)), *hx = mxr(ci, V, s, 1);
    conv_wpack(W, ci, co, co, 0, w);
    const size_t mark = gpu_mark(), yb = V * co / 32 * 17;
    const uint8_t *dw = dup_up(w, conv_wbytes(ci, co));
    uint8_t *want = malloc(yb), *got = malloc(yb);
    int sms;
    GPU_CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    {
        conv_p p = {.x = dup_up(hx, V * ci / 32 * 17), .w = dw, .y = gpu_alloc(yb), .ci = ci, .co = co, .relu = 1, .seed = 4242,
                    .n = {n[0], n[1], n[2]}};
        p.tl = tl_up(n, &p.nt);
        conv(&p);
        gpu_sync();
        gpu_down(want, p.y, yb);
    }
    size_t bad = 0, cmpd = 0, loc = 0;
    int k2 = 0;
    for (int k = 0; k < ns; k++) {
        int a, b, w0, w1;
        cut(n[0], ns, k, &a, &b, &w0, &w1);
        const int m[3] = {w1 - w0, n[1], n[2]};
        const size_t Vs = m[0] * P, ys = Vs * co / 32 * 17;
        uint8_t *sx = mxsub(hx, ci, n, w0, m[0]), *sy = malloc(ys), *wy = mxsub(want, co, n, w0, m[0]);
        for (int g2 = 0; g2 < 2; g2++) {   /* g2 = 0: global keys; 1: the window's own (must differ: the keys are used) */
            conv_p p = {.x = dup_up(sx, Vs * ci / 32 * 17), .w = dw, .y = gpu_alloc(ys), .ci = ci, .co = co, .relu = 1, .seed = 4242,
                        .z0 = w0, .Vg = g2 ? 0 : V, .n = {m[0], m[1], m[2]}};
            p.tl = tl_up(m, &p.nt);
            k2 |= co % 64 == 0 && ci >= 64 && p.nt * (size_t)(co / 64) >= (size_t)sms;
            conv(&p);
            gpu_sync();
            gpu_down(sy, p.y, ys);
            /* interior planes a .. b - 1 (local a - w0 ..): every block's 16 nibble bytes and scale */
            const size_t nb = co / 32;
            for (size_t bb = 0; bb < nb; bb++)
                for (size_t v = (a - w0) * P; v < (b - w0) * P; v++) {
                    const int d = memcmp(sy + (bb * Vs + v) * 16, wy + (bb * Vs + v) * 16, 16) || sy[Vs * nb * 16 + bb * Vs + v] != wy[Vs * nb * 16 + bb * Vs + v];
                    if (g2) loc += d;
                    else bad += d, cmpd++;
                }
        }
        free(sx); free(sy); free(wy);
    }
    gpu_reset(mark);
    printf("  conv %4d -> %4d %3dx%3dx%3d %d slabs (%s): %zu of %zu blocks differ with global keys, %zu with the slab's own\n", ci, co, n[0], n[1],
           n[2], ns, k2 ? "conv2_k" : "conv_k", bad, cmpd, loc);
    free(W); free(w); free(hx); free(want); free(got);
    return bad || !loc;
}

static int wgrad_case(int ci, int co, int relu, const int n[3], int ns, int sp, int exact)
{
    const size_t P = (size_t)n[1] * n[2], V = n[0] * P, nG = 27 * (size_t)ci * co;
    uint64_t s = 99 + ci * 3 + co + sp;
    uint8_t *hg = mxr(co, V, s, sp), *hx = mxr(ci, V, s + 1, sp);
    const uint32_t sd = 777;
    const size_t mark = gpu_mark();
    float *G[2] = {malloc(nG * 4), malloc(nG * 4)};
    double *gb[2] = {malloc(co * 8), malloc(co * 8)};
    float *dG = gpu_alloc(nG * 4);
    double *dgb = gpu_alloc(co * 8);
    {
        void *ws = gpu_alloc(wgrad_ws(ci, co, n));
        const uint8_t *dg = dup_up(hg, V * co / 32 * 17), *dx = dup_up(hx, V * ci / 32 * 17);
        for (int k = 0, nk = wgrad_slabs(ci, co, n); k < nk; k++) {
            wgrad_prep(dg, co, dx, nullptr, 0, ci, relu, n, sd, ws, k, nullptr);
            wgrad_mm(co, ci, n, ws, dG, dgb, k, nullptr);
        }
        gpu_sync();
        gpu_down(G[0], dG, nG * 4);
        gpu_down(gb[0], dgb, co * 8);
    }
    GPU_CK(cudaMemset(dG, 0x7f, nG * 4));
    for (int k = 0; k < ns; k++) {
        int a, b, w0, w1;
        cut(n[0], ns, k, &a, &b, &w0, &w1);
        const int m[3] = {w1 - w0, n[1], n[2]};
        const size_t Vs = m[0] * P, m2 = gpu_mark();
        const wgrad_glob gl = {.z0 = w0, .Dg = n[0], .zlo = a - w0, .zhi = b - w0, .acc = k > 0};
        uint8_t *sg = mxsub(hg, co, n, w0, m[0]), *sx = mxsub(hx, ci, n, w0, m[0]);
        /* gy outside the counted planes is garbage: it must not be read */
        for (size_t bb = 0; bb < (size_t)co / 32; bb++)
            for (size_t v = 0; v < Vs; v++)
                if (v < (size_t)(a - w0) * P || v >= (size_t)(b - w0) * P) sg[Vs * (co / 32) * 16 + bb * Vs + v] = 250;
        void *ws = gpu_alloc(wgrad_ws_g(ci, co, m, &gl));
        const uint8_t *dg = dup_up(sg, Vs * co / 32 * 17), *dx = dup_up(sx, Vs * ci / 32 * 17);
        for (int j = 0, nk = wgrad_slabs_g(ci, co, m, &gl); j < nk; j++) {
            wgrad_prep_g(dg, co, dx, nullptr, 0, ci, relu, m, sd, ws, j, nullptr, &gl);
            wgrad_mm_g(co, ci, m, ws, dG, dgb, j, nullptr, &gl);
        }
        gpu_sync();
        gpu_reset(m2);
        free(sg); free(sx);
    }
    gpu_down(G[1], dG, nG * 4);
    gpu_down(gb[1], dgb, co * 8);
    gpu_reset(mark);
    double md = 0, mw = 0, bd = 0, bm = 0;
    size_t nd = 0;
    for (size_t i = 0; i < nG; i++) { md = fmax(md, fabs((double)G[1][i] - G[0][i])); mw = fmax(mw, fabs(G[0][i])); nd += G[1][i] != G[0][i]; }
    for (int o = 0; o < co; o++) { bd = fmax(bd, fabs(gb[1][o] - gb[0][o])); bm = fmax(bm, fabs(gb[0][o])); }
    const double eg = md / mw, eb = bd / bm;
    printf("  wgrad %4d -> %4d relu %d %3dx%3dx%3d %d slabs span 2^%d: G max|diff|/max|G| %.2e (%zu of %zu differ), gb %.2e\n", ci, co, relu,
           n[0], n[1], n[2], ns, sp, eg, nd, nG, eb);
    free(hg); free(hx); free(G[0]); free(G[1]); free(gb[0]); free(gb[1]);
    return !((exact ? !nd : fp_lt(eg, 1e-5)) && fp_lt(eb, 1e-9) && fp_lt(0, mw));
}

static int loss_case(const int n[3], int ns)
{
    const size_t P = (size_t)n[1] * n[2], V = n[0] * P, gbz = V * 17;
    uint64_t s = 5;
    uint16_t *lg = malloc(NK * V * 2);
    uint8_t *set = malloc(V), *wt = malloc(V), *want = malloc(gbz), *got = malloc(gbz);
    for (size_t i = 0; i < NK * V; i++) lg[i] = lg16_from_f32((float)((int)(rng(&s) % 4097) - 2048) / 256.f);
    for (size_t v = 0; v < V; v++) { const uint64_t r = rng(&s); set[v] = (uint8_t)(1 + r % 7); wt[v] = (uint8_t)(r >> 8 & 3); }
    const size_t mark = gpu_mark();
    const uint16_t *dl = dup_up(lg, NK * V * 2);
    const uint8_t *ds = dup_up(set, V), *dw = dup_up(wt, V);
    uint8_t *dgz = gpu_alloc(gbz);
    const double L = setloss(dl, ds, dw, V, 31337, dgz);
    gpu_down(want, dgz, gbz);
    const unsigned long long sw = setloss_wsum(dw, V);
    double Ls = 0;
    size_t bad = 0;
    for (int k = 0; k < ns; k++) {
        int a, b, w0, w1;
        cut(n[0], ns, k, &a, &b, &w0, &w1);
        const size_t Vs = (w1 - w0) * P, m2 = gpu_mark();
        uint16_t *sl = malloc(NK * Vs * 2);
        for (int c = 0; c < NK; c++) memcpy(sl + c * Vs, lg + c * V + w0 * P, Vs * 2);
        uint8_t *sg = gpu_alloc(Vs * 17), *hg = malloc(Vs * 17);
        Ls += setloss_r(dup_up(sl, NK * Vs * 2), ds + w0 * P, dw + w0 * P, Vs, 31337, sg, (long long)sw, (a - w0) * P, (b - w0) * P, w0 * P);
        gpu_down(hg, sg, Vs * 17);
        for (size_t v = (a - w0) * P; v < (b - w0) * P; v++)
            bad += memcmp(hg + v * 16, want + (v + w0 * P) * 16, 16) || hg[Vs * 16 + v] != want[V * 16 + v + w0 * P];
        gpu_reset(m2);
        free(sl); free(hg);
    }
    gpu_reset(mark);
    const double e = fabs(Ls - L) / fabs(L);
    printf("  setloss %3dx%3dx%3d %d slabs: loss %.9f vs %.9f (rel %.1e), %zu of %zu gradient voxels differ\n", n[0], n[1], n[2], ns, Ls, L, e, bad, V);
    free(lg); free(set); free(wt); free(want); free(got);
    return bad || !fp_lt(e, 1e-6) || !isfinite(L);
}

static int test_slab(void)
{
    GPU_TEST_DEV(dev);
    gpu_open(dev, (size_t)3 << 30);
    int bad = 0;
    bad += conv_case(32, 32, (const int[3]){23, 17, 40}, 3);
    bad += conv_case(64, 64, (const int[3]){20, 33, 45}, 2);
    bad += conv_case(128, 128, (const int[3]){40, 64, 64}, 3);   /* enough tiles for conv2_k */
    bad += conv_case(256, 64, (const int[3]){12, 64, 64}, 2);
    static const int sh[][3] = {{32, 32, 1}, {32, 32, 0}, {64, 64, 1}, {256, 64, 1}, {64, 256, 1}};
    for (int i = 0; i < 5; i++) {
        bad += wgrad_case(sh[i][0], sh[i][1], sh[i][2], (const int[3]){23, 9, 40}, 3, 0, 1);
        bad += wgrad_case(sh[i][0], sh[i][1], sh[i][2], (const int[3]){23, 9, 40}, 3, 8, 0);
    }
    bad += wgrad_case(32, 32, 1, (const int[3]){130, 4, 37}, 2, 0, 1);   /* several internal chunks per slab, from zlo */
    bad += wgrad_case(64, 64, 1, (const int[3]){130, 3, 70}, 3, 8, 0);
    bad += loss_case((const int[3]){23, 17, 40}, 3);
    bad += loss_case((const int[3]){64, 64, 64}, 4);
    gpu_close();
    return bad;
}
ULTRA_TEST(slab);

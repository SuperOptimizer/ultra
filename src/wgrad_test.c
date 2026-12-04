/* GPU weight gradient (wgrad.cu) against ref_wgrad (ref.c) for every conv shape of NETSPEC 2, and `ultra wgradbench` */
#include "ultra.h"
#include "wgrad.h"
#include "mx.h"
#include "ref.h"
#include "wpack.h"
#include "conv.h"
#include <time.h>
#include <pthread.h>
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "fp.h"

/* the distinct (ci, co, level, relu) of the 44 convs: e0a, e0b (and d0b, head), e_l a / b, r, u_l (on level l + 1), d_l a */
typedef struct { const char *name; int ci, co, lev, relu, k; } wshape;   /* k: convs of this shape */
static const wshape SH[] = {
    {"e0a", 32, 32, 0, 0, 1},     {"e0b d0b head", 32, 32, 0, 1, 3}, {"e1a", 256, 64, 1, 1, 1},   {"e1b d1b", 64, 64, 1, 1, 2},
    {"e2a", 512, 96, 2, 1, 1},    {"e2b d2b", 96, 96, 2, 1, 2},      {"e3a", 768, 128, 3, 1, 1},  {"e3b d3b", 128, 128, 3, 1, 2},
    {"e4a", 1024, 160, 4, 1, 1},  {"e4b d4b", 160, 160, 4, 1, 2},    {"e5a", 1280, 192, 5, 1, 1}, {"e5b r", 192, 192, 5, 1, 17},
    {"u4", 192, 1280, 5, 1, 1},   {"u3", 160, 1024, 4, 1, 1},        {"u2", 128, 768, 3, 1, 1},   {"u1", 96, 512, 2, 1, 1},
    {"u0", 64, 256, 1, 1, 1},     {"d4a", 320, 160, 4, 1, 1},        {"d3a", 256, 128, 3, 1, 1},  {"d2a", 192, 96, 2, 1, 1},
    {"d1a", 128, 64, 1, 1, 1},    {"d0a", 64, 32, 0, 1, 1},
};
enum { NSH = sizeof SH / sizeof *SH };

static uint64_t rng(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static double now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}
/* a random MX4 tensor of C channels (device layout q[blk][v][16], s[blk][v]) and its values t[v][C]; block amplitudes 2^(-sp .. sp) */
static uint8_t *mxrand(int C, size_t V, uint64_t s, int sp, float *t)
{
    const int nb = C / 32;
    uint8_t *q = malloc(V * nb * 17);
    for (int b = 0; b < nb; b++)
        for (size_t v = 0; v < V; v++) {
            float f[32];
            const float a = ldexpf(1.f, (int)(rng(&s) % (2 * sp + 1)) - sp);
            for (int i = 0; i < 32; i++) f[i] = a * (float)((int)(rng(&s) % 2001) - 1000) / 1000.f;
            const unsigned e = mx4_enc(f, 0, 0, 0, q + (b * V + v) * 16);
            q[V * nb * 16 + b * V + v] = (uint8_t)e;
            mx4_dec(q + (b * V + v) * 16, e, f);
            for (int i = 0; i < 32; i++) t[v * C + 32 * b + i] = f[i];
        }
    return q;
}
/* an MX4 tensor's magnitudes (every nibble's sign bit cleared) */
static uint8_t *mxabs(const uint8_t *q, int C, size_t V)
{
    const size_t nb = (size_t)C / 32 * V;
    uint8_t *a = malloc(nb * 17);
    for (size_t i = 0; i < nb * 16; i++) a[i] = q[i] & 0x77;
    memcpy(a + nb * 16, q + nb * 16, nb);
    return a;
}
/* sp: block amplitude span; exact: the fp32 sums are exact at this span and window, so G must equal ref_wgrad's. Otherwise each entry
   within 1e-5 of its own terms' magnitude A = sum |gy_q| |u_q| (ref_wgrad of the magnitudes: SR and RN round |x| as they round x,
   relu(x) <= |x|), the scale of any fp32 summation error of that entry; before (rev-kernels 4) the bound was 1e-5 of the largest
   |G|, which let entries far below it be wrong by a large fraction */
static int wg_shape(const wshape *s, const int n[3], uint64_t seed, int sp, int exact)
{
    const int ci = s->ci, co = s->co;
    const size_t V = (size_t)n[0] * n[1] * n[2], nG = 27 * (size_t)ci * co;
    const uint32_t sd = mx_seed((uint32_t)seed, 5, (int)(s - SH), 2);
    float *gy = malloc(V * co * 4), *x = malloc(V * ci * 4), *want = malloc(nG * 4), *G[2] = {malloc(nG * 4), malloc(nG * 4)};
    uint8_t *hg = mxrand(co, V, seed, sp, gy), *hx = mxrand(ci, V, seed + 1, sp, x);
    double wb[1280], gb[2][1280];
    ref_wgrad(hg, co, hx, ci, s->relu, n, sd, want, wb, 16);
    float *A = malloc(nG * 4);
    {
        uint8_t *ag = mxabs(hg, co, V), *ax = mxabs(hx, ci, V);
        double ab[1280];
        ref_wgrad(ag, co, ax, ci, 0, n, sd, A, ab, 16);
        free(ag); free(ax);
    }
    const size_t mark = gpu_mark();
    uint8_t *dg = gpu_alloc(V * co / 32 * 17), *dx = gpu_alloc(V * ci / 32 * 17);
    void *ws = gpu_alloc(wgrad_ws(ci, co, n));
    float *dG = gpu_alloc(nG * 4);
    double *dgb = gpu_alloc(co * 8);
    gpu_up(dg, hg, V * co / 32 * 17);
    gpu_up(dx, hx, V * ci / 32 * 17);
    for (int r = 0; r < 2; r++) {
        GPU_CK(cudaMemset(ws, r ? 0x5A : 0xAB, wgrad_ws(ci, co, n)));
        for (int k = 0, ns = wgrad_slabs(ci, co, n); k < ns; k++) {
            wgrad_prep(dg, co, dx, nullptr, 0, ci, s->relu, n, sd, ws, k, nullptr);
            wgrad_mm(co, ci, n, ws, dG, dgb, k, nullptr);
        }
        gpu_sync();
        gpu_down(G[r], dG, nG * 4);
        gpu_down(gb[r], dgb, co * 8);
    }
    gpu_reset(mark);
    double md = 0, mw = 0, bd = 0, bm = 0, ea = 0;
    size_t nd = 0;
    for (size_t i = 0; i < nG; i++) {
        const double d = fabs((double)G[0][i] - want[i]), e = A[i] > 0 ? d / A[i] : d > 0 ? DBL_MAX : 0;
        md = fmax(md, d); mw = fmax(mw, fabs(want[i])); nd += G[0][i] != want[i];
        if (!fp_le(e, ea)) ea = e;   /* NaN counts */
    }
    for (int o = 0; o < co; o++) { bd = fmax(bd, fabs(gb[0][o] - wb[o])); bm = fmax(bm, fabs(wb[o])); }
    const int det = !memcmp(G[0], G[1], nG * 4) && !memcmp(gb[0], gb[1], co * 8);
    const double eg = md / mw, eb = bd / bm;
    printf("  %-13s %4d -> %4d relu %d %2dx%2dx%2d span 2^%-2d: G max|diff|/max|G| %.2e, per entry max |diff|/A %.2e (%zu of %zu differ), gb %.2e, rerun %s\n",
           s->name, ci, co, s->relu, n[0], n[1], n[2], sp, eg, ea, nd, nG, eb, det ? "identical" : "DIFFERS");
    free(gy); free(x); free(hg); free(hx); free(want); free(A); free(G[0]); free(G[1]);
    return !((exact ? !nd : fp_lt(ea, 1e-5)) && fp_lt(eb, 1e-12) && det && fp_lt(0, mw));
}
/* every shape at three small non-cubic windows (the small shapes also at two deep ones): exact sums (span 2^0: one operand scale per tensor), fp32 rounding (span 2^8),
   and a row shorter than 32 x with an odd row count (the deepest grids) */
static int test_wgrad(void)
{
    GPU_TEST_DEV(dev);
    gpu_open(dev, (size_t)1 << 30);
    int bad = 0;
    for (int i = 0; i < NSH; i++) {
        const int big = SH[i].ci * SH[i].co > 128 * 128;
        bad += wg_shape(&SH[i], big ? (const int[3]){3, 5, 70} : (const int[3]){6, 11, 45}, 11 + i, 0, 1);
        bad += wg_shape(&SH[i], big ? (const int[3]){4, 7, 70} : (const int[3]){9, 14, 77}, 41 + i, 8, 0);
        bad += wg_shape(&SH[i], (const int[3]){5, 3, 9}, 71 + i, 8, 0);
        if (SH[i].ci * SH[i].co <= 64 * 64) {   /* three slabs of planes (wgrad.h) */
            bad += wg_shape(&SH[i], (const int[3]){101, 3, 40}, 91 + i, 0, 1);
            bad += wg_shape(&SH[i], (const int[3]){101, 2, 37}, 95 + i, 8, 0);
        }
    }
    gpu_close();
    return bad;
}
ULTRA_TEST(wgrad);

/* value (input k, output o, tap t) of conv.h's packed weights of a conv with ki inputs */
static float wval(const uint8_t *w, int ki, int k, int o, int t)
{
    const uint8_t *seg = w + ((size_t)(o / 32) * (ki / 32) + k / 32) * CONV_WSEG;
    const int r = o % 32, i = k % 32, pp = t / 2, h = t & 1;
    float v[32];
    mx4_dec(seg + pp * 1024 + r * 32 + ((h ^ (r >> 2 & 1)) << 4), seg[14 * 1024 + (pp * 32 + r) * 2 + h], v);
    return v[i];
}
/* the MX4 input of conv i as the reference stores it (relu applied by the reader): x, a fold, a concat or a stored output */
static uint8_t *conv_in(const ref *r, int i, int n[3])
{
    const refcv *c = &r->cv[i];
    const ref_t *s = c->src < 0 ? &r->x : &r->a[c->src];
    memcpy(n, s->n, sizeof(int[3]));
    if (c->kind == RK_EA && c->l) for (int k = 0; k < 3; k++) n[k] /= 2;
    if (c->kind == RK_DA) memcpy(n, r->a[2 * c->l + 1].n, sizeof(int[3]));
    const size_t V = (size_t)n[0] * n[1] * n[2];
    uint8_t *q = malloc(ref_mxbytes(c->ci, V));
    if (c->kind == RK_EA && c->l) ref_fold(s->q, s->C, s->n, q);
    else if (c->kind == RK_DA) {
        uint8_t *u = malloc(ref_mxbytes(c->ci / 2, V));
        ref_unfold(r->a[i - 1].q, c->ci / 2, n, u);
        ref_concat(u, r->a[2 * c->l + 1].q, c->ci / 2, V, q);
        free(u);
        ref_mzero(q, c->ci, V, r->mk[c->lev]);   /* the unfolded half is not zero at this level's masked cells; the net's concat is (NETSPEC 5) */
    } else memcpy(q, s->q, ref_mxbytes(c->ci, V));
    return q;
}
/* wpack against the reference after one ref_grad on a 32^3 window with perturbed gains, biases and residual scales: every
   packed weight equals the reference's quantised conv / backward-data weight, the biases (s b), and wpack_grad maps
   ref_wgrad's G of the stored tensors to the reference's parameter gradient bit for bit */
static int test_wpack(void)
{
    enum { V = 32 * 32 * 32 };
    const int n[3] = {32, 32, 32};
    static uint8_t ct[V], set[V], wt[V];
    uint64_t s = 5;
    for (int v = 0; v < V; v++) { ct[v] = (uint8_t)(rng(&s) % 256); set[v] = (uint8_t)(1 + rng(&s) % 7); wt[v] = (uint8_t)(rng(&s) % 4); }
    ref *r = ref_open(REF_FP4, 9, 16);
    for (int i = 0; i < REF_NCONV; i++)
        for (int k = 0; k < r->cv[i].rows; k++) {
            r->p[r->cv[i].g + k] = 0.5f + (float)(rng(&s) % 1000) / 1000.f;
            r->p[r->cv[i].b + k] = (float)((int)(rng(&s) % 1000) - 500) / 5000.f;
        }
    for (int k = 0; k < 8; k++) r->p[r->soff + k] = (float)((int)(rng(&s) % 1000) - 500) / 1000.f;
    const uint64_t step = 3;
    ref_grad(r, ct, set, wt, n, step);
    const size_t nb = wpack_woff(r, REF_NCONV);
    uint8_t *w = malloc(nb), *wb = malloc(nb);
    float *bias = malloc(wpack_boff(r, REF_NCONV) * 4);
    double t0 = now_ms();
    wpack(r, r->p, w, wb, bias);
    const double tw = now_ms() - t0;
    size_t bad = 0, nw = 0;
    for (int i = 0; i < REF_NCONV; i++) {
        const refcv *c = &r->cv[i];
        const float *rw = (const float *)r->w + c->wo, *rb = (const float *)r->wb + c->wo, *b = bias + wpack_boff(r, i);
        const uint8_t *pw = w + wpack_woff(r, i), *pb = wb + wpack_woff(r, i);
        const double sc = c->kind == RK_RB ? (double)r->p[r->soff + c->l - 1] : 1;
        for (int t = 0; t < 28; t++)
            for (int k = 0; k < c->ci; k++)
                for (int o = 0; o < c->co; o++, nw++) {
                    const float f = wval(pw, c->ci, k, o, t), g = wval(pb, c->co, o, k, t);
                    bad += t < 27 ? f != rw[((size_t)t * c->ci + k) * c->co + o] || g != rb[((size_t)t * c->co + o) * c->ci + k] : f != 0 || g != 0;
                }
        for (int o = 0; o < c->co; o++) bad += b[o] != (o < c->rows ? (float)(sc * (double)r->p[c->b + o]) : 0.f);
    }
    printf("  wpack: %zu weights x 2 layouts against the reference's, %zu differ; %.1f ms on %d threads\n", nw, bad, tw, r->threads);
    /* one conv of every kind (and both ends of the encoder / decoder) */
    static const int CI[] = {0, 1, 2, 11, 12, 13, 28, 29, 30, 40, 41, 43};
    double *g = calloc(r->np, 8), tg = 0;
    size_t gbad = 0, ng = 0;
    for (size_t k = 0; k < sizeof CI / sizeof *CI; k++) {
        const int i = CI[k];
        const refcv *c = &r->cv[i];
        int nl[3];
        uint8_t *x = conv_in(r, i, nl);
        const uint8_t *gy = i == REF_HEAD ? r->gz.q : r->ga[i].q;
        float *G = malloc(27 * (size_t)c->ci * c->co * 4);
        double gb[1280];
        ref_wgrad(gy, c->co, x, c->ci, c->relu, nl, mx_seed(r->run, step, i, 2), G, gb, 16);
        t0 = now_ms();
        wpack_grad(r, r->p, i, G, gb, g);
        tg += now_ms() - t0;
        size_t d = 0, m = (size_t)c->rows * 27 * c->ci;
        /* the same formulas compiled in two files: equal to rounding (1e-12 relative), not to the bit, since each may be contracted or reordered its own way */
#define DIFF(a, b) (!fp_le(fabs((a) - (b)), 1e-12 * (fabs(a) + fabs(b))))
        for (size_t j = c->w; j < c->w + m; j++) d += DIFF(g[j], r->g[j]);
        for (int o = 0; o < c->rows; o++) d += DIFF(g[c->g + o], r->g[c->g + o]) + DIFF(g[c->b + o], r->g[c->b + o]);
        if (c->kind == RK_RB) d += DIFF(g[r->soff + c->l - 1], r->g[r->soff + c->l - 1]), m++;
#undef DIFF
        gbad += d;
        ng += m + 2 * (size_t)c->rows;
        free(x); free(G);
    }
    printf("  wpack_grad: %zu gradient entries of %zu convs against the reference's, %zu differ; %.1f ms\n", ng, sizeof CI / sizeof *CI, gbad, tg);
    free(w); free(wb); free(bias); free(g);
    ref_close(r);
    return bad || gbad;
}
ULTRA_TEST(wpack);

/* bytes on the device for one shape at window N: inputs, workspace, G, gb */
static size_t wg_bytes(const wshape *s, int N)
{
    const int g = N >> s->lev, n[3] = {g, g, g};
    const size_t V = (size_t)g * g * g;
    return V * (s->ci + s->co) / 32 * 17 + wgrad_ws(s->ci, s->co, n) + 27 * (size_t)s->ci * s->co * 4 + s->co * 8 + 4096;
}
/* ultra wgradbench [--n N] [--gpu G]: every shape at its own grid of an N^3 window (prep and GEMM, mean of 3 after a warm-up) */
static int wgradbench(int argc, char **argv)
{
    int N = 288, dev = gpu_test_dev();
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 < argc && !strcmp(argv[i], "--n")) N = atoi(argv[i + 1]);
        else if (i + 1 < argc && !strcmp(argv[i], "--gpu")) dev = atoi(argv[i + 1]);
        else { fprintf(stderr, "usage: ultra wgradbench [--n N] [--gpu G]\n"); return 2; }
    }
    GPU_CK(cudaSetDevice(dev));
    size_t fr, tot, need = 0;
    GPU_CK(cudaMemGetInfo(&fr, &tot));
    int big = 32;
    for (int M = 32;; M += 32) {
        size_t m = 0;
        for (int i = 0; i < NSH; i++) m = wg_bytes(&SH[i], M) > m ? wg_bytes(&SH[i], M) : m;
        if (m > tot - ((size_t)512 << 20)) break;
        big = M;
    }
    for (int i = 0; i < NSH; i++) need = wg_bytes(&SH[i], N) > need ? wg_bytes(&SH[i], N) : need;
    printf("gpu %d: %.2f GB total; largest N^3 whose biggest shape fits (512 MB spare): %d\n", dev, tot / 1e9, big);
    gpu_open(dev, need);
    printf("%-13s %5s %5s %4s %12s %9s %9s %9s %8s\n", "conv", "ci", "co", "grid", "ws MB", "prep ms", "gemm ms", "total ms", "TMAC/s");
    double sum = 0, net = 0;
    for (int i = 0; i < NSH; i++) {
        const wshape *s = &SH[i];
        const int g = N >> s->lev, n[3] = {g, g, g};
        const size_t V = (size_t)g * g * g, nx = V * s->ci / 32 * 17, ng = V * s->co / 32 * 17, nh = ((nx > ng ? nx : ng) + 7) / 8;
        uint8_t *dx = gpu_alloc(nx), *dg = gpu_alloc(ng);
        uint64_t *h = malloc(nh * 8), r = 77 + i;
        for (size_t k = 0; k < nh; k++) h[k] = rng(&r);   /* random nibbles, scale bytes 124 */
        void *ws = gpu_alloc(wgrad_ws(s->ci, s->co, n));
        float *G = gpu_alloc(27 * (size_t)s->ci * s->co * 4);
        double *gb = gpu_alloc(s->co * 8);
        memset((uint8_t *)h + V * s->ci / 32 * 16, 124, V * s->ci / 32);
        gpu_up(dx, h, nx);
        memset((uint8_t *)h + V * s->co / 32 * 16, 124, V * s->co / 32);
        gpu_up(dg, h, ng);
        double tp = 0, tm = 0;
        for (int it = 0; it < 4; it++) {
            double a = 0, b = 0;
            for (int k = 0, ns = wgrad_slabs(s->ci, s->co, n); k < ns; k++) {
                gpu_t0();
                wgrad_prep(dg, s->co, dx, nullptr, 0, s->ci, s->relu, n, 12345u, ws, k, nullptr);
                a += gpu_ms();
                gpu_t0();
                wgrad_mm(s->co, s->ci, n, ws, G, gb, k, nullptr);
                b += gpu_ms();
            }
            if (it) { tp += a / 3; tm += b / 3; }
        }
        gpu_sync();
        sum += tp + tm;
        net += s->k * (tp + tm);
        printf("%-13s %5d %5d %4d %12.1f %9.3f %9.3f %9.3f %8.1f\n", s->name, s->ci, s->co, g, wgrad_ws(s->ci, s->co, n) / 1e6, tp, tm,
               tp + tm, 27.0 * s->ci * s->co * V / ((tp + tm) * 1e-3) * 1e-12);
        gpu_reset(0);
        free(h);
    }
    printf("sum over the %d distinct shapes %.1f ms; over the 44 convs %.1f ms; largest shape needs %.2f GB at N = %d\n", NSH, sum, net, need / 1e9, N);
    gpu_close();
    return 0;
}
ULTRA_CMD(wgradbench, wgradbench, "weight-gradient timing per conv shape: wgradbench [--n N] [--gpu G]");

/* ---- ultra wgradprec: the fp32 accumulation of wgrad at large windows (rev-kernels 3) ----
   Operands that the pre-pass passes through unchanged: e2m1 nibbles at one scale byte per plane (127 + z % 9 - 4), so the operand
   blocks (a channel, 32 x of a row) re-round losslessly and SR of a grid value is the value. Then every product is a multiple of
   2^-10 below 2^14 and the double sums (a few 1e7 terms) are exact: G and gb against the exact values, the error per entry against
   its terms' magnitude A = sum |gy| |u| and against |G| itself */
typedef struct { const float *g, *u; int co, ci, relu, n[3], z0, z1; double *G, *A, *gb; } wpjob;
static void *wp_task(void *a_)
{
    wpjob *j = a_;
    const int D = j->n[0], H = j->n[1], W = j->n[2], ci = j->ci, co = j->co;
    double *row = malloc((size_t)ci * 8);
    for (int z = j->z0; z < j->z1; z++)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                const size_t v = ((size_t)z * H + y) * W + x;
                const float *gv = j->g + v * co;
                for (int o = 0; o < co; o++) j->gb[o] += gv[o];
                for (int t = 0; t < 27; t++) {
                    const int zz = z + t / 9 - 1, yy = y + t / 3 % 3 - 1, xx = x + t % 3 - 1;
                    if (zz < 0 || zz >= D || yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
                    const float *uv = j->u + (((size_t)zz * H + yy) * W + xx) * ci;
                    for (int k = 0; k < ci; k++) row[k] = j->relu && uv[k] < 0 ? 0 : uv[k];
                    double *Gt = j->G + (size_t)t * ci * co, *At = j->A + (size_t)t * ci * co;
                    for (int k = 0; k < ci; k++) {
                        const double uk = row[k], ua = fabs(uk);
                        if (uk == 0) continue;
                        double *Gr = Gt + (size_t)k * co, *Ar = At + (size_t)k * co;
                        for (int o = 0; o < co; o++) { Gr[o] += uk * gv[o]; Ar[o] += ua * fabs(gv[o]); }
                    }
                }
            }
    free(row);
    return nullptr;
}
static int wgradprec(int argc, char **argv)
{
    int dev = gpu_test_dev(), N = 512, Dn = 48, ci = 32, co = 32, relu = 1;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) { fprintf(stderr, "usage: ultra wgradprec [--n N] [--d D] [--ci C] [--co C] [--gpu G]\n"); return 2; }
        if (!strcmp(argv[i], "--n")) N = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--d")) Dn = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--ci")) ci = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--co")) co = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--gpu")) dev = atoi(argv[i + 1]);
        else { fprintf(stderr, "usage: ultra wgradprec [--n N] [--d D] [--ci C] [--co C] [--gpu G]\n"); return 2; }
    }
    if (N < 1 || Dn < 1 || ci % 32 || co % 32 || ci < 32 || co < 32) { fprintf(stderr, "wgradprec: bad sizes\n"); return 2; }
    const int n[3] = {Dn, N, N};
    const size_t V = (size_t)Dn * N * N, nG = 27 * (size_t)ci * co;
    /* the tensors: nibbles random, scale byte per plane */
    uint8_t *hg = malloc(V * co / 32 * 17), *hx = malloc(V * ci / 32 * 17);
    float *g = malloc(V * co * 4), *u = malloc(V * ci * 4);
    uint64_t r = 2024;
    for (int pass = 0; pass < 2; pass++) {
        const int C = pass ? ci : co;
        uint8_t *q = pass ? hx : hg;
        float *f = pass ? u : g;
        const size_t nb = (size_t)C / 32;
        for (size_t i = 0; i < V * nb * 16; i += 8) { const uint64_t w = rng(&r); memcpy(q + i, &w, 8); }
        for (size_t b = 0; b < nb; b++)
            for (size_t v = 0; v < V; v++) {
                const unsigned e = (unsigned)(127 + (int)(v / ((size_t)N * N) % 9) - 4);
                q[V * nb * 16 + b * V + v] = (uint8_t)e;
                float t[32];
                mx4_dec(q + (b * V + v) * 16, e, t);
                for (int c = 0; c < 32; c++) f[v * C + 32 * b + c] = t[c];
            }
    }
    /* exact sums on the host, planes split over the threads */
    const int nth = ultra_threads() < Dn ? ultra_threads() : Dn;
    wpjob *jb = calloc(nth, sizeof *jb);
    pthread_t *th = malloc(nth * sizeof *th);
    double t0 = now_ms();
    for (int k = 0; k < nth; k++) {
        jb[k] = (wpjob){g, u, co, ci, relu, {n[0], n[1], n[2]}, Dn * k / nth, Dn * (k + 1) / nth, calloc(nG, 8), calloc(nG, 8), calloc(co, 8)};
        ultra_spawn(&th[k], wp_task, &jb[k], "wgradprec");
    }
    double *G = calloc(nG, 8), *A = calloc(nG, 8), *gbx = calloc(co, 8);
    for (int k = 0; k < nth; k++) {
        pthread_join(th[k], nullptr);
        for (size_t i = 0; i < nG; i++) G[i] += jb[k].G[i], A[i] += jb[k].A[i];
        for (int o = 0; o < co; o++) gbx[o] += jb[k].gb[o];
        free(jb[k].G); free(jb[k].A); free(jb[k].gb);
    }
    const double th_ms = now_ms() - t0;
    /* the device */
    GPU_CK(cudaSetDevice(dev));
    gpu_open(dev, V * (ci + co) / 32 * 17 + wgrad_ws(ci, co, n) + nG * 4 + co * 8 + ((size_t)64 << 20));
    uint8_t *dg = gpu_alloc(V * co / 32 * 17), *dx = gpu_alloc(V * ci / 32 * 17);
    void *ws = gpu_alloc(wgrad_ws(ci, co, n));
    float *dG = gpu_alloc(nG * 4), *Gg = malloc(nG * 4);
    double *dgb = gpu_alloc(co * 8), gb[1280];
    gpu_up(dg, hg, V * co / 32 * 17);
    gpu_up(dx, hx, V * ci / 32 * 17);
    const int ns = wgrad_slabs(ci, co, n);
    for (int k = 0; k < ns; k++) {
        wgrad_prep(dg, co, dx, nullptr, 0, ci, relu, n, 99u, ws, k, nullptr);
        wgrad_mm(co, ci, n, ws, dG, dgb, k, nullptr);
    }
    gpu_sync();
    gpu_down(Gg, dG, nG * 4);
    gpu_down(gb, dgb, co * 8);
    gpu_close();
    double ea = 0, er = 0, em = 0, gm = 0, sa = 0, eb = 0, bm = 0;
    size_t nr = 0, big = 0;
    for (size_t i = 0; i < nG; i++) gm = fmax(gm, fabs(G[i]));
    for (size_t i = 0; i < nG; i++) {
        const double d = fabs(Gg[i] - G[i]);
        em = fmax(em, d);
        if (A[i] > 0) { const double e = d / A[i]; ea = fmax(ea, e); sa += e; nr++; }
        if (fabs(G[i]) > 1e-3 * gm) { er = fmax(er, d / fabs(G[i])); big += d > 1e-4 * fabs(G[i]); }
    }
    for (int o = 0; o < co; o++) { eb = fmax(eb, fabs(gb[o] - gbx[o])); bm = fmax(bm, fabs(gbx[o])); }
    printf("wgradprec %d -> %d relu %d window %dx%dx%d (%d wgrad slabs; exact sums on %d threads in %.0f ms)\n", ci, co, relu, n[0], n[1], n[2],
           ns, nth, th_ms);
    printf("  G: max |diff| / max |G| %.2e; per entry |diff| / A: max %.2e, mean %.2e; |diff| / |G| (entries above 1e-3 max |G|): max %.2e, %zu beyond 1e-4\n",
           em / gm, ea, nr ? sa / nr : 0, er, big);
    printf("  gb: max |diff| / max |gb| %.2e\n", bm > 0 ? eb / bm : 0);
    free(hg); free(hx); free(g); free(u); free(jb); free(th); free(G); free(A); free(gbx); free(Gg);
    return 0;
}
ULTRA_CMD(wgradprec, wgradprec, "wgrad's fp32 accumulation against exact sums at a large window: wgradprec [--n N] [--d D] [--ci C] [--co C] [--gpu G]");

/* `ultra kbench`: per-kernel roofline of one training step's convolutions. Every conv of NETSPEC 2 at its grid of an N^3
   window (dense: no skip mask): forward, backward-data (masked by a random stored input, with the net's residuals), weight
   gradient pre-pass and GEMM; each against the card's measured fp4 MMA rate and DRAM copy bandwidth (kbench.cu). Columns:
   ms, achieved TMAC/s (27 ci co V useful MACs) or GB/s (the bytes the kernel must move as it is designed), and % of its bound
   max(MACs / MMA peak, bytes / copy bandwidth). Class totals count every one of the 44 convs (r1 .. r8 timed once). */
#include "ultra.h"
#include "conv.h"
#include "wgrad.h"
#include "gpu.h"
#include "ref.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime_api.h>

void kbench_peaks(void *buf, double *tmac, double *tmac2, double *copy, double *read);
void kbench_occ(void *buf);

typedef struct { const char *name; int ci, co, lev, relu, fres, bres, k; } kconv;   /* k: convs of this shape in the net */
static const kconv KC[] = {
    {"e0a", 32, 32, 0, 0, 0, 0, 1},       {"e0b", 32, 32, 0, 1, 0, 0, 1},      {"e1a", 256, 64, 1, 1, 0, 1, 1},     {"e1b", 64, 64, 1, 1, 0, 0, 1},
    {"e2a", 512, 96, 2, 1, 0, 1, 1},      {"e2b", 96, 96, 2, 1, 0, 0, 1},      {"e3a", 768, 128, 3, 1, 0, 1, 1},    {"e3b", 128, 128, 3, 1, 0, 0, 1},
    {"e4a", 1024, 160, 4, 1, 0, 1, 1},    {"e4b", 160, 160, 4, 1, 0, 0, 1},    {"e5a", 1280, 192, 5, 1, 0, 1, 1},   {"e5b", 192, 192, 5, 1, 0, 0, 1},
    {"r_a", 192, 192, 5, 1, 0, 1, 8},     {"r_b", 192, 192, 5, 1, 1, 0, 8},
    {"u4", 192, 1280, 5, 1, 0, 0, 1},     {"d4a", 320, 160, 4, 1, 0, 0, 1},    {"d4b", 160, 160, 4, 1, 0, 0, 1},
    {"u3", 160, 1024, 4, 1, 0, 0, 1},     {"d3a", 256, 128, 3, 1, 0, 0, 1},    {"d3b", 128, 128, 3, 1, 0, 0, 1},
    {"u2", 128, 768, 3, 1, 0, 0, 1},      {"d2a", 192, 96, 2, 1, 0, 0, 1},     {"d2b", 96, 96, 2, 1, 0, 0, 1},
    {"u1", 96, 512, 2, 1, 0, 0, 1},       {"d1a", 128, 64, 1, 1, 0, 0, 1},     {"d1b", 64, 64, 1, 1, 0, 0, 1},
    {"u0", 64, 256, 1, 1, 0, 0, 1},       {"d0a", 64, 32, 0, 1, 0, 0, 1},      {"d0b", 32, 32, 0, 1, 0, 0, 1},
    {"head", 32, 32, 0, 1, 0, 0, 1},
};
enum { NKC = sizeof KC / sizeof *KC, NCL = 4 };
static const char *CLN[NCL] = {"conv fwd", "conv bwd-data", "wgrad prep", "wgrad mm"};

static uint64_t rng(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
/* a device MX4 tensor of C channels over V voxels: random nibbles, scale bytes 120 .. 127 */
static void mx_fill(uint8_t *d, int C, size_t V, uint64_t s)
{
    const size_t P = (size_t)16 << 20, nq = (size_t)C / 32 * V * 16, ns = (size_t)C / 32 * V;
    uint8_t *h = malloc(P);
    for (size_t i = 0; i < P; i += 8) { const uint64_t r = rng(&s); memcpy(h + i, &r, 8); }
    for (size_t o = 0; o < nq; o += P) gpu_up(d + o, h, nq - o < P ? nq - o : P);
    for (size_t i = 0; i < P; i++) h[i] = (uint8_t)(120 + (h[i] & 7));
    for (size_t o = 0; o < ns; o += P) gpu_up(d + nq + o, h, ns - o < P ? ns - o : P);
    free(h);
}
static const tile *tl_dev(const int n[3], size_t *nt)
{
    *nt = tiles_make(n, nullptr);
    tile *h = malloc(*nt * sizeof *h);
    tiles_make(n, h);
    tile *d = gpu_alloc(*nt * sizeof *h);
    gpu_up(d, h, *nt * sizeof *h);
    free(h);
    return d;
}
/* packed weights: random nibbles, scales 118 .. 125 */
static uint8_t *w_dev(int ci, int co, uint64_t s)
{
    const size_t nb = conv_wbytes(ci, co);
    uint8_t *h = malloc(nb), *d = gpu_alloc(nb);
    for (size_t i = 0; i < nb; i += 8) { const uint64_t r = rng(&s); memcpy(h + i, &r, nb - i < 8 ? nb - i : 8); }
    for (size_t g = 0; g < nb / CONV_WSEG; g++)
        for (int i = 14 * 1024; i < CONV_WSEG; i++) h[g * CONV_WSEG + i] = (uint8_t)(118 + (h[g * CONV_WSEG + i] & 7));
    gpu_up(d, h, nb);
    free(h);
    return d;
}
static double timed(int reps, void (*f)(void *), void *a)
{
    f(a);
    gpu_t0();
    for (int k = 0; k < reps; k++) f(a);
    return gpu_ms() / reps;
}
static void run_conv(void *a) { conv((const conv_p *)a); }
typedef struct { const uint8_t *gy, *x; int ci, co, relu, n[3]; void *ws; float *G; double *gb; int ns, s2wl; } wjob;
static void run_prep(void *a)
{
    const wjob *j = a;
    const wgrad_glob gl = {.s2wl = j->s2wl};
    for (int s = 0; s < j->ns; s++) wgrad_prep_g(j->gy, j->co, j->x, nullptr, 0, j->ci, j->relu, j->n, 12345u, j->ws, s, nullptr, &gl);
}
static void run_mm(void *a)
{
    const wjob *j = a;
    const wgrad_glob gl = {.s2wl = j->s2wl};
    for (int s = 0; s < j->ns; s++) wgrad_mm_g(j->co, j->ci, j->n, j->ws, j->G, j->gb, s, nullptr, &gl);
}
/* (prep and mm by slab: the GEMM of slab s needs its own pre-pass; timed as a pair, then the pre-pass alone) */
static void run_wg(void *a)
{
    const wjob *j = a;
    for (int s = 0; s < j->ns; s++) {
        const wgrad_glob gl = {.s2wl = j->s2wl};
        wgrad_prep_g(j->gy, j->co, j->x, nullptr, 0, j->ci, j->relu, j->n, 12345u, j->ws, s, nullptr, &gl);
        wgrad_mm_g(j->co, j->ci, j->n, j->ws, j->G, j->gb, s, nullptr, &gl);
    }
}

static int kbench(int argc, char **argv)
{
    int N = 256, dev = 0, reps = 3, occ = 0;
    const char *only = nullptr;
    int s2 = 0;   /* --s2 1: stride-2 e_la (spec_var 2): conv_p / wgrad_glob s2wl */
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 < argc && !strcmp(argv[i], "--n")) N = atoi(argv[i + 1]);
        else if (i + 1 < argc && !strcmp(argv[i], "--gpu")) dev = atoi(argv[i + 1]);
        else if (i + 1 < argc && !strcmp(argv[i], "--reps")) reps = atoi(argv[i + 1]);
        else if (i + 1 < argc && !strcmp(argv[i], "--only")) only = argv[i + 1];
        else if (i + 1 < argc && !strcmp(argv[i], "--s2")) s2 = atoi(argv[i + 1]);
        else if (i + 1 < argc && !strcmp(argv[i], "--occ")) occ = atoi(argv[i + 1]);
        else { fprintf(stderr, "usage: ultra kbench [--n N (multiple of 32)] [--gpu G] [--reps R] [--only NAME[,NAME..]] [--occ 1: MMA rate by warps per scheduler] [--s2 1: e_la (l >= 1) as spec_var 2's stride-2 conv, dead taps skipped]\n"); return 2; }
    }
    if (N < 32 || N % 32) { fprintf(stderr, "kbench: N must be a multiple of 32\n"); return 2; }
    size_t bx = 0, bw = 0;
    for (int i = 0; i < NKC; i++) {
        const int g = N >> KC[i].lev, n[3] = {g, g, g};
        const size_t V = (size_t)g * g * g, a = (size_t)KC[i].ci / 32 * 17 * V, b = (size_t)KC[i].co / 32 * 17 * V, w = wgrad_ws(KC[i].ci, KC[i].co, n);
        bx = a > bx ? a : bx; bx = b > bx ? b : bx; bw = w > bw ? w : bw;
    }
    const size_t lg = (size_t)REF_K * 4 * N * N * N;   /* the head's fp32 logits */
    bx = ((bx > lg ? bx : lg) + 255) & ~(size_t)255;
    const size_t pk = ((size_t)2 << 30) + 8192, need = 5 * bx + bw + 27 * 1280 * 192 * 4 + ((size_t)256 << 20);
    gpu_open(dev, need > pk ? need : pk);
    double peak, peak2, copy, rd;
    {
        const size_t m = gpu_mark();
        void *b = gpu_alloc(pk);
        kbench_peaks(b, &peak, &peak2, &copy, &rd);
        if (occ) kbench_occ(b);
        gpu_reset(m);
    }
    const char *sass = getenv("MCUDA_SASS");
    printf("kbench N=%d gpu %d (MCUDA_SASS=%s): fp4 MMA peak %.1f TMAC/s (distinct operands %.1f), DRAM copy %.1f GB/s, read %.1f GB/s; mean of %d after a warm-up\n", N, dev,
           sass ? sass : "default", peak, peak2, copy, rd, reps);
    printf("%-5s %5s %5s %4s | %8s %6s %4s | %8s %6s %4s | %8s %6s %4s | %8s %6s %4s\n", "conv", "ci", "co", "grid", "fwd ms", "TMAC/s", "%bd",
           "bwd ms", "TMAC/s", "%bd", "prep ms", "GB/s", "%bd", "mm ms", "TMAC/s", "%bd");
    uint8_t *x = gpu_alloc(bx), *gy = gpu_alloc(bx), *y = gpu_alloc(bx), *r = gpu_alloc(bx), *m = gpu_alloc(bx);
    void *ws = gpu_alloc(bw);
    float *G = gpu_alloc(27 * 1280 * 192 * 4);
    double tot[NCL] = {0}, bnd[NCL] = {0}, gmac[NCL] = {0}, gb[NCL] = {0};
    for (int i = 0; i < NKC; i++) {
        const kconv *c = &KC[i];
        if (only && !strstr(only, c->name)) continue;
        const int g = N >> c->lev, n[3] = {g, g, g};
        const size_t V = (size_t)g * g * g, mark = gpu_mark();
        const int head = !strcmp(c->name, "head");
        const double mac = 27.0 * c->ci * c->co * V, bi = c->ci / 32 * 17.0 * V, bo = c->co / 32 * 17.0 * V;
        mx_fill(x, c->ci, V, 1 + i);
        mx_fill(gy, c->co, V, 6 + i);
        mx_fill(r, c->fres ? c->co : c->ci, V, 2 + i);
        mx_fill(m, c->ci, V, 3 + i);
        uint8_t *w = w_dev(c->ci, c->co, 4 + i), *wb = w_dev(c->co, c->ci, 5 + i);
        float *bias = gpu_alloc(c->co * 4);
        double *dgb = gpu_alloc(c->co * 8);
        GPU_CK(cudaMemset(bias, 0, c->co * 4));
        size_t nt;
        const tile *tl = tl_dev(n, &nt);
        conv_p p = {.x = x, .w = w, .bias = bias, .res = c->fres ? r : nullptr, .y = y, .ci = c->ci, .co = c->co, .K = head ? REF_K : 0,
                    .relu = c->relu, .tl = tl, .nt = nt, .n = {g, g, g}};
        conv_p q = {.x = gy, .w = wb, .res = c->bres ? r : nullptr, .mask = m, .y = y, .ci = c->co, .co = c->ci, .seed = 12345, .tl = tl, .nt = nt,
                    .n = {g, g, g}};
        if (!strcmp(c->name, "e5b") || !strcmp(c->name, "r_b")) {   /* the tower's bf16 stream (NETSPEC 3): written, and r_b's residual */
            p.yb = gpu_alloc((size_t)c->co * V * 2);
            if (c->fres) p.resb = gpu_alloc((size_t)c->co * V * 2), p.res = nullptr;
            GPU_CK(cudaMemset(p.yb, 0, (size_t)c->co * V * 2));
            if (p.resb) GPU_CK(cudaMemset((void *)p.resb, 0, (size_t)c->co * V * 2));
        }
        const int s2wl = s2 && c->name[0] == 'e' && c->name[2] == 'a' && c->lev >= 1 ? c->ci / 8 / 32 : 0;
        p.s2wl = q.s2wl = s2wl, q.s2bwd = 1;
        wjob j = {gy, x, c->ci, c->co, c->relu, {g, g, g}, ws, G, dgb, wgrad_slabs(c->ci, c->co, n), s2wl};
        double ms[NCL], by[NCL];
        ms[0] = timed(reps, run_conv, &p);
        by[0] = bi + (head ? REF_K * 4.0 * V : bo) + (c->fres ? bo : 0);
        ms[1] = strcmp(c->name, "e0a") ? timed(reps, run_conv, &q) : 0;
        by[1] = ms[1] > 0 ? bo + 2 * bi + (c->bres ? bi : 0) : 0;
        ms[2] = timed(reps, run_prep, &j);
        by[2] = (bo + bi) + (bo + 3 * bi);
        ms[3] = timed(reps, run_wg, &j) - ms[2];
        by[3] = bo + 3 * bi;
        printf("%-5s %5d %5d %4d", c->name, c->ci, c->co, g);
        for (int k = 0; k < NCL; k++) {
            const double mk = k == 2 ? 0 : (k == 1 && ms[1] <= 0 ? 0 : mac), b = mk / (peak * 1e9) > by[k] / (copy * 1e6) ? mk / (peak * 1e9) : by[k] / (copy * 1e6);
            if (ms[k] <= 0) { printf(" | %8s %6s %4s", "-", "-", "-"); continue; }
            printf(" | %8.3f %6.1f %4.0f", ms[k], k == 2 ? by[k] / ms[k] * 1e-6 : mk / ms[k] * 1e-9, 100 * b / ms[k]);
            tot[k] += c->k * ms[k]; bnd[k] += c->k * b; gmac[k] += c->k * mk * 1e-9; gb[k] += c->k * by[k] * 1e-9;
        }
        printf("%s\n", c->k > 1 ? "   (x8)" : "");
        fflush(stdout);
        gpu_reset(mark);
    }
    printf("class totals over the 44 convs (no recomputation): GMAC, GB moved, bound ms, ms, %% of bound\n");
    double st = 0, sb = 0;
    for (int k = 0; k < NCL; k++) {
        printf("  %-14s %8.0f %7.2f %7.1f %7.1f %5.0f %%\n", CLN[k], gmac[k], gb[k], bnd[k], tot[k], tot[k] > 0 ? 100 * bnd[k] / tot[k] : 0);
        st += tot[k]; sb += bnd[k];
    }
    printf("  %-14s %8s %7s %7.1f %7.1f %5.0f %%\n", "all", "", "", sb, st, st > 0 ? 100 * sb / st : 0);
    gpu_close();
    return 0;
}
ULTRA_CMD(kbench, kbench, "per-kernel roofline of the convolutions of a training step: kbench [--n N] [--gpu G] [--reps R] [--only NAMES]");

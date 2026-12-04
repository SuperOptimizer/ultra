/* actstat.h on the host: the accumulator's layout and the statistics from it (the device fills the same layout) */
#include "actstat.h"
#include "ultra.h"
#include <math.h>
#include <string.h>
#include <stdio.h>

size_t act_acc_n(int C) { return 3 + (size_t)C + (C <= ACT_GRAM_MAX ? (size_t)C * C : 0); }
void act_host(const float *x, int C, size_t V, size_t stride, double *acc)
{
    if (stride < 1) stride = 1;
    for (size_t v = 0; v < V; v += stride) {
        const float *r = x + v * C;
        int any = 0;
        for (int c = 0; c < C; c++) any |= r[c] != 0;
        if (!any) continue;
        acc[0] += 1;
        for (int a = 0; a < C; a++) {
            acc[1] += (double)r[a] * r[a], acc[2] += r[a] > 0, acc[3 + a] += r[a];
            if (C <= ACT_GRAM_MAX) for (int b = a; b < C; b++) acc[3 + C + (size_t)a * C + b] += (double)r[a] * r[b];
        }
    }
}
void act_fin(const double *acc, int C, double *rms, double *pos, double *erank)
{
    const double n = acc[0];
    *rms = n > 0 ? sqrt(acc[1] / (n * C)) : NAN;
    *pos = n > 0 ? acc[2] / (n * C) : NAN;
    *erank = NAN;
    if (!(n > 1) || C > ACT_GRAM_MAX) return;
    double tr = 0, tr2 = 0;
    for (int a = 0; a < C; a++)
        for (int b = a; b < C; b++) {
            const double c = acc[3 + C + (size_t)a * C + b] / n - acc[3 + a] / n * (acc[3 + b] / n);
            if (a == b) tr += c, tr2 += c * c;
            else tr2 += 2 * c * c;
        }
    *erank = tr2 > 0 ? tr * tr / tr2 : NAN;
}

/* the statistics against known cases: isotropic channels have an effective rank near C, a rank-r mixture near r, one direction 1;
   all-zero cells are not counted; the share of positives of a symmetric law is about 1/2 */
static double gauss(uint64_t *s)
{
    double a = 0;
    for (int i = 0; i < 12; i++) { *s = *s * 6364136223846793005ull + 1442695040888963407ull; a += (double)(*s >> 11) * 0x1p-53; }
    return a - 6;
}
static int test_actstat(void)
{
    enum { C = 64, V = 20000 };
    static float x[(size_t)V * C];
    uint64_t s = 7;
    double acc[3 + C + C * C], rms[4], pos[4], er[4];
    for (int k = 0; k < 4; k++) {   /* 0 isotropic, 1 rank 4, 2 one direction, 3 isotropic x 10 with every other cell all-zero */
        for (size_t v = 0; v < V; v++) {
            double z[4];
            for (int j = 0; j < 4; j++) z[j] = gauss(&s);
            for (int c = 0; c < C; c++)
                x[v * C + c] = (float)(k == 0 ? gauss(&s) : k == 1 ? z[c % 4] + 0.01 * gauss(&s) : k == 2 ? z[0] * (1 + c % 3) : (v & 1 ? 0 : 10 * gauss(&s)));
        }
        memset(acc, 0, sizeof acc);
        act_host(x, C, V, 1, acc);
        act_fin(acc, C, rms + k, pos + k, er + k);
    }
    printf("  actstat: effective rank isotropic %.1f (of %d), rank-4 %.2f, one direction %.2f, isotropic x10 half empty %.1f; rms %.2f / %.2f; positive share %.3f\n",
           er[0], C, er[1], er[2], er[3], rms[0], rms[3], pos[0]);
    return !(er[0] > 0.9 * C && fabs(er[1] - 4) < 0.3 && fabs(er[2] - 1) < 0.01 && er[3] > 0.9 * C && fabs(rms[0] - 1) < 0.02 && fabs(rms[3] - 10) < 0.2 &&
             fabs(pos[0] - 0.5) < 0.01 && acc[0] == V / 2);
}
ULTRA_TEST(actstat);

/* the device's statistics of an MX4 tensor equal the host's of its decoded values (32 and 192 channels, rank-4 data with skipped
   cells, every cell and every 3rd) */
#include "gpu.h"
#include "ref.h"
#include <cuda_runtime_api.h>
#include <stdlib.h>
static int test_gactstat(void)
{
    GPU_TEST_DEV(dev);
    (void)dev;
    int bad = 0;
    const int Cs[2] = {32, 192};
    for (int t = 0; t < 2; t++) {
        const int C = Cs[t];
        const size_t V = 30000;
        float *x = malloc(V * C * 4);
        uint8_t *mx = malloc(ref_mxbytes(C, V));
        uint64_t s = 11;
        for (size_t v = 0; v < V; v++) {
            double z[4];
            for (int j = 0; j < 4; j++) z[j] = gauss(&s);
            for (int c = 0; c < C; c++) x[v * C + c] = v % 7 == 3 ? 0.f : (float)(z[c % 4] + 0.3 * gauss(&s) + 0.5);
        }
        ref_mxenc(x, C, V, 0, mx);
        ref_mxdec(mx, C, V, x);   /* the values the tensor holds */
        uint8_t *dq;
        double *dacc;
        const size_t na = act_acc_n(C);
        GPU_CK(cudaMalloc((void **)&dq, ref_mxbytes(C, V)));
        GPU_CK(cudaMalloc((void **)&dacc, na * 8));
        gpu_up(dq, mx, ref_mxbytes(C, V));
        for (int st = 1; st <= 3; st += 2) {
            double *hd = calloc(na, 8), *hh = calloc(na, 8), a[3], b[3];
            GPU_CK(cudaMemset(dacc, 0, na * 8));
            act_mx(dq, C, V, (size_t)st, dacc);
            gpu_down(hd, dacc, na * 8);
            act_host(x, C, V, (size_t)st, hh);
            act_fin(hd, C, &a[0], &a[1], &a[2]), act_fin(hh, C, &b[0], &b[1], &b[2]);
            const int ok = hd[0] == hh[0] && fabs(a[0] / b[0] - 1) < 1e-5 && fabs(a[1] - b[1]) < 1e-9 && fabs(a[2] / b[2] - 1) < 1e-4;
            printf("  C %d stride %d: device rms %.6g pos %.6f erank %.4f, host %.6g %.6f %.4f (%0.f / %.0f live cells)%s\n", C, st, a[0], a[1], a[2], b[0], b[1], b[2], hd[0], hh[0], ok ? "" : "  DIFFER");
            bad |= !ok;
            free(hd), free(hh);
        }
        cudaFree(dq), cudaFree(dacc);
        free(x), free(mx);
    }
    return bad;
}
ULTRA_TEST(gactstat);

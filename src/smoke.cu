#include "ultra.h"
#include <stdio.h>
#include <stdlib.h>

__global__ void affine(const float *x, float *y, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = 2 * x[i] + 1;
}

extern "C" void smoke_affine(const float *x, float *y, int n)
{
    affine<<<(n + 255) / 256, 256>>>(x, y, n);
}

static int smoke(int dev)
{
    enum { N = 100000 };
    static float x[N], y[N];
    for (int i = 0; i < N; i++) x[i] = (float)(i % 1000);
    gpu_open(dev, (size_t)1 << 20 << 4);
    float *dx = (float *)gpu_alloc(sizeof x), *dy = (float *)gpu_alloc(sizeof y);
    gpu_up(dx, x, sizeof x);
    gpu_t0();
    smoke_affine(dx, dy, N);
    gpu_sync();
    double ms = gpu_ms();
    gpu_down(y, dy, sizeof y);
    gpu_close();
    for (int i = 0; i < N; i++)
        if (y[i] != 2 * x[i] + 1) { fprintf(stderr, "gpu%d: y[%d] = %g\n", dev, i, y[i]); return 1; }
    printf("  gpu%d kernel %.2f ms\n", dev, ms);
    return 0;
}

/* device k's smoke test runs when --gpu k names it */
static int smoke_on(int k)
{
    const int d = gpu_test_dev();
    if (d < 0) return ULTRA_SKIP;
    if (d != k) { printf("  skip: gpu%d runs with --gpu %d\n", k, k); return ULTRA_SKIP; }
    return smoke(k);
}
ULTRA_C int test_gpu0(void) { return smoke_on(0); }
ULTRA_C int test_gpu1(void) { return smoke_on(1); }
ULTRA_TEST(gpu0);
ULTRA_TEST(gpu1);

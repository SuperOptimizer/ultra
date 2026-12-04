/* actstat.h on the device: one thread per sampled cell decodes its C channels (MX4: 16 bytes of e2m1 nibbles per 32-channel block,
   channel 8 k + j in nibble j of word k, scale byte 2^(s - 127)) into a scratch row; a second kernel sums the rows' cross products
   per channel pair. */
#include "ultra.h"
#include "actstat.h"
#include "gpu.h"
#include <cuda_runtime_api.h>

static unsigned nb(size_t n) { return (unsigned)((n + 255) / 256); }
__device__ __forceinline__ float e2m1v(unsigned n)
{
    const float g[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float x = g[n & 7u];
    return n & 8u ? -x : x;
}
/* rows n of the sample: X[i][C] and live[i]; moments: count, sum x^2, positives, channel sums (atomics) */
__global__ void act_dec_k(const uint8_t *__restrict__ q, int C, size_t V, size_t stride, size_t n, float *__restrict__ X, uint8_t *__restrict__ live,
                          double *__restrict__ acc)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t v = i * stride;
    const int B = C / 32;
    int any = 0;
    double ss = 0, pos = 0;
    for (int b = 0; b < B; b++) {
        const size_t r = (size_t)b * V + v;
        const uint4 w = *(const uint4 *)(q + r * 16);
        const unsigned s = q[(size_t)B * V * 16 + r];
        const unsigned u[4] = {w.x, w.y, w.z, w.w};
        const float sc = s == 0xFFu ? __int_as_float(0x7fc00000) : __uint_as_float(s << 23);
        any |= (w.x | w.y | w.z | w.w) != 0;
        for (int k = 0; k < 4; k++)
            for (int j = 0; j < 8; j++) {
                const float x = e2m1v(u[k] >> (4 * j)) * sc;
                X[i * C + 32 * b + 8 * k + j] = x;
            }
    }
    live[i] = (uint8_t)any;
    if (!any) return;
    for (int c = 0; c < C; c++) { const float x = X[i * C + c]; ss += (double)x * x, pos += x > 0; atomicAdd(acc + 3 + c, (double)x); }
    atomicAdd(acc, 1.0), atomicAdd(acc + 1, ss), atomicAdd(acc + 2, pos);
}
/* cross sums: thread per pair (a, b), b >= a, over the live rows */
__global__ void act_gram_k(const float *__restrict__ X, const uint8_t *__restrict__ live, int C, size_t n, double *__restrict__ G)
{
    const int a = blockIdx.y, b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= C || b < a) return;
    double s = 0;
    float t = 0;
    for (size_t i = 0; i < n; i++) {
        if (!live[i]) continue;
        t += X[i * C + a] * X[i * C + b];
        if ((i & 1023) == 1023) s += t, t = 0;
    }
    G[(size_t)a * C + b] += s + t;
}
ULTRA_C void act_mx(const uint8_t *q, int C, size_t V, size_t stride, double *dacc)
{
    if (stride < 1) stride = 1;
    const size_t cap = (size_t)1 << 23;   /* scratch rows at most 2^23 values (32 MB): a wider tensor is sampled more sparsely */
    if ((V + stride - 1) / stride * (size_t)C > cap) stride = (V * (size_t)C + cap - 1) / cap;
    const size_t n = (V + stride - 1) / stride;
    if (!n || C % 32) return;
    float *X;
    uint8_t *live;
    GPU_CK(cudaMalloc((void **)&X, n * (size_t)C * 4));
    GPU_CK(cudaMalloc((void **)&live, n));
    act_dec_k<<<nb(n), 256>>>(q, C, V, stride, n, X, live, dacc);
    if (C <= ACT_GRAM_MAX) act_gram_k<<<dim3((unsigned)((C + 63) / 64), (unsigned)C), 64>>>(X, live, C, n, dacc + 3 + C);
    GPU_CK(cudaDeviceSynchronize());
    cudaFree(X), cudaFree(live);
}

/* ssl_watch.h's device part: the probe's features gathered at its sampled cells straight from a stored MX4 tensor (ref.h layout: code
   bytes [block][cell][16], then the scale bytes [block][cell]), so a 256^3 window's d_0 never has to exist as fp32 (2 GB) */
#include "ultra.h"
#include "mx.cuh"
#include <cuda_runtime_api.h>

/* thread per (point, 32-channel block, half of 16 channels): out[point][C] */
__global__ void sslw_gather_k(const uint8_t *__restrict__ q, size_t V, int nb, const int32_t *__restrict__ cell, int n, float *__restrict__ out)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int h = (int)(i & 1);
    const size_t pb = i >> 1, p = pb / (size_t)nb, b = pb % (size_t)nb;
    if (p >= (size_t)n) return;
    const size_t row = b * V + (size_t)cell[p];
    const uint2 w = *((const uint2 *)(q + row * 16) + h);
    const float sc = mx_scale(q[V * (size_t)nb * 16 + row]);
    float *o = out + p * (size_t)nb * 32 + b * 32 + 16 * h;
#pragma unroll
    for (int j = 0; j < 16; j += 2) {
        float lo, hi;
        e2m1_dec2((j < 8 ? w.x : w.y) >> (4 * (j & 7)), lo, hi);
        o[j] = lo * sc, o[j + 1] = hi * sc;
    }
}
ULTRA_C void sslw_gather(const uint8_t *q, int C, size_t V, const int32_t *cell, int n, float *out)
{
    const size_t t = (size_t)n * (size_t)(C / 32) * 2;
    if (t) sslw_gather_k<<<(unsigned)((t + 255) / 256), 256>>>(q, V, C / 32, cell, n, out);
}

/* intro.h's device statistics of an MX4 tensor. One thread per block row (32 values: 16 bytes of e2m1 nibbles, a scale byte). */
#include "ultra.h"
#include "intro.h"
#include <cuda_runtime_api.h>

__global__ void mxstat_k(const uint8_t *__restrict__ q, size_t rows, double *__restrict__ acc)
{
    const size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    double a[6] = {0, 0, 0, 0, 0, 0};
    if (r < rows) {
        const uint4 w = *(const uint4 *)(q + r * 16);
        const unsigned s = q[rows * 16 + r];
        const unsigned u[4] = {w.x, w.y, w.z, w.w};
        a[0] = 1;
        if (s == 0xFFu) a[5] = 1;
        else if (!(w.x | w.y | w.z | w.w)) a[1] = 1;
        else {
            const float g[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
            const float sc = exp2f((float)((int)s - 127));
            float ss = 0;
            int z = 0, t = 0;
            for (int k = 0; k < 4; k++)
                for (int j = 0; j < 8; j++) {
                    const unsigned m = u[k] >> (4 * j) & 7u;
                    z += m == 0, t += m == 7;
                    const float x = g[m] * sc;
                    ss += x * x;
                }
            a[2] = z, a[3] = t, a[4] = ss;
        }
    }
    for (int k = 0; k < 6; k++) {
        double v = a[k];
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (!(threadIdx.x & 31) && v != 0) atomicAdd(acc + k, v);
    }
}

ULTRA_C void intro_mxstat(const uint8_t *q, int C, size_t V, double *acc)
{
    const size_t rows = (size_t)(C / 32) * V;
    if (!rows) return;
    mxstat_k<<<(unsigned)((rows + 255) / 256), 256>>>(q, rows, acc);
}

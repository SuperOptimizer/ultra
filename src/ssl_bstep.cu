/* ssl_bstep.cu: the backbone's relative update per conv on the device (ssl_train.c: the heads' step is r x their RMS, r the backbone's median
   ||dW|| / ||W||, ssl_head.h ssl_rel). Two fp32 copies of the masters, before and after the step, reduced per weight segment. */
#include "ultra.h"
#include "gpu.h"
#include <cuda_runtime_api.h>

__device__ __forceinline__ double rtot(double v, double *sh)   /* the block's sum (blocks of 256), to thread 0 */
{
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (!(threadIdx.x & 31)) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    return sh[0] + sh[1] + sh[2] + sh[3] + sh[4] + sh[5] + sh[6] + sh[7];
}
__global__ void __launch_bounds__(256) srel_k(const float *__restrict__ a, const float *__restrict__ b, size_t n, double *__restrict__ acc)
{
    __shared__ double sh[16];
    double d = 0, w = 0;
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t)gridDim.x * 256) {
        const double x = (double)a[i], y = (double)b[i];
        d += (y - x) * (y - x), w += x * x;
    }
    const double td = rtot(d, sh);
    __syncthreads();
    const double tw = rtot(w, sh + 8);
    if (!threadIdx.x) { atomicAdd(acc, td); atomicAdd(acc + 1, tw); }
}
/* per segment k (offset off[k], length len[k], in elements of a and b; device pointers): out[k] = ||b - a|| / ||a||. acc: 2 nseg device
   doubles of scratch */
ULTRA_C void ssl_relseg(const float *a, const float *b, const size_t *off, const size_t *len, int nseg, double *acc, double *out)
{
    GPU_CK(cudaMemsetAsync(acc, 0, (size_t)2 * nseg * 8, 0));
    for (int k = 0; k < nseg; k++) {
        const size_t nb = (len[k] + 255) / 256;
        srel_k<<<(unsigned)(nb < 1024 ? nb : 1024), 256>>>(a + off[k], b + off[k], len[k], acc + 2 * k);
    }
    double *h = (double *)malloc((size_t)2 * nseg * 8);
    gpu_down(h, acc, (size_t)2 * nseg * 8);
    for (int k = 0; k < nseg; k++) out[k] = h[2 * k + 1] > 0 ? sqrt(h[2 * k] / h[2 * k + 1]) : 0;
    free(h);
}

/* The card's roofline for `ultra kbench` (kbench_test.c): fp4 MMA rate (mma.sync m16n8k64 kind::mxf4, the instruction of
   conv.cu and wgrad.cu, 8 independent chains a warp on register fragments) and DRAM bandwidth (copy, read). After gpucc-2's
   scratch mmapeak. */
#include "ultra.h"
#include "mx.cuh"
#include <cuda_runtime_api.h>
#include <stdio.h>

__global__ void kb_mma_k(float *out, int iters, unsigned seed, unsigned sa, unsigned sb)
{
    float c[8][4];
    unsigned a[4], b[2];
    for (int k = 0; k < 4; k++) a[k] = seed * (threadIdx.x + 1u) * (k + 3u);
    for (int k = 0; k < 2; k++) b[k] = seed ^ (threadIdx.x * 7u + k);
    for (int j = 0; j < 8; j++)
        for (int k = 0; k < 4; k++) c[j][k] = 0;
    for (int i = 0; i < iters; i++) {
#pragma unroll
        for (int j = 0; j < 8; j++) mma_f4<0, 0, 0, 0>(c[j], a, b, sa, sb);
    }
    float s = 0;
    for (int j = 0; j < 8; j++)
        for (int k = 0; k < 4; k++) s += c[j][k];
    if (__float_as_uint(s) == 0x12345678u) out[threadIdx.x] = s;   /* (keeps the products) */
}
/* the same with distinct operands per chain (8 A, 8 B fragments, per-chain scales): what a real kernel's MMAs read */
__global__ void kb_mma2_k(float *out, int iters, unsigned seed)
{
    float c[8][4];
    unsigned a[8][4], b[8][2], sa[8], sb[8];
    for (int j = 0; j < 8; j++) {
        for (int k = 0; k < 4; k++) a[j][k] = (seed + j) * 0x9e3779b1u * (threadIdx.x + 1u) * (k + 3u);
        for (int k = 0; k < 2; k++) b[j][k] = (seed ^ j) * 0x85ebca77u * (threadIdx.x * 7u + k + 1u);
        sa[j] = 0x7c7d7e7fu - ((seed & 1u) << j); sb[j] = 0x7f7e7d7cu - ((seed & 1u) << j);   /* (registers: ptxas takes no immediate scale) */
        for (int k = 0; k < 4; k++) c[j][k] = 0;
    }
    for (int i = 0; i < iters; i++) {
#pragma unroll
        for (int j = 0; j < 8; j++) mma_f4<0, 0, 0, 0>(c[j], a[j], b[j], sa[j], sb[j]);
    }
    float s = 0;
    for (int j = 0; j < 8; j++)
        for (int k = 0; k < 4; k++) s += c[j][k];
    if (__float_as_uint(s) == 0x12345678u) out[threadIdx.x] = s;
}
__global__ void kb_copy_k(const float4 *a, float4 *b, size_t n)
{
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) b[i] = a[i];
}
__global__ void kb_read_k(const float4 *a, float *out, size_t n)
{
    float s = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) s += a[i].x + a[i].y + a[i].z + a[i].w;
    if (__float_as_uint(s) == 0x12345678u) out[0] = s;
}
static double ev_ms(cudaEvent_t a, cudaEvent_t b)
{
    float ms;
    GPU_CK(cudaEventSynchronize(b));
    GPU_CK(cudaEventElapsedTime(&ms, a, b));
    return ms;
}
/* best of 5: MMA TMAC/s at 8 blocks of 256 a SM; DRAM GB/s of a 1 GiB copy (read + write) and read. buf: >= 2 GiB + 4 KiB of device memory */
ULTRA_C void kbench_peaks(void *buf, double *tmac, double *tmac2, double *copy, double *read)
{
    int dev, nsm;
    GPU_CK(cudaGetDevice(&dev));
    GPU_CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
    cudaEvent_t e0, e1;
    GPU_CK(cudaEventCreate(&e0));
    GPU_CK(cudaEventCreate(&e1));
    float *out = (float *)buf;
    const size_t bytes = (size_t)1 << 30, n = bytes / 16;
    float4 *a = (float4 *)((uint8_t *)buf + 4096), *b = (float4 *)((uint8_t *)buf + 4096 + bytes);
    const int blocks = nsm * 8, iters = 4096;
    kb_mma_k<<<blocks, 256>>>(out, 16, 1u, 0x7f7f7f7fu, 0x7f7f7f7fu);
    kb_copy_k<<<blocks, 256>>>(a, b, n);
    kb_read_k<<<blocks, 256>>>(a, out, n);
    kb_mma2_k<<<blocks, 256>>>(out, 16, 1u);
    double bm = 1e30, bm2 = 1e30, bc = 1e30, br = 1e30;
    for (int r = 0; r < 5; r++) {
        GPU_CK(cudaEventRecord(e0, 0));
        kb_mma_k<<<blocks, 256>>>(out, iters, (unsigned)r + 1u, 0x7f7f7f7fu, 0x7f7f7f7fu);
        GPU_CK(cudaEventRecord(e1, 0));
        double ms = ev_ms(e0, e1);
        bm = ms < bm ? ms : bm;
        GPU_CK(cudaEventRecord(e0, 0));
        kb_mma2_k<<<blocks, 256>>>(out, iters, (unsigned)r + 1u);
        GPU_CK(cudaEventRecord(e1, 0));
        ms = ev_ms(e0, e1);
        bm2 = ms < bm2 ? ms : bm2;
        GPU_CK(cudaEventRecord(e0, 0));
        kb_copy_k<<<blocks, 256>>>(a, b, n);
        GPU_CK(cudaEventRecord(e1, 0));
        ms = ev_ms(e0, e1);
        bc = ms < bc ? ms : bc;
        GPU_CK(cudaEventRecord(e0, 0));
        kb_read_k<<<blocks, 256>>>(a, out, n);
        GPU_CK(cudaEventRecord(e1, 0));
        ms = ev_ms(e0, e1);
        br = ms < br ? ms : br;
    }
    *tmac = (double)blocks * 8 * iters * 8 * 8192.0 / bm * 1e-9;
    *tmac2 = (double)blocks * 8 * iters * 8 * 8192.0 / bm2 * 1e-9;
    *copy = 2.0 * bytes / bc * 1e-6;
    *read = (double)bytes / br * 1e-6;
    GPU_CK(cudaEventDestroy(e0));
    GPU_CK(cudaEventDestroy(e1));
}
/* kb_mma2_k's rate against warps per SM scheduler (blocks of 128 threads: one warp per scheduler each) */
ULTRA_C void kbench_occ(void *buf)
{
    int dev, nsm;
    GPU_CK(cudaGetDevice(&dev));
    GPU_CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
    cudaEvent_t e0, e1;
    GPU_CK(cudaEventCreate(&e0));
    GPU_CK(cudaEventCreate(&e1));
    const int wps[] = {1, 2, 3, 4, 5, 6, 8, 16};
    for (int k = 0; k < 8; k++) {
        const int blocks = nsm * wps[k], iters = 2048;
        kb_mma2_k<<<blocks, 128>>>((float *)buf, 16, 1u);
        double bm = 1e30;
        for (int r = 0; r < 3; r++) {
            GPU_CK(cudaEventRecord(e0, 0));
            kb_mma2_k<<<blocks, 128>>>((float *)buf, iters, (unsigned)r + 1u);
            GPU_CK(cudaEventRecord(e1, 0));
            const double ms = ev_ms(e0, e1);
            bm = ms < bm ? ms : bm;
        }
        printf("kbench occ: %2d warps per scheduler (8 MMA chains each, distinct operands): %.1f TMAC/s\n", wps[k], (double)blocks * 4 * iters * 8 * 8192.0 / bm * 1e-9);
    }
    GPU_CK(cudaEventDestroy(e0));
    GPU_CK(cudaEventDestroy(e1));
}

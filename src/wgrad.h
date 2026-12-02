#pragma once
/* Weight gradient of one conv (NETSPEC 3): G[t][ci][co] = sum_v gy[co][v] u[ci][v + off_t], u = relu(x) (x for e0a), with gy SR and
   u RN per (channel, 32 x-consecutive voxels of an output row), as ref.c; gb[co] = sum_v gy[co][v] (the stored gy). Any multiples
   of 32 channels. Device pointers, asynchronous. G: fp32 accumulation in the MMA, one partial per GEMM block summed in block
   order, no atomics: deterministic for a given SM count, equal to ref.c's G whenever the fp32 sums are exact (the e2m1 products
   are), else within fp32 summation error. gb: fp32 per 64 x, then double in a fixed order (fp32 summation error of a segment against ref.c). */
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* The window is done in wgrad_slabs slabs of output planes, s = 0 .. in order, each a wgrad_prep then a wgrad_mm: the workspace
   holds the operands of one slab only */
int wgrad_slabs(int ci, int co, const int n[3]);
size_t wgrad_ws(int ci, int co, const int n[3]);   /* workspace bytes */
/* pre-pass of slab s into ws: gy MX4 [co], x MX4 [ci], or in two tensors (a concat never built): x the first xh channels, x1 the
   rest (xh = 0: all in x); seed: SR seed of the gy operand */
/* wm (or nullptr): the skip mask of grid n as wgrad_mask wrote it (gy and x are zero at masked voxels, NETSPEC 5): segments that
   are all masked are not decoded and K-steps whose gy is all masked are not multiplied */
size_t wgrad_maskbytes(const int n[3]);
void wgrad_mask(const uint8_t *mk, const int n[3], void *wm);   /* mk: a byte per voxel of n, non-zero = masked */
void wgrad_prep(const uint8_t *gy, int co, const uint8_t *x, const uint8_t *x1, int xh, int ci, int relu, const int n[3], uint32_t seed,
                void *ws, int s, const void *wm);
/* GEMM and reductions of slab s from ws, summed into (s = 0: stored to) G fp32 [27][ci][co], gb double [co] */
void wgrad_mm(int co, int ci, const int n[3], void *ws, float *G, double *gb, int s, const void *wm);
#ifdef __cplusplus
}
#endif

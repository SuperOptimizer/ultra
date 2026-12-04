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
/* Training slabs (gl, nullptr = none): the window n is planes z0 .. z0 + n[0] - 1 of a larger one of Dg planes (the gy operand's SR
   keys are the larger window's; Dg = 0: n[0], z0 unused); only output planes zlo .. zhi - 1 of n count (zhi = 0: n[0]); they read
   x planes zlo - 1 .. zhi, so the window holds a plane of halo either side where the larger one does; acc: the first chunk adds
   into G and gb (a later training slab of the same conv) */
/* s2wl: stride-2 e_la (spec_var 2, gpack.h GPK_S2): the fold's width in 32-channel blocks; the taps dead for an input block's
   sub-voxel phase are not multiplied (G is 0 there; gpack_grad ignores them). 0: dense */
typedef struct { int z0, Dg, zlo, zhi, acc, s2wl; } wgrad_glob;
/* The window (its planes zlo .. zhi - 1) is done in wgrad_slabs chunks of output planes, s = 0 .. in order, each a wgrad_prep then
   a wgrad_mm: the workspace holds the operands of one chunk only */
int wgrad_slabs(int ci, int co, const int n[3]);
int wgrad_slabs_g(int ci, int co, const int n[3], const wgrad_glob *gl);
size_t wgrad_ws(int ci, int co, const int n[3]);   /* workspace bytes */
size_t wgrad_ws_g(int ci, int co, const int n[3], const wgrad_glob *gl);
/* pre-pass of slab s into ws: gy MX4 [co], x MX4 [ci], or in two tensors (a concat never built): x the first xh channels, x1 the
   rest (xh = 0: all in x); seed: SR seed of the gy operand */
/* wm (or nullptr): the skip mask of grid n as wgrad_mask wrote it (gy and x are zero at masked voxels, NETSPEC 5): segments that
   are all masked are not decoded and K-steps whose gy is all masked are not multiplied */
size_t wgrad_maskbytes(const int n[3]);
void wgrad_mask(const uint8_t *mk, const int n[3], void *wm);   /* mk: a byte per voxel of n, non-zero = masked */
void wgrad_prep(const uint8_t *gy, int co, const uint8_t *x, const uint8_t *x1, int xh, int ci, int relu, const int n[3], uint32_t seed,
                void *ws, int s, const void *wm);
void wgrad_prep_g(const uint8_t *gy, int co, const uint8_t *x, const uint8_t *x1, int xh, int ci, int relu, const int n[3], uint32_t seed,
                  void *ws, int s, const void *wm, const wgrad_glob *gl);
/* GEMM and reductions of slab s from ws, summed into (s = 0: stored to) G fp32 [27][ci][co], gb double [co] */
void wgrad_mm(int co, int ci, const int n[3], void *ws, float *G, double *gb, int s, const void *wm);
void wgrad_mm_g(int co, int ci, const int n[3], void *ws, float *G, double *gb, int s, const void *wm, const wgrad_glob *gl);
#ifdef __cplusplus
}
#endif

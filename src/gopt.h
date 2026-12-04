#pragma once
/* The optimiser of opt.h on the device (gopt.cu): the same three kinds, the same state and the same checkpoint bytes, opt.c being the
   reference. Parameters, gradient and EMA are device arrays [n] of the caller; the optimiser's state (momentum, Adam's second moment,
   NorMuon's row EMAs, DoG's origin, the probe) and its scratch are one cudaMalloc of the device current at gopt_open, outside the
   arena of gpu.h. Agreement with opt.c is to tolerance, not to the bit (NETSPEC 3): fp32 sums in the tensor order of the kernels,
   atomics, the device's fast math. */
#include "opt.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct gopt gopt;
gopt  *gopt_open(int kind, const opt_seg *seg, int nseg, size_t n);
void   gopt_lr(gopt *, double lr);
void   gopt_map(gopt *, int map);   /* opt_map's (OM_*); OM_ORC adds a device buffer of its own (gopt_bytes counts it; orc dc_gain 1 only) */
/* one step; g is overwritten (it becomes the update per unit step size). 0: a non-finite gradient, nothing changed. Kind 2 returns
   after its scalars came back (synchronous); kinds 0 and 1 leave the last kernels queued */
int    gopt_step(gopt *, float *p, float *g, float *ema);
void   gopt_close(gopt *);
size_t gopt_bytes(int kind, int map, const opt_seg *seg, int nseg, size_t n);   /* device bytes of gopt_open and gopt_map (OM_*) */
size_t gopt_state(const gopt *, void *buf);            /* opt_state's bytes (downloads the state) */
void   gopt_restore(gopt *, const void *buf, size_t n);
/* kind 2 after the last step: DoG's eta / eta0, the online kappa, autocool's factor (else 1, 1, 1); returns the steps taken */
long   gopt_ctl(const gopt *, double *eta, double *kappa, double *cool);
/* gopt.cu's tensor-core product for other device code: C (M x N) = al L R + be D (D nullptr: none), L M x K row-major, R K x N, or
   with tr N x K (C = L R^T). M, N, K multiples of 16 up to 65535, arrays 16-byte aligned; fp16 operands, fp32 accumulation */
void   gopt_mm(const float *L, const float *R, const float *D, float *C, int M, int N, int K, int tr, float al, float be);
/* y = a y + b x over n floats (device arrays, asynchronous): gradient accumulation and the teacher's EMA (net_gpu.h) */
void   gopt_axpby(float *y, const float *x, size_t n, float a, float b);
#ifdef __cplusplus
}
#endif

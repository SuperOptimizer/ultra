#pragma once
/* wpack.c on the device (gpack.cu): the masters P (ref.h's flat layout, a device array) -> a conv's standardised weights RN-packed
   into conv.h's two layouts and its bias; and back: its G[t][ci][co], gb[co] of wgrad.h through the standardisation into the flat
   fp32 gradient g. Per row the statistics are double (as ws.c), each value rounded to fp32 once: the packed bytes are wpack.c's but
   for a sum in another order. Device pointers, asynchronous. */
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* conv: offsets into P of W [co][ci][27], its gains and biases [rows]; s: the offset of the residual scale folded into it, or -1;
   k = gain / sqrt(27 ci) (ws.h) */
/* vm: spec-variant weight masks (GPK_*; 0 = NETSPEC), wl: the fold / unfold width they use (ci / 8 for GPK_S2, co / 8 for GPK_TIE) */
enum { GPK_C = 1, GPK_TIE = 2, GPK_S2 = 4, GPK_O16 = 8, GPK_I16 = 16 };
typedef struct { int ci, co, rows; size_t w, g, b; long s; double k; int vm, wl; } gpack_cv;
/* st [3 co] doubles: per row its mean, 1 / std and a (ws.h), kept for gpack_grad of the same P; wb nullptr: forward weights only */
void gpack_fwd(const gpack_cv *, const float *P, double *st, uint8_t *w, uint8_t *wb, float *bias);
/* g: the conv's weights (rows >= rows zero), gains and biases set; its ds added to g[s] (zero it before the convs of a step) */
void gpack_grad(const gpack_cv *, const float *P, const double *st, const float *G, const double *gb, float *g);
#ifdef __cplusplus
}
#endif

#pragma once
/* Host side of the conv weights of the GPU net, bit for bit as ref.c: the fp32 master parameters P (ref.h's flat layout) ->
   per conv the standardised weights (ws.h, s folded into the second conv of a residual block) RN-packed into the device
   layouts of conv.h (forward, and flipped / transposed for backward-data), and the biases; and back: a conv's G[t][ci][co]
   and gb[co] from wgrad.h through the standardisation into the parameter gradient. Threads: r->threads (pthreads). */
#include "ref.h"

/* conv i's packed weights at byte offset wpack_woff(r, i) of w and of wb (forward and backward-data take the same bytes),
   its bias (co values, rows >= rows zero) at wpack_boff(r, i) of bias; i = REF_NCONV: the totals */
size_t wpack_woff(const ref *r, int i);
size_t wpack_boff(const ref *r, int i);
/* every conv at parameters P; wb nullptr: forward weights only */
void wpack(const ref *r, const float *P, uint8_t *w, uint8_t *wb, float *bias);
/* conv i's dL/dW', dL/db' -> g[np] (double): its weights, gains and biases (rows < rows), and for r_kb the scale s_k (set,
   not added; other entries untouched) */
void wpack_grad(const ref *r, const float *P, int i, const float *G, const double *gb, double *g);

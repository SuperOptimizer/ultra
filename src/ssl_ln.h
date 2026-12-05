#pragma once
/* cfg ssl_headnorm (ssl-audit, 2026-12-04): what the self-distillation heads read, in DINOv2's form. DINOv2's heads and KoLeo read the
   backbone's LayerNorm'd tokens (x_norm_clstoken, x_norm_patchtokens); ultra's heads read the stored pre-activation taps (ssl_head.h),
   which no reader of the backbone sees (every conv reads relu of them), and whose pooled-token gradient is the same vector in every cell
   of a crop. With ssl_headnorm each tap cell is replaced, for the heads only, by
       y = relu(x),  u = (y - mean_c y) / sqrt(var_c y + eps),  eps = SSL_LN_EPS x (the cell's mean square of y)  (0 for an all-zero cell)
   over its C channels (no parameters), and the heads' gradient is carried back through it: dL/dx = relu'(x) (dL/du - mean(dL/du) -
   u mean(u dL/du)) / sqrt(var + eps). The Jacobian removes, per cell, the part of the gradient along the cell's own centred feature and
   along the channel mean, and divides by the cell's scale: growing a cell's features along themselves earns no gradient, and the RMS-1
   balancer's gradient shrinks at the backbone as the features grow. The global token is then the mean of the normalised cells.
   eps: relative (scale-free), only so that a cell with one live channel stays finite. */
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
#define SSL_LN_EPS 1e-6
/* host reference: x [V][C] -> u [V][C] (u may be x) */
void ssl_ln_host(const float *x, float *u, size_t V, int C);
/* host reference: g [V][C] = dL/du in, dL/dx out; x the stored tap the forward read */
void ssl_ln_bwd_host(const float *x, float *g, size_t V, int C);
/* the same on device pointers (the caller's current device), one thread per cell */
void ssl_ln_dev(const float *x, float *u, size_t V, int C);
void ssl_ln_bwd_dev(const float *x, float *g, size_t V, int C);
#ifdef __cplusplus
}
#endif

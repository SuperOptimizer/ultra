#pragma once
/* KoLeo on the backbone's pooled global token (cfg ssl_headnorm; DINOv2 applies KoLeo to the backbone's normalised CLS token,
   x_norm_clstoken, before the head; ssl_head's KoLeo acts on the head's unit output z, where the head MLP absorbs the spreading).
   A token x [C] (the mean of a crop's LN(relu(m)) cells, ssl_ln.h) enters as u = c / |c|, c = x - mean_k x_k (LayerNorm, then the
   unit length KoLeo needs). Loss of a scored token (a global crop with cells): -log max(d, SSL_KOLEO_FLOOR), d the distance of u to its
   nearest neighbour among the call's tokens of other places and a queue of earlier steps' u (detached), as ssl_head's KoLeo. Host. */
#include "ssl_head.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct sslk sslk;
sslk *sslk_open(int C, int queue);
void sslk_close(sslk *);
/* x [nt][C] the pooled tokens of one call, cnt their pooled cells (0: none, not scored, not a neighbour), tok their flags (koleo, place).
   Returns the sum of the scored tokens' losses (unweighted) and their count in *nsc; dx [nt][C] = w x dLoss/dx (overwritten) */
double sslk_call(sslk *, const double *x, const int *cnt, const ssl_tok *tok, int nt, double w, double *dx, int *nsc);
void sslk_post(sslk *);   /* the call's scored u into the FIFO queue (after the step) */
int sslk_queue(const sslk *, const float **q);   /* the queue's rows [n][C] (monitors) */
#ifdef __cplusplus
}
#endif

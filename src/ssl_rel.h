#pragma once
/* Relative position between two crops (docs/SSL.md "Relative position (B)"): from the global tokens of two crops of one arena, a small
   head predicts (i) their 3-D offset and (ii) how many sheets the straight segment between their centres crosses. Approved 2026-12-02;
   off in real runs until the DINO collapse is fixed.

   Tokens: x_A, x_B = the mean of the bottleneck tap (level 5, cg channels, the stored pre-activation values, as ssl_head's global token)
   over the non-masked cells of each crop's INTERIOR box. The caller shrinks each crop's box by the measured interior margin, so that no
   pooled cell sees the arena's zero padding (ssl-d's edge probe reads position within a crop at AUC 0.878 from padding alone); the
   two crops of a pair lie in one arena (one forward: shared context, both interior) and their placement in the arena is drawn
   independently of their offset.
   Head (host, fp32 masters, both paths): h1 = gelu(W1 [x_A, x_B] + b1), h2 = gelu(W2 h1 + b2), y = W3 h2 + b3, y = (dz, dy, dx, s):
   d the offset of B's interior centre from A's in units of the interior box side (cells), s = log2(1 + sheets crossed).
   Loss per term t (offset: the 3 components together; crossings): sum over pairs |y - c|^2 / (n_t var_t), var_t the bias-corrected
   EMA (0.99, as sgeo) of the term's target variance per component: each term reads 1 - R^2, a head that predicts the mean scores 1.
   A pair without a crossing count (s < 0: the segment leaves the data) scores the offset only.
   Gradient: dL/dx is spread evenly over each pool's cells and ADDED to gtap5 (call after ssl_student_global, which overwrites it),
   scaled by the balancer's slot SSL_REL. */
#include "ssl_head.h"
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

enum { SREL_NT = 2, SREL_OUT = 4 };   /* terms: offset, crossings; head outputs dz dy dx s */

typedef struct {
    int a[6], b[6];    /* interior boxes on the level-5 grid: origin z y x, size z y x (as ssl_tok.box) */
    float d[3];        /* target offset (centre of b - centre of a) / side, z y x */
    float s;           /* target log2(1 + sheets crossed); < 0: none */
} srel_pair;

typedef struct { int cg, hid; float lr; } srel_cfg;   /* tap width 192; hidden width; Adam step size (as ssl_cfg.lr) */
srel_cfg srel_defaults(void);                          /* cg 192, hid 256, lr 1e-3 */

typedef struct srel srel;
srel  *srel_open(const srel_cfg *, int gpu, uint64_t seed);   /* gpu: taps and masks are device pointers of that GPU */
void   srel_close(srel *);
/* one arena's pairs: returns the loss (sum of the two terms); gtap5 [V5][cg] += the balanced gradient (s: the balancer, nullptr: none);
   the head's gradient accumulates until srel_apply. out (optional): the terms' losses [SREL_NT] */
/* (srel_loss and srel_eval return NAN, with a message, for a pair box outside the level-5 grid) */
double srel_loss(srel *, ssl *s, const float *tap5, const uint8_t *mk5, const int n5[3], const srel_pair *p, int np, float *gtap5, double *out);
int    srel_apply(srel *);                                    /* Adam step of the head; 0: a non-finite gradient (nothing changed) */
/* the controls of docs/SSL.md (B): the loss of the pairs with each pair's B token replaced by another pair's (shuffle 1), or with the
   current head on the given tokens (shuffle 0); no gradient, no state change */
double srel_eval(srel *, const float *tap5, const uint8_t *mk5, const int n5[3], const srel_pair *p, int np, int shuffle, double *out);

/* sheets crossed on the segment from a to b (voxel coordinates z y x of the window): sign changes of the row-29 target sdf [V] sampled
   every half voxel (nearest voxel), divided by 2 and rounded; -1 when a sample has no data (D zero). Host arrays */
int    srel_crossings(const float *sdf, const uint8_t *D, const int n[3], const double a[3], const double b[3]);

void   srel_save(const srel *, ckpt *);
int    srel_load(srel *, const ckpt *);   /* 1 loaded (weights, EMA, optimiser, variances); 0 the checkpoint has no srel tensors (nothing changes); -1 another configuration (a message) */
#ifdef __cplusplus
}
#endif

#pragma once
/* Pretraining-health terms of the self-distillation step (ssl-a-2, 2026-12-04; docs/SSL.md 6), both off by default:
   - cfg vic 1: a variance / correlation term on the backbone taps the heads read (the bottleneck d_5 and d_3; ssl_aux_vic). The
     DINO-family runs grew the backbone's activation RMS 5-15x while its effective rank collapsed (actcmp): the heads' losses are nearly
     scale-invariant (MLP then y / |y|) and the balancer feeds an RMS-1 gradient whatever the scale, so nothing held the scale, and
     the rank fell. Per level: L = mean_c (ln(s_c / gamma))^2 + mean_{a != b} r_ab^2 over the arena's live cells (s_c a channel's
     standard deviation, r the channels' correlation), gamma the level's mean channel std when the run first computed it (measured,
     kept in the checkpoint): the scale is held where the run started and the channels are decorrelated. Its gradient enters the tap
     with RMS 1 like every other loss (its own balancer EMA).
   - cfg mgm_d1 1: masked grey modelling from d_1 instead of the head's grey rows at d_0 (ssl_aux_mgm1): a 1x1 head on relu(d_1)
     (64 channels) predicts the 16 grey bins of each of the cell's 8 voxels (128 logits), the same targets, mask and per-arena weight
     as ssl_mgm. The student forward then stops at d_1: d_0a, d_0b and the head are not trained by pretraining at all (MGM at d_0 had
     left ~95% of d_0a's ReLUs off in every DINO-family checkpoint, the gate the fine-tune's gradient passes). */
#include <stddef.h>
#include <stdint.h>
#include "ckpt.h"
#ifdef __cplusplus
extern "C" {
#endif
/* ---- vic (host: the taps are downloaded; at most VIC_CELLS live cells per call, drawn evenly) ---- */
enum { VIC_CELLS = 4096 };
/* x [n][C] the rows of live cells; *gamma: the anchor (<= 0: set here to this call's mean channel std); g [n][C] = dL/dx. Returns L */
double ssl_aux_vic(const float *x, int n, int C, double *gamma, float *g);

/* ---- mgm_d1 ---- */
enum { MGM1_C = 64, MGM1_OUT = 8 * 16 };
typedef struct ssl_mgm1 ssl_mgm1;
ssl_mgm1 *ssl_mgm1_open(int gpu, uint64_t seed);   /* W [128][64] He-normal on the 64 inputs, b 0; Adam state 0 */
void ssl_mgm1_close(ssl_mgm1 *);
/* one arena: tap1 [V1][64] (the stored pre-activation d_1; device pointer on the GPU), target and mask on the level-0 grid n (as
   ssl_mgm's: target 0 = no data; mask non-zero = SSL-masked), w the arena's share of the step's scored voxels. Adds w x the mean CE
   over the arena's scored voxels to the step's loss (returned) and w x its gradient to the head's; g1 [V1][64] = dL/dtap1, before the
   balancer (ssl_mgm1_scale gives the scale to apply) */
double ssl_mgm1_arena(ssl_mgm1 *, const float *tap1, const uint8_t *target, const uint8_t *mask, const int n[3], double w, float *g1);
/* the balancer of the d_1 gradient: g1 (n values, same memory as ssl_mgm1_arena's) scaled to the step's RMS-1 share (EMA 0.99 of the
   mean square, bias-corrected: ssl_head's rule) */
void ssl_mgm1_balance(ssl_mgm1 *, float *g1, size_t n);
void ssl_mgm1_step(ssl_mgm1 *, double lr);       /* Adam on the summed head gradient (then zeroed) */
void ssl_mgm1_save(const ssl_mgm1 *, ckpt *);    /* "mgm1" */
int  ssl_mgm1_load(ssl_mgm1 *, const ckpt *);    /* 0 when found */
/* host reference of one arena's loss and gradients (the tests): W [128][64], b [128], dW, db accumulated, g1 overwritten */
double ssl_mgm1_ref(const float *W, const float *b, const float *tap1, const uint8_t *target, const uint8_t *mask, const int n[3], double w,
                    float *dW, float *db, float *g1);
#ifdef __cplusplus
}
#endif

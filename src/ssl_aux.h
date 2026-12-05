#pragma once
/* Pretraining-health terms of the self-distillation step (ssl-a-2, 2026-12-04; docs/SSL.md 6), both off by default:
   - cfg vic 1: a variance / correlation term on the backbone taps the heads read (the bottleneck d_5 and d_3; ssl_aux_vic). The
     DINO-family runs grew the backbone's activation RMS 5-15x while its effective rank collapsed (actcmp): the heads' losses are nearly
     scale-invariant (MLP then y / |y|) and the balancer feeds an RMS-1 gradient whatever the scale, so nothing held the scale, and
     the rank fell. Per level, over an arena's live cells: L = mean_c (ln(s_c / sig_c))^2 + mean_c ((m_c - mu0_c) / sig_c)^2 + mean_{a != b} r_ab^2,
     s_c and m_c a channel's standard deviation and mean, r the channels' correlation. The anchors sig_c, mu0_c are each channel's own,
     averaged over the level's first VIC_WARM calls (crops: no gradient during them; kept in the checkpoint). The std term holds the
     spread, the mean term the offset in units of the anchored spread (a channel drifting negative, its ReLU dying, is not free:
     ssl-audit F6; an RMS anchor sqrt(m^2 + s^2) would let m flip sign at no cost), the third decorrelates. Its gradient enters the tap with RMS 1 like every other loss (its own balancer EMA) times ssl_vic_weight: 1 while L is
     at or above L0 (its mean over the next VIC_WARM calls), sqrt(L / L0) below, so a satisfied term does not inject a full-size gradient.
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
enum { VIC_CELLS = 4096, VIC_WARM = 16 };
typedef struct { int C, k; double L0, *sig, *mu0; } ssl_vic;   /* one level: k calls seen (anchors set at VIC_WARM, L0 at 2 VIC_WARM) */
ssl_vic *ssl_vic_open(int C);
void ssl_vic_close(ssl_vic *);
int ssl_vic_ready(const ssl_vic *);                 /* the anchors are set */
double ssl_vic_weight(const ssl_vic *, double L);   /* the factor on the balanced gradient of a call whose loss was L */
size_t ssl_vic_nsave(int C);                        /* floats of a level's checkpoint state */
void ssl_vic_save(const ssl_vic *, float *f);
void ssl_vic_load(ssl_vic *, const float *f);
/* x [n][C] the rows of live cells; g [n][C] = dL/dx. Returns L; 0 and g = 0 while the anchors are measured */
double ssl_aux_vic(const float *x, int n, ssl_vic *, float *g);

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
/* the balancer of the d_1 gradient: g1 (n values, same memory as ssl_mgm1_arena's) scaled in place. With the heads s, by their MGM slot
   (ssl_balance(s, SSL_MGM): the run's balancer, its fade cap and step-shared scale, read by ssl_monitor as grad.raw / scale / after.mgm);
   without (nullptr: tests of the head alone), by the head's own EMA 0.99 of the mean square (bias-corrected). Returns the scale applied
   (1 when g1 is zero or non-finite: untouched) and g1's mean square before it in *ms (may be nullptr) */
typedef struct ssl ssl;
float ssl_mgm1_balance(ssl_mgm1 *, ssl *s, float *g1, size_t n, double *ms);
void ssl_mgm1_step(ssl_mgm1 *, double lr);       /* Adam on the summed head gradient (then zeroed) */
void ssl_mgm1_save(const ssl_mgm1 *, ckpt *);    /* "mgm1" */
int  ssl_mgm1_load(ssl_mgm1 *, const ckpt *);    /* 0 when found */
/* host reference of one arena's loss and gradients (the tests): W [128][64], b [128], dW, db accumulated, g1 overwritten */
double ssl_mgm1_ref(const float *W, const float *b, const float *tap1, const uint8_t *target, const uint8_t *mask, const int n[3], double w,
                    float *dW, float *db, float *g1);
#ifdef __cplusplus
}
#endif

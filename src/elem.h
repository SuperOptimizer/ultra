#pragma once
/* Element-wise kernels (device pointers), bit for bit with ref.c's primitives. MX4 layout: see mx.cuh. A tensor is named by
   (pointer, channel count C, grid); "block b" is its channels 32 b .. 32 b + 31. Copies move whole blocks (16 bytes + scale). */
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* x = expand(ct): 32 channels of the thermometer code (NETSPEC 2), scale byte 127 */
void expand(const uint8_t *ct, size_t V, uint8_t *x);
/* fold (NETSPEC 2): C channels of the fine f (Cf channels on grid n, from block fb) -> 8 C channels of the coarse c (Cc channels on
   n / 2, from block cb; sub-voxel s = (z&1) 4 + (y&1) 2 + (x&1) at channel s C + k). unfold: the inverse copy */
void fold(const uint8_t *f, int Cf, int fb, int C, const int n[3], uint8_t *c, int Cc, int cb);
void unfold(const uint8_t *c, int Cc, int cb, int C, const int n[3], uint8_t *f, int Cf, int fb);
/* C channels of s (Cs channels, from block sb) -> d (Cd channels, from block db), same V */
void mxcopy(const uint8_t *s, int Cs, int sb, uint8_t *d, int Cd, int db, int C, size_t V);
void concat(const uint8_t *a, const uint8_t *b, int C, size_t V, uint8_t *y);     /* y = [a | b], C channels each */
void split(const uint8_t *y, int C, size_t V, uint8_t *a, uint8_t *b);
/* y = round(a + b) (fp32 sum of the decoded values), C channels; seed 0 RN, else exact SR keyed (blk V + v) 4 + word */
void add(const uint8_t *a, const uint8_t *b, int C, size_t V, uint32_t seed, uint8_t *y);
enum { NK = 3 };   /* classes of the ink task (NETSPEC 4) */
/* class-set softmax loss (NETSPEC 4) of fp32 logits [NK][V]: returns the loss (double per voxel as ref.c; per 256 voxels
   a double partial in a fixed tree order, the partials summed in order on the host); g = dL/dlogits, MX4 32 channels (rows >= NK
   zero), exact SR with seed, key v 4 + word */
double setloss(const float *logit, const uint8_t *set, const uint8_t *weight, size_t V, uint32_t seed, uint8_t *g);
/* prob [NK][V] = round(255 p_k) of the softmax of the logits (double, C round) */
void probs(const float *logit, size_t V, uint8_t *prob);
#ifdef __cplusplus
}
#endif

#pragma once
/* Element-wise kernels (device pointers), bit for bit with ref.c's primitives. MX4 layout: see mx.cuh. A tensor is named by
   (pointer, channel count C, grid); "block b" is its channels 32 b .. 32 b + 31. Copies move whole blocks (16 bytes + scale). */
#include <stddef.h>
#include <stdint.h>
#include "tiles.h"
#ifdef __cplusplus
extern "C" {
#endif
/* x = expand(ct): 32 channels of the thermometer code (NETSPEC 2), scale byte 127; a zero block where ct == 0 (mask, NETSPEC 5) */
void expand(const uint8_t *ct, size_t V, uint8_t *x);
/* fold (NETSPEC 2): C channels of the fine f (Cf channels on grid n, from block fb) -> 8 C channels of the coarse c (Cc channels on
   n / 2, from block cb; sub-voxel s = (z&1) 4 + (y&1) 2 + (x&1) at channel s C + k). unfold: the inverse copy */
void fold(const uint8_t *f, int Cf, int fb, int C, const int n[3], uint8_t *c, int Cc, int cb);
void unfold(const uint8_t *c, int Cc, int cb, int C, const int n[3], uint8_t *f, int Cf, int fb);
/* unfold with zero blocks at the fine voxels masked in mk (one byte per voxel of n, non-zero = masked) */
void unfold_m(const uint8_t *c, int Cc, int cb, int C, const int n[3], uint8_t *f, int Cf, int fb, const uint8_t *mk);
/* the skip mask of window n from ct (NETSPEC 5): m[l], one byte per cell of level l, non-zero = masked */
void masks(const uint8_t *ct, const int n[3], uint8_t *const m[6]);
/* fl[t] = 1: every cell of tile t (grid n) is masked in m; 2: some are; 0: none. cnt[0], cnt[1] (device, zeroed by the caller): the
   tiles of each kind are added */
void mask_tiles(const tile *tl, size_t nt, const uint8_t *m, const int n[3], uint8_t *fl, unsigned *cnt);
/* after a conv with tskip: the masked voxels of the tiles that have some (fl = 2) set to zero blocks in the Ck channels from block
   cb of the MX4 tensor y (C channels on grid n); mzero_f: the same for the head's fp16 logit planes y[K][V] (lg16.h) */
void mzero_mx(uint8_t *y, int C, int cb, int Ck, const uint8_t *m, const tile *tl, size_t nt, const uint8_t *fl, const int n[3]);
void mzero_f(uint16_t *y, int K, const uint8_t *m, const tile *tl, size_t nt, const uint8_t *fl, const int n[3]);
/* byte planes p[planes][V] set to 0 at the masked voxels */
void mzero8(uint8_t *p, const uint8_t *m, size_t V, int planes);
/* C channels of s (Cs channels, from block sb) -> d (Cd channels, from block db), same V */
void mxcopy(const uint8_t *s, int Cs, int sb, uint8_t *d, int Cd, int db, int C, size_t V);
void concat(const uint8_t *a, const uint8_t *b, int C, size_t V, uint8_t *y);     /* y = [a | b], C channels each */
void split(const uint8_t *y, int C, size_t V, uint8_t *a, uint8_t *b);
/* y = round(a + b) (fp32 sum of the decoded values), C channels; seed 0 RN, else exact SR keyed (blk V + v) 4 + word */
void add(const uint8_t *a, const uint8_t *b, int C, size_t V, uint32_t seed, uint8_t *y);
/* an MX4 tensor (C channels, V cells) decoded to fp32 f[V][C] (cell-major: ref.h's layout), and back: seed 0 RN, else exact SR
   keyed (blk V + v) 4 + word (ref.c's t_quant); mk (a byte per cell, or nullptr): zero blocks where it is non-zero. Device pointers */
void mxdec_f(const uint8_t *q, int C, size_t V, float *f);
void mxenc_f(const float *f, int C, size_t V, uint32_t seed, const uint8_t *mk, uint8_t *q);
enum { NK = 3 };   /* classes of the ink task (NETSPEC 4) */
/* class-set softmax loss (NETSPEC 4) of the head's fp16 logit planes [NK][V] (lg16.h): returns the loss (double per voxel as ref.c; per 256 voxels
   a double partial in a fixed tree order, the partials summed in order on the host); g = dL/dlogits, MX4 32 channels (rows >= NK
   zero), exact SR with seed, key v 4 + word */
double setloss(const uint16_t *logit, const uint8_t *set, const uint8_t *weight, size_t V, uint32_t seed, uint8_t *g);
/* training slabs: setloss of the window's voxels with the larger window's normaliser sw (its weight sum, setloss_wsum; < 0: this
   window's), only voxels vlo .. vhi - 1 adding to the returned loss (g is written at every voxel), SR keys (v + voff) 4 + word;
   the slabs' returned losses add up to the larger window's */
double setloss_r(const uint16_t *logit, const uint8_t *set, const uint8_t *weight, size_t V, uint32_t seed, uint8_t *g, long long sw,
                 size_t vlo, size_t vhi, size_t voff);
unsigned long long setloss_wsum(const uint8_t *weight, size_t V);   /* sum of the weight bytes */
/* prob [NK][V] = round(255 p_k) of the softmax of the logits (double, C round) */
void probs(const uint16_t *logit, size_t V, uint8_t *prob);   /* of the fp16 logit planes */
#ifdef __cplusplus
}
#endif

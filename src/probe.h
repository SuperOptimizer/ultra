#pragma once
/* The probe's pieces for a caller other than `ultra probe` (the in-training ink probe of ssl_watch.c): a voxel's row and a
   one-arm fit and score with the block jackknife, the same arithmetic as `ultra probe` (src/probe.c). */
#include "ultra.h"
#include <stddef.h>
#include <stdint.h>

enum { PROBE_NC = 2 + 192 + 128 + 32 };   /* ct, 5^3 mean, bottleneck, d_3, d_0 */
/* arms of probe_quick: column ranges of a row */
enum { PROBE_PRIOR, PROBE_CT, PROBE_MEAN5, PROBE_BOTTLENECK, PROBE_D3, PROBE_D0, PROBE_ALL, PROBE_NARM };
/* the row of voxel (z, y, x) of a cube window of side w: ct / 255, its 5^3 mean, then the three taps (feat.h; f, or a tensor f[i], nullptr: zeros) */
void probe_row(const uint8_t *ct, int w, const float *const f[NET_FEATS], int z, int y, int x, float *X);
/* a test set of probe_quick: N rows X [N][PROBE_NC] with soft targets t, blk[i] in 0 .. G - 1 the jackknife block (box) of row i.
   out: AUC, its SE, the within-box AUC, its SE, soft CE, its SE (NaN where undefined); loo (G values, or nullptr): the delete-one AUCs,
   for a paired difference of two sets with the same blocks */
typedef struct { const float *X, *t; const int *blk; size_t N; int G; double out[6]; double *loo; double lam; } probe_test;
/* fit arm a on Nf rows Xf [Nf][PROBE_NC] against soft targets tf in [0, 1], its ridge chosen by cross-validation over the fit boxes
   bf[i] (bf nullptr: no ridge), and score each test set with that fit (T[k].lam: the ridge chosen). AUCs are exact (rank, ties half). 0 ok */
int probe_quick(const float *Xf, const float *tf, const int *bf, size_t Nf, int a, int threads, probe_test *T, int nt);

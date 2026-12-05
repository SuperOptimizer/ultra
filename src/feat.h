#pragma once
/* Feature taps for evaluation (docs/SSL.md 4d): what `ultra feat` dumps and `ultra probe` reads. Tensor k of net_feat (ultra.h):
   0 the bottleneck, 1 d_3, 2 d_0; values are the stored pre-activation fp4 numbers as fp32 [cell][C]. */
#include "ultra.h"
#include "mx.h"
#include <string.h>

/* the net of a checkpoint (its EMA weights are what the taps read), or with ck nullptr a random-init net of that seed; nullptr on error */
/* (the seed of a checkpoint's net is the checkpoint's) */
net *feat_net(const char *ck, uint64_t seed, int gpu, int *opt);   /* *opt (if given): its optimiser kind (opt.h) */
/* 1 when the checkpoint ck was trained with cfg ssl_headnorm 1 (its heads read LN(relu(tap)) per cell, ssl_ln.h): its features are read
   the same way, feat_headnorm_apply on tensors 0 and 1 (the bottleneck and d_3; d_0 stays as stored). nullptr / unreadable: 0 */
int feat_headnorm(const char *ck);
void feat_headnorm_apply(float *const f[NET_FEATS], const int n[3]);
/* bytes of tensor k of a window n (fp32 [cell][C_k]), and its cell count */
static inline size_t feat_cells(int k, const int n[3]) { return ((size_t)n[0] * n[1] * n[2]) >> 3 * net_feat_lev[k]; }
static inline size_t feat_bytes(int k, const int n[3]) { return (size_t)net_feat_ch[k] * feat_cells(k, n) * 4; }
/* the C_k values of the cell that holds voxel (z, y, x) of the window, from tensor k as net_feat wrote it */
static inline void feat_at(const float *f, int k, const int n[3], int z, int y, int x, float *out)
{
    const int l = net_feat_lev[k], C = net_feat_ch[k];
    const size_t c = ((size_t)(z >> l) * (size_t)(n[1] >> l) + (size_t)(y >> l)) * (size_t)(n[2] >> l) + (size_t)(x >> l);
    memcpy(out, f + c * (size_t)C, (size_t)C * sizeof *out);
}
/* tensor k of a window as fp32 [V_l][C_k] written under dir: zarr v2 (one uncompressed "<f4" chunk, shape D, H, W, C) or, with raw,
   dir/NAME.f32; 0 / -1 */
int feat_write(const char *dir, int k, const int n[3], const float *f, int raw);
extern const char *const feat_name[NET_FEATS];

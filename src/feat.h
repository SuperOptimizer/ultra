#pragma once
/* Feature taps for evaluation (docs/SSL.md 4d): what `ultra feat` dumps and `ultra probe` reads. Tensor k of net_feat (ultra.h):
   0 the bottleneck, 1 d_3, 2 d_0; values are the stored pre-activation fp4 numbers as fp32. */
#include "ultra.h"
#include "mx.h"

/* the net of a checkpoint (its EMA weights are what the taps read), or with ck nullptr a random-init net of that seed; nullptr on error */
/* (the seed of a checkpoint's net is the checkpoint's) */
net *feat_net(const char *ck, uint64_t seed, int gpu, int *opt);   /* *opt (if given): its optimiser kind (opt.h) */
/* bytes of tensor k of a window n, and its cell count */
static inline size_t feat_cells(int k, const int n[3]) { return ((size_t)n[0] * n[1] * n[2]) >> 3 * net_feat_lev[k]; }
static inline size_t feat_bytes(int k, const int n[3]) { return (size_t)net_feat_ch[k] / 32 * feat_cells(k, n) * 17; }
/* the C_k values of the cell that holds voxel (z, y, x) of the window, from the MX4 bytes q of tensor k */
static inline void feat_at(const uint8_t *q, int k, const int n[3], int z, int y, int x, float *out)
{
    const int l = net_feat_lev[k], nb = net_feat_ch[k] / 32;
    const size_t V = feat_cells(k, n), c = ((size_t)(z >> l) * (size_t)(n[1] >> l) + (size_t)(y >> l)) * (size_t)(n[2] >> l) + (size_t)(x >> l);
    for (int b = 0; b < nb; b++) mx4_dec(q + ((size_t)b * V + c) * 16, q[(size_t)nb * V * 16 + (size_t)b * V + c], out + 32 * b);
}
/* tensor k of a window as fp32 [V_l][C_k] written under dir: zarr v2 (one uncompressed "<f4" chunk, shape D, H, W, C) or, with raw,
   dir/NAME.f32; 0 / -1 */
int feat_write(const char *dir, int k, const int n[3], const uint8_t *q, int raw);
extern const char *const feat_name[NET_FEATS];

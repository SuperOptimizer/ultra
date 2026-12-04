#pragma once
/* The MX4 tensor-core 3^3 conv (conv.cu): implicit GEMM over the tiles of tiles.h, A = weights, B = activations,
   K = tap pair x 32 input channels (mma m16n8k64 mxf4). Tensors are MX4 (mx.cuh), channel counts multiples of 32. */
#include <stddef.h>
#include <stdint.h>
#include "tiles.h"
#ifdef __cplusplus
extern "C" {
#endif
/* device weights: per (32-output block, 32-input block) a segment of [pair 14][32 rows][32 B] (taps 2p, 2p + 1 at the sw16
   swizzle; tap 27 zero) then [pair][32 rows] u16 (byte 0 tap 2p's scale, byte 1 tap 2p + 1's) */
enum { CONV_WSEG = 14 * 32 * 34 };
static inline size_t conv_wbytes(int ci, int co) { return (size_t)(ci / 32) * (co / 32) * CONV_WSEG; }
/* host (tiles.c): device weights of the conv ci -> co from the effective fp32 W[rows][ci][27] (output rows >= rows zero), RN per
   (tap, output, 32-input block) as ref.c. bwd: its backward-data conv (co -> ci, tap 26 - t, transposed, blocks along co) */
void conv_wpack(const float *W, int ci, int co, int rows, int bwd, uint8_t *w);
typedef struct {
    const uint8_t *x, *w;   /* MX4 input of ci channels; packed weights (device) */
    /* a tensor in two parts (a concat never built): x, mask and y hold the first xh / mh / yh 32-channel blocks, x1 / mask1 / y1
       (each an MX4 tensor of its own) the rest; 0: all of it in the first */
    const uint8_t *x1, *mask1;
    void *y1;
    int xh, mh, yh;
    const float *bias;      /* [co] or nullptr */
    const uint8_t *res;     /* MX4 [co] added to the result (residual stream / incoming gradient) or nullptr */
    const uint8_t *mask;    /* MX4 [co]: the conv term only where mask > 0 (backward-data) or nullptr */
    void *y;                /* MX4 [co] out, or fp32 [K][V] when K > 0 */
    int ci, co, K, relu;    /* relu: of the input */
    uint32_t seed;          /* output rounding: 0 RN, else exact SR (key (blk V + v) 4 + word) */
    int cb0;                /* the launch computes output blocks cb0 .. cb0 + co / 32 - 1 of a wider conv (w points at block cb0's
                               weights): the SR key's block; y, mask and res are this launch's own (0: the whole conv) */
    int z0;                 /* training slabs: the window is planes z0 .. of a larger one of Vg voxels, whose SR keys the output */
    size_t Vg;              /* takes: key ((cb0 + blk) Vg + z0 H W + v) 4 + word; Vg = 0: this window's own keys (z0 unused) */
    int s2wl, s2bwd;        /* stride-2 e_la (spec_var 2, gpack.h GPK_S2): the fold's width in 32-channel blocks (0: a dense conv); the
                               fold's block b is sub-voxel phase b / s2wl, whose dead taps are skipped (the weights there are zero):
                               the input chunk's phase, or with s2bwd (backward-data) the output block's (cb0 + cb) */
    unsigned short s2m[8];  /* set by conv(): per phase the live tap pairs (bit pp: taps 2 pp, 2 pp + 1 of the packed order) */
    const uint8_t *tskip;   /* the skip mask (NETSPEC 5) per tile, or nullptr. 1: every voxel of the tile is masked: zeros are written and
                               nothing is computed. Tiles with some masked voxels (2) are computed whole: the caller zeroes their
                               masked voxels afterwards (elem.h mzero_mx, mzero_f) */
    int kern, grid;         /* tests (0: conv()'s choice): kern 1 conv_k, 2 conv2_k (co a multiple of 64, ci >= 64; else refused); grid:
                               conv2_k's CTAs */
    const tile *tl;         /* device tiles of n */
    size_t nt;
    int n[3];
    /* the tower's residual stream (NETSPEC 3: m_0 .. m_8 in bf16, bf16.h), forward only, K = 0, cb0 = 0, no slab keys: yb, bf16 planes
       [co][V], also gets the fp32 result rounded to nearest (the MX4 y as ever, for the next conv's input); resb, bf16 planes [co][V]
       or nullptr, is the residual in place of res (needs yb; res is then ignored) */
    const uint16_t *resb;
    uint16_t *yb;
} conv_p;
/* MX4 out: q = round((bias + res) + conv) or round(res + (mask > 0) conv); fp32 out: bias + conv, rows < K. Windows of
   < 2^31 voxels. Any ci, co multiples of 32: a block walks the ci / 32 input blocks in order for one 32-output block.
   With yb: v = (bias + resb) + conv, q = round(v) and yb = bf16(v) */
void conv(const conv_p *);
#ifdef __cplusplus
}
#endif

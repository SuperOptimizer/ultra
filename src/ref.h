#pragma once
/* CPU reference of the U-Net of NETSPEC 2-4: the definition every other piece is checked against.
   Modes: REF_F64 (the gradient-check path, double everywhere), REF_F32 (plain fp32, no quantisation), REF_FP4 (every quantisation
   point of NETSPEC 3: stored activations MX4 RN, stored activation gradients MX4 exact SR, conv weights RN per (tap, out, 32 in),
   weight-gradient operands per (channel, 32 x of an output row) with relu(x) RN and gy SR). Deterministic and independent of the
   thread count in every mode (each value is computed by one task in a fixed order; partial sums are added in a fixed order).

   Convs, in NETSPEC order (index i): 0..11 e0a e0b .. e5a e5b (e_la = 2l, e_lb = 2l + 1); 12..27 r1a r1b .. r8a r8b
   (r_ka = 10 + 2k); for l = 4..0 at 28 + 3 (4 - l): u_l, d_la, d_lb; 43 head. Matrices are co x 27 ci, row-major as
   W[co][ci][27] (tap t = (kz 3 + ky) 3 + kx innermost); the head's matrix has 32 rows of which rows >= K (r->K, the run's
   head rows) are zero, never standardised and get zero gradient. Flat parameter array (fp32): W_0 .. W_43, then for i = 0..43: b_i [rows],
   g_i [rows] (rows: co, the head K), then s[8] (residual scales of r1..r8).
   Segments for the optimiser: 44 matrices, then one run of the biases, gains and scales (ref_segs).
   Tensors are channels-last, t[v][C], v = (z H + y) W + x, at their level's grid; MX4 tensors are NETSPEC's layout
   (q[C/32][V][16] then s[C/32][V] in one buffer of C/32 V 17 bytes).

   SR seeds (run = seed ^ seed >> 32 truncated to 32 bits): mx_seed(run, step, i, 1) for the gradient produced by the
   backward-data of conv i (stored, keys (blk V + v) 4 + word of that output tensor); mx_seed(run, step, 44, 1) for the logit
   gradient; mx_seed(run, step, i, 2) for the gy operand of conv i's weight gradient (keys ((c D + z) H + y) W + x of each word's
   first voxel, words 8 voxels apart). */
#include <stdint.h>
#include <stddef.h>
#include "opt.h"

enum { REF_F64, REF_F32, REF_FP4 };
enum { REF_NCONV = 44, REF_K = 3, REF_HEAD = 43 };
/* Head rows (NETSPEC 4): row groups, each its own softmax. REF_K = 3 is the ink group {void, papyrus, ink} at rows 0-2 and the class-set
   loss's (ref_loss, setloss, probs: rows 0-2 for every K). A run uses the first K rows (r->K), a prefix of whole groups: 3 (ink),
   19 (+ grey: masked grey model, 16 bins), 21 (+ surface), 24 (+ fibre), 32 (+ geometry: rows 24-31, regression rows, ssl_geom.h).
   The MX4 logit gradient is 32 channels whatever K */
enum { REF_KMAX = 32, REF_ROW_INK = 0, REF_ROW_GREY = 3, REF_ROW_SURF = 19, REF_ROW_FIBRE = 21, REF_ROW_FREE = 24, REF_ROW_GEOM = 24 };
static inline int ref_rows_ok(int K) { return K == REF_ROW_GREY || K == REF_ROW_SURF || K == REF_ROW_FIBRE || K == REF_ROW_FREE || K == REF_KMAX; }
enum { RK_EA, RK_EB, RK_RA, RK_RB, RK_U, RK_DA, RK_DB, RK_HEAD };
/* conv i: input / output channels (co of the head padded to 32; rows = its K real rows), level of its grid, kind, its l (or
   residual block k = 1..8), the conv whose output it reads (-1: x), relu on read; parameter offsets */
typedef struct { int ci, co, rows, lev, kind, l, src, relu; size_t w, b, g, wo; } refcv;   /* wo: offset in w / wb */
/* a tensor: f T[V][C] (float, double in F64), q its MX4 bytes (FP4 only, else nullptr) */
typedef struct { int C, n[3]; size_t V, es; void *f; uint8_t *q; } ref_t;
typedef struct ref {
    int mode, threads;
    int K;                      /* head rows in use (ref_rows_ok); logits are [K][V] */
    int spec;                   /* A/B spec variant bits (cfg spec_var; net_gpu.c gnet_pcv; the GPU net only), 0: NETSPEC */
    uint32_t run;
    size_t np, nw, nwq;         /* parameters; of them conv weights (W_0 .. W_43); conv-layout weights (27 ci co per conv) */
    size_t soff;                /* s[8] */
    refcv cv[REF_NCONV];
    float *p;                   /* master parameters the forward reads (FP4 / F32) */
    double *pd;                 /* F64: the parameters the forward reads */
    double *g;                  /* gradient of the last ref_grad [np] */
    void *weff, *w, *wb;        /* per forward: effective (standardised) weights; conv and backward-data weights (see ref.c) */
    int n[3];                   /* window of the buffers below */
    ref_t x, a[REF_HEAD];       /* stored tensors: expand(ct); output of conv i (pre-activation) */
    ref_t ga[REF_HEAD];         /* gradients of a[i] (ga[u_l] = fold of the up half of gc[l]) */
    ref_t gc[5], gf[6];         /* gradient of concat_l (from d_la's backward-data); of fold_l = fold(e_{l-1}) (from e_la's, l >= 1) */
    ref_t gz;                   /* gradient of the head output (logit gradient, 32 channels, >= K zero) */
    ref_t gx;                   /* want_gx: dL/dx (expand channels), not quantised */
    float *logit;               /* [K][V] */
    uint8_t *mk[6], *wm;        /* the skip mask per level (non-zero = masked; level 0: ct == 0), the loss weights outside it */
    int want_gx, bad;           /* bad: a non-finite loss or gradient in the last ref_grad */
    /* taps (docs/SSL.md): the feature of level l = 1..5 is d_l (d_5 = m), a[ref_tap(l)], stored pre-activation. tg[l]: dL/dd_l of
       losses computed outside the net, fp32 [V][C] on the level's grid (or nullptr); ref_grad adds it to the gradient of that
       tensor as the residual of u_{l-1}'s backward-data. FP4: rounded once (SR, mx_seed(run, step, 44 + l, 1)) before it is added */
    const float *tg[6];
    void *sc;                   /* scratch: 6 scn + 4 scg values */
    size_t scn, scg;
    /* FP4: the tower's residual stream m_0 .. m_8 (NETSPEC 3) as carried, bf16 values in fp32 [V][192] on level 5 (m_0 = a[11], m_k =
       a[11 + 2 k], ref_stream): r_kb adds mb[k - 1], not a[10 + 2 k].f (that tensor's MX4, which the convs read) */
    float *mb[9];
} ref;
/* the residual-stream index k of conv i's output (m_k: e5b 0, r_kb k), -1 for every other conv */
static inline int ref_stream(const ref *r, int i) { return i == 11 ? 0 : r->cv[i].kind == RK_RB ? r->cv[i].l : -1; }

ref *ref_open(int mode, uint64_t seed, int threads);    /* threads <= 0: every core; parameters initialised per NETSPEC 2; K = 3 */
ref *ref_open_k(int mode, uint64_t seed, int threads, int K);   /* K head rows (ref_rows_ok; else a message and exit) */
/* parameters of a K-row head (src, the flat array of ref_np(K)) into r's layout (dst, r->np): every tensor copied; the head's
   weights, biases and gains row by row for rows < min(K, r->K); rows the source lacks keep dst's values (the caller's
   initialisation), dst's rows >= r->K are zero (weights, biases) and 1 (gains) */
void ref_remap(const ref *r, const float *src, int K, float *dst);
size_t ref_np(int K);                                   /* the parameter count of a K-row head */
void ref_close(ref *);
int ref_tap(const ref *, int level);                     /* the conv whose output is the tap of level 0..5 (0: d_0, read only) */
int ref_segs(const ref *, opt_seg *seg);                 /* the optimiser segments (45); seg may be nullptr */
void ref_sync(ref *);                                    /* F64: pd = p */
/* forward, the loss and (ref_grad) the backward, gradient into g, overwritten. Windows: sides multiples of 32. Without set or weight,
   or on another window: a message, bad = 1, g zero and NaN */
double ref_grad(ref *, const uint8_t *ct, const uint8_t *set, const uint8_t *weight, const int n[3], uint64_t step);
double ref_eval(ref *, const uint8_t *ct, const uint8_t *set, const uint8_t *weight, const int n[3]);   /* forward + loss */
/* the ink group's 3 planes round(255 p_k), any K; all-zero ct: zero (every voxel masked). -1, a message and zeros for a window whose
   sides are not multiples of 32 */
int ref_infer(ref *, const uint8_t *ct, const int n[3], uint8_t *prob);

/* ---- primitives on MX4 tensors (FP4 semantics), bit for bit what the net does ---- */
static inline size_t ref_mxbytes(int C, size_t V) { return (size_t)C / 32 * V * 17; }
void ref_mxenc(const float *x, int C, size_t V, uint32_t seed, uint8_t *m);   /* [V][C] -> MX4 (seed 0: RN) */
void ref_mxdec(const uint8_t *m, int C, size_t V, float *x);
/* the masked cells of an MX4 tensor (m: a byte per cell, non-zero = masked) set to zero blocks */
void ref_mzero(uint8_t *q, int C, size_t V, const uint8_t *m);
void ref_expand(const uint8_t *ct, size_t V, uint8_t *m);                     /* 32 channels, scale byte 127 */
void ref_fold(const uint8_t *x, int C, const int n[3], uint8_t *y);           /* n: fine grid; y: 8 C channels on n / 2 */
void ref_unfold(const uint8_t *y, int C, const int n[3], uint8_t *x);         /* inverse: y 8 C on n / 2 -> x C on n */
void ref_concat(const uint8_t *a, const uint8_t *b, int C, size_t V, uint8_t *y);   /* [a | b], C channels each */
void ref_split(const uint8_t *y, int C, size_t V, uint8_t *a, uint8_t *b);
/* one conv on MX4 input x of the forward conv (W effective fp32 [rows][ci][27], bias [rows]):
   bwd 0: x has ci channels, y = (bias + res) + conv(relu? relu(x) : x), co channels;
   bwd 1: backward-data: x has co channels (the gradient), y = res + (mask > 0) conv(x; W flipped, transposed), ci channels.
   Weights RN per (tap, output, 32-input block) of the conv actually run. y: MX4 rounded with seed (0: RN), or with K > 0 fp32
   [K][V] (bias + conv; forward only). res, mask: MX4 of y's channels or nullptr. Rows >= rows of W are zero. */
typedef struct {
    const uint8_t *x, *res, *mask;
    const float *W, *bias;
    void *y;
    int ci, co, rows, bwd, relu, K;
    uint32_t seed;
    int n[3];
    /* the tower's bf16 stream (forward, K = 0; conv.h): yb, bf16 planes [co][V], gets y's fp32 value rounded (bf16.h); resb, bf16 planes
       [co][V] or nullptr, is the residual in place of res */
    const uint16_t *resb;
    uint16_t *yb;
} ref_conv_p;
void ref_conv(const ref_conv_p *, int threads);
/* weight gradient of one conv: G[t][ci][co] = sum_v gyq[v][co] uq_t[v][ci], gyq the gy operand (SR with seed), uq the x operand
   (relu(x) when relu, RN) through tap t; gb[co] = sum_v gy[v][co] (the stored gy) in double */
void ref_wgrad(const uint8_t *gy, int co, const uint8_t *x, int ci, int relu, const int n[3], uint32_t seed, float *G, double *gb,
               int threads);
/* class-set loss (NETSPEC 4) of logits [K][V]; g: MX4 32 channels (>= K zero), SR with seed */
double ref_loss(const float *logit, const uint8_t *set, const uint8_t *weight, size_t V, uint32_t seed, uint8_t *g);

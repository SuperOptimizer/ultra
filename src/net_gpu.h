#pragma once
/* The network of NETSPEC 2-4 on one GPU, behind net.c's net_* (gpu >= 0). The ref r (ref.h, FP4) holds the layout, the conv table,
   the thread count and the gradient: gnet_grad leaves dL/dP in r->g (and r->bad) exactly as ref_grad does; the masters, the
   optimiser and the EMA stay on the host (net.c). One arena (gpu.h) on the thread that opened the gnet, grown to the largest window
   seen. Device layout of a call: fixed buffers (packed forward / backward-data weights and biases, wpack.h; the tiles of the six
   grids; the CT; the skip masks; in training the targets, the weight gradient G [27][ci][co] of one conv (the widest) and gb [co] of
   every conv), then the call's plan (gplan.h): the call as a list of operations on tensor instances (activations, stored
   pre-activation as ref.h; u_l's output kept unfolded, the up part of d_la's input whose skip part is e_lb's output, so the concat is
   never built, conv.h; the folds e_la reads and the thermometer input x, built where they are read; the logits; the gradients;
   the wgrad workspace, wgrad.h), each instance at an offset free during its lifetime, so a tensor's bytes are reused as soon as
   its last reader has run. Recompute: the training policy (gnet_pol_default) drops the outputs of e_0a, u_0 and d_0a after the
   forward and the backward computes them again (the forward rounds to nearest: the same bytes). After gnet_grad the stored
   activations are gone; after gnet_infer / gteacher_fwd the features of the levels in gnet_keep stay readable. The skip mask of
   the window (NETSPEC 5; a byte per cell of every level, a byte per tile, the weight gradient's flags: about 1.2 bytes per voxel)
   is built from the CT on the device before the forward, and 48 bytes of counts come back so that levels without a mask run the
   unmasked kernels. Training 124 bytes per voxel at 256^3, 116 at 512^3 (15.6 GB); inference 59 (51 keeping no feature).
   docs/QUEUE.md item 11 has the table. Each conv's G and gb go to the host
   (pinned, asynchronous) as soon as its weight gradient exists, and the host maps them through the standardisation (wpack_grad)
   while the GPU runs the rest of the backward. Results are the same on devices of one SM count (wgrad.h; two 5060 Ti: bit-identical).

   With gnet_opt the masters, the EMA, the gradient and the optimiser live on the device too (outside the arena: they survive its
   growth) and a training step moves no weight and no gradient over the bus: the calls take P = nullptr, the weights are standardised
   and packed from the device masters (gpack.h), each conv's G is mapped through the standardisation into the flat device gradient
   as soon as it exists, gnet_apply is the optimiser's step (gopt.h) and gnet_infer packs the device EMA. r->g is not written then
   (r->bad: a non-finite loss only); the host sees parameters again through gnet_down (the checkpoint). Without gnet_opt nothing
   changes: P of the call, r->g, the host's optimiser: the reference path of the parity tests. */
#include "ref.h"
#include "tiles.h"
#include "gpack.h"
#include "gplan.h"

/* GPU time classes (events; UP / DOWN: copies; PACK / WSB: standardise + pack and the gradient through it, on the device) */
enum { NG_ELEM, NG_FWD, NG_LOSS, NG_WPREP, NG_WMM, NG_BWD, NG_UP, NG_DOWN, NG_PACK, NG_WSB, NG_N, NG_EV = 8192 };
enum { NH_PACK, NH_WSB, NH_N };
enum { GN_CP = 128 };   /* host copies in flight per call */
struct gladder { gp_call c; gp_pol rung[GP_RUNGS]; int nr, pick, meas, rc, ok; };   /* the ladder of the last training call kind and its pick */   /* host: standardise + pack the weights; the gradient through the standardisation (busy time, overlapped) */
typedef struct gnet {
    ref *r;
    int dev, n[3], train, wok;      /* layout of window n (train or inference); wok: the packed weights the device holds: 1 gnet_infer's, 2 the teacher's, 3 the device masters' (gnet_fwd, with the backward-data ones), 0 none */
    size_t cap, used;               /* arena bytes; of them the current layout */
    uint8_t *hw, *hwb;              /* host packed weights (forward, backward-data), biases after hw */
    float *hb;
    float *hG;                      /* host G and gb (pinned) */
    double *hgb;
    uint8_t *w, *wb;                /* device */
    float *bias, *G;                /* G: one conv's (the widest), consumed before the next conv's weight gradient */
    double *gb;
    struct gopt *go;                /* gnet_opt: the device optimiser, masters, EMA, flat gradient, row statistics of the last pack */
    float *dP, *dE, *dg;
    float *dA, *dT;                 /* the gradient summed over a step's arenas (gnet_grad_accum); the teacher's masters (gteacher_*); each its own allocation, made on first use */
    int acc, nacc;                  /* between GA_BEGIN and GA_END; arenas added */
    int tapm, tgon[6], fset;              /* gnet_taps; tap gradients handed in since the forward */
    uint8_t *tg[6];                 /* training layout: the tap gradient of level l (MX4, the channels of d_l) */
    int gzon;                       /* gnet_gz: the caller wrote dL/dlogits, gnet_bwd computes no head loss */
    int ct_dev;                     /* gnet_fwd_dev / gteacher_fwd_dev: the forward's ct is a device pointer (copied on the device) */
    int fst, last, flev;            /* the forward held: 0 none, 1 gnet_fwd's (gnet_bwd follows), 2 the teacher's; its last conv; the level it stopped at (0: none) */
    const float *fP;                /* gnet_fwd's P and step, for gnet_bwd */
    uint64_t fstep;
    double *wst;
    uint8_t *mk[6], *tsk[6];    /* the skip mask per level (a byte per cell) and per tile of tl (NETSPEC 5) */
    void *wm[6];                /* training: the mask as the weight gradient reads it (wgrad_mask) */
    unsigned *mcnt, hm[6][2];   /* per level: tiles all masked, tiles partly masked (device; the host's copy for this window). A level
                                   with none runs the kernels without the mask */
    tile *tl[6];
    size_t nt[6];
    uint8_t *ct, *set, *wt, *prob, *x, *a[REF_HEAD], *gz, *pb;   /* a[i]: conv i's output as the forward wrote it (it may be gone by the
                                   call's end); pb: the planned instances (gplan.h) */
    uint16_t *logit;                /* the head's fp16 logit planes [K][V] (lg16.h) */
    struct gplan *pl;               /* the plan of the current call (kept while the call kind, window and policy repeat) */
    gp_pol pol, plpol;              /* the recompute policy of training calls (gnet_pol_default); the plan's */
    int xk, xk2;                    /* the plan instances at xp / xp2 instead of the arena (aliased GO_INs), -1 none */
    uint8_t *xp, *xp2;
    /* training in z-slabs (gnet_grad_slab): sD > 0: the window is planes sz0 .. of one of sD planes (level 0; level l: >> l), whose
       SR keys the convs, weight gradients and loss take; wz: weight gradients count only output planes zlo .. zhi - 1 of the window
       and add into gacc / gbacc (per conv run on slabs: its weight and bias gradients summed over the slabs) */
    int wz, zlo, zhi, sz0, sD;
    float *gacc[REF_NCONV];
    double *gbacc[REF_NCONV];
    int plok, keep;                 /* pl is valid; keep: levels whose features stay readable after an inference / teacher forward (0x3f) */
    size_t budget;                  /* gnet_budget (0: the device memory free) */
    int rc, rcset, rung, nrung;     /* gnet_recompute: the rung asked for (-1 auto), whether it was called; the rung in force of nrung */
    struct gladder *lad;
    double mt[NG_N];                /* ms per class of the last full training call on the device (the ladder's backward multiples) */
    double cns[REF_NCONV], bw;      /* measured: each conv's forward, ns per voxel of the window; the host link, bytes per ns (0: not yet) */
    uint8_t *hpin;                  /* pinned host memory of the GP_HOST copies */
    size_t hcap;
    void *cs, *cpe[GN_CP], *cpr[GN_CP];   /* the copy stream; per copy its done and ready events */
    int ncp, cpw[GN_CP];            /* copies issued; the operation that must wait for each (-1 the call's end, -2 waited) */
    size_t cpb[GN_CP];
    void *ev[NG_EV], *dn[REF_NCONV];  /* timing events; per conv: its G and gb are on the host */
    int ph[NG_EV], pi[NG_EV], ne;   /* per event its class and the conv whose forward it ends (-1) */
    double ms[NG_N], hs[NH_N];      /* the last call: ms per GPU class, host ms per class */
    void (*tap)(void *ctx, int what, int i, const uint8_t *dev);   /* test hook, called after each stored gradient: what 6 the logits (after the forward; in training they sit in a gradient slot and are gone after the loss), 0 dL/da[i], 1 / 5 the up / skip part of gc[i], 2 gf[i], 3 gz, 4 a[i] (after its conv) */
    void *tctx;
} gnet;
gnet *gnet_open(ref *r, int gpu);
void gnet_close(gnet *);
size_t gnet_bytes(const ref *r, const int n[3], int train, int taps);   /* arena bytes of a window; taps: gnet_taps's levels (training) */
/* arena bytes of one call kind: train 1, lev -1: gnet_grad; train 1, lev 1..5: gnet_fwd stopped there (no head, no logits) and its
   gnet_bwd; train 0, lev -1: gnet_infer; train 0, lev 0..5: gteacher_fwd. taps: gnet_taps's levels; keep: levels readable after an
   inference / teacher forward (training: taps and the stop level). An arena used by several call kinds needs the largest. With the
   default recompute policy */
/* gnet_bytes_call under the training policy pol (nullptr: gnet_pol_default) */
size_t gnet_bytes_pol(const ref *, const int n[3], int train, int lev, int taps, int keep, const gp_pol *pol);
size_t gnet_bytes_call(const ref *r, const int n[3], int train, int lev, int taps, int keep);
gp_pol gnet_pol_default(void);
void gnet_keep(gnet *, int levels);
/* The recompute knob of training calls (cfg `recompute`): rung of the call's ladder (gplan_ladder: 0 stores everything, each rung
   less memory and more time, the last the least memory), or -1: per call the fastest rung whose arena fits the device memory free
   now (plus the arena held) and whose host copies fit the host RAM available beyond 16 GB. Without a call: gnet_pol_default */
void gnet_recompute(gnet *, int rung);
/* auto's budget: the bytes the arena of every training call may take (as gnet_bytes_call counts them), in place of the device memory
   free at the call (0: that); a training call with no rung within it takes its least rung */
void gnet_budget(gnet *, size_t bytes);
/* the least arena of the call over its ladder (the deepest rung, host copies within the host RAM available now): what auto can reach;
   gnet_bytes_call is the arena of gnet_pol_default, auto's choice lies between the two */
size_t gnet_bytes_least(const ref *, const int n[3], int train, int lev, int taps, int keep);   /* levels whose features gnet_tap reads after gnet_infer / gteacher_fwd (bits 0..5; default all) */   /* e_0a, u_0 (unfolded) and d_0a are computed again by the backward (NETSPEC 5) */
/* forward + loss + backward at parameters P (ref.h layout); gradient into r->g, r->bad. P nullptr: the device masters and gradient */
double gnet_grad(gnet *, const float *P, const uint8_t *ct, const uint8_t *set, const uint8_t *wt, const int n[3], uint64_t step);
/* K planes round(255 p_k) at parameters P; packed once until gnet_stale (P is the EMA: net.c calls gnet_stale when it changes).
   P nullptr: the device EMA (gnet_apply marks it stale itself) */
void gnet_infer(gnet *, const float *P, const uint8_t *ct, const int n[3], uint8_t *prob);
/* gnet_infer in z-slabs of S planes (S even; 0 or >= n[0]: one slab): the level-0 part of the net runs per slab with the planes
   its convs need around it computed again (4 before e_1a, 6 before the head), the coarse part (levels 1-5) once on the window.
   The same probabilities as gnet_infer; device memory gnet_bytes_slab. The taps are not kept */
void gnet_infer_slab(gnet *, const float *P, const uint8_t *ct, const int n[3], uint8_t *prob, int S);
size_t gnet_bytes_slab(const ref *, const int n[3], int S);
/* gnet_grad (device masters only, P nullptr; the ink loss of set and wt) in z-slabs of S planes: the level-0 convs per slab with the
   planes their gradients need around it computed again, the coarse part on the window. The same loss and gradient as gnet_grad up to
   summation order; device memory gnet_bytes_gslab */
double gnet_grad_slab(gnet *, const uint8_t *ct, const uint8_t *set, const uint8_t *wt, const int n[3], uint64_t step, int S);
size_t gnet_bytes_gslab(const ref *, const int n[3], int S);
/* the slab size for training window n (cfg slab): S > 0: S (even, at most n[0]); S < 0 (auto): 0 when the whole window's call fits in
   its least recompute rung (gnet_bytes_least) within the budget the ladder's auto pick uses (gnet_budget, else the device memory free
   plus the arena held), else the largest even slab (down by 32, below 64 by 8) whose arena fits; -1 when none does */
int gnet_slab_plan(gnet *, const int n[3], int S);
void gnet_stale(gnet *);
/* the device optimiser of kind (opt.h) with masters p and EMA ema uploaded, replacing any earlier one; kind < 0: none (the host path) */
void gnet_opt(gnet *, int kind, const float *p, const float *ema);
size_t gnet_obytes(const ref *r, int kind, int map);   /* device bytes gnet_opt (and gopt_map's map, opt.h OM_*) add to the arena's */
int gnet_apply(gnet *);                       /* the optimiser's step on the gradient of the last gnet_grad(P = nullptr); 0: skipped (non-finite) */
void gnet_up(gnet *, const float *p, const float *ema);   /* masters and EMA from / to the host (checkpoints) */
void gnet_down(gnet *, float *p, float *ema);
gpack_cv gnet_pcv(const ref *r, int i);      /* conv i for gpack.h */

/* ---- the step in parts: several arenas per optimiser step, features out and gradients in, a teacher (docs/SSL.md 4a) ----
   gnet_grad is gnet_fwd(lev -1) then gnet_bwd. Between the two the stored tensors of the forward are held and the taps can be read
   and their gradients handed in. Every buffer of the tap calls is a DEVICE pointer of the caller (outside the arena).
   A tap: the feature of level l is d_l (d_5 = m, the bottleneck after the 8 residual blocks; d_3 the decoder at 1/8; d_0 the
   head's input, read only), ref_tap(r, l) its conv, gnet_tap_ch its channels w_l. Layout fp32 [cell][w_l], cell = (z H + y) W + x on
   the grid n >> l of the whole arena: a crop packed at voxel origin o (arena.h) owns the cells o >> l .. (o + side) >> l. The values
   are the stored ones: fp4, decoded, PRE-activation (the convs read relu of them), exactly 0 in skipped cells (NETSPEC 5).
   gnet_tap_grad hands in dL/d(those values) in the same layout: it is rounded once to MX4 (exact SR, seed (run, step, 44 + l, 1))
   and added as the residual of the backward-data conv that writes dL/dd_l, so it meets the net's own gradient before that
   rounding; in skipped cells it is dropped. Levels that take gradients are named once with gnet_taps (bits 1..5; their buffers
   cost 17 w_l / 32 / 8^l bytes per voxel of the training layout: gnet_bytes(..., taps)).
   lev of gnet_fwd: -1 the whole net and the head loss; 1..5: the forward stops at d_lev (set and wt are not read, no head loss),
   and the backward starts from that level's tap gradient: convs after d_lev get a zero gradient (a local crop that only feeds
   the global token costs the encoder alone). */
void gnet_taps(gnet *, int levels);
void gnet_fwd(gnet *, const float *P, const uint8_t *ct, const uint8_t *set, const uint8_t *wt, const int n[3], uint64_t step, int lev);
void gnet_tap(gnet *, int level, float *buf);            /* after gnet_fwd, gteacher_fwd or gnet_infer (the inference EMA's features) */
void gnet_tap_mask(gnet *, int level, uint8_t *buf);     /* a byte per cell of the level, non-zero = skipped */
void gnet_tap_grad(gnet *, int level, const float *buf); /* after gnet_fwd, before gnet_bwd; at most once per level */
int gnet_tap_ch(const gnet *, int level);
/* a head loss of the caller's instead of setloss (row groups, docs/SSL.md 2): after a whole gnet_fwd the logits, device fp16 (lg16.h)
   [K][V] (they sit in a gradient slot: gone after gnet_bwd), and gnet_gz: the buffer of dL/dlogits the caller then fills before
   gnet_bwd, MX4 32 channels on the window's grid (rows >= K zero, zero blocks at skipped voxels, rounded by SR with
   mx_seed(run, step, 44, 1)); gnet_bwd then skips setloss and returns 0. set and wt of gnet_fwd may then be nullptr (a whole
   forward whose head loss is the caller's alone: g->set and g->wt are not written). Otherwise the set and weight of gnet_fwd are on the device
   (g->set, g->wt, the weight zeroed in the skip mask) */
uint16_t *gnet_logits(gnet *);
uint8_t *gnet_gz(gnet *);
double gnet_bwd(gnet *);                                 /* the head loss (0 after a stopped forward) */
/* Gradients summed over arenas (device path, gnet_opt): GA_BEGIN zeroes the sum, GA_ADD adds the gradient of the last gnet_grad /
   gnet_bwd (P = nullptr), GA_END makes the sum the gradient gnet_apply steps on. A plain sum, no weights: the optimiser's step
   does not depend on the gradient's scale, so only the ratio between arenas matters, and that is each loss's own normalisation.
   A non-finite arena makes the sum non-finite and gnet_apply skips the step */
enum { GA_BEGIN, GA_ADD, GA_END };
void gnet_grad_accum(gnet *, int op);
/* The teacher: a third set of masters on the device, T = rate T + (1 - rate) P after each step (opt_k.h TEMA; the first call, or
   rate <= 0, copies P). It is not the inference EMA (dE, 0.999, gnet_apply's). gteacher_fwd: the teacher's forward of one arena in
   the inference layout, convs up to d_lev only (lev 3: decoder levels 2..0 and the head are not run), weights packed once per
   teacher update; then gnet_tap / gnet_tap_mask. Nothing of the student is touched except the arena (a held gnet_fwd is lost) */
void gteacher_update(gnet *, float rate);
void gteacher_fwd(gnet *, const uint8_t *ct, const int n[3], int lev);
/* the same forwards with ct already on the device (ssl_views: views made into device arenas); set and wt of gnet_fwd_dev stay host */
void gnet_fwd_dev(gnet *, const float *P, const uint8_t *d_ct, const uint8_t *set, const uint8_t *wt, const int n[3], uint64_t step, int lev);
void gteacher_fwd_dev(gnet *, const uint8_t *d_ct, const int n[3], int lev);
void gteacher_up(gnet *, const float *t);                /* checkpoints */
void gteacher_down(gnet *, float *t);
/* the GPU net of a net (net.c), nullptr on the CPU path: for the self-distillation step (ssl_train.c) */
struct net;
gnet *net_gnet(struct net *);

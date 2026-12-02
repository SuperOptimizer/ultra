#pragma once
/* The network of NETSPEC 2-4 on one GPU, behind net.c's net_* (gpu >= 0). The ref r (ref.h, FP4) holds the layout, the conv table,
   the thread count and the gradient: gnet_grad leaves dL/dP in r->g (and r->bad) exactly as ref_grad does; the masters, the
   optimiser and the EMA stay on the host (net.c). One arena (gpu.h) on the thread that opened the gnet, grown to the largest window
   seen. Device layout of a call: packed forward / backward-data weights and
   biases (wpack.h), the weight gradient G [27][ci][co] of one conv (the widest) and gb [co] of every conv, the tiles of the six grids, a[0..42]
   (stored, pre-activation, as ref.h; u_l's is kept unfolded, uu[l], the up part of d_la's input, whose skip part is e_lb's output:
   the concat is never built, conv.h), the logits (in training: in the second gradient slot until the loss), three gradient slots (dL/da, dL/dfold), a scratch (the fold that e_la reads,
   rebuilt in the backward; the thermometer input x, expanded from the CT bytes each time e_0a reads it; u_l's output until it is
   unfolded; d_0a's output), the wgrad workspace (one slab of planes of the widest conv, wgrad.h). Gradients that outlive a slot
   sit in tensors the backward has consumed (dL/dlogits in the scratch, the two parts of dL/dconcat_l and its folded skip part
   over decoder outputs), and at level 0 the outputs of e_0a, u_0 and d_0a are not kept but computed again in the backward
   (layout()): after gnet_grad the stored activations are gone. The skip mask of the window (NETSPEC 5; a byte per cell of every
   level, a byte per tile, the weight gradient's flags: about 1.2 bytes per voxel) is built from the CT on the device before the
   forward, and 48 bytes of counts come back so that levels without a mask run the unmasked kernels. 144 bytes per voxel in all at
   256^3, 127 at 544^3 (20.4 GB);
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

/* GPU time classes (events; UP / DOWN: copies; PACK / WSB: standardise + pack and the gradient through it, on the device) */
enum { NG_ELEM, NG_FWD, NG_LOSS, NG_WPREP, NG_WMM, NG_BWD, NG_UP, NG_DOWN, NG_PACK, NG_WSB, NG_N, NG_EV = 8192 };
enum { NH_PACK, NH_WSB, NH_N };   /* host: standardise + pack the weights; the gradient through the standardisation (busy time, overlapped) */
typedef struct gnet {
    ref *r;
    int dev, n[3], train, wok;      /* layout of window n (train or inference); wok: the device holds gnet_infer's packed weights */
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
    double *wst;
    uint8_t *mk[6], *tsk[6];    /* the skip mask per level (a byte per cell) and per tile of tl (NETSPEC 5) */
    void *wm[6];                /* training: the mask as the weight gradient reads it (wgrad_mask) */
    unsigned *mcnt, hm[6][2];   /* per level: tiles all masked, tiles partly masked (device; the host's copy for this window). A level
                                   with none runs the kernels without the mask */
    tile *tl[6];
    size_t nt[6];
    uint8_t *ct, *set, *wt, *prob, *x, *a[REF_HEAD], *gz, *uu[5], *gs[5], *gf[5], *s[3], *in;
    float *logit;
    void *ws;
    void *ev[NG_EV], *dn[REF_NCONV];  /* timing events; per conv: its G and gb are on the host */
    int ph[NG_EV], ne;
    double ms[NG_N], hs[NH_N];      /* the last call: ms per GPU class, host ms per class */
    void (*tap)(void *ctx, int what, int i, const uint8_t *dev);   /* test hook, called after each stored gradient: what 6 the logits (after the forward; in training they sit in a gradient slot and are gone after the loss), 0 dL/da[i], 1 / 5 the up / skip part of gc[i], 2 gf[i], 3 gz, 4 a[i] (after its conv) */
    void *tctx;
} gnet;
gnet *gnet_open(ref *r, int gpu);
void gnet_close(gnet *);
size_t gnet_bytes(const ref *r, const int n[3], int train);   /* arena bytes of a window */
/* forward + loss + backward at parameters P (ref.h layout); gradient into r->g, r->bad. P nullptr: the device masters and gradient */
double gnet_grad(gnet *, const float *P, const uint8_t *ct, const uint8_t *set, const uint8_t *wt, const int n[3], uint64_t step);
/* K planes round(255 p_k) at parameters P; packed once until gnet_stale (P is the EMA: net.c calls gnet_stale when it changes).
   P nullptr: the device EMA (gnet_apply marks it stale itself) */
void gnet_infer(gnet *, const float *P, const uint8_t *ct, const int n[3], uint8_t *prob);
void gnet_stale(gnet *);
/* the device optimiser of kind (opt.h) with masters p and EMA ema uploaded, replacing any earlier one; kind < 0: none (the host path) */
void gnet_opt(gnet *, int kind, const float *p, const float *ema);
size_t gnet_obytes(const ref *r, int kind);   /* device bytes gnet_opt adds to the arena's */
int gnet_apply(gnet *);                       /* the optimiser's step on the gradient of the last gnet_grad(P = nullptr); 0: skipped (non-finite) */
void gnet_up(gnet *, const float *p, const float *ema);   /* masters and EMA from / to the host (checkpoints) */
void gnet_down(gnet *, float *p, float *ema);
gpack_cv gnet_pcv(const ref *r, int i);      /* conv i for gpack.h */

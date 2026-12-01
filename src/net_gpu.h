#pragma once
/* The network of NETSPEC 2-4 on one GPU, behind net.c's net_* (gpu >= 0). The ref r (ref.h, FP4) holds the layout, the conv table,
   the thread count and the gradient: gnet_grad leaves dL/dP in r->g (and r->bad) exactly as ref_grad does; the masters, the
   optimiser and the EMA stay on the host (net.c). One arena (gpu.h) on the thread that opened the gnet, grown to the largest window
   seen; every activation of the step is stored (no recompute). Device layout of a call: packed forward / backward-data weights and
   biases (wpack.h), the weight gradient G [27][ci][co] of one conv (the widest) and gb [co] of every conv, the tiles of the six grids, x, a[0..42]
   (stored, pre-activation, as ref.h), the logits, three gradient slots (dL/da, dL/dfold), a scratch for the input of e_la / d_la
   (fold / concat, rebuilt in the backward), the wgrad workspace (one, sized for the widest conv). Gradients that outlive a slot sit
   in tensors the backward has consumed: dL/dlogits in the fold / concat scratch, dL/dconcat_l over the outputs of d_la and d_lb,
   its folded skip half over u_l's output; after gnet_grad those activations are gone (337 bytes per voxel in all at 320^3, 45.0 GB
   at 512^3; docs/QUEUE.md item 11 has the table). Each conv's G and gb go to the host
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
enum { NG_ELEM, NG_FWD, NG_LOSS, NG_WPREP, NG_WMM, NG_BWD, NG_UP, NG_DOWN, NG_PACK, NG_WSB, NG_N };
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
    tile *tl[6];
    size_t nt[6];
    uint8_t *ct, *set, *wt, *prob, *x, *a[REF_HEAD], *gz, *gc[5], *gf[5], *s[3], *in;
    float *logit;
    void *ws;
    void *ev[512], *dn[REF_NCONV];  /* timing events; per conv: its G and gb are on the host */
    int ph[512], ne;
    double ms[NG_N], hs[NH_N];      /* the last call: ms per GPU class, host ms per class */
    void (*tap)(void *ctx, int what, int i, const uint8_t *dev);   /* test hook, called after each stored gradient: what 0 dL/da[i], 1 gc[i], 2 gf[i], 3 gz, 4 a[i] (after the forward) */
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

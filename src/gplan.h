#pragma once
/* The device memory plan of one GPU net call (net_gpu.c): the call as a list of operations on tensor instances, each instance's
   lifetime (first to last operation that touches it) and its offset in the arena, chosen so that instances alive at the same time
   never overlap. Replaces a fixed buffer per tensor: a tensor's bytes are reused as soon as its last reader has run.

   Recompute (rematerialisation): a stored tensor of the forward may be dropped after its last forward reader and computed again
   by the backward where it is needed (the forward convs round to nearest with no random draw, so the second run gives the same
   bytes: results do not change, only memory and time). The policy says per tensor:
     GP_STORE   kept from the forward to its last backward reader;
     GP_ONCE    dropped after the forward, computed again once, before its first backward reader, then kept to its last;
     GP_EACH    computed again before each backward conv that reads it and dropped after that conv (least memory, most time);
     GP_HOST    copied to pinned host memory at the end of the forward and back before each backward conv that reads it (one conv
                ahead, on a copy stream), dropped after that conv: memory as GP_EACH, time in PCIe copies instead of convs.
   A dropped tensor whose producer needs another dropped tensor computes that one too (and drops it again by its own policy).
   The plan is a pure function of (net, window, call kind, policy): no device access (gplan.c). */
#include "ref.h"
#include <stddef.h>
#include <stdint.h>

enum { GP_STORE, GP_ONCE, GP_EACH, GP_HOST };
/* tensor kinds; index i: a conv for GT_A, GT_G (gradient of conv i's output), GT_WS (workspace of conv i's weight gradient); a level l
   for the others */
enum {
    GT_X,       /* expand(ct), 32 channels, level 0 */
    GT_A,       /* output of conv i (pre-activation; u_l's: 8 w_l channels on level l + 1, alive only until unfolded). The tower's
                   stream m_0 .. m_8 (e5b, r_kb: ref_stream) carries its bf16 planes [co][V] right after the MX4 bytes (gplan_mxb) */
    GT_UU,      /* u_l's output unfolded: the up part of concat_l (w_l channels, level l) */
    GT_FOLD,    /* fold_l = fold(e_{l-1}b), the input of e_la (8 w_{l-1} channels, level l) */
    GT_LOGIT,   /* fp16 [K][V] (lg16.h) */
    GT_PROB,    /* u8 [REF_K][V] (inference) */
    GT_GZ,      /* dL/dlogits, MX4 32 channels */
    GT_G,       /* dL/d(output of conv i) */
    GT_GIN,     /* the backward-data output of e_la (dL/dfold_l) or of d_la (the up part of dL/dconcat_l), before its copy */
    GT_GS,      /* the skip part of dL/dconcat_l */
    GT_GF,      /* GS folded: the residual of e_{l+1}a's backward-data */
    GT_TG,      /* a tap gradient handed in (gnet_tap_grad), level l */
    GT_WS,      /* conv i's weight-gradient workspace */
    GT_NK
};
enum {
    GO_X,       /* out X */
    GO_FOLD,    /* in A[e_{l-1}b] -> FOLD[l] */
    GO_FWD,     /* conv i: in u (X, FOLD, A or UU), x1 (d_la: A[e_lb]), res (r_kb: the block's input) -> A[i] (head: LOGIT) */
    GO_UNFOLD,  /* A[u_l] -> UU[l] */
    GO_PROBS,   /* LOGIT -> PROB (inference) */
    GO_BOUND,   /* end of a training forward: the caller reads LOGIT and taps, writes GZ (or setloss does) and tap gradients */
    GO_WG,      /* conv i's weight gradient: in gy, u, x1 -> WS (temporary) */
    GO_BWD,     /* conv i's backward-data: in gy, u (mask), x1 (mask), res -> out (GIN or G[src]), out1 (d_la: GS[l]) */
    GO_GFOLD,   /* GS[l] -> GF[l] */
    GO_GUNF,    /* GIN of e_la -> G[e_{l-1}b] */
    GO_GUPF,    /* GIN of d_la -> G[u_l] */
    GO_END,     /* the end of an inference / teacher forward: reads the taps kept for gnet_tap */
    GO_D2H,     /* in: a GP_HOST tensor -> its host copy (i: the tensor's key, gplan_key); aux: the first operation that overwrites its bytes */
    GO_H2D,     /* the host copy -> out (i: key); aux: the first operation that reads out */
    GO_IN       /* -> out: conv i's output (gp_call.skip), or a gradient G[i] / GS[l] (gin / gsin), put there by the caller */
};
typedef struct { int k, i; size_t bytes, off; int t0, t1; } gp_inst;
typedef struct { int op, i, sub, aux; int in[8], out[8]; } gp_op;   /* instance ids, -1: none; sub: GO_BWD of a split d_la, 1 the up part, 2 the skip part (0: whole) */
static inline int gplan_key(int k, int i) { return k == GT_UU ? REF_HEAD + i : i; }   /* host-copy key of A[i] / UU[l] */
enum { GP_MAXI = 1024, GP_MAXO = 1024 };
/* the call: train 0 = inference (all rows' head, probabilities), 1 = training; lev: -1 whole net (training: head and loss), 0..5:
   stop at d_lev (inference: the teacher; training: a stopped forward); taps: the levels whose gradients may be handed in (training);
   keep: the levels whose features must still be readable after the forward (gnet_tap); K: head rows of a training call;
   skip (inference): convs the forward does not compute; a computed conv that reads one gets it from the caller (GO_IN, filled
   before the run; alias: the instance takes no arena bytes, the caller points it elsewhere); out: convs whose outputs stay
   readable to the end; alias bit 0: the GO_IN conv outputs, bit 1: the GO_IN gradients.
   Training in z-slabs (r6 phase b): nob: convs the backward does not run (besides the skipped ones); gin: convs whose output gradient
   G[i] the caller hands in, gsin: levels whose skip gradient GS[l] it hands in (GO_IN); gout / gsout: the G[i] / GS[l] readable to
   the end of the run; wzr: the weight gradients count a range of output planes (wgrad_glob), whose chunks may be larger than the
   window's. A forward that skips the head has no loss: its backward starts at the gin gradients */
typedef struct { int n[3], train, lev, taps, keep, K; uint64_t skip, out; int alias, wzr; uint64_t nob, gin, gout; int gsin, gsout; } gp_call;
/* policy: mode of A[i] (i < REF_HEAD; u_l's entry is the mode of UU[l]) */
typedef struct { uint8_t a[REF_HEAD], split[5]; } gp_pol;   /* split[l]: d_la's backward-data as two convs, skip part then up part */
typedef struct gplan {
    gp_call c;
    int ni, no;
    gp_inst in[GP_MAXI];
    gp_op op[GP_MAXO];
    size_t peak;                  /* bytes of the planned instances (the arena beyond the fixed buffers) */
    size_t live;                  /* the most bytes alive at one operation (a lower bound of peak), at operation tlive */
    int tlive;
    double cost;                  /* forward convs run again by the backward, in multiply-adds per voxel of the window */
    size_t host, hoff[REF_HEAD + 6];   /* pinned host bytes of the GP_HOST copies; each key's offset there */
    size_t hmove;                 /* bytes copied each way per call (a tensor reloaded for several convs counts each time) */
    int bound;                    /* index of GO_BOUND (training) / GO_END, -1 none */
    int tap[6];                   /* instance of each level's feature that is alive at bound / end (-1: not readable) */
} gplan;
/* fills p; 0, or -1 (message on stderr) if the plan does not fit GP_MAXI / GP_MAXO */
int gplan_make(gplan *p, const ref *r, const gp_call *c, const gp_pol *pol);
/* bytes of an MX4 tensor of C channels on level l of window n (256-aligned), and of every instance kind */
size_t gplan_mxb(int C, const int n[3], int l);
size_t gplan_sbb(int C, const int n[3], int l);   /* bf16 planes of C channels (the tower's stream, NETSPEC 3), 256-aligned */
size_t gplan_bytes(const ref *r, const gp_call *c, int k, int i);
/* the time model of the ladder: per conv its forward time (ns, measured) and the host link's bytes per ns; nullptr conv: multiply-adds
   at GP_NS_MAC ns per multiply-add per voxel and GP_NS_BYTE ns per byte per voxel (the 5060 Ti at 480^3: forward convs 525 ms for
   544 kMAC/voxel over 110.6 Mvox; PCIe 5.0 x8 measured at about 25 GB/s); hmax: pinned host bytes available for GP_HOST copies */
typedef struct { const double *conv; double bw; size_t hmax; double rbd, rwg; } gp_cost;
#define GP_NS_MAC 8.7e-6
#define GP_NS_BYTE 0.04
/* backward-data and weight gradient time per conv as multiples of its forward (rbd, rwg; 0: these, the 5060 Ti at 480^3: bwd-data
   411 ms, wgrad prep + mm 1046 ms, forward 526 ms) */
#define GP_R_BD 0.78
#define GP_R_WG 2.0
double gplan_time(const gplan *, const ref *, const gp_cost *);   /* ns per call (conv: measured) or per voxel (model) added by the policy */
/* the ladder of policies: rung 0 stores everything; each further rung adds the group of tensors (gplan.c) that lowers the peak most
   per unit of time added. Returns the number of rungs (<= GP_RUNGS) */
enum { GP_RUNGS = 16 };
int gplan_ladder(const ref *r, const gp_call *c, const gp_cost *m, gp_pol *rung, int maxr);
const char *gplan_kind(int k);

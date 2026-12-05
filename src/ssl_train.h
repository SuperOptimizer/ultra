#pragma once
/* The self-distillation part of a training step (docs/SSL.md 1, 4a, 5): source places of the two-view loader (ssl_data.h) packed
   into arenas (arena.h), the teacher's forwards (net_gpu.h gteacher_fwd), the heads' targets and losses (ssl_head.h), the student's
   forwards with the tap gradients and the masked grey-level rows, each arena's gradient added to the step's sum (gnet_grad_accum).
   train.c owns the step around it: GA_BEGIN, its own target windows, ssl_train_step, GA_END, net_apply, ssl_train_after.
   Switches: cfg w_sd (DINO + iBOT + KoLeo through the taps at levels 5 and 3) and w_mgm (16 grey rows of the head at the masked
   voxels of the student's globals); with both 0 there is no self-distillation part (ssl_train_open returns nullptr). GPU only. */
#include "cfg.h"
#include "ckpt.h"
#include <stdint.h>

typedef struct ssl_train ssl_train;
typedef struct {
    double dino, ibot, mgm;   /* this step's sums over arenas (DINO includes w_koleo KoLeo) */
    int places, arenas, bad;  /* source places drawn, arenas run, draws refused or unreadable (replaced by the next draw) */
    double wait;              /* seconds the step waited for the loader */
    double vox;               /* voxels of the arenas run (forwards and backwards; teacher forwards not counted) */
    double mgm_vox;           /* what each loss averaged over: MGM masked voxels with a target, iBOT dense rows, DINO pairs, KoLeo tokens */
    int ibot_rows, dino_pairs, koleo_tok;
    int head_skips;
    double mgm1_raw, mgm1_after, mgm1_n;   /* mgm_d1: the d_1 tap gradient's sum of squares before and after the balancer, and its element count */
    double sp_s[3], sp_t[3];  /* d_3 features at the scored cells (student) and their mapped cells (teacher): across-token spread, RMS, arenas */           /* train.c: heads' steps skipped (ssl_train_after) */
} ssl_stats;

struct net;
/* out: the run directory (ssl.tsv, ssl_manifest.tsv); resume: the checkpoint the net was loaded from (after net_load), or nullptr:
   the heads and the loader's next draw come from it. nullptr when w_sd = w_mgm = 0 or on error (message on stderr) */
struct mon;   /* mon.h (monitor-2): the run's metrics stream, owned by train.c; nullptr: none */
ssl_train *ssl_train_open(const cfg *, struct net *, const char *out, const ckpt *resume, struct mon *);
/* the step's arenas, numbered k0, k0 + 1, ... in the step's rounding draws (step | k << 40, as train.c's windows); every arena's
   gradient is added with GA_ADD, so the caller has called GA_BEGIN. 0 ok, -1 the loader failed */
int  ssl_train_step(ssl_train *, uint64_t step, int k0, ssl_stats *);
/* after net_apply: the heads' optimiser step and EMA, the backbone teacher's EMA (w_sd) */
void ssl_train_snap(ssl_train *);   /* before net_apply: cfg upd_log's snapshot (nothing otherwise) */
int  ssl_train_after(ssl_train *);   /* 1: the heads' step was skipped (a non-finite head gradient) */
void ssl_train_log(ssl_train *, int step, const ssl_stats *sum, int nsteps, double sec);   /* a row of ssl.tsv (means over nsteps; sec: their wall time) */
/* the collapse monitors (ssl_head.h ssl_mon; docs/SSL.md 6: every cfg mon_every steps), a row of ssl_mon.tsv (the losses: means over the
   steps since the previous row, iBOT and MGM over the steps that had masked tokens); returns the trip bits (0: healthy;
   always 0 without w_sd). The counters restart at each call */
enum { SSL_MON_EVERY = 100 };
int  ssl_train_monitor(ssl_train *, int step);
/* after ssl_train_monitor: 1 when the watch's last ink probe is new and the best so far (its step and AUCs out): train.c then keeps
   the weights as ckpt-best.bin */
int  ssl_train_best(ssl_train *, int *step, double *auc, double *auc137);   /* the best AUC so far is in the checkpoint (ssl_train_save) and survives a resume */
void ssl_train_save(ssl_train *, ckpt *);   /* the heads (ssl_save) and the loader's next draw */
void ssl_train_close(ssl_train *);
size_t ssl_train_maxvox(const ssl_train *);   /* the arena budget in voxels */
/* ssl_toy.c (tests): the trainer on a fresh net (seed c->seed) with no loader, watch or files; one whole step on the caller's samples
   (GA_BEGIN .. GA_END, net_apply, ssl_train_after): 0 ok, 1 the step was skipped (non-finite), -1 failed; ssl_train_toy_step is declared
   in ssl_toy.c (ssld_sample is ssl_data.h's) */
ssl_train *ssl_train_toy_open(int dev, const cfg *, struct net **);
struct gnet *ssl_train_gnet(ssl_train *);
struct ssl *ssl_train_heads(ssl_train *);

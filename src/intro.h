#pragma once
/* Introspection of the device net at a cadence (cfg intro_every; docs/MONITOR.md): per conv of the U-Net, over the student arenas
   of one optimiser step,
     act_rms, act_zero, act_top, act_empty, act_nonfinite   its stored output a[i] (MX4, pre-activation): RMS of the decoded values
         over non-empty blocks; share of e2m1 codes that are 0 and that are the top code (|6|) among those blocks' values; share of
         blocks that are all zero (skipped cells, NETSPEC 5); blocks with a non-finite scale byte (0xFF)
     grad_rms, grad_zero, grad_top, grad_empty, grad_nonfinite   the same for the stored gradient dL/da[i] (NaN where none is stored)
     w_norm, g_norm, upd_ratio   |W_i| of the fp32 masters, |dL/dW_i| of the step's (summed) gradient, |W_i after - before| / |W_i|
   read through gnet's tensor hook (g->tap: a device sync per tensor, so only on introspection steps) and two downloads of the
   masters and one of the gradient. Teacher and inference forwards (g->fst 2) are not counted. Also the GPU time split of the last
   arena of each step outside introspection steps (the hook's syncs inflate those). Cost on a 5060 Ti: see docs/MONITOR.md. */
#include "net_gpu.h"
#include "mon.h"

enum { INTRO_NF = 13 };   /* fields per conv */
extern const char *const intro_field[INTRO_NF];
typedef struct intro intro;
intro *intro_open(gnet *);
void   intro_close(intro *);
void   intro_begin(intro *);          /* before the step's first arena: the hook on, counters zero */
void   intro_pre_apply(intro *);      /* after the step's gradient is complete (GA_END), before net_apply: masters and gradient down */
void   intro_post_apply(intro *);     /* after net_apply: masters down, the hook off */
void   intro_write(intro *, mon *, int step);   /* the "intro" record: per-conv arrays and the totals intro.w_norm / g_norm / upd_ratio */
/* after every step: the GPU ms of the step's last arena per class (kept from steps without the hook), into mon's "step" record */
void   intro_ms(intro *);
void   intro_put_ms(intro *, mon *);
/* per conv: [i][f] of the last intro_write (tests) */
const double *intro_vals(const intro *, int conv);
const char *intro_name(int conv);     /* e0a .. e5b, r1a .. r8b, u4 d4a d4b .. u0 d0a d0b, head */
int    intro_ncount(const intro *);   /* tensors counted since intro_begin (tests) */

/* device: statistics of an MX4 tensor of C channels on V cells, added into acc[6] (device doubles): blocks, empty blocks, zero codes,
   top codes, sum of squares of decoded values (non-empty blocks), blocks with a 0xFF scale */
#ifdef __cplusplus
extern "C" {
#endif
void intro_mxstat(const uint8_t *q, int C, size_t V, double *acc);
#ifdef __cplusplus
}
#endif

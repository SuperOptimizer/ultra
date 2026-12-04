#pragma once
#include <stddef.h>
#include <stdint.h>

/* Optimiser (NETSPEC 6-7): flat fp32 parameter and gradient arrays; a segment is one conv matrix or a run of other parameters. */
typedef struct { int matrix, co, k; size_t off, n; } opt_seg;      /* matrix: co x k weights at off (co <= k, both multiples of 16); else n values */
typedef struct opt opt;
enum { OM_QUINTIC, OM_PE, OM_ORC };   /* the matrices' polar map (opt_map; opt_k.h) */
opt   *opt_open(int kind, const opt_seg *seg, int nseg, size_t n, uint64_t seed);   /* 0 AdamW, 1 NorMuon, 2 adaptive Muon */
void   opt_lr(opt *, double lr);                 /* kinds 0 and 1: the step size (default 1e-3); kind 2: DoG's first step */
void   opt_map(opt *, int map);                  /* kinds 1, 2: the matrices' polar map (opt_k.h OM_*: 0 quintic, the default; 1 Polar Express; 2 orc) */
void   opt_orc_dc(opt *, float gain);            /* OM_ORC: orc's dc_gain (default 1: none) */
int    opt_step(opt *, float *p, const float *g, float *ema);   /* 1 stepped; 0 a non-finite gradient skipped the step (nothing changes) */
void   opt_close(opt *);
size_t opt_state(const opt *, void *buf);        /* serialise for the checkpoint (buf null: size only; a multiple of 4 bytes) */
void   opt_restore(opt *, const void *buf, size_t n);

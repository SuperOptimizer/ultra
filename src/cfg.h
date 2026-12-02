#pragma once
#include <stdint.h>

/* Run settings: one "key value" text file; unknown key = error. Serialised verbatim in every checkpoint (text). The network, its
   precision and the optimiser's constants are not configurable (NETSPEC); measured values (T_void, R_void, band, class weights) come
   from the samples. */
enum { CFG_SAMPLES = 64 };
typedef struct cfg {
    char *text;
    uint64_t seed;
    int steps, log_every, eval_every, ckpt_every, loaders;
    int arenas;                                               /* windows per optimiser step, their gradients summed (net_accum; default 1) */
    int eval_tiles;                                           /* at most so many evaluation tiles, spread evenly over the test samples' (0: all of them) */
    int opt;                                                  /* 0 AdamW, 1 NorMuon, 2 adaptive Muon (the paired first run): net_opt */
    int intro_every;                                          /* introspection (intro.h, docs/MONITOR.md) every this many steps; 0 off; default 500 */
    int rows;                                                 /* head rows K (ref.h's row groups): 3 (ink), 19, 21, 24 */
    int reserved;                                             /* `reserved allow` (1, the default: the whole-task phase) | `refuse` (0): data.h */
    int nsamples;
    /* sample PATH [train|test [Z0 Z1]]: with a z range (the sample's own voxels, Z1 exclusive; volume pairs only, docs/DATA.md 9) a train sample
       is trained on outside it and a test sample evaluated inside it; z1 <= z0: no range */
    struct { char *path; int test; int64_t z0, z1; } samples[CFG_SAMPLES];
} cfg;

cfg *cfg_parse(const char *text);    /* nullptr and a message on stderr on error */
cfg *cfg_load(const char *path);
void cfg_free(cfg *);

typedef struct net net;
void net_opt(net *, int kind);       /* NETSPEC 7: the optimiser kind (opt.h) of a net, set before net_load and the first step (net.c) */

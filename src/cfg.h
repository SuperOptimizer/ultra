#pragma once
#include <stddef.h>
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
    int opt_map;    /* opts 1, 2: the matrices' polar map (opt.h OM_*): 0 the quintic (default), 1 Polar Express, 2 orc's Fourier map: net_opt_map */
    int intro_every;                                          /* introspection (intro.h, docs/MONITOR.md) every this many steps; 0 off; default 500 */
    int spec_var;                                             /* A/B: spec variant bits emulated by weight masks (net_gpu.c gnet_pcv; 0: NETSPEC); kept in the checkpoint */
    int rows;                                                 /* head rows K (ref.h's row groups): 3 (ink), 19, 21, 24 */
    int reserved;                                             /* `reserved allow` (1, the default: the whole-task phase) | `refuse` (0): data.h */
    int ssl_views;                                            /* `ssl_views gpu` (1): the SSL views made on the device (ssl_views.h); `cpu` (0, the default) */
    /* self-distillation (docs/SSL.md 5; src/ssl_train.c): loss families 0 / 1 (the balancer sets their scale), source places of the
       two-view loader per step, its long-range draw every long_every draws (0: never; 512^3 training arenas need more than 16 GB) */
    int w_sd, w_mgm, w_tgt, places, long_every;
    int mon_every;                                            /* collapse monitors every this many steps (docs/SSL.md 6: 100) */
    int ssl_gq;                                               /* the global teacher queue (ssl_cfg gq): 0 off, -1 derived (K_g rows), else its length */
    int ssl_kg;                                               /* the global head's prototypes (ssl_cfg kg); 0: ssl_head's default */
    int ssl_global;                                           /* SSL globals' side (a multiple of 32, >= 64; 0: 224): box, locals, scoring edge and mask
                                                                 blocks follow in proportion (ssl_data.h ssld_scale) */
    int ssl_kd, ssl_dq_from;                                  /* the dense head's prototypes, the dense queue's first step (ssl_cfg kd, dq_from); 0 / -1: ssl_head's default */
    int mask_noise;                                           /* 1: the student's masked voxels are the fill plus noise of the view's own spread, not the constant fill (experiment) */
    int sd_terms, teacher_frozen;                             /* diagnostics: w_sd's terms (bit 0 DINO + KoLeo, bit 1 iBOT; 3); 1: no teacher EMA (backbone and heads) */
    int upd_log;                                              /* diagnostic: upd.tsv, the relative weight update of the first this many steps */
    int ibot_depth;                                           /* diagnostic: iBOT scores only masked tokens within this many tokens of an unmasked one (0: all) */
    int ibot_mode, ibot_nograd;                               /* diagnostics: iBOT rows 0 cross-view (spec), 1 same view (DINOv2), 2 cross-view unmasked, every mapped inner token, 3 same view unmasked (the pipeline's identity check); 1: no iBOT tap gradient */
    int trip_stop;                                            /* 1: a monitor trip ends the run (exit 3); 0: logged only (diagnostic arms) */
    char *ssl_roots, *corpus_root, *ssl_index, *ssl_norm, *ssl_eq, *ssl_exclude, *ssl_held;   /* ssl_data.h's ssld_opt; nullptr: its default */
    /* learning-quality records (ssl_watch.h): kind q every watch_every steps (0: off; default 500) on watch_draws held draws (default
       64); the probe records from the spec file `watch` (nullptr: no probe) */
    int watch_every, watch_draws;
    int recompute;            /* GPU training memory vs time (net_gpu.h gnet_recompute): rung of the ladder, -1 (default) the fastest that fits (with w_sd / w_mgm: the default policy until ssl_train sets gnet_budget) */
    int slab;                 /* GPU training in z-slabs (gnet_grad_slab): 0 (default) never, S > 0 slabs of S planes, -1 when the window does not fit whole in its least recompute rung (gnet_slab_plan). The per-conv intro statistics are not taken on slab windows */
    char *watch;
    int vic;            /* 1 (w_sd): the variance / correlation term on the taps d_5 and d_3 (ssl_aux.h): scale held where the run started, channels decorrelated */
    int ssl_balfade;    /* 1: the SSL balancer's fade cap (ssl_cfg.bal_fade); 0 (default): every slot balanced to RMS 1 */
    int dino_edge;      /* 1 (default): the global crops' DINO tokens (teacher and student) pool only cells at least the scoring edge (ssld_edge, whole
                           level-5 cells) from every face, as iBOT scores only such tokens; 0: every cell (before fix round 3). Locals pool every cell */
    int ssl_headnorm;   /* 1 (w_sd): the heads read LayerNorm(relu(tap)) per cell, DINOv2's normalised tokens (ssl_ln.h); KoLeo on the backbone's pooled token (ssl_koleo.h); 0: the stored pre-activation taps */
    int anchor_levels;  /* bits 1..5 (w_sd): the anchored-scale term on the decoder taps d_1 .. d_5 of those levels (ssl_anchor.h), levels below the
                           student's stop ignored; 0 (default): none; 62: every level */
    int mgm_d1;         /* 1 (w_mgm): MGM from a 1x1 head on d_1 instead of the head's grey rows at d_0; the student stops at d_1 (ssl_aux.h) */
    int eval_raw;       /* 1: each eval also scores the raw weights (eval_raw.tsv): the inference EMA averages the last ~1000 steps' weights */
    char *init;         /* `init CKPT`: start from that checkpoint's net weights only (step 0, a fresh optimiser; heads, teacher and loader state
                           ignored; a head of another row count keeps the rows both have): fine-tuning from a self-distillation run */
    int init_restd;     /* 1 (with init): before step 1 each conv's activation RMS (convs 0-42, on 2 training windows) is brought to this run's own
                           random initialisation's by its gain and bias, in forward order (LSUV; net_restd); the scales SSL training left are removed,
                           the learned directions kept */
    int head_warm;      /* N > 0: the first N steps move only the head (conv 43: the rest of the net is held), then a fresh optimiser on all of it */
    char *zarr_cache;   /* `zarr_cache DIR`: a disk cache for zarr arrays read over https (a group whose ct link is absent, data.c ct_open), capped at
                           half the free space of DIR at the first open, one budget for every array; nullptr: none */
    char *health_stop;   /* health rules (health.h ids, comma-separated) whose FAIL in the in-process check at each mon row stops the run (exit 4); nullptr:
                            "collapse,nonfinite" (without collapse when trip_stop is 0, whose arms continue through trips); "none": no stop */
    int resume_data_change;   /* 1: a resume may change the training data, head rows or target kinds (cfg_resume_check); 0 (default): refused */
    /* labelled voxels of a training sample within this many um of a test sample's labelled voxels on the same scan are taken out of its training
       targets (data.c, the test exclusion): the inference crop of NETSPEC 5 (2.5 mm) by default, the context one prediction of a test voxel
       reads and longer than the ink's spatial correlation (a letter); 0: the test voxels themselves (rounded out to the exclusion grid) */
    int test_margin_um;
    /* 1 (default): the held-out regions of holdout.c (the Paris4 slab) are kept out of every training sample, on their scan and, through the
       registration records, on the scroll's other scans, as a test sample's evaluation zone is; 0: not (a run that trains on everything) */
    int held_regions;
    unsigned tgt_kinds;                                       /* bit WK_* (wdesc.h) per target kind of tgt_kinds a,b,...; default ink */
    int nsamples;
    /* sample PATH [train|test [Z0 Z1]]: with a z range (the sample's own voxels, Z1 exclusive; volume pairs only, docs/DATA.md 9) a train sample
       is trained on outside it and a test sample evaluated inside it; z1 <= z0: no range */
    struct { char *path; int test; int64_t z0, z1; } samples[CFG_SAMPLES];
} cfg;

enum { CFG_TEST_MARGIN_UM = 500 };   /* user 2026-12-04: 0.5 mm (2.5 mm cost 50-60 % of some groups; 0 already removes every exact overlap) */
cfg *cfg_parse(const char *text);    /* nullptr and a message on stderr on error */
int cfg_resume_check(const char *old_text, const cfg *c, char *why, size_t n);   /* train.c: 1 when a resume would change the training data */
cfg *cfg_load(const char *path);
void cfg_free(cfg *);

typedef struct net net;
void net_opt(net *, int kind);       /* NETSPEC 7: the optimiser kind (opt.h) of a net, set before net_load and the first step (net.c) */
void net_opt_map(net *, int map);    /* the polar map (opt.h OM_*) of this optimiser and of every later net_opt (net.c) */

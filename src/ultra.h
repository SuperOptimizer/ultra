#pragma once
#include <stdint.h>
#include <stddef.h>
#include <pthread.h>
#include "gpu.h"
#ifdef __cplusplus
#define ULTRA_C extern "C"
#else
#define ULTRA_C
#endif

#include "cfg.h"
#include "ckpt.h"
typedef struct net net;                          /* NETSPEC 7 */
net   *net_open(int gpu, uint64_t seed);         /* gpu < 0: CPU reference; 3 head rows (the ink group) */
net   *net_open_k(int gpu, uint64_t seed, int K);   /* K head rows (ref.h: 3, 19, 21, 24, 32; cfg "rows") */
void   net_close(net *);
/* A/B spec variant bits (cfg spec_var, net_gpu.c gnet_pcv; GPU net only): set before the first step; net_load takes the checkpoint's
   (tensor "spec", absent: 0), net_save stores it */
int    net_spec(const net *);
void   net_set_spec(net *, int);
/* a checkpoint of another head row count (tensor "K"; none: 3) loads exactly into the rows both have (the row groups are separate
   softmaxes): ref_remap of "p" and "ema", the other rows keep this net's initialisation; its optimiser state (laid out for its own
   parameter count) is then not loaded and the optimiser starts afresh, which net_load says on stderr */
void   net_load(net *, const ckpt *);
void   net_eval_raw(net *, int raw);
void   net_set_seed(net *, uint64_t seed);   /* the run's seed after net_load brought a checkpoint's (cfg init) */   /* 1: inference uses the raw masters (not the EMA) until called with 0 (GPU nets) */
/* cfg init_restd (train.c): net_actrms, the RMS of each conv's stored pre-activation output (convs 0 .. 42, not the head) of the forward
   at the masters over nw windows; net_restd rescales each conv's gain and bias in forward order until that RMS is target's (LSUV),
   fac[43] the factors applied; the EMA becomes the masters. Returns the convs left off by more than 10 % */
void   net_actrms(net *, const uint8_t *const *ct, const int (*n)[3], int nw, double *rms);
int    net_restd(net *, const uint8_t *const *ct, const int (*n)[3], int nw, const double *target, double *fac);
/* cfg head_warm: phase 0 before net_apply holds the masters and EMA, 1 after it gives every parameter outside the head (conv 43)
   its held value back, 2 frees the hold; net_opt_fresh: a fresh optimiser of kind on the current masters (the warm-up's end) */
void   net_head_only(net *, int phase);
void   net_opt_fresh(net *, int kind);
/* what the net computes, stored in a checkpoint (tensor "net") and required by net_load: 2 = masked regions are skipped (NETSPEC 5) */
enum { NET_VERSION = 2 };
void   net_save(const net *, ckpt *);
/* forward + backward for one window; leaves the gradient in the net; returns the loss */
double net_grad(net *, const uint8_t *ct, const uint8_t *set, const uint8_t *weight, const int n[3], uint64_t step);
int    net_apply(net *);                         /* optimiser step + EMA on the stored gradient; 0: skipped (a non-finite gradient), 1: stepped */
/* several windows per step: op 0 begin, 1 add the gradient of the last net_grad to the sum, 2 end (net_apply then steps on the sum) */
void   net_accum(net *, int op);
void   net_infer(net *, const uint8_t *ct, const int n[3], uint8_t *prob);   /* K planes, round(255 p_k), EMA weights */
/* feature taps (docs/SSL.md 4d, src/feat.c): the forward of net_infer, then tensor k (0 bottleneck d_5: 192 channels on the 1/32
   grid; 1 d_3: 128 on 1/8; 2 d_0: 32 on 1/1), the tap of level net_feat_lev[k] (ref_tap; on the device gnet_tap), as fp32
   [cell][C] (the stored pre-activation fp4 values, 0 in masked cells) into f[k]; a nullptr f[k] is skipped */
enum { NET_FEATS = 3 };
extern const int net_feat_cv[NET_FEATS], net_feat_ch[NET_FEATS], net_feat_lev[NET_FEATS];
void   net_feat(net *, const uint8_t *ct, const int n[3], float *const f[NET_FEATS]);

/* a CT array and a target volume on its grid as a sample group of links (pair.c; docs/DATA.md 9); 0 / 1 and a message */
ULTRA_C int pair_make(const char *ct, const char *soft, const char *ct_tab, const char *soft_tab, const char *out, const char *source, const char *teacher, double um,
                      int level, const char *cov, int nocov, int saw);
/* an attributes object that says it saw reserved data: "saw_reserved" true or non-zero at its top level or in a "teacher" object (pair.c) */
ULTRA_C int pair_attrs_saw(const struct json *a);

/* Registries: entries are collected by the linker into sections, no central table.
   ULTRA_TEST(name) after "int test_name(void)" (0 = pass); ULTRA_CMD(name, fn, "help") with "int fn(int argc, char **argv)":
   argv[0] is the subcommand, the rest are "--key value" pairs the command parses itself and rejects when unknown.
   A test returns ULTRA_SKIP when what it needs is absent (no GPU, no input file); it prints why on one line first. */
#define ULTRA_SKIP 77
ULTRA_C int ultra_threads(void);   /* worker threads: affinity mask and cgroup CPU quota, not the host's CPU count (threads.c) */
/* pthread_create, or a message naming what (the caller) and abort: a worker that was never started would leave its share of the work
   undone and the join on its id undefined (threads.c) */
ULTRA_C void ultra_spawn(pthread_t *t, void *(*fn)(void *), void *arg, const char *what);
/* loader threads from a cfg's `loaders`: > 0 as given (with a warning naming who when above ultra_threads); 0, the default, a third of
   ultra_threads, 1 to ULTRA_LOADERS_MAX (threads.c) */
enum { ULTRA_LOADERS_MAX = 16 };
ULTRA_C int ultra_loaders(int cfg_loaders, const char *who);
typedef struct { const char *name; int (*fn)(void); } ultra_test;
typedef struct { const char *name; int (*fn)(int, char **); const char *help; } ultra_cmd;
#define ULTRA_TEST(n) \
    __attribute__((used, section("ultra_tests"))) static const ultra_test ultra_test_##n = {#n, test_##n}
#define ULTRA_CMD(n, f, h) \
    __attribute__((used, section("ultra_cmds"))) static const ultra_cmd ultra_cmd_##n = {#n, f, h}

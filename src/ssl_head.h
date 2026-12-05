#pragma once
/* Self-distillation heads and losses (docs/SSL.md 1, 2, 4c): everything of the DINO-type objective that lives after the backbone's
   two feature taps, plus the masked grey-level (MGM) row group and the gradient balancer. The backbone is not touched: the heads read
   fp32 taps and hand fp32 gradients back.

   Taps (agreed with the device step, net_gpu): fp32, channels-last t[V_l][C], v = (z H + y) W + x on the level's grid, the DECODED
   STORED tensor (pre-activation): level 5 = the bottleneck m (conv 27's output, C = cg = 192), level 3 = d_3 (conv 33's output,
   C = cd = 128). A tap gradient has the tap's shape, is dL/d(stored value), is OVERWRITTEN whole by the call that takes it (zeros
   where the loss has no gradient) and is already multiplied by the balancer's scale; the backbone adds it to its own gradient of
   that tensor before the one stochastic rounding. With gpu >= 0 every tap, mask, logit and gradient pointer is a device pointer of
   that GPU (the caller's current device); index lists, boxes and tokens are always host arrays.

   Heads (fp32 masters, not part of the backbone), global and dense alike:
     x -> W1 x + b1 -> gelu -> W2 . + b2 -> gelu -> W3 . + b3 = y -> z = y / |y| -> logits l_k = z . (V_k / |V_k|)
   x: the global token (the mean of the bottleneck over the non-masked cells of a crop's box) or one d_3 cell; widths
   c -> hid -> hid -> emb, K prototypes (V: weight-normed, gain fixed at 1). The teacher's heads are the EMA of the student's.
   Flat parameters: the global head then the dense head, each W1[hid][c], b1[hid], W2[hid][hid], b2[hid], W3[emb][hid], b3[emb], V[K][emb].

   One optimiser step (the student loss is separable per arena once the teacher's targets exist: no gradient cache):
     ssl_begin(step, npair, nkoleo)
     per teacher arena:   ssl_teacher_global(...), ssl_teacher_dense(...)
     ssl_teacher_end()    global targets softmax((l - centre) / tt) (DINO centring); dense targets by Sinkhorn-Knopp over all rows
                          of the step plus, once it is full and from step dq_from on, the queue of earlier steps' teacher rows
     per student arena, between the backbone's forward and backward:  ssl_student_global(...), ssl_student_dense(...), ssl_mgm(...)
     ssl_apply()          the heads' own optimiser step, the heads' teacher EMA, the centre, the KoLeo and dense queues
   Losses:
     DINO   sum over (student token, teacher slot) pairs of -sum_k q_k log softmax(l / ts)_k, divided by npair
     KoLeo  -log(d + 1e-8), d the distance of a token's unit embedding z to its nearest neighbour among the queue (the last `queue`
            embeddings of earlier steps, detached) and the call's tokens of other places; mean over nkoleo tokens, weight w_koleo.
            It enters the backbone through the same tap as DINO, so the two share one balancer slot and keep upstream's 1 : 0.1
     iBOT   -sum_k Q[row]_k log softmax(l / ts)_k per dense token, divided by the rows of the step
     MGM    cross-entropy of 16 grey bins (target >> 4) at the SSL-masked voxels of a window, mean over those voxels
   Balancer: each loss's gradient is rescaled where it enters the backbone to RMS 1 over that tensor's elements, its mean square
   tracked by a bias-corrected EMA (0.99, Adam's beta2: no new constant). The heads' own parameter gradient is not rescaled.
   Optimiser of the heads: their own instance of opt.h / gopt.h, every tensor an Adam segment (ssl_head.c says why). */
#include <stddef.h>
#include <stdint.h>
#include "ckpt.h"
#ifdef __cplusplus
extern "C" {
#endif

/* balancer slots (one owner of this list: ssl_head; add new slots at the end): global tap, dense tap, MGM rows, ink rows, the
   void loss (planned), the geometry rows 24-31 (ssl_geom), the cross-scan dense and global losses, the relative position (ssl_rel);
   9 .. 15 free */
enum { SSL_GLOBAL, SSL_DENSE, SSL_MGM, SSL_INK, SSL_VOID, SSL_GEOM, SSL_XDENSE, SSL_XGLOBAL, SSL_REL, SSL_NL = 16 };
enum { SSL_BINS = 16 };                                /* grey bins of the MGM row group */
/* the global teacher queue's derived length, SSL_GQ_F x kg rounded up to 16 (test sslgq: the factor at which the global targets'
   usage holds with few global tokens a step) */
#define SSL_GQ_F 1.0
enum { SSL_MAXID = 256 };                              /* crop ids of ssl_mgm_ids: a u8 plane */
/* the uninformative-target trip (ssl_mon un_g / un_d): margins as fractions of log K, and the reads in a row. From sslunin (a
   healthy run against a collapsed teacher, 6 reads each): target entropy / log K at most 0.785 healthy, at least 0.9967 collapsed
   after its first read; student loss / log K at most 0.860 healthy, at least 1.000 collapsed. Each threshold is the middle of its
   gap (0.891, 0.930). At the real size the learnable side sits higher: ssl-a-2's ibotfit (frozen diverse teacher) gives targets
   7.89 of log 8192 = 9.01 (0.876) at 1,024 x 8,192 and 5.19 of 6.24 (0.832) at 256 x 512, its student loss 0.845. The target
   threshold is the middle between 0.876 and the collapsed 0.9967: 0.936. The collapsed teacher crosses within 2 reads, so 3 in a
   row trip it by the fourth read while one odd read does not. sslunin checks that the thresholds stay inside its measured gaps */
#define SSL_UN_T 0.064
#define SSL_UN_L 0.07
enum { SSL_UN_READS = 3 };

/* "U" upstream's value, "D" derived, "M" to be measured (docs/SSL.md): the M values are the spec's starting values */
typedef struct {
    int cg, cd;            /* tap widths: 192 (bottleneck), 128 (d_3) */
    int hid, emb;          /* 2048, 256 (U) */
    int kg, kd;            /* prototypes: 4096 global, 8192 dense (D, M by usage entropy) */
    int max_slot;          /* capacity of a step: teacher global tokens (slots) */
    int max_tok;           /*   student global tokens of one call */
    int max_row;           /*   dense teacher rows of a step = dense student tokens (16,384: D) */
    int queue;             /* KoLeo queue length: 256 */
    int sk_iters;          /* Sinkhorn-Knopp iterations: 3 (U); 0: a plain softmax (ablation) */
    int dq;                /* dense Sinkhorn queue: the teacher's unit embeddings of the last dq dense rows join Sinkhorn as further
                              rows (scored against the current prototypes, targets taken for the current rows only): 16,384
                              (docs/SSL.md, changes 1; SwAV's small-batch device); 0: none. Device: a multiple of 16 up to 65,535 */
    int dq_from;           /* the queue is used from this step on, and only once full: 5,000 */
    int gq;                /* global teacher queue: the teacher's unit global embeddings of the last gq global teacher tokens join
                              the global head's Sinkhorn (which then replaces centring), scored against the current prototypes, once
                              the queue is full and from step gq_from. < 0: derived, SSL_GQ_F x kg rows (Sinkhorn's equipartition
                              needs at least kg rows; ssl_gq_len says the length chosen); 0: none, centring alone (the default until
                              the measurements decide) */
    int gq_from;           /* 0 */
    int tt_steps;          /* teacher temperature tt0 -> tt1 over this many steps: 37,500 (U) */
    float ts, tt0, tt1;    /* student temperature 0.1; teacher 0.04 -> 0.07 (U) */
    float centre;          /* EMA of the global teacher logits: 0.9 (DINO v1); < 0: no centring (ablation) */
    float ema;             /* teacher EMA of the heads: 0.994 (U; M by the agreement curve) */
    float w_koleo;         /* 0.1 (U), relative to DINO inside the global slot */
    int opt;               /* the heads' optimiser kind (opt.h): 0 */
    float lr;              /* its step size (kind 0) or first step (kind 2): 1e-3, opt.h's default */
    int balance;           /* 1; 0: every scale is 1 (the gradient tests) */
    int bal_fade;          /* 1: the balancer's fade cap (ssl_head.c bal_guards: a slot fading faster than the median slot keeps its fade);
                              0 (default until the pretraining-fix test judges it): every slot to RMS 1 */
    int bal_step;          /* 0: each call's mean square updates its slot's EMA (one call per slot a step); 1: a slot's calls of one step
                              (e.g. DINO + KoLeo of the global and the local arenas) are summed, the EMA takes the step's combined mean
                              square at the next ssl_begin, and every call of a step gets the scale of the EMA so far: the step's whole
                              contribution at the entry tensors has RMS 1 (the trainer sets 1). The scale lags a step: a slot's first
                              step, with the EMA empty, scales by its calls so far (the first call alone, then the running sum), so the
                              first step's calls are balanced only approximately. Every slot goes through it (DINO / KoLeo, iBOT, MGM,
                              the row groups of ssl_rows_ce). The fold is at ssl_begin (MGM-only runs never call ssl_apply): a
                              checkpoint between steps loses nothing; one taken inside a step would miss that step's sum, and the
                              trainer saves only between steps. ssl_mon rms then is the previous step's combined raw RMS, no longer the
                              last call's */
    int ln;                /* 1: the trainer hands the heads LayerNorm(relu(tap)) per cell (cfg ssl_headnorm, ssl_ln.h), not the stored taps: readers
                              that pool taps themselves (the watch, the drift crops) do the same. ssl_head itself does not look at it */
    int rel;               /* 1: the heads' step is derived from the backbone's (ssl_rel): each head tensor moves by r x its RMS (a bias
                              by r x its layer matrix's RMS) along the optimiser's direction, lr unused; 0: the optimiser at lr (tests) */
} ssl_cfg;
ssl_cfg ssl_defaults(void);
static inline int ssl_gq_resolve(const ssl_cfg *c) { return c->gq >= 0 ? c->gq : ((int)(SSL_GQ_F * c->kg) + 15) / 16 * 16; }

/* a student global-head token: the level-5 cells {z0, y0, x0, dz, dy, dx} of one crop in the arena; the teacher slots it is scored
   against (-1: none; a global crop: the other view's slot, a local crop: both); its source place (KoLeo never pairs two tokens of
   one place); koleo: 1 for a global crop (U applies KoLeo to global crops only) */
typedef struct { int box[6], tgt[2], place, koleo; } ssl_tok;

typedef struct ssl ssl;
ssl   *ssl_open(const ssl_cfg *, int gpu, uint64_t seed);   /* gpu < 0: the CPU reference (double arithmetic on the fp32 masters) */
void   ssl_close(ssl *);
size_t ssl_bytes(const ssl_cfg *);                          /* device bytes of ssl_open(gpu >= 0) */

void   ssl_begin(ssl *, uint64_t step, int npair, int nkoleo);
/* nb crops of a teacher arena: their global tokens go to slots slot0 .. slot0 + nb - 1. mk5: the level-5 skip mask (a byte per cell,
   non-zero = masked) or nullptr; n5: the level-5 grid */
void   ssl_teacher_global(ssl *, const float *tap5, const uint8_t *mk5, const int n5[3], const int (*box)[6], int nb, int slot0);
/* n d_3 cells (linear indices on the level-3 grid of this arena) of the teacher become dense rows row0 .. row0 + n - 1 */
void   ssl_teacher_dense(ssl *, const float *tap3, const int32_t *cell, int n, int row0);
void   ssl_teacher_end(ssl *);
/* returns DINO + w_koleo KoLeo of this call's tokens (already divided by npair / nkoleo); gtap5 [V5][cg] is overwritten */
double ssl_student_global(ssl *, const float *tap5, const uint8_t *mk5, const int n5[3], const ssl_tok *tok, int nt, float *gtap5);
/* n masked d_3 cells of a student arena, cell[i] scored against the teacher's dense row row[i] (the same physical place in the other
   view); returns iBOT of these tokens (divided by the rows of the step); gtap3 [V3][cd] is overwritten. Cells are distinct */
double ssl_student_dense(ssl *, const float *tap3, size_t V3, const int32_t *cell, const int32_t *row, int n, float *gtap3);
/* MGM: lg = the 16 grey rows of the full-resolution logits, planes [16][V]; target = the undegraded window (0 = no data: no loss);
   mask non-zero = SSL-masked voxel. g [16][V] = dL/dlg (may be lg itself). scale nullptr: g is multiplied by the balancer's scale;
   else g is left unscaled and *scale is that scale (for a caller that packs several row groups in one pass). Needs no head and no
   teacher: it works with every other loss switched off */
double ssl_mgm(ssl *, const float *lg, const uint8_t *target, const uint8_t *mask, size_t V, float *g, float *scale);
/* a class-set row group of the head (NETSPEC 4's loss on nr <= 8 rows; the ink group {void, papyrus, ink} is one): lg = its nr fp32
   logit planes [nr][V] (the head's planes from its first row on), set bit k = row k allowed, wt the u8 weight (0: no loss),
   loss = sum w (-log sum_{k in S} p_k) / max(sum w, 1), the softmax over the group's rows only. With the loader's soft-target draw
   (a band voxel's set drawn ink with probability p, else papyrus) its expectation is the weighted soft cross-entropy. g [nr][V] =
   dL/dlg (may be lg itself); slot: the loss's balancer slot (3 .. 7; ink 3); scale as ssl_mgm's. A weighted voxel whose set holds
   none of the rows is a labelling error: the loss is refused (returned infinite by its bits), that voxel's gradient 0, as setloss */
double ssl_rows_ce(ssl *, int slot, const float *lg, int nr, const uint8_t *set, const uint8_t *wt, size_t V, float *g, float *scale);
/* fp32 gradient planes g [K][V] of the head's first K <= 32 rows, row k times scale[k] (the row groups' balancer scales), -> the MX4
   logit gradient gz (32 channels, rows >= K zero; ref.h's layout), exact stochastic rounding with seed, key v 4 + word: what
   elem.h's setloss writes for the class-set loss, for a head whose losses come as fp32 planes (MGM, the target row groups) */
void   ssl_gz_pack(ssl *, const float *g, int K, const float *scale, size_t V, uint32_t seed, uint8_t *gz);
/* The head's losses in an SSL run, on fp32 logit planes [K][V] (the CPU reference's; the device's fp16 gnet_logits go through ssl_head_rows16), K the run's head rows,
   ref.h's row groups: the ink group (rows 0-2) by ssl_rows_ce in balancer slot SSL_INK, with K >= 19 the grey group (rows 3-18) by
   ssl_mgm (slot SSL_MGM); rows of later groups (surface, fibre) get a zero gradient until their losses exist. The planes are
   overwritten by the gradient, zeroed at skipped voxels (skip: the level-0 skip mask, non-zero = skipped, gnet_tap_mask; nullptr:
   none) and packed with each group's balancer scale by ssl_gz_pack into gz (gnet_gz) with seed (gnet_bwd's own: mx_seed(run, step,
   44, 1)). set / wt: ink class sets and weights (gnet's g->set, g->wt; nullptr: no ink loss in this arena); target / mask: ssl_mgm's
   (nullptr: no MGM). loss[0] ink, loss[1] MGM (0 when off). With K = 3, ink only and the balancer off, gz is setloss's.
   With K = 32 and geometry targets set by ssl_head_geom, rows 24-31 take sgeo_loss (balancer slot SSL_GEOM; mask: the same SSL mask,
   which weights the visible voxels; its loss in sgeo_monitor) */
/* ssl_head_rows16: the same on the device, on the net's fp16 logit planes (gnet_logits; lg16.h) left as they are: two passes (the
   losses and their gradients' sums of squares, the balancer, then the gradients again times the scales, packed into gz), no fp32
   gradient planes; the geometry rows (K = 32) through an fp32 scratch of 8 rows. Device ssl only; the same results as ssl_head_rows
   on the logits widened to fp32 */
void   ssl_head_rows16(ssl *, const uint16_t *lg, int K, const uint8_t *set, const uint8_t *wt, const uint8_t *target, const uint8_t *mask,
                       const uint8_t *skip, size_t V, uint32_t seed, uint8_t *gz, double loss[2]);
/* the same with MGM's balancer scale times wm (the trainer's share of an arena in the step's MGM); ssl_mgm_ids' sums as ssl_mgm */
void   ssl_head_rows16w(ssl *, const uint16_t *lg, int K, const uint8_t *set, const uint8_t *wt, const uint8_t *target, const uint8_t *mask,
                        const uint8_t *skip, size_t V, uint32_t seed, uint8_t *gz, double loss[2], double wm);
void   ssl_head_rows(ssl *, float *lg, int K, const uint8_t *set, const uint8_t *wt, const uint8_t *target, const uint8_t *mask,
                     const uint8_t *skip, size_t V, uint32_t seed, uint8_t *gz, double loss[2]);
/* Per-token losses of the last student call, for the per-source breakdown (docs/SSL.md monitors; scan-identity shortcut). head 0:
   out[2 i] = DINO of token i of the last ssl_student_global call (summed over its teacher slots, not divided by npair; 0 for a token
   with no slot), out[2 i + 1] = its KoLeo -log(d + 1e-8) (not weighted, not divided by nkoleo; 0 when it has none). head 1: out[i] =
   iBOT of token i of the last ssl_student_dense call (not divided by the step's rows). Host array; returns the token count
   (0 before any call). The step's losses are these sums over the step's calls divided as the call's own return value says */
int    ssl_tok_losses(ssl *, int head, double *out);
/* Cross-scan consistency (docs/SSL.md): the student calls that follow use balancer slots global / dense, ssl_student_slots(s,
   SSL_XGLOBAL, SSL_XDENSE) around the calls of a two-scan pair (the teacher on one scan's view, the student on the other's, every
   valid overlap token, the global token over the overlap box), ssl_student_slots(s, SSL_GLOBAL, SSL_DENSE) after. The heads,
   prototypes and the step's Sinkhorn are the same; only the balancer and the monitors (loss[4], loss[5], agree_x) keep the pair
   apart. ssl_begin restores the default */
void   ssl_student_slots(ssl *, int global, int dense);
/* the geometry rows' targets for the following ssl_head_rows calls (ssl_geom.h): q the loss state, tgt [8][V] and wt [4][V] of
   sgeo_targets for the arena (device pointers on a device ssl); tgt nullptr: none. The arrays must live until the call that reads them */
struct sgeo;
void   ssl_head_geom(ssl *, struct sgeo *q, const float *tgt, const float *wt);
/* MGM by crop: id (a u8 plane [V] like ssl_mgm's mask, on the device for a device ssl; nullptr: off) is read by the following
   ssl_mgm calls, which then keep per id the sum of their voxels' -log p and their count (zeroed at each call). ssl_mgm_id_sums
   gives those of the last call: sum[SSL_MAXID], cnt[SSL_MAXID] (host). The id plane must live until the call that reads it */
void   ssl_mgm_ids(ssl *, const uint8_t *id);
void   ssl_mgm_id_sums(ssl *, double *sum, double *cnt);
/* the backbone's relative update of this step (||dW|| / ||W||, its optimiser's, e.g. the median over its matrices): the heads' next
   ssl_apply moves each head tensor by r x RMS (rel = 1). r is the backbone's MEDIAN per-tensor relative update of the same step.
   Without a positive r for the step the heads do not step (nor their teacher), and ssl_mon.norel counts it.
   Derived, no step-size constant: at lr 1e-3 the heads' Adam moved W1 .. W3 5.7 % a step against the backbone's 2e-4 and pulled the
   dense head to the marginal (ssl-a-2's desk arms, 2026-12-02) */
void   ssl_rel(ssl *, double r);
int    ssl_gq_len(const ssl *);                           /* the global teacher queue's length in use (0: none); the trainer logs it */
int    ssl_hold(const ssl *, int head);                   /* 1: head 0 (global) / 1 (dense) is held by the uninformative guard */
int    ssl_apply(ssl *);                                    /* 0: a non-finite head gradient, nothing changed */

/* the balancer's scale of loss `slot` for a gradient of sum of squares sumsq over nelem elements (updates its EMA); also for the
   target losses' slots */
float  ssl_balance(ssl *, int slot, double sumsq, size_t nelem);

/* Monitors (docs/SSL.md 6), read by the trainer every 100 steps; the usage and agreement counters restart at each read */
typedef struct {
    double emb_std;        /* mean per-dimension standard deviation of the queue's unit embeddings x sqrt(emb): 1 = isotropic */
    double ent_g, ent_d;   /* entropy of the prototype usage (argmax of the raw teacher logits) since the last read, in nats */
    double ent_g_max, ent_d_max;   /* log min(K, samples): what the entropy can reach */
    double ent_g_t, ent_d_t;       /* the usage entropy of the TARGETS (argmax of the centred global logits, of Q after Sinkhorn):
                                      what centring and Sinkhorn spread; the trip bits 1 / 2 read these */
    double tent_g, tent_d;         /* the targets' mean per-row entropy since the last read (global softmax after centring, dense Q
                                      after Sinkhorn), in nats; log K is uniform targets, which teach nothing */
    long   held_g, held_d;         /* steps since the last read in which the head was held (ssl_hold: its optimiser step and
                                      teacher EMA skipped while its targets teach nothing) */
    long   norel;                  /* steps since the last read that had no ssl_rel r with rel on: the heads did not step (a trainer
                                      that forgot ssl_rel; health warns) */
    int    probe_g, probe_d;       /* 1: the next read is the head's release probe (free after SSL_UN_READS held reads) */
    int    un_g, un_d;             /* consecutive reads with the targets within SSL_UN_T of log K AND the head's student loss (last
                                      step's DINO / iBOT) within SSL_UN_L of log K: trip bits 4 / 5 at SSL_UN_READS */
    double ent_g_tv, ent_d_tv;     /* the same variance (below) of the targets' usage, for ent_g_t / ent_d_t */
    int    k_g, k_d;               /* the prototypes K of the two heads (log K: uniform targets) */
    double ent_g_v, ent_d_v;       /* variance of the surprisal under the empirical usage, sum p (log p)^2 - H^2: the plug-in
                                      entropy's standard error is about sqrt(v / n) (delta method) */
    long   n_g, n_d;
    double agree;          /* student argmax = target argmax, share of the dense tokens since the last read */
    double koleo_nn;       /* mean nearest-neighbour distance of the KoLeo tokens since the last read */
    long   koleo_clip;     /* KoLeo rows whose neighbour sat closer than SSL_KOLEO_FLOOR (2^-11) since the last read */
    long   koleo_n;        /* KoLeo rows since the last read (those with a neighbour: koleo_clip's and koleo_nn's denominator) */
    long   tok_empty;      /* student global tokens pooled over no cell (an all-skip crop box) since the last read: no KoLeo, not queued */
    double rms[SSL_NL];    /* each loss's last raw gradient RMS at its entry tensor (before the balancer) */
    double rms_after[SSL_NL];   /* bal_step: the combined RMS after the balancer per slot over all its calls of the steps since the last read
                              (global: its global and local arenas; MGM: its arenas, before the trainer's share weights); 1 by design; 0: none */
    double scale[SSL_NL];  /* the scale the balancer last applied to it (rms x scale: the RMS that reached the backbone; 0: the slot
                              has had no gradient yet; 1 with the balancer off) */
    double loss[6];        /* the last step's DINO, KoLeo, iBOT, MGM, cross-scan DINO (global over the overlap), cross-scan iBOT */
    double agree_x;        /* student argmax = target argmax on the cross-scan dense tokens since the last read */
    int    trip;           /* bit 0: emb_std < 0.1; 1 / 2: ent_g_t / ent_d_t (the targets' usage) below half the maximum; 3: agreement above 0.95 (fingerprints);
                              4 / 5: global / dense targets teach nothing (un_g / un_d) */
} ssl_mon;
void   ssl_monitor(ssl *, ssl_mon *);

void   ssl_save(ssl *, ckpt *);          /* tensors ssl_p, ssl_t, ssl_opt, ssl_state */
void   ssl_load(ssl *, const ckpt *);
/* the host's copies (downloaded from the device first): masters, teacher, the gradient sum since ssl_begin; np values each */
size_t ssl_np(const ssl *);
float *ssl_params(ssl *);
float *ssl_teacher(ssl *);
const float *ssl_grads(ssl *);
void   ssl_sync(ssl *);                  /* host masters, teacher and dense queue -> device (after writing through ssl_params / ssl_teacher
                                            or into the dense queue, ssl_head_k.h's dqz, dqn, dqpos) */
/* the unit embeddings z [n][emb] of n head inputs x [n][c] (head 0: global tokens, c = cg; 1: d_3 cells, c = cd) under the
   student's (teacher 0) or the teacher's weights; host arrays on both paths. For probes and the tests */
void   ssl_embed(ssl *, int head, int teacher, const float *x, int n, float *z);
/* the dense targets Q [rows][kd] of the step (after ssl_teacher_end), copied to the host: the tests' view of Sinkhorn */
int    ssl_targets(ssl *, float *q);
#ifdef __cplusplus
}
#endif

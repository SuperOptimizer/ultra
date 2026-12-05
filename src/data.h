#pragma once
#include "ultra.h"
#include "wdesc.h"
#include <stdio.h>

/* Training samples, targets (NETSPEC 4) and the sampler (NETSPEC 5). Windows are read on demand from the sample's zarr arrays; what needs a
   pass over a whole sample (kind counts per 32^3 block, the evaluation tiles of a test sample) is computed once by a streaming pass and cached
   beside the sample ("X.zarr" -> "X.sampler", or "X.test.sampler" for a test sample; rebuilt when the sample or the target parameters change). docs/DATA.md section 6.
   Sample group attributes read here (as written by `ultra label`, `ultra target` and `ultra audit`, docs/LABEL.md):
     source_url     required: the CT volume the sample was cut from (names the scroll and volume; the object is the path part before /volumes/)
     box_level0     required: [[z0, z1], [y0, y1], [x0, x1]], the sample's box in level-0 voxels of that volume, z1 exclusive
     void_below, void_radius, band   required: T_void, R_void (voxels) and the label band [lo, hi] (whole voxels below the face, inclusive)
     scan_air, scan_papyrus, scan_noise, scan_blur   required: the scan's measured levels and sigmas (ultra norm), for the augmentation
     voxel_size_um, labelled_mm2     shown in TRAINING_DATA.md
     soft_fine      optional: the teacher's probability volume of a soft sample (ultra xfer writes it), shown in TRAINING_DATA.md
   A group may hold a fourth array, soft (ultra xfer; docs/DATA.md 7): 0 = no target, b = 1..255 the ink probability (b - 1) / 254. On a band
   voxel (live CT, depth within the label band) with b != 0 the training target is that probability, whatever the ink array says: the voxel is
   {ink} with probability p and {papyrus} otherwise, drawn per window (data_targets), and it counts p towards ink and 1 - p towards papyrus
   in the class weights and the sampler. Everywhere else, and in evaluation, the kinds below stand.
   Per voxel a target kind: */
enum {
    T_IGN,     /* weight 0: mask (CT 0), or CT < T_void within R_void of material and not in the band */
    T_VOID,    /* CT < T_void farther than R_void from material (CT >= T_void): S = {void} */
    T_PAP,     /* labelled band, no ink: S = {papyrus} */
    T_INK,     /* labelled band, ink: S = {ink} */
    T_MAT,     /* other material: S = {papyrus, ink} */
    T_OUT,     /* in a window: outside the zone it may use (training: a test sample; evaluation: a training sample) */
    T_N
};
enum { WIN = 512 };   /* the training window side (NETSPEC 5); tests pass a smaller multiple of 32 to data_open */

/* training windows: ct (intensity-augmented), set (bit k = class k; 7 where the weight is 0) and weight. evaluation windows: the inference
   crop (288 voxels at 8.64 um, 264 at 9.362 um; at most the training window) zero-padded to a multiple of 32: ct, kind (T_*), the
   sample's ink and dep (128 / 0 outside the zone) and, of a sample that has them, its soft targets (0 = none) */
typedef struct {
    int n[3], sample;
    uint8_t *ct, *set, *wt, *kind, *ink, *dep, *soft;
} win;
void win_free(win *);

typedef struct data data;
/* window n; nullptr (message on stderr) on any error, a sample refused by the guard, or when the process would leave less than 16 GB of
   MemAvailable to the machine */
data *data_open(const cfg *, const int n[3]);
int data_loaders(const data *);
/* the host RAM this process may still take: MemAvailable less the 16 GB the machine keeps, or its control group's headroom when that is less;
   -1 when neither can be read (other loaders size themselves from it: ssl_train's) */
int64_t data_host_room(void);   /* loader threads: the cfg's `loaders`, or derived from the cores and host RAM when it is 0 */
void data_close(data *);
/* the evaluation guard: nonzero (and why) if source names one of the 13 evaluation scrolls and box reaches its reserved z range, or has no box.
   Under the reserved switch's ALLOW it refuses nothing and marks the run instead (data_saw_mark). */
int data_guard(const char *source, const double box[6] /* z0 z1 y0 y1 x0 x1 */, char *why, size_t n);
/* ---- the reserved switch ----
   REFUSE (the process default): data_guard, norm_z_limit and norm_read refuse whatever reaches a reserved range (the top-z third of the 13 Grand
   Prize volumes, docs/DATA.md 1). ALLOW (training's cfg default, `reserved allow`): nothing is refused; whatever REFUSE would have refused in
   training data marks the process's saw-reserved flag, which goes into every checkpoint (header "saw_reserved 1") and run.json. Tools other than
   training stay REFUSE unless their caller sets the mode. */
int data_reserved_hit(const char *source, const double box[6], char *why, size_t n);   /* would REFUSE refuse this; any mode, marks nothing */
void data_reserved_set(int allow);
int data_reserved_allow(void);
void data_saw_mark(const char *why);   /* the run saw reserved data (the first time: a line on stderr) */
void data_saw_reset(void);             /* tests */
int reserved_saw(void);                /* 1 once anything in this process saw reserved data, the init checkpoint's flag included */
/* a trainer's start: the mode from c->reserved, the loud line on stdout (and in metrics.jsonl when m), and init_saw (the init or resume
   checkpoint's header value "saw_reserved", nullptr if none): refused (nonzero, a message) under REFUSE, marked under ALLOW. Call it before
   opening any data (the loaders' limits follow the mode). */
typedef struct mon mon;
int reserved_begin(const cfg *c, const char *init_saw, mon *m);
const double *data_class_weight(const data *);       /* T_N weights, T_IGN 0, the rarest kind 255 (inverse frequency in the training zones) */
const double *data_kind_count(const data *);         /* T_N voxel counts in the training zones (a soft voxel: p ink, 1 - p papyrus) */
/* class sets and u8 weights of V voxels from their kinds, class weights cw[T_N] and, where soft is not nullptr and soft[v] != 0, the soft target
   (the kind is drawn: ink with probability (soft[v] - 1) / 254, else papyrus); every draw a pure function of (r, v). set may be kind */
void data_targets(const double *cw, uint64_t r, size_t V, const uint8_t *kind, const uint8_t *soft, uint8_t *set, uint8_t *wt);
void data_window(const data *, uint64_t i, win *);   /* training window i: a pure function of (seed, i) */
/* training window i as a descriptor (docs/SSL.md 4b, src/wdesc.h): the same draw as data_window, no voxel read. A volume pair: ct = its source_url,
   level = its CT level, box in that level's voxels, tgt = the teacher (soft_fine), tgt_level = level (the target is on the CT level's grid),
   kind WK_INK. A labelled sample: ct = the group, level 0, box in the group's voxels, kind WK_SAMPLE. The box is the window's extent before
   the symmetry (axes permuted, so its sides are d's n in some order) */
void data_desc(const data *, uint64_t i, wdesc *);
int data_neval(const data *);                        /* evaluation tiles: of the cfg's test samples; 0 without one */
void data_eval(const data *, int k, win *);
char *data_manifest(const data *);                   /* checkpoint header lines: "sample\t...", "target\t...", "class_weight ..." (malloc'd) */
/* test fixture: a planted-face sample group (64 x 64 x 448) at dir, box z offset zoff; 0 / -1. data_synth_soft: the same with a soft array
   (and every hard label of the band withdrawn: ink 128 there) */
int data_synth(const char *dir, const char *source, int zoff);
int data_synth_soft(const char *dir, const char *source, int zoff);
/* a volume pair of the planted sample (ct and a teacher volume soft, p = b / 255; tab: also ct_tab and soft_tab, 2x coarser) */
int data_synth_pair(const char *dir, const char *source, int zoff, int tab);

typedef struct loader loader;
loader *loader_open(const data *, uint64_t first, int threads, int cap);   /* windows first, first + 1, ... in order; cap: windows in flight */
void loader_next(loader *, win *);
double loader_wait(const loader *);                  /* seconds the consumer has waited */
void loader_close(loader *);

/* void_mass: share of the p_ink mass that lies in void; pfrac: precision at the targets' ink fraction; ce: weighted soft cross-entropy (eval.c) */
/* auc, ap, pfrac: voxels pooled over the tiles; auc_tile: over the ink-papyrus pairs within one tile, so a large tile does not set it */
typedef struct { double auc, ap, npos, nneg, void_mass, void_mean, pfrac, ce, auc_tile; } evalres;
evalres eval_run(net *, const data *, int verbose);
/* ink prior: pi = ink / (ink + papyrus) mass of the training zone (data_kind_count). The class weights are inverse frequencies, so the
   net learns ink-vs-papyrus odds pi^-1 (1 - pi) times too high; ink_prior_fix multiplies each voxel's odds q_ink / q_papyrus by
   pi / (1 - pi) (exact Bayes correction for that weighted loss), keeping q_ink + q_papyrus and q_void, on u8 planes [K][V] in place
   (a 0 byte read as half a step, as eval does). ckpt_ink_prior: the checkpoint's "ink_prior" line, or from its class weights
   (pi = w_papyrus / (w_papyrus + w_ink)) for one written before it; NAN if neither */
double data_ink_prior(const data *);
void ink_prior_fix(uint8_t *prob, size_t V, double pi);
/* the correction depends only on the byte pair: T[q_ink << 8 | q_papyrus] = new q_ink | new q_papyrus << 8, pi in (0, 1) */
void ink_prior_table(double pi, uint16_t *T);
double ckpt_ink_prior(const char *ckpt_path);

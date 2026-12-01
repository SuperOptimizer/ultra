#pragma once
#include "ultra.h"
#include <stdio.h>

/* Training samples, targets (NETSPEC 4) and the sampler (NETSPEC 5). Windows are read on demand from the sample's zarr arrays; what needs a
   pass over a whole sample (kind counts per 32^3 block, the hold-out, the evaluation tiles) is computed once by a streaming pass and cached
   beside the sample ("X.zarr" -> "X.sampler", or "X.test.sampler" for a test sample; rebuilt when the sample or the target parameters change). docs/DATA.md section 6.
   Sample group attributes read here (as written by `ultra label`, `ultra target` and `ultra audit`, docs/LABEL.md):
     source_url     required: the CT volume the sample was cut from (names the scroll and volume; the object is the path part before /volumes/)
     box_level0     required: [[z0, z1], [y0, y1], [x0, x1]], the sample's box in level-0 voxels of that volume, z1 exclusive
     void_below, void_radius, band   required: T_void, R_void (voxels) and the label band [lo, hi] (whole voxels below the face, inclusive)
     scan_air, scan_papyrus, scan_noise, scan_blur   required: the scan's measured levels and sigmas (ultra norm), for the augmentation
     voxel_size_um, labelled_mm2     shown in TRAINING_DATA.md
   Per voxel a target kind: */
enum {
    T_IGN,     /* weight 0: mask (CT 0), or CT < T_void within R_void of material and not in the band */
    T_VOID,    /* CT < T_void farther than R_void from material (CT >= T_void): S = {void} */
    T_PAP,     /* labelled band, no ink: S = {papyrus} */
    T_INK,     /* labelled band, ink: S = {ink} */
    T_MAT,     /* other material: S = {papyrus, ink} */
    T_OUT,     /* in a window: outside the zone it may use (training: the held-out block and its guard; evaluation: outside the block) */
    T_N
};
enum { WIN = 512 };   /* the training window side (NETSPEC 5); tests pass a smaller multiple of 32 to data_open */

/* training windows: ct (intensity-augmented), set (bit k = class k; 7 where the weight is 0) and weight. evaluation windows: the inference
   crop (288 voxels at 8.64 um, 264 at 9.362 um; at most the training window) zero-padded to a multiple of 32: ct, kind (T_*) and the
   sample's ink and dep (128 / 0 outside the zone) */
typedef struct {
    int n[3], sample;
    uint8_t *ct, *set, *wt, *kind, *ink, *dep;
} win;
void win_free(win *);

typedef struct data data;
/* window n; nullptr (message on stderr) on any error, a sample refused by the guard, or when the process would leave less than 16 GB of
   MemAvailable to the machine */
data *data_open(const cfg *, const int n[3]);
void data_close(data *);
/* the evaluation guard: nonzero (and why) if source names one of the 13 evaluation scrolls and box reaches its reserved z range, or has no box */
int data_guard(const char *source, const double box[6] /* z0 z1 y0 y1 x0 x1 */, char *why, size_t n);
const double *data_class_weight(const data *);       /* T_N weights, T_IGN 0, the rarest kind 255 (inverse frequency in the training zones) */
const double *data_kind_count(const data *);         /* T_N voxel counts in the training zones */
void data_window(const data *, uint64_t i, win *);   /* training window i: a pure function of (seed, i) */
int data_neval(const data *);                        /* evaluation tiles (held-out blocks and test samples) */
void data_eval(const data *, int k, win *);
char *data_manifest(const data *);                   /* checkpoint header lines: "sample\t...", "target\t...", "class_weight ..." (malloc'd) */
/* test fixture: a planted-face sample group (64 x 64 x 448) at dir, box z offset zoff; 0 / -1 */
int data_synth(const char *dir, const char *source, int zoff);

typedef struct loader loader;
loader *loader_open(const data *, uint64_t first, int threads, int cap);   /* windows first, first + 1, ... in order; cap: windows in flight */
void loader_next(loader *, win *);
double loader_wait(const loader *);                  /* seconds the consumer has waited */
void loader_close(loader *);

typedef struct { double auc, ap, npos, nneg, void_mass, void_mean; } evalres;   /* void_mass: share of the p_ink mass that lies in void */
evalres eval_run(net *, const data *, int verbose);

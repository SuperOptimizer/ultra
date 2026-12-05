#pragma once
/* Learning-quality metrics of the self-distillation run (docs/SSL.md 6; the stream is mon.h, the checks `ultra health`):
     kind "q", every `every` steps, on a fixed held set of draws (the teacher's forward of their two global crops):
       q.erank_global, q.erank_dense, q.erank_bb: RankMe (exp of the entropy of the normalised singular values, Garrido et al. 2023)
         of the teacher head's unit embeddings of the global tokens and of fixed d_3 cells, and of the pooled bottleneck itself (the
         backbone before any head); q.erank_*_max = min(n, d), what each can reach;
       q.stale_cos, q.stale_cos_se, q.stale_steps: the mean cosine of each held crop's teacher global embedding with the previous
         read (the first record: with the teacher as the run started) and the steps between (staleness of the global targets);
       q.scroll_id_acc, q.scroll_id_chance, q.scroll_id_se: a scroll-identity shortcut probe on the pooled bottleneck: nearest class
         mean on standardised features, leave-one-draw-out (both crops of a draw out together); only scrolls with two or more held
         draws are scored (a single-draw scroll can never be predicted once its draw is out; it stays a distractor class); chance = the
         largest scored scroll's share; SE from the spread of the per-draw accuracies;
     kind "probe", at sslw_open (the baseline: the net as the run starts, step0; written with the first monitor row) and then every N steps (N the smallest multiple of `every` that keeps it at or below 5 % of
       wall time, from the measured costs): the inference EMA's frozen features on fixed Paris4 boxes, arm "all" of `ultra probe`
       (probe.h) fit on the fit boxes. The probe reads the inference EMA (the net predict and eval use), the q record the teacher (the
       net the targets come from): two different nets on purpose. Boxes of 256^3 at margin 88 (paris4-256.spec; rev-ssl 1: at 128^3 /
       16 every scored voxel was within 64 voxels of a face), CT equalised as training reads the scan (eq_json):
       q.ink_auc, q.ink_auc_se, q.ink_aucw, q.ink_aucw_se: the 78 keV test boxes, AUC over all pairs and within a box, box jackknife;
       q.ink_auc_d0 / _d3 / _bb with _se: the same probe on one tensor (the "all" fit has many deep columns for few boxes and scored
         below d0 alone on glob160b, monitor-2); q.ink_dprev, q.ink_d0_dprev with _se: the change of all / d0 against the previous
         probe record, paired delete-one-box jackknife (same boxes and voxels; absent in the first record);
       q.x137_auc, q.x137_auc_se, q.drop, q.drop_se: the same probe without refit on the test boxes carried to the 137 keV crop scan;
         drop = the 78 keV AUC minus x137_auc on the boxes both scans scored, with the paired box jackknife (a box carried off the
         crop scan is no jackknife block anywhere);
       q.edge_auc, q.edge_auc_se, q.edge_margin: the position-leak probe of SSL.md 2: target 1 in the outer half (by volume) of each
         box's scored cube, the bottleneck and d_3, within-box AUC, box jackknife, on its own boxes (no target) at a margin where an
         untrained net reads little (zero padding gives position away nearer the faces), with the split on a cell boundary of the
         judged levels: margin 88 at 256^3 puts it at 96 voxels (bottleneck cells 32, d_3 cells 8; margin 96 would put it inside a
         bottleneck cell, 0.5 by construction; ssl-e-2's random-init control at margin 88, arm all: 0.622 +- 0.019); q.edge_ctrl, q.edge_ctrl_se: that untrained net's value on the same boxes (ultra watchctl, in the spec),
         the control health judges q.edge_auc against;
       q.watch_s: seconds this call took;
     kind "src", every monitor row: per source volume of the interval's draws (arrays, names = scroll/scan id): dino, koleo, ibot,
       mgm (means of the per-token / per-voxel losses, ssl_tok_losses / ssl_mgm_id_sums) and their counts n_dino, n_koleo, n_ibot,
       n_mgm. */
#include "cfg.h"
#include <stddef.h>
#include <stdint.h>

typedef struct sslw sslw;
struct gnet;
struct ssl;
struct ssld_src;
struct mon;
/* every: steps between "q" records (0: off, nullptr returned); draws: held draws (2 global crops each); spec: the probe's file
   (nullptr: no probe), lines "key value": ct78 ARRAY, tg78 ARRAY, fit78 BOXES, test78 BOXES, tvoid78 T, and optionally ct137, tg137,
   test137 (ultra xmap of test78, same order), tvoid137; per_box (1024), margin (16), seed (1); held_cache FILE (the held set's
   voxels, checked against the draws' plans and rewritten when stale); edge_fit BOXES, edge_test BOXES, edge_margin (88),
   edge_ct (ct78), edge_tvoid (tvoid78), edge_per_box (per_box), edge_ctrl, edge_ctrl_se (ultra watchctl's lines; without
   edge_fit / edge_test the edge probe runs on the ink boxes at margin). BOXES: an ultra probe --write-boxes / --write-fit-boxes file.
   eq_json: the training's equalisation table (cfg ssl_eq; nullptr: none): a probe scan with an entry is equalised as ssl_data does it
   (and its material thresholds moved by the level map), one without is read raw, as training reads it.
   w_sd: the run has a teacher (q.erank_* and the scroll-ID probe need it). Declares its metrics on m (mon_def), so call it before
   the run's first record; and before the trainer measures its arena budget (device buffers). nullptr on error (message) */
sslw *sslw_open(int every, int draws, const char *spec, const char *eq_json, int w_sd, struct gnet *, struct ssl *, struct ssld_src *, struct mon *, int step0);
void sslw_close(sslw *);
/* the records due at monitor step `step`; between the trainer's steps (no forward held) */
void sslw_monitor(sslw *, int step);
/* the step of the last ink probe computed (-1: none yet) and its Paris4 78 keV ink AUC and 137 keV AUC (NAN without that set) */
int  sslw_probe_last(const sslw *, double *auc, double *auc137);
/* losses of the step, per source volume (ssld_sample.vol): kind 0 DINO, 1 KoLeo, 2 iBOT, 3 MGM; sum of the losses and their count */
enum { SSLW_DINO, SSLW_KOLEO, SSLW_IBOT, SSLW_MGM, SSLW_NK };
void sslw_add(sslw *, int kind, int vol, double sum, double n);
/* the host reader of a probe spec's boxes (for tools outside the watch, e.g. ultra viewshare): box b (0-based, in file order) of the
   spec's box list `set` (fit78, test78, test137, edge_fit, edge_test), read exactly as the watch reads it: CT zfilled and, when eq_json
   has an entry for the scan, equalised as training does it; the target (fit78 / test78: tg78, test137: tg137; uint8, p = byte / 255,
   0 = p 0) into tg if tg is given and the spec names one (else tg is zeroed). ct, tg: side^3 bytes each, z y x. *side and lo[3] (the
   origin on the array's grid) are set first; with ct nullptr only they are. 0 ok, 1 the box does not lie wholly in the array (ct, tg
   zero), -1 an error (message on stderr) */
int sslw_read_box(const char *spec, const char *set, int b, const char *eq_json, uint8_t *ct, uint8_t *tg, int64_t lo[3], int *side);
/* RankMe of n rows of dimension d (row-major) */
double sslw_rankme(const float *z, int n, int d);
/* nearest-class-mean accuracy, leave-one-group-out: n rows x [d], class cls[i], group grp[i] (rows of one group leave together);
   *chance = the largest class's share; *se = binomial SE over the groups. NaN with fewer than 2 classes */
double sslw_ncm(const float *x, int n, int d, const int *cls, const int *grp, double *chance, double *se);
/* device: the values of an MX4 tensor (C channels, V cells, ref.h layout) at n cells cell[0..n) into out [n][C] (device pointers);
   ssl_watch.cu */
void sslw_gather(const uint8_t *q, int C, size_t V, const int32_t *cell, int n, float *out);

# SSL: DINO-type self-supervised pretraining with target heads (build spec)

Status: specification, 2026-12-02. Nothing below has been run. Decided by the user the same day: DINO-type
self-distillation across the whole non-reserved corpus, upstream's recipe (villa `dinovol`, branch `dinovol-refactor`)
as the starting point, the distillation of teacher targets folded into the same trainer, ink first; many windows per
optimiser step and windows smaller than 512^3 are allowed for this stage; a global token is added as a head.
Encoder, decoder and the fp4 rules of `NETSPEC.md` are unchanged; the NETSPEC sections named in section 2 change when
the packages land. Everything trained here holds out the reserved top-z thirds of the 13 Grand Prize volumes.

Marks: "U" = upstream's value, "D" = derived, "M" = to be measured. Line and day figures are estimates.
## 1. Method: one trainer, three loss families on one backbone

Student = the U-Net as is. Teacher = second copy, EMA of the student's fp32 masters, forward only (inference path, about 0.18 of a step per voxel, inferred from QUEUE.md timings).

**Crops (all multiples of 32).**
- Global: 224^3 (1.9-2.2 mm), two per source place, cut from a 384^3 source box (U: 2 globals from 384^3; U's 256 becomes 224 so two globals plus a 32 separator fit one 512^3 arena: 224+32+224 = 480).
- Local: 96^3 (U), 8 per source place (U: 4; more because they are cheap when tiled), inside the same source box.
- Long-range global: 512^3, alone in its arena, every 4th step to start; share M by the occlusion curve (loss change against distance of an occluded shell).
- Each view gets its own cube symmetry, sub-voxel shift and scan-look degradation (ultra eq spread, blur, noise). Teacher sees globals only, unmasked.

**Masking (student globals only; U: applied with probability 0.5, ratio 0.1-0.5).** Blocks on the 8-voxel grid. Two block scales: 16-32 voxels (texture) and 64-128 voxels, several sheet pitches (long range); 512^3 globals use 128-256. Masked voxels are FILLED with the window's median grey, not set to 0. Reason: 0 is ultra's skip value and zeroes the decoder there, so nothing could be predicted. Fill needs no device change; sparse skipping with a dense decoder is a later speed-up.

**Global token.** Masked mean of the 192-channel bottleneck (after the 8 residual blocks) over non-skip cells, computed in fp32. Mean rather than attention pooling: no parameters, 343 cells at 224^3 average out fp4 noise; attention pooling is a later ablation.

**Heads (fp32, not part of the backbone).**
- Global head: 192 -> 2048 -> 2048 -> 256, unit length, weight-normed prototype layer (U: bottleneck 256).
- Dense head: same shape, input = decoder level-3 features (1/8 resolution, 128 channels; one token = 8^3 voxels, matching U's patch 8).
- Prototypes: U uses 32,768 (refactor config) or 131,072. D rule: prototypes <= half the teacher targets per step. Dense: 8,192 prototypes over the step's scored masked tokens plus a 16,384-token queue (see 'Changes after the first measurements'). Global: 4,096 with centring (below). Both M by usage entropy.

**Losses.**
- L_dino: cross-entropy, student global and local tokens against the teacher's two global tokens (other view only). Student temp 0.1 (U); teacher temp 0.04 -> 0.07 over 37,500 steps (U).
- L_ibot: at masked tokens of a student global, against the teacher's token at the same physical place in the OTHER view (U: cross_view), cells mapped through the symmetry and shift.
- Teacher targets: U uses Sinkhorn-Knopp, 3 iterations, for both. Global tokens: a step has 2-16 of them, Sinkhorn over so few is noise, so REPLACED by DINO-v1 centring (EMA of teacher logits, 0.9). Dense: Sinkhorn kept (16,384 samples). Because both act on the teacher side only, the student loss is separable per window: no gradient cache.
- L_koleo (U: weight 0.1): on student global embeddings. Needs neighbours: the crops of this step plus a detached queue of the last 256 embeddings (replaces U's distributed batch).
- Teacher EMA 0.994 constant (U). M: agreement curve.
- L_mgm (safe base): 16 grey bins at masked voxels, rows of the full-resolution head, target = undegraded window. No teacher.
- Target losses: section 3.

## 2. Necessary changes

| Change | What breaks without it |
|---|---|
| Median fill for masks | decoder is zero in skipped cells; no masked prediction |
| Bottleneck and d_3 feature taps + gradient injection at both | no token, no dense loss |
| fp32 heads, unit length, prototypes, centring / Sinkhorn | these ARE DINO's normalisation; raw logits collapse |
| Gradient accumulation over arenas, then one apply | two views do not fit one 16 GB arena; batch too small |
| Device EMA teacher (0.994) separate from the 0.999 inference EMA | no target |
| Row groups in the head (grouped softmax, each group its own: ink 3 = void, papyrus, ink; grey 16; surface 2; fibre 3; K rows per run) | one softmax over all rows mixes tasks |
| Regression head on d_1 (64 -> 4, L2, fp32) | lasagna grids are 19.2 / 38.4 um, not classes |

**Backbone normalisation: confirmed, none.** Weight standardisation already fixes activation scale; everything DINO normalises lives after the taps. The fp4 risk is teacher noise in d_3 (16 levels a channel); the 128 -> 2048 fp32 projection and Sinkhorn absorb it, M by teacher-student agreement. If agreement stalls, the first remedy is fp32 for the two tapped tensors only, not norm layers.

**Collapse modes upstream documents, and ours.**
- Position leak through zero padding (cross-view iBOT learns place-in-crop): score only tokens >= 32 voxels from both views' edges; monitor = linear probe for distance-to-edge on scored tokens, must stay at chance.
- Per-voxel fingerprints / content hash (student matches the teacher by low-level identity): targets only at masked tokens, independent look degradation and sub-voxel shift per view.
- Scan-identity shortcut (prototypes = which scroll): equalised input plus look degradation; monitor = scroll-ID probe accuracy on global tokens.
- Tile bleed: 32-voxel skip separators at pitch multiples of 32.

**NETSPEC sections that change:** head (row groups, regression head), mask (fill versus skip), training step (accumulation, teacher), EMA, and a new section for taps and fp32 heads. Encoder, decoder, fp4 rules: unchanged.

## 3. Targets in the same run

**Upstream (read):** object, region and ink supervised-contrastive losses, each weight 0.1 against DINO 1 / iBOT 1 / KoLeo 0.1, switched on with their heads at step 160,001 of a run resumed at 640,000 with a re-warm-up (g256 checkpoint config; loss/object_losses.py :156-186, :206-337, :339-379; pretrain.py :1826-1838). Off in pretrain_8_9um_heads32768.json:421, which also uses 16x256x256 slabs.

**What upstream consumes (dataset/object_labels.py :1-7, :412-429, :798-809; ssl_zarr_dataset.py :1210-1286):**
- 39 volumes, all 13 prize volumes at full z minus 5 % trim: we clip at the reserved z.
- SAM2 object masks.
- Binary surface predictions (sheet objects).
- Fibre presence + nx, ny (fibre objects).
- Mesh segments with per-vertex ink state (+1 / -1 / 0) resolved from the bucket metadata.json.

**Held locally:** Paris4 ink fullsup, Paris4 surfaces (m7, recto), fit-fields. Not local: other scrolls' surface / lasagna / fibre stores, mesh ink segments, AFV files.

**Ours: per-voxel heads instead of contrastive pairs** (dense predictions exist and a conv decoder predicts them directly; U's contrastive form is the later ablation).
- Ink: 3 rows {void, papyrus, ink}, NETSPEC 4's class-set loss, soft targets drawn into sets (soft's path). In SSL runs the same loss runs through `ssl_rows_ce` (fp32 planes, balancer slot `SSL_INK` = 3), called with MGM by `ssl_head_rows` and packed by `ssl_gz_pack`; at K = 3 with the balancer off it is the plain step (setloss's MX4 gradient bytes, dL/dP identical).
- Surface: 2 rows.
- Fibre V/H: 3 rows, from the fibre stores or rasterised AFV.
- Lasagna cos, grad_mag, nx, ny: L2 on d_1.

**Weighting (D):** each loss's gradient is rescaled where it enters the backbone to a common RMS, tracked by EMA. Free in one backward pass, no constants. Uncertainty weighting rejected: it adds learned scalars that drift with soft targets. U's 1 / 1 / 0.1 / 0.1 is the ablation.

**Batch composition:** sources drawn in proportion to non-mask voxels per scroll (unlabelled); every step, a quarter of the local slots are target windows (M), drawn equally per target kind and then per scroll, so Paris4 ink does not swamp the rest.

**One flag for the user:** the surface, lasagna, fibre and AFV models' training regions are unstated; the AFV card lists 12 prize scrolls. Whether their predictions count as "teachers that saw reserved regions" needs a ruling before they are training targets rather than yardsticks.


## 4. Work packages (disjoint functions)

**(a) Device step: accumulation, teacher, taps.** Files: src/net_gpu.c/h, src/opt_k.h, gopt.
- `gnet_grad_accum(net, begin|add|end)`: gradients summed over arenas, one `net_apply`.
- `gnet_tap(net, level, buf)` and `gnet_tap_grad(net, level, buf)`: read bottleneck and d_3, inject fp32 gradients there.
- `gteacher_update(student, 0.994)` and a teacher forward that reuses the inference layout.
- Arena packer: crops with 32-voxel skip separators into one volume.
- Tests: accumulated gradient of two arenas equals the sum of singles (tolerance); a tiled crop equals the same crop alone (tolerance); tap gradient against the CPU reference.
- About 700 lines, 5 days.

**(b) Unlabelled two-view loader.** Files: new src/ssl_data.c; data.c only through existing `data_guard` / `norm_z_limit`.
- `ssl_draw(seed, i) -> source box, 2 global + n local crops, symmetry, shift, degradation, block masks, cell map between views`.
- Reserved guard on every source box; manifest line per draw (volume, level, coordinates) for reproducibility.
- Interface with soft: a window descriptor (src/wdesc.h) `{ct, level, box (z0 z1 y0 y1 x0 x1, exclusive), tgt, tgt_level, kind}`, kind one of none, ink, surface, fibre, lasagna, sample. A target lies on the CT array's grid at the same level (`ultra pair` sample group; other scans resampled offline by `ultra carry`), so the descriptor carries no target box or registration, and its tgt_level must equal level (train.c refuses a descriptor that breaks this). (b) leaves tgt empty; soft's loader fills it and applies one symmetry to CT and target together. Every descriptor passes data_guard on its box before any read; its manifest line names ct, level, box and, for a target window, the sample group, whose attrs hold the teacher's provenance. train.c takes a list of descriptors per step.
- Tests: cell map round-trips under all 48 symmetries; no draw crosses a reserved z; scored tokens >= 32 voxels from both edges.
- About 600 lines, 4 days.

**(c) Self-distillation heads and losses.** Files: new src/ssl_head.c (fp32, CPU reference) and src/ssl_head_k.h (device kernels).
- Pooling, the two MLP heads, prototypes, centring, Sinkhorn (3 iterations), DINO / iBOT / KoLeo with queue, MGM row group, gradient-RMS balancer.
- Tests: CPU reference against a float64 numerical gradient; device parity within tolerance; Sinkhorn column sums; balancer gives equal RMS.
- About 900 lines, 6 days.
- Built 2026-12-02 (`src/ssl_head.h` is the interface, NETSPEC "self-distillation heads" the formulas; tests `sslgrad sslsk sslq sslbal sslrun sslckpt`, device `gssl gsslrun gsslfull`). As built, where section 1 left a choice:
  - Taps are the stored pre-activation tensors; tap gradients come back already balanced.
  - KoLeo shares DINO's balancer slot (both enter at the bottleneck) and keeps U's 0.1 inside it; the slots are global tap, dense tap, MGM rows, ink rows (`SSL_INK`), plus four for further target losses.
  - Balancer = RMS over every element of the entry tensor, EMA 0.99 with bias correction. The entry tensors sit at different depths (bottleneck, d_3, logits), so "common RMS" is equal at entry, not equal at any shared tensor; equalising there would need one backward pass per loss.
  - Usage entropy is counted on the raw teacher argmax (after Sinkhorn it is log K by construction), against log min(K, samples): 2-16 global tokens a step give 200-1,600 samples per 100 steps for 4,096 global prototypes, so the global figure can never reach log K, and the D rule (prototypes <= half the targets per step) fails for the global head by a factor of 500-4,000. 4,096 stays the default; a smaller global K (256-1,024) is the first thing to measure.
  - Sinkhorn, 3 iterations: every token sums to 1 always; prototype masses within 3e-5 of N / K at 16,384 x 8,192 from the initialisation, but 55 % off on a hard small case (40 tokens, peaked teacher; 40 iterations: 1e-4). U's 3 is kept.
  - Device products use fp16 operands with fp32 accumulation (the optimiser's kernel): 1e-3 of a gradient against the fp64 reference. Heads cost 3.21 GB and 95 ms per step (dense queue included) at the spec's sizes on a 5060 Ti, so nothing in section 1 has to shrink for 16 GB.
  - Heads' optimiser: own Adam instance (reasons in `ssl_head.c`).
  - Dense Sinkhorn queue (changes 1) built as `dq` / `dq_from`; test `sslq`: unused until full and step 5,000 (targets bit-identical to no queue), and a queue of copies of the step's own rows leaves the targets unchanged (6e-8), as Sinkhorn requires.

**(c') Target losses = soft's volume-pair path, extended.** Files: soft's functions in data.c / train.c, plus row groups in the head loss.
- Soft cross-entropy per row group (ink, surface, fibre); L2 head on d_1 for lasagna; fibre rasteriser for .afv (polyline -> V/H probability and direction at 9 um) as a separate tool.
- Tests: soft's own, plus one per group.
- About 400 lines beyond soft's, 3 days; rasteriser 300 lines, 2 days.

**(d) Evaluation.** Files: new `ultra feat` (dump bottleneck, d_3, d_0 for a box) and tools/probe scripts.
- Probes and low-label fine-tunes: Paris4 ink (fit outside level-0 z 28082..56314, test inside), the same voxels on the 137 keV and 1.129 um crop scans (transfer drop), surface, lasagna, hole-centre scores, occlusion curve.
- Controls: random-init backbone, raw CT, targets-only run.
- About 500 lines, 4 days.
- Built 2026-12-02 (`src/feat.c` / `feat.h`, `net_feat` in `net.c`, `src/probe.c`, `ultra xmap` in `xfer.c`, `scripts/ssl_probe_paris4.sh`; tests `feat gfeat probe_fit probe_jack probe_shell probe xmap`). No Python in the chain. As built:
  - `ultra feat --ct ARRAY --box z0,y0,x0,nz,ny,nx --out DIR [--ckpt CKPT | --seed S] [--gpu G] [--raw 1]`: the taps of levels 5 (bottleneck, 192 ch, 1/32), 3 (d_3, 128, 1/8) and 0 (d_0, 32, 1/1) of the EMA net's inference forward, as fp32 [cell][C]: the stored pre-activation fp4 values, 0 in masked cells. CPU: the reference's stored tensors (`ref_tap`); device: `gnet_tap` after `gnet_infer` (same tensors; `gfeat`: 0 values differ from the CPU at 64^3, and a 256^3 Paris4 box dumps bit-identical on both). Output zarr v2 `<f4` or raw, plus feat.json with the provenance.
  - `ultra probe`: logistic probes on frozen features against a target on the same grid. Arms: prior, ct, ct + 5^3 mean, bottleneck, d3, d0, all. Scores: AUC, AUC within a box, soft CE, precision at the teacher's ink fraction, each with a delete-one-box jackknife SE; `--compare` gives paired differences (the rung 1 promotion test). Long range: `--holes`, `--occl`. Low label: `--nfit`, `--finetune N`. Controls: `--raw 1` (ct, ct + 5^3 mean), `--seed S` (random init).
  - Paris4 protocol: `scripts/ssl_probe_paris4.sh NAME OUT [net args]`, level 2 (9.6 um), 192 fit / 128 test boxes of 256^3, 4,096 material voxels a box (T_void 59). It refuses to run while any CT shard lacks its target shard (the store's fill value 0 reads as "no ink"). Transfer: the same boxes carried to the 137 keV scan by `ultra xmap`, targets from `ultra carry`, the probe applied without refit.
  - Found: (1) a box-wide quantity scores above chance over all pairs, so hole-centre scores are read from the within-box AUC; (2) a random-init net is chaotic in its input (any filled shell moves the centre tensors by 0.5-1.0 of their RMS), so the occlusion curve has no baseline at step 0; (3) random-init features score below raw CT on Paris4 ink (interim split, level-2 fit z 0..7021, test z 7021..9216, 128 boxes, 524,288 voxels, 30,447 teacher-ink: AUC prior 0.500, ct 0.550 +- 0.004, ct + 5^3 mean 0.577 +- 0.003, random-init all 0.533 +- 0.003).
  - Not built: surface and lasagna probes, the targets-only control (it needs (c')).

(a), (b), (c) and (d) can start now; (c') follows soft's merge. The loop in train.c is the one shared file: (a) owns the step, soft owns target reading, both go through the descriptor list.

## 5. Config switches (one binary)

- `w_sd` (DINO + iBOT + KoLeo), `w_mgm`, `w_tgt`; each 0 or 1 since the balancer sets scale.
- `w_sd=0, w_mgm=0, w_tgt=1`: targets only. Baseline and deadline fallback.
- `w_tgt=0`: labelless control.
- `w_sd=0, w_mgm=1`: safe base and warm start.
- All 1: the main run.
- `tgt_kinds=ink,surface,lasagna,fibre` to include each target source separately.
- Pretraining health (ssl_aux.h, off by default; 2026-12-04): `vic 1` (w_sd) adds a scale-anchored variance term and a
  decorrelation term on d_5 and d_3 (the DINO-family runs grew the backbone's activations 5-15x as its rank collapsed, and their
  checkpoints did not fine-tune); `mgm_d1 1` (w_mgm) moves MGM from the head's grey rows at d_0 to a 1x1 head on d_1, so the
  student stops at d_1 and pretraining leaves d_0 and the head untouched (MGM at d_0 had left ~95% of d_0a's ReLUs off). The
  watch's act record and health's `activations` rule (docs/MONITOR.md) measure what they are for.

## 6. Pilot ladder

**Rung 0 (desk, CPU + one 5060 Ti, hours):** parity tests; position-leak and scroll-ID probes on a random-init net as baselines.

**Rung 1 (two 5060 Ti, about one day).**
- Arena 256^3 (0.4 s a step): one 224^3 global per arena; step = 2 student arenas + 1 local arena (8 x 96^3 tiled) + 2 teacher forwards, about 1.5 s (inferred).
- Paris4 excluded from pretraining.
- Card 1: MGM warm start for 5,000 steps, then all self-distillation terms, 40,000 steps (about 17 h).
- Card 2: MGM only, same steps.
- Promote if (i) no collapse monitor trips and (ii) the frozen-feature Paris4 ink probe beats both MGM-only and random-init by more than the probe's standard error.
- Falsifier: if (ii) fails with healthy monitors, the dense token level or mask scales are wrong before anything else; rerun with d_2 tokens once, then fall back to MGM + targets.

**Rung 2 (one PRO 6000 pod, 2-3 days).**
- Full recipe with 512^3 globals every 4th step and targets on.
- Compared with targets-only at equal wall time.
- Promote to the corpus run if the transfer drop to the crop scans is smaller and held-out ink is no worse.

**Rung 3:** the whole non-reserved pool, about 5.5 days a pass at 2 s per 512^3-equivalent step; more with teacher forwards (M).

**Monitors, logged every 100 steps:**
- Per-dimension standard deviation of unit global embeddings (collapse if below 0.1 of 1/sqrt(256)).
- Prototype usage entropy, global and dense (collapse if below half of log K).
- Teacher-student argmax agreement on masked tokens (should rise, then plateau below 1; near 1 early = fingerprints).
- KoLeo nearest-neighbour distance.
- Each loss's gradient RMS.
- Every 5,000 steps: distance-to-edge and scroll-ID probes.
- On a trip: the run continues with `w_sd=0` from the last good checkpoint, which is the MGM + targets fallback.

## 7. Ablations noted for later (upstream's choice where we differ)

- Sinkhorn on global tokens.
- 32,768 prototypes.
- Supervised-contrastive object losses.
- Fixed 1 / 1 / 0.1 / 0.1 weights.
- Attention pooling.
- Sparse-skip masking with a dense decoder.
- Gram loss (off upstream too).

# Addendum: ink-first ordering

The user's priority is ink. This replaces the ordering in parts 1-2; the method is unchanged.

## First runnable configuration (R1): self-distillation + ink

`w_sd=1, w_mgm=1 (warm start), w_tgt=1, tgt_kinds=ink`.

**Needed for R1, in dependency order:**
1. soft's volume-pair path (Paris4 ink probabilities, soft cross-entropy): already under way. It alone gives the targets-only baseline (`w_sd=0`), which should run first and keep running as the deadline fallback.
2. (a) accumulation, teacher EMA and the two taps.
3. (b) two-view loader with the shared window descriptor.
4. (c) heads and losses, built in this order: MGM row group, then DINO global loss with centring, then iBOT with Sinkhorn, then KoLeo, then the balancer. Each is a runnable increment, so MGM + ink can train while the DINO terms are finished.
5. (d) reduced to `ultra feat` plus the ink probe and the crop-scan transfer script.

**Deferred, must not block R1:** lasagna L2 head on d_1, surface and fibre row groups, .afv rasteriser, surface / lasagna probes, attention pooling, sparse-skip masking. Only their interfaces are fixed now:
- Head rows: ink 0-2 (void, papyrus, ink; NETSPEC 4 unchanged), grey 3-18, surface 19-20, fibre 21-23, free 24-31 (now the geometry group, below). K is a run setting (cfg `rows`, default 3) stored in the checkpoint (tensor `K`; none = 3); a run takes a prefix of whole groups: K = 3 (targets-only baseline), 19 (R1: + grey), 21 (+ surface), 24 (+ fibre), 32 (+ geometry); any other K is refused. Reason: the fp32 logits [K][V] at 512^3 cost 1.6 GB at K = 3, 10.2 GB at 19, 17.2 GB at 32 (10^9 bytes). Measured training arena (`gnet_bytes`, GiB): 256^3 2.25 at K = 3, 3.43 at K = 19; 512^3 15.99 / 25.49, so K = 19 at 512^3 needs the PRO 6000 and desk runs use 256^3 arenas. Inference computes the ink rows only, whatever K (512^3: 13.96 GiB either way). A checkpoint with K rows loads into K' rows exactly (the groups are separate softmaxes): every other parameter and the head's rows below min(K, K') are copied, the rest keep the new net's initialisation; the optimiser state is not carried across a change of K (it starts afresh, and `net_load` says so). An SSL checkpoint therefore runs inference at K' = 3 at today's cost.
- The descriptor's `kind` field already enumerates ink, surface, fibre and lasagna.
- The d_1 tap is the same `gnet_tap` call at another level, so adding lasagna later costs no device work.

**Estimate for R1 (mine):** about 12-14 agent-days of work across (a), (b), (c) in parallel, so roughly 5-6 calendar days to the first desk pilot if three agents start now; the targets-only baseline as soon as soft merges.

## Ink target order

1. Paris4 fullsup probabilities (dense, 9.6 um grid; training set clean per cards).
2. The same targets carried onto the 137 keV and 1.129 um crop scans through the own records, as extra training inputs ONLY in runs that do not use those scans as the transfer test. Keep one of the two (I suggest 137 keV, the larger look shift) permanently held out as the transfer yardstick.
3. The team's mesh ink label segments: 28 segments on 7 non-prize scrolls (PHercParis4, 1667, 0139, 0841, 0009B, 0500P2, 0814), fetched to /vesuvius/ultra/labels/ink-segments with a manifest. Each label canvas matches exactly one mesh, the copy on the label's own scan (not the "-t2" copies, not the meshes published on the 8-9 um scans, which land about 4.5 coarse voxels off); it reaches the 8-9 um scan through our registration records. Proposed hold-out for the leave-one-scroll-out yardstick: PHerc0841 (no mesh ink label of it enters training).
4. Fragment infrared labels, when the user's labelling is ready.

## Yardsticks, ranked

1. Held-out Paris4 ink: fit outside level-0 z 28082..56314, score inside.
2. Crop-scan transfer drop: the same voxels on the held-out crop scan.
3. Fragments: 0343P within-fragment excess AUC with the shifted-label control (weak: excess 0.07-0.13, standard error 0.03); cross-fragment as a sanity check only.
4. Once item 3 of the target list is fetched: leave-one-scroll-out on mesh ink segments. This would outrank fragments.

Surface, lasagna and hole-centre measures stay as secondary diagnostics for the winding work.

## Pilot ladder change

Rung 1 gets a third arm on a spare card or run afterwards: targets-only at equal wall time. Promotion now needs the self-distillation + ink arm to beat targets-only on yardstick 2 (transfer drop), not only to beat random-init on a frozen probe. In-scan ink fit alone does not promote anything.

# Changes after the first measurements (2026-12-02)

Measured by the loader package: a 224^3 pair from a 384^3 box yields about 1,100 scored masked tokens per source place
(the spec assumed 16,384 per step), and 7 of 301 masked globals scored none. Therefore:

1. **Dense Sinkhorn** runs over the current step's teacher tokens plus a FIFO queue of the last 16,384 teacher token
   embeddings (256-d; the small-batch device of SwAV). The 8,192 dense prototypes stay. The queue is off until it is
   full and until step 5,000.
2. **Mask placement** is biased toward the scorable region (inside the view overlap, at least 32 voxels from both
   views' edges) until half the masked volume is scorable or no scorable token is left unmasked (measured: the view overlap
   caps the scored share at about 35%, giving 1,869 scored tokens per 224^3 pair and 81,111 per 512^3 pair); a masked
   global with no scored token has its masks redrawn, and a pair with no scorable region has its crop offsets redrawn.
   The loader also refuses a configurable held-out list, by default the 137 keV Paris4 crop 20260323153942 and all of
   PHerc0841, which keeps the transfer and leave-one-scroll-out yardsticks clean. Box size, mask probability and ratio stay upstream's.

Settled where the spec was silent: crop offsets on the 8-voxel grid; the 512^3 long-range draw is two views of one box;
the two block scales are drawn with equal probability; CT 0 stays 0 inside masked blocks; where no equalisation
constants exist for a scan, the look jitter is centred on the scan's own look and the manifest line records that.
The number of source places per optimiser step is a configuration value, to be set from the pilot's token counts.

# Void head (planned)

Status: design accepted 2026-12-02, not built. The user wants it "eventually", after the MGM + DINO run works.

**Goal.** A learned void mask that is better than one iso cutoff, which fails where scrolls differ in level, where brightness drifts within a scan, and inside the scroll, where air is brighter than outside it (docs/NORM.md: z drift of air -26..+42 over a scan, block-to-block spread of T_void 1.5-11.9).

**Targets, no labels, on every corpus window.** These extend NETSPEC 4's void rule ("< T_void, farther than R_void from material") to unlabelled windows:
- For each 64^3 block of the window, fit air and papyrus levels as `ultra norm` does (eroded Otsu masks, medians). T_void is the block's histogram valley. Where a block has none (10 of 39 scans have no valley), T_void is the corpus position, 0.16 of the way from air to papyrus. Thresholds are interpolated between block centres.
- Voxels below T_void and at least R_void from Otsu material get the set {void}. Voxels above Otsu, eroded by 1, get {papyrus, ink}, which carries no ink signal. The band in between has weight 0. Weights are inverse class frequency.

**Placement.** Row 0 of the ink group: no new rows, and consistent with the labelled windows. It gets its own balancer slot, `SSL_VOID` = 4: each arena is either a corpus window (void targets, slot 4) or a target window (ink sets, slot `SSL_INK`), so `ssl_head_rows` picks the slot per arena. Without its own slot, the void/material mass of the corpus windows would dominate the ink-vs-papyrus gradient.

**Checking the targets.** SAM2 masks cannot check interior void: their outside is stored as 0, which is already skipped (NETSPEC 5), and they say nothing about the gaps between sheets. The checks are therefore:
- synthetic sheets (`norm_synth`), where the truth is known;
- a hand check of 50 band points on each of four looks (8.64 um 116 keV, 9.36 um 113 keV, Paris4 2.4 um at level 2, a DLS scan);
- the share of Paris4 fullsup ink / papyrus voxels that the rule calls void.

**Use.**
- Inference: p_void exists only at the end of a forward, so it cannot skip compute in that forward. Run the net at a coarse level (level 2, 1/64 of the voxels), dilate the void by R_void plus a margin, and set CT to 0 there at full resolution. The tile mask then skips it.
- Loader: candidate blocks are ranked by predicted material fraction, in place of the level-5 Otsu quarter.
- SSL losses: MGM voxels and iBOT tokens that are all void are dropped, by the fixed iso targets at first (not the learned head), so the masking cannot feed back into training.

**Evaluation.**
- Held-out windows: AUC / accuracy of p_void against the confident targets (expected > 0.99).
- The band: p_void against signed distance to the Otsu surface. Its 50 % point should sit at the blur edge, with the same curve across the four looks and across z slabs; a curve that moves with z means the head copies the drift.
- The no-valley scans: the share confident under the rule against the share the head assigns.
- The hand check: accuracy of the learned head against the iso cutoff.

# Geometric targets (rows 24-31)

Status: design approved 2026-12-02; CPU reference, device path and the head hook built; loader wiring not yet done (it needs the
look values from `ssl_data`, below). Until it is, `ssl_train` refuses a head of K = 32 (`sgeo_unwired`: rows 24-31 would train on
nothing). When wired: targets per crop, not per arena (pitch, iso level and look are one view's); `sgeo_targets` returns 1 for a window
without a pitch (every weight 0; the trainer must count these), -2 for a side off the 8-grid or above 512 on the device (`sgeo_max_side`)
or sigma_c above 64. Code: `src/ssl_geom.h` (API and every formula), `ssl_geom.c` (reference and loss),
`ssl_geom.cu` (device), `ssl_geom_test.c`.

**What.** Targets derived from the CT alone, on every corpus window, computed on a student global's undegraded view (`ssld_view.ref`:
symmetry applied, look/shift/noise not), so they turn with the view and the degradation is learnt away. They are regression rows
(L2), not a softmax group. K = 32.

| row | term | target | weight |
|---|---|---|---|
| 24-28 | normal | traceless n n^T in an orthonormal basis (sign-free) | sheet-ness c (l1 - l2) / tr J |
| 29 | SDF | signed distance to the papyrus faces / P, clipped to +-1/2 | local contrast (max - min within P/2) / (papyrus - air) |
| 30 | fibre layer | reserved, weight 0 (feasibility below) | 0 |
| 31 | pitch | log2 of the local sheet pitch in voxels | sheet-ness x autocorrelation peak |

**Scales, none hand-set.** Analysis blur sigma_c = the corpus' largest measured blur; each view is smoothed by
sqrt(sigma_c^2 - blur^2) (normalised convolution over data; CT 0 and outside are unknown). Structure tensor at rho = P/2, where P, the
window's pitch, is the weighted median of the 8^3 cells' pitches from a first pass at rho0 = 3 sigma_c (a change from the design
note: P is measured per window, not per scan through `ultra norm`). Cell pitch: the first positive maximum of the profile's
autocorrelation after it falls below 0. SDF iso = midpoint of air and papyrus; each face is placed at the iso crossing along the
structure tensor's normal, averaged over a 3 x 3 bundle of lines one voxel apart (one voxel's value put faces 0.3 voxel off on an
unsmoothed noisy look); exact EDT, then the nearest face plane among the sites within 2 voxels.

**Loss.** Per term, weighted squared error over (EMA of the weighted target variance): each term reads 1 - R^2, the mean scores 1.
SSL-masked voxels weigh 1, visible voxels r = f / (1 - f) (at most 1), f the measured masked share, so masked and visible carry
equal weight; `sgeo_monitor` gives each term's loss at masked and visible voxels separately. One balancer slot, `SSL_GEOM` = 5, for
the group (4 is the planned void head). Hook: `ssl_head_geom(s, q, tgt, wt)` before `ssl_head_rows` at K = 32.

**Fibre layer (row 30) feasibility, measured.** Half-vs-half fibre-axis agreement in depth along the normal: PHerc0343P 2.2 um shows
two crossed layers in 1 of 4 regions (in-layer 0.77-0.91 against front-back 0.14-0.25, held at 4.4 and 8.9 um pooling; per-voxel AUC
0.64-0.66 against a block axis); the other three regions weak or none. Native 8.64 and 9.36 um scans: no reproducible axis (AUC 0.50,
0.52). Paris4 78 keV 2.4-9.6 um: the axis estimate fails (coherence 0.02-0.11). Row 30 stays empty; it may return with
cross-resolution distillation from fine scans.

**Tests (all on synthetic sheets).** `sgeoplane` (pitch 10/14/20, three looks: normal median 0.35-0.83 deg, pitch 0.09-0.26 %, SDF
median 0.07-0.21 voxels), `sgeocyl` (0.52 deg), `sgeosym` (48 symmetries: normal 8.6e-8, pitch 2.1e-7; SDF max 0.036 P at 0.65 % of
voxels, from distance-transform ties), `sgeoloss` (numerical gradient), `gsgeo` (device against reference), `gsgeobench`, `sgeorows` (K = 32 against 19, checkpoint
19 -> 32, the hook).

**Memory.** Training arena (`gnet_bytes`, GiB) at K = 32: 256^3 4.25, 512^3 31.99 (K = 19: 3.43 / 25.49). On top: targets and weights,
48 B per voxel (0.81 GB at 256^3, 6.4 GB at 512^3), and the device work of `sgeo_targets` (`sgeo_bytes`: 83 B per voxel, measured 0.93 GB at 224^3 and 1.39 GB at 256^3; 11.1 GB at 512^3 by
the same formula). Time per view (`gsgeobench`, PRO 6000 MIG 1g.24gb): 141 ms at 224^3, 209 ms at 256^3, after moving the per-voxel
face, distance and cell-pitch kernels to fp32 (FP64 runs at 1/64 rate on these cards) and the smoothing to shared-memory tiles
(512 / 772 ms before). Building `src/ssl_geom.cu` with `SGEO_PROF` defined
to 1 (a compile-time switch; ultra reads no environment) prints the per-stage times. At 512^3
K = 32 needs the PRO 6000; desk runs use 256^3 arenas.

**Open.** Loader wiring: `sgeo_look` per view needs the scan's blur (not stored in `svol` today), sigma_c (the corpus maximum), air and
papyrus levels after equalisation (`svol.lev`); `ssl_data` is ssl-b-2's.

# Relative position (B)

Status: design approved 2026-12-02; head, pools and tests built (`src/ssl_rel.{h,c,cu}`, `ssl_rel_test.c`); off in real runs until
the DINO collapse is fixed; not yet wired into the trainer.

**What.** Two crops of one arena (one forward), each pooled to a token over its interior cells of the bottleneck tap. A head on
[x_A, x_B] (2 cg -> 256 -> 256 -> 4, gelu, host fp32, Adam) predicts the offset of B's centre from A's (in units of the box side) and
log2(1 + sheets crossed on the segment between the centres). Sheets crossed = sign changes of the row-29 SDF target along the segment,
halved (`srel_crossings`); a segment through no-data scores the offset only. Each term is normalised by the EMA of its target variance
(reads 1 - R^2, as the geometry rows). The token gradient is spread evenly over the pooled cells and added to the global tap's gradient
under balancer slot `SSL_REL` = 8.

**Against trivial cues.** Zero padding gives position away (ssl-d's edge probe: AUC 0.878 on a random-init net, bottleneck 0.840).
So: both crops lie in one arena and are pooled over INTERIOR cells only. The margin is the smallest at which the edge probe on the
pooled cells reads AUC <= 0.55. That is to be measured: a sweep at margins 16-64 voxels did not fit in a 30-minute card hold (probe
boxes read from the NAS at about 5 s each). Crop placement in the arena is drawn independently of the offset. Controls, all of which
must stay at chance:
- offset R^2 from a random-init net;
- a shuffled partner (`srel_eval(.., shuffle 1)`);
- tokens of per-crop grey statistics.

**Tests.**
- `srelgrad`: numerical gradient of the head and of the tap through the pools.
- `srelfit`: tokens that carry position reach held-out 1 - R^2 0.006 (offset) and 0.008 (crossings); a shuffled partner gives 3.1 and
  1.8; noise tokens give 1.9 and 0.93.
- `srelcross`: 200 segments through planar sheets, all counts exact.
- `gsrel`: device pools and spread against the reference (tokens identical, tap gradient 6e-8 of 0.55).

# Cross-scan consistency (approved 2026-12-02; built, not switched on until the DINO collapse is fixed)

**Goal.** Features of one physical place agree across different scans of it, which trains away the scan-specific look. The
measure is ssl-d-2's 137 keV Paris4 transfer test. The 137 keV and 1.129 um Paris4 crops stay held out, so that test sees an
unseen look shift.

**Pairs** (ssl-b-2's loader, `ssld_opt.pair_every`): about 16 volcomp registration records whose two scans are both in the
corpus at an 8-9 um level and not held out. Each pair is an `ssld_sample` with `pair = 1`: v[0] is scan A on its own grid, v[1]
is scan B resampled onto A's grid. Each view has its own crop offset, symmetry, shift and look draw. `map` is the token cell map
(8-voxel tokens = d_3 cells), `valid` marks the tokens of B that lie inside B's data, and `score` covers every valid token
mapped at least 32 voxels from every face, with no masking. The guard runs on both scans and the held list applies to pairs.

**Loss.** Prototype matching with the existing heads, prototypes and Sinkhorn: the teacher on one scan's view and the student on
the other's, in both directions. Dense: every scored token of the overlap, through `ssl_student_dense`. Global: the token pooled
over the overlap box, through `ssl_student_global`, with no KoLeo on pair tokens. Pair teacher rows join the step's Sinkhorn with
the other rows. Direct feature regression was rejected: L2 between features is met by constant features, so it would need
variance terms of its own, and fp4 feature noise sets a floor on it.

**Slots and weight.** `ssl_student_slots(s, SSL_XGLOBAL, SSL_XDENSE)` around a pair's student calls (slots 7 and 6): each enters
at RMS 1 like DINO and iBOT. The weight is then set only by how many pair places a step draws (`pair_every`, to be set by
measurement). The monitors keep pairs apart: `loss[4]` (cross-scan DINO), `loss[5]` (cross-scan iBOT), `agree_x`.

**Collapse.** Nothing new: the teacher-side centring and Sinkhorn, the EMA teacher and KoLeo as before, and the pair loss never
runs without DINO and iBOT. ssl-d-2's scan-identity probe on global tokens should fall.

**Test** (`sslxscan`, `gsslxscan`): two synthetic scans of the same places, the second with half of the content dims inverted (a
contrast inversion), with a trainable linear backbone, 1,000 steps each. Plain two-view training (both views from one scan): the
cross-scan margin (same place across scans minus other places) goes from -0.053 / -0.075 to 0.069 / -0.026 (global / dense).
With pairs it goes to 0.998 / 0.948, the cross-scan dense loss falls from 1.80 to 1.20, and the same-scan margins hold (0.957 /
0.925 against 0.968 / 0.983). No monitor trips in either run. The device (`gsslxscan`, RTX PRO 6000 MIG slice) gives the same: plain
0.065 / -0.026, with pairs 0.998 / 0.948.

# Heads' step: derived from the backbone (2026-12-02)

**Why.** The heads' own Adam at lr 1e-3 moved W1-W3 by 5.7 % of their norm at step 1 (1.4 % at step 10), while the backbone (adaptive
Muon) moved 1.2-2.8e-4 per conv, and the prototypes V moved 60x less than W1-W3 at any single lr. At that step size the dense head
drifted to the marginal, the EMA head followed, and the teacher's raw dense usage went from 6.65 to 0.002 nats in 300 steps, even with
iBOT's backbone gradient zeroed. At lr 3.5e-6 (about 2e-4 relative on W1-W3) there was no collapse in 300 steps. These are ssl-a-2's
desk arms resumed from a 1,300-step MGM warm start (upd.tsv: ||dW|| / ||W|| per step).

**Rule** (`ssl_cfg.rel = 1`, the default; `ssl_rel(s, r)` before each `ssl_apply`).
- r is the backbone's MEDIAN per-tensor relative update ||dW|| / ||W|| of the same optimiser step (over its 44 convs).
- Each head tensor steps in the heads' optimiser's direction, with step RMS = r x RMS(W) for W1, W2, W3 and the prototypes V. A bias
  uses its layer matrix's RMS (biases start at 0).
- No step-size constant, and no warm-up of its own, since r comes from the backbone. `ssl_cfg.lr` is unused while rel is on, and a
  checkpoint's optimiser step size never overrides the configuration.
- A step without r: the heads and their teacher do not move, and `ssl_mon.norel` counts it. Health warns on any non-zero norel, and
  the trainer asserts on its first step that r was given while rel is on.

**Tests.** `sslrel` / `gsslrel`: all 14 head tensors step at r x their reference RMS (worst error 6e-5, CPU and device), in the plain
optimiser's direction (cosine 1.000000), not at all without r (counted in norel), and independently of lr and of a checkpoint's step
size. A synthetic run whose heads step by its backbone's relative update reaches margins 0.994 / 0.940 (global / dense), against
0.972 / 0.872 with Adam at lr 1e-3.

# Global teacher queue (built 2026-12-03; off until the centre-drift data decides)

**Why.** A step has few global teacher tokens (8 with 4 places), so centring over a step cannot spread the global targets, and
Sinkhorn over 8 rows cannot reach equipartition over K_g prototypes. In ssl-a-2's long runs the targets' argmax usage narrowed while the
targets stayed fairly flat: long4 (K_g 4096) ent_g_t 4.33 -> 3.26 of ln 800 over steps 1600-1800, long5 (K_g 256) 3.88 -> 2.43 of
ln 256 over 1600-1900.

**What.** With `ssl_cfg.gq` on, the global targets come from Sinkhorn over the step's teacher global rows plus a FIFO queue of the
teacher's unit global embeddings of the last gq global tokens. This is the dense queue's device: E = exp((l - 1) / tt), the queue's
rows scored against the teacher's current prototypes, sk_iters iterations, and the step's rows normalised as targets. Centring is not
applied while the queue is on, though its EMA still runs. The queue is used only once full and from `gq_from` (0). Tokens pooled over
no cell do not enter it. It rides in the checkpoint as `ssl_gq`; a checkpoint without it, or of another length, fills afresh.

**Length (derived).** gq < 0 gives SSL_GQ_F x K_g rows, rounded up to 16; the trainer logs `ssl_gq_len`. Sinkhorn's equipartition
needs at least K_g rows, so the factor is at least 1. `sslgq` measures the rest: a synthetic run with 8 global tokens a step, K_g 64,
1600 steps.

| gq | usage of the global targets (lowest after fill, over max) | margins global / dense |
|---|---|---|
| off (centring) | 0.570 | 0.980 / 0.985 |
| 0.5 x K_g | 0.971 | 0.987 / 0.985 |
| 1 x K_g | 0.975 | 0.993 / 0.985 |
| 2 x K_g | 0.981 | 0.998 / 0.985 |
| 4 x K_g | 0.980 | 0.996 / 0.985 |

The smallest factor >= 1 within 0.01 of the larger ones is 1, so SSL_GQ_F = 1, and sslgq asserts it stays so.

**Staleness.** At the real default (K_g 4,096, 8 global tokens a step) the oldest row is 512 steps old. In that time the teacher
(EMA 0.994) replaces 95 % of its weights. The rows' logits are recomputed against the current prototypes every step, so only the
embeddings are that old. In the synthetic run the teacher's embedding of fixed inputs keeps cosine 0.994-0.997 over 300 steps. A real
run should log the same drift before the queue is turned on.

**Tests.** `sslgq` / `gsslgq`: targets with a full queue equal the definition (1e-16 CPU), and a queue of the step's own rows leaves
them at Sinkhorn over the step alone (6e-8). `sslckpt`: the queue survives save / load.

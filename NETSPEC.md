# ultra network spec (fixed 2026-12-01)

The contract between the network, the kernels, the CPU reference and the pipeline. One network, one shape, one
training window. The architecture is constants in the code, not a config. Change this file first, then the code.
Line references are to `~/ufsm/src` at commit `23c6f743`.

## 1. Shapes

- A window is `n = {D, H, W}` (z, y, x), every side a multiple of 32. Voxel index `v = (z·H + y)·W + x`. Batch 1.
- Level `l = 0..5` has grid `n / 2^l` and width `w_l = 32, 64, 96, 128, 160, 192`.
- Every tensor has a multiple of 32 channels; block `b` holds channels `32b .. 32b+31`.

## 2. Network

```
x     = expand(u8)                          32 channels: c_k = clamp(v − 8k, 0, 8) − 4, k = 0..31 (lossless, fixed)
e_0   = B(x; 32 -> 32)                      the first conv reads x as is; every other conv reads relu(input)
e_l   = B(fold(e_{l-1}); 8·w_{l-1} -> w_l)  l = 1..5
m     = R^8(e_5)                            8 residual blocks at 192 channels on the 1/32 grid
d_5   = m
d_l   = B(concat(unfold(conv(d_{l+1}; w_{l+1} -> 8·w_l)), e_l); 2·w_l -> w_l)      l = 4..0
logit = conv(d_0; 32 -> 32)[:K]             fp32; rows >= K are zero
```

- `conv` is always: 3x3x3, stride 1, zero padding, tap `t = (kz·3 + ky)·3 + kx`, offsets `k − 1`, plus a bias.
- `B(x; a -> b) = conv(conv(x; a -> b); b -> b)`. `R(x) = x + s·(conv(conv(x)))`, `s` a learned scalar, initial `1/√8` (user decision,
  2026-12-04; before, 0). Reason: started at 0, the 8 scales stayed near 0 in every run, supervised included (ssl-audit F4; ft/run-rand
  −0.028 … 0.078, the step-600 checkpoints below 0.04), so the bottleneck's ~16M weights barely trained. Derived: a He-initialised branch
  keeps its input's size, so each block adds `s²` of its input's variance and the 8 blocks together about the input's own (`8·s² = 1`);
  measured at init on a CPU net, the tower's output RMS is 1.22x its input's (test `resinit`; 1.15x with the former MX4 stream). Only a fresh random init changes:
  checkpoints keep their stored `s`, `init_restd`'s reference (this run's own random init) has the new start, `ckmix` re-initialises
  convs and leaves `s` as stored.
- **Stored tensors are pre-activation.** The activation is ReLU, applied by the reader (on MX4: clear the nibbles
  whose sign bit is set, exact). `fold`, `unfold` and `concat` therefore commute with it.
- `fold`: sub-voxel `s = (z&1)·4 + (y&1)·2 + (x&1)`, folded channel `s·w + c`; a copy of whole MX blocks.
  `unfold` is its inverse. `concat` is `[up | skip]`, also a copy of blocks.
- 44 convs in this order: `e0a e0b`, `e1a e1b … e5a e5b`, `r1a r1b … r8a r8b`, then for `l = 4..0`: `u_l d_la d_lb`,
  then `head`. About 54.0M weights; about 380k multiply-adds per input voxel; theoretical field about 1,525 voxels
  (corner to corner of 512^3 needs 1,023).

**Weights.** No normalisation layers. Every conv uses scaled weight standardisation, computed on the host from the
fp32 master weights before each forward: per output channel `c`, over its fan-in `N = 27·Cin`,
`W'_c = g_c · gain · (W_c − mean(W_c)) / (std(W_c) · sqrt(N))`, `g_c` learned (initial 1),
`gain = sqrt(2 / (1 − 1/π))` for convs reading `relu(input)` and 1 for `e0a`. The gradient is mapped back through the
standardisation on the host. Master weights start He normal; biases 0. Each up conv `u_l` starts with the same weights
for all 8 sub-voxel rows of a channel (nearest-neighbour upsampling at step 0). Residual convs fold `s` on the host.

## 3. Precision

| Tensor | Format | Rounding |
|---|---|---|
| Stored activations | MX4 | round to nearest, in training and inference |
| The tower's residual stream `m_0 .. m_8` (e5b, r_kb outputs) | bf16, beside its MX4 copy | round to nearest even |
| Activation gradients | MX4 | exact stochastic rounding (SR), always |
| Conv weights on device | e2m1 + one ue8m0 scale per (tap, co, 32-ci block) | RN from the standardised fp32 weights, every step |
| Weight-gradient operands | e2m1 + one scale per (channel, 32 x-consecutive voxels) | `relu(x)`: RN; `gy`: exact SR |
| Master weights, gains, biases, scales, optimiser state, EMA, gradient sums, loss | fp32 (fixed-order sums; host totals in double) | – |
| Logits | fp32 `[K][V]` | – |

fp4 activations are the user's decision (2026-12-01), not conditional on a test.

**The tower's residual stream is carried in bf16; the convs read its MX4 quantisation (user 2026-12-04).** e5b and every
r_kb compute `v = (bias + res) + conv` in fp32 and store it twice: bf16 (RN, `src/bf16.h`) as the stream, and MX4 (RN) as the
input of the next conv (r_(k+1)a, u_4) and of the taps; r_kb's `res` is `m_{k-1}`'s bf16, not its MX4. Reason (ssl-a-2,
`ultra resq`, f4): with MX4 storage trained checkpoints kept only 0.01-0.70 of each block's addition, since an addition
below ~5 % of the stream rounds away (e2m1 steps are 33-50 % of a value); bf16 keeps ~1.00, fp8 loses 1-2 %. `ultra test
resbf16` (2 % additions, 64^3): bf16 keeps 0.996-1.003 per block, MX4 storage 0.18-0.80 and 0.12 over the tower. Cost: 192
channels at 1/32 resolution (14 MB at 512^3) and the tower is ~0.25 % of the FLOPs. The gradient `dL/dm_k` stays MX4 with
exact SR: unbiased (same test: SR keeps a 2 % addition at 0.99-1.00 on average over draws), so nothing rounds away in
expectation. Device: the bf16 planes `[192][V5]` follow the MX4 bytes of the same arena instance (`gplan.h` GT_A), so every
recompute / host-copy policy carries them; conv_p `yb` / `resb` (`conv.h`). The CPU path stores them in `ref.mb`.
Checkpoints do not change (activations only).

**MX4 tensor** (ufsm's layout, `lp_common.cuh:101-107`, N = 1):
- `q[blk][v][16]` bytes: channel `c` of the block is nibble `c & 1` (low first) of byte `c >> 1`.
- `s[blk][v]`: ue8m0 scale, value = `dec(nibble) · 2^(s − 127)`; `0xFF` marks a non-finite block.
- e2m1 nibble: bit 3 sign, bits 0-2 index into `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`.
- Scale: `mx_exp` (`lp_common.cuh:493-501`): `e = ceil(log2(amax / 6))` clamped to [−126, 126]. amax propagates NaN.
- SR: exact stochastic rounding (`lp_common.cuh:557-612`) driven by `sr_hash(seed, key)`,
  `seed = mx_seed(run seed, step, conv index, role)`, `key = (blk·V + v)·4 + word`. `src/mx.h` is normative.
- `expand` output uses scale byte 127.

Backward-data is the same conv with weights flipped (`t -> 26 − t`) and transposed, re-quantised from fp32 with blocks
along the new input axis, masked by `stored input > 0`. Where this file is silent, `src/ref.c` in fp4 mode is the
definition.

**Closeness, not exactness (user, 2026-12-01).** Bit-exactness and determinism are not goals anywhere in ultra: not
between GPU and CPU, between runs, between cards, or across a resume. Any non-determinism is acceptable as long as
results stay within a stated tolerance. So: atomics and any summation order are allowed, rounding randomness need not
be reproducible, and tests compare against the reference with tolerances (error statistics, loss curves, metrics),
never byte equality. Existing bit-exact tests may stay while they pass for free; none may block a faster kernel.
What stays exact is logic, not arithmetic: 0 is mask, class sets, the reserved-region guard, array shapes.

**Floating point: fast-math everywhere (user, 2026-12-01).** All code is compiled with full fast / unsafe math: host
code with `-ffast-math` (sums reordered and vectorised, `a * b + c` rounded once, `x / c` as `x * (1 / c)`, no signed
zeros, comparisons and arithmetic taken to see only finite numbers), device code with `--cuda-fast-math`. `main` sets
flush-to-zero and denormals-are-zero before any thread exists (`fp_flush_denormals`), as the device has in every
kernel. The code is written to be right under that, by construction and not by what an optimiser happens to leave
alone. The rules, for host and device code alike (`src/fp.h` has the host helpers and says the same):

- **Non-finite values are detected by their bits**: `fp_isnan`, `fp_isinf`, `fp_isfinite`, `fp_signbit` (exponent
  field tests on the representation; `e2m1_rn`, `mx_exp`, `mx_amax` in `src/mx.h` already work this way). Never
  `x != x`, `x - x == 0`, or a comparison written in the negative to catch NaN (`!(a > b)`): write the finiteness test
  and the positive comparison. The training loop's skip-non-finite-step guard, the optimiser's, the loss and the
  checkpoint and metadata validation all go through the helpers.
- **NaN as "no value"** is allowed where the value is only stored, passed and printed until `fp_isnan` /
  `fp_isfinite` reads it (the face map of `label.c`, the optional measurements of `norm.c`: `null` in their JSON).
  mcc carries values faithfully - assign, select, load, store, call, bit test - under every option; only comparisons
  and arithmetic are licensed to assume finiteness. Nothing is decided by arithmetic on a possible NaN: a decision
  (is this scan usable, is this transform complete) tests finiteness first, then compares.
- **No infinite seeds**: a running minimum starts at `DBL_MAX` / `FLT_MAX`, a maximum at their negatives.
- **A cast to an integer** is preceded by a finiteness and range test (`fp_int`); a range test alone does not stop NaN.
- **Signs** are read with `fp_signbit` and set with `fp_setsign32/64`; `-x` is not a way to make `-0`.
- **Sorting**: comparators are `fp_cmp` (numbers ascending, NaN last), a strict weak order whatever the data.
- **Tests** state a tolerance with `fp_lt` / `fp_le`, which are false for NaN, so a NaN result fails; no exact float
  equality between two computations (the same formula in two files may be contracted differently). Exactness that is
  logic stays exact and is integer arithmetic: the e2m1 / MX4 packing (`src/mx.h`: codes, scale bytes and RN ties on
  the bits; the SR draw is products by powers of two and one rounding), so host and device bytes still agree.
- **Strict regions**: a function whose result must be one particular IEEE rounding is marked `FP_STRICT`
  (`__attribute__((optimize("no-fast-math")))`, which mcc honours per function and does not inline into fast code).
  There are three, all in `norm.c`: `norm_window_u8`, `norm_window_u16`, `norm_rewindow` - the published export
  formula `rint((f - lo) / (hi - lo) * 255)` with ties to even, a data format - and the two tests that state its
  exact halves. `third_party/volcomp.h` marks its inverse transform the same way.
- **Accuracy is not determinism**: sums over many terms accumulate in double (or in fixed partials, as the reference
  and the optimiser do); that survives fast-math. No sum is ordered or compensated for reproducibility's sake.

Test `fp` checks the helpers on values the optimiser cannot follow, flush-to-zero, sorting with NaN, and that an
`FP_STRICT` function keeps a compensated sum, a 2^52 rounding and a NaN comparison at the build's own flags.

## 4. Output and loss

- Ink task, K = 3 exclusive classes by softmax: `0 = void`, `1 = papyrus without ink`, `2 = ink`.
- Per voxel an allowed-class set `S` (u8 bitmask, bit k = class k) and a weight `w` (u8, 0 = ignore):
  `loss = Σ w · (−log Σ_{k∈S} p_k) / max(Σ w, 1)`, `dL/dz_k = w · (p_k − [k∈S]·p_k / Σ_{j∈S} p_j) / max(Σ w, 1)`.
- Targets: void (value `< T_void`, farther than `R_void` from material) `S = {void}`; labelled band at the face
  `S = {ink}` or `{papyrus}`; other material `S = {papyrus, ink}`; unlabelled voxels within `R_void` of a face and
  mask voxels (value 0) `w = 0`. Class weights are inverse class frequency among supervised voxels.
- The first training run has the ink task only. Later tasks add head rows; regressions are multiplied by
  `1 − p_void`, have zero loss weight in void, and each loss is scaled by the gradient-RMS balancer of docs/SSL.md 3 (no learned log-variance).
- Further tasks occupy further row groups, each its own softmax: grey 3-18 (16 bins, masked grey model), surface 19-20, fibre
  21-23, geometry 24-31 (regression rows, docs/SSL.md). K (rows in use: 3, 19, 21, 24 or 32) is a run setting recorded in the checkpoint and always ends on a group
  boundary; ink keeps rows 0-2 and this section's loss for every K.

## 5. Windows, data, hardware

- Training window 512x512x512, the only size; no crop simulation; full run on one RTX PRO 6000 (96 GB). The device arena of
  every call is planned by liveness (`src/gplan.c`: an op list over tensor instances, first-fit placement). What the backward
  needs is kept on the device, copied to pinned host memory after its last forward reader and back one backward conv ahead
  (on a second stream), or computed again in the backward (the forward convs round to nearest with no random draw, so a
  second run gives the same bytes). The policy is one knob, cfg `recompute` (`gnet_recompute`): a rung of the call's ladder,
  the Pareto front of measured step time against arena bytes over level 0 (store / `e_0a`, `u_0`, `d_0a` again once / that,
  with `d_0a`'s backward-data split in two and `e_0b` on the host), level 1 (store / again once / host) and levels 2-4
  (store / host); -1 (default) is per call the fastest rung whose arena fits the device memory free (or `gnet_budget`) and
  whose host copies fit the host RAM beyond 16 GB. Without the knob: `e_0a`, `u_0` and `d_0a` again once. Every rung gives
  the same gradients up to the order of float sums (test `grecompute`). Tests on 16 GB cards run the same code at a smaller
  multiple of 32.
  Z-slabs (r6) go past what fits whole: the level-0 convs run per slab of z planes, each with the planes its counted outputs
  depend on computed again around it (inference `gnet_infer_slab`: 4 before `e_1a`, 6 before the head; training `gnet_grad_slab`:
  4 for `e_0a` .. `e_1a`, 10 for `u_0` .. the head and the loss), levels 1-5 on the whole window, the level-1 tensors at the
  border (`e_1a`'s and `d_1b`'s outputs, their gradients) and `d_0a`'s skip gradient kept whole. A slab draws the window's SR keys
  and its weight gradients count only its own output planes, so slabs give the window's probabilities to the bit and its loss and
  gradients up to the order of float sums (tests `ginfslab`, `gtrainslab`).
  Training uses slabs by cfg `slab`: 0 (default) never, S > 0 slabs of S planes, -1 only when the window does not fit whole in
  its least recompute rung (`gnet_slab_plan`; test `gtrain_slab`). On the 5060 Ti: 512^3 whole 2.5 s/step against slabs of 128
  2.8 s (whole is faster while it fits); 576^3 and 608^3 run in slabs (~4.1 and ~4.6 s/step); 640^3 fits neither way (the coarse
  part on the window). The per-conv intro statistics are not taken on slab windows.
- First run trains on the two labelled fragments only (PHerc0343P, PHerc0500P2). ESRF BM18 2025-2026 scans only.
- Inference window 2.5 mm per side: 288 voxels at 8.64 um; 264 at 9.362 um, zero-padded to 288 and cropped back.
  The prize crop is one window (`predict --crop`). A region (`predict --box`) is tiled by windows W^3 at stride s, blended
  with a separable integer ramp over the overlap L = W - s (weights sum to (L + 1)^3 everywhere); output chunks s^3 depend
  on their own windows only, so z-range splits, resumed runs and column blocks give the same bytes (tests `pvol`, `gpvol`).
  Stride: the checkpoint's `infer_stride`, else 3/4 W. `ultra seamtest` measures the mean |p_A - p_B| of two windows shifted
  W/2 against the distance to the nearer border: on Paris4 L2 (base1, 36 pairs) it falls from 0.063 at the border to a
  plateau of 0.018 by ~29 voxels for both W 288 and 192, so s = 230 for W 288 (overlap 58). One box of one scan; seamtest
  takes several regions (`--ct A --box B` repeated, any scans) and keeps the largest h, and `--write NEW` writes a copy of
  the checkpoint carrying the window, stride and the regions measured (the checkpoint itself is never rewritten; a copy is
  refused if the checkpoint changed while it was measured). An all-zero window is not run
  (it outputs zero). Output `round(255·p_ink)`, prior-corrected, OME-Zarr v2 with a completion marker written last.
- Input is the raw u8 crop; nothing is normalised per crop or per scroll at inference. One fixed repair is applied to
  every window, in training, evaluation and inference alike (`zfill`, `src/fill.c`): a 0 voxel with no other 0 in the
  7x7x7 cube around it (clipped to the window) is a dropout inside the dense volume, not mask, and is replaced by the
  rounded mean of its face neighbours. Larger zero regions stay 0 = mask. Targets are computed after the repair. Samples from scans exported
  with another window are re-windowed onto the evaluation recipe when cut (`ultra norm`, `docs/SCANS.md`).
- **Masked regions are skipped (user decision 2026-12-01).** The skip mask is the data mask alone: `M_0(v) = (ct[v] == 0)` on the
  repaired crop, so it is computed from the crop itself, the same in training, evaluation and inference; labels, loss weights and
  anything outside the crop never enter it. A cell of level `l` is masked when all eight of its children are (`M_l` = AND over the
  `2^l` cube). Every stored tensor is zero at the masked cells of its own level: `x` (not `expand(0)`), every conv output
  after bias, gain and residual, and the unfolded up part of each concat (a masked fine voxel under a live coarse cell). Convs
  read those zeros as they read the padding at the window edge. Masked voxels carry no loss (their weight counts as 0) and their
  output probabilities are 0 for every class; their logits are not defined. Backward: the gradient of every stored tensor is zero
  at its masked cells, so nothing flows into or out of the mask and masked outputs add nothing to a weight or bias gradient.
  Weight standardisation is over weights and is unchanged. The kernels may skip any tile whose output cells are all masked; tensors
  stay dense. A net trained before this computes a different function near and inside masked regions: such checkpoints are refused
  by `net_load` (checkpoint tensor `net` = 2, `NET_VERSION`; the header line `net 2`). Tests: `refmask` (zeros, invariance,
  probabilities), the fp64 gradient check with a planted mask, `gparity` with a planted mask on the device. On the device the mask
  is built from the uploaded CT each window (per cell of every level, per tile); a conv writes zeros for a fully masked tile and
  computes nothing, the masked voxels of partly masked tiles are zeroed after it, the weight gradient skips masked segments and
  K-steps whose gradient is all masked, and a level with no masked cell runs the unmasked kernels. Measured (24 GB slice, real
  512^3 training windows): 2.65 s per step with no mask, 2.62 at 10 % mask, 2.05 at 36 % (the median window), 1.13 at 79 %.
- **Ingest once (planned, `ultra ingest`).** Each source volume is downloaded once from the published uncompressed
  zarr, repaired (`zfill`), mapped onto the evaluation recipe if it was exported with another recipe (window LUT plus
  the measured gain, `ultra norm`), compressed and written with its provenance (source URL, operations, tables). All
  training reads the ingested stores. Per-scroll and per-corpus equalisation, normalisation and regularisation of
  any volume, the Grand Prize volumes included, is allowed (user decision, 2026-12-01). Whatever ingest does to a
  volume, `predict` does the same to it, so training and inference see the same data. Each step is one published
  procedure applied to every scroll; its per-scan numbers are measured on the non-reserved region and listed in the
  release. Every equalisation step is adopted on a paired training comparison, not by default.
- Storage: ingested stores are archived on the NAS (`~/nas`, about 20 TB free, about 100 MB/s); training reads local
  copies under `/vesuvius/ultra`. Labelled fragment data is kept lossless.
- **Working codec: volcomp** (user, 2026-12-01), decoded on the CPU; an exact mask is stored beside it so 0 stays 0
  and no nonzero voxel decodes to 0. A closed-loop pyramid codec was built and measured 7-20x larger on scroll data
  and deleted (`docs/CODEC.md`). A GPU decoder only if the host is measured to be the bottleneck.
- Every array on disk is zarr (v2 or v3), u8. CT from the volcomp volumes; `predict` also reads published zarr v2.
- A sample is one zarr group: `ct`, `ink` (0 no ink, 255 ink, 128 outside the label mask), `dep` (depth from the
  CT-found face, quarter-voxels + 128; 0 = none), provenance in the attributes.
- Blackwell only (RTX line, fp4 tensor cores). The CPU reference is the definition and the run-anywhere fallback.

## 6. Constants policy and optimiser

Rule (user): as much as possible learned or adaptive, as few hand-set numbers as possible. A new hand-set number
needs a reason written next to it.

| Kind | Examples |
|---|---|
| Adapted during training | step size (DoG), cooling schedule (autocool) |
| Learned by gradient | conv weights, biases, gains, residual scales, the grey-level curve (expand + first conv), task weights |
| Measured from data by a command, stored in the checkpoint | `T_void`, `R_void`, label band depth (band audit), class weights, augmentation ranges (`ultra norm`), inference stride (seam test) |
| Derived | the standardisation gain, He initialisation, window sizes (rules and memory) |
| Measured every step | each matrix row's step scale (its own weight standard deviation), each matrix's signal ratio (its momentum against its running gradient norm) |
| Hand-set (the whole list) | number of training steps (budget, set after timing); the base step `lr` = DoG's `eta0` = 1e-3 (`opt.c`; DoG adapts from it, cap `DOGMAX` 2 x, kappa EMA 0.98); momentum 0.95, NorMuon's row second-moment EMA 0.95, 5 Newton-Schulz iterations, Adam betas 0.9 / 0.99, EMA 0.999 and the controllers' thresholds (ufsm's defaults, not tuned); the division guards 1e-8 (Adam) and 1e-7 (Frobenius norm and row scale; they only keep a zero gradient finite); data side (`data.c`): sampler block `BS` 32 and streaming slab 64 planes (granularity, not tuned), hold-out share `HOLDOUT` 0.15 and label guard `GUARD` 160 voxels (the earlier cfg defaults, not tuned), host RAM that must stay available `KEEP` 16 GB (the user's rule), zarr chunk cache `ZCACHE` 512 MiB (a read's chunks) |

- Optimiser: adaptive Muon lifted from ufsm (`admctl.h`, `nn_opt.cu`; DESIGN.md 2026-11-14 and 11-19). Conv weight
  matrices (`Co x 27·Ci`): NorMuon, each output row's step relative to that row's own weight scale and each matrix's
  step scaled by its signal ratio (below). Step size: DoG with online kappa. Schedule: autocool. Gains, biases,
  scales: Adam under the same global factor. No weight decay. EMA weights for inference; non-finite steps skipped.
- **Matrix steps are relative (2026-12-01).** Row `c` of a matrix moves by `f · σ_c · D_c`: `D` is NorMuon's direction
  at element RMS 1, `σ_c = std(W_c)` is the population standard deviation the standardisation divides by. A
  standardised row's function depends only on the direction of `W_c − mean(W_c)`, so the quantity that matters is
  the angle of the step, `|ΔW_c| / |W_c − mean| = f`, and that is what the step size now is: the update / weight
  ratio per step, the same for every row whatever its fan-in and however its master norm has drifted. No constant:
  `σ_c` is measured from the weights each step. Reason: the first GPU runs used a fixed element RMS `0.2 f`
  (Moonlight's AdamW-matched scale), which against He masters (`σ = sqrt(2/N)`) is a ratio `0.2 f sqrt(N/2)`: 0.4%
  to 2.6% per step at `f = 1e-3`, largest in the fold convs (N up to 34,560), 2x more under DoG's cap. The
  pre-activations ran away through the depth, starting at those convs (loss 2e4 at step 170; in the step-600
  checkpoints, on a planted 64^3 window, RMS 1e5-1e6 with gains 0.8-1.2, biases below 0.3 and residual scales below
  0.04) and left a net whose levels 2-5 are dead in one run. ufsm trained normalised nets at ratios 0.1-0.3%.
- **Signal ratio (2026-12-01).** Each matrix's step is also multiplied by `q = min(1, (1 − 0.95)·|x|_F / sqrt(v̂))`,
  `x` its Nesterov momentum and `v̂` the bias-corrected EMA (0.99) of its `|g|_F²`: Adam's `m̂ / sqrt(v̂)` for a whole
  matrix. Reason: Muon divides `x` by its own norm, so its step does not shrink when the gradient does. With the
  relative step alone, a fitted 64^3 window kept every row turning at the full ratio, the logit scale grew 4-5% per
  step (about the number of convs on the path times the ratio; the learned gains stayed flat) and one step overshot:
  loss 1.4e-5 to 0.79 at step 136 (kind 2), 2.7e-4 to 0.11 at step 101 (kind 1). AdamW's update / weight ratio on
  the same window falls from 0.9% to 0.015% in 90 steps. `q` is `1 − 0.95^(t+1)` on the first steps (the momentum is
  not bias-corrected, which gives a warm-up of about 45 steps), 1 for a steady gradient, about 0.17 on pure noise,
  below that when successive gradients oppose each other. No new constant: 0.95 and 0.99 are the momentum and
  Adam's beta2. The former hand-set element RMS 0.2 ("AdamW's typical update RMS") stood in for this ratio.
- The network keeps one mode no optimiser rule removes: every conv on the path can raise its gain by turning its
  rows toward the input's mean pattern, so the output scale is a product over about 36 convs and a relative change
  `r` per conv is up to `36·r` at the logits. AdamW at step size 1e-3 diverges on the 64^3 overfit (loss 955 at
  step 3; 3e-4 trains). The step size of kinds 1 and 2 (a ratio) and of kind 0 (Adam's element step) are different
  quantities and are set separately.
- That code's GPU training comparison never ran in ufsm, so the first real run pairs it against plain NorMuon and
  AdamW; the losers are deleted.

## 7. Host interface

```c
typedef struct net net;
net   *net_open(int gpu, uint64_t seed);         /* gpu < 0: CPU reference; optimiser kind 2 */
void   net_opt(net *, int kind);                 /* optimiser kind (opt_open's), before net_load and the first step */
void   net_close(net *);
void   net_load(net *, const ckpt *);
void   net_save(const net *, ckpt *);
/* forward + backward for one window; leaves the gradient in the net; returns the loss */
double net_grad(net *, const uint8_t *ct, const uint8_t *set, const uint8_t *weight, const int n[3], uint64_t step);
void   net_apply(net *);                         /* optimiser step + EMA on the stored gradient */
void   net_infer(net *, const uint8_t *ct, const int n[3], uint8_t *prob);   /* K planes, round(255·p_k), EMA weights */

/* optimiser (src/opt.h): flat fp32 parameter and gradient arrays; a segment is one conv matrix or a run of other parameters */
typedef struct { int matrix, co, k; size_t off, n; } opt_seg;      /* matrix: co x k weights at off; else n values */
typedef struct opt opt;
opt   *opt_open(int kind, const opt_seg *seg, int nseg, size_t n, uint64_t seed);   /* 0 AdamW, 1 NorMuon, 2 adaptive Muon */
void   opt_step(opt *, float *p, const float *g, float *ema);
void   opt_close(opt *);
size_t opt_state(const opt *, void *buf);        /* serialise for the checkpoint (buf null: size only) */
void   opt_restore(opt *, const void *buf, size_t n);
```

### Optimiser on the device (`src/gopt.cu`, `src/gpack.cu`; hooks in `src/net_gpu.c`)

With `gpu >= 0` the masters, the EMA, the flat gradient and the optimiser state are device arrays (outside the arena) and a
training step moves no weight and no gradient over the bus. `opt.c` and `wpack.c` stay the definition; the device agrees with
them to a tolerance (section 3), not to the bit.
- Weights: standardised (row statistics in double) and RN-packed from the device masters before each forward (`gpack_fwd`);
  the packed bytes are `wpack.c`'s. Inference packs the device EMA once per change.
- Gradient: each conv's `G`, `gb` goes through the standardisation into the flat fp32 gradient as soon as it exists (`gpack_grad`).
- Optimiser (`gopt_step`, the three kinds of `opt.c`): Newton-Schulz as the same five iterations, three products each, through
  the fp16 tensor cores with fp32 accumulation (128 x 128 tiles, K cut across blocks and summed by atomics); the fp16 operands
  move the orthogonalised update by about 1e-3 of itself. The row scale `σ_c` of the relative step is taken, on host and device
  alike, from the masters before the step (the parameters the gradient was computed at), in double per row. The signal ratio `q`
  of each matrix is computed on the device from its `|x|²` and `|g|²` sums (fp32 per thread, double atomics) and the EMA of `|g|²`,
  which stays on the device in double (the 8 bytes per segment of the optimiser state). Other sums: fp32
  per thread, double per block; the probe statistics in
  double. The constants and adaptive Muon's controllers are one header for host and device (`src/opt_k.h`); the controllers run
  on the host on 8 scalars per step. A non-finite gradient is a 4-byte flag read before anything is changed.
- Checkpoint: `net_save` downloads `p`, `ema` and the optimiser state in `opt_state`'s bytes, so checkpoints of CPU and GPU nets
  are interchangeable. Device memory beyond the arena: 1.16 GB with kind 2 (512^3: 56.65 GB in all).
- Tests: `ultra test gopt` (kinds x layer shapes against `opt.c`), `gpack` (against `wpack.c`), `gfull` (whole net, host path
  against device path). `gnet_grad(P != nullptr)` without `gnet_opt` is still the host path (`gparity`).

### The step in parts: arenas, taps, teacher (`src/net_gpu.h`, `src/arena.h`; docs/SSL.md 4a)

- **Arenas.** A step may sum the gradients of several windows ("arenas") before one optimiser step: `net_accum` (begin, add,
  end; cfg `arenas N` in `ultra train`), on the device `gnet_grad_accum` with one more fp32 array of the parameters. A plain sum:
  the optimiser's step does not depend on the gradient's scale. Arena `k` of step `s` draws its rounding from step index
  `s | k << 40`. An arena may hold several crops (`arena_pack`): one size per arena, on the grid of crops with the smallest
  volume, 32 zero voxels apart. 32 is one cell of the coarsest grid, so the separator is skipped at every level and a packed
  crop computes what the crop alone computes; the loss is normalised once over the arena.
- **Taps.** The feature of level `l` is `d_l` (`d_5 = m`), stored fp4, pre-activation, zero in skipped cells. `gnet_fwd` /
  `gnet_bwd` are `gnet_grad` in two calls; between them `gnet_tap` decodes a tap to fp32 `[cell][w_l]` and `gnet_tap_grad` hands
  in `dL/dd_l` of a loss computed outside the net (levels 1..5). The tap gradient is rounded once (exact SR, seed layer `44 + l`),
  zeroed in skipped cells and added as the residual of `u_{l-1}`'s backward-data, the conv that writes `dL/dd_l`; in `ref.c`:
  `ref.tg[l]`. A forward may stop at `d_l` (no head, no head loss): the backward then starts from that tap gradient and the convs
  after `d_l` get a zero gradient.
- **Teacher.** A third set of masters on the device, `T = rate·T + (1 − rate)·P` after a step (`gteacher_update`; `TEMA` 0.994,
  upstream's value, in `opt_k.h`), first a copy of `P`. Not the inference EMA. `gteacher_fwd` runs it forward only, in the
  inference layout, up to the level asked for; its packed weights are kept until the next update.
- Tests: `arena`, `naccum`, `reftap` (fp64 numerical derivative of the reference's tap gradient), `gaccum`, `gtile`, `gtap`,
  `gteacher`; `ultra sbench` times the parts against a plain step.

## 8. Acceptance tests on a trained checkpoint

- Effective field (`ultra erf`): a corner voxel's output responds to the input at the opposite corner of the 512^3
  window (ufsm's corner/centre definition; its bar was 0.25).
- Depth profile: predicted ink concentrated in the band at the papyrus face on held-out fragment data.
- Seam test: disagreement between overlapping crops versus distance from the crop border.
- Ink probability mass in void voxels.

## 9. Kernels

| Operation | ufsm source |
|---|---|
| conv forward / backward-data, any input and output width | `lp_f4v.cu:225-372`, `lp_f4fwd.cuh`, `nn_bwd.cu:162-245` |
| weight gradient, any widths | `lp_f4wgrad.cuh:708-1292` |
| expand; fold, unfold, concat, split, add (MX block copies); softmax class-set loss | – |
| Newton-Schulz for Muon | `nn_opt.cu` |

Nothing else is lifted: no stride-2 conv, no trilinear upsample, no GroupNorm, no 1x1x1 head kernel, no dilation.

## Details fixed by the code: optimiser (`src/opt.c`)

- Step: `p -= f·u`, `u` the update per unit step (Adam: `mhat / (sqrt(vhat) + 1e-8)`; matrices: NorMuon's direction), then
  `ema = b·ema + (1 − b)·p` with `b = min(0.999, 1 − 1/t)` at optimiser step t (opt_k.h `ema_rate`, since 2026-12-04): the running mean of
  the weights of steps 1..t up to t = 1000, the 0.999 EMA after, so it holds nothing of the weights before step 1 (an init's or the random
  ones; before, 37 % of them after 1000 steps). `f` = `opt_lr` (default 1e-3) for kinds 0 and 1; kind 2: autocool factor x DoG's eta with eta0 = `opt_lr`.
- NorMuon: Nesterov (`m = 0.95 m + g`, `x = g + 0.95 m`), `x / (|x|_F + 1e-7)`, 5 iterations of the quintic (3.4445, −4.7750, 2.0315)
  through the `Co x Co` Gram (the polar map: cfg `opt_map`, below; on the host the last three iterations are folded onto the Gram,
  `ns_fold`, the same algebra to 1e-5), rows divided by sqrt of the EMA (0.95, ufsm's default, no bias correction) of their mean square, then
  rescaled to element RMS exactly 1 over the non-zero rows, then row `c` multiplied by `σ_c`, the population standard deviation of
  master row `c` before the step (double, over its `27·Ci` values; the head's rows too, its zero rows stay zero), and by the matrix's
  `q = min(1, 0.05·|x|_F / sqrt(v / (1 − 0.99^t)))`, `v = 0.99 v + 0.01 |g|_F²` (double, one per segment, in the optimiser state right
  after its header; the state grew by 8 bytes per segment, and `opt_restore` / `gopt_restore` refuse the optimiser state of a
  checkpoint written before this by its size). For kinds 1 and 2 `f·q` is therefore the matrices' update / weight ratio
  per step; for the Adam segments (and all of kind 0) `f` is Adam's step size. Kind 2's controllers pool these steps: a matrix row
  weighs about `2 q²`, a gain or bias up to 1.
- Polar map (cfg `opt_map`, 2026-12-04, orc-2; `opt_map` / `gopt_map`, `opt_k.h`): 0 the quintic (default); 1 Polar Express (Amsel
  et al. 2025: five stages with their own coefficients, the ones of github.com/giorgioangel/orc's `_pe5.py`, after `x / (1.01 |x|_F + 1e-7)`;
  singular values [1e-3, 1] land in [0.857, 1.131], the quintic's in [0.471, 1.202]); 2 orc's Fourier map (`opt.c` `orc_dir`, after
  orc, MIT): Polar Express per frequency of the kernel's 27-point DFT (complex below 64 channels, else real and imaginary parts apart,
  recombined by their alignment with the momentum), then the inverse DFT; orc's `dc_gain` is 1 (host `opt_orc_dc` only). NorMuon's row
  scaling, `σ_c`, `q` and the relative step follow every map. Not in the optimiser state: a resume may change it. The device's orc
  buffer is allocated by `gopt_map` and counted by `gopt_bytes` / `gnet_obytes` given the map (three times the largest matrix and two batched Grams: ~90 MB for NETSPEC 2).
- Kind 2: DoG, online kappa and autocool pool every parameter (matrices and Adam segments); probe = every 64th element of the flat
  array; kappa EMA 0.98, DoG cap 2·eta0, autocool windows 100 x 3, delta 0.2, c 0.2, decay 0.5, floor 0.01 (ufsm's defaults).
- `opt_open`'s seed is unused (nothing in the optimiser is random). Matrices need `co <= k`, both multiples of 16.

## Details fixed by the code (data, 2026-12-01)

- Class weights (section 4) are over the four supervised target kinds {void}, {papyrus}, {ink}, {papyrus, ink}; the rarest gets 255,
  and the u8 weight of a voxel is that value dithered (unbiased) by a hash of (seed, window index, voxel). `set` is 7 where `w` is 0.
- T_void, R_void and the label band are sample attributes (`void_below`, `void_radius` from `ultra label --norm` / `ultra target`; `band`
  from `ultra audit`) and are copied into the checkpoint header with the class weights (docs/DATA.md section 6). T_void is the scan's
  measured valley (`ultra norm`, rounded); R_void = ceil(blur · z) with 1 − Φ(z) = noise / (papyrus − air), the scan's measured values
  (the distance beyond which the blurred edge adds less than the noise); both fragment scans give 2.
- Windows are read on demand from the sample's zarr arrays (kinds per window with an R_void margin, identical to the whole-sample
  transform); block counts and (for a test sample) evaluation tiles come from one streaming pass cached beside the sample (`X.sampler`; `X.test.sampler` when it is opened as a test sample).
- Evaluation tiles are the inference crop (section 5) on a non-overlapping grid, zero-padded to the 288 window; at most the training window.
- Intensity augmentation of training ct only, from the window's random stream; ranges (docs/NORM.md, all 39 scans, min..max) in the
  checkpoint header line `augment`: two linear ramps across the window (radial: random direction; z: the sample's z axis) moving air and
  papyrus by the radial / z-drift ranges, then blur and noise up to totals drawn from the blur and noise ranges.

## Details fixed by the code (`src/norm.c`)

- Re-window of a scan exported with another float window onto the recipe window -0.03..0.145 (section 5): `norm_rewindow`, exact through the float value, 0 stays 0 and a real voxel never becomes 0 (floor 1). The window comes
  from each volume's `metadata.json` (`ultra norm --meta`), not from estimated levels.
- `T_void` measured by `ultra norm` is the interior minimum of the smoothed air/papyrus histogram of the sampled blocks; scans without one have none (10 of 39), the corpus median is 69 (range 58-74).

## Details fixed by the code (CPU reference, `src/ref.c`, `src/ws.c`, `src/net.c`)

- Conv index: `e_la = 2l`, `e_lb = 2l + 1`; `r_ka = 10 + 2k`, `r_kb = 11 + 2k`; `u_l, d_la, d_lb = 28 + 3(4 − l) + 0, 1, 2`; head 43.
  `u_l` runs on the grid of level `l + 1`. Matrices are `W[co][ci][27]` (`co x 27·ci` row-major); the head's matrix has 32 rows,
  rows `>= K` zero, never standardised, zero gradient.
- Flat parameters: `W_0 .. W_43`, then per conv `b[rows]`, `g[rows]` (head: K each), then `s[8]`. Optimiser segments: 44 matrices
  and one run of all biases, gains and scales. Checkpoint tensors `p`, `ema`, `opt` (opt_state bytes), `seed` (8 bytes).
- Standardisation: `std` is the population standard deviation, no epsilon; double internally, one rounding to fp32. `s` is folded
  into the second conv of a residual block: `W'' = s·W'`, `b'' = s·b`, so that conv's output is `(b'' + m_{k−1}) + conv` (identity at s = 0; the init is 1/√8, section 2).
- Initialisation: splitmix64 from the seed (state = seed), Box-Muller pairs `(r cos, r sin)` filling each conv's rows in order;
  `u_l` draws `w_l` rows and copies them to sub-voxel rows `s·w_l + c`.
- SR seeds: `run = (u32)(seed ^ seed >> 32)`. Role 1, index i: the gradient written by conv i's backward-data (the gradient of conv i's
  input, keys of that output tensor: of `fold_l` for `e_la`, of `concat_l` (2 w_l channels) for `d_la`). Role 1, index 44: the logit
  gradient (32 channels, rows >= K zero). Role 2, index i: conv i's gy weight-gradient operand. Activations: RN (no seed).
- Gradient routing (one SR rounding per stored gradient): `r_ka`'s backward-data adds `dL/dm_k` as the residual and writes
  `dL/dm_{k−1}`; `e_la`'s (l ≥ 1) adds the folded skip half of `dL/dconcat_{l−1}` and writes `dL/dfold_l`, unfolded (a copy) into
  `dL/de_{l−1}`; `dL/du_l` is the fold of the up half of `dL/dconcat_l` (a copy). The mask is the stored input `> 0`.
- Conv arithmetic: products summed from zero (taps in order, then input channels), then `(bias + res) + acc`, or for backward-data
  `res + (mask > 0 ? acc : 0)`, as the device epilogue. A stored −0 can come back as +0 through an identity residual block.
- Weight-gradient operands: per (channel, output row, 32 x from x = 0) of the operand seen through the tap's x shift (zero outside);
  gy keyed `((c D + z) H + y) W + x0`, words 8 apart. `gb` = double sum of the stored gy.
- Loss: per voxel `log Σ_all exp z − log Σ_S exp z` by two log-sum-exps (each with its own max); bits of `S` above K are ignored.
  The gradient is evaluated without the difference of section 2's formula: with `P = Σ_{j∉S} p_j`, `dL/dz_k ∝ p_k` for
  `k ∉ S` and `−p(k | S)·P` for `k ∈ S` (equal algebraically; the difference cancels to zero below 1e-16 of a confident
  voxel and may be regrouped by a fast-math compiler); exactly +0 when `S` is every class.
  Inference planes are `round(255·p_k)` with C `round` (half away from zero).
- `net_open(gpu < 0)` is the reference in fp4 mode with optimiser kind 2.

## Details fixed by the code (GPU weights and weight gradient, `src/wpack.c`, `src/wgrad.cu`)

- Packed device weights of all 44 convs in one buffer, conv `i` at byte `Σ_{k<i} conv_wbytes(ci_k, co_k)`, the backward-data copy
  at the same offsets of a second buffer; biases `co_i` floats each in conv order (`s·b`, rows `>= rows` zero).
- `G` is fp32 `[27][ci][co]`; `gb` (double) is summed per 64 x in fp32 (no compensated sum: fast math may reorder it), then in double in a fixed order.

## Details fixed by the code (GPU conv and element kernels, `src/conv.cu`, `src/elem.cu`)

- The GPU conv sums the fp32 products in the tensor cores' order, not ref.c's; where every fp32 partial sum is exact the outputs
  (RN and SR) are ref.c's bytes, otherwise a rare sum rounds differently (`ultra test conv`: 0 to 3 values per shape move by one
  e2m1 step with block magnitudes spread over 2^24; head logits within an fp32 ulp).
- `setloss` and `probs` compute in fp32 (ref.c in double); the window's loss is summed per 256 voxels in fp32 and across blocks
  by a double atomic. The loss equals ref.c's within 1e-7 relative (measured 6e-9); dL/dlogits is ref.c's bytes except where an
  fp32 value sits on a rounding boundary (measured: none in 1.7 MB), and a `probs` byte moves one step in about 1 of 10^5.
  K = 3 was `NK` in `src/elem.h`. With row groups, `REF_K` = `NK` = 3 is the ink group: setloss, probs and ref_loss cover rows 0-2
  for every K. The head's rows in use are `r->K` (`ref_open_k`, `net_open_k`, cfg `rows`; row offsets `REF_ROW_INK` 0, `REF_ROW_GREY` 3,
  `REF_ROW_SURF` 19, `REF_ROW_FIBRE` 21, `REF_ROW_FREE` 24, `REF_KMAX` 32 in `src/ref.h`). `ssl_mgm` covers the grey rows (planes from
  row 3), `ssl_rows_ce` any class-set group of up to 8 rows; `ssl_head_rows` runs both on `gnet_logits`, zeroes skipped voxels and
  rows without a loss, and packs into `gnet_gz`. The head's matrix keeps 32 rows (rows >= K zero); only b, g of the head grow with K.
  In training the logits take the second gradient slot while K = 3 fits (12 of 17 bytes a voxel) and their own buffer beyond.
  fp4 consequence: the head's backward-data reads its weights in MX4 blocks of 32 OUTPUT rows, so with K > 3 the live rows of other
  groups share a scale with the ink rows and the ink loss's backbone gradient is not bit-identical to K = 3; measured
  |g19 - g3| / |g3| 0.185 (CPU) / 0.123 (GPU), below one step's SR noise 0.254 / 0.170. Forward, ink logits, loss and inference
  are identical.

## Details fixed by the code (self-distillation heads, `src/ssl_head.h`, `src/ssl_head.c`, `src/ssl_head.cu`; docs/SSL.md 4c)

- Not part of the backbone and not in its checkpoint tensors: two fp32 MLP heads (global: 192 -> 2048 -> 2048 -> 256, 4,096 prototypes;
  dense: 128 -> 2048 -> 2048 -> 256, 8,192 prototypes; 13.25M parameters), their teacher copies (EMA 0.994), their own optimiser, the
  centre, the KoLeo and dense queues and the balancer. Checkpoint tensors `ssl_p`, `ssl_t`, `ssl_opt`, `ssl_state`; CPU and device checkpoints
  are interchangeable.
- Taps: fp32, channels-last `[V_l][C]`, the decoded stored (pre-activation) tensor: level 5 = conv 27's output (the bottleneck `m`),
  level 3 = conv 33's output (`d_3`). A tap gradient has the tap's shape, is the gradient of the stored value, already balanced.
- Head: `a1 = W1 x + b1`, `h1 = gelu(a1)`, `a2 = W2 h1 + b2`, `h2 = gelu(a2)`, `y = W3 h2 + b3`, `z = y / sqrt(|y|² + 1e-24)`,
  `l_k = z · V_k / sqrt(|V_k|² + 1e-24)` (weight-normed prototypes, gain 1). `gelu` is the exact one (erf). Initialisation: truncated
  normal 0.02 (cut at 2 sigma), biases 0, prototypes normal. Global token: mean of the bottleneck over the non-masked cells of a crop.
- Teacher targets: global `softmax((l − centre) / tt)`, `centre <- 0.9 centre + 0.1 mean(l)` after the step; dense `E = exp((l − 1) / tt)`
  then Sinkhorn-Knopp, 3 iterations, as scaling vectors (`v_k = 1 / (K Σ_i u_i E_ik)`, `u_i = 1 / (N Σ_k E_ik v_k)`, `Q = N u E v`).
  `tt` = 0.04 -> 0.07 linearly over 37,500 steps; student temperature 0.1. Dense queue (`dq` 16,384, from step `dq_from` 5,000 and
  only once full): the teacher unit embeddings of earlier steps' dense rows, scored against the current teacher prototypes, join
  Sinkhorn as further rows (N = step rows + queue rows); targets are kept for the step's rows only; pushed FIFO by `ssl_apply`.
- Losses: DINO = Σ over (student token, teacher slot) pairs of `−Σ_k q_k log p_k`, over the step's pairs; KoLeo = `−log(d + 1e-8)`,
  `d` the distance of a global crop's `z` to its nearest neighbour in the queue (the last 256 embeddings of earlier steps, detached)
  or among the call's tokens of other places, mean over the step's global crops, weight 0.1 inside the global slot; iBOT =
  `−Σ_k Q[row]_k log p_k` per dense token, over the step's rows; MGM = cross-entropy of 16 grey bins (`target >> 4`) at SSL-masked
  voxels with data, mean over them, gradient as fp32 planes `[16][V]` (in place over the logit rows if wanted).
- Balancer: slot per entry point (global tap, dense tap, MGM rows, ink rows `SSL_INK`; four more for target losses). A gradient leaves multiplied by
  `1 / sqrt(v̂)`, `v̂` the bias-corrected EMA (0.99, Adam's beta2) of its mean square over all elements of its entry tensor: RMS 1 for
  a steady gradient, exactly 1 on the first step. The heads' own parameter gradient is not rescaled.
- Heads' optimiser: an own `opt.h` / `gopt.h` instance, kind 0 (Adam, no decay, step 1e-3), one segment. Not adaptive Muon: its
  relative row step presumes weight-standardised rows, two of the four matrices per head are taller than wide, and DoG / autocool
  presume a fixed objective (the teacher moves every step).
- Device: every product through `gopt_mm` (fp16 operands, fp32 accumulation), gradients kept transposed `[C][rows]` so no large
  transpose exists, rows padded to 16; the backward runs at per-token magnitude and is normalised at the end. The global head's
  losses (a handful of tokens) run on the host in double, the same code as the reference; Sinkhorn, the dense loss and MGM are
  kernels. Device against reference (`ultra test gssl`): losses within 1e-4, targets, tap and head gradients within 3e-3 (the fp16
  operands), MGM 6e-8. At the spec's sizes on a 5060 Ti (`gsslfull`, queue on): 3.21 GB, 95 ms per step (teacher 37 incl.
  Sinkhorn over 16,384 + 16,384 queued rows, student dense 44, student global 1, MGM over 256^3 10, apply 2); MGM-only 0.34 GB.
- Monitors (`ssl_monitor`): per-dimension standard deviation of the queue's unit embeddings times sqrt(256) (trip below 0.1);
  entropy of the prototype usage, counted from the argmax of the RAW teacher logits (after Sinkhorn every prototype has equal mass
  by construction), trip below half of log min(K, samples); student / target argmax agreement on dense tokens (trip above 0.95);
  KoLeo's nearest-neighbour distance; each loss's raw gradient RMS.
- Per-token read-out (`ssl_tok_losses`): DINO and KoLeo per global token, iBOT per dense token of the last call, undivided; MGM
  sums per u8 crop id (`ssl_mgm_ids`); for the per-source table. The tokens rebuild each call's return within 1e-12; device
  against host per token (`gssl`): global 1e-3, dense 3e-4, MGM per id 7e-8 (limit 3e-3, the fp16 operands).

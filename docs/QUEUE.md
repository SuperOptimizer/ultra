# Work queue

Written 2026-12-01. Order within a section is priority order. "Running" items are in the current batch; everything
else waits for the next one. Remove an item when it is done and its result is in a doc.

## Running now

- Real-data round 2 with the relative step rule (NorMuon, adaptive Muon, a second seed), 40 minutes each at 320^3.
- Self-learning (mean-teacher) kill experiment, seed 3 of 3 (seeds 1-2: no gain over controls).
- Kernel speed and device memory (items 3 and 11 first); microc: SASS swap, rootfs, tools, dynamic linking, x86 speed, torture tests.

## Defects found by the first real training (2026-12-01), not yet fixed

- Evaluation during training uses EMA weights at rate 0.999 with no bias correction: after 600 steps the EMA is still
  about 55 % the initial net, so `eval.tsv` in a short run mostly scores the initial weights. Fix: bias-corrected or
  warmed-up EMA, and `ultra eval --raw` in the main tree.
- Host memory creeps during a run (7.3 GB after 3 steps, 9.4-11.1 GB after 40 minutes): leak or cache growth, unknown.
- Opening a sample as a test sample rebuilds its shared `.sampler` cache (26.5 s), and the next training run rebuilds
  it again: the cache key should not depend on the train/test role.
- Raw-weight depth profiles after 40 minutes: the net finds the papyrus face, but ink-labelled and unlabelled voxels
  are within 0.01-0.06 of each other at every depth. No ink signal yet in any run.

## Optimiser comparison, properly (after the first runs)

One seed for 40 minutes cannot separate optimisers. Follow-up, same data order in every arm:
- 3 seeds each of AdamW (range-tested rate), NorMuon, adaptive Muon; equal wall-clock AND equal steps reported.
- Judge by held-out ink AUC/AP and the depth profile, not training loss. Report loss spikes and skipped steps.
- Known issue to resolve first: adaptive Muon's step size climbs to its cap (2x the starting value) and overfitting
  one window spiked from 0.0003 to 10.6 at step 60 on both CPU and GPU.
- Outcome: one optimiser stays, the others are deleted.

## Speed: ALL items queued for the batch after batch 4, started as soon as the GPUs are free of the first training runs
## (targets: 512^3 step under 0.5 s on the PRO 6000; inference above 345 Mvox/s; loader never the bottleneck)

Measured at 320^3 on one 5060 Ti: step 2.13 s = optimiser 1.22 s + GPU 0.67 s + host packing 0.17 s + rest.
1. DONE 2026-12-01 (`src/gopt.cu`, `src/opt_k.h`; NETSPEC 7 "Optimiser on the device"): optimiser on the GPU, all three
   kinds, state on the device, checkpoints interchangeable with the host's. One 5060 Ti, full net, per step: host 1.22 s
   -> device AdamW 7.4 ms, NorMuon 45.2 ms, adaptive Muon 45.7 ms. Whole training step with items 1 and 4, same card:
   128^3 0.101 s, 192^3 0.198 s, 256^3 0.395 s, 320^3 0.738 s (was 2.13 s; 44.4 Mvox/s), of it optimiser 44 ms; 320^3
   holds 14.77 GB of the card's 16.62. (RTX PRO 6000 MIG 1g.24gb slice: 7.8 / 50.2 / 51.7 ms; 384^3 1.216 s.)
   Newton-Schulz variants measured on a 14.9M-parameter layout on the slice (ms per step / difference from opt.c's
   trajectory): fp32 products 34.3 / 1.8e-6; fp16 tensor cores with fp32 accumulation 15.8 / 9e-4 (kept); Gram-space
   iteration with one refresh 27.0 / 7e-6, pure 24.5 / 2.4e-3 (deleted, as the fp32 kernel). Device memory beyond the
   arena 1.13 GB with kind 2 (512^3: 55.49 + 1.13 GB).
   Left: the staging loads still bound the products (about 10 TMAC/s of fp16 tensor cores on the slice); the element-wise
   passes (about 10 ms) could be fused.
2. Loss kernel without double-precision fixed-order sums (61 ms -> about 10 ms).
3. Weight gradient: tune the GEMM (31-52 TMAC/s now; target above the forward conv's 111 TMAC/s) and the
   preparation pass (109 ms, three re-rounded shifted copies of every input); atomics allowed.
4. DONE 2026-12-01 (`src/gpack.cu`): weight standardisation and packing on the GPU, and the gradient through the
   standardisation; no weight or gradient crosses the bus in a training step. One 5060 Ti: standardise + pack 174 ms host
   -> 6.8 ms, packed bytes identical to wpack.c's; gradient map 5.8 ms (was host time hidden behind the backward);
   net_grad's wall time beyond the GPU's events 0 ms.
5. Fuse fold / unfold / concat copies into conv staging and epilogues.
6. Forward and backward conv toward tensor-core peak (now about 60 %).
7. Skip tiles that are entirely mask (fragment windows are 38-46 % mask).
8. Remove determinism-only code everywhere (NETSPEC 3 "Closeness, not exactness"), each removal with its measured gain.
9. Inference: probability kernel, transfers, then stride from the seam test.
10. Source-level findings from the SASS comparison (2026-12-01, hold under NVIDIA's compiler too): (a) in the conv kernel
    only about a third of stall cycles are in the tensor-core region; the epilogue (requantise / pack / statistics,
    ~2300 instructions) is 44 % and staging 24 %: optimise those first; (b) `wg_k` builds each tensor-core A operand
    from halves of two 128-bit loads, 8-10 register copies per product pair: stage the data in operand layout;
    (c) `conv_k` sits exactly at the 128-register limit of its launch bounds.
11. Device memory (user, 2026-12-01; 422 bytes/voxel = 55.5 GB at 512^3 + 1.13 GB fixed; 320^3 is the limit of a 16 GB
    card). First a per-buffer table at 320^3 and 512^3 (bytes/voxel: activations kept for backward, gradients, skip /
    fold / unfold copies, the 32-channel input, weight-gradient preparation copies, staging, logits / probabilities /
    loss temporaries, targets, masks). Then, each with bytes/voxel before and after: savings that come with speed
    items 3 and 5 (fused preparation and copies); the input expanded inside the stem conv's staging; arena reuse by
    liveness (gradients overwrite consumed activations, forward-only buffers released before backward); narrower
    temporaries. Recompute is allowed again where it saves a lot of memory for little time (user, 2026-12-01,
    reversing the earlier "drop recompute"): each use reports GB saved against ms added. No change to what the
    network computes. Reference: ufsm trained at about 40 bytes/voxel.
    Table (bytes/voxel, before any change, 412 in all): activations kept 111 (level 0 68, level 1 34, deeper 9);
    thermometer input 17 + CT 1; logits fp32 12; targets + weights 2; fold / concat scratch 34; logit gradient 17;
    concat gradients 44; two gradient slots 34; folded skip gradient 17; weight-gradient preparation (re-rounded gy +
    three shifted inputs, sized by d0a) 119 + double segment sums 4. Fixed: 1.26 GB.
    DONE 2026-12-01, layout only (`layout()` in `src/net_gpu.c`): logit gradient in the fold / concat scratch, concat
    gradients over the consumed outputs of d_la / d_lb, folded skip gradient over u_l's output: 415 -> 336 bytes/voxel
    at 384^3 (23.47 -> 19.03 GB; 512^3 55.49 -> 44.96 GB), step time unchanged, gradients bit-identical.
    Left: preparation fused into `wg_k` (-123, item 3), copies fused (-34, item 5), input expanded in the stem's
    staging (-17), fp16 logits or loss in the head epilogue (-6 to -12), slots in consumed activations (up to -34).
    Measured layout 2026-12-01: 412 B/voxel = wgrad preparation 123, gradients 112, stored activations 111, copies 34,
    input 18, logits/targets 14. Queued in this order (user: all of them), target about 137 B/voxel
    (320^3 4.5 GB, 512^3 18.4 GB + 1.26 GB fixed):
    a. concat gradients placed in the dead decoder activations (-44.4, layout only);
    b. folded skip gradient placed in dead up-conv output (-17, layout only);
    c. logit gradient and the two gradient slots placed in consumed activations (-17 to -34, layout + liveness check);
    d. weight-gradient preparation fused into the kernel's staging (-119, with speed item 3);
    e. gradient segment sums as float atomics (-4);
    f. fold / unfold / concat read in place (-34, with speed item 5);
    g. thermometer input expanded from the CT bytes inside the stem conv (-17);
    h. logits as fp16 or loss fused into the head epilogue (-6 to -12, with speed item 2).
    Then towards ufsm's ~40 B/voxel: recompute estimate for the level-0/1 activations (102 of the remaining 111).
Each item reports before/after timings from `ultra gbench` and stays within tolerance of the CPU reference.

## Swap to microc's own SASS (user, 2026-12-01: production ultra uses only our compiler stack)

Goal: no NVIDIA code generation in any ultra production run (training, inference, release). mcc compiles `.cu`
straight to device code (its own SASS assembler and scheduler); the driver's PTX JIT, `ptxas` and `nvcc` stay as
development-only oracles for correctness and timing comparison. The NVIDIA driver library still loads and launches.
1. Every ultra kernel through our SASS, none refused, including `gopt.cu` / `gpack.cu`; the full `ultra test`, a short
   real training run and whole-volume inference pass on our code (desk card and a pod).
2. Built in: ultra's Makefile produces our device code by default (no shim); loading PTX becomes a development switch.
   A refused kernel is a build error, never a silent fallback to the driver's compiler.
3. Speed: measured 2026-12-01 at 1.60x (forward conv), 1.78x (backward-data), 1.31x (weight gradient) of the driver's
   code. Close the gap in microc; report the ratio table per kernel after each SASS round; the kernel comparison
   (`ultra gbench` both ways) stays in the tree as the oracle.
4. Release check runs with no NVIDIA toolkit installed.

## Data path

- `ultra ingest`: one-time download from the published uncompressed zarr, `zfill`, equalisation, compression,
  archive on the NAS (`~/nas`), provenance in the store. Labelled fragment data lossless.
- Wire `zfill` into the sampler, eval and predict (one call each).
- Compression sweep on the fragment boxes: lossless against volcomp steps 2 and 8: size,
  maximum error, error by depth from the papyrus face, band-audit ink signal.
- Bounded-error layer for volcomp stores (corrections above a bound of 1 or 2), if lossless is too large.
- Working format is volcomp, decoded on the CPU (user, 2026-12-01; the pyramid codec is 7-20x larger, `docs/CODEC.md`).
  Store an exact mask beside volcomp data (it turns 0.07-0.8 % of masked zeros non-zero at mask edges). Port the
  decoder to the GPU only if the host is measured to be the bottleneck.
- Repoint ultra from `~/nas2` (dead mount) to `~/nas`.
- `predict` and `render`; seam test.

## Analysis of the volumes

1. Fine against coarse scans voxel by voxel through the nine registrations: grey-level curve, blur, noise, and how
   much ink contrast survives from 2.4 um to 9 um on PHerc0343P and PHerc0500P2.
2. Reconstruction chain from ESRF nabu and upstream `vc_tomography` matched to the 39 `metadata.json` files: filter
   shapes per recipe in voxel units, noise spectrum, ring correction, rotation axis; checked against measured blur.
3. Fragments against scrolls: sheet thickness and spacing, void fraction, texture statistics.
4. A void definition for the evaluation scrolls with no air/papyrus histogram valley (4 of 13).
5. The two recipes (8.64 um / 116 keV, 9.362 um / 113 keV): is the lower raw ink signal on PHerc0500P2 the recipe or the fragment?
6. Ring artifacts; check the rotation-axis position.
7. Reserved-region geometry for the 13 volumes: material extent against the boundary; inference workload and output size.
8. PHerc0500P2 label alignment by warping its infrared photo onto the CT surface.

## Equalisation (each adopted only on a paired training comparison)

- Level matching between scrolls; drift correction along z and radius; measured gain for fine scans on top of the
  export-window conversion.

## Later

- Per-tensor precision check on real data (which tensors, if any, need more than fp4).
- PHerc0009B as a third labelled fragment, if label supply is the limit.
- Self-learning stage on real data, if the kill experiment passes.
- Final run sizing on the RTX PRO 6000 from measured step time.
- Host Newton-Schulz on AVX2-only CPUs (EPYC 7352: 47 s per step against 1.5 s on AVX-512 hosts): `core()` in
  `src/opt.c` keeps 19 vector registers live and an AVX2 machine has 16 (inferred, not checked in the generated
  code). Use a smaller tile without AVX-512. Low priority: the host optimiser is only the reference now.
- Organiser questions in `docs/QUESTIONS.md` (the user sends them).

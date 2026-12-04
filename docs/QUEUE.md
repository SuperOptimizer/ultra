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
2. DONE 2026-12-01 (`loss_k`, `probs_k` in `src/elem.cu`): loss and probabilities in fp32, the window's loss one double
   atomic per 256 voxels, only the first word of the logit gradient rounded. PRO 6000 slice, 256^3: loss 29.9 -> 1.7 ms,
   step 0.394 -> 0.365 s; 480^3 2.336 -> 2.090 s; inference 288^3 0.108 -> 0.094 s per window. The gradient is written
   without the cancellation of p_k - p(k | S) (the reference lost every gradient below 1e-16 that way; `ref.c` now
   uses the same form and the device's logit gradient is byte-identical to it); loss within 1e-7 (measured 6e-9).
3. Weight gradient: tune the GEMM (31-52 TMAC/s now; target above the forward conv's 111 TMAC/s) and the
   preparation pass (109 ms, three re-rounded shifted copies of every input); atomics allowed.
   Measured 2026-12-01 on a PRO 6000 slice (all 44 convs at 288^3, product only unless said; baseline 261 ms with the
   preparation, e0a product 9.6 ms): the product is not memory-bound (every block reading the same two rows: 9.9 ms).
   Variants that lost and are not in the tree: operands staged in tensor-core layout (+9 %); one staged copy shared by
   the nine warps (+60 %); two blocks per SM (spills, 2.8x); one tap plane per block with 18 or 27 warps per SM
   (+45 %, +66 %); a deeper prefetch needs more than the 100 KB of shared memory. Per warp the product runs at the
   forward conv's rate (63 TMAC/s with 9 warps against 126 with 16).
   Decomposition (same slice, e0a product at 288^3, 9.63 ms): without the products (loads kept) 9.57; without the
   async copies 6.12; with a third of the input copies (half the bytes) 6.42; the copies' addresses as running pointers
   9.55; operands loaded straight into registers, no shared memory, 9.62. So the time is set by the bytes each warp
   loads (5120 per 24 products, 9 warps each loading the same gy and every input row nine times over a window), not by
   the products, the address arithmetic or the copy mechanism; the floor without loads is 6.1 ms (- 36 %; d0a - 43 %).
   Next: load each operand once per block (gy shared by the nine warps is 25 % of the bytes), and find why the first
   shared-staging variant was slower although it loaded 45 % of the bytes.
   Conv epilogue (item 10a) measured the same way: with requantise / encode / stores replaced by one byte store the
   forward conv is 9 % faster and the backward-data 23 %: that is all an epilogue rewrite can give.
   gy loaded once per block (warp 0 copies it into three shared stages, a barrier per K-step; 22 % fewer bytes copied): the
   product at 544^3 is 1145 ms against 1121 (+2 %); the barrier alone is 1160 (+3.5 %). So the nine warps' copies of the same
   gy lines cost almost nothing (cache hits), and the time is in the distinct x lines. The three x views cannot be one copy
   read at a shifted offset: an operand block is 32 x of one channel under one scale, so each shift is its own quantisation.
4. DONE 2026-12-01 (`src/gpack.cu`): weight standardisation and packing on the GPU, and the gradient through the
   standardisation; no weight or gradient crosses the bus in a training step. One 5060 Ti: standardise + pack 174 ms host
   -> 6.8 ms, packed bytes identical to wpack.c's; gradient map 5.8 ms (was host time hidden behind the backward);
   net_grad's wall time beyond the GPU's events 0 ms.
5. Fuse fold / unfold / concat copies into conv staging and epilogues.
6. Forward and backward conv toward tensor-core peak (now about 60 %).
7. DONE 2026-12-01: masked regions are skipped (NETSPEC 5; user decision). The mask is ct == 0 alone (the 38-46 % once quoted
   was mask plus the weight-0 ring). `ultra maskstat` on real training windows: ct == 0 on 22 % of the voxels at 256^3 (median
   13 %, p90 60 %), 41 % at 512^3 (median 36 %, p10 10 %, p90 80 %); fully masked level-0 tiles 20 % and 39 %. Step on the 24 GB
   slice, real 512^3 masks: 2.648 s with none, 2.615 at 9.7 %, 2.556 at 15.8 %, 2.277 at 27.1 %, 2.054 at 35.8 %, 1.695 at
   55.1 %, 1.134 at 79.2 %; over 30 sampler draws (mean mask 33 %) 2.15 s by interpolation, 19 % less. With no mask the step is
   within 1 % of the tree before it (256^3 0.382-0.387 s against 0.382; 544^3 3.25-3.29 against 3.22-3.29). Variants that cost
   more with no mask: per-voxel zeroing in the conv epilogue (forward conv +5 %), per-step flag bytes in the product (+8 %),
   masks read per voxel in the preparation (+12 %).
   PARKED by the user 2026-12-01 (GPU speed work stops here; the effort goes to the code generator): items 3 (weight-gradient
   product: load-bound, numbers above), 5 (copies fused), 6, 9, 10 (conv epilogue: at most 9 % forward, 23 % backward-data), and
   on memory (item 11) 24-plane slabs (-11.7 bytes/voxel at 256^3 for about 1-2 % of a step), level-1 recompute (-12.8, not
   measured), the scratch removal (-17, four kernel changes).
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
    Progress 2026-12-01 (PRO 6000 slice; training arena, bytes/voxel at 256^3 / model GB at 320^3 / 512^3):
    start 419 / 13.63 / 55.49; a + b + logit gradient in the scratch (part of c) 341 / 11.06 / 44.96;
    d as slabs, not fusion: the weight gradient runs 48 output planes at a time (`wgrad_slabs`, `src/wgrad.cu`), so the
    workspace holds 50 planes instead of the window: 240 / 7.64 / 30.03, step + 1 to 2 % (256^3: 340 -> 341-346 ms of
    net_grad; 24 planes 348, 96 planes 343), results unchanged up to fp32 summation order of G;
    g as reuse, not a kernel change: the input is expanded into the fold / concat scratch each time e_0a reads it
    (forward, and again for its weight gradient): 223 / 7.08 / 27.75, time unchanged; inference 288^3 4.31 -> 3.91 GB.
    Largest cubic training window now: 448^3 on a 24 GB slice held 20.26 GB before g (480^3 holds 24.14 of 25.37 GB
    after g); a 16 GB card fits 384^3 by the model (12.01 + 1.13 GB), not yet run on one.
    f, first step (`conv_p.x1 / mask1 / y1`, `wgrad_prep`'s `x1`): d_la's concat is read by the conv, the backward mask and
    the weight-gradient preparation as two tensors and its gradient written as two, so it is never built; u_l's output is
    kept unfolded: 206 at 256^3 (480^3 on the slice: 23.00 -> 21.12 GB), copies 19.4 -> 13.4 ms at 256^3, step
    0.361 -> 0.360 s, bit-identical. Left of f: the fold that e_la reads and the gradient folds / unfolds (13 ms).
    Recompute (user: allowed), level 0: the outputs of e_0a and d_0a are not kept; two forward convs run again in the
    backward: 172 at 256^3, 156 at 512^3 = 20.90 GB measured (512^3 now trains on the 24 GB slice: 2.456 s per step,
    22.04 GB held); cost + 9.7 ms of conv at 256^3 (3.1 % of net_grad), bit-identical. Inference 288^3: 2.69 GB.
    u_0's output too (main: go), with e_0a's output and uu[0] in a gradient slot during the forward: 155 at 256^3,
    138 at 544^3 = 22.16 GB measured on the 24 GB slice (3.349 s per step); cost + 8.4 ms conv + 1.6 ms unfold at 256^3
    (3.1 % of net_grad), bit-identical.
    Masks of item 7: + 1.2 (156 / 139). Logits in the second gradient slot, free from the forward until the loss (layout only,
    training): - 12: 144 at 256^3, 127 at 544^3 = 20.42 GB (17.17 GB at 512^3 by the layout model), step unchanged (0.386 s,
    3.259 s). Tests read the logits through tap 6.
    What is left needs time or kernels and is PARKED (user, 2026-12-01): 24-plane slabs (- 11.7 at 256^3, - 5.5 at 544^3, about
    1-2 % of a step), level-1 recompute (- 12.8, not measured), the scratch removed (- 17: four kernel changes that only pay
    together), fp16 logits (inference only now). No saving in: the remaining level-0 tensors (e_0b is needed at both ends of the
    backward), the two slots (they are level-0 activations in the forward), unallocated masked tiles (the arena must fit the
    least-masked window).
    Configurable recompute (user, 2026-12-03: "configurable amounts of recompute ... depending on the available hardware"):
    stage 1 DONE (bde7a67): the liveness planner `src/gplan.c` replaces the hand layout (training 480^3 129 -> 116 B/voxel,
    inference 288^3 2.72 -> 1.45 GB, same step time; `ultra vram` prints any call's plan). Stage 2: host offload (GP_HOST),
    `d_la`'s backward-data split, the ladder and cfg `recompute` / `predict --win 0`. Measured on the 5060 Ti (16.27 GB free,
    `ultra grungs`, rungs of the 384^3 ladder; s per step at the largest cube each rung fits, Mvox/s, arena B/voxel, pinned host GB):
    rung 0 448^3 1.715 s 52.4 150; rung 2 480^3 2.155 s 51.3 129 (2.35 host); rung 3 480^3 2.132 s 51.9 124 (2.88);
    rung 4 (old default) 480^3 2.215 s 49.9 116; rung 6 512^3 2.757 s 48.7 99 (2.85); rung 7 512^3 2.775 s 48.4 94 (3.49);
    rung 8 544^3 3.761 s 42.8 86 (2.74); rung 10 544^3 3.800 s 42.4 81 (3.50); rung 11 576^3 4.731 s 40.4 77 (8.22).
    Host copies hide under the backward's convs (rungs 1-3 run as fast as storing everything). 32 GB (PRO 4500): rung 0 576^3
    1.898 s, rung 11 736^3 5.318 s; 96 GB (PRO 6000): rung 0 864^3 2.593 s, rung 8 1024^3 5.989 s (179 Mvox/s), rung 11 1088^3
    8.188 s. Z-slabs (r6, NETSPEC 5; `ultra gslabs`, `ultra gtslabs`, 5060 Ti with conv2_k): inference 512^3 whole 0.665 s
    7.20 GB, slabs of 64 0.862 s 2.64 GB, 768^3 slabs of 256 2.81 s 10.4 GB (whole: 24 GB); training 384^3 whole 0.997 s 6.62 GB,
    slabs of 128 1.162 s 4.50 GB; largest cube whole 480^3 1.946 s, slabs 608^3 4.735 s (47.5 Mvox/s, 61 B/voxel; ladder rung 11:
    576^3 at 40.4). The slabs' floor is the coarse part stored whole (levels 1-5, no ladder yet) and the persistent level-1 and
    skip-gradient tensors: next, the ladder's policies for the coarse phase and the skip gradient on the host.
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

- Deferred by the user (2026-12-01): step-time measurement and training runs on a full RTX PRO 6000 (the 512^3 figure
  stays an estimate scaled from the 24 GB slice until then), and data-loader throughput (real runs on the desk wait on
  loaders for 25-55 % of steps; partly CPU contention from other work).

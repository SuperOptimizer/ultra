# pyr: the closed-loop pyramid codec (`src/pyr.c`, `src/pyr.h`)

> The codec source (`src/pyr.c`, `src/pyr.h`) was deleted on 2026-12-01 after this measurement; volcomp is the working format.

Lossy u8 chunk codec planned as the GPU working format (NETSPEC 5). CPU encoder, CPU decoder, tests, and `ultra pyr`, which
measures it on real data. No GPU kernels yet. **Short answer: the format works as specified (error bound, exact mask, any shape),
but it compresses poorly: 1.8-2.0x on scroll data at step 3 and 2.7-3.0x at step 9. It is not good enough to be the local working
format for scroll volumes. Recommendation at the end.**

```
ninja -C build && build/ultra test pyr
build/ultra pyr --sample S.zarr ... --scroll LEVEL0_ARRAY ...     # the tables below; 8 threads
```

## Format

One stream per chunk. Parameter: the step `s` (1..255). `|decoded - source| <= floor(s / 2)` for every voxel, and step 1 is lossless.

1. **Levels.** Level 0 is the chunk (any shape up to 65535 per side). Level `l` has sides `ceil(m_{l-1} / 2)`, and each voxel is the
   mean of the nonzero level-0 voxels under it (the mask does not pull edges toward 0). Levels are added until the largest side is at
   most 4 (128^3: L = 5, levels 128, 64, 32, 16, 8, 4).
2. **Closed loop**, from the coarsest level: prediction `p` = 128 at the coarsest level, otherwise the trilinear 2x upsampling of
   the *decoded* coarser level (fine `j` sits at coarse `(j - 0.5) / 2`: weights 3/4, 1/4 per axis, the neighbour index clamped to
   the level, so nothing outside the chunk is read), rounded half up. `q = rint((target - p) / s)`, decoded = `clamp(p + q s, 0, 255)`.
   Decoded levels are integers, so the prediction is exact in fp32 (every partial sum is a multiple of 1/64 below 2^15): a GPU
   decoder computes the same bytes as the CPU, though only closeness is required.
3. **Level 0 and the mask** (integer logic): a source 0 is flagged and decodes to 0; every other voxel decodes to
   `clamp(p + q s, 1, 255)`, which never makes the error larger since the source is >= 1.
4. **Packing.** Each level is cut into 4^3 blocks (edge blocks padded with q = 0). One header byte per block: `w | kind << 4`.
   `w` (0..9) is the bit width, values stored as `q + 2^(w-1)` in `[0, 2^w)`; `kind` 0 = no mask, 1 = all masked (no body), 2 = a
   u64 bitmap of unmasked voxels precedes the values. Body = `8 w + 8 [kind 2]` bytes, so an all-zero or all-masked block costs the
   header byte only.

```
0  u8 version 1 | 1 u8 L | 2 u16 n[3] (z, y, x) | 8 u8 step | 9 hdr[NB] | bodies | 4 zero bytes
```

Headers of all levels come first (coarsest level first, blocks in z, y, x order), then the bodies in the same order. A block's body
offset is the exclusive prefix sum of `8 w + 8 [kind 2]` over the headers before it, so any voxel can be decoded from (header
table, offsets, payload) without serial parsing. Value `v` of a block (voxel `4 B + (v >> 4, v >> 2 & 3, v & 3)`) sits at bit `v w`
of the value bytes, LSB first; the 4 zero bytes at the end let a decoder load 32 bits at any value's byte. The full layout is in
the comment at the top of `src/pyr.h`. A 128^3 chunk has 37,449 blocks; the worst case (`pyr_bound`) is 1.43 bytes per voxel (every block
at width 9 with a bitmap); white noise at step 1 measured 1.233 bytes per voxel.

### How decode maps to GPU passes (not built)

- **Pass 0, offsets** (once per chunk, can be done at load time and stored beside the payload): one CTA per chunk reads the NB
  header bytes, turns each into its body size and writes the exclusive scan as u32 (150 KB for 128^3). Cheap: 37 K elements.
- **Pass 1, coarse levels** (one CTA per chunk, shared memory): levels L..2 (4^3 .. 32^3, 37 KB of u8) decoded in place, one thread
  per voxel per level with a `__syncthreads` between levels; level 2 written to global as u8.
- **Pass 2, level 1, and pass 3, level 0**: one thread per voxel. Thread: block index from `(z, y, x) >> 2`, header byte, offset,
  bitmap test for kind 2, 32-bit load at `offset + 8 [kind 2] + (v w >> 3)`, shift, mask, subtract `2^(w-1)`; prediction from the 8
  coarser neighbours (fp32 multiply-adds, exact); clamp. Level 0 is written straight into the consumer's buffer, so the last pass
  can be fused into the augmentation / normalisation kernel. Alternatively one kernel per output tile (16^3 at level 0 needs 10^3
  at level 1, 7^3 at level 2, ...) decodes all levels of the tile and its halo in shared memory, one launch in total.
- Memory traffic per voxel: one header byte, one u32 offset, 1-2 payload bytes, 8 coarse-level reads (cached), one write.

## Choices made by measurement

Exploration on a subset (every 40th chunk of the 0343P sample, every 150th of 0500P2, 64 chunks of PHerc0125 at volcomp q 2 and
q 8; bits per voxel, bpv). The exploration code was removed after the choice; the numbers are from that run.

| choice | result | kept |
|---|---|---|
| levels: coarsest side 32, 16, 8, 4, 2 (L = 2..6 for 128^3) | within 1.5 % of each other everywhere (e.g. 0343P s 9: 1.610 1.599 1.591 1.587 1.586; 0125 q2 s 3: 4.593 4.592 4.590 4.589 4.588) | coarsest side <= 4 |
| step of the coarser levels: 1, ceil(s/2), s, 2s | 1 is worst (+3..10 %); s and 2s within 2 % (2s better on scrolls at s <= 5, worse on samples at s = 9) | s at every level: one step, stored once |
| 4^3 vs 8^3 blocks | 8^3 is 9-16 % larger (wider widths outweigh the header savings) | 4^3 |
| per-block base byte (min-offset) instead of the centred range | 1-3 % smaller, costs a body size that is not a function of the header | centred, no base |
| per-block least-squares linear ramp at level 0 (4 parameter bytes, best of ramp / no ramp per block) | 1-3 % of level 0's cost | not kept |
| zeroth-order entropy of q per level (a lower bound for a static entropy coder) | samples: the packing is already *below* it (adaptive widths win); scrolls: entropy 8 % below at s 3, 18 % below at s 9 | bit packing |

Where the bits go (PHerc0125 q2, step 3): the level-0 residual `x - p` has rms 9.7 grey levels, level 1 16.4. The CT noise is about
0.5 (docs/NORM.md); the residual is structure the 2x mean pyramid cannot predict (sheets 2-5 voxels thick with unsharp-masked edges),
not noise. Packing and entropy coding are within 10 % of each other, so the predictor, not the packing, sets the ratio.

## Measurements (`ultra pyr`, 2026-12-01, 8 threads, all six datasets in one run: 11 min 44 s, peak RSS 0.68 GB)

Data:
- Samples: every 128^3 chunk of the two fragment samples (`ct`, with `ink`, `dep`), edge chunks at their true size. The sample CT
  was cut from the volcomp q 8 stores.
- Scrolls: PHerc0125 (9.362 um) and PHerc1447 (8.64 um), both evaluation scrolls, from `~/nas/volcomp-L0q2` (volcomp q 2) and
  `~/nas/volcomp` (q 8): 256 random stored 128^3 chunks each, z below `min(reserved start, 2Z/3)` (the guard of `norm_read`; the
  reads go through `norm_read`). The same chunk set for both stores of a scroll (same set hash). **These stores are already lossy**
  (volcomp DCT), so they understate the cost of real noise; q 2 and q 8 differ by only 3 % in pyr's cost, so the effect on this codec
  is small here, but raw scans (not available locally) were not measured.
- Regions: mask = 0, air = 1..68 (below the corpus T_void 69), papyrus >= 69. Region bpv: each level-0 block's header and body plus
  its share of every coarser block over it.
- `vc2/vc4/vc8`: the in-tree volcomp codec (16^3 DCT + tANS, `third_party/volcomp.h`) re-encoding the same chunks at q 2/4/8, for
  comparison. Caveat: on a scroll store at the same q (vc2 on q 2 data, vc8 on q 8 data) volcomp is nearly idempotent and the row is
  flattering; the fair volcomp rows are vc4/vc8 on q 2 data, and the two samples, whose boxes are not on the 16-voxel grid.
- `viol`: voxels breaking the mask rule (0 -> nonzero or nonzero -> 0). Speeds are per thread (CPU time, 1 MB = 10^6 voxels).

### Size and error

| data (stored now) | codec | bpv | ratio | mask | air | papyrus | max | rms | % e=0 | e=1 | e=2 | e=3 | e=4 | e>4 | viol | enc MB/s | dec MB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **PHerc0125 q2** (volcomp q2: 0.637 bpv, 12.6x); mask 10.8 %, air 19.0 %, papyrus 70.2 % | pyr1 | 6.000 | 1.33 | 0.370 | 5.665 | 6.956 | 0 | 0 | 100 | | | | | | 0 | 78.5 | 151.5 |
| | pyr2 | 5.020 | 1.59 | 0.331 | 4.671 | 5.834 | 1 | 0.668 | 55.4 | 44.6 | | | | | 0 | 85.1 | 146.5 |
| | pyr3 | 4.425 | 1.81 | 0.312 | 4.025 | 5.165 | 1 | 0.770 | 40.7 | 59.3 | | | | | 0 | 84.4 | 161.6 |
| | pyr5 | 3.733 | 2.14 | 0.284 | 3.369 | 4.362 | 2 | 1.326 | 29.1 | 35.9 | 35.0 | | | | 0 | 92.7 | 167.1 |
| | pyr9 | 2.982 | 2.68 | 0.251 | 2.573 | 3.512 | 4 | 2.395 | 21.3 | 20.7 | 20.0 | 19.3 | 18.7 | | 0 | 92.2 | 170.0 |
| | vc4 | 0.378 | 21.2 | | | | 42 | 2.995 | 23.1 | 22.8 | 18.4 | 13.5 | 9.1 | 13.1 | 996,882 | 596 | 658 |
| | vc8 | 0.253 | 31.6 | | | | 91 | 4.707 | 18.8 | 15.7 | 14.0 | 11.9 | 9.8 | 29.9 | 1,250,635 | 681 | 813 |
| **PHerc0125 q8** (volcomp q8: 0.236 bpv, 33.9x) | pyr3 | 4.298 | 1.86 | 0.280 | 3.715 | 5.067 | 1 | 0.766 | 41.4 | 58.6 | | | | | 0 | 67.9 | 117.4 |
| | pyr5 | 3.589 | 2.23 | 0.258 | 2.957 | 4.267 | 2 | 1.316 | | | | | | | 0 | 66.7 | 116.1 |
| | pyr9 | 2.846 | 2.81 | 0.232 | 2.190 | 3.420 | 4 | 2.387 | | | | | | | 0 | 69.1 | 120.0 |
| **PHerc1447 q2** (volcomp q2: 0.578 bpv, 13.8x); mask 14.1 %, air 21.3 %, papyrus 64.6 % | pyr1 | 5.736 | 1.39 | 0.570 | 6.076 | 6.752 | 0 | 0 | 100 | | | | | | 0 | 65.3 | 135.0 |
| | pyr3 | 4.197 | 1.91 | 0.449 | 4.336 | 4.970 | 1 | 0.756 | 42.9 | 57.1 | | | | | 0 | 81.8 | 147.6 |
| | pyr5 | 3.523 | 2.27 | 0.393 | 3.592 | 4.184 | 2 | 1.305 | 31.6 | 34.5 | 34.0 | | | | 0 | 85.3 | 144.0 |
| | pyr9 | 2.813 | 2.84 | 0.336 | 2.811 | 3.354 | 4 | 2.359 | 24.1 | 19.7 | 19.2 | 18.6 | 18.3 | | 0 | 83.6 | 148.1 |
| | vc4 | 0.334 | 23.9 | | | | 40 | 2.852 | 25.7 | 22.5 | 18.2 | 13.2 | 8.7 | 11.6 | 3,024,280 | 627 | 720 |
| | vc8 | 0.223 | 35.9 | | | | 67 | 4.386 | 21.6 | 15.5 | 14.0 | 12.0 | 9.8 | 27.2 | 3,812,911 | 765 | 956 |
| **PHerc1447 q8** (volcomp q8: 0.207 bpv, 38.6x) | pyr3 | 4.085 | 1.96 | 0.415 | 4.191 | 4.842 | 1 | 0.755 | 43.0 | 57.0 | | | | | 0 | 69.3 | 123.9 |
| | pyr5 | 3.409 | 2.35 | 0.367 | 3.421 | 4.061 | 2 | 1.301 | | | | | | | 0 | 69.8 | 121.0 |
| | pyr9 | 2.697 | 2.97 | 0.315 | 2.602 | 3.242 | 4 | 2.351 | | | | | | | 0 | 69.8 | 121.8 |
| **0343P sample** 4.36 Gvox (blosc: 3.129 bpv, 2.56x); mask 50.0 %, air 19.9 %, papyrus 30.1 % | pyr1 | 3.330 | 2.40 | 0.332 | 5.354 | 6.976 | 0 | 0 | 100 | | | | | | 0 | 78.3 | 134.1 |
| | pyr2 | 2.736 | 2.92 | 0.292 | 4.159 | 5.858 | 1 | 0.496 | 75.4 | 24.6 | | | | | 0 | 78.9 | 136.2 |
| | pyr3 | 2.450 | 3.27 | 0.275 | 3.767 | 5.196 | 1 | 0.570 | 67.5 | 32.5 | | | | | 0 | 78.7 | 133.9 |
| | pyr5 | 2.050 | 3.90 | 0.251 | 3.021 | 4.398 | 2 | 0.974 | 60.9 | 20.6 | 18.6 | | | | 0 | 78.0 | 135.7 |
| | pyr9 | 1.629 | 4.91 | 0.226 | 2.269 | 3.538 | 4 | 1.748 | 56.3 | 12.2 | 11.4 | 10.4 | 9.6 | | 0 | 80.2 | 140.6 |
| | vc2 | 0.324 | 24.7 | | | | 53 | 1.768 | 59.8 | 17.1 | 10.5 | 5.9 | 3.2 | 3.6 | 45,608,999 | 687 | 766 |
| | vc4 | 0.194 | 41.3 | | | | 79 | 2.610 | 56.5 | 13.2 | 9.5 | 6.8 | 4.7 | 9.2 | 52,509,629 | 920 | 1087 |
| | vc8 | 0.115 | 69.3 | | | | 101 | 3.751 | 54.3 | 10.1 | 7.8 | 6.2 | 5.0 | 16.7 | 58,437,578 | 1123 | 1441 |
| **0500P2 sample** 22.47 Gvox (blosc: 1.710 bpv, 4.68x); mask 70.8 %, air 18.1 %, papyrus 11.1 % | pyr1 | 1.943 | 4.12 | 0.208 | 5.372 | 7.407 | 0 | 0 | 100 | | | | | | 0 | 75.5 | 125.6 |
| | pyr2 | 1.614 | 4.96 | 0.194 | 4.293 | 6.293 | 1 | 0.380 | 85.6 | 14.4 | | | | | 0 | 74.3 | 125.2 |
| | pyr3 | 1.449 | 5.52 | 0.189 | 3.804 | 5.640 | 1 | 0.436 | 81.0 | 19.0 | | | | | 0 | 74.6 | 125.7 |
| | pyr5 | 1.227 | 6.52 | 0.181 | 3.106 | 4.823 | 2 | 0.739 | 77.3 | 12.1 | 10.6 | | | | 0 | 74.8 | 127.0 |
| | pyr9 | 0.983 | 8.14 | 0.173 | 2.337 | 3.942 | 4 | 1.313 | 74.6 | 7.4 | 6.8 | 5.9 | 5.3 | | 0 | 75.4 | 127.2 |
| | vc2 | 0.188 | 42.7 | | | | 59 | 1.352 | 76.8 | 10.3 | 5.8 | 3.2 | 1.8 | 2.1 | 126,505,808 | 1004 | 1154 |
| | vc4 | 0.114 | 70.3 | | | | 88 | 1.996 | 74.8 | 8.1 | 5.6 | 3.7 | 2.5 | 5.2 | 148,334,647 | 1314 | 1572 |
| | vc8 | 0.068 | 117.6 | | | | 118 | 2.890 | 73.4 | 6.2 | 4.9 | 3.6 | 2.7 | 9.2 | 170,770,592 | 1589 | 2073 |

The full output (all rows, rms by region, the q8 error histograms) is in the run log
(`scratch:batch4/full.txt`, scratch, not kept). rms
over voxels with any error budget is the uniform-quantiser value: step 2: 0.707, step 3: 0.816, step 5: 1.414, step 9: 2.58 (papyrus).
The mask costs 0.17-0.57 bpv only because mask voxels share blocks with material; whole masked chunks are not stored by zarr.

### Error by depth below the papyrus face (samples, labelled voxels, dep bins as `ultra audit`)

pyr's error does not depend on depth: rms at every depth -6..+12 is 0.703-0.707 (step 2), 0.809-0.817 (3), 1.367-1.415 (5),
2.34-2.59 (9), max 1/1/2/4, in the label band (+1..+3) and outside it, both samples. Volcomp's error peaks in the band (the
face is the strongest edge): 0343P vc2 rms 2.05 at -6, 2.85 at +1; vc8 4.06 at -6, 6.25 at +1, max 86; 0500P2 vc8 7.02 at +2, max 96.

### Ink signal: band audit AUC (raw CT, ink vs no-ink, by depth), original vs decoded

| depth | 0343P orig | pyr3 | pyr5 | pyr9 | vc2 | vc8 | 0500P2 orig | pyr3 | pyr5 | pyr9 | vc2 | vc8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| -2 | 0.4334 | +0.0004 | +0.0009 | +0.0036 | -0.0009 | -0.0052 | 0.4805 | +0.0001 | +0.0002 | +0.0001 | -0.0002 | -0.0014 |
| -1 | 0.3900 | +0.0003 | +0.0008 | +0.0029 | -0.0007 | -0.0001 | 0.4525 | +0.0001 | +0.0005 | +0.0014 | -0.0005 | -0.0020 |
| +0 | 0.4533 | +0.0001 | +0.0001 | +0.0005 | +0.0004 | +0.0040 | 0.4662 | +0.0002 | +0.0004 | +0.0011 | -0.0000 | +0.0009 |
| **+1** | 0.5747 | -0.0001 | -0.0002 | -0.0011 | +0.0005 | +0.0011 | 0.5295 | -0.0000 | -0.0001 | -0.0005 | +0.0000 | +0.0000 |
| **+2** (peak) | 0.6006 | -0.0001 | -0.0002 | -0.0007 | +0.0007 | +0.0019 | 0.5477 | -0.0000 | -0.0000 | -0.0002 | +0.0002 | +0.0009 |
| **+3** | 0.5572 | -0.0000 | -0.0001 | -0.0003 | +0.0005 | +0.0028 | 0.5332 | -0.0000 | -0.0000 | -0.0001 | +0.0002 | +0.0014 |
| +4 | 0.5273 | -0.0000 | -0.0000 | -0.0001 | -0.0000 | +0.0006 | 0.5095 | -0.0000 | +0.0000 | +0.0000 | +0.0001 | +0.0006 |

pyr1 (lossless) and pyr2 are identical to the original to 4 decimals in the band (largest change anywhere -0.0007). Every other
depth -6..+12 changes by at most 0.0060 (pyr9, 0343P at -4) and by at most 0.0013 for pyr5. The label band (FWHM rule) stays +1..+3
in every column. **The band signal survives every codec tried**: pyr at any step moves the band AUC by at most 0.0011, and volcomp
q 8 (rms 3-7 grey levels in the band) does not lower it either (it raises it by up to 0.0028, presumably by smoothing the noise).

### Speed (CPU, per thread)

pyr encodes at 60-93 MB/s and decodes at 109-170 MB/s per thread (8 threads, machine load 20-40 from other jobs; the samples ran
at 75-80 / 125-140). Volcomp decodes at 660-2070 MB/s per thread on the same chunks: the CPU pyr decoder is 5-15x slower than the
existing codec's.

## Recommendation

- **pyr is not good enough as the local working format for scroll volumes.** At step 3 it stores scroll chunks at 4.1-4.4 bpv
  (1.8-2.0x); the existing volcomp stores hold the same chunks at 0.58-0.64 bpv (q 2) and 0.21-0.24 bpv (q 8): pyr is 7-20x
  larger. A scroll at pyr step 3 would take about 18x the space of its q 8 store.
- On the fragment samples (50-71 % mask) pyr step 3 is 1.45-2.45 bpv, 15-22 % smaller than their blosc copies; a gain, but small.
- **If pyr is used, step 5**: max error 2, rms 1.41, band AUC within 0.0002 of the original, 16 % smaller than step 3. Step 9 is
  another 20 % smaller and still moves the band AUC by at most 0.0011; its |error| 4 voxels are 18 % of the papyrus.
- What the numbers say: the hard maximum-error bound is what costs. At comparable rms (pyr9 2.4 vs vc4 2.9-3.0 on q 2 data) volcomp
  is 8x smaller, and the ink statistic does not need the bound. The predictor (2x mean + trilinear) leaves a residual of rms ~10
  on scroll texture, and no packing fixes that (entropy coding gains at most 8-18 %).
- **What I would try instead** (not built): a transform codec that the GPU can decode by direct addressing. Float 8^3 (or 16^3)
  DCT per block, coefficients quantised with a per-block scale and stored with per-band bit widths in the same header + prefix-sum
  layout pyr uses (so decode stays one thread per coefficient / voxel, no entropy decoder). Without the entropy coder it will be
  larger than volcomp, estimated (not measured) 1.5-3x volcomp's size at the same q, i.e. ~0.4-1.5 bpv: still 3-10x smaller than
  pyr. Simpler still: keep volcomp as the working format, decode on the CPU (0.7-2 GB/s per thread measured here, far above the
  training read rate), and port volcomp's decoder to the GPU only if the bus or host CPU is measured to be the bottleneck.
- The mask rule: volcomp breaks it at 0.07-0.8 % of voxels (ringing at the mask edge, `viol`); a transform working format needs
  pyr's level-0 bitmap (or volcomp's mask mode) to keep 0 exact.

## Tests (`ultra test pyr`, 0.8 s)

Every step 1..9 on structured data (tilted sheets 56/140 with noise, a masked region with a ragged edge, a 255 and a 1) and on
random data with a random mask (a quarter zeros), at 64^3, 37 x 50 x 61, 1 x 1 x 1, 3 x 130 x 5 and 128 x 96 x 32: error
<= floor(s / 2), 0 <-> 0 exact, length <= `pyr_bound`, a truncated stream and a wrong shape are refused. An all-zero 128^3 chunk
is exactly 9 + NB + 4 bytes (one byte per block); a constant chunk decodes within the bound at every step and costs at most 64
full blocks beyond the headers; white noise at step 1 round-trips exactly at 1.233 bytes per voxel (bound 1.43 with a random mask).

## zarr hook (not done: `zarr.c` belongs to another agent)

`zarr.c` would need: a `PYR` entry in its codec enum and name table; parsing of a v3 codec `{"name": "pyr", "configuration":
{"step": s}}` (or a v2 compressor id `pyr`); in the chunk decode switch `pyr_decode(enc, n, chunk_shape, dst)` (zarr chunks are full
size, edge chunks padded, so the shape is the array's chunk shape); in `zarr_write` `pyr_encode` into a `pyr_bound` buffer. The
existing rule that all-zero chunks are not stored applies unchanged.

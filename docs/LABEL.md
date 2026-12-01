# ultra label / ultra audit: training samples from registered fragment labels

`src/label.c`, `src/label.h`. Input is a product of `ultra register` (docs/REGISTER.md): the label canvas `inklabels_raw.tif` and
`mask_raw.tif` (u8, > 127 = set), and the mesh `tifxyz_raw/` in level-0 voxels of the coarse scan. Output is one zarr group per
fragment with u8 arrays `ct`, `ink` and `dep` (NETSPEC section 8).

## Algorithm

1. **Box.** Bounding box of the valid mesh vertices at CT level L, plus 48 voxels, clipped to the array. `ct` is that box of the
   volcomp volume, read whole into RAM.
2. **Columns.** Every canvas px (r, c) with mask > 127 is one column. Its point P and normal N = du x dv are bilinear on the tifxyz
   grid at (u, v) = (c s, r s), as in ufsm `ssurf_pn`. All four vertices of the cell must be set. The px area is |du x dv| s² voxel².
3. **Papyrus side and levels.** On about 20,000 labelled columns (a regular subsample), the CT is sampled at t = -16..16 voxels
   along N and averaged. The papyrus side is the sign with the larger mean, as in fragir `verify.py`. N is flipped so that +t points
   into papyrus. For this scan: air = median CT at t = -16..-10, papyrus = median at t = +4..+10, iso = (air + papyrus) / 2.
4. **Face.** In each column, CT is sampled trilinearly at t = -10..+24 in 0.5-voxel steps and smoothed with a Gaussian along t
   (σ = 1 voxel). The face is the first upward iso crossing with t in [-6.5, +19.5] that has 2 samples (1 voxel) below iso before it
   and 4 samples (2 voxels) at or above iso after it. Its position is interpolated linearly between samples. A column with no such
   crossing gets no label.
   - **The search stops at the mask.** A sample whose nearest voxel is 0 (the scan's mask, docs/SCANS.md) or outside the box ends the
     usable profile: the crossing, its checks and the smoothing support all lie in the first unmasked run. Without this a masked (0)
     stretch in front of the papyrus made a false upward crossing at the mask edge.
5. **Band.** Each column with a face is sampled at t_face + k/4 for k = -32..95, the band [-8, +24) voxels, so each step is a
   quarter voxel. The canvas px is 0.24 to 0.26 voxel, so samples are dense in every direction and the band has no holes.
   - Each sample's nearest voxel keeps the sample nearest to its centre, by an atomic min over a packed u16
     (distance², ink bit, dep).
   - dep is the depth of the voxel centre itself, projected on that column's normal: (k + 4 (v − q)·N) quarter-voxels.
6. **Write.**
   - `ink`: 255 if the column's label is > 127, 0 if not; 128 for every voxel no labelled column with a face reached (outside
     the mask, no face found, outside the band).
   - `dep`: 128 + 4 × depth, clamped to 1..255; 0 where `ink` is 128.
   - `ct`: the raw u8 CT, never normalised.

## Conventions

- Arrays are (z, y, x), C order, at CT level L (default 0). Voxel centres are integers. A box voxel i is level-L voxel `box[d][0] + i`.
  A level-0 point p maps to (p + 0.5) / 2^L − 0.5.
- **dep**: quarter-voxels of level L, + into papyrus, measured from the face found in the CT, not from the mesh. dep 128 is the
  face. The label band of the targets is the `band` attribute (below): +1 .. +3 voxels = dep 130..141.
- **Sample format**: a zarr v2 group. The three arrays are 128³ chunks, blosc-zstd level 5 with byte shuffle, fill 0, and
  `voxel_size_um` in each array's `.zattrs`. All-zero chunks of `dep` are not stored. zarr-python 3 opens the group and reads `ct`.
- **Group attributes**:
  - tool, commit (read from `<repo>/.git` beside the executable; the tree had uncommitted changes)
  - source_url (the ash2txt mirror), source_local, level, box, box_level0, voxel_size_um, energy_kev (parsed from the volume name)
  - mesh, label, mask
  - labelled_mm2, ink_mm2, face_mm2, face_ink_mm2, face_share (by area); no_face_mask_mm2 (no face, the profile reaches the mask)
  - papyrus_side (relative to du x dv), air, papyrus, iso
  - void_below, void_radius, scan_air, scan_papyrus, scan_noise, scan_blur, norm: T_void and R_void of the targets (NETSPEC 4) and the
    scan's levels for the augmentation, from the scan's `ultra norm` measurement (`--norm`, or `ultra target` on an existing sample).
    T_void = the scan's air/papyrus histogram valley, rounded; R_void = ceil(blur · z), 1 − Φ(z) = noise / (papyrus − air): the distance
    from material beyond which the blurred edge adds less than the noise. A scan without a valley (10 of 39) cannot be a sample yet.
  - band: [lo, hi], the label band in whole voxels below the found face, written by `ultra audit` (below)
  - band_voxels, band_voxel_count, band_ink_voxel_count, encoding
- Areas are the mesh's own 3-D px areas (|du x dv| s² × the voxel size²), not 2.215 µm².

## Commands

```
ninja -C build && build/ultra test label
F=/vesuvius/ultra/fragir/PHerc0343P-8.64um-116keV.fill; O=/vesuvius/ultra/samples/PHerc0343P-8.64um-116keV
build/ultra label --ct /vesuvius/nas/volcomp/PHerc0343P/volumes/20250521134555-8.640um-1.2m-116keV-masked.zarr \
  --mesh $F/tifxyz_raw --label $F/inklabels_raw.tif --mask $F/mask_raw.tif --out $O.zarr \
  --norm /vesuvius/ultra/norm/PHerc0343P__20250521134555-8.640um.json                           # 23 s, 7.2 GB RSS
build/ultra audit --sample $O.zarr                                                              # 9 s; writes "band"
F=/vesuvius/ultra/fragir/PHerc0500P2-9.362um-113keV.fill; O=/vesuvius/ultra/samples/PHerc0500P2-9.362um-113keV
build/ultra label --ct /vesuvius/nas/volcomp/PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr \
  --mesh $F/tifxyz_raw --label $F/inklabels_raw.tif --mask $F/mask_raw.tif --out $O.zarr \
  --norm /vesuvius/ultra/norm/PHerc0500P2__20250820143440-9.362um.json                          # 130 s, 31 GB RSS
build/ultra audit --sample $O.zarr
```
The two samples were built before `--norm` existed; their targets were set afterwards with
`build/ultra target --sample $O.zarr --norm /vesuvius/ultra/norm/<scan>.json` (T_void 80 -> 72 for 0343P, 80 -> 69 for 0500P2; R_void 2
for both; docs/DATA.md section 6 has what it changed). The `.fill` registrations are used (their masks have the rejected-tile holes filled; docs/REGISTER.md). Logs and audit tables are in
`/vesuvius/ultra/samples/<name>.log` and `<name>.audit.txt`; the samples built from the earlier registrations are in
`/vesuvius/ultra/samples/old/`. Times were measured with 32 threads while other jobs held the load at about 40.

## Samples (`/vesuvius/ultra/samples/`, level 0, built 2026-12-01 from the `.fill` registrations)

| | PHerc0343P 8.64 µm 116 keV | PHerc0500P2 9.362 µm 113 keV |
|---|---|---|
| box lo (z, y, x) / size | (650, 2130, 1560) / 3155 × 722 × 1912 = 4.36 Gvox | (1155, 1130, 201) / 5902 × 1142 × 3333 = 22.46 Gvox |
| on disk ct / dep / ink | 1.6 GB / 74 MB / 16 MB | 4.5 GB / 264 MB / 72 MB |
| papyrus side, air / papyrus / iso | −(du x dv); 52.5 / 96.9 / 74.7 | −(du x dv); 51.2 / 68.7 / 60.0 |
| labelled px, mm² (ink mm²) | 55,484,054; 274.16 (18.33) | 230,786,084; 1136.12 (78.51) |
| face found: px share; mm² (ink mm²) | 91.3 %; 250.67 (17.94) | 85.5 %; 971.61 (59.30) |
| band voxels (ink) | 113,984,812 (8,041,627) | 383,822,438 (23,048,140) |
| label band (`ultra audit`) | +1 .. +3 (AUC peak 0.6006 at +2) | +1 .. +3 (AUC peak 0.5477 at +2) |

Before (`old/`, the registrations without hole filling, face search not stopped at the mask): 0343P labelled 254.64 mm² (ink 15.56),
face 91.5 % = 233.27 mm² (ink 15.26), band voxels 106,168,961 (ink 6,855,487); 0500P2 labelled 1112.84 mm² (ink 77.72), face 87.0 %
= 968.07 mm² (ink 59.98), band voxels 377,839,289 (ink 23,088,334).

**Where no face is found** (the log splits the no-face area by cause and by z eighth of the box).

| no face, mm² | PHerc0343P | PHerc0500P2 |
|---|---|---|
| profile reaches the mask (CT 0) | 1.71 | 111.94 |
| … of which CT 0 at the mesh point itself | 0.79 | 96.56 |
| smoothed profile stays below iso | 11.14 | 21.12 |
| stays at or above iso | 6.17 | 12.84 |
| crossings fail the 1-voxel / 2-voxel checks | 4.46 | 18.61 |
| total | 23.48 (8.6 %) | 164.51 (14.5 %) |

- **0500P2: the scan has no CT under 8.5 % of the label.** 96.6 mm² of labelled mesh lie on voxels that are 0 in the published
  masked volume. They sit at both ends of the box in z: no face for 40 % of the label in z 1155-1892 and 84 % in z 6319-7057,
  against 5-7 % in every other eighth. The scan's metadata keeps z 1528..7056 of the reconstruction (docs/SCANS.md, z crop), and the
  SAM2 mask leaves only 8-14 % of the voxels non-zero in the bottom slices. This is missing data, not a bug in the face search; the
  label there cannot be used. The rest (52.6 mm², 4.6 %) is the same kind of loss as in 0343P (folds, torn edges, a second sheet).
- 0343P: mostly folds and torn edges in the lower third (24-30 % no face in the last two z eighths).
- Stopping the search at the mask prevents a false crossing at a mask edge. Together with the new registrations the face share moved
  91.5 → 91.3 % (0343P) and 87.0 → 85.5 % (0500P2); the two effects were not separated.

## Band audit (`ultra audit`)

`ultra audit` uses every voxel with dep ≠ 0, binned to whole voxels below the found face: depth k holds dep − 128 in [4k − 2, 4k + 1].
AUC is P(CT of an ink voxel > CT of a no-ink voxel), with ties counted as ½. The means are the mean raw-CT profiles.

**The label band.** `ultra audit` writes `"band": [lo, hi]` into the sample's attributes: the run of depth bins around the AUC peak
whose excess over ½ is at least half the peak's (full width at half maximum, no tuned number). Both samples: +1 .. +3. The targets
(docs/DATA.md) label voxels with dep − 128 in [4 lo − 2, 4 hi + 1] as ink or papyrus.

**PHerc0343P 8.64 µm 116 keV**

| depth | n no ink | n ink | mean no ink | mean ink | AUC |
|---|---|---|---|---|---|
| −6 | 3,295,654 | 247,744 | 57.24 | 57.13 | 0.5072 |
| −5 | 3,287,089 | 247,512 | 55.65 | 55.32 | 0.5006 |
| −4 | 3,274,819 | 246,957 | 52.63 | 52.04 | 0.4931 |
| −3 | 3,262,633 | 246,493 | 46.97 | 46.02 | 0.4800 |
| −2 | 3,251,896 | 245,872 | 40.45 | 37.91 | 0.4334 |
| −1 | 3,242,024 | 246,018 | 43.42 | 38.97 | 0.3900 |
| 0 | 3,215,283 | 244,219 | 67.13 | 64.91 | 0.4533 |
| +1 | 3,220,203 | 244,533 | 103.06 | 107.31 | 0.5747 |
| +2 | 3,220,727 | 244,509 | 126.18 | 133.83 | **0.6006** |
| +3 | 3,209,375 | 243,996 | 125.70 | 131.15 | 0.5572 |
| +4 | 3,201,050 | 243,795 | 114.15 | 117.21 | 0.5273 |
| +5 | 3,196,572 | 243,218 | 105.00 | 108.02 | 0.5247 |
| +6 | 3,190,048 | 243,117 | 100.57 | 104.16 | 0.5284 |
| +7 | 3,184,176 | 242,654 | 98.44 | 102.01 | 0.5276 |
| +8 | 3,179,155 | 242,525 | 97.05 | 100.11 | 0.5241 |
| +9 | 3,173,625 | 242,003 | 96.11 | 98.55 | 0.5205 |
| +10 | 3,166,979 | 241,706 | 95.77 | 97.89 | 0.5186 |
| +11 | 3,160,963 | 241,549 | 95.79 | 97.72 | 0.5181 |
| +12 | 3,155,127 | 241,306 | 95.80 | 97.79 | 0.5198 |

**PHerc0500P2 9.362 µm 113 keV**

| depth | n no ink | n ink | mean no ink | mean ink | AUC |
|---|---|---|---|---|---|
| −6 | 11,330,389 | 719,038 | 63.20 | 65.94 | 0.5179 |
| −5 | 11,303,924 | 718,056 | 60.13 | 62.53 | 0.5168 |
| −4 | 11,267,207 | 717,287 | 55.49 | 57.25 | 0.5125 |
| −3 | 11,220,061 | 715,153 | 48.36 | 49.17 | 0.5032 |
| −2 | 11,179,892 | 712,647 | 39.04 | 38.45 | 0.4805 |
| −1 | 11,129,907 | 711,230 | 34.61 | 32.76 | 0.4525 |
| 0 | 11,026,597 | 705,437 | 48.79 | 47.51 | 0.4662 |
| +1 | 10,994,311 | 703,933 | 83.84 | 85.48 | 0.5295 |
| +2 | 11,008,358 | 704,714 | 117.86 | 122.27 | **0.5477** |
| +3 | 10,953,276 | 702,004 | 127.25 | 131.33 | 0.5332 |
| +4 | 10,904,043 | 698,874 | 114.58 | 115.89 | 0.5095 |
| +5 | 10,867,899 | 696,960 | 98.23 | 96.91 | 0.4908 |
| +6 | 10,834,569 | 695,161 | 88.17 | 85.61 | 0.4819 |
| +7 | 10,801,153 | 692,986 | 83.60 | 80.81 | 0.4795 |
| +8 | 10,772,809 | 691,534 | 81.84 | 79.19 | 0.4800 |
| +9 | 10,745,528 | 689,882 | 81.54 | 79.13 | 0.4816 |
| +10 | 10,722,659 | 688,190 | 81.97 | 79.88 | 0.4840 |
| +11 | 10,701,533 | 686,875 | 82.76 | 81.00 | 0.4865 |
| +12 | 10,677,990 | 685,224 | 83.67 | 82.08 | 0.4882 |

**Reading.**
- **The profile is not flat.** On both scans the AUC peaks just inside the found face, at +2 voxels: 0.601 on 0343P and 0.548 on
  0500P2. Ink voxels are 4 to 8 CT levels brighter there.
- **The dip at −1 is mostly an artefact.** The AUC drops to 0.39 / 0.45 at −1, but each column's face is found from its own CT.
  A brighter (inked) surface layer crosses iso slightly earlier, so the same physical voxel gets a larger depth under ink than
  beside it.
- **The +2 peak is partly the same effect.** Part of the signal at +1..+3 is also this face-placement effect rather than
  ink seen at a fixed depth.
- **Below +4 the scans differ.** 0343P ink stays brighter down to +12 (AUC about 0.52, a thick multi-layer fragment). In 0500P2 it
  turns slightly darker (AUC about 0.48).
- **The −6..−4 tail** (AUC 0.50–0.52) is air or loose fibres in front of the surface.
- **The labels are not eroded and the AUC is per voxel,** so the edge pixels (registration residual p50 9–13 µm, about 1 voxel)
  dilute the contrast.
- **Conclusion.** The labels carry a real but weak raw-CT signal in the first 1–3 voxels below the face at the evaluation recipe.

## Overlays (next to each sample, `/vesuvius/ultra/samples/<name>_*.png`)

- **`_slab.png`**: the CT along the mesh, one px per 4 canvas px. Each px is the mean of t_face + 0.5..2 voxels (the mesh t = 0..2
  where there is no face), gray = 1.5 × CT.
  - Red: ink label edges.
  - Yellow: the label mask's outline (nothing is dimmed).
  - Blue tint: labelled but no face found.
- **`_z.png`, `_y.png`, `_x.png`**: full orthogonal slices through the box. The slice point is the found face (+1 voxel) at the
  centre of the 64 × 64 (level-2 px) window with the most ink px that have a face.
  - Blue tint: the written band (−8..+24).
  - Red / green: [−1, +2] voxels from the face under ink / no ink.
- **`_zc.png`, `_yc.png`, `_xc.png`**: 320-voxel crops of those slices at 2×.
  - For these flat fragments the y slice lies almost in the sheet. The z and x slices cut across it and show the face tracking
    the surface.
  - Point used: 0343P box voxel (855, 597, 1053); 0500P2 (3697, 735, 762).

## Test

`ultra test label` checks an analytic tilted plane, normal (1, 0.3, −0.5)/|·| in (z, y, x):
- CT = 100 + 80 tanh(sd / 1.5), where sd is the signed distance to the plane.
- The 9 × 9 mesh has a 2.4-voxel vertex spacing (s = 0.2, so the canvas px is 0.48 voxel). It sits 3 voxels into the air, and
  du x dv points to the air, so the side flip is exercised.
- Ink is on columns < 20; the mask is cleared on rows < 4.

Required:
- side −1, and iso within 3 of 100
- a face in every labelled px
- |dep / 4 − sd| ≤ ¼ voxel for every written voxel
- no hole in the band (sd in [−7.5, 23.5] under the mask, 1 voxel in from the mesh edge)
- no voxel written beyond the reach of a sample
- ink correct away from the label edge

Result: faces 1517 / 1517, 12,464 voxels written, max dep error 0.145 voxel, 0 holes, 0 outside, 0 wrong ink.

The mask stop: with CT set to 0 for sd < −1 (right in front of the face) no face is found (0 / 1517); with CT 0 for sd > 6 (deep in the
papyrus) every face is still found (1517 / 1517); every profile reports touching the mask. The band rule is checked on a made-up AUC
profile.

## Limits

- **One sheet per column.** The face is the first crossing within −6.5..+19.5 voxels of the mesh. A mesh that is more than 6
  voxels inside papyrus, or a column where another sheet lies in front, gives a wrong or missing face. There is no lateral
  smoothing or outlier filter of the face map.
- **Overlapping bands.** Where bands of different columns overlap (folds), each voxel takes the column with the nearest sample
  centre.
- **The papyrus level is measured +4..+10 voxels from the mesh**, below the bright surface layer (peak about 125 at +2..+3). So
  iso is low relative to the surface peak but well above air.
- **RAM.** The CT box is held whole in RAM (22.5 GB for 0500P2); band work arrays are allocated per 128³ chunk on demand.
- **ink 128 is stored, not fill.** Every chunk of `ink` is written, because fill 0 means "no ink".

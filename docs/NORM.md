# Corpus normalisation (`ultra norm`)

Source: `src/norm.c`, `src/norm.h`. Only ESRF BM18 scans of 2025-2026 are used (`docs/SCANS.md`); the DLS scans (Frag1-6, PHerc0172 7.91 um) are not in the tables
or the code (`--table` skips volume ids before 2025; the old PHerc0172 JSON is left in place, unread).

```
ultra norm --in ZARR_GROUP --meta METADATA_JSON [--level L] [--z A:B] --out FILE.json     measure one scan
ultra norm --table /vesuvius/ultra/norm                                                    the tables below
```

`--meta` is the volume's `metadata.json` (a local file or an https URL; the cached copies are in `/vesuvius/ufsm/ufsm2/norm/meta/`). Per-scan JSON are in
`/vesuvius/ultra/norm/<scroll>__<volume id>-<um>um.json` (39 ESRF scans measured 2026-12-01; the earlier files were replaced, the first four fields below agree
with them: air, papyrus, noise and blur are identical to the earlier files).

## Export window and re-window (exact)

`norm_window_u8(f, lo, hi) = rint(clamp((f - lo)/(hi - lo), 0, 1) * 255)`: ties to even, NaN and anything at or below `lo` give 0, `f >= hi` gives 255 (`docs/SCANS.md`).
`norm_window_u16` is the same window in the u16 stage; with the volume's `dataset_used_min/max` it reproduces the recorded `window_u16_min/max`: Paris 4
(-0.04..0.22 over -0.055924..0.327073) gives 2725 and 47214 (test `norm_window`), and so does every one of the 24 volumes whose metadata records a dataset range
(table "Export windows", column "recomputed": no DIFF). The 15 other volumes record no dataset range (the 14 8.64 um scans except PHerc0268, and PHerc0500P2 2.215 um, whose recorded
u16 window starts at -8171), so their u16 window cannot be checked; their float window is the one in `target_window_f32_*`.

`norm_rewindow(lo, hi, lo2, hi2, lut)`: the u8 volume exported with window lo..hi, as it would have been exported with lo2..hi2: `lut[v] = window_u8(lo + v/255 (hi - lo), lo2, hi2)`,
`lut[0] = 0` (the mask) and a real voxel never becomes 0 (floor 1; only values below the new `lo` are affected). Equal windows give the identity. The target is the
evaluation recipe's window NORM_LO..NORM_HI = -0.03..0.145; the windows come from `norm_meta`, and `norm_map` uses this table for every scan that is not at an
evaluation recipe (8.64 um / 116 keV or 9.362 um / 113 keV: identity, 0, 0). 32 of the 39 scans (every 8.64 and 9.362 um scan, PHerc0500P2 2.215 um and PHerc0009B 2.401 um)
were exported with -0.03..0.145 and map to the identity. Seven 2.4 um scans have another window: PHerc0139 (0.21), 0814 (0.22), 1299 and 0841 (0.19), 1667 and MAN5 (0.21),
Paris4 (-0.04..0.22); their u8 grey differences are multiplied by 1.26-1.49 (the slope column) when put on the recipe window.

### Cross-check against the data

The data view: the measured air and papyrus levels of each scan, passed through its LUT, against the evaluation scrolls' medians (air 56.4, papyrus 138; table
"Export windows", last two columns; `data gain` is the papyrus-air ratio the old level-matching table used).

- The 8.64 and 9.362 um scans (identity LUT) agree with the target within air +-4 and papyrus -9..+13 (0814 9.362 um +13, 0846A +7, 0268 +6): the scan-to-scan
  spread of the evaluation scrolls themselves is air 54-58 and papyrus 132-144, so these are not disagreements.
- The other scans disagree, and the disagreement is not an error of the window: it is that the reconstructed value of papyrus depends on the beam energy and optics, so
  the same float window does not give the same grey level for the same material. Exact re-windowing puts every scan on one float scale; it does not make papyrus look alike.
  Air after the LUT: within +10 of the target for all (PHerc0814 2.399 um +10, MAN5 +7, 1667 +4, Paris4 -4, others -3..+3). Papyrus after the LUT: PHerc0139 2.399 um +36 (174), 0814 +65 (203),
  1299 +25 (163), 1667 +95 (233), MAN5 +105 (243), Paris4 +32 (170), 0841 2.403 um +20 (158); PHerc0009B 2.401 um (identity LUT) +35 (173). For these scans the data gain (the factor on grey-level differences that would put their papyrus - air on the
  target's) is 0.62-1.03, whereas the LUT's slope is 1.26-1.49 (PHerc0009B 2.401 um: data 0.68, LUT 1.00): the two views point in opposite directions, and the LUT puts the papyrus of 1667 and MAN5 near saturation (233, 243) where the previous
  level-matching table put it at 138. Which view the sampler applies
  (the exact re-window alone, or re-window plus a measured papyrus gain) is the lead's decision; `norm_map` now applies the exact one, and this table is the measure of
  what remains.
- Noise and blur additions (`norm_map`) are first-order models as before; the noise now scales by the window slope (hi-lo)/0.175 instead of the level gain.

## What is measured

48 blocks of 128^3 at level L (default 0; the 2.2-2.4 um scans at level 2, 9.6 um), seed fixed in the code, z stratified over the allowed range, y and x uniform. A
candidate block is accepted when its level-5 footprint is nonzero everywhere and at least a quarter papyrus (Otsu on the level-5 histogram), so blocks lie inside the
material. Blocks are read and measured on 8 threads; the result is independent of the thread count. One Otsu threshold T comes from the pooled histogram of the blocks; each block is then:

- **air, papyrus**: median grey (interpolated within the u8 bin) of the voxels in the cube-eroded air (radius 4) and papyrus (radius 3) masks.
  Value = median over blocks, `sd` = 1.4826 MAD over blocks.
- **noise**: white-equivalent sigma, `sqrt(max((1.4826 MAD(d))^2 - 1/12, 0) / 8)` of the mixed third difference `d = dx dy dz v` over cells whose 8
  corners all lie in the eroded air or papyrus masks (planar edges cancel in `d`; 1/12 removes the dither used to smooth the integer histogram).
  It includes the u8 rounding noise (1/12 per voxel).
- **blur**: mean grey by signed distance to the Otsu surface (exact EDT, 1-voxel bins from -10 to 8, air negative); the 10-90 % width of that
  profile divided by 2.563 (a Gaussian-equivalent sigma, in voxels of the measured level). It is the same definition as ufsm2's `w10-90` column.
  An unsharp-masked scan (c = 4, sigma 1.2 px, as in the prize reconstructions) has an edge much sharper than its underlying Gaussian; this
  number is the effective width, not the pre-sharpening blur.
- **T_void**: the air/papyrus histogram valley, the lowest point of the (1 4 6 4 1)-smoothed histogram between the highest bin below T and the highest bin from T up; NAN
  unless it is an interior minimum (peaks 10 bins apart, valley 3 bins from either). Per scan it is taken on the pooled histogram of the blocks, its spread is 1.4826 MAD of the
  per-block valleys. The dip is shallow in real data (0.88 of the air peak in PHerc0257 9.362 um at the valley bin 63; the papyrus lower tail is wide), so 10 of the 39 scans have no
  interior minimum and print `nan`; the others are listed in the tables. Void = below T_void is the NETSPEC target rule.
- **exact zeros**: `zeros` = voxels equal to 0 in the sampled blocks (these include mask voxels: a block may reach the mask edge, since only its level-5 footprint is tested);
  `iso` = zeros with no other zero within the 7^3 cube (not part of a mask edge, margin 3 voxels excluded).
- **voxels at 255**: count, and their shape per block: the largest 6-connected component, the largest inscribed radius (EDT to the nearest other voxel), the voxels in components of
  inscribed radius >= 3 ("solid"). Over the whole level-5 volume (allowed z only): the fraction of voxels >= 250 (a body at least 32 voxels across).
- **radial trend**: Theil-Sen slope of the per-block air and papyrus level against r = distance of the block centre from the array centre / (half the narrower array side); the
  value is the change from the axis to r = 1 (and its standard error, robust residual sd / (sqrt n sd(r))). The array centre is assumed to be the scan axis (not checked).
- **z trend and banding**: 256 patches of 128 x 128 x 2 voxels, one per z stratum over the allowed range, each the accepted footprint nearest the array centre; their papyrus (>= T) and air
  (0 < v < T) medians along z. Drift = Theil-Sen slope over the sampled z range (level change over the whole scan); sd = robust sd about the trend; band = the strongest
  least-squares sinusoid over 240 log-spaced periods from 6 sample spacings to half the range (amplitude and period, level-0 voxels), floor = the median amplitude over the same
  periods (a pure-noise profile has band / floor about 2-4); `at z_step` = the amplitude at the period the metadata's `z_step` (stage step in mm / voxel size) implies.
  Only PHercParis4 has `nb_scans` = 36 passes in its metadata, every other scan records 1 (a single helical scan; z_step is the helix pitch, 0 for the 8.64 um scans of 2025-05).

Calibration on synthetic tilted sheets (`test_norm_synth`; sheet pitch 30, thickness 10, sigma_blur 1.0, noise 3.0, air 55, papyrus 145): 55.00,
145.0, 3.019 and 0.961 (tolerances: levels 1, noise 15 %, blur 20 %); T_void 100 (middle of the two peaks, tolerance 6). The same sheets at sigma_blur 1.3 read 1.11 (-15 %): the distance to the
nearest opposite-class voxel centre depends on the sheet's tilt, so the edge width carries a per-orientation bias of this size (an earlier variant
that took the surface from a smoothed copy spanned -15 % to +21 % over sigma 0.8-2.0 and four orientations). Noise read +0.6 % (the u8 rounding adds 1/12 per voxel).

## Tests (`ultra test norm_*`)

| test | what it checks |
|---|---|
| `norm_window` | Paris 4 u16 window (2725, 47214), clamping, NaN and +-inf, ties to even (127.5 -> 128, 0.5 -> 0, 1.5 -> 2, 2.5 -> 2), the 256 levels of the recipe window map to themselves |
| `norm_lut` | equal windows give the identity, monotone, never 0 for v >= 1, equals the formula evaluated through the float value for 6 windows, lut[100] = 137 for -0.03..0.21 |
| `norm_synth` | levels, noise, blur, T_void on synthetic sheets with known values |
| `norm_zeros` | 30 isolated zeros and a 4^3 zero cube: zeros 94, isolated 30; 255s: a 2-thick sheet (3362, radius 1), an 8^3 body (radius 4, solid 512), 7 singles |
| `norm_trend` | Theil-Sen slope 20.03 (20), z drift -8.03 (-8), band 4.86 (5) at period 4018 (4000), amplitude at the given period 4.99, pure noise band / floor 2.6 |
| `norm_store` | end to end on a synthetic zarr store (256 x 512 x 512, pyramid to level 5, radial and z gradients, a 40-voxel banding, isolated zeros at 1e-4): T_void within 8 of the mid level, radial papyrus slope +14.8 (true 20, reduced by the block size), air drift +9.8 (+10), band 5.75 (6) at period 40, isolated-zero rate 8.6e-5 (expected 8.3e-5) |
| `norm_guard`, `norm_guard_store` | the reserved-range guard on reads, and on the whole measurement (`--z` into the reserved range exits with 3; the sampled blocks and patches end below the start) |
| `norm_map` | the LUT of `norm_map` is the re-window, identity for an evaluation recipe, extra blur / noise values |

`norm_store` takes about 2 s (7 s while the machine is loaded), `norm_guard_store` 1 s, the others under 1 s.

## Reserved-range guard

`norm.c` holds the 13 evaluation scrolls (PHerc 0125, 0191, 0211, 0257, 0358, 0813, 0826, 1203, 1545, 0268, 0800, 1218, 1447) with level-0 Z
and the reserved start `ceil(2Z/3)` from `docs/DATA.md`. A store is recognised by the PHerc number in its path, or, if renamed, by its level-0 Z
(shape at the level, +-1). `norm_z_limit` returns the exclusive z limit at a level (`reserved >> level`: a level-L voxel is allowed only if all
`2^L` level-0 planes it covers are below the start); `norm_read` is the only reader `ultra norm` uses (blocks, the level-5 volume, the z-profile patches) and returns -2 for any box past it. Block
and patch placement is clipped to the limit (also for the level-5 footprint scan), an explicit `--z` past it is refused with exit code 3, and the JSON
records `z_level0` (the z range of the sampled blocks) and `z_limit_level0`. Verified: `--z 13000:14500` on PHerc0125 and `--level 2 --z 3000:3500`
(limit 3473) are refused; tests `norm_guard`, `norm_guard_store`. Other code that cuts samples should call `norm_read` / `norm_z_limit`.

## API (`norm.h`)

`norm_window_u8`, `norm_window_u16`, `norm_rewindow`, `norm_meta` (see above). `norm_load` reads a measurement JSON (it must carry the `window` block). `norm_target(eval scans, n, um, &recipe, &jitter)`:
target = median over the evaluation scans of that voxel size (`um = 0`: all 13), jitter = min..max over all given scans. `norm_map(src, &target, lut, &extra_blur, &extra_noise)`:
`lut` is the exact re-window of the scan's export window onto the recipe window, plus the Gaussian sigma and white noise sigma, in target voxels, to add after resampling the mapped source to the
target voxel size: `extra_blur = sqrt(max(sigma_t^2 - sigma_s^2, 0))` in um, where `sigma_s` includes `(um_t^2 - um_s^2)/12` for box resampling to a coarser grid;
`extra_noise = sqrt(max(noise_t^2 - (g noise_s / r^1.5)^2, 0))` with `g = (win_hi - win_lo)/(0.145 + 0.03)` and `r = um_t / um_s` when `r > 1` (white-noise assumption: block
averaging of r^3 voxels). The noise and blur additions are first-order models; only the levels are exact.

## Findings

All ranges are over the sampled blocks of non-reserved data; the full per-scan numbers are in the tables below ("Ranges for augmentation" is what `--table` writes for the sampler).

- **T_void** (histogram valley): corpus median 69 (spread 3.0, 29 scans with a valley), range 58-74; the evaluation scrolls 67-72 (9 of 13 have a valley, median 69); 2.4 um scans pooled to 9.6 um
  are lower (58-65, plus 0500P2 2.215 um 72 and 0009B 2.401 um 68) because their air level is lower (42-47). The spread over blocks within a scan is 1.5-11.9 (median 4.5). T_void sits at about 0.16 of the
  way from air to papyrus (69 against 56 and 138), far below the Otsu threshold (98): "void" by this rule is air and the first part of the blurred edge only.
- **Exact zeros inside material**: essentially none. Isolated zeros (no other zero within 3 voxels) are 0-36 per million voxels (median 9.8; the evaluation scrolls 1.8-22), i.e. at most one in 27 thousand;
  all zero voxels in the blocks, 0-4.6 % (median 0.34 %, evaluation scrolls 0.02-1.1 %), are mask voxels at block corners and edges (blocks are accepted on their level-5 footprint). Zero stays a reliable mask value.
- **Radial trend** (level change from the scan axis to r = 1; Theil-Sen, se 1-10): evaluation scrolls air -15..+3 (median -8), papyrus -16..+10 (median +1); all 39 scans air -15..+6, papyrus -16..+22.
  Air is lower toward the edge (the air inside a rolled scroll is brighter than the air around it). The standard errors are 1.5-10, so most individual slopes are not significant; the range is an upper bound on the effect.
  Two scans (PHerc1299, 1667) have too few papyrus blocks for a papyrus slope (sparse sheets).
- **z trend** (level change over the scan): air -26..+42 (evaluation scrolls -12..+29), papyrus -19..+10 (evaluation scrolls -11..+7); robust sd about the trend: air 1.7-20 (large: the air level jumps between
  inside and outside the scroll, which the nearest-to-centre patch picks up), papyrus 1.9-9.0 (median 4.3).
- **Banding** along z: no resolved periodicity at the pass spacing. The amplitude at the period the metadata's `z_step` implies is 0.17-2.7 grey levels (median 0.84, 19 scans with a z_step), 0.16-1.8 times the floor of
  the amplitude over all periods (median 0.70): at or below the noise floor of this estimator. The strongest periodicity over all periods is 1.4-12 (papyrus; evaluation scrolls 2.2-10.6) at long periods (2000-37000 voxels), 1.9-8 times
  the floor: slow structure (the scroll's own layout), not helical-pass banding. PHercParis4 (36 passes, period 2131 voxels): 0.27 at the pass period, floor 0.57, strongest 5.1 at 9729 voxels.
- **Noise**: sigma 0.35-1.02 (median 0.55) u8 levels, evaluation scrolls 0.40-0.63; edge blur 0.58-1.33 voxels (median 0.82), evaluation scrolls 0.73-1.33.
- **Levels**: air 41.9-58.2 (evaluation scrolls 54.1-58.2), papyrus 124-177 (evaluation 132-144), papyrus - air 75.6-131 (evaluation 77-87).
- **255 saturation of PHerc0500P2 9.362 um: papyrus, not mount.** In the 33 sampled blocks that have any (of 38): 28,447 voxels = 357 per million, the same as the other 9.362 um scans (306-1889 per million; the
  evaluation scrolls, with the 8.64 um ones, 157-1889); every component is thin (inscribed radius at most 1.73 voxels, the largest component 1,726 voxels, none solid), their weighted mean r is 0.29 (inside, not at the rim). Over the whole
  level-5 volume (416,043 nonzero voxels of 32^3 means) no voxel is >= 250 (0.0 per million), so there is no body at least 32 voxels (300 um) wide at saturation anywhere in the scan, which a mount would be.
  The upstream 99.8 % histogram point 0.1715 > 0.145 says more than 0.2 % of the reconstruction is above the window; the blocks hold 0.036 %, so most of that share is outside the sampled material or outside the
  published mask (not measured here). The only scan with a solid saturated body in the blocks is PHercMAN5 (3.5 million voxels in components of inscribed radius up to 52 voxels, 4 % of its voxels, level-5 fraction 4007 per million): an
  object, not papyrus sheets.

## Tables (`ultra norm --table /vesuvius/ultra/norm`, 2026-12-01)

### Levels (ESRF BM18 2025-2026, 39 scans)

Median over the sampled blocks with the spread (1.4826 MAD) in brackets; T_void: histogram valley of the pooled blocks (spread over blocks).

| scan | eval | um | keV | air | papyrus | noise | blur | T_void | z range (level 0) | q |
|---|---|---|---|---|---|---|---|---|---|---|
| PHerc0268 | yes | 8.64 | 116 | 56.9 (4.6) | 144.3 (7.1) | 0.45 (0.05) | 1.33 (0.21) | nan (10.4) | 609-9751 | 8 |
| PHerc0800 | yes | 8.64 | 116 | 54.3 (2.7) | 132.8 (3.7) | 0.48 (0.08) | 1.04 (0.13) | nan (4.5) | 71-16078 | 8 |
| PHerc1218 | yes | 8.64 | 116 | 57.0 (3.0) | 139.1 (5.1) | 0.53 (0.11) | 0.93 (0.14) | nan (4.5) | 123-15271 | 8 |
| PHerc1447 | yes | 8.64 | 116 | 54.8 (2.4) | 131.9 (3.5) | 0.49 (0.10) | 0.81 (0.12) | 68 (4.5) | 166-15885 | 8 |
| PHerc0125 | yes | 9.362 | 113 | 56.1 (4.0) | 138.0 (3.4) | 0.58 (0.19) | 0.93 (0.10) | 67 (3.0) | 978-13791 | 8 |
| PHerc0191 | yes | 9.362 | 113 | 56.4 (2.1) | 136.1 (4.0) | 0.51 (0.12) | 0.75 (0.14) | 70 (3.0) | 1019-12520 | 8 |
| PHerc0211 | yes | 9.362 | 113 | 56.1 (2.5) | 139.9 (3.4) | 0.56 (0.23) | 0.74 (0.14) | 69 (4.5) | 624-12925 | 8 |
| PHerc0257 | yes | 9.362 | 113 | 57.4 (2.5) | 137.8 (2.8) | 0.63 (0.14) | 0.83 (0.12) | nan (3.0) | 1786-12401 | 8 |
| PHerc0358 | yes | 9.362 | 113 | 55.6 (4.3) | 141.6 (5.4) | 0.61 (0.22) | 0.73 (0.11) | 72 (3.0) | 1173-9657 | 8 |
| PHerc0813 | yes | 9.362 | 113 | 56.4 (2.5) | 138.0 (3.2) | 0.55 (0.19) | 0.76 (0.13) | 70 (4.5) | 1632-11140 | 8 |
| PHerc0826 | yes | 9.362 | 113 | 54.1 (3.1) | 136.1 (3.2) | 0.40 (0.12) | 0.73 (0.10) | 67 (1.5) | 76-11250 | 8 |
| PHerc1203 | yes | 9.362 | 113 | 58.2 (3.0) | 138.8 (3.6) | 0.56 (0.25) | 0.82 (0.07) | 69 (3.0) | 1011-12630 | 8 |
| PHerc1545 | yes | 9.362 | 113 | 57.8 (3.4) | 142.6 (2.5) | 0.61 (0.26) | 0.75 (0.08) | 68 (3.0) | 1117-13853 | 8 |
| PHerc0500P2 |  | 2.215 | 111 | 53.8 (2.4) | 129.4 (5.5) | 0.50 (0.16) | 0.96 (0.09) | 72 (4.5) | 348-27668 | 2 |
| PHerc0139 |  | 2.399 | 78 | 42.4 (1.5) | 127.4 (4.3) | 0.66 (0.18) | 0.72 (0.16) | 59 (3.0) | 3084-76584 | 2 |
| PHerc0814 |  | 2.399 | 78 | 46.5 (1.8) | 142.1 (8.2) | 0.77 (0.24) | 0.88 (0.23) | 59 (4.5) | 2948-73608 | 2 |
| PHerc1299 |  | 2.399 | 78 | 46.8 (2.0) | 130.5 (2.9) | 0.69 (0.34) | 0.77 (0.09) | 65 (4.5) | 2556-49116 | 2 |
| PHerc1667 |  | 2.399 | 78 | 44.0 (2.7) | 170.3 (65.4) | 0.46 (0.11) | 0.58 (0.13) | 61 (3.0) | 2188-36628 | 2 |
| PHercMAN5 |  | 2.399 | 78 | 46.2 (2.2) | 177.3 (6.1) | 0.74 (0.69) | 1.05 (0.15) | 60 (7.4) | 2784-31336 | 2 |
| PHercParis4 |  | 2.4 | 78 | 45.1 (1.9) | 124.1 (5.9) | 0.66 (0.34) | 0.75 (0.14) | 59 (3.0) | 1556-74232 | 2 |
| PHerc0009B |  | 2.401 | 77 | 52.6 (4.6) | 172.6 (4.3) | 1.02 (0.93) | 0.99 (0.18) | 68 (4.5) | 424-28576 | 2 |
| PHerc0841 |  | 2.403 | 77 | 41.9 (1.9) | 126.5 (2.2) | 0.67 (0.28) | 0.73 (0.12) | 58 (3.0) | 148-14836 | 2 |
| PHerc0009B |  | 8.64 | 116 | 53.9 (3.2) | 138.0 (5.2) | 0.47 (0.17) | 0.89 (0.18) | 69 (11.9) | 42-9417 | 8 |
| PHerc0175A |  | 8.64 | 116 | 54.6 (3.1) | 133.8 (5.5) | 0.48 (0.11) | 0.89 (0.14) | 69 (4.5) | 25-12492 | 8 |
| PHerc0175B |  | 8.64 | 116 | 54.8 (4.0) | 135.7 (4.0) | 0.49 (0.09) | 0.91 (0.17) | 69 (7.4) | 179-15638 | 8 |
| PHerc0306B |  | 8.64 | 116 | 54.9 (3.8) | 142.1 (6.7) | 0.55 (0.15) | 0.90 (0.20) | nan (7.4) | 17-15591 | 8 |
| PHerc0343 |  | 8.64 | 116 | 56.0 (3.0) | 137.3 (4.7) | 0.55 (0.11) | 0.92 (0.14) | nan (3.0) | 79-17822 | 8 |
| PHerc0343P |  | 8.64 | 116 | 55.6 (4.7) | 138.8 (9.2) | 0.43 (0.20) | 0.78 (0.14) | 72 (8.9) | 27-5298 | 8 |
| PHerc0483A |  | 8.64 | 116 | 55.1 (3.2) | 131.9 (3.0) | 0.54 (0.11) | 0.93 (0.11) | nan (11.9) | 68-15580 | 8 |
| PHerc0483B |  | 8.64 | 116 | 55.1 (3.5) | 135.4 (2.9) | 0.53 (0.11) | 1.01 (0.20) | nan (3.0) | 1013-11716 | 8 |
| PHerc0490A |  | 8.64 | 116 | 56.4 (3.8) | 137.5 (6.2) | 0.52 (0.10) | 0.94 (0.12) | 70 (8.9) | 15-11682 | 8 |
| PHerc0490B |  | 8.64 | 116 | 57.5 (3.2) | 142.3 (5.5) | 0.56 (0.09) | 0.97 (0.16) | nan (5.9) | 46-10644 | 8 |
| PHerc1451 |  | 8.64 | 116 | 54.4 (1.7) | 141.2 (3.9) | 0.45 (0.13) | 0.71 (0.09) | 74 (5.9) | 185-17709 | 8 |
| PHerc0139 |  | 9.362 | 113 | 54.0 (2.1) | 137.3 (3.1) | 0.42 (0.11) | 0.65 (0.10) | 72 (3.0) | 143-13880 | 8 |
| PHerc0500P2 |  | 9.362 | 113 | 52.0 (1.9) | 134.2 (8.8) | 0.35 (0.08) | 0.64 (0.11) | 69 (4.5) | 1534-6984 | 8 |
| PHerc0814 |  | 9.362 | 113 | 58.0 (3.8) | 150.7 (5.1) | 0.58 (0.17) | 0.72 (0.09) | 70 (3.0) | 1057-12886 | 8 |
| PHerc0846A |  | 9.362 | 113 | 56.9 (5.8) | 144.9 (3.6) | 0.67 (0.16) | 0.81 (0.12) | 67 (4.5) | 111-13763 | 8 |
| PHerc0846B |  | 9.362 | 113 | 57.4 (2.2) | 141.7 (2.4) | 0.61 (0.09) | 0.82 (0.18) | nan (5.9) | 1046-13657 | 8 |
| PHerc0841 |  | 9.366 | 113 | 53.9 (2.7) | 133.2 (3.3) | 0.50 (0.15) | 0.70 (0.11) | 67 (3.0) | 0-12905 | 8 |

### Zeros, saturation, trends

zeros: exact-0 voxels per million in the sampled blocks (iso: no other exact-0 voxel within 3 voxels); 255: voxels at 255 per million; radial: level change from the axis to r = 1 (r = distance / half the array width) +- se; z drift: level change over the allowed z range +- se; band: strongest z periodicity amplitude (period in level-0 voxels) and the median amplitude over all periods (floor); at z_step: amplitude at the metadata's pass spacing (period in level-0 voxels).

| scan | zeros | iso | 255 | radial air | radial papyrus | z drift air | z drift papyrus | z sd air / papyrus | band air / papyrus (period, floor) | at z_step (period) |
|---|---|---|---|---|---|---|---|---|---|---|
| PHerc0268 | 3435.0 | 1.8 | 209.0 | -11.5 (5.4) | +9.7 (5.3) | +27.6 | -3.2 | 12.65 / 5.19 | 9.14 / 4.33 (2053, 1.05) | nan (0) |
| PHerc0800 | 2603.7 | 2.8 | 206.8 | +3.2 (2.9) | +3.0 (3.5) | +17.3 | -5.2 | 9.41 / 6.80 | 8.43 / 10.62 (4903, 4.98) | nan (0) |
| PHerc1218 | 11013.6 | 4.1 | 156.5 | -2.4 (3.0) | -2.9 (4.5) | +15.7 | -10.4 | 13.39 / 3.47 | 8.23 / 2.99 (4690, 1.04) | nan (0) |
| PHerc1447 | 6656.1 | 3.8 | 237.1 | -3.8 (2.1) | +1.0 (3.0) | -11.4 | -10.9 | 11.24 / 4.37 | 8.74 / 7.37 (8064, 1.49) | nan (0) |
| PHerc0125 | 2419.8 | 10.0 | 906.2 | -6.5 (3.4) | -3.2 (2.6) | +9.6 | -9.6 | 7.40 / 2.84 | 5.19 / 2.17 (5490, 1.04) | 0.25 (994) |
| PHerc0191 | 1027.7 | 15.0 | 1889.2 | -9.6 (2.4) | +1.3 (3.8) | +0.4 | -1.2 | 16.81 / 3.14 | 8.39 / 2.38 (5776, 0.77) | 0.96 (994) |
| PHerc0211 | 7927.0 | 11.2 | 373.2 | -5.7 (2.2) | +6.2 (3.3) | +7.8 | -4.7 | 15.82 / 4.68 | 6.43 / 2.70 (5263, 1.44) | 0.84 (994) |
| PHerc0257 | 213.8 | 7.6 | 480.0 | -7.9 (2.6) | -1.3 (2.4) | +2.0 | +6.2 | 15.32 / 3.39 | 6.19 / 2.65 (5722, 0.91) | 1.00 (994) |
| PHerc0358 | 1053.3 | 17.1 | 325.6 | -15.5 (1.9) | -16.4 (4.5) | +5.4 | -10.9 | 14.71 / 4.71 | 8.85 / 6.61 (2448, 1.87) | nan (0) |
| PHerc0813 | 4253.4 | 10.4 | 1251.6 | -11.1 (3.3) | +6.7 (3.0) | -12.4 | +3.7 | 14.67 / 4.40 | 8.03 / 3.36 (4910, 1.79) | 1.26 (994) |
| PHerc0826 | 4858.9 | 21.4 | 336.1 | -10.5 (1.8) | -1.7 (3.7) | -9.4 | +7.1 | 10.09 / 4.92 | 6.76 / 5.53 (4414, 2.50) | 2.60 (994) |
| PHerc1203 | 2447.1 | 6.5 | 305.7 | -3.7 (3.4) | +8.7 (3.0) | -5.8 | -2.6 | 7.58 / 2.58 | 5.77 / 2.40 (2462, 0.64) | 1.17 (994) |
| PHerc1545 | 1210.2 | 22.2 | 491.0 | -8.2 (3.7) | -8.8 (2.0) | +29.3 | -0.9 | 8.89 / 3.67 | 7.50 / 2.64 (2429, 0.78) | 1.13 (994) |
| PHerc0500P2 | 0.0 | 0.0 | 134.2 | -7.8 (1.5) | +8.5 (5.3) | -11.9 | -10.8 | 3.80 / 2.57 | 4.87 / 8.44 (8711, 2.71) | 1.14 (1480) |
| PHerc0139 | 51.2 | 8.6 | 477.1 | -4.5 (1.7) | +2.4 (7.6) | +3.7 | +3.5 | 2.44 / 2.70 | 4.58 / 2.03 (36820, 0.73) | 0.21 (2131) |
| PHerc0814 | 136.5 | 27.4 | 1432.1 | -6.9 (2.3) | +7.9 (10.4) | +6.6 | -5.5 | 20.03 / 3.73 | 6.43 / 3.03 (32093, 0.95) | 0.68 (2131) |
| PHerc1299 | 94.4 | 22.9 | 119.0 | -5.5 (1.1) | +nan (nan) | -15.7 | +3.2 | 5.25 / 1.94 | 4.69 / 1.68 (23460, 0.48) | 0.34 (2131) |
| PHerc1667 | 105.4 | 9.8 | 304.3 | -12.6 (1.7) | +nan (nan) | +3.5 | +2.9 | 1.85 / 3.82 | 1.62 / 2.04 (4414, 0.60) | 0.29 (2131) |
| PHercMAN5 | 56.6 | 7.3 | 41889.8 | -6.6 (2.6) | +13.4 (4.5) | +2.5 | -9.2 | 5.32 / 5.12 | 12.34 / 3.65 (6936, 1.02) | 0.17 (2131) |
| PHercParis4 | 13.5 | 4.4 | 198.5 | +1.1 (1.9) | +10.3 (5.1) | -9.0 | -1.5 | 3.73 / 2.86 | 5.07 / 1.40 (9729, 0.57) | 0.27 (2131) |
| PHerc0009B | 990.4 | 25.6 | 1253.9 | -4.8 (3.8) | +7.2 (4.5) | +2.6 | -19.1 | 17.23 / 4.62 | 7.73 / 4.23 (9363, 1.48) | nan (0) |
| PHerc0841 | 160.8 | 33.8 | 374.7 | -1.7 (1.7) | -6.5 (2.2) | +4.7 | -4.1 | 1.72 / 2.88 | 1.52 / 1.98 (7528, 0.35) | 0.50 (2131) |
| PHerc0009B | 45988.5 | 6.6 | 295.0 | +2.2 (2.5) | +9.9 (4.6) | +16.1 | -3.3 | 5.58 / 4.60 | 11.71 / 10.94 (2743, 1.62) | nan (0) |
| PHerc0175A | 12694.7 | 4.2 | 449.6 | +4.9 (2.3) | +8.1 (3.3) | -6.7 | -0.1 | 5.35 / 4.49 | 13.48 / 8.96 (3069, 2.45) | nan (0) |
| PHerc0175B | 25927.7 | 2.9 | 196.4 | +3.4 (3.9) | +3.4 (2.9) | -12.7 | -12.2 | 13.16 / 5.76 | 13.90 / 8.21 (3624, 2.50) | nan (0) |
| PHerc0306B | 18356.7 | 8.1 | 275.0 | +3.0 (3.3) | -6.3 (5.9) | +6.9 | -16.5 | 11.58 / 8.03 | 12.07 / 8.97 (6373, 1.51) | nan (0) |
| PHerc0343 | 6425.9 | 4.3 | 138.8 | +1.4 (3.6) | +1.5 (3.5) | -12.0 | -6.8 | 17.69 / 6.52 | 13.12 / 5.33 (4235, 1.55) | nan (0) |
| PHerc0343P | 26568.0 | 12.8 | 218.4 | +5.9 (5.7) | +10.8 (8.8) | -18.3 | +7.3 | 7.46 / 8.99 | 11.11 / 12.31 (2187, 1.54) | nan (0) |
| PHerc0483A | 15698.3 | 3.6 | 256.8 | +2.4 (3.8) | +3.2 (2.2) | -20.8 | +4.1 | 11.26 / 2.71 | 10.27 / 7.02 (7619, 1.64) | nan (0) |
| PHerc0483B | 380.4 | 3.5 | 249.6 | +3.6 (4.5) | -3.9 (2.9) | -6.7 | -1.7 | 14.64 / 3.01 | 10.82 / 2.39 (4938, 0.95) | nan (0) |
| PHerc0490A | 15786.8 | 3.7 | 199.5 | +5.9 (3.8) | +21.8 (4.8) | -3.6 | +5.4 | 12.56 / 6.19 | 19.68 / 7.46 (5403, 1.65) | nan (0) |
| PHerc0490B | 15723.0 | 7.0 | 274.1 | +1.4 (3.2) | -6.9 (4.2) | +5.8 | -7.2 | 18.75 / 4.06 | 10.58 / 7.52 (4788, 1.29) | nan (0) |
| PHerc1451 | 17710.9 | 14.8 | 312.7 | +1.0 (1.7) | -3.3 (3.6) | -1.7 | -10.6 | 2.89 / 3.28 | 4.31 / 5.40 (8630, 1.66) | nan (0) |
| PHerc0139 | 2472.9 | 22.8 | 316.1 | +4.7 (1.8) | +3.2 (2.6) | +13.1 | -2.4 | 4.14 / 3.36 | 8.77 / 6.09 (4688, 2.54) | 1.54 (994) |
| PHerc0500P2 | 6437.1 | 36.4 | 357.0 | +0.3 (1.5) | -5.6 (9.6) | -2.0 | -4.4 | 2.27 / 4.66 | 2.48 / 5.90 (2728, 1.42) | 0.73 (994) |
| PHerc0814 | 1672.3 | 31.9 | 926.9 | -2.6 (3.1) | -7.4 (5.3) | +24.9 | -6.3 | 10.20 / 5.28 | 5.99 / 3.49 (6034, 0.81) | nan (0) |
| PHerc0846A | 7961.6 | 10.9 | 584.9 | -9.6 (6.5) | -1.4 (3.2) | +42.3 | -3.0 | 10.51 / 4.29 | 7.48 / 6.12 (6954, 2.78) | 2.67 (994) |
| PHerc0846B | 9496.5 | 9.8 | 344.8 | +0.0 (2.5) | -0.7 (2.1) | -26.0 | +9.9 | 12.12 / 5.08 | 13.01 / 4.79 (6500, 1.25) | nan (0) |
| PHerc0841 | 5719.0 | 28.4 | 424.1 | -3.8 (2.3) | -1.8 (2.6) | -7.2 | +0.5 | 8.66 / 2.66 | 7.32 / 2.51 (5972, 0.99) | nan (0) |

### Voxels at 255

In the sampled blocks: voxels at 255 per million, blocks with any (of the sampled), the largest 6-connected component (voxels), the largest inscribed radius (voxels), voxels in solid bodies (inscribed radius >= 3) per million, the 255-weighted mean r; and over the whole level-5 volume (32^3 means): voxels >= 250 per million and their mean r.

| scan | 255 | blocks | largest | radius | solid | r | level 5 >= 250 | r |
|---|---|---|---|---|---|---|---|---|
| PHerc0268 | 209 | 43 | 1102 | 2.00 | 0 | 0.48 | 1.7 | 0.59 |
| PHerc0800 | 207 | 45 | 2780 | 2.24 | 0 | 0.43 | 9.1 | 0.02 |
| PHerc1218 | 157 | 45 | 2368 | 2.24 | 0 | 0.26 | 2.7 | 0.57 |
| PHerc1447 | 237 | 44 | 2541 | 2.24 | 0 | 0.32 | 0.1 | 0.26 |
| PHerc0125 | 906 | 44 | 3866 | 2.00 | 0 | 0.33 | 8.2 | 0.59 |
| PHerc0191 | 1889 | 43 | 13259 | 2.83 | 0 | 0.30 | 5.9 | 0.20 |
| PHerc0211 | 373 | 45 | 3146 | 2.00 | 0 | 0.37 | 0.0 | nan |
| PHerc0257 | 480 | 42 | 1962 | 2.00 | 0 | 0.40 | 0.9 | 0.50 |
| PHerc0358 | 326 | 43 | 483 | 2.00 | 0 | 0.31 | 0.2 | 0.15 |
| PHerc0813 | 1252 | 42 | 14676 | 2.24 | 0 | 0.38 | 6.4 | 0.47 |
| PHerc0826 | 336 | 44 | 1077 | 2.00 | 0 | 0.37 | 0.0 | nan |
| PHerc1203 | 306 | 43 | 1721 | 2.00 | 0 | 0.51 | 3.3 | 0.38 |
| PHerc1545 | 491 | 44 | 979 | 2.00 | 0 | 0.48 | 0.0 | nan |
| PHerc0500P2 | 134 | 45 | 625 | 1.41 | 0 | 0.28 | 1.4 | 0.31 |
| PHerc0139 | 477 | 47 | 2300 | 1.41 | 0 | 0.39 | 34.4 | 0.46 |
| PHerc0814 | 1432 | 47 | 5259 | 2.24 | 0 | 0.29 | 94.0 | 0.45 |
| PHerc1299 | 119 | 46 | 912 | 1.41 | 0 | 0.34 | 2.4 | 0.29 |
| PHerc1667 | 304 | 46 | 707 | 1.41 | 0 | 0.39 | 2.6 | 0.38 |
| PHercMAN5 | 41890 | 44 | 1346795 | 51.95 | 37853 | 0.28 | 4006.8 | 0.28 |
| PHercParis4 | 199 | 48 | 2649 | 1.41 | 0 | 0.43 | 16.7 | 0.54 |
| PHerc0009B | 1254 | 44 | 11987 | 1.41 | 0 | 0.35 | 17.4 | 0.35 |
| PHerc0841 | 375 | 48 | 2103 | 1.41 | 0 | 0.41 | 14.9 | 0.40 |
| PHerc0009B | 295 | 42 | 2026 | 2.00 | 0 | 0.32 | 0.0 | nan |
| PHerc0175A | 450 | 41 | 3031 | 2.00 | 0 | 0.33 | 7.7 | 0.17 |
| PHerc0175B | 196 | 45 | 643 | 2.00 | 0 | 0.48 | 17.1 | 0.46 |
| PHerc0306B | 275 | 45 | 1929 | 2.00 | 0 | 0.47 | 1.7 | 0.52 |
| PHerc0343 | 139 | 44 | 1022 | 2.24 | 0 | 0.40 | 0.3 | 0.44 |
| PHerc0343P | 218 | 37 | 4393 | 2.24 | 0 | 0.23 | 0.0 | nan |
| PHerc0483A | 257 | 48 | 4848 | 2.24 | 0 | 0.41 | 0.0 | nan |
| PHerc0483B | 250 | 43 | 984 | 2.00 | 0 | 0.38 | 0.4 | 0.59 |
| PHerc0490A | 200 | 41 | 3034 | 2.24 | 0 | 0.48 | 4.4 | 0.41 |
| PHerc0490B | 274 | 47 | 3702 | 2.00 | 0 | 0.35 | 3.8 | 0.51 |
| PHerc1451 | 313 | 44 | 1235 | 2.00 | 0 | 0.28 | 0.2 | 0.44 |
| PHerc0139 | 316 | 46 | 1665 | 2.00 | 0 | 0.42 | 0.0 | nan |
| PHerc0500P2 | 357 | 33 | 1726 | 1.73 | 0 | 0.29 | 0.0 | nan |
| PHerc0814 | 927 | 45 | 1885 | 2.24 | 0 | 0.35 | 0.2 | 0.74 |
| PHerc0846A | 585 | 44 | 1390 | 2.00 | 0 | 0.40 | 0.5 | 0.59 |
| PHerc0846B | 345 | 44 | 1969 | 2.00 | 0 | 0.41 | 3.7 | 0.62 |
| PHerc0841 | 424 | 46 | 1574 | 2.00 | 0 | 0.37 | 0.0 | nan |

### Ranges for augmentation

Over all 39 scans:

| measure | unit | scans | min | 10 % | median (sd) | 90 % | max |
|---|---|---|---|---|---|---|---|
| air level | u8 | 39 | 41.89 | 46.16 | 54.91 (2.27) | 57.39 | 58.16 |
| papyrus level | u8 | 39 | 124.1 | 130.5 | 138 (6.2) | 144.9 | 177.3 |
| papyrus - air | u8 | 39 | 75.55 | 78.95 | 83.2 (4.08) | 92.69 | 131.2 |
| T_void | u8 | 29 | 58 | 59 | 69 (2.97) | 72 | 74 |
| T_void spread over blocks | u8 | 39 | 1.48 | 2.97 | 4.45 (2.19) | 8.9 | 11.86 |
| noise sigma | u8 | 39 | 0.351 | 0.445 | 0.547 (0.0919) | 0.671 | 1.021 |
| edge blur sigma | voxels | 39 | 0.578 | 0.709 | 0.823 (0.144) | 0.991 | 1.332 |
| exact-0 voxels, no other exact-0 within 3 voxels | per 1e6 voxels | 39 | 0 | 3.468 | 9.759 (8.45) | 27.39 | 36.38 |
| exact-0 voxels, any | per 1e6 voxels | 39 | 0 | 94.38 | 3435 (4.89e+03) | 1.771e+04 | 4.599e+04 |
| voxels = 255 | per 1e6 voxels | 39 | 119 | 196.4 | 316.1 (162) | 1252 | 4.189e+04 |
| level-5 voxels >= 250 (solid bodies >= 32 voxels across) | per 1e6 voxels | 39 | 0 | 0 | 1.707 (2.53) | 17.09 | 4007 |
| voxels = 255 in solid bodies (inscribed radius >= 3) | per 1e6 voxels | 39 | 0 | 0 | 0 (0) | 0 | 3.785e+04 |
| radial change of air, axis to r = 1 | u8 | 39 | -15.46 | -10.52 | -3.699 (7.08) | 3.602 | 5.899 |
| radial change of papyrus, axis to r = 1 | u8 | 37 | -16.41 | -6.455 | 1.507 (8.03) | 9.887 | 21.81 |
| z drift of air over the scan | u8 | 39 | -25.98 | -12.72 | 1.962 (13.6) | 17.33 | 42.26 |
| z drift of papyrus over the scan | u8 | 39 | -19.11 | -10.87 | -3.181 (8.97) | 5.419 | 9.882 |
| z sd of air about the trend | u8 | 39 | 1.717 | 2.892 | 10.2 (6.69) | 16.81 | 20.03 |
| z sd of papyrus about the trend | u8 | 39 | 1.938 | 2.696 | 4.292 (1.38) | 6.192 | 8.989 |
| z band amplitude, air (strongest period) | u8 | 39 | 1.525 | 4.577 | 8.034 (3.77) | 13.01 | 19.68 |
| z band amplitude, papyrus (strongest period) | u8 | 39 | 1.404 | 2.037 | 4.33 (2.88) | 8.959 | 12.31 |
| z band amplitude / floor, papyrus | ratio | 39 | 1.882 | 2.205 | 3.367 (1.17) | 5.583 | 8.005 |
| z band amplitude at the z_step period, papyrus | u8 | 19 | 0.168 | 0.253 | 0.84 (0.618) | 1.543 | 2.666 |
| z band amplitude at the z_step period / floor, papyrus | ratio | 19 | 0.1642 | 0.2832 | 0.7038 (0.422) | 1.397 | 1.824 |

Over the 13 evaluation scrolls:

| measure | unit | scans | min | 10 % | median (sd) | 90 % | max |
|---|---|---|---|---|---|---|---|
| air level | u8 | 13 | 54.07 | 54.3 | 56.44 (1.26) | 57.78 | 58.16 |
| papyrus level | u8 | 13 | 131.9 | 132.8 | 138 (2.85) | 142.6 | 144.3 |
| papyrus - air | u8 | 13 | 77.07 | 78.54 | 81.9 (2.79) | 86.01 | 87.4 |
| T_void | u8 | 9 | 67 | 67 | 69 (1.48) | 70 | 72 |
| T_void spread over blocks | u8 | 13 | 1.48 | 2.97 | 2.97 (2.19) | 4.45 | 10.38 |
| noise sigma | u8 | 13 | 0.396 | 0.445 | 0.551 (0.0845) | 0.609 | 0.631 |
| edge blur sigma | voxels | 13 | 0.726 | 0.734 | 0.805 (0.0949) | 1.041 | 1.332 |
| exact-0 voxels, no other exact-0 within 3 voxels | per 1e6 voxels | 13 | 1.814 | 2.841 | 9.961 (8.74) | 21.41 | 22.23 |
| exact-0 voxels, any | per 1e6 voxels | 13 | 213.8 | 1028 | 2604 (2.34e+03) | 7927 | 1.101e+04 |
| voxels = 255 | per 1e6 voxels | 13 | 156.5 | 206.8 | 336.1 (192) | 1252 | 1889 |
| level-5 voxels >= 250 (solid bodies >= 32 voxels across) | per 1e6 voxels | 13 | 0 | 0 | 1.686 (2.5) | 8.167 | 9.112 |
| voxels = 255 in solid bodies (inscribed radius >= 3) | per 1e6 voxels | 13 | 0 | 0 | 0 (0) | 0 | 0 |
| radial change of air, axis to r = 1 | u8 | 13 | -15.46 | -11.5 | -7.857 (4.77) | -2.362 | 3.196 |
| radial change of papyrus, axis to r = 1 | u8 | 13 | -16.41 | -8.75 | 1.046 (6.23) | 8.665 | 9.669 |
| z drift of air over the scan | u8 | 13 | -12.35 | -11.42 | 5.396 (16.7) | 27.57 | 29.26 |
| z drift of papyrus over the scan | u8 | 13 | -10.89 | -10.87 | -3.181 (9.47) | 6.22 | 7.149 |
| z sd of air about the trend | u8 | 13 | 7.396 | 7.58 | 12.65 (3.97) | 15.82 | 16.81 |
| z sd of papyrus about the trend | u8 | 13 | 2.583 | 2.844 | 4.368 (1.22) | 5.191 | 6.805 |
| z band amplitude, air (strongest period) | u8 | 13 | 5.194 | 5.772 | 8.034 (1.21) | 8.85 | 9.145 |
| z band amplitude, papyrus (strongest period) | u8 | 13 | 2.165 | 2.379 | 2.993 (0.91) | 7.367 | 10.62 |
| z band amplitude / floor, papyrus | ratio | 13 | 1.882 | 1.882 | 2.924 (1.17) | 4.136 | 4.948 |
| z band amplitude at the z_step period, papyrus | u8 | 8 | 0.253 | 0.84 | 1.128 (0.254) | 1.257 | 2.603 |
| z band amplitude at the z_step period / floor, papyrus | ratio | 8 | 0.2423 | 0.585 | 1.107 (0.598) | 1.448 | 1.824 |

### Export windows and the re-window onto -0.03..0.145

`window` is from each volume's metadata.json; u16 check: the u16 window recomputed from dataset_used_min/max against the recorded one (n/a where the metadata has no dataset range). lut[air] / lut[papyrus]: the re-window of the scan's own measured levels; `target` is the median of the 13 evaluation scans (the data's view); `data gain` is (target papyrus - target air) / (papyrus - air).

| scan | um | keV | window | u16 window | recomputed | slope | lut[air] | lut[papyrus] | data gain | air - target | papyrus - target |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PHerc0268 | 8.64 | 116 | -0.03..0.145 | 811..43104 | 811..43104 | 1.000 | 57 | 144 | 0.93 | +1 | +6 |
| PHerc0800 | 8.64 | 116 | -0.03..0.145 | 7865..50930 | n/a | 1.000 | 54 | 133 | 1.04 | -2 | -5 |
| PHerc1218 | 8.64 | 116 | -0.03..0.145 | 1715..45628 | n/a | 1.000 | 57 | 139 | 0.99 | +1 | +1 |
| PHerc1447 | 8.64 | 116 | -0.03..0.145 | 2438..50241 | n/a | 1.000 | 55 | 132 | 1.06 | -1 | -6 |
| PHerc0125 | 9.362 | 113 | -0.03..0.145 | 0..65535 | 0..65535 | 1.000 | 56 | 138 | 1.00 | +0 | +0 |
| PHerc0191 | 9.362 | 113 | -0.03..0.145 | 0..65535 | 0..65535 | 1.000 | 56 | 136 | 1.02 | +0 | -2 |
| PHerc0211 | 9.362 | 113 | -0.03..0.145 | 0..65535 | 0..65535 | 1.000 | 56 | 140 | 0.97 | +0 | +2 |
| PHerc0257 | 9.362 | 113 | -0.03..0.145 | 0..65535 | 0..65535 | 1.000 | 57 | 138 | 1.01 | +1 | +0 |
| PHerc0358 | 9.362 | 113 | -0.03..0.145 | 0..65535 | 0..65535 | 1.000 | 56 | 142 | 0.95 | +0 | +4 |
| PHerc0813 | 9.362 | 113 | -0.03..0.145 | 0..65535 | 0..65535 | 1.000 | 56 | 138 | 1.00 | +0 | +0 |
| PHerc0826 | 9.362 | 113 | -0.03..0.145 | 0..65535 | 0..65535 | 1.000 | 54 | 136 | 0.99 | -2 | -2 |
| PHerc1203 | 9.362 | 113 | -0.03..0.145 | 0..65535 | 0..65535 | 1.000 | 58 | 139 | 1.01 | +2 | +1 |
| PHerc1545 | 9.362 | 113 | -0.03..0.145 | 0..65535 | 0..65535 | 1.000 | 58 | 143 | 0.96 | +2 | +5 |
| PHerc0500P2 | 2.215 | 111 | -0.03..0.145 | -8171..62026 | n/a | 1.000 | 54 | 129 | 1.08 | -2 | -9 |
| PHerc0139 | 2.399 | 78 | -0.03..0.21 | 5276..40949 | 5276..40949 | 1.371 | 58 | 174 | 0.96 | +2 | +36 |
| PHerc0814 | 2.399 | 78 | -0.03..0.22 | 5359..36873 | 5359..36873 | 1.429 | 66 | 203 | 0.85 | +10 | +65 |
| PHerc1299 | 2.399 | 78 | -0.03..0.19 | 8355..48663 | 8355..48663 | 1.257 | 59 | 163 | 0.98 | +3 | +25 |
| PHerc1667 | 2.399 | 78 | -0.03..0.21 | 7396..45012 | 7396..45012 | 1.371 | 60 | 233 | 0.65 | +4 | +95 |
| PHercMAN5 | 2.399 | 78 | -0.03..0.21 | 5044..20256 | 5044..20256 | 1.371 | 63 | 243 | 0.62 | +7 | +105 |
| PHercParis4 | 2.4 | 78 | -0.04..0.22 | 2725..47214 | 2725..47214 | 1.486 | 52 | 170 | 1.03 | -4 | +32 |
| PHerc0009B | 2.401 | 77 | -0.03..0.145 | 4896..42196 | 4896..42196 | 1.000 | 53 | 173 | 0.68 | -3 | +35 |
| PHerc0841 | 2.403 | 77 | -0.03..0.19 | 4811..48454 | 4811..48454 | 1.257 | 53 | 158 | 0.96 | -3 | +20 |
| PHerc0009B | 8.64 | 116 | -0.03..0.145 | 3807..54689 | n/a | 1.000 | 54 | 138 | 0.97 | -2 | +0 |
| PHerc0175A | 8.64 | 116 | -0.03..0.145 | 3053..44680 | n/a | 1.000 | 55 | 134 | 1.03 | -1 | -4 |
| PHerc0175B | 8.64 | 116 | -0.03..0.145 | 5914..45196 | n/a | 1.000 | 55 | 136 | 1.01 | -1 | -2 |
| PHerc0306B | 8.64 | 116 | -0.03..0.145 | 2713..46615 | n/a | 1.000 | 55 | 142 | 0.94 | -1 | +4 |
| PHerc0343 | 8.64 | 116 | -0.03..0.145 | 2609..50664 | n/a | 1.000 | 56 | 137 | 1.00 | +0 | -1 |
| PHerc0343P | 8.64 | 116 | -0.03..0.145 | 4208..61218 | n/a | 1.000 | 56 | 139 | 0.98 | +0 | +1 |
| PHerc0483A | 8.64 | 116 | -0.03..0.145 | 3180..48230 | n/a | 1.000 | 55 | 132 | 1.06 | -1 | -6 |
| PHerc0483B | 8.64 | 116 | -0.03..0.145 | 3239..45826 | n/a | 1.000 | 55 | 135 | 1.02 | -1 | -3 |
| PHerc0490A | 8.64 | 116 | -0.03..0.145 | 3979..42134 | n/a | 1.000 | 56 | 137 | 1.01 | +0 | -1 |
| PHerc0490B | 8.64 | 116 | -0.03..0.145 | 3084..43662 | n/a | 1.000 | 57 | 142 | 0.96 | +1 | +4 |
| PHerc1451 | 8.64 | 116 | -0.03..0.145 | 2253..41612 | n/a | 1.000 | 54 | 141 | 0.94 | -2 | +3 |
| PHerc0139 | 9.362 | 113 | -0.03..0.145 | 0..65535 | 0..65535 | 1.000 | 54 | 137 | 0.98 | -2 | -1 |
| PHerc0500P2 | 9.362 | 113 | -0.03..0.145 | 0..65535 | 0..65535 | 1.000 | 52 | 134 | 0.99 | -4 | -4 |
| PHerc0814 | 9.362 | 113 | -0.03..0.145 | 0..65535 | 0..65535 | 1.000 | 58 | 151 | 0.88 | +2 | +13 |
| PHerc0846A | 9.362 | 113 | -0.03..0.145 | 0..65535 | 0..65535 | 1.000 | 57 | 145 | 0.93 | +1 | +7 |
| PHerc0846B | 9.362 | 113 | -0.03..0.145 | 0..65535 | 0..65535 | 1.000 | 57 | 142 | 0.97 | +1 | +4 |
| PHerc0841 | 9.366 | 113 | -0.03..0.145 | 0..65535 | 0..65535 | 1.000 | 54 | 133 | 1.03 | -2 | -5 |

### Target recipe and jitter

target um 8.64 (recipe): air 56.9 papyrus 139.1 noise 0.49 blur 1.04

target um 9.362 (recipe): air 56.4 papyrus 138.0 noise 0.56 blur 0.75

target um 0 (all 13): air 56.4 papyrus 138.0 noise 0.55 blur 0.81

jitter (min..max over the 13 evaluation scans): air 54.1..58.2 papyrus 131.9..144.3 noise 0.40..0.63 blur 0.73..1.33

### Mapping every scan onto the 9.362 um recipe (extra blur / noise sigma in target voxels)

| scan | um | keV | lut[air] | lut[papyrus] | extra blur | extra noise |
|---|---|---|---|---|---|---|
| PHerc0268 | 8.64 | 116 | 57 | 144 | 0.00 | 0.00 |
| PHerc0800 | 8.64 | 116 | 54 | 133 | 0.00 | 0.00 |
| PHerc1218 | 8.64 | 116 | 57 | 139 | 0.00 | 0.00 |
| PHerc1447 | 8.64 | 116 | 55 | 132 | 0.00 | 0.00 |
| PHerc0125 | 9.362 | 113 | 56 | 138 | 0.00 | 0.00 |
| PHerc0191 | 9.362 | 113 | 56 | 136 | 0.00 | 0.00 |
| PHerc0211 | 9.362 | 113 | 56 | 140 | 0.00 | 0.00 |
| PHerc0257 | 9.362 | 113 | 57 | 138 | 0.00 | 0.00 |
| PHerc0358 | 9.362 | 113 | 56 | 142 | 0.00 | 0.00 |
| PHerc0813 | 9.362 | 113 | 56 | 138 | 0.00 | 0.00 |
| PHerc0826 | 9.362 | 113 | 54 | 136 | 0.00 | 0.00 |
| PHerc1203 | 9.362 | 113 | 58 | 139 | 0.00 | 0.00 |
| PHerc1545 | 9.362 | 113 | 58 | 143 | 0.00 | 0.00 |
| PHerc0500P2 | 2.215 | 111 | 54 | 129 | 0.00 | 0.32 |
| PHerc0139 | 2.399 | 78 | 58 | 174 | 0.13 | 0.00 |
| PHerc0814 | 2.399 | 78 | 66 | 203 | 0.00 | 0.00 |
| PHerc1299 | 2.399 | 78 | 59 | 163 | 0.00 | 0.00 |
| PHerc1667 | 2.399 | 78 | 60 | 233 | 0.46 | 0.00 |
| PHercMAN5 | 2.399 | 78 | 63 | 243 | 0.00 | 0.00 |
| PHercParis4 | 2.4 | 78 | 52 | 170 | 0.00 | 0.00 |
| PHerc0009B | 2.401 | 77 | 53 | 173 | 0.00 | 0.00 |
| PHerc0841 | 2.403 | 77 | 53 | 158 | 0.06 | 0.00 |
| PHerc0009B | 8.64 | 116 | 54 | 138 | 0.00 | 0.00 |
| PHerc0175A | 8.64 | 116 | 55 | 134 | 0.00 | 0.00 |
| PHerc0175B | 8.64 | 116 | 55 | 136 | 0.00 | 0.00 |
| PHerc0306B | 8.64 | 116 | 55 | 142 | 0.00 | 0.00 |
| PHerc0343 | 8.64 | 116 | 56 | 137 | 0.00 | 0.00 |
| PHerc0343P | 8.64 | 116 | 56 | 139 | 0.00 | 0.00 |
| PHerc0483A | 8.64 | 116 | 55 | 132 | 0.00 | 0.00 |
| PHerc0483B | 8.64 | 116 | 55 | 135 | 0.00 | 0.00 |
| PHerc0490A | 8.64 | 116 | 56 | 137 | 0.00 | 0.00 |
| PHerc0490B | 8.64 | 116 | 57 | 142 | 0.00 | 0.00 |
| PHerc1451 | 8.64 | 116 | 54 | 141 | 0.00 | 0.00 |
| PHerc0139 | 9.362 | 113 | 54 | 137 | 0.00 | 0.00 |
| PHerc0500P2 | 9.362 | 113 | 52 | 134 | 0.00 | 0.00 |
| PHerc0814 | 9.362 | 113 | 58 | 151 | 0.00 | 0.00 |
| PHerc0846A | 9.362 | 113 | 57 | 145 | 0.00 | 0.00 |
| PHerc0846B | 9.362 | 113 | 57 | 142 | 0.00 | 0.00 |
| PHerc0841 | 9.366 | 113 | 54 | 133 | 0.00 | 0.00 |

## Comparison with ufsm2 `scanmodel/table.tsv` (lossless published chunks, 32-40 blocks)

Prior value / ultra value (levels, noise and blur only; the measurements of this version are identical to the earlier ones for these four).

Prior value / ultra value.

| scan | um | air prior / ultra | papyrus prior / ultra | noise prior (whole block; air only) / ultra (flat cells) | blur prior (w10-90/2.563; fitted pre-unsharp s) / ultra |
|---|---|---|---|---|---|
| 0009B | 9.60 | 51.6 / 52.6 | 177.3 / 172.6 | 5.407; 1.208 / 1.02 | 0.99; 1.03 / 0.99 |
| 0814 | 9.60 | 44.7 / 46.5 | 145.9 / 142.1 | 4.883; 1.292 / 0.77 | 0.86; 0.8 / 0.88 |
| 1667 | 9.60 | 43.7 / 44.0 | 141.1 / 170.3 | 2.497; 1.114 / 0.46 | 0.71; 0.7 / 0.58 |
| Paris4 | 9.60 | 45.1 / 45.1 | 124.9 / 124.1 | 3.433; 1.131 / 0.66 | 0.74; 0.74 / 0.75 |
| 0814 | 9.36 | 55.1 / 58.0 | 148.7 / 150.7 | 1.665; 0.634 / 0.58 | 0.69; 1.4 / 0.72 |
| 0125 | 9.36 | 56.6 / 56.1 | 140.2 / 138.0 | 1.133; 0.551 / 0.58 | 0.92; 1.75 / 0.93 |
| 0191 | 9.36 | 55.8 / 56.4 | 139.0 / 136.1 | 1.181; 0.585 / 0.51 | 0.77; 1.49 / 0.75 |
| 0211 | 9.36 | 56.5 / 56.1 | 143.7 / 139.9 | 1.315; 0.608 / 0.56 | 0.77; 1.49 / 0.74 |
| 0257 | 9.36 | 54.4 / 57.4 | 140.9 / 137.8 | 1.281; 0.616 / 0.63 | 0.89; 1.64 / 0.83 |
| 1203 | 9.36 | 57.4 / 58.2 | 141.9 / 138.8 | 1.231; 0.584 / 0.56 | 0.85; 1.59 / 0.82 |
| 1545 | 9.36 | 54.9 / 57.8 | 146.7 / 142.6 | 1.644; 0.79 / 0.61 | 0.79; 1.51 / 0.75 |
| 0139 | 9.36 | 52.8 / 54.0 | 164.3 / 137.3 | 1.085; 0.583 / 0.42 | 1.64; 2.17 / 0.65 |
| 0306B | 8.64 | 56.7 / 54.9 | 145.9 / 142.1 | 1.269; 0.797 / 0.55 | 0.94; 1.75 / 0.90 |
| 0343 | 8.64 | 53.9 / 56.0 | 142.1 / 137.3 | 1.17; 0.849 / 0.55 | 0.96; 1.75 / 0.92 |
| 0343P | 8.64 | 57.4 / 55.6 | 154.2 / 138.8 | 1.118; 0.869 / 0.43 | 0.89; 1.64 / 0.78 |
| 0483A | 8.64 | 51.8 / 55.1 | 135.1 / 131.9 | 1.181; 0.826 / 0.54 | 1.05; 1.88 / 0.93 |
| 0175A | 8.64 | 52.9 / 54.6 | 133.4 / 133.8 | 1.173; 0.851 / 0.48 | 0.88; 1.63 / 0.89 |

- **Air** agrees within 1-3 grey levels (the prior is a mean of voxels >= 5 from the surface; ultra the median of a radius-4 cube erosion).
- **Papyrus** is 3-5 lower in ultra for most scans (prior: ESF plateau at 3.5-5.5 voxels inside; ultra: median of the radius-3 erosion), the same sign
  for all of them. Large differences: 0343P (154.2 vs 138.8), 0139 9.36 (164.3 vs 137.3), 1667 (141.1 vs 170.3). PHerc0343P blocks
  are bimodal: the z-end blocks have air 62-67 / papyrus 150-158, the middle blocks air 50-58 / papyrus 124-144 (per-block output of an earlier run); ufsm2's 154
  suggests its blocks mostly fell in the first group, while ultra's z-stratified 48 blocks are dominated by the second (spreads 4.7 and 9.2). Not checked further. PHerc1667 and PHercMAN5 at level 2 have thin sparse sheets
  (pitch ~245 um) and a bimodal papyrus histogram (1667 sd 65).
- **Noise**: the prior "white" column (1.1-1.7 at 9.36 um) is the whole-block robust sd, which still contains curved-edge and fibre texture; its
  air-only column (0.55-0.87) is the comparable one and matches ultra's flat-cell value (0.40-0.63) within 0.1 for the nine 9.362 um scans
  (0125 0.551 vs 0.58, 0191 0.585 vs 0.51, 0211 0.608 vs 0.56, 0257 0.616 vs 0.63, 1203 0.584 vs 0.56, 1545 0.79 vs 0.61). The 2.4 um scans: 0814 1.292 vs 0.77, 1667 1.114 vs 0.46,
  Paris4 1.131 vs 0.66, 0009B 1.208 vs 1.02 (ultra is lower; possible causes are the q = 2 store and the papyrus cells in ultra's flat mask, not separated).
- **Blur**: 0125 0.92 vs 0.93, 0191 0.77/0.75, 0211 0.77/0.74, 0257 0.89/0.83, 1203 0.85/0.82, 1545 0.79/0.75, 0306B 0.94/0.90, 0343 0.96/0.92, 0483A 1.05/0.93,
  0175A 0.88/0.89, 0814 (9.6) 0.86/0.88, Paris4 0.74/0.75, 0009B 0.99/0.99: within 0-12 %, ultra slightly lower (the EDT quantisation bias of the same
  sign). Outliers: 0139 9.36 (1.64 vs 0.65), a scan with strong overshoot that ufsm2 flagged (`overshoot` 0.125), and 1667 (0.71 vs 0.58).
  ufsm2's separate "blur_s" (1.4-2.4) is the pre-unsharp Gaussian of its fitted unsharp model, not measured here.

## The local volumes are lossy

Every local volume is volcomp (L0 q = 8, L1 q = 4, L2 q = 2, L3-L5 q = 1), the evaluation inputs are lossless. ultra measures on the lossy store, so
the numbers are for the lossy data. The comparison above is the only check: against ufsm2's lossless measurements, air-region noise agrees within
about 0.1 grey levels and edge width within about 10 % for the 9.362 um scrolls at q = 8, which bounds the effect on those two quantities to roughly
that size; it cannot separate codec from method. No lossless data was read (no network access in this task). `ultra norm --in` accepts the https
URL of a published zarr v2 volume (the same guard applies), which re-measures any scan losslessly; this has not been run. Exact zeros and 255s in particular
may differ between the lossy and lossless stores.

## Equalisation (`ultra eq`, `src/equal.c`, 2026-12-02)

One transform per scan, applied once at ingest and, with the same five constants, to the crop at inference (`eq_apply`):

```
out = g * U(B(v)) + o        B: Gaussian blur, sigma sb        U(x) = x + c (x - Gaussian(su) x)
```

B and U have unit gain at zero frequency. `g`, `o` are the level map: the scan's wide-air and thick-papyrus plateaus onto the medians of the 13 evaluation
scans. `sb`, `c`, `su` bring the scan's edge response (its modulation transfer function, MTF) onto that of **the bluntest evaluation scan, PHerc0268**: every
other scan is blurred down to it and nothing is amplified anywhere. 0 stays 0 and a real voxel never becomes 0; unknown voxels (the mask, and everything
outside the box handed in) are left out of each kernel and the kernel is renormalised. The transform reads `eq_radius` voxels of context (up to 12 for the
constants below); a crop's outermost voxels are therefore computed from less context than at ingest (the only place where ingest and inference differ; with
the 0.75-stride tent blending of inference those voxels carry the least weight). Nothing else is needed at inference: the crop and the scan's constants; no
position inside the scan.

The transform is ours only. Upstream teachers were trained on the published look and must be given it, and the transform rounds to 8 bit, so it is not
invertible: **ingest keeps the raw store** (or stores both).

```
ultra eq --measure --in ZARR_GROUP --name SCAN [--level L] [--blocks 480] --out DIR/SCAN.eq.json
ultra eq --table DIR [--fmax 0.5] [--target SCAN] --out eq.json     (--target: one scan's response as the target instead of the median)
ultra eq --apply --in ARRAY --eq eq.json --scan SCAN --out ARRAY [--threads N]
ultra eq --bench N
```

The constants below are `ultra eq --table DIR --fmax 0.2 --target PHerc0268`.

### Why these two things and nothing else (measured, 2026-12-01 / 02, agent equal)

- **Scans of one recipe differ in edge response, not only in level.** All 13 evaluation volumes record Paganin 1000 and unsharp 4 / 1.2 px, yet their
  transfer at 0.15 / 0.20 cycles per voxel spans 0.58-0.98 / 0.29-0.65 (PHerc0268, 0800, 1218 and 1447, the 8.64 um ones, are the blunt ones). The halo
  follows: air in a 6-voxel gap reads 53 in PHerc0268 and 36-40 in most 9.362 um scans. The labelled fragments are sharper than every evaluation scroll
  (PHerc0343P 8.64 um: 1.16 / 0.82). The ink band lies in exactly this edge zone.
- **A gain cannot match two scans; a filter can.** On the three registered fine / coarse pairs the phase-coherent transfer between the scans runs from
  1.0 at the lowest frequency to 1.4-1.5 at 0.13 cycles per voxel; the best single gain leaves the voxel correlation where no gain at all leaves it (0.917 on
  PHerc0343P), the pair-fitted member of the family above takes it to 0.953 (0.938 -> 0.966 on PHerc0009B, 0.905 -> 0.930 on PHerc0500P2). The value-to-value
  relation is linear between air and papyrus: no look-up table is needed.
- **Nothing is corrected within a scan.** 80-90 % of the variance of the regional papyrus level is seen identically by two independent scans of one
  object: it is the object. The scan's own part is about 2 grey levels with a 1-2 mm correlation length. Position (radius, z) explains under 15 % of the
  papyrus-level variance in 28 of 30 scans. Twenty flattening candidates (local mean at 24-520 voxels, local two-level at 96-288 voxels, air subtraction) leave
  the ink excess over the shifted-label control unchanged on PHerc0343P (+0.021..+0.025 against +0.025 raw) and at best unchanged on PHerc0500P2 (windows of
  24-40 voxels destroy it), and none brings the control to 0.5. Level estimators on a crop would also inject packing density (histogram quantiles move by
  20-90 grey per unit of fill).
- **The thickness law is the point-spread function.** Papyrus reads its plateau once a sheet is 6 voxels thick, and 103-108 / 117-136 / 130-154 at 2 / 3 / 4
  voxels; a narrow air gap reads bright. Levels are therefore measured where the law is flat (below), and equalising the transfer equalises the law.

### What is measured (`--measure`; non-reserved z only, through `norm_read`)

480 blocks of 64^3 (z stratified over the allowed range, y and x uniform, centre inside the level-5 footprint, no mask in the block), read on 8 threads;
the class threshold is Otsu's on their pooled histogram.

- **Edge profile.** Along each axis, every crossing of the threshold between an air run and a papyrus run of at least 10 voxels each whose gradient lies
  within 18 degrees of the axis (the profile is then at most 5.4 % wider than along the normal; distances are multiplied by the cosine). Each profile is aligned
  at its own crossing and averaged in 0.25-voxel bins from -10 to 10 voxels (90-450 thousand edges per scan). The 10-voxel runs keep the next sheet's halo
  out of the profile.
- **MTF.** The profile normalised by its plateaus (6-8 voxels from the edge), differentiated, tapered to zero between 6 and 8.5 voxels, Fourier
  transformed at 0.025 .. 0.5 cycles per voxel, divided by its value at 0 and by the known low-passes of the binning and the difference. On synthetic sheets
  of known blur (sigma 0.8 and 1.3) it returns the Gaussian within 5 % wherever the transfer is above 0.1 (`test_eq_esf`). The same on each half of the blocks
  gives the repeatability (half the log ratio of the halves).
- **Level plateaus.** Mean of the ridge voxels (local maxima of the distance to the other class) of air at least 6 voxels from papyrus (`air_wide`) and of
  papyrus 4-6 voxels from air (`papyrus_thick`): where the thickness law is flat, so the levels do not depend on sharpness or packing.

Checked against ground truth on the registered pairs: the ratio of two scans' edge-profile MTFs follows their cross-spectral transfer within about 7 %
between 0.05 and 0.2 cycles per voxel. It cannot see scales beyond the profile (below 0.05), where recipes with another unsharp radius differ. The blind
measurement is therefore valid between scans of one recipe; between recipes (2.2-2.4 um scans pooled onto the evaluation grid) the constants must come from a
registered pair (below).

### How the constants follow (`--table`)

Target levels: the medians of the two plateaus over the evaluation scans present. Target response: with `--target SCAN` that scan's MTF, otherwise the
per-frequency median over the evaluation scans. Per scan, `sb`, `c`, `su` minimise the squared log error between the transform's response (of the sampled
kernels as applied, not of the continuous Gaussians) and target / scan, weighted by the transferred power min(target, scan)^2 and restricted to frequencies
up to `--fmax`. Of {nothing, blur, blur + unsharp} the simplest within the measurement's own repeatability of the best is taken, and no frequency is
amplified by more than the largest ratio measured in the band. Then `g = (P_t - A_t) / (P - A)`, `o = A_t - g A`. There is no hand-set number in the fit; the
grids (sb 0-2 by 0.05, c 0-4 by 0.1, su 0.6-3 by 0.2) only bound the search.

`--fmax` is a property of the data measured, not of the method: 0.5 for lossless data. The local volcomp stores (q 8 at level 0) are faithful only up to
0.2 cycles per voxel (below), and every number on this page was made with `--fmax 0.2` from those stores. **The constants are provisional until re-measured
on lossless data at ingest.** Where lossless data exists (PHerc0343P against one block of PHerc0268, same blocks) the blur that takes the first to the second
is 0.95 on lossless and 1.00 on the store: with this target the codec moves the constants by about 5 %.

target (levels: median of 13 evaluation scans; response: PHerc0268): wide air 55.81, thick papyrus 139.56; MTF at 0.05 0.10 0.15 0.20 0.25 0.30: 1.014 0.889 0.581 0.287 0.097 0.040; used up to f = 0.200

| scan | eval | um | wide air | thick papyrus | MTF 0.10 | 0.15 | 0.20 | repeatability | g | o | sb | c | su | log error before | after | largest gain |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PHerc0009B__20250521125136-8.640um |  | 8.640 | 52.52 | 141.21 | 1.127 | 0.928 | 0.553 | 0.010 | 0.9443 | +6.21 | 1.00 | 0.0 | 0.0 | 0.248 | 0.032 | 0.99 |
| PHerc0125__20250821151825-9.362um | yes | 9.362 | 55.75 | 139.22 | 1.097 | 0.923 | 0.556 | 0.013 | 1.0034 | -0.12 | 1.00 | 0.0 | 0.0 | 0.237 | 0.021 | 0.99 |
| PHerc0139__20250728140407-9.362um |  | 9.362 | 52.88 | 141.06 | 1.091 | 0.965 | 0.610 | 0.007 | 0.9497 | +5.60 | 1.05 | 0.1 | 0.6 | 0.254 | 0.024 | 0.99 |
| PHerc0175A__20250521115057-8.640um |  | 8.640 | 52.60 | 134.38 | 1.026 | 0.819 | 0.482 | 0.009 | 1.0240 | +1.95 | 0.85 | 0.0 | 0.0 | 0.174 | 0.012 | 0.99 |
| PHerc0175B__20250521125822-8.640um |  | 8.640 | 54.87 | 138.63 | 0.961 | 0.701 | 0.375 | 0.004 | 0.9999 | +0.95 | 0.65 | 0.1 | 0.6 | 0.094 | 0.008 | 1.00 |
| PHerc0191__20250821151635-9.362um | yes | 9.362 | 55.09 | 135.24 | 1.106 | 0.942 | 0.596 | 0.004 | 1.0448 | -1.74 | 1.05 | 0.2 | 0.6 | 0.250 | 0.017 | 0.99 |
| PHerc0211__20250821151803-9.362um | yes | 9.362 | 58.15 | 140.96 | 1.119 | 0.977 | 0.630 | 0.013 | 1.0114 | -3.00 | 1.05 | 0.0 | 0.0 | 0.267 | 0.018 | 0.99 |
| PHerc0257__20250821151750-9.362um | yes | 9.362 | 55.81 | 138.62 | 1.130 | 0.975 | 0.603 | 0.005 | 1.0114 | -0.63 | 1.05 | 0.0 | 0.0 | 0.267 | 0.024 | 0.99 |
| PHerc0268__20251110183117-8.640um | yes | 8.640 | 57.60 | 142.62 | 0.889 | 0.581 | 0.287 | 0.004 | 0.9850 | -0.92 | 0.00 | 0.0 | 0.0 | 0.000 | 0.000 | 1.00 |
| PHerc0306B__20250521133212-8.640um |  | 8.640 | 55.53 | 144.83 | 1.021 | 0.796 | 0.454 | 0.007 | 0.9378 | +3.73 | 0.80 | 0.0 | 0.0 | 0.161 | 0.015 | 0.99 |
| PHerc0343P__20250521134555-8.640um |  | 8.640 | 54.91 | 136.76 | 1.225 | 1.156 | 0.816 | 0.011 | 1.0232 | -0.38 | 1.25 | 0.2 | 0.6 | 0.359 | 0.027 | 0.98 |
| PHerc0343__20250521140437-8.640um |  | 8.640 | 54.33 | 139.49 | 0.984 | 0.755 | 0.434 | 0.005 | 0.9834 | +2.39 | 0.75 | 0.0 | 0.0 | 0.132 | 0.011 | 0.99 |
| PHerc0358__20250821151737-9.362um | yes | 9.362 | 56.00 | 142.57 | 1.023 | 0.872 | 0.552 | 0.035 | 0.9673 | +1.65 | 0.90 | 0.0 | 0.0 | 0.202 | 0.027 | 0.99 |
| PHerc0483A__20250521140913-8.640um |  | 8.640 | 53.63 | 134.84 | 1.016 | 0.767 | 0.414 | 0.002 | 1.0312 | +0.51 | 0.80 | 0.1 | 0.6 | 0.143 | 0.018 | 0.99 |
| PHerc0483B__20251124083638-8.640um |  | 8.640 | 53.17 | 136.58 | 0.973 | 0.716 | 0.394 | 0.007 | 1.0041 | +2.43 | 0.70 | 0.1 | 0.6 | 0.107 | 0.006 | 0.99 |
| PHerc0490A__20250521151210-8.640um |  | 8.640 | 55.30 | 139.00 | 0.976 | 0.720 | 0.384 | 0.005 | 1.0006 | +0.48 | 0.70 | 0.1 | 0.6 | 0.108 | 0.011 | 0.99 |
| PHerc0490B__20250521151215-8.640um |  | 8.640 | 57.27 | 144.26 | 1.000 | 0.746 | 0.404 | 0.007 | 0.9628 | +0.68 | 0.75 | 0.0 | 0.0 | 0.129 | 0.015 | 0.99 |
| PHerc0500P2__20250820143440-9.362um |  | 9.362 | 51.69 | 127.96 | 1.172 | 1.169 | 0.802 | 0.008 | 1.0981 | -0.95 | 1.20 | 0.0 | 0.0 | 0.347 | 0.038 | 0.98 |
| PHerc0800__20250521135224-8.640um | yes | 8.640 | 54.00 | 133.67 | 0.969 | 0.719 | 0.392 | 0.003 | 1.0512 | -0.95 | 0.70 | 0.1 | 0.6 | 0.107 | 0.009 | 0.99 |
| PHerc0813__20250821151723-9.362um | yes | 9.362 | 55.04 | 138.81 | 1.064 | 0.927 | 0.594 | 0.014 | 0.9998 | +0.79 | 1.00 | 0.0 | 0.0 | 0.234 | 0.023 | 0.99 |
| PHerc0814__20250804134230-9.362um |  | 9.362 | 55.93 | 150.72 | 1.089 | 0.947 | 0.596 | 0.009 | 0.8835 | +6.40 | 1.00 | 0.0 | 0.0 | 0.247 | 0.020 | 0.99 |
| PHerc0826__20250821151701-9.362um | yes | 9.362 | 53.51 | 142.63 | 1.103 | 0.980 | 0.636 | 0.007 | 0.9397 | +5.53 | 1.05 | 0.0 | 0.0 | 0.264 | 0.020 | 0.99 |
| PHerc0841__20250821151531-9.366um |  | 9.366 | 53.48 | 134.17 | 1.086 | 0.945 | 0.605 | 0.012 | 1.0379 | +0.30 | 1.00 | 0.0 | 0.0 | 0.246 | 0.019 | 0.99 |
| PHerc0846A__20250728152254-9.362um |  | 9.362 | 56.29 | 147.13 | 1.081 | 0.958 | 0.630 | 0.009 | 0.9219 | +3.93 | 1.10 | 0.1 | 1.6 | 0.252 | 0.020 | 0.99 |
| PHerc0846B__20250804142305-9.362um |  | 9.362 | 56.62 | 145.45 | 1.062 | 0.908 | 0.587 | 0.005 | 0.9428 | +2.43 | 1.05 | 0.1 | 1.6 | 0.227 | 0.015 | 0.99 |
| PHerc1203__20250820131727-9.362um | yes | 9.362 | 56.40 | 139.56 | 1.093 | 0.947 | 0.593 | 0.008 | 1.0070 | -0.98 | 1.00 | 0.0 | 0.0 | 0.247 | 0.020 | 0.99 |
| PHerc1218__20250521120456-8.640um | yes | 8.640 | 56.41 | 140.28 | 1.008 | 0.805 | 0.480 | 0.006 | 0.9985 | -0.51 | 0.90 | 0.1 | 1.4 | 0.164 | 0.013 | 0.99 |
| PHerc1447__20250521151220-8.640um | yes | 8.640 | 53.10 | 138.01 | 1.055 | 0.848 | 0.493 | 0.004 | 0.9863 | +3.44 | 0.90 | 0.0 | 0.0 | 0.194 | 0.016 | 0.99 |
| PHerc1451__20250521151225-8.640um |  | 8.640 | 53.38 | 142.22 | 1.072 | 0.929 | 0.613 | 0.017 | 0.9427 | +5.50 | 1.00 | 0.0 | 0.0 | 0.239 | 0.017 | 0.99 |
| PHerc1545__20250821151648-9.362um | yes | 9.362 | 56.87 | 142.65 | 1.093 | 0.974 | 0.651 | 0.009 | 0.9764 | +0.29 | 1.05 | 0.0 | 0.0 | 0.262 | 0.018 | 0.99 |

Where c is not 0 it is 0.1-0.2: a small correction of the profile's shape with the largest gain still at or below 1.00 (last column).

After each scan's own transform, re-measured on other blocks (150 seeds of 6 contiguous blocks; the comparison carries the sampling difference between the
two block sets, about 4 %), over the 13 evaluation scans:

| | raw | bluntest target (shipped) | median target (alternative) |
|---|---|---|---|
| MTF at 0.10, max / min | 1.21 | 1.11 | 1.11 |
| MTF at 0.15, max / min (sd) | 1.59 (0.103) | 1.13 (0.023) | 1.19 (0.042) |
| MTF at 0.20, max / min (sd) | 2.05 (0.092) | 1.22 (0.017) | 1.34 (0.040) |
| air in a 6-voxel gap, sd | 5.3 | 2.7 | 2.4 |
| papyrus 5 voxels thick, sd | 4.3 | 2.3 | 1.9 |
| wide air, sd | 1.8 | 0.7 | 0.7 |
| thick papyrus, sd | 2.4 | 1.3 | 1.4 |

The labelled fragments land inside the evaluation range: PHerc0343P 0.58 / 0.24 at 0.15 / 0.20, PHerc0500P2 0.64 / 0.26, the 13 scans 0.59-0.67 / 0.24-0.30.

Side effect: after a blur of about one voxel the papyrus plateau needs thicker sheets, and the 4-6 voxel ridge the level map was measured on reads 131-136
instead of the 139.56 it aims at. The shift is common to all scans (sd 1.3), so it moves the corpus level, not the match between scans; `T_void` and the
scan levels of `ultra norm` must be measured on the equalised stores, not carried over.

### The alternative measured: the median of the 13 as the target

Default of `--table` without `--target`. Target MTF at 0.10 / 0.15 / 0.20: 1.093 / 0.927 / 0.593. The four 8.64 um evaluation scans then need sharpening
(blur + unsharp, c 1.4-3.1; largest gain PHerc0268 2.06, PHerc0800 1.51), the sharp scans a blur of 0.35-0.70. It was not taken because:

- it amplifies: white-noise gain 1.61 (PHerc0268), 1.13 (0800); measured air noise 0.36 -> 0.58 and 0.42 -> 0.54 against a median of 0.44;
- it matches less tightly (table above), PHerc0268 staying at 0.81 / 0.46 against the target's 0.93 / 0.59 because of the gain cap;
- its sharpening constants carry the codec's bias: the q 8 store lowers the blunt scans' measured response more than the sharp ones' (below), so they
  over-sharpen by up to about 1.2 at 0.20.

Ink on the two labelled samples, column AUC excess over the shifted-label control (band +1..+3), does not separate the targets:

| | raw | bluntest target | median target |
|---|---|---|---|
| PHerc0343P | +0.0251 | +0.0234 (depth +2: 0.032 -> 0.028, +3: 0.011 -> 0.017) | +0.0248 |
| PHerc0500P2 | +0.0094 | +0.0102 | +0.0098 |

What the bluntest target gives up is whatever a net could use above 0.2 cycles per voxel on the fragments; this column-mean metric cannot see that, and no
training run has compared the two.

### What the transform does not remove (ranges for the sampler's augmentation, replacing the ramps of DATA.md 6)

- **Edge response inside a scan.** The inner part of a scan (r < 0.4) is sharper than the outer: MTF ratio at 0.15 / 0.20 median 1.04 / 1.10, sd of the
  log 0.06 / 0.10 over 30 scans (range 0.90-1.43 at 0.20); lower against upper half in z: median 1.00, sd 0.06 / 0.10. One filter per scan leaves this; a
  blur jitter whose response at 0.2 spans exp(+-0.2) covers two sd.
- **Levels inside a scan** (plateau estimators on 64^3 blocks, median over the 13; these contain the estimator's own scatter, so they are upper bounds):
  two blocks one window apart (330-700 voxels) differ by sd 3.7 (air) and 5.7 (papyrus), of which 3.2 and 4.0 exceed the scatter of adjacent blocks; a
  block against its scan's level: sd 2.2-4.7 (air), 3.0-7.0 (papyrus). The ramps in use (air -26..+42, papyrus -19..+22 across one window) are 5-10 times
  that.
- **Noise.** Not equalised, and after a blur of 0.65-1.25 voxels it differs by scan (white-noise gain 0.11-0.31; PHerc0268 itself 1.0). It must be
  measured on the equalised lossless data.

### The codec (volcomp) and the local stores

The labelled samples in use (PHerc0343P 8.64 um, PHerc0500P2 9.362 um) were cut from the q 8 stores. On the published lossless box of the PHerc0343P
sample (z 650:3805, y 2130:2852, x 1560:3472), round-tripped through volcomp on the store's chunk grid (400 boxes of 64^3; the q 8 round trip reproduces the
store's statistics to the third digit):

| q | rms error (grey) | max | bytes / voxel | error power / signal power at 0.20 / 0.26 / 0.32 | noise air / papyrus | edge MTF ratio at 0.20 |
|---|---|---|---|---|---|---|
| 0 (lossless) | 0 | 0 | 0.348 | 0 | 0.88 / 1.22 | 1.000 |
| 1 | 1.71 | 26 | 0.073 | 0.05 % / 0.4 % / 4 % | 0.58 / 0.97 | 0.996 |
| 2 | 2.56 | 35 | 0.046 | 0.2 % / 2 % / 16 % | 0.53 / 0.88 | 0.985 |
| 4 | 3.79 | 58 | 0.028 | 1 % / 8 % / 45 % | 0.48 / 0.76 | 0.964 |
| 8 | 5.44 | 81 | 0.017 | 4.6 % / 28 % / 91 % | 0.40 / 0.63 | 0.907 |

(Bytes include the box's masked and air chunks.) No lossy setting has an error below the scan noise (0.9-1.2 grey).

- **The store does not cost ink signal** on the measure available: excess over the shifted-label control on identical voxels is +0.0241 lossless, +0.0243
  q 2, +0.0251 q 8 (per depth +1 / +2 / +3: 0.023 / 0.032 / 0.010 lossless, 0.025 / 0.032 / 0.011 q 8). It is a train / inference mismatch above 0.2
  cycles per voxel and in noise, not the reason ink is faint.
- **The codec's transfer depends on content.** Edge MTF, store / lossless, at 0.15 / 0.20: PHerc0343P (sharp) 0.964 / 0.907; PHerc0268 (blunt, one 512^3
  block) 0.925 / 0.777. The scans differ on lossless data too (factor 1.6 / 2.1 between these two), the store widens it (1.66 / 2.43).
- **The same encode / decode on the inference crop** costs about 0.1 s per 2.5 mm crop on one thread (2.0 + 1.8 ms per 128^3 chunk at q 8), but the
  store's chunk and block grid is fixed in scan coordinates and a crop does not know its offset: it reproduces the codec statistically, not voxel for voxel.
- PHerc1545 9.362 um (ufsm2's cached lossless and q 8 copies of one box) gave the same picture earlier: 6.1 grey rms, error / signal power 4 % at 0.20,
  24 % at 0.26.

### Ruled out

| candidate | why |
|---|---|
| two-point levels only | pair correlation unchanged (0.917 -> 0.917); the factor 1.6-2.0 in transfer stays |
| within-scan flattening | ink excess unchanged or destroyed; 80-90 % of the field is the object |
| level estimation on the crop | injects packing density (20-90 grey per unit of fill) |
| a non-linear look-up table between scans | the relation is linear between air and papyrus |
| filters from scan metadata instead of measurement | scans with identical metadata differ by a factor 2 at 0.20 |
| inverting Paganin (PHerc0139 `pag0` against the recipe) | linear and coherent (coherence^2 0.92-0.97 up to 0.1) but multiplies noise by 1.7 at 0.07 and 3.8 at 0.2 |
| matching DLS Frag1-6 | air clipped at the floor, edge overshoot 31 % of the contrast (8-13 % in the recipe), 99.7 % of papyrus ridges thinner than 5 voxels: not invertible; only its levels are anchored (SCANS.md) |
| sharpening to the median of the 13 | amplifies noise and carries the codec bias (above) |

### Other recipes

2.2-2.4 um scans pooled to the evaluation grid, pair-fitted from the cross-spectral transfer up to 0.2 (not in the constants file, which holds blind fits
only; they map a fine scan onto its coarse partner's look, to be composed with the partner's constants): PHerc0343P 2.215 um -> 8.64 um: g 0.986, sb 0.80,
c 1.10, su 2.2; PHerc0500P2 2.215 um -> 9.362 um: g 1.068, sb 1.15, c 1.75, su 1.6; PHerc0009B 2.401 um (77 keV) -> 8.64 um: g 0.743, sb 1.10, c 2.70,
su 1.0. The 2.215 um scans' air is not a level anchor (open air reads 31 where air in pockets reads 54-57; not clipping, cause not established). Other fine
scans have no registered pair here.

### Open

1. Constants are from q 8 stores up to 0.2 cycles per voxel; re-measure on lossless data at ingest. Lossless comparisons exist for one PHerc0343P box, one
   PHerc0268 block and one PHerc1545 box only.
2. Whether equalising improves transfer from fragments to scrolls has not been tested by training; neither has bluntest against median target.
3. The ingest codec setting (table above) and whether the inference crop is passed through it are undecided.
4. One filter per scan leaves the within-scan variation of sharpness (factor 0.9-1.4 at 0.20).
5. Fine scans without a registered pair have no constants; the PHerc0009B numbers are the only measurement for the 77-78 keV recipe.
6. What input look the upstream teachers expect beyond "as published" was not found.
7. `ultra eq --apply` has not been run on a whole volume; its tiling is covered by `test_eq_tile`.
8. `norm_map`, the sampler and the ingest path do not call `eq_apply` yet.

### Cost

`ultra eq --bench 288` on one thread of the loaded desk: levels only 258 million voxels / s, blur 54, blur + unsharp 22: 1.1 / 5.2 / 12.4 thread-hours per
10^12 voxels (a 288^3 crop: 0.09 / 0.45 / 1.1 s). Reading 10^12 voxels from the NAS at 100 MB/s takes 2.8 hours, so ingest is bound by reading. `--measure`:
480 blocks, about 1 minute per scan from the NAS.

### Tests (`ultra test eq_*`)

| test | what it checks |
|---|---|
| `eq_resp` | a plane wave's amplitude after the transform is `eq_resp` at its frequency (4 constant sets, 3 frequencies, within 0.6 grey); the mean follows g, o; the sampled Gaussian's response differs from the continuous one for small sigma |
| `eq_mask` | 0 stays 0, real voxels never become 0, a constant stays the constant up to the mask and the box faces, identity constants are the identity |
| `eq_tile` | a tile with `eq_radius` voxels of context equals the same voxels of the whole box (within one rounding tie) |
| `eq_esf` | MTF of synthetic tilted sheets of known blur within 5 %, plateaus within 0.5 |
| `eq_fit` | blur recovered (0.894 +- 0.06), sharpening obeys the gain cap, a ratio within its repeatability gives no filter, no usable frequency gives none |
| `eq_end` | two synthetic scans (blur 0.7 and 1.3) measured, fitted to a third (1.0), transformed and re-measured: within 6 % / 12 % of the target up to 0.2 cycles per voxel |

## Left open

- `norm_map` and the sampler's augmentation do not use the equalisation above yet: the sampler should read equalised stores and take its ranges from "What the transform does not remove".
- Target noise and blur come from the local lossy store. The 13 scrolls re-measured on the published lossless arrays (2026-12-04, `ultra norm --in`
  the S3 URL, non-reserved z): noise 0.677-1.109 (median 0.897) against 0.396-0.631 on the q 8 stores (ratio median 1.53); blur 0-3 % lower; air
  and papyrus within 1.5 and 2.4. The edge response at 0.2 cycles / voxel, `ultra eq --measure --blocks 160` lossless: PHerc1545 0.713 (store
  0.651), PHerc1218 0.550 (0.480), PHerc0268 0.357 (0.287). The SSL views' noise range takes the lossless top (src/ssl_data.c `NOISE_R`); the
  table above is still the stores'.
  The files: `/vesuvius/ultra/norm-lossless/<scroll>__<volume id>-<um>um.json` (13 scans, `ultra norm` format, `q` 0) and
  `/vesuvius/ultra/eq-lossless/<same>.eq.json` (PHerc0268, 1218, 1545; `ultra eq --measure` format, 160 blocks), each with its run log.
- The fallbacks of a scan without measurements (`MED_*` in src/ssl_data.c) stay the stores' medians on purpose: such a scan's views are cut
  from its store, so the store's levels and noise describe what is read. Only the noise range's top moves to the lossless prize scans
  (what inference reads).
- Edge selection (rev2-norm 4): the profile uses clean edges between wide air and thick papyrus because the transfer is the system's (point
  spread function), which the next sheet's halo would contaminate; the place-dependent part inside a scan (radius, z) is the jitter of
  "What the transform does not remove". Anisotropy, measured per axis of the edge normal (`--measure` writes `mtf_axis`, 2026-12-04,
  lossless, 160 blocks): MTF at 0.2 z / y / x PHerc1545 0.718 / 0.713 / 0.712, PHerc0268 0.370 / 0.348 / 0.347: within 6 %, inside the
  within-scan jitter (sd 0.10 in log), so one isotropic filter per scan stays.
- Exact 0 is read as the mask everywhere (`norm`, `eq`). In the published u8 stores a value below the export window's floor is also
  written 0, so clipped-low voxels count as mask: harmless on the 8.64 / 9.362 um recipe (air about 55), larger on the 2.2 um scans,
  whose open air sits near 31.
- The estimators are as good as the table says: edge width within about +-15 % per orientation, noise assumed white; `norm_map`'s noise and blur
  additions are first order and should be checked end to end (map a fine scan, re-measure, compare with the target).
- Exact re-window versus level matching for the seven scans with another window (above): the sampler needs one rule.
- The saturation question is answered for the sampled blocks and the level-5 volume of PHerc0500P2 9.362 um only; the share of the volume above the window (the 0.2 % from the published histogram point) is not located.
- The scan axis is taken to be the array centre; the radial slopes assume it.

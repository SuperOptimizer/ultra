# ESRF BM18 scans (2025-2026): acquisition and export settings

Source: each volume's `metadata.json` in the public bucket (`<volume>.zarr/metadata.json`), copies in `/vesuvius/ufsm/ufsm2/norm/meta/`.
Only ESRF BM18 scans from 2025-2026 are used in ultra. DLS scans (Frag1-6, PHerc0172 7.91 um) are dropped.

u8 value -> reconstructed value: `f = win_lo + (u8/255)*(win_hi - win_lo)`. Every scan: Paganin delta/beta 1000, unsharp coeff 4 sigma 1.2 px, GHBP reconstruction.

| scroll | date | um | keV | detector distance mm | optics | scintillator | filters | win_lo | win_hi | hist 0.2% | hist 99.8% | z crop |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PHerc0009B | 20250521 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | - |
| PHerc0009B | 20250820 | 2.401 | 77 | 350 | Fixed_X2 | GAGG_50um_refl | Mo 1.3 sapphire 5 SiO2 25 | -0.03 | 0.145 | -0.009806 | 0.1127 | 0..29111 |
| PHerc0125 | 20250821 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | -0.01174 | 0.101 | 760..20839 |
| PHerc0139 | 20250728 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | -0.01716 | 0.109 | - |
| PHerc0139 | 20260102 | 2.399 | 78 | 220 | Fixed_X2 | GAGG_50um_refl | sapphire 2.5 Ag 0.2 | -0.03 | 0.21 | -0.01369 | 0.1398 | 3068..76952 |
| PHerc0175A | 20250521 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | - |
| PHerc0175B | 20250521 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | - |
| PHerc0191 | 20250821 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | -0.01476 | 0.1037 | 760..18976 |
| PHerc0211 | 20250821 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | -0.01298 | 0.1033 | 632..19415 |
| PHerc0257 | 20250821 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | -0.01241 | 0.1004 | 760..18871 |
| PHerc0268 | 20251110 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | -0.008716 | 0.09871 | 216..14832 |
| PHerc0306B | 20250521 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | - |
| PHerc0343P | 20250521 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | - |
| PHerc0343 | 20250521 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | - |
| PHerc0358 | 20250821 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | -0.02015 | 0.1026 | 376..14743 |
| PHerc0483A | 20250521 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | - |
| PHerc0483B | 20251124 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | 888..11879 |
| PHerc0490A | 20250521 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | - |
| PHerc0490B | 20250521 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | - |
| PHerc0500P2 | 20250526 | 2.215 | 111 | 400 | Fixed_X2 | GAGG_50um_refl | sapphire 5 silver 0.2 molybdenum 0.23 molybdenum 0.44 SiO2_block 40 | -0.03 | 0.145 | - | - | - |
| PHerc0500P2 | 20250820 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | -0.01498 | 0.1715 | 1528..7056 |
| PHerc0800 | 20250521 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | - |
| PHerc0813 | 20250821 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | -0.01409 | 0.1031 | 1480..16992 |
| PHerc0814 | 20250804 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | -0.01878 | 0.1101 | 822..19389 |
| PHerc0814 | 20260309 | 2.399 | 78 | 220 | Fixed_X2 | GAGG_50um_refl | sapphire 2.5 Ag 0.2 | -0.03 | 0.22 | -0.01762 | 0.16 | 2424..74567 |
| PHerc0826 | 20250821 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | -0.01468 | 0.1024 | 0..16919 |
| PHerc0841 | 20250821 | 9.366 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | -0.01789 | 0.09751 | 0..19399 |
| PHerc0841 | 20260319 | 2.403 | 77 | 220 | Fixed_X2 | GAGG_50um_refl | Mo 1.3 Ag 0.1 | -0.03 | 0.19 | -0.01585 | 0.1258 | 24..15120 |
| PHerc0846A | 20250728 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | -0.01328 | 0.1034 | - |
| PHerc0846B | 20250804 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | -0.0162 | 0.1015 | 586..13925 |
| PHerc1203 | 20250820 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | -0.01248 | 0.1057 | 760..18976 |
| PHerc1218 | 20250521 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | - |
| PHerc1299 | 20260309 | 2.399 | 78 | 220 | Fixed_X2 | GAGG_50um_refl | sapphire 2.5 Ag 0.2 | -0.03 | 0.19 | -0.01616 | 0.1257 | 1896..49232 |
| PHerc1447 | 20250521 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | - |
| PHerc1451 | 20250521 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | - |
| PHerc1545 | 20250821 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | -0.01429 | 0.1034 | 760..20960 |
| PHerc1667 | 20251217 | 2.399 | 78 | 220 | Fixed_X2 | GAGG_50um_refl | sapphire 2.5 Ag 0.2 | -0.03 | 0.21 | -0.02366 | 0.1447 | 1404..37075 |
| PHercMAN5 | 20260311 | 2.399 | 78 | 220 | Fixed_X2 | GAGG_50um_refl | sapphire 2.5 Ag 0.2 | -0.03 | 0.21 | -0.01992 | 0.2015 | 2472..31639 |
| PHercParis4 | 20260411 | 2.4 | 78 | 220 | Fixed_X2 | GAGG_50um_refl | sapphire 5 Au 0.1 sapphire 15 | -0.04 | 0.22 | -0.01707 | 0.1307 | 1528..75783 |

## How the published u8 volumes were made (upstream post-processing)

The reconstruction is float32, stored as a 16-bit TIFF stack, then exported to the masked u8 zarr. Each step is recorded
in the volume's `metadata.json`, and together they define the u8 values exactly:

1. **float32 -> u16.** Linear over `[dataset_used_min, dataset_used_max]` (`scan.tomo.processing.postprocessing.32BitsConversion`;
   the 0.001 % / 99.999 % histogram points): `u16 = (f - min) / (max - min) * 65535`.
2. **u16 -> u8.** Linear over `[window_u16_min, window_u16_max]`, clamped. That u16 window is the fixed float window
   `[target_window_f32_min, target_window_f32_max]` pushed through step 1, so in float terms:
   `u8 = rint(clamp((f - win_lo) / (win_hi - win_lo), 0, 1) * 255)`, ties to even, NaN -> 0.
   Check on PHercParis4: `(-0.04 + 0.055924) / 0.382997 * 65535 = 2725` and `(0.22 + 0.055924) / 0.382997 * 65535 = 47214`,
   the recorded `window_u16_min/max`.
3. **Mask.** SAM2 (tiny, fine-tuned "scrollmask" weights) run at 1/16 scale (`mask_scale 16`), dilated once with a
   5-wide structure; voxels outside the mask are set to 0. Absent chunks are all-masked.
4. **z crop.** Slices `z_crop_start .. z_crop_end` of the reconstruction are kept.

Upstream code: the mapping in step 2 is `window_u8` in `foundation/vc_tomography/src/common/output_core.hpp` on the
`villa-reconstruction` branch of github.com/ScrollPrize/villa (the same branch documents `--uint8 --u8_window LO HI` and
masking by a reference volume in `foundation/vc_tomography/docs/reconstruction.md`). `main` has only a generic
`vesuvius/src/vesuvius/scripts/tifs_to_ome_zarr.py`, which rescales over the full data range and is NOT what the
metadata describes. The original export workflow with the SAM2 masking step was not found in the public repo.

Consequences for ultra:
- 0 means "masked". In principle a real voxel at or below `win_lo` would also map to 0, but in practice no zeros occur
  inside the dense volume (user's observation across the scans), so 0 is treated as a reliable mask value.
- Low but non-zero values inside the volume are void space (air between sheets, cracks), not papyrus. They are real
  data: valid input, and valid "no ink" negatives, never mask.
- Values above `win_hi` saturate at 255 (seen on the PHerc0500P2 9.362 um scan: 99.8 % point 0.17 > 0.145).
- Re-windowing a scan onto another scan's window is exact: `u8' = rint(clamp((win_lo + u8/255*(win_hi - win_lo) - lo') / (hi' - lo'), 0, 1) * 255)`.
  `ultra norm` must use this (from the metadata) for scans exported with a different window, not estimated levels.

## Checked in code (`src/norm.c`, tests `norm_window`, `norm_lut`, 2026-12-01)

- `norm_window_u8` is the step-2 formula above (docs/SCANS.md, "How the published u8 volumes were made") (ties to even, NaN -> 0); `norm_window_u16` reproduces the recorded `window_u16_min/max` of all 24 volumes whose metadata gives
  `dataset_used_min/max` (Paris 4: 2725 and 47214). The other 15 volumes (every 8.64 um scan except PHerc0268, and PHerc0500P2 2.215 um) record no dataset range, so only their float window
  is known (PHerc0500P2 2.215 um records a u16 window starting at -8171, below its dataset range).
- Float windows: 32 of the 39 scans use -0.03..0.145 (the evaluation recipe); PHerc0139 2.399 um, 0814 2.399 um, 1299, 0841 2.403 um, 1667, MAN5 and Paris 4 use 0.21, 0.22, 0.19, 0.19, 0.21, 0.21 and
  -0.04..0.22. Their re-window onto the recipe is `ultra norm`'s `norm_rewindow` (slope 1.26-1.49 on grey differences, 0 stays 0, real voxels floor at 1). Measured against the data this
  does not make their papyrus match the evaluation scrolls' (docs/NORM.md, "Cross-check against the data").
- DLS scans (Frag1-6, PHerc0172) are not in any table here or in the code.

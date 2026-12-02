# ESRF BM18 scans (2025-2026): acquisition and export settings

Source: each volume's `metadata.json` in the public bucket (`<volume>.zarr/metadata.json`), copies in `/vesuvius/ufsm/ufsm2/norm/meta/`.
The evaluation recipe and every table on this page are ESRF BM18 2025-2026. The DLS fragment scans (Frag1-6) are used as labelled training samples since 2026-12-01 (user: "lets add the DLS segments"), through `ultra resample` / `ultra volpkg`: see "DLS fragment scans" at the end. PHerc0172 7.91 um (DLS) stays dropped.

u8 value -> reconstructed value: `f = win_lo + (u8/255)*(win_hi - win_lo)`. Paganin delta/beta 1000, unsharp coeff 4 sigma 1.2 px, GHBP reconstruction: every row whose metadata records its processing, except the five 1.129 um scans (delta/beta 500; unsharp 4 with sigma 2.5 px on PHerc0139, 0814 and Paris 4, 1.2 px on PHerc1667 and MANBp), the two PHercParis4 45.532 um scans (delta/beta 10, no unsharp) and PHercParis4 2.4 um 137 keV of 20260323 (delta/beta 2000, unsharp 5 sigma 2.5 px). The three PHerc0139 9.362 um volumes record no processing at all: 20250728, and the two of 20251107, which are re-reconstructions of the same scan named `pag0` and `pag50` (by their names Paganin delta/beta 0 and 50, so not the recipe's 1000).

| scroll | date | um | keV | detector distance mm | optics | scintillator | filters | win_lo | win_hi | hist 0.2% | hist 99.8% | z crop |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PHerc0009B | 20250521 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | - |
| PHerc0009B | 20250820 | 2.401 | 77 | 350 | Fixed_X2 | GAGG_50um_refl | sapphire 1.0mm, Au 0.10mm, Ag 0.10mm, G-carbon block 20mm | -0.03 | 0.145 | -0.009806 | 0.1127 | 0..29111 |
| PHerc0009B | 20260319 | 2.401 | 77 | 350 | Fixed_X2 | GAGG_50um_refl | sapphire 1.0mm, Au 0.10mm, Ag 0.10mm, G-carbon block 20mm | -0.03 | 0.19 | -0.009806 | 0.1127 | † |
| PHerc0125 | 20250821 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.30mm, Ag 0.10mm | -0.03 | 0.145 | -0.01174 | 0.101 | 760..20839 |
| PHerc0139 | 20250728 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.30mm, Ag 0.10mm | -0.03 | 0.145 | -0.01716 | 0.109 | - |
| PHerc0139 | 20250820 | 2.403 | 77 | 220 | Fixed_X2 | GAGG_50um_refl | sapphire 1.0mm, Au 0.10mm, Ag 0.10mm, G-carbon block 10mm | -0.03 | 0.145 | - | - | † |
| PHerc0139 | 20250822 | 2.403 | 77 | 220 | Fixed_X2 | GAGG_50um_refl | sapphire 1.0mm, Au 0.10mm, Ag 0.10mm, G-carbon block 10mm | -0.03 | 0.145 | -0.01955 | 0.1355 | † |
| PHerc0139 | 20251107 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.30mm, Ag 0.10mm | -0.09 | 0.4 | -0.2398 | 0.3019 | † |
| PHerc0139 | 20251107 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.30mm, Ag 0.10mm | -0.16 | 0.75 | -0.4674 | 0.5249 | † |
| PHerc0139 | 20260102 | 2.399 | 78 | 220 | Fixed_X2 | GAGG_50um_refl | sapphire 2.5 Ag 0.2 | -0.03 | 0.21 | -0.01369 | 0.1398 | 3068..76952 |
| PHerc0139 | 20260319 | 2.403 | 77 | 220 | Fixed_X2 | GAGG_50um_refl | sapphire 1.0mm, Au 0.10mm, Ag 0.10mm, G-carbon block 10mm | -0.03 | 0.19 | -0.01955 | 0.1355 | † |
| PHerc0139 | 20260319 | 2.403 | 77 | 220 | Fixed_X2 | GAGG_50um_refl | sapphire 1.0mm, Au 0.10mm, Ag 0.10mm, G-carbon block 10mm | -0.03 | 0.19 | - | - | † |
| PHerc0139 | 20260413 | 1.129 | 59 | 220 | Fixed_X4 | LuAG_25um_refl | sapphire 2.5mm, sapphire 1.0mm | ‡ | ‡ | - | - | † |
| PHerc0139 | 20260930 | 2.399 | 78 | 220 | Fixed_X2 | GAGG_50um_refl | sapphire 2.5mm, Ag 0.20mm | -0.03 | 0.21 | -0.01369 | 0.1398 | † |
| PHerc0175A | 20250521 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | - |
| PHerc0175B | 20250521 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | - |
| PHerc0191 | 20250821 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.30mm, Ag 0.10mm | -0.03 | 0.145 | -0.01476 | 0.1037 | 760..18976 |
| PHerc0211 | 20250821 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.30mm, Ag 0.10mm | -0.03 | 0.145 | -0.01298 | 0.1033 | 632..19415 |
| PHerc0257 | 20250821 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.30mm, Ag 0.10mm | -0.03 | 0.145 | -0.01241 | 0.1004 | 760..18871 |
| PHerc0268 | 20251110 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | -0.008716 | 0.09871 | 216..14832 |
| PHerc0306B | 20250521 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | - |
| PHerc0332 | 20251211 | 2.399 | 78 | 220 | Fixed_X2 | GAGG_50um_refl | sapphire 2.5mm, Ag 0.20mm | -0.03 | 0.21 | -0.02402 | 0.1521 | † |
| PHerc0343P | 20250521 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | - |
| PHerc0343P | 20260304 | 2.215 | 111 | 400 | Fixed_X2 | GAGG_50um_refl | Mo 1.3mm, sapphire 5mm | -0.03 | 0.145 | - | - | † |
| PHerc0343 | 20250521 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | - |
| PHerc0358 | 20250821 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.30mm, Ag 0.10mm | -0.03 | 0.145 | -0.02015 | 0.1026 | 376..14743 |
| PHerc0483A | 20250521 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | - |
| PHerc0483B | 20251124 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | 888..11879 |
| PHerc0490A | 20250521 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | - |
| PHerc0490B | 20250521 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | - |
| PHerc0500P2 | 20250526 | 2.215 | 111 | 400 | Fixed_X2 | GAGG_50um_refl | Mo 1.3mm, sapphire 2mm, Sapphire 2.5mm | -0.03 | 0.145 | - | - | - |
| PHerc0500P2 | 20250528 | 4.317 | 111 | 1200 | Fixed_X1 | GAGG_100_reflective | sapphire 5mm, silver 0.2mm, Mo 0.23mm, Mo 0.44mm dam, SiO2 block 40mm | -0.03 | 0.145 | - | - | † |
| PHerc0500P2 | 20250820 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.30mm, Ag 0.10mm | -0.03 | 0.145 | -0.01498 | 0.1715 | 1528..7056 |
| PHerc0800 | 20250521 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | - |
| PHerc0813 | 20250821 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.30mm, Ag 0.10mm | -0.03 | 0.145 | -0.01409 | 0.1031 | 1480..16992 |
| PHerc0814 | 20250804 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.30mm, Ag 0.10mm | -0.03 | 0.145 | -0.01878 | 0.1101 | 822..19389 |
| PHerc0814 | 20260309 | 2.399 | 78 | 220 | Fixed_X2 | GAGG_50um_refl | sapphire 2.5 Ag 0.2 | -0.03 | 0.22 | -0.01762 | 0.16 | 2424..74567 |
| PHerc0814 | 20260521 | 1.129 | 59 | 220 | Fixed_X4 | LuAG_25um_refl | sapphire 2.5mm, sapphire 1.0mm | ‡ | ‡ | -4.083e-06 | 0.6352 | † |
| PHerc0826 | 20250821 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.30mm, Ag 0.10mm | -0.03 | 0.145 | -0.01468 | 0.1024 | 0..16919 |
| PHerc0841 | 20250821 | 9.366 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.30mm, Ag 0.10mm | -0.03 | 0.145 | -0.01789 | 0.09751 | 0..19399 |
| PHerc0841 | 20260319 | 2.403 | 77 | 220 | Fixed_X2 | GAGG_50um_refl | sapphire 1.0mm, Au 0.10mm, Ag 0.10mm, G-carbon block 10mm | -0.03 | 0.19 | -0.01585 | 0.1258 | 24..15120 |
| PHerc0846A | 20250728 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.30mm, Ag 0.10mm | -0.03 | 0.145 | -0.01328 | 0.1034 | - |
| PHerc0846A | 20260319 | 2.403 | 77 | 220 | Fixed_X2 | GAGG_50um_refl | sapphire 1.0mm, Au 0.10mm, Ag 0.10mm, G-carbon block 10mm | -0.03 | 0.19 | -0.01599 | 0.1348 | † |
| PHerc0846B | 20250804 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.30mm, Ag 0.10mm | -0.03 | 0.145 | -0.0162 | 0.1015 | 586..13925 |
| PHerc1203 | 20250820 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.30mm, Ag 0.10mm | -0.03 | 0.145 | -0.01248 | 0.1057 | 760..18976 |
| PHerc1203 | 20260319 | 2.403 | 77 | 220 | Fixed_X2 | GAGG_50um_refl | sapphire 1.0mm, Au 0.10mm, Ag 0.10mm, G-carbon block 10mm | -0.03 | 0.19 | -0.01151 | 0.1308 | † |
| PHerc1218 | 20250521 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | - |
| PHerc1299 | 20260309 | 2.399 | 78 | 220 | Fixed_X2 | GAGG_50um_refl | sapphire 2.5 Ag 0.2 | -0.03 | 0.19 | -0.01616 | 0.1257 | 1896..49232 |
| PHerc1447 | 20250521 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | - |
| PHerc1451 | 20250521 | 8.64 | 116 | 1200 | Fixed_X1 | GAGG_100_reflective | molybdenum 1.3 sapphire 5 SiO2_block 25 | -0.03 | 0.145 | - | - | - |
| PHerc1451 | 20260319 | 2.399 | 78 | 220 | Fixed_X2 | GAGG_50um_refl | sapphire 2.5mm, Ag 0.20mm | -0.03 | 0.2 | -0.01944 | 0.1456 | † |
| PHerc1545 | 20250821 | 9.362 | 113 | 1200 | Fixed_X1 | GAGG_100um_reflective | Mo 1.30mm, Ag 0.10mm | -0.03 | 0.145 | -0.01429 | 0.1034 | 760..20960 |
| PHerc1667 | 20251217 | 2.399 | 78 | 220 | Fixed_X2 | GAGG_50um_refl | sapphire 2.5 Ag 0.2 | -0.03 | 0.21 | -0.02366 | 0.1447 | 1404..37075 |
| PHerc1667 | 20260323 | 1.129 | 59 | 220 | Fixed_X4 | LuAG_25um_refl | sapphire 2.5mm, sapphire 1.0mm | ‡ | ‡ | -0.0376 | 0.3846 | † |
| PHercMAN5 | 20260311 | 2.399 | 78 | 220 | Fixed_X2 | GAGG_50um_refl | sapphire 2.5 Ag 0.2 | -0.03 | 0.21 | -0.01992 | 0.2015 | 2472..31639 |
| PHercMANB | 20260323 | 2.399 | 78 | 220 | Fixed_X2 | GAGG_50um_refl | sapphire 2.5mm, Ag 0.20mm | -0.03 | 0.21 | -0.01269 | 0.1335 | † |
| PHercMANBp | 20251216 | 2.399 | 78 | 220 | Fixed_X2 | GAGG_50um_refl | sapphire 2.5mm, Ag 0.20mm | -0.03 | 0.21 | -0.02892 | 0.1266 | † |
| PHercMANBp | 20260427 | 1.129 | 59 | 220 | Fixed_X4 | LuAG_25um_refl | sapphire 2.5mm, sapphire 1.0mm | ‡ | ‡ | -0.1643 | 0.3209 | † |
| PHercParis3 | 20260427 | 2.4 | 78 | 220 | Fixed_X2 | GAGG_50um_refl | sapphire 5.0mm, Au 0.10mm, sapphire 15mm rods  3x5mm | -0.03 | 0.19 | -0.0158 | 0.1353 | † |
| PHercParis4 | 20260310 | 45.532 | 74 | 11001 | DZoom_X0.30276343437804737 | Gadox_60 | sapphire 2.5mm, Au 0.10mm, G-carbon 45mm rods  9x5mm | -0.058 | 0.27 | -0.1138 | 0.2114 | † |
| PHercParis4 | 20260310 | 45.532 | 110 | 11001 | DZoom_X0.30276343437804737 | Gadox_60 | Mo 1.30mm | -0.04 | 0.2 | -0.07057 | 0.1462 | † |
| PHercParis4 | 20260323 | 2.4 | 137 | 220 | Fixed_X2 | GAGG_50um_refl | Mo 1.30mm, Ag 0.20mm, Au 0.10mm, Ag 0.20mm | 0.01 | 0.16 | 1.937e-07 | 0.1239 | † |
| PHercParis4 | 20260411 | 2.4 | 78 | 220 | Fixed_X2 | GAGG_50um_refl | sapphire 5 Au 0.1 sapphire 15 | -0.04 | 0.22 | -0.01707 | 0.1307 | 1528..75783 |
| PHercParis4 | 20260608 | 1.129 | 78 | 225 | Fixed_X4 | LuAG_25um_refl | sapphire 1.0mm, Ag 0.10mm, Mo 0.04mm | ‡ | ‡ | - | - | † |

† 25 rows added 2026-12-01 from the open-data index (the bucket's root `metadata.json`; every BM18 volume listed there that the table lacked). Their valid z range is unknown: no z crop is recorded for them and none has been measured, so nothing here says which slices hold data. They are not in `ultra norm --table`, and no code or test has been checked against them. Two volumes on one date are two reconstructions of one scan (PHerc0139 20251107: `pag0`, `pag50`, of the 20250728 scan) or exports of two scans (PHerc0139 20260319: the scans of 20250820 and 20250822 again, window 0.19). PHerc0139 20260930 is the re-masked replacement of 20260102 (same voxel frame).
‡ The five 1.129 um volumes record no float window (`target_window_f32_min/max` absent), only a u16 window; the u8 -> reconstructed value formula above cannot be applied to them from this table. Four of them record the dataset range a float window would follow from (step 1 below); PHercParis4 1.129 um records neither.

Filters (2026-12-01, agent proj): the filter column is the scan-time `comment` of each scan's bucket metadata, not the index attenuator table. The table was wrong for 18 rows here (every 9.362 um 113 keV scan: Mo 1.30 mm + Ag 0.10 mm, no sapphire or SiO2 block; the attenuator motor positions agree with the comment). Rows not listed there keep the earlier text. Full comparison: proj's scans_filters.md.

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

- `norm_window_u8` is the step-2 formula above (docs/SCANS.md, "How the published u8 volumes were made") (ties to even, NaN -> 0); `norm_window_u16` reproduces the recorded `window_u16_min/max` of all 24 volumes, of the 39 in `ultra norm --table` (the rows without †), whose metadata gives
  `dataset_used_min/max` (Paris 4: 2725 and 47214). The other 15 of the 39 (every 8.64 um scan except PHerc0268, and PHerc0500P2 2.215 um) record no dataset range, so only their float window
  is known (PHerc0500P2 2.215 um records a u16 window starting at -8171, below its dataset range).
- Float windows: 32 of the 39 scans in `ultra norm --table` use -0.03..0.145 (the evaluation recipe); PHerc0139 2.399 um, 0814 2.399 um, 1299, 0841 2.403 um, 1667, MAN5 and Paris 4 use 0.21, 0.22, 0.19, 0.19, 0.21, 0.21 and
  -0.04..0.22. Their re-window onto the recipe is `ultra norm`'s `norm_rewindow` (slope 1.26-1.49 on grey differences, 0 stays 0, real voxels floor at 1). Measured against the data this
  does not make their papyrus match the evaluation scrolls' (docs/NORM.md, "Cross-check against the data").
- The 25 † rows (not in code): 4 use -0.03..0.145 (PHerc0139 2.403 um of 20250820 and 20250822, PHerc0343P 2.215 um, PHerc0500P2 4.317 um); 6 use -0.03..0.19; PHerc1451 2.399 um -0.03..0.2; 4 use -0.03..0.21; the two PHerc0139 9.362 um exports of 20251107 -0.09..0.4 and -0.16..0.75; PHercParis4 45.532 um -0.058..0.27 and -0.04..0.2; PHercParis4 2.4 um 137 keV 0.01..0.16; the five 1.129 um volumes none (‡). Of the 64 rows, 36 are on the recipe window. 18 of the 25 record a dataset range; the 7 that do not: PHerc0139 2.403 um 20250820 and its 20260319 re-export, the two 20251107 exports, PHerc0343P 2.215 um, PHerc0500P2 4.317 um, PHercParis4 1.129 um.
- DLS scans are not in any table above and not in `ultra norm --table`; Frag1-6 enter through `src/volpkg.c` and the `dls()` guard of `src/data.c` (next section). PHerc0172 is not in the code.

## DLS fragment scans (Frag1-6, Diamond Light Source 2023; `src/volpkg.c`)

Not on the evaluation recipe. They are used because their ink is known to be learnable from CT (published detection at 3.24-4 um); what differs from the recipe is
listed below and is not hidden by the mapping.

Local data (NAS, read only). CT: `/vesuvius/nas/fragments/volcomp/<sample>/volumes/<scan>-q2.zarr` (volcomp q 2; a q 8 copy beside it), recoded from ash2txt
`fragments/FragN/<sample>.volpkg/volumes_standardized/<scan>_.zarr`. Surface, labels, infrared: `/vesuvius/nas/fragments/FragN/<sample>.volpkg/working/...`.

| Frag | sample | labelled scan | keV | um | Z, Y, X | volume id | other scans (not used) |
|---|---|---|---|---|---|---|---|
| 1 | PHercParis2Fr47 | 54keV_3.24um | 54 | 3.24 | 7219, 1399, 7198 | not on the NAS (unverified, left empty) | 88keV_3.24um |
| 2 | PHercParis2Fr143 | 54keV_3.24um | 54 | 3.24 | 14111, 2288, 9984 | 20230216174557 (paths/*/meta.json) | 88keV_3.24um |
| 3 | PHercParis1Fr34 | 54keV_3.24um | 54 | 3.24 | 6656, 1440, 6312 | 20230215142309 (paths/*/meta.json) | 88keV_3.24um |
| 4 | PHercParis1Fr39 | 54keV_3.24um | 54 | 3.24 | 9231, 1968, 5808 | not on the NAS (unverified, left empty) | 88keV_3.24um |
| 5 | PHerc1667Cr1Fr3 | 70keV_3.24um | 70 | 3.24 | 7010, 1400, 4420 | 20231121133215 (transforms/) | 70keV_7.91um |
| 6 | PHerc51Cr4Fr8 | 53keV_3.24um | 53 | 3.24 | 8855, 2260, 6300 | 20231121152933 (transforms/) | 53keV_7.91um, 70keV_3.24um, 88keV_3.24um |

Each volpkg has, on the canvas of its exposed-surface mesh (one canvas px = one 3.24 um voxel): `result.ppm` (x, y, z, normal per px, f64; canvas rows run
against z), `inklabels.png`, `mask.png`, `ir.png` (the infrared photograph, aligned by hand upstream; a low-resolution image upsampled to the canvas) and a 65-layer
u16 surface volume. Only Frag1 has been processed so far (2026-12-01).

What the standardized u8 volumes are, measured on Frag1:
- **Air is clipped at 0 and there is no mask.** More than 75 % of the voxels are the minimum value. 0 is real air, not "masked". `ultra resample --zero real`
  therefore counts every voxel and writes no 0 (the whole box of a sample is real; outside the box is mask as always). The air noise is lost in the clip.
- **No Paganin look.** Thin sheets with bright edges and fibres on black, 5-15 voxels thick at 8.64 um; the u16 surface volume shows propagation fringes at the
  face (air 23200, bright fringe 29400, dark fringe 19000, sheet interior about 24500). The ESRF volumes are homogeneous bands (air 56, papyrus 138).
- **`ultra norm` cannot measure them**: air and noise only; papyrus, blur and T_void are NaN (no voxel survives the papyrus erosion, no histogram valley).
- **Energy** 53-70 keV against 113-116 keV.

How a DLS scan is put on ultra's form (all `ultra` commands; Frag1's numbers):
1. `ultra resample --in <q2 store> --num 8 --den 3 --zero real --anchor A:eval,P:Q --target /vesuvius/ultra/norm --out .../ct/<sample>/volumes/dls-<keV>keV-8.640um.zarr`:
   box average by exactly 8/3 (3.24 um x 8/3 = 8.64 um, the evaluation voxel size; output voxel j covers source [8j/3, 8(j+1)/3)), and the **anchor level map**
   (decision A): the store's air A (ultra norm of an unmapped resample: 1.18) -> the evaluation scans' median air (56.63), and the no-ink face-profile peak P of
   `ultra audit` on an unmapped sample (109.94, infrared target) -> Q = the mean of the two ESRF fragments' peaks (126.18 at +2 for PHerc0343P, 127.25 at +3 for
   PHerc0500P2). Frag1: out = 0.6444 in + 55.87. `--num 1 --den 1` gives the native-size store with the same kind of map. `resample.json` in the store records
   the map; `metadata.json` holds the recipe window only so that `ultra norm` runs (it is not an export window and says so).
2. `ultra norm` on that store, then `ultra dlsnorm`: the scan JSON `ultra label` needs, with air and noise as measured and papyrus (138.01), T_void (69) set **by
   analogy** to the evaluation medians (decision B) and blur as given; the file's `derived` note says which value is which.
3. `ultra volpkg`: `.ppm` -> `tifxyz_raw` (one vertex per 20 canvas px, voxels of the resampled store), label and mask planes -> tif; `--rows A:B` cuts a piece of
   the sheet, `--super K` writes the label canvas K times finer (native-size samples: K = 4, a quarter voxel per px).
4. `ultra label`, `ultra audit` as for the ESRF fragments (docs/LABEL.md, "DLS fragments").

Names and guard: the store is `<sample>/volumes/dls-<keV>keV-<um>um.zarr`; that name (without `.zarr`) stands where an ESRF store has its 14-digit volume id (the
scan JSON's file name must contain it). `src/data.c` accepts a sample whose `source_url` is an ESRF 2025-2026 volume or `<one of the six sample names>/volumes/dls-...`;
no volume id is involved, because two of the six are not on record locally.

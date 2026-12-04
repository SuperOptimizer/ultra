# ultra register: fragment infrared labels onto a scan mesh

C port (`src/register.c`) of the fragir prototype `reg2d.py` + `warp_label.py` + `regmap.py` (`/vesuvius/ufsm/ufsm2/fragir/`).
It puts the published 2 um front-surface label canvas (`*_inklabels.png`, `*_mask.png`) on the canvas of the published
fine-scan mesh, then maps that mesh to the coarse scan through the published transform. The output has the same form as
the 0343P product: `inklabels_raw.tif` and `mask_raw.tif` (u8 0/255, one pixel per mesh-canvas pixel), `tifxyz_raw/`
(x, y, z float32 in coarse level-0 voxels, -1 = unset, `meta.json`), plus `report.txt` and `overlay.png`.

## Algorithm

1. **Render.** The fine mesh (tifxyz, scale s = 0.05) defines a canvas of H x W px, where H = round((gh - 1)/s) + 1.
   It is rendered through the fine-scan CT at "level 2" (one px per 4 x 4 canvas px). The sample for level-2 px (i, j) is
   at grid (4i + 1.5, 4j + 1.5)·s. It is valid when the bilinear vertex-valid mask is above 0.999. The point is bilinear
   in the grid. The CT is trilinear at ((p + 0.5)/2^L − 0.5) and clamped (`render_mesh.py`, t = 0).
2. **Canvas reference.** `layers/32.png` is 4 x 4 block-averaged and zeroed where the block-averaged mask is ≤ 127. This
   gives the prototype's `m_C.npy` except for 3 pixels.
3. **Start.** The prototype took a hand-given (dz, dx). Here the start is a whole-image NCC of the masked DoG images,
   pooled 32x, over every shift and 4 flips (none, v, u, both). The best flip is applied to canvas, label and mask.
4. **Tile NCC, coarse to fine** (`reg2d.py level`). Levels (pool P, tile T, stride, search ±W, DoG σ) are
   (8, 1024, 256, 40, 1), (4, 512, 128, 24, 1), (2, 256, 64, 16, 1) and (1, 128, 64, 10, 1.5); DoG σ − 5σ, zeroed off
   the data; tiles < 40% valid are skipped. The window is centred on the previous level's prediction; the masked NCC
   map is computed directly (same normalisation as `ncc_map`); the peak gets a parabolic sub-pixel step and a margin
   over the best value outside its 9 x 9 neighbourhood.
5. **Smooth map** (`smooth`). A tile is kept when its margin is > 0.03, ≥ 4 neighbours lie within rad (1200/600/400/300)
   and its shift is within tol (80/24/10/5 px) of their median. The prediction is a weighted local affine fit (Gaussian
   σ = rad/2, times NCC), or a weighted mean with < 6 weights > 1e-3. A 1e-9 ridge replaces lstsq's minimum norm when
   the tiles are collinear.
6. **Dense map and inverse.** (dz, dx) on a 16-px canvas grid, inverted on a 16-px mesh grid by 12 fixed-point steps.
7. **Warp** (`warp_label.py`). Each mesh-canvas px maps to a label-canvas px. Label: bilinear, > 127. Mask: nearest,
   > 127, kept only inside the matched-tile support (128-px squares about kept tiles, closed by a 24-px diamond; equals
   scipy `binary_closing` with outside = 0, checked on the prototype's tiles) and the mesh-valid grid eroded by one
   vertex. Ink is ANDed with the mask.
8. **Coarse mesh** (`regmap.py`). For every valid vertex m, p = T m − D(p) with 8 fixed-point steps (T from
   `transform.json`, D trilinear in `field.f32`, clamped). The canvas grid is unchanged, so the labels are not resampled.

## Conventions

Canvas px (r, c) = row, column; grid vertex (i, j) ↔ canvas (i/s, j/s); level-2 px k covers canvas px 4k..4k+3 (centre
4k + 1.5). tifxyz and transforms: level-0 voxels (x, y, z), voxel centres on integers; CT boxes are (z, y, x).
The map: mesh = canvas + (dz, dx) in level-2 px, dz along rows (v), dx along columns (u).

## CT input (assumed format; swap point for zarr.c)

`--ct BOX.json` holds `{"raw": PATH, "lo": [z, y, x], "n": [nz, ny, nx], "level": L}`: a u8 C-order (z, y, x) raw of
that box of the fine scan at level L (the prototype's `crop_L2.json` shape). Only `ct_open` / `ct_at` read it; a zarr
reader replaces those two functions. If the json is missing, `ultra register` prints the box it needs (level 2,
rendered bbox ± 24 voxels, `verify.py`'s rule). Both raws were cut with the prototype's tool (data preparation only):
- 0343P: the existing `/vesuvius/ufsm/ufsm2/fragir/src/PHerc0343P-2.215um-111keV/ct_L2_PHerc0343P-2.215um-111keV.raw`
  (3,611,614,560 B, matches the computed box).
- 0500P2 (27.4 GB, 39 s): `CUDA_VISIBLE_DEVICES= /vesuvius/ufsm/unrollrun/bin/ufsm.ef7cf27c read /vesuvius/nas/volcomp/PHerc0500P2/volumes 20250526151718-2.215um-0.4m-111keV-masked.zarr/2 614 1735 580 6302 1284 3381 /vesuvius/ultra/fragir/PHerc0500P2-9.362um-113keV/ct_L2_2.215um.raw`

## Commands

```
F=/vesuvius/nas/fragments/PHerc0343P/paths/2um_front_surface; O=/vesuvius/ufsm/ufsm2/fragir/od
build/ultra register --label $F/343P_inklabels.png --mask $F/343P_mask.png --ref $F/layers/32.png \
  --mesh $O/PHerc0343P/segments/20250511003658-tifxyz/mesh/20250511003658-on-20260304131111-2.215um.tifxyz --mesh-um 2.215 \
  --ct /vesuvius/ultra/fragir/PHerc0343P-8.64um-116keV/ct_L2_2.215um.json \
  --xform /vesuvius/nas/volcomp/PHerc0343P/transforms/20260304131111_to_20250521134555 --um 8.64 \
  --out /vesuvius/ultra/fragir/PHerc0343P-8.64um-116keV                                     # 11 s, 32 threads
F=/vesuvius/nas/fragments/PHerc0500P2/paths/2um_front_surface
build/ultra register --label $F/500P2_inklabels.png --mask $F/500P2_mask.png --ref $F/layers/32.png \
  --mesh $O/PHerc0500P2/segments/20250628074500-500P2_front/mesh/20250628074500-on-20250526151718-2.215um.tifxyz --mesh-um 2.215 \
  --ct /vesuvius/ultra/fragir/PHerc0500P2-9.362um-113keV/ct_L2_2.215um.json \
  --xform /vesuvius/nas/volcomp/PHerc0500P2/transforms/20250526151718_to_20250820143440 --um 9.362 \
  --out /vesuvius/ultra/fragir/PHerc0500P2-9.362um-113keV                                   # 33 s, 13.7 GB RSS
```
Without `--xform` and `--um`, the output stays on the fine mesh.

**Acceptance gate** (`reg_gate`, test `reggate`). A registration is refused (exit 3; label and mask written as `*_rejected.tif`, no
`inklabels_raw` / `mask_raw` / `tifxyz_raw`; an earlier run's outputs are removed at the start of every run) unless start NCC >= 0.615, the
start NCC >= 2.76 x the best other flip's, pool-1 kept tiles >= 694 / 1064 of matched, check NCC(DoG) p50 at best shift >= 0.522 and kept-tile
residual p90 <= 27.7 um: the worse of the 0343P and 0500P2 registrations on each measure (both pass; the 0343P run with layer 05 as the
reference, which the old code accepted with 90 of 1052 tiles kept, is refused on all five). `--accept-low 1` writes the outputs anyway and
records it in `tifxyz_raw/meta.json` as `registration_gate`.

## Validation (PHerc0343P 8.64 um, against `/vesuvius/ufsm/ufsm2/fragir/src/PHerc0343P-8.64um-116keV/`)

| | ultra vs Python product |
|---|---|
| render vs prototype `m_R.npy` | max abs diff 7.6e-6 (identical) |
| tifxyz_raw x, y, z | bit-identical; same valid set |
| tiles kept at pool 1 | 694 vs 694; 692 in common; shift diff p50 0.002, p90 0.005, max 0.33 level-2 px |
| inklabels_raw | 99.999% pixels agree; IoU 0.9997 (580 / 470 px only one side) |
| mask_raw | 99.741% agree; IoU 0.9946 (143,640 / 134,303 px only one side) |

**Why they differ.** Two tiles on each side sit on the keep thresholds (margins 0.035 to 0.041 against 0.03; shift
against tol 5 px); tiny numeric differences flip them, and each adds or removes a 128-px (0.28 mm) square of
matched-tile support near the canvas top edge. The start differs (automatic here, by hand in the prototype) but the
levels converge to the same tiles. The comparison numbers came from a scratch numpy/PIL script, not from the product.

Quality, from `report.txt` (the same numbers describe the Python product, because the maps agree):

| | 0343P | 0500P2 |
|---|---|---|
| kept tiles at pool 1 / tried | 694 / 1064 | 3156 / 3790 |
| kept-tile residual to the smooth map, p50 / p90 | 12.8 / 27.7 um | 8.5 / 21.6 um |
| check: render vs warped layer 32, 96-px tiles, NCC(DoG) at 0 shift p50 | 0.413 (best 0.522) | 0.637 (best 0.682) |
| check: best shift within ±6 px, p50 / p90; share within 1 px | 12.5 / 47.7 um; 39% | 8.9 / 31.9 um; 65% |
| published mask / ink → kept on the mesh | 333.4 / 19.5 → 253.0 / 15.3 mm² | 1205.6 / 80.0 → 1108.9 / 77.5 mm² |

**PHerc0500P2** (`/vesuvius/ultra/fragir/PHerc0500P2-9.362um-113keV/`): no input was missing (fine 2.215 um mesh,
transform, canvases and CT all on disk or the NAS). The output bbox is within 14 voxels of the independent published
`...-on-20250820143440-9.362um.tifxyz` bbox (different grid). The transform's README certifies p50 0.057 / p90 0.16
coarse voxels. `overlay.png`: label edges (255) over the level-2 CT render (0..200, dimmed outside the mask).

## Label pixel size (the 2.215 um assumption)

- **No metadata gives it.** The PNGs carry only `dpi 72.009`; `2um_front_surface` has no README; the name says "2um".
- **It does not matter for the outputs.** Labels are resampled onto the mesh canvas, so the output's `label_px_um` is
  the mesh canvas px: from the mesh's 3-D edge lengths 2.236 / 2.211 um (u / v) for 0343P, 2.212 / 2.209 um for 0500P2.
- **Measured.** The global affine canvas → mesh fitted to the kept tiles: 0343P [[0.964 −0.033] [0.027 0.961]], area
  scale 0.963, so a label px ≈ **2.14 um**; 0500P2 [[0.971 −0.002] [0.003 1.031]], area 1.001, ≈ **2.21 um** on average
  but ±3% anisotropic. The 3 to 4% stretches are flattening differences the smooth map absorbs; nothing supports a
  canvas scale other than about 2.2 um. Only the report's mm² figures for the published canvas use 2.215 um.

## Known weaknesses

- **Smoothing bias** (inherited). The local affine has σ = 150 level-2 px (1.3 mm), so curvature at that scale biases
  the map: with a 12-px, 1400-px-period synthetic warp the tiles were exact to ±0.5 px but the map was off by 2.5 px.
  The test uses 6000 / 5000-px periods and recovers the warp to p90 0.36 px.
- **Weak 0343P check.** NCC 0.41, best shift within 1 px in only 39% of tiles. Layer 32 is not exactly the render
  depth (t = 0) and the flattenings differ, so the check bounds misregistration from above rather than measuring it.
- **Lost mask.** The matched-tile support drops 24% of the 0343P mask and 8% of 0500P2's; unmatched regions are unlabelled.
- **Coarse alignment unchecked here**: only as good as the published transform (a coarse render needs ~21 GB of 9.362 um CT).
- No 90° rotations in the flip search; no `ref_L2.tif` or mirrored `tifxyz/` (`mirror.py`); TIFFs must stay < 4 GB.

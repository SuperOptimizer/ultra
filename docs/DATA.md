# Data survey

Surveyed 2026-12-01 with anonymous HTTPS GETs (User-Agent `curl`).
Bucket base `B` = https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/ (S3 listings and object GETs).
Scan/volume properties (pixel size, energy, license) come from `metadata.min.json` (gzip on the wire). Zarr `.zattrs` carry no voxel size or energy.
Dimension_separator is `/` everywhere. Fill_value is 0 everywhere. Order is C everywhere.

## 1. Grand Prize / evaluation volumes (13 + 1 extra)

Common to all rows: zarr_format 2. Root `.zgroup` = `{"zarr_format":2}`. Root `.zattrs` = multiscales v0.4, axes z,y,x, levels `"0".."5"` with scale 1,2,4,8,16,32. Level-0 `.zarray`: dtype `|u1` (uint8), compressor `null`, chunks `[128,128,128]`, fill 0. Level-0 `0/.zattrs` is NOT FOUND. Interior chunk HEAD (`0/80/32/32` of PHerc0125) = 200. Corner chunk `0/0/0/0` = 404, consistent with an omitted all-fill chunk (not investigated further).

Reserved range = `z >= ceil(2*Z/3)`. The ceil rounding is our assumption, not a published rule.

**The reserved switch** (2026-12-02, the whole-task phase: one model for the whole Grand Prize task; the rule applies when specialising to 3D
ink). cfg key `reserved allow | refuse`, training's default `allow`; without a cfg every process is `refuse`, and tools other than training
(norm, eq, band, xfer, fetch) stay `refuse` unless their caller sets the mode (`data_reserved_set`). Under `refuse` the guards refuse as
before (`data_guard`, `norm_z_limit`, `norm_read`, the SSL loader's limits). Under `allow` nothing is refused, and whatever `refuse` would have
refused in training data marks the run: a training sample reaching a reserved range, a training sample whose attributes (or their `teacher`
object) say `"saw_reserved": true`, a read past `norm_z_reserved`, an SSL draw or pair read past the volume's refuse limit (GP partner
limits included). An evaluation sample is taken unmarked (running on reserved regions is allowed). The run prints `RESERVED REGIONS ALLOWED`
on stdout and as a `reserved` event in metrics.jsonl (`reserved_begin`). The flag `saw_reserved` goes into every checkpoint header
(`saw_reserved 0|1`; `ultra train --manifest` prints it) and into run.json (`mon_reserved` after each checkpoint), and it carries over
from an init or resume checkpoint. Under `refuse` a run refuses an init / resume checkpoint with `saw_reserved 1` and any sample whose
attributes say saw_reserved. A store written by a run should copy the flag into its attributes. Tests: `reserved`, `cfg`, `mon_reserved`,
`train_reserved`, `trainprov` (init: refused under refuse, the flag carried under allow).

The sample guard checks what a sample reads, not only its `source_url` (`guard_reads` in data.c, since 2026-12-04): the ct link's target
(or the URL `ct_open` falls back to), `ct_url`, the soft array read, `soft_url`, `soft_tab_url` and the table links, each against a box
that also holds where `ct_origin` and the arrays' shape put the sample; a `box_level0` that disagrees with `ct_origin` and the shape (a
stale box after a re-link) is refused in either mode. Test: `guard`.

**Size-only matches** (norm.c `eval_index`). A store whose path names none of the 13 prize scrolls is still matched to one by its z size
(within 1 at its level), so that a renamed copy of a prize volume stays guarded. Since 2026-12-02 a size-only match that carries a 14-digit
volume id which is none of the listed ones (the 13 GP volumes and PHerc1203's 20260319130212) is taken as another scroll's scan and gets its
own z. Scans this changes on the desk corpus: PHerc0139 20251107132835 (pag0) and 20251107135911 (pag50), z 20961 = PHerc1545's, which were
cut at 13974 before (the conservative loss noted in section 8) and are now whole. Why it cannot weaken the rule: a scan of a prize scroll
names that scroll in its path (volcomp `<scroll>/volumes/`, ufsm `v2/ct/<scroll>/`, the local copy `<scroll>/`), so it is matched by name,
never by size, and there the rule is unchanged: a listed volume keeps its table limit, PHerc1203's registered 2.403 um scan its own, and any
other (unregistered) scan of a prize scroll is refused whole (`data_reserved_hit` and `norm_z_reserved` both give limit 0) under `refuse`. A
size match without any id (a renamed or cropped copy) is still the prize volume. A partner joined by a record to a GP scan has the GP plane
carried through the record (section 8, `gp_limits`), but only once it is listed; unlisted it stays refused whole. Test `reserved`: an
unregistered other scan of PHerc0125 is refused by the table and has norm limit 0; PHerc1203's 2.403 um scan keeps 10092; PHerc0139 pag0 at
20961 is whole; an id-less 20961 is PHerc1545's 13974.

| # | PHerc | volume id | px um / keV | Z,Y,X (level 0) | reserved z >= | volume URL (B + path) |
|---|---|---|---|---|---|---|
| 1 | 0125 | 20250821151825 | 9.362 / 113 | 20840, 8387, 8387 | 13894 | B + `PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr/` |
| 2 | 0191 | 20250821151635 | 9.362 / 113 | 18977, 8387, 8387 | 12652 | B + `PHerc0191/volumes/20250821151635-9.362um-1.2m-113keV-masked.zarr/` |
| 3 | 0211 | 20250821151803 | 9.362 / 113 | 19416, 7948, 7948 | 12944 | B + `PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/` |
| 4 | 0257 | 20250821151750 | 9.362 / 113 | 18872, 8388, 8388 | 12582 | B + `PHerc0257/volumes/20250821151750-9.362um-1.2m-113keV-masked.zarr/` |
| 5 | 0358 | 20250821151737 | 9.362 / 113 | 14744, 7783, 7783 | 9830 | B + `PHerc0358/volumes/20250821151737-9.362um-1.2m-113keV-masked.zarr/` |
| 6 | 0813 | 20250821151723 | 9.362 / 113 | 16993, 7947, 7947 | 11329 | B + `PHerc0813/volumes/20250821151723-9.362um-1.2m-113keV-masked.zarr/` |
| 7 | 0826 | 20250821151701 | 9.362 / 113 | 16920, 8169, 8169 | 11280 | B + `PHerc0826/volumes/20250821151701-9.362um-1.2m-113keV-masked.zarr/` |
| 8 | 1203 | 20250820131727 | 9.362 / 113 | 18977, 6844, 6844 | 12652 | B + `PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/` |
| 9 | 1545 | 20250821151648 | 9.362 / 113 | 20961, 7506, 7506 | 13974 | B + `PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr/` |
| 10 | 0268 | 20251110183117 | 8.640 / 116 | 14833, 12145, 12145 | 9889 | B + `PHerc0268/volumes/20251110183117-8.640um-1.2m-116keV-masked.zarr/` |
| 11 | 0800 | 20250521135224 | 8.640 / 116 | 24298, 9867, 9867 | 16199 | B + `PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr/` |
| 12 | 1218 | 20250521120456 | 8.640 / 116 | 23247, 7593, 7593 | 15498 | B + `PHerc1218/volumes/20250521120456-8.640um-1.2m-116keV-masked.zarr/` |
| 13 | 1447 | 20250521151220 | 8.640 / 116 | 24297, 8343, 8343 | 16198 | B + `PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/` |
| x | 1203 | 20260319130212 | 2.403 / 77 | 15137, 26493, 26493 | 10092 | B + `PHerc1203/volumes/20260319130212-2.403um-0.2m-77keV-masked.zarr/` (not GP; 2.403 um) |

Notes:
- The metadata for PHerc1203 lists two volumes. The 9.362 um one (row 8) is the GP-scale volume the task names.
- Pyramid levels: 6 (`0`..`5`) for every row.
- Scan license in metadata for these scans: CC BY-NC 4.0.
- Level-0 `.zarray` URL pattern: `B + <volume>/0/.zarray`. Root attrs: `B + <volume>/.zattrs`.

## 2. Fragment volumes

All rows: dtype `|u1`, compressor `null`, chunks `[128,128,128]`, dimension_separator `/`, fill 0, 6 pyramid levels (`0`..`5`), root `.zgroup`/`.zattrs` present (NOT probed beyond level-0 `.zarray`).

| # | sample | volume id | px um / keV | Z,Y,X (level 0) | volume URL (B + path) |
|---|---|---|---|---|---|
| F1 | PHerc0343P | 20260304131111 | 2.215 / 111 | 20714, 13155, 13155 | B + `PHerc0343P/volumes/20260304131111-2.215um-0.4m-111keV-masked.zarr/` |
| F2 | PHerc0343P | 20250521134555 | 8.640 / 116 | 5398, 5057, 5057 | B + `PHerc0343P/volumes/20250521134555-8.640um-1.2m-116keV-masked.zarr/` |
| F3 | PHerc0500P2 | 20250526151718 | 2.215 / 111 | 28096, 18209, 18209 | B + `PHerc0500P2/volumes/20250526151718-2.215um-0.4m-111keV-masked.zarr/` |
| F4 | PHerc0500P2 | 20250528085330 | 4.317 / 111 | 15838, 9423, 9423 | B + `PHerc0500P2/volumes/20250528085330-4.317um-1.2m-111keV-masked.zarr/` |
| F5 | PHerc0500P2 | 20250820143440 | 9.362 / 113 | 7057, 4196, 4196 | B + `PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr/` |
| F6 | PHerc0009B | 20250521125136 | 8.640 / 116 | 9598, 7837, 7837 | B + `PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr/` |
| F7 | PHerc0009B | 20250820154339 | 2.401 / 77 | 29112, 28259, 28259 | B + `PHerc0009B/volumes/20250820154339-2.401um-0.3m-77keV-masked.zarr/` |
| F8 | PHerc0009B | 20260319104112 | 2.401 / 77 | 29112, 28259, 28259 | B + `PHerc0009B/volumes/20260319104112-2.401um-0.3m-77keV-masked.zarr/` |
| F9 | PHerc0841 | 20250821151531 | 9.366 / 113 | 19400, 7703, 7703 | B + `PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/` |
| F10 | PHerc0841 | 20260319124803 | 2.403 / 77 | 15121, 30469, 30469 | B + `PHerc0841/volumes/20260319124803-2.403um-0.2m-77keV-masked.zarr/` |

Other findings:
- PHerc0841 is 9.366 um in the data, not 9.36 um.
- PHerc0500P2 also has 0.500 um and 0.550 um volumes in the bucket (not requested).
- PHerc0009B has no 4.317 um or 2.215 um volume.

### Frag1-6 (ash2txt names, not bucket)

The bucket has no `Frag1..6` prefixes. The metadata has no volumes for these six samples, but their sample prefixes exist in the bucket with `photos/` only. Ash2txt maps them as follows:

| Frag | sample | ash volpkg URL | volumes_zarr (ash) |
|---|---|---|---|
| Frag1 | PHercParis2Fr47 | https://dl.ash2txt.org/fragments/Frag1/PHercParis2Fr47.volpkg/ | `54keV_3.24um_.zarr/`, `88keV_3.24um_.zarr/` |
| Frag2 | PHercParis2Fr143 | https://dl.ash2txt.org/fragments/Frag2/PHercParis2Fr143.volpkg/ | `54keV_3.24um_.zarr/`, `88keV_3.24um_.zarr/` |
| Frag3 | PHercParis1Fr34 | https://dl.ash2txt.org/fragments/Frag3/PHercParis1Fr34.volpkg/ | `54keV_3.24um_.zarr/`, `88keV_3.24um_.zarr/` |
| Frag4 | PHercParis1Fr39 | https://dl.ash2txt.org/fragments/Frag4/PHercParis1Fr39.volpkg/ | `54keV_3.24um_.zarr/`, `88keV_3.24um_.zarr/` |
| Frag5 | PHerc1667Cr1Fr3 | https://dl.ash2txt.org/fragments/Frag5/PHerc1667Cr1Fr3.volpkg/ | `70keV_3.24um_.zarr/`, `70keV_7.91um_.zarr/` |
| Frag6 | PHerc51Cr4Fr8 | https://dl.ash2txt.org/fragments/Frag6/PHerc51Cr4Fr8.volpkg/ | `53keV_3.24um_.zarr/`, `53keV_7.91um_.zarr/`, `70keV_3.24um_.zarr/`, `88keV_3.24um_.zarr/` |

Each volpkg also holds `config.json` (`{"materialthickness":150.0,"name":...,"version":7}` for Frag1; no pixel size in it). Zarr dimensions of the Frag volumes were not probed.

### Fragment segments, meshes, labels, masks, IR

Pixel sizes for segments/meshes are not stated in the metadata.

| sample | segments / meshes | ink labels (GT) | mask | photo | IR / multispectral |
|---|---|---|---|---|---|
| PHerc0343P | 8 segments in metadata (tifxyz, obj, obj-flattened, obj-normalized, tifxyz-transformed). e.g. B + `PHerc0343P/segments/20250511003658-tifxyz/` | NOT FOUND in metadata. Bucket scan timed out (60k keys). | NOT FOUND | B + `PHerc0343P/photos/PHerc0343P_photo.jpg` | https://dl.ash2txt.org/fragments/PHerc0343P/multispectral/ (17 JPGs, 420-940 nm bands, plus `PHerc.343Cass.24_PSC.tif`) |
| PHerc0500P2 | 46 segments in metadata (e.g. B + `PHerc0500P2/segments/20250628074500-500P2_front/`) | NOT FOUND in metadata; bucket scan not run | NOT FOUND | B + `PHerc0500P2/photos/PHerc0500P2_photo.jpg` | https://dl.ash2txt.org/fragments/PHerc0500P2/multispectral/ |
| PHerc0009B | 19 segments in metadata; `segments/raw/` and `mesh/`. | B + `PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/ink-labels/2.401um-volume-20250820154339/20260918/inklabels.zarr/` (found by full paginated scan; other ink-labels folders may exist) | B + `PHerc0009B/photos/PHerc0009B_mask.png` (31,850 B) | B + `PHerc0009B/photos/PHerc0009B_photo.jpg` (5,516,995 B) | https://dl.ash2txt.org/fragments/PHerc0009B/multispectral/ (17 JPGs + `PHerc.9b%20BCass.1_PSC.tif`) |
| PHerc0841 | 3 segments in metadata. e.g. B + `PHerc0841/segments/20260220213127-w00/` (has `mesh/`, `surface-volumes/`, `ink-detection/`) | B + `PHerc0841/segments/20260220213127-w00/ink-labels/2.403um-volume-20260319124803/20260918/inklabels.zarr/` (levels 0-3 seen in listing) | B + `PHerc0841/photos/PHerc0841_mask.png` (38,534 B) | B + `PHerc0841/photos/PHerc0841_photo.jpg` (23,953,041 B) | NOT FOUND (not on ash2txt; bucket has photo only) |
| Frag1-6 | see above | NOT SURVEYED | NOT SURVEYED | NOT SURVEYED | NOT SURVEYED |

Ash2txt fragments index (https://dl.ash2txt.org/fragments/): `Frag1/`..`Frag6/`, `PHerc0009B/`, `PHerc0343P/`, `PHerc0500P2/`. PHerc0841 is NOT FOUND there.

## 3. Published 3D ink prediction zarr (format reference)

Store: `B + PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-20260428123845-v3-78k-fullsup.zarr/`

Second store in the same folder: `.../20260411134726-ink3d-20260926084000-student-v12A-25000-c7766be9-L1.zarr/`. Its level-0 `.zarray` shape is `[37892,16347,16347]`, chunks 256, blosc zstd clevel 5 shuffle 0; its root `.zattrs` has 5 pyramid levels (not 6); its `0/.zattrs` is `{}`.

Files of the first store: `.zattrs`, `.zgroup`, `0/.zarray`, chunks under `0/Z/Y/X` (HTTP 200 for `0/10/100/28`). `0/.zattrs` is NOT FOUND.

`.zgroup`:
```
{"zarr_format": 2}
```

`0/.zarray` (verbatim values):
```
{"chunks":[256,256,256],"compressor":{"blocksize":0,"clevel":1,"cname":"zstd","id":"blosc","shuffle":1},"dtype":"|u1","fill_value":0,"filters":null,"order":"C","shape":[75784,32693,32693],"zarr_format":2,"dimension_separator":"/"}
```

Root `.zattrs` (multiscales, verbatim structure):
```
{"multiscales":[{"axes":[{"name":"z","type":"space"},{"name":"y","type":"space"},{"name":"x","type":"space"}],
 "datasets":[{"coordinateTransformations":[{"scale":[1.0,1.0,1.0],"type":"scale"}],"path":"0"},
             {"coordinateTransformations":[{"scale":[2.0,2.0,2.0],"type":"scale"}],"path":"1"},
             {"coordinateTransformations":[{"scale":[4.0,4.0,4.0],"type":"scale"}],"path":"2"},
             {"coordinateTransformations":[{"scale":[8.0,8.0,8.0],"type":"scale"}],"path":"3"},
             {"coordinateTransformations":[{"scale":[16.0,16.0,16.0],"type":"scale"}],"path":"4"},
             {"coordinateTransformations":[{"scale":[32.0,32.0,32.0],"type":"scale"}],"path":"5"}],
 "name":"/","version":"0.4"}]}
```

Note the difference from the GP volumes: the ink-3d store uses chunks 256 and blosc/zstd, not chunks 128 and null compression.

## 4. Local copies (read-only ls/find)

Volumes under `/vesuvius/nas/volcomp/` (directories; zarr sizes not measured because `du` over the 431 GB NAS was too slow):
- `PHerc0343P/volumes/`: `20250521134555-8.640um-1.2m-116keV-masked.zarr`, `20260304131111-2.215um-0.4m-111keV-masked.zarr`
- `PHerc0500P2/volumes/`: `20250526151718-2.215um-0.4m-111keV-masked.zarr`, `20250528085330-4.317um-1.2m-111keV-masked.zarr`, `20250820143440-9.362um-1.2m-113keV-masked.zarr`, `20250821110041-0.500um-masked.zarr`, `20250821110041-0.550um-0.1m-65keV-masked.zarr`
- `PHerc0009B/volumes/`: `20250521125136-8.640um-1.2m-116keV-masked.zarr`, `20250820154339-2.401um-0.3m-77keV-masked.zarr`, `20260319104112-2.401um-0.3m-77keV-masked.zarr`
- `PHerc0841/volumes/`: `20250821151531-9.366um-1.2m-113keV-masked.zarr`, `20260319124803-2.403um-0.2m-77keV-masked.zarr`
- `PHerc0009B`, `PHerc0841`, `PHerc0343P`, `PHerc0500P2` also have `segments/`, `transforms/`, `representations/` (not listed).

Under `/vesuvius/nas/fragments/`:
- `PHerc0343P/`: `LICENSE.txt`, `cases/`, `multispectral/` (17 JPGs, about 17-19 MB each, plus `PHerc.343Cass.24_PSC.tif` 150,406,800 B), `paths/2um_front_surface/`
- `PHerc0500P2/`: `LICENSE.txt`, `cases/`, `multispectral/`, `paths/` (`2um_front_surface/`, `front_ray_casting/`)
- `PHerc0009B/`: `LICENSE.txt`, `cases/`, `multispectral/`
- `Frag1/PHercParis2Fr47.volpkg/`, `Frag2/PHercParis2Fr143.volpkg/`, `Frag3/PHercParis1Fr34.volpkg/`, `Frag4/PHercParis1Fr39.volpkg/`, `Frag5/PHerc1667Cr1Fr3.volpkg/`, `Frag6/PHerc51Cr4Fr8.volpkg/` (one volpkg each)
- `photos/` holds one directory per sample (`PHercParis2Fr47`, `PHerc0009B`, `PHerc0343P`, `PHerc0500P2`, `PHerc1667Cr1Fr3`, `PHerc51Cr4Fr8`, `PHercParis1Fr34`, `PHercParis1Fr39`, `PHercParis2Fr143`); their contents were not listed.
- `volcomp/`: `PHerc1667Cr1Fr3`, `PHerc51Cr4Fr8`, `PHercParis1Fr34`, `PHercParis1Fr39`, `PHercParis2Fr143`, `PHercParis2Fr47`
- No PHerc0841 under `nas2/fragments/`; it is only under `nas2/volcomp/`.

Under `/vesuvius/ufsm/ufsm2/fragir/`: no fragment volumes. `p343/` holds derived arrays (`crop_L2.raw` 8,599,500,000 B, `fine_L4.raw` 877,141,055 B, `mesh_fine_L2.npy` 241,200,128 B, and others). `p500/` is empty.

## 5. Not found / not checked

- `Frag1..6` zarr volumes in the bucket: NOT FOUND (only ash2txt volpkgs).
- PHerc0841 IR/multispectral: NOT FOUND.
- PHerc0343P, PHerc0500P2 ink-label (GT) files in the bucket: NOT FOUND in metadata; the bucket listing scan was not completed.
- Pixel sizes for tifxyz segments and for the ash2txt multispectral JPGs: not stated anywhere surveyed.
- Metadata for PHerc0841 lists the 9.366 um volume and 2.403 um volume only.

## 6. Training targets, sampler and evaluation (`src/data.c`, `src/train.c`, `src/eval.c`)

Only ESRF BM18 2025-2026 volumes are accepted: a sample's `source_url` must name `/volumes/2025...` or `/volumes/2026...` (the DLS
scans, Frag1-6 and PHerc0172 7.91 um, are refused). The evaluation guard (the 13 scrolls' reserved z ranges above) refuses any sample
whose box reaches a reserved range.

**Targets (NETSPEC 4).** Every voxel has a kind. The values come from the sample's attributes, not the configuration: `void_below`
(T_void), `void_radius` (R_void) and `scan_*` from `ultra label --norm` / `ultra target` (the scan's `ultra norm` measurement,
docs/LABEL.md), `band` from `ultra audit`.

| kind | rule (first match) | S | weight |
|---|---|---|---|
| ignored | CT 0 (the mask; also everything outside the sample's box) | – (written as 7) | 0 |
| labelled band | ink ≠ 128 and dep − 128 in [4 band_lo − 2, 4 band_hi + 1] | {ink} or {papyrus} | class weight |
| void | CT < T_void and squared distance to the nearest material voxel (CT ≥ T_void) > R_void² | {void} | class weight |
| ignored | CT < T_void within R_void of material (the ring at every face, labelled or not) | – (7) | 0 |
| other material | CT ≥ T_void | {papyrus, ink} | class weight |

- The distance is the exact Euclidean distance, by a separable squared-distance transform truncated at (R_void + 1)², computed per
  window on the window's box padded by R_void on every side (the same kinds as over the whole sample: only distances ≤ R_void² decide).
- **T_void** is the scan's air/papyrus valley (rounded); **R_void** = ceil(blur · z) with 1 − Φ(z) = noise / (papyrus − air), all the
  scan's measured values: the distance from material beyond which the blurred edge adds less than the noise. PHerc0343P: T_void 72,
  R_void 2 (blur 0.775, noise 0.434, papyrus − air 83.2); PHerc0500P2: T_void 69, R_void 2 (0.642, 0.351, 82.2). Before: 80 and 2.
- **Class weights**: inverse frequency of the four supervised kinds (void, papyrus, ink, other material) among the training-zone
  voxels of all samples; the rarest kind gets 255. In a window the u8 weight is the class weight dithered to an integer with a
  per-voxel hash of (seed, window index): unbiased. The weights, T_void, R_void, the band, the scan levels and the augmentation ranges
  go into the checkpoint header (`class_weight`, `target`, `augment` lines).

**Memory: windows on demand, one cached streaming pass.** `data_open` holds no voxel arrays. A window is read from the sample's `ct`,
`ink`, `dep` zarr arrays when it is drawn (RAM chunk cache capped at 512 MiB) and its kinds are computed then. What needs the whole
sample (the labelled box, kind counts per 32³ block for the class weights and the draw
table, the evaluation tiles) comes from a streaming pass (64-plane slabs, about 1.3 GB at PHerc0500P2's width) whose result is written
beside the sample (`X.zarr` → `X.sampler`, 3.3 MB and 16.8 MB for the two fragments; a sample opened as a test sample has its own
`X.test.sampler`, so that training and test runs do not rebuild each other's). The cache is keyed by the CRC of `.zattrs` (T_void, R_void, band, everything
`ultra label` wrote), the name, size and mtime of every file of the three arrays, the split mode, the evaluation crop and a format
number; any change rebuilds it (a `soft` array is a fourth array of the key; an array that is a link is followed to its files). Before any allocation `data_open` reads MemAvailable from /proc/meminfo and what the process's control group still allows (cgroup v2:
the least `memory.max` − `memory.current` from its own group up to the root) and refuses (message, exit 1)
when its estimate of the data side (per loader a padded box and a window, the windows in flight, the chunk cache, 1 GiB of tables)
would leave less than 16 GB available.

Windows are identical to the earlier whole-array code (proved before it was deleted, `/usr/bin/time -v`, T_void 80): CRCs of ct, set
and weight of training windows 0..23 at 512³ and 1000..1399 at 96³, of ct, kind, ink and dep of every earlier evaluation tile, the kind
counts and the hold-out of that time, per sample: all identical for both samples.

| | before (whole arrays) | after (on demand) |
|---|---|---|
| open PHerc0343P alone | 13.0 GB peak RSS | 2.8 GB; streaming pass 20-26 s (once), then 0.1 s |
| open PHerc0500P2 alone | 53.3 GB | 2.9 GB; streaming pass 146-189 s (once) |
| `ultra windows --count 64`, both | 63 GB, 204 s to open | 3.3 GB, 166 s with both passes; 1.8 GB, 0.1 s from the cache; first window 1 s later, 2-3 s per 512³ window on one thread with the machine at load ~35 |
| training data side, 4 loaders, 16 windows of 512³ | – | 5.5 GB peak, about 1.1 s per window |

**Split (2026-12-01: no hold-out inside a sample).** The split is the cfg's. A `sample PATH train` line is trained on over its whole labelled extent; a
`sample PATH test` line is evaluated whole and never trained on (its CT is not drawn either). There is no held-out block inside a training sample any more
(user: "we dont really need holdouts for the fragments we need as much training data from them as possible"); before, each training sample lost the 15 % of
its labelled extent along its longest axis that held the most ink plus 160 guard voxels on either side (29-35 % of the long axis of the Frag1 pieces, 68 % of
PHerc0343P's ink labels). A cfg without a `test` line has no in-run evaluation (no eval.tsv rows; not an error) and `ultra eval` on it says so. The sampler cache
key carries the split mode (2), so caches written under the old rule are rebuilt.

**Sampler.** One window size, 512³ (`WIN`; tests pass smaller multiples of 32). Window i is a pure function of (seed, i): a 32³ block of
the training zones is drawn with probability proportional to its weight mass (the sum of the class weights of its voxels, all samples
together), the window is placed uniformly among the positions that contain that block, and one of the 48 cube symmetries (6 axis
permutations × 8 flips) is applied. Outside the sample's box the window is 0 (mask). Windows are made by `loader_*` threads ahead of the
training loop, in order, one window ahead per loader.

**Intensity augmentation** (training ct only, from the window's random stream; ranges: min..max over the 39 ESRF scans, docs/NORM.md
"Ranges for augmentation"; in the checkpoint header line `augment`):
- Drift: two linear ramps across the window, centred on it. Radial: along a random direction, air moves by a draw from −15.46..5.899
  and papyrus by one from −16.41..21.81 per window side. z: along the output axis that was the sample's z, air −25.98..42.26, papyrus
  −19.11..9.882. Grey values between the scan's air and papyrus levels move by the interpolated amount (clamped outside). These are
  whole-scan changes put across one window: upper bounds, as NORM.md says of them.
- Blur: a Gaussian bringing the scan's edge sigma up to a total drawn from 0.578..1.332 voxels (none if the scan already has more),
  normalised over non-mask voxels so the mask does not darken its neighbours.
- Noise: white Gaussian noise bringing the noise sigma up to a total drawn from 0.351..1.021.
- Rounded once; 0 (mask) stays 0, a real voxel never becomes 0. No stitching-band augmentation (none was found in the data).

**Evaluation (`ultra eval`, and every `eval_every` steps into `eval.tsv`).** Tiles of the inference crop (NETSPEC 5: 2.5 mm, the largest
multiple of 8 voxels within it: 288 at 8.64 µm, 264 at 9.362 µm, zero-padded to the 288 window; never larger than the training window)
on a non-overlapping grid over the labelled box of every test sample, kept when they contain labelled band
voxels (67 tiles on the two fragments). Reported: AUC and AP of p_ink, ink against papyrus over the labelled band voxels; the mean p_ink
by depth below the face for ink and no-ink labels (−6 .. +12, the audit's bins); in void voxels, the mean p_ink and the share of the
p_ink mass (over all non-mask voxels of the block) that lies in void. The stride-0.75 tent blending of inference is not applied here.
The voxels are ranked by the net's two output bytes (p_ink against p_papyrus, the order of the prior-corrected p_ink at any prior; ties
only where the ratio is equal), not by the corrected byte's 256 bins (since 2026-12-04, rev-train 11). AUC, AP and the precision pool the
voxels of all tiles; `auc_tile` (eval.tsv's last column, `eval.auc_tile`) counts only the ink-papyrus pairs within one tile, so a tile
with many labelled voxels does not set it (rev-train 12). A run without the ink probe keeps `ckpt-best.bin` at its best eval AUC
(`best_eval_auc` in the checkpoint header; a resume keeps it, an init run starts afresh); with the probe, ckpt-best is the best probe.
Every checkpoint header names the ultra revision it was built from (`ultra`, `git describe --always --dirty`).

**Run settings (cfg).** `sample PATH [train|test]`, `seed`, `steps`, `log_every`, `eval_every`, `ckpt_every`, `loaders` (loader
threads; 0, the default, takes a third of the cores the process may use, at most 16, fewer when host RAM is short; the SSL loader's
default is 2, measured enough with GPU views; a value above the cores is used as given, with a warning), `opt` (0 AdamW, 1 NorMuon, 2 adaptive Muon; passed to the net by `net_opt`, also by `ultra eval` from the checkpoint).
Nothing else: the network, precision, optimiser constants and the measured values above are not configurable. `ultra train --manifest
CKPT` prints TRAINING_DATA.md (samples, targets, scan levels, class weights, augmentation ranges) from a checkpoint's header. `ultra
windows --cfg FILE` prints the class weights, the number of evaluation tiles, timings and the make-up of training windows.

**Measured on the two fragment samples** (`ultra windows --cfg frag.cfg --count 64`, seed 1), with the measured T_void (72 / 69) against
the earlier 80 (R_void 2 both times). Training-zone voxels:

| | void | labelled papyrus | labelled ink | other material |
|---|---|---|---|---|
| T_void 80 | 2,766,096,068 | 31,490,832 | 1,500,417 | 2,419,897,024 |
| measured T_void | 2,627,370,774 (−5.0 %) | 31,490,832 | 1,500,417 | 2,678,390,004 (+10.7 %) |
| class weight, 80 → measured | 0.1383 → 0.1456 | 12.15 | 255 | 0.1581 → 0.1428 |

The lower threshold moves 258.5 M voxels of the blurred edge from "void or ring" to "other material"; the ring moves outward with
it, so void loses 138.7 M and the ignored ring 119.8 M. The band counts do not depend on T_void.

Make-up of 512³ training windows (share of voxels, in brackets share of the loss weight); 12 of the 64 windows came from 0343P, 52 from
0500P2:

| sample | mask | void | near face (w 0) | unlabelled material | labelled papyrus | labelled ink | test zone (w 0) |
|---|---|---|---|---|---|---|---|
| PHerc0343P 8.64 µm | 40.6 % (0) | 14.9 % (13.6 %) | 8.2 % (0) | 34.9 % (31.3 %) | 0.40 % (30.4 %) | 0.02 % (24.6 %) | 0.9 % (0) |
| PHerc0500P2 9.362 µm | 38.7 % (0) | 22.2 % (18.4 %) | 11.5 % (0) | 23.9 % (19.4 %) | 0.36 % (25.2 %) | 0.03 % (37.0 %) | 3.4 % (0) |

## 7. Fine scan -> evaluation-recipe scan transfer (`src/xfer.c`)

Ink is a layer about 10 um thick: a model at a fragment's finest scan (2.2-2.4 um) sees it, an 8.64 / 9.362 um voxel averages it with its
neighbours. `ultra xfer` carries a fine-scan ink probability volume onto the grid of an evaluation-recipe sample of the same fragment.

- **Registration record**: a directory with `transform.json` (`transformation_matrix`, moving level-0 voxel x, y, z -> fixed level-0 voxel)
  and optionally `field.json` + `field.f32` (displacement D on the fixed grid, trilinear, clamped). A fixed point p maps to the moving point
  m = T^-1 (p + D(p)). These are the records `ufsm reg` writes; the fixed scan is the evaluation-recipe one. A level-L voxel index i sits at
  level-0 coordinate (i + 0.5) 2^L - 0.5.
- **Fine volume**: u8, 0 = no prediction, 1..255 = probability (v - 1) / 254, at level `--level` of the fine scan.
- **Per sample voxel with a face nearby (`dep` != 0)**: K^3 points spread evenly through the voxel are mapped into the fine scan and read
  (nearest voxel); the target is the mean probability of the points that have a prediction, kept where at least `--cov` of them do.
- **Output group**: `soft` (0 = no target, 1..255 = mean probability) and `ink` in the class-set coding the loader reads today (255 where the
  mean >= `--hi`, 0 where <= `--lo`, 128 elsewhere). The group is a training sample as it stands: `xfer` gives it the sample's attributes
  (`source_url` and `box_level0`, which the reserved-region guard reads; T_void, R_void, band, the scan levels) plus `soft_fine`, `soft_level`
  and `soft_reg` (the probability volume, its level and the registration record, as given on the command line), and `ct` and `dep` as
  links to the sample's arrays (made where the sample has them and the group has none). `sample GROUP.zarr train` in a cfg trains on it.
- `ultra regcheck` measures a record's residual on random boxes: the fine scan's level nearest the fixed voxel is resampled through the map
  and the 3-D shift of best correlation against the fixed scan is reported (p50, p90, mean signed shift per axis).

Measured 2026-12-01 with `regcheck` (40 boxes of 24^3 fixed voxels): PHerc0343P 2.215 -> 8.64 um p50 1.29 um, p90 4.57 um; PHerc0500P2
2.215 -> 9.362 um 1.30 / 5.56 um; PHerc0009B 2.401 -> 8.64 um 2.03 / 7.23 um. The loader reads `soft` (below, "Soft targets in the loader").

### Depth of the ink signal (`ultra fauc`)

`ultra fauc` measures at which depths below the papyrus face a scan's voxel values separate ink from no ink, for a 2-D label on a mesh
canvas (tifxyz + label + mask TIFFs, as `ultra label` reads them; up to three label / mask pairs in one pass).

- Columns every `--stride` canvas px over the labelled face (default: one per `--ct` voxel), read in tiles of `--tile` canvas px, one box
  per tile and volume. On each column the mesh normal is walked from 80 um outside the mesh to 160 um inside and the **face** is the steepest
  rise over ±15 um (at least 8 grey levels). Depth 0 is that face, on every column.
- `--face-ct F` names the volume the mesh was made in; the face is found there and `--ct` (another scan of the object, through `--chain`,
  a comma list of registration records: `f:DIR` applies a record's fixed -> moving map, `i:DIR` its inverse) is read at depths about F's
  face. `--ct`'s own steepest rise is reported as an offset from depth 0. Without `--face-ct` the face is found in `--ct`.
- Per depth (`--depths -40,60`, `--step` um): the **AUC** of the single voxel value, ink against no ink; the **shifted** control, the same
  with the label moved `--shift` canvas px in each of the four canvas directions (mean of the four): what the region's brightness gives
  without the strokes' shape; **excess** = AUC − shifted; and the excess in each third of the canvas rows that hold ink.
- **Side check**, per tile: the normal's sign (far end of the walk brighter than the near end) must agree with the face-wide sign, found
  first on every 7th tile; with `--air LEVEL`, the level 20..40 um outside the face must lie nearer LEVEL than the level 5..25 um inside does.
  Failing tiles are left out and counted (on a thin sheet the steepest rise can be the back face or the next sheet). Columns that touch a
  zeroed voxel (the surround of a masked scan) are left out.
- Also printed: the face's mean position under ink minus under no ink, with the shifted label's value. A bright layer just inside the
  face pulls the steepest rise, so depths within the ±15 um of the rise measure are not independent of the layer (the test's flat sheet shows
  it: the face is found 2.6 um further out under ink, and the AUC 20 um outside the face reads 0.45 where nothing differs).

The numbers in the tool are the tool's own (walk −80..+160 um, rise over ±15 um, 8 grey levels, every 7th tile, shift 250 px): they set what
is measured, not anything a model is trained with.

Measured 2026-12-01 over the whole labelled face, columns every 8.86 um, face from the 2.215 um scan, shift 554 um; excess at the peak with
the three thirds in brackets. "published" = the 8.64 / 9.362 um samples' labels; A, B = photo-derived variants (warped photo mask; photo-validated
centreline), unedited.

| fragment, scan | columns | published | A | B |
|---|---|---|---|---|
| PHerc0343P 2.215 um | 3.28 M | +0.041 at +13.2 um (0.060 / 0.021 / 0.043); AUC 0.619, shifted 0.578 | +0.017 at +13.2 (0.010 / 0.043 / 0.011) | +0.074 at +13.2 (0.103 / 0.081 / 0.028) |
| PHerc0343P 8.64 um | 3.28 M | +0.023 at +17.6 um (0.039 / 0.007 / 0.023); AUC 0.597, shifted 0.574 | +0.001 at +13.2 (−0.008 / 0.014 / 0.015) | +0.033 at +13.2 (0.051 / 0.032 / 0.019) |
| PHerc0500P2 2.215 um | 13.1 M | +0.005 at +26.4 um (−0.001 / −0.001 / 0.014); at +13.2 +0.003 (−0.027 / 0.000 / 0.015) | +0.013 at +13.2 (0.018 / 0.006 / 0.029) | +0.013 at +13.2 (0.013 / 0.003 / 0.042) |
| PHerc0500P2 9.362 um | 13.1 M (11.7 M inside the scan) | +0.004 at +22.0 um (−0.013 / −0.002 / 0.026) | +0.004 at +13.2 (0.006 / −0.001 / 0.019) | +0.010 at +22.0 (0.002 / −0.001 / 0.046) |

- **Where the signal is.** PHerc0343P, 2.215 um: one layer, +8.7..+19.8 um below the face (excess ≥ 0.01 in all thirds), peak +13.2 um. At 8.64 um
  the same layer reads +13.2..+26.4 um, peak +17.6 um, at a little over half the excess: voxels +1..+3 below the face, the `band` [1, 3] of
  today's samples. Published labels also read darker than their surroundings about the face itself (−0.020 at 0 um in the fine scan, −0.031 at
  −13.4 um in the 8.64 um scan, all thirds); the face lies 2.0 um further out under ink than under the shifted label, so this is at least
  partly the rise measure being pulled by the layer, as in the test.
- **PHerc0500P2 carries much less.** With published labels there is no depth where the thirds agree, at either resolution; A and B give
  +0.013 at +13.2 um in the fine scan (the same depth as PHerc0343P) and under +0.01 at 9.362 um. Whether its ink is fainter or its labels
  are placed less well, this table cannot say.
- **Nothing at +30..+46 um.** Mean excess there: PHerc0343P +0.006 (thirds 0.002 / 0.008 / 0.011), PHerc0500P2 +0.004 fine, +0.001 at
  9.362 um. A contrast of +0.07 at +37 um seen in one 1.7 mm window of PHerc0500P2 came from one 0.57 mm strip of it (+0.28), fell to +0.008
  when the label was shifted by only 55 um, and had the opposite sign with variant B (−0.09): a patch of the sheet, not strokes. The sheet
  ends near there (thickness from the face to the fall behind the layer: median 29 um on PHerc0500P2, 35 um on PHerc0343P), and thickness
  itself does not differ under ink (AUC of thickness 0.49 against 0.49 / 0.50 shifted).
- **The coarse face is the fine face.** The 8.64 / 9.362 um scans' own steepest rise sits +0.8 / +1.0 um (mean; median −0.1 um, step 4.43 um)
  from the fine face carried through the registration record.
- **Region brightness is most of the raw AUC.** Shifted-label AUC inside the sheet is 0.55-0.58 on PHerc0343P: written areas are brighter
  as areas. A model can reach that much without seeing a stroke; scores on these fragments should be read against a shifted-label control.
- A (warped photo mask) loses to published on PHerc0343P (+0.017 against +0.041) and shows nothing at 8.64 um; B is the strongest there but
  reads +0.02 in air 30..40 um outside the face, where nothing can differ, on 15 k ink columns: its numbers carry that much doubt.

### Soft targets in the loader (`src/data.c`; implemented 2026-12-02)

What the precedent says (ufsm D9, the 9 um student of a fine-scan teacher): after pooling to 8-9 um a volume-fraction target is almost all
background, 0.0-0.3 % ink per window, and no voxel is "ink" in the hard sense: a 10 um layer crossing 8.64 um voxels fills one voxel
to between 0.58 and 1 and its neighbours with the rest. Thresholding `soft` at `--hi` 0.5 keeps 78 % of a flat layer's ink mass (geometry:
10 um layer, 8.64 um voxels, uniform offset) and calls every kept voxel all ink; a tilted face or a narrow stroke keeps less. The class-set
`ink` array is therefore the stand-in, `soft` the target.

A sample group with an array `soft` (0 = no target, b = 1..255: p = (b - 1) / 254) is a soft sample; nothing in the cfg says so. What the
loader does with it:

1. **Where a soft target counts.** On a band voxel (live CT, `dep` within the sample's label band: the voxels a hard label counts on) with
   b != 0, the target is p, whatever the `ink` array says there. Everywhere else the byte is ignored and today's rule stands: a soft byte
   outside the band (`xfer` writes one wherever a face is near, air above the face included, where "papyrus without ink" would be wrong),
   and b = 0 inside it (the hard label if `ink` has one, else other material / void / ignored by the CT value).
2. **Counts are masses.** A soft voxel counts p towards ink and 1 - p towards papyrus, per 32³ block and per sample; a hard voxel counts 1
   towards its kind. The sampler cache holds the block counts in units of 1/254 voxel (integers; cache format 2, older caches are rebuilt).
   The class weights are the inverse frequency of these masses, the rarest kind at 255, and a block is drawn by the sum of class weight ×
   mass over its kinds: the two rules keep their form. The labelled box of a sample is that of its hard labels and its soft bytes together.
3. **The target is drawn, like the weight.** Per window, each soft voxel is `{ink}` with probability p and `{papyrus}` otherwise, by the
   second value of the per-voxel hash stream of (seed, window index) whose first value dithers the weight; the weight is then the class
   weight of the class drawn, dithered as ever (`data_targets`). The loss is linear in the target, so the expected loss and gradient are
   those of the weighted soft cross-entropy cw_ink · p · (-log q_ink) + cw_papyrus · (1 - p) · (-log q_papyrus). The window format (set
   bitmask + u8 weight), `net_grad`, the reference's loss and the device's loss kernel are unchanged; a sample without `soft` gives the
   windows it gave before, byte for byte.
4. **Evaluation** scores a voxel against its soft target where it has one (the band voxels above, every material voxel of a volume pair):
   p counts as ink and 1 - p as papyrus, what the mean over the loader's draws would give; elsewhere the hard kinds, as before. With the
   fractional counts it prints AUC, AP, the precision at the targets' ink fraction and the weighted soft cross-entropy (section 9).
5. **The guard and the manifest.** The reserved-region guard reads the group's `source_url` and `box_level0` before any array is opened:
   a soft sample is refused exactly where a hard one is (test `softguard`: all 14 reserved volumes, one voxel into the reserved range
   refused, ending at it opened; no box refused). The checkpoint header gets a line `soft <sample> <soft_fine>` per soft sample and
   `ultra train --manifest` lists them: the prize rules ask where a teacher's predictions came from.

**Why the draw and not a second target channel.** The alternative is the two-term loss itself in the kernels: one more u8 per voxel on
the device path and new kernel code, for the same expectation and less noise per step. Measured on the CPU reference (`ultra softexp`:
the real network on a planted 32³ window, a sheet whose core holds squares the teacher calls 0.3 and squares it calls 0.7, 30 grey levels
apart; AdamW 3e-4, 120 steps, 2 seeds; the exact two-term loss is two passes of the unchanged loss whose gradients are added; ink and
papyrus weigh the same in both runs, so the draw is the only difference). Excess of the true soft cross-entropy over its floor (0.3053,
every soft voxel predicted at its probability), and the RMS distance of p_ink from the teacher over the soft voxels:

| | fp32, drawn | fp32, exact | fp4, drawn | fp4, exact |
|---|---|---|---|---|
| one window trained on throughout: excess (nats), seeds 1 / 2 | 0.0068 / 0.0064 | 0.0016 / 0.0004 | 0.0135 / 0.0124 | 0.0113 / 0.0116 |
| the same: rms | 0.070 / 0.069 | 0.034 / 0.014 | 0.103 / 0.094 | 0.091 / 0.094 |
| a new window every step, scored on one never trained on: excess | 0.0302 / 0.0220 | 0.0239 / 0.0200 | 0.0359 / 0.0251 | 0.0345 / 0.0256 |
| the same: rms | 0.085 / 0.085 | 0.090 / 0.083 | 0.140 / 0.099 | 0.122 / 0.102 |

The draw costs something where a net can learn its window by heart, and then mostly in fp32: there the exact loss ends 0.005-0.006 nats
lower and at half the scatter or less. In fp4, the precision ultra trains in, the same window gives 0.013 against 0.011: the rounding noise of the
network is most of what is left, the draw adds about 0.0015 nats. With a new window every step, which is every real run (no window comes
twice), the two differ in fp4 by far less than two seeds of either do (drawn less exact: +0.0014 and -0.0005; seed to seed 0.009-0.011).
In fp32 the differences are +0.006 and +0.002 against 0.004-0.008 from seed to seed: a small cost of the draw is possible there and two
seeds do not establish it; ultra does not train in fp32. No
voxel is pushed to an end in any run (share of soft voxels with p_ink below 0.05 or above 0.95: at most 0.5 %). So the draw was chosen:
it needs no kernel code, no extra device memory and no change to the window format, and the experiment shows no loss that a second
channel would win back. The comparison is one command to repeat if a real distillation run suggests otherwise (`--fresh 1` for the
second pair of rows; 2 x 15 minutes on 8 cores).

Tests (`ultra test`): `soft` (the fixture's soft array through the loader: bytes survive on band voxels only, masses, class weights, the
ink share of 1.34 M draws against p per target value, hard voxels untouched, the cache, evaluation windows), `softguard`, `xfer` (its
output group opened by the loader as it stands; ink mass = the sum of the probabilities), `softgrad` (the draw's mean loss and gradient
through `ref_loss` against the soft cross-entropy and its fp64 finite differences), `gsoft` (the same through the device kernel; CPU /
GPU parity of the loss on drawn windows and of a whole training step on a soft window), `softfit` and `gsoftfit` (the reference and the
device net trained on redrawn targets predict 0.3 and 0.7 where the teacher does, no voxel at 0 or 1).

Three consequences to know before training on it:

- With ink at 0.3 % of the band mass the papyrus weight is 255 × 0.003 ≈ 0.8, and void's lower still: most non-ink voxels of a window get
  weight 0 from the dither and a few get 1. Unbiased, but the papyrus gradient of one window rests on few voxels. If that noise shows in
  training, the fix is in the weight's scale (u16 weights, or the rarest kind above 255), not in the frequencies.
- The network's ink output is then the class-balanced posterior, not the volume fraction: a voxel with p = 0.1 is pushed towards
  0.1 × 255 / (0.1 × 255 + 0.9 × 0.8) = 0.97. The ranking of voxels is the same as p's; the value is not a fraction of ink. Today's hard
  targets behave the same way. (`softfit` and `gsoftfit` plant equal ink and papyrus mass, so there the posterior is p itself.)
- The band decides which soft voxels train. It is the sample's `band` attribute (whole voxels below the face, [1, 3] on today's samples,
  where the 8.64 um scan shows the layer: "Depth of the ink signal" above); a teacher's probabilities outside it are not used. Widening
  it is a change of the sample's attribute, not of the loader.

What the transfer does not give: targets exist only where a fine scan of the same object overlaps the evaluation-recipe scan (three
fragments today), so D9's other half applies too: most of its student's training was the fine scans themselves pooled to 9 um with their
labels (`ultra resample` box-averages a fine CT store to the recipe's voxel size; it does not carry labels).

## 8. Unlabelled two-view loader (`src/ssl_data.c`, `ultra ssl`; docs/SSL.md 4b)

`ssld_draw(src, i)` is a pure function of (seed, i) and the corpus index: one source place and the views cut from it.

- **Corpus.** Every ESRF 2025-2026 volume under the roots (`<scroll>/volumes/<id>-<um>um-*.zarr` or `<scroll>/<id>-<um>um-*.zarr`; the first root that
  holds a volume's levels wins) at the pyramid level whose voxel is 8-10 um (level 0 for 8.64 / 9.362 um, 1 for 4.317, 2 for 2.2-2.4, 3 for 1.129, 4 for
  0.5 / 0.55 um). A scroll is drawn in proportion to its non-mask non-reserved voxels (the largest of its volumes), a volume of the scroll in proportion
  to its own. Non-mask: per 32^3 cell of the level, the share of its level-5 voxels that are not 0, read once from the level-5 array and cached in the
  `index` file; only cells wholly below the z limit count.
- **Local corpus copy** (option `corpus_root` / `--corpus-root DIR`; the desk's copy is /data/ultra-corpus): a volume found under the roots is
  read from `DIR/<scroll>/<name>.zarr` when that copy holds a `.copied` marker (`SRC LEVEL ZLIM BYTES`, written after the copy's size check) for
  its level; otherwise from the root. The volume keeps its root path as its identity (guard, norm, index cache, manifest `ct`); the manifest head
  names the corpus root. The copy holds the group and level `zarr.json`, the level's shards below the z limit and level 5, unchanged; the z limit
  is never above the marker's. `ultra ssl --corpus-root DIR --verify K` compares every copy with its root byte for byte (K random 128^3 boxes of
  the level, and level 5, below the limit). Test `ssld_corpus`.
- **Reserved guard.** Two limits per volume: `rlim`, the refuse limit below, and `zlim`, what draws keep to: `rlim` under `reserved refuse`,
  the volume's own z under `allow` (a held-out volume stays at 0: held out is not reserved). Under `refuse` a local copy's marker caps
  `zlim`; under `allow` a copy that stops short of `zlim` is passed over for the root (the desk copy holds no shards past `rlim`, so an
  `allow` run reads the 13 GP volumes and any other limited scan from the NAS). Under `allow` a draw or pair read past `rlim` marks the run.
  A volume's refuse limit is the lower of `norm_z_reserved` and what the reserved table accepts (the 2.403 um scan of PHerc1203 is known to
  `data_guard` by its id only: `norm_z_limit` returns the 9.362 um scan's limit for it, which is too high at level 2, 3163 against 2523). Boxes are
  placed below the limit, the context read around them is cut at it, and `ssld_load` checks both ranges again and reads through `norm_read`.
- **Held-out list** (`ssld_held`; option `held` / `--held`, default `SSLD_HELD` = `PHercParis4,PHerc0841`; `""` holds nothing out): every scan
  of PHercParis4 and every scan of PHerc0841. Paris4's 78 keV 2.4 um scan holds the watch's ink-probe boxes, so it is held whatever a cfg's
  `exclude` says (review rev-ssl, 2026-12-04; before, only `ssl_exclude PHercParis4` kept it out); its 137 keV and 1.129 um crop scans are the
  crop-scan transfer yardsticks (docs/SSL.md "Ink target order" 2; the 1.129 um scan added 2026-12-02 by the lead's ruling with the pairs).
  PHerc0841 is the leave-one-scroll-out scroll (ibid. 3). Matched by scroll directory and volume id in the path, like the
  reserved table: the corpus scan leaves them out, their z limit is 0, and `ssld_load` refuses a box in them whatever its z. Other loaders can call
  `ssld_held` on a path.
- **Source box and views.** A cell by its fill, the box (384^3) uniformly among the positions that hold it, moved inside the volume. 2 globals (224^3)
  and 8 locals (96^3) at offsets on the 8-voxel grid, each with one of the 48 cube symmetries, a shift in [-0.5, 0.5) voxels per axis (Catmull-Rom) and
  its own look. Every `long_every`-th draw is two 512^3 views of one 512^3 box.
- **Look** (no number set here; sources in the file's first lines): the scan's equalisation constants when a constants file is given, with the two
  levels moved by N(0, 3.7 / sqrt 2) and N(0, 5.7 / sqrt 2), the blur changed so that the response at 0.2 cycles / voxel is exp(N(0, 0.10)) times a
  base, and white noise up to a total drawn from 0.351-1.109, allowing for what the filter and the shift leave of the scan's own and for the
  rounding. The base lies, in log, a uniform share (`d_raw`) of the way from the equalised response to the scan's own as stored: the prize model
  reads raw scans, whose responses at 0.2 span 0.29-0.65 on the stores (PHerc0268 to PHerc1545; lossless 0.36-0.71) against the equalised 0.29,
  5-8 jitter sd above it for the 9.362 um scans. A sharper draw removes blur and is capped at none (nothing amplified). The noise range's top is
  the 13 evaluation scans measured lossless (0.677-1.109; their q 8 stores read 0.396-0.631), its bottom the corpus as stored. Filter, shift and
  noise are in float; the view is rounded once. A scan with no norm measurement or no constants is said once at open (`ssl: warning:`), with a count.
- **Masks** (student globals, probability 0.5, ratio 0.1-0.5): blocks on the token grid, a uniformly drawn share of the ratio in blocks of 64-128
  voxels, the rest in blocks of 16-32 (512^3 views: 128-256 only). Masked voxels are set to the view's median non-mask grey; CT 0 stays 0.
  Placement toward the scorable tokens (docs/SSL.md, "Changes after the first measurements" 2): they form a box (the two views' overlap less the
  32-voxel edge band of each); while under half the masked tokens are scorable and a scorable token is still unmasked, a block is placed uniformly
  among the positions inside that box (on an axis where the block is longer, among those where it covers it), otherwise uniformly. A masked global
  with no scored token is redrawn (at most 16 times), and a pair with no scorable token has the second global's offsets redrawn (at most 64 times).
  Measured (`ssld_edge`, 400 draws): 1,882 scored tokens per 224^3 pair (1,136 with uniform placement), 30 % of masked tokens scored where the overlap
  allows at most 35 %, no masked global without one; 512^3 pairs 81,111.
- **Crops placed where the data is** (2026-12-03, fix1's `mon.tok_empty`: about 11 % of the student's global tokens pooled over no cell). The
  desk's stores do not agree with themselves across levels near their masks: over the box of draw 5201 (PHerc0846A 9.362 um, z 634 y 1241
  x 6838) level 0 is 0 everywhere while level 2 is 0.2 % real, level 3 0.3 %, level 4 8 % and level 5 29 %, so the non-mask table (level 5)
  placed boxes and crops in nothing: on fix1's settings 23-30 of 400 globals and about 11 % of locals had no real voxel. Now every crop's
  offset (globals and locals) is drawn among the token-grid offsets in the box in proportion to its live voxels (not 0): `ssld_load` reads
  the box, counts live voxels per 8^3 block (a summed-area table) and plans the views again on the same stream (the box and everything
  before the views are unchanged); the plan alone (`--plan`, tests) uses the table for the same weights. No share is hand-set: a crop
  with no live voxel is never drawn, one with few rarely. A box with no live voxel at all (`SSLD_EMPTY`) is placed again on the stream
  (i, k), k <= 16. The manifest line ends `<offset redraws> <mask redraws> <times placed again> <smallest crop live share>`; `ssld_draw_k`
  remakes try k. A pair's global 1 keeps its other-scan validity (its offsets are weighted by the grid scan's table). Test `ssld_noempty`.
- **Out, per view:** `ct` (student input), and for globals `tch` (unmasked: teacher input), `ref` (no look, shift or noise: the masked grey model's
  target), `mask`. **Cell map** `map[a][t]`: the token of the other global at the same physical place, exact because offsets are multiples of the
  token; `score[a][t]`: masked, mapped, 32 voxels from every face of both views, and data in both: the plan keeps tokens whose
  level-5 cell is at least half non-mask, and `ssld_load` cuts any scored token with under half its voxels non-zero in either view's `ref`
  (`cut_data` counts them), so iBOT never scores a token the masked grey model has nothing on (an arm-A monitor row had iBOT > 0 with
  MGM = 0). Per view, for targets computed from `ref` (ssl_geom): `blur` (its edge blur sigma in view voxels: ultra norm's measurement at
  the level, 0.805 for an equalised scan (the 13 evaluation scans' median, the equalisation target), else the corpus median 0.823;
  docs/NORM.md), `air`, `pap` (the scan's levels in `ref`'s grey); a pair's second global has the other scan's, its blur carried to the
  grid with the trilinear resampling's variance 1/6 (other-scan voxels squared); `ssld_blur_max` is the largest the run can draw.
  Speed: each loader thread reuses its float and read buffers across draws (fresh ones cost about a fifth of a draw in page faults and
  zeroing), and a pair reads only global 0's region from the grid scan. Tests `ssld_scoredata`, `ssld_pair`.
- **Registered pairs** (cross-scan views for the consistency loss; option `pair_every` / `--pair-every K`: every K-th draw that is not long, 1 =
  every draw; `xforms` / `--xforms DIR`, default /vesuvius/nas/volcomp; `pair_mask` / `--pair-mask 1` masks pair globals like standard ones, default
  none). A pair is a ufsm registration record `DIR/<scroll>/transforms/<moving id>_to_<fixed id>` (transform.json: affine moving -> fixed; field.json
  + field.f32: displacement on the fixed grid; read by `xreg_load`, as `ultra xmap` does) whose two scans are both in the corpus at their 8-9 um
  level, so a held-out, excluded or level-less scan never pairs (by default every Paris4 scan and PHerc0841; `--held` can bring a crop in, for a
  run that gives up its yardstick). On the desk corpus 15 records qualify: PHerc0009B, 0139 x4, 0343P, 0500P2 x2, 0814 x2, 0846A, 1203, 1451, 1667,
  MANBp (`ultra ssl --pair-every 1 --list` prints them with both scan ids, levels, weights and draw shares). Drawn like
  volumes: a scroll in proportion to its largest pair weight, a pair in proportion to its own; weight = the smaller scan's non-mask voxels. Per draw
  the grid side is drawn (`gside` 0: the fixed scan, 1: the moving); the cell is drawn from the smaller scan's fill and, if that is not the grid
  side, its centre carried through the record; the box and global 0 are cut from the grid scan as in a standard draw; a pair has no locals (the cross-scan loss reads globals only). Global 1 is the
  other scan resampled (trilinear) onto the grid over the view and 16 voxels about it, then made like any view with the other scan's look and its
  equalisation as base. The map from the grid to the other scan is exact on an 8-voxel lattice and trilinear in between. A resampled voxel is 0
  (unknown) where any of its 8 neighbours is 0 or unread. The read of the other scan stops below its z limit and passes its guard (`ssld_load`
  refuses otherwise), so both scans' reserved ranges are kept. `valid[t]` per token of global 1: all 8 token corners map at least one voxel
  inside the other scan, below its limit, into level-5 cells at least half non-mask; `score[a]` = mapped, 32 voxels from every face of both,
  valid (not cut by masks unless `pair_mask` masks the view). Offsets are redrawn up to 64 times and the box placed again up to 16 times while
  nothing scores. Measured (400 planned pairs on the desk corpus): 4,012 scored tokens per pair (both directions), no failed plan. Manifest: the
  pair adds `pair <other volume> <its level> <record> <gside> <z0 z1 y0 y1 x0 x1 read from it>`; the head adds `pair_every N xforms DIR pair_mask M`,
  and after it one line per pair the run can draw (`ssld_manifest_pair`): `ssld_pair <record directory> <moving id> <moving volume> <level> <z limit>
  <fixed id> <fixed volume> <level> <z limit> <weight> <draw share>`. Tests `ssld_pair`, `ssld_pair_gp`.
- **Reserved third through the records** (prize rule: a GP volume's top-z third "plus any other scan covering the same physical region"). The table
  limits the 13 GP scans in their own z and PHerc1203's 2.403 um scan by a third of its own z, which is not the physical plane. For every other scan
  joined by a record to a GP scan (level 0, limited), the loader carries the GP plane through the record: the partner's limit becomes the first z
  (at its level) at which any of 17 x 17 columns over its extent maps to the GP scan's limit or past it, less one 32-voxel cell; a partner whose z
  runs against the GP scan's is refused whole. The cut applies to the volume itself (standard draws too), the records of a scroll with a GP scan
  are read for it even without pairs, and `ssld_load` refuses a box past the volume's limit. On the desk corpus the one such partner is
  PHerc1203's 2.403 um scan: through its record (fixed z = 0.2566 moving z + 7935, level 0) its whole extent lies below the GP plane (it maps
  to GP z 7935..11821, the plane is 12652), so nothing changes and its table limit (2523 at level 2) stays, conservative. Test `ssld_pair_gp`.
- **Views on the device** (`src/ssl_views.cu`, option `views_gpu` / `ultra ssl --views gpu --gpu G`; the host path stays the default).
  The loader then reads, plans and scores as before (score_data counts the region's real voxels, which are ref's) but makes no view: the sample
  keeps `raw` (the box and its context) and, for a pair, `raw1` (the other scan resampled about global 1), and every view keeps its source,
  base filter and noise seed. `sviews_put` makes view j on the device, straight into the caller's device arenas: the cube cut from the region,
  the look (normalised Gaussian over the known voxels, unsharp, gain and offset), the three Catmull-Rom shifts, the symmetry, white noise
  (a counter hash per voxel: the same distribution as the host's row stream, not the same draws) and one rounding; the fill from a
  256-bin histogram; ct, tch and ref in one call. `view_make` is the reference (`ultra test gviews --gpu 0`: without noise 1.6e8 voxels,
  3.5e-7 differ by one grey level and none by more, with and without equalisation constants; pairs exact; with noise the difference has
  sqrt 2 times the view's noise spread, 0.999..1.005). Measured on the desk (8 loader threads, local copy, load 30-45): 3.2-3.3 draws / s
  on the host path against 19-20 with the views on card 0, and about 2.9 against 0.64 CPU-seconds a draw (open included); the device spends
  about 40 ms a draw (the region's upload and the kernels). In training (cfg `ssl_views gpu`; `cpu` stays the default): the prep thread
  builds the step's crops, rows, masks and counts but no host arena bytes, and keeps the samples; `run_prep` makes each arena on the device
  (`dA`, one byte a voxel inside the budget) with `sviews_put` and runs `gnet_fwd_dev` / `gteacher_fwd_dev`, the MGM target written straight
  into its device buffer. Within a step (`sviews_step`) each sample's region goes up once and each global is made once (tch, ref, fill) and
  placed into the teacher's arena, the student's (masked) and the target. The drift crops and the watch draw host views (`ssld_draw_views`);
  `mask_noise` needs host views and is refused. Test `gsslviews` (a step with device views equals the step with host arenas on the same
  inputs: DINO + KoLeo, iBOT and MGM within 1e-5). Measured on the desk, card 0, fix1's settings, 20 steps: 2.72 s / step with host views
  (loader wait 0.16 s) against 2.66 with device views (wait 0), and 761 against 385 CPU-seconds for the run.
- **Descriptor** (`src/wdesc.h`): `{ct, level, box, tgt, tgt_level, kind}`; this loader fills ct, level, box, tgt_level = level, tgt = "" and
  `kind` = `WK_NONE`. Manifest: a header line
  `ssld_head seed S held LIST exclude LIST eq FILE long_every N corpus_root DIR pair_every N xforms DIR pair_mask M` (the held-out list in force), then per draw
  `ssl <i> <seed> <volume> <level> <z0 y0 x0> <side> <offset redraws> <mask redraws>`.

Tests (`ultra test ssld_*`): `ssld_cellmap` (48 symmetries on either side, against voxel content), `ssld_reserved` (60,000 draws over the 14 reserved
volumes at their published shapes; a draw moved past the limit is refused), `ssld_edge` (scored tokens against voxel distances; placement reaches at least 0.75 of what the overlap allows; no masked global with a scorable
token scores none), `ssld_held` (names matched and not; a corpus holding the held-out volumes never draws them; loads moved into them refused),
`ssld_degrade` (look
draws, the float filter against `eq_apply`, measured noise and level of whole views), `ssld_draw` (a store on disk: repeated draws, loader on 1 and 3
threads, cached index give the same bytes; the corpus scan leaves held-out volumes out). `ssld_pair_gp` (PHerc1203's two scans store-less at their published shapes with a record moved up in z so
that the 2.403 um scan crosses the GP plane: its limit falls from 2523 to 2064 at level 2, the plane at 2096; 0 of 4,000 standard and pair draws reach
the plane against 199 without the cut), `ssld_pair` (a synthetic scroll of two scans, 9 um and 4.5 um, under a known affine and
constant field: matched tokens of 48 pairs on both grid sides agree in mean grey within 0.44, a neighbouring token differs by 25 on average; a
local copy marker that cuts the moving scan's limit is never read past; a held-out moving scan leaves no pair).


## 9. Volume pairs: a CT level and a target volume on its grid (`src/pair.c`, `src/data.c`, `src/eval.c`)

A teacher that predicts a whole scan (first: the team's published 3-D ink predictions of PHercParis4, on the grid of its 78 keV 2.4 um scan)
is trained on without cutting samples. `ultra pair` writes a group of links: `ct` (a level of the scan), `soft` (the target volume on the
same grid, u8), optionally `ct_tab` / `soft_tab` (levels 2, 4 or 8 times coarser, for the tables), and the attributes the loader and the
guard read (`source_url`, `box_level0` = the whole level in level-0 voxels, `voxel_size_um`, `targets: "volume"`, `soft_fine` = where the
target came from). `ultra target --sample GROUP --norm SCAN.json` then sets T_void, R_void and the scan levels from the scan's `ultra norm`
measurement, as for any sample. No `ink`, no `dep`, no band. A cfg names the group like any sample.

**Targets.** The teacher gives one number per voxel, the ink probability; the three classes come from it and from the CT by the rule of
section 6, nothing new:

| voxel | target |
|---|---|
| CT 0 (the mask: outside the scroll) | none (weight 0). This is the only "no target" of a pair |
| CT < T_void, farther than R_void from material | {void}, whatever the teacher says |
| CT < T_void within R_void of material | none (the ring, as everywhere) |
| CT ≥ T_void (material) | the teacher's p = b / 255: {ink} with probability p, else {papyrus}, drawn per window (section 7). b = 0 is p = 0, "no ink" |

The teacher's 0 is a value, not a gap: inside the scroll every material voxel has a target. An unwritten shard reads as that 0 too, so
the loader refuses a pair whose sharded soft store lacks a shard over a shard of ct in the zone the sample is used in (outside its z range for
training, inside it for a test pair), and likewise soft_tab against ct_tab for training (`hx_missing_z`, since 2026-12-04). Stores read over
https are not listed and not checked; an unsharded soft array is not checked (zarr_write leaves all-zero chunks out). Test: `holdout`. Whether the teacher's ink outside the material
should count was measured (`ultra pairstat`, 16 boxes of 256³ drawn as training windows are, T_void 59, R_void 2, PHercParis4 2026-12-02):

| kind by the CT | share of voxels | teacher > 0 | teacher ≥ 0.5 | share of the teacher's mass |
|---|---|---|---|---|
| mask | 11.1 % | 0.21 % | 0 | 0.008 % |
| void, far from material | 20.0 % | 7.9 % | 0.0017 % | 0.74 % |
| ring | 12.3 % | 30.4 % | 0.12 % | 3.8 % |
| material | 56.6 % | 55.3 % | 3.6 % | 95.5 % |

95.5 % of the teacher's ink mass lies on what the CT calls material, 3.8 % in the ring that carries no loss anyway, and the 0.74 % in far void
is a faint halo (2 voxels in 100,000 there reach 0.5). So void stays {void} and no threshold on the teacher is needed anywhere.

**Tables without a pass over the scroll's voxels.** The class weights and the draw of windows need, per 32³ block, the masses of void,
papyrus and ink. A labelled sample gets them from a streaming pass over every voxel; a scroll at 9.6 um has 1.3 × 10¹² voxels. A pair takes
them from its table arrays: per block, live = table CT > 0, material = table CT ≥ T_void, ink = the sum of b / 255 over material (the two
tables on one grid) or over everything, capped at the material (different grids); papyrus = material − ink; void = live − material. Not
resolved by the table: the ring (counted as void) and, with a coarser CT, the mixing inside a coarse voxel (test `pair`: 2× coarser arrays
change the masses of the planted sample by up to 12 %). The table sets weights and where windows fall; every window's targets are computed
from the full-resolution arrays, exactly. A training pair's table is of the whole volume and cached (`GROUP.sampler`, 0.93 GB for
PHercParis4); the held-out range is taken out of the block masses when the pair is opened, so moving it costs nothing. Measured: @TABLE@

**Window sampling.** As for every sample: a block is drawn in proportion to the sum over kinds of class weight × mass, and the class weights
are inverse frequencies, so void, papyrus and ink each carry a third of the draw mass however rare ink is: a third of the windows are
centred on blocks by their ink mass, and the window is placed uniformly around the block. No new constant. @WEIGHTS@

**Held-out range and the generalisation number.** `sample GROUP train Z0 Z1` trains on everything but z in [Z0, Z1) (the group's own
voxels; a training window that reaches into the range has weight 0 there), `sample GROUP test Z0 Z1` evaluates inside it and never trains
on the group. `eval_tiles N` caps the evaluation at N tiles spread evenly through the list (the slab below has thousands of 256³ crops).
The first run holds out level-2 z 7020..14079 of the 78 keV scan (level-0 z 28080..56316, 67.7 mm of the scroll's 182 mm; 37 % of the
planes): the z extent of the 1.129 um crop scan (level-0 28082..56314) rounded outward to whole level-2 planes, which holds the 137 keV crop
scan's slab (42124..48751) too; this is yardstick 1 of docs/SSL.md. Chosen to contain both crops rather than lie away from them, so that the
scores separate two things: the 78 keV slab = papyrus the net has not seen, on the scan it was trained on; the same voxels of either crop
scan = papyrus not seen and a scan not seen (the transfer drop, yardstick 2). Held out away from the crops, every crop score would mix seen
papyrus into the transfer number.

`eval.tsv` and `ultra eval` score p_ink against the teacher on the held-out tiles, a soft target counting p as ink and 1 − p as papyrus
(what the mean over the loader's draws would give):

- AUC and AP of p_ink, as before, now with fractional counts;
- **precision at the teacher's ink fraction**: of the voxels the net ranks highest, as many as the teacher's ink mass, the share of that
  mass they hold (precision = recall there). 1 for the teacher itself up to its own softness: a net that predicts a uniform teacher's
  probability exactly scores 0.75, a constant net scores the ink fraction (test `evalscore`);
- **weighted soft cross-entropy**: the training loss on the held-out tiles (class weights of the run; from the u8 probabilities);
- the p_ink mass in void, as before. The depth profile needs `dep` and is printed for labelled samples only.

Reused from `eval.c` as it was: the histograms, AUC / AP, the void mass, the tile loop over `data_eval`; new: the fractional counts and the
two numbers above. **The crop scans' hook** is the same command with another cfg: `ultra eval --ckpt CKPT --cfg FILE`, FILE = the run's
cfg plus one `sample CROP_PAIR test [Z0 Z1]` line per crop pair (the training line stays, it gives the class weights; nothing is trained).
A crop pair is the crop scan's CT level and the prediction carried onto its grid by `ultra carry` (below), with T_void and levels from that
scan's own `ultra norm` measurement.

**The guard** reads a pair as any sample: `source_url` and `box_level0`. PHercParis4 is not a prize scroll and passes; a pair of a prize
volume would need a box below the reserved z, and a pair of any other scan of a prize scroll is refused outright (section 1's table; the
guard no longer compares a z across grids).

**`ultra carry`** (`src/xfer.c`): a volume on a record's fixed grid resampled onto the moving scan's grid, the other direction of `xfer` and
without its depth gate. `carry --src PRED/2 --src-level 2 --reg <moving>_to_<fixed> --like CROP/L --level L --out ARRAY`: every voxel of
the output (the shape of `--like`) is the source at the fixed point the record maps onto the voxel's centre (p with T⁻¹(p + D(p)) = m),
trilinear, 0 outside the source; chunks where `--like` is all mask are not computed. The source's 0 means no ink, so the output is a target
volume like the original and `ultra pair --ct CROP/L --soft ARRAY ...` makes the crop pair. The map is evaluated every 8 output voxels and
interpolated (a record's field has nodes 187 level-0 voxels apart; test `carry`: within 0.8 grey levels of the exactly mapped value on a
ramp, which is the two u8 roundings). One task per 128³ output chunk on every core.

**Coverage, completion and provenance (pair / carry / xfer, 2026-12-04).** `carry` also writes a coverage array (`--cov`, default
`OUT-cov.zarr`): 255 where all 8 trilinear taps lie inside the source, 0 elsewhere (within one source voxel of the edge, outside it, and every
chunk never computed: masked, outside, or a run cut short). `pair` links it as the group's `cov` (`"coverage": "cov"`); a carried soft array
without one is refused unless `--no-cov 1` (recorded). The loader reads `cov` when the group has it: material (and band) voxels
with cov 0 are no target (T_IGN, soft 0; void stays void) in every window, in the block masses (tab_tile: a table voxel counts as covered
when every fine voxel under it is; uncovered material is neither papyrus nor void) and in the evaluation tiles (only covered material
makes a tile); test `paircov`. `pair` and `xfer` write the group attributes last, after an earlier run's are removed, ending with `"complete":
true`, so a cut-short run leaves a group the loader refuses (the loader refuses `"complete": false` and warns when a pair or xfer group has
no `complete`); `carry` sets `"complete": true` on its array after a whole-array call. All three
take a required `--saw-reserved 0|1`, OR-ed with any `saw_reserved` their inputs record, and write `"teacher": {"saw_reserved": N, ...}`,
which the loader's reserved guard reads. `xfer` takes a sample at any level (its `level` attribute; test `xfer`, a level-1 sample).

**What the trainer assumes that the unified (self-distillation + targets) trainer will have to lift** (not changed here):

- `train_run` takes one window, calls `net_grad` then `net_apply`: the step index is at once the window index of the loader, the SR seed's
  step and the checkpoint's `step`, and a resume opens the loader at that index. `ref_grad` zeroes the gradient and `gnet_grad` overwrites
  the device gradient per call (only the residual scales' entries are cleared and summed), and `gopt_step` consumes it in place: several
  windows per optimiser step need an accumulate mode in `ref.c` / `net_gpu.c` (or a second buffer) and a window counter apart from the step.
- The loss of a window is normalised by its own Σw (NETSPEC 4), so accumulated windows would count equally whatever their supervised mass.
- The window size is a parameter everywhere (`--win`, `data_open(cfg, n)`, the device arena regrows); the evaluation crop is derived from
  the voxel size and capped by the window.
- Three classes are `REF_K` / `NK` and `SETS[]` in `data.c`; the set is a u8 bitmask and the loss kernel rounds one 8-channel word, so up
  to 8 exclusive classes fit the format; other head rows (regressions) have no loss path yet.
- "No target in this whole window" already works and costs nothing new: a window whose weights are all 0 has loss 0 and a zero logit
  gradient (max(Σw, 1) guards the division). The loader produces one only by chance (a window of mask); an explicit unlabelled window is
  a `win` with `wt` all 0, and the target loss could then be skipped instead of computed.


## 10. Mesh ink segment samples (`ultra label --face sheet`, `scripts/segs_cfg.sh`)

The team's mesh ink label segments (28 label sets on 7 non-prize scrolls, `/vesuvius/ultra/labels/ink-segments`, labels on the
2.2-2.4 um scans) become labelled samples at CT level 2 (9.6 um) of each label's own scan, with the label's own mesh (no registration).
Build and finder: `ultra label --face sheet` (src/label.c): the sheet-side finder (default since 2026-12-03, user-approved) looks for the
face of the mesh's own sheet only behind the mesh, up to a reach measured per sample, keeps a face only if it joins faces within
2 voxels of the mesh through small steps (a per-sample step limit), and labels ink / no ink on [f-1, f+2] voxels about the face, no ink
deeper in the same sheet (`band`, `band_deep` in the group's attributes). Columns it is not sure about get no target; they are recorded
with reason codes in the unlabelled inventory (README there). `--finder old` gives the previous finder, for comparison.

The face is an iso crossing, and the iso is measured per build: (peak + gap) / 2 of the build's own mean profile, or, when that profile
has no clear peak within 2 voxels of the mesh, the scan's bulk iso. The two halves of a split segment are separate builds and can get
different isos (14 of the 46 segs11 groups fell back to bulk; report: fixlabel-work/report.md). Since 2026-12-04 (fix round 3) a build
with no clear peak is refused: give `--iso VALUE` (e.g. the other half's; `iso_source` "given") or `--iso bulk` (`iso_source` "bulk").
The segs11 groups built before that keep their record (`iso_source` "bulk_fallback", `iso_fallback` true, `iso_bulk`); rebuilding one of
them needs one of the two flags. `ultra labcheck --sample GROUP --iso A,B` (read-only) measures how far the faces of a built group move
between isos and checks its papyrus side (ink AUC at the front against the back face; the face's air side against the scan's axis).

**Side check** (since fix round 3): every `--face sheet` build with zarr canvases runs labcheck's two side tests on what it wrote and
records `side_check` ("agrees", "disagrees", "undetermined", "not run"), `side_radial` (columns whose air side points toward / away from
/ neither the axis), `side_auc_front_back`, `side_back_ink_cols` and `side_votes` (radial, AUC: +1 / -1 / 0; rules in label.c
side_verdict). "disagrees" is also a WARNING on stderr; the build stands, since which face carries the ink is a label question for the
user. The segs11 groups predate it (labcheck gives the same numbers: fixlabel-work/tables.md T3, none disagree).

**Edges** (since fix round 3, `erode` "both"): the eroded label edge leaves out px on both sides of an ink / no-ink boundary (before:
ink px only), and a voxel between an ink and a no-ink column goes to the nearer by squared distance in steps of 0.006 voxel^2 (before:
0.05, ties to no ink). New builds only; PHerc1667 w018-train rebuilt this way had 0.7 % fewer band voxels and 0.08 % more ink voxels.

**Default label source** (2026-12-03, approved for training by the user): the desk build `/scratch/soft-2/segs11` (46 sample groups,
link-ct, sampler caches beside them). A cfg's sample lines come from `scripts/segs_cfg.sh /scratch/soft-2/segs11`. For A/B against the
previous finder (gap-side search, no continuity check) the old build stays readable at `/scratch/soft-2/segs10`, same script.

**Test only** (segs_cfg.sh marks them `test`):
- every `-test` group: the label set's validation canvas (`validation.zarr`), and for PHercParis4 the columns inside the Paris4 volume
  pair's held-out slab (level-0 z 28,080..56,316, section 9; `--zhold 56316`), so the pair's yardstick stays clean;
- all PHerc0841 groups: the leave-one-scroll-out scroll (docs/SSL.md); the Paris4 fullsup teacher saw its surface labels;
- PHerc0500P2: its validation canvas covers its whole supervision, so it has no train side.

A sample's table is a streaming pass over its whole linked CT box at the first open (about 3 min for PHerc0814's 7 Gvox box on 8 cores;
the large Paris4 and 1667 boxes take longer); it is cached beside the group (`X.sampler`, `X.test.sampler`).

**The test exclusion** (src/holdout.c, data.c `excl_plan`; since 2026-12-04, rev-data finding 1). Test and training groups of one scan
overlap: segments traced twice on one sheet put the same voxels in two groups (PHerc1667 w029-test's band voxels are 16 % of w028-train's),
and a validation canvas borders its own segment's training side. So `data_open` takes out of every training label group the band voxels
within cfg `test_margin_um` (default 500: about the context the net uses per voxel; chosen by the user 2026-12-04 over 2500, the inference crop, which took 50-60 % of PHerc0814 and PHerc0009B training) of
any test label group's band voxels (`dep != 0`) on the same scan (scroll and volume id), and within the evaluation zone of a test volume
pair (its z range as drawn, no margin). Taken out means no target: those voxels are as unlabelled material. The rounding is outward only
(16^3-voxel cells, footprints in 16^3 cells; a cell is out when any point of it can lie within the margin). A training volume pair on such
a scan must hold every test footprint (plus the margin for label groups) that meets its box inside its own held-out z range (in the
pair's own voxels from its `box_level0`), or the run is refused; a group whose place on its scan is unknown (no `ct_origin` /
`box_level0`) is refused when its scroll has test and training samples.

**Across scans and the held regions** (rev-data 5, 6; since 2026-12-04). Test footprints and zones are matched on the whole scroll, not
only the scan: one on scan A reaches a training sample on scan B of the same scroll through the registration records under
`/vesuvius/nas/volcomp/<scroll>/transforms` (`<moving id>_to_<fixed id>`: one record either way, or two records onto a common fixed scan).
A box is carried by its corners plus the record's largest field displacement, rounded out (`hx_map_box`; test `holdmap`: no mapped point
outside, at most about 11 voxels past them on a 0.5x scale with a 3.2 voxel field). With no record (or the volcomp tree not mounted) such a
training sample is refused: where the test labels lie on its scan is not known. Besides the test samples, a table of **held regions**
(src/holdout.c) is held out of every training sample like a test zone (no margin): today the Paris4 slab, level-0 z 28080..56316 of the
78 keV scan, every y and x. So a crop-scan pair (137 keV, 1.129 um) added as training data is refused unless its own z range holds the
slab's image (the crops lie inside it: such a pair has nothing left to train on), and a label group whose band reaches into the slab from
above (`zhold` holds a column by its mesh point, the deep band reaches up to 16 voxels further; rev-data 6) loses those voxels: on segs11 at
test_margin_um 0 that is 1,655 (202309292209-train) and 10,306 (202310121844-train) band voxels more than the test groups already take, none
elsewhere. cfg `held_regions 0` turns the table off (a run that trains on everything); a resume must keep it. Test: `holdscan` (a test sample
on another scan: refused without a record, its labels out through one record and through two; the slab: a group inside it has no band
target, one above keeps all, a 137 keV group placed into it by its record has none and is refused without the record, a pair across the
slab's end is taken only with its slab part held). The sampler
cache key includes the excluded cells; the checkpoint manifest has an `exclude` line per training sample that lost cells.
`ultra holdout --cfg FILE [--margin-um 0,500,2500]` prints the overlap table of one scan (each training group's band voxels, the exact
overlap with each test group, what each margin takes out); `--plan` runs the loader's own plan (the cfg's margin, other scans, held
regions) and prints each training group's excluded cells and band voxels. On segs11 (2026-12-04) the
exact overlaps are w029-test in w028-train 1,195,048 voxels (15.9 %), w028-test in w023-train 53,803, and same-segment rounding of
114-29,950 voxels elsewhere; at 2500 um the exclusion takes 0-61 % of a training group's band voxels (PHerc0009B 61 %, PHerc0814 53 %,
PHerc1667 18-47 %, two small Paris4 groups all of theirs), at 500 um 0-47 %, at 0 um 0-21 %. Other scans of the same scroll are not
matched (that needs a registration). Tests: `holdout`, `targets`.

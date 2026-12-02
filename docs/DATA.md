# Data survey

Surveyed 2026-12-01 with anonymous HTTPS GETs (User-Agent `curl`).
Bucket base `B` = https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/ (S3 listings and object GETs).
Scan/volume properties (pixel size, energy, license) come from `metadata.min.json` (gzip on the wire). Zarr `.zattrs` carry no voxel size or energy.
Dimension_separator is `/` everywhere. Fill_value is 0 everywhere. Order is C everywhere.

## 1. Grand Prize / evaluation volumes (13 + 1 extra)

Common to all rows: zarr_format 2. Root `.zgroup` = `{"zarr_format":2}`. Root `.zattrs` = multiscales v0.4, axes z,y,x, levels `"0".."5"` with scale 1,2,4,8,16,32. Level-0 `.zarray`: dtype `|u1` (uint8), compressor `null`, chunks `[128,128,128]`, fill 0. Level-0 `0/.zattrs` is NOT FOUND. Interior chunk HEAD (`0/80/32/32` of PHerc0125) = 200. Corner chunk `0/0/0/0` = 404, consistent with an omitted all-fill chunk (not investigated further).

Reserved range = `z >= ceil(2*Z/3)`. The ceil rounding is our assumption, not a published rule.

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
number; any change rebuilds it. Before any allocation `data_open` reads MemAvailable from /proc/meminfo and what the process's control group still allows (cgroup v2:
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

**Run settings (cfg).** `sample PATH [train|test]`, `seed`, `steps`, `log_every`, `eval_every`, `ckpt_every`, `loaders` (loader
threads), `opt` (0 AdamW, 1 NorMuon, 2 adaptive Muon; passed to the net by `net_opt`, also by `ultra eval` from the checkpoint).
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
  mean >= `--hi`, 0 where <= `--lo`, 128 elsewhere). `ct` and `dep` are not copied: link the sample's.
- `ultra regcheck` measures a record's residual on random boxes: the fine scan's level nearest the fixed voxel is resampled through the map
  and the 3-D shift of best correlation against the fixed scan is reported (p50, p90, mean signed shift per axis).

Measured 2026-12-01 with `regcheck` (40 boxes of 24^3 fixed voxels): PHerc0343P 2.215 -> 8.64 um p50 1.29 um, p90 4.57 um; PHerc0500P2
2.215 -> 9.362 um 1.30 / 5.56 um; PHerc0009B 2.401 -> 8.64 um 2.03 / 7.23 um. The loader does not read `soft` yet.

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

### Soft targets in the loader: proposal (not implemented; `src/data.c` and the loss kernel are unchanged)

What the precedent says (ufsm D9, the 9 um student of a fine-scan teacher): after pooling to 8-9 um a volume-fraction target is almost all
background, 0.0-0.3 % ink per window, and no voxel is "ink" in the hard sense: a 10 um layer crossing 8.64 um voxels fills one voxel
to between 0.58 and 1 and its neighbours with the rest. Thresholding `soft` at `--hi` 0.5 keeps 78 % of a flat layer's ink mass (geometry:
10 um layer, 8.64 um voxels, uniform offset) and calls every kept voxel all ink; a tilted face or a narrow stroke keeps less. The class-set
`ink` array is therefore the stand-in, `soft` the target.

How the loader's two mechanisms carry over without a new hand-set number:

1. **Counts become masses.** Today the class weights are the inverse frequency of the kinds by voxel count, the rarest kind at 255, and a 32³
   block is drawn in proportion to the sum of the class weights of its voxels. With p = (soft - 1) / 254 on a band voxel, the ink count is
   the sum of p and the papyrus count the sum of 1 - p, per block and per sample (the sampler cache holds them as sums instead of
   counts). The inverse-frequency rule and the block mass keep their form; ink still carries a quarter of the loss mass and of the draws
   however sparse it is.
2. **The target is dithered, like the weight.** The loss is linear in the target, so a voxel given {ink} with probability p and {papyrus}
   otherwise, by the per-voxel hash of (seed, window index) the weight dither already uses, has the soft cross-entropy p · (-log q_ink) +
   (1 - p) · (-log q_papyrus) as its expectation, gradient included. This needs no change to the loss kernel or the window format (set bitmask
   + u8 weight). The alternative is a second target channel and a two-term loss in the kernel: the same expectation, less noise per step,
   one more u8 per voxel on the device path. Which of the two is gpuopt's call.
3. **Where there is no target** (`soft` = 0: under `--cov` of the points had a prediction, or no face nearby) the voxel keeps today's rule:
   other material, {papyrus, ink}, or void / ignored by its CT value.

Two consequences to know before training on it:

- With ink at 0.3 % of the band mass the papyrus weight is 255 × 0.003 ≈ 0.8, and void's lower still: most non-ink voxels of a window get
  weight 0 from the dither and a few get 1. Unbiased, but the papyrus gradient of one window rests on few voxels. If that noise shows in
  training, the fix is in the weight's scale (u16 weights, or the rarest kind above 255), not in the frequencies.
- The network's ink output is then the class-balanced posterior, not the volume fraction: a voxel with p = 0.1 is pushed towards
  0.1 × 255 / (0.1 × 255 + 0.9 × 0.8) = 0.97. The ranking of voxels is the same as p's; the value is not a fraction of ink. Today's hard
  targets behave the same way.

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
- **Local corpus copy** (option `corpus_root` / `--corpus-root DIR`; the desk's copy is /scratch/ultra-corpus): a volume found under the roots is
  read from `DIR/<scroll>/<name>.zarr` when that copy holds a `.copied` marker (`SRC LEVEL ZLIM BYTES`, written after the copy's size check) for
  its level; otherwise from the root. The volume keeps its root path as its identity (guard, norm, index cache, manifest `ct`); the manifest head
  names the corpus root. The copy holds the group and level `zarr.json`, the level's shards below the z limit and level 5, unchanged; the z limit
  is never above the marker's. `ultra ssl --corpus-root DIR --verify K` compares every copy with its root byte for byte (K random 128^3 boxes of
  the level, and level 5, below the limit). Test `ssld_corpus`.
- **Reserved guard.** A volume's limit is the lower of `norm_z_limit` and what `data_guard` accepts (the 2.403 um scan of PHerc1203 is known to
  `data_guard` by its id only: `norm_z_limit` returns the 9.362 um scan's limit for it, which is too high at level 2, 3163 against 2523). Boxes are
  placed below the limit, the context read around them is cut at it, and `ssld_load` checks both ranges again and reads through `norm_read`.
- **Held-out list** (`ssld_held`; option `held` / `--held`, default `SSLD_HELD` = `PHercParis4/20260323153942,PHerc0841`; `""` holds nothing out):
  the 137 keV Paris4 crop scan (the crop-scan transfer yardstick, docs/SSL.md "Ink target order" 2) and every scan of PHerc0841 (the
  leave-one-scroll-out scroll, ibid. 3). Matched by scroll directory and volume id in the path, like the
  reserved table: the corpus scan leaves them out, their z limit is 0, and `ssld_load` refuses a box in them whatever its z. Other loaders can call
  `ssld_held` on a path.
- **Source box and views.** A cell by its fill, the box (384^3) uniformly among the positions that hold it, moved inside the volume. 2 globals (224^3)
  and 8 locals (96^3) at offsets on the 8-voxel grid, each with one of the 48 cube symmetries, a shift in [-0.5, 0.5) voxels per axis (Catmull-Rom) and
  its own look. Every `long_every`-th draw is two 512^3 views of one 512^3 box.
- **Look** (no number set here; sources in the file's first lines): the scan's equalisation constants when a constants file is given, with the two
  levels moved by N(0, 3.7 / sqrt 2) and N(0, 5.7 / sqrt 2), the blur changed so that the response at 0.2 cycles / voxel is exp(N(0, 0.10)) times the
  equalised one (a sharper draw removes blur and is capped at none), and white noise up to a total drawn from 0.351-1.021, allowing for what the
  filter and the shift leave of the scan's own and for the rounding. Filter, shift and noise are in float; the view is rounded once.
- **Masks** (student globals, probability 0.5, ratio 0.1-0.5): blocks on the token grid, a uniformly drawn share of the ratio in blocks of 64-128
  voxels, the rest in blocks of 16-32 (512^3 views: 128-256 only). Masked voxels are set to the view's median non-mask grey; CT 0 stays 0.
  Placement toward the scorable tokens (docs/SSL.md, "Changes after the first measurements" 2): they form a box (the two views' overlap less the
  32-voxel edge band of each); while under half the masked tokens are scorable and a scorable token is still unmasked, a block is placed uniformly
  among the positions inside that box (on an axis where the block is longer, among those where it covers it), otherwise uniformly. A masked global
  with no scored token is redrawn (at most 16 times), and a pair with no scorable token has the second global's offsets redrawn (at most 64 times).
  Measured (`ssld_edge`, 400 draws): 1,882 scored tokens per 224^3 pair (1,136 with uniform placement), 30 % of masked tokens scored where the overlap
  allows at most 35 %, no masked global without one; 512^3 pairs 81,111.
- **Out, per view:** `ct` (student input), and for globals `tch` (unmasked: teacher input), `ref` (no look, shift or noise: the masked grey model's
  target), `mask`. **Cell map** `map[a][t]`: the token of the other global at the same physical place, exact because offsets are multiples of the
  token; `score[a][t]`: masked, mapped, and 32 voxels from every face of both views.
- **Descriptor** (`src/wdesc.h`): `{ct, level, box, tgt, tgt_level, kind}`; this loader fills ct, level, box, tgt_level = level, tgt = "" and
  `kind` = `WK_NONE`. Manifest: a header line
  `ssld_head seed S held LIST exclude LIST eq FILE long_every N corpus_root DIR` (the held-out list in force), then per draw
  `ssl <i> <seed> <volume> <level> <z0 y0 x0> <side> <offset redraws> <mask redraws>`.

Tests (`ultra test ssld_*`): `ssld_cellmap` (48 symmetries on either side, against voxel content), `ssld_reserved` (60,000 draws over the 14 reserved
volumes at their published shapes; a draw moved past the limit is refused), `ssld_edge` (scored tokens against voxel distances; placement reaches at least 0.75 of what the overlap allows; no masked global with a scorable
token scores none), `ssld_held` (names matched and not; a corpus holding the held-out volumes never draws them; loads moved into them refused),
`ssld_degrade` (look
draws, the float filter against `eq_apply`, measured noise and level of whole views), `ssld_draw` (a store on disk: repeated draws, loader on 1 and 3
threads, cached index give the same bytes; the corpus scan leaves held-out volumes out).

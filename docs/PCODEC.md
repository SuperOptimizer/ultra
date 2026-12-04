# pcodec: raw projection frames (u16) and the bucket ingest

`src/pcodec.c`, `src/pcodec.h` (the codec), `src/h5.c`, `src/h5.h` (a minimal HDF5 reader), `src/proj.c` (MD5 / S3 ETag, listing,
container, `ultra proj`, `ultra unproj`, `ultra pcodec`, `ultra pctomo`). Task: download the raw projection sets of PHerc0306B (2.54 TB) and PHerc0125
(2.80 TB) without keeping the raw files. Everything below was measured on 31 sample files downloaded from the two prefixes
(ESRF BM18 BLISS/LIMA HDF5, one det3 file = 100 frames of u16, 2528 x 1200 for 0306B, 2208 x 1104 for 0125).

```
ultra pcodec --dark D.h5 --flat F.h5 --proj P.h5 [--frames 100]       the table below for one acquisition
ultra proj --prefix PHerc0306B/projections/20250510062844/ --out DIR/PHerc0306B [--streams 8] [--step 1] [--limit N] [--only KEY_SUBSTRING]
           [--max-out-gb GB] [--min-free 0.1] [--dry 1]
ultra unproj --in X.upc [--out X.h5] [--f32 X.f32] [--lossy 1] [--check 1]   (--check: verify only) rebuild a source file (lossless: byte-exact, ETag checked) or write
                                                                       the float frames; a lossy file is refused without --lossy 1
ultra pctomo [--angles 2000]                                           the reconstruction test below
ultra test pcodec | pcodec_bias | pcodec_noise | proj_md5 | proj_sample   (proj_sample: ULTRA_PROJ_SAMPLES=<dir of the sample .h5>)
```

## Physics and design

The frames are shot-noise limited: 9,500-11,700 (0306B) and ~3,600 (0125) photon-equivalents per pixel behind the object, so about 9
bits of every pixel are noise. Lossless coding cannot go below that, and nothing else in the frame is worth keeping more finely than
the noise.

1. **Noise model, measured** (`pc_measure`, per acquisition, from its first dark file and first flat file, 100 frames each): read
   variance = median over pixels of the darks' temporal variance; dark level = median of the per-pixel dark means; gain = median over
   pixels of (flat temporal variance - dark variance) / flat mean, after scaling each flat frame to the mean beam intensity.
   0306B: gain 1.5634 ADU per photon, dark 293.33 ADU, read noise 4.836 ADU. 0125: 1.0400, 102.25, 2.486. Synthetic check
   (`pcodec_noise`): gain 1.2785 for 1.3, read noise 3.976 for 4, dark 290.02 for 290.
2. **Variance-stabilising transform** (generalised Anscombe): `u = 2/g sqrt(max(g (z - dark) + 3/8 g^2 + read_var, 0))`. Measured
   temporal variance of u: flats 1.036 / 1.039, darks 1.196 / 1.188 (0306B / 0125). One step of u is one noise sigma at every signal
   level.
3. **Quantisation** `q = rint(u / step)`, no dither. Every decoded pixel lies within half a step of its source in u (measured max
   0.500 step).
4. **Reconstruction without bias.** Tomography averages thousands of projections, so the mean matters more than per-pixel error.
   A cell decodes to the midpoint of the source integers it holds minus `g step^2 / 12`. The noise is about one step wide in u and
   spreads each pixel over several cells; the midpoint's error has mean `d(w^2)/dz / 12`, where w is the cell width in ADU and
   `w^2 = step^2 (g (z - dark) + ...)`, which gives `g step^2 / 12`. Two alternatives were measured and rejected:
   - Each cell's mean over the group (a stored centroid table): unbiased on average over all pixels, but at a fixed signal level the
     100-frame mean is off by up to 3.9 ADU at 1 sigma, because cells are shared by pixels of different levels.
   - The inverse transform of the cell centre (with or without the continuous `g step^2/48` term): up to 0.27 ADU at a fixed level,
     because the source values are integers. A cell's real-valued edges sit up to 1/2 ADU from the integers it holds, and with ~5
     cells under the noise this does not average out.
5. **Prediction.** q (or z, lossless) is predicted by a linear predictor over 12 causal taps: W, N, NW, NE, WW, NN of the frame;
   C, W, E, N, S of the previous frame; C of the one before; plus a constant. Weights are fitted by least squares per group on a
   subsample (frames 0 and 1 have their own spatial-only and one-frame sets), stored as 1/4096 integers. Prediction is integer and
   exact, so the decoder repeats it bit for bit.
   - Measured (entropy of the residual, 0306B, 1 sigma): previous frame alone 2.73, spatial median predictor (MED) 2.74, spatial
     least squares (LS) 2.55, spatial + temporal LS 2.35 bits.
   - The previous frames carry the flat's fixed pattern and the slow object.
6. **Entropy coding.** Residuals are mapped to 56 tokens: zigzag values below 32 directly, then exponent + next bit, with the
   remaining low bits raw.
   - Tokens are coded with rANS (32-bit state, 12-bit frequencies), one static table per frame for each of 16 contexts. The context
     is the bit length of `|r_W| + |r_N| + (|r_NW| + |r_NE|) / 2`.
   - The real coder comes within 0.5-1 % of the context-conditional entropy (e.g. 9.68 coded vs 9.65 estimated bpp lossless; 2.364 vs
     2.353 at 1 sigma).

Hand-set numbers: the step (the choice below), the 12-tap neighbourhood, the 16 contexts and 56 tokens, the 1/4096 weight scale, the
12-bit rANS precision. Everything else (gain, dark level, read noise, predictor weights, the cell table) is measured or derived.

## Results (`ultra pcodec`, 100 helical projections each = scan0005/det3_0001, 2026-12-01)

bpp = bits per pixel of the whole stream (headers, tables, CRCs included); the source is 16 bits per pixel. Error and -ln T statistics
are against the source frames. Object = T < 0.5 in frame 0, air = T > 0.9. "lnT rms" = rms change of -ln T of one projection.
"lnT mean" = mean change of -ln T of the 100-frame mean.

| step (sigma) | 0306B bpp | ratio | 0125 bpp | ratio | max err ADU (0306B / 0125) | rms err ADU | lnT rms object / air (0306B) | lnT mean object (0306B / 0125) |
|---|---|---|---|---|---|---|---|---|
| 0 lossless | 9.681 | 1.65 | 9.157 | 1.75 | 0 | 0 | 0 | 0 |
| 1/4 | 4.279 | 3.74 | 4.613 | 3.47 | 29.0 / 20.5 | 12.3 / 7.3 | 1.26e-3 / 6.2e-4 | 1.2e-7 / -1.7e-8 |
| 1/2 | 3.298 | 4.85 | 3.621 | 4.42 | 57.5 / 42.0 | 24.6 / 14.6 | 2.52e-3 / 1.24e-3 | -2.8e-7 / -1.3e-7 |
| 1 | 2.364 | 6.77 | 2.668 | 6.00 | 117.9 / 83.9 | 49.2 / 29.2 | 5.04e-3 / 2.48e-3 | 6.3e-7 / 5.8e-7 |
| 2 | 1.580 | 10.12 | 1.826 | 8.76 | 231.0 / 167.7 | 98.4 / 58.3 | 1.01e-2 / 4.97e-3 | -1.4e-8 / 1.9e-6 |

- Quantisation adds `step / sqrt(12)` sigma of uncorrelated noise. In noise standard deviation that is +0.3 % (1/4), +1.0 % (1/2),
  +4.1 % (1), +15.5 % (2). +4.1 % is what losing 8 % of the photons would do; +15.5 % is losing 25 %.
- For comparison, the shot noise of -ln T in one projection is ~0.010 per pixel (0306B, behind the object).
- **Bias of the 100-frame mean, by signal level** (decoded minus source, ADU over dark, ± standard error), 1 sigma:
  - 0306B: -0.015 ±0.012 to +0.078 ±0.120 over 8 level bins from 1448 to 16384+ ADU.
  - 0125: -0.013 ±0.007 to +0.067 ±0.043 over 9 bins.
  - Every bin at every step is within 3 standard errors of 0, and all are below 0.03 ADU where the error is below 0.01.
  - Synthetic fixed levels (`pcodec_bias`, 64 frames x 4096 px): 1 sigma within 2 standard errors at 2000-30000 ADU; +0.057 ±0.010
    ADU at 200 ADU (0.003 sigma, the residual of the first-order correction); 2 sigma +0.26 ±0.06 ADU at 2000 ADU (0.005 sigma).
- Reference general coders on 10 raw frames of 0306B: zstd -19 13.97 bpp (1.15x), xz -9 12.43 bpp (1.29x).
- Darks and flats are stored losslessly. A dark file: 606.8 MB -> 168.8 MB (4.45 bpp: the read noise is 4.8 ADU).

**What 5.34 TB becomes** (mean of the two scans' bpp, projections at the step, darks and flats lossless, <1 % of frames): lossless
~3.1 TB; 1/4: ~1.45 TB; 1/2: ~1.15 TB; 1 sigma: ~0.85 TB; 2 sigma: ~0.57 TB.


### Reconstruction test (`ultra pctomo`)

How coarse can the step go before a reconstruction shows it? The test is synthetic: there are only ~100 frames per scan locally, and no downloads were allowed.
- Scan: parallel beam with PHerc0306B's measured model (gain 1.5634, dark 293.33, read 4.836, flat 22737 ADU, ±3 % per-column fixed pattern in the flat). 512 px detector, 4 independent rows, groups of 100 frames.
- Darks and flats: 64 of each, lossless. The flat field is the mean of the flats.
- Phantom: 18 papyrus-like sheets (6 px, mu 8.8e-3/px) and three dense inclusions.
- Reconstruction: ramp-filter FBP from the source frames and from the decoded frames.
- "ring": the rms over radii 10..220 of the angular mean of (decoded rec - source rec). Per-level bias shows up here, as rings.
- "noise ring": the same statistic for (source rec - noiseless rec).

| step | rec diff / rec noise (2000 ang) | ring / noise ring, 2000 angles | ring / noise ring, 8000 angles | ring rms 2000 -> 8000 |
|---|---|---|---|---|
| 1/2 | 0.14 | 0.06 | 0.03 | 1.2e-6 -> 4.8e-7 |
| 1 | 0.29 | 0.11 | 0.07 | 2.1e-6 -> 1.2e-6 |
| 2 | 0.57 | 0.26 | 0.17 | 4.9e-6 -> 2.8e-6 |
| 3 | 0.87 | 1.98 | 2.28 | 3.7e-5 -> 3.7e-5 |
| 4 | 1.27 | 6.84 | 7.70 | 1.3e-4 -> 1.3e-4 |

Reading the table:
- Up to 2 sigma, the rings shrink as 1/sqrt(angles), the same way the noise does. They are random, not systematic, and stay below the noise's own rings.
- From 3 sigma on, they do not shrink with more angles. That is systematic bias: the noise (1/3 step wide) no longer dithers the quantiser.
- A real turn has ~13000 projections, so 3 sigma would be worse there than here.
- Mean bias inside the object at 2 sigma: 2e-7, which is 2.4e-5 of the papyrus attenuation.

**Recommendation: step 1 sigma (default); 2 sigma is the coarsest safe step, 3 and above are not safe.** It gives 6.0-6.8x (5.34 TB -> ~0.85 TB). It adds 4.1 % to the noise of every projection,
and no frame-mean bias was measurable on the real frames. 2 sigma saves another third, but adds 15.5 % noise and has a measurable
0.005 sigma level-dependent bias (synthetic) that is comparable to the noise of a 13000-projection average. 1/2 sigma (+1 % noise,
4.4-4.9x) is the choice if the user wants no visible cost.

## Speed (this desk, loaded by other agents; one core per group)

| | encode | decode |
|---|---|---|
| MB/s per thread, one group (0306B / 0125), lossless | 104 / 111 | 121 / 119 |
| MB/s per thread, lossy | 118-123 | 151-176 |
| instructions per pixel, lossless / lossy | 243 / 250 | 247 / 211 |
| 8 groups on 8 threads, 1 sigma | 742 / 682 MB/s total (93 / 85 MB/s per thread) | |

The ingest also decodes every container once before writing it, so a stream costs about 1.8x the encode time. At ~100 MB/s per
thread of encode + verify, 8 threads handle ~400 MB/s, above what the link measured so far (one stream ~36 MB/s).

## Stream and container

- **pcodec stream** (one per source file = one group of <= 100 frames, self-contained): header with step, noise model, predictor
  weights, the cell table (lossy), per-frame payload offsets and CRC-32s, and a header CRC; then per frame the 16 x 56 frequencies,
  the rANS bytes and the raw extra bits. Layout in `pcodec.h`.
  - Raw fallback (mode 2): when coding would make a group larger than its u16 frames (full-range white noise codes to ~22 bpp), the
    encoder stores the frames as raw u16 instead, losslessly. No input expands by more than the header (~1 KB per group).
  - Frames 0 .. k-1 of a group decode without the rest (`pc_decode(..., upto)`).
  - The decoder outputs f32 (the unbiased cell values) and/or u16 (rounded). The u16 rounding adds a per-cell error of up to 1/2 ADU.
  - Reconstructions should read f32.
- **Container `.upc`** (`proj.c`), one per bucket object:
  - "UPF1"; a text header (source key, size, ETag, kind dark / flat / proj / file, step; since 2026-12-04 a last line `hcrc`, the
    header CRC below).
  - The HDF5 skeleton, zstd -19: the source file with the frame bytes cut out (~47 KB per det3 file, all of the file's metadata).
  - Frame file offsets, a CRC-32 of each source frame, the pcodec stream, a CRC-32 of everything before it, "UPFE".
  - What checks what: `ultra unproj` and the skeleton reader (`upc_skeleton`) verify the whole-container CRC. The float reader
    (`upc_decode`, `upc.c`) does not make that second pass over the file (0.6 % of a whole decode of a 97.6 MB container, 3.7 % of a
    64-row band); it checks the header CRC (`hcrc`: CRC-32 of the text before that line and of the bytes from the skeleton length
    through the stream length, microseconds), and the pcodec stream checks its own header CRC and each decoded frame's CRC. A container
    written before the header CRC is checked by its whole-container CRC on a whole decode only; a band or frame-prefix read of one does
    not verify its text header, skeleton or frame tables (`ultra unproj --in X.upc --check 1` verifies one whole).
  - `ultra unproj` rebuilds the source file. For darks and flats the bytes are the source's and the S3 ETag is verified. For
    lossy projections the rebuilt file is not the original: the HDF5 layout and metadata are the source's but the frames are the
    decoded values rounded to u16, so `unproj` refuses to write it without `--lossy 1` and labels it. `--f32` writes the float decode
    (n x H x W float32, dataset order), which is what a reconstruction should read.
  - Master files (20-29 MB, with all motor positions and virtual datasets) and any other non-detector file are stored whole, zstd -19.

## Ingest (`ultra proj`)

- Lists the prefix anonymously (S3 ListObjectsV2) and processes in three phases:
  1. The non-detector files (masters).
  2. Per acquisition: the scan kinds from the master's `/N.1/technique/image_key` (2 dark, 1 flat, 0 or absent projections; the
     helical `/5.1` has none). Then the noise model from the first dark and first flat file, written to `noise.txt` (these two files
     are stored as part of the phase).
  3. Every other detector file, on `--streams` threads.
- Each object goes through memory only: GET into a buffer of the listed size, verify the size and the ETag (MD5, or the multipart
  MD5-of-MD5s with 8 MiB parts, which matches the listing), pack, decode once to verify, then write `<out>/<key>.upc` via a
  temporary file and rename.
- Resumable: an output whose header ETag matches and that ends in "UPFE" is skipped. No raw data touches a disk.
- Guards, checked before each file: `--max-out-gb` (containers already under `--out` + this run's + one half-size source per stream in
  flight) and `--min-free` (free fraction of the output file system). Either stops the run (STOP line, exit 1); nothing is skipped.
- A file that fails (download, ETag, round trip, write) is retried once, then printed as FAILED and listed at the end (exit 1).
- Link test (2026-12-01, PHerc0306B scan0005): 4 streams 32-35 MB/s each, ~92 MB/s total; 8 streams 15-25 MB/s each, ~110-120 MB/s
  total (the link, ~1 Gbit/s). Max RSS 5.2 GB (4 streams), 9.2 GB (8). Real bulk ratio at 1 sigma 6.69-6.77x.
- Memory per stream: ~600 MB source + ~600 MB q + output, so 8 streams stay near 12 GB.
- An acquisition without darks or flats stores its projections losslessly.
- HTTP: libcurl, user agent "curl", nothing else sent.

## HDF5 reader (`h5.c`)

- Superblock v0.
- v1 and v2 object headers, with continuation blocks.
- Groups: old-style (symbol table, v1 B-tree, local heap), compact link messages, and dense groups (the fractal heap: direct root
  block, or an indirect root with direct children, scanned for link messages).
- Datasets: fixed-point; layout v3 compact, contiguous, or chunked with a v1 chunk B-tree and one chunk per frame; no filters.
- `h5_dataset` gives the frame offsets; `h5_int` reads a scalar.
- Verified against libhdf5 (`H5Dget_chunk_info` through ctypes, a scratch oracle not in the tree) on all 30
  readable sample det3 files: the frame offsets are identical. The truncated file is refused by both.
- `image_key` read from both 0306B masters: scans 2 dark, 3 flat, 4 and 6 projections, 7 flat; 5 (helical) has none.

## Tests

- `pcodec`: sizes 6x40x64, 3x37x53, 1x1x1, 2x2x3, 4x5x1, 1x1x7, synthetic frames with and without 0 / 65535 extremes, steps 0, 1/4,
  1/2, 1, 2. Lossless exact; lossy: the decoded value's cell equals the source's; a prefix of frames decodes; truncated, payload-flipped
  and header-flipped streams are refused. Full-range white noise: coded it would be 22.05 bpp (1.38x expansion); the raw fallback
  takes it, and the test checks it stays at 16 bpp plus the header.
- `pcodec_bias`: fixed levels 200-30000 ADU at 1/2, 1 and 2 sigma.
- `pcodec_noise`: the noise model on synthetic darks and flats with beam drift.
- `proj_md5`: RFC 1321 vectors, multipart ETag.
- `proj_sample` (skipped unless ULTRA_PROJ_SAMPLES names the directory with the sample files): the reader's frame offsets against libhdf5's; a sample file's ETag; container
  round trip lossless byte-exact and lossy within the cell (u16 rounding allowed); a corrupt container refused by `unproj`'s
  whole-container CRC.
- `upc_hcrc` (skipped without the PHerc0306B container in /data/recon-upc-cache): an old-form container decodes, the same rewritten with
  a header CRC decodes to the same floats; bit flips in its text header, skeleton, frame tables and stream length are refused by
  `upc_decode`; in the old form a flipped text byte is refused by a whole decode, not by a band.

## Predictions

`ultra zrecomp` re-encodes published u8 prediction zarrs (zarr v2, blosc) with volcomp into local zarr v3 stores of 1024^3 shards, one output per quality from one download; resumable (valid shards are skipped), with ETag and read-back checks, `--max-out-gb` / `--min-free`, `--check 1` (re-reads the output against the source), `--sample N` (quality against error) and `--probe N --list` (value statistics and a size estimate for any u8 array). PHercParis4 ink-3d fullsup is kept at q1 for levels 2-5 (about 2.6x, rms 1.88 grey levels) and q2 for level 1. volcomp suits graded maps only: binary 0/255 masks (the published surface predictions) grow 5-8x and are better kept as published.

#pragma once
#include <stddef.h>
#include <stdint.h>

/* pcodec: u16 projection-frame codec (docs/PCODEC.md). One stream = one group of frames of one detector (a source file, <= 100
   frames), self-contained. Lossless (step 0) or noise-bounded lossy: the generalised Anscombe transform (GAT) of the measured
   noise model, u = 2/g sqrt(max(g (z - offset) + 3/8 g^2 + rvar, 0)), has unit noise variance; q = rint(u / step), and a cell
   decodes to the midpoint of the source integers it holds minus g step^2 / 12 (a stored table): with the noise spreading each pixel over
   several cells this makes every pixel's mean over many frames unbiased; a table of cell means would be unbiased only on average over
   all pixels, and the inverse transform of the cell centre is off by up to 1/2 ADU per cell. q (or z) is predicted by a least-squares linear predictor over 6 causal pixels of the frame, 5 of
   the previous frame and 1 of the one before (weights fitted per group, stored), and the residuals are rANS coded with 16 contexts.

   Stream (little-endian): "UPC1" u8 version 1, u8 mode (0 lossless, 1 lossy, 2 raw), u16 0 | u32 H, W, n | f32 step, gain, offset, rvar |
   i32 w[3][13] (x 1/4096; frame 0, frame 1, frames >= 2) | u32 ncell | f32 cell[ncell] | u64 off[n + 1] (frame payloads, from the
   payload start) | u32 crc[n] (CRC-32 of each payload) | u32 CRC-32 of the header so far | payloads.
   Payload: u16 freq[16][56] (12-bit, per context) | u32 rans bytes | rANS bytes | the raw extra bits, LSB first.
   Mode 2 (raw fallback, chosen by the encoder whenever coding would make the group larger, e.g. full-range white noise): step, model,
   weights and ncell 0, each payload the source frame as little-endian u16; lossless whatever step was asked for. */

typedef struct { float gain, offset, rvar; } pc_noise;   /* ADU per photon, dark level (ADU), read-noise variance (ADU^2) */

size_t pc_bound(int H, int W, int n);
/* frames: n pointers to H x W frames; step in noise sigmas, 0 = lossless (m unused). Returns the stream length; 0 (a message on stderr)
   when step is too fine for the model (over 65534 levels) or memory runs out */
size_t pc_encode(const uint16_t *const *frames, int n, int H, int W, float step, const pc_noise *m, uint8_t *dst);
/* the stream s of len bytes decodes to frames: lossless exactly, lossy within 1.5 steps of each pixel in the GAT domain of m. 0 / -1 */
int pc_check(const uint16_t *const *frames, int n, int H, int W, const uint8_t *s, size_t len, const pc_noise *m);
/* the stream's shape; 0 ok, -1 not a valid header */
int pc_info(const uint8_t *s, size_t len, int *H, int *W, int *n, float *step);
/* decode frames 0 .. upto-1 (upto <= n) into f32 (lossy: the cell means; lossless: exact) and/or u16 (rounded); either may be nullptr.
   0 ok, -1 corrupt (CRC, bounds) */
int pc_decode(const uint8_t *s, size_t len, int upto, float *f32, uint16_t *u16);
/* the same, only rows [r0, r1) of each frame into f32 (upto x (r1 - r0) x W): the decoder still runs over whole frames, the memory
   is the band's (recon) */
int pc_decode_rows(const uint8_t *s, size_t len, int upto, int r0, int r1, float *f32);
/* noise model from dark frames and flat frames (u16, nd and nf frames of H x W): median per-pixel temporal read variance, dark level
   (median of the per-pixel dark means), gain = median over pixels of (flat variance - dark variance) / flat mean, with each flat frame
   scaled to the mean beam intensity first */
pc_noise pc_measure(const uint16_t *dark, int nd, const uint16_t *flat, int nf, int H, int W);

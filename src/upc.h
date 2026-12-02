#pragma once
#include <stddef.h>
#include <stdint.h>
/* frames of one projection container: n frames of H x W float32 (lossy: the unbiased cell values; lossless: exact), dataset order */
typedef struct { float *f; int n, H, W, Hfull; float step; } upc_frames;   /* H: rows held (a band), Hfull: the frame's */
/* decode frames 0 .. upto-1 (upto <= 0: all) of a container in memory / on disk, all rows (r1 <= r0) or rows [r0, r1).
   0 ok, -1 corrupt or unreadable. Caller frees F->f. */
int upc_decode(const uint8_t *c, size_t n, upc_frames *F, int upto, int r0, int r1);
int upc_read(const char *path, upc_frames *F, int upto, int r0, int r1);
/* text header value of key ("kind", "step", "source", ...). 0 / -1 */
int upc_field(const uint8_t *c, size_t n, const char *key, char *out, size_t cap);
/* the stored HDF5 skeleton (for frame files) or the whole file (for masters and other non-detector files); caller frees */
uint8_t *upc_skeleton(const uint8_t *c, size_t n, size_t *len);

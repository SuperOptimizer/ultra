#pragma once
#include <stdint.h>
enum { H5_MAXF = 4096 };
/* one fixed-point little-endian dataset, split along its first dimension (frames) */
typedef struct {
    int ndim, esize, sign;
    uint64_t dim[4], fbytes, addr, csize;
    uint32_t chunk[5];
    uint64_t frame[H5_MAXF];   /* file offset of each frame's bytes (~0: not allocated) */
    uint8_t ok[H5_MAXF];       /* frame lies wholly inside the file image */
} h5ds;
/* superblock v0, v1 object headers and groups, layout v3 contiguous or chunked with one chunk per frame span, no filters. 0 / -1 */
int h5_dataset(const uint8_t *b, uint64_t n, const char *path, h5ds *D);
/* a scalar (or one-element) fixed-point dataset, compact or contiguous, e.g. /2.1/technique/image_key. 0 / -1 */
int h5_int(const uint8_t *b, uint64_t n, const char *path, int64_t *v);
/* a whole numeric dataset (fixed point or IEEE float; contiguous, compact, or chunked 1-D with deflate / shuffle) as doubles, *count
   elements in C order; nullptr if absent or unsupported. Caller frees. */
double *h5_read(const uint8_t *b, uint64_t n, const char *path, uint64_t *count);
/* one scalar numeric dataset as a double. 0 / -1 */
int h5_double(const uint8_t *b, uint64_t n, const char *path, double *v);

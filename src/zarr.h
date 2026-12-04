#pragma once
#include "json.h"
#include <stdint.h>

/* 3-D u8 zarr arrays, v2 (.zarray) or v3 (zarr.json), local path or https URL. A 2-D array (y, x) reads as shape (1, y, x).
   Read codecs: raw, blosc, zstd, volcomp (v3), sharding_indexed (v3). Write: local, unsharded, raw or blosc-zstd. */
typedef struct zarr zarr;

/* cache_dir: disk object cache for an https source (nullptr: none); all arrays of the process opened with the same cache_dir share one
   budget, the cache_bytes of the latest such open */
zarr *zarr_open(const char *url_or_path, const char *cache_dir, int64_t cache_bytes);
void zarr_close(zarr *);
const int64_t *zarr_shape(const zarr *);
const int *zarr_chunks(const zarr *);     /* storage chunk (inner chunk when sharded) */
double zarr_voxel_um(const zarr *);        /* 0 if unknown */
const char *zarr_codec(const zarr *);      /* e.g. "v3 sharding 1024^3 / volcomp q=8" */
/* any box, absent chunks and outside the array = fill; 0 ok, -1 error */
int zarr_read(zarr *, const int64_t lo[3], const int64_t n[3], uint8_t *dst);
/* RAM cache of decoded chunks, shared by all arrays (default 2 GiB) */
void zarr_cache_cap(int64_t bytes);
/* on: a read that covers only part of a volcomp chunk decodes just the substreams (16 z x 32 y x 128 x slabs) holding its rows
   and leaves the RAM cache alone; for readers whose boxes rarely share chunks (the training loader). Off by default */
void zarr_partial(zarr *, int on);

/* new local array; blosc: 0 raw, 1 blosc-zstd; attrs: a JSON object text or nullptr */
zarr *zarr_create(const char *path, int v3, const int64_t shape[3], const int chunk[3], int blosc, double voxel_um, const char *attrs);
/* any box inside the array; all-zero chunks are not stored. Threads may write disjoint chunk sets at once. 0 / -1 */
int zarr_write(zarr *, const int64_t lo[3], const int64_t n[3], const uint8_t *src);

/* group or array attributes (json_free them); nullptr if none */
json *zarr_attrs(const char *url_or_path);
int zarr_group_create(const char *path, int v3, const char *attrs);
/* v2 OME-NGFF 0.4 pyramid: levels 1..nlevels-1 of the group from its v2 array "0" by 2x mean, and the multiscales .zattrs */
int zarr_pyramid(const char *group, int nlevels);

#pragma once
/* A tile is a box of voxels: origin (z, y, x), box b = bz | by << 10 | bx << 20, at most TILE_P voxels and a
   (bz + 2)(by + 2)(bx + 2) halo of at most TILE_H positions. Every voxel of the window is in exactly one tile. */
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
enum { TILE_P = 512, TILE_H = 1152 };
typedef struct { int z, y, x, b; } tile;
/* the tiles of window n into t (nullptr: count only); returns the count */
size_t tiles_make(const int n[3], tile *t);
#ifdef __cplusplus
}
#endif

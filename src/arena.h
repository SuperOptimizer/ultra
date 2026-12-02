#pragma once
/* Arenas (docs/SSL.md 1, 4a): several crops in one device volume. A crop is a box with sides that are multiples of 32; crops of one
   arena are ARENA_SEP zero voxels apart. Zero is the skip value (NETSPEC 5), and ARENA_SEP is one cell of the coarsest grid
   (2^5 voxels), so the separator is a skipped cell at every level and a conv at any level reads across it exactly what it reads
   beyond the edge of a window: a packed crop computes what the crop alone computes (`ultra test gtile`; with crops abutting it
   does not). Nothing here touches the device: an arena is an ordinary window for gnet_fwd / gteacher_fwd. */
#include <stddef.h>
#include <stdint.h>
enum { ARENA_SEP = 32 };
typedef struct { int n[3]; int arena, o[3]; } acrop;   /* in: the sides (z, y, x); out: its arena and its origin there */
/* nc crops into arenas of at most maxvox voxels each (the caller's device budget: gnet_bytes is linear in the voxels). Crops of
   one size share arenas, on the grid of crops with the smallest volume; sizes are not mixed. an[k]: the sides of arena k (room for
   nc). Returns the arenas, or -1 (message on stderr) when a side is not a positive multiple of 32 or a crop alone exceeds maxvox */
int arena_pack(acrop *c, int nc, size_t maxvox, int (*an)[3]);
/* a byte volume of the crop into / out of the arena's (ct, set, weight: the caller zeroes the arena first, so separators stay 0) */
void arena_put(uint8_t *a, const int an[3], const uint8_t *crop, const int n[3], const int o[3]);
void arena_get(const uint8_t *a, const int an[3], uint8_t *crop, const int n[3], const int o[3]);
/* the crop's cells of a tap of the arena (net_gpu.h: fp32 [cell][C] on the grid an >> level) into out [cells of the crop][C] */
void arena_tap(const float *tap, const int an[3], int level, int C, const int n[3], const int o[3], float *out);

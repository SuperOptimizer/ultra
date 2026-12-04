#pragma once
/* The test exclusion (docs/DATA.md 10): a training sample's labelled voxels within cfg test_margin_um of a test sample's labelled voxels
   on the same scan are taken out of its targets, so that no held-out label (and no ink within one inference crop of one) is trained on.
   Scans are matched by scroll and volume id (hx_scan_key); positions by the groups' ct_origin (or box_level0) and level. Footprints are
   level-0 boxes; the exclusion is a grid of HX_CELL^3-voxel cells over the training sample, a cell excluded when any of its points can lie
   within the margin of a footprint box (rounded out, never in). Also the presence of shards (hx_missing): a target store being written
   reads its unwritten shards as fill. */
#include <stddef.h>
#include <stdint.h>

/* exclusion cell, footprint cell (voxels of the sample's level). A footprint cell of 16: a Paris4 test group of 1.3e8 band voxels is about
   1e6 boxes, not 6e7 at 4; the rounding out it adds (one cell) is inside the margin's own scale */
enum { HX_CELL = 16, HX_FOOT = 16 };

typedef struct { int64_t lo[3], hi[3]; } hbox;   /* level-0 voxels, hi exclusive */
typedef struct { hbox *b; size_t n, cap; int64_t vox; } hfoot;
typedef struct { uint8_t *g; int64_t n[3]; uint64_t sig; int64_t ncell; } hxgrid;   /* g: nullptr when nothing is excluded */

void hx_scan_key(const char *source, char *key, size_t n);   /* "<object>/<volume id>" of a source URL or path */
/* present chunk coordinates of a local array (nftw of its keys); ch: its (outer) chunk shape. 0, or -1 (not a local array, no metadata) */
int hx_chunks(const char *arr, int64_t ch[3], int64_t (**out)[3], size_t *n);
/* the footprint of a label group: its voxels with dep != 0 (every target voxel has one), as HX_FOOT^3 cells in level-0 boxes. org: the
   group's voxel 0 in voxels of the scan's level `level`. 0 / -1 */
int hx_foot_group(const char *group, const int64_t org[3], int level, hfoot *f);
void hx_foot_box(hfoot *f, const int64_t lo0[3], const int64_t hi0[3]);
/* every voxel of a label group with dep != 0, in the group's voxels: cb(u, v). 0 / -1 */
int hx_each_dep(const char *group, void (*cb)(void *u, const int64_t v[3]), void *u);
void hx_foot_free(hfoot *f);
/* the exclusion grid of a sample of shape S at org (voxels of level `level`) against footprints; margin in voxels of that level. 0 / -1 */
int hx_grid(const hfoot *const *f, int nf, const int64_t org[3], int level, const int64_t S[3], double margin, hxgrid *x);
void hx_grid_free(hxgrid *x);
void hx_grid_or(hxgrid *x, hxgrid *y);   /* x |= y (one sample's two grids, the same shape); y is freed */
/* the box at lo (sample voxels) of extent m: dep 0, ink LABEL_UNK and soft 0 in excluded cells (no target there); the band voxels taken out */
int64_t hx_clear(const hxgrid *x, const int64_t lo[3], const int64_t m[3], uint8_t *ink, uint8_t *dep, uint8_t *soft);

/* ---- across scans of one scroll (rev-data 5) ----
   The scroll of a scan key ("<object>/<volume id>"): the object; a key of another form is its own scroll (it matches only itself) */
void hx_scan_scroll(const char *key, char *scroll, size_t n);
/* the held-out regions every training run keeps (cfg held_regions 1, the default): level-0 boxes in a scan's own frame, carried to the
   scroll's other scans like a test sample's footprint. i-th region: 0, or -1 past the end */
int hx_held(int i, const char **scan, hbox *b, const char **why);
#include "xreg.h"
/* a map of level-0 boxes from scan a to scan b of one scroll: one registration record (either direction) or two to a common fixed scan,
   under root/<scroll>/transforms/<moving id>_to_<fixed id>. 0 found, 1 no record joins them, -1 a record that cannot be read */
typedef struct { int n, fwd[2]; xreg r[2]; double dm[2]; char dir[2][1024]; } hxmap;
int hx_map_open(const char *root, const char *a, const char *b, hxmap *m);
void hx_map_close(hxmap *m);
/* the box of b's level-0 voxels that can hold a point of `in` (a's level-0 voxels): the corners mapped, and the field's largest displacement
   added (|D| <= dm), rounded out. Holds the exact image (an affine map takes a box into the hull of its corners) */
void hx_map_box(const hxmap *m, const hbox *in, hbox *out);
void hx_map_foot(const hxmap *m, const hfoot *in, hfoot *out);

/* shards of `ref` (local) with no counterpart in `arr` (local); -1 when either cannot be listed (remote) */
int64_t hx_missing(const char *ref, const char *arr);
/* the same, counting only shards of ref whose z extent meets [zlo, zhi) (inside 1) or the rest (inside 0; zhi <= zlo: every shard) */
int64_t hx_missing_z(const char *ref, const char *arr, int64_t zlo, int64_t zhi, int inside);

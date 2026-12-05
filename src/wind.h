#pragma once
/* Winding, side and envelope labels from published surfaces (wind-1 design note, /home/forrest/wind-work/DESIGN.txt; `ultra wind`).

   Sheets are published surfaces with a winding q per vertex, continuous along the sheet and growing outward (q = K + dir phi, phi the
   azimuth about the umbilicus / 2 pi unwrapped along the mesh grid). A gauge group is a set of sheets numbered together: only q
   differences inside a group carry information; no absolute turn number is ever a target.

   The sheets are rasterised onto a box grid (wind_grid_add); wind_fields then gives every voxel of a crop of the grid:
     a = the nearest sheet voxel (exact Euclidean feature transform); b = the first sheet voxel of another wrap met by a ray from the
     voxel pointing away from a (on a sheet voxel: both ways along its normal), by sphere tracing on the distance field (no sheet is
     skipped), up to rmax voxels. Bracketed iff a, b are of one group and q_b - q_a is within 1/4 turn of +-1 (consecutive wraps);
     in / out = the one with the lower / higher q:
       t = d_in / (d_in + d_out)      phase, 0 on the inner sheet           stored round(252 t) mod 252        (rows 1-2)
       W = q_in + t (q_out - q_in)    continuous winding                     stored round(63 W) mod 252 (W mod 4) (rows 3-4)
       s = d_in + d_out               spacing in voxels                      stored round(32 log2 s), 1..254   (row 5)
     side (row 6): not here; wind_side_depth (the depth through the papyrus sheet from its recto face, from the CT).
     envelope (row 14): 1 bracketed, or with sheets on both sides, or inward of a sheet (needs the axis), or outward of a wrap that is
     not the group's outermost; 0 outward of the outermost wrap by more than half the group's median spacing, only when the source's
     outermost wrap is the scroll's last (outer_complete); else unknown.
   Codes: 255 unknown (phase, mod4, side, env), 0 unknown (dens), comp 255 none. */
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

enum { WIND_PERIOD = 252, WIND_UNK = 255, WIND_GROUPS = 254 };
/* wknown bits */
enum { WK_PHASE = 1, WK_MOD4 = 2, WK_DENS = 4, WK_SIDE = 8, WK_ENV = 16, WK_CT0 = 32, WK_RES = 64, WK_SHEET = 128 };

typedef struct wind_grid wind_grid;
double wnow(void);   /* monotonic seconds (stage timings) */
/* fn(u, b, e) over [0, n) in chunks, on the process's threads (ultra_threads, at most 64) */
void wind_pfor(long n, long chunk, void (*fn)(void *, long, long), void *u);
/* a grid of n[0] x n[1] x n[2] voxels (z, y, x); nullptr when out of memory */
wind_grid *wind_grid_new(const int n[3]);
void wind_grid_free(wind_grid *);
/* rasterise one sheet: zyx [h][w][3] vertex positions in grid voxels (z, y, x; the voxel centre is the integer point), q [h][w] its
   winding (NaN: invalid vertex), group 0..WIND_GROUPS-1, src: a source id (0..254) kept per voxel for the provenance counts. Quads
   with four valid corners whose q spread is under 1/4 turn are sampled at most 1/2 voxel apart; each sample marks its nearest voxel.
   Two samples of one group in a voxel more than 1/4 turn apart make it a conflict (a sheet whose wrap is unknown); a voxel already
   held by another group keeps the first. yield: the sheet yields to the reference sources (yield 0) of its group, ufsm wind_assign's
   rule for a second generation put into the first's gauge (qB): its samples on a reference voxel are not taken: within 4/18 turn of it the same
   wrap (ufsm codes-merge), beyond 1/2 turn another wrap, dropped and counted in *dropped (nullptr: not counted; wind-assign's dropped
   cells), between the voxel becomes a conflict. Returns the samples that fell inside the grid, -1 bad group */
long wind_grid_add(wind_grid *, const float *zyx, const float *q, int w, int h, int group, int src, int yield, long *dropped);

typedef struct {
    double rmax;            /* ray reach in voxels (<= 0: the grid's diagonal) */
    int outer_complete;     /* the sources' outermost wrap is the scroll's last: envelope 0 outside it */
    const double *qmax;     /* [WIND_GROUPS] the largest q of each group over its whole surfaces (nullptr: the grid's) */
    /* the umbilicus at grid z: (cy, cx) in grid voxels; nullptr: no axis (no inward / outward tests: envelope only where bracketed,
       no q-sense check) */
    void (*axis)(void *ud, double z, double *cy, double *cx);
    void *axis_ud;
    /* nullptr, or 1 when the gap between two consecutive sheets (their positions, inner then outer, grid voxels) skips CT layers: its
       voxels get no phase / mod 4 / density (the envelope stays), counted in skip_ct, and the sheets' spacing ignores it (user, 2026-12-04:
       Paris4 fit strips that merge wraps) */
    int (*skip)(void *ud, const double in[3], const double out[3]);
    void *skip_ud;
    /* nullptr, or [255] per source id (wind_grid_add src): nonzero when the source's sheet lies on no papyrus in the box (a fit strip
       through air; the command's CT profile test). Its sheet voxels and every gap with it on either side get no phase / mod 4 / density
       (the envelope stays), counted in air_sheet / air, and the sheets' spacing ignores such gaps (lead for the user, 2026-12-05: a switch) */
    const uint8_t *air;
    /* nullptr, or [2 x 255]: per yielding source id, the subsampled bracketed pairs (before the skip and air tests) of one of its sheet
       voxels with a reference sheet of its group (mix[s]), and of them the outer sheet radially outward (mix[255 + s]): a yielding
       source in another turn's gauge than the reference sheets puts its wraps between theirs in reverse */
    _Atomic size_t *mix;
    /* the q-sense check counts a pair only when the pair's direction (inner to outer sheet) and the radial line about the axis have
       |cos| >= sense_cos (0: every pair); others are not checkable (sense_nc). row_step > 1: a check only, every row_step-th crop row in
       z and y labelled (the rest left as they were) */
    double sense_cos;
    int row_step;
} wind_params;

typedef struct { uint8_t *phase, *mod4, *comp, *dens, *side, *env, *known; } wind_out;   /* each m[0] m[1] m[2] voxels */
typedef struct {
    size_t voxels, sheet, conflict, bracketed, phase, mod4, dens, side, env1, env0;
    size_t no_site, edge, same_wrap, skipped_wrap, odd_step, other_group, conflict_hit, far, off_edge;   /* why voxels are not bracketed */
    size_t skip_ct;             /* bracketed voxels whose gap skips CT layers (wind_params skip): unlabelled, not in bracketed */
    size_t sense_n, sense_out;  /* bracketed (subsampled) pairs that keep their labels, checked against the axis; of them, the outer sheet radially outward */
    size_t sense_n_all, sense_out_all;   /* the same over every bracketed pair (before the skip and air tests) */
    size_t sense_nc;                       /* subsampled pairs not checkable (|cos| under sense_cos) */
    size_t sense_bins[3][10][2];           /* subsampled pairs by kind (reference-reference, mixed, yielding-yielding) and |cos| tenth: n, outward */
    size_t skip_calls_memo, skip_calls_vox;   /* skip tests run: once per sheet voxel and side (memo), per voxel (no gap from its sheet voxel that way) */
    size_t air, air_sheet;      /* pair voxels / sheet voxels unlabelled because a sheet lies on no papyrus (wind_params air) */
    double s_med[WIND_GROUPS];  /* median spacing per group over bracketed voxels (0: none) */
    int groups;                 /* groups seen in the crop */
    double t_edt, t_rays, t_env;   /* seconds: the feature transform, the per-voxel rays (with the skip test), the envelope pass */
} wind_info;

/* labels of the crop lo .. lo + m of the grid into o (the CT 0 and reserved bits are the caller's: wind_known_bits) */
int wind_fields(wind_grid *, const wind_params *, const int lo[3], const int m[3], wind_out *o, wind_info *info);
/* per voxel of the crop: ct == 0 -> WK_CT0; level z (crop plane + z_off) >= z_res (>= 0) -> WK_RES */
void wind_known_bits(uint8_t *known, const uint8_t *ct, const int m[3], long z_off, long z_res);

/* grid internals for the command's checks (offset profile): per voxel q (NaN none or conflict), group (255 none), source, normal */
const float *wind_grid_q(const wind_grid *);
const uint8_t *wind_grid_group(const wind_grid *);
const uint8_t *wind_grid_src(const wind_grid *);
const int8_t *wind_grid_normal(const wind_grid *);   /* [3][V] (z, y, x) x 127, 0 0 0 where no sheet */
const int32_t *wind_grid_site(const wind_grid *);    /* the nearest sheet voxel (after wind_fields), -1 none */

/* Row 6 (lead's decision 2026-12-04): for every papyrus voxel (CT >= iso; CT 0 is no data) the fraction through its sheet from the recto
   face, t = d_recto / (d_recto + d_verso), stored round(254 t), 255 unknown. The faces are the iso crossings of the CT (ct: the grid's
   shape, trilinear, half-voxel steps, linear between steps) along the nearest labelled sheet's normal (that sheet within 2 reach of the voxel), oriented outward about the axis,
   each within reach[group] voxels (half the group's median spacing); recto > 0: the recto face is the inner (umbilicus) one. Needs
   wind_fields first (the feature transform). Returns the voxels labelled */
size_t wind_side_depth(const wind_grid *, const uint8_t *ct, const int lo[3], const int m[3], double iso, const double *reach, int recto,
                       void (*axis)(void *, double, double *, double *), void *ud, uint8_t *side);

/* The rows-3-4 loss (reference, not wired): gauge-free with a continuous gauge per component. zc, zs: the two predicted planes;
   mod4 / comp: the stored codes; w: weights (nullptr: 1 where mod4 and comp are known). u = e^{2 pi i W / 4}; per component
   L_c = min_|g|=1 sum w |z - g u|^2 = sum w (|z|^2 + 1) - 2 |sum w z conj(u)|; the loss is sum_c L_c / sum_c sum w (1 - rho_c^2),
   rho_c = |sum w u| / sum w: a constant output scores 1 at best, the truth 0. gc / gs (nullptr: none): dLoss/dz. *den: the denominator */
double wind_mod4_loss(const float *zc, const float *zs, const uint8_t *mod4, const uint8_t *comp, const float *w, size_t n, float *gc, float *gs, double *den);

/* 1 when the CT (ct: n voxels, trilinear) along the straight segment a -> b (voxels of ct; a sheet pair's positions) holds a layer the
   labels skip: in half-voxel steps, smoothed by a Gaussian of sigma one voxel (reflected ends), a run >= iso of minrun samples or more
   touching neither end. 0 also when the segment leaves ct, meets CT 0 (no data: not tested), or is under 1.5 or over 2047 voxels long */
int wind_ct_layer(const uint8_t *ct, const int n[3], const double a[3], const double b[3], double iso, int minrun);

#pragma once
#include "equal.h"
#include "wdesc.h"
#include <stddef.h>
#include <stdint.h>

/* Unlabelled two-view loader for self-distillation (docs/SSL.md 1 "Crops", "Masking"; 4b). Draw i of a seed is one source place: a box of
   an unlabelled CT volume at its 8-9 um pyramid level, and views cut from it (2 global, n local), each with its own cube symmetry, sub-voxel
   shift and scan look; block masks on the student's globals; and the cell map between the two globals. A pure function of (seed, i) and
   the corpus index. No voxel of a reserved range is read: every source box, and the context read around it, ends below the volume's limit. */
enum {
    SSLD_TOK = 8,       /* token side in voxels: decoder level 3 (docs/SSL.md 1, dense head) */
    SSLD_EDGE = 32,     /* a scored token lies at least this far from every face of both views (docs/SSL.md 2, position leak) */
    SSLD_CELL = 32,     /* corpus index cell, voxels of the working level */
    SSLD_PAD = 16,      /* context read around a source box for the look filters and the shift (eq_radius of the constants in use is at most 12) */
    SSLD_MAXV = 18,     /* views per draw */
};

typedef struct {
    int box, global, nglobal, local, nlocal;   /* sides in voxels, multiples of 32; the globals' offsets in the box are multiples of SSLD_TOK */
    int long_range;                            /* masks of the 128-256 voxel scale only (512^3 globals) */
} ssld_shape;
#define SSLD_SHAPE_STD ((ssld_shape){384, 224, 2, 96, 8, 0})    /* docs/SSL.md 1 */
#define SSLD_SHAPE_LONG ((ssld_shape){512, 512, 2, 0, 0, 1})    /* two views of one 512^3 box */

typedef struct {
    const char *roots;      /* comma list of directories holding <scroll>/volumes/<id>-<um>um-*.zarr or <scroll>/<id>-<um>um-*.zarr; the first that has a volume's levels wins */
    const char *index;      /* cache file of the non-mask cell tables (built from the level-5 arrays when absent or stale); nullptr: not kept */
    const char *norm_dir;   /* ultra norm JSON directory (each scan's noise and levels); nullptr: corpus medians */
    const char *eq_json;    /* ultra eq --table constants; nullptr: no equalisation, each view's look is a jitter about the scan's own */
    const char *exclude;    /* comma list of substrings: volumes whose path contains one are left out (e.g. "PHercParis4,pag0") */
    const char *corpus_root; /* local corpus copy (<corpus_root>/<scroll>/<name>.zarr with a ".copied" marker): a volume found under the roots
                                is read from there when its copy is complete for the level, else from the root; it keeps its root path as its
                                identity (guard, norm, index, manifest); nullptr or "": roots only */
    const char *held;       /* held-out list, "scroll" or "scroll/volume id" entries, comma separated; nullptr: SSLD_HELD; "": none */
    uint64_t seed;
    ssld_shape std, lng;     /* box = 0: SSLD_SHAPE_STD / SSLD_SHAPE_LONG */
    int long_every;         /* draw i uses lng when i % long_every == long_every - 1; 0: never */
    int threads;            /* for building the index (0: ultra_threads, at most 8) */
    /* registered pairs (cross-scan views): draw i is a pair when it is not long and i % pair_every == pair_every - 1 (1: every draw); 0: none */
    int pair_every;
    const char *xforms;     /* directory holding <scroll>/transforms/<moving id>_to_<fixed id> registration records; nullptr: SSLD_XFORMS */
    int pair_mask;          /* pairs: block masks on the globals as in a standard draw; 0: no masks (the views differ by scan, not by masking) */
    int views_gpu;          /* 1: ssld_load reads the voxels but makes no view (ct, tch, ref stay nullptr; raw and each view's base and seed are
                               kept): the views are made on the device by ssl_views (cfg `ssl_views gpu`). 0: on the host, as always */
    int edge;               /* standard draws: scored tokens this far (voxels, a multiple of SSLD_TOK) from every face of both views; 0: SSLD_EDGE */
    double mask_scale;      /* standard draws: the block masks' sides (16-32 and 64-128 voxels) times this, at least one token; 0: 1 */
} ssld_opt;
/* the standard draw scaled to globals of side g (a multiple of 32; 0: 224): box, locals, scoring edge and mask blocks in proportion to
   SSLD_SHAPE_STD's 224 (box and locals rounded to 32, at least the global and 32; edge rounded to a token, at least one), into o */
void ssld_scale(ssld_opt *o, int g);
int  ssld_edge(const struct ssld_src *);   /* the standard draws' scoring edge in voxels (SSLD_EDGE or ssld_opt.edge; nullptr: SSLD_EDGE) */
#define SSLD_XFORMS "/vesuvius/nas/volcomp"

typedef struct {
    int n, global;          /* side; 1 = global (teacher and student), 0 = local (student only) */
    int64_t o[3];           /* origin in the volume at the level (source axes z, y, x) */
    int perm, flip;         /* output axis a reads source axis ssld_perm[perm][a], reversed if bit a of flip */
    double shift[3];        /* source axes, voxels in [-0.5, 0.5): output voxel centres sample the source this far from its voxel centres */
    eq_filter look;         /* the scan's equalisation composed with this view's level and edge-response draw (eq_apply) */
    double noise;           /* white sigma added after the filter and the shift */
    double d_air, d_pap, d_resp, noise_total;   /* the draws: level changes (u8), log response change at 0.2 cycles / voxel, total noise aimed at */
    double d_raw;           /* the draw of the base response: this share of the way, in log response at 0.2 cycles / voxel, from the scan's
                               equalised edge response (0) to its own, as stored (1) */
    /* what ref has (no look, shift or noise), for targets computed from ref (ssl_geom): its edge blur sigma in view voxels, and the air and
       papyrus grey of its scan. A pair's second global: the other scan's, its blur carried to this grid with the trilinear resampling's
       variance (1/6 of an other-scan voxel squared per axis, averaged over the sub-voxel offset) */
    double blur, air, pap;
    int masked, nmask;      /* globals: this view is masked for the student; masked tokens */
    double ratio;
    uint8_t fill;           /* median grey of the view's non-mask voxels: what masked voxels are set to */
    /* ssld_load: */
    uint8_t *ct;            /* n^3 student input: the view, masked tokens filled (CT 0 stays 0) */
    uint8_t *tch;           /* globals: the same view unmasked (teacher input; equals ct when not masked) */
    uint8_t *ref;           /* globals: the window without this view's look, shift and noise (the masked grey model's target) */
    uint8_t *mask;          /* globals: (n / SSLD_TOK)^3, 1 = masked token (ssld_plan) */
    /* views_gpu: what the device needs to make the view (the host path computes the same from them): the region it is cut from (0: the
       sample's raw, 1: raw1, a pair's resampled other scan), that region's equalisation (ref's filter), and the noise stream */
    int src;
    eq_filter base;
    uint64_t h;
} ssld_view;

typedef struct {
    wdesc src;              /* the source box; target fields empty */
    uint64_t seed, i;
    int vol, nv, ng;        /* volume index; views; the first ng are global */
    ssld_view v[SSLD_MAXV];
    /* between the first two globals, a = 0, 1: map[a][t] = the token of global 1 - a at the same physical place as token t of global a
       (-1: outside it); score[a][t] = 1 where L_ibot of student global a is taken: masked, mapped, SSLD_EDGE from every face of both, and
       data in both (at least half the token's voxels non-zero in each view's ref, checked by ssld_load: an air or no-data token is never scored) */
    int32_t *map[2];
    uint8_t *score[2];
    int nscore[2];
    int redraw_off, redraw_mask;   /* times the second global's offsets were redrawn (no scorable token) and a masked global's masks (none scored) */
    int replaced;                  /* ssld_draw: times the draw was placed again because a crop came out with no live voxel (SSLD_EMPTY: the whole box) */
    double live_min;               /* the smallest live share (voxels not 0) among the crops: offsets are drawn in proportion to their live voxels */
    int cut_data;                  /* scored tokens ssld_load took out: under half their voxels data (non-zero ref) in one of the two views */
    /* a registered pair (cross-scan views): the box and every view lie on the grid of volume `vol` at its level; global 1 is the other scan,
       volume `ovol`, resampled (trilinear) onto that grid through registration record `rec`; locals are cut from `vol`. gside: 0 = the grid is
       the record's fixed scan, 1 = its moving scan (drawn at random). valid[t] = 1 where token t of global 1 lies in the other scan's data (its
       level-5 cell is at least half non-mask and below its z limit); score[] holds only such tokens (a pair's score is not cut by masks unless
       pair_mask masks the view). src2: the other scan, its level and the box read from it (set by ssld_load). */
    int pair, ovol, rec, gside;
    uint8_t *valid;
    wdesc src2;
    /* views_gpu: the voxels the views are cut from, on the grid of `vol` at its level (outside them: unknown, 0). raw: what ssld_load read
       (the box and its context); raw1: a pair's other scan resampled onto the grid about global 1 */
    uint8_t *raw, *raw1;
    int64_t raw_o[3], raw_m[3], raw1_o[3], raw1_m[3];
    uint64_t gen;                  /* ssld_load: unique per load in the process (> 0), so a device cache never takes a reloaded sample for the last; 0 (made by hand): never cached */
} ssld_sample;

extern const int ssld_perm[6][3];
/* The default held-out list: every scan of PHercParis4 and every scan of PHerc0841. Paris4: its 78 keV 2.4 um scan holds the watch's ink-probe
   boxes (the probe's test region; held since review rev-ssl, 2026-12-04, so no cfg can train on it whatever its `exclude`), and its 137 keV and
   1.129 um crop scans are the crop-scan transfer yardsticks (the lead's ruling of 2026-12-02, with the cross-scan pairs). PHerc0841: the
   leave-one-scroll-out yardstick. A run's --held replaces the list; docs/SSL.md "Ink target order" 2-3, "Changes after the first measurements" 2. */
#define SSLD_HELD "PHercParis4,PHerc0841"
/* nonzero (and why) when path names a scan on the held-out list (nullptr: SSLD_HELD) or a scan of a scroll on it: never read for training, whatever
   its z. An entry matches a path component equal to its scroll and, with an id, a path containing the id */
int ssld_held(const char *list, const char *path, char *why, size_t n);
typedef struct ssld_src ssld_src;
ssld_src *ssld_open(const ssld_opt *);                 /* nullptr and a message on error */
void ssld_close(ssld_src *);
int ssld_nvol(const ssld_src *);
/* volume k: its path, level, voxel size at the level, non-mask non-reserved voxels (32^3 cells weighted by their level-5 fill), draw probability, exclusive z limit */
const char *ssld_vol(const ssld_src *, int k, int *level, double *um, double *voxels, double *p, int64_t *zlim);
/* registered pairs (pair_every > 0): their count; pair k: its record directory, moving and fixed volume indices, draw probability */
int ssld_npair(const ssld_src *);
double ssld_blur_max(const ssld_src *);   /* the largest view blur the run can draw (ssld_view.blur), pairs' resampled ones included */
const char *ssld_pair(const ssld_src *, int k, int *mov, int *fix, double *p);

int ssld_plan(const ssld_src *, uint64_t i, ssld_sample *);    /* geometry, looks, masks and the cell map; no voxel is read. 0 ok */
int ssld_load(const ssld_src *, ssld_sample *);                /* reads the box and makes the views. 0 ok, -1 read error, -2 refused by the guard,
                                                                  SSLD_EMPTY a crop has no live voxel (only when the whole box has none) */
/* both; a draw whose box comes out empty (the stores' coarse levels mark data where level 0 has none, so the non-mask table can place a box
   in nothing) is planned again on the stream (i, k), k = 1 .. SSLD_REPLACE, and records k in `replaced` (the manifest has it) */
int ssld_draw(const ssld_src *, uint64_t i, ssld_sample *);
int ssld_draw_k(const ssld_src *, uint64_t i, int k, ssld_sample *);
/* ssld_draw with the views made on the host whatever views_gpu says (a few draws that need host views: the trainer's drift crops, the watch) */
int ssld_draw_views(const ssld_src *, uint64_t i, ssld_sample *);   /* the plan and load of try k alone (remaking a manifest line) */
enum { SSLD_EMPTY = -4, SSLD_REPLACE = 16 };
void ssld_free(ssld_sample *);
/* token t of view a -> token of view b at the same physical place, -1 outside b (any two views of one draw) */
void ssld_cellmap(const ssld_view *a, const ssld_view *b, int32_t *map);
/* "ssl\t<i>\t<seed>\t<volume>\t<level>\t<z0> <y0> <x0>\t<side>\t<redraws>": with the corpus index, everything needed to remake the draw */
/* the real voxels (ref not 0) of token t of view j: from ref on the host path, from the region it is cut from under views_gpu (the same count) */
int ssld_tok_real(const ssld_sample *, int j, int64_t t);
int ssld_manifest(const ssld_sample *, char *line, size_t n);   /* ... "\t<offset redraws> <mask redraws> <times placed again> <smallest crop live share>"; a pair adds
   "\tpair\t<other volume>\t<its level>\t<record>\t<gside>\t<z0 z1 y0 y1 x0 x1 read from the other volume>" */
/* the manifest's first line: "ssld_head\tseed S\theld LIST\texclude LIST\teq FILE\tlong_every N\tcorpus_root DIR\tpair_every N\txforms DIR\tpair_mask M" (the held-out list in force) */
int ssld_manifest_head(const ssld_src *, char *line, size_t n);

/* after the head, one line per registered pair k < ssld_npair (provenance of every pair the run can draw): "ssld_pair\t<record directory>\t<moving id>\t
   <moving volume>\t<its level>\t<its z limit>\t<fixed id>\t<fixed volume>\t<its level>\t<its z limit>\t<weight>\t<draw probability>" */
int ssld_manifest_pair(const ssld_src *, int k, char *line, size_t n);

typedef struct ssld_loader ssld_loader;
int64_t ssld_loader_bytes(const ssld_src *, int threads, int cap);   /* host bytes of such a loader, at most (its samples and scratch) */
/* the SSL loader's threads (rev2-new 4): want (the cfg's loaders, or 2), at most ULTRA_LOADERS_MAX, lowered while the loader with want + 2
   draws in flight passes room (data_host_room; < 0: unknown, no check). 0 (a message) when even one thread does not fit */
int ssld_loader_threads(const ssld_src *, int want, int64_t room);
ssld_loader *ssld_loader_open(const ssld_src *, uint64_t first, int threads, int cap);   /* draws first, first + 1, ... in order; cap: draws in flight */
int ssld_loader_next(ssld_loader *, ssld_sample *);    /* the draw's ssld_load result; the sample is the caller's to ssld_free */
double ssld_loader_wait(const ssld_loader *);
void ssld_loader_close(ssld_loader *);

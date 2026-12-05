#pragma once
#include "zarr.h"
#include <stdint.h>

/* Export window of a published u8 volume (docs/SCANS.md): u8 = rint(clamp((f - lo) / (hi - lo), 0, 1) * 255), ties to even, NaN -> 0, f the float32
   reconstruction. The evaluation recipe's window is NORM_LO..NORM_HI. */
#define NORM_LO (-0.03)
#define NORM_HI 0.145
uint8_t norm_window_u8(double f, double lo, double hi);
/* the same window in the u16 stage: u16 = rint((f - dmin) / (dmax - dmin) * 65535) for f = lo and f = hi (dmin..dmax: dataset_used_min/max) */
void norm_window_u16(double lo, double hi, double dmin, double dmax, int *u0, int *u1);
/* u8 volume exported with window lo..hi -> the same volume exported with lo2..hi2. lut[0] = 0 (the mask); a real voxel never becomes 0 (floor 1). */
void norm_rewindow(double lo, double hi, double lo2, double hi2, uint8_t lut[256]);

/* what a volume's metadata.json says about its export (NAN / 0 where absent); `path`: a local file or an https URL */
typedef struct {
    double lo, hi;                      /* zarr_export.target_window_f32_min / max */
    int u0, u1;                         /* zarr_export.window_u16_min / max */
    double dmin, dmax;                  /* 32BitsConversion dataset_used_min / max */
    double zstep, nb_scans;             /* acquisition z_step (mm), nb_scans */
} norm_win;
int norm_meta(const char *path, norm_win *w);     /* 0 ok, -1 error */

/* One scan's measured recipe (the JSON `ultra norm` writes). Grey levels are u8; blur is the Gaussian-equivalent edge sigma (10-90 % edge width / 2.563),
   noise the white-equivalent sigma of the mixed third difference, both in voxels of the measured level (level_um per voxel). */
typedef struct {
    char name[160];
    int eval;                           /* one of the 13 evaluation scrolls */
    double um, level_um, kev, q;        /* q: volcomp quality of the measured level, 0 if not volcomp */
    double air, pap, noise, blur;
    double air_sd, pap_sd, noise_sd, blur_sd;   /* spread over the sampled blocks */
    int64_t z0, z1;                     /* level-0 z range of the sampled blocks */
    norm_win win;
    double tvoid, tvoid_sd;             /* air/papyrus histogram valley (u8) and its spread over the blocks */
    double vox, zeros, zeros_iso, sat;  /* voxels measured, exact-0 voxels, exact-0 voxels with no other exact-0 voxel within 3 voxels, voxels = 255 */
    double sat_l5, sat_l5_r;            /* ppm of the level-5 voxels (32^3 means) that are >= 250, and their mean r */
    double sat_blocks, sat_largest, sat_rmax, sat_solid, sat_r;   /* of the 255 voxels: blocks with any, largest 6-connected component, largest inscribed radius, voxels in components of radius >= 3, mean r */
    double rad[2], rad_se[2];           /* air, papyrus: grey level change from the scan axis to r = 1 (r: distance / half the array width) */
    double zdrift[2], zsd[2];           /* air, papyrus: level change over the allowed z range, sd about the trend */
    double band[2], band_period, band_floor[2];   /* amplitude of the strongest z periodicity (level-0 voxels), the median amplitude over all periods */
    double band_meta[2], period_meta;   /* amplitude at the period the metadata's z_step implies (0 / NAN: none) */
} norm_scan;
int norm_load(const char *json_path, norm_scan *out);      /* 0 ok, -1 error */

typedef struct { double um, air, pap, noise, blur; } norm_recipe;     /* target: levels and sigmas in voxels of um */
typedef struct { double lo, hi; } norm_range;
typedef struct { norm_range air, pap, noise, blur; } norm_jitter;     /* min..max over the scans given */
/* target = median over the evaluation scans of that voxel size (um = 0: all); jitter = their full spread (all of them) */
void norm_target(const norm_scan *eval, int n, double um, norm_recipe *t, norm_jitter *j);
/* lut: the re-window of the scan's export window onto NORM_LO..NORM_HI (from the metadata, exact); extra_blur: Gaussian sigma and extra_noise: white
   sigma, both in voxels of the target, to add after resampling the mapped source to t->um. Evaluation-recipe scans: identity, 0, 0. */
void norm_map(const norm_scan *src, const norm_recipe *t, uint8_t lut[256], double *extra_blur, double *extra_noise);

/* Reserved-range guard. For the 13 evaluation scrolls (found by name or by level-0 Z) no voxel with level-0 z >= ceil(2Z/3) may be read.
   norm_z_reserved: the exclusive z limit at `level` for a store (shape = that level's shape); the shape's own z for any other scan. A url that
   names one of the 13 scrolls with the volume id of another scan gets 0 (its grid is not the listed volume's: nothing may be read), except
   PHerc1203's registered 2.403 um scan 20260319130212, which has its own limit. norm_z_limit: the same under the reserved switch's REFUSE, the
   shape's own z under ALLOW (data.h). */
int64_t norm_z_reserved(const char *url, int level, const int64_t shape[3]);
/* 1 when url is one of the 13 evaluation volumes: it names the scroll and, if it carries a volume id, the listed one. Unlike the guard, never by
   z size (other scrolls' scans share heights: PHerc0139's pag0 / pag50 have PHerc1545's), and PHerc1203's 2.403 um scan is not one. What `eval`
   means in norm and eq measurements and their tables */
int norm_is_eval(const char *url);
/* the pyramid level of an array url: its last path component when that is a digit 0..5 ("…/zarr/2"), else 0 (a level-0 array or a copy) */
int norm_level_of(const char *url);
int64_t norm_z_limit(const char *url, int level, const int64_t shape[3]);
/* zarr_read of a box reaching past norm_z_reserved: under REFUSE refused (returns -2, message on stderr); under ALLOW read, and the run marked */
int norm_read(zarr *, const char *url, int level, const int64_t lo[3], const int64_t n[3], uint8_t *dst);

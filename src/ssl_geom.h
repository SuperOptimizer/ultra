#pragma once
/* Derived geometric targets: the head's geometry row group, rows 24-31 (docs/SSL.md "Geometric targets"; NETSPEC 4). Computed from the
   CT alone, on a student global's undegraded view (ssld_view.ref: the view's symmetry applied, its look, shift and noise not), so that
   every target turns with the view (the operators below commute with the 48 cube symmetries) and the input's degradation is learnt
   away. No constant is hand-set: the scales come from the scan's measured blur and the window's own measured sheet pitch.

   Rows of the group (offsets from REF_ROW_GEOM = 24) and their terms:
     0-4  SGEO_NN     the sheet normal as the traceless part of n n^T in an orthonormal basis (sign-free; squared distance between two
                      of them = 2 sin^2 of the angle), L2; weight = sheet-ness
     5    SGEO_SDF    signed distance to the papyrus faces (+ inside), divided by the window's pitch P and clipped to +-1/2, L2;
                      weight = local contrast
     6    SGEO_FIB    recto / verso fibre layer: reserved, no target yet (weight 0) until its feasibility measurement says otherwise
     7    SGEO_PITCH  log2 of the local sheet pitch in voxels of the view, L2; weight = sheet-ness x autocorrelation peak
   How they are computed (sgeo_targets; ssl_geom.c is the reference and the definition of every formula):
     sigma_g = sqrt(max(sigma_c^2 - blur^2, 0)): the view is analysed at one common total blur sigma_c (the corpus' largest measured
       blur), so a sharper scan does not give other targets. vs = the view smoothed at sigma_g by normalised convolution over its data
       (CT 0 and the outside of the window are unknown, not dark).
     g = central differences of vs where all six neighbours are data. J = G_rho * (g g^T) / G_rho * 1 (normalised again), coverage c =
       G_rho * [g exists]. Eigenvalues l1 >= l2 >= l3: n = e1, sheet-ness = c (l1 - l2) / (l1 + l2 + l3): white noise adds the same
       to every eigenvalue, so it lowers the weight without a threshold, and void (noise only) and fibre-like or blob-like voxels fall
       towards 0.
     rho = P / 2, P the window's pitch: a first pass at rho0 = 3 sigma_c measures the pitch of every 8^3 cell, P = their weighted median.
     Pitch of a cell: the profile of vs along n through the cell centre, averaged over 9 parallel lines (offsets P / 4 in the tangent
       plane), mean removed; its normalised autocorrelation R; the pitch is the first positive maximum of R after R first falls below 0
       (parabolic refinement), its weight R there. Spread to voxels by trilinear interpolation of (weight x log2 pitch, weight) between cell centres.
     SDF: iso = the middle of the view's air and papyrus levels (for a symmetric point-spread function the 50 % crossing of an edge does
       not move with the blur). Faces are located to sub-voxel precision at the voxels next to a crossing, along the structure
       tensor's normal, from the profile averaged over a 3 x 3 bundle of lines (sgeo_face); the
       distance to the nearest face comes from an exact Euclidean distance transform. Weight = (max - min of vs within P / 2) /
       (papyrus - air), clipped to 1: where the profile does not reach both levels (narrow gaps, thin sheets) the target is down-weighted.

   Loss (sgeo_loss): per term t, sum_v m_v w_tv |p - c|^2 / (sum_v m_v w_tv * var_t), var_t the EMA (0.99, bias-corrected) of the
   term's weighted target variance: each term reads 1 - R^2, predicting the mean scores 1. m_v = 1 at SSL-masked voxels, r = f / (1 - f)
   (at most 1) elsewhere, f the EMA of the masked share of the scored voxels: masked and visible voxels carry equal total weight. The
   gradient of the whole group enters the balancer in one slot, SSL_GEOM (ssl_head.h). */
#include "ssl_head.h"
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

enum { SGEO_ROWS = 8, SGEO_NN = 0, SGEO_SDF = 5, SGEO_FIB = 6, SGEO_PITCH = 7, SGEO_NT = 4 };   /* rows; terms nn, sdf, fib, pitch */
enum { SGEO_CELL = 8 };   /* pitch cells: the dense token */

/* the look of a view: what the targets need to know of its scan (sigma in voxels of the view's level; levels in the view's grey) */
typedef struct { double blur, sigma_c, air, pap; } sgeo_look;
/* what sgeo_targets measured: the window's pitch P (0: no sheet found; then every weight is 0), the scales used, scored shares */
typedef struct { double pitch, rho, sigma_g, w_nn, w_sdf, w_pitch; int cells; } sgeo_info;

/* ref: ONE view, n[0] x n[1] x n[2] (multiples of SGEO_CELL), 0 = no data. tgt [8][V], wt [4][V]: fp32 planes, overwritten. gpu < 0:
   host arrays and the reference; else device pointers on the current device. The pitch, the iso level and the scales are measured once
   for the whole window and the look is one scan's: an arena holding several crops needs one call per crop (its ref cut out), not one
   per arena. Returns 0 ok; 1 no sheet pitch found (P = 0: every weight 0, the loss reads 0 for this window, so callers must count these
   and say so); -1 no memory; -2 refused (message on stderr): a side not a multiple of SGEO_CELL, above sgeo_max_side, or a smoothing
   scale past the device taps (sigma_c above SGEO_SIGMA_MAX) */
int sgeo_targets(const uint8_t *ref, const int n[3], const sgeo_look *, int gpu, float *tgt, float *wt, sgeo_info *);
int sgeo_max_side(int gpu);   /* the largest side sgeo_targets accepts: 0 none (the reference), 512 on the device (per-thread EDT lines) */
#define SGEO_SIGMA_MAX 64.0   /* sigma_c (voxels) the device's 2048 taps cover at rho0 = 3 sigma_c (r = ceil(12 sigma_c) <= 1023 needs <= 85) */
/* the trainer's check: K = 32 asks for the geometry rows 24-31, which ssl_train does not wire yet (no sgeo_targets or ssl_head_geom call):
   1 and a message for K = 32, so a run cannot silently train those rows on nothing */
int sgeo_unwired(int K);
size_t sgeo_bytes(const int n[3]);   /* device work bytes of sgeo_targets for a window n (kept per device, grown to the largest) */

/* the loss state (masked share, target variances) and its monitor; gpu as above */
typedef struct sgeo sgeo;
sgeo *sgeo_open(int gpu);
void  sgeo_close(sgeo *);
/* lg: the group's 8 fp32 logit planes [8][V] (the head's rows 24-31); tgt, wt: sgeo_targets'; mask: SSL-masked voxels (non-zero), nullptr:
   none. g [8][V] = dL/dlg (may be lg). The balancer: slot SSL_GEOM of s; scale as ssl_mgm's (nullptr: g is scaled). Returns the loss */
double sgeo_loss(sgeo *, ssl *s, const float *lg, const float *tgt, const float *wt, const uint8_t *mask, size_t V, float *g, float *scale);
typedef struct {
    double loss[SGEO_NT][2];   /* the last call's loss per term at masked [0] and visible [1] voxels, each normalised by its own weight */
    double var[SGEO_NT];       /* target variance EMA per term */
    double f, r;               /* masked share EMA; the visible voxels' weight */
} sgeo_mon;
void  sgeo_monitor(const sgeo *, sgeo_mon *);
#ifdef __cplusplus
}
#endif

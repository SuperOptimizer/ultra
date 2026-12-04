#pragma once
/* ssl_geom's state, shared by the reference (ssl_geom.c) and the device path (ssl_geom.cu) */
#include "ssl_geom.h"
#ifdef __cplusplus
extern "C" {
#endif
struct sgeo {
    int gpu;
    double f;                       /* EMA of the masked share of the scored voxels (not bias-corrected) */
    long nf;
    int anymask;                    /* a masked voxel was ever scored: else r = 1 */
    double var[SGEO_NT];            /* EMA of each term's weighted target variance (not bias-corrected) */
    long nvar[SGEO_NT];
    double mloss[SGEO_NT][2];       /* the last call's loss per term, masked / visible */
    void *dev;                      /* the device path's work (ssl_geom.cu) */
};
typedef struct { double sw[SGEO_NT], sc[SGEO_NT][5], sc2[SGEO_NT]; } sgeo_sums;             /* pass B */
typedef struct { double lt[SGEO_NT], lm[SGEO_NT], lu[SGEO_NT], wm[SGEO_NT], wu[SGEO_NT]; } sgeo_lsums;   /* pass C */
extern const int sgeo_t0[SGEO_NT], sgeo_tn[SGEO_NT];
double sgeo_step_count(sgeo *, double nm, double ns);
void   sgeo_step_var(sgeo *, const sgeo_sums *, double nrm[SGEO_NT]);
double sgeo_step_loss(sgeo *, const sgeo_lsums *, const double nrm[SGEO_NT]);
double sgeo_r(const sgeo *);        /* the visible voxels' weight: f / (1 - f) of the bias-corrected EMA, at most 1; 1 before any mask */
double sgeo_var(const sgeo *, int t);
void   sgeog_free(sgeo *);
int    sgeog_targets(const uint8_t *ref, const int n[3], const sgeo_look *, float *tgt, float *wt, sgeo_info *);
double sgeog_loss(sgeo *, ssl *, const float *lg, const float *tgt, const float *wt, const uint8_t *mask, size_t V, float *g, float *scale);
/* the device's 1-d convolution (tests): out = taps t[2 r + 1] along axis ax of nc planes [nc][n0][n1][n2] of in, zero outside; device pointers */
void   sgeo_sepconv(const float *in, float *out, int nc, const int n[3], int ax, const float *t, int r);
#ifdef __cplusplus
}
#endif

#pragma once
#include <stdint.h>

/* Scan equalisation (docs/NORM.md, "Equalisation"). One transform per scan, applied at ingest and, with the same constants, to the crop at inference:

       out = g * U(B(v)) + o,   B = Gaussian blur of sigma sb,   U(x) = x + c (x - Gaussian(su) x)

   B and U have unit gain at zero frequency, so g, o are the two-point level map (wide air, thick papyrus -> the evaluation scans' medians) and sb, c, su
   bring the scan's edge response (its measured modulation transfer function) onto the median of the 13 evaluation scans. Unknown voxels (0 = mask, and
   everything outside the box given) are left out of every kernel and the kernel is renormalised; 0 stays 0 and a real voxel never becomes 0. */
typedef struct { double g, o, sb, c, su; } eq_filter;
#define EQ_IDENTITY ((eq_filter){1, 0, 0, 0, 0})

enum { EQ_NE = 80,      /* edge profile bins: 0.25 voxel, -10 .. 10 along the edge normal, papyrus positive */
       EQ_NF = 20 };    /* frequencies 0.025 (i + 1) cycles / voxel, i = 0 .. 19 */
static inline double eq_freq(int i) { return 0.025 * (i + 1); }

/* frequency response (cycles / voxel, along an axis) of the sampled, normalised Gaussian eq_apply uses: taps exp(-q^2 / 2 sigma^2), |q| <= ceil(4 sigma);
   sigma below 0.05 is no filter */
double eq_gauss_resp(double sigma, double f);
double eq_resp(const eq_filter *e, double f);       /* of the whole transform, without the offset */
int eq_radius(const eq_filter *e);                  /* voxels of context the transform reads on each side */

/* in, out: n[0] * n[1] * n[2] voxels (z, y, x), may not overlap. 0 ok, -1 no memory */
int eq_apply(const eq_filter *e, const uint8_t *in, const int n[3], uint8_t *out);

/* Edge profile accumulator: mean grey value by distance along the edge normal, over axis-aligned crossings of the class threshold T between an air run and
   a papyrus run of at least 10 voxels each whose normal lies within 18 degrees of the axis. */
typedef struct { double s[EQ_NE], n[EQ_NE], edges; } eq_esf;
void eq_esf_add(eq_esf *a, const uint8_t *v, int n, int T);   /* a cube of side n */
void eq_esf_add_axes(eq_esf *a, eq_esf ax3[3], const uint8_t *v, int n, int T);   /* the same, and each edge also into ax3[z, y, x] by its axis (nullptr: none) */
/* modulation transfer function of a profile at eq_freq(0 .. EQ_NF - 1), 1 at zero frequency; air, pap: the profile's plateaus (6 .. 8 voxels from the
   edge). 0 ok, -1 if a bin is empty or the profile has no contrast */
int eq_mtf(const eq_esf *a, double mtf[EQ_NF], double *air, double *pap);

/* The filter that takes a scan's response to the target's: ratio[i] = target / scan at eq_freq(i), weight[i] >= 0 (0: frequency not used), tol: the
   repeatability of ratio (rms of its log); the simplest of {nothing, blur, blur + unsharp} within tol of the best is chosen, and no frequency is amplified by
   more than the largest ratio in the used band. Sets sb, c, su (g = 1, o = 0); returns the weighted rms log error left. */
double eq_fit(const double ratio[EQ_NF], const double weight[EQ_NF], double tol, eq_filter *e);

/* per-scan constants file (ultra eq --table): the entry whose name equals `scan`. 0 ok, -1 absent */
int eq_load(const char *json_path, const char *scan, eq_filter *e);   /* the entry of the same scan (eq_same_scan); 0, or -1 none */
/* 1 when two scan names "<scroll>__<volume id>-<um>um" name one scan: scroll and id equal, the voxel size's digits ignored (9.362 / 9.3620);
   names without "__" compare whole */
int eq_same_scan(const char *a, const char *b);

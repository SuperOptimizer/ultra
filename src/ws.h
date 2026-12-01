#pragma once
/* Scaled weight standardisation (NETSPEC 2), one output row of a conv at a time; host code shared by the CPU reference and the
   GPU net. Row c of a conv of fan-in N = 27 ci (master W_c, gain g_c):
     W'_c = a_c (W_c - mean W_c) / std W_c,   a_c = s g_c gain / sqrt(N),   bias' = s b
   std is the population standard deviation (divide by N, no epsilon); gain = ws_gain(relu); s is the residual scale for the
   second conv of a residual block (folded here) and 1 otherwise. Internals in double, one rounding to the output type.
   Backward: from dW' (and db') the row gives dW and r = sum dW'_i (W_i - mean) / std; then
     dg_c = s gain / sqrt(N) r_c,   db = s db',   ds = sum_c g_c gain / sqrt(N) r_c + sum_c b_c db'_c. */
#include <stddef.h>
#include <math.h>
#include "fp.h"

static inline double ws_gain(int relu) { return relu ? sqrt(2 / (1 - 1 / M_PI)) : 1; }
static inline double ws_a(double s, double g, double gain, size_t N) { return s * g * gain / sqrt((double)N); }
void ws_fwd(const float *w, size_t N, double a, float *wp);
double ws_bwd(const float *w, size_t N, double a, const float *dwp, float *dw);
/* the same in double (the gradient-check path) */
void ws_fwd_d(const double *w, size_t N, double a, double *wp);
double ws_bwd_d(const double *w, size_t N, double a, const double *dwp, double *dw);

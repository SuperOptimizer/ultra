#pragma once
/* The optimiser's constants and adaptive Muon's scalar controllers: one definition for the host optimiser (opt.c, the reference) and
   the device optimiser (gopt.cu). Plain C that is also C++; needs the double fmin, fmax, sqrt and fabs declared. */
#include "fpbits.h"
enum { PS = 64 };                 /* probe stride (ufsm's default when --muon-probe is unset) */
static const float B1 = 0.9f, B2 = 0.99f, EPS = 1e-8f, EMA = 0.999f, MOM = 0.95f, NMB = 0.95f;
/* the self-distillation teacher's EMA of the masters (docs/SSL.md 1): upstream's constant 0.994 (villa dinovol), not tuned; its own
   array, apart from the inference EMA above. A parameter of gteacher_update (net_gpu.h): the agreement curve may move it */
static const float TEMA = 0.994f;
static const float NSA = 3.4445f, NSB = -4.7750f, NSC = 2.0315f;   /* the quintic x -> a x + b x^3 + c x^5 (modded-nanogpt) */
/* 0 < x <= DBL_MAX by its bits: NaN, inf, 0 and negatives are not (the build is fast-math: no comparison catches a NaN) */
#define ad_pos fp_pos64   /* finite and > 0, by its bits (fpbits.h) */

/* ---- adaptive Muon's scalar controllers: ufsm src/admctl.h (2026-11-19), double precision, defaults of ufsm train.c ----
   online kappa: on the probe (every PS-th element of u), e = lam e + v, c = <v, e_prev>, q = |v|^2, EMAs (KAPB) of c and q,
     kappa = 1 + 2 cbar / qbar clamped to [1, (1 + beta) / (1 - beta)], lam = 1 - (1 - beta) / 8, beta the momentum.
   DoG: eta = rbar / sqrt(G), G = sum kappa_s sched_s^2 |v_s|^2, rbar = max(eta0 |v_1|, max_s |x_s - x_0|); first step eta0, cap DOGMAX eta0.
   autocool: the global factor f x decay (floor) after a stationary block of m windows of n updates: centred FDR z = sum(2 (theta - c).D
     - |D|^2 + ((1 - ck)^-2 - 1) |theta - c'|^2) / sum |D|^2 (Yaida 2018; c a slow EMA of theta, rate ck = 1 / (n m)) with |z| < delta,
     and every window's progress fraction r = |theta_end - theta_start|^2 / (n sum |D|^2) < c. ufsm's --muon-dog-w (DoWG), the fixed kappa
     and the resume refill (the e buffer is saved here) are left out. */
enum { RBAR, GS, ETA, DIST, CBAR, QBAR, KAP, COOL, STAT, NDEC, WK, WZ, WQ, BZ, BQ, BR, WS, TV, NST };
typedef struct { int n, m; double delta, c, decay, floor; } coolcfg;
static const coolcfg COOLCFG = {100, 3, 0.2, 0.2, 0.5, 0.01};
static const double KAPB = 0.98, DOGMAX = 2.0;
static double ad_lam(double beta) { return 1.0 - (1.0 - beta) / 8.0; }
static double ad_kmax(double beta) { return (1.0 + beta) / (1.0 - beta); }
static double ad_ckeep(coolcfg c) { return 1.0 / ((double)c.n * c.m); }
static void ad_kap(double *S, double c, double q, double beta, double bk)
{
    if (!ad_pos(q)) return;
    S[CBAR] = bk * S[CBAR] + (1.0 - bk) * c; S[QBAR] = bk * S[QBAR] + (1.0 - bk) * q;
    S[KAP] = fmin(fmax(1.0 + 2.0 * S[CBAR] / S[QBAR], 1.0), ad_kmax(beta));
}
static double ad_kappa(const double *S) { return S[KAP] >= 1.0 ? S[KAP] : 1.0; }
static double ad_dog(double *S, double kap, double sched, double v2, double eta0, double dmax)
{
    const double gi = kap * sched * sched * v2;
    if (S[GS] <= 0.0 && gi > 0.0) S[RBAR] = fmax(S[RBAR], eta0 * sqrt(gi));
    S[RBAR] = fmax(S[RBAR], S[DIST]);
    S[GS] += gi; S[ETA] = S[GS] > 0.0 ? fmin(S[RBAR] / sqrt(S[GS]), dmax) : eta0;
    return S[ETA];
}
static double ad_cool_f(const double *S) { return S[COOL] > 0.0 ? S[COOL] : 1.0; }
/* a1 = <theta_prev - c, D>, a2 = |D|^2, yy = |theta - c'|^2, pw = |theta - theta_start|^2 (from ad_stat with this S) */
static void ad_cool(double *S, double a1, double a2, double yy, double pw, coolcfg c)
{
    const double ck = ad_ckeep(c), cy = 1.0 / ((1.0 - ck) * (1.0 - ck)) - 1.0;
    if (S[COOL] <= 0.0) S[COOL] = 1.0;
    const int tv = S[TV] != 0.0; S[TV] = 1.0;
    if (!tv) { S[STAT] = S[BZ] = S[BQ] = S[BR] = 0.0; S[WS] = 1.0; return; }
    if (S[WS] != 0.0) { S[WS] = 0.0; S[WK] = S[WZ] = S[WQ] = 0.0; return; }
    S[WZ] += 2.0 * a1 - a2 + cy * yy; S[WQ] += a2; S[WK] += 1.0;
    if (S[WK] < c.n) return;
    S[WS] = 1.0;
    if (!ad_pos(S[WQ])) return;
    S[BZ] += S[WZ]; S[BQ] += S[WQ]; S[BR] = fmax(S[BR], pw / (S[WK] * S[WQ])); S[STAT] += 1.0;
    if (S[STAT] < c.m) return;
    if (fabs(S[BZ] / S[BQ]) < c.delta && S[BR] < c.c) { S[COOL] = fmax(S[COOL] * c.decay, c.floor); S[NDEC] += 1.0; }
    S[STAT] = S[BZ] = S[BQ] = S[BR] = 0.0;
}
/* one step of the controllers: st = c, q, a1, a2, pw, yy (the probe statistics), v2 = |u|^2 over every parameter; returns the step factor f */
static inline double ad_f(double *S, const double st[6], double v2, double lr)
{
    ad_kap(S, st[0], st[1], MOM, KAPB);
    ad_cool(S, st[2], st[3], st[5], st[4], COOLCFG);
    const double cf = ad_cool_f(S);
    return cf * ad_dog(S, ad_kappa(S), cf, v2, lr, DOGMAX * lr);
}

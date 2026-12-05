#pragma once
/* The optimiser's constants and adaptive Muon's scalar controllers: one definition for the host optimiser (opt.c, the reference) and
   the device optimiser (gopt.cu). Plain C that is also C++; needs the double fmin, fmax, sqrt, fabs, cos and sin declared. */
#include "fpbits.h"
#include "opt.h"   /* OM_* */
enum { PS = 64 };                 /* probe stride (ufsm's default when --muon-probe is unset) */
static const float B1 = 0.9f, B2 = 0.99f, EPS = 1e-8f, EMA = 0.999f, MOM = 0.95f, NMB = 0.95f;
/* the inference EMA's rate at optimiser step t (1, 2, ...): min(EMA, 1 - 1/t), the running mean of the weights of steps 1..t until the
   mean spans the EMA's own window (t = 1 / (1 - EMA) = 1000), the EMA after. No residue of the weights before step 1 (an EMA started at
   them holds 37 % of them after 1000 steps; rev-train 5): step 1 sets the EMA to its weights. No constant beyond EMA */
static inline float ema_rate(long long t) { const double r = t > 0 ? 1.0 - 1.0 / (double)t : 0.0; return r < (double)EMA ? (float)r : EMA; }
/* the self-distillation teacher's EMA of the masters (docs/SSL.md 1): upstream's constant 0.994 (villa dinovol), not tuned; its own
   array, apart from the inference EMA above. A parameter of gteacher_update (net_gpu.h): the agreement curve may move it */
static const float TEMA = 0.994f;
/* The polar map of the matrix steps (opt_map / gopt_map): OM_QUINTIC (default) five iterations of Keller Jordan's quintic x -> a x + b x^3 + c x^5
   (3.4445, -4.7750, 2.0315; modded-nanogpt) after
   x / (|x|_F + 1e-7); OM_PE Polar Express (Amsel, Persson, Musco, Gower 2025, its first five stages, the coefficients of orc's _pe5.py,
   github.com/giorgioangel/orc, MIT) after x / (1.01 |x|_F + 1e-7), the 1.01 Polar Express's safety factor; OM_ORC orc's Fourier map
   (opt.c orc_dir): Polar Express per frequency of the 3x3x3 kernel's DFT. Scalar composites on singular values in [1e-3, 1]
   (scripts measured 2026-12-04): quintic [0.471, 1.202] ([0.682, 1.134] from 1e-2), Polar Express [0.857, 1.131] ([0.869, 1.131]
   from 3e-3). NSK[ns_coef(map)][it] = a, b, c of iteration it; NSN[ns_coef(map)] the start normalisation's factor on |x|_F. */
static const float NSK[2][5][3] = {
    {{3.4445f, -4.7750f, 2.0315f}, {3.4445f, -4.7750f, 2.0315f}, {3.4445f, -4.7750f, 2.0315f}, {3.4445f, -4.7750f, 2.0315f}, {3.4445f, -4.7750f, 2.0315f}},
    {{8.237312490495555f, -23.157747414558184f, 16.6805684114459f}, {4.082441999064836f, -2.893047735332589f, 0.5252849256975652f},
     {3.9263479922546516f, -2.8547468034765267f, 0.5318022422894985f}, {3.298218713308513f, -2.424541981026707f, 0.486320083588441f},
     {2.2970369434552573f, -1.6366255812590293f, 0.4002628455953622f}}};
static const float NSN[2] = {1.0f, 1.01f};
static int ns_coef(int map) { return map == OM_QUINTIC ? 0 : 1; }   /* OM_ORC's per-frequency map is Polar Express */
/* the last three iterations folded onto the Co x Co Gram (orc's _fold_tail): with F_i = a_i + b_i G_i + c_i G_i^2 a polynomial in
   G_2 = X_2 X_2^T, X_5 = F_4 F_3 F_2 X_2 and G_{i+1} = F_i G_i F_i: two Co x Co x k products instead of six, for six more Co^3
   ones, worth it when 4 k > 6 co. Every NETSPEC matrix is that wide (k / co >= 4.05). Algebra, not a new map: rounding apart, the
   result is the unfolded one's */
static int ns_fold(int co, int k) { return 2 * k > 3 * co; }
/* OM_ORC (opt.c orc_dir, gopt.cu): */
/* OM_ORC (opt.c orc_dir, gopt.cu) */
enum { ORC_CUT = 64 };   /* orc's SHORT_CHANNEL_CUTOFF: complex Polar Express below it, the real/imaginary split from it (orc's default, not tuned) */
static int orc_ok(int co, int k) { (void)co; return k % 27 == 0 && (k / 27) % 16 == 0; }
/* plane p of the DFT: forward weights fw[p][t], inverse iw[p][t]; p = 0 the zero frequency, 1..13 Re and 14..26 Im of the representatives */
static void orc_basis(float fw[27][27], float iw[27][27])
{
    const double r = 1.0 / sqrt(27.0), tau = 6.283185307179586 / 3.0; int j = 0;
    for (int t = 0; t < 27; t++) { fw[0][t] = (float)r; iw[0][t] = (float)r; }
    for (int f = 1; f < 27; f++) {
        const int fz = f / 9, fy = f / 3 % 3, fx = f % 3, pf = (3 - fz) % 3 * 9 + (3 - fy) % 3 * 3 + (3 - fx) % 3;
        if (pf < f) continue;   /* the partner is the representative */
        j++;
        for (int t = 0; t < 27; t++) {
            const double th = tau * (fz * (t / 9) + fy * (t / 3 % 3) + fx * (t % 3));
            fw[j][t] = (float)(r * cos(th)); iw[j][t] = (float)(2 * r * cos(th));
            fw[13 + j][t] = (float)(-r * sin(th)); iw[13 + j][t] = (float)(-2 * r * sin(th));
        }
    }
}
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

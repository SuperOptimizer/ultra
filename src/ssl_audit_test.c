/* ssl-audit's measurements of the SSL objective (CPU reference, ssl_head.h): sslradial. */
#include "ssl_head_k.h"
#include "ultra.h"
#include "fp.h"
#include "ssl_ln.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t ars;
static double aur(void) { ars ^= ars << 13; ars ^= ars >> 7; ars ^= ars << 17; return (double)(ars >> 11) * 0x1p-53 - 0.5; }
static double agr(void) { double a = 0; for (int i = 0; i < 12; i++) a += aur(); return a; }

/* sslradial: does the DINO global loss reward a larger bottleneck, and does cfg ssl_headnorm take that away? At the spec's head sizes
   (192 -> 2048 -> 2048 -> 256, 4,096 prototypes), the balancer on (as the trainer runs it) and the trainer's token layout (each global
   crop's token = the mean of its 7^3 bottleneck cells, scored against the other view's teacher token), features x = sigma (mu + n) with
   a common per-channel mean mu (stored pre-activations of a ReLU net are not centred) are scaled by sigma, student and teacher alike.
   Arm "base": the heads read the stored tap x. Arm "headnorm": they read LN(relu(x)) per cell (ssl_ln.h) and the gradient comes back
   through ssl_ln_bwd_host. Reported per arm and sigma: the DINO loss, cos(-dL/dx, x) over the whole tap (> 0: the descent direction
   grows the features along themselves), the share of the tap gradient's energy that is spatially constant within each crop (1: every
   cell of a crop gets the same vector, the e5b weight gradient is rank <= crops) and the tap gradient's RMS times sigma.
   Asserted: base, const-share 1 and an RMS independent of sigma (the balancer removed the 1/|x| brake); headnorm, the loss independent
   of sigma, cos(-g, x) = 0, RMS x sigma independent of sigma (the brake is back: a 4x larger bottleneck gets a 4x smaller push) and
   const-share below 1. How far below depends on how much a crop's cells differ (the LN backward turns the per-crop vector g0 into
   relu'(x) (g0 - mean g0 - u (u . g0)) / scale per cell): 0.84 on these cells, whose noise is small against the crop's content. The
   radial part of g0 is what drove the growth; it is gone (cos 0), what stays is the per-crop content direction DINO asks for. */
static int test_sslradial(void)
{
    ssl_cfg c = ssl_defaults();
    c.dq = 0, c.rel = 0, c.balance = 1, c.bal_step = 0, c.max_slot = 8, c.max_tok = 8, c.kd = 64, c.hid = 2048, c.w_koleo = 0;
    const int C = c.cg, S = 7, NB = 4, n5[3] = {S, S, S * NB};
    const size_t V = (size_t)S * S * S * NB;
    float *xs = malloc(V * C * 4), *xt = malloc(V * C * 4), *ys = malloc(V * C * 4), *yt = malloc(V * C * 4), *g = malloc(V * C * 4);
    double *mu = malloc(C * 8), *base = malloc(V * C * 8), *nt = malloc(V * C * 8);
    ars = 12345;
    for (int k = 0; k < C; k++) mu[k] = agr();
    /* crop b's cells: a per-crop content vector (what distinguishes places) plus per-cell noise */
    for (int b = 0; b < NB; b++) {
        double cv[512];
        for (int k = 0; k < C; k++) cv[k] = 0.7 * agr();
        for (int z = 0; z < S; z++) for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) {
            const size_t v = ((size_t)z * S + y) * S * NB + (size_t)b * S + x;
            for (int k = 0; k < C; k++) base[v * C + k] = mu[k] + cv[k] + 0.5 * agr(), nt[v * C + k] = 0.3 * agr();
        }
    }
    int bad = 0;
    printf("  arm       sigma   DINO     cos(-g, x)  const-share  RMS(g) x sigma\n");
    const double sig[] = {0.25, 1, 4, 16};
    for (int arm = 0; arm < 2; arm++) {
        double L0 = 0, r0 = 0, maxc = 0, maxl = 0, maxr = 0, maxs = 0, r1 = 0;
        for (int si = 0; si < 4; si++) {
            for (size_t i = 0; i < V * C; i++) xs[i] = (float)(sig[si] * base[i]), xt[i] = (float)(sig[si] * (base[i] + nt[i]));
            if (arm) ssl_ln_host(xs, ys, V, C), ssl_ln_host(xt, yt, V, C);
            ssl *s = ssl_open(&c, -1, 7);
            ssl_begin(s, 1, NB, NB);
            /* crops 0,1 are the two views of place 0, crops 2,3 of place 1 */
            for (int b = 0; b < NB; b++) {
                const int box[1][6] = {{0, 0, S * b, S, S, S}};
                ssl_teacher_global(s, arm ? yt : xt, nullptr, n5, box, 1, b);
            }
            ssl_teacher_end(s);
            ssl_tok tok[NB];
            for (int b = 0; b < NB; b++) tok[b] = (ssl_tok){{0, 0, S * b, S, S, S}, {b ^ 1, -1}, b / 2, 1};
            const double L = ssl_student_global(s, arm ? ys : xs, nullptr, n5, tok, NB, g);
            if (arm) ssl_ln_bwd_host(xs, g, V, C);
            double gx = 0, gg = 0, xx = 0, cst = 0;
            for (size_t i = 0; i < V * C; i++) gx += (double)g[i] * xs[i], gg += (double)g[i] * g[i], xx += (double)xs[i] * xs[i];
            for (int b = 0; b < NB; b++)
                for (int k = 0; k < C; k++) {
                    double m = 0;
                    for (int z = 0; z < S; z++) for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) m += g[(((size_t)z * S + y) * S * NB + (size_t)b * S + x) * C + k];
                    cst += m * m / (S * S * S);
                }
            const double cs = -gx / sqrt(gg * xx), rms = sqrt(gg / (double)(V * C)), sh = cst / gg;
            printf("  %-8s  %5.2f  %.4f   %+.2e   %.4f       %.4g\n", arm ? "headnorm" : "base", sig[si], L, cs, sh, rms * sig[si]);
            if (!si) L0 = L, r0 = rms * sig[si], r1 = rms;
            maxl = fmax(maxl, fabs(L - L0)), maxc = fmax(maxc, fabs(cs)), maxs = fmax(maxs, sh);
            maxr = fmax(maxr, arm ? fabs(rms * sig[si] / r0 - 1) : fabs(rms / r1 - 1));   /* headnorm: RMS x sigma sigma-free; base: the RMS itself */
            bad |= !fp_isfinite(L);
            if (!arm) bad |= !(fabs(sh - 1) < 1e-6);
            ssl_close(s);
        }
        bad |= !(maxr < 1e-2);
        if (arm) bad |= !(maxl < 1e-4 * fabs(L0)) || !(maxc < 1e-4) || !(maxs < 0.95);
    }
    free(xs), free(xt), free(ys), free(yt), free(g), free(mu), free(base), free(nt);
    return bad;
}
ULTRA_TEST(sslradial);

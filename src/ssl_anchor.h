#pragma once
/* cfg anchor_levels (ssl-audit, 2026-12-05): an anchored-scale term on the decoder level taps d_1 .. d_5 (ref_tap; d_5 = the bottleneck m)
   of the student's global arenas. The toy (ssl_toy.c) showed SSL drives every conv's activation scale up by co-adapting each conv's input
   with the next conv's row space (supervised training does not; gains, biases and the weights' spectrum stay put), and that one anchor
   per level holds that level exactly (vic at d_5 / d_3). Per anchored level and channel c, over the arena's live cells (the level's skip
   mask), the mean mu_c and std s_c of the stored pre-activation tap x are held at the values the run measured over its first
   SSL_ANCHOR_WARM calls (mu0_c, s0_c):
       L = mean_c [ (ln s_c - ln s0_c)^2 + ((mu_c - mu0_c) / s0_c)^2 ]
       dL/dx_vc = (2 / (C n)) [ (ln s_c - ln s0_c) (x_vc - mu_c) / s_c^2 + (mu_c - mu0_c) / s0_c^2 ]   (n live cells)
   Its gradient enters at the tap scaled to per-element RMS 1 (an EMA of its own RMS, as every SSL slot) times f = min(1, L / L_tol),
   L_tol = (ln 1.1)^2: no push while every channel is within 10 % of its anchor (net_restd's bound), the full push beyond.
   Device statistics and gradient; the anchors are saved in the checkpoint ("anchor"). */
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
enum { SSL_ANCHOR_WARM = 16, SSL_ANCHOR_CMAX = 512 };
typedef struct {
    int C, k;                        /* channels; calls measured (anchors fixed from k = SSL_ANCHOR_WARM on) */
    double mu0[SSL_ANCHOR_CMAX], s0[SSL_ANCHOR_CMAX];
    double ema, emn;                 /* the EMA of the raw gradient's mean square and its bias correction */
    double lsum; long ln;            /* L since the last read (monitor) */
} ssl_anchor;
void ssl_anchor_init(ssl_anchor *, int C);
/* x [V][C] the device tap, mk [V] its skip mask (non-zero: skipped; nullptr: none), g [V][C] the device tap gradient: the anchor's
   gradient added (have 1) or written (have 0). d2 a device scratch of 2 SSL_ANCHOR_CMAX + 1 doubles. Returns 1 when it wrote g */
int ssl_anchor_add(ssl_anchor *, const float *x, const uint8_t *mk, size_t V, float *g, int have, double *d2);
/* host reference of L and dL/dx (tests): x [n][C] the live cells */
double ssl_anchor_host(const ssl_anchor *, const float *x, size_t n, float *g);
#ifdef __cplusplus
}
#endif

/* ssl_koleo.h: KoLeo on the backbone's pooled token (host) and its test */
#include "ssl_koleo.h"
#include "ssl_head_k.h"
#include "ultra.h"
#include "fp.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct sslk { int C, Q, qn, qpos, np; float *q, *pend; };
sslk *sslk_open(int C, int queue)
{
    sslk *k = calloc(1, sizeof *k);
    k->C = C, k->Q = queue > 0 ? queue : 1;
    k->q = calloc((size_t)k->Q * C, 4), k->pend = calloc((size_t)k->Q * C, 4);
    return k;
}
void sslk_close(sslk *k)
{
    if (!k) return;
    free(k->q), free(k->pend), free(k);
}
/* u = c / |c|, c = x - mean x; returns |c| (0: u = 0) */
static double unitc(const double *x, int C, double *u)
{
    double m = 0, n = 0;
    for (int i = 0; i < C; i++) m += x[i] / C;
    for (int i = 0; i < C; i++) u[i] = x[i] - m, n += u[i] * u[i];
    n = sqrt(n);
    for (int i = 0; i < C; i++) u[i] = n > 0 ? u[i] / n : 0;
    return n;
}
double sslk_call(sslk *k, const double *x, const int *cnt, const ssl_tok *tok, int nt, double w, double *dx, int *nsc)
{
    const int C = k->C;
    double *u = malloc((size_t)nt * C * 8), *nr = malloc((size_t)nt * 8), *du = calloc((size_t)nt * C, 8), L = 0;
    int ns = 0;
    for (int i = 0; i < nt; i++) nr[i] = unitc(x + (size_t)i * C, C, u + (size_t)i * C);
    for (int i = 0; i < nt; i++) {
        if (!tok[i].koleo || !cnt[i] || !(nr[i] > 0)) continue;
        const double *ui = u + (size_t)i * C;
        double best = 1e300;
        int bj = -1, bq = -1;
        for (int j = 0; j < nt; j++) {
            if (j == i || !tok[j].koleo || !cnt[j] || !(nr[j] > 0) || tok[j].place == tok[i].place) continue;
            double d2 = 0;
            for (int e = 0; e < C; e++) { const double t = ui[e] - u[(size_t)j * C + e]; d2 += t * t; }
            if (d2 < best) best = d2, bj = j, bq = -1;
        }
        for (int q = 0; q < k->qn; q++) {
            double d2 = 0;
            for (int e = 0; e < C; e++) { const double t = ui[e] - (double)k->q[(size_t)q * C + e]; d2 += t * t; }
            if (d2 < best) best = d2, bq = q, bj = -1;
        }
        if (k->np < k->Q) { for (int e = 0; e < C; e++) k->pend[(size_t)k->np * C + e] = (float)ui[e]; k->np++; }
        if (bj < 0 && bq < 0) continue;
        const double d = sqrt(best), df = fmax(d, SSL_KOLEO_FLOOR);
        L -= log(df), ns++;
        if (d > 0) {   /* below the floor the push keeps its direction, |du| <= w / floor (as ssl_head's KoLeo) */
            const double c = w / (df * df);
            for (int e = 0; e < C; e++) {
                const double t = ui[e] - (bj >= 0 ? u[(size_t)bj * C + e] : (double)k->q[(size_t)bq * C + e]);
                du[(size_t)i * C + e] -= c * t;
                if (bj >= 0) du[(size_t)bj * C + e] += c * t;
            }
        }
    }
    for (int i = 0; i < nt; i++) {   /* through u = c / |c| and c = x - mean x */
        double *g = dx + (size_t)i * C;
        const double *ui = u + (size_t)i * C, *gi = du + (size_t)i * C;
        if (!(nr[i] > 0)) { memset(g, 0, (size_t)C * 8); continue; }
        double p = 0, m = 0;
        for (int e = 0; e < C; e++) p += ui[e] * gi[e];
        for (int e = 0; e < C; e++) g[e] = (gi[e] - p * ui[e]) / nr[i], m += g[e] / C;
        for (int e = 0; e < C; e++) g[e] -= m;
    }
    free(u), free(nr), free(du);
    if (nsc) *nsc = ns;
    return L;
}
void sslk_post(sslk *k)
{
    for (int i = 0; i < k->np; i++) {
        memcpy(k->q + (size_t)k->qpos * k->C, k->pend + (size_t)i * k->C, (size_t)k->C * 4);
        k->qpos = (k->qpos + 1) % k->Q;
        if (k->qn < k->Q) k->qn++;
    }
    k->np = 0;
}
int sslk_queue(const sslk *k, const float **q) { *q = k->q; return k->qn; }

/* sslkoleobb: the gradient against central differences (tokens of three places, a queue of two earlier rows), its invariances (dx
   orthogonal to the token's centred direction and to the all-ones direction: the loss sees only the direction of x - mean x) */
static int test_sslkoleobb(void)
{
    enum { C = 12, NT = 5 };
    double x[NT * C], dx[NT * C], dd[NT * C];
    int cnt[NT] = {3, 3, 2, 4, 0};
    ssl_tok tok[NT] = {{{0}, {-1, -1}, 0, 1}, {{0}, {-1, -1}, 0, 1}, {{0}, {-1, -1}, 1, 1}, {{0}, {-1, -1}, 2, 1}, {{0}, {-1, -1}, 2, 1}};
    uint64_t s = 7;
    for (int i = 0; i < NT * C; i++) { s = s * 6364136223846793005ull + 1442695040888963407ull; x[i] = (double)(s >> 11) * 0x1p-53 + 0.3 * (i % C); }
    sslk *k = sslk_open(C, 4);
    double q0[C];
    for (int r = 0; r < 2; r++) {   /* two queue rows: the units of shifted tokens */
        for (int e = 0; e < C; e++) q0[e] = x[e] + 0.7 * (r + 1) * ((e * 5 + r) % 3 - 1);
        double u[C];
        unitc(q0, C, u);
        for (int e = 0; e < C; e++) k->q[(size_t)r * C + e] = (float)u[e];
    }
    k->qn = 2, k->qpos = 2;
    const double w = 0.37;
    sslk_call(k, x, cnt, tok, NT, w, dx, nullptr);
    double err = 0, mag = 0, orth = 0;
    for (int i = 0; i < NT * C; i++) {
        const double o = x[i], h = 1e-6;
        x[i] = o + h, k->np = 0;
        const double Lp = w * sslk_call(k, x, cnt, tok, NT, w, dd, nullptr);
        x[i] = o - h, k->np = 0;
        const double Lm = w * sslk_call(k, x, cnt, tok, NT, w, dd, nullptr);
        x[i] = o;
        err = fmax(err, fabs((Lp - Lm) / (2 * h) - dx[i])), mag = fmax(mag, fabs(dx[i]));
    }
    for (int i = 0; i < NT; i++) {
        double u[C], a = 0, b = 0, n = 0;
        unitc(x + (size_t)i * C, C, u);
        for (int e = 0; e < C; e++) a += u[e] * dx[i * C + e], b += dx[i * C + e], n += dx[i * C + e] * dx[i * C + e];
        if (n > 0) orth = fmax(orth, (fabs(a) + fabs(b)) / sqrt(n));
    }
    k->np = 0;
    sslk_close(k);
    printf("  backbone KoLeo: gradient vs central differences max |err| %.2e of %.2e; |dx . u| + |dx . 1| <= %.2e |dx|\n", err, mag, orth);
    return !(err < 1e-5 * mag + 1e-9) || !(mag > 0) || !(orth < 1e-9);
}
ULTRA_TEST(sslkoleobb);

#include "wpack.h"
#include "conv.h"
#include "ws.h"
#include "ultra.h"
#include <pthread.h>
#include <stdlib.h>

/* tasks 0 .. n - 1 over threads, taken in order from a shared counter */
typedef struct { void (*fn)(void *, int); void *ctx; int n; _Atomic int next; } pool;
static void *pw(void *a)
{
    pool *p = a;
    for (int i; (i = p->next++) < p->n;) p->fn(p->ctx, i);
    return nullptr;
}
static void par(int threads, int n, void (*fn)(void *, int), void *ctx)
{
    pool p = {fn, ctx, n, 0};
    pthread_t th[256];
    int k = threads < n ? threads : n;
    k = k > 256 ? 256 : k;
    for (int i = 1; i < k; i++) ultra_spawn(&th[i], pw, &p, "wpack");
    pw(&p);
    for (int i = 1; i < k; i++) pthread_join(th[i], nullptr);
}

size_t wpack_woff(const ref *r, int i)
{
    size_t o = 0;
    for (int k = 0; k < i; k++) o += conv_wbytes(r->cv[k].ci, r->cv[k].co);
    return o;
}
size_t wpack_boff(const ref *r, int i)
{
    size_t o = 0;
    for (int k = 0; k < i; k++) o += (size_t)r->cv[k].co;
    return o;
}
/* the residual scale folded into conv i (1 unless r_kb) */
static double s_of(const ref *r, const float *P, int i) { return r->cv[i].kind == RK_RB ? (double)P[r->soff + r->cv[i].l - 1] : 1; }

/* one task per conv: standardise its rows, pack both layouts, the bias */
typedef struct { const ref *r; const float *P; uint8_t *w, *wb; float *bias; } pkc;
static void pk_task(void *c_, int i)
{
    const pkc *c = c_;
    const refcv *cv = &c->r->cv[i];
    const size_t N = 27 * (size_t)cv->ci;
    const double s = s_of(c->r, c->P, i);
    float *W = malloc(cv->rows * N * 4), *b = c->bias + wpack_boff(c->r, i);
    for (int k = 0; k < cv->rows; k++)
        ws_fwd(c->P + cv->w + k * N, N, ws_a(s, (double)c->P[cv->g + k], ws_gain(cv->relu), N), W + k * N);
    const size_t o = wpack_woff(c->r, i);
    conv_wpack(W, cv->ci, cv->co, cv->rows, 0, c->w + o);
    if (c->wb) conv_wpack(W, cv->ci, cv->co, cv->rows, 1, c->wb + o);
    for (int k = 0; k < cv->co; k++) b[k] = k < cv->rows ? (float)(s * (double)c->P[cv->b + k]) : 0.f;
    free(W);
}
void wpack(const ref *r, const float *P, uint8_t *w, uint8_t *wb, float *bias)
{
    pkc c = {r, P, w, wb, bias};
    par(r->threads, REF_NCONV, pk_task, &c);
}

/* one task per output row: dW' row from G, through ws_bwd; rr[row] = sum dW' (W - mean) / std */
typedef struct { const ref *r; const float *P, *G; double *g, *rr; int i; } pgc;
static void pg_row(void *c_, int row)
{
    const pgc *c = c_;
    const refcv *cv = &c->r->cv[c->i];
    const size_t N = 27 * (size_t)cv->ci;
    float *d = malloc(N * 8), *o = d + N;
    for (int k = 0; k < cv->ci; k++)
        for (int t = 0; t < 27; t++) d[k * 27 + t] = c->G[((size_t)t * cv->ci + k) * cv->co + row];
    const double a = ws_a(s_of(c->r, c->P, c->i), (double)c->P[cv->g + row], ws_gain(cv->relu), N);
    c->rr[row] = ws_bwd(c->P + cv->w + row * N, N, a, d, o);
    for (size_t j = 0; j < N; j++) c->g[cv->w + row * N + j] = (double)o[j];
    free(d);
}
void wpack_grad(const ref *r, const float *P, int i, const float *G, const double *gb, double *g)
{
    const refcv *cv = &r->cv[i];
    const size_t N = 27 * (size_t)cv->ci;
    double *rr = malloc(sizeof *rr * (size_t)(cv->rows > 0 ? cv->rows : 1));   /* one per output row (any width) */
    pgc c = {r, P, G, g, rr, i};
    par(r->threads, cv->rows, pg_row, &c);
    const double s = s_of(r, P, i), k = ws_gain(cv->relu) / sqrt((double)N);
    double ds = 0;
    for (int o = 0; o < cv->rows; o++) {
        g[cv->g + o] = s * k * rr[o];
        g[cv->b + o] = s * gb[o];
        ds += (double)P[cv->g + o] * k * rr[o] + (double)P[cv->b + o] * gb[o];
    }
    if (cv->kind == RK_RB) g[r->soff + cv->l - 1] = ds;
    free(rr);
}

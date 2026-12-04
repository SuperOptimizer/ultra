#ifndef T
/* CPU reference of the U-Net (ref.h). The typed part (end of file) is included twice: T = float (F32, FP4) and double (F64). */
#include "lg16.h"
#include "ref.h"
#include "ultra.h"
#include "mx.h"
#include "ws.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <math.h>
#include "fp.h"
#include "bf16.h"

/* ---- a persistent pool: par(threads, n, fn, ctx) runs fn(ctx, 0 .. n - 1) on up to threads threads ---- */
static struct {
    pthread_mutex_t call, mu;
    pthread_cond_t go, done;
    int nth, gen, left, k, n;
    void (*fn)(void *, int);
    void *ctx;
    atomic_int next;
} P = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, PTHREAD_COND_INITIALIZER};
static void *pw(void *a)
{
    const int id = (int)(intptr_t)a;
    int gen = 0;
    pthread_mutex_lock(&P.mu);
    for (;;) {
        while (P.gen == gen) pthread_cond_wait(&P.go, &P.mu);
        gen = P.gen;
        if (id >= P.k) continue;
        pthread_mutex_unlock(&P.mu);
        for (int i; (i = atomic_fetch_add(&P.next, 1)) < P.n;) P.fn(P.ctx, i);
        pthread_mutex_lock(&P.mu);
        if (!--P.left) pthread_cond_signal(&P.done);
    }
    return nullptr;
}
static void par(int threads, int n, void (*fn)(void *, int), void *ctx)
{
    int k = (threads < n ? threads : n) - 1;
    if (k > 255) k = 255;
    if (k <= 0) {
        for (int i = 0; i < n; i++) fn(ctx, i);
        return;
    }
    pthread_mutex_lock(&P.call);
    pthread_mutex_lock(&P.mu);
    for (; P.nth < k; P.nth++) {
        pthread_t t;
        ultra_spawn(&t, pw, (void *)(intptr_t)P.nth, "ref pool");
        pthread_detach(t);
    }
    P.fn = fn; P.ctx = ctx; P.n = n; P.k = k; P.left = k;
    atomic_store(&P.next, 0);
    P.gen++;
    pthread_cond_broadcast(&P.go);
    pthread_mutex_unlock(&P.mu);
    for (int i; (i = atomic_fetch_add(&P.next, 1)) < n;) fn(ctx, i);
    pthread_mutex_lock(&P.mu);
    while (P.left) pthread_cond_wait(&P.done, &P.mu);
    pthread_mutex_unlock(&P.mu);
    pthread_mutex_unlock(&P.call);
}
static void *zalloc(size_t bytes)
{
    void *p = aligned_alloc(64, (bytes + 63) / 64 * 64);
    if (!p) { fprintf(stderr, "ref: out of memory (%zu bytes)\n", bytes); abort(); }
    return memset(p, 0, bytes);
}

/* ---- tensors: copies of whole 32-channel blocks (fold, unfold, concat, split), on the values and on the MX4 bytes ---- */
static ref_t t_view(int C, const int n[3], size_t es, void *f, uint8_t *q)
{
    return (ref_t){C, {n[0], n[1], n[2]}, (size_t)n[0] * n[1] * n[2], es, f, q};
}
static void t_alloc(ref_t *t, int C, const int n[3], size_t es, int q)
{
    *t = t_view(C, n, es, nullptr, nullptr);
    t->f = zalloc(t->V * C * es);
    if (q) t->q = zalloc(ref_mxbytes(C, t->V));
}
static void t_free(ref_t *t) { free(t->f); free(t->q); }
static inline void blk(const ref_t *d, int db, size_t dv, const ref_t *s, int sb, size_t sv)
{
    if (d->f && s->f) memcpy((char *)d->f + (dv * d->C + 32 * (size_t)db) * d->es, (const char *)s->f + (sv * s->C + 32 * (size_t)sb) * s->es, 32 * s->es);
    if (d->q && s->q) {
        memcpy(d->q + ((size_t)db * d->V + dv) * 16, s->q + ((size_t)sb * s->V + sv) * 16, 16);
        d->q[(size_t)d->C / 32 * d->V * 16 + (size_t)db * d->V + dv] = s->q[(size_t)s->C / 32 * s->V * 16 + (size_t)sb * s->V + sv];
    }
}
/* coarse c (8 w channels: sub-voxel s = (z&1) 4 + (y&1) 2 + (x&1), channel s w + k) <-> w channels of the fine f from block fb */
static void t_fold(const ref_t *c, const ref_t *f, int fb, int w, int un)
{
    const int D = c->n[0], H = c->n[1], W = c->n[2], nb = w / 32;
    for (int z = 0; z < D; z++)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                for (int s = 0; s < 8; s++) {
                    const size_t cv = ((size_t)z * H + y) * W + x;
                    const size_t fv = ((size_t)(2 * z + (s >> 2)) * f->n[1] + 2 * y + (s >> 1 & 1)) * f->n[2] + 2 * x + (s & 1);
                    for (int b = 0; b < nb; b++) {
                        if (un) blk(f, fb + b, fv, c, s * nb + b, cv);
                        else blk(c, s * nb + b, cv, f, fb + b, fv);
                    }
                }
}
static void t_copy(const ref_t *d, int db, const ref_t *s, int sb, int nb)   /* nb blocks, same grid */
{
    for (size_t v = 0; v < d->V; v++)
        for (int b = 0; b < nb; b++) blk(d, db + b, v, s, sb + b, v);
}

/* MX4 of a [V][C] float tensor: per (voxel, block), words keyed (blk V + v) 4 + word; f becomes the decoded values */
typedef struct { float *f; uint8_t *q; int C; size_t V; uint32_t seed; } quc;
static void qu_task(void *c_, int i)
{
    const quc *c = c_;
    const int nb = c->C / 32;
    for (size_t v = (size_t)i * 256; v < c->V && v < (size_t)i * 256 + 256; v++)
        for (int b = 0; b < nb; b++) {
            float *x = c->f + v * c->C + 32 * b;
            uint8_t *q = c->q + ((size_t)b * c->V + v) * 16;
            const unsigned s = mx4_enc(x, c->seed, ((uint64_t)b * c->V + v) * 4, 1, q);
            c->q[(size_t)nb * c->V * 16 + (size_t)b * c->V + v] = (uint8_t)s;
            mx4_dec(q, s, x);
        }
}
static void t_quant(int threads, const ref_t *t, uint32_t seed)
{
    quc c = {t->f, t->q, t->C, t->V, seed};
    par(threads, (int)((t->V + 255) / 256), qu_task, &c);
}
static void t_dec(const ref_t *t)
{
    const int nb = t->C / 32;
    for (int b = 0; b < nb; b++)
        for (size_t v = 0; v < t->V; v++)
            mx4_dec(t->q + ((size_t)b * t->V + v) * 16, t->q[(size_t)nb * t->V * 16 + (size_t)b * t->V + v], (float *)t->f + v * t->C + 32 * b);
}
/* the masked cells of t (m: one byte per cell, non-zero = masked) set to zero: the values and the MX4 bytes (a zero block's) */
static void t_mzero(const ref_t *t, const uint8_t *m)
{
    const int nb = t->C / 32;
    float z[32] = {0};
    uint8_t zq[16];
    const unsigned zs = mx4_enc(z, 0, 0, 1, zq);
    for (size_t v = 0; v < t->V; v++) {
        if (!m[v]) continue;
        if (t->f) memset((char *)t->f + v * t->C * t->es, 0, t->C * t->es);
        if (t->q) for (int b = 0; b < nb; b++) { memcpy(t->q + ((size_t)b * t->V + v) * 16, zq, 16); t->q[(size_t)nb * t->V * 16 + (size_t)b * t->V + v] = (uint8_t)zs; }
    }
}
/* the skip mask (NETSPEC 5): level 0 is ct == 0; a cell of level l is masked when its eight children are */
static void masks(ref *r, const uint8_t *ct)
{
    const size_t V = r->x.V;
    for (size_t v = 0; v < V; v++) r->mk[0][v] = !ct[v];
    for (int l = 1; l < 6; l++) {
        const int D = r->n[0] >> l, H = r->n[1] >> l, W = r->n[2] >> l;
        const uint8_t *f = r->mk[l - 1];
        for (int z = 0; z < D; z++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++) {
                    uint8_t a = 1;
                    for (int s = 0; s < 8; s++) a &= f[((size_t)(2 * z + (s >> 2)) * 2 * H + 2 * y + (s >> 1 & 1)) * 2 * W + 2 * x + (s & 1)];
                    r->mk[l][((size_t)z * H + y) * W + x] = a;
                }
    }
}
void ref_mzero(uint8_t *q, int C, size_t V, const uint8_t *m)
{
    const ref_t t = {C, {0}, V, 4, nullptr, q};
    t_mzero(&t, m);
}
static int nthreads(int t) { return t > 0 ? t : ultra_threads(); }

#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)
#define F(x) CAT(x, SFX)
#define T float
#define SFX _f
#define WSFWD ws_fwd
#define WSBWD ws_bwd
#include "ref.c"
#undef T
#undef SFX
#undef WSFWD
#undef WSBWD
#define T double
#define SFX _d
#define WSFWD ws_fwd_d
#define WSBWD ws_bwd_d
#include "ref.c"
#undef T

/* ---- the network ---- */
static const int WL[6] = {32, 64, 96, 128, 160, 192};
static uint64_t rng(uint64_t *s)   /* splitmix64 */
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static double unif(uint64_t *s) { return ((rng(s) >> 11) + 0.5) * 0x1p-53; }

static void table(ref *r)
{
    refcv *cv = r->cv;
    for (int l = 0; l < 6; l++) {
        cv[2 * l] = (refcv){l ? 8 * WL[l - 1] : 32, WL[l], WL[l], l, RK_EA, l, l ? 2 * l - 1 : -1, l > 0};
        cv[2 * l + 1] = (refcv){WL[l], WL[l], WL[l], l, RK_EB, l, 2 * l, 1};
    }
    for (int k = 1; k <= 8; k++) {
        cv[10 + 2 * k] = (refcv){192, 192, 192, 5, RK_RA, k, k == 1 ? 11 : 9 + 2 * k, 1};
        cv[11 + 2 * k] = (refcv){192, 192, 192, 5, RK_RB, k, 10 + 2 * k, 1};
    }
    for (int l = 4; l >= 0; l--) {
        const int b = 28 + 3 * (4 - l);
        cv[b] = (refcv){WL[l + 1], 8 * WL[l], 8 * WL[l], l + 1, RK_U, l, l == 4 ? 27 : b - 1, 1};
        cv[b + 1] = (refcv){2 * WL[l], WL[l], WL[l], l, RK_DA, l, b, 1};
        cv[b + 2] = (refcv){WL[l], WL[l], WL[l], l, RK_DB, l, b + 1, 1};
    }
    cv[REF_HEAD] = (refcv){32, 32, r->K, 0, RK_HEAD, 0, 42, 1};
    size_t o = 0, wo = 0;
    for (int i = 0; i < REF_NCONV; i++) { cv[i].w = o; o += (size_t)cv[i].co * cv[i].ci * 27; cv[i].wo = wo; wo += 27 * (size_t)cv[i].ci * cv[i].co; }
    r->nw = o;
    r->nwq = wo;
    for (int i = 0; i < REF_NCONV; i++) { cv[i].b = o; cv[i].g = o + cv[i].rows; o += 2 * (size_t)cv[i].rows; }
    r->soff = o;
    r->np = o + 8;
}

ref *ref_open(int mode, uint64_t seed, int threads) { return ref_open_k(mode, seed, threads, REF_K); }
ref *ref_open_k(int mode, uint64_t seed, int threads, int K)
{
    if (!ref_rows_ok(K)) { fprintf(stderr, "ref: %d head rows: a run takes whole row groups, 3 (ink), 19 (+ grey), 21 (+ surface), 24 (+ fibre) or 32 (+ geometry)\n", K); exit(2); }
    ref *r = calloc(1, sizeof *r);
    r->K = K;
    r->mode = mode;
    r->threads = nthreads(threads);
    r->run = (uint32_t)(seed ^ seed >> 32);
    table(r);
    r->p = zalloc(r->np * 4);
    r->g = zalloc(r->np * 8);
    uint64_t s = seed;
    for (int i = 0; i < REF_NCONV; i++) {   /* He normal by Box-Muller, conv by conv, row by row; u_l: w_l rows, replicated */
        const refcv *c = &r->cv[i];
        const size_t N = 27 * (size_t)c->ci;
        const int rows = c->kind == RK_U ? c->rows / 8 : c->rows;
        float *w = r->p + c->w;
        const double sd = sqrt(2.0 / (double)N);
        for (size_t j = 0; j < rows * N; j += 2) {
            const double u0 = unif(&s), u1 = unif(&s), rad = sqrt(-2 * log(u0)) * sd;
            w[j] = (float)(rad * cos(2 * M_PI * u1));
            w[j + 1] = (float)(rad * sin(2 * M_PI * u1));
        }
        if (c->kind == RK_U)
            for (int k = 1; k < 8; k++) memcpy(w + k * rows * N, w, rows * N * 4);
        for (int k = 0; k < c->rows; k++) r->p[c->g + k] = 1.f;
    }
    /* the residual scales start at 1/sqrt(8) (user, 2026-12-04; NETSPEC 3): each block adds s^2 of its input's variance (a He-initialised
       branch keeps its input's size), so the 8 blocks together add about the input's own variance. At 0 they stayed near 0 in every run
       (|s| < 0.08: the 8 blocks' 16M weights barely trained) */
    for (int k = 0; k < 8; k++) r->p[r->soff + k] = (float)(1.0 / sqrt(8.0));
    const size_t eb = mode == REF_F64 ? 8 : 4;
    r->weff = zalloc(r->nw * eb);
    r->w = zalloc(r->nwq * eb);
    r->wb = zalloc(r->nwq * eb);
    if (mode == REF_F64) { r->pd = zalloc(r->np * 8); ref_sync(r); }
    return r;
}
void ref_sync(ref *r) { for (size_t i = 0; i < r->np; i++) r->pd[i] = r->p[i]; }
size_t ref_np(int K)
{
    ref r = {.K = K};
    table(&r);
    return r.np;
}
void ref_remap(const ref *r, const float *src, int K, float *dst)
{
    const refcv *h = &r->cv[REF_HEAD];
    const int m = K < r->K ? K : r->K;
    const size_t N = 27 * (size_t)h->ci;
    memcpy(dst, src, h->w * 4);                                        /* the weights of convs 0 .. 42 */
    memcpy(dst + h->w, src + h->w, (size_t)m * N * 4);                 /* the head's rows both have */
    memset(dst + h->w + (size_t)r->K * N, 0, (size_t)(h->co - r->K) * N * 4);
    memcpy(dst + r->nw, src + r->nw, (h->b - r->nw) * 4);              /* biases and gains of convs 0 .. 42 */
    memcpy(dst + h->b, src + h->b, (size_t)m * 4);                     /* the head's: b [K], g [K] in the source */
    memcpy(dst + h->g, src + h->b + K, (size_t)m * 4);
    memcpy(dst + r->soff, src + h->b + 2 * (size_t)K, 8 * 4);          /* s[8] */
}
static void bufs_free(ref *r)
{
    if (!r->n[0]) return;
    t_free(&r->x); t_free(&r->gz); t_free(&r->gx);
    for (int i = 0; i < REF_HEAD; i++) { t_free(&r->a[i]); t_free(&r->ga[i]); }
    for (int l = 0; l < 5; l++) t_free(&r->gc[l]);
    for (int l = 1; l < 6; l++) t_free(&r->gf[l]);
    free(r->logit); free(r->sc); free(r->wm);
    for (int l = 0; l < 6; l++) free(r->mk[l]);
    for (int k = 0; k < 9; k++) free(r->mb[k]), r->mb[k] = nullptr;
    r->n[0] = 0;
}
void ref_close(ref *r)
{
    if (!r) return;
    bufs_free(r);
    free(r->p); free(r->pd); free(r->g); free(r->weff); free(r->w); free(r->wb);
    free(r);
}
int ref_tap(const ref *r, int level)
{
    if (!level) return REF_HEAD - 1;
    for (int i = 0; i < REF_NCONV; i++)
        if (r->cv[i].kind == RK_U && r->cv[i].l == level - 1) return r->cv[i].src;   /* d_level is what u_{level-1} reads */
    return -1;
}
int ref_segs(const ref *r, opt_seg *seg)
{
    if (seg) {
        for (int i = 0; i < REF_NCONV; i++) seg[i] = (opt_seg){1, r->cv[i].co, 27 * r->cv[i].ci, r->cv[i].w, (size_t)r->cv[i].co * 27 * r->cv[i].ci};
        seg[REF_NCONV] = (opt_seg){0, 0, 0, r->nw, r->np - r->nw};
    }
    return REF_NCONV + 1;
}
/* the buffers of window n: stored tensors and scratch (sc: inputs, operands, wgrad partials); -1 and a message for a side that is
   not a multiple of 32 (the buffers kept) */
static int bufs(ref *r, const int n[3])
{
    if (r->n[0] == n[0] && r->n[1] == n[1] && r->n[2] == n[2]) return 0;
    for (int k = 0; k < 3; k++)
        if (n[k] < 32 || n[k] % 32) { fprintf(stderr, "ref: window sides must be multiples of 32 (%d %d %d)\n", n[0], n[1], n[2]); return -1; }
    bufs_free(r);
    memcpy(r->n, n, sizeof r->n);
    const size_t es = r->mode == REF_F64 ? 8 : 4;
    const int q = r->mode == REF_FP4;
    int nl[6][3];
    for (int l = 0; l < 6; l++) for (int k = 0; k < 3; k++) nl[l][k] = n[k] >> l;
    t_alloc(&r->x, 32, n, es, q);
    t_alloc(&r->gz, 32, n, es, q);
    t_alloc(&r->gx, 32, n, es, 0);
    size_t mx = 0, mg = 0;
    for (int i = 0; i < REF_NCONV; i++) {
        const refcv *c = &r->cv[i];
        const size_t V = (size_t)nl[c->lev][0] * nl[c->lev][1] * nl[c->lev][2];
        if (i < REF_HEAD) { t_alloc(&r->a[i], c->co, nl[c->lev], es, q); t_alloc(&r->ga[i], c->co, nl[c->lev], es, q); }
        mx = V * c->ci > mx ? V * c->ci : mx;
        mx = V * c->co > mx ? V * c->co : mx;
        const size_t gp = (size_t)nl[c->lev][0] * 27 * c->ci * c->co;
        mg = gp > mg ? gp : mg;
    }
    if (q) for (int k = 0; k < 9; k++) r->mb[k] = zalloc((size_t)nl[5][0] * nl[5][1] * nl[5][2] * 192 * 4);
    for (int l = 0; l < 5; l++) t_alloc(&r->gc[l], 2 * WL[l], nl[l], es, q);
    for (int l = 1; l < 6; l++) t_alloc(&r->gf[l], 8 * WL[l - 1], nl[l], es, q);
    r->logit = zalloc((size_t)r->K * r->x.V * 4);
    for (int l = 0; l < 6; l++) r->mk[l] = zalloc(r->x.V >> 3 * l);
    r->wm = zalloc(r->x.V);
    /* scratch: in, res, gy operand, 3 x operands (mx each); wgrad partials, G, 2 x the parameter-gradient rows (mg each) */
    r->scn = mx;
    r->sc = zalloc((6 * mx + 4 * mg) * es);
    r->scg = mg;
    return 0;
}
/* ref_grad / ref_eval need the class sets and the weights (a loss without them is no loss) and a window bufs takes: else a message,
   bad set, the gradient zero (not the last window's) and NaN */
static double refuse(ref *r, const char *why)
{
    fprintf(stderr, "ref: %s\n", why);
    r->bad = 1;
    memset(r->g, 0, r->np * 8);
    return NAN;
}

double ref_grad(ref *r, const uint8_t *ct, const uint8_t *set, const uint8_t *weight, const int n[3], uint64_t step)
{
    if (!set || !weight) return refuse(r, "ref_grad without class sets or weights");
    if (bufs(r, n)) return refuse(r, "ref_grad: window refused");
    return r->mode == REF_F64 ? run_d(r, ct, set, weight, step, 1) : run_f(r, ct, set, weight, step, 1);
}
double ref_eval(ref *r, const uint8_t *ct, const uint8_t *set, const uint8_t *weight, const int n[3])
{
    if (!set || !weight) return refuse(r, "ref_eval without class sets or weights");
    if (bufs(r, n)) return refuse(r, "ref_eval: window refused");
    return r->mode == REF_F64 ? run_d(r, ct, set, weight, 0, 0) : run_f(r, ct, set, weight, 0, 0);
}
int ref_infer(ref *r, const uint8_t *ct, const int n[3], uint8_t *prob)
{
    const size_t V = (size_t)n[0] * n[1] * n[2];
    if (bufs(r, n)) { memset(prob, 0, V * REF_K); return -1; }
    size_t i = 0;
    while (i < V && !ct[i]) i++;
    if (i == V) { memset(prob, 0, V * REF_K); return 0; }   /* every voxel masked: probability 0 at masked voxels (NETSPEC 5) */
    if (r->mode == REF_F64) run_d(r, ct, nullptr, nullptr, 0, 0);
    else run_f(r, ct, nullptr, nullptr, 0, 0);
    for (size_t v = 0; v < V; v++) {
        double z[REF_K], m = -DBL_MAX, Z = 0;
        for (int k = 0; k < REF_K; k++) { z[k] = r->logit[k * V + v]; m = fmax(m, z[k]); }
        for (int k = 0; k < REF_K; k++) Z += (z[k] = exp(z[k] - m));
        for (int k = 0; k < REF_K; k++) prob[k * V + v] = ct[v] ? (uint8_t)round(255 * z[k] / Z) : 0;   /* masked voxels: 0 */
    }
    return 0;
}

/* ---- primitives ---- */
void ref_mxenc(const float *x, int C, size_t V, uint32_t seed, uint8_t *m)
{
    float *f = malloc(V * C * 4);
    memcpy(f, x, V * C * 4);
    const ref_t t = {C, {0}, V, 4, f, m};
    t_quant(nthreads(0), &t, seed);
    free(f);
}
void ref_mxdec(const uint8_t *m, int C, size_t V, float *x)
{
    const ref_t t = {C, {0}, V, 4, x, (uint8_t *)m};
    t_dec(&t);
}
static void expand_f(const uint8_t *ct, size_t V, float *x)
{
    for (size_t v = 0; v < V; v++)
        for (int k = 0; k < 32; k++) {
            const int e = (int)ct[v] - 8 * k;
            x[v * 32 + k] = (float)((e < 0 ? 0 : e > 8 ? 8 : e) - 4);
        }
}
void ref_expand(const uint8_t *ct, size_t V, uint8_t *m)
{
    float *x = malloc(V * 32 * 4);
    expand_f(ct, V, x);
    ref_mxenc(x, 32, V, 0, m);
    free(x);
    uint8_t *mk = malloc(V);   /* mask (NETSPEC 5): zero blocks where ct == 0 */
    for (size_t v = 0; v < V; v++) mk[v] = !ct[v];
    ref_mzero(m, 32, V, mk);
    free(mk);
}
void ref_fold(const uint8_t *x, int C, const int n[3], uint8_t *y)
{
    const int h[3] = {n[0] / 2, n[1] / 2, n[2] / 2};
    const ref_t f = t_view(C, n, 4, nullptr, (uint8_t *)x), c = t_view(8 * C, h, 4, nullptr, y);
    t_fold(&c, &f, 0, C, 0);
}
void ref_unfold(const uint8_t *y, int C, const int n[3], uint8_t *x)
{
    const int h[3] = {n[0] / 2, n[1] / 2, n[2] / 2};
    const ref_t f = t_view(C, n, 4, nullptr, x), c = t_view(8 * C, h, 4, nullptr, (uint8_t *)y);
    t_fold(&c, &f, 0, C, 1);
}
void ref_concat(const uint8_t *a, const uint8_t *b, int C, size_t V, uint8_t *y)
{
    const ref_t ta = {C, {0}, V, 4, nullptr, (uint8_t *)a}, tb = {C, {0}, V, 4, nullptr, (uint8_t *)b}, ty = {2 * C, {0}, V, 4, nullptr, y};
    t_copy(&ty, 0, &ta, 0, C / 32);
    t_copy(&ty, C / 32, &tb, 0, C / 32);
}
void ref_split(const uint8_t *y, int C, size_t V, uint8_t *a, uint8_t *b)
{
    const ref_t ta = {C, {0}, V, 4, nullptr, a}, tb = {C, {0}, V, 4, nullptr, b}, ty = {2 * C, {0}, V, 4, nullptr, (uint8_t *)y};
    t_copy(&ta, 0, &ty, 0, C / 32);
    t_copy(&tb, 0, &ty, C / 32, C / 32);
}
void ref_conv(const ref_conv_p *p, int threads)
{
    threads = nthreads(threads);
    const size_t V = (size_t)p->n[0] * p->n[1] * p->n[2];
    const int cin = p->bwd ? p->co : p->ci, cout = p->bwd ? p->ci : p->co;
    float *x = zalloc(V * cin * 4), *y = zalloc(V * cout * 4), *w = zalloc(27 * (size_t)p->ci * p->co * 4), *res = nullptr, *mask = nullptr;
    float *bias = zalloc(cout * 4), *zero = zalloc(cin * 4 + 64);
    ref_mxdec(p->x, cin, V, x);
    if (p->relu) for (size_t i = 0; i < V * cin; i++) x[i] = x[i] > 0 ? x[i] : 0.f;
    if (p->resb) {
        res = zalloc(V * cout * 4);
        for (int c = 0; c < cout; c++) for (size_t v = 0; v < V; v++) res[v * cout + c] = bf16_to_f32(p->resb[(size_t)c * V + v]);
    } else if (p->res) { res = zalloc(V * cout * 4); ref_mxdec(p->res, cout, V, res); }
    if (p->mask) { mask = zalloc(V * cout * 4); ref_mxdec(p->mask, cout, V, mask); }
    if (p->bias && !p->bwd) memcpy(bias, p->bias, p->rows * 4);
    pack_f(threads, p->W, p->ci, p->co, p->rows, 1, p->bwd ? nullptr : w, p->bwd ? w : nullptr);
    conv_f(threads, x, cin, y, cout, p->n, w, p->bwd ? nullptr : bias, res, mask, zero);
    if (p->K)
        for (int k = 0; k < p->K; k++)
            for (size_t v = 0; v < V; v++) ((float *)p->y)[k * V + v] = y[v * cout + k];
    else ref_mxenc(y, cout, V, p->seed, p->y);   /* (ref_mxenc encodes a copy: y keeps its fp32 values) */
    if (p->yb) for (int c = 0; c < cout; c++) for (size_t v = 0; v < V; v++) p->yb[(size_t)c * V + v] = bf16_from_f32(y[v * cout + c]);
    free(x); free(y); free(w); free(res); free(mask); free(bias); free(zero);
}
void ref_wgrad(const uint8_t *gy, int co, const uint8_t *x, int ci, int relu, const int n[3], uint32_t seed, float *G, double *gb, int threads)
{
    threads = nthreads(threads);
    const size_t V = (size_t)n[0] * n[1] * n[2];
    float *g = zalloc(V * co * 4), *u = zalloc(V * ci * 4), *gq = zalloc(V * co * 4), *uq = zalloc(3 * V * ci * 4);
    float *Gp = zalloc((size_t)n[0] * 27 * ci * co * 4);
    ref_mxdec(gy, co, V, g);
    ref_mxdec(x, ci, V, u);
    if (relu) for (size_t i = 0; i < V * ci; i++) u[i] = u[i] > 0 ? u[i] : 0.f;
    op_f(threads, g, gq, co, n, 0, seed, 1);
    const float *uk[3] = {uq, uq + V * ci, uq + 2 * V * ci};
    for (int k = 0; k < 3; k++) op_f(threads, u, (float *)uk[k], ci, n, k - 1, 0, 1);
    wgrad_f(threads, gq, co, uk, ci, n, Gp, G);
    bsum_f(threads, g, co, n, gb);
    free(g); free(u); free(gq); free(uq); free(Gp);
}
double ref_loss(const float *logit, const uint8_t *set, const uint8_t *weight, size_t V, uint32_t seed, uint8_t *g)
{
    float *z = zalloc(V * 32 * 4), *gz = zalloc(V * 32 * 4);
    for (int k = 0; k < REF_K; k++)
        for (size_t v = 0; v < V; v++) z[v * 32 + k] = logit[k * V + v];
    const double l = loss_f(z, set, weight, V, gz);
    ref_mxenc(gz, 32, V, seed, g);
    free(z); free(gz);
    return l;
}
#else
/* ---------------- typed part: T = float (F32, FP4) or double (F64) ---------------- */
/* mcc keeps array accumulators on the stack: the micro-kernels name theirs (8 voxels or 8 channels x 2 vectors).
   512-bit double vectors crash mcc: double uses 256-bit vectors */
typedef T F(vec) __attribute__((vector_size(sizeof(T) == 4 ? 64 : 32)));
#define VL ((int)(sizeof(F(vec)) / sizeof(T)))
#define CW (2 * VL)
#define K8(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#define LD(p) (*(const F(vec) *)(p))
#define ST(p) (*(F(vec) *)(p))

/* conv: y[v][co] for one (output row, 32-channel chunk): acc = sum_t sum_i w[t][i][co] u[v + off_t][i] from zero, taps in order,
   inputs in order; then y = mask ? res + (mask > 0 ? acc : 0) : (bias + res) + acc (absent terms 0), as the device epilogue */
typedef struct { const T *u, *w, *bias, *res, *mask, *zero; T *y; int ci, co, D, H, W; } F(convc);
static void F(conv_task)(void *c_, int task)
{
    const F(convc) *c = c_;
    const int nch = c->co / 32, row = task / nch, c0 = task % nch * 32;
    const int H = c->H, W = c->W, ci = c->ci, co = c->co, z = row / H, y = row % H;
    const F(vec) zv = {0};
    T *yr = c->y + (size_t)row * W * co;
    for (int x = 0; x < W; x++) memset(yr + (size_t)x * co + c0, 0, 32 * sizeof(T));
    for (int t = 0; t < 27; t++) {
        const int zz = z + t / 9 - 1, yy = y + t / 3 % 3 - 1, dx = t % 3 - 1;
        if (zz < 0 || zz >= c->D || yy < 0 || yy >= H) continue;
        const T *ur = c->u + ((size_t)zz * H + yy) * W * ci;
        for (int x0 = 0; x0 < W; x0 += 8)
            for (int cb = c0; cb < c0 + 32; cb += CW) {
#define INI(k) F(vec) a##k = zv, e##k = zv; \
                if (x0 + k < W) { a##k = LD(yr + (size_t)(x0 + k) * co + cb); e##k = LD(yr + (size_t)(x0 + k) * co + cb + VL); }
                K8(INI)
#define PTR(k) const T *p##k = x0 + k < W && x0 + k + dx >= 0 && x0 + k + dx < W ? ur + (size_t)(x0 + k + dx) * ci : c->zero;
                K8(PTR)
                const T *wt = c->w + (size_t)t * ci * co + cb;
                for (int i = 0; i < ci; i++, wt += co) {
                    const F(vec) w0 = LD(wt), w1 = LD(wt + VL);
#define PL(k) const T s##k = p##k[i];
#define FMA(k) a##k += w0 * s##k; e##k += w1 * s##k;
                    K8(PL)
                    K8(FMA)
                }
#define STO(k) if (x0 + k < W) { ST(yr + (size_t)(x0 + k) * co + cb) = a##k; ST(yr + (size_t)(x0 + k) * co + cb + VL) = e##k; }
                K8(STO)
            }
    }
    for (int x = 0; x < W; x++)
        for (int k = c0; k < c0 + 32; k++) {
            const size_t o = ((size_t)row * W + x) * co + k;
            const T a = yr[(size_t)x * co + k], rv = c->res ? c->res[o] : (T)0;
            yr[(size_t)x * co + k] = c->mask ? rv + (c->mask[o] > 0 ? a : (T)0) : ((c->bias ? c->bias[k] : (T)0) + rv) + a;
        }
}
static void F(conv)(int threads, const T *u, int ci, T *y, int co, const int n[3], const T *w, const T *bias, const T *res, const T *mask, const T *zero)
{
    F(convc) c = {u, w, bias, res, mask, zero, y, ci, co, n[0], n[1], n[2]};
    par(threads, n[0] * n[1] * (co / 32), F(conv_task), &c);
}

/* weight gradient: per (z plane, 32 ci, 32 co) a partial Gp[z][t][ci][co] = sum over the plane's rows (in order) and x (in
   order) of g[z][y][x][co] u_kx[z + dz][y + dy][x][ci] (u_kx: the x-shifted operand); then G = sum of the planes in order */
typedef struct { const T *g, *u[3]; T *Gp, *G; int ci, co, D, H, W; size_t ng; } F(wgc);
static void F(wg_task)(void *c_, int task)
{
    const F(wgc) *c = c_;
    const int ci = c->ci, co = c->co, D = c->D, H = c->H, W = c->W, nco = co / 32, nci = ci / 32;
    const int z = task / (nci * nco), i0 = task / nco % nci * 32, c0 = task % nco * 32;
    T *Gz = c->Gp + (size_t)z * c->ng;
    for (int t = 0; t < 27; t++) {
        for (int i = i0; i < i0 + 32; i++) memset(Gz + ((size_t)t * ci + i) * co + c0, 0, 32 * sizeof(T));
        const int dz = t / 9 - 1, dy = t / 3 % 3 - 1;
        if (z + dz < 0 || z + dz >= D) continue;
        const T *u = c->u[t % 3];
        for (int y = dy < 0 ? 1 : 0; y < (dy > 0 ? H - 1 : H); y++)
            for (int ib = i0; ib < i0 + 32; ib += 8)
                for (int cb = c0; cb < c0 + 32; cb += CW) {
                    T *G = Gz + ((size_t)t * ci + ib) * co + cb;
#define ZER(k) F(vec) a##k = LD(G + k * co), e##k = LD(G + k * co + VL);
                    K8(ZER)
                    const T *gp = c->g + ((size_t)z * H + y) * W * co + cb;
                    const T *up = u + ((size_t)(z + dz) * H + y + dy) * W * ci + ib;
                    for (int x = 0; x < W; x++, gp += co, up += ci) {
                        const F(vec) g0 = LD(gp), g1 = LD(gp + VL);
#define WL_(k) const T s##k = up[k];
#define WG(k) a##k += g0 * s##k; e##k += g1 * s##k;
                        K8(WL_)
                        K8(WG)
                    }
#define GST(k) ST(G + k * co) = a##k; ST(G + k * co + VL) = e##k;
                    K8(GST)
                }
    }
}
static void F(wg_sum)(void *c_, int i)
{
    const F(wgc) *c = c_;
    const size_t e = (size_t)i * 4096 + 4096 < c->ng ? (size_t)i * 4096 + 4096 : c->ng;
    for (size_t k = (size_t)i * 4096; k < e; k++) {
        T s = c->Gp[k];
        for (int z = 1; z < c->D; z++) s += c->Gp[(size_t)z * c->ng + k];
        c->G[k] = s;
    }
}
static void F(wgrad)(int threads, const T *g, int co, const T *const u[3], int ci, const int n[3], T *Gp, T *G)
{
    F(wgc) c = {g, {u[0], u[1], u[2]}, Gp, G, ci, co, n[0], n[1], n[2], 27 * (size_t)ci * co};
    par(threads, n[0] * (ci / 32) * (co / 32), F(wg_task), &c);
    par(threads, (int)((c.ng + 4095) / 4096), F(wg_sum), &c);
}
/* gb[c] = sum_v g[v][c]: per output row in double (v in order), the rows added in order */
typedef struct { const T *g; int co, W; double *rs; } F(bsc);
static void F(bs_row)(void *c_, int row)
{
    const F(bsc) *c = c_;
    double *s = c->rs + (size_t)row * c->co;
    for (int x = 0; x < c->W; x++)
        for (int k = 0; k < c->co; k++) s[k] += (double)c->g[((size_t)row * c->W + x) * c->co + k];
}
static void F(bsum)(int threads, const T *g, int co, const int n[3], double *gb)
{
    F(bsc) c = {g, co, n[2], zalloc((size_t)n[0] * n[1] * co * 8)};
    par(threads, n[0] * n[1], F(bs_row), &c);
    for (int k = 0; k < co; k++) gb[k] = 0;
    for (int row = 0; row < n[0] * n[1]; row++)
        for (int k = 0; k < co; k++) gb[k] += c.rs[(size_t)row * co + k];
    free(c.rs);
}
/* weight-gradient operand: dst[v][C] = src through the x shift xs (zero outside the window); q: MX4 per (channel, 32 x of the
   row) keyed ((c D + z) H + y) W + x0, words 8 apart (seed 0: RN) */
typedef struct { const T *src; T *dst; int C, D, H, W, xs, q; uint32_t seed; } F(opc);
static void F(op_row)(void *c_, int row)
{
    const F(opc) *c = c_;
    const int W = c->W, z = row / c->H, y = row % c->H;
    for (int ch = 0; ch < c->C; ch++)
        for (int x0 = 0; x0 < W; x0 += 32) {
            T b[32];
            for (int i = 0; i < 32; i++) {
                const int x = x0 + i, xx = x + c->xs;
                b[i] = x < W && xx >= 0 && xx < W ? c->src[((size_t)row * W + xx) * c->C + ch] : (T)0;
            }
            if (sizeof(T) == 4 && c->q) mx4_qdq((float *)b, c->seed, (((uint64_t)ch * c->D + z) * c->H + y) * W + x0, 8);
            for (int i = 0; i < 32 && x0 + i < W; i++) c->dst[((size_t)row * W + x0 + i) * c->C + ch] = b[i];
        }
}
static void F(op)(int threads, const T *src, T *dst, int C, const int n[3], int xs, uint32_t seed, int q)
{
    F(opc) c = {src, dst, C, n[0], n[1], n[2], xs, q, seed};
    par(threads, n[0] * n[1], F(op_row), &c);
}
/* conv weights from the effective W[rows][ci][27]: w[t][ci][co] and backward-data wb[t][co][ci] = W[co][ci][26 - t];
   q: RN per (tap, output, 32-input block) of each */
typedef struct { const T *W; int ci, co, rows, q; T *w, *wb; } F(pkc);
static void F(pk_task)(void *c_, int t)
{
    const F(pkc) *c = c_;
    const int ci = c->ci, co = c->co;
    for (int pass = 0; pass < 2; pass++) {
        if (!(pass ? c->wb : c->w)) continue;
        for (int out = 0; out < (pass ? ci : co); out++)
            for (int i0 = 0; i0 < (pass ? co : ci); i0 += 32) {
                T v[32];
                for (int i = 0; i < 32; i++) {
                    const int oc = pass ? i0 + i : out, ic = pass ? out : i0 + i;
                    v[i] = oc < c->rows ? c->W[((size_t)oc * ci + ic) * 27 + (pass ? 26 - t : t)] : (T)0;
                }
                if (sizeof(T) == 4 && c->q) mx4_qdq((float *)v, 0, 0, 0);
                for (int i = 0; i < 32; i++) {
                    if (pass) c->wb[((size_t)t * co + i0 + i) * ci + out] = v[i];
                    else c->w[((size_t)t * ci + i0 + i) * co + out] = v[i];
                }
            }
    }
}
static void F(pack)(int threads, const T *W, int ci, int co, int rows, int q, T *w, T *wb)
{
    F(pkc) c = {W, ci, co, rows, q, w, wb};
    par(threads, 27, F(pk_task), &c);
}
/* class-set loss (NETSPEC 4) from z[V][32] (K used); g[V][32] = dL/dz (>= K zero); voxels in order, double */
static double F(loss)(const T *z, const uint8_t *set, const uint8_t *wt, size_t V, T *g)
{
    double sw = 0, loss = 0;
    size_t none = 0;   /* weighted voxels whose set allows no class: -log of probability 0, refused below */
    for (size_t v = 0; v < V; v++) sw += wt[v];
    const double nrm = 1 / fmax(sw, 1);
    for (size_t v = 0; v < V; v++) {
        T *gv = g + v * 32;
        for (int k = 0; k < 32; k++) gv[k] = 0;
        if (!wt[v]) continue;
        if (!(set[v] & ((1u << REF_K) - 1))) { none++; continue; }
        double e[REF_K], es[REF_K], m = -DBL_MAX, ms = -DBL_MAX, Z = 0, ZS = 0;   /* log-sum-exps over all classes and over S */
        for (int k = 0; k < REF_K; k++) {
            m = fmax(m, (double)z[v * 32 + k]);
            if (set[v] >> k & 1) ms = fmax(ms, (double)z[v * 32 + k]);
        }
        for (int k = 0; k < REF_K; k++) {
            Z += (e[k] = exp((double)z[v * 32 + k] - m));
            ZS += (es[k] = set[v] >> k & 1 ? exp((double)z[v * 32 + k] - ms) : 0);
        }
        loss += wt[v] * ((m + log(Z)) - (ms + log(ZS)));
        /* dL/dz_k = p_k outside S and -p(k | S) P inside, P = the probability outside S: p_k - p(k | S) without its cancellation
           (which lost every gradient below 1e-16 of a confident voxel, and which a fast-math compiler may regroup); exactly 0
           when S is every class */
        double zn = 0;
        for (int k = 0; k < REF_K; k++) if (!(set[v] >> k & 1)) zn += e[k];
        const int all = (set[v] & ((1u << REF_K) - 1)) == (1u << REF_K) - 1;
        const double ps = zn / Z / ZS;
        for (int k = 0; k < REF_K; k++) gv[k] = (T)(wt[v] * (all ? 0 : set[v] >> k & 1 ? -(es[k] * ps) : e[k] / Z) * nrm);
    }
    if (none) {   /* a labelling error, not a number: the caller sees a non-finite loss (ref.bad) and a zero gradient there */
        fprintf(stderr, "ref: loss refused: %zu weighted voxels have a class set with none of the %d classes in it\n", none, REF_K);
        return (double)INFINITY;
    }
    return loss * nrm;
}

/* per forward: effective weights of every conv (standardised, s folded) and their conv / backward-data layouts */
typedef struct { const ref *r; const T *P; T *weff; int rt[REF_NCONV + 1]; } F(wsc);
static double F(s_of)(const ref *r, const T *P, int i) { return r->cv[i].kind == RK_RB ? (double)P[r->soff + r->cv[i].l - 1] : 1; }
static void F(ws_task)(void *c_, int task)
{
    const F(wsc) *c = c_;
    int i = 0;
    while (task >= c->rt[i + 1]) i++;
    const refcv *cv = &c->r->cv[i];
    const int row = task - c->rt[i];
    const size_t N = 27 * (size_t)cv->ci;
    WSFWD(c->P + cv->w + row * N, N, ws_a(F(s_of)(c->r, c->P, i), (double)c->P[cv->g + row], ws_gain(cv->relu), N), c->weff + cv->w + row * N);
}
static void F(prep)(ref *r, const T *P, int bwd)
{
    F(wsc) c = {r, P, r->weff, {0}};
    for (int i = 0; i < REF_NCONV; i++) c.rt[i + 1] = c.rt[i] + r->cv[i].rows;
    par(r->threads, c.rt[REF_NCONV], F(ws_task), &c);
    for (int i = 0; i < REF_NCONV; i++) {
        const refcv *cv = &r->cv[i];
        F(pack)(r->threads, (T *)r->weff + cv->w, cv->ci, cv->co, cv->rows, r->mode == REF_FP4, (T *)r->w + cv->wo, bwd ? (T *)r->wb + cv->wo : nullptr);
    }
}
static void F(relu)(T *u, size_t n) { for (size_t i = 0; i < n; i++) u[i] = u[i] > 0 ? u[i] : (T)0; }
/* the input of conv i, relu'd (e0a: x as is), into buf */
static const T *F(input)(ref *r, int i, T *buf)
{
    const refcv *c = &r->cv[i];
    if (c->src < 0) return r->x.f;
    ref_t b = t_view(c->ci, r->a[c->src].n, sizeof(T), buf, nullptr);
    if (c->kind == RK_EA) {
        const ref_t *e = &r->a[c->src];
        b = t_view(c->ci, (const int[3]){e->n[0] / 2, e->n[1] / 2, e->n[2] / 2}, sizeof(T), buf, nullptr);
        t_fold(&b, e, 0, e->C, 0);
    } else if (c->kind == RK_DA) {
        const ref_t *u = &r->a[i - 1], *e = &r->a[2 * c->l + 1];
        b = t_view(c->ci, e->n, sizeof(T), buf, nullptr);
        t_fold(u, &b, 0, e->C, 1);
        t_copy(&b, e->C / 32, e, 0, e->C / 32);
        t_mzero(&b, r->mk[c->l]);   /* the up part under a live coarse cell; the skip part is zero there already */
    } else memcpy(buf, r->a[c->src].f, b.V * c->ci * sizeof(T));
    F(relu)(buf, b.V * c->ci);
    return buf;
}
/* dL/d(effective weights) G[t][ci][co] and gb of conv i -> the parameter gradient through the standardisation */
typedef struct { const ref *r; const T *P, *G; T *dwp, *dw; int i; double *rr; } F(pgc);
static void F(pg_row)(void *c_, int row)
{
    const F(pgc) *c = c_;
    const refcv *cv = &c->r->cv[c->i];
    const size_t N = 27 * (size_t)cv->ci;
    T *d = c->dwp + row * N, *o = c->dw + row * N;
    for (int k = 0; k < cv->ci; k++)
        for (int t = 0; t < 27; t++) d[k * 27 + t] = c->G[((size_t)t * cv->ci + k) * cv->co + row];
    const double a = ws_a(F(s_of)(c->r, c->P, c->i), (double)c->P[cv->g + row], ws_gain(cv->relu), N);
    c->rr[row] = WSBWD(c->P + cv->w + row * N, N, a, d, o);
    for (size_t j = 0; j < N; j++) c->r->g[cv->w + row * N + j] = (double)o[j];
}
static void F(pgrad)(ref *r, const T *P, int i, const T *G, const double *gb, T *scr)
{
    const refcv *cv = &r->cv[i];
    const size_t N = 27 * (size_t)cv->ci;
    double rr[1280];
    F(pgc) c = {r, P, G, scr, scr + cv->rows * N, i, rr};
    par(r->threads, cv->rows, F(pg_row), &c);
    const double s = F(s_of)(r, P, i), k = ws_gain(cv->relu) / sqrt((double)N);
    double ds = 0;
    for (int o = 0; o < cv->rows; o++) {
        r->g[cv->g + o] = s * k * rr[o];
        r->g[cv->b + o] = s * gb[o];
        ds += (double)P[cv->g + o] * k * rr[o] + (double)P[cv->b + o] * gb[o];
    }
    if (cv->kind == RK_RB) r->g[r->soff + cv->l - 1] = ds;
}

/* one window: forward; with set the loss; with bwd the backward */
static double F(run)(ref *r, const uint8_t *ct, const uint8_t *set, const uint8_t *wt, uint64_t step, int bwd)
{
    const int q4 = r->mode == REF_FP4, th = r->threads;
    const T *P = r->mode == REF_F64 ? (const T *)r->pd : (const T *)r->p;
    const size_t V = r->x.V, mx = r->scn;
    T *in = r->sc, *tmp = in + mx, *gq = tmp + mx, *uq = gq + mx, *Gp = uq + 3 * mx, *G = Gp + r->scg;
    T bias[1280], zero[1280 + 16] = {0};
    bwd = bwd && set;
    F(prep)(r, P, bwd);
    T *x = r->x.f;
    for (size_t v = 0; v < V; v++)
        for (int k = 0; k < 32; k++) {
            const int e = (int)ct[v] - 8 * k;
            x[v * 32 + k] = (T)((e < 0 ? 0 : e > 8 ? 8 : e) - 4);
        }
    if (sizeof(T) == 4 && q4) t_quant(th, &r->x, 0);
    masks(r, ct);
    t_mzero(&r->x, r->mk[0]);
    if (wt) { for (size_t v = 0; v < V; v++) r->wm[v] = r->mk[0][v] ? 0 : wt[v]; wt = r->wm; }   /* no loss at masked voxels */
    for (int i = 0; i < REF_NCONV; i++) {
        const refcv *c = &r->cv[i];
        const T *u = F(input)(r, i, in);
        const double s = F(s_of)(r, P, i);
        for (int k = 0; k < c->co; k++) bias[k] = k < c->rows ? (T)(s * (double)P[c->b + k]) : (T)0;
        const int *nl = i < REF_HEAD ? r->a[i].n : r->x.n;
        T *y = i < REF_HEAD ? r->a[i].f : tmp;
        /* r_kb's residual: m_{k-1}, in FP4 the stream as carried (bf16), not the MX4 the convs read (NETSPEC 3) */
        const int sk = sizeof(T) == 4 && q4 ? ref_stream(r, i) : -1;
        const T *res = c->kind == RK_RB ? (sk > 0 ? (const T *)r->mb[sk - 1] : (const T *)r->a[r->cv[i - 1].src].f) : nullptr;
        F(conv)(th, u, c->ci, y, c->co, nl, (const T *)r->w + c->wo, bias, res, nullptr, zero);
        if (sk >= 0) for (size_t j = 0; j < r->a[i].V * c->co; j++) r->mb[sk][j] = bf16_round((float)y[j]);
        if (i < REF_HEAD && sizeof(T) == 4 && q4) t_quant(th, &r->a[i], 0);
        /* every stored tensor is zero at the masked cells of its level (bias, residual and all); the head's logits too */
        const ref_t tl = t_view(32, r->x.n, sizeof(T), tmp, nullptr);
        t_mzero(i < REF_HEAD ? &r->a[i] : &tl, r->mk[c->lev]);
        if (sk >= 0) { const ref_t tb = t_view(c->co, r->a[i].n, 4, r->mb[sk], nullptr); t_mzero(&tb, r->mk[c->lev]); }
    }
    if (sizeof(T) == 4 && q4)   /* the device keeps the logits as fp16 planes (lg16.h): the FP4 reference rounds them the same way */
        for (int k = 0; k < r->K; k++)
            for (size_t v = 0; v < V; v++) tmp[v * 32 + k] = (T)lg16_to_f32(lg16_from_f32((float)tmp[v * 32 + k]));
    for (int k = 0; k < r->K; k++)
        for (size_t v = 0; v < V; v++) r->logit[k * V + v] = (float)tmp[v * 32 + k];
    if (!set) return 0;
    const double loss = F(loss)(tmp, set, wt, V, r->gz.f);
    if (!bwd) return loss;
    r->bad = !fp_isfinite(loss);
    memset(r->g, 0, r->np * 8);
    if (sizeof(T) == 4 && q4) t_quant(th, &r->gz, mx_seed(r->run, step, REF_NCONV, 1));
    t_mzero(&r->gz, r->mk[0]);
    double gb[1280];
    for (int i = REF_HEAD; i >= 0; i--) {
        const refcv *c = &r->cv[i];
        const ref_t *ty = i == REF_HEAD ? &r->gz : &r->ga[i];
        const T *gy = ty->f;
        const int *nl = ty->n;
        const size_t Vl = ty->V;
        const T *u = F(input)(r, i, in);
        F(op)(th, gy, gq, c->co, nl, 0, q4 ? mx_seed(r->run, step, i, 2) : 0, q4);
        const T *uk[3] = {uq, uq + Vl * c->ci, uq + 2 * Vl * c->ci};
        for (int k = 0; k < 3; k++) F(op)(th, u, (T *)uk[k], c->ci, nl, k - 1, 0, q4);
        F(wgrad)(th, gq, c->co, uk, c->ci, nl, Gp, G);
        F(bsum)(th, gy, c->co, nl, gb);
        F(pgrad)(r, P, i, G, gb, G + r->scg);
        if (i == 0 && !r->want_gx) break;
        const ref_t *o = c->kind == RK_EA ? (c->l ? &r->gf[c->l] : &r->gx) : c->kind == RK_DA ? &r->gc[c->l] : &r->ga[c->src];
        const T *res = nullptr;
        if (c->kind == RK_RA) res = r->ga[i + 1].f;
        if (c->kind == RK_EA && c->l) {   /* the skip half of concat_{l-1}'s gradient, folded */
            const ref_t *gc = &r->gc[c->l - 1];
            const ref_t tv = t_view(o->C, o->n, sizeof(T), tmp, nullptr);
            t_fold(&tv, gc, gc->C / 64, gc->C / 2, 0);
            res = tmp;
        }
        if (c->kind == RK_U && r->tg[c->l + 1]) {   /* the tap gradient of d_{l+1}, the tensor this conv reads (ref.h) */
            const float *tg = r->tg[c->l + 1];
            for (size_t k = 0; k < o->V * o->C; k++) tmp[k] = (T)tg[k];
            if (sizeof(T) == 4 && q4)
                for (size_t v = 0; v < o->V; v++)
                    for (int b = 0; b < o->C / 32; b++) mx4_qdq((float *)tmp + v * o->C + 32 * b, mx_seed(r->run, step, REF_NCONV + c->l + 1, 1), ((uint64_t)b * o->V + v) * 4, 1);
            res = tmp;
        }
        F(conv)(th, gy, c->co, o->f, c->ci, nl, (const T *)r->wb + c->wo, nullptr, res, i ? u : nullptr, zero);
        if (sizeof(T) == 4 && q4 && o != &r->gx) t_quant(th, o, mx_seed(r->run, step, i, 1));
        /* the gradient of a stored tensor is zero where the tensor is forced to zero: nothing flows into or out of the mask */
        t_mzero(o, r->mk[c->lev]);
        if (c->kind == RK_EA && c->l) { t_fold(o, &r->ga[c->src], 0, r->ga[c->src].C, 1); t_mzero(&r->ga[c->src], r->mk[c->lev - 1]); }
        if (c->kind == RK_DA) t_fold(&r->ga[i - 1], o, 0, o->C / 2, 0);
    }
    r->bad = r->bad || !fp_all_finite(r->g, r->np);
    return loss;
}
#undef VL
#undef CW
#undef K8
#undef LD
#undef ST
#undef INI
#undef PTR
#undef FMA
#undef PL
#undef STO
#undef ZER
#undef WG
#undef WL_
#undef GST
#endif

/* Optimiser (NETSPEC 6): 0 AdamW without weight decay, 1 NorMuon (Adam for the non-matrix segments), 2 adaptive Muon (1 + DoG with
   online kappa + autocool, ufsm src/admctl.h). Host, fp32 state, pthreads; every sum is a fixed-order sum of fixed-size partials, so
   the result does not depend on the thread count. A non-finite gradient skips the step: nothing changes, no counter advances.

   One step: u = the update per unit step size for every element (Adam: mhat / (sqrt(vhat) + eps); matrices: NorMuon's direction times
   each row's own weight scale), then p -= f u with f = lr (kinds 0, 1) or f = autocool x DoG's eta (kind 2, eta0 = lr), then
   ema = 0.999 ema + 0.001 p.
   NorMuon (ufsm nn_opt.cu nn_muon_ext_batch with --normuon 1 --muon-scale rms --muon-fro 1, DESIGN.md 2026-11-13 / 11-15): Nesterov
   momentum 0.95 (mom = 0.95 mom + g, x = g + 0.95 mom), x / (|x|_F + 1e-7), 5 Newton-Schulz iterations of Keller Jordan's quintic
   through the Co x Co Gram, rows divided by sqrt of the EMA (0.95, ufsm's --normuon-beta2 default, no bias correction: the rescale
   cancels it) of their mean square, then the matrix rescaled to element RMS 1 over its non-zero rows (ufsm kept the quintic's own RMS,
   0.83-0.91 of the nominal; here it is exact. Rows that are all zero, the head's rows >= K, do not count), then row r times sigma_r,
   the population standard deviation of master row r (what the weight standardisation divides by), and the whole matrix times its
   signal ratio q = min(1, (1 - 0.95) |x|_F / sqrt(vhat)), vhat the bias-corrected EMA (0.99, Adam's) of |g|_F^2 of that matrix: the
   matrix-level form of Adam's mhat / sqrt(vhat). q is 1 for a steady gradient, 1 - 0.95^(t+1) on the first steps (the momentum is not
   bias-corrected: a warm-up of about 45 steps), about 0.17 on pure noise, and falls with the gradient when the loss is fitted.
   So a matrix step is relative: |dW_r| = f |W_r - mean W_r| x (row r's share of the direction, 1 on average), and the step size f of
   kinds 1 and 2 is the update / weight ratio per step. Why (2026-12-01, first GPU runs): a standardised row's function does not depend
   on its scale, only the angle of the step counts, and He masters have sigma = sqrt(2 / N); the fixed element RMS 0.2 f used before
   was an angle of 0.2 f sqrt(N / 2) per step: 0.4% (N = 864) to 2.6% (N = 34560) at f = 1e-3, largest in the fold convs, whose
   outputs then ran away through the depth (loss 2e4 at step 170; pre-activation RMS 1e5-1e6 in the step-600 checkpoints; ufsm
   trained at 0.1-0.3%). And Muon's |x|_F
   normalisation alone makes the step blind to the gradient's size: a fitted window kept moving every row at the full ratio (output
   scale x 1.05 per step until one step overshot), where AdamW's ratio falls 50x in 100 steps; q restores that. */
#include "opt.h"
#include "ultra.h"
#include <math.h>
#include "fp.h"
#include "opt_k.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { CH = 1 << 16 };            /* piece length (elementwise work and partial sums) */
static int opt_threads;           /* 0: every core (the tests set it) */

/* the probe statistics over entries [a, b) (ufsm adm_stat_k): pr = [e | theta_prev | theta_start | centre], np each; t[6] += c, q, a1, a2, pw, yy */
static void ad_stat(float *pr, size_t np, const float *v, const float *th, size_t a, size_t b, const double *S, float lam, float ck, double t[6])
{
    float *E = pr, *TP = pr + np, *TSt = pr + 2 * np, *TC = pr + 3 * np; const int tv = S[TV] != 0.0, ws = S[WS] != 0.0;
    for (size_t j = a; j < b; j++) {
        const float x = v[j], e = E[j], th_ = th[j]; t[0] += (double)x * e; t[1] += (double)x * x; E[j] = lam * e + x;
        if (tv) { const float tp = TP[j], dd = tp - th_, c = TC[j]; t[2] += (double)(tp - c) * dd; t[3] += (double)dd * dd; const float cn = c + ck * (th_ - c); TC[j] = cn; t[5] += (double)(th_ - cn) * (th_ - cn); }
        else TC[j] = th_;
        TP[j] = th_;
        if (ws) TSt[j] = th_; else { const float w = th_ - TSt[j]; t[4] += (double)w * w; }
    }
}

/* ---- thread pool: par() runs fn(ctx, 0 .. n-1) on the caller and whichever workers wake while it runs (the caller never waits for
   a worker that has not started: on a loaded machine small regions do not stall on the scheduler) ---- */
typedef struct { pthread_mutex_t mu; pthread_cond_t go, done; pthread_t th[256]; int nth, gen, open, active, stop, n; void (*fn)(void *, int); void *ctx; atomic_int next; } pool;
static void pool_run(pool *P) { for (int i; (i = atomic_fetch_add(&P->next, 1)) < P->n;) P->fn(P->ctx, i); }
static void *pool_main(void *a)
{
    pool *P = a; int gen = 0;
    pthread_mutex_lock(&P->mu);
    for (;;) {
        while (!P->stop && !(P->open && P->gen != gen)) pthread_cond_wait(&P->go, &P->mu);
        if (P->stop) break;
        gen = P->gen; P->active++; pthread_mutex_unlock(&P->mu);
        pool_run(P);
        pthread_mutex_lock(&P->mu);
        if (--P->active == 0) pthread_cond_signal(&P->done);
    }
    pthread_mutex_unlock(&P->mu);
    return nullptr;
}
static void par(pool *P, int n, void (*fn)(void *, int), void *ctx)
{
    if (P->nth == 1 || n <= 1) { for (int i = 0; i < n; i++) fn(ctx, i); return; }
    pthread_mutex_lock(&P->mu);
    P->fn = fn; P->ctx = ctx; P->n = n; atomic_store(&P->next, 0); P->gen++; P->open = 1;
    pthread_cond_broadcast(&P->go); pthread_mutex_unlock(&P->mu);
    pool_run(P);
    pthread_mutex_lock(&P->mu);
    P->open = 0;
    while (P->active) pthread_cond_wait(&P->done, &P->mu);
    pthread_mutex_unlock(&P->mu);
}

/* ---- fp32 GEMM C = al (A B) + be D, row-major; A given transposed (at: K x M), B: K x N; M % 8 == 0, N % 16 == 0. Every element sums
   its k slice in order and the slices (ks long, each into its own C at c + slice cs, summed by the caller) are fixed by the shape, so
   threads do not change a bit. 32 x 128 tasks, k in chunks of 256 packed into contiguous 8- and 16-wide panels (each chunk's sum added
   to C's), 8 x 16 register tiles; up: only the tiles that reach the upper triangle (a symmetric product: the caller mirrors it, bit for
   bit what the full product gives). Every operand of Newton-Schulz is symmetric or transposed already, so nothing is transposed here. ---- */
typedef float v8 __attribute__((vector_size(32)));
static inline v8 ld8(const float *p) { v8 v; memcpy(&v, p, 32); return v; }
static inline void st8(float *p, v8 v) { memcpy(p, &v, 32); }
enum { MB = 32, NB = 128, KC = 256, GKS = 2048 };   /* GKS: the Gram's k slice (keeps 32 threads busy on 192 x 34560) */
typedef struct { int M, N, K, ks, up; const float *at, *b; float *c; size_t cs; float al, be; const float *d; } gm;
#define AC(r) v8 c##r##0 = z, c##r##1 = z;
#define FM(r) s = a[r]; c##r##0 += s * b0; c##r##1 += s * b1;
#define ST(r) st8(t + 16 * r, c##r##0); st8(t + 16 * r + 8, c##r##1);
/* t (8 x 16) = a (packed [k][8]) b (packed [k][16]); out of line: mcc keeps the 16 accumulators in registers only here */
__attribute__((noinline)) static void core(const float *a, const float *b, int nk, float *t)
{
    const v8 z = ld8(b) * 0.f;
    AC(0) AC(1) AC(2) AC(3) AC(4) AC(5) AC(6) AC(7)
    for (int k = 0; k < nk; k++, a += 8, b += 16) {
        const v8 b0 = ld8(b), b1 = ld8(b + 8); float s;
        FM(0) FM(1) FM(2) FM(3) FM(4) FM(5) FM(6) FM(7)
    }
    ST(0) ST(1) ST(2) ST(3) ST(4) ST(5) ST(6) ST(7)
}
static int tile_j0(const gm *g, int ib) { return g->up ? ib * MB / NB : 0; }   /* the first column block of row block ib */
static int ntiles(const gm *g)
{
    const int ni = (g->M + MB - 1) / MB, nj = (g->N + NB - 1) / NB; int t = 0;
    for (int ib = 0; ib < ni; ib++) t += nj - tile_j0(g, ib);
    return t;
}
static void gemm_task(void *c_, int t)
{
    const gm *g = c_; const int nt = ntiles(g), sl = t / nt, nj = (g->N + NB - 1) / NB; int ib = 0; t %= nt;
    while (t >= nj - tile_j0(g, ib)) t -= nj - tile_j0(g, ib++);
    const int i0 = ib * MB, j0 = (tile_j0(g, ib) + t) * NB, ni = ((i0 + MB < g->M ? i0 + MB : g->M) - i0) / 8, nn = ((j0 + NB < g->N ? j0 + NB : g->N) - j0) / 16;
    const int kb = sl * g->ks, ke = kb + g->ks < g->K ? kb + g->ks : g->K; const size_t N = g->N; float *c = g->c + sl * g->cs;
    float pa[MB * KC], pb[NB * KC], tt[128];
    for (int k0 = kb; k0 < ke; k0 += KC) {
        const int nk = k0 + KC < ke ? KC : ke - k0, first = k0 == kb, last = k0 + KC >= ke;
        for (int k = 0; k < nk; k++) {
            const float *a = g->at + (size_t)(k0 + k) * g->M + i0, *b = g->b + (k0 + k) * N + j0;
            for (int ii = 0; ii < ni; ii++) st8(pa + (ii * KC + k) * 8, ld8(a + 8 * ii));
            for (int jj = 0; jj < nn; jj++) { st8(pb + (jj * KC + k) * 16, ld8(b + 16 * jj)); st8(pb + (jj * KC + k) * 16 + 8, ld8(b + 16 * jj + 8)); }
        }
        for (int ii = 0; ii < ni; ii++)
            for (int jj = 0; jj < nn; jj++) {
                core(pa + ii * KC * 8, pb + jj * KC * 16, nk, tt);
                const size_t o = (i0 + 8 * ii) * N + j0 + 16 * jj;
                for (int r = 0; r < 8; r++)
                    for (int h = 0; h < 16; h += 8) {
                        v8 x = ld8(tt + 16 * r + h); float *cc = c + o + r * N + h;
                        if (!first) x += ld8(cc);
                        if (last) { x = x * g->al; if (g->d) x += g->be * ld8(g->d + o + r * N + h); }
                        st8(cc, x);
                    }
            }
    }
}
static void gemm(pool *P, gm g) { par(P, ntiles(&g) * ((g.K + g.ks - 1) / g.ks), gemm_task, &g); }
typedef struct { const float *x; float *t; int r, c, ns; const float *p; } tr;
static void tr_task(void *c_, int b)
{
    const tr *q = c_; const int c0 = b * 64, c1 = c0 + 64 < q->c ? c0 + 64 : q->c;
    for (int i = 0; i < q->r; i++)
        for (int k = c0; k < c1; k++) q->t[(size_t)k * q->r + i] = q->x[(size_t)i * q->c + k];
}
static void sym_sum(void *c_, int i)   /* row i's upper part = the ordered sum of the ns slices */
{
    const tr *q = c_; const size_t n = q->r;
    for (size_t j = i; j < n; j++) { float s = q->p[i * n + j]; for (int l = 1; l < q->ns; l++) s += q->p[l * n * n + i * n + j]; q->t[i * n + j] = s; }
}
static void sym_mirror(void *c_, int i) { const tr *q = c_; const size_t n = q->r; for (size_t j = 0; j < (size_t)i; j++) q->t[i * n + j] = q->t[j * n + i]; }

/* ---- the optimiser ---- */
typedef struct { int s; size_t a, b; } piece;
struct opt {
    int kind, nseg, npc, ppc;     /* ppc: probe chunks */
    int map;                      /* the matrices' polar map (opt_k.h OM_*; opt_map) */
    opt_seg *seg; piece *pc; size_t n, nv, nr, np, *voff, *roff;
    double lr, S[NST]; int64_t t;
    float *m, *v, *row, *x0, *pr;  /* state: momentum / Adam's first moment (n), Adam's second moment (nv), NorMuon row EMAs (nr), DoG origin (n), probe (4 np) */
    double *gv, *pg;               /* state: EMA of |g|_F^2 per segment (matrices; nseg); scratch: its partials per piece */
    float *u, *X, *Y, *T, *A, *B, *G, *ps;   /* scratch: the step per unit size (n), Newton-Schulz buffers (G: the Gram's k slices), probe samples (2 np) */
    float *C;                      /* scratch: three Co x Co matrices (the folded tail) */
    size_t big, bigc, bigg;        /* the sizes of X, Y, T; A, B (C: 3 bigc); G */
    float *Q, *W1, *W2, dcg;       /* OM_ORC: the DFT planes (big), the per-frequency matrix and its partner (nw each); orc's dc_gain (1) */
    size_t nw; float fw[27][27], iw[27][27];   /* OM_ORC: the DFT over the taps (orc_basis) */
    double *part;
    pool P;
};
static size_t seg_len(const opt_seg *s) { return s->matrix ? (size_t)s->co * s->k : s->n; }
static int adam_seg(const opt *o, int s) { return !o->kind || !o->seg[s].matrix; }

opt *opt_open(int kind, const opt_seg *seg, int nseg, size_t n, uint64_t seed)
{
    (void)seed;   /* (nothing in the optimiser is random) */
    opt *o = calloc(1, sizeof *o);
    o->kind = kind; o->nseg = nseg; o->n = n; o->lr = 1e-3;
    o->seg = malloc(nseg * sizeof *seg); memcpy(o->seg, seg, nseg * sizeof *seg);
    o->voff = malloc(nseg * sizeof(size_t)); o->roff = malloc(nseg * sizeof(size_t));
    size_t big = 0, bigc = 0, bigg = 1, npc = 0;
    for (int s = 0; s < nseg; s++) {
        const opt_seg *g = &seg[s]; const size_t len = seg_len(g);
        if (g->matrix && kind && (g->co > g->k || g->co % 16 || g->k % 16)) { fprintf(stderr, "opt: matrix %d is %d x %d (need co <= k, both multiples of 16)\n", s, g->co, g->k); exit(2); }
        if (g->off + len > n) { fprintf(stderr, "opt: segment %d beyond n\n", s); exit(2); }
        o->voff[s] = o->nv; o->roff[s] = o->nr;
        if (adam_seg(o, s)) o->nv += len;
        else { o->nr += g->co; if (len > big) big = len; if ((size_t)g->co * g->co > bigc) bigc = (size_t)g->co * g->co;
               const size_t gs = (size_t)(g->k + GKS - 1) / GKS * g->co * g->co; if (g->k > GKS && gs > bigg) bigg = gs; }
        npc += (len + CH - 1) / CH;
    }
    o->pc = malloc(npc * sizeof *o->pc); o->gv = calloc(nseg, sizeof(double)); o->pg = malloc(npc * sizeof(double));
    for (int s = 0; s < nseg; s++)
        for (size_t a = 0, len = seg_len(&seg[s]); a < len; a += CH) o->pc[o->npc++] = (piece){s, seg[s].off + a, seg[s].off + (a + CH < len ? a + CH : len)};
    o->m = calloc(n, 4); o->v = calloc(o->nv, 4); o->row = calloc(o->nr, 4); o->u = calloc(n, 4);
    o->X = malloc(big * 4); o->Y = malloc(big * 4); o->T = malloc(big * 4); o->A = malloc(bigc * 4); o->B = malloc(bigc * 4); o->G = malloc(bigg * 4); o->C = malloc(3 * bigc * 4);
    o->big = big; o->bigc = bigc; o->bigg = bigg; o->dcg = 1.f;
    if (kind == 2) {
        o->np = (n + PS - 1) / PS; o->ppc = (int)((o->np + CH - 1) / CH);
        o->x0 = calloc(n, 4); o->pr = calloc(4 * o->np, 4); o->ps = malloc(2 * o->np * 4);
    }
    size_t np = npc > 6 * (size_t)o->ppc ? npc : 6 * (size_t)o->ppc;
    for (int s = 0; s < nseg; s++) if (seg[s].matrix && (size_t)seg[s].co > np) np = seg[s].co;
    o->part = malloc(np * sizeof(double));   /* partial sums: per piece, 6 per probe chunk, or per matrix row */
    pool *P = &o->P; const long nc = ultra_threads();
    P->nth = opt_threads > 0 ? (opt_threads > 256 ? 256 : opt_threads) : nc < 1 ? 1 : nc > 256 ? 256 : (int)nc;
    pthread_mutex_init(&P->mu, nullptr); pthread_cond_init(&P->go, nullptr); pthread_cond_init(&P->done, nullptr);
    for (int i = 1; i < P->nth; i++) ultra_spawn(&P->th[i], pool_main, P, "opt");
    return o;
}
void opt_lr(opt *o, double lr) { o->lr = lr; }
static void orc_alloc(opt *o);
void opt_map(opt *o, int map)
{
    if (map < OM_QUINTIC || map > OM_ORC) { fprintf(stderr, "opt_map: no map %d\n", map); exit(2); }
    o->map = map;
    if (map == OM_ORC && o->kind) orc_alloc(o);
}
void opt_orc_dc(opt *o, float gain) { o->dcg = gain; }
void opt_close(opt *o)
{
    if (!o) return;
    pool *P = &o->P;
    pthread_mutex_lock(&P->mu); P->stop = 1; pthread_cond_broadcast(&P->go); pthread_mutex_unlock(&P->mu);
    for (int i = 1; i < P->nth; i++) pthread_join(P->th[i], nullptr);
    pthread_mutex_destroy(&P->mu); pthread_cond_destroy(&P->go); pthread_cond_destroy(&P->done);
    free(o->gv); free(o->pg); free(o->seg); free(o->pc); free(o->voff); free(o->roff); free(o->m); free(o->v); free(o->row); free(o->x0); free(o->pr);
    free(o->u); free(o->X); free(o->Y); free(o->T); free(o->A); free(o->B); free(o->G); free(o->C); free(o->Q); free(o->W1); free(o->W2); free(o->ps); free(o->part); free(o);
}

typedef struct { opt *o; float *p; const float *g; float *ema; float c1, c2, f, be; } sctx;
static void pc_finite(void *c_, int i)
{
    const sctx *c = c_; const piece q = c->o->pc[i];
    const int ok = fp_all_finite(c->g + q.a, q.b - q.a);
    c->o->part[i] = ok;
}
static void pc_grad(void *c_, int i)   /* Adam's u, or the matrix's Nesterov momentum into u (part: its |.|^2) */
{
    const sctx *c = c_; opt *o = c->o; const piece q = o->pc[i]; const opt_seg *s = &o->seg[q.s]; const float *g = c->g; float *m = o->m, *u = o->u;
    if (!adam_seg(o, q.s)) {
        double ss = 0, gg = 0;
        for (size_t j = q.a; j < q.b; j++) { const float mj = MOM * m[j] + g[j]; m[j] = mj; const float x = g[j] + MOM * mj; u[j] = x; ss += (double)x * x; gg += (double)g[j] * g[j]; }
        o->part[i] = ss; o->pg[i] = gg;
        return;
    }
    float *v = o->v + o->voff[q.s] + (q.a - s->off);
    for (size_t j = q.a; j < q.b; j++) {
        const float mj = B1 * m[j] + (1.f - B1) * g[j], vj = B2 * v[j - q.a] + (1.f - B2) * g[j] * g[j];
        m[j] = mj; v[j - q.a] = vj; u[j] = mj * c->c1 / (sqrtf(vj * c->c2) + EPS);
    }
}
static void pc_sq(void *c_, int i) { const sctx *c = c_; const piece q = c->o->pc[i]; double ss = 0; for (size_t j = q.a; j < q.b; j++) ss += (double)c->o->u[j] * c->o->u[j]; c->o->part[i] = ss; }
static void pc_apply(void *c_, int i)
{
    const sctx *c = c_; opt *o = c->o; const piece q = o->pc[i]; float *p = c->p, *ema = c->ema; const float f = c->f, be = c->be; double dd = 0;
    for (size_t j = q.a; j < q.b; j++) { const float x = p[j] - f * o->u[j]; p[j] = x; ema[j] = be * ema[j] + (1.f - be) * x; }
    if (o->x0) { for (size_t j = q.a; j < q.b; j++) { const double d = (double)p[j] - o->x0[j]; dd += d * d; } o->part[i] = dd; }
}
typedef struct { opt *o; int co, k; float sc; const float *h; float *dst; const float *w; } mctx;
static void m_scale(void *c_, int r)   /* dst row r = h[r] (or sc) x X row r */
{
    const mctx *c = c_; const float f = c->h ? c->h[r] : c->sc; const float *x = (c->h ? c->o->X : c->dst) + (size_t)r * c->k; float *y = (c->h ? c->dst : c->o->X) + (size_t)r * c->k;
    for (int j = 0; j < c->k; j++) y[j] = f * x[j];
}
static void m_rowsd(void *c_, int r)   /* part[r] = the population standard deviation of weight row r */
{
    const mctx *c = c_; const float *w = c->w + (size_t)r * c->k; double m = 0, v = 0;
    for (int j = 0; j < c->k; j++) m += (double)w[j];
    m /= c->k;
    for (int j = 0; j < c->k; j++) v += ((double)w[j] - m) * ((double)w[j] - m);
    c->o->part[r] = sqrt(v / c->k);
}
static void m_rowpow(void *c_, int r) { const mctx *c = c_; const float *x = c->o->X + (size_t)r * c->k; double a = 0; for (int j = 0; j < c->k; j++) a += (double)x[j] * x[j]; c->o->part[r] = a / c->k; }
static void gram(opt *o, int co, int k, float *out)   /* out = X X^T */
{
    tr q = {o->X, o->T, co, k, 1, nullptr}; par(&o->P, (k + 63) / 64, tr_task, &q);
    const int ns = (k + GKS - 1) / GKS;
    gemm(&o->P, (gm){co, co, k, GKS, 1, o->T, o->T, ns > 1 ? o->G : out, (size_t)co * co, 1.f, 0.f, nullptr});
    tr r = {nullptr, out, co, co, ns, o->G};
    if (ns > 1) par(&o->P, co, sym_sum, &r);
    par(&o->P, co, sym_mirror, &r);
}
static void mirror(opt *o, int co, float *m) { tr q = {nullptr, m, co, co, 1, nullptr}; par(&o->P, co, sym_mirror, &q); }
/* out = c G G + b G + a I (symmetric: a polynomial in G) */
static void ns_poly(opt *o, int co, const float *G, const float *k3, float *out)
{
    gemm(&o->P, (gm){co, co, co, co, 1, G, G, out, 0, k3[2], k3[1], G});
    mirror(o, co, out);
    for (int i = 0; i < co; i++) out[(size_t)i * co + i] += k3[0];
}
/* out = L R for L, R polynomials in one symmetric matrix (they commute: the product is symmetric) */
static void sym_mul(opt *o, int co, const float *L, const float *R, float *out)
{
    gemm(&o->P, (gm){co, co, co, co, 1, L, R, out, 0, 1.f, 0.f, nullptr});
    mirror(o, co, out);
}
/* five iterations of the polar map (opt_k.h NSK[ns_coef(map)]) on o->X (co x k, co <= k, already divided by its start norm),
   the last three folded onto the Gram when fold (ns_fold, opt_k.h, in the optimiser) */
static void ns5(opt *o, int co, int k, int map, int fold)
{
    const float (*K)[3] = NSK[ns_coef(map)];
    const int direct = fold ? 2 : 5;
    for (int it = 0; it < direct; it++) {
        gram(o, co, k, o->A);                                                                    /* A = X X^T */
        gemm(&o->P, (gm){co, co, co, co, 1, o->A, o->A, o->B, 0, K[it][2], K[it][1], o->A});    /* B = c A A + b A */
        mirror(o, co, o->B);
        gemm(&o->P, (gm){co, k, co, co, 0, o->B, o->X, o->Y, 0, 1.f, K[it][0], o->X});          /* Y = B X + a X */
        float *t = o->X; o->X = o->Y; o->Y = t;
    }
    if (!fold) return;
    const size_t c2 = (size_t)co * co; float *G = o->A, *F = o->B, *Pr = o->C, *T1 = o->C + c2, *T2 = o->C + 2 * c2;
    gram(o, co, k, G);                                     /* G_2 */
    ns_poly(o, co, G, K[2], Pr);                           /* the product so far: F_2 */
    for (int it = 3; it < 5; it++) {
        const float *Fp = it == 3 ? Pr : F;                /* F_{it-1} */
        sym_mul(o, co, Fp, G, T1); sym_mul(o, co, T1, Fp, T2);   /* G_it = F G F */
        float *t = G; G = T2; T2 = t;
        ns_poly(o, co, G, K[it], F);                       /* F_it */
        sym_mul(o, co, F, Pr, T1);                         /* product = F_it x product */
        t = Pr; Pr = T1; T1 = t;
    }
    gemm(&o->P, (gm){co, k, co, co, 0, Pr, o->X, o->Y, 0, 1.f, 0.f, nullptr});              /* X_5 = product X_2 */
    float *t = o->X; o->X = o->Y; o->Y = t;
}
/* ---- orc's Fourier map (OM_ORC), after github.com/giorgioangel/orc (MIT): _optimizer.py _raw_direction and _polar, _fourier.py
   phase_weights, _optimizer.py _match_dc_gain. The momentum W[co][ci][27] of a 3x3x3 conv (NETSPEC 2: tap t = (kz 3 + ky) 3 + kx)
   goes to its orthonormal DFT over the 27 taps: the zero frequency (a real co x ci matrix) and one representative of each of the 13
   conjugate pairs (a complex co x ci matrix A + iB; 3 is odd: no other real frequency). Each frequency's matrix gets Polar Express
   (opt_k.h NSK[1], after division by 1.01 times its own Frobenius norm): the zero frequency as it is; a representative as one complex
   matrix when min(co, ci) < ORC_CUT, else A and B each on its own, recombined as w_A P(A) + i w_B P(B), w = max(<X, P(X)>, 0) scaled to
   w_A^2 + w_B^2 = 1 (each part's alignment with the momentum). Back through the inverse DFT (the partner is the conjugate). Then orc's
   dc_gain g (o->dcg; orc's default 1 does nothing): the zero-frequency part of every (co, ci) kernel times g, the rest times the s
   that keeps |D|_F, when that exists. orc weighs the energy by the taps' zero-padding use counts; ultra trains on windows of 64^3 and
   more, where the counts are within 5% of uniform, so the energy here is |.|_F^2. Not ported: orc's physical RMS target and its
   transposed / grouped layouts (none in NETSPEC); NorMuon's row scaling, sigma, q and the relative step follow as for the other maps.
   A matrix whose k is not 27 ci with ci a multiple of 16 (none of the 44 convs) takes Polar Express on the whole matrix. */
static void orc_alloc(opt *o)
{
    size_t nw = 0, nc = o->bigc, nt = o->big;
    for (int s = 0; s < o->nseg; s++) {
        const opt_seg *g = &o->seg[s];
        if (adam_seg(o, s) || !orc_ok(g->co, g->k)) continue;
        const int ci = g->k / 27, m = g->co < ci ? g->co : ci, cx = m < ORC_CUT ? 2 : 1; const size_t w = (size_t)cx * cx * g->co * ci, c = (size_t)cx * cx * m * m;
        if ((g->co > ci ? g->co : ci) * cx > GKS) { fprintf(stderr, "opt: orc: matrix %d's frequency matrices are longer than the Gram slice\n", s); exit(2); }
        if (w > nw) nw = w;
        if (c > nc) nc = c;
        if (w > nt) nt = w;
    }
    if (nc > o->bigc) { free(o->A); free(o->B); free(o->C); o->A = malloc(nc * 4); o->B = malloc(nc * 4); o->C = malloc(3 * nc * 4); o->bigc = nc; }
    if (nt > o->big) { free(o->T); o->T = malloc(nt * 4); }
    if (!o->Q) o->Q = malloc(o->big * 4);
    orc_basis(o->fw, o->iw);
    if (nw > o->nw) { free(o->W1); free(o->W2); o->W1 = malloc(nw * 4); o->W2 = malloc(nw * 4); o->nw = nw; }
}
typedef struct { const float *x; float *q; int co, ci; const float (*w)[27]; } dctx;
static void orc_fwd(void *c_, int r)   /* q[p][r][c] = sum_t w[p][t] x[r][c][t] */
{
    const dctx *d = c_;
    for (int c = 0; c < d->ci; c++) {
        const float *x = d->x + ((size_t)r * d->ci + c) * 27;
        for (int p = 0; p < 27; p++) { float a = 0; for (int t = 0; t < 27; t++) a += d->w[p][t] * x[t]; d->q[((size_t)p * d->co + r) * d->ci + c] = a; }
    }
}
static void orc_inv(void *c_, int r)   /* x[r][c][t] = sum_p w[p][t] q[p][r][c] */
{
    const dctx *d = c_; float *x = (float *)d->x;
    for (int c = 0; c < d->ci; c++) {
        float y[27] = {0};
        for (int p = 0; p < 27; p++) { const float v = d->q[((size_t)p * d->co + r) * d->ci + c]; for (int t = 0; t < 27; t++) y[t] += d->w[p][t] * v; }
        memcpy(x + ((size_t)r * d->ci + c) * 27, y, sizeof y);
    }
}
static double dot(const float *a, const float *b, size_t n) { double s = 0; for (size_t i = 0; i < n; i++) s += (double)a[i] * b[i]; return s; }
/* Polar Express (5 stages) of the co x ci matrix re (+ i im when im): into ore (and oim); returns <re, P(re)> for the real case.
   The matrix goes wide (ci x co when co > ci) and, complex, into its real form [[A, -B], [B, A]] (whose polar factor is that of A + iB
   in the same form), normalised by 1.01 |A + iB|_F as orc normalises the complex matrix */
static double orc_pe(opt *o, int co, int ci, const float *re, const float *im, float *ore, float *oim)
{
    const int tr = co > ci, m = tr ? ci : co, n = tr ? co : ci, cx = im ? 2 : 1, M = cx * m, N = cx * n;
    float *X0 = o->X, *Y0 = o->Y, *W = o->W1;
    const double ss = dot(re, re, (size_t)co * ci) + (im ? dot(im, im, (size_t)co * ci) : 0);
    const float sc = (float)(1.0 / (NSN[1] * sqrt(ss) + 1e-7));
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            const size_t src = tr ? (size_t)j * ci + i : (size_t)i * ci + j; const float a = sc * re[src];
            W[(size_t)i * N + j] = a;
            if (im) { const float b = sc * im[src]; W[(size_t)i * N + n + j] = -b; W[(size_t)(m + i) * N + j] = b; W[(size_t)(m + i) * N + n + j] = a; }
        }
    o->X = o->W1; o->Y = o->W2;
    ns5(o, M, N, OM_PE, ns_fold(M, N));
    const float *Z = o->X;
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            const size_t dst = tr ? (size_t)j * ci + i : (size_t)i * ci + j;
            ore[dst] = Z[(size_t)i * N + j];
            if (im) oim[dst] = Z[(size_t)(m + i) * N + j];
        }
    o->X = X0; o->Y = Y0;
    return im ? 0 : dot(re, ore, (size_t)co * ci);
}
/* o->X (co x k, k = 27 ci) -> orc's direction in o->X */
static void orc_dir(opt *o, int co, int k)
{
    const int ci = k / 27; const size_t mc = (size_t)co * ci;
    dctx d = {o->X, o->Q, co, ci, (const float (*)[27])o->fw};
    par(&o->P, co, orc_fwd, &d);
    float *P = o->Q, *tmp = o->Y;   /* tmp: one mapped plane (Y is free until the next ns5, which orc_pe points elsewhere) */
    orc_pe(o, co, ci, P, nullptr, tmp, nullptr);
    memcpy(P, tmp, mc * 4);
    const int cplx = (co < ci ? co : ci) < ORC_CUT;
    for (int j = 1; j <= 13; j++) {
        float *A = P + j * mc, *B = P + (13 + j) * mc;
        if (cplx) { orc_pe(o, co, ci, A, B, tmp, tmp + mc); memcpy(A, tmp, mc * 4); memcpy(B, tmp + mc, mc * 4); continue; }
        const double ca = orc_pe(o, co, ci, A, nullptr, tmp, nullptr), qa = ca > 0 ? ca : 0; memcpy(A, tmp, mc * 4);
        const double cb = orc_pe(o, co, ci, B, nullptr, tmp, nullptr), qb = cb > 0 ? cb : 0; memcpy(B, tmp, mc * 4);
        const double sw = sqrt(qa * qa + qb * qb), wa = qa / (sw > 1e-30 ? sw : 1e-30), wb = qb / (sw > 1e-30 ? sw : 1e-30);
        for (size_t i = 0; i < mc; i++) { A[i] *= (float)wa; B[i] *= (float)wb; }
    }
    d.w = (const float (*)[27])o->iw;
    par(&o->P, co, orc_inv, &d);
    if (o->dcg != 1.f) {   /* orc's dc_gain at fixed |D|_F: D = g dc + s ac */
        const double e = dot(o->X, o->X, (size_t)co * k), edc = dot(P, P, mc), eac = e - edc, s2 = eac > 0 ? (e - (double)o->dcg * o->dcg * edc) / eac : -1;
        if (s2 >= 0) {
            const float g = o->dcg, sa = (float)sqrt(s2);
            for (size_t i = 0; i < mc; i++) {
                float *x = o->X + i * 27, mu = 0; for (int t = 0; t < 27; t++) mu += x[t];
                mu /= 27; for (int t = 0; t < 27; t++) x[t] = g * mu + sa * (x[t] - mu);
            }
        }
    }
}
/* matrix s: its Nesterov momentum in u -> q x NorMuon's direction x the rows' sigma in u */
static void normuon(opt *o, int s, const double *ss, const float *p, double q)
{
    const opt_seg *g = &o->seg[s]; const int co = g->co, k = g->k; float *u = o->u + g->off, *E = o->row + o->roff[s];
    mctx c = {o, co, k, (float)(1.0 / (NSN[ns_coef(o->map)] * sqrt(*ss) + 1e-7)), nullptr, u};
    par(&o->P, co, m_scale, &c);
    if (o->map == OM_ORC && orc_ok(co, k)) orc_dir(o, co, k);
    else ns5(o, co, k, o->map, ns_fold(co, k));
    par(&o->P, co, m_rowpow, &c);
    float *h = o->A; double post = 0; int live = 0;
    for (int r = 0; r < co; r++) {
        const float pw = (float)o->part[r]; E[r] += (1.f - NMB) * (pw - E[r]);
        h[r] = 1.f / sqrtf(fmaxf(E[r], 1e-20f)); post += o->part[r] * k * h[r] * h[r]; live += pw > 0.f;
    }
    const double sc = post > 0 ? sqrt((double)live * k / post) : 0;
    c.w = p + g->off; par(&o->P, co, m_rowsd, &c);
    for (int r = 0; r < co; r++) h[r] = (float)(q * o->part[r] * sc * h[r]);
    c.h = h; par(&o->P, co, m_scale, &c);
}
typedef struct { opt *o; const float *p; float lam, ck; } kctx;
static void pr_sample(void *c_, int b)
{
    const kctx *c = c_; opt *o = c->o; const size_t a = (size_t)b * CH, e = a + CH < o->np ? a + CH : o->np;
    for (size_t j = a; j < e; j++) { o->ps[j] = o->u[j * PS]; o->ps[o->np + j] = c->p[j * PS]; }
    double t[6] = {0}; ad_stat(o->pr, o->np, o->ps, o->ps + o->np, a, e, o->S, c->lam, c->ck, t);
    for (int q = 0; q < 6; q++) o->part[(size_t)b * 6 + q] = t[q];
}
static double ordered(const double *x, int n, int stride) { double s = 0; for (int i = 0; i < n; i++) s += x[(size_t)i * stride]; return s; }

int opt_step(opt *o, float *p, const float *g, float *ema)
{
    sctx c = {o, p, g, ema, 0, 0, 0, 0};
    par(&o->P, o->npc, pc_finite, &c);
    for (int i = 0; i < o->npc; i++) if (o->part[i] == 0) return 0;
    const int64_t t = o->t + 1;
    c.c1 = (float)(1.0 / (1.0 - pow(B1, (double)t))); c.c2 = (float)(1.0 / (1.0 - pow(B2, (double)t)));
    c.be = ema_rate(t);
    par(&o->P, o->npc, pc_grad, &c);
    if (o->kind) {
        double *ss = malloc(2 * o->nseg * sizeof(double)), *gg = ss + o->nseg;
        for (int s = 0; s < 2 * o->nseg; s++) ss[s] = 0;
        for (int i = 0; i < o->npc; i++) if (!adam_seg(o, o->pc[i].s)) { ss[o->pc[i].s] += o->part[i]; gg[o->pc[i].s] += o->pg[i]; }
        const double c2 = 1.0 / (1.0 - pow(B2, (double)t));
        for (int s = 0; s < o->nseg; s++) if (!adam_seg(o, s)) {
            o->gv[s] = (double)B2 * o->gv[s] + (1.0 - (double)B2) * gg[s];
            const double vh = o->gv[s] * c2;
            normuon(o, s, &ss[s], p, vh > 0 ? fmin(1.0, (1.0 - (double)MOM) * sqrt(ss[s] / vh)) : 0.0);
        }
        free(ss);
    }
    c.f = (float)o->lr;
    if (o->kind == 2) {
        if (o->t == 0) memcpy(o->x0, p, o->n * 4);
        par(&o->P, o->npc, pc_sq, &c);
        const double v2 = ordered(o->part, o->npc, 1);
        kctx k = {o, p, (float)ad_lam(MOM), (float)ad_ckeep(COOLCFG)};
        par(&o->P, o->ppc, pr_sample, &k);
        double st[6]; for (int q = 0; q < 6; q++) st[q] = ordered(o->part + q, o->ppc, 6);
        c.f = (float)ad_f(o->S, st, v2, o->lr);
    }
    par(&o->P, o->npc, pc_apply, &c);
    if (o->kind == 2) o->S[DIST] = sqrt(ordered(o->part, o->npc, 1));
    o->t = t;
    return 1;
}

/* state: doubles [kind, n, t, lr, S, gv (nseg)], then floats m (n), v (nv), row (nr), and for kind 2 x0 (n), probe (4 np) */
enum { HD = 4 + NST };
size_t opt_state(const opt *o, void *buf)
{
    const size_t nf = o->n + o->nv + o->nr + (o->kind == 2 ? o->n + 4 * o->np : 0), sz = (HD + (size_t)o->nseg) * sizeof(double) + nf * 4;
    if (!buf) return sz;
    double h[HD] = {o->kind, (double)o->n, (double)o->t, o->lr};
    memcpy(h + 4, o->S, sizeof o->S);
    char *b = buf; memcpy(b, h, sizeof h); b += sizeof h;
    memcpy(b, o->gv, o->nseg * sizeof(double)); b += o->nseg * sizeof(double);
    memcpy(b, o->m, o->n * 4); b += o->n * 4; memcpy(b, o->v, o->nv * 4); b += o->nv * 4; memcpy(b, o->row, o->nr * 4); b += o->nr * 4;
    if (o->kind == 2) { memcpy(b, o->x0, o->n * 4); b += o->n * 4; memcpy(b, o->pr, 16 * o->np); }
    return sz;
}
void opt_restore(opt *o, const void *buf, size_t n)
{
    double h[HD]; const char *b = buf;
    if (n >= sizeof h) memcpy(h, b, sizeof h);
    if (n != opt_state(o, nullptr) || h[0] != o->kind || h[1] != (double)o->n) { fprintf(stderr, "opt_restore: state of another optimiser or layout\n"); exit(2); }
    o->t = (int64_t)h[2]; o->lr = h[3]; memcpy(o->S, h + 4, sizeof o->S); b += sizeof h;
    memcpy(o->gv, b, o->nseg * sizeof(double)); b += o->nseg * sizeof(double);
    memcpy(o->m, b, o->n * 4); b += o->n * 4; memcpy(o->v, b, o->nv * 4); b += o->nv * 4; memcpy(o->row, b, o->nr * 4); b += o->nr * 4;
    if (o->kind == 2) { memcpy(o->x0, b, o->n * 4); b += o->n * 4; memcpy(o->pr, b, 16 * o->np); }
}

/* ---- tests ---- */
static uint64_t trs = 88172645463325252ull;
static double urand(void) { trs ^= trs << 13; trs ^= trs >> 7; trs ^= trs << 17; return (trs >> 11) * (1.0 / 9007199254740992.0); }
static double grand(void) { const double u = urand(), v = urand(); return sqrt(-2.0 * log(u + 1e-300)) * cos(6.283185307179586 * v); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static void fill(float *x, size_t n, double sd) { for (size_t i = 0; i < n; i++) x[i] = (float)(sd * grand()); }
#define CHECK(c, ...) do { if (!(c)) { printf("  FAIL: " __VA_ARGS__); printf("\n"); bad++; } } while (0)

/* AdamW against the closed form: m_t = (1 - b1) sum_s b1^(t-s) g_s, v_t likewise, p -= lr mhat / (sqrt(vhat) + eps); ema; a NaN skips */
static int test_opt_adamw(void)
{
    int bad = 0; enum { N = 5, T = 4 };
    const float gs[T][N] = {{1, -2, 0.5f, 3e-3f, -7}, {-1, -2, 0.25f, 3e-3f, 7}, {2, -2, 0, 3e-3f, -7}, {0.5f, -2, -4, 3e-3f, 7}};
    const opt_seg seg = {0, 0, 0, 0, N};
    opt *o = opt_open(0, &seg, 1, N, 1), *r = opt_open(0, &seg, 1, N, 1);
    opt_lr(o, 0.1); opt_lr(r, 0.1);
    float p[N] = {0, 1, -1, 0.5f, 2}, e[N], pr[N], er[N]; memcpy(e, p, sizeof p); memcpy(pr, p, sizeof p); memcpy(er, p, sizeof p);
    double P[N], E[N], S[N] = {}, worst = 0, worste = 0; for (int i = 0; i < N; i++) P[i] = E[i] = p[i];
    for (int t = 1; t <= T; t++) {
        if (t == 2) {   /* a NaN step in o only: nothing may change */
            float gn[N]; memcpy(gn, gs[t - 1], sizeof gn); gn[3] = NAN; float p0[N], e0[N]; memcpy(p0, p, sizeof p); memcpy(e0, e, sizeof e);
            opt_step(o, p, gn, e);
            CHECK(!memcmp(p0, p, sizeof p) && !memcmp(e0, e, sizeof e), "a non-finite gradient changed p or ema");
        }
        opt_step(o, p, gs[t - 1], e); opt_step(r, pr, gs[t - 1], er);
        for (int i = 0; i < N; i++) {
            double m = 0, v = 0;
            for (int s = 1; s <= t; s++) { m += 0.1 * pow(0.9, t - s) * gs[s - 1][i]; v += 0.01 * pow(0.99, t - s) * gs[s - 1][i] * gs[s - 1][i]; }
            P[i] -= 0.1 * (m / (1 - pow(0.9, t))) / (sqrt(v / (1 - pow(0.99, t))) + 1e-8); { const double be = fmin(0.999, 1.0 - 1.0 / t); E[i] = be * E[i] + (1 - be) * P[i]; S[i] += P[i]; }   /* the inference EMA: the mean of p_1..p_t here */
            worst = fmax(worst, fabs(p[i] - P[i])); worste = fmax(worste, fabs(e[i] - E[i]));
        }
    }
    printf("adamw: %d steps (a NaN step skipped), worst |p - closed form| %.2e, |ema - closed form| %.2e; p = %.6f %.6f %.6f %.6f %.6f\n", T, worst, worste, p[0], p[1], p[2], p[3], p[4]);
    CHECK(worst < 2e-6 && worste < 2e-6, "AdamW off the closed form");
    double wm = 0;   /* no residue of the starting weights (rev-train 5): the EMA is the mean of the T iterates */
    for (int i = 0; i < N; i++) wm = fmax(wm, fabs(e[i] - S[i] / T));
    printf("adamw: |ema - mean of the %d iterates| %.2e\n", T, wm);
    CHECK(wm < 2e-6, "the inference EMA holds the starting weights");
    CHECK(!memcmp(p, pr, sizeof p) && !memcmp(e, er, sizeof e), "the skipped step advanced a counter");
    /* a constant gradient: every step is lr g / (|g| + eps) exactly in closed form */
    float c[N], ce[N], cg[N] = {1, -2, 0.5f, 3e-3f, -7}; memset(c, 0, sizeof c); memset(ce, 0, sizeof ce); double cw = 0;
    opt *q = opt_open(0, &seg, 1, N, 1); opt_lr(q, 1e-2);
    for (int t = 1; t <= 50; t++) opt_step(q, c, cg, ce);
    for (int i = 0; i < N; i++) cw = fmax(cw, fabs(c[i] + 50 * 1e-2 * cg[i] / (fabs(cg[i]) + 1e-8)));
    printf("adamw: constant gradient, 50 steps of 1e-2: worst error %.2e\n", cw);
    CHECK(cw < 1e-5, "constant-gradient AdamW off");
    opt_close(o); opt_close(r); opt_close(q);
    return bad;
}
ULTRA_TEST(opt_adamw);

/* Newton-Schulz on random Gaussian matrices of the network's shapes: the singular values of the result (from G = O O^T: power iteration
   for the extremes, moments for the spread) */
static void eig_ext(const float *G, int n, double *lmax, double *lmin)
{
    double *x = malloc(n * sizeof(double)), *y = malloc(n * sizeof(double)), lm = 0;
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < n; i++) x[i] = 1.0 + 0.01 * (i % 7);
        double l = 0;
        for (int it = 0; it < 300; it++) {
            double nn = 0;
            for (int i = 0; i < n; i++) { double a = 0; for (int j = 0; j < n; j++) a += (double)G[(size_t)i * n + j] * x[j]; y[i] = pass ? lm * x[i] - a : a; nn += y[i] * y[i]; }
            nn = sqrt(nn); double d = 0; for (int i = 0; i < n; i++) { d += x[i] * y[i]; x[i] = y[i] / nn; }
            l = d;
        }
        if (!pass) lm = l * 1.001; else *lmin = lm - l;
        if (!pass) *lmax = l;
    }
    free(x); free(y);
}
/* the singular values of o->X (co x k) from its Gram: extremes, mean s^2 and RMS(s^2 - 1) */
static void sv_stats(opt *o, int co, int k, double r[4])
{
    gram(o, co, k, o->A);
    double lmax, lmin, tr1 = 0, tr2 = 0; eig_ext(o->A, co, &lmax, &lmin);
    for (int i = 0; i < co; i++) tr1 += o->A[(size_t)i * co + i];
    for (size_t i = 0; i < (size_t)co * co; i++) tr2 += (double)o->A[i] * o->A[i];
    r[0] = sqrt(fmax(lmin, 0)); r[1] = sqrt(lmax); r[2] = tr1 / co; r[3] = sqrt(fmax(tr2 - 2 * tr1 + co, 0) / co);
}
/* both maps (OM_QUINTIC, OM_PE), folded tail and not, on two spectra: Gaussian (singular values close together when k >> co) and
   ill-conditioned (row i scaled by 10^(-3 i / co): the singular values spread over three decades, as a gradient's do) */
static int test_opt_ns(void)
{
    int bad = 0; const int sh[][2] = {{32, 864}, {192, 5184}, {192, 34560}, {1280, 5184}};
    for (int q = 0; q < 4; q++) {
        const int co = sh[q][0], k = sh[q][1]; const size_t n = (size_t)co * k;
        const opt_seg seg = {1, co, k, 0, 0}; opt *o = opt_open(1, &seg, 1, n, 1); float *X0 = malloc(n * 4), *R = malloc(n * 4);
        for (int sp = 0; sp < 2; sp++) {
            trs = 5 + q; fill(X0, n, 1.0);
            if (sp) for (int i = 0; i < co; i++) for (int j = 0; j < k; j++) X0[(size_t)i * k + j] *= (float)pow(10.0, -3.0 * i / co);
            double ss = 0; for (size_t i = 0; i < n; i++) ss += (double)X0[i] * X0[i];
            for (int map = OM_QUINTIC; map <= OM_PE; map++)
                for (int fold = 0; fold < 2; fold++) {
                    if (fold && !ns_fold(co, k)) continue;
                    const float sc = (float)(1.0 / (NSN[ns_coef(map)] * sqrt(ss) + 1e-7));
                    double dt = 1e30;
                    for (int rep = 0; rep < 3; rep++) {   /* best of 3: the time */
                        for (size_t i = 0; i < n; i++) o->X[i] = sc * X0[i];
                        const double t0 = now(); ns5(o, co, k, map, fold); dt = fmin(dt, now() - t0);
                    }
                    double d = 0, rr = 0;
                    if (fold) { for (size_t i = 0; i < n; i++) { d += ((double)o->X[i] - R[i]) * ((double)o->X[i] - R[i]); rr += (double)R[i] * R[i]; } }
                    else memcpy(R, o->X, n * 4);
                    double r[4]; sv_stats(o, co, k, r);
                    printf("ns5 %4d x %5d %s %-7s %s: singular values in [%.3f, %.3f], mean s^2 %.3f, RMS(s^2 - 1) %.3f, %6.1f ms (best of 3)", co, k, sp ? "ill " : "gaus",
                           map == OM_PE ? "PE" : "quintic", fold ? "fold" : "full", r[0], r[1], r[2], r[3], 1e3 * dt);
                    if (fold) printf(", |fold - full| / |full| %.1e", sqrt(d / rr));
                    printf("\n");
                    if (fold) CHECK(sqrt(d / rr) < 1e-3, "the folded tail differs from the full iterations (%d x %d)", co, k);
                    if (!sp && map == OM_QUINTIC) CHECK(r[1] < 1.25 && r[0] > 0.6 && r[3] < 0.4, "Newton-Schulz %d x %d not orthogonal enough", co, k);
                    if (!sp && map == OM_PE) CHECK(r[1] < 1.14 && r[0] > 0.86, "Polar Express %d x %d outside its band [0.869, 1.131]", co, k);
                }
        }
        free(X0); free(R); opt_close(o);
    }
    return bad;
}
ULTRA_TEST(opt_ns);

/* orc's map against the flat maps, as conv operators: the frequency response H(w) = sum_t D[t] e^(-i w.t) of the direction D of
   each map, its singular values at the 27 frequencies of orc's grid (w = 2 pi f / 3) and at 63 off it (w = 2 pi f / 4, f != 0),
   in units of the RMS singular value over all 90 (the step's own scale is the NorMuon rescale's business). The flat maps make the
   grid's mean Gram (1/27) sum_w H H^H = sum_t D_t D_t^T orthogonal, orc each H(w) on the grid. Two sources: Gaussian, and a smooth
   ill-conditioned one (each kernel 1 + 0.3 noise over the taps, row r scaled by 10^(-2 r / co)), as a conv gradient (low frequencies
   strong, a spread of row sizes). Also: the DFT's round trip, orc_dir's CPU time against the flat map's, orc's dc_gain at fixed |D|_F. */
typedef struct { const float *D; int co, ci, nw; const int (*w)[4]; double *st; } fctx;
static void fr_task(void *c_, int q)   /* st[q] = tr G, tr G^2, s_min^2, s_max^2 of H(w_q) */
{
    const fctx *c = c_; const int co = c->co, ci = c->ci, tr = co > ci, m = tr ? ci : co, n = tr ? co : ci, N = c->w[q][3];
    double *hr = malloc((size_t)m * n * 8), *hi = malloc((size_t)m * n * 8), cs[27], sn[27];
    for (int t = 0; t < 27; t++) { const double th = 6.283185307179586 / N * (c->w[q][0] * (t / 9) + c->w[q][1] * (t / 3 % 3) + c->w[q][2] * (t % 3)); cs[t] = cos(th); sn[t] = -sin(th); }
    for (int r = 0; r < co; r++)
        for (int cc = 0; cc < ci; cc++) {
            const float *x = c->D + ((size_t)r * ci + cc) * 27; double a = 0, b = 0;
            for (int t = 0; t < 27; t++) { a += x[t] * cs[t]; b += x[t] * sn[t]; }
            const size_t o = tr ? (size_t)cc * n + r : (size_t)r * n + cc; hr[o] = a; hi[o] = tr ? -b : b;   /* (H^T: conj irrelevant to the singular values) */
        }
    float *E = malloc((size_t)4 * m * m * 4); double t1 = 0, t2 = 0;
    for (int i = 0; i < m; i++)
        for (int j = 0; j < m; j++) {
            double gr = 0, gi = 0; const double *ar = hr + (size_t)i * n, *ai = hi + (size_t)i * n, *br = hr + (size_t)j * n, *bi = hi + (size_t)j * n;
            for (int l = 0; l < n; l++) { gr += ar[l] * br[l] + ai[l] * bi[l]; gi += ai[l] * br[l] - ar[l] * bi[l]; }
            if (i == j) t1 += gr;
            t2 += gr * gr + gi * gi;
            E[(size_t)i * 2 * m + j] = (float)gr; E[(size_t)i * 2 * m + m + j] = (float)-gi; E[(size_t)(m + i) * 2 * m + j] = (float)gi; E[(size_t)(m + i) * 2 * m + m + j] = (float)gr;
        }
    double lmax, lmin; eig_ext(E, 2 * m, &lmax, &lmin);
    c->st[4 * q] = t1; c->st[4 * q + 1] = t2; c->st[4 * q + 2] = fmax(lmin, 0); c->st[4 * q + 3] = lmax;
    free(hr); free(hi); free(E);
}
static int test_opt_orc(void)
{
    int bad = 0; const int sh[][2] = {{32, 32}, {32, 64}, {64, 256}, {192, 192}, {192, 1280}, {1280, 192}};
    int w[90][4], nw = 0;
    for (int f = 0; f < 27; f++) { w[nw][0] = f / 9; w[nw][1] = f / 3 % 3; w[nw][2] = f % 3; w[nw++][3] = 3; }
    for (int f = 1; f < 64; f++) { w[nw][0] = f / 16; w[nw][1] = f / 4 % 4; w[nw][2] = f % 4; w[nw++][3] = 4; }
    double *st = malloc(4 * 90 * sizeof(double));
    for (int q = 0; q < 6; q++) {
        const int co = sh[q][0], ci = sh[q][1], k = 27 * ci; const size_t n = (size_t)co * k;
        const opt_seg seg = {1, co, k, 0, 0}; opt *o = opt_open(1, &seg, 1, n, 1); opt_map(o, OM_ORC);
        float *X0 = malloc(n * 4), *D = malloc(n * 4), *R = malloc(n * 4);
        if (q == 0) {   /* the DFT's round trip */
            trs = 3; fill(X0, n, 1.0); memcpy(o->X, X0, n * 4);
            dctx d = {o->X, o->Q, co, ci, (const float (*)[27])o->fw}; par(&o->P, co, orc_fwd, &d);
            d.w = (const float (*)[27])o->iw; par(&o->P, co, orc_inv, &d);
            double e = 0; for (size_t i = 0; i < n; i++) e = fmax(e, fabs((double)o->X[i] - X0[i]));
            printf("orc: DFT over the taps and back: max error %.1e\n", e);
            CHECK(e < 1e-5, "the DFT round trip is off");
        }
        for (int sp = 0; sp < 2; sp++) {
            trs = 11 + q; fill(X0, n, 1.0);
            if (sp) for (int r = 0; r < co; r++) for (int c = 0; c < ci; c++) {
                float *x = X0 + ((size_t)r * ci + c) * 27; const float g0 = (float)grand(), d = (float)pow(10.0, -2.0 * r / co);
                for (int t = 0; t < 27; t++) x[t] = d * (g0 + 0.3f * x[t]);
            }
            double ss = 0; for (size_t i = 0; i < n; i++) ss += (double)X0[i] * X0[i];
            for (int map = OM_QUINTIC; map <= OM_ORC; map++) {
                double dt = 1e30;
                for (int rep = 0; rep < 2; rep++) {
                    const float sc = (float)(1.0 / (NSN[ns_coef(map)] * sqrt(ss) + 1e-7));
                    for (size_t i = 0; i < n; i++) o->X[i] = sc * X0[i];
                    const double t0 = now();
                    if (map == OM_ORC) orc_dir(o, co, k); else ns5(o, co, k, map, ns_fold(co, k));
                    dt = fmin(dt, now() - t0);
                }
                memcpy(D, o->X, n * 4);
                fctx fc = {D, co, ci, nw, (const int (*)[4])w, st}; par(&o->P, nw, fr_task, &fc);
                const int m = co < ci ? co : ci; double tot = 0; for (int i = 0; i < nw; i++) tot += st[4 * i];
                const double s2 = tot / ((double)nw * m);   /* the mean singular value^2 over the 90 frequencies */
                double lo[2] = {1e30, 1e30}, hi[2] = {0, 0}, rms[2] = {0, 0}, elo[2] = {1e30, 1e30}, ehi[2] = {0, 0}; int cnt[2] = {0, 0};
                for (int i = 0; i < nw; i++) {
                    const int g = i >= 27, mm = m; const double t1 = st[4 * i] / s2, t2 = st[4 * i + 1] / (s2 * s2);
                    lo[g] = fmin(lo[g], st[4 * i + 2] / s2); hi[g] = fmax(hi[g], st[4 * i + 3] / s2);
                    rms[g] += (t2 - 2 * t1 + mm) / mm; cnt[g]++;
                    elo[g] = fmin(elo[g], t1 / mm); ehi[g] = fmax(ehi[g], t1 / mm);
                }
                printf("orc %4d x %4d %s %-7s: grid s in [%.3f, %.3f] RMS(s^2-1) %.3f, energy/freq [%.3f, %.3f] | off grid s in [%.3f, %.3f] RMS %.3f, energy [%.3f, %.3f] | %7.1f ms\n",
                       co, ci, sp ? "smooth" : "gauss ", map == OM_ORC ? "orc" : map == OM_PE ? "PE" : "quintic", sqrt(lo[0]), sqrt(hi[0]), sqrt(rms[0] / cnt[0]), elo[0], ehi[0],
                       sqrt(lo[1]), sqrt(hi[1]), sqrt(rms[1] / cnt[1]), elo[1], ehi[1], 1e3 * dt);
                if (map == OM_ORC && m < ORC_CUT && !sp) CHECK(sqrt(lo[0]) > 0.85 && sqrt(hi[0]) < 1.15, "orc's complex route: the grid's singular values off Polar Express's band");
                /* (only the Gaussian source: the smooth one's zero-frequency matrix is conditioned past Polar Express's design range of 1e-3) */
                if (map == OM_ORC) memcpy(R, D, n * 4);
            }
            if (q == 2 && sp == 1) {   /* dc_gain 2 and 0.5: |D|_F kept, the zero-frequency part times g */
                for (int gi = 0; gi < 2; gi++) {
                    const float g = gi ? 0.5f : 2.f; opt_orc_dc(o, g); memcpy(o->X, X0, n * 4); orc_dir(o, co, k); opt_orc_dc(o, 1.f);
                    double e0 = 0, e1 = 0, d0 = 0, d1 = 0;
                    for (size_t i = 0; i < (size_t)co * ci; i++) {
                        double m0 = 0, m1 = 0; for (int t = 0; t < 27; t++) { m0 += R[i * 27 + t]; m1 += o->X[i * 27 + t]; e0 += (double)R[i * 27 + t] * R[i * 27 + t]; e1 += (double)o->X[i * 27 + t] * o->X[i * 27 + t]; }
                        d0 += m0 * m0; d1 += m1 * m1;
                    }
                    printf("orc %d x %d dc_gain %.1f: |D|_F ratio %.6f, zero-frequency amplitude ratio %.4f\n", co, ci, g, sqrt(e1 / e0), sqrt(d1 / d0));
                    CHECK(fabs(sqrt(e1 / e0) - 1) < 1e-4 && fabs(sqrt(d1 / d0) - g) < 1e-3, "dc_gain off");
                }
            }
        }
        free(X0); free(D); free(R); opt_close(o);
    }
    free(st);
    return bad;
}
ULTRA_TEST(opt_orc);

/* a small layout of real shapes: matrices, a head-like matrix with rows >= 3 zero, one Adam run */
enum { NSM = 6 };
static size_t small_layout(opt_seg *s)
{
    const int sh[NSM - 1][2] = {{32, 864}, {64, 1728}, {256, 1728}, {192, 5184}, {32, 864}}; size_t off = 0;
    for (int i = 0; i < NSM - 1; i++) { s[i] = (opt_seg){1, sh[i][0], sh[i][1], off, 0}; off += (size_t)sh[i][0] * sh[i][1]; }
    s[NSM - 1] = (opt_seg){0, 0, 0, off, 1000};
    return off + 1000;
}
static void small_grad(const opt_seg *s, size_t n, float *g, int step)
{
    trs = 1000 + step; fill(g, n, 1e-3);
    const opt_seg *h = &s[NSM - 2]; memset(g + h->off + 3 * (size_t)h->k, 0, (size_t)(h->co - 3) * h->k * 4);   /* the head's rows >= 3 */
}
/* every matrix's step is relative to its rows: RMS over the live rows' elements of (step / the row's sigma) = the step size x the
   matrix's signal ratio q (zero rows stay), q from a double reference of the momentum and of the EMA of |g|^2 (0.0975 on the
   first step), and no row moves by more than a few step sizes of its own norm; kind 2's first step is eta0 */
static int test_opt_normuon(void)
{
    int bad = 0; opt_seg s[NSM]; const size_t n = small_layout(s);
    float *p = malloc(n * 4), *e = malloc(n * 4), *g = malloc(n * 4), *p0 = malloc(n * 4); double *mr = malloc(n * 8);
    for (int kind = 1; kind <= 2; kind++) {
        trs = 7; fill(p, n, 0.05); memcpy(e, p, n * 4); memset(mr, 0, n * 8); double vr[NSM] = {0}, qlo = 1, qhi = 0;
        opt *o = opt_open(kind, s, NSM, n, 1); double lo = 1e30, hi = 0, zero = 0, rowhi = 0;
        for (int t = 0; t < (kind == 1 ? 3 : 1); t++) {
            small_grad(s, n, g, t); memcpy(p0, p, n * 4); opt_step(o, p, g, e);
            for (int i = 0; i < NSM - 1; i++) {
                const int live = i == NSM - 2 ? 3 : s[i].co; double ss = 0, xx = 0, gg = 0;
                for (size_t j = s[i].off; j < s[i].off + (size_t)s[i].co * s[i].k; j++) { mr[j] = 0.95 * mr[j] + g[j]; const double x = g[j] + 0.95 * mr[j]; xx += x * x; gg += (double)g[j] * g[j]; }
                vr[i] = 0.99 * vr[i] + 0.01 * gg;
                const double qr = fmin(1.0, 0.05 * sqrt(xx / (vr[i] / (1 - pow(0.99, t + 1))))); qlo = fmin(qlo, qr); qhi = fmax(qhi, qr);
                for (int q = 0; q < s[i].co; q++) {
                    const float *w0 = p0 + s[i].off + (size_t)q * s[i].k, *w1 = p + s[i].off + (size_t)q * s[i].k; double m = 0, v = 0, dd = 0;
                    for (int j = 0; j < s[i].k; j++) m += w0[j];
                    m /= s[i].k;
                    for (int j = 0; j < s[i].k; j++) { const double d = (double)w1[j] - w0[j]; v += (w0[j] - m) * (w0[j] - m); dd += d * d; if (q >= live) zero = fmax(zero, fabs(d)); }
                    if (q < live) { ss += dd / (v / s[i].k); rowhi = fmax(rowhi, sqrt(dd / v) / 1e-3 / qr); }
                }
                const double r = sqrt(ss / ((double)live * s[i].k)) / 1e-3 / qr; lo = fmin(lo, r); hi = fmax(hi, r);
            }
        }
        printf("normuon kind %d: RMS of step / (lr x q x row sigma) in [%.6f, %.6f] over %d matrices x %d steps, q in [%.4f, %.4f]; largest row step / (lr x q x row norm) %.3f; zero rows moved %.1e\n", kind, lo, hi, NSM - 1, kind == 1 ? 3 : 1, qlo, qhi, rowhi, zero);
        CHECK(lo > 0.9998 && hi < 1.0002 && zero == 0 && rowhi < 3, "NorMuon's relative step off the target");
        opt_close(o);
    }
    free(p); free(e); free(g); free(p0); free(mr);
    return bad;
}
ULTRA_TEST(opt_normuon);

/* kind 2 on the small layout: the same bits for 1, 3 and all threads; and kinds 0-2: 6 steps equal 3 steps, opt_state into a new
   optimiser, 3 steps (p, ema and the final state bit for bit) */
static void run(opt *o, int t0, int t1, float *p, float *e, const opt_seg *s, size_t n)
{
    float *g = malloc(n * 4);
    for (int t = t0; t < t1; t++) { small_grad(s, n, g, t); opt_step(o, p, g, e); }
    free(g);
}
static int test_opt_det(void)
{
    int bad = 0; opt_seg s[NSM]; const size_t n = small_layout(s); const int th[3] = {1, 3, 0};
    float *p[3], *e[3]; void *st[3]; size_t sz = 0;
    for (int k = 0; k < 3; k++) {
        p[k] = malloc(n * 4); e[k] = malloc(n * 4); trs = 7; fill(p[k], n, 0.05); memcpy(e[k], p[k], n * 4);
        opt_threads = th[k]; opt *o = opt_open(2, s, NSM, n, 1); opt_threads = 0;
        const double t0 = now(); run(o, 0, 4, p[k], e[k], s, n);
        printf("det: kind 2, %d threads (0 = all): 4 steps in %.0f ms\n", o->P.nth, 1e3 * (now() - t0));
        sz = opt_state(o, nullptr); st[k] = malloc(sz); opt_state(o, st[k]); opt_close(o);
    }
    for (int k = 1; k < 3; k++) CHECK(!memcmp(p[0], p[k], n * 4) && !memcmp(e[0], e[k], n * 4) && !memcmp(st[0], st[k], sz), "threads %d differ from 1", th[k]);
    for (int k = 0; k < 3; k++) { free(p[k]); free(e[k]); free(st[k]); }
    return bad;
}
ULTRA_TEST(opt_det);
static int test_opt_state(void)
{
    int bad = 0; opt_seg s[NSM]; const size_t n = small_layout(s);
    for (int kind = 0; kind <= 2; kind++) {
        float *pa = malloc(n * 4), *ea = malloc(n * 4), *pb = malloc(n * 4), *eb = malloc(n * 4);
        trs = 7; fill(pa, n, 0.05); memcpy(ea, pa, n * 4); memcpy(pb, pa, n * 4); memcpy(eb, pa, n * 4);
        opt *a = opt_open(kind, s, NSM, n, 1); opt_lr(a, 3e-3); run(a, 0, 6, pa, ea, s, n);
        opt *b = opt_open(kind, s, NSM, n, 1); opt_lr(b, 3e-3); run(b, 0, 3, pb, eb, s, n);
        const size_t sz = opt_state(b, nullptr); void *buf = malloc(sz); opt_state(b, buf); opt_close(b);
        opt *c = opt_open(kind, s, NSM, n, 1); opt_restore(c, buf, sz); run(c, 3, 6, pb, eb, s, n);
        void *sa = malloc(sz), *sc = malloc(sz); opt_state(a, sa); opt_state(c, sc);
        const int same = !memcmp(pa, pb, n * 4) && !memcmp(ea, eb, n * 4) && !memcmp(sa, sc, sz);
        printf("state: kind %d, %zu bytes, 6 steps vs 3 + restore + 3: %s\n", kind, sz, same ? "identical" : "DIFFER");
        CHECK(same, "kind %d: the resumed run differs", kind);
        opt_close(a); opt_close(c); free(buf); free(sa); free(sc); free(pa); free(ea); free(pb); free(eb);
    }
    return bad;
}
ULTRA_TEST(opt_state);

/* NETSPEC 2's full layout (44 convs, ~54.0M weights, biases and gains, 8 residual scales): time per step, kinds 0-2 */
static int full_layout(opt_seg *s, size_t *n)
{
    const int w[6] = {32, 64, 96, 128, 160, 192}; int ns = 0; size_t off = 0, nb = 0;
#define MAT(co_, ci_) (s[ns++] = (opt_seg){1, co_, 27 * (ci_), off, 0}, off += (size_t)(co_) * 27 * (ci_), nb += 2 * (size_t)(co_))
    MAT(32, 32); MAT(32, 32);
    for (int l = 1; l <= 5; l++) { MAT(w[l], 8 * w[l - 1]); MAT(w[l], w[l]); }
    for (int r = 0; r < 16; r++) MAT(192, 192);
    for (int l = 4; l >= 0; l--) { MAT(8 * w[l], w[l + 1]); MAT(w[l], 2 * w[l]); MAT(w[l], w[l]); }
    MAT(32, 32);
#undef MAT
    s[ns++] = (opt_seg){0, 0, 0, off, nb + 8}; *n = off + nb + 8;
    return ns;
}
static int test_opt_full(void)
{
    int bad = 0; opt_seg s[64]; size_t n; const int ns = full_layout(s, &n);
    float *p = malloc(n * 4), *e = malloc(n * 4), *g = malloc(n * 4); trs = 3;
    for (size_t i = 0; i < n; i++) { g[i] = (float)(1e-3 * (urand() - 0.5)); p[i] = (float)(0.02 * (urand() - 0.5)); }
    printf("full layout: %d segments, %d matrices, %zu parameters (%.2fM)\n", ns, ns - 1, n, n * 1e-6);
    CHECK(ns == 45 && n > 53.5e6 && n < 54.5e6, "the full layout is not NETSPEC 2's");
    for (int c = 0; c < 5; c++) {
        const int kind = c < 3 ? c : 2, map = c < 3 ? OM_QUINTIC : c == 3 ? OM_PE : OM_ORC;
        memcpy(e, p, n * 4); opt *o = opt_open(kind, s, ns, n, 1); opt_map(o, map); double dt = 1e30;
        for (int t = 0; t < 3; t++) { const double t0 = now(); opt_step(o, p, g, e); dt = fmin(dt, now() - t0); }
        printf("full layout: kind %d%s, %d threads: %.3f s per step (best of 3)\n", kind, map == OM_PE ? " Polar Express" : map == OM_ORC ? " orc" : "", o->P.nth, dt);
        opt_close(o);
    }
    free(p); free(e); free(g);
    return bad;
}
ULTRA_TEST(opt_full);

/* adaptive Muon's controllers on synthetic walks (ufsm tests/test_admctl.c, same seeds and numbers; its resume-refill and DoWG cases
   are gone with the code): online kappa on white / AR(1) / drift directions; DoG on AR(0.9) noise with the fixed kappa 19 (the
   11-14 collapse), kappa 1 and the online kappa, white noise, a drift (the cap); autocool on a noisy heavy-ball quadratic (decays only
   after convergence, ends below the uncooled floor) and on a noisy slope (never decays). The sample statistics in double, as there. */
enum { AD = 2000 };
typedef struct { double e[AD], tp[AD], ts[AD], tc[AD]; } adprobe;
static void ad_stat_ref(adprobe *p, const double *S, const double *v, const double *th, double lam, double ck, int cool, double t[6])
{
    memset(t, 0, 6 * sizeof(double)); const int tv = cool && S[TV] != 0.0, ws = cool && S[WS] != 0.0;
    for (int j = 0; j < AD; j++) {
        t[0] += v[j] * p->e[j]; t[1] += v[j] * v[j]; p->e[j] = lam * p->e[j] + v[j];
        if (cool) {
            if (tv) { const double dd = p->tp[j] - th[j]; t[2] += (p->tp[j] - p->tc[j]) * dd; t[3] += dd * dd; p->tc[j] += ck * (th[j] - p->tc[j]); t[5] += (th[j] - p->tc[j]) * (th[j] - p->tc[j]); }
            else p->tc[j] = th[j];
            p->tp[j] = th[j];
            if (ws) p->ts[j] = th[j]; else { const double w = th[j] - p->ts[j]; t[4] += w * w; }
        }
    }
}
static double kappa_run(double b, double beta, int steps, double *S, adprobe *p)   /* AR(1) unit-variance directions, or a drift (b < 0) */
{
    static double v[AD]; double t[6];
    for (int j = 0; j < AD; j++) v[j] = b < 0 ? 1.0 : grand();
    for (int it = 0; it < steps; it++) {
        if (b >= 0) for (int j = 0; j < AD; j++) v[j] = b * v[j] + sqrt(1 - b * b) * grand();
        ad_stat_ref(p, S, v, v, ad_lam(beta), 0, 0, t); ad_kap(S, t[0], t[1], beta, KAPB);
    }
    return ad_kappa(S);
}
static double dog_run(double b, double kfix, int steps, double *first)   /* returns eta / eta0 at the end */
{
    static double v[AD], x[AD]; static adprobe p; double S[NST], t[6]; const double beta = 0.9, eta0 = 0.01;
    memset(S, 0, sizeof S); memset(&p, 0, sizeof p); memset(x, 0, sizeof x);
    for (int j = 0; j < AD; j++) v[j] = b < 0 ? 1.0 / sqrt(AD) : grand() / sqrt(AD);
    for (int it = 0; it < steps; it++) {
        if (b >= 0) for (int j = 0; j < AD; j++) v[j] = b * v[j] + sqrt(1 - b * b) * grand() / sqrt(AD);
        double v2 = 0; for (int j = 0; j < AD; j++) v2 += v[j] * v[j];
        ad_stat_ref(&p, S, v, v, ad_lam(beta), 0, 0, t); ad_kap(S, t[0], t[1], beta, KAPB);
        const double eta = ad_dog(S, kfix > 0 ? kfix : ad_kappa(S), 1.0, v2, eta0, 100 * eta0);
        if (it == 0) *first = eta / eta0;
        double d2 = 0; for (int j = 0; j < AD; j++) { x[j] -= eta * v[j]; d2 += x[j] * x[j]; }
        S[DIST] = sqrt(d2);
    }
    return S[ETA] / eta0;
}
typedef struct { double loss_end; int first_dec, ndec; double loss_at_dec, f; } cool_res;
static cool_res cool_run(int cool, double slope, int steps, double floor_ref)   /* heavy ball on 1/2 sum h (theta - theta*)^2 + slope theta, noise 1 */
{
    static double th[AD], ts[AD], h[AD], m[AD]; static adprobe p; double S[NST], t[6];
    const double beta = 0.9, lr = 0.05, sigma = 1.0; const coolcfg cfg = COOLCFG;
    trs = 1234567ull; memset(S, 0, sizeof S); memset(&p, 0, sizeof p); memset(m, 0, sizeof m);
    for (int j = 0; j < AD; j++) { h[j] = slope != 0.0 ? 0.0 : 0.002 * pow(100.0, urand()); ts[j] = 3.0 * grand(); th[j] = ts[j] + 30.0 * grand(); }
    cool_res r = {0, -1, 0, 0, 1}; double acc = 0; int nacc = 0;
    for (int it = 0; it < steps; it++) {
        double loss = 0;
        for (int j = 0; j < AD; j++) { const double d = th[j] - ts[j]; loss += 0.5 * h[j] * d * d; const double g = h[j] * d + slope + sigma * grand(); m[j] = beta * m[j] + g; }
        loss /= AD;
        if (cool) {
            ad_stat_ref(&p, S, m, th, ad_lam(beta), ad_ckeep(cfg), 1, t); ad_kap(S, t[0], t[1], beta, KAPB);
            const double nd = S[NDEC]; ad_cool(S, t[2], t[3], t[5], t[4], cfg);
            if (S[NDEC] > nd && r.first_dec < 0) { r.first_dec = it; r.loss_at_dec = loss / floor_ref; }
        }
        const double f = cool ? ad_cool_f(S) : 1.0;
        for (int j = 0; j < AD; j++) th[j] -= lr * f * m[j];
        if (it >= steps - 500) { acc += loss; nacc++; }
    }
    r.loss_end = acc / nacc; r.ndec = (int)S[NDEC]; r.f = cool ? ad_cool_f(S) : 1.0;
    return r;
}
static int test_opt_admctl(void)
{
    int bad = 0; static adprobe p; double S[NST]; const double beta = 0.95, lam = ad_lam(beta);
    trs = 88172645463325252ull;
    memset(&p, 0, sizeof p); memset(S, 0, sizeof S); const double k0 = kappa_run(0.0, beta, 2000, S, &p);
    memset(&p, 0, sizeof p); memset(S, 0, sizeof S); const double k5 = kappa_run(0.5, beta, 2000, S, &p);
    memset(&p, 0, sizeof p); memset(S, 0, sizeof S); const double k9 = kappa_run(0.9, beta, 3000, S, &p);
    memset(&p, 0, sizeof p); memset(S, 0, sizeof S); const double kd = kappa_run(-1.0, beta, 2000, S, &p);
    kappa_run(0.9, beta, 160, S, &p); kappa_run(0.9, beta, 400, S, &p);   /* (the draws of ufsm's resume case, so the DoG numbers are ufsm's) */
    const double e5 = 1 + 2 * 0.5 / (1 - lam * 0.5), e9 = 1 + 2 * 0.9 / (1 - lam * 0.9);
    printf("kappa: white %.3f, AR 0.5 %.3f (tapered %.3f, true 3), AR 0.9 %.3f (tapered %.3f, true 19), drift %.2f (clamp %.1f)\n", k0, k5, e5, k9, e9, kd, ad_kmax(beta));
    CHECK(k0 < 1.1, "white-noise kappa %.3f", k0);
    CHECK(fabs(k5 / e5 - 1) < 0.08, "AR 0.5 kappa %.3f vs %.3f", k5, e5);
    CHECK(fabs(k9 / e9 - 1) < 0.15, "AR 0.9 kappa %.3f vs %.3f", k9, e9);
    CHECK(fabs(kd - ad_kmax(beta)) < 1e-9, "drift kappa %.3f", kd);
    double f1, f2, f3, f5, f6;
    const double fix = dog_run(0.9, 19.0, 1500, &f1), one = dog_run(0.9, 1.0, 1500, &f2), onl = dog_run(0.9, 0, 1500, &f3);
    dog_run(0.9, 0, 1500, &f5);   /* (the draws of ufsm's DoWG case) */
    const double drift = dog_run(-1, 0, 400, &f5), white = dog_run(0.0, 0, 1500, &f6);
    printf("dog eta / eta0 after 1500 AR 0.9 updates: kappa 19 %.3f, kappa 1 %.3f, online %.3f; white online %.3f; drift %.1f (cap 100)\n", fix, one, onl, white, drift);
    CHECK(fabs(f1 - 1) < 1e-12 && fabs(f2 - 1) < 1e-12 && fabs(f3 - 1) < 1e-12, "first step != eta0 (%g %g %g)", f1, f2, f3);
    CHECK(fix < 0.6, "fixed kappa 19 should shrink eta on this AR(1) walk: %.3f", fix);
    CHECK(one > onl, "kappa 1 should sit above the online kappa: %.3f vs %.3f", one, onl);
    CHECK(onl > 0.5 && onl < 3.0, "online kappa: eta %.3f x eta0 on noise", onl);
    CHECK(white > 0.5 && white < 3.0, "online kappa on white noise: eta %.3f x eta0", white);
    CHECK(drift > 50, "a straight drift should drive eta to the cap: %.1f", drift);
    const cool_res base = cool_run(0, 0.0, 8000, 1.0), c = cool_run(1, 0.0, 8000, base.loss_end), s = cool_run(1, 0.5, 8000, base.loss_end);
    printf("autocool quadratic: uncooled floor %.4f; cooled: first decay at step %d (loss %.2f x floor), %d decays, f %.4g, final loss %.4f (%.2f x floor)\n",
           base.loss_end, c.first_dec, c.loss_at_dec, c.ndec, c.f, c.loss_end, c.loss_end / base.loss_end);
    printf("autocool slope: %d decays (f %.4g)\n", s.ndec, s.f);
    CHECK(c.first_dec > 0 && c.loss_at_dec < 1.5, "decayed before convergence: step %d at %.2f x the floor", c.first_dec, c.loss_at_dec);
    CHECK(c.ndec >= 2, "only %d decays after convergence", c.ndec);
    CHECK(c.loss_end < 0.6 * base.loss_end, "cooling did not lower the loss: %.4f vs %.4f", c.loss_end, base.loss_end);
    CHECK(s.ndec == 0, "decayed on a never-ending drift: %d", s.ndec);
    return bad;
}
ULTRA_TEST(opt_admctl);

/* kind 2 end to end on one 64 x 1728 matrix and an Adam run: a constant gradient (a straight drift) drives the online kappa to its
   clamp and DoG's eta to its cap. Fresh white-noise gradients: the matrix's directions are AR(~0.95) (true kappa 39, the taper's
   estimate ~35), the Adam run's AR(0.9) (true 19). The controllers pool every parameter's step per unit step size, and a matrix
   element's is now sigma q (here 0.05 x 0.17) against the Adam run's ~0.2: this toy's 16 Adam probe samples outweigh its 1728
   matrix samples, so kappa is the Adam run's (9.0 measured; 28.3 with the fixed 0.2 scale, when the matrix dominated). In the net
   the two groups weigh about the same (matrices 2 q^2 per output row, gains and biases up to 1 each). DoG's eta still climbs, as
   ufsm's AR(0.9) case did (1.65 x eta0 after 1500 updates): a kappa below the truth has no fixed point (eta ~
   sqrt(kappa_true / kappa_est) per doubling), so on pure noise eta sits at the cap. */
static int test_opt_adm(void)
{
    int bad = 0; const opt_seg s[2] = {{1, 64, 1728, 0, 0}, {0, 0, 0, 64 * 1728, 1000}}; const size_t n = 64 * 1728 + 1000;
    float *p = malloc(n * 4), *e = malloc(n * 4), *g = malloc(n * 4);
    for (int noise = 0; noise < 2; noise++) {
        trs = 11; fill(p, n, 0.05); memcpy(e, p, n * 4); fill(g, n, 1e-3);
        opt_threads = 4; opt *o = opt_open(2, s, 2, n, 1); opt_threads = 0;
        for (int t = 0; t < 300; t++) { if (noise) for (size_t i = 0; i < n; i++) g[i] = (float)(urand() - 0.5); opt_step(o, p, g, e); }
        printf("adm %s: after 300 steps kappa %.2f (clamp %.0f), eta / eta0 %.3f (cap %.0f), cool f %g\n", noise ? "white noise" : "constant gradient", o->S[KAP], ad_kmax(MOM),
               o->S[ETA] / o->lr, DOGMAX, ad_cool_f(o->S));
        if (!noise) CHECK(o->S[KAP] > 0.95 * ad_kmax(MOM) && o->S[ETA] == DOGMAX * o->lr, "a drift should reach the kappa clamp and the eta cap");
        else CHECK(o->S[KAP] > 5 && o->S[KAP] < 0.95 * ad_kmax(MOM) && o->S[ETA] <= DOGMAX * o->lr, "kappa on noise %.2f", o->S[KAP]);
        opt_close(o);
    }
    free(p); free(e); free(g);
    return bad;
}
ULTRA_TEST(opt_adm);

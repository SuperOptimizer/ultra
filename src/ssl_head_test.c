/* Tests of the self-distillation heads (ssl_head.h). CPU reference: sslgrad (every loss against a float64 numerical gradient),
   sslsk (Sinkhorn's sums), sslq (the dense Sinkhorn queue), sslrce (the class-set row-group loss), sslrows (the head's row groups in an SSL run), sslbal (the balancer), sslrun (a small synthetic run: two views converge, the monitors stay healthy; a
   collapsed configuration is flagged), sslckpt. Device: gssl (parity with the reference), gsslrce, gsslrows (through gnet's own forward and backward), gsslfull (the spec's sizes: memory, time). */
#include "lg16.h"
#include "ssl_head_k.h"
#include "ultra.h"
#include "fp.h"
#include "ref.h"
#include "elem.h"
#include "net_gpu.h"
#include "mx.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(c, ...) do { if (!(c)) { printf("  FAIL: " __VA_ARGS__); printf("\n"); bad++; } } while (0)
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint64_t rs;
static double ur(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (double)(rs >> 11) * 0x1p-53 - 0.5; }
static double gr(void) { double a = 0; for (int i = 0; i < 12; i++) a += ur(); return a; }   /* about N(0, 1) */

static void *dnew(size_t bytes) { void *p; GPU_CK(cudaMalloc(&p, bytes)); return p; }
static void *dput(const void *h, size_t bytes) { void *p = dnew(bytes); gpu_up(p, h, bytes); return p; }
static ssl_cfg small(void)
{
    ssl_cfg c = ssl_defaults();
    c.cg = 32; c.cd = 16; c.hid = 48; c.emb = 16; c.kg = 32; c.kd = 48;
    c.max_slot = 8; c.max_tok = 8; c.max_row = 64; c.queue = 8; c.balance = 0; c.dq = 0;
    c.rel = 0;   /* the optimiser at lr: these tests check the losses, not the step rule (sslrel) */
    return c;
}
/* one synthetic step's inputs: a level-5 grid 2 x 2 x 4 with two masked cells, a level-3 grid 8 x 8 x 16, student and teacher taps,
   four student tokens (two global crops of place 0, a local crop scored against both, a global crop of another place with no
   teacher target), NR dense tokens */
enum { NR = 40, V5 = 16, V3 = 1024, NTOK = 4 };
typedef struct {
    int n5[3], C5, C3;
    float *tap5, *tap3, *ttap5, *ttap3, *g5, *g3;
    uint8_t mk5[V5];
    int box[2][6];
    ssl_tok tok[NTOK];
    int32_t cell[NR], tcell[NR], row[NR];
} scene;
static scene scene_new(const ssl_cfg *c, uint64_t seed, double amp)
{
    scene q = {.n5 = {2, 2, 4}, .C5 = c->cg, .C3 = c->cd, .box = {{0, 0, 0, 2, 2, 2}, {0, 0, 2, 2, 2, 2}}};
    rs = seed;
    q.tap5 = malloc(V5 * q.C5 * 4); q.ttap5 = malloc(V5 * q.C5 * 4); q.g5 = malloc(V5 * q.C5 * 4);
    q.tap3 = malloc(V3 * q.C3 * 4); q.ttap3 = malloc(V3 * q.C3 * 4); q.g3 = malloc(V3 * q.C3 * 4);
    for (int i = 0; i < V5 * q.C5; i++) { q.tap5[i] = (float)(amp * gr()); q.ttap5[i] = (float)(amp * gr()); }
    for (int i = 0; i < V3 * q.C3; i++) { q.tap3[i] = (float)(amp * gr()); q.ttap3[i] = (float)(amp * gr()); }
    memset(q.mk5, 0, V5);
    q.mk5[1] = q.mk5[14] = 1;
    for (int v = 0; v < V5; v++) if (q.mk5[v]) for (int k = 0; k < q.C5; k++) q.tap5[v * q.C5 + k] = q.ttap5[v * q.C5 + k] = 0;
    q.tok[0] = (ssl_tok){{0, 0, 0, 2, 2, 2}, {1, -1}, 0, 1};
    q.tok[1] = (ssl_tok){{0, 0, 2, 2, 2, 2}, {0, -1}, 0, 1};
    q.tok[2] = (ssl_tok){{1, 0, 0, 1, 1, 2}, {0, 1}, 0, 0};
    q.tok[3] = (ssl_tok){{0, 1, 2, 1, 1, 1}, {-1, -1}, 1, 1};
    for (int i = 0; i < NR; i++) {   /* distinct cells: a stride coprime with V3 */
        q.cell[i] = (int32_t)((17 + 389 * i) % V3);
        q.tcell[i] = (int32_t)((5 + 523 * i) % V3);
        q.row[i] = (i * 7 + 3) % NR;
    }
    return q;
}
static void scene_free(scene *q) { free(q->tap5); free(q->tap3); free(q->ttap5); free(q->ttap3); free(q->g5); free(q->g3); }
static void fill_queue(ssl *s, uint64_t seed, int n)
{
    rs = seed;
    for (int i = 0; i < n; i++) {
        double q = 0, v[1024];
        for (int e = 0; e < s->c.emb; e++) { v[e] = gr(); q += v[e] * v[e]; }
        for (int e = 0; e < s->c.emb; e++) s->queue[(size_t)i * s->c.emb + e] = (float)(v[e] / sqrt(q));
    }
    s->qn = n; s->qpos = n % s->c.queue;
}
/* the teacher phase and one student call on host arrays (the CPU reference): what 0 the global head, 1 the dense head */
static double step_host(ssl *s, scene *q, int what, int npair, int nkoleo)
{
    ssl_begin(s, 1000, npair, nkoleo);
    ssl_teacher_global(s, q->ttap5, q->mk5, q->n5, q->box, 2, 0);
    ssl_teacher_dense(s, q->ttap3, q->tcell, NR, 0);
    ssl_teacher_end(s);
    return what ? ssl_student_dense(s, q->tap3, V3, q->cell, q->row, NR, q->g3) : ssl_student_global(s, q->tap5, q->mk5, q->n5, q->tok, NTOK, q->g5);
}
/* central differences of f over x[idx] against the analytic gradient ana(idx); returns the worst |num - ana| / max(|num|, |ana|, floor),
   floor at least 1e-3 of the largest analytic entry of the batch (an entry far below its neighbours is judged on their scale: the
   difference quotient's own error is relative to the function's curvature, not to that entry) */
typedef struct { ssl *s; scene *q; int what, npair, nkoleo; } fctx;
static double f_step(void *c) { fctx *f = c; return step_host(f->s, f->q, f->what, f->npair, f->nkoleo); }
static double numgrad(double (*f)(void *), void *ctx, float *x, const float *ana, const size_t *idx, int n, double floor_, double *gmax)
{
    double worst = 0;
    for (int j = 0; j < n; j++) floor_ = fmax(floor_, 1e-3 * fabs((double)ana[j]));
    for (int j = 0; j < n; j++) {
        const size_t i = idx[j];
        const float x0 = x[i];
        const double h = 2e-3 * fmax(fabs((double)x0), 0.05);
        x[i] = (float)((double)x0 + h);
        const double xp = (double)x[i], lp = f(ctx);
        x[i] = (float)((double)x0 - h);
        const double xm = (double)x[i], lm = f(ctx);
        x[i] = x0;
        const double num = (lp - lm) / (xp - xm), a = (double)ana[j], e = fabs(num - a) / fmax(fmax(fabs(num), fabs(a)), floor_);
        if (e > worst) worst = e;
        *gmax = fmax(*gmax, fabs(a));
    }
    return worst;
}

static int test_sslgrad(void)
{
    int bad = 0;
    static const char *nm[3] = {"DINO", "KoLeo", "DINO + KoLeo"};
    static const char *tn[SSL_NT] = {"W1", "b1", "W2", "b2", "W3", "b3", "V"};
    enum { PER = 10, NT5 = 60, NT3 = 80 };
    for (int var = 0; var < 4; var++) {   /* 0 DINO, 1 KoLeo, 2 both (global head); 3 iBOT (dense head) */
        ssl_cfg c = small();
        if (var == 0) c.w_koleo = 0;
        ssl *s = ssl_open(&c, -1, 11 + var);
        scene q = scene_new(&c, 77 + var, 1.0);
        fill_queue(s, 5, 5);
        for (size_t i = 0; i < s->np; i++) s->t[i] = s->p[i] + (float)(0.01 * ur());   /* a teacher that is not the student */
        /* weights at init are 0.02: make every layer matter (and gelu curved) */
        rs = 99;
        for (size_t i = 0; i < s->np; i++) s->p[i] = (float)((double)s->p[i] * 8 + 0.02 * ur());
        if (var == 1) for (int i = 0; i < NTOK; i++) q.tok[i].tgt[0] = q.tok[i].tgt[1] = -1;
        const int what = var == 3, npair = var == 1 ? 0 : 4, nkoleo = var == 0 || var == 3 ? 0 : 3;
        fctx f = {s, &q, what, npair, nkoleo};
        const double loss = f_step(&f);
        float *G = malloc(s->np * 4), *gt = malloc((what ? V3 * c.cd : V5 * c.cg) * 4);
        memcpy(G, s->g, s->np * 4);
        memcpy(gt, what ? q.g3 : q.g5, (what ? V3 * c.cd : V5 * c.cg) * 4);
        size_t o[SSL_NT + 1], idx[128];
        float ana[128];
        double worst = 0, gmax = 0, wt[SSL_NT];
        ssl_lay(&c, what, o);
        rs = 1234 + var;
        for (int t = 0; t < SSL_NT; t++) {
            for (int j = 0; j < PER; j++) { idx[j] = o[t] + (size_t)((ur() + 0.5) * (double)(o[t + 1] - o[t])); ana[j] = G[idx[j]]; }
            wt[t] = numgrad(f_step, &f, s->p, ana, idx, PER, 1e-7, &gmax);
            worst = fmax(worst, wt[t]);
        }
        /* the other head's parameters get no gradient from this loss */
        ssl_lay(&c, !what, o);
        double other = 0;
        for (size_t i = o[0]; i < o[SSL_NT]; i++) other = fmax(other, fabs((double)G[i]));
        /* the tap: sampled cells (masked cells and cells outside every token must be exactly zero) */
        const int nt = what ? NT3 : NT5, C = what ? c.cd : c.cg;
        float *tap = what ? q.tap3 : q.tap5;
        for (int j = 0; j < nt; j++) {
            const size_t v = what ? (j < 60 ? (size_t)q.cell[j % NR] : (size_t)((ur() + 0.5) * V3)) : (size_t)(j % V5);
            idx[j] = v * C + (size_t)((ur() + 0.5) * C);
            ana[j] = gt[idx[j]];
        }
        double gm2 = 0;
        const double wtap = numgrad(f_step, &f, tap, ana, idx, nt, 1e-7, &gm2);
        double zero = 0;
        if (!what) for (int v = 0; v < V5; v++) if (q.mk5[v]) for (int k = 0; k < C; k++) zero = fmax(zero, fabs((double)gt[v * C + k]));
        printf("  %-12s loss %.6f: parameters %.1e (", what ? "iBOT" : nm[var], loss, worst);
        for (int t = 0; t < SSL_NT; t++) printf("%s %.0e%s", tn[t], wt[t], t < SSL_NT - 1 ? ", " : "");
        printf("; largest |g| %.1e), tap %.1e (largest |g| %.1e), other head %.1e, masked cells %.1e\n", gmax, wtap, gm2, other, zero);
        CHECK(fp_lt(worst, 2e-4) && fp_lt(wtap, 2e-4), "%s: the analytic gradient is off the numerical one", what ? "iBOT" : nm[var]);
        CHECK(gmax > 1e-6 && gm2 > 1e-6, "%s: the gradient is zero", what ? "iBOT" : nm[var]);
        CHECK(other == 0 && zero == 0, "%s: gradient where there is none", what ? "iBOT" : nm[var]);
        free(G); free(gt);
        scene_free(&q);
        ssl_close(s);
    }
    /* MGM: 16 planes of V voxels; the same gradient in place; plain descent on the logits fits the bins (it needs nothing else) */
    {
        enum { V = 96 };
        ssl_cfg c = small();
        ssl *s = ssl_open(&c, -1, 3);
        static float lg[SSL_BINS * V], g[SSL_BINS * V], g2[SSL_BINS * V];
        static uint8_t tg[V], mk[V];
        rs = 31;
        size_t nm_ = 0;
        for (int v = 0; v < V; v++) { tg[v] = v % 11 ? (uint8_t)(1 + (int)((ur() + 0.5) * 254)) : 0; mk[v] = v % 3 != 0; nm_ += mk[v] && tg[v]; }
        for (int i = 0; i < SSL_BINS * V; i++) lg[i] = (float)(2 * gr());
        const double loss = ssl_mgm(s, lg, tg, mk, V, g, nullptr);
        double worst = 0, gmax = 0, zero = 0;
        for (int i = 0; i < SSL_BINS * V; i++) {
            const int v = i % V;
            if (!(mk[v] && tg[v])) { zero = fmax(zero, fabs((double)g[i])); continue; }
            const float x0 = lg[i];
            lg[i] = x0 + 1e-2f; const double xp = (double)lg[i], lp = ssl_mgm(s, lg, tg, mk, V, g2, nullptr);
            lg[i] = x0 - 1e-2f; const double xm = (double)lg[i], lm = ssl_mgm(s, lg, tg, mk, V, g2, nullptr);
            lg[i] = x0;
            const double num = (lp - lm) / (xp - xm);
            worst = fmax(worst, fabs(num - (double)g[i]) / fmax(fmax(fabs(num), fabs((double)g[i])), 1e-7));
            gmax = fmax(gmax, fabs((double)g[i]));
        }
        memcpy(g2, lg, sizeof lg);
        ssl_mgm(s, g2, tg, mk, V, g2, nullptr);
        const int same = !memcmp(g, g2, sizeof g);
        double l1 = loss;
        for (int it = 0; it < 300; it++) {
            l1 = ssl_mgm(s, lg, tg, mk, V, g, nullptr);
            for (int i = 0; i < SSL_BINS * V; i++) lg[i] -= (float)(0.5 * (double)nm_) * g[i];
        }
        int wrong = 0;
        for (int v = 0; v < V; v++) {
            if (!(mk[v] && tg[v])) continue;
            int am = 0;
            for (int k = 0; k < SSL_BINS; k++) if (lg[k * V + v] > lg[am * V + v]) am = k;
            wrong += am != tg[v] >> 4;
        }
        printf("  %-12s loss %.6f over %zu masked voxels of %d: logits %.1e (largest |g| %.1e), elsewhere %.1e, in place %s; alone, 300 descent steps on the logits: loss %.4f, %d wrong bins\n",
               "MGM", loss, nm_, (int)V, worst, gmax, zero, same ? "identical" : "DIFFERS", l1, wrong);
        CHECK(fp_lt(worst, 2e-4) && zero == 0 && same, "MGM: gradient off");
        CHECK(fp_lt(l1, 0.02) && !wrong, "MGM alone does not fit its targets");
        ssl_close(s);
    }
    return bad;
}
ULTRA_TEST(sslgrad);

/* Sinkhorn-Knopp: every token's target sums to 1 after any number of iterations (the last half-step normalises the tokens); the
   prototypes' masses move toward N / K with every iteration and reach it after many. The teacher here is a hard case (40 tokens,
   peaked logits): upstream's 3 iterations leave the masses well short of equal, which is the algorithm, not an error */
static void sksums(const float *Q, int N, int K, double *row, double *col)
{
    *row = *col = 0;
    for (int i = 0; i < N; i++) { double a = 0; for (int k = 0; k < K; k++) a += (double)Q[(size_t)i * K + k]; *row = fmax(*row, fabs(a - 1)); }
    for (int k = 0; k < K; k++) { double a = 0; for (int i = 0; i < N; i++) a += (double)Q[(size_t)i * K + k]; *col = fmax(*col, fabs(a * K / N - 1)); }
}
static int test_sslsk(void)
{
    int bad = 0;
    const int its[4] = {0, 1, 3, 40};
    double col[4], row[4];
    for (int v = 0; v < 4; v++) {
        ssl_cfg c = small();
        c.kd = 16; c.sk_iters = its[v];
        ssl *s = ssl_open(&c, -1, 21);
        scene q = scene_new(&c, 9, 1.0);
        rs = 3;
        for (size_t i = 0; i < s->np; i++) s->t[i] = (float)((double)s->p[i] * 8);   /* a teacher with opinions */
        step_host(s, &q, 1, 0, 0);
        float *Q = malloc((size_t)NR * c.kd * 4);
        const int n = ssl_targets(s, Q);
        CHECK(n == NR, "ssl_targets returned %d rows", n);
        sksums(Q, NR, c.kd, &row[v], &col[v]);
        free(Q);
        scene_free(&q);
        ssl_close(s);
    }
    printf("  %d tokens, 16 prototypes: worst |token sum - 1| / worst |prototype mass x K / N - 1| after 0, 1, 3, 40 iterations: %.1e / %.2f, %.1e / %.3f, %.1e / %.4f, %.1e / %.1e\n",
           (int)NR, row[0], col[0], row[1], col[1], row[2], col[2], row[3], col[3]);
    for (int v = 0; v < 4; v++) CHECK(fp_lt(row[v], 1e-5), "a token's target does not sum to 1 (%d iterations: %.1e)", its[v], row[v]);
    CHECK(col[0] > col[1] && col[1] > col[2] && col[2] > col[3] && fp_lt(col[3], 1e-3), "the prototype masses are not equalised (3 iterations: %.3f, 40: %.1e)", col[2], col[3]);
    return bad;
}
ULTRA_TEST(sslsk);

/* the dense Sinkhorn queue (docs/SSL.md, changes 1). (1) Off until full and until step dq_from: the targets are bit for bit those of
   heads without a queue; on: they differ, and every token still sums to 1. (2) An exact case: a queue holding copies of the step's
   own teacher embeddings leaves Sinkhorn's targets unchanged (with every row present m times, the scaling vectors are those of
   one copy, v / m and u, and Q = m N u E v / m), whatever the iterations */
static void tstep(ssl *s, scene *q, uint64_t t, float *Q)
{
    ssl_begin(s, t, 0, 0);
    ssl_teacher_dense(s, q->ttap3, q->tcell, NR, 0);
    ssl_teacher_end(s);
    ssl_targets(s, Q);
    ssl_student_dense(s, q->tap3, V3, q->cell, q->row, NR, q->g3);
    ssl_apply(s);
}
static int test_sslq(void)
{
    int bad = 0;
    ssl_cfg c = small(), c0;
    c.kd = 16; c.dq = 80; c.dq_from = 3; c0 = c; c0.dq = 0;
    ssl *a = ssl_open(&c, -1, 21), *b = ssl_open(&c0, -1, 21);
    scene q = scene_new(&c, 9, 1.0);
    float *Qa = malloc((size_t)NR * c.kd * 4), *Qb = malloc((size_t)NR * c.kd * 4);
    int same[6], dqn[6];
    double row = 0, col;
    for (int t = 0; t < 6; t++) {
        tstep(a, &q, (uint64_t)t, Qa); tstep(b, &q, (uint64_t)t, Qb);
        same[t] = !memcmp(Qa, Qb, (size_t)NR * c.kd * 4);
        dqn[t] = a->dqn;
        if (t >= 3) { double r; sksums(Qa, NR, c.kd, &r, &col); row = fmax(row, r); }
    }
    printf("  queue of %d rows, %d rows a step, used from step 3: rows in the queue after steps 0..5: %d %d %d %d %d %d; targets equal to no queue's: %d %d %d %d %d %d; worst |token sum - 1| with the queue %.1e\n",
           c.dq, (int)NR, dqn[0], dqn[1], dqn[2], dqn[3], dqn[4], dqn[5], same[0], same[1], same[2], same[3], same[4], same[5], row);
    CHECK(same[0] && same[1] && same[2] && !same[3] && !same[4] && !same[5], "the queue is used before it is full and before dq_from, or not after");
    CHECK(dqn[0] == NR && dqn[1] == 80 && a->dqpos == (6 * NR) % 80, "the ring's count or position is off");
    CHECK(fp_lt(row, 1e-5), "a token's target does not sum to 1 with the queue (%.1e)", row);
    ssl_close(a); ssl_close(b);
    /* (2) duplicates */
    double worst = 0;
    for (int its = 1; its <= 40; its *= 40) {
        c.dq_from = 0; c.sk_iters = its; c0 = c; c0.dq = 0;
        a = ssl_open(&c, -1, 5); b = ssl_open(&c0, -1, 5);
        for (size_t i = 0; i < a->np; i++) a->t[i] = b->t[i] = (float)((double)a->p[i] * 8);
        float *x = malloc((size_t)NR * c.cd * 4), *z = malloc((size_t)NR * c.emb * 4);
        for (int i = 0; i < NR; i++) memcpy(x + (size_t)i * c.cd, q.ttap3 + (size_t)q.tcell[i] * c.cd, (size_t)c.cd * 4);
        ssl_embed(a, 1, 1, x, NR, z);
        for (int m = 0; m < 2; m++) memcpy(a->dqz + (size_t)m * NR * c.emb, z, (size_t)NR * c.emb * 4);
        a->dqn = 80; a->dqpos = 0;
        ssl_begin(a, 1, 0, 0); ssl_teacher_dense(a, q.ttap3, q.tcell, NR, 0); ssl_teacher_end(a); ssl_targets(a, Qa);
        ssl_begin(b, 1, 0, 0); ssl_teacher_dense(b, q.ttap3, q.tcell, NR, 0); ssl_teacher_end(b); ssl_targets(b, Qb);
        for (size_t i = 0; i < (size_t)NR * c.kd; i++) worst = fmax(worst, fabs((double)Qa[i] - Qb[i]));
        free(x); free(z);
        ssl_close(a); ssl_close(b);
    }
    printf("  a queue of two copies of the step's own teacher embeddings, 1 and 40 iterations: worst |target - target without queue| %.1e\n", worst);
    CHECK(fp_lt(worst, 1e-5), "the queue's Sinkhorn is not the plain one on duplicated rows (%.1e)", worst);
    free(Qa); free(Qb);
    scene_free(&q);
    return bad;
}
ULTRA_TEST(sslq);

static double rms(const float *g, size_t n) { double a = 0; for (size_t i = 0; i < n; i++) a += (double)g[i] * g[i]; return sqrt(a / (double)n); }
/* the balancer: the three losses leave at RMS 1 over their entry tensors whatever their raw size (first step, and steady); a raw
   gradient that drifts and jitters is followed */
static int test_sslbal(void)
{
    int bad = 0;
    enum { V = 96 };
    ssl_cfg c = small();
    c.balance = 1;
    ssl *s = ssl_open(&c, -1, 4);
    scene q = scene_new(&c, 13, 1.0);
    fill_queue(s, 5, 5);
    static float lg[SSL_BINS * V], g[SSL_BINS * V];
    static uint8_t tg[V], mk[V];
    rs = 8;
    for (int v = 0; v < V; v++) { tg[v] = (uint8_t)(1 + (int)((ur() + 0.5) * 254)); mk[v] = v % 2; }
    for (int i = 0; i < SSL_BINS * V; i++) lg[i] = (float)gr();
    double r[3] = {0, 0, 0}, raw[3], worst = 0;
    for (int it = 0; it < 4; it++) {
        step_host(s, &q, 0, 4, 3);
        r[0] = rms(q.g5, V5 * c.cg);
        step_host(s, &q, 1, 4, 3);
        r[1] = rms(q.g3, V3 * c.cd);
        float sc;
        ssl_mgm(s, lg, tg, mk, V, g, &sc);
        r[2] = rms(g, SSL_BINS * V) * (double)sc;
        for (int k = 0; k < 3; k++) worst = fmax(worst, fabs(r[k] - 1));
        if (!it) for (int k = 0; k < 3; k++) raw[k] = s->brms[k];
    }
    printf("  raw gradient RMS at the entry tensors: global %.2e, dense %.2e, MGM %.2e; balanced: %.6f, %.6f, %.6f (worst |rms - 1| over 4 steps %.1e)\n",
           raw[0], raw[1], raw[2], r[0], r[1], r[2], worst);
    CHECK(fp_lt(worst, 1e-4), "the balanced gradients do not have equal RMS");
    {   /* the monitor's scale per slot: raw RMS x scale is the RMS that reached the entry tensor */
        ssl_mon m;
        ssl_monitor(s, &m);
        double e = 0;
        for (int k = 0; k < 3; k++) e = fmax(e, fabs(m.rms[k] * m.scale[k] - r[k]));
        printf("  monitor: scale global %.3g, dense %.3g, MGM %.3g; |rms x scale - balanced RMS| <= %.1e; unused slot %d: scale %g\n", m.scale[0], m.scale[1], m.scale[2], e, SSL_NL - 1, m.scale[SSL_NL - 1]);
        CHECK(fp_lt(e, 1e-4) && m.scale[SSL_NL - 1] == 0, "the monitor's balancer scales are off");
    }
    /* three losses whose raw mean squares differ by 10^7, jitter by +-20 % and drift by x 3 over 600 steps */
    double lo = DBL_MAX, hi = 0;
    const double base[3] = {1e-4, 3, 2e3};
    for (int t = 0; t < 600; t++)
        for (int k = 0; k < 3; k++) {
            const double rr = base[k] * pow(3, t / 600.0) * (1 + 0.4 * ur());
            const double out = rr * (double)ssl_balance(s, 3 + k, rr * rr * 1000, 1000);
            if (t >= 100) { lo = fmin(lo, out); hi = fmax(hi, out); }
        }
    printf("  three synthetic losses, raw RMS 1e-4, 3, 2e3 (+-20 %% jitter, x 3 drift over 600 steps; the EMA's memory is 100): balanced RMS within %.3f .. %.3f\n", lo, hi);
    CHECK(lo > 0.7 && hi < 1.6, "the balancer does not follow");
    scene_free(&q);
    ssl_close(s);
    return bad;
}
ULTRA_TEST(sslbal);

/* ---- the usage entropy's surprisal variance (ssl_mon ent_g_v / ent_d_v): uniform usage 0; a usage over two prototypes with p 1/4,
   3/4 its closed form p q (log p - log q)^2; dense usage from counts set directly ---- */
static int test_sslent(void)
{
    int bad = 0;
    ssl_cfg c = small();
    ssl *s = ssl_open(&c, -1, 1);
    ssl_mon m;
    for (int k = 0; k < c.kd; k++) s->hd[k] = 3;
    s->nd = 3L * c.kd;
    ssl_monitor(s, &m);
    const double u = m.ent_d_v, uh = m.ent_d;
    memset(s->hd, 0, (size_t)c.kd * 8);
    s->hd[0] = 25; s->hd[7] = 75; s->nd = 100;
    ssl_monitor(s, &m);
    const double want = 0.25 * 0.75 * pow(log(0.25) - log(0.75), 2);
    printf("  uniform over %d prototypes: entropy %.6f (log K %.6f), surprisal variance %.1e; 1/4 : 3/4: variance %.9f (closed form %.9f)\n",
           c.kd, uh, log((double)c.kd), u, m.ent_d_v, want);
    CHECK(fp_lt(fabs(u), 1e-12) && fp_lt(fabs(m.ent_d_v - want), 1e-12) && m.k_d == c.kd && m.k_g == c.kg, "the surprisal variance is off");
    /* raw against target usage: dense teacher rows that are one embedding plus a little noise. The raw argmax is one prototype for
       nearly every row; Sinkhorn spreads the targets over the prototypes, which the target usage shows */
    {
        enum { N = 64 };
        ssl_cfg c2 = small();
        c2.max_row = N;
        ssl *t = ssl_open(&c2, -1, 5);
        float *tap = malloc((size_t)N * c2.cd * 4);
        int32_t cell[N];
        rs = 99;
        float base[64];
        for (int k = 0; k < c2.cd; k++) base[k] = (float)gr();
        for (int i = 0; i < N; i++) { cell[i] = i; for (int k = 0; k < c2.cd; k++) tap[(size_t)i * c2.cd + k] = base[k] + (float)(0.05 * gr()); }
        ssl_begin(t, 1, 0, 0);
        ssl_teacher_dense(t, tap, cell, N, 0);
        ssl_teacher_end(t);
        ssl_mon m2;
        ssl_monitor(t, &m2);
        printf("  %d near-identical dense teacher rows, %d prototypes: usage entropy of the raw argmax %.3f, of the targets (Q after Sinkhorn) %.3f, of %.3f\n",
               (int)N, c2.kd, m2.ent_d, m2.ent_d_t, m2.ent_d_max);
        CHECK(m2.ent_d_t > m2.ent_d + 1 && (m2.trip & 4) == 0, "the targets' usage does not show what Sinkhorn spreads");
        free(tap);
        ssl_close(t);
    }
    ssl_close(s);
    return bad;
}
ULTRA_TEST(sslent);

/* ---- ssl_rows_ce: the class-set loss of a row group (NETSPEC 4) on fp32 planes. A window of nr rows: logits N(0, 3) with a few
   far out, sets every non-empty subset (the full set included), weights 0 .. 255 (a quarter 0) ---- */
static void rce_scene(int nr, size_t V, uint64_t seed, float *lg, uint8_t *set, uint8_t *wt)
{
    rs = seed;
    for (size_t i = 0; i < (size_t)nr * V; i++) lg[i] = (float)(3 * gr() + (i % 97 == 0 ? 25 * gr() : 0));
    for (size_t v = 0; v < V; v++) {
        set[v] = (uint8_t)(1 + (unsigned)((ur() + 0.5) * ((1 << nr) - 1)) % ((1u << nr) - 1));
        if (v % 11 == 0) set[v] = (uint8_t)((1 << nr) - 1);
        wt[v] = v % 4 ? (uint8_t)(1 + (unsigned)((ur() + 0.5) * 254)) : 0;
    }
}
typedef struct { ssl *s; float *lg, *g; uint8_t *set, *wt; int nr; size_t V; } rctx;
static double f_rce(void *c) { rctx *r = c; return ssl_rows_ce(r->s, 3, r->lg, r->nr, r->set, r->wt, r->V, r->g, nullptr); }
static int test_sslrce(void)
{
    int bad = 0;
    ssl_cfg c = small();   /* balance 0: scale 1 */
    ssl *s = ssl_open(&c, -1, 1);
    enum { V = 300 };
    static float lg[8 * V], g[8 * V], g2[8 * V];
    static uint8_t set[V], wt[V];
    for (int nr = 3; nr <= 8; nr += 5) {
        rce_scene(nr, V, 77 + nr, lg, set, wt);
        const double L = ssl_rows_ce(s, 3, lg, nr, set, wt, V, g, nullptr);
        /* the loss from its definition: -log of the probability of the set, weighted */
        double ld = 0, sw = 0;
        for (size_t v = 0; v < V; v++) {
            if (!wt[v]) continue;
            double m = -DBL_MAX, Z = 0, ZS = 0;
            for (int k = 0; k < nr; k++) m = fmax(m, (double)lg[k * V + v]);
            for (int k = 0; k < nr; k++) { const double e = exp((double)lg[k * V + v] - m); Z += e; if (set[v] >> k & 1) ZS += e; }
            ld += wt[v] * -log(ZS / Z); sw += wt[v];
        }
        ld /= sw;
        /* float64 central differences at 60 logits, among them the far ones */
        size_t idx[60];
        float ana[60];
        for (int j = 0; j < 60; j++) { idx[j] = (size_t)j * 97 % ((size_t)nr * V); if (j % 3 == 1) idx[j] = ((size_t)j * 31 + 5) % ((size_t)nr * V); ana[j] = g[idx[j]]; }
        rctx r = {s, lg, g2, set, wt, nr, V};
        double gmax = 0;
        const double e = numgrad(f_rce, &r, lg, ana, idx, 60, 1e-9, &gmax);
        double zw = 0;   /* weight 0 and full sets: gradient exactly 0 */
        for (size_t v = 0; v < V; v++) if (!wt[v] || set[v] == (1 << nr) - 1) for (int k = 0; k < nr; k++) zw = fmax(zw, fabs((double)g[k * V + v]));
        /* in place (g = lg) */
        memcpy(g2, lg, (size_t)nr * V * 4);
        const double Li = ssl_rows_ce(s, 3, g2, nr, set, wt, V, g2, nullptr);
        const int same = Li == L && !memcmp(g2, g, (size_t)nr * V * 4);
        printf("  %d rows, %d voxels: loss %.6f (by its definition %.6f); fp64 central differences: worst relative error %.1e (largest |g| %.1e); weight 0 or every row allowed: |g| <= %.0e; in place %s\n",
               nr, (int)V, L, ld, e, gmax, zw, same ? "identical" : "DIFFERS");
        CHECK(fp_lt(fabs(L - ld), 1e-9 * ld) && fp_lt(e, 2e-4) && zw == 0 && same, "ssl_rows_ce off (%d rows)", nr);
    }
    rce_scene(3, V, 80, lg, set, wt);
    set[5] = 0; wt[5] = 9;   /* one weighted voxel with an empty set: refused */
    const double Lr = ssl_rows_ce(s, 3, lg, 3, set, wt, V, g, nullptr);
    printf("  a weighted voxel with an empty set: loss %s, its gradient %g\n", fp_isfinite(Lr) ? "FINITE" : "refused (infinite)", (double)g[5]);
    CHECK(!fp_isfinite(Lr) && g[5] == 0, "an empty set was not refused");
    ssl_close(s);
    return bad;
}
ULTRA_TEST(sslrce);

/* ---- ssl_head_rows on the CPU: K = 19, ink + MGM, balancer on. The ink and grey planes are each group's own loss's gradient times its
   balancer scale, rows 19 .. 31 of gz and skipped voxels are zero, and the two slots SSL_INK and SSL_MGM report their raw RMS ---- */
static int test_sslrows(void)
{
    int bad = 0;
    ssl_cfg c = small();
    c.balance = 1;
    ssl_cfg c0 = small();
    ssl *s = ssl_open(&c, -1, 1), *s0 = ssl_open(&c0, -1, 1);
    enum { V = 512, K = 19 };
    static float lg[K * V], a[K * V], dec[V * 32];
    static uint8_t set[V], wt[V], tg[V], mk[V], skip[V], gz[V * 17];
    rce_scene(3, V, 31, lg, set, wt);
    for (size_t i = 3 * V; i < (size_t)K * V; i++) lg[i] = (float)(2 * gr());
    for (size_t v = 0; v < V; v++) { tg[v] = (uint8_t)(v * 37 % 256); mk[v] = v % 3 == 0; skip[v] = v % 50 == 7; if (skip[v]) wt[v] = 0; }
    memcpy(a, lg, sizeof a);
    double L[2];
    ssl_head_rows(s, a, K, set, wt, tg, mk, skip, V, 0x1234u, gz, L);
    ref_mxdec(gz, 32, V, dec);
    /* the unscaled gradients from the two losses alone */
    static float gi[3 * V], gm[16 * V];
    const double li = ssl_rows_ce(s0, SSL_INK, lg, 3, set, wt, V, gi, nullptr), lm = ssl_mgm(s0, lg + 3 * V, tg, mk, V, gm, nullptr);
    ssl_mon m;
    ssl_monitor(s, &m);
    /* each group's decoded gradient against its loss's own times one scale (fitted): MX4 rounding is the only difference */
    double err[2] = {0, 0}, nrm[2] = {0, 0}, beyond = 0, atskip = 0, f[2];
    for (int grp = 0; grp < 2; grp++) {
        const int k0 = grp ? 3 : 0, k1 = grp ? 19 : 3;
        const float *ref = grp ? gm : gi;
        double xy = 0, yy = 0;
        for (int k = k0; k < k1; k++) for (size_t v = 0; v < V; v++) { const double y = ref[(k - k0) * V + v] * !skip[v]; xy += dec[v * 32 + k] * y; yy += y * y; }
        f[grp] = xy / yy;
        for (int k = k0; k < k1; k++)
            for (size_t v = 0; v < V; v++) {
                const double y = f[grp] * ref[(k - k0) * V + v] * !skip[v], d = dec[v * 32 + k] - y;
                err[grp] += d * d; nrm[grp] += y * y;
            }
    }
    for (size_t v = 0; v < V; v++) {
        for (int k = K; k < 32; k++) beyond = fmax(beyond, fabs(dec[v * 32 + k]));
        if (skip[v]) for (int k = 0; k < K; k++) atskip = fmax(atskip, fabs(dec[v * 32 + k]));
    }
    const double ri = m.rms[SSL_INK], rm = m.rms[SSL_MGM];
    printf("  K = 19, %d voxels: losses ink %.6f (alone %.6f), MGM %.6f (alone %.6f); balancer scales ink %.3g (1 / raw RMS %.3g), grey %.3g (%.3g); "
           "decoded gz against scale x own gradient: ink %.3f, grey %.3f (MX4 rounding); rows 19-31 max %g, skipped voxels max %g\n",
           (int)V, L[0], li, L[1], lm, f[0], 1 / ri, f[1], 1 / rm, sqrt(err[0] / nrm[0]), sqrt(err[1] / nrm[1]), beyond, atskip);
    CHECK(L[0] == li && L[1] == lm && fp_lt(fabs(f[0] * ri - 1), 0.05) && fp_lt(fabs(f[1] * rm - 1), 0.05) && fp_lt(sqrt(err[0] / nrm[0]), 0.3) &&
          fp_lt(sqrt(err[1] / nrm[1]), 0.3) && beyond == 0 && atskip == 0, "ssl_head_rows off");
    ssl_close(s); ssl_close(s0);
    return bad;
}
ULTRA_TEST(sslrows);

/* ---- a small synthetic run. The "backbone" is two linear maps (trained here by Adam on the tap gradients the heads return, its
   teacher their EMA): a place has a content vector (its global token) and NC cell contents, a view adds its own nuisance vector
   ("look") of the same power to every input. Two views of a place share content only, so the objective is met by embeddings that
   drop the nuisance: the student's embedding of one view and the teacher's of the other converge, while different places stay
   apart. ---- */
enum { RD = 16, RC = 8, PB = 4, NC = 16, EV = 24 };
typedef struct { ssl_cfg c; float *B[2], *T[2], *m[2], *v[2], *g[2]; int t; } lbb;
static void lbb_new(lbb *b, const ssl_cfg *c, uint64_t seed)
{
    b->c = *c; b->t = 0;
    rs = seed;
    for (int h = 0; h < 2; h++) {
        const size_t n = (size_t)ssl_cin(c, h) * RD;
        b->B[h] = malloc(n * 4); b->T[h] = malloc(n * 4); b->m[h] = calloc(n, 4); b->v[h] = calloc(n, 4); b->g[h] = calloc(n, 4);
        for (size_t i = 0; i < n; i++) b->T[h][i] = b->B[h][i] = (float)(0.25 * gr());
    }
}
static void lbb_free(lbb *b) { for (int h = 0; h < 2; h++) { free(b->B[h]); free(b->T[h]); free(b->m[h]); free(b->v[h]); free(b->g[h]); } }
static void lbb_fwd(const lbb *b, int h, int teacher, const float *r, int n, float *tap)
{
    const int C = ssl_cin(&b->c, h);
    const float *B = teacher ? b->T[h] : b->B[h];
    for (int i = 0; i < n; i++)
        for (int c = 0; c < C; c++) {
            double a = 0;
            for (int k = 0; k < RD; k++) a += (double)B[c * RD + k] * r[i * RD + k];
            tap[i * C + c] = (float)a;
        }
}
static void lbb_bwd(lbb *b, int h, const float *r, int n, const float *gtap)
{
    const int C = ssl_cin(&b->c, h);
    for (int i = 0; i < n; i++)
        for (int c = 0; c < C; c++)
            for (int k = 0; k < RD; k++) b->g[h][c * RD + k] += gtap[i * C + c] * r[i * RD + k];
}
static double lbb_step(lbb *b, float lr, float ema)   /* returns its relative update ||dB|| / ||B|| */
{
    double dd = 0, bb = 0;
    b->t++;
    const double c1 = 1 / (1 - pow(0.9, b->t)), c2 = 1 / (1 - pow(0.99, b->t));
    for (int h = 0; h < 2; h++)
        for (size_t i = 0; i < (size_t)ssl_cin(&b->c, h) * RD; i++) {
            const float g = b->g[h][i];
            b->m[h][i] = 0.9f * b->m[h][i] + 0.1f * g;
            b->v[h][i] = 0.99f * b->v[h][i] + 0.01f * g * g;
            const float du = lr * (float)((double)b->m[h][i] * c1 / (sqrt((double)b->v[h][i] * c2) + 1e-8));
            b->B[h][i] -= du;
            dd += (double)du * du; bb += (double)b->B[h][i] * b->B[h][i];
            b->T[h][i] = ema * b->T[h][i] + (1.f - ema) * b->B[h][i];
            b->g[h][i] = 0;
        }
    return bb > 0 ? sqrt(dd / bb) : 0;
}
/* a place's inputs: r5 [2 views][RD], r3 [2 views][NC][RD] (content | the view's nuisance) */
static void place(float *r5, float *r3)
{
    float u[RC], w[NC][RC];
    for (int k = 0; k < RC; k++) u[k] = (float)gr();
    for (int j = 0; j < NC; j++) for (int k = 0; k < RC; k++) w[j][k] = (float)gr();
    for (int v = 0; v < 2; v++) {
        float nu[RD - RC];
        for (int k = 0; k < RD - RC; k++) nu[k] = (float)gr();
        for (int k = 0; k < RD; k++) r5[v * RD + k] = k < RC ? u[k] : nu[k - RC];
        for (int j = 0; j < NC; j++) for (int k = 0; k < RD; k++) r3[(v * NC + j) * RD + k] = k < RC ? w[j][k] : nu[k - RC];
    }
}
/* over EV fixed places: the mean cosine of the student's embedding of view 0 and the teacher's of view 1 of the same place, and of
   different places; head 0 (global tokens) or 1 (dense cells: cell j of one view against cell j of the other / of another place) */
static void converge(ssl *s, const lbb *b, int h, const float *e5, const float *e3, double *same, double *other)
{
    const int C = ssl_cin(&s->c, h), E = s->c.emb, per = h ? NC : 1, n = EV * per;
    float *x = malloc((size_t)n * C * 4), *zs = malloc((size_t)n * E * 4), *zt = malloc((size_t)n * E * 4);
    for (int view = 0; view < 2; view++) {
        for (int p = 0; p < EV; p++) lbb_fwd(b, h, view, h ? e3 + ((size_t)p * 2 + view) * NC * RD : e5 + ((size_t)p * 2 + view) * RD, per, x + (size_t)p * per * C);
        ssl_embed(s, h, view, x, n, view ? zt : zs);
    }
    double a = 0, o = 0;
    long na = 0, no = 0;
    for (int i = 0; i < n; i++)
        for (int j = i % per; j < n; j += per) {   /* the same cell index of every place */
            double d = 0;
            for (int e = 0; e < E; e++) d += (double)zs[(size_t)i * E + e] * zt[(size_t)j * E + e];
            if (i == j) { a += d; na++; } else { o += d; no++; }
        }
    *same = a / (double)na; *other = o / (double)no;
    free(x); free(zs); free(zt);
}
/* gpu < 0: the CPU reference. healthy 0: no centring, no Sinkhorn, no KoLeo. Returns the monitors' trip bits of the last read.
   synth_tconst: the teacher sees one constant input (a collapsed teacher: its targets carry nothing); synth_un: the per-read
   targets' entropy and student loss over log K, into synth_un[read][4] (global target, global loss, dense target, dense loss) */
static int synth_gq;   /* ssl_cfg.gq of the synthetic run (0: centring alone) */
static int synth_rel;   /* the heads' derived step (ssl_cfg.rel) with r = the linear backbone's relative update of the step before */
static int synth_tconst, synth_tc_from, synth_tc_until = 1 << 30;   /* the teacher sees the constant in steps [from, until) only */
static int synth_sd_from;   /* no student call before this step (an MGM-only warm start: the SD terms off) */
static double (*synth_un)[4];
static void (*synth_hook)(ssl *, int step, const ssl_mon *, const lbb *);   /* called after each read */
static int synth_run(int gpu, int healthy, int steps, int quiet, double res[6])
{
    ssl_cfg c = ssl_defaults();
    c.cg = 32; c.cd = 16; c.hid = 64; c.emb = 32; c.kg = 64; c.kd = 64;
    c.max_slot = 2 * PB; c.max_tok = 8; c.max_row = 2 * PB * NC; c.queue = 64; c.tt_steps = steps / 2;
    c.rel = synth_rel;   /* rel: the heads' step from the backbone's relative update of the step before */
    c.gq = synth_gq;
    c.dq = 4 * c.max_row; c.dq_from = 100;   /* the dense Sinkhorn queue: four steps' rows, from step 100 */
    if (!healthy) { c.centre = -1; c.sk_iters = 0; c.w_koleo = 0; c.dq = 0; }
    ssl *s = ssl_open(&c, gpu, 17);
    lbb b;
    lbb_new(&b, &c, 23);
    static float e5[EV * 2 * RD], e3[EV * 2 * NC * RD], r5[PB * 2 * RD], r3[PB * 2 * NC * RD];
    float *t5 = malloc(c.cg * 4), *g5 = malloc(c.cg * 4), *t3 = malloc(NC * c.cd * 4), *g3 = malloc(NC * c.cd * 4);
    float *d5 = t5, *dg5 = g5, *d3 = t3, *dg3 = g3;   /* what the heads are handed: on the device, device copies */
    if (gpu >= 0) { d5 = dnew(c.cg * 4); dg5 = dnew(c.cg * 4); d3 = dnew(NC * c.cd * 4); dg3 = dnew(NC * c.cd * 4); }
    rs = 4242;
    for (int p = 0; p < EV; p++) place(e5 + p * 2 * RD, e3 + p * 2 * NC * RD);
    const int n5[3] = {1, 1, 1}, box[1][6] = {{0, 0, 0, 1, 1, 1}};
    int32_t id[NC], row[NC];
    for (int j = 0; j < NC; j++) id[j] = j;
    int trip = 0, anytrip = 0;
    ssl_mon m = {};
    double sa, so;
    converge(s, &b, 0, e5, e3, &sa, &so);
    res[0] = sa - so;
    converge(s, &b, 1, e5, e3, &sa, &so);
    res[1] = sa - so;
    double rbb = 0;   /* the backbone's relative update of the step before */
    for (int t = 0; t < steps; t++) {
        for (int p = 0; p < PB; p++) place(r5 + p * 2 * RD, r3 + p * 2 * NC * RD);
        ssl_begin(s, (uint64_t)t, 2 * PB, 2 * PB);
        static float cst[NC * RD];
        const int tc = synth_tconst && t >= synth_tc_from && t < synth_tc_until;
        for (int i = 0; i < NC * RD; i++) cst[i] = tc ? 0.5f : 0.f;
        for (int a = 0; a < 2 * PB; a++) {
            lbb_fwd(&b, 0, 1, tc ? cst : r5 + a * RD, 1, t5);
            if (gpu >= 0) gpu_up(d5, t5, c.cg * 4);
            ssl_teacher_global(s, d5, nullptr, n5, box, 1, a);
            lbb_fwd(&b, 1, 1, tc ? cst : r3 + a * NC * RD, NC, t3);
            if (gpu >= 0) gpu_up(d3, t3, NC * c.cd * 4);
            ssl_teacher_dense(s, d3, id, NC, a * NC);
        }
        ssl_teacher_end(s);
        double lg = 0, ld = 0;
        for (int a = 0; a < 2 * PB && t >= synth_sd_from; a++) {
            const ssl_tok tok = {{0, 0, 0, 1, 1, 1}, {a ^ 1, -1}, a / 2, 1};
            lbb_fwd(&b, 0, 0, r5 + a * RD, 1, t5);
            if (gpu >= 0) gpu_up(d5, t5, c.cg * 4);
            lg += ssl_student_global(s, d5, nullptr, n5, &tok, 1, dg5);
            if (gpu >= 0) gpu_down(g5, dg5, c.cg * 4);
            lbb_bwd(&b, 0, r5 + a * RD, 1, g5);
            for (int j = 0; j < NC; j++) row[j] = (a ^ 1) * NC + j;
            lbb_fwd(&b, 1, 0, r3 + a * NC * RD, NC, t3);
            if (gpu >= 0) gpu_up(d3, t3, NC * c.cd * 4);
            ld += ssl_student_dense(s, d3, NC, id, row, NC, dg3);
            if (gpu >= 0) gpu_down(g3, dg3, NC * c.cd * 4);
            lbb_bwd(&b, 1, r3 + a * NC * RD, NC, g3);
        }
        if (synth_rel) ssl_rel(s, rbb);
        if (!ssl_apply(s)) { printf("  step %d: non-finite head gradient\n", t); break; }
        rbb = lbb_step(&b, 1e-3f, c.ema);
        if ((t + 1) % 100 == 0) {
            ssl_monitor(s, &m);
            trip = m.trip;
            if (synth_un) {
                const double lg = log((double)c.kg), ld = log((double)c.kd);
                double *u = synth_un[(t + 1) / 100 - 1];
                u[0] = m.tent_g / lg; u[1] = m.loss[0] / lg; u[2] = m.tent_d / ld; u[3] = m.loss[2] / ld;
            }
            if (synth_hook) synth_hook(s, t + 1, &m, &b);
            anytrip |= m.trip;
            double sg, og, sd, od;
            converge(s, &b, 0, e5, e3, &sg, &og);
            converge(s, &b, 1, e5, e3, &sd, &od);
            if (!quiet)
                printf("    step %4d: loss global %.3f dense %.3f; cos same / other place: global %.3f / %.3f, dense %.3f / %.3f; emb std %.3f, usage entropy global %.2f of %.2f, dense %.2f of %.2f, agreement %.2f, nn %.3f, KoLeo rows at the floor %ld of %ld, trip %d\n",
                       t + 1, lg, ld, sg, og, sd, od, m.emb_std, m.ent_g, m.ent_g_max, m.ent_d, m.ent_d_max, m.agree, m.koleo_nn, m.koleo_clip, m.koleo_n, m.trip);
            res[2] = sg - og; res[3] = sd - od; res[4] = sg; res[5] = sd;
        }
    }
    (void)anytrip;
    if (gpu >= 0) { GPU_CK(cudaFree(d5)); GPU_CK(cudaFree(dg5)); GPU_CK(cudaFree(d3)); GPU_CK(cudaFree(dg3)); }
    free(t5); free(g5); free(t3); free(g3);
    lbb_free(&b);
    ssl_close(s);
    return trip;
}
/* ---- the uninformative-target trip: per-row target entropy and student loss over log K at each read (every 100 steps), for a
   healthy run and for a collapsed teacher (one constant input), 600 steps each. The margins SSL_UN_T / SSL_UN_L and SSL_UN_READS
   come from these numbers; the trip must fire on the collapsed teacher and never on the healthy run ---- */
static int test_sslunin(void)
{
    int bad = 0;
    double h[6][4], u[6][4], r[6];
    synth_un = h; synth_tconst = 0;
    const int th = synth_run(-1, 1, 600, 1, r);
    synth_un = u; synth_tconst = 1;
    const int tu = synth_run(-1, 1, 600, 1, r);
    synth_un = nullptr; synth_tconst = 0;
    printf("  read   healthy: global target / loss, dense target / loss (over log K)   collapsed teacher: the same\n");
    for (int i = 0; i < 6; i++)
        printf("  %4d   %.4f / %.4f, %.4f / %.4f                              %.4f / %.4f, %.4f / %.4f\n", (i + 1) * 100, h[i][0], h[i][1], h[i][2], h[i][3], u[i][0], u[i][1], u[i][2], u[i][3]);
    printf("  trip bits: healthy %d, collapsed teacher %d (16 / 32: global / dense targets teach nothing; margins %.3f / %.3f of log K, %d reads)\n",
           th, tu, SSL_UN_T, SSL_UN_L, (int)SSL_UN_READS);
    double hm[4] = {0}, um[4] = {2, 2, 2, 2};   /* the healthy maxima, the collapsed minima after the first read */
    for (int i = 0; i < 6; i++) for (int k = 0; k < 4; k++) { hm[k] = fmax(hm[k], h[i][k]); if (i) um[k] = fmin(um[k], u[i][k]); }
    const double gt = fmax(hm[0], hm[2]), ct = fmin(um[0], um[2]), gl = fmax(hm[1], hm[3]), cl = fmin(um[1], um[3]);
    printf("  gaps over log K: targets %.4f (healthy max) .. %.4f (collapsed min), threshold %.3f; loss %.4f .. %.4f, threshold %.3f\n",
           gt, ct, 1 - SSL_UN_T, gl, cl, 1 - SSL_UN_L);
    CHECK(gt < 1 - SSL_UN_T && 1 - SSL_UN_T < ct && gl < 1 - SSL_UN_L && 1 - SSL_UN_L < cl, "a threshold lies outside its measured gap");
    CHECK(!(th & 48), "the uninformative trip fired on the healthy run (bits %d)", th);
    CHECK((tu & 48) == 48, "the uninformative trip did not fire on the collapsed teacher (bits %d)", tu);
    return bad;
}
ULTRA_TEST(sslunin);

/* ---- the per-head guard: a healthy start (400 steps), a collapsed teacher (one constant input) for 400, then the real inputs again. While a head's
   targets teach nothing (un at SSL_UN_READS) its masters and teacher stay as they are and its held count is the read's steps; the
   backbone keeps training; once the targets carry information again the head is released and moves ---- */
typedef struct { int step, held_g, held_d, un_g, un_d, trip, probe_d; double dpg, dpd, dtg, dtd, dbb, tent_d; } hrec;
static hrec hr[80];
static int nhr;
static float *hp0, *ht0, *hb0;
static void hold_hook(ssl *s, int step, const ssl_mon *m, const lbb *b)
{
    const size_t np = ssl_np(s), n0 = ssl_hsize(&s->c, 0), nb = (size_t)ssl_cin(&s->c, 1) * RD;
    const float *p = ssl_params(s), *t = ssl_teacher(s);
    hrec *r = &hr[nhr++];
    *r = (hrec){step, (int)m->held_g, (int)m->held_d, m->un_g, m->un_d, m->trip, m->probe_d, 0, 0, 0, 0, 0, m->tent_d / log((double)s->c.kd)};
    if (hp0)
        for (size_t i = 0; i < np; i++) {
            const double a = fabs((double)p[i] - hp0[i]), c = fabs((double)t[i] - ht0[i]);
            if (i < n0) r->dpg = fmax(r->dpg, a), r->dtg = fmax(r->dtg, c);
            else r->dpd = fmax(r->dpd, a), r->dtd = fmax(r->dtd, c);
        }
    if (hb0) for (size_t i = 0; i < nb; i++) r->dbb = fmax(r->dbb, fabs((double)b->B[1][i] - hb0[i]));
    if (!hp0) { hp0 = malloc(np * 4); ht0 = malloc(np * 4); hb0 = malloc(nb * 4); }
    memcpy(hp0, p, np * 4); memcpy(ht0, t, np * 4); memcpy(hb0, b->B[1], nb * 4);
}
/* one run: healthy until t0 (no student call before sd), a collapsed teacher until t1, healthy until t2. Checks: a head is never held
   or counted before its SD terms are on; a held head's masters and teacher do not move; the backbone trains meanwhile; held reads
   come at most SSL_UN_READS in a row, then a free read (the probe); after t1 the dense head is released for good and moves again */
static int hold_run(int gpu, const char *what, int sd, int t0, int t1, int t2)
{
    int bad = 0;
    double r[6];
    nhr = 0; hp0 = ht0 = hb0 = nullptr;
    synth_hook = hold_hook; synth_tconst = 1; synth_tc_from = t0; synth_tc_until = t1; synth_sd_from = sd;
    synth_run(gpu, 1, t2, 1, r);
    synth_hook = nullptr; synth_tconst = 0; synth_tc_from = 0; synth_tc_until = 1 << 30; synth_sd_from = 0;
    printf("  %s:\n  step  held g / d  un g / d  probe  trip  dense targets / log K   max |change| since the last read: masters g / d, teacher g / d, backbone\n", what);
    int heldsome = 0, frozen = 1, bbmoved = 1, released = -1, moved_after = 0, early = 0, run = 0, maxrun = 0;
    for (int i = 0; i < nhr; i++) {
        const hrec *h = &hr[i];
        printf("  %4d  %4d / %4d  %2d / %2d  %5d  %4d  %.4f                %.2e / %.2e, %.2e / %.2e, %.2e\n", h->step, h->held_g, h->held_d, h->un_g, h->un_d,
               h->probe_d, h->trip, h->tent_d, h->dpg, h->dpd, h->dtg, h->dtd, h->dbb);
        if (h->step <= sd) early |= h->held_g || h->held_d || h->un_g || h->un_d;
        if (h->held_d == 100) { heldsome = 1; frozen &= h->dpd == 0 && h->dtd == 0; bbmoved &= h->dbb > 0; }
        if (h->held_g == 100) frozen &= h->dpg == 0 && h->dtg == 0;
        run = h->held_d ? run + 1 : 0;
        maxrun = run > maxrun ? run : maxrun;
        if (h->step > t1 && !h->held_d && !h->un_d && released < 0) released = h->step;
        if (released > 0 && h->step > released && h->dpd > 0 && h->dtd > 0) moved_after = 1;
    }
    for (int i = 0; released > 0 && i < nhr; i++) if (hr[i].step > released) bad |= hr[i].held_d != 0;   /* released for good */
    free(hp0); free(ht0); free(hb0); hp0 = ht0 = hb0 = nullptr;
    printf("  nothing before the SD terms: %s; held while uninformative: %s; held heads unchanged: %s; backbone trained meanwhile: %s; longest hold %d reads (probe after %d); "
           "released at step %d and moved again: %s\n", early ? "NO" : "yes", heldsome ? "yes" : "NO", frozen ? "yes" : "NO", bbmoved ? "yes" : "NO", maxrun,
           (int)SSL_UN_READS, released, moved_after ? "yes" : "NO");
    CHECK(!bad && !early && heldsome && frozen && bbmoved && maxrun <= SSL_UN_READS && released > 0 && moved_after, "%s: the per-head guard does not hold and release", what);
    return bad;
}
static int hold_check(int gpu)
{
    int bad = hold_run(gpu, "a healthy start, a collapsed teacher in steps 400-800, healthy again", 0, 400, 800, 2400);
    /* the deadlock case: the teacher uninformative from the first SD step on, so the heads are held before they learned anything */
    bad += hold_run(gpu, "SD terms on at step 200 with a collapsed teacher until step 800 (uniform-looking first reads)", 200, 0, 800, 6000);
    return bad;
}
static int test_sslhold(void) { return hold_check(-1); }
ULTRA_TEST(sslhold);

/* ---- the heads' derived step (ssl_cfg.rel, ssl_rel): one step from the same state and gradient. Each matrix and the prototypes move by
   exactly r x their RMS, each bias by r x its layer matrix's RMS, in the optimiser's direction (the same per tensor as the plain step's
   up to a positive factor); no r: nothing moves; the step does not depend on lr nor on a checkpoint's optimiser. Then a synthetic run
   with r = its backbone's relative update trains as the healthy one does ---- */
static void rel_step(ssl *s, scene *q, double r)
{
    step_host(s, q, 0, 4, 3);
    ssl_student_dense(s, q->tap3, V3, q->cell, q->row, NR, q->g3);
    if (r > 0) ssl_rel(s, r);
    ssl_apply(s);
}
static int rel_check(ssl *a, ssl *b, ssl *z, scene *q, const char *who)
{
    int bad = 0;
    const size_t np = ssl_np(a);
    float *p0 = malloc(np * 4), *pa, *pb;
    memcpy(p0, ssl_params(a), np * 4);
    const double r = 3e-4;
    rel_step(a, q, r);   /* rel, lr 1e-3 */
    rel_step(b, q, 0);   /* the plain optimiser at lr: the direction */
    rel_step(z, q, 0);   /* rel without r: nothing moves */
    pa = ssl_params(a); pb = ssl_params(b);
    const float *pz = ssl_params(z);
    double worst = 0, cosmin = 1;
    for (int h = 0; h < 2; h++) {
        size_t L[SSL_NT + 1];
        ssl_lay(&a->c, h, L);
        for (int k = 0; k < SSL_NT; k++) {
            const int rk = k == SSL_B1 || k == SSL_B2 || k == SSL_B3 ? k - 1 : k;
            double ssr = 0, ssd = 0, dot = 0, nb = 0;
            for (size_t i = L[rk]; i < L[rk + 1]; i++) ssr += (double)p0[i] * p0[i];
            for (size_t i = L[k]; i < L[k + 1]; i++) {
                const double da = (double)pa[i] - p0[i], db = (double)pb[i] - p0[i];
                ssd += da * da; dot += da * db; nb += db * db;
            }
            const double want = r * sqrt(ssr / (double)(L[rk + 1] - L[rk])), got = sqrt(ssd / (double)(L[k + 1] - L[k]));
            worst = fmax(worst, fabs(got - want) / want);
            if (nb > 0) cosmin = fmin(cosmin, dot / sqrt(ssd * nb));
        }
    }
    int still = !memcmp(pz, p0, np * 4);
    ssl_mon mz;
    ssl_monitor(z, &mz);
    still &= mz.norel == 1;   /* and the step without r is counted */
    printf("  %s: r %.1e: worst |step RMS / (r x reference RMS) - 1| %.1e over the 14 head tensors; cosine with the plain step's direction >= %.6f; "
           "without r the heads %s\n", who, r, worst, cosmin, still ? "stay" : "MOVE");
    CHECK(fp_lt(worst, 1e-3) && cosmin > 0.999 && still, "%s: the derived step is off", who);
    free(p0);
    return bad;
}
static int test_sslrel(void)
{
    int bad = 0;
    ssl_cfg c = small();
    ssl_cfg cr = c;
    cr.rel = 1;
    ssl *a = ssl_open(&cr, -1, 1), *b = ssl_open(&c, -1, 1), *z = ssl_open(&cr, -1, 1);
    scene q = scene_new(&c, 3, 1.0);
    bad += rel_check(a, b, z, &q, "CPU");
    /* lr and a checkpoint's optimiser do not enter: a rel head with lr 1 (and loaded from a checkpoint saved at lr 1e-3) steps the same */
    ssl_cfg cr2 = cr;
    cr2.lr = 1.f;
    ssl *a2 = ssl_open(&cr2, -1, 1), *src = ssl_open(&c, -1, 1);
    ckpt *ck = ckpt_new();
    ssl_save(src, ck);
    ssl_load(a2, ck);
    ckpt_free(ck);
    ssl *a1 = ssl_open(&cr, -1, 1);
    rel_step(a1, &q, 3e-4); rel_step(a2, &q, 3e-4);
    double dmax = 0;
    for (size_t i = 0; i < ssl_np(a1); i++) dmax = fmax(dmax, fabs((double)ssl_params(a1)[i] - ssl_params(a2)[i]));
    printf("  lr 1e-3 against lr 1 loaded from a checkpoint saved at lr 1e-3: masters differ by %.1e\n", dmax);
    CHECK(fp_lt(dmax, 1e-7), "the derived step depends on lr or on the checkpoint");
    ssl_close(a); ssl_close(b); ssl_close(z); ssl_close(a1); ssl_close(a2); ssl_close(src);
    scene_free(&q);
    /* a synthetic run with r from its own backbone */
    double res[6];
    synth_rel = 1;
    const int trip = synth_run(-1, 1, 600, 1, res);
    synth_rel = 0;
    printf("  synthetic run, heads stepped by r = the backbone's relative update: margin global %.3f -> %.3f, dense %.3f -> %.3f; cos same place %.3f / %.3f; trip %d\n",
           res[0], res[2], res[1], res[3], res[4], res[5], trip);
    CHECK(res[2] > res[0] + 0.1 && res[3] > res[1] + 0.1 && !(trip & 7), "the derived step does not train the synthetic run");
    return bad;
}
ULTRA_TEST(sslrel);

/* ---- KoLeo's floor and empty tokens (ssl_gloss): four global tokens of four places, 0 and 1 a near-duplicate pair (distance 1e-9),
   2 an exact copy of 0 pooled over no cell (cnt 0), 3 apart. The pair is clipped at SSL_KOLEO_FLOOR (both rows counted), its push is
   finite and at most kap / floor, the empty token is neither scored, nor anyone's neighbour, nor queued, and it is counted ---- */
static int test_sslkoleo(void)
{
    int bad = 0;
    ssl_cfg c = small();
    ssl *s = ssl_open(&c, -1, 1);
    enum { N = 4 };
    const int E = c.emb, K = c.kg;
    double *L = calloc((size_t)N * K, 8), *Z = calloc((size_t)N * E, 8), *dl = malloc((size_t)N * K * 8), *dz = malloc((size_t)N * E * 8), out[2];
    rs = 5;
    double nz = 0, n3 = 0;
    for (int e = 0; e < E; e++) { Z[e] = gr(); nz += Z[e] * Z[e]; Z[3 * E + e] = gr(); n3 += Z[3 * E + e] * Z[3 * E + e]; }
    for (int e = 0; e < E; e++) { Z[e] /= sqrt(nz); Z[3 * E + e] /= sqrt(n3); Z[E + e] = Z[e] + (e ? 0 : 1e-9); Z[2 * E + e] = Z[e]; }
    ssl_tok tok[N];
    for (int i = 0; i < N; i++) tok[i] = (ssl_tok){{0, 0, 0, 1, 1, 1}, {-1, -1}, i, 1};
    const int cnt[N] = {3, 3, 0, 3};
    ssl_begin(s, 1, 1, N);
    const int q0 = s->npend;
    ssl_gloss(s, L, Z, tok, cnt, N, dl, dz, out);
    const double kap = (double)c.w_koleo * 1 / N;
    double dmax = 0;
    int fin = 1;
    for (size_t i = 0; i < (size_t)N * E; i++) { fin &= fp_isfinite(dz[i]); dmax = fmax(dmax, fabs(dz[i])); }
    double d2 = 0;
    for (int e = 0; e < E; e++) d2 = fmax(d2, fabs(dz[2 * E + e]));
    const int queued = s->npend - q0;
    ssl_mon m;
    ssl_monitor(s, &m);
    printf("  near-duplicate pair at 1e-9 and an empty token: KoLeo %.4f (-log floor %.4f); max |dz| %.3e against kap / floor %.3e, finite %s; "
           "empty token's |dz| %g; queued %d of %d; clipped rows %ld, empty tokens %ld\n",
           out[1], -log(SSL_KOLEO_FLOOR), dmax, kap / SSL_KOLEO_FLOOR, fin ? "yes" : "NO", d2, queued, N, m.koleo_clip, m.tok_empty);
    CHECK(fin && dmax <= kap / SSL_KOLEO_FLOOR * (1 + 1e-9) && d2 == 0 && queued == 3 && m.koleo_clip == 2 && m.koleo_n == 3 && m.tok_empty == 1,
          "KoLeo's floor or the empty token is off");
    free(L); free(Z); free(dl); free(dz);
    ssl_close(s);
    return bad;
}
ULTRA_TEST(sslkoleo);

/* ---- the global teacher queue (ssl_cfg.gq) ----
   gq_ref: the targets of slots 0 .. n-1 from the definition, in double: E = exp((l - 1) / tt) of their logits and of the queue's rows
   against the teacher's weight-normed prototypes, Sinkhorn sk_iters (v then u, as ssl_head.c), the rows normalised */
static void gq_ref(ssl *s, int n, const float *qz, int M, double *out)
{
    const int K = s->c.kg, E = s->c.emb, N = n + M;
    size_t o[SSL_NT + 1];
    ssl_lay(&s->c, 0, o);
    const float *T = ssl_teacher(s);
    double *wn = malloc((size_t)K * E * 8), *Q = malloc((size_t)N * K * 8), *u = malloc((size_t)N * 8), *v = malloc((size_t)K * 8);
    for (int k = 0; k < K; k++) {
        double a = 1e-24;
        for (int e = 0; e < E; e++) a += (double)T[o[SSL_V] + (size_t)k * E + e] * T[o[SSL_V] + (size_t)k * E + e];
        for (int e = 0; e < E; e++) wn[(size_t)k * E + e] = T[o[SSL_V] + (size_t)k * E + e] / sqrt(a);
    }
    for (int i = 0; i < n; i++) for (int k = 0; k < K; k++) Q[(size_t)i * K + k] = exp((s->lt[(size_t)i * K + k] - 1) / s->tt);
    for (int j = 0; j < M; j++)
        for (int k = 0; k < K; k++) {
            double a = 0;
            for (int e = 0; e < E; e++) a += (double)qz[(size_t)j * E + e] * wn[(size_t)k * E + e];
            Q[(size_t)(n + j) * K + k] = exp((a - 1) / s->tt);
        }
    for (int i = 0; i < N; i++) u[i] = 1;
    for (int it = 0; it < s->c.sk_iters; it++) {
        for (int k = 0; k < K; k++) { double a = 0; for (int i = 0; i < N; i++) a += u[i] * Q[(size_t)i * K + k]; v[k] = 1 / (K * a); }
        for (int i = 0; i < N; i++) { double a = 0; for (int k = 0; k < K; k++) a += Q[(size_t)i * K + k] * v[k]; u[i] = 1 / (N * a); }
    }
    for (int i = 0; i < n; i++) {
        double Z = 0;
        for (int k = 0; k < K; k++) Z += (out[(size_t)i * K + k] = Q[(size_t)i * K + k] * v[k]);
        for (int k = 0; k < K; k++) out[(size_t)i * K + k] /= Z;
    }
    free(wn); free(Q); free(u); free(v);
}
/* one teacher phase of the scene with the queue full of qz (host rows; uploaded for a device ssl): the slots' targets against gq_ref.
   copies: qz holds the step's own teacher embeddings, repeated, and the reference is Sinkhorn over the step's rows alone */
static double gq_check(int gpu, int copies, double *dmax)
{
    ssl_cfg c = small();
    c.gq = 64;   /* 2 x kg */
    ssl *s = ssl_open(&c, gpu, 1);
    scene q = scene_new(&c, 7, 1.0);
    const int E = c.emb, K = c.kg, M = c.gq;
    float *qz = malloc((size_t)M * E * 4);
    rs = 21;
    for (int j = 0; j < M; j++) {
        double a = 0, v[64];
        for (int e = 0; e < E; e++) { v[e] = gr(); a += v[e] * v[e]; }
        for (int e = 0; e < E; e++) qz[(size_t)j * E + e] = (float)(v[e] / sqrt(a));
    }
    float *d5 = q.ttap5, *dm = nullptr;
    uint8_t *dk = q.mk5;
    if (gpu >= 0) { d5 = dput(q.ttap5, V5 * c.cg * 4); dk = dput(q.mk5, V5); (void)dm; }
    if (copies) {   /* the teacher's embeddings of the two slots: their pooled taps through the teacher */
        float x[2 * 64];
        for (int b = 0; b < 2; b++) {
            const int *bx = q.box[b];
            int cnt = 0;
            for (int ch = 0; ch < c.cg; ch++) x[b * c.cg + ch] = 0;
            for (int z = bx[0]; z < bx[0] + bx[3]; z++)
                for (int y = bx[1]; y < bx[1] + bx[4]; y++)
                    for (int xx = bx[2]; xx < bx[2] + bx[5]; xx++) {
                        const int v = (z * q.n5[1] + y) * q.n5[2] + xx;
                        if (q.mk5[v]) continue;
                        for (int ch = 0; ch < c.cg; ch++) x[b * c.cg + ch] += q.ttap5[v * c.cg + ch];
                        cnt++;
                    }
            for (int ch = 0; ch < c.cg; ch++) x[b * c.cg + ch] /= cnt;
        }
        float z2[2 * 64];
        ssl_embed(s, 0, 1, x, 2, z2);
        for (int j = 0; j < M; j++) memcpy(qz + (size_t)j * E, z2 + (size_t)(j % 2) * E, (size_t)E * 4);
    }
    memcpy(s->gqz, qz, (size_t)M * E * 4);
    s->gqn = M; s->gqpos = 0;
    ssl_sync(s);
    ssl_begin(s, 1, 2, 2);
    ssl_teacher_global(s, d5, dk, q.n5, q.box, 2, 0);
    ssl_teacher_end(s);
    double *ref = malloc((size_t)2 * K * 8);
    gq_ref(s, 2, qz, copies ? 0 : M, ref);
    double e = 0, m = 0;
    for (int i = 0; i < 2 * K; i++) { e = fmax(e, fabs(s->tq[i] - ref[i])); m = fmax(m, ref[i]); }
    *dmax = m;
    if (gpu >= 0) { GPU_CK(cudaFree(d5)); GPU_CK(cudaFree(dk)); }
    free(qz); free(ref);
    scene_free(&q);
    ssl_close(s);
    return e;
}
/* the synthetic run with the queue at f x kg: usage of the global targets (ent_g_t over its maximum) per read, the teacher's drift over
   the oldest queued row's age (cosine of its embeddings of fixed inputs now and `age` steps before), margins */
typedef struct { double use[16], cosl[16]; int nr; } gqrec;
static gqrec gqr;
static float *gq_hist[16];
static void gq_hook(ssl *s, int step, const ssl_mon *m, const lbb *b)
{
    enum { NF = 16 };
    const uint64_t keep = rs;
    rs = 999;
    float x5[NF * RD], t5[64 * NF];
    for (int i = 0; i < NF * RD; i++) x5[i] = (float)gr();
    rs = keep;
    lbb_fwd(b, 0, 1, x5, NF, t5);
    float *z = malloc((size_t)NF * s->c.emb * 4);
    ssl_embed(s, 0, 1, t5, NF, z);
    const int r = gqr.nr++;
    gq_hist[r] = z;
    gqr.use[r] = m->ent_g_max > 0 ? m->ent_g_t / m->ent_g_max : 0;
    (void)step;
}
static double gq_cos(int a, int b, int E)
{
    double c = 0;
    for (int i = 0; i < 16; i++) { double d = 0; for (int e = 0; e < E; e++) d += (double)gq_hist[a][i * E + e] * gq_hist[b][i * E + e]; c += d; }
    return c / 16;
}
static void gq_run(int gpu, double f, double out[8])
{
    double r[6];
    gqr.nr = 0;
    synth_gq = f > 0 ? ((int)(f * 64) + 15) / 16 * 16 : 0;   /* kg 64 in synth_run */
    synth_hook = gq_hook;
    synth_run(gpu, 1, 1600, 1, r);
    synth_hook = nullptr; synth_gq = 0;
    double lo = 1;
    for (int i = 3; i < gqr.nr; i++) lo = fmin(lo, gqr.use[i]);   /* after the queue has filled (8 rows a step) */
    out[0] = lo; out[1] = gqr.use[gqr.nr - 1]; out[2] = r[2]; out[3] = r[3];
    out[4] = gq_cos(gqr.nr - 1, gqr.nr - 2, 32); out[5] = gq_cos(gqr.nr - 1, gqr.nr - 4, 32);
    for (int i = 0; i < gqr.nr; i++) free(gq_hist[i]);
}
static int gq_all(int gpu)
{
    int bad = 0;
    double m1, m2;
    const double e1 = gq_check(gpu, 0, &m1), e2 = gq_check(gpu, 1, &m2);
    const double tol = gpu < 0 ? 1e-9 : 1e-3, tolc = gpu < 0 ? 1e-6 : 1e-3;   /* the device's queue products: fp16 operands; copies: Sinkhorn's
                                                                               3 iterations leave them equal to 6e-8 (sslq, the dense queue) */
    printf("  targets with a full queue against the definition: worst |diff| %.1e of max %.3f; a queue of the step's own rows: against Sinkhorn over the step alone %.1e\n",
           e1, m1, e2);
    CHECK(fp_lt(e1, tol * m1) && fp_lt(e2, tolc * m2), "the global queue's targets are off");
    if (gpu >= 0) return bad;
    printf("  synthetic run (8 global teacher tokens a step, kg 64, 1600 steps): global targets' usage entropy over its maximum, lowest after the queue filled / last; margins global / dense; "
           "teacher drift over 100 / 300 steps (cosine of its embeddings of fixed inputs)\n");
    const double fs[5] = {0, 0.5, 1, 2, 4};
    double o[5][8];
    for (int i = 0; i < 5; i++) {
        gq_run(gpu, fs[i], o[i]);
        printf("    gq %3d (%.1f x kg; the oldest row %3d steps old): usage %.3f / %.3f; margins %.3f / %.3f; drift %.4f / %.4f\n", fs[i] > 0 ? ((int)(fs[i] * 64) + 15) / 16 * 16 : 0,
               fs[i], fs[i] > 0 ? (((int)(fs[i] * 64) + 15) / 16 * 16) / 8 : 0, o[i][0], o[i][1], o[i][2], o[i][3], o[i][4], o[i][5]);
    }
    /* SSL_GQ_F: the smallest factor >= 1 (Sinkhorn's equipartition needs rows >= kg) whose usage is within 0.01 of the larger ones' */
    int fi = 2;
    double best = 0;
    for (int i = 2; i < 5; i++) best = fmax(best, o[i][0]);
    while (fi < 4 && o[fi][0] < best - 0.01) fi++;
    const int age = (int)(SSL_GQ_F * 4096) / 8;
    printf("  the smallest factor >= 1 with usage within 0.01 of the larger ones': %.1f (SSL_GQ_F %.1f). At the real default (kg 4,096, 8 global teacher "
           "tokens a step) the oldest row is %d steps old, in which the teacher (EMA 0.994) replaces %.0f %% of its weights; the queued rows' logits "
           "are recomputed against the current prototypes each step, only their embeddings are that old\n",
           fs[fi], SSL_GQ_F, age, 100 * (1 - pow(0.994, age)));
    CHECK(o[2][0] > o[0][0] + 0.1 && fs[fi] == SSL_GQ_F && o[2][2] > o[0][2] - 0.02 && o[2][3] > o[0][3] - 0.02,
          "the global queue does not hold usage at SSL_GQ_F, or costs the margins");
    return bad;
}
static int test_sslgq(void) { return gq_all(-1); }
ULTRA_TEST(sslgq);

static int test_sslrun(void)
{
    int bad = 0;
    double r[6], k[6];
    printf("  healthy configuration (centring, Sinkhorn 3 with a queue of 4 steps' dense rows from step 100, KoLeo), 600 steps of %d places x 2 views x (1 global token + %d dense tokens):\n", (int)PB, (int)NC);
    const int trip = synth_run(-1, 1, 600, 0, r);
    printf("  margin (cos same place - cos other place, student view against teacher view): global %.3f -> %.3f, dense %.3f -> %.3f\n", r[0], r[2], r[1], r[3]);
    CHECK(r[2] > r[0] + 0.1 && r[3] > r[1] + 0.1 && r[4] > 0.8 && r[5] > 0.8, "two views of one place do not converge");
    CHECK(!(trip & 7), "a collapse monitor tripped on the healthy run (bits %d)", trip);
    printf("  collapsed configuration (no centring, no Sinkhorn, no KoLeo):\n");
    const int ktrip = synth_run(-1, 0, 600, 0, k);
    printf("  margin global %.3f -> %.3f, dense %.3f -> %.3f; monitors' trip bits %d\n", k[0], k[2], k[1], k[3], ktrip);
    CHECK(ktrip & 7, "the monitors did not flag the collapsed configuration");
    return bad;
}
ULTRA_TEST(sslrun);

/* ---- cross-scan consistency on two synthetic "scans" of the same places. Content u (RC dims) reaches the input through the scan's look:
   dims 0 .. 3 the same in both scans, dims 4 .. 7 inverted in scan 1 (u -> -u: a contrast inversion of half the content); dims 8 .. 15
   the view's nuisance. Plain two-view training (both views of a place from one scan, the scan drawn per place) is met by embeddings
   that use all of u, so the same place seen by the two scans embeds apart. Pairs (the teacher on one scan's view, the student on the
   other's, in the cross-scan slots) can only be met by dropping dims 4 .. 7: the cross-scan margin rises where the plain run's does not ---- */
enum { XH = 4 };   /* the content dims whose look differs between the scans: RC - XH .. RC - 1 */
static void place2(float *r5, float *r3, const int scan[2])
{
    float u[RC], w[NC][RC];
    for (int k = 0; k < RC; k++) u[k] = (float)gr();
    for (int j = 0; j < NC; j++) for (int k = 0; k < RC; k++) w[j][k] = (float)gr();
    for (int v = 0; v < 2; v++) {
        float nu[RD - RC];
        const float sg = scan[v] ? -1.f : 1.f;
        for (int k = 0; k < RD - RC; k++) nu[k] = (float)gr();
        for (int k = 0; k < RD; k++) r5[v * RD + k] = k < RC ? (k >= RC - XH ? sg : 1.f) * u[k] : nu[k - RC];
        for (int j = 0; j < NC; j++)
            for (int k = 0; k < RD; k++) r3[(v * NC + j) * RD + k] = k < RC ? (k >= RC - XH ? sg : 1.f) * w[j][k] : nu[k - RC];
    }
}
/* pairs 0: plain two-view only; 1: also PB pair places a step. res: cross-scan margin global / dense at the start and the end, the
   same-scan margins at the end, the last read's cross-scan dense loss and agreement (pairs only) */
static void xscan_run(int gpu, int pairs, int steps, double res[8])
{
    ssl_cfg c = ssl_defaults();
    c.cg = 32; c.cd = 16; c.hid = 64; c.emb = 32; c.kg = 64; c.kd = 64;
    c.max_slot = 4 * PB; c.max_tok = 8; c.max_row = 4 * PB * NC; c.queue = 64; c.tt_steps = steps / 2;
    c.rel = 0;
    c.dq = 4 * c.max_row; c.dq_from = 100;
    ssl *s = ssl_open(&c, gpu, 17);
    lbb b;
    lbb_new(&b, &c, 23);
    static float ex5[EV * 2 * RD], ex3[EV * 2 * NC * RD], es5[EV * 2 * RD], es3[EV * 2 * NC * RD], r5[2 * PB * 2 * RD], r3[2 * PB * 2 * NC * RD];
    float *t5 = malloc(c.cg * 4), *g5 = malloc(c.cg * 4), *t3 = malloc(NC * c.cd * 4), *g3 = malloc(NC * c.cd * 4);
    float *d5 = t5, *dg5 = g5, *d3 = t3, *dg3 = g3;
    if (gpu >= 0) { d5 = dnew(c.cg * 4); dg5 = dnew(c.cg * 4); d3 = dnew(NC * c.cd * 4); dg3 = dnew(NC * c.cd * 4); }
    rs = 777;
    const int x01[2] = {0, 1}, s00[2] = {0, 0};
    for (int p = 0; p < EV; p++) { place2(ex5 + p * 2 * RD, ex3 + p * 2 * NC * RD, x01); place2(es5 + p * 2 * RD, es3 + p * 2 * NC * RD, s00); }
    const int n5[3] = {1, 1, 1}, box[1][6] = {{0, 0, 0, 1, 1, 1}};
    int32_t id[NC], row[NC];
    for (int j = 0; j < NC; j++) id[j] = j;
    double sa, so;
    converge(s, &b, 0, ex5, ex3, &sa, &so); res[0] = sa - so;
    converge(s, &b, 1, ex5, ex3, &sa, &so); res[1] = sa - so;
    const int np = PB * (pairs ? 2 : 1);   /* places a step: PB plain, then PB pairs */
    for (int t = 0; t < steps; t++) {
        for (int p = 0; p < np; p++) {
            int sc[2];
            if (p < PB) sc[0] = sc[1] = (int)((ur() + 0.5) * 2) & 1;
            else sc[0] = 0, sc[1] = 1;
            place2(r5 + p * 2 * RD, r3 + p * 2 * NC * RD, sc);
        }
        ssl_begin(s, (uint64_t)t, 2 * np, 2 * PB);
        for (int a = 0; a < 2 * np; a++) {
            lbb_fwd(&b, 0, 1, r5 + a * RD, 1, t5);
            if (gpu >= 0) gpu_up(d5, t5, c.cg * 4);
            ssl_teacher_global(s, d5, nullptr, n5, box, 1, a);
            lbb_fwd(&b, 1, 1, r3 + a * NC * RD, NC, t3);
            if (gpu >= 0) gpu_up(d3, t3, NC * c.cd * 4);
            ssl_teacher_dense(s, d3, id, NC, a * NC);
        }
        ssl_teacher_end(s);
        for (int a = 0; a < 2 * np; a++) {
            const int pr = a >= 2 * PB;
            if (pr) ssl_student_slots(s, SSL_XGLOBAL, SSL_XDENSE);
            const ssl_tok tok = {{0, 0, 0, 1, 1, 1}, {a ^ 1, -1}, a / 2, !pr};   /* KoLeo on the plain globals only */
            lbb_fwd(&b, 0, 0, r5 + a * RD, 1, t5);
            if (gpu >= 0) gpu_up(d5, t5, c.cg * 4);
            ssl_student_global(s, d5, nullptr, n5, &tok, 1, dg5);
            if (gpu >= 0) gpu_down(g5, dg5, c.cg * 4);
            lbb_bwd(&b, 0, r5 + a * RD, 1, g5);
            for (int j = 0; j < NC; j++) row[j] = (a ^ 1) * NC + j;
            lbb_fwd(&b, 1, 0, r3 + a * NC * RD, NC, t3);
            if (gpu >= 0) gpu_up(d3, t3, NC * c.cd * 4);
            ssl_student_dense(s, d3, NC, id, row, NC, dg3);
            if (gpu >= 0) gpu_down(g3, dg3, NC * c.cd * 4);
            lbb_bwd(&b, 1, r3 + a * NC * RD, NC, g3);
            if (pr) ssl_student_slots(s, SSL_GLOBAL, SSL_DENSE);
        }
        if (!ssl_apply(s)) { printf("  step %d: non-finite head gradient\n", t); break; }
        lbb_step(&b, 1e-3f, c.ema);
        if ((t + 1) % 200 == 0) {
            ssl_mon m;
            ssl_monitor(s, &m);
            double sg, og, sd, od, ssg, osg, ssd, osd;
            converge(s, &b, 0, ex5, ex3, &sg, &og); converge(s, &b, 1, ex5, ex3, &sd, &od);
            converge(s, &b, 0, es5, es3, &ssg, &osg); converge(s, &b, 1, es5, es3, &ssd, &osd);
            printf("    %s, step %4d: cross-scan margin global %.3f dense %.3f; same-scan margin global %.3f dense %.3f; cross-scan loss global %.3f dense %.3f, agreement %.2f; "
                   "usage entropy dense %.2f of %.2f; scales global %.3g / %.3g, dense %.3g / %.3g; trip %d\n",
                   pairs ? "with pairs" : "plain", t + 1, sg - og, sd - od, ssg - osg, ssd - osd, m.loss[4], m.loss[5], m.agree_x, m.ent_d, m.ent_d_max,
                   m.scale[SSL_GLOBAL], m.scale[SSL_XGLOBAL], m.scale[SSL_DENSE], m.scale[SSL_XDENSE], m.trip);
            res[2] = sg - og; res[3] = sd - od; res[4] = ssg - osg; res[5] = ssd - osd; res[6] = m.loss[5]; res[7] = m.trip;
        }
    }
    if (gpu >= 0) { GPU_CK(cudaFree(d5)); GPU_CK(cudaFree(dg5)); GPU_CK(cudaFree(d3)); GPU_CK(cudaFree(dg3)); }
    free(t5); free(g5); free(t3); free(g3);
    lbb_free(&b);
    ssl_close(s);
}
static int xscan_check(int gpu)
{
    int bad = 0;
    double a[8], p[8];
    xscan_run(gpu, 0, 1000, a);
    xscan_run(gpu, 1, 1000, p);
    printf("  cross-scan margin (same place across the two scans minus other places), global / dense: plain %.3f / %.3f -> %.3f / %.3f, with pairs %.3f / %.3f -> %.3f / %.3f; "
           "same-scan margin at the end: plain %.3f / %.3f, with pairs %.3f / %.3f\n", a[0], a[1], a[2], a[3], p[0], p[1], p[2], p[3], a[4], a[5], p[4], p[5]);
    CHECK(p[3] > a[3] + 0.2 && p[2] > a[2] + 0.1, "the pairs do not raise the cross-scan margin");
    CHECK(p[4] > a[4] - 0.1 && p[5] > a[5] - 0.1, "the pairs cost the same-scan margin");
    CHECK(!((int)p[7] & 7) && !((int)a[7] & 7), "a collapse monitor tripped (plain %d, pairs %d)", (int)a[7], (int)p[7]);
    return bad;
}
static int test_sslxscan(void) { return xscan_check(-1); }
ULTRA_TEST(sslxscan);

/* ---- the device against the reference ---- */
static double rel(const float *a, const float *b, size_t n)   /* |a - b| / |b| (L2) */
{
    double d = 0, q = 0;
    for (size_t i = 0; i < n; i++) { const double x = (double)a[i] - b[i]; d += x * x; q += (double)b[i] * b[i]; }
    return q > 0 ? sqrt(d / q) : sqrt(d);
}
static int test_gssl(void)
{
    GPU_TEST_DEV(dev);
    int bad = 0;
    GPU_CK(cudaSetDevice(dev));
    ssl_cfg c = small();
    c.cg = 64; c.cd = 32; c.hid = 128; c.emb = 64; c.kg = 256; c.kd = 96; c.queue = 16; c.balance = 1; c.dq = 80; c.dq_from = 0;
    ssl *h = ssl_open(&c, -1, 5), *g = ssl_open(&c, dev, 5);
    scene q = scene_new(&c, 41, 1.0);
    const size_t n5 = V5 * c.cg, n3 = V3 * c.cd, np = ssl_np(h);
    /* parameters away from the initialisation, a teacher that is not the student; the same on both sides */
    rs = 61;
    float *ph = ssl_params(h), *th = ssl_teacher(h);
    for (size_t i = 0; i < np; i++) { ph[i] = (float)((double)ph[i] * 6 + 0.02 * ur()); th[i] = ph[i] + (float)(0.02 * ur()); }
    memcpy(ssl_params(g), ph, np * 4); memcpy(ssl_teacher(g), th, np * 4);
    for (int i = 0; i < c.dq; i++) {   /* a full dense queue of random unit embeddings: Sinkhorn runs over the step's rows and these */
        double a = 0, v[64];
        for (int e = 0; e < c.emb; e++) { v[e] = gr(); a += v[e] * v[e]; }
        for (int e = 0; e < c.emb; e++) h->dqz[(size_t)i * c.emb + e] = g->dqz[(size_t)i * c.emb + e] = (float)(v[e] / sqrt(a));
    }
    h->dqn = g->dqn = c.dq;
    ssl_sync(g);
    fill_queue(h, 5, 9); fill_queue(g, 5, 9);
    float *d5 = dput(q.tap5, n5 * 4), *d3 = dput(q.tap3, n3 * 4), *dt5 = dput(q.ttap5, n5 * 4), *dt3 = dput(q.ttap3, n3 * 4), *dg5 = dnew(n5 * 4), *dg3 = dnew(n3 * 4);
    uint8_t *dmk = dput(q.mk5, V5);
    float *g5 = malloc(n5 * 4), *g3 = malloc(n3 * 4), *Qh = malloc((size_t)NR * c.kd * 4), *Qg = malloc((size_t)NR * c.kd * 4), *Gh = malloc(np * 4);
    enum { V = 4096 };
    float *lg = malloc(SSL_BINS * V * 4), *mh = malloc(SSL_BINS * V * 4), *mg = malloc(SSL_BINS * V * 4);
    uint8_t *tg = malloc(V), *mk = malloc(V);
    rs = 15;
    for (int v = 0; v < V; v++) { tg[v] = v % 13 ? (uint8_t)(1 + (int)((ur() + 0.5) * 254)) : 0; mk[v] = v % 3 != 1; }
    for (int i = 0; i < SSL_BINS * V; i++) lg[i] = (float)(2 * gr());
    float *dlg = dput(lg, SSL_BINS * V * 4), *dmg = dnew(SSL_BINS * V * 4);
    uint8_t *dtg = dput(tg, V), *dmm = dput(mk, V);
    uint8_t *ids = malloc(V);   /* MGM by crop: five ids */
    for (int v = 0; v < V; v++) ids[v] = (uint8_t)(v * 7 % 5 + 3);
    uint8_t *dids = dput(ids, V);
    ssl_mgm_ids(h, ids); ssl_mgm_ids(g, dids);
    double worst = 0, wl = 0;
    for (int t = 0; t < 3; t++) {
        /* host */
        ssl_begin(h, 2000 + t, 4, 3);
        ssl_teacher_global(h, q.ttap5, q.mk5, q.n5, q.box, 2, 0);
        ssl_teacher_dense(h, q.ttap3, q.tcell, NR, 0);
        ssl_teacher_end(h);
        const double lgh = ssl_student_global(h, q.tap5, q.mk5, q.n5, q.tok, NTOK, q.g5);
        const double ldh = ssl_student_dense(h, q.tap3, V3, q.cell, q.row, NR, q.g3);
        const double lmh = ssl_mgm(h, lg, tg, mk, V, mh, nullptr);
        ssl_targets(h, Qh);
        memcpy(Gh, ssl_grads(h), np * 4);
        /* device */
        ssl_begin(g, 2000 + t, 4, 3);
        ssl_teacher_global(g, dt5, dmk, q.n5, q.box, 2, 0);
        ssl_teacher_dense(g, dt3, q.tcell, NR, 0);
        ssl_teacher_end(g);
        const double lgg = ssl_student_global(g, d5, dmk, q.n5, q.tok, NTOK, dg5);
        const double ldg = ssl_student_dense(g, d3, V3, q.cell, q.row, NR, dg3);
        const double lmg = ssl_mgm(g, dlg, dtg, dmm, V, dmg, nullptr);
        ssl_targets(g, Qg);
        gpu_down(g5, dg5, n5 * 4); gpu_down(g3, dg3, n3 * 4); gpu_down(mg, dmg, SSL_BINS * V * 4);
        const float *Gg = ssl_grads(g);
        size_t o0[SSL_NT + 1], o1[SSL_NT + 1];
        ssl_lay(&c, 0, o0); ssl_lay(&c, 1, o1);
        double eG = 0;
        for (int k = 0; k < SSL_NT; k++) { eG = fmax(eG, rel(Gg + o0[k], Gh + o0[k], o0[k + 1] - o0[k])); eG = fmax(eG, rel(Gg + o1[k], Gh + o1[k], o1[k + 1] - o1[k])); }
        const double e[5] = {rel(Qg, Qh, (size_t)NR * c.kd), rel(g5, q.g5, n5), rel(g3, q.g3, n3), rel(mg, mh, SSL_BINS * V), eG};
        const double el = fmax(fmax(fabs(lgg - lgh) / fabs(lgh), fabs(ldg - ldh) / fabs(ldh)), fabs(lmg - lmh) / fabs(lmh));
        double zero = 0;
        for (int v = 0; v < V5; v++) if (q.mk5[v]) for (int k = 0; k < c.cg; k++) zero = fmax(zero, fabs((double)g5[v * c.cg + k]));
        printf("  step %d: losses global %.5f (host %.5f), dense %.5f (%.5f), MGM %.5f (%.5f); |dev - host| / |host|: dense targets %.1e, tap5 gradient %.1e, tap3 gradient %.1e, MGM gradient %.1e, head gradients (worst tensor) %.1e\n",
               t, lgg, lgh, ldg, ldh, lmg, lmh, e[0], e[1], e[2], e[3], e[4]);
        for (int k = 0; k < 5; k++) worst = fmax(worst, e[k]);
        wl = fmax(wl, el);
        CHECK(zero == 0, "the device's tap5 gradient is not zero at masked cells");
        if (!t) {   /* per-token read-out: the tokens' losses give the calls' returns; device against host per token within 3e-3, the fp16 operands' bound (one token, not a sum) */
            double th[2 * NTOK], tgd[2 * NTOK], dh[NR], dd[NR], sh[SSL_MAXID], ch[SSL_MAXID], sg[SSL_MAXID], cg[SSL_MAXID];
            const int nh = ssl_tok_losses(h, 0, th), ng = ssl_tok_losses(g, 0, tgd), mh2 = ssl_tok_losses(h, 1, dh), mg2 = ssl_tok_losses(g, 1, dd);
            ssl_mgm_id_sums(h, sh, ch); ssl_mgm_id_sums(g, sg, cg);
            double sd = 0, sk = 0, sdd = 0, ms = 0, mc = 0, et = 0, ed = 0, em = 0;
            for (int i = 0; i < nh; i++) { sd += th[2 * i]; sk += th[2 * i + 1]; et = fmax(et, fabs(tgd[2 * i] - th[2 * i]) / fmax(fabs(th[2 * i]), 1e-3)); et = fmax(et, fabs(tgd[2 * i + 1] - th[2 * i + 1]) / fmax(fabs(th[2 * i + 1]), 1e-3)); }
            for (int i = 0; i < mh2; i++) { sdd += dh[i]; ed = fmax(ed, fabs(dd[i] - dh[i]) / fabs(dh[i])); }
            int nid = 0;
            for (int i = 0; i < SSL_MAXID; i++) { ms += sh[i]; mc += ch[i]; nid += ch[i] > 0; if (ch[i] > 0) em = fmax(em, fabs(sg[i] - sh[i]) / sh[i] + fabs(cg[i] - ch[i])); }
            const double rg = sd / 4 + (double)c.w_koleo * sk / 3, rd = sdd / h->nrow, rm = ms / mc;
            printf("  per token: %d global tokens (DINO + KoLeo over npair / nkoleo %.9f, the call %.9f), %d dense (iBOT / rows %.9f, the call %.9f); MGM over %d ids %.9f (the call %.9f); "
                   "device against host per token: global %.1e, dense %.1e, MGM per id %.1e\n", nh, rg, lgh, mh2, rd, ldh, nid, rm, lmh, et, ed, em);
            CHECK(nh == NTOK && ng == NTOK && mh2 == NR && mg2 == NR && nid == 5 && fp_lt(fabs(rg - lgh), 1e-12 * fabs(lgh)) && fp_lt(fabs(rd - ldh), 1e-12 * ldh) &&
                  fp_lt(fabs(rm - lmh), 1e-12 * lmh) && fp_lt(et, 3e-3) && fp_lt(ed, 3e-3) && fp_lt(em, 1e-4), "the per-token / per-id losses are off");
        }
        const int ah = ssl_apply(h), ag = ssl_apply(g);
        CHECK(ah && ag, "a step was refused (host %d, device %d)", ah, ag);
    }
    {   /* the fp32 planes of the MGM gradient (and two further rows) packed into the MX4 logit gradient: the reference's bytes */
        const float sc[SSL_BINS + 2] = {3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0.5f, 7};
        float *pl = malloc((SSL_BINS + 2) * V * 4);
        memcpy(pl, mh, SSL_BINS * V * 4);
        for (int i = 0; i < 2 * V; i++) pl[SSL_BINS * V + i] = (float)(1e-3 * gr());
        float *dpl = dput(pl, (SSL_BINS + 2) * V * 4);
        uint8_t *zh = malloc(V * 17), *zg = malloc(V * 17), *dz = dnew(V * 17);
        ssl_gz_pack(h, pl, SSL_BINS + 2, sc, V, 0x1234567u, zh);
        ssl_gz_pack(g, dpl, SSL_BINS + 2, sc, V, 0x1234567u, dz);
        gpu_down(zg, dz, V * 17);
        size_t nd = 0;
        for (size_t i = 0; i < (size_t)V * 17; i++) nd += zh[i] != zg[i];
        float *dec = malloc(V * 32 * 4);
        ref_mxdec(zg, 32, V, dec);
        double num = 0, den = 0, hi = 0;   /* SR is unbiased: the mean of the decoded gradient against the planes' */
        for (int v = 0; v < V; v++) for (int k = 0; k < 32; k++) { const double x = k < SSL_BINS + 2 ? (double)pl[k * V + v] * sc[k] : 0; num += (double)dec[v * 32 + k] - x; den += fabs(x); if (k >= SSL_BINS + 2) hi = fmax(hi, fabs((double)dec[v * 32 + k])); }
        printf("  ssl_gz_pack (18 rows, %d voxels, SR): %zu of %zu bytes differ from the reference's; decoded sum off by %.1e of the planes' |sum|; rows >= 18: %.1e\n", (int)V, nd, (size_t)V * 17, fabs(num) / den, hi);
        /* measured on a PRO 4500 (3 runs, 2026-12-04): 0 bytes differ, the sum off by 4.4e-5: bounds 0.01 % of bytes and 1e-3 of the sum
           (a 2 % systematic bias in the decoded gradient passed the old 0.02) */
        CHECK(nd <= (size_t)V * 17 / 10000 && fabs(num) / den < 1e-3 && hi == 0, "ssl_gz_pack off the reference");
        GPU_CK(cudaFree(dpl)); GPU_CK(cudaFree(dz));
        free(pl); free(zh); free(zg); free(dec);
    }
    /* after three steps: masters, teacher, embeddings, the monitors, the checkpoint both ways */
    const double ep = rel(ssl_params(g), ssl_params(h), np), et = rel(ssl_teacher(g), ssl_teacher(h), np);
    const double eq = rel(g->dqz, h->dqz, (size_t)c.dq * c.emb);   /* ssl_params brought the device's ring down */
    printf("  dense queue (%d rows, used in all 3 steps) after 3 steps: position %d / %d, ring device / host %.1e\n", c.dq, g->dqpos, h->dqpos, eq);
    CHECK(g->dqpos == h->dqpos && g->dqn == h->dqn && fp_lt(eq, 5e-3), "the device's dense queue is off the reference's");
    float *zh = malloc((size_t)NR * c.emb * 4), *zg = malloc((size_t)NR * c.emb * 4);
    ssl_embed(h, 1, 0, q.tap3, NR, zh); ssl_embed(g, 1, 0, q.tap3, NR, zg);
    const double ez = rel(zg, zh, (size_t)NR * c.emb);
    ssl_mon mh_, mg_;
    ssl_monitor(h, &mh_); ssl_monitor(g, &mg_);
    printf("  after 3 steps: masters %.1e, teacher %.1e, embeddings %.1e; monitors device / host: emb std %.4f / %.4f, usage entropy dense %.4f / %.4f (targets %.4f / %.4f, per-row target entropy %.4f / %.4f), global %.4f / %.4f (targets %.4f / %.4f, per-row %.4f / %.4f), agreement %.3f / %.3f, nn %.4f / %.4f\n",
           ep, et, ez, mg_.emb_std, mh_.emb_std, mg_.ent_d, mh_.ent_d, mg_.ent_d_t, mh_.ent_d_t, mg_.tent_d, mh_.tent_d, mg_.ent_g, mh_.ent_g, mg_.ent_g_t, mh_.ent_g_t, mg_.tent_g, mh_.tent_g, mg_.agree, mh_.agree, mg_.koleo_nn, mh_.koleo_nn);
    /* fp16 operands in the products: about 1e-3 of a gradient (as the device optimiser's Newton-Schulz, gopt.h) */
    CHECK(fp_lt(worst, 1e-2) && fp_lt(wl, 1e-3), "the device is off the reference (worst tensor %.1e, worst loss %.1e)", worst, wl);
    CHECK(fp_lt(ep, 2e-2) && fp_lt(et, 1e-3) && fp_lt(ez, 5e-3), "after three steps the device's heads are off the reference's (masters %.1e, teacher %.1e, embeddings %.1e)", ep, et, ez);
    /* measured (PRO 4500, 3 runs): emb std equal to 4 decimals, entropies within 3e-4 nats: bounds 2e-4 and 5e-3 (were 1e-3 and 0.05) */
    CHECK(fabs(mg_.emb_std - mh_.emb_std) < 2e-4 && fabs(mg_.ent_d - mh_.ent_d) < 5e-3 && fabs(mg_.ent_d_t - mh_.ent_d_t) < 5e-3 && fabs(mg_.tent_d - mh_.tent_d) < 1e-3 * mh_.tent_d && fabs(mg_.tent_g - mh_.tent_g) < 1e-3 * (mh_.tent_g + 1e-9) && fabs(mg_.ent_g_t - mh_.ent_g_t) < 5e-3 && fabs(mg_.koleo_nn - mh_.koleo_nn) < 1e-3 && mg_.n_d == mh_.n_d, "the monitors differ");
    ckpt *ck = ckpt_new();
    ssl_save(g, ck);
    ssl *h2 = ssl_open(&c, -1, 99);
    ssl_load(h2, ck);
    const int same = !memcmp(ssl_params(h2), ssl_params(g), np * 4) && !memcmp(ssl_teacher(h2), ssl_teacher(g), np * 4) && h2->qn == g->qn && !memcmp(h2->queue, g->queue, (size_t)c.queue * c.emb * 4) &&
                     !memcmp(h2->cen, g->cen, (size_t)c.kg * 8) && h2->bt[0] == g->bt[0] && h2->dqn == g->dqn && h2->dqpos == g->dqpos &&
                     !memcmp(h2->dqz, g->dqz, (size_t)c.dq * c.emb * 4);
    CHECK(same, "a device checkpoint does not load into the reference");
    ckpt_free(ck);
    ssl_close(h2);
    printf("  device bytes of this configuration: %zu; a device checkpoint loads into the CPU reference: %s\n", ssl_bytes(&c), same ? "yes" : "NO");
    GPU_CK(cudaFree(d5)); GPU_CK(cudaFree(d3)); GPU_CK(cudaFree(dt5)); GPU_CK(cudaFree(dt3)); GPU_CK(cudaFree(dg5)); GPU_CK(cudaFree(dg3)); GPU_CK(cudaFree(dmk));
    GPU_CK(cudaFree(dlg)); GPU_CK(cudaFree(dmg)); GPU_CK(cudaFree(dtg)); GPU_CK(cudaFree(dmm)); GPU_CK(cudaFree(dids));
    free(ids);
    free(g5); free(g3); free(Qh); free(Qg); free(Gh); free(lg); free(mh); free(mg); free(tg); free(mk); free(zh); free(zg);
    scene_free(&q);
    ssl_close(h); ssl_close(g);
    return bad;
}
ULTRA_TEST(gssl);

/* the synthetic run on the device */
static int test_gsslrun(void)
{
    GPU_TEST_DEV(dev);
    int bad = 0;
    double r[6];
    GPU_CK(cudaSetDevice(dev));
    const double t0 = now();
    const int trip = synth_run(dev, 1, 400, 1, r);
    printf("  device, healthy configuration, 400 steps (%.1f s): margin global %.3f -> %.3f, dense %.3f -> %.3f; cos same place %.3f / %.3f; trip bits %d\n",
           now() - t0, r[0], r[2], r[1], r[3], r[4], r[5], trip);
    CHECK(r[2] > r[0] + 0.1 && r[3] > r[1] + 0.1 && r[4] > 0.8 && r[5] > 0.8, "two views of one place do not converge on the device");
    CHECK(!(trip & 7), "a collapse monitor tripped (bits %d)", trip);
    return bad;
}
ULTRA_TEST(gsslrun);
static int test_gsslgq(void) { GPU_TEST_DEV(dev); return gq_all(dev); }
ULTRA_TEST(gsslgq);
static int test_gsslrel(void)
{
    GPU_TEST_DEV(dev);
    int bad = 0;
    ssl_cfg c = small(), cr = c;
    cr.rel = 1;
    ssl *a = ssl_open(&cr, dev, 1), *b = ssl_open(&c, dev, 1), *z = ssl_open(&cr, dev, 1);
    scene q = scene_new(&c, 3, 1.0);
    float *d5 = dput(q.tap5, V5 * c.cg * 4), *d3 = dput(q.tap3, V3 * c.cd * 4), *dt5 = dput(q.ttap5, V5 * c.cg * 4), *dt3 = dput(q.ttap3, V3 * c.cd * 4);
    float *dg5 = dnew(V5 * c.cg * 4), *dg3 = dnew(V3 * c.cd * 4);
    uint8_t *dmk = dput(q.mk5, V5);
    /* rel_check's step on device buffers */
    const size_t np = ssl_np(a);
    float *p0 = malloc(np * 4);
    memcpy(p0, ssl_params(a), np * 4);
    const double r = 3e-4;
    ssl *sv[3] = {a, b, z};
    for (int k = 0; k < 3; k++) {
        ssl_begin(sv[k], 1000, 4, 3);
        ssl_teacher_global(sv[k], dt5, dmk, q.n5, q.box, 2, 0);
        ssl_teacher_dense(sv[k], dt3, q.tcell, NR, 0);
        ssl_teacher_end(sv[k]);
        ssl_student_global(sv[k], d5, dmk, q.n5, q.tok, NTOK, dg5);
        ssl_student_dense(sv[k], d3, V3, q.cell, q.row, NR, dg3);
        if (!k) ssl_rel(sv[k], r);
        ssl_apply(sv[k]);
    }
    const float *pa = ssl_params(a), *pb = ssl_params(b), *pz = ssl_params(z);
    double worst = 0, cosmin = 1;
    for (int h = 0; h < 2; h++) {
        size_t L[SSL_NT + 1];
        ssl_lay(&c, h, L);
        for (int k = 0; k < SSL_NT; k++) {
            const int rk = k == SSL_B1 || k == SSL_B2 || k == SSL_B3 ? k - 1 : k;
            double ssr = 0, ssd = 0, dot = 0, nb = 0;
            for (size_t i = L[rk]; i < L[rk + 1]; i++) ssr += (double)p0[i] * p0[i];
            for (size_t i = L[k]; i < L[k + 1]; i++) { const double da = (double)pa[i] - p0[i], db = (double)pb[i] - p0[i]; ssd += da * da; dot += da * db; nb += db * db; }
            const double want = r * sqrt(ssr / (double)(L[rk + 1] - L[rk])), got = sqrt(ssd / (double)(L[k + 1] - L[k]));
            worst = fmax(worst, fabs(got - want) / want);
            if (nb > 0) cosmin = fmin(cosmin, dot / sqrt(ssd * nb));
        }
    }
    int still = !memcmp(pz, p0, np * 4);
    ssl_mon mz;
    ssl_monitor(z, &mz);
    still &= mz.norel == 1;   /* the step without r is counted */
    printf("  device: r %.1e: worst |step RMS / (r x reference RMS) - 1| %.1e; cosine with the plain step >= %.6f; without r the heads %s\n", r, worst, cosmin, still ? "stay" : "MOVE");
    CHECK(fp_lt(worst, 1e-3) && cosmin > 0.999 && still, "device: the derived step is off");
    free(p0);
    GPU_CK(cudaFree(d5)); GPU_CK(cudaFree(d3)); GPU_CK(cudaFree(dt5)); GPU_CK(cudaFree(dt3)); GPU_CK(cudaFree(dg5)); GPU_CK(cudaFree(dg3)); GPU_CK(cudaFree(dmk));
    scene_free(&q);
    ssl_close(a); ssl_close(b); ssl_close(z);
    return bad;
}
ULTRA_TEST(gsslrel);
static int test_gsslhold(void) { GPU_TEST_DEV(dev); return hold_check(dev); }
ULTRA_TEST(gsslhold);
static int test_gsslxscan(void) { GPU_TEST_DEV(dev); return xscan_check(dev); }
ULTRA_TEST(gsslxscan);

/* ssl_rows_ce on the device: against the reference, and on the ink group {void, papyrus, ink} against setloss (elem.h), the
   baseline's kernel: the same loss, and its fp32 planes packed by ssl_gz_pack give setloss's MX4 bytes (same seed and key) */
static int test_gsslrce(void)
{
    GPU_TEST_DEV(dev);
    int bad = 0;
    gpu_open(dev, (size_t)1 << 24);   /* setloss's scratch */
    ssl_cfg c = small();
    ssl *h = ssl_open(&c, -1, 1), *g = ssl_open(&c, dev, 1);
    enum { V = 1 << 18 };
    float *lg = malloc(8 * (size_t)V * 4), *gh = malloc(8 * (size_t)V * 4), *gg = malloc(8 * (size_t)V * 4);
    uint8_t *set = malloc(V), *wt = malloc(V);
    float *dlg = dnew(8 * (size_t)V * 4), *dg = dnew(8 * (size_t)V * 4);
    uint8_t *dset = dnew(V), *dwt = dnew(V);
    double worst = 0, wl = 0;
    for (int nr = 3; nr <= 8; nr += 5) {
        rce_scene(nr, V, 5 + nr, lg, set, wt);
        gpu_up(dlg, lg, (size_t)nr * V * 4); gpu_up(dset, set, V); gpu_up(dwt, wt, V);
        const double Lh = ssl_rows_ce(h, 3, lg, nr, set, wt, V, gh, nullptr), Lg = ssl_rows_ce(g, 3, dlg, nr, dset, dwt, V, dg, nullptr);
        gpu_down(gg, dg, (size_t)nr * V * 4);
        const double e = rel(gg, gh, (size_t)nr * V), el = fabs(Lg - Lh) / Lh;
        printf("  %d rows, %d voxels: loss device %.7f, host %.7f; gradient |dev - host| / |host| %.1e\n", nr, (int)V, Lg, Lh, e);
        worst = fmax(worst, e); wl = fmax(wl, el);
    }
    CHECK(fp_lt(worst, 1e-5) && fp_lt(wl, 1e-5), "the device is off the reference (gradient %.1e, loss %.1e)", worst, wl);
    /* the ink group against setloss */
    rce_scene(3, V, 99, lg, set, wt);
    uint16_t *l16 = malloc(3 * (size_t)V * 2), *dl16 = dnew(3 * (size_t)V * 2);   /* setloss reads the net's fp16 planes: the same values for both */
    for (size_t i = 0; i < 3 * (size_t)V; i++) lg[i] = lg16_to_f32(l16[i] = lg16_from_f32(lg[i]));
    gpu_up(dl16, l16, 3 * (size_t)V * 2);
    gpu_up(dlg, lg, 3 * (size_t)V * 4); gpu_up(dset, set, V); gpu_up(dwt, wt, V);
    uint8_t *gz1 = dnew(V * 17), *gz2 = dnew(V * 17), *h1 = malloc(V * 17), *h2 = malloc(V * 17);
    const double Ls = setloss(dl16, dset, dwt, V, 0xabcdu, gz1);
    float sc[3];
    const double Lr = ssl_rows_ce(g, 3, dlg, 3, dset, dwt, V, dg, sc);
    const float one[3] = {1, 1, 1};
    ssl_gz_pack(g, dg, 3, one, V, 0xabcdu, gz2);
    gpu_down(h1, gz1, V * 17); gpu_down(h2, gz2, V * 17);
    size_t nd = 0;
    for (size_t i = 0; i < (size_t)V * 17; i++) nd += h1[i] != h2[i];
    printf("  ink group against setloss, %d voxels: loss %.7f / %.7f; MX4 gradient bytes differing %zu of %zu\n", (int)V, Lr, Ls, nd, (size_t)V * 17);
    CHECK(fp_lt(fabs(Lr - Ls), 1e-5 * Ls) && nd <= (size_t)V * 17 / 10000, "ssl_rows_ce is not setloss on the ink group");
    GPU_CK(cudaFree(dlg)); GPU_CK(cudaFree(dg)); GPU_CK(cudaFree(dset)); GPU_CK(cudaFree(dwt)); GPU_CK(cudaFree(gz1)); GPU_CK(cudaFree(gz2));
    free(lg); free(gh); free(gg); free(set); free(wt); free(h1); free(h2); free(l16); GPU_CK(cudaFree(dl16));
    ssl_close(h); ssl_close(g);
    gpu_close();
    return bad;
}
ULTRA_TEST(gsslrce);

/* ssl_head_rows on the device, through gnet's own forward and backward (gnet_fwd, gnet_logits, gnet_gz, gnet_bwd):
   K = 3 with the ink loss alone and the balancer off: dL/dP equals the CPU reference's (ref_grad, the same FP4 rounding) within 1e-9, and
   the plain step (setloss inside gnet_bwd) gives the same loss and, overall, the same direction (cosine >= 0.98) but not the same bytes:
   setloss's float gz and the host's double one fall on opposite sides of an SR or exponent boundary at a few voxels, and the FP4 backward
   turns each such voxel into fresh rounding noise in every conv behind it (2026-12-05 at s = 1/sqrt8: plain against SSL path rel 8.8e-2,
   cosine per conv 0.86 .. 1.00; SSL path against ref_grad 1.3e-12; at s = 0 the bytes happened to agree, which this test once required);
   K = 19 with MGM: the fused fp16 path's packed gz (ssl_head_rows16) against the CPU reference's ssl_head_rows on the same logits
   widened, and the step completes with gradient in the grey rows */
static int test_gsslrows(void)
{
    GPU_TEST_DEV(dev);
    int bad = 0;
    const int n[3] = {64, 64, 64};
    const size_t V = (size_t)n[0] * n[1] * n[2];
    uint8_t *ct = malloc(V), *set = malloc(V), *wt = malloc(V), *tg = malloc(V), *mk = malloc(V);
    uint64_t r = 9;
    for (size_t v = 0; v < V; v++) {
        const size_t z = v / ((size_t)n[1] * n[2]), y = v / n[2] % n[1], x = v % n[2];
        r = r * 6364136223846793005ull + 1442695040888963407ull;
        const int air = z < 8 && y < 16 && x < 16;   /* a skipped corner */
        ct[v] = air ? 0 : (uint8_t)(60 + (r >> 33) % 150 + 30 * sin(0.2 * (double)z));
        set[v] = (uint8_t)(1 + (r >> 20) % 7);
        wt[v] = (r >> 40) % 4 ? (uint8_t)((r >> 48) % 256) : 0;
        tg[v] = ct[v];
        mk[v] = (z / 8 + y / 8 + x / 8) % 3 == 0;
    }
    const uint64_t step = 3;
    ssl_cfg c = small();
    ssl *sd = ssl_open(&c, dev, 1), *sh = ssl_open(&c, -1, 1);
    /* K = 3 */
    ref *Q = ref_open_k(REF_FP4, 5, 0, 3);
    gnet *g = gnet_open(Q, dev);
    const double lp = gnet_grad(g, Q->p, ct, set, wt, n, step);
    double *gp = malloc(Q->np * 8);
    memcpy(gp, Q->g, Q->np * 8);
    uint8_t *dskip = dnew(V), *dtg = dput(tg, V), *dmk = dput(mk, V);
    gnet_fwd(g, Q->p, ct, set, wt, n, step, -1);
    gnet_tap_mask(g, 0, dskip);
    double L[2];
    ssl_head_rows16(sd, gnet_logits(g), 3, g->set, g->wt, nullptr, nullptr, dskip, V, mx_seed(Q->run, step, REF_NCONV, 1), gnet_gz(g), L);
    const double lb = gnet_bwd(g);
    const int gbad = Q->bad;
    double e = 0, nn = 0, ab = 0, aa = 0;
    for (size_t i = 0; i < Q->np; i++) { e += (Q->g[i] - gp[i]) * (Q->g[i] - gp[i]); nn += gp[i] * gp[i]; ab += Q->g[i] * gp[i]; aa += Q->g[i] * Q->g[i]; }
    const double cs = ab / sqrt(aa * nn);
    double *gs = malloc(Q->np * 8);
    memcpy(gs, Q->g, Q->np * 8);
    gnet_close(g);
    const double lr = ref_grad(Q, ct, set, wt, n, step);
    double er = 0, nr = 0;
    for (size_t i = 0; i < Q->np; i++) { er += (gs[i] - Q->g[i]) * (gs[i] - Q->g[i]); nr += Q->g[i] * Q->g[i]; }
    printf("  K = 3, %dx%dx%d, ink only, balancer off: loss %.9f (plain step %.9f, reference %.9f), gnet_bwd %g; dL/dP against the reference rel %.2e; "
           "against the plain step rel %.2e, cosine %.4f\n", n[0], n[1], n[2], L[0], lp, lr, lb, sqrt(er / nr), sqrt(e / nn), cs);
    CHECK(fp_lt(fabs(L[0] - lr), 1e-6 * lr) && fp_le(sqrt(er / nr), 1e-9) && !gbad && !Q->bad, "the SSL head path is not the reference at K = 3");
    CHECK(fp_lt(fabs(L[0] - lp), 1e-6 * lp) && lb == 0 && fp_le(0.98, cs), "the SSL head path and the plain step disagree beyond rounding noise at K = 3");
    free(gs);
    ref_close(Q);
    free(gp);
    /* K = 19, ink + MGM */
    Q = ref_open_k(REF_FP4, 5, 0, 19);
    g = gnet_open(Q, dev);
    gnet_fwd(g, Q->p, ct, set, wt, n, step, -1);
    gnet_tap_mask(g, 0, dskip);
    const size_t K = 19;
    float *hl = malloc(K * V * 4);
    uint8_t *hs = malloc(V), *hset = malloc(V), *hwt = malloc(V), *gzh = malloc(V * 17), *gzd = malloc(V * 17);
    const uint16_t *lgd = gnet_logits(g);   /* fp16 planes; the host reference gets them widened */
    uint16_t *h16 = malloc(K * V * 2);
    gpu_down(h16, lgd, K * V * 2); gpu_down(hs, dskip, V); gpu_down(hset, g->set, V); gpu_down(hwt, g->wt, V);
    for (size_t i = 0; i < K * V; i++) hl[i] = lg16_to_f32(h16[i]);
    free(h16);
    double Lh[2];
    const uint32_t seed = mx_seed(Q->run, step, REF_NCONV, 1);
    ssl_head_rows(sh, hl, (int)K, hset, hwt, tg, mk, hs, V, seed, gzh, Lh);
    ssl_head_rows16(sd, lgd, (int)K, g->set, g->wt, dtg, dmk, dskip, V, seed, gnet_gz(g), L);
    gpu_down(gzd, g->gz, V * 17);
    float *a = malloc(V * 32 * 4), *b = malloc(V * 32 * 4);
    ref_mxdec(gzd, 32, V, a); ref_mxdec(gzh, 32, V, b);
    double d2[2] = {0, 0}, b2[2] = {0, 0};
    size_t nsk = 0;
    for (size_t i = 0; i < V * 32; i++) {
        const int k = (int)(i % 32), grp = k >= 3;
        d2[grp] += ((double)a[i] - b[i]) * ((double)a[i] - b[i]); b2[grp] += (double)b[i] * b[i];
    }
    for (size_t v = 0; v < V; v++) nsk += hs[v] != 0;
    gnet_bwd(g);
    const refcv *h = &Q->cv[REF_HEAD];
    double gg = 0;
    for (size_t j = h->w + 3 * 27 * (size_t)h->ci; j < h->w + 19 * 27 * (size_t)h->ci; j++) gg += Q->g[j] * Q->g[j];
    int fin = 1;
    for (size_t i = 0; i < Q->np; i++) fin &= fp_isfinite(Q->g[i]);
    printf("  K = 19, ink + MGM (%zu skipped voxels): losses device %.7f / %.7f, host %.7f / %.7f; decoded gz device against host: ink rel %.1e, grey rel %.1e; "
           "the step: grey head rows' |dL/dW| %.3g, every gradient finite: %s\n",
           nsk, L[0], L[1], Lh[0], Lh[1], sqrt(d2[0] / b2[0]), sqrt(d2[1] / b2[1]), sqrt(gg), fin ? "yes" : "NO");
    CHECK(fp_lt(fabs(L[0] - Lh[0]), 1e-5 * Lh[0]) && fp_lt(fabs(L[1] - Lh[1]), 1e-5 * Lh[1]) && fp_lt(sqrt(d2[0] / b2[0]), 1e-2) &&
          fp_lt(sqrt(d2[1] / b2[1]), 1e-2) && fp_lt(0, gg) && fin && nsk > 0, "the device head rows are off the reference at K = 19");
    gnet_close(g);
    ref_close(Q);
    GPU_CK(cudaFree(dskip)); GPU_CK(cudaFree(dtg)); GPU_CK(cudaFree(dmk));
    free(hl); free(hs); free(hset); free(hwt); free(gzh); free(gzd); free(a); free(b);
    free(ct); free(set); free(wt); free(tg); free(mk);
    ssl_close(sd); ssl_close(sh);
    return bad;
}
ULTRA_TEST(gsslrows);

/* the spec's sizes on the device (192 / 128 -> 2048 -> 2048 -> 256, 4096 / 8192 prototypes, 16,384 dense tokens of one 256^3 arena's
   d_3 grid, one 224^3 crop's global token, MGM over 256^3): device memory and time per call, the losses near log K at the
   initialisation, Sinkhorn's sums at full size */
static int test_gsslfull(void)
{
    GPU_TEST_DEV(dev);
    int bad = 0;
    GPU_CK(cudaSetDevice(dev));
    size_t fr, tot;
    GPU_CK(cudaMemGetInfo(&fr, &tot));
    ssl_cfg c = ssl_defaults();
    c.dq_from = 0;   /* the dense queue (16,384 rows) is full after the first step and joins Sinkhorn in every timed step */
    c.rel = 0;
    enum { S5 = 8, S3 = 32, N = 16384 };
    const size_t v5 = S5 * S5 * S5, v3 = S3 * S3 * S3, V = (size_t)256 * 256 * 256, need = ssl_bytes(&c) + (v5 * c.cg + v3 * c.cd) * 16 + V * (SSL_BINS * 4 + 2);
    if (fr < need + ((size_t)256 << 20)) { printf("  skip: %zu MiB free on GPU %d, the test needs %zu\n", fr >> 20, dev, (need >> 20) + 256); return ULTRA_SKIP; }
    ssl *s = ssl_open(&c, dev, 1);
    rs = 3;
    float *h5 = malloc(v5 * c.cg * 4), *h3 = malloc(v3 * c.cd * 4);
    for (size_t i = 0; i < v5 * c.cg; i++) h5[i] = (float)gr();
    for (size_t i = 0; i < v3 * c.cd; i++) h3[i] = (float)gr();
    float *t5 = dput(h5, v5 * c.cg * 4), *t3 = dput(h3, v3 * c.cd * 4), *g5 = dnew(v5 * c.cg * 4), *g3 = dnew(v3 * c.cd * 4);
    for (size_t i = 0; i < v5 * c.cg; i++) h5[i] = (float)gr();
    for (size_t i = 0; i < v3 * c.cd; i++) h3[i] = (float)gr();
    float *s5 = dput(h5, v5 * c.cg * 4), *s3 = dput(h3, v3 * c.cd * 4);
    int32_t *cell = malloc(N * 4), *row = malloc(N * 4);
    for (int i = 0; i < N; i++) { cell[i] = (int32_t)(((size_t)i * 2 + 1) % v3); row[i] = (int32_t)(((size_t)i * 7919 + 13) % N); }
    const int n5[3] = {S5, S5, S5}, box[2][6] = {{0, 0, 0, 7, 7, 7}, {1, 1, 1, 7, 7, 7}};
    const ssl_tok tok[2] = {{{0, 0, 0, 7, 7, 7}, {1, -1}, 0, 1}, {{1, 1, 1, 7, 7, 7}, {0, -1}, 0, 1}};
    /* MGM's inputs: 16 planes of 256^3 */
    float *lg = dnew(V * SSL_BINS * 4);
    uint8_t *htg = malloc(V), *hmk = malloc(V);
    for (size_t v = 0; v < V; v++) { htg[v] = (uint8_t)(1 + (v * 2654435761u >> 24) % 255); hmk[v] = (v >> 14 & 3) == 1; }
    uint8_t *tg = dput(htg, V), *mk = dput(hmk, V);
    GPU_CK(cudaMemset(lg, 0, V * SSL_BINS * 4));
    double ms[6] = {0, 0, 0, 0, 0, 0}, lg_ = 0, ld_ = 0, lm_ = 0;
    enum { REP = 4 };
    float *Q = malloc((size_t)N * c.kd * 4);
    double rowe = 0, cole = 0;
    for (int t = 0; t < REP; t++) {   /* the first pass warms up; the others are timed */
        gpu_sync();
        double t0 = now();
        ssl_begin(s, (uint64_t)t, 2, 2);
        ssl_teacher_global(s, t5, nullptr, n5, box, 2, 0);
        ssl_teacher_dense(s, t3, cell, N, 0);
        ssl_teacher_end(s);
        gpu_sync();
        double t1 = now();
        if (t) ms[0] += 1e3 * (t1 - t0);
        lg_ = ssl_student_global(s, s5, nullptr, n5, tok, 2, g5);
        gpu_sync();
        t0 = now();
        if (t) ms[1] += 1e3 * (t0 - t1);
        ld_ = ssl_student_dense(s, s3, v3, cell, row, N, g3);
        gpu_sync();
        t1 = now();
        if (t) ms[2] += 1e3 * (t1 - t0);
        lm_ = ssl_mgm(s, lg, tg, mk, V, lg, nullptr);
        gpu_sync();
        t0 = now();
        if (t) ms[3] += 1e3 * (t0 - t1);
        if (t == 1) { ssl_targets(s, Q); sksums(Q, N, c.kd, &rowe, &cole); gpu_sync(); t0 = now(); }
        const int ok = ssl_apply(s);
        gpu_sync();
        t1 = now();
        if (t) ms[4] += 1e3 * (t1 - t0);
        CHECK(ok, "step %d refused", t);
        GPU_CK(cudaMemset(lg, 0, V * SSL_BINS * 4));
    }
    for (int k = 0; k < 5; k++) { ms[k] /= REP - 1; ms[5] += ms[k]; }
    ssl_mon m;
    ssl_monitor(s, &m);
    ssl_cfg lo = c;   /* an MGM-only run still opens the heads: with the capacities at their minimum */
    lo.max_row = 16; lo.max_tok = lo.max_slot = 1; lo.dq = 0;
    printf("  heads %zu parameters; device memory %.2f GB (ssl_bytes; %d dense rows x %d prototypes); with max_row 16, max_tok 1, no dense queue (an MGM-only run) %.2f GB\n",
           ssl_np(s), (double)ssl_bytes(&c) / 1073741824.0, (int)N, c.kd, (double)ssl_bytes(&lo) / 1073741824.0);
    printf("  ms per call on GPU %d: teacher (2 global tokens + %d dense rows + Sinkhorn %d over them and %d queued rows) %.1f, student global (2 tokens) %.1f, student dense (%d tokens) %.1f, MGM 256^3 %.1f, apply %.1f; sum %.1f\n",
           dev, (int)N, c.sk_iters, c.dq, ms[0], ms[1], (int)N, ms[2], ms[3], ms[4], ms[5]);
    printf("  last step: loss global %.4f, dense %.4f (log K = %.4f), MGM %.4f (log 16 = %.4f); Sinkhorn at full size with the queue: worst |token sum - 1| %.1e, worst |the step's prototype mass x K / N - 1| %.1e; usage entropy dense %.2f of %.2f, agreement %.4f\n",
           lg_, ld_, log((double)c.kd), lm_, log(16.0), rowe, cole, m.ent_d, m.ent_d_max, m.agree);
    CHECK(fp_isfinite(lg_) && fp_isfinite(ld_) && fp_lt(fabs(lm_ - log(16.0)), 1e-3), "losses off");
    /* Q is stored as bf16 (ssl_head.cu qst): each entry carries a relative rounding of at most 2^-9, so a row of it sums to 1 within 2^-9 */
    CHECK(fp_lt(rowe, 0x1p-9), "a token's target does not sum to 1 within bf16's 2^-9 at full size (%.1e)", rowe);
    GPU_CK(cudaFree(t5)); GPU_CK(cudaFree(t3)); GPU_CK(cudaFree(g5)); GPU_CK(cudaFree(g3)); GPU_CK(cudaFree(s5)); GPU_CK(cudaFree(s3));
    GPU_CK(cudaFree(lg)); GPU_CK(cudaFree(tg)); GPU_CK(cudaFree(mk));
    free(h5); free(h3); free(cell); free(row); free(htg); free(hmk); free(Q);
    ssl_close(s);
    return bad;
}
ULTRA_TEST(gsslfull);

/* the CPU reference: save after two steps, load into heads of another seed, one more step on both: the same masters, teacher, queue,
   centre and balancer */
static int test_sslckpt(void)
{
    int bad = 0;
    ssl_cfg c = small();
    c.balance = 1; c.dq = 48; c.dq_from = 0;   /* the dense queue: full after two steps of 40 rows, used in the third */
    c.gq = 32;   /* the global queue: 2 rows a step, partly filled; it rides in the checkpoint (ssl_gq) */
    ssl *a = ssl_open(&c, -1, 1), *b = ssl_open(&c, -1, 2);
    scene q = scene_new(&c, 3, 1.0);
    for (int t = 0; t < 2; t++) { step_host(a, &q, 0, 4, 3); ssl_student_dense(a, q.tap3, V3, q.cell, q.row, NR, q.g3); ssl_apply(a); }
    ckpt *ck = ckpt_new();
    ssl_save(a, ck);
    ssl_load(b, ck);
    /* a checkpoint from before the slot list grew (8 slots): the same state with bv and bt cut to 8 entries each */
    ckpt *ck8 = ckpt_new();
    for (int i = 0; i < ck->nt; i++) {
        const ckpt_t *t = &ck->t[i];
        if (!strcmp(t->name, "ssl_opt")) { const float one[3] = {0}; ckpt_add(ck8, t->name, (int[]){3}, 1, one); continue; }   /* and one optimiser state of
                                                                                    another size: from before the per-head optimisers */
        if (strcmp(t->name, "ssl_state")) { ckpt_add(ck8, t->name, t->dim, t->nd, t->d); continue; }
        const double *w = (const double *)t->d;
        const size_t head = 5 + (size_t)c.kg, nd = t->n / 2, n8 = nd - 2 * (SSL_NL - 8);
        double *o = malloc(n8 * 8);
        memcpy(o, w, head * 8);
        memcpy(o + head, w + head, 8 * 8);                       /* bv, first 8 */
        memcpy(o + head + 8, w + head + SSL_NL, 8 * 8);          /* bt, first 8 */
        memcpy(o + head + 16, w + head + 2 * SSL_NL, (nd - head - 2 * SSL_NL) * 8);
        ckpt_add(ck8, t->name, (int[]){(int)(n8 * 2)}, 1, (const float *)o);
        free(o);
    }
    ssl *b8 = ssl_open(&c, -1, 3);
    ssl_load(b8, ck8);
    ckpt_free(ck8);
    ckpt_free(ck);
    double la[2], lb[2];
    la[0] = step_host(a, &q, 0, 4, 3); la[1] = ssl_student_dense(a, q.tap3, V3, q.cell, q.row, NR, q.g3); ssl_apply(a);
    lb[0] = step_host(b, &q, 0, 4, 3); lb[1] = ssl_student_dense(b, q.tap3, V3, q.cell, q.row, NR, q.g3); ssl_apply(b);
    double l8[2];
    l8[0] = step_host(b8, &q, 0, 4, 3); l8[1] = ssl_student_dense(b8, q.tap3, V3, q.cell, q.row, NR, q.g3); ssl_apply(b8);
    const int same = !memcmp(a->p, b->p, a->np * 4) && !memcmp(a->t, b->t, a->np * 4) && a->qn == b->qn && a->qpos == b->qpos &&
                     !memcmp(a->queue, b->queue, (size_t)c.queue * c.emb * 4) && !memcmp(a->cen, b->cen, (size_t)c.kg * 8) && !memcmp(a->bv, b->bv, sizeof a->bv) &&
                     a->dqn == b->dqn && a->dqpos == b->dqpos && !memcmp(a->dqz, b->dqz, (size_t)c.dq * c.emb * 4) &&
                     a->gqn == b->gqn && a->gqpos == b->gqpos && a->gqn > 0 && !memcmp(a->gqz, b->gqz, (size_t)c.gq * c.emb * 4);
    printf("  step 3 after save / load: losses %.6f %.6f against %.6f %.6f; state %s\n", lb[0], lb[1], la[0], la[1], same ? "identical" : "DIFFERS");
    CHECK(same && fp_lt(fabs(la[0] - lb[0]), 1e-12) && fp_lt(fabs(la[1] - lb[1]), 1e-12), "the heads do not continue from their checkpoint");
    const int same8 = !memcmp(a->bv, b8->bv, sizeof a->bv) && !memcmp(a->bt, b8->bt, sizeof a->bt);   /* (its optimisers start afresh: the masters part after the step) */
    printf("  an 8-slot checkpoint with one optimiser state over both heads (before the slot list grew to %d and the per-head optimisers): loads, step 3 losses %.6f %.6f; state %s\n", SSL_NL, l8[0], l8[1], same8 ? "identical" : "DIFFERS");
    CHECK(same8 && l8[0] == lb[0] && l8[1] == lb[1], "an 8-slot checkpoint does not load");
    ssl_close(b8);
    scene_free(&q);
    ssl_close(a); ssl_close(b);
    return bad;
}
ULTRA_TEST(sslckpt);

/* ---- fix round 3 (rev-ssl 5, 8, 9, 10) ---- */
/* the balancer's guards (rev-ssl 5): (a) a slot that skipped a step starts its EMA afresh, so a gradient 100 x the old one is balanced at once
   (without: about x 10 for the first step, decaying over a horizon); (b) the dense queue coming on does the same for the dense slot; (c) a slot
   fading 100 x (over 4000 steps) while the others stay keeps its fade instead of being scaled back to RMS 1; slots that fade together keep RMS 1 */
static int test_sslbalguard(void)
{
    int bad = 0;
    ssl_cfg c = small();
    c.balance = 1, c.bal_step = 0, c.bal_fade = 1;
    {   /* (a) */
        ssl *s = ssl_open(&c, -1, 4);
        for (int t = 0; t < 300; t++) { ssl_begin(s, (uint64_t)t, 1, 1); ssl_balance(s, 3, 1e-6 * 1000, 1000); }
        ssl_begin(s, 300, 1, 1);   /* a step without the slot */
        ssl_begin(s, 301, 1, 1);
        const double out = 0.1 * ssl_balance(s, 3, 1e-2 * 1000, 1000);
        printf("  (a) a slot back after a skipped step with 100 x its old RMS: balanced RMS %.3f (want 1)\n", out);
        CHECK(fabs(out - 1) < 0.05, "a slot back after a gap is not balanced afresh");
        ssl_close(s);
    }
    {   /* (b) */
        ssl_cfg d = c;
        d.dq = 16, d.dq_from = 100;
        ssl *s = ssl_open(&d, -1, 4);
        s->dqn = d.dq;   /* the queue is full: it joins at dq_from */
        double out = 0;
        for (int t = 0; t <= 100; t++) {
            ssl_begin(s, (uint64_t)t, 1, 1);
            const double r = t < 100 ? 1e-3 : 1e-1;
            out = r * ssl_balance(s, SSL_DENSE, r * r * 1000, 1000);
        }
        printf("  (b) the dense queue comes on at step 100 and the dense gradient grows 100 x: balanced RMS %.3f at once (want 1)\n", out);
        CHECK(fabs(out - 1) < 0.05, "the dense slot is not balanced afresh when its queue comes on");
        ssl_close(s);
    }
    for (int both = 0; both < 2; both++) {   /* (c) slot 5 fades 100 x over steps 200-4200 (both: slot 4 too); slots 3 (and 4) stay */
        ssl *s = ssl_open(&c, -1, 4);
        rs = 77;
        double o[3] = {};
        for (int t = 0; t < 4200; t++) {   /* a fade slow against the EMA's horizon (100 steps), which otherwise lags it by itself */
            ssl_begin(s, (uint64_t)t, 1, 1);
            const double fade = t < 200 ? 1 : pow(0.01, (t - 200) / 4000.0);
            for (int k = 0; k < 3; k++) {
                const double r = (k == 2 || (both && k == 1) ? fade : 1) * (1 + 0.2 * ur());
                o[k] = r * ssl_balance(s, 3 + k, r * r * 1000, 1000);
            }
        }
        printf("  (c) %s fade 100 x: balanced RMS at step 4200 slot 3 %.3f, slot 4 %.3f, slot 5 %.3f\n", both ? "slots 4 and 5" : "slot 5 alone", o[0], o[1], o[2]);
        if (!both) CHECK(o[2] < 0.1 && o[0] > 0.7 && o[0] < 1.4 && o[1] > 0.7 && o[1] < 1.4, "a slot fading alone is scaled back up (or the others are not at 1)");
        else CHECK(o[0] > 0.7 && o[0] < 1.4 && o[1] > 0.7 && o[1] < 1.4 && o[2] > 0.7 && o[2] < 1.4, "slots fading with the median are not kept at 1");
        ssl_close(s);
    }
    return bad;
}
ULTRA_TEST(sslbalguard);

/* the uninformative-target guard reads the student's loss as the mean over the read's steps (rev-ssl 9): 99 steps at 0.99 log K and a last
   one at 0.85 count as uninformative (the old single-step read did not); 99 at 0.85 and a last at 0.99 do not (the old read counted them) */
static int unmean_run(double most, double last)
{
    ssl_cfg c = small();
    ssl *s = ssl_open(&c, -1, 4);
    const double lk = log((double)c.kg);
    int un = 0;
    for (int r = 0; r < SSL_UN_READS; r++) {
        for (int t = 0; t < 100; t++) {
            ssl_begin(s, (uint64_t)(100 * r + t), 1, 1);
            s->loss[0] = (t < 99 ? most : last) * lk;
        }
        s->armed[0] = 1;
        s->ng = 100, s->th_g = 100 * 0.99 * lk, s->hg[0] = s->hgt[0] = 100;   /* targets near uniform */
        ssl_mon m;
        ssl_monitor(s, &m);
        un = m.un_g;
    }
    ssl_close(s);
    return un;
}
static int test_sslunmean(void)
{
    int bad = 0;
    const int a = unmean_run(0.99, 0.85), b = unmean_run(0.85, 0.99);
    printf("  student loss 0.99 log K but the read's last step 0.85: un_g %d (want %d); 0.85 but the last step 0.99: un_g %d (want 0)\n", a, (int)SSL_UN_READS, b);
    CHECK(a == SSL_UN_READS && b == 0, "the guard does not read the mean loss over the read");
    return bad;
}
ULTRA_TEST(sslunmean);

/* the guard's state and the balancer's peaks go through a checkpoint (rev-ssl 8): a resume mid-hold stays held */
static int test_sslguardckpt(void)
{
    int bad = 0;
    ssl_cfg c = small();
    ssl *a = ssl_open(&c, -1, 4), *b = ssl_open(&c, -1, 4);
    a->un_g = 3, a->un_d = 1, a->hreads[0] = 2, a->probe[1] = 1, a->lsum[0] = 7.5, a->lnum[0] = 3, a->bpk[3] = 0.25;
    ckpt *k = ckpt_new();
    ssl_save(a, k);
    ssl_load(b, k);
    const int same = b->un_g == 3 && b->un_d == 1 && b->hreads[0] == 2 && b->hreads[1] == 0 && b->probe[0] == 0 && b->probe[1] == 1 && b->lsum[0] == 7.5 &&
                     b->lnum[0] == 3 && b->bpk[3] == 0.25 && ssl_hold(b, 0);
    printf("  loaded: un_g %d, un_d %d, hreads %d %d, probe %d %d, global head held %d\n", b->un_g, b->un_d, b->hreads[0], b->hreads[1], b->probe[0], b->probe[1], ssl_hold(b, 0));
    CHECK(same, "the guard's state does not survive a checkpoint");
    ckpt_free(k);
    ssl_close(a), ssl_close(b);
    return bad;
}
ULTRA_TEST(sslguardckpt);

/* a crop pooled over no cell (rev-ssl 10): a teacher crop whose box is all skipped gives no target (the tokens naming it get no DINO from it,
   its row is not counted in the usage), and a student token pooled over no cell gets no DINO */
static void mark_box(uint8_t *mk, const int n5[3], const int b[6])
{
    for (int z = b[0]; z < b[0] + b[3]; z++)
        for (int y = b[1]; y < b[1] + b[4]; y++)
            for (int x = b[2]; x < b[2] + b[5]; x++) mk[(z * n5[1] + y) * n5[2] + x] = 1;
}
static int test_sslempty(void)
{
    int bad = 0;
    ssl_cfg c = small();
    ssl *s = ssl_open(&c, -1, 4);
    scene q = scene_new(&c, 13, 1.0);
    uint8_t mt[V5], ms[V5];
    memcpy(mt, q.mk5, V5), memcpy(ms, q.mk5, V5);
    mark_box(mt, q.n5, q.box[1]);       /* teacher slot 1: nothing */
    mark_box(ms, q.n5, q.tok[1].box);   /* student token 1: nothing */
    ssl_begin(s, 1000, 4, 3);
    ssl_teacher_global(s, q.ttap5, mt, q.n5, q.box, 2, 0);
    ssl_teacher_dense(s, q.ttap3, q.tcell, NR, 0);
    ssl_teacher_end(s);
    ssl_student_global(s, q.tap5, ms, q.n5, q.tok, NTOK, q.g5);
    printf("  teacher slots pooled: %d %d; targets counted %ld; DINO per token: %.4f (names the empty slot), %.4f (pooled nothing), %.4f (local, "
           "both slots)\n", s->gok[0], s->gok[1], s->ng, s->tokg[0], s->tokg[2], s->tokg[4]);
    CHECK(s->gok[0] && !s->gok[1] && s->ng == 1 && s->tokg[0] == 0 && s->tokg[2] == 0 && s->tokg[4] > 0, "an empty crop still gives or takes a target");
    scene_free(&q);
    ssl_close(s);
    return bad;
}
ULTRA_TEST(sslempty);

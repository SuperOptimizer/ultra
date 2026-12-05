/* ssl_rel.h: the relative-position head. The head is small (pairs x (2 cg -> hid -> hid -> 4)) and runs on the host in both paths; the
   device path (ssl_rel.cu) only pools the taps and spreads the token gradient back. */
#include "ssl_rel.h"
#include "ssl_rel_k.h"
#include "opt.h"
#include "ultra.h"
#include "fp.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BETA 0.99

srel_cfg srel_defaults(void) { return (srel_cfg){.cg = 192, .hid = 256, .lr = 1e-3f}; }

/* parameter layout: W1 [hid][2 cg], b1 [hid], W2 [hid][hid], b2 [hid], W3 [4][hid], b3 [4] */
static size_t np_of(const srel_cfg *c) { const size_t h = (size_t)c->hid; return h * 2 * c->cg + h + h * h + h + SREL_OUT * h + SREL_OUT; }
static double gauss(uint64_t *r)
{
    double w[2];
    for (int k = 0; k < 2; k++) {
        *r ^= *r << 13, *r ^= *r >> 7, *r ^= *r << 17;
        w[k] = ((*r >> 11) + 0.5) / 9007199254740992.0;
    }
    const double u = w[0], v = w[1];
    return sqrt(-2 * log(u)) * cos(6.283185307179586 * v);
}
srel *srel_open(const srel_cfg *c, int gpu, uint64_t seed)
{
    srel *q = calloc(1, sizeof *q);
    q->c = *c, q->gpu = gpu, q->np = np_of(c);
    q->p = calloc(q->np, 4), q->g = calloc(q->np, 4), q->ema = calloc(q->np, 4);
    /* He normal for the gelu layers (fan in), the output layer at 1 / sqrt(fan in): y starts at unit scale; biases 0 */
    uint64_t r = seed * 0x9E3779B97F4A7C15ull + 1;
    const int h = c->hid, ci = 2 * c->cg;
    float *w1 = q->p, *w2 = w1 + (size_t)h * ci + h, *w3 = w2 + (size_t)h * h + h;
    for (size_t i = 0; i < (size_t)h * ci; i++) w1[i] = (float)(gauss(&r) * sqrt(2.0 / ci));
    for (size_t i = 0; i < (size_t)h * h; i++) w2[i] = (float)(gauss(&r) * sqrt(2.0 / h));
    for (size_t i = 0; i < (size_t)SREL_OUT * h; i++) w3[i] = (float)(gauss(&r) * sqrt(1.0 / h));
    memcpy(q->ema, q->p, q->np * 4);
    const opt_seg seg = {.matrix = 0, .off = 0, .n = q->np};
    q->o = opt_open(0, &seg, 1, q->np, seed);
    opt_lr(q->o, c->lr);
    return q;
}
void srel_close(srel *q)
{
    if (!q) return;
    if (q->gpu >= 0) srelg_free(q);
    opt_close(q->o);
    free(q->p), free(q->g), free(q->ema), free(q->x), free(q->dx), free(q->cnt);
    free(q);
}
static void grow(srel *q, int np)
{
    if (np <= q->cap) return;
    q->cap = np;
    q->x = realloc(q->x, (size_t)np * 2 * q->c.cg * sizeof *q->x);
    q->dx = realloc(q->dx, (size_t)np * 2 * q->c.cg * sizeof *q->dx);
    q->cnt = realloc(q->cnt, (size_t)np * 2 * sizeof *q->cnt);
}
static int boxck(const int n5[3], const int *box)   /* -1 (a message) for a box outside the grid: the caller returns NAN, the run goes on */
{
    for (int a = 0; a < 3; a++)
        if (box[a] < 0 || box[3 + a] < 1 || box[a] + box[3 + a] > n5[a]) {
            fprintf(stderr, "srel: box %d %d %d + %d %d %d outside the level-5 grid %d %d %d\n", box[0], box[1], box[2], box[3], box[4], box[5], n5[0], n5[1], n5[2]);
            return -1;
        }
    return 0;
}
/* the CPU pool (ssl_head's: mean over the non-masked cells, double sums) */
static int pool(const float *tap, const uint8_t *mk, const int n5[3], const int *box, int C, float *x)
{
    double *s = calloc((size_t)C, 8);
    int cnt = 0;
    for (int z = box[0]; z < box[0] + box[3]; z++)
        for (int y = box[1]; y < box[1] + box[4]; y++)
            for (int xx = box[2]; xx < box[2] + box[5]; xx++) {
                const size_t v = ((size_t)z * n5[1] + y) * n5[2] + xx;
                if (mk && mk[v]) continue;
                for (int c = 0; c < C; c++) s[c] += tap[v * C + c];
                cnt++;
            }
    for (int c = 0; c < C; c++) x[c] = cnt ? (float)(s[c] / cnt) : 0.f;
    free(s);
    return cnt;
}
static void spread(float *gtap, const uint8_t *mk, const int n5[3], const int *box, int C, const float *dx, int cnt, float f)
{
    if (!cnt) return;
    for (int z = box[0]; z < box[0] + box[3]; z++)
        for (int y = box[1]; y < box[1] + box[4]; y++)
            for (int xx = box[2]; xx < box[2] + box[5]; xx++) {
                const size_t v = ((size_t)z * n5[1] + y) * n5[2] + xx;
                if (mk && mk[v]) continue;
                for (int c = 0; c < C; c++) gtap[v * C + c] += f * dx[c] / cnt;
            }
}
static double gelu(double x) { return 0.5 * x * (1 + erf(x * 0.7071067811865476)); }
static double dgelu(double x) { return 0.5 * (1 + erf(x * 0.7071067811865476)) + x * 0.3989422804014327 * exp(-0.5 * x * x); }
/* forward (and with dy, backward into q->g and dx) of one token pair: x [2 cg] -> y [4] */
static void head(const srel *q, const float *P, const float *x, double *y, const double *dy, float *g, float *dx)
{
    const int h = q->c.hid, ci = 2 * q->c.cg;
    const float *w1 = P, *b1 = w1 + (size_t)h * ci, *w2 = b1 + h, *b2 = w2 + (size_t)h * h, *w3 = b2 + h, *b3 = w3 + (size_t)SREL_OUT * h;
    double *a1 = malloc((size_t)h * 8 * 4), *h1 = a1 + h, *a2 = h1 + h, *h2 = a2 + h;
    for (int i = 0; i < h; i++) {
        double s = b1[i];
        for (int j = 0; j < ci; j++) s += (double)w1[(size_t)i * ci + j] * x[j];
        a1[i] = s, h1[i] = gelu(s);
    }
    for (int i = 0; i < h; i++) {
        double s = b2[i];
        for (int j = 0; j < h; j++) s += (double)w2[(size_t)i * h + j] * h1[j];
        a2[i] = s, h2[i] = gelu(s);
    }
    for (int k = 0; k < SREL_OUT; k++) {
        double s = b3[k];
        for (int j = 0; j < h; j++) s += (double)w3[(size_t)k * h + j] * h2[j];
        y[k] = s;
    }
    if (dy) {
        float *gw1 = g, *gb1 = gw1 + (size_t)h * ci, *gw2 = gb1 + h, *gb2 = gw2 + (size_t)h * h, *gw3 = gb2 + h, *gb3 = gw3 + (size_t)SREL_OUT * h;
        double *d2 = calloc((size_t)h * 2, 8), *d1 = d2 + h;
        for (int k = 0; k < SREL_OUT; k++) {
            gb3[k] += (float)dy[k];
            for (int j = 0; j < h; j++) gw3[(size_t)k * h + j] += (float)(dy[k] * h2[j]), d2[j] += dy[k] * w3[(size_t)k * h + j];
        }
        for (int j = 0; j < h; j++) d2[j] *= dgelu(a2[j]);
        for (int i = 0; i < h; i++) {
            gb2[i] += (float)d2[i];
            for (int j = 0; j < h; j++) gw2[(size_t)i * h + j] += (float)(d2[i] * h1[j]), d1[j] += d2[i] * w2[(size_t)i * h + j];
        }
        for (int j = 0; j < h; j++) d1[j] *= dgelu(a1[j]);
        for (int j = 0; j < ci; j++) dx[j] = 0;
        for (int i = 0; i < h; i++) {
            gb1[i] += (float)d1[i];
            for (int j = 0; j < ci; j++) gw1[(size_t)i * ci + j] += (float)(d1[i] * x[j]), dx[j] += (float)(d1[i] * w1[(size_t)i * ci + j]);
        }
        free(d2);
    }
    free(a1);
}
/* the tokens of np pairs into q->x [np][2 cg] (A then B), q->cnt */
static int tokens(srel *q, const float *tap5, const uint8_t *mk5, const int n5[3], const srel_pair *p, int np)
{
    const int C = q->c.cg;
    grow(q, np);
    for (int i = 0; i < np; i++) if (boxck(n5, p[i].a) || boxck(n5, p[i].b)) return -1;
    if (q->gpu >= 0) { srelg_pool(q, tap5, mk5, n5, p, np); return 0; }
    for (int i = 0; i < np; i++) {
        q->cnt[2 * i] = pool(tap5, mk5, n5, p[i].a, C, q->x + (size_t)i * 2 * C);
        q->cnt[2 * i + 1] = pool(tap5, mk5, n5, p[i].b, C, q->x + (size_t)i * 2 * C + C);
    }
    return 0;
}
/* the target variance per term (per component), its EMA (bias-corrected); nrm[t] = 1 / (n_t var_t) */
static void norms(srel *q, const srel_pair *p, int np, double nrm[SREL_NT], int upd)
{
    double s[SREL_NT] = {0}, s2[SREL_NT] = {0}, n[SREL_NT] = {0};
    for (int i = 0; i < np; i++) {
        if (!q->cnt[2 * i] || !q->cnt[2 * i + 1]) continue;
        for (int k = 0; k < 3; k++) s[0] += p[i].d[k], s2[0] += (double)p[i].d[k] * p[i].d[k];
        n[0] += 3;
        if (p[i].s >= 0) s[1] += p[i].s, s2[1] += (double)p[i].s * p[i].s, n[1] += 1;
    }
    for (int t = 0; t < SREL_NT; t++) {
        if (upd && n[t] > 1) {
            const double m = s[t] / n[t], v = fmax(s2[t] / n[t] - m * m, 0) * n[t] / (n[t] - 1);
            q->var[t] = BETA * q->var[t] + (1 - BETA) * v, q->nvar[t]++;
        }
        const double vh = q->nvar[t] ? q->var[t] / (1 - pow(BETA, (double)q->nvar[t])) : 0;
        nrm[t] = vh > 0 && n[t] > 0 ? 1 / (vh * (t == 0 ? n[t] / 3 : n[t])) : 0;
    }
}
/* the loss of the pairs at the tokens in q->x (B tokens of pair i taken from pair perm[i]); with grad: q->g, q->dx */
static double score(srel *q, const srel_pair *p, int np, const int *perm, const double nrm[SREL_NT], int grad, double *out)
{
    const int C = q->c.cg;
    double L[SREL_NT] = {0};
    float *x = malloc((size_t)2 * C * 4);
    if (grad) memset(q->dx, 0, (size_t)np * 2 * C * sizeof *q->dx);
    for (int i = 0; i < np; i++) {
        const int j = perm ? perm[i] : i;
        if (!q->cnt[2 * i] || !q->cnt[2 * j + 1]) continue;
        memcpy(x, q->x + (size_t)i * 2 * C, (size_t)C * 4);
        memcpy(x + C, q->x + (size_t)j * 2 * C + C, (size_t)C * 4);
        double y[SREL_OUT], dy[SREL_OUT] = {0};
        head(q, q->p, x, y, nullptr, nullptr, nullptr);
        for (int k = 0; k < 3; k++) {
            const double e = y[k] - p[i].d[k];
            L[0] += nrm[0] * e * e, dy[k] = 2 * nrm[0] * e;
        }
        if (p[i].s >= 0) {
            const double e = y[3] - p[i].s;
            L[1] += nrm[1] * e * e, dy[3] = 2 * nrm[1] * e;
        }
        if (grad) {
            float *dx = malloc((size_t)2 * C * 4);
            head(q, q->p, x, y, dy, q->g, dx);
            for (int c = 0; c < 2 * C; c++) q->dx[(size_t)i * 2 * C + c] += dx[c];
            free(dx);
        }
    }
    free(x);
    if (out) for (int t = 0; t < SREL_NT; t++) out[t] = L[t];
    return L[0] + L[1];
}
double srel_loss(srel *q, ssl *s, const float *tap5, const uint8_t *mk5, const int n5[3], const srel_pair *p, int np, float *gtap5, double *out)
{
    if (tokens(q, tap5, mk5, n5, p, np)) return NAN;
    double nrm[SREL_NT];
    norms(q, p, np, nrm, 1);
    const double loss = score(q, p, np, nullptr, nrm, 1, out);
    q->last[0] = out ? out[0] : 0, q->last[1] = out ? out[1] : 0;
    /* the token gradient's sum of squares over the tap elements it reaches: each pool's cells get dx / cnt */
    const int C = q->c.cg;
    double ss = 0;   /* (boxes of different pairs may overlap; their sum of squares is then a slight underestimate) */
    for (int i = 0; i < 2 * np; i++) {
        if (!q->cnt[i]) continue;
        double a = 0;
        for (int c = 0; c < C; c++) a += (double)q->dx[(size_t)i * C + c] * q->dx[(size_t)i * C + c];
        ss += a / q->cnt[i];
    }
    const float f = s ? ssl_balance(s, SSL_REL, ss, (size_t)n5[0] * n5[1] * n5[2] * C) : 1.f;
    if (q->gpu >= 0) srelg_spread(q, gtap5, mk5, n5, p, np, f);
    else
        for (int i = 0; i < np; i++) {
            spread(gtap5, mk5, n5, p[i].a, C, q->dx + (size_t)i * 2 * C, q->cnt[2 * i], f);
            spread(gtap5, mk5, n5, p[i].b, C, q->dx + (size_t)i * 2 * C + C, q->cnt[2 * i + 1], f);
        }
    return loss;
}
/* the shuffle control's partners: a rotation by one offset per call in 1..np-1 (a permutation, never the pair itself; one offset per pair
   was not a permutation: np 4, ev 0 gave 1 3 1 0) */
static void rotate(srel *q, int np, int *perm)
{
    const int off = 1 + (int)(q->ev++ % (unsigned)(np - 1));
    for (int i = 0; i < np; i++) perm[i] = (i + off) % np;
}
double srel_eval(srel *q, const float *tap5, const uint8_t *mk5, const int n5[3], const srel_pair *p, int np, int shuffle, double *out)
{
    if (tokens(q, tap5, mk5, n5, p, np)) return NAN;
    double nrm[SREL_NT];
    norms(q, p, np, nrm, 0);
    int *perm = nullptr;
    if (shuffle && np > 1) rotate(q, np, perm = malloc((size_t)np * sizeof *perm));
    const double l = score(q, p, np, perm, nrm, 0, out);
    free(perm);
    return l;
}
int srel_apply(srel *q)
{
    for (size_t i = 0; i < q->np; i++)
        if (!isfinite(q->g[i])) { memset(q->g, 0, q->np * 4); return 0; }
    opt_step(q->o, q->p, q->g, q->ema);
    memset(q->g, 0, q->np * 4);
    return 1;
}
int srel_crossings(const float *sdf, const uint8_t *D, const int n[3], const double a[3], const double b[3])
{
    const double L = sqrt((b[0] - a[0]) * (b[0] - a[0]) + (b[1] - a[1]) * (b[1] - a[1]) + (b[2] - a[2]) * (b[2] - a[2]));
    const int m = (int)ceil(2 * L);
    int ch = 0, prev = 0;
    for (int k = 0; k <= m; k++) {
        const double t = m ? (double)k / m : 0;
        long c[3];
        for (int d = 0; d < 3; d++) {
            c[d] = lrint(a[d] + t * (b[d] - a[d]));
            if (c[d] < 0 || c[d] >= n[d]) return -1;
        }
        const size_t v = ((size_t)c[0] * n[1] + c[1]) * n[2] + c[2];
        if (!D[v]) return -1;
        const int sg = sdf[v] > 0 ? 1 : -1;
        if (k && sg != prev) ch++;
        prev = sg;
    }
    return (ch + 1) / 2;
}
void srel_save(const srel *q, ckpt *c)
{
    ckpt_add(c, "srel_p", (int[]){(int)q->np}, 1, q->p);
    ckpt_add(c, "srel_ema", (int[]){(int)q->np}, 1, q->ema);
    const size_t no = opt_state(q->o, nullptr);
    float *b = calloc(no / 4 + 8, 4);
    opt_state(q->o, b);
    double *v = (double *)(b + no / 4);
    v[0] = q->var[0], v[1] = q->var[1];
    float nv[2] = {(float)q->nvar[0], (float)q->nvar[1]};
    ckpt_add(c, "srel_opt", (int[]){(int)(no / 4 + 4)}, 1, b);
    ckpt_add(c, "srel_nvar", (int[]){2}, 1, nv);
    free(b);
}
int srel_load(srel *q, const ckpt *c)
{
    const ckpt_t *p = ckpt_get(c, "srel_p"), *o = ckpt_get(c, "srel_opt"), *nv = ckpt_get(c, "srel_nvar"), *e = ckpt_get(c, "srel_ema");
    if (!p) return 0;
    if (p->n != q->np || !o || !nv) return fprintf(stderr, "srel_load: checkpoint head of another configuration\n"), -1;
    const size_t no = opt_state(q->o, nullptr);
    if (o->n != no / 4 + 4) return fprintf(stderr, "srel_load: optimiser state of another size\n"), -1;
    memcpy(q->p, p->d, q->np * 4);
    memcpy(q->ema, e && e->n == q->np ? e->d : p->d, q->np * 4);   /* checkpoints before srel_ema: the live weights */
    opt_restore(q->o, o->d, no);
    const double *v = (const double *)(o->d + no / 4);
    q->var[0] = v[0], q->var[1] = v[1], q->nvar[0] = (long)nv->d[0], q->nvar[1] = (long)nv->d[1];
    return 1;
}

/* rev2-views 6, 7: the shuffle is a permutation without fixed points; srel_save / srel_load carry the EMA head; a pair box outside the grid
   and a checkpoint of another configuration return errors (they exited) */
int test_srelstate(void)
{
    int bad = 0;
    srel_cfg sc = srel_defaults();
    srel *q = srel_open(&sc, -1, 3), *r = srel_open(&sc, -1, 4);
    for (int np = 2; np <= 7; np++)
        for (int call = 0; call < 12; call++) {
            int perm[7], seen[7] = {0};
            rotate(q, np, perm);
            for (int i = 0; i < np; i++) bad += perm[i] == i || perm[i] < 0 || perm[i] >= np || seen[perm[i]]++;
        }
    for (size_t i = 0; i < q->np; i++) q->p[i] = (float)(0.001 * (double)i), q->ema[i] = (float)(-0.002 * (double)i);
    ckpt *c = ckpt_new();
    srel_save(q, c);
    const int rc = srel_load(r, c);
    double de = 0;
    for (size_t i = 0; i < q->np; i++) de = fmax(de, fabs((double)r->ema[i] - q->ema[i]));
    bad += rc != 1 || de != 0;
    sc.hid = 128;
    srel *w = srel_open(&sc, -1, 5);
    const int rw = srel_load(w, c);
    bad += rw != -1;
    const int n5[3] = {4, 4, 4};
    float tap[64 * 192] = {0};
    srel_pair p = {{0, 0, 0, 2, 2, 2}, {3, 3, 3, 2, 2, 2}, {0, 0, 0}, -1};   /* b reaches 5 > 4 */
    const double l = srel_eval(q, tap, nullptr, n5, &p, 1, 0, nullptr);
    bad += fp_isfinite(l);
    printf("srelstate: shuffles are permutations without fixed points (np 2-7, 12 calls each); EMA after save / load off by %.1g; another "
           "configuration rc %d (-1); a box outside the grid scores %g (nan)\n", de, rw, l);
    ckpt_free(c), srel_close(q), srel_close(r), srel_close(w);
    return bad;
}
ULTRA_TEST(srelstate);

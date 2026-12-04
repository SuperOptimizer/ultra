/* The device memory plan of a GPU net call (gplan.h) */
#include "gplan.h"
#include "wgrad.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static size_t al(size_t b) { return (b + 255) & ~(size_t)255; }
static size_t vol(const int n[3]) { return (size_t)n[0] * n[1] * n[2]; }
static void grid(const int n[3], int l, int m[3]) { for (int k = 0; k < 3; k++) m[k] = n[k] >> l; }
size_t gplan_mxb(int C, const int n[3], int l) { int m[3]; grid(n, l, m); return al((size_t)C / 32 * vol(m) * 17); }
/* conv indices (NETSPEC "CPU reference"): e_la 2l, e_lb 2l + 1, u_l / d_la / d_lb 28 + 3 (4 - l) + 0 / 1 / 2 */
static int iu(int l) { return 28 + 3 * (4 - l); }
static int ida(int l) { return iu(l) + 1; }

size_t gplan_bytes(const ref *r, const gp_call *c, int k, int i)
{
    const int *n = c->n;
    const refcv *cv = r->cv;
    switch (k) {
    case GT_X: case GT_GZ: return gplan_mxb(32, n, 0);
    case GT_A: case GT_G: return gplan_mxb(cv[i].co, n, cv[i].lev);
    case GT_UU: return gplan_mxb(cv[iu(i)].co / 8, n, i);
    case GT_FOLD: return gplan_mxb(cv[2 * i].ci, n, i);
    case GT_LOGIT: return al((size_t)(c->train ? c->K : REF_K) * vol(n) * 2);   /* fp16 planes (lg16.h) */
    case GT_PROB: return al((size_t)REF_K * vol(n));
    case GT_GIN: return gplan_mxb(cv[i].kind == RK_EA ? cv[i].ci : cv[i].co, n, cv[i].lev);
    case GT_GS: return gplan_mxb(cv[ida(i)].co, n, i);
    case GT_GF: return gplan_mxb(cv[2 * (i + 1)].ci, n, i + 1);
    case GT_TG: return gplan_mxb(cv[ref_tap(r, i)].co, n, i);
    case GT_WS: { int m[3]; grid(n, cv[i].lev, m); return al(wgrad_ws(cv[i].ci, cv[i].co, m)); }
    }
    return 0;
}
const char *gplan_kind(int k)
{
    static const char *nm[GT_NK] = {"x", "a", "uu", "fold", "logit", "prob", "gz", "g", "gin", "gs", "gf", "tg", "ws"};
    return k >= 0 && k < GT_NK ? nm[k] : "?";
}

typedef struct {
    gplan *p;
    const ref *r;
    const gp_pol *pol;
    int cur[GT_NK][REF_NCONV + 1];   /* the live instance of each tensor, -1: none */
    int err;
} pctx;

static int newi(pctx *x, int k, int i)
{
    gplan *p = x->p;
    if (p->ni == GP_MAXI) { x->err = 1; return -1; }
    p->in[p->ni] = (gp_inst){k, i, gplan_bytes(x->r, &p->c, k, i), 0, -1, -1};
    return p->ni++;
}
static int emit(pctx *x, int op, int i, const int *in, int nin, const int *out, int nout)
{
    gplan *p = x->p;
    if (p->no == GP_MAXO || x->err) { x->err = 1; return -1; }
    gp_op *o = &p->op[p->no];
    *o = (gp_op){op, i, {-1, -1, -1, -1, -1, -1, -1, -1}, {-1, -1, -1, -1, -1, -1, -1, -1}};
    for (int k = 0; k < nin; k++) {
        o->in[k] = in[k];
        if (in[k] < 0) continue;
        gp_inst *t = &p->in[in[k]];
        if (t->t0 < 0) t->t0 = p->no;
        t->t1 = p->no;
    }
    for (int k = 0; k < nout; k++) {
        o->out[k] = out[k];
        if (out[k] < 0) continue;
        gp_inst *t = &p->in[out[k]];
        if (t->t0 < 0) t->t0 = p->no;
        t->t1 = p->no;
    }
    return p->no++;
}
/* the mode of a forward tensor */
static int mode(const pctx *x, int k, int i)
{
    if (k == GT_A) return x->pol->a[i];
    if (k == GT_UU) return x->pol->a[iu(i)];
    return GP_EACH;   /* x, fold: temporaries, built where they are read */
}
static int need(pctx *x, int k, int i);
/* an input of a producer: a tensor made only for that producer is dropped again after it unless it is computed again only once
   (GP_ONCE: kept to its last reader; fr: the list to drop) */
static int inp(pctx *x, int k, int i, int (*fr)[2], int *nf)
{
    if (x->cur[k][i] < 0) fr[*nf][0] = k, fr[*nf][1] = i, ++*nf;
    return need(x, k, i);
}
/* the producer of a forward tensor, its inputs as needed */
static int make(pctx *x, int k, int i)
{
    const refcv *cv = x->r->cv;
    int o = -1, fr[4][2], nf = 0;
    if (k == GT_X) {
        o = newi(x, GT_X, 0);
        emit(x, GO_X, 0, nullptr, 0, &o, 1);
    } else if (k == GT_FOLD) {
        const int a = inp(x, GT_A, 2 * i - 1, fr, &nf);
        o = newi(x, GT_FOLD, i);
        emit(x, GO_FOLD, i, &a, 1, &o, 1);
    } else if (k == GT_UU) {
        const int u = iu(i), a = inp(x, GT_A, cv[u].src, fr, &nf), t = newi(x, GT_A, u);
        emit(x, GO_FWD, u, &a, 1, &t, 1);
        o = newi(x, GT_UU, i);
        emit(x, GO_UNFOLD, i, &t, 1, &o, 1);
    } else if (k == GT_A) {
        const refcv *c = &cv[i];
        int in[3] = {-1, -1, -1};
        if (c->src < 0) in[0] = inp(x, GT_X, 0, fr, &nf);
        else if (c->kind == RK_EA) in[0] = inp(x, GT_FOLD, c->l, fr, &nf);
        else if (c->kind == RK_DA) in[0] = inp(x, GT_UU, c->l, fr, &nf), in[1] = inp(x, GT_A, 2 * c->l + 1, fr, &nf);
        else in[0] = inp(x, GT_A, c->src, fr, &nf);
        if (c->kind == RK_RB) in[2] = inp(x, GT_A, cv[i - 1].src, fr, &nf);
        o = newi(x, GT_A, i);
        emit(x, GO_FWD, i, in, 3, &o, 1);
    }
    for (int f = 0; f < nf; f++) if (mode(x, fr[f][0], fr[f][1]) != GP_ONCE) x->cur[fr[f][0]][fr[f][1]] = -1;
    x->cur[k][i] = o;
    return o;
}
static int need(pctx *x, int k, int i) { return x->cur[k][i] >= 0 ? x->cur[k][i] : make(x, k, i); }
/* drop the temporaries (and, at a step's end, the tensors computed again for that step only) */
static void drop(pctx *x, int each)
{
    x->cur[GT_X][0] = -1;
    for (int l = 0; l < 6; l++) x->cur[GT_FOLD][l] = -1;
    for (int i = 0; i < REF_HEAD && each; i++) {
        const refcv *c = &x->r->cv[i];
        if (c->kind == RK_U) { if (mode(x, GT_UU, c->l) >= each) x->cur[GT_UU][c->l] = -1; }
        else if (mode(x, GT_A, i) >= each) x->cur[GT_A][i] = -1;
    }
}

/* offsets: in a given order, each instance at the lowest offset free during its lifetime. Orders tried: largest first; longest
   lifetime first; earliest first (ties by size); the smallest peak is kept */
static thread_local gp_inst *sort_ctx;
static int cmp_size(const void *a, const void *b)
{
    const gp_inst *x = &sort_ctx[*(const int *)a], *y = &sort_ctx[*(const int *)b];
    if (x->bytes != y->bytes) return x->bytes > y->bytes ? -1 : 1;
    return x->t0 - y->t0;
}
static int cmp_span(const void *a, const void *b)
{
    const gp_inst *x = &sort_ctx[*(const int *)a], *y = &sort_ctx[*(const int *)b];
    if (x->t1 - x->t0 != y->t1 - y->t0) return (y->t1 - y->t0) - (x->t1 - x->t0);
    return x->bytes > y->bytes ? -1 : x->bytes < y->bytes;
}
static int cmp_t0(const void *a, const void *b)
{
    const gp_inst *x = &sort_ctx[*(const int *)a], *y = &sort_ctx[*(const int *)b];
    if (x->t0 != y->t0) return x->t0 - y->t0;
    return x->bytes > y->bytes ? -1 : x->bytes < y->bytes;
}
static int cmp_off(const void *a, const void *b)
{
    const gp_inst *x = &sort_ctx[*(const int *)a], *y = &sort_ctx[*(const int *)b];
    return x->off < y->off ? -1 : x->off > y->off;
}
static size_t place1(gplan *p, int (*cmp)(const void *, const void *), size_t *off)
{
    static thread_local int ord[GP_MAXI], ov[GP_MAXI];
    const int n = p->ni;
    for (int k = 0; k < n; k++) ord[k] = k;
    sort_ctx = p->in;
    qsort(ord, n, sizeof *ord, cmp);
    size_t peak = 0;
    for (int a = 0; a < n; a++) {
        gp_inst *t = &p->in[ord[a]];
        int no = 0;
        for (int b = 0; b < a; b++) {
            const gp_inst *u = &p->in[ord[b]];
            if (u->t0 <= t->t1 && t->t0 <= u->t1) ov[no++] = ord[b];
        }
        qsort(ov, no, sizeof *ov, cmp_off);
        size_t at = 0;
        for (int b = 0; b < no; b++) {
            const gp_inst *u = &p->in[ov[b]];
            if (u->off >= at + t->bytes) break;
            if (u->off + u->bytes > at) at = u->off + u->bytes;
        }
        t->off = at;
        if (at + t->bytes > peak) peak = at + t->bytes;
    }
    for (int k = 0; k < n; k++) off[k] = p->in[k].off;
    return peak;
}
static void place(gplan *p)
{
    static thread_local size_t off[GP_MAXI], best[GP_MAXI];
    int (*cmp[3])(const void *, const void *) = {cmp_size, cmp_span, cmp_t0};
    for (int k = 0; k < p->ni; k++) if (p->in[k].t0 < 0) p->in[k].t0 = p->in[k].t1 = 0;
    p->peak = 0;
    for (int c = 0; c < 3; c++) {
        const size_t pk = place1(p, cmp[c], off);
        if (!c || pk < p->peak) p->peak = pk, memcpy(best, off, p->ni * sizeof *off);
    }
    for (int k = 0; k < p->ni; k++) p->in[k].off = best[k];
}

static double fwd_cost(const ref *r, int i)
{
    const refcv *c = &r->cv[i];
    return 27.0 * c->ci * c->co / (double)((size_t)1 << 3 * c->lev);
}

int gplan_make(gplan *p, const ref *r, const gp_call *c, const gp_pol *pol)
{
    memset(p, 0, offsetof(gplan, in));
    p->c = *c;
    p->bound = -1;
    p->cost = 0;
    p->peak = 0;
    for (int l = 0; l < 6; l++) p->tap[l] = -1;
    pctx x = {.p = p, .r = r, .pol = pol};
    memset(x.cur, -1, sizeof x.cur);
    const int full = c->lev < 0, last = full ? REF_HEAD : ref_tap(r, c->lev), lo = full ? 0 : c->lev;
    /* the forward */
    for (int i = 0; i <= last; i++) {
        const refcv *cv = &r->cv[i];
        if (cv->kind == RK_U) make(&x, GT_UU, cv->l);
        else if (i == REF_HEAD) {
            const int u = need(&x, GT_A, cv->src), o = newi(&x, GT_LOGIT, 0);
            emit(&x, GO_FWD, i, &u, 1, &o, 1);
            x.cur[GT_LOGIT][0] = o;
        } else make(&x, GT_A, i);
        drop(&x, 0);
    }
    /* the features kept readable after the forward (gnet_tap) */
    int rd[8], nr = 0;
    for (int l = 0; l < 6; l++) {
        const int t = ref_tap(r, l);
        if (t <= last && (c->keep >> l & 1)) rd[nr++] = p->tap[l] = x.cur[GT_A][t];
    }
    if (!c->train) {
        if (full) {
            const int lg = x.cur[GT_LOGIT][0], pb = newi(&x, GT_PROB, 0);
            emit(&x, GO_PROBS, 0, &lg, 1, &pb, 1);
            rd[nr++] = pb;
        }
        p->bound = emit(&x, GO_END, 0, rd, nr, nullptr, 0);
    } else {
        int out[8], no = 0;
        if (full) {
            rd[nr++] = x.cur[GT_LOGIT][0];
            out[no++] = x.cur[GT_GZ][0] = newi(&x, GT_GZ, 0);
        }
        for (int l = 1; l < 6; l++)
            if (c->taps >> l & 1 && ref_tap(r, l) <= last) out[no++] = x.cur[GT_TG][l] = newi(&x, GT_TG, l);
        p->bound = emit(&x, GO_BOUND, 0, rd, nr, out, no);
        drop(&x, GP_ONCE);
        /* the backward: conv i's weight gradient and backward-data, from the gradient of its output */
        int prev = -1;
        for (int i = last; i >= 0; i--) {
            const refcv *cv = &r->cv[i];
            int gy = i == REF_HEAD ? x.cur[GT_GZ][0] : i == last ? x.cur[GT_TG][lo] : x.cur[GT_G][i];
            if (gy < 0) { fprintf(stderr, "gplan: no gradient for conv %d\n", i); return -1; }
            int u = -1, x1 = -1, res = -1;
            if (cv->src < 0) u = need(&x, GT_X, 0);
            else if (cv->kind == RK_EA) u = need(&x, GT_FOLD, cv->l);
            else if (cv->kind == RK_DA) u = need(&x, GT_UU, cv->l), x1 = need(&x, GT_A, 2 * cv->l + 1);
            else u = need(&x, GT_A, cv->src);
            const int ws = newi(&x, GT_WS, i), wi[3] = {gy, u, x1};
            emit(&x, GO_WG, i, wi, 3, &ws, 1);
            if (i) {
                if (cv->kind == RK_RA) res = prev;
                if (cv->kind == RK_EA && cv->l - 1 >= lo) {
                    const int gs = x.cur[GT_GS][cv->l - 1], gf = newi(&x, GT_GF, cv->l - 1);
                    emit(&x, GO_GFOLD, cv->l - 1, &gs, 1, &gf, 1);
                    res = gf;
                }
                if (cv->kind == RK_U && x.cur[GT_TG][cv->l + 1] >= 0) res = x.cur[GT_TG][cv->l + 1];
                const int bi[4] = {gy, u, x1, res};
                if (cv->kind == RK_EA) {
                    const int gi = newi(&x, GT_GIN, i), gq = newi(&x, GT_G, cv->src);
                    emit(&x, GO_BWD, i, bi, 4, &gi, 1);
                    emit(&x, GO_GUNF, i, &gi, 1, &gq, 1);
                    x.cur[GT_G][cv->src] = gq;
                } else if (cv->kind == RK_DA) {
                    const int go[2] = {newi(&x, GT_GIN, i), newi(&x, GT_GS, cv->l)}, gq = newi(&x, GT_G, i - 1);
                    emit(&x, GO_BWD, i, bi, 4, go, 2);
                    emit(&x, GO_GUPF, i, go, 1, &gq, 1);
                    x.cur[GT_GS][cv->l] = go[1];
                    x.cur[GT_G][i - 1] = gq;
                } else {
                    const int go = newi(&x, GT_G, cv->src);
                    emit(&x, GO_BWD, i, bi, 4, &go, 1);
                    x.cur[GT_G][cv->src] = go;
                }
            }
            prev = gy;
            drop(&x, GP_EACH);
        }
    }
    if (x.err) { fprintf(stderr, "gplan: more than %d instances or %d operations\n", GP_MAXI, GP_MAXO); return -1; }
    /* the forward convs the backward runs again */
    for (int k = p->bound + 1; k < p->no; k++)
        if (p->op[k].op == GO_FWD) p->cost += fwd_cost(r, p->op[k].i);
    place(p);
    p->live = 0;
    for (int t = 0; t < p->no; t++) {
        size_t b = 0;
        for (int k = 0; k < p->ni; k++) if (p->in[k].t0 <= t && t <= p->in[k].t1) b += p->in[k].bytes;
        if (b > p->live) p->live = b, p->tlive = t;
    }
    return 0;
}

/* groups of tensors that are dropped together: per level l the first conv's output, the up part and the decoder's first conv
   (ONCE: each is read by one backward conv), and the level's second outputs e_lb (EACH: read by d_la's and e_{l+1}a's backward,
   far apart) and d_lb (ONCE) */
enum { NGRP = 10 };
static void group(gp_pol *p, int g)
{
    const int l = g / 2;
    if (g % 2 == 0) {
        p->a[2 * l] = GP_ONCE;
        p->a[iu(l)] = GP_ONCE;
        p->a[ida(l)] = GP_ONCE;
    } else {
        p->a[2 * l] = GP_EACH;
        p->a[2 * l + 1] = GP_EACH;
        p->a[ida(l) + 1] = GP_ONCE;
    }
}
int gplan_ladder(const ref *r, const gp_call *c, const double *ms, gp_pol *rung, int maxr)
{
    static thread_local gplan P;
    if (maxr > GP_RUNGS) maxr = GP_RUNGS;
    memset(&rung[0], 0, sizeof rung[0]);
    if (gplan_make(&P, r, c, &rung[0])) return 0;
    size_t peak = P.peak;
    double cost = 0;
    int used = 0, nr = 1;
    while (nr < maxr) {
        int best = -1;
        double bq = 0, bc = 0;
        size_t bp = 0;
        for (int g = 0; g < NGRP; g++) {
            if (used >> g & 1) continue;
            gp_pol t = rung[nr - 1];
            group(&t, g);
            if (gplan_make(&P, r, c, &t)) continue;
            double cs = 0;
            for (int k = P.bound + 1; k < P.no; k++)
                if (P.op[k].op == GO_FWD) cs += ms ? ms[P.op[k].i] : fwd_cost(r, P.op[k].i);
            if (P.peak >= peak) continue;
            const double q = (double)(peak - P.peak) / (cs - cost > 0 ? cs - cost : 1e-9);
            if (best < 0 || q > bq) best = g, bq = q, bp = P.peak, bc = cs;
        }
        if (best < 0) break;
        rung[nr] = rung[nr - 1];
        group(&rung[nr], best);
        used |= 1 << best;
        peak = bp, cost = bc;
        nr++;
    }
    return nr;
}

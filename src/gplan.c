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
size_t gplan_sbb(int C, const int n[3], int l) { int m[3]; grid(n, l, m); return al((size_t)C * vol(m) * 2); }
/* conv indices (NETSPEC "CPU reference"): e_la 2l, e_lb 2l + 1, u_l / d_la / d_lb 28 + 3 (4 - l) + 0 / 1 / 2 */
static int iu(int l) { return 28 + 3 * (4 - l); }
static int ida(int l) { return iu(l) + 1; }

size_t gplan_bytes(const ref *r, const gp_call *c, int k, int i)
{
    const int *n = c->n;
    const refcv *cv = r->cv;
    switch (k) {
    case GT_X: case GT_GZ: return gplan_mxb(32, n, 0);
    case GT_A: return gplan_mxb(cv[i].co, n, cv[i].lev) + (ref_stream(r, i) >= 0 ? gplan_sbb(cv[i].co, n, cv[i].lev) : 0);
    case GT_G: return gplan_mxb(cv[i].co, n, cv[i].lev);
    case GT_UU: return gplan_mxb(cv[iu(i)].co / 8, n, i);
    case GT_FOLD: return gplan_mxb(cv[2 * i].ci, n, i);
    case GT_LOGIT: return al((size_t)(c->train ? c->K : REF_K) * vol(n) * 2);   /* fp16 planes (lg16.h) */
    case GT_PROB: return al((size_t)REF_K * vol(n));
    case GT_GIN: return gplan_mxb(cv[i].kind == RK_EA ? cv[i].ci : cv[i].co, n, cv[i].lev);
    case GT_GS: return gplan_mxb(cv[ida(i)].co, n, i);
    case GT_GF: return gplan_mxb(cv[2 * (i + 1)].ci, n, i + 1);
    case GT_TG: return gplan_mxb(cv[ref_tap(r, i)].co, n, i);
    case GT_WS: {
        int m[3];
        grid(n, cv[i].lev, m);
        size_t b = wgrad_ws(cv[i].ci, cv[i].co, m);
        for (int L = 1; c->wzr && L <= m[0]; L++) {   /* any range of output planes the call may count */
            const wgrad_glob gl = {0, 0, 0, L, 0};
            const size_t q = wgrad_ws_g(cv[i].ci, cv[i].co, m, &gl);
            b = q > b ? q : b;
        }
        return al(b);
    }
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
    uint8_t pf[GT_NK][REF_NCONV + 1];   /* fetched ahead for the next backward conv: survives one drop */
    uint8_t hset[REF_HEAD + 6];       /* GP_HOST tensors with a host copy */
    int it, lastit[GP_MAXI];           /* the forward's conv (-1: not in the forward); per instance the last conv of the forward that read it */
    const int *dl;                     /* per host key: the forward conv after which it goes to the host (-1: at the end of the forward) */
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
    *o = (gp_op){op, i, 0, -1, {-1, -1, -1, -1, -1, -1, -1, -1}, {-1, -1, -1, -1, -1, -1, -1, -1}};
    for (int k = 0; k < nin; k++) {
        o->in[k] = in[k];
        if (in[k] < 0) continue;
        gp_inst *t = &p->in[in[k]];
        if (t->t0 < 0) t->t0 = p->no;
        t->t1 = p->no;
        if (x->it >= 0) x->lastit[in[k]] = x->it;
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
    if (k == GT_A) return x->p->c.skip >> i & 1 ? GP_STORE : x->pol->a[i];   /* the caller's: kept */
    if (k == GT_UU) return x->pol->a[iu(i)];
    return GP_EACH;   /* x, fold: temporaries, built where they are read */
}
static int need(pctx *x, int k, int i);
/* an input of a producer: a tensor made only for that producer is dropped again after it unless it is computed again only once
   (GP_ONCE: kept to its last reader; fr: the list to drop) */
static int inp(pctx *x, int k, int i, int (*fr)[2], int *nf)
{
    if (x->cur[k][i] < 0 && !(k == GT_A && x->p->c.skip >> i & 1)) fr[*nf][0] = k, fr[*nf][1] = i, ++*nf;   /* the caller's stay */
    return need(x, k, i);
}
/* the producer of a forward tensor, its inputs as needed */
static int make(pctx *x, int k, int i)
{
    const refcv *cv = x->r->cv;
    int o = -1, fr[4][2], nf = 0;
    if ((k == GT_A || k == GT_UU) && mode(x, k, i) == GP_HOST && x->hset[gplan_key(k, i)]) {   /* back from the host */
        o = newi(x, k, i);
        emit(x, GO_H2D, gplan_key(k, i), nullptr, 0, &o, 1);
        x->p->hmove += x->p->in[o].bytes;
        x->cur[k][i] = o;
        return o;
    }
    if (k == GT_A && x->p->c.skip >> i & 1) {   /* the caller's */
        o = newi(x, GT_A, i);
        if (x->p->c.alias & 1) x->p->in[o].bytes = 0;
        emit(x, GO_IN, i, nullptr, 0, &o, 1);
        x->p->in[o].t0 = 0;   /* filled before the run: alive from its start */
        x->cur[k][i] = o;
        return o;
    }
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
/* a gradient the caller hands in (gp_call gin / gsin): filled before the run, alive from its start */
static int gin(pctx *x, int k, int i)
{
    if (x->cur[k][i] >= 0) return x->cur[k][i];
    const int o = newi(x, k, i);
    if (o < 0) return -1;
    if (x->p->c.alias & 2) x->p->in[o].bytes = 0;
    emit(x, GO_IN, i, nullptr, 0, &o, 1);
    x->p->in[o].t0 = 0;
    return x->cur[k][i] = o;
}
/* drop the temporaries (and, at a step's end, the tensors computed again for that step only) */
static void drop(pctx *x, int each)
{
    x->cur[GT_X][0] = -1;
    for (int l = 0; l < 6; l++) x->cur[GT_FOLD][l] = -1;
    for (int i = 0; i < REF_HEAD && each; i++) {
        const refcv *c = &x->r->cv[i];
        const int k = c->kind == RK_U ? GT_UU : GT_A, j = c->kind == RK_U ? c->l : i;
        if (x->pf[k][j]) x->pf[k][j] = 0;
        else if (mode(x, k, j) >= each) x->cur[k][j] = -1;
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

/* the forward tensors the backward conv i reads (a fold: the tensor it is folded from) */
static int direct(const ref *r, int i, int (*t)[2])
{
    const refcv *c = &r->cv[i];
    if (c->src < 0) return 0;
    if (c->kind == RK_EA) { t[0][0] = GT_A, t[0][1] = 2 * c->l - 1; return 1; }
    if (c->kind == RK_DA) { t[0][0] = GT_UU, t[0][1] = c->l, t[1][0] = GT_A, t[1][1] = 2 * c->l + 1; return 2; }
    t[0][0] = GT_A, t[0][1] = c->src;
    return 1;
}
static int make1(gplan *p, const ref *r, const gp_call *c, const gp_pol *pol, const int *dl, int *dlo)
{
    memset(p, 0, offsetof(gplan, in));
    p->c = *c;
    p->bound = -1;
    p->cost = 0;
    p->peak = 0;
    p->host = p->hmove = 0;
    for (int l = 0; l < 6; l++) p->tap[l] = -1;
    static thread_local pctx x;
    memset(&x, 0, sizeof x);
    x.p = p, x.r = r, x.pol = pol, x.dl = dl;
    memset(x.cur, -1, sizeof x.cur);
    memset(x.lastit, -1, sizeof x.lastit);
    /* full: the head (and in training the loss); last: the last conv the forward computes */
    const int full = c->lev < 0 && !(c->skip >> REF_HEAD & 1), lo = c->lev < 0 ? 0 : c->lev;
    int last = c->lev < 0 ? REF_HEAD : ref_tap(r, c->lev);
    while (last > 0 && c->skip >> last & 1) last--;
    /* the forward */
    for (int i = 0; i <= last; i++) {
        const refcv *cv = &r->cv[i];
        if (c->skip >> i & 1) continue;
        x.it = i;
        if (cv->kind == RK_U) make(&x, GT_UU, cv->l);
        else if (i == REF_HEAD) {
            const int u = need(&x, GT_A, cv->src), o = newi(&x, GT_LOGIT, 0);
            emit(&x, GO_FWD, i, &u, 1, &o, 1);
            x.cur[GT_LOGIT][0] = o;
        } else make(&x, GT_A, i);
        drop(&x, 0);
        x.it = -1;
        /* GP_HOST tensors whose last forward reader was this conv go to the host now (training) */
        for (int j = 0; j <= i && c->train && dl; j++) {
            const refcv *q = &r->cv[j];
            const int k = q->kind == RK_U ? GT_UU : GT_A, jj = q->kind == RK_U ? q->l : j, key = gplan_key(k, jj), d = x.cur[k][jj];
            if (j == REF_HEAD || mode(&x, k, jj) != GP_HOST || d < 0 || x.hset[key] || dl[key] != i) continue;
            emit(&x, GO_D2H, key, &d, 1, nullptr, 0);
            x.hset[key] = 1, x.cur[k][jj] = -1;
            p->hoff[key] = p->host;
            p->host += p->in[d].bytes;
        }
    }
    /* the first pass: when each GP_HOST tensor is last read by the forward */
    for (int j = 0; j < REF_HEAD + 6 && dlo; j++) dlo[j] = -1;
    for (int j = 0; j < REF_HEAD && dlo; j++) {
        const refcv *q = &r->cv[j];
        const int k = q->kind == RK_U ? GT_UU : GT_A, jj = q->kind == RK_U ? q->l : j, d = x.cur[k][jj];
        if (d >= 0 && mode(&x, k, jj) == GP_HOST) dlo[gplan_key(k, jj)] = x.lastit[d];
    }
    /* the features kept readable after the forward (gnet_tap) */
    int rd[16], nr = 0;
    for (int l = 0; l < 6; l++) {
        const int t = ref_tap(r, l);
        const int want = c->keep >> l & 1 && (!c->train || mode(&x, GT_A, t) == GP_STORE || c->taps >> l & 1 || l == c->lev);
        if (t <= last && want && x.cur[GT_A][t] < 0) {   /* a GP_HOST tap that already left: back for the caller */
            if (x.hset[gplan_key(GT_A, t)]) make(&x, GT_A, t);
        }
        if (t <= last && want && x.cur[GT_A][t] >= 0) rd[nr++] = p->tap[l] = x.cur[GT_A][t];
    }
    for (int j = 0; j < REF_HEAD; j++) if (c->out >> j & 1 && x.cur[GT_A][j] >= 0 && nr < 15) rd[nr++] = x.cur[GT_A][j];
    if (!c->train) {
        if (full && x.cur[GT_LOGIT][0] >= 0) {
            const int lg = x.cur[GT_LOGIT][0], pb = newi(&x, GT_PROB, 0);
            emit(&x, GO_PROBS, 0, &lg, 1, &pb, 1);
            rd[nr++] = pb;
        }
        p->bound = emit(&x, GO_END, 0, rd, nr, nullptr, 0);
    } else {
        /* GP_HOST tensors to the host: the forward is done with them */
        for (int i = 0; i < REF_HEAD && i <= last; i++) {
            const refcv *cv = &r->cv[i];
            const int k = cv->kind == RK_U ? GT_UU : GT_A, j = cv->kind == RK_U ? cv->l : i, d = x.cur[k][j];
            if (mode(&x, k, j) != GP_HOST || d < 0) continue;
            emit(&x, GO_D2H, gplan_key(k, j), &d, 1, nullptr, 0);
            x.hset[gplan_key(k, j)] = 1;
            p->hoff[gplan_key(k, j)] = p->host;
            p->host += p->in[d].bytes;
        }
        int out[8], no = 0;
        if (full) {
            rd[nr++] = x.cur[GT_LOGIT][0];
            out[no++] = x.cur[GT_GZ][0] = newi(&x, GT_GZ, 0);
        }
        for (int l = 1; l < 6; l++)
            if (c->taps >> l & 1 && ref_tap(r, l) <= last) out[no++] = x.cur[GT_TG][l] = newi(&x, GT_TG, l);
        p->bound = emit(&x, GO_BOUND, 0, rd, nr, out, no);
        drop(&x, GP_ONCE);
        for (int l = 0; l < 6; l++) if (c->gsin >> l & 1) gin(&x, GT_GS, l);
        /* the backward: conv i's weight gradient and backward-data, from the gradient of its output (convs the forward skipped or
           the call's nob are not run backward) */
        int prev = -1;
        for (int i = last; i >= 0; i--) {
            const refcv *cv = &r->cv[i];
            if ((c->skip | c->nob) >> i & 1) continue;
            int gy = c->gin >> i & 1 ? gin(&x, GT_G, i) : i == REF_HEAD ? x.cur[GT_GZ][0] : i == last ? x.cur[GT_TG][lo] : x.cur[GT_G][i];
            if (gy < 0) { fprintf(stderr, "gplan: no gradient for conv %d\n", i); return -1; }
            /* the host copies the next backward conv reads, fetched now so that the copy runs under this conv */
            if (i > 0 && !((c->skip | c->nob) >> (i - 1) & 1)) {
                int t[2][2];
                for (int q = 0, nq = direct(r, i - 1, t); q < nq; q++)
                    if (mode(&x, t[q][0], t[q][1]) == GP_HOST && x.cur[t[q][0]][t[q][1]] < 0 && x.hset[gplan_key(t[q][0], t[q][1])])
                        make(&x, t[q][0], t[q][1]), x.pf[t[q][0]][t[q][1]] = 1;
            }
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
                } else if (cv->kind == RK_DA && pol->split[cv->l]) {   /* the skip part first: e_lb's reader is done before the up part */
                    const int gs = newi(&x, GT_GS, cv->l), b2[4] = {gy, -1, x1, -1};
                    emit(&x, GO_BWD, i, b2, 4, &gs, 1);
                    p->op[p->no - 1].sub = 2;
                    const int gi = newi(&x, GT_GIN, i), b1[4] = {gy, u, -1, -1};
                    emit(&x, GO_BWD, i, b1, 4, &gi, 1);
                    p->op[p->no - 1].sub = 1;
                    const int gq = newi(&x, GT_G, i - 1);
                    emit(&x, GO_GUPF, i, &gi, 1, &gq, 1);
                    x.cur[GT_GS][cv->l] = gs;
                    x.cur[GT_G][i - 1] = gq;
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
        /* the gradients the caller reads after the run (gout / gsout) */
        int ko[16], nk = 0;
        for (int j = 0; j < REF_HEAD && nk < 16; j++) if (c->gout >> j & 1 && x.cur[GT_G][j] >= 0) ko[nk++] = x.cur[GT_G][j];
        for (int l = 0; l < 6 && nk < 16; l++) if (c->gsout >> l & 1 && x.cur[GT_GS][l] >= 0) ko[nk++] = x.cur[GT_GS][l];
        if (nk) emit(&x, GO_END, 0, ko, nk, nullptr, 0);
    }
    if (x.err) { fprintf(stderr, "gplan: more than %d instances or %d operations\n", GP_MAXI, GP_MAXO); return -1; }
    /* the forward convs the backward runs again */
    for (int k = p->bound + 1; k < p->no; k++)
        if (p->op[k].op == GO_FWD) p->cost += fwd_cost(r, p->op[k].i);
    place(p);
    for (int k = 0; k < p->no; k++) {   /* the copies' synchronisation points */
        gp_op *o = &p->op[k];
        if (o->op == GO_D2H) {
            const gp_inst *d = &p->in[o->in[0]];
            for (int a = 0; a < p->ni; a++) {
                const gp_inst *u = &p->in[a];
                if (u->t0 > k && u->off < d->off + d->bytes && d->off < u->off + u->bytes && (o->aux < 0 || u->t0 < o->aux)) o->aux = u->t0;
            }
        } else if (o->op == GO_H2D) {
            for (int q = k + 1; q < p->no && o->aux < 0; q++)
                for (int a = 0; a < 8; a++) if (p->op[q].in[a] == o->out[0]) o->aux = q;
        }
    }
    p->live = 0;
    for (int t = 0; t < p->no; t++) {
        size_t b = 0;
        for (int k = 0; k < p->ni; k++) if (p->in[k].t0 <= t && t <= p->in[k].t1) b += p->in[k].bytes;
        if (b > p->live) p->live = b, p->tlive = t;
    }
    return 0;
}

int gplan_make(gplan *p, const ref *r, const gp_call *c, const gp_pol *pol)
{
    int host = 0;
    for (int i = 0; i < REF_HEAD; i++) host |= pol->a[i] == GP_HOST;
    if (!host || !c->train) return make1(p, r, c, pol, nullptr, nullptr);
    static thread_local int dl[REF_HEAD + 6];
    if (make1(p, r, c, pol, nullptr, dl)) return -1;
    return make1(p, r, c, pol, dl, nullptr);
}

/* The ladder: the policies built from three choices, each plan's peak and modelled time, and of them the ones no other policy beats in
   both (the Pareto front), by falling peak:
     level 0:     store everything | e_0a, u_0 (unfolded), d_0a computed again once (the default) | that, with d_0a's
                  backward-data split in two, u_0's output computed again for each reader and e_0b on the host
     level 1:     store | e_1a, u_1, d_1a computed again once | every stored tensor of the level on the host
     levels 2-4:  store | every stored tensor on the host
   Policies with host copies beyond hmax are left out. */
static void choose(gp_pol *p, int c0, int c1, int c2)
{
    memset(p, 0, sizeof *p);
    if (c0 >= 1) p->a[0] = p->a[iu(0)] = p->a[ida(0)] = GP_ONCE;
    if (c0 == 2) p->split[0] = 1, p->a[iu(0)] = GP_EACH, p->a[1] = GP_HOST;
    for (int l = 1; l <= 4; l++) {
        const int ch = l == 1 ? c1 : c2 ? 2 : 0;
        if (ch == 1) p->a[2 * l] = p->a[iu(l)] = p->a[ida(l)] = GP_ONCE;
        if (ch == 2) p->a[2 * l] = p->a[2 * l + 1] = p->a[iu(l)] = p->a[ida(l)] = p->a[ida(l) + 1] = GP_HOST;
    }
}
/* the time an operation keeps the device busy (ns per call measured, else ns per voxel of the model): convs only, a backward-data
   and a weight gradient as their measured (or the model's) multiples of the conv's forward */
static double optime(const gplan *P, const ref *r, const gp_cost *m, int k)
{
    const gp_op *o = &P->op[k];
    if (o->op != GO_FWD && o->op != GO_BWD && o->op != GO_WG) return 0;
    const double f = m && m->conv ? m->conv[o->i] : fwd_cost(r, o->i) * GP_NS_MAC;
    const double rbd = m && m->rbd > 0 ? m->rbd : GP_R_BD, rwg = m && m->rwg > 0 ? m->rwg : GP_R_WG;
    return o->op == GO_FWD ? f : o->op == GO_BWD ? f * rbd * (o->sub ? 0.5 : 1) : f * rwg;
}
/* the time the policy adds: the forwards computed again in the backward, and of each host copy the part the operations between its
   issue and its first waiter (aux; none: the rest of the call) do not cover (copies run on one stream: each starts when the
   previous one ends, if that is later than its issue) */
double gplan_time(const gplan *P, const ref *r, const gp_cost *m)
{
    const double V = (double)P->c.n[0] * P->c.n[1] * P->c.n[2];
    static thread_local double at[GP_MAXO + 1];   /* the device time at the start of each operation */
    at[0] = 0;
    for (int k = 0; k < P->no; k++) at[k + 1] = at[k] + optime(P, r, m, k);
    double t = 0, link = 0, late = 0;   /* link: when the copy stream is free; late: the waits the copies add */
    for (int k = P->bound + 1; k < P->no; k++) if (P->op[k].op == GO_FWD) t += optime(P, r, m, k);
    for (int k = 0; k < P->no; k++) {
        const gp_op *o = &P->op[k];
        if (o->op != GO_D2H && o->op != GO_H2D) continue;
        const double b = (double)P->in[o->op == GO_D2H ? o->in[0] : o->out[0]].bytes;
        const double d = m && m->conv ? b / m->bw : b / V * GP_NS_BYTE;
        const double st = (at[k] + late > link ? at[k] + late : link), end = st + d, need = (o->aux < 0 ? at[P->no] : at[o->aux]) + late;
        link = end;
        if (end > need) late += end - need;
    }
    return t + late;
}
int gplan_ladder(const ref *r, const gp_call *c, const gp_cost *m, gp_pol *rung, int maxr)
{
    static thread_local gplan P;
    enum { NC = 18 };
    gp_pol pol[NC];
    size_t pk[NC];
    double tm[NC];
    int ok[NC], n = 0;
    const size_t hmax = m ? m->hmax : SIZE_MAX;
    for (int c0 = 0; c0 < 3; c0++)
        for (int c1 = 0; c1 < 3; c1++)
            for (int c2 = 0; c2 < 2; c2++, n++) {
                choose(&pol[n], c0, c1, c2);
                ok[n] = !gplan_make(&P, r, c, &pol[n]) && P.host <= hmax;
                pk[n] = P.peak, tm[n] = gplan_time(&P, r, m);
            }
    /* the front: no other policy as small and as fast with one of the two strictly better */
    for (int a = 0; a < n; a++)
        for (int b = 0; b < n && ok[a]; b++)
            if (ok[b] && b != a && pk[b] <= pk[a] && tm[b] <= tm[a] && (pk[b] < pk[a] || tm[b] < tm[a] || b < a)) ok[a] = 0;
    int nr = 0;
    for (;;) {   /* by falling peak */
        int best = -1;
        for (int a = 0; a < n; a++) if (ok[a] && (best < 0 || pk[a] > pk[best])) best = a;
        if (best < 0 || nr == maxr) break;
        rung[nr++] = pol[best];
        ok[best] = 0;
    }
    return nr;
}

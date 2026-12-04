#include "fp.h"
#include "net_gpu.h"
#include "wpack.h"
#include "gpack.h"
#include "gopt.h"
#include "ws.h"
#include "conv.h"
#include "elem.h"
#include "wgrad.h"
#include "mx.h"
#include "ultra.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static size_t al(size_t b) { return (b + 255) & ~(size_t)255; }
static size_t vol(const int n[3]) { return (size_t)n[0] * n[1] * n[2]; }
static void grid(const int n[3], int l, int m[3]) { for (int k = 0; k < 3; k++) m[k] = n[k] >> l; }
static size_t mxb(int C, const int n[3], int l) { int m[3]; grid(n, l, m); return al((size_t)C / 32 * vol(m) * 17); }
static size_t mx(size_t a, size_t b) { return a > b ? a : b; }

/* the device layout of window n (net_gpu.h); base nullptr: the size only */
static size_t layout(gnet *g, const int n[3], int train, char *base)
{
    const ref *r = g->r;
    size_t o = 0;
#define TAKE(p, bytes) ((p) = (void *)(base ? base + o : nullptr), o += al(bytes))
    TAKE(g->w, wpack_woff(r, REF_NCONV));
    TAKE(g->wb, wpack_woff(r, REF_NCONV));
    TAKE(g->bias, wpack_boff(r, REF_NCONV) * 4);
    for (int l = 0; l < 6; l++) {
        int m[3];
        grid(n, l, m);
        g->nt[l] = tiles_make(m, nullptr);
        TAKE(g->tl[l], g->nt[l] * sizeof(tile));
    }
    const size_t V = vol(n);
    TAKE(g->ct, V);
    for (int l = 0; l < 6; l++) {
        int m[3];
        grid(n, l, m);
        TAKE(g->mk[l], vol(m));
        TAKE(g->tsk[l], g->nt[l]);
    }
    TAKE(g->mcnt, sizeof g->hm);
    size_t in = 0, sl = 0, ws = 0, gm = 0;
    for (int i = 0; i < REF_NCONV; i++) {
        const refcv *c = &r->cv[i];
        int m[3];
        grid(n, c->lev, m);
        /* u_l's output lives in the scratch only until it is unfolded into uu[l], the up part of d_la's input */
        /* level 0 in training keeps three tensors fewer (17 bytes per voxel each) and runs three convs again in the backward:
           the outputs of e_0a and u_0 (unfolded: uu[0]) are written to a gradient slot in the forward, dead by the loss, and
           d_0a's goes to the scratch (dead once d_0b has read it). When the head's backward is done u_0 and d_0a are computed
           again (uu[0] into the free slot, d_0a's output over d_0b's); e_0a's again before e_0b's backward, over the same
           buffer, which held the skip part of dL/dconcat_0 in between */
        if (c->kind == RK_U) {
            in = mx(in, mxb(c->co, n, c->lev));
            if (c->l) TAKE(g->uu[c->l], mxb(c->co / 8, n, c->l));
            else g->uu[0] = g->a[0];
        } else if (i < REF_HEAD && !(c->kind == RK_DA && !c->l) && (i || !train)) TAKE(g->a[i], mxb(c->co, n, c->lev));
        if (i < REF_HEAD) sl = mx(sl, mxb(c->co, n, c->lev));
        if (c->kind == RK_EA && c->l) in = mx(in, mxb(c->ci, n, c->lev));
        if (c->src < 0) in = mx(in, mxb(c->ci, n, c->lev));
        if (c->kind == RK_EA && c->l) sl = mx(sl, mxb(c->ci, n, c->lev));
        if (c->kind == RK_DA) {   /* gradients in tensors the backward pass has consumed by the time it writes them */
            g->gs[c->l] = g->a[i];       /* the skip part of dL/dconcat_l over d_la's output, the up part over d_lb's (i + 1) */
            g->gf[c->l] = (uint8_t *)1;  /* the folded skip part over d_lb's output once the up part is folded away: set below */
        }
        ws = mx(ws, wgrad_ws(c->ci, c->co, m));
        gm = mx(gm, 27 * (size_t)c->ci * c->co * 4);
    }
    TAKE(g->in, in);
    for (int i = 0; i < REF_HEAD; i++) {
        if (r->cv[i].kind == RK_U) g->a[i] = g->in;
        if (r->cv[i].kind == RK_DA) g->gf[r->cv[i].l] = g->a[i + 1];
        if (r->cv[i].kind == RK_DA && !r->cv[i].l) {   /* level 0: see above */
            g->a[i] = g->in;
            g->gs[0] = g->a[i + 1];
            g->gf[0] = nullptr;   /* a slot, chosen when it is written */
        }
    }
    g->x = g->in;   /* the thermometer input is expanded from ct where e_0a reads it (input()): no other use of the scratch is live then */
    if (!train) {
        TAKE(g->logit, REF_K * V * 4);
        TAKE(g->prob, REF_K * V);
        return o;
    }
    for (int l = 0; l < 6; l++) {
        int m[3];
        grid(n, l, m);
        TAKE(g->wm[l], wgrad_maskbytes(m));
    }
    TAKE(g->set, V);
    TAKE(g->wt, V);
    TAKE(g->G, gm);
    TAKE(g->gb, wpack_boff(r, REF_NCONV) * 8);
    g->gz = g->in;   /* dL/dlogits lives until the head's backward; the next fold / concat is built for d_0a */
    TAKE(g->s[0], sl);
    TAKE(g->s[1], sl);
    g->a[0] = g->uu[0] = g->s[0];   /* level 0: see above */
    /* the logits [K][V]: the second slot is free from the forward until the loss has read them (K = 3: 12 of its 17 bytes per voxel);
       more rows than the slot holds get their own buffer */
    if ((size_t)r->K * V * 4 <= sl) g->logit = (float *)g->s[1];
    else TAKE(g->logit, (size_t)r->K * V * 4);
    TAKE(g->s[2], mxb(192, n, 5));   /* the third slot only serves r_ka (dL/dm_{k-1} while dL/dm_k and dL/da are live) */
    TAKE(g->ws, ws);
    for (int l = 1; l < 6; l++) {   /* the tap gradients a caller may hand in (gnet_taps) */
        g->tg[l] = nullptr;
        if (g->tapm >> l & 1) TAKE(g->tg[l], mxb(r->cv[ref_tap(r, l)].co, n, l));
    }
#undef TAKE
    return o;
}
/* setloss's scratch (elem.cu) on top of the layout */
static size_t slack(const int n[3]) { return 256 + al((vol(n) + 255) / 256 * 8) + 256; }
size_t gnet_bytes(const ref *r, const int n[3], int train, int taps)
{
    gnet g = {.r = (ref *)r, .tapm = train ? taps : 0};
    return layout(&g, n, train, nullptr) + slack(n);
}
/* the arena holds the layout of window n; the tiles of its six grids uploaded */
static void setup(gnet *g, const int n[3], int train)
{
    const size_t need = layout(g, n, train, nullptr);
    if (need + slack(n) > g->cap) {
        if (g->cap) gpu_close();
        g->cap = need + slack(n);
        gpu_open(g->dev, g->cap);
        g->wok = 0;
    }
    gpu_reset(0);
    layout(g, n, train, gpu_alloc(need));
    memcpy(g->n, n, sizeof g->n);
    g->train = train;
    g->used = need;
    for (int l = 0; l < 6; l++) {
        int m[3];
        grid(n, l, m);
        tile *t = malloc(g->nt[l] * sizeof *t);
        tiles_make(m, t);
        gpu_up(g->tl[l], t, g->nt[l] * sizeof *t);
        free(t);
    }
}

static thread_local int nopen;   /* gpu.h has one arena per thread: one gnet per thread */
gnet *gnet_open(ref *r, int gpu)
{
    if (nopen++) { fprintf(stderr, "gnet_open: a GPU net is already open on this thread\n"); abort(); }
    gnet *g = calloc(1, sizeof *g);
    g->r = r;
    g->dev = gpu;
    GPU_CK(cudaSetDevice(gpu));
    for (int i = 0; i < NG_EV; i++) GPU_CK(cudaEventCreate((cudaEvent_t *)&g->ev[i]));
    g->hw = malloc(2 * wpack_woff(r, REF_NCONV));
    g->hwb = g->hw + wpack_woff(r, REF_NCONV);
    g->hb = malloc(wpack_boff(r, REF_NCONV) * 4);
    GPU_CK(cudaMallocHost((void **)&g->hG, r->nwq * 4 + wpack_boff(r, REF_NCONV) * 8));   /* pinned: the copies are asynchronous */
    g->hgb = (double *)(g->hG + r->nwq);
    for (int i = 0; i < REF_NCONV; i++) GPU_CK(cudaEventCreateWithFlags((cudaEvent_t *)&g->dn[i], cudaEventDisableTiming));
    return g;
}
void gnet_close(gnet *g)
{
    if (!g) return;
    nopen--;
    for (int i = 0; i < NG_EV; i++) GPU_CK(cudaEventDestroy((cudaEvent_t)g->ev[i]));
    for (int i = 0; i < REF_NCONV; i++) GPU_CK(cudaEventDestroy((cudaEvent_t)g->dn[i]));
    if (g->cap) gpu_close();
    GPU_CK(cudaFreeHost(g->hG));
    gnet_opt(g, -1, nullptr, nullptr);
    free(g->hw); free(g->hb);
    free(g);
}
void gnet_stale(gnet *g) { g->wok = 0; }

/* ---- the device optimiser and the device side of wpack ---- */
static size_t dbytes(const ref *r) { return al(r->np * 4) * 3 + al(wpack_boff(r, REF_NCONV) * 24); }
size_t gnet_obytes(const ref *r, int kind)
{
    opt_seg seg[REF_NCONV + 1];
    const int ns = ref_segs(r, seg);
    return dbytes(r) + gopt_bytes(kind, seg, ns, r->np);
}
void gnet_up(gnet *g, const float *p, const float *ema)
{
    gpu_up(g->dP, p, g->r->np * 4);
    gpu_up(g->dE, ema, g->r->np * 4);
    g->wok = 0;
}
void gnet_down(gnet *g, float *p, float *ema)
{
    gpu_down(p, g->dP, g->r->np * 4);
    gpu_down(ema, g->dE, g->r->np * 4);
}
void gnet_opt(gnet *g, int kind, const float *p, const float *ema)
{
    const ref *r = g->r;
    if (g->go) {
        gopt_close(g->go);
        GPU_CK(cudaFree(g->dP));
        GPU_CK(cudaFree(g->dA));
        GPU_CK(cudaFree(g->dT));
        g->go = nullptr;
        g->dP = g->dA = g->dT = nullptr;
        g->acc = 0;
    }
    if (kind < 0) return;
    opt_seg seg[REF_NCONV + 1];
    const int ns = ref_segs(r, seg);
    GPU_CK(cudaMalloc((void **)&g->dP, dbytes(r)));
    g->dE = (float *)((char *)g->dP + al(r->np * 4));
    g->dg = (float *)((char *)g->dE + al(r->np * 4));
    g->wst = (double *)((char *)g->dg + al(r->np * 4));
    g->go = gopt_open(kind, seg, ns, r->np);
    gnet_up(g, p, ema);
}
int gnet_apply(gnet *g)
{
    g->wok = 0;
    return gopt_step(g->go, g->dP, g->dg, g->dE);
}
gpack_cv gnet_pcv(const ref *r, int i)
{
    const refcv *c = &r->cv[i];
    return (gpack_cv){c->ci, c->co, c->rows, c->w, c->g, c->b, c->kind == RK_RB ? (long)(r->soff + c->l - 1) : -1, ws_gain(c->relu) / sqrt(27.0 * c->ci)};
}
/* every conv standardised and packed from the device parameters P (wb: the backward-data weights too) */
static void dpack(gnet *g, const float *P, int wb)
{
    const ref *r = g->r;
    for (int i = 0; i < REF_NCONV; i++) {
        const gpack_cv c = gnet_pcv(r, i);
        gpack_fwd(&c, P, g->wst + 3 * wpack_boff(r, i), g->w + wpack_woff(r, i), wb ? g->wb + wpack_woff(r, i) : nullptr, g->bias + wpack_boff(r, i));
    }
}

static void tick(gnet *g, int ph)
{
    if (g->ne == NG_EV) { fprintf(stderr, "net_gpu: more than %d timing events in a call\n", NG_EV); abort(); }
    GPU_CK(cudaEventRecord((cudaEvent_t)g->ev[g->ne], 0));
    g->ph[g->ne++] = ph;
}
/* the GPU time of the call per class */
static void tally(gnet *g)
{
    GPU_CK(cudaEventSynchronize((cudaEvent_t)g->ev[g->ne - 1]));
    for (int i = 1; i < g->ne; i++) {
        float ms;
        GPU_CK(cudaEventElapsedTime(&ms, (cudaEvent_t)g->ev[i - 1], (cudaEvent_t)g->ev[i]));
        g->ms[g->ph[i]] += ms;
    }
}
/* conv i (bwd: its backward-data) */
/* x1, xh: the input of the forward conv in two parts (input()); bwd: they are the mask's parts, and y1 the output's second */
static void cv(const gnet *g, int i, int bwd, const uint8_t *x, const uint8_t *res, const uint8_t *mask, void *y, uint32_t seed,
               const uint8_t *x1, int xh, void *y1)
{
    const refcv *c = &g->r->cv[i];
    conv_p p = {.x = x, .w = (bwd ? g->wb : g->w) + wpack_woff(g->r, i), .bias = bwd ? nullptr : g->bias + wpack_boff(g->r, i), .res = res,
                .mask = mask, .y = y, .ci = bwd ? c->co : c->ci, .co = bwd ? c->ci : c->co, .K = !bwd && i == REF_HEAD ? (g->train ? g->r->K : REF_K) : 0,   /* inference: the ink rows */
                .relu = bwd ? 0 : c->relu, .seed = seed, .tskip = g->hm[c->lev][0] ? g->tsk[c->lev] : nullptr, .tl = g->tl[c->lev], .nt = g->nt[c->lev]};
    grid(g->n, c->lev, p.n);
    if (bwd) { p.mask1 = x1; p.mh = xh / 32; p.y1 = y1; p.yh = y1 ? xh / 32 : 0; }
    else { p.x1 = x1; p.xh = xh / 32; }
    conv(&p);
    /* the masked voxels of the tiles the conv computed (NETSPEC 5: every stored tensor is zero in the mask) */
    const uint8_t *mk = g->mk[c->lev], *ts = g->tsk[c->lev];
    if (!g->hm[c->lev][1]) return;   /* no tile of this level is partly masked */
    if (p.K) mzero_f(y, p.K, mk, p.tl, p.nt, ts, p.n);
    else if (p.yh) {
        mzero_mx(y, 32 * p.yh, 0, 32 * p.yh, mk, p.tl, p.nt, ts, p.n);
        mzero_mx(y1, p.co - 32 * p.yh, 0, p.co - 32 * p.yh, mk, p.tl, p.nt, ts, p.n);
    } else mzero_mx(y, p.co, 0, p.co, mk, p.tl, p.nt, ts, p.n);
}
/* the stored input of conv i (pre-activation): x, a stored tensor, fold_l built into g->in, or concat_l in its two parts
   (*x1 the skip part, *h the channels of the first) */
static const uint8_t *input(gnet *g, int i, const uint8_t **x1, int *h)
{
    *x1 = nullptr;
    *h = 0;
    const refcv *c = &g->r->cv[i];
    int m[3], f[3];
    grid(g->n, c->lev, m);
    if (c->src < 0) {
        expand(g->ct, vol(g->n), g->x);
        return g->x;
    }
    if (c->kind == RK_EA) {
        grid(g->n, c->lev - 1, f);
        fold(g->a[c->src], c->ci / 8, 0, c->ci / 8, f, g->in, c->ci, 0);
        return g->in;
    }
    if (c->kind == RK_DA) {
        *x1 = g->a[2 * c->l + 1];
        *h = c->co;
        return g->uu[c->l];
    }
    return g->a[c->src];
}
static void tap(gnet *g, int what, int i, const uint8_t *d);
/* the mask of level l where the level has masked cells, else nullptr */
static const uint8_t *lmask(const gnet *g, int l) { return g->hm[l][0] || g->hm[l][1] ? g->mk[l] : nullptr; }
static const void *wmask(const gnet *g, int l) { return g->hm[l][0] || g->hm[l][1] ? g->wm[l] : nullptr; }
/* the skip mask of the uploaded ct: per cell of every level, and per tile */
static void gmask(gnet *g)
{
    masks(g->ct, g->n, g->mk);
    GPU_CK(cudaMemsetAsync(g->mcnt, 0, sizeof g->hm, 0));
    for (int l = 0; l < 6; l++) {
        int m[3];
        grid(g->n, l, m);
        mask_tiles(g->tl[l], g->nt[l], g->mk[l], m, g->tsk[l], g->mcnt + 2 * l);
    }
    gpu_down(g->hm, g->mcnt, sizeof g->hm);   /* 48 bytes: which levels have a mask at all */
    for (int l = 0; l < 6; l++) {
        int m[3];
        grid(g->n, l, m);
        if (g->train && (g->hm[l][0] || g->hm[l][1])) wgrad_mask(g->mk[l], m, g->wm[l]);
    }
}
/* convs 0 .. last */
static void forward(gnet *g, int last)
{
    for (int i = 0; i <= last; i++) {
        const refcv *c = &g->r->cv[i];
        const uint8_t *x1;
        int h;
        const uint8_t *u = input(g, i, &x1, &h);
        tick(g, NG_ELEM);
        cv(g, i, 0, u, c->kind == RK_RB ? g->a[g->r->cv[i - 1].src] : nullptr, nullptr, i < REF_HEAD ? (void *)g->a[i] : g->logit, 0, x1, h, nullptr);
        tick(g, NG_FWD);
        if (i < REF_HEAD) tap(g, 4, i, g->a[i]);
        else tap(g, 6, 0, (const uint8_t *)g->logit);
        if (c->kind == RK_U) {   /* the up part of concat_l */
            int m[3];
            grid(g->n, c->l, m);
            unfold_m(g->a[i], c->co, 0, c->co / 8, m, g->uu[c->l], c->co / 8, 0, lmask(g, c->l));
        }
    }
}
static uint8_t *pick(gnet *g, const uint8_t *a, const uint8_t *b)
{
    for (int k = 0;; k++) if (g->s[k] != a && g->s[k] != b) return g->s[k];
}
static void tap(gnet *g, int what, int i, const uint8_t *d) { if (g->tap) { gpu_sync(); g->tap(g->tctx, what, i, d); } }

static void need_opt(const gnet *g, const char *who)
{
    if (!g->go) { fprintf(stderr, "%s: needs the device masters (gnet_opt)\n", who); abort(); }
}
void gnet_taps(gnet *g, int levels)
{
    if (levels & ~0x3e) { fprintf(stderr, "gnet_taps: gradients enter at levels 1..5 (bits 1..5), not %#x\n", levels); abort(); }
    g->tapm = levels;
}
/* a forward's ct into the window: from the host, or from the device under gnet_fwd_dev / gteacher_fwd_dev */
static void ct_in(gnet *g, const uint8_t *ct, size_t V)
{
    if (g->ct_dev) GPU_CK(cudaMemcpyAsync(g->ct, ct, V, cudaMemcpyDeviceToDevice, 0));
    else gpu_up(g->ct, ct, V);
}
void gnet_fwd(gnet *g, const float *P, const uint8_t *ct, const uint8_t *set, const uint8_t *wt, const int n[3], uint64_t step, int lev);
void gnet_fwd_dev(gnet *g, const float *P, const uint8_t *d_ct, const uint8_t *set, const uint8_t *wt, const int n[3], uint64_t step, int lev)
{
    g->ct_dev = 1;
    gnet_fwd(g, P, d_ct, set, wt, n, step, lev);
    g->ct_dev = 0;
}
void gteacher_fwd_dev(gnet *g, const uint8_t *d_ct, const int n[3], int lev)
{
    g->ct_dev = 1;
    gteacher_fwd(g, d_ct, n, lev);
    g->ct_dev = 0;
}
void gnet_fwd(gnet *g, const float *P, const uint8_t *ct, const uint8_t *set, const uint8_t *wt, const int n[3], uint64_t step, int lev)
{
    ref *r = g->r;
    const size_t V = vol(n);
    const int full = lev < 0;
    if (!full && (lev < 1 || lev > 5 || !(g->tapm >> lev & 1))) {
        fprintf(stderr, "gnet_fwd: a forward that stops at level %d needs that level in gnet_taps (1..5): its tap gradient is the only one\n", lev);
        abort();
    }
    memset(g->ms, 0, sizeof g->ms);
    memset(g->hs, 0, sizeof g->hs);
    const int dv = !P;   /* the device masters, gradient and optimiser (gnet_opt) */
    double t = now();
    setup(g, n, 1);
    if (!dv) wpack(r, P, g->hw, g->hwb, g->hb), g->wok = 0;
    g->hs[NH_PACK] = 1e3 * (now() - t);
    g->ne = 0;
    tick(g, NG_UP);
    if (dv) {
        if (g->wok != 3) dpack(g, g->dP, 1);   /* the masters are packed once until they change (gnet_apply) or other weights are packed */
        g->wok = 3;
        /* the residual scales' gradients are summed by atomics; a stopped forward leaves the convs after it without a gradient */
        if (full) GPU_CK(cudaMemsetAsync(g->dg + r->soff, 0, 8 * 4, 0));
        else GPU_CK(cudaMemsetAsync(g->dg, 0, r->np * 4, 0));
        tick(g, NG_PACK);
    } else {
        gpu_up(g->w, g->hw, 2 * wpack_woff(r, REF_NCONV));   /* w and wb are adjacent on both sides */
        gpu_up(g->bias, g->hb, wpack_boff(r, REF_NCONV) * 4);
    }
    ct_in(g, ct, V);
    if (full && set && wt) {   /* none: a caller's head loss only (gnet_gz) */
        gpu_up(g->set, set, V);
        gpu_up(g->wt, wt, V);
    }
    tick(g, NG_UP);
    gmask(g);
    if (full && set && wt && lmask(g, 0)) mzero8(g->wt, g->mk[0], V, 1);   /* no loss at masked voxels */
    tick(g, NG_ELEM);
    g->last = full ? REF_HEAD : ref_tap(r, lev);
    g->flev = full ? 0 : lev;
    g->fP = P;
    g->fstep = step;
    g->fst = 1;
    g->gzon = 0;
    g->fset = set && wt;
    memset(g->tgon, 0, sizeof g->tgon);
    forward(g, g->last);
}
float *gnet_logits(gnet *g)
{
    if (g->fst != 1 || g->last != REF_HEAD) { fprintf(stderr, "gnet_logits: no whole training forward is held\n"); abort(); }
    return g->logit;
}
uint8_t *gnet_gz(gnet *g)
{
    gnet_logits(g);
    g->gzon = 1;
    return g->gz;
}
static void tapck(const gnet *g, const char *who, int level, int grad)
{
    const int i = level >= 0 && level < 6 ? ref_tap(g->r, level) : -1;
    if (i < 0 || !g->fst || i > g->last || (grad && (g->fst != 1 || !g->tg[level]))) {
        fprintf(stderr, "%s: level %d is not available (%s)\n", who, level, i < 0 ? "levels are 0..5" : !g->fst ? "no forward is held: gnet_fwd or gteacher_fwd first" :
                i > g->last ? "the forward stopped before it" : "gradients enter after gnet_fwd at the levels of gnet_taps");
        abort();
    }
}
void gnet_tap(gnet *g, int level, float *buf)
{
    tapck(g, "gnet_tap", level, 0);
    const int i = ref_tap(g->r, level);
    int m[3];
    grid(g->n, level, m);
    mxdec_f(g->a[i], g->r->cv[i].co, vol(m), buf);
}
void gnet_tap_mask(gnet *g, int level, uint8_t *buf)
{
    tapck(g, "gnet_tap_mask", level, 0);
    int m[3];
    grid(g->n, level, m);
    GPU_CK(cudaMemcpyAsync(buf, g->mk[level], vol(m), cudaMemcpyDeviceToDevice, 0));
}
void gnet_tap_grad(gnet *g, int level, const float *buf)
{
    tapck(g, "gnet_tap_grad", level, 1);
    const int i = ref_tap(g->r, level);
    int m[3];
    grid(g->n, level, m);
    /* zero in skipped cells, as every stored gradient (NETSPEC 5): a stopped forward's backward starts from this tensor as it is */
    mxenc_f(buf, g->r->cv[i].co, vol(m), mx_seed(g->r->run, g->fstep, REF_NCONV + level, 1), lmask(g, level), g->tg[level]);
    g->tgon[level] = 1;
}
int gnet_tap_ch(const gnet *g, int level) { return g->r->cv[ref_tap(g->r, level)].co; }

double gnet_bwd(gnet *g)
{
    ref *r = g->r;
    if (g->fst != 1) { fprintf(stderr, "gnet_bwd: no training forward is held (gnet_fwd first)\n"); abort(); }
    const int *n = g->n, full = g->last == REF_HEAD, lo = g->flev;
    const size_t V = vol(n);
    const float *P = g->fP;
    const uint64_t step = g->fstep;
    const int dv = !P;
    double loss = 0, t;
    uint8_t *gy, *prev = nullptr;
    if (full) {
        if (!g->gzon && !g->fset) { fprintf(stderr, "gnet_bwd: a forward without set and weight needs the caller's loss (gnet_gz)\n"); abort(); }
        if (!g->gzon) loss = setloss(g->logit, g->set, g->wt, V, mx_seed(r->run, step, REF_NCONV, 1), g->gz);
        g->gzon = 0;
        tick(g, NG_LOSS);
        tap(g, 3, 0, g->gz);
        gy = g->gz;
    } else gy = g->tgon[lo] ? g->tg[lo] : nullptr;   /* a stopped forward: the tap gradient of its last tensor, or no gradient at all */
    const int top = gy ? g->last : -1;
    for (int i = top; i >= 0; i--) {
        const refcv *c = &r->cv[i];
        int m[3], f[3];
        grid(n, c->lev, m);
        grid(n, c->lev ? c->lev - 1 : 0, f);
        const uint8_t *x1;
        int h;
        if (c->kind == RK_DB && !c->l) {   /* u_0's and d_0a's outputs again (the head's backward has consumed d_0b's and gz) */
            int f0[3];
            grid(n, 0, f0);
            g->uu[0] = pick(g, gy, nullptr);
            cv(g, i - 2, 0, input(g, i - 2, &x1, &h), nullptr, nullptr, g->a[i - 2], 0, nullptr, 0, nullptr);
            tick(g, NG_FWD);
            unfold_m(g->a[i - 2], r->cv[i - 2].co, 0, r->cv[i - 2].co / 8, f0, g->uu[0], r->cv[i - 2].co / 8, 0, lmask(g, 0));
            tick(g, NG_ELEM);
            const uint8_t *q = input(g, i - 1, &x1, &h);
            g->a[i - 1] = g->a[i];
            cv(g, i - 1, 0, q, nullptr, nullptr, g->a[i - 1], 0, x1, h, nullptr);
            tick(g, NG_FWD);
        }
        if (i == 1) {   /* e_0a's output again, over the consumed dL/dfold_1 */
            g->a[0] = g->gs[0];
            const uint8_t *q = input(g, 0, &x1, &h);
            tick(g, NG_ELEM);
            cv(g, 0, 0, q, nullptr, nullptr, g->a[0], 0, x1, h, nullptr);
            tick(g, NG_FWD);
        }
        const uint8_t *u = input(g, i, &x1, &h);
        tick(g, NG_ELEM);
        for (int s = 0, ns = wgrad_slabs(c->ci, c->co, m); s < ns; s++) {
            wgrad_prep(gy, c->co, u, x1, h, c->ci, c->relu, m, mx_seed(r->run, step, i, 2), g->ws, s, wmask(g, c->lev));
            tick(g, NG_WPREP);
            wgrad_mm(c->co, c->ci, m, g->ws, g->G, g->gb + wpack_boff(r, i), s, wmask(g, c->lev));
            tick(g, NG_WMM);
        }
        if (dv) {   /* through the standardisation into the flat device gradient */
            const gpack_cv pc = gnet_pcv(r, i);
            gpack_grad(&pc, g->dP, g->wst + 3 * wpack_boff(r, i), g->G, g->gb + wpack_boff(r, i), g->dg);
            tick(g, NG_WSB);
        } else {   /* G and gb of conv i to the host as soon as they exist: the host maps them while the GPU goes on */
            GPU_CK(cudaMemcpyAsync(g->hG + c->wo, g->G, 27 * (size_t)c->ci * c->co * 4, cudaMemcpyDeviceToHost, 0));
            GPU_CK(cudaMemcpyAsync(g->hgb + wpack_boff(r, i), g->gb + wpack_boff(r, i), (size_t)c->co * 8, cudaMemcpyDeviceToHost, 0));
            GPU_CK(cudaEventRecord((cudaEvent_t)g->dn[i], 0));
            tick(g, NG_DOWN);
        }
        if (!i) break;
        /* e_la (l >= 1): w = w_{l-1}; the skip part of dL/dconcat_{l-1} exists when d_{l-1} was run (a stopped forward: l - 1 >= lo) */
        const int ea = c->kind == RK_EA, w = c->ci / 8, sk = ea && c->l - 1 >= lo;
        const uint8_t *res = c->kind == RK_RA ? prev : nullptr;
        if (sk) {   /* the skip part of dL/dconcat_{l-1}, folded */
            if (c->l == 1) g->gf[0] = pick(g, gy, nullptr);
            res = g->gf[c->l - 1];
            fold(g->gs[c->l - 1], w, 0, w, f, g->gf[c->l - 1], c->ci, 0);
        }
        /* a tap gradient: dL/dd_{l+1} of the losses outside the net, the residual of u_l's backward-data (which writes dL/dd_{l+1}) */
        if (c->kind == RK_U && g->tgon[c->l + 1]) res = g->tg[c->l + 1];
        tick(g, NG_ELEM);
        const int da = c->kind == RK_DA;   /* dL/dconcat_l in its two parts: up over d_lb's output, skip in gs[l] */
        /* level 0: d_0b's buffer holds the skip part; d_0b writes to the scratch (the free slot holds uu[0]); e_1a over the
           skip part it has just folded (a stopped forward: that buffer, d_0b's output, is free) */
        uint8_t *o = da && c->l ? g->a[i + 1] : c->kind == RK_DB && !c->l ? g->in : ea && c->l == 1 ? g->gs[0] : pick(g, gy, res), *ng = o;
        cv(g, i, 1, gy, res, u, o, mx_seed(r->run, step, i, 1), x1, h, da ? g->gs[c->l] : nullptr);
        tick(g, NG_BWD);
        if (ea) {   /* dL/dfold_l -> dL/de_{l-1} */
            tap(g, 2, c->l, o);
            ng = gy;
            unfold_m(o, c->ci, 0, w, f, ng, w, 0, lmask(g, c->lev - 1));
        }
        if (c->kind == RK_DA) {   /* dL/du_l: the fold of the up half of dL/dconcat_l */
            tap(g, 1, c->l, o);
            tap(g, 5, c->l, g->gs[c->l]);
            ng = c->l ? pick(g, gy, nullptr) : g->in;   /* level 0: o is a slot, the scratch is free */
            fold(o, c->co, 0, c->co, m, ng, 8 * c->co, 0);
        }
        tick(g, NG_ELEM);
        tap(g, 0, i - 1, ng);
        prev = gy;
        gy = ng;
    }
    g->fst = 0;
    memset(g->tgon, 0, sizeof g->tgon);
    r->bad = !fp_isfinite(loss);
    if (dv) {
        tally(g);
        return loss;
    }
    memset(r->g, 0, r->np * 8);
    for (int i = top; i >= 0; i--) {   /* NH_WSB: the host's busy time, mostly hidden behind the GPU's backward */
        GPU_CK(cudaEventSynchronize((cudaEvent_t)g->dn[i]));
        t = now();
        wpack_grad(r, P, i, g->hG + r->cv[i].wo, g->hgb + wpack_boff(r, i), r->g);
        g->hs[NH_WSB] += 1e3 * (now() - t);
    }
    t = now();
    r->bad = !fp_isfinite(loss);
    r->bad = r->bad || !fp_all_finite(r->g, r->np);
    g->hs[NH_WSB] += 1e3 * (now() - t);
    tally(g);
    return loss;
}
double gnet_grad(gnet *g, const float *P, const uint8_t *ct, const uint8_t *set, const uint8_t *wt, const int n[3], uint64_t step)
{
    gnet_fwd(g, P, ct, set, wt, n, step, -1);
    return gnet_bwd(g);
}

void gnet_grad_accum(gnet *g, int op)
{
    need_opt(g, "gnet_grad_accum");
    const size_t np = g->r->np;
    if (op == GA_BEGIN) {
        if (!g->dA) GPU_CK(cudaMalloc((void **)&g->dA, al(np * 4)));
        GPU_CK(cudaMemsetAsync(g->dA, 0, np * 4, 0));
        g->acc = 1;
        g->nacc = 0;
        return;
    }
    if (!g->acc) { fprintf(stderr, "gnet_grad_accum: add / end without begin\n"); abort(); }
    if (op == GA_ADD) {
        gopt_axpby(g->dA, g->dg, np, 1.f, 1.f);
        g->nacc++;
    } else {
        GPU_CK(cudaMemcpyAsync(g->dg, g->dA, np * 4, cudaMemcpyDeviceToDevice, 0));
        g->acc = 0;
    }
}

/* ---- the teacher: a second set of masters, an EMA of the student's, forward only ---- */
void gteacher_update(gnet *g, float rate)
{
    need_opt(g, "gteacher_update");
    const size_t np = g->r->np;
    if (!g->dT) {   /* the teacher starts as the student */
        GPU_CK(cudaMalloc((void **)&g->dT, al(np * 4)));
        rate = 0.f;
    }
    if (rate > 0.f) gopt_axpby(g->dT, g->dP, np, rate, 1.f - rate);
    else GPU_CK(cudaMemcpyAsync(g->dT, g->dP, np * 4, cudaMemcpyDeviceToDevice, 0));
    if (g->wok == 2) g->wok = 0;
}
void gteacher_up(gnet *g, const float *t) { gteacher_update(g, 0.f); gpu_up(g->dT, t, g->r->np * 4); if (g->wok == 2) g->wok = 0; }
void gteacher_down(gnet *g, float *t)
{
    if (!g->dT) gteacher_update(g, 0.f);
    gpu_down(t, g->dT, g->r->np * 4);
}
void gteacher_fwd(gnet *g, const uint8_t *ct, const int n[3], int lev)
{
    if (!g->dT) gteacher_update(g, 0.f);
    if (lev < 0 || lev > 5) { fprintf(stderr, "gteacher_fwd: level %d (0..5)\n", lev); abort(); }
    memset(g->ms, 0, sizeof g->ms);
    memset(g->hs, 0, sizeof g->hs);
    setup(g, n, 0);
    g->ne = 0;
    tick(g, NG_UP);
    if (g->wok != 2) {
        dpack(g, g->dT, 0);
        tick(g, NG_PACK);
    }
    g->wok = 2;
    ct_in(g, ct, vol(n));
    tick(g, NG_UP);
    gmask(g);
    tick(g, NG_ELEM);
    g->last = ref_tap(g->r, lev);
    g->fst = 2;
    forward(g, g->last);
    tally(g);
}

void gnet_infer(gnet *g, const float *P, const uint8_t *ct, const int n[3], uint8_t *prob)
{
    const size_t V = vol(n);
    size_t i = 0;
    g->fst = 0;
    while (i < V && !ct[i]) i++;
    if (i == V) { memset(prob, 0, V * REF_K); return; }
    memset(g->ms, 0, sizeof g->ms);
    memset(g->hs, 0, sizeof g->hs);
    setup(g, n, 0);
    g->ne = 0;
    tick(g, NG_UP);
    if (g->wok != 1 && !P) {
        dpack(g, g->dE, 0);
        tick(g, NG_PACK);
    } else if (g->wok != 1) {
        const double t = now();
        wpack(g->r, P, g->hw, nullptr, g->hb);
        g->hs[NH_PACK] = 1e3 * (now() - t);
        gpu_up(g->w, g->hw, wpack_woff(g->r, REF_NCONV));
        gpu_up(g->bias, g->hb, wpack_boff(g->r, REF_NCONV) * 4);
    }
    g->wok = 1;
    gpu_up(g->ct, ct, V);
    tick(g, NG_UP);
    gmask(g);
    tick(g, NG_ELEM);
    g->last = REF_HEAD;
    g->fst = 2;   /* the taps of the inference weights can be read until the next call */
    forward(g, REF_HEAD);
    probs(g->logit, V, g->prob);
    if (lmask(g, 0)) mzero8(g->prob, g->mk[0], V, REF_K);   /* masked voxels: 0 for every class */
    tick(g, NG_LOSS);
    gpu_down(prob, g->prob, V * REF_K);
    tick(g, NG_DOWN);
    tally(g);
}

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

/* the buffers of a call that are not in the plan (gplan.h): packed weights and biases first (the same offsets in every layout, so
   packed weights survive a change of window), the tiles, the CT, the skip masks; in training the masks as the weight gradient reads
   them, the targets, one conv's G and every conv's gb. base nullptr: the size only */
static size_t fixed(gnet *g, const int n[3], int train, char *base)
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
    if (!train) return o;
    size_t gm = 0;
    for (int i = 0; i < REF_NCONV; i++) gm = gm > 27 * (size_t)r->cv[i].ci * r->cv[i].co * 4 ? gm : 27 * (size_t)r->cv[i].ci * r->cv[i].co * 4;
    for (int l = 0; l < 6; l++) {
        int m[3];
        grid(n, l, m);
        TAKE(g->wm[l], wgrad_maskbytes(m));
    }
    TAKE(g->set, V);
    TAKE(g->wt, V);
    TAKE(g->G, gm);
    TAKE(g->gb, wpack_boff(r, REF_NCONV) * 8);
#undef TAKE
    return o;
}
/* setloss's scratch (elem.cu) on top of the layout */
static size_t slack(const int n[3]) { return 256 + al((vol(n) + 255) / 256 * 8) + 256; }
/* the recompute policy of a gnet (gnet_policy): today's default drops e_0a, u_0's unfolded output and d_0a (NETSPEC 5) */
gp_pol gnet_pol_default(void)
{
    gp_pol p = {};
    p.a[0] = p.a[40] = p.a[41] = GP_ONCE;
    return p;
}
/* the call of a training forward stopping at lev (-1: whole) or of an inference / teacher forward */
static gp_call gcall(const gnet *g, const int n[3], int train, int lev)
{
    const int keep = train ? 0x3f : g->keep;   /* training: every feature the forward reached stays readable until gnet_bwd (the stored ones are alive then anyway) */
    return (gp_call){{n[0], n[1], n[2]}, train, lev, train ? g->tapm : 0, keep, g->r->K};
}
size_t gnet_bytes_pol(const ref *r, const int n[3], int train, int lev, int taps, int keep, const gp_pol *pol)
{
    static thread_local gplan P;
    gnet g = {.r = (ref *)r};
    const gp_call c = {{n[0], n[1], n[2]}, train, lev, train ? taps : 0, train ? 0x3f : keep, r->K};
    const gp_pol def = gnet_pol_default();
    if (gplan_make(&P, r, &c, train ? (pol ? pol : &def) : &(gp_pol){})) abort();
    return fixed(&g, n, train, nullptr) + P.peak + slack(n);
}
size_t gnet_bytes_call(const ref *r, const int n[3], int train, int lev, int taps, int keep)
{
    return gnet_bytes_pol(r, n, train, lev, taps, keep, nullptr);
}
size_t gnet_bytes(const ref *r, const int n[3], int train, int taps)
{
    return gnet_bytes_call(r, n, train, -1, taps, train ? 0 : 0x3f);
}
/* the arena holds the plan of the call; the tiles of its six grids uploaded */
static void lay(gnet *g, const int n[3], int train);
/* host RAM this process may pin: what the machine has available, less KEEP for the rest of it (data.c's rule), plus what it pinned */
static size_t host_avail(const gnet *g)
{
    FILE *f = fopen("/proc/meminfo", "r");
    char line[256];
    long long kb = -1;
    while (f && fgets(line, sizeof line, f)) if (sscanf(line, "MemAvailable: %lld kB", &kb) == 1) break;
    if (f) fclose(f);
    const double av = kb < 0 ? 0 : kb * 1024.0 - 16e9 + (g ? (double)g->hcap : 0);
    return av > 0 ? (size_t)av : 0;
}
/* the policy of a training call: rung rc of the call's ladder, or (rc < 0) the fastest rung whose arena fits the device memory free
   now plus the arena already held, less the buffers gnet_grad_accum and the teacher still allocate on first use */
static void choose(gnet *g, const gp_call *c, const int n[3])
{
    if (!c->train) { memset(&g->pol, 0, sizeof g->pol); return; }
    if (!g->rcset) return;   /* gnet_recompute not called: the policy as set (gnet_pol_default) */
    const ref *r = g->r;
    double conv[REF_NCONV];
    int meas = 1;
    for (int i = 0; i < REF_NCONV; i++) meas = meas && g->cns[i] > 0, conv[i] = g->cns[i] * vol(n);
    double fw = 0;   /* the forward's ms at this window from the measured convs; the last full training call's classes over it */
    for (int i = 0; i < REF_NCONV && meas; i++) fw += 1e-6 * conv[i];
    const gp_cost m = {meas ? conv : nullptr, g->bw > 0 ? g->bw : 1 / GP_NS_BYTE, host_avail(g), fw > 0 ? g->mt[NG_BWD] / fw : 0,
                       fw > 0 ? (g->mt[NG_WPREP] + g->mt[NG_WMM]) / fw : 0};
    if (!g->lad) g->lad = malloc(sizeof *g->lad);
    struct gladder *L = g->lad;
    if (!L->ok || memcmp(&L->c, c, sizeof *c) || L->meas != meas || L->rc != g->rc) {
        L->nr = gplan_ladder(r, c, &m, L->rung, GP_RUNGS);
        L->c = *c, L->meas = meas, L->rc = g->rc, L->ok = 1;
        if (!L->nr) { fprintf(stderr, "net_gpu: no recompute policy for this call\n"); abort(); }
        int pick = L->nr - 1;
        if (g->rc >= 0) pick = g->rc < L->nr ? g->rc : L->nr - 1;
        else {
            size_t fr, tot;
            GPU_CK(cudaMemGetInfo(&fr, &tot));
            double budget = (double)fr + (double)g->cap - 2.0 * (1 << 20);   /* the allocation's 2 MiB granularity */
            if (g->go && !g->dA) budget -= (double)al(r->np * 4);
            if (g->go && !g->dT) budget -= (double)al(r->np * 4);
            if (g->budget) budget = (double)g->budget;   /* the caller's (gnet_budget) */
            static thread_local gplan P;
            for (int k = 0; k < L->nr; k++) {
                gplan_make(&P, r, c, &L->rung[k]);
                if ((double)(fixed(g, n, 1, nullptr) + P.peak + slack(n)) <= budget) { pick = k; break; }
            }
        }
        L->pick = pick;
    }
    g->pol = L->rung[L->pick];
    g->rung = L->pick, g->nrung = L->nr;
}
/* plans are reused when the call is the same bytes (memcmp below and in the slab phases): neither struct may have padding, whose bytes
   a compound literal leaves unspecified and would replan every call (rev2-new 18) */
static_assert(sizeof(gp_call) == 3 * sizeof(int) + 5 * sizeof(int) + 2 * sizeof(uint64_t) + 2 * sizeof(int) + 3 * sizeof(uint64_t) + 2 * sizeof(int), "gp_call has padding");
static_assert(sizeof(gp_pol) == REF_HEAD + 5, "gp_pol has padding");
static void setup(gnet *g, const int n[3], int train, int lev)
{
    const gp_call c = gcall(g, n, train, lev);
    choose(g, &c, n);
    if (!g->pl) g->pl = malloc(sizeof *g->pl);
    if (!g->plok || memcmp(&c, &g->pl->c, sizeof c) || memcmp(&g->pol, &g->plpol, sizeof g->pol)) {
        if (gplan_make(g->pl, g->r, &c, train ? &g->pol : &(gp_pol){})) abort();
        g->plpol = g->pol;
        g->plok = 1;
    }
    if (g->pl->host > g->hcap) {   /* pinned host memory for the GP_HOST copies, and the link's speed once */
        if (g->hpin) GPU_CK(cudaFreeHost(g->hpin));
        g->hcap = g->pl->host;
        GPU_CK(cudaMallocHost((void **)&g->hpin, g->hcap));
    }
    const size_t fx = fixed(g, n, train, nullptr), need = fx + g->pl->peak;
    if (need + slack(n) > g->cap) {
        if (g->cap) gpu_close();
        g->cap = need + slack(n);
        gpu_open(g->dev, g->cap);
        g->wok = 0;
    }
    if (g->hcap && g->bw <= 0) {   /* bytes per ns of the host link: one copy of up to 256 MiB each way */
        const size_t b = g->hcap < ((size_t)256 << 20) ? g->hcap : (size_t)256 << 20, d = g->cap < b ? g->cap : b;
        gpu_reset(0);
        cudaEvent_t e0, e1;
        GPU_CK(cudaEventCreate(&e0)), GPU_CK(cudaEventCreate(&e1));
        GPU_CK(cudaEventRecord(e0, (cudaStream_t)g->cs));
        GPU_CK(cudaMemcpyAsync(g->hpin, gpu_alloc(0), d, cudaMemcpyDeviceToHost, (cudaStream_t)g->cs));
        GPU_CK(cudaMemcpyAsync(gpu_alloc(0), g->hpin, d, cudaMemcpyHostToDevice, (cudaStream_t)g->cs));
        GPU_CK(cudaEventRecord(e1, (cudaStream_t)g->cs));
        GPU_CK(cudaEventSynchronize(e1));
        float ms;
        GPU_CK(cudaEventElapsedTime(&ms, e0, e1));
        g->bw = 2.0 * d / (1e6 * ms);
        GPU_CK(cudaEventDestroy(e0)), GPU_CK(cudaEventDestroy(e1));
        /* the arena's first bytes went to the host and back unchanged */
    }
    lay(g, n, train);
}
/* the arena from its start: the fixed buffers of window n, then the plan's instances; the tiles of the six grids uploaded */
static void lay(gnet *g, const int n[3], int train)
{
    const size_t fx = fixed(g, n, train, nullptr), need = fx + g->pl->peak;
    gpu_reset(0);
    char *base = gpu_alloc(need);
    fixed(g, n, train, base);
    g->pb = (uint8_t *)base + fx;
    memcpy(g->n, n, sizeof g->n);
    g->train = train;
    g->used = need;
    /* the instances the caller reaches between the calls of a step */
    const gplan *P = g->pl;
    g->logit = nullptr, g->gz = nullptr, g->prob = nullptr;
    for (int l = 0; l < 6; l++) g->tg[l] = nullptr;
    for (int k = 0; k < P->ni; k++) {
        const gp_inst *t = &P->in[k];
        uint8_t *q = g->pb + t->off;
        if (t->k == GT_LOGIT) g->logit = (uint16_t *)q;
        else if (t->k == GT_GZ) g->gz = q;
        else if (t->k == GT_PROB) g->prob = q;
        else if (t->k == GT_TG) g->tg[t->i] = q;
    }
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
    g->pol = gnet_pol_default();
    g->keep = 0x3f;
    g->rc = -1;
    g->xk = g->xk2 = -1;
    GPU_CK(cudaSetDevice(gpu));
    GPU_CK(cudaStreamCreateWithFlags((cudaStream_t *)&g->cs, cudaStreamNonBlocking));
    for (int q = 0; q < GN_CP; q++) {
        GPU_CK(cudaEventCreateWithFlags((cudaEvent_t *)&g->cpe[q], cudaEventDisableTiming));
        GPU_CK(cudaEventCreateWithFlags((cudaEvent_t *)&g->cpr[q], cudaEventDisableTiming));
    }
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
    GPU_CK(cudaStreamSynchronize((cudaStream_t)g->cs));
    for (int q = 0; q < GN_CP; q++) GPU_CK(cudaEventDestroy((cudaEvent_t)g->cpe[q])), GPU_CK(cudaEventDestroy((cudaEvent_t)g->cpr[q]));
    GPU_CK(cudaStreamDestroy((cudaStream_t)g->cs));
    if (g->hpin) GPU_CK(cudaFreeHost(g->hpin));
    free(g->pl);
    free(g->lad);
    free(g);
}
void gnet_stale(gnet *g) { g->wok = 0; }
void gnet_keep(gnet *g, int levels) { g->keep = levels & 0x3f; }
void gnet_budget(gnet *g, size_t bytes) { g->budget = bytes; if (g->lad) g->lad->ok = 0; }
size_t gnet_bytes_least(const ref *r, const int n[3], int train, int lev, int taps, int keep)
{
    if (!train) return gnet_bytes_call(r, n, train, lev, taps, keep);
    const gp_call c = {{n[0], n[1], n[2]}, train, lev, taps, 0x3f, r->K};
    static thread_local gp_pol rung[GP_RUNGS];
    const gp_cost m = {nullptr, 1 / GP_NS_BYTE, host_avail(nullptr)};
    const int nr = gplan_ladder(r, &c, &m, rung, GP_RUNGS);
    return gnet_bytes_pol(r, n, train, lev, taps, keep, nr ? &rung[nr - 1] : nullptr);
}
void gnet_recompute(gnet *g, int rung) { g->rc = rung < 0 ? -1 : rung; g->rcset = 1; if (g->lad) g->lad->ok = 0; }

/* ---- the device optimiser and the device side of wpack ---- */
static size_t dbytes(const ref *r) { return al(r->np * 4) * 3 + al(wpack_boff(r, REF_NCONV) * 24); }
size_t gnet_obytes(const ref *r, int kind, int map)
{
    opt_seg seg[REF_NCONV + 1];
    const int ns = ref_segs(r, seg);
    return dbytes(r) + gopt_bytes(kind, map, seg, ns, r->np);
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
/* A/B: r->spec (cfg spec_var, in the checkpoint) bits emulate spec variants by weight masks in gpack.cu: 1 u_l = a 1x1x1 conv
   then nearest up-sampling, 2 e_la (l >= 1) = a stride-2 3^3 conv from e_{l-1}, 4 a 1x1x1 head, 8 level-0 width 16 */
gpack_cv gnet_pcv(const ref *r, int i)
{
    const refcv *c = &r->cv[i];
    gpack_cv p = {c->ci, c->co, c->rows, c->w, c->g, c->b, c->kind == RK_RB ? (long)(r->soff + c->l - 1) : -1, ws_gain(c->relu) / sqrt(27.0 * c->ci), 0, 0};
    const int sb = r->spec;
    if ((sb & 1) && c->kind == RK_U) { p.vm |= GPK_C | GPK_TIE; p.wl = c->co / 8; }
    if ((sb & 2) && c->kind == RK_EA && c->l >= 1) { p.vm |= GPK_S2; p.wl = c->ci / 8; }
    if ((sb & 4) && i == REF_HEAD) p.vm |= GPK_C;
    if (sb & 8) {   /* level-0 tensors: e_0a, e_0b, d_0a, d_0b out (u_0's rows unfold onto level 0); read by e_0b, e_1a (fold), d_0a, d_0b, head */
        const int out0 = (c->lev == 0 && i != REF_HEAD) || (c->kind == RK_U && c->l == 0);
        const int in0 = (c->lev == 0 && i != 0) || (c->kind == RK_EA && c->l == 1);
        if (out0) p.vm |= GPK_O16;
        if (in0) p.vm |= GPK_I16;
    }
    return p;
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
    g->pi[g->ne] = -1;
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
        if (g->pi[i] >= 0 && g->plok != 2) g->cns[g->pi[i]] = 1e6 * ms / vol(g->n);   /* conv pi's forward, ns per voxel of the window (the ladder's time model; not from slabs) */
    }
}
/* conv i (bwd: its backward-data) */
/* x1, xh: the input of the forward conv in two parts (input()); bwd: they are the mask's parts, and y1 the output's second */
/* sub (backward-data of d_la only): 1 the up part of its output, 2 the skip part (mask: e_lb), as two convs (gplan.h split) */
/* stride-2 e_la (spec_var 2, GPK_S2): the fold's width in 32-channel blocks (its input ci = 8 wl), else 0 */
static int s2wl(const ref *r, int i)
{
    const refcv *c = &r->cv[i];
    return (r->spec & 2) && c->kind == RK_EA && c->l >= 1 ? c->ci / 8 / 32 : 0;
}
static void cv(const gnet *g, int i, int bwd, const uint8_t *x, const uint8_t *res, const uint8_t *mask, void *y, uint32_t seed,
               const uint8_t *x1, int xh, void *y1, int sub)
{
    const refcv *c = &g->r->cv[i];
    conv_p p = {.x = x, .w = (bwd ? g->wb : g->w) + wpack_woff(g->r, i), .bias = bwd ? nullptr : g->bias + wpack_boff(g->r, i), .res = res,
                .mask = mask, .y = y, .ci = bwd ? c->co : c->ci, .co = bwd ? c->ci : c->co, .K = !bwd && i == REF_HEAD ? (g->train ? g->r->K : REF_K) : 0,   /* inference: the ink rows */
                .relu = bwd ? 0 : c->relu, .seed = seed, .tskip = g->hm[c->lev][0] ? g->tsk[c->lev] : nullptr, .tl = g->tl[c->lev], .nt = g->nt[c->lev]};
    grid(g->n, c->lev, p.n);
    if (g->sD) p.z0 = g->sz0 >> c->lev, p.Vg = (size_t)(g->sD >> c->lev) * p.n[1] * p.n[2];   /* a slab: the window's SR keys */
    p.s2wl = s2wl(g->r, i), p.s2bwd = bwd;
    if (bwd) { p.mask1 = x1; p.mh = xh / 32; p.y1 = y1; p.yh = y1 ? xh / 32 : 0; }
    else { p.x1 = x1; p.xh = xh / 32; }
    if (!bwd && ref_stream(g->r, i) >= 0) {   /* the tower's stream (NETSPEC 3): bf16 planes after the MX4 bytes of A[i] (gplan.h) */
        const size_t mb = gplan_mxb(c->co, g->n, c->lev);
        p.yb = (uint16_t *)((uint8_t *)y + mb);
        if (c->kind == RK_RB) p.resb = (const uint16_t *)(res + mb), p.res = nullptr;   /* m_{k-1} as carried */
    }
    if (sub) {
        p.mask1 = nullptr, p.y1 = nullptr, p.mh = p.yh = 0;
        p.co = sub == 1 ? c->co : c->ci - c->co;
        if (sub == 2) p.cb0 = c->co / 32, p.w += (size_t)p.cb0 * (p.ci / 32) * CONV_WSEG;
    }
    conv(&p);
    /* the masked voxels of the tiles the conv computed (NETSPEC 5: every stored tensor is zero in the mask) */
    const uint8_t *mk = g->mk[c->lev], *ts = g->tsk[c->lev];
    if (!g->hm[c->lev][1]) return;   /* no tile of this level is partly masked */
    if (p.yb) mzero_f(p.yb, p.co, mk, p.tl, p.nt, ts, p.n);   /* the stream's bf16 planes, as the head's fp16 ones */
    if (p.K) mzero_f((uint16_t *)y, p.K, mk, p.tl, p.nt, ts, p.n);
    else if (p.yh) {
        mzero_mx(y, 32 * p.yh, 0, 32 * p.yh, mk, p.tl, p.nt, ts, p.n);
        mzero_mx(y1, p.co - 32 * p.yh, 0, p.co - 32 * p.yh, mk, p.tl, p.nt, ts, p.n);
    } else mzero_mx(y, p.co, 0, p.co, mk, p.tl, p.nt, ts, p.n);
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
        if (g->nt[l] && vol(m)) mask_tiles(g->tl[l], g->nt[l], g->mk[l], m, g->tsk[l], g->mcnt + 2 * l);   /* a slab window's deep grids may be empty */
    }
    gpu_down(g->hm, g->mcnt, sizeof g->hm);   /* 48 bytes: which levels have a mask at all */
    for (int l = 0; l < 6; l++) {
        int m[3];
        grid(g->n, l, m);
        if (g->train && (g->hm[l][0] || g->hm[l][1])) wgrad_mask(g->mk[l], m, g->wm[l]);
    }
}
/* stream 0 waits for every host copy still outstanding (the end of a call: the next call reuses the arena) */
static void copies_done(gnet *g)
{
    for (int q = 0; q < g->ncp; q++) if (g->cpw[q] != -2) GPU_CK(cudaStreamWaitEvent(0, (cudaEvent_t)g->cpe[q], 0));
    g->ncp = 0;
}
/* the instance's bytes */
static uint8_t *ip(const gnet *g, int k) { return k < 0 ? nullptr : k == g->xk ? g->xp : k == g->xk2 ? g->xp2 : g->pb + g->pl->in[k].off; }
/* operations from .. to - 1 of the plan (gplan.h) */
static void run(gnet *g, int from, int to)
{
    const ref *r = g->r;
    const gplan *P = g->pl;
    const int *n = g->n, dv = !g->fP;
    const uint64_t step = g->fstep;
    for (int k = from; k < to; k++) {
        const gp_op *o = &P->op[k];
        const int i = o->i;
        for (int q = 0; q < g->ncp; q++)   /* copies this operation must see finished */
            if (g->cpw[q] == k) GPU_CK(cudaStreamWaitEvent(0, (cudaEvent_t)g->cpe[q], 0)), g->cpw[q] = -2;
        const refcv *c = i >= 0 && i < REF_NCONV ? &r->cv[i] : nullptr;
        uint8_t *in0 = ip(g, o->in[0]), *in1 = ip(g, o->in[1]), *in2 = ip(g, o->in[2]), *in3 = ip(g, o->in[3]), *out = ip(g, o->out[0]);
        const int fwd = k < P->bound;   /* the forward itself (taps, hooks) or the backward's recompute */
        int m[3], f[3];
        switch (o->op) {
        case GO_X:
            expand(g->ct, vol(n), out);
            g->x = out;
            tick(g, NG_ELEM);
            break;
        case GO_FOLD:   /* fold_l = fold(e_{l-1}b): the input of e_la (conv 2l) */
            grid(n, i - 1, f);
            fold(in0, r->cv[2 * i].ci / 8, 0, r->cv[2 * i].ci / 8, f, out, r->cv[2 * i].ci, 0);
            tick(g, NG_ELEM);
            break;
        case GO_FWD: {
            const int h = c->kind == RK_DA ? c->co : 0;
            cv(g, i, 0, in0, in2, nullptr, out, 0, in1, h, nullptr, 0);
            tick(g, NG_FWD);
            g->pi[g->ne - 1] = i;
            if (i < REF_HEAD) {
                g->a[i] = out;
                if (fwd) tap(g, 4, i, out);
            } else tap(g, 6, 0, out);
            break;
        }
        case GO_UNFOLD: {
            const int u = 28 + 3 * (4 - i);
            grid(n, i, m);
            unfold_m(in0, r->cv[u].co, 0, r->cv[u].co / 8, m, out, r->cv[u].co / 8, 0, lmask(g, i));
            tick(g, NG_ELEM);
            break;
        }
        case GO_PROBS:
            probs((const uint16_t *)in0, vol(n), out);
            if (lmask(g, 0)) mzero8(out, g->mk[0], vol(n), REF_K);   /* masked voxels: 0 for every class */
            tick(g, NG_LOSS);
            break;
        case GO_BOUND: case GO_END: case GO_IN:
            break;
        case GO_D2H: case GO_H2D: {   /* on the copy stream, after what stream 0 has issued so far */
            if (g->ncp == GN_CP) { fprintf(stderr, "net_gpu: more than %d host copies in a call\n", GN_CP); abort(); }
            const int q = g->ncp++, d2h = o->op == GO_D2H;
            const gp_inst *t = &P->in[d2h ? o->in[0] : o->out[0]];
            GPU_CK(cudaEventRecord((cudaEvent_t)g->cpr[q], 0));
            GPU_CK(cudaStreamWaitEvent((cudaStream_t)g->cs, (cudaEvent_t)g->cpr[q], 0));
            uint8_t *h = g->hpin + P->hoff[i], *dv8 = g->pb + t->off;
            GPU_CK(cudaMemcpyAsync(d2h ? (void *)h : dv8, d2h ? (const void *)dv8 : h, t->bytes, d2h ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, (cudaStream_t)g->cs));
            GPU_CK(cudaEventRecord((cudaEvent_t)g->cpe[q], (cudaStream_t)g->cs));
            g->cpw[q] = o->aux;   /* -1: no reader or writer in this call; waited for at its end */
            g->cpb[q] = t->bytes;
            break;
        }
        case GO_WG: {
            grid(n, c->lev, m);
            /* a slab: the window's keys, its own output planes only, summed into the conv's sums (zeroed at the step's start) */
            /* stride-2 e_la: the taps dead for a fold block's phase are not multiplied (s2wl, either way) */
            const wgrad_glob gl = {g->sz0 >> c->lev, g->sD >> c->lev, g->zlo >> c->lev, g->zhi >> c->lev, 1, s2wl(r, i)}, g2 = {.s2wl = gl.s2wl};
            const wgrad_glob *gp = g->wz ? &gl : g2.s2wl ? &g2 : nullptr;
            float *G = g->wz ? g->gacc[i] : g->G;
            double *gb = g->wz ? g->gbacc[i] : g->gb + wpack_boff(r, i);
            for (int s = 0, ns = wgrad_slabs_g(c->ci, c->co, m, gp); s < ns; s++) {
                wgrad_prep_g(in0, c->co, in1, in2, c->kind == RK_DA ? c->co : 0, c->ci, c->relu, m, mx_seed(r->run, step, i, 2), out, s, wmask(g, c->lev), gp);
                tick(g, NG_WPREP);
                wgrad_mm_g(c->co, c->ci, m, out, G, gb, s, wmask(g, c->lev), gp);
                tick(g, NG_WMM);
            }
            if (g->wz) {   /* through the standardisation once at the step's end */
            } else if (dv) {   /* through the standardisation into the flat device gradient */
                const gpack_cv pc = gnet_pcv(r, i);
                gpack_grad(&pc, g->dP, g->wst + 3 * wpack_boff(r, i), g->G, g->gb + wpack_boff(r, i), g->dg);
                tick(g, NG_WSB);
            } else {   /* G and gb of conv i to the host as soon as they exist: the host maps them while the GPU goes on */
                GPU_CK(cudaMemcpyAsync(g->hG + c->wo, g->G, 27 * (size_t)c->ci * c->co * 4, cudaMemcpyDeviceToHost, 0));
                GPU_CK(cudaMemcpyAsync(g->hgb + wpack_boff(r, i), g->gb + wpack_boff(r, i), (size_t)c->co * 8, cudaMemcpyDeviceToHost, 0));
                GPU_CK(cudaEventRecord((cudaEvent_t)g->dn[i], 0));
                tick(g, NG_DOWN);
            }
            break;
        }
        case GO_BWD: {
            /* res: the gradient that meets this one before its rounding (r_ka: dL/dm_k; e_la: the folded skip part; u_l: a tap
               gradient, only when one was handed in) */
            const uint8_t *res = in3;
            if (c->kind == RK_U && !g->tgon[c->l + 1]) res = nullptr;
            const int da = c->kind == RK_DA;
            if (o->sub) {   /* half of a split d_la: the up part's mask is u_l's, the skip part's e_lb's */
                cv(g, i, 1, in0, nullptr, o->sub == 1 ? in1 : in2, out, mx_seed(r->run, step, i, 1), nullptr, 0, nullptr, o->sub);
                tick(g, NG_BWD);
                tap(g, o->sub == 1 ? 1 : 5, c->l, out);
                break;
            }
            cv(g, i, 1, in0, res, in1, out, mx_seed(r->run, step, i, 1), in2, da ? c->co : 0, da ? ip(g, o->out[1]) : nullptr, 0);
            tick(g, NG_BWD);
            if (c->kind == RK_EA) tap(g, 2, c->l, out);
            else if (da) tap(g, 1, c->l, out), tap(g, 5, c->l, ip(g, o->out[1]));
            else tap(g, 0, i - 1, out);
            break;
        }
        case GO_GFOLD: {   /* the skip part of dL/dconcat_l folded: the residual of e_{l+1}a */
            const int w = r->cv[2 * (i + 1)].ci / 8;
            grid(n, i, f);
            fold(in0, w, 0, w, f, out, r->cv[2 * (i + 1)].ci, 0);
            tick(g, NG_ELEM);
            break;
        }
        case GO_GUNF: {   /* dL/dfold_l -> dL/de_{l-1}b */
            const int w = c->ci / 8;
            grid(n, c->lev - 1, f);
            unfold_m(in0, c->ci, 0, w, f, out, w, 0, lmask(g, c->lev - 1));
            tick(g, NG_ELEM);
            tap(g, 0, i - 1, out);
            break;
        }
        case GO_GUPF:   /* dL/du_l: the fold of the up half of dL/dconcat_l */
            grid(n, c->lev, m);
            fold(in0, c->co, 0, c->co, m, out, 8 * c->co, 0);
            tick(g, NG_ELEM);
            tap(g, 0, i - 1, out);
            break;
        }
    }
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
    copies_done(g);
    setup(g, n, 1, lev);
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
    run(g, 0, g->pl->bound);
}
uint16_t *gnet_logits(gnet *g)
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
    if (g->pl->tap[level] < 0) {
        fprintf(stderr, "gnet_tap: the feature of level %d was not kept after the forward (training: gnet_taps; inference: gnet_keep)\n", level);
        abort();
    }
    int m[3];
    grid(g->n, level, m);
    mxdec_f(ip(g, g->pl->tap[level]), g->r->cv[i].co, vol(m), buf);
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
    const int full = g->last == REF_HEAD, lo = g->flev;
    const size_t V = vol(g->n);
    const float *P = g->fP;
    const int dv = !P;
    double loss = 0, t;
    int top = g->last;
    if (full) {
        if (!g->gzon && !g->fset) { fprintf(stderr, "gnet_bwd: a forward without set and weight needs the caller's loss (gnet_gz)\n"); abort(); }
        if (!g->gzon) loss = setloss(g->logit, g->set, g->wt, V, mx_seed(r->run, g->fstep, REF_NCONV, 1), g->gz);
        g->gzon = 0;
        tick(g, NG_LOSS);
        tap(g, 3, 0, g->gz);
    } else if (!g->tgon[lo]) top = -1;   /* a stopped forward without its tap gradient: no gradient at all */
    if (top >= 0) run(g, g->pl->bound + 1, g->pl->no);
    copies_done(g);
    g->fst = 0;
    memset(g->tgon, 0, sizeof g->tgon);
    r->bad = !fp_isfinite(loss);
    if (dv) {
        tally(g);
        if (top >= 0 && g->pl->c.lev < 0) memcpy(g->mt, g->ms, sizeof g->mt);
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
    copies_done(g);
    setup(g, n, 0, lev);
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
    g->fP = nullptr;
    run(g, 0, g->pl->no);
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
    copies_done(g);
    setup(g, n, 0, -1);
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
    run(g, 0, g->pl->no);
    gpu_down(prob, g->prob, V * REF_K);
    tick(g, NG_DOWN);
    tally(g);
}

/* ---------------- inference in z-slabs (r6 phase a) ---------------- */
/* planes z0 .. z0 + np - 1 of an MX4 tensor of nb blocks, from one of V1 voxels per block (plane hw voxels) into another of V2 */
static void slab_copy(uint8_t *dst, size_t V2, int dz, const uint8_t *src, size_t V1, int sz, int np, size_t hw, int nb)
{
    for (int b = 0; b < nb; b++) {
        GPU_CK(cudaMemcpyAsync(dst + ((size_t)b * V2 + (size_t)dz * hw) * 16, src + ((size_t)b * V1 + (size_t)sz * hw) * 16, (size_t)np * hw * 16, cudaMemcpyDeviceToDevice, 0));
        GPU_CK(cudaMemcpyAsync(dst + (size_t)nb * V2 * 16 + (size_t)b * V2 + (size_t)dz * hw, src + (size_t)nb * V1 * 16 + (size_t)b * V1 + (size_t)sz * hw,
                               (size_t)np * hw, cudaMemcpyDeviceToDevice, 0));
    }
}
/* the calls of the three phases: E (a slab: e_0a, e_0b, fold, e_1a -> e_1a's output), C (the window: convs 3 .. 39 from e_1a's output,
   the caller's, to d_1b's output), D (a slab: e_0a, e_0b again, u_0 from d_1b's output, the caller's, d_0a, d_0b, the head, the
   probabilities) */
enum { SL_A2 = 2, SL_A39 = 39 };
static gp_call slcall(const ref *r, int ph, const int n[3])
{
    gp_call c = {{n[0], n[1], n[2]}, 0, -1, 0, 0, r->K};
    const uint64_t all = (2ull << REF_HEAD) - 1;
    if (ph == 0) c.skip = all & ~7ull, c.out = 1ull << SL_A2;
    else if (ph == 1) c.skip = 7ull | (all & ~((2ull << SL_A39) - 1)), c.out = 1ull << SL_A39, c.alias = 1;
    else c.skip = ((2ull << SL_A39) - 1) & ~3ull;
    return c;
}
/* the halo of each phase's slab (planes on each side: E 4, D 5 rounded to even, so that every level-1 cell lies in one slab) */
static const int SL_H[3] = {4, 0, 6};
static size_t slneed(gnet *g, int ph, const int n[3])
{
    static thread_local gplan P;
    const gp_call c = slcall(g->r, ph, n);
    if (gplan_make(&P, g->r, &c, &(gp_pol){})) abort();
    return fixed(g, n, 0, nullptr) + P.peak + slack(n);
}
static int slab_s(int S, int D) { if (S <= 0 || S > D) S = D; return S & ~1; }
size_t gnet_bytes_slab(const ref *r, const int n[3], int S)
{
    gnet g = {.r = (ref *)r};
    S = slab_s(S, n[0]);
    size_t R = slneed(&g, 1, n);
    for (int ph = 0; ph < 3; ph += 2) {
        const int b[3] = {S + 2 * SL_H[ph] < n[0] ? S + 2 * SL_H[ph] : n[0], n[1], n[2]};
        const size_t q = slneed(&g, ph, b);
        R = q > R ? q : R;
    }
    const int a2 = r->cv[SL_A2].co, a39 = r->cv[SL_A39].co;
    const size_t p2 = gplan_mxb(a2, n, 1), p39 = gplan_mxb(a39, n, 1);
    return al(R) + (p2 > p39 ? p2 : p39);
}
/* one phase's plan laid out at the arena's start (the persistent tensors lie beyond it) */
static void slphase(gnet *g, int ph, const int n[3])
{
    const gp_call c = slcall(g->r, ph, n);
    if (!g->pl) g->pl = malloc(sizeof *g->pl);
    if (!g->plok || memcmp(&c, &g->pl->c, sizeof c)) {
        if (gplan_make(g->pl, g->r, &c, &(gp_pol){})) abort();
        g->plok = 2;   /* a slab plan: the next ordinary call plans again */
    }
    lay(g, n, 0);
}
static int slinst(const gplan *P, int op, int k, int i)
{
    for (int q = 0; q < P->no; q++) {
        const gp_op *o = &P->op[q];
        if (o->op == op && o->out[0] >= 0 && P->in[o->out[0]].k == k && P->in[o->out[0]].i == i) return o->out[0];
    }
    return -1;
}
void gnet_infer_slab(gnet *g, const float *P, const uint8_t *ct, const int n[3], uint8_t *prob, int S)
{
    const ref *r = g->r;
    const size_t V = vol(n), hw = (size_t)n[1] * n[2];
    size_t i = 0;
    g->fst = 0;
    while (i < V && !ct[i]) i++;
    if (i == V) { memset(prob, 0, V * REF_K); return; }
    memset(g->ms, 0, sizeof g->ms);
    memset(g->hs, 0, sizeof g->hs);
    copies_done(g);
    S = slab_s(S, n[0]);
    const size_t cap = gnet_bytes_slab(r, n, S) + 4096;
    if (cap > g->cap) {
        if (g->cap) gpu_close();
        g->cap = cap;
        gpu_open(g->dev, g->cap);
        g->wok = 0;
    }
    g->ne = 0;
    tick(g, NG_UP);
    /* the persistent whole level-1 tensor beyond the phases' region: e_1a's output, then d_1b's */
    size_t R = slneed(g, 1, n);
    for (int ph = 0; ph < 3; ph += 2) {
        const int b[3] = {S + 2 * SL_H[ph] < n[0] ? S + 2 * SL_H[ph] : n[0], n[1], n[2]};
        const size_t q = slneed(g, ph, b);
        R = q > R ? q : R;
    }
    gpu_reset(0);
    uint8_t *pers = (uint8_t *)gpu_alloc(0) + al(R);
    const int n1[3] = {n[0] / 2, n[1] / 2, n[2] / 2};
    const size_t V1 = vol(n1), hw1 = (size_t)n1[1] * n1[2];
    g->xk = -1;
    g->last = REF_HEAD;
    int first = 1;
    /* E: per slab [z0, z1) of the window, e_1a's output of its level-1 planes into the persistent tensor */
    for (int z0 = 0; z0 < n[0]; z0 += S) {
        const int z1 = z0 + S < n[0] ? z0 + S : n[0], b0 = z0 - SL_H[0] > 0 ? z0 - SL_H[0] : 0, b1 = z1 + SL_H[0] < n[0] ? z1 + SL_H[0] : n[0];
        const int bn[3] = {b1 - b0, n[1], n[2]};
        slphase(g, 0, bn);
        if (first) {   /* the weights: their place is the same in every phase */
            if (g->wok != 1 && !P) dpack(g, g->dE, 0), tick(g, NG_PACK);
            else if (g->wok != 1) {
                const double t = now();
                wpack(g->r, P, g->hw, nullptr, g->hb);
                g->hs[NH_PACK] = 1e3 * (now() - t);
                gpu_up(g->w, g->hw, wpack_woff(g->r, REF_NCONV));
                gpu_up(g->bias, g->hb, wpack_boff(g->r, REF_NCONV) * 4);
            }
            g->wok = 1;
            first = 0;
        }
        gpu_up(g->ct, ct + (size_t)b0 * hw, (size_t)(b1 - b0) * hw);
        tick(g, NG_UP);
        gmask(g);
        tick(g, NG_ELEM);
        run(g, 0, g->pl->no);
        const int a = slinst(g->pl, GO_FWD, GT_A, SL_A2);
        slab_copy(pers, V1, z0 / 2, ip(g, a), vol((int[3]){bn[0] / 2, n1[1], n1[2]}), (z0 - b0) / 2, (z1 - z0) / 2, hw1, r->cv[SL_A2].co / 32);
        tick(g, NG_ELEM);
    }
    /* C: the coarse net on the whole window, reading e_1a's output in place; d_1b's output to the persistent tensor */
    slphase(g, 1, n);
    gpu_up(g->ct, ct, V);
    tick(g, NG_UP);
    gmask(g);
    tick(g, NG_ELEM);
    g->xk = slinst(g->pl, GO_IN, GT_A, SL_A2), g->xp = pers;
    run(g, 0, g->pl->no);
    g->xk = -1;
    const int a39 = slinst(g->pl, GO_FWD, GT_A, SL_A39);
    GPU_CK(cudaMemcpyAsync(pers, ip(g, a39), g->pl->in[a39].bytes, cudaMemcpyDeviceToDevice, 0));
    tick(g, NG_ELEM);
    /* D: per slab, the level-0 decoder and the head; the probabilities of the slab's own planes to the host */
    for (int z0 = 0; z0 < n[0]; z0 += S) {
        const int z1 = z0 + S < n[0] ? z0 + S : n[0], b0 = z0 - SL_H[2] > 0 ? z0 - SL_H[2] : 0, b1 = z1 + SL_H[2] < n[0] ? z1 + SL_H[2] : n[0];
        const int bn[3] = {b1 - b0, n[1], n[2]};
        slphase(g, 2, bn);
        gpu_up(g->ct, ct + (size_t)b0 * hw, (size_t)(b1 - b0) * hw);
        tick(g, NG_UP);
        gmask(g);
        const int a = slinst(g->pl, GO_IN, GT_A, SL_A39);
        slab_copy(ip(g, a), vol((int[3]){bn[0] / 2, n1[1], n1[2]}), 0, pers, V1, b0 / 2, bn[0] / 2, hw1, r->cv[SL_A39].co / 32);
        tick(g, NG_ELEM);
        run(g, 0, g->pl->no);
        const size_t Vb = vol(bn);
        for (int k = 0; k < REF_K; k++) gpu_down(prob + (size_t)k * V + (size_t)z0 * hw, g->prob + (size_t)k * Vb + (size_t)(z0 - b0) * hw, (size_t)(z1 - z0) * hw);
        tick(g, NG_DOWN);
    }
    g->fst = 2;
    tally(g);
    g->plok = 0;
}

/* ---------------- training in z-slabs (r6 phase b) ---------------- */
/* Phases of a step, with slab [z0, z1) of the window:
     E fwd  (slab, halo 4, inference plan): e_1a's output of the slab's level-1 planes into the whole tensor P2;
     C fwd  (window, inference plan): convs 3 .. 39 reading P2 in place; d_1b's output to P39;
     D      (slab, halo 10): e_0a, e_0b, u_0 from P39, d_0a, d_0b, the head, the loss of the slab's planes (gz on every plane);
            backward of the head .. u_0: dL/d(d_1b) of the slab's level-1 planes into G39, the skip gradient of d_0a into GS0;
     C      (window): convs 3 .. 39 again and their backward from G39 (in place); dL/d(e_1a) to G2 (P39's bytes);
     E      (slab, halo 4): e_0a, e_0b, e_1a and their backward from G2 and GS0.
   A slab's convs, weight gradients and loss draw the window's SR keys (conv_p z0 / Vg, wgrad_glob, setloss_r), so the slabs give the
   window's numbers; its weight gradients count only its own output planes (wgrad_glob zlo / zhi). Its gradient there is exact when every plane the chain
   back from it reads lies inside the slab window: D's backward reads gz up to 5 planes beyond the slab, its forward the inputs up to
   5 more (10); E's weight gradients read e_0b up to 2 planes beyond, computed from ct 2 more (4). Halos even: level-1 planes whole */
enum { SG_ET = 4, SG_DT = 10, SG_N = 7 };
static const int SG_CONV[SG_N] = {0, 1, 2, 40, 41, 42, 43};
static gp_call sgcall(const ref *r, int ph, const int n[3])
{
    gp_call c = {{n[0], n[1], n[2]}, 1, -1, 0, 0, r->K};
    const uint64_t all = (2ull << REF_HEAD) - 1, to39 = (2ull << SL_A39) - 1;
    c.wzr = ph != 1;
    if (ph == 0) c.skip = to39 & ~3ull, c.nob = 3ull, c.gout = 1ull << SL_A39, c.gsout = 1;   /* D */
    else if (ph == 1) c.skip = 7ull | (all & ~to39), c.gin = 1ull << SL_A39, c.gout = 1ull << SL_A2, c.alias = 3;   /* C */
    else c.skip = all & ~7ull, c.gin = 1ull << SL_A2, c.gsin = 1;   /* E */
    return c;
}
static size_t sgneed(gnet *g, int ph, const int n[3])
{
    static thread_local gplan P;
    const gp_call c = sgcall(g->r, ph, n);
    if (gplan_make(&P, g->r, &c, &(gp_pol){})) abort();
    return fixed(g, n, 1, nullptr) + P.peak + slack(n);
}
static void sgphase(gnet *g, int ph, const int n[3])
{
    const gp_call c = sgcall(g->r, ph, n);
    if (!g->pl) g->pl = malloc(sizeof *g->pl);
    if (!g->plok || memcmp(&c, &g->pl->c, sizeof c)) {
        if (gplan_make(g->pl, g->r, &c, &(gp_pol){})) abort();
        g->plok = 2;
    }
    lay(g, n, 1);
}
/* the last instance of tensor (k, i) in plan P */
static int sgfind(const gplan *P, int k, int i)
{
    for (int q = P->ni - 1; q >= 0; q--) if (P->in[q].k == k && P->in[q].i == i) return q;
    fprintf(stderr, "gnet_grad_slab: no %s %d in the plan\n", gplan_kind(k), i);
    abort();
}
static void sgwin(int z0, int S, int H, int D, int *z1, int *b0, int *b1)
{
    *z1 = z0 + S < D ? z0 + S : D;
    *b0 = z0 - H > 0 ? z0 - H : 0;
    *b1 = *z1 + H < D ? *z1 + H : D;
}
/* the arena (the largest phase) and the persistent bytes beyond it: P2, P39 / G2, G39, GS0, the clipped gy, the slab convs' sums */
static void sgsize(gnet *g, const int n[3], int S, size_t *R, size_t *pb)
{
    const ref *r = g->r;
    const int bE[3] = {S + 2 * SG_ET < n[0] ? S + 2 * SG_ET : n[0], n[1], n[2]}, bD[3] = {S + 2 * SG_DT < n[0] ? S + 2 * SG_DT : n[0], n[1], n[2]};
    size_t a = slneed(g, 0, bE), q;
    if ((q = slneed(g, 1, n)) > a) a = q;
    if ((q = sgneed(g, 0, bD)) > a) a = q;
    if ((q = sgneed(g, 1, n)) > a) a = q;
    if ((q = sgneed(g, 2, bE)) > a) a = q;
    *R = al(a);
    const size_t p39 = gplan_mxb(r->cv[SL_A39].co, n, 1), g2 = gplan_mxb(r->cv[SL_A2].co, n, 1);
    size_t b = gplan_mxb(r->cv[SL_A2].co, n, 1) + (p39 > g2 ? p39 : g2) + p39 + gplan_mxb(r->cv[41].co, n, 0);
    for (int k = 0; k < SG_N; k++) {
        const refcv *c = &r->cv[SG_CONV[k]];
        b += al(27 * (size_t)c->ci * c->co * 4) + al((size_t)c->co * 8);
    }
    *pb = b;
}
size_t gnet_bytes_gslab(const ref *r, const int n[3], int S)
{
    gnet g = {.r = (ref *)r};
    size_t R, pb;
    sgsize(&g, n, slab_s(S, n[0]), &R, &pb);
    return R + pb + 4096;
}
static double grad_slab(gnet *g, const uint8_t *ct, const uint8_t *set, const uint8_t *wt, const int n[3], uint64_t step, int S);
/* the per-conv tap hook (intro's statistics, tests) is not called: the slab phases' tensors are not the window's */
double gnet_grad_slab(gnet *g, const uint8_t *ct, const uint8_t *set, const uint8_t *wt, const int n[3], uint64_t step, int S)
{
    void (*tp)(void *, int, int, const uint8_t *) = g->tap;
    g->tap = nullptr;
    const double l = grad_slab(g, ct, set, wt, n, step, S);
    g->tap = tp;
    return l;
}
/* the bytes a training call may take: gnet_budget, else the device memory free now plus the arena held (choose's budget) */
static double tbudget(gnet *g)
{
    if (g->budget) return (double)g->budget;
    size_t fr, tot;
    GPU_CK(cudaMemGetInfo(&fr, &tot));
    double b = (double)fr + (double)g->cap - 2.0 * (1 << 20);
    if (g->go && !g->dA) b -= (double)al(g->r->np * 4);
    if (g->go && !g->dT) b -= (double)al(g->r->np * 4);
    return b;
}
int gnet_slab_plan(gnet *g, const int n[3], int S)
{
    const double b = tbudget(g);
    if (S > 0) {   /* a forced slab size: it must fit too, or the first step dies in an allocation (rev2-new 17) */
        const int s = slab_s(S, n[0]);
        if ((double)gnet_bytes_gslab(g->r, n, s) > b) {
            fprintf(stderr, "gnet: slabs of %d planes of a %dx%dx%d window need %.2f GB, the budget is %.2f GB\n", s, n[0], n[1], n[2], gnet_bytes_gslab(g->r, n, s) * 1e-9, b * 1e-9);
            return -1;
        }
        return s;
    }
    if ((double)gnet_bytes_least(g->r, n, 1, -1, 0, 0) <= b) return 0;
    S = n[0] & ~1;
    while (S > 8 && (double)gnet_bytes_gslab(g->r, n, S) > b) S = S > 64 ? S - 32 : S - 8;
    return (double)gnet_bytes_gslab(g->r, n, S) <= b ? S : -1;
}
static double grad_slab(gnet *g, const uint8_t *ct, const uint8_t *set, const uint8_t *wt, const int n[3], uint64_t step, int S)
{
    ref *r = g->r;
    need_opt(g, "gnet_grad_slab");
    const size_t V = vol(n), hw = (size_t)n[1] * n[2];
    memset(g->ms, 0, sizeof g->ms);
    memset(g->hs, 0, sizeof g->hs);
    copies_done(g);
    S = slab_s(S, n[0]);
    long long sw = 0;   /* the window's loss weight (masked voxels, ct 0, carry none) */
    for (size_t v = 0; v < V; v++) sw += ct[v] ? wt[v] : 0;
    size_t R, pbytes;
    sgsize(g, n, S, &R, &pbytes);
    if (R + pbytes + 4096 > g->cap) {
        if (g->cap) gpu_close();
        g->cap = R + pbytes + 4096;
        gpu_open(g->dev, g->cap);
        g->wok = 0;
    }
    gpu_reset(0);
    uint8_t *q = (uint8_t *)gpu_alloc(0) + R;
    const int n1[3] = {n[0] / 2, n[1] / 2, n[2] / 2};
    const size_t V1 = vol(n1), hw1 = (size_t)n1[1] * n1[2];
    const int c2 = r->cv[SL_A2].co, c39 = r->cv[SL_A39].co, cs = r->cv[41].co;
    uint8_t *P2 = q, *P39 = P2 + gplan_mxb(c2, n, 1);
    const size_t p39 = gplan_mxb(c39, n, 1), g2b = gplan_mxb(c2, n, 1);
    uint8_t *G2 = P39, *G39 = P39 + (p39 > g2b ? p39 : g2b), *GS0 = G39 + p39, *e = GS0 + gplan_mxb(cs, n, 0);
    for (int k = 0; k < SG_N; k++) {
        const refcv *c = &r->cv[SG_CONV[k]];
        g->gacc[SG_CONV[k]] = (float *)e, e += al(27 * (size_t)c->ci * c->co * 4);
        g->gbacc[SG_CONV[k]] = (double *)e, e += al((size_t)c->co * 8);
    }
    for (int k = 0; k < SG_N; k++) {
        const refcv *c = &r->cv[SG_CONV[k]];
        GPU_CK(cudaMemsetAsync(g->gacc[SG_CONV[k]], 0, 27 * (size_t)c->ci * c->co * 4, 0));
        GPU_CK(cudaMemsetAsync(g->gbacc[SG_CONV[k]], 0, (size_t)c->co * 8, 0));
    }
    g->fP = nullptr, g->fstep = step, g->fst = 1, g->gzon = 0, g->fset = 1, g->last = REF_HEAD, g->flev = 0;
    memset(g->tgon, 0, sizeof g->tgon);
    g->xk = g->xk2 = -1;
    g->ne = 0;
    tick(g, NG_UP);
    int first = 1, z1, b0, b1;
    /* E fwd */
    for (int z0 = 0; z0 < n[0]; z0 += S) {
        sgwin(z0, S, SG_ET, n[0], &z1, &b0, &b1);
        const int bn[3] = {b1 - b0, n[1], n[2]};
        slphase(g, 0, bn);
        if (first) {
            if (g->wok != 3) dpack(g, g->dP, 1);
            g->wok = 3;
            GPU_CK(cudaMemsetAsync(g->dg + r->soff, 0, 8 * 4, 0));   /* the residual scales' gradients are summed by atomics */
            tick(g, NG_PACK);
            first = 0;
        }
        gpu_up(g->ct, ct + (size_t)b0 * hw, (size_t)(b1 - b0) * hw);
        tick(g, NG_UP);
        gmask(g);
        tick(g, NG_ELEM);
        run(g, 0, g->pl->no);
        slab_copy(P2, V1, z0 / 2, ip(g, sgfind(g->pl, GT_A, SL_A2)), vol((int[3]){bn[0] / 2, n1[1], n1[2]}), (z0 - b0) / 2, (z1 - z0) / 2, hw1, c2 / 32);
        tick(g, NG_ELEM);
    }
    /* C fwd */
    slphase(g, 1, n);
    gpu_up(g->ct, ct, V);
    tick(g, NG_UP);
    gmask(g);
    tick(g, NG_ELEM);
    g->xk = slinst(g->pl, GO_IN, GT_A, SL_A2), g->xp = P2;
    run(g, 0, g->pl->no);
    g->xk = -1;
    GPU_CK(cudaMemcpyAsync(P39, ip(g, sgfind(g->pl, GT_A, SL_A39)), p39, cudaMemcpyDeviceToDevice, 0));
    tick(g, NG_ELEM);
    /* D */
    double loss = 0;
    for (int z0 = 0; z0 < n[0]; z0 += S) {
        sgwin(z0, S, SG_DT, n[0], &z1, &b0, &b1);
        const int bn[3] = {b1 - b0, n[1], n[2]};
        const size_t Vb = vol(bn), Vb1 = vol((int[3]){bn[0] / 2, n1[1], n1[2]});
        sgphase(g, 0, bn);
        gpu_up(g->ct, ct + (size_t)b0 * hw, Vb);
        gpu_up(g->set, set + (size_t)b0 * hw, Vb);
        gpu_up(g->wt, wt + (size_t)b0 * hw, Vb);
        tick(g, NG_UP);
        gmask(g);
        if (lmask(g, 0)) mzero8(g->wt, g->mk[0], Vb, 1);
        slab_copy(ip(g, sgfind(g->pl, GT_A, SL_A39)), Vb1, 0, P39, V1, b0 / 2, bn[0] / 2, hw1, c39 / 32);
        tick(g, NG_ELEM);
        g->wz = 1, g->zlo = z0 - b0, g->zhi = z1 - b0, g->sz0 = b0, g->sD = n[0];
        run(g, 0, g->pl->bound);
        loss += setloss_r(g->logit, g->set, g->wt, Vb, mx_seed(r->run, step, REF_NCONV, 1), g->gz, sw, (size_t)(z0 - b0) * hw, (size_t)(z1 - b0) * hw,
                          (size_t)b0 * hw);
        tick(g, NG_LOSS);
        run(g, g->pl->bound + 1, g->pl->no);
        slab_copy(G39, V1, z0 / 2, ip(g, sgfind(g->pl, GT_G, SL_A39)), Vb1, (z0 - b0) / 2, (z1 - z0) / 2, hw1, c39 / 32);
        slab_copy(GS0, V, z0, ip(g, sgfind(g->pl, GT_GS, 0)), Vb, z0 - b0, z1 - z0, hw, cs / 32);
        tick(g, NG_ELEM);
    }
    g->wz = g->sD = 0;
    /* C */
    sgphase(g, 1, n);
    gpu_up(g->ct, ct, V);
    tick(g, NG_UP);
    gmask(g);
    tick(g, NG_ELEM);
    g->xk = slinst(g->pl, GO_IN, GT_A, SL_A2), g->xp = P2;
    g->xk2 = sgfind(g->pl, GT_G, SL_A39), g->xp2 = G39;
    run(g, 0, g->pl->no);
    g->xk = g->xk2 = -1;
    GPU_CK(cudaMemcpyAsync(G2, ip(g, sgfind(g->pl, GT_G, SL_A2)), g2b, cudaMemcpyDeviceToDevice, 0));
    tick(g, NG_ELEM);
    /* E */
    for (int z0 = 0; z0 < n[0]; z0 += S) {
        sgwin(z0, S, SG_ET, n[0], &z1, &b0, &b1);
        const int bn[3] = {b1 - b0, n[1], n[2]};
        const size_t Vb = vol(bn), Vb1 = vol((int[3]){bn[0] / 2, n1[1], n1[2]});
        sgphase(g, 2, bn);
        gpu_up(g->ct, ct + (size_t)b0 * hw, Vb);
        tick(g, NG_UP);
        gmask(g);
        slab_copy(ip(g, sgfind(g->pl, GT_G, SL_A2)), Vb1, 0, G2, V1, b0 / 2, bn[0] / 2, hw1, c2 / 32);
        slab_copy(ip(g, sgfind(g->pl, GT_GS, 0)), Vb, 0, GS0, V, b0, bn[0], hw, cs / 32);
        tick(g, NG_ELEM);
        g->wz = 1, g->zlo = z0 - b0, g->zhi = z1 - b0, g->sz0 = b0, g->sD = n[0];
        run(g, 0, g->pl->no);
    }
    g->wz = g->sD = 0;
    /* the slab convs' summed gradients through the standardisation */
    for (int k = 0; k < SG_N; k++) {
        const int i = SG_CONV[k];
        const gpack_cv pc = gnet_pcv(r, i);
        gpack_grad(&pc, g->dP, g->wst + 3 * wpack_boff(r, i), g->gacc[i], g->gbacc[i], g->dg);
    }
    tick(g, NG_WSB);
    copies_done(g);
    g->fst = 0;
    r->bad = !fp_isfinite(loss);
    tally(g);
    g->plok = 0;
    return loss;
}

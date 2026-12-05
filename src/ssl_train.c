/* The self-distillation part of a training step (ssl_train.h). One step of P source places:
     1. P draws of the two-view loader (2 globals of 224^3, 8 locals of 96^3; long-range draws are 2 globals of 512^3);
     2. the crops packed into arenas (arena.h, 32-voxel separators), globals and locals apart: the same packing for the teacher's
        unmasked globals and the student's masked ones;
     3. w_sd: per global arena the teacher's forward to d_3 (gteacher_fwd), its global tokens (one slot per global crop) and its
        dense rows (the d_3 cells that a scored masked token of the OTHER view maps to), then ssl_teacher_end;
     4. per student global arena a forward (whole when w_mgm: the head's grey rows; else to d_3), the DINO + KoLeo gradient at the
        bottleneck and the iBOT gradient at d_3 handed in (gnet_tap_grad), the MGM gradient packed as the logit gradient
        (ssl_gz_pack, rows other than the grey ones zero: unlabelled data has no target), backward, GA_ADD;
     5. w_sd: per student local arena a forward stopped at the bottleneck, DINO against both teacher slots of its place, backward
        from that tap alone, GA_ADD.
   Pairs of a step (DINO's normaliser): a global crop against the other view's slot (2 per place), a local crop against both
   slots (16 per place); KoLeo on the global crops (2 per place). */
#include "ssl_train.h"
#ifdef __cplusplus
extern "C" {
#endif
void ssl_relseg(const float *a, const float *b, const size_t *off, const size_t *len, int nseg, double *acc, double *out);   /* ssl_bstep.cu */
#ifdef __cplusplus
}
#endif
#include "ssl_head.h"
#include "ssl_geom.h"
#include "ssl_head_k.h"   /* the centre (struct ssl), for the monitor */
#include "ssl_data.h"
#include "data.h"   /* data_host_room */
#include "ssl_views.h"
#include "ssl_watch.h"
#include "ssl_aux.h"
#include "ssl_ln.h"
#include "ssl_koleo.h"
#include "ssl_anchor.h"
#include "mon.h"
#include "zarr.h"
#include "json.h"
#include <ftw.h>
#include <sys/stat.h>
#include <unistd.h>
#include "net_gpu.h"
#include "gopt.h"
#include "arena.h"
#include "mx.h"
#include "opt_k.h"
#include "ultra.h"
#include "gpu.h"
#include "fp.h"
#include "mon.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <pthread.h>

/* the head's rows: ref.h's row groups (REF_ROW_*); MGM needs the grey group, K >= REF_ROW_SURF */
enum { MAXP = 64 };
typedef struct sprep sprep;
typedef struct sprep_q sprep_q;
struct ssl_train;
static void prep_stop(struct ssl_train *);

struct ssl_train {
    cfg c;
    gnet *g;
    ssl *s;
    ssld_src *S;
    ssld_loader *L;
    uint64_t next;          /* the loader's next draw */
    int taps, K;            /* gnet_taps levels; the head's rows */
    size_t maxvox;
    float *d5, *g5, *d3, *g3, *sc;   /* device: taps and their gradients at the largest arena; */
    uint8_t *m5, *tg, *mk;  /* level-5 skip mask, MGM target and voxel mask (arena-sized) */
    float scale[32];
    FILE *log, *man, *mon;
    struct mon *ms;         /* the run's metrics stream (mon.h), not owned */
    double sg, sd;          /* usage entropies at the previous monitor read, as shares of their maximum */
    double ptg, ptd;        /* the targets' per-row entropies at the previous monitor read */
    int nmon;
    /* since the previous monitor read: the losses summed over steps (iBOT and MGM over the steps that had any of their tokens or voxels:
       a step whose globals are both unmasked, upstream's mask probability 0.5 per view, has neither), and those step counts */
    double md, mi, mm;
    int mn, mni, mnm;
    /* cfg upd_log: the relative update of the first steps (upd.tsv): masters and heads before the step's apply */
    float *P0, *P1, *H0;   /* host copies of the masters before / after the step and of the heads before (cfg upd_log only) */
    float *dP0;            /* device: the backbone's conv weights before the step (w_sd: the heads' step is derived from the backbone's) */
    double *dacc;          /* device scratch of ssl_relseg */
    int snapped, napply, rel;   /* ssl_cfg rel: the heads' step is derived from the backbone's */
    size_t roff[REF_NCONV], rlen[REF_NCONV];
    double *cen0;          /* the centre at the previous monitor read */
    double avail;          /* device bytes for an arena (the budget of ssl_train_open) */
    int best_seen, mstep;  /* the step of the last ink probe looked at, of the last monitor read; the best probe's AUC so far */
    double best_auc;
    int keep;              /* gnet_keep: the levels readable after a teacher forward (3, 5; every level when the watch reads features) */
    int said;
    /* teacher drift: the teacher's global embeddings of a fixed set of crops (DRIFT_N teacher views of draws far from the run's),
       compared with the previous monitor read: how stale a queued teacher row may be */
    uint8_t *dv[8];
    int dn, dside;
    float *dz0;
    double rsum;           /* the backbone's relative updates since the previous monitor read */
    int rn;
    int nupd;
    FILE *upd;
    uint64_t lstep;
    sprep_q *Q;             /* the prep thread (started by the first ssl_train_step) */
    char out[1024];
    sslw *w;               /* the learning-quality records (ssl_watch.h); nullptr: off */
    uint8_t *did;          /* device: the MGM crop-id plane of an arena (the watch's per-source MGM) */
    double *tl;            /* host: per-token losses of the last student call (ssl_tok_losses) */
    /* cfg ssl_views gpu: the views are made on the device (ssl_views.h) straight into dA, an arena of up to maxvox voxels; the prep
       thread keeps the step's samples (their regions) instead of building host arenas */
    sviews *sv;
    uint8_t *dA;
    /* cfg vic / mgm_d1 (ssl_aux.h): the d_1 grey head, its tap and gradient buffers; the vic anchors (levels 5, 3), host scratch, the
       level-3 mask, the device scratch of the vic gradient, its balancer EMAs; the vic loss since the previous monitor read */
    ssl_mgm1 *m1;
    float *d1, *g1, *dvg;
    uint8_t *m3;
    ssl_vic *va[2];
    double vema[2][2], vsum;
    int vn;
    float *hx, *hg, *hr, *hgr;
    uint8_t *hm;
    float *x5, *x3;        /* cfg ssl_headnorm: the student's normalised taps the heads read (ssl_ln.h); d5 / d3 keep the stored taps */
    sslk *kb;              /* cfg ssl_headnorm: KoLeo on the backbone's pooled global token (ssl_koleo.h), weight kw; the heads' KoLeo is off */
    double kw;
    int nkol;
    int alev;              /* cfg anchor_levels, the levels the student reaches (ssl_anchor.h) */
    ssl_anchor anc[6];
    float *ax, *ag;        /* a level's tap and the anchor's gradient (levels without a buffer of their own) */
    uint8_t *amk;          /* a level's skip mask */
    double *ad2;           /* the anchor's device moments */
};

static uint64_t fs_seed(uint64_t step, int i) { return (step + 1) * 0x9E3779B97F4A7C15ull ^ (uint64_t)(i + 1) * 0xD1B54A32D192ED03ull; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static size_t vol3(const int n[3]) { return (size_t)n[0] * n[1] * n[2]; }
static void *dnew(size_t b) { void *p; GPU_CK(cudaMalloc(&p, b ? b : 1)); return p; }

/* device bytes per voxel of a training arena beyond gnet_bytes: fp32 taps and their gradients at levels 5 (192) and 3 (128), the
   level-5 mask, the MGM target and mask */
static double extra_bpv(void) { return 2.0 * 192 * 4 / 32768 + 2.0 * 128 * 4 / 512 + 1.0 / 32768 + 2; }
/* cfg mgm_d1: the fp32 d_1 tap and its gradient (64 channels at 1/8 of the voxels); cfg vic: the level-3 mask and the vic gradient scratch */
static double aux_bpv(const cfg *c) { return (c->mgm_d1 ? 2.0 * 64 * 4 / 8 : 0) + (c->vic ? 1.0 / 512 + 128 * 4 / 512.0 : 0) + (c->ssl_headnorm ? 192 * 4 / 32768.0 + 128 * 4 / 512.0 : 0) + (c->anchor_levels ? 2.0 * 64 * 4 / 8 + 1.0 / 8 : 0); }

/* the device copy of the backbone's conv weights before a step and the reduction's scratch (the heads' derived step) */
static void relbufs(ssl_train *t)
{
    const ref *r = t->g->r;   /* the conv weights W_0 .. W_43 are the masters' first nw values (ref.h) */
    for (int i = 0; i < REF_NCONV; i++) t->roff[i] = r->cv[i].w, t->rlen[i] = (size_t)r->cv[i].co * 27 * r->cv[i].ci;
    t->dP0 = dnew(r->nw * 4), t->dacc = dnew((size_t)2 * REF_NCONV * 8);
}
/* the device buffers of an arena of up to maxvox voxels */
static void bufs(ssl_train *t)
{
    const size_t mv = t->maxvox;
    t->d5 = dnew(mv / 32768 * 192 * 4 + 4096); t->g5 = dnew(mv / 32768 * 192 * 4 + 4096); t->m5 = dnew(mv / 32768 + 4096);
    if (t->c.w_sd) { t->d3 = dnew(mv / 512 * 128 * 4 + 4096); t->g3 = dnew(mv / 512 * 128 * 4 + 4096); }
    if (t->c.w_mgm) { t->tg = dnew(mv); t->mk = dnew(mv); }
    if (t->w && t->c.w_mgm) t->did = dnew(mv);
    if (t->w) t->tl = malloc(sizeof(double) * ((size_t)2 * ssl_defaults().max_row + 2 * (size_t)ssl_defaults().max_tok * MAXP + 16));
    if (t->c.mgm_d1) { t->d1 = dnew(mv / 8 * 64 * 4 + 4096); t->g1 = dnew(mv / 8 * 64 * 4 + 4096); }
    if (t->c.ssl_headnorm && t->c.w_sd) { t->x5 = dnew(mv / 32768 * 192 * 4 + 4096); t->x3 = dnew(mv / 512 * 128 * 4 + 4096); }
    if (t->alev) { t->ax = dnew(mv / 8 * 64 * 4 + 4096); t->ag = dnew(mv / 8 * 64 * 4 + 4096); t->amk = dnew(mv / 8 + 4096); t->ad2 = dnew((2 * SSL_ANCHOR_CMAX + 1) * 8); }
    if (t->c.vic) {
        if (!t->va[0]) t->va[0] = ssl_vic_open(192), t->va[1] = ssl_vic_open(128);   /* the anchors, unless ssl_train_open loaded them (stest_open and the toy opened none: gsslaux segfaulted) */
        t->m3 = dnew(mv / 512 + 4096), t->dvg = dnew(mv / 512 * 128 * 4 + 4096);
        const size_t n3 = mv / 512 + 1;
        t->hx = malloc(n3 * 128 * 4), t->hg = malloc(n3 * 128 * 4), t->hm = malloc(n3), t->hr = malloc((size_t)VIC_CELLS * 192 * 4), t->hgr = malloc((size_t)VIC_CELLS * 192 * 4);
    }
}

static void anchor_reinit(ssl_train *t) { for (int l = 1; l <= 5; l++) if (t->alev >> l & 1) ssl_anchor_init(&t->anc[l], gnet_tap_ch(t->g, l)); }
/* cfg anchor_levels: the levels the student's global forward reaches (it stops at d_3 with w_sd alone, d_1 with mgm_d1, runs whole with
   the grey rows), their anchors (from the checkpoint's "anchor" when it has them) and taps */
/* the levels cfg anchor_levels anchors: bits 1..5 at or above the student's stop (d_3 with w_sd alone, d_1 with mgm_d1 or the grey rows),
   *lo that stop; -1 when refused: bit 0, or neither w_sd nor mgm_d1 (MGM alone at d_1 anchors levels 5..2 from their own taps) */
static int anchor_levels_of(const cfg *c, int *lo)
{
    *lo = c->mgm_d1 ? 1 : c->w_mgm ? 1 : 3;
    if (!c->anchor_levels) return 0;
    if ((c->anchor_levels & 1) || !(c->w_sd || (c->mgm_d1 && c->w_mgm))) return -1;
    return c->anchor_levels & ~((1 << *lo) - 1) & 0x3e;
}
static void anchor_open(ssl_train *t, const ckpt *resume)
{
    const cfg *c = &t->c;
    int lo;
    t->alev = anchor_levels_of(c, &lo);
    if (c->anchor_levels && t->alev != c->anchor_levels)
        fprintf(stderr, "ssl_train: anchor_levels %#x: the student stops at d_%d, levels below it dropped (%#x)\n", c->anchor_levels, lo, t->alev);
    const ckpt_t *k = resume ? ckpt_get(resume, "anchor") : nullptr;
    size_t at = 0;
    for (int l = 1; l <= 5; l++) {
        if (!(t->alev >> l & 1)) continue;
        const int C = gnet_tap_ch(t->g, l);
        ssl_anchor_init(&t->anc[l], C);
        if (k && at + 1 + 2 * (size_t)C <= k->n) {
            t->anc[l].k = (int)k->d[at];
            for (int q = 0; q < C; q++) t->anc[l].mu0[q] = k->d[at + 1 + q], t->anc[l].s0[q] = k->d[at + 1 + C + q];
        }
        at += 1 + 2 * (size_t)C;
    }
    if (k && at != k->n) fprintf(stderr, "ssl_train: the checkpoint's anchors are for other levels: measured afresh\n"), memset(t->anc, 0, sizeof t->anc), anchor_reinit(t);
    t->taps |= t->alev;
}
static void drift_open(ssl_train *);
static double arena_bytes(const ssl_train *, const int an[3], int loc);
ssl_train *ssl_train_open(const cfg *c, struct net *m, const char *out, const ckpt *resume, struct mon *mon)
{
    if (!c->w_sd && !c->w_mgm) return nullptr;
    gnet *g = net_gnet(m);
    if (!g) { fprintf(stderr, "ssl_train: self-distillation runs on the GPU only\n"); return nullptr; }
    const int K = g->r->K;
    if (sgeo_unwired(K)) return nullptr;   /* rows 24-31 (geometry) are not wired here yet */
    if (c->mgm_d1 && !c->w_mgm) { fprintf(stderr, "ssl_train: mgm_d1 moves MGM to d_1: it needs w_mgm 1\n"); return nullptr; }
    if (c->vic && !c->w_sd) { fprintf(stderr, "ssl_train: vic acts on the taps the heads read: it needs w_sd 1\n"); return nullptr; }
    if (c->ssl_headnorm && !c->w_sd) { fprintf(stderr, "ssl_train: ssl_headnorm changes what the heads read: it needs w_sd 1\n"); return nullptr; }
    if (c->anchor_levels) {
        int lo;
        if (anchor_levels_of(c, &lo) < 0) { fprintf(stderr, "ssl_train: anchor_levels: bits 1..5 (decoder taps d_1 .. d_5), with w_sd 1 or mgm_d1 1\n"); return nullptr; }
    }
    if (c->w_mgm && !c->mgm_d1 && K < REF_ROW_GREY + SSL_BINS) {
        fprintf(stderr, "ssl_train: w_mgm needs the grey rows %d..%d of the head, which has %d rows (cfg rows %d or more)\n", REF_ROW_GREY,
                REF_ROW_GREY + SSL_BINS - 1, K, REF_ROW_GREY + SSL_BINS);
        return nullptr;
    }
    if (c->places > MAXP) { fprintf(stderr, "ssl_train: places %d (at most %d)\n", c->places, (int)MAXP); return nullptr; }
    if (c->ssl_views && c->mask_noise) { fprintf(stderr, "ssl_train: mask_noise needs the host views (ssl_views cpu)\n"); return nullptr; }
    ssl_train *t = calloc(1, sizeof *t);
    t->c = *c;
    t->g = g;
    t->K = K;
    t->ms = mon;
    t->best_seen = -1, t->best_auc = 0;
    snprintf(t->out, sizeof t->out, "%s", out);
    t->taps = (c->w_sd ? 1 << 5 | 1 << 3 : 0) | (c->mgm_d1 ? 1 << 1 : 0);
    anchor_open(t, resume);
    gnet_taps(g, t->taps);
    if (c->mgm_d1) {
        t->m1 = ssl_mgm1_open(g->dev, c->seed);
        if (resume && !ssl_mgm1_load(t->m1, resume)) fprintf(stderr, "ssl_train: the d_1 grey head from the checkpoint\n");
    }
    if (c->vic) {
        t->va[0] = ssl_vic_open(192), t->va[1] = ssl_vic_open(128);
        const ckpt_t *vg = resume ? ckpt_get(resume, "aux_vic2") : nullptr;
        if (vg && vg->n == ssl_vic_nsave(192) + ssl_vic_nsave(128)) ssl_vic_load(t->va[0], vg->d), ssl_vic_load(t->va[1], vg->d + ssl_vic_nsave(192));
        else if (resume && ckpt_get(resume, "aux_vic")) fprintf(stderr, "ssl_train: the checkpoint's vic anchors are the old single-scale kind: measured afresh per channel\n");
    }
    ssl_cfg sc = ssl_defaults();
    sc.max_slot = 2 * c->places;
    sc.max_tok = 8 * c->places;
    if (c->teacher_frozen) sc.ema = 1.f;   /* diagnostic: the heads' teacher stays where it starts */
    if (c->ssl_kd) sc.kd = c->ssl_kd;
    if (c->ssl_kg) sc.kg = c->ssl_kg;
    sc.gq = c->ssl_gq;
    sc.bal_fade = c->ssl_balfade;   /* the balancer's fade cap (off by default: judged in the pretraining-fix test) */
    sc.bal_step = 1;   /* a slot's calls of one step (globals and locals) share one scale: their sum has RMS 1 */
    sc.ln = c->ssl_headnorm;
    if (c->ssl_headnorm) t->kw = sc.w_koleo, sc.w_koleo = 0, t->kb = sslk_open(192, sc.queue);
    if (c->ssl_dq_from >= 0) sc.dq_from = c->ssl_dq_from;
    t->s = ssl_open(&sc, g->dev, c->seed);
    t->rel = sc.rel;
    if (!t->s) { free(t); return nullptr; }
    /* the heads from the checkpoint when they have this run's shape (ssl_np); else they start fresh and the backbone alone carries over */
    const ckpt_t *hp = resume ? ckpt_get(resume, "ssl_p") : nullptr;
    if (hp && hp->n == ssl_np(t->s)) ssl_load(t->s, resume);
    else if (hp) fprintf(stderr, "ssl_train: the checkpoint's heads have another shape (%zu values, this run %zu): the heads start fresh\n", hp->n, ssl_np(t->s));
    if (resume) {
        const ckpt_t *k = ckpt_get(resume, "ssl_next");
        if (k && k->n == 2) memcpy(&t->next, k->d, 8);
        /* the best probe's AUC so far: ckpt-best.bin is replaced only by a better probe after a resume too (an init run is called without
           its checkpoint here and starts at 0) */
        const ckpt_t *b = ckpt_get(resume, "ssl_best");
        if (b && b->n == 2) memcpy(&t->best_auc, b->d, 8);
    }
    if (c->w_sd && !g->dT) gteacher_update(g, 0.f);
    t->keep = c->watch_every ? 0x3f : 1 << 3 | 1 << 5;
    gnet_keep(g, t->keep);
    if (c->w_sd) relbufs(t);   /* no teacher in the checkpoint (a warm start): it starts as the student */
    ssld_opt o = {.roots = c->ssl_roots ? c->ssl_roots : "/vesuvius/ufsm/v2/ct,/vesuvius/nas/volcomp", .corpus_root = c->corpus_root, .index = c->ssl_index,
                  .norm_dir = c->ssl_norm ? c->ssl_norm : "/vesuvius/ultra/norm", .eq_json = c->ssl_eq, .exclude = c->ssl_exclude,
                  .held = c->ssl_held, .seed = c->seed, .long_every = c->long_every, .views_gpu = c->ssl_views};
    ssld_scale(&o, c->ssl_global);   /* smaller globals: box, locals, edge and masks in proportion (0 or 224: the standard draw) */
    t->S = ssld_open(&o);
    if (!t->S) { ssl_close(t->s); free(t); return nullptr; }
    /* the learning-quality records before the budget: their device buffers are allocated here */
    if (c->watch_every) {
        t->w = sslw_open(c->watch_every, c->watch_draws, c->watch, c->ssl_eq, c->w_sd, g, t->s, t->S, mon, resume && ckpt_key(resume, "step") ? atoi(ckpt_key(resume, "step")) : 0);
        if (!t->w) { ssl_train_close(t); return nullptr; }
    }
    if (c->vic && mon) mon_def(mon, "mon", "mon.loss.vic", "1", "the vic term (ssl_aux.h): mean over the read's calls of ln-scale and correlation losses at d_5 and d_3; 0 while its anchors are measured (no term applied)", nullptr);
    /* 0 (the cfg default): 2, measured: the loader wait is about 0 at 2 loaders with GPU views (g256p10); more only add host memory. A cfg's
       value (the key data.c's loader shares, where 12-16 is the measured best) at most ULTRA_LOADERS_MAX, and lowered until the th + 2 samples
       in flight and the threads' scratch fit the host RAM this process may take (data_host_room: 16 GB stay for the machine) */
    const int th = ssld_loader_threads(t->S, c->loaders > 0 ? ultra_loaders(c->loaders, "ssl") : 2, data_host_room());
    if (th < 1) { ssl_train_close(t); return nullptr; }
    t->L = ssld_loader_open(t->S, t->next, th, th + 2);
    /* the arena budget: what the device has free once everything else exists (heads, teacher, optimiser, the watch, first-use
       buffers, below), plus the arena the net already holds; gnet_bytes is linear in the voxels */
    /* every device buffer the step allocates on first use (the teacher's packed weights, the student's training packing, cuBLAS-like
       workspaces) is made now, on a small window: what is free afterwards is what the arena can have. Left beside it: the allocator's
       granularity for the arena's buffers (2 MB pages, one per layout buffer) */
    {
        const int n0[3] = {64, 64, 64};
        uint8_t *w0 = malloc(64 * 64 * 64);
        memset(w0, 100, 64 * 64 * 64);
        size_t f0, f1, tt;
        GPU_CK(cudaMemGetInfo(&f0, &tt));
        if (c->w_sd) gteacher_fwd(g, w0, n0, 3);
        gnet_grad_accum(g, GA_BEGIN);
        gnet_fwd(g, nullptr, w0, nullptr, nullptr, n0, 0, -1);   /* the whole net: the largest set of first-use buffers */
        GPU_CK(cudaMemset(gnet_gz(g), 0, ref_mxbytes(32, (size_t)64 * 64 * 64)));   /* a zero loss gradient: the backward runs, changes nothing */
        gnet_bwd(g);
        gnet_grad_accum(g, GA_END);   /* the sum of nothing: the next step begins its own */
        GPU_CK(cudaDeviceSynchronize());
        GPU_CK(cudaMemGetInfo(&f1, &tt));
        fprintf(stderr, "ssl_train: first-use device allocations %.2f GB (measured on a 64^3 window)\n", ((double)f0 - (double)f1) * 1e-9);
        free(w0);
    }
    /* ssl_views gpu: the views' device work (their largest cube and the regions of the largest box) made before the budget is measured */
    if (c->ssl_views) {
        const int lng = c->long_every > 0;
        t->sv = sviews_open(g->dev);
        if (!t->sv || sviews_reserve(t->sv, lng ? 512 : o.std.box ? o.std.global : 224, lng ? 512 : o.std.box ? o.std.box : 384, c->places)) {
            fprintf(stderr, "ssl_train: ssl_views gpu: no device memory for the views' work\n");
            ssl_train_close(t);
            return nullptr;
        }
    }
    size_t fr, tot;
    GPU_CK(cudaMemGetInfo(&fr, &tot));
    const int probe[3] = {224, 224, 480};
    const double bpv = arena_bytes(t, probe, 0) / (double)vol3(probe) + (c->ssl_views ? 1 : 0) + aux_bpv(c);   /* seeds the packer's voxel cap (pack_fit checks every arena exactly); ssl_views gpu: dA, a byte a voxel */
    const double avail = (double)fr + (double)g->cap - 64.0 * 2 * (1 << 20);
    t->maxvox = avail > 0 ? (size_t)(avail / bpv) : 0;
    t->avail = avail - (c->ssl_views ? (double)t->maxvox : 0);   /* an arena's budget beside dA */
    const size_t gs = c->ssl_global ? (size_t)c->ssl_global : 224, need = c->long_every ? (size_t)512 * 512 * 512 : gs * gs * gs;
    if (t->maxvox < need) {
        fprintf(stderr, "ssl_train: %.2f GB free hold arenas of %.1f Mvox, a crop needs %.1f (long_every 0 on a 16 GB card)\n", avail * 1e-9,
                t->maxvox * 1e-6, need * 1e-6);
        ssl_train_close(t);
        return nullptr;
    }
    bufs(t);   /* the tap, gradient and MGM buffers at the voxel cap: allocated before the arena's budget is fixed */
    if (c->ssl_views) t->dA = dnew(t->maxvox);
    {   /* the arena's budget once everything else of the step exists (dA included): what is free now plus the arena the net holds, less
           the allocator's granularity for the arena's buffers (2 MB pages); auto recompute picks within it (gnet_budget) and pack_fit
           checks every arena against it */
        size_t f2, t2;
        GPU_CK(cudaMemGetInfo(&f2, &t2));
        t->avail = (double)f2 + (double)g->cap - 64.0 * 2 * (1 << 20);
        gnet_budget(g, t->avail > 0 ? (size_t)t->avail : 0);
    }
    if (c->w_sd) drift_open(t);
    char p[1100];
    snprintf(p, sizeof p, "%s/ssl.tsv", out);
    t->log = fopen(p, resume ? "a" : "w");
    snprintf(p, sizeof p, "%s/ssl_manifest.tsv", out);
    t->man = fopen(p, resume ? "a" : "w");
    snprintf(p, sizeof p, "%s/ssl_mon.tsv", out);
    t->mon = fopen(p, resume ? "a" : "w");
    if (!t->log || !t->man || !t->mon) { fprintf(stderr, "ssl_train: cannot write in %s\n", out); ssl_train_close(t); return nullptr; }
    fseek(t->log, 0, SEEK_END);
    if (ftell(t->log) == 0) {   /* a new file (a fresh run, or a resume into a new directory): the headers */
        char h[2048];
        ssld_manifest_head(t->S, h, sizeof h);
        fprintf(t->man, "%s\n", h);
        fprintf(t->log, "# step\tdino_koleo\tibot\tmgm\tplaces/step\tarenas/step\tbad_draws\tssl_wait_s/step\ts/step\tmgm_vox/step\tibot_rows/step\tdino_pairs/step\tkoleo_tok/step\thead_skips\td3_spread_student\td3_rms_student\td3_spread_teacher\td3_rms_teacher\n");
        fprintf(t->mon, "# step\temb_std\tent_g\tent_g_t\tent_g_max\tent_d\tent_d_t\tent_d_max\tagree\tkoleo_nn\trms_global\trms_dense\trms_mgm\tdino_koleo\tibot\tmgm\tsteps\tibot_steps\tmgm_steps\ttrip\ttrip_raw\tr_backbone\tcen_mean\tcen_std\tcen_drift\tteacher_cos\tafter_global\tafter_dense\tafter_mgm\n");
    }
    fprintf(stderr, "ssl_train: global prototypes %d, global teacher queue %d rows (%.0f steps of %d global teacher tokens)\n", t->s->c.kg,
            ssl_gq_len(t->s), 2.0 * c->places > 0 ? ssl_gq_len(t->s) / (2.0 * c->places) : 0.0, 2 * c->places);
    fprintf(stderr, "ssl_train: w_sd %d w_mgm %d, %d places a step, arenas up to %.1f Mvox (%.0f bytes a voxel, %.2f GB free), loader from draw %llu\n",
            c->w_sd, c->w_mgm, c->places, t->maxvox * 1e-6, bpv, avail * 1e-9, (unsigned long long)t->next);
    return t;
}

void ssl_train_close(ssl_train *t)
{
    if (!t) return;
    prep_stop(t);
    if (t->L) ssld_loader_close(t->L);
    if (t->S) ssld_close(t->S);
    sslw_close(t->w);
    ssl_close(t->s);
    sslk_close(t->kb);
    void *d[] = {t->d5, t->g5, t->m5, t->d3, t->g3, t->tg, t->mk, t->did, t->dA, t->d1, t->g1, t->m3, t->dvg, t->x5, t->x3, t->ax, t->ag, t->amk, t->ad2};
    for (size_t i = 0; i < sizeof d / sizeof *d; i++) if (d[i]) GPU_CK(cudaFree(d[i]));
    ssl_mgm1_close(t->m1);
    ssl_vic_close(t->va[0]), ssl_vic_close(t->va[1]);
    free(t->hx), free(t->hg), free(t->hm), free(t->hr), free(t->hgr);
    sviews_close(t->sv);
    free(t->tl);
    if (t->log) fclose(t->log);
    if (t->man) fclose(t->man);
    if (t->mon) fclose(t->mon);
    if (t->upd) fclose(t->upd);
    free(t->P0), free(t->P1), free(t->H0), free(t->cen0), free(t->dz0);
    for (int i = 0; i < t->dn; i++) free(t->dv[i]);
    if (t->dP0) GPU_CK(cudaFree(t->dP0));
    if (t->dacc) GPU_CK(cudaFree(t->dacc));
    free(t);
}
size_t ssl_train_maxvox(const ssl_train *t) { return t->maxvox; }

/* token u of a view of side n (z, y, x order of its axes, SSLD_TOK voxels a side) -> the d_3 cell of the arena (grid an >> 3) */
static int32_t cell3(int u, int n, const int o[3], const int an[3])
{
    const int T = n / SSLD_TOK, z = u / (T * T), y = u / T % T, x = u % T;
    return (int32_t)(((size_t)(o[0] / 8 + z) * (an[1] / 8) + (size_t)(o[1] / 8 + y)) * (an[2] / 8) + (size_t)(o[2] / 8 + x));
}

typedef struct {
    int p, a;           /* place, view */
    const ssld_view *v;
    acrop c;
} crop;

/* the across-token spread of d_3 features at n cells of a device tap [V3][128]: per channel the standard deviation over the cells,
   averaged over channels, and the mean RMS of a cell's features (the scale it is read against). Sums into sp[0..2] (spread, RMS, 1) */
static void spread3(const float *tap3, size_t V3, const int32_t *cell, int n, double sp[3])
{
    enum { C = 128 };
    if (n < 2) return;
    float *h = malloc(V3 * C * 4);
    gpu_down(h, tap3, V3 * C * 4);
    double sd = 0, rms = 0;
    for (int c = 0; c < C; c++) {
        double m = 0, q = 0;
        for (int i = 0; i < n; i++) { const double x = h[(size_t)cell[i] * C + c]; m += x, q += x * x; }
        m /= n, q /= n;
        sd += sqrt(fmax(q - m * m, 0)) / C, rms += q / C;
    }
    free(h);
    sp[0] += sd, sp[1] += sqrt(rms), sp[2] += 1;
}
/* ---- the watch's per-source losses: each loss value goes to the source volume of its draw (ssld_sample.vol) ----
   global tokens: tl[2 i] DINO, tl[2 i + 1] KoLeo (ssl_tok_losses head 0) of token i, whose place is tok[i].place */
static void src_global(sslw *w, const ssld_sample *sm, const ssl_tok *tok, int nt, const double *tl, int n)
{
    for (int i = 0; i < n && i < nt; i++) {
        const int v = sm[tok[i].place].vol;
        sslw_add(w, SSLW_DINO, v, tl[2 * i], 1);
        if (tok[i].koleo) sslw_add(w, SSLW_KOLEO, v, tl[2 * i + 1], 1);
    }
}
/* dense tokens: tl[i] iBOT of student token i, scored against teacher row row[i]; rows rbeg[2 p + a] .. rbeg[2 p + a + 1] are place p's */
static void src_dense(sslw *w, const ssld_sample *sm, int P, const int *rbeg, const int32_t *row, const double *tl, int n)
{
    for (int i = 0; i < n; i++) {
        int v = 0;
        while (v < 2 * P - 1 && row[i] >= rbeg[v + 1]) v++;
        sslw_add(w, SSLW_IBOT, sm[v / 2].vol, tl[i], 1);
    }
}
/* MGM: the sums and counts of crop id p + 1 are place p's (ssl_mgm_id_sums; id 0: the separators) */
static void src_mgm(sslw *w, const ssld_sample *sm, int P, const double *sum, const double *cnt)
{
    for (int p = 0; p < P && p + 1 < SSL_MAXID; p++) sslw_add(w, SSLW_MGM, sm[p].vol, sum[p + 1], cnt[p + 1]);
}
static void tokw(ssl_train *t, const ssld_sample *sm, const ssl_tok *tok, int nt)
{
    if (!t->w) return;
    src_global(t->w, sm, tok, nt, t->tl, ssl_tok_losses(t->s, 0, t->tl));
}
/* pack n crops (arena.h), then check each arena's exact layout (gnet_bytes plus the tap and MGM buffers) against the device budget:
   the budget's bytes a voxel come from one probe shape, and thin arenas (locals tiled along one axis) need more a voxel; a pack that
   does not fit is redone at a 10 % smaller voxel cap. The crops get their places (cr[i].c); returns the arenas, -1 if none fits */
/* the device bytes of an arena of sides an: the most any call run on it needs (gnet_bytes_call: the liveness plan of that call kind),
   plus the trainer's tap and MGM buffers. Global arenas: the teacher's forward to d_3 keeping levels 3 and 5 (with w_sd) and the
   student's whole forward and backward (w_mgm) or stopped at d_3; local arenas (loc): the student stopped at the bottleneck */
static double arena_bytes(const ssl_train *t, const int an[3], int loc)
{
    const ref *r = t->g->r;
    double b;
    if (loc) b = (double)gnet_bytes_call(r, an, 1, 5, 1 << 5, 0);
    else {
        b = (double)gnet_bytes_call(r, an, 1, t->c.mgm_d1 ? 1 : t->c.w_mgm ? -1 : 3, t->taps, 0);
        if (t->c.w_sd) b = fmax(b, (double)gnet_bytes_call(r, an, 0, 3, 0, t->keep));
    }
    return b;   /* the tap and MGM buffers are allocated once at the voxel cap, outside the budget (ssl_train_open) */
}
static int pack_fit(const ssl_train *t, crop *cr, int n, acrop *ac, int (*an)[3], int loc)
{
    int na = -1;
    for (size_t cap = t->maxvox; cap >= (size_t)32 * 32 * 32; cap = cap / 10 * 9) {
        for (int i = 0; i < n; i++) ac[i] = cr[i].c;
        na = arena_pack(ac, n, cap, an);
        int fit = na >= 0;
        for (int k = 0; fit && k < na; k++) fit = arena_bytes(t, an[k], loc) <= t->avail;
        if (fit) break;
        if (na < 0) return -1;
    }
    for (int i = 0; i < n; i++) cr[i].c = ac[i];
    return na;
}
/* ---- the step's host part (sprep): crops, arenas, dense rows and every arena's host bytes, built from the draws without the device, so a
   thread can build step s + 1 while the device runs step s ---- */
typedef struct { void *p; size_t n; } hbuf;
static void *hb_get(hbuf *b, size_t n)   /* a buffer kept across steps (fresh 50 MB allocations cost page faults every step) */
{
    if (b->n < n) { free(b->p); b->p = malloc(n ? n : 1); b->n = b->p ? n : 0; if (!b->p) { fprintf(stderr, "ssl_train: out of host memory\n"); abort(); } }
    return b->p;
}
enum { HB_TA, HB_SA, HB_TG, HB_MK, HB_ID, HB_LA, HB_N };   /* per arena: teacher's, student's, MGM target, MGM mask, the watch's crop ids; locals */
struct sprep {
    int P, fail, bad;
    uint64_t step, next;    /* the step built; the loader's next draw after its draws (ssl_next once the step has run) */
    char *man;              /* its manifest lines */
    size_t nman, cman;
    int ng, nl, nga, nla, nrow;
    crop *gc, *lc;
    int (*gan)[3], (*lan)[3];
    int slot0[MAXP + 1];
    int32_t *srow, *scell, *tcell, *acell, *arow;
    int *rbeg;
    double *mcnt, mtot;
    int nbuf;               /* arenas with buffers below */
    hbuf *hb[HB_N];
    ssl_stats st;           /* the counts known before the device runs */
    ssld_sample *vsm;       /* per place only its source volume (.vol): the watch's per-source losses */
    ssld_sample *sm;        /* ssl_views gpu: the step's samples (their regions), kept for the device part; own: freed with the slot */
    int nsm, own;
};

static uint8_t *pbuf(sprep *q, int kind, int a, size_t n)
{
    if (a >= q->nbuf) {
        const int nb = a + 4;
        for (int k = 0; k < HB_N; k++) {
            q->hb[k] = realloc(q->hb[k], (size_t)nb * sizeof(hbuf));
            memset(q->hb[k] + q->nbuf, 0, (size_t)(nb - q->nbuf) * sizeof(hbuf));
        }
        q->nbuf = nb;
    }
    return hb_get(&q->hb[kind][a], n);
}
static void prep_clear(sprep *q)   /* the step's lists (and kept samples); the arena buffers are kept */
{
    if (q->own) {
        for (int p = 0; p < q->nsm; p++) ssld_free(&q->sm[p]);
        free(q->sm);
    }
    q->sm = nullptr, q->nsm = 0, q->own = 0;
    free(q->gc); free(q->lc); free(q->gan); free(q->lan); free(q->mcnt);
    free(q->srow); free(q->scell); free(q->tcell); free(q->acell); free(q->arow); free(q->rbeg); free(q->vsm);
    q->vsm = nullptr;
    q->gc = q->lc = nullptr, q->gan = q->lan = nullptr, q->mcnt = nullptr;
    q->srow = q->scell = q->tcell = q->acell = q->arow = nullptr, q->rbeg = nullptr;
}
static void prep_free(sprep *q)
{
    prep_clear(q);
    for (int k = 0; k < HB_N; k++) {
        for (int a = 0; a < q->nbuf; a++) free(q->hb[k][a].p);
        free(q->hb[k]);
    }
    free(q->man);
    memset(q, 0, sizeof *q);
}
static void man_add(sprep *q, uint64_t step, const char *line)
{
    const size_t n = strlen(line) + 32;
    if (q->nman + n >= q->cman) { q->cman = 2 * (q->nman + n); q->man = realloc(q->man, q->cman); }
    q->nman += (size_t)snprintf(q->man + q->nman, q->cman - q->nman, "%llu\t%s\n", (unsigned long long)step, line);
}
/* a global's token mask over its voxels into the arena (rows of SSLD_TOK bytes per token) and the count of its masked voxels with a target
   (ref not 0: ssld_tok_real, from ref or, under ssl_views gpu, from the region the view is cut from) */
static size_t mask_put(uint8_t *MK, const int an[3], const ssld_sample *s, int j, const int o[3])
{
    const ssld_view *v = &s->v[j];
    const int n = v->n, T = n / SSLD_TOK;
    size_t m = 0;
    for (int z = 0; MK && z < n; z++)
        for (int y = 0; y < n; y++) {
            const uint8_t *mt = v->mask + ((size_t)(z / SSLD_TOK) * T + (size_t)(y / SSLD_TOK)) * T;
            uint8_t *row = MK + ((size_t)(o[0] + z) * an[1] + (size_t)(o[1] + y)) * an[2] + o[2];
            for (int t = 0; t < T; t++) memset(row + t * SSLD_TOK, mt[t], SSLD_TOK);
        }
    for (int64_t t = 0; t < (int64_t)T * T * T; t++) if (v->mask[t]) m += (size_t)ssld_tok_real(s, j, t);
    return m;
}
/* the host part of a step on P samples (draws or a test's). The samples are only read; the caller frees them */
static void prep_build(const ssl_train *t, sprep *q, ssld_sample *sm, int P, uint64_t step)
{
    const cfg *c = &t->c;
    prep_clear(q);
    q->P = P, q->step = step, q->fail = 0;
    ssl_stats *st = &q->st;
    const int bad = st->bad;
    memset(st, 0, sizeof *st);
    st->bad = bad;
    st->places = P;
    q->vsm = calloc((size_t)P, sizeof *q->vsm);
    for (int p = 0; p < P; p++) q->vsm[p].vol = sm[p].vol;
    /* 2. the crops and their arenas: globals, then locals (arena_pack does not mix sides) */
    int ng = 0, nl = 0;
    for (int p = 0; p < P; p++) for (int a = 0; a < sm[p].nv; a++) *(a < sm[p].ng ? &ng : &nl) += 1;
    crop *gc = calloc((size_t)ng + 1, sizeof *gc), *lc = calloc((size_t)nl + 1, sizeof *lc);
    acrop *ac = calloc((size_t)(ng > nl ? ng : nl) + 1, sizeof *ac);
    int (*gan)[3] = calloc((size_t)ng + 1, sizeof *gan), (*lan)[3] = calloc((size_t)nl + 1, sizeof *lan);
    ng = nl = 0;
    for (int p = 0; p < P; p++)
        for (int a = 0; a < sm[p].nv; a++) {
            crop *x = a < sm[p].ng ? &gc[ng++] : &lc[nl++];
            const int n = sm[p].v[a].n;
            *x = (crop){p, a, &sm[p].v[a], {{n, n, n}, 0, {0, 0, 0}}};
        }
    /* pack, then check each arena's exact layout (gnet_bytes) against the device budget: the budget's bytes a voxel come from one probe
       shape and arenas of other shapes can need more; a pack that does not fit is redone with a smaller voxel cap */
    const int nga = pack_fit(t, gc, ng, ac, gan, 0);
    const int nla = c->w_sd && (c->sd_terms & 1) && nl ? pack_fit(t, lc, nl, ac, lan, 1) : 0;
    if (!((ssl_train *)t)->said++) {   /* the first step's arenas against the budget, once (the prep thread: the first step only, no race) */
        for (int k = 0; k < nga; k++)
            fprintf(stderr, "ssl_train: global arena %d: %dx%dx%d, %.2f GB of %.2f GB\n", k, gan[k][0], gan[k][1], gan[k][2],
                    arena_bytes(t, gan[k], 0) * 1e-9, t->avail * 1e-9);
        for (int k = 0; k < nla; k++)
            fprintf(stderr, "ssl_train: local arena %d: %dx%dx%d, %.2f GB\n", k, lan[k][0], lan[k][1], lan[k][2],
                    arena_bytes(t, lan[k], 1) * 1e-9);
    }
    free(ac);
    if (nga < 0 || nla < 0) { fprintf(stderr, "ssl_train: crops do not fit the arena budget\n"); abort(); }
    q->gc = gc, q->lc = lc, q->gan = gan, q->lan = lan, q->ng = ng, q->nl = nl, q->nga = nga, q->nla = nla;
    /* a global crop's slot: its index among the globals (2 p + a for standard and long-range draws alike) */
    for (int p = 0, s = 0; p <= P; p++) { q->slot0[p] = s; if (p < P) s += sm[p].ng; }
    /* the dense pairs: student (place, view a, its cell) -> teacher row; the teacher's rows are the cells of view 1 - a its scored
       tokens map to. Rows past the heads' capacity are left out (both sides) */
    int nrow = 0, maxrow = ssl_defaults().max_row;
    q->rbeg = calloc((size_t)2 * P + 1, sizeof *q->rbeg);
    if (c->w_sd) {
        size_t cap = 0;
        for (int p = 0; p < P; p++)
            for (int a = 0; a < 2 && a < sm[p].ng; a++) {
                const int T = sm[p].v[a].n / SSLD_TOK;
                cap += c->ibot_mode >= 2 ? (size_t)T * T * T : (size_t)sm[p].nscore[a];
            }
        q->srow = malloc((cap + 1) * 4); q->scell = malloc((cap + 1) * 4); q->tcell = malloc((cap + 1) * 4);
        q->acell = malloc((cap + 1) * 4); q->arow = malloc((cap + 1) * 4);
        for (int p = 0; p < P; p++) {
            const crop *cg[2] = {nullptr, nullptr};
            for (int i = 0; i < ng; i++) if (gc[i].p == p && gc[i].a < 2) cg[gc[i].a] = &gc[i];
            for (int a = 0; a < 2; a++) {
                q->rbeg[2 * p + a] = nrow;
                if (sm[p].ng < 2 || !sm[p].score[a]) continue;
                const int n = sm[p].v[a].n, T = n / SSLD_TOK, nt = T * T * T, e = ssld_edge(t->S) / SSLD_TOK;
                for (int u = 0; u < nt && nrow < maxrow; u++) {
                    if (sm[p].map[a][u] < 0) continue;
                    if (c->ibot_mode >= 2) {   /* diagnostic: every mapped token SSLD_EDGE inside both views, the student unmasked */
                        const int32_t r = sm[p].map[a][u];
                        const int z = u / (T * T), y = u / T % T, x = u % T, zq = r / (T * T), yq = r / T % T, xq = r % T;
                        if (z < e || z >= T - e || y < e || y >= T - e || x < e || x >= T - e || zq < e || zq >= T - e || yq < e || yq >= T - e || xq < e || xq >= T - e) continue;
                    } else if (!sm[p].score[a][u]) continue;
                    else if (c->ibot_depth > 0) {   /* diagnostic: only masked tokens within ibot_depth tokens of an unmasked one */
                        const uint8_t *mk = sm[p].v[a].mask;
                        const int z = u / (T * T), y = u / T % T, x = u % T, D = c->ibot_depth;
                        int near = 0;
                        for (int dz = -D; dz <= D && !near; dz++)
                            for (int dy = -D; dy <= D && !near; dy++)
                                for (int dx = -D; dx <= D && !near; dx++) {
                                    const int zz = z + dz, yy = y + dy, xx = x + dx;
                                    near = zz >= 0 && zz < T && yy >= 0 && yy < T && xx >= 0 && xx < T && !mk[(zz * T + yy) * T + xx];
                                }
                        if (!near) continue;
                    }
                    q->scell[nrow] = cell3(u, n, cg[a]->c.o, gan[cg[a]->c.arena]);
                    /* ibot_mode 1 (diagnostic, DINOv2's iBOT): the teacher's row is the student's own view at the same cell, unmasked */
                    q->tcell[nrow] = c->ibot_mode == 1 || c->ibot_mode == 3 ? q->scell[nrow] : cell3(sm[p].map[a][u], n, cg[1 - a]->c.o, gan[cg[1 - a]->c.arena]);
                    q->srow[nrow] = nrow;
                    nrow++;
                }
            }
        }
        q->rbeg[2 * P] = nrow;
    }
    q->nrow = nrow;
    st->ibot_rows = nrow, st->dino_pairs = c->w_sd ? 2 * P + 2 * nl : 0, st->koleo_tok = c->w_sd ? ng : 0;
    /* the teacher's arenas (unmasked globals); ssl_views gpu: the views are made on the device by run_prep, here only the masks, the crop
       ids and the counts */
    const int dev = t->sv != nullptr;
    if (c->w_sd && !dev)
        for (int k = 0; k < nga; k++) {
            const size_t V = vol3(gan[k]);
            uint8_t *A = pbuf(q, HB_TA, k, V);
            memset(A, 0, V);
            for (int i = 0; i < ng; i++) if (gc[i].c.arena == k) arena_put(A, gan[k], gc[i].v->tch, gc[i].c.n, gc[i].c.o);
        }
    /* the student's globals; MGM: the target (the window without look, shift and noise; 0 = no loss), the masked voxels, and each arena's
       count of masked voxels with a target (the loss is their mean over the step) */
    q->mcnt = calloc((size_t)nga + 1, sizeof *q->mcnt), q->mtot = 0;
    uint8_t *vm = nullptr;
    for (int a = 0; a < nga; a++) {
        const size_t V = vol3(gan[a]);
        uint8_t *A = dev ? nullptr : pbuf(q, HB_SA, a, V), *TG = c->w_mgm && !dev ? pbuf(q, HB_TG, a, V) : nullptr, *MK = c->w_mgm ? pbuf(q, HB_MK, a, V) : nullptr;
        if (A) memset(A, 0, V);
        uint8_t *ID = c->w_mgm && t->did ? pbuf(q, HB_ID, a, V) : nullptr;
        if (TG) memset(TG, 0, V);
        if (MK) memset(MK, 0, V);
        if (ID) memset(ID, 0, V);
        for (int i = 0; i < ng; i++) {
            if (gc[i].c.arena != a) continue;
            const ssld_view *v = gc[i].v;
            if (dev) {}
            else if (c->mask_noise && v->masked && v->mask) {   /* cfg mask_noise: masked voxels drawn around the fill instead of the constant */
                const size_t n = (size_t)v->n, T = n / SSLD_TOK, N3 = n * n * n;
                double m = 0, s2 = 0, k = 0;   /* the spread of the view's unmasked non-zero voxels */
                for (size_t x = 0; x < N3; x++) {
                    const size_t z = x / (n * n), y = x / n % n, w = x % n;
                    if (v->ct[x] && !v->mask[(z / SSLD_TOK * T + y / SSLD_TOK) * T + w / SSLD_TOK]) m += v->ct[x], s2 += (double)v->ct[x] * v->ct[x], k++;
                }
                const double sd = k > 1 ? sqrt(fmax(s2 / k - (m / k) * (m / k), 0)) : 0;
                vm = realloc(vm, N3);
                memcpy(vm, v->ct, N3);
                uint64_t r = fs_seed(q->step, i);
                for (size_t x = 0; x < N3; x++) {
                    const size_t z = x / (n * n), y = x / n % n, w = x % n;
                    if (!vm[x] || !v->mask[(z / SSLD_TOK * T + y / SSLD_TOK) * T + w / SSLD_TOK]) continue;
                    double u[2];
                    for (int j = 0; j < 2; j++) { r = r * 6364136223846793005ull + 1442695040888963407ull; u[j] = ((r >> 11) + 0.5) / 9007199254740992.0; }
                    const double g = v->fill + sd * sqrt(-2 * log(u[0])) * cos(6.283185307179586 * u[1]);
                    vm[x] = (uint8_t)(g < 1 ? 1 : g > 255 ? 255 : g + 0.5);   /* never 0: 0 is the skip value */
                }
                arena_put(A, gan[a], vm, gc[i].c.n, gc[i].c.o);
            } else arena_put(A, gan[a], c->ibot_mode >= 2 && v->tch ? v->tch : v->ct, gc[i].c.n, gc[i].c.o);
            if (!c->w_mgm) continue;
            if (TG) arena_put(TG, gan[a], v->ref, gc[i].c.n, gc[i].c.o);
            if (ID) {   /* the crop-id plane: place + 1 over each crop (0: separators), for the per-source MGM sums */
                const size_t n3 = (size_t)v->n * v->n * v->n;
                vm = realloc(vm, n3);
                memset(vm, gc[i].p + 1, n3);
                arena_put(ID, gan[a], vm, gc[i].c.n, gc[i].c.o);
            }
            if (!v->masked || !v->mask) continue;
            const double m = (double)mask_put(MK, gan[a], &sm[gc[i].p], gc[i].a, gc[i].c.o);
            q->mcnt[a] += m, q->mtot += m;
        }
    }
    free(vm);
    st->mgm_vox = q->mtot;
    /* the student's locals */
    for (int a = 0; a < nla && !dev; a++) {
        const size_t V = vol3(lan[a]);
        uint8_t *A = pbuf(q, HB_LA, a, V);
        memset(A, 0, V);
        for (int i = 0; i < nl; i++) if (lc[i].c.arena == a) arena_put(A, lan[a], lc[i].v->ct, lc[i].c.n, lc[i].c.o);
    }
    for (int i = 0; i < ng; i++) gc[i].v = nullptr;   /* the samples may go now */
    for (int i = 0; i < nl; i++) lc[i].v = nullptr;
}

/* ssl_views gpu: global arena k made on the device into dA: the teacher's (unmasked views), or the student's (masked; ibot_mode >= 2 unmasked)
   with the MGM target straight into tg */
static int put_globals(ssl_train *t, const sprep *q, int k, int teacher)
{
    const cfg *c = &t->c;
    const size_t V = vol3(q->gan[k]);
    const int mgm = !teacher && c->w_mgm;
    GPU_CK(cudaMemsetAsync(t->dA, 0, V, 0));
    if (mgm) GPU_CK(cudaMemsetAsync(t->tg, 0, V, 0));
    for (int i = 0; i < q->ng; i++) {
        if (q->gc[i].c.arena != k) continue;
        const int un = teacher || c->ibot_mode >= 2;
        if (sviews_put(t->sv, &q->sm[q->gc[i].p], q->gc[i].a, un ? nullptr : t->dA, un ? t->dA : nullptr, mgm ? t->tg : nullptr, q->gan[k], q->gc[i].c.o)) return -1;
    }
    return 0;
}
static int put_locals(ssl_train *t, const sprep *q, int a)
{
    GPU_CK(cudaMemsetAsync(t->dA, 0, vol3(q->lan[a]), 0));
    for (int i = 0; i < q->nl; i++)
        if (q->lc[i].c.arena == a && sviews_put(t->sv, &q->sm[q->lc[i].p], q->lc[i].a, t->dA, nullptr, nullptr, q->lan[a], q->lc[i].c.o)) return -1;
    return 0;
}
/* the device part of a step built by prep_build */
/* cfg vic (ssl_aux.h) on one tap of an arena: the live cells (mask 0) downloaded, at most VIC_CELLS of them drawn evenly, the term's
   gradient scaled by its balancer (EMA 0.99 of its mean square over the whole tensor, bias-corrected: RMS 1 like every loss) times
   ssl_vic_weight (sqrt(L / L0) once the term is below its reference loss) and added
   to the tap's gradient g (have 0: g holds nothing yet and becomes it). lev 0: the bottleneck, 1: d_3. Returns 1 when it gave one */
/* cfg ssl_headnorm: KoLeo on the student's pooled global tokens of one arena, read from x5 = LN(relu(m)) (ssl_koleo.h) after
   ssl_student_global wrote g5; adds its gradient to g5 (still in x5's space, before ssl_ln_bwd_dev), scaled as the heads' KoLeo
   would be: the global slot's balancer scale of this call, the weight w_koleo per KoLeo token of the step. Returns the loss term */
static double koleo_bb(ssl_train *t, const int n5[3], const ssl_tok *tok, int nt)
{
    const int C = 192;
    const size_t V = vol3(n5);
    float *x = malloc(V * C * 4), *gg = malloc(V * C * 4);
    uint8_t *mk = malloc(V);
    double *px = calloc((size_t)nt * C, 8), *dx = malloc((size_t)nt * C * 8);
    int *cnt = calloc((size_t)nt, sizeof *cnt), ns = 0;
    gpu_down(x, t->x5, V * C * 4);
    gpu_down(mk, t->m5, V);
    for (int i = 0; i < nt; i++) {
        const int *b = tok[i].box;
        for (int z = b[0]; z < b[0] + b[3]; z++)
            for (int y = b[1]; y < b[1] + b[4]; y++)
                for (int xx = b[2]; xx < b[2] + b[5]; xx++) {
                    const size_t v = ((size_t)z * n5[1] + y) * n5[2] + xx;
                    if (mk[v]) continue;
                    for (int e = 0; e < C; e++) px[(size_t)i * C + e] += x[v * C + e];
                    cnt[i]++;
                }
        if (cnt[i]) for (int e = 0; e < C; e++) px[(size_t)i * C + e] /= cnt[i];
    }
    const double w = t->kw / (t->nkol > 0 ? t->nkol : 1), f = t->s->bsc[t->s->slot_g];
    const double L = sslk_call(t->kb, px, cnt, tok, nt, w * f, dx, &ns);
    if (ns) {
        gpu_down(gg, t->g5, V * C * 4);
        for (int i = 0; i < nt; i++) {
            const int *b = tok[i].box;
            if (!cnt[i]) continue;
            for (int z = b[0]; z < b[0] + b[3]; z++)
                for (int y = b[1]; y < b[1] + b[4]; y++)
                    for (int xx = b[2]; xx < b[2] + b[5]; xx++) {
                        const size_t v = ((size_t)z * n5[1] + y) * n5[2] + xx;
                        if (mk[v]) continue;
                        for (int e = 0; e < C; e++) gg[v * C + e] += (float)(dx[(size_t)i * C + e] / cnt[i]);
                    }
        }
        gpu_up(t->g5, gg, V * C * 4);
    }
    free(x), free(gg), free(mk), free(px), free(dx), free(cnt);
    return w * L;
}
static int vic_add(ssl_train *t, int lev, const float *tap, const uint8_t *mask, size_t n, int C, float *g, int have)
{
    gpu_down(t->hx, tap, n * C * 4);
    gpu_down(t->hm, mask, n);
    size_t live = 0;
    for (size_t v = 0; v < n; v++) live += !t->hm[v];
    if (live < 2) return 0;
    const size_t step = (live + VIC_CELLS - 1) / VIC_CELLS;
    int m = 0;
    size_t *at = malloc(sizeof(size_t) * VIC_CELLS);
    for (size_t v = 0, k = 0; v < n; v++) {
        if (t->hm[v]) continue;
        if (k++ % step == 0 && m < VIC_CELLS) memcpy(t->hr + (size_t)m * C, t->hx + v * C, (size_t)C * 4), at[m++] = v;
    }
    const int warm = !ssl_vic_ready(t->va[lev]);
    const double L = ssl_aux_vic(t->hr, m, t->va[lev], t->hgr);
    if (warm) { free(at); return 0; }   /* the call measured the anchors: no gradient */
    double ss = 0;
    for (size_t i = 0; i < (size_t)m * C; i++) ss += (double)t->hgr[i] * t->hgr[i];
    const double ms = ss / ((double)n * C);
    if (!(ms > 0) || !fp_isfinite(ms)) { free(at); return 0; }
    t->vema[lev][0] = 0.99 * t->vema[lev][0] + 0.01 * ms, t->vema[lev][1] = 0.99 * t->vema[lev][1] + 0.01;
    const float sc = (float)(ssl_vic_weight(t->va[lev], L) / sqrt(t->vema[lev][0] / t->vema[lev][1]));
    memset(t->hg, 0, n * C * 4);
    for (int r = 0; r < m; r++) for (int c = 0; c < C; c++) t->hg[at[r] * C + c] = t->hgr[(size_t)r * C + c] * sc;
    free(at);
    gpu_up(t->dvg, t->hg, n * C * 4);
    if (have) gopt_axpby(g, t->dvg, n * C, 1.f, 1.f);
    else GPU_CK(cudaMemcpy(g, t->dvg, n * C * 4, cudaMemcpyDeviceToDevice));
    t->vsum += L, t->vn++;
    return 1;
}
/* a global crop's DINO box in level-5 cells (ssl 7): with cfg dino_edge, the cells at least the scoring edge (ssld_edge, rounded up to whole
   cells) from every face, as iBOT scores only tokens that far in (a cell near a face carries the zero padding's imprint: SSL.md's edge sweep);
   the whole crop when nothing would remain */
static void gbox(const ssl_train *t, const crop *c, int box[6])
{
    const int s = c->c.n[0] / 32, m = t->c.dino_edge ? (ssld_edge(t->S) + 31) / 32 : 0, k = s - 2 * m >= 1 ? m : 0;
    for (int a = 0; a < 3; a++) box[a] = c->c.o[a] / 32 + k, box[3 + a] = s - 2 * k;
}
static int run_prep(ssl_train *t, sprep *q, int k0, ssl_stats *st)
{
    const cfg *c = &t->c;
    gnet *g = t->g;
    const int P = q->P, ng = q->ng, nl = q->nl, nga = q->nga, nla = q->nla, nrow = q->nrow;
    const crop *gc = q->gc, *lc = q->lc;
    int (*gan)[3] = q->gan, (*lan)[3] = q->lan;
    const int *slot0 = q->slot0, *rbeg = q->rbeg;
    const uint64_t step = q->step;
    const double mtot = q->mtot;
    *st = q->st;
    ssl_begin(t->s, step, c->w_sd ? 2 * P + 2 * nl : 1, c->w_sd ? ng : 1);
    t->nkol = ng;
    if (t->sv) sviews_step(t->sv);   /* ssl_views gpu: each sample's region uploaded once, each global made once this step */
    /* 3. the teacher */
    if (c->w_sd) {
        for (int k = 0; k < nga; k++) {
            if (!t->sv) gteacher_fwd(g, q->hb[HB_TA][k].p, gan[k], 3);
            else if (put_globals(t, q, k, 1)) return -1;
            else gteacher_fwd_dev(g, t->dA, gan[k], 3);
            gnet_tap(g, 5, t->d5);
            gnet_tap_mask(g, 5, t->m5);
            const int n5[3] = {gan[k][0] / 32, gan[k][1] / 32, gan[k][2] / 32};
            if (c->ssl_headnorm) ssl_ln_dev(t->d5, t->d5, vol3(n5), 192);   /* the teacher's taps are read by the heads only */
            for (int i = 0; i < ng; i++) {
                if (gc[i].c.arena != k) continue;
                int box[1][6];
                gbox(t, &gc[i], box[0]);
                if (c->sd_terms & 1) ssl_teacher_global(t->s, t->d5, t->m5, n5, box, 1, slot0[gc[i].p] + gc[i].a);
            }
            /* the rows whose teacher cell is in this arena: those of student view a whose other view 1 - a lies here */
            gnet_tap(g, 3, t->d3);
            if (c->ssl_headnorm) ssl_ln_dev(t->d3, t->d3, vol3(gan[k]) / 512, 128);
            for (int p = 0; p < P; p++)
                for (int a = 0; a < 2; a++) {
                    int here = 0;
                    for (int i = 0; i < ng; i++) here |= gc[i].p == p && gc[i].a == (c->ibot_mode == 1 || c->ibot_mode == 3 ? a : 1 - a) && gc[i].c.arena == k;
                    const int r0 = rbeg[2 * p + a], r1 = rbeg[2 * p + a + 1];
                    if (here && r1 > r0 && (c->sd_terms & 2)) {
                        ssl_teacher_dense(t->s, t->d3, q->tcell + r0, r1 - r0, r0);
                        spread3(t->d3, (size_t)vol3(gan[k]) / 512, q->tcell + r0, r1 - r0, st->sp_t);
                    }
                }
        }
        ssl_teacher_end(t->s);
    }
    (void)nrow;
    /* 4. the student's globals. MGM is the mean over the step's masked voxels with a target (ssl_mgm's mean of one arena, weighted by
       that arena's share), so the loss and its gradient do not depend on how the crops were packed */
    int k = k0;
    for (int a = 0; a < nga; a++, k++) {
        const size_t V = vol3(gan[a]);
        if (t->sv && put_globals(t, q, a, 0)) return -1;   /* ssl_views gpu: the student's arena in dA, the MGM target in tg */
        if (c->w_mgm) {
            if (!t->sv) gpu_up(t->tg, q->hb[HB_TG][a].p, V);
            gpu_up(t->mk, q->hb[HB_MK][a].p, V);
            if (t->did) {
                gpu_up(t->did, q->hb[HB_ID][a].p, V);
                ssl_mgm_ids(t->s, t->did);
            }
        }
        const uint64_t fs = step | (uint64_t)k << 40;
        const int flev = c->mgm_d1 ? 1 : c->w_mgm ? -1 : 3;   /* mgm_d1: the student stops at d_1 (d_0 and the head get no gradient) */
        if (t->sv) gnet_fwd_dev(g, nullptr, t->dA, nullptr, nullptr, gan[a], fs, flev);
        else gnet_fwd(g, nullptr, q->hb[HB_SA][a].p, nullptr, nullptr, gan[a], fs, flev);
        if (c->w_sd) {
            const int n5[3] = {gan[a][0] / 32, gan[a][1] / 32, gan[a][2] / 32};
            gnet_tap(g, 5, t->d5);
            gnet_tap_mask(g, 5, t->m5);
            ssl_tok tok[2 * MAXP];
            int nt = 0;
            for (int i = 0; i < ng; i++) {
                if (gc[i].c.arena != a) continue;
                const int p = gc[i].p;
                tok[nt] = (ssl_tok){{}, {slot0[p] + (1 - gc[i].a), -1}, p, 1};
                gbox(t, &gc[i], tok[nt++].box);
            }
            int have5 = 0;
            if (c->ssl_headnorm) ssl_ln_dev(t->d5, t->x5, vol3(n5), 192);
            if (c->sd_terms & 1) {
                st->dino += ssl_student_global(t->s, c->ssl_headnorm ? t->x5 : t->d5, t->m5, n5, tok, nt, t->g5);
                if (c->ssl_headnorm) {
                    st->dino += koleo_bb(t, n5, tok, nt);
                    ssl_ln_bwd_dev(t->d5, t->g5, vol3(n5), 192);   /* back to the stored tap, before vic adds its own */
                }
                tokw(t, q->vsm, tok, nt);
                have5 = 1;
            }
            if (c->vic) have5 |= vic_add(t, 0, t->d5, t->m5, vol3(n5), 192, t->g5, have5);
            if (t->alev >> 5 & 1) have5 |= ssl_anchor_add(&t->anc[5], t->d5, t->m5, vol3(n5), t->g5, have5, t->ad2);
            if (have5) gnet_tap_grad(g, 5, t->g5);
            gnet_tap(g, 3, t->d3);
            /* the scored cells of every student view in this arena, in one call (it overwrites the whole tap gradient) */
            int n3 = 0;
            for (int i = 0; i < ng; i++) {
                if (gc[i].c.arena != a || gc[i].a > 1) continue;
                const int v = 2 * gc[i].p + gc[i].a;
                for (int r = rbeg[v]; r < rbeg[v + 1]; r++) q->acell[n3] = q->scell[r], q->arow[n3++] = q->srow[r];
            }
            if (n3 && (c->sd_terms & 2)) {
                spread3(t->d3, V / 512, q->acell, n3, st->sp_s);
                if (c->ssl_headnorm) ssl_ln_dev(t->d3, t->x3, V / 512, 128);
                st->ibot += ssl_student_dense(t->s, c->ssl_headnorm ? t->x3 : t->d3, V / 512, q->acell, q->arow, n3, t->g3);
                if (c->ssl_headnorm) ssl_ln_bwd_dev(t->d3, t->g3, V / 512, 128);
                if (t->w) {   /* per source: a row's place from the (place, view) row ranges */
                    const int nr = ssl_tok_losses(t->s, 1, t->tl);
                    src_dense(t->w, q->vsm, P, rbeg, q->arow, t->tl, nr < n3 ? nr : n3);
                }
            }
            const int had3 = n3 && (c->sd_terms & 2) && !c->ibot_nograd;   /* ibot_nograd (diagnostic): the dense head trains, the backbone gets nothing from iBOT */
            int have3 = had3;
            if (c->vic) {
                gnet_tap_mask(g, 3, t->m3);
                have3 |= vic_add(t, 1, t->d3, t->m3, V / 512, 128, t->g3, had3);
            }
            if (t->alev >> 3 & 1) {
                gnet_tap_mask(g, 3, t->amk);
                have3 |= ssl_anchor_add(&t->anc[3], t->d3, t->amk, V / 512, t->g3, have3, t->ad2);
            }
            if (have3) gnet_tap_grad(g, 3, t->g3);
            for (int l = 4; l >= 1; l--) {   /* the anchored levels without a gradient of their own (d_1 has one with mgm_d1) */
                if (l == 3 || !(t->alev >> l & 1) || (l == 1 && c->mgm_d1)) continue;
                gnet_tap(g, l, t->ax);
                gnet_tap_mask(g, l, t->amk);
                if (ssl_anchor_add(&t->anc[l], t->ax, t->amk, V >> 3 * l, t->ag, 0, t->ad2)) gnet_tap_grad(g, l, t->ag);
            }
        } else if (t->alev)   /* MGM alone (mgm_d1, w_sd 0): the anchored levels 5 .. 2 have no gradient of their own; d_1 beside MGM's below */
            for (int l = 5; l >= 2; l--) {
                if (!(t->alev >> l & 1)) continue;
                gnet_tap(g, l, t->ax);
                gnet_tap_mask(g, l, t->amk);
                if (ssl_anchor_add(&t->anc[l], t->ax, t->amk, V >> 3 * l, t->ag, 0, t->ad2)) gnet_tap_grad(g, l, t->ag);
            }
        if (c->w_mgm && c->mgm_d1) {   /* MGM from d_1 (ssl_aux.h) */
            const double w = mtot > 0 ? q->mcnt[a] / mtot : 0;
            gnet_tap(g, 1, t->d1);
            st->mgm += ssl_mgm1_arena(t->m1, t->d1, t->tg, t->mk, gan[a], w, t->g1);
            const size_t n1 = V / 8 * 64;
            double ms1;   /* the raw d_1 gradient's mean square (ssl_stats mgm1_*: what reached the backbone, before and after the balancer) */
            const float f1 = ssl_mgm1_balance(t->m1, t->s, t->g1, n1, &ms1);
            if (ms1 > 0 && fp_isfinite(ms1)) st->mgm1_raw += ms1 * (double)n1, st->mgm1_after += (double)f1 * f1 * ms1 * (double)n1, st->mgm1_n += (double)n1;
            if (t->alev >> 1 & 1) {
                gnet_tap_mask(g, 1, t->amk);
                ssl_anchor_add(&t->anc[1], t->d1, t->amk, V / 8, t->g1, 1, t->ad2);
            }
            gnet_tap_grad(g, 1, t->g1);
        } else if (c->w_mgm) {
            const uint16_t *lg = gnet_logits(g);   /* fp16 planes: the fused row-group path packs dL/dlogits without fp32 planes */
            const double w = mtot > 0 ? q->mcnt[a] / mtot : 0;
            double hl[2];
            ssl_head_rows16w(t->s, lg, REF_ROW_GREY + SSL_BINS, nullptr, nullptr, t->tg, t->mk, nullptr, V, mx_seed(g->r->run, fs, REF_NCONV, 1), gnet_gz(g), hl, w);
            st->mgm += w * hl[1];
            if (t->did) {
                double sum[SSL_MAXID], cnt[SSL_MAXID];
                ssl_mgm_id_sums(t->s, sum, cnt);
                src_mgm(t->w, q->vsm, P, sum, cnt);
                ssl_mgm_ids(t->s, nullptr);
            }
        }
        gnet_bwd(g);
        gnet_grad_accum(g, GA_ADD);
        st->arenas++;
        st->vox += (double)V;
    }
    /* 5. the student's locals: forward to the bottleneck, DINO against both teacher slots of the place */
    for (int a = 0; a < nla; a++, k++) {
        const size_t V = vol3(lan[a]);
        ssl_tok *tok = malloc(sizeof *tok * ((size_t)nl + 1));
        int nt = 0;
        for (int i = 0; i < nl; i++) {
            if (lc[i].c.arena != a) continue;
            const int s = lc[i].c.n[0] / 32, p = lc[i].p;
            tok[nt++] = (ssl_tok){{lc[i].c.o[0] / 32, lc[i].c.o[1] / 32, lc[i].c.o[2] / 32, s, s, s}, {slot0[p], slot0[p] + 1}, p, 0};
        }
        if (t->sv && put_locals(t, q, a)) { free(tok); return -1; }
        if (t->sv) gnet_fwd_dev(g, nullptr, t->dA, nullptr, nullptr, lan[a], step | (uint64_t)k << 40, 5);
        else gnet_fwd(g, nullptr, q->hb[HB_LA][a].p, nullptr, nullptr, lan[a], step | (uint64_t)k << 40, 5);
        const int n5[3] = {lan[a][0] / 32, lan[a][1] / 32, lan[a][2] / 32};
        gnet_tap(g, 5, t->d5);
        gnet_tap_mask(g, 5, t->m5);
        if (c->ssl_headnorm) ssl_ln_dev(t->d5, t->x5, vol3(n5), 192);
        st->dino += ssl_student_global(t->s, c->ssl_headnorm ? t->x5 : t->d5, t->m5, n5, tok, nt, t->g5);
        if (c->ssl_headnorm) ssl_ln_bwd_dev(t->d5, t->g5, vol3(n5), 192);
        gnet_tap_grad(g, 5, t->g5);
        tokw(t, q->vsm, tok, nt);
        gnet_bwd(g);
        gnet_grad_accum(g, GA_ADD);
        st->arenas++;
        st->vox += (double)V;
        free(tok);
    }
    if (t->kb) sslk_post(t->kb);   /* the step's backbone KoLeo units join its queue */
    return 0;
}
/* the step on P samples, built here (tests) */
static int run(ssl_train *t, ssld_sample *sm, int P, uint64_t step, int k0, ssl_stats *st)
{
    sprep q = {};
    prep_build(t, &q, sm, P, step);
    q.sm = sm, q.nsm = P, q.own = 0;   /* the caller's samples (ssl_views gpu reads their regions) */
    const int r = run_prep(t, &q, k0, st);
    if (t->sv) sviews_end(t->sv);   /* the step's device cache closes with the step */
    prep_free(&q);
    return r;
}

/* ---- the prep thread: draws and builds step s + 1 while the device runs step s (two sprep slots) ---- */
struct sprep_q {
    pthread_t th;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    sprep q[2];
    int ready[2], stop, started;
    uint64_t step0;         /* the first step it builds */
    uint64_t built;         /* steps built so far */
    uint64_t taken;         /* steps handed to the device */
};
static void *prep_thread(void *arg)
{
    ssl_train *t = arg;
    sprep_q *Q = t->Q;
    const int P = t->c.places;
    uint64_t next = t->next;
    for (;;) {
        pthread_mutex_lock(&Q->mu);
        const int s = (int)(Q->built & 1);
        while (!Q->stop && Q->ready[s]) pthread_cond_wait(&Q->cv, &Q->mu);
        if (Q->stop) { pthread_mutex_unlock(&Q->mu); return nullptr; }
        pthread_mutex_unlock(&Q->mu);
        sprep *q = &Q->q[s];
        const uint64_t step = Q->step0 + Q->built;
        ssld_sample *sm = calloc((size_t)P, sizeof *sm);
        prep_clear(q);
        q->st.bad = 0, q->fail = 0, q->nman = 0;
        if (q->man) q->man[0] = 0;
        int got = 0;
        for (int p = 0; p < P && !q->fail; p++) {
            for (;;) {
                const int rc = ssld_loader_next(t->L, &sm[p]);
                next++;
                if (!rc) { got++; break; }
                fprintf(stderr, "ssl_train: draw %llu %s, the next draw replaces it\n", (unsigned long long)(next - 1), rc == -2 ? "refused by the guard" : "unreadable");
                ssld_free(&sm[p]);
                if (++q->st.bad > 8 * P) { q->fail = 1; break; }
            }
            char line[2048];
            if (!q->fail && ssld_manifest(&sm[p], line, sizeof line) > 0) man_add(q, step, line);
        }
        if (!q->fail) prep_build(t, q, sm, P, step);
        if (!q->fail && t->sv) q->sm = sm, q->nsm = got, q->own = 1;   /* ssl_views gpu: the device part makes the views from them */
        else {
            for (int p = 0; p < got; p++) ssld_free(&sm[p]);
            free(sm);
        }
        q->next = next;
        pthread_mutex_lock(&Q->mu);
        Q->ready[s] = 1;
        Q->built++;
        pthread_cond_broadcast(&Q->cv);
        const int fail = q->fail;
        pthread_mutex_unlock(&Q->mu);
        if (fail) return nullptr;
    }
}
static void prep_stop(ssl_train *t)
{
    sprep_q *Q = t->Q;
    if (!Q) return;
    if (Q->started) {
        pthread_mutex_lock(&Q->mu);
        Q->stop = 1;
        pthread_cond_broadcast(&Q->cv);
        pthread_mutex_unlock(&Q->mu);
        pthread_join(Q->th, nullptr);
    }
    prep_free(&Q->q[0]), prep_free(&Q->q[1]);
    pthread_mutex_destroy(&Q->mu), pthread_cond_destroy(&Q->cv);
    free(Q);
    t->Q = nullptr;
}

static void mon_means(ssl_train *t, const ssl_stats *st)
{
    t->md += st->dino, t->mn++;
    if (st->ibot_rows) t->mi += st->ibot, t->mni++;
    if (st->mgm_vox > 0) t->mm += st->mgm, t->mnm++;
}
int ssl_train_step(ssl_train *t, uint64_t step, int k0, ssl_stats *st)
{
    if (!t->Q) {   /* the first step: the prep thread starts from it and the loader's next draw */
        sprep_q *Q = calloc(1, sizeof *Q);
        pthread_mutex_init(&Q->mu, nullptr);
        pthread_cond_init(&Q->cv, nullptr);
        Q->step0 = step;
        t->Q = Q;
        Q->started = !pthread_create(&Q->th, nullptr, prep_thread, t);
        if (!Q->started) { fprintf(stderr, "ssl_train: cannot start the prep thread\n"); abort(); }
    }
    sprep_q *Q = t->Q;
    if (step != Q->step0 + Q->taken) { fprintf(stderr, "ssl_train: step %llu after step %llu (steps run in order)\n", (unsigned long long)step, (unsigned long long)(Q->step0 + Q->taken - 1)); abort(); }
    /* 1. the draws and the host part, built ahead */
    const double w0 = now();
    const int s = (int)(Q->taken & 1);
    pthread_mutex_lock(&Q->mu);
    while (!Q->ready[s]) pthread_cond_wait(&Q->cv, &Q->mu);
    pthread_mutex_unlock(&Q->mu);
    const double wait = now() - w0;
    sprep *q = &Q->q[s];
    if (q->fail) { memset(st, 0, sizeof *st); st->bad = q->st.bad; return -1; }
    if (q->nman) fputs(q->man, t->man);
    t->next = q->next;
    t->lstep = step;
    const int r = run_prep(t, q, k0, st);
    if (t->sv) sviews_end(t->sv);   /* the step's device cache closes with the step */
    st->wait = wait;
    mon_means(t, st);
    pthread_mutex_lock(&Q->mu);
    Q->ready[s] = 0;
    Q->taken++;
    pthread_cond_broadcast(&Q->cv);
    pthread_mutex_unlock(&Q->mu);
    return r;
}

void ssl_train_snap(ssl_train *t)
{
    if (t->dP0) GPU_CK(cudaMemcpyAsync(t->dP0, t->g->dP, t->g->r->nw * 4, cudaMemcpyDeviceToDevice, 0)), t->snapped = 1;
    if (t->nupd >= t->c.upd_log) return;
    const size_t np = t->g->r->np, nh = ssl_np(t->s);
    if (!t->P0) t->P0 = malloc(np * 4), t->P1 = malloc(np * 4), t->H0 = malloc(nh * 4);
    gpu_down(t->P0, t->g->dP, np * 4);
    memcpy(t->H0, ssl_params(t->s), nh * 4);
}
static double rel(const float *a, const float *b, size_t n)   /* ||b - a|| / ||a|| */
{
    double d = 0, w = 0;
    for (size_t i = 0; i < n; i++) d += ((double)b[i] - a[i]) * ((double)b[i] - a[i]), w += (double)a[i] * a[i];
    return w > 0 ? sqrt(d / w) : NAN;
}
/* the backbone's relative update of the step, ||W_after - W_before|| / ||W_before||, median over the convs the step moved (P0 before, P1
   after). Not over all 44: without MGM the student stops at d_3 (w_sd alone) and the convs above it get no gradient, more than half of
   them, so the median over all 44 was 0 and the first step aborted (found by ssltoy's base arm) */
static double backbone_r(ssl_train *t)
{
    double v[REF_NCONV];
    int n = 0;
    ssl_relseg(t->dP0, t->g->dP, t->roff, t->rlen, REF_NCONV, t->dacc, v);
    for (int i = 0; i < REF_NCONV; i++) if (v[i] > 0) v[n++] = v[i];
    if (!n) return 0;
    for (int i = 1; i < n; i++) for (int j = i; j > 0 && v[j - 1] > v[j]; j--) { const double x = v[j]; v[j] = v[j - 1]; v[j - 1] = x; }
    return n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
static void upd_report(ssl_train *t, uint64_t step)
{
    const ref *r = t->g->r;
    const size_t nh = ssl_np(t->s);
    const float *P1 = t->P1;
    const float *H1 = ssl_params(t->s);
    if (!t->upd) {
        char p[1100];
        snprintf(p, sizeof p, "%s/upd.tsv", t->out);
        t->upd = fopen(p, "w");
        fprintf(t->upd, "# step\tbackbone_median\tbackbone_max\tmax_conv\tconv27_bottleneck\tconv33_d3\tconv43_head\tgW1\tgW2\tgW3\tgV\tdW1\tdW2\tdW3\tdV\n");
    }
    double v[REF_NCONV], srt[REF_NCONV], mx = 0;
    int im = 0;
    for (int i = 0; i < REF_NCONV; i++) {
        const refcv *c = &r->cv[i];
        v[i] = rel(t->P0 + c->w, P1 + c->w, (size_t)c->co * 27 * c->ci), srt[i] = v[i];
        if (v[i] > mx) mx = v[i], im = i;
    }
    for (int i = 1; i < REF_NCONV; i++) for (int j = i; j > 0 && srt[j - 1] > srt[j]; j--) { const double x = srt[j]; srt[j] = srt[j - 1]; srt[j - 1] = x; }
    fprintf(t->upd, "%llu\t%.3e\t%.3e\t%d\t%.3e\t%.3e\t%.3e", (unsigned long long)step, srt[REF_NCONV / 2], mx, im, v[27], v[33], v[43]);
    const ssl_cfg c = ssl_defaults();
    const size_t H = (size_t)c.hid, E = (size_t)c.emb;
    size_t o = 0;
    for (int h = 0; h < 2; h++) {
        const size_t ci = h ? (size_t)c.cd : (size_t)c.cg, K = h ? (size_t)(t->c.ssl_kd ? t->c.ssl_kd : c.kd) : (size_t)c.kg;
        const size_t w1 = o, w2 = w1 + H * ci + H, w3 = w2 + H * H + H, vv = w3 + E * H + E;
        fprintf(t->upd, "\t%.3e\t%.3e\t%.3e\t%.3e", rel(t->H0 + w1, H1 + w1, H * ci), rel(t->H0 + w2, H1 + w2, H * H), rel(t->H0 + w3, H1 + w3, E * H), rel(t->H0 + vv, H1 + vv, K * E));
        o = vv + K * E;
    }
    fprintf(t->upd, "%s\n", o == nh ? "" : "\t(layout mismatch)");
    fflush(t->upd);
}
int ssl_train_after(ssl_train *t)
{
    if (t->m1) ssl_mgm1_step(t->m1, 1e-3);   /* the d_1 grey head: Adam at opt.h's default step (its own optimiser; off the derived step) */
    const int log = t->nupd < t->c.upd_log;
    if (log && t->P0) gpu_down(t->P1, t->g->dP, t->g->r->np * 4);   /* upd_log: the backbone after its step (net_apply) */
    if (!t->c.w_sd) { if (log) upd_report(t, t->lstep), t->nupd++; return 0; }
    /* the heads' step: each head tensor moves by the backbone's relative update of this step times its own RMS (ssl_rel; ssl_head.h) */
    const double r = t->dP0 && t->snapped ? backbone_r(t) : 0;
    t->snapped = 0;
    if (!t->napply++ && t->rel && !(r > 0)) {   /* the first step: a head step without the backbone's r is a wiring error */
        fprintf(stderr, "ssl_train: the first heads' step has no backbone relative update (r = %g; ssl_train_snap before net_apply?)\n", r);
        abort();
    }
    t->rsum += r, t->rn++;
    ssl_rel(t->s, r);
    const int skip = !ssl_apply(t->s);
    if (log) {
        ssl_params(t->s);   /* the host copy after the step */
        upd_report(t, t->lstep), t->nupd++;
    }
    if (skip) fprintf(stderr, "ssl_train: a non-finite head gradient, the heads' step skipped\n");
    if (!t->c.teacher_frozen) gteacher_update(t->g, TEMA);
    return skip;
}

void ssl_train_log(ssl_train *t, int step, const ssl_stats *s, int ns, double sec)
{
    const double d = ns > 0 ? ns : 1;
    fprintf(t->log, "%d\t%.6f\t%.6f\t%.6f\t%.2f\t%.2f\t%d\t%.3f\t%.3f\t%.0f\t%.1f\t%.1f\t%.1f\t%d\t%.4g\t%.4g\t%.4g\t%.4g\n", step, s->dino / d, s->ibot / d, s->mgm / d, s->places / d,
            s->arenas / d, s->bad, s->wait / d, sec / d, s->mgm_vox / d, s->ibot_rows / d, s->dino_pairs / d, s->koleo_tok / d, s->head_skips,
            s->sp_s[2] ? s->sp_s[0] / s->sp_s[2] : NAN, s->sp_s[2] ? s->sp_s[1] / s->sp_s[2] : NAN, s->sp_t[2] ? s->sp_t[0] / s->sp_t[2] : NAN, s->sp_t[2] ? s->sp_t[1] / s->sp_t[2] : NAN);
    fflush(t->log);
    fflush(t->man);
    /* the stream's step record (train.c writes it): the same means as ssl.tsv; keys of losses that are off are n/a in the schema, and
       mon_put drops them */
    mon *mo = t->ms;
    mon_put(mo, "step", "loss.dino", s->dino / d), mon_put(mo, "step", "loss.ibot", s->ibot / d), mon_put(mo, "step", "loss.mgm", s->mgm / d);
    mon_put(mo, "step", "ssl.places", s->places / d), mon_put(mo, "step", "ssl.arenas", s->arenas / d), mon_put(mo, "step", "loader.bad_draws", s->bad);
    mon_put(mo, "step", "loader.ssl_wait_share", sec > 0 ? s->wait / sec : NAN);
    mon_put(mo, "step", "count.mgm_vox", s->mgm_vox / d), mon_put(mo, "step", "count.ibot_rows", s->ibot_rows / d);
    mon_put(mo, "step", "count.dino_pairs", s->dino_pairs / d), mon_put(mo, "step", "count.koleo_tok", s->koleo_tok / d), mon_put(mo, "step", "skip.heads", s->head_skips);
    /* the d_3 spread exists only over scored cells: an interval without any leaves the keys out (a gap health reports), not NaN */
    if (s->sp_s[2]) mon_put(mo, "step", "d3.spread_s", s->sp_s[0] / s->sp_s[2]), mon_put(mo, "step", "d3.rms_s", s->sp_s[1] / s->sp_s[2]);
    if (s->sp_t[2]) mon_put(mo, "step", "d3.spread_t", s->sp_t[0] / s->sp_t[2]), mon_put(mo, "step", "d3.rms_t", s->sp_t[1] / s->sp_t[2]);
}

enum { DRIFT_N = 8 };
/* one fixed crop (a teacher view of side n) into the drift set, while it has room and n matches the crops held (0: added) */
static int drift_add(ssl_train *t, const uint8_t *tch, int n)
{
    if (!tch || t->dn >= DRIFT_N || (t->dside && n != t->dside)) return -1;
    t->dside = n;
    t->dv[t->dn] = malloc((size_t)n * n * n);
    memcpy(t->dv[t->dn++], tch, (size_t)n * n * n);
    return 0;
}
/* the fixed crops: the teacher views of draws 2^61 + k (never a training draw), until DRIFT_N same-sized globals are held */
static void drift_open(ssl_train *t)
{
    for (uint64_t k = 0; k < 64 && t->dn < DRIFT_N; k++) {
        ssld_sample sm;
        if (ssld_draw_views(t->S, ((uint64_t)1 << 61) + k, &sm)) { ssld_free(&sm); continue; }   /* host views whatever ssl_views says */
        for (int a = 0; a < sm.ng && t->dn < DRIFT_N; a++) drift_add(t, sm.v[a].tch, sm.v[a].n);
        ssld_free(&sm);
    }
}
/* mean cosine of the teacher's global embeddings of the fixed crops against the previous call's (NAN at the first) */
static double drift_read(ssl_train *t)
{
    if (!t->dn) return NAN;
    const int n = t->dside, n5[3] = {n / 32, n / 32, n / 32}, C = t->s->c.cg, E = t->s->c.emb;
    const size_t V5 = (size_t)n5[0] * n5[1] * n5[2];
    float *x = calloc((size_t)t->dn * C, 4), *h = malloc(V5 * C * 4), *z = malloc((size_t)t->dn * E * 4);
    uint8_t *m = malloc(V5);
    for (int i = 0; i < t->dn; i++) {
        gteacher_fwd(t->g, t->dv[i], (const int[3]){n, n, n}, 3);
        gnet_tap(t->g, 5, t->d5);
        gnet_tap_mask(t->g, 5, t->m5);
        gpu_down(h, t->d5, V5 * C * 4);
        gpu_down(m, t->m5, V5);
        if (t->s->c.ln) ssl_ln_host(h, h, V5, C);
        int c = 0;
        for (size_t v = 0; v < V5; v++) {
            if (m[v]) continue;
            for (int k = 0; k < C; k++) x[(size_t)i * C + k] += h[v * C + k];
            c++;
        }
        for (int k = 0; k < C && c; k++) x[(size_t)i * C + k] /= (float)c;
    }
    ssl_embed(t->s, 0, 1, x, t->dn, z);
    double cs = NAN;
    if (t->dz0) {
        cs = 0;
        for (int i = 0; i < t->dn; i++) {
            double d = 0;
            for (int e = 0; e < E; e++) d += (double)z[(size_t)i * E + e] * t->dz0[(size_t)i * E + e];
            cs += d / t->dn;
        }
    } else t->dz0 = malloc((size_t)t->dn * E * 4);
    memcpy(t->dz0, z, (size_t)t->dn * E * 4);
    free(x), free(h), free(z), free(m);
    return cs;
}
int ssl_train_best(ssl_train *t, int *step, double *auc, double *auc137)
{
    if (!t || !t->w) return 0;
    const int s = sslw_probe_last(t->w, auc, auc137);
    if (s < 0 || s == t->best_seen) return 0;
    t->best_seen = s;
    if (s != t->mstep) return 0;   /* a probe of other weights (the watch's baseline at open: the resumed checkpoint itself) */
    if (!(*auc > t->best_auc)) return 0;
    t->best_auc = *auc, *step = s;
    return 1;
}
int ssl_train_monitor(ssl_train *t, int step)
{
    t->mstep = step;
    ssl_mon m = {};
    ssl_monitor(t->s, &m);
    /* DINO's centre of the global teacher logits: its spread over the prototypes and its RMS move since the previous read */
    const int KG = t->s->c.kg;
    double cm = 0, cv = 0, cd = 0;
    for (int k = 0; k < KG; k++) cm += t->s->cen[k] / KG;
    for (int k = 0; k < KG; k++) cv += (t->s->cen[k] - cm) * (t->s->cen[k] - cm) / KG;
    if (!t->cen0) t->cen0 = calloc((size_t)KG, 8);
    else for (int k = 0; k < KG; k++) cd += (t->s->cen[k] - t->cen0[k]) * (t->s->cen[k] - t->cen0[k]) / KG;
    memcpy(t->cen0, t->s->cen, (size_t)KG * 8);
    const double cen_std = sqrt(cv), cen_drift = sqrt(cd);
    const double tdrift = t->c.w_sd ? drift_read(t) : NAN;   /* the teacher's global embeddings of the fixed crops: cosine to the previous read */
    if (fp_isfinite(tdrift)) mon_put(t->ms, "mon", "mon.teacher_cos", tdrift);   /* none at the first read */
    mon_put(t->ms, "mon", "mon.cen_mean", cm), mon_put(t->ms, "mon", "mon.cen_std", cen_std), mon_put(t->ms, "mon", "mon.cen_drift", cen_drift);
    const int raw = t->c.w_sd ? m.trip : 0;   /* MGM alone: no head, no queue, no prototypes; only its gradient RMS and loss mean anything */
    /* Usage entropy of the targets (bits 1, 2; ent_g_t / ent_d_t; the raw teacher argmax ent_g / ent_d is logged beside it): collapse is
       the entropy low AND not rising, so these bits count only when the share of the maximum has not grown since the previous read (never
       at the first read). Bits 0 and 3 count as ssl_head sets them */
    const double sg = m.ent_g_max > 0 ? m.ent_g_t / m.ent_g_max : 0, sd = m.ent_d_max > 0 ? m.ent_d_t / m.ent_d_max : 0;   /* the targets' usage (ssl_head trips on it) */
    int trip = raw & ~(2 | 4 | 16 | 32);
    if ((raw & 2) && t->nmon && !(sg > t->sg)) trip |= 2;
    if ((raw & 4) && t->nmon && !(sd > t->sd)) trip |= 4;
    /* uninformative targets (16 global, 32 dense): a head leaving uniform has its targets' entropy falling read by read (glob160 from
       fresh heads: 0.963, 0.959, 0.953 of log K at its first three reads, its usage and embeddings healthy); the bit counts only when the
       targets' per-row entropy did not fall since the previous read */
    const double tg = m.tent_g, td = m.tent_d;
    if ((raw & 16) && t->nmon && !(tg < t->ptg)) trip |= 16;
    if ((raw & 32) && t->nmon && !(td < t->ptd)) trip |= 32;
    t->ptg = tg, t->ptd = td;
    t->sg = sg, t->sd = sd, t->nmon++;
    fprintf(t->mon, "%d\t%.4f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.4f\t%.4f\t%.3e\t%.3e\t%.3e\t%.5f\t%.5f\t%.5f\t%d\t%d\t%d\t%d\t%d\t%.3e\t%.4g\t%.4g\t%.4g\t%.5f\t%.4f\t%.4f\t%.4f\n", step, m.emb_std, m.ent_g, m.ent_g_t, m.ent_g_max,
            m.ent_d, m.ent_d_t, m.ent_d_max, m.agree, m.koleo_nn, m.rms[SSL_GLOBAL], m.rms[SSL_DENSE], m.rms[SSL_MGM], t->mn ? t->md / t->mn : 0, t->mni ? t->mi / t->mni : 0, t->mnm ? t->mm / t->mnm : 0, t->mn, t->mni, t->mnm, trip, raw, t->rn ? t->rsum / t->rn : 0, cm, cen_std, cen_drift, tdrift, m.rms_after[SSL_GLOBAL], m.rms_after[SSL_DENSE], m.rms_after[SSL_MGM]);
    /* the stream's monitor record: every ssl_mon field the catalog names; keys of losses that are off are n/a and dropped */
    mon *mo = t->ms;
    mon_put(mo, "mon", "mon.emb_std", m.emb_std), mon_put(mo, "mon", "mon.agree", m.agree), mon_put(mo, "mon", "mon.koleo_nn", m.koleo_nn);
    mon_put(mo, "mon", "mon.ent_g", m.ent_g), mon_put(mo, "mon", "mon.ent_g_t", m.ent_g_t), mon_put(mo, "mon", "mon.ent_g_max", m.ent_g_max);
    mon_put(mo, "mon", "mon.ent_d", m.ent_d), mon_put(mo, "mon", "mon.ent_d_t", m.ent_d_t), mon_put(mo, "mon", "mon.ent_d_max", m.ent_d_max);
    mon_put(mo, "mon", "mon.ent_g_v", m.ent_g_v), mon_put(mo, "mon", "mon.ent_d_v", m.ent_d_v), mon_put(mo, "mon", "mon.ent_g_tv", m.ent_g_tv), mon_put(mo, "mon", "mon.ent_d_tv", m.ent_d_tv);
    mon_put(mo, "mon", "mon.n_g", (double)m.n_g), mon_put(mo, "mon", "mon.n_d", (double)m.n_d), mon_put(mo, "mon", "mon.k_g", m.k_g), mon_put(mo, "mon", "mon.k_d", m.k_d);
    mon_put(mo, "mon", "mon.tent_g", m.tent_g), mon_put(mo, "mon", "mon.tent_d", m.tent_d), mon_put(mo, "mon", "mon.un_g", m.un_g), mon_put(mo, "mon", "mon.un_d", m.un_d);
    mon_put(mo, "mon", "mon.held_g", (double)m.held_g), mon_put(mo, "mon", "mon.held_d", (double)m.held_d), mon_put(mo, "mon", "mon.probe_g", m.probe_g), mon_put(mo, "mon", "mon.probe_d", m.probe_d);
    mon_put(mo, "mon", "mon.norel", (double)m.norel);
    mon_put(mo, "mon", "mon.koleo_clip", (double)m.koleo_clip), mon_put(mo, "mon", "mon.koleo_n", (double)m.koleo_n), mon_put(mo, "mon", "mon.tok_empty", (double)m.tok_empty);
    mon_put(mo, "mon", "grad.raw.global", m.rms[SSL_GLOBAL]), mon_put(mo, "mon", "grad.raw.dense", m.rms[SSL_DENSE]), mon_put(mo, "mon", "grad.raw.mgm", m.rms[SSL_MGM]);
    mon_put(mo, "mon", "grad.scale.global", m.scale[SSL_GLOBAL]), mon_put(mo, "mon", "grad.scale.dense", m.scale[SSL_DENSE]), mon_put(mo, "mon", "grad.scale.mgm", m.scale[SSL_MGM]);
    mon_put(mo, "mon", "grad.after.global", m.rms_after[SSL_GLOBAL]), mon_put(mo, "mon", "grad.after.dense", m.rms_after[SSL_DENSE]), mon_put(mo, "mon", "grad.after.mgm", m.rms_after[SSL_MGM]);
    /* a loss with no call since the last read (a step without iBOT rows, read with mon_every 1) has no value: a gap (health: gaps, warn),
       not NaN (health: nonfinite, which stopped a smoke run at step 3) */
    if (t->mn) mon_put(mo, "mon", "mon.loss.dino", t->md / t->mn);
    mon_put(mo, "mon", "mon.loss.koleo", m.loss[1]);
    if (t->mni) mon_put(mo, "mon", "mon.loss.ibot", t->mi / t->mni);
    if (t->mnm) mon_put(mo, "mon", "mon.loss.mgm", t->mm / t->mnm);
    if (t->c.vic) mon_put(mo, "mon", "mon.loss.vic", t->vn ? t->vsum / t->vn : 0);   /* 0 while the anchors are measured (VIC_WARM calls a level: no vic term applied yet); NaN there stopped a smoke run with mon_every 10 at step 10 (health nonfinite) */
    t->vsum = 0, t->vn = 0;
    if (t->rn) mon_put(mo, "mon", "mon.r_backbone", t->rsum / t->rn);
    mon_put(mo, "mon", "mon.trip", trip), mon_put(mo, "mon", "mon.trip_raw", raw);
    mon_row(mo, "mon", step);
    t->rsum = 0, t->rn = 0;
    t->md = t->mi = t->mm = 0, t->mn = t->mni = t->mnm = 0;
    fflush(t->mon);
    sslw_monitor(t->w, step);   /* the learning-quality records due at this step (between steps: no forward held) */
    return trip;
}

void ssl_train_save(ssl_train *t, ckpt *k)
{
    ssl_save(t->s, k);
    float f[2];
    memcpy(f, &t->next, 8);
    ckpt_add(k, "ssl_next", (int[]){2}, 1, f);
    memcpy(f, &t->best_auc, 8);   /* the best probe's AUC so far (a double in two floats' bytes) */
    ckpt_add(k, "ssl_best", (int[]){2}, 1, f);
    if (t->m1) ssl_mgm1_save(t->m1, k);
    if (t->alev) {
        size_t na = 0;
        for (int l = 1; l <= 5; l++) if (t->alev >> l & 1) na += 1 + 2 * (size_t)t->anc[l].C;
        float *fa = malloc(na * 4);
        size_t at = 0;
        for (int l = 1; l <= 5; l++) {
            if (!(t->alev >> l & 1)) continue;
            const ssl_anchor *a = &t->anc[l];
            fa[at++] = (float)a->k;
            for (int q = 0; q < a->C; q++) fa[at + q] = (float)a->mu0[q], fa[at + a->C + q] = (float)a->s0[q];
            at += 2 * (size_t)a->C;
        }
        ckpt_add(k, "anchor", (int[]){(int)na}, 1, fa);
        free(fa);
    }
    if (t->c.vic) {
        const int nv = (int)(ssl_vic_nsave(192) + ssl_vic_nsave(128));
        float *fv = malloc((size_t)nv * 4);
        ssl_vic_save(t->va[0], fv), ssl_vic_save(t->va[1], fv + ssl_vic_nsave(192));
        ckpt_add(k, "aux_vic2", (int[]){nv}, 1, fv);
        free(fv);
    }
}

/* ---------------- ssltrain: the step's composition on synthetic draws ----------------
   Two places of 2 globals (64^3) and 2 locals (32^3) each, the second global the first seen again (cell map the identity), masked
   tokens scored. The step runs twice from the same net and heads: crops packed into shared arenas, and each global alone (the
   budget one global). A packed crop computes what it computes alone (gtile), so every loss of the step - DINO + KoLeo, iBOT, MGM -
   must agree: a wrong crop origin, cell, slot or row in the packing would pair other features. Then the step on the sum is taken
   and the teacher moves. */
static void synth(ssld_sample *s, int p, uint64_t *z)
{
    memset(s, 0, sizeof *s);
    s->nv = 4, s->ng = 2;
    const int ng = 64, T = ng / SSLD_TOK, nt = T * T * T;
    for (int a = 0; a < 4; a++) {
        ssld_view *v = &s->v[a];
        const int n = a < 2 ? ng : 32;
        const size_t V = (size_t)n * n * n;
        v->n = n, v->global = a < 2;
        v->ct = malloc(V);
        for (size_t i = 0; i < V; i++) {
            *z = *z * 6364136223846793005ull + 1442695040888963407ull;
            v->ct[i] = (uint8_t)(40 + (*z >> 56) % 180 + 20 * p);
        }
        if (a < 2) {
            v->tch = malloc(V); v->ref = malloc(V); v->mask = calloc((size_t)nt, 1);
            memcpy(v->tch, v->ct, V);
            for (size_t i = 0; i < V; i++) v->ref[i] = (uint8_t)(255 - v->ct[i]);
            v->masked = 1;
            for (int u = 0; u < nt; u++) v->mask[u] = (u * 7 + a + p) % 3 == 0;
        }
    }
    for (int a = 0; a < 2; a++) {
        s->map[a] = malloc((size_t)nt * 4); s->score[a] = calloc((size_t)nt, 1);
        for (int u = 0; u < nt; u++) {
            s->map[a][u] = u;
            s->score[a][u] = s->v[a].mask[u];
            s->nscore[a] += s->score[a][u];
        }
    }
}
/* the test setup shared by sstep, sslmon and ssl-d's tests: a small ssl_train on a fresh net (seed 5, places 2, taps 5 and 3, small
   heads), the teacher equal to the student; sd / mgm the switches, w_koleo the KoLeo weight, mo a metrics stream or nullptr. The caller
   closes it with ssl_train_close and net_close(*m). No files are open (log, man, mon): a test that calls ssl_train_log / monitor opens them */
static int st_aux;   /* tests: bit 0 cfg vic, bit 1 cfg mgm_d1 for the next stest_open */
static ssl_train *stest_open(int dev, size_t maxvox, int sd, int mgm, float w_koleo, struct mon *mo, net **m)
{
    cfg *c = cfg_parse("seed 5\n");
    c->w_sd = sd, c->w_mgm = mgm, c->places = 2, c->vic = st_aux & 1, c->mgm_d1 = st_aux >> 1 & 1;
    *m = net_open_k(dev, 5, mgm ? REF_ROW_SURF : REF_K);
    ssl_train *t = calloc(1, sizeof *t);
    t->c = *c;
    t->c.text = nullptr;   /* the copy keeps the scalars; the parsed text goes with c */
    cfg_free(c);
    t->g = net_gnet(*m);
    gnet_recompute(t->g, t->c.recompute);   /* auto (-1) within the test's unbounded budget: the default rung */
    t->K = t->g->r->K;
    t->taps = 1 << 5 | 1 << 3 | (t->c.mgm_d1 ? 1 << 1 : 0);
    gnet_taps(t->g, t->taps);
    if (t->c.mgm_d1) t->m1 = ssl_mgm1_open(dev, 5);
    ssl_cfg sc = ssl_defaults();
    sc.max_slot = 4, sc.max_tok = 8, sc.hid = 256, sc.kg = 256, sc.kd = 512, sc.dq = 0;
    sc.w_koleo = w_koleo;
    t->s = ssl_open(&sc, dev, 5);
    gteacher_update(t->g, 0.f);
    t->maxvox = maxvox;
    t->avail = 1e18;   /* tests: the voxel cap alone decides the packing */
    bufs(t);
    relbufs(t);
    t->rel = sc.rel;
    t->ms = mo;
    return t;
}
/* ssl_toy.c's hooks (ssl_train.h): the trainer as ssl_train_open sets it up (the heads at ssl_head's sizes, bal_step, the cfg's switches)
   on a fresh net without the loader, the watch or files; and one whole step (accumulate, apply, the heads and the teacher) on samples
   the caller made */
ssl_train *ssl_train_toy_open(int dev, const cfg *c, net **m)
{
    *m = net_open_k(dev, c->seed, c->w_mgm && !c->mgm_d1 ? REF_ROW_SURF : REF_K);
    ssl_train *t = calloc(1, sizeof *t);
    t->c = *c;
    t->c.text = nullptr;
    t->g = net_gnet(*m);
    gnet_recompute(t->g, t->c.recompute);
    t->K = t->g->r->K;
    t->taps = (c->w_sd ? 1 << 5 | 1 << 3 : 0) | (c->mgm_d1 ? 1 << 1 : 0);
    anchor_open(t, nullptr);
    gnet_taps(t->g, t->taps);
    if (c->mgm_d1) t->m1 = ssl_mgm1_open(dev, c->seed);
    if (c->vic) t->va[0] = ssl_vic_open(192), t->va[1] = ssl_vic_open(128);   /* as ssl_train_open (fresh anchors) */
    ssl_cfg sc = ssl_defaults();
    sc.max_slot = 2 * c->places, sc.max_tok = 8 * c->places, sc.bal_step = 1, sc.ln = c->ssl_headnorm;
    if (c->ssl_headnorm) t->kw = sc.w_koleo, sc.w_koleo = 0, t->kb = sslk_open(192, sc.queue);
    t->s = ssl_open(&sc, dev, c->seed);
    if (c->w_sd) gteacher_update(t->g, 0.f);
    t->maxvox = (size_t)1 << 24;
    t->avail = 1e18;
    bufs(t);
    if (c->w_sd) relbufs(t);
    t->rel = sc.rel;
    return t;
}
int ssl_train_toy_step(ssl_train *t, ssld_sample *sm, int P, uint64_t step, ssl_stats *st)
{
    gnet_grad_accum(t->g, GA_BEGIN);
    const int r = run(t, sm, P, step, 0, st);
    gnet_grad_accum(t->g, GA_END);
    ssl_train_snap(t);
    const int ok = gnet_apply(t->g);
    if (!ok) {   /* a non-finite backbone gradient: which convs, and the step's losses (the first step's head step would abort on r = 0) */
        const ref *R = t->g->r;
        float *h = malloc(R->np * 4);
        gpu_down(h, t->g->dg, R->np * 4);
        fprintf(stderr, "ssl_train_toy_step %llu: gradient refused; DINO %g iBOT %g MGM %g; non-finite gradient entries per conv:", (unsigned long long)step, st->dino, st->ibot, st->mgm);
        for (int i = 0; i < REF_NCONV; i++) {
            const size_t o = R->cv[i].w, n = (size_t)R->cv[i].co * 27 * R->cv[i].ci;
            size_t nb = 0;
            for (size_t j = 0; j < n; j++) nb += !fp_isfinite(h[o + j]);
            if (nb) fprintf(stderr, " c%d:%zu", i, nb);
        }
        size_t tot = 0;
        for (size_t j = 0; j < R->np; j++) tot += !fp_isfinite(h[j]);
        fprintf(stderr, "; all params %zu of %zu\n", tot, R->np);
        free(h);
        t->snapped = 0;
        return -1;
    }
    ssl_train_after(t);
    return r;
}
struct gnet *ssl_train_gnet(ssl_train *t) { return t->g; }
struct ssl *ssl_train_heads(ssl_train *t) { return t->s; }

static int sstep(int dev, size_t maxvox, int mgm, ssl_stats *st, int *moved)
{
    net *m;
    /* w_koleo 0: KoLeo's neighbours are the tokens of one call (ssl_head.h): they depend on the packing by design */
    ssl_train *t = stest_open(dev, maxvox, 1, mgm, 0.f, nullptr, &m);
    ssld_sample sm[2];
    uint64_t z = 99;
    for (int p = 0; p < 2; p++) synth(&sm[p], p, &z);
    gnet_grad_accum(t->g, GA_BEGIN);
    const int r = run(t, sm, 2, 3, 0, st);
    gnet_grad_accum(t->g, GA_END);
    const size_t np = t->g->r->np;
    float *t0 = malloc(np * 4), *t1 = malloc(np * 4);
    gteacher_down(t->g, t0);
    ssl_train_snap(t);
    const int ok = gnet_apply(t->g);
    ssl_train_after(t);
    gteacher_down(t->g, t1);
    *moved = 0;
    for (size_t i = 0; i < np; i++) *moved += t0[i] != t1[i];
    *moved = ok ? *moved : -1;
    free(t0); free(t1);
    for (int p = 0; p < 2; p++) ssld_free(&sm[p]);
    ssl_train_close(t);
    net_close(m);
    return r;
}
static int test_ssltrain(void)
{
    GPU_TEST_DEV(dev);
    const int mgm = 1;   /* a K = 19 head: ink + grey rows */
    ssl_stats a, b;
    int ma, mb;
    const int ra = sstep(dev, (size_t)1 << 24, mgm, &a, &ma), rb = sstep(dev, (size_t)64 * 64 * 64, mgm, &b, &mb);
    printf("  packed: %d arenas, DINO+KoLeo %.9f, iBOT %.9f, MGM %.9f; each global alone: %d arenas, %.9f, %.9f, %.9f%s\n", a.arenas, a.dino, a.ibot, a.mgm,
           b.arenas, b.dino, b.ibot, b.mgm, mgm ? "" : " (MGM not run: the head has fewer than 19 rows)");
    printf("  the step on the sum: teacher values moved %d (packed) / %d (alone) of the net's parameters\n", ma, mb);
    int bad = ra || rb || a.arenas >= b.arenas;
    bad |= !fp_le(fabs(a.dino - b.dino), 1e-5 * fabs(b.dino)) || !fp_le(fabs(a.ibot - b.ibot), 1e-5 * fabs(b.ibot)) || !fp_le(fabs(a.mgm - b.mgm), 1e-5 * fabs(b.mgm));
    bad |= !fp_lt(0, a.dino) || !fp_lt(0, a.ibot) || (mgm && !fp_lt(0, a.mgm));
    bad |= ma < 1000 || mb < 1000;
    return bad;
}
ULTRA_TEST(ssltrain);

/* gsslaux: the step with cfg vic and mgm_d1 (ssl_aux.h) runs: DINO, iBOT, the d_1 MGM and the vic term are finite and positive, the
   d_1 head moves, the step moves the net; with mgm_d1 the student stops at d_1, so d_0a, d_0b and the head get no gradient */
static int test_gsslaux(void)
{
    GPU_TEST_DEV(dev);
    st_aux = 3;
    net *m;
    ssl_train *t = stest_open(dev, (size_t)1 << 24, 1, 1, 0.f, nullptr, &m);
    st_aux = 0;
    ssld_sample sm[2];
    uint64_t z = 99;
    for (int p = 0; p < 2; p++) synth(&sm[p], p, &z);
    ssl_stats st = {};
    int warm = 0;   /* the vic anchors are measured over its first VIC_WARM calls per level (no gradient): steps run, not applied, until set */
    for (; warm < 4 * VIC_WARM && !(ssl_vic_ready(t->va[0]) && ssl_vic_ready(t->va[1])); warm++) {
        gnet_grad_accum(t->g, GA_BEGIN);
        if (run(t, sm, 2, 3, 0, &st)) break;
        gnet_grad_accum(t->g, GA_END);
    }
    t->vn = 0, t->vsum = 0, st = (ssl_stats){};
    gnet_grad_accum(t->g, GA_BEGIN);
    const int r = run(t, sm, 2, 3, 0, &st);
    gnet_grad_accum(t->g, GA_END);
    const size_t np = t->g->r->np;
    float *g = malloc(np * 4);
    gpu_down(g, t->g->dg, np * 4);
    double gd0 = 0, gbb = 0;
    const ref *rr = t->g->r;
    for (size_t i = rr->cv[41].w; i < rr->cv[REF_HEAD].w + (size_t)rr->cv[REF_HEAD].co * 27 * rr->cv[REF_HEAD].ci; i++) gd0 += (double)g[i] * g[i];
    for (size_t i = 0; i < rr->cv[12].w; i++) gbb += (double)g[i] * g[i];
    float W0[8];
    ssl_train_snap(t);
    gnet_apply(t->g);
    ckpt *k = ckpt_new();
    ssl_mgm1_save(t->m1, k);
    memcpy(W0, ckpt_get(k, "mgm1")->d, sizeof W0);
    ssl_train_after(t);
    ckpt *k2 = ckpt_new();
    ssl_mgm1_save(t->m1, k2);
    const int hmoved = memcmp(W0, ckpt_get(k2, "mgm1")->d, sizeof W0) != 0;
    printf("  vic + mgm_d1: rc %d; DINO %.5f, iBOT %.5f, MGM(d_1) %.5f, vic %.5f over %d calls (anchors set %d, %d after %d steps); |grad| encoder %.3e, d_0a..head %.3e; d_1 head moved %d\n",
           r, st.dino, st.ibot, st.mgm, t->vn ? t->vsum / t->vn : NAN, t->vn, ssl_vic_ready(t->va[0]), ssl_vic_ready(t->va[1]), warm, sqrt(gbb), sqrt(gd0), hmoved);
    const int bad = r || !fp_lt(0, st.dino) || !fp_lt(0, st.ibot) || !fp_lt(0, st.mgm) || !(t->vn > 0) || !fp_isfinite(t->vsum) || !(gbb > 0) || gd0 != 0 || !hmoved;
    ckpt_free(k), ckpt_free(k2);
    free(g);
    for (int p = 0; p < 2; p++) ssld_free(&sm[p]);
    ssl_train_close(t);
    net_close(m);
    return bad;
}
ULTRA_TEST(gsslaux);

/* gsslviews: the step with the views made on the device (cfg ssl_views gpu) is the step with host arenas, on the same inputs. Synthetic
   samples carry a raw region (a 128^3 cube) and views that are plain sub-cubes of it (identity look and base, no shift, noise or symmetry),
   their host ct / tch / ref made as view_make makes them (masked tokens at the median grey of the view's real voxels; ref = tch). The two
   steps from the same net and heads must give the same DINO + KoLeo, iBOT and MGM (1e-5). */
static void synth_raw(ssld_sample *s, int p, uint64_t *z)
{
    enum { R = 128 };
    memset(s, 0, sizeof *s);
    s->nv = 4, s->ng = 2;
    s->raw = malloc((size_t)R * R * R);
    for (size_t i = 0; i < (size_t)R * R * R; i++) { *z = *z * 6364136223846793005ull + 1442695040888963407ull; s->raw[i] = (uint8_t)(40 + (*z >> 56) % 180 + 20 * p); }
    for (int a = 0; a < 3; a++) s->raw_o[a] = 0, s->raw_m[a] = R;
    const int ng = 64, T = ng / SSLD_TOK, nt = T * T * T;
    const int o0[3] = {16 + 8 * p, 24, 32};   /* both globals at the same place: the cell map is the identity */
    for (int a = 0; a < 4; a++) {
        ssld_view *v = &s->v[a];
        const int n = a < 2 ? ng : 32;
        const size_t V = (size_t)n * n * n;
        v->n = n, v->global = a < 2, v->look = v->base = EQ_IDENTITY, v->h = (uint64_t)(a + 1);
        for (int k = 0; k < 3; k++) v->o[k] = a < 2 ? o0[k] : 8 * (a + k) + 40 * p;
        v->ct = malloc(V);
        for (int zz = 0; zz < n; zz++)
            for (int y = 0; y < n; y++) memcpy(v->ct + ((size_t)zz * n + y) * n, s->raw + (((size_t)(v->o[0] + zz)) * R + (size_t)(v->o[1] + y)) * R + v->o[2], (size_t)n);
        if (a >= 2) continue;
        v->tch = malloc(V), v->ref = malloc(V), v->mask = calloc((size_t)nt, 1);
        memcpy(v->tch, v->ct, V), memcpy(v->ref, v->ct, V);
        v->masked = 1;
        for (int u = 0; u < nt; u++) v->mask[u] = (u * 7 + a + p) % 3 == 0, v->nmask += v->mask[u];
        long h[256] = {}, tot = 0, acc = 0;   /* the fill: view_make's median of the real voxels */
        for (size_t i = 0; i < V; i++) h[v->tch[i]]++;
        for (int g = 1; g < 256; g++) tot += h[g];
        v->fill = 1;
        for (int g = 1; g < 256 && tot; g++) if ((acc += h[g]) * 2 >= tot) { v->fill = (uint8_t)g; break; }
        for (size_t i = 0; i < V; i++) {
            const size_t zz = i / ((size_t)n * n), y = i / n % n, x = i % n;
            if (v->ct[i] && v->mask[(zz / SSLD_TOK * T + y / SSLD_TOK) * T + x / SSLD_TOK]) v->ct[i] = v->fill;
        }
    }
    for (int a = 0; a < 2; a++) {
        s->map[a] = malloc((size_t)nt * 4); s->score[a] = calloc((size_t)nt, 1);
        for (int u = 0; u < nt; u++) s->map[a][u] = u, s->score[a][u] = s->v[a].mask[u], s->nscore[a] += s->score[a][u];
    }
}
static int sstep_views(int dev, int gpu_views, ssl_stats *st)
{
    net *m;
    ssl_train *t = stest_open(dev, (size_t)1 << 24, 1, 1, 0.f, nullptr, &m);
    if (gpu_views) t->sv = sviews_open(dev), t->dA = dnew(t->maxvox);
    ssld_sample sm[2];
    uint64_t z = 77;
    for (int p = 0; p < 2; p++) synth_raw(&sm[p], p, &z);
    gnet_grad_accum(t->g, GA_BEGIN);
    const int r = !gpu_views || t->sv ? run(t, sm, 2, 3, 0, st) : -1;
    gnet_grad_accum(t->g, GA_END);
    for (int p = 0; p < 2; p++) ssld_free(&sm[p]);
    ssl_train_close(t);
    net_close(m);
    return r;
}
static int test_gsslviews(void)
{
    GPU_TEST_DEV(dev);
    ssl_stats a, b;
    const int ra = sstep_views(dev, 0, &a), rb = sstep_views(dev, 1, &b);
    printf("  host arenas: DINO+KoLeo %.9f, iBOT %.9f, MGM %.9f (%.0f masked voxels with a target); views on the device: %.9f, %.9f, %.9f (%.0f)\n", a.dino, a.ibot,
           a.mgm, a.mgm_vox, b.dino, b.ibot, b.mgm, b.mgm_vox);
    int bad = ra || rb;
    bad |= !fp_le(fabs(a.dino - b.dino), 1e-5 * fabs(a.dino)) || !fp_le(fabs(a.ibot - b.ibot), 1e-5 * fabs(a.ibot)) || !fp_le(fabs(a.mgm - b.mgm), 1e-5 * fabs(a.mgm));
    bad |= a.mgm_vox != b.mgm_vox || !fp_lt(0, a.dino) || !fp_lt(0, a.ibot) || !fp_lt(0, a.mgm);
    return bad;
}
ULTRA_TEST(gsslviews);


/* ---------------- ibotfit: the dense head alone can fit a fixed teacher ----------------
   iBOT only: N fixed d_3 cells as the student's tap, the same cells plus noise as the teacher's, the teacher's heads frozen (EMA 1),
   no backbone. 100 heads' steps; the student's loss must fall clearly below ln kd (a uniform student) and the targets must not be
   uniform. A loss stuck at ln kd here is a bug in the dense head, its gradient or its optimiser, not a property of the data */
static int ibotfit(int dev, int N, int kd, int hid, int STEPS)
{
    enum { C = 128 };
    ssl_cfg sc = ssl_defaults();
    sc.hid = hid, sc.kg = 64, sc.kd = kd, sc.dq = 0, sc.max_slot = 4, sc.max_tok = 8, sc.max_row = N, sc.ema = 1.f;
    sc.rel = 0;   /* the head alone, no backbone to derive a step from: Adam at ssl_cfg lr */
    ssl *s = ssl_open(&sc, dev, 7);
    float *xs = malloc((size_t)N * C * 4), *xt = malloc((size_t)N * C * 4), *g = malloc((size_t)N * C * 4);
    uint64_t z = 12345;
    for (size_t i = 0; i < (size_t)N * C; i++) {
        double u[2];
        for (int k = 0; k < 2; k++) { z = z * 6364136223846793005ull + 1442695040888963407ull; u[k] = ((z >> 11) + 0.5) / 9007199254740992.0; }
        const double nrm = sqrt(-2 * log(u[0])) * cos(6.283185307179586 * u[1]);
        xs[i] = (float)nrm;
        xt[i] = (float)(nrm + 0.3 * sin(i * 0.37));
    }
    int32_t *cell = malloc((size_t)N * 4), *row = malloc((size_t)N * 4);
    for (int i = 0; i < N; i++) cell[i] = i, row[i] = i;
    const float *ps = xs, *pt = xt;
    float *gs = g, *dxs = nullptr, *dxt = nullptr, *dg = nullptr;
    if (dev >= 0) {
        dxs = dnew((size_t)N * C * 4), dxt = dnew((size_t)N * C * 4), dg = dnew((size_t)N * C * 4);
        gpu_up(dxs, xs, (size_t)N * C * 4), gpu_up(dxt, xt, (size_t)N * C * 4);
        ps = dxs, pt = dxt, gs = dg;
    }
    double l0 = 0, l1 = 0, qmax = 0, hq = 0;
    for (int t = 0; t < STEPS; t++) {
        ssl_begin(s, (uint64_t)t, 1, 1);
        ssl_teacher_dense(s, pt, cell, N, 0);
        ssl_teacher_end(s);
        const double l = ssl_student_dense(s, ps, N, cell, row, N, gs);   /* per token: the call divides by the step's rows */
        if (!t) {
            float *q = malloc((size_t)N * sc.kd * 4);
            ssl_targets(s, q);
            for (int i = 0; i < N; i++) {
                double m = 0;
                for (int k = 0; k < sc.kd; k++) { const double v = q[(size_t)i * sc.kd + k]; m = fmax(m, v); if (v > 0) hq -= v * log(v) / N; }
                qmax += m / N;
            }
            free(q);
            l0 = l;
        }
        l1 = l;
        ssl_apply(s);
    }
    printf("  %s: iBOT per token %.4f -> %.4f over %d steps (ln K %.4f, the targets' entropy %.4f: the floor); mean max target %.4f (uniform %.5f)\n",
           dev >= 0 ? "device" : "CPU", l0, l1, STEPS, log((double)sc.kd), hq, qmax, 1.0 / sc.kd);
    if (dev >= 0) GPU_CK(cudaFree(dxs)), GPU_CK(cudaFree(dxt)), GPU_CK(cudaFree(dg));
    free(xs); free(xt); free(g); free(cell); free(row);
    ssl_close(s);
    return !(l1 - hq < 0.5 * (l0 - hq)) || !(qmax > 10.0 / sc.kd);   /* half the gap to the floor closed */
}
/* the small case (256 tokens, 512 prototypes) must fit; the desk step's shape (about 1,100 scored tokens, 8,192 prototypes, the dense
   queue off before step 5,000) is printed: its targets' entropy says how much there is to learn */
static int test_ibotfit(void) { const int bad = ibotfit(-1, 256, 512, 256, 300); ibotfit(-1, 1024, 8192, 2048, 20); return bad; }
ULTRA_TEST(ibotfit);
static int test_gibotfit(void) { GPU_TEST_DEV(dev); GPU_CK(cudaSetDevice(dev)); const int bad = ibotfit(dev, 256, 512, 256, 300); ibotfit(dev, 1024, 8192, 2048, 300); return bad; }
ULTRA_TEST(gibotfit);

/* sslproto --ckpt CKPT [--kd K]: the dense and global heads' prototypes in a checkpoint (tensor ssl_p, ssl_head.h's flat layout at the
   default widths): the mean and largest |cosine| between distinct prototypes (random directions in 256 dimensions: about 0.05), and the
   effective rank of the prototype matrix. A dense head whose prototypes have merged gives every token the same logits: a uniform
   student and iBOT at ln K whatever the targets */
static void protostat(const float *V, int K, int E, const char *name)
{
    double *u = malloc((size_t)K * E * 8), mc = 0, xc = 0, n = 0;
    for (int k = 0; k < K; k++) {
        double q = 0;
        for (int e = 0; e < E; e++) q += (double)V[(size_t)k * E + e] * V[(size_t)k * E + e];
        q = q > 0 ? 1 / sqrt(q) : 0;
        for (int e = 0; e < E; e++) u[(size_t)k * E + e] = V[(size_t)k * E + e] * q;
    }
    const int S = K < 1024 ? K : 1024;   /* pairs among the first S */
    double *G = calloc((size_t)E * E, 8), m[256] = {0};
    for (int a = 0; a < S; a++)
        for (int b = a + 1; b < S; b++) {
            double d = 0;
            for (int e = 0; e < E; e++) d += u[(size_t)a * E + e] * u[(size_t)b * E + e];
            mc += fabs(d), xc = fmax(xc, fabs(d)), n++;
        }
    for (int k = 0; k < K; k++) for (int e = 0; e < E && e < 256; e++) m[e] += u[(size_t)k * E + e] / K;
    double mm = 0;
    for (int e = 0; e < E && e < 256; e++) mm += m[e] * m[e];
    printf("%s: %d prototypes of %d: mean |cos| %.4f, max %.4f, |mean unit prototype| %.4f\n", name, K, E, mc / n, xc, sqrt(mm));
    free(u), free(G);
}
static int cmd_sslproto(int argc, char **argv)
{
    const char *p = nullptr;
    int kd = 8192;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--ckpt")) p = argv[i + 1];
        else if (!strcmp(argv[i], "--kd")) kd = atoi(argv[i + 1]);
    }
    ckpt *k = p ? ckpt_read(p) : nullptr;
    const ckpt_t *t = k ? ckpt_get(k, "ssl_p") : nullptr;
    if (!t) { fprintf(stderr, "sslproto: --ckpt CKPT with tensor ssl_p\n"); return 2; }
    const ssl_cfg c = ssl_defaults();
    const size_t H = c.hid, E = c.emb;
    const size_t g = H * c.cg + H + H * H + H + E * H + E, gV = g, d0 = g + (size_t)c.kg * E;
    const size_t dV = d0 + H * c.cd + H + H * H + H + E * H + E;
    if (dV + (size_t)kd * E != t->n) { fprintf(stderr, "sslproto: ssl_p has %zu values, the default widths with kd %d give %zu\n", t->n, kd, dV + (size_t)kd * E); return 2; }
    protostat(t->d + gV, c.kg, (int)E, "global");
    protostat(t->d + dV, kd, (int)E, "dense");
    ckpt_free(k);
    return 0;
}
ULTRA_CMD(sslproto, cmd_sslproto, "sslproto --ckpt CKPT [--kd K]: prototype spread of the self-distillation heads in a checkpoint");

/* sslmapcheck [--draws N] [--corpus_root DIR] [--index FILE]: on real draws, the teacher inputs (tch) of the two views at token u of
   view 0 and its mapped token map[0][u] of view 1 must show the same tissue: the correlation of the tokens' mean grey across the mapped
   pairs should be high, and that of a deliberately wrong pairing (map of another token) near 0 */
static int cmd_sslmapcheck(int argc, char **argv)
{
    int nd = 8;
    const char *cr = nullptr, *ix = nullptr;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--draws")) nd = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--corpus_root")) cr = argv[i + 1];
        else if (!strcmp(argv[i], "--index")) ix = argv[i + 1];
    }
    ssld_opt o = {.roots = "/vesuvius/ufsm/v2/ct,/vesuvius/nas/volcomp", .corpus_root = cr, .index = ix, .norm_dir = "/vesuvius/ultra/norm", .seed = 1};
    ssld_src *S = ssld_open(&o);
    if (!S) return 1;
    for (int d = 0; d < nd; d++) {
        ssld_sample s;
        if (ssld_draw(S, (uint64_t)d, &s)) { ssld_free(&s); continue; }
        const ssld_view *a = &s.v[0], *b = &s.v[1];
        const int T = a->n / SSLD_TOK, N = T * T * T, Tb = b->n / SSLD_TOK;
        double *ma = calloc(N, 8), *mb = calloc((size_t)Tb * Tb * Tb, 8);
        for (int z = 0; z < a->n; z++) for (int y = 0; y < a->n; y++) for (int x = 0; x < a->n; x++)
            ma[(z / SSLD_TOK * T + y / SSLD_TOK) * T + x / SSLD_TOK] += a->tch[((size_t)z * a->n + y) * a->n + x];
        for (int z = 0; z < b->n; z++) for (int y = 0; y < b->n; y++) for (int x = 0; x < b->n; x++)
            mb[(z / SSLD_TOK * Tb + y / SSLD_TOK) * Tb + x / SSLD_TOK] += b->tch[((size_t)z * b->n + y) * b->n + x];
        double r[2];
        for (int wrong = 0; wrong < 2; wrong++) {
            double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0, n = 0;
            for (int u = 0; u < N; u++) {
                const int v = wrong ? (u * 7919 + 13) % N : u;
                const int32_t m = s.map[0][v];
                if (m < 0) continue;
                const double X = ma[u], Y = mb[m];
                sx += X, sy += Y, sxx += X * X, syy += Y * Y, sxy += X * Y, n++;
            }
            const double cv = sxy / n - sx / n * sy / n, va = sxx / n - sx / n * sx / n, vb = syy / n - sy / n * sy / n;
            r[wrong] = va > 0 && vb > 0 ? cv / sqrt(va * vb) : NAN;
        }
        int nm = 0;
        for (int u = 0; u < N; u++) nm += s.map[0][u] >= 0;
        printf("draw %d: %d of %d tokens of view 0 mapped; token-mean grey correlation mapped %.3f, shuffled %.3f\n", d, nm, N, r[0], r[1]);
        free(ma), free(mb);
        ssld_free(&s);
    }
    ssld_close(S);
    return 0;
}
ULTRA_CMD(sslmapcheck, cmd_sslmapcheck, "sslmapcheck [--draws N] [--corpus_root DIR] [--index FILE]: the two views' tissue at mapped tokens agrees");

/* ---------------- sslmon: every stream metric of the self-distillation part is filled while its loss is on (docs/MONITOR.md) ----------------
   Four steps on the synthetic draws with w_sd = w_mgm = 1 and a metrics stream attached (stest_open); ssl_train_log and ssl_train_monitor
   after each. Every key they put that is not n/a must be in every record (no gap) and finite where a value exists; the losses, gradients,
   entropies and feature spreads must change between records (a constant 0 is how mgm1's monitor MGM read). Counters, flags, maxima and
   variances may be constant by design and are only checked for presence. */
#include "mstream.h"
#include <ftw.h>
#include <sys/stat.h>
#include <unistd.h>
static int rmcb2(const char *p, const struct stat *, int, struct FTW *) { return remove(p); }
static int test_sslmon(void)
{
    GPU_TEST_DEV(dev);
    char dir[128];
    snprintf(dir, sizeof dir, "/tmp/ultra_test_sslmon.%d", (int)getpid());
    mkdir(dir, 0777);
    cfg *c = cfg_parse("seed 5\nw_sd 1\nw_mgm 1\nw_tgt 0\nplaces 2\nrows 19\n");
    char *argv[] = {(char *)"ultra", (char *)"test", (char *)"sslmon"};
    mon *mo = mon_open(dir, c, 0, nullptr, dev, 3, argv);
    mon_def_train(mo, 3, 1, 0, dev);
    mon_schema(mo);
    net *m;
    ssl_train *t = stest_open(dev, (size_t)1 << 24, 1, 1, ssl_defaults().w_koleo, mo, &m);
    char p[256];
    snprintf(p, sizeof p, "%s/ssl.tsv", dir), t->log = fopen(p, "w");
    snprintf(p, sizeof p, "%s/ssl_manifest.tsv", dir), t->man = fopen(p, "w");
    snprintf(p, sizeof p, "%s/ssl_mon.tsv", dir), t->mon = fopen(p, "w");
    uint64_t z = 99;
    int r = 0;
    {   /* the drift set (mon.teacher_cos): a production run takes it from the loader (drift_open); here the synthetic draws' teacher views */
        uint64_t z0 = 7;
        ssld_sample dsm[2];
        for (int q = 0; q < 2; q++) synth(&dsm[q], q, &z0);
        for (int q = 0; q < 2; q++) for (int a = 0; a < dsm[q].ng; a++) drift_add(t, dsm[q].v[a].tch, dsm[q].v[a].n);
        for (int q = 0; q < 2; q++) ssld_free(&dsm[q]);
    }
    for (int s = 1; s <= 4 && !r; s++) {
        ssld_sample sm[2];
        for (int q = 0; q < 2; q++) synth(&sm[q], q + s, &z);
        ssl_stats st = {};
        gnet_grad_accum(t->g, GA_BEGIN);
        r = run(t, sm, 2, (uint64_t)s, 0, &st);
        mon_means(t, &st);   /* what ssl_train_step adds after run */
        gnet_grad_accum(t->g, GA_END);
        ssl_train_snap(t);
        gnet_apply(t->g);
        st.head_skips += ssl_train_after(t);
        ssl_train_log(t, s, &st, 1, 1.0);
        mon_row(mo, "step", s);
        ssl_train_monitor(t, s);
        for (int q = 0; q < 2; q++) ssld_free(&sm[q]);
    }
    mon_end(mo, 4, 0, "test");
    mon_close(mo);
    ssl_train_close(t);
    net_close(m);
    mrun *R = mrun_load(dir);
    int bad = r || !R, checked = 0;
    /* what ssl_train puts: the whole "mon" record, and these parts of the "step" record (the rest is train.c's) */
    static const char *const step_keys[] = {"loss.", "ssl.", "count.", "d3.", "loader.bad_draws", "loader.ssl_wait_share", "skip.heads"};
    /* must change from read to read */
    static const char *const vary[] = {"loss.dino", "loss.ibot", "loss.mgm", "mon.loss.dino", "mon.loss.ibot", "mon.loss.mgm", "grad.raw.", "mon.emb_std",
                                       "mon.koleo_nn", "mon.tent_", "d3.", "mon.r_backbone"};
    for (int i = 0; R && i < R->ns; i++) {
        const mseries *s = &R->s[i];
        if (s->na || !s->kind || !strcmp(s->key, "loss.tgt")) continue;
        int mine = !strcmp(s->kind, "mon");
        for (size_t k = 0; k < sizeof step_keys / sizeof *step_keys; k++) mine |= !strcmp(s->kind, "step") && !strncmp(s->key, step_keys[k], strlen(step_keys[k]));
        if (!mine) continue;
        int must = 0;
        for (size_t k = 0; k < sizeof vary / sizeof *vary; k++) must |= !strncmp(s->key, vary[k], strlen(vary[k]));
        int gaps = 0, nonfin = 0, same = 1;
        for (int k = 0; k < s->n; k++) gaps += s->st[k] == MS_GAP, nonfin += s->st[k] == MS_NONFINITE, same &= k == 0 || s->v[k] == s->v[0];
        /* a mon_def_first metric has no value in the first record after the start: 3 points */
        const int fail = s->n != (s->first ? 3 : 4) || gaps || nonfin || (must && same);
        checked++;
        if (fail) printf("  %s: %d points, %d gaps, %d non-finite, %s (first %g)\n", s->key, s->n, gaps, nonfin, same ? "constant" : "varies", s->n ? s->v[0] : NAN);
        bad |= fail;
    }
    printf("  %d stream metrics of the self-distillation part checked over 4 steps: %s\n", checked, bad ? "SOME EMPTY, NON-FINITE OR CONSTANT" : "every one filled, the moving ones moving");
    bad |= checked < 40;
    mrun_free(R);
    cfg_free(c);
    nftw(dir, rmcb2, 16, FTW_DEPTH | FTW_PHYS);
    return bad;
}
ULTRA_TEST(sslmon);

/* sslwsrc (CPU): the watch's per-source path end to end. A corpus of two scrolls (two synthetic volumes) opened by the loader, a
   stream in a run directory, the watch without a teacher or probe (kind src only; q and probe declared n/a). Losses of three
   places (draws of volumes 0, 1, 0) go through the trainer's mappings (src_global, src_dense, src_mgm) as run() calls them; the
   src record of metrics.jsonl must hold both sources, named scroll.scanid, with the hand-computed means and counts */
static int rmcb(const char *p, const struct stat *, int, struct FTW *) { return remove(p); }
static const char *const WSCROLL[2] = {"PHercTESTA", "PHercTESTB"}, *const WID[2] = {"20250101000000", "20250202000000"};
/* a corpus of two scrolls, one synthetic 9 um volume each, under d/a, opened by the loader (index d/ssl.index); run dir d/run */
static ssld_src *wcorpus(const char *d)
{
    enum { SZ = 160, SY = 192 };
    char roots[128], g[300], ix[160], run[160];
    snprintf(roots, sizeof roots, "%s/a", d), snprintf(ix, sizeof ix, "%s/ssl.index", d), snprintf(run, sizeof run, "%s/run", d);
    mkdir(d, 0700), mkdir(roots, 0700), mkdir(run, 0700);
    int bad = 0;
    uint8_t *vol = malloc((size_t)SZ * SY * SY);
    for (int k = 0; k < 2 && !bad; k++) {
        char q[300], p0[320];
        snprintf(q, sizeof q, "%s/%s", roots, WSCROLL[k]), mkdir(q, 0700);
        snprintf(q, sizeof q, "%s/%s/volumes", roots, WSCROLL[k]), mkdir(q, 0700);
        snprintf(g, sizeof g, "%s/%s/volumes/%s-9.000um-masked.zarr", roots, WSCROLL[k], WID[k]);
        zarr_group_create(g, 0, nullptr);
        snprintf(p0, sizeof p0, "%s/0", g);
        const int64_t sh[3] = {SZ, SY, SY};
        zarr *z = zarr_create(p0, 0, sh, (const int[3]){64, 64, 64}, 0, 9, nullptr);
        for (int zz = 0; zz < SZ; zz++)
            for (int y = 0; y < SY; y++)
                for (int x = 0; x < SY; x++) {
                    const double m = fmod(0.8 * zz + 0.5 * y + 0.33 * x + 7 * k, 24);
                    vol[((size_t)zz * SY + y) * SY + x] = (uint8_t)(m > 8 && m < 16 ? 140 : 56);
                }
        bad |= !z || zarr_write(z, (int64_t[3]){0, 0, 0}, sh, vol);
        if (z) zarr_close(z);
        bad |= zarr_pyramid(g, 6) != 0;
    }
    free(vol);
    ssld_opt o = {.roots = roots, .index = ix, .seed = 9, .std = {96, 64, 2, 32, 3, 0}, .lng = {128, 128, 2, 0, 0, 1}, .threads = 2, .held = ""};
    ssld_src *S = bad ? nullptr : ssld_open(&o);
    if (S && ssld_nvol(S) != 2) { ssld_close(S); S = nullptr; }
    return S;
}
static int test_sslwsrc(void)
{
    enum { P = 3 };
    char d[96], run[160];
    snprintf(d, sizeof d, "/tmp/ultra_sslwsrc_%d", (int)getpid());
    snprintf(run, sizeof run, "%s/run", d);
    static const char *const *scroll = WSCROLL, *const *id = WID;
    ssld_src *S = wcorpus(d);
    int bad = !S;
    cfg *c = cfg_parse("seed 1\nw_sd 0\nw_mgm 1\nw_tgt 0\n");
    mon *m = S && c ? mon_open(run, c, 0, nullptr, -1, 0, nullptr) : nullptr;
    sslw *w = m ? sslw_open(100, 4, nullptr, nullptr, 0, nullptr, nullptr, S, m, 0) : nullptr;
    bad |= !w;
    /* the volumes' order in the loader decides which index is which scroll */
    int va = -1;
    for (int v = 0; S && v < 2; v++) if (strstr(ssld_vol(S, v, nullptr, nullptr, nullptr, nullptr, nullptr), scroll[0])) va = v;
    bad |= va < 0;
    double want[2][SSLW_NK][2] = {};   /* [source A / B][kind][sum, count] */
    if (w && va >= 0) {
        ssld_sample sm[P] = {};
        const int src[P] = {0, 1, 0};   /* place -> A / B */
        for (int p = 0; p < P; p++) sm[p].vol = src[p] ? 1 - va : va;
        /* global tokens: places 0, 1, 2, 1, 0; KoLeo on the first three */
        const ssl_tok tok[5] = {{.place = 0, .koleo = 1}, {.place = 1, .koleo = 1}, {.place = 2, .koleo = 1}, {.place = 1}, {.place = 0}};
        const double tl[10] = {1.0, -0.5, 2.0, -0.25, 3.0, -0.75, 4.0, 0, 5.0, 0};
        src_global(w, sm, tok, 5, tl, 5);
        for (int i = 0; i < 5; i++) {
            want[src[tok[i].place]][SSLW_DINO][0] += tl[2 * i], want[src[tok[i].place]][SSLW_DINO][1]++;
            if (tok[i].koleo) want[src[tok[i].place]][SSLW_KOLEO][0] += tl[2 * i + 1], want[src[tok[i].place]][SSLW_KOLEO][1]++;
        }
        /* dense rows: place 0 views 0, 1: rows 0-1, 2-4; place 1: none, 5-6; place 2: 7, 8-9; tokens in scrambled row order */
        const int rbeg[2 * P + 1] = {0, 2, 5, 5, 7, 8, 10};
        const int32_t row[10] = {9, 0, 5, 3, 7, 1, 8, 6, 2, 4};
        double dl[10];
        for (int i = 0; i < 10; i++) {
            dl[i] = 0.1 * (i + 1);
            int v = 0;
            while (v < 2 * P - 1 && row[i] >= rbeg[v + 1]) v++;
            want[src[v / 2]][SSLW_IBOT][0] += dl[i], want[src[v / 2]][SSLW_IBOT][1]++;
        }
        src_dense(w, sm, P, rbeg, row, dl, 10);
        /* MGM: crop ids 1..3 = places 0..2, id 0 (separators) ignored */
        double sum[SSL_MAXID] = {}, cnt[SSL_MAXID] = {};
        sum[0] = 99, cnt[0] = 9, sum[1] = 6, cnt[1] = 3, sum[2] = 10, cnt[2] = 4, sum[3] = 2, cnt[3] = 1;
        src_mgm(w, sm, P, sum, cnt);
        for (int p = 0; p < P; p++) want[src[p]][SSLW_MGM][0] += sum[p + 1], want[src[p]][SSLW_MGM][1] += cnt[p + 1];
        sslw_monitor(w, 100);
        sslw_monitor(w, 200);   /* an interval without losses: no src record */
    }
    sslw_close(w);
    mon_close(m);
    /* the stream: one src record at step 100 */
    char mp[200];
    snprintf(mp, sizeof mp, "%s/metrics.jsonl", run);
    FILE *f = fopen(mp, "r");
    char *line = nullptr;
    size_t cap = 0;
    int nsrc = 0, matched = 0;
    static const char *const F[SSLW_NK] = {"dino", "koleo", "ibot", "mgm"}, *const FN[SSLW_NK] = {"n_dino", "n_koleo", "n_ibot", "n_mgm"};
    char nm[2][64];
    snprintf(nm[0], sizeof nm[0], "pherctesta.%s", id[0]), snprintf(nm[1], sizeof nm[1], "pherctestb.%s", id[1]);
    while (f && getline(&line, &cap, f) > 0) {
        if (!strstr(line, "\"kind\":\"src\"")) continue;
        nsrc++;
        json *j = json_parse(line, strlen(line));
        const json *names = j ? json_get(j, "names") : nullptr;
        if (!names || names->n != 2) { bad = 1; json_free(j); continue; }
        for (size_t i = 0; i < names->n; i++) {
            const char *n = json_str(json_at(names, i), "");
            const int s = !strcmp(n, nm[0]) ? 0 : !strcmp(n, nm[1]) ? 1 : -1;
            if (s < 0) { printf("  unexpected source name %s\n", n); bad = 1; continue; }
            for (int k = 0; k < SSLW_NK; k++) {
                const double mean = json_num(json_at(json_get(j, F[k]), i), NAN), num = json_num(json_at(json_get(j, FN[k]), i), NAN);
                const double wm = want[s][k][1] > 0 ? want[s][k][0] / want[s][k][1] : 0;
                const int ok = fp_le(fabs(mean - wm), 1e-6 * (1 + fabs(wm))) && num == want[s][k][1];
                if (!ok) printf("  %s %s: mean %.7g count %.0f, want %.7g count %.0f\n", n, F[k], mean, num, wm, want[s][k][1]);
                bad |= !ok;
                matched += ok;
            }
        }
        json_free(j);
    }
    free(line);
    if (f) fclose(f);
    printf("  %d src record(s); %d of %d per-source means and counts as computed by hand (2 scrolls, 3 places, DINO / KoLeo / iBOT / MGM)\n", nsrc, matched, 2 * SSLW_NK);
    bad |= nsrc != 1 || matched != 2 * SSLW_NK;
    if (S) ssld_close(S);
    cfg_free(c);
    nftw(d, rmcb, 8, FTW_DEPTH | FTW_PHYS);
    return bad;
}
ULTRA_TEST(sslwsrc);
/* gbstep: what the heads' derived step costs the trainer each step: the device copy of the conv weights before net_apply and the
   per-conv reduction after it (ssl_train_snap, backbone_r), timed over 20 repetitions on the full net, against a plain training step
   of 224^3 on the same card */
static int test_gbstep(void)
{
    GPU_TEST_DEV(dev);
    net *m = net_open_k(dev, 5, REF_ROW_SURF);
    ssl_train *t = calloc(1, sizeof *t);
    t->g = net_gnet(m);
    relbufs(t);
    enum { R = 20 };
    GPU_CK(cudaDeviceSynchronize());
    double t0 = now(), r = 0;
    for (int i = 0; i < R; i++) {
        GPU_CK(cudaMemcpyAsync(t->dP0, t->g->dP, t->g->r->nw * 4, cudaMemcpyDeviceToDevice, 0));
        r += backbone_r(t);
    }
    GPU_CK(cudaDeviceSynchronize());
    const double per = (now() - t0) / R;
    const int n[3] = {224, 224, 224};
    const size_t V = (size_t)n[0] * n[1] * n[2];
    uint8_t *ct = malloc(V), *set = malloc(V), *wt = malloc(V);
    for (size_t v = 0; v < V; v++) ct[v] = (uint8_t)(1 + v * 2654435761u % 250), set[v] = (uint8_t)(1 + v % 7), wt[v] = (uint8_t)(v % 5 * 60);
    net_grad(m, ct, set, wt, n, 0);
    net_apply(m);
    GPU_CK(cudaDeviceSynchronize());
    t0 = now();
    for (int i = 0; i < 3; i++) { net_grad(m, ct, set, wt, n, (uint64_t)i + 1); net_apply(m); }
    GPU_CK(cudaDeviceSynchronize());
    const double step = (now() - t0) / 3;
    printf("  derived head step's cost: %.2f ms a step (copy of %.0f MB of conv weights + 44 reductions; r of identical copies %.1e) against "
           "a 224^3 training step of %.0f ms: %.2f %%\n", per * 1e3, t->g->r->nw * 4e-6, r / R, step * 1e3, 100 * per / step);
    GPU_CK(cudaFree(t->dP0)), GPU_CK(cudaFree(t->dacc));
    free(t), free(ct), free(set), free(wt);
    net_close(m);
    return !(r == 0) || !(per < 0.05 * step);
}
ULTRA_TEST(gbstep);

/* sslempty [--draws N] [--corpus_root DIR] [--index FILE] [--exclude LIST]: views whose every 32^3 cell is CT 0 (the net skips them all:
   a global token pooled over no cell), counted per kind over N draws; also views with fewer than a quarter of their cells live */
static int cmd_sslempty(int argc, char **argv)
{
    int nd = 50;
    const char *cr = nullptr, *ix = nullptr, *ex = nullptr;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--draws")) nd = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--corpus_root")) cr = argv[i + 1];
        else if (!strcmp(argv[i], "--index")) ix = argv[i + 1];
        else if (!strcmp(argv[i], "--exclude")) ex = argv[i + 1];
    }
    ssld_opt o = {.roots = "/vesuvius/ufsm/v2/ct,/vesuvius/nas/volcomp", .corpus_root = cr, .index = ix, .exclude = ex, .norm_dir = "/vesuvius/ultra/norm", .seed = 1};
    ssld_src *S = ssld_open(&o);
    if (!S) return 1;
    long views[2] = {0}, empty[2] = {0}, sparse[2] = {0}, tch_empty[2] = {0};
    for (int d = 0; d < nd; d++) {
        ssld_sample s;
        if (ssld_draw(S, (uint64_t)1300 + d, &s)) { ssld_free(&s); continue; }
        for (int a = 0; a < s.nv; a++) {
            const ssld_view *v = &s.v[a];
            const int n = v->n, T = n / 32, g = a < s.ng ? 0 : 1;
            for (int pass = 0; pass < 2; pass++) {
                const uint8_t *x = pass ? v->tch : v->ct;
                if (!x) continue;
                int live = 0;
                for (int cz = 0; cz < T; cz++) for (int cy = 0; cy < T; cy++) for (int cx = 0; cx < T; cx++) {
                    int any = 0;
                    for (int z = 0; z < 32 && !any; z++) for (int y = 0; y < 32 && !any; y++) for (int xx = 0; xx < 32 && !any; xx++)
                        any = x[((size_t)(cz * 32 + z) * n + cy * 32 + y) * n + cx * 32 + xx] != 0;
                    live += any;
                }
                if (pass) { tch_empty[g] += !live; continue; }
                views[g]++, empty[g] += !live, sparse[g] += live * 4 < T * T * T;
            }
        }
        ssld_free(&s);
    }
    printf("globals: %ld views, %ld with no live 32^3 cell (teacher view: %ld), %ld with under a quarter live\n", views[0], empty[0], tch_empty[0], sparse[0]);
    printf("locals:  %ld views, %ld with no live 32^3 cell, %ld with under a quarter live\n", views[1], empty[1], sparse[1]);
    ssld_close(S);
    return 0;
}
ULTRA_CMD(sslempty, cmd_sslempty, "sslempty [--draws N] [--corpus_root DIR] [--index FILE] [--exclude LIST]: views the net skips entirely, per kind");

/* sslbalstep: with bal_step, a slot's two calls of a step (a global arena and a local arena of different raw RMS, as DINO's) share one
   scale, and their combined RMS after scaling is 1 once the EMA has the steps (within the jitter); the per-call balancer gives each
   call RMS 1 alone, so their combination is not the slot's intended scale */
static int test_sslbalstep(void)
{
    ssl_cfg sc = ssl_defaults();
    sc.hid = 64, sc.kg = 64, sc.kd = 64, sc.dq = 0, sc.max_slot = 4, sc.max_tok = 8, sc.max_row = 64, sc.bal_step = 1;
    ssl *s = ssl_open(&sc, -1, 3);
    double worst = 0, last = 0, all_ss = 0, all_n = 0;
    uint64_t z = 5;
    for (int t = 0; t < 400; t++) {
        ssl_begin(s, (uint64_t)t, 1, 1);
        z = z * 6364136223846793005ull + 1442695040888963407ull;
        const double j = 1 + 0.2 * (((z >> 11) * 0x1p-53) - 0.5);
        const double r1 = 3e-4 * j, r2 = 4e-5 / j, n1 = 1127 * 192, n2 = 1035 * 192;   /* a global arena's and a local arena's taps */
        const double f1 = ssl_balance(s, SSL_GLOBAL, r1 * r1 * n1, (size_t)n1), f2 = ssl_balance(s, SSL_GLOBAL, r2 * r2 * n2, (size_t)n2);
        const double comb = sqrt((f1 * f1 * r1 * r1 * n1 + f2 * f2 * r2 * r2 * n2) / (n1 + n2));
        all_ss += f1 * f1 * r1 * r1 * n1 + f2 * f2 * r2 * r2 * n2, all_n += n1 + n2;
        if (t >= 100) worst = fmax(worst, fabs(comb - 1));
        last = comb;
        if (t == 399) {   /* the monitor's rms_after: the combined RMS after the scale over every step folded since the last read */
            ssl_begin(s, 400, 1, 1);
            ssl_mon m = {};
            ssl_monitor(s, &m);
            const double want = sqrt(all_ss / all_n);
            printf("  monitor rms_after (global) %.4f against the computed %.4f over the 400 steps\n", m.rms_after[SSL_GLOBAL], want);
            if (!(fabs(m.rms_after[SSL_GLOBAL] - want) < 1e-6 * want)) worst = 1;
        }
    }
    printf("  two calls a step (raw RMS 3e-4 and 4e-5, +-10 %% jitter): combined RMS after the shared scale %.4f, worst |rms - 1| after 100 steps %.3f\n", last, worst);
    ssl_close(s);
    return !(worst < 0.15);
}
ULTRA_TEST(sslbalstep);

/* gsslwq (GPU): the watch's q record on the device, the staleness keys in particular. The two-scroll corpus, a random-init net with its
   teacher (= the student) and small heads; sslw_open takes the reference read. At step 100 nothing has moved: q.stale_cos is 1 (the same
   forwards), stale_steps 100. Then the heads' teacher is moved (each value scaled by 1 + 0.5 u, u in [-1, 1]): at step 200 the cosine
   must fall below 1 by many SE; the ranks are finite and within their caps */
static int test_gsslwq(void)
{
    GPU_TEST_DEV(dev);
    char d[96], run[160];
    snprintf(d, sizeof d, "/tmp/ultra_gsslwq_%d", (int)getpid());
    snprintf(run, sizeof run, "%s/run", d);
    ssld_src *S = wcorpus(d);
    int bad = !S;
    cfg *c = cfg_parse("seed 5\nw_sd 1\nw_mgm 0\nw_tgt 0\n");
    net *nt = S ? net_open_k(dev, 5, REF_K) : nullptr;
    gnet *g = nt ? net_gnet(nt) : nullptr;
    ssl *s = nullptr;
    if (g) {
        gteacher_update(g, 0.f);
        ssl_cfg sc = ssl_defaults();
        sc.hid = 256, sc.kg = 256, sc.kd = 512, sc.dq = 0;
        s = ssl_open(&sc, dev, 5);
    }
    mon *m = s && c ? mon_open(run, c, 0, nullptr, dev, 0, nullptr) : nullptr;
    sslw *w = m ? sslw_open(100, 8, nullptr, nullptr, 1, g, s, S, m, 0) : nullptr;
    bad |= !w;
    if (w) {
        sslw_monitor(w, 100);
        const size_t np = ssl_np(s);
        float *t = ssl_teacher(s);
        uint64_t z = 7;
        for (size_t i = 0; i < np; i++) { z = z * 6364136223846793005ull + 1442695040888963407ull; t[i] *= (float)(1 + 0.5 * ((double)(z >> 11) / 4503599627370496.0 - 1)); }
        ssl_sync(s);
        sslw_monitor(w, 200);
    }
    sslw_close(w);
    mon_close(m);
    char mp[200];
    snprintf(mp, sizeof mp, "%s/metrics.jsonl", run);
    FILE *f = fopen(mp, "r");
    char *line = nullptr;
    size_t cap = 0;
    double cs[2] = {NAN, NAN}, se[2] = {NAN, NAN}, st[2] = {NAN, NAN}, rg[2] = {NAN, NAN}, rgm[2] = {NAN, NAN}, rb[2] = {NAN, NAN};
    int nq = 0, na = 0;
    double ax[2] = {NAN, NAN}, ad[2] = {NAN, NAN}, ab[2] = {NAN, NAN};
    while (f && getline(&line, &cap, f) > 0) {
        if (strstr(line, "\"kind\":\"act\",\"step\"")) {   /* the act record: an untrained net (seed 5) against the seed-1 reference */
            json *j = json_parse(line, strlen(line));
            if (j && na < 2) ax[na] = json_num(json_get(j, "act.rms_x_max"), NAN), ad[na] = json_num(json_get(j, "act.d0a_pos"), NAN), ab[na] = json_num(json_get(j, "act.erank_bb_x"), NAN);
            json_free(j);
            na++;
            continue;
        }
        if (!strstr(line, "\"kind\":\"q\",\"step\"")) continue;
        json *j = json_parse(line, strlen(line));
        if (j && nq < 2) {
            cs[nq] = json_num(json_get(j, "q.stale_cos"), NAN), se[nq] = json_num(json_get(j, "q.stale_cos_se"), NAN), st[nq] = json_num(json_get(j, "q.stale_steps"), NAN);
            rg[nq] = json_num(json_get(j, "q.erank_global"), NAN), rgm[nq] = json_num(json_get(j, "q.erank_global_max"), NAN), rb[nq] = json_num(json_get(j, "q.erank_bb"), NAN);
        }
        json_free(j);
        nq++;
    }
    free(line);
    if (f) fclose(f);
    printf("  %d q records; unchanged teacher: stale_cos %.7f +- %.2e over %.0f steps; moved heads: %.5f +- %.5f over %.0f steps; erank_global %.2f / %.2f of %.0f, erank_bb %.2f\n",
           nq, cs[0], se[0], st[0], cs[1], se[1], st[1], rg[0], rg[1], rgm[0], rb[0]);
    printf("  %d act records: untrained student vs the reference init: rms ratio max %.3f, d0a active %.3f, bottleneck rank ratio %.3f\n", na, ax[0], ad[0], ab[0]);
    bad |= na != 2 || !(ax[0] > 0.8 && ax[0] < 2.0) || !(ad[0] > 0.2 && ad[0] < 0.8) || !(ab[0] > 0.6 && ab[0] < 1.6);
    bad |= nq != 2 || !fp_le(fabs(cs[0] - 1), 1e-5) || st[0] != 100 || st[1] != 100;
    bad |= !(cs[1] < 1 - 5 * se[1]) || !(se[1] > 0) || !(rg[0] >= 1 && rg[0] <= rgm[0]) || !(rb[0] >= 1);
    if (S) ssld_close(S);
    ssl_close(s);
    net_close(nt);
    cfg_free(c);
    nftw(d, rmcb, 8, FTW_DEPTH | FTW_PHYS);
    return bad;
}
ULTRA_TEST(gsslwq);
/* sslbalmode: heads saved with a per-call balancer and loaded into a per-step one (or back) start the balancer's EMA afresh; the same
   mode carries it */
static int test_sslbalmode(void)
{
    int bad = 0;
    for (int to = 0; to < 2; to++) {
        ssl_cfg a = ssl_defaults();
        a.hid = 64, a.kg = 64, a.kd = 64, a.dq = 0, a.max_slot = 4, a.max_tok = 8, a.max_row = 64, a.bal_step = 0;
        ssl *s = ssl_open(&a, -1, 3);
        for (int t = 0; t < 5; t++) ssl_balance(s, SSL_GLOBAL, 1e-6 * 1000, 1000);
        ckpt *k = ckpt_new();
        ssl_save(s, k);
        ssl_cfg b = a;
        b.bal_step = to;
        ssl *u = ssl_open(&b, -1, 3);
        ssl_load(u, k);
        const long bt = u->bt[SSL_GLOBAL];
        printf("  saved per call, loaded %s: the global slot's EMA count %ld (%s)\n", to ? "per step" : "per call", bt, to ? "want 0" : "want 5");
        bad |= to ? bt != 0 : bt != 5;
        ssl_close(s), ssl_close(u), ckpt_free(k);
    }
    return bad;
}
ULTRA_TEST(sslbalmode);

/* rev-ssl 7: a global crop's DINO box leaves out the cells within the scoring edge of every face (dino_edge 1, the default), a 224 crop at
   (64, 32, 0) pools the inner 5^3 of its 7^3 cells; with dino_edge 0 every cell; a crop of 2 cells, which would keep none, every cell */
static int test_ssldinoedge(void)
{
    ssl_train t = {};
    t.c.dino_edge = 1;
    crop a = {.c = {.n = {224, 224, 224}, .o = {64, 32, 0}}}, b = {.c = {.n = {64, 64, 64}, .o = {0, 0, 0}}};
    int x[6], y[6], z[6];
    gbox(&t, &a, x), gbox(&t, &b, z);
    t.c.dino_edge = 0;
    gbox(&t, &a, y);
    printf("  224 crop at (64, 32, 0): DINO box %d %d %d + %d %d %d (dino_edge 1), %d %d %d + %d %d %d (0); a 64 crop: %d %d %d + %d %d %d\n", x[0], x[1], x[2], x[3],
           x[4], x[5], y[0], y[1], y[2], y[3], y[4], y[5], z[0], z[1], z[2], z[3], z[4], z[5]);
    const int want[3][6] = {{3, 2, 1, 5, 5, 5}, {2, 1, 0, 7, 7, 7}, {0, 0, 0, 2, 2, 2}};
    return memcmp(x, want[0], sizeof x) || memcmp(y, want[1], sizeof y) || memcmp(z, want[2], sizeof z);
}
ULTRA_TEST(ssldinoedge);

/* gpuhold --gpu G --gb X --sec S: hold X GB of device memory for S seconds (a stand-in for another job on the card, to test the
   trainer's budget and auto recompute against less free memory) */
static int cmd_gpuhold(int argc, char **argv)
{
    int dev = 0, sec = 600;
    double gb = 4;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--gpu")) dev = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--gb")) gb = atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--sec")) sec = atoi(argv[i + 1]);
    }
    GPU_CK(cudaSetDevice(dev));
    void *p = dnew((size_t)(gb * 1e9));
    GPU_CK(cudaMemset(p, 1, (size_t)(gb * 1e9)));
    GPU_CK(cudaDeviceSynchronize());
    fprintf(stderr, "gpuhold: %.1f GB on GPU %d for %d s\n", gb, dev, sec);
    sleep((unsigned)sec);
    GPU_CK(cudaFree(p));
    return 0;
}
ULTRA_CMD(gpuhold, cmd_gpuhold, "gpuhold --gpu G --gb X --sec S: hold device memory (tests of the trainer's budget)");

/* ckstat --ckpt CKPT [--ckpt2 CKPT2]: per conv of a checkpoint's net ("p"): the gains' mean and max, the biases' RMS, and the residual
   scales s[8]; with a second checkpoint side by side (e.g. a fine-tune's init against a random init) */
static int cmd_ckstat(int argc, char **argv)
{
    const char *p[2] = {nullptr, nullptr};
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--ckpt")) p[0] = argv[i + 1];
        else if (!strcmp(argv[i], "--ckpt2")) p[1] = argv[i + 1];
    }
    if (!p[0]) { fprintf(stderr, "ckstat --ckpt CKPT [--ckpt2 CKPT2]\n"); return 2; }
    ref *r[2] = {nullptr, nullptr};
    const float *P[2] = {nullptr, nullptr};
    ckpt *k[2] = {nullptr, nullptr};
    for (int j = 0; j < 2 && p[j]; j++) {
        k[j] = ckpt_read(p[j]);
        const ckpt_t *Kt = k[j] ? ckpt_get(k[j], "K") : nullptr, *t = k[j] ? ckpt_get(k[j], "p") : nullptr;
        if (!t) { fprintf(stderr, "ckstat: %s has no p\n", p[j]); return 1; }
        r[j] = ref_open_k(REF_F32, 1, 1, Kt && Kt->n == 1 ? (int)Kt->d[0] : REF_K);
        if (t->n != r[j]->np) { fprintf(stderr, "ckstat: %s: p has %zu values, K %d gives %zu\n", p[j], t->n, r[j]->K, r[j]->np); return 1; }
        P[j] = t->d;
    }
    printf("%-5s", "conv");
    for (int j = 0; j < 2 && p[j]; j++) printf(" | %9s %9s %9s", "g_mean", "g_max", "b_rms");
    printf("\n");
    for (int i = 0; i < REF_NCONV; i++) {
        printf("%-5d", i);
        for (int j = 0; j < 2 && p[j]; j++) {
            const refcv *c = &r[j]->cv[i];
            const int n = i == REF_HEAD ? r[j]->K : c->co;
            double gm = 0, gx = 0, b2 = 0;
            for (int o = 0; o < n; o++) { const double g = P[j][c->g + o], b = P[j][c->b + o]; gm += fabs(g) / n, gx = fmax(gx, fabs(g)), b2 += b * b / n; }
            printf(" | %9.4g %9.4g %9.4g", gm, gx, sqrt(b2));
        }
        printf("\n");
    }
    for (int j = 0; j < 2 && p[j]; j++) {
        printf("s[8] of %s:", p[j]);
        for (int q = 0; q < 8; q++) printf(" %.4g", P[j][r[j]->soff + q]);
        printf("\n");
    }
    for (int j = 0; j < 2; j++) { if (r[j]) ref_close(r[j]); ckpt_free(k[j]); }
    return 0;
}
ULTRA_CMD(ckstat, cmd_ckstat, "ckstat --ckpt CKPT [--ckpt2 CKPT2]: per-conv gains, bias RMS and residual scales of checkpoints' nets");

/* ckmix --ckpt CKPT --fresh LO-HI --seed S --out OUT: CKPT with convs LO..HI (weights, biases, gains; 43 = the head) in "p" and "ema"
   replaced by a random initialisation of seed S (that of `ultra train` with seed S and the checkpoint's head rows); everything else
   (tensors, header, teacher) as it was. For fine-tune tests that keep part of a pretrained net (e.g. --fresh 28-43: encoder and
   bottleneck kept, decoder and head new) */
static int cmd_ckmix(int argc, char **argv)
{
    const char *in = nullptr, *out = nullptr;
    int lo = -1, hi = -1;
    uint64_t seed = 1;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--ckpt")) in = argv[i + 1];
        else if (!strcmp(argv[i], "--out")) out = argv[i + 1];
        else if (!strcmp(argv[i], "--seed")) seed = strtoull(argv[i + 1], nullptr, 10);
        else if (!strcmp(argv[i], "--fresh") && sscanf(argv[i + 1], "%d-%d", &lo, &hi) != 2) lo = -1;
    }
    if (!in || !out || lo < 0 || hi < lo || hi >= REF_NCONV) { fprintf(stderr, "ckmix --ckpt CKPT --fresh LO-HI (convs 0..43) --seed S --out OUT\n"); return 2; }
    ckpt *k = ckpt_read(in);
    if (!k) { fprintf(stderr, "ckmix: cannot read %s\n", in); return 1; }
    const ckpt_t *Kt = ckpt_get(k, "K");
    ref *r = ref_open_k(REF_FP4, seed, 1, Kt && Kt->n == 1 ? (int)Kt->d[0] : REF_K);   /* net_open_k's initialisation */
    size_t moved = 0;
    for (int j = 0; j < 2; j++) {
        const ckpt_t *t = ckpt_get(k, j ? "ema" : "p");
        if (j && !t) break;   /* a weights-only checkpoint (ckslim): "p" alone */
        if (!t || t->n != r->np) { fprintf(stderr, "ckmix: %s: %s missing or not %zu values\n", in, j ? "ema" : "p", r->np); ref_close(r); ckpt_free(k); return 1; }
        for (int i = lo; i <= hi; i++) {
            const refcv *c = &r->cv[i];
            const size_t nw = (size_t)c->co * 27 * c->ci;
            memcpy(t->d + c->w, r->p + c->w, nw * 4);
            memcpy(t->d + c->b, r->p + c->b, (size_t)c->rows * 4);
            memcpy(t->d + c->g, r->p + c->g, (size_t)c->rows * 4);
            moved += j ? 0 : nw + 2 * (size_t)c->rows;
        }
    }
    const int bad = ckpt_write(k, out);
    printf("ckmix: %s convs %d-%d (%zu parameters) from seed %llu's initialisation -> %s%s\n", in, lo, hi, moved, (unsigned long long)seed, out, bad ? ": WRITE FAILED" : "");
    ref_close(r);
    ckpt_free(k);
    return bad ? 1 : 0;
}
ULTRA_CMD(ckmix, cmd_ckmix, "ckmix --ckpt CKPT --fresh LO-HI --seed S --out OUT: a checkpoint with convs LO..HI re-initialised (fine-tune tests)");

/* ckslim --ckpt CKPT --out OUT: the checkpoint's header and its net's weights alone ("p", "seed", "net", "K", "spec"): what `init`
   reads (net_load then starts the EMA as the weights and loads no optimiser state). About a fifth of a self-distillation checkpoint
   (no EMA, optimiser, teacher or heads): for uploads */
static int cmd_ckslim(int argc, char **argv)
{
    const char *in = nullptr, *out = nullptr;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--ckpt")) in = argv[i + 1];
        else if (!strcmp(argv[i], "--out")) out = argv[i + 1];
    }
    if (!in || !out) { fprintf(stderr, "ckslim --ckpt CKPT --out OUT\n"); return 2; }
    ckpt *k = ckpt_read(in);
    if (!k) { fprintf(stderr, "ckslim: cannot read %s\n", in); return 1; }
    ckpt *o = ckpt_new();
    free(o->header);
    o->header = strdup(k->header);
    static const char *keep[] = {"p", "seed", "net", "K", "spec"};
    for (int j = 0; j < (int)(sizeof keep / sizeof *keep); j++) {
        const ckpt_t *t = ckpt_get(k, keep[j]);
        if (t) ckpt_add(o, t->name, t->dim, t->nd, t->d);
        else if (j < 3) { fprintf(stderr, "ckslim: %s has no %s\n", in, keep[j]); ckpt_free(o), ckpt_free(k); return 1; }
    }
    const int bad = ckpt_write(o, out);
    printf("ckslim: %s -> %s (%d of %d tensors)%s\n", in, out, o->nt, k->nt, bad ? ": WRITE FAILED" : "");
    ckpt_free(o), ckpt_free(k);
    return bad ? 1 : 0;
}
ULTRA_CMD(ckslim, cmd_ckslim, "ckslim --ckpt CKPT --out OUT: a weights-only copy of a checkpoint (what `init` reads)");

/* sslanclev (CPU): the levels cfg anchor_levels anchors, and the refusals: w_sd alone keeps 5, 4, 3; mgm_d1 (with or without w_sd)
   keeps 5 .. 1; MGM alone on the head's grey rows (no mgm_d1) and bit 0 are refused */
static int test_sslanclev(void)
{
    static const struct { int sd, mgm, d1, lev, want, lo; } C[] = {
        {1, 0, 0, 62, 0x38, 3}, {1, 1, 1, 62, 62, 1}, {0, 1, 1, 62, 62, 1}, {0, 1, 1, 0x24, 0x24, 1}, {0, 1, 0, 62, -1, 1}, {1, 0, 0, 63, -1, 3}, {0, 1, 1, 0, 0, 1}};
    int bad = 0;
    for (size_t i = 0; i < sizeof C / sizeof *C; i++) {
        cfg c = {0};
        c.w_sd = C[i].sd, c.w_mgm = C[i].mgm, c.mgm_d1 = C[i].d1, c.anchor_levels = C[i].lev;
        int lo;
        const int got = anchor_levels_of(&c, &lo);
        if (got != C[i].want || lo != C[i].lo) printf("  case %zu: w_sd %d w_mgm %d mgm_d1 %d anchor_levels %#x: levels %d (want %d), stop d_%d (want %d)\n", i, C[i].sd, C[i].mgm, C[i].d1, C[i].lev, got, C[i].want, lo, C[i].lo), bad = 1;
    }
    printf("  %zu cases\n", sizeof C / sizeof *C);
    return bad;
}
ULTRA_TEST(sslanclev);

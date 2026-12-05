/* The net_* interface (NETSPEC 7). gpu < 0: the CPU reference (ref.h) in FP4 mode; gpu >= 0: the GPU net (switch point in net_open).
   Optimiser: opt.h kind 2 (adaptive Muon, NETSPEC 6) over ref.h's segments unless net_opt sets another; EMA weights for inference.
   On the GPU the masters, the EMA, the gradient and the optimiser are the device's (net_gpu.h gnet_opt, gopt.h): r->p and ema here
   are then only the copies of the last net_save / net_load, and there is no host optimiser.
   Checkpoint tensors: "p" and "ema" [np] (ref.h's layout), "opt" (opt_state bytes), "seed" (the u64's 8 bytes), "K" (head rows), and on the GPU
   "teacher" [np] once a self-distillation teacher exists (gteacher_update; restored by net_load when present and K matches). */
#include "ultra.h"
#include "ref.h"
#include "opt.h"
#include "net_gpu.h"
#include "gopt.h"
#include "intro.h"
#include "gpu.h"
#include <cuda_runtime_api.h>
#include "fp.h"
#include <stdint.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct net { ref *r; opt *o; float *ema, *g; uint64_t seed; gnet *gn; double *acc; float *dtap; size_t ntap; int map; };   /* gn: the GPU net (gpu >= 0), on r's parameters; dtap: net_feat's device buffer of ntap bytes */

net *net_open(int gpu, uint64_t seed) { return net_open_k(gpu, seed, REF_K); }
net *net_open_k(int gpu, uint64_t seed, int K)
{
    net *n = calloc(1, sizeof *n);
    n->seed = seed;
    n->r = ref_open_k(REF_FP4, seed, 0, K);
    opt_seg seg[REF_NCONV + 1];
    n->ema = malloc(n->r->np * 4);
    n->g = malloc(n->r->np * 4);
    memcpy(n->ema, n->r->p, n->r->np * 4);
    if (gpu >= 0) {   /* ---- GPU net switch point ---- */
        n->gn = gnet_open(n->r, gpu);
        gnet_opt(n->gn, 2, n->r->p, n->ema);
    } else n->o = opt_open(2, seg, ref_segs(n->r, seg), n->r->np, seed);
    return n;
}
gnet *net_gnet(net *n) { return n->gn; }
int net_spec(const net *n) { return n->r->spec; }
void net_set_spec(net *n, int s) { n->r->spec = s; if (n->gn) gnet_stale(n->gn); }
void net_opt(net *n, int kind)
{
    if (n->gn) { gnet_opt(n->gn, kind, n->r->p, n->ema); gopt_map(n->gn->go, n->map); return; }
    opt_seg seg[REF_NCONV + 1];
    opt_close(n->o);
    n->o = opt_open(kind, seg, ref_segs(n->r, seg), n->r->np, n->seed);
    opt_map(n->o, n->map);
}
void net_opt_map(net *n, int map)
{
    n->map = map;
    if (n->gn) { if (n->gn->go) gopt_map(n->gn->go, map); }
    else opt_map(n->o, map);
}
void net_close(net *n)
{
    if (!n) return;
    if (n->dtap) cudaFree(n->dtap);
    gnet_close(n->gn);
    ref_close(n->r); opt_close(n->o); free(n->ema); free(n->g); free(n->acc); free(n);
}
static void put(ckpt *c, const char *name, const void *d, size_t bytes)
{
    float *f = calloc((bytes + 3) / 4, 4);
    memcpy(f, d, bytes);
    ckpt_add(c, name, (int[]){(int)((bytes + 3) / 4)}, 1, f);
    free(f);
}
static void get(const ckpt *c, const char *name, void *d, size_t bytes)
{
    const ckpt_t *t = ckpt_get(c, name);
    if (!t || t->n != (bytes + 3) / 4) { fprintf(stderr, "net: checkpoint tensor %s missing or of another size\n", name); exit(1); }
    memcpy(d, t->d, bytes);
}
void net_save(const net *n, ckpt *c)
{
    const size_t ns = n->gn ? gopt_state(n->gn->go, nullptr) : opt_state(n->o, nullptr);
    void *s = malloc(ns);
    if (n->gn) {
        gnet_down(n->gn, n->r->p, n->ema);
        gopt_state(n->gn->go, s);
    } else opt_state(n->o, s);
    put(c, "p", n->r->p, n->r->np * 4);
    put(c, "ema", n->ema, n->r->np * 4);
    put(c, "opt", s, ns);
    put(c, "seed", &n->seed, 8);
    const float ver = NET_VERSION, K = (float)n->r->K;
    put(c, "net", &ver, 4);
    put(c, "K", &K, 4);
    const float sv = (float)n->r->spec;
    put(c, "spec", &sv, 4);
    if (n->gn && n->gn->dT) {   /* the self-distillation teacher (net_gpu.h), once it exists */
        float *t = malloc(n->r->np * 4);
        gteacher_down(n->gn, t);
        put(c, "teacher", t, n->r->np * 4);
        free(t);
    }
    free(s);
}
void net_load(net *n, const ckpt *c)
{
    const ckpt_t *v = ckpt_get(c, "net");
    if (!v || v->n != 1 || v->d[0] != (float)NET_VERSION) {
        fprintf(stderr, "net_load: the checkpoint is of net version %d, this build computes version %d (2: masked regions are skipped, NETSPEC 5): "
                "its weights were trained for another function\n", v && v->n == 1 ? (int)v->d[0] : 1, NET_VERSION);
        exit(2);
    }
    const ckpt_t *kt = ckpt_get(c, "K");
    const int K = kt && kt->n == 1 ? (int)kt->d[0] : REF_K;   /* checkpoints before row groups: the ink group alone */
    if (!ref_rows_ok(K)) { fprintf(stderr, "net_load: the checkpoint's head has %d rows, not a prefix of whole row groups\n", K); exit(2); }
    const size_t ns = n->gn ? gopt_state(n->gn->go, nullptr) : opt_state(n->o, nullptr);
    void *s = malloc(ns);
    const int has_ema = ckpt_get(c, "ema") != nullptr, has_opt = ckpt_get(c, "opt") != nullptr;   /* a weights-only checkpoint (ultra ckslim) has "p" alone: the EMA starts as it */
    if (!has_ema) fprintf(stderr, "net_load: the checkpoint has no \"ema\" (weights only): the EMA starts as the weights\n");
    if (K == n->r->K) {
        get(c, "p", n->r->p, n->r->np * 4);
        if (has_ema) get(c, "ema", n->ema, n->r->np * 4);
        else memcpy(n->ema, n->r->p, n->r->np * 4);
        if (has_opt) get(c, "opt", s, ns);
    } else {   /* another row count: the rows both have, exactly; the rest stays this net's */
        const size_t np = ref_np(K);
        float *t = malloc(np * 4);
        get(c, "p", t, np * 4);
        ref_remap(n->r, t, K, n->r->p);
        if (has_ema) get(c, "ema", t, np * 4);
        ref_remap(n->r, t, K, n->ema);
        free(t);
        fprintf(stderr, "net_load: the checkpoint's head has %d rows, this net %d: rows 0-%d and every other parameter loaded, the rest initialised; "
                "the optimiser starts afresh\n", K, n->r->K, (K < n->r->K ? K : n->r->K) - 1);
    }
    get(c, "seed", &n->seed, 8);
    const ckpt_t *svt = ckpt_get(c, "spec");   /* the spec variant the weights were trained for (absent: 0); the checkpoint's wins */
    const int sv = svt && svt->n == 1 ? (int)svt->d[0] : 0;
    if (sv != n->r->spec) fprintf(stderr, "net_load: the checkpoint's spec variant is %d (the net was opened with %d): using %d\n", sv, n->r->spec, sv);
    n->r->spec = sv;
    if (n->gn) {
        gnet_up(n->gn, n->r->p, n->ema);
        if (K == n->r->K && has_opt) gopt_restore(n->gn->go, s, ns);
        if (K == n->r->K && ckpt_get(c, "teacher")) {   /* another K: no teacher loaded, ssl_train starts it as the student */
            float *t = malloc(n->r->np * 4);
            get(c, "teacher", t, n->r->np * 4);
            gteacher_up(n->gn, t);
            free(t);
        }
    } else if (K == n->r->K && has_opt) opt_restore(n->o, s, ns);
    n->r->run = (uint32_t)(n->seed ^ n->seed >> 32);
    free(s);
}
double net_grad(net *n, const uint8_t *ct, const uint8_t *set, const uint8_t *weight, const int s[3], uint64_t step)
{
    return n->gn ? gnet_grad(n->gn, nullptr, ct, set, weight, s, step) : ref_grad(n->r, ct, set, weight, s, step);
}
void net_accum(net *n, int op)
{
    if (n->gn) { gnet_grad_accum(n->gn, op); return; }
    const size_t np = n->r->np;
    if (op == GA_BEGIN) {
        if (!n->acc) n->acc = malloc(np * 8);
        memset(n->acc, 0, np * 8);
    } else if (op == GA_ADD) for (size_t i = 0; i < np; i++) n->acc[i] += n->r->g[i];
    else memcpy(n->r->g, n->acc, np * 8);
}
int net_apply(net *n)
{
    if (n->gn) return gnet_apply(n->gn);
    for (size_t i = 0; i < n->r->np; i++) n->g[i] = (float)n->r->g[i];
    return opt_step(n->o, n->r->p, n->g, n->ema);
}
void net_infer(net *n, const uint8_t *ct, const int s[3], uint8_t *prob)
{
    if (n->gn) { gnet_infer(n->gn, nullptr, ct, s, prob); return; }
    float *p = n->r->p;
    n->r->p = n->ema;
    ref_infer(n->r, ct, s, prob);
    n->r->p = p;
}

/* Feature taps of the inference forward (EMA weights; docs/SSL.md 4d): the stored, pre-activation MX4 tensors of the bottleneck
   (r8b), d_3 (d_3b) and d_0 (d_0b), zero in masked cells. On the device they are what gnet_infer leaves in its layout. */
const int net_feat_cv[NET_FEATS] = {27, 33, 42}, net_feat_ch[NET_FEATS] = {192, 128, 32}, net_feat_lev[NET_FEATS] = {5, 3, 0};
void net_feat(net *n, const uint8_t *ct, const int s[3], float *const f[NET_FEATS])
{
    const size_t V = (size_t)s[0] * s[1] * s[2];
    size_t i = 0;
    while (i < V && !ct[i]) i++;
    uint8_t *prob = i < V ? malloc(V * REF_K) : nullptr;
    if (prob) net_infer(n, ct, s, prob);
    free(prob);
    for (int k = 0; k < NET_FEATS; k++) {
        if (!f[k]) continue;
        const int l = net_feat_lev[k], C = net_feat_ch[k];
        const size_t Vl = V >> 3 * l, b = Vl * (size_t)C * 4;
        if (i == V) { memset(f[k], 0, b); continue; }   /* an all-zero crop: nothing runs, every tensor is zero */
        if (!n->gn) { ref_mxdec(n->r->a[ref_tap(n->r, l)].q, C, Vl, f[k]); continue; }
        if (b > n->ntap) {   /* outside the gnet arena, which is sized to the layout */
            if (n->dtap) cudaFree(n->dtap);
            GPU_CK(cudaMalloc((void **)&n->dtap, b));
            n->ntap = b;
        }
        gnet_tap(n->gn, l, n->dtap);
        gpu_down(f[k], n->dtap, b);
    }
}

/* save, load into a net of another seed, and both continue identically; inference planes; an all-zero crop gives zero */
static int test_net(void)
{
    const int s[3] = {32, 32, 32};
    enum { V = 32 * 32 * 32 };
    static uint8_t ct[V], set[V], wt[V], pa[3 * V], pb[3 * V];
    for (size_t v = 0; v < V; v++) { ct[v] = (uint8_t)(v * 2654435761u >> 24); set[v] = (uint8_t)(1 + v % 7); wt[v] = (uint8_t)(v % 5 * 60); }
    net *a = net_open(-1, 7), *b = net_open(-1, 99);
    const double l0 = net_grad(a, ct, set, wt, s, 0);
    net_apply(a);
    ckpt *c = ckpt_new();
    net_save(a, c);
    net_load(b, c);
    ckpt_free(c);
    int bad = memcmp(a->r->p, b->r->p, a->r->np * 4) || memcmp(a->ema, b->ema, a->r->np * 4) || a->seed != b->seed;
    const double la = net_grad(a, ct, set, wt, s, 1), lb = net_grad(b, ct, set, wt, s, 1);
    const int ta = net_apply(a), tb = net_apply(b);
    bad |= la != lb || memcmp(a->r->p, b->r->p, a->r->np * 4) || memcmp(a->ema, b->ema, a->r->np * 4) || ta != 1 || tb != 1;
    /* a non-finite gradient: net_apply says it skipped, and nothing moved */
    net_grad(a, ct, set, wt, s, 2);
    a->r->g[a->r->np / 2] = fp_from64(0x7ff8000000000000ull);   /* NaN by its bits (fast math) */
    float *p0 = malloc(a->r->np * 4);
    memcpy(p0, a->r->p, a->r->np * 4);
    const int ts = net_apply(a);
    bad |= ts != 0 || memcmp(p0, a->r->p, a->r->np * 4);
    free(p0);
    net_infer(a, ct, s, pa);
    int sum = 0;   /* the K planes of each voxel sum to about 255 */
    for (size_t v = 0; v < V; v++) { const int t = pa[v] + pa[V + v] + pa[2 * V + v]; sum += ct[v] ? t < 253 || t > 257 : t != 0; }   /* masked voxels: 0 */
    memset(ct, 0, V);
    memset(pb, 1, sizeof pb);
    net_infer(b, ct, s, pb);
    for (size_t i = 0; i < 3 * V; i++) bad |= pb[i] != 0;
    printf("  net: loss %.4f then %.4f; save / load / continue %s; a NaN gradient's step %s; %d voxels whose planes do not sum to 255 +- 2\n", l0, la,
           bad ? "DIFFER" : "identical", ts ? "TAKEN" : "skipped and reported", sum);
    net_close(a); net_close(b);
    return bad || sum;
}
ULTRA_TEST(net);

/* net_accum on the CPU net: the gradient of two windows accumulated is the sum of the two (the same doubles), and net_apply steps on it */
static int test_naccum(void)
{
    const int s[3] = {32, 32, 32};
    enum { V = 32 * 32 * 32 };
    static uint8_t ct[2][V], set[V], wt[V];
    for (size_t v = 0; v < V; v++) { ct[0][v] = (uint8_t)(v * 2654435761u >> 24); ct[1][v] = (uint8_t)(v * 40503u >> 8); set[v] = (uint8_t)(1 + v % 7); wt[v] = (uint8_t)(v % 5 * 60); }
    net *a = net_open(-1, 7);
    const size_t np = a->r->np;
    double *sum = calloc(np, 8), l[2], m[2];
    for (int k = 0; k < 2; k++) {
        l[k] = net_grad(a, ct[k], set, wt, s, (uint64_t)k << 40);
        for (size_t i = 0; i < np; i++) sum[i] += a->r->g[i];
    }
    net_accum(a, GA_BEGIN);
    for (int k = 0; k < 2; k++) {
        m[k] = net_grad(a, ct[k], set, wt, s, (uint64_t)k << 40);
        net_accum(a, GA_ADD);
    }
    net_accum(a, GA_END);
    const int same = !memcmp(sum, a->r->g, np * 8) && !memcmp(l, m, sizeof l);
    float *p0 = malloc(np * 4);
    memcpy(p0, a->r->p, np * 4);
    net_apply(a);
    size_t moved = 0;
    for (size_t i = 0; i < np; i++) moved += p0[i] != a->r->p[i];
    printf("  CPU net, two 32^3 windows: losses %.6f %.6f; accumulated gradient %s the sum of the two; the step moved %zu of %zu parameters\n", l[0], l[1], same ? "is" : "IS NOT", moved, np);
    free(sum); free(p0);
    net_close(a);
    return !same || moved < np / 2;
}
ULTRA_TEST(naccum);
/* Head row groups (ref.h): a K = 19 head (ink + grey) against today's K = 3 on the CPU net. The same seed gives the same parameters
   on the rows both have; with the ink loss alone the loss, the ink logits and inference are identical, the grey rows' gradient is
   zero and their logits are live. The backbone's gradient is not bit-identical: the head's backward-data reads its weights in MX4
   blocks of 32 OUTPUT rows (NETSPEC 3), and live grey rows change the scale the ink rows share. It must differ by no more than
   the stochastic rounding of one step does (the 3-row net's gradient under another step's seeds). Checkpoints: 3 -> 19 keeps the ink rows and the 19-row net's own grey
   initialisation, 19 -> 3 gives back the 3-row net exactly, and the loaded 19-row net continues as the 3-row one */
static size_t rmap(const ref *a, const ref *b, size_t i)   /* index i of a's layout (K = 3) in b's; SIZE_MAX: a's padding rows */
{
    const refcv *h = &a->cv[REF_HEAD];
    if (i >= h->w + (size_t)a->K * 27 * h->ci && i < h->w + (size_t)h->co * 27 * h->ci) return SIZE_MAX;
    if (i < h->b) return i;
    if (i < h->b + (size_t)a->K) return i;                                       /* head biases */
    if (i < h->b + 2 * (size_t)a->K) return b->cv[REF_HEAD].g + (i - h->g);       /* head gains */
    return b->soff + (i - a->soff);                                              /* s */
}
static int test_netrows(void)
{
    const int s[3] = {32, 32, 32};
    enum { V = 32 * 32 * 32 };
    static uint8_t ct[V], set[V], wt[V], pa[3 * V], pb[3 * V];
    for (size_t v = 0; v < V; v++) { ct[v] = (uint8_t)(v * 2654435761u >> 24); set[v] = (uint8_t)(1 + v % 7); wt[v] = (uint8_t)(v % 5 * 60); }
    int bad = 0;
    net *a = net_open_k(-1, 7, 3), *b = net_open_k(-1, 7, 19);
    const ref *ra = a->r, *rb = b->r;
    const refcv *hb = &rb->cv[REF_HEAD];
    const size_t N = 27 * (size_t)hb->ci;
    size_t pdiff = 0, gdiff = 0, gzero = 0;
    for (size_t i = 0; i < ra->np; i++) if (rmap(ra, rb, i) != SIZE_MAX) pdiff += memcmp(ra->p + i, rb->p + rmap(ra, rb, i), 4) != 0;
    double grey = 0;   /* the grey rows: initialised (He normal), not zero */
    for (size_t j = 3 * N; j < 19 * N; j++) grey = fmax(grey, fabs((double)rb->p[hb->w + j]));
    net_grad(a, ct, set, wt, s, 5);   /* the noise reference: another step's SR seeds */
    double *g5 = malloc(ra->np * 8);
    memcpy(g5, ra->g, ra->np * 8);
    const double la = net_grad(a, ct, set, wt, s, 0), lb = net_grad(b, ct, set, wt, s, 0);
    double dk = 0, ds = 0, gg = 0;
    for (size_t i = 0; i < ra->np; i++) {
        const size_t j = rmap(ra, rb, i);
        if (j == SIZE_MAX) continue;
        gdiff += ra->g[i] != rb->g[j];
        dk += (ra->g[i] - rb->g[j]) * (ra->g[i] - rb->g[j]); ds += (ra->g[i] - g5[i]) * (ra->g[i] - g5[i]); gg += ra->g[i] * ra->g[i];
    }
    free(g5);
    for (size_t j = 3 * N; j < 32 * N; j++) gzero += rb->g[hb->w + j] != 0;
    for (int k = 3; k < 19; k++) gzero += (rb->g[hb->b + k] != 0) + (rb->g[hb->g + k] != 0);
    const int lsame = !memcmp(ra->logit, rb->logit, 3 * (size_t)V * 4);
    double lgrey = 0;
    for (size_t i = 3 * (size_t)V; i < 19 * (size_t)V; i++) lgrey = fmax(lgrey, fabs((double)rb->logit[i]));
    net_infer(a, ct, s, pa); net_infer(b, ct, s, pb);
    const int isame = !memcmp(pa, pb, sizeof pa);
    printf("  K = 19 against K = 3, same seed: %zu of %zu shared parameters differ (grey rows max |w| %.3f); loss %.17g / %.17g; ink logits %s, "
           "grey logits max |z| %.3f; inference %s; %zu non-zero gradients beyond the ink rows; shared gradients: %zu differ, |g19 - g3| / |g3| %.2e "
           "against one step's SR noise |g3(seed 5) - g3| / |g3| %.2e\n",
           pdiff, ra->np, grey, lb, la, lsame ? "identical" : "DIFFER", lgrey, isame ? "identical" : "DIFFERS", gzero, gdiff, sqrt(dk / gg), sqrt(ds / gg));
    bad |= pdiff || !(grey > 0) || la != lb || !lsame || !(lgrey > 0) || gzero || !isame || !fp_le(dk, ds);
    /* checkpoints across row counts */
    net_apply(a);
    ckpt *c = ckpt_new();
    net_save(a, c);
    net *b2 = net_open_k(-1, 99, 19);
    float *own = malloc(b2->r->np * 4);
    memcpy(own, b2->r->p, b2->r->np * 4);
    net_load(b2, c);
    ckpt_free(c);
    size_t d1 = 0, d2 = 0;
    for (size_t i = 0; i < ra->np; i++)
        if (rmap(ra, b2->r, i) != SIZE_MAX) d1 += memcmp(ra->p + i, b2->r->p + rmap(ra, b2->r, i), 4) != 0 || memcmp(a->ema + i, b2->ema + rmap(ra, b2->r, i), 4) != 0;
    d2 += memcmp(b2->r->p + hb->w + 3 * N, own + hb->w + 3 * N, 16 * N * 4) != 0;
    for (int k = 3; k < 19; k++) d2 += b2->r->p[hb->b + k] != own[hb->b + k] || b2->r->p[hb->g + k] != own[hb->g + k];
    const double l2a = net_grad(a, ct, set, wt, s, 1), l2b = net_grad(b2, ct, set, wt, s, 1);
    c = ckpt_new();
    net_save(b2, c);
    net *a2 = net_open_k(-1, 5, 3);
    net_load(a2, c);
    ckpt_free(c);
    const int back = !memcmp(a2->r->p, ra->p, ra->np * 4) && !memcmp(a2->ema, a->ema, ra->np * 4) && a2->seed == a->seed;
    printf("  checkpoint K = 3 -> 19: %zu shared values differ, %zu grey values not the 19-row net's own; next loss %.17g / %.17g; 19 -> 3: %s\n",
           d1, d2, l2b, l2a, back ? "the 3-row net exactly" : "DIFFERS");
    bad |= d1 || d2 || l2a != l2b || !back;
    free(own);
    net_close(a); net_close(b); net_close(b2); net_close(a2);
    return bad;
}
ULTRA_TEST(netrows);

/* the raw masters in the inference EMA's place (raw 1) and back (raw 0): an eval of the weights themselves, without the EMA's residue
   of the initial weights (it starts as a copy of them, without bias correction). GPU nets only; the host copies hold the swap */
void net_eval_raw(net *n, int raw)
{
    if (!n->gn) return;
    if (raw) {
        gnet_down(n->gn, n->r->p, n->ema);
        gnet_up(n->gn, n->r->p, n->r->p);
    } else gnet_up(n->gn, n->r->p, n->ema);
    gnet_stale(n->gn);
}

/* the run's seed (its rounding streams) after a net_load that brought another run's: cfg init keeps the new run's own seed */
void net_set_seed(net *n, uint64_t seed)
{
    n->seed = seed;
    n->r->run = (uint32_t)(seed ^ seed >> 32);
}

/* ---- cfg init_restd: activation scales of an init checkpoint re-standardised to this run's own initialisation (LSUV-style) ----
   act RMS per conv (0 .. REF_HEAD - 1, the stored pre-activation a[i]) of the forward at the masters over nw windows. The GPU reads
   the tensors through gnet's hook (what 4: a[i] after its conv; the inference forward runs at the host copy r->p, packed afresh);
   the CPU decodes r->a[i] after ref_infer. The RMS counts every cell of the conv's grid (skipped cells are 0 in both nets of a
   comparison: the same windows give the same cells, so a ratio of two RMS is that of the live cells) */
typedef struct { gnet *g; double *dacc; } rhook;
static void restd_hook(void *ctx, int what, int i, const uint8_t *d)
{
    const rhook *h = ctx;
    if (what != 4 || i < 0 || i >= REF_HEAD) return;
    const refcv *c = &h->g->r->cv[i];
    const size_t V = (size_t)(h->g->n[0] >> c->lev) * (size_t)(h->g->n[1] >> c->lev) * (size_t)(h->g->n[2] >> c->lev);
    intro_mxstat(d, c->co, V, h->dacc + (size_t)i * 6);
}
void net_actrms(net *n, const uint8_t *const *ct, const int (*s)[3], int nw, double *rms)
{
    double ss[REF_HEAD] = {0}, cnt[REF_HEAD] = {0};
    if (n->gn) {
        gnet *g = n->gn;
        gnet_down(g, n->r->p, n->ema);
        rhook h = {g, nullptr};
        GPU_CK(cudaMalloc((void **)&h.dacc, REF_HEAD * 6 * sizeof(double)));
        GPU_CK(cudaMemset(h.dacc, 0, REF_HEAD * 6 * sizeof(double)));
        void (*tp)(void *, int, int, const uint8_t *) = g->tap;
        void *tc = g->tctx;
        g->tap = restd_hook, g->tctx = &h;
        for (int w = 0; w < nw; w++) {
            const size_t V = (size_t)s[w][0] * s[w][1] * s[w][2];
            uint8_t *prob = malloc(V * REF_K);
            gnet_stale(g);
            gnet_infer(g, n->r->p, ct[w], s[w], prob);
            free(prob);
            for (int i = 0; i < REF_HEAD; i++) {
                const refcv *c = &n->r->cv[i];
                cnt[i] += (double)c->co * (double)(V >> 3 * c->lev);
            }
        }
        gpu_sync();
        g->tap = tp, g->tctx = tc;
        double a[REF_HEAD * 6];
        gpu_down(a, h.dacc, sizeof a);
        cudaFree(h.dacc);
        for (int i = 0; i < REF_HEAD; i++) ss[i] = a[i * 6 + 4];
        gnet_stale(g);   /* inference packs the EMA again */
    } else {
        for (int w = 0; w < nw; w++) {
            const size_t V = (size_t)s[w][0] * s[w][1] * s[w][2];
            uint8_t *prob = malloc(V * REF_K);
            ref_infer(n->r, ct[w], s[w], prob);
            free(prob);
            for (int i = 0; i < REF_HEAD; i++) {
                const ref_t *t = &n->r->a[i];
                float *f = malloc(t->V * (size_t)t->C * 4);
                if (t->q) ref_mxdec(t->q, t->C, t->V, f);
                else if (t->es == 4) memcpy(f, t->f, t->V * (size_t)t->C * 4);
                else for (size_t k = 0; k < t->V * (size_t)t->C; k++) f[k] = (float)((const double *)t->f)[k];
                for (size_t k = 0; k < t->V * (size_t)t->C; k++) ss[i] += (double)f[k] * f[k];
                cnt[i] += (double)t->V * t->C;
                free(f);
            }
        }
    }
    for (int i = 0; i < REF_HEAD; i++) rms[i] = cnt[i] > 0 ? sqrt(ss[i] / cnt[i]) : NAN;
}

/* conv i's output scaled by f: its gains and biases (the standardised weights' scale is the gain; the residual added into a
   residual block's second conv is not scaled) */
static void scale_conv(net *n, int i, double f)
{
    const refcv *c = &n->r->cv[i];
    for (int k = 0; k < c->rows; k++) n->r->p[c->g + k] = (float)(n->r->p[c->g + k] * f), n->r->p[c->b + k] = (float)(n->r->p[c->b + k] * f);
}

/* LSUV in the net's forward order (conv index order is topological, ref.h): conv i's measured RMS m_i (every conv before it already
   rescaled) is brought to target[i] by its gain and bias, re-measured, and again while it is off by more than 3 % (at most 4 tries:
   a residual block's second conv adds an unscaled residual, so one factor is not exact). The factor per try is capped to [1/8, 8];
   fac[i] the product applied. The head (REF_HEAD) is not touched. Afterwards the inference EMA is the rescaled masters and the
   device holds them (the caller's net_opt then starts a fresh optimiser on them). Returns the number of convs left off by more than
   10 %. */
int net_restd(net *n, const uint8_t *const *ct, const int (*s)[3], int nw, const double *target, double *fac)
{
    double m[REF_HEAD];
    if (n->gn) gnet_down(n->gn, n->r->p, n->ema);
    int off = 0;
    for (int i = 0; i < REF_HEAD; i++) {
        fac[i] = 1;
        for (int t = 0; t < 4; t++) {
            net_actrms(n, ct, s, nw, m);
            if (!(m[i] > 0) || !(target[i] > 0)) break;   /* a conv with no live output (or none in the reference): left alone */
            double f = target[i] / m[i];
            if (fabs(log(f)) < log(1.03)) break;
            f = fmin(fmax(f, 0.125), 8.0);
            scale_conv(n, i, f);
            fac[i] *= f;
            if (n->gn) gnet_up(n->gn, n->r->p, n->ema);
        }
    }
    net_actrms(n, ct, s, nw, m);
    for (int i = 0; i < REF_HEAD; i++) off += m[i] > 0 && target[i] > 0 && fabs(log(target[i] / m[i])) > log(1.10);
    memcpy(n->ema, n->r->p, n->r->np * 4);
    if (n->gn) gnet_up(n->gn, n->r->p, n->ema), gnet_stale(n->gn);
    return off;
}

/* ---- cfg head_warm: steps where only the head (conv REF_HEAD: weights, biases, gains) moves ----
   phase 0 before net_apply: the masters and EMA are held; phase 1 after it: every parameter outside the head gets its held value
   back (the optimiser's state for them is discarded by the caller's fresh net_opt when the warm-up ends); phase 2: the hold freed */
static void head_ranges(const ref *r, size_t q[3][2])
{
    const refcv *h = &r->cv[REF_HEAD];
    q[0][0] = h->w, q[0][1] = h->w + (size_t)h->co * 27 * h->ci;
    q[1][0] = h->b, q[1][1] = h->b + (size_t)h->rows;
    q[2][0] = h->g, q[2][1] = h->g + (size_t)h->rows;
}
void net_head_only(net *n, int phase)
{
    static float *hp, *he;   /* the hold: device or host copies (one net per process trains) */
    static int dev;
    const size_t np = n->r->np, B = np * 4;
    if (phase == 2) {
        if (dev) cudaFree(hp), cudaFree(he); else free(hp), free(he);
        hp = he = nullptr;
        return;
    }
    if (phase == 0) {
        dev = n->gn != nullptr;
        if (!hp) {
            if (dev) GPU_CK(cudaMalloc((void **)&hp, B)), GPU_CK(cudaMalloc((void **)&he, B));
            else hp = malloc(B), he = malloc(B);
        }
        if (dev) GPU_CK(cudaMemcpyAsync(hp, n->gn->dP, B, cudaMemcpyDeviceToDevice, 0)), GPU_CK(cudaMemcpyAsync(he, n->gn->dE, B, cudaMemcpyDeviceToDevice, 0));
        else memcpy(hp, n->r->p, B), memcpy(he, n->ema, B);
        return;
    }
    size_t q[3][2];
    head_ranges(n->r, q);
    /* everything back except the three head ranges: copy the held arrays over the gaps between them */
    size_t cut[8] = {0, q[0][0], q[0][1], q[1][0], q[1][1], q[2][0], q[2][1], np};
    for (int k = 0; k < 4; k++) {
        const size_t a = cut[2 * k], b = cut[2 * k + 1];
        if (b <= a) continue;
        if (dev) {
            GPU_CK(cudaMemcpyAsync(n->gn->dP + a, hp + a, (b - a) * 4, cudaMemcpyDeviceToDevice, 0));
            GPU_CK(cudaMemcpyAsync(n->gn->dE + a, he + a, (b - a) * 4, cudaMemcpyDeviceToDevice, 0));
        } else memcpy(n->r->p + a, hp + a, (b - a) * 4), memcpy(n->ema + a, he + a, (b - a) * 4);
    }
    if (dev) gnet_stale(n->gn);
}
/* the warm-up's end: a fresh optimiser on the current masters (its state for the held parameters is meaningless) */
void net_opt_fresh(net *n, int kind)
{
    if (n->gn) gnet_down(n->gn, n->r->p, n->ema);
    net_opt(n, kind);
}

/* init_restd on the CPU net: a net of another seed with some convs' outputs scaled (x4, x0.3, x5, x0.5, and every gain x1.5) is
   brought back to the reference net's activation RMS within 10 % at every conv; its head is untouched and its EMA is its masters */
static int test_restd(void)
{
    enum { NW = 2, S = 32, V = S * S * S };
    static uint8_t ctb[NW][V];
    const uint8_t *ct[NW];
    int n[NW][3];
    for (int w = 0; w < NW; w++) {
        for (size_t v = 0; v < V; v++) ctb[w][v] = (uint8_t)(1 + (v * (w ? 40503u : 2654435761u) >> 20) % 255);
        ct[w] = ctb[w], n[w][0] = n[w][1] = n[w][2] = S;
    }
    net *a = net_open(-1, 7), *b = net_open(-1, 9);
    double t[REF_HEAD], m0[REF_HEAD], m1[REF_HEAD], fac[REF_HEAD];
    net_actrms(a, ct, (const int (*)[3])n, NW, t);
    for (int i = 0; i < REF_HEAD; i++) scale_conv(b, i, 1.5);
    scale_conv(b, 1, 4), scale_conv(b, 14, 0.3), scale_conv(b, 30, 5), scale_conv(b, 40, 0.5);
    const refcv *h = &b->r->cv[REF_HEAD];
    const size_t hb = (size_t)h->co * 27 * h->ci;
    float *head = malloc(hb * 4);
    memcpy(head, b->r->p + h->w, hb * 4);
    net_actrms(b, ct, (const int (*)[3])n, NW, m0);
    const int off = net_restd(b, ct, (const int (*)[3])n, NW, t, fac);
    net_actrms(b, ct, (const int (*)[3])n, NW, m1);
    double e0 = 0, e1 = 0;
    for (int i = 0; i < REF_HEAD; i++) e0 = fmax(e0, fabs(log(m0[i] / t[i]))), e1 = fmax(e1, fabs(log(m1[i] / t[i])));
    const int hsame = !memcmp(head, b->r->p + h->w, hb * 4), esame = !memcmp(b->ema, b->r->p, b->r->np * 4);
    printf("  restd: max |log rms / reference| %.3f before, %.3f after (%d convs off by > 10 %%); factors e0b %.3f r2a %.3f d3b %.3f d1a %.3f; head %s, EMA %s\n",
           e0, e1, off, fac[1], fac[14], fac[30], fac[40], hsame ? "untouched" : "CHANGED", esame ? "= masters" : "DIFFERS");
    free(head);
    net_close(a), net_close(b);
    return off || !(e1 < log(1.10)) || !(e0 > log(2.0)) || !hsame || !esame;
}
ULTRA_TEST(restd);

/* resinit: a fresh net's residual scales are 1/sqrt(8), and at init the bottleneck (r8b's output against e5b's, the tower's input) keeps
   the signal's size: RMS ratio in [1.05, 2] (8 blocks each adding s^2 = 1/8 of their input's variance: at most about sqrt 2; at s = 0 the
   tower is the identity, ratio 1; measured 1.216 on seed 11 with the bf16 stream, 1.147 with the former MX4 one, 2026-12-04). CPU, two 96^3 windows of smooth random CT */
static int test_resinit(void)
{
    net *n = net_open(-1, 11);
    if (!n) return 1;
    int bad = 0;
    for (int k = 0; k < 8; k++) bad |= n->r->p[n->r->soff + k] != (float)(1.0 / sqrt(8.0));
    enum { W = 96, NW = 2 };
    uint8_t *ct[NW];
    int s[NW][3];
    uint64_t z = 5;
    for (int w = 0; w < NW; w++) {
        ct[w] = malloc((size_t)W * W * W);
        s[w][0] = s[w][1] = s[w][2] = W;
        for (size_t v = 0; v < (size_t)W * W * W; v++) {
            const int x = (int)(v % W), y = (int)(v / W % W), q = (int)(v / W / W);
            z = z * 6364136223846793005ull + 1442695040888963407ull;
            const double u = (double)(z >> 11) * 0x1p-53;
            ct[w][v] = (uint8_t)(90 + 50 * sin(0.21 * x + w) * cos(0.17 * y) + 30 * sin(0.13 * q) + 20 * u);
        }
    }
    double rms[REF_HEAD], r0[REF_HEAD];
    net_actrms(n, (const uint8_t *const *)ct, (const int (*)[3])s, NW, rms);
    for (int k = 0; k < 8; k++) n->r->p[n->r->soff + k] = 0;   /* the old start, for the record */
    net_actrms(n, (const uint8_t *const *)ct, (const int (*)[3])s, NW, r0);
    const double q = rms[27] / rms[11], q0 = r0[27] / r0[11];
    printf("  resinit: s = %.6f; bottleneck RMS r8b / e5b at init %.3f (at s = 0: %.3f); e5b %.3g, r8b %.3g\n", (double)(float)(1.0 / sqrt(8.0)), q, q0, rms[11], rms[27]);
    bad |= !fp_isfinite(q) || q < 1.05 || q > 2;   /* the blocks act (not the identity) and the size stays within 2x */
    for (int w = 0; w < NW; w++) free(ct[w]);
    net_close(n);
    return bad;
}
ULTRA_TEST(resinit);

/* head_warm on the CPU net: a step with the hold moves the head's weights, biases and gains and nothing else (masters and EMA) */
static int test_headonly(void)
{
    enum { S = 32, V = S * S * S };
    const int s[3] = {S, S, S};
    static uint8_t ct[V], set[V], wt[V];
    for (size_t v = 0; v < V; v++) { ct[v] = (uint8_t)(v * 2654435761u >> 24); set[v] = (uint8_t)(1 + v % 7); wt[v] = (uint8_t)(v % 5 * 60); }
    net *a = net_open(-1, 7);
    const size_t np = a->r->np;
    float *p0 = malloc(np * 4), *e0 = malloc(np * 4);
    memcpy(p0, a->r->p, np * 4), memcpy(e0, a->ema, np * 4);
    net_grad(a, ct, set, wt, s, 0);
    net_head_only(a, 0);
    net_apply(a);
    net_head_only(a, 1);
    net_head_only(a, 2);
    size_t q[3][2], in = 0, moved = 0, out = 0;
    head_ranges(a->r, q);
    const size_t wlive = q[0][0] + (size_t)a->r->K * 27 * a->r->cv[REF_HEAD].ci;   /* the head's rows >= K are zero and get no gradient */
    for (size_t i = 0; i < np; i++) {
        if (i >= wlive && i < q[0][1]) continue;
        const int hd = (i >= q[0][0] && i < q[0][1]) || (i >= q[1][0] && i < q[1][1]) || (i >= q[2][0] && i < q[2][1]);
        const int ch = memcmp(p0 + i, a->r->p + i, 4) || memcmp(e0 + i, a->ema + i, 4);
        if (hd) in++, moved += ch; else out += ch;
    }
    printf("  head_only: %zu of %zu head parameters moved, %zu others moved\n", moved, in, out);
    free(p0), free(e0);
    net_close(a);
    return out || moved < in / 2;
}
ULTRA_TEST(headonly);

/* the same on the GPU net: its activation RMS agrees with the CPU net's (same seed, same windows: both RN forwards of the same
   masters, within 5 % per conv), init_restd brings a scaled net back within 10 %, and a head-only step moves only the head */
static int test_grestd(void)
{
    GPU_TEST_DEV(dev);
    enum { NW = 2, S = 64, V = S * S * S };
    static uint8_t ctb[NW][V], set[V], wt[V];
    const uint8_t *ct[NW];
    int n[NW][3];
    for (int w = 0; w < NW; w++) {
        for (size_t v = 0; v < V; v++) ctb[w][v] = (uint8_t)(1 + (v * (w ? 40503u : 2654435761u) >> 20) % 255);
        ct[w] = ctb[w], n[w][0] = n[w][1] = n[w][2] = S;
    }
    for (size_t v = 0; v < V; v++) set[v] = (uint8_t)(1 + v % 7), wt[v] = (uint8_t)(v % 5 * 60);
    double tc[REF_HEAD], tg[REF_HEAD], m1[REF_HEAD], fac[REF_HEAD], e = 0, e1 = 0;
    net *c = net_open(-1, 7);
    net_actrms(c, ct, (const int (*)[3])n, NW, tc);
    net_close(c);
    /* one GPU net at a time (gnet_open: one per thread) */
    net *g = net_open(dev, 7);
    net_actrms(g, ct, (const int (*)[3])n, NW, tg);
    for (int i = 0; i < REF_HEAD; i++) e = fmax(e, fabs(log(tg[i] / tc[i])));
    /* head-only step on the device */
    const size_t np = g->r->np;
    float *p0 = malloc(np * 4), *e0 = malloc(np * 4), *p1 = malloc(np * 4), *e1v = malloc(np * 4);
    gnet_down(g->gn, p0, e0);
    net_grad(g, ctb[0], set, wt, n[0], 0);
    net_head_only(g, 0);
    net_apply(g);
    net_head_only(g, 1);
    net_head_only(g, 2);
    gnet_down(g->gn, p1, e1v);
    size_t q[3][2], moved = 0, out = 0;
    head_ranges(g->r, q);
    const size_t wlive = q[0][0] + (size_t)g->r->K * 27 * g->r->cv[REF_HEAD].ci;
    for (size_t i = 0; i < np; i++) {
        if (i >= wlive && i < q[0][1]) continue;
        const int hd = (i >= q[0][0] && i < q[0][1]) || (i >= q[1][0] && i < q[1][1]) || (i >= q[2][0] && i < q[2][1]);
        const int ch = memcmp(p0 + i, p1 + i, 4) || memcmp(e0 + i, e1v + i, 4);
        if (hd) moved += ch; else out += ch;
    }
    free(p0), free(e0), free(p1), free(e1v);
    net_close(g);
    /* restd on a scaled GPU net of another seed, to the GPU reference */
    net *b = net_open(dev, 9);
    gnet_down(b->gn, b->r->p, b->ema);
    for (int i = 0; i < REF_HEAD; i++) scale_conv(b, i, 1.5);
    scale_conv(b, 1, 4), scale_conv(b, 30, 5);
    gnet_up(b->gn, b->r->p, b->ema);
    const int off = net_restd(b, ct, (const int (*)[3])n, NW, tg, fac);
    net_actrms(b, ct, (const int (*)[3])n, NW, m1);
    for (int i = 0; i < REF_HEAD; i++) e1 = fmax(e1, fabs(log(m1[i] / tg[i])));
    net_close(b);
    printf("  GPU: act RMS against the CPU net max |log| %.4f; restd %d convs off, max |log| after %.3f; head-only step: %zu head values moved, %zu others\n",
           e, off, e1, moved, out);
    return !(e < log(1.05)) || off || !(e1 < log(1.10)) || out || !moved;
}
ULTRA_TEST(grestd);

/* a weights-only checkpoint ("p", "seed", "net", "K": ultra ckslim) loads: into a net of the same rows and of another row count, the EMA
   starting as the weights, no optimiser state read */
static int test_netslim(void)
{
    net *a = net_open_k(-1, 7, 19);
    ckpt *c = ckpt_new(), *w = ckpt_new();
    net_save(a, c);
    static const char *keep[] = {"p", "seed", "net", "K"};
    for (int j = 0; j < 4; j++) { const ckpt_t *t = ckpt_get(c, keep[j]); ckpt_add(w, t->name, t->dim, t->nd, t->d); }
    net *b = net_open_k(-1, 9, 19), *k3 = net_open_k(-1, 9, 3);
    net_load(b, w), net_load(k3, w);
    const int same = !memcmp(a->r->p, b->r->p, a->r->np * 4) && !memcmp(b->ema, b->r->p, b->r->np * 4) && !memcmp(k3->ema, k3->r->p, k3->r->np * 4) &&
                     !memcmp(k3->r->p, a->r->p, k3->r->cv[REF_HEAD].w * 4);
    printf("  weights-only checkpoint: K 19 -> 19 and 19 -> 3 %s\n", same ? "load (EMA = weights)" : "DIFFER");
    ckpt_free(c), ckpt_free(w);
    net_close(a), net_close(b), net_close(k3);
    return !same;
}
ULTRA_TEST(netslim);

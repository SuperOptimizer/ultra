/* Evaluation on the cfg's test samples (NETSPEC 8): voxel AUC / AP of p_ink, ink against papyrus in the labelled band; the
   depth profile of p_ink under ink and no-ink labels; the p_ink mass in void.
   A voxel with a soft target p (docs/DATA.md 7, 8: a teacher's probability) counts p as ink and 1 - p as papyrus in every one of these, which
   is what the mean over the loader's draws would give. Two more numbers then say how the net ranks against the teacher: the precision at the
   teacher's own ink fraction (of the voxels the net ranks highest, as many as the teacher's ink mass: the share of that mass they hold;
   precision = recall there), and the weighted soft cross-entropy (the training loss, NETSPEC 4 with the run's class weights, on the u8
   probabilities net_infer returns, a 0 byte read as half a step). */
#include "data.h"
#include "label.h"
#include <math.h>
#include "fp.h"
#include <stdlib.h>
#include <time.h>
#include <string.h>

enum { K = 3, DLO = -6, DHI = 12, NB = DHI - DLO + 1 };   /* classes (NETSPEC 4); depth bins in whole voxels from the face, as ultra audit */
/* The ranking (rev-train 11): net_infer gives p_ink and p_papyrus as bytes, and the prior correction maps the pair to p = r a / (r a + b)
   (a, b the bytes, 0 read as 0.5), monotone in a / b for every prior r. So the voxels are ranked by a / b over the 65536 byte pairs, equal
   only where a / b is: as exact as the net's output allows, and the same under any prior (the corrected byte p_ink would tie voxels of
   different a / b in 256 bins). The pairs' rank levels (0 = lowest a / b, ties one level) index pos and neg */
enum { NL = 65536 };
typedef struct { double pos[NL], neg[NL], n[2][NB], sum[2][NB], vmass, vn, mass, ce, cew, U, PN; } stats;   /* [0] no ink, [1] ink; U / PN: pairs within tiles */
static uint16_t LEV[NL];   /* (ink byte << 8 | papyrus byte) -> rank level */
static int lev_cmp(const void *x, const void *y)
{
    const int a = *(const uint16_t *)x, b = *(const uint16_t *)y;
    const int64_t ai = a >> 8 ? 2 * (a >> 8) : 1, ap = a & 255 ? 2 * (a & 255) : 1, bi = b >> 8 ? 2 * (b >> 8) : 1, bp = b & 255 ? 2 * (b & 255) : 1;
    const int64_t l = ai * bp, r = bi * ap;   /* a's ratio against b's, in integers */
    return (l > r) - (l < r);
}
static void lev_init(void)
{
    static int done;
    if (done) return;
    uint16_t *o = malloc(NL * sizeof *o);
    for (int i = 0; i < NL; i++) o[i] = (uint16_t)i;
    qsort(o, NL, sizeof *o, lev_cmp);
    int l = 0;
    for (int i = 0; i < NL; i++) {
        if (i && lev_cmp(&o[i - 1], &o[i])) l++;
        LEV[o[i]] = (uint16_t)l;
    }
    free(o);
    done = 1;
}
/* the within-tile pairs of one tile's counts (levels `lv`, nl of them, sorted): sum over ink-papyrus pairs of [ink ranked above] (ties
   0.5), and the number of pairs */
static int u16cmp(const void *x, const void *y) { return (int)*(const uint16_t *)x - (int)*(const uint16_t *)y; }
static void tile_pairs(const double *tp, const double *tn, uint16_t *lv, size_t nl, double *U, double *PN)
{
    qsort(lv, nl, sizeof *lv, u16cmp);
    double below = 0, P = 0, N = 0, u = 0;
    for (size_t i = 0; i < nl; i++) u += tp[lv[i]] * (below + 0.5 * tn[lv[i]]), below += tn[lv[i]], P += tp[lv[i]], N += tn[lv[i]];
    *U += u, *PN += P * N;
}

static void score(const stats *s, evalres *r)
{
    double P = 0, N = 0;
    for (int i = 0; i < NL; i++) P += s->pos[i], N += s->neg[i];
    *r = (evalres){.auc = NAN, .ap = NAN, .pfrac = NAN, .auc_tile = s->PN > 0 ? s->U / s->PN : NAN, .ce = s->cew > 0 ? s->ce / s->cew : NAN, .npos = P, .nneg = N,
                   .void_mass = s->mass > 0 ? s->vmass / s->mass : NAN, .void_mean = s->vn ? s->vmass / s->vn : NAN};
    if (P <= 0 || N <= 0) return;
    double below = 0, auc = 0, tp = 0, fp = 0, ap = 0;
    for (int i = 0; i < NL; i++) auc += s->pos[i] * (below + 0.5 * s->neg[i]), below += s->neg[i];
    for (int i = NL - 1; i >= 0; i--) {
        tp += s->pos[i], fp += s->neg[i];
        if (s->pos[i] > 0) ap += s->pos[i] / P * tp / (tp + fp);
    }
    r->auc = auc / (P * N);
    r->ap = ap;
    double take = P, got = 0;   /* the P highest-ranked voxels (a share of the last bin): the ink mass among them over P */
    for (int i = NL - 1; i >= 0 && take > 0; i--) {
        const double c = s->pos[i] + s->neg[i], f = c > take ? take / c : 1;
        got += f * s->pos[i], take -= f * c;
    }
    r->pfrac = got / P;
}

void ink_prior_table(double pi, uint16_t *T)
{
    const double r = pi / (1 - pi);
    for (int i = 0; i < 256; i++)
        for (int p = 0; p < 256; p++) {
            const double a = i ? i : 0.5, b = p ? p : 0.5, m = (double)i + p, o = r * a / b, ni = m * o / (1 + o);
            /* rounded and clamped to 0 .. 255: i + p reaches 510 and the odds put nearly all of it on one class, where & 255 wrapped
               256 to 0 (a saturated ink voxel became 0) */
            const long qi = lrint(ni), qp = lrint(m - ni);
            T[i << 8 | p] = (uint16_t)((qi < 0 ? 0 : qi > 255 ? 255 : qi) | (qp < 0 ? 0 : qp > 255 ? 255 : qp) << 8);
        }
}
void ink_prior_fix(uint8_t *prob, size_t V, double pi)
{
    if (!(pi > 0 && pi < 1)) return;
    uint8_t *qp = prob + V, *qi = prob + 2 * V;
    uint16_t *T = malloc(65536 * sizeof *T);
    ink_prior_table(pi, T);
    for (size_t v = 0; v < V; v++) {
        const uint16_t e = T[qi[v] << 8 | qp[v]];
        qi[v] = (uint8_t)e, qp[v] = (uint8_t)(e >> 8);
    }
    free(T);
}
double ckpt_ink_prior(const char *path)
{
    ckpt *k = ckpt_read(path);
    if (!k) return NAN;
    const char *p = ckpt_key(k, "ink_prior"), *w = ckpt_key(k, "class_weight");
    double pi = NAN, wv, wp, wi, wm;
    if (p) pi = strtod(p, nullptr);
    else if (w && sscanf(w, "%lf %lf %lf %lf", &wv, &wp, &wi, &wm) == 4 && wp > 0 && wi > 0) pi = wp / (wp + wi);
    ckpt_free(k);
    return pi;
}

static void run(net *n, const data *d, stats *s)
{
    memset(s, 0, sizeof *s);
    lev_init();
    const double *cw = data_class_weight(d), ipi = data_ink_prior(d);
    double *tp_ = calloc(NL, sizeof *tp_), *tn = calloc(NL, sizeof *tn);   /* one tile's counts by level (rev-train 12: pairs within tiles too) */
    uint16_t *tl = malloc(NL * sizeof *tl);
    for (int e = 0; e < data_neval(d); e++) {
        size_t ntl = 0;
        win w = {};
        data_eval(d, e, &w);
        const size_t V = (size_t)w.n[0] * w.n[1] * w.n[2];
        uint8_t *prob = malloc(V * K);
        net_infer(n, w.ct, w.n, prob);
        uint8_t *raw = malloc(V * K);   /* the soft CE is the training loss: on the raw probabilities; everything else on the prior-corrected ones */
        memcpy(raw, prob, V * K);
        ink_prior_fix(prob, V, ipi);
        const uint8_t *pi = prob + 2 * V;
        for (size_t v = 0; v < V; v++) {
            const int k = w.kind[v];
            if (k == T_OUT || !w.ct[v]) continue;
            s->mass += pi[v] / 255.0;
            if (k == T_VOID) s->vmass += pi[v] / 255.0, s->vn++;
            const double tp = w.soft && w.soft[v] ? (w.soft[v] - 1) / 254.0 : k == T_INK ? 1 : k == T_PAP ? 0 : -1;   /* the target's ink share; -1: none */
            if (tp >= 0) {
                const double qi = (raw[2 * V + v] ? raw[2 * V + v] : 0.5) / 255.0, qp = (raw[V + v] ? raw[V + v] : 0.5) / 255.0;
                const int lv = LEV[raw[2 * V + v] << 8 | raw[V + v]];
                s->pos[lv] += tp, s->neg[lv] += 1 - tp;
                if (tp_[lv] == 0 && tn[lv] == 0) tl[ntl++] = (uint16_t)lv;
                tp_[lv] += tp, tn[lv] += 1 - tp;
                s->ce += cw[T_INK] * tp * -log(qi) + cw[T_PAP] * (1 - tp) * -log(qp), s->cew += cw[T_INK] * tp + cw[T_PAP] * (1 - tp);
            }
            if (!w.ink || !w.dep || w.ink[v] == LABEL_UNK || !w.dep[v]) continue;
            const int b = (w.dep[v] - LABEL_DEP0 + 2 + 4 * 64) / 4 - 64 - DLO;
            if (b < 0 || b >= NB) continue;
            const int c = w.ink[v] == LABEL_INK;
            s->n[c][b]++, s->sum[c][b] += pi[v] / 255.0;
        }
        tile_pairs(tp_, tn, tl, ntl, &s->U, &s->PN);
        for (size_t i = 0; i < ntl; i++) tp_[tl[i]] = tn[tl[i]] = 0;
        free(prob), free(raw);
        win_free(&w);
    }
    free(tp_), free(tn), free(tl);
}

evalres eval_run(net *n, const data *d, int verbose)
{
    stats *s = malloc(sizeof *s);
    evalres r;
    run(n, d, s);
    score(s, &r);
    if (verbose) {
        printf("p_ink against the targets: AUC %.4f  AP %.4f  over %.1f ink and %.1f papyrus voxels pooled over %d tiles (a soft target counts by its probability); "
               "AUC over the pairs within one tile %.4f\n", r.auc, r.ap, r.npos, r.nneg, data_neval(d), r.auc_tile);
        printf("precision at the targets' ink fraction (%.4f %% of them) %.4f; weighted soft cross-entropy %.4f\n", 100 * r.npos / (r.npos + r.nneg), r.pfrac, r.ce);
        printf("void: %.0f voxels, mean p_ink %.4f, %.4f of the p_ink mass\n\n", s->vn, r.void_mean, r.void_mass);
        double nd = 0;
        for (int b = 0; b < NB; b++) nd += s->n[0][b] + s->n[1][b];
        if (nd > 0) printf("depth below the face (voxels)   ink: voxels  mean p_ink   no ink: voxels  mean p_ink\n");
        for (int b = 0; b < NB && nd > 0; b++)
            printf("%+4d                          %12.0f  %.4f      %12.0f  %.4f\n", b + DLO, s->n[1][b], s->n[1][b] ? s->sum[1][b] / s->n[1][b] : NAN,
                   s->n[0][b], s->n[0][b] ? s->sum[0][b] / s->n[0][b] : NAN);
    }
    free(s);
    return r;
}

static int cmd_eval(int argc, char **argv)
{
    const char *ck = nullptr, *cf = nullptr;
    int gpu = -1;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) goto usage;
        if (!strcmp(argv[i], "--ckpt")) ck = argv[i + 1];
        else if (!strcmp(argv[i], "--cfg")) cf = argv[i + 1];
        else if (!strcmp(argv[i], "--gpu")) gpu = atoi(argv[i + 1]);
        else goto usage;
    }
    if (!ck) goto usage;
    ckpt *k = ckpt_read(ck);
    if (!k) { fprintf(stderr, "eval: cannot read checkpoint %s\n", ck); return 1; }
    cfg *c = cf ? cfg_load(cf) : cfg_parse(ckpt_cfg(k));
    int n[3] = {WIN, WIN, WIN};
    const char *wk = ckpt_key(k, "window");
    if (wk) sscanf(wk, "%d %d %d", &n[0], &n[1], &n[2]);
    data *d = c ? data_open(c, n) : nullptr;
    net *m = d ? net_open_k(gpu, c->seed, c->rows) : nullptr;
    if (!m) return 1;
    net_opt(m, atoi(ckpt_key(k, "opt")));   /* the checkpoint's optimiser state has that kind's size */
    if (!data_neval(d)) { fprintf(stderr, "eval: this configuration has no `test` sample, so there is nothing to evaluate (add a line: sample PATH test)\n"); return 1; }
    net_load(m, k);
    eval_run(m, d, 1);
    net_close(m);
    data_close(d);
    cfg_free(c);
    ckpt_free(k);
    return 0;
usage:
    fprintf(stderr, "usage: ultra eval --ckpt CKPT [--cfg FILE] [--gpu G]\n");
    return 2;
}
ULTRA_CMD(eval, cmd_eval, "eval: --ckpt CKPT [--cfg FILE] [--gpu G]: AUC, AP, depth profile and void mass of p_ink on the cfg's test samples");

/* the scores of a known histogram: hard and soft counts give the same AUC when the soft ones are their expectation; the precision at the
   targets' ink fraction of a perfect, a useless and a half-right ranking */
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)
static int test_evalscore(void)
{
    stats *s = calloc(1, sizeof *s);
    evalres r;
    s->pos[200] = 10, s->neg[50] = 90;   /* perfect */
    score(s, &r);
    CHECK(fabs(r.auc - 1) < 1e-12 && fabs(r.pfrac - 1) < 1e-12 && fabs(r.ap - 1) < 1e-12 && r.npos == 10 && r.nneg == 90);
    memset(s, 0, sizeof *s);
    s->pos[100] = 10, s->neg[100] = 90;   /* one bin: no ranking */
    score(s, &r);
    CHECK(fabs(r.auc - 0.5) < 1e-12 && fabs(r.pfrac - 0.1) < 1e-12 && fabs(r.ap - 0.1) < 1e-12);   /* AP of no ranking: the ink fraction */
    memset(s, 0, sizeof *s);
    s->pos[200] = 5, s->neg[200] = 5, s->pos[10] = 5, s->neg[10] = 85;   /* the top 10 hold half the ink */
    score(s, &r);
    /* AP, a tied bin taken whole: half the ink at precision 5/10, the other half at 10/100 */
    CHECK(fabs(r.pfrac - 0.5) < 1e-12 && fabs(r.auc - (5 * (85 + 2.5) + 5 * 42.5) / 900) < 1e-12 && fabs(r.ap - (0.5 * 0.5 + 0.5 * 0.1)) < 1e-12);
    memset(s, 0, sizeof *s);
    for (int i = 0; i < 256; i++) s->pos[i] = 40 * i / 255.0, s->neg[i] = 40 * (1 - i / 255.0);   /* soft targets predicted exactly: p_ink = p */
    s->ce = 3, s->cew = 4;
    score(s, &r);
    printf("  evalscore: a net that predicts a uniform teacher's probability exactly: AUC %.4f (5/6), precision at the ink fraction %.4f (3/4), AP %.4f\n", r.auc, r.pfrac, r.ap);
    /* AP of the continuous case: precision above t is (1 + t) / 2, the ink's density 2t: AP = integral (1 + t) t dt = 5/6 */
    CHECK(fabs(r.auc - 5.0 / 6) < 2e-3 && fabs(r.pfrac - 0.75) < 2e-3 && fabs(r.ap - 5.0 / 6) < 2e-3 && fabs(r.ce - 0.75) < 1e-12 && fabs(r.npos - r.nneg) < 1e-9);
    free(s);
    return 0;
}
ULTRA_TEST(evalscore);

/* evalrank: the rank levels follow the prior-corrected p_ink at every prior (a / b order, equal ratios one level: (2, 4), (1, 2) and
   (0, 1) as 0.5 against 1); two voxels the corrected byte ties (p_ink 0.5 % and 0.6 %) get two levels. Within-tile pairs: two tiles each
   ranked perfectly, one a lot higher than the other: pooled AUC below 1, within-tile 1 */
static int test_evalrank(void)
{
    lev_init();
    int bad = 0;
    bad |= LEV[2 << 8 | 4] != LEV[1 << 8 | 2] || LEV[0 << 8 | 1] != LEV[1 << 8 | 2] || !(LEV[1 << 8 | 2] < LEV[1 << 8 | 1]) || !(LEV[0 << 8 | 255] < LEV[1 << 8 | 255]);
    /* every pair in order of p at a prior of 6 %: never a level against the order */
    const double r = 0.06 / 0.94;
    int64_t inv = 0;
    for (int x = 0; x < 4000; x++) {
        const int a = (x * 7919) % NL, b = (x * 104729 + 13) % NL;
        const double ia = a >> 8 ? a >> 8 : 0.5, pa = a & 255 ? a & 255 : 0.5, ib = b >> 8 ? b >> 8 : 0.5, pb = b & 255 ? b & 255 : 0.5;
        const double qa = r * ia / (r * ia + pa), qb = r * ib / (r * ib + pb);
        inv += (qa < qb && LEV[a] >= LEV[b]) || (qa > qb && LEV[a] <= LEV[b]);
    }
    const int tie = LEV[2 << 8 | 250] != LEV[3 << 8 | 250];   /* p_ink about 0.05 % and 0.07 % after the prior: one corrected byte, two levels */
    stats *s = calloc(1, sizeof *s);
    double *tp = calloc(NL, sizeof *tp), *tn = calloc(NL, sizeof *tn);
    uint16_t lv[4];
    for (int k = 0; k < 2; k++) {   /* tile k: ink at level 100 + 1000 k, papyrus at 50 + 1000 k */
        const int i = 100 + 1000 * k, p = 50 + 1000 * k;
        s->pos[i] += 10, s->neg[p] += 30, tp[i] = 10, tn[p] = 30, lv[0] = (uint16_t)i, lv[1] = (uint16_t)p;
        tile_pairs(tp, tn, lv, 2, &s->U, &s->PN);
        tp[i] = tn[p] = 0;
    }
    /* pooled: the second tile's papyrus (1050) above the first tile's ink (100): AUC (300 + 600) / 1200 = 0.75 */
    evalres e;
    score(s, &e);
    printf("  evalrank: %lld of 4000 pairs against the corrected order, the tie split %d; pooled AUC %.4f, within tiles %.4f\n", (long long)inv, tie, e.auc, e.auc_tile);
    bad |= inv != 0 || !tie || !(fabs(e.auc - 0.75) < 1e-12) || !(fabs(e.auc_tile - 1) < 1e-12);
    free(s), free(tp), free(tn);
    return bad;
}
ULTRA_TEST(evalrank);

/* prior correction: the model a loss with inverse-frequency class weights converges to on a synthetic stream (16 bins, true ink
   probability p_x from 1 % to 16 %, overall pi about 6.6 %): per bin the weighted maximum-likelihood q = w_i k / (w_i k + w_p (n - k))
   of the stream's counts (n draws, k ink), weights 1 / pi and 1 / (1 - pi) of the stream. It is off by the prior until ink_prior_fix;
   after it the u8 p_ink matches p_x to the counts' noise */
static int test_prior(void)
{
    enum { NB = 16 };
    double p[NB], k[NB] = {0}, n[NB] = {0}, nink = 0, nall = 0;
    for (int x = 0; x < NB; x++) p[x] = 1 / (1 + exp(-(-4.6 + 0.21 * x)));
    uint64_t r = 0x9e3779b97f4a7c15ull;
    for (int i = 0; i < 4000000; i++) {
        r = r * 6364136223846793005ull + 1442695040888963407ull;
        const int x = (int)(r >> 60);
        r = r * 6364136223846793005ull + 1442695040888963407ull;
        const int y = (double)(r >> 11) / 9007199254740992.0 < p[x];
        k[x] += y, n[x]++, nink += y, nall++;
    }
    const double pi = nink / nall, wi = 1 / pi, wp = 1 / (1 - pi);
    uint8_t prob[3 * NB];
    for (int x = 0; x < NB; x++) {
        const double q = wi * k[x] / (wi * k[x] + wp * (n[x] - k[x]));
        prob[x] = 0, prob[2 * NB + x] = (uint8_t)lrint(255 * q), prob[NB + x] = (uint8_t)(255 - prob[2 * NB + x]);
    }
    double e0 = 0, e1 = 0;
    for (int x = 0; x < NB; x++) e0 = fmax(e0, fabs(prob[2 * NB + x] / 255.0 - p[x]));
    ink_prior_fix(prob, NB, pi);
    for (int x = 0; x < NB; x++) e1 = fmax(e1, fabs(prob[2 * NB + x] / 255.0 - p[x]));
    printf("  prior: stream pi %.4f; max |p_ink - p| over 16 bins: %.3f before the correction, %.4f after (u8 step 0.0039)\n", pi, e0, e1);
    /* the table form against the per-voxel formula on every byte pair, two priors; and its time on a 256^3 window */
    enum { NP = 65536 };
    uint8_t *pp = malloc(3 * NP);
    int wrong = 0;
    for (int t = 0; t < 2; t++) {
        const double q = t ? 0.03 : 0.4, rr = q / (1 - q);
        for (int v = 0; v < NP; v++) pp[v] = 0, pp[2 * NP + v] = (uint8_t)(v >> 8), pp[NP + v] = (uint8_t)v;
        ink_prior_fix(pp, NP, q);
        for (int v = 0; v < NP; v++) {
            const int i = v >> 8, pq = v & 255;
            const double a = i ? i : 0.5, b = pq ? pq : 0.5, m = (double)i + pq, o = rr * a / b, ni = m * o / (1 + o);
            /* rounded, then clamped to 0 .. 255 (i + p reaches 510: a wrapping (uint8_t) cast would turn a saturated 256 into 0) */
            const long ri = lrint(ni), rp = lrint(m - ni);
            wrong += pp[2 * NP + v] != (ri > 255 ? 255 : ri < 0 ? 0 : ri) || pp[NP + v] != (rp > 255 ? 255 : rp < 0 ? 0 : rp);
        }
    }
    free(pp);
    const size_t V = (size_t)256 * 256 * 256;
    uint8_t *w = malloc(3 * V);
    for (size_t v = 0; v < 3 * V; v++) w[v] = (uint8_t)(v * 2654435761u >> 24);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    ink_prior_fix(w, V, 0.1);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    free(w);
    printf("  prior table: %d of %d byte pairs differ from the formula; 256^3 window in %.1f ms\n", wrong, 2 * NP, (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6);
    return e0 < 0.2 || e1 > 0.006 || wrong;
}
ULTRA_TEST(prior);

/* the eval command end to end (rev2-tests G3): a synthetic pair store, a checkpoint of an untrained CPU net with the cfg inside it;
   `ultra eval --ckpt` scores its test sample (exit 0); a --cfg without a test sample exits 1 with its message; a missing checkpoint 1;
   an unknown flag 2 */
#include <ftw.h>
#include <stdio.h>
#include <unistd.h>
static int ev_rm(const char *p, const struct stat *s, int t, struct FTW *f) { (void)s, (void)t, (void)f; return remove(p), 0; }
static int test_evalcli(void)
{
    char d[96], ck[128], cf[128], text[512];
    snprintf(d, sizeof d, "/tmp/ultra_test_evalcli.%d.zarr", (int)getpid());
    snprintf(ck, sizeof ck, "/tmp/ultra_test_evalcli.%d.ckpt", (int)getpid());
    snprintf(cf, sizeof cf, "/tmp/ultra_test_evalcli.%d.cfg", (int)getpid());
    CHECK(!data_synth_pair(d, "PHercParis4/volumes/20260411134726-2.400um", 0, 1));
    snprintf(text, sizeof text, "sample %s train 32 64\nsample %s test 32 64\nseed 3\neval_tiles 2\nloaders 1\n", d, d);
    cfg *c = cfg_parse(text);
    net *m = c ? net_open_k(-1, c->seed, c->rows) : nullptr;
    CHECK(m);
    ckpt *k = ckpt_new();
    const size_t hl = strlen(text) + 128;
    k->header = malloc(hl);
    snprintf(k->header, hl, "step 0\nseed 3\nopt %d\nwindow 32 32 32\ncfg\n%s", c->opt, text);
    net_save(m, k);
    net_close(m);
    const int wr = ckpt_write(k, ck);
    ckpt_free(k), cfg_free(c);
    CHECK(!wr);
    FILE *f = fopen(cf, "w");
    CHECK(f);
    fprintf(f, "sample %s train 32 64\nseed 3\n", d);
    fclose(f);
    char *a0[] = {"eval", "--ckpt", ck, nullptr}, *a1[] = {"eval", "--ckpt", ck, "--cfg", cf, nullptr}, *a2[] = {"eval", "--ckpt", "/nonexistent.ckpt", nullptr},
         *a3[] = {"eval", "--ckpt", ck, "--frob", "1", nullptr};
    const int r0 = cmd_eval(3, a0), r1 = cmd_eval(5, a1), r2 = cmd_eval(3, a2), r3 = cmd_eval(5, a3);
    printf("  evalcli: the checkpoint's own cfg rc %d (0), a cfg without a test sample rc %d (1), no checkpoint rc %d (1), an unknown flag rc %d (2)\n", r0, r1,
           r2, r3);
    remove(ck), remove(cf);
    nftw(d, ev_rm, 16, FTW_DEPTH | FTW_PHYS);
    for (int t = 0; t < 2; t++) {   /* the loaders' sampler tables beside the store */
        char sp[128];
        snprintf(sp, sizeof sp, "/tmp/ultra_test_evalcli.%d.%ssampler", (int)getpid(), t ? "test." : "");
        remove(sp);
    }
    CHECK(r0 == 0 && r1 == 1 && r2 == 1 && r3 == 2);
    return 0;
}
ULTRA_TEST(evalcli);

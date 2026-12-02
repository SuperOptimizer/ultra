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
#include <string.h>

enum { K = 3, DLO = -6, DHI = 12, NB = DHI - DLO + 1 };   /* classes (NETSPEC 4); depth bins in whole voxels from the face, as ultra audit */
typedef struct { double pos[256], neg[256], n[2][NB], sum[2][NB], vmass, vn, mass, ce, cew; } stats;   /* [0] no ink, [1] ink */

static void score(const stats *s, evalres *r)
{
    double P = 0, N = 0;
    for (int i = 0; i < 256; i++) P += s->pos[i], N += s->neg[i];
    *r = (evalres){.auc = NAN, .ap = NAN, .pfrac = NAN, .ce = s->cew > 0 ? s->ce / s->cew : NAN, .npos = P, .nneg = N, .void_mass = s->mass > 0 ? s->vmass / s->mass : NAN, .void_mean = s->vn ? s->vmass / s->vn : NAN};
    if (P <= 0 || N <= 0) return;
    double below = 0, auc = 0, tp = 0, fp = 0, ap = 0;
    for (int i = 0; i < 256; i++) auc += s->pos[i] * (below + 0.5 * s->neg[i]), below += s->neg[i];
    for (int i = 255; i >= 0; i--) {
        tp += s->pos[i], fp += s->neg[i];
        if (s->pos[i] > 0) ap += s->pos[i] / P * tp / (tp + fp);
    }
    r->auc = auc / (P * N);
    r->ap = ap;
    double take = P, got = 0;   /* the P highest-ranked voxels (a share of the last bin): the ink mass among them over P */
    for (int i = 255; i >= 0 && take > 0; i--) {
        const double c = s->pos[i] + s->neg[i], f = c > take ? take / c : 1;
        got += f * s->pos[i], take -= f * c;
    }
    r->pfrac = got / P;
}

static void run(net *n, const data *d, stats *s)
{
    memset(s, 0, sizeof *s);
    const double *cw = data_class_weight(d);
    for (int e = 0; e < data_neval(d); e++) {
        win w = {};
        data_eval(d, e, &w);
        const size_t V = (size_t)w.n[0] * w.n[1] * w.n[2];
        uint8_t *prob = malloc(V * K);
        net_infer(n, w.ct, w.n, prob);
        const uint8_t *pi = prob + 2 * V;
        for (size_t v = 0; v < V; v++) {
            const int k = w.kind[v];
            if (k == T_OUT || !w.ct[v]) continue;
            s->mass += pi[v] / 255.0;
            if (k == T_VOID) s->vmass += pi[v] / 255.0, s->vn++;
            const double tp = w.soft && w.soft[v] ? (w.soft[v] - 1) / 254.0 : k == T_INK ? 1 : k == T_PAP ? 0 : -1;   /* the target's ink share; -1: none */
            if (tp >= 0) {
                const double qi = (pi[v] ? pi[v] : 0.5) / 255.0, qp = (prob[V + v] ? prob[V + v] : 0.5) / 255.0;
                s->pos[pi[v]] += tp, s->neg[pi[v]] += 1 - tp;
                s->ce += cw[T_INK] * tp * -log(qi) + cw[T_PAP] * (1 - tp) * -log(qp), s->cew += cw[T_INK] * tp + cw[T_PAP] * (1 - tp);
            }
            if (!w.ink || !w.dep || w.ink[v] == LABEL_UNK || !w.dep[v]) continue;
            const int b = (w.dep[v] - LABEL_DEP0 + 2 + 4 * 64) / 4 - 64 - DLO;
            if (b < 0 || b >= NB) continue;
            const int c = w.ink[v] == LABEL_INK;
            s->n[c][b]++, s->sum[c][b] += pi[v] / 255.0;
        }
        free(prob);
        win_free(&w);
    }
}

evalres eval_run(net *n, const data *d, int verbose)
{
    stats *s = malloc(sizeof *s);
    evalres r;
    run(n, d, s);
    score(s, &r);
    if (verbose) {
        printf("p_ink against the targets: AUC %.4f  AP %.4f  over %.1f ink and %.1f papyrus voxels (%d tiles; a soft target counts by its probability)\n", r.auc, r.ap, r.npos, r.nneg, data_neval(d));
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
    CHECK(fabs(r.auc - 1) < 1e-12 && fabs(r.pfrac - 1) < 1e-12 && r.npos == 10 && r.nneg == 90);
    memset(s, 0, sizeof *s);
    s->pos[100] = 10, s->neg[100] = 90;   /* one bin: no ranking */
    score(s, &r);
    CHECK(fabs(r.auc - 0.5) < 1e-12 && fabs(r.pfrac - 0.1) < 1e-12);
    memset(s, 0, sizeof *s);
    s->pos[200] = 5, s->neg[200] = 5, s->pos[10] = 5, s->neg[10] = 85;   /* the top 10 hold half the ink */
    score(s, &r);
    CHECK(fabs(r.pfrac - 0.5) < 1e-12 && fabs(r.auc - (5 * (85 + 2.5) + 5 * 42.5) / 900) < 1e-12);
    memset(s, 0, sizeof *s);
    for (int i = 0; i < 256; i++) s->pos[i] = 40 * i / 255.0, s->neg[i] = 40 * (1 - i / 255.0);   /* soft targets predicted exactly: p_ink = p */
    s->ce = 3, s->cew = 4;
    score(s, &r);
    printf("  evalscore: a net that predicts a uniform teacher's probability exactly: AUC %.4f (5/6), precision at the ink fraction %.4f (3/4), AP %.4f\n", r.auc, r.pfrac, r.ap);
    CHECK(fabs(r.auc - 5.0 / 6) < 2e-3 && fabs(r.pfrac - 0.75) < 2e-3 && fabs(r.ce - 0.75) < 1e-12 && fabs(r.npos - r.nneg) < 1e-9);
    free(s);
    return 0;
}
ULTRA_TEST(evalscore);

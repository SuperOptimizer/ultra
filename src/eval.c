/* Evaluation on the cfg's test samples (NETSPEC 8): voxel AUC / AP of p_ink, ink against papyrus in the labelled band; the
   depth profile of p_ink under ink and no-ink labels; the p_ink mass in void. */
#include "data.h"
#include "label.h"
#include <math.h>
#include "fp.h"
#include <stdlib.h>
#include <string.h>

enum { K = 3, DLO = -6, DHI = 12, NB = DHI - DLO + 1 };   /* classes (NETSPEC 4); depth bins in whole voxels from the face, as ultra audit */
typedef struct { double pos[256], neg[256], n[2][NB], sum[2][NB], vmass, vn, mass; } stats;   /* [0] no ink, [1] ink */

static void score(const stats *s, evalres *r)
{
    double P = 0, N = 0;
    for (int i = 0; i < 256; i++) P += s->pos[i], N += s->neg[i];
    *r = (evalres){.auc = NAN, .ap = NAN, .npos = P, .nneg = N, .void_mass = s->mass > 0 ? s->vmass / s->mass : NAN, .void_mean = s->vn ? s->vmass / s->vn : NAN};
    if (P <= 0 || N <= 0) return;
    double below = 0, auc = 0, tp = 0, fp = 0, ap = 0;
    for (int i = 0; i < 256; i++) auc += s->pos[i] * (below + 0.5 * s->neg[i]), below += s->neg[i];
    for (int i = 255; i >= 0; i--) {
        tp += s->pos[i], fp += s->neg[i];
        if (s->pos[i] > 0) ap += s->pos[i] / P * tp / (tp + fp);
    }
    r->auc = auc / (P * N);
    r->ap = ap;
}

static void run(net *n, const data *d, stats *s)
{
    memset(s, 0, sizeof *s);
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
            if (k == T_INK) s->pos[pi[v]]++;
            if (k == T_PAP) s->neg[pi[v]]++;
            if (w.ink[v] == LABEL_UNK || !w.dep[v]) continue;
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
        printf("p_ink in the labelled band: AUC %.4f  AP %.4f  over %.0f ink and %.0f papyrus voxels (%d tiles)\n", r.auc, r.ap, r.npos, r.nneg, data_neval(d));
        printf("void: %.0f voxels, mean p_ink %.4f, %.4f of the p_ink mass\n\n", s->vn, r.void_mean, r.void_mass);
        printf("depth below the face (voxels)   ink: voxels  mean p_ink   no ink: voxels  mean p_ink\n");
        for (int b = 0; b < NB; b++)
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

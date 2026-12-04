/* `ultra vram`: device memory of the GPU net's layouts per buffer (no GPU needed) */
#include "net_gpu.h"
#include "ultra.h"
#include "gplan.h"
#include "ssl_head.h"
#include "ssl_head_k.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
static int cmd_vram(int argc, char **argv)
{
    const char *pol = nullptr;
    int n[3] = {256, 256, 256}, train = 1, taps = 0, K = 3, lev = -1, keep = -1, dump = -1;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--win")) n[0] = n[1] = n[2] = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--n")) sscanf(argv[i + 1], "%d,%d,%d", &n[0], &n[1], &n[2]);
        else if (!strcmp(argv[i], "--train")) train = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--taps")) taps = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--rows")) K = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--lev")) lev = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--keep")) keep = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--dump")) dump = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--pol")) pol = argv[i + 1];
    }
    ref *r = ref_open_k(REF_FP4, 1, 1, K);
    printf("arena of the call (gnet_bytes_call, default policy): %.3f GB, %.2f B/voxel\n", gnet_bytes_call(r, n, train, lev, taps, keep >= 0 ? keep : train ? 0 : 0x3f) * 1e-9,
           gnet_bytes_call(r, n, train, lev, taps, keep >= 0 ? keep : train ? 0 : 0x3f) / ((double)n[0] * n[1] * n[2]));
    const double V = (double)n[0] * n[1] * n[2];
    gp_call c = {{n[0], n[1], n[2]}, train, lev, train ? taps : 0, keep >= 0 ? keep : train ? taps | (lev > 0 ? 1 << lev : 0) : 0x3f, K};
    static gp_pol rung[GP_RUNGS];
    static gplan P;
    int nr = gplan_ladder(r, &c, nullptr, rung, GP_RUNGS);
    if (pol) {   /* one policy: conv indices, ONCE, or EACH with a trailing '*' */
        memset(rung, 0, sizeof rung[0]);
        for (const char *q = pol; *q;) {
            char *e;
            const long i = strtol(q, &e, 10);
            if (e == q) break;
            if (*e == 's') { rung[0].split[i] = 1; q = e + 1; if (*q == ',') q++; continue; }   /* "0s": split d_0a's backward-data */
            rung[0].a[i] = *e == '*' ? GP_EACH : *e == 'h' ? GP_HOST : GP_ONCE;
            q = e + (*e == '*' || *e == 'h');
            if (*q == ',') q++;
        }
        nr = 1;
        dump = dump < 0 ? -1 : 0;
    }
    double fw = 0;
    for (int i = 0; i < REF_NCONV; i++) fw += 27.0 * r->cv[i].ci * r->cv[i].co / (double)((size_t)1 << 3 * r->cv[i].lev);
    printf("plan (liveness + recompute ladder), %s lev %d taps %#x keep %#x: forward %.0f kMAC/voxel\n", train ? "train" : "infer", lev, c.taps, c.keep, fw * 1e-3);
    for (int k = 0; k < nr; k++) {
        gplan_make(&P, r, &c, &rung[k]);
        printf("  rung %d: %.3f GB, %.2f B/voxel (live %.2f at op %d); recompute %.1f kMAC/voxel (%.1f %% of a forward); model +%.0f ms at this size on the 5060 Ti; dropped:", k, P.peak * 1e-9, P.peak / V, P.live / V, P.tlive, P.cost * 1e-3, 100 * P.cost / fw, gplan_time(&P, r, nullptr) * V * 1e-6);
        for (int i = 0; i < REF_HEAD; i++) if (rung[k].a[i]) printf(" %d%s", i, rung[k].a[i] == GP_EACH ? "*" : rung[k].a[i] == GP_HOST ? "h" : "");
        for (int l = 0; l < 5; l++) if (rung[k].split[l]) printf(" %ds", l);
        if (P.host) printf("; host %.2f GB, moved %.2f GB each way", P.host * 1e-9, P.hmove * 1e-9);
        printf("\n");
        if (k == dump) {
            for (int o = 0; o < P.no; o++) {
                const gp_op *q = &P.op[o];
                printf("    op %3d %d conv %2d in", o, q->op, q->i);
                for (int a = 0; a < 8; a++) if (q->in[a] >= 0) printf(" %s%d@%.1f", gplan_kind(P.in[q->in[a]].k), P.in[q->in[a]].i, P.in[q->in[a]].off / V);
                printf(" out");
                for (int a = 0; a < 8; a++) if (q->out[a] >= 0) printf(" %s%d@%.1f+%.1f", gplan_kind(P.in[q->out[a]].k), P.in[q->out[a]].i, P.in[q->out[a]].off / V, P.in[q->out[a]].bytes / V);
                printf("\n");
            }
        }
    }
    printf("gnet_obytes(kind 2) %.3f GB (opt_map 2, orc: %.3f GB)\n", gnet_obytes(r, 2, OM_QUINTIC) * 1e-9, gnet_obytes(r, 2, OM_ORC) * 1e-9);
    ssl_cfg sc = ssl_defaults();
    printf("ssl heads (sslg_bytes, defaults: kg %d kd %d max_row %d dq %d): %.3f GB\n", sc.kg, sc.kd, sc.max_row, sc.dq, sslg_bytes(&sc) * 1e-9);
    sc.dq = 0;
    printf("  without the dense queue: %.3f GB\n", sslg_bytes(&sc) * 1e-9);
    ref_close(r);
    return 0;
}
ULTRA_CMD(vram, cmd_vram, "vram [--win N | --n z,y,x] [--train 0|1] [--taps 40] [--rows K]: device bytes per buffer of the GPU net's layout");

/* gplan's invariants on several windows, call kinds and every rung of the ladder: each op reads instances written before it and of the
   tensor the network needs there; instances alive at the same time never share bytes; the peak is at least the bytes alive at any op;
   rungs do not grow the peak; inference and stopped forwards run no head where they should not */
static int ck_plan(const ref *r, const gplan *P, const char *what)
{
    int bad = 0;
    for (int k = 0; k < P->no && bad < 5; k++) {
        const gp_op *o = &P->op[k];
        for (int a = 0; a < 8; a++) {
            if (o->in[a] >= 0 && P->in[o->in[a]].t0 >= k) { printf("  %s: op %d reads instance %d before it is written\n", what, k, o->in[a]); bad++; }
            if (o->out[a] >= 0 && P->in[o->out[a]].t0 != k) { printf("  %s: op %d writes instance %d born at %d\n", what, k, o->out[a], P->in[o->out[a]].t0); bad++; }
        }
        if (o->op == GO_FWD && o->i < REF_HEAD) {
            const refcv *c = &r->cv[o->i];
            const gp_inst *u = &P->in[o->in[0]];
            const int ok = c->src < 0 ? u->k == GT_X : c->kind == RK_EA ? u->k == GT_FOLD && u->i == c->l
                         : c->kind == RK_DA ? u->k == GT_UU && u->i == c->l && P->in[o->in[1]].k == GT_A && P->in[o->in[1]].i == 2 * c->l + 1
                         : u->k == GT_A && u->i == c->src;
            const int okr = c->kind != RK_RB || (P->in[o->in[2]].k == GT_A && P->in[o->in[2]].i == r->cv[o->i - 1].src);
            if (!ok || !okr) { printf("  %s: op %d (conv %d) reads the wrong tensor\n", what, k, o->i); bad++; }
        }
        if (o->op == GO_BWD || o->op == GO_WG) {
            const gp_inst *gy = &P->in[o->in[0]];
            const int ok = o->i == REF_HEAD ? gy->k == GT_GZ : gy->k == GT_TG || (gy->k == GT_G && gy->i == o->i);
            if (!ok) { printf("  %s: op %d (conv %d) reads the wrong gradient (%s %d)\n", what, k, o->i, gplan_kind(gy->k), gy->i); bad++; }
        }
    }
    size_t live = 0;
    for (int a = 0; a < P->ni; a++) {
        const gp_inst *x = &P->in[a];
        if (x->off + x->bytes > P->peak) { printf("  %s: instance %d beyond the peak\n", what, a); bad++; }
        for (int b = a + 1; b < P->ni && bad < 5; b++) {
            const gp_inst *y = &P->in[b];
            if (x->t0 <= y->t1 && y->t0 <= x->t1 && x->off < y->off + y->bytes && y->off < x->off + x->bytes) {
                printf("  %s: instances %d (%s %d) and %d (%s %d) alive together share bytes\n", what, a, gplan_kind(x->k), x->i, b, gplan_kind(y->k), y->i);
                bad++;
            }
        }
    }
    for (int k = 0; k < P->no; k++) {
        size_t b = 0;
        for (int a = 0; a < P->ni; a++) if (P->in[a].t0 <= k && k <= P->in[a].t1) b += P->in[a].bytes;
        if (b > live) live = b;
    }
    if (live > P->peak || live != P->live) { printf("  %s: live %zu, peak %zu, recorded %zu\n", what, live, P->peak, P->live); bad++; }
    return bad;
}
static int test_gplan(void)
{
    ref *r = ref_open_k(REF_FP4, 1, 1, 19);
    static gplan P;
    static gp_pol rung[GP_RUNGS];
    const int sh[][3] = {{64, 64, 64}, {96, 64, 160}, {256, 256, 256}, {224, 224, 736}, {96, 96, 4064}};
    const struct { int train, lev, taps, keep; const char *nm; } ck[] = {
        {1, -1, 0, 0, "train"}, {1, -1, 0x28, 0x28, "train taps"}, {1, 5, 0x28, 0x28, "stop 5"}, {1, 3, 0x28, 0x28, "stop 3"},
        {0, -1, 0, 0x3f, "infer"}, {0, -1, 0, 0, "infer keep 0"}, {0, 3, 0, 0x3f, "teacher 3"}};
    int bad = 0;
    for (size_t s = 0; s < sizeof sh / sizeof *sh; s++)
        for (size_t k = 0; k < sizeof ck / sizeof *ck; k++) {
            const gp_call c = {{sh[s][0], sh[s][1], sh[s][2]}, ck[k].train, ck[k].lev, ck[k].taps, ck[k].keep, 19};
            const int nr = gplan_ladder(r, &c, nullptr, rung, GP_RUNGS);
            size_t prev = SIZE_MAX;
            char what[128];
            for (int q = 0; q < nr; q++) {
                snprintf(what, sizeof what, "%dx%dx%d %s rung %d", sh[s][0], sh[s][1], sh[s][2], ck[k].nm, q);
                if (gplan_make(&P, r, &c, &rung[q])) { printf("  %s: no plan\n", what); bad++; continue; }
                bad += ck_plan(r, &P, what);
                if (P.peak > prev) { printf("  %s: peak %zu above the rung before (%zu)\n", what, P.peak, prev); bad++; }
                prev = P.peak;
                int heads = 0, tops = 0;
                for (int o = 0; o < P.no; o++) heads += P.op[o].op == GO_FWD && P.op[o].i == REF_HEAD, tops += P.op[o].op == GO_FWD && o > P.bound;
                if (heads != (ck[k].lev < 0)) { printf("  %s: %d head convs\n", what, heads); bad++; }
                if (!ck[k].train && tops) { printf("  %s: an inference plan runs convs after its end\n", what); bad++; }
                for (int l = 0; l < 6; l++)
                    if ((ck[k].keep >> l & 1) && ref_tap(r, l) <= (ck[k].lev < 0 ? REF_HEAD : ref_tap(r, ck[k].lev)) && P.tap[l] < 0) {
                        printf("  %s: level %d is not kept\n", what, l);
                        bad++;
                    }
            }
            if (s == 2) printf("  256^3 %-13s %d rungs, last %.1f B/voxel\n", ck[k].nm, nr, P.peak / (256.0 * 256 * 256));
        }
    ref_close(r);
    printf("  %s\n", bad ? "FAIL" : "plans consistent");
    return bad != 0;
}
ULTRA_TEST(gplan);

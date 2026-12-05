/* Learning-quality metrics of the self-distillation run (ssl_watch.h has what and why). */
#include "ssl_watch.h"
#include "ssl_head.h"
#include "ssl_head_k.h"
#include "ssl_data.h"
#include "net_gpu.h"
#include "probe.h"
#include "equal.h"
#include "feat.h"
#include "zarr.h"
#include "fill.h"
#include "gpu.h"
#include "mon.h"
#include "actstat.h"
#include "ssl_ln.h"
#include "intro.h"
#include "fp.h"
#include "ultra.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <ftw.h>
#include <sys/stat.h>
#include <unistd.h>

enum { DENSE_PER_CROP = 16, MAXB = 256, FEATW = PROBE_NC - 2 /* the taps' columns of a row */ };
/* the single-tensor arms logged beside "all" (monitor-2: "all" fits many deep columns on few boxes and scores below d0 alone) */
enum { NAV = 3 };
static const int ARMS[NAV] = {PROBE_D0, PROBE_D3, PROBE_BOTTLENECK};
static const char *const ARMKEY[NAV][2] = {{"q.ink_auc_d0", "q.ink_auc_d0_se"}, {"q.ink_auc_d3", "q.ink_auc_d3_se"}, {"q.ink_auc_bb", "q.ink_auc_bb_se"}};
static const double WALL_SHARE = 0.05;   /* the lead's budget for the probe: at most 5 % of wall time */

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static uint64_t mix(uint64_t z)
{
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

typedef struct {                 /* one probe box set on one scan */
    int nb, side, margin, pb, ntap;  /* pb: voxels drawn per box (stride of pt); ntap: the taps read (feat.h order; 2: the bottleneck and d_3, not d_0) */
    int64_t (*lo)[3];
    uint8_t **ct, **tg;          /* side^3 each, read once */
    int *np;                     /* voxels drawn per box */
    int (*pt)[3];                /* [nb * per_box] */
    float *X, *t, *e;            /* rows [sum np][PROBE_NC], ink targets, edge targets */
    int *blk;
    size_t N;
} pset;

struct sslw {
    int every, draws, w_sd;
    gnet *g;
    ssl *s;
    ssld_src *S;
    mon *m;
    /* held set: global teacher inputs, their volume and scroll class */
    int nh, *hn, *hvol, *hcls, *hgrp, ncls;
    uint8_t **hct;
    /* device scratch */
    float *dtap;
    uint8_t *dmk;
    size_t ntap, nmk;
    float *htap, *htap3;
    uint8_t *hmk, *prob;
    /* the probe */
    int probe, per_box, margin;
    pset fit, test, x137;
    pset efit, etest;            /* the edge probe's own boxes (spec edge_fit / edge_test) at edge margin; none: the ink boxes */
    int emargin;                 /* the edge probe's margin (voxels) */
    double ectrl[2];             /* the untrained net's edge AUC and SE at that margin and on those boxes (spec edge_ctrl, edge_ctrl_se) */
    int ectrl_on;
    float *ftap[NET_FEATS];      /* (unused since the gather) */
    int32_t *dcell;              /* device: the cells of one box's points; the gathered values; and their host copies */
    float *dfeat, *hfeat, *ffeat;
    int last_probe, N;           /* step of the last probe; probe every N steps (0: not measured yet) */
    double t_probe, pv[11];   /* the last probe's values in PKEYS order up to q.edge_auc_se, then the seconds */
    double av[NAV][2];        /* the last probe's per-arm AUCs and SEs (ARMS) */
    double dv[2][2];          /* the paired change of arms all, d0 against the previous probe record and its SE (NaN: none) */
    double *loo[2], *ploo[2]; /* delete-one-box AUCs of arms all, d0 on the 78 keV test boxes: this probe's and the previous one's */
    int have_prev;
    double pfull[2];          /* the previous probe's full AUC of arms all, d0 */
    int pstep;                   /* the step of a probe computed but not yet written (-1: none) */
    int pdone;                   /* the step of the last probe computed (-1: none); its values stay in pv */
    int last_step, last_q;
    float *zprev;                /* the teacher's global unit embeddings of the held set at the previous q read (staleness) */
    int zprev_step;
    double last_wall;
    /* per source: sums and counts per volume and kind */
    int nvol;
    double *ss[SSLW_NK], *sn[SSLW_NK];
    /* kind act: the student's activation statistics on ACT_CROPS held crops, and a random initialisation's on the same crops */
    double aref[3][REF_HEAD];    /* rms, positive share, effective rank of the random initialisation (NaN: not measured) */
    float *hP;                   /* host copy of the student's masters */
    double *dacc;                /* device accumulators, conv i at aoff[i] */
    size_t aoff[REF_HEAD + 1];
};
/* ---------------- RankMe ---------------- */
/* eigenvalues of the symmetric d x d matrix A (destroyed) by cyclic Jacobi */
static void jacobi(double *A, int d, double *ev)
{
    for (int sweep = 0; sweep < 64; sweep++) {
        double off = 0, tot = 0;
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++) {
                const double a2 = A[(size_t)i * d + j] * A[(size_t)i * d + j];
                if (i == j) tot += a2;
                else off += a2;
            }
        if (off <= 1e-22 * (tot + off)) break;
        for (int p = 0; p < d - 1; p++)
            for (int q = p + 1; q < d; q++) {
                const double apq = A[(size_t)p * d + q];
                if (fabs(apq) < 1e-300) continue;
                const double th = (A[(size_t)q * d + q] - A[(size_t)p * d + p]) / (2 * apq);
                const double t = (th >= 0 ? 1 : -1) / (fabs(th) + sqrt(th * th + 1)), c = 1 / sqrt(t * t + 1), s = t * c;
                for (int k = 0; k < d; k++) {   /* columns p, q */
                    const double akp = A[(size_t)k * d + p], akq = A[(size_t)k * d + q];
                    A[(size_t)k * d + p] = c * akp - s * akq, A[(size_t)k * d + q] = s * akp + c * akq;
                }
                for (int k = 0; k < d; k++) {   /* rows p, q */
                    const double apk = A[(size_t)p * d + k], aqk = A[(size_t)q * d + k];
                    A[(size_t)p * d + k] = c * apk - s * aqk, A[(size_t)q * d + k] = s * apk + c * aqk;
                }
            }
    }
    for (int i = 0; i < d; i++) ev[i] = A[(size_t)i * d + i];
}
double sslw_rankme(const float *z, int n, int d)
{
    if (n < 1 || d < 1) return NAN;
    /* the singular values of Z [n][d] are the square roots of the eigenvalues of the smaller Gram matrix */
    const int m = n < d ? n : d;
    double *A = calloc((size_t)m * m, 8), *ev = malloc((size_t)m * 8);
    if (n >= d) {
        for (int i = 0; i < n; i++)
            for (int a = 0; a < d; a++) {
                const double za = z[(size_t)i * d + a];
                for (int b = a; b < d; b++) A[(size_t)a * d + b] += za * z[(size_t)i * d + b];
            }
    } else
        for (int i = 0; i < n; i++)
            for (int j = i; j < n; j++) {
                double s = 0;
                for (int a = 0; a < d; a++) s += (double)z[(size_t)i * d + a] * z[(size_t)j * d + a];
                A[(size_t)i * m + j] = s;
            }
    for (int a = 0; a < m; a++) for (int b = 0; b < a; b++) A[(size_t)a * m + b] = A[(size_t)b * m + a];
    jacobi(A, m, ev);
    double S = 0, H = 0;
    for (int k = 0; k < m; k++) S += (ev[k] = sqrt(ev[k] > 0 ? ev[k] : 0));
    if (!(S > 0)) { free(A); free(ev); return NAN; }
    for (int k = 0; k < m; k++) {
        const double p = ev[k] / S + 1e-7;   /* Garrido et al.'s epsilon */
        H -= p * log(p);
    }
    free(A); free(ev);
    return exp(H);
}

/* ---------------- device scratch ---------------- */
static void need(sslw *w, size_t tapb, size_t mkb)
{
    if (tapb > w->ntap) {
        if (w->dtap) GPU_CK(cudaFree(w->dtap));
        GPU_CK(cudaMalloc((void **)&w->dtap, tapb));
        free(w->htap);
        w->htap = malloc(tapb);
        w->ntap = tapb;
    }
    if (mkb > w->nmk) {
        if (w->dmk) GPU_CK(cudaFree(w->dmk));
        GPU_CK(cudaMalloc((void **)&w->dmk, mkb));
        free(w->hmk);
        w->hmk = malloc(mkb);
        w->nmk = mkb;
    }
}
static void grid(const int n[3], int l, int m[3]) { for (int a = 0; a < 3; a++) m[a] = n[a] >> l; }
static size_t vol(const int m[3]) { return (size_t)m[0] * m[1] * m[2]; }

/* ---------------- the probe's boxes ---------------- */
static int kv(const char *spec, const char *key, char *val, size_t n)
{
    FILE *f = fopen(spec, "r");
    if (!f) return -1;
    char line[4096];
    int found = 0;
    const size_t kl = strlen(key);
    while (!found && fgets(line, sizeof line, f)) {
        if (strncmp(line, key, kl) || (line[kl] != ' ' && line[kl] != '\t')) continue;
        char *v = line + kl;
        while (*v == ' ' || *v == '\t') v++;
        v[strcspn(v, "\r\n")] = 0;
        snprintf(val, n, "%s", v);
        found = 1;
    }
    fclose(f);
    return found ? 0 : -1;
}
static int kvi(const char *spec, const char *key, int def)
{
    char v[64];
    return kv(spec, key, v, sizeof v) ? def : atoi(v);
}
/* box origins of an ultra probe box file; *side from its header */
static int read_boxes(const char *path, int64_t (*lo)[3], int max, int *side)
{
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); return -1; }
    char line[4096];
    int n = 0;
    *side = 0;
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#') {
            const char *s = strstr(line, "side ");
            if (s) *side = atoi(s + 5);
            continue;
        }
        long long z, y, x;
        if (sscanf(line, "%lld %lld %lld", &z, &y, &x) == 3 && n < max) lo[n][0] = z, lo[n][1] = y, lo[n][2] = x, n++;
    }
    fclose(f);
    return n;
}
/* the name ssl_data's vol_look gives a scan in the equalisation table: SCROLL__ID-UMum, from an array path .../SCROLL/[volumes/]ID-UMum-...zarr/L
   (the zarr name carries the level-0 voxel size); 0 ok */
static int scan_name(const char *ct, char *out, size_t n)
{
    char b[1024];
    snprintf(b, sizeof b, "%s", ct);
    char *z = strstr(b, ".zarr");
    if (!z) return -1;
    *z = 0;
    char *nm = strrchr(b, '/');
    if (!nm) return -1;
    *nm++ = 0;
    char *sc = strrchr(b, '/');
    if (sc && !strcmp(sc + 1, "volumes")) { *sc = 0; sc = strrchr(b, '/'); }
    sc = sc ? sc + 1 : b;
    const char *um = strstr(nm, "um");
    const char *dash = strchr(nm, '-');
    if (!um || !dash || dash > um) return -1;
    snprintf(out, n, "%s__%.*s", sc, (int)(um + 2 - nm), nm);
    return 0;
}
/* the box of side w at lo equalised with e as training does it: the transform reads R voxels of context on each side (unknown, 0, outside
   the array), so the box is read again with that margin, zfilled, filtered, and its centre kept in out (w^3). 0 ok */
static int eq_box(zarr *zc, const eq_filter *e, int R, const int64_t lo[3], int w, uint8_t *out)
{
    const int W = w + 2 * R, nW[3] = {W, W, W};
    const int64_t *sh = zarr_shape(zc);
    int64_t a[3], c[3];
    for (int k = 0; k < 3; k++) a[k] = lo[k] - R < 0 ? 0 : lo[k] - R, c[k] = lo[k] + w + R > sh[k] ? sh[k] : lo[k] + w + R;
    const int64_t nn[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    uint8_t *in = calloc((size_t)W * W * W, 1), *sub = malloc((size_t)(nn[0] * nn[1] * nn[2])), *fo = malloc((size_t)W * W * W);
    int rc = zarr_read(zc, a, nn, sub);
    for (int64_t z = 0; !rc && z < nn[0]; z++)
        for (int64_t y = 0; y < nn[1]; y++)
            memcpy(in + ((size_t)(z + a[0] - lo[0] + R) * W + (size_t)(y + a[1] - lo[1] + R)) * W + (size_t)(a[2] - lo[2] + R), sub + ((size_t)z * nn[1] + (size_t)y) * nn[2], (size_t)nn[2]);
    if (!rc) zfill(in, nW), rc = eq_apply(e, in, nW, fo);
    for (int z = 0; !rc && z < w; z++)
        for (int y = 0; y < w; y++) memcpy(out + ((size_t)z * w + y) * w, fo + ((size_t)(z + R) * W + (size_t)(y + R)) * W + R, (size_t)w);
    free(in), free(sub), free(fo);
    return rc;
}
/* one box of side w at lo as the probe reads it: CT zfilled and, with has_eq, equalised (eq_box); the target if zt; both zero for a box
   that does not lie wholly in the array (1). 0 ok, -1 a read error */
static int box_read(zarr *zc, zarr *zt, int has_eq, const eq_filter *eq, int R, const int64_t lo[3], int w, uint8_t *ct, uint8_t *tg)
{
    const size_t V = (size_t)w * w * w;
    const int n3[3] = {w, w, w};
    const int64_t nn[3] = {w, w, w}, *sh = zarr_shape(zc);
    memset(ct, 0, V);
    if (tg) memset(tg, 0, V);
    for (int a = 0; a < 3; a++)
        if (lo[a] < 0 || lo[a] + w > sh[a]) return 1;
    if (zarr_read(zc, lo, nn, ct) || (zt && tg && zarr_read(zt, lo, nn, tg))) return -1;
    zfill(ct, n3);
    if (has_eq && eq_box(zc, eq, R, lo, w, ct)) return -1;
    return 0;
}
/* the training equalisation of the scan at ctp, if the table eq_json has it (*name: the table's name for the scan); 1 found */
static int scan_eq(const char *ctp, const char *eq_json, eq_filter *eq, char *name, size_t n)
{
    *eq = EQ_IDENTITY;
    name[0] = 0;
    return eq_json && !scan_name(ctp, name, n) && !eq_load(eq_json, name, eq);
}
/* the boxes of a set read once, and their voxels drawn once: per_box material voxels (ct >= tvoid) at least margin from the faces,
   by a hash of the box origin and seed */
static int pset_open(pset *p, const char *ctp, const char *tgp, const char *boxes, int tvoid, int per_box, int margin, uint64_t seed, const char *eq_json)
{
    /* the training equalisation of this scan, if the table has it; the material threshold moves with the level map */
    eq_filter eq;
    char name[512];
    const int has_eq = scan_eq(ctp, eq_json, &eq, name, sizeof name);
    if (has_eq) {
        tvoid = (int)lrint(eq.g * tvoid + eq.o);
        fprintf(stderr, "sslw: %s: equalised as in training (%s: g %.3f o %.2f sb %.2f c %.2f su %.2f), material threshold %d\n", ctp, name, eq.g, eq.o, eq.sb, eq.c, eq.su, tvoid);
    } else if (eq_json) fprintf(stderr, "sslw: %s: no equalisation entry %s in %s: raw, as training reads it\n", ctp, name[0] ? name : "(no scan name)", eq_json);
    const int R = has_eq ? eq_radius(&eq) : 0;
    memset(p, 0, sizeof *p);
    p->lo = malloc(sizeof *p->lo * MAXB);
    p->nb = read_boxes(boxes, p->lo, MAXB, &p->side);
    if (p->nb <= 0 || p->side < 64 || p->side % 32 || 2 * margin >= p->side) { fprintf(stderr, "sslw: %s: no boxes or a bad side\n", boxes); return -1; }
    p->margin = margin, p->pb = per_box, p->ntap = NET_FEATS;
    zarr *zc = zarr_open(ctp, nullptr, 0), *zt = tgp ? zarr_open(tgp, nullptr, 0) : nullptr;   /* tgp nullptr: no target (the edge sets) */
    if (!zc || (tgp && !zt)) { fprintf(stderr, "sslw: cannot open %s or %s\n", ctp, tgp ? tgp : "-"); if (zc) zarr_close(zc); if (zt) zarr_close(zt); return -1; }
    const int w = p->side;
    const size_t V = (size_t)w * w * w;
    p->ct = calloc((size_t)p->nb, sizeof *p->ct), p->tg = calloc((size_t)p->nb, sizeof *p->tg), p->np = calloc((size_t)p->nb, sizeof *p->np);
    p->pt = malloc(sizeof *p->pt * (size_t)p->nb * per_box);
    p->X = malloc(sizeof(float) * PROBE_NC * (size_t)p->nb * per_box);
    p->t = malloc(sizeof(float) * (size_t)p->nb * per_box);
    p->e = malloc(sizeof(float) * (size_t)p->nb * per_box);
    p->blk = malloc(sizeof(int) * (size_t)p->nb * per_box);
    int bad = 0;
    for (int b = 0; b < p->nb && !bad; b++) {
        p->ct[b] = calloc(V, 1), p->tg[b] = calloc(V, 1);
        const int rc = box_read(zc, zt, has_eq, &eq, R, p->lo[b], w, p->ct[b], p->tg[b]);
        if (rc < 0) { fprintf(stderr, "sslw: read error in %s box %d\n", ctp, b); bad = 1; break; }
        if (rc) continue;   /* a box carried off the crop scan: no voxels (its jackknife block stays empty) */
        uint64_t h = mix(mix(mix(mix(seed + 77) ^ (uint64_t)p->lo[b][0]) ^ (uint64_t)p->lo[b][1]) ^ (uint64_t)p->lo[b][2]);
        const int span = w - 2 * margin;
        for (int tries = 0; p->np[b] < per_box && tries < 16 * per_box; tries++) {
            const uint64_t r = mix(h += 0x9e3779b97f4a7c15ull);
            const int z = margin + (int)((r & 0xfffff) * (uint64_t)span >> 20), y = margin + (int)((r >> 20 & 0xfffff) * (uint64_t)span >> 20),
                      x = margin + (int)((r >> 40 & 0xfffff) * (uint64_t)span >> 20);
            const uint8_t c = p->ct[b][((size_t)z * w + y) * w + x];
            if (!c || c < tvoid) continue;
            int *q = p->pt[(size_t)b * per_box + p->np[b]++];
            q[0] = z, q[1] = y, q[2] = x;
        }
    }
    zarr_close(zc);
    if (zt) zarr_close(zt);
    return bad ? -1 : 0;
}
int sslw_read_box(const char *spec, const char *set, int b, const char *eq_json, uint8_t *ct, uint8_t *tg, int64_t lo[3], int *side)
{
    /* the set's arrays: fit78 / test78 the 78 keV CT and target, test137 the 137 keV ones, edge_fit / edge_test edge_ct (default ct78) */
    const int edge = !strncmp(set, "edge_", 5), x137 = !strcmp(set, "test137");
    char ctp[1024], tgp[1024] = "", bx[1024];
    int miss = kv(spec, set, bx, sizeof bx) != 0;
    if (!miss && kv(spec, x137 ? "ct137" : edge ? "edge_ct" : "ct78", ctp, sizeof ctp)) miss = !edge || kv(spec, "ct78", ctp, sizeof ctp) != 0;
    if (miss) { fprintf(stderr, "sslw_read_box: %s has no %s or its CT\n", spec, set); return -1; }
    if (!edge && kv(spec, x137 ? "tg137" : "tg78", tgp, sizeof tgp)) tgp[0] = 0;
    int64_t (*all)[3] = malloc(sizeof *all * MAXB);
    int w = 0;
    const int nb = read_boxes(bx, all, MAXB, &w);
    if (nb <= 0 || b < 0 || b >= nb || w < 1) { fprintf(stderr, "sslw_read_box: %s: box %d of %d\n", bx, b, nb); free(all); return -1; }
    memcpy(lo, all[b], sizeof all[b]);
    free(all);
    *side = w;
    if (!ct) return 0;   /* the side only */
    eq_filter eq;
    char name[512];
    const int has_eq = scan_eq(ctp, eq_json, &eq, name, sizeof name);
    zarr *zc = zarr_open(ctp, nullptr, 0), *zt = tgp[0] && tg ? zarr_open(tgp, nullptr, 0) : nullptr;
    int rc = -1;
    if (zc && (!tgp[0] || !tg || zt)) rc = box_read(zc, zt, has_eq, &eq, has_eq ? eq_radius(&eq) : 0, lo, w, ct, zt ? tg : nullptr);
    else fprintf(stderr, "sslw_read_box: cannot open %s or %s\n", ctp, tgp);
    if (tg && !zt) memset(tg, 0, (size_t)w * w * w);
    if (zc) zarr_close(zc);
    if (zt) zarr_close(zt);
    return rc;
}
static void pset_close(pset *p)
{
    for (int b = 0; b < p->nb; b++) { if (p->ct) free(p->ct[b]); if (p->tg) free(p->tg[b]); }
    free(p->ct); free(p->tg); free(p->np); free(p->pt); free(p->X); free(p->t); free(p->e); free(p->blk); free(p->lo);
    memset(p, 0, sizeof *p);
}
/* the inference EMA's forward of a window of side w, then the first nk taps' values at the np points pt (z y x) into
   F [np][192 + 128 + 32] (feat.h order; host): gathered from the stored MX4 tensors on the device (sslw_gather), the same values as
   gnet_tap's (pre-activation fp4, 0 in skipped cells) without the whole tensor in fp32 */
static void taps(sslw *w, const uint8_t *ct, int side, int nk, const int (*pt)[3], int np, float *F)
{
    const int n[3] = {side, side, side};
    gnet_infer(w->g, nullptr, ct, n, w->prob);
    int32_t *cell = malloc(sizeof *cell * (size_t)(np ? np : 1));
    int col = 0;
    for (int k = 0; k < nk; k++) {
        const int l = net_feat_lev[k], cv = ref_tap(w->g->r, l), C = w->g->r->cv[cv].co, m = side >> l;
        for (int i = 0; i < np; i++) cell[i] = (int32_t)(((size_t)(pt[i][0] >> l) * m + (size_t)(pt[i][1] >> l)) * m + (size_t)(pt[i][2] >> l));
        gpu_up(w->dcell, cell, sizeof *cell * (size_t)np);
        sslw_gather(w->g->a[cv], C, (size_t)m * m * m, w->dcell, np, w->dfeat);
        gpu_down(w->hfeat, w->dfeat, sizeof(float) * (size_t)np * C);
        if (k < 2 && w->s && w->s->c.ln) ssl_ln_host(w->hfeat, w->hfeat, (size_t)np, C);   /* cfg ssl_headnorm: per cell, as feat_headnorm_apply */
        for (int i = 0; i < np; i++) memcpy(F + (size_t)i * FEATW + col, w->hfeat + (size_t)i * C, sizeof(float) * C);
        col += C;
    }
    for (int i = 0; i < np && col < FEATW; i++) memset(F + (size_t)i * FEATW + col, 0, sizeof(float) * (size_t)(FEATW - col));
    free(cell);
}
/* the position target of ultra probe --target @edge: 1 in the outer half (by volume) of the scored cube [margin, w - margin)^3 */
static int edge_thr(int w, int margin) { return margin + (int)lrint(0.5 * (w - 2 * margin) * (1 - cbrt(0.5))); }
static float edge(int w, int margin, const int *q)
{
    const int thr = edge_thr(w, margin);
    int d = w;
    for (int a = 0; a < 3; a++) { const int e = q[a] < w - 1 - q[a] ? q[a] : w - 1 - q[a]; d = e < d ? e : d; }
    return d < thr ? 1.f : 0.f;
}
static void pset_rows(sslw *w, pset *p)
{
    const int per_box = p->pb;
    p->N = 0;
    for (int b = 0; b < p->nb; b++) {
        if (!p->np[b]) continue;
        taps(w, p->ct[b], p->side, p->ntap, (const int (*)[3])p->pt[(size_t)b * per_box], p->np[b], w->ffeat);
        for (int j = 0; j < p->np[b]; j++) {
            const int *q = p->pt[(size_t)b * per_box + j];
            float *X = p->X + p->N * PROBE_NC;
            probe_row(p->ct[b], p->side, nullptr, q[0], q[1], q[2], X);   /* ct and its 5^3 mean; the taps' columns from the gather */
            memcpy(X + 2, w->ffeat + (size_t)j * FEATW, sizeof(float) * FEATW);
            p->t[p->N] = p->tg[b][((size_t)q[0] * p->side + q[1]) * p->side + q[2]] / 255.f;
            p->e[p->N] = edge(p->side, p->margin, q);
            p->blk[p->N++] = b;
        }
    }
}


/* ---------------- the scroll-ID probe ---------------- */
double sslw_ncm(const float *x, int n, int d, const int *cls, const int *grp, double *chance, double *se)
{
    *chance = *se = NAN;
    int nc = 0, ng = 0;
    for (int i = 0; i < n; i++) nc = cls[i] + 1 > nc ? cls[i] + 1 : nc, ng = grp[i] + 1 > ng ? grp[i] + 1 : ng;
    /* a class whose rows all sit in one group can never be predicted once that group is left out: such rows are not scored (they still
       shape the other folds' class means as distractors), and chance is the largest scored class's share of the scored rows */
    int *cc = calloc((size_t)nc + 1, sizeof *cc), *g0 = malloc(sizeof(int) * ((size_t)nc + 1)), *multi = calloc((size_t)nc + 1, sizeof *multi), big = 0, distinct = 0, ns = 0;
    for (int k = 0; k < nc; k++) g0[k] = -1;
    for (int i = 0; i < n; i++) {
        if (g0[cls[i]] < 0) g0[cls[i]] = grp[i];
        else if (g0[cls[i]] != grp[i]) multi[cls[i]] = 1;
    }
    for (int i = 0; i < n; i++) if (multi[cls[i]]) cc[cls[i]]++, ns++;
    for (int k = 0; k < nc; k++) big = cc[k] > big ? cc[k] : big, distinct += cc[k] > 0;
    free(cc), free(g0);
    if (distinct < 2 || ng < 2) { free(multi); return NAN; }
    *chance = (double)big / ns;
    double *mu = malloc(sizeof(double) * (size_t)nc * d), *sd = malloc(sizeof(double) * (size_t)d), *ga = calloc((size_t)ng, 8), *gn = calloc((size_t)ng, 8);
    int *cn = malloc(sizeof(int) * (size_t)nc);
    for (int g = 0; g < ng; g++) {
        /* class means and the pooled within-class SD of every dimension without group g */
        memset(mu, 0, sizeof(double) * (size_t)nc * d), memset(sd, 0, sizeof(double) * (size_t)d), memset(cn, 0, sizeof(int) * (size_t)nc);
        int m = 0;
        for (int i = 0; i < n; i++) {
            if (grp[i] == g) continue;
            cn[cls[i]]++, m++;
            for (int j = 0; j < d; j++) mu[(size_t)cls[i] * d + j] += x[(size_t)i * d + j];
        }
        for (int k = 0; k < nc; k++) for (int j = 0; j < d; j++) if (cn[k]) mu[(size_t)k * d + j] /= cn[k];
        for (int i = 0; i < n; i++) {
            if (grp[i] == g) continue;
            for (int j = 0; j < d; j++) { const double e = x[(size_t)i * d + j] - mu[(size_t)cls[i] * d + j]; sd[j] += e * e; }
        }
        for (int j = 0; j < d; j++) sd[j] = m > 1 && sd[j] > 0 ? 1 / sqrt(sd[j] / (m - 1)) : 0;
        for (int i = 0; i < n; i++) {
            if (grp[i] != g || !multi[cls[i]]) continue;
            int best = -1;
            double bd = INFINITY;
            for (int k = 0; k < nc; k++) {
                if (!cn[k]) continue;
                double dd = 0;
                for (int j = 0; j < d; j++) { const double e = (x[(size_t)i * d + j] - mu[(size_t)k * d + j]) * sd[j]; dd += e * e; }
                if (dd < bd) bd = dd, best = k;
            }
            ga[g] += best == cls[i], gn[g] += 1;
        }
    }
    double acc = 0, s2 = 0;
    for (int g = 0; g < ng; g++) acc += ga[g];
    acc /= ns;
    int G = 0;
    for (int g = 0; g < ng; g++) if (gn[g]) { const double a = ga[g] / gn[g] - acc; s2 += a * a; G++; }
    *se = G > 1 ? sqrt(s2 / (G - 1) / G) : NAN;
    free(mu); free(sd); free(ga); free(gn); free(cn); free(multi);
    return acc;
}
/* the scroll of a volume path: the directory above "volumes", or the zarr's own directory */
static void scroll_of(const char *path, char *out, size_t n)
{
    char b[1024];
    snprintf(b, sizeof b, "%s", path ? path : "?");
    char *e = strrchr(b, '/');
    if (e) *e = 0;
    e = strrchr(b, '/');
    if (e && !strcmp(e + 1, "volumes")) { *e = 0; e = strrchr(b, '/'); }
    snprintf(out, n, "%s", e ? e + 1 : b);
}
/* "scroll.scanid" of a volume path (the scan id: the zarr name up to its first '-'), lower case, [a-z0-9_.] only (mon.h keys) */
static void source_of(const char *path, char *out, size_t n)
{
    char sc[256], id[256];
    scroll_of(path, sc, sizeof sc);
    const char *z = path ? strrchr(path, '/') : nullptr;
    snprintf(id, sizeof id, "%s", z ? z + 1 : "?");
    id[strcspn(id, "-.")] = 0;
    snprintf(out, n, "%s.%s", sc, id);
    for (char *c = out; *c; c++) {
        *c = (char)(*c >= 'A' && *c <= 'Z' ? *c - 'A' + 'a' : *c);
        if (!((*c >= 'a' && *c <= 'z') || (*c >= '0' && *c <= '9') || *c == '.' || *c == '_')) *c = '_';
    }
}

/* ---------------- the held set ---------------- */
/* the cache: "sslw-held 1", draws, then per crop: n, vol, the draw's plan (o and n of both globals) and n^3 bytes */
/* a digest of everything the plan of view a decides (origin, side, symmetry, shift, look, noise, mask draws, fill) and of its volume:
   a loader that would make the view differently plans it differently (or, for a change in how a planned view is made, the redraw in
   held_load catches it) */
static uint64_t plan_digest(const ssld_sample *sm, int a)
{
    const ssld_view *v = &sm->v[a];
    uint64_t h = 1469598103934665603ull;
#define HB(x) do { const unsigned char *b_ = (const unsigned char *)&(x); for (size_t k_ = 0; k_ < sizeof(x); k_++) h = (h ^ b_[k_]) * 1099511628211ull; } while (0)
    HB(sm->vol); HB(v->n); HB(v->global); HB(v->o); HB(v->perm); HB(v->flip); HB(v->shift); HB(v->look); HB(v->noise); HB(v->d_air); HB(v->d_pap); HB(v->d_resp);
    HB(v->noise_total); HB(v->masked); HB(v->nmask); HB(v->ratio); HB(v->fill);
#undef HB
    return h;
}
static int held_load(sslw *w, const char *path, const uint64_t *idx, int nd)
{
    FILE *f = path ? fopen(path, "rb") : nullptr;
    if (!f) return -1;
    char magic[16] = {0}, head[2048] = "", want[2048];
    int ok = fread(magic, 1, 12, f) == 12 && !memcmp(magic, "sslw-held 2\n", 12), n = 0, hl = 0;
    ssld_manifest_head(w->S, want, sizeof want);   /* the loader's settings (seed, held list, exclusions, equalisation, ...) */
    ok = ok && fread(&hl, 4, 1, f) == 1 && hl > 0 && hl < (int)sizeof head && fread(head, 1, (size_t)hl, f) == (size_t)hl;
    if (ok) head[hl] = 0, ok = !strcmp(head, want);
    ok = ok && fread(&n, 4, 1, f) == 1 && n == 2 * nd;
    for (int i = 0; ok && i < n; i++) {
        int hd[2];
        int64_t o[3];
        uint64_t dg;
        ok = fread(hd, 4, 2, f) == 2 && fread(o, 8, 3, f) == 3 && fread(&dg, 8, 1, f) == 1 && hd[0] > 0 && hd[0] <= 256;
        if (!ok) break;
        ssld_sample sm = {};   /* the draw's plan (no voxel read) must be what the cache holds */
        ok = !ssld_plan(w->S, idx[i / 2], &sm) && sm.vol == hd[1] && sm.v[i % 2].n == hd[0] && !memcmp(sm.v[i % 2].o, o, sizeof o) && plan_digest(&sm, i % 2) == dg;
        ssld_free(&sm);
        const size_t V = (size_t)hd[0] * hd[0] * hd[0];
        w->hct[i] = ok ? malloc(V) : nullptr;
        ok = ok && fread(w->hct[i], 1, V, f) == V;
        w->hn[i] = hd[0], w->hvol[i] = hd[1];
        if (ok) w->nh = i + 1;
    }
    fclose(f);
    if (ok && nd) {   /* the first draw made again: the same voxels, or the way planned views are made has changed */
        ssld_sample sm = {};
        ok = !ssld_draw(w->S, idx[0], &sm) && sm.v[0].tch && sm.v[1].tch;
        for (int a = 0; ok && a < 2; a++) ok = !memcmp(sm.v[a].tch, w->hct[a], (size_t)w->hn[a] * w->hn[a] * w->hn[a]);
        ssld_free(&sm);
        if (!ok) fprintf(stderr, "sslw: %s: the first held draw made again differs from the cache: rebuilt\n", path);
    }
    if (!ok) { for (int i = 0; i < 2 * nd; i++) free(w->hct[i]), w->hct[i] = nullptr; w->nh = 0; }
    return ok ? 0 : -1;
}
static void held_save(const sslw *w, const char *path, const uint64_t *idx)
{
    char tmp[1100];
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) { perror(tmp); return; }
    char head[2048];
    const int hl = ssld_manifest_head(w->S, head, sizeof head);
    fwrite("sslw-held 2\n", 1, 12, f);
    fwrite(&hl, 4, 1, f), fwrite(head, 1, (size_t)hl, f);
    fwrite(&w->nh, 4, 1, f);
    int bad = 0;
    for (int i = 0; i < w->nh; i++) {
        ssld_sample sm = {};
        bad |= ssld_plan(w->S, idx[i / 2], &sm) != 0;
        const int hd[2] = {w->hn[i], w->hvol[i]};
        const uint64_t dg = plan_digest(&sm, i % 2);
        fwrite(hd, 4, 2, f), fwrite(sm.v[i % 2].o, 8, 3, f), fwrite(&dg, 8, 1, f);
        ssld_free(&sm);
        fwrite(w->hct[i], 1, (size_t)hd[0] * hd[0] * hd[0], f);
    }
    if (fclose(f) || bad) { fprintf(stderr, "sslw: %s not written\n", tmp); remove(tmp); return; }
    if (rename(tmp, path)) perror(path);
}
/* 1: the cache served the held set, 0: read (and the cache written) */
static int held_open(sslw *w, const char *cache)
{
    /* draws far from the trainer's (2^62 + k), standard ones only (their globals are what DINO sees): the first `draws` that plan */
    const uint64_t base = (uint64_t)1 << 62;
    uint64_t *idx = calloc((size_t)w->draws, 8);
    int nd = 0;
    for (uint64_t k = 0; nd < w->draws && k < (uint64_t)8 * w->draws; k++) {
        ssld_sample sm = {};
        if (!ssld_plan(w->S, base + k, &sm) && sm.ng >= 2 && sm.v[0].n <= 256 && sm.v[1].n <= 256) idx[nd++] = base + k;
        ssld_free(&sm);
    }
    w->hct = calloc((size_t)2 * nd + 1, sizeof *w->hct), w->hn = calloc((size_t)2 * nd + 1, sizeof *w->hn), w->hvol = calloc((size_t)2 * nd + 1, sizeof *w->hvol);
    w->hcls = calloc((size_t)2 * nd + 1, sizeof *w->hcls), w->hgrp = calloc((size_t)2 * nd + 1, sizeof *w->hgrp);
    const double t0 = now();
    const int cached = !held_load(w, cache, idx, nd);
    for (int d = 0; !cached && d < nd; d++) {
        ssld_sample sm = {};
        if (ssld_draw_views(w->S, idx[d], &sm) || !sm.v[0].tch || !sm.v[1].tch) { ssld_free(&sm); continue; }   /* unreadable: its pair is left out (host views whatever ssl_views says) */
        for (int a = 0; a < 2; a++) {
            const size_t V = (size_t)sm.v[a].n * sm.v[a].n * sm.v[a].n;
            w->hct[w->nh] = malloc(V);
            memcpy(w->hct[w->nh], sm.v[a].tch, V);
            w->hn[w->nh] = sm.v[a].n, w->hvol[w->nh] = sm.vol;
            w->nh++;
        }
        ssld_free(&sm);
    }
    if (!cached && cache && w->nh == 2 * nd) held_save(w, cache, idx);
    /* scroll classes and draw groups */
    char (*names)[256] = calloc((size_t)w->nh + 1, 256);
    for (int i = 0; i < w->nh; i++) {
        char sc[256];
        scroll_of(ssld_vol(w->S, w->hvol[i], nullptr, nullptr, nullptr, nullptr, nullptr), sc, sizeof sc);
        int k = 0;
        while (k < w->ncls && strcmp(names[k], sc)) k++;
        if (k == w->ncls) snprintf(names[w->ncls++], 256, "%s", sc);
        w->hcls[i] = k, w->hgrp[i] = i / 2;
    }
    free(names);
    fprintf(stderr, "sslw: %d held global crops from %d draws of %d scrolls (%s, %.1f s)\n", w->nh, w->nh / 2, w->ncls, cached ? "cache" : "read", now() - t0);
    free(idx);
    return cached;
}

/* ---------------- kind act: activation scale, ReLU-active share and rank per conv (actstat.h) ---------------- */
enum { ACT_CROPS = 4, ACT_CELLS = 65536, ACT_D0A = 41, ACT_BB = 27, ACT_D3 = 33 };   /* convs: d_0a, the bottleneck r8b, d_3b (net_feat_cv) */
typedef struct { sslw *w; } ahook;
static void act_hook(void *ctx, int what, int i, const uint8_t *d)
{
    sslw *w = ((ahook *)ctx)->w;
    if (what != 4 || i < 0 || i >= REF_HEAD) return;
    const refcv *c = &w->g->r->cv[i];
    const size_t V = (size_t)(w->g->n[0] >> c->lev) * (size_t)(w->g->n[1] >> c->lev) * (size_t)(w->g->n[2] >> c->lev);
    act_mx(d, c->co, V, V > ACT_CELLS ? V / ACT_CELLS : 1, w->dacc + w->aoff[i]);
}
/* the statistics of the forward at parameters P (host, ref.h layout) on the first ACT_CROPS held draws (one global crop each) */
static void act_measure(sslw *w, const float *P, double o[3][REF_HEAD])
{
    const ref *r = w->g->r;
    if (!w->dacc) {
        for (int i = 0; i < REF_HEAD; i++) w->aoff[i + 1] = w->aoff[i] + act_acc_n(r->cv[i].co);
        GPU_CK(cudaMalloc((void **)&w->dacc, w->aoff[REF_HEAD] * sizeof(double)));
    }
    GPU_CK(cudaMemset(w->dacc, 0, w->aoff[REF_HEAD] * sizeof(double)));
    ahook h = {w};
    void (*tp)(void *, int, int, const uint8_t *) = w->g->tap;
    void *tc = w->g->tctx;
    w->g->tap = act_hook, w->g->tctx = &h;
    for (int k = 0; k < ACT_CROPS && 2 * k < w->nh; k++) {
        const int i = 2 * k, n[3] = {w->hn[i], w->hn[i], w->hn[i]};
        gnet_stale(w->g);
        gnet_infer(w->g, P, w->hct[i], n, w->prob);
    }
    w->g->tap = tp, w->g->tctx = tc;
    gnet_stale(w->g);   /* the next inference packs the EMA again */
    double *a = malloc(w->aoff[REF_HEAD] * sizeof(double));
    gpu_down(a, w->dacc, w->aoff[REF_HEAD] * sizeof(double));
    for (int i = 0; i < REF_HEAD; i++) act_fin(a + w->aoff[i], r->cv[i].co, &o[0][i], &o[1][i], &o[2][i]);
    free(a);
}
/* the reference: a random initialisation of the net (ref.h's, seed 1, the run's head rows) on the same crops */
static void act_open(sslw *w)
{
    for (int f = 0; f < 3; f++) for (int i = 0; i < REF_HEAD; i++) w->aref[f][i] = NAN;
    if (!w->g || !w->nh || !w->prob) return;
    ref *r0 = ref_open_k(REF_FP4, 1, 1, w->g->r->K);
    act_measure(w, r0->p, w->aref);
    ref_close(r0);
    w->hP = malloc(w->g->r->np * 4);
}
static void arec(sslw *w, int step)
{
    if (!w->hP || !w->m) return;
    const double t0 = now();
    double o[3][REF_HEAD], x[2][REF_HEAD];
    gpu_down(w->hP, w->g->dP, w->g->r->np * 4);
    act_measure(w, w->hP, o);
    double xmax = 0;
    int imax = -1;
    for (int i = 0; i < REF_HEAD; i++) {
        x[0][i] = o[0][i] / w->aref[0][i], x[1][i] = o[2][i] / w->aref[2][i];
        if (fp_isfinite(x[0][i]) && x[0][i] > xmax) xmax = x[0][i], imax = i;
    }
    const char *nm[REF_HEAD];
    for (int i = 0; i < REF_HEAD; i++) nm[i] = intro_name(i);
    mon *m = w->m;
    mon_arr_begin(m, "act", nm, REF_HEAD);
    mon_arr(m, "act", "rms", o[0], REF_HEAD), mon_arr(m, "act", "pos", o[1], REF_HEAD), mon_arr(m, "act", "erank", o[2], REF_HEAD);
    mon_arr(m, "act", "rms_x", x[0], REF_HEAD), mon_arr(m, "act", "erank_x", x[1], REF_HEAD);
    mon_put(m, "act", "act.rms_x_max", imax >= 0 ? xmax : NAN), mon_put(m, "act", "act.rms_x_conv", imax);
    mon_put(m, "act", "act.d0a_pos", o[1][ACT_D0A]), mon_put(m, "act", "act.d0a_pos_ref", w->aref[1][ACT_D0A]);
    mon_put(m, "act", "act.erank_bb_x", x[1][ACT_BB]), mon_put(m, "act", "act.erank_d3_x", x[1][ACT_D3]);
    mon_put(m, "act", "act.s", now() - t0);
    mon_row(m, "act", step);
}
static const char *const AKEYS[][3] = {   /* kind act */
    {"act.rms_x_max", "1", "the largest per-conv ratio of the student's activation RMS to a random initialisation's on the same held crops"},
    {"act.rms_x_conv", "1", "the conv of act.rms_x_max (index, intro.h names)"},
    {"act.d0a_pos", "1", "share of d_0a's stored values that are positive (ReLU active on read by d_0b): the fine-tune gradient's gate"},
    {"act.d0a_pos_ref", "1", "act.d0a_pos of the random initialisation"},
    {"act.erank_bb_x", "1", "effective rank of the bottleneck's channel covariance over cells, relative to the random initialisation's"},
    {"act.erank_d3_x", "1", "the same for d_3b"},
    {"act.s", "s", "seconds the act record took"},
};

/* ---------------- open / close ---------------- */
static void prec(sslw *, int step);
static void qrec(sslw *, int step, int emit);
static const char *const QKEYS[][3] = {   /* kind q: key, unit, what */
    {"q.erank_global", "1", "RankMe of the teacher's global-head unit embeddings on the held set"},
    {"q.erank_global_max", "1", "min(n, d) of q.erank_global"},
    {"q.erank_dense", "1", "RankMe of the teacher's dense-head unit embeddings of fixed d_3 cells of the held set"},
    {"q.erank_dense_max", "1", "min(n, d) of q.erank_dense"},
    {"q.erank_bb", "1", "RankMe of the teacher's pooled bottleneck (192-d) on the held set: the backbone before any head"},
    {"q.erank_bb_max", "1", "min(n, d) of q.erank_bb"},
    {"q.scroll_id_acc", "1", "scroll identity from the pooled bottleneck, nearest class mean, leave-one-draw-out accuracy"},
    {"q.scroll_id_chance", "1", "the largest scroll's share of the held set"},
    {"q.scroll_id_se", "1", "SE of q.scroll_id_acc from the spread of the per-draw accuracies (draws: the leave-out unit)"},
    {"q.stale_cos", "1", "staleness: mean cosine of each held crop's teacher global embedding with the previous read (the first: the run's start)"},
    {"q.stale_cos_se", "1", "SE of q.stale_cos over the held crops"},
    {"q.stale_steps", "count", "steps between the two reads of q.stale_cos"},
};
static const char *const PKEYS[][3] = {   /* kind probe */
    {"q.ink_auc", "1", "Paris4 ink, frozen inference-EMA features, arm all, 78 keV test boxes: AUC over all pairs"},
    {"q.ink_auc_se", "1", "box-jackknife SE of q.ink_auc"},
    {"q.ink_aucw", "1", "the same within a box (pairs of one box)"},
    {"q.ink_aucw_se", "1", "box-jackknife SE of q.ink_aucw"},
    {"q.ink_auc_d0", "1", "the same probe on d_0 alone"},
    {"q.ink_auc_d0_se", "1", "box-jackknife SE of q.ink_auc_d0"},
    {"q.ink_auc_d3", "1", "the same probe on d_3 alone"},
    {"q.ink_auc_d3_se", "1", "box-jackknife SE of q.ink_auc_d3"},
    {"q.ink_auc_bb", "1", "the same probe on the bottleneck alone"},
    {"q.ink_auc_bb_se", "1", "box-jackknife SE of q.ink_auc_bb"},
    {"q.ink_dprev", "1", "q.ink_auc minus the previous probe record's (same boxes and voxels)"},
    {"q.ink_dprev_se", "1", "paired box-jackknife SE of q.ink_dprev"},
    {"q.ink_d0_dprev", "1", "q.ink_auc_d0 minus the previous probe record's"},
    {"q.ink_d0_dprev_se", "1", "paired box-jackknife SE of q.ink_d0_dprev"},
    {"q.x137_auc", "1", "the same probe, no refit, on the test boxes carried to the 137 keV crop scan"},
    {"q.x137_auc_se", "1", "box-jackknife SE of q.x137_auc"},
    {"q.drop", "1", "the transfer drop: the 78 keV AUC minus q.x137_auc on the test boxes both scans scored"},
    {"q.drop_se", "1", "paired box-jackknife SE of q.drop"},
    {"q.edge_auc", "1", "position leak (SSL.md 2): outer half of the scored cube from the bottleneck and d_3, within-box AUC, at margin q.edge_margin"},
    {"q.edge_auc_se", "1", "box-jackknife SE of q.edge_auc"},
    {"q.edge_margin", "voxels", "distance of the edge probe's scored cube from the window faces"},
    {"q.edge_ctrl", "1", "the untrained net's q.edge_auc at the same margin and boxes (ultra watchctl, kept in the probe spec)"},
    {"q.edge_ctrl_se", "1", "box-jackknife SE of q.edge_ctrl"},
    {"q.watch_s", "s", "seconds the probe record took"},
};
sslw *sslw_open(int every, int draws, const char *spec, const char *eq_json, int w_sd, gnet *g, ssl *s, ssld_src *S, mon *m, int step0)
{
    if (every <= 0) return nullptr;
    sslw *w = calloc(1, sizeof *w);
    w->every = every, w->draws = draws > 0 ? draws : 64, w->w_sd = w_sd, w->g = g, w->s = s, w->S = S, w->m = m;
    w->last_probe = -1, w->last_step = -1, w->last_q = -1, w->pstep = -1, w->pdone = -1;
    char cache[1024] = "";
    if (spec) kv(spec, "held_cache", cache, sizeof cache);
    /* the q record (teacher) and the act record (student, any GPU run); none without a loader (ultra watchctl: the held set is drawn
       from the corpus, and held_open on no loader crashed every watchctl run since the act record came in) */
    if (S && (w_sd || g)) held_open(w, cache[0] ? cache : nullptr);
    int side = 0;
    for (int i = 0; i < w->nh; i++) side = w->hn[i] > side ? w->hn[i] : side;
    /* the probe */
    w->per_box = 1024, w->margin = 16;
    if (spec) {
        char ct[1024], tg[1024], bx[1024], ct78[1024];
        w->per_box = kvi(spec, "per_box", 1024), w->margin = kvi(spec, "margin", 16);
        const uint64_t seed = (uint64_t)kvi(spec, "seed", 1);
        if (kv(spec, "ct78", ct, sizeof ct) || (snprintf(ct78, sizeof ct78, "%s", ct), 0) || kv(spec, "tg78", tg, sizeof tg) || kv(spec, "fit78", bx, sizeof bx) ||
            pset_open(&w->fit, ct, tg, bx, kvi(spec, "tvoid78", 1), w->per_box, w->margin, seed, eq_json) || kv(spec, "test78", bx, sizeof bx) ||
            pset_open(&w->test, ct, tg, bx, kvi(spec, "tvoid78", 1), w->per_box, w->margin, seed, eq_json)) {
            fprintf(stderr, "sslw: the probe spec %s is incomplete or unreadable\n", spec);
            sslw_close(w);
            return nullptr;
        }
        if (!kv(spec, "ct137", ct, sizeof ct) && !kv(spec, "tg137", tg, sizeof tg) && !kv(spec, "test137", bx, sizeof bx) &&
            pset_open(&w->x137, ct, tg, bx, kvi(spec, "tvoid137", 1), w->per_box, w->margin, seed, eq_json)) {
            fprintf(stderr, "sslw: the 137 keV boxes of %s are unreadable\n", spec);
            sslw_close(w);
            return nullptr;
        }
        if (w->x137.nb && w->x137.nb != w->test.nb) fprintf(stderr, "sslw: %d test boxes at 78 keV, %d at 137 keV: the drop is not paired\n", w->test.nb, w->x137.nb);
        w->probe = 1;
        /* the edge probe: its own boxes (no target), at a margin where the untrained net reads chance; else the ink boxes */
        w->emargin = w->margin;
        char ef[1024], et[1024], ec[1024], v[64];
        if (!kv(spec, "edge_fit", ef, sizeof ef) && !kv(spec, "edge_test", et, sizeof et)) {
            if (kv(spec, "edge_ct", ec, sizeof ec)) snprintf(ec, sizeof ec, "%s", ct78);
            w->emargin = kvi(spec, "edge_margin", 88);
            const int epb = kvi(spec, "edge_per_box", w->per_box), etv = kvi(spec, "edge_tvoid", kvi(spec, "tvoid78", 1));
            if (pset_open(&w->efit, ec, nullptr, ef, etv, epb, w->emargin, seed, eq_json) || pset_open(&w->etest, ec, nullptr, et, etv, epb, w->emargin, seed, eq_json)) {
                fprintf(stderr, "sslw: the edge boxes of %s are unreadable\n", spec);
                sslw_close(w);
                return nullptr;
            }
            w->efit.ntap = w->etest.ntap = 2;   /* the bottleneck and d_3: d_0 of a 256^3 window would cost 2 GB of device memory */
            /* the split threshold must fall on a cell boundary of the judged levels (the bottleneck's 32-voxel cells, and so d_3's 8):
               a cell that straddles it carries both labels, and its tensor reads chance whatever the net learned (ssl-e-2: margin 96
               at 256^3 gives threshold 103 and a bottleneck AUC of 0.5 by construction; margin 88 gives 96) */
            const int thr = edge_thr(w->efit.side, w->emargin);
            if (thr % 32) fprintf(stderr, "sslw: WARNING: edge margin %d at %d^3 puts the split at %d voxels, inside a bottleneck cell: the bottleneck's edge AUC is 0.5 by construction\n",
                                  w->emargin, w->efit.side, thr);
        }
        if (!kv(spec, "edge_ctrl", v, sizeof v)) {
            w->ectrl[0] = atof(v), w->ectrl_on = 1;
            w->ectrl[1] = kv(spec, "edge_ctrl_se", v, sizeof v) ? NAN : atof(v);
        }
    }
    /* device and host buffers: the held crops' whole taps (levels 5 and 3, qrec); for the probe sets only the gathered values of one
       box's points (sslw_gather), so a 256^3 box costs no 2 GB d_0; the level-0 mask of the largest window and gnet_infer's probabilities */
    const int hs = side, ps = w->fit.side > w->test.side ? (w->fit.side > w->x137.side ? w->fit.side : w->x137.side) : (w->test.side > w->x137.side ? w->test.side : w->x137.side);
    const int es = w->efit.side > w->etest.side ? w->efit.side : w->etest.side, mx = hs > ps ? (hs > es ? hs : es) : (ps > es ? ps : es);
    const int nh3[3] = {hs, hs, hs}, np3[3] = {ps, ps, ps}, ne3[3] = {es, es, es}, nm3[3] = {mx, mx, mx};
    if (mx) {
        const size_t tb = feat_bytes(0, nh3) > feat_bytes(1, nh3) ? feat_bytes(0, nh3) : feat_bytes(1, nh3);
        need(w, tb ? tb : 4, vol(nm3));
        w->prob = malloc(vol(nm3) * REF_K);
        w->htap3 = malloc(vol(nh3) / 512 * 128 * 4 + 4);
        int mp = 1;   /* the most points of a box over the sets */
        const pset *sets[5] = {&w->fit, &w->test, &w->x137, &w->efit, &w->etest};
        for (int k = 0; k < 5; k++) mp = sets[k]->pb > mp ? sets[k]->pb : mp;
        GPU_CK(cudaMalloc((void **)&w->dcell, sizeof(int32_t) * (size_t)mp));
        GPU_CK(cudaMalloc((void **)&w->dfeat, sizeof(float) * (size_t)mp * 192));
        w->hfeat = malloc(sizeof(float) * (size_t)mp * 192), w->ffeat = malloc(sizeof(float) * (size_t)mp * FEATW);
    }
    w->nvol = S ? ssld_nvol(S) : 0;
    for (int k = 0; k < SSLW_NK; k++) w->ss[k] = calloc((size_t)w->nvol + 1, 8), w->sn[k] = calloc((size_t)w->nvol + 1, 8);
    /* the stream's declarations */
    if (m) {
        const char *naq = !w_sd ? "no teacher with w_sd = 0" : nullptr, *nap = !w->probe ? "no probe spec (cfg watch)" : nullptr;
        for (size_t i = 0; i < sizeof QKEYS / sizeof *QKEYS; i++) mon_def(m, "q", QKEYS[i][0], QKEYS[i][1], QKEYS[i][2], naq ? naq : i >= 6 && i < 9 && w->ncls < 2 ? "the held set has one scroll" : nullptr);
        for (size_t i = 0; i < sizeof AKEYS / sizeof *AKEYS; i++) mon_def(m, "act", AKEYS[i][0], AKEYS[i][1], AKEYS[i][2], !g ? "no GPU net" : !w->nh ? "no held set" : nullptr);
        for (size_t i = 0; i < sizeof PKEYS / sizeof *PKEYS; i++) {
            const char *k = PKEYS[i][0];
            const int x137 = !strncmp(k, "q.x137", 6) || !strncmp(k, "q.drop", 6), ctrl = !strncmp(k, "q.edge_ctrl", 11), prev = strstr(k, "dprev") != nullptr;
            const char *na = nap ? nap : x137 && !w->x137.nb ? "no 137 keV boxes in the probe spec" : ctrl && !w->ectrl_on ? "no edge control in the probe spec (ultra watchctl)" : nullptr;
            if (prev) mon_def_first(m, "probe", k, PKEYS[i][1], PKEYS[i][2], na, "the first probe record has no previous one to pair with");
            else mon_def(m, "probe", k, PKEYS[i][1], PKEYS[i][2], na);
        }
    }
    /* the baseline: the probe of the net as it starts (untrained, or the resumed one), written with the first records */
    if (w->probe) { prec(w, step0); w->last_probe = step0; }
    qrec(w, step0, 0);   /* the staleness reference of the first q record: the teacher as the run starts */
    act_open(w);
    fprintf(stderr, "sslw: q every %d steps; probe %s (%d fit, %d test, %d 137 keV boxes of %d^3, %d voxels each)\n", every, w->probe ? "on" : "off", w->fit.nb,
            w->test.nb, w->x137.nb, w->fit.side, w->per_box);
    return w;
}
void sslw_close(sslw *w)
{
    if (!w) return;
    for (int i = 0; i < w->nh; i++) free(w->hct[i]);
    free(w->hct); free(w->hn); free(w->hvol); free(w->hcls); free(w->hgrp); free(w->zprev); free(w->hP);
    if (w->dacc) GPU_CK(cudaFree(w->dacc));
    for (int k = 0; k < 2; k++) free(w->loo[k]), free(w->ploo[k]);
    pset_close(&w->fit); pset_close(&w->test); pset_close(&w->x137); pset_close(&w->efit); pset_close(&w->etest);
    if (w->dtap) GPU_CK(cudaFree(w->dtap));
    if (w->dmk) GPU_CK(cudaFree(w->dmk));
    free(w->htap); free(w->htap3); free(w->hmk); free(w->prob);
    for (int k = 0; k < NET_FEATS; k++) free(w->ftap[k]);
    if (w->dcell) GPU_CK(cudaFree(w->dcell));
    if (w->dfeat) GPU_CK(cudaFree(w->dfeat));
    free(w->hfeat); free(w->ffeat);
    for (int k = 0; k < SSLW_NK; k++) free(w->ss[k]), free(w->sn[k]);
    free(w);
}

/* ---------------- the records ---------------- */
/* kind q: RankMe of the teacher's global, dense and pooled-bottleneck features, and the scroll-ID probe, on the held set */
/* emit 0: the embeddings only (sslw_open: the staleness reference of the first record) */
static void qrec(sslw *w, int step, int emit)
{
    if (!w->g || !w->g->dT || !w->nh) return;
    const ssl_cfg *c = &w->s->c;
    const int C5 = c->cg, C3 = c->cd, E = c->emb;
    float *xg = malloc(sizeof(float) * (size_t)w->nh * C5), *xd = malloc(sizeof(float) * (size_t)w->nh * DENSE_PER_CROP * C3);
    int nd = 0;
    for (int i = 0; i < w->nh; i++) {
        const int n[3] = {w->hn[i], w->hn[i], w->hn[i]};
        int m5[3], m3[3];
        grid(n, 5, m5), grid(n, 3, m3);
        gteacher_fwd(w->g, w->hct[i], n, 3);
        gnet_tap(w->g, 5, w->dtap);
        gnet_tap_mask(w->g, 5, w->dmk);
        gpu_down(w->htap, w->dtap, vol(m5) * C5 * 4);
        gpu_down(w->hmk, w->dmk, vol(m5));
        if (c->ln) ssl_ln_host(w->htap, w->htap, vol(m5), C5);   /* cfg ssl_headnorm: what the heads read (ssl_ln.h) */
        double acc[512] = {0};
        int cnt = 0;
        for (size_t v = 0; v < vol(m5); v++) {
            if (w->hmk[v]) continue;
            for (int k = 0; k < C5; k++) acc[k] += w->htap[v * C5 + k];
            cnt++;
        }
        for (int k = 0; k < C5; k++) xg[(size_t)i * C5 + k] = cnt ? (float)(acc[k] / cnt) : 0.f;
        gnet_tap(w->g, 3, w->dtap);
        gnet_tap_mask(w->g, 3, w->dmk);
        gpu_down(w->htap3, w->dtap, vol(m3) * C3 * 4);
        if (c->ln) ssl_ln_host(w->htap3, w->htap3, vol(m3), C3);
        gpu_down(w->hmk, w->dmk, vol(m3));
        /* fixed cells at least 4 cells (32 voxels, SSLD_EDGE) from the faces, not masked */
        uint64_t h = mix(0x5eedull + (uint64_t)i);
        const int span = m3[0] - 8;
        for (int j = 0, tries = 0; j < DENSE_PER_CROP && span > 0 && tries < 64 * DENSE_PER_CROP; tries++) {
            const uint64_t q = mix(h += 0x9e3779b97f4a7c15ull);
            const int z = 4 + (int)(q % (uint64_t)span), y = 4 + (int)(q / 1024 % (uint64_t)span), x = 4 + (int)(q / 1048576 % (uint64_t)span);
            const size_t v = ((size_t)z * m3[1] + y) * m3[2] + x;
            if (w->hmk[v]) continue;
            memcpy(xd + (size_t)nd * C3, w->htap3 + v * C3, sizeof(float) * C3);
            nd++, j++;
        }
    }
    float *zg = malloc(sizeof(float) * (size_t)w->nh * E), *zd = malloc(sizeof(float) * (size_t)(nd ? nd : 1) * E);
    ssl_embed(w->s, 0, 1, xg, w->nh, zg);
    if (nd) ssl_embed(w->s, 1, 1, xd, nd, zd);
    /* staleness: the cosine of each held crop's teacher global embedding (unit vectors) with its previous read */
    double cs = 0, cq = 0;
    if (w->zprev)
        for (int i = 0; i < w->nh; i++) {
            double d = 0;
            for (int e = 0; e < E; e++) d += (double)zg[(size_t)i * E + e] * w->zprev[(size_t)i * E + e];
            cs += d, cq += d * d;
        }
    const double cm = cs / w->nh, cse = w->nh > 1 ? sqrt(fmax(cq / w->nh - cm * cm, 0) / (w->nh - 1)) : NAN;
    const int dsteps = step - w->zprev_step, had = w->zprev != nullptr;
    if (!w->zprev) w->zprev = malloc(sizeof(float) * (size_t)w->nh * E);
    memcpy(w->zprev, zg, sizeof(float) * (size_t)w->nh * E);
    w->zprev_step = step;
    if (!emit) { free(xg); free(xd); free(zg); free(zd); return; }
    double ch, se;
    const double acc = sslw_ncm(xg, w->nh, C5, w->hcls, w->hgrp, &ch, &se);
    if (w->m) {
        mon *m = w->m;
        mon_put(m, "q", "q.erank_global", sslw_rankme(zg, w->nh, E)), mon_put(m, "q", "q.erank_global_max", w->nh < E ? w->nh : E);
        mon_put(m, "q", "q.erank_dense", nd ? sslw_rankme(zd, nd, E) : NAN), mon_put(m, "q", "q.erank_dense_max", nd < E ? nd : E);
        mon_put(m, "q", "q.erank_bb", sslw_rankme(xg, w->nh, C5)), mon_put(m, "q", "q.erank_bb_max", w->nh < C5 ? w->nh : C5);
        if (!mon_na(m, "q.scroll_id_acc")) mon_put(m, "q", "q.scroll_id_acc", acc), mon_put(m, "q", "q.scroll_id_chance", ch), mon_put(m, "q", "q.scroll_id_se", se);
        if (had) mon_put(m, "q", "q.stale_cos", cm), mon_put(m, "q", "q.stale_cos_se", cse), mon_put(m, "q", "q.stale_steps", dsteps);
        mon_row(m, "q", step);
    }
    free(xg); free(xd); free(zg); free(zd);
}
/* kind probe: fit on the fit boxes (ink and edge), score the 78 keV test boxes and, without refit, the 137 keV ones */
static void prec(sslw *w, int step)
{
    const double t0 = now();
    pset_rows(w, &w->fit);
    pset_rows(w, &w->test);
    if (w->x137.nb) pset_rows(w, &w->x137);
    const int th = ultra_threads() < 8 ? ultra_threads() : 8;
    double *l78 = calloc((size_t)w->test.nb + 1, 8), *l137 = calloc((size_t)w->x137.nb + 1, 8), *l78p = calloc((size_t)w->test.nb + 1, 8);
    /* the 78 keV rows of the boxes whose carried box the crop scan also scored (the drop's pairs; the other blocks stay empty) */
    const int paired = w->x137.nb && w->x137.nb == w->test.nb;
    int *bp = malloc(sizeof(int) * (w->test.N + 1));
    for (size_t i = 0; i < w->test.N; i++) bp[i] = paired && w->x137.np[w->test.blk[i]] ? w->test.blk[i] : -1;
    probe_test T[3] = {{w->test.X, w->test.t, w->test.blk, w->test.N, w->test.nb, {0}, l78},
                       {w->x137.X, w->x137.t, w->x137.blk, w->x137.N, w->x137.nb, {0}, l137},
                       {w->test.X, w->test.t, bp, w->test.N, w->test.nb, {0}, l78p}};
    probe_quick(w->fit.X, w->fit.t, w->fit.blk, w->fit.N, PROBE_ALL, th, T, paired ? 3 : w->x137.nb ? 2 : 1);
    /* the single-tensor arms on the 78 keV boxes; all and d0 keep their delete-one AUCs for the paired change */
    const int G = w->test.nb;
    for (int k = 0; k < 2; k++) {
        if (!w->loo[k]) w->loo[k] = calloc((size_t)G + 1, 8), w->ploo[k] = calloc((size_t)G + 1, 8);
        double *t = w->ploo[k]; w->ploo[k] = w->loo[k], w->loo[k] = t;   /* the previous probe's become ploo */
    }
    memcpy(w->loo[0], l78, sizeof(double) * (size_t)G);
    for (int a = 0; a < NAV; a++) {
        probe_test A = {w->test.X, w->test.t, w->test.blk, w->test.N, G, {0}, a == 0 ? w->loo[1] : nullptr};
        probe_quick(w->fit.X, w->fit.t, w->fit.blk, w->fit.N, ARMS[a], th, &A, 1);
        w->av[a][0] = A.out[0], w->av[a][1] = A.out[1];
    }
    for (int k = 0; k < 2; k++) {   /* the paired delete-one-box jackknife of (this - previous) on the same boxes and voxels */
        w->dv[k][0] = w->dv[k][1] = NAN;
        if (!w->have_prev || G < 2) continue;
        double full_now = k ? w->av[0][0] : T[0].out[0], mu = 0, q = 0;
        int Gp = 0;   /* the blocks with values in both probes (an empty box has NaN delete-one values) */
        for (int g = 0; g < G; g++) if (fp_isfinite(w->loo[k][g]) && fp_isfinite(w->ploo[k][g])) mu += w->loo[k][g] - w->ploo[k][g], Gp++;
        if (Gp < 2) continue;
        mu /= Gp;
        for (int g = 0; g < G; g++) if (fp_isfinite(w->loo[k][g]) && fp_isfinite(w->ploo[k][g])) q += (w->loo[k][g] - w->ploo[k][g] - mu) * (w->loo[k][g] - w->ploo[k][g] - mu);
        w->dv[k][0] = full_now - w->pfull[k], w->dv[k][1] = sqrt((Gp - 1.0) / Gp * q);
    }
    w->pfull[0] = T[0].out[0], w->pfull[1] = w->av[0][0];
    w->have_prev = 1;
    const pset *ef = &w->fit, *et = &w->test;
    if (w->efit.nb) {
        pset_rows(w, &w->efit);
        pset_rows(w, &w->etest);
        ef = &w->efit, et = &w->etest;
    }
    probe_test E = {et->X, et->e, et->blk, et->N, et->nb, {0}, nullptr};
    probe_quick(ef->X, ef->e, ef->blk, ef->N, PROBE_ALL, th, &E, 1);
    double drop = NAN, dse = NAN;
    if (w->x137.nb) {
        drop = (paired ? T[2].out[0] : T[0].out[0]) - T[1].out[0];   /* on the boxes both scans scored */
        if (paired) {   /* paired delete-one-box jackknife of the difference over those boxes */
            const int G = w->test.nb;
            double mu = 0, s = 0;
            int Gp = 0;
            for (int g = 0; g < G; g++) if (fp_isfinite(l78p[g]) && fp_isfinite(l137[g])) mu += l78p[g] - l137[g], Gp++;
            if (Gp > 1) {
                mu /= Gp;
                for (int g = 0; g < G; g++) if (fp_isfinite(l78p[g]) && fp_isfinite(l137[g])) s += (l78p[g] - l137[g] - mu) * (l78p[g] - l137[g] - mu);
                dse = sqrt((Gp - 1.0) / Gp * s);
            }
        }
    }
    free(l78); free(l137); free(l78p); free(bp);
    w->t_probe = now() - t0;
    double *o = w->pv;
    o[0] = T[0].out[0], o[1] = T[0].out[1], o[2] = T[0].out[2], o[3] = T[0].out[3], o[4] = w->x137.nb ? T[1].out[0] : NAN, o[5] = w->x137.nb ? T[1].out[1] : NAN, o[6] = drop, o[7] = dse;
    o[8] = E.out[2], o[9] = E.out[3], o[10] = w->t_probe;
    w->pstep = step;
    w->pdone = step;
    fprintf(stderr, "sslw: step %d: d0 %.4f +- %.4f, d3 %.4f, bottleneck %.4f; change of all / d0 against the previous probe %+.4f +- %.4f / %+.4f +- %.4f\n", step, w->av[0][0],
            w->av[0][1], w->av[1][0], w->av[2][0], w->dv[0][0], w->dv[0][1], w->dv[1][0], w->dv[1][1]);
    fprintf(stderr, "sslw: step %d: ink AUC %.4f +- %.4f, 137 keV %.4f +- %.4f, drop %.4f +- %.4f, edge %.4f +- %.4f at margin %d (control %.4f +- %.4f) (%.1f s)\n", step,
            o[0], o[1], o[4], o[5], o[6], o[7], o[8], o[9], w->emargin, w->ectrl_on ? w->ectrl[0] : NAN, w->ectrl_on ? w->ectrl[1] : NAN, o[10]);
}
int sslw_probe_last(const sslw *w, double *auc, double *auc137)
{
    if (!w || w->pdone < 0) return -1;
    *auc = w->pv[0], *auc137 = w->x137.nb ? w->pv[4] : NAN;
    return w->pdone;
}
/* the probe record of the last prec */
static void pemit(sslw *w)
{
    const double *o = w->pv;
    if (w->m && w->pstep >= 0) {
        mon *m = w->m;
        mon_put(m, "probe", "q.ink_auc", o[0]), mon_put(m, "probe", "q.ink_auc_se", o[1]);
        mon_put(m, "probe", "q.ink_aucw", o[2]), mon_put(m, "probe", "q.ink_aucw_se", o[3]);
        for (int a = 0; a < NAV; a++) mon_put(m, "probe", ARMKEY[a][0], w->av[a][0]), mon_put(m, "probe", ARMKEY[a][1], w->av[a][1]);
        if (fp_isfinite(w->dv[0][0])) {
            mon_put(m, "probe", "q.ink_dprev", w->dv[0][0]), mon_put(m, "probe", "q.ink_dprev_se", w->dv[0][1]);
            mon_put(m, "probe", "q.ink_d0_dprev", w->dv[1][0]), mon_put(m, "probe", "q.ink_d0_dprev_se", w->dv[1][1]);
        }
        if (w->x137.nb) {
            mon_put(m, "probe", "q.x137_auc", o[4]), mon_put(m, "probe", "q.x137_auc_se", o[5]);
            mon_put(m, "probe", "q.drop", o[6]), mon_put(m, "probe", "q.drop_se", o[7]);
        }
        mon_put(m, "probe", "q.edge_auc", o[8]), mon_put(m, "probe", "q.edge_auc_se", o[9]), mon_put(m, "probe", "q.edge_margin", w->emargin);
        if (w->ectrl_on) mon_put(m, "probe", "q.edge_ctrl", w->ectrl[0]), mon_put(m, "probe", "q.edge_ctrl_se", w->ectrl[1]);
        mon_put(m, "probe", "q.watch_s", o[10]);
        mon_row(m, "probe", w->pstep);
    }
    w->pstep = -1;
}
/* kind src: the interval's sources (arrays), then the sums restart */
static void srec(sslw *w, int step)
{
    int n = 0;
    for (int v = 0; v < w->nvol; v++) {
        int any = 0;
        for (int k = 0; k < SSLW_NK; k++) any |= w->sn[k][v] > 0;
        n += any;
    }
    if (n && w->m) {
        char (*nm)[128] = calloc((size_t)n, 128);
        const char **names = calloc((size_t)n, sizeof *names);
        double *val = calloc((size_t)n, 8);
        int *ix = calloc((size_t)n, sizeof *ix), j = 0;
        for (int v = 0; v < w->nvol; v++) {
            int any = 0;
            for (int k = 0; k < SSLW_NK; k++) any |= w->sn[k][v] > 0;
            if (!any) continue;
            source_of(ssld_vol(w->S, v, nullptr, nullptr, nullptr, nullptr, nullptr), nm[j], 128);
            names[j] = nm[j], ix[j++] = v;
        }
        static const char *const F[SSLW_NK] = {"dino", "koleo", "ibot", "mgm"}, *const FN[SSLW_NK] = {"n_dino", "n_koleo", "n_ibot", "n_mgm"};
        mon_arr_begin(w->m, "src", names, n);
        for (int k = 0; k < SSLW_NK; k++) {
            for (int i = 0; i < n; i++) val[i] = w->sn[k][ix[i]] > 0 ? w->ss[k][ix[i]] / w->sn[k][ix[i]] : 0;
            mon_arr(w->m, "src", F[k], val, n);
            for (int i = 0; i < n; i++) val[i] = w->sn[k][ix[i]];
            mon_arr(w->m, "src", FN[k], val, n);
        }
        mon_row(w->m, "src", step);
        free(nm); free(names); free(val); free(ix);
    }
    for (int k = 0; k < SSLW_NK; k++) memset(w->ss[k], 0, sizeof(double) * (size_t)w->nvol), memset(w->sn[k], 0, sizeof(double) * (size_t)w->nvol);
}
void sslw_add(sslw *w, int kind, int vol, double sum, double n)
{
    if (!w || kind < 0 || kind >= SSLW_NK || vol < 0 || vol >= w->nvol || !(n > 0)) return;
    w->ss[kind][vol] += sum, w->sn[kind][vol] += n;
}
void sslw_monitor(sslw *w, int step)
{
    if (!w) return;
    const double t0 = now();
    double t_step = NAN;   /* the steps' time since the last call ended */
    if (w->last_step >= 0 && step > w->last_step) t_step = (t0 - w->last_wall) / (double)(step - w->last_step);
    srec(w, step);
    const int due = w->last_q < 0 || step / w->every != w->last_q / w->every;
    if (due) { qrec(w, step, 1); arec(w, step); w->last_q = step; }
    if (w->probe) {
        if (!w->N && fp_isfinite(t_step) && t_step > 0) {   /* N from the first probe's cost and the steps' time */
            const double k = ceil(w->t_probe / (WALL_SHARE * t_step * w->every));
            w->N = w->every * (int)(k < 1 ? 1 : k);
            fprintf(stderr, "sslw: the probe costs %.1f s, a step %.2f s: probe every %d steps\n", w->t_probe, t_step, w->N);
        }
        pemit(w);   /* the baseline of sslw_open, if not written yet */
        if (w->last_probe < 0 || (w->N && step - w->last_probe >= w->N)) { prec(w, step); w->last_probe = step; pemit(w); }
    }
    w->last_step = step;
    w->last_wall = now();
}

/* ---------------- ultra watchctl ---------------- */
/* the probe record of an untrained net (random init, seed S) on a spec's boxes: the edge control lines to keep in the spec */
static int cmd_watchctl(int argc, char **argv)
{
    const char *spec = nullptr, *eq = nullptr;
    int gpu = -1, twice = 0;
    uint64_t seed = 1;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--spec")) spec = argv[i + 1];
        else if (!strcmp(argv[i], "--seed")) seed = strtoull(argv[i + 1], nullptr, 10);
        else if (!strcmp(argv[i], "--gpu")) gpu = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--twice")) twice = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--eq")) eq = argv[i + 1];
        else spec = nullptr, i = argc;
    }
    if (!spec || gpu < 0) { fprintf(stderr, "usage: ultra watchctl --spec FILE --gpu G [--seed S] [--twice 1] [--eq TABLE]\n"); return 2; }
    net *n = net_open_k(gpu, seed, REF_K);
    gnet *g = n ? net_gnet(n) : nullptr;
    sslw *w = g ? sslw_open(1, 0, spec, eq, 0, g, nullptr, nullptr, nullptr, 0) : nullptr;
    if (!w || !w->probe) { fprintf(stderr, "watchctl: no probe from %s\n", spec); sslw_close(w); net_close(n); return 1; }
    const double *o = w->pv;
    printf("# ultra watchctl: untrained net (seed %llu) on %s: ink AUC %.4f +- %.4f, edge margin %d\n", (unsigned long long)seed, spec, o[0], o[1], w->emargin);
    printf("edge_ctrl %.6f\nedge_ctrl_se %.6f\n", o[8], o[9]);
    /* the whole record, for a judge's constants: key value se (the q.* names of the probe record) */
    printf("# record: key value se\nq.ink_auc %.6f %.6f\nq.ink_aucw %.6f %.6f\n", o[0], o[1], o[2], o[3]);
    static const char *const an[NAV] = {"q.ink_auc_d0", "q.ink_auc_d3", "q.ink_auc_bb"};
    for (int a = 0; a < NAV; a++) printf("%s %.6f %.6f\n", an[a], w->av[a][0], w->av[a][1]);
    printf("q.x137_auc %.6f %.6f\nq.drop %.6f %.6f\nq.edge_auc %.6f %.6f\n", o[4], o[5], o[6], o[7], o[8], o[9]);
    if (twice) {   /* the same net probed again: the paired change against the first must be 0 within the device's rounding */
        prec(w, 1);
        printf("# again: all %+.6f +- %.6f, d0 %+.6f +- %.6f against the first probe\n", w->dv[0][0], w->dv[0][1], w->dv[1][0], w->dv[1][1]);
    }
    sslw_close(w);
    net_close(n);
    return 0;
}
ULTRA_CMD(watchctl, cmd_watchctl, "watchctl --spec FILE --gpu G [--seed S]: the probe of an untrained net on a watch spec's boxes; prints the edge_ctrl / edge_ctrl_se lines for the spec");

/* ---------------- tests ---------------- */
/* RankMe: an isotropic Gaussian sample has a rank near its dimension, a rank-r one near r, a constant one 1 */
static double gauss(uint64_t *s)
{
    const uint64_t q = mix((*s)++), r = mix(q);
    const double u1 = ((q >> 11) + 0.5) / 9007199254740992.0, u2 = (r >> 11) / 9007199254740992.0;
    return sqrt(-2 * log(u1)) * cos(6.283185307179586 * u2);
}
static int test_rankme(void)
{
    enum { N = 512, D = 64 };
    float *z = malloc(sizeof(float) * N * D);
    uint64_t s = 3;
    const int ranks[3] = {D, 8, 1};
    double got[3];
    for (int k = 0; k < 3; k++) {
        for (int i = 0; i < N; i++)
            for (int b = 0; b < D; b++) z[(size_t)i * D + b] = b < ranks[k] ? (float)(k == 2 ? 1.0 : gauss(&s)) : 0.f;
        got[k] = sslw_rankme(z, N, D);
    }
    const double small = sslw_rankme(z, 16, D);   /* n < d: the Gram matrix of the rows */
    printf("  RankMe: isotropic %d-d %.2f, rank 8 %.2f, constant %.2f, constant (n 16 < d) %.2f\n", D, got[0], got[1], got[2], small);
    free(z);
    return !(got[0] > 0.8 * D && got[0] <= D) || !(got[1] > 6 && got[1] < 8.5) || !(got[2] < 1.01) || !(small < 1.01);
}
ULTRA_TEST(rankme);

/* the scroll-ID probe: classes with shifted means are found (accuracy well above chance), classes of one distribution are not
   (accuracy at chance within a few SE); a pair of rows of one group leaves together, so a duplicated row cannot give itself away */
static int test_ncm(void)
{
    enum { G = 60, N = 2 * G, D = 16 };
    float *x = malloc(sizeof(float) * N * D), *x0 = malloc(sizeof(float) * N * D);
    int cls[N], grp[N];
    uint64_t s = 9;
    double acc[2], ch[2], se[2];
    for (int k = 0; k < 2; k++) {
        for (int g = 0; g < G; g++)
            for (int a = 0; a < 2; a++) {
                const int i = 2 * g + a;
                cls[i] = g % 3, grp[i] = g;
                for (int j = 0; j < D; j++) x[(size_t)i * D + j] = (float)(gauss(&s) + (k == 0 && j == cls[i] ? 2.0 : 0.0));
                if (a) memcpy(x + (size_t)i * D, x + (size_t)(i - 1) * D, sizeof(float) * D);   /* the second crop a copy of the first */
            }
        acc[k] = sslw_ncm(x, N, D, cls, grp, &ch[k], &se[k]);
        if (!k) memcpy(x0, x, sizeof(float) * N * D);
    }
    printf("  nearest class mean, 3 classes, %d draws: separable %.3f (chance %.3f, se %.3f), one distribution %.3f (se %.3f)\n", G, acc[0], ch[0], se[0], acc[1], se[1]);
    /* a scroll with a single held draw (review ssl 13): its rows can never be predicted once that draw is left out, so they are not scored.
       6 draws of the separable data relabelled as 6 single-draw scrolls: the accuracy of the others stays (counting the 12 unpredictable
       rows as misses gives 0.73 here, against 0.82 for the scored rows) */
    for (int g = 0; g < 6; g++) cls[2 * g] = cls[2 * g + 1] = 3 + g;
    double c2, s2;
    const double a2 = sslw_ncm(x0, N, D, cls, grp, &c2, &s2);
    printf("  6 single-draw scrolls added to the separable set: accuracy %.3f (chance %.3f, se %.3f); without them %.3f\n", a2, c2, s2, acc[0]);
    free(x), free(x0);
    return !(acc[0] > ch[0] + 5 * se[0]) || !(fabs(acc[1] - ch[1]) < 4 * se[1] + 0.05) || !fp_isfinite(se[1]) || !(a2 > acc[0] - 0.07);
}
ULTRA_TEST(ncm);

/* source names: scroll and scan id, lower case, key characters only */
static int test_srcname(void)
{
    char a[128], b[128];
    source_of("/vesuvius/nas/volcomp/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr", a, sizeof a);
    source_of("/vesuvius/ufsm/v2/ct/PHercParis4/20260411134726-2.400um-0.2m-78keV-masked.zarr", b, sizeof b);
    printf("  %s, %s\n", a, b);
    return strcmp(a, "pherc0841.20250821151531") || strcmp(b, "phercparis4.20260411134726");
}
ULTRA_TEST(srcname);

/* sslweq: a probe box of a scan the equalisation table names is the table's transform of the scan (as training reads it): the same voxels
   as eq_apply on the whole volume, cropped; a scan without an entry stays raw; the scan name is ssl_data's (SCROLL__ID-UMum) */
static int rmcb_w(const char *p, const struct stat *, int, struct FTW *) { return remove(p); }
static int test_sslweq(void)
{
    enum { S = 160, B = 64 };
    char d[96], g[300], p0[320], tg[320], bx[200], js[200], nm[256];
    snprintf(d, sizeof d, "/tmp/ultra_sslweq_%d", (int)getpid());
    mkdir(d, 0700);
    snprintf(g, sizeof g, "%s/PHercTESTA", d), mkdir(g, 0700);
    snprintf(g, sizeof g, "%s/PHercTESTA/volumes", d), mkdir(g, 0700);
    snprintf(g, sizeof g, "%s/PHercTESTA/volumes/20250101000000-9.000um-masked.zarr", d);
    zarr_group_create(g, 0, nullptr);
    snprintf(p0, sizeof p0, "%s/0", g), snprintf(tg, sizeof tg, "%s/tg.zarr", d), snprintf(bx, sizeof bx, "%s/boxes.txt", d), snprintf(js, sizeof js, "%s/eq.json", d);
    const int64_t sh[3] = {S, S, S};
    uint8_t *v = malloc((size_t)S * S * S), *ref = malloc((size_t)S * S * S);
    uint64_t z = 5;
    for (int i = 0; i < S * S * S; i++) {
        const int zz = i / (S * S), y = i / S % S;
        v[i] = (uint8_t)(50 + 90 * (((zz + y / 3) / 7) & 1) + (mix(z += 0x9e3779b97f4a7c15ull) >> 60));
    }
    zarr *zc = zarr_create(p0, 0, sh, (const int[3]){64, 64, 64}, 0, 9, nullptr), *zt = zarr_create(tg, 0, sh, (const int[3]){64, 64, 64}, 0, 9, nullptr);
    int bad = !zc || !zt || zarr_write(zc, (int64_t[3]){0, 0, 0}, sh, v) || zarr_write(zt, (int64_t[3]){0, 0, 0}, sh, v);
    if (zc) zarr_close(zc);
    if (zt) zarr_close(zt);
    FILE *f = fopen(bx, "w");
    if (f) fprintf(f, "# test boxes: side %d\n48 40 56\n", B), fclose(f);
    bad |= scan_name(p0, nm, sizeof nm) || strcmp(nm, "PHercTESTA__20250101000000-9.000um");
    const eq_filter e = {0.8, 10, 1.0, 0.5, 2.0};
    f = fopen(js, "w");
    if (f) fprintf(f, "{\"scans\": [{\"name\": \"other\", \"g\": 2}, {\"name\": \"%s\", \"g\": %g, \"o\": %g, \"sb\": %g, \"c\": %g, \"su\": %g}]}\n", nm, e.g, e.o, e.sb, e.c, e.su), fclose(f);
    zfill(v, (const int[3]){S, S, S});
    bad |= eq_apply(&e, v, (const int[3]){S, S, S}, ref);
    pset a, r;
    bad |= pset_open(&a, p0, tg, bx, 1, 16, 8, 1, js) || pset_open(&r, p0, tg, bx, 1, 16, 8, 1, nullptr);
    size_t de = 0, dr = 0;
    for (int zz = 0; !bad && zz < B; zz++)
        for (int y = 0; y < B; y++)
            for (int x = 0; x < B; x++) {
                const size_t src = ((size_t)(zz + 48) * S + (size_t)(y + 40)) * S + (size_t)(x + 56), dst = ((size_t)zz * B + y) * B + x;
                de += a.ct[0][dst] != ref[src], dr += r.ct[0][dst] != v[src];
            }
    printf("  sslweq: scan %s: %zu of %d box voxels differ from eq_apply of the whole volume; without the table %zu differ from the raw volume\n", nm, de, B * B * B, dr);
    bad |= de != 0 || dr != 0;
    pset_close(&a), pset_close(&r);
    free(v), free(ref);
    nftw(d, rmcb_w, 8, FTW_DEPTH | FTW_PHYS);
    return bad;
}
ULTRA_TEST(sslweq);

/* sslwbox: sslw_read_box returns, box by box, what pset_open (the watch's own reader) holds: CT and target, with and without the
   equalisation table, the side and origin, and zeros with rc 1 for a box off the array */
static int test_sslwbox(void)
{
    enum { S = 160, B = 64 };
    char d[96], g[300], p0[320], tg[320], bx[200], js[200], sp[200], nm[256];
    snprintf(d, sizeof d, "/tmp/ultra_sslwbox_%d", (int)getpid());
    mkdir(d, 0700);
    snprintf(g, sizeof g, "%s/PHercTESTB", d), mkdir(g, 0700);
    snprintf(g, sizeof g, "%s/PHercTESTB/volumes", d), mkdir(g, 0700);
    snprintf(g, sizeof g, "%s/PHercTESTB/volumes/20250303000000-9.000um-masked.zarr", d);
    zarr_group_create(g, 0, nullptr);
    snprintf(p0, sizeof p0, "%s/0", g), snprintf(tg, sizeof tg, "%s/tg.zarr", d), snprintf(bx, sizeof bx, "%s/boxes.txt", d);
    snprintf(js, sizeof js, "%s/eq.json", d), snprintf(sp, sizeof sp, "%s/w.spec", d);
    const int64_t sh[3] = {S, S, S};
    uint8_t *v = malloc((size_t)S * S * S), *t = malloc((size_t)S * S * S);
    uint64_t z = 7;
    for (int i = 0; i < S * S * S; i++) {
        const int zz = i / (S * S), y = i / S % S;
        v[i] = (uint8_t)(50 + 90 * (((zz + y / 3) / 7) & 1) + (mix(z += 0x9e3779b97f4a7c15ull) >> 60));
        t[i] = (uint8_t)(mix(z += 0x9e3779b97f4a7c15ull) >> 56);
    }
    zarr *zc = zarr_create(p0, 0, sh, (const int[3]){64, 64, 64}, 0, 9, nullptr), *zt = zarr_create(tg, 0, sh, (const int[3]){64, 64, 64}, 0, 9, nullptr);
    int bad = !zc || !zt || zarr_write(zc, (int64_t[3]){0, 0, 0}, sh, v) || zarr_write(zt, (int64_t[3]){0, 0, 0}, sh, t);
    if (zc) zarr_close(zc);
    if (zt) zarr_close(zt);
    FILE *f = fopen(bx, "w");
    if (f) fprintf(f, "# test boxes: side %d\n48 40 56\n0 0 0\n120 10 20\n", B), fclose(f);   /* the third box runs off the array */
    bad |= scan_name(p0, nm, sizeof nm);
    f = fopen(js, "w");
    if (f) fprintf(f, "{\"scans\": [{\"name\": \"%s\", \"g\": 0.9, \"o\": 5, \"sb\": 0.8, \"c\": 0.4, \"su\": 1.5}]}\n", nm), fclose(f);
    f = fopen(sp, "w");
    if (f) fprintf(f, "ct78 %s\ntg78 %s\ntest78 %s\n", p0, tg, bx), fclose(f);
    const size_t V = (size_t)B * B * B;
    uint8_t *c1 = malloc(V), *t1 = malloc(V);
    int nd = 0, nrc = 0;
    for (int e = 0; e < 2 && !bad; e++) {
        const char *eq = e ? js : nullptr;
        pset ps;
        if (pset_open(&ps, p0, tg, bx, 1, 16, 8, 1, eq)) { bad = 1; break; }
        for (int b = 0; b < ps.nb; b++) {
            int64_t lo[3];
            int side = 0;
            const int rc = sslw_read_box(sp, "test78", b, eq, c1, t1, lo, &side);
            nrc += rc == 1;
            nd += side != B || memcmp(lo, ps.lo[b], sizeof lo) || memcmp(c1, ps.ct[b], V) || memcmp(t1, ps.tg[b], V) || rc != (b == 2);
        }
        pset_close(&ps);
    }
    printf("  sslwbox: 3 boxes x (raw, equalised): %d differ from the watch's own read; %d off-array boxes returned 1\n", nd, nrc);
    bad |= nd != 0 || nrc != 2;
    free(v), free(t), free(c1), free(t1);
    nftw(d, rmcb_w, 8, FTW_DEPTH | FTW_PHYS);
    return bad;
}
ULTRA_TEST(sslwbox);

/* sslwcache: the held-set cache serves a second start; a cache whose first draw no longer matches what the loader makes (a voxel changed)
   or written under other loader settings (another seed) is rebuilt, with the voxels a fresh read gives */
static ssld_src *cache_corpus(const char *d, uint64_t seed)
{
    char roots[160], g[300], p0[320], ix[200];
    snprintf(roots, sizeof roots, "%s/a", d), snprintf(ix, sizeof ix, "%s/ssl.index", d);
    mkdir(d, 0700), mkdir(roots, 0700);
    static const char *const sc[2] = {"PHercTESTA", "PHercTESTB"};
    int bad = 0;
    for (int k = 0; k < 2 && !bad; k++) {
        snprintf(g, sizeof g, "%s/%s", roots, sc[k]), mkdir(g, 0700);
        snprintf(g, sizeof g, "%s/%s/volumes", roots, sc[k]), mkdir(g, 0700);
        snprintf(g, sizeof g, "%s/%s/volumes/2025010%d000000-9.000um-masked.zarr", roots, sc[k], k + 1);
        if (!access(g, F_OK)) continue;   /* made by an earlier call */
        zarr_group_create(g, 0, nullptr);
        snprintf(p0, sizeof p0, "%s/0", g);
        enum { SZ = 160, SY = 192 };
        const int64_t sh[3] = {SZ, SY, SY};
        uint8_t *v = malloc((size_t)SZ * SY * SY);
        for (int i = 0; i < SZ * SY * SY; i++) {
            const int zz = i / (SY * SY), y = i / SY % SY, x = i % SY;
            v[i] = (uint8_t)(fmod(0.8 * zz + 0.5 * y + 0.33 * x + 7 * k, 24) > 12 ? 140 : 56);
        }
        zarr *z = zarr_create(p0, 0, sh, (const int[3]){64, 64, 64}, 0, 9, nullptr);
        bad |= !z || zarr_write(z, (int64_t[3]){0, 0, 0}, sh, v) || zarr_pyramid(g, 6);
        if (z) zarr_close(z);
        free(v);
    }
    ssld_opt o = {.roots = roots, .index = ix, .seed = seed, .std = {96, 64, 2, 32, 3, 0}, .lng = {128, 128, 2, 0, 0, 1}, .threads = 2, .held = ""};
    return bad ? nullptr : ssld_open(&o);
}
static sslw *cache_open(ssld_src *S, const char *path, int *cached)
{
    sslw *w = calloc(1, sizeof *w);
    w->S = S, w->draws = 3;
    *cached = held_open(w, path);
    return w;
}
static int test_sslwcache(void)
{
    char d[96], path[200];
    snprintf(d, sizeof d, "/tmp/ultra_sslwcache_%d", (int)getpid());
    snprintf(path, sizeof path, "%s/held.bin", d);
    ssld_src *S = cache_corpus(d, 9), *S2 = cache_corpus(d, 10);
    int bad = !S || !S2, c[5] = {-1, -1, -1, -1, -1};
    sslw *a = S ? cache_open(S, path, &c[0]) : nullptr, *b = S ? cache_open(S, path, &c[1]) : nullptr;
    size_t same = 0, tot = 0;
    for (int i = 0; a && b && i < a->nh && i < b->nh; i++) tot++, same += a->hn[i] == b->hn[i] && !memcmp(a->hct[i], b->hct[i], (size_t)a->hn[i] * a->hn[i] * a->hn[i]);
    bad |= !a || !b || !a->nh || a->nh != b->nh || same != tot;
    /* one voxel of the first crop changed in the file: the first draw made again differs, so the cache is rebuilt */
    FILE *f = fopen(path, "r+b");
    if (f) {
        int hl = 0;
        bad |= fseek(f, 12, SEEK_SET) || fread(&hl, 4, 1, f) != 1;
        const long at = 12 + 4 + hl + 4 + 8 + 24 + 8 + 1000;   /* magic, head, count, the first crop's header, then into its voxels */
        unsigned char x = 0;
        bad |= fseek(f, at, SEEK_SET) || fread(&x, 1, 1, f) != 1;
        x ^= 0x55;
        bad |= fseek(f, at, SEEK_SET) || fwrite(&x, 1, 1, f) != 1;
        fclose(f);
    } else bad = 1;
    sslw *e = S ? cache_open(S, path, &c[2]) : nullptr;
    bad |= !e || e->nh != a->nh || memcmp(e->hct[0], a->hct[0], (size_t)a->hn[0] * a->hn[0] * a->hn[0]);
    sslw *r = S ? cache_open(S, path, &c[3]) : nullptr;   /* the rebuilt cache serves again */
    sslw *o = S2 ? cache_open(S2, path, &c[4]) : nullptr; /* another seed: the loader's head differs */
    printf("  sslwcache: first start %s, second %s (%zu of %zu crops identical); a changed voxel: %s; then %s; another seed: %s\n", c[0] ? "cache" : "read", c[1] ? "cache" : "read", same, tot,
           c[2] ? "cache" : "read", c[3] ? "cache" : "read", c[4] ? "cache" : "read");
    bad |= c[0] != 0 || c[1] != 1 || c[2] != 0 || c[3] != 1 || c[4] != 0;
    sslw *all[5] = {a, b, e, r, o};
    for (int k = 0; k < 5; k++) {
        if (!all[k]) continue;
        for (int i = 0; i < all[k]->nh; i++) free(all[k]->hct[i]);
        free(all[k]->hct), free(all[k]->hn), free(all[k]->hvol), free(all[k]->hcls), free(all[k]->hgrp), free(all[k]);
    }
    if (S) ssld_close(S);
    if (S2) ssld_close(S2);
    nftw(d, rmcb_w, 8, FTW_DEPTH | FTW_PHYS);
    return bad;
}
ULTRA_TEST(sslwcache);

/* gsslwgather (GPU): the probe's gathered tap values (sslw_gather on the stored MX4 tensors) at random points of a 128^3 window with a
   masked corner equal gnet_tap's whole decoded tensors at the same cells, for the bottleneck, d_3 and d_0 of a random-init net */
static int test_gsslwgather(void)
{
    GPU_TEST_DEV(dev);
    enum { S = 128, NP = 500 };
    const int n[3] = {S, S, S};
    uint8_t *ct = malloc((size_t)S * S * S);
    uint64_t z = 3;
    for (int i = 0; i < S * S * S; i++) {
        const int zz = i / (S * S), y = i / S % S, x = i % S;
        ct[i] = zz < 20 && y < 20 && x < 40 ? 0 : (uint8_t)(60 + (mix(z += 0x9e3779b97f4a7c15ull) >> 58) + 80 * (((zz + y / 2) / 9) & 1));
    }
    net *m = net_open_k(dev, 7, REF_K);
    sslw *w = calloc(1, sizeof *w);
    w->g = net_gnet(m);
    w->prob = malloc((size_t)S * S * S * REF_K);
    GPU_CK(cudaMalloc((void **)&w->dcell, sizeof(int32_t) * NP));
    GPU_CK(cudaMalloc((void **)&w->dfeat, sizeof(float) * NP * 192));
    w->hfeat = malloc(sizeof(float) * NP * 192), w->ffeat = malloc(sizeof(float) * NP * FEATW);
    int (*pt)[3] = malloc(sizeof *pt * NP);
    for (int i = 0; i < NP; i++) for (int a = 0; a < 3; a++) pt[i][a] = (int)(mix(z += 0x9e3779b97f4a7c15ull) % S);
    pt[0][0] = pt[0][1] = pt[0][2] = 1;   /* a masked cell */
    taps(w, ct, S, NET_FEATS, (const int (*)[3])pt, NP, w->ffeat);
    /* the reference: the whole tensors through gnet_tap after the same forward */
    gnet_infer(w->g, nullptr, ct, n, w->prob);
    size_t nd = 0, nz = 0;
    int col = 0;
    for (int k = 0; k < NET_FEATS; k++) {
        const int l = net_feat_lev[k], C = net_feat_ch[k], mm = S >> l;
        const size_t V = (size_t)mm * mm * mm;
        float *d, *h = malloc(sizeof(float) * V * C);
        GPU_CK(cudaMalloc((void **)&d, sizeof(float) * V * C));
        gnet_tap(w->g, l, d);
        gpu_down(h, d, sizeof(float) * V * C);
        cudaFree(d);
        for (int i = 0; i < NP; i++) {
            const size_t c = ((size_t)(pt[i][0] >> l) * mm + (size_t)(pt[i][1] >> l)) * mm + (size_t)(pt[i][2] >> l);
            for (int j = 0; j < C; j++) {
                const float a = w->ffeat[(size_t)i * FEATW + col + j], b = h[c * C + j];
                nd += memcmp(&a, &b, 4) != 0 && (a != 0 || b != 0), nz += a != 0;
            }
        }
        col += C;
        free(h);
    }
    float m0 = 0;
    for (int j = 192 + 128; j < FEATW; j++) m0 = fmaxf(m0, fabsf(w->ffeat[j]));   /* d_0 at the masked point */
    printf("  gather: %d points x %d values: %zu differ from gnet_tap, %zu nonzero; d_0 at a masked cell max |v| %g\n", NP, FEATW, nd, nz, m0);
    const int bad = nd != 0 || nz < (size_t)NP * FEATW / 4 || m0 != 0;
    cudaFree(w->dcell), cudaFree(w->dfeat);
    free(w->hfeat), free(w->ffeat), free(w->prob), free(w), free(pt), free(ct);
    net_close(m);
    return bad;
}
ULTRA_TEST(gsslwgather);

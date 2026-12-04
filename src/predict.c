/* `ultra predict`: p_ink of a checkpoint (its inference EMA) over a box of a CT array, written as a u8 zarr array round(255 p_ink) of the
   box's shape. Tiles of WIN^3 voxels (default 256, a multiple of 32) overlap by 32 voxels on every side (one multiple of the net's coarsest
   stride): each tile keeps its central WIN - 64 voxels per axis, so every kept voxel has at least 32 voxels of context, except where the
   box meets the array's edge or the scan's mask (read as 0, the skip value, as in training). The window gets zfill like every other
   window (NETSPEC 5). Not the evaluation's tiling: eval scores 256^3 crops with no context beyond them (data_eval); this is for looking. */
#include "data.h"
#include "feat.h"
#include "net_gpu.h"
#include "fill.h"
#include "zarr.h"
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { PMARGIN = 32 };

static double pnow(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* the tiles of one axis: kept ranges [k0, k1) of the box, each with its window origin w (box coordinates) */
static int ptiles(int64_t n, int W, int64_t *w, int64_t *k0, int64_t *k1)
{
    const int S = W - 2 * PMARGIN;
    int t = 0;
    for (int64_t a = 0; a < n; a += S, t++) w[t] = a - PMARGIN, k0[t] = a, k1[t] = a + S < n ? a + S : n;
    return t;
}

/* a window read (zarr_read + zfill) on its own thread: the next window is read while the net runs on this one */
typedef struct { zarr *z; int64_t o[3]; int W, rc; uint8_t *ct; double t; } wread;
static void *wread_run(void *a)
{
    wread *r = a;
    const double t = pnow();
    const int64_t wv[3] = {r->W, r->W, r->W};
    r->rc = zarr_read(r->z, r->o, wv, r->ct);
    if (!r->rc) zfill(r->ct, (const int[3]){r->W, r->W, r->W});
    r->t = pnow() - t;
    return nullptr;
}
static int predict_box(net *m, zarr *z, const int64_t lo[3], const int64_t n[3], int W, double ipi, uint8_t *out)
{
    int64_t w[3][512], k0[3][512], k1[3][512];
    int nt[3];
    for (int a = 0; a < 3; a++) {
        if ((n[a] + W - 2 * PMARGIN - 1) / (W - 2 * PMARGIN) > 512) { fprintf(stderr, "predict: box too large\n"); return -1; }
        nt[a] = ptiles(n[a], W, w[a], k0[a], k1[a]);
    }
    const int wn[3] = {W, W, W}, NT = nt[0] * nt[1] * nt[2];
    const size_t V = (size_t)W * W * W;
    uint8_t *ct[2] = {malloc(V), malloc(V)}, *prob = malloc(V * 3);
    double tr = 0, ti = 0, tc = 0, tw = 0;   /* seconds reading (on the reader), in the net, keeping, waiting for a read */
    /* the prior correction (data.h) on the kept voxels only, as they are copied: one table lookup per voxel */
    uint16_t *T = ipi > 0 && ipi < 1 ? malloc(65536 * sizeof *T) : nullptr;
    if (T) ink_prior_table(ipi, T);
    wread rd[2] = {};
    pthread_t th;
    int bad = 0;
    for (int t = 0; t <= NT && !bad; t++) {
        /* window t is read (or being read) into ct[t & 1]; start window t + 1, run window t */
        if (t < NT) {
            const int i = t / (nt[1] * nt[2]), j = t / nt[2] % nt[1], k = t % nt[2];
            rd[t & 1] = (wread){z, {lo[0] + w[0][i], lo[1] + w[1][j], lo[2] + w[2][k]}, W, 0, ct[t & 1], 0};
            if (!t) wread_run(&rd[0]);
            else if (pthread_create(&th, nullptr, wread_run, &rd[t & 1])) wread_run(&rd[t & 1]), th = 0;
        }
        if (t) {   /* window t - 1 */
            const int u = t - 1, i = u / (nt[1] * nt[2]), j = u / nt[2] % nt[1], k = u % nt[2];
            double c = pnow();
            net_infer(m, ct[u & 1], wn, prob);
            ti += pnow() - c, c = pnow();
            const uint8_t *pi = prob + 2 * V, *pp = prob + V;
            const int64_t L = k1[2][k] - k0[2][k];
            for (int64_t zz = k0[0][i]; zz < k1[0][i]; zz++)
                for (int64_t yy = k0[1][j]; yy < k1[1][j]; yy++) {
                    const size_t src = ((size_t)(zz - w[0][i]) * W + (size_t)(yy - w[1][j])) * W + (size_t)(k0[2][k] - w[2][k]);
                    uint8_t *o = out + ((size_t)zz * n[1] + yy) * n[2] + k0[2][k];
                    if (!T) memcpy(o, pi + src, (size_t)L);
                    else
                        for (int64_t x = 0; x < L; x++) o[x] = (uint8_t)T[pi[src + x] << 8 | pp[src + x]];   /* p_ink on the training zone's ink prior */
                }
            tc += pnow() - c;
        }
        if (t && t < NT) {
            const double c = pnow();
            if (th) pthread_join(th, nullptr);
            tw += pnow() - c;
        }
        if (t < NT) tr += rd[t & 1].t, bad = rd[t & 1].rc != 0;
    }
    fprintf(stderr, "predict: %d windows of %d^3: read %.2f s (on the reader thread, the net waited %.2f s of it), net %.2f s, keep %.2f s\n", NT, W, tr, tw, ti, tc);
    free(ct[0]), free(ct[1]), free(prob), free(T);
    return bad ? -1 : 0;
}

static int cmd_predict(int argc, char **argv)
{
    const char *ctp = nullptr, *ck = nullptr, *out = nullptr, *boxs = nullptr;
    int gpu = -1, W = 256;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) goto usage;
        const char *k = argv[i], *v = argv[i + 1];
        if (!strcmp(k, "--ct")) ctp = v;
        else if (!strcmp(k, "--ckpt")) ck = v;
        else if (!strcmp(k, "--gpu")) gpu = atoi(v);
        else if (!strcmp(k, "--out")) out = v;
        else if (!strcmp(k, "--box")) boxs = v;
        else if (!strcmp(k, "--win")) W = atoi(v);
        else goto usage;
    }
    long long b[6];
    if (!ctp || !ck || !out || !boxs || sscanf(boxs, "%lld,%lld,%lld,%lld,%lld,%lld", &b[0], &b[1], &b[2], &b[3], &b[4], &b[5]) != 6 || W < 128 || W % 32)
        goto usage;
    const int64_t lo[3] = {b[0], b[1], b[2]}, n[3] = {b[3], b[4], b[5]};
    if (n[0] < 1 || n[1] < 1 || n[2] < 1 || (double)n[0] * n[1] * n[2] > 4e9) { fprintf(stderr, "predict: box sides 1 .. , at most 4 Gvox\n"); return 2; }
    zarr *z = zarr_open(ctp, nullptr, 0);
    if (!z) return 1;
    net *m = feat_net(ck, 1, gpu, nullptr);
    if (!m) return 1;
    if (net_gnet(m)) gnet_keep(net_gnet(m), 0);   /* no feature is read after a window: its activations are freed as they are consumed */
    uint8_t *o = calloc((size_t)n[0] * n[1] * n[2], 1);
    const double t0 = pnow();
    const double ipi = ckpt_ink_prior(ck);
    if (!(ipi > 0 && ipi < 1)) fprintf(stderr, "predict: %s has no ink prior (ink_prior or class_weight line): p_ink is not prior-corrected\n", ck);
    if (predict_box(m, z, lo, n, W, ipi, o)) { fprintf(stderr, "predict: cannot read %s\n", ctp); return 1; }
    char at[8192];
    snprintf(at, sizeof at, "{\"tool\": \"ultra predict\", \"ckpt\": \"%s\", \"ct\": \"%s\", \"box_zyx\": [%lld, %lld, %lld], \"size_zyx\": [%lld, %lld, %lld],"
             " \"win\": %d, \"margin\": %d, \"ink_prior\": %.6g, \"values\": \"round(255 p_ink), inference EMA, ink-vs-papyrus odds times pi / (1 - pi)\"}", ck, ctp,
             b[0], b[1], b[2], b[3], b[4], b[5], W, PMARGIN, ipi > 0 && ipi < 1 ? ipi : -1.0);
    const int ch[3] = {128, 128, 128};
    zarr *zo = zarr_create(out, 0, n, ch, 1, zarr_voxel_um(z), at);
    const int bad = !zo || zarr_write(zo, (int64_t[3]){0, 0, 0}, n, o);
    if (zo) zarr_close(zo);
    printf("predict: %s box %lld,%lld,%lld size %lld,%lld,%lld -> %s, %.1f s (%s)\n", ctp, b[0], b[1], b[2], b[3], b[4], b[5], out, pnow() - t0, gpu < 0 ? "cpu" : "gpu");
    free(o);
    net_close(m);
    zarr_close(z);
    return bad;
usage:
    fprintf(stderr, "usage: ultra predict --ckpt CKPT --ct ARRAY --box z0,y0,x0,nz,ny,nx --out ARRAY [--gpu G] [--win 256]\n");
    return 2;
}
ULTRA_CMD(predict, cmd_predict, "predict: --ckpt CKPT --ct ARRAY --box z0,y0,x0,nz,ny,nx --out ARRAY [--gpu G] [--win 256]: p_ink of a checkpoint over a box, as a u8 zarr array");

/* the tiles cover the box exactly once (disjoint kept ranges, union [0, n)), each kept range lies PMARGIN inside its window except at
   the box's ends; and a box that one window holds equals that window's own inference (random-init net on the CPU reference, a
   synthetic CT on disk) */
#include <ftw.h>
#include <unistd.h>
static int prm(const char *p, const struct stat *, int f, struct FTW *) { return f == FTW_DP ? rmdir(p) : unlink(p); }
static int test_predict(void)
{
    int bad = 0;
    for (int64_t n = 1; n <= 700; n += 37)
        for (int W = 128; W <= 256; W += 128) {
            int64_t w[64], k0[64], k1[64], at = 0;
            const int t = ptiles(n, W, w, k0, k1);
            for (int i = 0; i < t; i++) {
                bad |= k0[i] != at || k1[i] <= k0[i] || k0[i] - w[i] != PMARGIN || w[i] + W - k1[i] < PMARGIN;
                at = k1[i];
            }
            bad |= at != n;
        }
    char d[96];
    snprintf(d, sizeof d, "/tmp/ultra_test_predict.%d.zarr", (int)getpid());
    const int64_t S[3] = {176, 176, 176};
    uint8_t *ct = malloc((size_t)S[0] * S[1] * S[2]);
    for (int64_t z = 0; z < S[0]; z++)
        for (int64_t y = 0; y < S[1]; y++)
            for (int64_t x = 0; x < S[2]; x++)
                ct[(z * S[1] + y) * S[2] + x] = (uint8_t)(100 + 60 * sin(0.3 * z) * cos(0.2 * y + 0.1 * x) + (x * 7 + y * 3 + z) % 11);
    zarr *z = zarr_create(d, 0, S, (const int[3]){64, 64, 64}, 0, 9.6, nullptr);
    bad |= !z || zarr_write(z, (int64_t[3]){0, 0, 0}, S, ct);
    if (z) zarr_close(z);
    z = zarr_open(d, nullptr, 0);
    net *m = net_open(-1, 1);
    const int64_t lo[3] = {40, 40, 40}, n[3] = {64, 64, 64};
    uint8_t *o = malloc(64 * 64 * 64), *wct = malloc(128 * 128 * 128), *prob = malloc((size_t)3 * 128 * 128 * 128);
    bad |= !z || predict_box(m, z, lo, n, 128, NAN, o);
    bad |= zarr_read(z, (int64_t[3]){8, 8, 8}, (int64_t[3]){128, 128, 128}, wct);
    zfill(wct, (const int[3]){128, 128, 128});
    net_infer(m, wct, (const int[3]){128, 128, 128}, prob);
    int dmax = 0;
    for (int a = 0; a < 64; a++)
        for (int b = 0; b < 64; b++)
            for (int c = 0; c < 64; c++) {
                const int e = abs(o[(a * 64 + b) * 64 + c] - prob[2 * 128 * 128 * 128 + ((size_t)(a + 32) * 128 + b + 32) * 128 + c + 32]);
                dmax = e > dmax ? e : dmax;
            }
    printf("  predict: tiles cover every box once; one-window box vs that window's inference: max |difference| %d of 255\n", dmax);
    bad |= dmax > 1;
    net_close(m);
    if (z) zarr_close(z);
    free(ct), free(o), free(wct), free(prob);
    nftw(d, prm, 16, FTW_DEPTH | FTW_PHYS);
    return bad;
}
ULTRA_TEST(predict);

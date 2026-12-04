/* `ultra predict`: p_ink of a checkpoint (its inference EMA) over a box of a CT array, written as a u8 zarr array round(255 p_ink) of the
   box's shape. Tiles of WIN^3 voxels (default 256, a multiple of 32) overlap by 32 voxels on every side (one multiple of the net's coarsest
   stride): each tile keeps its central WIN - 64 voxels per axis, so every kept voxel has at least 32 voxels of context, except where the
   box meets the array's edge or the scan's mask (read as 0, the skip value, as in training). The window gets zfill like every other
   window (NETSPEC 5). Not the evaluation's tiling: eval scores 256^3 crops with no context beyond them (data_eval); this is for looking. */
#include "data.h"
#include "feat.h"
#include "net_gpu.h"
#include <cuda_runtime_api.h>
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
/* the output written while the net runs: each window's kept block is one chunk of the output array (chunks of WIN - 64, on the
   tiles' grid), queued to a pool of writer threads that compress and store it (zarr_write of distinct chunks runs concurrently); the
   queue holds at most a block per writer and two more, then the net waits for room */
typedef struct { int64_t lo[3], n[3]; uint8_t *b; } wblk;
typedef struct {
    zarr *zo;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    wblk *q;
    int cap, head, len, stop, fail, nth;
    pthread_t th[16];
    double tw;   /* seconds the net waited for room */
} wpool;
static void *wpool_run(void *a)
{
    wpool *p = a;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (!p->len && !p->stop) pthread_cond_wait(&p->cv, &p->mu);
        if (!p->len) { pthread_mutex_unlock(&p->mu); return nullptr; }
        const wblk w = p->q[p->head];
        p->head = (p->head + 1) % p->cap, p->len--;
        pthread_cond_broadcast(&p->cv);
        pthread_mutex_unlock(&p->mu);
        const int rc = zarr_write(p->zo, w.lo, w.n, w.b);
        free(w.b);
        if (rc) { pthread_mutex_lock(&p->mu); p->fail = 1; pthread_mutex_unlock(&p->mu); }
    }
}
static void wpool_open(wpool *p, zarr *zo)
{
    *p = (wpool){.zo = zo};
    const long t = ultra_threads();
    p->nth = t < 1 ? 1 : t > 16 ? 16 : (int)t;
    p->cap = p->nth + 2;
    p->q = calloc((size_t)p->cap, sizeof *p->q);
    pthread_mutex_init(&p->mu, nullptr), pthread_cond_init(&p->cv, nullptr);
    for (int i = 0; i < p->nth; i++) pthread_create(&p->th[i], nullptr, wpool_run, p);
}
static void wpool_put(wpool *p, const int64_t lo[3], const int64_t n[3], uint8_t *b)
{
    const double t = pnow();
    pthread_mutex_lock(&p->mu);
    while (p->len == p->cap) pthread_cond_wait(&p->cv, &p->mu);
    p->q[(p->head + p->len) % p->cap] = (wblk){{lo[0], lo[1], lo[2]}, {n[0], n[1], n[2]}, b};
    p->len++;
    pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);
    p->tw += pnow() - t;
}
static int wpool_close(wpool *p)   /* drains the queue; 0, or -1 if a write failed */
{
    pthread_mutex_lock(&p->mu);
    p->stop = 1;
    pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);
    for (int i = 0; i < p->nth; i++) pthread_join(p->th[i], nullptr);
    pthread_mutex_destroy(&p->mu), pthread_cond_destroy(&p->cv);
    free(p->q);
    return p->fail ? -1 : 0;
}
/* p_ink over the box: into out (the box's u8 array), or streamed into the output array zo (out nullptr; zo's chunks WIN - 64) */
static int predict_box(net *m, zarr *z, const int64_t lo[3], const int64_t n[3], int W, double ipi, uint8_t *out, zarr *zo)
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
    wpool wp;
    if (!out) wpool_open(&wp, zo);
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
            const int64_t L = k1[2][k] - k0[2][k], bo[3] = {k0[0][i], k0[1][j], k0[2][k]}, bn[3] = {k1[0][i] - bo[0], k1[1][j] - bo[1], L};
            uint8_t *blk = out ? nullptr : malloc((size_t)bn[0] * bn[1] * bn[2]);
            for (int64_t zz = k0[0][i]; zz < k1[0][i]; zz++)
                for (int64_t yy = k0[1][j]; yy < k1[1][j]; yy++) {
                    const size_t src = ((size_t)(zz - w[0][i]) * W + (size_t)(yy - w[1][j])) * W + (size_t)(k0[2][k] - w[2][k]);
                    uint8_t *o = out ? out + ((size_t)zz * n[1] + yy) * n[2] + k0[2][k] : blk + ((size_t)(zz - bo[0]) * bn[1] + (yy - bo[1])) * L;
                    if (!T) memcpy(o, pi + src, (size_t)L);
                    else
                        for (int64_t x = 0; x < L; x++) o[x] = (uint8_t)T[pi[src + x] << 8 | pp[src + x]];   /* p_ink on the training zone's ink prior */
                }
            if (blk) wpool_put(&wp, bo, bn, blk);
            tc += pnow() - c;
        }
        if (t && t < NT) {
            const double c = pnow();
            if (th) pthread_join(th, nullptr);
            tw += pnow() - c;
        }
        if (t < NT) tr += rd[t & 1].t, bad = rd[t & 1].rc != 0;
    }
    double tq = 0;
    if (!out) {
        tq = wp.tw;
        const double c = pnow();
        bad |= wpool_close(&wp) != 0;
        tq += pnow() - c;
    }
    fprintf(stderr, "predict: %d windows of %d^3: read %.2f s (on the reader thread, the net waited %.2f s of it), net %.2f s, keep %.2f s, "
                    "writes waited for %.2f s\n", NT, W, tr, tw, ti, tc, tq);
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
    if (!ctp || !ck || !out || !boxs || sscanf(boxs, "%lld,%lld,%lld,%lld,%lld,%lld", &b[0], &b[1], &b[2], &b[3], &b[4], &b[5]) != 6 || (W && (W < 128 || W % 32)))
        goto usage;
    const int64_t lo[3] = {b[0], b[1], b[2]}, n[3] = {b[3], b[4], b[5]};
    if (n[0] < 1 || n[1] < 1 || n[2] < 1) { fprintf(stderr, "predict: box sides 1 ..\n"); return 2; }
    zarr *z = zarr_open(ctp, nullptr, 0);
    if (!z) return 1;
    net *m = feat_net(ck, 1, gpu, nullptr);
    if (!m) return 1;
    if (net_gnet(m)) gnet_keep(net_gnet(m), 0);   /* no feature is read after a window: its activations are freed as they are consumed */
    if (!W) {   /* the largest window whose inference arena fits the device memory free now, no larger than the box needs */
        int64_t mx = n[0] > n[1] ? n[0] : n[1];
        mx = mx > n[2] ? mx : n[2];
        const int cap = (int)((mx + 2 * PMARGIN + 31) / 32 * 32);
        W = 128;
        if (net_gnet(m)) {
            size_t fr, tot;
            GPU_CK(cudaMemGetInfo(&fr, &tot));
            const ref *r = net_gnet(m)->r;
            while (W + 32 <= cap && gnet_bytes_call(r, (const int[3]){W + 32, W + 32, W + 32}, 0, -1, 0, 0) + ((size_t)256 << 20) < fr) W += 32;
            fprintf(stderr, "predict: --win 0: window %d^3 (arena %.2f GB of %.2f GB free)\n", W, gnet_bytes_call(r, (const int[3]){W, W, W}, 0, -1, 0, 0) * 1e-9, fr * 1e-9);
        } else W = 256 < cap ? 256 : cap < 128 ? 128 : cap;
    }
    const double t0 = pnow();
    const double ipi = ckpt_ink_prior(ck);
    if (!(ipi > 0 && ipi < 1)) fprintf(stderr, "predict: %s has no ink prior (ink_prior or class_weight line): p_ink is not prior-corrected\n", ck);
    char at[8192];
    snprintf(at, sizeof at, "{\"tool\": \"ultra predict\", \"ckpt\": \"%s\", \"ct\": \"%s\", \"box_zyx\": [%lld, %lld, %lld], \"size_zyx\": [%lld, %lld, %lld],"
             " \"win\": %d, \"margin\": %d, \"ink_prior\": %.6g, \"values\": \"round(255 p_ink), inference EMA, ink-vs-papyrus odds times pi / (1 - pi)\"}", ck, ctp,
             b[0], b[1], b[2], b[3], b[4], b[5], W, PMARGIN, ipi > 0 && ipi < 1 ? ipi : -1.0);
    const int S = W - 2 * PMARGIN, ch[3] = {S, S, S};   /* one chunk per window's kept block: written as the windows finish */
    zarr *zo = zarr_create(out, 0, n, ch, 1, zarr_voxel_um(z), at);
    const int bad = !zo || predict_box(m, z, lo, n, W, ipi, nullptr, zo);
    if (bad) fprintf(stderr, "predict: cannot read %s or write %s\n", ctp, out);
    if (zo) zarr_close(zo);
    printf("predict: %s box %lld,%lld,%lld size %lld,%lld,%lld -> %s, %.1f s (%s)\n", ctp, b[0], b[1], b[2], b[3], b[4], b[5], out, pnow() - t0, gpu < 0 ? "cpu" : "gpu");
    net_close(m);
    zarr_close(z);
    return bad;
usage:
    fprintf(stderr, "usage: ultra predict --ckpt CKPT --ct ARRAY --box z0,y0,x0,nz,ny,nx --out ARRAY [--gpu G] [--win 256 | 0: the largest that fits the GPU]\n");
    return 2;
}
ULTRA_CMD(predict, cmd_predict, "predict: --ckpt CKPT --ct ARRAY --box z0,y0,x0,nz,ny,nx --out ARRAY [--gpu G] [--win 256 | 0: the largest that fits the GPU]: p_ink of a checkpoint over a box, as a u8 zarr array");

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
    bad |= !z || predict_box(m, z, lo, n, 128, NAN, o, nullptr);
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
    /* the streamed output (writer pool, chunks of a window's kept block, an edge chunk short) against the in-memory box, two windows */
    {
        const int64_t n2[3] = {64, 100, 64};
        const size_t V2 = (size_t)n2[0] * n2[1] * n2[2];
        uint8_t *a = malloc(V2), *b2 = malloc(V2);
        char d2[128];
        snprintf(d2, sizeof d2, "%s.out", d);
        zarr *zo = zarr_create(d2, 0, n2, (const int[3]){64, 64, 64}, 1, 9.6, nullptr);
        bad |= !z || !zo || predict_box(m, z, lo, n2, 128, 0.2, a, nullptr) || predict_box(m, z, lo, n2, 128, 0.2, nullptr, zo);
        if (zo) zarr_close(zo);
        zo = zarr_open(d2, nullptr, 0);
        bad |= !zo || zarr_read(zo, (int64_t[3]){0, 0, 0}, n2, b2);
        size_t diff = 0;
        for (size_t v = 0; v < V2; v++) diff += abs(a[v] - b2[v]) > 1;
        printf("  predict: streamed output vs in-memory box: %zu of %zu voxels differ by more than 1\n", diff, V2);
        bad |= diff != 0;
        if (zo) zarr_close(zo);
        free(a), free(b2);
        nftw(d2, prm, 16, FTW_DEPTH | FTW_PHYS);
    }
    net_close(m);
    if (z) zarr_close(z);
    free(ct), free(o), free(wct), free(prob);
    nftw(d, prm, 16, FTW_DEPTH | FTW_PHYS);
    return bad;
}
ULTRA_TEST(predict);

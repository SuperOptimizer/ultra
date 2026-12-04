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
#include "ckpt.h"
#include "zarr.h"
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <ftw.h>
#include <sys/stat.h>
#include <unistd.h>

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
    for (int i = 0; i < p->nth; i++) ultra_spawn(&p->th[i], wpool_run, p, "predict pool");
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

/* ---------- the prize mode: one crop ---------- */
/* p_ink of one crop as one window: only the crop's CT is read (nothing beyond it), zfill runs on the crop alone, and zeros (the
   skip value) fill the window beyond it. The window: each side of the crop rounded up to a multiple of 32, or W^3 when W > 0 (a
   fixed size: --win or the checkpoint's infer_win). The zeros beyond the crop are masked cells whose activations are zero, as the
   convs' own padding, so the result does not depend on how far the window extends (test predict_crop). On the GPU the window runs
   in z-slabs when its arena does not fit the device memory free (gnet_infer_slab: the same bytes; the free memory picks the slab
   size, never the window). out: the crop's u8 round(255 p_ink), prior-corrected with ipi (0 < ipi < 1). 0, or -1 */
static int pcrop_slab;   /* test: z-slabs of this many planes whatever the free memory (0: as it fits) */
static int predict_crop(net *m, zarr *z, const int64_t lo[3], const int64_t n[3], int W, double ipi, uint8_t *out)
{
    int w[3];
    for (int a = 0; a < 3; a++) {
        w[a] = W > 0 ? W : (int)((n[a] + 31) / 32 * 32);
        if (n[a] < 1 || n[a] > w[a]) { fprintf(stderr, "predict: crop side %lld does not fit the window side %d\n", (long long)n[a], w[a]); return -1; }
    }
    const size_t V = (size_t)n[0] * n[1] * n[2], Vw = (size_t)w[0] * w[1] * w[2];
    uint8_t *c = malloc(V), *ct = calloc(Vw, 1), *prob = malloc(3 * Vw);
    uint16_t *T = malloc(65536 * sizeof *T);
    int bad = !c || !ct || !prob || !T;
    if (!bad && zarr_read(z, lo, n, c)) { fprintf(stderr, "predict: cannot read the crop\n"); bad = 1; }
    if (!bad) {
        zfill(c, (const int[3]){(int)n[0], (int)n[1], (int)n[2]});
        for (int64_t zz = 0; zz < n[0]; zz++)
            for (int64_t y = 0; y < n[1]; y++) memcpy(ct + ((size_t)zz * w[1] + y) * w[2], c + ((size_t)zz * n[1] + y) * n[2], (size_t)n[2]);
        gnet *g = net_gnet(m);
        size_t fr = 0, tot;
        if (g) GPU_CK(cudaMemGetInfo(&fr, &tot));
        const size_t room = fr > ((size_t)256 << 20) ? fr - ((size_t)256 << 20) : 0;
        if (g && pcrop_slab) gnet_infer_slab(g, nullptr, ct, w, prob, pcrop_slab);
        else if (!g || gnet_bytes_call(g->r, w, 0, -1, 0, 0) <= room) net_infer(m, ct, w, prob);
        else {   /* the largest even slab that fits */
            int S = w[0] & ~1;
            while (S > 8 && gnet_bytes_slab(g->r, w, S) > room) S = S > 64 ? S - 32 : S - 8;
            if (gnet_bytes_slab(g->r, w, S) > room) {
                fprintf(stderr, "predict: a %dx%dx%d window does not fit %.2f GB free, even in slabs of %d planes\n", w[0], w[1], w[2], fr * 1e-9, S);
                bad = 1;
            } else {
                fprintf(stderr, "predict: window %dx%dx%d in z-slabs of %d planes (%.2f GB free)\n", w[0], w[1], w[2], S, fr * 1e-9);
                gnet_infer_slab(g, nullptr, ct, w, prob, S);
            }
        }
    }
    if (!bad) {
        ink_prior_table(ipi, T);
        const uint8_t *pi = prob + 2 * Vw, *pp = prob + Vw;
        for (int64_t zz = 0; zz < n[0]; zz++)
            for (int64_t y = 0; y < n[1]; y++) {
                const size_t s = ((size_t)zz * w[1] + y) * w[2];
                uint8_t *o = out + ((size_t)zz * n[1] + y) * n[2];
                for (int64_t x = 0; x < n[2]; x++) o[x] = (uint8_t)T[pi[s + x] << 8 | pp[s + x]];
            }
    }
    free(c), free(ct), free(prob), free(T);
    return bad ? -1 : 0;
}
/* the output directory: absent; or ours (its array 0 written by ultra predict) and either incomplete (stale chunks of a run that
   stopped: cleared) or, with overwrite, complete (cleared). Anything else is refused. 0: absent now, -1: refused */
static const char PDONE[] = "ultra_complete.json";
static int prm(const char *p, const struct stat *, int f, struct FTW *) { return f == FTW_DP ? rmdir(p) : unlink(p); }
static int out_ready(const char *out, int overwrite)
{
    struct stat st;
    if (stat(out, &st)) return 0;
    char p[4096], buf[4096] = "";
    snprintf(p, sizeof p, "%s/0/.zattrs", out);
    FILE *f = fopen(p, "r");
    const size_t nb = f ? fread(buf, 1, sizeof buf - 1, f) : 0;
    if (f) fclose(f);
    buf[nb] = 0;
    if (!strstr(buf, "\"tool\": \"ultra predict\"")) {
        fprintf(stderr, "predict: %s exists and is not an output of ultra predict: refused\n", out);
        return -1;
    }
    snprintf(p, sizeof p, "%s/%s", out, PDONE);
    const int done = !stat(p, &st);
    if (done && !overwrite) { fprintf(stderr, "predict: %s is complete already (--overwrite to compute it again)\n", out); return -1; }
    fprintf(stderr, "predict: clearing %s (%s)\n", out, done ? "--overwrite" : "incomplete: a run that stopped");
    if (nftw(out, prm, 16, FTW_DEPTH | FTW_PHYS)) { fprintf(stderr, "predict: cannot clear %s\n", out); return -1; }
    return 0;
}
static int put_file(const char *dir, const char *name, const char *text)   /* through a temporary name: complete or absent */
{
    char p[4096], t[4200];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    snprintf(t, sizeof t, "%s.tmp", p);
    FILE *f = fopen(t, "w");
    if (!f) return -1;
    const int bad = fputs(text, f) < 0;
    if (fclose(f) || bad || rename(t, p)) return -1;
    return 0;
}
/* ultra predict --crop: the prize mode (above); the output an OME-Zarr v2 group, array 0 the crop's shape, its marker written last */
static int cmd_crop(const char *ctp, const char *ck, const char *out, const long long b[6], int gpu, int W, double um, int overwrite)
{
    const int64_t lo[3] = {b[0], b[1], b[2]}, n[3] = {b[3], b[4], b[5]};
    zarr *z = zarr_open(ctp, nullptr, 0);
    if (!z) return 1;
    if (!(um > 0)) um = zarr_voxel_um(z);
    if (!(um > 0)) { fprintf(stderr, "predict: %s has no voxel size: pass --um\n", ctp); zarr_close(z); return 2; }
    const int64_t mx = (int64_t)floor(2500 / um + 1e-9);   /* 2.5 mm a side */
    for (int a = 0; a < 3; a++)
        if (n[a] < 1 || n[a] > mx) {
            fprintf(stderr, "predict: crop sides 1 .. %lld voxels (2.5 mm at %.4g um), not %lld\n", (long long)mx, um, (long long)n[a]);
            zarr_close(z);
            return 2;
        }
    const double ipi = ckpt_ink_prior(ck);
    ckpt *k = ckpt_read(ck);
    const char *iw = k ? ckpt_key(k, "infer_win") : nullptr;
    if (!W && iw) W = atoi(iw);
    ckpt_free(k);
    if (!(ipi > 0 && ipi < 1)) {
        fprintf(stderr, "predict: %s has no ink prior (ink_prior or class_weight line): the prize output needs it\n", ck);
        zarr_close(z);
        return 2;
    }
    if (W && (W % 32 || W < 32)) { fprintf(stderr, "predict: window %d: a multiple of 32\n", W); zarr_close(z); return 2; }
    if (out_ready(out, overwrite)) { zarr_close(z); return 1; }
    net *m = feat_net(ck, 1, gpu, nullptr);
    if (!m) { zarr_close(z); return 1; }
    if (net_gnet(m)) gnet_keep(net_gnet(m), 0);
    const double t0 = pnow();
    uint8_t *o = malloc((size_t)n[0] * n[1] * n[2]);
    char at[8192], p[4096];
    int bad = !o || predict_crop(m, z, lo, n, W, ipi, o);
    const int nt = snprintf(at, sizeof at, "{\"tool\": \"ultra predict\", \"mode\": \"crop\", \"ckpt\": \"%s\", \"ct\": \"%s\", \"crop_zyx\": [%lld, %lld, %lld],"
                            " \"size_zyx\": [%lld, %lld, %lld], \"win\": %d, \"voxel_um\": %.6g, \"ink_prior\": %.6g, \"values\": \"round(255 p_ink), "
                            "inference EMA, ink-vs-papyrus odds times pi / (1 - pi)\"}", ck, ctp, b[0], b[1], b[2], b[3], b[4], b[5], W, um, ipi);
    if (nt >= (int)sizeof at) { fprintf(stderr, "predict: paths too long for the attributes\n"); bad = 1; }
    if (!bad && mkdir(out, 0777)) { fprintf(stderr, "predict: cannot create %s\n", out); bad = 1; }
    if (!bad) {   /* array 0 in chunks of up to 128^3, the group's metadata, then the marker */
        snprintf(p, sizeof p, "%s/0", out);
        const int ch[3] = {n[0] < 128 ? (int)n[0] : 128, n[1] < 128 ? (int)n[1] : 128, n[2] < 128 ? (int)n[2] : 128};
        zarr *zo = zarr_create(p, 0, n, ch, 1, um, at);
        bad = !zo || zarr_write(zo, (const int64_t[3]){0, 0, 0}, n, o);
        if (zo) zarr_close(zo);
        bad = bad || zarr_pyramid(out, 1) || put_file(out, PDONE, at);
        if (bad) fprintf(stderr, "predict: cannot write %s\n", out);
    }
    printf("predict: %s crop %lld,%lld,%lld size %lld,%lld,%lld -> %s, %.1f s (%s)%s\n", ctp, b[0], b[1], b[2], b[3], b[4], b[5], out, pnow() - t0,
           gpu < 0 ? "cpu" : "gpu", bad ? ": FAILED" : "");
    free(o);
    net_close(m);
    zarr_close(z);
    return bad;
}

static int cmd_predict(int argc, char **argv)
{
    const char *ctp = nullptr, *ck = nullptr, *out = nullptr, *boxs = nullptr, *crops = nullptr;
    int gpu = -1, W = -1, cpu = 0, overwrite = 0;
    double um = 0;
    for (int i = 1; i < argc; i++) {
        const char *k = argv[i], *v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (!strcmp(k, "--cpu")) { cpu = 1; continue; }
        if (!strcmp(k, "--overwrite")) { overwrite = 1; continue; }
        if (!v) goto usage;
        i++;
        if (!strcmp(k, "--ct")) ctp = v;
        else if (!strcmp(k, "--ckpt")) ck = v;
        else if (!strcmp(k, "--gpu")) gpu = atoi(v);
        else if (!strcmp(k, "--out")) out = v;
        else if (!strcmp(k, "--box")) boxs = v;
        else if (!strcmp(k, "--crop")) crops = v;
        else if (!strcmp(k, "--win")) W = atoi(v);
        else if (!strcmp(k, "--um")) um = atof(v);
        else goto usage;
    }
    if ((gpu < 0) == !cpu) { fprintf(stderr, "predict: name the device: --gpu G, or --cpu for the CPU reference net (hours per crop)\n"); return 2; }
    long long b[6];
    if (crops) {
        if (!ctp || !ck || !out || boxs || sscanf(crops, "%lld,%lld,%lld,%lld,%lld,%lld", &b[0], &b[1], &b[2], &b[3], &b[4], &b[5]) != 6) goto usage;
        return cmd_crop(ctp, ck, out, b, gpu, W < 0 ? 0 : W, um, overwrite);
    }
    if (W < 0) W = 256;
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
    fprintf(stderr, "usage: ultra predict --ckpt CKPT --ct ARRAY (--gpu G | --cpu)\n"
                    "         --crop z0,y0,x0,nz,ny,nx --out GROUP [--win W] [--um UM] [--overwrite]   the prize mode: one crop of at most 2.5 mm a side\n"
                    "         --box z0,y0,x0,nz,ny,nx --out ARRAY [--win 256 | 0: the largest that fits the GPU]   a box in overlapping tiles, for looking\n");
    return 2;
}
ULTRA_CMD(predict, cmd_predict, "predict: --ckpt CKPT --ct ARRAY (--gpu G | --cpu) (--crop z0,y0,x0,nz,ny,nx --out GROUP [--win W] [--um UM] [--overwrite] | --box z0,y0,x0,nz,ny,nx --out ARRAY [--win 256 | 0]): p_ink of a checkpoint over one prize crop (OME-Zarr, completion marker last) or a box");

/* the tiles cover the box exactly once (disjoint kept ranges, union [0, n)), each kept range lies PMARGIN inside its window except at
   the box's ends; and a box that one window holds equals that window's own inference (random-init net on the CPU reference, a
   synthetic CT on disk) */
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

/* the prize mode reads only its crop: a crop inside a larger array gives the same bytes as that crop alone (an array of its own,
   the larger array's CT outside the crop made different, so any read beyond the crop would show); the result does not depend on how
   far the window extends (the crop padded to the next multiple of 32 against --win 128); the CPU reference net, random weights.
   Then the command itself (below) */
static int pcrop_run(int dev)
{
    int bad = 0;
    char d[96], e[112];
    snprintf(d, sizeof d, "/tmp/ultra_test_pcrop.%d.zarr", (int)getpid());
    snprintf(e, sizeof e, "%s.alone", d);
    const int64_t S[3] = {160, 160, 160}, lo[3] = {37, 21, 50}, n[3] = {70, 64, 90};
    const size_t V = (size_t)S[0] * S[1] * S[2], Vc = (size_t)n[0] * n[1] * n[2];
    uint8_t *ct = malloc(V), *c = malloc(Vc), *o[3] = {malloc(Vc), malloc(Vc), malloc(Vc)};
    for (int64_t z = 0; z < S[0]; z++)
        for (int64_t y = 0; y < S[1]; y++)
            for (int64_t x = 0; x < S[2]; x++) {
                const int in = z >= lo[0] && z < lo[0] + n[0] && y >= lo[1] && y < lo[1] + n[1] && x >= lo[2] && x < lo[2] + n[2];
                uint8_t v = (uint8_t)(100 + 60 * sin(0.3 * z) * cos(0.2 * y + 0.1 * x) + (x * 7 + y * 3 + z) % 11);
                if (!in) v = (uint8_t)(255 - v / 2);   /* outside the crop: other CT */
                if ((x * 13 + y * 7 + z) % 97 == 0) v = 0;   /* a few zero voxels for zfill */
                ct[(z * S[1] + y) * S[2] + x] = v;
                if (in) c[((z - lo[0]) * n[1] + y - lo[1]) * n[2] + x - lo[2]] = v;
            }
    zarr *z = zarr_create(d, 0, S, (const int[3]){64, 64, 64}, 0, 8.64, nullptr), *za = zarr_create(e, 0, n, (const int[3]){64, 64, 64}, 0, 8.64, nullptr);
    bad |= !z || !za || zarr_write(z, (int64_t[3]){0, 0, 0}, S, ct) || zarr_write(za, (int64_t[3]){0, 0, 0}, n, c);
    if (z) zarr_close(z);
    if (za) zarr_close(za);
    z = zarr_open(d, nullptr, 0), za = zarr_open(e, nullptr, 0);
    net *m = net_open(dev, 1);
    if (m && net_gnet(m)) gnet_keep(net_gnet(m), 0);
    bad |= !z || !za || predict_crop(m, z, lo, n, 0, 0.3, o[0]) || predict_crop(m, za, (int64_t[3]){0, 0, 0}, n, 0, 0.3, o[1]) ||
           predict_crop(m, za, (int64_t[3]){0, 0, 0}, n, 128, 0.3, o[2]);
    size_t d1 = 0, d2 = 0, nz = 0;
    for (size_t v = 0; v < Vc; v++) d1 += o[0][v] != o[1][v], d2 += o[1][v] != o[2][v], nz += o[0][v] != 0;
    printf("  predict_crop: crop in a larger array vs alone: %zu of %zu voxels differ; window 96x64x96 vs 128^3: %zu differ (%zu non-zero)\n", d1, Vc, d2, nz);
    bad |= d1 || d2 || !nz;
    if (dev >= 0) {   /* the z-slab path gives the same bytes */
        pcrop_slab = 32;
        bad |= predict_crop(m, z, lo, n, 0, 0.3, o[2]);
        pcrop_slab = 0;
        size_t d3 = 0;
        for (size_t v = 0; v < Vc; v++) d3 += o[0][v] != o[2][v];
        printf("  predict_crop: z-slabs of 32 vs one window: %zu of %zu voxels differ\n", d3, Vc);
        bad |= d3 != 0;
    }
    /* the command: a checkpoint with an ink prior; the group (array 0 = the same bytes, .zgroup, multiscales), its marker; a rerun is
       refused, --overwrite computes it again, a run that stopped (no marker) is cleared, a directory not ours is refused, a checkpoint
       without an ink prior and a call without --gpu / --cpu are refused */
    {
        char ckp[128], og[128], mk[160], a0[160];
        snprintf(ckp, sizeof ckp, "%s.ckpt", d), snprintf(og, sizeof og, "%s.out", d), snprintf(mk, sizeof mk, "%s/%s", og, PDONE);
        snprintf(a0, sizeof a0, "%s/0", og);
        ckpt *k = ckpt_new();
        net_save(m, k);
        k->header = strdup("ink_prior 0.3\n");
        bad |= ckpt_write(k, ckp) != 0;
        net_close(m);   /* one net per thread: the command opens its own */
        m = nullptr;
        char box[96];
        snprintf(box, sizeof box, "%lld,%lld,%lld,%lld,%lld,%lld", (long long)lo[0], (long long)lo[1], (long long)lo[2], (long long)n[0], (long long)n[1], (long long)n[2]);
        char dv[16];
        snprintf(dv, sizeof dv, "%d", dev);
        char *av[] = {"predict", "--ckpt", ckp, "--ct", d, "--crop", box, "--out", og, "--cpu", nullptr, nullptr, nullptr};
        int na = 10;
        if (dev >= 0) av[9] = "--gpu", av[10] = dv, na = 11;
        const int r1 = cmd_predict(na, av);
        zarr *zo = zarr_open(a0, nullptr, 0);
        uint8_t *rb = malloc(Vc);
        int same = zo && !zarr_read(zo, (int64_t[3]){0, 0, 0}, n, rb) && !memcmp(rb, o[0], Vc);
        if (zo) zarr_close(zo);
        struct stat st;
        char zg[160];
        snprintf(zg, sizeof zg, "%s/.zgroup", og);
        const int meta = !stat(zg, &st) && !stat(mk, &st);
        const int r2 = cmd_predict(na, av);   /* complete: refused */
        av[na] = "--overwrite";
        const int r3 = cmd_predict(na + 1, av);
        unlink(mk);   /* a run that stopped */
        const int r4 = cmd_predict(na, av) || stat(mk, &st);
        nftw(og, prm, 16, FTW_DEPTH | FTW_PHYS);
        mkdir(og, 0777);   /* not ours */
        const int r5 = cmd_predict(na + 1, av);
        rmdir(og);
        char *av2[] = {"predict", "--ckpt", ckp, "--ct", d, "--crop", box, "--out", og, nullptr};
        const int r6 = cmd_predict(9, av2);   /* no device named */
        k->header[0] = 'x';   /* no ink prior */
        bad |= ckpt_write(k, ckp) != 0;
        const int r7 = cmd_predict(na, av);
        printf("  predict --crop: rc %d, output %s the in-memory crop, group + marker %s; rerun %d (refused), --overwrite %d, stopped run %d, "
               "foreign dir %d, no device %d, no prior %d\n", r1, same ? "equals" : "DIFFERS FROM", meta ? "present" : "MISSING", r2, r3, r4, r5, r6, r7);
        bad |= r1 || !same || !meta || !r2 || r3 || r4 || !r5 || !r6 || !r7;
        nftw(og, prm, 16, FTW_DEPTH | FTW_PHYS);
        unlink(ckp);
        ckpt_free(k);
        free(rb);
    }
    if (m) net_close(m);
    if (z) zarr_close(z);
    if (za) zarr_close(za);
    free(ct), free(c), free(o[0]), free(o[1]), free(o[2]);
    nftw(d, prm, 16, FTW_DEPTH | FTW_PHYS);
    nftw(e, prm, 16, FTW_DEPTH | FTW_PHYS);
    return bad;
}
static int test_predict_crop(void) { return pcrop_run(-1); }
ULTRA_TEST(predict_crop);
/* the same on the GPU net, and its z-slab path against one window */
static int test_gpredict_crop(void)
{
    GPU_TEST_DEV(dev);
    return pcrop_run(dev);
}
ULTRA_TEST(gpredict_crop);

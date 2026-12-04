/* `ultra predict`: p_ink of a checkpoint (its inference EMA), as u8 round(255 p_ink) prior-corrected, in an OME-Zarr v2 group (array 0,
   group metadata, a completion marker written last). Two modes:
   --crop  the prize mode: one crop of at most 2.5 mm a side as one window, nothing beyond the crop read (predict_crop);
   --box   a region of any size (a whole volume for renders): windows of a fixed W^3 at stride s overlap by L = W - s, and every
           voxel's p is the blend of the windows holding it with a separable integer ramp that sums to the same total everywhere
           (predict_vol). The windows read the CT around them (the scan's context), zfill per window as in training (NETSPEC 5).
           Output chunks of s^3 are computed from their own windows only, in integers, so a run split in z ranges, resumed from the
           chunks already written, or cut into column blocks for host memory gives the same bytes.
   The window size never follows the free memory: --win, or the checkpoint's infer_win line (crop: the crop rounded up to 32; box:
   288, 2.5 mm at 8.64 um); the stride --stride, the checkpoint's infer_stride, or 3/4 W (`ultra seamtest` measures it). On the GPU a
   window that does not fit the device memory free runs in z-slabs (gnet_infer_slab: the same bytes) */
#include "data.h"
#include "feat.h"
#include "net_gpu.h"
#include <cuda_runtime_api.h>
#include "fill.h"
#include "ckpt.h"
#include "zarr.h"
#include <zlib.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <dirent.h>
#include <ftw.h>
#include <sys/stat.h>
#include <unistd.h>

static double pnow(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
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
/* the output written while the net runs: finished chunks are queued to a pool of writer threads that compress and store them
   (zarr_write of distinct chunks runs concurrently); the queue holds at most a chunk per writer and two more, then the net waits for
   room. A failed write is seen by the next put (wpool_put returns -1), so the run stops at once. With a done directory, each chunk's
   marker (done/cz/cy.cx, an empty file) follows its write: zarr stores no file for a chunk of zeros, so the markers, not the chunk
   files, say which chunks a resumed run may skip */
typedef struct { int64_t lo[3], n[3]; int c[3]; uint8_t *b; } wblk;
typedef struct {
    zarr *zo;
    const char *dd;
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
        int rc = p->fail ? -1 : zarr_write(p->zo, w.lo, w.n, w.b);   /* after a failure the rest is dropped */
        if (!rc && p->dd) {
            char q[4200];
            snprintf(q, sizeof q, "%s/%d/%d.%d", p->dd, w.c[0], w.c[1], w.c[2]);
            FILE *f = fopen(q, "w");
            rc = !f || fclose(f) ? -1 : 0;
        }
        free(w.b);
        if (rc) { pthread_mutex_lock(&p->mu); p->fail = 1; pthread_mutex_unlock(&p->mu); }
    }
}
static int wpool_open(wpool *p, zarr *zo, const char *dd)
{
    *p = (wpool){.zo = zo, .dd = dd};
    const long t = ultra_threads();
    p->nth = t < 1 ? 1 : t > 16 ? 16 : (int)t;
    p->cap = p->nth + 2;
    if (!(p->q = calloc((size_t)p->cap, sizeof *p->q))) return -1;
    pthread_mutex_init(&p->mu, nullptr), pthread_cond_init(&p->cv, nullptr);
    for (int i = 0; i < p->nth; i++)   /* a thread that cannot start (EAGAIN): fewer writers, not an abort of a long run */
        if (pthread_create(&p->th[i], nullptr, wpool_run, p)) {
            fprintf(stderr, "predict: %d of %d writer threads started\n", i, p->nth);
            p->nth = i;
            break;
        }
    if (!p->nth) { pthread_mutex_destroy(&p->mu), pthread_cond_destroy(&p->cv), free(p->q); return -1; }
    return 0;
}
static int wpool_put(wpool *p, const int64_t lo[3], const int64_t n[3], const int c[3], uint8_t *b)   /* takes b; -1 if a write has failed */
{
    const double t = pnow();
    pthread_mutex_lock(&p->mu);
    while (p->len == p->cap && !p->fail) pthread_cond_wait(&p->cv, &p->mu);
    const int fail = p->fail;
    if (!fail) {
        p->q[(p->head + p->len) % p->cap] = (wblk){{lo[0], lo[1], lo[2]}, {n[0], n[1], n[2]}, {c[0], c[1], c[2]}, b};
        p->len++;
        pthread_cond_broadcast(&p->cv);
    }
    pthread_mutex_unlock(&p->mu);
    if (fail) free(b);
    p->tw += pnow() - t;
    return fail ? -1 : 0;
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

/* the probabilities [3][V] of one window w (sides multiples of 32): on the GPU in z-slabs when its arena does not fit the device
   memory free (the largest even slab that does; the same bytes), else whole. 0, or -1 */
static int pinfer_slab;   /* test: z-slabs of this many planes whatever the free memory (0: as it fits) */
static int pinfer(net *m, const uint8_t *ct, const int w[3], uint8_t *prob)
{
    gnet *g = net_gnet(m);
    if (!g) { net_infer(m, ct, w, prob); return 0; }
    if (pinfer_slab) { gnet_infer_slab(g, nullptr, ct, w, prob, pinfer_slab); return 0; }
    size_t fr, tot;
    GPU_CK(cudaMemGetInfo(&fr, &tot));
    const size_t room = (fr > ((size_t)256 << 20) ? fr - ((size_t)256 << 20) : 0) + g->cap;   /* the arena this net holds is reused */
    if (gnet_bytes_call(g->r, w, 0, -1, 0, 0) <= room) { net_infer(m, ct, w, prob); return 0; }
    int S = w[0] & ~1;
    while (S > 8 && gnet_bytes_slab(g->r, w, S) > room) S = S > 64 ? S - 32 : S - 8;
    if (gnet_bytes_slab(g->r, w, S) > room) {
        fprintf(stderr, "predict: a %dx%dx%d window does not fit %.2f GB free, even in slabs of %d planes\n", w[0], w[1], w[2], fr * 1e-9, S);
        return -1;
    }
    static int told;
    if (!told++) fprintf(stderr, "predict: window %dx%dx%d in z-slabs of %d planes (%.2f GB free)\n", w[0], w[1], w[2], S, fr * 1e-9);
    gnet_infer_slab(g, nullptr, ct, w, prob, S);
    return 0;
}

/* ---------- the volume mode ---------- */
/* Window k of an axis (k = 0 .. K, K = ceil(n / s)) covers box coordinates [(k - 1) s, (k - 1) s + W); output chunk c = [c s, c s + s)
   lies in windows c (its first L planes) and c + 1 (all of it). A window's weight along an axis at local u: u + 1 on its first L
   (rising), L + 1 in its middle, W - u on its last L (falling): two windows' ramps over their overlap sum to L + 1, so every voxel's
   weights sum to M^3, M = L + 1, and p = sum w p_window / M^3 in integers (u32: M^3 255 < 2^32 for L <= 128). Needs s >= W / 2 */
typedef struct { int W, s, L, K[3]; int64_t n[3]; } vgrid;
static inline unsigned vwt(const vgrid *g, int u) { return u < g->L ? (unsigned)u + 1 : u >= g->s ? (unsigned)(g->W - u) : (unsigned)g->L + 1; }
static int vgrid_make(vgrid *g, int W, int s, const int64_t n[3])
{
    *g = (vgrid){W, s, W - s, {0}, {n[0], n[1], n[2]}};
    if (s < (W + 1) / 2 || s > W || W - s > 128) { fprintf(stderr, "predict: stride %d for window %d: W/2 .. W, overlap at most 128\n", s, W); return -1; }
    for (int a = 0; a < 3; a++) g->K[a] = (int)((n[a] + s - 1) / s);
    return 0;
}
/* output chunk (cz, cy, cx) is written: its marker in the done directory dd (wpool) */
static int vdone(const char *dd, int cz, int cy, int cx)
{
    char p[4200];
    struct stat st;
    snprintf(p, sizeof p, "%s/%d/%d.%d", dd, cz, cy, cx);
    return !stat(p, &st);
}
static int pvol_sb;   /* test: column blocks of this many chunks a side (0: as host memory allows) */
/* host bytes the column block's accumulators may take: half of what the machine has available beyond 16 GB, at least 1 GB */
static size_t vbudget(void)
{
    FILE *f = fopen("/proc/meminfo", "r");
    char line[256];
    long long kb = -1;
    while (f && fgets(line, sizeof line, f)) if (sscanf(line, "MemAvailable: %lld kB", &kb) == 1) break;
    if (f) fclose(f);
    const double av = kb < 0 ? 0 : (kb * 1024.0 - 16e9) / 2;
    return av > 1e9 ? (size_t)av : (size_t)1 << 30;
}
/* fn(arg, i0, i1) over [0, n) split across up to 8 threads (the CPU work beside the net: blending, chunk output, clearing) */
typedef struct { void (*fn)(void *, int64_t, int64_t); void *arg; int64_t i0, i1; } prun;
static void *prun_main(void *a) { prun *r = a; r->fn(r->arg, r->i0, r->i1); return nullptr; }
static void prange(int64_t n, void (*fn)(void *, int64_t, int64_t), void *arg)
{
    long t = ultra_threads();
    int nt = t < 1 ? 1 : t > 8 ? 8 : (int)t;
    nt = n < nt ? (int)(n > 0 ? n : 1) : nt;
    prun r[8];
    pthread_t th[8];
    int ok[8] = {0};
    for (int i = 0; i < nt; i++) r[i] = (prun){fn, arg, n * i / nt, n * (i + 1) / nt};
    for (int i = 1; i < nt; i++) ok[i] = !pthread_create(&th[i], nullptr, prun_main, &r[i]);
    prun_main(&r[0]);
    for (int i = 1; i < nt; i++)
        if (ok[i]) pthread_join(th[i], nullptr);
        else prun_main(&r[i]);
}
/* one window's weighted p into the block's chunk planes (uz: the window's planes) */
typedef struct { const vgrid *g; uint32_t *acc[2]; const uint8_t *pi, *pp; int kz, ky, kx, c0, c1; int64_t Y0, X0, Ry, Rx; } vbl;
static void vblend(void *a, int64_t uz0, int64_t uz1)
{
    const vbl *b = a;
    const vgrid *g = b->g;
    const int W = g->W, s = g->s;
    for (int uz = (int)uz0; uz < uz1; uz++) {
        const int64_t zz = (int64_t)(b->kz - 1) * s + uz;
        const int cp = b->kz - 1 + (uz >= s);
        if (zz < 0 || zz >= g->n[0] || cp < b->c0 || cp >= b->c1) continue;
        uint32_t *A = b->acc[cp & 1] + (size_t)(zz - (int64_t)cp * s) * b->Ry * b->Rx * 2;
        const unsigned wz = vwt(g, uz);
        for (int uy = 0; uy < W; uy++) {
            const int64_t yy = (int64_t)(b->ky - 1) * s + uy - b->Y0;
            if (yy < 0 || yy >= b->Ry) continue;
            const unsigned wzy = wz * vwt(g, uy);
            const int64_t xa = (int64_t)(b->kx - 1) * s - b->X0;
            const int u0 = xa < 0 ? (int)-xa : 0, u1 = xa + W > b->Rx ? (int)(b->Rx - xa) : W;
            uint32_t *Ar = A + ((size_t)yy * b->Rx + (size_t)(xa + u0)) * 2;
            const size_t src = ((size_t)uz * W + uy) * W;
            for (int ux = u0; ux < u1; ux++, Ar += 2) {
                const unsigned wt = wzy * vwt(g, ux);
                Ar[0] += wt * b->pi[src + ux];
                Ar[1] += wt * b->pp[src + ux];
            }
        }
    }
}
/* one chunk's u8 from the accumulator (zz: the chunk's planes) */
typedef struct { const uint32_t *A; const uint16_t *T; uint8_t *b; unsigned M3; int64_t Ry, Rx, oy, ox, ny, nx; } vem;
static void vemit(void *a, int64_t z0, int64_t z1)
{
    const vem *e = a;
    for (int64_t zz = z0; zz < z1; zz++)
        for (int64_t yy = 0; yy < e->ny; yy++) {
            const uint32_t *q = e->A + (((size_t)zz * e->Ry + e->oy + yy) * e->Rx + e->ox) * 2;
            uint8_t *o = e->b + ((size_t)zz * e->ny + yy) * e->nx;
            for (int64_t x = 0; x < e->nx; x++) {
                const unsigned vi = (q[2 * x] + e->M3 / 2) / e->M3, vp = (q[2 * x + 1] + e->M3 / 2) / e->M3;
                o[x] = (uint8_t)e->T[vi << 8 | vp];
            }
        }
}
typedef struct { uint8_t *p; size_t n; } vclr;
static void vclear(void *a, int64_t i0, int64_t i1) { const vclr *c = a; memset(c->p + (size_t)i0 * c->n, 0, (size_t)(i1 - i0) * c->n); }
typedef struct { int nwin, nzero, nchunk; double tr, tn, ta, tw; } vstat;
/* chunk planes c0 .. c1 - 1 of the box at lo (array z) into zo (the output array, chunks s^3; markers in dd), the chunks marked done
   skipped and so every window that only they need; a window whose CT is all zero (outside the scan) is not run (p = 0 there, as the
   net gives). 0, or -1 (a read, the net, a write or memory failed: stops at once) */
static int predict_vol(net *m, zarr *z, const int64_t lo[3], const vgrid *g, int c0, int c1, double ipi, zarr *zo, const char *dd, vstat *st)
{
    const int W = g->W, s = g->s, w3[3] = {W, W, W};
    const size_t Vw = (size_t)W * W * W;
    const unsigned M3 = (unsigned)(g->L + 1) * (g->L + 1) * (g->L + 1);
    int B = pvol_sb;
    if (!B) {   /* column blocks of B x B chunks: two chunk planes of u32 pairs */
        B = (int)sqrt((double)vbudget() / (2.0 * s * (double)s * s * 8));
        B = B < 1 ? 1 : B > 62 ? 62 : B;   /* (B + 1)^2 windows a block plane, within the list below */
    }
    uint8_t *ct[2] = {malloc(Vw), malloc(Vw)}, *prob = malloc(3 * Vw);
    uint16_t *T = malloc(65536 * sizeof *T);
    wpool wp;
    int bad = !ct[0] || !ct[1] || !prob || !T || wpool_open(&wp, zo, dd);
    if (bad) { free(ct[0]), free(ct[1]), free(prob), free(T); fprintf(stderr, "predict: out of host memory\n"); return -1; }
    ink_prior_table(ipi, T);
    *st = (vstat){0};
    for (int by = 0; by < g->K[1] && !bad; by += B)
        for (int bx = 0; bx < g->K[2] && !bad; bx += B) {
            const int y1 = by + B < g->K[1] ? by + B : g->K[1], x1 = bx + B < g->K[2] ? bx + B : g->K[2];
            const int64_t Y0 = (int64_t)by * s, X0 = (int64_t)bx * s;
            const int64_t Ry = ((int64_t)y1 * s < g->n[1] ? (int64_t)y1 * s : g->n[1]) - Y0, Rx = ((int64_t)x1 * s < g->n[2] ? (int64_t)x1 * s : g->n[2]) - X0;
            const size_t pl = (size_t)s * Ry * Rx * 2;   /* one chunk plane of the block: [z][y][x][ink, papyrus] */
            uint32_t *acc[2] = {calloc(pl, 4), calloc(pl, 4)};
            if (!acc[0] || !acc[1]) { free(acc[0]), free(acc[1]); fprintf(stderr, "predict: out of host memory (%.2f GB per chunk plane)\n", pl * 4e-9); bad = 1; break; }
            for (int kz = c0; kz <= c1 && !bad; kz++) {
                /* the windows of plane kz that a missing chunk of planes kz - 1, kz (in c0 .. c1 - 1) needs */
                int list[4096][2], nl = 0;
                for (int ky = by; ky <= y1; ky++)
                    for (int kx = bx; kx <= x1; kx++) {
                        int need = 0;
                        for (int cz = kz - 1; cz <= kz && !need; cz++)
                            for (int cy = ky - 1; cy <= ky && !need; cy++)
                                for (int cx = kx - 1; cx <= kx && !need; cx++)
                                    need = cz >= c0 && cz < c1 && cz < g->K[0] && cy >= by && cy < y1 && cx >= bx && cx < x1 && !vdone(dd, cz, cy, cx);
                        if (need && nl < 4096) list[nl][0] = ky, list[nl][1] = kx, nl++;
                        else if (need) { fprintf(stderr, "predict: more than 4096 windows in a block plane\n"); bad = 1; }
                    }
                wread rd[2] = {};
                pthread_t th = 0;
                for (int t = 0; t <= nl && !bad; t++) {
                    if (t < nl) {   /* read window t (the first now, the next on a thread while the net runs) */
                        const int64_t o[3] = {lo[0] + (int64_t)(kz - 1) * s, lo[1] + (int64_t)(list[t][0] - 1) * s, lo[2] + (int64_t)(list[t][1] - 1) * s};
                        rd[t & 1] = (wread){z, {o[0], o[1], o[2]}, W, 0, ct[t & 1], 0};
                        if (!t) wread_run(&rd[0]);
                        else if (pthread_create(&th, nullptr, wread_run, &rd[t & 1])) wread_run(&rd[t & 1]), th = 0;
                    }
                    if (t) {   /* window t - 1: the net, then its weighted p into the block's chunk planes kz - 1 and kz */
                        const int u = t - 1, ky = list[u][0], kx = list[u][1];
                        if (rd[u & 1].rc) { fprintf(stderr, "predict: cannot read the CT\n"); bad = 1; }
                        double c = pnow();
                        size_t nzv = 0;
                        for (const uint8_t *q = ct[u & 1], *qe = q + Vw; q < qe && !nzv; q++) nzv = *q;
                        if (!nzv) st->nzero++;   /* all zero: contributes 0 */
                        else if (!bad && pinfer(m, ct[u & 1], w3, prob)) bad = 1;
                        st->tn += pnow() - c, c = pnow();
                        st->nwin += nzv != 0;
                        if (nzv && !bad) {
                            vbl bl = {g, {acc[0], acc[1]}, prob + 2 * Vw, prob + Vw, kz, ky, kx, c0, c1, Y0, X0, Ry, Rx};
                            prange(W, vblend, &bl);
                        }
                        st->ta += pnow() - c;
                    }
                    if (t && t < nl && th) { const double c = pnow(); pthread_join(th, nullptr); th = 0; st->tr += pnow() - c; }
                }
                if (th) pthread_join(th, nullptr);
                /* chunk plane kz - 1 is complete: its missing chunks to the writers; its accumulator cleared for plane kz + 1 */
                const int cz = kz - 1;
                if (cz >= c0 && cz < c1 && cz < g->K[0] && !bad) {
                    uint32_t *A = acc[cz & 1];
                    char q[4200];
                    snprintf(q, sizeof q, "%s/%d", dd, cz);
                    if (mkdir(q, 0777) && errno != EEXIST) { fprintf(stderr, "predict: cannot create %s\n", q); bad = 1; }
                    const int64_t nz = ((int64_t)cz * s + s < g->n[0] ? (int64_t)s : g->n[0] - (int64_t)cz * s);
                    for (int cy = by; cy < y1 && !bad; cy++)
                        for (int cx = bx; cx < x1 && !bad; cx++) {
                            if (vdone(dd, cz, cy, cx)) continue;
                            const int64_t oy = (int64_t)cy * s - Y0, ox = (int64_t)cx * s - X0, ny = oy + s < Ry ? s : Ry - oy, nx = ox + s < Rx ? s : Rx - ox;
                            uint8_t *b = malloc((size_t)nz * ny * nx);
                            if (!b) { fprintf(stderr, "predict: out of host memory\n"); bad = 1; break; }
                            vem em = {A, T, b, M3, Ry, Rx, oy, ox, ny, nx};
                            prange(nz, vemit, &em);
                            const int64_t clo[3] = {(int64_t)cz * s, (int64_t)cy * s, (int64_t)cx * s}, cn[3] = {nz, ny, nx};
                            if (wpool_put(&wp, clo, cn, (const int[3]){cz, cy, cx}, b)) { fprintf(stderr, "predict: a chunk write failed: stopping\n"); bad = 1; }
                            st->nchunk++;
                        }
                    prange(s, vclear, &(vclr){(uint8_t *)A, (size_t)Ry * Rx * 8});
                }
            }
            free(acc[0]), free(acc[1]);
        }
    st->tw = wp.tw;
    bad |= wpool_close(&wp) != 0;
    free(ct[0]), free(ct[1]), free(prob), free(T);
    return bad ? -1 : 0;
}

/* ---------- the prize mode: one crop ---------- */
/* p_ink of one crop as one window: only the crop's CT is read (nothing beyond it), zfill runs on the crop alone, and zeros (the
   skip value) fill the window beyond it. The window: each side of the crop rounded up to a multiple of 32, at least W (--win or the
   checkpoint's infer_win: a minimum, never a limit, so every crop up to 2.5 mm is one window whatever the box mode's window). The zeros beyond the crop are masked cells whose activations are zero, as the
   convs' own padding, so the result does not depend on how far the window extends (test predict_crop). pinfer runs it (z-slabs
   when it does not fit: the free memory picks the slab size, never the window). out: the crop's u8 round(255 p_ink), prior-corrected with ipi (0 < ipi < 1). 0, or -1 */
static int predict_crop(net *m, zarr *z, const int64_t lo[3], const int64_t n[3], int W, double ipi, uint8_t *out)
{
    int w[3];
    for (int a = 0; a < 3; a++) {
        w[a] = (int)((n[a] + 31) / 32 * 32);
        w[a] = w[a] < W ? W : w[a];
        if (n[a] < 1) { fprintf(stderr, "predict: crop side %lld\n", (long long)n[a]); return -1; }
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
        bad = pinfer(m, ct, w, prob) != 0;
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
   stopped: cleared) or, with overwrite, complete (cleared). Anything else is refused. clear 0: only the checks (before the net and
   the crop are computed: a refusal costs nothing); clear 1: then the clearing (after them: a failed open or run keeps the old
   output). 0: absent (or would be), -1: refused */
static const char PDONE[] = "ultra_complete.json";
static int ptest_nonet;   /* test: the net fails to open (the old output must survive) */
static int prm(const char *p, const struct stat *, int f, struct FTW *) { return f == FTW_DP ? rmdir(p) : unlink(p); }
/* s as the inside of a JSON string ("\\", "\\\"", control characters \\u00XX) into o; 0, or -1 if it does not fit */
static int jesc(const char *s, char *o, size_t n)
{
    size_t k = 0;
    for (const unsigned char *c = (const unsigned char *)s; *c; c++) {
        char t[8];
        const int l = *c == '"' || *c == '\\' ? snprintf(t, sizeof t, "\\%c", *c) : *c < 0x20 ? snprintf(t, sizeof t, "\\u%04x", *c) : snprintf(t, sizeof t, "%c", *c);
        if (k + (size_t)l + 1 > n) return -1;
        memcpy(o + k, t, (size_t)l), k += (size_t)l;
    }
    o[k] = 0;
    return 0;
}
/* an empty directory at out (a run killed between creating it and its metadata, by a version before outputs were built aside and
   renamed into place): removed, as if absent. 1 if it was */
static int pempty(const char *out)
{
    DIR *d = opendir(out);
    if (!d) return 0;
    int n = 0;
    for (struct dirent *e; (e = readdir(d));) n += strcmp(e->d_name, ".") && strcmp(e->d_name, "..");
    closedir(d);
    return !n && !rmdir(out);
}
static int out_ready(const char *out, int overwrite, int clear)
{
    struct stat st;
    if (stat(out, &st) || pempty(out)) return 0;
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
    if (!clear) return 0;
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
/* the checkpoint's provenance for the output's attributes: "saw_reserved" (its header line; null when it has none, as checkpoints
   before the reserved guard), "ckpt_step", "ckpt_seed" (null when absent) and "ckpt_crc32", zlib's CRC-32 of the whole file (the
   resume key carries it too, so a checkpoint rewritten in place is a different run). *saw: 1, 0, or -1 (no line). 0, or -1 */
static int ckpt_prov(const char *path, char *o, size_t on, int *saw, char crc[9])
{
    ckpt *k = ckpt_read(path);
    if (!k) { fprintf(stderr, "predict: cannot read %s\n", path); return -1; }
    const char *sr = ckpt_key(k, "saw_reserved"), *st = ckpt_key(k, "step"), *sd = ckpt_key(k, "seed");
    *saw = sr ? atoi(sr) != 0 : -1;
    char a[32] = "null", b[32] = "null";
    if (st) snprintf(a, sizeof a, "%lld", atoll(st));
    if (sd) snprintf(b, sizeof b, "%llu", strtoull(sd, nullptr, 10));
    ckpt_free(k);
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uLong c = crc32(0, Z_NULL, 0);
    static thread_local unsigned char buf[1 << 20];
    for (size_t r; (r = fread(buf, 1, sizeof buf, f)) > 0;) c = crc32(c, buf, (uInt)r);
    const int er = ferror(f);
    fclose(f);
    if (er) return -1;
    snprintf(crc, 9, "%08lx", (unsigned long)c);
    snprintf(o, on, "\"saw_reserved\": %s, \"ckpt_step\": %s, \"ckpt_seed\": %s, \"ckpt_crc32\": \"%s\"", *saw < 0 ? "null" : *saw ? "true" : "false", a, b, crc);
    return 0;
}

/* ultra predict --crop: the prize mode (above); the output an OME-Zarr v2 group, array 0 the crop's shape, its marker written last */
static int cmd_crop(const char *ctp, const char *ck, const char *out, const long long b[6], int gpu, int W, double um, int overwrite, int allow_res)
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
    const char *wsrc = W ? "--win" : "the checkpoint's infer_win";
    if (!W && iw) W = atoi(iw);
    ckpt_free(k);
    char prov[512], crc[9];
    int saw;
    if (ckpt_prov(ck, prov, sizeof prov, &saw, crc)) { zarr_close(z); return 1; }
    if (saw == 1 && !allow_res) {
        fprintf(stderr, "predict: %s saw the reserved regions (saw_reserved 1): not eligible for the prize; --allow-reserved to run it anyway\n", ck);
        zarr_close(z);
        return 2;
    }
    if (saw < 0) fprintf(stderr, "predict: %s has no saw_reserved line (a checkpoint from before the guard): recorded as null\n", ck);
    if (!(ipi > 0 && ipi < 1)) {
        fprintf(stderr, "predict: %s has no ink prior (ink_prior or class_weight line): the prize output needs it\n", ck);
        zarr_close(z);
        return 2;
    }
    if (W && (W % 32 || W < 32)) { fprintf(stderr, "predict: window %d: a multiple of 32\n", W); zarr_close(z); return 2; }
    if (out_ready(out, overwrite, 0)) { zarr_close(z); return 1; }
    int w[3];
    for (int a = 0; a < 3; a++) w[a] = (int)((n[a] + 31) / 32 * 32), w[a] = w[a] < W ? W : w[a];
    if (W) fprintf(stderr, "predict: window %dx%dx%d: the crop rounded up to 32, at least %d (%s)\n", w[0], w[1], w[2], W, wsrc);
    else fprintf(stderr, "predict: window %dx%dx%d: the crop rounded up to 32 (no minimum: no --win, no infer_win)\n", w[0], w[1], w[2]);
    net *m = ptest_nonet ? nullptr : feat_net(ck, 1, gpu, nullptr);
    if (!m) { zarr_close(z); return 1; }
    if (net_gnet(m)) gnet_keep(net_gnet(m), 0);
    const double t0 = pnow();
    uint8_t *o = malloc((size_t)n[0] * n[1] * n[2]);
    char at[8192], p[4096], eck[2048], ect[2048];
    int bad = !o || predict_crop(m, z, lo, n, W, ipi, o);
    if (jesc(ck, eck, sizeof eck) || jesc(ctp, ect, sizeof ect)) { fprintf(stderr, "predict: paths too long for the attributes\n"); bad = 1; }
    const int nt = snprintf(at, sizeof at, "{\"tool\": \"ultra predict\", \"mode\": \"crop\", \"ckpt\": \"%s\", \"ct\": \"%s\", %s, \"crop_zyx\": [%lld, %lld, %lld],"
                            " \"size_zyx\": [%lld, %lld, %lld], \"win_zyx\": [%d, %d, %d], \"voxel_um\": %.6g, \"ink_prior\": %.6g, \"values\": \"round(255 p_ink), "
                            "inference EMA, ink-vs-papyrus odds times pi / (1 - pi)\"}", eck, ect, prov, b[0], b[1], b[2], b[3], b[4], b[5], w[0], w[1], w[2], um, ipi);
    if (nt >= (int)sizeof at) { fprintf(stderr, "predict: paths too long for the attributes\n"); bad = 1; }
    /* the group built aside (out.tmp-PID: array 0 in chunks of up to 128^3, the group's metadata, the marker), then the old output
       cleared (only now: the net ran) and the new one renamed into place: out is the old output, absent, or the new one complete */
    char tmp[4200];
    snprintf(tmp, sizeof tmp, "%s.tmp-%d", out, (int)getpid());
    nftw(tmp, prm, 16, FTW_DEPTH | FTW_PHYS);
    if (!bad && mkdir(tmp, 0777)) { fprintf(stderr, "predict: cannot create %s\n", tmp); bad = 1; }
    else if (!bad) {
        snprintf(p, sizeof p, "%s/0", tmp);
        const int ch[3] = {n[0] < 128 ? (int)n[0] : 128, n[1] < 128 ? (int)n[1] : 128, n[2] < 128 ? (int)n[2] : 128};
        zarr *zo = zarr_create(p, 0, n, ch, 1, um, at);
        bad = !zo || zarr_write(zo, (const int64_t[3]){0, 0, 0}, n, o);
        if (zo) zarr_close(zo);
        bad = bad || zarr_pyramid(tmp, 1) || put_file(tmp, PDONE, at);
        if (bad) fprintf(stderr, "predict: cannot write %s\n", tmp);
        if (!bad && out_ready(out, overwrite, 1)) bad = 1;
        if (!bad && rename(tmp, out)) { fprintf(stderr, "predict: cannot rename %s to %s\n", tmp, out); bad = 1; }
        if (bad) nftw(tmp, prm, 16, FTW_DEPTH | FTW_PHYS);
    }
    printf("predict: %s crop %lld,%lld,%lld size %lld,%lld,%lld -> %s, %.1f s (%s)%s\n", ctp, b[0], b[1], b[2], b[3], b[4], b[5], out, pnow() - t0,
           gpu < 0 ? "cpu" : "gpu", bad ? ": FAILED" : "");
    free(o);
    net_close(m);
    zarr_close(z);
    return bad;
}
/* ---------- the volume mode's command ---------- */
/* the fields of a run key ("ckpt=.. crc32=.. ct=.. box=.. win=.. stride=.. prior=..", as stored: JSON-escaped) that differ between a
   and b, named in o */
static void kdiff(const char *a, const char *b, char *o, size_t on)
{
    static const char *f[] = {"ckpt=", " crc32=", " ct=", " box=", " win=", " stride=", " prior=", nullptr};
    o[0] = 0;
    for (int i = 0; f[i]; i++) {
        const char *x = strstr(a, f[i]), *y = strstr(b, f[i]);
        const char *xe = x && f[i + 1] ? strstr(x + 1, f[i + 1]) : nullptr, *ye = y && f[i + 1] ? strstr(y + 1, f[i + 1]) : nullptr;
        if (x && !xe && f[i + 1]) x = nullptr;
        if (y && !ye && f[i + 1]) y = nullptr;
        if (!xe && x) { xe = strchr(x, '"'); xe = xe ? xe : x + strlen(x); }   /* the last field: to the end of the stored string */
        if (!ye && y) { ye = strchr(y, '"'); ye = ye ? ye : y + strlen(y); }
        const int same = x && y && xe - x == ye - y && !memcmp(x, y, (size_t)(xe - x));
        if (!same) {
            const char *nm = f[i] + (f[i][0] == ' ');
            snprintf(o + strlen(o), on - strlen(o), "%s%.*s", o[0] ? ", " : "", (int)(strlen(nm) - 1), nm);
        }
    }
}
/* the output group for a run of the volume mode (key: the run's fields, as stored, JSON-escaped). Absent (or an empty directory):
   built aside (out.tmp-PID: array 0, the group's metadata) and renamed into place, so out is never a directory without its
   metadata; a concurrent start that renamed first wins and this one joins it. Ours and the same run: resumed (its chunks kept),
   with or without overwrite, so z-range processes given the same flags join one output; complete and not overwrite: *done = 1.
   Ours and another run, or complete, with overwrite: cleared and created. Anything else is refused, naming the fields that differ.
   check 1: only the refusals and *done (before the net opens: a failed open keeps the old output). 0, or -1 (refused) */
static int vol_open(const char *out, const char *key, const char *at, const int64_t n[3], int s, double um, int overwrite, int check, zarr **zo, int *done)
{
    char p[4096], buf[16384] = "";
    struct stat st;
    *zo = nullptr, *done = 0;
    snprintf(p, sizeof p, "%s/0", out);
    for (int attempt = 0; attempt < 2; attempt++) {
        if (!stat(out, &st) && !pempty(out)) {
            char q[4200];
            snprintf(q, sizeof q, "%s/.zattrs", p);
            FILE *f = fopen(q, "r");
            const size_t nb = f ? fread(buf, 1, sizeof buf - 1, f) : 0;
            if (f) fclose(f);
            buf[nb] = 0;
            if (!strstr(buf, "\"tool\": \"ultra predict\"")) { fprintf(stderr, "predict: %s exists and is not an output of ultra predict: refused\n", out); return -1; }
            const int same = strstr(buf, key) != nullptr;
            snprintf(q, sizeof q, "%s/%s", out, PDONE);
            const int complete = !stat(q, &st);
            if (!overwrite && !same) {
                char dif[256];
                const char *r = strstr(buf, "\"run\": \"");
                kdiff(r ? r + 8 : "", key, dif, sizeof dif);
                fprintf(stderr, "predict: %s holds another run (%s differ%s): --overwrite to replace it\n", out, dif, strchr(dif, ',') ? "" : "s");
                return -1;
            }
            if (same && complete && !overwrite) { *done = 1; return 0; }
            if (check) return 0;
            if (same && !complete) {   /* resume: the chunks written so far stay */
                if (overwrite) fprintf(stderr, "predict: %s is this run, incomplete: resumed (--overwrite replaces only a complete output or another run)\n", out);
                *zo = zarr_open(p, nullptr, 0);
                return *zo ? 0 : -1;
            }
            fprintf(stderr, "predict: clearing %s (--overwrite)\n", out);
            if (nftw(out, prm, 16, FTW_DEPTH | FTW_PHYS)) { fprintf(stderr, "predict: cannot clear %s\n", out); return -1; }
        }
        if (check) return 0;
        char tmp[4200], ta[4300];
        snprintf(tmp, sizeof tmp, "%s.tmp-%d", out, (int)getpid());
        snprintf(ta, sizeof ta, "%s/0", tmp);
        nftw(tmp, prm, 16, FTW_DEPTH | FTW_PHYS);
        zarr *t = mkdir(tmp, 0777) ? nullptr : zarr_create(ta, 0, n, (const int[3]){s, s, s}, 1, um, at);
        const int okt = t && !zarr_pyramid(tmp, 1);
        if (t) zarr_close(t);
        if (!okt) { fprintf(stderr, "predict: cannot create %s\n", tmp); nftw(tmp, prm, 16, FTW_DEPTH | FTW_PHYS); return -1; }
        if (!rename(tmp, out)) { *zo = zarr_open(p, nullptr, 0); return *zo ? 0 : -1; }
        const int e = errno;
        nftw(tmp, prm, 16, FTW_DEPTH | FTW_PHYS);
        if (e != EEXIST && e != ENOTEMPTY) { fprintf(stderr, "predict: cannot rename %s to %s\n", tmp, out); return -1; }
        overwrite = 0;   /* another process created it first: join it (or be refused) */
    }
    fprintf(stderr, "predict: cannot create %s\n", out);
    return -1;
}
static vstat pvol_last;   /* test: the last run's counts */
/* ultra predict --box: the volume mode (predict_vol) over chunk planes [c0, c1) of the box (c1 < 0: to the end), into the group out;
   its marker once every chunk of the box exists (a run that does a z range writes it when the last range finishes), and then the
   chunk markers (done/) removed */
static int cmd_vol(const char *ctp, const char *ck, const char *out, const long long b[6], int gpu, int W, int s, int c0, int c1, double um, int overwrite)
{
    const int64_t lo[3] = {b[0], b[1], b[2]}, n[3] = {b[3], b[4], b[5]};
    if (n[0] < 1 || n[1] < 1 || n[2] < 1) { fprintf(stderr, "predict: box sides 1 ..\n"); return 2; }
    const double ipi = ckpt_ink_prior(ck);
    if (!(ipi > 0 && ipi < 1)) { fprintf(stderr, "predict: %s has no ink prior (ink_prior or class_weight line): the output needs it\n", ck); return 2; }
    ckpt *k = ckpt_read(ck);
    const char *iw = k ? ckpt_key(k, "infer_win") : nullptr, *is = k ? ckpt_key(k, "infer_stride") : nullptr;
    const char *wsrc = W ? "--win" : iw ? "the checkpoint's infer_win" : "the default 288", *ssrc = s ? "--stride" : is ? "the checkpoint's infer_stride" : "the default 3/4 W";
    if (!W) W = iw ? atoi(iw) : 288;
    if (!s) s = is ? atoi(is) : W * 3 / 4;
    ckpt_free(k);
    char prov[512], crc[9];
    int saw;
    if (ckpt_prov(ck, prov, sizeof prov, &saw, crc)) return 1;
    fprintf(stderr, "predict: window %d (%s), stride %d (%s)\n", W, wsrc, s, ssrc);
    vgrid g;
    if (W < 32 || W % 32) { fprintf(stderr, "predict: window %d: a multiple of 32\n", W); return 2; }
    if (vgrid_make(&g, W, s, n)) return 2;
    if (c1 < 0 || c1 > g.K[0]) c1 = g.K[0];
    if (c0 < 0 || c0 >= c1) { fprintf(stderr, "predict: z range %d .. %d of %d chunk planes\n", c0, c1, g.K[0]); return 2; }
    zarr *z = zarr_open(ctp, nullptr, 0);
    if (!z) return 1;
    if (!(um > 0)) um = zarr_voxel_um(z);
    char rkey[6000], key[12000], at[16384], a[4096];
    snprintf(rkey, sizeof rkey, "ckpt=%s crc32=%s ct=%s box=%lld,%lld,%lld,%lld,%lld,%lld win=%d stride=%d prior=%.9g", ck, crc, ctp, b[0], b[1], b[2], b[3], b[4], b[5], W, s, ipi);
    if (jesc(rkey, key, sizeof key)) { fprintf(stderr, "predict: paths too long for the attributes\n"); zarr_close(z); return 2; }
    const int nt = snprintf(at, sizeof at, "{\"tool\": \"ultra predict\", \"mode\": \"box\", \"run\": \"%s\", %s, \"box_zyx\": [%lld, %lld, %lld], \"size_zyx\": [%lld, %lld, %lld],"
                            " \"win\": %d, \"stride\": %d, \"ink_prior\": %.6g, \"values\": \"round(255 p_ink): windows blended by a separable ramp over their "
                            "overlap, inference EMA, ink-vs-papyrus odds times pi / (1 - pi)\"}", key, prov, b[0], b[1], b[2], b[3], b[4], b[5], W, s, ipi);
    if (nt >= (int)sizeof at) { fprintf(stderr, "predict: paths too long for the attributes\n"); zarr_close(z); return 2; }
    zarr *zo;
    int done;
    if (vol_open(out, key, at, n, s, um, overwrite, 1, &zo, &done)) { zarr_close(z); return 1; }
    if (done) { printf("predict: %s is complete already: nothing to do (--overwrite to compute it again)\n", out); pvol_last = (vstat){0}; zarr_close(z); return 0; }
    net *m = ptest_nonet ? nullptr : feat_net(ck, 1, gpu, nullptr);
    if (!m) { zarr_close(z); return 1; }
    if (net_gnet(m)) gnet_keep(net_gnet(m), 0);
    if (vol_open(out, key, at, n, s, um, overwrite, 0, &zo, &done)) { net_close(m), zarr_close(z); return 1; }   /* the net opened: now clear / create */
    snprintf(a, sizeof a, "%s/done", out);   /* the chunk markers */
    if (mkdir(a, 0777) && errno != EEXIST) { fprintf(stderr, "predict: cannot create %s\n", a); net_close(m), zarr_close(zo), zarr_close(z); return 1; }
    const double t0 = pnow();
    vstat st;
    int bad = predict_vol(m, z, lo, &g, c0, c1, ipi, zo, a, &st) != 0;
    pvol_last = st;
    zarr_close(zo);
    int all = !bad;   /* every chunk of the box written: the marker */
    for (int cz = 0; cz < g.K[0] && all; cz++)
        for (int cy = 0; cy < g.K[1] && all; cy++)
            for (int cx = 0; cx < g.K[2] && all; cx++) all = vdone(a, cz, cy, cx);
    if (all && put_file(out, PDONE, at)) { fprintf(stderr, "predict: cannot write the marker of %s\n", out); bad = 1; }
    if (all && !bad && nftw(a, prm, 16, FTW_DEPTH | FTW_PHYS)) fprintf(stderr, "predict: cannot remove the chunk markers %s (the output is complete)\n", a);
    printf("predict: %s box %lld,%lld,%lld size %lld,%lld,%lld planes %d..%d of %d -> %s: %d windows of %d^3 at stride %d, %d chunks, %.1f s "
           "(%d all-zero windows skipped; net %.1f, blend %.1f, waited for reads %.1f, for writes %.1f) (%s)%s\n", ctp, b[0], b[1], b[2], b[3], b[4], b[5], c0, c1, g.K[0], out, st.nwin, W, s,
           st.nchunk, pnow() - t0, st.nzero, st.tn, st.ta, st.tr, st.tw, gpu < 0 ? "cpu" : "gpu", bad ? ": FAILED" : all ? ": complete" : "");
    net_close(m);
    zarr_close(z);
    return bad;
}

/* the checkpoint at path with "infer_win W" and "infer_stride S" as its first header lines (earlier ones of either key dropped, the
   configuration text after "cfg" untouched), written back through a temporary file. 0, or -1 */
static int ckpt_set_infer(const char *path, int W, int S)
{
    ckpt *k = ckpt_read(path);
    if (!k) { fprintf(stderr, "seamtest: cannot read %s\n", path); return -1; }
    const char *h = k->header ? k->header : "";
    const size_t n = strlen(h);
    char *o = malloc(n + 64);
    if (!o) { ckpt_free(k); return -1; }
    size_t on = (size_t)sprintf(o, "infer_win %d\ninfer_stride %d\n", W, S);
    for (const char *p = h; *p;) {
        if (!strncmp(p, "cfg\n", 4)) { memcpy(o + on, p, strlen(p)), on += strlen(p); break; }   /* the configuration: verbatim */
        const char *e = strchr(p, '\n');
        const size_t l = e ? (size_t)(e - p) + 1 : strlen(p);
        if (strncmp(p, "infer_win ", 10) && strncmp(p, "infer_stride ", 13)) memcpy(o + on, p, l), on += l;
        p += l;
    }
    o[on] = 0;
    free(k->header);
    k->header = o;
    const int r = ckpt_write(k, path);
    ckpt_free(k);
    if (r) fprintf(stderr, "seamtest: cannot write %s\n", path);
    return r;
}

/* ---------- seamtest: how far from a window's border its p_ink differs from a neighbour's ---------- */
/* N pairs of windows W^3 in the box, the second shifted by W/2 along one axis (z, y, x in turn); over their overlap, the mean |p_ink A
   - p_ink B| (raw, unmasked voxels) against d, a voxel's distance to the nearer border of either window (0 .. W/4). The plateau is the
   mean over the deepest W/16; h the smallest d from which every deeper d stays within 10 % of it; suggested stride W - 2 h (the blend's
   overlap covers the h nearest each border from both sides, at least W/2 and at most an overlap of 128). --write records infer_win W and
   that stride in the checkpoint measured: predict's defaults for it from then on (an unmeasured checkpoint: 3/4 W) */
static int cmd_seam(int argc, char **argv)
{
    const char *ctp = nullptr, *ck = nullptr, *boxs = nullptr;
    int gpu = -1, cpu = 0, W = 0, N = 24, wr = 0, S = 0;
    for (int i = 1; i < argc; i++) {
        const char *k = argv[i], *v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (!strcmp(k, "--cpu")) { cpu = 1; continue; }
        if (!strcmp(k, "--write")) { wr = 1; continue; }
        if (!v) goto usage;
        i++;
        if (!strcmp(k, "--ct")) ctp = v;
        else if (!strcmp(k, "--ckpt")) ck = v;
        else if (!strcmp(k, "--gpu")) gpu = atoi(v);
        else if (!strcmp(k, "--box")) boxs = v;
        else if (!strcmp(k, "--win")) W = atoi(v);
        else if (!strcmp(k, "--n")) N = atoi(v);
        else goto usage;
    }
    long long b[6];
    if (!ctp || !ck || !boxs || sscanf(boxs, "%lld,%lld,%lld,%lld,%lld,%lld", &b[0], &b[1], &b[2], &b[3], &b[4], &b[5]) != 6 || N < 1) goto usage;
    if ((gpu < 0) == !cpu) { fprintf(stderr, "seamtest: name the device: --gpu G or --cpu\n"); return 2; }
    if (!W) {
        ckpt *k = ck ? ckpt_read(ck) : nullptr;
        const char *iw = k ? ckpt_key(k, "infer_win") : nullptr;
        W = iw ? atoi(iw) : 288;
        ckpt_free(k);
    }
    if (W < 64 || W % 32) { fprintf(stderr, "seamtest: window %d: a multiple of 32, at least 64\n", W); return 2; }
    for (int a = 0; a < 3; a++)
        if (b[3 + a] < W + W / 2) { fprintf(stderr, "seamtest: the box needs sides of at least %d (W + W/2)\n", W + W / 2); return 2; }
    zarr *z = zarr_open(ctp, nullptr, 0);
    if (!z) return 1;
    net *m = feat_net(ck, 1, gpu, nullptr);
    if (!m) { zarr_close(z); return 1; }
    if (net_gnet(m)) gnet_keep(net_gnet(m), 0);
    const int w3[3] = {W, W, W}, H = W / 4;
    const size_t V = (size_t)W * W * W;
    uint8_t *ca = malloc(V), *cb = malloc(V), *pa = malloc(3 * V), *pb = malloc(3 * V);
    double *sum = calloc((size_t)H, sizeof *sum), *cnt = calloc((size_t)H, sizeof *cnt);
    int bad = !ca || !cb || !pa || !pb || !sum || !cnt;
    uint64_t rs = 0x9e3779b97f4a7c15ull;
    for (int i = 0; i < N && !bad; i++) {
        const int ax = i % 3;
        int64_t o[3], q[3];
        for (int a = 0; a < 3; a++) {
            rs = rs * 6364136223846793005ull + 1442695040888963407ull;
            const int64_t span = b[3 + a] - W - (a == ax ? W / 2 : 0) + 1;
            o[a] = b[a] + (int64_t)((rs >> 33) % (uint64_t)span);
            q[a] = o[a] + (a == ax ? W / 2 : 0);
        }
        const int64_t wv[3] = {W, W, W};
        if (zarr_read(z, o, wv, ca) || zarr_read(z, q, wv, cb)) { bad = 1; break; }
        zfill(ca, w3), zfill(cb, w3);
        if (pinfer(m, ca, w3, pa) || pinfer(m, cb, w3, pb)) { bad = 1; break; }
        const uint8_t *ia = pa + 2 * V, *ib = pb + 2 * V;
        for (int u0 = 0; u0 < W; u0++)
            for (int u1 = 0; u1 < W; u1++)
                for (int u2 = 0; u2 < W; u2++) {
                    const int u[3] = {u0, u1, u2};
                    if (u[ax] < W / 2) continue;
                    const size_t va = ((size_t)u0 * W + u1) * W + u2;
                    if (!ca[va]) continue;
                    int v[3] = {u0, u1, u2}, d = W;
                    v[ax] -= W / 2;
                    for (int a = 0; a < 3; a++) {
                        const int da = u[a] < W - 1 - u[a] ? u[a] : W - 1 - u[a], db = v[a] < W - 1 - v[a] ? v[a] : W - 1 - v[a];
                        d = da < d ? da : d, d = db < d ? db : d;
                    }
                    if (d >= H) continue;
                    const size_t vb = ((size_t)v[0] * W + v[1]) * W + v[2];
                    sum[d] += abs((int)ia[va] - (int)ib[vb]), cnt[d]++;
                }
    }
    if (!bad) {
        double pl = 0, pc = 0;
        for (int d = H - W / 16; d < H; d++) pl += sum[d], pc += cnt[d];
        pl = pc > 0 ? pl / pc : 0;
        int h = H;
        while (h > 0 && cnt[h - 1] > 0 && sum[h - 1] / cnt[h - 1] <= 1.1 * pl) h--;
        printf("seamtest: %d window pairs of %d^3 shifted by %d; mean |p_ink A - p_ink B| (of 1) against the distance to the nearer border:\n", N, W, W / 2);
        for (int d = 0; d < H; d += d < 16 ? 1 : 4)
            printf("  d %3d: %.4f (%.0f voxels)\n", d, cnt[d] > 0 ? sum[d] / cnt[d] / 255 : 0, cnt[d]);
        int s = W - 2 * h;
        s = s < W / 2 ? W / 2 : s;
        s = s < W - 128 ? W - 128 : s;
        printf("seamtest: plateau %.4f; within 10 %% of it from d = %d: stride %d (overlap %d) for window %d\n", pl / 255, h, s, W - s, W);
        S = s;
    }
    free(ca), free(cb), free(pa), free(pb), free(sum), free(cnt);
    net_close(m);
    zarr_close(z);
    if (!bad && wr) {
        bad = ckpt_set_infer(ck, W, S) != 0;
        if (!bad) printf("seamtest: %s now carries infer_win %d, infer_stride %d\n", ck, W, S);
    }
    return bad;
usage:
    fprintf(stderr, "usage: ultra seamtest --ckpt CKPT --ct ARRAY --box z0,y0,x0,nz,ny,nx (--gpu G | --cpu) [--win W] [--n 24] [--write]\n");
    return 2;
}
ULTRA_CMD(seamtest, cmd_seam, "seamtest: --ckpt CKPT --ct ARRAY --box z0,y0,x0,nz,ny,nx (--gpu G | --cpu) [--win W] [--n 24] [--write]: the disagreement of overlapping windows against the distance to their borders, and the stride it suggests (--write: recorded in the checkpoint as infer_win / infer_stride)");

static int cmd_predict(int argc, char **argv)
{
    const char *ctp = nullptr, *ck = nullptr, *out = nullptr, *boxs = nullptr, *crops = nullptr, *zrs = nullptr;
    int gpu = -1, W = 0, s = 0, cpu = 0, overwrite = 0, allow_res = 0;
    double um = 0;
    for (int i = 1; i < argc; i++) {
        const char *k = argv[i], *v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (!strcmp(k, "--cpu")) { cpu = 1; continue; }
        if (!strcmp(k, "--overwrite")) { overwrite = 1; continue; }
        if (!strcmp(k, "--allow-reserved")) { allow_res = 1; continue; }
        if (!v) goto usage;
        i++;
        if (!strcmp(k, "--ct")) ctp = v;
        else if (!strcmp(k, "--ckpt")) ck = v;
        else if (!strcmp(k, "--gpu")) gpu = atoi(v);
        else if (!strcmp(k, "--out")) out = v;
        else if (!strcmp(k, "--box")) boxs = v;
        else if (!strcmp(k, "--crop")) crops = v;
        else if (!strcmp(k, "--win")) W = atoi(v);
        else if (!strcmp(k, "--stride")) s = atoi(v);
        else if (!strcmp(k, "--zr")) zrs = v;
        else if (!strcmp(k, "--um")) um = atof(v);
        else goto usage;
    }
    if ((gpu < 0) == !cpu) { fprintf(stderr, "predict: name the device: --gpu G, or --cpu for the CPU reference net (hours per crop)\n"); return 2; }
    long long b[6];
    const char *bs = crops ? crops : boxs;
    if (!ctp || !ck || !out || !bs || (crops && boxs) || sscanf(bs, "%lld,%lld,%lld,%lld,%lld,%lld", &b[0], &b[1], &b[2], &b[3], &b[4], &b[5]) != 6) goto usage;
    if (crops) {
        if (s || zrs) goto usage;
        return cmd_crop(ctp, ck, out, b, gpu, W, um, overwrite, allow_res);
    }
    int c0 = 0, c1 = -1;
    if (zrs && sscanf(zrs, "%d,%d", &c0, &c1) != 2) goto usage;
    return cmd_vol(ctp, ck, out, b, gpu, W, s, c0, c1, um, overwrite);
usage:
    fprintf(stderr, "usage: ultra predict --ckpt CKPT --ct ARRAY (--gpu G | --cpu) --out GROUP [--win W] [--um UM] [--overwrite]\n"
                    "         --crop z0,y0,x0,nz,ny,nx [--allow-reserved]   the prize mode: one crop of at most 2.5 mm a side as one window\n"
                    "         --box z0,y0,x0,nz,ny,nx [--stride S] [--zr c0,c1]   any region: blended windows, chunk planes c0 .. c1 - 1 of s planes\n");
    return 2;
}
ULTRA_CMD(predict, cmd_predict, "predict: --ckpt CKPT --ct ARRAY (--gpu G | --cpu) --out GROUP (--crop z0,y0,x0,nz,ny,nx [--allow-reserved] | --box z0,y0,x0,nz,ny,nx [--stride S] [--zr c0,c1]) [--win W] [--um UM] [--overwrite]: p_ink of a checkpoint over a prize crop (one window) or a region (blended windows, resumable, z ranges), an OME-Zarr group with its completion marker");

/* the prize mode reads only its crop: a crop inside a larger array gives the same bytes as that crop alone (an array of its own,
   the larger array's CT outside the crop made different, so any read beyond the crop would show); the result does not depend on how
   far the window extends (the crop padded to the next multiple of 32 against --win 128); the CPU reference net, random weights.
   Then the command itself (below) */
static int pattr_has(const char *out, const char *needle)   /* out/0/.zattrs holds needle */
{
    char p[256], buf[16384];
    snprintf(p, sizeof p, "%s/0/.zattrs", out);
    FILE *f = fopen(p, "r");
    const size_t nb = f ? fread(buf, 1, sizeof buf - 1, f) : 0;
    if (f) fclose(f);
    buf[nb] = 0;
    return strstr(buf, needle) != nullptr;
}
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
        pinfer_slab = 32;
        bad |= predict_crop(m, z, lo, n, 0, 0.3, o[2]);
        pinfer_slab = 0;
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
        char *av[] = {"predict", "--ckpt", ckp, "--ct", d, "--crop", box, "--out", og, "--cpu", nullptr, nullptr, nullptr, nullptr};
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
        const int prov = pattr_has(og, "\"saw_reserved\": null") && pattr_has(og, "\"ckpt_crc32\": \"") && pattr_has(og, "\"ckpt_step\": null");
        ptest_nonet = 1;   /* --overwrite, and the net fails to open: the complete output stays */
        const int r3b = cmd_predict(na + 1, av);
        ptest_nonet = 0;
        const int kept = !stat(mk, &st);
        free(k->header), k->header = strdup("ink_prior 0.3\ninfer_win 64\n");   /* a minimum below the crop: the crop's own window */
        bad |= ckpt_write(k, ckp) != 0;
        const int r3c = cmd_predict(na + 1, av);
        zo = zarr_open(a0, nullptr, 0);
        const int same2 = zo && !zarr_read(zo, (int64_t[3]){0, 0, 0}, n, rb) && !memcmp(rb, o[0], Vc) && pattr_has(og, "\"win_zyx\": [96, 64, 96]");
        if (zo) zarr_close(zo);
        free(k->header), k->header = strdup("saw_reserved 1\nstep 7\nseed 5\nink_prior 0.3\n");   /* saw the reserved regions */
        bad |= ckpt_write(k, ckp) != 0;
        const int r3d = cmd_predict(na + 1, av);
        av[na + 1] = "--allow-reserved";
        const int r3e = cmd_predict(na + 2, av);
        av[na + 1] = nullptr;
        const int prov2 = pattr_has(og, "\"saw_reserved\": true") && pattr_has(og, "\"ckpt_step\": 7") && pattr_has(og, "\"ckpt_seed\": 5");
        printf("  predict --crop: provenance in the attributes %s; net fails under --overwrite: rc %d, old output %s; infer_win 64 below the crop: rc %d, %s; "
               "saw_reserved 1: rc %d (refused), --allow-reserved rc %d, recorded %s\n", prov ? "yes" : "NO", r3b, kept ? "kept" : "LOST", r3c,
               same2 ? "the crop's window, same bytes" : "DIFFERS", r3d, r3e, prov2 ? "yes" : "NO");
        bad |= !prov || !r3b || !kept || r3c || !same2 || r3d != 2 || r3e || !prov2;
        free(k->header), k->header = strdup("ink_prior 0.3\n");
        bad |= ckpt_write(k, ckp) != 0;
        unlink(mk);   /* a run that stopped */
        const int r4 = cmd_predict(na, av) || stat(mk, &st);
        nftw(og, prm, 16, FTW_DEPTH | FTW_PHYS);
        mkdir(og, 0777);   /* not ours: a directory with a file of someone else's */
        char fx[200];
        snprintf(fx, sizeof fx, "%s/theirs.txt", og);
        FILE *ff = fopen(fx, "w");
        if (ff) fclose(ff);
        const int r5 = cmd_predict(na + 1, av);
        unlink(fx), rmdir(og);
        mkdir(og, 0777);   /* empty: a run killed before its metadata (an older version): taken as absent */
        const int r5b = cmd_predict(na, av);
        /* a checkpoint path with a quote and a backslash: the attributes stay JSON and carry it */
        char qck[200];
        snprintf(qck, sizeof qck, "%s.q\"u\\o.ckpt", d);
        bad |= ckpt_write(k, qck) != 0;
        av[2] = qck, av[na] = "--overwrite";
        const int r5c = cmd_predict(na + 1, av);
        av[2] = ckp;
        char za[220], jb[16384];
        snprintf(za, sizeof za, "%s/0/.zattrs", og);
        FILE *zf = fopen(za, "r");
        const size_t zn = zf ? fread(jb, 1, sizeof jb - 1, zf) : 0;
        if (zf) fclose(zf);
        json *jj = json_parse(jb, zn);
        const json *jc = jj ? json_get(jj, "ckpt") : nullptr;
        const int jok = jc && jc->type == J_STR && !strcmp(jc->str, qck);
        json_free(jj);
        unlink(qck);
        printf("  predict --crop: empty directory taken as absent: rc %d; a quoted checkpoint path: rc %d, attributes %s\n", r5b, r5c,
               jok ? "valid JSON with the path" : "BROKEN");
        bad |= r5b || r5c || !jok;
        nftw(og, prm, 16, FTW_DEPTH | FTW_PHYS);
        char *av2[] = {"predict", "--ckpt", ckp, "--ct", d, "--crop", box, "--out", og, nullptr};
        const int r6 = cmd_predict(9, av2);   /* no device named */
        free(k->header), k->header = strdup("seed 1\n");   /* no ink prior */
        bad |= ckpt_write(k, ckp) != 0;
        const int r7 = cmd_predict(na, av);
        printf("  predict --crop: rc %d, output %s the in-memory crop, group + marker %s; rerun %d (refused), --overwrite %d, stopped run %d, "
               "foreign dir %d, no device %d, no prior %d\n", r1, same ? "equals" : "DIFFERS FROM", meta ? "present" : "MISSING", r2, r3, r4, r5, r6, r7);
        bad |= r1 || !same || !meta || !r2 || r3 || r4 || !r5 || !r6 || !r7;
        nftw(og, prm, 16, FTW_DEPTH | FTW_PHYS);
        if (dev >= 0) {   /* the largest prize crop at 8.64 um, 289 a side, with the box mode's infer_win 288: one window of 320^3 */
            char big[112];
            snprintf(big, sizeof big, "%s.big", d);
            const int64_t B[3] = {300, 300, 300};
            uint8_t *bc = malloc((size_t)300 * 300 * 300);
            for (size_t v = 0; v < (size_t)300 * 300 * 300; v++) bc[v] = (uint8_t)(90 + (v * 2654435761u >> 26) % 60);
            zarr *zb = zarr_create(big, 0, B, (const int[3]){128, 128, 128}, 0, 8.64, nullptr);
            bad |= !zb || zarr_write(zb, (int64_t[3]){0, 0, 0}, B, bc);
            if (zb) zarr_close(zb);
            free(k->header), k->header = strdup("ink_prior 0.3\ninfer_win 288\ninfer_stride 230\n");
            bad |= ckpt_write(k, ckp) != 0;
            char *av3[] = {"predict", "--ckpt", ckp, "--ct", big, "--crop", "5,6,7,289,289,289", "--out", og, "--gpu", dv, nullptr};
            const int r8 = cmd_predict(11, av3);
            zarr *zo3 = zarr_open(a0, nullptr, 0);
            size_t nz3 = 0;
            if (zo3 && !zarr_read(zo3, (int64_t[3]){0, 0, 0}, (int64_t[3]){289, 289, 289}, bc))
                for (size_t v = 0; v < (size_t)289 * 289 * 289; v++) nz3 += bc[v] != 0;
            if (zo3) zarr_close(zo3);
            const int w3 = pattr_has(og, "\"win_zyx\": [320, 320, 320]");
            printf("  predict --crop 289^3 with infer_win 288: rc %d, window 320^3 %s, %zu non-zero voxels\n", r8, w3 ? "yes" : "NO", nz3);
            bad |= r8 || !w3 || !nz3;
            free(bc);
            nftw(og, prm, 16, FTW_DEPTH | FTW_PHYS);
            nftw(big, prm, 16, FTW_DEPTH | FTW_PHYS);
        }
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

/* ---------- tests of the volume mode ---------- */
/* the blend weight written out on its own (not vwt): a tent rising 1, 2, .. over the first W - s planes, flat at W - s + 1, falling to 1 */
static unsigned tent(int W, int s, int u)
{
    const int a = u + 1, b = W - u, c = W - s + 1;
    return (unsigned)(a < b ? (a < c ? a : c) : (b < c ? b : c));
}
/* vwt is the tent at every u, and the weights of every axis position sum to M = L + 1 over the windows holding it (W 64 .. 320, s W/2 .. W,
   overlap at most 128: every such pair is checked, none refused) */
static int test_predict(void)
{
    int bad = 0, nchk = 0, want = 0;
    for (int W = 64; W <= 320; W += 32)
        for (int s = W / 2; s <= W; s += 8) {
            if (W - s > 128) continue;
            want++;
            vgrid g;
            if (vgrid_make(&g, W, s, (const int64_t[3]){1000, 1, 1})) { bad = 1; continue; }
            for (int u = 0; u < W; u++) bad |= vwt(&g, u) != tent(W, s, u);
            for (int64_t x = 0; x < 1000; x++) {
                unsigned t = 0;
                for (int k = 0; k <= (1000 + s - 1) / s; k++) {
                    const int64_t u = x - (int64_t)(k - 1) * s;
                    if (u >= 0 && u < W) t += tent(W, s, (int)u);
                }
                bad |= t != (unsigned)(W - s) + 1;
            }
            nchk++;
        }
    printf("  predict: blend weights are the tent and sum to L + 1 at every position, %d of %d window / stride pairs\n", nchk, want);
    bad |= nchk != want || want < 50;
    char dif[256];
    kdiff("ckpt=/a b/c.ckpt crc32=0000abcd ct=/x box=1,2,3,4,5,6 win=288 stride=216 prior=0.3", "ckpt=/a b/c.ckpt crc32=0000abce ct=/x box=1,2,3,4,5,6 win=288 stride=230 prior=0.3", dif, sizeof dif);
    printf("  predict: a refused resume names the fields that differ: \"%s\"\n", dif);
    bad |= strcmp(dif, "crc32, stride") != 0;
    return bad;
}
ULTRA_TEST(predict);

static int pv_cmd(int dev, const char *ckp, const char *ct, const char *box, const char *out, const char *x0, const char *x1, const char *x2, const char *x3)
{
    char dv[16];
    snprintf(dv, sizeof dv, "%d", dev);
    const char *av[20] = {"predict", "--ckpt", ckp, "--ct", ct, "--box", box, "--out", out, "--win", "64"};
    int n = 11;
    if (dev >= 0) av[n++] = "--gpu", av[n++] = dv;
    else av[n++] = "--cpu";
    const char *x[4] = {x0, x1, x2, x3};
    for (int i = 0; i < 4 && x[i]; i++) av[n++] = x[i];
    return cmd_predict(n, (char **)av);
}
static int pv_read(const char *out, const int64_t n[3], uint8_t *b)
{
    char p[256];
    snprintf(p, sizeof p, "%s/0", out);
    zarr *z = zarr_open(p, nullptr, 0);
    const int r = !z || zarr_read(z, (const int64_t[3]){0, 0, 0}, n, b);
    if (z) zarr_close(z);
    return r;
}
static int pv_has(const char *out, const char *name)
{
    char p[256];
    struct stat st;
    snprintf(p, sizeof p, "%s/%s", out, name);
    return !stat(p, &st);
}
/* the volume mode against windows blended in the test (each window read, zfilled and run on its own, weights and sums in doubles);
   then the command: z-range splits in either order, a resumed run (markers removed), column blocks of 2 x 2 chunks, the z-slab path
   (GPU) all give the same bytes; the completion marker only once every chunk is written; a complete output is not recomputed and
   another run's settings are refused; a failed chunk write stops the run before its windows are done */
static int pvol_run(int dev)
{
    int bad = 0;
    char d[96], ckp[128], o[4][128];
    snprintf(d, sizeof d, "/tmp/ultra_test_pvol.%d.zarr", (int)getpid());
    snprintf(ckp, sizeof ckp, "%s.ckpt", d);
    for (int i = 0; i < 4; i++) snprintf(o[i], sizeof o[i], "%s.out%d", d, i);
    const int64_t S[3] = {224, 224, 224}, lo[3] = {16, 20, 12}, n[3] = {150, 130, 140};
    const int W = 64, s = 48;
    const size_t VS = (size_t)S[0] * S[1] * S[2], V = (size_t)n[0] * n[1] * n[2], Vw = (size_t)W * W * W;
    uint8_t *ct = malloc(VS), *ref = malloc(V), *got = malloc(V), *wct = malloc(Vw), *prob = malloc(3 * Vw);
    double *acc = calloc(3 * V, sizeof *acc);
    for (int64_t z = 0; z < S[0]; z++)
        for (int64_t y = 0; y < S[1]; y++)
            for (int64_t x = 0; x < S[2]; x++) {
                uint8_t v = (uint8_t)(100 + 60 * sin(0.3 * z) * cos(0.2 * y + 0.1 * x) + (x * 7 + y * 3 + z) % 11);
                if ((x * 13 + y * 7 + z) % 97 == 0 || (z < 70 && y < 70 && x < 70)) v = 0;   /* zfill's voxels; a corner of air */
                ct[(z * S[1] + y) * S[2] + x] = v;
            }
    zarr *z = zarr_create(d, 0, S, (const int[3]){64, 64, 64}, 0, 8.64, nullptr);
    bad |= !z || zarr_write(z, (int64_t[3]){0, 0, 0}, S, ct);
    if (z) zarr_close(z);
    z = zarr_open(d, nullptr, 0);
    net *m = net_open(dev, 1);
    if (m && net_gnet(m)) gnet_keep(net_gnet(m), 0);
    bad |= !z || !m;
    /* the reference's own grid and weights (not vgrid / vwt): windows at (k - 1) s for k = 0 .. ceil(n / s), weights tent() */
    const int K[3] = {(int)((n[0] + s - 1) / s), (int)((n[1] + s - 1) / s), (int)((n[2] + s - 1) / s)}, L = W - s;
    int nref = 0;
    for (int kz = 0; kz <= K[0] && !bad; kz++)
        for (int ky = 0; ky <= K[1]; ky++)
            for (int kx = 0; kx <= K[2]; kx++) {
                const int64_t wo[3] = {(int64_t)(kz - 1) * s, (int64_t)(ky - 1) * s, (int64_t)(kx - 1) * s};
                bad |= zarr_read(z, (const int64_t[3]){lo[0] + wo[0], lo[1] + wo[1], lo[2] + wo[2]}, (const int64_t[3]){W, W, W}, wct);
                zfill(wct, (const int[3]){W, W, W});
                int any = 0;
                for (size_t v = 0; v < Vw && !any; v++) any = wct[v];
                if (any) net_infer(m, wct, (const int[3]){W, W, W}, prob), nref++;
                else memset(prob, 0, 3 * Vw);
                for (int u0 = 0; u0 < W; u0++)
                    for (int u1 = 0; u1 < W; u1++)
                        for (int u2 = 0; u2 < W; u2++) {
                            const int64_t b0 = wo[0] + u0, b1 = wo[1] + u1, b2 = wo[2] + u2;
                            if (b0 < 0 || b1 < 0 || b2 < 0 || b0 >= n[0] || b1 >= n[1] || b2 >= n[2]) continue;
                            const double w = (double)tent(W, s, u0) * tent(W, s, u1) * tent(W, s, u2);
                            const size_t v = ((size_t)b0 * n[1] + b1) * n[2] + b2, q = ((size_t)u0 * W + u1) * W + u2;
                            acc[3 * v] += w * prob[2 * Vw + q], acc[3 * v + 1] += w * prob[Vw + q], acc[3 * v + 2] += w;
                        }
            }
    const double M3 = pow(L + 1, 3), r03 = 0.3 / 0.7;
    size_t wsbad = 0, nz = 0;
    for (size_t v = 0; v < V; v++) {
        wsbad += acc[3 * v + 2] != M3;
        /* the ink prior 0.3 written out (not ink_prior_table): ink' = (i + p) r i / (r i + p), zeros taken as 0.5, rounded, as a u8 */
        const int i = (int)floor(acc[3 * v] / acc[3 * v + 2] + 0.5), q = (int)floor(acc[3 * v + 1] / acc[3 * v + 2] + 0.5);
        const double ri = r03 * (i ? i : 0.5), pp = q ? q : 0.5;
        ref[v] = (uint8_t)((int)lrint((double)(i + q) * ri / (ri + pp)) & 255);
        nz += ref[v] != 0;
    }
    printf("  pvol: reference: %d windows run, weights sum to (L + 1)^3 at %zu of %zu voxels, %zu voxels non-zero\n", nref, V - wsbad, V, nz);
    bad |= wsbad != 0 || !nz;
    ckpt *k = ckpt_new();
    if (m) net_save(m, k);
    k->header = strdup("ink_prior 0.3\n");
    bad |= ckpt_write(k, ckp) != 0;
    ckpt_free(k);
    if (m) net_close(m);   /* one net per thread: the command opens its own */
    char box[96];
    snprintf(box, sizeof box, "%lld,%lld,%lld,%lld,%lld,%lld", (long long)lo[0], (long long)lo[1], (long long)lo[2], (long long)n[0], (long long)n[1], (long long)n[2]);
    /* the whole box */
    int r = pv_cmd(dev, ckp, d, box, o[0], "--stride", "48", nullptr, nullptr);
    const vstat full = pvol_last;
    bad |= r || pv_read(o[0], n, got);
    size_t dif = 0, d1 = 0;
    for (size_t v = 0; v < V; v++) dif += got[v] != ref[v], d1 += abs(got[v] - ref[v]) > 1;
    const int meta = pv_has(o[0], PDONE) && pv_has(o[0], ".zgroup") && pv_has(o[0], ".zattrs");
    printf("  pvol: whole box rc %d, %d windows (%d all zero skipped), %d chunks; vs the reference %zu voxels differ (%zu by more than 1); "
           "group + marker %s\n", r, full.nwin, full.nzero, full.nchunk, dif, d1, meta ? "present" : "MISSING");
    bad |= d1 != 0 || !meta || full.nwin != nref || full.nchunk != K[0] * K[1] * K[2];
    uint8_t *b2 = malloc(V);
    /* z ranges in reverse order: the marker after the second only; the same bytes */
    const int r1 = pv_cmd(dev, ckp, d, box, o[1], "--stride", "48", "--zr", "2,4");
    const int m1 = pv_has(o[1], PDONE);
    const int r2 = pv_cmd(dev, ckp, d, box, o[1], "--stride", "48", "--zr", "0,2");
    const int m2 = pv_has(o[1], PDONE);
    bad |= pv_read(o[1], n, b2);
    const int same1 = !memcmp(b2, got, V);
    const int nodone = !pv_has(o[1], "done") && !pv_has(o[0], "done");   /* complete: the chunk markers removed */
    /* resume: planes 0..1 done, then 4 of their markers removed (a run killed before writing them) */
    char p[256];
    nftw(o[1], prm, 16, FTW_DEPTH | FTW_PHYS);
    const int r2b = pv_cmd(dev, ckp, d, box, o[1], "--stride", "48", "--zr", "0,2");
    const int rm[4][3] = {{0, 0, 1}, {1, 2, 2}, {1, 1, 0}, {0, 2, 0}};
    for (int i = 0; i < 4; i++) snprintf(p, sizeof p, "%s/done/%d/%d.%d", o[1], rm[i][0], rm[i][1], rm[i][2]), unlink(p);
    const int r3 = r2b || pv_cmd(dev, ckp, d, box, o[1], "--stride", "48", "--overwrite", nullptr);   /* this run, incomplete: resumed, not cleared */
    const vstat res = pvol_last;
    bad |= pv_read(o[1], n, b2);
    const int same2 = !memcmp(b2, got, V) && pv_has(o[1], PDONE) && !pv_has(o[1], "done");
    printf("  pvol: z ranges 2..4 then 0..2: rc %d %d, marker after the first %d, after the second %d, %s, chunk markers %s; planes 0..1 with 4 "
           "markers lost, resumed under --overwrite: rc %d, %d windows, %d chunks, %s\n", r1, r2, m1, m2, same1 ? "same bytes" : "BYTES DIFFER", nodone ? "removed" : "LEFT",
           r3, res.nwin, res.nchunk, same2 ? "same bytes" : "BYTES DIFFER");
    bad |= r1 || r2 || m1 || !m2 || !same1 || !nodone || r3 || !same2 || res.nchunk != 4 + 2 * K[1] * K[2] || res.nwin >= full.nwin;
    /* the provenance in the attributes; --overwrite with a net that fails to open keeps the complete output */
    const int prov = pattr_has(o[0], "\"saw_reserved\": null") && pattr_has(o[0], "\"ckpt_crc32\": \"") && pattr_has(o[0], " crc32=");
    ptest_nonet = 1;
    const int r3b = pv_cmd(dev, ckp, d, box, o[0], "--stride", "56", "--overwrite", nullptr);
    ptest_nonet = 0;
    const int kept = pv_has(o[0], PDONE) && !pv_read(o[0], n, b2) && !memcmp(b2, got, V);
    printf("  pvol: provenance in the attributes %s; --overwrite with a net that fails: rc %d, old output %s\n", prov ? "yes" : "NO", r3b, kept ? "kept" : "LOST");
    bad |= !prov || !r3b || !kept;
    /* complete: nothing to do; other settings refused */
    const int r4 = pv_cmd(dev, ckp, d, box, o[0], "--stride", "48", nullptr, nullptr);
    const int w4 = pvol_last.nwin;
    const int r5 = pv_cmd(dev, ckp, d, box, o[0], "--stride", "56", nullptr, nullptr);
    /* column blocks of 2 x 2 chunks (and on the GPU z-slabs of 32 planes) */
    pvol_sb = 2, pinfer_slab = dev >= 0 ? 32 : 0;
    const int r6 = pv_cmd(dev, ckp, d, box, o[2], "--stride", "48", nullptr, nullptr);
    pvol_sb = 0, pinfer_slab = 0;
    bad |= pv_read(o[2], n, b2);
    const int same3 = !memcmp(b2, got, V);
    printf("  pvol: complete rerun rc %d with %d windows; other stride rc %d (refused); column blocks of 2 x 2 chunks%s: rc %d, %s\n", r4, w4, r5,
           dev >= 0 ? " in z-slabs of 32" : "", r6, same3 ? "same bytes" : "BYTES DIFFER");
    bad |= r4 || w4 || !r5 || r6 || !same3;
    /* a failed write: the output array's directory made read-only after plane 3 exists, so plane 0's chunk files cannot be created */
    if (!geteuid()) printf("  pvol: running as root: a read-only directory does not stop writes, the failed-write check is skipped\n");
    else {
        mkdir(o[3], 0777);   /* empty: taken as absent */
        const int r7 = pv_cmd(dev, ckp, d, box, o[3], "--stride", "48", "--zr", "3,4");
        snprintf(p, sizeof p, "%s/0", o[3]);
        chmod(p, 0555);
        const int r8 = pv_cmd(dev, ckp, d, box, o[3], "--stride", "48", nullptr, nullptr);
        const vstat fl = pvol_last;
        chmod(p, 0777);
        printf("  pvol: chunk writes failing: rc %d after %d windows of the %d the rest needs, marker %d\n", r8, fl.nwin, full.nwin - 16, pv_has(o[3], PDONE));
        bad |= r7 || !r8 || fl.nwin >= full.nwin - 16 || pv_has(o[3], PDONE);
    }
    /* seamtest --write: the measured window and stride become the checkpoint's own (earlier lines replaced, the rest kept) */
    {
        ckpt *k0 = ckpt_read(ckp);
        if (k0) {
            char *h = malloc(strlen(k0->header) + 64);
            sprintf(h, "infer_stride 7\n%scfg\ninfer_stride 9\n", k0->header);
            free(k0->header), k0->header = h;
            bad |= ckpt_write(k0, ckp) != 0;
        }
        char dv[16], sbox[96];
        snprintf(dv, sizeof dv, "%d", dev);
        snprintf(sbox, sizeof sbox, "%lld,%lld,%lld,96,96,96", (long long)lo[0] + 20, (long long)lo[1] + 20, (long long)lo[2] + 20);
        const char *av[] = {"seamtest", "--ckpt", ckp, "--ct", d, "--box", sbox, "--win", "64", "--n", "3", "--write", dev >= 0 ? "--gpu" : "--cpu", dv};
        const int rs = cmd_seam(dev >= 0 ? 14 : 13, (char **)av);
        ckpt *k1 = ckpt_read(ckp);
        const char *iw = k1 ? ckpt_key(k1, "infer_win") : nullptr, *is = k1 ? ckpt_key(k1, "infer_stride") : nullptr, *cf = k1 ? ckpt_cfg(k1) : nullptr;
        const int sw = is ? atoi(is) : -1;
        int ok = !rs && iw && atoi(iw) == 64 && sw >= 32 && sw <= 64 && k1 && ckpt_key(k1, "ink_prior") && cf && !strcmp(cf, "infer_stride 9\n") &&
                       !strstr(k1->header, "infer_stride 7") && k0 && k1->nt == k0->nt && k1->nt > 0 && 1;
        for (int i = 0; ok && i < k0->nt; i++)   /* every tensor (p, ema, opt, ...) */
            ok = !strcmp(k1->t[i].name, k0->t[i].name) && k1->t[i].n == k0->t[i].n && !memcmp(k1->t[i].d, k0->t[i].d, k0->t[i].n * 4);
        printf("  pvol: seamtest --write: rc %d, checkpoint infer_win %d infer_stride %d, prior, cfg text and weights kept: %s\n", rs, iw ? atoi(iw) : -1, sw, ok ? "yes" : "NO");
        bad |= !ok;
        ckpt_free(k0), ckpt_free(k1);
    }
    for (int i = 0; i < 4; i++) nftw(o[i], prm, 16, FTW_DEPTH | FTW_PHYS);
    unlink(ckp);
    if (z) zarr_close(z);
    free(ct), free(ref), free(got), free(b2), free(wct), free(prob), free(acc);
    nftw(d, prm, 16, FTW_DEPTH | FTW_PHYS);
    return bad;
}
static int test_pvol(void) { return pvol_run(-1); }
ULTRA_TEST(pvol);
static int test_gpvol(void)
{
    GPU_TEST_DEV(dev);
    return pvol_run(dev);
}
ULTRA_TEST(gpvol);

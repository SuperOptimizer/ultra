/* `ultra meshview`: volumes sampled along a segment's mesh, beside its label canvas, for looking at ink with the eye.
   For a crop of the label canvas (canvas level K: px (r, c) covers level-0 canvas px [c 2^K, (c + 1) 2^K)), each px's mesh point P (the
   tifxyz grid bilinear at ((c + co) s, (r + co) s), s = the mesh's scale x 2^K, co = (1 - 2^-K) / 2) and unit normal N = du x dv, on CT
   level L (a level-0 point p is level-L (p + 0.5) / 2^L - 0.5). Per --vol: the maximum of the trilinear volume over t in [t0, t1] voxels
   along N in half-voxel steps; --ct: the mean over the same span. Panels in order ct, vols, label (> 127 white); side by side for a tall
   crop, stacked for a wide one, 4 px apart. A vol given as ARRAY@z,y,x is a box whose voxel 0 is level-L voxel (z, y, x) (ultra predict's
   output). Px off the mesh, and samples outside a volume, are 0. */
#include "ultra.h"
#include "json.h"
#include "png.h"
#include "tiff.h"
#include "zarr.h"
#include "fp.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const float *g[3];   /* tifxyz x, y, z: level-0 voxels, < 0 unset */
    int gw, gh, L;
    double s, co;
} mvmesh;

/* canvas px (r, c): P (level-L z y x), unit N (z y x) = du x dv; 0 when the four grid nodes are set */
static int mv_pn(const mvmesh *M, int r, int c, double P[3], double N[3])
{
    const double gu = (c + M->co) * M->s, gv = (r + M->co) * M->s;
    const int w = M->gw, h = M->gh;
    if (gu < 0 || gv < 0 || gu > w - 1 || gv > h - 1) return -1;
    int c0 = (int)gu, r0 = (int)gv;
    if (c0 >= w - 1) c0 = w - 2;
    if (r0 >= h - 1) r0 = h - 2;
    const double fu = gu - c0, fv = gv - r0, sc = 1.0 / (1 << M->L);
    const size_t i00 = (size_t)r0 * w + c0, i01 = i00 + 1, i10 = i00 + w, i11 = i10 + 1;
    double du[3], dv[3];
    for (int d = 0; d < 3; d++) {
        const float *A = M->g[2 - d];
        const double a = A[i00], b = A[i01], e = A[i10], f = A[i11];
        if (a < 0 || b < 0 || e < 0 || f < 0) return -1;
        P[d] = ((1 - fv) * ((1 - fu) * a + fu * b) + fv * ((1 - fu) * e + fu * f) + 0.5) * sc - 0.5;
        du[d] = (1 - fv) * (b - a) + fv * (f - e);
        dv[d] = (1 - fu) * (e - a) + fu * (f - b);
    }
    N[0] = du[1] * dv[2] - du[2] * dv[1], N[1] = du[2] * dv[0] - du[0] * dv[2], N[2] = du[0] * dv[1] - du[1] * dv[0];
    const double nl = sqrt(N[0] * N[0] + N[1] * N[1] + N[2] * N[2]);
    if (!(nl > 1e-12)) return -1;
    for (int d = 0; d < 3; d++) N[d] /= nl;
    return 0;
}

static double mv_tri(const uint8_t *v, const int64_t n[3], double z, double y, double x)   /* trilinear, 0 outside */
{
    const double fz = floor(z), fy = floor(y), fx = floor(x), dz = z - fz, dy = y - fy, dx = x - fx;
    const int64_t iz = (int64_t)fz, iy = (int64_t)fy, ix = (int64_t)fx;
    double s = 0;
    for (int k = 0; k < 8; k++) {
        const int64_t a = iz + (k >> 2), b = iy + (k >> 1 & 1), c = ix + (k & 1);
        if (a < 0 || b < 0 || c < 0 || a >= n[0] || b >= n[1] || c >= n[2]) continue;
        s += (k >> 2 ? dz : 1 - dz) * (k >> 1 & 1 ? dy : 1 - dy) * (k & 1 ? dx : 1 - dx) * v[((size_t)a * n[1] + b) * n[2] + c];
    }
    return s;
}

/* the panel of one volume: box v (origin o, size n, level-L voxels) over the crop's points P / normals N (6 doubles per px, P[0] NAN off
   the mesh); mean (ct) or max over t in [t0, t1]; writes h x w bytes */
static void mv_panel(const double *PN, int h, int w, const uint8_t *v, const int64_t o[3], const int64_t n[3], double t0, double t1, int mean,
                     uint8_t *out)
{
    for (size_t i = 0; i < (size_t)h * w; i++) {
        const double *q = PN + i * 6;
        if (fp_isnan(q[0])) { out[i] = 0; continue; }
        double mx = 0, sm = 0;
        int ns = 0;
        for (double t = t0; t <= t1 + 1e-9; t += 0.5, ns++) {
            const double s = mv_tri(v, n, q[0] + t * q[3] - o[0], q[1] + t * q[4] - o[1], q[2] + t * q[5] - o[2]);
            mx = s > mx ? s : mx, sm += s;
        }
        const double r = mean ? sm / ns : mx;
        out[i] = (uint8_t)(r < 0 ? 0 : r > 255 ? 255 : lrint(r));
    }
}

static float *mv_f32(const char *dir, char k, int *w, int *h)
{
    char p[4200];
    snprintf(p, sizeof p, "%s/%c.tif", dir, k);
    tiff *t = tiff_open_file(p);
    tiff_page pi;
    float *g = nullptr;
    if (t && !tiff_page_info(t, 0, &pi) && pi.bits == 32 && pi.fmt == 3 && pi.spp == 1) {
        g = malloc((size_t)pi.w * pi.h * 4), *w = pi.w, *h = pi.h;
        if (tiff_read_page(t, 0, g)) free(g), g = nullptr;
    }
    if (t) tiff_close(t);
    if (!g) fprintf(stderr, "meshview: cannot read %s\n", p);
    return g;
}
/* a 2-D u8 canvas: level K of an OME group, or the array itself (read as shape (1, h, w)) */
static uint8_t *mv_canvas(const char *p, int K, int *w, int *h)
{
    char a[4200];
    json *g = zarr_attrs(p);
    const int grp = g && (json_get(g, "ome") || json_get(g, "multiscales"));
    json_free(g);
    snprintf(a, sizeof a, grp ? "%s/%d" : "%s", p, K);
    zarr *z = zarr_open(a, nullptr, 0);
    const int64_t *sh = z ? zarr_shape(z) : nullptr;
    uint8_t *b = nullptr;
    if (sh && sh[0] == 1) {
        *w = (int)sh[2], *h = (int)sh[1];
        b = malloc((size_t)sh[1] * sh[2]);
        if (zarr_read(z, (int64_t[3]){0, 0, 0}, sh, b)) free(b), b = nullptr;
    }
    if (z) zarr_close(z);
    if (!b) fprintf(stderr, "meshview: cannot read %s as a 2-D u8 canvas\n", a);
    return b;
}

static int meshview(int argc, char **argv)
{
    const char *mesh = nullptr, *canvas = nullptr, *out = nullptr, *ctp = nullptr, *vp[5];
    int64_t vo[5][3] = {};
    char vb[5][4200];
    int nv = 0, L = -1, K = 0, crop[4] = {0, 0, 0, 0};
    double t0 = -3, t1 = 3;
    for (int i = 1; i + 1 < argc; i += 2) {
        const char *k = argv[i], *v = argv[i + 1];
        long long a, b, c;
        if (!strcmp(k, "--mesh")) mesh = v;
        else if (!strcmp(k, "--canvas")) canvas = v;
        else if (!strcmp(k, "--out")) out = v;
        else if (!strcmp(k, "--ct")) ctp = v;
        else if (!strcmp(k, "--level")) L = atoi(v);
        else if (!strcmp(k, "--canvas-level")) K = atoi(v);
        else if (!strcmp(k, "--crop") && sscanf(v, "%d,%d,%d,%d", &crop[0], &crop[1], &crop[2], &crop[3]) == 4) {}
        else if (!strcmp(k, "--t") && sscanf(v, "%lf:%lf", &t0, &t1) == 2) {}
        else if (!strcmp(k, "--vol") && nv < 5) {
            const char *at = strrchr(v, '@');
            snprintf(vb[nv], sizeof vb[nv], "%.*s", at ? (int)(at - v) : (int)strlen(v), v);
            if (at && sscanf(at + 1, "%lld,%lld,%lld", &a, &b, &c) != 3) { mesh = nullptr; break; }
            if (at) vo[nv][0] = a, vo[nv][1] = b, vo[nv][2] = c;
            vp[nv] = vb[nv], nv++;
        } else { mesh = nullptr; break; }
    }
    if (!mesh || !canvas || !out || L < 0 || L > 8 || K < 0 || K > 8 || t1 < t0) {
        fprintf(stderr, "usage: ultra meshview --mesh TIFXYZ --level L --canvas ZARR [--canvas-level K] [--crop r0,c0,h,w] [--ct ARRAY] [--vol ARRAY[@z,y,x]]... "
                        "[--t -3:3] --out PNG\n");
        return 2;
    }
    char p[4200];
    snprintf(p, sizeof p, "%s/meta.json", mesh);
    FILE *f = fopen(p, "rb");
    char m[65536];
    const size_t mn = f ? fread(m, 1, sizeof m - 1, f) : 0;
    if (f) fclose(f);
    json *mj = json_parse(m, mn);
    mvmesh M = {.L = L, .s = json_num(json_at(json_get(mj, "scale"), 0), 0) * (1 << K), .co = (1 - 1.0 / (1 << K)) / 2};
    json_free(mj);
    float *g[3] = {};
    for (int k = 0; k < 3; k++) {
        int w, h;
        g[k] = mv_f32(mesh, "xyz"[k], &w, &h);
        if (!g[k] || (k && (w != M.gw || h != M.gh))) { fprintf(stderr, "meshview: bad mesh %s\n", mesh); return 1; }
        M.gw = w, M.gh = h;
    }
    M.g[0] = g[0], M.g[1] = g[1], M.g[2] = g[2];
    int W, H;
    uint8_t *lab = mv_canvas(canvas, K, &W, &H);
    if (!lab || !(M.s > 0)) return 1;
    if (crop[2] <= 0) crop[0] = crop[1] = 0, crop[2] = H, crop[3] = W;
    const int r0 = crop[0], c0 = crop[1], h = crop[2], w = crop[3];
    if (r0 < 0 || c0 < 0 || w < 1 || r0 + h > H || c0 + w > W) { fprintf(stderr, "meshview: crop outside the %d x %d canvas\n", W, H); return 1; }
    double *PN = malloc((size_t)h * w * 6 * sizeof *PN), lo[3] = {DBL_MAX, DBL_MAX, DBL_MAX}, hi[3] = {-DBL_MAX, -DBL_MAX, -DBL_MAX}, zl[2] = {DBL_MAX, -DBL_MAX};
    for (int r = 0; r < h; r++)
        for (int c = 0; c < w; c++) {
            double *q = PN + ((size_t)r * w + c) * 6;
            if (mv_pn(&M, r0 + r, c0 + c, q, q + 3)) { q[0] = NAN; continue; }
            for (int d = 0; d < 3; d++) lo[d] = q[d] < lo[d] ? q[d] : lo[d], hi[d] = q[d] > hi[d] ? q[d] : hi[d];
            const double z0 = (q[0] + 0.5) * (1 << L) - 0.5;
            zl[0] = z0 < zl[0] ? z0 : zl[0], zl[1] = z0 > zl[1] ? z0 : zl[1];
        }
    if (lo[0] > hi[0]) { fprintf(stderr, "meshview: no mesh point in the crop\n"); return 1; }
    printf("meshview: crop %d,%d %dx%d of a %dx%d canvas (level %d); level-%d box z %.0f..%.0f y %.0f..%.0f x %.0f..%.0f; level-0 z %.0f..%.0f\n", r0, c0, h, w,
           W, H, K, L, lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], zl[0], zl[1]);
    const double reach = fmax(fabs(t0), fabs(t1)) + 2;
    const int np = nv + 1 + (ctp != nullptr), vert = w > h, PW = vert ? w : np * w + (np - 1) * 4, PH = vert ? np * h + (np - 1) * 4 : h;
    uint8_t *img = calloc((size_t)PW * PH, 1), *pan = malloc((size_t)h * w);
    int bad = 0;
    for (int k = 0; k < np; k++) {
        if (k < np - 1) {
            const int isct = ctp && !k, vi = k - (ctp != nullptr);
            const char *path = isct ? ctp : vp[vi];
            const int64_t *o = isct ? (const int64_t[3]){0, 0, 0} : vo[vi];
            int64_t bl[3], bn[3];
            for (int d = 0; d < 3; d++) bl[d] = (int64_t)floor(lo[d] - reach), bn[d] = (int64_t)ceil(hi[d] + reach) - bl[d] + 1;
            zarr *z = zarr_open(path, nullptr, 0);
            uint8_t *box = malloc((size_t)bn[0] * bn[1] * bn[2]);
            if (!z || zarr_read(z, (const int64_t[3]){bl[0] - o[0], bl[1] - o[1], bl[2] - o[2]}, bn, box)) {
                fprintf(stderr, "meshview: cannot read %s\n", path);
                return 1;
            }
            zarr_close(z);
            mv_panel(PN, h, w, box, bl, bn, t0, t1, isct, pan);
            free(box);
            double sm = 0;
            for (size_t i = 0; i < (size_t)h * w; i++) sm += pan[i];
            printf("  panel %d: %s %s, mean %.2f\n", k, isct ? "mean of" : "max of", path, sm / ((double)h * w));
        } else
            for (int r = 0; r < h; r++)
                for (int c = 0; c < w; c++) pan[(size_t)r * w + c] = lab[(size_t)(r0 + r) * W + c0 + c] > 127 ? 255 : 0;
        for (int r = 0; r < h; r++)
            memcpy(img + (vert ? ((size_t)k * (h + 4) + r) * PW : (size_t)r * PW + (size_t)k * (w + 4)), pan + (size_t)r * w, (size_t)w);
    }
    bad = png_write_gray(out, img, PW, PH) != 0;
    printf("meshview: wrote %s (%d x %d)\n", out, PW, PH);
    free(img), free(pan), free(PN), free(lab);
    for (int k = 0; k < 3; k++) free(g[k]);
    return bad;
}
ULTRA_CMD(meshview, meshview, "volumes along a segment's mesh beside its label canvas: meshview --mesh TIFXYZ --level L --canvas ZARR [--canvas-level K] "
                              "[--crop r0,c0,h,w] [--ct ARRAY] [--vol ARRAY[@z,y,x]]... [--t -3:3] --out PNG");

/* a flat mesh z = 20.25 level-0 voxels (grid 9 x 9, nodes 4 voxels apart in x and y, scale 0.25: a 33 x 33 canvas at K = 0), level 0;
   a volume whose value is 8 z: the max over t in [-1, 2] along du x dv and the mean over [-1, 1] (8 x 20.25) anywhere on the mesh, and a
   box origin that moves the samples */
static int test_meshview(void)
{
    enum { G = 9 };
    float x[G * G], y[G * G], z[G * G];
    for (int i = 0; i < G * G; i++) x[i] = 4.0f * (i % G) + 2, y[i] = 4.0f * (i / G) + 2, z[i] = 20.25f;
    mvmesh M = {.g = {x, y, z}, .gw = G, .gh = G, .L = 0, .s = 0.25, .co = 0};
    const int h = 33, w = 33;
    double *PN = malloc((size_t)h * w * 6 * sizeof *PN);
    int off = 0;
    for (int r = 0; r < h; r++)
        for (int c = 0; c < w; c++) {
            double *q = PN + ((size_t)r * w + c) * 6;
            if (mv_pn(&M, r, c, q, q + 3)) q[0] = NAN, off++;
        }
    const int64_t n[3] = {32, 40, 40}, o0[3] = {0, 0, 0}, o1[3] = {4, 0, 0};
    uint8_t *v = malloc((size_t)n[0] * n[1] * n[2]), pmax[33 * 33], pmean[33 * 33], psh[33 * 33];
    for (int64_t a = 0; a < n[0]; a++) memset(v + (size_t)a * n[1] * n[2], (int)(8 * a), (size_t)(n[1] * n[2]));
    mv_panel(PN, h, w, v, o0, n, -1, 2, 0, pmax);
    mv_panel(PN, h, w, v, o0, n, -1, 1, 1, pmean);
    mv_panel(PN, h, w, v, o1, n, -1, 2, 0, psh);   /* the box starts at z 4: the same samples read 4 slices lower */
    /* N is +-z (du x dv of this grid): the max over t in [-1, 2] lies at z = 20.25 + 2 N_z or 20.25 - N_z */
    const double nz = PN[3], zmax = 20.25 + (nz > 0 ? 2 : 1), zsh = zmax - 4;
    int bad = off != 0 || fabs(fabs(nz) - 1) > 1e-9;
    for (int i = 0; i < h * w; i++)
        bad |= abs(pmax[i] - (int)lrint(8 * zmax)) > 1 || abs(pmean[i] - (int)lrint(8 * 20.25)) > 1 || abs(psh[i] - (int)lrint(8 * zsh)) > 1;
    printf("  meshview: flat mesh, N_z %+.0f, %d of %d px off the mesh; max %d (want %ld), mean %d (want %ld), shifted box %d (want %ld)\n", nz, off, h * w,
           pmax[500], lrint(8 * zmax), pmean[500], lrint(8 * 20.25), psh[500], lrint(8 * zsh));
    free(PN), free(v);
    return bad;
}
ULTRA_TEST(meshview);

/* a 2-D zarr v2 array (a published label canvas level) reads as shape (1, h, w): mv_canvas on a 3 x 5 raw array */
#include <sys/stat.h>
#include <unistd.h>
static int test_canvas2d(void)
{
    char d[96], p[128];
    snprintf(d, sizeof d, "/tmp/ultra_test_canvas2d.%d", (int)getpid());
    mkdir(d, 0777);
    snprintf(p, sizeof p, "%s/.zarray", d);
    FILE *f = fopen(p, "w");
    if (!f) return 1;
    fputs("{\"zarr_format\": 2, \"shape\": [3, 5], \"chunks\": [3, 5], \"dtype\": \"|u1\", \"compressor\": null, \"fill_value\": 0, \"order\": \"C\", \"filters\": null}\n", f);
    fclose(f);
    snprintf(p, sizeof p, "%s/0.0", d);
    f = fopen(p, "wb");
    uint8_t v[15];
    for (int i = 0; i < 15; i++) v[i] = (uint8_t)(10 * i);
    if (!f) return 1;
    fwrite(v, 1, 15, f), fclose(f);
    int w = 0, h = 0, bad = 0;
    uint8_t *c = mv_canvas(d, 0, &w, &h);
    bad |= !c || w != 5 || h != 3;
    for (int i = 0; c && !bad && i < 15; i++) bad |= c[i] != v[i];
    printf("  canvas2d: %d x %d, values %s\n", w, h, bad ? "WRONG" : "as written");
    free(c);
    unlink(p);
    snprintf(p, sizeof p, "%s/.zarray", d), unlink(p);
    rmdir(d);
    return bad;
}
ULTRA_TEST(canvas2d);

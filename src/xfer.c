/* Fine scan -> evaluation-recipe scan transfer (docs/DATA.md 7).
   reg: ufsm reg record (transform.json: moving L0 xyz -> fixed L0 xyz affine T; field.json + field.f32: displacement D on the fixed grid);
   fixed point p maps to the moving point m = T^-1 (p + D(p)). */
#include "ultra.h"
#include "zarr.h"
#include "json.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { double T[3][4], Ti[3][4], org[3], sp; int n[3]; float *D; } xreg;   /* n: nz, ny, nx */

static char *slurp(const char *p, size_t *len)
{
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); return nullptr; }
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = malloc((size_t)n + 1);
    if (fread(b, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(b); return nullptr; }
    fclose(f);
    b[n] = 0;
    if (len) *len = (size_t)n;
    return b;
}
static int xreg_load(xreg *r, const char *dir)
{
    char p[4096];
    size_t len;
    snprintf(p, sizeof p, "%s/transform.json", dir);
    char *t = slurp(p, &len);
    if (!t) return -1;
    json *j = json_parse(t, len);
    free(t);
    const json *m = json_get(j, "transformation_matrix");
    if (!m || m->n < 3) { fprintf(stderr, "xreg: %s: no transformation_matrix\n", p); return -1; }
    for (int a = 0; a < 3; a++) for (int b = 0; b < 4; b++) r->T[a][b] = json_num(json_at(json_at(m, (size_t)a), (size_t)b), 0);
    json_free(j);
    const double (*A)[4] = r->T;
    const double det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
                       A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
    double I[3][3] = {{A[1][1] * A[2][2] - A[1][2] * A[2][1], A[0][2] * A[2][1] - A[0][1] * A[2][2], A[0][1] * A[1][2] - A[0][2] * A[1][1]},
                      {A[1][2] * A[2][0] - A[1][0] * A[2][2], A[0][0] * A[2][2] - A[0][2] * A[2][0], A[0][2] * A[1][0] - A[0][0] * A[1][2]},
                      {A[1][0] * A[2][1] - A[1][1] * A[2][0], A[0][1] * A[2][0] - A[0][0] * A[2][1], A[0][0] * A[1][1] - A[0][1] * A[1][0]}};
    for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) r->Ti[a][b] = I[a][b] / det;
        r->Ti[a][3] = 0;
    }
    for (int a = 0; a < 3; a++) r->Ti[a][3] = -(r->Ti[a][0] * A[0][3] + r->Ti[a][1] * A[1][3] + r->Ti[a][2] * A[2][3]);
    snprintf(p, sizeof p, "%s/field.json", dir);
    t = slurp(p, &len);
    r->D = nullptr;
    if (!t) return 0;   /* affine only */
    j = json_parse(t, len);
    free(t);
    const json *sh = json_get(j, "shape"), *o = json_get(j, "origin_xyz");
    for (int a = 0; a < 3; a++) { r->n[a] = (int)json_num(json_at(sh, (size_t)a), 0); r->org[a] = json_num(json_at(o, (size_t)a), 0); }
    r->sp = json_num(json_get(j, "spacing"), 0);
    json_free(j);
    snprintf(p, sizeof p, "%s/field.f32", dir);
    const size_t cnt = (size_t)r->n[0] * (size_t)r->n[1] * (size_t)r->n[2] * 3;
    FILE *f = fopen(p, "rb");
    r->D = malloc(cnt * 4);
    if (!f || fread(r->D, 4, cnt, f) != cnt) { fprintf(stderr, "xreg: %s: short\n", p); return -1; }
    fclose(f);
    return 0;
}
/* fixed L0 (x, y, z) -> moving L0 (x, y, z) */
static void xreg_map(const xreg *r, const double p[3], double m[3])
{
    double q[3] = {p[0], p[1], p[2]};
    if (r->D) {
        double g[3];
        int i0[3];
        const int nn[3] = {r->n[2], r->n[1], r->n[0]};   /* x, y, z node counts */
        for (int a = 0; a < 3; a++) {
            double u = (p[a] - r->org[a]) / r->sp;
            u = u < 0 ? 0 : u > nn[a] - 1 ? nn[a] - 1 : u;
            i0[a] = (int)u;
            if (i0[a] > nn[a] - 2) i0[a] = nn[a] - 2;
            if (i0[a] < 0) i0[a] = 0;
            g[a] = u - i0[a];
        }
        for (int c = 0; c < 8; c++) {
            const int dx = c & 1, dy = c >> 1 & 1, dz = c >> 2;
            const double wgt = (dx ? g[0] : 1 - g[0]) * (dy ? g[1] : 1 - g[1]) * (dz ? g[2] : 1 - g[2]);
            const int ix = i0[0] + dx < nn[0] ? i0[0] + dx : nn[0] - 1, iy = i0[1] + dy < nn[1] ? i0[1] + dy : nn[1] - 1,
                      iz = i0[2] + dz < nn[2] ? i0[2] + dz : nn[2] - 1;
            const float *d = r->D + (((size_t)iz * (size_t)r->n[1] + (size_t)iy) * (size_t)r->n[2] + (size_t)ix) * 3;
            for (int a = 0; a < 3; a++) q[a] += wgt * (double)d[a];
        }
    }
    for (int a = 0; a < 3; a++) m[a] = r->Ti[a][0] * q[0] + r->Ti[a][1] * q[1] + r->Ti[a][2] * q[2] + r->Ti[a][3];
}
static int cmpd(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }

/* moving level-L box resampled (trilinear) onto the fixed grid box [lo, lo + n) (z, y, x); out float, -1 where outside */
static int resample_box(zarr *mv, int L, const xreg *r, const int64_t lo[3], const int n[3], float *out)
{
    const double s = (double)(1 << L);
    double mn[3] = {1e30, 1e30, 1e30}, mx[3] = {-1e30, -1e30, -1e30};
    for (int c = 0; c < 8; c++) {
        const double p[3] = {(double)lo[2] + (c & 1 ? n[2] - 1 : 0), (double)lo[1] + (c >> 1 & 1 ? n[1] - 1 : 0), (double)lo[0] + (c >> 2 ? n[0] - 1 : 0)};
        double m[3];
        xreg_map(r, p, m);
        for (int a = 0; a < 3; a++) {
            const double v = (m[a] + 0.5) / s - 0.5;
            if (v < mn[a]) mn[a] = v;
            if (v > mx[a]) mx[a] = v;
        }
    }
    int64_t rl[3], rn[3];   /* z, y, x */
    for (int a = 0; a < 3; a++) { rl[a] = (int64_t)floor(mn[2 - a]) - 2; rn[a] = (int64_t)ceil(mx[2 - a]) + 3 - rl[a]; }
    uint8_t *b = malloc((size_t)(rn[0] * rn[1] * rn[2]));
    if (zarr_read(mv, rl, rn, b)) { free(b); return -1; }
    for (int z = 0; z < n[0]; z++) for (int y = 0; y < n[1]; y++) for (int x = 0; x < n[2]; x++) {
        const double p[3] = {(double)(lo[2] + x), (double)(lo[1] + y), (double)(lo[0] + z)};
        double m[3];
        xreg_map(r, p, m);
        const double fx = (m[0] + 0.5) / s - 0.5 - (double)rl[2], fy = (m[1] + 0.5) / s - 0.5 - (double)rl[1], fz = (m[2] + 0.5) / s - 0.5 - (double)rl[0];
        const int x0 = (int)floor(fx), y0 = (int)floor(fy), z0 = (int)floor(fz);
        float v = -1;
        if (x0 >= 0 && y0 >= 0 && z0 >= 0 && x0 < rn[2] - 1 && y0 < rn[1] - 1 && z0 < rn[0] - 1) {
            const double gx = fx - x0, gy = fy - y0, gz = fz - z0;
            const uint8_t *q = b + ((size_t)z0 * (size_t)rn[1] + (size_t)y0) * (size_t)rn[2] + (size_t)x0;
            const size_t sy = (size_t)rn[2], sz = (size_t)(rn[1] * rn[2]);
            v = (float)((1 - gz) * ((1 - gy) * ((1 - gx) * q[0] + gx * q[1]) + gy * ((1 - gx) * q[sy] + gx * q[sy + 1])) +
                        gz * ((1 - gy) * ((1 - gx) * q[sz] + gx * q[sz + 1]) + gy * ((1 - gx) * q[sz + sy] + gx * q[sz + sy + 1])));
        }
        out[((size_t)z * (size_t)n[1] + (size_t)y) * (size_t)n[2] + (size_t)x] = v;
    }
    free(b);
    return 0;
}

static int cmd_regcheck(int argc, char **argv)
{
    const char *fx = nullptr, *mvp = nullptr, *reg = nullptr;
    int L = 2, N = 60, B = 24;
    unsigned seed = 1;
    double box[6] = {0, 0, 0, 0, 0, 0};
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--fixed")) fx = argv[i + 1];
        else if (!strcmp(argv[i], "--moving")) mvp = argv[i + 1];
        else if (!strcmp(argv[i], "--reg")) reg = argv[i + 1];
        else if (!strcmp(argv[i], "--level")) L = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--n")) N = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--side")) B = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--seed")) seed = (unsigned)atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--box")) sscanf(argv[i + 1], "%lf,%lf,%lf,%lf,%lf,%lf", box, box + 1, box + 2, box + 3, box + 4, box + 5);   /* x0,y0,z0,x1,y1,z1 fixed */
    }
    if (!fx || !mvp || !reg) { fprintf(stderr, "regcheck --fixed ARRAY --moving GROUP --reg DIR [--level 2] [--n 60] [--side 24] [--box x0,y0,z0,x1,y1,z1]\n"); return 1; }
    xreg r;
    if (xreg_load(&r, reg)) return 1;
    char p[4096];
    snprintf(p, sizeof p, "%s/%d", mvp, L);
    zarr *zf = zarr_open(fx, nullptr, 0), *zm = zarr_open(p, nullptr, 0);
    if (!zf || !zm) return 1;
    const double um = zarr_voxel_um(zf) > 0 ? zarr_voxel_um(zf) : 1;
    const int R = 3, S = 2 * R + 1, F = B + 2 * R, n3[3] = {B, B, B};
    uint8_t *fb = malloc((size_t)F * F * F);
    float *mb = malloc((size_t)B * B * B * 4);
    double *res = malloc((size_t)N * 8), *nc = malloc((size_t)N * 8), sum[3] = {0, 0, 0};
    int used = 0, tried = 0;
    srand(seed);
    while (used < N && tried < 40 * N) {
        tried++;
        int64_t c[3];   /* z, y, x */
        for (int a = 0; a < 3; a++) c[a] = (int64_t)(box[2 - a] + (box[5 - a] - box[2 - a]) * (rand() / (RAND_MAX + 1.0)));
        const int64_t flo[3] = {c[0] - F / 2, c[1] - F / 2, c[2] - F / 2}, fn[3] = {F, F, F}, lo[3] = {flo[0] + R, flo[1] + R, flo[2] + R};
        if (zarr_read(zf, flo, fn, fb)) continue;
        size_t zero = 0;
        double s1 = 0, s2 = 0;
        for (size_t i = 0; i < (size_t)F * F * F; i++) { zero += !fb[i]; s1 += fb[i]; s2 += (double)fb[i] * fb[i]; }
        const double nf = (double)F * F * F, sd = sqrt(s2 / nf - s1 * s1 / nf / nf);
        if ((double)zero > 0.02 * nf || sd < 12) continue;   /* masked or featureless */
        if (resample_box(zm, L, &r, lo, n3, mb)) continue;
        double best = -2, cc[7][7][7];
        int bz = 0, by = 0, bx = 0, bad = 0;
        for (size_t i = 0; i < (size_t)B * B * B; i++) bad += mb[i] < 0;
        if (bad) continue;
        for (int dz = -R; dz <= R; dz++) for (int dy = -R; dy <= R; dy++) for (int dx = -R; dx <= R; dx++) {
            double a1 = 0, b1 = 0, aa = 0, bb = 0, ab = 0;
            for (int z = 0; z < B; z++) for (int y = 0; y < B; y++) {
                const uint8_t *q = fb + ((size_t)(z + R + dz) * F + (size_t)(y + R + dy)) * F + (size_t)(R + dx);
                const float *m = mb + ((size_t)z * B + (size_t)y) * B;
                for (int x = 0; x < B; x++) { const double a = q[x], b = (double)m[x]; a1 += a; b1 += b; aa += a * a; bb += b * b; ab += a * b; }
            }
            const double n = (double)B * B * B, va = aa - a1 * a1 / n, vb = bb - b1 * b1 / n, v = va > 0 && vb > 0 ? (ab - a1 * b1 / n) / sqrt(va * vb) : -2;
            cc[dz + R][dy + R][dx + R] = v;
            if (v > best) { best = v; bz = dz; by = dy; bx = dx; }
        }
        if (abs(bz) == R || abs(by) == R || abs(bx) == R || best < 0.3) continue;
        double sh[3] = {bz, by, bx};
        {
            const double c0 = cc[bz + R][by + R][bx + R], zl = cc[bz + R - 1][by + R][bx + R], zh = cc[bz + R + 1][by + R][bx + R],
                         yl = cc[bz + R][by + R - 1][bx + R], yh = cc[bz + R][by + R + 1][bx + R], xl = cc[bz + R][by + R][bx + R - 1],
                         xh = cc[bz + R][by + R][bx + R + 1];
            if (zl - 2 * c0 + zh < 0) sh[0] += 0.5 * (zl - zh) / (zl - 2 * c0 + zh);
            if (yl - 2 * c0 + yh < 0) sh[1] += 0.5 * (yl - yh) / (yl - 2 * c0 + yh);
            if (xl - 2 * c0 + xh < 0) sh[2] += 0.5 * (xl - xh) / (xl - 2 * c0 + xh);
        }
        res[used] = sqrt(sh[0] * sh[0] + sh[1] * sh[1] + sh[2] * sh[2]);
        nc[used] = best;
        for (int a = 0; a < 3; a++) sum[a] += sh[a];
        used++;
        (void)S;
    }
    if (!used) { printf("regcheck: no usable box in %d tries\n", tried); return 1; }
    qsort(res, (size_t)used, 8, cmpd);
    qsort(nc, (size_t)used, 8, cmpd);
    printf("regcheck %s: %d boxes of %d^3 fixed voxels (%.0f um) at random centres (%d tried), moving level %d\n", reg, used, B, B * um, tried, L);
    printf("residual shift |d|: p50 %.3f vox (%.2f um), p90 %.3f vox (%.2f um), max %.3f vox; mean signed (z, y, x) %+.3f %+.3f %+.3f vox; NCC p50 %.3f\n",
           res[used / 2], res[used / 2] * um, res[used * 9 / 10], res[used * 9 / 10] * um, res[used - 1], sum[0] / used, sum[1] / used, sum[2] / used, nc[used / 2]);
    return 0;
}
ULTRA_CMD(regcheck, cmd_regcheck, "residual of a fine -> coarse scan registration record on random boxes: regcheck --fixed ARRAY --moving GROUP --reg DIR --box x0,y0,z0,x1,y1,z1 [--level 2] [--n 60]");


static void xreg_inv(const xreg *r, const double m[3], double p[3])
{
    double t[3];
    for (int a = 0; a < 3; a++) t[a] = r->T[a][0] * m[0] + r->T[a][1] * m[1] + r->T[a][2] * m[2] + r->T[a][3];
    for (int a = 0; a < 3; a++) p[a] = t[a];
    if (!r->D) return;
    xreg z = *r;   /* D(p) alone: map with identity T */
    for (int it = 0; it < 8; it++) {
        double q[3];
        memset(z.Ti, 0, sizeof z.Ti);
        z.Ti[0][0] = z.Ti[1][1] = z.Ti[2][2] = 1;
        xreg_map(&z, p, q);   /* q = p + D(p) */
        for (int a = 0; a < 3; a++) p[a] = t[a] - (q[a] - p[a]);
    }
}

/* ---- xfer: fine-scan probability volume -> target on an evaluation-recipe sample grid.
   For every sample voxel near the face (dep != 0): the mean fine probability over K^3 points spread through the voxel, each carried into
   the fine scan by the registration (nearest fine voxel), and the share of those points that have a prediction (coverage).
   Outputs in GROUP: soft (u8: 0 no target, 1..255 = mean probability (v-1)/254, written where coverage >= --cov) and ink (class sets as the
   loader reads them today: 255 where mean >= --hi, 0 where mean <= --lo, 128 otherwise and wherever there is no target). */
static int xfer_run(const char *fine, int L, const char *reg, const char *smp, const char *out, int K, double hi, double lo_t, double covmin, double cnt[4])
{
    xreg r;
    if (xreg_load(&r, reg)) return 1;
    json *at = zarr_attrs(smp);
    const json *bx = json_get(at, "box_level0");
    if (!bx) bx = json_get(at, "box");
    if (!bx || bx->n != 3) { fprintf(stderr, "xfer: %s: no box attribute\n", smp); return 1; }
    int64_t org[3];
    for (int a = 0; a < 3; a++) org[a] = (int64_t)json_num(json_at(json_at(bx, (size_t)a), 0), 0);
    json_free(at);
    char p[4096];
    snprintf(p, sizeof p, "%s/dep", smp);
    zarr *zd = zarr_open(p, nullptr, 0), *zf = zarr_open(fine, nullptr, 0);
    if (!zd || !zf) return 1;
    const int64_t *shp = zarr_shape(zd), *fsh = zarr_shape(zf);
    const int ch[3] = {128, 128, 128};
    zarr_group_create(out, 0, nullptr);
    snprintf(p, sizeof p, "%s/ink", out);
    zarr *zi = zarr_create(p, 0, shp, ch, 1, zarr_voxel_um(zd), nullptr);
    snprintf(p, sizeof p, "%s/soft", out);
    zarr *zs = zarr_create(p, 0, shp, ch, 1, zarr_voxel_um(zd), "{\"encoding\":\"0 no target, 1..255 mean fine-scan ink probability (v-1)/254 over the voxel\"}");
    if (!zi || !zs) return 1;
    const double s = (double)(1 << L);
    const int SB = 32;
    uint8_t *dep = malloc(128 * 128 * 128), *ink = malloc(128 * 128 * 128), *soft = malloc(128 * 128 * 128), *fb = nullptr;
    size_t fcap = 0;
    double hist[11] = {0};
    cnt[0] = cnt[1] = cnt[2] = cnt[3] = 0;   /* ink, papyrus, uncertain, no target (among dep != 0) */
    for (int64_t z0 = 0; z0 < shp[0]; z0 += 128) for (int64_t y0 = 0; y0 < shp[1]; y0 += 128) for (int64_t x0 = 0; x0 < shp[2]; x0 += 128) {
        const int64_t lo[3] = {z0, y0, x0}, n[3] = {z0 + 128 < shp[0] ? 128 : shp[0] - z0, y0 + 128 < shp[1] ? 128 : shp[1] - y0, x0 + 128 < shp[2] ? 128 : shp[2] - x0};
        const size_t nv = (size_t)(n[0] * n[1] * n[2]);
        if (zarr_read(zd, lo, n, dep)) return 1;
        memset(ink, 128, nv);
        memset(soft, 0, nv);
        for (int64_t bz = 0; bz < n[0]; bz += SB) for (int64_t by = 0; by < n[1]; by += SB) for (int64_t bxx = 0; bxx < n[2]; bxx += SB) {
            const int64_t e[3] = {bz + SB < n[0] ? bz + SB : n[0], by + SB < n[1] ? by + SB : n[1], bxx + SB < n[2] ? bxx + SB : n[2]};
            int any = 0;
            for (int64_t z = bz; z < e[0] && !any; z++) for (int64_t y = by; y < e[1] && !any; y++) for (int64_t x = bxx; x < e[2]; x++) if (dep[(z * n[1] + y) * n[2] + x]) { any = 1; break; }
            if (!any) continue;
            /* fine region of this block */
            double mn[3] = {1e30, 1e30, 1e30}, mx[3] = {-1e30, -1e30, -1e30};
            for (int c = 0; c < 8; c++) {
                const double q[3] = {(double)(org[2] + x0 + (c & 1 ? e[2] : bxx)) - 0.5, (double)(org[1] + y0 + (c >> 1 & 1 ? e[1] : by)) - 0.5, (double)(org[0] + z0 + (c >> 2 ? e[0] : bz)) - 0.5};
                double m[3];
                xreg_map(&r, q, m);
                for (int a = 0; a < 3; a++) { const double v = (m[a] + 0.5) / s - 0.5; if (v < mn[a]) mn[a] = v; if (v > mx[a]) mx[a] = v; }
            }
            int64_t rl[3], rn[3];
            int out_of = 0;
            for (int a = 0; a < 3; a++) {
                rl[a] = (int64_t)floor(mn[2 - a]) - 2; rn[a] = (int64_t)ceil(mx[2 - a]) + 3 - rl[a];
                if (rl[a] + rn[a] <= 0 || rl[a] >= fsh[a]) out_of = 1;
            }
            if (out_of) continue;
            const size_t need = (size_t)(rn[0] * rn[1] * rn[2]);
            if (need > fcap) { free(fb); fb = malloc(need); fcap = need; }
            if (zarr_read(zf, rl, rn, fb)) return 1;
            for (int64_t z = bz; z < e[0]; z++) for (int64_t y = by; y < e[1]; y++) for (int64_t x = bxx; x < e[2]; x++) {
                const size_t vi = (size_t)((z * n[1] + y) * n[2] + x);
                if (!dep[vi]) continue;
                double sum = 0;
                int got = 0;
                for (int k = 0; k < K * K * K; k++) {
                    const double q[3] = {(double)(org[2] + x0 + x) + ((k % K) + 0.5) / K - 0.5, (double)(org[1] + y0 + y) + ((k / K % K) + 0.5) / K - 0.5,
                                         (double)(org[0] + z0 + z) + ((k / (K * K)) + 0.5) / K - 0.5};
                    double m[3];
                    xreg_map(&r, q, m);
                    const int64_t fx = (int64_t)floor((m[0] + 0.5) / s) - rl[2], fy = (int64_t)floor((m[1] + 0.5) / s) - rl[1], fz = (int64_t)floor((m[2] + 0.5) / s) - rl[0];
                    if (fx < 0 || fy < 0 || fz < 0 || fx >= rn[2] || fy >= rn[1] || fz >= rn[0]) continue;
                    const int v = fb[(fz * rn[1] + fy) * rn[2] + fx];
                    if (v) { sum += (v - 1) / 254.0; got++; }
                }
                if (got < covmin * K * K * K) { cnt[3]++; continue; }
                const double f = sum / got;
                soft[vi] = (uint8_t)(1 + lrint(254 * f));
                hist[(int)(f * 10)]++;
                if (f >= hi) { ink[vi] = 255; cnt[0]++; }
                else if (f <= lo_t) { ink[vi] = 0; cnt[1]++; }
                else cnt[2]++;
            }
        }
        if (zarr_write(zi, lo, n, ink) || zarr_write(zs, lo, n, soft)) return 1;
    }
    zarr_close(zi);
    zarr_close(zs);
    zarr_close(zd);
    zarr_close(zf);
    free(dep); free(ink); free(soft); free(fb); free(r.D);
    printf("xfer: voxels near the face: {ink} %.0f, {papyrus} %.0f, uncertain (%.2f < mean < %.2f) %.0f, no target (coverage < %.2f) %.0f\n", cnt[0], cnt[1], lo_t, hi, cnt[2], covmin, cnt[3]);
    printf("xfer: mean fine probability per voxel, deciles 0-0.1 .. 0.9-1:");
    for (int i = 0; i < 11; i++) printf(" %.0f", hist[i]);
    printf("\n");
    return 0;
}
static int cmd_xfer(int argc, char **argv)
{
    const char *fine = nullptr, *reg = nullptr, *smp = nullptr, *out = nullptr;
    int L = 0, K = 3;
    double hi = 0.5, lo_t = 0.02, covmin = 0.9, cnt[4];
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--fine")) fine = argv[i + 1];
        else if (!strcmp(argv[i], "--reg")) reg = argv[i + 1];
        else if (!strcmp(argv[i], "--sample")) smp = argv[i + 1];
        else if (!strcmp(argv[i], "--out")) out = argv[i + 1];
        else if (!strcmp(argv[i], "--level")) L = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--k")) K = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--hi")) hi = atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--lo")) lo_t = atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--cov")) covmin = atof(argv[i + 1]);
    }
    if (!fine || !reg || !smp || !out) { fprintf(stderr, "xfer --fine ARRAY --level L --reg DIR --sample SAMPLE.zarr --out GROUP.zarr [--k 3] [--hi 0.5] [--lo 0.02] [--cov 0.9]\n"); return 1; }
    return xfer_run(fine, L, reg, smp, out, K, hi, lo_t, covmin, cnt);
}
ULTRA_CMD(xfer, cmd_xfer, "fine-scan ink probability volume through a registration record onto a sample grid (soft target and class-set ink): xfer --fine ARRAY --level L --reg DIR --sample SAMPLE.zarr --out GROUP.zarr");



#include <sys/stat.h>
#include <unistd.h>
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)
int test_xfer(void)
{
    char d[256], p[512];
    snprintf(d, sizeof d, "/tmp/ultra_test_xfer.%d", (int)getpid());
    mkdir(d, 0755);
    snprintf(p, sizeof p, "%s/reg", d);
    mkdir(p, 0755);
    /* fine voxel i covers the coarse voxel i / 4: coarse = (fine + 0.5) / 4 - 0.5 */
    snprintf(p, sizeof p, "%s/reg/transform.json", d);
    FILE *f = fopen(p, "w");
    CHECK(f);
    fprintf(f, "{\"transformation_matrix\":[[0.25,0,0,-0.375],[0,0.25,0,-0.375],[0,0,0.25,-0.375]]}\n");
    fclose(f);
    xreg r;
    snprintf(p, sizeof p, "%s/reg", d);
    CHECK(!xreg_load(&r, p) && !r.D);
    const double q[3] = {3, 5, 7};
    double m[3], back[3];
    xreg_map(&r, q, m);
    CHECK(fabs(m[0] - 13.5) < 1e-9 && fabs(m[1] - 21.5) < 1e-9 && fabs(m[2] - 29.5) < 1e-9);
    /* a field: map then inverse returns the point */
    float D[2 * 2 * 2 * 3];
    for (int i = 0; i < 24; i++) D[i] = (float)((i * 7 % 5) - 2) * 0.3f;
    xreg rf = r;
    rf.D = D; rf.n[0] = rf.n[1] = rf.n[2] = 2; rf.sp = 16; rf.org[0] = rf.org[1] = rf.org[2] = 0;
    xreg_map(&rf, q, m);
    xreg_inv(&rf, m, back);
    CHECK(fabs(back[0] - q[0]) < 1e-6 && fabs(back[1] - q[1]) < 1e-6 && fabs(back[2] - q[2]) < 1e-6);
    /* fine volume 64^3: ink (255) for z < 30, no ink (1) above; sample 16^3 with a face everywhere */
    const int64_t fs[3] = {64, 64, 64}, cs[3] = {16, 16, 16}, o[3] = {0, 0, 0};
    const int ch[3] = {64, 64, 64}, ch2[3] = {128, 128, 128};
    uint8_t *fv = malloc(64 * 64 * 64), *dp = malloc(16 * 16 * 16), *rd = malloc(16 * 16 * 16);
    for (int z = 0; z < 64; z++) memset(fv + (size_t)z * 64 * 64, z < 30 ? 255 : 1, 64 * 64);
    memset(dp, 136, 16 * 16 * 16);
    snprintf(p, sizeof p, "%s/fine.zarr", d);
    zarr *z = zarr_create(p, 0, fs, ch, 1, 2.16, nullptr);
    CHECK(z && !zarr_write(z, o, fs, fv));
    zarr_close(z);
    snprintf(p, sizeof p, "%s/s.zarr", d);
    CHECK(!zarr_group_create(p, 0, "{\"box_level0\":[[0,16],[0,16],[0,16]]}"));
    snprintf(p, sizeof p, "%s/s.zarr/dep", d);
    z = zarr_create(p, 0, cs, ch2, 1, 8.64, nullptr);
    CHECK(z && !zarr_write(z, o, cs, dp));
    zarr_close(z);
    char fine[512], reg[512], smp[512], out[512];
    snprintf(fine, sizeof fine, "%s/fine.zarr", d);
    snprintf(reg, sizeof reg, "%s/reg", d);
    snprintf(smp, sizeof smp, "%s/s.zarr", d);
    snprintf(out, sizeof out, "%s/out.zarr", d);
    double cnt[4];
    CHECK(!xfer_run(fine, 0, reg, smp, out, 4, 0.5, 0.02, 0.9, cnt));
    CHECK(cnt[0] == 8 * 256 && cnt[1] == 8 * 256 && cnt[2] == 0 && cnt[3] == 0);
    snprintf(p, sizeof p, "%s/out.zarr/soft", d);
    z = zarr_open(p, nullptr, 0);
    CHECK(z && !zarr_read(z, o, cs, rd));
    zarr_close(z);
    int bad = 0;
    for (int zz = 0; zz < 16; zz++) for (int i = 0; i < 256; i++) bad += rd[zz * 256 + i] != (zz < 7 ? 255 : zz == 7 ? 128 : 1);   /* voxel 7 holds fine z 28..31: half ink */
    CHECK(!bad);
    snprintf(p, sizeof p, "%s/out.zarr/ink", d);
    z = zarr_open(p, nullptr, 0);
    CHECK(z && !zarr_read(z, o, cs, rd));
    zarr_close(z);
    for (int zz = 0; zz < 16; zz++) for (int i = 0; i < 256; i++) bad += rd[zz * 256 + i] != (zz <= 7 ? 255 : 0);
    CHECK(!bad);
    free(fv); free(dp); free(rd);
    return 0;
}
ULTRA_TEST(xfer);

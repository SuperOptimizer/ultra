/* Fine scan -> evaluation-recipe scan transfer (docs/DATA.md 7).
   reg: ufsm reg record (transform.json: moving L0 xyz -> fixed L0 xyz affine T; field.json + field.f32: displacement D on the fixed grid);
   fixed point p maps to the moving point m = T^-1 (p + D(p)). */
#include "ultra.h"
#include "zarr.h"
#include "json.h"
#include "http.h"
#include "data.h"
#include "fp.h"
#include <ftw.h>
#include <limits.h>
#include <math.h>
#include <sys/stat.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "xreg.h"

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
int xreg_load(xreg *r, const char *dir)
{
    char p[4096];
    size_t len;
    snprintf(p, sizeof p, "%s/transform.json", dir);
    char *t = slurp(p, &len);
    if (!t) return -1;
    json *j = json_parse(t, len);
    free(t);
    const json *m = json_get(j, "transformation_matrix");
    if (!m || m->n < 3) { fprintf(stderr, "xreg: %s: no transformation_matrix\n", p); json_free(j); return -1; }
    /* every entry a finite number (a missing one is not 0: rev2-label 10, as register.c's xform_open checks) */
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 4; b++) {
            const json *v = json_at(json_at(m, (size_t)a), (size_t)b);
            r->T[a][b] = json_num(v, NAN);
            if (!v || v->type != J_NUM || !fp_isfinite(r->T[a][b])) {
                fprintf(stderr, "xreg: %s: transformation_matrix[%d][%d] missing or not a finite number\n", p, a, b);
                json_free(j);
                return -1;
            }
        }
    json_free(j);
    const double (*A)[4] = r->T;
    const double det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
                       A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
    double I[3][3] = {{A[1][1] * A[2][2] - A[1][2] * A[2][1], A[0][2] * A[2][1] - A[0][1] * A[2][2], A[0][1] * A[1][2] - A[0][2] * A[1][1]},
                      {A[1][2] * A[2][0] - A[1][0] * A[2][2], A[0][0] * A[2][2] - A[0][2] * A[2][0], A[0][2] * A[1][0] - A[0][0] * A[1][2]},
                      {A[1][0] * A[2][1] - A[1][1] * A[2][0], A[0][1] * A[2][0] - A[0][0] * A[2][1], A[0][0] * A[1][1] - A[0][1] * A[1][0]}};
    if (!fp_isfinite(det) || fabs(det) < 1e-12) { fprintf(stderr, "xreg: %s: singular transformation_matrix (det %g)\n", p, det); return -1; }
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
    for (int a = 0; a < 3; a++) { r->n[a] = (int)json_num(json_at(sh, (size_t)a), 0); r->org[a] = json_num(json_at(o, (size_t)a), NAN); }
    r->sp = json_num(json_get(j, "spacing"), 0);
    json_free(j);
    /* a field of at least 2 nodes an axis (xreg_map interpolates between two), a finite origin and a positive spacing */
    if (r->n[0] < 2 || r->n[1] < 2 || r->n[2] < 2 || !fp_isfinite(r->org[0]) || !fp_isfinite(r->org[1]) || !fp_isfinite(r->org[2]) || !(r->sp > 0)) {
        fprintf(stderr, "xreg: %s: field.json needs shape (3 counts >= 2), origin_xyz and spacing > 0\n", p);
        return -1;
    }
    snprintf(p, sizeof p, "%s/field.f32", dir);
    const size_t cnt = (size_t)r->n[0] * (size_t)r->n[1] * (size_t)r->n[2] * 3;
    FILE *f = fopen(p, "rb");
    r->D = malloc(cnt * 4);
    if (!f || fread(r->D, 4, cnt, f) != cnt) { fprintf(stderr, "xreg: %s: short\n", p); if (f) fclose(f); free(r->D); r->D = nullptr; return -1; }
    fclose(f);
    for (size_t i = 0; i < cnt; i++)
        if (!fp_isfinite(r->D[i])) { fprintf(stderr, "xreg: %s: a non-finite displacement\n", p); free(r->D); r->D = nullptr; return -1; }
    return 0;
}
/* fixed L0 (x, y, z) -> moving L0 (x, y, z) */
void xreg_map(const xreg *r, const double p[3], double m[3])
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


void xreg_inv(const xreg *r, const double m[3], double p[3])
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
   loader reads them today: 255 where mean >= --hi, 0 where mean <= --lo, 128 otherwise and wherever there is no target).
   GROUP is a sample the loader opens as it stands (docs/DATA.md 7): it gets the sample's attributes (source and box, which the reserved-region
   guard reads; the target parameters and scan levels) with the origin of the probabilities added (soft_fine, soft_level, soft_reg), and ct
   and dep as links to the sample's arrays. The sample may be at any level L (its "level" attribute, 0 when absent): its voxel x covers
   level-0 [(lo + x) 2^L, (lo + x + 1) 2^L) - 0.5 with lo 2^L the box's level-0 start, and the K^3 points spread through that.
   Provenance and completion: the attributes start with "teacher": {"saw_reserved": N} (--saw-reserved, OR-ed with the sample's and the fine
   volume's own records; first, so json_get reads it before any the sample's attributes carry) and are written last, ending the arrays'
   writing, with "complete": true. An earlier run's attributes are removed first, so a run cut short leaves a group the loader refuses (no
   attributes) instead of one whose unwritten ink chunks read 0 = no ink. */
static void jesc(char *o, size_t n, const char *v)   /* v as the inside of a JSON string */
{
    size_t k = 0;
    for (; *v && k + 3 < n; v++) {
        if ((unsigned char)*v < 0x20) continue;
        if (*v == '"' || *v == '\\') o[k++] = '\\';
        o[k++] = *v;
    }
    o[k] = 0;
}
/* a parsed JSON value back to text (strings through jesc), appended at *k of a (*cap grown) */
static void jemit(const json *j, char **a, size_t *k, size_t *cap)
{
    const size_t need = j && j->type == J_STR ? 2 * strlen(j->str) + 8 : 64;
    if (*k + need >= *cap) *cap = 2 * (*cap + need), *a = realloc(*a, *cap);
    if (!j || j->type == J_NULL) *k += (size_t)sprintf(*a + *k, "null");
    else if (j->type == J_BOOL) *k += (size_t)sprintf(*a + *k, j->num != 0 ? "true" : "false");
    else if (j->type == J_NUM) *k += (size_t)sprintf(*a + *k, "%.17g", j->num);
    else if (j->type == J_STR) {
        (*a)[(*k)++] = '"';
        jesc(*a + *k, *cap - *k, j->str);
        *k += strlen(*a + *k);
        (*a)[(*k)++] = '"', (*a)[*k] = 0;
    } else {
        const int obj = j->type == J_OBJ;
        (*a)[(*k)++] = obj ? '{' : '[';
        for (size_t i = 0; i < j->n; i++) {
            if (i) (*a)[(*k)++] = ',';
            if (obj) {
                const json ks = {.type = J_STR, .str = j->keys[i]};
                jemit(&ks, a, k, cap);
                (*a)[(*k)++] = ':';
            }
            jemit(j->items[i], a, k, cap);
            if (*k + 8 >= *cap) *cap *= 2, *a = realloc(*a, *cap);
        }
        (*a)[(*k)++] = obj ? '}' : ']', (*a)[*k] = 0;
    }
}
/* the output group's attributes: our teacher record and the completion mark first, then the sample's attributes (its own "teacher" kept as
   "sample_teacher"; its "saw_reserved", "complete" and soft_* keys, which ours replace, left out: the parser refuses duplicate keys), then
   the origin of the probabilities */
static char *xfer_attrs(const char *smp, const char *fine, int L, const char *reg, int saw)
{
    char ef[4096], er[4096];
    jesc(ef, sizeof ef, fine), jesc(er, sizeof er, reg);
    json *sa = zarr_attrs(smp);
    size_t cap = 2 * strlen(ef) + strlen(er) + 4096, k = 0;
    char *a = malloc(cap);
    k = (size_t)sprintf(a, "{\"teacher\":{\"saw_reserved\":%d,\"soft_fine\":\"%s\"},\"complete\":true", saw, ef);
    static const char *drop[] = {"saw_reserved", "complete", "soft_fine", "soft_level", "soft_reg"};
    for (size_t i = 0; sa && sa->type == J_OBJ && i < sa->n; i++) {
        int skip = 0;
        for (int d = 0; d < 5; d++) skip |= !strcmp(sa->keys[i], drop[d]);
        if (skip) continue;
        const json ks = {.type = J_STR, .str = !strcmp(sa->keys[i], "teacher") ? "sample_teacher" : sa->keys[i]};
        if (k + 8 >= cap) cap *= 2, a = realloc(a, cap);
        a[k++] = ',';
        jemit(&ks, &a, &k, &cap);
        a[k++] = ':';
        jemit(sa->items[i], &a, &k, &cap);
    }
    json_free(sa);
    if (k + strlen(ef) + strlen(er) + 128 >= cap) cap = k + strlen(ef) + strlen(er) + 128, a = realloc(a, cap);
    sprintf(a + k, ",\"soft_fine\":\"%s\",\"soft_level\":%d,\"soft_reg\":\"%s\"}", ef, L, er);
    return a;
}
static int xfer_run(const char *fine, int L, const char *reg, const char *smp, const char *out, int K, double hi, double lo_t, double covmin, double cnt[4], int saw)
{
    xreg r;
    if (xreg_load(&r, reg)) return 1;
    json *at = zarr_attrs(smp);
    const json *b0 = json_get(at, "box_level0"), *bx = b0 ? b0 : json_get(at, "box");
    const int Ls = (int)json_num(json_get(at, "level"), 0);   /* the sample's level */
    if (!bx || bx->n != 3) { fprintf(stderr, "xfer: %s: no box attribute\n", smp); return 1; }
    if (Ls < 0 || Ls > 8) { fprintf(stderr, "xfer: %s: level %d\n", smp, Ls); return 1; }
    int64_t org[3];   /* the box's level-0 start: box_level0, or box (level-L voxels) x 2^L */
    for (int a = 0; a < 3; a++) org[a] = (int64_t)json_num(json_at(json_at(bx, (size_t)a), 0), 0) * (b0 ? 1 : (int64_t)1 << Ls);
    const double sl = (double)(1 << Ls);   /* level-0 voxels per sample voxel */
    {
        const int ssaw = pair_attrs_saw(at);
        json *fa = zarr_attrs(fine);
        const int fsaw = pair_attrs_saw(fa);
        json_free(fa);
        if ((ssaw || fsaw) && !saw) printf("xfer: %s records saw_reserved: the output carries saw_reserved 1\n", ssaw ? smp : fine);
        saw |= ssaw || fsaw;
    }
    json_free(at);
    char p[4096];
    snprintf(p, sizeof p, "%s/dep", smp);
    zarr *zd = zarr_open(p, nullptr, 0), *zf = zarr_open(fine, nullptr, 0);
    if (!zd || !zf) return 1;
    const int64_t *shp = zarr_shape(zd), *fsh = zarr_shape(zf);
    const int ch[3] = {128, 128, 128};
    snprintf(p, sizeof p, "%s/.zattrs", out);
    unlink(p);   /* an earlier run's: written again last */
    if (zarr_group_create(out, 0, "{}")) return 1;
    for (int k = 0; k < 2; k++) {   /* ct and dep are the sample's: linked where they exist and the group has none yet */
        char src[4200], rp[PATH_MAX], dst[4200];
        struct stat st;
        snprintf(src, sizeof src, "%s/%s", smp, k ? "dep" : "ct");
        snprintf(dst, sizeof dst, "%s/%s", out, k ? "dep" : "ct");
        if (realpath(src, rp) && lstat(dst, &st) && symlink(rp, dst)) fprintf(stderr, "xfer: cannot link %s to %s (link or copy it before training on %s)\n", dst, rp, out);
    }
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
                const double q[3] = {(double)org[2] + (double)(x0 + (c & 1 ? e[2] : bxx)) * sl - 0.5, (double)org[1] + (double)(y0 + (c >> 1 & 1 ? e[1] : by)) * sl - 0.5,
                                     (double)org[0] + (double)(z0 + (c >> 2 ? e[0] : bz)) * sl - 0.5};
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
                    const double q[3] = {(double)org[2] + ((double)(x0 + x) + ((k % K) + 0.5) / K) * sl - 0.5, (double)org[1] + ((double)(y0 + y) + ((k / K % K) + 0.5) / K) * sl - 0.5,
                                         (double)org[0] + ((double)(z0 + z) + ((k / (K * K)) + 0.5) / K) * sl - 0.5};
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
    char *attrs = xfer_attrs(smp, fine, L, reg, saw);   /* last: the group is a sample only now */
    const int abad = zarr_group_create(out, 0, attrs);
    free(attrs);
    if (abad) return 1;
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
    int saw = -1;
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
        else if (!strcmp(argv[i], "--saw-reserved")) saw = !strcmp(argv[i + 1], "1") ? 1 : !strcmp(argv[i + 1], "0") ? 0 : -1;
    }
    if (!fine || !reg || !smp || !out || saw < 0) {
        fprintf(stderr, "xfer --fine ARRAY --level L --reg DIR --sample SAMPLE.zarr --out GROUP.zarr --saw-reserved 0|1 [--k 3] [--hi 0.5] [--lo 0.02] [--cov 0.9]\n"
                        "  --saw-reserved: whether the model behind the fine volume was trained or run with reserved regions allowed (OR-ed with the inputs' records)\n");
        return 1;
    }
    return xfer_run(fine, L, reg, smp, out, K, hi, lo_t, covmin, cnt, saw);
}
ULTRA_CMD(xfer, cmd_xfer, "fine-scan ink probability volume through a registration record onto a sample grid (soft target and class-set ink): xfer --fine ARRAY --level L --reg DIR --sample SAMPLE.zarr --out GROUP.zarr --saw-reserved 0|1");



#define CHECK(c) do { if (!(c)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)
static int xrm_cb(const char *p, const struct stat *, int, struct FTW *) { return unlink(p) && rmdir(p); }   /* the test's directory, files then directories */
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
    {   /* a matrix with an entry missing, or a singular one, is refused (it used to read the missing entry as 0) */
        xreg rb = {};
        char pb[512];
        const char *bad[2] = {"{\"transformation_matrix\":[[0.25,0,0,-0.375],[0,0.25,0],[0,0,0.25,-0.375]]}\n",
                              "{\"transformation_matrix\":[[0.25,0,0,-0.375],[0.25,0,0,-0.375],[0,0,0.25,-0.375]]}\n"};
        snprintf(pb, sizeof pb, "%s/regbad", d);
        mkdir(pb, 0755);
        for (int k = 0; k < 2; k++) {
            snprintf(pb, sizeof pb, "%s/regbad/transform.json", d);
            FILE *fb = fopen(pb, "w");
            CHECK(fb);
            fputs(bad[k], fb);
            fclose(fb);
            snprintf(pb, sizeof pb, "%s/regbad", d);
            CHECK(xreg_load(&rb, pb) != 0);
        }
    }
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
    CHECK(!xfer_run(fine, 0, reg, smp, out, 4, 0.5, 0.02, 0.9, cnt, 0));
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
    /* the output group is a sample: the sample's attributes with the origin of the probabilities, and its dep through a link */
    json *oa = zarr_attrs(out);
    const json *ob = json_get(oa, "box_level0");
    CHECK(oa && ob && ob->n == 3 && json_num(json_at(json_at(ob, 0), 1), 0) == 16 && !strcmp(json_str(json_get(oa, "soft_fine"), ""), fine) &&
          json_num(json_get(oa, "soft_level"), -1) == 0 && !strcmp(json_str(json_get(oa, "soft_reg"), ""), reg) &&
          json_num(json_path(oa, "teacher.saw_reserved"), -1) == 0 && json_num(json_get(oa, "complete"), 0) == 1);
    json_free(oa);
    /* provenance: a sample that records saw_reserved passes it on whatever --saw-reserved says (the output's teacher comes first) */
    {
        char s2[512], o2[512];
        snprintf(s2, sizeof s2, "%s/s2.zarr", d);
        CHECK(!zarr_group_create(s2, 0, "{\"box_level0\":[[0,16],[0,16],[0,16]],\"teacher\":{\"saw_reserved\":true}}"));
        snprintf(p, sizeof p, "%s/s2.zarr/dep", d);
        z = zarr_create(p, 0, cs, ch2, 1, 8.64, nullptr);
        CHECK(z && !zarr_write(z, o, cs, dp));
        zarr_close(z);
        snprintf(o2, sizeof o2, "%s/o2.zarr", d);
        CHECK(!xfer_run(fine, 0, reg, s2, o2, 4, 0.5, 0.02, 0.9, cnt, 0));
        json *a2 = zarr_attrs(o2);
        CHECK(a2 && pair_attrs_saw(a2) && json_num(json_path(a2, "teacher.saw_reserved"), 0) == 1);
        json_free(a2);
        /* a run whose inputs do not open stops before it touches the group (its attributes stay) */
        snprintf(p, sizeof p, "%s/nofine.zarr", d);
        CHECK(xfer_run(p, 0, reg, s2, o2, 4, 0.5, 0.02, 0.9, cnt, 0));
        snprintf(p, sizeof p, "%s/o2.zarr/.zattrs", d);
        struct stat as;
        CHECK(!stat(p, &as) && "a failed open must not touch an existing group");
    }
    /* a level-1 sample (8^3 voxels, box_level0 0..16): voxel z covers level-0 2z - 0.5 .. 2z + 1.5, fine (x4) 8z .. 8z + 7; the K = 4 points
       per axis land on fine 8z + 1, 3, 5, 7, so voxel 3 (fine 24..31, ink below 30) has 3 of 4 ink: mean 0.75 */
    {
        char s3[512], o3[512];
        const int64_t c8[3] = {8, 8, 8};
        snprintf(s3, sizeof s3, "%s/s3.zarr", d);
        CHECK(!zarr_group_create(s3, 0, "{\"box_level0\":[[0,16],[0,16],[0,16]],\"level\":1}"));
        snprintf(p, sizeof p, "%s/s3.zarr/dep", d);
        z = zarr_create(p, 0, c8, ch2, 1, 17.28, nullptr);
        CHECK(z && !zarr_write(z, o, c8, dp));
        zarr_close(z);
        snprintf(o3, sizeof o3, "%s/o3.zarr", d);
        CHECK(!xfer_run(fine, 0, reg, s3, o3, 4, 0.5, 0.02, 0.9, cnt, 0));
        snprintf(p, sizeof p, "%s/o3.zarr/soft", d);
        z = zarr_open(p, nullptr, 0);
        CHECK(z && !zarr_read(z, o, c8, rd));
        zarr_close(z);
        const int q3 = (int)(1 + lrint(254 * 0.75));
        int b3 = 0;
        for (int zz = 0; zz < 8; zz++) for (int i = 0; i < 64; i++) b3 += rd[zz * 64 + i] != (zz < 3 ? 255 : zz == 3 ? q3 : 1);
        printf("  xfer: a level-1 sample: soft by z %d %d %d %d %d (want 255 255 255 %d 1), %d voxels off\n", rd[0], rd[64], rd[128], rd[192], rd[256], q3, b3);
        CHECK(!b3);
    }
    struct stat ls;
    snprintf(p, sizeof p, "%s/out.zarr/dep", d);
    CHECK(!lstat(p, &ls) && S_ISLNK(ls.st_mode));
    z = zarr_open(p, nullptr, 0);
    CHECK(z && !zarr_read(z, o, cs, rd) && rd[0] == 136 && rd[16 * 16 * 16 - 1] == 136);
    zarr_close(z);
    snprintf(p, sizeof p, "%s/out.zarr/ct", d);
    CHECK(lstat(p, &ls));   /* this sample has no ct: nothing to link */
    /* end to end: probabilities carried onto the loader's planted sample (identity registration, a fine volume on its grid with every
       value and columns without a prediction) give a group that data_open trains on as it stands: its ink mass is the sum of the
       probabilities on the band voxels, and the hard labels of the sample are not consulted where there is a target */
    {
        enum { Z = 64, Y = 64, X = 448 };
        const int64_t ss[3] = {Z, Y, X};
        const int sc[3] = {64, 64, 64};
        const size_t SV = (size_t)Z * Y * X;
        uint8_t *pv = malloc(SV), *sf = malloc(SV), *dpv = malloc(SV), *ctv = malloc(SV);
        for (size_t v = 0; v < SV; v++) { const int x = (int)(v % X), y = (int)(v / X % Y); pv[v] = x % 32 == 31 ? 0 : (uint8_t)(1 + (x * 3 + y) % 255); }
        snprintf(fine, sizeof fine, "%s/prob.zarr", d);
        z = zarr_create(fine, 0, ss, sc, 1, 8.64, nullptr);
        CHECK(z && !zarr_write(z, o, ss, pv));
        zarr_close(z);
        snprintf(reg, sizeof reg, "%s/reg1", d);
        mkdir(reg, 0755);
        snprintf(p, sizeof p, "%s/reg1/transform.json", d);
        f = fopen(p, "w");
        CHECK(f);
        fprintf(f, "{\"transformation_matrix\":[[1,0,0,0],[0,1,0,0],[0,0,1,0]]}\n");
        fclose(f);
        snprintf(smp, sizeof smp, "%s/syn.zarr", d);
        snprintf(out, sizeof out, "%s/syn-soft.zarr", d);
        CHECK(!data_synth(smp, "PHerc0343P/volumes/20250521134555-8.640um", 0) && !xfer_run(fine, 0, reg, smp, out, 2, 0.5, 0.02, 0.9, cnt, 0));
        const char *nm[3] = {"soft", "dep", "ct"};
        uint8_t *arr[3] = {sf, dpv, ctv};
        for (int k = 0; k < 3; k++) {
            snprintf(p, sizeof p, "%s/%s", out, nm[k]);
            z = zarr_open(p, nullptr, 0);
            CHECK(z && !zarr_read(z, o, ss, arr[k]));
            zarr_close(z);
        }
        double mass = 0, nt = 0;
        for (size_t v = 0; v < SV; v++) {
            CHECK(sf[v] == (dpv[v] ? pv[v] : 0));   /* identity: the probability itself wherever a face is near */
            const int q = dpv[v] - 128;
            if (ctv[v] && dpv[v] && q >= 2 && q <= 13 && sf[v]) mass += (sf[v] - 1) / 254.0, nt++;   /* the band [1, 3]: depths 0.5 .. 3.25 voxels */
        }
        char t[1200];
        snprintf(t, sizeof t, "sample %s train\nseed 5\n", out);
        cfg *c = cfg_parse(t);
        data *dt = c ? data_open(c, (int[3]){32, 32, 64}) : nullptr;
        CHECK(dt);
        const double *kc = data_kind_count(dt);
        printf("  xfer -> loader: %.0f band voxels with a target, ink mass %.1f (the loader's: ink %.1f, papyrus %.1f)\n", nt, mass, kc[T_INK], kc[T_PAP]);
        CHECK(nt > 10000 && fabs(kc[T_INK] - mass) < 1e-6 * mass && fabs(kc[T_INK] + kc[T_PAP] - nt) < 1e-6 * nt);
        char *man = data_manifest(dt);
        CHECK(strstr(man, "\nsoft\tsyn-soft.zarr\t") && strstr(man, "/prob.zarr\n"));
        free(man);
        win w = {};
        data_window(dt, 0, &w);
        CHECK(w.set && w.wt);
        win_free(&w);
        data_close(dt);
        cfg_free(c);
        free(pv); free(sf); free(dpv); free(ctv);
    }
    nftw(d, xrm_cb, 16, FTW_DEPTH | FTW_PHYS);
    free(fv); free(dp); free(rd);
    return 0;
}
ULTRA_TEST(xfer);


/* ---- fauc: where in depth a scan tells ink from no ink (docs/DATA.md 7, "Depth of the ink signal").
   A label and a mask live on a mesh canvas (tifxyz, node spacing 1 / scale canvas px); the mesh points are voxels of scan M. On columns every
   `stride` canvas px the mesh normal is walked from -80 to +160 um in the face volume (scan M itself, or --ct when no face volume is given)
   and the face is the steepest rise over +-15 um (at least 8 grey levels: a u8 scan's papyrus stands 50-80 above its air). The --ct volume is
   then read at depths d0..d1 about that face, through the chain of registration records when it is another scan (f: a record's fixed ->
   moving map, i: its inverse). Per depth: AUC of the single voxel value, ink against no ink; the same with the label shifted `shift` canvas px
   in the four canvas directions (what the region's brightness alone gives); both per third of the rows that hold ink.
   Side check per tile of columns: the normal's sign (far end brighter than near end) must agree with the face-wide one, found on every 7th
   tile first; and with --air, the level 20..40 um outside the face must lie nearer the air than the level 5..25 um inside does. A tile that
   fails is left out and counted: on a thin sheet the steepest rise can be the back face or the next sheet. */
#include "tiff.h"
enum { FA_NS = 256, FA_ND = 64, FA_NL = 3 };
typedef struct {
    const char *ct, *face_ct;        /* face_ct nullptr: the face is found in ct */
    double org[3];                   /* z, y, x of ct's voxel 0 in its scan */
    const xreg *rg; const int *inv; int nrg;   /* mesh scan -> ct scan */
    const float *g[3]; int gw, gh;   /* mesh x, y, z (<= 0: no node) */
    double mesh_um, canvas_um, scale;
    const uint8_t *lb[FA_NL], *mk[FA_NL]; int nl, w, h;   /* > 127 ink; mask != 0 labelled */
    int win[4], stride, tile, every, shift, normal;   /* win r0, c0, nr, nc (nr 0: all); normal 0 found, 1 as given, -1 reversed */
    double step, d0, d1, air;        /* step 0: the coarser voxel; air 0: no level check */
} fauc_in;
typedef struct {
    int nd, flip, stride, rlo, rhi, tiles, t_side, t_air, t_out;
    double step, ct_um;
    uint64_t cols, noface, zeroed, offn;
    double face_um, off_mean, off_med, air_p[3], pap_p[3];   /* face from the mesh; ct's own rise about depth 0; tile levels p5, p50, p95 */
    double level[FA_ND];
    double face_ink[FA_NL], face_ink_ctl[FA_NL];   /* mean face position under ink minus under no ink, um into the papyrus; with the shifted label */
    double auc[FA_NL][4][FA_ND], ctl[FA_NL][4][FA_ND], n_ink[FA_NL][4][FA_ND], n_no[FA_NL][4][FA_ND];   /* [.][0..2] thirds, [.][3] all */
} fauc_out;
typedef struct { zarr *z; double org[3]; uint8_t *v; int64_t lo[3], n[3]; size_t cap; } fa_vol;
static int fa_read(fa_vol *V, const double mn[3], const double mx[3])   /* mn, mx: x, y, z scan voxels; 1 = nothing inside, -1 = error */
{
    const int64_t *sh = zarr_shape(V->z);
    for (int a = 0; a < 3; a++) {
        int64_t lo = (int64_t)floor(mn[2 - a] - V->org[a]) - 1, hi = (int64_t)ceil(mx[2 - a] - V->org[a]) + 2;
        if (lo < 0) lo = 0;
        if (hi > sh[a]) hi = sh[a];
        if (hi - lo < 2) return 1;
        V->lo[a] = lo; V->n[a] = hi - lo;
    }
    const double nv = (double)V->n[0] * (double)V->n[1] * (double)V->n[2];
    if (nv > 3e9) { fprintf(stderr, "fauc: a tile's box of %ld x %ld x %ld voxels is too large: smaller --tile\n", (long)V->n[0], (long)V->n[1], (long)V->n[2]); return -1; }
    if ((size_t)nv > V->cap) { free(V->v); V->cap = (size_t)nv + (size_t)nv / 4; V->v = malloc(V->cap); if (!V->v) return -1; }
    return zarr_read(V->z, V->lo, V->n, V->v) ? -1 : 0;
}
static inline float fa_tri(const fa_vol *V, double x, double y, double z)   /* -1 outside the box read */
{
    x -= V->org[2] + (double)V->lo[2]; y -= V->org[1] + (double)V->lo[1]; z -= V->org[0] + (double)V->lo[0];
    const int x0 = (int)floor(x), y0 = (int)floor(y), z0 = (int)floor(z);
    if (x0 < 0 || y0 < 0 || z0 < 0 || x0 >= V->n[2] - 1 || y0 >= V->n[1] - 1 || z0 >= V->n[0] - 1) return -1;
    const double gx = x - x0, gy = y - y0, gz = z - z0;
    const size_t sy = (size_t)V->n[2], sz = (size_t)(V->n[1] * V->n[2]);
    const uint8_t *q = V->v + (size_t)z0 * sz + (size_t)y0 * sy + (size_t)x0;
    return (float)((1 - gz) * ((1 - gy) * ((1 - gx) * q[0] + gx * q[1]) + gy * ((1 - gx) * q[sy] + gx * q[sy + 1])) +
                   gz * ((1 - gy) * ((1 - gx) * q[sz] + gx * q[sz + 1]) + gy * ((1 - gx) * q[sz + sy] + gx * q[sz + sy + 1])));
}
static int cmpf(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return x < y ? -1 : x > y; }
static int fauc_run(const fauc_in *in, fauc_out *o)
{
    memset(o, 0, sizeof *o);
    const int nl = in->nl, w = in->w, h = in->h, gw = in->gw, gh = in->gh, two = in->face_ct != nullptr;
    int rc = 1;
    fa_vol C = {0}, F = {0};
    C.z = zarr_open(in->ct, nullptr, 0);
    if (!C.z) return 1;
    memcpy(C.org, in->org, sizeof C.org);
    if (two && !(F.z = zarr_open(in->face_ct, nullptr, 0))) { zarr_close(C.z); return 1; }
    const double cum = zarr_voxel_um(C.z), fum = two ? zarr_voxel_um(F.z) : cum, mum = in->mesh_um, canum = in->canvas_um > 0 ? in->canvas_um : mum;
    if (cum <= 0 || fum <= 0 || mum <= 0 || nl < 1 || nl > FA_NL) { fprintf(stderr, "fauc: a volume or the mesh without a voxel size, or no label\n"); zarr_close(C.z); if (two) zarr_close(F.z); return 1; }
    const double step = in->step > 0 ? in->step : cum < fum ? fum : cum, d0 = in->d0, d1 = in->d1;
    const int stride = in->stride > 0 ? in->stride : (int)(cum / canum + 0.5) < 1 ? 1 : (int)(cum / canum + 0.5);
    const int tile = in->tile > 0 ? in->tile : 512, every = in->every > 1 ? in->every : 1;
    int win[4] = {in->win[0], in->win[1], in->win[2], in->win[3]};
    if (!win[2]) { win[0] = win[1] = 0; win[2] = h; win[3] = w; }
    const int ns = (int)(240 / fum) + 1 < FA_NS ? (int)(240 / fum) + 1 : FA_NS;   /* the walk: 80 um outside the mesh to 160 um inside */
    const int half = (int)(15 / fum) < 1 ? 1 : (int)(15 / fum), pre = (int)ceil(-d0 / fum) + 1, post = (int)ceil(d1 / fum) + 1;
    const int nd = (int)((d1 - d0) / step + 1e-6) + 1 < FA_ND ? (int)((d1 - d0) / step + 1e-6) + 1 : FA_ND;
    const int hb = (int)(15 / step) < 1 ? 1 : (int)(15 / step);
    const int a0 = (int)(40 / fum), a1 = (int)(20 / fum), p0 = (int)(5 / fum) + 1, p1 = (int)(25 / fum) + 1;
    int rlo = h, rhi = -1;   /* the rows that hold ink, for the thirds */
    for (int r = win[0]; r < win[0] + win[2] && r < h; r += stride) {
        int any = 0;
        for (int c = win[1]; c < win[1] + win[3] && c < w && !any; c += stride)
            for (int l = 0; l < nl; l++) any |= in->mk[l][(size_t)r * (size_t)w + (size_t)c] && in->lb[l][(size_t)r * (size_t)w + (size_t)c] > 127;
        if (any) { if (r < rlo) rlo = r; rhi = r; }
    }
    const int tcap = tile / stride + 1, ntr = (win[2] + tile - 1) / tile, ntc = (win[3] + tile - 1) / tile;
    double (*P)[12] = malloc((size_t)tcap * (size_t)tcap * sizeof *P);   /* per column: both ends of the walk in the mesh scan, then in ct's scan (x, y, z) */
    int (*RC)[2] = malloc((size_t)tcap * (size_t)tcap * sizeof *RC), *best = malloc((size_t)tcap * (size_t)tcap * sizeof *best);
    float *prof = malloc((size_t)tcap * (size_t)tcap * FA_NS * sizeof *prof), *airv = malloc((size_t)ntr * (size_t)ntc * sizeof *airv), *papv = malloc((size_t)ntr * (size_t)ntc * sizeof *papv);
    uint64_t (*hh)[5][3][FA_ND][2][256] = calloc(FA_NL, sizeof *hh), offh[FA_ND] = {0};   /* label, true / 4 shifts, third, depth, class, grey */
    double lev[FA_ND][2] = {{0}}, offsum = 0, facesum = 0, fpos[FA_NL][5][2][2] = {{{{0}}}};
    int ndone = 0, flip = in->normal < 0;
    if (!P || !RC || !best || !prof || !airv || !papv || !hh) goto done;
    if (rhi < 0) { fprintf(stderr, "fauc: no ink px in the window\n"); goto done; }
    for (int pass = in->normal ? 1 : 0; pass < 2; pass++) {   /* 0: the normal's sign; 1: the table */
        double sgnall = 0;
        int seen = 0;
        const double tend = pass && flip ? 80 : 160, t0 = tend - (ns - 1) * fum;   /* um along the mesh normal as given */
        for (int ti = 0; ti < ntr; ti++) for (int tj = 0; tj < ntc; tj++) {
            if ((ti + tj * 3) % every) continue;
            size_t nc = 0;
            double mn[2][3] = {{1e30, 1e30, 1e30}, {1e30, 1e30, 1e30}}, mx[2][3] = {{-1e30, -1e30, -1e30}, {-1e30, -1e30, -1e30}};
            for (int r = win[0] + ti * tile; r < win[0] + (ti + 1) * tile && r < win[0] + win[2] && r < h; r += stride)
                for (int c = win[1] + tj * tile; c < win[1] + (tj + 1) * tile && c < win[1] + win[3] && c < w; c += stride) {
                    int any = 0;
                    for (int l = 0; l < nl; l++) any |= in->mk[l][(size_t)r * (size_t)w + (size_t)c];
                    if (!any) continue;
                    const double gx = c * in->scale, gy = r * in->scale;
                    const int x0 = (int)gx, y0 = (int)gy;
                    if (x0 >= gw - 1 || y0 >= gh - 1) continue;
                    const double fx = gx - x0, fy = gy - y0;
                    double Q[3], du[3], dv[3];
                    int bad = 0;
                    for (int k = 0; k < 3; k++) {
                        const float *q = in->g[k] + (size_t)y0 * (size_t)gw + (size_t)x0;
                        if (q[0] <= 0 || q[1] <= 0 || q[gw] <= 0 || q[gw + 1] <= 0) { bad = 1; break; }
                        Q[k] = (1 - fy) * ((1 - fx) * q[0] + fx * q[1]) + fy * ((1 - fx) * q[gw] + fx * q[gw + 1]);
                        du[k] = (1 - fy) * (q[1] - q[0]) + fy * (q[gw + 1] - q[gw]);
                        dv[k] = (1 - fx) * (q[gw] - q[0]) + fx * (q[gw + 1] - q[1]);
                    }
                    if (bad) continue;
                    const double n[3] = {du[1] * dv[2] - du[2] * dv[1], du[2] * dv[0] - du[0] * dv[2], du[0] * dv[1] - du[1] * dv[0]};
                    const double nlen = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
                    if (nlen < 1e-9) continue;
                    double *e = P[nc], e0[3], e1[3];
                    for (int k = 0; k < 3; k++) { e0[k] = e[k] = Q[k] + n[k] / nlen * (t0 / mum); e1[k] = e[3 + k] = Q[k] + n[k] / nlen * (tend / mum); }
                    for (int j = 0; j < in->nrg; j++) {
                        double u[3], v[3];
                        if (in->inv[j]) { xreg_inv(&in->rg[j], e0, u); xreg_inv(&in->rg[j], e1, v); } else { xreg_map(&in->rg[j], e0, u); xreg_map(&in->rg[j], e1, v); }
                        memcpy(e0, u, sizeof u); memcpy(e1, v, sizeof v);
                    }
                    memcpy(e + 6, e0, sizeof e0); memcpy(e + 9, e1, sizeof e1);
                    for (int q = 0; q < 2; q++) for (int k = 0; k < 3; k++) {
                        const double a = e[6 * q + k], b = e[6 * q + 3 + k], lo = a < b ? a : b, hi = a < b ? b : a;
                        if (lo < mn[q][k]) mn[q][k] = lo;
                        if (hi > mx[q][k]) mx[q][k] = hi;
                    }
                    RC[nc][0] = r; RC[nc][1] = c;
                    nc++;
                }
            if (!nc) continue;
            if (!pass && seen++ % 7) continue;
            o->tiles += pass;
            fa_vol *FV = two ? &F : &C;
            const int fo = two ? 0 : 6;
            int e = fa_read(FV, mn[two ? 0 : 1], mx[two ? 0 : 1]);
            if (!e && two) e = fa_read(&C, mn[1], mx[1]);
            if (e < 0) goto done;
            if (e > 0) { o->t_out += pass; continue; }
            double sgn = 0;
            for (size_t i = 0; i < nc; i++) {
                float *f = prof + i * FA_NS;
                const double *q = P[i] + fo;
                int bad = 0;
                for (int s = 0; s < ns; s++) {
                    const double u = (double)s / (double)(ns - 1);
                    f[s] = fa_tri(FV, q[0] + u * (q[3] - q[0]), q[1] + u * (q[4] - q[1]), q[2] + u * (q[5] - q[2]));
                    bad |= f[s] < 0.5f;   /* outside the box, or the zeroed surround of a masked scan */
                }
                if (bad) { f[0] = -1; continue; }
                sgn += (double)f[ns - 1] - (double)f[0];
            }
            if (!pass) { sgnall += sgn; continue; }
            if ((sgn < 0) != flip) { o->t_side++; continue; }
            double sa = 0, sp = 0;
            size_t nface = 0;
            for (size_t i = 0; i < nc; i++) {
                const float *f = prof + i * FA_NS;
                best[i] = -1;
                if (f[0] < 0) { o->zeroed++; continue; }
                float v[FA_NS], bg = 8;
                for (int s = 0; s < ns; s++) v[s] = f[flip ? ns - 1 - s : s];
                for (int s = half > pre ? half : pre; s < ns - half - post; s++) { const float d = v[s + half] - v[s - half]; if (d > bg) { bg = d; best[i] = s; } }
                if (best[i] < 0) { o->noface++; continue; }
                nface++;
                for (int s = best[i] - a0; s <= best[i] - a1; s++) sa += v[s < 0 ? 0 : s];
                for (int s = best[i] + p0; s <= best[i] + p1; s++) sp += v[s < ns ? s : ns - 1];
            }
            if (!nface) continue;
            const double am = sa / ((double)nface * (a0 - a1 + 1)), pm = sp / ((double)nface * (p1 - p0 + 1));
            airv[ndone] = (float)am; papv[ndone] = (float)pm; ndone++;
            if (in->air > 0 && am > 0.5 * (in->air + pm)) { o->t_air++; continue; }
            for (size_t i = 0; i < nc; i++) {
                if (best[i] < 0) continue;
                const float *f = prof + i * FA_NS;
                const int r = RC[i][0], c = RC[i][1];
                const double tf = flip ? tend - best[i] * fum : t0 + best[i] * fum, dirn = flip ? -1 : 1, *q = P[i] + 6;
                float tv[FA_ND];
                for (int d = 0; d < nd; d++) {
                    if (!two && step == fum) { const int s = best[i] + (int)lrint((d0 + d * step) / fum), k = flip ? ns - 1 - s : s; tv[d] = k >= 0 && k < ns ? f[k] : -1; continue; }
                    const double u = (tf + dirn * (d0 + d * step) - t0) / (tend - t0);
                    tv[d] = fa_tri(&C, q[0] + u * (q[3] - q[0]), q[1] + u * (q[4] - q[1]), q[2] + u * (q[5] - q[2]));
                }
                int cls[FA_NL][5], th = (int)((int64_t)(r - rlo) * 3 / (rhi - rlo + 1));
                th = th < 0 ? 0 : th > 2 ? 2 : th;
                static const int sh[5][2] = {{0, 0}, {1, 0}, {-1, 0}, {0, 1}, {0, -1}};
                for (int l = 0; l < nl; l++) for (int k = 0; k < 5; k++) {
                    const int rr = r + sh[k][0] * in->shift, cq = c + sh[k][1] * in->shift;
                    cls[l][k] = !in->mk[l][(size_t)r * (size_t)w + (size_t)c] || rr < 0 || cq < 0 || rr >= h || cq >= w || !in->mk[l][(size_t)rr * (size_t)w + (size_t)cq] ? -1 :
                                in->lb[l][(size_t)rr * (size_t)w + (size_t)cq] > 127;
                }
                o->cols++;
                facesum += tf;
                for (int l = 0; l < nl; l++) for (int k = 0; k < 5; k++) if (cls[l][k] >= 0) { fpos[l][k][cls[l][k]][0] += dirn * tf; fpos[l][k][cls[l][k]][1] += 1; }
                int ob = -1;
                float og = 8;
                for (int d = hb; d < nd - hb; d++) if (tv[d + hb] >= 0.5f && tv[d - hb] >= 0.5f && tv[d + hb] - tv[d - hb] > og) { og = tv[d + hb] - tv[d - hb]; ob = d; }
                if (ob >= 0) { offh[ob]++; offsum += d0 + ob * step; o->offn++; }
                for (int d = 0; d < nd; d++) {
                    if (tv[d] < 0.5f) continue;
                    const int val = (int)(tv[d] + 0.5f) > 255 ? 255 : (int)(tv[d] + 0.5f);
                    lev[d][0] += tv[d]; lev[d][1] += 1;
                    for (int l = 0; l < nl; l++) for (int k = 0; k < 5; k++) if (cls[l][k] >= 0) hh[l][k][th][d][cls[l][k]][val]++;
                }
            }
        }
        if (!pass) flip = sgnall < 0;
    }
    o->nd = nd; o->flip = flip; o->stride = stride; o->rlo = rlo; o->rhi = rhi; o->step = step; o->ct_um = cum;
    o->face_um = o->cols ? facesum / (double)o->cols : 0;
    if (ndone) {
        qsort(airv, (size_t)ndone, sizeof *airv, cmpf); qsort(papv, (size_t)ndone, sizeof *papv, cmpf);
        const int q[3] = {ndone / 20, ndone / 2, ndone - 1 - ndone / 20};
        for (int k = 0; k < 3; k++) { o->air_p[k] = airv[q[k]]; o->pap_p[k] = papv[q[k]]; }
    }
    if (o->offn) {
        uint64_t acc = 0;
        int med = 0;
        for (; med < nd - 1; med++) { acc += offh[med]; if (acc * 2 >= o->offn) break; }
        o->off_mean = offsum / (double)o->offn; o->off_med = d0 + med * step;
    }
    for (int l = 0; l < nl; l++) {
        double df[5];
        for (int k = 0; k < 5; k++) df[k] = fpos[l][k][0][1] > 0 && fpos[l][k][1][1] > 0 ? fpos[l][k][1][0] / fpos[l][k][1][1] - fpos[l][k][0][0] / fpos[l][k][0][1] : 0;
        o->face_ink[l] = df[0]; o->face_ink_ctl[l] = (df[1] + df[2] + df[3] + df[4]) / 4;
    }
    for (int d = 0; d < nd; d++) {
        o->level[d] = lev[d][1] > 0 ? lev[d][0] / lev[d][1] : 0;
        for (int l = 0; l < nl; l++) for (int t = 0; t < 4; t++) {
            double au[5] = {0};
            for (int k = 0; k < 5; k++) {
                double below = 0, a = 0, c0 = 0, c1 = 0;
                for (int b = 0; b < 256; b++) {
                    double h0 = 0, h1 = 0;
                    for (int q = t < 3 ? t : 0; q < (t < 3 ? t + 1 : 3); q++) { h0 += (double)hh[l][k][q][d][0][b]; h1 += (double)hh[l][k][q][d][1][b]; }
                    a += h1 * (below + 0.5 * h0); below += h0; c0 += h0; c1 += h1;
                }
                au[k] = c0 > 0 && c1 > 0 ? a / (c0 * c1) : 0.5;
                if (!k) { o->n_ink[l][t][d] = c1; o->n_no[l][t][d] = c0; }
            }
            o->auc[l][t][d] = au[0]; o->ctl[l][t][d] = (au[1] + au[2] + au[3] + au[4]) / 4;
        }
    }
    rc = 0;
done:
    free(P); free(RC); free(best); free(prof); free(airv); free(papv); free(hh); free(C.v); free(F.v);
    zarr_close(C.z);
    if (two) zarr_close(F.z);
    return rc;
}
static float *tif_f32(const char *path, int *w, int *h)
{
    tiff *t = tiff_open_file(path);
    tiff_page pg;
    if (!t || tiff_page_info(t, 0, &pg) || pg.fmt != 3 || pg.bits != 32 || pg.spp != 1) { fprintf(stderr, "fauc: %s: not a one-channel float tiff\n", path); return nullptr; }
    float *g = malloc((size_t)pg.w * (size_t)pg.h * 4);
    if (!g || tiff_read_page(t, 0, g)) return nullptr;
    *w = pg.w; *h = pg.h;
    tiff_close(t);
    return g;
}
static uint8_t *tif_u8(const char *path, int *w, int *h)
{
    tiff *t = tiff_open_file(path);
    tiff_page pg;
    if (!t || tiff_page_info(t, 0, &pg) || pg.bits != 8 || pg.spp != 1) { fprintf(stderr, "fauc: %s: not an 8-bit grey tiff\n", path); return nullptr; }
    uint8_t *g = malloc((size_t)pg.w * (size_t)pg.h);
    if (!g || tiff_read_page(t, 0, g)) return nullptr;
    *w = pg.w; *h = pg.h;
    tiff_close(t);
    return g;
}
static int cmd_fauc(int argc, char **argv)
{
    fauc_in in = {.mesh_um = 0, .scale = 0.05, .shift = 250, .tile = 512, .d0 = -40, .d1 = 60};
    const char *mesh = nullptr, *lab = nullptr, *msk = nullptr, *chain = nullptr;
    for (int i = 1; i + 1 < argc; i += 2) {
        const char *a = argv[i], *v = argv[i + 1];
        if (!strcmp(a, "--ct")) in.ct = v;
        else if (!strcmp(a, "--face-ct")) in.face_ct = v;
        else if (!strcmp(a, "--mesh")) mesh = v;
        else if (!strcmp(a, "--label")) lab = v;
        else if (!strcmp(a, "--mask")) msk = v;
        else if (!strcmp(a, "--chain")) chain = v;
        else if (!strcmp(a, "--mesh-um")) in.mesh_um = atof(v);
        else if (!strcmp(a, "--canvas-um")) in.canvas_um = atof(v);
        else if (!strcmp(a, "--scale")) in.scale = atof(v);
        else if (!strcmp(a, "--step")) in.step = atof(v);
        else if (!strcmp(a, "--shift")) in.shift = atoi(v);
        else if (!strcmp(a, "--stride")) in.stride = atoi(v);
        else if (!strcmp(a, "--tile")) in.tile = atoi(v);
        else if (!strcmp(a, "--every")) in.every = atoi(v);
        else if (!strcmp(a, "--air")) in.air = atof(v);
        else if (!strcmp(a, "--normal")) in.normal = !strcmp(v, "rev") ? -1 : 1;
        else if (!strcmp(a, "--depths")) sscanf(v, "%lf,%lf", &in.d0, &in.d1);
        else if (!strcmp(a, "--origin")) sscanf(v, "%lf,%lf,%lf", in.org, in.org + 1, in.org + 2);
        else if (!strcmp(a, "--win")) sscanf(v, "%d,%d,%d,%d", in.win, in.win + 1, in.win + 2, in.win + 3);
    }
    if (!in.ct || !mesh || !lab || !msk || in.mesh_um <= 0 || in.d0 >= 0 || in.d1 <= 0 || in.d1 - in.d0 > 160) {
        fprintf(stderr, "fauc --ct ARRAY [--origin z,y,x] [--chain f:DIR,i:DIR] [--face-ct ARRAY] --mesh TIFXYZ --mesh-um U [--canvas-um U] [--scale 0.05]\n"
                        "     --label TIF[,TIF,TIF] --mask TIF[,TIF,TIF] [--win r0,c0,nr,nc] [--stride px] [--tile 512] [--every n] [--step um] [--depths -40,60]\n"
                        "     [--air level] [--shift 250] [--normal as|rev]\n");
        return 1;
    }
    xreg rg[4];
    int inv[4], nrg = 0;
    if (chain) {
        char *c = strdup(chain), *s = nullptr;
        for (char *t = strtok_r(c, ",", &s); t && nrg < 4; t = strtok_r(nullptr, ",", &s)) {
            if ((t[0] != 'f' && t[0] != 'i') || t[1] != ':') { fprintf(stderr, "fauc: --chain entries are f:DIR or i:DIR\n"); return 1; }
            inv[nrg] = t[0] == 'i';
            if (xreg_load(&rg[nrg], t + 2)) return 1;
            nrg++;
        }
    }
    in.rg = rg; in.inv = inv; in.nrg = nrg;
    char p[4096], *lname[FA_NL];
    static const char *nm[3] = {"x", "y", "z"};
    for (int a = 0; a < 3; a++) { snprintf(p, sizeof p, "%s/%s.tif", mesh, nm[a]); if (!(in.g[a] = tif_f32(p, &in.gw, &in.gh))) return 1; }
    {
        char *a = strdup(lab), *b = strdup(msk), *sa = nullptr, *sb = nullptr;
        char *ta = strtok_r(a, ",", &sa), *tb = strtok_r(b, ",", &sb);
        for (; ta && tb && in.nl < FA_NL; ta = strtok_r(nullptr, ",", &sa), tb = strtok_r(nullptr, ",", &sb), in.nl++) {
            int w2 = 0, h2 = 0, w3 = 0, h3 = 0;
            in.lb[in.nl] = tif_u8(ta, &w2, &h2); in.mk[in.nl] = tif_u8(tb, &w3, &h3);
            if (!in.lb[in.nl] || !in.mk[in.nl] || w2 != w3 || h2 != h3 || (in.nl && (w2 != in.w || h2 != in.h))) { fprintf(stderr, "fauc: %s / %s: unreadable, or not one canvas\n", ta, tb); return 1; }
            in.w = w2; in.h = h2;
            lname[in.nl] = ta;
        }
    }
    fauc_out *o = malloc(sizeof *o);
    if (!o || fauc_run(&in, o)) return 1;
    const double canum = in.canvas_um > 0 ? in.canvas_um : in.mesh_um;
    printf("fauc %s (%.3f um)%s%s\n", in.ct, o->ct_um, in.face_ct ? "; face from " : "", in.face_ct ? in.face_ct : "");
    printf("  columns every %d canvas px (%.2f um), tiles of %d px%s: %d labelled tiles, %d left out for the normal's sign, %d for the level outside the face, %d outside the volume\n", o->stride,
           o->stride * canum, in.tile, in.every > 1 ? " (a subset: --every)" : "", o->tiles, o->t_side, o->t_air, o->t_out);
    printf("  %llu columns with a face (%llu more without a rise of 8 grey, %llu touching zeroed voxels); normal %s; face %+.1f um from the mesh on average\n", (unsigned long long)o->cols,
           (unsigned long long)o->noface, (unsigned long long)o->zeroed, o->flip ? "reversed" : "as given", o->face_um);
    printf("  per tile, face volume: level 20..40 um outside the face p5 / p50 / p95 = %.1f / %.1f / %.1f; 5..25 um inside = %.1f / %.1f / %.1f\n", o->air_p[0], o->air_p[1], o->air_p[2], o->pap_p[0],
           o->pap_p[1], o->pap_p[2]);
    if (o->offn) printf("  --ct's own steepest rise lies at %+.1f um mean, %+.1f um median, of depth 0 (%llu columns)\n", o->off_mean, o->off_med, (unsigned long long)o->offn);
    printf("  depth step %.3f um; control: label shifted %d canvas px (%.0f um) in 4 directions; thirds: canvas rows %d..%d (the rows with ink) split in three\n", o->step, in.shift, in.shift * canum,
           o->rlo, o->rhi);
    for (int l = 0; l < in.nl; l++) {
        printf("label %s\n face under ink minus face under no ink: %+.2f um into the papyrus (shifted label: %+.2f)\n depth_um  level    n_ink    n_no_ink   AUC   shifted  excess | excess by third (n_ink in thousands)\n", lname[l], o->face_ink[l], o->face_ink_ctl[l]);
        for (int d = 0; d < o->nd; d++)
            printf("%+7.1f %7.1f %9.0f %10.0f  %.4f  %.4f  %+.4f | %+.4f %+.4f %+.4f  (%.0f %.0f %.0f)\n", in.d0 + d * o->step, o->level[d], o->n_ink[l][3][d], o->n_no[l][3][d], o->auc[l][3][d],
                   o->ctl[l][3][d], o->auc[l][3][d] - o->ctl[l][3][d], o->auc[l][0][d] - o->ctl[l][0][d], o->auc[l][1][d] - o->ctl[l][1][d], o->auc[l][2][d] - o->ctl[l][2][d],
                   o->n_ink[l][0][d] / 1e3, o->n_ink[l][1][d] / 1e3, o->n_ink[l][2][d] / 1e3);
    }
    return 0;
}
ULTRA_CMD(fauc, cmd_fauc, "single-voxel ink AUC by depth about the CT-found face over a labelled mesh face, on any registered scan: fauc --ct ARRAY --mesh TIFXYZ --mesh-um U --label TIF --mask TIF");

/* a flat sheet: air 50, papyrus 120 behind a smooth face at z = 96 (2 um voxels), the mesh at z = 92; under ink, 3..7 voxels inside the face, 30 grey more; a
   second scan at twice the voxel size through a registration record. Labels in 8 px squares; shifted by 4 px they overlap half. */
int test_fauc(void)
{
    char d[256], p[512], fine[512], coarse[512], reg[512];
    snprintf(d, sizeof d, "/tmp/ultra_test_fauc.%d", (int)getpid());
    mkdir(d, 0755);
    enum { NZ = 192, NY = 72, NX = 72, CW = 64, GW = 18 };
    uint8_t *fv = malloc((size_t)NZ * NY * NX), *cv = malloc((size_t)NZ * NY * NX / 8), *lb = malloc(CW * CW), *mk = malloc(CW * CW);
    float *g[3];
    for (int k = 0; k < 3; k++) g[k] = malloc(GW * GW * sizeof(float));
    for (int j = 0; j < GW; j++) for (int i = 0; i < GW; i++) { g[0][j * GW + i] = 4.0f + 4.0f * (float)i; g[1][j * GW + i] = 4.0f + 4.0f * (float)j; g[2][j * GW + i] = 92; }   /* 4 canvas px per node: scale 0.25 */
    for (int r = 0; r < CW; r++) for (int c = 0; c < CW; c++) { lb[r * CW + c] = ((r / 8) + (c / 8)) & 1 ? 255 : 0; mk[r * CW + c] = 255; }
    uint64_t s = 99;
    for (int z = 0; z < NZ; z++) for (int y = 0; y < NY; y++) for (int x = 0; x < NX; x++) {
        const int r = y - 4, c = x - 4, ink = r >= 0 && c >= 0 && r < CW && c < CW && lb[r * CW + c];
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        const double noise = (double)((s >> 33) % 21) - 10;
        fv[((size_t)z * NY + y) * NX + x] = (uint8_t)(50 + 70 / (1 + exp(-(z - 96) / 3.0)) + (ink && z >= 99 && z <= 103 ? 30 : 0) + noise + 0.5);
    }
    for (int z = 0; z < NZ / 2; z++) for (int y = 0; y < NY / 2; y++) for (int x = 0; x < NX / 2; x++) {
        int a = 0;
        for (int k = 0; k < 8; k++) a += fv[((size_t)(2 * z + (k >> 2)) * NY + 2 * y + ((k >> 1) & 1)) * NX + 2 * x + (k & 1)];
        cv[((size_t)z * (NY / 2) + y) * (NX / 2) + x] = (uint8_t)((a + 4) / 8);
    }
    const int64_t fs[3] = {NZ, NY, NX}, cs[3] = {NZ / 2, NY / 2, NX / 2}, o0[3] = {0, 0, 0};
    const int ch[3] = {64, 64, 64};
    snprintf(fine, sizeof fine, "%s/fine.zarr", d);
    zarr *z = zarr_create(fine, 0, fs, ch, 1, 2.0, nullptr);
    CHECK(z && !zarr_write(z, o0, fs, fv));
    zarr_close(z);
    snprintf(coarse, sizeof coarse, "%s/coarse.zarr", d);
    z = zarr_create(coarse, 0, cs, ch, 1, 4.0, nullptr);
    CHECK(z && !zarr_write(z, o0, cs, cv));
    zarr_close(z);
    snprintf(reg, sizeof reg, "%s/reg", d);
    mkdir(reg, 0755);
    snprintf(p, sizeof p, "%s/reg/transform.json", d);
    FILE *f = fopen(p, "w");
    CHECK(f);
    fprintf(f, "{\"transformation_matrix\":[[0.5,0,0,-0.25],[0,0.5,0,-0.25],[0,0,0.5,-0.25]]}\n");   /* fine (moving) -> coarse (fixed) */
    fclose(f);
    xreg r;
    CHECK(!xreg_load(&r, reg));
    const int inv = 1;
    fauc_in in = {.ct = fine, .g = {g[0], g[1], g[2]}, .gw = GW, .gh = GW, .mesh_um = 2, .scale = 0.25, .lb = {lb}, .mk = {mk}, .nl = 1, .w = CW, .h = CW, .stride = 1, .tile = 32, .shift = 4,
                  .d0 = -40, .d1 = 60, .air = 50};
    fauc_out *o = malloc(sizeof *o);
    CHECK(o && !fauc_run(&in, o));
    CHECK(o->nd == 51 && o->step == 2 && !o->flip && o->tiles == 4 && !o->t_side && !o->t_air && o->cols > 3000);
    CHECK(fabs(o->face_um - 8) < 2.1);   /* z = 96 against the mesh at z = 92; the layer pulls it outward under ink */
    CHECK(fabs(o->air_p[1] - 50) < 3 && fabs(o->pap_p[1] - 120) < 8);
    int dpk = 0;
    for (int k = 0; k < o->nd; k++) if (o->auc[0][3][k] > o->auc[0][3][dpk]) dpk = k;
    printf("  fine: face %+.1f um from the mesh, %+.2f um under ink (shifted label %+.2f); peak AUC %.3f (control %.3f) at %+.0f um; AUC at -20 um %.3f\n", o->face_um, o->face_ink[0], o->face_ink_ctl[0], o->auc[0][3][dpk], o->ctl[0][3][dpk], -40.0 + 2 * dpk, o->auc[0][3][10]);
    CHECK(o->auc[0][3][dpk] > 0.95 && -40 + 2 * dpk >= 6 && -40 + 2 * dpk <= 14);   /* the layer is 6..14 um inside the face */
    CHECK(fabs(o->ctl[0][3][dpk] - 0.5) < 0.06 && fabs(o->auc[0][3][10] - 0.5) < 0.06 && fabs(o->auc[0][3][45] - 0.5) < 0.06);
    CHECK(o->n_ink[0][0][dpk] > 0 && o->n_ink[0][2][dpk] > 0 && o->auc[0][0][dpk] > 0.95 && o->auc[0][2][dpk] > 0.95);
    /* the reversed mesh normal is found and gives the same table */
    for (int j = 0; j < GW; j++) for (int i = 0; i < GW; i++) { g[0][j * GW + i] = 4.0f + 4.0f * (float)j; g[1][j * GW + i] = 4.0f + 4.0f * (float)i; }   /* transposed: the labels are symmetric */
    fauc_out *o2 = malloc(sizeof *o2);
    CHECK(o2 && !fauc_run(&in, o2));
    printf("  reversed normal: face %+.1f um from the mesh, %llu columns, AUC %.3f at the same depth\n", o2->face_um, (unsigned long long)o2->cols, o2->auc[0][3][dpk]);
    CHECK(o2->flip && fabs(o2->face_um + 8) < 2.1 && fabs(o2->auc[0][3][dpk] - o->auc[0][3][dpk]) < 0.02);
    CHECK(o->face_ink[0] < -0.5 && fabs(o->face_ink_ctl[0]) < 0.5 && fabs(o2->face_ink[0] - o->face_ink[0]) < 0.3);
    /* the coarse scan about the fine face */
    in.ct = coarse; in.face_ct = fine; in.rg = &r; in.inv = &inv; in.nrg = 1;
    CHECK(!fauc_run(&in, o2));
    int dp2 = 0;
    for (int k = 0; k < o2->nd; k++) if (o2->auc[0][3][k] > o2->auc[0][3][dp2]) dp2 = k;
    printf("  coarse about the fine face: step %.0f um, own rise at %+.1f um; peak AUC %.3f at %+.0f um\n", o2->step, o2->off_mean, o2->auc[0][3][dp2], -40.0 + o2->step * dp2);
    CHECK(o2->step == 4 && o2->nd == 26 && o2->cols == o->cols && fabs(o2->off_mean) < 4.1);
    CHECK(o2->auc[0][3][dp2] > 0.9 && -40 + 4 * dp2 >= 4 && -40 + 4 * dp2 <= 16 && fabs(o2->ctl[0][3][dp2] - 0.5) < 0.06);
    free(fv); free(cv); free(lb); free(mk); free(o); free(o2);
    for (int k = 0; k < 3; k++) free(g[k]);
    return 0;
}
ULTRA_TEST(fauc);

/* ---- xmap: box origins on a level of the fixed scan -> the boxes about the same physical centres on a level of the moving scan
   (docs/SSL.md 4d: the same test voxels on another scan of the scroll). One line "z y x" per box, voxels of the level; a box is
   `side` voxels on both grids, so on a level of another voxel size it covers a little more or less around the same centre. ---- */
static int xmap_run(const char *reg, const char *in, const char *out, int lf, int lm, int side)
{
    xreg r;
    if (xreg_load(&r, reg)) return 1;
    FILE *f = fopen(in, "r"), *o = fopen(out, "w");
    if (!f || !o) { perror(f ? out : in); return 1; }
    char line[256];
    long long z, y, x;
    int n = 0;
    fprintf(o, "# boxes of %s (level %d of the fixed scan) carried through %s to level %d of the moving scan: origin z y x, side %d\n", in, lf, reg, lm, side);
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#' || sscanf(line, "%lld %lld %lld", &z, &y, &x) != 3) continue;
        const double sf = (double)(1 << lf), sm = (double)(1 << lm), h = side / 2.0;
        /* the centre of the box in level-0 voxels of the fixed scan (voxel i of level l covers [i 2^l, (i + 1) 2^l) - 0.5) */
        const double p[3] = {((double)x + h) * sf - 0.5, ((double)y + h) * sf - 0.5, ((double)z + h) * sf - 0.5};
        double m[3];
        xreg_map(&r, p, m);
        fprintf(o, "%lld %lld %lld\n", (long long)lrint((m[2] + 0.5) / sm - h), (long long)lrint((m[1] + 0.5) / sm - h), (long long)lrint((m[0] + 0.5) / sm - h));
        n++;
    }
    fclose(f);
    free(r.D);
    if (fclose(o)) { perror(out); return 1; }
    printf("xmap: %d boxes\n", n);
    return 0;
}
static int cmd_xmap(int argc, char **argv)
{
    const char *reg = nullptr, *in = nullptr, *out = nullptr;
    int lf = -1, lm = -1, side = 256;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--reg")) reg = argv[i + 1];
        else if (!strcmp(argv[i], "--in")) in = argv[i + 1];
        else if (!strcmp(argv[i], "--out")) out = argv[i + 1];
        else if (!strcmp(argv[i], "--fixed-level")) lf = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--moving-level")) lm = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--side")) side = atoi(argv[i + 1]);
        else { reg = nullptr; break; }
    }
    if (!reg || !in || !out || lf < 0 || lm < 0 || lf > 8 || lm > 8 || side < 1) { fprintf(stderr, "usage: ultra xmap --reg DIR --in BOXES --out BOXES --fixed-level L --moving-level L [--side 256]\n"); return 2; }
    return xmap_run(reg, in, out, lf, lm, side);
}
ULTRA_CMD(xmap, cmd_xmap, "box origins on a level of a registration's fixed scan to the boxes about the same centres on a level of the moving scan: xmap --reg DIR --in BOXES --out BOXES --fixed-level L --moving-level L [--side 256]");

/* a record with a known affine (moving = (fixed - t) / 2, no field): a box of level 2 lands about the same centre on level 1 */
static int test_xmap(void)
{
    char d[64], p[128], q[128];
    snprintf(d, sizeof d, "/tmp/ultra_test_xmap.%d", (int)getpid());
    mkdir(d, 0777);
    snprintf(p, sizeof p, "%s/transform.json", d);
    FILE *f = fopen(p, "w");
    if (!f) return 1;
    fprintf(f, "{\"transformation_matrix\": [[2, 0, 0, 100], [0, 2, 0, 200], [0, 0, 2, 300]]}\n");
    fclose(f);
    snprintf(p, sizeof p, "%s/in.txt", d), snprintf(q, sizeof q, "%s/out.txt", d);
    f = fopen(p, "w");
    fprintf(f, "# a comment\n1000 2000 3000\n");
    fclose(f);
    int bad = xmap_run(d, p, q, 2, 1, 64) != 0;
    long long z = 0, y = 0, x = 0;
    char line[256];
    f = fopen(q, "r");
    while (f && fgets(line, sizeof line, f)) if (line[0] != '#') sscanf(line, "%lld %lld %lld", &z, &y, &x);
    if (f) fclose(f);
    /* centre x: fixed level 0 = (3000 + 32) 4 - 0.5 = 12127.5; moving level 0 = (12127.5 - 100) / 2 = 6013.75; level 1 = (6013.75 + 0.5) / 2 - 0.5 = 3006.625;
       origin = 3006.625 + 0.5 - 32 = 2975.125 -> 2975; y: ((2032 4 - 0.5 - 200) / 2 + 0.5) / 2 - 32 = 1950.125; z: ((1032 4 - 0.5 - 300) / 2 + 0.5) / 2 - 32 = 925.125 */
    bad |= x != 2975 || y != 1950 || z != 925;
    snprintf(line, sizeof line, "%s/transform.json", d);
    unlink(line), unlink(p), unlink(q), rmdir(d);
    return bad;
}
ULTRA_TEST(xmap);

/* ---- carry: a volume on the fixed scan's grid (a prediction) resampled onto the grid of the moving scan, through a registration record.
   The other direction of xfer and without its depth gate: every voxel of the output array, which has the shape of --like (a level of the
   moving scan), is the source read at the fixed point that the record maps onto the voxel's centre (p with T^-1 (p + D(p)) = m, by
   xreg_inv), trilinear, 0 outside the source. The output is a target volume on the moving scan's own grid: `ultra pair` then makes the
   pair of that scan's CT and it (docs/DATA.md 9). The source's 0 is a value like any other (no ink), so the output cannot say "no target";
   the coverage array beside it does: 255 where all 8 trilinear taps lie inside the source (not within one source voxel of its edge, where
   the blend takes 0 from outside), 0 elsewhere. It is written chunk by chunk after the output's chunk, so a chunk never computed (masked in
   --like, outside the source, or a run cut short) reads 0 = no target in both. `ultra pair` links it as the pair's "cov".
   Where --like is all 0 over a chunk (the scan's mask) the chunk is not computed. The output's attributes record the teacher's
   saw_reserved (--saw-reserved, OR-ed with the source's own record and an earlier call's), the coverage array, and "complete": true once
   every chunk of the array has been through a call without a failure (a whole-array call, or a box into an array already complete).
   The map is evaluated on a lattice of every STEP-th output voxel and interpolated between (a record's field has nodes hundreds of
   level-0 voxels apart: test carry bounds the difference from the map at every voxel). One task per output chunk, on every core. ---- */
#include <pthread.h>
#include <stdatomic.h>
enum { CCH = 128, CSTEP = 8 };
typedef struct {
    const xreg *r;
    zarr *src, *like, *out, *cov;
    int Ls, Lm;
    int64_t S[3], lo[3], n[3], nc[3];   /* the output shape; the box to write (chunk-aligned start) and its chunks */
    atomic_llong next, done, skipped;
    atomic_int fail;
} carry_ctx;
static double carry_tri(const uint8_t *b, const int64_t n[3], double z, double y, double x)   /* trilinear, 0 outside */
{
    const double fz = floor(z), fy = floor(y), fx = floor(x), dz = z - fz, dy = y - fy, dx = x - fx;
    const int64_t iz = (int64_t)fz, iy = (int64_t)fy, ix = (int64_t)fx;
    double v = 0;
    for (int c = 0; c < 8; c++) {
        const int64_t zz = iz + (c >> 2), yy = iy + (c >> 1 & 1), xx = ix + (c & 1);
        if (zz < 0 || yy < 0 || xx < 0 || zz >= n[0] || yy >= n[1] || xx >= n[2]) continue;
        v += (c >> 2 ? dz : 1 - dz) * (c >> 1 & 1 ? dy : 1 - dy) * (c & 1 ? dx : 1 - dx) * b[(zz * n[1] + yy) * n[2] + xx];
    }
    return v;
}
static void *carry_worker(void *c_)
{
    carry_ctx *c = c_;
    const int G = CCH / CSTEP + 1;
    double *lat = malloc((size_t)G * G * G * 3 * 8);   /* source-level coordinates (z, y, x) at the lattice points */
    uint8_t *o = malloc((size_t)CCH * CCH * CCH), *lk = malloc((size_t)CCH * CCH * CCH), *cv = malloc((size_t)CCH * CCH * CCH), *sb = nullptr;
    size_t cap = 0;
    const double sm = (double)(1 << c->Lm), ss = (double)(1 << c->Ls);
    for (int64_t t; (t = atomic_fetch_add(&c->next, 1)) < c->nc[0] * c->nc[1] * c->nc[2] && !atomic_load(&c->fail);) {
        const int64_t lo[3] = {c->lo[0] + t / (c->nc[1] * c->nc[2]) * CCH, c->lo[1] + t / c->nc[2] % c->nc[1] * CCH, c->lo[2] + t % c->nc[2] * CCH};
        int64_t n[3];
        for (int a = 0; a < 3; a++) n[a] = lo[a] + CCH < c->S[a] ? CCH : c->S[a] - lo[a];
        const size_t nv = (size_t)(n[0] * n[1] * n[2]);
        if (c->like) {
            if (zarr_read(c->like, lo, n, lk)) { fprintf(stderr, "carry: --like read failed at %lld %lld %lld\n", (long long)lo[0], (long long)lo[1], (long long)lo[2]); atomic_store(&c->fail, 1); break; }
            size_t any = 0;
            for (size_t v = 0; v < nv; v++) any |= lk[v];
            if (!any) { atomic_fetch_add(&c->skipped, 1); continue; }
        }
        double mn[3] = {1e30, 1e30, 1e30}, mx[3] = {-1e30, -1e30, -1e30};
        for (int gz = 0; gz < G; gz++) for (int gy = 0; gy < G; gy++) for (int gx = 0; gx < G; gx++) {
            /* the centre of output voxel (lo + g STEP) in level-0 voxels of the moving scan, x y z; its fixed point; that in source voxels */
            const double m[3] = {((double)(lo[2] + gx * CSTEP) + 0.5) * sm - 0.5, ((double)(lo[1] + gy * CSTEP) + 0.5) * sm - 0.5, ((double)(lo[0] + gz * CSTEP) + 0.5) * sm - 0.5};
            double p[3], *q = lat + ((size_t)(gz * G + gy) * G + gx) * 3;
            xreg_inv(c->r, m, p);
            for (int a = 0; a < 3; a++) {
                q[a] = (p[2 - a] + 0.5) / ss - 0.5;
                if (q[a] < mn[a]) mn[a] = q[a];
                if (q[a] > mx[a]) mx[a] = q[a];
            }
        }
        int64_t rl[3], rn[3];
        const int64_t *fsh = zarr_shape(c->src);
        int outside = 0;
        for (int a = 0; a < 3; a++) {
            rl[a] = (int64_t)floor(mn[a]) - 1, rn[a] = (int64_t)ceil(mx[a]) + 2 - rl[a];
            outside |= rl[a] + rn[a] <= 0 || rl[a] >= fsh[a];
        }
        if (outside) { atomic_fetch_add(&c->skipped, 1); continue; }
        const size_t need = (size_t)(rn[0] * rn[1] * rn[2]);
        if (need > cap) { free(sb); sb = malloc(need); cap = need; }
        if (zarr_read(c->src, rl, rn, sb)) {
            fprintf(stderr, "carry: --src read failed at %lld %lld %lld + %lld %lld %lld\n", (long long)rl[0], (long long)rl[1], (long long)rl[2], (long long)rn[0], (long long)rn[1], (long long)rn[2]);
            atomic_store(&c->fail, 1);
            break;
        }   /* outside the array: its fill, 0 */
        for (int64_t z = 0; z < n[0]; z++) for (int64_t y = 0; y < n[1]; y++) for (int64_t x = 0; x < n[2]; x++) {
            const int gz = (int)(z / CSTEP), gy = (int)(y / CSTEP), gx = (int)(x / CSTEP);
            const double dz = (double)(z % CSTEP) / CSTEP, dy = (double)(y % CSTEP) / CSTEP, dx = (double)(x % CSTEP) / CSTEP;
            double q[3] = {0, 0, 0};
            for (int k = 0; k < 8; k++) {
                const double w = (k >> 2 ? dz : 1 - dz) * (k >> 1 & 1 ? dy : 1 - dy) * (k & 1 ? dx : 1 - dx);
                const double *l = lat + ((size_t)((gz + (k >> 2)) * G + gy + (k >> 1 & 1)) * G + gx + (k & 1)) * 3;
                q[0] += w * l[0], q[1] += w * l[1], q[2] += w * l[2];
            }
            const double v = carry_tri(sb, rn, q[0] - (double)rl[0], q[1] - (double)rl[1], q[2] - (double)rl[2]);
            o[(z * n[1] + y) * n[2] + x] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : lrint(v));
            /* covered: every tap inside the source, floor(q) >= 0 and floor(q) + 1 <= shape - 1 (a q exactly on the last voxel blends it with
               weight 1 and its outside neighbour with 0: counted outside, the safe side) */
            int in = 1;
            for (int a = 0; a < 3; a++) in &= q[a] >= 0 && q[a] < (double)(fsh[a] - 1);
            cv[(z * n[1] + y) * n[2] + x] = in ? 255 : 0;
        }
        if (zarr_write(c->out, lo, n, o) || zarr_write(c->cov, lo, n, cv)) {
            fprintf(stderr, "carry: write failed at %lld %lld %lld\n", (long long)lo[0], (long long)lo[1], (long long)lo[2]);
            atomic_store(&c->fail, 1);
            break;
        }
        atomic_fetch_add(&c->done, 1);
    }
    free(lat); free(o); free(lk); free(cv); free(sb);
    return nullptr;
}
/* box: z0, y0, x0, nz, ny, nx in output voxels (nullptr: the whole array); its start is moved down to a chunk boundary. covp: the coverage
   array (nullptr: OUT with ".zarr" replaced by "-cov.zarr", else OUT-cov). saw: the teacher's saw_reserved (--saw-reserved) */
static int carry_attrs(const char *out, const char *es, int Ls, const char *er, int Lm, const char *ecov, int saw, int complete)
{
    char attrs[13000], p[4200];
    snprintf(attrs, sizeof attrs, "{\"teacher\":{\"saw_reserved\":%d,\"carried_from\":\"%s\"},\"carried_from\":\"%s\",\"carried_level\":%d,\"carried_reg\":\"%s\",\"level\":%d,"
             "\"coverage\":\"%s\",\"complete\":%s}\n", saw, es, es, Ls, er, Lm, ecov, complete ? "true" : "false");
    snprintf(p, sizeof p, "%s/.zattrs", out);
    FILE *f = fopen(p, "w");
    int bad = !f || fputs(attrs, f) < 0;
    bad |= f && fclose(f);
    if (bad) fprintf(stderr, "carry: cannot write %s\n", p);
    return bad;
}
static int carry_run(const char *src, int Ls, const char *reg, const char *like, int Lm, const int64_t shape[3], const char *out, const int64_t *box, const char *covp, int saw)
{
    xreg r;
    if (xreg_load(&r, reg)) return 1;
    carry_ctx c = {.r = &r, .Ls = Ls, .Lm = Lm};
    c.src = zarr_open(src, nullptr, 0);
    c.like = like ? zarr_open(like, nullptr, 0) : nullptr;
    if (!c.src || (like && !c.like)) { fprintf(stderr, "carry: cannot open %s\n", c.src ? like : src); return 1; }
    for (int a = 0; a < 3; a++) c.S[a] = like ? zarr_shape(c.like)[a] : shape[a];
    const int ch[3] = {CCH, CCH, CCH};
    char es[4096], er[4096], cp[4200], ecov[4400];
    jesc(es, sizeof es, src), jesc(er, sizeof er, reg);
    if (covp) snprintf(cp, sizeof cp, "%s", covp);
    else {
        size_t n = strlen(out);
        while (n > 1 && out[n - 1] == '/') n--;
        const int z = n > 5 && !strncmp(out + n - 5, ".zarr", 5);
        snprintf(cp, sizeof cp, "%.*s-cov%s", (int)(z ? n - 5 : n), out, z ? ".zarr" : "");
    }
    jesc(ecov, sizeof ecov, cp);
    json *sa = zarr_attrs(src);
    const int ssaw = pair_attrs_saw(sa);
    json_free(sa);
    struct stat ost;
    char op[4200];
    snprintf(op, sizeof op, "%s/.zarray", out);
    int was = 0;   /* an earlier call's array: its saw_reserved is kept, and it is complete only if it was and this call succeeds */
    c.out = stat(op, &ost) ? nullptr : zarr_open(out, nullptr, 0);   /* an array from an earlier call (another box of it): written into */
    if (c.out) {
        for (int a = 0; a < 3; a++) if (zarr_shape(c.out)[a] != c.S[a]) { fprintf(stderr, "carry: %s exists with another shape\n", out); return 1; }
        json *oa = zarr_attrs(out);
        saw |= pair_attrs_saw(oa);
        was = json_get(oa, "complete") && json_get(oa, "complete")->type == J_BOOL && json_get(oa, "complete")->num != 0;
        if (strcmp(json_str(json_get(oa, "coverage"), ""), cp)) {
            fprintf(stderr, "carry: %s exists without the coverage array %s (an earlier carry's): carry it whole into a new array\n", out, cp);
            json_free(oa);
            return 1;
        }
        json_free(oa);
    }
    if (ssaw && !saw) printf("carry: %s records saw_reserved: the output carries saw_reserved 1\n", src);
    saw |= ssaw;
    if (!c.out) c.out = zarr_create(out, 0, c.S, ch, 1, like ? zarr_voxel_um(c.like) : 0, nullptr);
    snprintf(op, sizeof op, "%s/.zarray", cp);
    c.cov = !c.out ? nullptr : stat(op, &ost) ? zarr_create(cp, 0, c.S, ch, 1, like ? zarr_voxel_um(c.like) : 0, "{\"encoding\":\"255 every trilinear tap inside the source, 0 no target\"}")
                                              : zarr_open(cp, nullptr, 0);
    if (!c.out || !c.cov) return 1;
    for (int a = 0; a < 3; a++) if (zarr_shape(c.cov)[a] != c.S[a]) { fprintf(stderr, "carry: %s exists with another shape\n", cp); return 1; }
    if (carry_attrs(out, es, Ls, er, Lm, ecov, saw, 0)) return 1;   /* not complete while the call runs */
    for (int a = 0; a < 3; a++) {
        const int64_t b0 = box ? box[a] : 0, b1 = box ? box[a] + box[3 + a] : c.S[a];
        c.lo[a] = (b0 < 0 ? 0 : b0) / CCH * CCH;
        c.n[a] = (b1 > c.S[a] ? c.S[a] : b1) - c.lo[a];
        c.nc[a] = c.n[a] > 0 ? (c.n[a] + CCH - 1) / CCH : 0;
    }
    pthread_t th[64];
    const int nt = ultra_threads() > 64 ? 64 : ultra_threads();
    for (int i = 1; i < nt; i++) ultra_spawn(&th[i], carry_worker, &c, "carry");
    carry_worker(&c);
    for (int i = 1; i < nt; i++) pthread_join(th[i], nullptr);
    zarr_close(c.src), zarr_close(c.out), zarr_close(c.cov);
    if (c.like) zarr_close(c.like);
    free(r.D);
    if (c.fail) { fprintf(stderr, "carry: a read or write failed\n"); return 1; }
    int whole = 1;
    for (int a = 0; a < 3; a++) whole &= c.lo[a] == 0 && c.n[a] == c.S[a];
    if (carry_attrs(out, es, Ls, er, Lm, ecov, saw, whole || was)) return 1;
    printf("carry: %s: %lld chunks of %d^3 written, %lld left empty (masked in --like, or outside the source), of a box %lld x %lld x %lld at %lld, %lld, %lld;"
           " coverage %s; saw_reserved %d; %s\n", out, (long long)c.done, CCH, (long long)c.skipped, (long long)c.n[0], (long long)c.n[1], (long long)c.n[2],
           (long long)c.lo[0], (long long)c.lo[1], (long long)c.lo[2], cp, saw, whole || was ? "complete" : "not complete (a box of the array)");
    return 0;
}
static int cmd_carry(int argc, char **argv)
{
    const char *src = nullptr, *reg = nullptr, *like = nullptr, *out = nullptr, *cov = nullptr;
    int Ls = -1, Lm = -1, hasbox = 0, saw = -1;
    long long b[6];
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) goto usage;
        const char *k = argv[i], *v = argv[i + 1];
        if (!strcmp(k, "--src")) src = v;
        else if (!strcmp(k, "--src-level")) Ls = atoi(v);
        else if (!strcmp(k, "--reg")) reg = v;
        else if (!strcmp(k, "--like")) like = v;
        else if (!strcmp(k, "--level")) Lm = atoi(v);
        else if (!strcmp(k, "--out")) out = v;
        else if (!strcmp(k, "--box")) hasbox = sscanf(v, "%lld,%lld,%lld,%lld,%lld,%lld", b, b + 1, b + 2, b + 3, b + 4, b + 5) == 6 ? 1 : -1;
        else if (!strcmp(k, "--cov")) cov = v;
        else if (!strcmp(k, "--saw-reserved")) saw = !strcmp(v, "1") ? 1 : !strcmp(v, "0") ? 0 : -1;
        else goto usage;
    }
    if (!src || !reg || !like || !out || Ls < 0 || Lm < 0 || Ls > 8 || Lm > 8 || hasbox < 0 || saw < 0) goto usage;
    return carry_run(src, Ls, reg, like, Lm, nullptr, out, hasbox ? (int64_t[6]){b[0], b[1], b[2], b[3], b[4], b[5]} : nullptr, cov, saw);
usage:
    fprintf(stderr, "usage: ultra carry --src ARRAY --src-level LS --reg DIR --like ARRAY --level LM --out ARRAY --saw-reserved 0|1 [--box z0,y0,x0,nz,ny,nx] [--cov ARRAY]\n"
            "  --saw-reserved: whether the teacher was trained or run with reserved regions allowed. --cov: the coverage array (default OUT-cov.zarr).\n"
            "  --src: a u8 volume at level LS of the record's fixed scan (a prediction); --like: the array of the moving scan, level LM, whose grid the\n"
            "  output takes (its masked chunks are left empty); --reg: the record (transform.json, field.json + field.f32). --box: output voxels.\n");
    return 2;
}
ULTRA_CMD(carry, cmd_carry, "a volume on a record's fixed grid resampled onto the moving scan's grid (trilinear, no depth gate) and its coverage: carry --src ARRAY --src-level LS --reg DIR --like ARRAY --level LM --out ARRAY --saw-reserved 0|1 [--cov ARRAY]");

/* a ramp on the fixed grid carried onto a moving grid through an affine and a field: every output voxel within one grey level of the ramp
   at the exactly mapped point (the source's u8 rounding and the output's), 0 outside the source; a masked chunk of --like stays empty;
   a box writes only its chunks; the result pairs with the moving CT */
static double ramp(double x, double y, double z) { return 20 + 0.31 * x + 0.17 * y + 0.23 * z; }
int test_carry(void)
{
    char d[256], p[600], srcp[512], reg[512], like[512], out[512];
    snprintf(d, sizeof d, "/tmp/ultra_test_carry.%d", (int)getpid());
    mkdir(d, 0755);
    snprintf(reg, sizeof reg, "%s/reg", d);
    mkdir(reg, 0755);
    /* moving level-0 voxel -> fixed level-0 voxel: a little rotation and scale, a shift */
    snprintf(p, sizeof p, "%s/transform.json", reg);
    FILE *f = fopen(p, "w");
    CHECK(f);
    fprintf(f, "{\"transformation_matrix\":[[1.01,0.02,0,70.5],[-0.02,1.01,0.01,9.25],[0,-0.01,0.99,12.0]]}\n");
    fclose(f);
    enum { FS = 320, MS = 256 };   /* fixed level 0 is FS^3 (the source is its level 1, 160^3); the moving level 1 is MS/2 = 128... the output: 160 x 128 x 128 */
    const int64_t fsh[3] = {FS / 2, FS / 2, FS / 2}, msh[3] = {160, 128, 128}, o0[3] = {0, 0, 0};
    const int ch[3] = {64, 64, 64}, ch2[3] = {128, 128, 128};
    uint8_t *sv = malloc((size_t)160 * 160 * 160), *lk = malloc((size_t)160 * 128 * 128), *got = malloc((size_t)160 * 128 * 128), *cvg = malloc((size_t)160 * 128 * 128);
    for (int z = 0; z < 160; z++) for (int y = 0; y < 160; y++) for (int x = 0; x < 160; x++)   /* level-1 voxel i sits at level-0 2 i + 0.5 */
        sv[((size_t)z * 160 + y) * 160 + x] = (uint8_t)lrint(ramp(2 * x + 0.5, 2 * y + 0.5, 2 * z + 0.5));
    memset(lk, 100, (size_t)160 * 128 * 128);
    memset(lk + (size_t)128 * 128 * 128, 0, (size_t)32 * 128 * 128);   /* the second chunk along z: masked */
    snprintf(srcp, sizeof srcp, "%s/src.zarr", d);
    zarr *z = zarr_create(srcp, 0, fsh, ch, 1, 4.8, nullptr);
    CHECK(z && !zarr_write(z, o0, fsh, sv));
    zarr_close(z);
    snprintf(like, sizeof like, "%s/like.zarr", d);
    z = zarr_create(like, 0, msh, ch2, 1, 4.8, nullptr);
    CHECK(z && !zarr_write(z, o0, msh, lk));
    zarr_close(z);
    xreg r;
    double worst[2] = {0, 0};
    for (int field = 0; field < 2; field++) {
        if (field) {   /* a smooth displacement on the fixed grid, nodes 80 level-0 voxels apart, up to 3 voxels */
            snprintf(p, sizeof p, "%s/field.json", reg);
            f = fopen(p, "w");
            CHECK(f);
            fprintf(f, "{\"file\":\"field.f32\",\"shape\":[6,6,6,3],\"origin_xyz\":[-40,-40,-40],\"spacing\":80}\n");
            fclose(f);
            float D[6 * 6 * 6 * 3];
            for (int k = 0; k < 6; k++) for (int j = 0; j < 6; j++) for (int i = 0; i < 6; i++)
                for (int a = 0; a < 3; a++) D[((k * 6 + j) * 6 + i) * 3 + a] = (float)(3 * sin(0.7 * i + 0.4 * j + 0.9 * k + a));
            snprintf(p, sizeof p, "%s/field.f32", reg);
            f = fopen(p, "wb");
            CHECK(f && fwrite(D, 4, 6 * 6 * 6 * 3, f) == 6 * 6 * 6 * 3);
            fclose(f);
        }
        CHECK(!xreg_load(&r, reg) && (r.D != nullptr) == field);
        snprintf(out, sizeof out, "%s/out%d.zarr", d, field);
        CHECK(!carry_run(srcp, 1, reg, like, 1, nullptr, out, nullptr, nullptr, field));   /* saw_reserved 1 with the field: recorded */
        z = zarr_open(out, nullptr, 0);
        CHECK(z && !zarr_read(z, o0, msh, got));
        zarr_close(z);
        json *ca = zarr_attrs(out);
        snprintf(p, sizeof p, "%s/out%d-cov.zarr", d, field);
        CHECK(ca && json_num(json_get(ca, "complete"), 0) == 1 && json_num(json_path(ca, "teacher.saw_reserved"), -1) == field &&
              !strcmp(json_str(json_get(ca, "coverage"), ""), p));
        json_free(ca);
        z = zarr_open(p, nullptr, 0);
        CHECK(z && !zarr_read(z, o0, msh, cvg));
        zarr_close(z);
        size_t in = 0, zero = 0, covbad = 0, covin = 0;
        for (int zz = 0; zz < 160; zz++) for (int y = 0; y < 128; y++) for (int x = 0; x < 128; x++) {
            const int g = got[((size_t)zz * 128 + y) * 128 + x], cg = cvg[((size_t)zz * 128 + y) * 128 + x];
            if (zz >= 128) { CHECK(!g && !cg); continue; }   /* the masked chunk: no target */
            const double m[3] = {2 * x + 0.5, 2 * y + 0.5, 2 * zz + 0.5};
            double q[3];
            xreg_inv(&r, m, q);
            const double sx = (q[0] + 0.5) / 2 - 0.5, sy = (q[1] + 0.5) / 2 - 0.5, sz = (q[2] + 0.5) / 2 - 0.5;
            /* coverage: every tap inside (0 <= s < 159 each axis), up to the lattice's interpolation of the map (with the field 0.01 .. 0.05
               source voxel on 4 voxels at the edge) */
            const double em = fmin(fmin(fmin(sx, sy), sz), fmin(fmin(159 - sx, 159 - sy), 159 - sz));
            covbad += (em > 0.05 && cg != 255) || (em < -0.05 && cg != 0), covin += cg == 255;
            if (sx < 0 || sy < 0 || sz < 0 || sx > 159 || sy > 159 || sz > 159) { zero += !g; continue; }   /* at and past the source's edge: fades to 0 */
            worst[field] = fmax(worst[field], fabs(g - ramp(q[0], q[1], q[2])));
            in++;
        }
        if (!(in > 1000000 && zero > 0 && fp_lt(worst[field], 1.01))) fprintf(stderr, "  carry: %zu inside, %zu zero outside, worst %.3f\n", in, zero, worst[field]);
        CHECK(in > 1000000 && zero > 0 && fp_lt(worst[field], 1.01));   /* the source's rounding (0.5) and the output's (0.5) */
        printf("  carry: coverage %zu voxels, %zu disagree with the exact map's taps\n", covin, covbad);
        CHECK(!covbad && covin > 1000000);
        if (field) free(r.D);
    }
    printf("  carry: a ramp through an affine: worst |difference| from the exactly mapped value %.3f grey levels; with a field %.3f\n", worst[0], worst[1]);
    /* a box: only its chunk is written; the array then pairs with the moving CT */
    snprintf(out, sizeof out, "%s/box.zarr", d);
    CHECK(!carry_run(srcp, 1, reg, like, 1, nullptr, out, (int64_t[6]){10, 70, 5, 40, 30, 50}, nullptr, 0));   /* z 0..128 (one chunk), y 64..128, x 0..64 -> chunk-aligned start */
    json *ba = zarr_attrs(out);
    CHECK(ba && json_num(json_get(ba, "complete"), 1) == 0);   /* a box of a new array: not complete */
    json_free(ba);
    z = zarr_open(out, nullptr, 0);
    CHECK(z && !zarr_read(z, o0, msh, got));
    zarr_close(z);
    size_t nz = 0;
    for (size_t v = 0; v < (size_t)160 * 128 * 128; v++) nz += got[v] != 0;
    CHECK(nz > 100000);
    char pg[512];
    snprintf(pg, sizeof pg, "%s/pairbox.zarr", d);
    CHECK(pair_make(like, out, nullptr, nullptr, pg, "PHercParis4/volumes/20260323153942-2.400um-0.2m-137keV-masked.zarr/1", nullptr, 4.8, 1, nullptr, 0,
                    0));   /* the box's array records complete false: pair refuses it */
    snprintf(pg, sizeof pg, "%s/pair.zarr", d);
    snprintf(out, sizeof out, "%s/out1.zarr", d);
    const char *src137 = "PHercParis4/volumes/20260323153942-2.400um-0.2m-137keV-masked.zarr/1";
    /* a carried soft array names its coverage: pair links it as cov and keeps the carry's saw_reserved 1 against --saw-reserved 0 */
    CHECK(!pair_make(like, out, nullptr, nullptr, pg, src137, nullptr, 4.8, 1, nullptr, 0, 0));
    json *a = zarr_attrs(pg);
    CHECK(a && !strcmp(json_str(json_get(a, "targets"), ""), "volume") && json_num(json_at(json_at(json_get(a, "box_level0"), 0), 1), 0) == 320 &&
          !strcmp(json_str(json_get(a, "coverage"), ""), "cov") && pair_attrs_saw(a) && json_num(json_get(a, "complete"), 0) == 1);
    json_free(a);
    struct stat cs;
    snprintf(p, sizeof p, "%s/cov", pg);
    CHECK(!lstat(p, &cs) && S_ISLNK(cs.st_mode));
    /* a carried array without a coverage record (an older carry's) is refused unless --no-cov 1, and then recorded */
    snprintf(p, sizeof p, "%s/out0.zarr/.zattrs", d);
    f = fopen(p, "w");
    CHECK(f);
    fprintf(f, "{\"carried_from\":\"x\",\"level\":1}\n");
    fclose(f);
    snprintf(out, sizeof out, "%s/out0.zarr", d);
    snprintf(p, sizeof p, "%s/pair0.zarr", d);
    CHECK(pair_make(like, out, nullptr, nullptr, p, src137, nullptr, 4.8, 1, nullptr, 0, 0));
    CHECK(!pair_make(like, out, nullptr, nullptr, p, src137, nullptr, 4.8, 1, nullptr, 1, 0));
    a = zarr_attrs(p);
    CHECK(a && !pair_attrs_saw(a) && !strncmp(json_str(json_get(a, "coverage"), ""), "none (--no-cov 1", 16));
    json_free(a);
    printf("  carry -> pair: coverage linked, saw_reserved carried, a carry without coverage refused unless --no-cov 1\n");
    {   /* rev2-label 10: a soft array of the same shape at another voxel size is refused; a table must be 2, 4 or 8 times coarser */
        zarr *zl = zarr_open(like, nullptr, 0);
        CHECK(zl);
        const double ul = zarr_voxel_um(zl);
        const int64_t *sl = zarr_shape(zl), half[3] = {(sl[0] + 1) / 2, (sl[1] + 1) / 2, sl[2] / 2}, same[3] = {sl[0], sl[1], sl[2]};
        char q1[512], q2[512], q3[512], pq[512];
        snprintf(q1, sizeof q1, "%s/odd.zarr", d), snprintf(q2, sizeof q2, "%s/tab2.zarr", d), snprintf(q3, sizeof q3, "%s/tab1.zarr", d);
        zarr *z1 = zarr_create(q1, 0, same, (const int[3]){64, 64, 64}, 1, ul > 0 ? 2 * ul : 9.0, "{}");
        zarr *z2 = zarr_create(q2, 0, half, (const int[3]){64, 64, 64}, 1, 0, "{}");
        zarr *z3 = zarr_create(q3, 0, same, (const int[3]){64, 64, 64}, 1, 0, "{}");
        CHECK(z1 && z2 && z3);
        zarr_close(z1), zarr_close(z2), zarr_close(z3), zarr_close(zl);
        snprintf(pq, sizeof pq, "%s/pairq.zarr", d);
        snprintf(out, sizeof out, "%s/out1.zarr", d);
        const int odd = ul > 0 ? pair_make(like, q1, nullptr, nullptr, pq, src137, nullptr, 4.8, 1, nullptr, 1, 0) : 1;
        const int t2 = pair_make(like, out, q2, q2, pq, src137, nullptr, 4.8, 1, nullptr, 0, 0), t1 = pair_make(like, out, q3, nullptr, pq, src137, nullptr, 4.8, 1, nullptr, 0, 0);
        printf("  pair: another voxel size %s, a table 2x coarser %s, a table at the same size %s\n", odd ? "refused" : "ACCEPTED", t2 ? "REFUSED" : "accepted",
               t1 ? "refused" : "ACCEPTED");
        CHECK(odd && !t2 && t1);
    }
    snprintf(p, sizeof p, "%s/soft", pg);
    z = zarr_open(p, nullptr, 0);
    CHECK(z && zarr_shape(z)[0] == 160);
    zarr_close(z);
    free(sv); free(lk); free(got); free(cvg);
    nftw(d, xrm_cb, 16, FTW_DEPTH | FTW_PHYS);
    return 0;
}
ULTRA_TEST(carry);

// ultra: read a scroll in one streaming pass. See README.md for the derivation.
//
//   density rho(x)  ->  sheet wave psi = b + i q, phase 0 on the centre of a sheet            (local, linear)
//                   ->  counts: +1 for every sheet centre a lattice step passes going outward    (exact integers)
//                   ->  S: min sum a |grad S - counts - dir grad theta / 2 pi|^2                 (one sparse solve per z window)
//                   ->  each sheet voxel lands at canvas (U(k + dir theta / 2 pi), z), k = round(S - dir theta / 2 pi - phi / 2 pi)
//
// One scalar field S (turns along the sheet) is the whole geometry: W = S - dir theta / 2 pi is the number of sheets between
// the axis and a point, the sheet is where W steps, and S on the sheet is its unrolled angle. No meshes, no networks, no
// second visit to a voxel.
//
// cc -std=gnu2x -O3 -march=native -fopenmp -o ultra ultra.c -lm
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#define PI 3.14159265358979323846
#define DIE(...) do { fprintf(stderr, "ultra: " __VA_ARGS__); fprintf(stderr, "\n"); exit(1); } while (0)
static void *xalloc(size_t n) { void *p = calloc(n ? n : 1, 1); if (!p) DIE("out of memory (%zu bytes)", n); return p; }
static inline int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }
static double now(void) { return omp_get_wtime(); }

// ---------------------------------------------------------------- parameters
typedef struct {
    int X, Y, Z, bps;          // volume size, bytes per sample (1 or 2)
    int c;                     // cell size in voxels (the solve grid)
    int win;                   // z window in voxels (multiple of c)
    int halo;                  // z halo in voxels (multiple of c)
    float sheet;               // sheet thickness in voxels (sets the band-pass)
    float tau;                 // amplitude gate, as a fraction of the rms wave amplitude in papyrus
    int dir;                   // +1: radius grows with theta, -1: the other hand, 0: measure it
    int have_axis; double ax, ay;
    float px;                  // canvas columns per voxel of arc
    const char *gt;            // optional ground truth (synth), int16 k per voxel
} Par;

// ---------------------------------------------------------------- separable Gaussian, in place
static void blur_axis(float *v, int X, int Y, int Z, int axis, const float *k, int R) {
    int n = axis == 0 ? X : axis == 1 ? Y : Z;
    size_t st = axis == 0 ? 1 : axis == 1 ? (size_t)X : (size_t)X * Y;
    int n1 = axis == 0 ? Y : X, n2 = axis == 2 ? Y : Z;   // the two other loops
    #pragma omp parallel
    {
        float *buf = xalloc(sizeof(float) * (n + 2 * R));
        #pragma omp for collapse(2) schedule(static)
        for (int j = 0; j < n2; j++)
            for (int i = 0; i < n1; i++) {
                float *p = axis == 0 ? v + ((size_t)j * Y + i) * X : axis == 1 ? v + (size_t)j * X * Y + i : v + (size_t)j * X + i;
                for (int t = -R; t < n + R; t++) buf[t + R] = p[st * clampi(t, 0, n - 1)];
                for (int t = 0; t < n; t++) {
                    float s = 0;
                    for (int r = 0; r <= 2 * R; r++) s += k[r] * buf[t + r];
                    p[st * t] = s;
                }
            }
        free(buf);
    }
}
static void blur(float *v, int X, int Y, int Z, float sigma) {
    int R = (int)ceilf(3 * sigma);
    float k[2 * R + 1], s = 0;
    for (int i = -R; i <= R; i++) s += k[i + R] = expf(-0.5f * i * i / (sigma * sigma));
    for (int i = 0; i <= 2 * R; i++) k[i] /= s;
    for (int a = 0; a < 3; a++) blur_axis(v, X, Y, Z, a, k, R);
}

// ---------------------------------------------------------------- cells
typedef struct {
    int nx, ny, nz; size_t n;
    float *T[6], *E, *M;       // structure tensor of the band-pass, its energy, papyrus fraction
    float *nv[3];              // outward normal scaled by 1 / omega0 (the quadrature filter's gain)
    float *coh, *K[3], *A[3], *a, *S;   // K: sheets crossed along each axis, A: the same weighted by position in the cell
} Cells;
static Cells cells_new(int nx, int ny, int nz) {
    Cells C = {.nx = nx, .ny = ny, .nz = nz, .n = (size_t)nx * ny * nz};
    float **all[] = {&C.T[0], &C.T[1], &C.T[2], &C.T[3], &C.T[4], &C.T[5], &C.E, &C.M, &C.nv[0], &C.nv[1], &C.nv[2],
                     &C.coh, &C.K[0], &C.K[1], &C.K[2], &C.A[0], &C.A[1], &C.A[2], &C.a, &C.S};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) *all[i] = xalloc(sizeof(float) * C.n);
    return C;
}
static void cells_free(Cells *C) {
    float *all[] = {C->T[0], C->T[1], C->T[2], C->T[3], C->T[4], C->T[5], C->E, C->M, C->nv[0], C->nv[1], C->nv[2],
                    C->coh, C->K[0], C->K[1], C->K[2], C->A[0], C->A[1], C->A[2], C->a, C->S};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) free(all[i]);
}

// largest eigenpair of a symmetric 3x3 (Jacobi); returns the two largest eigenvalues
static void eig3(const double t[6], double v[3], double *l1, double *l2) {
    double a[3][3] = {{t[0], t[1], t[2]}, {t[1], t[3], t[4]}, {t[2], t[4], t[5]}}, q[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int sweep = 0; sweep < 8; sweep++)
        for (int p = 0; p < 2; p++)
            for (int r = p + 1; r < 3; r++) {
                if (fabs(a[p][r]) < 1e-30) continue;
                double th = 0.5 * atan2(2 * a[p][r], a[r][r] - a[p][p]), cs = cos(th), sn = sin(th);
                for (int k = 0; k < 3; k++) { double x = a[k][p], y = a[k][r]; a[k][p] = cs * x - sn * y; a[k][r] = sn * x + cs * y; }
                for (int k = 0; k < 3; k++) { double x = a[p][k], y = a[r][k]; a[p][k] = cs * x - sn * y; a[r][k] = sn * x + cs * y; }
                for (int k = 0; k < 3; k++) { double x = q[k][p], y = q[k][r]; q[k][p] = cs * x - sn * y; q[k][r] = sn * x + cs * y; }
            }
    int i1 = 0;
    for (int i = 1; i < 3; i++) if (a[i][i] > a[i1][i1]) i1 = i;
    *l1 = a[i1][i1]; *l2 = -1e300;
    for (int i = 0; i < 3; i++) if (i != i1 && a[i][i] > *l2) *l2 = a[i][i];
    for (int k = 0; k < 3; k++) v[k] = q[k][i1];
}

// trilinear lookup tables voxel -> cell centres
typedef struct { int *i0; float *w; } Lut;
static Lut lut_new(int n, int c, int nc) {
    Lut L = {xalloc(sizeof(int) * n), xalloc(sizeof(float) * n)};
    for (int i = 0; i < n; i++) {
        float f = (i + 0.5f) / c - 0.5f;
        f = f < 0 ? 0 : f > nc - 1 ? nc - 1 : f;
        int i0 = (int)f; if (i0 > nc - 2) i0 = nc - 2 < 0 ? 0 : nc - 2;
        L.i0[i] = i0; L.w[i] = nc > 1 ? f - i0 : 0;
    }
    return L;
}
static inline float tri(const float *f, const Cells *C, int ix, float wx, int iy, float wy, int iz, float wz) {
    int dx = C->nx > 1, dy = C->ny > 1 ? C->nx : 0; size_t dz = C->nz > 1 ? (size_t)C->nx * C->ny : 0;
    const float *p = f + ((size_t)iz * C->ny + iy) * C->nx + ix;
    float a = p[0] + wx * (p[dx] - p[0]), b = p[dy] + wx * (p[dy + dx] - p[dy]);
    float c = p[dz] + wx * (p[dz + dx] - p[dz]), d = p[dz + dy] + wx * (p[dz + dy + dx] - p[dz + dy]);
    a += wy * (b - a); c += wy * (d - c);
    return a + wz * (c - a);
}

// ---------------------------------------------------------------- the solve: min sum w_e (S_j - S_i - g_e)^2, some S fixed
static int solve(const Cells *C, float *const w[3], float *const g[3], const uint8_t *fix, float *S) {
    size_t n = C->n; int nx = C->nx, ny = C->ny, nz = C->nz;
    size_t st[3] = {1, (size_t)nx, (size_t)nx * ny};
    float *r = xalloc(4 * n * sizeof(float)), *p = r + n, *Ap = p + n, *dg = Ap + n;
    #define APPLY(out, in)                                                                              \
        _Pragma("omp parallel for schedule(static)")                                                    \
        for (int z = 0; z < nz; z++) for (int y = 0; y < ny; y++) for (int x = 0; x < nx; x++) {        \
            size_t i = ((size_t)z * ny + y) * nx + x; int q[3] = {x, y, z}, m[3] = {nx, ny, nz}; float s = 0; \
            for (int d = 0; d < 3; d++) {                                                               \
                if (q[d] + 1 < m[d]) s += w[d][i] * (in[i] - in[i + st[d]]);                            \
                if (q[d] > 0) s += w[d][i - st[d]] * (in[i] - in[i - st[d]]);                           \
            }                                                                                           \
            out[i] = s;                                                                                 \
        }
    // rhs - L S, and the diagonal
    APPLY(Ap, S)
    #pragma omp parallel for schedule(static)
    for (int z = 0; z < nz; z++) for (int y = 0; y < ny; y++) for (int x = 0; x < nx; x++) {
        size_t i = ((size_t)z * ny + y) * nx + x; int q[3] = {x, y, z}, m[3] = {nx, ny, nz}; float b = 0, d0 = 0;
        for (int d = 0; d < 3; d++) {
            if (q[d] + 1 < m[d]) { b -= w[d][i] * g[d][i]; d0 += w[d][i]; }
            if (q[d] > 0) { b += w[d][i - st[d]] * g[d][i - st[d]]; d0 += w[d][i - st[d]]; }
        }
        dg[i] = d0 > 0 ? d0 : 1; r[i] = fix[i] ? 0 : b - Ap[i];
    }
    double rz = 0, r0 = 0;
    for (size_t i = 0; i < n; i++) { p[i] = r[i] / dg[i]; rz += (double)r[i] * p[i]; }
    r0 = rz; int it = 0;
    for (; it < 20000 && rz > 1e-10 * r0 && rz > 0; it++) {
        APPLY(Ap, p)
        double pAp = 0;
        #pragma omp parallel for reduction(+ : pAp) schedule(static)
        for (size_t i = 0; i < n; i++) { if (fix[i]) Ap[i] = 0; pAp += (double)p[i] * Ap[i]; }
        if (pAp <= 0) break;
        float al = (float)(rz / pAp); double rz2 = 0;
        #pragma omp parallel for reduction(+ : rz2) schedule(static)
        for (size_t i = 0; i < n; i++) { S[i] += al * p[i]; r[i] -= al * Ap[i]; rz2 += (double)r[i] * r[i] / dg[i]; }
        float be = (float)(rz2 / rz); rz = rz2;
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++) p[i] = r[i] / dg[i] + be * p[i];
    }
    free(r);
    return it;
    #undef APPLY
}

// ---------------------------------------------------------------- output: float32 TIFF, rows appended as they are read
typedef struct { FILE *f; int W, H; } Tif;
static void tif_tag(FILE *f, int tag, int type, uint32_t val) {
    uint16_t h[2] = {(uint16_t)tag, (uint16_t)type}; uint32_t one = 1;
    fwrite(h, 2, 2, f); fwrite(&one, 4, 1, f);
    if (type == 3) { uint16_t v[2] = {(uint16_t)val, 0}; fwrite(v, 2, 2, f); } else fwrite(&val, 4, 1, f);
}
static Tif tif_open(const char *path, int W, int H, int bytes) {   // bytes 4: float32, 1: uint8
    if ((uint64_t)W * H * bytes > 0xfff00000u) DIE("%s: canvas %d x %d needs BigTIFF (not written yet)", path, W, H);
    Tif t = {fopen(path, "wb"), W, H};
    if (!t.f) DIE("cannot write %s", path);
    uint16_t n = 10; uint32_t off = 8, zero = 0;
    fwrite("II*\0", 1, 4, t.f); fwrite(&off, 4, 1, t.f); fwrite(&n, 2, 1, t.f);
    tif_tag(t.f, 256, 4, W); tif_tag(t.f, 257, 4, H); tif_tag(t.f, 258, 3, 8 * bytes); tif_tag(t.f, 259, 3, 1);
    tif_tag(t.f, 262, 3, 1); tif_tag(t.f, 273, 4, 8 + 2 + 12 * n + 4); tif_tag(t.f, 277, 3, 1); tif_tag(t.f, 278, 4, H);
    tif_tag(t.f, 279, 4, (uint32_t)W * H * bytes); tif_tag(t.f, 339, 3, bytes == 4 ? 3 : 1);
    fwrite(&zero, 4, 1, t.f);
    return t;
}

// ---------------------------------------------------------------- the pass
static const char *g_out;

typedef struct {
    Par P;
    FILE *in, *gt;
    int dir;
    double a0[2], a1[2];       // this window's axis: centre(z) = a0 + a1 * (z - zref)
    double zref;
    float *Sprev; int have_prev;
    double rfit[3], Smin, Smax; int W;   // canvas: mean radius r(S) = rfit . (1, S, S^2), column = px * (U(S) - U(Smin))
    Tif tin, tout, tn;
    float air;                 // papyrus / air threshold
    long hist[257], dropped, nsheet, npair, nswitch; double lock_re, lock_im, lock_a;
} Run;

static double Ufun(const Run *R, double S) { return 2 * PI * (R->rfit[0] * S + R->rfit[1] * S * S / 2 + R->rfit[2] * S * S * S / 3); }

static float otsu(const float *v, size_t n, float lo, float hi) {
    double h[256] = {0};
    for (size_t i = 0; i < n; i += 7) h[clampi((int)((v[i] - lo) / (hi - lo) * 255.99f), 0, 255)]++;
    double tot = 0, sum = 0, wb = 0, sb = 0, best = -1; int bi = 128;
    for (int i = 0; i < 256; i++) { tot += h[i]; sum += i * h[i]; }
    for (int i = 0; i < 256; i++) {
        wb += h[i]; sb += i * h[i];
        if (wb == 0 || wb == tot) continue;
        double mb = sb / wb, mf = (sum - sb) / (tot - wb), v2 = wb * (tot - wb) * (mb - mf) * (mb - mf);
        if (v2 > best) { best = v2; bi = i; }
    }
    return lo + (bi + 0.5f) / 256 * (hi - lo);
}

static void window(Run *R, int z0) {
    const Par *P = &R->P;
    int X = P->X, Y = P->Y, c = P->c, H = P->halo, Zb = P->win + 2 * H, zoff = z0 - H;
    size_t XY = (size_t)X * Y, N = XY * Zb;
    double t0 = now();
    float *rho = xalloc(N * sizeof(float)), *b = xalloc(N * sizeof(float)), *q = xalloc(N * sizeof(float));

    // read the block (edge slices replicated)
    {
        void *raw = xalloc(XY * P->bps);
        for (int z = 0; z < Zb; z++) {
            int gz = clampi(zoff + z, 0, P->Z - 1);
            if (fseeko(R->in, (off_t)gz * XY * P->bps, SEEK_SET) || fread(raw, P->bps, XY, R->in) != XY) DIE("read failed at slice %d", gz);
            float *d = rho + XY * z;
            if (P->bps == 1) for (size_t i = 0; i < XY; i++) d[i] = ((uint8_t *)raw)[i];
            else for (size_t i = 0; i < XY; i++) d[i] = ((uint16_t *)raw)[i];
        }
        free(raw);
    }
    if (z0 == 0) {
        float lo = 1e30f, hi = -1e30f;
        for (size_t i = 0; i < N; i += 7) { if (rho[i] < lo) lo = rho[i]; if (rho[i] > hi) hi = rho[i]; }
        R->air = otsu(rho, N, lo, hi + 1e-6f);
    }

    // 1. band-pass: the even part of the sheet wave (a ridge of the sheet's thickness -> one positive lobe)
    float sg = P->sheet / 3;
    memcpy(b, rho, N * sizeof(float)); blur(b, X, Y, Zb, sg);
    memcpy(q, rho, N * sizeof(float)); blur(q, X, Y, Zb, 1.6f * sg);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; i++) b[i] -= q[i];

    // 2. cells: structure tensor, energy, papyrus fraction
    Cells C = cells_new((X + c - 1) / c, (Y + c - 1) / c, Zb / c);
    #define GRAD(f, g) do {                                                                             \
        int xm = x > 0 ? x - 1 : x, xp = x < X - 1 ? x + 1 : x, ym = y > 0 ? y - 1 : y, yp = y < Y - 1 ? y + 1 : y; \
        int zm = z > 0 ? z - 1 : z, zp = z < Zb - 1 ? z + 1 : z;                                        \
        g[0] = (f[XY * z + (size_t)y * X + xp] - f[XY * z + (size_t)y * X + xm]) / (xp - xm);           \
        g[1] = (f[XY * z + (size_t)yp * X + x] - f[XY * z + (size_t)ym * X + x]) / (yp - ym);           \
        g[2] = (f[XY * zp + (size_t)y * X + x] - f[XY * zm + (size_t)y * X + x]) / (zp - zm);           \
    } while (0)
    #pragma omp parallel for schedule(static)
    for (int cz = 0; cz < C.nz; cz++)
        for (int z = cz * c; z < (cz + 1) * c; z++) for (int y = 0; y < Y; y++) for (int x = 0; x < X; x++) {
            size_t i = XY * z + (size_t)y * X + x, ci = ((size_t)cz * C.ny + y / c) * C.nx + x / c; float g[3];
            GRAD(b, g);
            C.T[0][ci] += g[0] * g[0]; C.T[1][ci] += g[0] * g[1]; C.T[2][ci] += g[0] * g[2];
            C.T[3][ci] += g[1] * g[1]; C.T[4][ci] += g[1] * g[2]; C.T[5][ci] += g[2] * g[2];
            C.E[ci] += b[i] * b[i]; C.M[ci] += rho[i] > R->air; C.a[ci] += 1;      // a: voxel count for now
        }
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < C.n; i++) {
        double t[6] = {C.T[0][i], C.T[1][i], C.T[2][i], C.T[3][i], C.T[4][i], C.T[5][i]}, v[3], l1, l2;
        eig3(t, v, &l1, &l2);
        C.M[i] /= C.a[i];
        C.coh[i] = l1 > 0 ? (float)((l1 - l2) / (l1 + l2 + 1e-30)) : 0;
        float sc = l1 > 0 ? (float)sqrt(C.E[i] / l1) : 0;     // 1 / omega0: equal energy in both quadratures
        for (int k = 0; k < 3; k++) C.nv[k][i] = (float)v[k] * sc;
    }

    // 3. axis: the line the sheet normals point at (least squares, linear in z)
    double zc = z0 + 0.5 * P->win;
    if (P->have_axis) { R->a0[0] = P->ax; R->a0[1] = P->ay; R->a1[0] = R->a1[1] = 0; R->zref = 0; }
    else {
        double A[4][5] = {{0}};
        for (int cz = 0; cz < C.nz; cz++) for (int cy = 0; cy < C.ny; cy++) for (int cx = 0; cx < C.nx; cx++) {
            size_t i = ((size_t)cz * C.ny + cy) * C.nx + cx;
            if (C.M[i] < 0.2f || C.coh[i] < 0.5f) continue;
            double nx_ = C.nv[0][i], ny_ = C.nv[1][i], nn = nx_ * nx_ + ny_ * ny_;
            if (nn <= 0) continue;
            double wgt = C.coh[i], px = (cx + 0.5) * c, py = (cy + 0.5) * c, ze = zoff + (cz + 0.5) * c - zc;
            double Pm[2][2] = {{1 - nx_ * nx_ / nn, -nx_ * ny_ / nn}, {-nx_ * ny_ / nn, 1 - ny_ * ny_ / nn}};   // off-line part
            double J[4] = {1, 0, ze, 0}, Jy[4] = {0, 1, 0, ze};
            for (int r = 0; r < 4; r++) {
                double jr[2] = {Pm[0][0] * J[r] + Pm[0][1] * Jy[r], Pm[1][0] * J[r] + Pm[1][1] * Jy[r]};
                for (int s = 0; s < 4; s++) A[r][s] += wgt * (jr[0] * J[s] + jr[1] * Jy[s]);
                A[r][4] += wgt * (jr[0] * px + jr[1] * py);
            }
        }
        for (int i = 0; i < 4; i++) A[i][i] += 1e-9 * (A[0][0] + A[1][1]) * (i < 2 ? 1 : 1e4) + 1e-30;
        for (int i = 0; i < 4; i++) {
            int pv = i;
            for (int r = i + 1; r < 4; r++) if (fabs(A[r][i]) > fabs(A[pv][i])) pv = r;
            for (int k = 0; k < 5; k++) { double t = A[i][k]; A[i][k] = A[pv][k]; A[pv][k] = t; }
            for (int r = 0; r < 4; r++) if (r != i) { double f = A[r][i] / A[i][i]; for (int k = i; k < 5; k++) A[r][k] -= f * A[i][k]; }
        }
        double f0[2] = {A[0][4] / A[0][0], A[1][4] / A[1][1]}, f1[2] = {A[2][4] / A[2][2], A[3][4] / A[3][3]};
        if (!R->have_prev) { R->a0[0] = f0[0]; R->a0[1] = f0[1]; R->a1[0] = f1[0]; R->a1[1] = f1[1]; R->zref = zc; }
        else for (int k = 0; k < 2; k++) {       // continuous: from the last window's end point to this fit's end point
            double e = R->a0[k] + R->a1[k] * (z0 - R->zref), f = f0[k] + f1[k] * 0.5 * P->win;
            R->a0[k] = e; R->a1[k] = (f - e) / P->win;
        }
        if (R->have_prev) R->zref = z0;
    }
    #define AXIS(zg, k) (R->a0[k] + R->a1[k] * ((zg) - R->zref))
    float *th = xalloc(C.n * sizeof(float)), *rad = xalloc(C.n * sizeof(float));
    #pragma omp parallel for schedule(static)
    for (int cz = 0; cz < C.nz; cz++) for (int cy = 0; cy < C.ny; cy++) for (int cx = 0; cx < C.nx; cx++) {
        size_t i = ((size_t)cz * C.ny + cy) * C.nx + cx; double zg = zoff + (cz + 0.5) * c - 0.5;
        double dx = (cx + 0.5) * c - 0.5 - AXIS(zg, 0), dy = (cy + 0.5) * c - 0.5 - AXIS(zg, 1);
        th[i] = (float)atan2(dy, dx); rad[i] = (float)hypot(dx, dy);
        if (C.nv[0][i] * dx + C.nv[1][i] * dy < 0) for (int k = 0; k < 3; k++) C.nv[k][i] = -C.nv[k][i];   // outward
    }

    // 4. the odd part: q = -(n / omega0) . grad b, so psi = b + i q turns once per sheet, phase 0 on the sheet centre
    Lut Lx = lut_new(X, c, C.nx), Ly = lut_new(Y, c, C.ny), Lz = lut_new(Zb, c, C.nz);
    double sA = 0, nA = 0;
    #pragma omp parallel for schedule(static) reduction(+ : sA, nA)
    for (int z = 0; z < Zb; z++) for (int y = 0; y < Y; y++) for (int x = 0; x < X; x++) {
        size_t i = XY * z + (size_t)y * X + x; float g[3];
        GRAD(b, g);
        float m0 = tri(C.nv[0], &C, Lx.i0[x], Lx.w[x], Ly.i0[y], Ly.w[y], Lz.i0[z], Lz.w[z]);
        float m1 = tri(C.nv[1], &C, Lx.i0[x], Lx.w[x], Ly.i0[y], Ly.w[y], Lz.i0[z], Lz.w[z]);
        float m2 = tri(C.nv[2], &C, Lx.i0[x], Lx.w[x], Ly.i0[y], Ly.w[y], Lz.i0[z], Lz.w[z]);
        q[i] = -(m0 * g[0] + m1 * g[1] + m2 * g[2]);
        if (rho[i] > R->air) { sA += b[i] * b[i] + q[i] * q[i]; nA++; }
    }
    float thr2 = P->tau * P->tau * (float)(sA / (nA + 1));

    // 5. wavevector: count the sheets. Along a lattice step the phase passes 0 (the sheet centre) upward: +1, downward: -1.
    //    Summed over a cell this is the net number of sheets crossed per voxel, an exact integer count with no filter gain in it.
    #pragma omp parallel for schedule(static)
    for (int cz = 0; cz < C.nz; cz++)
        for (int z = cz * c; z < (cz + 1) * c; z++) for (int y = 0; y < Y; y++) for (int x = 0; x < X; x++) {
            size_t i = XY * z + (size_t)y * X + x, ci = ((size_t)cz * C.ny + y / c) * C.nx + x / c;
            float b0 = b[i], q0 = q[i];
            if (b0 <= 0 || b0 * b0 + q0 * q0 < thr2) continue;
            size_t st[3] = {1, (size_t)X, XY}; int ok[3] = {x + 1 < X, y + 1 < Y, z + 1 < Zb};
            for (int d = 0; d < 3; d++) {
                if (!ok[d]) continue;
                float b1 = b[i + st[d]], q1 = q[i + st[d]];
                if (b1 <= 0 || b1 * b1 + q1 * q1 < thr2) continue;
                int s = (q0 < 0 && q1 >= 0) - (q0 >= 0 && q1 < 0), o[3] = {x % c, y % c, z % c};
                C.K[d][ci] += s; C.A[d][ci] += s * (o[d] + 1);
            }
        }

    // 6. the hand: a spiral is a stack of rings with one dislocation; the circulation of kappa around the axis is -dir
    double circ = 0, ncirc = 0;
    for (size_t i = 0; i < C.n; i++) {
        if (rad[i] < 4 * c) continue;
        circ += 2 * PI * rad[i] * (-sinf(th[i]) * C.K[0][i] + cosf(th[i]) * C.K[1][i]) / ((double)c * c * c); ncirc++;
    }
    circ /= ncirc + 1e-30;
    if (!R->dir) {
        double ax = AXIS(zc, 0), ay = AXIS(zc, 1);
        if (P->dir) R->dir = P->dir;
        else if (ax < 0 || ay < 0 || ax >= X || ay >= Y) { R->dir = 1; fprintf(stderr, "DEFAULTED: the axis is outside the volume, the hand cannot be measured; using --dir +1\n"); }
        else R->dir = circ < 0 ? 1 : -1;
    }
    int dir = R->dir;

    // 7. S on the cells. A cell is trusted unless it holds papyrus the wave does not explain.
    float *w[3], *g[3]; uint8_t *fix = xalloc(C.n);
    for (int d = 0; d < 3; d++) { w[d] = xalloc(C.n * sizeof(float)); g[d] = xalloc(C.n * sizeof(float)); }
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < C.n; i++) {
        float a = 1 - C.M[i] * (1 - C.coh[i]);
        C.a[i] = rad[i] < 2 * c || a < 0.02f ? 0.02f : a;
    }
    size_t st[3] = {1, (size_t)C.nx, (size_t)C.nx * C.ny};
    #pragma omp parallel for schedule(static)
    for (int cz = 0; cz < C.nz; cz++) for (int cy = 0; cy < C.ny; cy++) for (int cx = 0; cx < C.nx; cx++) {
        size_t i = ((size_t)cz * C.ny + cy) * C.nx + cx; int qv[3] = {cx, cy, cz}, m[3] = {C.nx, C.ny, C.nz};
        for (int d = 0; d < 3; d++) {
            if (qv[d] + 1 >= m[d]) continue;
            size_t j = i + st[d]; float dth = th[j] - th[i];
            dth -= (float)(2 * PI) * roundf(dth / (float)(2 * PI));
            w[d][i] = 0.5f * (C.a[i] + C.a[j]);
            g[d][i] = (C.A[d][i] + c * C.K[d][j] - C.A[d][j]) / ((float)c * c * c) + dir * dth / (float)(2 * PI);   // exact difference of the cell means
        }
    }
    int nfix = 0;
    if (R->have_prev) {       // the cells the last window already used are final; the rest start from its halo
        int sh = P->win / c, hl = H / c;
        for (int cz = 0; cz < C.nz; cz++) for (size_t k = 0; k < st[2]; k++) {
            int pz = cz + sh; size_t i = cz * st[2] + k;
            C.S[i] = R->Sprev[(pz < C.nz ? pz : C.nz - 1) * st[2] + k];
            if (cz < hl) { fix[i] = 1; nfix++; }
        }
    }
    double t1 = now();
    int its = solve(&C, w, g, fix, C.S);
    double t2 = now(), misfit = 0, nmis = 0;      // how far the counts are from being the gradient of anything (0: consistent)
    #pragma omp parallel for schedule(static) reduction(+ : misfit, nmis)
    for (int cz = 0; cz < C.nz; cz++) for (int cy = 0; cy < C.ny; cy++) for (int cx = 0; cx < C.nx; cx++) {
        size_t i = ((size_t)cz * C.ny + cy) * C.nx + cx; int qv[3] = {cx, cy, cz}, m[3] = {C.nx, C.ny, C.nz};
        for (int d = 0; d < 3; d++) {
            if (qv[d] + 1 >= m[d] || C.M[i] < 0.2f || C.M[i + st[d]] < 0.2f) continue;
            misfit += fabsf(C.S[i + st[d]] - C.S[i] - g[d][i]); nmis++;
        }
    }
    misfit /= nmis + 1e-30;

    // 8. gauge (first window): one constant puts W on the phase, W = phi / 2 pi (mod 1) on the sheets
    double lre = 0, lim = 0, la = 0;
    #pragma omp parallel for schedule(static) reduction(+ : lre, lim, la)
    for (int z = H; z < H + P->win; z++) {
        double zg = zoff + z, ax = AXIS(zg, 0), ay = AXIS(zg, 1);
        for (int y = 0; y < Y; y += 2) for (int x = 0; x < X; x += 2) {
            size_t i = XY * z + (size_t)y * X + x; float A2 = b[i] * b[i] + q[i] * q[i];
            if (A2 < thr2 || b[i] <= 0) continue;
            float t = atan2f(y - ay, x - ax); if (t < 0) t += 2 * PI;
            float Wc = tri(C.S, &C, Lx.i0[x], Lx.w[x], Ly.i0[y], Ly.w[y], Lz.i0[z], Lz.w[z]) - dir * t / (float)(2 * PI);
            float e = atan2f(q[i], b[i]) - (float)(2 * PI) * Wc;
            lre += A2 * cosf(e); lim += A2 * sinf(e); la += A2;
        }
    }
    if (!R->have_prev) {
        float d = (float)(atan2(lim, lre) / (2 * PI));
        for (size_t i = 0; i < C.n; i++) C.S[i] += d;
        double r = hypot(lre, lim); lre = r; lim = 0;
    }
    R->lock_re += lre; R->lock_im += lim; R->lock_a += la;

    // 9. canvas (first window): mean radius as a function of S gives arclength columns
    if (!R->have_prev) {
        double A[3][4] = {{0}}, smin = 1e30, smax = -1e30;
        for (size_t i = 0; i < C.n; i++) {
            if (C.M[i] < 0.2f || C.coh[i] < 0.5f) continue;
            double s = C.S[i], v[3] = {1, s, s * s};
            for (int r = 0; r < 3; r++) { for (int k = 0; k < 3; k++) A[r][k] += v[r] * v[k]; A[r][3] += v[r] * rad[i]; }
            if (s < smin) smin = s;
            if (s > smax) smax = s;
        }
        if (smax < smin) DIE("no sheets found (try --sheet / --tau)");
        for (int i = 0; i < 3; i++) {
            for (int r = 0; r < 3; r++) if (r != i) { double f = A[r][i] / (A[i][i] + 1e-30); for (int k = i; k < 4; k++) A[r][k] -= f * A[i][k]; }
        }
        for (int i = 0; i < 3; i++) R->rfit[i] = A[i][3] / (A[i][i] + 1e-30);
        R->Smin = smin - 1.5; R->Smax = smax + 1.5;
        int bad = 0;
        for (int k = 0; k <= 64; k++) { double s = R->Smin + (R->Smax - R->Smin) * k / 64; if (R->rfit[0] + R->rfit[1] * s + R->rfit[2] * s * s < 1) bad = 1; }
        if (bad) {            // DEFAULTED: constant columns per turn at the largest radius
            float rm = 0; for (size_t i = 0; i < C.n; i++) if (C.M[i] > 0.2f && rad[i] > rm) rm = rad[i];
            fprintf(stderr, "DEFAULTED: r(S) fit not positive on [%.1f, %.1f]; constant %.0f columns per turn\n", R->Smin, R->Smax, 2 * PI * rm * P->px);
            R->rfit[0] = rm; R->rfit[1] = R->rfit[2] = 0;
        }
        R->W = (int)ceil(P->px * (Ufun(R, R->Smax) - Ufun(R, R->Smin))) + 2;
    }

    // 10. splat: each sheet voxel of the window goes to its canvas pixel, once
    if (!R->tin.f) {
        char path[4096];
        snprintf(path, sizeof path, "%s.in.tif", g_out); R->tin = tif_open(path, R->W, P->Z, 4);
        snprintf(path, sizeof path, "%s.out.tif", g_out); R->tout = tif_open(path, R->W, P->Z, 4);
        snprintf(path, sizeof path, "%s.n.tif", g_out); R->tn = tif_open(path, R->W, P->Z, 4);
    }
    int nrow = P->win < P->Z - z0 ? P->win : P->Z - z0, Wc_ = R->W;
    float *cv = xalloc((size_t)4 * Wc_ * nrow * sizeof(float));     // per row: sum in, n in, sum out, n out
    int16_t *gt = nullptr;
    if (R->gt) {
        gt = xalloc(XY * nrow * 2);
        if (fseeko(R->gt, (off_t)z0 * XY * 2, SEEK_SET) || fread(gt, 2, XY * nrow, R->gt) != XY * nrow) DIE("gt read failed");
    }
    uint8_t *qc = !R->have_prev ? xalloc(XY) : nullptr; int qz = H + nrow / 2;   // QC: one cross-section painted by sheet index
    double U0 = Ufun(R, R->Smin); long dropped = 0, nsheet = 0, npair = 0, nswitch = 0, hist[257] = {0};
    #pragma omp parallel for schedule(dynamic, 1) reduction(+ : dropped, nsheet, npair, nswitch, hist[:257])
    for (int z = H; z < H + nrow; z++) {
        double zg = zoff + z, ax = AXIS(zg, 0), ay = AXIS(zg, 1);
        float *row = cv + (size_t)4 * Wc_ * (z - H);
        int *kk = malloc(XY * sizeof(int));                          // this slice's sheet index, for the switch count
        if (!kk) DIE("out of memory");
        for (int y = 0; y < Y; y++) for (int x = 0; x < X; x++) {
            kk[(size_t)y * X + x] = INT32_MIN;
            size_t i = XY * z + (size_t)y * X + x; float b0 = b[i], q0 = q[i];
            if (b0 <= 0 || b0 * b0 + q0 * q0 < thr2) continue;       // |phi| < pi / 2: between the two faces
            float ph = atan2f(q0, b0) / (float)(2 * PI);
            float t = atan2f(y - ay, x - ax); if (t < 0) t += 2 * PI;
            float tt = dir * t / (float)(2 * PI);
            float Sx = tri(C.S, &C, Lx.i0[x], Lx.w[x], Ly.i0[y], Ly.w[y], Lz.i0[z], Lz.w[z]);
            int k = (int)lrintf(Sx - tt - ph);
            kk[(size_t)y * X + x] = k;
            // neighbours along a sheet carry the same index (the pair across the theta = 0 cut is skipped)
            if (x > 0 && kk[(size_t)y * X + x - 1] != INT32_MIN) { npair++; nswitch += kk[(size_t)y * X + x - 1] != k; }
            if (y > 0 && kk[(size_t)(y - 1) * X + x] != INT32_MIN && !(x > ax && y - 1 < ay && y >= ay)) { npair++; nswitch += kk[(size_t)(y - 1) * X + x] != k; }
            if (qc && z == qz) qc[(size_t)y * X + x] = (uint8_t)(48 + 29 * (((k % 8) + 8) % 8));
            if (gt) { int kg = gt[XY * (z - H) + (size_t)y * X + x]; if (kg != -32768) hist[clampi(k - kg + 128, 0, 256)]++; }
            double col = P->px * (Ufun(R, (double)k + tt) - U0);
            nsheet++;
            if (col < 0 || col >= Wc_ - 1) { dropped++; continue; }
            int c0 = (int)col; float f = (float)(col - c0); float *p = row + 4 * (size_t)c0 + (ph < 0 ? 0 : 2);
            p[0] += (1 - f) * rho[i]; p[1] += 1 - f; p[4] += f * rho[i]; p[5] += f;
        }
        free(kk);
    }
    if (qc) {
        char path[4096]; snprintf(path, sizeof path, "%s.qc.tif", g_out);
        Tif t = tif_open(path, X, Y, 1); fwrite(qc, 1, XY, t.f); fclose(t.f); free(qc);
    }
    R->dropped += dropped; R->nsheet += nsheet; R->npair += npair; R->nswitch += nswitch;
    for (int k = 0; k < 257; k++) R->hist[k] += hist[k];
    {
        float *o = xalloc((size_t)3 * Wc_ * sizeof(float));
        for (int r = 0; r < nrow; r++) {
            float *row = cv + (size_t)4 * Wc_ * r;
            for (int xk = 0; xk < Wc_; xk++) {
                o[xk] = row[4 * xk + 1] > 0 ? row[4 * xk] / row[4 * xk + 1] : 0;
                o[Wc_ + xk] = row[4 * xk + 3] > 0 ? row[4 * xk + 2] / row[4 * xk + 3] : 0;
                o[2 * Wc_ + xk] = row[4 * xk + 1] + row[4 * xk + 3];
            }
            fwrite(o, 4, Wc_, R->tin.f); fwrite(o + Wc_, 4, Wc_, R->tout.f); fwrite(o + 2 * Wc_, 4, Wc_, R->tn.f);
        }
        free(o);
    }
    double t3 = now();
    fprintf(stderr, "z %5d..%5d  axis %.1f,%.1f  dir %+d (circulation %+.2f)  solve %d its %zu cells (%d fixed)  lock %.3f  misfit %.3f  %.1f Mvox/s (solve %.0f%%)\n",
            z0, z0 + nrow, AXIS(zc, 0), AXIS(zc, 1), dir, circ, its, C.n, nfix, hypot(lre, lim) / (la + 1e-30), misfit,
            XY * nrow / (t3 - t0) / 1e6, 100 * (t2 - t1) / (t3 - t0));

    free(R->Sprev); R->Sprev = C.S; C.S = nullptr; R->have_prev = 1;
    cells_free(&C); free(th); free(rad); free(fix); free(cv); free(gt);
    for (int d = 0; d < 3; d++) { free(w[d]); free(g[d]); }
    free(Lx.i0); free(Lx.w); free(Ly.i0); free(Ly.w); free(Lz.i0); free(Lz.w);
    free(rho); free(b); free(q);
    #undef GRAD
    #undef AXIS
}
static int cmp(const void *a, const void *b) { float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }

// 8-bit preview of a float canvas: 1st..99th percentile of the covered pixels
static void preview(const char *src, const char *dst, int W, int H) {
    FILE *f = fopen(src, "rb"); if (!f) DIE("cannot reopen %s", src);
    size_t n = (size_t)W * H; float *v = xalloc(n * sizeof(float));
    fseek(f, 8 + 2 + 120 + 4, SEEK_SET);
    if (fread(v, 4, n, f) != n) DIE("short read %s", src);
    fclose(f);
    size_t m = 0, stp = n / 2000000 + 1; float *s = xalloc((n / stp + 1) * sizeof(float));
    for (size_t i = 0; i < n; i += stp) if (v[i] > 0) s[m++] = v[i];
    float lo = 0, hi = 1;
    if (m) { qsort(s, m, sizeof(float), cmp); lo = s[m / 100]; hi = s[m - 1 - m / 100]; }
    Tif t = tif_open(dst, W, H, 1); uint8_t *o = xalloc(W);
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) { float u = v[(size_t)y * W + x]; o[x] = u > 0 ? (uint8_t)clampi((int)(1 + 254 * (u - lo) / (hi - lo + 1e-9f)), 1, 255) : 0; }
        fwrite(o, 1, W, t.f);
    }
    fclose(t.f); free(v); free(s); free(o);
}

// ---------------------------------------------------------------- synthetic scroll with known sheet index and written text
static inline uint32_t hash3(uint32_t x, uint32_t y, uint32_t z, uint32_t s) {
    uint32_t h = x * 0x9E3779B1u ^ y * 0x85EBCA77u ^ z * 0xC2B2AE3Du ^ s * 0x27D4EB2Fu;
    h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
    return h;
}
static const char *font_chars = "ACDELORSTU ";
static const uint8_t font[][7] = {
    {14, 17, 17, 31, 17, 17, 17}, {14, 17, 16, 16, 16, 17, 14}, {30, 17, 17, 17, 17, 17, 30}, {31, 16, 16, 30, 16, 16, 31},
    {16, 16, 16, 16, 16, 16, 31}, {14, 17, 17, 17, 17, 17, 14}, {30, 17, 17, 30, 20, 18, 17}, {15, 16, 16, 14, 1, 1, 30},
    {31, 4, 4, 4, 4, 4, 4},       {17, 17, 17, 17, 17, 17, 14}, {0, 0, 0, 0, 0, 0, 0}};
static void synth(const char *path, int N, int NZ, int dir, uint32_t seed, float noise) {
    const char *text = "ULTRA READS SCROLLS  ";
    int tl = (int)strlen(text), gp = 4;
    float p = 14, thick = 5;
    char gpath[4096]; snprintf(gpath, sizeof gpath, "%s.gt", path);
    FILE *f = fopen(path, "wb"), *fg = fopen(gpath, "wb");
    if (!f || !fg) DIE("cannot write %s", path);
    uint8_t *sl = xalloc((size_t)N * N); int16_t *gs = xalloc((size_t)N * N * 2);
    for (int z = 0; z < NZ; z++) {
        double cx = N * 0.5 + 3 + 0.04 * z, cy = N * 0.5 - 2 - 0.03 * z;
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
            double dx = x - cx, dy = y - cy, r = hypot(dx, dy), t = atan2(dy, dx); if (t < 0) t += 2 * PI;
            double def = 1 + 0.08 * cos(2 * t + 0.5) + 0.04 * cos(3 * t + z / 40.0), r2 = r * def;
            double h = r2 + 0.15 * p * sin(r2 / 11.0), S = h / p, Wt = S - dir * t / (2 * PI);
            double k = round(Wt), fr = Wt - k, hw = thick / (2 * p) * def * (1 + 0.15 * p / 11.0 * cos(r2 / 11.0));
            float v = 40; int16_t gk = -32768;
            if (S > 2.5 && r2 < N * 0.47 && fabs(fr) < hw * 1.25) {
                double e = (hw * 1.25 - fabs(fr)) / (hw * 0.5); if (e > 1) e = 1;         // soft faces
                double Ss = k + dir * t / (2 * PI), u = PI * p * Ss * Ss;                   // arclength on the ideal spiral
                double tex = fr < 0 ? sin(2 * PI * z / 9.0 + 0.3 * sin(u / 30)) : sin(2 * PI * u / 9.0);   // two fibre layers
                double pap = 150 + 12 * tex;
                int cu = (int)floor(u / gp), rz = z / gp, line = rz / 10, prow = rz % 10 - 1, pc = cu % 6;
                int li = (cu / 6 + 7 * line) % tl; const char *fc = strchr(font_chars, text[li]);
                int ink = fc && prow >= 0 && prow < 7 && pc < 5 && (font[fc - font_chars][prow] >> (4 - pc) & 1);
                if (ink && fr < -0.1 * hw) pap += 45;                                       // ink soaks the inner face
                v = 40 + (float)((pap - 40) * e);
                if (fabs(fr) < hw) gk = (int16_t)k;
            }
            float nz_ = 0;
            for (int j = 0; j < 4; j++) nz_ += (hash3(x, y, z, seed + j) >> 8) * (1.0f / 16777216) - 0.5f;
            v += noise * nz_ * 1.732f;
            sl[(size_t)y * N + x] = (uint8_t)clampi((int)(v + 0.5f), 0, 255); gs[(size_t)y * N + x] = gk;
        }
        fwrite(sl, 1, (size_t)N * N, f); fwrite(gs, 2, (size_t)N * N, fg);
    }
    fclose(f); fclose(fg);
    fprintf(stderr, "synth: %s %d x %d x %d u8, hand %+d, pitch %.0f, sheet %.0f voxels; truth in %s\n", path, N, N, NZ, dir, p, thick, gpath);
}

// ---------------------------------------------------------------- main
static const char *opt(int argc, char **argv, const char *name, const char *def) {
    for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], name)) return argv[i + 1];
    return def;
}
int main(int argc, char **argv) {
    if (argc >= 5 && !strcmp(argv[1], "synth")) {
        synth(argv[2], atoi(argv[3]), atoi(argv[4]), atoi(opt(argc, argv, "--dir", "1")), (uint32_t)atoi(opt(argc, argv, "--seed", "1")),
              (float)atof(opt(argc, argv, "--noise", "12")));
        return 0;
    }
    if (argc < 7 || strcmp(argv[1], "read")) {
        fprintf(stderr,
            "ultra read VOL.raw NX NY NZ OUT [options]     one pass: CT volume -> unrolled sheet\n"
            "    VOL.raw: NZ slices of NY x NX, uint8 (or --u16 1), z along the scroll axis\n"
            "    OUT.in.tif / OUT.out.tif: mean density of the sheet half facing the axis / facing away (float32)\n"
            "    OUT.n.tif: sheet voxels per pixel;  OUT.tif: 8-bit preview of OUT.in.tif\n"
            "    OUT.qc.tif: one cross-section, sheet voxels painted by wrap index\n"
            "    --sheet T    sheet thickness in voxels (5)        --cell C     solve cell in voxels (8)\n"
            "    --win Z      z window in voxels (64)              --halo H     z halo in voxels (16)\n"
            "    --tau F      wave amplitude gate (0.4)            --dir D      hand +1 / -1 (measured)\n"
            "    --axis X,Y   axis position (measured)             --px F       canvas columns per voxel of arc (1)\n"
            "    --gt FILE    int16 sheet index per voxel: prints the share of sheet voxels on the right sheet\n"
            "ultra synth VOL.raw N NZ [--dir D] [--seed S] [--noise SD]     a synthetic scroll with text, truth in VOL.raw.gt\n");
        return 2;
    }
    Run R = {0}; Par *P = &R.P;
    P->X = atoi(argv[3]); P->Y = atoi(argv[4]); P->Z = atoi(argv[5]); g_out = argv[6];
    P->bps = atoi(opt(argc, argv, "--u16", "0")) ? 2 : 1;
    P->c = atoi(opt(argc, argv, "--cell", "8")); P->win = atoi(opt(argc, argv, "--win", "64")); P->halo = atoi(opt(argc, argv, "--halo", "16"));
    P->sheet = (float)atof(opt(argc, argv, "--sheet", "5")); P->tau = (float)atof(opt(argc, argv, "--tau", "0.4"));
    P->dir = atoi(opt(argc, argv, "--dir", "0")); P->px = (float)atof(opt(argc, argv, "--px", "1"));
    const char *ax = opt(argc, argv, "--axis", nullptr);
    if (ax && sscanf(ax, "%lf,%lf", &P->ax, &P->ay) == 2) P->have_axis = 1;
    if (P->X < 2 * P->c || P->Y < 2 * P->c || P->Z < 1 || P->c < 2) DIE("bad size");
    if (P->win % P->c || P->halo % P->c || P->halo < P->c) DIE("--win and --halo must be multiples of --cell, halo >= cell");
    if (P->halo < (int)ceilf(3 * 1.6f * P->sheet / 3) + 1) DIE("--halo %d is below the filter support %d", P->halo, (int)ceilf(1.6f * P->sheet) + 1);
    R.in = fopen(argv[2], "rb"); if (!R.in) DIE("cannot open %s", argv[2]);
    const char *gt = opt(argc, argv, "--gt", nullptr);
    if (gt && !(R.gt = fopen(gt, "rb"))) DIE("cannot open %s", gt);

    double t0 = now();
    for (int z0 = 0; z0 < P->Z; z0 += P->win) window(&R, z0);
    fclose(R.tin.f); fclose(R.tout.f); fclose(R.tn.f);
    char a[4096], b[4096];
    snprintf(a, sizeof a, "%s.in.tif", g_out); snprintf(b, sizeof b, "%s.tif", g_out); preview(a, b, R.W, P->Z);
    double dt = now() - t0;
    fprintf(stderr, "canvas %d x %d (S %.1f..%.1f turns)  %.1f Mvox/s overall  phase lock %.3f  sheet voxels %ld, off canvas %ld\n"
                    "index changes along a sheet: %.5f of %ld neighbour pairs\n",
            R.W, P->Z, R.Smin, R.Smax, (double)P->X * P->Y * P->Z / dt / 1e6, hypot(R.lock_re, R.lock_im) / (R.lock_a + 1e-30), R.nsheet, R.dropped,
            (double)R.nswitch / (R.npair + 1e-30), R.npair);
    if (R.gt) {
        long tot = 0, best = 0; int bi = 0;
        for (int k = 0; k < 257; k++) { tot += R.hist[k]; if (R.hist[k] > best) { best = R.hist[k]; bi = k; } }
        printf("right sheet: %.4f of %ld truth sheet voxels (offset %+d; one off: %.4f)\n", (double)best / (tot + 1e-30), tot, bi - 128,
               (double)((bi > 0 ? R.hist[bi - 1] : 0) + (bi < 256 ? R.hist[bi + 1] : 0)) / (tot + 1e-30));
    }
    return 0;
}

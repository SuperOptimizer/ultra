/* Derived geometric targets and their loss (ssl_geom.h): the CPU reference, which defines every formula; ssl_geom.cu is the device path. */
#include "ssl_geom_k.h"
#include "ssl_geom_f.h"
#include "ultra.h"
#include "ref.h"
#include "fp.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>


/* ---- small pieces shared in spirit with the kernels ---- */

/* Gaussian taps exp(-q^2 / 2 s^2), |q| <= ceil(4 s), normalised; s < 0.05: none (r = 0, the identity) */
static int taps(double s, double *t)
{
    if (!(s >= 0.05)) { t[0] = 1; return 0; }
    const int r = (int)ceil(4 * s);
    double S = 0;
    for (int q = -r; q <= r; q++) S += (t[q + r] = exp(-q * q / (2 * s * s)));
    for (int q = 0; q <= 2 * r; q++) t[q] /= S;
    return r;
}
/* separable smoothing of nc planes in place, zero outside the window */
static void smooth(float *a, int nc, const int n[3], double s)
{
    double *t = malloc(sizeof(double) * (size_t)(2 * (s >= 0.05 ? (int)ceil(4 * s) : 0) + 1));   /* any sigma (a fixed t[512] overflowed above 63) */
    const int r = taps(s, t);
    if (!r) { free(t); return; }
    const size_t V = (size_t)n[0] * n[1] * n[2];
    const int mx = n[0] > n[1] ? (n[0] > n[2] ? n[0] : n[2]) : (n[1] > n[2] ? n[1] : n[2]);
    double *line = malloc((size_t)mx * 8), *out = malloc((size_t)mx * 8);
    const size_t st[3] = {(size_t)n[1] * n[2], (size_t)n[2], 1};
    for (int c = 0; c < nc; c++)
        for (int ax = 0; ax < 3; ax++) {
            const int a1 = ax == 0 ? 1 : 0, a2 = ax == 2 ? 1 : 2;
            for (int i = 0; i < n[a1]; i++)
                for (int j = 0; j < n[a2]; j++) {
                    float *p = a + c * V + i * st[a1] + j * st[a2];
                    const int L = n[ax];
                    for (int k = 0; k < L; k++) line[k] = p[k * st[ax]];
                    for (int k = 0; k < L; k++) {
                        double s2 = 0;
                        for (int q = -r; q <= r; q++) if (k + q >= 0 && k + q < L) s2 += t[q + r] * line[k + q];
                        out[k] = s2;
                    }
                    for (int k = 0; k < L; k++) p[k * st[ax]] = (float)out[k];
                }
        }
    free(line), free(out), free(t);
}

/* exact squared Euclidean distance transform with the nearest site (Felzenszwalb and Huttenlocher, one axis at a time, carrying the
   site): site[v] = linear index of the nearest seed, -1 if there is none */
static void edt1(const double *f, int L, double *d, int *arg, int *vv, double *zz)
{
    int k = -1;
    for (int q = 0; q < L; q++) {
        if (!(f[q] < 1e300)) continue;
        double s;
        while (k >= 0 && (s = ((f[q] + (double)q * q) - (f[vv[k]] + (double)vv[k] * vv[k])) / (2.0 * q - 2.0 * vv[k])) <= zz[k]) k--;
        if (k < 0) { vv[0] = q; zz[0] = -1e300; k = 0; }
        else { k++; vv[k] = q; zz[k] = s; }
        zz[k + 1] = 1e300;
    }
    if (k < 0) { for (int q = 0; q < L; q++) d[q] = 1e301, arg[q] = -1; return; }
    int j = 0;
    for (int q = 0; q < L; q++) {
        while (zz[j + 1] < q) j++;
        d[q] = (double)(q - vv[j]) * (q - vv[j]) + f[vv[j]], arg[q] = vv[j];
    }
}
static void edt(const uint8_t *seed, const int n[3], int32_t *site)
{
    const size_t V = (size_t)n[0] * n[1] * n[2];
    double *D = malloc(V * 8);
    const int mx = n[0] > n[1] ? (n[0] > n[2] ? n[0] : n[2]) : (n[1] > n[2] ? n[1] : n[2]);
    double *f = malloc((size_t)mx * 8), *d = malloc((size_t)mx * 8), *zz = malloc((size_t)(mx + 1) * 8);
    int *arg = malloc((size_t)mx * 4), *vv = malloc((size_t)mx * 4);
    int32_t *s2 = malloc(V * 4);
    for (size_t v = 0; v < V; v++) D[v] = seed[v] ? 0 : 1e301, site[v] = seed[v] ? (int32_t)v : -1;
    const size_t st[3] = {(size_t)n[1] * n[2], (size_t)n[2], 1};
    for (int ax = 2; ax >= 0; ax--) {
        const int a1 = ax == 0 ? 1 : 0, a2 = ax == 2 ? 1 : 2;
        memcpy(s2, site, V * 4);
        for (int i = 0; i < n[a1]; i++)
            for (int j = 0; j < n[a2]; j++) {
                const size_t b = i * st[a1] + j * st[a2];
                const int L = n[ax];
                for (int k = 0; k < L; k++) f[k] = D[b + k * st[ax]];
                edt1(f, L, d, arg, vv, zz);
                for (int k = 0; k < L; k++) {
                    D[b + k * st[ax]] = d[k];
                    site[b + k * st[ax]] = arg[k] < 0 ? -1 : s2[b + arg[k] * st[ax]];
                }
            }
    }
    free(D), free(f), free(d), free(zz), free(arg), free(vv), free(s2);
}

typedef struct { double key, w; } kw;
static int kwcmp(const void *a, const void *b) { const double x = ((const kw *)a)->key, y = ((const kw *)b)->key; return (x > y) - (x < y); }

/* structure tensor at rho: J [6][V] (normalised), coverage cov [V]; from the gradient planes g [3][V] and their mask gm */
static void tensor(const float *g, const uint8_t *gm, const int n[3], double rho, float *J, float *cov)
{
    const size_t V = (size_t)n[0] * n[1] * n[2];
    static const int ia[6] = {0, 1, 2, 0, 0, 1}, ib[6] = {0, 1, 2, 1, 2, 2};
    for (int k = 0; k < 6; k++)
        for (size_t v = 0; v < V; v++) J[k * V + v] = gm[v] ? g[ia[k] * V + v] * g[ib[k] * V + v] : 0;
    for (size_t v = 0; v < V; v++) cov[v] = gm[v];
    smooth(J, 6, n, rho);
    smooth(cov, 1, n, rho);
    for (size_t v = 0; v < V; v++) {
        const float c = cov[v];
        for (int k = 0; k < 6; k++) J[k * V + v] = c > 1e-6f ? J[k * V + v] / c : 0;
    }
}
/* the sheet normal and sheet-ness of a tensor */
static double sheet(const double A[6], double cov, double nv[3])
{
    double w[3], e[3][3];
    sgeo_eig3(A, w, e);
    for (int a = 0; a < 3; a++) nv[a] = e[0][a];
    const double tr = w[0] + w[1] + w[2];
    return tr > 0 ? cov * fmax(w[0] - w[1], 0) / tr : 0;
}
/* the pitch of every cell (P: the profile scale), and the window's weighted median; cells' pitch, weight into cp, cw */
static double cells_pitch(const float *vs, const uint8_t *D, const float *J, const float *cov, const int n[3], int L, double off, double *cp, double *cw, int *ncell)
{
    const size_t V = (size_t)n[0] * n[1] * n[2];
    const int c0 = n[0] / SGEO_CELL, c1 = n[1] / SGEO_CELL, c2 = n[2] / SGEO_CELL;
    kw *k = malloc((size_t)c0 * c1 * c2 * sizeof *k);
    int nk = 0;
    double W = 0;
    for (int i = 0; i < c0; i++)
        for (int j = 0; j < c1; j++)
            for (int l = 0; l < c2; l++) {
                const size_t ci = ((size_t)i * c1 + j) * c2 + l;
                const double c[3] = {i * SGEO_CELL + 3.5, j * SGEO_CELL + 3.5, l * SGEO_CELL + 3.5};
                cp[ci] = 0, cw[ci] = 0;
                /* the tensor at the cell centre: mean of its 8 central voxels (the trilinear value at the centre) */
                double A[6] = {0}, cv = 0;
                int ok = 1;
                for (int q = 0; q < 8; q++) {
                    const size_t v = ((size_t)(i * SGEO_CELL + 3 + (q >> 2 & 1)) * n[1] + j * SGEO_CELL + 3 + (q >> 1 & 1)) * n[2] + l * SGEO_CELL + 3 + (q & 1);
                    ok &= D[v] != 0;
                    for (int m = 0; m < 6; m++) A[m] += J[m * V + v] / 8;
                    cv += cov[v] / 8;
                }
                if (!ok) continue;
                double nv[3], p, pk;
                const double sh = sheet(A, cv, nv);
                if (!(sh > 0) || !sgeo_pitch_at(vs, D, n, c, nv, L, off, &p, &pk)) continue;
                cp[ci] = p, cw[ci] = sh * pk;
                k[nk++] = (kw){p, cw[ci]};
                W += cw[ci];
            }
    *ncell = nk;
    double med = 0;
    if (W > 0) {
        qsort(k, (size_t)nk, sizeof *k, kwcmp);
        double a = 0;
        for (int q = 0; q < nk; q++) if ((a += k[q].w) >= W / 2) { med = k[q].key; break; }
    }
    free(k);
    return med;
}

static int targets_cpu(const uint8_t *ref, const int n[3], const sgeo_look *lk, float *tgt, float *wt, sgeo_info *info)
{
    const size_t V = (size_t)n[0] * n[1] * n[2];
    const int c0 = n[0] / SGEO_CELL, c1 = n[1] / SGEO_CELL, c2 = n[2] / SGEO_CELL;
    const size_t NC = (size_t)c0 * c1 * c2;
    uint8_t *D = malloc(V), *gm = malloc(V), *M = calloc(V, 1), *bd = calloc(V, 1);
    float *vs = malloc(V * 4), *dn = malloc(V * 4), *g = malloc(3 * V * 4), *J = malloc(6 * V * 4), *cov = malloc(V * 4);
    double *cp = malloc(NC * 8), *cw = malloc(NC * 8);
    int32_t *site = malloc(V * 4);
    if (!D || !gm || !M || !bd || !vs || !dn || !g || !J || !cov || !cp || !cw || !site) return -1;
    const size_t st[3] = {(size_t)n[1] * n[2], (size_t)n[2], 1};
    const double sg = sqrt(fmax(lk->sigma_c * lk->sigma_c - lk->blur * lk->blur, 0));
    /* vs: normalised convolution at sigma_g */
    for (size_t v = 0; v < V; v++) D[v] = ref[v] != 0, vs[v] = ref[v], dn[v] = D[v];
    smooth(vs, 1, n, sg);
    smooth(dn, 1, n, sg);
    for (size_t v = 0; v < V; v++) vs[v] = D[v] && dn[v] > 1e-6f ? vs[v] / dn[v] : 0;
    /* gradient where all six neighbours are data */
    for (int z = 0; z < n[0]; z++)
        for (int y = 0; y < n[1]; y++)
            for (int x = 0; x < n[2]; x++) {
                const size_t v = (size_t)z * st[0] + y * st[1] + x;
                const int c[3] = {z, y, x};
                int ok = D[v];
                for (int a = 0; a < 3 && ok; a++) ok = c[a] > 0 && c[a] < n[a] - 1 && D[v - st[a]] && D[v + st[a]];
                gm[v] = (uint8_t)ok;
                for (int a = 0; a < 3; a++) g[a * V + v] = ok ? 0.5f * (vs[v + st[a]] - vs[v - st[a]]) : 0;
            }
    /* pass 1: rho0 = 3 sigma_c, profiles up to a quarter of the window's smallest side */
    const int nmin = n[0] < n[1] ? (n[0] < n[2] ? n[0] : n[2]) : (n[1] < n[2] ? n[1] : n[2]);
    const double rho0 = 3 * lk->sigma_c;
    int L = nmin / 4 < SGEO_LMAX ? nmin / 4 : SGEO_LMAX, ncell = 0;
    tensor(g, gm, n, rho0, J, cov);
    double P = cells_pitch(vs, D, J, cov, n, L, L / 8.0, cp, cw, &ncell);
    double rho = P > 0 ? P / 2 : rho0;
    /* pass 2 at rho = P / 2, profiles over two pitches each side (at most a quarter of the window) */
    tensor(g, gm, n, rho, J, cov);
    if (P > 0) {
        L = (int)ceil(2 * P);
        if (L > nmin / 4) L = nmin / 4;
        if (L > SGEO_LMAX) L = SGEO_LMAX;
        const double P2 = cells_pitch(vs, D, J, cov, n, L, P / 4, cp, cw, &ncell);
        if (!(P2 > 0)) for (size_t c = 0; c < NC; c++) cw[c] = 0;
    }
    double sw[3] = {0};
    /* normal targets */
    for (size_t v = 0; v < V; v++) {
        double A[6], nv[3], c5[5];
        for (int m = 0; m < 6; m++) A[m] = J[m * V + v];
        const double sh = D[v] ? sheet(A, cov[v], nv) : 0;
        if (sh > 0) sgeo_nn5(nv, c5);
        for (int k = 0; k < 5; k++) tgt[(SGEO_NN + k) * V + v] = sh > 0 ? (float)c5[k] : 0;
        wt[0 * V + v] = (float)sh;
        sw[0] += sh;
    }
    /* pitch: trilinear between cell centres of (w log2 p, w) */
    for (int z = 0; z < n[0]; z++)
        for (int y = 0; y < n[1]; y++)
            for (int x = 0; x < n[2]; x++) {
                const size_t v = (size_t)z * st[0] + y * st[1] + x;
                const double q[3] = {(z - 3.5) / SGEO_CELL, (y - 3.5) / SGEO_CELL, (x - 3.5) / SGEO_CELL};
                const int cn[3] = {c0, c1, c2};
                int i0[3];
                double f[3];
                for (int a = 0; a < 3; a++) {
                    double qa = q[a] < 0 ? 0 : q[a] > cn[a] - 1 ? cn[a] - 1 : q[a];
                    i0[a] = (int)floor(qa);
                    if (i0[a] > cn[a] - 2) i0[a] = cn[a] - 2 < 0 ? 0 : cn[a] - 2;
                    f[a] = cn[a] > 1 ? qa - i0[a] : 0;
                }
                double nu = 0, de = 0;
                for (int c = 0; c < 8; c++) {
                    const int j0 = i0[0] + (c >> 2 & 1), j1 = i0[1] + (c >> 1 & 1), j2 = i0[2] + (c & 1);
                    if (j0 >= c0 || j1 >= c1 || j2 >= c2) continue;
                    const double ww = (c >> 2 & 1 ? f[0] : 1 - f[0]) * (c >> 1 & 1 ? f[1] : 1 - f[1]) * (c & 1 ? f[2] : 1 - f[2]);
                    const size_t ci = ((size_t)j0 * c1 + j1) * c2 + j2;
                    if (cw[ci] > 0) nu += ww * cw[ci] * log2(cp[ci]), de += ww * cw[ci];
                }
                const double w = D[v] && de > 0 ? de : 0;
                tgt[SGEO_PITCH * V + v] = w > 0 ? (float)(nu / de) : 0;
                wt[3 * V + v] = (float)w;
                sw[2] += w;
            }
    /* SDF */
    const double iso = 0.5 * (lk->air + lk->pap);
    for (size_t v = 0; v < V; v++) M[v] = D[v] && vs[v] > iso;
    for (int z = 0; z < n[0]; z++)
        for (int y = 0; y < n[1]; y++)
            for (int x = 0; x < n[2]; x++) {
                const size_t v = (size_t)z * st[0] + y * st[1] + x;
                if (!gm[v]) continue;   /* seeds: data voxels next to a crossing whose gradient is known (they carry a face normal) */
                const int c[3] = {z, y, x};
                for (int a = 0; a < 3; a++) {
                    if (c[a] > 0 && D[v - st[a]] && M[v - st[a]] != M[v]) bd[v] = 1;
                    if (c[a] < n[a] - 1 && D[v + st[a]] && M[v + st[a]] != M[v]) bd[v] = 1;
                }
            }
    edt(bd, n, site);
    /* face points of the seeds: the seed's centre moved along the face normal to the iso crossing (first order, at most one voxel).
       The face normal is the structure tensor's n (at rho, oriented along g): a single voxel's gradient is too noisy where the look
       is not smoothed (blur = sigma_c), and the tangent-plane distance multiplies its angle error by the distance */
    float *fp = malloc(6 * V * 4);   /* per seed: face point, unit face normal (0 where the gradient is unknown) */
    for (size_t s = 0; s < V; s++) {
        if (!bd[s]) continue;
        double A[6], u[3];
        for (int m = 0; m < 6; m++) A[m] = J[m * V + s];
        float *f = fp + s * 6;
        sgeo_face(vs, D, n, s / st[0], s / st[1] % n[1], s % n[2], g[s], g[V + s], g[2 * V + s], gm[s], iso, sheet(A, cov[s], u) > 0 ? u : nullptr, f);
    }
    const int h = P > 0 ? (int)ceil(P / 2) : 0;
    /* local range of vs within a cube of half side h (separable max / min over data voxels) */
    float *mx = malloc(V * 4), *mn = malloc(V * 4);
    for (size_t v = 0; v < V; v++) mx[v] = D[v] ? vs[v] : -FLT_MAX, mn[v] = D[v] ? vs[v] : FLT_MAX;
    {
        const int mxl = n[0] > n[1] ? (n[0] > n[2] ? n[0] : n[2]) : (n[1] > n[2] ? n[1] : n[2]);
        float *l1 = malloc((size_t)mxl * 4), *l2 = malloc((size_t)mxl * 4);
        for (int ax = 0; ax < 3; ax++) {
            const int a1 = ax == 0 ? 1 : 0, a2 = ax == 2 ? 1 : 2;
            for (int i = 0; i < n[a1]; i++)
                for (int j = 0; j < n[a2]; j++) {
                    const size_t b = i * st[a1] + j * st[a2];
                    for (int k = 0; k < n[ax]; k++) l1[k] = mx[b + k * st[ax]], l2[k] = mn[b + k * st[ax]];
                    for (int k = 0; k < n[ax]; k++) {
                        float a = -FLT_MAX, m = FLT_MAX;
                        for (int q = k - h; q <= k + h; q++) if (q >= 0 && q < n[ax]) a = fmaxf(a, l1[q]), m = fminf(m, l2[q]);
                        mx[b + k * st[ax]] = a, mn[b + k * st[ax]] = m;
                    }
                }
        }
        free(l1), free(l2);
    }
    const double con = lk->pap - lk->air;
    for (int z = 0; z < n[0]; z++)
        for (int y = 0; y < n[1]; y++)
            for (int x = 0; x < n[2]; x++) {
                const size_t v = (size_t)z * st[0] + y * st[1] + x;
                double t = 0, w = 0;
                if (D[v] && P > 0 && con > 0) {
                    /* the nearest face among the nearest seeds of v and of the voxels within 2 of it (5^3) */
                    double d2 = 1e300;
                    for (int q = 0; q < 125; q++) {
                        const int uz = z + q / 25 - 2, uy = y + q / 5 % 5 - 2, ux = x + q % 5 - 2;
                        if (uz < 0 || uy < 0 || ux < 0 || uz >= n[0] || uy >= n[1] || ux >= n[2]) continue;
                        const int32_t s = site[(size_t)uz * st[0] + uy * st[1] + ux];
                        if (s < 0) continue;
                        d2 = fmin(d2, sgeo_face_d2(fp + (size_t)s * 6, z, y, x));
                    }
                    const double d = sqrt(d2);
                    const double sd = (M[v] ? 1 : -1) * d / P;
                    t = sd > 0.5 ? 0.5 : sd < -0.5 ? -0.5 : sd;
                    w = (mx[v] - mn[v]) / con;
                    w = w > 1 ? 1 : w < 0 ? 0 : w;
                }
                tgt[SGEO_SDF * V + v] = (float)t;
                wt[1 * V + v] = (float)w;
                sw[1] += w;
                tgt[SGEO_FIB * V + v] = 0;
                wt[2 * V + v] = 0;
            }
    if (info) *info = (sgeo_info){P, rho, sg, sw[0] / V, sw[1] / V, sw[2] / V, ncell};
    free(mx), free(mn), free(fp);
    free(D), free(gm), free(M), free(bd), free(vs), free(dn), free(g), free(J), free(cov), free(cp), free(cw), free(site);
    return 0;
}

int sgeo_max_side(int gpu) { return gpu >= 0 ? 512 : 0; }
int sgeo_unwired(int K)
{
    if (K < REF_KMAX) return 0;
    fprintf(stderr, "ssl_train: the head has %d rows; rows %d-%d are the geometry targets (docs/SSL.md), which ssl_train does not wire yet "
                    "(no sgeo_targets / ssl_head_geom call): they would train on nothing. Use cfg rows %d or fewer\n", K, REF_ROW_GEOM, REF_KMAX - 1, REF_ROW_FREE);
    return 1;
}
int sgeo_targets(const uint8_t *ref, const int n[3], const sgeo_look *lk, int gpu, float *tgt, float *wt, sgeo_info *info)
{
    const int mx = sgeo_max_side(gpu);
    for (int a = 0; a < 3; a++) {
        if (n[a] <= 0 || n[a] % SGEO_CELL) return fprintf(stderr, "sgeo_targets: side %d not a multiple of %d\n", n[a], SGEO_CELL), -2;
        if (mx && n[a] > mx) return fprintf(stderr, "sgeo_targets: side %d above %d (the device path; one call per crop, not per arena)\n", n[a], mx), -2;
    }
    if (gpu >= 0 && !(lk->sigma_c <= SGEO_SIGMA_MAX)) return fprintf(stderr, "sgeo_targets: sigma_c %.1f above %.0f (the device taps)\n", lk->sigma_c, SGEO_SIGMA_MAX), -2;
    sgeo_info li;
    const int rc = gpu >= 0 ? sgeog_targets(ref, n, lk, tgt, wt, &li) : targets_cpu(ref, n, lk, tgt, wt, &li);
    if (info) *info = li;
    return rc ? rc : li.pitch > 0 ? 0 : 1;
}

/* ---- loss ---- */
static const double BETA = 0.99;   /* Adam's beta2, as the balancer (ssl_head.h) */
sgeo *sgeo_open(int gpu)
{
    sgeo *q = calloc(1, sizeof *q);
    q->gpu = gpu;
    return q;
}
void sgeo_close(sgeo *q)
{
    if (!q) return;
    sgeog_free(q);
    free(q);
}
void sgeo_monitor(const sgeo *q, sgeo_mon *m)
{
    memcpy(m->loss, q->mloss, sizeof m->loss);
    for (int t = 0; t < SGEO_NT; t++) m->var[t] = q->nvar[t] ? q->var[t] / (1 - pow(BETA, q->nvar[t])) : 0;
    m->f = q->nf ? q->f / (1 - pow(BETA, q->nf)) : 0;
    m->r = sgeo_r(q);
}
double sgeo_r(const sgeo *q)
{
    if (!q->nf || !q->anymask) return 1;
    const double f = q->f / (1 - pow(BETA, q->nf));
    return f >= 0.5 ? 1 : f / (1 - f);
}
double sgeo_var(const sgeo *q, int t) { return q->nvar[t] ? q->var[t] / (1 - pow(BETA, q->nvar[t])) : 0; }
const int sgeo_t0[SGEO_NT] = {SGEO_NN, SGEO_SDF, SGEO_FIB, SGEO_PITCH}, sgeo_tn[SGEO_NT] = {5, 1, 1, 1};
/* host steps between the passes, shared by both paths */
double sgeo_step_count(sgeo *q, double nm, double ns)        /* pass A's counts -> the masked share EMA; returns r */
{
    if (ns > 0) q->f = BETA * q->f + (1 - BETA) * nm / ns, q->nf++;   /* nothing scored: the EMA stands */
    if (nm > 0) q->anymask = 1;
    return sgeo_r(q);
}
void sgeo_step_var(sgeo *q, const sgeo_sums *b, double nrm[SGEO_NT])   /* pass B's sums -> variance EMAs; the gradient factors */
{
    for (int t = 0; t < SGEO_NT; t++) {
        const double sw = b->sw[t];
        double var = 0;
        if (sw > 0) {
            var = b->sc2[t] / sw;
            for (int k = 0; k < sgeo_tn[t]; k++) var -= (b->sc[t][k] / sw) * (b->sc[t][k] / sw);
            q->var[t] = BETA * q->var[t] + (1 - BETA) * var, q->nvar[t]++;
        }
        const double vt = sgeo_var(q, t);
        nrm[t] = sw > 0 && vt > 0 ? 1 / (sw * vt) : 0;
    }
}
double sgeo_step_loss(sgeo *q, const sgeo_lsums *c, const double nrm[SGEO_NT])   /* pass C's sums -> the loss and the monitor */
{
    double loss = 0;
    for (int t = 0; t < SGEO_NT; t++) {
        const double vt = sgeo_var(q, t);
        loss += c->lt[t] * nrm[t];
        q->mloss[t][0] = c->wm[t] > 0 && vt > 0 ? c->lm[t] / (c->wm[t] * vt) : 0;
        q->mloss[t][1] = c->wu[t] > 0 && vt > 0 ? c->lu[t] / (c->wu[t] * vt) : 0;
    }
    return loss;
}

double sgeo_loss(sgeo *q, ssl *s, const float *lg, const float *tgt, const float *wt, const uint8_t *mask, size_t V, float *g, float *scale)
{
    if (q->gpu >= 0) return sgeog_loss(q, s, lg, tgt, wt, mask, V, g, scale);
    /* pass A: scored voxels (any weight) and how many of them are masked */
    double nm = 0, ns = 0;
    for (size_t v = 0; v < V; v++) {
        int sc = 0;
        for (int t = 0; t < SGEO_NT; t++) sc |= wt[t * V + v] > 0;
        ns += sc, nm += sc && mask && mask[v];
    }
    const double r = sgeo_step_count(q, nm, ns);
    /* pass B: per term, the weighted sums of the targets at the weights m w */
    sgeo_sums b = {};
    for (int t = 0; t < SGEO_NT; t++)
        for (size_t v = 0; v < V; v++) {
            const double w = wt[t * V + v] * (mask && mask[v] ? 1 : r);
            if (!(w > 0)) continue;
            b.sw[t] += w;
            for (int k = 0; k < sgeo_tn[t]; k++) { const double c = tgt[(sgeo_t0[t] + k) * V + v]; b.sc[t][k] += w * c, b.sc2[t] += w * c * c; }
        }
    double nrm[SGEO_NT];
    sgeo_step_var(q, &b, nrm);
    /* pass C: gradient, the loss by masked / visible, the sum of squares */
    sgeo_lsums c = {};
    double ss = 0;
    for (int t = 0; t < SGEO_NT; t++)
        for (size_t v = 0; v < V; v++) {
            const int mk = mask && mask[v];
            const double w0 = wt[t * V + v], w = w0 * (mk ? 1 : r);
            double e2 = 0;
            for (int k = 0; k < sgeo_tn[t]; k++) {
                const size_t i = (sgeo_t0[t] + k) * V + v;
                const double e = (double)lg[i] - tgt[i];
                e2 += e * e;
                const float d = (float)(nrm[t] > 0 && w > 0 ? 2 * w * e * nrm[t] : 0);
                g[i] = d;
                ss += (double)d * d;
            }
            if (!(w0 > 0)) continue;
            c.lt[t] += w * e2;
            if (mk) c.lm[t] += w0 * e2, c.wm[t] += w0;
            else c.lu[t] += w0 * e2, c.wu[t] += w0;
        }
    const double loss = sgeo_step_loss(q, &c, nrm);
    const float f = s ? ssl_balance(s, SSL_GEOM, ss, SGEO_ROWS * V) : 1.f;
    if (scale) *scale = f;
    else if (f != 1.f) for (size_t i = 0; i < SGEO_ROWS * V; i++) g[i] *= f;
    return loss;
}

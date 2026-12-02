#pragma once
/* The pointwise pieces of the geometric targets (ssl_geom.h), one source for the reference (ssl_geom.c) and the kernels (ssl_geom.cu). */
#include <math.h>
#include <stdint.h>
#ifdef __CUDACC__
#define SGEO_HD __host__ __device__ static inline
#else
#define SGEO_HD static inline
#endif
enum { SGEO_LMAX = 128 };   /* longest half profile of the pitch measurement */
#define SGEO_R2 1.4142135623730951
#define SGEO_R6 2.449489742783178
/* traceless n n^T in an orthonormal basis; axes 0 = z, 1 = y, 2 = x */
SGEO_HD void sgeo_nn5(const double nv[3], double c[5])
{
    const double a = nv[0], b = nv[1], x = nv[2];
    c[0] = (x * x - b * b) / SGEO_R2;
    c[1] = (2 * a * a - b * b - x * x) / SGEO_R6;
    c[2] = SGEO_R2 * a * b, c[3] = SGEO_R2 * a * x, c[4] = SGEO_R2 * b * x;
}

/* eigen-decomposition of a symmetric 3x3 (cyclic Jacobi): w descending, e[k] the unit eigenvector of w[k] */
SGEO_HD void sgeo_eig3(const double A[6] /* zz yy xx zy zx yx */, double w[3], double e[3][3])
{
    double a[3][3] = {{A[0], A[3], A[4]}, {A[3], A[1], A[5]}, {A[4], A[5], A[2]}}, v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int sw = 0; sw < 12; sw++) {
        const double off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
        const double on = a[0][0] * a[0][0] + a[1][1] * a[1][1] + a[2][2] * a[2][2];
        if (off <= 1e-30 * on || off == 0) break;
        for (int p = 0; p < 2; p++)
            for (int q = p + 1; q < 3; q++) {
                if (a[p][q] == 0) continue;
                const double th = (a[q][q] - a[p][p]) / (2 * a[p][q]);
                const double t = (th >= 0 ? 1 : -1) / (fabs(th) + sqrt(th * th + 1)), c = 1 / sqrt(t * t + 1), s = t * c;
                for (int k = 0; k < 3; k++) {
                    const double akp = a[k][p], akq = a[k][q];
                    a[k][p] = c * akp - s * akq, a[k][q] = s * akp + c * akq;
                }
                for (int k = 0; k < 3; k++) {
                    const double apk = a[p][k], aqk = a[q][k];
                    a[p][k] = c * apk - s * aqk, a[q][k] = s * apk + c * aqk;
                }
                for (int k = 0; k < 3; k++) {
                    const double vkp = v[k][p], vkq = v[k][q];
                    v[k][p] = c * vkp - s * vkq, v[k][q] = s * vkp + c * vkq;
                }
            }
    }
    int o[3] = {0, 1, 2};
    for (int i = 0; i < 3; i++)
        for (int j = i + 1; j < 3; j++) if (a[o[j]][o[j]] > a[o[i]][o[i]]) { const int t = o[i]; o[i] = o[j]; o[j] = t; }
    for (int k = 0; k < 3; k++) {
        w[k] = a[o[k]][o[k]];
        for (int i = 0; i < 3; i++) e[k][i] = v[i][o[k]];
    }
}

/* trilinear sample of vs at p (voxel coordinates); 0 if any corner is outside or not data */
SGEO_HD int sgeo_tri(const float *vs, const uint8_t *D, const int n[3], const double p[3], double *out)
{
    int i0[3];
    double f[3];
    for (int a = 0; a < 3; a++) {
        const double fl = floor(p[a]);
        if (fl < 0 || fl + 1 > n[a] - 1) return 0;
        i0[a] = (int)fl, f[a] = p[a] - fl;
    }
    double s = 0;
    for (int c = 0; c < 8; c++) {
        const size_t v = ((size_t)(i0[0] + (c >> 2 & 1)) * n[1] + i0[1] + (c >> 1 & 1)) * n[2] + i0[2] + (c & 1);
        if (!D[v]) return 0;
        s += (c >> 2 & 1 ? f[0] : 1 - f[0]) * (c >> 1 & 1 ? f[1] : 1 - f[1]) * (c & 1 ? f[2] : 1 - f[2]) * vs[v];
    }
    *out = s;
    return 1;
}
/* the tangent basis of n: u from the coordinate axis least aligned with n (lowest index on a tie), v = n x u; turns with the cube symmetries */
SGEO_HD void sgeo_frame(const double nv[3], double u[3], double w[3])
{
    int k = 0;
    for (int a = 1; a < 3; a++) if (fabs(nv[a]) < fabs(nv[k])) k = a;
    double e[3] = {0, 0, 0};
    e[k] = 1;
    double l = 0;
    for (int a = 0; a < 3; a++) l += (u[a] = e[a] - nv[k] * nv[a]) * u[a];
    l = sqrt(l);
    for (int a = 0; a < 3; a++) u[a] /= l;
    w[0] = nv[1] * u[2] - nv[2] * u[1], w[1] = nv[2] * u[0] - nv[0] * u[2], w[2] = nv[0] * u[1] - nv[1] * u[0];
}
/* pitch at point c along nv: profile over t = -L..L averaged over 9 lines offset by off in the tangent plane; returns 1 and the pitch and
   its autocorrelation peak, 0 when there is none */
SGEO_HD int sgeo_pitch_at(const float *vs, const uint8_t *D, const int n[3], const double c[3], const double nv[3], int L, double off, double *pitch, double *peak)
{
    double u[3], w[3], prof[2 * SGEO_LMAX + 1], R[SGEO_LMAX + 1];
    int cnt[2 * SGEO_LMAX + 1];
    if (L < 2 || L > SGEO_LMAX) return 0;
    sgeo_frame(nv, u, w);
    for (int t = 0; t <= 2 * L; t++) prof[t] = 0, cnt[t] = 0;
    for (int a = -1; a <= 1; a++)
        for (int b = -1; b <= 1; b++)
            for (int t = -L; t <= L; t++) {
                double p[3], x;
                for (int k = 0; k < 3; k++) p[k] = c[k] + t * nv[k] + off * (a * u[k] + b * w[k]);
                if (sgeo_tri(vs, D, n, p, &x)) prof[t + L] += x, cnt[t + L]++;
            }
    double mean = 0;
    int nv_ = 0;
    for (int t = 0; t <= 2 * L; t++) if (cnt[t]) prof[t] /= cnt[t], mean += prof[t], nv_++;
    if (nv_ < L + 1) return 0;
    mean /= nv_;
    for (int t = 0; t <= 2 * L; t++) if (cnt[t]) prof[t] -= mean;
    for (int tau = 0; tau <= L; tau++) {
        double sxy = 0, sxx = 0, syy = 0;
        for (int t = 0; t + tau <= 2 * L; t++)
            if (cnt[t] && cnt[t + tau]) sxy += prof[t] * prof[t + tau], sxx += prof[t] * prof[t], syy += prof[t + tau] * prof[t + tau];
        R[tau] = sxx > 0 && syy > 0 ? sxy / sqrt(sxx * syy) : 0;
    }
    int t0 = 1;
    while (t0 <= L && R[t0] >= 0) t0++;
    if (t0 > L) return 0;
    int best = -1;   /* the first local maximum after R first falls below 0: the fundamental, not a harmonic */
    for (int tau = t0 + 1; tau < L && best < 0; tau++) if (R[tau] > 0 && R[tau] >= R[tau - 1] && R[tau] >= R[tau + 1]) best = tau;
    if (best < 0) return 0;
    const double den = R[best - 1] - 2 * R[best] + R[best + 1];
    const double d = den < 0 ? 0.5 * (R[best - 1] - R[best + 1]) / den : 0;
    *pitch = best + (d > 0.5 ? 0.5 : d < -0.5 ? -0.5 : d);
    *peak = R[best] - 0.25 * (R[best - 1] - R[best + 1]) * d;
    if (*peak > 1) *peak = 1;
    return 1;
}

/* squared distance from voxel (z, y, x) to the face of a seed f = {point, unit normal}: the distance to its tangent plane, plus the part of
   the tangential offset beyond one voxel (seeds sit on the voxel lattice, so a tangential offset under one voxel is quantisation: which
   seed of a flat face the distance transform names then does not change the distance). A seed without a normal: the point distance */
/* a seed's face (point, unit normal). With a sheet normal u (oriented along the gradient g): the iso crossing of the profile along u
   averaged over 9 lines (tangent offsets of one voxel: the grid's own step; a single voxel's value and slope put the face 0.3 voxel
   off at noise 8 / contrast 90 unsmoothed, and the nearest of many such faces is biased towards the voxel), from its values at
   -1, 0, +1. Without one: g's direction and the voxel's own value. The shift is at most one voxel */
SGEO_HD void sgeo_face(const float *vs, const uint8_t *D, const int n[3], size_t z, size_t y, size_t x, double gz, double gy, double gx, int gm,
                       double iso, const double *u, float *f)
{
    double p[3] = {(double)z, (double)y, (double)x}, w[3] = {0, 0, 0};
    const size_t v = (z * n[1] + y) * n[2] + x;
    const double gl = sqrt(gz * gz + gy * gy + gx * gx);
    if (gm && gl > 0) {
        double m0 = vs[v], sl = 0;
        if (u) {
            const double d = gz * u[0] + gy * u[1] + gx * u[2], sg = d < 0 ? -1 : 1;
            w[0] = sg * u[0], w[1] = sg * u[1], w[2] = sg * u[2];
            double a[3], b[3], s0 = 0, s1 = 0;
            int k = 0;
            sgeo_frame(w, a, b);
            for (int i = -1; i <= 1; i++)
                for (int j = -1; j <= 1; j++) {
                    double q[3][3], o[3];
                    int ok = 1;
                    for (int t = -1; t <= 1 && ok; t++) {
                        for (int c = 0; c < 3; c++) q[t + 1][c] = p[c] + i * a[c] + j * b[c] + t * w[c];
                        ok = sgeo_tri(vs, D, n, q[t + 1], &o[t + 1]);
                    }
                    if (ok) s0 += o[1], s1 += 0.5 * (o[2] - o[0]), k++;
                }
            if (k) m0 = s0 / k, sl = s1 / k;
            else sl = gz * w[0] + gy * w[1] + gx * w[2];
        } else {
            w[0] = gz / gl, w[1] = gy / gl, w[2] = gx / gl;
            sl = gl;
        }
        double ph = sl > 0 ? (m0 - iso) / sl : 0;
        ph = ph > 1 ? 1 : ph < -1 ? -1 : ph;
        for (int a = 0; a < 3; a++) p[a] -= ph * w[a];
    }
    for (int a = 0; a < 3; a++) f[a] = (float)p[a], f[3 + a] = (float)w[a];
}
SGEO_HD double sgeo_face_d2(const float *f, double z, double y, double x)
{
    const double e0 = z - f[0], e1 = y - f[1], e2 = x - f[2], e2s = e0 * e0 + e1 * e1 + e2 * e2;
    if (f[3] == 0 && f[4] == 0 && f[5] == 0) return e2s;
    const double a = e0 * f[3] + e1 * f[4] + e2 * f[5], t = sqrt(fmax(e2s - a * a, 0)), tt = t > 1 ? t - 1 : 0;
    return a * a + tt * tt;
}

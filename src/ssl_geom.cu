/* The device path of ssl_geom.h (ssl_geom.c is the reference and the definition of every formula; the pointwise pieces are one source,
   ssl_geom_f.h). One thread per voxel for the filters and the per-voxel targets, per line for the distance transform, per cell for the
   pitch. The cells' pitches and their weighted median go through the host (a few ten thousand values). Sums: fp32 per thread, double
   atomics per warp. The work buffers are kept per device and grow to the largest window seen. */
#include "ssl_geom_k.h"
#include "ssl_geom_f.h"
#include "ultra.h"
#include <cuda_runtime_api.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TID ((size_t)blockIdx.x * blockDim.x + threadIdx.x)
static unsigned nblk(size_t n) { return (unsigned)((n + 255) / 256); }
static unsigned nblkt(size_t n, unsigned t) { return (unsigned)((n + t - 1) / t); }

/* ---- filters ---- */
/* out = taps (2 r + 1) along axis ax of nc planes of in, zero outside */
__global__ void sg_conv_k(const float *__restrict__ in, float *__restrict__ out, int nc, int n0, int n1, int n2, int ax, const float *__restrict__ t, int r)
{
    const size_t V = (size_t)n0 * n1 * n2, i = TID;
    if (i >= (size_t)nc * V) return;
    const size_t v = i % V;
    const int x = (int)(v % n2), y = (int)(v / n2 % n1), z = (int)(v / ((size_t)n1 * n2));
    const int c = ax == 0 ? z : ax == 1 ? y : x, L = ax == 0 ? n0 : ax == 1 ? n1 : n2;
    const size_t st = ax == 0 ? (size_t)n1 * n2 : ax == 1 ? (size_t)n2 : 1;
    const float *p = in + (i - (size_t)c * st);
    const int lo = c - r < 0 ? -c : -r, hi = c + r > L - 1 ? L - 1 - c : r;
    float s = 0;
    for (int q = lo; q <= hi; q++) s += t[q + r] * p[(size_t)(c + q) * st];
    out[i] = s;
}
/* max (mode 0) and min (mode 1) over |q| <= h along an axis; a: max plane, b: min plane */
__global__ void sg_mm_k(const float *__restrict__ a, const float *__restrict__ b, float *__restrict__ oa, float *__restrict__ ob, int n0, int n1, int n2, int ax, int h)
{
    const size_t V = (size_t)n0 * n1 * n2, v = TID;
    if (v >= V) return;
    const int x = (int)(v % n2), y = (int)(v / n2 % n1), z = (int)(v / ((size_t)n1 * n2));
    const int c = ax == 0 ? z : ax == 1 ? y : x, L = ax == 0 ? n0 : ax == 1 ? n1 : n2;
    const size_t st = ax == 0 ? (size_t)n1 * n2 : ax == 1 ? (size_t)n2 : 1;
    const size_t b0 = v - (size_t)c * st;
    float mx = -FLT_MAX, mn = FLT_MAX;
    for (int q = c - h; q <= c + h; q++)
        if (q >= 0 && q < L) mx = fmaxf(mx, a[b0 + (size_t)q * st]), mn = fminf(mn, b[b0 + (size_t)q * st]);
    oa[v] = mx, ob[v] = mn;
}
__global__ void sg_init_k(const uint8_t *__restrict__ ref, size_t V, uint8_t *D, float *vs, float *dn)
{
    const size_t v = TID;
    if (v >= V) return;
    D[v] = ref[v] != 0, vs[v] = ref[v], dn[v] = ref[v] != 0;
}
__global__ void sg_div_k(const uint8_t *__restrict__ D, const float *__restrict__ dn, size_t V, float *vs)
{
    const size_t v = TID;
    if (v >= V) return;
    vs[v] = D[v] && dn[v] > 1e-6f ? vs[v] / dn[v] : 0;
}
__global__ void sg_grad_k(const uint8_t *__restrict__ D, const float *__restrict__ vs, int n0, int n1, int n2, uint8_t *gm, float *g)
{
    const size_t V = (size_t)n0 * n1 * n2, v = TID;
    if (v >= V) return;
    const int c[3] = {(int)(v / ((size_t)n1 * n2)), (int)(v / n2 % n1), (int)(v % n2)}, n[3] = {n0, n1, n2};
    const size_t st[3] = {(size_t)n1 * n2, (size_t)n2, 1};
    int ok = D[v];
    for (int a = 0; a < 3 && ok; a++) ok = c[a] > 0 && c[a] < n[a] - 1 && D[v - st[a]] && D[v + st[a]];
    gm[v] = (uint8_t)ok;
    for (int a = 0; a < 3; a++) g[a * V + v] = ok ? 0.5f * (vs[v + st[a]] - vs[v - st[a]]) : 0;
}
__global__ void sg_prod_k(const float *__restrict__ g, const uint8_t *__restrict__ gm, size_t V, float *J)
{
    const size_t v = TID;
    if (v >= V) return;
    const float a = g[v], b = g[V + v], c = g[2 * V + v];
    const int k = gm[v];
    J[v] = k ? a * a : 0, J[V + v] = k ? b * b : 0, J[2 * V + v] = k ? c * c : 0;
    J[3 * V + v] = k ? a * b : 0, J[4 * V + v] = k ? a * c : 0, J[5 * V + v] = k ? b * c : 0;
    J[6 * V + v] = (float)k;
}
__global__ void sg_jnorm_k(float *J, size_t V)
{
    const size_t v = TID;
    if (v >= V) return;
    const float c = J[6 * V + v];
    for (int k = 0; k < 6; k++) J[k * V + v] = c > 1e-6f ? J[k * V + v] / c : 0;
}

/* float Jacobi: sgeo_eig3's algorithm at fp32 (the per-voxel path; the cells use the double one) */
__device__ void eig3f(const float A[6], float w[3], float e[3][3])
{
    float a[3][3] = {{A[0], A[3], A[4]}, {A[3], A[1], A[5]}, {A[4], A[5], A[2]}}, v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int sw = 0; sw < 12; sw++) {
        const float off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
        const float on = a[0][0] * a[0][0] + a[1][1] * a[1][1] + a[2][2] * a[2][2];
        if (off <= 1e-14f * on || off == 0) break;
        for (int p = 0; p < 2; p++)
            for (int q = p + 1; q < 3; q++) {
                if (a[p][q] == 0) continue;
                const float th = (a[q][q] - a[p][p]) / (2 * a[p][q]);
                const float t = (th >= 0 ? 1 : -1) / (fabsf(th) + sqrtf(th * th + 1)), c = 1 / sqrtf(t * t + 1), s = t * c;
                for (int k = 0; k < 3; k++) { const float akp = a[k][p], akq = a[k][q]; a[k][p] = c * akp - s * akq, a[k][q] = s * akp + c * akq; }
                for (int k = 0; k < 3; k++) { const float apk = a[p][k], aqk = a[q][k]; a[p][k] = c * apk - s * aqk, a[q][k] = s * apk + c * aqk; }
                for (int k = 0; k < 3; k++) { const float vkp = v[k][p], vkq = v[k][q]; v[k][p] = c * vkp - s * vkq, v[k][q] = s * vkp + c * vkq; }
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
/* normal targets and sheet-ness per voxel */
__global__ void sg_nn_k(const float *__restrict__ J, const uint8_t *__restrict__ D, size_t V, float *tgt, float *wt)
{
    const size_t v = TID;
    if (v >= V) return;
    float A[6], w[3], e[3][3];
    for (int m = 0; m < 6; m++) A[m] = J[m * V + v];
    float sh = 0;
    if (D[v]) {
        eig3f(A, w, e);
        const float tr = w[0] + w[1] + w[2];
        sh = tr > 0 ? J[6 * V + v] * fmaxf(w[0] - w[1], 0) / tr : 0;
    }
    if (sh > 0) {
        const float a = e[0][0], b = e[0][1], x = e[0][2];
        tgt[0 * V + v] = (x * x - b * b) / (float)SGEO_R2, tgt[1 * V + v] = (2 * a * a - b * b - x * x) / (float)SGEO_R6;
        tgt[2 * V + v] = (float)SGEO_R2 * a * b, tgt[3 * V + v] = (float)SGEO_R2 * a * x, tgt[4 * V + v] = (float)SGEO_R2 * b * x;
    } else
        for (int k = 0; k < 5; k++) tgt[k * V + v] = 0;
    wt[v] = sh;
}
/* per cell: tensor at the centre (mean of the 8 central voxels), sheet-ness, pitch (double, as the reference) */
__global__ void sg_cell_k(const float *__restrict__ vs, const uint8_t *__restrict__ D, const float *__restrict__ J, int n0, int n1, int n2, int L, double off,
                          double *cp, double *cw)
{
    const int c0 = n0 / SGEO_CELL, c1 = n1 / SGEO_CELL, c2 = n2 / SGEO_CELL;
    const size_t ci = TID, V = (size_t)n0 * n1 * n2;
    if (ci >= (size_t)c0 * c1 * c2) return;
    const int i = (int)(ci / ((size_t)c1 * c2)), j = (int)(ci / c2 % c1), l = (int)(ci % c2);
    cp[ci] = 0, cw[ci] = 0;
    double A[6] = {0, 0, 0, 0, 0, 0}, cv = 0;
    int ok = 1;
    for (int q = 0; q < 8; q++) {
        const size_t v = ((size_t)(i * SGEO_CELL + 3 + (q >> 2 & 1)) * n1 + j * SGEO_CELL + 3 + (q >> 1 & 1)) * n2 + l * SGEO_CELL + 3 + (q & 1);
        ok &= D[v] != 0;
        for (int m = 0; m < 6; m++) A[m] += J[m * V + v] / 8.0;
        cv += J[6 * V + v] / 8.0;
    }
    if (!ok) return;
    double w[3], e[3][3];
    sgeo_eig3(A, w, e);
    const double tr = w[0] + w[1] + w[2], sh = tr > 0 ? cv * fmax(w[0] - w[1], 0.0) / tr : 0;
    const int n[3] = {n0, n1, n2};
    const double c[3] = {i * SGEO_CELL + 3.5, j * SGEO_CELL + 3.5, l * SGEO_CELL + 3.5};
    double p, pk;
    if (!(sh > 0) || !sgeo_pitch_at(vs, D, n, c, e[0], L, off, &p, &pk)) return;
    cp[ci] = p, cw[ci] = sh * pk;
}
/* pitch per voxel: trilinear between cell centres of (w log2 p, w); lp, cw: per cell, float */
__global__ void sg_pvox_k(const float *__restrict__ lp, const float *__restrict__ cw, const uint8_t *__restrict__ D, int n0, int n1, int n2, float *tgt, float *wt)
{
    const size_t V = (size_t)n0 * n1 * n2, v = TID;
    if (v >= V) return;
    const int cn[3] = {n0 / SGEO_CELL, n1 / SGEO_CELL, n2 / SGEO_CELL};
    const int c[3] = {(int)(v / ((size_t)n1 * n2)), (int)(v / n2 % n1), (int)(v % n2)};
    int i0[3];
    float f[3];
    for (int a = 0; a < 3; a++) {
        float qa = (c[a] - 3.5f) / SGEO_CELL;
        qa = qa < 0 ? 0 : qa > cn[a] - 1 ? (float)(cn[a] - 1) : qa;
        i0[a] = (int)floorf(qa);
        if (i0[a] > cn[a] - 2) i0[a] = cn[a] - 2 < 0 ? 0 : cn[a] - 2;
        f[a] = cn[a] > 1 ? qa - i0[a] : 0;
    }
    float nu = 0, de = 0;
    for (int q = 0; q < 8; q++) {
        const int j0 = i0[0] + (q >> 2 & 1), j1 = i0[1] + (q >> 1 & 1), j2 = i0[2] + (q & 1);
        if (j0 >= cn[0] || j1 >= cn[1] || j2 >= cn[2]) continue;
        const float ww = (q >> 2 & 1 ? f[0] : 1 - f[0]) * (q >> 1 & 1 ? f[1] : 1 - f[1]) * (q & 1 ? f[2] : 1 - f[2]);
        const size_t k = ((size_t)j0 * cn[1] + j1) * cn[2] + j2;
        if (cw[k] > 0) nu += ww * cw[k] * lp[k], de += ww * cw[k];
    }
    const float w = D[v] && de > 0 ? de : 0;
    tgt[SGEO_PITCH * V + v] = w > 0 ? nu / de : 0;
    wt[3 * V + v] = w;
}
/* SDF seeds */
__global__ void sg_seed_k(const uint8_t *__restrict__ D, const uint8_t *__restrict__ gm, const float *__restrict__ vs, float iso, int n0, int n1, int n2, uint8_t *bd)
{
    const size_t V = (size_t)n0 * n1 * n2, v = TID;
    if (v >= V) return;
    bd[v] = 0;
    if (!gm[v]) return;
    const int c[3] = {(int)(v / ((size_t)n1 * n2)), (int)(v / n2 % n1), (int)(v % n2)}, n[3] = {n0, n1, n2};
    const size_t st[3] = {(size_t)n1 * n2, (size_t)n2, 1};
    const int M = vs[v] > iso;   /* gm implies D */
    for (int a = 0; a < 3; a++) {
        if (c[a] > 0 && D[v - st[a]] && (vs[v - st[a]] > iso) != M) bd[v] = 1;
        if (c[a] < n[a] - 1 && D[v + st[a]] && (vs[v + st[a]] > iso) != M) bd[v] = 1;
    }
}
/* one line of the exact distance transform (the reference's edt1, fp32 storage of integer squared distances) */
enum { EMAX = 512 };
__global__ void sg_edt_k(float *Dd, int32_t *site, const int32_t *__restrict__ s2, int n0, int n1, int n2, int ax, int first, const uint8_t *__restrict__ bd)
{
    const int n[3] = {n0, n1, n2}, a1 = ax == 0 ? 1 : 0, a2 = ax == 2 ? 1 : 2;
    const size_t li = TID;
    if (li >= (size_t)n[a1] * n[a2]) return;
    const size_t st[3] = {(size_t)n1 * n2, (size_t)n2, 1};
    const int i = (int)(li / n[a2]), j = (int)(li % n[a2]), L = n[ax];
    const size_t b = i * st[a1] + j * st[a2];
    float f[EMAX];
    int vv[EMAX];
    double zz[EMAX + 1];
    for (int q = 0; q < L; q++) {
        const size_t v = b + q * st[ax];
        f[q] = first ? (bd[v] ? 0.f : 1e30f) : Dd[v];
    }
    int k = -1;
    for (int q = 0; q < L; q++) {
        if (!(f[q] < 1e29f)) continue;
        double s;
        while (k >= 0 && (s = (((double)f[q] + (double)q * q) - ((double)f[vv[k]] + (double)vv[k] * vv[k])) / (2.0 * q - 2.0 * vv[k])) <= zz[k]) k--;
        if (k < 0) { vv[0] = q; zz[0] = -1e300; k = 0; }
        else { k++; vv[k] = q; zz[k] = s; }
        zz[k + 1] = 1e300;
    }
    if (k < 0) {
        for (int q = 0; q < L; q++) { const size_t v = b + q * st[ax]; Dd[v] = 1e30f; site[v] = -1; }
        return;
    }
    int jj = 0;
    for (int q = 0; q < L; q++) {
        while (zz[jj + 1] < q) jj++;
        const size_t v = b + q * st[ax], src = b + (size_t)vv[jj] * st[ax];
        Dd[v] = (float)((double)(q - vv[jj]) * (q - vv[jj]) + f[vv[jj]]);
        site[v] = first ? (int32_t)src : s2[src];
    }
}
/* the seeds' faces (the reference's face points) into F [6][V]; F may be J (each thread reads J at its own voxel only, before writing) */
__global__ void sg_face_k(const float *J, float *F, const uint8_t *__restrict__ bd, const float *__restrict__ g, const uint8_t *__restrict__ gm,
                          const float *__restrict__ vs, const uint8_t *__restrict__ D, float iso, int n0, int n1, int n2, size_t V)
{
    const size_t v = TID;
    if (v >= V || !bd[v]) return;
    double A[6], w[3], e[3][3];
    for (int m = 0; m < 6; m++) A[m] = J[m * V + v];
    sgeo_eig3(A, w, e);
    const double t = w[0] + w[1] + w[2], sh = t > 0 ? J[6 * V + v] * fmax(w[0] - w[1], 0.0) / t : 0;
    float f[6];
    const int n[3] = {n0, n1, n2};
    sgeo_face(vs, D, n, v / ((size_t)n1 * n2), v / n2 % n1, v % n2, g[v], g[V + v], g[2 * V + v], gm[v], iso, sh > 0 ? e[0] : nullptr, f);
    for (int k = 0; k < 6; k++) F[k * V + v] = f[k];
}
__global__ void sg_sdf_k(const int32_t *__restrict__ site, const float *__restrict__ F, const float *__restrict__ vs, const uint8_t *__restrict__ D, const float *__restrict__ mx, const float *__restrict__ mn, float iso, float P, float con,
                         int n0, int n1, int n2, float *tgt, float *wt)
{
    const size_t V = (size_t)n0 * n1 * n2, v = TID;
    if (v >= V) return;
    const int z = (int)(v / ((size_t)n1 * n2)), y = (int)(v / n2 % n1), x = (int)(v % n2);
    float t = 0, w = 0;
    if (D[v] && P > 0 && con > 0) {
        double d2 = 1e300;
        for (int q = 0; q < 125; q++) {
            const int uz = z + q / 25 - 2, uy = y + q / 5 % 5 - 2, ux = x + q % 5 - 2;
            if (uz < 0 || uy < 0 || ux < 0 || uz >= n0 || uy >= n1 || ux >= n2) continue;
            const int32_t s = site[((size_t)uz * n1 + uy) * n2 + ux];
            if (s < 0) continue;
            float f[6];
            for (int k = 0; k < 6; k++) f[k] = F[k * V + s];
            d2 = fmin(d2, sgeo_face_d2(f, z, y, x));
        }
        const double sd = (vs[v] > iso ? 1 : -1) * sqrt(d2) / P;
        t = (float)(sd > 0.5 ? 0.5 : sd < -0.5 ? -0.5 : sd);
        w = (mx[v] - mn[v]) / con;
        w = w > 1 ? 1 : w < 0 ? 0 : w;
    }
    tgt[SGEO_SDF * V + v] = t, wt[V + v] = w;
    tgt[SGEO_FIB * V + v] = 0, wt[2 * V + v] = 0;
}
__global__ void sg_mmi_k(const uint8_t *__restrict__ D, const float *__restrict__ vs, size_t V, float *a, float *b)
{
    const size_t v = TID;
    if (v >= V) return;
    a[v] = D[v] ? vs[v] : -FLT_MAX, b[v] = D[v] ? vs[v] : FLT_MAX;
}
/* sums of the weight planes (info) */
__device__ __forceinline__ void wsum(double v, double *out)
{
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (!(threadIdx.x & 31)) atomicAdd(out, v);
}
__global__ void sg_wsum_k(const float *__restrict__ wt, size_t V, double *out)
{
    const size_t v = TID;
    double a = 0, b = 0, c = 0;
    if (v < V) a = wt[v], b = wt[V + v], c = wt[3 * V + v];
    wsum(a, out), wsum(b, out + 1), wsum(c, out + 2);
}

/* ---- work buffers per device ---- */
typedef struct {
    int dev;
    size_t V, NC;
    uint8_t *D, *gm, *bd, *ref8;
    float *vs, *dn, *g, *J, *T, *taps, *clp, *ccw;
    int32_t *site;
    double *cp, *cw, *sums;
} sg_ws;
static sg_ws WS[16];
static void *dmal(size_t b) { void *p; GPU_CK(cudaMalloc(&p, b)); return p; }
static sg_ws *ws_get(size_t V, size_t NC)
{
    int dev;
    GPU_CK(cudaGetDevice(&dev));
    sg_ws *w = &WS[dev & 15];
    if (w->V >= V && w->NC >= NC) return w;
    if (w->V) {
        cudaFree(w->D), cudaFree(w->vs), cudaFree(w->g), cudaFree(w->J), cudaFree(w->T), cudaFree(w->taps), cudaFree(w->cp), cudaFree(w->site);
    }
    w->dev = dev, w->V = V, w->NC = NC;
    w->D = (uint8_t *)dmal(3 * V);
    w->gm = w->D + V, w->bd = w->D + 2 * V;
    w->vs = (float *)dmal(2 * V * 4), w->dn = w->vs + V;
    w->g = (float *)dmal(3 * V * 4);
    w->J = (float *)dmal(7 * V * 4);
    w->T = (float *)dmal(7 * V * 4);
    w->site = (int32_t *)dmal(V * 4);
    w->taps = (float *)dmal(2048 * 4);
    w->cp = (double *)dmal(NC * 8 * 2 + 8 * 4 + NC * 4 * 2);
    w->cw = w->cp + NC, w->sums = w->cw + NC;
    w->clp = (float *)(w->sums + 4), w->ccw = w->clp + NC;
    return w;
}
size_t sgeo_bytes(const int n[3])
{
    const size_t V = (size_t)n[0] * n[1] * n[2], NC = V / (SGEO_CELL * SGEO_CELL * SGEO_CELL);
    return 3 * V + 2 * V * 4 + 3 * V * 4 + 14 * V * 4 + V * 4 + 2048 * 4 + NC * 24 + 32;
}

/* separable smoothing of nc planes of a (in place, through T) at sigma s: the reference's taps */
static void smooth_d(sg_ws *w, float *a, int nc, const int n[3], double s)
{
    double t[2048];
    float tf[2048];
    int r = 0;
    if (s >= 0.05) {
        r = (int)ceil(4 * s);
        if (2 * r + 1 > 2048) { fprintf(stderr, "sgeo: smoothing sigma %.1f too large\n", s); exit(2); }
        double S = 0;
        for (int q = -r; q <= r; q++) S += (t[q + r] = exp(-q * q / (2 * s * s)));
        for (int q = 0; q <= 2 * r; q++) tf[q] = (float)(t[q] / S);
    }
    if (!r) return;
    gpu_up(w->taps, tf, (size_t)(2 * r + 1) * 4);
    const size_t V = (size_t)n[0] * n[1] * n[2];
    for (int ax = 0; ax < 3; ax++) {
        sg_conv_k<<<nblk((size_t)nc * V), 256>>>(a, w->T, nc, n[0], n[1], n[2], ax, w->taps, r);
        GPU_CK(cudaMemcpyAsync(a, w->T, (size_t)nc * V * 4, cudaMemcpyDeviceToDevice, 0));
    }
}
typedef struct { double key, w; } kw;
static int kwcmp(const void *a, const void *b) { const double x = ((const kw *)a)->key, y = ((const kw *)b)->key; return (x > y) - (x < y); }
/* cells' pitch on the device, the weighted median on the host (the reference's cells_pitch) */
static double cells_d(sg_ws *w, const int n[3], int L, double off, int *ncell, double *hcp, double *hcw)
{
    const size_t NC = (size_t)(n[0] / SGEO_CELL) * (n[1] / SGEO_CELL) * (n[2] / SGEO_CELL);
    sg_cell_k<<<nblkt(NC, 128), 128>>>(w->vs, w->D, w->J, n[0], n[1], n[2], L, off, w->cp, w->cw);
    gpu_down(hcp, w->cp, NC * 8);
    gpu_down(hcw, w->cw, NC * 8);
    kw *k = (kw *)malloc(NC * sizeof *k);
    int nk = 0;
    double W = 0;
    for (size_t c = 0; c < NC; c++) if (hcw[c] > 0) k[nk++] = (kw){hcp[c], hcw[c]}, W += hcw[c];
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
static void tensor_d(sg_ws *w, const int n[3], double rho)
{
    const size_t V = (size_t)n[0] * n[1] * n[2];
    sg_prod_k<<<nblk(V), 256>>>(w->g, w->gm, V, w->J);
    smooth_d(w, w->J, 7, n, rho);
    sg_jnorm_k<<<nblk(V), 256>>>(w->J, V);
}

int sgeog_targets(const uint8_t *ref, const int n[3], const sgeo_look *lk, float *tgt, float *wt, sgeo_info *info)
{
    const size_t V = (size_t)n[0] * n[1] * n[2], NC = V / (SGEO_CELL * SGEO_CELL * SGEO_CELL);
    if (n[0] > EMAX || n[1] > EMAX || n[2] > EMAX) { fprintf(stderr, "sgeog_targets: side above %d\n", EMAX); exit(2); }
    sg_ws *w = ws_get(V, NC);
    double *hcp = (double *)malloc(NC * 8), *hcw = (double *)malloc(NC * 8);
    float *hlp = (float *)malloc(NC * 4), *hcwf = (float *)malloc(NC * 4);
    const double sg = sqrt(fmax(lk->sigma_c * lk->sigma_c - lk->blur * lk->blur, 0));
    sg_init_k<<<nblk(V), 256>>>(ref, V, w->D, w->vs, w->dn);
    smooth_d(w, w->vs, 1, n, sg);
    smooth_d(w, w->dn, 1, n, sg);
    sg_div_k<<<nblk(V), 256>>>(w->D, w->dn, V, w->vs);
    sg_grad_k<<<nblk(V), 256>>>(w->D, w->vs, n[0], n[1], n[2], w->gm, w->g);
    const int nmin = n[0] < n[1] ? (n[0] < n[2] ? n[0] : n[2]) : (n[1] < n[2] ? n[1] : n[2]);
    const double rho0 = 3 * lk->sigma_c;
    int L = nmin / 4 < SGEO_LMAX ? nmin / 4 : SGEO_LMAX, ncell = 0;
    tensor_d(w, n, rho0);
    const double P = cells_d(w, n, L, L / 8.0, &ncell, hcp, hcw);
    const double rho = P > 0 ? P / 2 : rho0;
    tensor_d(w, n, rho);
    if (P > 0) {
        L = (int)ceil(2 * P);
        if (L > nmin / 4) L = nmin / 4;
        if (L > SGEO_LMAX) L = SGEO_LMAX;
        const double P2 = cells_d(w, n, L, P / 4, &ncell, hcp, hcw);
        if (!(P2 > 0)) for (size_t c = 0; c < NC; c++) hcw[c] = 0;
    } else
        for (size_t c = 0; c < NC; c++) hcw[c] = 0;
    for (size_t c = 0; c < NC; c++) hlp[c] = hcw[c] > 0 ? (float)log2(hcp[c]) : 0, hcwf[c] = (float)hcw[c];
    gpu_up(w->clp, hlp, NC * 4);
    gpu_up(w->ccw, hcwf, NC * 4);
    sg_nn_k<<<nblk(V), 256>>>(w->J, w->D, V, tgt, wt);
    sg_pvox_k<<<nblk(V), 256>>>(w->clp, w->ccw, w->D, n[0], n[1], n[2], tgt, wt);
    /* SDF: seeds, the distance transform (T holds the distances and the previous pass's sites), the local range, the distances */
    const float iso = (float)(0.5 * (lk->air + lk->pap));
    sg_seed_k<<<nblk(V), 256>>>(w->D, w->gm, w->vs, iso, n[0], n[1], n[2], w->bd);
    float *Dd = w->T;
    int32_t *s2 = (int32_t *)(w->T + V);
    for (int ax = 2, first = 1; ax >= 0; ax--, first = 0) {
        const int a1 = ax == 0 ? 1 : 0, a2 = ax == 2 ? 1 : 2;
        if (!first) GPU_CK(cudaMemcpyAsync(s2, w->site, V * 4, cudaMemcpyDeviceToDevice, 0));
        sg_edt_k<<<nblkt((size_t)n[a1] * n[a2], 64), 64>>>(Dd, w->site, s2, n[0], n[1], n[2], ax, first, w->bd);
    }
    const int h = P > 0 ? (int)ceil(P / 2) : 0;
    float *ma = w->T + 2 * V, *mb = w->T + 3 * V, *oa = w->T + 4 * V, *ob = w->T + 5 * V;
    sg_mmi_k<<<nblk(V), 256>>>(w->D, w->vs, V, ma, mb);
    for (int ax = 0; ax < 3; ax++) {
        sg_mm_k<<<nblk(V), 256>>>(ma, mb, oa, ob, n[0], n[1], n[2], ax, h);
        float *t = ma; ma = oa, oa = t;
        t = mb, mb = ob, ob = t;
    }
    sg_face_k<<<nblkt(V, 128), 128>>>(w->J, w->J, w->bd, w->g, w->gm, w->vs, w->D, iso, n[0], n[1], n[2], V);
    sg_sdf_k<<<nblk(V), 256>>>(w->site, w->J, w->vs, w->D, ma, mb, iso, (float)P, (float)(lk->pap - lk->air), n[0], n[1], n[2], tgt, wt);
    if (info) {
        double s[3];
        GPU_CK(cudaMemsetAsync(w->sums, 0, 3 * 8, 0));
        sg_wsum_k<<<nblk(V), 256>>>(wt, V, w->sums);
        gpu_down(s, w->sums, 3 * 8);
        *info = (sgeo_info){P, rho, sg, s[0] / V, s[1] / V, s[2] / V, ncell};
    }
    GPU_CK(cudaGetLastError());
    free(hcp), free(hcw), free(hlp), free(hcwf);
    return 0;
}

/* ---- loss ---- */
typedef struct { double *s; } sgd;
__global__ void sg_la_k(const float *__restrict__ wt, const uint8_t *__restrict__ mask, size_t V, double *out)
{
    const size_t v = TID;
    double sc = 0, m = 0;
    if (v < V) {
        int s = 0;
        for (int t = 0; t < SGEO_NT; t++) s |= wt[t * V + v] > 0;
        sc = s, m = s && mask && mask[v];
    }
    wsum(m, out), wsum(sc, out + 1);
}
__constant__ int c_t0[SGEO_NT] = {SGEO_NN, SGEO_SDF, SGEO_FIB, SGEO_PITCH}, c_tn[SGEO_NT] = {5, 1, 1, 1};
/* pass B: out[t] = sw, out[4 + 5 t + k] = sum w c_k, out[24 + t] = sum w c^2 */
__global__ void sg_lb_k(const float *__restrict__ tgt, const float *__restrict__ wt, const uint8_t *__restrict__ mask, size_t V, float r, double *out)
{
    const size_t v = TID;
    for (int t = 0; t < SGEO_NT; t++) {
        float sw = 0, sc[5] = {0, 0, 0, 0, 0}, s2 = 0;
        if (v < V) {
            const float w = wt[t * V + v] * (mask && mask[v] ? 1.f : r);
            if (w > 0) {
                sw = w;
                for (int k = 0; k < c_tn[t]; k++) { const float c = tgt[(c_t0[t] + k) * V + v]; sc[k] = w * c, s2 += w * c * c; }
            }
        }
        wsum(sw, out + t);
        for (int k = 0; k < c_tn[t]; k++) wsum(sc[k], out + 4 + 5 * t + k);
        wsum(s2, out + 24 + t);
    }
}
/* pass C: gradient; out[t] lt, [4 + t] lm, [8 + t] lu, [12 + t] wm, [16 + t] wu, [20] sum of squares */
__global__ void sg_lc_k(const float *lg, const float *__restrict__ tgt, const float *__restrict__ wt, const uint8_t *__restrict__ mask, size_t V, float r,
                        const float *__restrict__ nrm, float *g, double *out)
{
    const size_t v = TID;
    float ss = 0;
    for (int t = 0; t < SGEO_NT; t++) {
        float lt = 0, lm = 0, lu = 0, wm = 0, wu = 0;
        if (v < V) {
            const int mk = mask && mask[v];
            const float w0 = wt[t * V + v], w = w0 * (mk ? 1.f : r);
            float e2 = 0;
            for (int k = 0; k < c_tn[t]; k++) {
                const size_t i = (c_t0[t] + k) * V + v;
                const float e = lg[i] - tgt[i];
                e2 += e * e;
                const float d = nrm[t] > 0 && w > 0 ? 2 * w * e * nrm[t] : 0;
                g[i] = d;
                ss += d * d;
            }
            if (w0 > 0) {
                lt = w * e2;
                if (mk) lm = w0 * e2, wm = w0;
                else lu = w0 * e2, wu = w0;
            }
        }
        wsum(lt, out + t), wsum(lm, out + 4 + t), wsum(lu, out + 8 + t), wsum(wm, out + 12 + t), wsum(wu, out + 16 + t);
    }
    wsum(ss, out + 20);
}
__global__ void sg_scal_k(float *x, size_t n, float f) { const size_t i = TID; if (i < n) x[i] *= f; }
typedef struct { double *sums; float *nrm; } sg_lw;
void sgeog_free(sgeo *q)
{
    sg_lw *l = (sg_lw *)q->dev;
    if (!l) return;
    cudaFree(l->sums);
    free(l);
    q->dev = nullptr;
}
double sgeog_loss(sgeo *q, ssl *s, const float *lg, const float *tgt, const float *wt, const uint8_t *mask, size_t V, float *g, float *scale)
{
    sg_lw *l = (sg_lw *)q->dev;
    if (!l) {
        l = (sg_lw *)calloc(1, sizeof *l);
        l->sums = (double *)dmal(64 * 8 + 16);
        l->nrm = (float *)(l->sums + 64);
        q->dev = l;
    }
    double h[64];
    GPU_CK(cudaMemsetAsync(l->sums, 0, 64 * 8, 0));
    sg_la_k<<<nblk(V), 256>>>(wt, mask, V, l->sums);
    gpu_down(h, l->sums, 2 * 8);
    const double r = sgeo_step_count(q, h[0], h[1]);
    GPU_CK(cudaMemsetAsync(l->sums, 0, 64 * 8, 0));
    sg_lb_k<<<nblk(V), 256>>>(tgt, wt, mask, V, (float)r, l->sums);
    gpu_down(h, l->sums, 28 * 8);
    sgeo_sums b;
    for (int t = 0; t < SGEO_NT; t++) {
        b.sw[t] = h[t], b.sc2[t] = h[24 + t];
        for (int k = 0; k < 5; k++) b.sc[t][k] = k < sgeo_tn[t] ? h[4 + 5 * t + k] : 0;
    }
    double nrm[SGEO_NT];
    sgeo_step_var(q, &b, nrm);
    float nf[SGEO_NT];
    for (int t = 0; t < SGEO_NT; t++) nf[t] = (float)nrm[t];
    gpu_up(l->nrm, nf, sizeof nf);
    GPU_CK(cudaMemsetAsync(l->sums, 0, 64 * 8, 0));
    sg_lc_k<<<nblk(V), 256>>>(lg, tgt, wt, mask, V, (float)r, l->nrm, g, l->sums);
    gpu_down(h, l->sums, 21 * 8);
    sgeo_lsums c;
    for (int t = 0; t < SGEO_NT; t++) c.lt[t] = h[t], c.lm[t] = h[4 + t], c.lu[t] = h[8 + t], c.wm[t] = h[12 + t], c.wu[t] = h[16 + t];
    const double loss = sgeo_step_loss(q, &c, nrm);
    const float f = s ? ssl_balance(s, SSL_GEOM, h[20], SGEO_ROWS * V) : 1.f;
    if (scale) *scale = f;
    else if (f != 1.f) sg_scal_k<<<nblk(SGEO_ROWS * V), 256>>>(g, SGEO_ROWS * V, f);
    GPU_CK(cudaGetLastError());
    return loss;
}

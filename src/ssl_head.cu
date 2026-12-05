/* The device path of ssl_head.h (ssl_head.c is the reference and the definition of every formula). One cudaMalloc outside the arena
   of gpu.h, on the device current at ssl_open, holds the masters P, the teacher T, the gradient sum G, the optimiser's EMA, and the
   work buffers of the larger head.

   Layout of the work: activations are [rows][channels] (a row = a token), gradients are kept TRANSPOSED, [channels][rows], so that
   every product is one call of gopt.h's tensor-core product (fp16 operands, fp32 accumulation; the masters and every sum stay fp32)
   with no large transpose: with G^T [c][rows],
       dW  [c][c'] = G^T H          (contraction over the rows)
       dH^T [c'][rows] = W^T G^T    (W^T: a transpose of the weights, a few MB)
   and the loss kernel writes dL/dlogits straight into the transposed layout. Rows are padded to a multiple of 16 (the product's
   condition); a padded row has zero input and zero gradient. The backward runs at per-token magnitude and the normalisation
   (1 / npair, 1 / rows) is applied to the results, which keeps the fp16 operands far from their underflow.

   The global head has a handful of tokens: its logits and embeddings come to the host, the losses (DINO against centred targets,
   KoLeo against the queue) are ssl_head.c's own code in double (ssl_gloss), and dL/dlogits, dL/dz go back up. The dense head's
   Sinkhorn and loss are kernels. Sums: fp32 per thread, double atomics between blocks. */
#include "ultra.h"
#include "ssl_head_k.h"
#include "ref.h"
#include "gopt.h"
#include "mx.cuh"
#include "lg16.cuh"
#include "fp.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned nblk(size_t n) { return (unsigned)((n + 255) / 256); }
static int p16(int n) { return (n + 15) / 16 * 16; }
#define TID ((size_t)blockIdx.x * blockDim.x + threadIdx.x)

/* the sum of v over the block's warps, added to *out by each warp's first lane (every thread of the block calls it) */
__device__ __forceinline__ void bsum(double v, double *out)
{
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (!(threadIdx.x & 31)) atomicAdd(out, v);
}
/* the block's sum of v (256 threads, every thread calls it; the result in every thread) */
__device__ __forceinline__ float blk_sum(float v, float *sh)
{
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (!(threadIdx.x & 31)) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    const float r = sh[0] + sh[1] + sh[2] + sh[3] + sh[4] + sh[5] + sh[6] + sh[7];
    __syncthreads();
    return r;
}
/* the block's maximum of v and the index that has it */
__device__ __forceinline__ float blk_max(float v, int *idx, float *sh, int *si)
{
    int k = *idx;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float w = __shfl_xor_sync(0xffffffffu, v, o);
        const int j = __shfl_xor_sync(0xffffffffu, k, o);
        if (w > v || (w == v && j < k)) { v = w; k = j; }
    }
    if (!(threadIdx.x & 31)) { sh[threadIdx.x >> 5] = v; si[threadIdx.x >> 5] = k; }
    __syncthreads();
    float r = sh[0];
    int ri = si[0];
#pragma unroll
    for (int w = 1; w < 8; w++) if (sh[w] > r || (sh[w] == r && si[w] < ri)) { r = sh[w]; ri = si[w]; }
    __syncthreads();
    *idx = ri;
    return r;
}

/* ---- inputs ---- */
/* X [n16][C]: row i = tap[cell[i]] (i < n), zero for the padded rows */
__global__ void ssl_gather_k(const float *__restrict__ tap, const int *__restrict__ cell, int n, int n16, int C, float *__restrict__ X)
{
    const size_t t = TID;
    if (t >= (size_t)n16 * C) return;
    const int i = (int)(t / C), c = (int)(t - (size_t)i * C);
    X[t] = i < n ? tap[(size_t)cell[i] * C + c] : 0.f;
}
/* X [n16][C]: row t = the mean of tap over the non-masked cells of box[t]; cnt[t] = their number */
__global__ void ssl_pool_k(const float *__restrict__ tap, const uint8_t *__restrict__ mk, int H, int W, const int *__restrict__ box, int nt, int n16, int C,
                       float *__restrict__ X, int *__restrict__ cnt)
{
    const size_t id = TID;
    if (id >= (size_t)n16 * C) return;
    const int t = (int)(id / C), c = (int)(id - (size_t)t * C);
    if (t >= nt) { X[id] = 0.f; return; }
    const int *b = box + 6 * t;
    float a = 0.f;
    int m = 0;
    for (int z = b[0]; z < b[0] + b[3]; z++)
        for (int y = b[1]; y < b[1] + b[4]; y++)
            for (int x = b[2]; x < b[2] + b[5]; x++) {
                const size_t v = ((size_t)z * H + y) * W + x;
                if (mk && mk[v]) continue;
                a += tap[v * C + c];
                m++;
            }
    X[id] = m ? a / (float)m : 0.f;
    if (!c) cnt[t] = m;
}
/* gtap[v][c] += f DX[c][t] / cnt[t] over the non-masked cells of box[t] */
__global__ void ssl_unpool_k(const float *__restrict__ DX, const uint8_t *__restrict__ mk, int H, int W, const int *__restrict__ box, const int *__restrict__ cnt,
                         int nt, int n16, int C, float f, float *__restrict__ gtap)
{
    const size_t id = TID;
    if (id >= (size_t)nt * C) return;
    const int t = (int)(id / C), c = (int)(id - (size_t)t * C);
    if (!cnt[t]) return;
    const int *b = box + 6 * t;
    const float g = f * DX[(size_t)c * n16 + t] / (float)cnt[t];
    for (int z = b[0]; z < b[0] + b[3]; z++)
        for (int y = b[1]; y < b[1] + b[4]; y++)
            for (int x = b[2]; x < b[2] + b[5]; x++) {
                const size_t v = ((size_t)z * H + y) * W + x;
                if (mk && mk[v]) continue;
                atomicAdd(gtap + v * C + c, g);
            }
}
/* gtap[cell[i]][c] += f DX[c][i] */
__global__ void ssl_scatter_k(const float *__restrict__ DX, const int *__restrict__ cell, int n, int n16, int C, float f, float *__restrict__ gtap)
{
    const size_t t = TID;
    if (t >= (size_t)n * C) return;
    const int i = (int)(t / C), c = (int)(t - (size_t)i * C);
    atomicAdd(gtap + (size_t)cell[i] * C + c, f * DX[(size_t)c * n16 + i]);
}

/* ---- the head's element-wise pieces ---- */
/* a = A + b: H = gelu(a), A = gelu'(a) (what the backward needs of a) */
/* A += b (the pre-activation is kept: the backward takes gelu' from it and recomputes gelu, so no activation buffer outlives the
   call), Hh = gelu(A) into a scratch the backward reuses (D1 / D2) */
__global__ void ssl_act_k(float *__restrict__ A, const float *__restrict__ b, float *__restrict__ Hh, size_t n, int C)
{
    const size_t t = TID;
    if (t >= n) return;
    const float a = A[t] + b[t % C];
    A[t] = a;
    Hh[t] = a * 0.5f * (1.f + erff(a * 0.70710678f));
}
__global__ void ssl_gelu_k(const float *__restrict__ A, float *__restrict__ Hh, size_t n)
{
    const size_t t = TID;
    if (t < n) { const float a = A[t]; Hh[t] = a * 0.5f * (1.f + erff(a * 0.70710678f)); }
}
/* thread per row: y = Y + b (stored), r = sqrt(|y|^2 + 1e-24), Z = y / r */
__global__ void ssl_norm_k(float *__restrict__ Y, const float *__restrict__ b, int n, int E, float *__restrict__ Z, float *__restrict__ R)
{
    const size_t i = TID;
    if (i >= (size_t)n) return;
    float q = 1e-24f;
    for (int e = 0; e < E; e++) {
        const float y = Y[i * E + e] + (b ? b[e] : 0.f);
        q += y * y;
    }
    const float r = sqrtf(q), ir = 1.f / r;
    R[i] = r;
    for (int e = 0; e < E; e++) Z[i * E + e] = (Y[i * E + e] + (b ? b[e] : 0.f)) * ir;
}
/* thread per token: DY^T [E][n] = (DZ^T - (dz . z) z) / r */
__global__ void ssl_normb_k(const float *__restrict__ DZ, const float *__restrict__ Z, const float *__restrict__ R, int n, int E, float *__restrict__ DY)
{
    const size_t i = TID;
    if (i >= (size_t)n) return;
    float dot = 0.f;
    for (int e = 0; e < E; e++) dot += DZ[(size_t)e * n + i] * Z[i * E + e];
    const float ir = 1.f / R[i];
    for (int e = 0; e < E; e++) DY[(size_t)e * n + i] = (DZ[(size_t)e * n + i] - dot * Z[i * E + e]) * ir;
}
/* thread per prototype: G_V += (dwn - (dwn . wn) wn) / |V| */
__global__ void ssl_wnb_k(const float *__restrict__ D, const float *__restrict__ Wn, const float *__restrict__ vn, int K, int E, float *__restrict__ G)
{
    const size_t k = TID;
    if (k >= (size_t)K) return;
    float dot = 0.f;
    for (int e = 0; e < E; e++) dot += D[k * E + e] * Wn[k * E + e];
    const float iv = 1.f / vn[k];
    for (int e = 0; e < E; e++) G[k * E + e] += (D[k * E + e] - dot * Wn[k * E + e]) * iv;
}
/* dst [N][M] = the transpose of src [M][N] */
__global__ void ssl_tr_k(const float *__restrict__ src, int M, int N, float *__restrict__ dst)
{
    const size_t t = TID;
    if (t >= (size_t)M * N) return;
    const size_t j = t / M, i = t - j * M;
    dst[t] = src[i * N + j];
}
/* D^T [C][n] *= A [n][C] (A holds gelu') */
__global__ void ssl_dact_k(float *__restrict__ D, const float *__restrict__ A, int C, int n)
{
    const size_t t = TID;
    if (t >= (size_t)C * n) return;
    const size_t j = t / n, i = t - j * n;
    const float a = A[i * C + j];
    D[t] *= 0.5f * (1.f + erff(a * 0.70710678f)) + a * expf(-0.5f * a * a) * 0.39894228f;   /* gelu'(a) */
}
__global__ void ssl_add_k(float *__restrict__ G, const float *__restrict__ S, size_t n)
{
    const size_t t = TID;
    if (t < n) G[t] += S[t];
}
/* block per row c of D^T [C][n]: G[c] += f sum_i D[c][i] */
__global__ void __launch_bounds__(256) ssl_rsum_k(const float *__restrict__ D, int n, float f, float *__restrict__ G)
{
    __shared__ float sh[8];
    const float *d = D + (size_t)blockIdx.x * n;
    float a = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) a += d[i];
    const float r = blk_sum(a, sh);
    if (!threadIdx.x) G[blockIdx.x] += f * r;
}
__global__ void __launch_bounds__(256) ssl_sumsq_k(const float *__restrict__ x, size_t n, double *out)
{
    float s = 0.f;
    for (size_t i = (size_t)blockIdx.x * 4096 + threadIdx.x, e = ((size_t)blockIdx.x + 1) * 4096; i < e && i < n; i += 256) s += x[i] * x[i];
    bsum(s, out);
}
__global__ void __launch_bounds__(256) ssl_dsq_k(const float *__restrict__ x, const float *__restrict__ y, size_t n, double *out)
{
    float s = 0.f;
    for (size_t i = (size_t)blockIdx.x * 4096 + threadIdx.x, e = ((size_t)blockIdx.x + 1) * 4096; i < e && i < n; i += 256) { const float d = x[i] - y[i]; s += d * d; }
    bsum(s, out);
}
__global__ void ssl_rescale_k(float *__restrict__ p, const float *__restrict__ pb, size_t n, float f)
{
    const size_t t = TID;
    if (t < n) p[t] = pb[t] + f * (p[t] - pb[t]);
}
__global__ void ssl_scal_k(float *__restrict__ x, size_t n, float f)
{
    const size_t t = TID;
    if (t < n) x[t] *= f;
}
__global__ void ssl_ema_k(float *__restrict__ T, const float *__restrict__ P, size_t n, float m)
{
    const size_t t = TID;
    if (t < n) T[t] = m * T[t] + (1.f - m) * P[t];
}

/* ---- the dense head's targets and loss ---- */
/* block per teacher row: Q = exp((l - 1) / tt); the usage count of the row's largest logit */
/* the dense Sinkhorn matrix Q is stored as bf16 (fp32's exponent range: exp((l - 1) / tt) reaches e^-50, below fp16's; 8 mantissa
   bits); every product and sum on it is fp32. qld / qst read and write either storage (the global queue's Q stays fp32) */
__device__ __forceinline__ float qld(const float *p, size_t i) { return p[i]; }
__device__ __forceinline__ float qld(const uint16_t *p, size_t i) { return __uint_as_float((unsigned)p[i] << 16); }
__device__ __forceinline__ void qst(float *p, size_t i, float x) { p[i] = x; }
__device__ __forceinline__ void qst(uint16_t *p, size_t i, float x)
{
    unsigned u = __float_as_uint(x);
    u += 0x7fffu + (u >> 16 & 1u);   /* round to nearest even (no NaN reaches it: E and Q are finite) */
    p[i] = (uint16_t)(u >> 16);
}
__global__ void __launch_bounds__(256) ssl_texp_k(const float *__restrict__ L, uint16_t *__restrict__ Q, int K, float itt, int *__restrict__ hist)
{
    __shared__ float sh[8];
    __shared__ int si[8];
    const float *l = L + (size_t)blockIdx.x * K;
    uint16_t *q = Q + (size_t)blockIdx.x * K;
    float m = -3.4028235e38f;
    int am = 0x7fffffff;
    for (int k = threadIdx.x; k < K; k += 256) {
        const float x = l[k];
        if (x > m) { m = x; am = k; }
        qst(q, k, expf((x - 1.f) * itt));
    }
    blk_max(m, &am, sh, si);
    if (!threadIdx.x && am < K) atomicAdd(hist + am, 1);
}
/* block per step row of Q after Sinkhorn: the usage count of the row's largest target */
__global__ void __launch_bounds__(256) ssl_qarg_k(const uint16_t *__restrict__ Q, int K, int *__restrict__ hist)
{
    __shared__ float sh[8];
    __shared__ int si[8];
    const uint16_t *q = Q + (size_t)blockIdx.x * K;
    float m = -3.4028235e38f;
    int am = 0x7fffffff;
    for (int k = threadIdx.x; k < K; k += 256) { const float x = qld(q, k); if (x > m) { m = x; am = k; } }
    blk_max(m, &am, sh, si);
    if (!threadIdx.x && am < K) atomicAdd(hist + am, 1);
}
/* block per step row of Q after Sinkhorn: out += its entropy, log S - sum q log q / S (S its sum) */
__global__ void __launch_bounds__(256) ssl_qent_k(const uint16_t *__restrict__ Q, int K, double *__restrict__ out)
{
    __shared__ float sh[8];
    const uint16_t *q = Q + (size_t)blockIdx.x * K;
    float a = 0.f, b = 0.f;
    for (int k = threadIdx.x; k < K; k += 256) { const float x = qld(q, k); a += x; if (x > 0.f) b += x * logf(x); }
    const float S = blk_sum(a, sh), T = blk_sum(b, sh);
    if (!threadIdx.x && S > 0.f) atomicAdd(out, (double)(logf(S) - T / S));
}
/* out[k] += sum over the block's rows of u_i E[i][k]; grid (columns / 256, rows / RS) */
enum { RS = 64 };
template <typename T> __global__ void ssl_colsum_k(const T *__restrict__ Eq, const float *__restrict__ u, int N, int K, double *__restrict__ out)
{
    const int k = blockIdx.x * 256 + threadIdx.x, i0 = blockIdx.y * RS, i1 = min(N, i0 + RS);
    if (k >= K) return;
    float a = 0.f;
    for (int i = i0; i < i1; i++) a += u[i] * qld(Eq, (size_t)i * K + k);
    atomicAdd(out + k, (double)a);
}
__global__ void ssl_vfin_k(double *__restrict__ cs, int K, float *__restrict__ v)
{
    const int k = (int)TID;
    if (k >= K) return;
    v[k] = cs[k] > 0 ? (float)(1.0 / ((double)K * cs[k])) : 0.f;
    cs[k] = 0;
}
/* block per row: u_i = 1 / (N sum_k E[i][k] v_k) (v nullptr: 1) */
template <typename T> __global__ void __launch_bounds__(256) ssl_rowu_k(const T *__restrict__ Eq, const float *__restrict__ v, int N, int K, float *__restrict__ u)
{
    __shared__ float sh[8];
    const T *e = Eq + (size_t)blockIdx.x * K;
    float a = 0.f;
    for (int k = threadIdx.x; k < K; k += 256) a += qld(e, k) * (v ? v[k] : 1.f);
    const float r = blk_sum(a, sh);
    if (!threadIdx.x) u[blockIdx.x] = r > 0.f ? 1.f / ((float)N * r) : 0.f;
}
/* Q = Nt u E v on the first n rows (Nt: the rows Sinkhorn ran over, the queue's included) */
template <typename T> __global__ void ssl_qfin_k(T *__restrict__ Eq, const float *__restrict__ u, const float *__restrict__ v, int n, int Nt, int K)
{
    const size_t t = TID;
    if (t >= (size_t)n * K) return;
    const size_t i = t / K, k = t - i * K;
    qst(Eq, t, qld(Eq, t) * (float)Nt * u[i] * (v ? v[k] : 1.f));
}
/* the queue's rows: E = exp((l - 1) / tt) in place */
__global__ void ssl_qexpc_k(const float *__restrict__ S, uint16_t *__restrict__ Q, size_t n, float itt)   /* queue rows' logits -> bf16 E */
{
    const size_t t = TID;
    if (t < n) qst(Q, t, expf((S[t] - 1.f) * itt));
}
__global__ void ssl_qexp_k(float *__restrict__ Q, size_t n, float itt)
{
    const size_t t = TID;
    if (t < n) Q[t] = expf((Q[t] - 1.f) * itt);
}
__global__ void ssl_fill_k(float *__restrict__ x, size_t n, float a)
{
    const size_t t = TID;
    if (t < n) x[t] = a;
}
/* block per student token i: p = softmax(L[i] / ts), q = Q[row[i]]: loss -sum q log p, dL/dl = (sum(q) p - q) / ts into L's own row
   (in place: each element is read before its thread writes it; the logits are not needed after); acc[0] += the loss, acc[1] +=
   (argmax p == argmax q). Padded rows (i >= n): zero gradient */
__global__ void __launch_bounds__(256) ssl_dloss_k(float *L, const uint16_t *__restrict__ Q, const int *__restrict__ row, int n, int K,
                                               float its, double *__restrict__ acc, float *__restrict__ tl)
{
    __shared__ float sh[8];
    __shared__ int si[8];
    const int i = blockIdx.x;
    if (i >= n) {
        for (int k = threadIdx.x; k < K; k += 256) L[(size_t)i * K + k] = 0.f;
        return;
    }
    float *l = L + (size_t)i * K;
    const uint16_t *q = Q + (size_t)row[i] * K;
    float m = -3.4028235e38f, qm = -3.4028235e38f, sq = 0.f;
    int am = 0x7fffffff, aq = 0x7fffffff;
    for (int k = threadIdx.x; k < K; k += 256) {
        const float x = l[k], y = qld(q, k);
        if (x > m) { m = x; am = k; }
        if (y > qm) { qm = y; aq = k; }
        sq += y;
    }
    m = blk_max(m, &am, sh, si);
    blk_max(qm, &aq, sh, si);
    sq = blk_sum(sq, sh);
    float z = 0.f;
    for (int k = threadIdx.x; k < K; k += 256) z += expf((l[k] - m) * its);
    const float lz = logf(blk_sum(z, sh));
    float loss = 0.f;
    for (int k = threadIdx.x; k < K; k += 256) {
        const float lp = (l[k] - m) * its - lz, y = qld(q, k);
        loss -= y * lp;
        l[k] = (sq * expf(lp) - y) * its;
    }
    loss = blk_sum(loss, sh);
    if (!threadIdx.x) {
        tl[i] = loss;
        atomicAdd(acc, (double)loss);
        if (am == aq) atomicAdd(acc + 1, 1.0);
    }
}

/* ---- MGM ---- */
__global__ void __launch_bounds__(256) ssl_mgmcnt_k(const uint8_t *__restrict__ tg, const uint8_t *__restrict__ mk, size_t V, double *out)
{
    const size_t v = TID;
    bsum(v < V && mk[v] && tg[v] ? 1.0 : 0.0, out);
}
/* acc[0]: the count (from ssl_mgmcnt_k); acc[1] += the loss sum, acc[2] += the gradient's sum of squares; id (or nullptr): per crop id
   the loss sum and count into mid [2 SSL_MAXID], through a block histogram in shared memory */
__global__ void __launch_bounds__(256) ssl_mgm_k(const float *lg, const uint8_t *__restrict__ tg, const uint8_t *__restrict__ mk, size_t V,
                                             float *g, double *acc, const uint8_t *__restrict__ id, double *mid)
{
    __shared__ float hs[2 * SSL_MAXID];
    if (id) {
        for (int j = threadIdx.x; j < 2 * SSL_MAXID; j += 256) hs[j] = 0.f;
        __syncthreads();
    }
    const size_t v = TID;
    float loss = 0.f, ss = 0.f;
    if (v < V) {
        float z[SSL_BINS], m = -3.4028235e38f, Z = 0.f;
#pragma unroll
        for (int k = 0; k < SSL_BINS; k++) { z[k] = lg[k * V + v]; m = fmaxf(m, z[k]); }
        if (mk[v] && tg[v]) {
            const float inm = (float)(1.0 / acc[0]);
            const int b = tg[v] >> 4;
#pragma unroll
            for (int k = 0; k < SSL_BINS; k++) Z += (z[k] = expf(z[k] - m));
            const float iz = 1.f / Z;
            float pb = 0.f;
#pragma unroll
            for (int k = 0; k < SSL_BINS; k++) {
                const float p = z[k] * iz, d = (p - (k == b ? 1.f : 0.f)) * inm;
                if (k == b) pb = p;
                g[k * V + v] = d;
                ss += d * d;
            }
            loss = -logf(pb);
            if (id) { atomicAdd(hs + 2 * id[v], loss); atomicAdd(hs + 2 * id[v] + 1, 1.f); }
        } else {
#pragma unroll
            for (int k = 0; k < SSL_BINS; k++) g[k * V + v] = 0.f;
        }
    }
    bsum(loss, acc + 1);
    bsum(ss, acc + 2);
    if (id) {
        __syncthreads();
        for (int j = threadIdx.x; j < SSL_MAXID; j += 256)
            if (hs[2 * j + 1] > 0.f) { atomicAdd(mid + 2 * j, (double)hs[2 * j]); atomicAdd(mid + 2 * j + 1, (double)hs[2 * j + 1]); }
    }
}

/* thread per (voxel, half of the 32 channels): planes g [K][V] times sc[k] -> one MX4 block per voxel (elem.cu's add_k: the two
   lanes of a voxel share the block's scale) */
/* ssl_rows_ce: per voxel ref.c's class-set loss in fp32 with setloss's (elem.cu) forms; acc[0] = sum of weights (ssl_wsum_k),
   acc[1] += the loss sum, acc[2] += the gradient's sum of squares, acc[3] += the voxels refused */
__global__ void __launch_bounds__(256) ssl_wsum_k(const uint8_t *__restrict__ wt, size_t V, double *out)
{
    const size_t v = TID;
    bsum(v < V ? (double)wt[v] : 0.0, out);
}
__global__ void __launch_bounds__(256) ssl_rce_k(const float *lg, const uint8_t *__restrict__ set, const uint8_t *__restrict__ wt, size_t V, int nr,
                                             float *g, double *acc)
{
    const size_t v = TID;
    float loss = 0.f, ss = 0.f, bad = 0.f;
    if (v < V) {
        const unsigned all = (1u << nr) - 1, S = set[v] & all, w = wt[v];
        float z[8], e[8], es[8], m = -3.4028235e38f, ms = -3.4028235e38f, Z = 0.f, ZS = 0.f, ZN = 0.f;
        for (int k = 0; k < nr; k++) { z[k] = lg[k * V + v]; m = fmaxf(m, z[k]); if (S >> k & 1) ms = fmaxf(ms, z[k]); }
        if (w && !S) bad = 1.f;
        if (w && S) {
            const float wn = (float)w * (float)(1.0 / fmax(acc[0], 1.0));
            for (int k = 0; k < nr; k++) {
                Z += (e[k] = expf(z[k] - m));
                ZS += (es[k] = S >> k & 1 ? expf(z[k] - ms) : 0.f);
                if (!(S >> k & 1)) ZN += e[k];
            }
            const float iz = 1.f / Z, pn = ZN * iz, ps = pn / ZS;
            loss = (float)w * (pn < 0.5f ? -log1pf(-pn) : (m - ms) + (logf(Z) - logf(ZS)));
            for (int k = 0; k < nr; k++) {
                const float d = S == all ? 0.f : S >> k & 1 ? -(wn * es[k] * ps) : wn * e[k] * iz;
                g[k * V + v] = d;
                ss += d * d;
            }
        } else
            for (int k = 0; k < nr; k++) g[k * V + v] = 0.f;
    }
    bsum(loss, acc + 1);
    bsum(ss, acc + 2);
    bsum(bad, acc + 3);
}
__global__ void __launch_bounds__(256) ssl_rclear_k(float *g, int K, size_t V, const uint8_t *__restrict__ skip, unsigned live)
{
    const size_t v = TID;
    if (v >= V) return;
    const int sk = skip && skip[v];
    for (int k = 0; k < K; k++) if (sk || !(live >> k & 1)) g[k * V + v] = 0.f;
}
__global__ void ssl_gzpack_k(const float *__restrict__ g, int K, const float *__restrict__ sc, size_t V, uint32_t seed, uint8_t *__restrict__ gz)
{
    const size_t i = TID, v = i >> 1;
    const int h = (int)(i & 1);
    const bool ok = v < V;
    float va[16];
    unsigned am = 0;
    if (ok) {
#pragma unroll
        for (int j = 0; j < 16; j++) {
            const int c = 16 * h + j;
            float x = c < K ? g[(size_t)c * V + v] * sc[c] : 0.f;
            if (fabsf(x) < 1.17549435e-38f) x = copysignf(0.f, x);   /* mx_amax's flush, as the host */
            va[j] = x;
            am = amax_u(am, x);
        }
    }
    am = max(am, __shfl_xor_sync(0xffffffffu, am, 1));
    if (!ok) return;
    const int e = mx_exp(__uint_as_float(am));
    unsigned w[2];
    mx4_enc16(va, exp2i(-e), seed, v * 4 + 2 * h, w);
    *(uint2 *)(gz + v * 16 + 8 * h) = make_uint2(w[0], w[1]);
    if (!h) gz[V * 16 + v] = (uint8_t)(e + 127);
}

/* ---- ssl_head_rows16: the head's row groups on the fp16 logit planes, without fp32 gradient planes ----
   One voxel's ink group (rows 0-2, ssl_rce_k's class-set loss with nr 3) and grey group (rows 3-18, ssl_mgm_k's): the losses and the
   gradients, computed again in the pack pass rather than stored */
__device__ __forceinline__ float hr_ink(const uint16_t *lg, size_t V, size_t v, unsigned S, unsigned w, float wn, float *d)
{
    float z[3], e[3], es[3], m = -3.4028235e38f, ms = -3.4028235e38f, Z = 0.f, ZS = 0.f, ZN = 0.f;
#pragma unroll
    for (int k = 0; k < 3; k++) { z[k] = lg_ld(lg, (size_t)k * V + v); m = fmaxf(m, z[k]); if (S >> k & 1) ms = fmaxf(ms, z[k]); }
#pragma unroll
    for (int k = 0; k < 3; k++) {
        Z += (e[k] = expf(z[k] - m));
        ZS += (es[k] = S >> k & 1 ? expf(z[k] - ms) : 0.f);
        if (!(S >> k & 1)) ZN += e[k];
    }
    const float iz = 1.f / Z, pn = ZN * iz, ps = pn / ZS;
#pragma unroll
    for (int k = 0; k < 3; k++) d[k] = S == 7u ? 0.f : S >> k & 1 ? -(wn * es[k] * ps) : wn * e[k] * iz;
    return (float)w * (pn < 0.5f ? -log1pf(-pn) : (m - ms) + (logf(Z) - logf(ZS)));
}
__device__ __forceinline__ float hr_grey(const uint16_t *lg, size_t V, size_t v, int b, float inm, float *d)
{
    float z[SSL_BINS], m = -3.4028235e38f, Z = 0.f;
#pragma unroll
    for (int k = 0; k < SSL_BINS; k++) { z[k] = lg_ld(lg, (size_t)(REF_ROW_GREY + k) * V + v); m = fmaxf(m, z[k]); }
#pragma unroll
    for (int k = 0; k < SSL_BINS; k++) Z += (z[k] = expf(z[k] - m));
    const float iz = 1.f / Z;
#pragma unroll
    for (int k = 0; k < SSL_BINS; k++) d[k] = (z[k] * iz - (k == b ? 1.f : 0.f)) * inm;
    return -logf(z[b] * iz);
}
/* pass 1. acc: [0] sum of the ink weights (ssl_wsum_k), [1] += ink loss, [2] += its gradient's sum of squares, [3] += refused voxels,
   [4] MGM's count (ssl_mgmcnt_k), [5] += MGM loss, [6] += its sum of squares. set / tg nullptr: that group is off */
__global__ void __launch_bounds__(256) ssl_hrloss_k(const uint16_t *__restrict__ lg, size_t V, const uint8_t *__restrict__ set, const uint8_t *__restrict__ wt,
                                                  const uint8_t *__restrict__ tg, const uint8_t *__restrict__ mk, double *acc,
                                                  const uint8_t *__restrict__ id, double *mid)   /* id: MGM sums per crop id (ssl_mgm_ids), as ssl_mgm_k */
{
    __shared__ float hs[2 * SSL_MAXID];
    if (id) {
        for (int j = threadIdx.x; j < 2 * SSL_MAXID; j += 256) hs[j] = 0.f;
        __syncthreads();
    }
    const size_t v = TID;
    float li = 0.f, si = 0.f, bad = 0.f, lm = 0.f, sm = 0.f, d[SSL_BINS];
    if (v < V && set) {
        const unsigned S = set[v] & 7u, w = wt[v];
        if (w && !S) bad = 1.f;
        if (w && S) {
            li = hr_ink(lg, V, v, S, w, (float)w * (float)(1.0 / fmax(acc[0], 1.0)), d);
            for (int k = 0; k < 3; k++) si += d[k] * d[k];
        }
    }
    if (v < V && tg && mk[v] && tg[v]) {
        lm = hr_grey(lg, V, v, tg[v] >> 4, (float)(1.0 / acc[4]), d);
        for (int k = 0; k < SSL_BINS; k++) sm += d[k] * d[k];
        if (id) { atomicAdd(hs + 2 * id[v], lm); atomicAdd(hs + 2 * id[v] + 1, 1.f); }
    }
    bsum(li, acc + 1); bsum(si, acc + 2); bsum(bad, acc + 3); bsum(lm, acc + 5); bsum(sm, acc + 6);
    if (id) {
        __syncthreads();
        for (int j = threadIdx.x; j < SSL_MAXID; j += 256)
            if (hs[2 * j + 1] > 0.f) { atomicAdd(mid + 2 * j, (double)hs[2 * j]); atomicAdd(mid + 2 * j + 1, (double)hs[2 * j + 1]); }
    }
}
/* pass 2, a thread per (voxel, half of the 32 channels): each live group's gradient times its balancer scale (sc: ink, grey,
   geometry), the geometry rows from gs [8][V] (fp32, sgeo_loss's gradient in place), zero elsewhere and at skipped voxels; packed
   as ssl_gzpack_k */
__global__ void ssl_hrpack_k(const uint16_t *__restrict__ lg, size_t V, int K, const uint8_t *__restrict__ set, const uint8_t *__restrict__ wt,
                             const uint8_t *__restrict__ tg, const uint8_t *__restrict__ mk, const float *__restrict__ gs, const uint8_t *__restrict__ skip,
                             const double *__restrict__ acc, float fi, float fm, float fg, uint32_t seed, uint8_t *__restrict__ gz)
{
    const size_t i = TID, v = i >> 1;
    const int h = (int)(i & 1);
    const bool ok = v < V;
    float va[16], di[3] = {0.f, 0.f, 0.f}, dg[SSL_BINS];
    unsigned am = 0;
    if (ok) {
        const bool sk = skip && skip[v];
        bool gi = false, gg = false;
        if (!sk && set) {
            const unsigned S = set[v] & 7u, w = wt[v];
            if (w && S) { hr_ink(lg, V, v, S, w, (float)w * (float)(1.0 / fmax(acc[0], 1.0)), di); gi = true; }
        }
        if (!sk && tg && mk[v] && tg[v]) { hr_grey(lg, V, v, tg[v] >> 4, (float)(1.0 / acc[4]), dg); gg = true; }
#pragma unroll
        for (int j = 0; j < 16; j++) {
            const int c = 16 * h + j;
            float x = 0.f;
            if (c < K && !sk) {
                if (c < REF_ROW_GREY) x = gi ? di[c] * fi : 0.f;
                else if (c < REF_ROW_SURF) x = gg ? dg[c - REF_ROW_GREY] * fm : 0.f;
                else if (c >= REF_ROW_GEOM && gs) x = gs[(size_t)(c - REF_ROW_GEOM) * V + v] * fg;
            }
            if (fabsf(x) < 1.17549435e-38f) x = copysignf(0.f, x);   /* mx_amax's flush, as the host */
            va[j] = x;
            am = amax_u(am, x);
        }
    }
    am = max(am, __shfl_xor_sync(0xffffffffu, am, 1));
    if (!ok) return;
    const int e = mx_exp(__uint_as_float(am));
    unsigned w[2];
    mx4_enc16(va, exp2i(-e), seed, v * 4 + 2 * h, w);
    *(uint2 *)(gz + v * 16 + 8 * h) = make_uint2(w[0], w[1]);
    if (!h) gz[V * 16 + v] = (uint8_t)(e + 127);
}
__global__ void ssl_widen_k(const uint16_t *__restrict__ lg, size_t n, float *__restrict__ out)
{
    const size_t t = TID;
    if (t < n) out[t] = lg_ld(lg, t);
}
/* ---- the device state ---- */
enum { NSC = 8 };
struct sslg {
    ssl_cfg c;
    int NR, NQ, KM, CM;              /* rows of the work buffers and of the dense targets (multiples of 16), the larger K and input width */
    size_t np, bytes;
    char *base;
    gopt *go[2];                     /* one optimiser per head (the guard holds one head at a time) */
    float *P, *T, *G, *EM, *PB;      /* PB: rel, the masters before the optimiser's step */
    double *RS;                      /* rel: per tensor the reference's and the step's sums of squares */
    float *X, *A1, *A2, *Y, *Z, *R, *Wn, *vn, *L, *D1, *D2, *DY, *DZ, *DZX, *DX, *WT, *SC, *XT, *U, *VV;
    uint16_t *Q;                     /* the dense Sinkhorn matrix [NQ + dq][kd], bf16 (qld / qst) */
    float *GQ, *GQP, *GQQ, *GU;      /* global queue: ring [gq][emb]; the step's teacher global embeddings by slot; Sinkhorn's E [slots + gq][kg]; u */
    float *DQ, *DQP;                 /* the dense queue's ring [dq][emb]; this step's teacher rows [NQ][emb] (pushed by ssl_apply) */
    float *TL;                       /* the last dense call's per-token iBOT [NR] (ssl_tok_losses) */
    float *GS;                       /* ssl_head_rows16: the geometry rows widened to fp32 [8][V] (grown on demand, outside the arena) */
    size_t gsn;
    double *MID;                     /* MGM's per-id loss sums and counts [2 SSL_MAXID] (ssl_mgm_ids) */
    double *cs, *sc;
    double *TH;                      /* the dense targets' per-row entropy, summed until ssl_monitor reads it */
    int *hist, *histt, *idx, *box, *cnt;   /* histt: the dense targets' argmax usage */
    float *hf;                       /* host scratch (floats): the global head's logits / gradients, the embeddings */
    double *hd;
};
static size_t al(size_t b) { return (b + 255) & ~(size_t)255; }
static size_t mx(size_t a, size_t b) { return a > b ? a : b; }
static size_t plan(sslg *d, char *base)
{
    const ssl_cfg *c = &d->c;
    const int nrg = p16(c->max_tok > c->max_slot ? c->max_tok : c->max_slot);
    d->NQ = p16(c->max_row);
    d->NR = d->NQ > nrg ? d->NQ : nrg;
    d->KM = c->kg > c->kd ? c->kg : c->kd;
    d->CM = c->cg > c->cd ? c->cg : c->cd;
    d->np = ssl_hsize(c, 0) + ssl_hsize(c, 1);
    const size_t NR = d->NR, KM = d->KM, CM = d->CM, H = c->hid, E = c->emb;
    /* the logits of the two heads need not both be NR x KM: the dense head has NQ rows of kd, the global head nrg rows of kg */
    const size_t nl = mx((size_t)d->NQ * c->kd, (size_t)nrg * c->kg);
    size_t at = 0;
#define TAKE(p, T, cnt) ((p) = (T *)(base ? base + at : nullptr), at += al((size_t)(cnt) * sizeof(T)))
    TAKE(d->P, float, d->np); TAKE(d->T, float, d->np); TAKE(d->G, float, d->np); TAKE(d->EM, float, d->np);
    TAKE(d->PB, float, c->rel ? d->np : 0); TAKE(d->RS, double, 4 * SSL_NT);
    TAKE(d->X, float, NR * CM);
    TAKE(d->A1, float, NR * H); TAKE(d->A2, float, NR * H);   /* pre-activations; gelu of them lives in D1 / D2 for a while */
    TAKE(d->Y, float, NR * E); TAKE(d->Z, float, NR * E); TAKE(d->R, float, NR);
    TAKE(d->Wn, float, KM * E); TAKE(d->vn, float, KM);
    TAKE(d->L, float, nl);   /* the logits, then the gradient at them in place (no transposed copy: bwd reads it as it is) */
    TAKE(d->D1, float, NR * H); TAKE(d->D2, float, NR * H);
    TAKE(d->DY, float, NR * E); TAKE(d->DZ, float, NR * E); TAKE(d->DZX, float, (size_t)nrg * E); TAKE(d->DX, float, NR * CM);
    TAKE(d->WT, float, mx(mx(E * KM, H * E), mx(H * H, CM * H)));
    TAKE(d->SC, float, mx(mx(KM * E, E * H), mx(H * H, H * CM)));
    /* Q: the step's rows, then the queue's (Sinkhorn runs over both; the targets are the first rows) */
    TAKE(d->Q, uint16_t, ((size_t)d->NQ + c->dq) * c->kd); TAKE(d->XT, float, (size_t)d->NQ * c->cd);
    TAKE(d->U, float, NR + c->dq); TAKE(d->VV, float, KM);
    {
        const size_t G = (size_t)c->gq, ns = (size_t)p16(c->max_slot);
        TAKE(d->GQ, float, G * E); TAKE(d->GQP, float, G ? ns * E : 0); TAKE(d->GQQ, float, G ? (ns + G) * c->kg : 0); TAKE(d->GU, float, G ? ns + G : 0);
    }
    TAKE(d->DQ, float, (size_t)c->dq * E); TAKE(d->DQP, float, c->dq ? (size_t)d->NQ * E : 0);
    TAKE(d->cs, double, KM); TAKE(d->sc, double, NSC);
    TAKE(d->TL, float, NR); TAKE(d->MID, double, 2 * SSL_MAXID);
    TAKE(d->TH, double, 1); TAKE(d->hist, int, c->kd); TAKE(d->histt, int, c->kd); TAKE(d->idx, int, 2 * NR); TAKE(d->box, int, 6 * (size_t)nrg); TAKE(d->cnt, int, nrg);
#undef TAKE
    return at;
}
static size_t seg_bytes(const ssl_cfg *c, size_t np)
{
    size_t b = 0;
    (void)np;
    for (int h = 0; h < 2; h++) {
        const size_t n = ssl_hsize(c, h);
        const opt_seg seg = {0, 0, 0, 0, n};
        b += gopt_bytes(c->opt, OM_QUINTIC, &seg, 1, n);   /* (the heads' optimisers keep the default map) */
    }
    return b;
}
ULTRA_C size_t sslg_bytes(const ssl_cfg *c)
{
    sslg d = {};
    d.c = *c;
    d.c.gq = ssl_gq_resolve(c);
    const size_t b = plan(&d, nullptr);
    return b + seg_bytes(c, d.np);
}
ULTRA_C struct sslg *sslg_open(ssl *s)
{
    sslg *d = (sslg *)calloc(1, sizeof *d);
    d->c = s->c;
    GPU_CK(cudaSetDevice(s->gpu));
    d->bytes = plan(d, nullptr);
    GPU_CK(cudaMalloc((void **)&d->base, d->bytes));
    plan(d, d->base);
    GPU_CK(cudaMemset(d->base, 0, d->bytes));
    for (int h = 0; h < 2; h++) {
        const size_t n = ssl_hsize(&s->c, h);
        const opt_seg seg = {0, 0, 0, 0, n};
        d->go[h] = gopt_open(s->c.opt, &seg, 1, n);
        gopt_lr(d->go[h], s->c.rel ? 1.0 : s->c.lr);   /* rel: the direction only */
    }
    const int nrg = p16(s->c.max_tok > s->c.max_slot ? s->c.max_tok : s->c.max_slot);
    d->hf = (float *)malloc(((size_t)nrg * d->c.kg + (size_t)d->NR * d->c.emb + (size_t)d->NR * d->CM) * 4);
    d->hd = (double *)malloc(((size_t)nrg * d->c.kg * 2 + (size_t)nrg * d->c.emb * 2) * 8);
    s->d = d;
    sslg_up(s);
    gpu_up(d->EM, s->p, d->np * 4);
    return d;
}
ULTRA_C void sslg_close(struct sslg *d)
{
    gopt_close(d->go[0]); gopt_close(d->go[1]);
    GPU_CK(cudaFree(d->base));
    if (d->GS) GPU_CK(cudaFree(d->GS));
    free(d->hf); free(d->hd);
    free(d);
}
ULTRA_C void sslg_up(ssl *s)
{
    gpu_up(s->d->P, s->p, s->np * 4); gpu_up(s->d->T, s->t, s->np * 4);
    if (s->c.dq) gpu_up(s->d->DQ, s->dqz, (size_t)s->c.dq * s->c.emb * 4);
    if (s->c.gq) gpu_up(s->d->GQ, s->gqz, (size_t)s->c.gq * s->c.emb * 4);
}
ULTRA_C void sslg_dqdown(ssl *s) { if (s->c.dq) gpu_down(s->dqz, s->d->DQ, (size_t)s->c.dq * s->c.emb * 4); }
ULTRA_C void sslg_down(ssl *s) { gpu_down(s->p, s->d->P, s->np * 4); gpu_down(s->t, s->d->T, s->np * 4); gpu_down(s->g, s->d->G, s->np * 4); sslg_dqdown(s); sslg_gqdown(s); }
ULTRA_C void sslg_dqcopy(ssl *s, int to, int from, int n)
{
    const size_t E = (size_t)s->c.emb;
    GPU_CK(cudaMemcpyAsync(s->d->DQ + (size_t)to * E, s->d->DQP + (size_t)from * E, (size_t)n * E * 4, cudaMemcpyDeviceToDevice, 0));
}
ULTRA_C size_t sslg_state(ssl *s, void *buf)
{
    const size_t n0 = gopt_state(s->d->go[0], buf);
    return n0 + gopt_state(s->d->go[1], buf ? (char *)buf + n0 : nullptr);
}
ULTRA_C void sslg_restore(ssl *s, const void *buf, size_t n)
{
    const size_t n0 = gopt_state(s->d->go[0], nullptr);
    gopt_restore(s->d->go[0], buf, n0);
    gopt_restore(s->d->go[1], (const char *)buf + n0, n - n0);
    for (int h = 0; h < 2; h++) gopt_lr(s->d->go[h], s->c.rel ? 1.0 : s->c.lr);   /* the step rule is this configuration's */
}
ULTRA_C void sslg_usage(ssl *s)
{
    sslg *d = s->d;
    const int K = s->c.kd;
    int *h = (int *)malloc((size_t)K * sizeof(int));
    gpu_down(h, d->hist, (size_t)K * sizeof(int));
    GPU_CK(cudaMemset(d->hist, 0, (size_t)K * sizeof(int)));
    for (int k = 0; k < K; k++) s->hd[k] += h[k];
    double th;
    gpu_down(&th, d->TH, 8);
    GPU_CK(cudaMemset(d->TH, 0, 8));
    s->th_d += th;
    gpu_down(h, d->histt, (size_t)K * sizeof(int));
    GPU_CK(cudaMemset(d->histt, 0, (size_t)K * sizeof(int)));
    for (int k = 0; k < K; k++) s->hdt[k] += h[k];
    free(h);
}

/* ---- one head: forward of n16 rows of X under parameters P; the logits into L (nullptr: none wanted) ---- */
static void fwd(sslg *d, int h, const float *P, const float *X, int n16, float *L)
{
    const ssl_cfg *c = &d->c;
    const int ci = ssl_cin(c, h), K = ssl_k(c, h), H = c->hid, E = c->emb;
    size_t o[SSL_NT + 1];
    ssl_lay(c, h, o);
    gopt_mm(X, P + o[SSL_W1], nullptr, d->A1, n16, H, ci, 1, 1.f, 0.f);
    ssl_act_k<<<nblk((size_t)n16 * H), 256>>>(d->A1, P + o[SSL_B1], d->D1, (size_t)n16 * H, H);   /* h1 in D1 */
    gopt_mm(d->D1, P + o[SSL_W2], nullptr, d->A2, n16, H, H, 1, 1.f, 0.f);
    ssl_act_k<<<nblk((size_t)n16 * H), 256>>>(d->A2, P + o[SSL_B2], d->D2, (size_t)n16 * H, H);   /* h2 in D2 */
    gopt_mm(d->D2, P + o[SSL_W3], nullptr, d->Y, n16, E, H, 1, 1.f, 0.f);
    ssl_norm_k<<<nblk(n16), 256>>>(d->Y, P + o[SSL_B3], n16, E, d->Z, d->R);
    if (!L) return;
    ssl_norm_k<<<nblk(K), 256>>>((float *)(P + o[SSL_V]), nullptr, K, E, d->Wn, d->vn);
    gopt_mm(d->Z, d->Wn, nullptr, L, n16, K, E, 1, 1.f, 0.f);
}
/* the backward of fwd: L [n16][K] the gradient at the logits (in fwd's layout), dzx [E][n16] a further gradient at z (or nullptr);
   G += nm x the parameter gradient; DX [ci][n16] = the gradient at the input (not yet times nm). DZ holds z^T first, then dz^T */
static void bwd(sslg *d, int h, const float *P, const float *X, int n16, float nm, const float *dzx)
{
    const ssl_cfg *c = &d->c;
    const int ci = ssl_cin(c, h), K = ssl_k(c, h), H = c->hid, E = c->emb;
    size_t o[SSL_NT + 1];
    ssl_lay(c, h, o);
    ssl_tr_k<<<nblk((size_t)n16 * E), 256>>>(d->Z, n16, E, d->DZ);                     /* z^T */
    gopt_mm(d->DZ, d->L, nullptr, d->WT, E, K, n16, 0, nm, 0.f);                       /* dwn^T = z^T dl */
    ssl_tr_k<<<nblk((size_t)E * K), 256>>>(d->WT, E, K, d->SC);                        /* dwn [K][E] */
    ssl_wnb_k<<<nblk(K), 256>>>(d->SC, d->Wn, d->vn, K, E, d->G + o[SSL_V]);
    ssl_tr_k<<<nblk((size_t)K * E), 256>>>(d->Wn, K, E, d->WT);
    gopt_mm(d->WT, d->L, dzx, d->DZ, E, n16, K, 1, 1.f, dzx ? 1.f : 0.f);             /* dz^T = wn^T dl^T (+ dzx): dl as [n16][K] */
    ssl_normb_k<<<nblk(n16), 256>>>(d->DZ, d->Z, d->R, n16, E, d->DY);
    ssl_gelu_k<<<nblk((size_t)n16 * H), 256>>>(d->A2, d->D2, (size_t)n16 * H);       /* h2 again (D2 is free until dh1) */
    gopt_mm(d->DY, d->D2, nullptr, d->SC, E, H, n16, 0, nm, 0.f);                      /* dW3 */
    ssl_add_k<<<nblk((size_t)E * H), 256>>>(d->G + o[SSL_W3], d->SC, (size_t)E * H);
    ssl_rsum_k<<<E, 256>>>(d->DY, n16, nm, d->G + o[SSL_B3]);
    ssl_tr_k<<<nblk((size_t)E * H), 256>>>(P + o[SSL_W3], E, H, d->WT);
    gopt_mm(d->WT, d->DY, nullptr, d->D1, H, n16, E, 0, 1.f, 0.f);                     /* dh2^T */
    ssl_dact_k<<<nblk((size_t)H * n16), 256>>>(d->D1, d->A2, H, n16);
    ssl_gelu_k<<<nblk((size_t)n16 * H), 256>>>(d->A1, d->D2, (size_t)n16 * H);       /* h1 again, into D2 until dh1 overwrites it */
    gopt_mm(d->D1, d->D2, nullptr, d->SC, H, H, n16, 0, nm, 0.f);                      /* dW2 */
    ssl_add_k<<<nblk((size_t)H * H), 256>>>(d->G + o[SSL_W2], d->SC, (size_t)H * H);
    ssl_rsum_k<<<H, 256>>>(d->D1, n16, nm, d->G + o[SSL_B2]);
    ssl_tr_k<<<nblk((size_t)H * H), 256>>>(P + o[SSL_W2], H, H, d->WT);
    gopt_mm(d->WT, d->D1, nullptr, d->D2, H, n16, H, 0, 1.f, 0.f);                     /* dh1^T */
    ssl_dact_k<<<nblk((size_t)H * n16), 256>>>(d->D2, d->A1, H, n16);
    gopt_mm(d->D2, X, nullptr, d->SC, H, ci, n16, 0, nm, 0.f);                         /* dW1 */
    ssl_add_k<<<nblk((size_t)H * ci), 256>>>(d->G + o[SSL_W1], d->SC, (size_t)H * ci);
    ssl_rsum_k<<<H, 256>>>(d->D2, n16, nm, d->G + o[SSL_B1]);
    ssl_tr_k<<<nblk((size_t)H * ci), 256>>>(P + o[SSL_W1], H, ci, d->WT);
    gopt_mm(d->WT, d->D2, nullptr, d->DX, ci, n16, H, 0, 1.f, 0.f);                    /* dx^T */
}
/* gtap (n floats) times the balancer's scale of slot */
static void balance(ssl *s, int slot, float *gtap, size_t n)
{
    sslg *d = s->d;
    double ss;
    GPU_CK(cudaMemsetAsync(d->sc, 0, 8, 0));
    ssl_sumsq_k<<<(unsigned)((n + 4095) / 4096), 256>>>(gtap, n, d->sc);
    gpu_down(&ss, d->sc, 8);
    const float f = ssl_balance(s, slot, ss, n);
    if (f != 1.f) ssl_scal_k<<<nblk(n), 256>>>(gtap, n, f);
}

ULTRA_C void sslg_begin(ssl *s) { GPU_CK(cudaMemsetAsync(s->d->G, 0, s->np * 4, 0)); }
ULTRA_C void sslg_teacher_global(ssl *s, const float *tap5, const uint8_t *mk5, const int n5[3], const int (*box)[6], int nb, int slot0)
{
    sslg *d = s->d;
    const int n16 = p16(nb), K = s->c.kg, C = s->c.cg;
    gpu_up(d->box, box, (size_t)nb * 6 * sizeof(int));
    ssl_pool_k<<<nblk((size_t)n16 * C), 256>>>(tap5, mk5, n5[1], n5[2], d->box, nb, n16, C, d->X, d->cnt);
    fwd(d, 0, d->T, d->X, n16, d->L);
    gpu_down(d->hf, d->L, (size_t)nb * K * 4);
    for (size_t i = 0; i < (size_t)nb * K; i++) s->lt[(size_t)slot0 * K + i] = (double)d->hf[i];
    if (s->c.gq) GPU_CK(cudaMemcpyAsync(d->GQP + (size_t)slot0 * s->c.emb, d->Z, (size_t)nb * s->c.emb * 4, cudaMemcpyDeviceToDevice, 0));   /* the global queue's rows */
    {   /* whether a crop pooled any cell: an empty one has no target (ssl_gtargets) and does not enter the queue */
        int *hc = (int *)malloc((size_t)nb * sizeof(int));
        gpu_down(hc, d->cnt, (size_t)nb * sizeof(int));
        for (int i = 0; i < nb; i++) s->gok[slot0 + i] = hc[i] > 0;
        free(hc);
    }
}
ULTRA_C void sslg_gqcopy(ssl *s, int to, int slot)
{
    const size_t E = (size_t)s->c.emb;
    GPU_CK(cudaMemcpyAsync(s->d->GQ + (size_t)to * E, s->d->GQP + (size_t)slot * E, E * 4, cudaMemcpyDeviceToDevice, 0));
}
ULTRA_C void sslg_gqdown(ssl *s) { if (s->c.gq) gpu_down(s->gqz, s->d->GQ, (size_t)s->c.gq * s->c.emb * 4); }
/* ssl_head.c's gq_targets on the device: E = exp((l - 1) / tt) of the n slots' logits and of the M queue rows against the teacher's
   current prototypes, Sinkhorn as the dense head's (sk_iters), the n rows of Q into q */
ULTRA_C void sslg_gq_targets(ssl *s, const int *slot, int n, int M, float *q)
{
    sslg *d = s->d;
    const int K = s->c.kg, E = s->c.emb, Nt = n + M;
    const float itt = (float)(1.0 / s->tt);
    for (int i = 0; i < n; i++) for (int k = 0; k < K; k++) d->hf[(size_t)i * K + k] = (float)s->lt[(size_t)slot[i] * K + k];
    gpu_up(d->GQQ, d->hf, (size_t)n * K * 4);
    ssl_qexp_k<<<nblk((size_t)n * K), 256>>>(d->GQQ, (size_t)n * K, itt);
    size_t o[SSL_NT + 1];
    ssl_lay(&s->c, 0, o);
    ssl_norm_k<<<nblk(K), 256>>>(d->T + o[SSL_V], nullptr, K, E, d->Wn, d->vn);   /* the teacher's prototypes, weight-normed */
    gopt_mm(d->GQ, d->Wn, nullptr, d->GQQ + (size_t)n * K, M, K, E, 1, 1.f, 0.f);
    ssl_qexp_k<<<nblk((size_t)M * K), 256>>>(d->GQQ + (size_t)n * K, (size_t)M * K, itt);
    const int it = s->c.sk_iters ? s->c.sk_iters : 1;
    ssl_fill_k<<<nblk(Nt), 256>>>(d->GU, Nt, 1.f);
    for (int r = 0; r < it; r++) {
        GPU_CK(cudaMemsetAsync(d->cs, 0, (size_t)K * 8, 0));
        ssl_colsum_k<<<dim3((unsigned)((K + 255) / 256), (unsigned)((Nt + RS - 1) / RS)), 256>>>(d->GQQ, d->GU, Nt, K, d->cs);
        ssl_vfin_k<<<nblk(K), 256>>>(d->cs, K, d->VV);
        ssl_rowu_k<<<Nt, 256>>>(d->GQQ, d->VV, Nt, K, d->GU);
    }
    ssl_qfin_k<<<nblk((size_t)n * K), 256>>>(d->GQQ, d->GU, d->VV, n, Nt, K);
    gpu_down(q, d->GQQ, (size_t)n * K * 4);
}
ULTRA_C void sslg_teacher_dense(ssl *s, const float *tap3, const int32_t *cell, int n, int row0)
{
    sslg *d = s->d;
    const int C = s->c.cd;
    gpu_up(d->idx, cell, (size_t)n * sizeof(int));
    ssl_gather_k<<<nblk((size_t)n * C), 256>>>(tap3, d->idx, n, n, C, d->XT + (size_t)row0 * C);
}
ULTRA_C void sslg_teacher_end(ssl *s)
{
    sslg *d = s->d;
    const int N = s->nrow, N16 = p16(N), K = s->c.kd, C = s->c.cd, E = s->c.emb, M = ssl_dq_on(s) ? s->c.dq : 0, Nt = N + M;
    const float itt = (float)(1.0 / s->tt);
    if (N16 > N) GPU_CK(cudaMemsetAsync(d->XT + (size_t)N * C, 0, (size_t)(N16 - N) * C * 4, 0));
    fwd(d, 1, d->T, d->XT, N16, d->L);
    ssl_texp_k<<<N, 256>>>(d->L, d->Q, K, itt, d->hist);
    s->nd += N;
    if (s->c.dq) {   /* this step's teacher embeddings, for the queue */
        GPU_CK(cudaMemcpyAsync(d->DQP, d->Z, (size_t)N * E * 4, cudaMemcpyDeviceToDevice, 0));
        s->ndpend = N;
    }
    if (M) {         /* the queue's rows after the step's: earlier embeddings against this step's teacher prototypes (fwd's Wn) */
        for (int j0 = 0; j0 < M; j0 += d->NQ) {   /* the logits into L (free after ssl_texp_k), NQ rows at a time, then bf16 E */
            const int mj = M - j0 < d->NQ ? M - j0 : d->NQ;
            gopt_mm(d->DQ + (size_t)j0 * E, d->Wn, nullptr, d->L, mj, K, E, 1, 1.f, 0.f);
            ssl_qexpc_k<<<nblk((size_t)mj * K), 256>>>(d->L, d->Q + (size_t)(N + j0) * K, (size_t)mj * K, itt);
        }
    }
    GPU_CK(cudaMemsetAsync(d->cs, 0, (size_t)K * 8, 0));
    if (s->c.sk_iters) ssl_fill_k<<<nblk(Nt), 256>>>(d->U, Nt, 1.f);   /* u = 1 */
    for (int it = 0; it < s->c.sk_iters; it++) {
        ssl_colsum_k<<<dim3((unsigned)((K + 255) / 256), (unsigned)((Nt + RS - 1) / RS)), 256>>>(d->Q, d->U, Nt, K, d->cs);
        ssl_vfin_k<<<nblk(K), 256>>>(d->cs, K, d->VV);
        ssl_rowu_k<<<Nt, 256>>>(d->Q, d->VV, Nt, K, d->U);
    }
    if (!s->c.sk_iters) ssl_rowu_k<<<N, 256>>>(d->Q, nullptr, N, K, d->U);
    ssl_qfin_k<<<nblk((size_t)N * K), 256>>>(d->Q, d->U, s->c.sk_iters ? d->VV : nullptr, N, s->c.sk_iters ? Nt : N, K);
    ssl_qarg_k<<<N, 256>>>(d->Q, K, d->histt);
    ssl_qent_k<<<N, 256>>>(d->Q, K, d->TH);
}
ULTRA_C int sslg_targets(ssl *s, float *q)
{
    const size_t n = (size_t)s->nrow * s->c.kd;
    uint16_t *b = (uint16_t *)malloc(n * 2);
    gpu_down(b, s->d->Q, n * 2);
    for (size_t i = 0; i < n; i++) { const uint32_t u = (uint32_t)b[i] << 16; memcpy(q + i, &u, 4); }   /* bf16 -> fp32 */
    free(b);
    return s->nrow;
}
ULTRA_C double sslg_student_global(ssl *s, const float *tap5, const uint8_t *mk5, const int n5[3], const ssl_tok *tok, int nt, float *gtap5)
{
    sslg *d = s->d;
    const int n16 = p16(nt), K = s->c.kg, C = s->c.cg, E = s->c.emb;
    const size_t V = (size_t)n5[0] * n5[1] * n5[2];
    int *hb = (int *)malloc((size_t)nt * 6 * sizeof(int));
    for (int i = 0; i < nt; i++) memcpy(hb + 6 * i, tok[i].box, 6 * sizeof(int));
    gpu_up(d->box, hb, (size_t)nt * 6 * sizeof(int));
    free(hb);
    ssl_pool_k<<<nblk((size_t)n16 * C), 256>>>(tap5, mk5, n5[1], n5[2], d->box, nt, n16, C, d->X, d->cnt);
    fwd(d, 0, d->P, d->X, n16, d->L);
    /* the losses on the host, in double, as the reference */
    double *L = d->hd, *Z = L + (size_t)nt * K, *dl = Z + (size_t)nt * E, *dz = dl + (size_t)nt * K, out[2];
    float *hl = d->hf, *hz = d->hf + (size_t)n16 * K;
    gpu_down(hl, d->L, (size_t)nt * K * 4);
    gpu_down(hz, d->Z, (size_t)nt * E * 4);
    for (size_t i = 0; i < (size_t)nt * K; i++) L[i] = (double)hl[i];
    for (size_t i = 0; i < (size_t)nt * E; i++) Z[i] = (double)hz[i];
    int *hc = (int *)malloc((size_t)nt * sizeof(int));
    gpu_down(hc, d->cnt, (size_t)nt * sizeof(int));
    ssl_gloss(s, L, Z, tok, hc, nt, dl, dz, out);
    free(hc);
    memset(hl, 0, (size_t)n16 * K * 4);
    memset(hz, 0, (size_t)n16 * E * 4);
    for (int i = 0; i < nt; i++) {   /* dz transposed, the padded rows zero */
        for (int k = 0; k < K; k++) hl[(size_t)i * K + k] = (float)dl[(size_t)i * K + k];   /* dl in the logits' layout */
        for (int e = 0; e < E; e++) hz[(size_t)e * n16 + i] = (float)dz[(size_t)i * E + e];
    }
    gpu_up(d->L, hl, (size_t)n16 * K * 4);
    gpu_up(d->DZX, hz, (size_t)n16 * E * 4);
    const float nm = 1.f / (float)(s->npair > 0 ? s->npair : 1);
    bwd(d, 0, d->P, d->X, n16, nm, d->DZX);
    GPU_CK(cudaMemsetAsync(gtap5, 0, V * C * 4, 0));
    ssl_unpool_k<<<nblk((size_t)nt * C), 256>>>(d->DX, mk5, n5[1], n5[2], d->box, d->cnt, nt, n16, C, nm, gtap5);
    balance(s, s->slot_g, gtap5, V * C);
    return out[0] + (double)s->c.w_koleo * out[1];
}
ULTRA_C double sslg_student_dense(ssl *s, const float *tap3, size_t V3, const int32_t *cell, const int32_t *row, int n, float *gtap3)
{
    sslg *d = s->d;
    const int n16 = p16(n), K = s->c.kd, C = s->c.cd;
    double acc[2];
    gpu_up(d->idx, cell, (size_t)n * sizeof(int));
    gpu_up(d->idx + d->NR, row, (size_t)n * sizeof(int));
    ssl_gather_k<<<nblk((size_t)n16 * C), 256>>>(tap3, d->idx, n, n16, C, d->X);
    fwd(d, 1, d->P, d->X, n16, d->L);
    GPU_CK(cudaMemsetAsync(d->sc, 0, NSC * 8, 0));
    ssl_dloss_k<<<n16, 256>>>(d->L, d->Q, d->idx + d->NR, n, K, 1.f / s->c.ts, d->sc + 1, d->TL);
    const float nm = 1.f / (float)s->nrow;
    bwd(d, 1, d->P, d->X, n16, nm, nullptr);
    GPU_CK(cudaMemsetAsync(gtap3, 0, V3 * C * 4, 0));
    ssl_scatter_k<<<nblk((size_t)n * C), 256>>>(d->DX, d->idx, n, n16, C, nm, gtap3);
    gpu_down(acc, d->sc + 1, 16);
    balance(s, s->slot_d, gtap3, V3 * C);
    if (s->slot_d == SSL_DENSE) s->agree_s += acc[1], s->agree_n += n;
    else s->xagree_s += acc[1], s->xagree_n += n;
    const double loss = acc[0] / s->nrow;
    s->loss[s->slot_d == SSL_DENSE ? 2 : 5] += loss;
    return loss;
}
ULTRA_C double sslg_mgm(ssl *s, const float *lg, const uint8_t *target, const uint8_t *mask, size_t V, float *g, float *scale)
{
    sslg *d = s->d;
    double acc[3];
    GPU_CK(cudaMemsetAsync(d->sc, 0, NSC * 8, 0));
    ssl_mgmcnt_k<<<nblk(V), 256>>>(target, mask, V, d->sc);
    if (s->mid) GPU_CK(cudaMemsetAsync(d->MID, 0, 2 * SSL_MAXID * 8, 0));
    ssl_mgm_k<<<nblk(V), 256>>>(lg, target, mask, V, g, d->sc, s->mid, d->MID);
    gpu_down(acc, d->sc, 24);
    const float f = ssl_balance(s, SSL_MGM, acc[2], SSL_BINS * V);
    if (scale) *scale = f;
    else if (f != 1.f) ssl_scal_k<<<nblk(SSL_BINS * V), 256>>>(g, SSL_BINS * V, f);
    return acc[0] > 0 ? acc[1] / acc[0] : 0;
}
ULTRA_C double sslg_rows_ce(ssl *s, int slot, const float *lg, int nr, const uint8_t *set, const uint8_t *wt, size_t V, float *g, float *scale)
{
    sslg *d = s->d;
    double acc[4];
    GPU_CK(cudaMemsetAsync(d->sc, 0, NSC * 8, 0));
    ssl_wsum_k<<<nblk(V), 256>>>(wt, V, d->sc);
    ssl_rce_k<<<nblk(V), 256>>>(lg, set, wt, V, nr, g, d->sc);
    gpu_down(acc, d->sc, 32);
    const float f = ssl_balance(s, slot, acc[2], (size_t)nr * V);
    if (scale) *scale = f;
    else if (f != 1.f) ssl_scal_k<<<nblk((size_t)nr * V), 256>>>(g, (size_t)nr * V, f);
    if (acc[3] > 0) {
        fprintf(stderr, "ssl_rows_ce: loss refused: %.0f weighted voxels have a class set with none of the %d rows in it\n", acc[3], nr);
        const unsigned long long b = 0x7ff0000000000000ull;
        double r;
        memcpy(&r, &b, 8);
        return r;
    }
    return acc[1] / fmax(acc[0], 1.0);
}
ULTRA_C int sslg_apply(ssl *s, const int hold[2])
{
    sslg *d = s->d;
    double ss;   /* a non-finite gradient anywhere: no head steps (as one optimiser over both would) */
    GPU_CK(cudaMemsetAsync(d->sc, 0, 8, 0));
    ssl_sumsq_k<<<(unsigned)((d->np + 4095) / 4096), 256>>>(d->G, d->np, d->sc);
    gpu_down(&ss, d->sc, 8);
    if (!fp_isfinite(ss)) return 0;
    for (int h = 0; h < 2; h++) {
        if (hold[h] || (s->c.rel && !(s->rel > 0))) continue;
        const size_t o = h ? ssl_hsize(&s->c, 0) : 0, n = ssl_hsize(&s->c, h);
        if (s->c.rel) GPU_CK(cudaMemcpyAsync(d->PB + o, d->P + o, n * 4, cudaMemcpyDeviceToDevice, 0));
        if (!gopt_step(d->go[h], d->P + o, d->G + o, d->EM + o)) return 0;
        if (s->c.rel) {   /* each tensor's step to r x the RMS of its reference (ssl_head.c's rule) */
            size_t L[SSL_NT + 1];
            double rs[2 * SSL_NT];
            ssl_lay(&s->c, h, L);
            GPU_CK(cudaMemsetAsync(d->RS, 0, 2 * SSL_NT * 8, 0));
            for (int k = 0; k < SSL_NT; k++) {
                const size_t nk = L[k + 1] - L[k];
                ssl_sumsq_k<<<(unsigned)((nk + 4095) / 4096), 256>>>(d->PB + L[k], nk, d->RS + 2 * k);
                ssl_dsq_k<<<(unsigned)((nk + 4095) / 4096), 256>>>(d->P + L[k], d->PB + L[k], nk, d->RS + 2 * k + 1);
            }
            gpu_down(rs, d->RS, 2 * SSL_NT * 8);
            for (int k = 0; k < SSL_NT; k++) {
                const int rk = ssl_relref(k);
                const size_t nk = L[k + 1] - L[k];
                const double f = ssl_relf(s->rel, rs[2 * rk], L[rk + 1] - L[rk], rs[2 * k + 1], nk);
                ssl_rescale_k<<<nblk(nk), 256>>>(d->P + L[k], d->PB + L[k], nk, (float)f);
            }
        }
        ssl_ema_k<<<nblk(n), 256>>>(d->T + o, d->P + o, n, s->c.ema);
    }
    return 1;
}
ULTRA_C void sslg_embed(ssl *s, int head, int teacher, const float *x, int n, float *z)
{
    sslg *d = s->d;
    const int C = ssl_cin(&s->c, head), E = s->c.emb;
    for (int i0 = 0; i0 < n; i0 += d->NR) {
        const int m = n - i0 < d->NR ? n - i0 : d->NR, m16 = p16(m);
        GPU_CK(cudaMemsetAsync(d->X, 0, (size_t)m16 * C * 4, 0));
        gpu_up(d->X, x + (size_t)i0 * C, (size_t)m * C * 4);
        fwd(d, head, teacher ? d->T : d->P, d->X, m16, nullptr);
        gpu_down(z + (size_t)i0 * E, d->Z, (size_t)m * E * 4);
    }
}
ULTRA_C int sslg_tokd(ssl *s, double *out)
{
    const int n = s->ntokd;
    float *h = s->d->hf;
    gpu_down(h, s->d->TL, (size_t)n * 4);
    for (int i = 0; i < n; i++) out[i] = h[i];
    return n;
}
ULTRA_C void sslg_mids(ssl *s) { gpu_down(s->msum, s->d->MID, 2 * SSL_MAXID * 8); }
ULTRA_C void sslg_rows_clear(float *g, int K, size_t V, const uint8_t *skip, unsigned live)
{
    if (skip || live != (K < 32 ? (1u << K) - 1 : ~0u)) ssl_rclear_k<<<nblk(V), 256>>>(g, K, V, skip, live);
}
ULTRA_C void sslg_gz_pack(ssl *s, const float *g, int K, const float *scale, size_t V, uint32_t seed, uint8_t *gz)
{
    gpu_up(s->d->VV, scale, (size_t)K * 4);
    ssl_gzpack_k<<<nblk(2 * V), 256>>>(g, K, s->d->VV, V, seed, gz);
}

/* ssl_head_rows16's device passes (ssl_head.c drives them and the balancer) */
ULTRA_C void sslg_hrows_loss(ssl *s, const uint16_t *lg, size_t V, const uint8_t *set, const uint8_t *wt, const uint8_t *tg, const uint8_t *mk, double acc[7])
{
    sslg *d = s->d;
    GPU_CK(cudaMemsetAsync(d->sc, 0, NSC * 8, 0));
    if (set) ssl_wsum_k<<<nblk(V), 256>>>(wt, V, d->sc);
    if (tg) ssl_mgmcnt_k<<<nblk(V), 256>>>(tg, mk, V, d->sc + 4);
    const uint8_t *id = tg ? s->mid : nullptr;
    if (id) GPU_CK(cudaMemsetAsync(d->MID, 0, 2 * SSL_MAXID * 8, 0));
    ssl_hrloss_k<<<nblk(V), 256>>>(lg, V, set, wt, tg, mk, d->sc, id, d->MID);
    gpu_down(acc, d->sc, 7 * 8);
}
ULTRA_C float *sslg_hrows_geo(ssl *s, const uint16_t *lg, size_t V)   /* rows 24-31 widened into the fp32 scratch */
{
    sslg *d = s->d;
    const size_t n = (size_t)(REF_KMAX - REF_ROW_GEOM) * V;
    if (d->gsn < n) {
        if (d->GS) GPU_CK(cudaFree(d->GS));
        GPU_CK(cudaMalloc((void **)&d->GS, n * 4));
        d->gsn = n;
    }
    ssl_widen_k<<<nblk(n), 256>>>(lg + (size_t)REF_ROW_GEOM * V, n, d->GS);
    return d->GS;
}
ULTRA_C void sslg_hrows_pack(ssl *s, const uint16_t *lg, size_t V, int K, const uint8_t *set, const uint8_t *wt, const uint8_t *tg, const uint8_t *mk,
                             const float *gs, const uint8_t *skip, float fi, float fm, float fg, uint32_t seed, uint8_t *gz)
{
    ssl_hrpack_k<<<nblk(2 * V), 256>>>(lg, V, K, set, wt, tg, mk, gs, skip, s->d->sc, fi, fm, fg, seed, gz);
}

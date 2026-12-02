/* The optimiser on the device (gopt.h; opt.c is the reference and the definition of every formula here). One step:
     fin_k                      any non-finite gradient -> a flag (4 bytes to the host; set: nothing is touched)
     adam_k / nest_k            per segment: Adam's u, or the matrix's Nesterov momentum x, both written over g; |x|^2 per matrix
     per matrix                 x / (|x|_F + 1e-7), five Newton-Schulz iterations (three products each, mm_k, fp16 tensor cores with
                                fp32 accumulation: A = X X^T, B = c A A + b A,
                                Y = B X + a X; X and Y alternate between g and one scratch matrix), row powers, the row EMAs and
                                the rescale to element RMS 1 times the row's own master sigma (the masters before the step)
                                times the matrix's signal ratio q (from |x|^2 and the EMA of |g|^2, kept on the device;
                                one thread: at most 1280 rows), u = h_row Y over g
     kind 2                     |u|^2 and the probe statistics (double) -> 7 doubles to the host, the controllers of opt_k.h there
     apply_k                    p -= f u, the EMA, |p - x0|^2 (kind 2: one double to the host)
   Sums: fp32 per thread, double per block, atomics between blocks; the probe in double throughout. */
#include "ultra.h"
#include "gopt.h"
#include "opt_k.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { EPT = 16 };   /* elements per thread of the element-wise kernels: block b owns [b, b + 1) x 256 EPT */
#define EACH(i, n) for (size_t i = (size_t)blockIdx.x * 256 * EPT + threadIdx.x, e_ = ((size_t)blockIdx.x + 1) * 256 * EPT; i < e_ && i < (size_t)(n); i += 256)
static unsigned nbe(size_t n) { return (unsigned)((n + 256 * EPT - 1) / (256 * EPT)); }

/* the sum of v over a warp, added to *out by its first lane (every thread of the block calls it) */
__device__ __forceinline__ void bsum(double v, double *out)
{
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (!(threadIdx.x & 31)) atomicAdd(out, v);
}

__global__ void fin_k(const float *__restrict__ g, size_t n, int *bad)
{
    unsigned b = 0;
    EACH(i, n) b |= (__float_as_uint(g[i]) & 0x7f800000u) == 0x7f800000u;
    if (b) *bad = 1;
}
__global__ void adam_k(float *__restrict__ g, float *__restrict__ m, float *__restrict__ v, size_t n, float c1, float c2)
{
    EACH(i, n) {
        const float gi = g[i], mj = B1 * m[i] + (1.f - B1) * gi, vj = B2 * v[i] + (1.f - B2) * gi * gi;
        m[i] = mj; v[i] = vj;
        g[i] = mj * c1 / (sqrtf(vj * c2) + EPS);
    }
}
__global__ void nest_k(float *__restrict__ g, float *__restrict__ m, size_t n, double *ss, double *gg)
{
    float s = 0.f, q = 0.f;
    EACH(i, n) {
        const float gi = g[i], mj = MOM * m[i] + gi, x = gi + MOM * mj;
        m[i] = mj; g[i] = x;
        s += x * x;
        q += gi * gi;
    }
    bsum(s, ss);
    bsum(q, gg);
}
__global__ void nscale_k(float *__restrict__ x, size_t n, const double *ss)
{
    const float f = (float)(1.0 / (sqrt(*ss) + 1e-7));
    EACH(i, n) x[i] *= f;
}

/* C (M x N) = al L R + be D. L is M x K row-major; R is K x N, or with tr N x K (C = L R^T). The products go through the fp16
   tensor cores (m16n8k16, fp32 accumulation; the be D term stays fp32): a block computes one 128 x 128 tile, a warp 32 x 64 of it,
   K in stages of HK: the operands are rounded to fp16 into shared memory as [row][k] and [column][k], four values per load.
   grid.z cuts K into slices of ks: with more than one, every slice adds into C by atomics (C zero before the launch). sym (M = N,
   L R and D symmetric): only the tiles on and above the diagonal are computed and the others written as their mirror.
   fp16 operands move the orthogonalised update by about 1e-3 of itself against opt.c's fp32 products (ultra test gopt). M, N, K
   multiples of 16 (opt.h's matrices) and the arrays 16-byte aligned: a load never straddles an edge.
   Element indices are 32-bit unsigned (U below): every array has fewer than 2^32 elements, M, N, K <= 65535 (mm refuses
   more); in size_t the kernel was a fifth larger (64-bit products at every guarded store and staged load). */
__device__ __forceinline__ unsigned short f2h(float x)
{
    unsigned short r;
    asm("{ .reg .f16 h; cvt.rn.f16.f32 h, %1; mov.b16 %0, h; }" : "=h"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void mma_h(float *c, const unsigned *a, const unsigned *b)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
enum { HK = 32, HS = HK + 8 };   /* K per stage; row stride in halves (20 words: the 32 lanes of a fragment load hit 32 banks) */
__global__ void __launch_bounds__(256) mm_k(const float *__restrict__ L, const float *__restrict__ R, const float *__restrict__ D, float *__restrict__ C,
                                             int M, int N, int K, int ks, int tr, int sym, float al, float be)
{
    enum { TS = 128, NT = 256 };
    const unsigned Nu = (unsigned)N, Ku = (unsigned)K;
    __shared__ __align__(16) unsigned short sL[TS * HS], sR[TS * HS];
    const int i0 = blockIdx.y * TS, j0 = blockIdx.x * TS;
    if (sym && j0 < i0) return;
    const int k0 = blockIdx.z * ks, k1 = min(K, k0 + ks), warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int wi = warp / (TS / 64) * 32, wj = warp % (TS / 64) * 64;   /* this warp's 32 x 64 */
    const bool live = i0 + wi < M && j0 + wj < N;
    float acc[2][8][4];
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int b = 0; b < 8; b++)
#pragma unroll
            for (int q = 0; q < 4; q++) acc[a][b][q] = 0.f;
    for (int k = k0; k < k1; k += HK) {
#pragma unroll
        for (int e = threadIdx.x; e < TS * HK / 4; e += NT) {   /* four k of one row */
            const int r = e / (HK / 4), kk = e % (HK / 4) * 4;
            const float4 f = i0 + r < M && k + kk < k1 ? __ldg((const float4 *)(L + ((unsigned)(i0 + r) * Ku + (unsigned)(k + kk)))) : make_float4(0.f, 0.f, 0.f, 0.f);
            *(uint2 *)(sL + r * HS + kk) = make_uint2(f2h(f.x) | (unsigned)f2h(f.y) << 16, f2h(f.z) | (unsigned)f2h(f.w) << 16);
        }
#pragma unroll
        for (int e = threadIdx.x; e < TS * HK / 4; e += NT) {
            if (tr) {
                const int c = e / (HK / 4), kk = e % (HK / 4) * 4;
                const float4 f = j0 + c < N && k + kk < k1 ? __ldg((const float4 *)(R + ((unsigned)(j0 + c) * Ku + (unsigned)(k + kk)))) : make_float4(0.f, 0.f, 0.f, 0.f);
                *(uint2 *)(sR + c * HS + kk) = make_uint2(f2h(f.x) | (unsigned)f2h(f.y) << 16, f2h(f.z) | (unsigned)f2h(f.w) << 16);
            } else {   /* four columns of one k */
                const int kk = e / (TS / 4), c = e % (TS / 4) * 4;
                const float4 f = j0 + c < N && k + kk < k1 ? __ldg((const float4 *)(R + ((unsigned)(k + kk) * Nu + (unsigned)(j0 + c)))) : make_float4(0.f, 0.f, 0.f, 0.f);
                sR[c * HS + kk] = f2h(f.x); sR[(c + 1) * HS + kk] = f2h(f.y); sR[(c + 2) * HS + kk] = f2h(f.z); sR[(c + 3) * HS + kk] = f2h(f.w);
            }
        }
        __syncthreads();
        if (live) {
#pragma unroll
            for (int kk = 0; kk < HK; kk += 16) {
                unsigned af[2][4];
#pragma unroll
                for (int a = 0; a < 2; a++) {
                    const unsigned short *q = sL + (wi + a * 16 + g) * HS + kk + 2 * t;
                    af[a][0] = *(const unsigned *)q; af[a][1] = *(const unsigned *)(q + 8 * HS);
                    af[a][2] = *(const unsigned *)(q + 8); af[a][3] = *(const unsigned *)(q + 8 * HS + 8);
                }
#pragma unroll
                for (int b = 0; b < 8; b++) {
                    const unsigned short *q = sR + (wj + b * 8 + g) * HS + kk + 2 * t;
                    const unsigned bf[2] = {*(const unsigned *)q, *(const unsigned *)(q + 8)};
                    mma_h(acc[0][b], af[0], bf);
                    mma_h(acc[1][b], af[1], bf);
                }
            }
        }
        __syncthreads();
    }
    if (!live) return;
    const bool at = gridDim.z > 1, mir = sym && j0 > i0;
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int b = 0; b < 8; b++)
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const int r = i0 + wi + a * 16 + g + 8 * (q >> 1), c = j0 + wj + b * 8 + 2 * t + (q & 1);
                if (r >= M || c >= N) continue;
                float v = al * acc[a][b][q];
                if (D && !blockIdx.z) v += be * __ldg(D + ((unsigned)r * Nu + (unsigned)c));
                if (at) atomicAdd(C + ((unsigned)r * Nu + (unsigned)c), v); else C[(unsigned)r * Nu + (unsigned)c] = v;
                if (mir) { if (at) atomicAdd(C + ((unsigned)c * Nu + (unsigned)r), v); else C[(unsigned)c * Nu + (unsigned)r] = v; }
            }
}
enum { MM_BLOCKS = 256, MM_KMIN = 64 };   /* cut K until a product has about this many blocks, slices no shorter than KMIN */
static void mm(const float *L, const float *R, const float *D, float *C, int M, int N, int K, int tr, int sym, float al, float be)
{
    if (M <= 0 || N <= 0 || K <= 0 || M > 65535 || N > 65535 || K > 65535) {   /* mm_k's 32-bit element indices */
        fprintf(stderr, "gopt: mm: a matrix of %d x %d x %d is outside mm_k's 32-bit indices (each side 1 .. 65535)\n", M, N, K);
        abort();
    }
    const int ny = (M + 127) / 128, nx = (N + 127) / 128, nt = sym ? nx * (nx + 1) / 2 : nx * ny;
    int nz = (MM_BLOCKS + nt - 1) / nt;
    if (nz > K / MM_KMIN) nz = K / MM_KMIN;
    if (nz < 1) nz = 1;
    const int ks = ((K + nz - 1) / nz + HK - 1) / HK * HK;
    nz = (K + ks - 1) / ks;
    if (nz > 1) GPU_CK(cudaMemsetAsync(C, 0, (size_t)M * N * 4, 0));
    mm_k<<<dim3((unsigned)nx, (unsigned)ny, (unsigned)nz), 256>>>(L, R, D, C, M, N, K, ks, tr, sym, al, be);
}

/* block = row: part[row] = its mean square */
__global__ void rowpow_k(const float *__restrict__ X, int k, float *part)
{
    __shared__ double w[8];
    const float *x = X + (size_t)blockIdx.x * k;
    float s = 0.f;
    for (int j = threadIdx.x; j < k; j += 256) s += x[j] * x[j];
    double v = s;
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (!(threadIdx.x & 31)) w[threadIdx.x >> 5] = v;
    __syncthreads();
    if (!threadIdx.x) part[blockIdx.x] = (float)((w[0] + w[1] + w[2] + w[3] + w[4] + w[5] + w[6] + w[7]) / k);
}
/* block = row: sd[row] = the population standard deviation of master row W (double sums, as ws.c) */
__global__ void rowsd_k(const float *__restrict__ W, int k, float *sd)
{
    __shared__ double w[8];
    const float *x = W + (size_t)blockIdx.x * k;
    double a = 0, v = 0;
    for (int j = threadIdx.x; j < k; j += 256) a += (double)x[j];
#pragma unroll
    for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if (!(threadIdx.x & 31)) w[threadIdx.x >> 5] = a;
    __syncthreads();
    const double m = (w[0] + w[1] + w[2] + w[3] + w[4] + w[5] + w[6] + w[7]) / k;
    __syncthreads();
    for (int j = threadIdx.x; j < k; j += 256) { const double d = (double)x[j] - m; v += d * d; }
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (!(threadIdx.x & 31)) w[threadIdx.x >> 5] = v;
    __syncthreads();
    if (!threadIdx.x) sd[blockIdx.x] = (float)sqrt((w[0] + w[1] + w[2] + w[3] + w[4] + w[5] + w[6] + w[7]) / k);
}
/* one thread: the row EMAs E, and h[row] = the factor of the row (opt.c normuon): to element RMS 1 over the live rows, times the
   row's sigma sd[row], times the matrix's signal ratio q = min(1, (1 - MOM) |x|_F / sqrt(vhat)), vhat = c2 x the EMA *gv (B2,
   updated here) of |g|_F^2 */
__global__ void rowfin_k(const float *part, const float *sd, float *E, float *h, int co, int k, const double *ss, const double *gg, double *gv, double c2)
{
    const double v = (double)B2 * *gv + (1.0 - (double)B2) * *gg, vh = v * c2;
    *gv = v;
    const double q = ad_pos(vh) ? fmin(1.0, (1.0 - (double)MOM) * sqrt(*ss / vh)) : 0.0;
    double post = 0;
    int live = 0;
    for (int r = 0; r < co; r++) {
        const float pw = part[r];
        E[r] += (1.f - NMB) * (pw - E[r]);
        h[r] = 1.f / sqrtf(fmaxf(E[r], 1e-20f));
        post += (double)pw * k * h[r] * h[r];
        live += pw > 0.f;
    }
    const double sc = post > 0 ? sqrt((double)live * k / post) : 0;
    for (int r = 0; r < co; r++) h[r] = (float)(q * (double)sd[r] * sc * h[r]);
}
__global__ void rscale_k(const float *__restrict__ Y, const float *__restrict__ h, int co, int k, float *__restrict__ u)
{
    EACH(i, (size_t)co * k) u[i] = h[i / k] * Y[i];
}
__global__ void sumsq_k(const float *__restrict__ x, size_t n, double *out)
{
    float s = 0.f;
    EACH(i, n) s += x[i] * x[i];
    bsum(s, out);
}
/* opt.c's ad_stat over the probe (every PS-th element): pr = [e | theta_prev | theta_start | centre]; t[6] += c, q, a1, a2, pw, yy */
__global__ void probe_k(const float *__restrict__ u, const float *__restrict__ p, float *__restrict__ pr, size_t np, int tv, int ws, float lam, float ck, double *t)
{
    const size_t j = (size_t)blockIdx.x * 256 + threadIdx.x;
    double a[6] = {0, 0, 0, 0, 0, 0};
    if (j < np) {
        float *E = pr + j, *TP = E + np, *TS = TP + np, *TC = TS + np;
        const float x = u[j * PS], th = p[j * PS], e = *E;
        a[0] = (double)x * e; a[1] = (double)x * x;
        *E = lam * e + x;
        if (tv) {
            const float tp = *TP, dd = tp - th, c = *TC, cn = c + ck * (th - c);
            a[2] = (double)(tp - c) * dd; a[3] = (double)dd * dd;
            *TC = cn;
            a[5] = (double)(th - cn) * (th - cn);
        } else *TC = th;
        *TP = th;
        if (ws) *TS = th;
        else { const float w = th - *TS; a[4] = (double)w * w; }
    }
#pragma unroll
    for (int q = 0; q < 6; q++) bsum(a[q], t + q);
}
__global__ void apply_k(float *__restrict__ p, const float *__restrict__ u, float *__restrict__ ema, const float *__restrict__ x0, size_t n, float f, double *dist)
{
    float s = 0.f;
    EACH(i, n) {
        const float x = p[i] - f * u[i];
        p[i] = x;
        ema[i] = EMA * ema[i] + (1.f - EMA) * x;
        if (x0) { const float d = x - x0[i]; s += d * d; }
    }
    bsum(s, dist);
}

/* y = a y + b x: the sum of the gradients of a step's arenas (a = b = 1), the teacher's EMA of the masters (a = rate, b = 1 - rate) */
__global__ void axpby_k(float *__restrict__ y, const float *__restrict__ x, size_t n, float a, float b)
{
    EACH(i, n) y[i] = a * y[i] + b * x[i];
}
ULTRA_C void gopt_axpby(float *y, const float *x, size_t n, float a, float b) { axpby_k<<<nbe(n), 256>>>(y, x, n, a, b); }

/* device scalars: |u|^2, the six probe statistics, |p - x0|^2, the flag, then |x|^2 per segment, then |g|^2 per segment */
enum { SV2, SST, SDIST = SST + 6, SBAD, SSS };
struct gopt {
    int kind, nseg, mco;
    opt_seg *seg;
    size_t n, nv, nr, np, big, bigc, *voff, *roff;
    double lr, S[NST];
    int64_t t;
    float *m, *v, *row, *x0, *pr;   /* state, as opt.c's */
    double *gv;                     /* state: the EMA of |g|_F^2 per segment (matrices) */
    float *Y, *A, *B, *part, *h, *sd;    /* scratch: a matrix, two Grams, per row */
    double *sc;
    char *base;
};
static size_t al(size_t b) { return (b + 255) & ~(size_t)255; }
static size_t seg_len(const opt_seg *s) { return s->matrix ? (size_t)s->co * s->k : s->n; }
static int adam_seg(const gopt *o, int s) { return !o->kind || !o->seg[s].matrix; }
/* the sizes of a layout and the device buffer cut into its arrays (base nullptr: the bytes only) */
static size_t plan(gopt *o, char *base)
{
    o->nv = o->nr = o->big = o->bigc = 0; o->mco = 1;
    for (int s = 0; s < o->nseg; s++) {
        const opt_seg *g = &o->seg[s];
        const size_t len = seg_len(g);
        if (g->matrix && o->kind && (g->co > g->k || g->co % 16 || g->k % 16)) { fprintf(stderr, "gopt: matrix %d is %d x %d (need co <= k, both multiples of 16)\n", s, g->co, g->k); exit(2); }
        if (g->off + len > o->n) { fprintf(stderr, "gopt: segment %d beyond n\n", s); exit(2); }
        if (o->voff) { o->voff[s] = o->nv; o->roff[s] = o->nr; }
        if (adam_seg(o, s)) o->nv += len;
        else {
            o->nr += g->co;
            if (len > o->big) o->big = len;
            if ((size_t)g->co * g->co > o->bigc) o->bigc = (size_t)g->co * g->co;
            if (g->co > o->mco) o->mco = g->co;
        }
    }
    o->np = o->kind == 2 ? (o->n + PS - 1) / PS : 0;
    size_t at = 0;
#define TAKE(p, T, cnt) ((p) = (T *)(base ? base + at : nullptr), at += al((size_t)(cnt) * sizeof(T)))
    TAKE(o->m, float, o->n); TAKE(o->v, float, o->nv); TAKE(o->row, float, o->nr);
    TAKE(o->x0, float, o->kind == 2 ? o->n : 0); TAKE(o->pr, float, 4 * o->np);
    TAKE(o->Y, float, o->big); TAKE(o->A, float, o->bigc); TAKE(o->B, float, o->bigc);
    TAKE(o->part, float, o->mco); TAKE(o->h, float, o->mco); TAKE(o->sd, float, o->mco); TAKE(o->sc, double, SSS + 2 * o->nseg); TAKE(o->gv, double, o->nseg);
#undef TAKE
    return at;
}
ULTRA_C size_t gopt_bytes(int kind, const opt_seg *seg, int nseg, size_t n)
{
    gopt o = {};
    o.kind = kind; o.nseg = nseg; o.n = n; o.seg = (opt_seg *)seg;
    return plan(&o, nullptr);
}
ULTRA_C gopt *gopt_open(int kind, const opt_seg *seg, int nseg, size_t n)
{
    gopt *o = (gopt *)calloc(1, sizeof *o);
    o->kind = kind; o->nseg = nseg; o->n = n; o->lr = 1e-3;
    o->seg = (opt_seg *)malloc(nseg * sizeof *seg);
    memcpy(o->seg, seg, nseg * sizeof *seg);
    o->voff = (size_t *)malloc(nseg * sizeof(size_t)); o->roff = (size_t *)malloc(nseg * sizeof(size_t));
    const size_t bytes = plan(o, nullptr);
    GPU_CK(cudaMalloc((void **)&o->base, bytes));
    plan(o, o->base);
    GPU_CK(cudaMemset(o->base, 0, bytes));
    return o;
}
ULTRA_C void gopt_lr(gopt *o, double lr) { o->lr = lr; }
ULTRA_C long gopt_ctl(const gopt *o, double *eta, double *kappa, double *cool)
{
    const int on = o->kind == 2 && o->t;
    *eta = on ? o->S[ETA] / o->lr : 1; *kappa = on ? ad_kappa(o->S) : 1; *cool = on ? ad_cool_f(o->S) : 1;
    return (long)o->t;
}
ULTRA_C void gopt_close(gopt *o)
{
    if (!o) return;
    GPU_CK(cudaFree(o->base));
    free(o->seg); free(o->voff); free(o->roff); free(o);
}

/* matrix s: its Nesterov momentum in g -> q x NorMuon's direction x the rows' sigma (of the masters p, before the step) in g */
static void normuon(gopt *o, int s, float *g, const float *p, double c2)
{
    const opt_seg *q = &o->seg[s];
    const int co = q->co, k = q->k;
    float *X = g + q->off, *Y = o->Y;
    nscale_k<<<nbe((size_t)co * k), 256>>>(X, (size_t)co * k, o->sc + SSS + s);
    for (int it = 0; it < 5; it++) {
        mm(X, X, nullptr, o->A, co, co, k, 1, 1, 1.f, 0.f);       /* A = X X^T */
        mm(o->A, o->A, o->A, o->B, co, co, co, 1, 1, NSC, NSB);   /* B = c A A + b A */
        mm(o->B, X, X, Y, co, k, co, 0, 0, 1.f, NSA);             /* Y = B X + a X */
        float *t = X; X = Y; Y = t;
    }
    rowpow_k<<<(unsigned)co, 256>>>(X, k, o->part);
    rowsd_k<<<(unsigned)co, 256>>>(p + q->off, k, o->sd);
    rowfin_k<<<1, 1>>>(o->part, o->sd, o->row + o->roff[s], o->h, co, k, o->sc + SSS + s, o->sc + SSS + o->nseg + s, o->gv + s, c2);
    rscale_k<<<nbe((size_t)co * k), 256>>>(X, o->h, co, k, g + q->off);   /* five iterations: X is the scratch, not g */
}
ULTRA_C int gopt_step(gopt *o, float *p, float *g, float *ema)
{
    double h[SSS];
    GPU_CK(cudaMemsetAsync(o->sc, 0, (SSS + 2 * o->nseg) * 8, 0));
    fin_k<<<nbe(o->n), 256>>>(g, o->n, (int *)(o->sc + SBAD));
    int badg;
    gpu_down(&badg, o->sc + SBAD, 4);
    if (badg) return 0;
    const int64_t t = o->t + 1;
    const float c1 = (float)(1.0 / (1.0 - pow(B1, (double)t))), c2 = (float)(1.0 / (1.0 - pow(B2, (double)t)));
    for (int s = 0; s < o->nseg; s++) {
        const opt_seg *q = &o->seg[s];
        const size_t len = seg_len(q);
        if (adam_seg(o, s)) adam_k<<<nbe(len), 256>>>(g + q->off, o->m + q->off, o->v + o->voff[s], len, c1, c2);
        else nest_k<<<nbe(len), 256>>>(g + q->off, o->m + q->off, len, o->sc + SSS + s, o->sc + SSS + o->nseg + s);
    }
    for (int s = 0; s < o->nseg; s++) if (!adam_seg(o, s)) normuon(o, s, g, p, 1.0 / (1.0 - pow((double)B2, (double)t)));
    float f = (float)o->lr;
    if (o->kind == 2) {
        if (o->t == 0) GPU_CK(cudaMemcpyAsync(o->x0, p, o->n * 4, cudaMemcpyDeviceToDevice, 0));
        sumsq_k<<<nbe(o->n), 256>>>(g, o->n, o->sc + SV2);
        probe_k<<<(unsigned)((o->np + 255) / 256), 256>>>(g, p, o->pr, o->np, o->S[TV] != 0.0, o->S[WS] != 0.0, (float)ad_lam(MOM), (float)ad_ckeep(COOLCFG), o->sc + SST);
        gpu_down(h, o->sc, 7 * 8);
        f = (float)ad_f(o->S, h + SST, h[SV2], o->lr);
    }
    apply_k<<<nbe(o->n), 256>>>(p, g, ema, o->kind == 2 ? o->x0 : nullptr, o->n, f, o->sc + SDIST);
    if (o->kind == 2) {
        gpu_down(h, o->sc + SDIST, 8);
        o->S[DIST] = sqrt(h[0]);
    }
    o->t = t;
    return 1;
}

/* opt.c's bytes: doubles [kind, n, t, lr, S, gv (nseg)], then floats m (n), v (nv), row (nr), and for kind 2 x0 (n), probe (4 np) */
enum { HD = 4 + NST };
ULTRA_C size_t gopt_state(const gopt *o, void *buf)
{
    const size_t nf = o->n + o->nv + o->nr + (o->kind == 2 ? o->n + 4 * o->np : 0), sz = (HD + (size_t)o->nseg) * sizeof(double) + nf * 4;
    if (!buf) return sz;
    double h[HD] = {(double)o->kind, (double)o->n, (double)o->t, o->lr};
    memcpy(h + 4, o->S, sizeof o->S);
    char *b = (char *)buf;
    memcpy(b, h, sizeof h); b += sizeof h;
    gpu_down(b, o->gv, o->nseg * sizeof(double)); b += o->nseg * sizeof(double);
    gpu_down(b, o->m, o->n * 4); b += o->n * 4;
    if (o->nv) gpu_down(b, o->v, o->nv * 4);
    b += o->nv * 4;
    if (o->nr) gpu_down(b, o->row, o->nr * 4);
    b += o->nr * 4;
    if (o->kind == 2) { gpu_down(b, o->x0, o->n * 4); b += o->n * 4; gpu_down(b, o->pr, 16 * o->np); }
    return sz;
}
ULTRA_C void gopt_restore(gopt *o, const void *buf, size_t n)
{
    double h[HD];
    const char *b = (const char *)buf;
    if (n >= sizeof h) memcpy(h, b, sizeof h);
    if (n != gopt_state(o, nullptr) || h[0] != o->kind || h[1] != (double)o->n) { fprintf(stderr, "gopt_restore: state of another optimiser or layout\n"); exit(2); }
    o->t = (int64_t)h[2]; o->lr = h[3];
    memcpy(o->S, h + 4, sizeof o->S); b += sizeof h;
    gpu_up(o->gv, b, o->nseg * sizeof(double)); b += o->nseg * sizeof(double);
    gpu_up(o->m, b, o->n * 4); b += o->n * 4;
    if (o->nv) gpu_up(o->v, b, o->nv * 4);
    b += o->nv * 4;
    if (o->nr) gpu_up(o->row, b, o->nr * 4);
    b += o->nr * 4;
    if (o->kind == 2) { gpu_up(o->x0, b, o->n * 4); b += o->n * 4; gpu_up(o->pr, b, 16 * o->np); }
}

/* the tensor-core product above for other device code (ssl_head.cu): C (M x N) = al L R + be D, L M x K, R K x N (tr: N x K, C = L R^T);
   mm's conditions (M, N, K multiples of 16 up to 65535, 16-byte aligned arrays, fp16 operands with fp32 accumulation) */
ULTRA_C void gopt_mm(const float *L, const float *R, const float *D, float *C, int M, int N, int K, int tr, float al, float be) { mm(L, R, D, C, M, N, K, tr, 0, al, be); }

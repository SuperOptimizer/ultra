/* The device path of the loader's views (ssl_views.h). ssl_data.c's view_make is the reference for every step; here one thread per voxel for
   the cut, the filters, the shifts and the gather. The work cube (side m = n + 2 rad) lives in four float planes kept per sviews, grown to the
   largest view seen. The fill (median grey of the view's real voxels) is a 256-bin histogram of the gather and a one-thread median, so nothing
   comes back to the host. */
extern "C" {   /* C headers without their own guards */
#include "equal.h"
#include "ssl_data.h"
}
#include "ssl_views.h"
#include "ultra.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TID ((size_t)blockIdx.x * blockDim.x + threadIdx.x)
static unsigned nblk(size_t n) { return (unsigned)((n + 255) / 256); }

enum { SV_NREG = 2 * 64, SV_NVC = 2 * 64 };   /* a step's regions (a place's box and a pair's other scan) and globals: ssl_train's MAXP places */
typedef struct { const ssld_sample *s; uint64_t gen; int k; uint8_t *d; size_t cap; unsigned stamp; } sreg;   /* keyed by the load (gen), not the address */
typedef struct { const ssld_sample *s; uint64_t gen; int j, has_ref; uint8_t *tch, *ref; uint32_t *hist; size_t cap; } sview_c;
struct sviews {
    sreg reg[SV_NREG];                 /* within a step (sviews_step): the regions, one slot each */
    sview_c vc[SV_NVC];                /* within a step: the globals made (tch, ref, fill) */
    int cache_on;                      /* between sviews_step and sviews_end */
    int dev;                           /* the device every call runs on (set again on each call: loader and trainer threads differ) */
    unsigned clk;
    float *F, *U, *A, *B;              /* the work cube: the value, the unsharp copy, two scratch planes for the blurs */
    uint8_t *rg, *mask, *view;         /* the region u8; the view's token mask; a view of n^3 for sviews_host */
    uint32_t *hist;                    /* [256] the gather's grey histogram; [256] the fill */
    float *taps;                       /* [3][129] the blurs' taps */
    size_t cap, vcap, tcap;            /* voxels of the work cube, of the view buffer, of the mask */
    uint8_t *raw[2];                   /* the sample's regions on the device */
    size_t rcap[2];
    uint64_t last_gen;                 /* whose regions are up (ssld_sample.gen; 0: none) */
};

/* ---- kernels ---- */
/* the cube of side m about ro from the region (o, size rm); 0 outside it */
__global__ void sv_cut_k(const uint8_t *__restrict__ raw, long long o0, long long o1, long long o2, long long m0, long long m1, long long m2,
                         long long r0, long long r1, long long r2, int m, uint8_t *rg, float *F)
{
    const size_t i = TID, M = (size_t)m * m * m;
    if (i >= M) return;
    const long long z = (long long)(i / ((size_t)m * m)) + r0 - o0, y = (long long)(i / m % m) + r1 - o1, x = (long long)(i % m) + r2 - o2;
    const uint8_t v = z >= 0 && y >= 0 && x >= 0 && z < m0 && y < m1 && x < m2 ? raw[((size_t)z * m1 + y) * m2 + x] : 0;
    rg[i] = v, F[i] = v;
}
/* out = the taps along axis ax over the cube, zero outside it (conv_ax); src8: of src8 != 0 instead of in */
__global__ void sv_conv_k(const float *__restrict__ in, const uint8_t *__restrict__ src8, float *__restrict__ out, int m, int ax, const float *__restrict__ k, int R)
{
    const size_t i = TID, M = (size_t)m * m * m;
    if (i >= M) return;
    const int c[3] = {(int)(i / ((size_t)m * m)), (int)(i / m % m), (int)(i % m)};
    const size_t st = ax == 0 ? (size_t)m * m : ax == 1 ? (size_t)m : 1;
    float s = 0;
    for (int q = -R; q <= R; q++) {
        const int l = c[ax] + q;
        if (l < 0 || l >= m) continue;
        const size_t p = i + (ptrdiff_t)q * (ptrdiff_t)st;
        s += k[q + R] * (src8 ? (src8[p] != 0 ? 1.f : 0.f) : in[p]);
    }
    out[i] = s;
}
__global__ void sv_div_k(float *v, const float *__restrict__ d, const uint8_t *__restrict__ rg, size_t M)
{
    const size_t i = TID;
    if (i < M) v[i] = rg[i] ? v[i] / d[i] : 0;
}
__global__ void sv_unsharp_k(float *v, const float *__restrict__ u, float c, float g, float o, size_t M)
{
    const size_t i = TID;
    if (i < M) v[i] = g * (v[i] + c * (v[i] - u[i])) + o;
}
__global__ void sv_copyf_k(const float *__restrict__ a, float *b, size_t M)
{
    const size_t i = TID;
    if (i < M) b[i] = a[i];
}
/* shift_axis: Catmull-Rom over 4 taps where all four are known and inside the cube, the value unchanged elsewhere */
__global__ void sv_shift_k(const float *__restrict__ in, float *__restrict__ out, const uint8_t *__restrict__ mk, int m, int ax, int base, float w0, float w1, float w2, float w3)
{
    const size_t i = TID, M = (size_t)m * m * m;
    if (i >= M) return;
    const int c[3] = {(int)(i / ((size_t)m * m)), (int)(i / m % m), (int)(i % m)};
    const ptrdiff_t st = ax == 0 ? (ptrdiff_t)m * m : ax == 1 ? (ptrdiff_t)m : 1;
    const int l = c[ax];
    float v = in[i];
    if (l + base - 1 >= 0 && l + base + 2 < m) {
        const size_t a = i + (base - 1) * st;
        if (mk[a] && mk[a + st] && mk[a + 2 * st] && mk[a + 3 * st]) v = w0 * in[a] + w1 * in[a + st] + w2 * in[a + 2 * st] + w3 * in[a + 3 * st];
    }
    out[i] = v;
}
__device__ static inline uint64_t sv_mix(uint64_t z)
{
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
/* gather: output voxel (i0, i1, i2) of the view reads cube voxel start + i . step; 0 stays 0; F (nullptr: the u8 cube) plus white noise of sigma
   s (four 16-bit uniforms of a counter hash of (h, voxel)), rounded once to 1..255, into dst at its arena place; hist: its grey histogram */
__global__ void sv_gather_k(const uint8_t *__restrict__ rg, const float *__restrict__ F, int n, long long start, long long s0, long long s1, long long s2,
                            float sn, uint64_t h, uint8_t *dst, int a1, int a2, int o0, int o1, int o2, uint32_t *hist)
{
    const size_t i = TID, V = (size_t)n * n * n;
    if (i >= V) return;
    const int i0 = (int)(i / ((size_t)n * n)), i1 = (int)(i / n % n), i2 = (int)(i % n);
    const long long p = start + i0 * s0 + i1 * s1 + i2 * s2;
    uint8_t out = 0;
    if (rg[p]) {
        float x = F ? F[p] : (float)rg[p];
        if (sn > 0) {
            const uint64_t g = sv_mix(h + (uint64_t)(i + 1) * 0x9e3779b97f4a7c15ull);
            x += sn * (float)((long long)((g & 0xffff) + (g >> 16 & 0xffff) + (g >> 32 & 0xffff) + (g >> 48)) - 131070);
        }
        x = rintf(x);
        out = (uint8_t)(x < 1 ? 1 : x > 255 ? 255 : x);
        if (hist) atomicAdd(&hist[out], 1u);
    }
    dst[((size_t)(o0 + i0) * a1 + (size_t)(o1 + i1)) * a2 + (size_t)(o2 + i2)] = out;
}
/* the median of the real voxels' greys (hist[1..255]) into hist[256]; 1 when there are none (view_make) */
__global__ void sv_fill_k(uint32_t *hist)
{
    unsigned long long tot = 0, acc = 0;
    for (int g = 1; g < 256; g++) tot += hist[g];
    uint32_t f = 1;
    for (int g = 1; g < 256 && tot; g++)
        if ((acc += hist[g]) * 2 >= tot) { f = (uint32_t)g; break; }
    hist[256] = f;
}
/* ct from tch at the same arena place: masked tokens' real voxels set to the fill */
__global__ void sv_mask_k(const uint8_t *tch, uint8_t *ct, const uint8_t *__restrict__ mask, const uint32_t *__restrict__ hist, int n, int T, int tok,
                          int a1, int a2, int o0, int o1, int o2)
{
    const size_t i = TID, V = (size_t)n * n * n;
    if (i >= V) return;
    const int i0 = (int)(i / ((size_t)n * n)), i1 = (int)(i / n % n), i2 = (int)(i % n);
    const size_t p = ((size_t)(o0 + i0) * a1 + (size_t)(o1 + i1)) * a2 + (size_t)(o2 + i2);
    const uint8_t v = tch[p];
    ct[p] = v && mask && mask[((size_t)(i0 / tok) * T + (size_t)(i1 / tok)) * T + (size_t)(i2 / tok)] ? (uint8_t)hist[256] : v;   /* no mask: a copy */
}

/* a cube of n^3 (a cached view) into an arena at o; with mask, the real voxels of masked tokens set to the fill (hist[256]) */
__global__ void sv_place_k(const uint8_t *__restrict__ src, uint8_t *dst, const uint8_t *__restrict__ mask, const uint32_t *__restrict__ hist, int n, int T, int tok,
                           int a1, int a2, int o0, int o1, int o2)
{
    const size_t i = TID, V = (size_t)n * n * n;
    if (i >= V) return;
    const int i0 = (int)(i / ((size_t)n * n)), i1 = (int)(i / n % n), i2 = (int)(i % n);
    const uint8_t v = src[i];
    dst[((size_t)(o0 + i0) * a1 + (size_t)(o1 + i1)) * a2 + (size_t)(o2 + i2)] =
        v && mask && mask[((size_t)(i0 / tok) * T + (size_t)(i1 / tok)) * T + (size_t)(i2 / tok)] ? (uint8_t)hist[256] : v;
}

/* ---- host side ---- */
static void *dmal(size_t b) { void *p = nullptr; if (cudaMalloc(&p, b) != cudaSuccess) return nullptr; return p; }
sviews *sviews_open(int dev)
{
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1 || dev >= nd) return nullptr;
    if (dev >= 0) GPU_CK(cudaSetDevice(dev));
    else GPU_CK(cudaGetDevice(&dev));
    sviews *v = (sviews *)calloc(1, sizeof *v);
    v->dev = dev;
    v->hist = (uint32_t *)dmal(257 * 4), v->taps = (float *)dmal(3 * 129 * 4);
    if (!v->hist || !v->taps) { sviews_close(v); return nullptr; }
    return v;
}
void sviews_close(sviews *v)
{
    if (!v) return;
    cudaFree(v->F), cudaFree(v->U), cudaFree(v->A), cudaFree(v->B), cudaFree(v->rg), cudaFree(v->mask), cudaFree(v->view), cudaFree(v->hist), cudaFree(v->taps);
    cudaFree(v->raw[0]), cudaFree(v->raw[1]);
    for (int r = 0; r < SV_NREG; r++) cudaFree(v->reg[r].d);
    for (int c = 0; c < SV_NVC; c++) cudaFree(v->vc[c].tch), cudaFree(v->vc[c].ref), cudaFree(v->vc[c].hist);
    free(v);
}
void sviews_sync(void) { GPU_CK(cudaDeviceSynchronize()); }
static int grow(sviews *v, size_t M)
{
    if (M <= v->cap) return 0;
    cudaFree(v->F), cudaFree(v->U), cudaFree(v->A), cudaFree(v->B), cudaFree(v->rg);
    v->F = (float *)dmal(M * 4), v->U = (float *)dmal(M * 4), v->A = (float *)dmal(M * 4), v->B = (float *)dmal(M * 4), v->rg = (uint8_t *)dmal(M);
    v->cap = v->F && v->U && v->A && v->B && v->rg ? M : 0;
    return v->cap ? 0 : -1;
}
int sviews_reserve(sviews *v, int n, int box, int places)
{
    GPU_CK(cudaSetDevice(v->dev));
    const size_t m = (size_t)n + 2 * SSLD_PAD, b = (size_t)box + 2 * SSLD_PAD;   /* rad <= SSLD_PAD: eq_radius of the constants in use is at most 12, + 2 */
    if (grow(v, m * m * m)) return -1;
    for (int k = 0; k < 2; k++)
        if (b * b * b > v->rcap[k]) {
            cudaFree(v->raw[k]);
            v->raw[k] = (uint8_t *)dmal(b * b * b), v->rcap[k] = v->raw[k] ? b * b * b : 0;
            if (!v->raw[k]) return -1;
        }
    /* a step's cache: a region slot per place, its two globals (tch, ref, fill) */
    const size_t B3 = b * b * b, N3 = (size_t)n * n * n;
    for (int r = 0; r < places && r < SV_NREG; r++)
        if (B3 > v->reg[r].cap) {
            cudaFree(v->reg[r].d);
            if (!(v->reg[r].d = (uint8_t *)dmal(B3))) return v->reg[r].cap = 0, -1;
            v->reg[r].cap = B3;
        }
    for (int c = 0; c < 2 * places && c < SV_NVC; c++) {
        sview_c *e = &v->vc[c];
        if (N3 > e->cap) {
            cudaFree(e->tch), cudaFree(e->ref);
            e->tch = (uint8_t *)dmal(N3), e->ref = (uint8_t *)dmal(N3), e->cap = e->tch && e->ref ? N3 : 0;
        }
        if (!e->hist) e->hist = (uint32_t *)dmal(257 * 4);
        if (!e->cap || !e->hist) return -1;
    }
    return 0;
}
static int up_regions(sviews *v, const ssld_sample *s)
{
    if (s->gen && v->last_gen == s->gen) return 0;
    const uint8_t *src[2] = {s->raw, s->raw1};
    const int64_t *m[2] = {s->raw_m, s->raw1_m};
    for (int k = 0; k < 2; k++) {
        if (!src[k]) continue;
        const size_t N = (size_t)m[k][0] * (size_t)m[k][1] * (size_t)m[k][2];
        if (N > v->rcap[k]) { cudaFree(v->raw[k]); v->raw[k] = (uint8_t *)dmal(N), v->rcap[k] = v->raw[k] ? N : 0; }
        if (!v->raw[k]) return -1;
        GPU_CK(cudaMemcpy(v->raw[k], src[k], N, cudaMemcpyHostToDevice));
    }
    v->last_gen = s->gen;
    return 0;
}
/* the taps of a sampled Gaussian of sigma sig (ssl_data.c gtaps): its radius, 0 for none */
static int taps_of(double sig, float *k)
{
    if (sig < 0.05) { k[0] = 1; return 0; }
    int R = (int)ceil(4 * sig);
    if (R > 64) R = 64;
    double t = 0;
    for (int q = -R; q <= R; q++) t += exp(-0.5 * q * q / (sig * sig));
    for (int q = -R; q <= R; q++) k[q + R] = (float)(exp(-0.5 * q * q / (sig * sig)) / t);
    return R;
}
/* the taps of taps_of on the device, in stream order (a host copy per blur was a synchronous pageable cudaMemcpy that stalled the loader) */
__global__ void sv_taps_k(float *k, double sig, int R)
{
    __shared__ double t[129];
    const int q = (int)threadIdx.x - R;
    if (q <= R) t[q + R] = exp(-0.5 * q * q / (sig * sig));
    __syncthreads();
    if (q > R) return;
    double s = 0;
    for (int u = 0; u <= 2 * R; u++) s += t[u];
    k[q + R] = (float)(t[q + R] / s);
}
/* dst = the normalised Gaussian of sigma sig of src over the known voxels of rg (nblur3), src and dst may be the same; slot: the taps' slot */
static void nblur(sviews *v, const float *src, float *dst, int m, double sig, int slot)
{
    float k[129];
    const int R = taps_of(sig, k);   /* the radius (host taps are the reference's, ssl_data.c gtaps) */
    const size_t M = (size_t)m * m * m;
    if (!R) { if (src != dst) sv_copyf_k<<<nblk(M), 256>>>(src, dst, M); return; }
    float *dk = v->taps + slot * 129;
    sv_taps_k<<<1, 2 * R + 1>>>(dk, sig, R);
    sv_conv_k<<<nblk(M), 256>>>(src, nullptr, v->A, m, 2, dk, R);
    sv_conv_k<<<nblk(M), 256>>>(v->A, nullptr, v->B, m, 1, dk, R);
    sv_conv_k<<<nblk(M), 256>>>(v->B, nullptr, dst, m, 0, dk, R);   /* dst is written only by the last pass */
    sv_conv_k<<<nblk(M), 256>>>(nullptr, v->rg, v->A, m, 2, dk, R);
    sv_conv_k<<<nblk(M), 256>>>(v->A, nullptr, v->B, m, 1, dk, R);
    sv_conv_k<<<nblk(M), 256>>>(v->B, nullptr, v->A, m, 0, dk, R);
    sv_div_k<<<nblk(M), 256>>>(dst, v->A, v->rg, M);
}
/* F = g U(B(rg)) + o over the cube (look_apply); F already holds rg as floats */
static void look(sviews *v, const eq_filter *e, int m)
{
    const size_t M = (size_t)m * m * m;
    nblur(v, v->F, v->F, m, e->sb, 0);
    if (e->c != 0) nblur(v, v->F, v->U, m, e->su, 1);
    sv_unsharp_k<<<nblk(M), 256>>>(v->F, e->c != 0 ? v->U : v->F, (float)e->c, (float)e->g, (float)e->o, M);
}
static int ident(const eq_filter *e) { return e->g == 1 && e->o == 0 && e->sb < 0.05 && e->c == 0; }
/* the gather's start and steps in the cube for view w (gather) */
static void steps(const ssld_view *w, int rad, long long *start, long long st[3])
{
    const int n = w->n, m = n + 2 * rad, *P = ssld_perm[w->perm];
    const long long s[3] = {(long long)m * m, m, 1};
    *start = 0;
    for (int a = 0; a < 3; a++) {
        const int rev = w->flip >> a & 1;
        st[a] = (rev ? -1 : 1) * s[P[a]], *start += (rad + (rev ? n - 1 : 0)) * s[P[a]];
    }
}
/* the view of w out of a region on the device into dst (an arena of sides an at o): look, shifts, gather with noise (hist: its grey histogram,
   nullptr none); ref: the cube through the base filter (none: the u8 cube), gathered without noise */
static int make_view(sviews *v, const ssld_sample *s, const ssld_view *w, const uint8_t *reg, uint8_t *dst, const int an[3], const int o[3], uint32_t *hist, int ref)
{
    const int n = w->n, rb = eq_radius(&w->base), rl = eq_radius(&w->look), rad = (rb > rl ? rb : rl) + 2, m = n + 2 * rad;
    const size_t M = (size_t)m * m * m, V = (size_t)n * n * n;
    if (rad > SSLD_PAD) return fprintf(stderr, "sviews: a filter of radius %d needs more context than the %d read about the box\n", rad, SSLD_PAD), -1;
    if (grow(v, M)) return fprintf(stderr, "sviews: no device memory for a %d^3 cube\n", m), -1;
    const int64_t *ro = w->src ? s->raw1_o : s->raw_o, *rm = w->src ? s->raw1_m : s->raw_m;
    sv_cut_k<<<nblk(M), 256>>>(reg, ro[0], ro[1], ro[2], rm[0], rm[1], rm[2], w->o[0] - rad, w->o[1] - rad, w->o[2] - rad, m, v->rg, v->F);
    long long start, st[3];
    steps(w, rad, &start, st);
    if (ref) {
        const float *rf = nullptr;
        if (!ident(&w->base)) look(v, &w->base, m), rf = v->F;
        sv_gather_k<<<nblk(V), 256>>>(v->rg, rf, n, start, st[0], st[1], st[2], 0, 0, dst, an[1], an[2], o[0], o[1], o[2], nullptr);
        return 0;
    }
    look(v, &w->look, m);
    float *a = v->F, *b = v->U;
    for (int ax = 0; ax < 3; ax++) {
        if (fabs(w->shift[ax]) <= 1e-9) continue;
        const double d = w->shift[ax], t = d >= 0 ? d : d + 1;
        const int base = d >= 0 ? 0 : -1;
        const double c0 = (-t * t * t + 2 * t * t - t) / 2, c1 = (3 * t * t * t - 5 * t * t + 2) / 2, c2 = (-3 * t * t * t + 4 * t * t + t) / 2, c3 = (t * t * t - t * t) / 2;
        sv_shift_k<<<nblk(M), 256>>>(a, b, v->rg, m, ax, base, (float)c0, (float)c1, (float)c2, (float)c3);
        float *x = a; a = b, b = x;
    }
    const float sn = (float)(w->noise * sqrt(3.0) / 65536);
    if (hist) GPU_CK(cudaMemsetAsync(hist, 0, 257 * 4, 0));
    sv_gather_k<<<nblk(V), 256>>>(v->rg, a, n, start, st[0], st[1], st[2], sn, w->h, dst, an[1], an[2], o[0], o[1], o[2], hist);
    return 0;
}
static int mask_up(sviews *v, const ssld_view *w)   /* the view's token mask on the device (v->mask) */
{
    const int T = w->n / SSLD_TOK;
    const size_t TT = (size_t)T * T * T;
    if (TT > v->tcap) { cudaFree(v->mask); v->mask = (uint8_t *)dmal(TT), v->tcap = v->mask ? TT : 0; }
    if (!v->mask) return fprintf(stderr, "sviews: no device memory\n"), -1;
    GPU_CK(cudaMemcpy(v->mask, w->mask, TT, cudaMemcpyHostToDevice));
    return 0;
}
/* the region a view is cut from, on the device: within a step (sviews_step) one slot per region, kept for the step's other views of the
   sample; outside a step the last sample's alone (tests and benches remake their samples at the same addresses) */
static const uint8_t *region(sviews *v, const ssld_sample *s, int k)
{
    const uint8_t *src = k ? s->raw1 : s->raw;
    const int64_t *m = k ? s->raw1_m : s->raw_m;
    if (!src) return nullptr;
    if (!v->cache_on) return up_regions(v, s) ? nullptr : v->raw[k];
    const size_t N = (size_t)m[0] * (size_t)m[1] * (size_t)m[2];
    int lru = 0;
    for (int r = 0; r < SV_NREG; r++) {
        sreg *g = &v->reg[r];
        if (g->s && s->gen && g->gen == s->gen && g->k == k) { g->stamp = ++v->clk; return g->d; }   /* gen 0 (not from ssld_load): never cached */
        if (!v->reg[lru].s) continue;
        if (!g->s || g->stamp < v->reg[lru].stamp) lru = r;
    }
    sreg *g = &v->reg[lru];
    if (N > g->cap) { cudaFree(g->d); g->d = (uint8_t *)dmal(N), g->cap = g->d ? N : 0; }
    if (!g->d) return nullptr;
    GPU_CK(cudaMemcpy(g->d, src, N, cudaMemcpyHostToDevice));
    g->s = s, g->gen = s->gen, g->k = k, g->stamp = ++v->clk;
    return g->d;
}
void sviews_step(sviews *v)
{
    for (int r = 0; r < SV_NREG; r++) v->reg[r].s = nullptr;
    for (int c = 0; c < SV_NVC; c++) v->vc[c].s = nullptr;
    v->cache_on = 1;
}
void sviews_end(sviews *v)
{
    for (int r = 0; r < SV_NREG; r++) v->reg[r].s = nullptr;
    for (int c = 0; c < SV_NVC; c++) v->vc[c].s = nullptr;
    v->cache_on = 0, v->last_gen = 0;
}
/* within a step: a global's view, ref and fill made once (the teacher's tch, the student's ct and the MGM target are all cut from it) */
static sview_c *cached(sviews *v, const ssld_sample *s, int j, const uint8_t *reg, int ref)
{
    const ssld_view *w = &s->v[j];
    sview_c *e = nullptr;
    for (int c = 0; c < SV_NVC && !e; c++)
        if (v->vc[c].s && s->gen && v->vc[c].gen == s->gen && v->vc[c].j == j) e = &v->vc[c];
    const size_t V = (size_t)w->n * w->n * w->n;
    const int cube[3] = {w->n, w->n, w->n}, zero[3] = {0, 0, 0};
    if (!e) {
        for (int c = 0; c < SV_NVC && !e; c++) if (!v->vc[c].s) e = &v->vc[c];
        if (!e) return nullptr;   /* more globals in a step than the cache holds: made each time */
        if (V > e->cap) {
            cudaFree(e->tch), cudaFree(e->ref);
            e->tch = (uint8_t *)dmal(V), e->ref = (uint8_t *)dmal(V), e->cap = e->tch && e->ref ? V : 0;
        }
        if (!e->hist) e->hist = (uint32_t *)dmal(257 * 4);
        if (!e->cap || !e->hist) return nullptr;
        if (make_view(v, s, w, reg, e->tch, cube, zero, e->hist, 0)) return nullptr;
        sv_fill_k<<<1, 1>>>(e->hist);
        e->s = s, e->gen = s->gen, e->j = j, e->has_ref = 0;
    }
    if (ref && !e->has_ref) {
        if (make_view(v, s, w, reg, e->ref, cube, zero, nullptr, 1)) return nullptr;
        e->has_ref = 1;
    }
    return e;
}
int sviews_put(sviews *v, const ssld_sample *s, int j, uint8_t *d_ct, uint8_t *d_tch, uint8_t *d_ref, const int an[3], const int o[3])
{
    GPU_CK(cudaSetDevice(v->dev));
    const ssld_view *w = &s->v[j];
    const uint8_t *reg = region(v, s, w->src);
    if (!reg) return fprintf(stderr, "sviews: draw %llu view %d: no region on the device (ssld_opt.views_gpu off, or no memory)\n", (unsigned long long)s->i, j), -1;
    const int n = w->n, T = n / SSLD_TOK;
    const size_t V = (size_t)n * n * n;
    const int masked = d_ct && w->global && w->masked && w->nmask && w->mask;
    sview_c *e = v->cache_on && w->global ? cached(v, s, j, reg, d_ref != nullptr) : nullptr;
    if (e) {   /* from the step's cache: placed into the arenas */
        if (masked && mask_up(v, w)) return -1;
        if (d_tch) sv_place_k<<<nblk(V), 256>>>(e->tch, d_tch, nullptr, e->hist, n, T, SSLD_TOK, an[1], an[2], o[0], o[1], o[2]);
        if (d_ct) sv_place_k<<<nblk(V), 256>>>(e->tch, d_ct, masked ? v->mask : nullptr, e->hist, n, T, SSLD_TOK, an[1], an[2], o[0], o[1], o[2]);
        if (d_ref) sv_place_k<<<nblk(V), 256>>>(e->ref, d_ref, nullptr, e->hist, n, T, SSLD_TOK, an[1], an[2], o[0], o[1], o[2]);
        GPU_CK(cudaGetLastError());
        return 0;
    }
    uint8_t *vt = d_tch ? d_tch : d_ct;   /* the unmasked view lands in tch, or straight in ct */
    if (vt) {
        if (make_view(v, s, w, reg, vt, an, o, v->hist, 0)) return -1;
        if (masked) {   /* ct masked from tch, or in place when only ct is asked for */
            if (mask_up(v, w)) return -1;
            sv_fill_k<<<1, 1>>>(v->hist);
            sv_mask_k<<<nblk(V), 256>>>(vt, d_ct, v->mask, v->hist, n, T, SSLD_TOK, an[1], an[2], o[0], o[1], o[2]);   /* elementwise: vt may be d_ct */
        } else if (d_ct && d_tch)   /* unmasked: ct is tch */
            sv_mask_k<<<nblk(V), 256>>>(d_tch, d_ct, nullptr, v->hist, n, 1, 1, an[1], an[2], o[0], o[1], o[2]);
    }
    if (d_ref && make_view(v, s, w, reg, d_ref, an, o, nullptr, 1)) return -1;
    GPU_CK(cudaGetLastError());
    return 0;
}
int sviews_host(sviews *v, const ssld_sample *s, int j, uint8_t *ct, uint8_t *tch, uint8_t *ref)
{
    const int n = s->v[j].n, an[3] = {n, n, n}, o[3] = {0, 0, 0};
    const size_t V = (size_t)n * n * n;
    if (3 * V > v->vcap) { cudaFree(v->view); v->view = (uint8_t *)dmal(3 * V), v->vcap = v->view ? 3 * V : 0; }
    if (!v->view) return -1;
    const int all = !ct && !tch && !ref;   /* benches: every output the view has, kept on the device */
    uint8_t *dc = ct || all ? v->view : nullptr, *dt = tch || (all && s->v[j].global) ? v->view + V : nullptr, *dr = ref || (all && s->v[j].global) ? v->view + 2 * V : nullptr;
    if (sviews_put(v, s, j, dc, dt, dr, an, o)) return -1;
    if (ct) GPU_CK(cudaMemcpy(ct, dc, V, cudaMemcpyDeviceToHost));
    if (tch) GPU_CK(cudaMemcpy(tch, dt, V, cudaMemcpyDeviceToHost));
    if (ref) GPU_CK(cudaMemcpy(ref, dr, V, cudaMemcpyDeviceToHost));
    return 0;
}

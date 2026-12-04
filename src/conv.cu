/* conv_k: ufsm's conv_fwd_f4v_k (lp_f4v.cu 225-372, MMA core lp_f4fwd.cuh 19-91, epilogue lp_common.cuh 1077-1163 at 23c6f743) with
   the tile made a run-time box of voxels. A block computes one tile (<= 512 points: warp w the points
   64 w .. 64 w + 63, four rows of two 8-point n-tiles) for 32 output channels. Each lane's ldmatrix row is the halo position of its
   own point, so any box shape keeps the MMA feed of the fixed tile; the 27 tap offsets of the box's halo are a table in smem. */
#include "ultra.h"
#include "conv.h"
#include "mx.cuh"
#include "lg16.cuh"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>

enum { NI = (TILE_H + 255) / 256, XS = TILE_H * 16, WOFF = TILE_H * 17, BUF = WOFF + CONV_WSEG };

/* a / m for a < 2048, m <= 1152 by one multiply with the RN reciprocal: |error| < 1.5e-4 < 0.5 / m */
__device__ __forceinline__ int fdiv(int a, float inv) { return __float2int_rz(((float)a + 0.5f) * inv); }
/* the halo index of point p of a bx x by box (0 past the box) */
__device__ __forceinline__ int hbase(int p, int P, int bx, int bxy, float ibx, float ibxy, int hx, int hy)
{
    const int pz = fdiv(p, ibxy), r = p - pz * bxy, py = fdiv(r, ibx);
    return p < P ? (pz * hy + py) * hx + r - py * bx : 0;
}

/* the tower's bf16 stream (conv.h yb / resb; bf16.h, bit for bit): round to nearest even, a NaN kept one */
__device__ __forceinline__ unsigned short bf16_st(float x)
{
    const unsigned u = __float_as_uint(x);
    return (unsigned short)((u & 0x7fffffffu) > 0x7f800000u ? u >> 16 | 0x40u : (u + 0x7fffu + (u >> 16 & 1u)) >> 16);
}
__device__ __forceinline__ float bf16_ld(const uint16_t *p, size_t i) { return __uint_as_float((unsigned)__ldg(p + i) << 16); }

/* MC: more than one 32-channel input chunk. E: epilogue, bit 0 residual, bit 1 mask (backward-data), 4 fp32 head, bit 3 the bf16
   stream (yb written; with bit 0 the residual is resb's) */
template <bool MC, int E>
__global__ void __launch_bounds__(256, 2) conv_k(conv_p p)
{
    extern __shared__ __align__(128) uint8_t sm[];
    const int nch = MC ? p.ci / 32 : 1, nbo = p.co / 32, cb = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int D = p.n[0], H = p.n[1], W = p.n[2];
    const size_t V = (size_t)D * H * W;
    const tile tl = p.tl[blockIdx.x];
    const int bz = tl.b & 1023, by = tl.b >> 10 & 1023, bx = tl.b >> 20, hx = bx + 2, hy = by + 2, NH = hx * hy * (bz + 2), P = bx * by * bz;
    const int bxy = bx * by, hxy = hx * hy;
    const float ibx = __frcp_rn((float)bx), ibxy = __frcp_rn((float)bxy), ihx = __frcp_rn((float)hx), ihxy = __frcp_rn((float)hxy);
    if (p.tskip && p.tskip[blockIdx.x] == 1) {   /* a tile inside the mask: zeros, and done */
        const int yh = p.yh ? p.yh : nbo, ycb = cb < yh ? cb : cb - yh;
        uint8_t *yt = (uint8_t *)(cb < yh ? p.y : p.y1), *yq = yt + (size_t)ycb * V * 16, *ys = yt + (size_t)(cb < yh ? yh : nbo - yh) * V * 16 + (size_t)ycb * V;
        for (int pt = threadIdx.x; pt < P; pt += 256) {
            const int pz = fdiv(pt, ibxy), rm = pt - pz * bxy, py = fdiv(rm, ibx);
            const size_t v = (size_t)((tl.z + pz) * H + tl.y + py) * W + tl.x + rm - py * bx;
            if constexpr (E == 4) {
                for (int k = cb * 32; k < cb * 32 + 32 && k < p.K; k++) head_st(p.y, (size_t)k * V + v, 0.f);
            } else {
                *(uint4 *)(yq + v * 16) = make_uint4(0u, 0u, 0u, 0u);
                ys[v] = (uint8_t)(mx_exp(0.f) + 127);
                if constexpr ((E & 8) != 0)
                    for (int k = cb * 32; k < cb * 32 + 32; k++) p.yb[(size_t)k * V + v] = 0;
            }
        }
        return;
    }
    int *toff = (int *)(sm + (MC ? 2 : 1) * BUF);   /* halo offset of tap t (27 .. 29: tap 26) */
    if (threadIdx.x < 30) {
        const int tt = threadIdx.x < 27 ? threadIdx.x : 26;
        toff[threadIdx.x] = ((tt / 9) * hy + tt / 3 % 3) * hx + tt % 3;
    }
    int off[NI];   /* staged positions: voxel, -1 outside the window (zero row), -2 past the halo */
#pragma unroll
    for (int k = 0; k < NI; k++) {
        const int li = threadIdx.x + 256 * k, iz = fdiv(li, ihxy), rm = li - iz * hxy, iy = fdiv(rm, ihx), ix = rm - iy * hx;
        const int z = tl.z + iz - 1, y = tl.y + iy - 1, x = tl.x + ix - 1;
        off[k] = li >= NH ? -2 : z >= 0 && z < D && y >= 0 && y < H && x >= 0 && x < W ? (z * H + y) * W + x : -1;
    }
    unsigned sreg[NI];
    auto issue = [&](int c) {
        uint8_t *sx = sm + (c & 1) * BUF;
        const int xh = p.xh ? p.xh : nch, cc = c < xh ? c : c - xh;   /* block cc of the part that holds input block c */
        const uint8_t *xt = c < xh ? p.x : p.x1;
        const uint8_t *xq = xt + (size_t)cc * V * 16, *xs = xt + (size_t)(c < xh ? xh : nch - xh) * V * 16 + (size_t)cc * V;
#pragma unroll
        for (int k = 0; k < NI; k++) {
            if (off[k] == -2) continue;
            const bool ok = off[k] >= 0;
            cp_async16(sx + (threadIdx.x + 256 * k) * 16, ok ? xq + (size_t)off[k] * 16 : p.x, ok);
            sreg[k] = ok ? __ldg(xs + off[k]) : 127u;
        }
        const uint8_t *ws = p.w + ((size_t)cb * nch + c) * CONV_WSEG;
        for (int i = threadIdx.x; i < CONV_WSEG / 16; i += 256) cp_async16(sx + WOFF + i * 16, ws + i * 16, true);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    /* this thread's rows of chunk c landed: scale bytes, relu = clear the negative nibbles */
    auto land = [&](int c) {
        uint8_t *sx = sm + (c & 1) * BUF;
#pragma unroll
        for (int k = 0; k < NI; k++) {
            if (off[k] == -2) continue;
            const int li = threadIdx.x + 256 * k;
            sx[XS + li] = (uint8_t)sreg[k];
            if (p.relu && off[k] >= 0) {
                uint4 r = *(uint4 *)(sx + li * 16);
                r.x &= ~((r.x >> 3 & 0x11111111u) * 15u); r.y &= ~((r.y >> 3 & 0x11111111u) * 15u);
                r.z &= ~((r.z >> 3 & 0x11111111u) * 15u); r.w &= ~((r.w >> 3 & 0x11111111u) * 15u);
                *(uint4 *)(sx + li * 16) = r;
            }
        }
    };

    const int mat = lane >> 3, isB = mat & 1, p0 = warp * 64;
    unsigned R[4];   /* byte offset of this lane's ldmatrix row (point of row r, n-tile mat / 2, column lane % 8) */
#pragma unroll
    for (int r = 0; r < 4; r++) R[r] = 16 * hbase(p0 + r * 16 + (mat >> 1) * 8 + (lane & 7), P, bx, bxy, ibx, ibxy, hx, hy);
    const int s0 = hbase(p0 + t * 16 + g, P, bx, bxy, ibx, ibxy, hx, hy), s1 = hbase(p0 + t * 16 + 8 + g, P, bx, bxy, ibx, ibxy, hx, hy);   /* scales: row t, column g / g + 8 */
    float acc[2][4][2][4];
#pragma unroll
    for (int m = 0; m < 2; m++)
#pragma unroll
        for (int r = 0; r < 4; r++)
#pragma unroll
            for (int q = 0; q < 2; q++)
#pragma unroll
                for (int k = 0; k < 4; k++) acc[m][r][q][k] = 0.f;

    issue(0);
    for (int c = 0; c < nch; c++) {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        land(c);
        __syncthreads();
        if (MC && c + 1 < nch) issue(c + 1);
        if (p0 >= P) continue;
        const uint8_t *sx = sm + (c & 1) * BUF, *ss = sx + XS;
        const unsigned xa = smem_u32(sx), wa = smem_u32(sx + WOFF);
        const unsigned short *was = (const unsigned short *)(sx + WOFF + 14 * 1024);
        const unsigned lm = p.s2wl ? p.s2m[(p.s2bwd ? cb + p.cb0 : c) / p.s2wl] : 0x3fffu;   /* live tap pairs (stride-2 e_la) */
        int oA = toff[0], oB = toff[1];
#pragma unroll
        for (int pp = 0; pp < 14; pp++) {
            if (!(lm >> pp & 1)) { oA = toff[2 * pp + 2]; oB = toff[2 * pp + 3]; continue; }
            const unsigned o = 16 * (isB ? oB : oA);
            unsigned b0[4], b1[4], b2[4], b3[4];
            ldsm_x4(b0, xa + R[0] + o); ldsm_x4(b1, xa + R[1] + o); ldsm_x4(b2, xa + R[2] + o); ldsm_x4(b3, xa + R[3] + o);
            const unsigned sc = ss[s0 + oA] | ss[s0 + oB] << 8 | ss[s1 + oA] << 16 | ss[s1 + oB] << 24;
            oA = toff[2 * pp + 2]; oB = toff[2 * pp + 3];
#pragma unroll
            for (int m = 0; m < 2; m++) {
                unsigned af[4];
                ldsm_x4(af, wa + pp * 1024 + sw16(m * 16 + (mat & 1) * 8 + (lane & 7), mat >> 1));
                const unsigned sa = was[pp * 32 + m * 16 + g + 8 * (t & 1)];
                mma_f4<0, 0, 0, 0>(acc[m][0][0], af, b0, sa, sc); mma_f4<0, 0, 2, 0>(acc[m][0][1], af, b0 + 2, sa, sc);
                mma_f4<0, 0, 0, 1>(acc[m][1][0], af, b1, sa, sc); mma_f4<0, 0, 2, 1>(acc[m][1][1], af, b1 + 2, sa, sc);
                mma_f4<0, 0, 0, 2>(acc[m][2][0], af, b2, sa, sc); mma_f4<0, 0, 2, 2>(acc[m][2][1], af, b2 + 2, sa, sc);
                mma_f4<0, 0, 0, 3>(acc[m][3][0], af, b3, sa, sc); mma_f4<0, 0, 2, 3>(acc[m][3][1], af, b3 + 2, sa, sc);
            }
        }
    }
    __syncthreads();

    /* epilogue: per row of 16 points through a [16][36] fp32 buffer, so lane (vx, qd) holds channels 16 qd .. + 15 of point vx */
    float *tb = (float *)sm + warp * 16 * 36;
    const int vx = lane >> 1, qd = lane & 1, c0 = cb * 32 + 16 * qd;
    float bias[16];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const float4 b = p.bias ? __ldg((const float4 *)(p.bias + c0) + k) : make_float4(0.f, 0.f, 0.f, 0.f);
        bias[4 * k] = b.x; bias[4 * k + 1] = b.y; bias[4 * k + 2] = b.z; bias[4 * k + 3] = b.w;
    }
    /* this block's part of the mask and of the output: its data and scale rows */
    const int mh = p.mh ? p.mh : nbo, yh = p.yh ? p.yh : nbo, mcb = cb < mh ? cb : cb - mh, ycb = cb < yh ? cb : cb - yh;
    const uint8_t *mk = (cb < mh ? p.mask : p.mask1) + (size_t)mcb * V * 16;
    uint8_t *yt = (uint8_t *)(cb < yh ? p.y : p.y1), *yq = yt + (size_t)ycb * V * 16, *ys = yt + (size_t)(cb < yh ? yh : nbo - yh) * V * 16 + (size_t)ycb * V;
    int vv[4];   /* voxel of this lane's point in row r, -1 past the box */
    uint2 rq[4], mq[4];
    unsigned rs[4];
#pragma unroll
    for (int r = 0; r < 4; r++) {
        const int pt = p0 + r * 16 + vx, pz = fdiv(pt, ibxy), rm = pt - pz * bxy, py = fdiv(rm, ibx);
        vv[r] = pt < P ? ((tl.z + pz) * H + tl.y + py) * W + tl.x + rm - py * bx : -1;
        const size_t row = (size_t)cb * V + vv[r];
        rq[r] = mq[r] = make_uint2(0u, 0u);
        rs[r] = 0u;
        if (vv[r] >= 0 && (E & 9) == 1) { rq[r] = __ldg((const uint2 *)(p.res + row * 16) + qd); rs[r] = __ldg(p.res + (size_t)nbo * V * 16 + row); }
        if (vv[r] >= 0 && (E & 2)) mq[r] = __ldg((const uint2 *)(mk + (size_t)vv[r] * 16) + qd);
    }
#pragma unroll
    for (int r = 0; r < 4; r++) {
        if (p0 + r * 16 >= P) break;
#pragma unroll
        for (int q = 0; q < 2; q++)
#pragma unroll
            for (int m = 0; m < 2; m++)
#pragma unroll
                for (int k = 0; k < 4; k++) tb[(8 * q + 2 * t + (k & 1)) * 36 + m * 16 + g + 8 * (k >> 1)] = acc[m][r][q][k];
        __syncwarp();
        float v[16];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const float4 f = *(const float4 *)(tb + vx * 36 + 16 * qd + 4 * k);
            v[4 * k] = f.x; v[4 * k + 1] = f.y; v[4 * k + 2] = f.z; v[4 * k + 3] = f.w;
        }
        __syncwarp();
        const bool ok = vv[r] >= 0;
        if constexpr (E == 4) {
            const size_t hy = (size_t)c0 * V + vv[r];   /* the head: fp16 logit planes (lg16.cuh) */
#pragma unroll
            for (int j = 0; j < 16; j++) if (ok && c0 + j < p.K) head_st(p.y, hy + (size_t)j * V, bias[j] + v[j]);
        } else {
            float rv[16];
            const float s = mx_scale(rs[r]);
#pragma unroll
            for (int j = 0; j < 16; j += 2) {
                e2m1_dec2((j < 8 ? rq[r].x : rq[r].y) >> (4 * (j & 7)), rv[j], rv[j + 1]);
                rv[j] = E & 1 ? rv[j] * s : 0.f;
                rv[j + 1] = E & 1 ? rv[j + 1] * s : 0.f;
            }
            if constexpr ((E & 9) == 9) {   /* the stream's residual: bf16 planes */
#pragma unroll
                for (int j = 0; j < 16; j++) rv[j] = ok ? bf16_ld(p.resb, (size_t)(c0 + j) * V + vv[r]) : 0.f;
            }
#pragma unroll
            for (int j = 0; j < 16; j++) {
                const unsigned n = (j < 8 ? mq[r].x : mq[r].y) >> (4 * (j & 7)) & 15u;
                v[j] = E & 2 ? rv[j] + (n - 1u < 7u ? v[j] : 0.f) : (bias[j] + rv[j]) + v[j];
            }
            if constexpr ((E & 8) != 0) {
                if (ok) {
#pragma unroll
                    for (int j = 0; j < 16; j++) p.yb[(size_t)(c0 + j) * V + vv[r]] = bf16_st(v[j]);
                }
            }
            unsigned am = 0;
#pragma unroll
            for (int j = 0; j < 16; j++) am = amax_u(am, v[j]);
            am = max(am, __shfl_xor_sync(0xffffffffu, am, 1));
            const int e = mx_exp(__uint_as_float(am));
            /* the SR key counts output blocks of the whole conv (cb0: this launch's first) and voxels of the whole window (Vg, z0) */
            const size_t row = p.Vg ? (size_t)(cb + p.cb0) * p.Vg + (size_t)p.z0 * H * W + vv[r] : (size_t)(cb + p.cb0) * V + vv[r];
            unsigned w[2];
            mx4_enc16(v, exp2i(-e), p.seed, row * 4 + 2 * qd, w);
            if (ok) {
                *(uint2 *)(yq + (size_t)vv[r] * 16 + 8 * qd) = make_uint2(w[0], w[1]);
                if (!qd) ys[vv[r]] = (uint8_t)(e + 127);
            }
        }
    }
}


/* conv2_k (co a multiple of 64, two or more input chunks): persistent, one CTA of 16 warps a SM, a ring of two stages. Work item =
   (tile, pair of 32-output blocks), pairs fastest (the tile's input is reused from L2); a CTA keeps one pair (grid a multiple of the
   pair count). The steps (item, 32-input chunk c) of a CTA are flattened and step s + 1 is staged while step s is computed and its
   item's epilogue runs. A stage holds the input chunk (halo rows, scales, toff) and the chunk's weight segments of both output
   blocks; warp w computes block 2 cbp + (w >> 3) on points 64 (w & 7) .. + 63. Against conv_k: the input chunk is staged once for
   64 outputs, 16 warps a SM where conv_k's two-chunk CTAs fit one, and loads overlap the MMAs and epilogue. */
enum { WSEG2 = 2 * CONV_WSEG, TOFF2 = WOFF + WSEG2, STG2 = TOFF2 + 128, NI2 = (TILE_H + 511) / 512, CONV2_SM = 2 * STG2 };
static_assert(CONV2_SM <= 99 * 1024 && 16 * 8 * 36 * 4 <= TILE_H * 16, "conv2_k stages");
template <int E>
__global__ void __launch_bounds__(512, 1) conv2_k(conv_p p, int nitems)
{
    extern __shared__ __align__(128) uint8_t sm[];
    /* co a multiple of 64 (conv() routes nothing else here): every item is a whole pair of output blocks */
    const int nch = p.ci / 32, nbo = p.co / 32, ncbp = nbo / 2, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int D = p.n[0], H = p.n[1], W = p.n[2];
    const size_t V = (size_t)D * H * W;
    const int G = gridDim.x;
    /* items whose tile is inside the mask: zeros for their blocks, before the pipeline (which never stages them) */
    if (p.tskip)
        for (int it = blockIdx.x; it < nitems; it += G) {
            const int ti = it / ncbp, cbp = it - ti * ncbp;
            if (p.tskip[ti] != 1) continue;
            const tile tl = p.tl[ti];
            const int bz = tl.b & 1023, by = tl.b >> 10 & 1023, bx = tl.b >> 20, P = bx * by * bz, bxy = bx * by;
            const float ibx = __frcp_rn((float)bx), ibxy = __frcp_rn((float)bxy);
            for (int j = threadIdx.x; j < 2 * P; j += 512) {
                const int cb = 2 * cbp + (j >= P), pt = j >= P ? j - P : j;
                const int pz = fdiv(pt, ibxy), rm = pt - pz * bxy, py = fdiv(rm, ibx);
                const size_t v = (size_t)((tl.z + pz) * H + tl.y + py) * W + tl.x + rm - py * bx;
                if constexpr (E == 4) {
                    for (int k = cb * 32; k < cb * 32 + 32 && k < p.K; k++) head_st(p.y, (size_t)k * V + v, 0.f);
                } else {
                    const int yh = p.yh ? p.yh : nbo, ycb = cb < yh ? cb : cb - yh;
                    uint8_t *yt = (uint8_t *)(cb < yh ? p.y : p.y1), *yq = yt + (size_t)ycb * V * 16, *ys = yt + (size_t)(cb < yh ? yh : nbo - yh) * V * 16 + (size_t)ycb * V;
                    *(uint4 *)(yq + v * 16) = make_uint4(0u, 0u, 0u, 0u);
                    ys[v] = (uint8_t)(mx_exp(0.f) + 127);
                    if constexpr ((E & 8) != 0)
                        for (int k = cb * 32; k < cb * 32 + 32; k++) p.yb[(size_t)k * V + v] = 0;
                }
            }
        }
    auto live = [&](int it) { return it < nitems && !(p.tskip && p.tskip[it / ncbp] == 1); };
    int it0 = blockIdx.x;
    while (it0 < nitems && !live(it0)) it0 += G;
    if (it0 >= nitems) return;

    /* ---- staging of step (it, c) into stage b: issue (cp.async + scale bytes to registers), land (scales, relu) ---- */
    /* a CTA keeps one pair (G a multiple of ncbp) and steps alternate stages: with one or two chunks, a stage's weights
       from its first use are the ones it needs again; staged by the first two steps only. Decided here from the grid itself, so
       any grid launch2 picks is safe (conv_test runs grids with and without it, conv_p.grid) */
    int nst = 0;
    const bool wreuse = nch <= 2 && G % ncbp == 0;
    auto issue = [&](int it, int c, int b) {
        uint8_t *sx = sm + b * STG2;
        const int ti = it / ncbp, cbp = it - ti * ncbp;
        const tile tl = p.tl[ti];
        const int bz = tl.b & 1023, by = tl.b >> 10 & 1023, bx = tl.b >> 20, hx = bx + 2, hy = by + 2, NH = hx * hy * (bz + 2), hxy = hx * hy;
        const float ihx = __frcp_rn((float)hx), ihxy = __frcp_rn((float)hxy);
        if (threadIdx.x < 30) {
            const int tt = threadIdx.x < 27 ? threadIdx.x : 26;
            ((int *)(sx + TOFF2))[threadIdx.x] = ((tt / 9) * hy + tt / 3 % 3) * hx + tt % 3;
        }
        const int xh = p.xh ? p.xh : nch, cc = c < xh ? c : c - xh;
        const uint8_t *xt = c < xh ? p.x : p.x1;
        const uint8_t *xq = xt + (size_t)cc * V * 16, *xs = xt + (size_t)(c < xh ? xh : nch - xh) * V * 16 + (size_t)cc * V;
#pragma unroll
        for (int k = 0; k < NI2; k++) {
            const int li = threadIdx.x + 512 * k, iz = fdiv(li, ihxy), rm = li - iz * hxy, iy = fdiv(rm, ihx), ix = rm - iy * hx;
            const int z = tl.z + iz - 1, y = tl.y + iy - 1, x = tl.x + ix - 1;
            const int o = li >= NH ? -2 : z >= 0 && z < D && y >= 0 && y < H && x >= 0 && x < W ? (z * H + y) * W + x : -1;
            if (o == -2) continue;
            cp_async16(sx + li * 16, o >= 0 ? xq + (size_t)o * 16 : p.x, o >= 0);
            sx[XS + li] = o >= 0 ? __ldg(xs + o) : (uint8_t)127;   /* nothing of the step stays in registers across the compute */
        }
        const uint8_t *ws = p.w + ((size_t)(2 * cbp) * nch + c) * CONV_WSEG;
        if (!wreuse || nst++ < 2)
        for (int i = threadIdx.x; i < 2 * (CONV_WSEG / 16); i += 512) {
            const int h = i >= CONV_WSEG / 16, j = i - h * (CONV_WSEG / 16);
            cp_async16(sx + WOFF + h * CONV_WSEG + j * 16, ws + (size_t)h * nch * CONV_WSEG + j * 16, true);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    /* relu = clear the negative nibbles of every row this thread staged (rows past the halo are never read; zero rows stay zero) */
    auto land = [&](int b) {
        uint8_t *sx = sm + b * STG2;
        if (!p.relu) return;
#pragma unroll
        for (int k = 0; k < NI2; k++) {
            const int li = threadIdx.x + 512 * k;
            if (li < TILE_H) {
                uint4 r = *(uint4 *)(sx + li * 16);
                r.x &= ~((r.x >> 3 & 0x11111111u) * 15u); r.y &= ~((r.y >> 3 & 0x11111111u) * 15u);
                r.z &= ~((r.z >> 3 & 0x11111111u) * 15u); r.w &= ~((r.w >> 3 & 0x11111111u) * 15u);
                *(uint4 *)(sx + li * 16) = r;
            }
        }
    };

    const int mat = lane >> 3, isB = mat & 1;
    int it = it0, c = 0, b = 0;
    issue(it, 0, 0);
    while (true) {
        /* this item's geometry and this warp's part */
        const int ti = it / ncbp, cbp = it - ti * ncbp;
        const tile tl = p.tl[ti];
        const int bz = tl.b & 1023, by = tl.b >> 10 & 1023, bx = tl.b >> 20, hx = bx + 2, hy = by + 2, P = bx * by * bz, bxy = bx * by;
        const float ibx = __frcp_rn((float)bx), ibxy = __frcp_rn((float)bxy);
        const int hsel = warp >> 3, cb = 2 * cbp + hsel, p0 = (warp & 7) * 64;
        unsigned R[4];
#pragma unroll
        for (int r = 0; r < 4; r++) R[r] = 16 * hbase(p0 + r * 16 + (mat >> 1) * 8 + (lane & 7), P, bx, bxy, ibx, ibxy, hx, hy);
        const int s0 = hbase(p0 + t * 16 + g, P, bx, bxy, ibx, ibxy, hx, hy), s1 = hbase(p0 + t * 16 + 8 + g, P, bx, bxy, ibx, ibxy, hx, hy);
        float acc[2][4][2][4];
#pragma unroll
        for (int m = 0; m < 2; m++)
#pragma unroll
            for (int r = 0; r < 4; r++)
#pragma unroll
                for (int q = 0; q < 2; q++)
#pragma unroll
                    for (int k = 0; k < 4; k++) acc[m][r][q][k] = 0.f;
        int nit = it;
        for (c = 0; c < nch; c++) {
            /* the next step: (it, c + 1) or the next live item's chunk 0 */
            int ncs = c + 1;
            if (ncs == nch) {
                ncs = 0;
                nit = it + G;
                while (nit < nitems && !live(nit)) nit += G;
            }
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            land(b);
            __syncthreads();
            if (nit < nitems) issue(nit, ncs, b ^ 1);
            if (p0 < P) {
                const uint8_t *sx = sm + b * STG2, *ss = sx + XS;
                const int *toff = (const int *)(sx + TOFF2);
                const unsigned xa = smem_u32(sx), wa = smem_u32(sx + WOFF + hsel * CONV_WSEG);
                const unsigned short *was = (const unsigned short *)(sx + WOFF + hsel * CONV_WSEG + 14 * 1024);
                const unsigned lm = p.s2wl ? p.s2m[(p.s2bwd ? cb + p.cb0 : c) / p.s2wl] : 0x3fffu;   /* live tap pairs (stride-2 e_la) */
                int oA = toff[0], oB = toff[1];
#pragma unroll
                for (int pp = 0; pp < 14; pp++) {
                    if (!(lm >> pp & 1)) { oA = toff[2 * pp + 2]; oB = toff[2 * pp + 3]; continue; }
                    const unsigned o = 16 * (isB ? oB : oA);
                    /* both A fragments, then the B fragments two rows at a time (16 fragment registers live, not 20) */
                    unsigned a0[4], a1[4], bx[4], by[4];
                    ldsm_x4(a0, wa + pp * 1024 + sw16((mat & 1) * 8 + (lane & 7), mat >> 1));
                    ldsm_x4(a1, wa + pp * 1024 + sw16(16 + (mat & 1) * 8 + (lane & 7), mat >> 1));
                    const unsigned sa0 = was[pp * 32 + g + 8 * (t & 1)], sa1 = was[pp * 32 + 16 + g + 8 * (t & 1)];
                    const unsigned sc = ss[s0 + oA] | ss[s0 + oB] << 8 | ss[s1 + oA] << 16 | ss[s1 + oB] << 24;
                    ldsm_x4(bx, xa + R[0] + o); ldsm_x4(by, xa + R[1] + o);
                    mma_f4<0, 0, 0, 0>(acc[0][0][0], a0, bx, sa0, sc); mma_f4<0, 0, 2, 0>(acc[0][0][1], a0, bx + 2, sa0, sc);
                    mma_f4<0, 0, 0, 0>(acc[1][0][0], a1, bx, sa1, sc); mma_f4<0, 0, 2, 0>(acc[1][0][1], a1, bx + 2, sa1, sc);
                    mma_f4<0, 0, 0, 1>(acc[0][1][0], a0, by, sa0, sc); mma_f4<0, 0, 2, 1>(acc[0][1][1], a0, by + 2, sa0, sc);
                    mma_f4<0, 0, 0, 1>(acc[1][1][0], a1, by, sa1, sc); mma_f4<0, 0, 2, 1>(acc[1][1][1], a1, by + 2, sa1, sc);
                    {
                        ldsm_x4(bx, xa + R[2] + o); ldsm_x4(by, xa + R[3] + o);
                        mma_f4<0, 0, 0, 2>(acc[0][2][0], a0, bx, sa0, sc); mma_f4<0, 0, 2, 2>(acc[0][2][1], a0, bx + 2, sa0, sc);
                        mma_f4<0, 0, 0, 2>(acc[1][2][0], a1, bx, sa1, sc); mma_f4<0, 0, 2, 2>(acc[1][2][1], a1, bx + 2, sa1, sc);
                        mma_f4<0, 0, 0, 3>(acc[0][3][0], a0, by, sa0, sc); mma_f4<0, 0, 2, 3>(acc[0][3][1], a0, by + 2, sa0, sc);
                        mma_f4<0, 0, 0, 3>(acc[1][3][0], a1, by, sa1, sc); mma_f4<0, 0, 2, 3>(acc[1][3][1], a1, by + 2, sa1, sc);
                    }
                    oA = toff[2 * pp + 2]; oB = toff[2 * pp + 3];
                }
            }
            if (c + 1 < nch) b ^= 1;
        }
        __syncthreads();   /* every warp done reading stage b: its first bytes become the epilogue's buffer */

        /* epilogue: per row of 16 points, two passes of 8 through a [8][36] fp32 buffer in stage b's input rows (its weights stay);
           in pass q lane (pv = lane / 4, cq = lane % 4) holds channels 8 cq .. 8 cq + 7 of point 8 q + pv: word cq of the point's
           32-channel MX4 block, the block's scale from lanes 4 pv .. 4 pv + 3. Same values and SR keys as conv_k's epilogue. */
        if (p0 < P) {
            float *tb = (float *)(sm + b * STG2) + warp * 8 * 36;
            const int pv = lane >> 2, cq = lane & 3, c0 = cb * 32 + 8 * cq;
            float bias[8];
#pragma unroll
            for (int k = 0; k < 2; k++) {
                const float4 bb = p.bias ? __ldg((const float4 *)(p.bias + c0) + k) : make_float4(0.f, 0.f, 0.f, 0.f);
                bias[4 * k] = bb.x; bias[4 * k + 1] = bb.y; bias[4 * k + 2] = bb.z; bias[4 * k + 3] = bb.w;
            }
            const int mh = p.mh ? p.mh : nbo, yh = p.yh ? p.yh : nbo, mcb = cb < mh ? cb : cb - mh, ycb = cb < yh ? cb : cb - yh;
            const uint8_t *mk = (cb < mh ? p.mask : p.mask1) + (size_t)mcb * V * 16;
            uint8_t *yt = (uint8_t *)(cb < yh ? p.y : p.y1), *yq = yt + (size_t)ycb * V * 16, *ys = yt + (size_t)(cb < yh ? yh : nbo - yh) * V * 16 + (size_t)ycb * V;
#pragma unroll
            for (int r = 0; r < 4; r++) {
                if (p0 + r * 16 >= P) break;
#pragma unroll
                for (int q = 0; q < 2; q++) {
                    const int pt = p0 + r * 16 + 8 * q + pv, pz = fdiv(pt, ibxy), rm = pt - pz * bxy, py = fdiv(rm, ibx);
                    const int vr = pt < P ? ((tl.z + pz) * H + tl.y + py) * W + tl.x + rm - py * bx : -1;
                    const bool ok = vr >= 0;
                    const size_t row = (size_t)cb * V + (ok ? vr : 0);
                    unsigned rq = 0u, mq = 0u, rs = 0u;
                    if (ok && (E & 9) == 1) { rq = __ldg((const unsigned *)(p.res + row * 16) + cq); rs = __ldg(p.res + (size_t)nbo * V * 16 + row); }
                    if (ok && (E & 2)) mq = __ldg((const unsigned *)(mk + (size_t)vr * 16) + cq);
#pragma unroll
                    for (int m = 0; m < 2; m++)
#pragma unroll
                        for (int k = 0; k < 4; k++) tb[(2 * t + (k & 1)) * 36 + m * 16 + g + 8 * (k >> 1)] = acc[m][r][q][k];
                    __syncwarp();
                    float v[8];
#pragma unroll
                    for (int k = 0; k < 2; k++) {
                        const float4 f = *(const float4 *)(tb + pv * 36 + 8 * cq + 4 * k);
                        v[4 * k] = f.x; v[4 * k + 1] = f.y; v[4 * k + 2] = f.z; v[4 * k + 3] = f.w;
                    }
                    __syncwarp();
                    if constexpr (E == 4) {
                        const size_t hy = (size_t)c0 * V + (ok ? vr : 0);
#pragma unroll
                        for (int j = 0; j < 8; j++) if (ok && c0 + j < p.K) head_st(p.y, hy + (size_t)j * V, bias[j] + v[j]);
                    } else {
                        const float sc = mx_scale(rs);
#pragma unroll
                        for (int j = 0; j < 8; j += 2) {
                            float r0, r1;
                            e2m1_dec2(rq >> (4 * j), r0, r1);
                            r0 = E & 1 ? r0 * sc : 0.f;
                            r1 = E & 1 ? r1 * sc : 0.f;
                            if constexpr ((E & 9) == 9) {   /* the stream's residual: bf16 planes */
                                r0 = ok ? bf16_ld(p.resb, (size_t)(c0 + j) * V + vr) : 0.f;
                                r1 = ok ? bf16_ld(p.resb, (size_t)(c0 + j + 1) * V + vr) : 0.f;
                            }
                            const unsigned n0 = mq >> (4 * j) & 15u, n1 = mq >> (4 * j + 4) & 15u;
                            v[j] = E & 2 ? r0 + (n0 - 1u < 7u ? v[j] : 0.f) : (bias[j] + r0) + v[j];
                            v[j + 1] = E & 2 ? r1 + (n1 - 1u < 7u ? v[j + 1] : 0.f) : (bias[j + 1] + r1) + v[j + 1];
                        }
                        if constexpr ((E & 8) != 0) {
                            if (ok) {
#pragma unroll
                                for (int j = 0; j < 8; j++) p.yb[(size_t)(c0 + j) * V + vr] = bf16_st(v[j]);
                            }
                        }
                        unsigned am = 0;
#pragma unroll
                        for (int j = 0; j < 8; j++) am = amax_u(am, v[j]);
                        am = max(am, __shfl_xor_sync(0xffffffffu, am, 1));
                        am = max(am, __shfl_xor_sync(0xffffffffu, am, 2));
                        const int e = mx_exp(__uint_as_float(am));
                        unsigned w;
                        if (p.seed) {
                            uint32_t hh[4];
                            const size_t kv = p.Vg ? (size_t)(cb + p.cb0) * p.Vg + (size_t)p.z0 * H * W : (size_t)(cb + p.cb0) * V;   /* conv_k's key */
                            sr_hash4(p.seed, (kv + (ok ? vr : 0)) * 4 + cq, hh);
                            w = sr_e2m1_word(v, exp2i(-e), hh);
                        } else w = cvt_e2m1x8(v, exp2i(-e));
                        if (ok) {
                            *(unsigned *)(yq + (size_t)vr * 16 + 4 * cq) = w;
                            if (!cq) ys[vr] = (uint8_t)(e + 127);
                        }
                    }
                }
            }
        }
        if (nit >= nitems) break;
        it = nit;
        b ^= 1;
    }
}

template <bool MC, int E> static void launch(const conv_p *p)
{
    static int attr[64];
    const int dev = gpu_dev_index(64);   /* a per-device table of 64 */
    if (MC && !attr[dev]) {
        GPU_CK(cudaFuncSetAttribute((const void *)conv_k<MC, E>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * BUF + 128));
        attr[dev] = 1;
    }
    conv_k<MC, E><<<dim3((unsigned)p->nt, (unsigned)(p->co / 32)), 256, (MC ? 2 : 1) * BUF + 128>>>(*p);
}
static int sms(void)
{
    static int nsm[64];
    const int dev = gpu_dev_index(64);   /* a per-device table of 64 */
    if (!nsm[dev]) GPU_CK(cudaDeviceGetAttribute(&nsm[dev], cudaDevAttrMultiProcessorCount, dev));
    return nsm[dev];
}
template <int E> static void launch2(const conv_p *p)
{
    static int attr[64];
    const int dev = gpu_dev_index(64);   /* a per-device table of 64 */
    const int nsm = sms();
    if (!attr[dev]) {
        GPU_CK(cudaFuncSetAttribute((const void *)conv2_k<E>, cudaFuncAttributeMaxDynamicSharedMemorySize, CONV2_SM));
        attr[dev] = 1;
    }
    const int ncbp = p->co / 64, nitems = (int)p->nt * ncbp;
    int ng = p->grid > 0 ? p->grid : ncbp <= nsm ? nsm / ncbp * ncbp : nsm;
    if (ng > nitems) ng = nitems;
    conv2_k<E><<<(unsigned)ng, 512, CONV2_SM>>>(*p, nitems);
}
ULTRA_C void conv(const conv_p *pin)
{
    conv_p q = *pin;
    const conv_p *p = &q;
    if (q.s2wl)   /* stride-2 e_la: per phase s (bit a of s: the sub-voxel bit of axis a = z, y, x) the live taps as gpack.cu GPK_S2 */
        for (int s = 0; s < 8; s++) {
            unsigned m = 0;
            for (int t = 0; t < 27; t++) {
                const int ft = q.s2bwd ? 26 - t : t, d[3] = {ft / 9, ft / 3 % 3, ft % 3};
                int ok = 1;
                for (int a = 0; a < 3; a++) ok &= d[a] != 2 && (d[a] || (s >> (2 - a) & 1));
                if (ok) m |= 1u << (t >> 1);
            }
            q.s2m[s] = (unsigned short)m;
        }
    if (q.yb && (q.K || q.mask || q.cb0 || q.Vg)) { fprintf(stderr, "conv: the bf16 stream (yb) is a whole forward conv's\n"); abort(); }
    if (q.resb && !q.yb) { fprintf(stderr, "conv: a bf16 residual (resb) needs the bf16 output (yb)\n"); abort(); }
    /* epilogue: 4 the head; else bit 1 mask, bit 0 residual, bit 3 the bf16 stream (8: e5b, 9: r_kb) */
    const int e = p->K ? 4 : p->yb ? 8 | (p->resb ? 1 : 0) : (p->mask ? 2 : 0) | (p->res ? 1 : 0);
    static void (*const l2[10])(const conv_p *) = {launch2<0>, launch2<1>, launch2<2>, launch2<3>, launch2<4>, nullptr, nullptr, nullptr, launch2<8>, launch2<9>};
    /* conv2_k: whole pairs of output blocks, two or more input chunks, at least one item a SM; else conv_k (with one chunk two CTAs
       a SM overlap one's epilogue with the other's MMAs; on a few tiles its co / 32 CTAs spread wider than conv2_k's items) */
    const int ok2 = p->co % 64 == 0 && p->ci >= 64;
    if (p->kern == 2 && !ok2) { fprintf(stderr, "conv: conv2_k asked for %d -> %d (it takes co a multiple of 64, ci >= 64)\n", p->ci, p->co); exit(2); }
    if (p->kern == 2 || (!p->kern && ok2 && p->nt * (size_t)(p->co / 64) >= (size_t)sms())) {
        l2[e](p);
        return;
    }
    static void (*const l[2][10])(const conv_p *) = {{launch<false, 0>, launch<false, 1>, launch<false, 2>, launch<false, 3>, launch<false, 4>,
                                                      nullptr, nullptr, nullptr, launch<false, 8>, launch<false, 9>},
                                                     {launch<true, 0>, launch<true, 1>, launch<true, 2>, launch<true, 3>, launch<true, 4>,
                                                      nullptr, nullptr, nullptr, launch<true, 8>, launch<true, 9>}};
    l[p->ci > 32][e](p);
}

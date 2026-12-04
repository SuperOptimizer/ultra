/* conv_k: ufsm's conv_fwd_f4v_k (lp_f4v.cu 225-372, MMA core lp_f4fwd.cuh 19-91, epilogue lp_common.cuh 1077-1163 at 23c6f743) with
   the tile made a run-time box of voxels. A block computes one tile (<= 512 points: warp w the points
   64 w .. 64 w + 63, four rows of two 8-point n-tiles) for 32 output channels. Each lane's ldmatrix row is the halo position of its
   own point, so any box shape keeps the MMA feed of the fixed tile; the 27 tap offsets of the box's halo are a table in smem. */
#include "ultra.h"
#include "conv.h"
#include "mx.cuh"
#include "lg16.cuh"
#include <cuda_runtime_api.h>

enum { NI = (TILE_H + 255) / 256, XS = TILE_H * 16, WOFF = TILE_H * 17, BUF = WOFF + CONV_WSEG };

/* a / m for a < 2048, m <= 1152 by one multiply with the RN reciprocal: |error| < 1.5e-4 < 0.5 / m */
__device__ __forceinline__ int fdiv(int a, float inv) { return __float2int_rz(((float)a + 0.5f) * inv); }
/* the halo index of point p of a bx x by box (0 past the box) */
__device__ __forceinline__ int hbase(int p, int P, int bx, int bxy, float ibx, float ibxy, int hx, int hy)
{
    const int pz = fdiv(p, ibxy), r = p - pz * bxy, py = fdiv(r, ibx);
    return p < P ? (pz * hy + py) * hx + r - py * bx : 0;
}

/* MC: more than one 32-channel input chunk. E: epilogue, bit 0 residual, bit 1 mask (backward-data), 4 fp32 head */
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
        int oA = toff[0], oB = toff[1];
#pragma unroll
        for (int pp = 0; pp < 14; pp++) {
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
        if (vv[r] >= 0 && (E & 1)) { rq[r] = __ldg((const uint2 *)(p.res + row * 16) + qd); rs[r] = __ldg(p.res + (size_t)nbo * V * 16 + row); }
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
#pragma unroll
            for (int j = 0; j < 16; j++) {
                const unsigned n = (j < 8 ? mq[r].x : mq[r].y) >> (4 * (j & 7)) & 15u;
                v[j] = E & 2 ? rv[j] + (n - 1u < 7u ? v[j] : 0.f) : (bias[j] + rv[j]) + v[j];
            }
            unsigned am = 0;
#pragma unroll
            for (int j = 0; j < 16; j++) am = amax_u(am, v[j]);
            am = max(am, __shfl_xor_sync(0xffffffffu, am, 1));
            const int e = mx_exp(__uint_as_float(am));
            const size_t row = (size_t)(cb + p.cb0) * V + vv[r];   /* the SR key counts output blocks of the whole conv (cb0: this launch's first) */
            unsigned w[2];
            mx4_enc16(v, exp2i(-e), p.seed, row * 4 + 2 * qd, w);
            if (ok) {
                *(uint2 *)(yq + (size_t)vv[r] * 16 + 8 * qd) = make_uint2(w[0], w[1]);
                if (!qd) ys[vv[r]] = (uint8_t)(e + 127);
            }
        }
    }
}

template <bool MC, int E> static void launch(const conv_p *p)
{
    static int attr[64];
    int dev;
    GPU_CK(cudaGetDevice(&dev));
    if (MC && !attr[dev]) {
        GPU_CK(cudaFuncSetAttribute((const void *)conv_k<MC, E>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * BUF + 128));
        attr[dev] = 1;
    }
    conv_k<MC, E><<<dim3((unsigned)p->nt, (unsigned)(p->co / 32)), 256, (MC ? 2 : 1) * BUF + 128>>>(*p);
}
ULTRA_C void conv(const conv_p *p)
{
    static void (*const l[2][5])(const conv_p *) = {{launch<false, 0>, launch<false, 1>, launch<false, 2>, launch<false, 3>, launch<false, 4>},
                                                     {launch<true, 0>, launch<true, 1>, launch<true, 2>, launch<true, 3>, launch<true, 4>}};
    l[p->ci > 32][p->K ? 4 : (p->mask ? 2 : 0) | (p->res ? 1 : 0)](p);
}

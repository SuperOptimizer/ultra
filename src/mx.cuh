#pragma once
/* Device MX formats and tensor-core pieces, bit for bit with mx.h (lifted from ~/ufsm/src lp_common.cuh 487-614, 714-716, 853-860,
   1605 and lp_f4fwd.cuh 7-13 at 23c6f743). MX4 tensor: q[blk][v][16] nibbles (channel c: nibble c & 1 of byte c >> 1), then s[blk][v]. */
#include <stdint.h>

__device__ __forceinline__ uint32_t sr_hash(uint32_t seed, uint64_t id)
{
    uint32_t h = seed ^ (uint32_t)id * 0x9e3779b1u ^ (uint32_t)(id >> 32) * 0x85ebca77u;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    return h;
}
__device__ __forceinline__ void sr_hash4(uint32_t seed, uint64_t key, uint32_t *hh)
{
    hh[0] = sr_hash(seed, key);
#pragma unroll
    for (int i = 1; i < 4; i++) {
        uint32_t h = (hh[i - 1] ^ (hh[i - 1] >> 15)) * 0x2c1b3c6du;
        h ^= h >> 12; h *= 0x297a2d39u; hh[i] = h ^ (h >> 15);
    }
}
/* NaN-propagating amax over the magnitude bits */
__device__ __forceinline__ unsigned amax_u(unsigned a, float v) { return max(a, __float_as_uint(v) & 0x7fffffffu); }
__device__ __forceinline__ int mx_exp(float amax)
{
    const unsigned u = __float_as_uint(amax * (1.f / 6.f));
    if ((u & 0x7fffffffu) >= 0x7f800000u) return 128;
    const int e = (int)((u >> 23) & 0xff) - 127 + ((u & 0x7fffff) != 0);
    return max(-126, min(126, e));
}
__device__ __forceinline__ float exp2i(int e) { return __uint_as_float((unsigned)(127 + e) << 23); }
__device__ __forceinline__ float mx_scale(unsigned s) { return __uint_as_float(s << 23); }
/* two nibbles (low nibble -> lo) */
__device__ __forceinline__ void e2m1_dec2(unsigned b, float &lo, float &hi)
{
    unsigned h;
    asm("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.rn.f16x2.e2m1x2 %0, t; }" : "=r"(h) : "r"(b & 0xffu));
    asm("{ .reg .f16 a, b; mov.b32 {a, b}, %2; cvt.f32.f16 %0, a; cvt.f32.f16 %1, b; }" : "=f"(lo), "=f"(hi) : "r"(h));
}
/* cvt.rn.satfinite: ties to even, |x| > 5 -> 6, NaN -> +6 */
__device__ __forceinline__ unsigned cvt_e2m1x2(float lo, float hi)
{
    unsigned short r;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u16.u8 %0, t; }" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ unsigned cvt_e2m1x8(const float *v, float m)
{
    return cvt_e2m1x2(v[0] * m, v[1] * m) | cvt_e2m1x2(v[2] * m, v[3] * m) << 8 | cvt_e2m1x2(v[4] * m, v[5] * m) << 16 |
           cvt_e2m1x2(v[6] * m, v[7] * m) << 24;
}
/* exact SR: floor(t(|v|) + u16 / 65536), t piecewise linear through the codes */
__device__ __forceinline__ unsigned sr_e2m1_nib(float v, unsigned u16)
{
    const float a = fabsf(v), tt = fminf(fminf(a + a, a + 2.f), a * 0.5f + 4.f);
    const float u = __uint_as_float(0x3f800000u | u16 << 7) - 1.f;
    return min((unsigned)(tt + u), 7u) | (__float_as_uint(v) >> 28 & 8u);
}
__device__ __forceinline__ unsigned sr_e2m1_word(const float *v, float m, const uint32_t *hh)
{
    unsigned w = 0u;
#pragma unroll
    for (int j = 0; j < 8; j++) w |= sr_e2m1_nib(v[j] * m, (hh[j >> 1] >> (16 * (j & 1))) & 0xffffu) << (4 * j);
    return w;
}
/* 16 values -> 2 words; seed 0: RN, else exact SR with key (row 4 + 2 half + word) */
__device__ __forceinline__ void mx4_enc16(const float *v, float m, uint32_t seed, uint64_t key, unsigned *w)
{
#pragma unroll
    for (int k = 0; k < 2; k++) {
        if (seed) {
            uint32_t hh[4];
            sr_hash4(seed, key + k, hh);
            w[k] = sr_e2m1_word(v + 8 * k, m, hh);
        } else w[k] = cvt_e2m1x8(v + 8 * k, m);
    }
}

__device__ __forceinline__ unsigned smem_u32(const void *p) { return (unsigned)__cvta_generic_to_shared(p); }
/* global -> shared, zero-filled when !ok */
__device__ __forceinline__ void cp_async16(void *s, const void *g, bool ok)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_u32(s)), "l"(g), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void ldsm_x4(unsigned *r, unsigned a)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
/* weight rows of 32 B (two taps x 32 ci), halves swapped every 4 rows: conflict-free ldmatrix */
__device__ __forceinline__ int sw16(int row, int half) { return row * 32 + ((half ^ ((row >> 2) & 1)) << 4); }
/* m16n8k64 e2m1, one ue8m0 per 32 K; A row scales from lanes 4g + TA (+1), B column g's from lane 4g + TB, bytes BA / BB (+1) */
template <int BA, int TA, int BB, int TB>
__device__ __forceinline__ void mma_f4(float *c, const unsigned *a, const unsigned *b, unsigned sa, unsigned sb)
{
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, %13}, %11, {%14, %15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb), "n"(BA), "n"(TA), "n"(BB), "n"(TB));
}

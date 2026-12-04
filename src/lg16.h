#pragma once
/* The head's logits as fp16 planes [K][V] (fp32 cost 76 B/voxel of the training arena at K = 19; fp16 holds the logit range,
   |z| up to ~1e4 untrained and ~20 trained, at a relative 2^-11). The device stores them round-to-nearest-even after a clamp to
   fp16's finite range (lg16.cuh lg_st, the conv head's epilogue); readers widen them to fp32 (lg_ld). These are the host's
   conversions, bit for bit the device's, for the tests and the CPU side of comparisons. Integer arithmetic only (fast math). */
#include <stdint.h>
#include <string.h>

static inline float lg16_to_f32(uint16_t h)
{
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = h >> 10 & 31u, m = h & 0x3ffu;
    uint32_t u;
    if (e == 31) u = s | 0x7f800000u | m << 13;                  /* inf / nan (not produced: the store clamps) */
    else if (e) u = s | (e + 112u) << 23 | m << 13;
    else if (!m) u = s;
    else {                                                       /* subnormal: normalise */
        int k = 0;
        uint32_t mm = m;
        while (!(mm & 0x400u)) mm <<= 1, k++;
        u = s | (uint32_t)(113 - k) << 23 | (mm & 0x3ffu) << 13;
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static inline uint16_t lg16_from_f32(float x)
{
    uint32_t u;
    memcpy(&u, &x, 4);
    const uint32_t s = u >> 16 & 0x8000u;
    uint32_t a = u & 0x7fffffffu;
    if (a > 0x477fe000u) return (uint16_t)(s | 0x7bffu);        /* beyond 65504 (incl. inf, nan): the clamp */
    if (a >= 0x38800000u) {                                      /* normal in fp16: round the 13 dropped bits to nearest even */
        uint32_t r = a - 0x38000000u;                            /* rebias 127 -> 15 */
        r += 0xfffu + (r >> 13 & 1u);
        return (uint16_t)(s | r >> 13);
    }
    if (a < 0x33000000u) return (uint16_t)s;                     /* below half the smallest subnormal: zero */
    const uint32_t e = a >> 23, m = (a & 0x7fffffu) | 0x800000u, shift = 126u - e;   /* subnormal: x = m 2^(e - 150), unit 2^-24 */
    uint32_t v = m >> shift, rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (v & 1u))) v++;   /* 1024 is the smallest normal's bits: still right */
    return (uint16_t)(s | v);
}

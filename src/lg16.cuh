#pragma once
/* device side of lg16.h: the head's fp16 logit planes. lg_st clamps to fp16's finite range, then rounds to nearest even (cvt.rn);
   lg_ld widens exactly */
#include <stdint.h>
__device__ __forceinline__ void lg_st(uint16_t *y, size_t i, float x)
{
    x = fminf(fmaxf(x, -65504.f), 65504.f);
    unsigned short r;
    asm("{ .reg .f16 h; cvt.rn.f16.f32 h, %1; mov.b16 %0, h; }" : "=h"(r) : "f"(x));
    y[i] = r;
}
__device__ __forceinline__ float lg_ld(const uint16_t *y, size_t i)
{
    float f;
    asm("{ .reg .f16 h; mov.b16 h, %1; cvt.f32.f16 %0, h; }" : "=f"(f) : "h"(y[i]));
    return f;
}
/* the conv head's store (conv.cu, every head path): logit plane element idx of the fp16 planes y */
__device__ __forceinline__ void head_st(void *y, size_t idx, float x) { lg_st((uint16_t *)y, idx, x); }

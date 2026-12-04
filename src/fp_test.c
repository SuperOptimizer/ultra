/* fp.h under the flags the host code is built with: the helpers see NaN, infinity and -0 that comparisons no longer do */
#include "ultra.h"
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "fp.h"

static int cmpd(const void *a, const void *b) { return fp_cmp(*(const double *)a, *(const double *)b); }
/* IEEE in a fast file: a compensated sum keeps what a reordered one loses, and x + 2^52 - 2^52 rounds to an integer */
FP_STRICT static double kahan(const double *x, int n)
{
    double s = 0, c = 0;
    for (int i = 0; i < n; i++) {
        const double y = x[i] - c, t = s + y;
        c = (t - s) - y, s = t;
    }
    return s;
}
FP_STRICT static double round52(double x) { return (x + 0x1p52) - 0x1p52; }
FP_STRICT static int nan_by_compare(double x) { return x != x; }
/* third_party/volcomp.h's spelling for its inverse transform (VF_STRICT_FN): the product is rounded before the sum */
__attribute__((optimize("fp-contract=off", "no-fast-math"), noinline)) static double mul_then_add(double a, double b, double c) { return a * b + c; }

int test_fp(void)
{
    /* through volatile: values the optimiser cannot follow, as data read from a file or a device */
    volatile uint32_t nb = 0x7fc00000u, ib = 0x7f800000u, zb = 0x80000000u, sb = 0x7f800001u, db = 1u;
    volatile uint64_t nb8 = 0x7ff8000000000000ull, ib8 = 0xfff0000000000000ull, zb8 = 0x8000000000000000ull;
    const float nan = fp_from32(nb), inf = fp_from32(ib), nz = fp_from32(zb), snan = fp_from32(sb), den = fp_from32(db);
    const double nan8 = fp_from64(nb8), ninf8 = fp_from64(ib8), nz8 = fp_from64(zb8);
    volatile float one = 1.f, zero = 0.f;
    int bad = 0;
#define T(c) do { if (!(c)) { if (bad++ < 20) fprintf(stderr, "  fp: %s is false\n", #c); } } while (0)
    T(fp_isnan(nan) && fp_isnan(snan) && fp_isnan(-nan) && !fp_isnan(inf) && !fp_isnan(one) && !fp_isnan(den) && !fp_isnan(nz));
    T(fp_isnan(nan8) && !fp_isnan(ninf8) && !fp_isnan(nz8) && fp_isnan((double)nan) && fp_isnan((float)nan8));
    T(fp_isinf(inf) && fp_isinf(-inf) && fp_isinf(ninf8) && !fp_isinf(nan) && !fp_isinf(FLT_MAX) && !fp_isinf(nan8));
    T(fp_isfinite(one) && fp_isfinite(den) && fp_isfinite(nz) && fp_isfinite(DBL_MAX) && !fp_isfinite(nan) && !fp_isfinite(inf) && !fp_isfinite(nan8) && !fp_isfinite(ninf8));
    T(fp_isfinite(3) && !fp_isnan(3));                                     /* an integer argument is a double */
    T(isnan(nan) && !isfinite(inf) && isinf(ninf8) && isfinite(one) && isnan(nan8) && !isfinite(nan8));   /* the C library's, which third-party code uses: true under mcc at any options */
    T(fp_isnan(nan + one) && fp_isnan(nan8 * 2) && fp_isinf(inf + one));   /* carried through arithmetic */
    T(fp_isnan(zero / zero) && fp_isinf(one / zero));   /* (not inf - inf or nan * 0: an identity may make those 0, which is why nothing is computed from a non-finite value) */
    T(fp_signbit(nz) && fp_signbit(nz8) && fp_signbit(ninf8) && !fp_signbit(zero) && !fp_signbit(inf) && fp_signbit(-one));
    T(fp_bits32(fp_setsign32(zero, 1)) == 0x80000000u && fp_bits32(fp_setsign32(nz, 0)) == 0 && fp_setsign32(-one, 0) == 1.f && fp_setsign64(2., 1) == -2.);
    T(fp_bits64(fp_setsign64(0., 1)) == 0x8000000000000000ull);
    T(!fp_lt(nan8, 1) && !fp_lt(1, nan8) && !fp_le(nan8, nan8) && fp_lt(1, 2) && !fp_lt(2, 2) && fp_le(2, 2) && fp_lt(ninf8, 0) && fp_le(0, inf));
    T(fp_int(nan8, 0, 9, -1) == -1 && fp_int(ninf8, 0, 9, -1) == -1 && fp_int(inf, 0, 9, -1) == -1 && fp_int(1e30, 0, 9, -1) == -1 && fp_int(7.9, 0, 9, -1) == 7 &&
      fp_int(-0.5, 0, 9, -1) == -1 && fp_int(9, 0, 9, -1) == 9);
    volatile float tiny = 1e-30f;
    T(tiny * tiny == 0.f && fp_bits32(den * one) == 0 && fp_bits32(den) == 1);   /* main() set flush-to-zero: 1e-60 and a denormal operand are 0; its bits are still seen */
    {   /* the scan: every length to 70 (the vector loop and its remainder), a non-finite value at every place */
        float a[70];
        double b[70];
        for (int n = 0; n <= 70; n++) {
            for (int i = 0; i < 70; i++) a[i] = i & 1 ? -FLT_MAX : den, b[i] = i & 1 ? DBL_MAX : -(double)den;
            T(fp_all_finite32(a, n) && fp_all_finite64(b, n) && fp_all_finite(a, n) && fp_all_finite(b, n));
            for (int k = 0; k < n; k++) {
                a[k] = k % 3 ? nan : k % 3 == 1 ? inf : -inf, b[k] = k % 3 ? nan8 : ninf8;
                T(!fp_all_finite32(a, n) && !fp_all_finite64(b, n) && fp_all_finite32(a, k) && fp_all_finite64(b, k));
                a[k] = 1, b[k] = 1;
            }
        }
    }
    /* sorting data with NaN in it: the numbers come out ascending and every NaN after them */
    double v[64];
    uint64_t r = 88172645463325252ull;
    for (int i = 0; i < 64; i++) {
        r ^= r << 13, r ^= r >> 7, r ^= r << 17;
        v[i] = i % 5 == 3 ? nan8 : i % 11 == 7 ? ninf8 : i % 13 == 2 ? -ninf8 : (double)(int64_t)(r >> 40) - 8e6;
    }
    qsort(v, 64, sizeof *v, cmpd);
    int nn = 0;
    for (int i = 0; i < 64; i++) nn += fp_isnan(v[i]);
    T(nn == 13);
    for (int i = 0; i < 64 - nn; i++) T(!fp_isnan(v[i]) && (!i || v[i - 1] <= v[i]));
    for (int i = 64 - nn; i < 64; i++) T(fp_isnan(v[i]));
    T(fp_isinf(v[0]) && fp_signbit(v[0]) && fp_isinf(v[64 - nn - 1]));
    /* FP_STRICT: 1 + 4096 * 2^-53 + ... is 1 unless the small terms are compensated; 2.5 rounds to 2 (ties to even) */
    double x[4097];
    x[0] = 1;
    for (int i = 1; i < 4097; i++) x[i] = 0x1p-53;
    volatile double h = 2.5, t = 3.5;
    const double ks = kahan(x, 4097);
    printf("  fp: strict Kahan sum 1 + 4096 * 2^-53 = 1 + %g * 2^-41 (1), round52(2.5) %g (2), round52(3.5) %g (4), NaN != NaN %d (1)\n", (ks - 1) * 0x1p41, round52(h), round52(t),
           nan_by_compare(nan8));
    volatile double pa = 1 + 0x1p-30, pb = 1 - 0x1p-30, pc = -1;   /* 1 - 2^-60 rounds to 1; a fused multiply-add would give -2^-60 */
    const int strict = ks == 1 + 0x1p-41 && round52(h) == 2 && round52(t) == 4 && nan_by_compare(nan8) && !nan_by_compare(h) && mul_then_add(pa, pb, pc) == 0;
#undef T
    if (bad) { fprintf(stderr, "FAIL fp\n"); return 1; }
    if (!strict) {   /* a compiler that ignores the attribute (an mcc from before strict regions) breaks every FP_STRICT region: a failure, not a skip */
        fprintf(stderr, "FAIL fp: this compiler does not honour __attribute__((optimize(\"no-fast-math\"))): FP_STRICT regions compile as fast math (refresh microc)\n");
        return 1;
    }
    return 0;
}
ULTRA_TEST(fp);

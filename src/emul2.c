/* ultra emul2: stage-2 kill experiment on the U-Net of NETSPEC 2-4. Does a plain mean teacher on an unlabelled, shifted
   synthetic domain beat supervised-only training from 3 labelled windows? CPU reference in fp32 (ref.h), AdamW (opt.h kind 0),
   3-class targets of NETSPEC 4, 32^3 training windows, one run per (arm, seed), paired seeds, run one after another. docs/STAGE2.md */
#include "ref.h"
#include "opt.h"
#include "ultra.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "fp.h"
#include <time.h>
#include <sys/stat.h>

/* N: training and evaluation window (the smallest multiple of 32, for the CPU budget); L: side of the 3 labelled source windows
   (a random N^3 crop per step, so the labelled data is that of 3 64^3 windows); M: unlabelled source (A plus the +-4 shift) */
enum { N = 32, NV = N * N * N, L = 64, LV = L * L * L, M = N + 8, MV = M * M * M, NLAB = 3, NEL = 8, NES = 96, NEN = 8,
       NE = NEL + NES + NEN };
/* student margin, teacher margin (4 at 32^3: a margin of 8 left 12 % of B gated), void level (3^3 mean), void radius */
enum { MS = 4, MT_ = 4, AIR = 70, RV = 1 };
enum { SV = 1, SP = 2, SI = 4, SM = 6, SX = 7 };   /* class sets (bit k = class k): void, papyrus, ink, material, ignored */
enum { CI = 1, CO = 2, CB = 4, CMAT = 8 };         /* truth code: ink, scored (not a patch border in the band), band, material */
enum { VVOID, VMAT, VNEAR };                       /* void map */
enum { CTLA, CTLB, MTCH, NEG, NARM, NC = 12 };
static const char *arms[] = {"ctlA", "ctlB", "mt", "neg"};
static const char *cols[NC] = {"lab_auc_band", "tstar", "lab_prec", "lab_rec", "sh_auc", "sh_auc_band", "sh_ap", "sh_prec",
                               "sh_pos", "pi", "pi_null", "void_ink"};

static uint64_t mix(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static double uni(uint64_t *s, double a, double b) { return a + (b - a) * ((mix(s) >> 11) * 0x1p-53); }
static double gauss(uint64_t *s)
{
    const double r = sqrt(-2 * log(uni(s, 1e-300, 1)));
    return r * cos(2 * M_PI * uni(s, 0, 1));
}
static void blur(float *f, int m)   /* [1 2 1] / 4 along each axis, clamped edges; m <= L */
{
    float t[L];
    for (int ax = 0; ax < 3; ax++) {
        const int st = ax == 0 ? m * m : ax == 1 ? m : 1;
        for (int a = 0; a < m; a++)
            for (int b = 0; b < m; b++) {
                float *p = f + (ax == 0 ? a * m + b : ax == 1 ? a * m * m + b : (a * m + b) * m);
                for (int i = 0; i < m; i++) t[i] = p[i * st];
                for (int i = 0; i < m; i++) p[i * st] = 0.25f * t[i ? i - 1 : 0] + 0.5f * t[i] + 0.25f * t[i < m - 1 ? i + 1 : m - 1];
            }
    }
}
/* dom 0: the old emul generator (labelled domain). dom 1: shifted domain: pitch 9-13 with sheets that can touch, papyrus 116,
   air 25-50, ink on about 1 sheet in 7, +9..16, 2 voxels deep, in smaller patches, noise 5-8. dom 2: dom 1 with zero ink
   contrast (same geometry). code: CI truth ink (front band, inside a patch), CO scored (not a patch border in the band),
   CB the 4-voxel front band, CMAT truth material (papyrus or truth ink) */
static void gen(uint64_t idx, int dom, int m, uint8_t *ct, uint8_t *code)
{
    uint64_t s = idx * 0x2545f4914f6cdd1dull + 7 + (dom ? 0x5bd1e995ull : 0);
    double n[3], t1[3], t2[3];
    for (int i = 0; i < 3; i++) n[i] = gauss(&s);
    double nn = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    for (int i = 0; i < 3; i++) n[i] /= nn;
    const double h[3] = {fabs(n[0]) < 0.9 ? 1 : 0, fabs(n[0]) < 0.9 ? 0 : 1, 0};
    t1[0] = n[1] * h[2] - n[2] * h[1]; t1[1] = n[2] * h[0] - n[0] * h[2]; t1[2] = n[0] * h[1] - n[1] * h[0];
    nn = sqrt(t1[0] * t1[0] + t1[1] * t1[1] + t1[2] * t1[2]);
    for (int i = 0; i < 3; i++) t1[i] /= nn;
    t2[0] = n[1] * t1[2] - n[2] * t1[1]; t2[1] = n[2] * t1[0] - n[0] * t1[2]; t2[2] = n[0] * t1[1] - n[1] * t1[0];
    const double P = dom ? uni(&s, 9, 13) : uni(&s, 13, 20), th = P * (dom ? uni(&s, 0.75, 1.0) : uni(&s, 0.6, 0.85)), off = uni(&s, 0, P);
    const double A1 = uni(&s, 0, 4), A2 = uni(&s, 0, 4), k1 = uni(&s, 0.1, 0.25), k2 = uni(&s, 0.1, 0.25);
    const double p1 = uni(&s, 0, 6.3), p2 = uni(&s, 0, 6.3);
    const double ia = uni(&s, 0.15, 0.35), ib = uni(&s, 0.15, 0.35), ic = uni(&s, 0.1, 0.3), ip = uni(&s, 0, 6.3), iq = uni(&s, 0, 6.3);
    const double ink = (dom == 2 ? 0 : 1) * (dom ? uni(&s, 9, 16) : uni(&s, 12, 24)), sd = dom ? uni(&s, 5, 8) : uni(&s, 4, 8);
    const double air = dom ? uni(&s, 25, 50) : uni(&s, 15, 40), fib = uni(&s, 0.4, 0.9);
    const double pt = dom ? 0.8 : 0.3, dink = dom ? 2.0 : 2.5, base = dom ? 116 : 120;
    float *f = malloc((size_t)m * m * m * sizeof *f);
    for (int z = 0; z < m; z++)
        for (int y = 0; y < m; y++)
            for (int x = 0; x < m; x++) {
                const double p[3] = {z - m / 2.0, y - m / 2.0, x - m / 2.0};
                const double u = p[0] * t1[0] + p[1] * t1[1] + p[2] * t1[2], w = p[0] * t2[0] + p[1] * t2[1] + p[2] * t2[2];
                const double phi = p[0] * n[0] + p[1] * n[1] + p[2] * n[2] + A1 * sin(k1 * u + p1) + A2 * sin(k2 * w + p2) + off;
                const double k = floor(phi / P), dp = phi - k * P;
                const double pat = sin(ia * u + ib * w + ip + k) * sin(ic * u - ia * w + iq - 2 * k);
                uint64_t hk = idx * 0x9e3779b97f4a7c15ull ^ (uint64_t)(int64_t)k * 0xd1b54a32d192ed03ull;
                const int inked = !dom || uni(&hk, 0, 1) < 0.15;
                const int i = (z * m + y) * m + x;
                double v = air;
                if (dp < th) {
                    const int kk = (int)k & 1;
                    v = base + 15 * sin(1.7 * k) + 12 * sin(fib * (kk ? u : w) + 3 * k) * (1 + 0.3 * sin(0.13 * (kk ? w : u)));
                    if (dp < dink && pat > pt && inked) v += ink;
                }
                f[i] = (float)v;
                const int fb = dp >= P - 1 || dp < 3, t = fb && inked && pat > pt + 0.1;
                const int ok = !fb || t || !inked || pat < pt - 0.1;
                code[i] = (uint8_t)(t * CI | ok * CO | fb * CB | (dp < th || t) * CMAT);
            }
    blur(f, m);
    for (int i = 0; i < m * m * m; i++) {
        const double v = f[i] + sd * gauss(&s);
        ct[i] = (uint8_t)(v < 1 ? 1 : v > 255 ? 255 : lrint(v));
    }
    free(f);
}
/* label-free void map (NETSPEC 4's rule, synthetic constants): material where the 3^3 mean of ct is >= AIR; void where no
   material voxel is within RV (Chebyshev); VNEAR otherwise. Edges clamped */
static void box(float *a, float *b, int m, int r, int mx)   /* separable sum (mx 0) or max (mx 1) over (2 r + 1)^3, into a */
{
    for (int ax = 0; ax < 3; ax++) {
        const ptrdiff_t st = ax == 0 ? (ptrdiff_t)m * m : ax == 1 ? m : 1;
        for (int z = 0, i = 0; z < m; z++)
            for (int y = 0; y < m; y++)
                for (int x = 0; x < m; x++, i++) {
                    const int c = ax == 0 ? z : ax == 1 ? y : x;
                    float o = 0;
                    for (int d = -r; d <= r; d++) {
                        const int e = c + d < 0 ? 0 : c + d >= m ? m - 1 : c + d;
                        const float v = a[i + (e - c) * st];
                        o = mx ? fmaxf(o, v) : o + v;
                    }
                    b[i] = o;
                }
        memcpy(a, b, (size_t)m * m * m * 4);
    }
}
static void voidmap(const uint8_t *ct, int m, uint8_t *vm)
{
    const size_t V = (size_t)m * m * m;
    float *a = malloc(V * 4), *b = malloc(V * 4);
    for (size_t i = 0; i < V; i++) a[i] = ct[i];
    box(a, b, m, 1, 0);
    for (size_t i = 0; i < V; i++) { vm[i] = a[i] >= 27 * AIR ? VMAT : VNEAR; a[i] = vm[i] == VMAT; }
    box(a, b, m, RV, 1);
    for (size_t i = 0; i < V; i++) if (a[i] == 0) vm[i] = VVOID;
    free(a); free(b);
}
/* NETSPEC 4 class set of a labelled-domain voxel: band {ink} / {papyrus} (patch borders ignored), void {void}, other material
   {papyrus, ink}, the rest ignored (0) */
static uint8_t lab_set(uint8_t code, uint8_t vm)
{
    if (code & CB) return code & CO ? (code & CI ? SI : SP) : 0;
    return vm == VVOID ? SV : vm == VMAT ? SM : 0;
}
static int kind_of(uint8_t s) { return s == SV ? 0 : s == SP ? 1 : s == SI ? 2 : 3; }
/* the 3 labelled windows (ct, set, weight each): class weights 255 n_rarest / n_kind over the 4 supervised kinds of the 3 windows,
   dithered (unbiased) by a hash of (window, voxel); set 7 where the weight is 0. wk: the 4 class weights */
static void lab_build(uint8_t *lab, double wk[4])
{
    uint8_t *code = malloc(LV), *vm = malloc(LV);
    double cnt[4] = {0};
    for (int k = 0; k < NLAB; k++) {
        uint8_t *c = lab + (size_t)k * 3 * LV, *st = c + LV;
        gen((uint64_t)k, 0, L, c, code);
        voidmap(c, L, vm);
        for (int i = 0; i < LV; i++) if ((st[i] = lab_set(code[i], vm[i]))) cnt[kind_of(st[i])]++;
    }
    double mn = DBL_MAX;
    for (int q = 0; q < 4; q++) mn = fmin(mn, cnt[q]);
    for (int q = 0; q < 4; q++) wk[q] = 255 * mn / cnt[q];
    for (int k = 0; k < NLAB; k++) {
        uint8_t *st = lab + ((size_t)k * 3 + 1) * LV, *w = st + LV;
        for (int i = 0; i < LV; i++) {
            uint64_t h = (uint64_t)k << 32 | (uint64_t)i;
            const double v = st[i] ? floor(wk[kind_of(st[i])] + uni(&h, 0, 1)) : 0;
            w[i] = (uint8_t)(v > 255 ? 255 : v);
            if (!w[i]) st[i] = SX;
        }
    }
    free(code); free(vm);
}

/* view voxel u reads source voxel a(u) + o of a cube of side m: a_i = sh_i + (flip_i ? N - 1 - u[perm_i] : u[perm_i]),
   one of the 48 cube symmetries and an integer shift, so the correspondence is exact */
typedef struct { int perm[3], flip[3], sh[3]; } view;
static view view_k(int k)
{
    static const int pm[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    view v = {0};
    for (int i = 0; i < 3; i++) { v.perm[i] = pm[k % 6][i]; v.flip[i] = k / 6 >> i & 1; }
    return v;
}
static view draw_view(uint64_t *s, int shift)
{
    view v = view_k((int)(mix(s) % 48));
    for (int i = 0; i < 3; i++) v.sh[i] = shift ? (int)(mix(s) % (2 * shift + 1)) - shift : 0;
    return v;
}
static size_t vsrc(const view *v, int z, int y, int x, int o, int m, int a[3])
{
    const int u[3] = {z, y, x};
    for (int i = 0; i < 3; i++) a[i] = v->sh[i] + (v->flip[i] ? N - 1 - u[v->perm[i]] : u[v->perm[i]]);
    return ((size_t)(a[0] + o) * m + a[1] + o) * m + a[2] + o;
}

/* p_ink and its log from logits [3][V] */
static double lpink(const float *z, size_t i)
{
    const double a = z[i], b = z[NV + i], c = z[2 * NV + i], m = fmax(a, fmax(b, c));
    return c - m - log(exp(a - m) + exp(b - m) + exp(c - m));
}

typedef struct { uint8_t *src, *code, *vm, *A, *B, *sB, *wB, *prob; float *f, *h, *lpA, *qA, *ptB, *qB; } bufs;
static void bufs_open(bufs *b)
{
    b->src = malloc(MV); b->code = malloc(MV); b->vm = malloc(MV);
    b->A = malloc(NV); b->B = malloc(NV); b->sB = malloc(NV); b->wB = malloc(NV); b->prob = malloc(3 * NV);
    b->f = malloc(NV * 4); b->h = malloc(NV * 4); b->lpA = malloc(NV * 4); b->qA = malloc(NV * 4); b->ptB = malloc(NV * 4); b->qB = malloc(NV * 4);
}
static void bufs_close(bufs *b)
{
    free(b->src); free(b->code); free(b->vm); free(b->A); free(b->B); free(b->sB); free(b->wB); free(b->prob);
    free(b->f); free(b->h); free(b->lpA); free(b->qA); free(b->ptB); free(b->qB);
}

/* one labelled gradient: a random N^3 crop of window k of the 3, under a random cube symmetry */
static double lab_grad(ref *r, const uint8_t *lab, uint64_t key, uint64_t step, bufs *b)
{
    uint64_t s = key;
    const int k = (int)(mix(&s) % NLAB), n[3] = {N, N, N};
    view v = draw_view(&s, 0);
    for (int i = 0; i < 3; i++) v.sh[i] = (int)(mix(&s) % (L - N + 1));
    const uint8_t *c = lab + (size_t)k * 3 * LV;
    int a[3];
    for (int z = 0, i = 0; z < N; z++)
        for (int y = 0; y < N; y++)
            for (int x = 0; x < N; x++, i++) {
                const size_t j = vsrc(&v, z, y, x, 0, L, a);
                b->B[i] = c[j]; b->sB[i] = c[LV + j]; b->wB[i] = c[2 * LV + j];
            }
    return ref_grad(r, b->B, b->sB, b->wB, n, step);
}

/* one unlabelled window: EMA teacher (ema) on the clean centre crop A; student view B = jitter(source at a(u)): shift +-4, a cube
   symmetry, gain, bias, blur, noise, detail-erase (25 % of 8^3 blocks replaced by their 3^3 box blur plus noise).
   Gate (student voxel at least MS from B's border, teacher voxel at least MT_ from A's): void (label-free map) -> {void};
   material with teacher log p_ink >= tstar: positive; material with p_ink <= 0.1: negative; other material {papyrus, ink}.
   Positives and negatives get the teacher's soft ink-vs-papyrus split q = p_ink / (p_ink + p_pap) as a draw: {ink} with
   probability q, else {papyrus}, one weight for both (the expected gradient is the soft cross-entropy's, minimised at the
   teacher's split). Weights: positives 255, negatives 255 c, void and other material 64 c, c = min(1, 20 (npos + 500) / nrest).
   Writes B, sB, wB, ptB (teacher p_ink in B's frame, NaN off the gate). Returns npos */
static int pseudo(ref *r, float *ema, uint64_t idx, int dom, uint64_t key, double tstar, bufs *b)
{
    const int n[3] = {N, N, N};
    gen(idx, dom, M, b->src, b->code);
    voidmap(b->src, M, b->vm);
    for (int z = 0, i = 0; z < N; z++)
        for (int y = 0; y < N; y++)
            for (int x = 0; x < N; x++, i++) b->A[i] = b->src[((z + 4) * M + y + 4) * M + x + 4];
    float *p = r->p;
    r->p = ema; ref_infer(r, b->A, n, b->prob); r->p = p;
    for (int i = 0; i < NV; i++) {
        b->lpA[i] = (float)lpink(r->logit, i);
        b->qA[i] = (float)(1 / (1 + exp((double)r->logit[NV + i] - r->logit[2 * NV + i])));
    }
    uint64_t s = key;
    const view v = draw_view(&s, 4);
    const double g = uni(&s, 0.9, 1.1), o = uni(&s, -8, 8), sd = uni(&s, 0, 4);
    const int bl = (int)(mix(&s) & 1);
    int a[3];
    for (int z = 0, i = 0; z < N; z++)
        for (int y = 0; y < N; y++)
            for (int x = 0; x < N; x++, i++) b->f[i] = (float)(g * b->src[vsrc(&v, z, y, x, 4, M, a)] + o);
    if (bl) blur(b->f, N);
    memcpy(b->h, b->f, NV * sizeof(float));
    for (int bz = 0; bz < N; bz += 8)
        for (int by = 0; by < N; by += 8)
            for (int bx = 0; bx < N; bx += 8) {
                if (uni(&s, 0, 1) >= 0.25) continue;
                for (int z = bz; z < bz + 8; z++)
                    for (int y = by; y < by + 8; y++)
                        for (int x = bx; x < bx + 8; x++) {
                            double m = 0;
                            for (int dz = -1; dz <= 1; dz++)
                                for (int dy = -1; dy <= 1; dy++)
                                    for (int dx = -1; dx <= 1; dx++) {
                                        const int zz = z + dz < 0 ? 0 : z + dz >= N ? N - 1 : z + dz, yy = y + dy < 0 ? 0 : y + dy >= N ? N - 1 : y + dy;
                                        const int xx = x + dx < 0 ? 0 : x + dx >= N ? N - 1 : x + dx;
                                        m += b->h[(zz * N + yy) * N + xx];
                                    }
                            b->f[(z * N + y) * N + x] = (float)(m / 27 + 6 * gauss(&s));
                        }
            }
    int np = 0, nn = 0;
    for (int z = 0, i = 0; z < N; z++)
        for (int y = 0; y < N; y++)
            for (int x = 0; x < N; x++, i++) {
                const double q = b->f[i] + sd * gauss(&s);
                b->B[i] = (uint8_t)(q < 1 ? 1 : q > 255 ? 255 : lrint(q));
                b->ptB[i] = NAN;
                b->wB[i] = 0;
                const size_t js = vsrc(&v, z, y, x, 4, M, a);
                if (z < MS || z >= N - MS || y < MS || y >= N - MS || x < MS || x >= N - MS) continue;
                if (a[0] < MT_ || a[0] >= N - MT_ || a[1] < MT_ || a[1] >= N - MT_ || a[2] < MT_ || a[2] >= N - MT_) continue;
                const size_t j = ((size_t)a[0] * N + a[1]) * N + a[2];
                const double lp = b->lpA[j];
                const int cls = b->vm[js] == VVOID ? 3 : b->vm[js] == VNEAR ? 0 : lp >= tstar ? 1 : lp <= log(0.1) ? 2 : 4;
                if (!cls) continue;
                b->ptB[i] = (float)exp(lp);
                b->qB[i] = b->qA[j];
                b->wB[i] = (uint8_t)cls;
                if (cls == 1) np++; else nn++;
            }
    const double c = nn ? fmin(1, 20.0 * (np + 500) / nn) : 1;
    for (int i = 0; i < NV; i++) {
        const int cls = b->wB[i];
        b->sB[i] = cls == 0 ? SX : cls == 3 ? SV : cls == 4 ? SM : uni(&s, 0, 1) < b->qB[i] ? SI : SP;
        b->wB[i] = cls == 1 ? 255 : cls == 2 ? (uint8_t)lrint(255 * c) : cls ? (uint8_t)lrint(64 * c) : 0;
        if (!b->wB[i]) b->sB[i] = SX;
    }
    return np;
}
/* gated voxels where the student's p_ink differs from the teacher's by more than 0.1; adds the gated count to *ng */
static double disagree(const float *zs, const bufs *b, double *ng)
{
    double d = 0, g = 0;
    for (int i = 0; i < NV; i++)
        if (b->wB[i]) { g++; d += fabs(exp(lpink(zs, i)) - b->ptB[i]) > 0.1; }
    *ng += g;
    return d;
}

typedef struct { float s; uint8_t y; } sc;
static int by_s(const void *a, const void *b) { return fp_cmp(((const sc *)a)->s, ((const sc *)b)->s); }
static double auc(sc *a, size_t n)   /* Mann-Whitney with tied ranks; leaves a sorted ascending */
{
    qsort(a, n, sizeof *a, by_s);
    double rs = 0, np = 0;
    for (size_t i = 0; i < n;) {
        size_t j = i;
        while (j < n && a[j].s == a[i].s) j++;
        for (size_t k = i; k < j; k++) if (a[k].y) { rs += (i + j + 1) / 2.0; np++; }
        i = j;
    }
    const double nn = n - np;
    return np && nn ? (rs - np * (np + 1) / 2) / (np * nn) : NAN;
}
/* on a sorted array: the lowest threshold with precision >= 0.90 if its recall is >= 0.20, else the threshold at recall 0.20 */
static void thresh(const sc *a, size_t n, double *t, double *prec, double *rec)
{
    double P = 0, tp = 0;
    for (size_t i = 0; i < n; i++) P += a[i].y;
    size_t k90 = n, k20 = n;
    for (size_t i = n; i-- > 0;) {
        tp += a[i].y;
        if (tp >= 0.9 * (n - i)) k90 = i;
        if (k20 == n && tp >= 0.2 * P) k20 = i;
    }
    size_t k = k90;
    double c = 0;
    for (size_t i = k90; i < n; i++) c += a[i].y;
    if (k90 == n || c < 0.2 * P) k = k20;
    tp = 0;
    for (size_t i = k; i < n; i++) tp += a[i].y;
    *t = k < n ? a[k].s : INFINITY;
    *prec = tp / (double)(n - k);
    *rec = tp / P;
}

typedef struct { uint8_t *ct, *code, *vm; } evset;   /* NEL labelled, NES shifted, NEN zero-contrast windows */
/* score = log p_ink. Labelled: band AUC, t*, its precision and recall. Shifted: AUC over scored voxels, over the band, AP over
   material, precision and share of material at t*, ink fraction (p_ink > 0.5) of material. Zero contrast: ink fraction of
   material. Mean p_ink over the void (label-free map) of the labelled windows (the shifted domain has almost none) */
static void evaluate(ref *r, const evset *e, double *o)
{
    const int n[3] = {N, N, N};
    sc *la = malloc(NEL * NV * sizeof *la), *lt = malloc(NEL * NV * sizeof *lt), *lv = malloc(NEL * NV * sizeof *lv), *sa = malloc(NES * NV * sizeof *sa), *sb = malloc(NES * NV * sizeof *sb), *sm = malloc(NES * NV * sizeof *sm);
    uint8_t *prob = malloc(3 * NV);
    size_t nl = 0, nt = 0, nv = 0, na = 0, nb = 0, nm = 0;
    double pi = 0, pin = 0, nnull = 0, vi = 0, nvd = 0;
    for (int k = 0; k < NE; k++) {
        const size_t b = (size_t)k * NV;
        ref_infer(r, e->ct + b, n, prob);
        for (int i = 0; i < NV; i++) {
            const float z = (float)lpink(r->logit, i);
            const int c = e->code[b + i], y = c & CI, ok = c & CO, bd = c & CB, mt = c & CMAT;
            if (k < NEL) {
                if (ok && bd) {
                    la[nl++] = (sc){z, y};
                    if (k & 1) lv[nv++] = (sc){z, y};
                    else lt[nt++] = (sc){z, y};
                }
                if (e->vm[b + i] == VVOID) { nvd++; vi += exp(z); }
            } else if (k < NEL + NES) {
                if (ok) sa[na++] = (sc){z, y};
                if (ok && bd) sb[nb++] = (sc){z, y};
                if (mt) { sm[nm++] = (sc){z, y}; pi += z > log(0.5); }
            } else if (mt) { nnull++; pin += z > log(0.5); }
        }
    }
    /* t* chosen on the even labelled windows, its precision and recall measured on the odd ones (chosen and measured on the same
       windows, lab_prec and lab_rec were not independent of the choice; the kill metric sh_auc_band never was) */
    o[0] = auc(la, nl);
    {
        double pt, rt, Pv = 0, hv = 0, tv = 0;
        auc(lt, nt);
        thresh(lt, nt, &o[1], &pt, &rt);
        for (size_t i = 0; i < nv; i++) {
            Pv += lv[i].y;
            if (lv[i].s >= o[1]) hv++, tv += lv[i].y;
        }
        o[2] = hv ? tv / hv : NAN, o[3] = Pv ? tv / Pv : NAN;
    }
    o[4] = auc(sa, na);
    o[5] = auc(sb, nb);
    auc(sm, nm);
    double tp = 0, ap = 0, P = 0, hit = 0, ht = 0;
    for (size_t i = nm; i-- > 0;) {
        tp += sm[i].y;
        if (sm[i].y) { ap += tp / (nm - i); P++; }
        if (sm[i].s >= o[1]) { hit++; ht += sm[i].y; }
    }
    o[6] = ap / P;
    o[7] = hit ? ht / hit : NAN;
    o[8] = hit / nm;
    o[9] = pi / nm;
    o[10] = pin / nnull;
    o[11] = vi / nvd;
    free(la); free(lt); free(lv); free(sa); free(sb); free(sm); free(prob);
}

typedef struct {
    ref *r;
    float *ema, *g, *acc;
    bufs b;
    const evset *ev;
    const uint8_t *lab;
    const char *dir;
    int every;
} ctx;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static double sched(int s, int S, double lr0)
{
    const int wu = S / 10 > 1 ? S / 10 : 1;
    return s < wu ? lr0 * (s + 1) / wu : 1e-5 + 0.5 * (lr0 - 1e-5) * (1 + cos(M_PI * (s - wu) / (S - wu)));
}
static uint64_t key(int seed, int s, int what) { return ((uint64_t)seed << 40) ^ ((uint64_t)s << 4) ^ (uint64_t)what; }
static opt *opt_new(const ref *r)
{
    opt_seg seg[REF_NCONV + 1];
    return opt_open(0, seg, ref_segs(r, seg), r->np, 0);
}
/* one step of arm a (-1: stage 1, lr 3e-4; else 1e-4; 1e-3 diverged at 64^3): (MT / NEG) teacher, gated targets and a student gradient on the
   unlabelled view, scaled by the ramp min(1, (s + 1) / 0.3 S); then the labelled window; AdamW + EMA on the sum.
   Returns the labelled loss; st: npos, disagreeing, gated, unlabelled windows */
static double step(ctx *c, opt *o, int arm, int seed, int s, int S, double tstar, double *st)
{
    ref *r = c->r;
    const size_t np = r->np;
    const int unl = arm >= MTCH;
    if (unl) {
        const int n[3] = {N, N, N};
        st[0] += pseudo(r, c->ema, (uint64_t)seed * 10000000 + (uint64_t)s, arm == NEG ? 2 : 1, key(seed, s, 1), tstar, &c->b);
        ref_grad(r, c->b.B, c->b.sB, c->b.wB, n, (uint64_t)s);
        const double w = fmin(1, (s + 1) / (0.3 * S));
        for (size_t i = 0; i < np; i++) c->acc[i] = (float)(w * r->g[i]);
        st[1] += disagree(r->logit, &c->b, &st[2]);
        st[3]++;
    }
    const double l = lab_grad(r, c->lab, key(seed, s, arm < 0 ? 0 : 2), (uint64_t)s, &c->b);
    for (size_t i = 0; i < np; i++) c->g[i] = unl ? (float)((double)c->acc[i] + r->g[i]) : (float)r->g[i];
    opt_lr(o, sched(s, S, arm < 0 ? 3e-4 : 1e-4));
    opt_step(o, r->p, c->g, c->ema);
    return l;
}
/* a run of S steps from the current r->p / ema; a row of raw and EMA metrics every c->every steps and at the end;
   fin: the last row; returns the training seconds (evaluation excluded) */
static double run(ctx *c, int arm, int seed, int S, double tstar, double fin[2][NC])
{
    ref *r = c->r;
    char path[4096];
    snprintf(path, sizeof path, "%s/%s-%d.tsv", c->dir, arm < 0 ? "stage1" : arms[arm], seed);
    FILE *f = fopen(path, "w");
    if (!f) { perror(path); exit(1); }
    fprintf(f, "step\ttrain_loss");
    for (int w = 0; w < 2; w++) for (int k = 0; k < NC; k++) fprintf(f, "\t%s%s", w ? "ema_" : "", cols[k]);
    fprintf(f, "\tgate_pos\tgated_frac\tdisagree\tseconds\n");
    opt *o = opt_new(r);
    double tl = 0, nt = 0, st[4] = {0}, sec = 0;
    for (int s = 0; s < S; s++) {
        const double t0 = now();
        tl += step(c, o, arm, seed, s, S, tstar, st);
        sec += now() - t0;
        nt++;
        if ((s + 1) % c->every && s + 1 < S) continue;
        evaluate(r, c->ev, fin[0]);
        float *p = r->p; r->p = c->ema; evaluate(r, c->ev, fin[1]); r->p = p;
        fprintf(f, "%d\t%.5f", s + 1, tl / nt);
        for (int w = 0; w < 2; w++) for (int k = 0; k < NC; k++) fprintf(f, "\t%.5g", fin[w][k]);
        fprintf(f, "\t%.1f\t%.4f\t%.4f\t%.1f\n", st[0] / st[3], st[2] / (st[3] * NV), st[1] / st[2], sec);
        fflush(f);
        tl = nt = 0;
        memset(st, 0, sizeof st);
    }
    opt_close(o);
    fclose(f);
    return sec;
}

static double mean_se(const double *d, int n, double *se)
{
    double m = 0, v = 0;
    for (int i = 0; i < n; i++) m += d[i] / n;
    for (int i = 0; i < n; i++) v += (d[i] - m) * (d[i] - m);
    *se = n > 1 ? sqrt(v / (n - 1) / n) : NAN;
    return m;
}
/* the kill rule at the two-sided 95 % level of Student's t with seeds - 1 degrees of freedom (2 se, the normal value, is 2.2x too
   lenient at 3 seeds: t 4.303); one seed has no standard error: no verdict (it was always KILL) */
static const char *verdict(int seeds, double prec, double d, double se, double *tq)
{
    static const double t975[10] = {NAN, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262};
    *tq = seeds < 2 ? NAN : seeds - 1 < 10 ? t975[seeds - 1] : 1.96 + 2.4 / (seeds - 1);   /* past 9 df: t975 within 1 % */
    if (seeds < 2 || !fp_isfinite(se)) return "NO VERDICT: one seed has no standard error (--seeds 2 or more)";
    return prec < 0.5 || d <= *tq * se ? "KILL: do not build the prototype loss" : "PASS: the kill rule does not fire";
}
static int emul2(int argc, char **argv)
{
    const char *dir = "/vesuvius/ultra/runs/emul2";
    int seeds = 3, steps1 = 1000, steps2 = 500, every = 100, threads = 16;
    for (int i = 1; i < argc; i++) {
        if (i + 1 >= argc) goto usage;
        const char *k = argv[i], *v = argv[++i];
        if (!strcmp(k, "--seeds")) seeds = atoi(v);
        else if (!strcmp(k, "--steps1")) steps1 = atoi(v);
        else if (!strcmp(k, "--steps2")) steps2 = atoi(v);
        else if (!strcmp(k, "--every")) every = atoi(v);
        else if (!strcmp(k, "--threads")) threads = atoi(v);
        else if (!strcmp(k, "--out")) dir = v;
        else goto usage;
    }
    if (seeds < 1 || seeds > 16 || steps1 < 1 || steps2 < 2 || every < 1) goto usage;
    char p[4096];
    snprintf(p, sizeof p, "%s", dir);
    for (char *c = p + 1; *c; c++) if (*c == '/') { *c = 0; mkdir(p, 0755); *c = '/'; }
    mkdir(p, 0755);
    evset ev = {malloc((size_t)NE * NV), malloc((size_t)NE * NV), malloc((size_t)NE * NV)};
    for (int k = 0; k < NE; k++) {
        const size_t o = (size_t)k * NV;
        const int dom = k < NEL ? 0 : k < NEL + NES ? 1 : 2;
        const uint64_t idx = k < NEL ? 1000000 + k : 2000000 + (k < NEL + NES ? k - NEL : k - NEL - NES);
        gen(idx, dom, N, ev.ct + o, ev.code + o);
        voidmap(ev.ct + o, N, ev.vm + o);
    }
    uint8_t *lab = malloc((size_t)NLAB * 3 * LV);
    double wk[4], ink = 0, matf = 0, vd = 0, nk[4] = {0};
    lab_build(lab, wk);
    for (size_t i = (size_t)NEL * NV; i < (size_t)(NEL + NES) * NV; i++) { ink += ev.code[i] & CI; matf += ev.code[i] >> 3 & 1; vd += ev.vm[i] == VVOID; }
    for (int k = 0; k < NLAB; k++) for (int i = 0; i < LV; i++) { const uint8_t s = lab[((size_t)k * 3 + 1) * LV + i]; if (s != SX) nk[kind_of(s)]++; }
    printf("shifted eval: truth ink %.4f %% of voxels, %.4f %% of material; material %.1f %%, void %.4f %%\n"
           "labelled windows: supervised voxels void %.0f papyrus %.0f ink %.0f material %.0f; class weights %.1f %.1f %.1f %.1f\n",
           100 * ink / (NES * (double)NV), 100 * ink / matf, 100 * matf / (NES * (double)NV), 100 * vd / (NES * (double)NV),
           nk[0], nk[1], nk[2], nk[3], wk[0], wk[1], wk[2], wk[3]);
    fflush(stdout);

    snprintf(p, sizeof p, "%s/measure.tsv", dir);
    FILE *fm = fopen(p, "w");
    if (!fm) { perror(p); return 1; }
    fprintf(fm, "seed\ttstar\tlab_prec\tlab_rec\tsh_prec_material\tsh_pos_frac\tsh_auc\tsh_auc_band\tsh_ap\tpi0\tpi_null\tvoid_ink\t"
                "gate_pos\tgated_frac\tdisagree\tnull_gate_pos\tnull_gated_frac\n");
    double (*fin)[NARM][2][NC] = calloc(seeds, sizeof *fin), (*s1)[2][NC] = calloc(seeds, sizeof *s1), sec[NARM][16] = {{0}};
    int steps[NARM] = {steps2, 0, steps2, steps2};
    for (int sd = 1; sd <= seeds; sd++) {
        ctx c = {ref_open(REF_F32, (uint64_t)sd, threads), nullptr, nullptr, nullptr, {0}, &ev, lab, dir, every};
        ref *r = c.r;
        const size_t np = r->np;
        c.ema = malloc(np * 4); c.g = malloc(np * 4); c.acc = malloc(np * 4);
        memcpy(c.ema, r->p, np * 4);
        bufs_open(&c.b);
        const double t1 = run(&c, -1, sd, steps1, 0, s1[sd - 1]);
        /* the teacher of stage 2 starts as the raw stage-1 weights, not the stage-1 EMA: after S1 steps at 0.999 the EMA still
           holds e^(-S1/1000) of the random initialisation (37 % at 1,000 steps), which a long real stage 1 does not; the cosine
           schedule's low final rate already averages the raw weights. t* and the measurements are on that teacher */
        const double tstar = s1[sd - 1][0][1];
        float *p1 = malloc(np * 4);
        memcpy(p1, r->p, np * 4); memcpy(c.ema, p1, np * 4);
        /* measurements before stage 2 (teacher and student both the stage-1 weights, so disagreement is the views' alone):
           8 shifted and 8 zero-contrast windows */
        const int n[3] = {N, N, N};
        double pos = 0, dis = 0, ng = 0, pz = 0, ngz = 0;
        for (int k = 0; k < 8; k++) {
            pos += pseudo(r, c.ema, 3000000 + k, 1, key(sd, k, 3), tstar, &c.b);
            ref_infer(r, c.b.B, n, c.b.prob);
            dis += disagree(r->logit, &c.b, &ng);
            pz += pseudo(r, c.ema, 3000000 + k, 2, key(sd, k, 3), tstar, &c.b);
            for (int i = 0; i < NV; i++) ngz += c.b.wB[i] != 0;
        }
        const double *e = s1[sd - 1][0];
        fprintf(fm, "%d\t%.4f\t%.4f\t%.4f\t%.4f\t%.6f\t%.4f\t%.4f\t%.4f\t%.5f\t%.5f\t%.5f\t%.1f\t%.4f\t%.4f\t%.1f\t%.4f\n", sd, e[1], e[2], e[3],
                e[7], e[8], e[4], e[5], e[6], e[9], e[10], e[11], pos / 8, ng / (8.0 * NV), dis / ng, pz / 8, ngz / (8.0 * NV));
        fflush(fm);
        printf("seed %d stage 1: %d steps, %.0f s; raw lab_auc_band %.4f, t* %.3f, shifted precision over material %.4f, sh_auc_band %.4f\n",
               sd, steps1, t1, e[0], e[1], e[7], e[5]);
        fflush(stdout);
        if (sd == 1) {   /* wall clock: 10 control and 10 mean-teacher steps, interleaved (load drift hits both), after one
                            warm-up pair; control B gets factor x steps */
            double st[4] = {0}, tc = 0, tm = 0;
            opt *o = opt_new(r);
            for (int s = 0; s < 11; s++)
                for (int a = CTLA; a <= MTCH; a += MTCH - CTLA) {
                    const double t0 = now();
                    step(&c, o, a, 1, s, steps2, tstar, st);
                    if (s) *(a == CTLA ? &tc : &tm) += (now() - t0) / 10;
                }
            opt_close(o);
            steps[CTLB] = (int)lrint(steps2 * tm / tc);
            snprintf(p, sizeof p, "%s/clock.tsv", dir);
            FILE *f = fopen(p, "w");
            if (!f) { perror(p); return 1; }
            fprintf(f, "threads\ts_per_step_ctl\ts_per_step_mt\tfactor\tsteps_ctlA\tsteps_ctlB\tsteps_mt\tsteps_neg\n"
                       "%d\t%.3f\t%.3f\t%.3f\t%d\t%d\t%d\t%d\n", r->threads, tc, tm, tm / tc, steps2, steps[CTLB], steps2, steps2);
            fclose(f);
            printf("control %.3f s/step, mean teacher %.3f s/step, factor %.2f: ctlB %d steps\n", tc, tm, tm / tc, steps[CTLB]);
            fflush(stdout);
        }
        for (int a = 0; a < NARM; a++) {
            memcpy(r->p, p1, np * 4); memcpy(c.ema, p1, np * 4);
            sec[a][sd - 1] = run(&c, a, sd, steps[a], tstar, fin[sd - 1][a]);
            printf("%s seed %d: %d steps, %.0f s, %.2f s/step; raw sh_auc_band %.4f, EMA %.4f\n", arms[a], sd, steps[a], sec[a][sd - 1],
                   sec[a][sd - 1] / steps[a], fin[sd - 1][a][0][5], fin[sd - 1][a][1][5]);
            fflush(stdout);
        }
        bufs_close(&c.b);
        free(p1); free(c.ema); free(c.g); free(c.acc);
        ref_close(r);
    }
    fclose(fm);

    /* paired differences of the final row, per seed; raw weights are primary (the EMA lags and the arms differ in length) */
    snprintf(p, sizeof p, "%s/summary.tsv", dir);
    FILE *f = fopen(p, "w");
    if (!f) { perror(p); return 1; }
    fprintf(f, "weights\tpair\tmetric\tmean\tse");
    for (int i = 0; i < seeds; i++) fprintf(f, "\tseed%d", i + 1);
    fprintf(f, "\n");
    static const int pairs[4][2] = {{MTCH, CTLA}, {MTCH, CTLB}, {NEG, CTLA}, {CTLB, CTLA}};
    double kill_d = 0, kill_se = 0, prec = 0;
    for (int w = 0; w < 2; w++)
        for (int q = 0; q < 4; q++)
            for (int k = 0; k < NC; k++) {
                if (k >= 1 && k <= 3) continue;
                double d[16], se;
                for (int i = 0; i < seeds; i++) d[i] = fin[i][pairs[q][0]][w][k] - fin[i][pairs[q][1]][w][k];
                const double m = mean_se(d, seeds, &se);
                fprintf(f, "%s\t%s-%s\t%s\t%.5f\t%.5f", w ? "ema" : "raw", arms[pairs[q][0]], arms[pairs[q][1]], cols[k], m, se);
                for (int i = 0; i < seeds; i++) fprintf(f, "\t%.5f", d[i]);
                fprintf(f, "\n");
                if (!w && q == 1 && k == 5) { kill_d = m; kill_se = se; }
            }
    fclose(f);
    for (int i = 0; i < seeds; i++) prec += s1[i][0][7] / seeds;
    double tq;
    const char *verd = verdict(seeds, prec, kill_d, kill_se, &tq);
    printf("stage-1 precision over all material %.4f; mt - ctlB sh_auc_band %+.4f +- %.4f (t %.3f, %d seeds)\n%s\n", prec, kill_d, kill_se, tq, seeds, verd);
    free(fin); free(s1); free(lab);
    free(ev.ct); free(ev.code); free(ev.vm);
    return 0;
usage:
    fprintf(stderr, "usage: ultra emul2 [--seeds 3] [--steps1 1000] [--steps2 500] [--every 100] [--threads 16] [--out dir]\n");
    return 2;
}
ULTRA_CMD(emul2, emul2, "stage-2 mean-teacher kill experiment on synthetic ink, U-Net in fp32 on the CPU (docs/STAGE2.md)");

/* the 48 views are distinct bijections and the student / teacher correspondence is exact; void map and labelled targets;
   the soft draw is unbiased; AUC and threshold on known arrays */
static int test_emul2(void)
{
    int bad = 0;
    {   /* the verdict: one seed none; 3 seeds a gain of 3 se kills (t 4.303), 5 se passes; low stage-1 precision kills */
        double tq;
        bad |= strncmp(verdict(1, 0.9, 0.1, NAN, &tq), "NO VERDICT", 10) || strncmp(verdict(3, 0.9, 0.03, 0.01, &tq), "KILL", 4) ||
               strncmp(verdict(3, 0.9, 0.05, 0.01, &tq), "PASS", 4) || strncmp(verdict(3, 0.4, 0.05, 0.01, &tq), "KILL", 4) ||
               fabs(tq - 4.303) > 1e-9 || (verdict(40, 0.9, 1, 0.1, &tq), fabs(tq - 2.0225) > 0.01);
        if (bad) printf("  emul2: the kill verdict is wrong\n");
    }
    uint32_t *seen = calloc(NV, 4);
    uint64_t sig[48];
    for (int k = 0; k < 48; k++) {
        view v = view_k(k);
        int a[3];
        uint64_t h = 0;
        for (int z = 0, i = 0; z < N; z++)
            for (int y = 0; y < N; y++)
                for (int x = 0; x < N; x++, i++) {
                    const size_t j = vsrc(&v, z, y, x, 0, N, a);
                    bad |= seen[j] == (uint32_t)k + 1;
                    seen[j] = (uint32_t)k + 1;
                    h = h * 1000003 + j + (size_t)i;
                }
        sig[k] = h;
        for (int q = 0; q < k; q++) bad |= sig[q] == sig[k];
    }
    free(seen);
    const int views_ok = !bad;
    /* exact correspondence through pseudo's gather: source of unique values, shifted view, B[u] == src[a(u) + 4] */
    uint8_t *src = malloc(MV);
    for (int i = 0; i < MV; i++) src[i] = (uint8_t)(i * 2654435761u >> 24);
    uint64_t s = 5;
    int miss = 0;
    for (int t = 0; t < 20; t++) {
        const view v = draw_view(&s, 4);
        int a[3];
        for (int z = 0; z < N; z++)
            for (int y = 0; y < N; y++)
                for (int x = 0; x < N; x++) {
                    const size_t j = vsrc(&v, z, y, x, 4, M, a);
                    miss += src[j] != src[((size_t)(a[0] + 4) * M + a[1] + 4) * M + a[2] + 4] || a[0] < -4 || a[0] > N + 3;
                }
    }
    /* labelled crops (lab_grad's view): every source index inside the L^3 window */
    for (int t = 0; t < 200; t++) {
        view v = draw_view(&s, 0);
        for (int i = 0; i < 3; i++) v.sh[i] = (int)(mix(&s) % (L - N + 1));
        int a[3];
        for (int z = 0; z < N; z += N - 1)
            for (int y = 0; y < N; y += N - 1)
                for (int x = 0; x < N; x += N - 1) {
                    vsrc(&v, z, y, x, 0, L, a);
                    for (int i = 0; i < 3; i++) miss += a[i] < 0 || a[i] >= L;
                }
    }
    free(src);
    bad |= miss != 0;
    /* labelled windows: sets and weights consistent, rarest kind mean weight near 255, dither unbiased */
    uint8_t *lab = malloc((size_t)NLAB * 3 * LV);
    double wk[4], sw[4] = {0}, cn[4] = {0};
    int inc = 0;
    lab_build(lab, wk);
    for (int k = 0; k < NLAB; k++)
        for (int i = 0; i < LV; i++) {
            const uint8_t st = lab[((size_t)k * 3 + 1) * LV + i], w = lab[((size_t)k * 3 + 2) * LV + i];
            inc += (st == SX) != (w == 0) || (st != SX && st != SV && st != SP && st != SI && st != SM);
            if (st == SX) continue;
            sw[kind_of(st)] += w; cn[kind_of(st)]++;
        }
    double worst = 0, mx = 0;
    for (int q = 0; q < 4; q++) { worst = fmax(worst, fabs(sw[q] / cn[q] / wk[q] - 1)); mx = fmax(mx, wk[q]); }
    bad |= inc || worst > 0.02 || fabs(mx - 255) > 1e-9;
    free(lab);
    /* soft draw: q uniform in [0, 1] -> ink share of the draws equals the mean q */
    uint64_t d = 9;
    double qs = 0, hits = 0;
    for (int i = 0; i < 200000; i++) { const double q = uni(&d, 0, 1); qs += q; hits += uni(&d, 0, 1) < q; }
    bad |= fabs(hits - qs) / 200000 > 0.005;
    /* AUC: perfect 1, reversed 0, all tied 0.5; threshold on a perfect ranking: precision 1, recall 1 */
    sc a[8], b2[8], c2[8];
    for (int i = 0; i < 8; i++) { a[i] = (sc){(float)i, i >= 5}; b2[i] = (sc){(float)i, i < 3}; c2[i] = (sc){1, i & 1}; }
    const double au = auc(a, 8), ar = auc(b2, 8), at = auc(c2, 8);
    double t, pr, rc;
    thresh(a, 8, &t, &pr, &rc);
    bad |= au != 1 || ar != 0 || at != 0.5 || t != 5 || pr != 1 || rc != 1;
    printf("  emul2: 48 views distinct bijections: %s; view correspondence misses %d; labelled sets inconsistent %d, worst dither bias %.4f, class weights "
           "%.1f %.1f %.1f %.1f; soft draw bias %.4f; auc %.2f %.2f %.2f, threshold %.0f p %.2f r %.2f\n",
           views_ok ? "yes" : "NO", miss, inc, worst, wk[0], wk[1], wk[2], wk[3], fabs(hits - qs) / 200000, au, ar, at, t, pr, rc);
    return bad;
}
ULTRA_TEST(emul2);

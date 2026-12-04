/* `ultra test gspec`: the cfg key spec_var through the checkpoint to gnet_pcv's masks on every conv, then gpack.cu's spec-variant weight masks (GPK_*) against a host definition in double: the per-row statistics
   and biases of gpack_fwd, every masked weight packed as zero, and gpack_grad against central differences of
   f(P) = sum G . W_eff(P) + sum gb . bias(P) */
#include "ultra.h"
#include "gpack.h"
#include "gpu.h"
#include "conv.h"
#include "mx.h"
#include "fp.h"
#include "ref.h"
#include "net_gpu.h"
#include "cfg.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint64_t rng(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static double unif(uint64_t *s) { return ((rng(s) >> 11) + 0.5) * 0x1p-53; }

/* the definition (gpack.cu's comment) */
static int live(const gpack_cv *c, int k, int t)
{
    if ((c->vm & GPK_C) && t != 13) return 0;
    if ((c->vm & GPK_I16) && (k & 31) >= 16) return 0;
    if (c->vm & GPK_S2) {
        const int s = k / c->wl, d[3] = {t / 9, t / 3 % 3, t % 3}, b[3] = {s >> 2 & 1, s >> 1 & 1, s & 1};
        for (int a = 0; a < 3; a++)
            if (d[a] == 2 || (d[a] == 0 && !b[a])) return 0;
    }
    return 1;
}
static int rdead(const gpack_cv *c, int o) { return o >= c->rows || ((c->vm & GPK_O16) && (o & 31) >= 16); }
static int canon(const gpack_cv *c, int o) { return (c->vm & GPK_TIE) ? o % c->wl : o; }
/* W_eff[o][k][t] and bias[o] in double */
static void hfwd(const gpack_cv *c, const double *P, double *W, double *bias)
{
    const int N = 27 * c->ci;
    int nl = 0;
    for (int j = 0; j < N; j++) nl += live(c, j / 27, j % 27);
    for (int o = 0; o < c->co; o++) {
        double *w = W + (size_t)o * N;
        memset(w, 0, N * sizeof *w);
        bias[o] = 0;
        if (rdead(c, o)) continue;
        const int r = canon(c, o);
        const double *x = P + c->w + (size_t)r * N;
        double mu = 0, v = 0;
        for (int j = 0; j < N; j++) mu += live(c, j / 27, j % 27) ? x[j] : 0;
        mu /= nl;
        for (int j = 0; j < N; j++) v += live(c, j / 27, j % 27) ? (x[j] - mu) * (x[j] - mu) : 0;
        const double is = 1 / sqrt(v / nl), a = P[c->g + r] * c->k * sqrt((double)N / nl);
        for (int j = 0; j < N; j++) w[j] = live(c, j / 27, j % 27) ? a * (x[j] - mu) * is : 0;
        bias[o] = P[c->b + r];
    }
}
static double hf(const gpack_cv *c, const double *P, const float *G, const double *gb, double *W, double *bias)
{
    hfwd(c, P, W, bias);
    const int N = 27 * c->ci;
    double f = 0;
    for (int o = 0; o < c->co; o++) {
        for (int j = 0; j < N; j++) f += (double)G[((size_t)(j % 27) * c->ci + j / 27) * c->co + o] * W[(size_t)o * N + j];
        f += gb[o] * bias[o];
    }
    return f;
}
/* the value of input k, output o, tap t of conv.h's packed forward weights */
static float wval(const uint8_t *w, int ci, int k, int o, int t)
{
    const uint8_t *seg = w + ((size_t)(o / 32) * (ci / 32) + k / 32) * CONV_WSEG;
    const int pp = t / 2, h = t & 1, r = o % 32, i = k % 32;
    const uint8_t *q = seg + pp * 1024 + r * 32 + ((h ^ (r >> 2 & 1)) << 4);
    const int e = seg[14 * 1024 + (pp * 32 + r) * 2 + h];
    float v[32];
    mx4_dec(q, (unsigned)e, v);
    return v[i];
}

static int one(const char *name, int ci, int co, int rows, int vm, int wl, uint64_t seed)
{
    const int N = 27 * ci;
    const size_t nw = (size_t)co * N, np = nw + 2 * (size_t)co;
    gpack_cv c = {ci, co, rows, 0, nw, nw + co, -1, sqrt(2.0) / sqrt((double)N), vm, wl};
    float *P = malloc(np * 4), *G = malloc(nw * 4), *g = malloc(np * 4);
    double *Pd = malloc(np * 8), *gb = malloc(co * 8), *W = malloc(nw * 8), *bias = malloc(co * 8);
    uint64_t s = seed;
    for (size_t i = 0; i < np; i++) P[i] = (float)(2 * unif(&s) - 1);
    for (int o = 0; o < co; o++) P[nw + o] = (float)(0.5 + unif(&s));   /* gains */
    for (size_t i = 0; i < nw; i++) G[i] = (float)(2 * unif(&s) - 1);
    for (int o = 0; o < co; o++) gb[o] = 2 * unif(&s) - 1;
    for (size_t i = 0; i < np; i++) Pd[i] = P[i];
    const size_t mark = gpu_mark();
    float *dP = gpu_alloc(np * 4), *dG = gpu_alloc(nw * 4), *dg = gpu_alloc(np * 4), *db = gpu_alloc(co * 4);
    double *dst = gpu_alloc(3 * (size_t)co * 8), *dgb = gpu_alloc(co * 8);
    uint8_t *dw = gpu_alloc(conv_wbytes(ci, co));
    gpu_up(dP, P, np * 4);
    gpu_up(dG, G, nw * 4);
    gpu_up(dgb, gb, co * 8);
    memset(g, 0, np * 4);   /* gpack_grad leaves gains and biases of rows >= rows alone (a net's P has none) */
    gpu_up(dg, g, np * 4);
    gpack_fwd(&c, dP, dst, dw, nullptr, db);
    gpack_grad(&c, dP, dst, dG, dgb, dg);
    uint8_t *hw = malloc(conv_wbytes(ci, co));
    float *hb = malloc(co * 4);
    gpu_down(hw, dw, conv_wbytes(ci, co));
    gpu_down(hb, db, co * 4);
    gpu_down(g, dg, np * 4);
    gpu_reset(mark);
    hf(&c, Pd, G, gb, W, bias);
    /* packed weights: masked ones exactly zero; live ones within e2m1 rounding of the definition (relative to the row's amax) */
    size_t nz = 0, nlv = 0;
    double we = 0;
    for (int o = 0; o < co; o++) {
        double am = 0;
        for (int j = 0; j < N; j++) am = fmax(am, fabs(W[(size_t)o * N + j]));
        for (int j = 0; j < N; j++) {
            const float v = wval(hw, ci, j / 27, o, j % 27);
            if (rdead(&c, o) || !live(&c, j / 27, j % 27)) nz += v != 0.f;
            else { nlv++; we = fmax(we, fabs(v - W[(size_t)o * N + j]) / am); }
        }
    }
    double be = 0;
    for (int o = 0; o < co; o++) be = fmax(be, fabs(hb[o] - bias[o]));
    /* gradient: central differences of f at 400 random entries of P (weights of every row, tied ones included, gains, biases) */
    double ge = 0, gm = 0;
    for (int it = 0; it < 400; it++) {
        const size_t i = it < 300 ? rng(&s) % nw : nw + rng(&s) % (2 * (size_t)co);
        const double h = 1e-5, x0 = Pd[i];
        Pd[i] = x0 + h;
        const double fp = hf(&c, Pd, G, gb, W, bias);
        Pd[i] = x0 - h;
        const double fm = hf(&c, Pd, G, gb, W, bias);
        Pd[i] = x0;
        const double fd = (fp - fm) / (2 * h);
        ge = fmax(ge, fabs(fd - g[i]));
        gm = fmax(gm, fabs(fd));
    }
    const int bad = nz != 0 || !fp_le(we, 0.26) || !fp_le(be, 1e-6) || !fp_le(ge, 1e-3 * fmax(gm, 1)) || !nlv;
    printf("  %-22s ci %4d co %4d rows %3d vm %2d: %zu masked weights not zero, live %zu max |err|/amax %.3f, bias err %.1e, grad max |d| %.2e (max %.2e)%s\n",
           name, ci, co, rows, vm, nz, nlv, we, be, ge, gm, bad ? "  BAD" : "");
    free(P); free(G); free(g); free(Pd); free(gb); free(W); free(bias); free(hw); free(hb);
    return bad;
}
/* cfg spec_var -> the net -> its checkpoint -> a fresh net's net_load -> gnet_pcv: the masks on each conv as NETSPEC's tables say */
static int via_cfg(int sv)
{
    char t[64];
    snprintf(t, sizeof t, "sample x train\nspec_var %d\n", sv);
    cfg *c = cfg_parse(t);
    if (!c) { printf("  cfg: spec_var %d refused\n", sv); return 1; }
    net *a = net_open(-1, 3), *b = net_open(-1, 3);
    net_set_spec(a, c->spec_var);
    ckpt *k = ckpt_new();
    net_save(a, k);
    net_load(b, k);
    ref *r = ref_open_k(REF_FP4, 1, 1, REF_K);
    r->spec = net_spec(b);
    int bad = net_spec(b) != sv, nm = 0;
    for (int i = 0; i < REF_NCONV; i++) {
        const refcv *v = &r->cv[i];
        const gpack_cv p = gnet_pcv(r, i);
        int want = 0, wl = 0;
        if ((sv & 1) && v->kind == RK_U) want |= GPK_C | GPK_TIE, wl = v->co / 8;
        if ((sv & 2) && v->kind == RK_EA && v->l >= 1) want |= GPK_S2, wl = v->ci / 8;
        if ((sv & 4) && i == REF_HEAD) want |= GPK_C;
        if (sv & 8) {   /* width 16 at level 0: e_0a, e_0b, d_0a, d_0b and u_0 write it; e_0b, e_1a, d_0a, d_0b and the head read it */
            if ((v->lev == 0 && i != REF_HEAD) || (v->kind == RK_U && v->l == 0)) want |= GPK_O16;
            if ((v->lev == 0 && i != 0) || (v->kind == RK_EA && v->l == 1)) want |= GPK_I16;
        }
        bad |= p.vm != want || (want & (GPK_TIE | GPK_S2) && p.wl != wl) || (p.wl && (p.wl % 32 || 8 * p.wl != (want & GPK_S2 ? v->ci : v->co)));
        nm += p.vm != 0;
    }
    printf("  cfg spec_var %2d: through the checkpoint %d, %d convs masked%s\n", sv, net_spec(b), nm, bad ? "  BAD" : "");
    ref_close(r); ckpt_free(k); net_close(a); net_close(b); cfg_free(c);
    return bad;
}
static int test_gspec(void)
{
    int bad0 = 0;
    for (int sv = 0; sv < 16; sv++) bad0 += via_cfg(sv);
    GPU_TEST_DEV(dev);
    gpu_open(dev, (size_t)256 << 20);
    int bad = bad0;
    bad += one("none", 32, 32, 32, 0, 0, 1);
    bad += one("1x1 head", 32, 32, 3, GPK_C, 0, 2);
    bad += one("1x1 + tie (u)", 64, 256, 256, GPK_C | GPK_TIE, 32, 3);
    bad += one("stride 2 (e_1a)", 256, 64, 64, GPK_S2, 32, 4);
    bad += one("w16 out (e_0a)", 32, 32, 32, GPK_O16, 0, 5);
    bad += one("w16 in+out (d_0a)", 64, 32, 32, GPK_O16 | GPK_I16, 0, 6);
    bad += one("w16 + s2 in (e_1a)", 256, 64, 64, GPK_S2 | GPK_I16, 32, 7);
    bad += one("w16 + tie (u_0)", 64, 256, 256, GPK_C | GPK_TIE | GPK_O16, 32, 8);
    bad += one("w16 in, head 1x1", 32, 32, 3, GPK_C | GPK_I16, 0, 9);
    gpu_close();
    return bad;
}
ULTRA_TEST(gspec);

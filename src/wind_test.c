/* wind tests: labels of synthetic concentric shells and an Archimedean spiral (exact answers known), a missing wrap, two gauge groups,
   and the rows-3-4 loss reference (a constant scores 1, the truth 0, the gradient against finite differences). */
#include "ultra.h"
#include "wind.h"
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { double cy, cx; } wt_axis;
static void wt_axis_fn(void *ud, double z, double *cy, double *cx) { (void)z; const wt_axis *a = ud; *cy = a->cy, *cx = a->cx; }

/* a sheet over z in [z0, z1] (rows 1/2 voxel apart) and theta in [th0, th1] (columns at most 1/2 voxel apart at the largest radius),
   radius r(theta) = ra + rb theta / 2 pi, winding q = qa + qb theta / 2 pi */
static long wt_sheet_s(wind_grid *g, const wt_axis *ax, double z0, double z1, double th0, double th1, double ra, double rb, double qa, double qb, int group,
                       int src, int yield)
{
    const double rmax = ra + rb * fmax(fabs(th0), fabs(th1)) / (2 * M_PI) + 1;
    const int h = (int)ceil((z1 - z0) / 0.5) + 1, w = (int)ceil((th1 - th0) * rmax / 0.5) + 1;
    float *zyx = malloc((size_t)w * h * 12), *q = malloc((size_t)w * h * 4);
    for (int r = 0; r < h; r++)
        for (int c = 0; c < w; c++) {
            const double th = th0 + (th1 - th0) * c / (w - 1), rad = ra + rb * th / (2 * M_PI);
            const size_t i = (size_t)r * w + c;
            zyx[3 * i] = (float)(z0 + (z1 - z0) * r / (h - 1)), zyx[3 * i + 1] = (float)(ax->cy + rad * sin(th)), zyx[3 * i + 2] = (float)(ax->cx + rad * cos(th));
            q[i] = (float)(qa + qb * th / (2 * M_PI));
        }
    const long in = wind_grid_add(g, zyx, q, w, h, group, src, yield, nullptr);
    free(zyx), free(q);
    return in;
}
static long wt_sheet(wind_grid *g, const wt_axis *ax, double z0, double z1, double th0, double th1, double ra, double rb, double qa, double qb, int group)
{
    return wt_sheet_s(g, ax, z0, z1, th0, th1, ra, rb, qa, qb, group, group, 0);
}
typedef struct { wind_out o; uint8_t *buf; } wt_out;
static int wt_alloc(wt_out *w, size_t M)
{
    w->buf = malloc(7 * M);
    if (!w->buf) return -1;
    uint8_t *b = w->buf;
    w->o = (wind_out){b, b + M, b + 2 * M, b + 3 * M, b + 4 * M, b + 5 * M, b + 6 * M};
    return 0;
}
static double cdiff(double a, double b, double per)   /* circular difference a - b in (-per/2, per/2] */
{
    double d = fmod(a - b, per);
    if (d > per / 2) d -= per;
    if (d <= -per / 2) d += per;
    return d;
}

/* concentric shells r_k = 20 + 12 k, k = 0..4, q = k; drop: a shell left out (-1 none); split: the first shell of group 1 (0 none) */
static int wt_shells(int drop, int split, int verbose)
{
    const int n[3] = {32, 160, 160}, lo[3] = {8, 0, 0}, m[3] = {16, 160, 160};
    const double P = 12, r0 = 20;
    wt_axis ax = {79.5, 80.25};
    wind_grid *g = wind_grid_new(n);
    for (int k = 0; k <= 4; k++)
        if (k != drop) wt_sheet(g, &ax, -2, 34, 0, 2 * M_PI, r0 + P * k, 0, k, 0, split && k >= split);
    const double qmax[WIND_GROUPS] = {split ? split - 1 : 4, 4};
    wind_params p = {.rmax = 0, .outer_complete = 1, .qmax = qmax, .axis = wt_axis_fn, .axis_ud = &ax};
    const size_t M = (size_t)m[0] * m[1] * m[2];
    wt_out w;
    wind_info inf;
    if (wt_alloc(&w, M) || wind_fields(g, &p, lo, m, &w.o, &inf)) { printf("wind shells: out of memory\n"); return 1; }
    int bad = 0;
    double et = 0, etm = 0, ew = 0, ewm = 0;
    size_t nt = 0, want = 0, got = 0, envbad = 0, envin = 0, envout = 0, envout_want = 0, sbad = 0, unk_gap = 0, gap_n = 0;
    for (int z = 0; z < m[0]; z++)
        for (int y = 0; y < m[1]; y++)
            for (int x = 0; x < m[2]; x++) {
                const size_t o = ((size_t)z * m[1] + y) * m[2] + x;
                const double r = hypot(y - ax.cy, x - ax.cx), u = (r - r0) / P;   /* the exact continuous winding */
                const int k = (int)floor(u);
                const double t = u - k;
                const int near_sheet = fabs(r - (r0 + P * lround(u))) < 1.5;
                if (u > 0.1 && u < 3.9 && !near_sheet) {   /* strictly between two labelled shells */
                    const int gap_dropped = drop >= 0 && (k == drop || k + 1 == drop), gap_split = split && k + 1 == split;
                    if (gap_dropped || gap_split) {
                        gap_n++;
                        unk_gap += !(w.o.known[o] & (WK_PHASE | WK_MOD4));
                        if (w.o.env[o] != 1) envbad++;
                        continue;
                    }
                    want++;
                    if (!(w.o.known[o] & WK_PHASE)) continue;
                    got++;
                    const double tl = w.o.phase[o] / (double)WIND_PERIOD, Wl = w.o.mod4[o] / 63.0;
                    const double e1 = fabs(cdiff(tl, t, 1)), e2 = fabs(cdiff(Wl, u, 4));
                    et += e1, ew += e2, nt++;
                    if (e1 > etm) etm = e1;
                    if (e2 > ewm) ewm = e2;
                    const double s = exp2(w.o.dens[o] / 32.0);
                    sbad += fabs(s - P) > 1.5;
                }
                if (u < -0.2) { envin++; envbad += w.o.env[o] != 1; }   /* the core: inside */
                if (u > 4.6) { envout_want++; envout += w.o.env[o] == 0; envbad += w.o.env[o] == 1; }   /* beyond the last shell by > P/2 */
            }
    const double cov = want ? (double)got / want : 0;
    if (verbose || 1)
        printf("wind shells (drop %d, split %d): between-shell voxels %zu, labelled %.4f; phase error mean %.4f max %.4f turn; W error mean %.4f max %.4f; "
               "spacing off > 1.5 voxel %zu; core %zu, outside %zu of %zu -> 0, envelope wrong %zu; gap voxels %zu, unlabelled %zu; "
               "s_med %.2f; not bracketed: same %zu skipped %zu odd %zu group %zu edge %zu far %zu offedge %zu\n",
               drop, split, want, cov, nt ? et / nt : 0, etm, nt ? ew / nt : 0, ewm, sbad, envin, envout, envout_want, envbad, gap_n, unk_gap,
               inf.s_med[0], inf.same_wrap, inf.skipped_wrap, inf.odd_step, inf.other_group, inf.edge, inf.far, inf.off_edge);
    bad |= cov < 0.99 || !nt || et / nt > 0.01 || etm > 0.08 || ew / nt > 0.01 || ewm > 0.08 || sbad > want / 100 || envbad > 0;
    bad |= envout < envout_want * 99 / 100;
    if (drop >= 0) bad |= unk_gap != gap_n || inf.skipped_wrap == 0;
    if (split) bad |= unk_gap != gap_n || inf.other_group == 0;
    free(w.buf), wind_grid_free(g);
    return bad;
}

/* an Archimedean spiral r = 20 + 12 theta / 2 pi over 5 turns, q = theta / 2 pi (grows outward) */
static int wt_spiral(void)
{
    const int n[3] = {24, 176, 176}, lo[3] = {8, 0, 0}, m[3] = {8, 176, 176};
    const double P = 12, r0 = 20;
    wt_axis ax = {87.5, 88.0};
    wind_grid *g = wind_grid_new(n);
    wt_sheet(g, &ax, -2, 26, 0, 2 * M_PI * 5, r0, P, 0, 1, 0);
    wind_params p = {.rmax = 0, .outer_complete = 1, .qmax = nullptr, .axis = wt_axis_fn, .axis_ud = &ax};
    const size_t M = (size_t)m[0] * m[1] * m[2];
    wt_out w;
    wind_info inf;
    if (wt_alloc(&w, M) || wind_fields(g, &p, lo, m, &w.o, &inf)) { printf("wind spiral: out of memory\n"); return 1; }
    double et = 0, etm = 0, ew = 0, ewm = 0;
    size_t nt = 0, want = 0, got = 0, sbad = 0;
    for (int z = 0; z < m[0]; z++)
        for (int y = 0; y < m[1]; y++)
            for (int x = 0; x < m[2]; x++) {
                const size_t o = ((size_t)z * m[1] + y) * m[2] + x;
                double ph = atan2(y - ax.cy, x - ax.cx);
                if (ph < 0) ph += 2 * M_PI;
                const double r = hypot(y - ax.cy, x - ax.cx), u = (r - r0) / P, t = u - ph / (2 * M_PI) - floor(u - ph / (2 * M_PI));
                /* between two crossings of the spiral, both inside it (q of the inner crossing >= 0.2, of the outer <= 4.8), off the sheets */
                const double qin = u - t;
                if (qin < 0.2 || qin + 1 > 4.8 || t * P < 1.5 || (1 - t) * P < 1.5) continue;
                want++;
                if (!(w.o.known[o] & WK_PHASE)) continue;
                got++;
                const double tl = w.o.phase[o] / (double)WIND_PERIOD, Wl = w.o.mod4[o] / 63.0;
                const double e1 = fabs(cdiff(tl, t, 1)), e2 = fabs(cdiff(Wl, u, 4));
                et += e1, ew += e2, nt++;
                if (e1 > etm) etm = e1;
                if (e2 > ewm) ewm = e2;
                sbad += fabs(exp2(w.o.dens[o] / 32.0) - P) > 1.5;
            }
    const double cov = want ? (double)got / want : 0, sense = inf.sense_n ? (double)inf.sense_out / inf.sense_n : 0;
    printf("wind spiral: between-crossing voxels %zu, labelled %.4f; phase error mean %.4f max %.4f turn; W error mean %.4f max %.4f; spacing off > 1.5 "
           "voxel %zu; q sense outward %.4f of %zu; not bracketed: same %zu skipped %zu odd %zu edge %zu far %zu offedge %zu\n",
           want, cov, nt ? et / nt : 0, etm, nt ? ew / nt : 0, ewm, sbad, sense, inf.sense_n, inf.same_wrap, inf.skipped_wrap, inf.odd_step, inf.edge, inf.far,
           inf.off_edge);
    const int bad = cov < 0.99 || !nt || et / nt > 0.01 || etm > 0.08 || ew / nt > 0.01 || ewm > 0.08 || sbad > want / 100 || sense < 0.99;
    free(w.buf), wind_grid_free(g);
    return bad;
}

/* the loss: constant output at its best = 1, the truth = 0, the gradient against central differences */
static int wt_loss(void)
{
    enum { N = 4000 };
    float *zc = malloc(N * 4), *zs = malloc(N * 4), *gc = malloc(N * 4), *gs = malloc(N * 4);
    uint8_t *m4 = malloc(N), *cp = malloc(N);
    uint64_t r = 12345;
    for (int i = 0; i < N; i++) {
        r = r * 6364136223846793005ull + 1442695040888963407ull;
        m4[i] = (uint8_t)((i * 7) % WIND_PERIOD);   /* each component spans many turns */
        cp[i] = (uint8_t)(i % 3 == 2 ? 255 : i % 3);
        if ((r >> 40) % 17 == 0) m4[i] = WIND_UNK;
    }
    /* the truth with a different gauge per component */
    const double gauge[2] = {0.7, -2.1};
    for (int i = 0; i < N; i++) {
        const double th = 2 * M_PI * m4[i] / WIND_PERIOD + (cp[i] < 2 ? gauge[cp[i]] : 0);
        zc[i] = (float)cos(th), zs[i] = (float)sin(th);
    }
    double den;
    const double lt = wind_mod4_loss(zc, zs, m4, cp, nullptr, N, nullptr, nullptr, &den);
    /* the best constant per component: rho g */
    double U[2][3] = {{0}};
    for (int i = 0; i < N; i++)
        if (m4[i] < WIND_PERIOD && cp[i] < 2) {
            const double th = 2 * M_PI * m4[i] / WIND_PERIOD;
            U[cp[i]][0] += cos(th), U[cp[i]][1] += sin(th), U[cp[i]][2] += 1;
        }
    for (int i = 0; i < N; i++)
        if (cp[i] < 2) zc[i] = (float)(U[cp[i]][0] / U[cp[i]][2]), zs[i] = (float)(U[cp[i]][1] / U[cp[i]][2]);
    const double lc = wind_mod4_loss(zc, zs, m4, cp, nullptr, N, nullptr, nullptr, nullptr);
    for (int i = 0; i < N; i++) zc[i] *= 3.f, zs[i] = -zs[i] + 0.3f;
    const double lc2 = wind_mod4_loss(zc, zs, m4, cp, nullptr, N, nullptr, nullptr, nullptr);
    /* random predictions: the gradient */
    for (int i = 0; i < N; i++) {
        r = r * 6364136223846793005ull + 1442695040888963407ull;
        zc[i] = (float)(((r >> 33) & 0xffff) / 32768.0 - 1), zs[i] = (float)(((r >> 17) & 0xffff) / 32768.0 - 1);
    }
    wind_mod4_loss(zc, zs, m4, cp, nullptr, N, gc, gs, nullptr);
    double emax = 0, gmax = 0;
    for (int i = 0; i < N; i += 37) {
        for (int ch = 0; ch < 2; ch++) {
            float *z = ch ? zs : zc;
            const float z0 = z[i], h = 1e-2f;
            z[i] = z0 + h;
            const double lp = wind_mod4_loss(zc, zs, m4, cp, nullptr, N, nullptr, nullptr, nullptr);
            z[i] = z0 - h;
            const double lm = wind_mod4_loss(zc, zs, m4, cp, nullptr, N, nullptr, nullptr, nullptr);
            z[i] = z0;
            const double num = (lp - lm) / (2 * h), an = ch ? gs[i] : gc[i];
            if (fabs(num - an) > emax) emax = fabs(num - an);
            if (fabs(an) > gmax) gmax = fabs(an);
        }
    }
    printf("wind loss: truth (own gauges) %.3g, best constant %.6f, another constant %.4f, denominator %.1f; gradient max |analytic - numeric| %.3g of max %.3g\n",
           lt, lc, lc2, den, emax, gmax);
    const int bad = fabs(lt) > 1e-5 || fabs(lc - 1) > 1e-4 || lc2 < 1 || emax > 0.02 * gmax;
    free(zc), free(zs), free(gc), free(gs), free(m4), free(cp);
    return bad;
}

/* row 6: shells as papyrus sheets of thickness T = 6 centred on the labelled surfaces (CT a ramp across each face, iso 125): the depth
   from the recto (inner) face t = (r - (r_k - T/2)) / T; void and CT 0 voxels get no label. And a second generation that yields to the
   reference: a copy of shell 2 numbered one wrap off is dropped wherever it lands on the reference, the labels unchanged */
static int wt_side(void)
{
    const int n[3] = {32, 160, 160}, lo[3] = {8, 0, 0}, m[3] = {16, 160, 160};
    const double P = 12, r0 = 20, T = 6;
    wt_axis ax = {79.5, 80.25};
    wind_grid *g = wind_grid_new(n);
    for (int k = 0; k <= 4; k++) wt_sheet(g, &ax, -2, 34, 0, 2 * M_PI, r0 + P * k, 0, k, 0, 0);
    /* the second generation: shell 2 again, one wrap off, yielding */
    {
        const int h = 73, w = (int)ceil(2 * M_PI * 45 / 0.5) + 1;
        float *zyx = malloc((size_t)w * h * 12), *q = malloc((size_t)w * h * 4);
        for (int r = 0; r < h; r++)
            for (int c = 0; c < w; c++) {
                const double th = 2 * M_PI * c / (w - 1);
                const size_t i = (size_t)r * w + c;
                zyx[3 * i] = (float)(-2 + 0.5 * r), zyx[3 * i + 1] = (float)(ax.cy + (r0 + 2 * P) * sin(th)), zyx[3 * i + 2] = (float)(ax.cx + (r0 + 2 * P) * cos(th));
                q[i] = 3.f;
            }
        long dropped = 0;
        const long in = wind_grid_add(g, zyx, q, w, h, 0, 9, 1, &dropped);
        printf("wind side: the yielding copy of shell 2 one wrap off: %ld samples in the grid, %ld dropped\n", in, dropped);
        free(zyx), free(q);
        if (dropped < in * 9 / 10) { wind_grid_free(g); return 1; }
    }
    const size_t NV = (size_t)n[0] * n[1] * n[2], M = (size_t)m[0] * m[1] * m[2];
    uint8_t *ct = malloc(NV);
    for (int z = 0; z < n[0]; z++)
        for (int y = 0; y < n[1]; y++)
            for (int x = 0; x < n[2]; x++) {
                const double r = hypot(y - ax.cy, x - ax.cx), u = (r - r0) / P;
                const long k = lround(u);
                const double e = k >= 0 && k <= 4 ? T / 2 - fabs(r - (r0 + P * k)) : -10;   /* > 0 inside a sheet */
                ct[((size_t)z * n[1] + y) * n[2] + x] = (uint8_t)lrint(125 + 60 * fmax(-1, fmin(1, e)));
            }
    for (int y = 0; y < n[1]; y++)
        for (int x = 0; x < 20; x++) ct[((size_t)16 * n[1] + y) * n[2] + x] = 0;   /* a patch of no data */
    wind_params p = {.rmax = 0, .outer_complete = 0, .qmax = nullptr, .axis = wt_axis_fn, .axis_ud = &ax};
    wt_out w;
    wind_info inf;
    if (wt_alloc(&w, M) || wind_fields(g, &p, lo, m, &w.o, &inf)) { printf("wind side: out of memory\n"); return 1; }
    double reach[WIND_GROUPS];
    for (int k = 0; k < WIND_GROUPS; k++) reach[k] = inf.s_med[k] / 2;
    const size_t nl = wind_side_depth(g, ct, lo, m, 125, reach, 1, wt_axis_fn, &ax, w.o.side);
    double e = 0, em = 0;
    size_t ne = 0, want = 0, bad0 = 0, badvoid = 0, phbad = 0;
    for (int z = 0; z < m[0]; z++)
        for (int y = 0; y < m[1]; y++)
            for (int x = 0; x < m[2]; x++) {
                const size_t o = ((size_t)z * m[1] + y) * m[2] + x, v = ((size_t)(z + lo[0]) * n[1] + y) * n[2] + x;
                const double r = hypot(y - ax.cy, x - ax.cx), u = (r - r0) / P;
                const long k = lround(u);
                if (!ct[v]) { bad0 += w.o.side[o] != WIND_UNK; continue; }
                if (ct[v] < 125) { badvoid += w.o.side[o] != WIND_UNK; continue; }
                const double t = (r - (r0 + P * k - T / 2)) / T;
                if (t < 0.1 || t > 0.9) continue;   /* the ramp's own voxels at the faces */
                want++;
                if (w.o.side[o] == WIND_UNK) continue;
                const double d = fabs(w.o.side[o] / 254.0 - t);
                e += d, ne++;
                if (d > em) em = d;
                /* the phase unchanged by the dropped copy: phase 0 on shell 2 */
                if (k == 2 && fabs(r - (r0 + 2 * P)) < 0.3 && !(w.o.known[o] & WK_PHASE)) phbad++;
            }
    printf("wind side: %zu labelled; papyrus voxels away from the faces %zu, labelled %zu, depth error mean %.4f max %.4f; labelled at CT 0 %zu, in void %zu; "
           "shell 2 unlabelled %zu\n", nl, want, ne, ne ? e / ne : 0, em, bad0, badvoid, phbad);
    const int bad = ne < want * 99 / 100 || e / ne > 0.03 || em > 0.15 || bad0 || badvoid || phbad;
    free(ct), free(w.buf), wind_grid_free(g);
    return bad;
}

/* the skipped-layer test: shells 24 apart as papyrus 6 thick, and an unlabelled CT layer 6 thick midway between shells 1 and 2 (the
   labels skip it): the gap 1-2 loses its winding labels, the gaps 0-1 and 2-3 keep theirs */
typedef struct { const uint8_t *ct; const int *n; } wt_skipud;
static int wt_skip_fn(void *ud, const double a[3], const double b[3])
{
    const wt_skipud *u = ud;
    return wind_ct_layer(u->ct, u->n, a, b, 125, 8);
}
static int wt_skip(void)
{
    const int n[3] = {24, 216, 216}, lo[3] = {4, 0, 0}, m[3] = {16, 216, 216};
    const double P = 24, r0 = 20, T = 6;
    wt_axis ax = {107.5, 108.25};
    wind_grid *g = wind_grid_new(n);
    for (int k = 0; k <= 3; k++) wt_sheet(g, &ax, -2, 26, 0, 2 * M_PI, r0 + P * k, 0, k, 0, 0);
    const size_t NV = (size_t)n[0] * n[1] * n[2], M = (size_t)m[0] * m[1] * m[2];
    uint8_t *ct = malloc(NV);
    for (int z = 0; z < n[0]; z++)
        for (int y = 0; y < n[1]; y++)
            for (int x = 0; x < n[2]; x++) {
                const double r = hypot(y - ax.cy, x - ax.cx);
                double e = -10;
                for (int k = 0; k <= 3; k++) e = fmax(e, T / 2 - fabs(r - (r0 + P * k)));
                e = fmax(e, T / 2 - fabs(r - (r0 + 1.5 * P)));   /* the unlabelled layer */
                ct[((size_t)z * n[1] + y) * n[2] + x] = (uint8_t)lrint(125 + 60 * fmax(-1, fmin(1, e)));
            }
    wt_skipud su = {ct, n};
    wind_params p = {.rmax = 0, .outer_complete = 0, .qmax = nullptr, .axis = wt_axis_fn, .axis_ud = &ax, .skip = wt_skip_fn, .skip_ud = &su};
    wt_out w;
    wind_info inf;
    if (wt_alloc(&w, M) || wind_fields(g, &p, lo, m, &w.o, &inf)) { printf("wind skip: out of memory\n"); return 1; }
    size_t nk[3] = {0}, nb[3] = {0};
    for (int z = 0; z < m[0]; z++)
        for (int y = 0; y < m[1]; y++)
            for (int x = 0; x < m[2]; x++) {
                const double r = hypot(y - ax.cy, x - ax.cx), u = (r - r0) / P;
                if (u < 0.1 || u > 2.9 || fabs(u - lround(u)) < 0.1) continue;   /* inside the gaps, off the sheets */
                const int k = (int)floor(u);
                const size_t o = ((size_t)z * m[1] + y) * m[2] + x;
                nb[k]++, nk[k] += (w.o.known[o] & WK_PHASE) != 0;
            }
    printf("wind skip: phase-known share in gap 0-1 %.4f, gap 1-2 (an unlabelled CT layer) %.4f, gap 2-3 %.4f; skip_ct %zu voxels\n", (double)nk[0] / nb[0],
           (double)nk[1] / nb[1], (double)nk[2] / nb[2], inf.skip_ct);
    const int bad = nk[0] < nb[0] * 99 / 100 || nk[2] < nb[2] * 99 / 100 || nk[1] > nb[1] / 100 || !inf.skip_ct;
    free(ct), free(w.buf), wind_grid_free(g);
    return bad;
}

/* sheets on no papyrus (wind_params air) and the yielding sources' q sense against the reference sheets (wind_params mix).
   Air: shells at r 20, 40, 68, 100 (q 0..3, source k); shell 3 marked on no papyrus: the gap 2-3 and shell 3's sheet voxels lose their
   winding labels, the gaps 0-1 and 1-2 keep theirs, and shell 2's spacing is its inner gap (28) instead of its outer one (32).
   Mix: reference shells at r 20, 44, 68, 92 (q 0..3); a yielding sheet (source 10) at r 48 with q 3 (two turns over the shell 4 voxels
   inward of it: its pair with shell 2 is reversed) and one (source 11) at r 74 with q 2.1 (its pair with shell 3 the right way) */
static int wt_air(void)
{
    const int n[3] = {24, 216, 216}, lo[3] = {4, 0, 0}, m[3] = {16, 216, 216};
    const size_t M = (size_t)m[0] * m[1] * m[2];
    wt_axis ax = {107.5, 108.25};
    const double R[4] = {20, 40, 68, 100};
    wind_grid *g = wind_grid_new(n);
    for (int k = 0; k <= 3; k++) wt_sheet_s(g, &ax, -2, 26, 0, 2 * M_PI, R[k], 0, k, 0, 0, k, 0);   /* group 0, source k */
    uint8_t air[255] = {0};
    air[3] = 1;
    wind_params p = {.rmax = 0, .outer_complete = 0, .qmax = nullptr, .axis = wt_axis_fn, .axis_ud = &ax, .air = air};
    wt_out w;
    wind_info inf;
    if (wt_alloc(&w, M) || wind_fields(g, &p, lo, m, &w.o, &inf)) { printf("wind air: out of memory\n"); return 1; }
    size_t nk[3] = {0}, nb[3] = {0}, s3 = 0, s3k = 0, s2 = 0, s2ok = 0;
    for (int z = 0; z < m[0]; z++)
        for (int y = 0; y < m[1]; y++)
            for (int x = 0; x < m[2]; x++) {
                const double r = hypot(y - ax.cy, x - ax.cx);
                const size_t o = ((size_t)z * m[1] + y) * m[2] + x;
                if (w.o.known[o] & WK_SHEET) {
                    if (fabs(r - R[3]) < 1) s3++, s3k += (w.o.known[o] & (WK_PHASE | WK_MOD4 | WK_DENS)) != 0;
                    if (fabs(r - R[2]) < 0.5 && (w.o.known[o] & WK_DENS)) s2++, s2ok += abs((int)w.o.dens[o] - (int)lrint(32 * log2(28.0))) <= 2;
                    continue;
                }
                int k = -1;
                for (int j = 0; j < 3; j++) if (r > R[j] + 2 && r < R[j + 1] - 2) k = j;
                if (k < 0) continue;
                nb[k]++, nk[k] += (w.o.known[o] & WK_PHASE) != 0;
            }
    printf("wind air: phase-known share in gap 0-1 %.4f, 1-2 %.4f, 2-3 (outer sheet on no papyrus) %.4f; air %zu pair voxels, %zu sheet voxels; "
           "shell 3 sheet voxels with winding labels %zu of %zu; shell 2 spacing its inner gap in %zu of %zu\n", (double)nk[0] / nb[0], (double)nk[1] / nb[1],
           (double)nk[2] / nb[2], inf.air, inf.air_sheet, s3k, s3, s2ok, s2);
    int bad = nk[0] < nb[0] * 99 / 100 || nk[1] < nb[1] * 99 / 100 || nk[2] > nb[2] / 100 || !inf.air || !inf.air_sheet || s3k || !s3 || !s2 ||
              s2ok < s2 * 99 / 100;
    free(w.buf), wind_grid_free(g);
    /* mix */
    const double R2[4] = {20, 44, 68, 92};
    g = wind_grid_new(n);
    for (int k = 0; k <= 3; k++) wt_sheet_s(g, &ax, -2, 26, 0, 2 * M_PI, R2[k], 0, k, 0, 0, k, 0);
    wt_sheet_s(g, &ax, -2, 26, 0, 2 * M_PI, 48, 0, 3, 0, 0, 10, 1);
    wt_sheet_s(g, &ax, -2, 26, 0, 2 * M_PI, 74, 0, 2.1, 0, 0, 11, 1);
    _Atomic size_t mix[2 * 255];
    for (int k = 0; k < 2 * 255; k++) atomic_init(&mix[k], 0);
    wind_params p2 = {.rmax = 0, .outer_complete = 0, .qmax = nullptr, .axis = wt_axis_fn, .axis_ud = &ax, .mix = mix};
    if (wt_alloc(&w, M) || wind_fields(g, &p2, lo, m, &w.o, &inf)) { printf("wind air: out of memory\n"); return 1; }
    const size_t n10 = atomic_load(&mix[10]), o10 = atomic_load(&mix[255 + 10]), n11 = atomic_load(&mix[11]), o11 = atomic_load(&mix[255 + 11]);
    size_t nref = 0;
    for (int k = 0; k < 10; k++) nref += atomic_load(&mix[k]);
    printf("wind air: yielding sheet two turns over: %zu of %zu pairs with the reference sheets the right way; yielding sheet in gauge: %zu of %zu; "
           "pairs counted on reference sources %zu\n", o10, n10, o11, n11, nref);
    bad |= n10 < 100 || o10 > n10 / 100 || n11 < 100 || o11 < n11 * 99 / 100 || nref;
    free(w.buf), wind_grid_free(g);
    return bad;
}

static int test_wind(void)
{
    int bad = 0;
    bad |= wt_shells(-1, 0, 1);
    bad |= wt_shells(2, 0, 1);
    bad |= wt_shells(-1, 2, 1);
    bad |= wt_spiral();
    bad |= wt_side();
    bad |= wt_skip();
    bad |= wt_air();
    bad |= wt_loss();
    return bad;
}
ULTRA_TEST(wind);

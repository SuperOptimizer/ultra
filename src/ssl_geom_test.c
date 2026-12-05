/* Tests of the geometric targets (ssl_geom.h). CPU reference: sgeoplane (planar sheets of known normal, pitch and faces, two blurs and
   two noise levels), sgeocyl (concentric cylinders: radial normals), sgeosym (all 48 cube symmetries: n n^T turns, scalars move with the
   voxels), sgeoloss (the loss against a float64 numerical gradient; predicting the mean scores 1 per term; masked and visible weight).
   Device: gsgeo (targets and loss against the reference), gsgeobench (224^3 and 256^3: time and bytes). */
#include "ssl_geom_k.h"
#include "ultra.h"
#include "fp.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(c, ...) do { if (!(c)) { printf("  FAIL: " __VA_ARGS__); printf("\n"); bad++; } } while (0)
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint64_t rs = 88172645463325252ull;
static double ur(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (double)(rs >> 11) * 0x1p-53; }
static double gn(void) { double u = ur(), v = ur(); return sqrt(-2 * log(u + 1e-300)) * cos(6.283185307179586 * v); }
static double Phi(double x) { return 0.5 * erfc(-x / 1.4142135623730951); }

/* planar sheets: s = (x - o) . n mod P; material where s < t P. Value = air + (pap - air) * blurred indicator (exact for a Gaussian PSF of
   sigma b along n), plus white noise. Truth: n, P, signed distance to the nearest face (+ inside) */
typedef struct { double n[3], o[3], P, t, b, noise, air, pap; } plane;
static double plane_val(const plane *p, const double x[3], double *sd)
{
    double s = 0;
    for (int a = 0; a < 3; a++) s += (x[a] - p->o[a]) * p->n[a];
    double u = fmod(s, p->P);
    if (u < 0) u += p->P;
    const double T = p->t * p->P;
    if (sd) *sd = u < T ? fmin(u, T - u) : -fmin(u - T, p->P - u);
    double ind = 0;
    for (int k = -3; k <= 3; k++) {
        const double a = k * p->P, b = a + T;
        ind += p->b > 0 ? Phi((u - a) / p->b) - Phi((u - b) / p->b) : (u >= a && u < b);
    }
    return p->air + (p->pap - p->air) * ind;
}
static void plane_fill(const plane *p, int N, uint8_t *v, float *sd)
{
    for (int z = 0; z < N; z++)
        for (int y = 0; y < N; y++)
            for (int x = 0; x < N; x++) {
                const double c[3] = {z, y, x};
                double d;
                double val = plane_val(p, c, &d) + p->noise * gn();
                val = val < 1 ? 1 : val > 255 ? 255 : val;
                const size_t i = ((size_t)z * N + y) * N + x;
                v[i] = (uint8_t)lrint(val);
                if (sd) sd[i] = (float)d;
            }
}
static void plane_fill3(const plane *p, const int n[3], uint8_t *v)   /* plane_fill on a window of sides n (z, y, x) */
{
    for (int z = 0; z < n[0]; z++)
        for (int y = 0; y < n[1]; y++)
            for (int x = 0; x < n[2]; x++) {
                const double c[3] = {z, y, x};
                double d, val = plane_val(p, c, &d) + p->noise * gn();
                v[((size_t)z * n[1] + y) * n[2] + x] = (uint8_t)lrint(val < 1 ? 1 : val > 255 ? 255 : val);
            }
}
static void unit(double *n) { double l = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]); for (int a = 0; a < 3; a++) n[a] /= l; }
/* 3x3 n n^T (traceless part + I/3) from the 5 components */
static void nn_mat(const float *c, size_t V, size_t v, double M[3][3])
{
    const double R2 = 1.4142135623730951, R6 = 2.449489742783178;
    const double c0 = c[0 * V + v], c1 = c[1 * V + v], c2 = c[2 * V + v], c3 = c[3 * V + v], c4 = c[4 * V + v];
    const double zz = 2 * c1 / R6, yy = -c1 / R6 - c0 / R2, xx = -c1 / R6 + c0 / R2;
    M[0][0] = zz + 1. / 3, M[1][1] = yy + 1. / 3, M[2][2] = xx + 1. / 3;
    M[0][1] = M[1][0] = c2 / R2, M[0][2] = M[2][0] = c3 / R2, M[1][2] = M[2][1] = c4 / R2;
}
/* angle (degrees) between the target's axis at v and n */
static double nn_angle(const float *tgt, size_t V, size_t v, const double n[3])
{
    double M[3][3], q = 0;
    nn_mat(tgt, V, v, M);
    for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) q += n[a] * M[a][b] * n[b];   /* = cos^2 for a rank-one M */
    q = q > 1 ? 1 : q < 0 ? 0 : q;
    return acos(sqrt(q)) * 57.29577951308232;
}
static int dcmp(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double median(double *x, size_t n) { if (!n) return NAN; qsort(x, n, 8, dcmp); return x[n / 2]; }

typedef struct { double ang, pitch_err, sdf_err, w_sheet, w_air, P; } plane_res;
static int plane_run(const plane *p, int N, double look_blur, double sigma_c, plane_res *r)
{
    const size_t V = (size_t)N * N * N;
    uint8_t *v = malloc(V);
    float *sd = malloc(V * 4), *tgt = malloc(8 * V * 4), *wt = malloc(4 * V * 4);
    double *a = malloc(V * 8), *b = malloc(V * 8), *c = malloc(V * 8);
    plane_fill(p, N, v, sd);
    const sgeo_look lk = {look_blur, sigma_c, p->air, p->pap};
    sgeo_info info;
    if (sgeo_targets(v, (const int[3]){N, N, N}, &lk, -1, tgt, wt, &info)) return -1;
    size_t na = 0, nb = 0, nc = 0;
    double wmax = 0, ws = 0, pe = 0, pw = 0;
    for (size_t i = 0; i < V; i++) wmax = fmax(wmax, wt[i]);
    for (size_t i = 0; i < V; i++) {
        if (wt[i] > 0.5 * wmax) a[na++] = nn_angle(tgt, V, i, p->n);
        ws += wt[i];
        if (wt[3 * V + i] > 0) pe += wt[3 * V + i] * fabs(exp2(tgt[7 * V + i]) - p->P) / p->P, pw += wt[3 * V + i];
        if (wt[V + i] > 0.5 && fabs(sd[i]) < 0.4 * p->P && fabs(sd[i]) > 0) b[nb++] = fabs(tgt[5 * V + i] * info.pitch - sd[i]);
    }
    r->ang = median(a, na), r->pitch_err = pw > 0 ? pe / pw : NAN, r->sdf_err = median(b, nb), r->w_sheet = ws / V, r->P = info.pitch;
    (void)c, (void)nc;
    free(v), free(sd), free(tgt), free(wt), free(a), free(b), free(c);
    return 0;
}

int test_sgeoplane(void)
{
    int bad = 0;
    enum { N = 96 };
    const double Ps[3] = {10, 14, 20};
    for (int k = 0; k < 3; k++) {
        plane p = {{gn(), gn(), gn()}, {ur() * 10, ur() * 10, ur() * 10}, Ps[k], 0.6 + 0.25 * ur(), 1.0, 5.0, 40, 130};
        unit(p.n);
        plane_res r[3];
        const double t0 = now();
        plane_run(&p, N, 1.0, 1.3, &r[0]);
        const double t1 = now();
        p.b = 1.3, p.noise = 8;
        plane_run(&p, N, 1.3, 1.3, &r[1]);
        p.b = 0.8, p.noise = 4;
        plane_run(&p, N, 0.8, 1.3, &r[2]);
        printf("  pitch %.0f, thickness %.2f: window pitch %.2f / %.2f / %.2f (blur 1.0 noise 5 / 1.3 8 / 0.8 4); median angle %.2f / %.2f / %.2f deg; "
               "pitch error %.2f / %.2f / %.2f %%; sdf median error %.3f / %.3f / %.3f voxels; mean sheet weight %.3f; %.1f s\n",
               p.P, p.t, r[0].P, r[1].P, r[2].P, r[0].ang, r[1].ang, r[2].ang, 100 * r[0].pitch_err, 100 * r[1].pitch_err, 100 * r[2].pitch_err,
               r[0].sdf_err, r[1].sdf_err, r[2].sdf_err, r[0].w_sheet, t1 - t0);
        for (int j = 0; j < 3; j++) {
            CHECK(fp_lt(r[j].ang, 2), "median angle %.2f deg", r[j].ang);
            CHECK(fp_lt(r[j].pitch_err, 0.03), "pitch error %.3f", r[j].pitch_err);
            /* the 50 % crossing is exact only where the profile reaches both levels: checked where sheet and gap are 4 voxels or more */
            if (fmin(p.t, 1 - p.t) * p.P >= 4) CHECK(fp_lt(r[j].sdf_err, 0.3), "sdf error %.3f voxels", r[j].sdf_err);
            CHECK(fp_lt(fabs(r[j].P - p.P), 0.03 * p.P), "window pitch %.2f against %.0f", r[j].P, p.P);
        }
        CHECK(fp_lt(fabs(r[1].P - r[2].P), 0.03 * p.P), "window pitch moves with the look: %.2f / %.2f", r[1].P, r[2].P);
    }
    /* air only: noise, no sheet: every weight about 0 */
    {
        const size_t V = (size_t)N * N * N;
        uint8_t *v = malloc(V);
        float *tgt = malloc(8 * V * 4), *wt = malloc(4 * V * 4);
        for (size_t i = 0; i < V; i++) v[i] = (uint8_t)lrint(fmax(1, 40 + 5 * gn()));
        sgeo_info info;
        sgeo_targets(v, (const int[3]){N, N, N}, &(sgeo_look){1.0, 1.3, 40, 130}, -1, tgt, wt, &info);
        double w[4] = {0};
        for (int t = 0; t < 4; t++) for (size_t i = 0; i < V; i++) w[t] += wt[t * V + i] / V;
        printf("  air with noise 5: mean weights normal %.4f, sdf %.4f, pitch %.4f; window pitch %.2f\n", w[0], w[1], w[3], info.pitch);
        CHECK(fp_lt(w[0], 0.05) && fp_lt(w[1], 0.15) && fp_lt(w[3], 0.05), "air is scored");
        free(v), free(tgt), free(wt);
    }
    return bad;
}
ULTRA_TEST(sgeoplane);

/* refusals instead of exits, and no-pitch windows reported (rev2-views 1, 2, 4, 8): K = 32 is refused while the geometry rows are not wired;
   a side off the cell grid or above the device's 512 returns -2 (it exit(2)ed); a window without sheets returns 1 (P = 0: every weight 0);
   the reference smooths a sigma_c whose taps passed the old fixed 512 (rho0 = 3 sigma_c = 66 -> 529 taps) without overflow */
int test_sgeorefuse(void)
{
    int bad = 0;
    CHECK(!sgeo_unwired(24) && !sgeo_unwired(19) && sgeo_unwired(32), "K = 32 not refused, or K < 32 refused");
    enum { N = 32 };
    const size_t V = (size_t)N * N * N;
    uint8_t *v = malloc(V);
    float *tgt = malloc(8 * V * 4), *wt = malloc(4 * V * 4);
    memset(v, 0, V);   /* no data: no pitch (P = 0) */
    const sgeo_look lk = {1.0, 1.3, 40, 130};
    sgeo_info info = {.pitch = -1};
    CHECK(sgeo_targets(v, (const int[3]){N, N, 36}, &lk, -1, tgt, wt, &info) == -2, "side 36 accepted");
    CHECK(sgeo_targets(v, (const int[3]){N, N, 520}, &lk, 0, tgt, wt, &info) == -2, "device side 520 accepted");
    CHECK(sgeo_targets(v, (const int[3]){N, N, N}, &(sgeo_look){1.0, 80, 40, 130}, 0, tgt, wt, &info) == -2, "device sigma_c 80 accepted");
    CHECK(sgeo_max_side(-1) == 0 && sgeo_max_side(0) == 512, "max sides");
    const int rc = sgeo_targets(v, (const int[3]){N, N, N}, &lk, -1, tgt, wt, &info);
    CHECK(rc == 1 && info.pitch == 0, "no data: rc %d pitch %.2f (want 1, 0)", rc, info.pitch);
    const double P0 = info.pitch;
    memset(v, 40, V);
    const int rc2 = sgeo_targets(v, (const int[3]){N, N, N}, &(sgeo_look){1.0, 22, 40, 130}, -1, tgt, wt, &info);
    CHECK(rc2 == 0 || rc2 == 1, "sigma_c 22 on the reference: rc %d", rc2);
    printf("  sgeorefuse: K 32 refused, sides 36 / 520 and device sigma_c 80 refused (-2), empty window rc %d pitch %.1f, reference at sigma_c 22 rc %d\n", rc, P0, rc2);
    free(v), free(tgt), free(wt);
    return bad;
}
ULTRA_TEST(sgeorefuse);

int test_sgeocyl(void)
{
    int bad = 0;
    enum { N = 96 };
    const size_t V = (size_t)N * N * N;
    const double cy = -60, cx = 40, P = 14, T = 0.7 * P;
    uint8_t *v = malloc(V);
    float *tgt = malloc(8 * V * 4), *wt = malloc(4 * V * 4);
    double *a = malloc(V * 8);
    for (int z = 0; z < N; z++)
        for (int y = 0; y < N; y++)
            for (int x = 0; x < N; x++) {
                const double r = hypot(y - cy, x - cx);
                double ind = 0;
                for (int k = (int)(r / P) - 3; k <= (int)(r / P) + 3; k++) ind += Phi((r - k * P) / 1.0) - Phi((r - k * P - T) / 1.0);
                v[((size_t)z * N + y) * N + x] = (uint8_t)lrint(fmin(255, fmax(1, 40 + 90 * ind + 5 * gn())));
            }
    sgeo_info info;
    sgeo_targets(v, (const int[3]){N, N, N}, &(sgeo_look){1.0, 1.3, 40, 130}, -1, tgt, wt, &info);
    double wmax = 0;
    size_t na = 0;
    for (size_t i = 0; i < V; i++) wmax = fmax(wmax, wt[i]);
    for (int z = 0; z < N; z++)
        for (int y = 0; y < N; y++)
            for (int x = 0; x < N; x++) {
                const size_t i = ((size_t)z * N + y) * N + x;
                if (!(wt[i] > 0.5 * wmax)) continue;
                double n[3] = {0, y - cy, x - cx};
                unit(n);
                a[na++] = nn_angle(tgt, V, i, n);
            }
    const double m = median(a, na);
    printf("  cylinders about (y %.0f, x %.0f), pitch %.0f (radii %.0f-%.0f): median angle %.2f deg over %zu voxels, window pitch %.2f\n",
           cy, cx, P, hypot(cy, cx - N), hypot(N - cy, N - cx), m, na, info.pitch);
    CHECK(fp_lt(m, 3), "median angle %.2f", m);
    CHECK(fp_lt(fabs(info.pitch - P), 0.05 * P), "window pitch %.2f", info.pitch);
    free(v), free(tgt), free(wt), free(a);
    return bad;
}
ULTRA_TEST(sgeocyl);

/* output voxel (z, y, x) of symmetry (perm, flip) reads input axis perm[a], reversed if bit a */
static const int PERM[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
static size_t src_index(int N, int pm, int fl, int z, int y, int x)
{
    const int o[3] = {z, y, x};
    int s[3];
    for (int a = 0; a < 3; a++) s[PERM[pm][a]] = fl >> a & 1 ? N - 1 - o[a] : o[a];
    return ((size_t)s[0] * N + s[1]) * N + s[2];
}
int test_sgeosym(void)
{
    int bad = 0;
    enum { N = 64 };
    const size_t V = (size_t)N * N * N;
    plane p = {{0.3, -0.5, 0.8}, {1.3, 2.1, 0.7}, 11, 0.7, 1.0, 5.0, 40, 130};
    unit(p.n);
    uint8_t *v0 = malloc(V), *v = malloc(V);
    plane_fill(&p, N, v0, nullptr);
    if (!getenv("SGEO_NOHOLE")) for (size_t i = 0; i < V / 50; i++) v0[(size_t)(ur() * V)] = 0;   /* a few unknown voxels */
    float *t0 = malloc(8 * V * 4), *w0 = malloc(4 * V * 4), *t1 = malloc(8 * V * 4), *w1 = malloc(4 * V * 4);
    const sgeo_look lk = {1.0, 1.3, 40, 130};
    sgeo_targets(v0, (const int[3]){N, N, N}, &lk, -1, t0, w0, nullptr);
    double worst[4] = {0}, nsd = 0, nall = 0;
    for (int pm = 0; pm < 6; pm++)
        for (int fl = 0; fl < 8; fl++) {
            for (int z = 0; z < N; z++)
                for (int y = 0; y < N; y++)
                    for (int x = 0; x < N; x++) v[((size_t)z * N + y) * N + x] = v0[src_index(N, pm, fl, z, y, x)];
            sgeo_targets(v, (const int[3]){N, N, N}, &lk, -1, t1, w1, nullptr);
            double e[4] = {0}, cnt = 0;
            for (int z = 0; z < N; z++)
                for (int y = 0; y < N; y++)
                    for (int x = 0; x < N; x++) {
                        const size_t i = ((size_t)z * N + y) * N + x, j = src_index(N, pm, fl, z, y, x);
                        double A[3][3], B[3][3];
                        nn_mat(t0, V, j, A), nn_mat(t1, V, i, B);
                        /* B should be R A R^T: B[a][b] = s_a s_b A[perm a][perm b] */
                        double d = 0;
                        for (int a = 0; a < 3; a++)
                            for (int b = 0; b < 3; b++) {
                                const double sg = ((fl >> a & 1) ? -1 : 1) * ((fl >> b & 1) ? -1 : 1);
                                d = fmax(d, fabs(B[a][b] - sg * A[PERM[pm][a]][PERM[pm][b]]) * fmin(w0[j], w1[i]));
                            }
                        e[0] = fmax(e[0], d);
                        const double es = fabs(t1[5 * V + i] - t0[5 * V + j]) * fmin(w0[V + j], w1[V + i]);
                        if (es > e[1] && es > 1e-2 && getenv("SGEO_DEBUG"))
                            printf("  sym %d %d at %d %d %d (source %zu): sdf/P %.4f against %.4f, weights %.3f %.3f, ref %d\n", pm, fl, z, y, x, j, t1[5 * V + i], t0[5 * V + j], w1[V + i], w0[V + j], v[i]);
                        e[1] = fmax(e[1], es);
                        nsd += es > 1e-2, nall += fmin(w0[V + j], w1[V + i]) > 0;
                        e[2] = fmax(e[2], fabs(t1[7 * V + i] - t0[7 * V + j]) * fmin(w0[3 * V + j], w1[3 * V + i]));
                        double dw = 0;
                        for (int t = 0; t < 4; t++) dw = fmax(dw, fabs(w1[t * V + i] - w0[t * V + j]));
                        e[3] = fmax(e[3], dw);
                        cnt++;
                    }
            for (int k = 0; k < 4; k++) worst[k] = fmax(worst[k], e[k]);
        }
    printf("  48 symmetries, %d^3, pitch 11, noise 5, 2 %% unknown voxels: largest weighted difference n n^T %.2e, log2 pitch %.2e, weights %.2e; "
           "sdf / P %.2e, above 0.01 at %.0f of %.0f scored voxels (%.1e: ties of the distance transform between seeds of a rough face)\n",
           N, worst[0], worst[2], worst[3], worst[1], nsd, nall, nsd / nall);
    CHECK(fp_lt(worst[0], 1e-3) && fp_lt(worst[2], 1e-3) && fp_lt(worst[3], 1e-3), "targets do not turn with the view");
    CHECK(fp_lt(worst[1], 0.05) && fp_lt(nsd / nall, 1e-2), "the sdf does not turn with the view");
    free(v0), free(v), free(t0), free(w0), free(t1), free(w1);
    return bad;
}
ULTRA_TEST(sgeosym);

int test_sgeoloss(void)
{
    int bad = 0;
    enum { V = 300 };
    float lg[8 * V], tgt[8 * V], wt[4 * V], g[8 * V];
    uint8_t mask[V];
    for (int i = 0; i < 8 * V; i++) lg[i] = (float)gn(), tgt[i] = (float)gn();
    for (int i = 0; i < 4 * V; i++) wt[i] = ur() < 0.3 ? 0.f : (float)ur();
    for (int i = 0; i < V; i++) wt[2 * V + i] = 0, mask[i] = ur() < 0.2;
    sgeo *q = sgeo_open(-1);
    sgeo q0 = *q;
    const double L = sgeo_loss(q, nullptr, lg, tgt, wt, mask, V, g, nullptr);
    sgeo q1 = *q;
    double emax = 0, gmax = 0;
    for (int i = 0; i < 8 * V; i++) {
        const float x = lg[i];
        const double h = 1e-3;
        float gg[8 * V];
        *q = q0, lg[i] = (float)(x + h);
        const double a = sgeo_loss(q, nullptr, lg, tgt, wt, mask, V, gg, nullptr);
        *q = q0, lg[i] = (float)(x - h);
        const double b = sgeo_loss(q, nullptr, lg, tgt, wt, mask, V, gg, nullptr);
        lg[i] = x;
        const double num = (a - b) / (2 * h);
        emax = fmax(emax, fabs(num - g[i])), gmax = fmax(gmax, fabs(g[i]));
    }
    /* predicting each term's weighted mean scores 1 per scored term (first call: the variance EMA is this call's own) */
    sgeo_mon m;
    *q = q1;
    sgeo_monitor(q, &m);
    sgeo *q2 = sgeo_open(-1);
    double nm = 0, ns = 0;
    for (int v = 0; v < V; v++) { int s = 0; for (int t = 0; t < 4; t++) s |= wt[t * V + v] > 0; ns += s, nm += s && mask[v]; }
    const double rr = (nm / ns) / (1 - nm / ns);
    static const int T0[4] = {0, 5, 6, 7}, TN[4] = {5, 1, 1, 1};
    float mu[8 * V];
    for (int t = 0; t < 4; t++)
        for (int k = 0; k < TN[t]; k++) {
            double sw = 0, sc = 0;
            for (int v = 0; v < V; v++) { const double w = wt[t * V + v] * (mask[v] ? 1 : rr); sw += w, sc += w * tgt[(T0[t] + k) * V + v]; }
            for (int v = 0; v < V; v++) mu[(T0[t] + k) * V + v] = (float)(sw > 0 ? sc / sw : 0);
        }
    const double Lm = sgeo_loss(q2, nullptr, mu, tgt, wt, mask, V, g, nullptr);
    sgeo_mon m2;
    sgeo_monitor(q2, &m2);
    const double wm = nm, wu = (ns - nm) * m2.r;   /* scored voxels: masked count and the visible count times r */
    printf("  loss %.6f; gradient against float64 central differences: max |diff| %.2e of max |g| %.2e; predicting the mean: %.6f (3 scored terms); "
           "masked share %.3f, visible weight r %.4f (f / (1 - f) %.4f); total weight of the masked / visible scored voxels %.4f / %.4f\n",
           L, emax, gmax, Lm, m2.f, m2.r, rr, wm, wu);
    CHECK(fp_lt(emax, 1e-3 * gmax + 1e-6), "gradient off: %.2e", emax);
    CHECK(fp_lt(fabs(Lm - 3), 1e-4), "mean prediction scores %.6f, not 3", Lm);
    CHECK(fp_lt(fabs(m2.r - rr), 1e-9) && fp_lt(fabs(wm - wu), 1e-6 * wm), "masked and visible weights differ");
    sgeo_close(q), sgeo_close(q2);
    return bad;
}
ULTRA_TEST(sgeoloss);

/* ---- device ---- */
#include <cuda_runtime_api.h>
static void *dput(const void *h, size_t b) { void *p; GPU_CK(cudaMalloc(&p, b)); gpu_up(p, h, b); return p; }
/* device against the reference on one window: largest |difference| per row group, weighted by the smaller of the two weights */
static int parity3(int dev, const uint8_t *v, const int n[3], const sgeo_look *lk, double tol_P, double tol_nn, double tol_sdf, double tol_p, double tol_w,
                   const char *what)
{
    int bad = 0;
    const size_t V = (size_t)n[0] * n[1] * n[2];
    float *th = malloc(8 * V * 4), *wh = malloc(4 * V * 4), *td = malloc(8 * V * 4), *wd = malloc(4 * V * 4);
    sgeo_info ih, id;
    sgeo_targets(v, n, lk, -1, th, wh, &ih);
    uint8_t *dv = dput(v, V);
    float *dt, *dw;
    GPU_CK(cudaMalloc((void **)&dt, 8 * V * 4));
    GPU_CK(cudaMalloc((void **)&dw, 4 * V * 4));
    sgeo_targets(dv, n, lk, dev, dt, dw, &id);
    gpu_down(td, dt, 8 * V * 4), gpu_down(wd, dw, 4 * V * 4);
    double e[4] = {0}, ew = 0, nsd = 0;
    for (size_t i = 0; i < V; i++) {
        for (int k = 0; k < 5; k++) e[0] = fmax(e[0], fabs(td[k * V + i] - th[k * V + i]) * fmin(wh[i], wd[i]));
        const double es = fabs(td[5 * V + i] - th[5 * V + i]) * fmin(wh[V + i], wd[V + i]);
        e[1] = fmax(e[1], es), nsd += es > 1e-2;
        e[3] = fmax(e[3], fabs(td[7 * V + i] - th[7 * V + i]) * fmin(wh[3 * V + i], wd[3 * V + i]));
        for (int t = 0; t < 4; t++) ew = fmax(ew, fabs(wd[t * V + i] - wh[t * V + i]));
    }
    if (getenv("SGEO_DEBUG")) {
        double ewt[4] = {0};
        size_t at = 0;
        for (size_t i = 0; i < V; i++) for (int t = 0; t < 4; t++) { const double d = fabs(wd[t * V + i] - wh[t * V + i]); if (d > ewt[t]) { ewt[t] = d; if (t == 1) at = i; } }
        printf("  weights per term: %.2e %.2e %.2e %.2e; worst sdf weight at %zu: dev t %.4f w %.4f, host t %.4f w %.4f\n", ewt[0], ewt[1], ewt[2], ewt[3], at, td[5 * V + at], wd[V + at], th[5 * V + at], wh[V + at]);
        for (size_t i = 0; i < V; i += V / 7) printf("    v %zu: sdf dev %.4f host %.4f; w dev %.3f host %.3f\n", i, td[5 * V + i], th[5 * V + i], wd[V + i], wh[V + i]);
    }
    printf("  %s, %d x %d x %d: window pitch device %.4f host %.4f (cells %d / %d); largest weighted difference n n^T %.2e, sdf / P %.2e (above 0.01 at %.0f voxels), "
           "log2 pitch %.2e; weights %.2e\n", what, n[0], n[1], n[2], id.pitch, ih.pitch, id.cells, ih.cells, e[0], e[1], nsd, e[3], ew);
    CHECK(fp_lt(fabs(id.pitch - ih.pitch), tol_P * ih.pitch + 1e-9), "%s: window pitch", what);
    CHECK(fp_lt(e[0], tol_nn) && fp_lt(e[1], tol_sdf) && fp_lt(e[3], tol_p) && fp_lt(ew, tol_w) && fp_lt(nsd, 1e-3 * V), "%s: device off the reference", what);
    cudaFree(dv), cudaFree(dt), cudaFree(dw);
    free(th), free(wh), free(td), free(wd);
    return bad;
}
static int parity(int dev, const uint8_t *v, int N, const sgeo_look *lk, double tol_P, double tol_nn, double tol_sdf, double tol_p, double tol_w, const char *what)
{
    return parity3(dev, v, (const int[3]){N, N, N}, lk, tol_P, tol_nn, tol_sdf, tol_p, tol_w, what);
}
int test_gsgeo(void)
{
    GPU_TEST_DEV(dev);
    GPU_CK(cudaSetDevice(dev));
    int bad = 0;
    enum { N = 96 };
    const size_t V = (size_t)N * N * N;
    uint8_t *v = malloc(V);
    plane p = {{0.3, -0.5, 0.8}, {1.3, 2.1, 0.7}, 14, 0.7, 1.0, 5.0, 40, 130};
    unit(p.n);
    plane_fill(&p, N, v, nullptr);
    for (size_t i = 0; i < V / 50; i++) v[(size_t)(ur() * V)] = 0;
    bad += parity(dev, v, N, &(sgeo_look){1.0, 1.3, 40, 130}, 1e-3, 2e-3, 2e-2, 2e-3, 2e-3, "planar sheets, pitch 14, 2 % unknown");
    for (size_t i = 0; i < V; i++) v[i] = (uint8_t)lrint(fmax(1, 40 + 5 * gn()));
    /* noise only: the cells' tensors are near-degenerate, so fp32 sums against the reference's doubles admit slightly different cells; the
       window pitch of noise is meaningless (its weights are about 0) */
    bad += parity(dev, v, N, &(sgeo_look){1.0, 1.3, 40, 130}, 5e-2, 2e-3, 2e-2, 1e-2, 1e-2, "noise only");
    /* the branches the cubic pitch-14 window never takes (rev2-views 9), at the planar case's tolerances, each pitch inside the estimator's
       lag bound L = min(n_min / 4, SGEO_LMAX) (a pitch past it is not measured at all, rev2-views 4): a pitch of 34 in 160^3 (L 40; rho 17
       > 16, the radius 68 passes TR = 64: conv_d's global fallback sg_conv_k), a pitch of 28 in 128^3 (L 32: P above L / 2), and a
       non-cubic window whose sides are not multiples of 32 (the sg_convzy_k grid, partial blocks) */
    {
        const struct { double P; int n[3]; const char *what; } cs[3] = {{34, {160, 160, 160}, "planar sheets, pitch 34 (global conv)"},
                                                                         {28, {128, 128, 128}, "planar sheets, pitch 28 > L / 2"},
                                                                         {14, {80, 72, 104}, "planar sheets, pitch 14, non-cubic 80 x 72 x 104"}};
        for (int k = 0; k < 3; k++) {
            uint8_t *w = malloc((size_t)cs[k].n[0] * cs[k].n[1] * cs[k].n[2]);
            plane q = {{0.3, -0.5, 0.8}, {1.3, 2.1, 0.7}, cs[k].P, 0.7, 1.0, 5.0, 40, 130};
            unit(q.n);
            plane_fill3(&q, cs[k].n, w);
            bad += parity3(dev, w, cs[k].n, &(sgeo_look){1.0, 1.3, 40, 130}, 1e-3, 2e-3, 2e-2, 2e-3, 2e-3, cs[k].what);
            free(w);
        }
    }
    /* the loss: random planes, weights, a mask; device against host for three calls (the EMAs carry) */
    {
        enum { W = 40000 };
        float *lg = malloc(8 * W * 4), *tg = malloc(8 * W * 4), *wt = malloc(4 * W * 4), *gh = malloc(8 * W * 4), *gd = malloc(8 * W * 4);
        uint8_t *mk = malloc(W);
        sgeo *qh = sgeo_open(-1), *qd = sgeo_open(dev);
        double el = 0, eg = 0, gm = 0;
        for (int call = 0; call < 3; call++) {
            for (int i = 0; i < 8 * W; i++) lg[i] = (float)gn(), tg[i] = (float)gn();
            for (int i = 0; i < 4 * W; i++) wt[i] = ur() < 0.3 ? 0.f : (float)ur();
            for (int i = 0; i < W; i++) wt[2 * W + i] = 0, mk[i] = ur() < 0.15;
            float *dl = dput(lg, 8 * W * 4), *dt = dput(tg, 8 * W * 4), *dw = dput(wt, 4 * W * 4), *dg;
            uint8_t *dm = dput(mk, W);
            GPU_CK(cudaMalloc((void **)&dg, 8 * W * 4));
            const double lh = sgeo_loss(qh, nullptr, lg, tg, wt, mk, W, gh, nullptr);
            const double ld = sgeo_loss(qd, nullptr, dl, dt, dw, dm, W, dg, nullptr);
            gpu_down(gd, dg, 8 * W * 4);
            el = fmax(el, fabs(ld - lh) / lh);
            for (int i = 0; i < 8 * W; i++) eg = fmax(eg, fabs(gd[i] - gh[i])), gm = fmax(gm, fabs(gh[i]));
            cudaFree(dl), cudaFree(dt), cudaFree(dw), cudaFree(dg), cudaFree(dm);
        }
        sgeo_mon mh, md;
        sgeo_monitor(qh, &mh), sgeo_monitor(qd, &md);
        printf("  loss, 3 calls of %d voxels: relative loss difference %.2e, gradient %.2e of max %.2e; masked share %.5f / %.5f, r %.5f / %.5f\n",
               W, el, eg, gm, md.f, mh.f, md.r, mh.r);
        CHECK(fp_lt(el, 1e-5) && fp_lt(eg, 1e-5 * gm) && fp_lt(fabs(md.r - mh.r), 1e-9), "device loss off the reference");
        sgeo_close(qh), sgeo_close(qd);
        free(lg), free(tg), free(wt), free(gh), free(gd), free(mk);
    }
    free(v);
    return bad;
}
ULTRA_TEST(gsgeo);

/* the device's 1-d convolutions against a double loop: every axis, the shared-memory kernels (r <= 64) and the global one (r > 64), and
   grids of more than 65535 lines across z and y (rev-kernels 9: the z / y kernel's grid z, nc times the lines, was launched whole) */
static int sepconv_case(int dev, int nc, const int n[3], int ax, int r)
{
    (void)dev;
    const size_t V = (size_t)n[0] * n[1] * n[2], N = (size_t)nc * V;
    float *in = malloc(N * 4), *got = malloc(N * 4), t[2 * 70 + 1];
    double ts = 0;
    for (int q = 0; q <= 2 * r; q++) ts += fabs(t[q] = (float)gn());
    for (size_t i = 0; i < N; i++) in[i] = (float)gn();
    float *di = dput(in, N * 4), *dt = dput(t, (size_t)(2 * r + 1) * 4), *dout;
    GPU_CK(cudaMalloc((void **)&dout, N * 4));
    GPU_CK(cudaMemset(dout, 0xff, N * 4));
    sgeo_sepconv(di, dout, nc, n, ax, dt, r);
    gpu_down(got, dout, N * 4);
    const size_t st = ax == 0 ? (size_t)n[1] * n[2] : ax == 1 ? (size_t)n[2] : 1;
    double e = 0;
    for (size_t i = 0; i < N; i++) {
        const size_t v = i % V;
        const int c = (int)(ax == 0 ? v / ((size_t)n[1] * n[2]) : ax == 1 ? v / n[2] % n[1] : v % n[2]), L = n[ax];
        double w = 0;
        for (int q = -r; q <= r; q++) if (c + q >= 0 && c + q < L) w += (double)t[q + r] * in[(size_t)((long)i + (long)q * (long)st)];
        const double d = fabs(got[i] - w);
        if (!fp_le(d, e)) e = d;   /* NaN (an unwritten output) counts */
    }
    printf("  sepconv %d x %dx%dx%d axis %d r %d (grid lines %d): max |diff| %.2e (taps' L1 %.1f)\n", nc, n[0], n[1], n[2], ax, r,
           ax == 2 ? 0 : nc * (ax == 0 ? n[1] : n[0]), e, ts);
    cudaFree(di), cudaFree(dt), cudaFree(dout);
    free(in), free(got);
    return !fp_lt(e, 1e-5 * ts * 6);
}
int test_gsepconv(void)
{
    GPU_TEST_DEV(dev);
    GPU_CK(cudaSetDevice(dev));
    int bad = 0;
    const int sm[3] = {24, 40, 72}, lz[3] = {4, 40000, 32}, ly[3] = {40000, 4, 32};
    for (int ax = 0; ax < 3; ax++) { bad += sepconv_case(dev, 3, sm, ax, 5); bad += sepconv_case(dev, 3, sm, ax, 70); }
    bad += sepconv_case(dev, 2, lz, 0, 5);
    bad += sepconv_case(dev, 2, ly, 1, 5);
    return bad;
}
ULTRA_TEST(gsepconv);

/* the spec's windows: a 224^3 global and a 256^3 arena of planar sheets (pitch 16): time per call and work bytes */
int test_gsgeobench(void)
{
    GPU_TEST_DEV(dev);
    GPU_CK(cudaSetDevice(dev));
    const int sides[2] = {224, 256};
    for (int k = 0; k < 2; k++) {
        const int N = sides[k];
        const size_t V = (size_t)N * N * N;
        uint8_t *v = malloc(V);
        plane p = {{0.3, -0.5, 0.8}, {1.3, 2.1, 0.7}, 16, 0.7, 1.0, 5.0, 40, 130};
        unit(p.n);
        plane_fill(&p, N, v, nullptr);
        uint8_t *dv = dput(v, V);
        float *dt, *dw, *lg;
        GPU_CK(cudaMalloc((void **)&dt, 8 * V * 4));
        GPU_CK(cudaMalloc((void **)&dw, 4 * V * 4));
        GPU_CK(cudaMalloc((void **)&lg, 8 * V * 4));
        GPU_CK(cudaMemset(lg, 0, 8 * V * 4));
        sgeo_info info;
        const sgeo_look lk = {1.0, 1.3, 40, 130};
        sgeo_targets(dv, (const int[3]){N, N, N}, &lk, dev, dt, dw, &info);   /* warm: the work buffers */
        GPU_CK(cudaDeviceSynchronize());
        const int reps = 5;
        double t0 = now();
        for (int r = 0; r < reps; r++) sgeo_targets(dv, (const int[3]){N, N, N}, &lk, dev, dt, dw, &info);
        GPU_CK(cudaDeviceSynchronize());
        const double tt = (now() - t0) / reps;
        sgeo *q = sgeo_open(dev);
        t0 = now();
        for (int r = 0; r < reps; r++) sgeo_loss(q, nullptr, lg, dt, dw, nullptr, V, lg, nullptr);
        GPU_CK(cudaDeviceSynchronize());
        const double tl = (now() - t0) / reps;
        printf("  %d^3: targets %.1f ms (window pitch %.2f, rho %.1f), loss %.1f ms; work %.2f GB, targets and weights %.2f GB\n",
               N, 1e3 * tt, info.pitch, info.rho, 1e3 * tl, sgeo_bytes((const int[3]){N, N, N}) / 1e9, 12.0 * V * 4 / 1e9);
        sgeo_close(q);
        cudaFree(dv), cudaFree(dt), cudaFree(dw), cudaFree(lg);
        free(v);
    }
    return 0;
}
ULTRA_TEST(gsgeobench);

/* K = 32 (ref.h: + the geometry rows): the net at K = 32 against K = 19 with the ink loss alone (loss and ink inference equal, as
   netrows checks 3 against 19), a K = 19 checkpoint loads into K = 32; ssl_head_rows at K = 32 leaves in rows 24-31 sgeo_loss's gradient
   times its balancer scale and zero in rows 19-23; the training arena's bytes at K = 32 */
#include "ref.h"
#include "net_gpu.h"
int test_sgeorows(void)
{
    int bad = 0;
    const int s3[3] = {32, 32, 32};
    enum { V = 32 * 32 * 32 };
    static uint8_t ct[V], set[V], wt8[V], pa[32 * V], pb[32 * V];
    for (size_t v = 0; v < V; v++) { ct[v] = (uint8_t)(v * 2654435761u >> 24); set[v] = (uint8_t)(1 + v % 7); wt8[v] = (uint8_t)(v % 5 * 60); }
    net *a = net_open_k(-1, 7, 19), *b = net_open_k(-1, 7, 32);
    const double la = net_grad(a, ct, set, wt8, s3, 0), lb = net_grad(b, ct, set, wt8, s3, 0);
    net_infer(a, ct, s3, pa), net_infer(b, ct, s3, pb);
    const int isame = !memcmp(pa, pb, 3 * (size_t)V);
    ckpt *c = ckpt_new();
    net_save(a, c);
    net *b2 = net_open_k(-1, 99, 32);
    net_load(b2, c);
    ckpt_free(c);
    net_infer(b2, ct, s3, pb);
    const int lsame = !memcmp(pa, pb, 3 * (size_t)V);
    printf("  CPU net K = 32 against K = 19, same seed, ink loss: %.17g / %.17g; ink inference %s; K = 19 checkpoint into K = 32: ink inference %s\n",
           lb, la, isame ? "identical" : "DIFFERS", lsame ? "identical" : "DIFFERS");
    CHECK(la == lb && isame && lsame, "K = 32 changes the ink rows");
    net_close(a), net_close(b), net_close(b2);
    /* ssl_head_rows at K = 32 on random logits */
    {
        enum { W = 4096, K = 32 };
        ssl_cfg cf = ssl_defaults();
        cf.cg = 32; cf.cd = 16; cf.hid = 48; cf.emb = 16; cf.kg = 32; cf.kd = 48; cf.max_slot = 8; cf.max_tok = 8; cf.max_row = 64; cf.queue = 8; cf.dq = 0;
        ssl *h = ssl_open(&cf, -1, 3);
        sgeo *q = sgeo_open(-1), *q2 = sgeo_open(-1);
        float *lg = malloc((size_t)K * W * 4), *tg = malloc(8 * W * 4), *wg = malloc(4 * W * 4), *ge = malloc(8 * W * 4);
        uint8_t *st = malloc(W), *w8 = malloc(W), *mk = malloc(W), *gz = malloc((size_t)W * 32);
        for (size_t i = 0; i < (size_t)K * W; i++) lg[i] = (float)gn();
        for (int i = 0; i < 8 * W; i++) tg[i] = (float)gn();
        for (int i = 0; i < 4 * W; i++) wg[i] = ur() < 0.3 ? 0.f : (float)ur();
        for (int i = 0; i < W; i++) wg[2 * W + i] = 0, st[i] = (uint8_t)(1 + i % 7), w8[i] = (uint8_t)(i % 5 * 60), mk[i] = ur() < 0.2;
        float f;
        /* the expected geometry gradient: the same loss state and balancer EMA on a copy */
        ssl *h2 = ssl_open(&cf, -1, 3);
        ssl_rows_ce(h2, SSL_INK, lg, 3, st, w8, W, ge, &f);   /* keeps the copy's balancer in step for the ink slot (not needed for SSL_GEOM) */
        sgeo_loss(q2, h2, lg + 24 * (size_t)W, tg, wg, mk, W, ge, &f);
        ssl_head_geom(h, q, tg, wg);
        double loss[2];
        ssl_head_rows(h, lg, K, st, w8, nullptr, mk, nullptr, W, 9, gz, loss);
        double e = 0, m = 0, z = 0;
        for (int k = 0; k < 8; k++)
            for (int i = 0; i < W; i++) e = fmax(e, fabs(lg[(24 + k) * (size_t)W + i] - ge[k * W + i])), m = fmax(m, fabs(ge[k * W + i]));
        for (size_t i = 19 * (size_t)W; i < 24 * (size_t)W; i++) z = fmax(z, fabs(lg[i]));
        sgeo_mon mo;
        sgeo_monitor(q, &mo);
        printf("  ssl_head_rows K = 32: rows 24-31 against sgeo_loss's gradient: max |diff| %.2e of %.2e (balancer scale %.3g); rows 19-23 max |g| %.1e; "
               "geometry loss by term, masked / visible: %.3f/%.3f %.3f/%.3f - %.3f/%.3f\n", e, m, f, z,
               mo.loss[0][0], mo.loss[0][1], mo.loss[1][0], mo.loss[1][1], mo.loss[3][0], mo.loss[3][1]);
        CHECK(fp_lt(e, 1e-6 * m) && z == 0 && m > 0, "geometry rows of ssl_head_rows");
        ssl_close(h), ssl_close(h2), sgeo_close(q), sgeo_close(q2);
        free(lg), free(tg), free(wg), free(ge), free(st), free(w8), free(mk), free(gz);
    }
    /* training arena bytes */
    {
        const int Ks[4] = {3, 19, 24, 32};
        printf("  training arena (gnet_bytes, GiB):");
        for (int k = 0; k < 4; k++) {
            ref *r = ref_open_k(REF_FP4, 1, 1, Ks[k]);
            printf(" K %d: 256^3 %.2f, 512^3 %.2f;", Ks[k], gnet_bytes(r, (const int[3]){256, 256, 256}, 1, 0) / 1073741824.0,
                   gnet_bytes(r, (const int[3]){512, 512, 512}, 1, 0) / 1073741824.0);
            ref_close(r);
        }
        printf("\n");
    }
    return bad;
}
ULTRA_TEST(sgeorows);

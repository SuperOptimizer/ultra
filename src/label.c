/* ultra label: a training sample (ct, ink, dep) from a registered fragment label on a scan mesh; ultra audit: the band's raw-CT
   ink signal by depth. See docs/LABEL.md. Coordinates are (z, y, x) in voxels of the CT level; the mesh is in level-0 voxels. */
#include "ultra.h"
#include "label.h"
#include "json.h"
#include "norm.h"
#include "tiff.h"
#include "zarr.h"
#include <math.h>
#include "fp.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <zlib.h>

enum {
    CH = 128,            /* work chunk side */
    BLO = -32, BHI = 96, /* written band: quarter-voxels from the face, [-8, +24) voxels */
    NS = 69,             /* face profile samples t = -10 + 0.5 i (voxels from the mesh along the papyrus normal) */
    MARGIN = 48,         /* CT box margin around the mesh, voxels: face <= +19.5, band < +24 */
};
#define NONE 0xFFFF
#define REACH(J) ((J)->reach > 1 ? (J)->reach : 1)

typedef struct { double px, ink, fpx, fink, wpx[12], zb[8][2], srcmm[4]; int64_t n, nf; } rowstat;   /* srcmm: face mm2 by source (net mode: 1 CT, 2 net + CT agree, 3 net only) */   /* wpx: no-face mm2 by find_face's why (1..6), [0]: CT 0 at the mesh point; zb: labelled, no-face mm2 by z eighth of the box */
typedef struct {
    const float *g[3]; int gw, gh; double s, co;   /* tifxyz x, y, z (level-0 voxels, < 0 unset); canvas px (r, c) = grid ((c + co) s, (r + co) s) */
    const uint8_t *lab, *msk; int W, H;            /* canvas */
    const uint8_t *ct; int64_t lo[3], n[3];        /* CT box at the level, origin lo */
    int64_t wo[3], bn[3];                          /* the sample box: CT box voxel v is box voxel v + wo, the box is bn (a tile of it, or itself) */
    int level; double um0;                         /* level-0 voxel size */
    int side; double air, pap, iso;
    int reach;                                     /* --reach K (0 and 1: none): the mesh lies within K times the usual distance of the face */
    int meshface, blo, bhi;                        /* --face mesh: the mesh is the face (t = 0, side +1 = du x dv); the band [blo, bhi) quarter-voxels */
    int sheet;                                     /* --face sheet: the face is found in the CT about the mesh, along +du x dv (sheet_face) */
    int bulkiso;                                   /* sheet: 1 = iso from the scan's bulk levels (--iso bulk), 0 = from the segment's own profile */
    double iso_peak, iso_gap;                      /* sheet: the mean profile's peak near the mesh and its gap (local iso), NAN if not used */
    double isoset;                                 /* sheet: --iso VALUE (> 0): this iso, not measured (one iso for both halves of a split segment) */
    int isofb;                                     /* sheet: 1 when the local iso had no clear peak and the scan's bulk iso was used instead */
    int contact;                                   /* sheet: 0 no target at a contact, 1 the face at the contact's dip */
    double tfar;                                   /* sheet: faces at t < tfar (along -du x dv) lie farther in front of the mesh than the
                                                      segment's mean gap: no target (NF_FAR); NAN: no clear gap, no cut */
    double tfm;                                    /* sheet: the mean profile's front face (voxels along +N); a column's face more than 2 voxels
                                                      from it is another sheet's (NAN: no check) */
    float *face;                                   /* per canvas px: face t, NAN = none */
    uint8_t *why;                                  /* per canvas px, sheet mode: 0 face or not labelled, else find_face / sheet_face's why */
    int wantdrop;                                  /* --face-map 1: keep dropf */
    int sideonly;                                  /* sheet: the sheet-side finder (default; 0 = --finder old: the run within 2 voxels on either
                                                      side, one pass). Two passes: faces (pass 1), sheet_post's continuity check, bands (pass 2) */
    int pass;                                      /* the sheet-side finder's pass, 1 or 2 */
    double sreach, step;                           /* sheet-side finder: its reach behind the mesh (voxels, measured: lprof_finish) and the
                                                      continuity step limit (voxels, measured: sheet_post) */
    float *dropf;                                  /* --face-map 1, sheet-side finder: the face of a px refused as far or unattached (NAN otherwise) */
    int8_t *jdm; uint8_t *bth;                     /* per px: where the face's run starts behind the mesh (half voxels), back - front (quarter voxels) */
    const uint8_t *net;                            /* --face-source net:STORE: the recto net's probability (u8 = 255 p) on the CT box, or nullptr */
    float *netf; uint8_t *netc, *src;              /* net mode, per px: the net's refined face (NAN none), its peak height (u8), the face's source */
    double nspread, noff;                          /* net mode: |net - CT face - noff| above nspread is a disagreement (measured: net_post) */
    _Atomic(_Atomic uint16_t *) *work; int64_t nc[3];  /* per voxel: dist2 * 169 << 9 | ink << 8 | dep, min wins; NONE = untouched */
    rowstat *rs;
} job;

typedef struct { void (*fn)(int, void *); void *u; int n; atomic_int next; } pjob;
static void *pmain(void *a)
{
    pjob *j = a;
    for (int i; (i = atomic_fetch_add(&j->next, 1)) < j->n;) j->fn(i, j->u);
    return nullptr;
}
static void par(int n, void (*fn)(int, void *), void *u)
{
    pjob j = {fn, u, n};
    atomic_init(&j.next, 0);
    pthread_t t[64];
    int nt = ultra_threads();
    nt = nt < 1 ? 1 : nt > 64 ? 64 : nt;
    for (int i = 0; i < nt; i++) ultra_spawn(&t[i], pmain, &j, "label");
    for (int i = 0; i < nt; i++) pthread_join(t[i], nullptr);
}
static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static float tri_b(const job *J, const uint8_t *c, double z, double y, double x)
{
    const int64_t *n = J->n;
    if (!fp_isfinite(z) || !fp_isfinite(y) || !fp_isfinite(x) || z < 0 || y < 0 || x < 0 || z > n[0] - 1 || y > n[1] - 1 || x > n[2] - 1) return 0;
    int64_t z0 = (int64_t)z, y0 = (int64_t)y, x0 = (int64_t)x;
    int64_t z1 = z0 + (z0 < n[0] - 1), y1 = y0 + (y0 < n[1] - 1), x1 = x0 + (x0 < n[2] - 1);
    float fz = (float)(z - z0), fy = (float)(y - y0), fx = (float)(x - x0);
#define V(a, b, d) (float)c[((a) * n[1] + (b)) * n[2] + (d)]
    float c00 = V(z0, y0, x0) + fx * (V(z0, y0, x1) - V(z0, y0, x0)), c01 = V(z0, y1, x0) + fx * (V(z0, y1, x1) - V(z0, y1, x0));
    float c10 = V(z1, y0, x0) + fx * (V(z1, y0, x1) - V(z1, y0, x0)), c11 = V(z1, y1, x0) + fx * (V(z1, y1, x1) - V(z1, y1, x0));
#undef V
    float a = c00 + fy * (c01 - c00), b = c10 + fy * (c11 - c10);
    return a + fz * (b - a);
}
static float tri(const job *J, double z, double y, double x) { return tri_b(J, J->ct, z, y, x); }
static float tri_at(const job *J, const double P[3], const double N[3], double t)
{
    return tri(J, P[0] + t * N[0], P[1] + t * N[1], P[2] + t * N[2]);
}
static int masked_at(const job *J, const double P[3], const double N[3], double t)   /* nearest voxel 0 (the scan's mask) or outside the box */
{
    int64_t v[3];
    for (int d = 0; d < 3; d++) {
        v[d] = (int64_t)floor(P[d] + t * N[d] + 0.5);
        if (v[d] < 0 || v[d] >= J->n[d]) return 1;
    }
    return !J->ct[(v[0] * J->n[1] + v[1]) * J->n[2] + v[2]];
}

/* canvas px (r, c): point P (box coords at the level), unit normal N = side * du x dv, area in mm2; 0 when the grid cell is valid */
static int pn(const job *J, int r, int c, double P[3], double N[3], double *mm2)
{
    double gu = (c + J->co) * J->s, gv = (r + J->co) * J->s;
    int w = J->gw, h = J->gh, c0 = (int)gu, r0 = (int)gv;
    if (gu < 0 || gv < 0 || gu > w - 1 || gv > h - 1) return -1;
    if (c0 >= w - 1) c0 = w - 2;
    if (r0 >= h - 1) r0 = h - 2;
    double fu = gu - c0, fv = gv - r0, du[3], dv[3], sc = 1.0 / (1 << J->level);
    size_t i00 = (size_t)r0 * w + c0, i01 = i00 + 1, i10 = i00 + w, i11 = i10 + 1;
    for (int d = 0; d < 3; d++) {
        const float *A = J->g[2 - d];
        double a = A[i00], b = A[i01], e = A[i10], f = A[i11];
        if (a < 0 || b < 0 || e < 0 || f < 0) return -1;
        P[d] = ((1 - fv) * ((1 - fu) * a + fu * b) + fv * ((1 - fu) * e + fu * f) + 0.5) * sc - 0.5 - J->lo[d];
        du[d] = (1 - fv) * (b - a) + fv * (f - e);
        dv[d] = (1 - fu) * (e - a) + fu * (f - b);
    }
    N[0] = du[1] * dv[2] - du[2] * dv[1], N[1] = du[2] * dv[0] - du[0] * dv[2], N[2] = du[0] * dv[1] - du[1] * dv[0];
    double nl = sqrt(N[0] * N[0] + N[1] * N[1] + N[2] * N[2]);
    if (nl < 1e-12) return -1;
    for (int d = 0; d < 3; d++) N[d] *= J->side / nl;
    *mm2 = nl * J->s * J->s * J->um0 * J->um0 * 1e-6;
    return 0;
}

static int fcmp(const void *a, const void *b) { return fp_cmp(*(const float *)a, *(const float *)b); }
static double median(float *v, size_t n)
{
    qsort(v, n, sizeof *v, fcmp);
    return n ? v[n / 2] : NAN;
}

/* papyrus side from the mean CT profile along du x dv (t = -16 .. 16) over a subset of labelled columns; air and papyrus levels
   = medians at -16 .. -10 and +4 .. +10 voxels on the papyrus side; iso = their midpoint. Profiles are taken with side +1 */
typedef struct { float *v; size_t nc, cap; } lprof;
static void lprof_col(const job *J, int r, int c, lprof *L)
{
    double P[3], N[3], mm2;
    if (J->msk[(size_t)r * J->W + c] <= 127 || pn(J, r, c, P, N, &mm2)) return;
    if (L->nc == L->cap) L->cap = L->cap ? 2 * L->cap : 1024, L->v = realloc(L->v, L->cap * 33 * sizeof *L->v);
    for (int t = -16; t <= 16; t++) L->v[L->nc * 33 + t + 16] = tri_at(J, P, N, t * REACH(J));
    L->nc++;
}
static int lstride(int64_t nm) { const int st = (int)sqrt(nm / 20000.0); return st < 1 ? 1 : st; }   /* about 20,000 columns */
static int lprof_finish(job *J, lprof *L)
{
    const size_t nc = L->nc;
    double mean[33] = {0};
    for (size_t i = 0; i < nc; i++) for (int t = 0; t < 33; t++) mean[t] += L->v[i * 33 + t];
    if (!nc) { free(L->v); return -1; }
    float *a = malloc(nc * 7 * sizeof *a), *p = malloc(nc * 7 * sizeof *p);
    double neg = 0, pos = 0;
    for (int t = 1; t <= 16; t++) neg += mean[16 - t], pos += mean[16 + t];
    J->side = J->sheet ? -1 : pos > neg ? 1 : -1;
    for (size_t i = 0; i < nc; i++)
        for (int k = 0; k < 7; k++) a[i * 7 + k] = L->v[i * 33 + 16 - J->side * (10 + k)], p[i * 7 + k] = L->v[i * 33 + 16 + J->side * (4 + k)];
    if (!J->sheet) J->air = median(a, nc * 7), J->pap = median(p, nc * 7);   /* sheet: the scan's levels (ultra norm), set by the caller */
    J->iso = (J->air + J->pap) / 2;
    J->iso_peak = J->iso_gap = NAN;
    J->isofb = 0;
    if (J->sheet && J->isoset > 0) {
        J->iso = J->isoset;
        printf("sheet iso: given %.2f (bulk %.1f)\n", J->iso, (J->air + J->pap) / 2);
    } else if (J->sheet && !J->bulkiso) {
        /* local iso: (peak + gap) / 2 of the segment's own mean profile, the peak the largest local maximum within 2 voxels of the mesh,
           the gap the profile's minimum; a clear peak stands 10 grey levels above the gap (the levels' own sanity margin below).
           A thin sheet at 9.6 um peaks below the scan's bulk papyrus level, so the bulk iso can sit above it (measured on 0814: peak 106,
           gap 71, bulk iso 94.3) */
        double pk = -1, gp = DBL_MAX;
        for (int t = 1; t < 32; t++) {
            const double v = mean[t] / nc;
            gp = v < gp ? v : gp;
            if (abs(t - 16) <= 2 && v >= mean[t - 1] / nc && v >= mean[t + 1] / nc && v > pk) pk = v;
        }
        gp = fmin(gp, fmin(mean[0], mean[32]) / nc);
        if (pk > gp + 10) J->iso = (pk + gp) / 2, J->iso_peak = pk, J->iso_gap = gp;
        else J->isofb = 1;
        printf("sheet iso: %s (peak %.1f, gap %.1f; bulk %.1f)\n", pk > gp + 10 ? "local" : "bulk, no clear peak", pk, gp, (J->air + J->pap) / 2);
        /* no clear peak: the build is refused (lead, 2026-12-04). The bulk iso moves the face (and so the band) by the iso difference over the
           edge's slope: on segs11 PHerc1667 w018-train it put the face a median 0.68 voxel deeper than its own test half's. The caller decides:
           --iso VALUE (e.g. the other half's, or the scan's local median) or --iso bulk (recorded as asked) */
        if (J->isofb)
            fprintf(stderr, "label: refused: no clear peak within 2 voxels of the mesh in the mean profile (peak %.1f, gap %.1f), so there is no local"
                            " iso; the scan's bulk iso would be %.1f. Give --iso VALUE (e.g. the other half's iso) or --iso bulk\n", pk, gp, J->iso);
    }
    J->tfm = NAN;
    if (J->sheet) {
        /* the reference face: the median over the sampled columns (about 20,000, profiles every voxel along du x dv, 3-sample mean) of each
           column's own face, found as sheet_face does (the above-iso run within 2 voxels of the mesh, its upward crossing along side x
           du x dv). A median of columns, not the face of the mean profile: the mean of misaligned columns is broader than any one sheet,
           and it is flat where the sheets are packed (Paris4 at 9.6 um) */
        float *tv = malloc(nc * sizeof *tv);
        size_t nt = 0;
        for (size_t i = 0; i < nc; i++) {
            double mf[33];
            const float *v = L->v + i * 33;
            for (int t = 0; t < 33; t++) {
                const int u = J->side > 0 ? t : 32 - t, u0 = u > 0 ? u - 1 : u, u1 = u < 32 ? u + 1 : u;
                mf[t] = 0.25 * v[u0] + 0.5 * v[u] + 0.25 * v[u1];
            }
            int j = -1;
            for (int d = 0; d <= 2 && j < 0; d++)
                for (int sg = 1; sg >= -1 && j < 0; sg -= 2)
                    if (mf[16 + sg * d] >= J->iso) j = 16 + sg * d;
            if (j < 0) continue;
            while (j > 7 && mf[j - 1] >= J->iso) j--;   /* the finder's reach: its profile starts 10 voxels in front of the mesh */
            if (j > 7) tv[nt++] = (float)(REACH(J) * (j - 1 + (J->iso - mf[j - 1]) / (mf[j] - mf[j - 1]) - 16));
        }
        qsort(tv, nt, sizeof *tv, fcmp);
        J->tfm = nt ? tv[nt / 2] : NAN;
        /* the sheet-side finder's reach: over the sampled columns whose sheet does not start within 2 voxels of the mesh, where the nearest
           above-iso sample behind the mesh lies; the reach is the 95th percentile of that distance (2 voxels, the old reach, when fewer
           than 20 such columns) */
        size_t nr = 0;
        for (size_t i = 0; i < nc; i++) {
            const float *v = L->v + i * 33;
            int k = -1;
            for (int t = 16; t < 33 && k < 0; t++) {
                const int u = J->side > 0 ? t : 32 - t, u0 = u > 0 ? u - 1 : u, u1 = u < 32 ? u + 1 : u;
                if (0.25 * v[u0] + 0.5 * v[u] + 0.25 * v[u1] >= J->iso) k = t - 16;
            }
            if (k > 2) tv[nr++] = (float)k;
        }
        qsort(tv, nr, sizeof *tv, fcmp);
        J->sreach = REACH(J) * (nr >= 20 ? (double)tv[nr * 95 / 100] : 2);   /* voxels: the profile's samples are K voxels apart */
        if (J->sideonly) printf("sheet-side finder: reach %.1f voxels behind the mesh (95th percentile over %zu of %zu sampled columns without a sheet within 2)\n",
                                J->sreach, nr, nc);
        /* the far cut: the segment's own gap distance. On the mean profile along du x dv (the gap side), the peak within 2 voxels of the
           mesh and the gap = the lowest point beyond it; where the peak stands clear of the gap (10 grey levels, the levels' own margin) a
           face farther in front of the mesh than the gap is another population (the next sheet's surface, a mesh off its sheet); where
           the profile has no clear gap there is no cut */
        int pi = 16, gi = -1;
        for (int t = 14; t <= 18; t++) if (mean[t] > mean[pi]) pi = t;
        for (int t = pi + 1; t < 33; t++) if (gi < 0 || mean[t] < mean[gi]) gi = t;
        J->tfar = gi > pi && (mean[pi] - mean[gi]) / nc > 10 ? -(double)REACH(J) * (gi - 16) : NAN;
        printf("sheet: face on the sheet's du x dv side; reference face t = %.2f voxels along -du x dv (median of %zu sampled columns' faces);"
               " (for the record); far cut: faces more than %.2f voxels in front of the mesh (the mean profile's gap) get no target\n", J->tfm, nt, -J->tfar);
        free(tv);
    }
    printf("mean CT profile over %zu columns, t = -16..16 x %d voxels along du x dv:", nc, REACH(J));
    for (int t = 0; t < 33; t++) printf(" %.0f", mean[t] / nc);
    printf("\npapyrus side %+d, air %.1f, papyrus %.1f, iso %.1f\n", J->side, J->air, J->pap, J->iso);
    free(a), free(p), free(L->v);
    if (J->meshface) J->side = 1;   /* the side is du x dv's; the levels are for the record */
    return !J->isofb && (J->meshface || J->pap > J->air + 10) ? 0 : -1;
}
static int levels(job *J)
{
    int64_t nm = 0;
    for (size_t i = 0; i < (size_t)J->W * J->H; i++) nm += J->msk[i] > 127;
    const int st = lstride(nm);
    lprof L = {};
    J->side = 1;
    for (int r = st / 2; r < J->H; r += st)
        for (int c = st / 2; c < J->W; c += st) lprof_col(J, r, c, &L);
    return lprof_finish(J, &L);
}

static float gk[13];
/* first upward iso crossing of the smoothed profile with 1 voxel below and 2 voxels above it, t in [-6.5, 19.5]; NAN if none. The search
   stops at mask voxels (0): the crossing, its checks and their smoothing support lie in the first unmasked run of the profile.
   *why: NF_MASK if the profile touches the mask, else for no face NF_DARK (the searched profile stays below iso), NF_BRIGHT (stays at or
   above iso) or NF_OTHER (crossings that fail the checks), else 0 */
/* sheet mode adds NF_FAR (the face farther in front of the mesh than the segment's mean gap) and NF_PLY (a second ply: a
   dip inside the run between the mesh and the face, deeper than a quarter of the prominence but not a contact); the why map also
   records NF_ERODED (the ink edge eroded away) and NF_NOMESH (no valid mesh point under a supervised px) */
/* NF_UNATT (the sheet-side finder): a face that does not connect to the anchors through steps of at most the step limit (sheet_post) */
/* NF_DISAGREE (net mode): the net's face and the CT finder's lie farther apart than the measured spread (net_post) */
enum { NF_MASK = 1, NF_DARK, NF_BRIGHT, NF_OTHER, NF_FAR, NF_PLY, NF_N, NF_ERODED = NF_N, NF_NOMESH, NF_UNATT, NF_DISAGREE, NF_CODES };
/* the search on samples t = c + K (-10 + 0.5 i): K = 1, c = 0 is the rule above. near < 0: the first crossing; else the crossing nearest
   sample `near` among samples i0..i1 */
static double face_scan(const job *J, const double P[3], const double N[3], int *why, double c, int K, int i0, int i1, int near)
{
    float raw[NS], g[NS];
    int lo = 0, hi = NS;
    for (int i = 0; i < NS; i++) {
        raw[i] = tri_at(J, P, N, c + K * (-10 + 0.5 * i));
        if (masked_at(J, P, N, c + K * (-10 + 0.5 * i))) {
            if (i == lo) lo++;
            else if (hi == NS) hi = i;
        }
    }
    *why = lo > 0 || hi < NS ? NF_MASK : 0;
    for (int i = 6; i < NS - 6; i++) {
        float s = 0;
        for (int k = 0; k < 13; k++) s += gk[k] * raw[i + k - 6];
        g[i] = s;
    }
    float iso = (float)J->iso, gmin = FLT_MAX, gmax = -FLT_MAX;
    double best = NAN;
    int bd = INT_MAX;
    i0 = i0 > lo + 8 ? i0 : lo + 8, i0 = i0 > 8 ? i0 : 8, i1 = i1 < hi - 10 ? i1 : hi - 10;
    for (int i = i0; i <= i1; i++) {
        if (g[i - 2] < iso && g[i - 1] < iso && g[i] >= iso && g[i + 1] >= iso && g[i + 2] >= iso && g[i + 3] >= iso) {
            const double t = c + K * (-10 + 0.5 * (i - 1) + 0.5 * (iso - g[i - 1]) / (g[i] - g[i - 1]));
            if (near < 0) return t;
            if (abs(i - near) < bd) bd = abs(i - near), best = t;
        }
        gmin = g[i] < gmin ? g[i] : gmin, gmax = g[i] > gmax ? g[i] : gmax;
    }
    if (!*why && fp_isnan(best)) *why = gmax < iso ? NF_DARK : gmin >= iso ? NF_BRIGHT : NF_OTHER;
    return best;
}
/* --reach K (a mesh made on another scan or coarser than this one: the face is up to K times as far from it): the same search on samples
   K times as far apart (t in [-6.5 K, 19.5 K], smoothing sigma K voxels, K voxels below and 2 K above), then the usual search within 2 K
   voxels of that crossing, the crossing nearest it; the coarse one where the fine search finds none */
static double find_face(const job *J, const double P[3], const double N[3], int *why)
{
    const int K = REACH(J);
    const double tc = face_scan(J, P, N, why, 0, K, 0, NS, -1);
    if (K == 1 || fp_isnan(tc)) return tc;
    int w2;
    const double tf = face_scan(J, P, N, &w2, tc, 1, 20 - 4 * K, 20 + 4 * K, 20);
    return fp_isnan(tf) ? tc : tf;
}

/* --face sheet (a scroll segment's own mesh, which runs inside a sheet with sheets on both sides, so there is no air side): the profile
   along +N (the mesh normal du x dv), sampled every half voxel as face_scan does, smoothed by [1 2 1] / 4 only (a 2-voxel sheet keeps its peak), against the scan's iso ((air + papyrus) / 2 from its
   ultra norm measurement, or the segment's own profile). The sheet is the run of the smoothed profile at or above iso that holds t = 0,
   or else the nearest one within 2 voxels of it, the sheet side (+t) first (the mesh lies on its own scan). Returns f = the
   run's upward crossing (the front face, along +N) and *tb = its downward crossing (the back face; f + 2 where the run merges into the
   next sheet). NAN when there is no such run (*why NF_DARK), no front face inside the profile (NF_BRIGHT, or NF_MASK at the mask), or
   a contact (a dip to within half the prominence above iso between the mesh and the face) with --contact none (NF_OTHER) */
/* wmax: how far from the mesh (samples, half voxels) the sheet run may start; sheetonly: on the sheet side (+t, behind the mesh) only;
   *jd: where the run starts (samples from the mesh, + = sheet side) */
static double sheet_face_w(const job *J, const double P[3], const double N[3], int *why, double *tb, int wmax, int sheetonly, int *jd)
{
    const int K = REACH(J), i0 = 20;   /* sample i0: t = 0 */
    float raw[NS], g[NS];
    int lo = 0, hi = NS;
    for (int i = 0; i < NS; i++) {
        raw[i] = tri_at(J, P, N, K * (-10 + 0.5 * i));
        if (masked_at(J, P, N, K * (-10 + 0.5 * i))) {
            if (i == lo) lo++;
            else if (hi == NS) hi = i;
        }
    }
    for (int i = 1; i < NS - 1; i++) g[i] = 0.25f * raw[i - 1] + 0.5f * raw[i] + 0.25f * raw[i + 1];   /* [1 2 1] / 4: a 2-voxel sheet keeps its peak */
    const int a = lo + 1 > 1 ? lo + 1 : 1, b = hi - 2 < NS - 2 ? hi - 2 : NS - 2;   /* g[i] defined on unmasked support for i in [a, b] */
    const float iso = (float)J->iso;
    *why = NF_DARK;
    int j = -1;
    for (int d = 0; d <= wmax && j < 0; d++)   /* at equal distance the sheet side (+t, behind the face) first */
        for (int sg = 1; sg >= (sheetonly ? 1 : -1) && j < 0; sg -= 2)
            if (i0 + sg * d >= a && i0 + sg * d <= b && g[i0 + sg * d] >= iso) j = i0 + sg * d;
    if (jd) *jd = j < 0 ? 0 : j - i0;
    if (j < 0) return NAN;
    int l = j, r = j;
    while (l - 1 >= a && g[l - 1] >= iso) l--;
    while (r + 1 <= b && g[r + 1] >= iso) r++;
    if (l - 1 < a) {   /* no front face inside the profile */
        *why = lo > 0 ? NF_MASK : NF_BRIGHT;
        return NAN;
    }
    /* a contact: a sample m between the front face and the mesh's run point j where the profile dips to within half of the prominence
       above iso of the lower of its two sides (g[m] <= iso + (min(max g[l..m], max g[m..j]) - iso) / 2): two sheets pressed together
       with no gap. The face beyond it would be the next sheet's. --contact none: no target (default); dip: the face at the dip nearest
       the mesh (the contact plane) */
    {
        float lmax[NS], rmax = g[j];
        for (int i = l; i <= j; i++) lmax[i] = i > l && lmax[i - 1] > g[i] ? lmax[i - 1] : g[i];
        for (int m = j - 1; m > l; m--) {
            rmax = g[m + 1] > rmax ? g[m + 1] : rmax;
            const float low = lmax[m - 1] < rmax ? lmax[m - 1] : rmax;
            if (g[m] <= iso + (low - iso) / 2) {
                if (!J->contact) { *why = NF_OTHER; return NAN; }
                *why = 0;
                *tb = K * (-10 + 0.5 * m) + 2;
                return K * (-10 + 0.5 * m);
            }
        }
        /* a second ply: a local minimum inside the run deeper than a quarter of the prominence of the lower side (but not a contact): the
           face beyond it may lie on a ply that is not the labelled sheet's */
        rmax = g[j];
        for (int m = j - 1; m > l; m--) {
            rmax = g[m + 1] > rmax ? g[m + 1] : rmax;
            const float low = lmax[m - 1] < rmax ? lmax[m - 1] : rmax;
            if (g[m] < g[m - 1] && g[m] <= g[m + 1] && g[m] <= low - (low - iso) / 4) { *why = NF_PLY; return NAN; }
        }
    }
    const double tf = K * (-10 + 0.5 * (l - 1) + 0.5 * (iso - g[l - 1]) / (g[l] - g[l - 1]));
    if (!fp_isnan(J->tfar) && tf < J->tfar) { *why = NF_FAR, *tb = tf; return NAN; }   /* *tb: the refused face, for the dropped-face map */
    *why = 0;
    /* the back face; where the run merges into the next sheet (not closed inside the profile) the band stops at f + 2: no deep negatives */
    *tb = r + 1 > b ? tf + 2 : K * (-10 + 0.5 * r + 0.5 * (g[r] - iso) / (g[r] - g[r + 1]));
    return tf;
}

/* the sheet-side finder's reach in sheet_face_w's samples: sreach is in voxels and the samples lie K / 2 voxels apart (before 2026-12-04
   this was 2 sreach, K times too far for K > 1; every segs11 build had K = 1) */
static int sheet_wmax(const job *J) { return (int)lrint(2 * J->sreach / REACH(J)); }

/* the old finder: the run within 2 voxels of the mesh on either side */
static double sheet_face(const job *J, const double P[3], const double N[3], int *why, double *tb) { return sheet_face_w(J, P, N, why, tb, 4, 0, nullptr); }   /* 4 = ANCHOR */

/* --face-source net:STORE (sheet-side finder only): the recto net's face of a column. The net's probability along the normal every 0.25
   voxel over the finder's measured window: from the far cut (the segment's gap distance in front of the mesh; the reach when there is no
   clear gap) to the sheet-side reach behind it. The peak: the local maximum with p >= 1/2 (the net's own decision level) nearest the
   segment's reference face, inside the window (not at its ends), refined by a parabola; *conf = its height in u8. The face: the CT half-rise nearest the peak (the
   net marks the recto surface; the CT says where in that neighbourhood the papyrus starts; distances x the reach K). NAN where there is no peak or no crossing. The face
   search's measured window is the CT finder's, so the two look for the same sheet */
static double net_face(const job *J, const double P[3], const double N[3], uint8_t *conf)
{
    const int K = REACH(J);
    const double t0 = fp_isnan(J->tfar) ? -J->sreach : J->tfar, t1 = J->sreach;
    enum { NMAX = 1024 };
    const int n = (int)((t1 - t0) * 4) + 1;
    *conf = 0;
    if (n < 3 || n > NMAX) return NAN;
    float pr[NMAX];
    for (int i = 0; i < n; i++) pr[i] = tri_b(J, J->net, P[0] + (t0 + 0.25 * i) * N[0], P[1] + (t0 + 0.25 * i) * N[1], P[2] + (t0 + 0.25 * i) * N[2]);
    /* the peak nearest the segment's reference face (tfm, the median CT face; the mesh where there is none): the window holds the
       rectos of the sheets behind too */
    const double tr = fp_isnan(J->tfm) ? 0 : J->tfm;
    int k = -1;
    for (int i = 1; i < n - 1; i++)
        if (pr[i] >= 127.5f && pr[i] >= pr[i - 1] && pr[i] > pr[i + 1] && (k < 0 || fabs(t0 + 0.25 * i - tr) < fabs(t0 + 0.25 * k - tr))) k = i;
    if (k < 0) return NAN;
    *conf = (uint8_t)lrintf(pr[k] > 255 ? 255 : pr[k]);
    const float den = pr[k - 1] - 2 * pr[k] + pr[k + 1];
    double d = den != 0 ? 0.5 * (pr[k - 1] - pr[k + 1]) / den : 0;
    d = d < -1 ? -1 : d > 1 ? 1 : d;
    const double tp = t0 + 0.25 * (k + d);
    /* the CT about the peak, samples every 0.25 voxel (papyrus at +t): hi = its maximum from 1 voxel toward air to 3 into the papyrus,
       lo = its minimum 3 to 6 voxels toward air, iso = (hi + lo) / 2; the face = the upward crossing of iso (going +t) nearest the peak
       within 3 voxels either way (a peak may sit a voxel or two into the gap or into the sheet) */
    const int w1 = 4 * K, w3 = 12 * K, w6 = 24 * K;
    float hi = -FLT_MAX, lo = FLT_MAX, ct[2 * 12 * 8 + 2];
    if (w3 > 12 * 8) return NAN;
    for (int j = -w1; j <= w3; j++) { const float v = tri_at(J, P, N, tp + 0.25 * j); hi = v > hi ? v : hi; }
    for (int j = w3; j <= w6; j++) { const float v = tri_at(J, P, N, tp - 0.25 * j); lo = v < lo ? v : lo; }
    if (masked_at(J, P, N, tp - 0.25 * w6) || !(hi > lo)) return NAN;
    const float iso = (hi + lo) / 2;
    for (int j = -w3; j <= w3; j++) ct[j + w3] = tri_at(J, P, N, tp + 0.25 * j);
    double best = NAN;
    for (int j = -w3; j < w3; j++)
        if (ct[j + w3] < iso && ct[j + w3 + 1] >= iso) {
            const double t = tp + 0.25 * j + 0.25 * (iso - ct[j + w3]) / (ct[j + w3 + 1] - ct[j + w3]);
            if (fp_isnan(best) || fabs(t - tp) < fabs(best - tp)) best = t;
        }
    return best;
}

static _Atomic uint16_t *wchunk(job *J, size_t ci)
{
    _Atomic uint16_t *p = atomic_load(&J->work[ci]);
    if (p) return p;
    _Atomic uint16_t *q = malloc(sizeof(uint16_t) * CH * CH * CH);
    memset((void *)q, 0xFF, sizeof(uint16_t) * CH * CH * CH);
    if (atomic_compare_exchange_strong(&J->work[ci], &p, q)) return q;
    free((void *)q);
    return p;
}

/* one labelled canvas px: its face, then the band samples every 0.25 voxel along the normal; each voxel keeps the sample nearest its
   centre, with the depth of the centre itself projected on that column's normal */
/* the band of a column with face tf and back face tb: every 0.25 voxel along the normal, each voxel keeping the sample nearest its centre */
static void band_write(const job *J, const double P[3], const double N[3], double tf, double tb, int ink)
{
    for (int k = J->blo; k < J->bhi && k * 0.25 <= tb - tf; k++) {   /* sheet: not past the sheet's back face */
        double t = tf + k * 0.25, d2 = 0, dn = 0;
        int64_t v[3];
        int in = 1;
        for (int d = 0; d < 3; d++) {
            double q = P[d] + t * N[d];
            const int64_t vl = (int64_t)floor(q + 0.5);
            v[d] = vl + J->wo[d];
            in &= v[d] >= 0 && v[d] < J->bn[d];
            d2 += (vl - q) * (vl - q), dn += (vl - q) * N[d];
        }
        if (!in) continue;
        long dep = LABEL_DEP0 + lround(k + 4 * dn);
        dep = dep < 1 ? 1 : dep > 255 ? 255 : dep;
        /* d2 <= 0.75 in 7 bits (126 at most; 0.006 voxel^2 steps): the ink bit only breaks ties of that size, not of 0.05 voxel^2 (rev2-label 8:
           at 4 bits, many voxels between an ink and a no-ink column tied and went to no ink) */
        uint16_t w = (uint16_t)((int)(d2 * 169) << 9 | ink << 8 | (int)dep);
        _Atomic uint16_t *ch = wchunk((job *)J, (size_t)(((v[0] / CH) * J->nc[1] + v[1] / CH) * J->nc[2] + v[2] / CH));
        _Atomic uint16_t *e = &ch[((v[0] % CH) * CH + v[1] % CH) * CH + v[2] % CH];
        uint16_t o = atomic_load_explicit(e, memory_order_relaxed);
        while (w < o && !atomic_compare_exchange_weak_explicit(e, &o, w, memory_order_relaxed, memory_order_relaxed));
    }
}

/* one labelled canvas px: its face, then the band samples every 0.25 voxel along the normal; each voxel keeps the sample nearest its
   centre, with the depth of the centre itself projected on that column's normal. The sheet-side finder splits this in two passes:
   pass 1 finds and keeps the face (no band), sheet_post refuses the unattached ones, pass 2 writes the bands of the faces kept */
static void column(const job *J, int r, int c, rowstat *S)
{
    size_t i = (size_t)r * J->W + c;
    double P[3], N[3], a;
    if (J->msk[i] <= 127) return;
    if (pn(J, r, c, P, N, &a)) {
        if (J->why && J->pass != 2) J->why[i] = NF_NOMESH;
        return;
    }
    int ink = J->lab[i] > 127;
    const double zf = 8 * (P[0] + J->wo[0]) / J->bn[0];
    const int zb = zf < 0 ? 0 : zf > 7 ? 7 : (int)zf;
    if (J->sideonly && J->pass == 2) {
        if (fp_isnan(J->face[i])) {   /* net mode: the no-face reasons are known only now (net_post may have rescued or refused a face) */
            if (J->net ? J->why[i] < NF_CODES : J->why[i] == NF_UNATT) S->wpx[J->why[i]] += a, S->zb[zb][1] += a;
            return;
        }
        S->nf++, S->fpx += a, S->fink += ink * a;
        if (J->src) S->srcmm[J->src[i]] += a;
        band_write(J, P, N, J->face[i], J->face[i] + J->bth[i] / 4.0, ink);
        return;
    }
    S->n++, S->px += a, S->ink += ink * a, S->zb[zb][0] += a;
    int why = NF_MASK, jd = 0;
    double tb = INFINITY;
    double tf = J->meshface ? (masked_at(J, P, N, 0) ? NAN : 0)
              : J->sheet && J->sideonly ? sheet_face_w(J, P, N, &why, &tb, sheet_wmax(J), 1, &jd)
              : J->sheet ? sheet_face(J, P, N, &why, &tb) : find_face(J, P, N, &why);
    if (J->net) J->netf[i] = (float)net_face(J, P, N, &J->netc[i]);
    if (fp_isnan(tf)) {
        if (!J->net) S->wpx[why] += a, S->zb[zb][1] += a;   /* net mode: counted in pass 2 */
        S->wpx[0] += (why == NF_MASK && masked_at(J, P, N, 0)) * a;
        if (J->why) J->why[i] = (uint8_t)why;
        if (J->dropf && why == NF_FAR) J->dropf[i] = (float)tb;
        return;
    }
    J->face[i] = (float)tf;
    if (J->sideonly) {   /* pass 1: keep the face for sheet_post and pass 2 */
        const double th = 4 * (tb - tf);
        J->jdm[i] = (int8_t)(jd > 127 ? 127 : jd), J->bth[i] = (uint8_t)(th < 0 ? 0 : th > 255 ? 255 : lrint(th));
        return;
    }
    S->nf++, S->fpx += a, S->fink += ink * a;
    band_write(J, P, N, tf, tb, ink);
}
static void row(int r, void *u)
{
    job *J = u;
    for (int c = 0; c < J->W; c++) J->face[(size_t)r * J->W + c] = NAN, column(J, r, c, &J->rs[r]);
}
static void row2(int r, void *u)   /* the sheet-side finder's pass 2: the faces are kept */
{
    job *J = u;
    for (int c = 0; c < J->W; c++) column(J, r, c, &J->rs[r]);
}

/* the sheet-side finder's continuity check, between its passes. Anchors: faces whose run starts within ANCHOR samples behind the mesh: a
   sample is K / 2 voxels (K = the reach, 8.64 um / voxel size), so 2 K voxels = 2 voxels at 8.64 um = 17.3 um at every voxel size, the old
   finder's reach (sheet_face: wmax 4 samples), on the sheet side only (rev2-label 3: jdm is in samples, not voxels; test_sheetreach K 4). Step limit S: the 99th percentile of |face - face of the 4-neighbour| over adjacent anchors
   (measured per sample; histogram of 0.01 voxel bins). A face that is not an anchor is kept if a chain of 4-neighbour faces with steps of at
   most S joins it to an anchor (raster sweeps forward and backward until nothing changes); the others get no target (NF_UNATT).
   Returns S; *na / *nk / *nr: anchors, faces joined, faces refused */
enum { ANCHOR = 4 };   /* samples (K / 2 voxels each) */
static double sheet_post(job *J, int64_t *na, int64_t *nk, int64_t *nr)
{
    const int W = J->W, H = J->H;
    enum { NBIN = 2000 };   /* 0.01 voxel bins to 20 voxels */
    int64_t hist[NBIN + 1] = {0}, nh = 0;
    uint8_t *acc = calloc((size_t)W * H, 1);
    *na = *nk = *nr = 0;
    for (size_t i = 0; i < (size_t)W * H; i++)
        if (!fp_isnan(J->face[i]) && J->jdm[i] <= ANCHOR) acc[i] = 1, (*na)++;
    for (int r = 0; r < H; r++)
        for (int c = 0; c < W; c++) {
            const size_t i = (size_t)r * W + c;
            if (!acc[i]) continue;
            for (int q = 0; q < 2; q++) {
                const size_t j = q ? i + W : i + 1;
                if ((q ? r + 1 >= H : c + 1 >= W) || !acc[j]) continue;
                const double d = fabs(J->face[i] - J->face[j]);
                hist[d >= 20 ? NBIN : (int)(d * 100)]++, nh++;
            }
        }
    double S = 2;   /* without anchor pairs: the old reach */
    if (nh >= 100) {
        int64_t cum = 0;
        int k = 0;
        for (; k < NBIN && (cum += hist[k]) < nh * 99 / 100; k++) {}
        S = (k + 1) * 0.01;
    }
    for (int changed = 1, sweep = 0; changed; sweep++) {
        changed = 0;
        for (size_t n = 0; n < (size_t)W * H; n++) {
            const size_t i = sweep & 1 ? (size_t)W * H - 1 - n : n;
            if (acc[i] || fp_isnan(J->face[i])) continue;
            const int r = (int)(i / W), c = (int)(i % W);
            const size_t nb[4] = {c > 0 ? i - 1 : i, c + 1 < W ? i + 1 : i, r > 0 ? i - W : i, r + 1 < H ? i + W : i};
            for (int q = 0; q < 4; q++)
                if (nb[q] != i && acc[nb[q]] && fabs(J->face[i] - J->face[nb[q]]) <= S) { acc[i] = 2, changed = 1, (*nk)++; break; }
        }
    }
    for (size_t i = 0; i < (size_t)W * H; i++)
        if (!acc[i] && !fp_isnan(J->face[i])) {
            if (J->dropf) J->dropf[i] = J->face[i];
            J->face[i] = NAN, J->why[i] = NF_UNATT, (*nr)++;
        }
    free(acc);
    J->step = S;
    return S;
}

/* net mode, between pass 1 and the continuity check: the net's faces against the CT finder's. Offset and spread are measured on the
   anchors (CT faces whose run starts within 2 voxels behind the mesh, the most reliable CT faces) where the net has a face too: noff = the
   median of net - CT, nspread = the end of the peak of |net - CT - noff| about 0 (below). Then per
   supervised px: both faces and |net - CT - noff| <= nspread: the net's face (source 2; back face as the CT run's); both and farther apart:
   no target (NF_DISAGREE; the net's face in the dropped-face map); the net's only: the net's face (source 3), back face at f + 2 (no deep
   negatives without a measured back face), not an anchor (the continuity check must join it to one); the CT's only: the CT face (source 1).
   Fewer than 100 anchor pairs: the net is not used (every face the CT's). Returns the pairs */
static int64_t net_post(job *J)
{
    const size_t np = (size_t)J->W * J->H;
    enum { NBIN = 4000 };   /* 0.01 voxel bins, +-20 voxels */
    int64_t *h = calloc(NBIN + 1, sizeof *h), nh = 0;
    for (size_t i = 0; i < np; i++)
        if (!fp_isnan(J->face[i]) && J->jdm[i] <= ANCHOR && !fp_isnan(J->netf[i])) {
            const double d = J->netf[i] - J->face[i];
            h[d <= -20 ? 0 : d >= 20 ? NBIN : (int)((d + 20) * 100)]++, nh++;
        }
    if (nh < 100) {
        printf("net faces: %lld anchor pairs (< 100): not used\n", (long long)nh);
        for (size_t i = 0; i < np; i++) J->src[i] = !fp_isnan(J->face[i]);
        J->noff = J->nspread = NAN;
        free(h);
        return nh;
    }
    int64_t c = 0;
    int k = 0;
    for (; k < NBIN && (c += h[k]) < (nh + 1) / 2; k++) {}
    J->noff = (k + 0.5) * 0.01 - 20;
    memset(h, 0, (NBIN + 1) * sizeof *h);
    for (size_t i = 0; i < np; i++)
        if (!fp_isnan(J->face[i]) && J->jdm[i] <= ANCHOR && !fp_isnan(J->netf[i])) {
            const double d = fabs(J->netf[i] - J->face[i] - J->noff);
            h[d >= 40 ? NBIN : (int)(d * 100)]++;
        }
    /* the spread: where the histogram of |net - CT - noff| in bins of K / 4 voxels stops falling (the first bin no fuller than the next):
       the faces on the same sheet sit in the peak at 0, the ones on other sheets in the floor past it (w044 on the 9.362 scan: half the
       anchor pairs within 0.25 voxel, the floor about 0.2 % a bin from 2.25 voxels on, the next sheet's bump at 4-5 voxels) */
    const int bw = 25 * REACH(J);
    k = 0;
    for (int64_t cur = -1;; k++) {
        int64_t sb = 0;
        for (int q = k * bw; q < (k + 1) * bw && q < NBIN; q++) sb += h[q];
        if (cur >= 0 && sb >= cur) break;
        cur = sb;
        if ((k + 1) * bw >= NBIN) { k++; break; }
    }
    J->nspread = k * bw * 0.01;   /* the upper edge of the last falling bin */
    free(h);
    int64_t n[4] = {0}, ndis = 0;
    for (size_t i = 0; i < np; i++) {
        J->src[i] = 0;
        if (J->msk[i] <= 127) continue;
        const float ct = J->face[i], nt = J->netf[i];
        if (fp_isnan(nt)) { J->src[i] = !fp_isnan(ct); n[J->src[i]]++; continue; }
        if (!fp_isnan(ct)) {
            if (fabs(nt - ct - J->noff) <= J->nspread) {
                const double tb = ct + J->bth[i] / 4.0 - nt, th = 4 * tb;
                J->face[i] = nt, J->bth[i] = (uint8_t)(th < 0 ? 0 : th > 255 ? 255 : lrint(th)), J->src[i] = 2, n[2]++;
            } else {
                if (J->dropf) J->dropf[i] = nt;
                J->face[i] = NAN, J->why[i] = NF_DISAGREE, ndis++;
            }
            continue;
        }
        if (J->why[i] == NF_MASK) { n[0]++; continue; }   /* the CT reaches the mask: the half-rise there is not the papyrus's */
        J->face[i] = nt, J->bth[i] = 8, J->jdm[i] = 127, J->src[i] = 3, J->why[i] = 0, n[3]++;
    }
    printf("net faces: %lld anchor pairs; net - CT median %+.2f voxels, spread (where the histogram of |difference - median| stops falling) %.2f; px: CT only %lld,"
           " net + CT agree %lld, net only %lld, disagree (no target) %lld, neither %lld\n", (long long)nh, J->noff, J->nspread, (long long)n[1],
           (long long)n[2], (long long)n[3], (long long)ndis, (long long)n[0]);
    return nh;
}

static uint16_t work_at(const job *J, int64_t z, int64_t y, int64_t x)
{
    _Atomic uint16_t *ch = J->work[((z / CH) * J->nc[1] + y / CH) * J->nc[2] + x / CH];
    return ch ? ch[((z % CH) * CH + y % CH) * CH + x % CH] : NONE;
}

static int build(job *J)
{
    for (int k = 0; k < 13; k++) gk[k] = (float)exp(-(k - 6) * (k - 6) / 8.0);
    float gs = 0;
    for (int k = 0; k < 13; k++) gs += gk[k];
    for (int k = 0; k < 13; k++) gk[k] /= gs;
    for (int d = 0; d < 3; d++) J->wo[d] = 0, J->bn[d] = J->n[d];
    if (!J->bhi) J->blo = BLO, J->bhi = BHI;
    if (levels(J)) return -1;
    for (int d = 0; d < 3; d++) J->nc[d] = (J->n[d] + CH - 1) / CH;
    J->work = calloc(J->nc[0] * J->nc[1] * J->nc[2], sizeof *J->work);
    J->face = malloc(sizeof(float) * J->W * J->H);
    J->why = J->sheet ? calloc((size_t)J->W * J->H, 1) : nullptr;
    J->jdm = J->sheet && J->sideonly ? calloc((size_t)J->W * J->H, 1) : nullptr;
    J->dropf = J->sheet && J->sideonly && J->wantdrop ? malloc(sizeof(float) * J->W * J->H) : nullptr;
    for (size_t q = 0; J->dropf && q < (size_t)J->W * J->H; q++) J->dropf[q] = NAN;
    J->bth = J->sheet && J->sideonly ? calloc((size_t)J->W * J->H, 1) : nullptr;
    J->netf = J->net ? malloc(sizeof(float) * J->W * J->H) : nullptr;
    for (size_t q = 0; J->netf && q < (size_t)J->W * J->H; q++) J->netf[q] = NAN;
    J->netc = J->net ? calloc((size_t)J->W * J->H, 1) : nullptr;
    J->src = J->net ? calloc((size_t)J->W * J->H, 1) : nullptr;
    J->rs = calloc(J->H, sizeof *J->rs);
    J->pass = 1;
    par(J->H, row, J);
    if (J->sheet && J->sideonly) {
        int64_t na, nk, nr;
        if (J->net) net_post(J);
        const double S = sheet_post(J, &na, &nk, &nr);
        printf("sheet-side finder: step limit %.2f voxels; anchors %lld, joined %lld, refused %lld\n", S, (long long)na, (long long)nk, (long long)nr);
        J->pass = 2;
        par(J->H, row2, J);
    }
    return 0;
}
static void unbuild(job *J)
{
    for (int64_t i = 0; i < J->nc[0] * J->nc[1] * J->nc[2]; i++) free((void *)J->work[i]);
    free(J->work), free(J->face), free(J->why), free(J->jdm), free(J->bth), free(J->dropf), free(J->rs), free(J->netf), free(J->netc), free(J->src);
}

/* ---- overlays ---- */
static void pchunk(FILE *f, const char *type, const uint8_t *d, uint32_t n)
{
    uint8_t h[8] = {n >> 24, n >> 16, n >> 8, n, type[0], type[1], type[2], type[3]};
    uint32_t c = (uint32_t)crc32(crc32(0, h + 4, 4), d, n);
    uint8_t cb[4] = {c >> 24, c >> 16, c >> 8, c};
    fwrite(h, 1, 8, f), fwrite(d, 1, n, f), fwrite(cb, 1, 4, f);
}
static int png_rgb(const char *path, const uint8_t *px, int w, int h)
{
    size_t rl = (size_t)w * 3 + 1;
    uint8_t *raw = malloc(rl * h), ih[13] = {w >> 24, w >> 16, w >> 8, w, h >> 24, h >> 16, h >> 8, h, 8, 2, 0, 0, 0};
    for (int y = 0; y < h; y++) raw[y * rl] = 0, memcpy(raw + y * rl + 1, px + (size_t)y * w * 3, (size_t)w * 3);
    uLongf zn = compressBound(rl * h);
    uint8_t *z = malloc(zn);
    FILE *f = fopen(path, "wb");
    int bad = !f || compress2(z, &zn, raw, rl * h, 6) != Z_OK;
    if (!bad) {
        fwrite("\x89PNG\r\n\x1a\n", 1, 8, f);
        pchunk(f, "IHDR", ih, 13), pchunk(f, "IDAT", z, (uint32_t)zn), pchunk(f, "IEND", nullptr, 0);
    }
    bad |= f && fclose(f);
    free(raw), free(z);
    return bad ? -1 : 0;
}
static uint8_t gray(double v)
{
    double g = 1.5 * v;
    return (uint8_t)(g < 0 ? 0 : g > 255 ? 255 : g);
}
typedef struct { job *J; uint8_t *img; int w; } rjob;
static void render_row(int i, void *u)
{
    rjob *R = u;
    const job *J = R->J;
    for (int j = 0; j < R->w; j++) {
        int r = 4 * i + 2 < J->H ? 4 * i + 2 : J->H - 1, c = 4 * j + 2 < J->W ? 4 * j + 2 : J->W - 1;
        size_t k = (size_t)r * J->W + c;
        uint8_t *o = R->img + ((size_t)i * R->w + j) * 3;
        double P[3], N[3], a;
        if (pn(J, r, c, P, N, &a)) continue;
        double t0 = fp_isnan(J->face[k]) ? 0 : J->face[k], s = 0;
        for (int q = 1; q <= 4; q++) s += tri_at(J, P, N, t0 + 0.5 * q);
        uint8_t g = gray(s / 4);
        if (J->msk[k] > 127 && fp_isnan(J->face[k])) o[0] = o[1] = g / 2, o[2] = (uint8_t)(g / 2 + 100);
        else o[0] = o[1] = o[2] = g;
    }
}
/* slab render along the found face (+0.5 .. +2 voxels; mesh t = 0 where no face) at 4 canvas px per px: label mask outline yellow,
   no face tinted blue, ink label edges red */
static int render_slab(job *J, const char *path, uint8_t *img)   /* img: rendered already (the tiled pass), or nullptr */
{
    int w = J->W / 4, h = J->H / 4;
    rjob R = {J, img ? img : calloc((size_t)w * h * 3, 1), w};
    if (!img) par(h, render_row, &R);
    uint8_t *ink = malloc((size_t)w * h), *msk = malloc((size_t)w * h);
    for (int i = 0; i < h; i++)
        for (int j = 0; j < w; j++) {
            size_t k = (size_t)(4 * i + 2 < J->H ? 4 * i + 2 : J->H - 1) * J->W + (4 * j + 2 < J->W ? 4 * j + 2 : J->W - 1);
            msk[(size_t)i * w + j] = J->msk[k] > 127;
            ink[(size_t)i * w + j] = J->lab[k] > 127 && msk[(size_t)i * w + j];
        }
#define EDGE(m) (m[k] && (!i || !m[k - w] || i == h - 1 || !m[k + w] || !j || !m[k - 1] || j == w - 1 || !m[k + 1]))
    for (int i = 0; i < h; i++)
        for (int j = 0; j < w; j++) {
            size_t k = (size_t)i * w + j;
            if (EDGE(msk)) R.img[k * 3] = R.img[k * 3 + 1] = 255, R.img[k * 3 + 2] = 0;
            else if (EDGE(ink)) R.img[k * 3] = 255, R.img[k * 3 + 1] = R.img[k * 3 + 2] = 0;
        }
#undef EDGE
    int rc = png_rgb(path, R.img, w, h);
    free(R.img), free(ink), free(msk);
    return rc;
}
/* slice ax at a through the box, and a 320 px crop around (ca, cb) at 2x: CT gray; written band blue-tinted; [-1, +2] voxels from the
   face red (ink) or green (no ink) */
static int slice(const job *J, int ax, int64_t at, int64_t ca, int64_t cb, const char *base, char tag)
{
    int A = ax ? 0 : 1, B = ax == 2 ? 1 : 2;
    int64_t h = J->n[A], w = J->n[B];
    uint8_t *img = malloc((size_t)w * h * 3);
    for (int64_t i = 0; i < h; i++)
        for (int64_t j = 0; j < w; j++) {
            int64_t v[3];
            v[ax] = at, v[A] = i, v[B] = j;
            uint8_t g = gray(J->ct[(v[0] * J->n[1] + v[1]) * J->n[2] + v[2]]), *o = img + (i * w + j) * 3;
            uint16_t s = work_at(J, v[0], v[1], v[2]);
            int q = (s & 255) - LABEL_DEP0;
            o[0] = o[1] = o[2] = g;
            if (s != NONE) o[2] = (uint8_t)(g * 3 / 4 + 64), o[0] = o[1] = (uint8_t)(g * 3 / 4);
            if (s != NONE && q >= -4 && q <= 8) o[0] = s >> 8 & 1 ? 255 : g / 3, o[1] = s >> 8 & 1 ? g / 3 : 255, o[2] = g / 3;
        }
    char p[4200];
    snprintf(p, sizeof p, "%s_%c.png", base, tag);
    int rc = png_rgb(p, img, (int)w, (int)h);
    enum { CS = 320 };
    uint8_t *cr = calloc(CS * CS * 12, 1);
    for (int i = 0; i < 2 * CS; i++)
        for (int j = 0; j < 2 * CS; j++) {
            int64_t y = ca - CS / 2 + i / 2, x = cb - CS / 2 + j / 2;
            if (y >= 0 && y < h && x >= 0 && x < w) memcpy(cr + ((size_t)i * 2 * CS + j) * 3, img + (y * w + x) * 3, 3);
        }
    snprintf(p, sizeof p, "%s_%cc.png", base, tag);
    rc |= png_rgb(p, cr, 2 * CS, 2 * CS);
    free(img), free(cr);
    return rc;
}
/* slices through the found face at the densest ink (64 x 64 level-2 window) */
static int slices(const job *J, const char *base)
{
    int w = J->W / 4, h = J->H / 4, W = 64, bi = -1, bj = -1;
    int64_t best = -1, *I = calloc((size_t)(w + 1) * (h + 1), sizeof *I);
    for (int i = 0; i < h; i++)
        for (int j = 0; j < w; j++) {
            size_t k = (size_t)(4 * i + 2) * J->W + 4 * j + 2;
            I[(size_t)(i + 1) * (w + 1) + j + 1] = (J->lab[k] > 127 && !fp_isnan(J->face[k])) + I[(size_t)i * (w + 1) + j + 1] +
                                                   I[(size_t)(i + 1) * (w + 1) + j] - I[(size_t)i * (w + 1) + j];
        }
    for (int i = 0; i + W <= h; i++)
        for (int j = 0; j + W <= w; j++) {
            int64_t s = I[(size_t)(i + W) * (w + 1) + j + W] - I[(size_t)i * (w + 1) + j + W] - I[(size_t)(i + W) * (w + 1) + j] + I[(size_t)i * (w + 1) + j];
            if (s > best && !fp_isnan(J->face[(size_t)(4 * (i + W / 2) + 2) * J->W + 4 * (j + W / 2) + 2])) best = s, bi = i + W / 2, bj = j + W / 2;
        }
    free(I);
    int64_t v[3] = {J->n[0] / 2, J->n[1] / 2, J->n[2] / 2};
    double P[3], N[3], a;
    if (bi >= 0 && !pn(J, 4 * bi + 2, 4 * bj + 2, P, N, &a)) {
        double t = J->face[(size_t)(4 * bi + 2) * J->W + 4 * bj + 2] + 1;
        for (int d = 0; d < 3; d++) v[d] = (int64_t)floor(P[d] + t * N[d] + 0.5);
    }
    printf("slices through box voxel (%ld, %ld, %ld)\n", v[0], v[1], v[2]);
    return slice(J, 0, v[0], v[1], v[2], base, 'z') | slice(J, 1, v[1], v[0], v[2], base, 'y') | slice(J, 2, v[2], v[0], v[1], base, 'x');
}

/* ---- the tiled pass (a sample whose CT box does not fit in RAM: --ct-link) ----
   The same columns, faces and band as build(), with the CT read per tile: a tile is a TS^3 cube of the box plus the margin M = MARGIN x reach
   on every side (clipped to the box), which holds every sample a column whose mesh point lies in the cube reads or writes (face search
   -10 .. +24 reach-scaled voxels, band to +24 below a face at most +19.5 reach). So each column sees exactly the CT it would see in the whole
   box and the work is the same, up to the order of the atomic minima, which does not change their result. Tiles run a z row at a time; after
   a row, the work chunks no later column can reach are written (sparse: chunks the band never touched stay absent, reading as ink 0 and dep
   0 = unlabelled) and freed, so RAM holds a few chunk rows of band, not the box. TS = 512: the read amplification (1 + 2M / TS)^3 is 1.6 at
   M = 48, and a tile buffer is 225 MB a thread */
enum { TS = 512 };
typedef struct {
    job *J;
    zarr *z, *zi, *zd, *zn;   /* zn: the net store (net mode), read per tile with the CT */
    int64_t M, ts, nt[3], tz, *start, nb, ni;   /* ts: the tile side (TS) */
    uint32_t *col;
    uint8_t *img;
    int iw, ih, cz;
    atomic_int fail;
    pthread_mutex_t mu;
} tjob;
static void tile_box(const tjob *X, int64_t t, job *L)   /* the local job of tile t: its CT box (with margin, clipped) */
{
    const job *J = X->J;
    const int64_t tc[3] = {t / (X->nt[1] * X->nt[2]), t / X->nt[2] % X->nt[1], t % X->nt[2]};
    *L = *J;
    for (int d = 0; d < 3; d++) {
        int64_t a = tc[d] * X->ts - X->M, b = (tc[d] + 1) * X->ts + X->M;
        a = a < 0 ? 0 : a, b = b > J->n[d] ? J->n[d] : b;
        L->lo[d] = J->lo[d] + a, L->n[d] = b - a, L->wo[d] = a, L->bn[d] = J->n[d];
    }
}
static uint8_t *tile_read(tjob *X, job *L)
{
    uint8_t *b = malloc((size_t)L->n[0] * L->n[1] * L->n[2]);
    if (!b || zarr_read(X->z, L->lo, L->n, b)) {
        free(b);
        X->fail = 1;
        return nullptr;
    }
    L->ct = b;
    if (X->zn) {
        uint8_t *nb = malloc((size_t)L->n[0] * L->n[1] * L->n[2]);
        if (!nb || zarr_read(X->zn, L->lo, L->n, nb)) {
            free(nb), free(b);
            X->fail = 1;
            return nullptr;
        }
        L->net = nb;
    }
    return b;
}
static void rs_add(rowstat *a, const rowstat *b)
{
    a->px += b->px, a->ink += b->ink, a->fpx += b->fpx, a->fink += b->fink, a->n += b->n, a->nf += b->nf;
    for (int k = 0; k < NF_CODES; k++) a->wpx[k] += b->wpx[k];
    for (int k = 0; k < 8; k++) a->zb[k][0] += b->zb[k][0], a->zb[k][1] += b->zb[k][1];
    for (int k = 0; k < 4; k++) a->srcmm[k] += b->srcmm[k];
}
static void tile_run(int k, void *u)
{
    tjob *X = u;
    const int64_t t = X->tz * X->nt[1] * X->nt[2] + k;
    if (X->start[t] == X->start[t + 1] || X->fail) return;
    job L;
    tile_box(X, t, &L);
    const int p2 = L.sideonly && L.pass == 2;
    if (!p2 && !tile_read(X, &L)) return;
    rowstat S = {0};
    for (int64_t q = X->start[t]; q < X->start[t + 1]; q++) {
        const int r = (int)(X->col[q] / (uint32_t)L.W), c = (int)(X->col[q] % (uint32_t)L.W);
        column(&L, r, c, &S);
        if (p2 || r % 4 != 2 || c % 4 != 2 || r / 4 >= X->ih || c / 4 >= X->iw) continue;   /* the slab overlay's px (render_row) */
        double P[3], N[3], a;
        if (pn(&L, r, c, P, N, &a)) continue;
        const size_t i = (size_t)r * L.W + c;
        double t0 = fp_isnan(L.face[i]) ? 0 : L.face[i], g = 0;
        for (int s = 1; s <= 4; s++) g += tri_at(&L, P, N, t0 + 0.5 * s);
        uint8_t v = gray(g / 4), *o = X->img + ((size_t)(r / 4) * X->iw + c / 4) * 3;
        if (fp_isnan(L.face[i])) o[0] = o[1] = v / 2, o[2] = (uint8_t)(v / 2 + 100);
        else o[0] = o[1] = o[2] = v;
    }
    if (!p2) free((void *)L.ct), free((void *)L.net);
    pthread_mutex_lock(&X->mu);
    rs_add(&X->J->rs[0], &S);
    pthread_mutex_unlock(&X->mu);
}
static void flush_chunk(int k, void *u)   /* work chunk (cz, k) into ink and dep, then freed */
{
    tjob *X = u;
    job *J = X->J;
    const size_t ci = (size_t)X->cz * J->nc[1] * J->nc[2] + k;
    _Atomic uint16_t *ch = atomic_load(&J->work[ci]);
    if (!ch) return;
    const int64_t o[3] = {(int64_t)X->cz * CH, k / J->nc[2] * CH, k % J->nc[2] * CH};
    int64_t m[3], nb = 0, ni = 0;
    for (int d = 0; d < 3; d++) m[d] = J->n[d] - o[d] < CH ? J->n[d] - o[d] : CH;
    uint8_t *bi = malloc((size_t)m[0] * m[1] * m[2]), *bd = malloc((size_t)m[0] * m[1] * m[2]);
    for (int64_t z = 0; z < m[0]; z++)
        for (int64_t y = 0; y < m[1]; y++)
            for (int64_t x = 0; x < m[2]; x++) {
                const uint16_t s = ch[(z * CH + y) * CH + x];
                const size_t q = (size_t)(z * m[1] + y) * m[2] + x;
                bi[q] = s == NONE ? LABEL_UNK : s >> 8 & 1 ? LABEL_INK : LABEL_NO, bd[q] = s == NONE ? 0 : (uint8_t)s;
                nb += s != NONE, ni += s != NONE && s >> 8 & 1;
            }
    const int bad = zarr_write(X->zi, o, m, bi) || zarr_write(X->zd, o, m, bd);
    free(bi), free(bd), free((void *)ch);
    atomic_store(&J->work[ci], nullptr);
    pthread_mutex_lock(&X->mu);
    X->nb += nb, X->ni += ni, X->fail |= bad;
    pthread_mutex_unlock(&X->mu);
}
/* columns by the tile of their mesh point (counting sort) into X->start / X->col; the papyrus side is not known yet, and P does not depend
   on it (side set to 1). Returns the number of columns */
static int64_t tile_cols(tjob *X)
{
    job *J = X->J;
    if ((uint64_t)J->W * (uint64_t)J->H > UINT32_MAX) {   /* columns are stored as u32 r W + c (rev2-label 10) */
        fprintf(stderr, "label: canvas %d x %d has more than 2^32 px: too large for the tiled pass's column index\n", J->W, J->H);
        X->fail = 1;
        X->start = calloc(X->nt[0] * X->nt[1] * X->nt[2] + 1, sizeof *X->start);
        return 0;
    }
    const int64_t nt = X->nt[0] * X->nt[1] * X->nt[2];
    J->side = 1;
    X->start = calloc(nt + 1, sizeof *X->start);
    int64_t ncol = 0;
    for (int pass = 0; pass < 2; pass++) {
        if (pass) {
            for (int64_t t = 0; t < nt; t++) X->start[t + 1] += X->start[t];
            X->col = malloc((size_t)(ncol ? ncol : 1) * sizeof *X->col);
        }
        int64_t *fillp = pass ? calloc(nt, sizeof *fillp) : nullptr;
        for (int r = 0; r < J->H; r++)
            for (int c = 0; c < J->W; c++) {
                double P[3], N[3], a;
                if (J->msk[(size_t)r * J->W + c] <= 127 || pn(J, r, c, P, N, &a)) continue;
                int64_t t = 0;
                for (int d = 0; d < 3; d++) {
                    int64_t q = (int64_t)floor(P[d] / X->ts);
                    t = t * X->nt[d] + (q < 0 ? 0 : q >= X->nt[d] ? X->nt[d] - 1 : q);
                }
                if (!pass) X->start[t + 1]++, ncol++;
                else X->col[X->start[t] + fillp[t]++] = (uint32_t)((size_t)r * J->W + c);
            }
        free(fillp);
    }
    return ncol;
}
static int64_t tile_ne(const tjob *X)   /* non-empty tiles */
{
    int64_t ne = 0;
    for (int64_t t = 0; t < X->nt[0] * X->nt[1] * X->nt[2]; t++) ne += X->start[t + 1] > X->start[t];
    return ne;
}
/* levels: the subsample of levels() taken in up to 16 non-empty tiles spread evenly through the list, so the CT is not read twice
   over (16: places enough that one wet or dark patch does not set the medians, at 16 tile reads). Returns how many; *nm: their columns */
static int64_t tile_pick(const tjob *X, int64_t pick[16], int64_t *nm)
{
    const int64_t nt = X->nt[0] * X->nt[1] * X->nt[2], ne = tile_ne(X);
    int64_t np = 0;
    *nm = 0;
    for (int64_t t = 0, e = 0; t < nt && np < 16; t++)
        if (X->start[t + 1] > X->start[t] && e++ * 16 >= np * ne) pick[np++] = t, *nm += X->start[t + 1] - X->start[t];
    return np;
}
/* the tiled pass over J (box lo / n, canvas, mesh set; no CT in RAM), reading z, writing zi / zd; the slab overlay into *img (W/4 x H/4 rgb) */
static int build_tiled(job *J, zarr *z, zarr *zn, zarr *zi, zarr *zd, int64_t ts, uint8_t **img, int64_t *nb, int64_t *ni)
{
    for (int k = 0; k < 13; k++) gk[k] = (float)exp(-(k - 6) * (k - 6) / 8.0);
    float gs = 0;
    for (int k = 0; k < 13; k++) gs += gk[k];
    for (int k = 0; k < 13; k++) gk[k] /= gs;
    tjob X = {.J = J, .z = z, .zn = zn, .zi = zi, .zd = zd, .ts = ts, .M = (int64_t)MARGIN * REACH(J), .iw = J->W / 4, .ih = J->H / 4, .mu = PTHREAD_MUTEX_INITIALIZER};
    for (int d = 0; d < 3; d++) X.nt[d] = (J->n[d] + ts - 1) / ts, J->wo[d] = 0, J->bn[d] = J->n[d], J->nc[d] = (J->n[d] + CH - 1) / CH;
    const int64_t nt = X.nt[0] * X.nt[1] * X.nt[2];
    if (!J->bhi) J->blo = BLO, J->bhi = BHI;
    J->net = zn ? (const uint8_t *)"" : nullptr;   /* net mode on (the tiles carry their own net box) */
    const int64_t ncol = tile_cols(&X), ne = tile_ne(&X);
    if (X.fail) {
        free(X.start), free(X.col);
        return -1;
    }
    printf("tiled pass: %lld labelled columns in %lld of %lld tiles of %lld^3 (+%lld margin)\n", (long long)ncol, (long long)ne, (long long)nt, (long long)ts,
           (long long)X.M);
    int64_t pick[16], nm = 0;
    const int64_t np = tile_pick(&X, pick, &nm);
    const int st = lstride(nm);
    lprof Lp = {};
    for (int64_t i = 0; i < np && !X.fail; i++) {
        job L;
        tile_box(&X, pick[i], &L);
        if (!tile_read(&X, &L)) break;
        for (int64_t q = X.start[pick[i]]; q < X.start[pick[i] + 1]; q++) {
            const int r = (int)(X.col[q] / (uint32_t)L.W), c = (int)(X.col[q] % (uint32_t)L.W);
            if (r % st == st / 2 && c % st == st / 2) lprof_col(&L, r, c, &Lp);
        }
        free((void *)L.ct), free((void *)L.net);
    }
    if (X.fail || lprof_finish(J, &Lp)) {
        free(X.start), free(X.col);
        return -1;
    }
    J->work = calloc(J->nc[0] * J->nc[1] * J->nc[2], sizeof *J->work);
    J->face = malloc(sizeof(float) * J->W * J->H);
    J->why = J->sheet ? calloc((size_t)J->W * J->H, 1) : nullptr;
    J->jdm = J->sheet && J->sideonly ? calloc((size_t)J->W * J->H, 1) : nullptr;
    J->dropf = J->sheet && J->sideonly && J->wantdrop ? malloc(sizeof(float) * J->W * J->H) : nullptr;
    for (size_t q = 0; J->dropf && q < (size_t)J->W * J->H; q++) J->dropf[q] = NAN;
    J->bth = J->sheet && J->sideonly ? calloc((size_t)J->W * J->H, 1) : nullptr;
    J->netf = J->net ? malloc(sizeof(float) * J->W * J->H) : nullptr;
    for (size_t q = 0; J->netf && q < (size_t)J->W * J->H; q++) J->netf[q] = NAN;
    J->netc = J->net ? calloc((size_t)J->W * J->H, 1) : nullptr;
    J->src = J->net ? calloc((size_t)J->W * J->H, 1) : nullptr;
    for (size_t i = 0; i < (size_t)J->W * J->H; i++) J->face[i] = NAN;
    J->rs = calloc(J->H, sizeof *J->rs);
    X.img = *img = calloc((size_t)X.iw * X.ih * 3 + 1, 1);
    J->pass = 1;
    if (J->sheet && J->sideonly) {   /* pass 1: the faces of every tile, then the continuity check; the bands follow in pass 2 */
        for (X.tz = 0; X.tz < X.nt[0] && !X.fail; X.tz++) par((int)(X.nt[1] * X.nt[2]), tile_run, &X);
        int64_t na, nk, nr;
        if (J->net && !X.fail) net_post(J);
        const double S = sheet_post(J, &na, &nk, &nr);
        printf("sheet-side finder: step limit %.2f voxels; anchors %lld, joined %lld, refused %lld\n", S, (long long)na, (long long)nk, (long long)nr);
        J->pass = 2;
    }
    int cz = 0;
    for (X.tz = 0; X.tz < X.nt[0] && !X.fail; X.tz++) {
        par((int)(X.nt[1] * X.nt[2]), tile_run, &X);
        /* columns of later rows write at z >= (tz + 1) TS - M - 1 */
        const int64_t done = X.tz + 1 == X.nt[0] ? J->n[0] + CH : (X.tz + 1) * ts - X.M - 1;
        for (; cz < J->nc[0] && (cz + 1) * (int64_t)CH <= done && !X.fail; cz++) X.cz = cz, par((int)(J->nc[1] * J->nc[2]), flush_chunk, &X);
    }
    free(X.start), free(X.col);
    int64_t late = 0;   /* a chunk written to after its row was flushed: the reach bound above would be wrong */
    for (int64_t i = 0; i < J->nc[0] * J->nc[1] * J->nc[2]; i++) late += atomic_load(&J->work[i]) != nullptr;
    if (late) fprintf(stderr, "label: %lld work chunks touched after their row was written (bug)\n", (long long)late), X.fail = 1;
    *nb = X.nb, *ni = X.ni;
    return X.fail ? -1 : 0;
}

/* ---- ultra label ---- */
static float *read_f32(const char *dir, char k, int *w, int *h)
{
    char p[4200];
    snprintf(p, sizeof p, "%s/%c.tif", dir, k);
    tiff *t = tiff_open_file(p);
    tiff_page pi;
    float *g = nullptr;
    if (t && !tiff_page_info(t, 0, &pi) && pi.bits == 32 && pi.fmt == 3 && pi.spp == 1) {
        g = malloc((size_t)pi.w * pi.h * 4), *w = pi.w, *h = pi.h;
        if (tiff_read_page(t, 0, g)) free(g), g = nullptr;
    }
    if (t) tiff_close(t);
    if (!g) fprintf(stderr, "label: cannot read %s\n", p);
    return g;
}
static uint8_t *read_u8(const char *p, int w, int h)
{
    tiff *t = tiff_open_file(p);
    tiff_page pi;
    uint8_t *g = nullptr;
    if (t && !tiff_page_info(t, 0, &pi) && pi.bits == 8 && pi.spp == 1 && pi.w == w && pi.h == h) {
        g = malloc((size_t)w * h);
        if (tiff_read_page(t, 0, g)) free(g), g = nullptr;
    }
    if (t) tiff_close(t);
    if (!g) fprintf(stderr, "label: cannot read %s as a %d x %d u8 image\n", p, w, h);
    return g;
}
/* a canvas: a u8 TIFF of w x h, or a 2-D zarr array (a published label set's inklabels / supervision / validation: the group's level K,
   or the array itself), whose shape sets *w, *h (both must agree with an earlier canvas: *w > 0 on entry is checked) */
static int is_tif(const char *p)
{
    const size_t n = strlen(p);
    return (n >= 4 && !strcmp(p + n - 4, ".tif")) || (n >= 5 && !strcmp(p + n - 5, ".tiff"));
}
/* a zarr canvas of level K of a label set on a mesh of gw x gh nodes, scale s (a node step is 1 / s px of level 0): its size must be the
   mesh's level-0 canvas ((g - 1) / s + 1 px) over 2^K. The published sets are 5-10 px larger (segs11: all 46); the next level would be
   half or twice, so a size within 10 % of the expectation is the right level, anything else a canvas of another pixel size (rev2-label 10) */
static int canvas_fits(int gw, int gh, double s, int K, int W, int H)
{
    const double ew = ((gw - 1) / s + 1) / (1 << K), eh = ((gh - 1) / s + 1) / (1 << K);
    return W > 0.9 * ew && W < 1.1 * ew && H > 0.9 * eh && H < 1.1 * eh;
}
static int test_canvasfit(void)
{
    /* PHerc1667 w018: mesh 4905 x 2119 nodes, scale 0.05, canvas level 1 49050 x 21190 (the published set's) */
    const int ok = canvas_fits(4905, 2119, 0.05, 1, 49050, 21190), lvl0 = canvas_fits(4905, 2119, 0.05, 1, 98100, 42380), lvl2 = canvas_fits(4905, 2119, 0.05, 1, 24525, 10595);
    printf("  canvasfit: level 1 canvas %s, a level-0 canvas %s, a level-2 canvas %s\n", ok ? "fits" : "REFUSED", lvl0 ? "FITS" : "refused", lvl2 ? "FITS" : "refused");
    return !ok || lvl0 || lvl2;
}
ULTRA_TEST(canvasfit);
static uint8_t *read_canvas(const char *p, int K, int *w, int *h)
{
    if (is_tif(p)) return read_u8(p, *w, *h);
    char a[4200];
    json *g = zarr_attrs(p);
    const int grp = g && json_get(g, "ome") != nullptr;   /* an OME multiscales group: its level K */
    json_free(g);
    snprintf(a, sizeof a, grp ? "%s/%d" : "%s", p, K);
    zarr *z = zarr_open(a, nullptr, 0);
    const int64_t *sh = z ? zarr_shape(z) : nullptr;
    uint8_t *b = nullptr;
    if (sh && sh[0] == 1 && sh[1] < INT_MAX && sh[2] < INT_MAX && (*w <= 0 || (sh[2] == *w && sh[1] == *h))) {
        *w = (int)sh[2], *h = (int)sh[1];
        b = malloc((size_t)sh[1] * sh[2]);
        if (zarr_read(z, (int64_t[3]){0, 0, 0}, sh, b)) free(b), b = nullptr;
    }
    zarr_close(z);
    if (!b) fprintf(stderr, "label: cannot read %s as a 2-D u8 canvas%s\n", a, *w > 0 ? " of the label's size" : "");
    return b;
}
static void read_line(const char *p, char *out, size_t cap)
{
    FILE *f = fopen(p, "r");
    out[0] = 0;
    if (f && fgets(out, (int)cap, f)) out[strcspn(out, "\r\n")] = 0;
    if (f) fclose(f);
}
/* the commit of the checkout the executable was built in (<repo>/build/ultra), "unknown" if not found */
static void commit(char *out, size_t cap)
{
    char e[4096], p[4400], h[512];
    ssize_t n = readlink("/proc/self/exe", e, sizeof e - 1);
    snprintf(out, cap, "unknown");
    if (n <= 0) return;
    e[n] = 0;
    for (int k = 0; k < 2; k++)
        if (strrchr(e, '/')) *strrchr(e, '/') = 0;
    snprintf(p, sizeof p, "%s/.git/HEAD", e);
    read_line(p, h, sizeof h);
    if (!strncmp(h, "ref: ", 5)) snprintf(p, sizeof p, "%s/.git/%s", e, h + 5), read_line(p, h, sizeof h);
    if (strlen(h) == 40) snprintf(out, cap, "%s", h);
}

typedef struct { const job *J; int64_t cz, nz; uint8_t *bi, *bd; } wjob;
static void write_chunk(int c, void *u)   /* chunk (cz, c) of the work into the slab buffers */
{
    wjob *S = u;
    const job *J = S->J;
    int64_t y0 = c / J->nc[2] * CH, x0 = c % J->nc[2] * CH;
    int64_t ny = J->n[1] - y0 < CH ? J->n[1] - y0 : CH, nx = J->n[2] - x0 < CH ? J->n[2] - x0 : CH;
    _Atomic uint16_t *ch = J->work[S->cz * J->nc[1] * J->nc[2] + c];
    for (int64_t z = 0; z < S->nz; z++)
        for (int64_t y = 0; y < ny; y++)
            for (int64_t x = 0; x < nx; x++) {
                uint16_t s = ch ? ch[(z * CH + y) * CH + x] : NONE;
                size_t k = ((size_t)z * J->n[1] + y0 + y) * J->n[2] + x0 + x;
                S->bi[k] = s == NONE ? LABEL_UNK : s >> 8 & 1 ? LABEL_INK : LABEL_NO;
                S->bd[k] = s == NONE ? 0 : (uint8_t)s;
            }
}
static int write_labels(const job *J, zarr *zi, zarr *zd)
{
    size_t sl = (size_t)CH * J->n[1] * J->n[2];
    wjob S = {J, 0, 0, malloc(sl), malloc(sl)};
    int rc = 0;
    for (; !rc && S.cz < J->nc[0]; S.cz++) {
        S.nz = J->n[0] - S.cz * CH < CH ? J->n[0] - S.cz * CH : CH;
        par((int)(J->nc[1] * J->nc[2]), write_chunk, &S);
        int64_t lo[3] = {S.cz * CH, 0, 0}, n[3] = {S.nz, J->n[1], J->n[2]};
        rc = zarr_write(zi, lo, n, S.bi) || zarr_write(zd, lo, n, S.bd);
    }
    free(S.bi), free(S.bd);
    return rc;
}

static int target_of(const char *normp, const char *source, norm_scan *ns);
static int set_target(const char *sp, const char *normp, const norm_scan *ns);
/* square erosion of the ink canvas (lab > 127) by r px under the mask: a labelled ink px whose (2r+1)^2 neighbourhood is not all ink
   gets mask 0. Returns how many were dropped */
/* both: the no-ink side too (since 2026-12-04, rev2-label 8): a labelled no-ink px whose neighbourhood holds ink gets mask 0 as well, so the
   label's edge (registration error about a voxel) is left out on both sides instead of only shrinking the ink; both 0: ink only (the
   segs11 builds, for labcheck). A px keeps its target when every px of its (2r+1)^2 square is of its class; outside the canvas counts as
   no ink (the ink rule as it was), so the canvas edge erodes ink, not no ink */
static int64_t erode_ink(const uint8_t *lab, uint8_t *msk, int W, int H, int r, int both)
{
    uint8_t *h = malloc((size_t)W * H);
    int64_t n = 0;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            const int c = lab[(size_t)y * W + x] > 127;
            int all = 1;
            for (int d = -r; d <= r && all; d++) all = x + d >= 0 && x + d < W ? (lab[(size_t)y * W + x + d] > 127) == c : !c;
            h[(size_t)y * W + x] = (uint8_t)all;
        }
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            const size_t i = (size_t)y * W + x;
            const int c = lab[i] > 127;
            if ((!c && !both) || msk[i] <= 127) continue;
            int all = 1;
            for (int d = -r; d <= r && all; d++) all = y + d >= 0 && y + d < H ? h[(size_t)(y + d) * W + x] && (lab[(size_t)(y + d) * W + x] > 127) == c : !c;
            if (!all) msk[i] = 1, n++;   /* 1: eroded (no target, as 0), for the why map */
        }
    free(h);
    return n;
}
static int test_erode(void)
{
    uint8_t lab[49] = {0}, msk[49];
    memset(msk, 255, sizeof msk);
    for (int y = 1; y < 6; y++)
        for (int x = 1; x < 6; x++) lab[y * 7 + x] = 255;   /* a 5 x 5 ink square in a 7 x 7 canvas */
    const int64_t n = erode_ink(lab, msk, 7, 7, 1, 0);
    int kept = 0, bad = 0;
    for (int i = 0; i < 49; i++) kept += lab[i] > 127 && msk[i] > 127, bad |= lab[i] <= 127 && msk[i] <= 127;
    printf("  erode: 25 ink px, %lld dropped, %d kept (the 3 x 3 core); non-ink untouched: %s\n", (long long)n, kept, bad ? "NO" : "yes");
    bad |= n != 16 || kept != 9;
    /* both sides, the ink square in the middle of a 9 x 9 canvas: ink keeps its 3 x 3 core (16 dropped); no-ink loses the ring of 24 px touching
       the square (5 x 5 grown by 1 is 7 x 7, minus 25) and keeps the other 32 (the canvas edge is no ink boundary) */
    uint8_t l9[81] = {0}, m9[81];
    memset(m9, 255, sizeof m9);
    for (int y = 2; y < 7; y++)
        for (int x = 2; x < 7; x++) l9[y * 9 + x] = 255;
    const int64_t n9 = erode_ink(l9, m9, 9, 9, 1, 1);
    int ki = 0, kn = 0;
    for (int i = 0; i < 81; i++) ki += l9[i] > 127 && m9[i] > 127, kn += l9[i] <= 127 && m9[i] > 127;
    printf("  erode both sides: %lld dropped (want 16 + 24), ink kept %d (want 9), no-ink kept %d (want 32)\n", (long long)n9, ki, kn);
    /* a 11 x 11 canvas: 96 no-ink px, the 24 touching the square dropped */
    uint8_t l11[121] = {0}, m11[121];
    memset(m11, 255, sizeof m11);
    for (int y = 3; y < 8; y++)
        for (int x = 3; x < 8; x++) l11[y * 11 + x] = 255;
    erode_ink(l11, m11, 11, 11, 1, 1);
    int kn11 = 0;
    for (int i = 0; i < 121; i++) kn11 += l11[i] <= 127 && m11[i] > 127;
    printf("  erode both sides, 11 x 11: no-ink kept %d (want 72)\n", kn11);
    return bad || n9 != 40 || ki != 9 || kn != 32 || kn11 != 72;
}
ULTRA_TEST(erode);

/* sheet_face on planar layers along z (CT 45 background, 120 sheet, iso 75; the search runs along +z from the mesh point z = 32):
   a thin sheet in front of the mesh, a thick sheet the mesh sits at the back of, two touching sheets (a dip above iso), no sheet near */
static void sheet_case(uint8_t *ct, int B, const double (*lay)[3], int nl)   /* layers {z0, z1, value}: value on z in [z0, z1) */
{
    for (int z = 0; z < B; z++) {
        int v = 45;
        for (int k = 0; k < nl; k++) if (z >= 32 + lay[k][0] && z < 32 + lay[k][1]) v = (int)lay[k][2];
        memset(ct + (size_t)z * B * B, v, (size_t)B * B);
    }
}
static int test_sheetface(void)
{
    enum { B = 64 };
    uint8_t *ct = malloc((size_t)B * B * B);
    job J = {.ct = ct, .n = {B, B, B}, .sheet = 1, .iso = 75, .reach = 1, .tfm = NAN, .tfar = NAN};
    const double P[3] = {32, 32, 32}, N[3] = {1, 0, 0};
    struct { const char *name; double lay[2][3]; int nl, contact, why; double tf, tfar; } c[] = {
        {"thin sheet 1.5 voxels behind the mesh", {{1.5, 3.5, 120}}, 1, 0, 0, 1.4, NAN},
        {"thick sheet, mesh at its back", {{-4, 2, 120}}, 1, 0, 0, -4.6, NAN},
        {"two sheets touching, mesh in the nearer", {{-6, 2, 120}, {-4, -2, 85}}, 2, 0, NF_OTHER, NAN, NAN},
        {"the same, --contact dip", {{-6, 2, 120}, {-4, -2, 85}}, 2, 1, 0, -3.0, NAN},
        {"no sheet within 2 voxels", {{4, 6, 120}}, 1, 0, NF_DARK, NAN, NAN},
        {"thick sheet, face beyond the segment's p95", {{-4, 2, 120}}, 1, 0, NF_FAR, NAN, -3},
        {"a second ply (dip to 103, not a contact)", {{-6, 2, 120}, {-4, -2, 103}}, 2, 0, NF_PLY, NAN, NAN},
    };
    int bad = 0;
    for (size_t k = 0; k < sizeof c / sizeof *c; k++) {
        sheet_case(ct, B, (const double (*)[3])c[k].lay, c[k].nl);
        J.contact = c[k].contact, J.tfar = c[k].tfar;
        int why = -1;
        double tb = 0;
        const double tf = sheet_face(&J, P, N, &why, &tb);
        /* a layer from voxel z0 of 120 against 45 crosses iso 75 at z0 - 0.6 (trilinear between voxel centres); the dip of 85 lies at -3 */
        const int ok = why == c[k].why && (fp_isnan(c[k].tf) ? fp_isnan(tf) : fabs(tf - c[k].tf) <= 0.5);
        printf("  sheetface: %-40s tf %6.2f why %d (want %s%.2f, why %d) %s\n", c[k].name, tf, why, fp_isnan(c[k].tf) ? "none " : "", c[k].tf, c[k].why,
               ok ? "ok" : "WRONG");
        bad |= !ok;
    }
    free(ct);
    return bad;
}
ULTRA_TEST(sheetface);

/* the sheet-side finder on planar layers (the same set-up as sheetface): it never takes a sheet in front of the mesh (the verso of the
   sheet in front), takes one behind the mesh up to its reach and no farther */
static int test_sheetside(void)
{
    enum { B = 64 };
    uint8_t *ct = malloc((size_t)B * B * B);
    job J = {.ct = ct, .n = {B, B, B}, .sheet = 1, .iso = 75, .reach = 1, .tfm = NAN, .tfar = NAN};
    const double P[3] = {32, 32, 32}, N[3] = {1, 0, 0};
    struct { const char *name; double lay[3]; int wmax, why; double tf; } c[] = {
        {"a sheet 1.5 voxels in front only", {-3.5, -1.5, 120}, 16, NF_DARK, NAN},
        {"a sheet 5 voxels behind, reach 8", {5, 7, 120}, 16, 0, 4.4},
        {"the same, reach 2", {5, 7, 120}, 4, NF_DARK, NAN},
    };
    int bad = 0;
    for (size_t k = 0; k < sizeof c / sizeof *c; k++) {
        sheet_case(ct, B, (const double (*)[3])&c[k].lay, 1);
        int why = -1, jd = -1;
        double tb = 0;
        const double tf = sheet_face_w(&J, P, N, &why, &tb, c[k].wmax, 1, &jd);
        const int ok = why == c[k].why && (fp_isnan(c[k].tf) ? fp_isnan(tf) : fabs(tf - c[k].tf) <= 0.5);
        printf("  sheetside: %-36s tf %6.2f why %d run start %d samples %s\n", c[k].name, tf, why, jd, ok ? "ok" : "WRONG");
        bad |= !ok;
    }
    free(ct);
    return bad;
}
ULTRA_TEST(sheetside);

/* the sheet-side finder at K = 4 (a 2.16 um level: samples 2 voxels apart): its reach is sreach voxels, not K sreach. Measured reach
   sreach = 8 voxels; a sheet 6 voxels behind the mesh is found, one 20 voxels behind is not (before the fix, wmax = 2 sreach samples
   reached 32 voxels and took it) */
static int test_sheetreach(void)
{
    enum { B = 160 };
    uint8_t *ct = malloc((size_t)B * B * B);
    job J = {.ct = ct, .n = {B, B, B}, .sheet = 1, .iso = 75, .reach = 4, .sreach = 8, .tfm = NAN, .tfar = NAN};
    const double P[3] = {48, 80, 80}, N[3] = {1, 0, 0};
    /* jd (the run's start) is in samples of K / 2 = 2 voxels: a sheet 6 voxels behind starts at sample 3, an anchor (<= ANCHOR, 8 voxels =
       2 voxels at 8.64 um); one 10 voxels behind (reach 16) at sample 5, found but no anchor */
    struct { const char *name; double z0, z1, sr; int why; double tf; int jd; } c[] = {
        {"a sheet 6 voxels behind, reach 8", 6, 14, 8, 0, 5.4, 3},
        {"a sheet 20 voxels behind, reach 8", 20, 28, 8, NF_DARK, NAN, 0},
        {"a sheet 10 voxels behind, reach 16", 10, 18, 16, 0, 9.4, 5},
    };
    int bad = sheet_wmax(&J) != 4;
    for (size_t k = 0; k < sizeof c / sizeof *c; k++) {
        for (int z = 0; z < B; z++) memset(ct + (size_t)z * B * B, z >= 48 + c[k].z0 && z < 48 + c[k].z1 ? 120 : 45, (size_t)B * B);
        int why = -1, jd = -1;
        double tb = 0;
        J.sreach = c[k].sr;
        const double tf = sheet_face_w(&J, P, N, &why, &tb, sheet_wmax(&J), 1, &jd);
        const int ok = why == c[k].why && (fp_isnan(c[k].tf) ? fp_isnan(tf) : fabs(tf - c[k].tf) <= 1.0) && jd == c[k].jd;
        printf("  sheetreach K 4: %-36s wmax %d samples, tf %6.2f why %d jd %d (%s) %s\n", c[k].name, sheet_wmax(&J), tf, why, jd,
               fp_isnan(tf) ? "no face" : jd <= ANCHOR ? "anchor" : "no anchor", ok ? "ok" : "WRONG");
        bad |= !ok;
    }
    free(ct);
    return bad;
}
ULTRA_TEST(sheetreach);

/* the sheet iso of lprof_finish: a profile with a clear peak at the mesh gives the local iso (peak + gap) / 2; a ramp with no local maximum
   within 2 voxels is refused (isofb, rc -1); --iso VALUE gives that iso and --iso bulk the bulk iso, neither refused */
static int test_sheetiso(void)
{
    int bad = 0;
    for (int cs = 0; cs < 4; cs++) {
        lprof L = {};
        L.cap = L.nc = 40, L.v = malloc(L.cap * 33 * sizeof *L.v);
        for (size_t i = 0; i < L.nc; i++)
            for (int t = -16; t <= 16; t++)   /* case 0: a sheet peak 120 at t = 0 over a gap of 50; cases 1, 2: a ramp, no local maximum near t = 0 */
                L.v[i * 33 + t + 16] = cs ? (float)(50 + 2 * (16 - t)) : (float)(t >= -1 && t <= 1 ? 120 : abs(t) <= 3 ? 85 : 50);
        job J = {.sheet = 1, .air = 40, .pap = 160, .reach = 1, .isoset = cs == 2 ? 77 : 0, .bulkiso = cs == 3};
        const int rc = lprof_finish(&J, &L);
        const double want = cs == 0 ? 85 : cs == 2 ? 77 : 100;
        const int ok = (rc != 0) == (cs == 1) && fabs(J.iso - want) < 1e-6 && J.isofb == (cs == 1);
        printf("  sheetiso: %-28s iso %.2f rc %d fallback %d (want %.2f, rc %d) %s\n", (const char *[]){"clear peak", "no peak: refused", "--iso 77", "--iso bulk"}[cs],
               J.iso, rc, J.isofb, want, cs == 1 ? -1 : 0, ok ? "ok" : "WRONG");
        bad |= !ok;
    }
    return bad;
}
ULTRA_TEST(sheetiso);

/* sheet_post: anchors (runs starting within 2 voxels of the mesh) in rows 0-1 with steps of 0.001 voxel, so the measured step limit is
   about 0.01; row 2's faces join the anchors where they differ by 0.005 (columns 0-29) and are refused where they jump by 4 (30-59);
   a lone face in row 3 that jumps against its neighbour is refused */
static int test_sheetpost(void)
{
    enum { W = 60, H = 4 };
    float face[W * H];
    int8_t jdm[W * H] = {0};
    uint8_t why[W * H] = {0};
    for (int i = 0; i < W * H; i++) face[i] = NAN;
    for (int r = 0; r < 2; r++)
        for (int c = 0; c < W; c++) face[r * W + c] = 1 + 0.001f * c;
    for (int c = 0; c < W; c++) face[2 * W + c] = c < 30 ? 1 + 0.001f * c + 0.005f : 5, jdm[2 * W + c] = 10;
    face[3 * W + W - 1] = 1, jdm[3 * W + W - 1] = 10;
    job J = {.W = W, .H = H, .face = face, .jdm = jdm, .why = why};
    int64_t na, nk, nr;
    const double S = sheet_post(&J, &na, &nk, &nr);
    int bad = na != 2 * W || nk != 30 || nr != 31 || S > 0.02;
    for (int c = 0; c < W; c++) bad |= c < 30 ? fp_isnan(face[2 * W + c]) : !fp_isnan(face[2 * W + c]) || why[2 * W + c] != NF_UNATT;
    bad |= !fp_isnan(face[3 * W + W - 1]) || why[3 * W + W - 1] != NF_UNATT;
    printf("  sheetpost: step limit %.3f, anchors %lld, joined %lld, refused %lld (want 120, 30, 31)\n", S, (long long)na, (long long)nk, (long long)nr);
    return bad;
}
ULTRA_TEST(sheetpost);

/* net_face on planar layers (the sheetface set-up) with a net box of Gaussian peaks (sigma 1 voxel, height 255 x h) along z: the face is
   the CT half-rise nearest the chosen peak, the peak the one nearest the reference face; a peak below p = 1/2 gives none. A layer of 120
   from voxel 34 against 45 crosses the half-rise 82.5 at t = 1.5 (trilinear between voxel centres 33 and 34) */
static void net_case(uint8_t *nb, int B, const double (*pk)[2], int np)   /* peaks {z, height}, z from the centre 32 */
{
    for (int z = 0; z < B; z++) {
        double v = 0;
        for (int k = 0; k < np; k++) v = fmax(v, 255 * pk[k][1] * exp(-0.5 * (z - 32 - pk[k][0]) * (z - 32 - pk[k][0])));
        memset(nb + (size_t)z * B * B, (int)lrint(v), (size_t)B * B);
    }
}
static int test_netface(void)
{
    enum { B = 64 };
    uint8_t *ct = malloc((size_t)B * B * B), *nb = malloc((size_t)B * B * B);
    job J = {.ct = ct, .net = nb, .n = {B, B, B}, .sheet = 1, .iso = 75, .reach = 1, .tfm = 1, .tfar = NAN, .sreach = 10};
    const double P[3] = {32, 32, 32}, N[3] = {1, 0, 0};
    struct { const char *name; double lay[2][3]; int nl; double pk[2][2]; int np; double tf; } c[] = {
        {"one sheet, the net peak on its face", {{1.5, 3.5, 120}}, 1, {{1, 1}}, 1, 1.5},
        {"the net peak 1.5 voxels into the gap", {{1.5, 3.5, 120}}, 1, {{-0.5, 1}}, 1, 1.5},
        {"the net peak below p = 1/2", {{1.5, 3.5, 120}}, 1, {{1, 0.4}}, 1, NAN},
        {"two sheets, peaks on both: the nearer", {{1.5, 3.5, 120}, {7.5, 9.5, 120}}, 2, {{1, 0.9}, {7, 1}}, 2, 1.5},
    };
    int bad = 0;
    for (size_t k = 0; k < sizeof c / sizeof *c; k++) {
        sheet_case(ct, B, (const double (*)[3])c[k].lay, c[k].nl);
        net_case(nb, B, (const double (*)[2])c[k].pk, c[k].np);
        uint8_t conf = 0;
        const double tf = net_face(&J, P, N, &conf);
        const int ok = fp_isnan(c[k].tf) ? fp_isnan(tf) : fabs(tf - c[k].tf) <= 0.3;
        printf("  netface: %-40s tf %6.2f peak %3d (want %s%.2f) %s\n", c[k].name, tf, conf, fp_isnan(c[k].tf) ? "none " : "", c[k].tf, ok ? "ok" : "WRONG");
        bad |= !ok;
    }
    free(ct), free(nb);
    return bad;
}
ULTRA_TEST(netface);

/* net_post: anchors in rows 0-1 whose net faces lie 0.00-0.19 voxel from the CT's (offset about 0.1, spread 0.5 where the histogram stops
   falling); row 2 (not anchors): columns 0-19 agree (0.3), 20-39 disagree (3 voxels: no target), 40-59 have no CT face (the net's, src 3) */
static int test_netpost(void)
{
    enum { W = 60, H = 3 };
    float face[W * H], netf[W * H];
    int8_t jdm[W * H] = {0};
    uint8_t why[W * H] = {0}, bth[W * H], src[W * H] = {0}, msk[W * H];
    memset(bth, 12, sizeof bth), memset(msk, 255, sizeof msk);
    for (int r = 0; r < 2; r++)
        for (int c = 0; c < W; c++) face[r * W + c] = 1, netf[r * W + c] = 1 + 0.01f * (c % 20);
    for (int c = 0; c < W; c++) {
        const int i = 2 * W + c;
        jdm[i] = 10, face[i] = c < 40 ? 2 : NAN, netf[i] = c < 20 ? 2.3f : c < 40 ? 5 : 2.5f, why[i] = c < 40 ? 0 : NF_DARK;
    }
    job J = {.W = W, .H = H, .face = face, .netf = netf, .jdm = jdm, .why = why, .bth = bth, .src = src, .msk = msk, .reach = 1};
    const int64_t np = net_post(&J);
    int bad = np != 2 * W || fabs(J.noff - 0.1) > 0.02 || fabs(J.nspread - 0.5) > 1e-9;
    for (int c = 0; c < W; c++) {
        const int i = 2 * W + c;
        bad |= c < 20 ? src[i] != 2 || fabsf(face[i] - 2.3f) > 1e-6f || bth[i] != 11
             : c < 40 ? src[i] != 0 || !fp_isnan(face[i]) || why[i] != NF_DISAGREE
                      : src[i] != 3 || fabsf(face[i] - 2.5f) > 1e-6f || jdm[i] != 127 || bth[i] != 8 || why[i] != 0;
    }
    for (int c = 0; c < 2 * W; c++) bad |= src[c] != 2;
    printf("  netpost: %lld anchor pairs, offset %.2f, spread %.2f (want 120, 0.10, 0.50) %s\n", (long long)np, J.noff, J.nspread, bad ? "WRONG" : "ok");
    return bad;
}
ULTRA_TEST(netpost);

/* --hold A and / or --zhold Z with --split: a canvas column is held when A marks it (> 127) or its mesh point (the nearest mesh node of
   the column's grid position; a missing node counts as held) lies below level-0 z Z (zhold < 0: no z rule). The train side keeps the
   columns not held, the test side only the held ones: the others get mask 0. Returns the labelled (mask > 127) columns held */
static int64_t hold_cols(const job *J, const uint8_t *hold, long long zhold, int train, uint8_t *msk)
{
    int64_t n = 0;
    for (size_t i = 0; (hold || zhold >= 0) && i < (size_t)J->W * J->H; i++) {
        int in = hold && hold[i] > 127;
        if (!in && zhold >= 0) {
            const long gx = lrint(((double)(i % (size_t)J->W) + J->co) * J->s), gy = lrint(((double)(i / (size_t)J->W) + J->co) * J->s);
            const float mz = gx >= 0 && gy >= 0 && gx < J->gw && gy < J->gh ? J->g[2][(size_t)gy * J->gw + gx] : -1;
            in = !(mz >= 0) || mz < (float)zhold;
        }
        n += msk[i] > 127 && in;
        if (train ? in : !in) msk[i] = 0;
    }
    return n;
}
/* zhold: a 3 x 3 mesh (scale 0.5: a 5 x 5 canvas) whose z rises by row 100, 200, 300; Z = 200 holds rows of z 100 and a missing node */
static int test_zhold(void)
{
    float x[9] = {0}, y[9] = {0}, z[9] = {100, 100, 100, 200, 200, -1, 300, 300, 300};
    job J = {.g = {x, y, z}, .gw = 3, .gh = 3, .s = 0.5, .co = 0, .W = 5, .H = 5};
    uint8_t m[25], h[25] = {0};
    int bad = 0;
    for (int side = 0; side < 2; side++) {
        memset(m, 255, sizeof m);
        const int64_t n = hold_cols(&J, nullptr, 200, side, m);
        /* the held columns written out by hand (rev2-label 11: not the code's own rounding again): canvas px r maps to node row r / 2 rounded
           to nearest, ties to even (0, 0, 1, 2, 2), so rows 0-1 are z 100 (held), row 2 is z 200 except columns 3-4 (node (1, 2), missing:
           held), rows 3-4 are z 300 */
        static const uint8_t held[25] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        int kept = 0, ok = 1;
        for (int i = 0; i < 25; i++) kept += m[i] > 127, ok &= (m[i] > 127) == (side ? !held[i] : held[i]);
        printf("  zhold %s side: %d of 25 columns kept, %lld held\n", side ? "train" : "test", kept, (long long)n);
        bad |= !ok || n != 12 || kept != (side ? 13 : 12);
    }
    /* with --hold as well: a column marked in A is held whatever its z */
    memset(m, 255, sizeof m);
    h[24] = 255;   /* row 4 -> node row 2 (z 300): kept by z, held by A */
    hold_cols(&J, h, 200, 1, m);
    bad |= m[24] != 0 || m[23] == 0;
    return bad;
}
ULTRA_TEST(zhold);

static int side_check_build(const char *out);
static int label(int argc, char **argv)
{
    const char *ct = nullptr, *mesh = nullptr, *labp = nullptr, *mskp = nullptr, *out = nullptr, *normp = nullptr, *holdp = nullptr, *split = nullptr;
    long long zhold = -1;   /* --zhold Z: level-0 z below which a column is held (-1: none) */
    int isob = 0;           /* --iso bulk|local|VALUE (sheet): 0 local */
    double isov = 0;        /* --iso VALUE: a given iso (> 0) */
    int contact = 0;        /* --contact none|dip (sheet) */
    int finder = 1;         /* --finder sheet|old (--face sheet): the sheet-side finder (default) or the old one, for comparison */
    int wmap = 0;           /* --why-map 1: write the per-px reason map (u8) beside the sample */
    int fmap = 0;           /* --face-map 1: write the face map beside the sample (overlays; 4 bytes per canvas px) */
    int level = 0, reach = 0, ck = -1, linkct = 0;   /* reach 0: from the voxel size; ck -1: the canvas level from the CT level */
    const char *face = "ct";
    const char *ctof = nullptr;
    const char *fsrc = "ct", *ftag = "";   /* --face-source ct|net:STORE (sheet, sheet-side finder); --face-source-tag TEXT: the net's provenance */
    for (int i = 1; i < argc; i += 2) {
        const char *k = argv[i], *v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (!v) goto usage;
        if (!strcmp(k, "--ct")) ct = v;
        else if (!strcmp(k, "--mesh")) mesh = v;
        else if (!strcmp(k, "--label")) labp = v;
        else if (!strcmp(k, "--mask")) mskp = v;
        else if (!strcmp(k, "--out")) out = v;
        else if (!strcmp(k, "--level")) level = atoi(v);
        else if (!strcmp(k, "--reach")) reach = atoi(v) > 1 ? atoi(v) : 1;
        else if (!strcmp(k, "--ct-of")) ctof = v;
        else if (!strcmp(k, "--norm")) normp = v;
        else if (!strcmp(k, "--canvas-level")) ck = atoi(v);
        else if (!strcmp(k, "--hold")) holdp = v;
        else if (!strcmp(k, "--split")) split = v;
        else if (!strcmp(k, "--zhold")) zhold = atoll(v) >= 0 ? atoll(v) : -2;
        else if (!strcmp(k, "--iso")) {
            char *e;
            isov = strtod(v, &e);
            isob = !strcmp(v, "bulk") ? 1 : !strcmp(v, "local") ? 0 : *e || e == v || !(isov > 0 && isov < 255) ? -1 : 0;
            isov = isob || !strcmp(v, "local") ? 0 : isov;
        }
        else if (!strcmp(k, "--face-map")) fmap = atoi(v) != 0;
        else if (!strcmp(k, "--why-map")) wmap = atoi(v) != 0;
        else if (!strcmp(k, "--finder")) finder = !strcmp(v, "old") ? 0 : !strcmp(v, "sheet") ? 1 : -1;
        else if (!strcmp(k, "--contact")) contact = !strcmp(v, "dip") ? 1 : !strcmp(v, "none") ? 0 : -1;
        else if (!strcmp(k, "--link-ct")) linkct = atoi(v) != 0;
        else if (!strcmp(k, "--face")) face = v;
        else if (!strcmp(k, "--face-source")) fsrc = v;
        else if (!strcmp(k, "--face-source-tag")) ftag = v;
        else goto usage;
    }
    if (!ct || !mesh || !labp || !mskp || !out || !normp || level < 0 || level > 5 || zhold < -1 || isob < 0 || contact < 0 || finder < 0 || (!holdp && zhold < 0) != !split || (split && strcmp(split, "train") && strcmp(split, "test")) ||
        (linkct && ctof) || ck > 8 || (strcmp(face, "ct") && strcmp(face, "mesh") && strcmp(face, "sheet")) ||
        (strcmp(fsrc, "ct") && (strncmp(fsrc, "net:", 4) || !fsrc[4] || strcmp(face, "sheet") || !finder)) || strchr(ftag, '"') || strchr(ftag, '\\'))
        goto usage;
    const char *netp = strncmp(fsrc, "net:", 4) ? nullptr : fsrc + 4;
    /* the canvas level of a published label set: the coarsest whose px is at most half a CT voxel (a canvas px of level 0 is about one voxel
       of the label scan's level 0), so that a voxel centre lies within 0.35 voxel of some column and the band has no holes (Algorithm 5) */
    if (ck < 0) ck = level > 0 ? level - 1 : 0;
    norm_scan ns;
    if (target_of(normp, ct, &ns)) return 1;
    double t0 = now();
    /* --face mesh (a scroll segment: the mesh follows the middle of a sheet with sheets on both sides, so there is no air side for the face
       search): the band is +-16 voxels about the mesh, the reach of the levels profile, and ultra audit finds where along it the ink is */
    job J = {.level = level, .reach = reach, .meshface = !strcmp(face, "mesh"), .sheet = !strcmp(face, "sheet")};
    if (J.meshface) J.blo = -64, J.bhi = 64;
    /* --face sheet: the fixed band of the mesh ink segments (lead's ruling 2026-12-02, the fragments' rule): ink / no ink on [f - 1, f + 2]
       voxels about the CT-found front face f, no ink deeper in the same sheet (band_deep [3, 16], cut per column at the back face); the
       levels are the scan's measured ones. Written from [f - 2, f + 17) */
    if (J.sheet) J.blo = -8, J.bhi = 68, J.air = ns.air, J.pap = ns.pap, J.bulkiso = isob, J.isoset = isov, J.contact = contact, J.sideonly = finder, J.wantdrop = fmap;
    char p[4200];
    snprintf(p, sizeof p, "%s/meta.json", mesh);
    FILE *f = fopen(p, "rb");
    char m[65536];
    size_t mn = f ? fread(m, 1, sizeof m - 1, f) : 0;
    if (f) fclose(f);
    json *mj = json_parse(m, mn);
    J.s = json_num(json_at(json_get(mj, "scale"), 0), 0);
    json_free(mj);
    float *g[3] = {nullptr, nullptr, nullptr};
    int gw = 0, gh = 0, ok = J.s > 0;
    for (int k = 0; k < 3 && ok; k++) {
        int w, h;
        g[k] = read_f32(mesh, "xyz"[k], &w, &h);
        ok = g[k] && (!k || (w == gw && h == gh)) && w >= 2 && h >= 2;
        gw = w, gh = h;
    }
    if (!ok) {
        fprintf(stderr, "label: bad mesh %s\n", mesh);
        return 1;
    }
    J.g[0] = g[0], J.g[1] = g[1], J.g[2] = g[2], J.gw = gw, J.gh = gh;
    J.W = (int)nearbyint((gw - 1) / J.s) + 1, J.H = (int)nearbyint((gh - 1) / J.s) + 1;
    if (!is_tif(labp)) J.W = J.H = 0;   /* a zarr canvas: its own shape */
    uint8_t *lab = read_canvas(labp, ck, &J.W, &J.H), *msk = lab ? read_canvas(mskp, ck, &J.W, &J.H) : nullptr, *hold = msk && holdp ? read_canvas(holdp, ck, &J.W, &J.H) : nullptr;
    if (!lab || !msk || (holdp && !hold)) return 1;
    if (!is_tif(labp)) {   /* canvas level ck: px (r, c) covers level-0 px [c 2^ck, (c + 1) 2^ck), centre c 2^ck + (2^ck - 1) / 2 */
        if (!canvas_fits(gw, gh, J.s, ck, J.W, J.H)) {
            fprintf(stderr, "label: the canvas %s is %d x %d px, but level %d of the mesh's canvas would be about %.0f x %.0f: another pixel size\n", labp, J.W, J.H,
                    ck, ((gw - 1) / J.s + 1) / (1 << ck), ((gh - 1) / J.s + 1) / (1 << ck));
            return 1;
        }
        J.s *= 1 << ck, J.co = (1 - 1.0 / (1 << ck)) / 2;
    } else ck = 0;
    int64_t nheld = 0;
    nheld = hold_cols(&J, hold, zhold, split && !strcmp(split, "train"), msk);
    if (hold || zhold >= 0)
        printf("--hold %s --zhold %lld: %lld labelled px held; this is the %s side\n", holdp ? holdp : "-", (long long)zhold, (long long)nheld, split);
    free(hold);
    if (J.sheet) {   /* ink px are eroded by one CT voxel (2^level / 2^ck canvas px): the ring they lose gets weight 0 (mask 0) */
        const int64_t dropped = erode_ink(lab, msk, J.W, J.H, (1 << level) >> ck > 0 ? (1 << level) >> ck : 1, 1);
        printf("label edges eroded by %d canvas px on both sides: %lld labelled px (ink and no ink) lose their target\n", (1 << level) >> ck > 0 ? (1 << level) >> ck : 1,
               (long long)dropped);
    }
    J.lab = lab, J.msk = msk;
    char url[4200], energy[16] = "unknown", mirror[4400];
    snprintf(url, sizeof url, "%s", ct);
    for (size_t n = strlen(url); n > 1 && url[n - 1] == '/';) url[--n] = 0;
    const char *kev = strstr(url, "keV");
    for (const char *e = kev; e && e > url && e[-1] >= '0' && e[-1] <= '9';) snprintf(energy, sizeof energy, "%.*s", (int)(kev - --e), e);
    const char *vc = strstr(url, "/volcomp/");
    snprintf(mirror, sizeof mirror, "%s%s", vc ? "https://dl.ash2txt.org/community-uploads/forrest/volcomp/" : "", vc ? vc + 9 : url);
    snprintf(p, sizeof p, "%s/%d", url, level);
    zarr *z = zarr_open(p, nullptr, 0);
    if (!z) return 1;
    const int64_t *shape = zarr_shape(z);
    double um = zarr_voxel_um(z);
    J.um0 = um / (1 << level);
    zarr *zn = netp ? zarr_open(netp, nullptr, 0) : nullptr;
    if (netp) {
        const int64_t *ns3 = zn ? zarr_shape(zn) : nullptr;
        if (!ns3 || ns3[0] != shape[0] || ns3[1] != shape[1] || ns3[2] != shape[2]) {
            fprintf(stderr, "label: --face-source %s: not an array of the CT level's shape (%ld, %ld, %ld)\n", fsrc, shape[0], shape[1], shape[2]);
            return 1;
        }
    }
    /* the search distances are voxels of the 8.64 um scans they were set on: on a finer level the same physical reach is K voxels per voxel */
    if (!reach) reach = um > 0 && lrint(8.64 / um) > 1 ? (int)lrint(8.64 / um) : 1;
    J.reach = reach;
    double mn3[3] = {DBL_MAX, DBL_MAX, DBL_MAX}, mx3[3] = {-DBL_MAX, -DBL_MAX, -DBL_MAX};
    for (size_t i = 0; i < (size_t)gw * gh; i++)
        for (int d = 0; d < 3 && g[0][i] >= 0 && g[1][i] >= 0 && g[2][i] >= 0; d++) {
            double v = (g[2 - d][i] + 0.5) / (1 << level) - 0.5;
            mn3[d] = v < mn3[d] ? v : mn3[d], mx3[d] = v > mx3[d] ? v : mx3[d];
        }
    for (int d = 0; d < 3; d++) {
        const int none = mn3[d] > mx3[d];   /* no mesh point in the volume: the seeds are as they were, and not cast */
        int64_t a = none ? 0 : (int64_t)floor(mn3[d]) - MARGIN * reach, b = none ? 0 : (int64_t)ceil(mx3[d]) + MARGIN * reach + 1;
        a = a < 0 ? 0 : a, b = b > shape[d] ? shape[d] : b;
        if (um <= 0 || b <= a) {
            fprintf(stderr, "label: the mesh misses %s (or no voxel size)\n", p);
            return 1;
        }
        J.lo[d] = a, J.n[d] = b - a;
    }
    size_t nv = (size_t)J.n[0] * J.n[1] * J.n[2];
    printf("CT %s %s, %g um, %s keV; box lo (%ld, %ld, %ld) n (%ld, %ld, %ld) = %.2f Gvox; canvas %d x %d\n", p, zarr_codec(z), um, energy,
           J.lo[0], J.lo[1], J.lo[2], J.n[0], J.n[1], J.n[2], nv / 1e9, J.W, J.H);
    printf("face search reach %d (8.64 um / voxel size, or --reach)\n", reach);
    char ctlink[4200] = "";
    uint8_t *ctb = nullptr, *img = nullptr, *netb = nullptr;
    int64_t nb = 0, ni = 0;
    const int ch[3] = {CH, CH, CH};
    if (linkct) {   /* the tiled pass: ct is a link to the scan's level (attribute ct_origin), ink and dep sparse */
        char lp[4300];
        snprintf(lp, sizeof lp, "%s/%d", url, level);
        if (!realpath(lp, ctlink)) {
            fprintf(stderr, "label: --link-ct: %s is not a local array\n", lp);
            return 1;
        }
        snprintf(p, sizeof p, "%s/ink", out);
        zarr *zi = zarr_create(p, 0, J.n, ch, 1, um, nullptr), *zd = nullptr;
        snprintf(p, sizeof p, "%s/dep", out);
        if (zi) zd = zarr_create(p, 0, J.n, ch, 1, um, nullptr);
        snprintf(p, sizeof p, "%s/ct", out);
        int bad = !zi || !zd || symlink(ctlink, p);
        if (bad) fprintf(stderr, "label: cannot create %s\n", out);
        else if (build_tiled(&J, z, zn, zi, zd, TS, &img, &nb, &ni)) bad = 1, fprintf(stderr, "label: tiled pass failed (CT read, no labelled column or no papyrus contrast)\n");
        zarr_close(zi), zarr_close(zd), zarr_close(z);
        if (zn) zarr_close(zn);
        if (bad) return 1;
    } else {
        if (ctof) {   /* another label on the same mesh piece: this sample's ct is that sample's (same level, same box), linked, not written again */
            char a[4300], zt[65536];
            snprintf(a, sizeof a, "%s/.zattrs", ctof);
            FILE *zf = fopen(a, "rb");
            const size_t zn = zf ? fread(zt, 1, sizeof zt - 1, zf) : 0;
            if (zf) fclose(zf);
            json *zj = json_parse(zt, zn);
            const json *bx = json_get(zj, "box");
            int same = zj && (int)json_num(json_get(zj, "level"), -1) == level;
            for (int d = 0; d < 3 && same; d++)
                same = (int64_t)json_num(json_at(json_at(bx, d), 0), -1) == J.lo[d] && (int64_t)json_num(json_at(json_at(bx, d), 1), -1) == J.lo[d] + J.n[d];
            json_free(zj);
            snprintf(a, sizeof a, "%s/ct", ctof);
            if (!same || !realpath(a, ctlink)) {
                fprintf(stderr, "label: --ct-of %s: not a sample of this level and box (the same mesh piece is needed)\n", ctof);
                return 1;
            }
        }
        ctb = malloc(nv);
        if (!ctb || zarr_read(z, J.lo, J.n, ctb)) {
            fprintf(stderr, "label: CT read failed\n");
            return 1;
        }
        J.ct = ctb;
        zarr_close(z);
        if (zn) {
            netb = malloc(nv);
            if (!netb || zarr_read(zn, J.lo, J.n, netb)) {
                fprintf(stderr, "label: net store read failed\n");
                return 1;
            }
            J.net = netb;
            zarr_close(zn);
        }
        printf("read CT %.1f s\n", now() - t0);
        if (build(&J)) {
            fprintf(stderr, "label: no labelled column / no papyrus contrast\n");
            return 1;
        }
        for (int64_t c = 0; c < J.nc[0] * J.nc[1] * J.nc[2]; c++)
            for (size_t i = 0; J.work[c] && i < (size_t)CH * CH * CH; i++) {
                uint16_t s = J.work[c][i];
                nb += s != NONE, ni += s != NONE && s >> 8 & 1;
            }
    }
    rowstat T = {0};
    for (int r = 0; r < J.H; r++) rs_add(&T, &J.rs[r]);
    printf("labelled %ld px = %.2f mm2 (ink %.2f mm2); face found %ld px = %.1f %% = %.2f mm2 (ink %.2f mm2); band voxels %ld (ink %ld); %.1f s\n"
           "no face, mm2: profile reaches the mask (CT 0) %.2f (CT 0 at the mesh point itself %.2f), stays below iso %.2f, stays at or above iso %.2f, crossings fail the checks %.2f, farther than the segment's gap %.2f, second ply %.2f, refused by the continuity check %.2f, net and CT disagree %.2f\n",
           T.n, T.px, T.ink, T.nf, 100.0 * T.nf / (T.n ? T.n : 1), T.fpx, T.fink, nb, ni, now() - t0, T.wpx[1], T.wpx[0], T.wpx[2], T.wpx[3], T.wpx[4], T.wpx[5], T.wpx[6], T.wpx[NF_UNATT], T.wpx[NF_DISAGREE]);
    if (J.src) printf("face source, mm2: CT only %.2f, net and CT agree %.2f, net only %.2f\n", T.srcmm[1], T.srcmm[2], T.srcmm[3]);
    double fq[5] = {NAN, NAN, NAN, NAN, NAN}, far2 = NAN;   /* sheet: the found face's depth t along +N from the mesh, voxels: p5 p25 p50 p75 p95; share |t| > 2 */
    if (J.sheet && J.face) {
        size_t nf = 0;
        for (size_t i = 0; i < (size_t)J.W * J.H; i++) nf += !fp_isnan(J.face[i]);
        float *fv = malloc((nf ? nf : 1) * sizeof *fv);
        size_t k = 0, nfar = 0;
        for (size_t i = 0; i < (size_t)J.W * J.H; i++)
            if (!fp_isnan(J.face[i])) fv[k++] = J.face[i], nfar += fabsf(J.face[i]) > 2;
        qsort(fv, nf, sizeof *fv, fcmp);
        for (int q = 0; q < 5 && nf; q++) fq[q] = fv[(size_t)((double)(nf - 1) * (const double[5]){0.05, 0.25, 0.5, 0.75, 0.95}[q])];
        far2 = nf ? (double)nfar / nf : NAN;
        printf("face depth along +N from the mesh (voxels), %zu px: p5 %.2f p25 %.2f p50 %.2f p75 %.2f p95 %.2f; |t| > 2: %.2f %%\n", nf, fq[0], fq[1], fq[2],
               fq[3], fq[4], 100 * far2);
        char fp[4300];   /* the face map, for overlays: f32 per canvas px (NAN: no face), row-major */
        snprintf(fp, sizeof fp, "%.4000s_face_%dx%d.f32", out, J.W, J.H);
        FILE *ff = fmap ? fopen(fp, "wb") : nullptr;
        if (ff) fwrite(J.face, sizeof *J.face, (size_t)J.W * J.H, ff), fclose(ff);
        if (fmap && J.src) {   /* net mode: the face's source per px (0 none, 1 CT, 2 net + CT agree, 3 net only) and the net's peak height (u8) */
            snprintf(fp, sizeof fp, "%.4000s_src_%dx%d.u8", out, J.W, J.H);
            ff = fopen(fp, "wb");
            if (ff) fwrite(J.src, 1, (size_t)J.W * J.H, ff), fclose(ff);
            snprintf(fp, sizeof fp, "%.4000s_netpk_%dx%d.u8", out, J.W, J.H);
            ff = fopen(fp, "wb");
            if (ff) fwrite(J.netc, 1, (size_t)J.W * J.H, ff), fclose(ff);
        }
        if (J.dropf) {   /* the faces refused as far, unattached or (net mode) in disagreement, where they were */
            snprintf(fp, sizeof fp, "%.4000s_dropface_%dx%d.f32", out, J.W, J.H);
            ff = fopen(fp, "wb");
            if (ff) fwrite(J.dropf, sizeof *J.dropf, (size_t)J.W * J.H, ff), fclose(ff);
        }
        /* per px: 0 face found or not supervised; 1 mask, 2 dark, 3 no front face (bright to the gap), 4 contact, 5 far, 6 second ply,
           7 eroded ink edge, 8 no mesh point, 9 unattached, 10 net and CT disagree */
        snprintf(fp, sizeof fp, "%.4000s_why_%dx%d.u8", out, J.W, J.H);
        for (size_t i = 0; J.why && i < (size_t)J.W * J.H; i++) if (J.msk[i] == 1) J.why[i] = NF_ERODED;
        ff = (fmap || wmap) && J.why ? fopen(fp, "wb") : nullptr;
        if (ff) fwrite(J.why, 1, (size_t)J.W * J.H, ff), fclose(ff);
        free(fv);
    }
    printf("no face share by z eighth of the box (level-L z from %ld):", J.lo[0]);
    for (int k = 0; k < 8; k++) printf(" %ld: %.1f %% of %.1f mm2;", J.lo[0] + k * J.n[0] / 8, 100 * T.zb[k][1] / (T.zb[k][0] > 0 ? T.zb[k][0] : 1), T.zb[k][0]);
    printf("\n");
    char at[24000], cm[64], ex[6000] = "";
    commit(cm, sizeof cm);
    int64_t s0 = 1 << level;
    if (linkct || ck || holdp || zhold >= 0 || J.meshface)   /* the tiled form and published label sets: where ct is read from, the canvas level, the held columns */
        snprintf(ex, sizeof ex, "\"canvas_level\": %d, \"hold\": \"%s\", \"zhold\": %lld, \"split\": \"%s\", \"face\": \"%s\",", ck, holdp ? holdp : "", zhold, split ? split : "", face);
    if (linkct) {
        const size_t e = strlen(ex);
        snprintf(ex + e, sizeof ex - e, " \"ct_origin\": [%ld, %ld, %ld],", J.lo[0], J.lo[1], J.lo[2]);
    }
#define JN(v) (fp_isnan(v) ? -1.0 : (v))   /* JSON has no NaN */
    if (J.sheet) {
        const size_t e = strlen(ex);
        snprintf(ex + e, sizeof ex - e, " \"band\": [-1, 2], \"band_deep\": [3, 16], \"band_rule\": \"fixed (lead 2026-12-02): ink / no ink on [f-1, f+2] about the"
                 " CT-found front face along the mesh normal under eroded ink px; no ink deeper in the same sheet up to its back face; no face: no target\","
                 " \"erode\": \"both\", \"no_face_share\": %.5f, \"iso_source\": \"%s\", \"iso_fallback\": %s, \"iso_bulk\": %.2f, \"iso_peak\": %.2f, \"iso_gap\": %.2f, \"face_depth_p5_p25_p50_p75_p95\": [%.2f, %.2f, %.2f, %.2f, %.2f],"
                 " \"face_depth_over_2\": %.4f, \"finder\": \"%s\", \"finder_reach\": %.2f, \"finder_step\": %.2f,", T.px > 0 ? 1 - T.fpx / T.px : 0.0,
                 J.isoset > 0 ? "given" : J.isofb ? "bulk_fallback" : fp_isnan(J.iso_peak) ? "bulk" : "local", J.isofb ? "true" : "false", (J.air + J.pap) / 2,
                 fp_isnan(J.iso_peak) ? -1.0 : J.iso_peak, fp_isnan(J.iso_gap) ? -1.0 : J.iso_gap, JN(fq[0]), JN(fq[1]), JN(fq[2]), JN(fq[3]), JN(fq[4]), JN(far2), J.sideonly ? "sheet side" : "old", J.sideonly ? J.sreach : -1.0, J.sideonly ? J.step : -1.0);
        const size_t e2 = strlen(ex);
        if (netp)
            snprintf(ex + e2, sizeof ex - e2, " \"face_source\": \"net\", \"face_net_store\": \"%s\", \"face_net_tag\": \"%s\", \"face_net_rule\": \"the net's"
                     " probability peak (p >= 0.5) within the finder's window, refined to the CT half-rise toward air; kept where it agrees with the CT"
                     " finder within the measured spread or where the CT finder has none; no target where they disagree\", \"face_net_offset\": %.2f,"
                     " \"face_net_spread\": %.2f, \"face_src_mm2\": {\"ct\": %.4f, \"net_ct\": %.4f, \"net\": %.4f}, \"face_net_disagree_mm2\": %.4f,",
                     netp, ftag, JN(J.noff), JN(J.nspread), T.srcmm[1], T.srcmm[2], T.srcmm[3], T.wpx[NF_DISAGREE]);
        else snprintf(ex + e2, sizeof ex - e2, " \"face_source\": \"ct\",");
    }
    snprintf(at, sizeof at,
             "{\"tool\": \"ultra label\", \"commit\": \"%s\", \"source_url\": \"%s/%d\", \"source_local\": \"%s/%d\", \"level\": %d,"
             " \"box\": [[%ld, %ld], [%ld, %ld], [%ld, %ld]], \"box_level0\": [[%ld, %ld], [%ld, %ld], [%ld, %ld]], \"voxel_size_um\": %.15g,"
             " \"energy_kev\": \"%s\", \"mesh\": \"%s\", \"label\": \"%s\", \"mask\": \"%s\", %s \"labelled_mm2\": %.4f, \"ink_mm2\": %.4f,"
             " \"face_mm2\": %.4f, \"face_ink_mm2\": %.4f, \"face_share\": %.5f, \"papyrus_side\": %d, \"air\": %.2f, \"papyrus\": %.2f,"
              " \"iso\": %.2f, \"no_face_mask_mm2\": %.4f, \"band_voxels\": [%d, %d],"
             " \"band_voxel_count\": %ld, \"band_ink_voxel_count\": %ld,"
             " \"encoding\": {\"ink\": \"0 no ink, 255 ink, 128 not labelled\", \"dep\": \"128 + 4 * depth of the voxel centre below the CT-found"
             " papyrus face along the mesh normal (voxels, + into papyrus), 0 = no face\"}}",
             cm, mirror, level, url, level, level, J.lo[0], J.lo[0] + J.n[0], J.lo[1], J.lo[1] + J.n[1], J.lo[2], J.lo[2] + J.n[2],
             J.lo[0] * s0, (J.lo[0] + J.n[0]) * s0, J.lo[1] * s0, (J.lo[1] + J.n[1]) * s0, J.lo[2] * s0, (J.lo[2] + J.n[2]) * s0, um, energy,
             mesh, labp, mskp, ex, T.px, T.ink, T.fpx, T.fink, T.px > 0 ? T.fpx / T.px : 0.0, J.side, J.air, J.pap, J.iso, T.wpx[1], J.blo / 4,
             J.bhi / 4, nb, ni);
    int rc = zarr_group_create(out, 0, at) || set_target(out, normp, &ns);
    if (!linkct) {
        zarr *zc, *zi, *zd;
        snprintf(p, sizeof p, "%s/ct", out);
        if (*ctlink) zc = nullptr, rc = rc || symlink(ctlink, p);
        else zc = rc ? nullptr : zarr_create(p, 0, J.n, ch, 1, um, nullptr);
        snprintf(p, sizeof p, "%s/ink", out), zi = rc ? nullptr : zarr_create(p, 0, J.n, ch, 1, um, nullptr);
        snprintf(p, sizeof p, "%s/dep", out), zd = rc ? nullptr : zarr_create(p, 0, J.n, ch, 1, um, nullptr);
        rc = rc || (!*ctlink && (!zc || zarr_write(zc, (int64_t[3]){0, 0, 0}, J.n, ctb))) || !zi || !zd || write_labels(&J, zi, zd);
        if (zc) zarr_close(zc);
        zarr_close(zi), zarr_close(zd);
    }
    printf("%s %s%s%s, %.1f s\n", rc ? "FAILED writing" : "wrote", out, *ctlink ? ", ct linked to " : "", ctlink, now() - t0);
    if (!rc && J.sheet && J.sideonly && !is_tif(labp)) rc = side_check_build(out);   /* rev2-label 2 */
    char base[4200];
    snprintf(base, sizeof base, "%s", out);
    if (strlen(base) > 5 && !strcmp(base + strlen(base) - 5, ".zarr")) base[strlen(base) - 5] = 0;
    snprintf(p, sizeof p, "%s_slab.png", base);
    rc |= linkct ? render_slab(&J, p, img) : render_slab(&J, p, nullptr) || slices(&J, base);
    printf("overlays %s_%s.png, %.1f s\n", base, linkct ? "slab" : "{slab,z,zc,y,yc,x,xc}", now() - t0);
    unbuild(&J);
    free(ctb), free(netb), free(lab), free(msk), free(g[0]), free(g[1]), free(g[2]);
    return rc;
usage:
    fprintf(stderr, "usage: ultra label --ct VOLUME.zarr --mesh TIFXYZ --label TIF|ZARR --mask TIF|ZARR --norm SCAN.json --out SAMPLE.zarr [--level L] [--reach K]\n"
                    "       [--ct-of SAMPLE.zarr | --link-ct 1] [--canvas-level K] [--hold ZARR] [--zhold Z] [--split train|test] [--face ct|mesh|sheet] [--iso bulk|local|VALUE] [--contact none|dip] [--face-map 1] [--why-map 1]\n"
                    "       [--face-source ct|net:STORE [--face-source-tag TEXT]] (sheet, sheet-side finder; STORE: u8 = 255 p recto probability, the CT level's shape)\n");
    return 2;
}
ULTRA_CMD(label, label, "training sample from a registered fragment label or a published segment label set: label --ct ZARR --mesh TIFXYZ --label TIF|ZARR --mask TIF|ZARR --norm SCAN.json --out SAMPLE.zarr [--level L] [--reach K] [--ct-of SAMPLE.zarr | --link-ct 1] [--canvas-level K] [--hold ZARR] [--zhold Z] [--split train|test] [--face ct|mesh|sheet] [--iso bulk|local|VALUE] [--contact none|dip] [--face-map 1] [--why-map 1] [--face-source ct|net:STORE] [--face-source-tag TEXT]");

/* ---- ultra audit: raw-CT AUC of ink vs no-ink voxels per 1-voxel depth bin from the found face ---- */
enum { AB0 = -16, AB1 = 16, NAB = AB1 - AB0 + 1, FB0 = -6, FB1 = 12 };   /* depth bins; FB0..FB1: those of a CT-found face */
static double auc(const uint64_t *a, const uint64_t *b)   /* P(ink CT > no-ink CT), ties 1/2 */
{
    double na = 0, nb = 0, s = 0, below = 0;
    for (int v = 0; v < 256; v++) na += a[v], nb += b[v];
    for (int v = 0; v < 256; v++) s += a[v] * (below + 0.5 * b[v]), below += b[v];
    return na && nb ? s / (na * nb) : NAN;
}
static double hmean(const uint64_t *a)
{
    double n = 0, s = 0;
    for (int v = 0; v < 256; v++) n += a[v], s += (double)a[v] * v;
    return n ? s / n : NAN;
}
/* the label band: the run of depth bins around the AUC peak whose excess over 1/2 is at least half the peak's (full width at half maximum,
   no tuned number) */
static void band_of(const double *A, int pk, int k0, int k1, int *lo, int *hi)   /* within bins k0..k1 */
{
    const double half = 0.5 + (A[pk] - 0.5) / 2;
    for (*lo = pk; *lo > k0 && A[*lo - 1] >= half;) --*lo;
    for (*hi = pk; *hi < k1 && A[*hi + 1] >= half;) ++*hi;
}
/* attributes "key": value (JSON text) into the sample group's .zattrs, each replacing an earlier one */
static int set_attrs(const char *sp, int n, const char *const *key, const char *const *val)
{
    char p[4200];
    snprintf(p, sizeof p, "%s/.zattrs", sp);
    FILE *f = fopen(p, "rb");
    char *t = calloc(1, 1 << 20);
    size_t len = f ? fread(t, 1, (1 << 20) - 1, f) : 0;
    if (f) fclose(f);
    for (int i = 0; i < n && len; i++) {
        char k[80];
        snprintf(k, sizeof k, "\"%s\":", key[i]);
        char *o = strstr(t, k);
        if (!o) continue;
        char *e = o + strlen(k);   /* past the value: a bracketed array, a string or a number */
        while (*e == ' ') e++;
        if (*e == '[') e = strchr(e, ']') + 1;
        else if (*e == '"') e = strchr(e + 1, '"') + 1;
        else e += strcspn(e, ",}");
        char *b = o;   /* from the separating comma before the key */
        while (b > t && (b[-1] == ' ' || b[-1] == ',')) b--;
        memmove(b, e, strlen(e) + 1);
    }
    char *e = strrchr(t, '}');
    if (!len || !e) {
        fprintf(stderr, "cannot read %s\n", p);
        free(t);
        return 1;
    }
    for (int i = 0; i < n; i++) e += snprintf(e, 4096, ", \"%s\": %s", key[i], val[i]);
    snprintf(e, 4, "}");
    f = fopen(p, "wb");
    int bad = !f || fputs(t, f) < 0;
    bad |= f && fclose(f);
    free(t);
    return bad;
}
static int set_band(const char *sp, int lo, int hi)
{
    char v[64];
    snprintf(v, sizeof v, "[%d, %d]", lo, hi);
    return set_attrs(sp, 1, (const char *[]){"band"}, (const char *const[]){v});
}

/* ---- ultra target: T_void, R_void and the scan's levels from the scan's `ultra norm` measurement (docs/LABEL.md) ---- */
/* R_void: the distance from material beyond which the blurred edge (a step of papyrus - air through a Gaussian of the scan's blur sigma)
   adds less than the scan's noise sigma: blur * z with 1 - Phi(z) = noise / (papyrus - air); no hand-set number */
static int rvoid_of(double air, double pap, double noise, double blur)
{
    double lo = 0, hi = 40;
    for (int i = 0; i < 100; i++) {
        const double m = (lo + hi) / 2;
        if (0.5 * erfc(m / M_SQRT2) > noise / (pap - air)) lo = m;
        else hi = m;
    }
    return (int)ceil(blur * hi);
}
/* the measurement of the scan the sample was cut from (its volume id in the JSON's file name) with an air/papyrus valley */
static int target_of(const char *normp, const char *source, norm_scan *ns)
{
    const char *v = strstr(source, "/volumes/"), *f = strrchr(normp, '/');
    char id[64];
    snprintf(id, sizeof id, "%.14s", v ? v + 9 : "");
    const int dls = v && !strncmp(v + 9, "dls-", 4);   /* a DLS store written by ultra resample (docs/SCANS.md): its name to ".zarr" stands for the volume id */
    if (dls) snprintf(id, sizeof id, "%.*s", (int)strcspn(v + 9, "/") - (strstr(v + 9, ".zarr") && strstr(v + 9, ".zarr") < v + 9 + strcspn(v + 9, "/") ? 5 : 0), v + 9);
    if ((strlen(id) != 14 && !dls) || !*id || !strstr(f ? f : normp, id)) {
        fprintf(stderr, "target: %s is not the measurement of %s (volume id %s)\n", normp, source, id);
        return 1;
    }
    if (norm_load(normp, ns)) {
        fprintf(stderr, "target: cannot read the measurement %s\n", normp);
        return 1;
    }
    if (!fp_isfinite(ns->tvoid) || !fp_isfinite(ns->air) || !fp_isfinite(ns->pap) || !fp_isfinite(ns->noise) || !fp_isfinite(ns->blur) ||   /* NaN: not measured */
        ns->pap <= ns->air || ns->noise <= 0 || ns->blur <= 0 || ns->tvoid < 0 || ns->tvoid > 255) {
        fprintf(stderr, "target: %s has no air/papyrus valley (T_void) or no levels; this scan cannot be a training sample yet\n", normp);
        return 1;
    }
    return 0;
}
static int set_target(const char *sp, const char *normp, const norm_scan *ns)
{
    char v[7][4200];
    const int tv = (int)lround(ns->tvoid), rv = rvoid_of(ns->air, ns->pap, ns->noise, ns->blur);
    snprintf(v[0], sizeof v[0], "%d", tv);
    snprintf(v[1], sizeof v[1], "%d", rv);
    snprintf(v[2], sizeof v[2], "%.2f", ns->air);
    snprintf(v[3], sizeof v[3], "%.2f", ns->pap);
    snprintf(v[4], sizeof v[4], "%.3f", ns->noise);
    snprintf(v[5], sizeof v[5], "%.3f", ns->blur);
    snprintf(v[6], sizeof v[6], "\"%s\"", normp);
    printf("%s: void_below %d, void_radius %d (blur %.3f, noise %.3f, papyrus - air %.2f), scan air %.2f papyrus %.2f, from %s\n", sp, tv, rv, ns->blur, ns->noise,
           ns->pap - ns->air, ns->air, ns->pap, normp);
    return set_attrs(sp, 7, (const char *[]){"void_below", "void_radius", "scan_air", "scan_papyrus", "scan_noise", "scan_blur", "norm"},
                     (const char *const[]){v[0], v[1], v[2], v[3], v[4], v[5], v[6]});
}
static int target(int argc, char **argv)
{
    const char *sp = nullptr, *normp = nullptr;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--sample")) sp = argv[i + 1];
        else if (!strcmp(argv[i], "--norm")) normp = argv[i + 1];
        else sp = nullptr, i = argc;
    }
    if (!sp || !normp || argc != 5) {
        fprintf(stderr, "usage: ultra target --sample SAMPLE.zarr --norm SCAN.json\n");
        return 2;
    }
    json *a = zarr_attrs(sp);
    const char *src = json_str(json_get(a, "source_url"), nullptr);
    norm_scan ns;
    const int r = !src || target_of(normp, src, &ns) || set_target(sp, normp, &ns);
    json_free(a);
    return r;
}
ULTRA_CMD(target, target, "T_void, R_void and the scan levels of a training sample from its scan's ultra norm JSON: target --sample SAMPLE.zarr --norm SCAN.json");

static int audit(int argc, char **argv)
{
    const char *sp = (argc == 3 || argc == 5) && !strcmp(argv[1], "--sample") ? argv[2] : nullptr;
    int fb[2], fixed = 0;
    if (sp && argc == 5) fixed = !strcmp(argv[3], "--band") && sscanf(argv[4], "%d:%d", &fb[0], &fb[1]) == 2 && fb[0] <= fb[1], sp = fixed ? sp : nullptr;
    if (!sp) {
        fprintf(stderr, "usage: ultra audit --sample SAMPLE.zarr [--band LO:HI]\n"
                        "  --band: write this band instead of the audit's own (pieces of one sheet take the band of the sheet's audit)\n");
        return 2;
    }
    char p[4200];
    zarr *z[3];
    for (int k = 0; k < 3; k++) {
        snprintf(p, sizeof p, "%s/%s", sp, (const char *[]){"ct", "ink", "dep"}[k]);
        if (!(z[k] = zarr_open(p, nullptr, 0))) return 1;
    }
    json *at = zarr_attrs(sp);
    const json *cj = json_get(at, "ct_origin");
    int64_t co[3] = {};   /* ultra label --link-ct: ct is the scan's level, the box at ct_origin */
    for (int d = 0; d < 3 && cj && cj->n == 3; d++) co[d] = (int64_t)json_num(json_at(cj, d), 0);
    const int64_t *n = zarr_shape(z[1]);
    enum { AT = 1024 };   /* read in boxes of CH x AT x AT */
    size_t sl = (size_t)CH * AT * AT;
    uint8_t *b[3] = {malloc(sl), malloc(sl), malloc(sl)};
    uint64_t(*h)[2][256] = calloc(NAB, sizeof *h);
    int rc = 0;
    for (int64_t z0 = 0; !rc && z0 < n[0]; z0 += CH)
        for (int64_t y0 = 0; !rc && y0 < n[1]; y0 += AT)
            for (int64_t x0 = 0; !rc && x0 < n[2]; x0 += AT) {
                int64_t lo[3] = {z0, y0, x0}, bn[3] = {n[0] - z0 < CH ? n[0] - z0 : CH, n[1] - y0 < AT ? n[1] - y0 : AT, n[2] - x0 < AT ? n[2] - x0 : AT};
                const size_t e = (size_t)bn[0] * bn[1] * bn[2];
                rc = zarr_read(z[2], lo, bn, b[2]);
                size_t any = 0;
                for (size_t i = 0; !rc && i < e && !any; i++) any = b[2][i];
                if (rc || !any) continue;   /* no band here (a sparse sample's absent chunks) */
                rc = zarr_read(z[1], lo, bn, b[1]) || zarr_read(z[0], (int64_t[3]){z0 + co[0], y0 + co[1], x0 + co[2]}, bn, b[0]);
                for (size_t i = 0; !rc && i < e; i++) {
                    if (!b[2][i] || b[1][i] == LABEL_UNK) continue;
                    int q = b[2][i] - LABEL_DEP0, k = (q + 2 + 4 * 64) / 4 - 64;
                    if (k >= AB0 && k <= AB1) h[k - AB0][b[1][i] == LABEL_INK][b[0][i]]++;
                }
            }
    for (int k = 0; k < 3; k++) zarr_close(z[k]);
    if (rc) {
        fprintf(stderr, "audit: read failed\n");
        json_free(at);
        return 1;
    }
    const char *src = json_str(json_get(at, "source_url"), "");
    const double sum = json_num(json_get(at, "voxel_size_um"), 0);
    /* a CT-found face: the bins FB0..FB1 (the band lies below the face); --face mesh: all of them (the ink may be on either side of the mesh) */
    const int mf = !strcmp(json_str(json_get(at, "face"), "ct"), "mesh"), surf = strstr(src, "/volumes/dls-") && sum > 0;
    if (!fixed && !strcmp(json_str(json_get(at, "face"), ""), "sheet")) {   /* the fixed band is a lead ruling (rev2-label 10): not replaced by the audit's */
        fprintf(stderr, "audit: %s is a --face sheet sample with the fixed band [-1, 2]: the audit's own band is not written (give --band LO:HI to replace it)\n", sp);
        free(h), free(b[0]), free(b[1]), free(b[2]);
        json_free(at);
        return 1;
    }
    const int k0 = mf ? 0 : surf ? -AB0 : FB0 - AB0, k1 = mf ? NAB - 1 : surf && (int)ceil(3 * 9.362 / sum) < FB1 ? (int)ceil(3 * 9.362 / sum) - AB0 : FB1 - AB0;
    json_free(at);
    printf("band audit %s: raw CT, ink vs no-ink voxels by depth below the %s (1-voxel bins, dep quarter-voxels [4k-2, 4k+1])\n", sp, mf ? "mesh" : "found face");
    printf("%6s %12s %12s %9s %9s %7s\n", "depth", "n_no_ink", "n_ink", "mean_no", "mean_ink", "AUC");
    double A[NAB] = {};
    /* DLS samples (docs/LABEL.md, "DLS fragments"): the peak is looked for at the surface only, depths 0 .. the ESRF samples' band depth (+3 voxels of
       9.362 um) in this sample's voxels, because a traced label that follows the thick parts of a thin sheet has its largest AUC deep below the face */
    int pk = k0;
    for (int k = mf ? 0 : FB0 - AB0; k <= (mf ? NAB - 1 : FB1 - AB0); k++) {   /* the rows printed before the bins widened, for a face from the CT */
        uint64_t a = 0, c = 0;
        for (int v = 0; v < 256; v++) a += h[k][1][v], c += h[k][0][v];
        A[k] = auc(h[k][1], h[k][0]);
        pk = k >= k0 && k <= k1 && k < NAB && A[k] > A[pk] ? k : pk;
        printf("%+6d %12lu %12lu %9.2f %9.2f %7.4f\n", k + AB0, c, a, hmean(h[k][0]), hmean(h[k][1]), A[k]);
    }
    free(h), free(b[0]), free(b[1]), free(b[2]);
    int lo, hi;
    band_of(A, pk, k0, k1, &lo, &hi);
    printf("label band: depth %+d .. %+d voxels (AUC excess over 1/2 at least half its peak %.4f at %+d); written to %s/.zattrs \"band\"\n", lo + AB0,
           hi + AB0, A[pk], pk + AB0, sp);
    if (fixed) printf("label band given: depth %+d .. %+d voxels written instead\n", fb[0], fb[1]);
    return fixed ? set_band(sp, fb[0], fb[1]) : set_band(sp, lo + AB0, hi + AB0);
}
ULTRA_CMD(audit, audit, "band audit of a training sample: audit --sample SAMPLE.zarr [--band LO:HI]");

/* ---- ultra labcheck: read-only diagnostics of a built sheet-mode segment sample (writes nothing). It rebuilds the sample's columns from
   its attributes (mesh, canvases, hold, erosion, CT level) and, in the 16 tiles the levels profile uses:
   - the iso: the build's own iso again (a check against the attribute), then for each --iso value the sheet-side finder's faces with that
     iso (and its own measured reach and reference face), against the faces with the first value: how far the face, and so the band
     [f-1, f+2], moves. Pass 1 faces only: no continuity check (sheet_post), so a few faces it would refuse are counted.
   - the papyrus side (-(du x dv)): raw-CT AUC of ink against no-ink columns by depth from the front face (where the band is) and from the
     same sheet's back face (where the ink would be if the side were flipped), and the cosine of the face's air-side normal with the
     direction to the scan's axis in xy (the centroid of material, CT >= the scan's bulk iso, per level-5 z slice of the scan): a recto
     faces the scroll's centre, which holds for a rolled scroll and not for a flat piece */
enum { LCD0 = -3, LCD1 = 6, LCB0 = -6, LCB1 = 3, LCV = 8 };   /* front depths, back depths (voxels), iso values */
/* the papyrus-side verdict from labcheck's two tests (rev2-label 2), each agree (1), disagree (-1) or undetermined (0):
   - radial: of the columns whose face's air-side normal points within 45 degrees of toward or away from the axis, the share toward; at
     least 1000 such columns, agree at 0.8 or more, disagree at 0.2 or less (segs11, 2026-12-03: 42 of 45 groups 0.96 or more, Paris4 two
     train halves 0.63 and 0.68, the flat 0500P2 piece 278 columns; none below 0.5)
   - depth AUC: the largest raw-CT AUC of ink against no-ink at the front face (depths -1..+2) against that at the back face (-3..0), at least
     500 ink columns with a back face; agree when the front's is 0.03 larger, disagree when the back's is (segs11: front - back -0.026 ..
     +0.084, the radial test agreeing on every group, so a gap of 0.03 either way is past what a correct side showed)
   verdict: -1 when either disagrees, 1 when one agrees and none disagrees, 0 otherwise */
static int side_verdict(const int64_t rad[3], double front, double back, uint64_t nback_ink, int *vr, int *va)
{
    const int64_t ta = rad[0] + rad[1];
    *vr = ta < 1000 ? 0 : rad[0] >= 0.8 * ta ? 1 : rad[0] <= 0.2 * ta ? -1 : 0;
    *va = nback_ink < 500 || fp_isnan(front) || fp_isnan(back) ? 0 : front > back + 0.03 ? 1 : back > front + 0.03 ? -1 : 0;
    return *vr < 0 || *va < 0 ? -1 : *vr > 0 || *va > 0 ? 1 : 0;
}
static int test_sideverdict(void)
{
    /* the segs11 table's extremes: 0139 w044 test (radial all toward, AUC -0.002), 0500P2 (278 away columns: too few), Paris4 2307 train
       (19607 / 9181: 0.68), 0814 test (AUC -0.026), and two flipped sides: the radial counts swapped, the AUCs swapped */
    struct { int64_t r[3]; double f, b; uint64_t nb; int want; } c[] = {
        {{46102, 0, 0}, 0.523, 0.524, 20000, 1}, {{0, 278, 41915}, 0.518, 0.521, 20000, 0}, {{19607, 9181, 11037}, 0.540, 0.530, 20000, 0},
        {{59779, 0, 0}, 0.502, 0.528, 20000, 1}, {{0, 38696, 239}, 0.526, 0.509, 20000, -1}, {{0, 278, 41915}, 0.509, 0.576, 20000, -1},
        {{0, 278, 41915}, 0.576, 0.509, 20000, 1}, {{0, 278, 41915}, 0.509, 0.576, 100, 0}};
    int bad = 0;
    for (int i = 0; i < (int)(sizeof c / sizeof *c); i++) {
        int vr, va;
        const int v = side_verdict(c[i].r, c[i].f, c[i].b, c[i].nb, &vr, &va);
        printf("  sideverdict: radial %lld / %lld, AUC front %.3f back %.3f (%llu back ink cols): radial %+d, auc %+d, verdict %+d (want %+d)\n",
               (long long)c[i].r[0], (long long)c[i].r[1], c[i].f, c[i].b, (unsigned long long)c[i].nb, vr, va, v, c[i].want);
        bad |= v != c[i].want;
    }
    return bad;
}
ULTRA_TEST(sideverdict);
typedef struct { int64_t rad[3]; double front, back; uint64_t nback_ink; int verdict, vr, va; } sidechk;
/* labcheck of the sample sp (isos: --iso's list or nullptr; want: about how many columns); R: the side tests and verdict. 0 / 1 */
static int labcheck_run(const char *sp, const char *isos, int want, sidechk *R)
{
    json *at = zarr_attrs(sp);
    const char *mesh = json_str(json_get(at, "mesh"), nullptr), *labp = json_str(json_get(at, "label"), nullptr), *mskp = json_str(json_get(at, "mask"), nullptr),
               *holdp = json_str(json_get(at, "hold"), ""), *split = json_str(json_get(at, "split"), ""), *src = json_str(json_get(at, "source_local"), nullptr),
               *normp = json_str(json_get(at, "norm"), nullptr), *face = json_str(json_get(at, "face"), ""), *isrc = json_str(json_get(at, "iso_source"), "");
    const int level = (int)json_num(json_get(at, "level"), -1), ck = (int)json_num(json_get(at, "canvas_level"), -1);
    const long long zhold = (long long)json_num(json_get(at, "zhold"), -1);
    const double aiso = json_num(json_get(at, "iso"), NAN);
    if (!mesh || !labp || !mskp || !src || !normp || strcmp(face, "sheet") || level < 0 || ck < 0 || is_tif(labp)) {
        fprintf(stderr, "labcheck: %s is not a sheet-mode sample with zarr canvases\n", sp);
        json_free(at);
        return 1;
    }
    double iv[LCV];
    int nv = 0;
    for (const char *q = isos; q && *q && nv < LCV; q += *q == ',') {
        char *e;
        iv[nv++] = strtod(q, &e);
        q = e;
    }
    norm_scan ns;
    if (target_of(normp, src, &ns)) { json_free(at); return 1; }
    job J = {.level = level, .sheet = 1, .blo = -8, .bhi = 68, .air = ns.air, .pap = ns.pap, .bulkiso = !strcmp(isrc, "bulk") || !strcmp(isrc, "bulk_fallback"), .sideonly = 1,
             .isoset = !strcmp(isrc, "given") ? aiso : 0};   /* --iso VALUE builds: the given iso again */
    char p[4200];
    snprintf(p, sizeof p, "%s/meta.json", mesh);
    FILE *f = fopen(p, "rb");
    char m[65536];
    const size_t mn = f ? fread(m, 1, sizeof m - 1, f) : 0;
    if (f) fclose(f);
    json *mj = json_parse(m, mn);
    J.s = json_num(json_at(json_get(mj, "scale"), 0), 0);
    json_free(mj);
    float *g[3] = {};
    int gw = 0, gh = 0, ok = J.s > 0;
    for (int k = 0; k < 3 && ok; k++) {
        int w, h;
        g[k] = read_f32(mesh, "xyz"[k], &w, &h);
        ok = g[k] && (!k || (w == gw && h == gh)) && w >= 2 && h >= 2;
        gw = w, gh = h;
    }
    uint8_t *lab = ok ? read_canvas(labp, ck, &J.W, &J.H) : nullptr, *msk = lab ? read_canvas(mskp, ck, &J.W, &J.H) : nullptr,
            *hold = msk && *holdp ? read_canvas(holdp, ck, &J.W, &J.H) : nullptr;
    zarr *z = msk && (!*holdp || hold) ? zarr_open(src, nullptr, 0) : nullptr;
    if (!z) {
        fprintf(stderr, "labcheck: cannot read the mesh, canvases or CT of %s\n", sp);
        json_free(at);
        return 1;
    }
    J.g[0] = g[0], J.g[1] = g[1], J.g[2] = g[2], J.gw = gw, J.gh = gh, J.s *= 1 << ck, J.co = (1 - 1.0 / (1 << ck)) / 2;
    if (hold || zhold >= 0) hold_cols(&J, hold, zhold, !strcmp(split, "train"), msk);
    free(hold);
    erode_ink(lab, msk, J.W, J.H, (1 << level) >> ck > 0 ? (1 << level) >> ck : 1, !strcmp(json_str(json_get(at, "erode"), ""), "both"));
    J.lab = lab, J.msk = msk;
    const int64_t *shape = zarr_shape(z);
    const double um = zarr_voxel_um(z);
    J.um0 = um / (1 << level);
    J.reach = um > 0 && lrint(8.64 / um) > 1 ? (int)lrint(8.64 / um) : 1;
    double mn3[3] = {DBL_MAX, DBL_MAX, DBL_MAX}, mx3[3] = {-DBL_MAX, -DBL_MAX, -DBL_MAX};
    for (size_t i = 0; i < (size_t)gw * gh; i++)
        for (int d = 0; d < 3 && g[0][i] >= 0 && g[1][i] >= 0 && g[2][i] >= 0; d++) {
            const double v = (g[2 - d][i] + 0.5) / (1 << level) - 0.5;
            mn3[d] = v < mn3[d] ? v : mn3[d], mx3[d] = v > mx3[d] ? v : mx3[d];
        }
    const json *bx = json_get(at, "box");
    int same = 1;
    for (int d = 0; d < 3; d++) {
        int64_t a = (int64_t)floor(mn3[d]) - MARGIN * J.reach, b = (int64_t)ceil(mx3[d]) + MARGIN * J.reach + 1;
        a = a < 0 ? 0 : a, b = b > shape[d] ? shape[d] : b;
        J.lo[d] = a, J.n[d] = b - a;
        same &= (int64_t)json_num(json_at(json_at(bx, d), 0), -1) == a && (int64_t)json_num(json_at(json_at(bx, d), 1), -1) == b;
    }
    printf("labcheck %s: box %s the attribute's; reach K %d\n", sp, same ? "equals" : "DIFFERS from", J.reach);
    for (int k = 0; k < 13; k++) gk[k] = (float)exp(-(k - 6) * (k - 6) / 8.0);
    tjob X = {.J = &J, .z = z, .ts = TS, .M = (int64_t)MARGIN * REACH(&J), .mu = PTHREAD_MUTEX_INITIALIZER};
    for (int d = 0; d < 3; d++) X.nt[d] = (J.n[d] + TS - 1) / TS, J.wo[d] = 0, J.bn[d] = J.n[d];
    const int64_t ncol = tile_cols(&X);
    int64_t pick[16], nm = 0;
    const int64_t np = tile_pick(&X, pick, &nm);
    const int st = lstride(nm), st2 = (int)sqrt((double)nm / want) > 1 ? (int)sqrt((double)nm / want) : 1;
    /* the levels profile, as the build took it; kept for the re-runs with each iso */
    lprof Lp = {};
    for (int64_t i = 0; i < np && !X.fail; i++) {
        job L;
        tile_box(&X, pick[i], &L);
        if (!tile_read(&X, &L)) break;
        for (int64_t q = X.start[pick[i]]; q < X.start[pick[i] + 1]; q++) {
            const int r = (int)(X.col[q] / (uint32_t)L.W), c = (int)(X.col[q] % (uint32_t)L.W);
            if (r % st == st / 2 && c % st == st / 2) lprof_col(&L, r, c, &Lp);
        }
        free((void *)L.ct);
    }
    float *pv = Lp.nc ? malloc(Lp.nc * 33 * sizeof *pv) : nullptr;
    if (pv) memcpy(pv, Lp.v, Lp.nc * 33 * sizeof *pv);
    const size_t pnc = Lp.nc;
    if (X.fail || !pv || lprof_finish(&J, &Lp)) {
        fprintf(stderr, "labcheck: CT read failed or no levels\n");
        json_free(at);
        return 1;
    }
    printf("labcheck: the build's iso again %.2f (attribute %.2f%s)\n", J.iso, aiso, fabs(J.iso - aiso) < 0.006 ? ", equal" : ", DIFFERENT");
    if (!nv) iv[nv++] = J.iso;
    job V[LCV];
    for (int v = 0; v < nv; v++) {
        V[v] = J, V[v].isoset = iv[v];
        lprof Q = {.v = malloc(pnc * 33 * sizeof *Q.v), .nc = pnc, .cap = pnc};
        memcpy(Q.v, pv, pnc * 33 * sizeof *pv);
        lprof_finish(&V[v], &Q);
    }
    free(pv);
    /* the columns: every st2-th of the picked tiles' columns in both canvas axes */
    int64_t nfound[LCV] = {}, nboth[LCV] = {}, nonly0[LCV] = {}, nonlyv[LCV] = {}, ncols = 0;
    float *dl[LCV];
    for (int v = 0; v < nv; v++) dl[v] = malloc((size_t)nm * sizeof(float));
    uint64_t (*hf)[2][256] = calloc(LCD1 - LCD0 + 1, sizeof *hf), (*hb)[2][256] = calloc(LCB1 - LCB0 + 1, sizeof *hb);
    /* the axis per level-5 z slice of the scan (level-0 voxels), from the material centroid */
    char up[4200];
    snprintf(up, sizeof up, "%s", src);
    char *sl = strrchr(up, '/');
    int64_t n5[3] = {};
    double *ay = nullptr, *ax = nullptr;
    if (sl) {
        snprintf(sl, sizeof up - (size_t)(sl - up), "/5");
        zarr *z5 = zarr_open(up, nullptr, 0);
        const int64_t *s5 = z5 ? zarr_shape(z5) : nullptr;
        uint8_t *b5 = s5 ? malloc((size_t)s5[0] * s5[1] * s5[2]) : nullptr;
        if (b5 && !zarr_read(z5, (int64_t[3]){0, 0, 0}, s5, b5)) {
            memcpy(n5, s5, sizeof n5);
            ay = malloc(n5[0] * sizeof *ay), ax = malloc(n5[0] * sizeof *ax);
            const double th = (J.air + J.pap) / 2;
            for (int64_t zz = 0; zz < n5[0]; zz++) {
                double sy = 0, sx = 0, sn = 0;
                for (int64_t y = 0; y < n5[1]; y++)
                    for (int64_t x = 0; x < n5[2]; x++)
                        if (b5[(zz * n5[1] + y) * n5[2] + x] >= th) sy += y, sx += x, sn++;
                ay[zz] = sn > 100 ? (sy / sn + 0.5) * 32 - 0.5 : NAN, ax[zz] = sn > 100 ? (sx / sn + 0.5) * 32 - 0.5 : NAN;
            }
        }
        free(b5);
        if (z5) zarr_close(z5);
    }
    int64_t rad[3] = {};   /* air-side normal toward the axis (cos > 0.7), away (< -0.7), neither; columns 200+ level-0 voxels from the axis */
    for (int64_t i = 0; i < np && !X.fail; i++) {
        job L;
        tile_box(&X, pick[i], &L);
        if (!tile_read(&X, &L)) break;
        for (int64_t q = X.start[pick[i]]; q < X.start[pick[i] + 1]; q++) {
            const int r = (int)(X.col[q] / (uint32_t)L.W), c = (int)(X.col[q] % (uint32_t)L.W);
            double P[3], N[3], a;
            if (r % st2 != st2 / 2 || c % st2 != st2 / 2 || pn(&L, r, c, P, N, &a)) continue;
            ncols++;
            double tf[LCV], tb0 = NAN;
            for (int v = 0; v < nv; v++) {
                job W = L;
                W.iso = V[v].iso, W.sreach = V[v].sreach, W.tfm = V[v].tfm, W.tfar = V[v].tfar;
                int why, jd;
                double tb = NAN;
                tf[v] = sheet_face_w(&W, P, N, &why, &tb, sheet_wmax(&W), 1, &jd);
                if (!v) tb0 = tb;
                nfound[v] += !fp_isnan(tf[v]);
                if (!fp_isnan(tf[0]) && !fp_isnan(tf[v])) dl[v][nboth[v]++] = (float)(tf[v] - tf[0]);
                nonly0[v] += !fp_isnan(tf[0]) && fp_isnan(tf[v]), nonlyv[v] += fp_isnan(tf[0]) && !fp_isnan(tf[v]);
            }
            if (fp_isnan(tf[0])) continue;
            const int ink = L.lab[(size_t)r * L.W + c] > 127;
            for (int d = LCD0; d <= LCD1; d++) {
                const float x = tri_at(&L, P, N, tf[0] + d);
                hf[d - LCD0][ink][x < 0 ? 0 : x > 255 ? 255 : (int)x]++;
            }
            if (tb0 - tf[0] != 2)   /* a closed run: the back face measured */
                for (int d = LCB0; d <= LCB1; d++) {
                    const float x = tri_at(&L, P, N, tb0 + d);
                    hb[d - LCB0][ink][x < 0 ? 0 : x > 255 ? 255 : (int)x]++;
                }
            if (ay) {
                const double s0 = 1 << level, pz = (P[0] + L.lo[0] + 0.5) * s0 - 0.5, py = (P[1] + L.lo[1] + 0.5) * s0 - 0.5, px = (P[2] + L.lo[2] + 0.5) * s0 - 0.5;
                const int64_t z5 = (int64_t)(pz / 32);
                if (z5 >= 0 && z5 < n5[0] && !fp_isnan(ay[z5])) {
                    const double dy = ay[z5] - py, dx = ax[z5] - px, rr = sqrt(dy * dy + dx * dx), nn = sqrt(N[1] * N[1] + N[2] * N[2]);
                    if (rr > 200 && nn > 1e-6) {
                        const double cs = (-N[1] * dy - N[2] * dx) / (rr * nn);   /* -N: the face's air side */
                        rad[cs > 0.7 ? 0 : cs < -0.7 ? 1 : 2]++;
                    }
                }
            }
        }
        free((void *)L.ct);
    }
    printf("labcheck: %lld columns sampled (every %d-th per canvas axis) in %lld tiles of %lld columns (sample %lld)\n", (long long)ncols, st2, (long long)np,
           (long long)nm, (long long)ncol);
    printf("LABCHECK {\"sample\": \"%s\", \"iso_built\": %.2f, \"iso_attr\": %.2f, \"box_same\": %d, \"cols\": %lld, \"variants\": [", sp, J.iso, aiso, same, (long long)ncols);
    for (int v = 0; v < nv; v++) {
        float *d = dl[v];
        const int64_t n = nboth[v];
        qsort(d, (size_t)n, sizeof *d, fcmp);
        double sa = 0, sm = 0;
        int64_t o05 = 0, o1 = 0;
        for (int64_t k = 0; k < n; k++) sa += fabsf(d[k]), sm += d[k], o05 += fabsf(d[k]) > 0.5f, o1 += fabsf(d[k]) > 1;
#define Q(x) (n ? d[(int64_t)((n - 1) * (x))] : NAN)
        printf("%s{\"iso\": %.2f, \"sreach\": %.1f, \"found\": %lld, \"both\": %lld, \"lost\": %lld, \"gained\": %lld, \"mean\": %.3f, \"mean_abs\": %.3f,"
               " \"p5\": %.3f, \"p25\": %.3f, \"p50\": %.3f, \"p75\": %.3f, \"p95\": %.3f, \"over_half\": %.4f, \"over_1\": %.4f}", v ? ", " : "", V[v].iso, V[v].sreach,
               (long long)nfound[v], (long long)n, (long long)nonly0[v], (long long)nonlyv[v], n ? sm / n : NAN, n ? sa / n : NAN, Q(0.05), Q(0.25), Q(0.5), Q(0.75),
               Q(0.95), n ? (double)o05 / n : NAN, n ? (double)o1 / n : NAN);
#undef Q
        free(d);
    }
    printf("], \"auc_front\": [");
    for (int d = LCD0; d <= LCD1; d++) printf("%s%.4f", d > LCD0 ? ", " : "", auc(hf[d - LCD0][1], hf[d - LCD0][0]));
    printf("], \"auc_back\": [");
    for (int d = LCB0; d <= LCB1; d++) printf("%s%.4f", d > LCB0 ? ", " : "", auc(hb[d - LCB0][1], hb[d - LCB0][0]));
    uint64_t nb0 = 0, nb1 = 0;
    for (int v = 0; v < 256; v++) nb0 += hb[0][0][v], nb1 += hb[0][1][v];
    R->front = R->back = -1;
    for (int d = -1; d <= 2; d++) R->front = fmax(R->front, auc(hf[d - LCD0][1], hf[d - LCD0][0]));
    for (int d = -3; d <= 0; d++) R->back = fmax(R->back, auc(hb[d - LCB0][1], hb[d - LCB0][0]));
    memcpy(R->rad, rad, sizeof rad), R->nback_ink = nb1;
    R->verdict = side_verdict(rad, R->front, R->back, nb1, &R->vr, &R->va);
    printf("], \"back_cols\": [%llu, %llu], \"radial\": [%lld, %lld, %lld], \"axis\": %d, \"side_verdict\": %d, \"side_radial\": %d, \"side_auc\": %d}\n",
           (unsigned long long)nb0, (unsigned long long)nb1, (long long)rad[0], (long long)rad[1], (long long)rad[2], ay != nullptr, R->verdict, R->vr, R->va);
    free(hf), free(hb), free(ay), free(ax), free(X.start), free(X.col), free(lab), free(msk), free(g[0]), free(g[1]), free(g[2]);
    zarr_close(z);
    json_free(at);
    return 0;
}
static int labcheck(int argc, char **argv)
{
    const char *sp = nullptr, *isos = nullptr;
    int want = 40000;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--sample")) sp = argv[i + 1];
        else if (!strcmp(argv[i], "--iso")) isos = argv[i + 1];
        else if (!strcmp(argv[i], "--cols")) want = atoi(argv[i + 1]);
        else sp = nullptr, i = argc;
    }
    if (!sp || want < 100) {
        fprintf(stderr, "usage: ultra labcheck --sample SAMPLE.zarr [--iso A,B,...] [--cols N]   (read-only)\n");
        return 2;
    }
    sidechk R;
    return labcheck_run(sp, isos, want, &R);
}
/* after a sheet build: labcheck's side tests on the written sample, recorded as "side_check" (agrees / disagrees / undetermined / not run)
   with the numbers; a disagreement is a WARNING on stderr, the build still stands (the side is a label-content question for the user) */
static int side_check_build(const char *out)
{
    sidechk R = {};
    const int rc = labcheck_run(out, nullptr, 20000, &R);
    char v[5][96];
    snprintf(v[0], sizeof v[0], "\"%s\"", rc ? "not run" : R.verdict > 0 ? "agrees" : R.verdict < 0 ? "disagrees" : "undetermined");
    snprintf(v[1], sizeof v[1], "[%lld, %lld, %lld]", (long long)R.rad[0], (long long)R.rad[1], (long long)R.rad[2]);
    snprintf(v[2], sizeof v[2], "[%.4f, %.4f]", rc ? -1.0 : R.front, rc ? -1.0 : R.back);
    snprintf(v[3], sizeof v[3], "%llu", (unsigned long long)R.nback_ink);
    snprintf(v[4], sizeof v[4], "[%d, %d]", R.vr, R.va);
    if (!rc && R.verdict < 0)
        fprintf(stderr, "label: WARNING: the papyrus side -(du x dv) disagrees with the %s test (radial toward / away the axis %lld / %lld; ink AUC front %.4f,"
                        " back %.4f): the ink may be on the other face of this sheet. Recorded as side_check \"disagrees\"; ask before training on it\n",
                R.vr < 0 && R.va < 0 ? "radial and the depth-AUC" : R.vr < 0 ? "radial" : "depth-AUC", (long long)R.rad[0], (long long)R.rad[1], R.front, R.back);
    printf("side check: %s (radial %+d, depth AUC %+d)\n", v[0], R.vr, R.va);
    return set_attrs(out, 5, (const char *[]){"side_check", "side_radial", "side_auc_front_back", "side_back_ink_cols", "side_votes"},
                     (const char *[]){v[0], v[1], v[2], v[3], v[4]});
}
ULTRA_CMD(labcheck, labcheck, "read-only diagnostics of a sheet-mode segment sample: face shift between isos, papyrus-side checks: labcheck --sample SAMPLE.zarr [--iso A,B,...] [--cols N]");

#include <ftw.h>
static int lrm_cb(const char *p, const struct stat *st, int f, struct FTW *w) { (void)st, (void)w; return f == FTW_DP ? rmdir(p) : unlink(p); }
/* the tiled pass (tiles of 32 voxels, 27 of them, against the margin 48) gives the whole-box pass's side, iso, faces and band, voxel for voxel,
   written as the sparse ink / dep arrays */
static int test_tiled(const job *J, const uint8_t *ct, int B)
{
    char d[96], p[160];
    snprintf(d, sizeof d, "/tmp/ultra_test_tiled.%d", (int)getpid());
    const int64_t n[3] = {B, B, B};
    const int ch[3] = {32, 32, 32};
    snprintf(p, sizeof p, "%s/ct", d);
    zarr *zc = zarr_create(p, 0, n, ch, 0, 8, nullptr);
    int bad = !zc || zarr_write(zc, (int64_t[3]){0, 0, 0}, n, ct);
    zarr_close(zc);
    zarr *z = nullptr, *zi = nullptr, *zd = nullptr;
    if (!bad) z = zarr_open(p, nullptr, 0);
    snprintf(p, sizeof p, "%s/ink", d), zi = zarr_create(p, 0, n, (const int[3]){CH, CH, CH}, 1, 8, nullptr);
    snprintf(p, sizeof p, "%s/dep", d), zd = zarr_create(p, 0, n, (const int[3]){CH, CH, CH}, 1, 8, nullptr);
    job T = {.g = {J->g[0], J->g[1], J->g[2]}, .gw = J->gw, .gh = J->gh, .s = J->s, .W = J->W, .H = J->H, .lab = J->lab, .msk = J->msk,
             .n = {B, B, B}, .um0 = J->um0};
    uint8_t *img = nullptr;
    int64_t nb = 0, ni = 0;
    bad = bad || !z || !zi || !zd || build_tiled(&T, z, nullptr, zi, zd, 32, &img, &nb, &ni);
    zarr_close(zi), zarr_close(zd), zarr_close(z);
    int64_t diff = 0, nw = 0, fd = 0;
    uint8_t *bi = malloc((size_t)B * B * B), *bd = malloc((size_t)B * B * B);
    if (!bad) {
        snprintf(p, sizeof p, "%s/ink", d), zi = zarr_open(p, nullptr, 0);
        snprintf(p, sizeof p, "%s/dep", d), zd = zarr_open(p, nullptr, 0);
        bad = !zi || !zd || zarr_read(zi, (int64_t[3]){0, 0, 0}, n, bi) || zarr_read(zd, (int64_t[3]){0, 0, 0}, n, bd);
        zarr_close(zi), zarr_close(zd);
        for (int64_t z0 = 0; !bad && z0 < B; z0++)
            for (int64_t y = 0; y < B; y++)
                for (int64_t x = 0; x < B; x++) {
                    const uint16_t s = work_at(J, z0, y, x);
                    const size_t q = (size_t)(z0 * B + y) * B + x;
                    nw += s != NONE;
                    diff += s == NONE ? bd[q] != 0 : bd[q] != (uint8_t)s || bi[q] != (s >> 8 & 1 ? LABEL_INK : LABEL_NO);
                }
        for (int i = 0; i < J->W * J->H; i++) fd += !(fp_isnan(J->face[i]) && fp_isnan(T.face[i])) && J->face[i] != T.face[i];
    }
    printf("label test, tiled: side %+d iso %.2f; %lld band voxels (%lld written), %lld differ from the whole-box pass; faces differing %lld\n", T.side, T.iso,
           (long long)nw, (long long)nb, (long long)diff, (long long)fd);
    bad = bad || T.side != J->side || T.iso != J->iso || diff || fd || nb != nw;
    if (T.work) unbuild(&T);
    free(img), free(bi), free(bd);
    nftw(d, lrm_cb, 16, FTW_DEPTH | FTW_PHYS);
    return bad;
}

/* analytic tilted plane: CT step at sd = 0 (tanh), mesh 3 voxels into the air with du x dv pointing to the air; dep must equal the
   signed distance to within a quarter voxel, the band must be filled over sd in [-8, 24) under the mask, nothing elsewhere */
int test_label(void)
{
    enum { B = 80, G = 9 };
    const double c0[3] = {30, 40, 40}, sp = 2.4;
    double nv[3] = {1, 0.3, -0.5}, nl = sqrt(1 + 0.09 + 0.25), u[3], v[3];
    for (int d = 0; d < 3; d++) nv[d] /= nl;
    u[0] = nv[1], u[1] = -nv[0], u[2] = 0;   /* n x (0, 0, 1) */
    nl = sqrt(u[0] * u[0] + u[1] * u[1]);
    u[0] /= nl, u[1] /= nl;
    v[0] = nv[1] * u[2] - nv[2] * u[1], v[1] = nv[2] * u[0] - nv[0] * u[2], v[2] = nv[0] * u[1] - nv[1] * u[0];   /* n x u, u x v = n */
    float *g[3];
    for (int k = 0; k < 3; k++) g[k] = malloc(sizeof(float) * G * G);
    for (int i = 0; i < G; i++)       /* row: along u; column: along v, so du x dv = v x u = -n */
        for (int j = 0; j < G; j++)
            for (int d = 0; d < 3; d++) g[2 - d][i * G + j] = (float)(c0[d] - 3 * nv[d] + (i - 4) * sp * u[d] + (j - 4) * sp * v[d]);
    uint8_t *ct = malloc(B * B * B);
    for (int z = 0; z < B; z++)
        for (int y = 0; y < B; y++)
            for (int x = 0; x < B; x++) {
                double sd = (z - c0[0]) * nv[0] + (y - c0[1]) * nv[1] + (x - c0[2]) * nv[2];
                ct[(z * B + y) * B + x] = (uint8_t)lround(100 + 80 * tanh(sd / 1.5));
            }
    job J = {.g = {g[0], g[1], g[2]}, .gw = G, .gh = G, .s = 0.2, .W = 41, .H = 41, .ct = ct, .n = {B, B, B}, .um0 = 8};
    uint8_t lab[41 * 41], msk[41 * 41];
    for (int i = 0; i < 41 * 41; i++) lab[i] = i % 41 < 20 ? 255 : 0, msk[i] = i / 41 < 4 ? 0 : 255;
    J.lab = lab, J.msk = msk;
    int bad = build(&J) || J.side != -1 || fabs(J.iso - 100) > 3;
    int64_t nlab = 0, nface = 0, wrong = 0, holes = 0, extra = 0, inkbad = 0, nw = 0;
    for (int r = 0; r < 41; r++) nlab += J.rs[r].n, nface += J.rs[r].nf;
    double emax = 0;
    for (int z = 0; z < B; z++)
        for (int y = 0; y < B; y++)
            for (int x = 0; x < B; x++) {
                double p[3] = {z - c0[0] + 3 * nv[0], y - c0[1] + 3 * nv[1], x - c0[2] + 3 * nv[2]}, sd = -3, a = 0, b = 0;
                for (int d = 0; d < 3; d++) sd += p[d] * nv[d], a += p[d] * u[d], b += p[d] * v[d];
                double r = (a / sp + 4) / 0.2, c = (b / sp + 4) / 0.2;
                uint16_t s = work_at(&J, z, y, x);
                if (s == NONE) {
                    holes += sd >= -7.5 && sd < 23.5 && r >= 6 && r <= 38 && c >= 2 && c <= 38;
                    continue;
                }
                nw++;
                double e = fabs(((s & 255) - LABEL_DEP0) / 4.0 - sd);
                emax = e > emax ? e : emax;
                wrong += e > 0.25;
                extra += sd < -8.87 || sd > 24.62 || r < 2.19 || r > 41.81 || c < -1.81 || c > 41.81;   /* a sample reaches 0.866 voxel = 1.8 px */
                inkbad += (c < 17 && !(s >> 8 & 1)) || (c > 22 && (s >> 8 & 1));
            }
    printf("label test: side %+d iso %.2f; faces %ld / %ld px; written %ld voxels, dep max error %.3f voxel, >1/4: %ld, holes %ld, "
           "outside the band %ld, wrong ink %ld\n", J.side, J.iso, nface, nlab, nw, emax, wrong, holes, extra, inkbad);
    bad |= nface != nlab || nlab != 37 * 41 || wrong || holes || extra || inkbad || nw < 10000;
    bad |= test_tiled(&J, ct, B);
    /* the face search stops at the mask: CT 0 right in front of the face (sd < -1) leaves no face; CT 0 deep in the papyrus (sd > 6) does
       not matter */
    for (int cs = 0; cs < 2; cs++) {
        uint8_t *m = malloc(B * B * B);
        for (int z = 0; z < B; z++)
            for (int y = 0; y < B; y++)
                for (int x = 0; x < B; x++) {
                    double sd = (z - c0[0]) * nv[0] + (y - c0[1]) * nv[1] + (x - c0[2]) * nv[2];
                    m[(z * B + y) * B + x] = (cs ? sd > 6 : sd < -1) ? 0 : ct[(z * B + y) * B + x];
                }
        J.ct = m;
        int found = 0, mk = 0, n = 0;
        for (int r = 4; r < 41; r++)
            for (int c = 0; c < 41; c++) {
                double P[3], N[3], a;
                if (pn(&J, r, c, P, N, &a)) continue;
                int k;
                n++, found += !fp_isnan(find_face(&J, P, N, &k)), mk += k == NF_MASK;
            }
        printf("label test, mask %s: faces %d / %d, profiles touching the mask %d\n", cs ? "sd > 6" : "sd < -1", found, n, mk);
        bad |= mk != n || found != (cs ? n : 0);
        J.ct = ct;
        free(m);
    }
    int lo, hi;
    band_of((const double[NAB]){0.51, 0.5, 0.49, 0.44, 0.40, 0.46, 0.57, 0.59, 0.56, 0.54, 0.54, 0.6}, 7, 0, NAB - 1, &lo, &hi);
    bad |= lo != 6 || hi != 8;
    unbuild(&J);
    free(ct), free(g[0]), free(g[1]), free(g[2]);
    return bad;
}
ULTRA_TEST(label);

/* ultra target: R_void from the two fragment scans' measurements (2 and 2), attributes replaced in either spacing, wrong or valley-less
   measurements refused */
static int test_target(void)
{
    int bad = rvoid_of(55.57, 138.77, 0.434, 0.775) != 2 || rvoid_of(52.01, 134.23, 0.351, 0.642) != 2 || rvoid_of(50, 150, 1, 1.5) != 4;
    char d[96], g[160], j[160];
    snprintf(d, sizeof d, "/tmp/ultra_test_target.%d", (int)getpid());
    snprintf(g, sizeof g, "%s/s.zarr", d);
    snprintf(j, sizeof j, "%s/PHerc0343P__20250521134555-8.640um.json", d);
    mkdir(d, 0777);
    bad |= zarr_group_create(g, 0, "{\"source_url\":\"x/PHerc0343P/volumes/20250521134555-8.640um/0\",\"void_below\":80,\"void_radius\": 2, \"band\": [1, 3],\"z\":1}");
    FILE *f = fopen(j, "w");
    fprintf(f, "{\"scan\": \"s\", \"level_um\": 8.64, \"air\": {\"v\": 55.57}, \"papyrus\": {\"v\": 138.77}, \"noise\": {\"v\": 0.434}, \"blur\": {\"v\": 0.775}, \"tvoid\": {\"v\": 72.0}, \"window\": {\"lo\": -0.03, \"hi\": 0.145}}");
    fclose(f);
    char *av[] = {"target", "--sample", g, "--norm", j};
    bad |= target(5, av);
    json *a = zarr_attrs(g);
    bad |= !a || json_num(json_get(a, "void_below"), 0) != 72 || json_num(json_get(a, "void_radius"), 0) != 2 || json_num(json_get(a, "scan_air"), 0) != 55.57 ||
           json_num(json_get(a, "scan_blur"), 0) != 0.775 || json_num(json_at(json_get(a, "band"), 1), 0) != 3 || json_num(json_get(a, "z"), 0) != 1 ||
           strcmp(json_str(json_get(a, "norm"), ""), j);
    json_free(a);
    bad |= set_band(g, 2, 4) || target(5, av);   /* again: still one of each key */
    char p[200], x[160];
    snprintf(x, sizeof x, "%s/x.json", d);
    snprintf(p, sizeof p, "%s/.zattrs", g);
    f = fopen(p, "r");
    char t[4096] = {};
    bad |= !f || !fread(t, 1, sizeof t - 1, f);
    if (f) fclose(f);
    const char *k = strstr(t, "\"void_below\"");
    bad |= !k || strstr(k + 1, "\"void_below\"") || !strstr(t, "\"band\": [2, 4]") || strstr(t, "\"band\": [1, 3]");
    norm_scan ns;
    bad |= !target_of(x, "x/PHerc0343P/volumes/20250521134555-8.640um/0", &ns);   /* the JSON names another volume */
    snprintf(j, sizeof j, "%s/PHerc0500P2__20250820143440-9.362um.json", d);
    f = fopen(j, "w");
    fprintf(f, "{\"scan\": \"s\", \"level_um\": 8.64, \"air\": {\"v\": 52}, \"papyrus\": {\"v\": 134}, \"noise\": {\"v\": 0.3}, \"blur\": {\"v\": 0.6}, \"tvoid\": {\"v\": null}, \"window\": {\"lo\": -0.03, \"hi\": 0.145}}");
    fclose(f);
    bad |= !target_of(j, "x/PHerc0500P2/volumes/20250820143440-9.362um/0", &ns);   /* no valley */
    printf("target test: %s\n", bad ? "FAILED" : "R_void 2 and 2 on the fragment scans; attributes replaced; refusals");
    remove(p), remove(j);
    snprintf(j, sizeof j, "%s/PHerc0343P__20250521134555-8.640um.json", d);
    remove(j);
    snprintf(p, sizeof p, "%s/.zgroup", g), remove(p), remove(g), remove(d);
    return bad;
}
ULTRA_TEST(target);

/* ---- segstat: what a published segment's canvas arrays hold (inklabels, supervision, validation at one pyramid level), to decide how
   they become targets: value histograms and the overlaps of ink, supervision and validation, in canvas px of that level ---- */
static int segstat(int argc, char **argv)
{
    const char *dir = nullptr;
    int lv = 2;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--labels")) dir = argv[i + 1];
        else if (!strcmp(argv[i], "--level")) lv = atoi(argv[i + 1]);
        else { fprintf(stderr, "segstat: unknown %s\n", argv[i]); return 1; }
    }
    if (!dir) { fprintf(stderr, "usage: ultra segstat --labels DIR (holding inklabels.zarr, supervision.zarr, validation.zarr) [--level K]\n"); return 1; }
    const char *nm[3] = {"inklabels", "supervision", "validation"};
    zarr *z[3] = {};
    uint8_t *a[3] = {};
    int64_t sh[3] = {};
    for (int k = 0; k < 3; k++) {
        char p[1024];
        snprintf(p, sizeof p, "%s/%s.zarr/%d", dir, nm[k], lv);
        if (!(z[k] = zarr_open(p, nullptr, 0))) { if (k < 2) { fprintf(stderr, "segstat: %s: cannot open\n", p); return 1; } continue; }
        const int64_t *s = zarr_shape(z[k]);
        if (!k) memcpy(sh, s, sizeof sh);
        else if (s[1] != sh[1] || s[2] != sh[2]) { fprintf(stderr, "segstat: %s: shape differs from inklabels\n", p); return 1; }
        a[k] = malloc((size_t)(sh[1] * sh[2]));
        if (zarr_read(z[k], (int64_t[3]){0, 0, 0}, (int64_t[3]){1, sh[1], sh[2]}, a[k])) { fprintf(stderr, "segstat: %s: read failed\n", p); return 1; }
        int64_t h[256] = {};
        for (int64_t v = 0; v < sh[1] * sh[2]; v++) h[a[k][v]]++;
        printf("%s level %d (%lld x %lld px):", nm[k], lv, (long long)sh[1], (long long)sh[2]);
        for (int b = 0; b < 256; b++) if (h[b]) printf(" %d:%lld", b, (long long)h[b]);
        printf("\n");
    }
    int64_t c[8] = {};   /* by (ink, supervision, validation) > 127 */
    for (int64_t v = 0; v < sh[1] * sh[2]; v++) c[(a[0][v] > 127) | (a[1][v] > 127) << 1 | (a[2] && a[2][v] > 127) << 2]++;
    printf("px by ink / supervision / validation (> 127):\n");
    for (int i = 0; i < 8; i++) printf("  %s %s %s %lld\n", i & 1 ? "ink" : "---", i & 2 ? "sup" : "---", i & 4 ? "val" : "---", (long long)c[i]);
    for (int k = 0; k < 3; k++) free(a[k]), zarr_close(z[k]);
    return 0;
}
ULTRA_CMD(segstat, segstat, "a published segment's canvas arrays: segstat --labels DIR (inklabels.zarr, supervision.zarr, validation.zarr) [--level K]");

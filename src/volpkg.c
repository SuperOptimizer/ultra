/* DLS fragment scans (Diamond Light Source 2023, Frag1-6; docs/SCANS.md "DLS fragment scans"): the two steps that put a volpkg on
   the form `ultra label` reads.

   ultra resample: a u8 CT store at um -> um * num / den by the box (area) average, a detector pixel num/den times as wide, with an
       optional linear level map (the measured air and papyrus of the source onto the evaluation scans'); v2 group, 6 levels.
       Output voxel j covers source [j num/den, (j + 1) num/den) (voxel i = [i, i + 1)), so its centre is source (j + 0.5) num/den - 0.5.
       --zero mask (the ESRF stores): 0 is the mask, zeros are left out of the mean, a cell less than half covered by real voxels is 0.
       --zero real (the DLS stores, whose air is clipped at 0 and which have no mask): every voxel counts. A real cell is never 0, except a
       border cell less than half inside the source array (what lies outside the array is unknown, as under --zero mask).
   ultra volpkg: the volpkg's per-pixel map (.ppm: x, y, z, nx, ny, nz doubles per canvas px, level-0 voxels of the scan the surface
       was segmented in; all 0 = unmapped) -> tifxyz_raw in voxels of the resampled store, and the label / mask PNGs drawn on that
       canvas -> inklabels_raw.tif / mask_raw.tif. No registration: the labels were drawn on this canvas. */
#include "ultra.h"
#include "fp.h"
#include "json.h"
#include "norm.h"
#include "png.h"
#include "register.h"
#include "tiff.h"
#include "zarr.h"
#include <dirent.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define CH 128

/* ---- resample ---- */

/* per output index: the first source index and up to MAXT weights (source lengths inside the cell) */
#define MAXT 8
typedef struct { int64_t i0; int n; float w[MAXT]; } tap;
static int taps_of(int64_t j, int num, int den, tap *t)
{
    /* the cell [j num, (j + 1) num) in units of 1/den source voxels */
    const int64_t a = j * num, b = (j + 1) * num;
    t->i0 = a / den, t->n = 0;
    for (int64_t i = t->i0; i * den < b; i++) {
        const int64_t lo = i * den > a ? i * den : a, hi = (i + 1) * den < b ? (i + 1) * den : b;
        if (t->n == MAXT) return -1;
        t->w[t->n++] = (float)(hi - lo) / (float)den;
    }
    return 0;
}

typedef struct {
    zarr *in, *out;
    int num, den, zreal;
    int64_t so[3], oo[3];     /* shapes */
    double ga, gb;            /* out = ga * mean + gb */
    atomic_long next;
    atomic_int fail;
    int64_t nch[3];
    atomic_long hist[256];
} rjob;

/* one output box (lo, n) from src: the weighted mean of the nonzero source voxels. src is the source box starting at sl with shape sn. */
static void resample_box(const uint8_t *src, const int64_t sl[3], const int64_t sn[3], const int64_t lo[3], const int64_t n[3], int num, int den, int zreal,
                         double ga, double gb, uint8_t *dst)
{
    tap *tp[3];
    for (int d = 0; d < 3; d++) {
        tp[d] = malloc(sizeof(tap) * (size_t)n[d]);
        for (int64_t j = 0; j < n[d]; j++) taps_of(lo[d] + j, num, den, &tp[d][j]);
    }
    const float full = (float)num / (float)den, half = 0.5f * full * full * full;
    /* x, then y, then z; two planes of floats: sum of w v over nonzero v, sum of w over nonzero v */
    const size_t n1 = (size_t)sn[0] * sn[1] * n[2], n2 = (size_t)sn[0] * n[1] * n[2];
    float *a = malloc(n1 * 8), *b = malloc(n2 * 8);
    for (int64_t z = 0; z < sn[0]; z++)
        for (int64_t y = 0; y < sn[1]; y++) {
            const uint8_t *s = src + ((size_t)z * sn[1] + y) * sn[2];
            float *o = a + ((size_t)z * sn[1] + y) * n[2] * 2;
            for (int64_t x = 0; x < n[2]; x++) {
                const tap *t = &tp[2][x];
                float sv = 0, sw = 0;
                for (int k = 0; k < t->n; k++) {
                    const int64_t i = t->i0 + k - sl[2];
                    const uint8_t v = i >= 0 && i < sn[2] ? s[i] : 0;
                    sv += t->w[k] * v, sw += v || (zreal && i >= 0 && i < sn[2]) ? t->w[k] : 0;
                }
                o[2 * x] = sv, o[2 * x + 1] = sw;
            }
        }
    for (int64_t z = 0; z < sn[0]; z++)
        for (int64_t y = 0; y < n[1]; y++) {
            const tap *t = &tp[1][y];
            float *o = b + ((size_t)z * n[1] + y) * n[2] * 2;
            memset(o, 0, (size_t)n[2] * 8);
            for (int k = 0; k < t->n; k++) {
                const int64_t i = t->i0 + k - sl[1];
                if (i < 0 || i >= sn[1]) continue;
                const float *s = a + ((size_t)z * sn[1] + i) * n[2] * 2, w = t->w[k];
                for (int64_t x = 0; x < 2 * n[2]; x++) o[x] += w * s[x];
            }
        }
    float *row = malloc((size_t)n[2] * 8);
    for (int64_t z = 0; z < n[0]; z++) {
        const tap *t = &tp[0][z];
        for (int64_t y = 0; y < n[1]; y++) {
            memset(row, 0, (size_t)n[2] * 8);
            for (int k = 0; k < t->n; k++) {
                const int64_t i = t->i0 + k - sl[0];
                if (i < 0 || i >= sn[0]) continue;
                const float *s = b + ((size_t)i * n[1] + y) * n[2] * 2, w = t->w[k];
                for (int64_t x = 0; x < 2 * n[2]; x++) row[x] += w * s[x];
            }
            uint8_t *o = dst + ((size_t)z * n[1] + y) * n[2];
            for (int64_t x = 0; x < n[2]; x++) {
                const float sv = row[2 * x], sw = row[2 * x + 1];
                if (sw < half) { o[x] = 0; continue; }
                const double v = ga * (double)(sv / sw) + gb;
                o[x] = (uint8_t)(v < 1 ? 1 : v > 255 ? 255 : lrint(v));
            }
        }
    }
    free(row), free(a), free(b);
    for (int d = 0; d < 3; d++) free(tp[d]);
}

static void *rmain(void *u)
{
    rjob *j = u;
    const int64_t nc = j->nch[0] * j->nch[1] * j->nch[2];
    uint8_t *dst = malloc((size_t)CH * CH * CH), *src = nullptr;
    size_t cap = 0;
    long hist[256] = {0};
    for (int64_t c; (c = atomic_fetch_add(&j->next, 1)) < nc && !j->fail;) {
        const int64_t ci[3] = {c / (j->nch[1] * j->nch[2]), c / j->nch[2] % j->nch[1], c % j->nch[2]};
        int64_t lo[3], n[3], sl[3], sn[3];
        size_t ns = 1;
        for (int d = 0; d < 3; d++) {
            lo[d] = ci[d] * CH, n[d] = lo[d] + CH > j->oo[d] ? j->oo[d] - lo[d] : CH;
            sl[d] = lo[d] * j->num / j->den;
            int64_t e = ((lo[d] + n[d]) * j->num + j->den - 1) / j->den;
            e = e > j->so[d] ? j->so[d] : e;
            sn[d] = e - sl[d], ns *= (size_t)sn[d];
        }
        if (ns > cap) free(src), src = malloc(cap = ns);
        if (!src || zarr_read(j->in, sl, sn, src)) { j->fail = 1; break; }
        resample_box(src, sl, sn, lo, n, j->num, j->den, j->zreal, j->ga, j->gb, dst);
        const size_t nv = (size_t)n[0] * n[1] * n[2];
        for (size_t i = 0; i < nv; i++) hist[dst[i]]++;
        if (zarr_write(j->out, lo, n, dst)) { j->fail = 1; break; }
        if (c % 256 == 255) fprintf(stderr, "resample: chunk %ld / %ld\n", c + 1, nc);
    }
    for (int v = 0; v < 256; v++) atomic_fetch_add(&j->hist[v], hist[v]);
    free(dst), free(src);
    return nullptr;
}

/* the evaluation scans' median air and papyrus at this voxel size, from the ultra norm JSONs in dir */
static int eval_levels(const char *dir, double um, norm_recipe *t, int *nused)
{
    DIR *d = opendir(dir);
    if (!d) return -1;
    norm_scan *e = malloc(sizeof(norm_scan) * 64);
    int n = 0;
    for (struct dirent *f; (f = readdir(d)) && n < 64;) {
        char p[4096];
        const size_t l = strlen(f->d_name);
        if (l < 6 || strcmp(f->d_name + l - 5, ".json")) continue;
        snprintf(p, sizeof p, "%s/%s", dir, f->d_name);
        if (!norm_load(p, &e[n]) && e[n].eval && (um == 0 || fabs(e[n].um - um) < 0.01 * um)) n++;
    }
    closedir(d);
    norm_jitter j;
    if (n) norm_target(e, n, um, t, &j);
    free(e);
    *nused = n;
    return n ? 0 : -1;
}

static int cmd_resample(int argc, char **argv)
{
    const char *in = nullptr, *out = nullptr, *levels = nullptr, *target = nullptr, *kev = "", *note = "", *anchor = nullptr;
    int num = 0, den = 0, zreal = -1;
    for (int i = 1; i + 1 < argc; i += 2) {
        const char *k = argv[i], *v = argv[i + 1];
        if (!strcmp(k, "--in")) in = v;
        else if (!strcmp(k, "--out")) out = v;
        else if (!strcmp(k, "--num")) num = atoi(v);
        else if (!strcmp(k, "--den")) den = atoi(v);
        else if (!strcmp(k, "--levels")) levels = v;
        else if (!strcmp(k, "--target")) target = v;
        else if (!strcmp(k, "--kev")) kev = v;
        else if (!strcmp(k, "--note")) note = v;
        else if (!strcmp(k, "--anchor")) anchor = v;
        else if (!strcmp(k, "--zero") && (!strcmp(v, "mask") || !strcmp(v, "real"))) zreal = v[0] == 'r';
        else in = nullptr, i = argc;
    }
    if (!in || !out || zreal < 0 || num <= 0 || den <= 0 || num < den || num > MAXT * den - den || (levels && !target) || (levels && anchor) || argc % 2 != 1) {
        fprintf(stderr, "usage: ultra resample --in STORE --num N --den D --zero mask|real --out GROUP [--levels PRELIM_NORM.json --target NORM_DIR]\n"
                        "       [--anchor S0:T0,S1:T1 [--target NORM_DIR]] [--kev E] [--note TEXT]\n"
                        "  voxel size x N/D (N >= D) by the box average; --zero: 0 is the mask (left out of the mean) or a real value (DLS: clipped air);\n"
                        "  --levels: the ultra norm JSON of an unmapped resample of the same scan, its\n"
                        "  air and papyrus are mapped linearly onto the median of the evaluation scans of the output voxel size in NORM_DIR;\n"
                        "  --anchor: the linear map through two points, source level S -> T; T0 may be \"eval\": the evaluation scans' median air in NORM_DIR\n"
                        "  (of the output voxel size, or of all of them when none has it)\n");
        return 2;
    }
    char p[4200];
    snprintf(p, sizeof p, "%s/0", in);
    rjob j = {.in = zarr_open(p, nullptr, 0), .num = num, .den = den, .zreal = zreal, .ga = 1, .gb = 0};
    if (!j.in) return 1;
    const double um0 = zarr_voxel_um(j.in), um = um0 * num / den;
    if (!(um0 > 0)) return fprintf(stderr, "resample: %s has no voxel size\n", p), 1;
    double sa = NAN, sp = NAN, ta = NAN, tp = NAN;
    int nev = 0;
    if (levels) {
        norm_scan s;
        norm_recipe t;
        if (norm_load(levels, &s) || !(s.pap > s.air)) return fprintf(stderr, "resample: no air / papyrus in %s\n", levels), 1;
        if (fabs(s.level_um - um) > 0.01 * um) return fprintf(stderr, "resample: %s was measured at %g um, not %g\n", levels, s.level_um, um), 1;
        if (eval_levels(target, um, &t, &nev)) return fprintf(stderr, "resample: no evaluation scan of %g um in %s\n", um, target), 1;
        sa = s.air, sp = s.pap, ta = t.air, tp = t.pap;
        j.ga = (tp - ta) / (sp - sa), j.gb = ta - j.ga * sa;
    }
    if (anchor) {
        char t0[32] = "";
        norm_recipe t;
        if (sscanf(anchor, "%lf:%31[^,],%lf:%lf", &sa, t0, &sp, &tp) != 4 || !(sp > sa)) return fprintf(stderr, "resample: --anchor S0:T0,S1:T1\n"), 2;
        if (!strcmp(t0, "eval")) {
            if (!target || (eval_levels(target, um, &t, &nev) && eval_levels(target, 0, &t, &nev))) return fprintf(stderr, "resample: no evaluation scan in --target\n"), 1;
            ta = t.air;
        } else ta = atof(t0);
        j.ga = (tp - ta) / (sp - sa), j.gb = ta - j.ga * sa;
    }
    for (int d = 0; d < 3; d++) {
        j.so[d] = zarr_shape(j.in)[d], j.oo[d] = j.so[d] * den / num;
        j.nch[d] = (j.oo[d] + CH - 1) / CH;
        if (j.oo[d] < 1) return fprintf(stderr, "resample: empty output\n"), 1;
    }
    printf("resample %s %s, %g um, (%ld, %ld, %ld) -> %g um, (%ld, %ld, %ld); level map out = %.6f in %+.4f", p, zarr_codec(j.in), um0, j.so[0], j.so[1], j.so[2],
           um, j.oo[0], j.oo[1], j.oo[2], j.ga, j.gb);
    if (levels) printf(" (air %.2f -> %.2f, papyrus %.2f -> %.2f; target: median of %d evaluation scans)", sa, ta, sp, tp, nev);
    if (anchor) printf(" (anchors %.2f -> %.2f, %.2f -> %.2f; evaluation scans used for the first: %d)", sa, ta, sp, tp, nev);
    printf("\n");
    /* the attributes as text: open_memstream, not fmemopen into a caller's buffer (microc's fmemopen writes to a file of its own and never
       back into the buffer, so the group got whatever the stack held and refused it: "cannot create group") */
    char *at = nullptr;
    size_t atn = 0;
    FILE *af = open_memstream(&at, &atn);
    if (!af) return fprintf(stderr, "resample: no memory\n"), 1;
    json_fprintf(af, "{\"tool\": \"ultra resample\", \"source\": \"%s\", \"source_voxel_size_um\": %.9g, \"voxel_size_um\": %.9g, \"factor\": [%d, %d], \"zero\": \"%s\", \"energy_kev\": \"%s\", "
                     "\"level_map\": {\"gain\": %.9g, \"offset\": %.9g, \"source_air\": %.4f, \"source_papyrus\": %.4f, \"target_air\": %.4f, \"target_papyrus\": %.4f, "
                     "\"levels\": \"%s\", \"target\": \"%s\"}, \"note\": \"%s\"}", p, um0, um, num, den, zreal ? "real" : "mask", kev, j.ga, j.gb, sa, sp, ta, tp, levels ? levels : anchor ? anchor : "", target ? target : "", note);
    if (fclose(af) || !at) return fprintf(stderr, "resample: no memory\n"), 1;
    if (zarr_group_create(out, 0, at)) return free(at), 1;
    snprintf(p, sizeof p, "%s/0", out);
    j.out = zarr_create(p, 0, j.oo, (const int[3]){CH, CH, CH}, 1, um, nullptr);
    if (!j.out) return 1;
    int nt = ultra_threads();
    nt = nt > 32 ? 32 : nt < 1 ? 1 : nt;
    pthread_t th[32];
    for (int t = 0; t < nt; t++) ultra_spawn(&th[t], rmain, &j, "resample");
    for (int t = 0; t < nt; t++) pthread_join(th[t], nullptr);
    zarr_close(j.in), zarr_close(j.out);
    if (j.fail) return fprintf(stderr, "resample: failed\n"), 1;
    double tot = 0, acc = 0;
    for (int v = 1; v < 256; v++) tot += (double)j.hist[v];
    printf("voxels: %ld mask (0), %.0f real, %ld at 255 (%.3g of real); percentiles of real:", (long)j.hist[0], tot, (long)j.hist[255], (double)j.hist[255] / (tot > 0 ? tot : 1));
    const double q[9] = {0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999};
    for (int v = 1, k = 0; v < 256 && k < 9; v++)
        for (acc += (double)j.hist[v]; k < 9 && acc >= q[k] * tot; k++) printf(" %g%%: %d", 100 * q[k], v);
    printf("\n");
    if (zarr_pyramid(out, 6)) return 1;
    /* the group's attributes again (zarr_pyramid wrote the multiscales), and the export "window" ultra norm asks for */
    json *ms = zarr_attrs(out);
    (void)ms;
    json_free(ms);
    snprintf(p, sizeof p, "%s/resample.json", out);
    FILE *f = fopen(p, "w");
    if (!f) return perror(p), 1;
    fprintf(f, "%s\n", at);
    fclose(f);
    snprintf(p, sizeof p, "%s/metadata.json", out);
    f = fopen(p, "w");
    if (!f) return perror(p), 1;
    fprintf(f, "{\"zarr_export\": {\"target_window_f32_min\": %g, \"target_window_f32_max\": %g},\n \"note\": \"not an export window: this store is a DLS scan resampled by ultra "
               "resample; its u8 levels are %s. The evaluation recipe's window is recorded here only so that ultra norm treats the store as being on the recipe's "
               "grey scale (docs/SCANS.md, DLS fragment scans).\"}\n", NORM_LO, NORM_HI,
            levels || anchor ? "the source's under the linear level map in resample.json" : "the source's, unmapped");
    fclose(f);
    printf("wrote %s (levels 0-5, resample.json, metadata.json)\n", out);
    free(at);
    return 0;
}
ULTRA_CMD(resample, cmd_resample, "u8 CT store to a coarser voxel size by the box average, optional air/papyrus level map (DLS scans): resample --in STORE --num N --den D --zero mask|real --out GROUP [--levels JSON --target NORM_DIR]");

/* ---- volpkg ---- */

typedef struct { int fd; int64_t w, h, off; } ppm;
static int ppm_open(ppm *m, const char *path)
{
    char hd[1025];
    m->fd = open(path, O_RDONLY);
    if (m->fd < 0) return perror(path), -1;
    const ssize_t n = pread(m->fd, hd, 1024, 0);
    if (n <= 0) return -1;
    hd[n] = 0;
    const char *e = strstr(hd, "<>\n"), *pw = strstr(hd, "width:"), *ph = strstr(hd, "height:"), *pd = strstr(hd, "dim:"), *pt = strstr(hd, "type:");
    if (!e || !pw || !ph || !pd || !pt || pw > e || ph > e) return fprintf(stderr, "volpkg: %s is not a volcart .ppm\n", path), -1;
    m->w = atol(pw + 6), m->h = atol(ph + 7), m->off = e + 3 - hd;
    if (atoi(pd + 4) != 6 || !strstr(pt, "double")) return fprintf(stderr, "volpkg: %s: expected dim 6, type double\n", path), -1;
    struct stat st;
    if (fstat(m->fd, &st) || st.st_size != m->off + m->w * m->h * 48) return fprintf(stderr, "volpkg: %s: size does not match %ld x %ld\n", path, m->w, m->h), -1;
    return 0;
}
static int ppm_at(const ppm *m, int64_t r, int64_t c, double v[6])
{
    return pread(m->fd, v, 48, m->off + (r * m->w + c) * 48) == 48 ? 0 : -1;
}

/* a PNG as one u8 plane, > 127 = set: gray as is, palette through the palette's luminance, RGB(A) by luminance */
static uint8_t *png_plane(const char *path, int *w, int *h)
{
    int ch;
    const size_t pl = strlen(path);
    if (pl > 4 && !strcmp(path + pl - 4, ".tif")) {     /* a u8 TIFF plane (e.g. a target written on the whole canvas, to be cut with --rows) */
        tiff *t = tiff_open_file(path);
        tiff_page pi;
        if (!t || tiff_page_info(t, 0, &pi) || pi.bits != 8 || pi.spp != 1) return fprintf(stderr, "volpkg: cannot read %s as a u8 plane\n", path), nullptr;
        uint8_t *o = malloc((size_t)pi.w * pi.h);
        if (tiff_read_page(t, 0, o)) return fprintf(stderr, "volpkg: cannot read %s\n", path), nullptr;
        *w = pi.w, *h = pi.h;
        tiff_close(t);
        return o;
    }
    uint8_t *px = png_read(path, w, h, &ch);
    if (!px) return fprintf(stderr, "volpkg: cannot read %s\n", path), nullptr;
    const size_t n = (size_t)*w * *h;
    /* PLTE (png_read returns palette images as indices) */
    uint8_t lum[256];
    int pal = 0;
    FILE *f = fopen(path, "rb");
    uint8_t b[8];
    if (f && fread(b, 1, 8, f) == 8) {
        while (fread(b, 1, 8, f) == 8) {
            const uint32_t len = (uint32_t)b[0] << 24 | b[1] << 16 | b[2] << 8 | b[3];
            if (!memcmp(b + 4, "IHDR", 4)) {
                uint8_t ih[13];
                if (len != 13 || fread(ih, 1, 13, f) != 13) break;
                if (ih[9] != 3) break;     /* colour type 3 = palette */
                fseek(f, 4, SEEK_CUR);
                continue;
            }
            if (!memcmp(b + 4, "PLTE", 4)) {
                uint8_t pl[768];
                if (len > 768 || fread(pl, 1, len, f) != len) break;
                for (uint32_t i = 0; i < 256; i++) lum[i] = i < len / 3 ? (uint8_t)((299 * pl[3 * i] + 587 * pl[3 * i + 1] + 114 * pl[3 * i + 2]) / 1000) : 0;
                pal = 1;
                break;
            }
            if (!memcmp(b + 4, "IDAT", 4)) break;
            fseek(f, (long)len + 4, SEEK_CUR);
        }
    }
    if (f) fclose(f);
    uint8_t *o = malloc(n);
    for (size_t i = 0; i < n; i++) {
        const uint8_t *q = px + i * ch;
        o[i] = pal && ch == 1 ? lum[q[0]] : ch >= 3 ? (uint8_t)((299 * q[0] + 587 * q[1] + 114 * q[2]) / 1000) : q[0];
    }
    free(px);
    return o;
}

static int cmd_volpkg(int argc, char **argv)
{
    const char *ppmp = nullptr, *labp = nullptr, *mskp = nullptr, *out = nullptr;
    int num = 1, den = 1, step = 20, K = 1;
    long r0 = 0, r1 = -1;
    double um = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        const char *k = argv[i], *v = argv[i + 1];
        if (!strcmp(k, "--ppm")) ppmp = v;
        else if (!strcmp(k, "--label")) labp = v;
        else if (!strcmp(k, "--mask")) mskp = v;
        else if (!strcmp(k, "--out")) out = v;
        else if (!strcmp(k, "--num")) num = atoi(v);
        else if (!strcmp(k, "--den")) den = atoi(v);
        else if (!strcmp(k, "--step")) step = atoi(v);
        else if (!strcmp(k, "--um")) um = atof(v);
        else if (!strcmp(k, "--rows") && sscanf(v, "%ld:%ld", &r0, &r1) == 2) ;
        else if (!strcmp(k, "--super")) K = atoi(v);
        else ppmp = nullptr, i = argc;
    }
    if (!ppmp || !labp || !mskp || !out || num < 1 || den < 1 || step < 1 || K < 1 || K > 16 || !(um > 0) || argc % 2 != 1) {
        fprintf(stderr, "usage: ultra volpkg --ppm FILE.ppm --label INKLABELS.png --mask MASK.png --um SCAN_UM [--num N --den D] [--step 20] [--rows A:B] [--super K] --out DIR\n"
                        "  --rows: only canvas rows A..B (multiples of --step; a piece of the sheet, e.g. a spatial hold-out)\n"
                        "  DIR/tifxyz_raw (one vertex per --step canvas px, in voxels of the scan resampled by N/D), inklabels_raw.tif, mask_raw.tif\n");
        return 2;
    }
    ppm m;
    if (ppm_open(&m, ppmp)) return 1;
    int lw, lh, mw, mh;
    uint8_t *lab = png_plane(labp, &lw, &lh), *msk = png_plane(mskp, &mw, &mh);
    if (!lab || !msk) return 1;
    /* the label planes may be the canvas cut to the grid's extent (narrower / shorter than the .ppm by less than a step) */
    if (lw != mw || lh != mh || lw > m.w || lh > m.h || lw <= m.w - step || lh <= m.h - step)
        return fprintf(stderr, "volpkg: canvas sizes differ: ppm %ld x %ld, label %d x %d, mask %d x %d\n", m.w, m.h, lw, lh, mw, mh), 1;
    if (r1 < 0) r1 = m.h - 1;
    if (r0 < 0 || r0 % step || r1 <= r0 || r1 >= m.h) return fprintf(stderr, "volpkg: --rows %ld:%ld (canvas rows 0..%ld, the first a multiple of %d)\n", r0, r1, m.h - 1, step), 2;
    if (r1 >= lh) r1 = lh - 1;
    const int gw = (int)((lw - 1) / step) + 1, gh = (int)((r1 - r0) / step) + 1, W = (gw - 1) * step + 1, H = (gh - 1) * step + 1;
    float *g[3];
    for (int k = 0; k < 3; k++) g[k] = malloc(sizeof(float) * (size_t)gw * gh);
    double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {-1e30, -1e30, -1e30}, area = 0;
    const double f = (double)den / num;
    int64_t nset = 0;
    for (int i = 0; i < gh; i++)
        for (int j = 0; j < gw; j++) {
            double v[6];
            if (ppm_at(&m, r0 + (int64_t)i * step, (int64_t)j * step, v)) return fprintf(stderr, "volpkg: read error in %s\n", ppmp), 1;
            const int set = v[0] != 0 || v[1] != 0 || v[2] != 0;
            for (int k = 0; k < 3; k++) {
                /* a set vertex within half a voxel of the origin resamples to -0.5..0: kept at 0, as -1 marks an unset vertex (tifxyz) */
                const double p = fmax((v[k] + 0.5) * f - 0.5, 0);
                g[k][(size_t)i * gw + j] = set ? (float)p : -1;
                if (set) lo[k] = p < lo[k] ? p : lo[k], hi[k] = p > hi[k] ? p : hi[k];
            }
            nset += set;
        }
    for (int i = 0; i + 1 < gh; i++)
        for (int j = 0; j + 1 < gw; j++) {
            const size_t a = (size_t)i * gw + j;
            if (g[0][a] < 0 || g[0][a + 1] < 0 || g[0][a + gw] < 0 || g[0][a + gw + 1] < 0) continue;
            double du[3], dv[3];
            for (int k = 0; k < 3; k++) du[k] = g[k][a + 1] - g[k][a], dv[k] = g[k][a + gw] - g[k][a];
            const double c[3] = {du[1] * dv[2] - du[2] * dv[1], du[2] * dv[0] - du[0] * dv[2], du[0] * dv[1] - du[1] * dv[0]};
            area += sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
        }
    /* labels on the mesh canvas (W x H, the grid's extent): > 127 = set, ink only inside the mask */
    /* --super K: canvas px (R, C) of the K times finer canvas is at source px (R / K, C / K), taken from the nearest one */
    const int W1 = W, H1 = H, WK = (W - 1) * K + 1, HK = (H - 1) * K + 1;
    uint8_t *L = malloc((size_t)WK * HK), *M = malloc((size_t)WK * HK);
    int64_t nm = 0, ni = 0, nout = 0;
    for (int r = 0; r < HK; r++)
        for (int c = 0; c < WK; c++) {
            const size_t s = (size_t)((r + K / 2) / K + r0) * lw + (c + K / 2) / K, d = (size_t)r * WK + c;
            M[d] = msk[s] > 127 ? 255 : 0, L[d] = lab[s] > 127 && M[d] ? 255 : 0;
            if (r % K == 0 && c % K == 0) nm += M[d] != 0, ni += L[d] != 0, nout += lab[s] > 127 && !M[d];
        }
    char p[4200];
    mkdir(out, 0777);
    snprintf(p, sizeof p, "%s/tifxyz_raw", out);
    mkdir(p, 0777);
    int bad = 0;
    for (int k = 0; k < 3; k++) {
        snprintf(p, sizeof p, "%s/tifxyz_raw/%c.tif", out, "xyz"[k]);
        bad |= tif_write(p, g[k], gw, gh, 32);
    }
    snprintf(p, sizeof p, "%s/inklabels_raw.tif", out);
    bad |= tif_write(p, L, WK, HK, 8);
    snprintf(p, sizeof p, "%s/mask_raw.tif", out);
    bad |= tif_write(p, M, WK, HK, 8);
    const double umo = um * num / den, px2 = umo * umo / ((double)step * step) * 1e-6;   /* mm2 per canvas px of a unit cell */
    snprintf(p, sizeof p, "%s/tifxyz_raw/meta.json", out);
    FILE *mf = fopen(p, "w");
    bad |= !mf || json_fprintf(mf, "{\"format\": \"tifxyz\", \"type\": \"seg\", \"uuid\": \"tifxyz_raw\", \"scale\": [%.17g, %.17g], \"bbox\": [[%.3f, %.3f, %.3f], [%.3f, %.3f, %.3f]], "
                                   "\"area_vx2\": %.1f, \"area_cm2\": %.6f, \"voxel_size_um\": %.9g, \"source\": \"ultra volpkg %s (canvas %ld x %ld px of %g um, rows %ld..%ld, every %d-th px, "
                                   "voxels x %d/%d)\"}\n", 1.0 / (step * K), 1.0 / (step * K), lo[0], lo[1], lo[2], hi[0], hi[1], hi[2], area, area * umo * umo * 1e-8, umo, ppmp, m.w, m.h, um, r0, r0 + H - 1,
                                   step, den, num) < 0;
    if (mf) fclose(mf);
    if (bad) return fprintf(stderr, "volpkg: cannot write to %s\n", out), 1;
    printf("volpkg: canvas %ld x %ld px (%g um) -> grid %d x %d (%ld set), canvas used %d x %d (written %d x %d); bbox x %.1f..%.1f y %.1f..%.1f z %.1f..%.1f voxels of %.4g um; mesh %.2f mm2\n"
           "mask %ld px = %.2f mm2 at the canvas px size, ink %ld px = %.2f mm2 (%.2f %% of the mask); %ld ink px outside the mask dropped\n", m.w, m.h, um, gw, gh, nset, W1, H1, WK, HK,
           lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], umo, area * umo * umo * 1e-6, nm, nm * um * um * 1e-6, ni, ni * um * um * 1e-6, 100.0 * ni / (nm ? nm : 1), nout);
    (void)px2;
    close(m.fd);
    for (int k = 0; k < 3; k++) free(g[k]);
    free(L), free(M), free(lab), free(msk);
    return 0;
}
ULTRA_CMD(volpkg, cmd_volpkg, "volpkg surface (.ppm) and its label / mask PNGs -> tifxyz_raw, inklabels_raw.tif, mask_raw.tif for ultra label: volpkg --ppm --label --mask --um [--num --den] --out DIR");

/* ---- dlsnorm ---- */

/* The scan JSON `ultra label --norm` reads, for a resampled DLS fragment store. `ultra norm` measures air and noise there but returns no papyrus level, no
   blur and no T_void (the sheets are thinner than its eroded-papyrus mask and the histogram has no valley), so those three are set by analogy with the
   evaluation scans, which the level map (ultra resample --anchor) put the store on: papyrus and T_void = the evaluation scans' medians, blur = the value
   given (--blur: measured on the source, or derived). Every value's origin is written into the file ("derived"). */
static int cmd_dlsnorm(int argc, char **argv)
{
    const char *meas = nullptr, *target = nullptr, *out = nullptr, *bnote = "";
    double blur = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        const char *k = argv[i], *v = argv[i + 1];
        if (!strcmp(k, "--measured")) meas = v;
        else if (!strcmp(k, "--target")) target = v;
        else if (!strcmp(k, "--out")) out = v;
        else if (!strcmp(k, "--blur")) blur = atof(v);
        else if (!strcmp(k, "--blur-note")) bnote = v;
        else meas = nullptr, i = argc;
    }
    if (!meas || !target || !out || !(blur > 0) || argc % 2 != 1) {
        fprintf(stderr, "usage: ultra dlsnorm --measured NORM.json --target NORM_DIR --blur SIGMA_VOXELS [--blur-note TEXT] --out SCAN.json\n"
                        "  NORM.json: ultra norm of the level-mapped DLS store (air, noise); papyrus and T_void: the evaluation scans' medians in NORM_DIR\n");
        return 2;
    }
    FILE *f = fopen(meas, "r");
    if (!f) return perror(meas), 1;
    char *txt = malloc(1 << 20);
    const size_t n = fread(txt, 1, (1 << 20) - 1, f);
    fclose(f);
    json *j = json_parse(txt, n);
    free(txt);
    if (!j) return fprintf(stderr, "dlsnorm: cannot parse %s\n", meas), 1;
    const double air = json_num(json_path(j, "air.v"), NAN), air_sd = json_num(json_path(j, "air.sd"), 0), noise = json_num(json_path(j, "noise.v"), NAN),
                 noise_sd = json_num(json_path(j, "noise.sd"), 0), um = json_num(json_get(j, "um"), 0), kev = json_num(json_get(j, "keV"), 0),
                 lum = json_num(json_get(j, "level_um"), 0);
    char scan[4096], scroll[128];
    snprintf(scan, sizeof scan, "%s", json_str(json_get(j, "scan"), "")), snprintf(scroll, sizeof scroll, "%s", json_str(json_get(j, "scroll"), "?"));
    const int blocks = (int)json_num(json_get(j, "blocks"), 0);
    json_free(j);
    if (!fp_isfinite(air) || !fp_isfinite(noise) || !(um > 0)) return fprintf(stderr, "dlsnorm: %s has no air / noise / voxel size\n", meas), 1;
    /* the evaluation scans: median papyrus and median T_void (of those with a valley) */
    DIR *d = opendir(target);
    if (!d) return perror(target), 1;
    double pv[64], tv[64];
    int np = 0, ntv = 0;
    for (struct dirent *e; (e = readdir(d)) && np < 64;) {
        char p[4096];
        const size_t l = strlen(e->d_name);
        norm_scan s;
        if (l < 6 || strcmp(e->d_name + l - 5, ".json")) continue;
        snprintf(p, sizeof p, "%s/%s", target, e->d_name);
        if (norm_load(p, &s) || !s.eval) continue;
        pv[np++] = s.pap;
        if (fp_isfinite(s.tvoid)) tv[ntv++] = s.tvoid;
    }
    closedir(d);
    if (!np || !ntv) return fprintf(stderr, "dlsnorm: no evaluation scan in %s\n", target), 1;
    for (int a = 1; a < np; a++) for (int b = a; b > 0 && pv[b] < pv[b - 1]; b--) { const double t = pv[b]; pv[b] = pv[b - 1], pv[b - 1] = t; }
    for (int a = 1; a < ntv; a++) for (int b = a; b > 0 && tv[b] < tv[b - 1]; b--) { const double t = tv[b]; tv[b] = tv[b - 1], tv[b - 1] = t; }
    const double pap = np % 2 ? pv[np / 2] : (pv[np / 2 - 1] + pv[np / 2]) / 2, tvoid = ntv % 2 ? tv[ntv / 2] : (tv[ntv / 2 - 1] + tv[ntv / 2]) / 2;
    f = fopen(out, "w");
    if (!f) return perror(out), 1;
    json_fprintf(f, "{\n \"scan\": \"%s\",\n \"scroll\": \"%s\",\n \"eval\": false,\n \"um\": %g,\n \"keV\": %g,\n \"level\": 0,\n \"level_um\": %g,\n \"q\": 0,\n \"blocks\": %d,\n", scan, scroll, um,
                 kev, lum, blocks);
    json_fprintf(f, " \"window\": {\"lo\": %g, \"hi\": %g, \"u16_lo\": 0, \"u16_hi\": 0, \"dmin\": null, \"dmax\": null, \"z_step\": 0, \"nb_scans\": 0},\n", NORM_LO, NORM_HI);
    json_fprintf(f, " \"air\": {\"v\": %.2f, \"sd\": %.2f},\n \"papyrus\": {\"v\": %.2f, \"sd\": 0},\n \"noise\": {\"v\": %.3f, \"sd\": %.3f},\n \"blur\": {\"v\": %.3f, \"sd\": 0},\n"
                    " \"tvoid\": {\"v\": %.1f, \"sd\": 0, \"blocks\": 0},\n", air, air_sd, pap, noise, noise_sd, blur, tvoid);
    json_fprintf(f, " \"derived\": {\"note\": \"DLS fragment scan resampled and level-mapped by ultra resample; not on the evaluation recipe. window: nominal (the recipe's), the "
                    "store has no export window. air, noise: measured by ultra norm on this store (%s); the source's air is clipped at 0, so the noise is a lower bound. papyrus: "
                    "by analogy, the median of the %d evaluation scans (ultra norm finds no eroded papyrus in these thin sheets). tvoid: by analogy, the median of the %d "
                    "evaluation scans with a histogram valley (this store has none). blur: %s\"}\n}\n", meas, np, ntv, bnote);
    fclose(f);
    printf("dlsnorm %s: air %.2f (measured), noise %.3f (measured, lower bound), papyrus %.2f and T_void %.1f (evaluation medians, by analogy), blur %.3f (%s)\n", out, air, noise, pap,
           tvoid, blur, bnote);
    return 0;
}
ULTRA_CMD(dlsnorm, cmd_dlsnorm, "scan JSON for ultra label from a level-mapped DLS store: measured air and noise, papyrus / T_void / blur by analogy: dlsnorm --measured NORM.json --target NORM_DIR --blur S --out SCAN.json");

/* ---- meshcut ---- */

static uint8_t *tif_u8(const char *path, int *w, int *h)
{
    tiff *t = tiff_open_file(path);
    tiff_page pi;
    if (!t || tiff_page_info(t, 0, &pi) || pi.bits != 8 || pi.spp != 1) return fprintf(stderr, "meshcut: cannot read %s as a u8 plane\n", path), nullptr;
    uint8_t *o = malloc((size_t)pi.w * pi.h);
    if (tiff_read_page(t, 0, o)) return fprintf(stderr, "meshcut: cannot read %s\n", path), nullptr;
    *w = pi.w, *h = pi.h;
    tiff_close(t);
    return o;
}

/* A piece of a tifxyz mesh and of the label planes on its canvas, for `ultra label`: canvas rows A..B (multiples of the vertex spacing), the label and
   mask planes cut to the piece (they may be larger than the vertex canvas (gw - 1) / s + 1 by less than one vertex spacing: the published planes are
   gw / s wide), the mask optionally AND / AND NOT another plane (a validation region kept out of training, or made the hold-out sample). */
static int cmd_meshcut(int argc, char **argv)
{
    const char *mesh = nullptr, *labp = nullptr, *mskp = nullptr, *andp = nullptr, *notp = nullptr, *out = nullptr;
    long r0 = 0, r1 = -1, c0 = 0, c1 = -1;
    int sup = 1, ero = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        const char *k = argv[i], *v = argv[i + 1];
        if (!strcmp(k, "--mesh")) mesh = v;
        else if (!strcmp(k, "--label")) labp = v;
        else if (!strcmp(k, "--mask")) mskp = v;
        else if (!strcmp(k, "--and")) andp = v;
        else if (!strcmp(k, "--and-not")) notp = v;
        else if (!strcmp(k, "--out")) out = v;
        else if (!strcmp(k, "--rows") && sscanf(v, "%ld:%ld", &r0, &r1) == 2) ;
        else if (!strcmp(k, "--cols") && sscanf(v, "%ld:%ld", &c0, &c1) == 2) ;
        else if (!strcmp(k, "--super") && (sup = atoi(v)) >= 1 && sup <= 16) ;
        else if (!strcmp(k, "--erode") && (ero = atoi(v)) >= 0 && ero <= 64) ;
        else mesh = nullptr, i = argc;
    }
    if (!mesh || !labp || !mskp || argc % 2 != 1) {
        fprintf(stderr, "usage: ultra meshcut --mesh TIFXYZ --label TIF --mask TIF [--and TIF] [--and-not TIF] [--rows A:B] [--cols A:B] [--super K] [--erode N] [--out DIR]\n"
                        "  without --out: the mask's area per band of 20 vertex rows (to choose the pieces)\n"
                        "  --super K: planes repeated K x K (nearest), mesh scale / K; --erode N: ink only where every px within N (square) is ink,\n"
                        "  no ink only where none is, the rest out of the mask\n");
        return 2;
    }
    char p[4200], mt[65536];
    snprintf(p, sizeof p, "%s/meta.json", mesh);
    FILE *f = fopen(p, "r");
    const size_t mn = f ? fread(mt, 1, sizeof mt - 1, f) : 0;
    if (f) fclose(f);
    json *mj = json_parse(mt, mn);
    const double sc = json_num(json_at(json_get(mj, "scale"), 0), 0);
    json_free(mj);
    const int step = sc > 0 ? (int)lrint(1 / sc) : 0;
    if (step < 1 || fabs(step * sc - 1) > 1e-6) return fprintf(stderr, "meshcut: %s: scale must be 1 / integer\n", mesh), 1;
    float *g[3];
    int gw = 0, gh = 0;
    for (int k = 0; k < 3; k++) {
        snprintf(p, sizeof p, "%s/%c.tif", mesh, "xyz"[k]);
        tiff *t = tiff_open_file(p);
        tiff_page pi;
        if (!t || tiff_page_info(t, 0, &pi) || pi.bits != 32 || pi.fmt != 3 || pi.spp != 1 || (k && (pi.w != gw || pi.h != gh))) return fprintf(stderr, "meshcut: bad %s\n", p), 1;
        gw = pi.w, gh = pi.h, g[k] = malloc(sizeof(float) * (size_t)gw * gh);
        if (tiff_read_page(t, 0, g[k])) return fprintf(stderr, "meshcut: cannot read %s\n", p), 1;
        tiff_close(t);
    }
    const int W = (gw - 1) * step + 1, HF = (gh - 1) * step + 1;
    int lw, lh, w2, h2;
    uint8_t *L = tif_u8(labp, &lw, &lh), *M = tif_u8(mskp, &w2, &h2), *A = nullptr, *N = nullptr;
    if (!L || !M) return 1;
    int bad = w2 != lw || h2 != lh || lw < W || lh < HF || lw >= W + step || lh >= HF + step;
    if (andp) bad |= !(A = tif_u8(andp, &w2, &h2)) || w2 != lw || h2 != lh;
    if (notp) bad |= !(N = tif_u8(notp, &w2, &h2)) || w2 != lw || h2 != lh;
    if (bad) return fprintf(stderr, "meshcut: the planes must be %d..%d x %d..%d px (the mesh canvas, or up to a vertex spacing more)\n", W, W + step - 1, HF, HF + step - 1), 1;
    if (r1 < 0) r1 = HF - 1;
    if (r0 < 0 || r0 % step || r1 <= r0 || r1 >= HF) return fprintf(stderr, "meshcut: --rows %ld:%ld (0..%d, the first a multiple of %d)\n", r0, r1, HF - 1, step), 2;
    if (c1 < 0) c1 = W - 1;
    if (c0 < 0 || c0 % step || c1 <= c0 || c1 >= W) return fprintf(stderr, "meshcut: --cols %ld:%ld (0..%d, the first a multiple of %d)\n", c0, c1, W - 1, step), 2;
    const int i0 = (int)(r0 / step), ph = (int)((r1 - r0) / step) + 1, H = (ph - 1) * step + 1, j0 = (int)(c0 / step), pw = (int)((c1 - c0) / step) + 1, WP = (pw - 1) * step + 1;
    if (ero) {   /* the label's core: min and max of the ink plane over the (2 ero + 1)^2 square, rows then columns; outside the planes counts as its edge */
        uint8_t *mn = malloc((size_t)lw * lh), *mx = malloc((size_t)lw * lh), *t0 = malloc((size_t)lw * lh), *t1 = malloc((size_t)lw * lh);
        for (int r = 0; r < lh; r++)
            for (int c = 0; c < lw; c++) {
                int a_ = 1, o_ = 0;
                for (int e = c - ero < 0 ? 0 : c - ero; e <= c + ero && e < lw; e++) a_ &= L[(size_t)r * lw + e] > 127, o_ |= L[(size_t)r * lw + e] > 127;
                t0[(size_t)r * lw + c] = (uint8_t)a_, t1[(size_t)r * lw + c] = (uint8_t)o_;
            }
        for (int r = 0; r < lh; r++)
            for (int c = 0; c < lw; c++) {
                int a_ = 1, o_ = 0;
                for (int e = r - ero < 0 ? 0 : r - ero; e <= r + ero && e < lh; e++) a_ &= t0[(size_t)e * lw + c], o_ |= t1[(size_t)e * lw + c];
                mn[(size_t)r * lw + c] = (uint8_t)a_, mx[(size_t)r * lw + c] = (uint8_t)o_;
            }
        for (size_t i = 0; i < (size_t)lw * lh; i++) if (mn[i] != mx[i]) M[i] = 0;   /* within ero px of a stroke edge: unlabelled */
        free(mn), free(mx), free(t0), free(t1);
    }
#define MSET(i) (M[i] > 127 && (!A || A[i] > 127) && (!N || N[i] <= 127))
    if (!out) {
        printf("mesh %d x %d vertices, canvas %d x %d (planes %d x %d); mask px and ink px per band of 20 vertex rows (%d canvas rows), and the z range of its set vertices\n", gw, gh, W,
               HF, lw, lh, 20 * step);
        for (int b = 0; b * 20 < gh - 1; b++) {
            long nm = 0, ni = 0;
            double zl = 1e30, zh = -1e30;
            for (int r = b * 20 * step; r < (b + 1) * 20 * step && r < HF; r++)
                for (int c = 0; c < W; c++) {
                    const size_t i = (size_t)r * lw + c;
                    nm += MSET(i), ni += MSET(i) && L[i] > 127;
                }
            for (int i = b * 20; i <= (b + 1) * 20 && i < gh; i++)
                for (int jx = 0; jx < gw; jx++)
                    if (g[2][(size_t)i * gw + jx] >= 0) zl = fmin(zl, g[2][(size_t)i * gw + jx]), zh = fmax(zh, g[2][(size_t)i * gw + jx]);
            printf("rows %5d..%5d: mask %9ld ink %9ld  z %.0f..%.0f\n", b * 20 * step, (b + 1) * 20 * step, nm, ni, zl, zh);
        }
        return 0;
    }
    const int K = sup, WO = (WP - 1) * K + 1, HO = (H - 1) * K + 1;
    uint8_t *OL = malloc((size_t)WO * HO), *OM = malloc((size_t)WO * HO);
    long nm = 0, ni = 0;
    for (int r = 0; r < HO; r++)
        for (int c = 0; c < WO; c++) {
            const size_t i = (size_t)((r + K / 2) / K + r0) * lw + (c + K / 2) / K + c0, d = (size_t)r * WO + c;
            OM[d] = MSET(i) ? 255 : 0, OL[d] = OM[d] && L[i] > 127 ? 255 : 0;
            nm += OM[d] != 0, ni += OL[d] != 0;
        }
#undef MSET
    mkdir(out, 0777);
    snprintf(p, sizeof p, "%s/tifxyz_raw", out);
    mkdir(p, 0777);
    double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {-1e30, -1e30, -1e30};
    float *cg = malloc(sizeof(float) * (size_t)pw * ph);
    for (int k = 0; k < 3; k++) {
        for (int i = 0; i < ph; i++)
            for (int jx = 0; jx < pw; jx++) {
                const size_t q = (size_t)(i0 + i) * gw + j0 + jx;
                cg[(size_t)i * pw + jx] = g[k][q];
                if (g[0][q] >= 0 && g[1][q] >= 0 && g[2][q] >= 0) lo[k] = fmin(lo[k], g[k][q]), hi[k] = fmax(hi[k], g[k][q]);
            }
        snprintf(p, sizeof p, "%s/tifxyz_raw/%c.tif", out, "xyz"[k]);
        bad |= tif_write(p, cg, pw, ph, 32);
    }
    free(cg);
    snprintf(p, sizeof p, "%s/inklabels_raw.tif", out);
    bad |= tif_write(p, OL, WO, HO, 8);
    snprintf(p, sizeof p, "%s/mask_raw.tif", out);
    bad |= tif_write(p, OM, WO, HO, 8);
    snprintf(p, sizeof p, "%s/tifxyz_raw/meta.json", out);
    f = fopen(p, "w");
    bad |= !f || json_fprintf(f, "{\"format\": \"tifxyz\", \"type\": \"seg\", \"uuid\": \"tifxyz_raw\", \"scale\": [%.17g, %.17g], \"bbox\": [[%.3f, %.3f, %.3f], [%.3f, %.3f, %.3f]], "
                                 "\"source\": \"ultra meshcut %s rows %ld..%ld cols %ld..%ld super %d erode %d; label %s; mask %s%s%s%s%s\"}\n", sc / K, sc / K, lo[0], lo[1], lo[2], hi[0], hi[1],
                                 hi[2], mesh, r0, r0 + H - 1, c0, c0 + WP - 1, K, ero, labp, mskp, andp ? " AND " : "", andp ? andp : "", notp ? " AND NOT " : "", notp ? notp : "") < 0;
    if (f) fclose(f);
    if (bad) return fprintf(stderr, "meshcut: cannot write %s\n", out), 1;
    printf("meshcut %s: rows %ld..%ld cols %ld..%ld, grid %d x %d, planes %d x %d (super %d, erode %d); bbox x %.0f..%.0f y %.0f..%.0f z %.0f..%.0f; mask %ld px, ink %ld px (%.2f %%)\n", out, r0,
           r0 + H - 1, c0, c0 + WP - 1, pw, ph, WO, HO, K, ero, lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], nm, ni, 100.0 * ni / (nm ? nm : 1));
    return 0;
}
ULTRA_CMD(meshcut, cmd_meshcut, "a piece (canvas rows) of a tifxyz mesh with its label and mask planes, mask optionally AND / AND NOT a third plane: meshcut --mesh --label --mask [--and] [--and-not] [--rows A:B] [--out DIR]");

/* ---- tests ---- */

int test_dls_resample(void)
{
    int bad = 0;
    /* taps: 8/3 puts 8 source voxels on 3 cells, weights sum to 8/3 */
    const float want[3][4] = {{1, 1, 2 / 3.f, 0}, {1 / 3.f, 1, 1, 1 / 3.f}, {2 / 3.f, 1, 1, 0}};
    const int i0[3] = {0, 2, 5};
    for (int j = 0; j < 6; j++) {
        tap t;
        bad |= taps_of(j, 8, 3, &t) || t.i0 != i0[j % 3] + 8 * (j / 3);
        float s = 0;
        for (int k = 0; k < t.n; k++) s += t.w[k], bad |= fabsf(t.w[k] - want[j % 3][k]) > 1e-6f;
        bad |= fabsf(s - 8 / 3.f) > 1e-5f;
    }
    /* a linear ramp keeps its value at the cell centre (j + 0.5) 8/3 - 0.5; a constant stays; the level map applies */
    enum { S = 48, O = 18 };
    uint8_t *src = malloc(S * S * S), *dst = malloc(O * O * O);
    const int64_t sl[3] = {0, 0, 0}, sn[3] = {S, S, S}, lo[3] = {0, 0, 0}, n[3] = {O, O, O};
    for (int z = 0; z < S; z++)
        for (int y = 0; y < S; y++)
            for (int x = 0; x < S; x++) src[(z * S + y) * S + x] = (uint8_t)(20 + 2 * z + y + 0 * x);
    resample_box(src, sl, sn, lo, n, 8, 3, 0, 1, 0, dst);
    double e = 0;
    for (int z = 0; z < O; z++)
        for (int y = 0; y < O; y++)
            for (int x = 0; x < O; x++) {
                const double w = 20 + 2 * ((z + 0.5) * 8 / 3 - 0.5) + ((y + 0.5) * 8 / 3 - 0.5);
                e = fmax(e, fabs(dst[(z * O + y) * O + x] - w));
            }
    bad |= e > 0.5001;
    resample_box(src, sl, sn, lo, n, 8, 3, 0, 0.5, 10, dst);
    bad |= abs(dst[0] - (int)lrint(0.5 * (20 + 2 * (4 / 3. - 0.5) + (4 / 3. - 0.5)) + 10)) > 1;
    /* the mask: zeros are left out of the mean; under half real -> 0; a real cell is never 0 */
    memset(src, 0, S * S * S);
    for (int z = 0; z < S; z++)
        for (int y = 0; y < S; y++)
            for (int x = 0; x < S; x++) src[(z * S + y) * S + x] = x >= 2 ? 100 : 0;     /* cell x = 0 holds source x 0, 1 and 2/3 of x 2: a quarter real */
    resample_box(src, sl, sn, lo, n, 8, 3, 0, 1, 0, dst);
    bad |= dst[0] != 0 || dst[1] != 100 || dst[2] != 100;
    resample_box(src, sl, sn, lo, n, 8, 3, 1, 1, 0, dst);                              /* zeros real: the plain mean, 100 * (2/3) / (8/3) = 25 */
    bad |= dst[0] != 25 || dst[1] != 100;
    for (int i = 0; i < S * S * S; i++) src[i] = 1;
    resample_box(src, sl, sn, lo, n, 8, 3, 0, 1, -5, dst);
    bad |= dst[0] != 1;
    /* a box that does not start at 0 and a source box cut to it give the same voxels as the whole */
    for (int i = 0; i < S * S * S; i++) src[i] = (uint8_t)(1 + (i * 2654435761u >> 24) % 250);
    resample_box(src, sl, sn, lo, n, 8, 3, 0, 1, 0, dst);
    const int64_t lo2[3] = {7, 3, 11}, n2[3] = {5, 6, 4}, sl2[3] = {7 * 8 / 3, 3 * 8 / 3, 11 * 8 / 3}, sn2[3] = {(12 * 8 + 2) / 3 - sl2[0], (9 * 8 + 2) / 3 - sl2[1], (15 * 8 + 2) / 3 - sl2[2]};
    uint8_t *s2 = malloc((size_t)(sn2[0] * sn2[1] * sn2[2])), d2[5 * 6 * 4];
    for (int z = 0; z < sn2[0]; z++)
        for (int y = 0; y < sn2[1]; y++) memcpy(s2 + (z * sn2[1] + y) * sn2[2], src + ((z + sl2[0]) * S + y + sl2[1]) * S + sl2[2], (size_t)sn2[2]);
    resample_box(s2, sl2, sn2, lo2, n2, 8, 3, 0, 1, 0, d2);
    for (int z = 0; z < 5; z++)
        for (int y = 0; y < 6; y++)
            for (int x = 0; x < 4; x++) bad |= d2[(z * 6 + y) * 4 + x] != dst[((z + 7) * O + y + 3) * O + x + 11];
    free(src), free(dst), free(s2);
    return bad;
}
ULTRA_TEST(dls_resample);

int test_dls_volpkg(void)
{
    char d[256], p[512], o[512];
    snprintf(d, sizeof d, "/tmp/ultra_dls_%d", (int)getpid());
    mkdir(d, 0777);
    /* a 41 x 61 canvas on the plane (x, y, z) = (10 + c, 5, 20 + r), four unmapped px, the last row and column unmapped */
    enum { W = 41, H = 61 };
    snprintf(p, sizeof p, "%s/s.ppm", d);
    FILE *f = fopen(p, "wb");
    if (!f) return 1;
    fprintf(f, "width: %d\nheight: %d\ndim: 6\nordered: true\ntype: double\nversion: 1\n<>\n", W, H);
    for (int r = 0; r < H; r++)
        for (int c = 0; c < W; c++) {
            double v[6] = {10 + c, 5, 20 + r, 0, 1, 0};
            if (r == 60 && c == 40) memset(v, 0, sizeof v);
            fwrite(v, 8, 6, f);
        }
    fclose(f);
    uint8_t *im = calloc(W, H);
    for (int r = 0; r < H; r++)
        for (int c = 0; c < W; c++) im[r * W + c] = c >= 4 ? 255 : 0;
    snprintf(p, sizeof p, "%s/mask.png", d);
    int bad = png_write_gray(p, im, W, H);
    for (int r = 0; r < H; r++)
        for (int c = 0; c < W; c++) im[r * W + c] = c < 10 ? 255 : 0;       /* columns 0..3 are outside the mask */
    snprintf(p, sizeof p, "%s/ink.png", d);
    bad |= png_write_gray(p, im, W, H);
    free(im);
    char a[3][512];
    snprintf(a[0], 512, "%s/s.ppm", d), snprintf(a[1], 512, "%s/ink.png", d), snprintf(a[2], 512, "%s/mask.png", d);
    snprintf(o, sizeof o, "%s/out", d);
    char *argv[] = {"volpkg", "--ppm", a[0], "--label", a[1], "--mask", a[2], "--um", "3.24", "--num", "8", "--den", "3", "--out", o};
    fflush(stdout);
    const int so = dup(1), dn = open("/dev/null", O_WRONLY);
    dup2(dn, 1);
    bad |= cmd_volpkg(15, argv);
    fflush(stdout);
    dup2(so, 1), close(so), close(dn);
    float g[3][3 * 4];
    for (int k = 0; k < 3 && !bad; k++) {
        snprintf(p, sizeof p, "%s/tifxyz_raw/%c.tif", o, "xyz"[k]);
        tiff *t = tiff_open_file(p);
        tiff_page pi;
        bad |= !t || tiff_page_info(t, 0, &pi) || pi.w != 3 || pi.h != 4 || pi.bits != 32 || tiff_read_page(t, 0, g[k]);
        if (t) tiff_close(t);
    }
    /* vertex (i, j) = canvas (20 i, 20 j): x = (10 + 20 j + 0.5) 3/8 - 0.5, y = 5.5 * 3/8 - 0.5, z = (20 + 20 i + 0.5) 3/8 - 0.5; the last one unset */
    for (int i = 0; i < 4 && !bad; i++)
        for (int j = 0; j < 3; j++) {
            const int un = i == 3 && j == 2;
            bad |= fabs(g[0][i * 3 + j] - (un ? -1 : (10.5 + 20 * j) * 0.375 - 0.5)) > 1e-4 || fabs(g[1][i * 3 + j] - (un ? -1 : 5.5 * 0.375 - 0.5)) > 1e-4 ||
                   fabs(g[2][i * 3 + j] - (un ? -1 : (20.5 + 20 * i) * 0.375 - 0.5)) > 1e-4;
        }
    uint8_t L[41 * 61], M[41 * 61];
    for (int k = 0; k < 2 && !bad; k++) {
        snprintf(p, sizeof p, "%s/%s", o, k ? "mask_raw.tif" : "inklabels_raw.tif");
        tiff *t = tiff_open_file(p);
        tiff_page pi;
        bad |= !t || tiff_page_info(t, 0, &pi) || pi.w != 41 || pi.h != 61 || pi.bits != 8 || tiff_read_page(t, 0, k ? M : L);
        if (t) tiff_close(t);
    }
    for (int i = 0; i < 41 * 61 && !bad; i++) bad |= M[i] != (i % 41 >= 4 ? 255 : 0) || L[i] != (i % 41 >= 4 && i % 41 < 10 ? 255 : 0);
    /* meshcut on that product: rows 20..60, columns 0..20, planes doubled, label core at 2 px. Ink is columns 4..9, so the core keeps
       ink columns 6..7 and no-ink columns from 12; output column co is input column (co + 1) / 2 */
    char cu[512], *av2[] = {"meshcut", "--mesh", p, "--label", a[0], "--mask", a[1], "--rows", "20:60", "--cols", "0:20", "--super", "2", "--erode", "2", "--out", cu};
    snprintf(cu, sizeof cu, "%s/cut", d), snprintf(p, sizeof p, "%s/tifxyz_raw", o), snprintf(a[0], 512, "%s/inklabels_raw.tif", o), snprintf(a[1], 512, "%s/mask_raw.tif", o);
    fflush(stdout);
    const int so2 = dup(1), dn2 = open("/dev/null", O_WRONLY);
    dup2(dn2, 1);
    bad |= cmd_meshcut(17, av2);
    fflush(stdout);
    dup2(so2, 1), close(so2), close(dn2);
    uint8_t *cl = malloc(41 * 81), *cm = malloc(41 * 81);
    float cz[2 * 3];
    for (int k = 0; k < 3 && !bad; k++) {
        snprintf(p, sizeof p, "%s/%s", cu, k == 2 ? "tifxyz_raw/z.tif" : k ? "mask_raw.tif" : "inklabels_raw.tif");
        tiff *t = tiff_open_file(p);
        tiff_page pi;
        bad |= !t || tiff_page_info(t, 0, &pi) || pi.w != (k == 2 ? 2 : 41) || pi.h != (k == 2 ? 3 : 81) || tiff_read_page(t, 0, k == 2 ? (void *)cz : k ? (void *)cm : (void *)cl);
        if (t) tiff_close(t);
    }
    for (int i = 0; i < 41 * 81 && !bad; i++) {
        const int ci = (i % 41 + 1) / 2;
        bad |= cl[i] != (ci == 6 || ci == 7 ? 255 : 0) || cm[i] != (ci == 6 || ci == 7 || ci >= 12 ? 255 : 0);
    }
    for (int i = 0; i < 3 && !bad; i++) bad |= fabs(cz[i * 2] - ((20.5 + 20 * (i + 1)) * 0.375 - 0.5)) > 1e-4 || fabs(cz[i * 2 + 1] - cz[i * 2]) > 1e-4;
    free(cl), free(cm);
    const char *fc[] = {"cut/tifxyz_raw/x.tif", "cut/tifxyz_raw/y.tif", "cut/tifxyz_raw/z.tif", "cut/tifxyz_raw/meta.json", "cut/inklabels_raw.tif", "cut/mask_raw.tif"};
    for (int i = 0; i < 6; i++) snprintf(p, sizeof p, "%s/%s", d, fc[i]), unlink(p);
    snprintf(p, sizeof p, "%s/cut/tifxyz_raw", d), rmdir(p);
    snprintf(p, sizeof p, "%s/cut", d), rmdir(p);
    const char *fs[] = {"out/tifxyz_raw/x.tif", "out/tifxyz_raw/y.tif", "out/tifxyz_raw/z.tif", "out/tifxyz_raw/meta.json", "out/inklabels_raw.tif", "out/mask_raw.tif", "s.ppm", "ink.png", "mask.png"};
    for (int i = 0; i < 9; i++) snprintf(p, sizeof p, "%s/%s", d, fs[i]), unlink(p);
    snprintf(p, sizeof p, "%s/out/tifxyz_raw", d), rmdir(p);
    snprintf(p, sizeof p, "%s/out", d), rmdir(p);
    rmdir(d);
    return bad;
}
ULTRA_TEST(dls_volpkg);

/* ultra resample end to end on a small store: without a level map, with --anchor 0:0,255:255 (identity) and with --anchor 0:10,200:110: the
   group is written (it was refused, "cannot create group", when the attributes went through fmemopen), its resample.json parses and names the
   map, level 0 has half the shape and the source's values under the map (a constant 100 -> 100, 100 -> 60) */
#include <ftw.h>
static int rs_rm(const char *p, const struct stat *, int, struct FTW *) { return remove(p); }
int test_resample_cmd(void)
{
    char d[96], g[160], p[200], o[160];
    snprintf(d, sizeof d, "/tmp/ultra_resample_cmd.%d", (int)getpid());
    snprintf(g, sizeof g, "%s/src.zarr", d);
    mkdir(d, 0700);
    int bad = zarr_group_create(g, 0, nullptr);
    snprintf(p, sizeof p, "%s/0", g);
    const int64_t sh[3] = {32, 32, 32};
    zarr *z = bad ? nullptr : zarr_create(p, 0, sh, (const int[3]){16, 16, 16}, 0, 8.64, nullptr);
    uint8_t *v = malloc(32 * 32 * 32), *w = malloc(16 * 16 * 16);
    memset(v, 100, 32 * 32 * 32);
    bad = bad || !z || zarr_write(z, (const int64_t[3]){0, 0, 0}, sh, v);
    if (z) zarr_close(z);
    static const char *anchor[3] = {nullptr, "0:0,255:255", "0:10,200:110"};
    static const int want[3] = {100, 100, 60};
    int ok[3] = {};
    for (int k = 0; k < 3 && !bad; k++) {
        snprintf(o, sizeof o, "%s/out%d.zarr", d, k);
        char *argv[13] = {(char *)"resample", (char *)"--in", g, (char *)"--num", (char *)"2", (char *)"--den", (char *)"1", (char *)"--zero",
                          (char *)"mask", (char *)"--out", o, (char *)"--anchor", (char *)anchor[k]};
        const int rc = cmd_resample(anchor[k] ? 13 : 11, argv);
        snprintf(p, sizeof p, "%s/resample.json", o);
        FILE *f = fopen(p, "r");
        char t[8192] = "";
        if (f) t[fread(t, 1, sizeof t - 1, f)] = 0, fclose(f);
        json *j = json_parse(t, strlen(t));
        snprintf(p, sizeof p, "%s/0", o);
        zarr *r = rc ? nullptr : zarr_open(p, nullptr, 0);
        const int shape_ok = r && zarr_shape(r)[0] == 16 && zarr_shape(r)[2] == 16 && fabs(zarr_voxel_um(r) - 17.28) < 1e-9;
        const int val_ok = r && !zarr_read(r, (const int64_t[3]){0, 0, 0}, (const int64_t[3]){16, 16, 16}, w) && w[0] == want[k] && w[16 * 16 * 16 - 1] == want[k];
        if (r) zarr_close(r);
        ok[k] = !rc && j && !strcmp(json_str(json_get(j, "tool"), ""), "ultra resample") && shape_ok && val_ok;
        json_free(j);
    }
    printf("resample_cmd: no level map %d, identity anchors %d, anchors 0:10,200:110 %d\n", ok[0], ok[1], ok[2]);
    nftw(d, rs_rm, 16, FTW_DEPTH | FTW_PHYS);
    free(v), free(w);
    return bad || !ok[0] || !ok[1] || !ok[2];
}
ULTRA_TEST(resample_cmd);

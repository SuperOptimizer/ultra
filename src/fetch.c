#include "ultra.h"
#include "zarr.h"
#include "norm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fetch(int argc, char **argv)
{
    const char *in = nullptr, *out = nullptr, *lv = nullptr;
    int64_t r[3][2] = {{0, -1}, {0, -1}, {0, -1}};
    int keep = 0;   /* --keep-origin: the copy keeps the source's coordinates (shape up to the box's end, zero outside the box) */
    for (int i = 1; i < argc; i += 2) {
        if (!strcmp(argv[i], "--keep-origin")) { keep = 1, i--; continue; }
        const char *k = argv[i], *v = i + 1 < argc ? argv[i + 1] : nullptr;
        int ax = !strcmp(k, "--z") ? 0 : !strcmp(k, "--y") ? 1 : !strcmp(k, "--x") ? 2 : -1;
        if (!v) goto usage;
        if (!strcmp(k, "--in")) in = v;
        else if (!strcmp(k, "--out")) out = v;
        else if (!strcmp(k, "--level")) lv = v;
        else if (ax < 0 || sscanf(v, "%ld:%ld", &r[ax][0], &r[ax][1]) != 2) goto usage;
    }
    if (!in) goto usage;
    char url[4096];
    snprintf(url, sizeof url, "%s", in);
    for (size_t n = strlen(url); n > 1 && url[n - 1] == '/';) url[--n] = 0;
    json *a = zarr_attrs(url);
    const json *ds = json_path(a, "ome.multiscales.0.datasets");
    if (!ds) ds = json_path(a, "multiscales.0.datasets");
    if (ds) {
        printf("levels");
        for (size_t i = 0; i < ds->n; i++)
            printf(" %s (scale %g)", json_str(json_get(json_at(ds, i), "path"), "?"),
                   json_num(json_path(json_at(ds, i), "coordinateTransformations.0.scale.0"), 0));
        printf("\n");
        if (!lv) lv = json_str(json_get(json_at(ds, 0), "path"), "0");
    }
    if (lv) snprintf(url + strlen(url), sizeof url - strlen(url), "/%s", lv);
    json_free(a);
    zarr *z = zarr_open(url, nullptr, 0);
    if (!z) return 1;
    const int64_t *s = zarr_shape(z);
    const int *c = zarr_chunks(z);
    printf("array %s\nshape %ld %ld %ld\nchunks %d %d %d\ncodec %s\nvoxel_um %g\n", url, s[0], s[1], s[2], c[0], c[1], c[2], zarr_codec(z),
           zarr_voxel_um(z));
    int rc = 0;
    if (out) {
        int64_t lo[3], n[3];
        for (int d = 0; d < 3; d++) {
            if (r[d][1] < 0) r[d][1] = s[d];
            lo[d] = r[d][0];
            n[d] = r[d][1] - r[d][0];
            if (lo[d] < 0 || n[d] < 1 || r[d][1] > s[d]) {
                fprintf(stderr, "fetch: box outside the array\n");
                zarr_close(z);
                return 2;
            }
        }
        /* the reserved range of an evaluation volume is refused here (it was read unguarded: a copy then had no name the guard knows); the
           copy names its source the way data.c's guard reads it (source_url, level, box_level0) */
        const int lvl = norm_level_of(url);
        const int64_t lim = norm_z_limit(url, lvl, s);
        if (r[0][1] > lim) {
            fprintf(stderr, "fetch: refused: z %ld..%ld of %s at level %d reaches the reserved range (z < %ld allowed)\n", (long)r[0][0], (long)r[0][1], url, lvl, (long)lim);
            zarr_close(z);
            return 3;
        }
        char at[4800];
        snprintf(at, sizeof at, "{\"source\": \"%s\", \"source_url\": \"%s\", \"level\": %d, \"box\": [[%ld, %ld], [%ld, %ld], [%ld, %ld]], "
                 "\"box_level0\": [[%ld, %ld], [%ld, %ld], [%ld, %ld]]}", url, url, lvl, r[0][0], r[0][1], r[1][0], r[1][1], r[2][0], r[2][1], r[0][0] << lvl,
                 r[0][1] << lvl, r[1][0] << lvl, r[1][1] << lvl, r[2][0] << lvl, r[2][1] << lvl);
        const int64_t sh[3] = {keep ? r[0][1] : n[0], keep ? r[1][1] : n[1], keep ? r[2][1] : n[2]};
        zarr *o = zarr_create(out, 0, sh, (const int[3]){128, 128, 128}, 1, zarr_voxel_um(z), at);
        uint8_t *b = o ? malloc((size_t)128 * n[1] * n[2]) : nullptr;
        rc = !b;
        for (int64_t z0 = 0; !rc && z0 < n[0]; z0 += 128) {
            int64_t sl[3] = {lo[0] + z0, lo[1], lo[2]}, sn[3] = {n[0] - z0 < 128 ? n[0] - z0 : 128, n[1], n[2]};
            const int64_t dl[3] = {keep ? lo[0] + z0 : z0, keep ? lo[1] : 0, keep ? lo[2] : 0};
            rc = norm_read(z, url, lvl, sl, sn, b) || zarr_write(o, dl, sn, b);
        }
        free(b);
        zarr_close(o);
        printf("%s %s\n", rc ? "failed" : "wrote", out);
    }
    zarr_close(z);
    return rc;
usage:
    fprintf(stderr, "usage: ultra fetch --in URL|PATH [--level L] [--z A:B --y A:B --x A:B] [--out DIR.zarr] [--keep-origin]\n");
    return 2;
}
ULTRA_CMD(fetch, fetch, "array info, optionally a box copied to a local zarr: fetch --in URL|PATH [--level L] [--z A:B ...] [--out DIR.zarr]");

#include "json.h"
#include <ftw.h>
#include <sys/stat.h>
#include <unistd.h>
static int rm_cb(const char *p, const struct stat *st, int f, struct FTW *w) { return (void)st, (void)f, (void)w, remove(p); }
/* rev2-norm 7: fetch refuses a box reaching an evaluation volume's reserved range (it read any box), and its copy carries source_url, level
   and box_level0 for the guard and provenance */
int test_fetch_guard(void)
{
    char d[96], g[300], a[320], o1[320], o2[320], zr[3][24];
    snprintf(d, sizeof d, "/tmp/ultra_fetch_%d", (int)getpid());
    snprintf(g, sizeof g, "%s/PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr", d);
    snprintf(a, sizeof a, "%s/0", g), snprintf(o1, sizeof o1, "%s/ok.zarr", d), snprintf(o2, sizeof o2, "%s/no.zarr", d);
    char q[300];
    mkdir(d, 0700);
    snprintf(q, sizeof q, "%s/PHerc0125", d), mkdir(q, 0700);
    snprintf(q, sizeof q, "%s/PHerc0125/volumes", d), mkdir(q, 0700);
    int bad = zarr_group_create(g, 0, nullptr);
    zarr *z = bad ? nullptr : zarr_create(a, 0, (const int64_t[3]){14000, 64, 64}, (const int[3]){64, 64, 64}, 0, 9.362, nullptr);   /* reserved from 13894 */
    bad |= !z;
    if (z) zarr_close(z);
    snprintf(zr[0], sizeof zr[0], "0:64"), snprintf(zr[1], sizeof zr[1], "13880:13900"), snprintf(zr[2], sizeof zr[2], "0:64");
    char *v1[] = {"fetch", "--in", a, "--z", zr[0], "--y", zr[2], "--x", zr[2], "--out", o1};
    char *v2[] = {"fetch", "--in", a, "--z", zr[1], "--y", zr[2], "--x", zr[2], "--out", o2};
    const int r1 = bad ? -1 : fetch(11, v1), r2 = bad ? -1 : fetch(11, v2);
    json *at = zarr_attrs(o1);
    const json *b = json_get(at, "box_level0");
    const int prov = at && !strcmp(json_str(json_get(at, "source_url"), ""), a) && b && b->n == 3;
    json_free(at);
    bad |= r1 != 0 || r2 != 3 || !prov || !access(o2, F_OK);
    printf("fetch_guard: below the reserved range rc %d (0), reaching it rc %d (3), provenance %d (1)\n", r1, r2, prov);
    nftw(d, rm_cb, 8, FTW_DEPTH | FTW_PHYS);
    return bad;
}
ULTRA_TEST(fetch_guard);

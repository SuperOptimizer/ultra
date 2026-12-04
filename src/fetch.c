#include "ultra.h"
#include "zarr.h"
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
        char at[4600];
        snprintf(at, sizeof at, "{\"source\": \"%s\", \"box\": [[%ld, %ld], [%ld, %ld], [%ld, %ld]]}", url, r[0][0], r[0][1], r[1][0], r[1][1],
                 r[2][0], r[2][1]);
        const int64_t sh[3] = {keep ? r[0][1] : n[0], keep ? r[1][1] : n[1], keep ? r[2][1] : n[2]};
        zarr *o = zarr_create(out, 0, sh, (const int[3]){128, 128, 128}, 1, zarr_voxel_um(z), at);
        uint8_t *b = o ? malloc((size_t)128 * n[1] * n[2]) : nullptr;
        rc = !b;
        for (int64_t z0 = 0; !rc && z0 < n[0]; z0 += 128) {
            int64_t sl[3] = {lo[0] + z0, lo[1], lo[2]}, sn[3] = {n[0] - z0 < 128 ? n[0] - z0 : 128, n[1], n[2]};
            const int64_t dl[3] = {keep ? lo[0] + z0 : z0, keep ? lo[1] : 0, keep ? lo[2] : 0};
            rc = zarr_read(z, sl, sn, b) || zarr_write(o, dl, sn, b);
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

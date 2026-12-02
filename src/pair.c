/* ultra pair: a volume pair (docs/DATA.md 9): a CT volume level and a target volume on the same grid, as a group the loader opens.
   Nothing is copied: the group holds links to the two arrays (and to coarser levels of them for the sampler's tables) and the
   attributes the loader and the guard read. T_void, R_void and the scan levels are then set by `ultra target --sample GROUP --norm SCAN.json`,
   as for any sample. */
#include "ultra.h"
#include "zarr.h"
#include "json.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void jesc(char *o, size_t n, const char *v)   /* v as the inside of a JSON string */
{
    size_t k = 0;
    for (; *v && k + 3 < n; v++) {
        if ((unsigned char)*v < 0x20) continue;
        if (*v == '"' || *v == '\\') o[k++] = '\\';
        o[k++] = *v;
    }
    o[k] = 0;
}
/* 0 / message. level: the pyramid level of the CT array in its scan (the box attribute is in level-0 voxels, which the guard compares) */
int pair_make(const char *ct, const char *soft, const char *ct_tab, const char *soft_tab, const char *out, const char *source, const char *teacher, double um,
              int level)
{
    zarr *zc = zarr_open(ct, nullptr, 0), *zs = zarr_open(soft, nullptr, 0);
    if (!zc || !zs) { fprintf(stderr, "pair: cannot open %s\n", zc ? soft : ct); return 1; }
    int64_t S[3];
    for (int a = 0; a < 3; a++) {
        S[a] = zarr_shape(zc)[a];
        if (zarr_shape(zs)[a] != S[a]) { fprintf(stderr, "pair: %s and %s are not on one grid (shapes differ)\n", ct, soft); return 1; }
    }
    if (!(um > 0)) um = zarr_voxel_um(zc);
    zarr_close(zc), zarr_close(zs);
    if (!(um > 0)) { fprintf(stderr, "pair: %s records no voxel size: give --um\n", ct); return 1; }
    char es[4096], et[4096], attrs[12000];
    jesc(es, sizeof es, source), jesc(et, sizeof et, teacher ? teacher : soft);
    snprintf(attrs, sizeof attrs, "{\"source_url\":\"%s\",\"voxel_size_um\":%.6g,\"level\":%d,\"box_level0\":[[0,%lld],[0,%lld],[0,%lld]],\"targets\":\"volume\","
             "\"soft_fine\":\"%s\"}", es, um, level, (long long)S[0] << level, (long long)S[1] << level, (long long)S[2] << level, et);
    if (zarr_group_create(out, 0, attrs)) return 1;
    const char *src[4] = {ct, soft, ct_tab, soft_tab}, *name[4] = {"ct", "soft", "ct_tab", "soft_tab"};
    for (int k = 0; k < 4; k++) {
        if (!src[k]) continue;
        char rp[PATH_MAX], dst[4200];
        struct stat st;
        snprintf(dst, sizeof dst, "%s/%s", out, name[k]);
        if (!lstat(dst, &st)) unlink(dst);   /* a link from an earlier call */
        if (!realpath(src[k], rp) || symlink(rp, dst)) { fprintf(stderr, "pair: cannot link %s to %s\n", dst, src[k]); return 1; }
    }
    printf("pair: %s: %lld x %lld x %lld voxels of %.4g um (level %d of %s)\n", out, (long long)S[0], (long long)S[1], (long long)S[2], um, level, source);
    return 0;
}
static int cmd_pair(int argc, char **argv)
{
    const char *ct = nullptr, *soft = nullptr, *ctt = nullptr, *st = nullptr, *out = nullptr, *source = nullptr, *teacher = nullptr;
    double um = 0;
    int level = -1;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) goto usage;
        const char *k = argv[i], *v = argv[i + 1];
        if (!strcmp(k, "--ct")) ct = v;
        else if (!strcmp(k, "--soft")) soft = v;
        else if (!strcmp(k, "--ct-tab")) ctt = v;
        else if (!strcmp(k, "--soft-tab")) st = v;
        else if (!strcmp(k, "--out")) out = v;
        else if (!strcmp(k, "--source")) source = v;
        else if (!strcmp(k, "--teacher")) teacher = v;
        else if (!strcmp(k, "--um")) um = atof(v);
        else if (!strcmp(k, "--level")) level = atoi(v);
        else goto usage;
    }
    if (!ct || !soft || !out || !source || level < 0 || level > 8) goto usage;
    return pair_make(ct, soft, ctt, st, out, source, teacher, um, level);
usage:
    fprintf(stderr, "usage: ultra pair --ct ARRAY --soft ARRAY --out GROUP.zarr --source URL --level L [--um UM] [--ct-tab ARRAY] [--soft-tab ARRAY] [--teacher TEXT]\n"
            "  ARRAY: local zarr arrays on one grid (soft: u8, p = b / 255). --source: the scan's volume URL (.../<scroll>/volumes/<id>-...), which\n"
            "  the reserved-region guard reads. --level: the CT array's level in its scan. --ct-tab / --soft-tab: levels 2, 4 or 8 times coarser for\n"
            "  the sampler's tables (default: the arrays themselves, a pass over every voxel). Then: ultra target --sample GROUP.zarr --norm SCAN.json\n");
    return 2;
}
ULTRA_CMD(pair, cmd_pair, "a CT level and a target volume on its grid as a training sample (links, no copy): pair --ct ARRAY --soft ARRAY --out GROUP.zarr --source URL --level L");

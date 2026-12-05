/* ultra pair: a volume pair (docs/DATA.md 9): a CT volume level and a target volume on the same grid, as a group the loader opens.
   Nothing is copied: the group holds links to the two arrays (and to coarser levels of them for the sampler's tables) and the
   attributes the loader and the guard read. T_void, R_void and the scan levels are then set by `ultra target --sample GROUP --norm SCAN.json`,
   as for any sample. */
#include "ultra.h"
#include "zarr.h"
#include "json.h"
#include <limits.h>
#include <math.h>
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
/* an attributes object that says it saw reserved data (data.c's attrs_saw): "saw_reserved" true or non-zero at its top level or in "teacher" */
int pair_attrs_saw(const struct json *a)
{
    const json *v = json_get(a, "saw_reserved"), *t = json_get(json_get(a, "teacher"), "saw_reserved");
    return (v && (v->type == J_BOOL || v->type == J_NUM) && v->num != 0) || (t && (t->type == J_BOOL || t->type == J_NUM) && t->num != 0);
}
/* 0 / message. level: the pyramid level of the CT array in its scan (the box attribute is in level-0 voxels, which the guard compares).
   cov: the teacher's coverage on the same grid (ultra carry's, u8: 0 = no target), linked as "cov"; nullptr: the soft array's own
   "coverage" attribute if it records one. A carried soft array (attribute carried_from) needs one unless nocov (the caller takes the
   carried 0 outside the source as papyrus by hand: legacy carries without a coverage array). saw: the caller's --saw-reserved, OR-ed with
   the soft array's own record; written first in the attributes as "teacher": {"saw_reserved": N} (json_get takes the first key).
   Completion: the attributes are written last, after the links (an earlier call's are removed first), so an interrupted call leaves a group
   the loader refuses (no attributes), and they end with "complete": true */
int pair_make(const char *ct, const char *soft, const char *ct_tab, const char *soft_tab, const char *out, const char *source, const char *teacher, double um,
              int level, const char *cov, int nocov, int saw)
{
    zarr *zc = zarr_open(ct, nullptr, 0), *zs = zarr_open(soft, nullptr, 0);
    if (!zc || !zs) { fprintf(stderr, "pair: cannot open %s\n", zc ? soft : ct); return 1; }
    int64_t S[3];
    for (int a = 0; a < 3; a++) {
        S[a] = zarr_shape(zc)[a];
        if (zarr_shape(zs)[a] != S[a]) { fprintf(stderr, "pair: %s and %s are not on one grid (shapes differ)\n", ct, soft); return 1; }
    }
    /* both arrays' recorded voxel sizes, where both record one, agree (within 0.5 %: printed sizes are rounded): the same shape at another
       spacing is another grid (rev2-label 10) */
    const double uc = zarr_voxel_um(zc), us = zarr_voxel_um(zs);
    if (uc > 0 && us > 0 && fabs(uc - us) > 0.005 * uc) {
        fprintf(stderr, "pair: %s (%g um) and %s (%g um) have the same shape but different voxel sizes\n", ct, uc, soft, us);
        zarr_close(zc), zarr_close(zs);
        return 1;
    }
    if (!(um > 0)) um = uc;
    zarr_close(zc), zarr_close(zs);
    if (!(um > 0)) { fprintf(stderr, "pair: %s records no voxel size: give --um\n", ct); return 1; }
    /* the table arrays: 2, 4 or 8 times coarser than the grid (the last plane rounded either way), as the loader requires (data.c); checked
       here so a wrong table fails at pairing, not at the first training open */
    for (int k = 0; k < 2; k++) {
        const char *tp = k ? soft_tab : ct_tab;
        if (!tp) continue;
        zarr *zt = zarr_open(tp, nullptr, 0);
        int kt = 1;
        for (; zt && kt < 4; kt++) {
            int ok = 1;
            for (int a = 0; a < 3; a++) { const int64_t t = zarr_shape(zt)[a]; ok &= t == S[a] >> kt || t == (S[a] + ((int64_t)1 << kt) - 1) >> kt; }
            if (ok) break;
        }
        if (zt) zarr_close(zt);
        if (!zt || kt == 4) { fprintf(stderr, "pair: %s is not %s's grid 2, 4 or 8 times coarser\n", tp, k ? soft : ct); return 1; }
    }
    json *sa = zarr_attrs(soft);
    const int carried = json_get(sa, "carried_from") != nullptr, ssaw = pair_attrs_saw(sa);
    const json *sc = json_get(sa, "complete");
    if (sc && (sc->type == J_BOOL || sc->type == J_NUM) && sc->num == 0) {   /* a carry still being written (or a --box run on a new array) */
        fprintf(stderr, "pair: %s records \"complete\": false (its writer has not finished): refused\n", soft);
        json_free(sa);
        return 1;
    }
    char covp[4200] = "";
    if (cov) snprintf(covp, sizeof covp, "%s", cov);
    else if (json_str(json_get(sa, "coverage"), nullptr)) snprintf(covp, sizeof covp, "%s", json_str(json_get(sa, "coverage"), ""));
    json_free(sa);
    if (carried && !*covp && !nocov) {
        fprintf(stderr, "pair: %s was carried (ultra carry) and names no coverage array: give --cov ARRAY, or --no-cov 1 to take its 0 outside the source as papyrus\n", soft);
        return 1;
    }
    if (*covp) {
        zarr *zv = zarr_open(covp, nullptr, 0);
        int same = zv != nullptr;
        for (int a = 0; a < 3 && same; a++) same = zarr_shape(zv)[a] == S[a];
        if (zv) zarr_close(zv);
        if (!same) { fprintf(stderr, "pair: the coverage array %s is not on the grid of %s\n", covp, ct); return 1; }
    }
    if (ssaw && !saw) printf("pair: %s records saw_reserved: the pair carries saw_reserved 1\n", soft);
    saw |= ssaw;
    char es[4096], et[4096], attrs[12000], p[4200];
    jesc(es, sizeof es, source), jesc(et, sizeof et, teacher ? teacher : soft);
    snprintf(p, sizeof p, "%s/.zattrs", out);
    unlink(p);   /* an earlier call's: the group has none until the links are made */
    if (zarr_group_create(out, 0, "{}")) return 1;
    const char *src[5] = {ct, soft, ct_tab, soft_tab, *covp ? covp : nullptr}, *name[5] = {"ct", "soft", "ct_tab", "soft_tab", "cov"};
    for (int k = 0; k < 5; k++) {
        char rp[PATH_MAX], dst[4200];
        struct stat st;
        snprintf(dst, sizeof dst, "%s/%s", out, name[k]);
        if (!lstat(dst, &st)) unlink(dst);   /* a link from an earlier call */
        if (!src[k]) continue;
        if (!realpath(src[k], rp) || symlink(rp, dst)) { fprintf(stderr, "pair: cannot link %s to %s\n", dst, src[k]); return 1; }
    }
    char ec[4300];
    jesc(ec, sizeof ec, *covp ? "cov" : nocov ? "none (--no-cov 1: a carried 0 outside the source counts as papyrus)" : "none");
    snprintf(attrs, sizeof attrs, "{\"teacher\":{\"saw_reserved\":%d,\"soft\":\"%s\"},\"source_url\":\"%s\",\"voxel_size_um\":%.6g,\"level\":%d,"
             "\"box_level0\":[[0,%lld],[0,%lld],[0,%lld]],\"targets\":\"volume\",\"soft_fine\":\"%s\",\"coverage\":\"%s\",\"complete\":true}", saw, et, es, um, level,
             (long long)S[0] << level, (long long)S[1] << level, (long long)S[2] << level, et, ec);
    if (zarr_group_create(out, 0, attrs)) return 1;
    printf("pair: %s: %lld x %lld x %lld voxels of %.4g um (level %d of %s); coverage %s; saw_reserved %d\n", out, (long long)S[0], (long long)S[1], (long long)S[2], um,
           level, source, *covp ? covp : "none", saw);
    return 0;
}
static int cmd_pair(int argc, char **argv)
{
    const char *ct = nullptr, *soft = nullptr, *ctt = nullptr, *st = nullptr, *out = nullptr, *source = nullptr, *teacher = nullptr, *cov = nullptr;
    double um = 0;
    int level = -1, nocov = 0, saw = -1;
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
        else if (!strcmp(k, "--cov")) cov = v;
        else if (!strcmp(k, "--no-cov")) nocov = !strcmp(v, "1") ? 1 : !strcmp(v, "0") ? 0 : -1;
        else if (!strcmp(k, "--saw-reserved")) saw = !strcmp(v, "1") ? 1 : !strcmp(v, "0") ? 0 : -1;
        else goto usage;
    }
    if (!ct || !soft || !out || !source || level < 0 || level > 8 || saw < 0 || nocov < 0 || (cov && nocov)) goto usage;
    return pair_make(ct, soft, ctt, st, out, source, teacher, um, level, cov, nocov, saw);
usage:
    fprintf(stderr, "usage: ultra pair --ct ARRAY --soft ARRAY --out GROUP.zarr --source URL --level L --saw-reserved 0|1 [--um UM] [--ct-tab ARRAY] [--soft-tab ARRAY]\n"
            "       [--teacher TEXT] [--cov ARRAY | --no-cov 1]\n"
            "  --saw-reserved: whether the teacher was trained or run with reserved regions allowed (OR-ed with the soft array's own record).\n"
            "  --cov: the teacher's coverage on the grid (ultra carry's, 0 = no target); a carried soft array names its own; --no-cov 1: none, by hand.\n"
            "  ARRAY: local zarr arrays on one grid (soft: u8, p = b / 255). --source: the scan's volume URL (.../<scroll>/volumes/<id>-...), which\n"
            "  the reserved-region guard reads. --level: the CT array's level in its scan. --ct-tab / --soft-tab: levels 2, 4 or 8 times coarser for\n"
            "  the sampler's tables (default: the arrays themselves, a pass over every voxel). Then: ultra target --sample GROUP.zarr --norm SCAN.json\n");
    return 2;
}
ULTRA_CMD(pair, cmd_pair, "a CT level and a target volume on its grid as a training sample (links, no copy): pair --ct ARRAY --soft ARRAY --out GROUP.zarr --source URL --level L --saw-reserved 0|1 [--cov ARRAY | --no-cov 1]");

/* ultra maskstat: how much of a training window the skip mask (NETSPEC 5: ct == 0; a coarse cell when all its children) covers, and how
   many kernel tiles (tiles.h, at most 512 cells) of each level it lets the convs skip. Windows come from the sampler, one at a time. */
#include "ultra.h"
#include "data.h"
#include "tiles.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int cmp(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static int maskstat(int argc, char **argv)
{
    const char *cfgp = nullptr, *dump = nullptr;
    int side = WIN, draws = 200;
    unsigned long long first = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--cfg") && i + 1 < argc) cfgp = argv[++i];
        else if (!strcmp(argv[i], "--win") && i + 1 < argc) side = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--draws") && i + 1 < argc) draws = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--first") && i + 1 < argc) first = strtoull(argv[++i], nullptr, 10);
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump = argv[++i];
        else goto usage;
    }
    if (!cfgp || side < 32 || side % 32 || draws < 1) goto usage;
    cfg *c = cfg_load(cfgp);
    if (!c) return 1;
    const int n[3] = {side, side, side};
    data *d = data_open(c, n);
    if (!d) return 1;
    const size_t V = (size_t)side * side * side;
    uint8_t *m[6];
    tile *tl[6];
    size_t nt[6];
    for (int l = 0; l < 6; l++) {
        const int nl[3] = {side >> l, side >> l, side >> l};
        m[l] = malloc(V >> 3 * l);
        nt[l] = tiles_make(nl, nullptr);
        tl[l] = malloc(nt[l] * sizeof(tile));
        tiles_make(nl, tl[l]);
    }
    /* per draw: the fraction of voxels with ct == 0, with weight 0, and per level of masked cells and of tiles with every cell masked */
    double *f = malloc((size_t)draws * 14 * sizeof(double));
    for (int k = 0; k < draws; k++) {
        win w = {};
        data_window(d, first + (uint64_t)k, &w);
        size_t z0 = 0, w0 = 0;
        for (size_t v = 0; v < V; v++) { m[0][v] = !w.ct[v]; z0 += !w.ct[v]; w0 += !w.wt[v]; }
        double *r = f + (size_t)k * 14;
        r[0] = (double)z0 / V; r[1] = (double)w0 / V;
        if (dump) {   /* the mask of this draw, one bit per voxel (bit v & 7 of byte v >> 3), for ultra gbench --maskfile */
            char path[1200];
            snprintf(path, sizeof path, "%s/mask-%d-%llu.bits", dump, side, first + (unsigned long long)k);
            uint8_t *bits = calloc(V / 8, 1);
            for (size_t v = 0; v < V; v++) bits[v >> 3] |= (uint8_t)(m[0][v] << (v & 7));
            FILE *fp = fopen(path, "wb");
            if (!fp || fwrite(bits, 1, V / 8, fp) != V / 8 || fclose(fp)) { fprintf(stderr, "maskstat: cannot write %s\n", path); return 1; }
            free(bits);
            printf("draw %llu: ct == 0 on %.4f of the voxels -> %s\n", first + (unsigned long long)k, r[0], path);
            fflush(stdout);
        }
        for (int l = 0; l < 6; l++) {
            const int s = side >> l;
            if (l)
                for (int z = 0; z < s; z++)
                    for (int y = 0; y < s; y++)
                        for (int x = 0; x < s; x++) {
                            uint8_t a = 1;
                            for (int q = 0; q < 8; q++) a &= m[l - 1][((size_t)(2 * z + (q >> 2)) * 2 * s + 2 * y + (q >> 1 & 1)) * 2 * s + 2 * x + (q & 1)];
                            m[l][((size_t)z * s + y) * s + x] = a;
                        }
            size_t mc = 0, st = 0;
            for (size_t v = 0; v < V >> 3 * l; v++) mc += m[l][v];
            for (size_t t = 0; t < nt[l]; t++) {
                const tile *q = &tl[l][t];
                const int bz = q->b & 1023, by = q->b >> 10 & 1023, bx = q->b >> 20;
                int all = 1;
                for (int z = q->z; z < q->z + bz && all; z++)
                    for (int y = q->y; y < q->y + by && all; y++)
                        for (int x = q->x; x < q->x + bx; x++) if (!m[l][((size_t)z * s + y) * s + x]) { all = 0; break; }
                st += all;
            }
            r[2 + 2 * l] = (double)mc / (V >> 3 * l); r[3 + 2 * l] = (double)st / nt[l];
        }
        win_free(&w);
        if (k % 20 == 19) { fprintf(stderr, "maskstat: %d of %d windows\n", k + 1, draws); fflush(stderr); }
    }
    printf("maskstat: %d training windows of %d^3 (sampler draws %llu..%llu)\n", draws, side, first, first + draws - 1);
    printf("%-34s %8s %8s %8s %8s %8s %8s\n", "fraction", "mean", "min", "p10", "median", "p90", "max");
    double *col = malloc(draws * sizeof(double));
    for (int j = 0; j < 14; j++) {
        double sum = 0;
        for (int k = 0; k < draws; k++) sum += col[k] = f[(size_t)k * 14 + j];
        qsort(col, draws, sizeof(double), cmp);
        char name[64];
        if (j == 0) snprintf(name, sizeof name, "voxels with ct == 0 (skip mask)");
        else if (j == 1) snprintf(name, sizeof name, "voxels with loss weight 0");
        else if (j & 1) snprintf(name, sizeof name, "level %d tiles skipped (of %zu)", (j - 2) / 2, nt[(j - 2) / 2]);
        else snprintf(name, sizeof name, "level %d cells masked", (j - 2) / 2);
        printf("%-34s %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f\n", name, sum / draws, col[0], col[draws / 10], col[draws / 2], col[draws * 9 / 10 < draws ? draws * 9 / 10 : draws - 1],
               col[draws - 1]);
    }
    free(col); free(f);
    for (int l = 0; l < 6; l++) { free(m[l]); free(tl[l]); }
    data_close(d);
    cfg_free(c);
    return 0;
usage:
    fprintf(stderr, "usage: ultra maskstat --cfg FILE [--win N (multiple of 32; default 512)] [--draws N (default 200)] [--first I] [--dump DIR (each draw's mask, a bit per voxel)]\n");
    return 2;
}
ULTRA_CMD(maskstat, maskstat, "skip-mask statistics of training windows (ct == 0 fraction, skippable tiles per level): --cfg FILE [--win N] [--draws N] [--first I] [--dump DIR]");

/* The arena packer (arena.h). */
#include "arena.h"
#include "ultra.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static size_t vol(const int n[3]) { return (size_t)n[0] * n[1] * n[2]; }
/* the grid of crops s holding k of them with the smallest bounding volume (ties: the smaller longest side, then the longer z: the
   net's workspaces scale with an arena's y x plane, so a long arena is cheapest laid along z); returns the volume */
static size_t best(const int s[3], int k, int g[3], int side[3])
{
    size_t bv = 0;
    int bm = 0, bz = 0;
    for (int a = 1; a <= k; a++)
        for (int b = 1; a * b <= k + b - 1 && b <= k; b++) {
            const int c = (k + a * b - 1) / (a * b), q[3] = {a, b, c};
            int d[3], m = 0;
            for (int j = 0; j < 3; j++) d[j] = q[j] * s[j] + (q[j] - 1) * ARENA_SEP, m = d[j] > m ? d[j] : m;
            const size_t v = vol(d);
            if (bv && (v > bv || (v == bv && (m > bm || (m == bm && d[0] <= bz))))) continue;
            bv = v, bm = m, bz = d[0];
            memcpy(g, q, sizeof q);
            memcpy(side, d, sizeof d);
        }
    return bv;
}
int arena_pack(acrop *c, int nc, size_t maxvox, int (*an)[3])
{
    for (int i = 0; i < nc; i++) {
        for (int j = 0; j < 3; j++)
            if (c[i].n[j] <= 0 || c[i].n[j] % 32) { fprintf(stderr, "arena_pack: crop %d has side %d (positive multiples of 32)\n", i, c[i].n[j]); return -1; }
        if (vol(c[i].n) > maxvox) { fprintf(stderr, "arena_pack: crop %d (%dx%dx%d) is larger than an arena of %zu voxels\n", i, c[i].n[0], c[i].n[1], c[i].n[2], maxvox); return -1; }
        c[i].arena = -1;
    }
    int na = 0, *ix = malloc((size_t)(nc > 0 ? nc : 1) * sizeof *ix);
    for (;;) {
        int f = -1, m = 0;   /* the largest crop not placed yet, and every crop of its size */
        for (int i = 0; i < nc; i++) if (c[i].arena < 0 && (f < 0 || vol(c[i].n) > vol(c[f].n))) f = i;
        if (f < 0) break;
        for (int i = 0; i < nc; i++) if (c[i].arena < 0 && !memcmp(c[i].n, c[f].n, sizeof c[i].n)) ix[m++] = i;
        for (int at = 0; at < m;) {
            int k = m - at, g[3], side[3];
            while (best(c[f].n, k, g, side) > maxvox) k--;   /* k = 1 fits: checked above */
            for (int j = 0; j < k; j++) {
                acrop *p = &c[ix[at + j]];
                const int q[3] = {j / (g[1] * g[2]), j / g[2] % g[1], j % g[2]};
                p->arena = na;
                for (int d = 0; d < 3; d++) p->o[d] = q[d] * (p->n[d] + ARENA_SEP);
            }
            memcpy(an[na++], side, sizeof side);
            at += k;
        }
    }
    free(ix);
    return na;
}
void arena_put(uint8_t *a, const int an[3], const uint8_t *crop, const int n[3], const int o[3])
{
    for (int z = 0; z < n[0]; z++)
        for (int y = 0; y < n[1]; y++) memcpy(a + ((size_t)(o[0] + z) * an[1] + o[1] + y) * an[2] + o[2], crop + ((size_t)z * n[1] + y) * n[2], (size_t)n[2]);
}
void arena_get(const uint8_t *a, const int an[3], uint8_t *crop, const int n[3], const int o[3])
{
    for (int z = 0; z < n[0]; z++)
        for (int y = 0; y < n[1]; y++) memcpy(crop + ((size_t)z * n[1] + y) * n[2], a + ((size_t)(o[0] + z) * an[1] + o[1] + y) * an[2] + o[2], (size_t)n[2]);
}
void arena_tap(const float *tap, const int an[3], int level, int C, const int n[3], const int o[3], float *out)
{
    const int H = an[1] >> level, W = an[2] >> level, d = n[0] >> level, h = n[1] >> level, w = n[2] >> level;
    for (int z = 0; z < d; z++)
        for (int y = 0; y < h; y++)
            memcpy(out + ((size_t)z * h + y) * w * C, tap + (((size_t)((o[0] >> level) + z) * H + (o[1] >> level) + y) * W + (o[2] >> level)) * C, (size_t)w * C * sizeof *out);
}

/* the step of docs/SSL.md rung 1 (2 globals 224^3, 8 locals 96^3) and a long-range 512^3: sizes are not mixed, crops of an arena are
   ARENA_SEP apart and inside it, every byte round-trips, the rest of an arena is 0; a small budget splits a size over arenas */
static int test_arena(void)
{
    enum { NC = 11 };
    acrop c[NC];
    int an[NC][3], bad = 0;
    for (int i = 0; i < NC; i++) { const int s = i < 2 ? 224 : i < 10 ? 96 : 512; c[i] = (acrop){{s, s, s}}; }
    for (int pass = 0; pass < 2; pass++) {
        const size_t cap = pass ? (size_t)224 * 224 * 224 : (size_t)512 * 512 * 512;
        const int na = arena_pack(c, pass ? 10 : NC, cap, an);
        printf("  budget %d^3:", pass ? 224 : 512);
        for (int k = 0; k < na; k++) {
            int m = 0;
            for (int i = 0; i < (pass ? 10 : NC); i++) m += c[i].arena == k;
            printf(" %dx%dx%d (%d crops)", an[k][0], an[k][1], an[k][2], m);
            bad |= (size_t)an[k][0] * an[k][1] * an[k][2] > cap || an[k][0] % 32 || an[k][1] % 32 || an[k][2] % 32;
        }
        printf("\n");
        bad |= na != (pass ? 3 : 3);   /* 224^3: each global alone; 512^3: the two globals share; the 8 locals in a row either way (the fewest separators) */
        for (int i = 0; i < (pass ? 10 : NC); i++)
            for (int j = 0; j < (pass ? 10 : NC); j++) {
                if (c[i].arena < 0 || c[i].arena >= na) { bad = 1; continue; }
                for (int d = 0; d < 3; d++) bad |= c[i].o[d] % 32 || c[i].o[d] < 0 || c[i].o[d] + c[i].n[d] > an[c[i].arena][d];
                if (i == j || c[i].arena != c[j].arena) continue;
                int apart = 0;
                for (int d = 0; d < 3; d++) apart |= c[i].o[d] + c[i].n[d] + ARENA_SEP <= c[j].o[d] || c[j].o[d] + c[j].n[d] + ARENA_SEP <= c[i].o[d];
                bad |= !apart || c[i].n[0] != c[j].n[0];
            }
    }
    const int k = c[2].arena;   /* the locals' arena of the second pass: put, get, zeros between */
    const size_t V = (size_t)an[k][0] * an[k][1] * an[k][2], v = 96 * 96 * 96;
    uint8_t *a = calloc(V, 1), *x = malloc(v), *y = malloc(v);
    size_t nz = 0, live = 0;
    for (int i = 2; i < 10; i++) {
        for (size_t j = 0; j < v; j++) x[j] = (uint8_t)(1 + (j * 2654435761u + (unsigned)i) % 255);
        arena_put(a, an[k], x, c[i].n, c[i].o);
    }
    for (int i = 2; i < 10; i++) {
        for (size_t j = 0; j < v; j++) x[j] = (uint8_t)(1 + (j * 2654435761u + (unsigned)i) % 255);
        arena_get(a, an[k], y, c[i].n, c[i].o);
        bad |= memcmp(x, y, v) != 0;
        live += v;
    }
    for (size_t j = 0; j < V; j++) nz += a[j] != 0;
    bad |= nz != live;
    float t[4 * 4 * 4 * 2], o[2 * 2 * 2 * 2];   /* a tap of a 128^3 arena at level 5, the crop at (64, 0, 64) */
    for (int j = 0; j < 128; j++) t[j] = (float)j;
    arena_tap(t, (int[3]){128, 128, 128}, 5, 2, (int[3]){64, 64, 64}, (int[3]){64, 0, 64}, o);
    bad |= o[0] != (float)(((2 * 4 + 0) * 4 + 2) * 2) || o[15] != (float)(((3 * 4 + 1) * 4 + 3) * 2 + 1);
    free(a); free(x); free(y);
    return bad;
}
ULTRA_TEST(arena);

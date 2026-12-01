#include "fill.h"
#include "ultra.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int64_t zfill(uint8_t *ct, const int n[3])
{
    const int D = n[0], H = n[1], W = n[2];
    const int64_t sy = W, sz = (int64_t)H * W;
    int64_t filled = 0;
    for (int z = 0; z < D; z++)
        for (int y = 0; y < H; y++) {
            uint8_t *r = ct + z * sz + y * sy;
            for (int x = 0; x < W; x++) {
                if (r[x]) continue;
                /* face neighbours first: inside a mask region one of them is 0 and the voxel is rejected at once */
                int sum = 0, cnt = 0, ok = 1;
                const int64_t off[6] = {-1, 1, -sy, sy, -sz, sz};
                const int in[6] = {x > 0, x < W - 1, y > 0, y < H - 1, z > 0, z < D - 1};
                for (int k = 0; k < 6 && ok; k++)
                    if (in[k]) { const int v = r[x + off[k]]; ok = v != 0, sum += v, cnt++; }
                if (!ok || !cnt) continue;
                for (int dz = -3; dz <= 3 && ok; dz++) {
                    if (z + dz < 0 || z + dz >= D) continue;
                    for (int dy = -3; dy <= 3 && ok; dy++) {
                        if (y + dy < 0 || y + dy >= H) continue;
                        const uint8_t *q = r + dz * sz + dy * sy;
                        for (int dx = -3; dx <= 3; dx++)
                            if (x + dx >= 0 && x + dx < W && !q[x + dx] && (dz | dy | dx)) { ok = 0; break; }
                    }
                }
                /* an isolated 0 has no 0 within 3 voxels, so writing in place cannot change the decision for any other voxel */
                if (ok) r[x] = (uint8_t)((2 * sum + cnt) / (2 * cnt)), filled++;
            }
        }
    return filled;
}

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)
static int test_zfill(void)
{
    const int n[3] = {20, 24, 28};
    const int64_t V = (int64_t)n[0] * n[1] * n[2];
    uint8_t *a = malloc(V), *b = malloc(V);
    uint64_t s = 1;
    for (int64_t i = 0; i < V; i++) s = s * 6364136223846793005ull + 1442695040888963407ull, a[i] = (uint8_t)(100 + (s >> 59));
#define A(z, y, x) a[((z) * n[1] + (y)) * n[2] + (x)]
    A(10, 12, 14) = 0;                                   /* isolated: filled */
    const int want = (A(10, 12, 13) + A(10, 12, 15) + A(10, 11, 14) + A(10, 13, 14) + A(9, 12, 14) + A(11, 12, 14) + 3) / 6;
    A(4, 4, 4) = 0, A(4, 4, 6) = 0;                      /* two zeros 2 apart: both stay */
    A(15, 20, 3) = 0, A(15, 20, 4) = 0;                  /* adjacent pair: stays */
    A(0, 0, 20) = 0;                                     /* isolated at a corner edge of the window: filled from 3 neighbours... */
    A(19, 23, 27) = 0;                                   /* ...and at the far corner */
    for (int z = 0; z < 6; z++) for (int y = 14; y < 24; y++) for (int x = 20; x < 28; x++) if (z + y - 14 + x - 20 > 9) A(z, y, x) = 0;   /* a mask region: stays */
    A(0, 0, 20) = 0;
    memcpy(b, a, V);
    const int64_t f = zfill(a, n);
    CHECK(f == 3);
    CHECK(A(10, 12, 14) == want && A(0, 0, 20) >= 100 && A(19, 23, 27) >= 100);
    CHECK(!A(4, 4, 4) && !A(4, 4, 6) && !A(15, 20, 3) && !A(15, 20, 4));
    int64_t diff = 0;
    for (int64_t i = 0; i < V; i++) diff += a[i] != b[i];
    CHECK(diff == 3);
    CHECK(zfill(a, n) == 0);                             /* idempotent */
    uint8_t one = 0;
    CHECK(zfill(&one, (const int[3]){1, 1, 1}) == 0 && !one);
    free(a), free(b);
    return 0;
}
ULTRA_TEST(zfill);

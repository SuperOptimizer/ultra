#include "tiles.h"
#include "conv.h"
#include "mx.h"

/* the window cut into k[0] x k[1] x k[2] near-equal boxes: fewest tiles, then fewest staged halo positions */
static void split(const int m[3], int k[3])
{
    long bt = -1, bh = 0;
    for (int bx = 1; bx <= m[2] && bx <= TILE_P; bx++)
        for (int by = 1; by <= m[1] && bx * by <= TILE_P; by++) {
            int bz = TILE_P / (bx * by);
            if (bz > m[0]) bz = m[0];
            while (bz && (bz + 2) * (by + 2) * (bx + 2) > TILE_H) bz--;
            if (!bz) break;
            const int kz = (m[0] + bz - 1) / bz, ky = (m[1] + by - 1) / by, kx = (m[2] + bx - 1) / bx;
            const long nt = (long)kz * ky * kx;
            const long h = nt * ((m[0] + kz - 1) / kz + 2) * ((m[1] + ky - 1) / ky + 2) * ((m[2] + kx - 1) / kx + 2);
            if (bt < 0 || nt < bt || (nt == bt && h < bh)) { bt = nt; bh = h; k[0] = kz; k[1] = ky; k[2] = kx; }
        }
}

size_t tiles_make(const int n[3], tile *t)
{
    int k[3];
    split(n, k);
    size_t c = 0;
    for (int iz = 0; iz < k[0]; iz++)
        for (int iy = 0; iy < k[1]; iy++)
            for (int ix = 0; ix < k[2]; ix++, c++)
                if (t) {
                    const int z0 = iz * n[0] / k[0], y0 = iy * n[1] / k[1], x0 = ix * n[2] / k[2];
                    const int bz = (iz + 1) * n[0] / k[0] - z0, by = (iy + 1) * n[1] / k[1] - y0, bx = (ix + 1) * n[2] / k[2] - x0;
                    t[c] = (tile){z0, y0, x0, bz | by << 10 | bx << 20};
                }
    return c;
}

void conv_wpack(const float *W, int ci, int co, int rows, int bwd, uint8_t *w)
{
    const int ki = bwd ? co : ci, ko = bwd ? ci : co;
    for (int cb = 0; cb < ko / 32; cb++)
        for (int ch = 0; ch < ki / 32; ch++) {
            uint8_t *seg = w + ((size_t)cb * (ki / 32) + ch) * CONV_WSEG, *ss = seg + 14 * 1024;
            for (int t = 0; t < 28; t++)
                for (int r = 0; r < 32; r++) {
                    const int o = cb * 32 + r;
                    float v[32];
                    for (int i = 0; i < 32; i++) {
                        const int k = ch * 32 + i;
                        v[i] = t == 27 ? 0.f : bwd ? (k < rows ? W[((size_t)k * ci + o) * 27 + 26 - t] : 0.f)
                                                   : (o < rows ? W[((size_t)o * ci + k) * 27 + t] : 0.f);
                    }
                    const int pp = t / 2, h = t & 1;
                    ss[(pp * 32 + r) * 2 + h] = (uint8_t)mx4_enc(v, 0, 0, 0, seg + pp * 1024 + r * 32 + ((h ^ (r >> 2 & 1)) << 4));
                }
        }
}

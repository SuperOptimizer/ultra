/* ssl_rel's device side: the pools of the pairs' boxes on a device tap, and the token gradient spread back (ssl_rel.c is the reference) */
#include "ssl_rel_k.h"
#include "ultra.h"
#include <cuda_runtime_api.h>
#include <stdlib.h>

typedef struct { int *box; float *x; int *cnt; int cap; } srd;
/* one block per box, thread c over channels (coalesced: the tap is channels-last) */
__global__ void srel_pool_k(const float *__restrict__ tap, const uint8_t *__restrict__ mk, int n1, int n2, int C, const int *__restrict__ box, float *x, int *cnt)
{
    const int *b = box + 6 * blockIdx.x;
    int k = 0;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        double s = 0;
        k = 0;
        for (int z = b[0]; z < b[0] + b[3]; z++)
            for (int y = b[1]; y < b[1] + b[4]; y++)
                for (int xx = b[2]; xx < b[2] + b[5]; xx++) {
                    const size_t v = ((size_t)z * n1 + y) * n2 + xx;
                    if (mk && mk[v]) continue;
                    s += tap[v * C + c], k++;
                }
        x[(size_t)blockIdx.x * C + c] = k ? (float)(s / k) : 0.f;
    }
    if (!threadIdx.x) cnt[blockIdx.x] = k;
}
__global__ void srel_spread_k(float *g, const uint8_t *__restrict__ mk, int n1, int n2, int C, const int *__restrict__ box, const float *__restrict__ dx,
                              const int *__restrict__ cnt, float f)
{
    const int *b = box + 6 * blockIdx.x;
    const int n = cnt[blockIdx.x];
    if (!n) return;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float d = f * dx[(size_t)blockIdx.x * C + c] / n;
        for (int z = b[0]; z < b[0] + b[3]; z++)
            for (int y = b[1]; y < b[1] + b[4]; y++)
                for (int xx = b[2]; xx < b[2] + b[5]; xx++) {
                    const size_t v = ((size_t)z * n1 + y) * n2 + xx;
                    if (mk && mk[v]) continue;
                    atomicAdd(g + v * C + c, d);   /* boxes of different pairs may overlap */
                }
    }
}
static srd *dev(srel *q, int np)
{
    srd *d = (srd *)q->dev;
    if (!d) d = (srd *)calloc(1, sizeof *d), q->dev = d;
    if (np > d->cap) {
        if (d->cap) cudaFree(d->box);
        d->cap = np;
        const size_t nb = (size_t)2 * np;
        void *m;
        GPU_CK(cudaMalloc(&m, nb * 6 * 4 + nb * q->c.cg * 4 + nb * 4));
        d->box = (int *)m, d->x = (float *)(d->box + nb * 6), d->cnt = (int *)(d->x + nb * q->c.cg);
    }
    return d;
}
static void boxes(srd *d, const srel_pair *p, int np)
{
    int *h = (int *)malloc((size_t)np * 12 * 4);
    for (int i = 0; i < np; i++)
        for (int k = 0; k < 6; k++) h[12 * i + k] = p[i].a[k], h[12 * i + 6 + k] = p[i].b[k];
    gpu_up(d->box, h, (size_t)np * 12 * 4);
    free(h);
}
void srelg_pool(srel *q, const float *tap5, const uint8_t *mk5, const int n5[3], const srel_pair *p, int np)
{
    if (!np) return;
    srd *d = dev(q, np);
    boxes(d, p, np);
    srel_pool_k<<<2 * np, 192>>>(tap5, mk5, n5[1], n5[2], q->c.cg, d->box, d->x, d->cnt);
    gpu_down(q->x, d->x, (size_t)2 * np * q->c.cg * 4);
    gpu_down(q->cnt, d->cnt, (size_t)2 * np * 4);
}
void srelg_spread(srel *q, float *gtap5, const uint8_t *mk5, const int n5[3], const srel_pair *p, int np, float f)
{
    if (!np) return;
    srd *d = (srd *)q->dev;   /* the pool of this call set boxes and counts */
    gpu_up(d->x, q->dx, (size_t)2 * np * q->c.cg * 4);
    (void)p;
    srel_spread_k<<<2 * np, 192>>>(gtap5, mk5, n5[1], n5[2], q->c.cg, d->box, d->x, d->cnt, f);
    GPU_CK(cudaGetLastError());
}
void srelg_free(srel *q)
{
    srd *d = (srd *)q->dev;
    if (!d) return;
    if (d->cap) cudaFree(d->box);
    free(d);
    q->dev = nullptr;
}

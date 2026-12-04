/* ssl_aux.h's d_1 grey head on the device: one thread per voxel of the arena; the head's gradient summed in shared memory per block */
#include "ultra.h"
#include "ssl_aux.h"
#include "gpu.h"
#include <cuda_runtime_api.h>
#include <stdlib.h>

struct m1dev { float *W, *b, *dW, *db; double *acc; };
static unsigned nb(size_t n) { return (unsigned)((n + 255) / 256); }

__global__ void m1_count_k(const uint8_t *__restrict__ tg, const uint8_t *__restrict__ mk, size_t V, double *acc)
{
    const size_t v = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int c = v < V && mk[v] && tg[v];
    for (int o = 16; o; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
    if (!(threadIdx.x & 31) && c) atomicAdd(acc, (double)c);
}
__global__ void m1_k(const float *__restrict__ W, const float *__restrict__ b, const float *__restrict__ tap, const uint8_t *__restrict__ tg,
                     const uint8_t *__restrict__ mk, int n0, int n1, int n2, float sc, float *g1, float *dW, float *db, double *acc)
{
    __shared__ float sW[MGM1_OUT * MGM1_C], sb[MGM1_OUT];
    for (int i = threadIdx.x; i < MGM1_OUT * MGM1_C; i += blockDim.x) sW[i] = 0.f;
    for (int i = threadIdx.x; i < MGM1_OUT; i += blockDim.x) sb[i] = 0.f;
    __syncthreads();
    const size_t V = (size_t)n0 * n1 * n2, v = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    double L = 0;
    if (v < V && mk[v] && tg[v]) {
        const int x = (int)(v % n2), y = (int)(v / n2 % n1), z = (int)(v / ((size_t)n1 * n2));
        const int m1 = n1 / 2, m2 = n2 / 2;
        const size_t c = ((size_t)(z / 2) * m1 + y / 2) * m2 + x / 2;
        const int sub = (z & 1) * 4 + (y & 1) * 2 + (x & 1), bin = tg[v] >> 4;
        float f[MGM1_C], lg[16], mx = -3.4028235e38f, Z = 0.f;
        for (int i = 0; i < MGM1_C; i++) { const float t = tap[c * MGM1_C + i]; f[i] = t > 0.f ? t : 0.f; }
        for (int k = 0; k < 16; k++) {
            const float *wr = W + (size_t)(sub * 16 + k) * MGM1_C;
            float a = b[sub * 16 + k];
            for (int i = 0; i < MGM1_C; i++) a += __ldg(wr + i) * f[i];
            lg[k] = a, mx = fmaxf(mx, a);
        }
        for (int k = 0; k < 16; k++) Z += expf(lg[k] - mx);
        L = -(double)(lg[bin] - mx - logf(Z));
        float gf[MGM1_C];
        for (int i = 0; i < MGM1_C; i++) gf[i] = 0.f;
        for (int k = 0; k < 16; k++) {
            const float d = sc * (expf(lg[k] - mx) / Z - (k == bin ? 1.f : 0.f));
            const int o = sub * 16 + k;
            atomicAdd(sb + o, d);
            for (int i = 0; i < MGM1_C; i++) {
                if (f[i] > 0.f) atomicAdd(sW + (size_t)o * MGM1_C + i, d * f[i]), gf[i] += d * __ldg(W + (size_t)o * MGM1_C + i);
            }
        }
        for (int i = 0; i < MGM1_C; i++) if (gf[i] != 0.f) atomicAdd(g1 + c * MGM1_C + i, gf[i]);
    }
    for (int o = 16; o; o >>= 1) L += __shfl_xor_sync(0xffffffffu, L, o);
    if (!(threadIdx.x & 31) && L != 0) atomicAdd(acc + 1, L);
    __syncthreads();
    for (int i = threadIdx.x; i < MGM1_OUT * MGM1_C; i += blockDim.x) if (sW[i] != 0.f) atomicAdd(dW + i, sW[i]);
    for (int i = threadIdx.x; i < MGM1_OUT; i += blockDim.x) if (sb[i] != 0.f) atomicAdd(db + i, sb[i]);
}
__global__ void m1_ms_k(float *g, size_t n, float sc, double *acc)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    double s = 0;
    if (i < n) { if (sc != 1.f) g[i] *= sc; else s = (double)g[i] * g[i]; }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (!(threadIdx.x & 31) && s != 0) atomicAdd(acc, s);
}

ULTRA_C void *ssl_mgm1_dev_open(void)
{
    m1dev *d = (m1dev *)calloc(1, sizeof *d);
    GPU_CK(cudaMalloc((void **)&d->W, MGM1_OUT * MGM1_C * 4));
    GPU_CK(cudaMalloc((void **)&d->b, MGM1_OUT * 4));
    GPU_CK(cudaMalloc((void **)&d->dW, MGM1_OUT * MGM1_C * 4));
    GPU_CK(cudaMalloc((void **)&d->db, MGM1_OUT * 4));
    GPU_CK(cudaMalloc((void **)&d->acc, 4 * sizeof(double)));
    return d;
}
ULTRA_C void ssl_mgm1_dev_close(void *p)
{
    m1dev *d = (m1dev *)p;
    if (!d) return;
    cudaFree(d->W), cudaFree(d->b), cudaFree(d->dW), cudaFree(d->db), cudaFree(d->acc);
    free(d);
}
ULTRA_C double ssl_mgm1_dev_arena(void *p, const float *W, const float *b, int, const float *tap1, const uint8_t *target, const uint8_t *mask, const int n[3],
                                  double w, float *g1, float *dW, float *db)
{
    m1dev *d = (m1dev *)p;
    const size_t V = (size_t)n[0] * n[1] * n[2], V1 = V / 8;
    gpu_up(d->W, W, MGM1_OUT * MGM1_C * 4), gpu_up(d->b, b, MGM1_OUT * 4);
    GPU_CK(cudaMemset(d->dW, 0, MGM1_OUT * MGM1_C * 4)), GPU_CK(cudaMemset(d->db, 0, MGM1_OUT * 4));
    GPU_CK(cudaMemset(d->acc, 0, 4 * sizeof(double)));
    GPU_CK(cudaMemset(g1, 0, V1 * MGM1_C * 4));
    m1_count_k<<<nb(V), 256>>>(target, mask, V, d->acc);
    double a[2];
    gpu_down(a, d->acc, 8);
    if (!(a[0] > 0)) return 0;
    m1_k<<<nb(V), 256>>>(d->W, d->b, tap1, target, mask, n[0], n[1], n[2], (float)(w / a[0]), g1, d->dW, d->db, d->acc);
    gpu_down(a, d->acc, 16);
    float hW[MGM1_OUT * MGM1_C], hb[MGM1_OUT];
    gpu_down(hW, d->dW, sizeof hW), gpu_down(hb, d->db, sizeof hb);
    for (int i = 0; i < MGM1_OUT * MGM1_C; i++) dW[i] += hW[i];
    for (int i = 0; i < MGM1_OUT; i++) db[i] += hb[i];
    return w * a[1] / a[0];
}
ULTRA_C double ssl_mgm1_dev_ms(void *p, float *g1, size_t n, float sc)
{
    m1dev *d = (m1dev *)p;
    GPU_CK(cudaMemset(d->acc + 2, 0, sizeof(double)));
    m1_ms_k<<<nb(n), 256>>>(g1, n, sc, d->acc + 2);
    double s = 0;
    gpu_down(&s, d->acc + 2, 8);
    return sc != 1.f ? 0 : s / (double)(n ? n : 1);
}

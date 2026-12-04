#include "ultra.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>

static thread_local char *arena;
static thread_local size_t cap, top;
static thread_local cudaEvent_t ev0, ev1;

void gpu_ck(int err, const char *what, const char *file, int line)
{
    if (err == cudaSuccess) return;
    fprintf(stderr, "%s:%d: %s: %s\n", file, line, what, cudaGetErrorString((cudaError_t)err));
    abort();
}

int gpu_count(void) { int n = 0; return cudaGetDeviceCount(&n) == cudaSuccess ? n : 0; }
int gpu_dev_index(int n)
{
    int dev = -1;
    GPU_CK(cudaGetDevice(&dev));
    if (dev >= 0 && dev < n) return dev;
    fprintf(stderr, "gpu: device %d beyond a per-device table of %d\n", dev, n);
    exit(2);
}
static int test_dev = -1;   /* ultra test --gpu N */
static int test_asked;      /* since gpu_test_reset: 1 a card was given, 2 one was refused */
void gpu_test_set(int dev) { test_dev = dev; }
void gpu_test_reset(void) { test_asked = 0; }
int gpu_test_asked(void) { return test_asked; }
int gpu_test_dev(void)
{
    const int n = gpu_count();
    test_asked |= 2;
    if (n < 1) {
        printf("  skip: no CUDA device\n");
        return -1;
    }
    if (test_dev >= n) {
        printf("  skip: --gpu %d, and there are %d CUDA devices\n", test_dev, n);
        return -1;
    }
    if (test_dev < 0) {   /* no default card: the desk's cards belong to the runs on them (a test there broke a run's start, 2026-12-03) */
        printf("  skip: a GPU test runs only on the card named by --gpu N\n");
        return -1;
    }
    test_asked = (test_asked & ~2) | 1;
    return test_dev;
}

void gpu_open(int dev, size_t arena_bytes)
{
    GPU_CK(cudaSetDevice(dev));
    GPU_CK(cudaMalloc((void **)&arena, arena_bytes));
    cap = arena_bytes;
    top = 0;
    GPU_CK(cudaEventCreate(&ev0));
    GPU_CK(cudaEventCreate(&ev1));
}

void gpu_close(void)
{
    GPU_CK(cudaEventDestroy(ev0));
    GPU_CK(cudaEventDestroy(ev1));
    GPU_CK(cudaFree(arena));
    arena = nullptr;
    cap = top = 0;
}

void *gpu_alloc(size_t bytes)
{
    size_t at = (top + 255) & ~(size_t)255;
    if (at + bytes > cap) {
        fprintf(stderr, "gpu_alloc: %zu bytes do not fit (%zu of %zu used)\n", bytes, top, cap);
        abort();
    }
    top = at + bytes;
    return arena + at;
}

size_t gpu_mark(void) { return top; }
void gpu_reset(size_t mark) { top = mark; }

void gpu_up(void *dev, const void *host, size_t bytes) { GPU_CK(cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice)); }
void gpu_down(void *host, const void *dev, size_t bytes) { GPU_CK(cudaMemcpy(host, dev, bytes, cudaMemcpyDeviceToHost)); }

void gpu_sync_at(const char *file, int line)
{
    gpu_ck(cudaDeviceSynchronize(), "cudaDeviceSynchronize", file, line);
    gpu_ck(cudaGetLastError(), "cudaGetLastError", file, line);
}

void gpu_t0(void) { GPU_CK(cudaEventRecord(ev0, 0)); }

double gpu_ms(void)
{
    float ms;
    GPU_CK(cudaEventRecord(ev1, 0));
    GPU_CK(cudaEventSynchronize(ev1));
    GPU_CK(cudaEventElapsedTime(&ms, ev0, ev1));
    return ms;
}

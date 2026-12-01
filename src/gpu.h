#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif
void gpu_open(int dev, size_t arena_bytes);
void gpu_close(void);
void *gpu_alloc(size_t bytes);
size_t gpu_mark(void);
void gpu_reset(size_t mark);
void gpu_up(void *dev, const void *host, size_t bytes);
void gpu_down(void *host, const void *dev, size_t bytes);
void gpu_t0(void);
double gpu_ms(void);
#define gpu_sync() gpu_sync_at(__FILE__, __LINE__)
void gpu_sync_at(const char *file, int line);
#define GPU_CK(x) gpu_ck((x), #x, __FILE__, __LINE__)
void gpu_ck(int err, const char *what, const char *file, int line);
/* the GPU a test uses: the N of "ultra test [name] --gpu N" (gpu_test_set), else 1 when there are two or more (the desk's second card), else 0; -1 with a "skip: no CUDA
   device" line when there is none. GPU_TEST_DEV(d) declares d and returns ULTRA_SKIP from the test when there is no GPU */
int gpu_test_dev(void);
void gpu_test_set(int dev);
int gpu_count(void);   /* CUDA devices; 0 when there is no driver or no device */
#define GPU_TEST_DEV(d) const int d = gpu_test_dev(); if (d < 0) return ULTRA_SKIP
#ifdef __cplusplus
}
#endif

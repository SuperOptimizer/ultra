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
/* the GPU a test uses: the N of "ultra test [name] --gpu N" (gpu_test_set). There is no default card: without --gpu, and when there is
   no CUDA device or no device N, -1 with a "skip: ..." line (a test on an unnamed card once took memory from a run sized to the
   card's free memory). GPU_TEST_DEV(d) declares d and returns ULTRA_SKIP from the test then */
int gpu_test_dev(void);
void gpu_test_set(int dev);
/* the runner's record of one test: gpu_test_reset before it, gpu_test_asked after it: 1 it was given a card, 2 it asked and was refused
   (no --gpu N, or no device N), 0 it never asked */
void gpu_test_reset(void);
int gpu_test_asked(void);
int gpu_count(void);   /* CUDA devices; 0 when there is no driver or no device */
/* the current device as the index into a per-device table of n entries; a device beyond the table is an error (message, exit 2) */
int gpu_dev_index(int n);
#define GPU_TEST_DEV(d) const int d = gpu_test_dev(); if (d < 0) return ULTRA_SKIP
#ifdef __cplusplus
}
#endif

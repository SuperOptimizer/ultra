#include "ultra.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern const ultra_test __start_ultra_tests[], __stop_ultra_tests[];

/* Exit status: 0 when at least one selected test passed and none failed. A run in which every selected test skipped is not a pass (exit 3):
   a default `ultra test` without --gpu once reported green while no GPU training, predict or SSL test ran. --require-gpu 1: also exit 4
   when a test that needs a card was refused one, or when no test ran on a card (a GPU test run whose card was missing or busy). */
static int run_tests(int argc, char **argv)
{
    const char *name = nullptr;
    int require_gpu = 0;
    for (int i = 1; i < argc; i++) {   /* [name] [--gpu N] [--require-gpu 1], in any order */
        char *e = nullptr;
        if (!strcmp(argv[i], "--gpu") && i + 1 < argc) {
            const long g = strtol(argv[++i], &e, 10);
            if (!*argv[i] || *e || g < 0 || g > 63) goto usage;
            gpu_test_set((int)g);
        } else if (!strcmp(argv[i], "--require-gpu") && i + 1 < argc) {
            const long g = strtol(argv[++i], &e, 10);
            if (!*argv[i] || *e || (g != 0 && g != 1)) goto usage;
            require_gpu = (int)g;
        } else if (argv[i][0] != '-' && !name) name = argv[i];
        else goto usage;
    }
    int ran = 0, failed = 0, skipped = 0, gpu_ran = 0, gpu_refused = 0;
    char skips[4096] = "", refused[4096] = "";
    for (const ultra_test *t = __start_ultra_tests; t < __stop_ultra_tests; t++) {
        if (name && strcmp(t->name, name)) continue;
        gpu_test_reset();
        int bad = t->fn();
        const int g = gpu_test_asked();
        printf("%s %s\n", bad == ULTRA_SKIP ? "SKIP" : bad ? "FAIL" : "PASS", t->name);
        fflush(stdout);   /* a later test that aborts must not take these lines with it */
        ran++;
        gpu_ran += (g & 1) != 0;
        if (bad == ULTRA_SKIP) {
            skipped++;
            char *l = (g & 2) ? refused : skips;
            const size_t k = strlen(l);
            if (k + strlen(t->name) + 2 < sizeof skips) snprintf(l + k, sizeof skips - k, " %s", t->name);
            gpu_refused += (g & 2) != 0;
        }
        failed += bad != 0 && bad != ULTRA_SKIP;
    }
    if (!ran) {
        fprintf(stderr, "ultra test: no such test\n");
        return 2;
    }
    printf("%d run, %d failed, %d skipped: %d without a card (GPU tests; --gpu N), %d others; %d ran on a card\n", ran, failed, skipped, gpu_refused,
           skipped - gpu_refused, gpu_ran);
    if (*refused) printf("skipped, no card:%s\n", refused);
    if (*skips) printf("skipped, other:%s\n", skips);
    if (failed) return 1;
    if (skipped == ran) {
        printf("NOT PASSED: every selected test skipped\n");
        return 3;
    }
    if (require_gpu && (gpu_refused || !gpu_ran)) {
        printf("NOT PASSED: --require-gpu 1, and %s\n", gpu_refused ? "GPU tests were refused a card" : "no test ran on a card");
        return 4;
    }
    return 0;
usage:
    fprintf(stderr, "usage: ultra test [name] [--gpu N] [--require-gpu 1]\n");
    return 2;
}
ULTRA_CMD(test, run_tests, "run all tests or one: test [name] [--gpu N] [--require-gpu 1] (N: the CUDA device the GPU tests use; without it they skip: "
                           "no default card. Exit 0 needs a pass and no failure; every test skipped exits 3; --require-gpu 1 exits 4 when a GPU test "
                           "had no card or none ran on one)");

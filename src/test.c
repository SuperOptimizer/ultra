#include "ultra.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern const ultra_test __start_ultra_tests[], __stop_ultra_tests[];

static int run_tests(int argc, char **argv)
{
    const char *name = nullptr;
    for (int i = 1; i < argc; i++) {   /* [name] [--gpu N], in either order */
        char *e = nullptr;
        if (!strcmp(argv[i], "--gpu") && i + 1 < argc) {
            const long g = strtol(argv[++i], &e, 10);
            if (!*argv[i] || *e || g < 0 || g > 63) goto usage;
            gpu_test_set((int)g);
        } else if (argv[i][0] != '-' && !name) name = argv[i];
        else goto usage;
    }
    int ran = 0, failed = 0, skipped = 0;
    for (const ultra_test *t = __start_ultra_tests; t < __stop_ultra_tests; t++) {
        if (name && strcmp(t->name, name)) continue;
        int bad = t->fn();
        printf("%s %s\n", bad == ULTRA_SKIP ? "SKIP" : bad ? "FAIL" : "PASS", t->name);
        fflush(stdout);   /* a later test that aborts must not take these lines with it */
        ran++;
        skipped += bad == ULTRA_SKIP;
        failed += bad != 0 && bad != ULTRA_SKIP;
    }
    if (!ran) {
        fprintf(stderr, "ultra test: no such test\n");
        return 2;
    }
    printf("%d run, %d failed, %d skipped\n", ran, failed, skipped);
    return failed != 0;
usage:
    fprintf(stderr, "usage: ultra test [name] [--gpu N]\n");
    return 2;
}
ULTRA_CMD(test, run_tests, "run all tests or one: test [name] [--gpu N] (N: the CUDA device the GPU tests use; without it they skip: no default card)");

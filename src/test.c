#include "ultra.h"
#include <stdio.h>
#include <string.h>

extern const ultra_test __start_ultra_tests[], __stop_ultra_tests[];

static int run_tests(int argc, char **argv)
{
    if (argc > 2) {
        fprintf(stderr, "usage: ultra test [name]\n");
        return 2;
    }
    int ran = 0, failed = 0, skipped = 0;
    for (const ultra_test *t = __start_ultra_tests; t < __stop_ultra_tests; t++) {
        if (argc == 2 && strcmp(t->name, argv[1])) continue;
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
}
ULTRA_CMD(test, run_tests, "run all tests or one: test [name]");

#include "ultra.h"
#include "fp.h"
#include <stdio.h>
#include <string.h>

extern const ultra_cmd __start_ultra_cmds[], __stop_ultra_cmds[];

int main(int argc, char **argv)
{
    fp_flush_denormals();   /* before any thread exists: every thread inherits it */
    /* if the machine runs out of memory, the kernel must kill this process first, never the session or desktop it was started from */
    FILE *oom = fopen("/proc/self/oom_score_adj", "w");
    if (oom) fputs("1000", oom), fclose(oom);
    if (argc < 2) goto usage;
    for (const ultra_cmd *c = __start_ultra_cmds; c < __stop_ultra_cmds; c++)
        if (!strcmp(c->name, argv[1])) return c->fn(argc - 1, argv + 1);
    fprintf(stderr, "ultra: unknown subcommand '%s'\n", argv[1]);
usage:
    fprintf(stderr, "usage: ultra <subcommand> [--key value ...]\n");
    for (const ultra_cmd *c = __start_ultra_cmds; c < __stop_ultra_cmds; c++)
        fprintf(stderr, "  %-10s %s\n", c->name, c->help);
    return 2;
}

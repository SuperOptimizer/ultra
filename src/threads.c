#include "ultra.h"
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* one cgroup cpu limit file: v2 "QUOTA PERIOD" (or "max PERIOD"), v1 the quota and period files; whole CPUs rounded up, 0 = none */
static long v2_cpus(const char *dir)
{
    char p[1100], q[32];
    long per = 0, c = 0;
    snprintf(p, sizeof p, "/sys/fs/cgroup%s/cpu.max", dir);
    FILE *f = fopen(p, "r");
    if (!f) return 0;
    if (fscanf(f, "%31s %ld", q, &per) == 2 && strcmp(q, "max") && per > 0 && atol(q) > 0) c = (atol(q) + per - 1) / per;
    fclose(f);
    return c;
}
static long v1_cpus(const char *dir)
{
    char p[256];
    long q = 0, per = 0;
    snprintf(p, sizeof p, "/sys/fs/cgroup/%s/cpu.cfs_quota_us", dir);
    FILE *f = fopen(p, "r");
    if (!f) return 0;
    if (fscanf(f, "%ld", &q) != 1) q = 0;
    fclose(f);
    snprintf(p, sizeof p, "/sys/fs/cgroup/%s/cpu.cfs_period_us", dir);
    if (!(f = fopen(p, "r"))) return 0;
    if (fscanf(f, "%ld", &per) != 1) per = 0;
    fclose(f);
    return q > 0 && per > 0 ? (q + per - 1) / per : 0;
}

/* Worker threads: the CPUs this process may really use, the smallest of the affinity mask, the cgroup v2 cpu.max quota of this
   cgroup and each ancestor (rounded up), and the cgroup v1 cfs quota; at least 1. sysconf(_SC_NPROCESSORS_ONLN) counts the host:
   256 on a RunPod pod whose cgroup allows 6.8 CPUs (2026-12-01). */
int ultra_threads(void)
{
    static _Atomic int memo;
    int n = memo;
    if (n) return n;
    cpu_set_t s;
    n = sched_getaffinity(0, sizeof s, &s) ? (int)sysconf(_SC_NPROCESSORS_ONLN) : CPU_COUNT(&s);
    char cg[1024] = "";
    FILE *f = fopen("/proc/self/cgroup", "r");
    if (f) {
        char line[1100];
        while (fgets(line, sizeof line, f))
            if (!strncmp(line, "0::", 3)) { snprintf(cg, sizeof cg, "%s", line + 3); cg[strcspn(cg, "\n")] = 0; }
        fclose(f);
    }
    if (!strcmp(cg, "/")) cg[0] = 0;
    for (;;) {   /* this cgroup, then each ancestor up to the root */
        const long c = v2_cpus(cg);
        if (c > 0 && c < n) n = (int)c;
        char *sl = strrchr(cg, '/');
        if (!sl) break;
        *sl = 0;
    }
    const char *v1[] = {"cpu", "cpu,cpuacct", "cpuacct,cpu"};
    for (int i = 0; i < 3; i++) { const long c = v1_cpus(v1[i]); if (c > 0 && c < n) n = (int)c; }
    if (n < 1) n = 1;
    memo = n;
    return n;
}

static int threads_cmd(int argc, char **argv)
{
    (void)argv;
    if (argc != 1) { fprintf(stderr, "usage: ultra threads\n"); return 2; }
    printf("%d worker threads (sysconf says %ld online CPUs)\n", ultra_threads(), sysconf(_SC_NPROCESSORS_ONLN));
    return 0;
}
ULTRA_CMD(threads, threads_cmd, "worker threads this process uses: affinity mask and cgroup CPU quota, not the host's CPU count");

void ultra_spawn(pthread_t *t, void *(*fn)(void *), void *arg, const char *what)
{
    const int e = pthread_create(t, nullptr, fn, arg);
    if (!e) return;
    fprintf(stderr, "%s: cannot create a thread: %s\n", what, strerror(e));
    abort();
}

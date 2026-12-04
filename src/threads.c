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

/* the default's cap: data.c's loaders measured on 24 cores, 256^3 windows: 1 / 2 / 4 / 8 / 12 loaders 1.08 / 0.66 / 0.47 / 0.39 / 0.32 s
   per window, a second series flat from 8 to 16 (each loader's own steps already run on every core), so more than 16 only queue */
int ultra_loaders(int cfg_loaders, const char *who)
{
    const int nt = ultra_threads();
    if (cfg_loaders > 0) {
        if (cfg_loaders > nt) fprintf(stderr, "%s: loaders %d, above the %d cores this process may use\n", who, cfg_loaders, nt);
        return cfg_loaders;
    }
    const int k = nt / 3;
    return k < 1 ? 1 : k > ULTRA_LOADERS_MAX ? ULTRA_LOADERS_MAX : k;
}

static int test_loaders(void)
{
    const int nt = ultra_threads(), d = ultra_loaders(0, "test"), want = nt / 3 < 1 ? 1 : nt / 3 > ULTRA_LOADERS_MAX ? ULTRA_LOADERS_MAX : nt / 3;
    printf("  loaders: %d cores, default %d\n", nt, d);
    return d != want || ultra_loaders(5, "test") != 5 || ultra_loaders(nt + 1, "test (a warning is expected)") != nt + 1;
}
ULTRA_TEST(loaders);

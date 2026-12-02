/* The training loop (NETSPEC 7): a step is net_grad on one window, or on cfg `arenas` windows with their gradients summed
   (net_accum), then net_apply; the step size is the optimiser's (no schedule here). */
#include "data.h"
#include <math.h>
#include "fp.h"
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static int save(const net *n, const data *d, const cfg *c, int step, const char *out)
{
    ckpt *k = ckpt_new();
    char *man = data_manifest(d);
    const size_t len = strlen(man) + strlen(c->text) + 256;
    k->header = malloc(len);
    snprintf(k->header, len, "step %d\nseed %llu\nopt %d\nnet %d\nmcc %s\n%scfg\n%s", step, (unsigned long long)c->seed, c->opt, NET_VERSION, ckpt_mcc(), man, c->text);
    free(man);
    net_save(n, k);
    char p[1100];
    snprintf(p, sizeof p, "%s/ckpt.bin", out);
    const int r = ckpt_write(k, p);
    ckpt_free(k);
    return r;
}

/* windows of side n (WIN in a real run); resume: a checkpoint of this run to continue from */
int train_run(const cfg *c, const int n[3], const char *out, const char *resume, int gpu)
{
    mkdir(out, 0777);
    const double t00 = now();
    data *d = data_open(c, n);
    if (!d) return 1;
    const double topen = now() - t00;
    net *m = net_open_k(gpu, c->seed, c->rows);
    if (!m) { data_close(d); return 1; }
    net_opt(m, c->opt);
    int step = 0;
    if (resume) {
        ckpt *k = ckpt_read(resume);
        if (!k) { fprintf(stderr, "train: cannot read checkpoint %s\n", resume); return 1; }
        net_load(m, k);
        step = atoi(ckpt_key(k, "step"));
        ckpt_free(k);
    }
    char p[1100];
    snprintf(p, sizeof p, "%s/log.tsv", out);
    FILE *log = fopen(p, step ? "a" : "w");
    snprintf(p, sizeof p, "%s/eval.tsv", out);
    FILE *ev = fopen(p, step ? "a" : "w");
    if (!log || !ev) { fprintf(stderr, "train: cannot write in %s\n", out); return 1; }
    if (!step) {
        fprintf(log, "# step\tloss\ts/step\tMvox/s\tloader_wait_%%\tnon-finite\n");
        fprintf(ev, "# step\tauc\tap\tink_vox\tpapyrus_vox\tvoid_mass_share\tvoid_mean_p_ink\tprecision_at_ink_fraction\tsoft_ce\n");
    }
    const int na = c->arenas;   /* windows per step: window s na + k is arena k of step s */
    loader *l = loader_open(d, (uint64_t)step * na, c->loaders, c->loaders + 1);   /* one window ahead per loader: host RAM (data_open's estimate) */
    double t0 = now(), w0 = 0, lsum = 0, vox = 0;
    int nl = 0, bad = 0, ns = 0;
    for (int s = step; s < c->steps; s++) {
        if (na > 1) net_accum(m, 0);
        for (int k = 0; k < na; k++) {
            win w = {};
            loader_next(l, &w);
            if (s == step && !k) fprintf(stderr, "train: data open %.1f s, first window %.1f s after the start\n", topen, now() - t00);
            /* the rounding draws of an arena: its own stream of the step (arena 0: the step's, as with one window) */
            const double loss = net_grad(m, w.ct, w.set, w.wt, w.n, (uint64_t)s | (uint64_t)k << 40);
            if (fp_isfinite(loss)) lsum += loss, nl++;
            else bad++;
            vox += (double)w.n[0] * w.n[1] * w.n[2];
            win_free(&w);
            if (na > 1) net_accum(m, 1);
        }
        if (na > 1) net_accum(m, 2);
        net_apply(m);
        const int done = s + 1;
        ns++;
        if (done % c->log_every == 0 || done == c->steps) {
            const double t = now(), wt = loader_wait(l);
            fprintf(log, "%d\t%.6f\t%.3f\t%.4f\t%.2f\t%d\n", done, nl ? lsum / nl : NAN, (t - t0) / ns, vox / (t - t0) * 1e-6, 100 * (wt - w0) / (t - t0), bad);
            fflush(log);
            t0 = t, w0 = wt, lsum = 0, nl = 0, vox = 0, bad = 0, ns = 0;
        }
        if (done % c->eval_every == 0 && data_neval(d)) {
            const evalres r = eval_run(m, d, 0);
            fprintf(ev, "%d\t%.4f\t%.4f\t%.0f\t%.0f\t%.5f\t%.5f\t%.4f\t%.4f\n", done, r.auc, r.ap, r.npos, r.nneg, r.void_mass, r.void_mean, r.pfrac, r.ce);
            fflush(ev);
            t0 = now(), w0 = loader_wait(l);
        }
        if ((done % c->ckpt_every == 0 || done == c->steps) && save(m, d, c, done, out)) { fprintf(stderr, "train: cannot write the checkpoint\n"); return 1; }
    }
    loader_close(l);
    fclose(log);
    fclose(ev);
    net_close(m);
    data_close(d);
    return 0;
}

/* TRAINING_DATA.md from a checkpoint header */
static int manifest(const char *path)
{
    ckpt *k = ckpt_read(path);
    if (!k) { fprintf(stderr, "train: cannot read checkpoint %s\n", path); return 1; }
    printf("# Training data\n\nFrom checkpoint %s: step %d, seed %.20s, built with mcc %.7s.\n\n", path, atoi(ckpt_key(k, "step")), ckpt_key(k, "seed"),
           ckpt_key(k, "mcc"));
    printf("| sample | object | source volume | voxel size (um) | box z y x (level-0 voxels) | area (mm2) | split | attribute CRC32 |\n|---|---|---|---|---|---|---|---|\n");
    for (int pass = 0; pass < 2; pass++) {
        if (pass) printf("\nTargets (NETSPEC 4) and the scan's levels for the augmentation, measured values stored in the checkpoint:\n\n| sample | T_void | R_void (voxels) | label band (voxels below the face) | air | papyrus | noise | blur (voxels) |\n|---|---|---|---|---|---|---|---|\n");
        for (const char *q = k->header; q && strncmp(q, "cfg\n", 4); q = strchr(q, '\n') ? strchr(q, '\n') + 1 : nullptr) {
            if (strncmp(q, pass ? "target\t" : "sample\t", 7)) continue;
            char f[8][512];
            const char *e = strchr(q, '\n'), *s = q + 7;
            int nf = 0;
            while (nf < 8 && s <= e) {
                const char *t = memchr(s, '\t', e - s);
                if (!t) t = e;
                snprintf(f[nf++], sizeof f[0], "%.*s", (int)(t - s), s);
                s = t + 1;
            }
            if (!pass && nf == 8) printf("| %s | %s | %s | %s | %s | %s | %s | %s |\n", f[0], f[3], f[4], f[5], f[6], f[7], f[2], f[1]);
            if (pass && nf == 8) printf("| %s | %s | %s | %s | %s | %s | %s | %s |\n", f[0], f[1] + 7, f[2] + 7, f[3] + 5, f[4] + 4, f[5] + 8, f[6] + 6, f[7] + 5);
        }
    }
    for (const char *q = k->header, *hd = "\nSoft targets (teacher probabilities carried onto the sample grid by ultra xfer, docs/DATA.md 7; the loader draws {ink} with the "
                                         "probability per window):\n\n| sample | teacher's probability volume |\n|---|---|\n";
         q && strncmp(q, "cfg\n", 4); q = strchr(q, '\n') ? strchr(q, '\n') + 1 : nullptr) {
        if (strncmp(q, "soft\t", 5)) continue;
        const char *e = strchr(q, '\n'), *t = memchr(q + 5, '\t', e - q - 5);
        if (!t) continue;
        printf("%s| %.*s | %.*s |\n", hd, (int)(t - q - 5), q + 5, (int)(e - t - 1), t + 1);
        hd = "";
    }
    const char *cw = ckpt_key(k, "class_weight");
    if (cw) printf("\nClass weights (void, papyrus, ink, other material; inverse frequency, the rarest 255): %.*s\n", (int)strcspn(cw, "\n"), cw);
    const char *au = ckpt_key(k, "augment");
    if (au) printf("\nIntensity augmentation ranges (min max, docs/NORM.md): %.*s\n", (int)strcspn(au, "\n"), au);
    ckpt_free(k);
    return 0;
}

/* the card's lock: a blocking flock, so a run queues behind the other users of the card as flock(1) does, instead of exiting. When
   an ancestor process has the lock file open, it is flock(1) holding it for us (flock(1) runs its command only once it holds the
   lock): then no second lock is taken, which would wait on our own parent for ever. Returns the descriptor (kept open: the lock
   lasts as long as the process), the ancestor's case 0, -1 on error */
static int ancestor_holds(const char *path)
{
    char want[4096], p[64], l[4096];
    if (!realpath(path, want)) return 0;
    pid_t pid = getppid();
    for (int up = 0; up < 16 && pid > 1; up++) {
        snprintf(p, sizeof p, "/proc/%d/fd", (int)pid);
        DIR *d = opendir(p);
        for (struct dirent *e; d && (e = readdir(d));) {
            char f[320];
            snprintf(f, sizeof f, "%s/%s", p, e->d_name);
            const ssize_t n = readlink(f, l, sizeof l - 1);
            if (n > 0 && (l[n] = 0, !strcmp(l, want))) { closedir(d); return (int)pid; }
        }
        if (d) closedir(d);
        snprintf(p, sizeof p, "/proc/%d/stat", (int)pid);   /* "pid (comm) state ppid ...": the comm may hold spaces and parentheses */
        FILE *f = fopen(p, "r");
        char b[512] = "";
        if (!f || !fgets(b, sizeof b, f)) { if (f) fclose(f); break; }
        fclose(f);
        const char *q = strrchr(b, ')');
        int pp = 0;
        if (!q || sscanf(q + 1, " %*c %d", &pp) != 1) break;
        pid = pp;
    }
    return 0;
}
static int train_lock(const char *path)
{
    const int lf = open(path, O_CREAT | O_RDWR | O_CLOEXEC, 0666);
    if (lf < 0) { fprintf(stderr, "train: cannot open %s\n", path); return -1; }
    if (!flock(lf, LOCK_EX | LOCK_NB)) return lf;
    const int a = ancestor_holds(path);
    if (a) {
        fprintf(stderr, "train: %s is held by process %d, an ancestor of this one (flock(1)): running under its lock\n", path, a);
        close(lf);
        return 0;
    }
    fprintf(stderr, "train: %s is held (another job on this device); waiting for it\n", path);
    const time_t t0 = time(nullptr);
    while (flock(lf, LOCK_EX))
        if (errno != EINTR) { fprintf(stderr, "train: flock %s failed\n", path); close(lf); return -1; }
    fprintf(stderr, "train: got %s after %.0f s\n", path, difftime(time(nullptr), t0));
    return lf;
}

static int cmd_train(int argc, char **argv)
{
    const char *cfgp = nullptr, *out = nullptr, *resume = nullptr, *man = nullptr;
    int gpu = -1, win = WIN;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) goto usage;
        const char *k = argv[i], *v = argv[i + 1];
        if (!strcmp(k, "--cfg")) cfgp = v;
        else if (!strcmp(k, "--out")) out = v;
        else if (!strcmp(k, "--resume")) resume = v;
        else if (!strcmp(k, "--gpu")) gpu = atoi(v);
        else if (!strcmp(k, "--win")) win = atoi(v);   /* tests on small cards only; a real run is WIN */
        else if (!strcmp(k, "--manifest")) man = v;
        else goto usage;
    }
    if (man) return manifest(man);
    if (!cfgp || !out || win < 64 || win % 32) goto usage;
    /* one GPU job per device on this machine (one more on the CPU): the card's lock, the one the desk's flock(1) users take */
    char lock[64];
    snprintf(lock, sizeof lock, "/tmp/ultra-train.%d.lock", gpu < 0 ? -1 : gpu);
    if (train_lock(lock) < 0) return 1;
    cfg *c = cfg_load(cfgp);
    if (!c) return 1;
    const int r = train_run(c, (int[3]){win, win, win}, out, resume, gpu);
    cfg_free(c);
    return r;
usage:
    fprintf(stderr, "usage: ultra train --cfg FILE --out RUNDIR [--resume CKPT] [--gpu G] [--win N (multiple of 32; default 512)]\n       ultra train --manifest CKPT\n");
    return 2;
}
ULTRA_CMD(train, cmd_train, "train: --cfg FILE --out RUNDIR [--resume CKPT] [--gpu G] | --manifest CKPT");

/* ---------------- test: end to end on the planted-face sample (skipped while net_open fails) ---------------- */
#include <ftw.h>
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)
static int rm_cb(const char *p, const struct stat *, int, struct FTW *) { return remove(p); }
static void rmrf(const char *p) { nftw(p, rm_cb, 16, FTW_DEPTH | FTW_PHYS); }

static char syn[64], r1[64], r2[64];   /* per process: test runs of other builds share /tmp */
static void test_train_clean(void) { rmrf(syn), rmrf(r1), rmrf(r2); }

static int test_train(void)
{
    atexit(test_train_clean);   /* a failed check returns early; the run directories are 0.8 GB each */
    snprintf(syn, sizeof syn, "/tmp/ultra_test_train.%d.zarr", (int)getpid());
    snprintf(r1, sizeof r1, "/tmp/ultra_test_run.%d", (int)getpid());
    snprintf(r2, sizeof r2, "/tmp/ultra_test_run2.%d", (int)getpid());
    rmrf(syn), rmrf(r1), rmrf(r2);
    CHECK(!data_synth(syn, "PHerc0343P/volumes/20250521134555-8.640um", 0));
    const int n[3] = {32, 32, 32};
    char t[512];
    snprintf(t, sizeof t, "sample %s train\nseed 3\nsteps 4\nlog_every 1\neval_every 2\nckpt_every 2\nloaders 2\n", syn);   /* few steps: the host optimiser on the whole net takes over a second a step */
    cfg *c = cfg_parse(t);
    CHECK(c && !train_run(c, n, r1, nullptr, -1));
    char p[256];
    snprintf(p, sizeof p, "%s/log.tsv", r1);
    FILE *f = fopen(p, "r");
    CHECK(f);
    char l[256];
    double first = -1, last = -1;
    int rows = 0;
    while (fgets(l, sizeof l, f)) {
        int st;
        double loss;
        if (sscanf(l, "%d %lf", &st, &loss) != 2) continue;
        first = first < 0 ? loss : first, last = loss, rows++;
    }
    fclose(f);
    printf("  loss %.4f -> %.4f over %d log rows\n", first, last, rows);
    CHECK(rows == 4 && fp_isfinite(first) && fp_isfinite(last));   /* that training lowers the loss is refoverfit's and goverfit's test: 4 steps on different windows do not show it */
    /* 2 steps, then resumed to 4, give the same checkpoint as 4 straight */
    snprintf(t, sizeof t, "sample %s train\nseed 3\nsteps 2\nlog_every 1\neval_every 2\nckpt_every 2\nloaders 2\n", syn);
    cfg *c2 = cfg_parse(t);
    snprintf(p, sizeof p, "%s/ckpt.bin", r2);
    CHECK(!train_run(c2, n, r2, nullptr, -1) && !train_run(c, n, r2, p, -1));
    char p1[256];
    snprintf(p1, sizeof p1, "%s/ckpt.bin", r1);
    ckpt *a = ckpt_read(p1), *b = ckpt_read(p);
    CHECK(a && b && a->nt == b->nt && a->nt > 0 && atoi(ckpt_key(a, "step")) == 4 && atoi(ckpt_key(b, "step")) == 4);
    for (int i = 0; i < a->nt; i++) CHECK(!strcmp(a->t[i].name, b->t[i].name) && a->t[i].n == b->t[i].n && !memcmp(a->t[i].d, b->t[i].d, a->t[i].n * 4));
    ckpt_free(a), ckpt_free(b), cfg_free(c), cfg_free(c2);
    /* the cfg's optimiser kind reaches the net: AdamW's state (2 floats per parameter) in the checkpoint, and a resume with it */
    rmrf(r2);
    snprintf(t, sizeof t, "sample %s train\nseed 3\nsteps 2\nlog_every 1\neval_every 100\nckpt_every 1\nloaders 1\nopt 0\n", syn);
    c = cfg_parse(t);
    CHECK(c && !train_run(c, n, r2, nullptr, -1));
    cfg_free(c);
    snprintf(t, sizeof t, "sample %s train\nseed 3\nsteps 3\nlog_every 1\neval_every 100\nckpt_every 1\nloaders 1\nopt 0\n", syn);
    c = cfg_parse(t);
    CHECK(c && !train_run(c, n, r2, p, -1));
    a = ckpt_read(p);
    net *k0 = net_open(-1, 3), *k2 = net_open(-1, 3);
    net_opt(k0, 0);
    ckpt *s0 = ckpt_new(), *s2 = ckpt_new();
    net_save(k0, s0), net_save(k2, s2);
    const size_t n0 = ckpt_get(s0, "opt")->n, n2 = ckpt_get(s2, "opt")->n, np = ckpt_get(s0, "p")->n;
    printf("  opt 0: checkpoint optimiser state %zu floats (AdamW %zu, adaptive Muon %zu, %zu parameters)\n", ckpt_get(a, "opt")->n, n0, n2, np);
    CHECK(a && atoi(ckpt_key(a, "step")) == 3 && atoi(ckpt_key(a, "opt")) == 0 && ckpt_get(a, "opt")->n == n0 && n0 != n2);
    ckpt_free(a), ckpt_free(s0), ckpt_free(s2), net_close(k0), net_close(k2), cfg_free(c);
    /* two windows per step (cfg arenas): 2 steps read windows 0..3, one log row and one checkpoint per step */
    rmrf(r2);
    snprintf(t, sizeof t, "sample %s train\nseed 3\nsteps 2\narenas 2\nlog_every 1\neval_every 100\nckpt_every 2\nloaders 2\n", syn);
    c = cfg_parse(t);
    CHECK(c && c->arenas == 2 && !train_run(c, n, r2, nullptr, -1));
    snprintf(p1, sizeof p1, "%s/log.tsv", r2);
    f = fopen(p1, "r");
    CHECK(f);
    rows = 0;
    while (fgets(l, sizeof l, f)) {
        int st;
        double loss;
        if (sscanf(l, "%d %lf", &st, &loss) == 2) rows += fp_isfinite(loss);
    }
    fclose(f);
    a = ckpt_read(p);
    printf("  arenas 2: %d finite log rows, checkpoint at step %d\n", rows, a ? atoi(ckpt_key(a, "step")) : -1);
    CHECK(rows == 2 && a && atoi(ckpt_key(a, "step")) == 2);
    ckpt_free(a), cfg_free(c);
    rmrf(syn), rmrf(r1), rmrf(r2);
    return 0;
}
ULTRA_TEST(train);

/* trainlock: train_lock waits for a holder (a child with the lock for 1.5 s) instead of failing, and under a holding ancestor runs at once */
#include <sys/wait.h>
static int test_trainlock(void)
{
    char p[128];
    snprintf(p, sizeof p, "/tmp/ultra_test_trainlock.%d", (int)getpid());
    int go[2];
    if (pipe(go)) return 1;
    const pid_t ch = fork();
    if (!ch) {   /* the other job: holds the lock 1.5 s */
        const int f = open(p, O_CREAT | O_RDWR, 0666);
        flock(f, LOCK_EX);
        if (write(go[1], "x", 1) != 1) _exit(1);
        usleep(1500000);
        _exit(0);
    }
    char x;
    if (read(go[0], &x, 1) != 1) return 1;
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    const int lf = train_lock(p);
    clock_gettime(CLOCK_MONOTONIC, &b);
    const double w = (double)(b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) * 1e-9;
    waitpid(ch, nullptr, 0);
    printf("  waited %.2f s for a holder of 1.5 s, then held it (fd %d)\n", w, lf);
    int bad = lf <= 0 || w < 1.0 || w > 10;
    /* under an ancestor that holds it: a child process (whose parent, this test, has the file open and locked) returns at once */
    const pid_t c2 = fork();
    if (!c2) {
        struct timespec u, v;
        clock_gettime(CLOCK_MONOTONIC, &u);
        const int r = train_lock(p);
        clock_gettime(CLOCK_MONOTONIC, &v);
        _exit(r == 0 && (double)(v.tv_sec - u.tv_sec) < 1 ? 0 : 1);
    }
    int st = 0;
    waitpid(c2, &st, 0);
    printf("  a child under its lock-holding parent: %s\n", WIFEXITED(st) && !WEXITSTATUS(st) ? "runs at once" : "WAITED OR FAILED");
    bad |= !WIFEXITED(st) || WEXITSTATUS(st);
    close(lf);
    close(go[0]), close(go[1]);
    remove(p);
    return bad;
}
ULTRA_TEST(trainlock);

/* a volume pair end to end on the CPU: trained outside a z range, evaluated inside it against the teacher (the two extra columns of
   eval.tsv), the checkpoint's manifest names the split and the teacher */
static char psyn[64], pr1[64];
static int prm_cb(const char *p, const struct stat *, int, struct FTW *) { return unlink(p) && rmdir(p); }
static void test_trainpair_clean(void)
{
    char f[80];
    nftw(psyn, prm_cb, 16, FTW_DEPTH | FTW_PHYS), nftw(pr1, prm_cb, 16, FTW_DEPTH | FTW_PHYS);
    snprintf(f, sizeof f, "/tmp/ultra_test_tpair.%d.sampler", (int)getpid()), unlink(f);
    snprintf(f, sizeof f, "/tmp/ultra_test_tpair.%d.test.sampler", (int)getpid()), unlink(f);
}
static int test_trainpair(void)
{
    atexit(test_trainpair_clean);
    snprintf(psyn, sizeof psyn, "/tmp/ultra_test_tpair.%d.zarr", (int)getpid());
    snprintf(pr1, sizeof pr1, "/tmp/ultra_test_tpair_run.%d", (int)getpid());
    test_trainpair_clean();
    CHECK(!data_synth_pair(psyn, "PHercParis4/volumes/20260411134726-2.400um", 0, 1));
    char t[512], p[256], l[512];
    snprintf(t, sizeof t, "sample %s train 32 64\nsample %s test 32 64\nseed 3\nsteps 2\nlog_every 1\neval_every 2\neval_tiles 4\nckpt_every 2\nloaders 1\n", psyn, psyn);
    cfg *c = cfg_parse(t);
    CHECK(c && !train_run(c, (int[3]){32, 32, 32}, pr1, nullptr, -1));
    cfg_free(c);
    snprintf(p, sizeof p, "%s/eval.tsv", pr1);
    FILE *f = fopen(p, "r");
    CHECK(f);
    int rows = 0;
    double auc = -1, pf = -1, ce = -1, ni = 0, np = 0;
    while (fgets(l, sizeof l, f)) {
        int st;
        double ap, vm, vp;
        if (sscanf(l, "%d %lf %lf %lf %lf %lf %lf %lf %lf", &st, &auc, &ap, &ni, &np, &vm, &vp, &pf, &ce) == 9) rows++;
    }
    fclose(f);
    printf("  trainpair: held-out z 32:64 after 2 steps: AUC %.4f, precision at the teacher's ink fraction %.4f, soft cross-entropy %.4f over %.0f ink and %.0f papyrus voxels\n",
           auc, pf, ce, ni, np);
    CHECK(rows == 1 && fp_isfinite(auc) && fp_isfinite(pf) && fp_isfinite(ce) && auc >= 0 && auc <= 1 && pf >= 0 && pf <= 1 && ce > 0 && ni > 0 && np > ni);
    snprintf(p, sizeof p, "%s/ckpt.bin", pr1);
    ckpt *k = ckpt_read(p);
    CHECK(k && strstr(k->header, "\ttrain, all but z 32:64\t") && strstr(k->header, "\nsoft\t") && strstr(k->header, "teacher/ink3d.zarr/2"));
    ckpt_free(k);
    test_trainpair_clean();
    return 0;
}
ULTRA_TEST(trainpair);

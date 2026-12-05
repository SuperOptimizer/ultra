/* The run's metrics stream (mon.h). */
#include "mon.h"
#include "ckpt.h"
#include "fp.h"
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/utsname.h>

#ifndef ULTRA_GIT
#define ULTRA_GIT "unknown"   /* the Makefile passes `git describe --always --dirty` of the tree it built */
#endif
const char *mon_git(void) { return ULTRA_GIT; }

enum { MAXDEF = 1024 };
static const char *const kinds[] = {"step", "mon", "intro", "eval", "q", "probe", "src", "act"};
enum { NK = sizeof kinds / sizeof *kinds };

typedef struct { int kind; char *key, *unit, *what, *na, *first; } def;   /* first: why the first record of its kind after a start has no value */
struct mon {
    FILE *f;
    char *dir;
    double t0;
    int step0, intro_every, ended, schema;
    int nd;
    def d[MAXDEF];
    double *val;          /* [MAXDEF] pending value per def */
    unsigned char *has;   /* [MAXDEF] */
    int wrote[NK];        /* records of a kind written since this start */
    char *arr[NK];        /* pending array fields of a kind (JSON text) */
    size_t arrn[NK];
};

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int kindof(const char *k) { for (int i = 0; i < NK; i++) if (!strcmp(kinds[i], k)) return i; return -1; }

/* a JSON string: quotes, backslashes and control bytes escaped */
static void jstr(FILE *f, const char *s)
{
    fputc('"', f);
    for (const unsigned char *p = (const unsigned char *)(s ? s : ""); *p; p++) {
        if (*p == '"' || *p == '\\') fputc('\\', f), fputc(*p, f);
        else if (*p == '\n') fputs("\\n", f);
        else if (*p == '\t') fputs("\\t", f);
        else if (*p < 32) fprintf(f, "\\u%04x", *p);
        else fputc(*p, f);
    }
    fputc('"', f);
}
/* a number; non-finite as a string ("nan", "inf", "-inf"): JSON has no such numbers and null would read as "not measured" */
static void jnum(FILE *f, double v)
{
    if (fp_isnan(v)) fputs("\"nan\"", f);
    else if (!fp_isfinite(v)) fputs(v > 0 ? "\"inf\"" : "\"-inf\"", f);
    else if (v == (double)(long long)v && v > -1e15 && v < 1e15) fprintf(f, "%lld", (long long)v);
    else fprintf(f, "%.7g", v);
}
static void sjnum(char **b, size_t *n, double v)
{
    char t[40];
    if (fp_isnan(v)) snprintf(t, sizeof t, "\"nan\"");
    else if (!fp_isfinite(v)) snprintf(t, sizeof t, v > 0 ? "\"inf\"" : "\"-inf\"");
    else if (v == (double)(long long)v && v > -1e15 && v < 1e15) snprintf(t, sizeof t, "%lld", (long long)v);
    else snprintf(t, sizeof t, "%.6g", v);
    const size_t l = strlen(t);
    *b = realloc(*b, *n + l + 2);
    memcpy(*b + *n, t, l + 1);
    *n += l;
}
static void sapp(char **b, size_t *n, const char *s)
{
    const size_t l = strlen(s);
    *b = realloc(*b, *n + l + 1);
    memcpy(*b + *n, s, l + 1);
    *n += l;
}

/* one line of a file into buf (trailing newline removed); "" when unreadable */
static void line1(const char *path, char *buf, size_t n)
{
    buf[0] = 0;
    FILE *f = fopen(path, "r");
    if (!f) return;
    if (!fgets(buf, (int)n, f)) buf[0] = 0;
    fclose(f);
    buf[strcspn(buf, "\n")] = 0;
}

/* the manifest object (no braces' newline): what ran, from what, where */
static void manifest(FILE *f, const mon *m, const cfg *c, const char *resume, int gpu, int argc, char **argv)
{
    char host[256] = "", exe[1024] = "", cwd[1024] = "", ts[64];
    gethostname(host, sizeof host - 1);
    const ssize_t ne = readlink("/proc/self/exe", exe, sizeof exe - 1);
    exe[ne > 0 ? ne : 0] = 0;
    if (!getcwd(cwd, sizeof cwd)) cwd[0] = 0;
    const time_t tt = time(nullptr);
    struct tm tm;
    gmtime_r(&tt, &tm);
    strftime(ts, sizeof ts, "%Y-%m-%dT%H:%M:%SZ", &tm);
    struct utsname u;
    uname(&u);
    fprintf(f, "\"started\":");
    jstr(f, ts);
    fprintf(f, ",\"unix\":%lld,\"pid\":%d,\"host\":", (long long)tt, (int)getpid());
    jstr(f, host);
    fprintf(f, ",\"kernel\":");
    jstr(f, u.release);
    fprintf(f, ",\"exe\":");
    jstr(f, exe);
    fprintf(f, ",\"cwd\":");
    jstr(f, cwd);
    fprintf(f, ",\"argv\":[");
    for (int i = 0; i < argc; i++) { if (i) fputc(',', f); jstr(f, argv[i]); }
    fprintf(f, "],\"ultra_git\":");
    jstr(f, ULTRA_GIT);
    fprintf(f, ",\"mcc\":");
    jstr(f, ckpt_mcc());
    fprintf(f, ",\"gpu\":%d,\"step0\":%d,\"resume\":", gpu, m->step0);
    jstr(f, resume ? resume : "");
    fprintf(f, ",\"intro_every\":%d,\"reserved\":\"%s\"", m->intro_every, c->reserved ? "allow" : "refuse");
    /* the configuration: verbatim (the checkpoint's copy) and the data sources it names */
    fprintf(f, ",\"cfg\":");
    jstr(f, c->text);
    fprintf(f, ",\"samples\":[");
    for (int i = 0; i < c->nsamples; i++) {
        if (i) fputc(',', f);
        fprintf(f, "{\"path\":");
        jstr(f, c->samples[i].path);
        fprintf(f, ",\"split\":\"%s\"}", c->samples[i].test ? "test" : "train");
    }
    fprintf(f, "]");
    char drv[256];
    line1("/proc/driver/nvidia/version", drv, sizeof drv);
    fprintf(f, ",\"nvidia_driver\":");
    jstr(f, drv);
}

mon *mon_open(const char *dir, const cfg *c, int step0, const char *resume, int gpu, int argc, char **argv)
{
    mon *m = calloc(1, sizeof *m);
    m->dir = strdup(dir);
    m->t0 = now();
    m->step0 = step0;
    m->intro_every = c->intro_every;
    m->val = calloc(MAXDEF, sizeof *m->val);
    m->has = calloc(MAXDEF, 1);
    const size_t pl = strlen(dir) + 32;
    char *p = malloc(pl);
    snprintf(p, pl, "%s/metrics.jsonl", dir);
    m->f = fopen(p, step0 ? "a" : "w");
    if (!m->f) { fprintf(stderr, "mon: cannot write %s\n", p); free(p); free(m->val); free(m->has); free(m->dir); free(m); return nullptr; }
    fprintf(m->f, "{\"kind\":\"start\",\"step\":%d,\"t\":0,", step0);
    manifest(m->f, m, c, resume, gpu, argc, argv);
    fprintf(m->f, "}\n");
    fflush(m->f);
    snprintf(p, pl, "%s/run.json", dir);
    FILE *r = fopen(p, "w");
    if (r) {
        fputc('{', r);
        manifest(r, m, c, resume, gpu, argc, argv);
        fprintf(r, ",\"saw_reserved\":0,\"stream\":\"metrics.jsonl\"}\n");   /* one digit, rewritten in place by mon_reserved */
        fclose(r);
    }
    free(p);
    return m;
}

int mon_reserved(mon *m, int saw)
{
    if (!m) return -1;
    char p[1100], b[1 << 16];
    snprintf(p, sizeof p, "%s/run.json", m->dir);
    FILE *f = fopen(p, "r+");
    if (!f) return -1;
    const size_t n = fread(b, 1, sizeof b - 1, f);
    b[n] = 0;
    const char *k = strstr(b, ",\"saw_reserved\":");
    int rc = -1;
    if (k) {
        const long at = (long)(k - b) + 16;
        const int was = b[at] == '1';
        rc = fseek(f, at, SEEK_SET) || fputc(saw ? '1' : '0', f) == EOF ? -1 : 0;
        if (!rc && saw && !was) mon_event(m, -1, "reserved", "saw_reserved 1: this run has trained on data from a reserved region");
    }
    return fclose(f) || rc ? -1 : 0;
}

void mon_end(mon *m, int step, int status, const char *why)
{
    if (!m || m->ended) return;
    m->ended = 1;
    mon_event(m, step, "end", "status %d: %s", status, why ? why : "");
}

void mon_close(mon *m)
{
    if (!m) return;
    if (!m->ended) mon_event(m, -1, "end", "status -1: the stream was closed without mon_end");
    fclose(m->f);
    for (int i = 0; i < m->nd; i++) free(m->d[i].key), free(m->d[i].unit), free(m->d[i].what), free(m->d[i].na), free(m->d[i].first);
    for (int k = 0; k < NK; k++) free(m->arr[k]);
    free(m->val), free(m->has), free(m->dir), free(m);
}

static int find(const mon *m, int k, const char *key)
{
    for (int i = 0; i < m->nd; i++) if (m->d[i].kind == k && !strcmp(m->d[i].key, key)) return i;
    return -1;
}
static int keyok(const char *k)
{
    if (!*k) return 0;
    for (const char *p = k; *p; p++) if (!((*p >= 'a' && *p <= 'z') || (*p >= '0' && *p <= '9') || *p == '_' || *p == '.' || *p == '-')) return 0;
    return 1;
}

void mon_def(mon *m, const char *kind, const char *key, const char *unit, const char *what, const char *na)
{
    if (!m) return;
    const int k = kindof(kind);
    if (k < 0 || !keyok(key) || m->schema || m->nd == MAXDEF || find(m, k, key) >= 0) {
        fprintf(stderr, "mon_def: %s %s refused (%s)\n", kind, key, k < 0 ? "unknown kind" : !keyok(key) ? "key not [a-z0-9_.-]" : m->schema ? "the schema is written" :
                m->nd == MAXDEF ? "too many metrics" : "declared twice");
        return;
    }
    m->d[m->nd++] = (def){k, strdup(key), strdup(unit ? unit : ""), strdup(what ? what : ""), na ? strdup(na) : nullptr, nullptr};
}
void mon_def_first(mon *m, const char *kind, const char *key, const char *unit, const char *what, const char *na, const char *first)
{
    mon_def(m, kind, key, unit, what, na);
    if (m && m->nd && !strcmp(m->d[m->nd - 1].key, key) && !m->d[m->nd - 1].first && first) m->d[m->nd - 1].first = strdup(first);
}
void mon_defn(mon *m, const char *kind, const char *prefix, const char *const *names, int n, const char *unit, const char *what, const char *na)
{
    for (int i = 0; i < n; i++) {
        char k[256];
        snprintf(k, sizeof k, "%s%s", prefix, names[i]);
        mon_def(m, kind, k, unit, what, na);
    }
}
int mon_na(const mon *m, const char *key)
{
    if (!m) return 1;
    for (int i = 0; i < m->nd; i++) if (!strcmp(m->d[i].key, key)) return m->d[i].na != nullptr;
    return 0;
}

void mon_schema(mon *m)
{
    if (!m || m->schema) return;
    m->schema = 1;
    fprintf(m->f, "{\"kind\":\"schema\",\"v\":1,\"step\":%d,\"t\":%.3f,\"metrics\":{", m->step0, now() - m->t0);
    for (int i = 0; i < m->nd; i++) {
        const def *d = &m->d[i];
        if (i) fputc(',', m->f);
        jstr(m->f, d->key);
        fprintf(m->f, ":{\"kind\":\"%s\",\"unit\":", kinds[d->kind]);
        jstr(m->f, d->unit);
        fprintf(m->f, ",\"what\":");
        jstr(m->f, d->what);
        if (d->na) { fprintf(m->f, ",\"na\":"); jstr(m->f, d->na); }
        if (d->first) { fprintf(m->f, ",\"first\":"); jstr(m->f, d->first); }
        fputc('}', m->f);
    }
    fprintf(m->f, "}}\n");
    fflush(m->f);
}

void mon_put(mon *m, const char *kind, const char *key, double v)
{
    if (!m) return;
    const int k = kindof(kind), i = k < 0 ? -1 : find(m, k, key);
    if (i < 0) { fprintf(stderr, "mon_put: %s %s is not declared\n", kind, key); return; }
    if (m->d[i].na) return;   /* declared empty in this run: a value here would contradict the schema */
    m->val[i] = v, m->has[i] = 1;
}

void mon_arr_begin(mon *m, const char *kind, const char *const *names, int n)
{
    const int k = kindof(kind);
    if (!m || k < 0) return;
    free(m->arr[k]);
    m->arr[k] = nullptr, m->arrn[k] = 0;
    sapp(&m->arr[k], &m->arrn[k], ",\"names\":[");
    for (int i = 0; i < n; i++) {
        if (i) sapp(&m->arr[k], &m->arrn[k], ",");
        sapp(&m->arr[k], &m->arrn[k], "\"");
        sapp(&m->arr[k], &m->arrn[k], names[i]);
        sapp(&m->arr[k], &m->arrn[k], "\"");
    }
    sapp(&m->arr[k], &m->arrn[k], "]");
}
void mon_arr(mon *m, const char *kind, const char *field, const double *v, int n)
{
    const int k = kindof(kind);
    if (!m || k < 0 || !m->arr[k]) return;
    sapp(&m->arr[k], &m->arrn[k], ",\"");
    sapp(&m->arr[k], &m->arrn[k], field);
    sapp(&m->arr[k], &m->arrn[k], "\":[");
    for (int i = 0; i < n; i++) {
        if (i) sapp(&m->arr[k], &m->arrn[k], ",");
        sjnum(&m->arr[k], &m->arrn[k], v[i]);
    }
    sapp(&m->arr[k], &m->arrn[k], "]");
}

void mon_row(mon *m, const char *kind, int step)
{
    const int k = kindof(kind);
    if (!m || k < 0) return;
    mon_schema(m);
    fprintf(m->f, "{\"kind\":\"%s\",\"step\":%d,\"t\":%.3f", kind, step, now() - m->t0);
    for (int i = 0; i < m->nd; i++) {
        if (m->d[i].kind != k || !m->has[i]) continue;
        fputc(',', m->f);
        jstr(m->f, m->d[i].key);
        fputc(':', m->f);
        jnum(m->f, m->val[i]);
        m->has[i] = 0;
    }
    if (m->arr[k]) fputs(m->arr[k], m->f), free(m->arr[k]), m->arr[k] = nullptr, m->arrn[k] = 0;
    fprintf(m->f, "}\n");
    fflush(m->f);
    m->wrote[k]++;
}

void mon_event(mon *m, int step, const char *ev, const char *fmt, ...)
{
    if (!m) return;
    char b[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    fprintf(m->f, "{\"kind\":\"event\",\"step\":%d,\"t\":%.3f,\"ev\":", step, now() - m->t0);
    jstr(m->f, ev);
    fprintf(m->f, ",\"msg\":");
    jstr(m->f, b);
    fprintf(m->f, "}\n");
    fflush(m->f);
}

int mon_intro_due(const mon *m, int step) { return m && m->intro_every > 0 && (step % m->intro_every == 0 || step == m->step0 + 1); }
double mon_time(const mon *m) { return m ? now() - m->t0 : 0; }
const char *mon_dir(const mon *m) { return m ? m->dir : ""; }

/* ---------------- the training run's catalog ---------------- */
const mon_metric mon_train[] = {
    /* every log_every steps: means over the steps since the last row */
    {"step", "loss.tgt", "nats", "class-set loss of the labelled windows (NETSPEC 4), mean over the interval's finite window losses", MN_TGT},
    {"step", "loss.dino", "nats", "DINO + w_koleo KoLeo of the self-distillation arenas, mean per step (ssl_head.h)", MN_DINO},
    {"step", "loss.ibot", "nats", "iBOT dense loss, mean per step", MN_IBOT},
    {"step", "loss.mgm", "nats", "masked grey-level cross-entropy (16 bins) at masked voxels, mean per step; log 16 = 2.77 is chance", MN_MGM},
    {"step", "time.step_s", "s", "wall time per optimiser step (loader waits, evals excluded from the interval)", MN_ALL},
    {"step", "thru.mvox_s", "Mvox/s", "training-arena voxels (forward + backward, labelled and self-distillation; teacher forwards not counted) per wall second", MN_ALL},
    {"step", "loader.wait_share", "1", "share of the interval's wall time the step waited for the labelled-window loader", MN_TGT},
    {"step", "loader.ssl_wait_share", "1", "share of the interval's wall time the step waited for the two-view loader", MN_SSL},
    {"step", "loader.bad_draws", "count", "two-view draws refused (reserved guard) or unreadable in the interval, each replaced by the next draw", MN_SSL},
    {"step", "ssl.places", "count", "source places drawn per step", MN_SSL},
    {"step", "ssl.arenas", "count", "self-distillation arenas run per step (student globals and locals)", MN_SSL},
    {"step", "count.mgm_vox", "count", "MGM: masked voxels with a target per step (the loss's active voxels)", MN_MGM},
    {"step", "count.ibot_rows", "count", "iBOT: scored dense token pairs per step", MN_IBOT},
    {"step", "count.dino_pairs", "count", "DINO: (student token, teacher slot) pairs per step", MN_DINO},
    {"step", "count.koleo_tok", "count", "KoLeo: global tokens per step", MN_DINO},
    {"step", "d3.spread_s", "1", "student d_3 features at the scored cells: spread across tokens (ssl.tsv), mean over the interval's arenas", MN_IBOT},
    {"step", "d3.rms_s", "1", "student d_3 features at the scored cells: RMS", MN_IBOT},
    {"step", "d3.spread_t", "1", "teacher d_3 features at the mapped cells: spread across tokens", MN_IBOT},
    {"step", "d3.rms_t", "1", "teacher d_3 features at the mapped cells: RMS", MN_IBOT},
    {"step", "nonfinite.tgt", "count", "labelled windows with a non-finite loss in the interval", MN_TGT},
    {"step", "skip.step", "count", "optimiser steps skipped in the interval (a labelled window's loss or the summed gradient non-finite): nothing moved", MN_ALL},
    {"step", "skip.heads", "count", "head optimiser steps skipped for a non-finite head gradient in the interval", MN_SD},
    {"step", "dev.mem_free_gb", "GB", "device memory free at the row (cudaMemGetInfo)", MN_GPU},
    {"step", "dev.mem_total_gb", "GB", "device memory in all", MN_GPU},
    {"step", "dev.ms.fwd", "ms", "GPU forward convs of the last arena of the last step without introspection", MN_GPU},
    {"step", "dev.ms.bwd", "ms", "GPU backward-data convs, same arena", MN_GPU},
    {"step", "dev.ms.wgrad", "ms", "GPU weight-gradient prep + matmul, same arena", MN_GPU},
    {"step", "dev.ms.other", "ms", "GPU elementwise, loss, packing and copies, same arena", MN_GPU},
    /* every SSL_MON_EVERY steps: the collapse monitors (docs/SSL.md 6; ssl_head.h ssl_mon) */
    {"mon", "mon.emb_std", "1", "per-dimension std of the queue's unit global embeddings x sqrt(emb): 1 isotropic, trip below 0.1", MN_DINO},
    {"mon", "mon.ent_g", "nats", "global prototype usage entropy since the last row", MN_DINO},
    {"mon", "mon.ent_g_max", "nats", "log min(K, samples): what ent_g can reach", MN_DINO},
    {"mon", "mon.ent_d", "nats", "dense prototype usage entropy since the last row", MN_IBOT},
    {"mon", "mon.ent_d_max", "nats", "log min(K, samples) for ent_d", MN_IBOT},
    {"mon", "mon.ent_g_t", "nats", "usage entropy of the global TARGETS (argmax of the centred logits) since the last row: what the trip reads", MN_DINO},
    {"mon", "mon.ent_d_t", "nats", "usage entropy of the dense targets (argmax of Q after Sinkhorn)", MN_IBOT},
    {"mon", "mon.tent_g", "nats", "mean per-row entropy of the global targets (softmax after centring); against log K_g: near it they teach nothing", MN_DINO},
    {"mon", "mon.tent_d", "nats", "mean per-row entropy of the dense targets (Q after Sinkhorn); against log K_d", MN_IBOT},
    {"mon", "mon.un_g", "count", "consecutive reads with uninformative global targets and a student loss near log K_g (ssl_head.h SSL_UN_*); 3 trips bit 16", MN_DINO},
    {"mon", "mon.un_d", "count", "the same for the dense head; 3 trips bit 32", MN_IBOT},
    {"mon", "mon.held_g", "steps", "steps since the last row in which the global head was held (optimiser step and teacher EMA skipped while trip bit 16 is set)", MN_DINO},
    {"mon", "mon.held_d", "steps", "the same for the dense head (trip bit 32)", MN_IBOT},
    {"mon", "mon.probe_g", "flag", "1 at the read that opens a release probe of the global head (the next interval is free; that read logs held_g 0)", MN_DINO},
    {"mon", "mon.probe_d", "flag", "the same for the dense head", MN_IBOT},
    {"mon", "mon.norel", "steps", "steps since the last row in which the heads' derived step (ssl_cfg rel) got no r from the trainer (ssl_rel): heads and their teacher did not step", MN_SD},
    {"mon", "mon.koleo_clip", "count", "KoLeo rows since the last row whose nearest neighbour sat closer than SSL_KOLEO_FLOOR (near-duplicate global embeddings)", MN_DINO},
    {"mon", "mon.koleo_n", "count", "KoLeo rows since the last row that had a neighbour (koleo_clip's and koleo_nn's denominator)", MN_DINO},
    {"mon", "mon.tok_empty", "count", "student global tokens since the last row pooled over no cell (a crop box whose level-5 cells are all skipped)", MN_DINO},
    {"mon", "mon.k_g", "count", "global prototypes K_g (ssl_mon k_g)", MN_DINO},
    {"mon", "mon.k_d", "count", "dense prototypes K_d (ssl_mon k_d)", MN_IBOT},
    {"mon", "mon.n_g", "count", "samples (teacher global tokens) behind ent_g", MN_DINO},
    {"mon", "mon.n_d", "count", "samples (teacher dense rows) behind ent_d", MN_IBOT},
    {"mon", "mon.ent_g_v", "nats^2", "variance of the surprisal -log p under the global usage: the entropy's delta-method SE is sqrt(v / n_g)", MN_DINO},
    {"mon", "mon.ent_d_v", "nats^2", "the same for the dense usage", MN_IBOT},
    {"mon", "mon.ent_g_tv", "nats^2", "variance of the surprisal under the global TARGETS' usage (ent_g_t): its SE is sqrt(v / n_g)", MN_DINO},
    {"mon", "mon.ent_d_tv", "nats^2", "the same for the dense targets' usage (ent_d_t)", MN_IBOT},
    {"mon", "mon.agree", "1", "teacher-student argmax agreement on masked dense tokens since the last row (rise, plateau below 1; near 1 early = fingerprints)", MN_IBOT},
    {"mon", "mon.teacher_cos", "1", "the teacher's global embeddings of a fixed set of crops: mean cosine to the previous row's (how stale a queued teacher row is after mon_every steps)", MN_DINO,
     "no previous read to compare against"},
    {"mon", "mon.koleo_nn", "1", "mean nearest-neighbour distance of the KoLeo tokens since the last row", MN_DINO},
    {"mon", "grad.raw.global", "1", "gradient RMS of DINO + KoLeo at the bottleneck tap, before the balancer", MN_DINO},
    {"mon", "grad.raw.dense", "1", "gradient RMS of iBOT at the d_3 tap, before the balancer", MN_IBOT},
    {"mon", "grad.raw.mgm", "1", "gradient RMS of MGM before the balancer: at the grey logits, or with mgm_d1 at the d_1 tap", MN_MGM},
    {"mon", "grad.scale.global", "1", "balancer scale of the global slot (raw x scale = the RMS that reached the backbone; 0: no gradient yet)", MN_DINO},
    {"mon", "grad.scale.dense", "1", "balancer scale of the dense slot", MN_IBOT},
    {"mon", "grad.scale.mgm", "1", "balancer scale of the MGM slot", MN_MGM},
    {"mon", "grad.after.global", "1", "combined RMS of the global slot after the balancer over all its calls and all steps since the last row (bal_step, a7): about 1 by design", MN_DINO},
    {"mon", "grad.after.dense", "1", "the same for the dense slot", MN_IBOT},
    {"mon", "grad.after.mgm", "1", "the same for the MGM slot (before the per-arena share weights)", MN_MGM},
    {"mon", "mon.loss.dino", "nats", "DINO + KoLeo as the heads saw it, mean over the steps since the last row (ssl_mon.tsv dino_koleo)", MN_DINO},
    {"mon", "mon.loss.koleo", "1", "the last step's KoLeo", MN_DINO},
    {"mon", "mon.loss.ibot", "nats", "iBOT, mean over the steps since the last row that had iBOT rows", MN_IBOT},
    {"mon", "mon.loss.mgm", "nats", "MGM as the heads saw it, mean over the steps since the last row (must agree with loss.mgm)", MN_MGM},
    {"mon", "mon.r_backbone", "1", "the backbone's relative update r passed to the heads (ssl_rel), mean over the steps since the last row", MN_SD},
    {"step", "opt.eta", "1", "the backbone optimiser's step controller (gopt_ctl eta: adaptive Muon's DoG step)", MN_GPU},
    {"step", "opt.kappa", "1", "the backbone optimiser's kappa (gopt_ctl)", MN_GPU},
    {"step", "opt.cool", "1", "the backbone optimiser's cooling factor (gopt_ctl)", MN_GPU},
    {"mon", "mon.cen_mean", "1", "DINO's centre of the global teacher logits: its mean over the prototypes", MN_SD},
    {"mon", "mon.cen_std", "1", "the centre's spread over the prototypes (a prototype the teacher favours stands out here)", MN_SD},
    {"mon", "mon.cen_drift", "1", "the centre's RMS move since the last row", MN_SD},
    {"mon", "mon.trip", "bits", "collapse trips acted on: 1 emb_std, 2 ent_g_t, 4 ent_d_t, 8 agreement (fingerprints), 16 / 32 global / dense targets teach nothing; entropy bits only when the share did not rise since the last read, never at the first", MN_SD},
    {"mon", "mon.trip_raw", "bits", "the same bits before that persistence rule", MN_SD},
    /* every eval_every steps */
    {"eval", "eval.auc", "1", "ink AUC on the test samples (EMA weights)", MN_TGT},
    {"eval", "eval.ap", "1", "ink average precision", MN_TGT},
    {"eval", "eval.ink_vox", "count", "ink voxels scored", MN_TGT},
    {"eval", "eval.papyrus_vox", "count", "papyrus voxels scored", MN_TGT},
    {"eval", "eval.void_mass", "1", "share of predicted ink mass in void", MN_TGT},
    {"eval", "eval.void_mean", "1", "mean ink probability in void", MN_TGT},
    {"eval", "eval.pfrac", "1", "precision at the teacher's ink fraction", MN_TGT},
    {"eval", "eval.ce", "nats", "soft cross-entropy against the teacher's probabilities", MN_TGT},
    {"eval", "eval.auc_tile", "1", "ink AUC over the pairs within one test tile (eval.auc pools the voxels of all tiles)", MN_TGT},
    /* every intro_every steps (intro.h): scalars; the per-conv arrays (intro_field) are fields of the same record */
    {"intro", "intro.w_norm", "1", "L2 norm of all conv weights (fp32 masters)", MN_GPU},
    {"intro", "intro.upd_ratio", "1", "|delta W| / |W| of the step over all conv weights", MN_GPU},
    {"intro", "intro.g_norm", "1", "L2 norm of the step's gradient over all conv weights", MN_GPU},
};
const int mon_ntrain = sizeof mon_train / sizeof *mon_train;

const char *mon_na_reason(int need, int w_sd, int w_mgm, int w_tgt, int gpu)
{
    switch (need) {
    case MN_TGT: return w_tgt ? nullptr : "no labelled windows when w_tgt = 0";
    case MN_SD: return w_sd ? nullptr : "no self-distillation when w_sd = 0";
    case MN_DINO: return w_sd & 1 ? nullptr : w_sd ? "DINO + KoLeo off (cfg sd_terms without bit 0)" : "no self-distillation when w_sd = 0";
    case MN_IBOT: return w_sd & 2 ? nullptr : w_sd ? "iBOT off (cfg sd_terms without bit 1)" : "no self-distillation when w_sd = 0";
    case MN_MGM: return w_mgm ? nullptr : "no masked grey-level loss when w_mgm = 0";
    case MN_SSL: return w_sd || w_mgm ? nullptr : "no two-view loader when w_sd = w_mgm = 0";
    case MN_GPU: return gpu >= 0 ? nullptr : "a CPU run has no device";
    default: return nullptr;
    }
}

void mon_def_train(mon *m, int w_sd, int w_mgm, int w_tgt, int gpu)
{
    for (int i = 0; i < mon_ntrain; i++) {
        const mon_metric *t = &mon_train[i];
        mon_def_first(m, t->kind, t->key, t->unit, t->what, mon_na_reason(t->need, w_sd, w_mgm, w_tgt, gpu), t->first);
    }
}

/* run.json's saw_reserved: 0 at the start with the switch's mode named, 1 after mon_reserved(m, 1) (rewritten in place: the file stays JSON of
   the same length), and the first 1 writes a "reserved" event into metrics.jsonl */
#include "ultra.h"
#include "json.h"
#include <sys/stat.h>
static char *slurp_all(const char *p)
{
    FILE *f = fopen(p, "r");
    if (!f) return nullptr;
    char *b = calloc(1, 1 << 20);
    const size_t n = fread(b, 1, (1 << 20) - 1, f);
    fclose(f);
    b[n] = 0;
    return b;
}
int test_mon_reserved(void)
{
    char d[96], p[160];
    snprintf(d, sizeof d, "/tmp/ultra_test_monres.%d", (int)getpid());
    mkdir(d, 0700);
    cfg *c = cfg_parse("reserved allow\n");
    char *argv[] = {(char *)"ultra", (char *)"test"};
    mon *m = c ? mon_open(d, c, 0, nullptr, -1, 2, argv) : nullptr;
    snprintf(p, sizeof p, "%s/run.json", d);
    char *a = slurp_all(p);
    json *j0 = a ? json_parse(a, strlen(a)) : nullptr;
    const int ok0 = j0 && !strcmp(json_str(json_get(j0, "reserved"), ""), "allow") && json_num(json_get(j0, "saw_reserved"), -1) == 0;
    const int r1 = mon_reserved(m, 1), r2 = mon_reserved(m, 1);
    char *b = slurp_all(p);
    json *j1 = b ? json_parse(b, strlen(b)) : nullptr;
    const int ok1 = !r1 && !r2 && j1 && json_num(json_get(j1, "saw_reserved"), -1) == 1 && a && strlen(a) == strlen(b);
    mon_close(m);
    snprintf(p, sizeof p, "%s/metrics.jsonl", d);
    char *s = slurp_all(p), *e = s ? strstr(s, "saw_reserved 1") : nullptr;
    const int ok2 = e && !strstr(e + 1, "saw_reserved 1");   /* one event for two calls */
    printf("mon_reserved: run.json at start reserved allow, saw 0: %d; after mon_reserved 1, saw 1, same length: %d; one event: %d\n", ok0, ok1, ok2);
    json_free(j0), json_free(j1), free(a), free(b), free(s), cfg_free(c);
    snprintf(p, sizeof p, "%s/run.json", d), remove(p);
    snprintf(p, sizeof p, "%s/metrics.jsonl", d), remove(p);
    rmdir(d);
    return !(ok0 && ok1 && ok2);
}
ULTRA_TEST(mon_reserved);

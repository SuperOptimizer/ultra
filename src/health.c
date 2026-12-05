/* `ultra health RUN_DIR [--json] [--follow SECONDS] [--rules]`: the rules of health.h over a run's metrics (mstream.h).
   Thresholds: where the spec fixes one it is quoted (docs/SSL.md 6: the collapse trips); where the run's own data can set it,
   it does (noise of a loss from the robust spread of its row-to-row differences; throughput against the run's own best;
   collapse lead time from the trend of the last rows); the rest are hand-set and each says why next to it. */
#include "health.h"
#include "intro.h"
#include "ultra.h"
#include "fp.h"
#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

const hrule health_rules[] = {
    {"run_state", "the run is alive and advancing, or ended with status 0. fail: an end event with a non-zero status, or the process gone "
                  "without an end event; warn: no record for longer than max(120 s, 20 x the median log interval)"},
    {"nonfinite", "no metric is NaN / inf, no labelled window loss is non-finite, no optimiser or head step was skipped. fail at the first such value"},
    {"gaps", "every metric the schema declares for a record kind (not n/a in this run) is in every record of that kind. warn: a logging "
             "gap (the code path that fills it did not run or was not wired)"},
    {"dead_metric", "a loss, gradient RMS, count or collapse monitor that is ON reads the same value in every row (3 or more rows), or "
                    "throughput reads 0 while steps advance. fail: the metric is not being filled (the 'MGM reads 0' case)"},
    {"consistency", "two reports of one loss agree: loss.X (mean over the log interval) against mon.loss.X (the monitor's last step) for "
                    "dino, ibot, mgm. warn when their medians differ by more than half the larger one"},
    {"loss_trend", "each ON loss falls: fail when the recent level (median of the last 5 rows) is above the start level by more than 3 "
                   "standard errors (noise from the MAD of row-to-row differences); warn when it has risen 4 SE above its best rolling "
                   "level, when it has not fallen by 3 SE after 200 steps, or MGM is not below chance (log 16 nats) after 200 steps. A "
                   "flat stretch after a fall is reported, not warned"},
    {"collapse", "w_sd: the trips of docs/SSL.md 6 (emb_std < 0.1, agreement > 0.95, any trip bit or trip event): fail; warn when the "
                 "last 5 monitor rows' linear trend reaches a trip within 10 rows, or emb_std < 0.2 (twice the trip margin: hand-set lead), "
                 "or KoLeo NN distance below a quarter of its first value"},
    {"usage_entropy", "w_sd: prototype usage entropy H (global, dense) against SSL.md 6's trip at half its maximum log min(K, N), judged "
                      "only where the N samples support it: |H - thr| >= 3 SE, SE = sqrt(Var(-log p)/N) (delta method) + (e^H - 1)/2N "
                      "(the plug-in bias, Miller 1955) when the monitor logs the surprisal variance (mon.ent_g_v / ent_d_v), else the distribution-free bound log N / sqrt N (Antos and "
                      "Kontoyiannis 2001). Below by 3 SE: fail; within 3 SE: n/a with the samples it would need; above: ok"},
    {"targets_teach", "w_sd: the teacher's targets carry information: per head, the share of the targets' mean entropy in log K (tent / "
                      "log K) and of the student loss in log K (DINO for global, iBOT for dense). A read is uninformative when targets > 1 - "
                      "SSL_UN_T and loss > 1 - SSL_UN_L (ssl_head.h, the trainer's own constants: a collapsed teacher reads at least "
                      "0.997 / 1.000, a learnable real-size case 0.876). fail: 3 consecutive such reads (SSL_UN_READS; the trainer's un_g / un_d "
                      "counters or trip bits 16 / 32 when logged); warn: 1 or 2"},
    {"head_hold", "w_sd: a head held by the guard (mon.held_g / held_d > 0: its optimiser step and teacher EMA skipped while its targets "
                  "teach nothing) must move toward release, i.e. the targets' share of log K must fall toward 1 - SSL_UN_T. warn while a "
                  "head is held; fail after SSL_UN_READS held reads when the least-squares slope of that share over the held reads is not "
                  "negative, or reaching the release threshold at that slope would take longer than the reads left in the run (a stuck "
                  "hold: it can deadlock at a run's start). Measured in sslhold: a recovering hold falls 0.9994 -> 0.9558 in 8 reads, a "
                  "stuck one stays at 1.0000. The guard's release probe (mon.probe_* = 1 opens it; the probe read logs held 0) followed by "
                  "held reads again is the same hold, as is a probe that is the stream's last read"},
    {"heads_step", "w_sd: the heads step every step. mon.norel counts the steps of a read in which the heads' derived step (r x RMS(W), "
                   "docs/SSL.md 'Heads' step: derived from the backbone') got no r from the trainer, so heads and teacher did not move. warn "
                   "on any norel > 0; fail when norel equals the read's whole interval for SSL_UN_READS reads in a row (the heads never train; "
                   "the guard's own persistence count, so one stalled read is not taken for a frozen head)"},
    {"tokens", "w_sd: the global tokens are well formed. warn on any mon.tok_empty > 0 (a token pooled over no cell: the loader should "
               "never cut such a crop); warn when mon.koleo_clip > 0 (KoLeo rows with a neighbour closer than SSL_KOLEO_FLOOR: tokens "
               "merging) for SSL_UN_READS reads in a row. The baseline is 0 clipped rows in sslrun's healthy and collapsed runs (0 of 4,792), "
               "so any clipping is outside everything observed; koleo_clip / koleo_n (or the rows derived from count.koleo_tok) is reported"},
    {"balancer", "each ON loss's raw gradient RMS is non-zero (fail when it is 0); the balancer's scale is reported beside it. "
                 "The combined RMS after the balancer over the read window (grad.after.*, a7) warns when it leaves its band for "
                 "SSL_UN_READS reads in a row; band = median +- 4 MAD measured on glob160b (global 1.026, MGM 0.977; MAD 0.115, 0.108; "
                 "single reads outside occur), skipping the first read after a start and a pre-a7 resume's transient"},
    {"loader", "warn when the step waits for data more than 20% of wall time (median of the last 5 rows), fail above 60% (most of the "
               "device idle: hand-set policy); warn when more than 10% of two-view draws are refused or unreadable"},
    {"throughput", "step time: the median of the last 5 rows against the run's best 5-row median. warn above 1.5x, fail above 3x "
                   "(hand-set: 1.5x is outside the desk's measured step-time spread of 5-row medians, about 1.3x)"},
    {"memory", "device memory free: warn below 0.5 GB (ssl_train's own slack for the CUDA context's growth), fail below 0.25 GB; "
               "warn when free memory falls steadily (a leak) and its trend reaches 0.5 GB before the run's last step"},
    {"fp4_levels", "introspection (intro_every): per conv, fail on a non-finite block, on a conv whose stored activations or gradients are "
                   "all zero where the window has data, or a frozen conv (zero update with a gradient); warn when a conv's share of "
                   "zero fp4 codes rose by more than 0.3 over the run's first record to above 0.8, its update/weight ratio exceeds "
                   "0.1 a step, or gradient RMS across convs spans more than 10^6"},
    {"eval", "w_tgt: eval rows exist once a step past eval_every is reached; warn when AUC fell by more than 0.05 from its best"},
    {"probe_trend", "ssl-d's ink probe, judged on its paired changes (q.ink_dprev / _se for the all arm, q.ink_d0_dprev / _se for d_0: "
                    "each record against the previous one on the same boxes, delete-one-box jackknife). The changes are summed from the "
                    "run's first record, with variance the sum of their SE^2 (successive changes share one record each, so this is an "
                    "approximation); warn when the sum has fallen from its best by more than 3 SE of the changes since the best. Unpaired "
                    "record-to-record moves (ink_auc against its own SE) are not judged: on fixed boxes they mix fit noise into the trend"},
    {"shortcuts", "ssl-d's probes when present. Scroll ID: a rise over the run's first record by more than 3 SE warns, 5 SE fails. Edge "
                  "probe (position leak): against the untrained net's value at the same scoring margin, logged by the watch (q.edge_ctrl, "
                  "q.edge_ctrl_se, q.edge_margin): 3 SE above warns, 5 SE fails; without a logged control it is evidence only (near the box "
                  "edge zero padding gives position away by architecture: ssl-e-2's sweep). Effective rank below half its first value warns"},
    {"activations", "the watch's act record (student vs a random initialisation on the held crops). Thresholds from ssl-a-2's actcmp and "
                    "fine-tune tests (2026-12-04): checkpoints that fine-tuned normally (MGM-only warmX, g256p10 at 2000) read RMS ratio <= 1.2, "
                    "d_0a active >= 0.18, rank ratio >= 0.57; the ones that did not (fix1, fix2, glob160b 4500 / 7000) 4.6-15, 0.036-0.056, "
                    "0.19-0.63. warn: largest per-conv RMS ratio > 3, d_0a's ReLU-active share < 0.15, or the bottleneck's or d_3b's "
                    "effective-rank ratio < 0.5; fail: RMS ratio > 5 or d_0a active < 0.08"},
};
const int health_nrules = sizeof health_rules / sizeof *health_rules;
const char *health_vname(int v) { return v == H_NA ? "n/a" : v == H_OK ? "ok" : v == H_WARN ? "warn" : "fail"; }

/* ---------------- statistics ---------------- */
static int cmpd(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
double hs_median(double *v, int n)
{
    if (n <= 0) return NAN;
    qsort(v, (size_t)n, sizeof *v, cmpd);
    return n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
double hs_mad(double *v, int n)
{
    if (n <= 1) return NAN;
    const double m = hs_median(v, n);
    for (int i = 0; i < n; i++) v[i] = fabs(v[i] - m);
    return 1.4826 * hs_median(v, n);
}
int hs_vals(const mseries *s, int from, int to, double *out)
{
    int k = 0;
    if (from < 0) from = 0;
    for (int i = from; s && i < to && i < s->n; i++) if (s->st[i] == MS_VAL && fp_isfinite(s->v[i])) out[k++] = s->v[i];
    return k;
}
double hs_last(const mseries *s, int *step)
{
    for (int i = s ? s->n - 1 : -1; i >= 0; i--) if (s->st[i] == MS_VAL && fp_isfinite(s->v[i])) { if (step) *step = s->step[i]; return s->v[i]; }
    return NAN;
}
/* a series that should have values in this run */
static const mseries *on(const mrun *r, const char *key)
{
    const mseries *s = mrun_get(r, key);
    return s && !s->na && s->n ? s : nullptr;
}
/* finite values and their steps */
enum { FCAP = 1 << 16 };   /* the rules look at the last FCAP points of a series */
static int fin(const mseries *s, double *v, int *st)
{
    int k = 0;
    for (int i = s && s->n > FCAP ? s->n - FCAP : 0; s && i < s->n; i++) if (s->st[i] == MS_VAL && fp_isfinite(s->v[i])) { v[k] = s->v[i]; if (st) st[k] = s->step[i]; k++; }
    return k;
}
static double med_of(const double *v, int from, int to)
{
    if (from < 0) from = 0;
    if (to <= from) return NAN;
    double *t = malloc((size_t)(to - from) * sizeof *t);
    memcpy(t, v + from, (size_t)(to - from) * sizeof *t);
    const double m = hs_median(t, to - from);
    free(t);
    return m;
}
/* robust per-row noise: the MAD of row-to-row differences / sqrt 2 (a slow trend barely moves it) */
static double rownoise(const double *v, int n)
{
    if (n < 3) return NAN;
    double *d = malloc((size_t)n * sizeof *d);
    for (int i = 1; i < n; i++) d[i - 1] = v[i] - v[i - 1];
    const double s = hs_mad(d, n - 1) / sqrt(2.0);
    free(d);
    return s;
}
/* least-squares slope per row of the last k values */
static double slope(const double *v, int n, int k)
{
    if (k > n) k = n;
    if (k < 3) return NAN;
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (int i = 0; i < k; i++) {
        const double x = i, y = v[n - k + i];
        sx += x, sy += y, sxx += x * x, sxy += x * y;
    }
    const double den = k * sxx - sx * sx;
    return den > 0 ? (k * sxy - sx * sy) / den : NAN;
}

/* ---------------- the rules ---------------- */
static void set(hcheck *c, int v, int first, const char *next, const char *fmt, ...) __attribute__((format(printf, 5, 6)));
static void set(hcheck *c, int v, int first, const char *next, const char *fmt, ...)
{
    if (v < c->v) return;   /* a check keeps its worst finding, and of equal ones the earliest */
    if (v == c->v && c->first >= 0 && (first < 0 || first >= c->first)) return;
    c->first = first;
    c->v = v;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(c->msg, sizeof c->msg, fmt, ap);
    va_end(ap);
    snprintf(c->next, sizeof c->next, "%s", next ? next : "");
}
static void ev(hcheck *c, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void ev(hcheck *c, const char *fmt, ...)
{
    const size_t l = strlen(c->ev);
    if (l + 8 >= sizeof c->ev) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(c->ev + l, sizeof c->ev - l, fmt, ap);
    va_end(ap);
}

static double median_interval(const mrun *r)
{
    const mseries *s = mrun_get(r, "time.step_s");
    double v[4096];
    const int n = s ? hs_vals(s, s->n - 4096, s->n, v) : 0;
    const double sps = n ? hs_median(v, n) : NAN;
    return fp_isfinite(sps) ? sps * (r->log_every > 0 ? r->log_every : 10) : NAN;
}

static void r_state(const mrun *r, hcheck *c)
{
    c->v = H_OK;
    for (int i = 0; i < r->ne; i++)
        if (!strcmp(r->e[i].ev, "end") && r->end_status) set(c, H_FAIL, r->e[i].step, "the run's stderr; the events before the end", "ended with %s", r->e[i].msg);
    if (r->ended) {
        if (c->v == H_OK) snprintf(c->msg, sizeof c->msg, "ended normally at step %d of %d", r->last_step, r->steps);
        return;
    }
    if (r->legacy) {
        snprintf(c->msg, sizeof c->msg, "legacy run (TSV logs): no end record exists; last row at step %d of %d, written %.0f s ago%s", r->last_step, r->steps, r->age,
                 r->inferred ? "; no checkpoint: switches inferred from the files, steps unknown" : "");
        return;
    }
    char host[256] = "";
    gethostname(host, sizeof host - 1);
    const int here = r->host && !strcmp(r->host, host), alive = here && r->pid > 0 && (!kill(r->pid, 0) || errno == EPERM);
    const double iv = median_interval(r), lim = fmax(120, fp_isfinite(iv) ? 20 * iv : 0);
    if (here && !alive) set(c, H_FAIL, r->last_step, "the run's stderr (OOM killer: journalctl -k), the last event", "process %d is gone without an end record (last step %d, %.0f s ago)", r->pid, r->last_step, r->age);
    else if (r->age > lim) set(c, H_WARN, r->last_step, "is the process stuck (loader, GPU lock)? py-spy-free: gdb -p PID, nvidia-smi", "no record for %.0f s (limit %.0f s), last step %d", r->age, lim, r->last_step);
    else snprintf(c->msg, sizeof c->msg, "running: step %d of %d, last record %.0f s ago%s", r->last_step, r->steps, r->age, here ? "" : " (another host: process not checked)");
    ev(c, "pid %d host %s age %.0fs interval %.1fs", r->pid, r->host ? r->host : "?", r->age, iv);
}

static void r_nonfinite(const mrun *r, hcheck *c)
{
    c->v = H_OK;
    int n = 0;
    for (int i = 0; i < r->ns; i++) {
        const mseries *s = &r->s[i];
        if (s->na) continue;
        for (int k = 0; k < s->n; k++) {
            if (s->st[k] != MS_NONFINITE) continue;
            if (n++ < 4) ev(c, "%s=%g@%d ", s->key, s->v[k], s->step[k]);
            set(c, H_FAIL, s->step[k], "the first non-finite key's producer; resume from the checkpoint before that step", "non-finite values (%d)", n);
            break;
        }
    }
    const char *cnt[] = {"nonfinite.tgt", "skip.heads", "skip.step"};
    for (int k = 0; k < 3; k++) {
        const mseries *s = on(r, cnt[k]);
        for (int i = 0; s && i < s->n; i++)
            if (s->st[i] == MS_VAL && s->v[i] > 0) {
                ev(c, "%s=%g@%d ", s->key, s->v[i], s->step[i]);
                set(c, H_FAIL, s->step[i], k == 1 ? "a head gradient went non-finite: the heads' lr, the taps' values"
                                         : k == 2 ? "the backbone's step was skipped (the skip events say why): a non-finite gradient (fp4 overflow?) or labelled loss"
                                                  : "the window that produced it (log the window ids)", "%s > 0", s->key);
                break;
            }
    }
    if (c->v == H_OK) snprintf(c->msg, sizeof c->msg, "all values finite");
}

static void r_gaps(const mrun *r, hcheck *c)
{
    c->v = H_OK;
    int keys = 0;
    for (int i = 0; i < r->ns; i++) {
        const mseries *s = &r->s[i];
        int g = 0, f = -1;
        for (int k = 0; k < s->n; k++) if (s->st[k] == MS_GAP) { g++; if (f < 0) f = s->step[k]; }
        if (!g) continue;
        if (keys++ < 5) ev(c, "%s missing in %d of %d records, first at %d; ", s->key, g, s->n, f);
        set(c, H_WARN, f, "the code that puts the first key listed (mon_put) on that record kind", "declared metrics missing from their records");
    }
    if (keys) snprintf(c->msg, sizeof c->msg, "%d declared metrics missing from their records (the code path that fills them did not run)", keys);
    if (r->legacy) { snprintf(c->msg, sizeof c->msg, "legacy run: no schema, gaps cannot be told from n/a"); c->v = H_NA; return; }
    if (c->v == H_OK) snprintf(c->msg, sizeof c->msg, "every declared metric present in every record");
}

/* metrics that must move while their loss is on */
static int must_vary(const char *k)
{
    static const char *const p[] = {"loss.", "mon.loss.", "grad.raw.", "count.", "thru.", "mon.emb_std", "mon.ent_g", "mon.ent_d", "mon.tent_", "mon.agree", "mon.koleo_nn", "eval.auc"};
    if (!strcmp(k, "mon.ent_g_max") || !strcmp(k, "mon.ent_d_max")) return 0;
    if (!strncmp(k, "mon.ent_g_", 10) || !strncmp(k, "mon.ent_d_", 10)) return !strcmp(k + 10, "t");   /* variances may be 0 throughout (usage uniform over a subset); the maxima are fixed */
    for (size_t i = 0; i < sizeof p / sizeof *p; i++) if (!strncmp(k, p[i], strlen(p[i]))) return 1;
    return 0;
}
static void r_dead(const mrun *r, hcheck *c)
{
    c->v = H_OK;
    char keys[200] = "";
    int nd = 0, first = -1;
    for (int i = 0; i < r->ns; i++) {
        const mseries *s = &r->s[i];
        if (s->na || !must_vary(s->key)) continue;
        static double v[FCAP];
        static int st[FCAP];
        const int n = fin(s, v, st);
        if (n < 3) continue;
        int same = 1;
        for (int k = 1; k < n; k++) same &= v[k] == v[0];
        /* counts may legitimately be constant (places per step): only a constant zero is dead there */
        if (!same || (!strncmp(s->key, "count.", 6) && v[0] != 0)) continue;
        if (nd++ < 4) ev(c, "%s=%g in %d rows; ", s->key, v[0], n);
        const size_t l = strlen(keys);
        snprintf(keys + l, sizeof keys - l, "%s%s = %g", l ? ", " : "", s->key, v[0]);
        if (first < 0 || st[0] < first) first = st[0];
    }
    static double v[FCAP];
    static int st[FCAP];
    const mseries *t = on(r, "thru.mvox_s");
    const int n = fin(t, v, st);
    int zero = 0, f = -1;
    for (int k = 0; k < n; k++) if (v[k] == 0) { zero++; if (f < 0) f = st[k]; }
    if (zero && n >= 3 && zero < n) {   /* all-zero is already listed above when it is constant */
        ev(c, "thru.mvox_s=0 in %d of %d rows; ", zero, n);
        nd++;
        const size_t l = strlen(keys);
        snprintf(keys + l, sizeof keys - l, "%sthru.mvox_s = 0 in %d rows", l ? ", " : "", zero);
        if (first < 0 || f < first) first = f;
    }
    if (nd) set(c, H_FAIL, first, "where each listed key is filled: a counter reset before it is read, or read before the step fills it", "%d ON metrics never change: %s", nd, keys);
    else snprintf(c->msg, sizeof c->msg, "every ON loss, gradient and monitor moves");
}

static void r_consistency(const mrun *r, hcheck *c)
{
    c->v = H_NA;
    snprintf(c->msg, sizeof c->msg, "no loss reported twice");
    const char *l[] = {"dino", "ibot", "mgm"};
    for (int i = 0; i < 3; i++) {
        char a[64], b[64];
        snprintf(a, sizeof a, "loss.%s", l[i]);
        snprintf(b, sizeof b, "mon.loss.%s", l[i]);
        const mseries *x = on(r, a), *y = on(r, b);
        if (!x || !y) continue;
        if (c->v == H_NA) c->v = H_OK, snprintf(c->msg, sizeof c->msg, "step and monitor reports of each loss agree");
        static double u[FCAP], w[FCAP];
        const int nu = hs_vals(x, x->n - FCAP, x->n, u), nw = hs_vals(y, y->n - FCAP, y->n, w);
        if (nu < 1 || nw < 1) continue;
        const double mu = hs_median(u, nu), mw = hs_median(w, nw);
        ev(c, "%s median %.4g vs %s %.4g; ", a, mu, b, mw);
        if (fabs(mu - mw) > 0.5 * fmax(fabs(mu), fabs(mw)))
            set(c, H_WARN, y->step[0], "one of the two readers is wrong: compare the step's sum (ssl_stats) with the heads' monitor copy (ssl_mon.loss)", "%s and %s disagree (%.4g vs %.4g)", a, b, mu, mw);
    }
}

static void r_trend(const mrun *r, hcheck *c)
{
    c->v = H_NA;
    snprintf(c->msg, sizeof c->msg, "no loss with enough rows");
    const char *keys[] = {"loss.tgt", "loss.dino", "loss.ibot", "loss.mgm"};
    char notes[256] = "";
    for (int i = 0; i < 4; i++) {
        const mseries *s = on(r, keys[i]);
        static double v[FCAP];
        static int st[FCAP];
        const int n = fin(s, v, st);
        const int K = 5;
        if (n < 2 * K) continue;
        if (c->v == H_NA) c->v = H_OK, snprintf(c->msg, sizeof c->msg, "each ON loss falls");
        const double sig = rownoise(v, n), se = 1.25 * sig / sqrt(K);   /* the median of K rows: efficiency 2 / pi */
        const double first = med_of(v, 0, K), last = med_of(v, n - K, n);
        double best = INFINITY;
        int bstep = st[0];
        for (int k = 0; k + K <= n; k++) { const double m = med_of(v, k, k + K); if (m < best) best = m, bstep = st[k + K / 2]; }
        ev(c, "%s first %.4g best %.4g@%d last %.4g se %.2g; ", keys[i], first, best, bstep, last, se);
        if (last > first + 3 * se * sqrt(2.0))
            set(c, H_FAIL, st[n - K], "the learning rate / balancer scale of this loss; resume from the checkpoint at its best", "%s diverged: %.4g now against %.4g at the start", keys[i], last, first);
        else if (last > best + 4 * se * sqrt(2.0))
            set(c, H_WARN, st[n - K], "the loss's scale and the steps since its best; a schedule change or a loader change at that step", "%s rising: %.4g now, best %.4g at step %d", keys[i], last, best, bstep);
        else if (st[n - 1] - st[0] >= 200 && first - last < 3 * se * sqrt(2.0))
            set(c, H_WARN, st[n - 1], "is its gradient reaching the net (balancer rule), is its target non-trivial", "%s not falling: %.4g at the start, %.4g now (noise %.2g)", keys[i], first, last, se);
        if (!strcmp(keys[i], "loss.mgm") && st[n - 1] >= 200 && last >= log(16.0))
            set(c, H_WARN, st[n - 1], "the MGM target (undegraded window) and mask: chance is log 16", "MGM at or above chance (%.3f >= %.3f) after %d steps", last, log(16.0), st[n - 1]);
        /* a flat stretch after a fall: reported, not a warning */
        const int W = n / 4 > K ? n / 4 : K;
        if (n >= 2 * W && first - last >= 3 * se * sqrt(2.0)) {
            const double a = med_of(v, n - 2 * W, n - W), b = med_of(v, n - W, n), seW = 1.25 * sig / sqrt(W);
            if (a - b < 2 * seW * sqrt(2.0)) {
                const size_t l = strlen(notes);
                snprintf(notes + l, sizeof notes - l, "%s%s flat since step %d", l ? ", " : "", keys[i] + 5, st[n - 2 * W]);
            }
        }
    }
    if (c->v == H_OK && notes[0]) snprintf(c->msg, sizeof c->msg, "each ON loss fell; %s", notes);
}

/* warn when the last 5 rows' trend reaches thr (from above when below = 1) within 10 rows */
static int heading(const double *v, int n, double thr, int below)
{
    const double s = slope(v, n, 5), x = v[n - 1];
    if (!fp_isfinite(s)) return 0;
    return below ? s < 0 && x + 10 * s < thr : s > 0 && x + 10 * s > thr;
}
static void r_collapse(const mrun *r, hcheck *c)
{
    if (!r->w_sd) { c->v = H_NA; snprintf(c->msg, sizeof c->msg, "w_sd = 0: no self-distillation"); return; }
    c->v = H_OK;
    snprintf(c->msg, sizeof c->msg, "no collapse sign");
    static double v[FCAP];
    static int st[FCAP];
    const mseries *e = on(r, "mon.emb_std");
    int n = e ? fin(e, v, st) : 0;
    if (!n) { c->v = H_NA; snprintf(c->msg, sizeof c->msg, "no monitor rows yet (every 100 steps)"); return; }
    for (int k = 0; k < n; k++) if (v[k] < 0.1) { set(c, H_FAIL, st[k], "the run is collapsing: resume with w_sd 0 from the last good checkpoint (SSL.md 6)", "global embeddings collapsed (emb_std %.3f < 0.1)", v[k]); break; }
    if (v[n - 1] < 0.2 || heading(v, n, 0.1, 1)) set(c, H_WARN, st[n - 1], "the centre / teacher temperature; the KoLeo weight", "emb_std %.3f heading for the 0.1 trip", v[n - 1]);
    ev(c, "emb_std %.3f; ", v[n - 1]);
    const mseries *a = on(r, "mon.agree");
    n = a ? fin(a, v, st) : 0;
    for (int k = 0; k < n; k++) if (v[k] > 0.95) { set(c, H_FAIL, st[k], "per-voxel fingerprints: masking, look degradation and shift per view (SSL.md 2)", "teacher-student agreement %.3f > 0.95", v[k]); break; }
    if (n && heading(v, n, 0.95, 0)) set(c, H_WARN, st[n - 1], "agreement trend", "agreement %.3f heading for 0.95", v[n - 1]);
    if (n) ev(c, "agree %.3f; ", v[n - 1]);
    const mseries *kn = on(r, "mon.koleo_nn");
    n = kn ? fin(kn, v, st) : 0;
    if (n >= 2 && v[0] > 0 && v[n - 1] < 0.25 * v[0])   /* hand-set: a 4x fall of the nearest-neighbour distance means the tokens bunch up */
        set(c, H_WARN, st[n - 1], "KoLeo weight; emb_std", "KoLeo NN distance fell to %.3g from %.3g", v[n - 1], v[0]);
    const mseries *t = on(r, "mon.trip");
    /* the collapse bits (1, 2, 4, 8); bits 16 / 32 (targets teach nothing) are targets_teach's, which weighs whether the targets fall */
    for (int k = 0; t && k < t->n; k++) if (t->st[k] == MS_VAL && ((int)t->v[k] & 15)) { set(c, H_FAIL, t->step[k], "the trip bits: 1 emb_std, 2 ent_g, 4 ent_d, 8 agreement", "collapse monitor tripped (bits %d%s)", (int)t->v[k] & 15, (int)t->v[k] & 6 ? "; bits 2 / 4 are usage-entropy trips: usage_entropy says whether the samples support them" : ""); break; }
    for (int i = 0; i < r->ne; i++) {
        if (strcmp(r->e[i].ev, "trip")) continue;
        const char *b = strstr(r->e[i].msg, "bits 0x");
        const int bits = b ? (int)strtol(b + 5, nullptr, 16) : 15;   /* an event without bits: taken as a collapse trip */
        if (bits & 15) set(c, H_FAIL, r->e[i].step, "resume with w_sd 0 from the last good checkpoint", "trip event: %.200s", r->e[i].msg);
        else ev(c, "trip event bits %#x at step %d (targets_teach); ", bits, r->e[i].step);
    }
}

/* the samples behind an entropy row: mon.n_g / n_d when logged, else exp(max), a lower bound (max = log min(K, N)) */
static double samples(const mrun *r, const char *nkey, const mseries *mx, int k)
{
    const mseries *n = on(r, nkey);
    if (n) for (int i = 0; i < n->n; i++) if (n->step[i] == mx->step[k] && n->st[i] == MS_VAL) return n->v[i];
    return exp(mx->v[k]);
}
static void r_usage(const mrun *r, hcheck *c)
{
    if (!r->w_sd) { c->v = H_NA; snprintf(c->msg, sizeof c->msg, "w_sd = 0: no prototypes"); return; }
    c->v = H_NA;
    snprintf(c->msg, sizeof c->msg, "no usage entropy row yet");
    /* the targets' usage (ent_*_t, what the trainer's trip reads since 2069535) when logged, else the raw usage of older runs */
    const int tg = on(r, "mon.ent_g_t") != nullptr;
    const char *const ent[2][4] = {{tg ? "mon.ent_g_t" : "mon.ent_g", "mon.ent_g_max", "mon.n_g", tg ? "mon.ent_g_tv" : "mon.ent_g_v"},
                                   {tg ? "mon.ent_d_t" : "mon.ent_d", "mon.ent_d_max", "mon.n_d", tg ? "mon.ent_d_tv" : "mon.ent_d_v"}};
    char notes[256] = "";
    int judged = 0, pending = 0;
    for (int g = 0; g < 2; g++) {
        const mseries *a = on(r, ent[g][0]), *b = on(r, ent[g][1]), *vv = on(r, ent[g][3]);
        if (!a || !b || a->n != b->n) continue;
        for (int k = 0; k < a->n; k++) {
            if (a->st[k] != MS_VAL || b->st[k] != MS_VAL || b->v[k] <= 0) continue;
            const double H = a->v[k], thr = 0.5 * b->v[k], N = samples(r, ent[g][2], b, k);
            double var = NAN;
            for (int i = 0; vv && i < vv->n; i++) if (vv->step[i] == a->step[k] && vv->st[i] == MS_VAL) var = vv->v[i];
            const int delta = fp_isfinite(var) && var >= 0 && N > 0;
            /* delta method plus the plug-in estimator's bias, (m - 1) / 2N with m = exp(H) effective prototypes (Miller 1955), as an
               additive margin: the delta SE alone is 0 for usage uniform over a subset */
            /* m at least 2: a read whose few samples all hit one prototype (H = 0, var = 0: SE 0, z = -inf) cannot tell that from two
               prototypes used; the u-ssla-gt smoke with mon_every 1 (2 global samples a read) failed here at step 5 */
            const double se = delta ? sqrt(var / N) + (fmax(exp(H), 2) - 1) / (2 * N) : log(N) / sqrt(N), z = (H - thr) / se;
            const int last = k == a->n - 1;
            if (z <= -3) {
                judged++;
                set(c, H_FAIL, a->step[k], "prototype usage: centring (global) / Sinkhorn (dense), teacher temperature; resume with w_sd 0",
                    "%s usage entropy %.2f nats = %.2f of max %.2f from %.0f samples: %.1f SE below the trip (%s SE %.3f)", g ? "dense" : "global", H, H / b->v[k], b->v[k], N, -z,
                    delta ? "delta-method" : "bound", se);
            } else if (z < 3) {
                /* too few samples: the N the bound would need for this margin (delta: the SE scales as 1 / sqrt N) */
                const double m = fabs(H - thr);
                double need = N;
                if (delta) need = m > 0 ? 9 * var / (m * m) : INFINITY;
                else for (need = N; need < 1e12 && 3 * log(need) / sqrt(need) > m; need *= 1.25) {}
                if (last) {
                    pending++;
                    const size_t l = strlen(notes);
                    snprintf(notes + l, sizeof notes - l, "%s%s H %.2f vs trip %.2f from %.0f samples, |H - trip| %.2f < 3 SE (%.3f): needs ~%.0f samples", l ? "; " : "",
                             g ? "dense" : "global", H, thr, N, m, se, need);
                }
            } else {
                judged++;
            }
            if (last) ev(c, "%s H %.3f max %.3f N %.0f SE %.3f (%s) z %.1f; ", g ? "dense" : "global", H, b->v[k], N, se, delta ? "delta" : "bound", z);
        }
    }
    if (c->v == H_FAIL) return;
    if (judged && !pending) c->v = H_OK, snprintf(c->msg, sizeof c->msg, "usage entropy clear of the trip by 3 SE or more");
    else if (pending) c->v = H_NA, snprintf(c->msg, sizeof c->msg, "too few samples to judge: %.200s", notes);
}

/* the trainer's own thresholds (ssl_head.h SSL_UN_T, SSL_UN_L, SSL_UN_READS): health recounts the reads only for streams without
   un_g / un_d */
#include "ssl_head.h"
enum { UN_READS = SSL_UN_READS };
static const double UN_T = SSL_UN_T, UN_L = SSL_UN_L;
static void r_teach(const mrun *r, hcheck *c)
{
    if (!r->w_sd) { c->v = H_NA; snprintf(c->msg, sizeof c->msg, "w_sd = 0: no teacher"); return; }
    c->v = H_NA;
    snprintf(c->msg, sizeof c->msg, "no target-entropy rows (mon.tent_*, mon.k_*): an ssl_head without them");
    static const char *const key[2][5] = {{"mon.tent_g", "mon.k_g", "mon.loss.dino", "mon.un_g", "global"}, {"mon.tent_d", "mon.k_d", "mon.loss.ibot", "mon.un_d", "dense"}};
    for (int h = 0; h < 2; h++) {
        const mseries *t = on(r, key[h][0]), *k = on(r, key[h][1]), *l = on(r, key[h][2]), *u = on(r, key[h][3]);
        if (!t || !k) continue;
        if (c->v == H_NA) c->v = H_OK, snprintf(c->msg, sizeof c->msg, "the targets carry information (below the uninformative band)");
        int run = 0, firstrun = -1, falling = 0;
        double ts = NAN, ls = NAN, rs[64], sl = NAN;
        for (int i = 0; i < t->n; i++) {
            if (t->st[i] != MS_VAL) continue;
            double K = NAN, L = NAN, U = NAN;
            for (int j = 0; j < k->n; j++) if (k->step[j] == t->step[i] && k->st[j] == MS_VAL) K = k->v[j];
            for (int j = 0; l && j < l->n; j++) if (l->step[j] == t->step[i] && l->st[j] == MS_VAL) L = l->v[j];
            for (int j = 0; u && j < u->n; j++) if (u->step[j] == t->step[i] && u->st[j] == MS_VAL) U = u->v[j];
            if (!(K > 1)) continue;
            ts = t->v[i] / log(K), ls = L / log(K);
            const int un = ts > 1 - UN_T && fp_isfinite(ls) && ls > 1 - UN_L;
            run = fp_isfinite(U) ? (int)U : un ? run + 1 : 0;   /* the trainer's counter when logged */
            if (run == 1) firstrun = t->step[i];
            if (run >= 1 && run <= 64) rs[run - 1] = ts;
            /* the trainer's rule (ssl_train.c, a9): after SSL_UN_READS uninformative reads the head trips only when its targets' per-row
               entropy did not fall since the previous read; a teacher leaving uniform falls read on read (glob160: 0.963, 0.959, 0.953 of
               log K) and only warns, with its slope and the reads it needs to the band edge (1 - SSL_UN_T) */
            const int m = run < 64 ? run : 64;
            sl = m >= 2 ? slope(rs, m, m) : NAN;
            falling = m >= 2 && rs[m - 1] < rs[m - 2];
            if (run >= UN_READS && !falling)
                set(c, H_FAIL, t->step[i], "the teacher: temperature, centring (global) / Sinkhorn (dense); the targets have spread to uniform",
                    "%s targets teach nothing for %d reads and did not fall since the last read (targets %.3f, loss %.3f of log K)", key[h][4], run, ts, ls);
            else if (run >= UN_READS)
                set(c, H_WARN, firstrun, "a teacher leaving uniform: its targets' share must keep falling to the band edge",
                    "%s targets uninformative for %d reads but falling %.4f a read (targets %.3f, edge %.3f in ~%.0f reads)", key[h][4], run, -sl, ts, 1 - UN_T,
                    (ts - (1 - UN_T)) / -sl);
        }
        if (run > 0 && run < UN_READS) set(c, H_WARN, firstrun, "the teacher's temperature and centring; the trip follows at 3 reads",
                                           "%s targets uninformative for %d read%s (targets %.3f, loss %.3f of log K)", key[h][4], run, run > 1 ? "s" : "", ts, ls);
        ev(c, "%s targets %.3f loss %.3f of log K, run %d; ", key[h][4], ts, ls, run);
    }
    const mseries *tr = on(r, "mon.trip");
    for (int i = 0; tr && i < tr->n; i++)
        if (tr->st[i] == MS_VAL && ((int)tr->v[i] & 48)) {
            /* the trainer's acted-on bits 16 / 32: from a9 on they are set only when the targets did not fall (the rule above), so they fail
               as they are; a stream from an earlier build that set them on a falling run (glob160) fails here too: that run did stop */
            ev(c, "trip bits %d at step %d; ", (int)tr->v[i] & 48, tr->step[i]);
            set(c, H_FAIL, tr->step[i], "the teacher: temperature, centring / Sinkhorn", "trip bits %d: %s targets teach nothing", (int)tr->v[i] & 48,
                ((int)tr->v[i] & 48) == 48 ? "global and dense" : (int)tr->v[i] & 16 ? "global" : "dense");
            break;
        }
}

/* a head the guard holds: its targets' share of log K over the consecutive held reads, and whether it heads for the release */
static void r_hold(const mrun *r, hcheck *c)
{
    if (!r->w_sd) { c->v = H_NA; snprintf(c->msg, sizeof c->msg, "w_sd = 0: no heads"); return; }
    c->v = H_NA;
    snprintf(c->msg, sizeof c->msg, "no hold counters (mon.held_*): an ssl_head without the guard");
    static const char *const key[2][5] = {{"mon.held_g", "mon.tent_g", "mon.k_g", "global", "mon.probe_g"}, {"mon.held_d", "mon.tent_d", "mon.k_d", "dense", "mon.probe_d"}};
    const double thr = 1 - SSL_UN_T;
    for (int h = 0; h < 2; h++) {
        const mseries *hd = on(r, key[h][0]), *t = on(r, key[h][1]), *k = on(r, key[h][2]), *pr = on(r, key[h][4]);
        if (!hd) continue;
        if (c->v == H_NA) c->v = H_OK, snprintf(c->msg, sizeof c->msg, "no head held");
        double sh[64];
        int nh = 0, first = -1, last = -1, ever = 0, failed = 0, probes = 0, fstep = -1, rec_from = -1, rec_at = -1;
        char fmsg[200] = "";
        double sl = NAN, now = NAN, need = INFINITY, left = 0;
        const double every = hd->n >= 2 ? (double)(hd->step[hd->n - 1] - hd->step[0]) / (hd->n - 1) : 100;   /* the stream's own read cadence */
        for (int i = 0; i < hd->n; i++) {
            if (hd->st[i] != MS_VAL) continue;
            if (hd->v[i] <= 0) {
                /* the guard's release probe: after SSL_UN_READS held reads a head gets one free read; a single free read between held
                   reads is still the same hold (its share is not part of the trend: the head moved that read) */
                int j = i + 1;
                while (j < hd->n && hd->st[j] != MS_VAL) j++;
                /* a probe read: the previous read opened it (probe_* = 1, ssl_head's flag), or, in streams without the flag, it follows
                   SSL_UN_READS held reads. It continues the hold when held reads follow, or when it is the last read (outcome pending) */
                int opened = nh >= SSL_UN_READS;
                if (pr) {
                    opened = 0;
                    for (int q = 0; q < pr->n; q++) if (i > 0 && pr->step[q] == hd->step[i - 1] && pr->st[q] == MS_VAL) opened = pr->v[q] > 0;
                }
                if (nh > 0 && opened && (j >= hd->n || hd->v[j] > 0)) { probes++; continue; }
                if (nh > 0 && failed) rec_from = fstep, rec_at = hd->step[i];   /* a stuck hold that released after all */
                nh = 0, failed = 0;
                continue;
            }
            ever++;
            double T = NAN, K = NAN;
            for (int j = 0; t && j < t->n; j++) if (t->step[j] == hd->step[i] && t->st[j] == MS_VAL) T = t->v[j];
            for (int j = 0; k && j < k->n; j++) if (k->step[j] == hd->step[i] && k->st[j] == MS_VAL) K = k->v[j];
            if (!nh) first = hd->step[i];
            if (nh < 64) sh[nh] = K > 1 ? T / log(K) : NAN;
            nh++, last = hd->step[i];
            /* at each held read: the share's slope over the held reads so far (per read), and the reads it would take to release */
            const int m = nh < 64 ? nh : 64;
            int fin = 1;
            for (int q = 0; q < m; q++) fin &= fp_isfinite(sh[q]);
            sl = fin && m >= 2 ? slope(sh, m, m) : NAN, now = sh[m - 1], left = (r->steps - last) / every;
            if (fp_isfinite(sl) && fabs(sl) < 1e-12) sl = 0;   /* a constant share: the least-squares slope is 0 up to rounding */
            need = fp_isfinite(sl) && sl < 0 ? (now - thr) / -sl : INFINITY;
            if (nh >= SSL_UN_READS && fin && !(need <= left) && !failed) {
                failed = 1, fstep = last;
                snprintf(fmsg, sizeof fmsg, "%s head stuck in its hold: %d reads, targets %.4f of log K, %s", key[h][3], nh, now,
                         !(sl < 0) ? "not falling" : "too slow to release before the run ends");
            }
        }
        /* the verdict on the head's state now: stuck and still held fails; held warns; a stuck hold that released warns (it cost those reads) */
        if (!nh) {
            if (ever) ev(c, "%s head held in %d earlier reads, released; ", key[h][3], ever);
            if (rec_from >= 0) set(c, H_WARN, rec_from, "the teacher at the hold's start: the hold cost the head its steps until the release",
                                   "%s head was stuck in a hold from step %d, released at step %d", key[h][3], rec_from, rec_at);
            continue;
        }
        if (failed) set(c, H_FAIL, fstep, "the hold cannot release: the teacher's temperature / centring; resume with w_sd 0 or reinitialise that head", "%s", fmsg);
        if (probes) ev(c, "%s: %d release-probe reads inside the hold; ", key[h][3], probes);
        ev(c, "%s held %d reads since step %d, targets %.4f of log K, slope %.4f a read, release at %.3f in ~%.0f reads (%.0f left); ", key[h][3], nh, first, now, sl, thr, need, left);
        if (!failed) set(c, H_WARN, first, "the hold's trend: the targets' share must fall toward the release threshold", "%s head held for %d read%s (targets %.4f of log K, release at %.3f)", key[h][3], nh,
                         nh > 1 ? "s" : "", now, thr);
    }
}

static void r_hstep(const mrun *r, hcheck *c)
{
    if (!r->w_sd) { c->v = H_NA; snprintf(c->msg, sizeof c->msg, "w_sd = 0: no heads"); return; }
    const mseries *n = on(r, "mon.norel");
    if (!n) { c->v = H_NA; snprintf(c->msg, sizeof c->msg, "no mon.norel: an ssl_head without the derived heads' step"); return; }
    c->v = H_OK;
    snprintf(c->msg, sizeof c->msg, "the heads stepped every step");
    int full = 0, any = 0, prev = -1;
    double tot = 0;
    /* a read's interval: the steps since the previous read (the first read: since the run's start step, 0 here) */
    for (int i = 0; i < n->n; i++) {
        if (n->st[i] != MS_VAL) { prev = n->step[i]; continue; }
        const int iv = n->step[i] - (prev >= 0 ? prev : 0);
        prev = n->step[i];
        if (n->v[i] <= 0) { full = 0; continue; }
        any++, tot += n->v[i];
        set(c, H_WARN, n->step[i], "the trainer's ssl_rel call: is r computed and passed every step (rel on)?", "the heads got no step size in %.0f steps of the read at step %d", n->v[i], n->step[i]);
        full = iv > 0 && n->v[i] >= iv ? full + 1 : 0;
        if (full >= SSL_UN_READS) set(c, H_FAIL, n->step[i], "the trainer never calls ssl_rel: with rel on the heads and their teacher are frozen",
                           "the heads never train: no r in every step of %d reads in a row (to step %d)", full, n->step[i]);
    }
    if (any) ev(c, "%d reads with norel > 0, %.0f steps in all", any, tot);
}

static void r_tokens(const mrun *r, hcheck *c)
{
    if (!r->w_sd) { c->v = H_NA; snprintf(c->msg, sizeof c->msg, "w_sd = 0: no global tokens"); return; }
    const mseries *te = on(r, "mon.tok_empty"), *kc = on(r, "mon.koleo_clip"), *kn = on(r, "mon.koleo_n"), *kt = on(r, "count.koleo_tok");
    if (!te && !kc) { c->v = H_NA; snprintf(c->msg, sizeof c->msg, "no token counters (mon.tok_empty, mon.koleo_clip): an ssl_head without them"); return; }
    c->v = H_OK;
    snprintf(c->msg, sizeof c->msg, "no empty tokens, no steady near-duplicate KoLeo neighbours");
    long tot = 0;
    int nr = 0, nz = 0, f = -1;
    for (int i = 0; te && i < te->n; i++)
        if (te->st[i] == MS_VAL) {
            nr++;
            if (te->v[i] > 0) { nz++, tot += (long)te->v[i]; if (f < 0) f = te->step[i]; }
        }
    if (nz) set(c, H_WARN, f, "the two-view loader's crop placement: a global crop over skipped (zero) cells only",
                "%ld empty global tokens in %d of %d reads (from step %d)", tot, nz, nr, f);
    int run = 0, prev = -1;
    double last = NAN;
    for (int i = 0; kc && i < kc->n; i++) {
        if (kc->st[i] != MS_VAL) { prev = kc->step[i]; continue; }
        const int iv = kc->step[i] - (prev >= 0 ? prev : 0);
        prev = kc->step[i];
        double rows = NAN;
        for (int j = 0; kn && j < kn->n; j++) if (kn->step[j] == kc->step[i] && kn->st[j] == MS_VAL) rows = kn->v[j];
        if (!fp_isfinite(rows) && kt) {   /* the read's rows from the step records: their per-step mean x the steps of the read */
            double sum = 0;
            int m = 0;
            for (int j = 0; j < kt->n; j++) if (kt->st[j] == MS_VAL && kt->step[j] > kc->step[i] - iv && kt->step[j] <= kc->step[i]) sum += kt->v[j], m++;
            if (m) rows = sum / m * iv;
        }
        last = rows > 0 ? kc->v[i] / rows : NAN;
        run = kc->v[i] > 0 ? run + 1 : 0;   /* measured baseline: 0 clipped rows (sslrun, healthy and collapsed) */
        if (run >= SSL_UN_READS) set(c, H_WARN, kc->step[i], "KoLeo weight and emb_std: global embeddings are merging",
                                     "KoLeo rows with a near-duplicate neighbour in %d reads in a row (%.0f in the last, %.2f%% of its rows; baseline 0)", run, kc->v[i], 100 * last);
    }
    if (fp_isfinite(last)) ev(c, "near-duplicate KoLeo share %.3f%% at the last read (%s rows)", 100 * last, kn ? "logged" : "derived");
}

/* The band of the combined RMS after the balancer (grad.after.*, a7), measured on glob160b (main af6f9c6, resumed at 1500, steps 1700-3000,
   14 reads, healthy: every rule ok): median and MAD (x 1.4826) per slot. The band is median +- BAL_K MAD, BAL_K = 4 (a normal read leaves
   it with p ~ 6e-5); single reads outside it do occur (step 3000: global 1.48, MGM 3.52, both at once) so a warning needs SSL_UN_READS
   reads in a row outside. Dense: not measured yet (iBOT off in glob160b): reported, not judged */
typedef struct { const char *slot; double median, mad; } bal_band;
static const bal_band bands[] = {{"global", 1.0257, 0.1147}, {"mgm", 0.9771, 0.1082}};
static const double BAL_K = 4;
static void r_balancer(const mrun *r, hcheck *c)
{
    c->v = H_NA;
    snprintf(c->msg, sizeof c->msg, "no loss gradient logged");
    const char *sl[] = {"global", "dense", "mgm"};
    for (int i = 0; i < 3; i++) {
        char a[64], b[64];
        snprintf(a, sizeof a, "grad.raw.%s", sl[i]);
        snprintf(b, sizeof b, "grad.scale.%s", sl[i]);
        const mseries *x = on(r, a), *y = on(r, b);
        if (!x) continue;
        if (c->v == H_NA) c->v = H_OK, snprintf(c->msg, sizeof c->msg, "every ON loss reaches the backbone at the balancer's scale");
        int s0;
        const double raw = hs_last(x, &s0);
        ev(c, "%s %.3g", a, raw);
        for (int k = 0; k < x->n; k++)
            if (x->st[k] == MS_VAL && x->v[k] == 0) { set(c, H_FAIL, x->step[k], "the loss's gradient is zero at its entry tensor: is it computed before it is read?", "%s is 0: the loss contributes nothing", a); break; }
        if (y) ev(c, " x scale %.3g", hs_last(y, nullptr));
        /* the combined RMS after the balancer over the read window (a7: grad.after.*), judged in its measured band */
        char ak[64];
        snprintf(ak, sizeof ak, "grad.after.%s", sl[i]);
        const mseries *af = on(r, ak);
        const bal_band *bb = nullptr;
        for (size_t q = 0; q < sizeof bands / sizeof *bands; q++) if (!strcmp(bands[q].slot, sl[i])) bb = &bands[q];
        if (af && bb) {
            const double lo = bb->median - BAL_K * bb->mad, hi = bb->median + BAL_K * bb->mad;
            int run = 0, first = -1, judged = 0;
            double lastv = NAN;
            for (int k = 0; k < af->n; k++) {
                if (af->st[k] != MS_VAL) continue;
                /* not judged: the first read after a start (a fresh EMA settles in a few steps), a value of 0 (no fold yet), and a pre-a7
                   resume's transient: while grad.scale has moved one way at every read since the start (fix2) */
                int st0 = -1;
                for (int q = 0; q < r->starts && q < 32; q++) if (r->start_step[q] < af->step[k]) st0 = r->start_step[q];
                int nth = 0;
                for (int q = 0; q <= k; q++) nth += af->step[q] > st0 && af->st[q] == MS_VAL;
                if (nth <= 1 || af->v[k] == 0) continue;
                if (y) {
                    int mono = 1, dir = 0, prev = -1;
                    for (int q = 0; q < y->n && y->step[q] <= af->step[k]; q++) {
                        if (y->step[q] <= st0 || y->st[q] != MS_VAL) continue;
                        if (prev >= 0) { const int d = y->v[q] > y->v[prev] ? 1 : y->v[q] < y->v[prev] ? -1 : 0; if (!dir) dir = d; else if (d && d != dir) mono = 0; }
                        prev = q;
                    }
                    if (mono && dir) continue;
                }
                judged++, lastv = af->v[k];
                const int out = af->v[k] < lo || af->v[k] > hi;
                run = out ? run + 1 : 0;
                if (run == 1) first = af->step[k];
                if (run >= SSL_UN_READS)
                    set(c, H_WARN, first, "the balancer's EMA for this slot (ssl_balance); a loss whose gradient size jumped",
                        "%s after the balancer outside its measured band [%.2f, %.2f] for %d reads (now %.3f)", sl[i], lo, hi, run, af->v[k]);
            }
            if (judged) ev(c, " after %.3f (band [%.2f, %.2f], %d reads judged)", lastv, lo, hi, judged);
        }
        ev(c, "; ");
    }
}

static void r_loader(const mrun *r, hcheck *c)
{
    const mseries *a = on(r, "loader.wait_share"), *b = on(r, "loader.ssl_wait_share");
    if (!a && !b) { c->v = H_NA; snprintf(c->msg, sizeof c->msg, "no loader metric"); return; }
    c->v = H_OK;
    /* the wait share per row (both loaders' shares added where both exist), then the first row whose 5-row median crossed */
    const mseries *m0 = a ? a : b;
    static double sh[FCAP], win[8];
    int n = 0;
    for (int k = m0->n > FCAP ? m0->n - FCAP : 0; k < m0->n; k++) {
        double x = m0->st[k] == MS_VAL ? m0->v[k] : NAN;
        if (a && b && k < b->n && b->step[k] == m0->step[k]) x += b->st[k] == MS_VAL ? b->v[k] : NAN;
        sh[n++] = x;
    }
    double w = NAN;
    int fw = -1, ff = -1, last = m0->step[m0->n - 1];
    for (int k = 4; k < n; k++) {
        int q = 0;
        for (int j = k - 4; j <= k; j++) if (fp_isfinite(sh[j])) win[q++] = sh[j];
        const double md = q ? hs_median(win, q) : NAN;
        const int step = m0->step[(m0->n > FCAP ? m0->n - FCAP : 0) + k];
        if (md > 0.2 && fw < 0) fw = step;
        if (md > 0.6 && ff < 0) ff = step;
        w = md;
    }
    if (!fp_isfinite(w)) { int q = 0; for (int j = 0; j < n; j++) if (fp_isfinite(sh[j])) win[q++ % 8] = sh[j]; w = q ? hs_median(win, q < 8 ? q : 8) : 0; }
    ev(c, "wait share (median of last 5 rows) %.2f; ", w);
    snprintf(c->msg, sizeof c->msg, "the step waits for data %.0f%% of the time", 100 * w);
    if (w > 0.6) set(c, H_FAIL, ff >= 0 ? ff : last, "loader threads (cfg loaders, at most 8), the source's read speed (NAS vs /data copies: corpus_root)", "loader starvation: the step waits %.0f%% of the time", 100 * w);
    else if (w > 0.2) set(c, H_WARN, fw >= 0 ? fw : last, "cfg loaders, corpus_root (a local copy), queue depth", "the step waits for data %.0f%% of the time", 100 * w);
    const mseries *bd = on(r, "loader.bad_draws"), *pl = on(r, "ssl.places");
    if (bd && pl) {
        double nb = 0, np = 0;
        for (int k = 0; k < bd->n; k++) if (bd->st[k] == MS_VAL) nb += bd->v[k];
        for (int k = 0; k < pl->n; k++) if (pl->st[k] == MS_VAL) np += pl->v[k] * (r->log_every > 0 ? r->log_every : 10);
        ev(c, "bad draws %.0f of %.0f", nb, np);
        if (np > 0 && nb > 0.1 * np) set(c, H_WARN, bd->step[0], "the draw messages on stderr: guard refusals or unreadable chunks", "%.0f%% of two-view draws refused or unreadable", 100 * nb / np);
    }
}

static void r_throughput(const mrun *r, hcheck *c)
{
    const mseries *s = on(r, "time.step_s");
    static double v[FCAP];
    static int st[FCAP];
    const int n = fin(s, v, st);
    if (n < 10) { c->v = H_NA; snprintf(c->msg, sizeof c->msg, "fewer than 10 step rows"); return; }
    c->v = H_OK;
    double best = INFINITY;
    int bs = 0;
    for (int k = 0; k + 5 <= n; k++) { const double m = med_of(v, k, k + 5); if (m < best) best = m, bs = st[k + 2]; }
    const double last = med_of(v, n - 5, n), ratio = last / best;
    ev(c, "s/step now %.3f, best %.3f at step %d", last, best, bs);
    snprintf(c->msg, sizeof c->msg, "step time %.3f s (%.2fx the run's best)", last, ratio);
    if (ratio > 3) set(c, H_FAIL, st[n - 5], "other jobs on the card (nvidia-smi), loader wait, thermal throttling", "step time %.2fx the run's best (%.3f vs %.3f s)", ratio, last, best);
    else if (ratio > 1.5) set(c, H_WARN, st[n - 5], "other jobs on the card, loader wait share, eval cadence", "step time %.2fx the run's best (%.3f vs %.3f s)", ratio, last, best);
}

static void r_memory(const mrun *r, hcheck *c)
{
    const mseries *s = on(r, "dev.mem_free_gb");
    static double v[FCAP];
    static int st[FCAP];
    const int n = fin(s, v, st);
    if (!n) { c->v = H_NA; snprintf(c->msg, sizeof c->msg, r->legacy ? "legacy run: memory not logged" : r->gpu < 0 ? "CPU run" : "no memory metric"); return; }
    c->v = H_OK;
    double mn = v[0];
    int ms = st[0];
    for (int k = 0; k < n; k++) if (v[k] < mn) mn = v[k], ms = st[k];
    ev(c, "free now %.2f GB, min %.2f GB at step %d", v[n - 1], mn, ms);
    snprintf(c->msg, sizeof c->msg, "%.2f GB free (min %.2f)", v[n - 1], mn);
    if (mn < 0.25) set(c, H_FAIL, ms, "arena budget (ssl_train maxvox), other processes on the card", "device memory nearly exhausted: %.2f GB free at step %d", mn, ms);
    else if (mn < 0.5) set(c, H_WARN, ms, "arena budget, other processes on the card", "device memory low: %.2f GB free at step %d", mn, ms);
    const int k = n / 2 < 5 ? n : n / 2;
    const double sl = n >= 10 ? slope(v, n, k) : NAN;
    if (fp_isfinite(sl) && sl < 0 && r->log_every > 0) {
        const double rows_left = (r->steps - st[n - 1]) / (double)r->log_every;
        if (v[n - 1] + sl * rows_left < 0.5 && v[n - 1] - v[n - k] < -0.05)
            set(c, H_WARN, st[n - k], "allocations per step that are not freed (cudaMalloc in a loop)", "free memory falling %.3g GB a row, reaches 0.5 GB before step %d", sl, r->steps);
    }
}

static int field(const mintro *in, const char *f)
{
    for (int i = 0; i < in->nf; i++) if (!strcmp(in->field[i], f)) return i;
    return -1;
}
static void r_fp4(const mrun *r, hcheck *c)
{
    if (!r->ni) { c->v = H_NA; snprintf(c->msg, sizeof c->msg, r->intro_every ? "no introspection record yet" : "introspection off (intro_every 0)"); return; }
    c->v = H_OK;
    const mintro *z = &r->in[0], *last = &r->in[r->ni - 1];
    const int az0 = field(z, "act_zero");
    int nbad = 0;
    for (int j = 0; j < r->ni; j++) {   /* every record: a fault in an earlier one is reported with its step even when it went away */
        const mintro *in = &r->in[j];
        const int az = field(in, "act_zero"), ar = field(in, "act_rms"), ae = field(in, "act_empty"), an = field(in, "act_nonfinite"), gr = field(in, "grad_rms"),
                  gn = field(in, "grad_nonfinite"), ge = field(in, "grad_empty"), ur = field(in, "upd_ratio"), wg = field(in, "g_norm");
        /* at the first step the residual scales are 0 (NETSPEC 2): no gradient reaches r_ka / r_kb's weights, which is not a fault */
        const int init = in->step <= 1;
        for (int i = 0; i < in->n; i++) {
            const char *nm = in->names[i];
            const double nf = (an >= 0 ? in->v[an][i] : 0) + (gn >= 0 ? in->v[gn][i] : 0);
            if (nf > 0) { if (nbad++ < 3) ev(c, "%s@%d nonfinite %g; ", nm, in->step, nf); set(c, H_FAIL, in->step, "the conv's input scale; a 0xFF scale byte means an inf / NaN entered the block", "non-finite fp4 blocks in %s", nm); }
            if (ar >= 0 && in->v[ar][i] == 0 && (ae < 0 || in->v[ae][i] < 1)) { if (nbad++ < 3) ev(c, "%s@%d act_rms 0; ", nm, in->step); set(c, H_FAIL, in->step, "dead conv: its weights (w_norm), its input", "%s stores all-zero activations where the window has data", nm); }
            if (gr >= 0 && in->v[gr][i] == 0 && (ge < 0 || in->v[ge][i] < 1) && !init) { if (nbad++ < 3) ev(c, "%s@%d grad_rms 0; ", nm, in->step); set(c, H_FAIL, in->step, "no gradient reaches this conv: the tap / stopped-forward path", "%s gets an all-zero gradient", nm); }
            if (az >= 0 && az0 >= 0 && i < z->n && in->v[az][i] > 0.8 && in->v[az][i] - z->v[az0][i] > 0.3) {
                if (nbad++ < 3) ev(c, "%s@%d zero codes %.2f (was %.2f); ", nm, in->step, in->v[az][i], z->v[az0][i]);
                set(c, H_WARN, in->step, "relu death or a shrinking scale in this conv; its weight norm and update ratio", "%s: %.0f%% zero fp4 codes, up from %.0f%%", nm, 100 * in->v[az][i], 100 * z->v[az0][i]);
            }
            if (ur >= 0 && fp_isfinite(in->v[ur][i])) {
                if (in->v[ur][i] > 0.1) { if (nbad++ < 3) ev(c, "%s@%d upd/w %.3g; ", nm, in->step, in->v[ur][i]); set(c, H_WARN, in->step, "step size; a gradient spike in this conv", "%s: update / weight %.3g in one step", nm, in->v[ur][i]); }
                if (in->v[ur][i] == 0 && wg >= 0 && in->v[wg][i] > 0 && !init) { if (nbad++ < 3) ev(c, "%s@%d frozen; ", nm, in->step); set(c, H_FAIL, in->step, "the optimiser segment of this conv", "%s has a gradient but did not move", nm); }
            }
        }
    }
    const int gr = field(last, "grad_rms");
    double gmin = INFINITY, gmax = 0;
    for (int i = 0; gr >= 0 && i < last->n; i++) if (last->v[gr][i] > 0) gmin = fmin(gmin, last->v[gr][i]), gmax = fmax(gmax, last->v[gr][i]);
    if (gmax > 0 && gmin < INFINITY) {
        ev(c, "grad rms %.3g..%.3g across convs at step %d", gmin, gmax, last->step);
        if (gmax / gmin > 1e6) set(c, H_WARN, last->step, "the levels with the smallest gradient RMS (report's introspection table)", "gradient RMS spans %.2g across convs", gmax / gmin);
    }
    if (c->v == H_OK) snprintf(c->msg, sizeof c->msg, "%d convs in %d records: no dead, non-finite or frozen fp4 tensor (last at step %d)", last->n, r->ni, last->step);
}

/* the cfg names a test sample: a line "sample PATH test ..." (a train-only cfg has nothing to evaluate) */
static int has_test_sample(const char *cfg)
{
    for (const char *p = cfg; p && *p; p = strchr(p, '\n') ? strchr(p, '\n') + 1 : nullptr) {
        char k[16], path[1024], role[16];
        if (sscanf(p, "%15s %1023s %15s", k, path, role) == 3 && !strcmp(k, "sample") && !strcmp(role, "test")) return 1;
    }
    return 0;
}

static void r_eval(const mrun *r, hcheck *c)
{
    if (!r->w_tgt) { c->v = H_NA; snprintf(c->msg, sizeof c->msg, "w_tgt = 0: eval is legitimately empty"); return; }
    const int every = mrun_cfg_int(r->cfg, "eval_every", 1000);
    const mseries *a = on(r, "eval.auc");
    if (!a || !a->n) {
        if (r->last_step >= every + 2 * (r->log_every > 0 ? r->log_every : 10) && has_test_sample(r->cfg)) {
            c->v = H_WARN, c->first = every;
            snprintf(c->msg, sizeof c->msg, "no eval row although step %d passed eval_every %d", r->last_step, every);
            snprintf(c->next, sizeof c->next, "are there test samples in the cfg (sample PATH test)?");
        } else c->v = H_NA, snprintf(c->msg, sizeof c->msg, "no eval due yet (eval_every %d) or no test sample", every);
        return;
    }
    c->v = H_OK;
    static double v[FCAP];
    static int st[FCAP];
    const int n = fin(a, v, st);
    if (!n) {   /* rows, none of them finite: the eval is broken, not OK */
        set(c, H_FAIL, a->step[0], "the eval path (eval.c): an empty test set or non-finite probabilities", "every one of %d eval AUC values is non-finite", a->n);
        return;
    }
    double best = -1;
    int bs = -1;
    for (int k = 0; k < n; k++) if (v[k] > best) best = v[k], bs = st[k];
    snprintf(c->msg, sizeof c->msg, "AUC %.4f (best %.4f at step %d)", n ? v[n - 1] : NAN, best, bs);
    ev(c, "%d eval rows", n);
    if (best - v[n - 1] > 0.05) set(c, H_WARN, st[n - 1], "overfitting or a schedule change; compare the checkpoint at the best step", "AUC fell from %.4f to %.4f", best, v[n - 1]);
    if (a->st[a->n - 1] != MS_VAL || !fp_isfinite(a->v[a->n - 1]))
        set(c, H_WARN, a->step[a->n - 1], "the eval path (eval.c): the last evaluation", "the last eval AUC (step %d) is non-finite", a->step[a->n - 1]);
}

static void r_ptrend(const mrun *r, hcheck *c)
{
    c->v = H_NA;
    snprintf(c->msg, sizeof c->msg, "no paired probe changes (q.ink_dprev) in the stream");
    static const char *const key[2][3] = {{"q.ink_dprev", "q.ink_dprev_se", "all"}, {"q.ink_d0_dprev", "q.ink_d0_dprev_se", "d0"}};
    for (int h = 0; h < 2; h++) {
        const mseries *d = on(r, key[h][0]), *s = on(r, key[h][1]);
        if (!d || !s) continue;
        if (c->v == H_NA) c->v = H_OK, snprintf(c->msg, sizeof c->msg, "the ink probe has not fallen from its best by 3 paired SE");
        double sum = 0, var = 0, best = 0, vbest = 0;
        int bstep = -1, n = 0;
        for (int i = 0; i < d->n; i++) {
            if (d->st[i] != MS_VAL) continue;
            double se = NAN;
            for (int j = 0; j < s->n; j++) if (s->step[j] == d->step[i] && s->st[j] == MS_VAL) se = s->v[j];
            if (!fp_isfinite(se)) continue;
            sum += d->v[i], var += se * se, n++;
            if (sum > best) best = sum, vbest = var, bstep = d->step[i];
            const double drop = best - sum, sd = sqrt(var - vbest);
            if (sd > 0 && drop > 3 * sd)
                set(c, H_WARN, d->step[i], "the representation's ink content: the objective's balance, the data; compare checkpoints at the best and now",
                    "ink probe (%s) fell %.4f from its best (step %d), %.1f paired SE", key[h][2], drop, bstep, drop / sd);
        }
        if (n) ev(c, "%s: sum of paired changes %+.4f over %d records (best %+.4f at step %d); ", key[h][2], sum, n, best, bstep);
    }
}

static void r_shortcuts(const mrun *r, hcheck *c)
{
    c->v = H_NA;
    snprintf(c->msg, sizeof c->msg, "no shortcut probe in the stream (ssl-d's q.*)");
    /* scroll ID (ssl-d's keys: accuracy, chance, binomial SE): the rise over the run's first record, z = (now - first) / sqrt(se_now^2 +
       se_first^2); a random-init net already separates scans a little (looks differ), so the first record is the baseline */
    {
        const mseries *a = on(r, "q.scroll_id_acc"), *b = on(r, "q.scroll_id_chance"), *s = on(r, "q.scroll_id_se");
        if (a && b && s) {
            if (c->v == H_NA) c->v = H_OK, snprintf(c->msg, sizeof c->msg, "no shortcut probe above its control");
            int st, k0 = -1;
            for (int k = 0; k < a->n && k0 < 0; k++) if (a->st[k] == MS_VAL && k < s->n && s->st[k] == MS_VAL) k0 = k;
            const double acc = hs_last(a, &st), ch = hs_last(b, nullptr), se = hs_last(s, nullptr);
            const double a0 = k0 >= 0 ? a->v[k0] : acc, s0 = k0 >= 0 ? s->v[k0] : se, sd = sqrt(se * se + s0 * s0), z = k0 >= 0 && sd > 0 && st != a->step[k0] ? (acc - a0) / sd : 0;
            ev(c, "q.scroll_id_acc %.3f (first %.3f at step %d), chance %.3f, se %.3f: rise z %.1f; ", acc, a0, k0 >= 0 ? a->step[k0] : -1, ch, se, z);
            if (z > 5) set(c, H_FAIL, st, "equalisation and look degradation (SSL.md 2)", "scroll_id_acc rose %.1f SE over its first record", z);
            else if (z > 3) set(c, H_WARN, st, "equalisation and look degradation (SSL.md 2)", "scroll_id_acc rose %.1f SE over its first record", z);
        }
    }
    /* the edge probe (position leak, SSL.md 2): judged against a MEASURED CONTROL at the same scoring margin, the untrained net's value
       (ssl-d's watch logs q.edge_margin, q.edge_ctrl, q.edge_ctrl_se). Near the box edge zero padding gives position away by architecture
       (ssl-e-2's sweep, random init, win 256, arm all: margin 32 0.801, 64 0.612, 88 0.622 +- 0.019; at 96 the bottleneck reads 0.5 only
       because each scored 32-voxel cell then holds both labels, an artefact), so neither chance nor the run's first record
       is a fair baseline there. Without a logged control the probe is evidence only, no verdict */
    {
        const mseries *a = on(r, "q.edge_auc"), *s = on(r, "q.edge_auc_se"), *cm = on(r, "q.edge_ctrl"), *cs = on(r, "q.edge_ctrl_se"), *mg = on(r, "q.edge_margin");
        if (a && s) {
            if (c->v == H_NA) c->v = H_OK, snprintf(c->msg, sizeof c->msg, "no shortcut probe above its control");
            int st;
            const double acc = hs_last(a, &st), se = hs_last(s, nullptr);
            if (cm && cs) {
                const double ctl = hs_last(cm, nullptr), cse = hs_last(cs, nullptr), sd = sqrt(se * se + cse * cse), z = sd > 0 ? (acc - ctl) / sd : 0;
                ev(c, "q.edge_auc %.3f at margin %.0f, untrained control %.3f (se %.3f): z %.1f; ", acc, mg ? hs_last(mg, nullptr) : NAN, ctl, cse, z);
                if (z > 5) set(c, H_FAIL, st, "a position leak: the edge margin of the scored tokens (SSL.md 2)", "edge_auc %.1f SE above the untrained control at the same margin", z);
                else if (z > 3) set(c, H_WARN, st, "a position leak: the edge margin of the scored tokens (SSL.md 2)", "edge_auc %.1f SE above the untrained control at the same margin", z);
            } else ev(c, "q.edge_auc %.3f (se %.3f): no measured control logged, evidence only; ", acc, se);
        }
    }
    /* Effective rank (RankMe) of the held set's embeddings (review ssl 12). Two tests, the worse verdict counts:
       - against what it can reach, q.erank_*_max = min(n, d): below 0.08 of it warns, below 0.05 fails. Measured: the desk run that
         tripped the collapse monitor at step 100 read 4.0 of 128 (0.031) on the global head; healthy runs read down to 0.167 (fix2's
         pooled bottleneck, 21.5 of 128 at steps 6100-9000; its global head 0.18-0.26, dense 0.64-0.66; glob160 0.43-0.46; the desk
         samples 0.38-0.76). The warn line sits near the geometric middle of 0.031 and 0.167, a factor 2 below the lowest healthy
         read. This also flags a run that had collapsed before its first q record;
       - against its best read so far (not the first: a rank that first rises, then falls is a fall): below half warns, below a quarter
         fails */
    const char *er[] = {"q.erank_global", "q.erank_dense", "q.erank_bb"};
    for (int i = 0; i < 3; i++) {
        const mseries *a = on(r, er[i]);
        char mk[64];
        snprintf(mk, sizeof mk, "%s_max", er[i]);
        const mseries *mx = on(r, mk);
        static double v[FCAP];
        static int st[FCAP];
        const int n = a ? fin(a, v, st) : 0;
        if (n < 1) continue;
        if (c->v == H_NA) c->v = H_OK, snprintf(c->msg, sizeof c->msg, "no shortcut or rank collapse sign");
        double best = v[0];
        int bs = st[0];
        for (int k = 1; k < n; k++) if (v[k] > best) best = v[k], bs = st[k];
        const double cap = mx ? hs_last(mx, nullptr) : NAN, ratio = cap > 0 ? v[n - 1] / cap : NAN;
        ev(c, "%s %.1f of %.0f (best %.1f at step %d); ", er[i], v[n - 1], cap, best, bs);
        if (fp_isfinite(ratio) && ratio < 0.05) set(c, H_FAIL, st[n - 1], "the embeddings' spectrum: dimensional collapse", "%s %.1f is %.3f of its reach %.0f", er[i] + 2, v[n - 1], ratio, cap);
        else if (fp_isfinite(ratio) && ratio < 0.08) set(c, H_WARN, st[n - 1], "the embeddings' spectrum: dimensional collapse", "%s %.1f is %.3f of its reach %.0f", er[i] + 2, v[n - 1], ratio, cap);
        if (n >= 2 && v[n - 1] < 0.25 * best) set(c, H_FAIL, st[n - 1], "the embeddings' spectrum: dimensional collapse", "%s fell to %.1f from its best %.1f", er[i] + 2, v[n - 1], best);
        else if (n >= 2 && v[n - 1] < 0.5 * best) set(c, H_WARN, st[n - 1], "the embeddings' spectrum: dimensional collapse", "%s fell to %.1f from its best %.1f", er[i] + 2, v[n - 1], best);
    }
}

/* the watch's act record: thresholds in health_rules' text */
static void r_act(const mrun *r, hcheck *c)
{
    c->v = H_NA;
    snprintf(c->msg, sizeof c->msg, "no act record in the stream (the watch's activation statistics)");
    typedef struct { const char *key; int below; double warn, fail; const char *what; } th;
    static const th T[] = {
        {"act.rms_x_max", 0, 3, 5, "activation RMS against a random initialisation (scale growth)"},
        {"act.d0a_pos", 1, 0.15, 0.08, "d_0a's ReLU-active share (the fine-tune gradient's gate)"},
        {"act.erank_bb_x", 1, 0.5, -1, "the bottleneck's effective rank against a random initialisation"},
        {"act.erank_d3_x", 1, 0.5, -1, "d_3b's effective rank against a random initialisation"},
    };
    static double v[FCAP];
    static int st[FCAP];
    for (size_t t = 0; t < sizeof T / sizeof *T; t++) {
        const mseries *a = on(r, T[t].key);
        const int n = a ? fin(a, v, st) : 0;
        if (!n) continue;
        if (c->v == H_NA) c->v = H_OK, snprintf(c->msg, sizeof c->msg, "activation scale, d_0a and rank within their bands");
        ev(c, "%s %.3g (first %.3g); ", T[t].key, v[n - 1], v[0]);
        for (int i = 0; i < n; i++) {
            const int w = T[t].below ? v[i] < T[t].warn : v[i] > T[t].warn, f = T[t].fail >= 0 && (T[t].below ? v[i] < T[t].fail : v[i] > T[t].fail);
            if (f) { set(c, H_FAIL, st[i], "docs/SSL.md 6: the pretraining's backbone health; fine-tunes from it need init_restd or a decoder re-init", "%s %.3g: %s", T[t].key, v[i], T[t].what); break; }
            if (w) set(c, H_WARN, st[i], "docs/SSL.md 6: the pretraining's backbone health", "%s %.3g: %s", T[t].key, v[i], T[t].what);
        }
    }
}

typedef void (*rulefn)(const mrun *, hcheck *);
static const rulefn fns[] = {r_state, r_nonfinite, r_gaps, r_dead, r_consistency, r_trend, r_collapse, r_usage, r_teach, r_hold, r_hstep, r_tokens, r_balancer, r_loader, r_throughput, r_memory, r_fp4, r_eval, r_ptrend, r_shortcuts, r_act};
static_assert(sizeof fns / sizeof *fns == sizeof health_rules / sizeof *health_rules, "one function per rule");

int health_eval(const mrun *r, hcheck *out)
{
    int worst = H_NA;
    for (int i = 0; i < health_nrules; i++) {
        hcheck *c = &out[i];
        memset(c, 0, sizeof *c);
        c->id = health_rules[i].id;
        c->v = H_NA;
        c->first = -1;
        fns[i](r, c);
        if (c->v > worst) worst = c->v;
    }
    return worst;
}

/* ---------------- output ---------------- */
static const char *state(const mrun *r, const hcheck *c)
{
    if (r->legacy) return "legacy";
    if (r->ended) return r->end_status ? "failed" : "ended";
    return c[0].v == H_FAIL ? "gone" : c[0].v == H_WARN ? "stalled" : "running";
}
static void jesc(FILE *f, const char *s)
{
    fputc('"', f);
    for (; s && *s; s++) {
        if (*s == '"' || *s == '\\') fputc('\\', f);
        if ((unsigned char)*s < 32) continue;
        fputc(*s, f);
    }
    fputc('"', f);
}
static void num(FILE *f, double v) { if (fp_isfinite(v)) fprintf(f, "%.4g", v); else fputs("\"nan\"", f); }

/* the keys a reader wants first: losses with start / best / now, then speed, loader, memory, collapse monitors */
static const char *const snap[] = {"loss.tgt", "loss.dino", "loss.ibot", "loss.mgm", "time.step_s", "thru.mvox_s", "loader.wait_share",
                                   "loader.ssl_wait_share", "dev.mem_free_gb", "mon.emb_std", "mon.agree", "mon.koleo_nn", "eval.auc"};
enum { NSNAP = sizeof snap / sizeof *snap };
/* median of the first / last 5 finite rows and the best 5-row median (min) of a series */
static void levels(const mseries *s, double *first, double *best, double *now)
{
    static double v[FCAP];
    const int n = fin(s, v, nullptr);
    *first = *best = *now = NAN;
    if (!n) return;
    const int K = n >= 10 ? 5 : n >= 3 ? n / 3 : 1;   /* short runs: thirds, so first and now are different rows */
    *first = med_of(v, 0, K), *now = med_of(v, n - K, n), *best = INFINITY;
    for (int k = 0; k + K <= n; k++) *best = fmin(*best, med_of(v, k, k + K));
}

static void out_json(FILE *f, const mrun *r, const hcheck *c, int worst)
{
    fprintf(f, "{\"run\":");
    jesc(f, r->dir);
    fprintf(f, ",\"verdict\":\"%s\",\"state\":\"%s\",\"step\":%d,\"of\":%d,\"age_s\":%.0f", health_vname(worst < H_OK ? H_OK : worst), state(r, c), r->last_step, r->steps, r->age);
    fprintf(f, ",\"switches\":{\"w_sd\":%d,\"w_mgm\":%d,\"w_tgt\":%d},\"git\":", r->w_sd, r->w_mgm, r->w_tgt);
    jesc(f, r->git ? r->git : "");
    fprintf(f, ",\"mcc\":");
    jesc(f, r->mcc ? r->mcc : "");
    fprintf(f, ",\"now\":{");
    int k = 0;
    for (int i = 0; i < NSNAP; i++) {
        const mseries *s = on(r, snap[i]);
        if (!s) continue;
        double a, b, n;
        levels(s, &a, &b, &n);
        if (!fp_isfinite(n)) continue;
        fprintf(f, "%s\"%s\":", k++ ? "," : "", snap[i]);
        if (!strncmp(snap[i], "loss.", 5)) { fputs("{\"first\":", f); num(f, a); fputs(",\"best\":", f); num(f, b); fputs(",\"now\":", f); num(f, n); fputc('}', f); }
        else num(f, n);
    }
    fprintf(f, "},\"problems\":[");
    k = 0;
    for (int i = 0; i < health_nrules; i++) {
        if (c[i].v < H_WARN) continue;
        fprintf(f, "%s{\"id\":\"%s\",\"v\":\"%s\",\"first\":%d,\"why\":", k++ ? "," : "", c[i].id, health_vname(c[i].v), c[i].first);
        jesc(f, c[i].msg);
        fprintf(f, ",\"evidence\":");
        jesc(f, c[i].ev);
        fprintf(f, ",\"next\":");
        jesc(f, c[i].next);
        fputc('}', f);
    }
    fprintf(f, "],\"ok\":[");
    k = 0;
    for (int i = 0; i < health_nrules; i++) if (c[i].v == H_OK) fprintf(f, "%s\"%s\"", k++ ? "," : "", c[i].id);
    fprintf(f, "],\"na\":{");
    k = 0;
    for (int i = 0; i < health_nrules; i++) if (c[i].v == H_NA) { fprintf(f, "%s\"%s\":", k++ ? "," : "", c[i].id); jesc(f, c[i].msg); }
    /* the metrics that are legitimately empty, by reason (counts: the schema in metrics.jsonl lists them) */
    fprintf(f, "},\"empty_by_design\":{");
    const char *seen[32];
    int ns = 0;
    for (int i = 0; i < r->ns; i++) {
        const char *na = r->s[i].na;
        if (!na) continue;
        int j = 0;
        while (j < ns && strcmp(seen[j], na)) j++;
        if (j < ns || ns == 32) continue;
        seen[ns++] = na;
        int cnt = 0;
        for (int q = 0; q < r->ns; q++) cnt += r->s[q].na && !strcmp(r->s[q].na, na);
        fprintf(f, "%s", ns > 1 ? "," : "");
        jesc(f, na);
        fprintf(f, ":%d", cnt);
    }
    fprintf(f, "}");
    if (r->bad_lines) fprintf(f, ",\"unparsed_lines\":%d", r->bad_lines);
    fprintf(f, "}\n");
}

static void out_text(FILE *f, const mrun *r, const hcheck *c, int worst)
{
    fprintf(f, "run %s: step %d of %d, %s%s, last record %.0f s ago\n", r->dir, r->last_step, r->steps, state(r, c), r->legacy ? " (TSV logs, no metrics.jsonl)" : "", r->age);
    fprintf(f, "  w_sd %d w_mgm %d w_tgt %d   ultra %s   mcc %s\n", r->w_sd, r->w_mgm, r->w_tgt, r->git ? r->git : "?", r->mcc ? r->mcc : "?");
    for (int pass = H_FAIL; pass >= H_WARN; pass--)
        for (int i = 0; i < health_nrules; i++) {
            if (c[i].v != pass) continue;
            fprintf(f, "%-4s %-13s", pass == H_FAIL ? "FAIL" : "WARN", c[i].id);
            if (c[i].first >= 0) fprintf(f, " @%-6d", c[i].first);
            else fprintf(f, " %-7s", "");
            fprintf(f, " %s\n", c[i].msg);
            if (c[i].ev[0]) fprintf(f, "                          evidence: %s\n", c[i].ev);
            if (c[i].next[0]) fprintf(f, "                          look at:  %s\n", c[i].next);
        }
    fprintf(f, "ok  ");
    for (int i = 0; i < health_nrules; i++) if (c[i].v == H_OK) fprintf(f, " %s", c[i].id);
    fprintf(f, "\nn/a ");
    for (int i = 0; i < health_nrules; i++) if (c[i].v == H_NA) fprintf(f, " %s (%s)", c[i].id, c[i].msg);
    fprintf(f, "\nnow ");
    for (int i = 0; i < NSNAP; i++) {
        const mseries *s = on(r, snap[i]);
        if (!s) continue;
        double a, b, n;
        levels(s, &a, &b, &n);
        if (!fp_isfinite(n)) continue;
        if (!strncmp(snap[i], "loss.", 5)) fprintf(f, " %s %.3g->%.3g (best %.3g)", snap[i] + 5, a, n, b);
        else fprintf(f, " %s %.3g", snap[i], n);
    }
    fprintf(f, "\nverdict: %s\n", worst == H_FAIL ? "FAIL" : worst == H_WARN ? "WARN" : "OK");
}

static int cmd_health(int argc, char **argv)
{
    const char *dir = nullptr;
    int js = 0, rules = 0;
    double follow = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--json")) js = 1;
        else if (!strcmp(argv[i], "--rules")) rules = 1;
        else if (!strcmp(argv[i], "--follow") && i + 1 < argc) follow = atof(argv[++i]);
        else if (argv[i][0] != '-' && !dir) dir = argv[i];
        else goto usage;
    }
    if (rules) {
        for (int i = 0; i < health_nrules; i++) printf("%-13s %s\n", health_rules[i].id, health_rules[i].doc);
        return 0;
    }
    if (!dir || follow < 0) goto usage;
    hcheck c[64];
    int prev[64], first = 1;
    for (;;) {
        mrun *r = mrun_load(dir);
        if (!r) return 2;
        const int worst = health_eval(r, c);
        if (!follow) {
            if (js) out_json(stdout, r, c, worst);
            else out_text(stdout, r, c, worst);
            mrun_free(r);
            return worst == H_FAIL;
        }
        /* tail mode: the whole report once, then a line per change of a verdict, until the run ends */
        char ts[32];
        const time_t now = time(nullptr);
        strftime(ts, sizeof ts, "%H:%M:%S", localtime(&now));
        if (first) { if (js) out_json(stdout, r, c, worst); else out_text(stdout, r, c, worst); }
        else
            for (int i = 0; i < health_nrules; i++)
                if (c[i].v != prev[i]) {
                    if (js) {
                        printf("{\"t\":\"%s\",\"step\":%d,\"id\":\"%s\",\"from\":\"%s\",\"to\":\"%s\",\"why\":", ts, r->last_step, c[i].id, health_vname(prev[i]), health_vname(c[i].v));
                        jesc(stdout, c[i].msg);
                        printf("}\n");
                    } else printf("%s step %d %s: %s -> %s: %s\n", ts, r->last_step, c[i].id, health_vname(prev[i]), health_vname(c[i].v), c[i].msg);
                }
        fflush(stdout);
        for (int i = 0; i < health_nrules; i++) prev[i] = c[i].v;
        first = 0;
        const int done = r->ended || r->legacy;
        mrun_free(r);
        if (done) return worst == H_FAIL;
        struct timespec d = {(time_t)follow, (long)((follow - (time_t)follow) * 1e9)};
        nanosleep(&d, nullptr);
    }
usage:
    fprintf(stderr, "usage: ultra health RUN_DIR [--json] [--follow SECONDS]   |   ultra health --rules\n"
                    "  exit 0: ok or warnings; 1: a check failed; 2: unreadable\n");
    return 2;
}
ULTRA_CMD(health, cmd_health, "health RUN_DIR [--json] [--follow S] | --rules: verdicts over a run's metrics (exit 1 on fail)");

/* ---------------- test: synthetic streams, one per failure, each must fire its rule; a healthy stream fires none ---------------- */
#include "mon.h"
#include "cfg.h"
#include <ftw.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/wait.h>

/* what a synthetic run does wrong (0: nothing) */
typedef struct {
    int w_sd, w_mgm, w_tgt, gpu, steps;
    int end;               /* 0 end status 0, 1 end status 3, 2 no end (pid = a dead process), 3 no end, stale file (pid alive), 4 live (no end, fresh) */
    int nan_at;            /* loss.mgm NaN at this step */
    int skip_at;           /* skip.step 1 at this step (a skipped optimiser step: every loss finite) */
    int gap;               /* grad.raw.dense left out of the mon rows */
    int mgm0;              /* mon.loss.mgm always 0 (the mgm1 case) */
    int dino3;             /* mon.loss.dino 3x loss.dino */
    int diverge, flat, chance;   /* loss.mgm rises / never falls / stays at log 16 */
    int ptrend;            /* the ink probe's paired changes: 1 a steady fall after read 3, 2 alternating noise */
    int edge;              /* the edge probe: 1 rising, no control; 2 a leak over the control at margin 96; 3 at the control */
    int bal;               /* the combined RMS after the balancer: 1 out of band from read 4 on, 2 one isolated spike */
    int tokens;            /* 1 empty tokens at read 4; 2 a steady 3 % near-duplicate KoLeo share from read 3, rows derived (no koleo_n);
                              3 the same with koleo_n logged (6 of 150 rows: 4 %) */
    int norel;             /* heads without r: 1 seven steps of read 5, 2 every step from read 3 */
    int upto;              /* the stream stops at this step (a live run), the cfg still saying steps; 0: steps */
    int hold;              /* the guard holds the global head: 1 recovering (sslhold: 0.9994 falling 0.0055 a read, reads 2-9 of a 3,000-step
                              run), 2 stuck at 1.0000 from read 2; 3 / 4: 2 / 1 with the guard's release probe (one free read after every
                              SSL_UN_READS held reads), which must count as one hold */
    int teach;             /* targets teach nothing: 1 collapsed teacher (counters and trip bit logged), 2 only the last two reads, 3 no counters;
                              4 the learnable real-size case (targets 0.876, loss 1.002 of log K), 5 targets 0.90 (pins the 0.936 threshold of
                              SSL_UN_T 0.064; it failed under the old 0.11): neither may fire */
    int emb, ent, agree, trip;   /* emb_std 1 falls to 0.05 / heads for 0.1 (2); ent_g: 1 share 0.4 from 20,000 samples, 2 the desk run's
                                    1.55 of 5.30 nats from 200 samples (no variance logged), 3 the same with the surprisal variance; agreement 0.97;
                                    a trip event */
    int raw0;              /* grad.raw.mgm 0 at one row */
    double wait;           /* loader.ssl_wait_share */
    int bad;               /* 20% of draws bad */
    double slow;           /* step time x this in the last quarter */
    double mem;            /* dev.mem_free_gb at the end (start 4); leak: falls linearly */
    int fp4;               /* 1 non-finite block, 2 dead activations, 3 zero share rise, 4 big update, 5 frozen after step 1, 6 frozen at step 1 only */
    int eval;              /* 1 AUC falls, 2 no eval rows, 3 every AUC non-finite, 4 no eval rows and no test sample in the cfg */
    double sid_z;          /* scroll-ID probe z (q.*), 0 none */
    int erank;             /* effective rank halves */
    int act;               /* act records: 1 healthy, 2 RMS grows to x6, 3 rank ratio falls to 0.3, 4 d_0a active falls to 0.05 */
} synth;

static uint64_t hz(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull, z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static double hn(uint64_t *s) { double a = 0; for (int i = 0; i < 4; i++) a += (hz(s) >> 11) * 0x1p-53; return (a - 2) * 1.732; }   /* ~N(0, 1) */

static int dead_pid(void)
{
    const pid_t p = fork();
    if (!p) _exit(0);
    waitpid(p, nullptr, 0);
    return (int)p;
}

/* the run directory dir with a synthetic stream written through mon.h */
static void synth_run(const char *dir, const synth *x)
{
    mkdir(dir, 0777);
    char t[512];
    snprintf(t, sizeof t, "steps %d\nlog_every 10\neval_every 100\nintro_every 100\nw_sd %d\nw_mgm %d\nw_tgt %d\n%s", x->steps, x->w_sd, x->w_mgm, x->w_tgt,
             !x->w_tgt ? "" : x->eval == 4 ? "sample /nowhere/a.zarr train\n" : "sample /nowhere/a.zarr train\nsample /nowhere/b.zarr test\n");
    /* cfg_parse refuses keys the parser of this tree does not know: the text goes into the manifest as it is */
    cfg c = {.text = t, .intro_every = 100};
    char *argv[] = {(char *)"ultra", (char *)"train", nullptr};
    mon *m = mon_open(dir, &c, 0, nullptr, x->gpu, 2, argv);
    mon_def_train(m, x->w_sd ? 3 : 0, x->w_mgm, x->w_tgt, x->gpu);
    static const char *const q[] = {"scroll_id_acc", "scroll_id_chance", "scroll_id_se", "erank_global", "erank_global_max"};
    mon_defn(m, "q", "q.", q, 5, "1", "ssl-d's probes (test)", nullptr);
    static const char *const qe[] = {"edge_auc", "edge_auc_se", "edge_ctrl", "edge_ctrl_se", "edge_margin"};
    if (x->edge) mon_defn(m, "q", "q.", qe, x->edge == 1 ? 2 : 5, "1", "the edge probe (test)", nullptr);
    static const char *const ak[] = {"rms_x_max", "d0a_pos", "erank_bb_x", "erank_d3_x"};
    if (x->act) mon_defn(m, "act", "act.", ak, 4, "1", "the watch's activation statistics (test)", nullptr);
    if (x->ptrend) {
        mon_def_first(m, "probe", "q.ink_dprev", "1", "paired change of the ink probe against the previous record (test)", nullptr, "no previous record");
        mon_def_first(m, "probe", "q.ink_dprev_se", "1", "its SE (test)", nullptr, "no previous record");
    }
    mon_schema(m);
    uint64_t z = 42;
    const char *nm[4] = {"e0a", "e5a", "r1a", "head"};
    for (int s = 10; s <= (x->upto ? x->upto : x->steps); s += 10) {
        const double u = s / (double)x->steps, late = u > 0.75;
        double mgm = 2.0 * exp(-3 * u) + 0.8 + 0.03 * hn(&z);
        if (x->diverge) mgm = 2.0 + 3 * u * u + 0.03 * hn(&z);
        if (x->flat) mgm = 2.2 + 0.03 * hn(&z);
        if (x->chance) mgm = 2.80 + 0.01 * hn(&z);
        const double dino = 6 * exp(-2 * u) + 2 + 0.05 * hn(&z), ibot = 7 * exp(-2 * u) + 3 + 0.05 * hn(&z), tgt = 0.6 * exp(-2 * u) + 0.2 + 0.01 * hn(&z);
        mon_put(m, "step", "loss.tgt", tgt);
        mon_put(m, "step", "loss.dino", dino), mon_put(m, "step", "loss.ibot", ibot);
        mon_put(m, "step", "loss.mgm", s == x->nan_at ? NAN : mgm);
        const double sps = (1.0 + 0.05 * hn(&z)) * (late && x->slow ? x->slow : 1);
        mon_put(m, "step", "time.step_s", sps), mon_put(m, "step", "thru.mvox_s", 50 / sps);
        mon_put(m, "step", "loader.wait_share", 0.03), mon_put(m, "step", "loader.ssl_wait_share", (x->wait > 0 ? x->wait : 0.05) + 0.01 * hn(&z));
        mon_put(m, "step", "loader.bad_draws", x->bad ? 2 : 0), mon_put(m, "step", "ssl.places", 1), mon_put(m, "step", "ssl.arenas", 3);
        mon_put(m, "step", "count.mgm_vox", 4e6 + 1e5 * hn(&z)), mon_put(m, "step", "count.ibot_rows", 1800 + 50 * hn(&z));
        mon_put(m, "step", "count.dino_pairs", 18), mon_put(m, "step", "count.koleo_tok", 2);
        mon_put(m, "step", "nonfinite.tgt", 0), mon_put(m, "step", "skip.heads", 0), mon_put(m, "step", "skip.step", s == x->skip_at ? 1 : 0);
        mon_put(m, "step", "d3.spread_s", 0.8 + 0.01 * hn(&z)), mon_put(m, "step", "d3.rms_s", 1.1 + 0.01 * hn(&z));
        mon_put(m, "step", "d3.spread_t", 0.7 + 0.01 * hn(&z)), mon_put(m, "step", "d3.rms_t", 1.0 + 0.01 * hn(&z));
        mon_put(m, "step", "dev.mem_free_gb", x->mem > 0 ? 4 - (4 - x->mem) * u : 4), mon_put(m, "step", "dev.mem_total_gb", 16);
        mon_put(m, "step", "opt.eta", 1e-3 * (1 + 1e-4 * s)), mon_put(m, "step", "opt.kappa", 0.5), mon_put(m, "step", "opt.cool", 1);   /* no draws */
        mon_put(m, "step", "dev.ms.fwd", 300 + 5 * hn(&z)), mon_put(m, "step", "dev.ms.bwd", 400 + 5 * hn(&z)), mon_put(m, "step", "dev.ms.wgrad", 200 + 5 * hn(&z)), mon_put(m, "step", "dev.ms.other", 50 + hn(&z));
        mon_row(m, "step", s);
        if (s % 100 == 0) {   /* the monitors */
            double emb = 0.9 + 0.02 * hn(&z);
            if (x->emb == 1) emb = 1 - 0.95 * u;
            if (x->emb == 2) emb = late ? 0.35 - 0.6 * (u - 0.75) : 0.9 - 0.7 * u;
            mon_put(m, "mon", "mon.emb_std", emb);
            const double eg = x->ent == 4 ? 0 : x->ent >= 2 ? 1.55 + 0.01 * hn(&z) : (x->ent ? 0.4 : 0.85) * 8.3 + 0.01 * hn(&z);
            mon_put(m, "mon", "mon.ent_g", eg + 0.3), mon_put(m, "mon", "mon.ent_g_t", eg);   /* the rule judges the targets' usage */
            if (x->ent == 4) mon_put(m, "mon", "mon.ent_g_max", log(2.0)), mon_put(m, "mon", "mon.n_g", 2);   /* 'enttiny': 2 samples a read, both on one prototype */
            else if (x->ent >= 2) mon_put(m, "mon", "mon.ent_g_max", log(200.0)), mon_put(m, "mon", "mon.n_g", 200);
            else mon_put(m, "mon", "mon.ent_g_max", 8.3), mon_put(m, "mon", "mon.n_g", 20000);
            mon_put(m, "mon", "mon.n_d", 2e5);
            const double ed = 0.8 * 9 + 0.01 * hn(&z);
            mon_put(m, "mon", "mon.ent_d", ed), mon_put(m, "mon", "mon.ent_d_t", ed), mon_put(m, "mon", "mon.ent_d_max", 9);
            /* targets' information (ssl-c's sslunin numbers): healthy targets 0.75 / loss 0.83 of log K; a collapsed teacher 0.997 / 1.0
               from its second read; 'teachwarn' collapses only at the last two reads; 'teachcalc' logs no counters (health counts) */
            const int rd = s / 100;   /* 1, 2, ... */
            const int bad = (x->teach == 1 || x->teach == 3) ? rd >= 2 : x->teach == 2 ? s > x->steps - 200 : x->teach == 6 ? rd >= 2 && rd <= 6 : 0;
            static int un;
            if (s == 100) un = 0;
            un = bad ? un + 1 : 0;
            const double kg = 4096, kd = 8192;
            mon_put(m, "mon", "mon.k_g", kg), mon_put(m, "mon", "mon.k_d", kd);
            /* hold 3 / 4: the guard's release probe, one free read after every SSL_UN_READS held reads (reads 2-4 held, 5 free, 6-8 held, ...) */
            const int probe = (x->hold == 3 || x->hold == 4) && rd >= 2 && (rd - 2) % (SSL_UN_READS + 1) == SSL_UN_READS;
            const int held = ((x->hold == 1 || x->hold == 4) && rd >= 2 && rd <= 9 && !probe) || ((x->hold == 2 || x->hold == 3) && rd >= 2 && !probe);
            const int opens = (x->hold == 3 || x->hold == 4) && rd >= 2 && (rd - 2) % (SSL_UN_READS + 1) == SSL_UN_READS - 1;   /* the read before the probe */
            mon_put(m, "mon", "mon.held_g", held ? 100 : 0), mon_put(m, "mon", "mon.held_d", 0);
            mon_put(m, "mon", "mon.probe_g", opens), mon_put(m, "mon", "mon.probe_d", 0);
            /* norel: 1 a few steps of one read without r; 2 no r at all from read 3 on */
            /* tokens: 1 a few empty tokens in read 4; 2 3 % near-duplicate KoLeo rows from read 3 (2 tokens a step: 200 rows a read) */
            mon_put(m, "mon", "mon.tok_empty", x->tokens == 1 && rd == 4 ? 3 : 0);
            mon_put(m, "mon", "mon.koleo_clip", x->tokens >= 2 ? (rd >= 3 ? 6 : 0) : rd == 2 ? 1 : 0);   /* one clipped row in one read: below the persistence count, ok */
            if (x->tokens != 2) mon_put(m, "mon", "mon.koleo_n", x->tokens == 3 ? 150 : 200);   /* 2: not logged (an older ssl_head): rows derived */
            if (rd > 1) mon_put(m, "mon", "mon.teacher_cos", 0.99 + 0.001 * hn(&z));   /* none at the first read: mon_def_first */
            mon_put(m, "mon", "mon.r_backbone", 1e-3 * (1 + 0.1 * hn(&z)));
            mon_put(m, "mon", "mon.cen_mean", 0.1 + 1e-4 * s), mon_put(m, "mon", "mon.cen_std", 0.02 + 1e-5 * s), mon_put(m, "mon", "mon.cen_drift", 0.005 + 1e-6 * s);   /* no draws: the stream's random sequence stays as the rules were tuned on */
            mon_put(m, "mon", "mon.norel", x->norel == 1 && rd == 5 ? 7 : x->norel == 2 && rd >= 3 ? 100 : 0);
            if (held || probe) mon_put(m, "mon", "mon.tent_g", (x->hold == 1 || x->hold == 4 ? 0.9994 - 0.0055 * (rd - 2) : 1.0) * log(kg));
            else mon_put(m, "mon", "mon.tent_g", (x->teach == 6 && bad ? 0.968 - 0.005 * (rd - 1) : bad ? 0.9975 : x->teach == 4 ? 0.876 : x->teach == 5 ? 0.90 : 0.75 + 0.01 * hn(&z)) * log(kg)), mon_put(m, "mon", "mon.tent_d", (0.7 + 0.01 * hn(&z)) * log(kd));
            if (x->teach != 3) mon_put(m, "mon", "mon.un_g", un), mon_put(m, "mon", "mon.un_d", 0);
            mon_put(m, "mon", "mon.agree", x->agree ? 0.97 : 0.2 + 0.3 * u + 0.01 * hn(&z)), mon_put(m, "mon", "mon.koleo_nn", 0.5 + 0.01 * hn(&z));
            mon_put(m, "mon", "grad.raw.global", 1e-3 * (1 + 0.1 * hn(&z)));
            mon_put(m, "mon", "grad.scale.global", 1e3), mon_put(m, "mon", "grad.scale.dense", 5e2), mon_put(m, "mon", "grad.scale.mgm", 2e3);
            /* after the balancer: 1 a run of reads at 2.0 from read 4; 2 a single spike of 3.52 (glob160b step 3000) at read 6 */
            mon_put(m, "mon", "grad.after.global", x->bal == 1 && rd >= 4 ? 2.0 : x->bal == 2 && rd == 6 ? 3.52 : 1 + 0.05 * hn(&z)), mon_put(m, "mon", "grad.after.dense", 1 + 0.05 * hn(&z)), mon_put(m, "mon", "grad.after.mgm", 1 + 0.05 * hn(&z));
            if (!x->gap) mon_put(m, "mon", "grad.raw.dense", 2e-3 * (1 + 0.1 * hn(&z)));
            mon_put(m, "mon", "grad.raw.mgm", x->raw0 && s == 200 ? 0 : 5e-4 * (1 + 0.1 * hn(&z)));
            mon_put(m, "mon", "mon.loss.dino", (x->teach && bad) || x->teach >= 4 ? 1.002 * log(kg) : (x->dino3 ? 3 : 1) * dino), mon_put(m, "mon", "mon.loss.koleo", -1 + 0.01 * hn(&z)), mon_put(m, "mon", "mon.loss.ibot", ibot);
            mon_put(m, "mon", "mon.loss.mgm", x->mgm0 ? 0 : mgm), mon_put(m, "mon", "mon.trip", x->teach == 1 && un >= 3 ? 16 : 0), mon_put(m, "mon", "mon.trip_raw", x->teach == 1 && un >= 3 ? 16 : 0);
            if (x->ent != 2) mon_put(m, "mon", "mon.ent_g_v", x->ent == 4 ? 0 : x->ent == 3 ? 1.2 : 0.8);
            if (x->ent != 2) mon_put(m, "mon", "mon.ent_g_tv", x->ent == 4 ? 0 : x->ent == 3 ? 1.2 : 0.8);   /* 'entfew': not logged (an older ssl_head): the bound */
            mon_put(m, "mon", "mon.ent_d_tv", 1.0);
            mon_put(m, "mon", "mon.ent_d_v", 1.0);
            mon_row(m, "mon", s);
            if (x->trip && s == x->steps / 2) mon_event(m, s, "trip", "collapse monitor bits 0x1");
            /* introspection: 4 convs */
            double f[INTRO_NF][4];
            for (int i = 0; i < 4; i++) {
                const double a[INTRO_NF] = {1.2, 0.12, 0.02, 0.05, 0, 1e-5, 0.6, 0.02, 0.05, 0, 20, 1e-3, 2e-3};
                for (int k = 0; k < INTRO_NF; k++) f[k][i] = a[k] * (1 + 0.05 * hn(&z));
                f[4][i] = f[9][i] = 0;
            }
            if (s == 100 && x->fp4 == 6) f[5][2] = 0, f[11][2] = 0, f[12][2] = 0;   /* at step 100 too: the first record is step 100, not 1 */
            if (late || s == x->steps) {
                if (x->fp4 == 1) f[4][1] = 3;
                if (x->fp4 == 2) f[0][1] = 0;
                if (x->fp4 == 3) f[1][1] = 0.9;
                if (x->fp4 == 4) f[12][1] = 0.3;
                if (x->fp4 == 5) f[12][2] = 0;
            }
            mon_arr_begin(m, "intro", nm, 4);
            for (int k = 0; k < INTRO_NF; k++) mon_arr(m, "intro", intro_field[k], f[k], 4);
            mon_put(m, "intro", "intro.w_norm", 40), mon_put(m, "intro", "intro.g_norm", 2e-3 * (1 + 0.1 * hn(&z))), mon_put(m, "intro", "intro.upd_ratio", 1e-3 * (1 + 0.1 * hn(&z)));
            mon_row(m, "intro", s);
            if (x->w_tgt && x->eval != 2 && x->eval != 4) {
                const double auc = x->eval == 3 ? NAN : x->eval == 1 ? 0.9 - 0.2 * u : 0.7 + 0.2 * u;
                mon_put(m, "eval", "eval.auc", auc), mon_put(m, "eval", "eval.ap", auc - 0.1), mon_put(m, "eval", "eval.ink_vox", 1e5), mon_put(m, "eval", "eval.papyrus_vox", 1e6);
                mon_put(m, "eval", "eval.void_mass", 0.01), mon_put(m, "eval", "eval.void_mean", 0.01);
                mon_put(m, "eval", "eval.pfrac", auc - 0.3), mon_put(m, "eval", "eval.ce", 0.3 + 0.01 * hn(&z)), mon_put(m, "eval", "eval.auc_tile", auc + 0.01);
                mon_row(m, "eval", s);
            }
            if (x->act) {   /* healthy: g256p10-like values; each fault moves one of them over the run */
                mon_put(m, "act", "act.rms_x_max", x->act == 2 ? 1 + 5 * u : 1.1 + 0.05 * hn(&z));
                mon_put(m, "act", "act.d0a_pos", x->act == 4 ? 0.3 - 0.25 * u : 0.3 + 0.01 * hn(&z));
                mon_put(m, "act", "act.erank_bb_x", x->act == 3 ? 1 - 0.7 * u : 0.9 + 0.02 * hn(&z));
                mon_put(m, "act", "act.erank_d3_x", 0.9 + 0.02 * hn(&z));
                mon_row(m, "act", s);
            }
            if (x->sid_z > 0 || x->erank) {
                mon_put(m, "q", "q.scroll_id_acc", 0.30 + (u - 0.1) / 0.9 * (x->sid_z > 0 ? x->sid_z : 0.5) * 0.02 * sqrt(2.0)), mon_put(m, "q", "q.scroll_id_chance", 0.25), mon_put(m, "q", "q.scroll_id_se", 0.02);
                /* erank 1: 100 -> 40 of 256 (a fall to 0.4 of its best: warn); 2: 6 of 256 from the first record on (0.023: fail); 3: a rise
                   to 120, then a fall to 20 (a sixth of its best: fail) */
                mon_put(m, "q", "q.erank_global", x->erank == 1 ? 100 - 60 * u : x->erank == 2 ? 6 + 0.1 * hn(&z) : x->erank == 3 ? (u < 0.5 ? 100 + 40 * u : 140 - 240 * (u - 0.5)) : 100 + hn(&z));
                mon_put(m, "q", "q.erank_global_max", 256);
                /* edge: 1 glob160b's rise near the box edge (0.868 -> 0.885, se 0.002) with no control logged: evidence only; 2 at margin 88
                   with the untrained control 0.622 +- 0.019 (ssl-e-2) and the probe at 0.80: a leak; 3 the same probe at 0.63: no leak */
                if (x->edge == 1) mon_put(m, "q", "q.edge_auc", 0.868 + 0.017 * u), mon_put(m, "q", "q.edge_auc_se", 0.002);
                if (x->edge >= 2) {
                    mon_put(m, "q", "q.edge_auc", x->edge == 2 ? 0.80 : 0.63), mon_put(m, "q", "q.edge_auc_se", 0.019);
                    mon_put(m, "q", "q.edge_ctrl", 0.622), mon_put(m, "q", "q.edge_ctrl_se", 0.019), mon_put(m, "q", "q.edge_margin", 88);
                }
                mon_row(m, "q", s);
                /* the ink probe's paired changes: 1 a steady fall of 0.006 a record against an SE of 0.004 (glob160b-like, but steady);
                   2 the same SE with changes of alternating sign: noise */
                if (x->ptrend) {
                    if (s > 100) mon_put(m, "probe", "q.ink_dprev", x->ptrend == 1 ? (rd <= 3 ? 0.01 : -0.006) : (rd % 2 ? 0.005 : -0.005)), mon_put(m, "probe", "q.ink_dprev_se", 0.004);
                    mon_row(m, "probe", s);
                }
            }
        }
    }
    if (x->end == 0) mon_end(m, x->steps, 0, "finished");
    if (x->end == 1) mon_end(m, x->steps, 3, "collapse monitor tripped");
    if (x->end >= 2) { m = (mon_end(m, 0, 0, ""), m); }
    mon_close(m);
    char p[512];
    snprintf(p, sizeof p, "%s/metrics.jsonl", dir);
    if (x->end >= 2) {   /* take the end record off again, and rewrite pid / age */
        FILE *f = fopen(p, "r");
        fseek(f, 0, SEEK_END);
        const long n = ftell(f);
        char *b = malloc((size_t)n + 1);
        rewind(f);
        b[fread(b, 1, (size_t)n, f)] = 0;
        fclose(f);
        char *e = strstr(b, "{\"kind\":\"event\",\"step\":0,");
        if (e) *e = 0;
        char *pp = strstr(b, "\"pid\":");
        if (pp) {
            char num[16];
            snprintf(num, sizeof num, "%-8d", x->end == 2 ? dead_pid() : (int)getpid());   /* same width: the rest of the line keeps its place */
            const char *d0 = pp + 6;
            const size_t w = strspn(d0, "0123456789");
            memmove(pp + 6 + 8, d0 + w, strlen(d0 + w) + 1);
            memcpy(pp + 6, num, 8);
        }
        f = fopen(p, "w");
        fputs(b, f);
        fclose(f);
        free(b);
        if (x->end == 3) { struct timeval tv[2]; gettimeofday(&tv[0], nullptr); tv[0].tv_sec -= 7200; tv[1] = tv[0]; utimes(p, tv); }
    }
}

static int rmcb(const char *p, const struct stat *, int, struct FTW *) { return remove(p); }
/* the verdicts of one synthetic run; prints the rules that fired */
static int synth_eval(const char *root, const char *name, const synth *x, hcheck *c)
{
    char d[512];
    snprintf(d, sizeof d, "%s/%s", root, name);
    synth_run(d, x);
    mrun *r = mrun_load(d);
    if (!r) return -2;
    const int w = health_eval(r, c);
    mrun_free(r);
    return w;
}
static int vof(const hcheck *c, const char *id) { for (int i = 0; i < health_nrules; i++) if (!strcmp(c[i].id, id)) return c[i].v; return -9; }
static const hcheck *cof(const hcheck *c, const char *id) { for (int i = 0; i < health_nrules; i++) if (!strcmp(c[i].id, id)) return &c[i]; return nullptr; }

/* sslhold's deadlock case (ultra test sslhold, second table, main 0692e11), the dense head: step, held_d, probe_d, targets / log K. SD terms
   on at step 200, a collapsed teacher until step 800, a stuck hold from 600 with a release probe after every 3 held reads, released at 4100 */
static const struct { int step, held, probe; double share; } hold_replay[] = {{100,0,0,1.0000},{200,0,0,1.0000},{300,0,0,0.9927},{400,0,0,1.0000},{500,0,0,1.0000},{600,100,0,1.0000},{700,100,0,1.0000},{800,100,1,1.0000},{900,0,0,1.0000},{1000,100,0,1.0000},{1100,100,0,0.9999},{1200,100,1,0.9998},{1300,0,0,0.9995},{1400,100,0,0.9990},{1500,100,0,0.9984},{1600,100,1,0.9976},{1700,0,0,0.9957},{1800,100,0,0.9937},{1900,100,0,0.9931},{2000,100,1,0.9924},{2100,0,0,0.9893},{2200,100,0,0.9857},{2300,100,0,0.9857},{2400,100,1,0.9860},{2500,0,0,0.9821},{2600,100,0,0.9776},{2700,100,0,0.9781},{2800,100,1,0.9791},{2900,0,0,0.9753},{3000,100,0,0.9714},{3100,100,0,0.9721},{3200,100,1,0.9735},{3300,0,0,0.9680},{3400,100,0,0.9614},{3500,100,0,0.9606},{3600,100,1,0.9612},{3700,0,0,0.9535},{3800,100,0,0.9455},{3900,100,0,0.9465},{4000,100,1,0.9476},{4100,0,0,0.9373},{4200,0,0,0.9153},{4300,0,0,0.8877},{4400,0,0,0.8543},{4500,0,0,0.8128},{4600,0,0,0.7686},{4700,0,0,0.7220},{4800,0,0,0.6730},{4900,0,0,0.6279},{5000,0,0,0.5827},{5100,0,0,0.5427},{5200,0,0,0.5051},{5300,0,0,0.4724},{5400,0,0,0.4422},{5500,0,0,0.4172},{5600,0,0,0.3929},{5700,0,0,0.3701},{5800,0,0,0.3516},{5900,0,0,0.3347},{6000,0,0,0.3207}};
/* the replay up to step upto (a live run) or whole (finished): head_hold's verdict and first step */
static const hcheck *replay_hold(const char *root, const char *name, int upto, hcheck *c)
{
    char d[512];
    snprintf(d, sizeof d, "%s/%s", root, name);
    mkdir(d, 0777);
    cfg cf = {.text = (char *)"steps 6000\nlog_every 100\nw_sd 1\nw_mgm 1\nw_tgt 0\n", .intro_every = 0};
    char *argv[] = {(char *)"ultra", nullptr};
    mon *m = mon_open(d, &cf, 0, nullptr, 0, 1, argv);
    mon_def_train(m, 3, 1, 0, 0);
    mon_schema(m);
    for (size_t i = 0; i < sizeof hold_replay / sizeof *hold_replay && hold_replay[i].step <= upto; i++) {
        mon_put(m, "mon", "mon.held_d", hold_replay[i].held), mon_put(m, "mon", "mon.probe_d", hold_replay[i].probe);
        mon_put(m, "mon", "mon.held_g", 0), mon_put(m, "mon", "mon.probe_g", 0);
        mon_put(m, "mon", "mon.k_d", 8192), mon_put(m, "mon", "mon.tent_d", hold_replay[i].share * log(8192.0));
        mon_row(m, "mon", hold_replay[i].step);
    }
    if (upto >= 6000) mon_end(m, 6000, 0, "finished");
    mon_close(m);
    mrun *r = mrun_load(d);
    if (r) health_eval(r, c);
    mrun_free(r);
    return cof(c, "head_hold");
}

static synth *csx(void *v, int n, const char *name)
{
    struct { const char *name, *rule; int v, first; synth x; } *cs = v;
    for (int i = 0; i < n; i++) if (!strcmp(cs[i].name, name)) return &cs[i].x;
    fprintf(stderr, "test_health: no case %s\n", name);
    abort();
}
static int test_health(void)
{
    char root[256];
    snprintf(root, sizeof root, "/tmp/ultra_test_health.%d", (int)getpid());
    mkdir(root, 0777);
    hcheck c[64];
    int bad = 0;
    const synth ok = {.w_sd = 1, .w_mgm = 1, .w_tgt = 1, .gpu = 0, .steps = 1000, .sid_z = 0.5, .act = 1, .ptrend = 2};
    /* 1. a healthy run: nothing fires, every rule that can check says ok */
    int w = synth_eval(root, "healthy", &ok, c);
    for (int i = 0; i < health_nrules; i++)
        if (c[i].v != H_OK) { printf("  healthy: %s %s (%s; %s)\n", c[i].id, health_vname(c[i].v), c[i].msg, c[i].ev); bad |= c[i].v != H_OK; }
    printf("  healthy stream: worst verdict %s over %d rules\n", health_vname(w), health_nrules);
    /* 2. each failure: its rule fires with the verdict below, and the first step is where the fault began (when it has one) */
    typedef struct { const char *name, *rule; int v, first; synth x; } fcase;
    fcase cs[] = {
        {"ended3", "run_state", H_FAIL, 1000, ok}, {"gone", "run_state", H_FAIL, -1, ok}, {"stale", "run_state", H_WARN, -1, ok},
        {"nan", "nonfinite", H_FAIL, 500, ok}, {"skipstep", "nonfinite", H_FAIL, 600, ok}, {"gap", "gaps", H_WARN, 100, ok}, {"mgm0", "dead_metric", H_FAIL, 100, ok}, {"mgm0c", "consistency", H_WARN, -1, ok},
        {"dino3", "consistency", H_WARN, -1, ok}, {"diverge", "loss_trend", H_FAIL, -1, ok}, {"flat", "loss_trend", H_WARN, -1, ok}, {"chance", "loss_trend", H_WARN, -1, ok},
        {"emb", "collapse", H_FAIL, -1, ok}, {"embhead", "collapse", H_WARN, -1, ok}, {"ent", "usage_entropy", H_FAIL, 100, ok}, {"entfew", "usage_entropy", H_NA, -1, ok}, {"entvar", "usage_entropy", H_FAIL, 100, ok}, {"enttiny", "usage_entropy", H_NA, -1, ok}, {"teach", "targets_teach", H_FAIL, 400, ok}, {"teachwarn", "targets_teach", H_WARN, 900, ok}, {"teachcalc", "targets_teach", H_FAIL, 400, ok}, {"teachlearn", "targets_teach", H_OK, -1, ok}, {"teach090", "targets_teach", H_OK, -1, ok}, {"teachfall", "targets_teach", H_WARN, 200, ok}, {"holdrec", "head_hold", H_WARN, 200, ok}, {"holdstuck", "head_hold", H_FAIL, 400, ok}, {"holdrel", "head_hold", H_OK, -1, ok}, {"holdprobe", "head_hold", H_FAIL, 400, ok}, {"holdprobewarn", "head_hold", H_WARN, 200, ok}, {"holdprobelast", "head_hold", H_WARN, 200, ok}, {"holdproberel", "head_hold", H_OK, -1, ok}, {"norel", "heads_step", H_WARN, 500, ok}, {"norelall", "heads_step", H_FAIL, 200 + 100 * SSL_UN_READS, ok}, {"tokempty", "tokens", H_WARN, 400, ok}, {"balout", "balancer", H_WARN, 400, ok}, {"balspike", "balancer", H_OK, -1, ok}, {"edgenoctl", "shortcuts", H_OK, -1, ok}, {"edgeleak", "shortcuts", H_FAIL, -1, ok}, {"edgectl", "shortcuts", H_OK, -1, ok}, {"inkfall", "probe_trend", H_WARN, -1, ok}, {"inknoise", "probe_trend", H_OK, -1, ok}, {"koleoclip", "tokens", H_WARN, 200 + 100 * SSL_UN_READS, ok}, {"koleoclipn", "tokens", H_WARN, 200 + 100 * SSL_UN_READS, ok}, {"agree", "collapse", H_FAIL, 100, ok},
        {"tripev", "collapse", H_FAIL, 500, ok}, {"raw0", "balancer", H_FAIL, 200, ok}, {"wait", "loader", H_WARN, -1, ok}, {"starve", "loader", H_FAIL, -1, ok},
        {"bad", "loader", H_WARN, -1, ok}, {"slow", "throughput", H_WARN, -1, ok}, {"stall", "throughput", H_FAIL, -1, ok}, {"memlow", "memory", H_WARN, -1, ok},
        {"memfull", "memory", H_FAIL, -1, ok}, {"fp4nf", "fp4_levels", H_FAIL, -1, ok}, {"fp4dead", "fp4_levels", H_FAIL, -1, ok}, {"fp4zero", "fp4_levels", H_WARN, -1, ok},
        {"fp4upd", "fp4_levels", H_WARN, -1, ok}, {"fp4frozen", "fp4_levels", H_FAIL, -1, ok}, {"evalfall", "eval", H_WARN, -1, ok}, {"evalnone", "eval", H_WARN, -1, ok},
        {"evalnan", "eval", H_FAIL, -1, ok}, {"evalnotest", "eval", H_NA, -1, ok},
        {"sidwarn", "shortcuts", H_WARN, -1, ok}, {"sidfail", "shortcuts", H_FAIL, -1, ok}, {"erank", "shortcuts", H_WARN, -1, ok}, {"erankflat", "shortcuts", H_FAIL, -1, ok}, {"erankrise", "shortcuts", H_FAIL, -1, ok},
        {"actok", "activations", H_OK, -1, ok}, {"actrms", "activations", H_FAIL, -1, ok}, {"actrank", "activations", H_WARN, -1, ok}, {"actd0", "activations", H_FAIL, -1, ok},
    };
    enum { NC = sizeof cs / sizeof *cs };
    /* a case by name (a missing name aborts the test: a typo here must not pass silently) */
#define CS(nm) (*csx(cs, NC, nm))
    CS("teachfall").teach = 6;
    CS("balout").bal = 1;
    CS("balspike").bal = 2;
    CS("edgenoctl").edge = 1;
    CS("edgeleak").edge = 2;
    CS("edgectl").edge = 3;
    CS("inkfall").ptrend = 1;
    CS("inknoise").ptrend = 2;
    CS("ended3").end = 1;
    CS("gone").end = 2;
    CS("stale").end = 3;
    CS("nan").nan_at = 500;
    CS("skipstep").skip_at = 600;
    CS("gap").gap = 1;
    CS("mgm0").mgm0 = 1;
    CS("mgm0c").mgm0 = 1;
    CS("dino3").dino3 = 1;
    CS("diverge").diverge = 1;
    CS("flat").flat = 1;
    CS("chance").chance = 1;
    CS("emb").emb = 1;
    CS("embhead").emb = 2;
    CS("ent").ent = 1;
    CS("entfew").ent = 2;
    CS("entvar").ent = 3;
    CS("enttiny").ent = 4;
    CS("teach").teach = 1;
    CS("teachwarn").teach = 2;
    CS("teachcalc").teach = 3;
    CS("teachlearn").teach = 4;
    CS("teach090").teach = 5;
    CS("holdrec").hold = 1;
    CS("holdrec").steps = 3000;
    CS("holdrec").upto = 900;
    CS("holdrec").end = 4;
    CS("holdstuck").hold = 2;
    CS("holdrel").hold = 1;
    CS("holdrel").steps = 3000;
    CS("holdprobe").hold = 3;
    CS("holdprobewarn").hold = 4;
    CS("holdprobewarn").steps = 3000;
    CS("holdprobewarn").upto = 800;
    CS("holdprobewarn").end = 4;
    CS("holdprobelast").hold = 4;
    CS("holdprobelast").steps = 3000;
    CS("holdprobelast").upto = 900;
    CS("holdprobelast").end = 4;
    CS("holdproberel").hold = 4;
    CS("holdproberel").steps = 3000;
    CS("norel").norel = 1;
    CS("norelall").norel = 2;
    CS("tokempty").tokens = 1;
    CS("koleoclip").tokens = 2;
    CS("koleoclipn").tokens = 3;
    CS("agree").agree = 1;
    CS("tripev").trip = 1;
    CS("raw0").raw0 = 1;
    CS("wait").wait = 0.4;
    CS("starve").wait = 0.7;
    CS("bad").bad = 1;
    CS("slow").slow = 2;
    CS("stall").slow = 4;
    CS("memlow").mem = 0.4;
    CS("memfull").mem = 0.1;
    CS("fp4nf").fp4 = 1;
    CS("fp4dead").fp4 = 2;
    CS("fp4zero").fp4 = 3;
    CS("fp4upd").fp4 = 4;
    CS("fp4frozen").fp4 = 5;
    CS("evalfall").eval = 1;
    CS("evalnone").eval = 2;
    CS("evalnan").eval = 3;
    CS("evalnotest").eval = 4;
    CS("sidwarn").sid_z = 4;
    CS("sidfail").sid_z = 6;
    CS("erank").erank = 1;
    CS("erankflat").erank = 2;
    CS("erankrise").erank = 3;
    CS("actok").act = 1, CS("actrms").act = 2, CS("actrank").act = 3, CS("actd0").act = 4;
    int fired = 0;
    for (int i = 0; i < NC; i++) {
        synth_eval(root, cs[i].name, &cs[i].x, c);
        const hcheck *h = cof(c, cs[i].rule);
        const int good = h && h->v == cs[i].v && (cs[i].first < 0 || h->first == cs[i].first);
        fired += good;
        if (!good || getenv("ULTRA_TEST_VERBOSE")) printf("  %-9s: %s is %s at %d (want %s%s%d): %s\n", cs[i].name, cs[i].rule, h ? health_vname(h->v) : "?", h ? h->first : -1, health_vname(cs[i].v),
                          cs[i].first >= 0 ? " at " : "", cs[i].first, h ? h->msg : "");
        bad |= !good;
    }
    /* the probe pattern must read as one hold: 'holdprobewarn' (reads 2-4, probe 5, 6-8) counts 6 held reads and one probe */
    {
        synth hp = ok;
        hp.hold = 4, hp.steps = 3000, hp.upto = 800, hp.end = 4;
        synth_eval(root, "holdprobe1", &hp, c);
        const hcheck *h = cof(c, "head_hold");
        const int one = h && strstr(h->msg, "held for 6 reads") && strstr(h->ev, "1 release-probe");
        printf("  release probe inside a hold: %s (%s; %s)\n", one ? "one hold of 6 held reads" : "SPLIT OR MISCOUNTED", h ? h->msg : "", h ? h->ev : "");
        bad |= !one;
    }
    /* the measured sequence: stuck from step 600, so a live run at step 2000 fails at the third held read (800); the finished run released
       at 4100 and warns that it was stuck */
    {
        const hcheck *a = replay_hold(root, "replay2000", 2000, c);
        const int av = a ? a->v : -9, af = a ? a->first : -9;
        const hcheck *b = replay_hold(root, "replay6000", 6000, c);
        printf("  sslhold's deadlock replay: live at 2000 %s at %d (%s); finished %s at %d (%s)\n", health_vname(av), af, a ? "" : "?", b ? health_vname(b->v) : "?",
               b ? b->first : -9, b ? b->msg : "");
        bad |= av != H_FAIL || af != 800 || !b || b->v != H_WARN || b->first != 800 || !strstr(b->msg, "released at step 4100");
    }
    printf("  %d of %d failure streams fired their rule with the expected verdict (and first step where fixed)\n", fired, NC);
    /* the fp4 rule at a first record: zero gradient there is the residual scales' start, not a fault, unless the record is past step 1 */
    synth f6 = ok;
    f6.fp4 = 6;
    synth_eval(root, "fp4first", &f6, c);
    printf("  zero gradient in the first introspection record, at step 100, gone later: fp4_levels %s at %d (the rule exempts step 1 only)\n", health_vname(vof(c, "fp4_levels")), cof(c, "fp4_levels")->first);
    bad |= vof(c, "fp4_levels") != H_FAIL || cof(c, "fp4_levels")->first != 100;
    /* 3. legitimately empty: w_tgt 0, w_sd 0, a CPU run: their metrics are n/a by reason, no gap, no rule fails, the rules about them say n/a */
    synth le = ok;
    le.w_tgt = 0, le.w_sd = 0, le.gpu = -1;
    w = synth_eval(root, "empty", &le, c);
    char d[512];
    snprintf(d, sizeof d, "%s/empty", root);
    mrun *r = mrun_load(d);
    const mseries *lt = r ? mrun_get(r, "loss.tgt") : nullptr, *ms = r ? mrun_get(r, "mon.emb_std") : nullptr, *dm = r ? mrun_get(r, "dev.mem_free_gb") : nullptr;
    /* mon_def_first: a key with no value in the first record of its kind after a start (teacher_cos) is no gap there, and is one later */
    {
        char d1[512];
        snprintf(d1, sizeof d1, "%s/first", root);
        mkdir(d1, 0777);
        cfg cf = {.text = (char *)"steps 500\nw_sd 1\n"};
        char *av[] = {(char *)"ultra", nullptr};
        mon *m = mon_open(d1, &cf, 0, nullptr, 0, 1, av);
        mon_def_first(m, "mon", "mon.teacher_cos", "1", "cosine to the previous read (test)", nullptr, "no previous read to compare against");
        mon_schema(m);
        for (int s = 100; s <= 500; s += 100) {
            if (s != 100 && s != 400) mon_put(m, "mon", "mon.teacher_cos", 0.99);
            mon_row(m, "mon", s);
        }
        mon_end(m, 500, 0, "test");
        mon_close(m);
        mrun *rr = mrun_load(d1);
        const mseries *tc = rr ? mrun_get(rr, "mon.teacher_cos") : nullptr;
        int g = 0, gs = -1;
        for (int k = 0; tc && k < tc->n; k++) if (tc->st[k] == MS_GAP) g++, gs = tc->step[k];
        printf("  first-row n/a (mon_def_first): %d gap(s), at step %d (want 1, at 400: the first record at 100 is no gap)\n", g, gs);
        bad |= g != 1 || gs != 400;
        mrun_free(rr);
    }
    /* a stream whose schema declared iBOT (an older binary) for a run with cfg sd_terms 1: the reader takes the iBOT keys as n/a */
    {
        char d1[512];
        snprintf(d1, sizeof d1, "%s/noibot", root);
        mkdir(d1, 0777);
        cfg cf = {.text = (char *)"steps 300\nw_sd 1\nw_mgm 1\nw_tgt 0\nsd_terms 1\n"};
        char *av[] = {(char *)"ultra", nullptr};
        mon *m = mon_open(d1, &cf, 0, nullptr, 0, 1, av);
        mon_def_train(m, 3, 1, 0, 0);   /* the old binary: both terms declared */
        mon_schema(m);
        for (int s = 100; s <= 300; s += 100) mon_put(m, "mon", "mon.loss.ibot", 0), mon_put(m, "mon", "mon.agree", 0), mon_put(m, "mon", "mon.emb_std", 0.9 - s * 1e-4), mon_row(m, "mon", s);
        mon_end(m, 300, 0, "test");
        mon_close(m);
        mrun *rr = mrun_load(d1);
        hcheck cc[64];
        if (rr) health_eval(rr, cc);
        const mseries *ib = rr ? mrun_get(rr, "mon.loss.ibot") : nullptr, *eg = rr ? mrun_get(rr, "mon.emb_std") : nullptr;
        const int okk = ib && ib->na && !ib->n && eg && !eg->na && eg->n == 3 && vof(cc, "dead_metric") == H_OK;
        printf("  iBOT off by cfg sd_terms 1 in a stream that declared it: mon.loss.ibot %s ('%s'), dead_metric %s\n", ib && ib->na ? "n/a" : "JUDGED", ib && ib->na ? ib->na : "",
               health_vname(vof(cc, "dead_metric")));
        bad |= !okk;
        mrun_free(rr);
    }
    printf("  legitimately empty: loss.tgt '%s' (%d points), mon.emb_std '%s', dev.mem_free_gb '%s'; eval %s, collapse %s, memory %s, gaps %s; worst %s\n",
           lt && lt->na ? lt->na : "?", lt ? lt->n : -1, ms && ms->na ? ms->na : "?", dm && dm->na ? dm->na : "?", health_vname(vof(c, "eval")), health_vname(vof(c, "collapse")),
           health_vname(vof(c, "memory")), health_vname(vof(c, "gaps")), health_vname(w));
    bad |= !lt || !lt->na || lt->n != 0 || !ms || !ms->na || !dm || !dm->na || vof(c, "eval") != H_NA || vof(c, "collapse") != H_NA || vof(c, "memory") != H_NA ||
           vof(c, "gaps") != H_OK || w > H_OK;
    /* the writer wrote no value for an n/a key even when put */
    bad |= r && mrun_get(r, "loss.tgt")->n;
    mrun_free(r);
    /* 4. the MGM-reads-0 stream fails the filled-columns check (gaps + dead_metric): the healthy one passes it */
    synth m0 = ok;
    m0.mgm0 = 1;
    synth_eval(root, "filled0", &m0, c);
    const int f0 = vof(c, "dead_metric") == H_FAIL;
    synth_eval(root, "filled1", &ok, c);
    const int f1 = vof(c, "dead_metric") == H_OK && vof(c, "gaps") == H_OK;
    printf("  filled-columns check: MGM-reads-0 stream %s, healthy stream %s\n", f0 ? "FAILS (as it must)" : "passes (wrong)", f1 ? "passes" : "fails (wrong)");
    bad |= !f0 || !f1;
    nftw(root, rmcb, 16, FTW_DEPTH | FTW_PHYS);
    return bad;
}
ULTRA_TEST(health);

/* ---------------- in-process health (health.h) ---------------- */
struct hlive {
    char *dir;
    unsigned char stop[64];   /* per rule: its FAIL stops the run */
    int prev[64];
};
hlive *health_live_open(const char *dir, const char *stop, int trip_stop)
{
    hlive *h = calloc(1, sizeof *h);
    h->dir = strdup(dir);
    for (int i = 0; i < health_nrules; i++) h->prev[i] = H_NA;
    const char *list = stop ? stop : trip_stop ? "collapse,nonfinite" : "nonfinite";
    if (strcmp(list, "none")) {
        char *t = strdup(list), *sv = nullptr;
        for (char *w = strtok_r(t, ", ", &sv); w; w = strtok_r(nullptr, ", ", &sv)) {
            int k = 0;
            while (k < health_nrules && strcmp(health_rules[k].id, w)) k++;
            if (k < health_nrules) h->stop[k] = 1;
            else fprintf(stderr, "health: health_stop names no rule '%s' (ultra health --rules lists them)\n", w);
        }
        free(t);
    }
    return h;
}
int health_live(hlive *h, struct mon *m, int step, char *why, size_t n)
{
    if (!h) return 0;
    mrun *r = mrun_load(h->dir);
    if (!r) return 0;
    hcheck c[64];
    health_eval(r, c);
    mrun_free(r);
    int stop = 0;
    for (int i = 0; i < health_nrules; i++) {
        const int v = c[i].v, p = h->prev[i];
        h->prev[i] = v;
        if (v == p || (v < H_WARN && p < H_WARN)) continue;   /* quiet between ok and n/a */
        fprintf(stderr, "health: step %d %s %s -> %s: %s\n", step, c[i].id, health_vname(p), health_vname(v), c[i].msg);
        mon_event(m, step, "health", "%s %s -> %s: %s", c[i].id, health_vname(p), health_vname(v), c[i].msg);
        if (v == H_FAIL && h->stop[i] && !stop) {
            stop = 1;
            if (why) snprintf(why, n, "%s: %s", c[i].id, c[i].msg);
        }
    }
    return stop;
}
void health_live_close(hlive *h)
{
    if (!h) return;
    free(h->dir);
    free(h);
}

/* healthlive: the in-process path on a stream written as a run writes it. Healthy rows: no event. A non-finite MGM loss at step 300: a
   "health" event, and with the default stop list the stop (nonfinite is fatal); with health_stop none: the event, no stop. A collapse
   FAIL (a trip event) stops by default, but not when trip_stop is 0 */
static int live_case(const char *root, const char *name, const char *stop, int trip_stop, int fault, int *stopped_at, int *events)
{
    char d[512];
    snprintf(d, sizeof d, "%s/%s", root, name);
    mkdir(d, 0777);
    cfg cf = {.text = (char *)"steps 1000\nlog_every 10\nw_sd 1\nw_mgm 1\nw_tgt 0\n"};
    char *av[] = {(char *)"ultra", nullptr};
    mon *m = mon_open(d, &cf, 0, nullptr, -1, 1, av);
    mon_def(m, "step", "loss.mgm", "nats", "test", nullptr);
    mon_def(m, "mon", "mon.emb_std", "1", "test", nullptr);
    mon_schema(m);
    hlive *h = health_live_open(d, stop, trip_stop);
    *stopped_at = -1;
    for (int s = 10; s <= 600 && *stopped_at < 0; s += 10) {
        mon_put(m, "step", "loss.mgm", fault == 1 && s == 300 ? NAN : 2.0 - s * 1e-3);
        mon_row(m, "step", s);
        if (s % 100) continue;
        mon_put(m, "mon", "mon.emb_std", 0.9 - s * 1e-4), mon_row(m, "mon", s);
        if (fault == 2 && s == 300) mon_event(m, s, "trip", "collapse monitor bits 0x1 (test)");
        char why[320];
        if (health_live(h, m, s, why, sizeof why)) *stopped_at = s;
    }
    mon_close(m);
    health_live_close(h);
    mrun *r = mrun_load(d);
    *events = 0;
    for (int i = 0; r && i < r->ne; i++) *events += !strcmp(r->e[i].ev, "health");
    mrun_free(r);
    return 0;
}
static int test_healthlive(void)
{
    char root[256];
    snprintf(root, sizeof root, "/tmp/ultra_test_healthlive.%d", (int)getpid());
    mkdir(root, 0777);
    int bad = 0, at, ev;
    live_case(root, "healthy", nullptr, 1, 0, &at, &ev);
    printf("  healthy: stopped at %d, %d health events\n", at, ev);
    bad |= at >= 0 || ev != 0;
    live_case(root, "nan", nullptr, 1, 1, &at, &ev);
    printf("  non-finite MGM at 300, default stop list: stopped at %d, %d health events\n", at, ev);
    bad |= at != 300 || ev < 1;
    live_case(root, "nannostop", "none", 1, 1, &at, &ev);
    printf("  the same with health_stop none: stopped at %d, %d health events\n", at, ev);
    bad |= at >= 0 || ev < 1;
    live_case(root, "trip", nullptr, 1, 2, &at, &ev);
    printf("  a trip event at 300, trip_stop 1: stopped at %d\n", at);
    bad |= at != 300;
    live_case(root, "tripcont", nullptr, 0, 2, &at, &ev);
    printf("  the same with trip_stop 0 (default list without collapse): stopped at %d, %d health events\n", at, ev);
    bad |= at >= 0 || ev < 1;
    nftw(root, rmcb, 16, FTW_DEPTH | FTW_PHYS);
    return bad;
}
ULTRA_TEST(healthlive);

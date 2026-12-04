/* `ultra report RUN_DIR [--out FILE] [--term]`: the human view of a run. One self-contained static HTML page (inline SVG, no
   scripts, no external files; hover a point for its value: SVG <title>): the health verdicts, a chart per metric (one series
   each, gaps and non-finite values marked), the latest introspection table against the first, the events and the schema. --term:
   a compact terminal view (a sparkline per metric) instead. */
#include "health.h"
#include "intro.h"
#include "ultra.h"
#include "fp.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void esc(FILE *f, const char *s)
{
    for (; s && *s; s++) {
        if (*s == '<') fputs("&lt;", f);
        else if (*s == '>') fputs("&gt;", f);
        else if (*s == '&') fputs("&amp;", f);
        else if (*s == '"') fputs("&quot;", f);
        else fputc(*s, f);
    }
}

/* the charts, in this order: losses, speed, loader, memory, collapse monitors, gradients, eval, quality; each with the threshold
   the health rules use, where there is one */
typedef struct { const char *key; double thr; const char *tlabel; } chart;
static const chart charts[] = {
    {"loss.tgt", NAN, nullptr}, {"loss.dino", NAN, nullptr}, {"loss.ibot", NAN, nullptr}, {"loss.mgm", 2.7725887, "chance (log 16)"},
    {"time.step_s", NAN, nullptr}, {"thru.mvox_s", NAN, nullptr}, {"loader.wait_share", 0.2, "warn 0.2"}, {"loader.ssl_wait_share", 0.2, "warn 0.2"},
    {"dev.mem_free_gb", 0.5, "warn 0.5 GB"}, {"mon.emb_std", 0.1, "trip 0.1"}, {"mon.agree", 0.95, "trip 0.95"}, {"mon.ent_g", NAN, nullptr},
    {"mon.ent_d", NAN, nullptr}, {"mon.koleo_nn", NAN, nullptr}, {"grad.raw.global", NAN, nullptr}, {"grad.raw.dense", NAN, nullptr},
    {"grad.raw.mgm", NAN, nullptr}, {"mon.loss.mgm", NAN, nullptr}, {"count.mgm_vox", NAN, nullptr}, {"count.ibot_rows", NAN, nullptr},
    {"dev.ms.fwd", NAN, nullptr}, {"dev.ms.bwd", NAN, nullptr}, {"dev.ms.wgrad", NAN, nullptr}, {"eval.auc", NAN, nullptr},
    {"intro.upd_ratio", NAN, nullptr}, {"intro.g_norm", NAN, nullptr},
};
enum { NCH = sizeof charts / sizeof *charts };

static void fmtv(char *b, size_t n, double v)
{
    if (!fp_isfinite(v)) snprintf(b, n, "%s", fp_isnan(v) ? "nan" : v > 0 ? "inf" : "-inf");
    else if (v != 0 && (fabs(v) < 1e-3 || fabs(v) >= 1e5)) snprintf(b, n, "%.3g", v);
    else snprintf(b, n, "%.4g", v);
}

/* one line chart of a series: 2px line over finite values, a ring per point (hover: step and value), gaps as hollow marks on the
   top edge, non-finite values as crosses on the top edge, an optional dashed threshold */
static void svg(FILE *f, const mseries *s, double thr, const char *tl)
{
    const int W = 340, H = 150, L = 46, R = 8, T = 10, B = 22;
    double lo = INFINITY, hi = -INFINITY;
    int s0 = s->n ? s->step[0] : 0, s1 = s->n ? s->step[s->n - 1] : 1;
    for (int i = 0; i < s->n; i++) if (s->st[i] == MS_VAL && fp_isfinite(s->v[i])) lo = fmin(lo, s->v[i]), hi = fmax(hi, s->v[i]);
    if (fp_isfinite(thr) && lo <= hi) lo = fmin(lo, thr), hi = fmax(hi, thr);
    if (!(lo <= hi)) lo = 0, hi = 1;
    if (hi - lo < 1e-12 * fmax(1, fabs(hi))) lo -= 0.5 * fmax(fabs(lo), 1e-9), hi += 0.5 * fmax(fabs(hi), 1e-9);
    if (s1 == s0) s1 = s0 + 1;
    const double pad = 0.05 * (hi - lo);
    lo -= pad, hi += pad;
#define X(st) (L + (double)((st) - s0) / (s1 - s0) * (W - L - R))
#define Y(v) (T + (hi - (v)) / (hi - lo) * (H - T - B))
    fprintf(f, "<svg viewBox=\"0 0 %d %d\" width=\"%d\" height=\"%d\" role=\"img\"><title>", W, H, W, H);
    esc(f, s->key);
    fprintf(f, "</title>");
    for (int k = 0; k <= 2; k++) {   /* recessive grid: three hairlines with their values */
        const double v = lo + pad + k * (hi - lo - 2 * pad) / 2;
        char b[32];
        fmtv(b, sizeof b, v);
        fprintf(f, "<line x1=\"%d\" x2=\"%d\" y1=\"%.1f\" y2=\"%.1f\" class=\"grid\"/><text x=\"%d\" y=\"%.1f\" class=\"tick\" text-anchor=\"end\">%s</text>", L, W - R, Y(v), Y(v),
                L - 4, Y(v) + 3, b);
    }
    fprintf(f, "<line x1=\"%d\" x2=\"%d\" y1=\"%d\" y2=\"%d\" class=\"axis\"/>", L, W - R, H - B, H - B);
    fprintf(f, "<text x=\"%d\" y=\"%d\" class=\"tick\">%d</text><text x=\"%d\" y=\"%d\" class=\"tick\" text-anchor=\"end\">step %d</text>", L, H - 6, s0, W - R, H - 6, s1);
    if (fp_isfinite(thr)) {
        fprintf(f, "<line x1=\"%d\" x2=\"%d\" y1=\"%.1f\" y2=\"%.1f\" class=\"thr\"/><text x=\"%d\" y=\"%.1f\" class=\"tick\" text-anchor=\"end\">", L, W - R, Y(thr), Y(thr), W - R, Y(thr) - 3);
        esc(f, tl);
        fprintf(f, "</text>");
    }
    fprintf(f, "<polyline class=\"ln\" points=\"");
    for (int i = 0; i < s->n; i++) if (s->st[i] == MS_VAL && fp_isfinite(s->v[i])) fprintf(f, "%.1f,%.1f ", X(s->step[i]), Y(s->v[i]));
    fprintf(f, "\"/>");
    const int few = s->n <= 60;
    for (int i = 0; i < s->n; i++) {
        char b[32];
        fmtv(b, sizeof b, s->v[i]);
        if (s->st[i] == MS_GAP) fprintf(f, "<rect x=\"%.1f\" y=\"%d\" width=\"6\" height=\"6\" class=\"gap\"><title>step %d: missing (logging gap)</title></rect>", X(s->step[i]) - 3, T - 8, s->step[i]);
        else if (s->st[i] == MS_NONFINITE) fprintf(f, "<text x=\"%.1f\" y=\"%d\" class=\"nf\" text-anchor=\"middle\">&#x2715;<title>step %d: %s</title></text>", X(s->step[i]), T, s->step[i], b);
        else fprintf(f, "<circle cx=\"%.1f\" cy=\"%.1f\" r=\"%d\" class=\"%s\"><title>step %d: %s</title></circle>", X(s->step[i]), Y(s->v[i]), few ? 4 : 6, few ? "pt" : "hit", s->step[i], b);
    }
    fprintf(f, "</svg>");
#undef X
#undef Y
}

static const char *const css =
    ".viz-root{color-scheme:light;--surface-1:#fff;--text-primary:#191919;--text-secondary:#666;--grid:#e7e7e7;--axis:#c2c2c2;--series-1:#257de0;"
    "--good:#0aac23;--warning:#fbb315;--critical:#dc3c3d;font:14px/1.4 system-ui,sans-serif;background:var(--surface-1);color:var(--text-primary);margin:0;padding:16px 24px}"
    "@media (prefers-color-scheme:dark){.viz-root{color-scheme:dark;--surface-1:#191919;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;--series-1:#338ced}}"
    "h1{font-size:18px;margin:0 0 4px}h2{font-size:15px;margin:22px 0 8px}.sub{color:var(--text-secondary);font-size:13px}"
    "table{border-collapse:collapse;font-size:13px}td,th{padding:3px 8px;border-bottom:1px solid var(--grid);text-align:left;vertical-align:top}"
    "th{color:var(--text-secondary);font-weight:600}td.n{text-align:right;font-variant-numeric:tabular-nums}"
    ".b{display:inline-block;padding:0 6px;border-radius:4px;font-weight:600;font-size:12px;border:1.5px solid}"
    ".fail{border-color:var(--critical)}.warn{border-color:var(--warning)}.ok{border-color:var(--good)}.na{border-color:var(--axis);color:var(--text-secondary)}"
    ".grid-c{display:flex;flex-wrap:wrap;gap:14px}.card{border:1px solid var(--grid);border-radius:6px;padding:6px 8px}.card h3{font-size:13px;margin:0;font-weight:600}"
    ".card .u{color:var(--text-secondary);font-size:12px}svg .grid{stroke:var(--grid);stroke-width:1}svg .axis{stroke:var(--axis);stroke-width:1}"
    "svg .tick{fill:var(--text-secondary);font-size:10px}svg .ln{fill:none;stroke:var(--series-1);stroke-width:2;stroke-linejoin:round}"
    "svg .pt{fill:var(--series-1);stroke:var(--surface-1);stroke-width:2}svg .hit{fill:transparent}svg .thr{stroke:var(--text-secondary);stroke-dasharray:4 3;stroke-width:1}"
    "svg .gap{fill:none;stroke:var(--warning);stroke-width:2}svg .nf{fill:var(--critical);font-size:11px;font-weight:700}"
    "td.hot{outline:2px solid var(--warning);outline-offset:-2px}details{margin-top:8px}code{font-size:12px}";

static const char *icon(int v) { return v == H_FAIL ? "&#x2716; fail" : v == H_WARN ? "&#x26A0; warn" : v == H_OK ? "&#x2714; ok" : "&#x2013; n/a"; }
static const char *cls(int v) { return v == H_FAIL ? "fail" : v == H_WARN ? "warn" : v == H_OK ? "ok" : "na"; }

static int html(const mrun *r, const hcheck *c, int worst, const char *path)
{
    FILE *f = fopen(path, "w");
    if (!f) { fprintf(stderr, "report: cannot write %s\n", path); return 2; }
    fprintf(f, "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>ultra run ");
    esc(f, r->dir);
    fprintf(f, "</title><style>%s</style></head><body class=\"viz-root\"><h1>ultra run <code>", css);
    esc(f, r->dir);
    fprintf(f, "</code> <span class=\"b %s\">%s</span></h1><div class=\"sub\">step %d of %d &middot; %s &middot; w_sd %d w_mgm %d w_tgt %d &middot; ultra ", cls(worst), icon(worst), r->last_step,
            r->steps, r->legacy ? "legacy TSV logs" : r->ended ? (r->end_status ? "failed" : "ended") : "running", r->w_sd, r->w_mgm, r->w_tgt);
    esc(f, r->git ? r->git : "?");
    fprintf(f, " &middot; mcc ");
    esc(f, r->mcc ? r->mcc : "?");
    fprintf(f, " &middot; started ");
    esc(f, r->started ? r->started : "?");
    fprintf(f, " on ");
    esc(f, r->host ? r->host : "?");
    fprintf(f, " &middot; last record %.0f s ago</div>", r->age);
    /* health */
    fprintf(f, "<h2>Health</h2><table><tr><th>check</th><th>verdict</th><th>first step</th><th>finding</th><th>evidence</th><th>look at</th></tr>");
    for (int pass = H_FAIL; pass >= H_NA; pass--)
        for (int i = 0; i < health_nrules; i++) {
            if (c[i].v != pass) continue;
            fprintf(f, "<tr><td><code>%s</code></td><td><span class=\"b %s\">%s</span></td><td class=\"n\">", c[i].id, cls(c[i].v), icon(c[i].v));
            if (c[i].first >= 0) fprintf(f, "%d", c[i].first);
            fprintf(f, "</td><td>");
            esc(f, c[i].msg);
            fprintf(f, "</td><td>");
            esc(f, c[i].ev);
            fprintf(f, "</td><td>");
            esc(f, c[i].next);
            fprintf(f, "</td></tr>");
        }
    fprintf(f, "</table>");
    /* charts: every catalogued series with values, then the rest (q.*, undeclared) */
    fprintf(f, "<h2>Metrics</h2><div class=\"sub\">One chart per metric; hover a point for step and value. Orange squares on the top edge: the record was written "
               "without this metric (a logging gap); red crosses: a non-finite value. Dashed: the threshold health uses.</div><div class=\"grid-c\">");
    unsigned char *done = calloc((size_t)r->ns + 1, 1);
    for (int pass = 0; pass < 2; pass++)
        for (int i = 0; i < (pass ? r->ns : NCH); i++) {
            const mseries *s = pass ? &r->s[i] : mrun_get(r, charts[i].key);
            if (!s || s->na || !s->n || done[s - r->s]) continue;
            done[s - r->s] = 1;
            if (pass && (!s->kind || !strcmp(s->kind, "intro"))) continue;
            int nf = 0;
            for (int k = 0; k < s->n; k++) nf += s->st[k] == MS_VAL;
            if (pass && nf < 2) continue;
            fprintf(f, "<div class=\"card\"><h3>");
            esc(f, s->key);
            fprintf(f, " <span class=\"u\">");
            esc(f, s->unit);
            fprintf(f, "</span></h3><div class=\"u\" style=\"max-width:340px\">");
            esc(f, s->what);
            fprintf(f, "</div>");
            svg(f, s, pass ? NAN : charts[i].thr, pass ? nullptr : charts[i].tlabel);
            fprintf(f, "</div>");
        }
    free(done);
    fprintf(f, "</div>");
    /* introspection */
    if (r->ni) {
        const mintro *z = &r->in[0], *in = &r->in[r->ni - 1];
        fprintf(f, "<h2>Introspection: step %d (first record: step %d; %d records)</h2><div class=\"sub\">Per conv of the U-Net. act / grad: the stored fp4 output and "
                   "its gradient (rms of decoded values, share of zero and top e2m1 codes in non-empty blocks, share of empty blocks); w: weight norm, "
                   "g: gradient norm, upd: |&Delta;W|/|W| of the step. Outlined: what the fp4 rule warns on.</div><table><tr><th>conv</th>",
                in->step, z->step, r->ni);
        for (int k = 0; k < in->nf; k++) fprintf(f, "<th>"), esc(f, in->field[k]), fprintf(f, "</th>");
        fprintf(f, "<th>act_zero at first</th></tr>");
        int az = -1, az0 = -1, ur = -1;
        for (int k = 0; k < in->nf; k++) az = strcmp(in->field[k], "act_zero") ? az : k, ur = strcmp(in->field[k], "upd_ratio") ? ur : k;
        for (int k = 0; k < z->nf; k++) az0 = strcmp(z->field[k], "act_zero") ? az0 : k;
        for (int i = 0; i < in->n; i++) {
            fprintf(f, "<tr><td><code>");
            esc(f, in->names[i]);
            fprintf(f, "</code></td>");
            for (int k = 0; k < in->nf; k++) {
                const double v = in->v[k][i];
                const int hot = (k == az && az0 >= 0 && v > 0.8 && v - z->v[az0][i] > 0.3) || (k == ur && v > 0.1) || (strstr(in->field[k], "nonfinite") && v > 0);
                char b[32];
                fmtv(b, sizeof b, v);
                fprintf(f, "<td class=\"n%s\">%s</td>", hot ? " hot" : "", fp_isnan(v) ? "&ndash;" : b);
            }
            char b[32];
            fmtv(b, sizeof b, az0 >= 0 && i < z->n ? z->v[az0][i] : NAN);
            fprintf(f, "<td class=\"n\">%s</td></tr>", b);
        }
        fprintf(f, "</table>");
    }
    /* events */
    fprintf(f, "<h2>Events (%d)</h2><table><tr><th>step</th><th>t (s)</th><th>event</th><th>message</th></tr>", r->ne);
    for (int i = r->ne > 200 ? r->ne - 200 : 0; i < r->ne; i++) {
        fprintf(f, "<tr><td class=\"n\">%d</td><td class=\"n\">%.1f</td><td><code>", r->e[i].step, r->e[i].t);
        esc(f, r->e[i].ev);
        fprintf(f, "</code></td><td>");
        esc(f, r->e[i].msg);
        fprintf(f, "</td></tr>");
    }
    fprintf(f, "</table>");
    /* schema */
    fprintf(f, "<details><summary>Schema: %d metrics (what each covers, its unit, why it is empty when it is)</summary><table><tr><th>key</th><th>record</th><th>unit</th><th>what</th><th>n/a in this run</th><th>points</th></tr>", r->ns);
    for (int i = 0; i < r->ns; i++) {
        const mseries *s = &r->s[i];
        fprintf(f, "<tr><td><code>");
        esc(f, s->key);
        fprintf(f, "</code></td><td>");
        esc(f, s->kind);
        fprintf(f, "</td><td>");
        esc(f, s->unit);
        fprintf(f, "</td><td>");
        esc(f, s->what);
        fprintf(f, "</td><td>");
        esc(f, s->na ? s->na : "");
        fprintf(f, "</td><td class=\"n\">%d</td></tr>", s->n);
    }
    fprintf(f, "</table></details><details><summary>Configuration</summary><pre>");
    esc(f, r->cfg ? r->cfg : "");
    fprintf(f, "</pre></details></body></html>\n");
    fclose(f);
    return 0;
}

/* the terminal view: a sparkline (8 levels) of the last 40 rows per metric with first, min, max and last */
static void term(const mrun *r, const hcheck *c, int worst)
{
    static const char *bar[8] = {"▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"};
    printf("run %s  step %d/%d  %s  w_sd %d w_mgm %d w_tgt %d  verdict %s\n", r->dir, r->last_step, r->steps, r->legacy ? "legacy" : r->ended ? "ended" : "running", r->w_sd, r->w_mgm,
           r->w_tgt, worst == H_FAIL ? "FAIL" : worst == H_WARN ? "WARN" : "OK");
    for (int i = 0; i < health_nrules; i++)
        if (c[i].v >= H_WARN) printf("  %s %-12s %s\n", c[i].v == H_FAIL ? "FAIL" : "WARN", c[i].id, c[i].msg);
    for (int i = 0; i < r->ns; i++) {
        const mseries *s = &r->s[i];
        if (s->na || s->n < 1 || (s->kind && !strcmp(s->kind, "intro"))) continue;
        const int a = s->n > 40 ? s->n - 40 : 0;
        double lo = INFINITY, hi = -INFINITY, first = NAN, last = NAN;
        for (int k = 0; k < s->n; k++)
            if (s->st[k] == MS_VAL && fp_isfinite(s->v[k])) { if (!fp_isfinite(first)) first = s->v[k]; last = s->v[k]; if (k >= a) lo = fmin(lo, s->v[k]), hi = fmax(hi, s->v[k]); }
        printf("  %-22s ", s->key);
        for (int k = a; k < s->n; k++) {
            if (s->st[k] == MS_GAP) { printf("?"); continue; }
            if (s->st[k] == MS_NONFINITE) { printf("!"); continue; }
            const int q = hi > lo ? (int)((s->v[k] - lo) / (hi - lo) * 7.999) : 3;
            printf("%s", bar[q < 0 ? 0 : q > 7 ? 7 : q]);
        }
        char b0[32], b1[32], b2[32], b3[32];
        fmtv(b0, 32, first), fmtv(b1, 32, lo), fmtv(b2, 32, hi), fmtv(b3, 32, last);
        printf("%*s first %s  min %s  max %s  last %s %s\n", s->n - a < 40 ? 40 - (s->n - a) : 0, "", b0, b1, b2, b3, s->unit ? s->unit : "");
    }
    int nna = 0;
    for (int i = 0; i < r->ns; i++) nna += r->s[i].na != nullptr;
    printf("  (? logging gap, ! non-finite; %d metrics n/a by design not shown)\n", nna);
}

static int cmd_report(int argc, char **argv)
{
    const char *dir = nullptr, *out = nullptr;
    int tv = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--term")) tv = 1;
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (argv[i][0] != '-' && !dir) dir = argv[i];
        else goto usage;
    }
    if (!dir) goto usage;
    mrun *r = mrun_load(dir);
    if (!r) return 2;
    hcheck c[64];
    const int worst = health_eval(r, c);
    int rc = 0;
    if (tv) term(r, c, worst);
    else {
        char p[2048];
        if (!out) snprintf(p, sizeof p, "%s/report.html", dir), out = p;
        rc = html(r, c, worst, out);
        if (!rc) printf("%s\n", out);
    }
    mrun_free(r);
    return rc;
usage:
    fprintf(stderr, "usage: ultra report RUN_DIR [--out FILE.html] [--term]\n");
    return 2;
}
ULTRA_CMD(report, cmd_report, "report RUN_DIR [--out FILE] [--term]: one static HTML page (charts, health, introspection) or a terminal view of a run");

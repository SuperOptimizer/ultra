/* Reading a run's metrics (mstream.h). */
#include "mstream.h"
#include "mon.h"
#include "json.h"
#include "fp.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

static const char *const kinds[] = {"step", "mon", "intro", "eval", "q", "probe", "src", "act"};
int mrun_kind(const char *k) { for (int i = 0; i < 8; i++) if (k && !strcmp(kinds[i], k)) return i; return -1; }

static char *dup0(const char *s) { return s ? strdup(s) : nullptr; }

static mseries *series(mrun *r, const char *key, int create)
{
    for (int i = 0; i < r->ns; i++) if (!strcmp(r->s[i].key, key)) return &r->s[i];
    if (!create) return nullptr;
    if (r->ns == r->cs) r->cs = r->cs ? 2 * r->cs : 64, r->s = realloc(r->s, (size_t)r->cs * sizeof *r->s);
    mseries *s = &r->s[r->ns++];
    memset(s, 0, sizeof *s);
    s->key = strdup(key);
    return s;
}
const mseries *mrun_get(const mrun *r, const char *key) { return series((mrun *)r, key, 0); }

static void def(mseries *s, const char *kind, const char *unit, const char *what, const char *na)
{
    free(s->kind), free(s->unit), free(s->what), free(s->na);
    s->kind = dup0(kind), s->unit = dup0(unit), s->what = dup0(what), s->na = dup0(na);
}
static void add(mseries *s, int step, double v, int st)
{
    if (s->n && s->step[s->n - 1] == step) {   /* the same step twice (a legacy merge, or a resumed run's repeated row): the later wins */
        s->v[s->n - 1] = v, s->st[s->n - 1] = (unsigned char)st;
        return;
    }
    if (s->n == s->cap) {
        s->cap = s->cap ? 2 * s->cap : 64;
        s->step = realloc(s->step, (size_t)s->cap * sizeof *s->step);
        s->v = realloc(s->v, (size_t)s->cap * sizeof *s->v);
        s->st = realloc(s->st, (size_t)s->cap);
    }
    s->step[s->n] = step, s->v[s->n] = v, s->st[s->n] = (unsigned char)st;
    s->n++;
}

int mrun_cfg_int(const char *cfg, const char *key, int dflt)
{
    const size_t kl = strlen(key);
    for (const char *p = cfg; p && *p; p = strchr(p, '\n') ? strchr(p, '\n') + 1 : nullptr) {
        while (*p == ' ' || *p == '\t') p++;
        if (!strncmp(p, key, kl) && (p[kl] == ' ' || p[kl] == '\t')) return atoi(p + kl + 1);
    }
    return dflt;
}
static void switches(mrun *r)
{
    const char *c = r->cfg ? r->cfg : "";
    r->w_sd = mrun_cfg_int(c, "w_sd", 0), r->w_mgm = mrun_cfg_int(c, "w_mgm", 0);
    if (r->w_sd) r->w_sd = mrun_cfg_int(c, "sd_terms", 3);   /* the terms that are on (bit 0 DINO + KoLeo, bit 1 iBOT): mon_na_reason's w_sd */
    /* targets default on when there is no self-distillation at all (train.c: data_open unless w_sd or w_mgm without w_tgt) */
    r->w_tgt = mrun_cfg_int(c, "w_tgt", !r->w_sd && !r->w_mgm);
    r->steps = mrun_cfg_int(c, "steps", 10000), r->log_every = mrun_cfg_int(c, "log_every", 10), r->intro_every = mrun_cfg_int(c, "intro_every", 500);
}

static double numv(const json *j, int *st)
{
    *st = MS_VAL;
    if (j->type == J_NUM || j->type == J_BOOL) return j->num;
    if (j->type == J_STR) {
        *st = MS_NONFINITE;
        if (!strcmp(j->str, "inf")) return INFINITY;
        if (!strcmp(j->str, "-inf")) return -INFINITY;
        return NAN;
    }
    *st = MS_NONFINITE;   /* null: never written by mon.c; a writer that did means "not a number" */
    return NAN;
}

/* the schema of the latest schema record: key -> (kind, unit, what, na) */
static void schema(mrun *r, const json *m)
{
    for (size_t i = 0; i < m->n; i++) {
        const json *d = m->items[i];
        mseries *s = series(r, m->keys[i], 1);
        def(s, json_str(json_get(d, "kind"), "step"), json_str(json_get(d, "unit"), ""), json_str(json_get(d, "what"), ""), json_str(json_get(d, "na"), nullptr));
        free(s->first);
        s->first = json_get(d, "first") ? strdup(json_str(json_get(d, "first"), "")) : nullptr;
    }
}

static void record(mrun *r, const json *j)
{
    const char *kind = json_str(json_get(j, "kind"), "");
    const int step = (int)json_num(json_get(j, "step"), -1);
    r->last_t = json_num(json_get(j, "t"), r->last_t);
    if (step > r->last_step) r->last_step = step;
    if (!strcmp(kind, "start")) {
        if (r->starts < 32) r->start_step[r->starts] = step;
        r->starts++;
        memset(r->since, 0, sizeof r->since);
        free(r->cfg), free(r->git), free(r->mcc), free(r->host), free(r->started);
        r->cfg = dup0(json_str(json_get(j, "cfg"), "")), r->git = dup0(json_str(json_get(j, "ultra_git"), "")), r->mcc = dup0(json_str(json_get(j, "mcc"), ""));
        r->host = dup0(json_str(json_get(j, "host"), "")), r->started = dup0(json_str(json_get(j, "started"), ""));
        r->unix0 = (long long)json_num(json_get(j, "unix"), 0), r->pid = (int)json_num(json_get(j, "pid"), 0), r->gpu = (int)json_num(json_get(j, "gpu"), -1);
        r->ended = 0;
        switches(r);
        return;
    }
    if (!strcmp(kind, "schema")) { const json *m = json_get(j, "metrics"); if (m && m->type == J_OBJ) schema(r, m); return; }
    if (!strcmp(kind, "event")) {
        r->e = realloc(r->e, (size_t)(r->ne + 1) * sizeof *r->e);
        mevent *e = &r->e[r->ne++];
        e->step = step, e->t = json_num(json_get(j, "t"), 0), e->ev = dup0(json_str(json_get(j, "ev"), "")), e->msg = dup0(json_str(json_get(j, "msg"), ""));
        if (!strcmp(e->ev, "end")) r->ended = 1, r->end_status = atoi(e->msg + (strncmp(e->msg, "status ", 7) ? 0 : 7));
        return;
    }
    const int k = mrun_kind(kind);
    if (k < 0) return;
    r->nrec[k]++;
    /* scalars: every number / non-finite string; arrays (an intro record's per-conv fields) apart */
    const json *names = json_get(j, "names");
    mintro *in = nullptr;
    if (names && names->type == J_ARR && k == 2) {   /* per-conv arrays of introspection; arrays of other kinds (src: per source) are not read yet */
        r->in = realloc(r->in, (size_t)(r->ni + 1) * sizeof *r->in);
        in = &r->in[r->ni++];
        memset(in, 0, sizeof *in);
        in->step = step, in->n = (int)names->n;
        in->names = calloc(names->n + 1, sizeof *in->names);
        for (size_t i = 0; i < names->n; i++) in->names[i] = strdup(json_str(names->items[i], "?"));
    }
    for (size_t i = 0; i < j->n; i++) {
        const char *key = j->keys[i];
        const json *v = j->items[i];
        if (!strcmp(key, "kind") || !strcmp(key, "step") || !strcmp(key, "t") || !strcmp(key, "names")) continue;
        if (v->type == J_ARR) {
            if (!in) continue;
            in->field = realloc(in->field, (size_t)(in->nf + 1) * sizeof *in->field);
            in->v = realloc(in->v, (size_t)(in->nf + 1) * sizeof *in->v);
            in->field[in->nf] = strdup(key);
            in->v[in->nf] = calloc((size_t)in->n + 1, sizeof **in->v);
            for (int c = 0; c < in->n && (size_t)c < v->n; c++) { int st; in->v[in->nf][c] = numv(v->items[c], &st); }
            in->nf++;
            continue;
        }
        if (v->type == J_OBJ) continue;
        mseries *s = series(r, key, 1);
        if (!s->kind) def(s, kind, "", "(not declared in the schema)", nullptr);
        int st;
        const double x = numv(v, &st);
        add(s, step, x, st);
    }
    /* gaps: declared for this kind, not n/a, absent from the record (the first record of the kind after a start excepted for mon_def_first's) */
    r->since[k]++;
    for (int i = 0; i < r->ns; i++) {
        mseries *s = &r->s[i];
        if (s->na || !s->kind || strcmp(s->kind, kind) || json_get(j, s->key)) continue;
        if (s->first && r->since[k] == 1) continue;
        add(s, step, NAN, MS_GAP);
    }
}

static int load_jsonl(mrun *r, const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    char *ln = nullptr;
    size_t cap = 0;
    ssize_t n;
    while ((n = getline(&ln, &cap, f)) > 0) {
        const int full = ln[n - 1] == '\n';
        json *j = json_parse(ln, (size_t)n);
        if (!j || j->type != J_OBJ) { if (full) r->bad_lines++; json_free(j); continue; }   /* a live run's last line may be partial */
        record(r, j);
        json_free(j);
    }
    free(ln);
    fclose(f);
    return 0;
}

/* ---------------- runs older than the stream: the TSVs ---------------- */
typedef struct { const char *file, *col, *key; double mul; } lmap;
static const lmap legacy[] = {
    {"log.tsv", "loss", "loss.tgt", 1}, {"log.tsv", "s/step", "time.step_s", 1}, {"log.tsv", "Mvox/s", "thru.mvox_s", 1},
    {"log.tsv", "loader_wait_%", "loader.wait_share", 0.01}, {"log.tsv", "non-finite", "nonfinite.tgt", 1}, {"log.tsv", "skipped", "skip.step", 1},
    {"ssl.tsv", "dino_koleo", "loss.dino", 1}, {"ssl.tsv", "ibot", "loss.ibot", 1}, {"ssl.tsv", "mgm", "loss.mgm", 1},
    {"ssl.tsv", "places/step", "ssl.places", 1}, {"ssl.tsv", "arenas/step", "ssl.arenas", 1}, {"ssl.tsv", "bad_draws", "loader.bad_draws", 1},
    {"ssl.tsv", "ssl_wait_s/step", "loader.ssl_wait_share", -1},   /* -1: divided by the row's s/step */
    {"ssl_mon.tsv", "emb_std", "mon.emb_std", 1}, {"ssl_mon.tsv", "ent_g", "mon.ent_g", 1}, {"ssl_mon.tsv", "ent_g_max", "mon.ent_g_max", 1},
    {"ssl_mon.tsv", "ent_d", "mon.ent_d", 1}, {"ssl_mon.tsv", "ent_d_max", "mon.ent_d_max", 1}, {"ssl_mon.tsv", "agree", "mon.agree", 1},
    {"ssl_mon.tsv", "koleo_nn", "mon.koleo_nn", 1}, {"ssl_mon.tsv", "rms_global", "grad.raw.global", 1}, {"ssl_mon.tsv", "rms_dense", "grad.raw.dense", 1},
    {"ssl_mon.tsv", "rms_mgm", "grad.raw.mgm", 1}, {"ssl_mon.tsv", "dino", "mon.loss.dino", 1}, {"ssl_mon.tsv", "koleo", "mon.loss.koleo", 1},
    {"ssl_mon.tsv", "ibot", "mon.loss.ibot", 1}, {"ssl_mon.tsv", "mgm", "mon.loss.mgm", 1}, {"ssl_mon.tsv", "trip", "mon.trip", 1},
    {"eval.tsv", "auc", "eval.auc", 1}, {"eval.tsv", "ap", "eval.ap", 1}, {"eval.tsv", "ink_vox", "eval.ink_vox", 1},
    {"eval.tsv", "papyrus_vox", "eval.papyrus_vox", 1}, {"eval.tsv", "void_mass_share", "eval.void_mass", 1}, {"eval.tsv", "void_mean_p_ink", "eval.void_mean", 1},
    {"eval.tsv", "auc_tile", "eval.auc_tile", 1},
};
enum { NLEG = sizeof legacy / sizeof *legacy };

/* the cfg text of a checkpoint: its header only (the tensors are not read) */
static char *ckpt_cfgtext(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    char mg[8];
    uint32_t hl = 0;
    char *t = nullptr;
    if (fread(mg, 1, 8, f) == 8 && !memcmp(mg, "ULTRACK1", 8) && fread(&hl, 4, 1, f) == 1 && hl < (1u << 26)) {
        char *h = malloc((size_t)hl + 1);
        if (fread(h, 1, hl, f) == hl) {
            h[hl] = 0;
            char *c = strstr(h, "\ncfg\n");
            if (c) t = strdup(c + 5);
        }
        free(h);
    }
    fclose(f);
    return t;
}

static int load_tsv(mrun *r, const char *dir, const char *file)
{
    char p[2048];
    snprintf(p, sizeof p, "%s/%s", dir, file);
    FILE *f = fopen(p, "r");
    if (!f) return -1;
    char *ln = nullptr, *cols[64];
    size_t cap = 0;
    int nc = 0, kind = !strcmp(file, "ssl_mon.tsv") ? 1 : !strcmp(file, "eval.tsv") ? 3 : 0;
    char hdr[4096] = "";
    while (getline(&ln, &cap, f) > 0) {
        ln[strcspn(ln, "\r\n")] = 0;
        if (ln[0] == '#') {
            if (!nc && !strncmp(ln, "# step", 6)) {   /* the first header line names the columns */
                snprintf(hdr, sizeof hdr, "%s", ln + 2);
                char *s = nullptr;
                for (char *w = strtok_r(hdr, "\t", &s); w && nc < 64; w = strtok_r(nullptr, "\t", &s)) cols[nc++] = w;
            }
            continue;
        }
        if (!nc) continue;
        double v[64];
        int nv = 0;
        char *s = nullptr;
        for (char *w = strtok_r(ln, "\t", &s); w && nv < 64; w = strtok_r(nullptr, "\t", &s)) v[nv++] = strtod(w, nullptr);
        if (nv < 2) continue;
        const int step = (int)v[0];
        if (step > r->last_step) r->last_step = step;
        r->nrec[kind]++;
        double sps = 0;
        for (int c = 1; c < nc && c < nv; c++) if (!strcmp(cols[c], "s/step")) sps = v[c];
        for (int c = 1; c < nc && c < nv; c++)
            for (int i = 0; i < NLEG; i++) {
                if (strcmp(legacy[i].file, file) || strcmp(legacy[i].col, cols[c])) continue;
                mseries *se = series(r, legacy[i].key, 1);
                if (se->na) continue;
                const double x = legacy[i].mul < 0 ? (sps > 0 ? v[c] / sps : NAN) : v[c] * legacy[i].mul;
                add(se, step, x, fp_isfinite(x) ? MS_VAL : MS_NONFINITE);
            }
        /* the declared keys of this file's kind that this file does not have (e.g. grad.scale.* in older ssl_mon.tsv) stay without
           points: a legacy run cannot show gaps */
    }
    free(ln);
    fclose(f);
    return 0;
}

static int load_legacy(mrun *r, const char *dir)
{
    char p[2048];
    snprintf(p, sizeof p, "%s/ckpt.bin", dir);
    r->cfg = ckpt_cfgtext(p);
    if (!r->cfg) {
        /* no checkpoint yet: the switches from what the files say (log.tsv's w_tgt-0 note; ssl.tsv exists: self-distillation on,
           both families assumed, which health's checks then hold the run to) */
        char t[256], q[2048];
        snprintf(q, sizeof q, "%s/log.tsv", dir);
        FILE *f = fopen(q, "r");
        int notgt = 0;
        while (f && fgets(t, sizeof t, f) && t[0] == '#') notgt |= strstr(t, "no labelled windows") != nullptr;
        if (f) fclose(f);
        snprintf(q, sizeof q, "%s/ssl.tsv", dir);
        f = fopen(q, "r");
        snprintf(t, sizeof t, "# switches inferred from the files (no checkpoint)\nw_tgt %d\nw_sd %d\nw_mgm %d\n", !notgt, f != nullptr, f != nullptr);
        if (f) fclose(f);
        r->cfg = strdup(t);
        r->inferred = 1;
    }
    switches(r);
    r->gpu = r->w_sd || r->w_mgm ? 0 : -1;   /* unknown in a legacy run; self-distillation is GPU only */
    /* the catalog's metrics with this run's n/a reasons, then the files */
    for (int i = 0; i < mon_ntrain; i++) {
        const mon_metric *t = &mon_train[i];
        def(series(r, t->key, 1), t->kind, t->unit, t->what, mon_na_reason(t->need, r->w_sd, r->w_mgm, r->w_tgt, r->gpu));
    }
    int any = 0;
    const char *files[] = {"log.tsv", "ssl.tsv", "ssl_mon.tsv", "eval.tsv"};
    for (int i = 0; i < 4; i++) any += !load_tsv(r, dir, files[i]);
    r->legacy = 1;
    r->starts = 1;
    return any ? 0 : -1;
}

mrun *mrun_load(const char *dir)
{
    mrun *r = calloc(1, sizeof *r);
    r->dir = strdup(dir);
    r->last_step = -1;
    r->gpu = -1;
    char p[2048];
    snprintf(p, sizeof p, "%s/metrics.jsonl", dir);
    struct stat sb;
    int rc;
    if (!stat(p, &sb)) rc = load_jsonl(r, p);
    else {
        snprintf(p, sizeof p, "%s/log.tsv", dir);
        if (stat(p, &sb)) { fprintf(stderr, "mstream: %s has neither metrics.jsonl nor log.tsv\n", dir); mrun_free(r); return nullptr; }
        rc = load_legacy(r, dir);
    }
    if (rc) { fprintf(stderr, "mstream: cannot read the metrics of %s\n", dir); mrun_free(r); return nullptr; }
    /* the catalog's n/a rules applied again with the switches of the manifest's cfg: a stream written by an older binary may declare
       a metric that this run's switches leave off (e.g. iBOT with cfg sd_terms 1); its values are then not judged */
    for (int i = 0; i < r->ns; i++) {
        mseries *se = &r->s[i];
        if (se->na) continue;
        for (int k = 0; k < mon_ntrain; k++) {
            if (strcmp(mon_train[k].key, se->key)) continue;
            const char *na = mon_na_reason(mon_train[k].need, r->w_sd, r->w_mgm, r->w_tgt, r->gpu);
            if (na) free(se->na), se->na = strdup(na), se->n = 0;
            break;
        }
    }
    r->age = difftime(time(nullptr), sb.st_mtime);
    return r;
}

void mrun_free(mrun *r)
{
    if (!r) return;
    for (int i = 0; i < r->ns; i++) {
        mseries *s = &r->s[i];
        free(s->key), free(s->kind), free(s->unit), free(s->what), free(s->na), free(s->first), free(s->step), free(s->v), free(s->st);
    }
    for (int i = 0; i < r->ne; i++) free(r->e[i].ev), free(r->e[i].msg);
    for (int i = 0; i < r->ni; i++) {
        mintro *in = &r->in[i];
        for (int c = 0; c < in->n; c++) free(in->names[c]);
        for (int f = 0; f < in->nf; f++) free(in->field[f]), free(in->v[f]);
        free(in->names), free(in->field), free(in->v);
    }
    free(r->s), free(r->e), free(r->in), free(r->dir), free(r->cfg), free(r->git), free(r->mcc), free(r->host), free(r->started);
    free(r);
}

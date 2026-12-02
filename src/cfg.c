#include "ultra.h"
#include "http.h"
#include "fp.h"
#include "ref.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int num(const char *s, double *v)
{
    char *e;
    *v = strtod(s, &e);
    return e != s && !*e;
}

/* 0 ok, -1 bad value, -2 unknown key */
static int line(cfg *c, char **t, int nt)
{
    if (!strcmp(t[0], "sample")) {
        if ((nt != 2 && nt != 3 && nt != 5) || c->nsamples == CFG_SAMPLES || (nt >= 3 && strcmp(t[2], "train") && strcmp(t[2], "test"))) return -1;
        double z[2] = {0, 0};
        for (int i = 0; i < 2 && nt == 5; i++)
            if (!num(t[3 + i], &z[i]) || !fp_isfinite(z[i]) || z[i] < 0 || z[i] > 0x7fffffff || z[i] != (int64_t)z[i]) return -1;
        if (nt == 5 && z[1] <= z[0]) return -1;
        const int k = c->nsamples++;
        c->samples[k].path = strdup(t[1]);
        c->samples[k].test = nt >= 3 && !strcmp(t[2], "test");
        c->samples[k].z0 = (int64_t)z[0], c->samples[k].z1 = (int64_t)z[1];
        return 0;
    }
    if (!strcmp(t[0], "reserved")) {   /* the reserved switch (data.h): allow | refuse */
        if (nt != 2 || (strcmp(t[1], "allow") && strcmp(t[1], "refuse"))) return -1;
        c->reserved = !strcmp(t[1], "allow");
        return 0;
    }
    if (!strcmp(t[0], "seed")) {
        char *e;
        c->seed = strtoull(nt == 2 ? t[1] : "", &e, 10);
        return nt == 2 && *t[1] >= '0' && *t[1] <= '9' && !*e ? 0 : -1;
    }
    static const char *keys[] = {"steps", "log_every", "eval_every", "ckpt_every", "loaders", "opt", "arenas", "rows", "intro_every", "eval_tiles"};
    int *dst[] = {&c->steps, &c->log_every, &c->eval_every, &c->ckpt_every, &c->loaders, &c->opt, &c->arenas, &c->rows, &c->intro_every, &c->eval_tiles};
    for (int i = 0; i < 10; i++) {
        double v;
        if (strcmp(t[0], keys[i])) continue;
        /* strtod also reads "nan" and "inf": finite and in range before the cast, which is undefined otherwise */
        if (nt != 2 || !num(t[1], &v) || !fp_isfinite(v) || v < (i == 5 || i == 8 || i == 9 ? 0 : 1) || v > 0x7fffffff || v != (int)v) return -1;
        *dst[i] = (int)v;
        return 0;
    }
    return -2;
}

cfg *cfg_parse(const char *text)
{
    cfg *c = calloc(1, sizeof *c);
    *c = (cfg){.text = strdup(text), .seed = 1, .steps = 10000, .log_every = 10, .eval_every = 1000, .ckpt_every = 1000, .loaders = 2, .opt = 2, .arenas = 1, .rows = 3, .intro_every = 500, .reserved = 1};
    char *buf = strdup(text), *save = nullptr;
    int ln = 0;
    for (char *l = strtok_r(buf, "\n", &save); l; l = strtok_r(nullptr, "\n", &save)) {
        ln++;
        char *t[8], *s2 = nullptr;
        int nt = 0;
        for (char *w = strtok_r(l, " \t\r", &s2); w && w[0] != '#'; w = strtok_r(nullptr, " \t\r", &s2))
            if (nt < 8) t[nt++] = w;
        if (!nt) continue;
        const int r = line(c, t, nt);
        if (r || c->opt > 2 || !ref_rows_ok(c->rows)) {
            fprintf(stderr, "cfg: line %d: %s '%s'\n", ln, r == -2 ? "unknown key" : "bad value for", t[0]);
            free(buf);
            cfg_free(c);
            return nullptr;
        }
    }
    free(buf);
    return c;
}

cfg *cfg_load(const char *path)
{
    uint8_t *b;
    const int64_t n = http_get(path, &b);
    if (n < 0) { fprintf(stderr, "cfg: cannot read %s\n", path); return nullptr; }
    char *t = malloc(n + 1);
    memcpy(t, b, n);
    t[n] = 0;
    free(b);
    cfg *c = cfg_parse(t);
    free(t);
    return c;
}

void cfg_free(cfg *c)
{
    if (!c) return;
    for (int i = 0; i < c->nsamples; i++) free(c->samples[i].path);
    free(c->text);
    free(c);
}

int test_cfg(void)
{
    const char *t = "# run\nseed 18446744073709551615\nsteps 7\nopt 0\nloaders 3\nlog_every 2\neval_every 4\nckpt_every 5\nsample /a/b train\nsample /c test\nrows 19\n";
    cfg *c = cfg_parse(t);
    int bad = !c || strcmp(c->text, t) || c->seed != UINT64_MAX || c->steps != 7 || c->opt != 0 || c->loaders != 3 || c->log_every != 2 ||
              c->eval_every != 4 || c->ckpt_every != 5 || c->nsamples != 2 || strcmp(c->samples[0].path, "/a/b") || c->samples[0].test ||
              !c->samples[1].test || c->rows != 19;
    cfg_free(c);
    c = cfg_parse("sample /x\n");
    bad |= !c || c->opt != 2 || c->seed != 1 || c->loaders != 2 || c->samples[0].test || c->rows != 3 || c->eval_tiles != 0 || c->samples[0].z1 != 0 ||
           c->reserved != 1;
    cfg_free(c);
    c = cfg_parse("sample /v train 100 228\nsample /v test 100 228\neval_tiles 64\n");
    bad |= !c || c->nsamples != 2 || c->samples[0].test || c->samples[0].z0 != 100 || c->samples[0].z1 != 228 || !c->samples[1].test || c->samples[1].z1 != 228 || c->eval_tiles != 64;
    cfg_free(c);
    /* the reserved switch: allow by default (above), refuse when asked */
    c = cfg_parse("reserved refuse\n");
    bad |= !c || c->reserved != 0;
    cfg_free(c);
    c = cfg_parse("reserved allow\n");
    bad |= !c || c->reserved != 1;
    cfg_free(c);
    /* typos, bad values and every removed architecture / optimiser / sampler key are refused */
    const char *e[] = {"stpes 5\n", "steps abc\n", "steps 0\n", "opt 3\n", "seed -1\n", "sample /x val\n", "channels 32\n", "lr 1e-3\n",
                       "warmup 10\n", "precision fp4\n", "dilations 1 2\n", "size 8 8 8 1\n", "batch 1\n", "holdout 0.1\n", "threads 4\n", "rows 4\n", "rows 33\n",
                       "sample /x train 5\n", "sample /x train 9 9\n", "sample /x test -1 4\n", "sample /x 1 2\n", "eval_tiles -1\n",
                       "reserved\n", "reserved yes\n", "reserved allow refuse\n"};
    for (int i = 0; i < (int)(sizeof e / sizeof *e); i++) { c = cfg_parse(e[i]); bad |= c != nullptr; cfg_free(c); }
    return bad;
}
ULTRA_TEST(cfg);

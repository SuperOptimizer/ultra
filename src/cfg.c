#include "ultra.h"
#include "http.h"
#include "fp.h"
#include "ref.h"
#include "opt.h"   /* OM_* */
#include "wdesc.h"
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
    if (!strcmp(t[0], "ssl_views")) {   /* where the SSL loader's views are made (ssl_views.h): cpu (the default) | gpu */
        if (nt != 2 || (strcmp(t[1], "cpu") && strcmp(t[1], "gpu"))) return -1;
        c->ssl_views = !strcmp(t[1], "gpu");
        return 0;
    }
    if (!strcmp(t[0], "seed")) {
        char *e;
        c->seed = strtoull(nt == 2 ? t[1] : "", &e, 10);
        return nt == 2 && *t[1] >= '0' && *t[1] <= '9' && !*e ? 0 : -1;
    }
    static const char *keys[] = {"steps", "log_every", "eval_every", "ckpt_every", "loaders", "opt", "arenas", "rows", "intro_every", "eval_tiles", "w_sd", "w_mgm", "w_tgt", "places", "long_every", "mon_every", "trip_stop", "ssl_kd", "ssl_dq_from", "mask_noise", "sd_terms", "teacher_frozen", "ibot_mode", "ibot_nograd", "ibot_depth", "upd_log", "watch_every", "watch_draws", "ssl_kg", "ssl_gq", "spec_var", "ssl_global", "recompute", "eval_raw", "slab", "resume_data_change", "test_margin_um", "held_regions", "init_restd", "head_warm", "opt_map", "vic", "mgm_d1", "dino_edge", "ssl_balfade", "ssl_headnorm", "anchor_levels"};
    int *dst[] = {&c->steps, &c->log_every, &c->eval_every, &c->ckpt_every, &c->loaders, &c->opt, &c->arenas, &c->rows, &c->intro_every, &c->eval_tiles, &c->w_sd, &c->w_mgm, &c->w_tgt, &c->places, &c->long_every, &c->mon_every, &c->trip_stop, &c->ssl_kd, &c->ssl_dq_from, &c->mask_noise, &c->sd_terms, &c->teacher_frozen, &c->ibot_mode, &c->ibot_nograd, &c->ibot_depth, &c->upd_log, &c->watch_every, &c->watch_draws, &c->ssl_kg, &c->ssl_gq, &c->spec_var, &c->ssl_global, &c->recompute, &c->eval_raw, &c->slab, &c->resume_data_change, &c->test_margin_um, &c->held_regions, &c->init_restd, &c->head_warm, &c->opt_map, &c->vic, &c->mgm_d1, &c->dino_edge, &c->ssl_balfade, &c->ssl_headnorm, &c->anchor_levels};
    static const int lo[] = {1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, -1, 0, 1, 0, 0, 0, 0, 0, 0, 2, 0, -1, 0, 64, -1, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, hi[sizeof keys / sizeof *keys] = {[30] = 15, [10] = 1, [11] = 1, [12] = 1, [16] = 1, [19] = 1, [20] = 3, [21] = 1, [22] = 3, [23] = 1, [31] = 0, [33] = 1, [35] = 1, [37] = 1, [38] = 1, [40] = OM_ORC, [41] = 1, [42] = 1, [43] = 1, [44] = 1, [45] = 1, [46] = 62};   /* hi 0: no bound */
    /* hi is sized to the keys: a key past the last bound reads 0 (no bound), not past the array */
    static_assert(sizeof lo / sizeof *lo == sizeof keys / sizeof *keys, "a lower bound per key");
    for (int i = 0; i < (int)(sizeof keys / sizeof *keys); i++) {
        double v;
        if (strcmp(t[0], keys[i])) continue;
        /* strtod also reads "nan" and "inf": finite and in range before the cast, which is undefined otherwise */
        if (nt != 2 || !num(t[1], &v) || !fp_isfinite(v) || v < lo[i] || v > (hi[i] ? hi[i] : 0x7fffffff) || v != (int)v) return -1;
        *dst[i] = (int)v;
        return 0;
    }
    static const char *skeys[] = {"ssl_roots", "corpus_root", "ssl_index", "ssl_norm", "ssl_eq", "ssl_exclude", "ssl_held", "watch", "health_stop", "zarr_cache", "init"};
    char **sdst[] = {&c->ssl_roots, &c->corpus_root, &c->ssl_index, &c->ssl_norm, &c->ssl_eq, &c->ssl_exclude, &c->ssl_held, &c->watch, &c->health_stop, &c->zarr_cache, &c->init};
    for (int i = 0; i < (int)(sizeof skeys / sizeof *skeys); i++) {
        if (strcmp(t[0], skeys[i])) continue;
        if (nt > 2) return -1;
        free(*sdst[i]);
        *sdst[i] = strdup(nt == 2 ? t[1] : "");   /* the key alone: the empty list (ssl_held: no held-out scan) */
        return 0;
    }
    if (!strcmp(t[0], "tgt_kinds")) {   /* comma list of ink, surface, fibre, lasagna */
        static const char *kn[] = {[WK_INK] = "ink", [WK_SURFACE] = "surface", [WK_FIBRE] = "fibre", [WK_LASAGNA] = "lasagna"};
        if (nt != 2) return -1;
        unsigned m = 0;
        char *b = strdup(t[1]), *sv = nullptr;
        for (char *w = strtok_r(b, ",", &sv); w; w = strtok_r(nullptr, ",", &sv)) {
            int k = WK_INK;
            while (k <= WK_LASAGNA && strcmp(w, kn[k])) k++;
            if (k > WK_LASAGNA) { free(b); return -1; }
            m |= 1u << k;
        }
        free(b);
        if (!m) return -1;
        c->tgt_kinds = m;
        return 0;
    }
    return -2;
}

cfg *cfg_parse(const char *text)
{
    cfg *c = calloc(1, sizeof *c);
    *c = (cfg){.text = strdup(text), .seed = 1, .steps = 10000, .log_every = 10, .eval_every = 1000, .ckpt_every = 1000, .loaders = 0, .opt = 2, .arenas = 1, .rows = 3, .intro_every = 500, .reserved = 1,
            .w_tgt = 1, .places = 1, .mon_every = 100, .trip_stop = 1, .ssl_dq_from = -1, .sd_terms = 3, .tgt_kinds = 1u << WK_INK, .watch_every = 500, .watch_draws = 64, .recompute = -1, .test_margin_um = CFG_TEST_MARGIN_UM, .held_regions = 1, .dino_edge = 1};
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
        if (r || c->opt > 2 || !ref_rows_ok(c->rows) || c->ssl_global % 32) {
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

/* what a resume must keep (train.c): the training data (every sample line: path, split, z range, in order; test_margin_um), the head rows and
   the target kinds. 0: the same, or the cfg says resume_data_change 1; else 1 and the first difference in why */
int cfg_resume_check(const char *old_text, const cfg *c, char *why, size_t n)
{
    if (c->resume_data_change) return 0;
    cfg *o = old_text ? cfg_parse(old_text) : nullptr;
    int d = 0;
    if (!o) d = (snprintf(why, n, "the resumed checkpoint's cfg %s, so its training data cannot be compared", old_text ? "does not parse in this build" : "is not recorded"), 1);
    else if (o->nsamples != c->nsamples) d = (snprintf(why, n, "the cfg has %d sample lines, the resumed checkpoint's %d", c->nsamples, o->nsamples), 1);
    for (int i = 0; o && !d && i < c->nsamples; i++) {
        const typeof(c->samples[0]) *a = &o->samples[i], *b = &c->samples[i];
        if (strcmp(a->path, b->path) || a->test != b->test || a->z0 != b->z0 || a->z1 != b->z1) {
            snprintf(why, n, "sample line %d is '%s %s %lld %lld', the resumed checkpoint's '%s %s %lld %lld'", i + 1, b->path, b->test ? "test" : "train",
                     (long long)b->z0, (long long)b->z1, a->path, a->test ? "test" : "train", (long long)a->z0, (long long)a->z1);
            d = 1;
        }
    }
    if (o && !d && o->rows != c->rows) d = (snprintf(why, n, "rows %d, the resumed checkpoint's %d", c->rows, o->rows), 1);
    if (o && !d && o->tgt_kinds != c->tgt_kinds) d = (snprintf(why, n, "tgt_kinds differ from the resumed checkpoint's"), 1);
    if (o && !d && o->held_regions != c->held_regions) d = (snprintf(why, n, "held_regions %d, the resumed checkpoint's %d", c->held_regions, o->held_regions), 1);
    if (o && !d && o->test_margin_um != c->test_margin_um) d = (snprintf(why, n, "test_margin_um %d, the resumed checkpoint's %d", c->test_margin_um, o->test_margin_um), 1);
    cfg_free(o);
    return d;
}

void cfg_free(cfg *c)
{
    if (!c) return;
    for (int i = 0; i < c->nsamples; i++) free(c->samples[i].path);
    free(c->ssl_roots); free(c->corpus_root); free(c->ssl_index); free(c->ssl_norm); free(c->ssl_eq); free(c->ssl_exclude); free(c->ssl_held); free(c->watch); free(c->health_stop); free(c->zarr_cache); free(c->init);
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
    bad |= !c || c->opt != 2 || c->seed != 1 || c->loaders != 0 || c->samples[0].test || c->rows != 3 || c->eval_tiles != 0 || c->samples[0].z1 != 0 ||
           c->reserved != 1 || c->ssl_views != 0;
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
    c = cfg_parse("ssl_views gpu\n");   /* views on the device; cpu by default (the parse above) */
    bad |= !c || c->ssl_views != 1;
    cfg_free(c);
    c = cfg_parse("ssl_views maybe\n");
    bad |= c != nullptr;
    cfg_free(c);
    /* the self-distillation keys */
    c = cfg_parse("w_sd 1\nw_mgm 1\nw_tgt 0\nplaces 3\nlong_every 4\nssl_eq /e.json\nssl_held\ntgt_kinds ink,fibre\nssl_global 160\n");
    bad |= !c || c->w_sd != 1 || c->w_mgm != 1 || c->w_tgt || c->places != 3 || c->ssl_global != 160 || c->long_every != 4 || !c->ssl_eq || strcmp(c->ssl_eq, "/e.json") ||
           !c->ssl_held || *c->ssl_held || c->corpus_root || c->tgt_kinds != (1u << WK_INK | 1u << WK_FIBRE);
    cfg_free(c);
    c = cfg_parse("steps 1\n");
    bad |= !c || c->w_sd || c->w_mgm || c->w_tgt != 1 || c->places != 1 || c->long_every || c->tgt_kinds != 1u << WK_INK;
    cfg_free(c);
    c = cfg_parse("init /x.bin\ninit_restd 1\nhead_warm 200\n");   /* fine-tune from SSL weights: LSUV rescale, head-only warm-up (train.c) */
    bad |= !c || c->init_restd != 1 || c->head_warm != 200;
    c = cfg_parse("opt_map 2\n");   /* the matrices' polar map (opt.h OM_*): the quintic by default */
    bad |= !c || c->opt_map != OM_ORC;
    cfg_free(c);
    c = cfg_parse("vic 1\nmgm_d1 1\nssl_headnorm 1\nanchor_levels 62\n");   /* the pretraining-health terms (ssl_aux.h), off by default */
    bad |= !c || c->vic != 1 || c->mgm_d1 != 1 || c->ssl_headnorm != 1 || c->anchor_levels != 62;
    cfg_free(c);
    c = cfg_parse("seed 1\n");
    bad |= !c || c->dino_edge != 1 || c->ssl_balfade;   /* defaults: global crops' DINO tokens leave out their edge cells; no fade cap */
    cfg_free(c);
    c = cfg_parse("ssl_balfade 1\ndino_edge 0\n");
    bad |= !c || c->ssl_balfade != 1 || c->dino_edge;
    cfg_free(c);
    c = cfg_parse("zarr_cache /data/zc\n");   /* the disk cache of zarr arrays read over https (data.c ct_open); none by default */
    bad |= !c || !c->zarr_cache || strcmp(c->zarr_cache, "/data/zc");
    cfg_free(c);
    /* a resume's data check: the same text passes; a changed sample split, z range, path, count, rows or margin is refused unless
       resume_data_change 1; other keys may change */
    {
        const char *base = "sample /a train\nsample /b test\nrows 3\nsteps 10\n";
        const char *same[] = {"sample /a train\nsample /b test\nrows 3\nsteps 20\nlog_every 5\n", "sample /a train\nsample /b test\nsample /c train\nresume_data_change 1\n"};
        const char *diff[] = {"sample /a train\nsample /b train\n", "sample /a train\n", "sample /a train\nsample /c test\n", "sample /a train\nsample /b test\nrows 19\n",
                              "sample /a train\nsample /b test\ntest_margin_um 0\n", "sample /a train 0 10\nsample /b test\n"};
        char why[300];
        for (int i = 0; i < 2; i++) { c = cfg_parse(same[i]); bad |= !c || cfg_resume_check(base, c, why, sizeof why) != 0; cfg_free(c); }
        for (int i = 0; i < 6; i++) { c = cfg_parse(diff[i]); bad |= !c || cfg_resume_check(base, c, why, sizeof why) != 1; cfg_free(c); }
        c = cfg_parse(base);
        bad |= !c || c->opt_map != OM_QUINTIC || cfg_resume_check("chanels 3\n", c, why, sizeof why) != 1 || cfg_resume_check(nullptr, c, why, sizeof why) != 1 || c->test_margin_um != CFG_TEST_MARGIN_UM;
        cfg_free(c);
    }
    /* typos, bad values and every removed architecture / optimiser / sampler key are refused */
    const char *e[] = {"stpes 5\n", "steps abc\n", "steps 0\n", "opt 3\n", "seed -1\n", "sample /x val\n", "channels 32\n", "lr 1e-3\n",
                       "warmup 10\n", "precision fp4\n", "dilations 1 2\n", "size 8 8 8 1\n", "batch 1\n", "holdout 0.1\n", "threads 4\n", "rows 4\n", "rows 33\n", "ssl_global 100\n", "ssl_global 32\n",
                       "sample /x train 5\n", "sample /x train 9 9\n", "sample /x test -1 4\n", "sample /x 1 2\n", "eval_tiles -1\n", "slab -2\n", "vic 2\n", "mgm_d1 -1\n", "ssl_headnorm 2\n", "anchor_levels 63\n", "init_restd 2\n", "head_warm -1\n",
                       "reserved\n", "reserved yes\n", "reserved allow refuse\n", "resume_data_change 2\n", "test_margin_um -1\n", "eval_raw 7\n", "opt_map 3\n", "opt_map -1\n",

                       "w_sd 2\n", "w_mgm -1\n", "places 0\n", "tgt_kinds ink,colour\n", "tgt_kinds\n", "ssl_eq a b\n"};
    for (int i = 0; i < (int)(sizeof e / sizeof *e); i++) { c = cfg_parse(e[i]); bad |= c != nullptr; cfg_free(c); }
    return bad;
}
ULTRA_TEST(cfg);

/* The training loop (NETSPEC 7): a step is net_grad on one window, or on cfg `arenas` windows with their gradients summed
   (net_accum), then net_apply; the step size is the optimiser's (no schedule here). With w_sd / w_mgm (docs/SSL.md 5) the
   self-distillation arenas of ssl_train.c join each step's sum after the labelled windows; w_tgt 0: no labelled windows. */
#include "data.h"
#include "ssl_train.h"
#include "gopt.h"
#include "net_gpu.h"
#include "ssl_head.h"
#include "ref.h"
#include "mon.h"
#include "intro.h"
#include "health.h"
#include <cuda_runtime_api.h>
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

static int targc;   /* the command line, for the run manifest (mon.h) */
static char **targv;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

/* best: the best evaluation AUC so far of a run without the ink probe (the ckpt-best.bin rule; a resume keeps it); not finite: none yet */
static int save(const net *n, const data *d, ssl_train *st, const cfg *c, int step, const char *out, const char *name, double best)
{
    ckpt *k = ckpt_new();
    char *man = d ? data_manifest(d) : strdup("");
    const size_t len = strlen(man) + strlen(c->text) + 512;
    char bl[64] = "";
    if (fp_isfinite(best)) snprintf(bl, sizeof bl, "best_eval_auc %.17g\n", best);
    k->header = malloc(len);
    snprintf(k->header, len, "step %d\nseed %llu\nopt %d\nnet %d\nultra %s\nmcc %s\nsaw_reserved %d\n%s%scfg\n%s", step, (unsigned long long)c->seed, c->opt,
             NET_VERSION, mon_git(), ckpt_mcc(), reserved_saw(), bl, man, c->text);
    free(man);
    net_save(n, k);
    if (st) ssl_train_save(st, k);
    char p[1100];
    snprintf(p, sizeof p, "%s/%s", out, name);
    const int r = ckpt_write(k, p);
    ckpt_free(k);
    return r;
}

/* a window with loss weight: a voxel of CT (net_grad masks ct 0) with a weight */
static int win_weighted(const win *w)
{
    const size_t V = (size_t)w->n[0] * w->n[1] * w->n[2];
    for (size_t v = 0; v < V; v++) if (w->ct[v] && w->wt[v]) return 1;
    return 0;
}

/* a run directory that already holds a run: its log or its checkpoint */
static int has_run(const char *out)
{
    char p[1100];
    struct stat st;
    snprintf(p, sizeof p, "%s/log.tsv", out);
    if (!stat(p, &st)) return 1;
    snprintf(p, sizeof p, "%s/ckpt.bin", out);
    return !stat(p, &st);
}

/* windows of side n (WIN in a real run); resume: a checkpoint of this run to continue from */
int train_run(const cfg *c, const int n[3], const char *out, const char *resume, int gpu)
{
    mkdir(out, 0777);
    const double t00 = now();
    ckpt *rk = resume ? ckpt_read(resume) : nullptr;
    if (resume && !rk) { fprintf(stderr, "train: cannot read checkpoint %s\n", resume); return 1; }
    /* a start at step 0 writes log.tsv / eval.tsv afresh: never over another run's (a crashed run restarted by mistake, an init run into the
       directory of the run it starts from). Resume that run, or give another --out */
    if (!rk && has_run(out)) {
        fprintf(stderr, "train: %s already holds a run (log.tsv or ckpt.bin): resume it with --resume, or give another --out\n", out);
        return 1;
    }
    /* the metrics stream (mon.h): the manifest, the schema of this run (what is n/a and why), then a record per log row, monitor row,
       introspection step, eval and event. Opened before the data so that a failed start ends the stream with its reason */
    const int tgt = c->w_tgt || (!c->w_sd && !c->w_mgm);   /* labelled windows: data_open below */
    mon *mo = mon_open(out, c, rk ? atoi(ckpt_key(rk, "step")) : 0, resume, gpu, targc, targv);
    mon_def_train(mo, c->w_sd ? c->sd_terms : 0, c->w_mgm, tgt, gpu);   /* the schema record is written after ssl_train_open: ssl-d's watch declares its keys there */
#define FAIL_START(why) do { mon_end(mo, 0, 1, why); mon_close(mo); } while (0)
    /* cfg init (weights only, step 0); a resume continues its own run and ignores it */
    ckpt *ik = c->init && !rk ? ckpt_read(c->init) : nullptr;
    if (c->init && !rk && !ik) { fprintf(stderr, "train: cannot read the init checkpoint %s\n", c->init); FAIL_START("cannot read the init checkpoint"); return 1; }
    /* the reserved switch before any data is opened (its limits follow the mode, the SSL loader's included), its line on stdout and in the
       stream; the saw_reserved of the checkpoint the weights come from (the resumed one, or the init one) carries over or is refused;
       run.json's saw_reserved follows every checkpoint */
    if (reserved_begin(c, rk ? ckpt_key(rk, "saw_reserved") : ik ? ckpt_key(ik, "saw_reserved") : nullptr, mo)) {
        ckpt_free(rk), ckpt_free(ik);
        FAIL_START(ik ? "reserved refuse: the init checkpoint saw reserved regions" : "reserved refuse: the resumed checkpoint saw reserved regions");
        return 1;
    }
    /* a resume continues the run it was started as: its training data (sample lines, their split and z ranges, test_margin_um), head rows and
       target kinds as the checkpoint's cfg has them, unless the cfg says resume_data_change 1 */
    if (rk) {
        char why[600];
        if (cfg_resume_check(ckpt_cfg(rk), c, why, sizeof why)) {
            fprintf(stderr, "train: refused: %s (resume_data_change 1 in the cfg allows it)\n", why);
            ckpt_free(rk);
            FAIL_START("the cfg's training data differs from the resumed checkpoint's");
            return 1;
        }
    }
    mon_reserved(mo, reserved_saw());
    /* the labelled windows (w_tgt); a run of self-distillation alone has none */
    data *d = tgt ? data_open(c, n) : nullptr;
    if (!d && tgt) { ckpt_free(rk); FAIL_START("data_open failed"); return 1; }
    const double topen = now() - t00;
    if (c->w_mgm && !c->mgm_d1 && c->rows < REF_ROW_GREY + SSL_BINS) { fprintf(stderr, "train: w_mgm needs the grey row group: rows %d or more\n", REF_ROW_GREY + SSL_BINS); data_close(d); ckpt_free(rk), ckpt_free(ik); FAIL_START("w_mgm needs rows 19 or more"); return 1; }
    net *m = net_open_k(gpu, c->seed, c->rows);
    if (!m) { data_close(d); ckpt_free(rk), ckpt_free(ik); FAIL_START("net_open failed"); return 1; }
    if (c->spec_var && gpu < 0) { net_close(m); data_close(d); ckpt_free(rk), ckpt_free(ik); FAIL_START("spec_var needs the GPU net"); return 1; }
    net_set_spec(m, c->spec_var);   /* before the first pack (gnet_pcv) */
    int step = 0;
    if (c->init_restd && !rk && (!ik || !d)) fprintf(stderr, "train: init_restd ignored (it needs init and labelled windows)\n");
    if (ik) {   /* weights only: step 0 and a fresh optimiser */
        /* net_load reads the optimiser state as the checkpoint's kind has it (then dropped): the init checkpoint's kind first */
        const char *ko = ckpt_key(ik, "opt");
        net_opt(m, ko && atoi(ko) >= 0 && atoi(ko) <= 2 ? atoi(ko) : c->opt);
        enum { RW = 2 };   /* init_restd: training windows far from the run's own (window indices from 2^40) */
        win rw[RW] = {};
        const uint8_t *rct[RW];
        int rn[RW][3];
        double rtgt[REF_HEAD];
        const int restd = c->init_restd && d;
        if (restd) {   /* the reference: this run's own random initialisation, before the checkpoint replaces it */
            for (int k = 0; k < RW; k++) data_window(d, ((uint64_t)1 << 40) + (uint64_t)k, &rw[k]), rct[k] = rw[k].ct, memcpy(rn[k], rw[k].n, sizeof rn[k]);
            net_actrms(m, rct, (const int (*)[3])rn, RW, rtgt);
        }
        net_load(m, ik);
        /* the weights were trained for the checkpoint's spec variant, which net_load takes: the cfg must say the same, or the stored cfg and
           every later resume would name another function than the weights compute */
        if (net_spec(m) != c->spec_var) {
            fprintf(stderr, "train: refused: the init checkpoint's spec variant is %d, the cfg's spec_var %d\n", net_spec(m), c->spec_var);
            for (int k = 0; k < RW; k++) win_free(&rw[k]);
            net_close(m); data_close(d); ckpt_free(ik);
            FAIL_START("spec_var differs from the init checkpoint's");
            return 1;
        }
        net_set_seed(m, c->seed);   /* net_load set the checkpoint's seed: this run keeps its own rounding streams */
        fprintf(stderr, "train: init from %s (its step %s, saw_reserved %s): the net's weights only, step 0, a fresh optimiser\n", c->init,
                ckpt_key(ik, "step") ? ckpt_key(ik, "step") : "?", ckpt_key(ik, "saw_reserved") ? ckpt_key(ik, "saw_reserved") : "not recorded");
        if (restd) {
            const double t = now();
            double m0[REF_HEAD], fac[REF_HEAD];
            net_actrms(m, rct, (const int (*)[3])rn, RW, m0);
            const int off = net_restd(m, rct, (const int (*)[3])rn, RW, rtgt, fac);
            fprintf(stderr, "train: init_restd on %d windows, %.1f s, %d convs still off by > 10 %%; conv: rms of init / of the random init -> factor\n", RW, now() - t, off);
            for (int i = 0; i < REF_HEAD; i++) fprintf(stderr, "  %-4s %8.3g / %8.3g -> %.3g%s", intro_name(i), m0[i], rtgt[i], fac[i], i % 4 == 3 || i == REF_HEAD - 1 ? "\n" : "");
            mon_event(mo, 0, "init_restd", "%d convs rescaled to the random init's activation RMS, %d still off by > 10 %%", REF_HEAD, off);
            for (int k = 0; k < RW; k++) win_free(&rw[k]);
        }
        ckpt_free(ik);
    }
    net_opt_map(m, c->opt_map);   /* (before net_opt: kept by every later net_opt) */
    net_opt(m, c->opt);
    double best = NAN;   /* a run without the ink probe: the best evaluation AUC so far (ckpt-best.bin); a resume continues it, an init starts afresh */
    if (rk) {
        net_load(m, rk);
        step = atoi(ckpt_key(rk, "step"));
        if (ckpt_key(rk, "best_eval_auc")) best = strtod(ckpt_key(rk, "best_eval_auc"), nullptr);
        if (net_spec(m) != c->spec_var) { net_close(m); data_close(d); ckpt_free(rk); FAIL_START("spec_var differs from the resumed checkpoint's"); return 1; }
    }
    ssl_train *st = ssl_train_open(c, m, out, rk, mo);   /* w_sd / w_mgm: the self-distillation part of every step; it puts into the stream too */
    ckpt_free(rk);
    if (!st && (c->w_sd || c->w_mgm)) { FAIL_START("ssl_train_open failed"); return 1; }
#undef FAIL_START
    mon_schema(mo);
    /* health in-process at each mon row (health.h): verdict changes as events and stderr lines; a FAIL of a cfg health_stop rule ends the run */
    hlive *hl = mo ? health_live_open(out, c->health_stop, c->trip_stop) : nullptr;
    /* the memory / time knob of every training call; with self-distillation ssl_train_open has set gnet_budget, so auto (-1) picks
       within the measured arena budget */
    if (net_gnet(m)) gnet_recompute(net_gnet(m), c->recompute);
    intro *io = c->intro_every > 0 ? intro_open(net_gnet(m)) : nullptr;   /* GPU only (net_gnet is nullptr on the CPU) */
    char p[1100];
    snprintf(p, sizeof p, "%s/log.tsv", out);
    FILE *log = fopen(p, step ? "a" : "w");
    snprintf(p, sizeof p, "%s/eval.tsv", out);
    FILE *ev = fopen(p, step ? "a" : "w");
    if (!log || !ev) { fprintf(stderr, "train: cannot write in %s\n", out); return 1; }
    FILE *evr = nullptr;   /* cfg eval_raw: the evals of the raw weights */
    if (c->eval_raw) {
        snprintf(p, sizeof p, "%s/eval_raw.tsv", out);
        evr = fopen(p, step ? "a" : "w");
        if (evr && !step) fprintf(evr, "# the raw weights (not the inference EMA)\n# step\tauc\tap\tink_vox\tpapyrus_vox\tvoid_mass_share\tvoid_mean_p_ink\tprecision_at_ink_fraction\tsoft_ce\tauc_tile\n");
    }
    if (!step) {
        fprintf(log, "# step\tloss\ts/step\tMvox/s\tloader_wait_%%\tnon-finite\tskipped\n");
        if (!d) fprintf(log, "# no labelled windows (w_tgt 0): loss is nan; Mvox/s counts the self-distillation arenas, their losses are in ssl.tsv\n");
        fprintf(ev, "# step\tauc\tap\tink_vox\tpapyrus_vox\tvoid_mass_share\tvoid_mean_p_ink\tprecision_at_ink_fraction\tsoft_ce\tauc_tile\n");
    }
    const int na = d ? c->arenas : 0;   /* labelled windows per step: window s na + k is arena k of step s */
    const int acc = na > 1 || st;      /* gradients summed over the step's arenas */
    loader *l = d ? loader_open(d, (uint64_t)step * na, data_loaders(d), data_loaders(d) + 1) : nullptr;   /* one window ahead per loader: host RAM (data_open's estimate) */
    ssl_stats ss = {};
    double t0 = now(), w0 = 0, lsum = 0, vox = 0;
    int nl = 0, bad = 0, ns = 0, skips = 0, nskipev = 0, nzw = 0;
    int sn[3] = {0, 0, 0}, sS = 0;   /* cfg slab: the last window shape and its slab size (0: whole) */
    if (c->slab && !net_gnet(m)) fprintf(stderr, "train: cfg slab ignored on the CPU reference net\n");
    for (int s = step; s < c->steps; s++) {
        const int in = io && mon_intro_due(mo, s + 1);
        if (in) intro_begin(io);
        if (acc) net_accum(m, 0);
        int lbad = 0;   /* a labelled window of this step has a non-finite loss */
        for (int k = 0; k < na; k++) {
            win w = {};
            loader_next(l, &w);
            if (s == step && !k) fprintf(stderr, "train: data open %.1f s, first window %.1f s after the start, %d loader threads\n", topen, now() - t00, data_loaders(d));
            /* the rounding draws of an arena: its own stream of the step (arena 0: the step's, as with one window) */
            if (c->slab && net_gnet(m) && memcmp(sn, w.n, sizeof sn)) {   /* cfg slab: the slab size of this window shape, once */
                memcpy(sn, w.n, sizeof sn);
                sS = gnet_slab_plan(net_gnet(m), w.n, c->slab);
                if (sS < 0) {
                    fprintf(stderr, "train: a %dx%dx%d window does not fit the GPU, %s\n", w.n[0], w.n[1], w.n[2], c->slab > 0 ? "in the cfg's slabs" : "whole or in z-slabs");
                    mon_end(mo, s, 1, "the window does not fit, whole or in z-slabs");
                    mon_close(mo);
                    return 1;
                }
                if (sS) fprintf(stderr, "train: %dx%dx%d windows in z-slabs of %d planes (cfg slab %d)\n", w.n[0], w.n[1], w.n[2], sS, c->slab);
                else fprintf(stderr, "train: %dx%dx%d windows whole (cfg slab %d: they fit)\n", w.n[0], w.n[1], w.n[2], c->slab);
            }
            const double loss = sS ? gnet_grad_slab(net_gnet(m), w.ct, w.set, w.wt, w.n, (uint64_t)s | (uint64_t)k << 40, sS)
                                   : net_grad(m, w.ct, w.set, w.wt, w.n, (uint64_t)s | (uint64_t)k << 40);
            /* a window with no loss weight (every voxel masked or without a target) gives loss 0 and no gradient: not in the logged mean */
            if (!fp_isfinite(loss)) { if (lbad = 1, bad++ < 4) mon_event(mo, s + 1, "nonfinite", "labelled window %d of step %d (window %llu): loss %g", k, s, (unsigned long long)((uint64_t)s * na + k), loss); }
            else if (win_weighted(&w)) lsum += loss, nl++;
            else if (nzw++ < 4) fprintf(stderr, "train: window %d of step %d has no loss weight (not in the logged loss)\n", k, s);
            vox += (double)w.n[0] * w.n[1] * w.n[2];
            win_free(&w);
            if (acc) net_accum(m, 1);
        }
        if (st) {   /* its arenas add their own gradients (GA_ADD); they follow the labelled windows in the step's rounding draws */
            ssl_stats one;
            if (ssl_train_step(st, (uint64_t)s, na, &one)) {
                fprintf(stderr, "train: the two-view loader failed at step %d\n", s);
                mon_end(mo, s, 1, "the two-view loader failed");
                mon_close(mo);
                return 1;
            }
            ss.dino += one.dino, ss.ibot += one.ibot, ss.mgm += one.mgm, ss.places += one.places, ss.arenas += one.arenas, ss.bad += one.bad, ss.wait += one.wait;
            vox += one.vox;
            ss.mgm_vox += one.mgm_vox, ss.ibot_rows += one.ibot_rows, ss.dino_pairs += one.dino_pairs, ss.koleo_tok += one.koleo_tok;
            for (int q = 0; q < 3; q++) ss.sp_s[q] += one.sp_s[q], ss.sp_t[q] += one.sp_t[q];
            if (s == step) fprintf(stderr, "train: first self-distillation step %.1f s after the start\n", now() - t00);
        }
        if (acc) net_accum(m, 2);
        if (st) ssl_train_snap(st);
        if (in) intro_pre_apply(io);   /* the gradient summed over all arenas is final here (after GA_END) */
        /* the optimiser's step, skipped (nothing moves: weights, optimiser state and its step count, the heads and the teacher) when a labelled
           window's loss is non-finite (a labelling error, setloss: its gradient alone can be finite) or the summed gradient is (net_apply).
           Counted in log.tsv's skipped column and skip.step, which health's nonfinite rule fails on */
        const int hw = s < c->head_warm;   /* cfg head_warm: only the head moves */
        if (hw) net_head_only(m, 0);
        const int took = !lbad && net_apply(m);
        if (hw) net_head_only(m, 1);
        if (hw && s + 1 == c->head_warm) {
            net_head_only(m, 2);
            net_opt_fresh(m, c->opt);
            fprintf(stderr, "train: head_warm: %d head-only steps done, the whole net trains from step %d with a fresh optimiser\n", c->head_warm, s + 1);
        }
        if (!took) {
            skips++;
            if (nskipev++ < 4) mon_event(mo, s + 1, "skip", "optimiser step %d skipped: %s", s, lbad ? "a labelled window's loss is non-finite" : "the gradient is non-finite");
            if (nskipev <= 4) fprintf(stderr, "train: optimiser step %d skipped (%s)\n", s, lbad ? "a labelled window's loss is non-finite" : "the gradient is non-finite");
        }
        if (st && took) ss.head_skips += ssl_train_after(st);
        const int done = s + 1;
        if (in) intro_post_apply(io), intro_write(io, mo, done);
        else intro_ms(io);
        ns++;
        if (done % c->log_every == 0 || done == c->steps) {
            const double t = now(), wt = l ? loader_wait(l) : 0;
            fprintf(log, "%d\t%.6f\t%.3f\t%.4f\t%.2f\t%d\t%d\n", done, nl ? lsum / nl : NAN, (t - t0) / ns, vox / (t - t0) * 1e-6, 100 * (wt - w0) / (t - t0), bad, skips);
            fflush(log);
            /* the step record: this loop's values, ssl_train_log's (it puts its own), the device's memory and time split */
            mon_put(mo, "step", "loss.tgt", nl ? lsum / nl : NAN);   /* every window non-finite: NaN, which health reports */
            mon_put(mo, "step", "time.step_s", (t - t0) / ns);
            if (net_gnet(m) && net_gnet(m)->go) {   /* the backbone optimiser's controllers (gopt_ctl: adaptive Muon's DoG step, kappa, cooling) */
                double eta = NAN, kappa = NAN, cool = NAN;
                gopt_ctl(net_gnet(m)->go, &eta, &kappa, &cool);
                mon_put(mo, "step", "opt.eta", eta), mon_put(mo, "step", "opt.kappa", kappa), mon_put(mo, "step", "opt.cool", cool);
            }
            mon_put(mo, "step", "thru.mvox_s", vox / (t - t0) * 1e-6);
            mon_put(mo, "step", "loader.wait_share", (wt - w0) / (t - t0));
            mon_put(mo, "step", "nonfinite.tgt", bad);
            mon_put(mo, "step", "skip.step", skips);
            if (gpu >= 0) {
                size_t fr = 0, tot = 0;
                if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) mon_put(mo, "step", "dev.mem_free_gb", fr * 1e-9), mon_put(mo, "step", "dev.mem_total_gb", tot * 1e-9);
            }
            intro_put_ms(io, mo);
            if (st) ssl_train_log(st, done, &ss, ns, t - t0), ss = (ssl_stats){};
            mon_row(mo, "step", done);
            t0 = t, w0 = wt, lsum = 0, nl = 0, vox = 0, bad = 0, ns = 0, skips = 0;
        }
        /* the collapse monitors (docs/SSL.md 6). A trip stops the run before this step's checkpoint: the last one written is the last good
           one, from which the run continues with w_sd 0 (the MGM + targets fallback) */
        if (st && done % c->mon_every == 0) {
            const int trip = ssl_train_monitor(st, done);
            {   /* the best ink probe so far: its weights kept as ckpt-best.bin (runs peak early; the regular checkpoint moves on) */
                int bs;
                double ba, b137;
                if (ssl_train_best(st, &bs, &ba, &b137)) {
                    if (save(m, d, st, c, done, out, "ckpt-best.bin", best)) fprintf(stderr, "train: cannot write ckpt-best.bin\n");
                    else {
                        fprintf(stderr, "train: ckpt-best.bin at step %d: ink AUC %.4f, 137 keV %.4f (the best probe so far, at step %d)\n", done, ba, b137, bs);
                        mon_event(mo, done, "best", "ckpt-best.bin: ink AUC %.4f, 137 keV %.4f (probe at step %d)", ba, b137, bs);
                    }
                }
            }
            if (trip && !c->trip_stop) {
                fprintf(stderr, "train: collapse monitor bits %#x at step %d (trip_stop 0: continuing)\n", trip, done);
                mon_event(mo, done, "trip", "collapse monitor bits %#x (trip_stop 0: continuing)", trip);
            } else if (trip) {
                fprintf(stderr, "train: collapse monitor tripped at step %d (bits %#x, ssl_mon.tsv); resume from the last checkpoint with w_sd 0\n", done, trip);
                mon_event(mo, done, "trip", "collapse monitor bits %#x; resume from the last checkpoint with w_sd 0", trip);
                mon_end(mo, done, 3, "collapse monitor tripped");
                mon_close(mo);
                health_live_close(hl);
                intro_close(io);
                if (l) loader_close(l);
                ssl_train_close(st);
                fclose(log), fclose(ev);
                net_close(m);
                if (d) data_close(d);
                return 3;
            }
        }
        if (hl && done % c->mon_every == 0) {
            char why[320];
            if (health_live(hl, mo, done, why, sizeof why)) {   /* before this step's checkpoint: the last one written is the last good one */
                fprintf(stderr, "train: health stop at step %d (%s); resume from the last checkpoint\n", done, why);
                mon_event(mo, done, "health_stop", "%s", why);
                mon_end(mo, done, 4, why);
                mon_close(mo);
                health_live_close(hl);
                intro_close(io);
                if (l) loader_close(l);
                ssl_train_close(st);
                fclose(log), fclose(ev);
                net_close(m);
                if (d) data_close(d);
                return 4;
            }
        }
        if (done % c->eval_every == 0 && d && data_neval(d)) {
            const double te = now();
            const evalres r = eval_run(m, d, 0);
            fprintf(ev, "%d\t%.4f\t%.4f\t%.0f\t%.0f\t%.5f\t%.5f\t%.4f\t%.4f\t%.4f\n", done, r.auc, r.ap, r.npos, r.nneg, r.void_mass, r.void_mean, r.pfrac, r.ce, r.auc_tile);
            fflush(ev);
            mon_put(mo, "eval", "eval.auc", r.auc), mon_put(mo, "eval", "eval.ap", r.ap), mon_put(mo, "eval", "eval.ink_vox", r.npos);
            mon_put(mo, "eval", "eval.papyrus_vox", r.nneg), mon_put(mo, "eval", "eval.void_mass", r.void_mass), mon_put(mo, "eval", "eval.void_mean", r.void_mean);
            mon_put(mo, "eval", "eval.pfrac", r.pfrac), mon_put(mo, "eval", "eval.ce", r.ce), mon_put(mo, "eval", "eval.auc_tile", r.auc_tile);
            mon_row(mo, "eval", done);
            /* a run without the ink probe keeps its best evaluation as ckpt-best.bin (the probe's runs keep the best probe instead) */
            if (!st && fp_isfinite(r.auc) && (!fp_isfinite(best) || r.auc > best)) {
                const double prev = best;
                best = r.auc;
                if (save(m, d, st, c, done, out, "ckpt-best.bin", best)) fprintf(stderr, "train: cannot write ckpt-best.bin\n");
                else {
                    fprintf(stderr, "train: ckpt-best.bin at step %d: eval AUC %.4f (before: %.4f)\n", done, r.auc, prev);
                    mon_event(mo, done, "best", "ckpt-best.bin: eval AUC %.4f", r.auc);
                }
            }
            if (c->eval_raw && net_gnet(m)) {   /* the same eval of the raw weights: eval_raw.tsv (the EMA averages the last ~1000 steps) */
                net_eval_raw(m, 1);
                const evalres q = eval_run(m, d, 0);
                net_eval_raw(m, 0);
                if (evr) {
                    fprintf(evr, "%d\t%.4f\t%.4f\t%.0f\t%.0f\t%.5f\t%.5f\t%.4f\t%.4f\t%.4f\n", done, q.auc, q.ap, q.npos, q.nneg, q.void_mass, q.void_mean, q.pfrac, q.ce, q.auc_tile);
                    fflush(evr);
                }
            }
            t0 += now() - te;   /* the eval's time out of the interval's step time and throughput (the interval keeps its steps and voxels) */
        }
        if (done % c->ckpt_every == 0 || done == c->steps) {
            const double tc = now();
            /* a failed write (disk full) does not stop the run: training goes on and the next checkpoint tries again; the last one failing
               ends the run with rc 1 (no weights) */
            if (save(m, d, st, c, done, out, "ckpt.bin", best)) {
                fprintf(stderr, "train: cannot write the checkpoint at step %d%s\n", done, done == c->steps ? "" : ": training continues");
                mon_event(mo, done, "ckpt", "ckpt.bin NOT written");
                if (done == c->steps) { mon_end(mo, done, 1, "cannot write the checkpoint"); mon_close(mo); return 1; }
            } else {
                mon_reserved(mo, reserved_saw());   /* run.json says what the checkpoint says */
                mon_event(mo, done, "ckpt", "ckpt.bin written in %.1f s", now() - tc);
            }
        }
    }
    mon_end(mo, c->steps, 0, "finished");
    mon_close(mo);
    health_live_close(hl);
    intro_close(io);
    if (l) loader_close(l);
    ssl_train_close(st);
    fclose(log);
    fclose(ev);
    if (evr) fclose(evr);
    net_close(m);
    if (d) data_close(d);
    return 0;
}

/* TRAINING_DATA.md from a checkpoint header */
static int manifest(const char *path)
{
    ckpt *k = ckpt_read(path);
    if (!k) { fprintf(stderr, "train: cannot read checkpoint %s\n", path); return 1; }
    /* header values run to the end of their line; any may be absent (an older or foreign header) */
    const char *kv[4] = {ckpt_key(k, "step"), ckpt_key(k, "seed"), ckpt_key(k, "ultra"), ckpt_key(k, "mcc")};
    char v[4][48];
    for (int i = 0; i < 4; i++) {
        const int l = kv[i] ? (int)strcspn(kv[i], "\n") : 0;
        snprintf(v[i], sizeof v[i], "%.*s", kv[i] ? (i == 3 && l > 7 ? 7 : l) : 14, kv[i] ? kv[i] : "(not recorded)");   /* mcc: the short revision */
    }
    printf("# Training data\n\nFrom checkpoint %s: step %s, seed %s, built with ultra %s and mcc %s.\n\n", path, v[0], v[1], v[2], v[3]);
    const char *sr = ckpt_key(k, "saw_reserved");
    printf("Reserved regions (the top-z third of the 13 Grand Prize volumes): %s.\n\n", !sr ? "not recorded (a checkpoint from before the switch: trained under refuse)"
           : atoi(sr) ? "SEEN (saw_reserved 1): not eligible for the 3D ink prize" : "not seen (saw_reserved 0)");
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
    targc = argc, targv = argv;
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
    /* equal to float sums in another order (no bit-exactness: a threaded reduction may reorder them): each tensor's RMS difference within
       1e-4 of its RMS (a resume that lost a step or reread other windows is off by far more) */
    double worst = 0;
    for (int i = 0; i < a->nt; i++) {
        CHECK(!strcmp(a->t[i].name, b->t[i].name) && a->t[i].n == b->t[i].n);
        double dd = 0, aa = 0;
        /* non-finite values that differ. "opt" is not float data: it is opt_state's byte blob (doubles kind, n, t, lr, S[18], gv[nseg],
           then the float arrays) stored as a float tensor, so a finite double's low half can read as a NaN pattern (float 116 = the low
           half of double 58 = gv[36], whose high half is finite; fix-prov, 2026-12-04). No sentinel and no leak: equal bits pass */
        size_t nfd = 0;
        for (size_t j = 0; j < a->t[i].n; j++) {
            const double x = a->t[i].d[j], y = b->t[i].d[j];
            if (!fp_isfinite(x) || !fp_isfinite(y)) { nfd += memcmp(&a->t[i].d[j], &b->t[i].d[j], 4) != 0; continue; }
            dd += (x - y) * (x - y), aa += x * x;
        }
        if (nfd) dd = INFINITY;
        const double rel = sqrt(dd) / (sqrt(aa) + 1e-30);
        worst = rel > worst ? rel : worst;
        if (rel > 1e-4) printf("  resume: tensor %s (%zu values) differs by %.2e of its RMS (%zu non-finite values differ)\n", a->t[i].name, a->t[i].n, rel, nfd);
        CHECK(rel <= 1e-4);
    }
    printf("  resume to 4 against 4 straight: worst tensor RMS difference %.2e of its RMS\n", worst);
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
    /* a fine-tune start (init) with init_restd and one head-only step: it runs, and the backbone's weights move only in step 2 */
    char p4[256];
    snprintf(p4, sizeof p4, "%s/ckpt.bin", r1);
    ref *rr = ref_open_k(REF_F32, 5, 1, REF_K);
    const size_t hw = rr->cv[REF_HEAD].w;   /* W_0 .. W_42: the backbone's conv weights */
    ref_close(rr);
    float *w1 = malloc(hw * 4);
    for (int st = 1; st <= 2; st++) {
        snprintf(t, sizeof t, "sample %s train\nseed 5\nsteps %d\nlog_every 1\neval_every 100\nckpt_every 1\nloaders 1\ninit %s\ninit_restd 1\nhead_warm 1\n", syn, st, p4);
        c = cfg_parse(t);
        rmrf(r2);
        CHECK(c && !train_run(c, n, r2, nullptr, -1));
        cfg_free(c);
        a = ckpt_read(p);
        const ckpt_t *pa = a ? ckpt_get(a, "p") : nullptr;
        CHECK(pa && pa->n > hw && atoi(ckpt_key(a, "step")) == st);
        if (st == 1) memcpy(w1, pa->d, hw * 4);
        else {
            size_t moved = 0;
            for (size_t i = 0; i < hw; i++) moved += w1[i] != pa->d[i];
            printf("  init + init_restd + head_warm 1: step 2 moved %zu of %zu backbone weights\n", moved, hw);
            CHECK(moved > hw / 2);
        }
        ckpt_free(a);
    }
    free(w1);
    rmrf(syn), rmrf(r1), rmrf(r2);
    return 0;
}
ULTRA_TEST(train);

/* The reserved switch through training (data.h): a sample reaching PHerc0125's reserved third trains under `reserved allow` (the default) and its
   checkpoint and run.json say saw_reserved 1 and the stream carries the allow line (its 64-deep box from z 13886 reaches the limit 13894),
   and is refused under `reserved refuse`; a clean sample's checkpoint says 0; resuming from a saw_reserved
   checkpoint is refused under refuse and carries the flag under allow. One step each. */
static char rs[64], rc[64], ra[64], rb[64], rr[64];
static void test_train_reserved_clean(void) { rmrf(rs), rmrf(rc), rmrf(ra), rmrf(rb), rmrf(rr); }
static int saw_of(const char *dir)   /* the checkpoint's saw_reserved, -1 if none */
{
    char p[128];
    snprintf(p, sizeof p, "%s/ckpt.bin", dir);
    ckpt *k = ckpt_read(p);
    const char *v = k ? ckpt_key(k, "saw_reserved") : nullptr;
    const int s = v ? atoi(v) : -1;
    ckpt_free(k);
    return s;
}
static int run_saw(const char *dir)   /* run.json's saw_reserved, -1 if none; and +10 when metrics.jsonl carries the allow line */
{
    char p[128], b[1 << 16];
    snprintf(p, sizeof p, "%s/run.json", dir);
    FILE *f = fopen(p, "r");
    if (!f) return -1;
    b[fread(b, 1, sizeof b - 1, f)] = 0;
    fclose(f);
    const char *k = strstr(b, "\"saw_reserved\":");
    int s = k ? k[15] - '0' : -1;
    snprintf(p, sizeof p, "%s/metrics.jsonl", dir);
    if ((f = fopen(p, "r"))) {
        int line = 0;
        while (fgets(b, sizeof b, f)) line |= strstr(b, "RESERVED REGIONS ALLOWED") != nullptr;
        fclose(f);
        s += 10 * line;
    }
    return s;
}
static int test_train_reserved(void)
{
    atexit(test_train_reserved_clean);
    const int pid = (int)getpid();
    snprintf(rs, sizeof rs, "/tmp/ultra_test_trres.%d.zarr", pid), snprintf(rc, sizeof rc, "/tmp/ultra_test_trclean.%d.zarr", pid);
    snprintf(ra, sizeof ra, "/tmp/ultra_test_runres_a.%d", pid), snprintf(rb, sizeof rb, "/tmp/ultra_test_runres_b.%d", pid);
    snprintf(rr, sizeof rr, "/tmp/ultra_test_runres_r.%d", pid);
    test_train_reserved_clean();
    CHECK(!data_synth(rs, "PHerc0125/volumes/20250821151825-9.362um", 13894 - 8) && !data_synth(rc, "PHerc0343P/volumes/20250521134555-8.640um", 0));
    const int n[3] = {32, 32, 32};
    char t[512], p[160];
    const char *common = "seed 3\nlog_every 1\neval_every 100\nckpt_every 1\nloaders 1\n";
    int r[6];
    snprintf(t, sizeof t, "sample %s train\nsteps 1\n%s", rs, common);   /* reserved allow by default */
    cfg *c = cfg_parse(t);
    r[0] = c && !train_run(c, n, ra, nullptr, -1) && saw_of(ra) == 1 && run_saw(ra) == 11;   /* run.json 1, the allow line in the stream */
    cfg_free(c);
    snprintf(t, sizeof t, "sample %s train\nsteps 1\nreserved refuse\n%s", rs, common);
    c = cfg_parse(t);
    r[1] = c && train_run(c, n, rr, nullptr, -1) != 0;
    cfg_free(c);
    snprintf(t, sizeof t, "sample %s train\nsteps 1\n%s", rc, common);
    c = cfg_parse(t);
    r[2] = c && !train_run(c, n, rb, nullptr, -1) && saw_of(rb) == 0 && run_saw(rb) == 10;   /* allow, nothing seen: run.json 0 */
    cfg_free(c);
    snprintf(p, sizeof p, "%s/ckpt.bin", ra);   /* resume the saw_reserved run on the clean sample */
    snprintf(t, sizeof t, "sample %s train\nsteps 2\nreserved refuse\n%s", rc, common);
    c = cfg_parse(t);
    r[3] = c && train_run(c, n, ra, p, -1) != 0 && saw_of(ra) == 1;
    cfg_free(c);
    snprintf(t, sizeof t, "sample %s train\nsteps 2\nresume_data_change 1\n%s", rc, common);   /* another sample than the run's: said so */
    c = cfg_parse(t);
    r[4] = c && !train_run(c, n, ra, p, -1) && saw_of(ra) == 1 && run_saw(ra) % 10 == 1;
    /* the checkpoint's manifest names it */
    ckpt *k = ckpt_read(p);
    r[5] = k && atoi(ckpt_key(k, "step")) == 2;
    ckpt_free(k), cfg_free(c);
    printf("  reserved: allow on a reserved sample %d, refuse refuses it %d, clean sample saw 0 %d, refuse refuses a saw resume %d, allow carries it %d, "
           "resumed to step 2 %d\n", r[0], r[1], r[2], r[3], r[4], r[5]);
    data_reserved_set(0), data_saw_reset();
    test_train_reserved_clean();
    CHECK(r[0] && r[1] && r[2] && r[3] && r[4] && r[5]);
    return 0;
}
ULTRA_TEST(train_reserved);

/* trainprov: what a start or resume carries and refuses (CPU, one step each). init from a saw_reserved checkpoint: refused under refuse, and
   under allow the run's checkpoint and run.json say saw_reserved 1; init from a checkpoint of another spec variant than the cfg's: refused;
   a step-0 start into a directory that holds a run: refused, its log kept; a resume whose sample lines differ: refused, and taken with
   resume_data_change 1 */
static char pv[6][64];
static void test_trainprov_clean(void) { for (int i = 0; i < 6; i++) rmrf(pv[i]); }
static int test_trainprov(void)
{
    atexit(test_trainprov_clean);
    const char *nm[6] = {"res.zarr", "clean.zarr", "a", "b", "c", "d"};
    for (int i = 0; i < 6; i++) snprintf(pv[i], sizeof pv[i], "/tmp/ultra_test_trprov_%s.%d", nm[i], (int)getpid());
    test_trainprov_clean();
    CHECK(!data_synth(pv[0], "PHerc0125/volumes/20250821151825-9.362um", 13894 - 8) && !data_synth(pv[1], "PHerc0343P/volumes/20250521134555-8.640um", 0));
    const int n[3] = {32, 32, 32};
    const char *common = "seed 3\nlog_every 1\neval_every 100\nckpt_every 1\nloaders 1\n";
    char t[1024], ka[160], kc[160], p[200];
    snprintf(ka, sizeof ka, "%s/ckpt.bin", pv[2]), snprintf(kc, sizeof kc, "%s/ckpt.bin", pv[4]);
    int r[8] = {};
    /* a: one step on the reserved sample under allow: saw_reserved 1 */
    snprintf(t, sizeof t, "sample %s train\nsteps 1\n%s", pv[0], common);
    cfg *c = cfg_parse(t);
    r[0] = c && !train_run(c, n, pv[2], nullptr, -1) && saw_of(pv[2]) == 1;
    cfg_free(c);
    /* b: init from a on the clean sample under refuse: refused, no checkpoint */
    snprintf(t, sizeof t, "sample %s train\nsteps 1\nreserved refuse\ninit %s\n%s", pv[1], ka, common);
    c = cfg_parse(t);
    r[1] = c && train_run(c, n, pv[3], nullptr, -1) != 0 && saw_of(pv[3]) == -1;
    cfg_free(c);
    /* c: the same under allow: the flag carries into the checkpoint and run.json */
    snprintf(t, sizeof t, "sample %s train\nsteps 1\ninit %s\n%s", pv[1], ka, common);
    c = cfg_parse(t);
    r[2] = c && !train_run(c, n, pv[4], nullptr, -1) && saw_of(pv[4]) == 1 && run_saw(pv[4]) % 10 == 1;
    /* a second step-0 start into c: refused, c's log and checkpoint kept */
    r[3] = c && train_run(c, n, pv[4], nullptr, -1) != 0 && saw_of(pv[4]) == 1;
    cfg_free(c);
    /* resume c with another sample line: refused; with resume_data_change 1: taken */
    snprintf(t, sizeof t, "sample %s train\nsample %s test\nsteps 2\n%s", pv[1], pv[1], common);
    c = cfg_parse(t);
    r[4] = c && train_run(c, n, pv[4], kc, -1) != 0;
    cfg_free(c);
    snprintf(t, sizeof t, "sample %s train\nsteps 2\nresume_data_change 1\n%s", pv[0], common);
    c = cfg_parse(t);
    ckpt *k = nullptr;
    r[5] = c && !train_run(c, n, pv[4], kc, -1) && (k = ckpt_read(kc)) && atoi(ckpt_key(k, "step")) == 2;
    ckpt_free(k), cfg_free(c);
    /* d: init from a checkpoint whose weights are of spec variant 1 with the cfg's spec_var 0: refused */
    k = ckpt_read(ka);
    const ckpt_t *sv = k ? ckpt_get(k, "spec") : nullptr;
    if (sv && sv->n == 1) sv->d[0] = 1;
    snprintf(p, sizeof p, "%s/spec1.bin", pv[2]);
    r[6] = sv && !ckpt_write(k, p);
    ckpt_free(k);
    snprintf(t, sizeof t, "sample %s train\nsteps 1\ninit %s\n%s", pv[1], p, common);
    c = cfg_parse(t);
    r[7] = c && train_run(c, n, pv[5], nullptr, -1) != 0 && saw_of(pv[5]) == -1;
    cfg_free(c);
    printf("  trainprov: saw run %d, init refused under refuse %d, init carries saw %d, step-0 into a run refused %d, resume with other samples refused %d, "
           "taken with resume_data_change %d, spec checkpoint %d, init of another spec refused %d\n", r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
    data_reserved_set(0), data_saw_reset();
    test_trainprov_clean();
    for (int i = 0; i < 8; i++) CHECK(r[i]);
    return 0;
}
ULTRA_TEST(trainprov);

/* trainbest: a run without the ink probe (CPU, a labelled training sample and a test sample of another scroll, eval every step) keeps
   ckpt-best.bin at its best evaluation AUC; the header carries best_eval_auc and the ultra revision; a resume keeps the best (its
   ckpt-best.bin is replaced only by a better eval), an init run starts afresh. And win_weighted: a window of weight only under CT 0 has none */
static char bv[4][64];
static void test_trainbest_clean(void) { for (int i = 0; i < 4; i++) rmrf(bv[i]); }
static double hkey(const char *path, const char *key)   /* a checkpoint header's number, NaN if absent */
{
    ckpt *k = ckpt_read(path);
    const char *v = k ? ckpt_key(k, key) : nullptr;
    const double r = v ? strtod(v, nullptr) : NAN;
    ckpt_free(k);
    return r;
}
static int test_trainbest(void)
{
    atexit(test_trainbest_clean);
    const char *nm[4] = {"tr.zarr", "te.zarr", "a", "b"};
    for (int i = 0; i < 4; i++) snprintf(bv[i], sizeof bv[i], "/tmp/ultra_test_trbest_%s.%d", nm[i], (int)getpid());
    test_trainbest_clean();
    CHECK(!data_synth(bv[0], "PHercTEST4/volumes/20250521134555-8.640um", 0) && !data_synth(bv[1], "PHercTEST5/volumes/20250521134555-8.640um", 0));
    const int n[3] = {32, 32, 64};
    char t[1024], kb[160], kk[160];
    snprintf(kb, sizeof kb, "%s/ckpt-best.bin", bv[2]), snprintf(kk, sizeof kk, "%s/ckpt.bin", bv[2]);
    snprintf(t, sizeof t, "sample %s train\nsample %s test\nseed 3\nsteps 3\nlog_every 1\neval_every 1\nckpt_every 1\nloaders 1\neval_tiles 4\n", bv[0], bv[1]);
    cfg *c = cfg_parse(t);
    CHECK(c && !train_run(c, n, bv[2], nullptr, -1));
    cfg_free(c);
    const double b1 = hkey(kb, "best_eval_auc"), k1 = hkey(kk, "best_eval_auc"), s1 = hkey(kb, "step");
    ckpt *k = ckpt_read(kk);
    const int rev = k && ckpt_key(k, "ultra") && *ckpt_key(k, "ultra");
    ckpt_free(k);
    /* the eval rows: the best of them is the header's */
    double mx = -1;
    char p[200], line[512];
    snprintf(p, sizeof p, "%s/eval.tsv", bv[2]);
    FILE *f = fopen(p, "r");
    while (f && fgets(line, sizeof line, f)) {
        int st;
        double a;
        if (line[0] != '#' && sscanf(line, "%d %lf", &st, &a) == 2 && fp_isfinite(a) && a > mx) mx = a;
    }
    if (f) fclose(f);
    /* resume to step 5: the best carries over (never lower than before), ckpt-best.bin moves only with a better eval */
    snprintf(t, sizeof t, "sample %s train\nsample %s test\nseed 3\nsteps 5\nlog_every 1\neval_every 1\nckpt_every 1\nloaders 1\neval_tiles 4\n", bv[0], bv[1]);
    c = cfg_parse(t);
    CHECK(c && !train_run(c, n, bv[2], kk, -1));
    const double b2 = hkey(kb, "best_eval_auc"), k2 = hkey(kk, "best_eval_auc");
    /* init from it into b: no best carried (the header's best is this run's own) */
    char ti[1200];
    snprintf(ti, sizeof ti, "%sinit %s\nsteps 1\n", t, kk);
    cfg *ci = cfg_parse(ti);
    CHECK(ci && !train_run(ci, n, bv[3], nullptr, -1));
    snprintf(p, sizeof p, "%s/ckpt-best.bin", bv[3]);
    const double b3 = hkey(p, "best_eval_auc");
    cfg_free(ci), cfg_free(c);
    printf("  trainbest: ckpt-best at step %.0f with eval AUC %.4f (the eval rows' best %.4f, ckpt.bin says %.4f); after the resume %.4f (ckpt.bin %.4f); "
           "the init run's own best %.4f; ultra revision in the header %d\n", s1, b1, mx, k1, b2, k2, b3, rev);
    CHECK(fp_isfinite(b1) && fabs(b1 - mx) < 1e-4 && b1 == k1 && fp_isfinite(b2) && b2 >= b1 && b2 == k2 && fp_isfinite(b3) && rev);
    /* win_weighted */
    uint8_t ct[8] = {0, 0, 5, 5, 0, 0, 0, 0}, wt[8] = {9, 9, 0, 0, 0, 0, 0, 0};
    win w = {.ct = ct, .wt = wt, .n = {2, 2, 2}};
    const int w0 = win_weighted(&w);
    wt[3] = 1;
    const int w1 = win_weighted(&w);
    CHECK(!w0 && w1);
    test_trainbest_clean();
    return 0;
}
ULTRA_TEST(trainbest);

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
   eval.tsv), its held-out soft cross-entropy falls from step 20 to 40 (about 100 s), the checkpoint's manifest names the split and the
   teacher */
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
    snprintf(t, sizeof t, "sample %s train 32 64\nsample %s test 32 64\nseed 3\nsteps 40\nlog_every 1\neval_every 20\neval_tiles 4\nckpt_every 40\nloaders 1\n", psyn, psyn);
    cfg *c = cfg_parse(t);
    CHECK(c && !train_run(c, (int[3]){32, 32, 32}, pr1, nullptr, -1));
    cfg_free(c);
    snprintf(p, sizeof p, "%s/eval.tsv", pr1);
    FILE *f = fopen(p, "r");
    CHECK(f);
    int rows = 0;
    double auc = -1, pf = -1, ce = -1, ce20 = -1, ni = 0, np = 0;
    while (fgets(l, sizeof l, f)) {
        int st;
        double ap, vm, vp;
        if (sscanf(l, "%d %lf %lf %lf %lf %lf %lf %lf %lf", &st, &auc, &ap, &ni, &np, &vm, &vp, &pf, &ce) == 9 && ++rows == 1) ce20 = ce;
    }
    fclose(f);
    printf("  trainpair: held-out z 32:64: soft cross-entropy %.4f after 20 steps, %.4f after 40 (must fall by 1 %%); after 40 AUC %.4f, precision at the "
           "teacher's ink fraction %.4f over %.0f ink and %.0f papyrus voxels\n", ce20, ce, auc, pf, ni, np);
    CHECK(rows == 2 && fp_isfinite(auc) && fp_isfinite(pf) && fp_isfinite(ce) && auc >= 0 && auc <= 1 && pf >= 0 && pf <= 1 && ce > 0 && ni > 0 && np > ni);
    /* the train loop learns: the held-out soft cross-entropy falls (measured 2.7503 -> 2.6442, 3.9 %; AUC stays near 0.5 this early on the
       32 held-out ink voxels, so it is not the measure) */
    CHECK(ce < 0.99 * ce20);
    snprintf(p, sizeof p, "%s/ckpt.bin", pr1);
    ckpt *k = ckpt_read(p);
    CHECK(k && strstr(k->header, "\ttrain, all but z 32:64\t") && strstr(k->header, "\nsoft\t") && strstr(k->header, "teacher/ink3d.zarr/2"));
    ckpt_free(k);
    test_trainpair_clean();
    return 0;
}
ULTRA_TEST(trainpair);

/* cfg slab: training in z-slabs gives the losses of whole windows (up to the order of float sums: the weights drift apart only by
   that); auto keeps whole windows that fit; gnet_slab_plan: 0 within a budget the least rung fits, slabs between, -1 below */
static double tloss(const char *run, double *l, int nmax)
{
    char p[256], s[256];
    snprintf(p, sizeof p, "%s/log.tsv", run);
    FILE *f = fopen(p, "r");
    int k = 0;
    while (f && fgets(s, sizeof s, f) && k < nmax) {
        int st;
        if (sscanf(s, "%d %lf", &st, &l[k]) == 2) k++;
    }
    if (f) fclose(f);
    return k;
}
static int test_gtrain_slab(void)
{
    GPU_TEST_DEV(dev);
    atexit(test_train_clean);
    snprintf(syn, sizeof syn, "/tmp/ultra_test_tslab.%d.zarr", (int)getpid());
    snprintf(r1, sizeof r1, "/tmp/ultra_test_tslab_run.%d", (int)getpid());
    snprintf(r2, sizeof r2, "/tmp/ultra_test_tslab_run2.%d", (int)getpid());
    rmrf(syn), rmrf(r1), rmrf(r2);
    CHECK(!data_synth(syn, "PHerc0343P/volumes/20250521134555-8.640um", 0));
    const int n[3] = {64, 64, 64};
    double l[3][8];
    int k[3];
    const int sl[3] = {0, 16, -1};
    for (int sv = 0; sv <= 2; sv += 2) {   /* spec_var 2: stride-2 e_la, dead taps skipped (net_gpu.c s2wl) */
    for (int i = 0; i < 3; i++) {
        char t[512];
        rmrf(r1);
        snprintf(t, sizeof t, "sample %s train\nseed 3\nsteps 4\narenas 2\nlog_every 1\neval_every 100\nckpt_every 100\nloaders 2\nintro_every 2\nslab %d\nspec_var %d\n", syn, sl[i], sv);
        cfg *c = cfg_parse(t);
        CHECK(c && c->slab == sl[i] && !train_run(c, n, r1, nullptr, dev));
        cfg_free(c);
        k[i] = (int)tloss(r1, l[i], 8);
    }
    /* step 1: the same weights and windows, so the same loss up to float order; later steps: the runs' own drift (the device's
       rounding draws and atomics: whole against whole drifts as much), bounded loosely */
    printf("  gtrain_slab spec_var %d: losses whole / slabs of 16 / auto:", sv);
    for (int j = 0; j < k[0]; j++) printf(" %.6f / %.6f / %.6f%s", l[0][j], l[1][j], l[2][j], j + 1 < k[0] ? ";" : "\n");
    CHECK(k[0] == 4 && k[1] == 4 && k[2] == 4);
    CHECK(fabs(l[1][0] - l[0][0]) < 1e-5 * l[0][0] && fabs(l[2][0] - l[0][0]) < 1e-5 * l[0][0]);
    for (int j = 1; j < 4; j++) CHECK(fabs(l[1][j] - l[0][j]) < 0.05 * l[0][j] && fabs(l[2][j] - l[0][j]) < 0.05 * l[0][j]);
    }
    net *m = net_open(dev, 1);
    CHECK(m && net_gnet(m));
    gnet *g = net_gnet(m);
    const int w[3] = {256, 256, 256};
    const size_t least = gnet_bytes_least(g->r, w, 1, -1, 0, 0), s64 = gnet_bytes_gslab(g->r, w, 64), s8 = gnet_bytes_gslab(g->r, w, 8);
    gnet_budget(g, least);
    const int a = gnet_slab_plan(g, w, -1);
    gnet_budget(g, s64);
    const int b = gnet_slab_plan(g, w, -1);
    gnet_budget(g, s8 / 2);
    const int d = gnet_slab_plan(g, w, -1), e = gnet_slab_plan(g, w, 33);   /* forced 32 planes in half the 8-plane arena: does not fit */
    gnet_budget(g, s64);
    const int f = gnet_slab_plan(g, w, 33);
    printf("  gnet_slab_plan 256^3: budget least rung (%.2f GB) -> %d, slab-64 arena (%.2f GB) -> %d, half the slab-8 arena -> %d; forced 33 -> %d there, %d "
           "in the slab-64 arena\n", least * 1e-9, a, s64 * 1e-9, b, d, e, f);
    net_close(m);
    CHECK(a == 0 && b >= 64 && b < 256 && d == -1 && e == -1 && f == 32);
    rmrf(syn), rmrf(r1), rmrf(r2);
    return 0;
}
ULTRA_TEST(gtrain_slab);

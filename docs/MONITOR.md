# MONITOR: run metrics, introspection, health and report

Every `ultra train` run writes one self-describing metrics stream beside its old TSVs, and two commands read it:
`ultra health` (verdicts for people and for agents) and `ultra report` (one static HTML page or a terminal view).
Code: `src/mon.c` (writer and the metric catalog), `src/intro.c`, `src/intro.cu` (introspection), `src/mstream.c` (reader),
`src/health.c` (rules), `src/report.c` (views).

## Files of a run directory

| file | what |
|---|---|
| `run.json` | manifest of the latest start: UTC time, host, pid, argv, exe, cwd, `ultra_git` (`git describe --always --dirty` of the tree built), `mcc` (the compiler's VERSION), NVIDIA driver, gpu, step0, resume checkpoint, `intro_every`, the cfg verbatim, the samples |
| `metrics.jsonl` | one JSON object a line, appended; the stream below |
| `log.tsv`, `ssl.tsv`, `ssl_mon.tsv`, `eval.tsv`, `ssl_manifest.tsv` | unchanged (older readers; `mstream.c` maps them to the stream's keys for runs that predate it) |

## The stream

Every record has `kind`, `step`, `t` (seconds since this start). Kinds:

- `start` (the manifest again, each start and resume), then `schema`: every metric of this run once, with
  `kind` (its record), `unit`, `what` and, when it is legitimately empty in this run, `na` (the reason, e.g.
  `"no labelled windows when w_tgt = 0"`). An n/a metric is never written.
- `step` every `log_every` steps, `mon` every 100 (the collapse monitors), `intro` every `intro_every`, `eval`, `q`
  (learning-quality metrics), `event` (`ev`, `msg`: nonfinite, trip, ckpt, end).
- A record of a kind carries every declared non-n/a metric of that kind. A missing key is a logging gap (health: `gaps`).
- Non-finite values are written as the strings `"nan"`, `"inf"`, `"-inf"`; `null` is never written.
- The `end` event's message starts `status N` (0: finished). A stream without one is a running or a dead process.

Reading it by hand: `grep '"kind":"step"' metrics.jsonl | tail -3`, or `ultra report RUN --term`.

### The catalog (mon.c `mon_train`)

| record | keys |
|---|---|
| step | `loss.tgt` `loss.dino` `loss.ibot` `loss.mgm`; `time.step_s` `thru.mvox_s`; `loader.wait_share` `loader.ssl_wait_share` `loader.bad_draws`; `ssl.places` `ssl.arenas`; `count.mgm_vox` `count.ibot_rows` `count.dino_pairs` `count.koleo_tok` (what each loss averaged over); `nonfinite.tgt` `skip.heads` `skip.step`; `dev.mem_free_gb` `dev.mem_total_gb`; `dev.ms.fwd` `dev.ms.bwd` `dev.ms.wgrad` `dev.ms.other` |
| mon | `mon.emb_std` `mon.ent_g` `mon.ent_g_max` `mon.ent_d` `mon.ent_d_max` `mon.ent_g_t` `mon.ent_d_t` (targets' usage) `mon.ent_g_v` `mon.ent_d_v` (raw usage) `mon.ent_g_tv` `mon.ent_d_tv` (targets' usage) `mon.n_g` `mon.n_d`; `mon.tent_g` `mon.tent_d` `mon.un_g` `mon.un_d` `mon.k_g` `mon.k_d` (do the targets teach); `mon.held_g` `mon.held_d` `mon.probe_g` `mon.probe_d` (the guard's holds); `mon.norel` (steps the heads got no step size); `mon.koleo_clip` `mon.tok_empty` (near-duplicate and empty global tokens); `mon.agree` `mon.koleo_nn`; `grad.raw.global` `grad.raw.dense` `grad.raw.mgm` (before the balancer); `mon.loss.dino` `mon.loss.koleo` `mon.loss.ibot` `mon.loss.mgm`; `mon.trip` |
| eval | `eval.auc` `eval.ap` `eval.ink_vox` `eval.papyrus_vox` `eval.void_mass` `eval.void_mean` |
| intro | `intro.w_norm` `intro.g_norm` `intro.upd_ratio`, and the per-conv arrays below |
| q | ssl-d's keys (`q.*`): declared by their producer with `mon_def` |
| act | the watch (ssl_watch.c), at the q cadence, any GPU run with a held set: the STUDENT's masters on 4 held global crops against a random initialisation (seed 1) on the same crops, measured at sslw_open. Per-conv arrays `rms`, `pos` (share of positive stored values: ReLU active on read), `erank` (participation ratio of the channel covariance over live cells; convs of at most 256 channels), `rms_x`, `erank_x` (ratios to the random init); scalars `act.rms_x_max` `act.rms_x_conv` `act.d0a_pos` `act.d0a_pos_ref` `act.erank_bb_x` `act.erank_d3_x` `act.s`. Health's `activations` rule reads them (actstat.h) |

Each key's unit and one-line meaning are in the schema record and in `ultra report`'s schema table.
Switch rules: `loss.tgt`, `loader.wait_share`, `nonfinite.tgt`, `eval.*` need labelled windows (w_tgt); DINO / iBOT /
KoLeo keys need w_sd; MGM keys need w_mgm; `ssl.*`, `loader.ssl_*`, `loader.bad_draws` need either; `dev.*` and `intro.*` need a GPU.

### Adding a metric

Producer side: `mon_def(m, kind, key, unit, what, na_reason_or_nullptr)` before the first record (or add a row to
`mon_train` with its switch), then `mon_put(m, kind, key, v)` before that kind's `mon_row`. Health then reports it as a
gap if a record goes out without it, as non-finite if it is, and (for losses, gradients, counts and monitors) as dead if
it never changes.

## Introspection (`intro_every`, default 500, and the first step after each start)

On an introspection step a hook on the device net (`g->tap`, a sync per tensor) measures every conv's stored fp4 output
and its stored gradient over all student arenas of the step (teacher and inference forwards are not counted), and the
fp32 masters are read before and after the optimiser's step. Per conv (`e0a .. e5b`, `r1a .. r8b`, `u4 d4a d4b .. u0 d0a d0b`, `head`):

| field | meaning |
|---|---|
| `act_rms`, `grad_rms` | RMS of the decoded values over non-empty blocks |
| `act_zero`, `grad_zero` | share of e2m1 codes that are 0 in those blocks |
| `act_top`, `grad_top` | share of codes at the top magnitude (6) |
| `act_empty`, `grad_empty` | share of all-zero blocks (skipped cells, NETSPEC 5) |
| `act_nonfinite`, `grad_nonfinite` | blocks with scale byte 0xFF |
| `w_norm`, `g_norm`, `upd_ratio` | weight norm, the step's gradient norm, \|W after - W before\| / \|W\| |

Measured on a 64^3 synthetic window at init (test `intro`): activations about 12% zero codes and 1-3% top codes;
gradients about 60% zero codes (stochastic rounding of small values); `upd_ratio` about 1e-4 per step. At step 1 the
residual scales are 0 (NETSPEC 2), so `r*` convs get no gradient: health exempts step 1 only.
The GPU time split (`dev.ms.*`) is taken from steps without the hook, whose syncs would inflate it.

## `ultra health RUN_DIR [--json] [--follow SECONDS] [--rules]`

Exit 0 (ok or warnings), 1 (a check failed), 2 (unreadable). `--rules` prints every rule with its thresholds and
the reason for each hand-set one. `--follow S` re-reads every S seconds and prints one line per verdict change until
the run ends (live runs; also with `--json`, one object per change). On a run without `metrics.jsonl` it reads the
TSVs and the checkpoint's cfg; gaps cannot be judged there.

Rules (verdict, first step it fired, explanation, evidence, what to look at next):
`run_state`, `nonfinite`, `gaps`, `dead_metric`, `consistency`, `loss_trend`, `collapse`, `usage_entropy`, `targets_teach`, `head_hold`, `heads_step`, `tokens`, `balancer`, `loader`,
`throughput`, `memory`, `fp4_levels`, `eval`, `shortcuts`. The thresholds: the collapse trips are SSL.md 6's; a loss's
noise comes from the robust spread of its row-to-row differences; throughput is judged against the run's own best;
collapse lead time from the last rows' trend; the rest are stated with their reason in `--rules`.

`--json` for agents: a few hundred tokens with stable keys:
`run, verdict, state (running|stalled|gone|ended|failed|legacy), step, of, age_s, switches, git, mcc,
now {loss.X: {first, best, now}, time.step_s, ...}, problems [{id, v, first, why, evidence, next}], ok [ids],
na {id: reason}, empty_by_design {reason: count}`.

## `ultra report RUN_DIR [--out FILE] [--term]`

Writes `RUN_DIR/report.html` (or FILE): the verdicts table, one chart per metric (one series each; hover a point for its
step and value; gaps as squares and non-finite values as crosses on the top edge; the health threshold dashed),
the latest introspection table against the first record, the events, the schema and the cfg. No scripts, no external
files. `--term`: the verdicts and a sparkline of the last 40 rows per metric.

## Expected starting levels (measured)

- Edge probe (ssl-d's q.edge_auc, within-box AUC; 64 fit / 48 test boxes of 128^3, margin 16, random-init net, seed 1):
  all arms 0.878 +- 0.002, bottleneck 0.840, d_3 0.751, d_0 0.521, CT 0.502. Zero padding gives position away by architecture,
  so health's shortcuts rule tests the rise over the run's first record, not the level against chance 0.5.
- Usage entropy of a teacher with uniform prototype usage: at N = 200 samples over K = 4,096 prototypes the plug-in entropy
  is 5.265 +- 0.015 nats (20,000 simulations; log N = 5.298). The desk run sd1's 1.55 nats at step 100 (about 4.7 effective
  prototypes) is concentration, not sampling noise; health's usage_entropy rule judges it only where |H - trip| >= 3 SE.
- Activations against a random init (ssl-a-2's `actcmp`, PHerc0814 9.6 um, three 128^3 crops, 2026-12-04): MGM-only warmX
  RMS 0.3-0.6x, d_0a active 0.22, ranks kept; g256p10 at 2000 about 1x, 0.18, bottleneck rank 0.68; fix1 / fix2 / glob160b 4500 /
  7000 (whose fine-tunes did not learn) RMS up to 5-15x, d_0a active 0.036-0.056, d_3b rank 0.19-0.32. The `activations` rule's
  bands sit between the two groups.
- fp4 at init (64^3 synthetic window): activations about 12% zero codes, 1-3% top codes; gradients about 60% zero codes.

## In-process health (train.c)

At each mon row (`mon_every` steps) the trainer re-reads its own stream and runs the same rules as `ultra health`. Each verdict that
changes into or out of warn / fail is written as a `health` event and one stderr line (`health: step S rule old -> new: message`).
A FAIL of a rule listed in cfg `health_stop` (comma-separated rule ids) ends the run with exit status 4, before that step's checkpoint,
after a `health_stop` event and an `end` event with the reason. Default: `collapse,nonfinite`; without `collapse` when `trip_stop` is 0
(those arms continue through trips); `health_stop none` never stops.

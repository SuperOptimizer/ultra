#pragma once
/* The run's metrics stream (docs/MONITOR.md): RUN/metrics.jsonl, one JSON object a line, and RUN/run.json, the manifest of the
   latest start. Self-describing: before any value, each run start writes a "schema" record that declares every metric of this run
   once: its record kind, unit, what it covers and, when it is legitimately empty in this run, why (e.g. loss.tgt "no labelled
   windows when w_tgt = 0"). A record of a kind then carries every declared metric of that kind that is not n/a; a key missing from
   such a record is a logging gap, which `ultra health` reports. Non-finite values are written as the strings "nan", "inf", "-inf"
   (never null, never dropped): null is not used at all.

   Record kinds (a kind is a cadence): "start" (the manifest, at each start and resume), "schema", "step" (every log_every steps:
   losses, timing, loader), "mon" (the collapse monitors, every SSL_MON_EVERY steps), "intro" (introspection, every intro_every
   steps: per-conv arrays, intro.h), "eval", "q" (learning-quality metrics, ssl-d's: RankMe on the held set), "probe" (ssl-d's in-training probes), "src" (per-source losses as arrays: names = source ids, only the sources drawn in the interval), "act" (per-conv activation RMS, ReLU-active share and effective rank of the student on the held set, against a random initialisation: ssl_watch.h), "event" (trips, skipped steps, checkpoints,
   the end). Every record has "kind", "step" and "t" (seconds since this start). Appending only: a resumed run adds a start and a
   schema record and goes on; readers take the last schema before a record as its schema.

   Writing costs a few microseconds a record; nothing here touches the GPU. */
#include "cfg.h"
#include <stdio.h>

typedef struct mon mon;

/* dir: the run directory; step0: the step the run starts or resumes at (0: fresh: metrics.jsonl truncated); resume: the checkpoint
   path or nullptr; gpu: the device or -1. Writes run.json and the start record. nullptr (message on stderr) if the files cannot be
   written: the caller decides whether to go on without a stream */
mon *mon_open(const char *dir, const cfg *, int step0, const char *resume, int gpu, int argc, char **argv);
void mon_close(mon *);   /* writes the "end" event if mon_end was not called */
/* the run's end: status 0 finished, else the exit code, with a reason */
void mon_end(mon *, int step, int status, const char *why);
/* run.json's "saw_reserved" (0 at mon_open) set to saw (data.h reserved_saw()); call after each checkpoint. The first 1 also writes a "reserved"
   event. 0, or -1 if run.json cannot be rewritten */
int mon_reserved(mon *, int saw);

/* Declare a metric. kind: the record kind it appears in; unit: "nats", "s", "1" (a ratio), "count", ...; what: one line; na: nullptr
   when the metric must be filled in every record of its kind, else the reason it is empty in this run (the metric is then never
   written). Declarations after the first record of a kind is written are an error (stderr; ignored). key: [a-z0-9_.]+ */
void mon_def(mon *, const char *kind, const char *key, const char *unit, const char *what, const char *na);
/* the same, for a metric that has no value in the first record of its kind after a start (e.g. a change since the previous read); first:
   why. Health does not count that record as a gap */
void mon_def_first(mon *, const char *kind, const char *key, const char *unit, const char *what, const char *na, const char *first);
/* declare a family with one call: key = prefix + name for each name (e.g. per-loss counts) */
void mon_defn(mon *, const char *kind, const char *prefix, const char *const *names, int n, const char *unit, const char *what, const char *na);
/* the schema record: once, after the declarations (mon_row does it itself if needed) */
void mon_schema(mon *);
int  mon_na(const mon *, const char *key);    /* 1 when the key is declared n/a in this run (callers may skip computing it) */

/* the record being built for kind: mon_put sets a value (a key not declared for that kind is an error: stderr, dropped); mon_row
   writes it, with every declared non-n/a key of the kind that was not put left out (a gap, visible to health). A kind's
   record is built in the mon (one pending record per kind) */
void mon_put(mon *, const char *kind, const char *key, double v);
void mon_row(mon *, const char *kind, int step);
/* an "intro" style record of arrays: names[n] and, per field, n values (call mon_arr per field between mon_arr_begin and mon_row) */
void mon_arr_begin(mon *, const char *kind, const char *const *names, int n);
void mon_arr(mon *, const char *kind, const char *field, const double *v, int n);
/* an event: ev one word (trip, skip, ckpt, eval, nonfinite, oom, loader, ...), a free-text message */
void mon_event(mon *, int step, const char *ev, const char *fmt, ...) __attribute__((format(printf, 4, 5)));

/* an introspection step: step a multiple of cfg intro_every (0: never), and the run's first step after a start (the baseline) */
int  mon_intro_due(const mon *, int step);
double mon_time(const mon *);   /* seconds since this start */
const char *mon_dir(const mon *);
const char *mon_git(void);   /* the ultra revision this binary was built from (git describe --always --dirty; "unknown" outside a checkout) */

/* The training run's standard metrics (docs/MONITOR.md has the table): one catalog, used by train.c (mon_def_train) and by the
   readers of older runs (mstream.c maps their TSV columns to these keys). need: when the metric exists */
enum { MN_ALL, MN_TGT, MN_SD, MN_MGM, MN_SSL, MN_GPU, MN_DINO, MN_IBOT };   /* MN_SD: any self-distillation term; DINO / IBOT: that term */
typedef struct { const char *kind, *key, *unit, *what; int need; const char *first; } mon_metric;   /* first: mon_def_first's reason, or nullptr */
extern const mon_metric mon_train[];
extern const int mon_ntrain;
/* nullptr when a metric of that need exists under the switches, else the reason it is legitimately empty. w_sd is the self-distillation
   terms that are on: 0 none, else cfg sd_terms (bit 0 DINO + KoLeo, bit 1 iBOT; 3 both) */
const char *mon_na_reason(int need, int w_sd, int w_mgm, int w_tgt, int gpu);
void mon_def_train(mon *, int w_sd, int w_mgm, int w_tgt, int gpu);

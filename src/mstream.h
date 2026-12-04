#pragma once
/* Reading a run's metrics (mon.h) for `ultra health` and `ultra report`: metrics.jsonl, or for runs older than the stream the TSVs
   train.c and ssl_train.c write (log.tsv, ssl.tsv, ssl_mon.tsv, eval.tsv) with the switches from the checkpoint's cfg, mapped to the
   same keys. A series is one metric over the records of its kind: per record a value, a non-finite value or a gap (the record of
   its kind was written without the key while the schema says it must be there). */
#include <stddef.h>

enum { MS_VAL, MS_NONFINITE, MS_GAP };
typedef struct {
    char *key, *kind, *unit, *what, *na;   /* na: the reason the metric is empty in this run, or nullptr */
    char *first;          /* the first record of its kind after a start has no value by design (mon_def_first), or nullptr */
    int n, cap;
    int *step;
    double *v;            /* MS_NONFINITE: nan / inf as written */
    unsigned char *st;
} mseries;
typedef struct { int step; double t; char *ev, *msg; } mevent;
/* one introspection record: per conv (names) the fields' values */
typedef struct {
    int step, n, nf;
    char **names;
    char **field;
    double **v;           /* v[f][i] */
} mintro;
typedef struct {
    char *dir;
    int legacy;           /* 1: read from the TSVs */
    int inferred;         /* legacy without a checkpoint: the switches were inferred from the files */
    int ns, cs;
    mseries *s;
    int ne;
    mevent *e;
    int ni;
    mintro *in;
    int nrec[8];          /* records per kind: step mon intro eval q probe src */
    int starts;           /* start records (1 + resumes) */
    int since[8];         /* records per kind since the last start */
    int start_step[32];   /* the step of each start record (the first 32) */
    int last_step;        /* the largest step of any record */
    double last_t;        /* "t" of the last record (seconds since its start) */
    double age;           /* seconds since the stream file was last written (now - mtime) */
    long long unix0;      /* the last start's wall time */
    int pid;              /* the last start's process */
    char *cfg;            /* the configuration text (manifest or checkpoint) */
    int w_sd, w_mgm, w_tgt, steps, log_every, intro_every, gpu;
    char *git, *mcc, *host, *started;
    int ended, end_status;   /* an "end" event was seen; its status */
    int bad_lines;        /* lines that did not parse (a partial last line of a live run is not counted) */
} mrun;

mrun *mrun_load(const char *dir);   /* nullptr: neither metrics.jsonl nor log.tsv (message on stderr) */
void mrun_free(mrun *);
const mseries *mrun_get(const mrun *, const char *key);
/* the switches of a cfg text: "key value" lines; dflt when absent */
int mrun_cfg_int(const char *cfg, const char *key, int dflt);
/* the kind index (step 0, mon 1, intro 2, eval 3, q 4) or -1 */
int mrun_kind(const char *kind);

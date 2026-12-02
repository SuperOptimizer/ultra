#pragma once
/* The health rules over a run's metrics (docs/MONITOR.md): `ultra health RUN_DIR` and the verdicts of `ultra report`. Each rule
   gives one verdict (H_NA when the run has nothing it could check, e.g. the collapse rules without w_sd), the first step its
   condition held, a one-line explanation, the evidence (numbers) and what to look at next. */
#include "mstream.h"

enum { H_NA = -1, H_OK, H_WARN, H_FAIL };
typedef struct {
    const char *id;
    int v, first;            /* verdict; first step the rule fired (-1: never) */
    char msg[256], ev[512], next[256];
} hcheck;
typedef struct { const char *id, *doc; } hrule;
extern const hrule health_rules[];
extern const int health_nrules;

/* every rule on the run: out[health_nrules]; returns the worst verdict */
int health_eval(const mrun *, hcheck *out);
const char *health_vname(int v);   /* "n/a" "ok" "warn" "fail" */

/* small robust statistics over finite values (gaps and non-finite skipped), shared with report.c */
int    hs_vals(const mseries *, int from, int to, double *out);   /* finite values of points [from, to) -> out; returns the count */
double hs_median(double *v, int n);                               /* reorders v */
double hs_mad(double *v, int n);                                  /* 1.4826 x median |v - median|: sigma for normal data; reorders v */
double hs_last(const mseries *, int *step);                       /* the last finite value (NaN: none) */

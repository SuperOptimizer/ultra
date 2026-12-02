#pragma once
/* ssl_rel's state, shared by ssl_rel.c and ssl_rel.cu */
#include "ssl_rel.h"
#include "opt.h"
struct srel {
    srel_cfg c;
    int gpu;
    size_t np;
    float *p, *g, *ema;          /* head masters, the step's gradient, ema (kept for opt_step; unused) */
    opt *o;
    int cap;                     /* pairs the buffers hold */
    float *x, *dx;               /* tokens [pairs][2][cg] (A, B) and their gradient */
    int *cnt;                    /* cells pooled per token */
    double var[SREL_NT];         /* target variance EMA per term */
    long nvar[SREL_NT];
    double last[SREL_NT];
    unsigned long ev;            /* srel_eval's shuffle counter */
    void *dev;                   /* device buffers (ssl_rel.cu) */
};
#ifdef __cplusplus
extern "C" {
#endif
void srelg_pool(srel *, const float *tap5, const uint8_t *mk5, const int n5[3], const srel_pair *p, int np);
void srelg_spread(srel *, float *gtap5, const uint8_t *mk5, const int n5[3], const srel_pair *p, int np, float f);
void srelg_free(srel *);
#ifdef __cplusplus
}
#endif

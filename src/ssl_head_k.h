#pragma once
/* What the CPU reference (ssl_head.c) and the device path (ssl_head.cu) of ssl_head.h share: the parameter layout, the state, and the
   host-side pieces that are the same code on both paths (the global head's losses on a handful of tokens, centring, the KoLeo queue,
   the balancer, the monitors). Plain C that is also C++. */
#include "ssl_head.h"
#include "opt.h"
#include <math.h>

enum { SSL_W1, SSL_B1, SSL_W2, SSL_B2, SSL_W3, SSL_B3, SSL_V, SSL_NT };
static inline int ssl_cin(const ssl_cfg *c, int h) { return h ? c->cd : c->cg; }
static inline int ssl_k(const ssl_cfg *c, int h) { return h ? c->kd : c->kg; }
static inline size_t ssl_hsize(const ssl_cfg *c, int h)
{
    const size_t ci = (size_t)ssl_cin(c, h), K = (size_t)ssl_k(c, h), hid = (size_t)c->hid, emb = (size_t)c->emb;
    return hid * ci + hid + hid * hid + hid + emb * hid + emb + K * emb;
}
/* offsets of head h's tensors in the flat parameter array; o[SSL_NT]: its end */
static inline void ssl_lay(const ssl_cfg *c, int h, size_t *o)
{
    const size_t ci = (size_t)ssl_cin(c, h), K = (size_t)ssl_k(c, h), hid = (size_t)c->hid, emb = (size_t)c->emb;
    size_t at = h ? ssl_hsize(c, 0) : 0;
    o[SSL_W1] = at; at += hid * ci;
    o[SSL_B1] = at; at += hid;
    o[SSL_W2] = at; at += hid * hid;
    o[SSL_B2] = at; at += hid;
    o[SSL_W3] = at; at += emb * hid;
    o[SSL_B3] = at; at += emb;
    o[SSL_V] = at; at += K * emb;
    o[SSL_NT] = at;
}

struct sslg;
struct ssl {
    ssl_cfg c;
    int gpu;
    size_t np;
    float *p, *t, *g, *ema;      /* host: masters, teacher, the step's gradient sum, the optimiser's 0.999 EMA (kept, unused) */
    opt *o[2];                   /* the host optimisers (CPU reference), one per head: a held head skips its step (ssl_apply) */
    long held[2];                /* steps a head was held since the last ssl_monitor */
    double rel;                  /* ssl_rel's r for the next ssl_apply (0: none given) */
    long norel;                  /* rel steps without an r (the heads did not step) since the last ssl_monitor */
    int norel_said;              /* the first such step is said on stderr */
    float *pb;                   /* rel: the host masters before the optimiser's step (CPU reference) */
    int armed[2];                /* the guard of a head is armed by its first student call (the SD terms are on: never in the MGM warm start) */
    int hreads[2], probe[2];     /* consecutive reads a head was held; 1: the next read is the release probe (the head steps) */
    struct sslg *d;              /* the device side (gpu >= 0) */
    int host_new;                /* gpu: the host copies p, t, g are older than the device's */
    /* the step */
    uint64_t step;
    double tt;                   /* the teacher temperature of this step */
    int npair, nkoleo, nrow, tdone;
    double *lt, *tq;             /* teacher global logits and targets [max_slot][kg] */
    uint8_t *slot_ok;
    double *cen, *csum;          /* the centre [kg]; the step's sum of teacher global logits */
    int cn;
    float *queue, *pend;         /* KoLeo: [queue][emb] ring; this step's embeddings, pushed by ssl_apply */
    int qn, qpos, npend;
    float *dqz, *dpend;          /* dense Sinkhorn queue: [dq][emb] ring of teacher unit embeddings (the device keeps its own, this is
                                    the host's copy: reference, checkpoint); this step's rows [max_row][emb] (reference only) */
    int dqn, dqpos, ndpend;      /* filled rows, next slot, this step's rows (pushed by ssl_apply) */
    float *gqz, *gpend;          /* global teacher queue: [gq][emb] ring (the device keeps its own; this is the host's copy); this
                                    step's teacher global embeddings by slot [max_slot][emb] (CPU reference) */
    uint8_t *gok;                /* per slot: pooled over at least one cell (an empty crop does not enter the queue) */
    int gqn, gqpos;              /* filled rows, next slot */
    double bv[SSL_NL], brms[SSL_NL];   /* balancer: EMA of each loss's mean square, its count; the last raw RMS */
    double bsc[SSL_NL];          /* the last scale ssl_balance gave each slot (0: none yet) */
    double bss[SSL_NL], bnn[SSL_NL];   /* bal_step: this step's summed square and element count per slot */
    double bsa[SSL_NL], baf[SSL_NL];   /* bal_step: this step's summed square after the scale; the summed square after the scale and */
    double bafn[SSL_NL];               /*   the element count of the steps folded since the last ssl_monitor (rms_after: their combined RMS) */
    long bt[SSL_NL];
    /* the balancer's guards (ssl 5): bpk the largest bias-corrected EMA a slot has had once its EMA spans its horizon (1 / (1 - B2) steps);
       bcf the cap ssl_begin derives from it (a slot fading faster than the median slot keeps its fade instead of being scaled back to
       RMS 1); blast the step + 1 of the slot's last call (a call after a step without one starts its EMA afresh); bdq / bgq the dense and
       global queues' state at the last ssl_begin (-1: none yet; a change starts those slots' EMA afresh) */
    double bpk[SSL_NL], bcf[SSL_NL];
    uint64_t blast[SSL_NL];
    int bdq, bgq;
    /* the uninformative-target guard's student losses (ssl 9): DINO / iBOT summed over the steps since the last read, and those steps */
    double lsum[2];
    long lnum[2];
    int lfold;                   /* this step's losses are in lsum */
    /* monitors */
    double *hg, *hd;             /* prototype usage counts since the last ssl_monitor (argmax of the raw teacher logits) */
    double *hgt, *hdt;           /* the same of the targets: argmax of the centred global logits, of Q after Sinkhorn */
    double th_g, th_d;           /* the sum of the targets' per-row entropies since the last read (rows: ng, nd) */
    int un_g, un_d;              /* consecutive reads whose targets and student loss both sat near log K (the uninformative trip) */
    long ng, nd, agree_n, nn_n, xagree_n;
    double agree_s, nn_s, xagree_s, loss[6];
    long kclip, tok0;           /* since the last read: KoLeo rows at the distance floor; global tokens pooled over no cell */
    int slot_g, slot_d;          /* the balancer slots of the student calls (ssl_student_slots): SSL_GLOBAL, SSL_DENSE or the cross-scan pair */
    /* per-token read-out (ssl_tok_losses): the last student global call's DINO, KoLeo per token [max_tok][2], the last dense call's
       iBOT per token (CPU: tokd [max_row]; device: sslg's TL, downloaded on read); MGM sums per crop id (ssl_mgm_ids) */
    double *tokg, *tokd;
    int ntokg, ntokd;
    const uint8_t *mid;
    double msum[2 * SSL_MAXID];
    struct sgeo *geo;            /* the geometry rows' loss state and this arena's targets (ssl_head_geom) */
    const float *geo_t, *geo_w;
    /* CPU reference only */
    double *xt, *q;              /* the teacher's dense features [max_row][cd]; the dense targets [max_row][kd] */
};

#ifdef __cplusplus
extern "C" {
#endif
/* host, both paths (ssl_head.c) */
/* the global losses of n tokens from their logits L [n][kg] and unit embeddings Z [n][emb]: dl [n][kg] and dz [n][emb] are the
   gradients of npair x (the returned loss) (so that the head's backward runs at per-token magnitude: the device's fp16 operands);
   out: DINO, KoLeo (each already divided by npair / nkoleo, KoLeo not yet weighted) */
void ssl_gloss(ssl *s, const double *L, const double *Z, const ssl_tok *tok, const int *cnt, int n, double *dl, double *dz, double out[2]);
/* KoLeo's distance floor: 2^-11, the fp16 resolution of a difference of two unit vectors (each component ~1/sqrt(emb) carries a
   relative rounding of 2^-11, so the distance carries 2^-11 whatever emb is). The device head runs its products with fp16 operands:
   below this a pair is one point there, and 1 / d grew to 1e6 - 1e8 at near-duplicates (ssl-a-2's long5: non-finite head steps) */
#define SSL_KOLEO_FLOOR 0x1p-11
void ssl_gtargets(ssl *s);       /* tq from lt (centring), the centre's sum, the global usage counts */
void ssl_post(ssl *s);           /* after a taken step: centre, queues */
int  ssl_dq_on(const ssl *s);    /* the dense queue joins this step's Sinkhorn */
int  ssl_gq_on(const ssl *s);    /* the global queue: the global targets by Sinkhorn over the step's rows and the queue */
/* device (ssl_head.cu) */
struct sslg *sslg_open(ssl *s);
void   sslg_close(struct sslg *);
size_t sslg_bytes(const ssl_cfg *);
void   sslg_begin(ssl *s);
void   sslg_teacher_global(ssl *s, const float *tap5, const uint8_t *mk5, const int n5[3], const int (*box)[6], int nb, int slot0);
void   sslg_teacher_dense(ssl *s, const float *tap3, const int32_t *cell, int n, int row0);
void   sslg_teacher_end(ssl *s);
double sslg_student_global(ssl *s, const float *tap5, const uint8_t *mk5, const int n5[3], const ssl_tok *tok, int nt, float *gtap5);
double sslg_student_dense(ssl *s, const float *tap3, size_t V3, const int32_t *cell, const int32_t *row, int n, float *gtap3);
double sslg_mgm(ssl *s, const float *lg, const uint8_t *target, const uint8_t *mask, size_t V, float *g, float *scale);
int    sslg_apply(ssl *s, const int hold[2]);
/* ssl_head_rows16's passes: the losses and sums of squares (acc as ssl_hrloss_k's), the geometry rows widened to an fp32 scratch,
   the pack with the balancer scales */
void   sslg_hrows_loss(ssl *s, const uint16_t *lg, size_t V, const uint8_t *set, const uint8_t *wt, const uint8_t *tg, const uint8_t *mk, double acc[7]);
float *sslg_hrows_geo(ssl *s, const uint16_t *lg, size_t V);
void   sslg_hrows_pack(ssl *s, const uint16_t *lg, size_t V, int K, const uint8_t *set, const uint8_t *wt, const uint8_t *tg, const uint8_t *mk,
                       const float *gs, const uint8_t *skip, float fi, float fm, float fg, uint32_t seed, uint8_t *gz);
/* rel: the factor that makes a tensor's step RMS r x its reference's RMS: ssr / nr the reference's sum of squares and size, ssd / nd
   the step's (both paths) */
static inline double ssl_relf(double r, double ssr, size_t nr, double ssd, size_t nd)
{
    return ssd > 0 && ssr > 0 ? r * sqrt(ssr / (double)nr) / sqrt(ssd / (double)nd) : 0;
}
static inline int ssl_relref(int k) { return k == SSL_B1 || k == SSL_B2 || k == SSL_B3 ? k - 1 : k; }   /* a bias by its layer's matrix */   /* hold[h]: skip head h's optimiser step and teacher EMA */
double sslg_rows_ce(ssl *s, int slot, const float *lg, int nr, const uint8_t *set, const uint8_t *wt, size_t V, float *g, float *scale);
void   sslg_down(ssl *s);        /* device masters, teacher, gradient -> s->p, s->t, s->g */
void   sslg_up(ssl *s);
int    sslg_targets(ssl *s, float *q);
size_t sslg_state(ssl *s, void *buf);
void   sslg_restore(ssl *s, const void *buf, size_t n);
void   sslg_usage(ssl *s);
void   sslg_dqcopy(ssl *s, int to, int from, int n);   /* device ring rows to .. to + n - 1 = this step's teacher rows from .. */
void   sslg_dqdown(ssl *s);      /* device ring -> s->dqz */
void   sslg_gqdown(ssl *s);      /* device global ring -> s->gqz */
void   sslg_gqcopy(ssl *s, int to, int slot);   /* the step's teacher global embedding of slot -> ring row to */
void   sslg_gq_targets(ssl *s, const int *slot, int n, int M, float *q);   /* Sinkhorn over the n slots' rows and M queue rows: q [n][kg] */
void   sslg_gz_pack(ssl *s, const float *g, int K, const float *scale, size_t V, uint32_t seed, uint8_t *gz);
int    sslg_tokd(ssl *s, double *out);          /* the last dense call's per-token iBOT, downloaded */
void   sslg_mids(ssl *s);                       /* MGM's per-id sums into s->msum */
void   sslg_rows_clear(float *g, int K, size_t V, const uint8_t *skip, unsigned live);   /* ssl_head_rows: rows not in live zeroed, live rows at skipped voxels */
void   sslg_embed(ssl *s, int head, int teacher, const float *x, int n, float *z);       /* the dense usage counts of the device added to s->hd, the device's cleared */
#ifdef __cplusplus
}
#endif

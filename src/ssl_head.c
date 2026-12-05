/* The self-distillation heads and losses of ssl_head.h: the CPU reference (gpu < 0; double arithmetic on the fp32 masters, one
   thread, the definition the device path of ssl_head.cu is checked against) and the host-side pieces both paths run.

   The heads' optimiser is their own instance of opt.h (gopt.h on the device), separate from the backbone's, and every head tensor
   is an Adam segment under kind 0 (opt.h's AdamW without decay, step size ssl_cfg.lr). Why not the backbone's adaptive Muon:
     - NorMuon's step is relative to each row's own standard deviation, which is the right unit only for a weight-standardised conv
       (the row's function depends on its direction alone). The heads' linear layers are not standardised, and two of the four
       matrices per head are taller than wide (hid x c, K x emb), which opt.h's matrices exclude (co <= k).
     - kind 2's controllers (DoG's distance from the start, autocool's stationarity test) presume one fixed objective. The heads
       chase a teacher that moves every step, and their parameters must not be pooled with the backbone's in those statistics.
   ssl_cfg.opt can still select kind 1 or 2 (all segments stay Adam segments, under kind 2's global factor) for a comparison.

   Formulas, per head (ssl_head.h has the layout):
     a1 = W1 x + b1, h1 = gelu(a1), a2 = W2 h1 + b2, h2 = gelu(a2), y = W3 h2 + b3, r = sqrt(|y|^2 + 1e-24), z = y / r,
     wn_k = V_k / sqrt(|V_k|^2 + 1e-24), l_k = z . wn_k;  gelu(x) = x (1 + erf(x / sqrt 2)) / 2.
   Teacher targets: global q = softmax((l - centre) / tt), centre <- 0.9 centre + 0.1 mean of the step's teacher global logits (after
   the step); dense: E = exp((l - 1) / tt) (l <= 1: no overflow), then Sinkhorn-Knopp as upstream's sinkhorn_knopp_teacher in its
   scaling-vector form: u = 1; iters x { v_k = 1 / (K sum_i u_i E_ik); u_i = 1 / (N sum_k E_ik v_k) }; Q_ik = N u_i E_ik v_k, so
   every row of Q sums to 1 and every prototype's column to about N / K. */
#include "ssl_head_k.h"
#include "ssl_geom.h"
#include "ultra.h"
#include "fp.h"
#include "opt_k.h"
#include "ref.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

ssl_cfg ssl_defaults(void)
{
    return (ssl_cfg){.cg = 192, .cd = 128, .hid = 2048, .emb = 256, .kg = 4096, .kd = 8192, .max_slot = 64, .max_tok = 64, .max_row = 16384,
                     .queue = 256, .sk_iters = 3, .dq = 16384, .dq_from = 5000, .gq = 0, .gq_from = 0, .tt_steps = 37500, .ts = 0.1f, .tt0 = 0.04f, .tt1 = 0.07f, .centre = 0.9f, .ema = 0.994f,
                     .w_koleo = 0.1f, .opt = 0, .lr = 1e-3f, .balance = 1, .rel = 1};
}

/* ---- initialisation: upstream's head (truncated normal, standard deviation 0.02, cut at 2 sigma; biases 0); prototypes: normal
   directions (only the direction of a weight-normed row counts) ---- */
static uint64_t sm64(uint64_t *s) { uint64_t z = (*s += 0x9e3779b97f4a7c15ull); z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ull; z = (z ^ z >> 27) * 0x94d049bb133111ebull; return z ^ z >> 31; }
static double nrm(uint64_t *s)
{
    const double u = ((double)(sm64(s) >> 11) + 0.5) * 0x1p-53, v = (double)(sm64(s) >> 11) * 0x1p-53;
    return sqrt(-2 * log(u)) * cos(6.283185307179586 * v);
}
static void init(const ssl_cfg *c, float *p, uint64_t seed)
{
    uint64_t st = seed ^ 0x55cc33aa0f0f1234ull;
    for (int h = 0; h < 2; h++) {
        size_t o[SSL_NT + 1];
        ssl_lay(c, h, o);
        for (int t = 0; t < SSL_NT; t++)
            for (size_t i = o[t]; i < o[t + 1]; i++) {
                if (t == SSL_B1 || t == SSL_B2 || t == SSL_B3) { p[i] = 0; continue; }
                double x = nrm(&st);
                if (t != SSL_V) { while (fabs(x) > 2) x = nrm(&st); x *= 0.02; }
                p[i] = (float)x;
            }
    }
}

ssl *ssl_open(const ssl_cfg *c, int gpu, uint64_t seed)
{
    ssl *s = calloc(1, sizeof *s);
    s->c = *c;
    s->c.gq = ssl_gq_resolve(c);
    s->gpu = gpu;
    if (c->cg < 1 || c->cd < 1 || c->hid < 1 || c->emb < 2 || c->kg < 2 || c->kd < 2 || c->max_slot < 1 || c->max_tok < 1 || c->max_row < 1 || c->queue < 1 ||
        c->sk_iters < 0 || c->dq < 0 || s->c.gq < 0 || !fp_pos32(c->ts) || !fp_pos32(c->tt0) || !fp_pos32(c->tt1)) { fprintf(stderr, "ssl_open: a size or temperature of the configuration is not positive\n"); exit(2); }
    if (gpu >= 0 && (c->cg % 16 || c->cd % 16 || c->hid % 16 || c->emb % 16 || c->kg % 16 || c->kd % 16 || c->dq % 16 || c->dq > 65535 || s->c.gq % 16 || s->c.gq > 65535)) {
        fprintf(stderr, "ssl_open: on the device every width (cg, cd, hid, emb, kg, kd) and the queues dq, gq are multiples of 16, at most 65535 (the tensor-core products of gopt.h)\n");
        exit(2);
    }
    s->np = ssl_hsize(c, 0) + ssl_hsize(c, 1);
    s->p = malloc(s->np * 4); s->t = malloc(s->np * 4); s->ema = malloc(s->np * 4);
    s->g = calloc(s->np, 4);
    init(c, s->p, seed);
    memcpy(s->t, s->p, s->np * 4);
    memcpy(s->ema, s->p, s->np * 4);
    s->lt = calloc((size_t)c->max_slot * c->kg, 8); s->tq = calloc((size_t)c->max_slot * c->kg, 8);
    s->slot_ok = calloc(c->max_slot, 1);
    s->cen = calloc(c->kg, 8); s->csum = calloc(c->kg, 8);
    s->queue = calloc((size_t)c->queue * c->emb, 4); s->pend = calloc((size_t)c->queue * c->emb, 4);
    s->hg = calloc(c->kg, 8); s->hd = calloc(c->kd, 8);
    s->hgt = calloc(c->kg, 8); s->hdt = calloc(c->kd, 8);
    s->tokg = calloc(2 * (size_t)c->max_tok, 8); s->tokd = calloc((size_t)c->max_row, 8);
    s->dqz = calloc((size_t)c->dq * c->emb + 1, 4);
    s->gqz = calloc((size_t)s->c.gq * c->emb + 1, 4); s->gpend = calloc((size_t)c->max_slot * c->emb, 4); s->gok = calloc(c->max_slot, 1);
    s->tt = c->tt0;
    s->slot_g = SSL_GLOBAL; s->slot_d = SSL_DENSE;
    for (int k = 0; k < SSL_NL; k++) s->bcf[k] = 1;
    s->bdq = s->bgq = -1;
    if (gpu >= 0) s->d = sslg_open(s);
    else {
        for (int h = 0; h < 2; h++) {
            const size_t n = ssl_hsize(c, h);
            const opt_seg seg = {0, 0, 0, 0, n};
            s->o[h] = opt_open(c->opt, &seg, 1, n, seed + (uint64_t)h);
            opt_lr(s->o[h], c->rel ? 1.0 : c->lr);   /* rel: the direction only, ssl_apply sizes the step */
        }
        s->xt = calloc((size_t)c->max_row * c->cd, 8);
        s->q = calloc((size_t)c->max_row * c->kd, 8);
        s->dpend = calloc((size_t)c->max_row * c->emb, 4);
    }
    return s;
}
void ssl_close(ssl *s)
{
    if (!s) return;
    if (s->d) sslg_close(s->d);
    opt_close(s->o[0]); opt_close(s->o[1]);
    free(s->p); free(s->t); free(s->g); free(s->ema); free(s->lt); free(s->tq); free(s->slot_ok); free(s->cen); free(s->csum);
    free(s->queue); free(s->pend); free(s->hg); free(s->hd); free(s->hgt); free(s->hdt); free(s->xt); free(s->q); free(s->dqz); free(s->dpend); free(s->gqz); free(s->gpend); free(s->gok);
    free(s->tokg); free(s->tokd); free(s->pb);
    free(s);
}
size_t ssl_bytes(const ssl_cfg *c) { return sslg_bytes(c); }
size_t ssl_np(const ssl *s) { return s->np; }
static void host(ssl *s) { if (s->d && s->host_new) { sslg_down(s); s->host_new = 0; } }
float *ssl_params(ssl *s) { host(s); return s->p; }
float *ssl_teacher(ssl *s) { host(s); return s->t; }
const float *ssl_grads(ssl *s) { host(s); return s->g; }
void ssl_sync(ssl *s) { if (s->d) sslg_up(s); }
int ssl_gq_on(const ssl *s) { return s->c.gq > 0 && s->gqn == s->c.gq && s->step >= (uint64_t)s->c.gq_from; }
int ssl_gq_len(const ssl *s) { return s->c.gq; }
int ssl_dq_on(const ssl *s) { return s->c.dq > 0 && s->dqn == s->c.dq && s->step >= (uint64_t)s->c.dq_from; }

/* ---- the balancer ----
   Each slot's gradient is scaled to RMS 1 by an EMA of its mean square (B2: a horizon of 1 / (1 - B2) = 100 steps), with two guards (ssl 5):
   - a slot that had no call for a step or more (a held head, a loss switched on late) and a queue that comes on (the dense queue at dq_from,
     the global queue) start that slot's EMA afresh: an EMA of the old, smaller gradients would scale the first new ones up by
     sqrt(ms_now / ms_old) for a whole horizon;
   - a slot whose gradient fades faster than the run's other slots is not scaled back to RMS 1 (that would turn a fading loss, e.g. DINO
     near collapse, into full-strength noise): its fade, sqrt(EMA / its largest EMA since the horizon filled), divided by the median fade
     of the slots that stepped, caps its scale (bcf, at most 1). Slots fading together (every gradient shrinks as the losses fall) keep RMS
     1; one slot alone always does. Only with ssl_cfg.bal_fade (cfg ssl_balfade; off by default); the peaks are tracked either way. */
static void bal_reset(ssl *s, int k) { s->bv[k] = 0, s->bt[k] = 0, s->bpk[k] = 0, s->bcf[k] = 1; }
static void bal_guards(ssl *s)   /* ssl_begin, after the previous step's fold */
{
    const double H = 1.0 / (1.0 - (double)B2);
    double ph[SSL_NL], srt[SSL_NL];
    int n = 0;
    for (int k = 0; k < SSL_NL; k++) {
        ph[k] = -1;
        if (s->bt[k] <= 0) continue;
        const double vh = s->bv[k] / (1.0 - pow((double)B2, (double)s->bt[k]));
        if ((double)s->bt[k] >= H && vh > s->bpk[k]) s->bpk[k] = vh;
        const int live = s->blast[k] && s->blast[k] >= s->step;   /* called in the last step (blast: that step + 1) */
        if (s->bpk[k] > 0 && live) ph[k] = sqrt(vh / s->bpk[k]), srt[n++] = ph[k];
    }
    for (int i = 1; i < n; i++) for (int j = i; j > 0 && srt[j - 1] > srt[j]; j--) { const double x = srt[j]; srt[j] = srt[j - 1]; srt[j - 1] = x; }
    const double med = n ? (n % 2 ? srt[n / 2] : 0.5 * (srt[n / 2 - 1] + srt[n / 2])) : 1;
    for (int k = 0; k < SSL_NL; k++) s->bcf[k] = s->c.bal_fade && ph[k] >= 0 && med > 0 && ph[k] < med ? ph[k] / med : 1;
}
float ssl_balance(ssl *s, int slot, double sumsq, size_t nelem)
{
    if (slot < 0 || slot >= SSL_NL) { fprintf(stderr, "ssl_balance: slot %d\n", slot); exit(2); }
    if (!fp_pos64(sumsq) || !nelem) return 1;   /* no gradient (or a non-finite one, which the step's own guard refuses): nothing to scale */
    if (s->blast[slot] && s->step > s->blast[slot] && s->c.balance) bal_reset(s, slot);   /* a step or more without a call: afresh */
    s->blast[slot] = s->step + 1;
    const double ms = sumsq / (double)nelem;
    if (s->c.bal_step && s->c.balance) {   /* the step's calls share one scale; the EMA takes the step's sum at the next ssl_begin */
        s->bss[slot] += sumsq, s->bnn[slot] += (double)nelem;
        if (!s->bt[slot]) s->brms[slot] = sqrt(s->bss[slot] / s->bnn[slot]);
        const double v = s->bt[slot] ? s->bv[slot] / (1.0 - pow((double)B2, (double)s->bt[slot])) : s->bss[slot] / s->bnn[slot];
        const float f = (float)(s->bsc[slot] = s->bcf[slot] / sqrt(v));
        s->bsa[slot] += (double)f * f * sumsq;
        return f;
    }
    s->brms[slot] = sqrt(ms);
    if (!s->c.balance) return (float)(s->bsc[slot] = 1);
    s->bv[slot] = (double)B2 * s->bv[slot] + (1.0 - (double)B2) * ms;
    s->bt[slot]++;
    const float f = (float)(s->bcf[slot] / sqrt(s->bv[slot] / (1.0 - pow((double)B2, (double)s->bt[slot]))));
    s->bsc[slot] = f;
    return f;
}

/* ---- host pieces of both paths ---- */
static void sinkhorn(double *Eq, int N, int K, int iters);
/* the global targets by Sinkhorn over the step's teacher rows and the global queue's rows (ssl_gq_on): E = exp((l - 1) / tt) as the
   dense head's, the queue's rows scored against the teacher's current prototypes; the step's rows of Q, each normalised, are the
   targets. Centring is not applied (its EMA still runs) */
static void gq_targets(ssl *s)
{
    const int K = s->c.kg, E = s->c.emb, M = s->c.gq;
    int *slot = malloc((size_t)s->c.max_slot * sizeof(int)), n = 0;
    for (int t = 0; t < s->c.max_slot; t++) if (s->slot_ok[t] && s->gok[t]) slot[n++] = t;   /* a crop pooled over no cell has no target */
    if (s->d) {
        float *q = malloc((size_t)n * K * 4);
        sslg_gq_targets(s, slot, n, M, q);
        for (size_t i = 0; i < (size_t)n * K; i++) s->tq[(size_t)slot[i / K] * K + i % K] = q[i];
        free(q);
    } else {
        size_t o[SSL_NT + 1];
        ssl_lay(&s->c, 0, o);
        double *wn = malloc((size_t)K * E * 8), *Eq = malloc((size_t)(n + M) * K * 8);
        for (int k = 0; k < K; k++) {   /* the teacher's prototypes, weight-normed (head_fwd's) */
            const float *v = s->t + o[SSL_V] + (size_t)k * E;
            double a = 1e-24;
            for (int e = 0; e < E; e++) a += (double)v[e] * v[e];
            for (int e = 0; e < E; e++) wn[(size_t)k * E + e] = (double)v[e] / sqrt(a);
        }
        for (int i = 0; i < n; i++)
            for (int k = 0; k < K; k++) Eq[(size_t)i * K + k] = exp((s->lt[(size_t)slot[i] * K + k] - 1) / s->tt);
        for (int j = 0; j < M; j++)
            for (int k = 0; k < K; k++) {
                double a = 0;
                for (int e = 0; e < E; e++) a += (double)s->gqz[(size_t)j * E + e] * wn[(size_t)k * E + e];
                Eq[(size_t)(n + j) * K + k] = exp((a - 1) / s->tt);
            }
        sinkhorn(Eq, n + M, K, s->c.sk_iters ? s->c.sk_iters : 1);
        for (int i = 0; i < n; i++) memcpy(s->tq + (size_t)slot[i] * K, Eq + (size_t)i * K, (size_t)K * 8);
        free(wn); free(Eq);
    }
    for (int i = 0; i < n; i++) {   /* each target row normalised; usage and entropy as the centred path's */
        double *q = s->tq + (size_t)slot[i] * K, Z = 0, hq = 0;
        const double *l = s->lt + (size_t)slot[i] * K;
        int am = 0, at = 0;
        for (int k = 0; k < K; k++) { Z += q[k]; s->csum[k] += l[k]; if (l[k] > l[am]) am = k; if (q[k] > q[at]) at = k; }
        for (int k = 0; k < K; k++) { q[k] /= Z; if (q[k] > 0) hq -= q[k] * log(q[k]); }
        s->th_g += hq;
        s->hg[am] += 1; s->hgt[at] += 1; s->ng++; s->cn++;
    }
    free(slot);
}
void ssl_gtargets(ssl *s)
{
    const int K = s->c.kg;
    if (ssl_gq_on(s)) { gq_targets(s); return; }
    for (int t = 0; t < s->c.max_slot; t++) {
        if (!s->slot_ok[t] || !s->gok[t]) continue;   /* a crop pooled over no cell (all skipped) has no target: its logits are the bias's */
        const double *l = s->lt + (size_t)t * K;
        double *q = s->tq + (size_t)t * K, mx = -DBL_MAX, Z = 0;
        int am = 0, at = 0;
        for (int k = 0; k < K; k++) {
            if (l[k] > l[am]) am = k;
            s->csum[k] += l[k];
            q[k] = (l[k] - (s->c.centre >= 0 ? s->cen[k] : 0)) / s->tt;
            if (q[k] > mx) mx = q[k], at = k;
        }
        for (int k = 0; k < K; k++) Z += (q[k] = exp(q[k] - mx));
        double hq = 0;
        for (int k = 0; k < K; k++) { q[k] /= Z; if (q[k] > 0) hq -= q[k] * log(q[k]); }
        s->th_g += hq;
        s->hg[am] += 1; s->hgt[at] += 1; s->ng++; s->cn++;
    }
}
void ssl_gloss(ssl *s, const double *L, const double *Z, const ssl_tok *tok, const int *cnt, int n, double *dl, double *dz, double out[2])
{
    const int K = s->c.kg, E = s->c.emb;
    const double its = 1.0 / s->c.ts;
    double dino = 0, kol = 0, *T = malloc(K * 8);
    memset(dl, 0, (size_t)n * K * 8);
    memset(dz, 0, (size_t)n * E * 8);
    memset(s->tokg, 0, (size_t)n * 2 * 8);
    s->ntokg = n;
    for (int i = 0; i < n; i++) {
        int m = 0;
        memset(T, 0, K * 8);
        for (int a = 0; a < 2; a++) {
            const int t = tok[i].tgt[a];
            if (t < 0) continue;
            if (t >= s->c.max_slot || !s->slot_ok[t] || !s->tdone) { fprintf(stderr, "ssl_student_global: token %d names teacher slot %d, which this step has not filled\n", i, t); exit(2); }
            if (!s->gok[t]) continue;   /* the teacher's crop pooled over no cell: no target */
            for (int k = 0; k < K; k++) T[k] += s->tq[(size_t)t * K + k];
            m++;
        }
        if (!m || !cnt[i]) continue;   /* no target, or a student token pooled over no cell (the bias's logits): no DINO */
        const double *l = L + (size_t)i * K;
        double mx = -DBL_MAX, Zs = 0, sT = 0;
        for (int k = 0; k < K; k++) { mx = fmax(mx, l[k]); sT += T[k]; }
        for (int k = 0; k < K; k++) Zs += exp((l[k] - mx) * its);
        const double lz = log(Zs);
        for (int k = 0; k < K; k++) {
            const double lp = (l[k] - mx) * its - lz;
            s->tokg[2 * i] -= T[k] * lp;
            dl[(size_t)i * K + k] = (sT * exp(lp) - T[k]) * its;
        }
        dino += s->tokg[2 * i];
    }
    const double kap = s->nkoleo > 0 ? (double)s->c.w_koleo * (s->npair > 0 ? s->npair : 1) / s->nkoleo : 0;
    /* KoLeo: a token pooled over no cell (cnt 0: its crop's box is all skipped) is the head's bias-only embedding, the same every
       time: it is neither scored, nor a neighbour, nor queued. Distances below SSL_KOLEO_FLOOR count as the floor: loss -log(floor),
       and the push apart keeps its direction with |dz| <= kap / floor */
    for (int i = 0; i < n; i++) s->tok0 += !cnt[i];
    for (int i = 0; i < n; i++) {
        if (!tok[i].koleo || !cnt[i]) continue;
        const double *zi = Z + (size_t)i * E;
        double best = DBL_MAX;
        int bj = -1, bq = -1;
        for (int j = 0; j < n; j++) {
            if (j == i || !tok[j].koleo || !cnt[j] || tok[j].place == tok[i].place) continue;
            double d2 = 0;
            for (int e = 0; e < E; e++) { const double x = zi[e] - Z[(size_t)j * E + e]; d2 += x * x; }
            if (d2 < best) { best = d2; bj = j; bq = -1; }
        }
        for (int q = 0; q < s->qn; q++) {
            double d2 = 0;
            for (int e = 0; e < E; e++) { const double x = zi[e] - (double)s->queue[(size_t)q * E + e]; d2 += x * x; }
            if (d2 < best) { best = d2; bq = q; bj = -1; }
        }
        if (s->npend < s->c.queue) { for (int e = 0; e < E; e++) s->pend[(size_t)s->npend * E + e] = (float)zi[e]; s->npend++; }
        if (bj < 0 && bq < 0) continue;
        const double d = sqrt(best), df = fmax(d, SSL_KOLEO_FLOOR);
        s->kclip += d < SSL_KOLEO_FLOOR;
        kol -= log(df);
        s->tokg[2 * i + 1] = -log(df);
        s->nn_s += d; s->nn_n++;
        if (d > 0) {
            const double c = kap / (df * df);
            for (int e = 0; e < E; e++) {
                const double x = zi[e] - (bj >= 0 ? Z[(size_t)bj * E + e] : (double)s->queue[(size_t)bq * E + e]);
                dz[(size_t)i * E + e] -= c * x;
                if (bj >= 0) dz[(size_t)bj * E + e] += c * x;
            }
        }
    }
    free(T);
    out[0] = dino / (s->npair > 0 ? s->npair : 1);
    out[1] = kol / (s->nkoleo > 0 ? s->nkoleo : 1);
    if (s->slot_g == SSL_GLOBAL) { s->loss[0] += out[0]; s->loss[1] += out[1]; }
    else s->loss[4] += out[0] + (double)s->c.w_koleo * out[1];
}
void ssl_post(ssl *s)
{
    const int K = s->c.kg, E = s->c.emb;
    if (s->cn && s->c.centre >= 0)
        for (int k = 0; k < K; k++) s->cen[k] = (double)s->c.centre * s->cen[k] + (1.0 - (double)s->c.centre) * s->csum[k] / s->cn;
    for (int i = 0; i < s->npend; i++) {
        memcpy(s->queue + (size_t)s->qpos * E, s->pend + (size_t)i * E, (size_t)E * 4);
        s->qpos = (s->qpos + 1) % s->c.queue;
        if (s->qn < s->c.queue) s->qn++;
    }
    s->npend = 0;
    /* the dense queue: this step's teacher rows, the last dq of them if there are more */
    const int M = s->c.dq;
    int n = s->ndpend, from = n > M ? n - M : 0;
    for (n -= from; M && n > 0;) {
        const int c = n < M - s->dqpos ? n : M - s->dqpos;
        if (s->d) sslg_dqcopy(s, s->dqpos, from, c);
        else memcpy(s->dqz + (size_t)s->dqpos * E, s->dpend + (size_t)from * E, (size_t)c * E * 4);
        s->dqpos = (s->dqpos + c) % M;
        s->dqn = s->dqn + c < M ? s->dqn + c : M;
        from += c; n -= c;
    }
    s->ndpend = 0;
    for (int t = 0; s->c.gq && t < s->c.max_slot; t++) {   /* the global queue: this step's teacher global embeddings */
        if (!s->slot_ok[t] || !s->gok[t]) continue;
        if (s->d) sslg_gqcopy(s, s->gqpos, t);
        else memcpy(s->gqz + (size_t)s->gqpos * E, s->gpend + (size_t)t * E, (size_t)E * 4);
        s->gqpos = (s->gqpos + 1) % s->c.gq;
        if (s->gqn < s->c.gq) s->gqn++;
    }
    s->cn = 0;
    memset(s->csum, 0, (size_t)K * 8);
}

/* ---- the CPU reference of one head ---- */
static double gelu(double x) { return 0.5 * x * (1 + erf(x * 0.7071067811865476)); }
static double dgelu(double x) { return 0.5 * (1 + erf(x * 0.7071067811865476)) + x * exp(-0.5 * x * x) * 0.3989422804014327; }
typedef struct { int n, ci, K; double *x, *a1, *h1, *a2, *h2, *y, *z, *r, *wn, *vn, *l; } hb;
static hb hb_new(const ssl *s, int h, int n)
{
    const int ci = ssl_cin(&s->c, h), K = ssl_k(&s->c, h), H = s->c.hid, E = s->c.emb;
    hb b = {.n = n, .ci = ci, .K = K};
    b.x = calloc((size_t)n * ci, 8);
    b.a1 = malloc((size_t)n * H * 8); b.h1 = malloc((size_t)n * H * 8); b.a2 = malloc((size_t)n * H * 8); b.h2 = malloc((size_t)n * H * 8);
    b.y = malloc((size_t)n * E * 8); b.z = malloc((size_t)n * E * 8); b.r = malloc((size_t)n * 8);
    b.wn = malloc((size_t)K * E * 8); b.vn = malloc((size_t)K * 8); b.l = malloc((size_t)n * K * 8);
    return b;
}
static void hb_free(hb *b) { free(b->x); free(b->a1); free(b->h1); free(b->a2); free(b->h2); free(b->y); free(b->z); free(b->r); free(b->wn); free(b->vn); free(b->l); }
/* y [n][co] = b + W x, W [co][ci] */
static void lin(const float *W, const float *b, const double *x, int n, int ci, int co, double *y)
{
    for (int i = 0; i < n; i++)
        for (int o = 0; o < co; o++) {
            double a = b[o];
            const float *w = W + (size_t)o * ci;
            const double *xi = x + (size_t)i * ci;
            for (int c = 0; c < ci; c++) a += (double)w[c] * xi[c];
            y[(size_t)i * co + o] = a;
        }
}
/* G_W += nm dy^T x, G_b += nm sum dy; dx = dy W (dx nullptr: not wanted) */
static void lin_bwd(const float *W, const double *x, const double *dy, int n, int ci, int co, double nm, float *GW, float *Gb, double *dx)
{
    double *gw = calloc((size_t)co * ci, 8), *gb = calloc(co, 8);
    if (dx) memset(dx, 0, (size_t)n * ci * 8);
    for (int i = 0; i < n; i++)
        for (int o = 0; o < co; o++) {
            const double d = dy[(size_t)i * co + o];
            const float *w = W + (size_t)o * ci;
            const double *xi = x + (size_t)i * ci;
            double *g = gw + (size_t)o * ci;
            gb[o] += d;
            for (int c = 0; c < ci; c++) g[c] += d * xi[c];
            if (dx) for (int c = 0; c < ci; c++) dx[(size_t)i * ci + c] += d * (double)w[c];
        }
    for (size_t j = 0; j < (size_t)co * ci; j++) GW[j] += (float)(nm * gw[j]);
    if (Gb) for (int o = 0; o < co; o++) Gb[o] += (float)(nm * gb[o]);
    free(gw); free(gb);
}
static void head_fwd(const ssl *s, int h, const float *P, hb *b)
{
    const int n = b->n, ci = b->ci, K = b->K, H = s->c.hid, E = s->c.emb;
    size_t o[SSL_NT + 1];
    ssl_lay(&s->c, h, o);
    lin(P + o[SSL_W1], P + o[SSL_B1], b->x, n, ci, H, b->a1);
    for (size_t j = 0; j < (size_t)n * H; j++) b->h1[j] = gelu(b->a1[j]);
    lin(P + o[SSL_W2], P + o[SSL_B2], b->h1, n, H, H, b->a2);
    for (size_t j = 0; j < (size_t)n * H; j++) b->h2[j] = gelu(b->a2[j]);
    lin(P + o[SSL_W3], P + o[SSL_B3], b->h2, n, H, E, b->y);
    for (int i = 0; i < n; i++) {
        double q = 1e-24;
        for (int e = 0; e < E; e++) q += b->y[(size_t)i * E + e] * b->y[(size_t)i * E + e];
        b->r[i] = sqrt(q);
        for (int e = 0; e < E; e++) b->z[(size_t)i * E + e] = b->y[(size_t)i * E + e] / b->r[i];
    }
    for (int k = 0; k < K; k++) {
        const float *v = P + o[SSL_V] + (size_t)k * E;
        double q = 1e-24;
        for (int e = 0; e < E; e++) q += (double)v[e] * v[e];
        b->vn[k] = sqrt(q);
        for (int e = 0; e < E; e++) b->wn[(size_t)k * E + e] = (double)v[e] / b->vn[k];
    }
    for (int i = 0; i < n; i++)
        for (int k = 0; k < K; k++) {
            double a = 0;
            for (int e = 0; e < E; e++) a += b->z[(size_t)i * E + e] * b->wn[(size_t)k * E + e];
            b->l[(size_t)i * K + k] = a;
        }
}
/* the backward of head_fwd: dl [n][K] the gradient at the logits, dzx [n][emb] a further gradient at z (or nullptr); the parameter
   gradient times nm is added to G (the whole flat array), dx [n][ci] = nm x the gradient at the head's input */
static void head_bwd(const ssl *s, int h, const float *P, const hb *b, const double *dl, const double *dzx, double nm, float *G, double *dx)
{
    const int n = b->n, ci = b->ci, K = b->K, H = s->c.hid, E = s->c.emb;
    size_t o[SSL_NT + 1];
    ssl_lay(&s->c, h, o);
    double *dz = calloc((size_t)n * E, 8), *dwn = calloc((size_t)K * E, 8), *dy = malloc((size_t)n * E * 8), *dh = malloc((size_t)n * H * 8), *dh1 = malloc((size_t)n * H * 8);
    if (dzx) memcpy(dz, dzx, (size_t)n * E * 8);
    for (int i = 0; i < n; i++)
        for (int k = 0; k < K; k++) {
            const double d = dl[(size_t)i * K + k];
            for (int e = 0; e < E; e++) { dz[(size_t)i * E + e] += d * b->wn[(size_t)k * E + e]; dwn[(size_t)k * E + e] += d * b->z[(size_t)i * E + e]; }
        }
    for (int k = 0; k < K; k++) {   /* through the weight norm: the part of dwn across wn, over |V| */
        double dot = 0;
        for (int e = 0; e < E; e++) dot += dwn[(size_t)k * E + e] * b->wn[(size_t)k * E + e];
        for (int e = 0; e < E; e++) G[o[SSL_V] + (size_t)k * E + e] += (float)(nm * (dwn[(size_t)k * E + e] - dot * b->wn[(size_t)k * E + e]) / b->vn[k]);
    }
    for (int i = 0; i < n; i++) {
        double dot = 0;
        for (int e = 0; e < E; e++) dot += dz[(size_t)i * E + e] * b->z[(size_t)i * E + e];
        for (int e = 0; e < E; e++) dy[(size_t)i * E + e] = (dz[(size_t)i * E + e] - dot * b->z[(size_t)i * E + e]) / b->r[i];
    }
    lin_bwd(P + o[SSL_W3], b->h2, dy, n, H, E, nm, G + o[SSL_W3], G + o[SSL_B3], dh);
    for (size_t j = 0; j < (size_t)n * H; j++) dh[j] *= dgelu(b->a2[j]);
    lin_bwd(P + o[SSL_W2], b->h1, dh, n, H, H, nm, G + o[SSL_W2], G + o[SSL_B2], dh1);
    for (size_t j = 0; j < (size_t)n * H; j++) dh1[j] *= dgelu(b->a1[j]);
    lin_bwd(P + o[SSL_W1], b->x, dh1, n, ci, H, nm, G + o[SSL_W1], G + o[SSL_B1], dx);
    for (size_t j = 0; j < (size_t)n * ci; j++) dx[j] *= nm;
    free(dz); free(dwn); free(dy); free(dh); free(dh1);
}
/* the mean of tap [V][C] over the non-masked cells of box; returns their count (0: x = 0) */
static void boxck(const int n5[3], const int box[6], const char *who)
{
    for (int a = 0; a < 3; a++)
        if (box[a] < 0 || box[3 + a] < 1 || box[a] + box[3 + a] > n5[a]) { fprintf(stderr, "%s: box %d %d %d + %d %d %d outside the level-5 grid %d %d %d\n", who, box[0], box[1], box[2], box[3], box[4], box[5], n5[0], n5[1], n5[2]); exit(2); }
}
static int pool(const float *tap, const uint8_t *mk, const int n5[3], const int box[6], int C, double *x)
{
    int cnt = 0;
    memset(x, 0, (size_t)C * 8);
    for (int z = box[0]; z < box[0] + box[3]; z++)
        for (int y = box[1]; y < box[1] + box[4]; y++)
            for (int xx = box[2]; xx < box[2] + box[5]; xx++) {
                const size_t v = ((size_t)z * n5[1] + y) * n5[2] + xx;
                if (mk && mk[v]) continue;
                for (int c = 0; c < C; c++) x[c] += (double)tap[v * C + c];
                cnt++;
            }
    if (cnt) for (int c = 0; c < C; c++) x[c] /= cnt;
    return cnt;
}
/* g *= the balancer's scale of slot; n elements */
static void bal(ssl *s, int slot, float *g, size_t n)
{
    double ss = 0;
    for (size_t i = 0; i < n; i++) ss += (double)g[i] * g[i];
    const float f = ssl_balance(s, slot, ss, n);
    if (f != 1.f) for (size_t i = 0; i < n; i++) g[i] *= f;
}
static void sinkhorn(double *Eq, int N, int K, int iters)
{
    double *u = malloc((size_t)N * 8), *v = malloc((size_t)K * 8);
    for (int i = 0; i < N; i++) u[i] = 1;
    for (int k = 0; k < K; k++) v[k] = 1;
    for (int it = 0; it < (iters ? iters : 1); it++) {
        if (iters)
            for (int k = 0; k < K; k++) {
                double a = 0;
                for (int i = 0; i < N; i++) a += u[i] * Eq[(size_t)i * K + k];
                v[k] = a > 0 ? 1 / (K * a) : 0;
            }
        for (int i = 0; i < N; i++) {
            double a = 0;
            for (int k = 0; k < K; k++) a += Eq[(size_t)i * K + k] * v[k];
            u[i] = a > 0 ? 1 / (N * a) : 0;
        }
    }
    for (int i = 0; i < N; i++)
        for (int k = 0; k < K; k++) Eq[(size_t)i * K + k] *= N * u[i] * v[k];
    free(u); free(v);
}

/* the guard's student losses (ssl 9): the step's DINO and iBOT into the sums the next read averages (once per step; a head that did not run
   adds nothing) */
static void loss_fold(ssl *s)
{
    if (s->lfold) return;
    s->lfold = 1;
    if (s->loss[0] > 0) s->lsum[0] += s->loss[0], s->lnum[0]++;
    if (s->loss[2] > 0) s->lsum[1] += s->loss[2], s->lnum[1]++;
}
/* ---- the calls ---- */
void ssl_begin(ssl *s, uint64_t step, int npair, int nkoleo)
{
    s->step = step;
    for (int k = 0; k < SSL_NL; k++)   /* bal_step: the previous step's combined mean square per slot into its EMA */
        if (s->bnn[k] > 0) {
            const double ms = s->bss[k] / s->bnn[k];
            s->brms[k] = sqrt(ms);
            s->bv[k] = (double)B2 * s->bv[k] + (1.0 - (double)B2) * ms;
            s->bt[k]++;
            s->baf[k] += s->bsa[k], s->bafn[k] += s->bnn[k];
            s->bss[k] = s->bnn[k] = s->bsa[k] = 0;
        }
    {   /* a queue that comes on (or goes off) changes its head's loss: those slots' EMA starts afresh */
        const int dq = ssl_dq_on(s), gq = ssl_gq_on(s);
        if (s->bdq >= 0 && dq != s->bdq) bal_reset(s, SSL_DENSE), bal_reset(s, SSL_XDENSE);
        if (s->bgq >= 0 && gq != s->bgq) bal_reset(s, SSL_GLOBAL), bal_reset(s, SSL_XGLOBAL);
        s->bdq = dq, s->bgq = gq;
    }
    bal_guards(s);
    loss_fold(s);
    s->lfold = 0;
    const double f = s->c.tt_steps > 0 && step < (uint64_t)s->c.tt_steps ? (double)step / s->c.tt_steps : 1;
    s->tt = (double)s->c.tt0 + ((double)s->c.tt1 - (double)s->c.tt0) * f;
    s->npair = npair; s->nkoleo = nkoleo;
    s->slot_g = SSL_GLOBAL; s->slot_d = SSL_DENSE;
    s->nrow = 0; s->tdone = 0; s->npend = 0; s->ndpend = 0; s->cn = 0;
    memset(s->slot_ok, 0, s->c.max_slot);
    memset(s->gok, 0, s->c.max_slot);
    memset(s->csum, 0, (size_t)s->c.kg * 8);
    memset(s->loss, 0, sizeof s->loss);
    if (s->d) sslg_begin(s);
    else memset(s->g, 0, s->np * 4);
}
void ssl_teacher_global(ssl *s, const float *tap5, const uint8_t *mk5, const int n5[3], const int (*box)[6], int nb, int slot0)
{
    if (nb < 1 || slot0 < 0 || slot0 + nb > s->c.max_slot) { fprintf(stderr, "ssl_teacher_global: slots %d .. %d of %d\n", slot0, slot0 + nb - 1, s->c.max_slot); exit(2); }
    for (int i = 0; i < nb; i++) boxck(n5, box[i], "ssl_teacher_global");
    if (s->d) sslg_teacher_global(s, tap5, mk5, n5, box, nb, slot0);
    else {
        hb b = hb_new(s, 0, nb);
        for (int i = 0; i < nb; i++) s->gok[slot0 + i] = pool(tap5, mk5, n5, box[i], s->c.cg, b.x + (size_t)i * s->c.cg) > 0;
        head_fwd(s, 0, s->t, &b);
        memcpy(s->lt + (size_t)slot0 * s->c.kg, b.l, (size_t)nb * s->c.kg * 8);
        for (size_t i = 0; i < (size_t)nb * s->c.emb; i++) s->gpend[(size_t)slot0 * s->c.emb + i] = (float)b.z[i];
        hb_free(&b);
    }
    memset(s->slot_ok + slot0, 1, nb);
}
void ssl_teacher_dense(ssl *s, const float *tap3, const int32_t *cell, int n, int row0)
{
    if (n < 1 || row0 < 0 || row0 + n > s->c.max_row) { fprintf(stderr, "ssl_teacher_dense: rows %d .. %d of %d\n", row0, row0 + n - 1, s->c.max_row); exit(2); }
    if (s->d) sslg_teacher_dense(s, tap3, cell, n, row0);
    else
        for (int i = 0; i < n; i++)
            for (int c = 0; c < s->c.cd; c++) s->xt[(size_t)(row0 + i) * s->c.cd + c] = (double)tap3[(size_t)cell[i] * s->c.cd + c];
    if (row0 + n > s->nrow) s->nrow = row0 + n;
}
void ssl_teacher_end(ssl *s)
{
    ssl_gtargets(s);
    s->tdone = 1;
    if (!s->nrow) return;
    if (s->d) { sslg_teacher_end(s); return; }
    const int N = s->nrow, K = s->c.kd, E = s->c.emb, M = ssl_dq_on(s) ? s->c.dq : 0;
    hb b = hb_new(s, 1, N);
    memcpy(b.x, s->xt, (size_t)N * s->c.cd * 8);
    head_fwd(s, 1, s->t, &b);
    double *Eq = M ? malloc((size_t)(N + M) * K * 8) : s->q;
    for (int i = 0; i < N; i++) {
        int am = 0;
        for (int k = 0; k < K; k++) {
            if (b.l[(size_t)i * K + k] > b.l[(size_t)i * K + am]) am = k;
            Eq[(size_t)i * K + k] = exp((b.l[(size_t)i * K + k] - 1) / s->tt);
        }
        s->hd[am] += 1; s->nd++;
    }
    /* the queue's rows: earlier teacher embeddings against this step's teacher prototypes; their targets are not kept */
    for (int j = 0; j < M; j++)
        for (int k = 0; k < K; k++) {
            double a = 0;
            for (int e = 0; e < E; e++) a += (double)s->dqz[(size_t)j * E + e] * b.wn[(size_t)k * E + e];
            Eq[(size_t)(N + j) * K + k] = exp((a - 1) / s->tt);
        }
    sinkhorn(Eq, N + M, K, s->c.sk_iters);
    for (int i = 0; i < N; i++) {   /* the targets' usage (argmax) and per-row entropy, of the step's rows of Q */
        double S = 0, T = 0;
        for (int k = 0; k < K; k++) { const double q = Eq[(size_t)i * K + k]; S += q; if (q > 0) T += q * log(q); }
        if (S > 0) s->th_d += log(S) - T / S;
        int at = 0;
        for (int k = 1; k < K; k++) if (Eq[(size_t)i * K + k] > Eq[(size_t)i * K + at]) at = k;
        s->hdt[at] += 1;
    }
    if (M) { memcpy(s->q, Eq, (size_t)N * K * 8); free(Eq); }
    if (s->c.dq) { for (size_t i = 0; i < (size_t)N * E; i++) s->dpend[i] = (float)b.z[i]; s->ndpend = N; }
    hb_free(&b);
}
int ssl_targets(ssl *s, float *q)
{
    if (!s->tdone) return 0;
    if (s->d) return sslg_targets(s, q);
    for (size_t i = 0; i < (size_t)s->nrow * s->c.kd; i++) q[i] = (float)s->q[i];
    return s->nrow;
}
double ssl_student_global(ssl *s, const float *tap5, const uint8_t *mk5, const int n5[3], const ssl_tok *tok, int nt, float *gtap5)
{
    if (nt < 1 || nt > s->c.max_tok) { fprintf(stderr, "ssl_student_global: %d tokens (max_tok %d)\n", nt, s->c.max_tok); exit(2); }
    for (int i = 0; i < nt; i++) boxck(n5, tok[i].box, "ssl_student_global");
    if (s->slot_g == SSL_GLOBAL) s->armed[0] = 1;
    if (s->d) { s->host_new = 1; return sslg_student_global(s, tap5, mk5, n5, tok, nt, gtap5); }
    const int C = s->c.cg, K = s->c.kg, E = s->c.emb;
    const size_t V = (size_t)n5[0] * n5[1] * n5[2];
    hb b = hb_new(s, 0, nt);
    int *cnt = malloc(nt * sizeof *cnt);
    for (int i = 0; i < nt; i++) cnt[i] = pool(tap5, mk5, n5, tok[i].box, C, b.x + (size_t)i * C);
    head_fwd(s, 0, s->p, &b);
    double *dl = malloc((size_t)nt * K * 8), *dz = malloc((size_t)nt * E * 8), *dx = malloc((size_t)nt * C * 8), out[2];
    ssl_gloss(s, b.l, b.z, tok, cnt, nt, dl, dz, out);
    head_bwd(s, 0, s->p, &b, dl, dz, 1.0 / (s->npair > 0 ? s->npair : 1), s->g, dx);
    memset(gtap5, 0, V * C * 4);
    for (int i = 0; i < nt; i++) {
        const int *bx = tok[i].box;
        if (!cnt[i]) continue;
        for (int z = bx[0]; z < bx[0] + bx[3]; z++)
            for (int y = bx[1]; y < bx[1] + bx[4]; y++)
                for (int x = bx[2]; x < bx[2] + bx[5]; x++) {
                    const size_t v = ((size_t)z * n5[1] + y) * n5[2] + x;
                    if (mk5 && mk5[v]) continue;
                    for (int c = 0; c < C; c++) gtap5[v * C + c] += (float)(dx[(size_t)i * C + c] / cnt[i]);
                }
    }
    bal(s, s->slot_g, gtap5, V * C);
    free(dl); free(dz); free(dx); free(cnt);
    hb_free(&b);
    return out[0] + (double)s->c.w_koleo * out[1];
}
double ssl_student_dense(ssl *s, const float *tap3, size_t V3, const int32_t *cell, const int32_t *row, int n, float *gtap3)
{
    if (n < 1 || n > s->c.max_row) { fprintf(stderr, "ssl_student_dense: %d tokens (max_row %d)\n", n, s->c.max_row); exit(2); }
    if (!s->tdone || !s->nrow) { fprintf(stderr, "ssl_student_dense: the step has no dense teacher targets\n"); exit(2); }
    for (int i = 0; i < n; i++)
        if (row[i] < 0 || row[i] >= s->nrow || cell[i] < 0 || (size_t)cell[i] >= V3) { fprintf(stderr, "ssl_student_dense: token %d: cell %d of %zu, row %d of %d\n", i, cell[i], V3, row[i], s->nrow); exit(2); }
    if (s->slot_d == SSL_DENSE) s->armed[1] = 1;
    if (s->d) { s->host_new = 1; s->ntokd = n; return sslg_student_dense(s, tap3, V3, cell, row, n, gtap3); }
    const int C = s->c.cd, K = s->c.kd;
    const double its = 1.0 / s->c.ts;
    hb b = hb_new(s, 1, n);
    for (int i = 0; i < n; i++)
        for (int c = 0; c < C; c++) b.x[(size_t)i * C + c] = (double)tap3[(size_t)cell[i] * C + c];
    head_fwd(s, 1, s->p, &b);
    double *dl = malloc((size_t)n * K * 8), *dx = malloc((size_t)n * C * 8), loss = 0;
    for (int i = 0; i < n; i++) {
        const double *l = b.l + (size_t)i * K, *q = s->q + (size_t)row[i] * K;
        double mx = -DBL_MAX, Z = 0, sq = 0;
        int as = 0, aq = 0;
        for (int k = 0; k < K; k++) { mx = fmax(mx, l[k]); sq += q[k]; if (l[k] > l[as]) as = k; if (q[k] > q[aq]) aq = k; }
        for (int k = 0; k < K; k++) Z += exp((l[k] - mx) * its);
        const double lz = log(Z);
        s->tokd[i] = 0;
        for (int k = 0; k < K; k++) {
            const double lp = (l[k] - mx) * its - lz;
            s->tokd[i] -= q[k] * lp;
            dl[(size_t)i * K + k] = (sq * exp(lp) - q[k]) * its;
        }
        loss += s->tokd[i];
        if (s->slot_d == SSL_DENSE) s->agree_s += as == aq, s->agree_n++;
        else s->xagree_s += as == aq, s->xagree_n++;
    }
    s->ntokd = n;
    head_bwd(s, 1, s->p, &b, dl, nullptr, 1.0 / s->nrow, s->g, dx);
    memset(gtap3, 0, V3 * C * 4);
    for (int i = 0; i < n; i++)
        for (int c = 0; c < C; c++) gtap3[(size_t)cell[i] * C + c] += (float)dx[(size_t)i * C + c];
    bal(s, s->slot_d, gtap3, V3 * C);
    free(dl); free(dx);
    hb_free(&b);
    loss /= s->nrow;
    s->loss[s->slot_d == SSL_DENSE ? 2 : 5] += loss;
    return loss;
}
double ssl_mgm(ssl *s, const float *lg, const uint8_t *target, const uint8_t *mask, size_t V, float *g, float *scale)
{
    double loss;
    memset(s->msum, 0, sizeof s->msum);
    if (s->d) loss = sslg_mgm(s, lg, target, mask, V, g, scale);
    else {
        size_t nm = 0;
        double sum = 0, ss = 0;
        for (size_t v = 0; v < V; v++) nm += mask[v] && target[v];
        for (size_t v = 0; v < V; v++) {
            double z[SSL_BINS], mx = -DBL_MAX, Z = 0;
            for (int k = 0; k < SSL_BINS; k++) { z[k] = (double)lg[k * V + v]; mx = fmax(mx, z[k]); }
            if (!(mask[v] && target[v])) { for (int k = 0; k < SSL_BINS; k++) g[k * V + v] = 0; continue; }
            for (int k = 0; k < SSL_BINS; k++) Z += (z[k] = exp(z[k] - mx));
            const int b = target[v] >> 4;
            sum -= log(z[b] / Z);
            if (s->mid) { s->msum[2 * s->mid[v]] -= log(z[b] / Z); s->msum[2 * s->mid[v] + 1] += 1; }
            for (int k = 0; k < SSL_BINS; k++) {
                const double d = (z[k] / Z - (k == b)) / (double)nm;
                g[k * V + v] = (float)d;
                ss += d * d;
            }
        }
        const float f = ssl_balance(s, SSL_MGM, ss, SSL_BINS * V);
        if (scale) *scale = f;
        else if (f != 1.f) for (size_t i = 0; i < SSL_BINS * V; i++) g[i] *= f;
        loss = nm ? sum / (double)nm : 0;
    }
    s->loss[3] += loss;
    return loss;
}
void ssl_student_slots(ssl *s, int global, int dense)
{
    if (global < 0 || global >= SSL_NL || dense < 0 || dense >= SSL_NL) { fprintf(stderr, "ssl_student_slots: %d %d\n", global, dense); exit(2); }
    s->slot_g = global; s->slot_d = dense;
}
int ssl_tok_losses(ssl *s, int head, double *out)
{
    if (head == 0) { memcpy(out, s->tokg, (size_t)s->ntokg * 2 * 8); return s->ntokg; }
    if (head != 1) { fprintf(stderr, "ssl_tok_losses: head %d (0 global, 1 dense)\n", head); exit(2); }
    if (s->d) return sslg_tokd(s, out);
    memcpy(out, s->tokd, (size_t)s->ntokd * 8);
    return s->ntokd;
}
void ssl_mgm_ids(ssl *s, const uint8_t *id) { s->mid = id; }
void ssl_head_geom(ssl *s, struct sgeo *q, const float *tgt, const float *wt) { s->geo = q, s->geo_t = tgt, s->geo_w = wt; }
void ssl_mgm_id_sums(ssl *s, double *sum, double *cnt)
{
    if (s->d && s->mid) sslg_mids(s);
    for (int i = 0; i < SSL_MAXID; i++) { sum[i] = s->msum[2 * i]; cnt[i] = s->msum[2 * i + 1]; }
}
static double inf64(void) { const uint64_t b = 0x7ff0000000000000ull; double r; memcpy(&r, &b, 8); return r; }   /* by its bits: fast math */
double ssl_rows_ce(ssl *s, int slot, const float *lg, int nr, const uint8_t *set, const uint8_t *wt, size_t V, float *g, float *scale)
{
    if (nr < 1 || nr > 8 || slot < 3 || slot >= SSL_NL) { fprintf(stderr, "ssl_rows_ce: %d rows (1 .. 8), slot %d (3 .. %d)\n", nr, slot, SSL_NL - 1); exit(2); }
    if (s->d) return sslg_rows_ce(s, slot, lg, nr, set, wt, V, g, scale);
    const unsigned all = (1u << nr) - 1;
    double sw = 0, loss = 0, ss = 0;
    size_t none = 0;
    for (size_t v = 0; v < V; v++) sw += wt[v];
    const double nrm = 1 / fmax(sw, 1);
    for (size_t v = 0; v < V; v++) {
        double z[8], e[8], es[8], m = -DBL_MAX, ms = -DBL_MAX, Z = 0, ZS = 0, zn = 0;
        const unsigned S = set[v] & all;
        for (int k = 0; k < nr; k++) z[k] = (double)lg[k * V + v];
        for (int k = 0; k < nr; k++) g[k * V + v] = 0;
        if (!wt[v]) continue;
        if (!S) { none++; continue; }
        for (int k = 0; k < nr; k++) { m = fmax(m, z[k]); if (S >> k & 1) ms = fmax(ms, z[k]); }
        for (int k = 0; k < nr; k++) {
            Z += (e[k] = exp(z[k] - m));
            ZS += (es[k] = S >> k & 1 ? exp(z[k] - ms) : 0);
            if (!(S >> k & 1)) zn += e[k];
        }
        loss += wt[v] * ((m + log(Z)) - (ms + log(ZS)));
        const double ps = zn / Z / ZS;   /* dL/dz_k: p_k outside S, -p(k | S) P inside (ref.c's form, no cancellation); 0 when S is all */
        for (int k = 0; k < nr; k++) {
            const double d = wt[v] * (S == all ? 0 : S >> k & 1 ? -(es[k] * ps) : e[k] / Z) * nrm;
            g[k * V + v] = (float)d;
            ss += d * d;
        }
    }
    const float f = ssl_balance(s, slot, ss, (size_t)nr * V);
    if (scale) *scale = f;
    else if (f != 1.f) for (size_t i = 0; i < (size_t)nr * V; i++) g[i] *= f;
    if (none) { fprintf(stderr, "ssl_rows_ce: loss refused: %zu weighted voxels have a class set with none of the %d rows in it\n", none, nr); return inf64(); }
    return loss * nrm;
}
void ssl_gz_pack(ssl *s, const float *g, int K, const float *scale, size_t V, uint32_t seed, uint8_t *gz)
{
    if (K < 1 || K > 32) { fprintf(stderr, "ssl_gz_pack: %d rows (1 .. 32)\n", K); exit(2); }
    if (s->d) { sslg_gz_pack(s, g, K, scale, V, seed, gz); return; }
    float *x = calloc(V * 32, 4);
    for (int k = 0; k < K; k++)
        for (size_t v = 0; v < V; v++) x[v * 32 + k] = g[k * V + v] * scale[k];
    ref_mxenc(x, 32, V, seed, gz);
    free(x);
}
static_assert(REF_ROW_SURF - REF_ROW_GREY == SSL_BINS && REF_ROW_GREY - REF_ROW_INK == 3, "ref.h's row groups are ssl_head's");
void ssl_head_rows(ssl *s, float *lg, int K, const uint8_t *set, const uint8_t *wt, const uint8_t *target, const uint8_t *mask,
                   const uint8_t *skip, size_t V, uint32_t seed, uint8_t *gz, double loss[2])
{
    if (!ref_rows_ok(K) || (target && K <= REF_ROW_GREY)) {
        fprintf(stderr, "ssl_head_rows: %d head rows%s\n", K, ref_rows_ok(K) ? ": MGM needs the grey rows (K >= 19)" : ", not a prefix of whole row groups");
        exit(2);
    }
    float sc[REF_KMAX] = {0}, f;
    unsigned live = 0;
    loss[0] = loss[1] = 0;
    if (set) {
        loss[0] = ssl_rows_ce(s, SSL_INK, lg + (size_t)REF_ROW_INK * V, REF_ROW_GREY - REF_ROW_INK, set, wt, V, lg + (size_t)REF_ROW_INK * V, &f);
        for (int k = REF_ROW_INK; k < REF_ROW_GREY; k++) sc[k] = f, live |= 1u << k;
    }
    if (target) {
        loss[1] = ssl_mgm(s, lg + (size_t)REF_ROW_GREY * V, target, mask, V, lg + (size_t)REF_ROW_GREY * V, &f);
        for (int k = REF_ROW_GREY; k < REF_ROW_SURF; k++) sc[k] = f, live |= 1u << k;
    }
    if (K == REF_KMAX && s->geo && s->geo_t) {
        sgeo_loss(s->geo, s, lg + (size_t)REF_ROW_GEOM * V, s->geo_t, s->geo_w, mask, V, lg + (size_t)REF_ROW_GEOM * V, &f);
        for (int k = REF_ROW_GEOM; k < REF_KMAX; k++) sc[k] = f, live |= 1u << k;
    }
    if (s->d) sslg_rows_clear(lg, K, V, skip, live);
    else
        for (int k = 0; k < K; k++)
            for (size_t v = 0; v < V; v++) if (!(live >> k & 1) || (skip && skip[v])) lg[k * V + v] = 0;
    ssl_gz_pack(s, lg, K, sc, V, seed, gz);
}
void ssl_head_rows16(ssl *s, const uint16_t *lg, int K, const uint8_t *set, const uint8_t *wt, const uint8_t *target, const uint8_t *mask,
                     const uint8_t *skip, size_t V, uint32_t seed, uint8_t *gz, double loss[2])
{
    ssl_head_rows16w(s, lg, K, set, wt, target, mask, skip, V, seed, gz, loss, 1);
}
void ssl_head_rows16w(ssl *s, const uint16_t *lg, int K, const uint8_t *set, const uint8_t *wt, const uint8_t *target, const uint8_t *mask,
                      const uint8_t *skip, size_t V, uint32_t seed, uint8_t *gz, double loss[2], double wm)
{
    if (!s->d) { fprintf(stderr, "ssl_head_rows16: the fp16 logits are the device's; the CPU reference takes ssl_head_rows\n"); exit(2); }
    if (!ref_rows_ok(K) || (target && K <= REF_ROW_GREY)) {
        fprintf(stderr, "ssl_head_rows16: %d head rows%s\n", K, ref_rows_ok(K) ? ": MGM needs the grey rows (K >= 19)" : ", not a prefix of whole row groups");
        exit(2);
    }
    double acc[7];
    sslg_hrows_loss(s, lg, V, set, wt, target, mask, acc);
    float fi = 0, fm = 0, fg = 0;
    const float *gs = nullptr;
    loss[0] = loss[1] = 0;
    if (set) {
        fi = ssl_balance(s, SSL_INK, acc[2], (size_t)(REF_ROW_GREY - REF_ROW_INK) * V);
        if (acc[3] > 0) {
            fprintf(stderr, "ssl_head_rows16: ink loss refused: %.0f weighted voxels have a class set with none of the 3 rows in it\n", acc[3]);
            loss[0] = inf64();
        } else loss[0] = acc[1] / fmax(acc[0], 1.0);
    }
    if (target) {
        fm = ssl_balance(s, SSL_MGM, acc[6], (size_t)SSL_BINS * V) * (float)wm;
        loss[1] = acc[4] > 0 ? acc[5] / acc[4] : 0;
        s->loss[3] += loss[1];
    }
    if (K == REF_KMAX && s->geo && s->geo_t) {
        float *g = sslg_hrows_geo(s, lg, V);
        sgeo_loss(s->geo, s, g, s->geo_t, s->geo_w, mask, V, g, &fg);
        gs = g;
    }
    sslg_hrows_pack(s, lg, V, K, set, wt, target, mask, gs, skip, fi, fm, fg, seed, gz);
}
/* the guard: a head whose targets teach nothing (ssl_mon un_g / un_d at SSL_UN_READS, ssl_monitor's last read) is held. It arms
   with the head's first student call, so never in the MGM-only warm start. After SSL_UN_READS reads held in a row, the head gets
   one free read (the release probe: it steps and its teacher follows), then the next read decides again on the same rule: a head
   frozen where its own targets cannot recover (a run's first reads uniform-looking) is not held for ever. A held head: its
   optimiser step and its teacher EMA are skipped, so the student does not learn the marginal of uniform targets and the teacher
   does not follow it; the backbone (its gradients came back from the calls as usual) and the other head go on */
void ssl_rel(ssl *s, double r) { s->rel = fp_isfinite(r) && r > 0 ? r : 0; }
int ssl_hold(const ssl *s, int head) { return s->armed[head] && (head ? s->un_d : s->un_g) >= SSL_UN_READS && !s->probe[head]; }
int ssl_apply(ssl *s)
{
    const int hold[2] = {ssl_hold(s, 0), ssl_hold(s, 1)};
    if (s->d) {
        s->host_new = 1;
        if (!sslg_apply(s, hold)) return 0;
    } else {
        if (!fp_all_finite(s->g, s->np)) return 0;
        const float m = s->c.ema;
        for (int h = 0; h < 2; h++) {
            if (hold[h] || (s->c.rel && !(s->rel > 0))) continue;
            const size_t o = h ? ssl_hsize(&s->c, 0) : 0, n = ssl_hsize(&s->c, h);
            if (s->c.rel) {
                if (!s->pb) s->pb = malloc(s->np * 4);
                memcpy(s->pb + o, s->p + o, n * 4);
            }
            opt_step(s->o[h], s->p + o, s->g + o, s->ema + o);
            if (s->c.rel) {   /* each tensor's step to r x the RMS of its reference */
                size_t L[SSL_NT + 1];
                ssl_lay(&s->c, h, L);
                for (int k = 0; k < SSL_NT; k++) {
                    const int rk = ssl_relref(k);
                    double ssr = 0, ssd = 0;
                    for (size_t i = L[rk]; i < L[rk + 1]; i++) ssr += (double)s->pb[i] * s->pb[i];
                    for (size_t i = L[k]; i < L[k + 1]; i++) { const double d = (double)s->p[i] - s->pb[i]; ssd += d * d; }
                    const double f = ssl_relf(s->rel, ssr, L[rk + 1] - L[rk], ssd, L[k + 1] - L[k]);
                    for (size_t i = L[k]; i < L[k + 1]; i++) s->p[i] = (float)((double)s->pb[i] + f * ((double)s->p[i] - s->pb[i]));
                }
            }
            for (size_t i = o; i < o + n; i++) s->t[i] = m * s->t[i] + (1.f - m) * s->p[i];
        }
    }
    for (int h = 0; h < 2; h++) s->held[h] += hold[h];
    if (s->c.rel && !(s->rel > 0)) {
        s->norel++;
        if (!s->norel_said) {
            fprintf(stderr, "ssl_apply: step %llu: ssl_cfg.rel is on but no r was given (ssl_rel before ssl_apply): the heads and their "
                    "teacher did not step; ssl_mon.norel counts such steps (said once)\n", (unsigned long long)s->step);
            s->norel_said = 1;
        }
    }
    s->rel = 0;   /* r is per step */
    ssl_post(s);
    return 1;
}

void ssl_embed(ssl *s, int head, int teacher, const float *x, int n, float *z)
{
    if (s->d) { sslg_embed(s, head, teacher, x, n, z); return; }
    hb b = hb_new(s, head, n);
    for (size_t i = 0; i < (size_t)n * b.ci; i++) b.x[i] = (double)x[i];
    head_fwd(s, head, teacher ? s->t : s->p, &b);
    for (size_t i = 0; i < (size_t)n * s->c.emb; i++) z[i] = (float)b.z[i];
    hb_free(&b);
}

/* ---- monitors ---- */
static double entropy(double *h, int K, long n, double *var)
{
    double e = 0, e2 = 0;
    for (int k = 0; k < K; k++) if (h[k] > 0) { const double p = h[k] / (double)n, l = log(p); e -= p * l; e2 += p * l * l; }
    *var = fmax(e2 - e * e, 0);
    memset(h, 0, (size_t)K * 8);
    return e;
}
void ssl_monitor(ssl *s, ssl_mon *m)
{
    const int E = s->c.emb;
    memset(m, 0, sizeof *m);
    if (s->d) sslg_usage(s);
    if (s->qn > 1) {
        double sd = 0;
        for (int e = 0; e < E; e++) {
            double a = 0, v = 0;
            for (int q = 0; q < s->qn; q++) a += (double)s->queue[(size_t)q * E + e];
            a /= s->qn;
            for (int q = 0; q < s->qn; q++) { const double x = (double)s->queue[(size_t)q * E + e] - a; v += x * x; }
            sd += sqrt(v / s->qn);
        }
        m->emb_std = sd / E * sqrt((double)E);
        if (!fp_le(0.1, m->emb_std)) m->trip |= 1;   /* fp_le: a NaN trips too */
    }
    m->n_g = s->ng; m->n_d = s->nd;
    m->k_g = s->c.kg; m->k_d = s->c.kd;
    m->held_g = s->held[0]; m->held_d = s->held[1];
    m->norel = s->norel;
    s->norel = 0;
    s->held[0] = s->held[1] = 0;
    if (s->ng) {
        double vt;
        m->ent_g = entropy(s->hg, s->c.kg, s->ng, &m->ent_g_v);
        m->ent_g_t = entropy(s->hgt, s->c.kg, s->ng, &vt);
        m->ent_g_tv = vt;
        m->ent_g_max = log((double)(s->ng < s->c.kg ? s->ng : s->c.kg));
        if (s->ng >= 16 && !fp_le(0.5 * m->ent_g_max, m->ent_g_t)) m->trip |= 2;
    }
    if (s->nd) {
        double vt;
        m->ent_d = entropy(s->hd, s->c.kd, s->nd, &m->ent_d_v);
        m->ent_d_t = entropy(s->hdt, s->c.kd, s->nd, &vt);
        m->ent_d_tv = vt;
        m->ent_d_max = log((double)(s->nd < s->c.kd ? s->nd : s->c.kd));
        if (s->nd >= 16 && !fp_le(0.5 * m->ent_d_max, m->ent_d_t)) m->trip |= 4;
    }
    if (s->xagree_n) m->agree_x = s->xagree_s / (double)s->xagree_n;
    /* targets that teach nothing: near-uniform targets and a student loss that stays near log K, for SSL_UN_READS reads */
    {
        const double lg = log((double)s->c.kg), ld = log((double)s->c.kd);
        m->tent_g = s->ng ? s->th_g / (double)s->ng : 0;
        m->tent_d = s->nd ? s->th_d / (double)s->nd : 0;
        loss_fold(s);   /* the student's losses: their mean over the read's steps, as the targets' entropy (one step's loss is noisy) */
        const double lm_g = s->lnum[0] ? s->lsum[0] / s->lnum[0] : 0, lm_d = s->lnum[1] ? s->lsum[1] / s->lnum[1] : 0;
        s->lsum[0] = s->lsum[1] = 0, s->lnum[0] = s->lnum[1] = 0;
        const int ug = s->ng && m->tent_g > (1 - SSL_UN_T) * lg && lm_g > (1 - SSL_UN_L) * lg;
        const int ud = s->nd && m->tent_d > (1 - SSL_UN_T) * ld && lm_d > (1 - SSL_UN_L) * ld;
        s->un_g = ug && s->armed[0] ? s->un_g + 1 : 0;
        s->un_d = ud && s->armed[1] ? s->un_d + 1 : 0;
        for (int h = 0; h < 2; h++) {   /* the release probe: after SSL_UN_READS held reads, one free read */
            const int un = h ? s->un_d : s->un_g, was = (h ? m->held_d : m->held_g) > 0;   /* held in the interval just read */
            s->probe[h] = 0;
            s->hreads[h] = un >= SSL_UN_READS && was ? s->hreads[h] + 1 : 0;
            if (s->hreads[h] >= SSL_UN_READS) { s->probe[h] = 1; s->hreads[h] = 0; }
        }
        m->probe_g = s->probe[0]; m->probe_d = s->probe[1];
        m->un_g = s->un_g; m->un_d = s->un_d;
        if (s->un_g >= SSL_UN_READS) m->trip |= 16;
        if (s->un_d >= SSL_UN_READS) m->trip |= 32;
        s->th_g = s->th_d = 0;
    }
    if (s->agree_n) {
        m->agree = s->agree_s / (double)s->agree_n;
        if (!fp_le(m->agree, 0.95)) m->trip |= 8;
    }
    if (s->nn_n) m->koleo_nn = s->nn_s / (double)s->nn_n;
    m->koleo_clip = s->kclip; m->tok_empty = s->tok0; m->koleo_n = s->nn_n;
    s->kclip = s->tok0 = 0;
    memcpy(m->rms, s->brms, sizeof m->rms);
    for (int k = 0; k < SSL_NL; k++) m->rms_after[k] = s->bafn[k] > 0 ? sqrt(s->baf[k] / s->bafn[k]) : 0;   /* over the steps since the last read */
    memset(s->baf, 0, sizeof s->baf), memset(s->bafn, 0, sizeof s->bafn);
    memcpy(m->scale, s->bsc, sizeof m->scale);
    memcpy(m->loss, s->loss, sizeof m->loss);
    s->ng = s->nd = s->agree_n = s->nn_n = s->xagree_n = 0;
    s->agree_s = s->nn_s = s->xagree_s = 0;
}

/* ---- checkpoint: ssl_p, ssl_t [np]; ssl_opt (opt_state bytes); ssl_state: doubles [kg, emb, queue, qn, qpos, the centre (kg),
   bv (SSL_NL), bt (SSL_NL), dq, dqn, dqpos], then the KoLeo queue's floats, then the dense queue's ---- */
static void put(ckpt *c, const char *name, const void *d, size_t bytes)
{
    float *f = calloc((bytes + 3) / 4, 4);
    memcpy(f, d, bytes);
    ckpt_add(c, name, (int[]){(int)((bytes + 3) / 4)}, 1, f);
    free(f);
}
static const void *get(const ckpt *c, const char *name, size_t bytes)
{
    const ckpt_t *t = ckpt_get(c, name);
    if (!t || t->n != (bytes + 3) / 4) { fprintf(stderr, "ssl_load: checkpoint tensor %s missing or of another size (heads of another configuration)\n", name); exit(1); }
    return t->d;
}
enum { SSL_GUARD_N = 12 + SSL_NL };   /* ssl_guard: un_g, un_d, hreads[2], probe[2], lsum[2], lnum[2], bdq, bgq, bpk[SSL_NL] */
/* nl: the balancer slots stored (SSL_NL; 8 in checkpoints from before the slot list grew to 16) */
static size_t state_bytes(const ssl *s, int nl) { return (8 + (size_t)s->c.kg + 2 * (size_t)nl) * 8 + ((size_t)s->c.queue + (size_t)s->c.dq) * s->c.emb * 4; }
void ssl_save(ssl *s, ckpt *c)
{
    host(s);
    put(c, "ssl_p", s->p, s->np * 4);
    put(c, "ssl_t", s->t, s->np * 4);
    const size_t no = s->d ? sslg_state(s, nullptr) : opt_state(s->o[0], nullptr) + opt_state(s->o[1], nullptr), ns = state_bytes(s, SSL_NL);
    void *ob = malloc(no);
    if (s->d) sslg_state(s, ob);
    else opt_state(s->o[1], (char *)ob + opt_state(s->o[0], ob));
    put(c, "ssl_opt", ob, no);
    free(ob);
    const float bm = (float)s->c.bal_step;   /* the balancer's mode its EMA was built in (ssl_load resets it on a change) */
    put(c, "ssl_balmode", &bm, 4);
    double *st = malloc(ns), *w = st;
    *w++ = s->c.kg; *w++ = s->c.emb; *w++ = s->c.queue; *w++ = s->qn; *w++ = s->qpos;
    memcpy(w, s->cen, (size_t)s->c.kg * 8); w += s->c.kg;
    memcpy(w, s->bv, sizeof s->bv); w += SSL_NL;
    for (int i = 0; i < SSL_NL; i++) *w++ = (double)s->bt[i];
    *w++ = s->c.dq; *w++ = s->dqn; *w++ = s->dqpos;
    if (s->d && s->c.dq) sslg_dqdown(s);
    memcpy(w, s->queue, (size_t)s->c.queue * s->c.emb * 4);
    memcpy((float *)w + (size_t)s->c.queue * s->c.emb, s->dqz, (size_t)s->c.dq * s->c.emb * 4);
    put(c, "ssl_state", st, ns);
    if (s->c.gq) {   /* the global queue: [gq, gqn, gqpos] then the ring's floats */
        if (s->d) sslg_gqdown(s);
        const size_t gb = 3 * 8 + (size_t)s->c.gq * s->c.emb * 4;
        double *g = malloc(gb);
        g[0] = s->c.gq; g[1] = s->gqn; g[2] = s->gqpos;
        memcpy(g + 3, s->gqz, (size_t)s->c.gq * s->c.emb * 4);
        put(c, "ssl_gq", g, gb);
        free(g);
    }
    free(st);
    {   /* the guard's state (ssl 8): a resume mid-hold stays held, a release probe due stays due; the balancer's peaks */
        double gd[SSL_GUARD_N] = {s->un_g, s->un_d, s->hreads[0], s->hreads[1], s->probe[0], s->probe[1], s->lsum[0], s->lsum[1], (double)s->lnum[0],
                                  (double)s->lnum[1], s->bdq, s->bgq};
        memcpy(gd + 12, s->bpk, sizeof s->bpk);
        put(c, "ssl_guard", gd, sizeof gd);
    }
}
void ssl_load(ssl *s, const ckpt *c)
{
    memcpy(s->p, get(c, "ssl_p", s->np * 4), s->np * 4);
    memcpy(s->t, get(c, "ssl_t", s->np * 4), s->np * 4);
    const ckpt_t *st = ckpt_get(c, "ssl_state");
    const int nl = st && st->n == (state_bytes(s, 8) + 3) / 4 ? 8 : SSL_NL;   /* an older checkpoint: the first 8 slots */
    const size_t n0 = s->d ? 0 : opt_state(s->o[0], nullptr), no = s->d ? sslg_state(s, nullptr) : n0 + opt_state(s->o[1], nullptr),
                 ns = state_bytes(s, nl);
    const ckpt_t *ot = ckpt_get(c, "ssl_opt");
    if (ot && ot->n != (no + 3) / 4) {   /* a checkpoint from before the per-head optimisers: one state over both heads */
        fprintf(stderr, "ssl_load: the checkpoint's heads have one optimiser state over both heads (before the per-head guard): "
                "the heads' masters and teacher are loaded, their optimisers start afresh\n");
        if (s->d) { sslg_up(s); s->host_new = 0; }
    } else if (s->d) { sslg_up(s); sslg_restore(s, get(c, "ssl_opt", no), no); s->host_new = 0; }
    else {
        const char *b = get(c, "ssl_opt", no);
        opt_restore(s->o[0], b, n0);
        opt_restore(s->o[1], b + n0, no - n0);
        for (int h = 0; h < 2; h++) opt_lr(s->o[h], s->c.rel ? 1.0 : s->c.lr);   /* the step rule is this configuration's, not the checkpoint's */
    }
    const double *w = get(c, "ssl_state", ns);
    if (w[0] != s->c.kg || w[1] != s->c.emb || w[2] != s->c.queue) { fprintf(stderr, "ssl_load: the checkpoint's heads have another shape\n"); exit(1); }
    s->qn = (int)w[3]; s->qpos = (int)w[4]; w += 5;
    memcpy(s->cen, w, (size_t)s->c.kg * 8); w += s->c.kg;
    memset(s->bv, 0, sizeof s->bv);
    memset(s->bt, 0, sizeof s->bt);
    memcpy(s->bv, w, (size_t)nl * 8); w += nl;
    for (int i = 0; i < nl; i++) s->bt[i] = (long)*w++;
    {   /* an EMA built in the other mode (per call against per step, which differ by the step's element count) is not carried: it would
           scale wrongly for the hundreds of steps it takes to forget (fix2 at its resume from fix1: about 600). A checkpoint without the
           tag was built per call */
        const ckpt_t *bm = ckpt_get(c, "ssl_balmode");
        const int mode = bm && bm->n == 1 ? (int)bm->d[0] : 0;
        if (mode != s->c.bal_step) {
            memset(s->bv, 0, sizeof s->bv), memset(s->bt, 0, sizeof s->bt);
            fprintf(stderr, "ssl_load: the checkpoint's balancer was built %s, this run balances %s: its EMA starts afresh\n", mode ? "per step" : "per call",
                    s->c.bal_step ? "per step" : "per call");
        }
    }
    if (w[0] != s->c.dq) { fprintf(stderr, "ssl_load: the checkpoint's dense queue has another length\n"); exit(1); }
    s->dqn = (int)w[1]; s->dqpos = (int)w[2]; w += 3;
    memcpy(s->queue, w, (size_t)s->c.queue * s->c.emb * 4);
    memcpy(s->dqz, (const float *)w + (size_t)s->c.queue * s->c.emb, (size_t)s->c.dq * s->c.emb * 4);
    const ckpt_t *gt = ckpt_get(c, "ssl_gq");
    s->gqn = s->gqpos = 0;   /* none or another length: the queue fills afresh */
    if (gt && s->c.gq && gt->n == (3 * 8 + (size_t)s->c.gq * s->c.emb * 4 + 3) / 4 && ((const double *)gt->d)[0] == s->c.gq) {
        const double *g = (const double *)gt->d;
        s->gqn = (int)g[1]; s->gqpos = (int)g[2];
        memcpy(s->gqz, g + 3, (size_t)s->c.gq * s->c.emb * 4);
    }
    const ckpt_t *gt2 = ckpt_get(c, "ssl_guard");   /* none (an older checkpoint): the guard and the peaks start afresh */
    if (gt2 && gt2->n == (SSL_GUARD_N * 8 + 3) / 4) {
        const double *gd = (const double *)gt2->d;
        s->un_g = (int)gd[0], s->un_d = (int)gd[1], s->hreads[0] = (int)gd[2], s->hreads[1] = (int)gd[3], s->probe[0] = (int)gd[4], s->probe[1] = (int)gd[5];
        s->lsum[0] = gd[6], s->lsum[1] = gd[7], s->lnum[0] = (long)gd[8], s->lnum[1] = (long)gd[9];
        s->bdq = (int)gd[10], s->bgq = (int)gd[11];   /* the queues' state the run last saw: one coming on after the resume still restarts its slots */
        memcpy(s->bpk, gd + 12, sizeof s->bpk);
        s->armed[0] = s->un_g > 0, s->armed[1] = s->un_d > 0;   /* a head counting toward (or in) a hold had run its student calls */
    }
    if (s->d) sslg_up(s);
}

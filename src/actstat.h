#pragma once
/* Activation statistics of a stored MX4 tensor (pre-activation, C channels on V cells; docs/MONITOR.md "act"): over its live cells
   (a cell with any non-zero block; skipped cells, NETSPEC 5, are all-zero) taken every `stride`-th cell: the RMS, the share of
   positive values (ReLU active on read) and the effective rank of the channel covariance, (tr S)^2 / tr S^2 (the participation
   ratio: C for isotropic channels, 1 for one direction). What pretraining does to the backbone's scale and rank (ssl-a-2's actcmp of
   2026-12-04: the DINO-family runs grew the RMS 5-15x with the rank collapsing, and left d_0a's ReLUs ~95% off). */
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
enum { ACT_GRAM_MAX = 256 };   /* covariance only up to this many channels (the u_l convs' 8 C fold outputs: RMS and share only) */
/* doubles an accumulator of C channels needs: count, sum of squares, positives, then C sums and, for C <= ACT_GRAM_MAX, C x C cross sums */
size_t act_acc_n(int C);
/* device: add the tensor's statistics into dacc (act_acc_n(C) device doubles, zeroed by the caller); the stride is raised so that at
   most 2^23 values are sampled (a 32 MB scratch, allocated and freed per call) */
void act_mx(const uint8_t *q, int C, size_t V, size_t stride, double *dacc);
/* host: the same from fp32 values x[V][C] (a cell is live when any value is non-zero) */
void act_host(const float *x, int C, size_t V, size_t stride, double *acc);
/* host: rms, positive share and effective rank (NaN for C > ACT_GRAM_MAX or no live cell) from an accumulator */
void act_fin(const double *acc, int C, double *rms, double *pos, double *erank);
#ifdef __cplusplus
}
#endif

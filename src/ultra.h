#pragma once
#include <stdint.h>
#include <stddef.h>
#include "gpu.h"
#ifdef __cplusplus
#define ULTRA_C extern "C"
#else
#define ULTRA_C
#endif

#include "cfg.h"
#include "ckpt.h"
typedef struct net net;                          /* NETSPEC 7 */
net   *net_open(int gpu, uint64_t seed);         /* gpu < 0: CPU reference */
void   net_close(net *);
void   net_load(net *, const ckpt *);
/* what the net computes, stored in a checkpoint (tensor "net") and required by net_load: 2 = masked regions are skipped (NETSPEC 5) */
enum { NET_VERSION = 2 };
void   net_save(const net *, ckpt *);
/* forward + backward for one window; leaves the gradient in the net; returns the loss */
double net_grad(net *, const uint8_t *ct, const uint8_t *set, const uint8_t *weight, const int n[3], uint64_t step);
void   net_apply(net *);                         /* optimiser step + EMA on the stored gradient */
void   net_infer(net *, const uint8_t *ct, const int n[3], uint8_t *prob);   /* K planes, round(255 p_k), EMA weights */

/* Registries: entries are collected by the linker into sections, no central table.
   ULTRA_TEST(name) after "int test_name(void)" (0 = pass); ULTRA_CMD(name, fn, "help") with "int fn(int argc, char **argv)":
   argv[0] is the subcommand, the rest are "--key value" pairs the command parses itself and rejects when unknown.
   A test returns ULTRA_SKIP when what it needs is absent (no GPU, no input file); it prints why on one line first. */
#define ULTRA_SKIP 77
ULTRA_C int ultra_threads(void);   /* worker threads: affinity mask and cgroup CPU quota, not the host's CPU count (threads.c) */
typedef struct { const char *name; int (*fn)(void); } ultra_test;
typedef struct { const char *name; int (*fn)(int, char **); const char *help; } ultra_cmd;
#define ULTRA_TEST(n) \
    __attribute__((used, section("ultra_tests"))) static const ultra_test ultra_test_##n = {#n, test_##n}
#define ULTRA_CMD(n, f, h) \
    __attribute__((used, section("ultra_cmds"))) static const ultra_cmd ultra_cmd_##n = {#n, f, h}

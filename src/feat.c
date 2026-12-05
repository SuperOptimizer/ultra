/* `ultra feat` (docs/SSL.md 4d): the fp32 features of a net (bottleneck, d_3, d_0) for a box of a CT volume, on the CPU reference
   (--gpu -1) or the device (gnet_tap). The taps are the stored tensors of the inference forward (net_feat, net.c): pre-activation, fp4 values,
   zero in masked cells; the window gets the same zfill repair as every other window (NETSPEC 5). Output: one zarr v2 array per
   tensor (dtype <f4, shape D_l, H_l, W_l, C, a single uncompressed chunk, readable by any zarr reader) or raw .f32 files, and
   feat.json with the provenance. */
#include "feat.h"
#include "ref.h"
#include "zarr.h"
#include "norm.h"
#include "fill.h"
#include "fp.h"
#include "ssl_ln.h"
#include <ftw.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

const char *const feat_name[NET_FEATS] = {"bottleneck", "d3", "d0"};

net *feat_net(const char *ck, uint64_t seed, int gpu, int *opt)
{
    if (opt) *opt = 2;   /* net_open's */
    if (!ck) return net_open(gpu, seed);
    ckpt *k = ckpt_read(ck);
    if (!k) { fprintf(stderr, "feat: cannot read checkpoint %s\n", ck); return nullptr; }
    net *m = net_open(gpu, seed);
    const char *o = ckpt_key(k, "opt");
    if (o) net_opt(m, atoi(o));   /* the checkpoint's optimiser state has that kind's size */
    if (o && opt) *opt = atoi(o);
    net_load(m, k);
    ckpt_free(k);
    return m;
}

int feat_headnorm(const char *ck)
{
    if (!ck) return 0;
    ckpt *k = ckpt_read(ck);
    if (!k) return 0;
    const char *t = ckpt_cfg(k);
    int on = 0;
    for (const char *l = t; l && *l; l = strchr(l, '\n') ? strchr(l, '\n') + 1 : nullptr) {
        while (*l == ' ' || *l == '\t') l++;
        if (!strncmp(l, "ssl_headnorm", 12) && (l[12] == ' ' || l[12] == '\t')) on = atoi(l + 13) != 0;
    }
    ckpt_free(k);
    return on;
}
void feat_headnorm_apply(float *const f[NET_FEATS], const int n[3])
{
    for (int k = 0; k < 2; k++)
        if (f[k]) ssl_ln_host(f[k], f[k], feat_cells(k, n), net_feat_ch[k]);
}

int feat_write(const char *dir, int k, const int n[3], const float *f, int raw)
{
    const int l = net_feat_lev[k], C = net_feat_ch[k];
    const size_t V = feat_cells(k, n);
    char p[4096];
    if (raw) snprintf(p, sizeof p, "%s/%s.f32", dir, feat_name[k]);
    else {
        snprintf(p, sizeof p, "%s/%s", dir, feat_name[k]);
        mkdir(p, 0777);
        snprintf(p, sizeof p, "%s/%s/.zarray", dir, feat_name[k]);
        FILE *z = fopen(p, "w");
        if (!z) { perror(p); return -1; }
        fprintf(z, "{\"zarr_format\": 2, \"shape\": [%d, %d, %d, %d], \"chunks\": [%d, %d, %d, %d], \"dtype\": \"<f4\", \"compressor\": null, "
                   "\"fill_value\": 0.0, \"order\": \"C\", \"filters\": null, \"dimension_separator\": \".\"}\n",
                n[0] >> l, n[1] >> l, n[2] >> l, C, n[0] >> l, n[1] >> l, n[2] >> l, C);
        fclose(z);
        snprintf(p, sizeof p, "%s/%s/0.0.0.0", dir, feat_name[k]);
    }
    FILE *o = fopen(p, "wb");
    const int bad = !o || fwrite(f, 4, V * C, o) != V * C;
    if (o && fclose(o)) { perror(p); return -1; }
    if (bad) perror(p);
    return -bad;
}

static int cmd_feat(int argc, char **argv)
{
    const char *ctp = nullptr, *ck = nullptr, *out = nullptr, *boxs = nullptr;
    int gpu = -1, raw = 0;
    uint64_t seed = 1;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) goto usage;
        const char *k = argv[i], *v = argv[i + 1];
        if (!strcmp(k, "--ct")) ctp = v;
        else if (!strcmp(k, "--ckpt")) ck = v;
        else if (!strcmp(k, "--seed")) seed = strtoull(v, nullptr, 10);
        else if (!strcmp(k, "--gpu")) gpu = atoi(v);
        else if (!strcmp(k, "--out")) out = v;
        else if (!strcmp(k, "--box")) boxs = v;
        else if (!strcmp(k, "--raw")) raw = atoi(v);
        else goto usage;
    }
    long long b[6];
    if (!ctp || !out || !boxs || sscanf(boxs, "%lld,%lld,%lld,%lld,%lld,%lld", &b[0], &b[1], &b[2], &b[3], &b[4], &b[5]) != 6) goto usage;
    const int64_t lo[3] = {b[0], b[1], b[2]}, nn[3] = {b[3], b[4], b[5]};
    const int n[3] = {(int)b[3], (int)b[4], (int)b[5]};
    for (int a = 0; a < 3; a++)
        if (b[3 + a] < 32 || b[3 + a] % 32 || b[3 + a] > 1024) { fprintf(stderr, "feat: box sides must be multiples of 32, at most 1024\n"); return 2; }
    zarr *z = zarr_open(ctp, nullptr, 0);
    if (!z) return 1;
    const size_t V = (size_t)n[0] * n[1] * n[2];
    uint8_t *ct = malloc(V);
    float *q[NET_FEATS];
    if (norm_read(z, ctp, norm_level_of(ctp), lo, nn, ct)) { fprintf(stderr, "feat: cannot read the box from %s (or refused: reserved range)\n", ctp); return 1; }
    const int64_t filled = zfill(ct, n);
    size_t live = 0;
    for (size_t v = 0; v < V; v++) live += ct[v] != 0;
    net *m = feat_net(ck, seed, gpu, nullptr);
    if (!m) return 1;
    for (int k = 0; k < NET_FEATS; k++) q[k] = malloc(feat_bytes(k, n));
    net_feat(m, ct, n, q);
    if (feat_headnorm(ck)) feat_headnorm_apply(q, n);   /* what this net's heads read */
    mkdir(out, 0777);
    char p[4096];
    int bad = 0;
    if (!raw) {
        snprintf(p, sizeof p, "%s/.zgroup", out);
        FILE *g = fopen(p, "w");
        if (g) fputs("{\"zarr_format\": 2}\n", g), fclose(g);
        else bad = 1;
    }
    for (int k = 0; k < NET_FEATS; k++) bad |= feat_write(out, k, n, q[k], raw) != 0;
    snprintf(p, sizeof p, "%s/feat.json", out);
    FILE *j = fopen(p, "w");
    if (j) {
        fprintf(j, "{\"ct\": \"%s\", \"box_zyx\": [%lld, %lld, %lld], \"size_zyx\": [%d, %d, %d], \"checkpoint\": ", ctp, b[0], b[1], b[2], n[0], n[1], n[2]);
        if (ck) fprintf(j, "\"%s\"", ck);
        else fprintf(j, "null, \"random_init_seed\": %llu", (unsigned long long)seed);
        fprintf(j, ", \"path\": \"%s\", \"weights\": \"ema\", \"values\": \"stored pre-activation fp4 values as fp32, zero in masked cells\", "
                   "\"layout\": \"[z][y][x][channel], C order, little-endian float32\", \"tensors\": [", gpu < 0 ? "cpu reference" : "gpu");
        for (int k = 0; k < NET_FEATS; k++)
            fprintf(j, "%s{\"name\": \"%s\", \"conv\": %d, \"level\": %d, \"shape\": [%d, %d, %d, %d]}", k ? ", " : "", feat_name[k], net_feat_cv[k], net_feat_lev[k],
                    n[0] >> net_feat_lev[k], n[1] >> net_feat_lev[k], n[2] >> net_feat_lev[k], net_feat_ch[k]);
        fprintf(j, "]}\n");
        fclose(j);
    } else bad = 1;
    printf("feat: %s box %lld,%lld,%lld size %d,%d,%d: %zu of %zu voxels live, %lld dropouts filled; %s -> %s (%s)\n", ctp, b[0], b[1], b[2], n[0], n[1], n[2],
           live, V, (long long)filled, ck ? ck : "random init", out, raw ? "raw f32" : "zarr v2 f4");
    for (int k = 0; k < NET_FEATS; k++) free(q[k]);
    free(ct);
    net_close(m);
    zarr_close(z);
    return bad;
usage:
    fprintf(stderr, "usage: ultra feat --ct ARRAY --box z0,y0,x0,nz,ny,nx --out DIR [--ckpt CKPT | --seed S] [--gpu G] [--raw 1]\n");
    return 2;
}
ULTRA_CMD(feat, cmd_feat, "feat: --ct ARRAY --box z0,y0,x0,nz,ny,nx --out DIR [--ckpt CKPT | --seed S] [--gpu G] [--raw 1]: fp32 features (bottleneck, d3, d0) of a box");

/* ---- tests ---- */
static int rm_cb(const char *p, const struct stat *, int, struct FTW *) { return remove(p); }
static void window(const int n[3], uint8_t *ct)
{
    uint64_t s = 5;
    for (int z = 0; z < n[0]; z++)
        for (int y = 0; y < n[1]; y++)
            for (int x = 0; x < n[2]; x++) {
                s = s * 6364136223846793005ull + 1442695040888963407ull;
                const double d = z - n[0] * 0.5 - 0.3 * (y - n[1] * 0.5);
                const int c = (int)(50 + 140 / (1 + d * d / 20) + (double)(s >> 59));
                ct[((size_t)z * n[1] + y) * n[2] + x] = z < 8 && y < 8 && x < 16 ? 0 : (uint8_t)c;   /* a masked corner */
            }
}
/* the taps on the CPU reference: the reference's own stored tensors (decoded), zero in the mask, an all-zero crop gives zeros;
   the dump written and read back (zarr v2 f4 and raw) is those values */
static int test_feat(void)
{
    const int n[3] = {32, 64, 32};
    const size_t V = (size_t)n[0] * n[1] * n[2];
    uint8_t *ct = malloc(V), *prob = malloc(3 * V);
    float *q[NET_FEATS];
    window(n, ct);
    net *m = net_open(-1, 11);
    for (int k = 0; k < NET_FEATS; k++) q[k] = malloc(feat_bytes(k, n));
    net_feat(m, ct, n, q);
    ref *r = ref_open(REF_FP4, 11, 0);
    ref_infer(r, ct, n, prob);
    int bad = 0;
    for (int k = 0; k < NET_FEATS; k++)   /* the constants name the taps of ref_tap (net_gpu.h) */
        if (net_feat_cv[k] != ref_tap(r, net_feat_lev[k]) || net_feat_ch[k] != r->cv[ref_tap(r, net_feat_lev[k])].co) printf("  feat %s: conv %d / %d channels, ref_tap says %d / %d\n", feat_name[k],
            net_feat_cv[k], net_feat_ch[k], ref_tap(r, net_feat_lev[k]), r->cv[ref_tap(r, net_feat_lev[k])].co), bad = 1;
    char d[64], p[128];
    snprintf(d, sizeof d, "/tmp/ultra_test_feat.%d", (int)getpid());
    mkdir(d, 0777);
    for (int k = 0; k < NET_FEATS; k++) {
        const int C = net_feat_ch[k];
        const size_t Vl = feat_cells(k, n);
        const float *want = r->a[net_feat_cv[k]].f;
        const float *got = q[k];
        float *rd = malloc(Vl * C * 4);
        size_t nd = 0, nz = 0, nr = 0;
        for (size_t i = 0; i < Vl * C; i++) nd += memcmp(&got[i], &want[i], 4) != 0 && (got[i] != 0 || want[i] != 0), nz += got[i] != 0;
        float one[192];   /* the single-cell decode of the last voxel */
        feat_at(q[k], k, n, n[0] - 1, n[1] - 1, n[2] - 1, one);
        nd += memcmp(one, got + (Vl - 1) * C, (size_t)C * 4) != 0;
        for (int raw = 0; raw < 2; raw++) {
            bad |= feat_write(d, k, n, q[k], raw) != 0;
            snprintf(p, sizeof p, raw ? "%s/%s.f32" : "%s/%s/0.0.0.0", d, feat_name[k]);
            FILE *f = fopen(p, "rb");
            if (!f || fread(rd, 4, Vl * C, f) != Vl * C || memcmp(rd, got, Vl * C * 4)) nr++;
            if (f) fclose(f);
        }
        printf("  feat %s: %zu values, %zu nonzero, %zu differ from the reference's stored tensor, %zu dumps do not read back\n", feat_name[k], Vl * C, nz, nd, nr);
        bad |= nd || nr || !nz;
        free(rd);
    }
    float f0[32];   /* d_0 is zero in the masked corner */
    feat_at(q[2], 2, n, 1, 1, 1, f0);
    for (int c = 0; c < 32; c++) bad |= f0[c] != 0;
    memset(ct, 0, V);
    net_feat(m, ct, n, q);
    for (int k = 0; k < NET_FEATS; k++) for (size_t i = 0; i < feat_cells(k, n) * (size_t)net_feat_ch[k]; i++) bad |= q[k][i] != 0;
    nftw(d, rm_cb, 8, FTW_DEPTH | FTW_PHYS);
    for (int k = 0; k < NET_FEATS; k++) free(q[k]);
    free(ct); free(prob);
    ref_close(r);
    net_close(m);
    return bad;
}
ULTRA_TEST(feat);

/* the device taps against the CPU reference on one window (NETSPEC 3: closeness): a rare conv sum rounds to the neighbouring e2m1
   code on the device and the difference travels down the net, so the measure is the share of values that differ and the RMS of the
   difference over the RMS of the reference */
static int test_gfeat(void)
{
    GPU_TEST_DEV(dev);
    const int n[3] = {64, 64, 64};
    const size_t V = (size_t)n[0] * n[1] * n[2];
    uint8_t *ct = malloc(V);
    float *qc[NET_FEATS], *qg[NET_FEATS];
    window(n, ct);
    for (int k = 0; k < NET_FEATS; k++) qc[k] = malloc(feat_bytes(k, n)), qg[k] = malloc(feat_bytes(k, n));
    net *c = net_open(-1, 11);
    net_feat(c, ct, n, qc);
    net_close(c);
    net *g = net_open(dev, 11);
    net_feat(g, ct, n, qg);
    net_close(g);
    int bad = 0;
    for (int k = 0; k < NET_FEATS; k++) {
        const int C = net_feat_ch[k];
        const size_t Vl = feat_cells(k, n);
        const float *a = qg[k], *b = qc[k];
        size_t nd = 0;
        double e = 0, s = 0;
        for (size_t i = 0; i < Vl * C; i++) nd += a[i] != b[i], e += ((double)a[i] - b[i]) * ((double)a[i] - b[i]), s += (double)b[i] * b[i];
        const double rel = sqrt(e / (s > 0 ? s : 1));
        printf("  gfeat %s: %zu of %zu values differ from the CPU reference, RMS difference %.2e of the RMS value\n", feat_name[k], nd, Vl * C, rel);
        bad |= !fp_le(rel, 0.02) || !fp_lt(0, s);
    }
    for (int k = 0; k < NET_FEATS; k++) free(qc[k]), free(qg[k]);
    free(ct);
    return bad;
}
ULTRA_TEST(gfeat);

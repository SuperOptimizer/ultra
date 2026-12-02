#pragma once
#include <stdint.h>

/* One training window by where its voxels come from (docs/SSL.md 4b). train.c takes a list of these per step: the unlabelled two-view loader
   (ssl_data.c) fills the CT fields and leaves the target fields empty, the volume-pair target loader fills both. */
enum {
    WK_NONE,                                    /* unlabelled (self-distillation, masked grey model): no target */
    WK_INK, WK_SURFACE, WK_FIBRE, WK_LASAGNA,   /* target volume kinds (tgt_kinds of docs/SSL.md 5) */
    WK_SAMPLE,                                  /* a labelled sample group as data.c reads it today (ct names the group) */
    WK_N
};
typedef struct {
    char ct[384];        /* CT volume: zarr group, local path or URL; it names the scroll and the volume id, so data_guard / norm_z_limit know it */
    int level;           /* pyramid level of ct the box is in */
    int64_t box[6];      /* z0 z1 y0 y1 x0 x1 in voxels of that level, upper bounds exclusive (data_guard's order; level 0 = << level) */
    char tgt[384];       /* optional target volume; "" = none */
    int tgt_level;       /* its pyramid level; must equal level: a target lies on the CT array's grid (other scans are resampled offline by
                            ultra carry), so the box is the target's too. train.c refuses a descriptor that breaks this; the unlabelled loader sets it too */
    int kind;            /* WK_* */
} wdesc;

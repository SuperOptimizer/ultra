/* Training sample written by "ultra label" (docs/LABEL.md): a zarr v2 group with u8 arrays ct, ink, dep on one box of the CT level. */
#pragma once

enum {
    LABEL_NO = 0, LABEL_INK = 255, LABEL_UNK = 128,   /* ink: no ink, ink, not labelled */
    LABEL_DEP0 = 128,                                  /* dep = LABEL_DEP0 + 4 * depth below the CT-found face (voxels); 0 = none */
};

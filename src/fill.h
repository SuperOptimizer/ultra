#pragma once
#include <stdint.h>
/* NETSPEC 5: a 0 voxel inside the dense volume is a dropout, not mask. In place: every 0 voxel with no other 0 in the 7x7x7 cube
   around it (clipped to the window) becomes the rounded mean of its face neighbours inside the window. Larger zero regions stay 0
   (mask). Uses the window only. Returns the number of voxels filled. */
int64_t zfill(uint8_t *ct, const int n[3]);

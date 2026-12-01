#pragma once
#include <stdint.h>

/* A published fine-to-coarse transform directory (transform.json + field.json + field.f32): moving (fine) level-0 voxel (x, y, z)
   -> fixed (coarse) level-0 voxel, p = T m - D(p) by fixed-point iteration. */
typedef struct { double T[3][4], o[3], h; int n[3]; float *D; } xform;
int xform_open(xform *x, const char *dir);   /* 0 on success */
void xform_close(xform *x);
void xform_m2f(const xform *x, const double m[3], double p[3]);

/* One-page TIFF, deflate strips: bits 8 = u8, bits 32 = float. 0 on success. */
int tif_write(const char *path, const void *px, int w, int h, int bits);

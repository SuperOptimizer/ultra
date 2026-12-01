#pragma once
#include <stdint.h>

/* Non-interlaced PNG (gray, RGB, RGBA, gray+alpha; palette as indices; 1/2/4-bit gray scaled to 0..255; 16-bit gray reduced to 8).
   Returns malloc'd w*h*ch bytes, nullptr on error. */
uint8_t *png_read(const char *path, int *w, int *h, int *ch);
int png_write_gray(const char *path, const uint8_t *pix, int w, int h);   /* 0 on success */

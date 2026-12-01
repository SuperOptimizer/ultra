#pragma once
#include <stddef.h>

/* One file: "ULTRACK1", u32 header length, text header, u32 tensor count, tensors (u8 name length, name, u8 ndim, u32 dims,
   fp32 little-endian data), CRC32 (zlib) of everything before it. The header is "key value" lines (step, seed, mcc, sample ...)
   followed by a line "cfg" and the configuration text verbatim. */
typedef struct { char name[48]; int nd, dim[4]; size_t n; float *d; } ckpt_t;
typedef struct ckpt { char *header; int nt; ckpt_t *t; } ckpt;

ckpt *ckpt_new(void);
void ckpt_free(ckpt *);
void ckpt_add(ckpt *, const char *name, const int *dims, int nd, const float *src);   /* copies */
const ckpt_t *ckpt_get(const ckpt *, const char *name);
int ckpt_write(const ckpt *, const char *path);   /* temp file + rename; 0 / -1 */
ckpt *ckpt_read(const char *path);                /* nullptr if unreadable, malformed or the CRC fails */
const char *ckpt_key(const ckpt *, const char *key);   /* the line "key value": a pointer to the value (not terminated) or nullptr */
const char *ckpt_cfg(const ckpt *);                    /* the configuration text */
const char *ckpt_mcc(void);                            /* mcc revision this binary was built with */

#pragma once
/* The loader's views made on the device (cfg `ssl_views gpu`; docs/DATA.md 8, "Views on the device"). ssld_load (views_gpu) reads the voxels
   and plans every view but makes none; here each view is cut from the sample's raw region, given its look (the equalisation filter of
   ssl_data.c: normalised Gaussian, unsharp, gain and offset, unknown voxels left out of every kernel), shifted (Catmull-Rom per axis),
   turned by its symmetry, given its white noise and rounded once, and written straight into the caller's device arenas. ssl_data.c's
   view_make is the reference: ct, tch and ref agree with it within one grey level per voxel without noise, and the noise (a counter
   hash per voxel here, the row stream there) has the same distribution (`ultra test gviews`). Uses the current device. */
#include "ssl_data.h"
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct sviews sviews;
sviews *sviews_open(int dev);     /* on device dev (-1: the current one), which every later call sets again; nullptr without a device */
void sviews_close(sviews *);
/* its device work for views of side up to n cut from boxes of side up to box (+ SSLD_PAD context), and a step's cache for `places` places
   (a region and two globals each), made now (a trainer's budget is measured after): 0, or -1 without the memory */
int sviews_reserve(sviews *, int n, int box, int places);
/* a trainer's step begins: within it each sample's region is uploaded once and each global made once (tch, ref and fill), then placed into
   every arena that asks for it (the teacher's, the student's, the MGM target); sviews_end closes it. Outside a step only the last loaded
   sample's regions are kept. Every cache is keyed by the sample's load (ssld_sample.gen), so a sample re-planned or reloaded at the same
   address is never taken for the earlier one */
void sviews_step(sviews *);
void sviews_end(sviews *);
/* view j of sample s into device arenas of sides an at crop origin o (z, y, x): ct (the student's input: masked tokens set to the view's
   median grey, CT 0 stays 0), tch (globals: unmasked), ref (globals: no look, shift or noise); any may be nullptr. The sample's raw regions
   are uploaded once and kept until another sample comes. 0, or -1 (a message on stderr) */
int sviews_put(sviews *, const ssld_sample *s, int j, uint8_t *d_ct, uint8_t *d_tch, uint8_t *d_ref, const int an[3], const int o[3]);
/* the same into host buffers of n^3 (tests); all three nullptr: every output the view has, made on the device and not downloaded (benches) */
int sviews_host(sviews *, const ssld_sample *s, int j, uint8_t *ct, uint8_t *tch, uint8_t *ref);
void sviews_sync(void);          /* wait for the device (benches) */
#ifdef __cplusplus
}
#endif

#include "ultra.h"
#include "json.h"
#include "png.h"
#include "tiff.h"
#include <math.h>
#include "fp.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

#define SEG "/vesuvius/ufsm/ufsm2/fragir/src/PHerc0343P-8.64um-116keV/"
#define FRAG "/vesuvius/nas/fragments/Frag1/PHercParis2Fr47.volpkg/working/54keV_exposed_surface/"

/* the desk's data: a test whose input is absent (a pod) SKIPs with the path */
static int absent(const char *p) { if (!access(p, R_OK)) return 0; printf("  skip: %s absent\n", p); return 1; }
static uint64_t sum8(const uint8_t *p, size_t n) { uint64_t s = 0; while (n--) s += *p++; return s; }

int test_png(void)
{
    const char *p = "/tmp/ultra_test.png";
    enum { W = 300, H = 211 };
    static uint8_t px[W * H];
    for (int i = 0; i < W * H; i++) px[i] = (uint8_t)(i % W * 3 + i / W * 5 + (i * 2654435761u >> 28));
    int w, h, ch;
    CHECK(!png_write_gray(p, px, W, H));
    uint8_t *r = png_read(p, &w, &h, &ch);
    CHECK(r && w == W && h == H && ch == 1 && !memcmp(r, px, sizeof px));
    free(r);
    remove(p);
    /* independent decode (PIL, palette indices): sums of the pixel values */
    if (absent(FRAG "inklabels.png") || absent(FRAG "mask.png")) return ULTRA_SKIP;   /* (the round trip above passed) */
    r = png_read(FRAG "inklabels.png", &w, &h, &ch);
    CHECK(r && w == 6330 && h == 8181 && ch == 1 && sum8(r, (size_t)w * h) == 5339364);
    free(r);
    r = png_read(FRAG "mask.png", &w, &h, &ch);
    CHECK(r && w == 6330 && h == 8181 && ch == 1 && sum8(r, (size_t)w * h) == 29142840);
    free(r);
    return 0;
}
ULTRA_TEST(png);

int test_tiff(void)
{
    const char *names[] = {SEG "tifxyz_raw/x.tif", SEG "tifxyz_raw/y.tif", SEG "tifxyz_raw/z.tif"};
    const double hi[] = {3422.5847, 2802.7278, 3755.3985}, sx = 537267302.8725586;
    for (int k = 0; k < 3; k++) if (absent(names[k])) return ULTRA_SKIP;
    for (int k = 0; k < 3; k++) {
        tiff *t = tiff_open_file(names[k]);
        tiff_page pi;
        CHECK(t && !tiff_page_info(t, 0, &pi) && pi.w == 401 && pi.h == 671 && pi.bits == 32 && pi.spp == 1 && pi.fmt == 3);
        float *v = malloc((size_t)pi.w * pi.h * 4);
        CHECK(!tiff_read_page(t, 0, v));
        double s = 0, mx = -1e30, mn = 1e30;
        for (int i = 0; i < pi.w * pi.h; i++) { s += v[i]; mx = fmax(mx, v[i]); mn = fmin(mn, v[i]); }
        CHECK(mn == -1.0 && fabs(mx - hi[k]) < 1e-3);
        if (!k) CHECK(fabs(s - sx) < 1e-6 * sx);
        free(v);
        tiff_close(t);
    }
    tiff *t = tiff_open_lazy(SEG "inklabels_raw.tif");
    tiff_page pi;
    CHECK(t && !tiff_page_info(t, 0, &pi) && pi.w == 8001 && pi.h == 13401 && pi.bits == 8 && pi.spp == 1);
    uint8_t *v = malloc((size_t)pi.w * pi.h);
    CHECK(!tiff_read_page(t, 0, v));
    CHECK(sum8(v, (size_t)pi.w * pi.h) == 795937875);
    free(v);
    tiff_close(t);
    return 0;
}
ULTRA_TEST(tiff);

int test_json(void)
{
    if (absent(SEG "tifxyz_raw/meta.json")) return ULTRA_SKIP;
    FILE *f = fopen(SEG "tifxyz_raw/meta.json", "rb");
    CHECK(f);
    char buf[4096];
    size_t n = fread(buf, 1, sizeof buf, f);
    fclose(f);
    json *j = json_parse(buf, n);
    CHECK(j);
    CHECK(!strcmp(json_str(json_get(j, "format"), ""), "tifxyz"));
    CHECK(json_num(json_get(j, "voxel_size_um"), 0) == 8.64);
    CHECK(fabs(json_num(json_path(j, "scale.1"), 0) - 0.05) < 1e-6);
    CHECK(fabs(json_num(json_path(j, "bbox.0.2"), 0) - 698.2672409868524) < 1e-9);
    json_free(j);
    return 0;
}
ULTRA_TEST(json);

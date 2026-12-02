#pragma once
/* A ufsm registration record (volcomp <scroll>/transforms/<moving id>_to_<fixed id>): transform.json, the affine T (moving level-0 x y z -> fixed
   level-0 x y z); field.json + field.f32, a displacement D on the fixed grid (optional). Fixed point p maps to the moving point m = T^-1 (p + D(p)).
   Coordinates are level-0 voxels, x y z; voxel i of level l covers level-0 [i 2^l, (i + 1) 2^l) - 0.5, so its centre is (i + 0.5) 2^l - 0.5. */
typedef struct { double T[3][4], Ti[3][4], org[3], sp; int n[3]; float *D; } xreg;   /* n: nz, ny, nx */
int xreg_load(xreg *r, const char *dir);                          /* 0 on success; free(r->D) when done */
void xreg_map(const xreg *r, const double p[3], double m[3]);     /* fixed L0 (x, y, z) -> moving L0 (x, y, z) */
void xreg_inv(const xreg *r, const double m[3], double p[3]);     /* moving L0 (x, y, z) -> fixed L0 (x, y, z), by fixed-point iteration */

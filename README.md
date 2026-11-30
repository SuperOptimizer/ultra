# ultra

Read a rolled scroll from its CT scan in one streaming pass. One C file (`ultra.c`, ~680 lines), no dependencies, no
networks, no meshes, no labels. A from-scratch restatement of the Vesuvius Challenge problem and of
[ufsm](https://github.com/SuperOptimizer/ufsm); nothing is carried over from either.

```sh
make && make test                                   # cc with OpenMP; the test unrolls a synthetic scroll of each hand
./ultra synth s.raw 512 128                         # a synthetic scroll with text written on it (truth in s.raw.gt)
./ultra read s.raw 512 512 128 out --gt s.raw.gt    # -> out.tif (preview), out.in.tif, out.out.tif, out.n.tif, out.qc.tif
```

![inner face (text and its fibres) above, outer face (the other fibre layer) below](docs/synth.png)

The unrolled synthetic scroll: the sheet half facing the axis (top) carries the ink, the other half (bottom) does not.

**Status, plainly.** On the idealised scroll it is right: 99.9 % of sheet voxels land on the correct wrap, for both hands,
under heavy noise, and the text is readable. On a real scan (Scroll 5 at 15.8 µm) it does **not** read yet; the reason is
measured and isolated to one stage (see [Real scans](#real-scans)).

## The idealisation

A scroll is **one sheet wound around an axis**. A CT scan is its density. To read it you need one thing: for every piece
of papyrus, where on the flat sheet it belongs. Everything the usual pipeline does separately (segment, trace, count
windings, mesh, flatten, render) is that one map.

The map is one scalar field. Put the axis along z, let θ be the angle around it, and let

- **W(x)** = the number of sheets between the axis and x. The sheet is where W steps; wrap k is the k-th step.
- **S(x) = W(x) + dir · θ(x) / 2π**, with dir = ±1 the hand of the spiral.

W has a cut (one more sheet lies under you each time you go round), S does not: S is single-valued and continuous
everywhere, and on the sheet it equals the unrolled angle in turns. So a sheet voxel at angle θ on wrap k belongs at
canvas position (S, z) = (k + dir · θ / 2π, z), and unrolling is the change of coordinates x → (S(x), z). For the ideal
spiral r = p · (turns), S is simply r / p.

S is found by **counting**. Walking from voxel to voxel, each time the path passes the centre of a sheet going outward
the count goes up by one, inward down by one. That is ∇W, measured exactly, as integers, with no filter gain or scale
in it. Since ∇S = ∇W + dir · ∇θ / 2π, S is the least-squares potential of the counts plus a known term. One sparse solve.

The hand needs no model either: a spiral is a stack of rings with one dislocation, so the counts summed around any loop
that encloses the axis give −dir.

## The pass

Per z window (default 64 slices plus a halo), each voxel visited once:

1. **Band-pass** the density at the sheet thickness (difference of two Gaussians): `b`, positive on a sheet.
2. **Cells** (8³ voxels): structure tensor of `b` → the sheet normal and its coherence; papyrus fraction.
3. **Axis**: the line that the normals point at (linear least squares; continuous from window to window).
4. **Sheet wave** ψ = b + i·q, with q = −(n/ω₀)·∇b the quadrature of b along the outward normal. Its phase is 0 on the
   sheet centre, −π/2 on the face towards the axis, +π/2 on the face away from it.
5. **Count**: along every lattice step, phase crossing 0 upward = +1 sheet, downward = −1. Summed per cell, with the
   position weights that make the difference of two neighbouring cell means exact.
6. **Hand** from the circulation of the counts (first window).
7. **Solve** for S on the cells (conjugate gradients). A cell is trusted unless it holds papyrus that the wave does not
   explain. The cells shared with the previous window are held at its values, so the scroll is read like a tape with
   memory O(window).
8. **Gauge**: one constant aligns S with the phase (first window).
9. **Canvas**: the mean radius as a function of S gives arclength columns; the row is z.
10. **Splat**: every voxel between the two faces of a sheet adds its density to its canvas pixel, k = round(S − dir·θ/2π
    − φ/2π), into the inner-face or outer-face image by the sign of its phase.

Outputs: `OUT.in.tif` / `OUT.out.tif` (float32 mean density of the sheet half facing the axis / facing away: ink on the
written side shows as excess density there), `OUT.n.tif` (sheet voxels per pixel: thickness), `OUT.tif` (8-bit
preview), `OUT.qc.tif` (one cross-section with every sheet voxel painted by its wrap index).

Three numbers printed per run say whether to believe the result without any ground truth:

| number | meaning | ideal |
|---|---|---|
| misfit | mean distance of the counts from being the gradient of any field, turns per cell edge | 0 |
| phase lock | coherence between S and the sheet phase | 1 |
| index changes along a sheet | share of neighbouring sheet voxels given different wraps | 0 |

## Measured

4 CPU cores, no GPU. `ultra synth`: a spiral of pitch 14 and sheet thickness 5 voxels, deformed (±8 % two-lobed, ±4 %
three-lobed and z-dependent, ±19 % pitch variation, tilted axis), two crossed fibre layers, ink on the inner face, noise.

| volume | noise sd | windows | right wrap | index changes | misfit | phase lock |
|---|---|---|---|---|---|---|
| 512² × 128, hand +1 | 12 | 2 | 0.9986 | 0.00005 | 0.001 | 0.94 |
| 512² × 128, hand −1 | 30 | 2 | 0.9986 | 0.00005 | 0.001 | 0.93 |
| 512² × 128, hand −1 | 30 | 4 | 0.9985 | 0.00006 | 0.001 | 0.93 |
| 768² × 96, hand +1 | 20 | 2 | 0.9980 | 0.00000 | 0.001 | 0.94 |

Speed: 12-20 Mvox/s on these 4 cores, the solve 1-3 % of it. Nothing has been tuned and there is no GPU path yet; the
per-voxel work is two separable blurs, a gradient and a handful of multiplies, so both have a long way to go.

### Real scans

Scroll 5 (PHerc172), the public 7.91 µm scan, level 1 (15.8 µm), a 1024² × 128 box of well-separated wraps:

```sh
tools/zarr2raw.py https://dl.ash2txt.org/full-scrolls/Scroll5/PHerc172.volpkg/volumes_zarr_standardized/53keV_7.91um_Scroll5.zarr \
    1 5120 128 704 1024 2432 1024 c1.raw
./ultra read c1.raw 1024 1024 128 out --sheet 12 --halo 32 --axis -357,892
```

| | synthetic | Scroll 5 box |
|---|---|---|
| misfit | 0.001 | 0.069 |
| phase lock | 0.94 | 0.04 |
| index changes along a sheet | 0.00005 | 0.019 |

It fails, and the misfit says where: the counts themselves are inconsistent, about 7 % of a sheet per 8-voxel step,
which random-walks to a whole wrap within ~100 cells. Wrap labels follow a sheet for some tens of voxels and then
switch. Cell size (2-8), band-pass scale (5-16) and a robust (L1) solve do not change this. Stages 5-10 are not the
problem: they are exact on exact counts. The problem is stage 1-4, the definition of "a sheet": a real sheet at this
resolution is not one clean ridge. It has two bright skins and a darker core, it delaminates, touches its neighbours
and tears, so the centre surfaces that the band-pass finds have holes and edges, and every edge is a miscount.

So the open problem is exactly one function: ψ(x), a phase that is 0 on the centre of every sheet with no holes. The
band-pass is the simplest possible ψ and is enough only for clean sheets. Everything downstream takes any ψ unchanged.

## What the happy case assumes

- Each ray from the axis meets each wrap once (no folds back over the radial direction). S stays well defined in a
  fold, but the canvas position does not.
- Sheets are separated by gaps the scan resolves, and each is one ridge at the band-pass scale.
- The axis runs roughly along z and is close to a line within a window.
- The canvas is (unrolled angle, z) with arclength columns from the mean radius: near-isometric for a near-circular
  scroll, not a general flattening.
- The whole cross-section fits in memory for one window, and the canvas fits a classic TIFF (4 GB).

## Not done

- A sheet phase ψ that holds on real scans (above). This is the whole remaining distance to reading.
- Reading zarr volumes directly and in stream order (`tools/zarr2raw.py` copies a box to a raw file first).
- GPU, multigrid for the solve, tiles in x-y, BigTIFF.
- An ink readout beyond "mean density of the written face".

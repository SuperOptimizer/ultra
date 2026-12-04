#!/bin/sh
# cfg sample lines for the mesh ink segment samples in a directory (docs/DATA.md 10): one `sample PATH train|test` per sample group.
# Test only: every test side (validation canvas, or the Paris4 held-out slab), every PHerc0841 group (leave-one-scroll-out scroll) and
# every PHerc0500P2 group (its validation canvas covers its whole supervision). Groups without .zattrs (a failed build) are left out.
# usage: scripts/segs_cfg.sh SAMPLEDIR > ink-segments.cfg
D=${1:?usage: segs_cfg.sh SAMPLEDIR}
echo "# mesh ink segment samples in $D (scripts/segs_cfg.sh)"
echo "# the loader takes every test group's labels plus test_margin_um (default 2500) out of the training groups on its scan (docs/DATA.md 10):"
echo "# ultra holdout --cfg THIS_FILE prints the overlap table and what each margin takes"
ls "$D" | grep '\.zarr$' | while read -r g; do
    [ -e "$D/$g/.zattrs" ] || continue
    case "$g" in
        PHerc0841-*|PHerc0500P2-*|*-test.zarr) echo "sample $D/$g test" ;;
        *) echo "sample $D/$g train" ;;
    esac
done

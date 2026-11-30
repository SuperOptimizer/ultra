#!/bin/sh
# A synthetic scroll of each hand, with noise: at least 99 % of the sheet voxels must land on the right wrap.
set -e
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
for dir in 1 -1; do
    ./ultra synth "$T/s.raw" 384 64 --dir $dir --noise 20 --seed 7 2>/dev/null
    out=$(./ultra read "$T/s.raw" 384 384 64 "$T/o" --win 32 --gt "$T/s.raw.gt" 2>"$T/log")
    share=$(echo "$out" | sed -n 's/^right sheet: \([0-9.]*\).*/\1/p')
    grep -q "dir $(printf '%+d' $dir) " "$T/log" || { echo "FAIL: hand $dir not recovered"; cat "$T/log"; exit 1; }
    awk -v s="$share" 'BEGIN { exit !(s >= 0.99) }' || { echo "FAIL: hand $dir right-sheet share $share < 0.99"; cat "$T/log"; exit 1; }
    echo "ok: hand $dir, right sheet $share"
done

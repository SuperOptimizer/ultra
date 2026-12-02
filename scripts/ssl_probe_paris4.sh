#!/usr/bin/env bash
# scripts/ssl_probe_paris4.sh NAME OUTDIR [net arguments of ultra probe]: the PHercParis4 ink protocol of docs/SSL.md 4d for one net.
#   NAME      a label for the outputs (e.g. raw, init1, mgm-40000)
#   net args  --raw 1 | --seed S --gpu G | --ckpt CKPT --gpu G   (and anything else ultra probe takes, e.g. --finetune 200 --nfit 8)
# Targets: the team's 3-D ink prediction (fullsup) on the 78 keV scan's level-2 grid (9.6 um). Fit boxes outside level-0 z
# 28082..56314 (level 2: 7021..14078), test boxes inside. Three runs:
#   region    fit, then test on boxes inside the part the 137 keV crop scan covers (also inside the 1.129 um scan): the transfer set;
#             writes the probe and the box list
#   heldout   the same probe on boxes anywhere in the held-out z range
#   x137, x1129 (when their targets exist: TG137, TG1129, the fullsup target carried through the registration record onto each
#             scan's own level grid): the same probe, no refit, on the boxes about the same centres (ultra xmap). The drop from
#             `region` to these is the transfer drop.
# Only material voxels are scored (--tvoid 59, the 78 keV scan's T_void; TV137, TV1129 for the crop scans, from ultra norm: default all
# live voxels). Environment: ULTRA (binary), CT78, TG78, CT137, TG137, CT1129,
# TG1129, REG (the transforms directory), NFIT, NTEST, OCCL override the defaults below.
set -euo pipefail
NAME=$1; OUT=$2; shift 2
ULTRA=${ULTRA:-build/ultra}
V=/vesuvius/nas/volcomp/PHercParis4
CT78=${CT78:-/vesuvius/ufsm/v2/ct/PHercParis4/20260411134726-2.400um-0.2m-78keV-masked.zarr/2}
TG78=${TG78:-$HOME/nas/ultra-preds/PHercParis4/20260411134726-ink3d-v3-78k-fullsup-q1.zarr/2}
CT137=${CT137:-$V/volumes/20260323153942-2.400um-0.2m-137keV-masked.zarr/2}
CT1129=${CT1129:-$V/volumes/20260608103018-1.129um-0.2m-78keV-masked.zarr/3}
TG137=${TG137:-}; TG1129=${TG1129:-}
REG=${REG:-$V/transforms}
NFIT=${NFIT:-192}; NTEST=${NTEST:-128}; OCCL=${OCCL:-16}
ZT=7021,14078
# the 137 keV scan's cover in level-2 voxels of the 78 keV scan (corpus notes: level 0 z 42124..48751, y 9668..18100, x 9272..17705),
# drawn in by 64 voxels so that the boxes carried to the crop scan stay inside it (it is turned 0.73 degrees)
REGION=10595,12123,2481,4461,2382,4362
mkdir -p "$OUT"
# the target store is written shard by shard (fill value 0 = "no ink"): a CT shard without its target shard would score as
# confident papyrus. Refuse to run until every CT shard of the level has its target shard (zarr v3 sharded, "/" keys).
complete() {
    local missing
    missing=$(LC_ALL=C comm -23 <(cd "$1/c" && find . -type f | LC_ALL=C sort) <(cd "$2/c" && find . -type f ! -name "*.tmp*" | LC_ALL=C sort) | wc -l)
    if [ "$missing" -ne 0 ]; then echo "$2: $missing shards of $1 have no target shard yet (store still being written?)" >&2; return 1; fi
}
complete "$CT78" "$TG78"
[ -z "$TG137" ] || complete "$CT137" "$TG137"
COMMON=(--tvoid 59 --win 256 --margin 32 --per-box 4096)
"$ULTRA" probe --ct "$CT78" --target "$TG78" "$@" "${COMMON[@]}" --test-z $ZT --region $REGION --nfit "$NFIT" --ntest "$NTEST" --holes 64,128 --occl "$OCCL" \
    --save "$OUT/$NAME.probe" --write-boxes "$OUT/$NAME.boxes78.txt" --out "$OUT/$NAME.region.tsv" | tee "$OUT/$NAME.region.log"
# the runs below reuse the probe on the same net: a fine-tuned net exists only in the run above (keep it with --save-ckpt and
# give it to another call as --ckpt), so they are skipped then
NET=()
while [ $# -gt 0 ]; do
    case $1 in --finetune) echo "fine-tune run: region only"; exit 0 ;; --nfit) shift 2 ;; *) NET+=("$1" "$2"); shift 2 ;; esac
done
"$ULTRA" probe --ct "$CT78" --target "$TG78" "${NET[@]}" "${COMMON[@]}" --test-z $ZT --ntest "$NTEST" --load "$OUT/$NAME.probe" --out "$OUT/$NAME.heldout.tsv" | tee "$OUT/$NAME.heldout.log"
if [ -n "$TG137" ]; then
    "$ULTRA" xmap --reg "$REG/20260323153942_to_20260411134726" --in "$OUT/$NAME.boxes78.txt" --out "$OUT/$NAME.boxes137.txt" --fixed-level 2 --moving-level 2
    "$ULTRA" probe --ct "$CT137" --target "$TG137" "${NET[@]}" "${COMMON[@]}" --tvoid "${TV137:-1}" --boxes "$OUT/$NAME.boxes137.txt" --load "$OUT/$NAME.probe" --out "$OUT/$NAME.x137.tsv" | tee "$OUT/$NAME.x137.log"
fi
if [ -n "$TG1129" ]; then
    "$ULTRA" xmap --reg "$REG/20260608103018_to_20260411134726" --in "$OUT/$NAME.boxes78.txt" --out "$OUT/$NAME.boxes1129.txt" --fixed-level 2 --moving-level 3
    "$ULTRA" probe --ct "$CT1129" --target "$TG1129" "${NET[@]}" "${COMMON[@]}" --tvoid "${TV1129:-1}" --boxes "$OUT/$NAME.boxes1129.txt" --load "$OUT/$NAME.probe" --out "$OUT/$NAME.x1129.tsv" | tee "$OUT/$NAME.x1129.log"
fi

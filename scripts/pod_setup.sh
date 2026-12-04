#!/usr/bin/env bash
# scripts/pod_setup.sh [options]: on the desk, one command from nothing to a tested ultra on a rented Blackwell pod.
#   1. creates a RunPod pod from the microc hostfs image (ghcr.io/superoptimizer/ufsm-hostfs:TAG: every program static and
#      built by mcc; ssh from PUBLIC_KEY), or reuses one (--pod ID)
#   2. waits for its public ssh port and a working login
#   3. starts a deadline on the pod itself: after --deadline minutes the pod removes itself (runpodctl with the pod-scoped
#      RUNPOD_API_KEY RunPod gives every pod), whatever happens to the desk or to ssh
#   4. uploads the desk's current mcc install (--mcc, default the directory ~/.local/mcc points at: the latest microc, no pin)
#      and this source tree (tar over ssh; the image is used only for the OS and its tools: its /usr/mcc can be stale, and
#      on 2026-12-03 its 1cb0253 failed dls_resample and crashed resample_cmd where the desk's 94fd934 passed), builds there
#      with make MCC=/root/<install>/mcc, -j the pod's cgroup CPUs
#   5. ultra threads, gpuinfo, ultra test (every test, PASS / FAIL / SKIP), ultra gbench --gpu 0, each detached on the pod
#      under a timeout and polled with short ssh calls (a dropped connection neither stops a run nor holds the pod); logs to
#      the desk
#   6. terminates the pod (pods are disposable), unless --keep
# Options:
#   --gpu TYPE        RunPod gpuTypeId (default "NVIDIA RTX PRO 4500 Blackwell"); also "NVIDIA RTX PRO 4000 Blackwell",
#                     "NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 1g.24gb" (a quarter of the training card)
#   --cloud C         SECURE (default) or COMMUNITY
#   --image IMG       default ghcr.io/superoptimizer/ufsm-hostfs:current
#   --name NAME       pod name (default u-pod-<time>; nothing that names the project or the user)
#   --volume GB       a /workspace volume of GB (default 0: none; /workspace is a network FS on some hosts, build on /root)
#   --disk GB         the container disk (default 20; the pod's local disk: data a run reads, e.g. a corpus subset, belongs here)
#   --pod ID          use this running pod instead of creating one (it is then never terminated)
#   --keep            leave the pod running at the end (stop / remove it yourself: runpodctl remove pod ID); the deadline
#                     still removes it
#   --deadline MIN    the pod removes itself MIN minutes after login (default 150: build + the whole suite + gbench take
#                     about 70 on a PRO 4500); 0: no deadline (only with --keep)
#   --mcc DIR         the mcc install to upload (default: readlink -f ~/.local/mcc)
#   --no-test / --no-bench   skip ultra test / gbench
#   --max-price P     $/h ceiling (default 1.00): refuse to deploy above it
#   --dc ID           a RunPod datacenter (dataCenterId, e.g. EU-RO-1); default: any
#   --cuda LIST       allowed driver CUDA versions (default 13.1,13.2: mcc's fp4 kernels are PTX 9.1, which needs 13.1)
# Secrets: the RunPod API key is read from ~/runpod2 into a variable and given to curl on its standard input, never on a
# command line, in a file of ours or in a log. The pod gets only the public key ~/.ssh/id_ed25519.pub.
# Output: the log directory ~/pods/<name>/ (create.json, ssh, build.log, test.log, gbench.log, summary.txt).
set -uo pipefail
GPU="NVIDIA RTX PRO 4500 Blackwell"; CLOUD=SECURE; IMAGE=ghcr.io/superoptimizer/ufsm-hostfs:current; NAME=u-pod-$(date +%m%d-%H%M)
CUDA=13.1,13.2; DC=; VOL=0; POD=; KEEP=0; TEST=1; BENCH=1; MAXP=1.00; KEYF=$HOME/runpod2; PUB=$HOME/.ssh/id_ed25519.pub; PRIV=$HOME/.ssh/id_ed25519
DEADLINE=150; MCCD=$(readlink -f "$HOME/.local/mcc"); DISK=20
while [ $# -gt 0 ]; do
  case $1 in
    --gpu) GPU=$2; shift;; --cloud) CLOUD=$2; shift;; --image) IMAGE=$2; shift;; --name) NAME=$2; shift;;
    --volume) VOL=$2; shift;; --pod) POD=$2; shift;; --keep) KEEP=1;; --no-test) TEST=0;; --no-bench) BENCH=0;;
    --max-price) MAXP=$2; shift;; --cuda) CUDA=$2; shift;; --dc) DC=$2; shift;;
    --deadline) DEADLINE=$2; shift;; --mcc) MCCD=$(readlink -f "$2"); shift;; --disk) DISK=$2; shift;;
    *) sed -n '2,/^set -uo/p' "$0" | sed '$d'; exit 2;;
  esac; shift
done
SRC=$(cd "$(dirname "$0")/.." && pwd)
MREV=$(cat "$MCCD/VERSION" 2> /dev/null); MB=$(basename "$MCCD")
[ -x "$MCCD/mcc" ] && [ -n "$MREV" ] || { echo "pod_setup: no mcc install at $MCCD (mcc and VERSION): see docs/POD.md, Desk compiler"; exit 2; }
case $DEADLINE in ''|*[!0-9]*) echo "pod_setup: --deadline takes whole minutes"; exit 2;; esac
[ "$DEADLINE" = 0 ] && [ $KEEP = 0 ] && { echo "pod_setup: --deadline 0 needs --keep"; exit 2; }
L=$HOME/pods/$NAME; mkdir -p "$L" || exit 1
say() { echo "$(date -u '+%F %TZ') pod_setup: $*" | tee -a "$L/summary.txt"; }
die() { say "FAILED: $*"; finish 1; }
gql() {   # gql QUERY-JSON: one GraphQL request; the key goes to curl on stdin (-K -), never on a command line
  local k; k=$(tr -d ' \n' < "$KEYF") || return 1
  printf 'header = "Authorization: Bearer %s"\n' "$k" | curl -s --max-time 120 -K - -H 'Content-Type: application/json' -d "$1" https://api.runpod.io/graphql
}
q() { jq -nc --arg q "$1" '{query: $q}'; }
CREATED=0; T0=$(date +%s); CPH=0
finish() {
  local rc=$1
  if [ $CREATED = 1 ] && [ $KEEP = 0 ]; then
    gql "$(q "mutation { podTerminate(input: {podId: \"$POD\"}) }")" > "$L/terminate.json"
    say "pod $POD terminated; $(( $(date +%s) - T0 )) s at \$$CPH/h = \$$(awk -v c=$CPH -v s=$(( $(date +%s) - T0 )) 'BEGIN { printf "%.3f", c * s / 3600 }')"
  elif [ -n "$POD" ]; then say "pod $POD left running: ssh -p $PORT -i $PRIV root@$HOST; remove with: runpodctl remove pod $POD"; fi
  exit $rc
}
trap 'die "interrupted"' INT TERM HUP

# --- 1. the pod ---
if [ -z "$POD" ]; then
  pk=$(cat "$PUB") || die "no $PUB"
  vol=; [ "$VOL" != 0 ] && vol="volumeInGb: $VOL, volumeMountPath: \"/workspace\","
  cv=$(echo "$CUDA" | sed 's/[^,][^,]*/"&"/g'); dc=; [ -n "$DC" ] && dc="dataCenterId: \"$DC\","
  j=$(gql "$(q "mutation { podFindAndDeployOnDemand(input: {name: \"$NAME\", imageName: \"$IMAGE\", cloudType: $CLOUD, gpuTypeId: \"$GPU\",
      gpuCount: 1, containerDiskInGb: $DISK, $vol $dc allowedCudaVersions: [$cv], ports: \"22/tcp\", supportPublicIp: true, startSsh: false, dockerArgs: \"\",
      env: [{key: \"PUBLIC_KEY\", value: \"$pk\"}]}) { id costPerHr machine { gpuDisplayName } } }")")
  echo "$j" > "$L/create.json"
  POD=$(jq -r '.data.podFindAndDeployOnDemand.id // empty' <<< "$j")
  [ -n "$POD" ] || die "no pod: $(jq -c '.errors // .' <<< "$j" | cut -c1-300)"
  CREATED=1; CPH=$(jq -r '.data.podFindAndDeployOnDemand.costPerHr' <<< "$j")
  say "pod $POD ($NAME): $GPU, $CLOUD, \$$CPH/h, image $IMAGE"
  awk -v c=$CPH -v m=$MAXP 'BEGIN { exit !(c > m) }' && die "\$$CPH/h is above --max-price $MAXP"
fi
# --- 2. ssh ---
HOST=; PORT=
for i in $(seq 1 60); do
  j=$(gql "$(q "query { pod(input: {podId: \"$POD\"}) { desiredStatus costPerHr runtime { uptimeInSeconds ports { ip isIpPublic privatePort publicPort type } } } }")")
  HOST=$(jq -r '.data.pod.runtime.ports[]? | select(.privatePort == 22 and .isIpPublic) | .ip' <<< "$j" | head -1)
  PORT=$(jq -r '.data.pod.runtime.ports[]? | select(.privatePort == 22 and .isIpPublic) | .publicPort' <<< "$j" | head -1)
  [ $CREATED = 0 ] && CPH=$(jq -r '.data.pod.costPerHr // 0' <<< "$j")
  [ -n "$HOST" ] && [ -n "$PORT" ] && break; sleep 10
done
[ -n "$HOST" ] && [ -n "$PORT" ] || die "no public ssh port after 10 min"
S=(ssh -p "$PORT" -i "$PRIV" -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR
   -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4 "root@$HOST")
printf 'ssh -p %s -i %s -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null root@%s "$@"\n' "$PORT" "$PRIV" "$HOST" > "$L/ssh"; chmod +x "$L/ssh"
for i in $(seq 1 30); do "${S[@]}" true 2> /dev/null && break; sleep 10; done
"${S[@]}" 'cat /usr/VERSION; gpuinfo; ultra_cpus=$(awk "{ if (\$1 == \"max\") print 0; else print int((\$1 + \$2 - 1) / \$2) }" /sys/fs/cgroup/cpu.max 2> /dev/null); echo "cgroup cpus $ultra_cpus"; df -h /root | tail -1; grep -m1 "model name" /proc/cpuinfo' > "$L/pod.txt" 2>&1 ||
  die "ssh login failed (ssh root@$HOST -p $PORT)"
REV=$(head -1 "$L/pod.txt"); NJ=$(awk '/^cgroup cpus/ { print $3 }' "$L/pod.txt"); [ "${NJ:-0}" -gt 0 ] || NJ=8
CPU=$(sed -n 's/^model name[[:space:]]*: //p' "$L/pod.txt")
say "ssh root@$HOST -p $PORT: image microc $REV (OS only), $(grep -m1 '^gpu 0' "$L/pod.txt" | cut -c1-120), $NJ CPUs of $CPU"
# host classes (docs/POD.md): on EPYC 7352 (Zen 2) hosts, 2026-12-01, vector float code ran ~150x slower than on the desk and a
# CPU-bound single-threaded loop was killed from outside the container; GPU-only checks there
case $CPU in *"EPYC 7352"*|*"EPYC 7"[0-9][0-9]2*)
    say "WARNING: $CPU (Zen 2): CPU-side work is ~100x slow and may be killed on this host class; use it for GPU-only checks" ;;
esac
# --- 3. the pod's own deadline: it removes itself (runpodctl, RunPod's pod-scoped key in the pod's environment; nothing of
# ours), so a lost desk or ssh never leaves it running ---
if [ "$DEADLINE" -gt 0 ] && [ $CREATED = 1 ]; then
  "${S[@]}" "setsid nohup sh -c 'sleep $(( DEADLINE * 60 )); echo deadline \$(date -u); runpodctl remove pod \"\$RUNPOD_POD_ID\"' > /root/deadline.log 2>&1 < /dev/null &" ||
    die "could not start the pod's deadline"
  say "pod removes itself at $(date -u -d "+$DEADLINE min" '+%F %TZ') (--deadline $DEADLINE)"
fi
# rjob NAME TIMEOUT CMD: CMD detached on the pod under timeout, polled every 30 s by short ssh calls; its output to $L/NAME.log,
# its exit code to RC. A dropped connection neither stops the run nor holds the pod: 10 min without ssh, or no result by
# TIMEOUT + 5 min, ends this script (and so the pod)
rjob() {
  local n=$1 to=$2 c=$3 t r fails=0
  t=$(date +%s)
  "${S[@]}" "rm -f /root/$n.rc; setsid nohup sh -c 'cd /root && timeout $to $c > /root/$n.log 2>&1; echo \$? > /root/$n.rc' > /dev/null 2>&1 < /dev/null &" ||
    die "could not start $n"
  while :; do
    sleep 30
    if r=$(timeout 60 "${S[@]}" "cat /root/$n.rc 2> /dev/null || echo run"); then
      fails=0; [ "$r" != run ] && break
    else
      fails=$(( fails + 1 )); [ $fails -ge 20 ] && die "$n: no ssh for 10 min"
    fi
    [ $(( $(date +%s) - t )) -gt $(( to + 300 )) ] && die "$n: no result $(( to + 300 )) s after the start"
  done
  RC=$r
  timeout 300 "${S[@]}" "cat /root/$n.log" > "$L/$n.log" 2>&1
}
# --- 4. compiler + source + build: the desk's current mcc install, not the image's /usr/mcc (no pin: the latest microc) ---
t=$(date +%s)
tar -C "$(dirname "$MCCD")" -czf - "$MB" | "${S[@]}" "rm -rf /root/$MB && tar -xzf - -C /root" || die "mcc upload"
tar -C "$SRC" --exclude='build*' -czf - Makefile src third_party NETSPEC.md docs | "${S[@]}" 'rm -rf /root/ultra.new && mkdir -p /root/ultra.new && tar -xzf - -C /root/ultra.new && rm -rf /root/ultra && mv /root/ultra.new /root/ultra' ||
  die "upload"
say "mcc $MREV ($MCCD) and source uploaded ($(( $(date +%s) - t )) s)"
t=$(date +%s)
rjob build 1800 "make -C /root/ultra -j$NJ MCC=/root/$MB/mcc B=/root/build"
[ "$RC" = 0 ] || { tail -20 "$L/build.log"; die "build rc $RC (log $L/build.log)"; }
say "built in $(( $(date +%s) - t )) s with mcc $MREV, -j$NJ"
# --- 5. tests, benchmark ---
"${S[@]}" '/root/build/ultra threads' | tee -a "$L/summary.txt"
if [ $TEST = 1 ]; then
  t=$(date +%s)
  rjob test 3600 "/root/build/ultra test --gpu 0"
  say "ultra test rc $RC in $(( $(date +%s) - t )) s: $(tail -1 "$L/test.log")"
  grep -E '^(FAIL|SKIP) ' "$L/test.log" | tr '\n' ' ' | sed 's/^/  /' | tee -a "$L/summary.txt"; echo | tee -a "$L/summary.txt"
fi
if [ $BENCH = 1 ]; then
  rjob gbench 1800 "/root/build/ultra gbench --gpu 0"
  say "gbench rc $RC: $(grep -E '^training step|^inference' "$L/gbench.log" | tr '\n' ';' | cut -c1-400)"
fi
say "logs: $L"
finish 0

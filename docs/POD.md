# Rented pods (RunPod) on the microc hostfs image

ultra runs only on Blackwell (sm_120a fp4 MMA). Pods run **microc's hostfs image**: a root file system in which every
program is static and built by mcc from source (mbox's shell and tools, make + mcc, GNU bash, git, curl, Dropbear ssh, our
own vi / less), with mcc's own C library: no glibc, no distribution, no CUDA toolkit (mcc writes PTX; the driver RunPod
injects JIT-compiles it). The image carries the toolchain only; ultra's source is uploaded to each pod and built there.

| what | where |
|---|---|
| image | `ghcr.io/superoptimizer/ufsm-hostfs:current` (public; moves); fixed tags `v4` (microc 04e87b6), `v5` (35c75a5); `v1`, `v2` are ufsm's older images, never overwritten |
| built by | microc `mkhostfs.sh` (`make hostfs SSH=1` with the sources of libc/ext/fetch.sh under build/ext), then `podman build` of build/hostfs |
| RunPod template | `mcc-hostfs` (id `odulhaltp0`): the `current` image, 22/tcp, 20 GB container disk |
| one command | `scripts/pod_setup.sh` (below): create a pod, ssh, upload, build, test, gbench, terminate |
| mcc in the image | `/usr/mcc`, revision in `/usr/VERSION`; mcudahw headers / runtime in `/usr/cuda`. Not used to build ultra: it is only as new as the image (2026-12-03: its 1cb0253 failed `dls_resample` and crashed `resample_cmd`); pod_setup uploads the desk's install |

## One command

```
scripts/pod_setup.sh                                  # RTX PRO 4500, secure cloud, image :current; terminates the pod at the end
scripts/pod_setup.sh --deadline 60 --no-bench         # the pod removes itself 60 min after login whatever happens (default 150)
scripts/pod_setup.sh --gpu "NVIDIA RTX PRO 4000 Blackwell" --keep --volume 10
scripts/pod_setup.sh --pod POD_ID --no-bench          # an existing pod: upload, build, test again
```
What it does (logs in `~/pods/<name>/`: create.json, pod.txt, build.log, test.log, gbench.log, summary.txt, and `ssh`, a
script that logs in to that pod):
1. `podFindAndDeployOnDemand` (GraphQL) with `imageName`, `PUBLIC_KEY` = `~/.ssh/id_ed25519.pub`, `ports: "22/tcp"`,
   `supportPublicIp: true`, `allowedCudaVersions: ["13.1", "13.2"]` (mcc's fp4 kernels are PTX 9.1: a driver with CUDA >= 13.1);
   refuses a price above `--max-price` (default $1.00/h). The API key is read from `~/runpod2` and handed to curl on its
   standard input, never on a command line.
2. waits for the public ssh port (`runtime.ports`, privatePort 22) and a login; records `gpuinfo`, the cgroup CPU count, disk.
3. starts the pod's own deadline: a detached `sleep; runpodctl remove pod $RUNPOD_POD_ID` on the pod (RunPod puts a pod-scoped
   `RUNPOD_API_KEY` and `runpodctl` in every pod; nothing of ours goes there), `--deadline` minutes after login (default 150;
   0 only with `--keep`). A lost desk or ssh connection can no longer leave a pod running.
4. uploads the desk's current mcc install (`--mcc DIR`, default the directory `~/.local/mcc` points at: the latest microc, no
   pin; see Desk compiler below) to `/root/<install>`, and `tar czf - Makefile src third_party NETSPEC.md docs` into
   `/root/ultra` (the container disk: `/workspace` is a network FS on most hosts), then
   `make -j<cgroup CPUs> MCC=/root/<install>/mcc B=/root/build`. The image is used only for the OS and its tools.
5. `ultra threads`, `ultra test --gpu 0 --require-gpu 1` (every test; exits 4 if a GPU test had no card), `ultra gbench --gpu 0`. The build, the tests
   and gbench run detached on the pod under a timeout and are polled with short ssh calls: a dropped connection does not stop
   them, and 10 min without ssh ends the script (and the pod).
6. `podTerminate` (pods are disposable), unless `--keep` or `--pod`.

Options: `--gpu`, `--cloud SECURE|COMMUNITY`, `--image`, `--name` (default `u-pod-MMDD-HHMM`; nothing naming the project or
the user), `--volume GB` (a `/workspace` volume), `--pod ID`, `--keep`, `--no-test`, `--no-bench`, `--max-price`, `--cuda`.

## Updating (image and desk compiler stay at microc origin/main)

No compiler pin: ultra builds with the latest microc, and what breaks is fixed in microc. There is no glibc anywhere. ultra and
its libraries are built on microc's own C library, and NVIDIA's driver libraries load through microc's glibc imitation layer
(`libc/linux/src/glibctab.c`, `dl.c`). That layer is tested by microc's `tests/hostfs/gpu.sh`: dlcheck (every import
resolved), cuinit, gpuinfo, a kernel, cublasLt bit-exactness against the CPU, and `poison.c`, the driver's paths run with
0xA5-filled stack and heap.
**Image**: in a microc clone at origin/main with the third-party sources under build/ext (`sh libc/ext/fetch.sh`; Dropbear's
tarball as README "ssh" says), run `make hostfs SSH=1 THREADS=8` (about 15 min from clean). It is dynamic by default since M6
(programs on `/usr/lib/libc.so`, `/usr/bin/mbox.static` as the rescue); `STATIC=1` gives the all-static tree. Test with
`sh tests/hostfs.sh build/hostfs` and `X64_SSH="sh -c" X64_DIR=<new dir> GPU=1 GPU_ONLY=<a free card>`. Then
`podman build -t ghcr.io/superoptimizer/ufsm-hostfs:vN --label org.opencontainers.image.revision=<rev> build/hostfs` and push
that tag (login: `gh auth token | podman login ghcr.io -u SuperOptimizer --password-stdin` into a temporary
REGISTRY_AUTH_FILE that is deleted afterwards). Verify `:vN` on a fresh MIG pod (`scripts/pod_setup.sh --image ...:vN`).
Only then move `:current` (`podman tag ...:vN ...:current && podman push ...:current`); the pods and the `mcc-hostfs`
template follow it at once. Roll back the same way; never delete tags. In the image, ultra builds with
`make MCC=/usr/mcc` (static), or `make MCC=/usr/mcc LIBC=` (the compiler's default there: dynamic).
**Desk compiler**: `make desk-install DEST=~/.local/mcc-<rev>` in the microc clone. DEST must be a new directory; the target
makes a static mcc and installs linux-x64 (libc, ext), cuda/ and VERSION, the same layout as the image's `/usr`. Build ultra
against it in a new directory (`make MCC=~/.local/mcc-<rev>/mcc B=<new dir>`) and run `ultra test`: the CPU tests without
a GPU lock, the GPU tests with `--gpu N` under `/tmp/ultra-train.N.lock`. Only then `ln -sfn ~/.local/mcc-<rev> ~/.local/mcc`.
Keep the old directories. A glibc-layout install (`cudahw/`, `glibc/`) no longer builds ultra; the Makefile says so.

## Cards (2026-12-01)

| card | gpuTypeId | secure $/h | community $/h | seen |
|---|---|---|---|---|
| RTX PRO 4000 Blackwell (24 GB, 70 SMs) | `NVIDIA RTX PRO 4000 Blackwell` | 0.57 | 0.50 | 11 CPUs (cgroup), driver 595.112.07 / CUDA 13.2 |
| RTX PRO 4500 Blackwell (32 GB) | `NVIDIA RTX PRO 4500 Blackwell` | 0.72 | 0.34 | |
| RTX PRO 6000 MIG 1g.24gb (46 of 188 SMs: a quarter of the training card) | `NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 1g.24gb` | 0.69 | 0.50 | 6.8 CPUs, 31 GB, driver 595.112.07 |
| RTX 5090 (32 GB) | `NVIDIA GeForce RTX 5090` | 1.39 | 0.69 | |
| RTX 5080 (16 GB) | `NVIDIA GeForce RTX 5080` | 0.59 | 0.39 | |

Stock was "Low" for every secure type and none for community on 2026-12-01. The CLI (`runpodctl get cloud`) shows prices as
"Reserved"; the GraphQL `gpuTypes { lowestPrice(input: {gpuCount: 1, secureCloud: true}) { uninterruptablePrice stockStatus } }` has them.

**Host classes.** Prefer the MIG slices: every one seen was on an EPYC 9554 (Zen 4) host. The RTX PRO 4000 pods in
EU-RO-1 were all on EPYC 7352 (Zen 2) hosts, and two things were observed there (2026-12-01). Vector float code ran about
150x slower than on the desk, although mcc's `-march=native` did enable AVX2 and FMA; ultra's host Newton-Schulz took 47 s
per step against 1.5 s on the 9554. A single-threaded CPU-bound loop was SIGKILLed from outside the container about 0.2 s
in. ultra's own CPU-heavy tests were not killed. The cause is not established. Use those hosts for GPU-only checks;
`pod_setup.sh` prints the CPU model and warns on them. The gpuinfo kill on these hosts is in microc's
`tests/hostfs/gpukill.md`.

## On the pod

- **ssh**: direct TCP (`ssh -p PORT root@IP`, from `runpodctl ssh connect ID` or the script's `~/pods/<name>/ssh`) and RunPod's
  proxied `ssh <podHostId>@ssh.runpod.io` (it runs `/bin/bash` in the container) both work. Root's login shell is bash
  (readline, history); sessions get the container's environment (`dropbear -e`: `RUNPOD_*`, ...).
- **GPU**: `gpuinfo` (`-L` like `nvidia-smi -L`) reports each device through the CUDA driver API and NVML; `nvidia-smi` itself
  is a glibc program and does not run here. `free` shows the cgroup's memory limit; `ultra threads` the CPU quota.
  Open issue: on the MIG 1g.24gb slice the v5 `gpuinfo` binary is killed (SIGKILL) every time, while the same source built
  with any small change works there and the same binary works on the PRO 4000 and the desk; ultra's own CUDA use is unaffected.
- **Tools**: bash, sh, make (mcc's), mcc / cc, git (https), curl (TLS, CA bundle in `/etc/ssl/certs`), tar / gzip / bzip2,
  ssh / scp (Dropbear), vi, less, awk, sed, grep, find, xargs, ps, kill, free, timeout, flock, sha256sum. Not yet: xz, zstd,
  zip, rsync (microc's tools work adds archivers and an rsync-like `msync`).
- **Limits seen** (PRO 4000 pod): `ulimit -n` 1024, `/dev/shm` 14 GB, container disk 20 GB at `/`, `/workspace` a MooseFS
  network mount when a volume is attached.

## Measured (2026-12-01)

Pods of the hostfs image, each made by `scripts/pod_setup.sh`:

| | u-hfs-1 (wgbm1siga08s9b) | u-hfs-2 (cpe0jx1186ves6), fresh |
|---|---|---|
| card | RTX PRO 4000 Blackwell, 70 SMs, 25.2 GB | RTX PRO 6000 MIG 1g.24gb, 46 SMs, 25.4 GB |
| image | ufsm-hostfs:v4 (microc 04e87b6) | ufsm-hostfs:current = v5 (35c75a5) |
| host CPU, cgroup | AMD EPYC 7352 (Zen 2, AVX2), 10.2 CPUs, 31.0 GB | AMD EPYC 9554 (Zen 4, AVX-512), 6.8 CPUs, 31.0 GB |
| create -> ssh login | 82 s | 69 s |
| source upload / build | 10 s / 4 s (-j11) | 5 s / 3 s (-j7) |
| `ultra test` | see "Zen 2 host" below | **66 run, 0 failed, 4 skipped** (png, tiff, json: desk data; gpu1: one GPU), 663 s |
| cost | 1784 s, $0.28 (kept for the checks below) | 773 s, $0.148 |

`ultra gbench --gpu 0` on the MIG slice next to the desk's RTX 5060 Ti (the lead's desk numbers; 5060 Ti: 36 SMs). The
optimiser now runs on the device (agent gpuopt's gopt), so a step is net_grad + about 48 ms:

| | 5060 Ti (desk) | PRO 6000 MIG 1g.24gb | GPU time 5060 Ti / slice |
|---|---|---|---|
| training step 128^3, GPU time | 65 ms | 59 ms (step 0.107 s) | 1.10 |
| training step 256^3, GPU time | 345 ms | 333 ms (step 0.381 s) | 1.04 |
| training step 320^3, GPU time | 672 ms | (not run: gbench runs 128, 192, 256 and the largest) | |
| largest cube that fits | | 384^3: GPU 1106 ms, step 1.155 s, 24.6 GB of the card | |
| inference 288^3 per window | 0.121 s | 0.110 s (conv fwd 80 ms) | 1.10 |
| optimiser step (54.0 M parameters) | about 1.2 s (host) | 48 ms on the device; host kinds 0 / 1 / 2: 36 / 1517 / 1534 ms with 7 threads | |

The 1g.24gb slice has 46 of the full card's 188 SMs (24.5 %) and a quarter of its memory system; at that it is level with a
5060 Ti (36 SMs, higher clocks). The full RTX PRO 6000 should be about 4x the slice if the time scales with SMs and memory
bandwidth (an estimate, not measured: no full card was rented).

**Zen 2 host (u-hfs-1).** ultra's host optimiser code ran about 20 times slower on the EPYC 7352 host than on the Zen 4 one:
`ultra test opt_ns` 52 to 90 s (4.7 s on a Zen 4 MIG pod), the same built with `-march=znver2`, and over 80 s with 4 threads,
and `ultra test gopt` (host reference of the device optimiser) did not finish in 12 min. Not denormals (a timed loop showed
none) and not the thread count; the host showed heavy cgroup throttling (`nr_throttled` 10282 of 12678 periods). Cause open.
The training step itself keeps the optimiser on the GPU; the host path matters for `--host 1` and the tests.

The first bring-up (an Ubuntu image, before the hostfs flow) measured the transfer rates in "Training samples" below.

## Training samples on a pod

The two samples (`/vesuvius/ultra/samples/*.zarr`: PHerc0343P 1.7 GB, PHerc0500P2 4.9 GB) can reach a pod two ways. Measured
2026-12-01, desk to a pod in RunPod's EU-IS datacenter, and that pod to the public mirror:

| path | rate | for the two samples |
|---|---|---|
| desk -> pod, ssh, 1 stream (200 MB random) | 4.37 MB/s | 6.6 GB: about 25 min |
| desk -> pod, 4 parallel streams | 4.1 MB/s in all | no gain: the desk's uplink is the limit |
| pod <- dl.ash2txt.org volcomp mirror, 1 object (24 MB shard) | 10.6 MB/s | |
| pod <- mirror, 8 in parallel (14 shards, 254 MB) | 68.7 MB/s | |

Rebuilding on the pod from the mirror needs: the level-0 volcomp shards under each sample's box (`box` in its `.zattrs`):
12 + 48 shard positions, of which 49 exist, **0.32 GB** in all (about 5 s at the parallel rate); the registration products
(`/vesuvius/ultra/fragir/<name>.fill/{tifxyz_raw,inklabels_raw.tif,mask_raw.tif}`, about 12 MB) and the scans' norm JSONs
(`/vesuvius/ultra/norm/<scan>.json`, 4 KB each) from the desk: seconds. `ultra label --ct` takes the mirror's https URL
directly (the command lines are in docs/LABEL.md; `--ct https://dl.ash2txt.org/community-uploads/forrest/volcomp/<scroll>/volumes/<scan>.zarr`).
On the desk `ultra label` took 23 s (0343P) and 130 s (0500P2) with 32 threads; on a pod of 7 to 11 CPUs expect 3 to 4 times that.

**Recommendation: rebuild on the pod, not upload** (seconds of download and a few minutes of CPU against 25 minutes of upload
per pod) - with one condition: `ultra label` holds the whole CT box in memory, and PHerc0500P2's box is 22.5 Gvox (31 GB
RSS on the desk). Every pod seen so far (PRO 6000 MIG slice, PRO 4000) had a **31 GB** cgroup limit, so on those:
rebuild PHerc0343P on the pod (7.2 GB RSS) and either upload PHerc0500P2 once (4.9 GB, about 19 min) to a network volume that
later pods mount, or pick a host type with more memory (RunPod lists PRO 4500 hosts with 62 and 94 GB) for the rebuild.
Making `ultra label` stream the box in z slabs would remove the condition and make rebuild-on-pod the one path.

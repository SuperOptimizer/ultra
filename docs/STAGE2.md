# Stage 2 kill experiment: does a plain mean teacher pay on a shifted domain?

`ultra emul2` (`src/emul2.c`) is a cheap synthetic test of the stage-2 plan, run before anything for stage 2 is built on the
GPU. It trains the real network of NETSPEC.md (the 54M-weight U-Net, 3-class softmax head) on the CPU reference (`src/ref.h`,
`REF_F32`: plain fp32, no quantisation) on synthetic 32³ windows.

## The question and the kill rule

Stage 2 would add unlabelled scroll material to training. First comes a **mean teacher**: an EMA copy of the net labels
unlabelled windows, and the student learns those labels on a perturbed view. Only if that pays would a DINO-style prototype
loss be built. The record behind this (scratchpad `selflearn/s0-s3.md`):

1. No self-supervised or self-training attempt in ufsm (the predecessor) produced a measured gain, for ink or for winding.
   The best was two-model self-training on ink: +0.0016 over three seeds. The "−0.069 DINO" run was masked feature
   regression on one view, not DINO, and was still −0.030 at matched supervision.
2. Label-free ink detectors score at chance on PHerc1447 (AUC 0.48-0.51). Ink is not a dominant mode of the CT.
3. The red-team (s3) found two problems. Pseudo-label precision measured on labelled band voxels says little about precision
   at scroll prevalence. And the prototype loss is more than 95 % generic clustering of non-ink papyrus.

**Kill rule (fixed before the results).** Do not build the prototype loss if either of these holds:
- the stage-1 pseudo-positive precision over **all material** voxels of the shifted domain is below 0.5;
- the mean teacher does not beat control B (matched wall clock) by more than 2 standard errors.

How the rule is scored:
- The kill metric is `sh_auc_band`: the AUC of p_ink on the front band of the shifted held-out windows.
- It uses the **raw** weights at each arm's last step, paired by seed (3 seeds, SE = sd/√3).
- The precision is measured on the stage-2 teacher at the start of stage 2, at its threshold `t*`. That teacher is the raw
  stage-1 weights (see "Teacher" below).
- The EMA numbers are in the same files.

## Method

### Data (synthetic)

| Domain | Generator | Used for |
|---|---|---|
| labelled | sheets of pitch 13-20, thickness 60-85 % of the pitch, papyrus 120, air 15-40, noise σ 4-8; ink on every sheet in patches, +12..24, 2.5 voxels deep | 3 fixed 64³ source windows (`idx` 0, 1, 2). Each step takes a random 32³ crop under one of the 48 cube symmetries. 8 held-out 32³ windows. |
| shifted | pitch 9-13, thickness 75-100 % (sheets can touch), papyrus 116, air 25-50, noise σ 5-8; ink on about 1 sheet in 7, +9..16, 2 voxels deep, smaller patches | unlabelled stream (`idx = seed·10⁷ + step`, 40³ source per step); 96 held-out 32³ windows |
| zero contrast | the shifted domain with ink +0, same geometry | the negative control's stream; 8 held-out windows (the geometry of the first 8 shifted ones) |

- Every window gets a `[1 2 1]` blur, then noise.
- Truth ink is the 4-voxel front band (`dp ≥ P−1` or `dp < 3`) inside a patch. Patch borders (±0.1 of the pattern threshold)
  are not scored.
- In the shifted held-out windows, truth ink is 0.21 % of voxels and 0.24 % of material.

### Targets (NETSPEC 4: K = 3, `0 void`, `1 papyrus`, `2 ink`, class-set loss)

- **Void, label-free.** A voxel is material where the 3³ mean of the CT is ≥ 70. It is void where no material voxel is within
  1 voxel (Chebyshev).
  - 70 and 1 stand in for the measured `T_void` and `R_void`.
  - 70 lies between the air and papyrus levels of both domains.
  - The radius is 1 because the synthetic gaps are only 2-8 voxels in the labelled domain and 0-3 in the shifted one.
    Radius 2 left only 0.3 % of the labelled windows as void.
- **Labelled windows.**
  - Band → `{ink}` or `{papyrus}`; patch borders are ignored.
  - Void → `{void}`.
  - Other material → `{papyrus, ink}`.
  - Everything else (air next to material) is ignored.
  - Class weights are 255·n_rarest / n_kind over the four kinds of the three 64³ windows, dithered per voxel by a hash
    (unbiased): void 144.4, papyrus 89.5, ink 255, material 26.0.
- **Unlabelled windows:** void is known without labels. Material is `{papyrus, ink}`, and the teacher's soft ink-vs-papyrus
  split supplies the missing target (see the mean-teacher step).

### Training

- **Stage 1:** S1 supervised steps on the labelled crops.
  - AdamW (`opt.h` kind 0, no weight decay), lr 3e-4.
  - Warm-up S1/10, then cosine to 1e-5.
  - EMA 0.999 (`opt_step`'s).
  - 1e-3 diverged at 64³ (train loss 48 at step 200).
- **Stage 2:** each arm starts from its seed's raw stage-1 weights, for the student and for the teacher (EMA).
  - Fresh AdamW state, lr 1e-4.
  - Warm-up S/10 and cosine over the arm's own S steps.

| arm | per step |
|---|---|
| `ctlA` | one labelled crop; S = S2 |
| `ctlB` | the same with S = S2 × (measured mean-teacher s/step ÷ control s/step): matched wall clock |
| `mt` | one unlabelled shifted window (teacher + student) + one labelled crop; S = S2 |
| `neg` | as `mt`, with the unlabelled stream drawn from the zero-contrast domain |

- All arms draw the same labelled crop order (one key per seed and step).
- The factor is measured once, on seed 1: 10 control and 10 mean-teacher steps, interleaved, after one warm-up pair.

### Teacher

- The stage-2 teacher starts as the **raw** stage-1 weights, not the stage-1 EMA.
  - After S1 steps at decay 0.999, the EMA still holds e^(−S1/1000) of the random initialisation: 37 % at 1,000 steps.
  - A long real stage 1 would not have that problem.
  - The cosine schedule's low final rate already averages the raw weights.
- During stage 2 the teacher is the EMA of the student (0.999 per step), as in Mean Teacher.

### Mean-teacher step

- **Teacher:** the EMA weights run inference on the clean centre crop A, 32³ of the 40³ source.
- **Student view B:** `B[u] = jitter(src[4 + a(u)])`, with `a_i(u) = sh_i + (flip_i ? 31 − u[perm_i] : u[perm_i])`.
  - `sh` is an integer in [−4, 4]; `(perm, flip)` is one of the 48 cube symmetries. The correspondence is exact.
  - Jitter: gain 0.9-1.1, bias ±8, a `[1 2 1]` blur with probability 0.5, noise σ 0-4.
  - Detail-erase: 25 % of the 8³ blocks are replaced by their 3³ box blur plus noise σ 6.
- **Gate:** the student voxel must be at least 4 voxels from B's border, and the teacher voxel `a(u)` at least 4 from A's.
  - At 32³ a teacher margin of 8 left only 12 % of B gated. Margin 4 leaves about 30 %.
  - With the teacher's `p_ink` and the void map of the source, each gated voxel becomes:
    - void → `{void}`;
    - material with `log p_ink ≥ t*` → positive;
    - material with `p_ink ≤ 0.1` → negative;
    - other material → `{papyrus, ink}`;
    - air next to material → ignored.
- **Soft deflated target.**
  - The set loss takes no soft targets. So a positive or negative voxel draws `{ink}` with probability
    `q = p_ink / (p_ink + p_papyrus)` of the teacher, and `{papyrus}` otherwise, with one weight for both outcomes.
  - The expected gradient is that of the soft cross-entropy towards `(0, 1−q, q)`. Its minimiser is the teacher's own split,
    so the fixed point is neutral (red-team B4).
  - There are no class weights on pseudo-labels, since those would push the student above the teacher.
- **Weights:**
  - positives 255;
  - negatives 255·c;
  - void and other material 64·c;
  - `c = min(1, 20·(n_pos + 500) / n_rest)`, where `n_rest` counts all gated non-positive voxels.
- **Loss:** `L = L_lab + r(s)·L_unl`.
  - Each term is the NETSPEC 4 loss, normalised per window.
  - `r(s) = min(1, (s+1) / (0.3 S))`, applied by scaling the unlabelled gradient before the labelled one is added.
- **Threshold t\*:** set per seed on the teacher, over the band voxels of the 8 labelled held-out windows.
  - It is the lowest `log p_ink` with precision ≥ 0.90, if recall there is ≥ 0.20; otherwise the one at recall 0.20.
  - It stays fixed in stage 2.

**Not implemented** (design items outside this test): the thin rule, the 2 % positive cap, rare-class sampling, EMA 0.9995,
the canary, and the prototype rows.

### Changes from the first U-Net version (64³, stopped by the OOM crash before a result)

| Was | Now | Why |
|---|---|---|
| 64³ windows, 3 labelled 64³ windows used whole | 32³ windows; the same 3 labelled 64³ windows, as random 32³ crops | CPU budget (about 2 h on 16 threads of a shared machine); keeps the labelled data |
| 4 + 12 + 4 held-out windows | 8 + 96 + 8 at 32³ | about the same shifted voxel count |
| teacher margin 8 | 4 | 12 % of B was gated at 32³ |
| teacher = stage-1 EMA; `t*` and the measurements on it | the raw stage-1 weights | the EMA was 37-60 % random initialisation after a short stage 1 (at step 500 of the 64³ run its band AUC was 0.56-0.60, the raw weights 0.72-0.78) |
| wall clock from 4 + 4 steps, one arm after the other | 10 + 10 interleaved | measured factors ranged 1.9-3.5 on the loaded machine |
| every core | 16 threads | the machine is shared |
| `blur` buffer of side `M` | side `L` | the 64³ labelled windows overran it |
| null-domain `disagree` scored the teacher's logits | gated count only | it was not a student/teacher comparison |

Changes from the old network's experiment (8 dilated convs, K = 1): NETSPEC 4's three-class sets replace BCE with pos-weight 4.
The draw from `q` replaces the deflated target `p / (4 − 3p)`. The label-free void map replaces "air < 70 is a negative".
The score is `log p_ink`.

## Commands

```
cmake -S . -B build -G Ninja && ninja -C build
build/ultra test emul2        # views, labelled crops, targets, draw, AUC
build/ultra emul2 --seeds 1 --steps1 20 --steps2 10 --every 10 --out /tmp/emul2-smoke     # about 5 min, peak RSS 3.1 GB
systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 taskset -c 16-31 \
  ./ultra emul2 --seeds 3 --steps1 1000 --steps2 250 --every 250 --out /vesuvius/ultra/runs/emul2-32
```

Flags (defaults): `--seeds 3 --steps1 1000 --steps2 500 --every 100 --threads 16 --out /vesuvius/ultra/runs/emul2`.

Each seed runs, in order: stage 1, the measurements, (seed 1 only) the clock, then `ctlA`, `ctlB`, `mt` and `neg`. The seeds
run one after another in one process. Three processes at 5 threads gave only about 25 % more throughput, and they made the
wall-clock factor noisy.

## Outputs

- **`stage1-<seed>.tsv`, `<arm>-<seed>.tsv`:** a row every `--every` steps and at the end. Each metric appears for the raw
  weights and again with the `ema_` prefix.
  - `lab_auc_band`: labelled held-out band AUC. `tstar`, `lab_prec`, `lab_rec`: the calibrated threshold and its precision
    and recall there.
  - `sh_auc`: shifted AUC over all scored voxels. `sh_auc_band`: the same over the front band. `sh_ap`: AP over material.
  - `sh_prec`: precision over all material at `tstar`. `sh_pos`: the share of material at or above it.
  - `pi`, `pi_null`: the share of material with `p_ink > 0.5`, on the shifted and on the zero-contrast windows.
  - `void_ink`: mean `p_ink` over the void of the labelled held-out windows.
  - `gate_pos`: pseudo-positives per unlabelled window. `gated_frac`: the gated share of B.
  - `disagree`: the share of gated voxels with `|p_ink(student) − p_ink(teacher)| > 0.1`.
  - `seconds`: training time, evaluation excluded.
- **`measure.tsv`:** per seed, on the teacher at the start of stage 2.
  - `sh_prec_material` is kill measurement 1.
  - Also the band numbers, and the teacher/student statistics on 8 shifted and 8 zero-contrast views. Student and teacher
    are the same weights here, so `disagree` is the views' effect alone.
- **`clock.tsv`:** the s/step of each arm type, the factor, and every arm's step count.
- **`summary.tsv`:** the paired differences `mt−ctlA`, `mt−ctlB`, `neg−ctlA` and `ctlB−ctlA` per final-row metric: mean, SE
  and per seed.
- **`emul2.log`:** the seconds of each run and the verdict line.

## Results (2026-12-01, `/vesuvius/ultra/runs/emul2-32`)

Run: `--seeds 3 --steps1 1000 --steps2 250 --every 250`, 16 threads on CPUs 16-31, under a 6 GB memory cap.
- Peak RSS 3.1 GB.
- Wall time 3 h 40 min, not the planned 2 h. Other jobs held the load average at 40-70, so the same step took 0.56-1.9 s
  (control) and 1.4-5.6 s (mean teacher) depending on the hour.
- The ctlB factor (2.03: 506 steps) was measured on seed 1 by interleaved timing and applied to all seeds. It is a
  matched-cost control, not a literal one for seeds 2-3.

### Kill measurement 1: pseudo-label precision over all material

| seed | lab band AUC | t* (log p_ink) | band precision / recall at t* | **precision over shifted material** | material ≥ t* | pi0 (p_ink > 0.5) | pi on zero contrast |
|---|---|---|---|---|---|---|---|
| 1 | 0.779 | −0.045 | 0.846 / 0.20 | **0.0052** | 8.9 % | 36 % | 38 % |
| 2 | 0.785 | −0.041 | 0.856 / 0.20 | **0.0043** | 10.6 % | 40 % | 41 % |
| 3 | 0.765 | −0.050 | 0.833 / 0.20 | **0.0045** | 10.8 % | 39 % | 41 % |

- Mean precision is **0.0047**, against a bar of 0.5. It is about twice the prevalence (0.24 %), and the AUC over the
  shifted band is 0.61-0.63.
- The teacher's pseudo-positives per window are the same on the zero-contrast domain as on the real shifted one: 815 / 818,
  887 / 887 and 1196 / 1197. They come from sheet geometry, not from ink contrast.
- No threshold reached 0.90 band precision at 20 % recall, so `t*` is the recall-0.20 point.
- This is the red-team's B1 in its clearest form. Under NETSPEC 4, sheet interiors are `{papyrus, ink}` and so carry no
  ink-vs-papyrus signal at all. The ink class weight (255 against papyrus 89.5) then leaves `p_ink > 0.5` on 36-40 % of
  material.

### Kill measurement 2: mean teacher against the matched-wall-clock control

Raw weights at each arm's last step; paired differences, mean ± SE over 3 seeds (per seed in `summary.tsv`).

| metric | mt − ctlB | mt − ctlA | neg − ctlA | ctlB − ctlA |
|---|---|---|---|---|
| **sh_auc_band (kill metric)** | **−0.0033 ± 0.0039** | −0.0007 ± 0.0027 | −0.0017 ± 0.0030 | +0.0027 ± 0.0014 |
| sh_auc | +0.0035 ± 0.0040 | +0.0066 ± 0.0030 | +0.0058 ± 0.0032 | +0.0031 ± 0.0012 |
| sh_ap (base 0.0042) | +0.00067 ± 0.00016 | +0.00066 ± 0.00017 | +0.00063 ± 0.00016 | −0.00001 ± 0.00002 |
| pi (shifted) | −0.071 ± 0.014 | −0.068 ± 0.010 | −0.070 ± 0.009 | +0.003 ± 0.004 |
| lab_auc_band (labelled domain) | **−0.028 ± 0.005** | −0.013 ± 0.007 | −0.012 ± 0.007 | +0.015 ± 0.003 |

- The kill metric is a loss inside noise, not a gain of more than 2 SE. Per seed it is −0.011, +0.001 and +0.000.
  EMA weights give −0.0013 ± 0.0010.
- The zero-contrast arm `neg` does what `mt` does on every metric.
  - mt − neg on `sh_auc_band`: +0.0011 ± 0.0005. On `sh_ap`: +0.00002.
  - The small `sh_ap` gain and the 7-point drop in `pi` therefore come from pseudo-negatives teaching the student the
    shifted domain's papyrus prior, not from ink.
- The mean teacher costs 0.028 of held-out labelled band AUC against the matched control (more than 5 SE). It hurts the
  domain that has labels.
- The views are not a no-op (red-team C2). At the start of stage 2, teacher and student had the same weights, and 52-57 % of
  gated voxels still differed by more than 0.1 in p_ink. That fell to about 50 % by the end. About 30 % of B is gated, with
  about 930-1050 pseudo-positives per 32³ window.

### Verdict

**KILL. Both conditions fire.**
- Precision over all material is 0.005, not ≥ 0.5.
- The mean teacher does not beat the matched-wall-clock control: −0.003 ± 0.004.

Do not build the prototype / DINO loss. On this evidence, the mean-teacher stage should not go into the real run either.
Its only measurable effects are the same with the ink signal removed, and it costs labelled-domain AUC.

### How far a 32³ synthetic result can be trusted

**What transfers:**
- **The precision failure is structural, not a matter of scale.** It follows from the target definition, which is the same
  at any window size: material interiors are `{papyrus, ink}`, ink is class-weighted, and the threshold is calibrated on
  band voxels. A real stage 1 trained under NETSPEC 4 will have the same blind spot in sheet interiors unless interiors get
  negatives. The real-data check the red-team proposed (precision over all material of held-out fragment windows) is cheap
  and should be run on the first real checkpoint.
- **The `neg` = `mt` result is a clean negative control.** Whatever self-training did here did not use ink.

**What does not transfer:**
- **The network barely sees anything at this size.** A 32³ window drives the U-Net's 1/32 level to one voxel, and every
  voxel is within 16 of a zero-padded border. The field of about 1,500 voxels is wasted, and the long-range context the
  real design relies on (shift, detail-erase) is absent.
- **The teacher is weak.** Labelled band AUC is 0.77-0.79 and shifted band AUC 0.61-0.63, after 1,000 steps on 3 windows.
  A stronger teacher could pass the precision bar where this one cannot. But with interiors unconstrained, an AUC gain alone
  would not get precision near 0.5 at 0.24 % prevalence.
- **Stage 2 was short.** 250 steps at lr 1e-4 is about 1/40 of the planned 10,000-step real stage 2. The EMA teacher moved
  only about 22 % of the way to the student. A slow-building effect cannot be excluded.
- **The data is synthetic.** The generators, the domain shift and the 0.24 % prevalence are stand-ins. Absolute AUCs mean
  nothing for scrolls; only the paired signs and the precision mechanism do.
- **fp32, not fp4,** and AdamW, not the adaptive Muon of NETSPEC 6.

Within those limits, the experiment answers "is there a cheap, visible gain that would justify building `dino_k`?" with no.
It does not prove that self-training can never help on real scrolls. That would need a teacher that is precise over all
material, which stage 1 does not currently train for.

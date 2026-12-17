> English translation of the original protocol file experiments/runs/evidence/stream/ablation_2x2/PROTOCOL.md; original SHA-256 e7df116b6a4c1530808016736a4667513fdbc3d7933c92c24e80488c1450ce63. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# 2x2 ablation of the stream: FLAME 2023 as fourth generator x variable partiality (protocol, BEFORE the numbers)

Written on 11 October 2026 at the request of the lead author, BEFORE launching the four
trainings and therefore before any embedding, Spearman or delta of this ablation. The sha256 fingerprint of this file
is in the message of the commit that introduces it and in `PROTOCOL.sha256`; every change goes into a dated amendment,
written before the numbers it affects. Code: `v3_work/stream/slurm/ablation_2x2.sbatch` (training),
`v3_work/stream/eval_ablation.py` and the sbatch files of the evaluation chain (written after the launch, before the
numbers); evidence in `experiments/runs/evidence/stream/ablation_2x2/`.

**What already existed at the time of writing** (no number of this ablation):
- the c3m recipe of the stream (`v3_work/stream/slurm/massive_node.sh`) and the mini-smoke on 2 L40S (job 1067709,
  `smoke_c3m_recipe/node0/summary.json`): 0.435-0.447 s/step, GPU at 76%, 6.1 fresh views/s, steady-state reuse 20.8;
- variable partiality (`v3_work/stream/partial_aug.py`, commit <commit>) with its checks
  (`partial_aug/partial_check.json`: 0 invalid views out of 432, median area loss 0.17, 0.16 s per application against
  3.2 s of operators per view);
- the readings that motivate the ablation: `experiments/runs/evidence/diagnostics/results.md` (D1/D2), `experiments/runs/evidence/e1/
  summary.md`, `experiments/runs/evidence/baselines_param/conclusions.md` (amendment 3, crop), `paper/BOARD_DIARY.md`.

## 1. Questions

Head `factorized` (d_F^2 = (S_i - S_j)^2 + S_i S_j (c d_P)^2, d_P = ||u_i - u_j|| x dp_per_unit).
- **Q1, FLAME:** does adding a fourth generator, FLAME 2023 Open (CC BY 4.0), to the training of the encoder improve
  generalization to never-seen families? Reason: on the seen generators the metric reads shape (D1: d_P against SR
  0.90-0.93), on the never-seen FLAME 2023 it drops (0.806); in E1 going from 2 to 3 generators helps, 10 times the
  identities (C3M) does not.
- **Q2, partiality:** does variable per-view partiality reduce the collapse on the rows with crop (factorized cal. d_F
  with FR on FaceScape dev from 0.661 / 0.669 without crop to 0.351 / 0.278 on the rows with crop, `paired_e2.csv`),
  without a cost without crop?

The test families (bilinear FaceScape dev, AI-NEXT "HIFI3D", FaceVerse) are samples of 3DMMs, not real data:
"generalization" here means to never-seen 3DMM families.

## 2. Design

| cell | stream sources (`STREAM_SOURCES`) | partiality (`STREAM_PARTIAL`) |
|---|---|---|
| A (control) | `validated` = bfm2019, ict, gnm | off |
| B | `validated,flame2023` = bfm2019, ict, gnm, flame2023 | off |
| C | `validated` | p = 0.5 per view |
| D | `validated,flame2023` | p = 0.5 per view |

**Identical in the four cells** (c3m recipe of `massive_node.sh`, `STREAM_RECIPE=c3m` explicit in all):
- head `factorized`, k_eig 128, global input, `--area robust --area-robust smooth`, dropout 0, `--scale-aug
  0.8,1.25`, on-the-fly GT-SR (`--stream-gt sr`), no size mask, forward `groups`, EMA 0.999;
- constant lr 1e-4; batch of 5 identities x <= 6 views per rank, 2 ranks (2 L40S on one node): 10 identities per step;
  single-domain batches, equal steps across domains in each epoch (S = 600: 200 steps per domain with 3 domains, 150
  with 4);
- producers: 6 views per identity, discretizations without replacement (`perm`), no rotation at each use, no
  multiplier (mm_aug), reuse with soft cap 4, ring of 10 GiB per GPU, uniform domains (alpha 0);
- seeds: trainer 1234; producers 20261009 (+ 1000 x node + 100000 x segment, as in `massive_node.sh`);
- resources: 2 L40S, 20 CPUs and 80 GB per GPU (8 CPUs per rank for the trainer, the others for the producers),
  partition `<partition>`, QoS normal, `--requeue`, `STREAM_PREEMPTIBLE=1` (default), resume checkpoint every 20
  minutes;
- code frozen at the first start in `<cell>/code` (`code_snapshot.py`), the same commit for the four cells.

**Expression share** (`STREAM_EXPR_FRAC`): bfm2019 0, ict 0.2315, gnm 0.1968 (the shares of C3M) in all cells; in B
and D also **flame2023 0.2142**, the mean of the shares of ICT and GNM (the C3M 3DMMs with an expression model; for
FLAME there is no precedent in C3M). Chosen before the numbers.

**FLAME 2023 in the stream** (`sources.py`): FLAME "face" mask, 1,787 vertices (native patch, no decimated topology),
300 wide-tailed identity modes, 100 expression modes; same map as the unified GT of FLAME 2020. It is a lower
resolution than the other domains (BFM 2019 10,101 working v., ICT 9,409, GNM 9,022): a characteristic of the source,
not changed. In B and D, at equal T, bfm2019, ict and gnm receive 3/4 of the steps and identities they receive in A
and C (dilution, intended: the comparison is at equal budget, as C3F versus C2F in E1; measured on the held-out data,
sec. 4.3).

**Partiality** (C, D): `--partial-p 0.5`, area removed U(0.03, 0.40) by band from the border and planar cut, holes
(`partial_aug.DEFAULTS`, version 1), applied after discretization and before the operators; identities, expressions,
discretizations and noise do not change (seed from the noise seed of the view); targets from the neutral shape
(unchanged, as for `crop`). The training view `crop` (`make_crop`, weight 1.0) is present in all cells.

**FaMoS does not enter training** in any cell.

**Nodes.** The four cells on two identical nodes with 192 CPUs and 8 L40S, in blocks: A and D on `<host>`, B
and C on `<host>` (`--nodelist`). In this way the node effect (speed, contention, hence fresh views and reuse)
cancels in the main effects and is confounded only with the interaction. If a node is not available at launch, the
other L40S node with 192 CPUs is used with the same rule, and this is written down.

**Budget T = 60,000 steps** (S = 600 steps per epoch, 100 epochs), the same for the four cells.
- C3F (factorized arms): 21,096 steps x 1 rank x 5 identities = 105,480 identity draws (<= 6 views each) over 5,793
  fixed identities, about 18 uses per identity.
- C3M (factorized, 6 L40S): 60,000 steps x 6 ranks x 5 = 1.8 M draws over 64,400 identities; e123 (36,039 steps,
  1.08 M draws, about 17 uses per identity) is almost equal to e205 (HIFI3D FR cal. d_F 0.748 / 0.739, SR 0.595 /
  0.590; FaceScape SR 0.746 / 0.756; FaceVerse 0.289 / 0.290; exception FaceScape FR 0.665 / 0.711,
  `factorized_paired.csv`): the plateau is reached, in optimizer steps, within 36,000 steps at lr 1e-4.
- Here: 60,000 optimizer steps (= T of C3M, beyond its plateau in steps), 600,000 identity draws (5.7 x C3F, 0.56 x C3M
  e123); with 6.1 fresh views/s (smoke) about 27,000 distinct identities, each used about 22 times (C3F 18, C3M e123
  17, e205 28).
- Expected duration: 60,000 x 0.435-0.447 s = 7.3-7.5 hours plus start-up and online eval; `--time 10:00:00`. If a run
  goes into TIMEOUT it is continued with a new job on the same `STREAM_OUT` (resume from `last.pth`) up to 60,000
  steps.
- Checkpoints `epochNNN.pth` / `epochNNN_ema.pth` and online eval (BFM REMESH, only to keep the trainer running) every
  10 epochs (10%).

## 3. Checkpoint of the reading

**The last checkpoint with the EMA weights, `epoch100_ema.pth` (60,000 steps), of each cell.** No other checkpoint
enters the readings: not the intermediate ones, not the `best_by_*` ones (chosen on the online eval). A cell that does
not reach 60,000 steps (non-restartable crash) is missing, and the readings that use it are not computed: no
substitution.

## 4. Evaluation

### 4.1 Calibration of c (per checkpoint, on the synthetic held-out data)

`v3_work/trainer/slurm/calib_ckpt.sbatch` (`fact_calib.py calib-ckpt`) on `epoch100_ema.pth` of each cell: held-out
bfm (BFM REMESH), ict, gnm, 100 subjects per domain, labels down8k, noisy, original, remesh, up60k; pairs of the same
domain, different subjects and labels (297,000); c = median(GT-SR d_P) / median(model d_P); c_LS and c per domain
reported. Output `<cell>/eval/calib/calib.json` with the sha256 of checkpoint and embeddings.
- The bfm held-out data are BFM REMESH, not BFM 2019: for the stream the c of the bfm domain is already out of domain
  (`PLAN_MASSIVE.md` sec. 22.5). Same calibration set for the four cells (B and D too: no FLAME held-out data in c), so
  c is comparable.
- Order: c is computed from the held-out data alone in a step that precedes every test number of the same cell (chain
  with `afterok`, sec. 7); `eval_ablation.py` checks that the sha256 of the checkpoint in `calib.json` is that of the
  evaluated checkpoint. Declared deviation from `PLAN_MASSIVE.md` sec. 22.5 (c in the commit before the test eval): the
  chain is automatic, so `calib.json` enters the commit together with the results; c does not depend on the tests.

### 4.2 Never-seen families (test)

| family | view | subjects | GT |
|---|---|---|---|
| HIFI3D (AI-NEXT) | `datasets/HIFI3D/eval_view`, 6 topologies | 100 | `datasets/CANONICAL_GT/eval/hifi3d_{fr,sr}.npz` |
| FaceScape dev (bilinear v1.6), neutral | `datasets/DEV_FACESCAPE/eval_view`, 6 topologies | 100 | `facescape_{fr,sr}.npz` |
| FaceVerse v2 with expressions | `datasets/FACEVERSE_ZS/expr_view`, BFM convention (`_flip`) | 100 | `faceverse_{fr,sr}.npz` |

None of the four cells has them in training. They are the same views, subjects (selection `zs_stage` with seed 1234)
and scale tables (`trainer_v3/factorized/scale_tables/{hifi3d_eval,devfs_eval,fv_expr}.npz`) as the official
evaluation: embeddings [s, u] with the `form` step of `v3_work/trainer/ablations/c3f/eval_body.sh` (copied at start-up,
only the output directory changes; its by-products, embeddings of FaceScape dev with expressions and
`eval_factorized.py`, do not enter the readings). No `famos` or `now` step.

**Groups and rows:**
- `nocrop_cross` (**primary**): the rows of `fact_paired.rows_for` (imported read-only): HIFI3D and FaceScape dev
  `nocrop_cross` of E12 (5 topologies without crop, different topologies, different subjects), FaceVerse
  `mesh_pair_nocrop`; bootstrap seed = that of the group in E12 (the same as `fact_paired`);
- `all_cross`: all pairs of different topologies with crop, as in `bp_paired_e2.all_cross_rows` (amendment 2 of the
  parametric competitors, copied): HIFI3D and FaceScape dev `all_cross` of E12, FaceVerse the `pair_metrics` of the
  `fv_frames` stage (`experiments/runs/ws_faceverse_expr/data_736f96956a/scale_e108_flip_topology`) without the crop filter;
  seed of `all_cross` (E12; FaceVerse `stable_seed(1234, "expr_sec", "scale_e108@bfm", "all_cross", "latent_distance",
  "raw_chamfer")`);
- **rows with crop**: the `all_cross` rows with the crop on at least one side, with the `all_cross` replicates.
Check: the `all_cross` rows without crop have the same keys and GT as `fact_paired.rows_for`, otherwise the work
stops. Common mask per (family, group): rows with FR and SR GT and the distances of the four cells finite, different
subjects.

**GT and distances:** FR GT (form, mm, primary) read with **calibrated d_F** (c of the cell, sec. 4.1); SR GT read with
**d_P**; distances of `fact_paired.distances` (S = exp(s), dp_per_unit from the json of `--dist_npz` / `--gt-scale` of
the checkpoint, equal to the unit of the stream GT: `fact_calib.dp_of` checks it). Non-calibrated d_F (c = 1) with FR:
descriptive. Statistic: per-replicate Spearman of `fact_paired._rep` (rows repeated c_a x c_b times, ranks, Pearson).

### 4.3 Synthetic held-out data of the seen generators (in-distribution check)

The static sets `bfm`, `ict`, `gnm` of D1 (`experiments/diagnostics/diag.py`, imported read-only): the 100 held-out subjects
per domain of the calibration, 5 labels without crop, rows = pairs of different subjects and labels (99,000 per set),
SR GT = `c3f/gt_sr.npz` x dP_per_unit and FR GT = `c3f/gt_frcal.npz` (`d1_stats.gt_static`), embeddings = those of the
calibration of the same cell; replicates `diag.boot_counts(100, group)` (SeedSequence([20261113, group]), groups 0, 1,
2). Caveats: `bfm` is BFM REMESH (Basel family, not the BFM 2019 of the stream: close to the distribution, not inside
it); ict and gnm are the same generators as in the stream with the static identities of C3F/C3M; with FR the
calibrated d_F is circular in c (estimated on the same pairs): **in distribution SR is read (d_P, invariant to c)**, FR
is descriptive.

### 4.4 Synthetic FLAME 2023 of D1 (only A and C)

The sets `flame2023_s1` (patch subdivided 1-to-4, 6,986 v.; primary as in D1) and `flame2023` (native, 1,787 v.) of
D1: 200 FLAME 2023 Open identities, untruncated N(0, 1) (SeedSequence([20261111, k])), 5 labels without crop, rows =
pairs of different subjects and labels (398,000), FR and SR GT from `experiments/runs/evidence/diagnostics/d1/gt_flame2023*.npz`,
replicates `diag.boot_counts(200, 3)`. The meshes and operators of D1 were deleted at the end of the work: they are
regenerated with the D1 code (`d1_gen.py`, imported, outputs redirected to `ablation_2x2/d1flame` and to `datasets/`),
same ids and seeds. Check: the regenerated GT coincides with that of D1 and the vertices per label with `d1/gen.json`;
if not, FLAME is not evaluated and this is written down. **Only A and C**, for which FLAME remains never seen; B and D
are not evaluated on these sets. Descriptive reading: levels of A and C and C - A (partiality on a never-seen
generator).

### 4.5 Bootstrap and CI

Per-subject bootstrap, 1000 replicates, equal counts for the four cells within (set, group): paired differences on the
same rows and replicates. 95% percentile CI; P(delta <= 0) over the replicates. Seeds: sec. 4.2-4.4 (printed in
`controls.json`). Mean over several families (descriptive): replicate-by-replicate mean of independent estimates.

## 5. Main readings (thresholds written before the numbers)

Notation: rho_X = Spearman of cell X in (family, group, GT); all differences on the same rows and replicates.
- **FLAME effect** E_F = [(rho_B - rho_A) + (rho_D - rho_C)] / 2.
- **Partiality effect** E_P = [(rho_C - rho_A) + (rho_D - rho_B)] / 2.
- **Interaction** I = (rho_D - rho_C) - (rho_B - rho_A).
- Simple effects: B - A and D - C (FLAME without and with partiality), C - A and D - B (partiality without and with
  FLAME).
Reading cell = (family, GT): FR with calibrated d_F, SR with d_P.

**Thresholds.** One seed per cell: the CI covers the test subjects, not the run-to-run variability. The reference
between-seed noise: factorized s1234 against s2345 (C3F), 6 cells per group (3 families x {FR cal. d_F, SR d_P}),
`factorized_paired.csv` for the primary group (differences +0.018, +0.009, -0.008, -0.006, -0.015, -0.027),
`baselines_param/paired_e2.csv` for `all_cross` (+0.048, +0.017, +0.019, +0.026, -0.004, -0.019) and for the rows with
crop (+0.110, +0.036, +0.073, +0.042, +0.018, -0.005). sigma_run = RMS of the differences / sqrt(2); expected
seed-induced standard deviation: sigma_run for a main effect (mean of two contrasts), sqrt(2) sigma_run for a simple
effect, 2 sigma_run for the interaction. Threshold = 2.5 times that deviation, rounded to the hundredth:

| group | sigma_run | delta_M (main effect) | delta_S (simple effect) | delta_I (interaction) |
|---|---|---|---|---|
| `nocrop_cross` | 0.011 | 0.03 | 0.04 | 0.06 |
| `all_cross` | 0.018 | 0.05 | 0.06 | 0.09 |
| rows with crop | 0.042 | 0.10 | 0.15 | 0.21 |

For an effect E in a cell: **benefit** if E >= +delta and IC_low > 0; **harm** if E <= -delta and IC_high < 0.

### 5.1 R_F, FLAME effect (primary): 6 `nocrop_cross` cells (3 families x FR, SR)

- **YES**: benefit in at least 3 cells out of 6, in at least 2 families, and no harm;
- **NO**: no cell with benefit;
- **PARTIAL**: otherwise (the cells are listed).
Harms are always listed. Alongside: mean E_F over the three families per GT (descriptive).

### 5.2 R_P, partiality effect

- **R_P1, collapse on the crop**: 6 cells of the rows with crop (3 families x FR, SR), with delta_M = 0.10: YES / NO /
  PARTIAL with the rule of R_F.
- **R_P2, cost without crop**: 6 `nocrop_cross` cells: **costs** if at least one cell has harm (E_P <= -0.03 and
  IC_high < 0), otherwise **does not cost**; the cells with IC_high < 0 but E_P > -0.03 are listed as below-threshold
  cost.
- Verdict: "reduces the collapse without cost" only with R_P1 YES and R_P2 does not cost; the other combinations are
  written as they are.

### 5.3 R_I, interaction

For each cell of R_F (nocrop) and of R_P1 (crop): **interaction to be read** if |I| >= delta_I and the CI excludes 0.
In that cell the main effect is a mean of different effects: the simple effects are read (with delta_S) and this is
written next to the verdict, which stays the one computed with rules 5.1-5.2.

### 5.4 Secondary readings, descriptive (no rule)

- `all_cross`: E_F, E_P, I with the thresholds of the table (flagged, not verdicts).
- Collapse per cell = rho(rows with crop) - rho(rows without crop of `all_cross`), with the `all_cross` replicates;
  effect of partiality on the collapse = [(collapse_C - collapse_A) + (collapse_D - collapse_B)] / 2 (and the same for
  FLAME).
- Non-calibrated d_F with FR (the preregistered distance of factorized_protocol), on the three groups.
- In-distribution held-out data (sec. 4.3): rho per cell, E_F (dilution: B and D see 3/4 of the steps per domain),
  E_P, I; SR is read, flagging with the `nocrop_cross` thresholds.
- FLAME 2023 of D1 (sec. 4.4): rho of A and C, C - A.
- c, c_LS and per-domain c of the four cells; s/step, fresh views/s, reuse, distinct identities and loss
  (`summarize_run.py`, `stream_stats_rank*.jsonl`): if the reuse or the fresh views of two cells differ by more than
  20%, this is written next to the effects that compare them.

## 6. Exclusions

- **Never Ava-256** (`datasets/AVA256`, `experiments/ava256/`): untouched confirmatory test, no file read.
- **Never FaMoS TEST**: no `famos` step of the evaluation, no call to `fact_paired.famos_frame`; FaMoS is not even in
  the training.
- No number of this ablation chooses checkpoints, hyperparameters, c or thresholds: everything is fixed here.

## 7. Execution

- Training: `CELL=<A|B|C|D> sbatch --nodelist=<nodo> v3_work/stream/slurm/ablation_2x2.sbatch` (variables of sec. 2,
  then `massive.sbatch`); outputs in `ablation_2x2/<cell>` (`STREAM_OUT`). No modification to the stream scripts while
  the runs are going.
- Evaluation per cell, after the training (`afterok`), on an A100 of <host> with `--qos=<qos> --requeue`
  (short, restartable jobs): calibration (4.1), embeddings of the tests (4.2), for A and C embeddings of FLAME (4.4);
  before that, a CPU job regenerates the meshes and operators of FLAME (4.4). Summary (`v3_work/stream/eval_ablation.py`,
  CPU) after all of them: `spearman.csv`, `effects.csv`, `readings.json`, `controls.json`, `results.md` in
  `ablation_2x2/`.
- Disk: checkpoints about 0.2 GB per cell; regenerated FLAME operators about 12 GB, to be deleted after the results
  (`datasets/` is outside git). In the (public) repo only small .md, .csv, .json files: no meshes, npz, checkpoints.

## 8. Limitations declared beforehand

- **One seed per cell**: the thresholds come from ONE pair of C3F seeds (another recipe, other data) and are rough; an
  effect close to the threshold must be confirmed with a second seed.
- The node is confounded with the interaction (sec. 2).
- Dilution of the domains in B and D at equal T; the resolution of FLAME in the stream (1,787 v.) is lower than the
  others.
- c on the BFM REMESH / ICT / GNM held-out data for all cells; FR in distribution circular in c.
- Test families = samples of 3DMMs, not real data; HIFI3D and FaceScape dev have already entered model choices (dual
  rule, k, calibration), never training. No real data in this ablation.
- The rows with crop of FaceVerse do not exist in E12: they come from amendment 2 of the parametric competitors.
- The reuse of the views on 2 GPUs is high (about 20 uses per fresh view, smoke): equal by construction across the
  cells up to the speed of the producers, which is measured.

> English translation of the original protocol file experiments/runs/ablation_loss/PLAN.md; original SHA-256 cdf3450f8f82e6a9ed246cbac07e5bf9f0c1174ab30d66a1802bc57c6cd6b67f. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# Loss ablation: plan

History:
- 29 October, first version (commit <commit>): 7 arms, T4;
- 29 October evening, **revision** after the objections of the internal review and the decisions of the authors,
  before any training (only the 200-step smoke test of A2, section 2): fewer arms, random-effects analysis, xdisc with
  `cd_eval.py` also on FaceVerse, schedule based on the real capacity.

The time reference is the commit date of this file. **Everything descriptive**: no confirmatory hypothesis, no
equivalence margin, no correction for multiple comparisons. Choices made after a result must be marked as post hoc.

## 1. Arms

Common recipe = pilot S (`experiments/scaling_pilot/README.md:5-30`, real launch line in
`experiments/runs/backbone_ablation/S/node0/launch.txt`):
- 40 epochs × 1,000 steps, 5 identities × 6 views per step;
- GNM, ICT, FLAME 2023 Open (`open_core`) on the fly, no crop, expressions 0.7 × 1.5, HARD reuse cap 4;
- DiffusionNet 128 × 4, factorized head [s, u], latent 256, GT-SR + log S;
- lr 1e-4 → 1e-5 at 90%, EMA 0.999, checkpoint **e040 EMA**.

Loss of A0 (`losses_v3.loss_v2` + `factorized_v3.factorized_loss`):
L = L_S^subj + L_S^mesh + 0.5 (L_R^subj + L_R^mesh) + 0.25 L_id + L_size, scale a_m log-uniform in [0.8, 1.25].

An arm = the line of A0 plus the trainer flags in `STREAM_TRAIN_ARGS` (`experiments/runs/ablation_loss/launch.sh args <braccio>`;
definitions tested by `test_loss_arms.py`, commit <commit>):

| arm | what it removes | trainer flags | terms in the loss | wave |
|---|---|---|---|---|
| A0 | nothing | (none) | S^subj, S^mesh, 0.5 R^subj, 0.5 R^mesh, 0.25 id, size | 1 |
| A2 | L_S (subjects and meshes) | `--lambda-stress 0` | 0.5 R^subj, 0.5 R^mesh, 0.25 id, size | 1 |
| A1 | L_R (subjects and meshes) | `--lambda_rank 0` | S^subj, S^mesh, 0.25 id, size | 1 |
| A3 | L_id | `--no-use_id_loss` | S^subj, S^mesh, 0.5 R^subj, 0.5 R^mesh, size | 1 |
| A4 | L_S^mesh and L_R^mesh | `--lambda_mesh 0` | S^subj, 0.5 R^subj, 0.25 id, size | only if slots remain |

**Removed (decision of the authors of 29/10, after the objections of the internal review):**
- **A6**, a single embedding on FR: it is already covered by the control "Single FR embedding" of `supp:tab:full_fr`
  (`ctrlfr` of the Compact recipe, `c3f_runs/ctrlfr` and `ctrlfr_s2345`);
- **A5**, without scale augmentation.
Their definitions remain in `launch.sh` only because the test exercises them; they are not launched.

**Seeds:** 1234, 2345, 3456 for each arm (`STREAM_SEED`; producers `STREAM_PSEED` = 20261009 + seed for 2345 and 3456,
as in the pilot). First wave 4 arms × 3 seeds = **12 runs**; A4 another 3.

**A0 is relaunched**, the pilot S is not reused:

| criterion | pilot S (S, S_s2345, S_s3456) | new arms |
|---|---|---|
| seeds | 1234, 2345, 3456 | the same |
| GPU | S and S_s2345 A10 only; S_s3456 A10 then T4 | T4 only |
| code | frozen copy `backbone_ablation/code`, commit <commit> | copy `ablation_loss/code`, commit <commit> |
| data | same recipe, different realization: producers reseeded at every segment (S: 25 segments) | same |

Pilot S remains a reproducibility check, descriptive (A0 against S of the same seed), outside the comparisons.

## 2. Hardware and launch

- **GPU: T4** for all trainings (`--gpus-per-node=t4:1`), QoS normal, 16 CPUs, **48G**, producers CPU ONLY (12
  processes).
- Common frozen code `experiments/runs/ablation_loss/code` (commit <commit>). The copy is marked "+modifications" because of
  untracked files from other sessions, none in the training path. Among them is
  `v3_work/stream/tests/test_final_run.py`, a test.
- **Smoke test before the wave:** A2, 200 steps on T4, online eval and watchdog (`launch.sh smoke A2`), same copy.
- Launch: `experiments/runs/ablation_loss/launch.sh run all` = A0, A2, A1, A3 in this order, seed within arm. A4
  (`launch.sh run A4`) only if slots remain.
- `ABL_TIME` 30 h: complete runs on T4 measured at 20.3-25.8 h.
- A run that changes GPU type is excluded from the comparisons (section 6).
- The dev embeddings of all runs go on a single GPU type; the scoring runs on CPU.

**Real capacity** (29/10, 20:50 UTC; `scontrol show node`). The constraint is the memory per node for jobs of 48G + 16
CPUs:

| type | slots of 48G/16 CPUs now | why |
|---|---|---|
| T4 | 4 | two nodes with enough free memory; two more with slightly less |
| A10 | 2 (one free GPU on each of two nodes) | memory limits the other nodes |
| L40S, A40 (<partition>), A100 | 0 | all GPUs allocated |
| V100 | 0 | free GPUs but no free CPUs; and 3.65 s/step |
| L4 | 0 | speed not measured |
| A40 (other partition) | not considered | node reserved for a queued job |

No type has more slots at the same speed: **we stay on T4**.

**Option not adopted:** the memory peak measured in the 9 DiffusionNet runs of the pilot ranges from 24.8 to 32.8 GB
(`node0/mem.csv`, cgroup of the job, ring of 10.1 GB included). With 38G two more T4 nodes would be added (6 slots), but
leaving only 5 GB of margin. It stays at 48G, as decided.

## 3. Cost and schedule (measured from the logs of the pilots, `cost_probe.py` → `cost_probe_bb.json`, `cost_probe_sp.json`)

| GPU | steps measured | median s/step | wall s/step | h per 40k run |
|---|---|---|---|---|
| T4 | 270,592 | 1.75 | 2.28 | 19.4-25.3 |
| A10 | 543,792 | 1.97 | 2.32 | 21.9-25.8 |
| V100 (slow CPUs) | 108,036 | 3.65 | 3.95 | 40.6-43.9 |

- First wave, 12 runs on T4: **233-304 GPU-h**. A4: another 58-76.
- Evaluation: ≤ 1 GPU-h per run for embedding and c (24-53 min on V100), plus the scores on CPU.

**Schedule.**
- Cap: 12 GPUs in normal. One is used (V100, timing measurement). The DGCNN-Open chain runs on CPU.
- The 12 runs are queued together; they start as T4 slots of 48G free up.
- **With today's 4 slots:** 3 waves of ~24-27 h (20-26 h plus start-up and queue), with launch on the night of 29/10:
  - trainings finished on **2/11 between morning and evening**;
  - evaluations, once the wrappers are ready (section 7), on **3/11**.
- **With 6-8 slots** (jobs of others on the T4s that finish): 2 waves, trainings finished on **31/10-1/11**.
- A4 starts only if there are slots at the end of the first wave, hence after 2/11.

## 4. Metrics (all on the e040 EMA checkpoint)

**Dev, nocrop set of Tab. main.**
- Pairs of different identities in different discretizations, no crop, inside the mask of the matrix
  (`experiments/scaling_pilot/dev_eval.py score`).
- Domains: HIFI3D, FaceScape dev, FaceVerse with expressions; neutral FaceVerse as secondary.
- **FR Spearman** with calibrated d_F (`form_cal`).
- **SR Spearman** with d_P (`shape`).
- **MdAE in mm against FR**: median of |d_F,cal − FR| on the same pairs.
- Replicates: 1000 per-subject bootstrap replicates with the seeds of the matrix (HIFI3D 990708, FaceScape 796786,
  FaceVerse 271049), the same for all runs.

**Cross-discretization: `experiments/cross_discretization/cd_eval.py` in place of `ivs.py`**, from the dev embeddings above, on
the same replicates (rows, mask and replicates of `fm_eval`):
- **Δ** = FR Spearman (cal. d_F) "different variants − same variant", pooled reading as in `tab:xdisc`. The cells are
  secondary;
- invariance **AUC** (same identity in two variants closer than different identities, minimum over the pairs of
  variants), the second column of `tab:xdisc`. It replaces the ρ_rank of `ivs.py`, which is dropped together with
  `ivs.py`;
- domains: **HIFI3D, FaceScape, FaceVerse** with expressions (neutral FaceVerse secondary).

Ava-256 and FaMoS are not used.

## 5. Analysis

**Primary: random effects, as in the backbone ablation** (`experiments/backbone_ablation/bb_delta.py`, PLAN_v2 sec. 5).

For arm k ∈ {A1, A2, A3, A4}, reference A0, cell c (metric × domain) and seed s:
- δ_s = m_c(A_k, s) − m_c(A0, s), on the SAME per-subject replicates δ_s[b];
- model δ_s = Δ + C + E_s: C is the sampling of the subjects common to the seeds, E_s the part due to the seed;
- Δ̂ = mean of the δ_s;
- s_p² = variance of E pooled over the arms and cells of the call;
- c² = mean of the covariances between different seeds of the replicates;
- SE² = s_p²/n + c²;
- **95% t CI** with df = Σ_arms (n_a − 1). It is descriptive: no margin and no verdict. `bb_delta.py` uses 90% for the
  equivalence rule of the backbone; here the level is 0.95.

The between-seed variability thus enters the CI.

**Secondary, labelled "conditional on the models"**: mean of the δ_s over the seeds, 95% percentile CI over the 1000
per-subject replicates. It ignores the between-seed variability.

The single seeds are also reported, each with its per-subject 95% CI. Same procedure for FR/SR Spearman, MdAE, Δ and
AUC (the latter without replicates: per seed and mean).

A CI that excludes 0 is reported as such, without talking of a "demonstrated effect". No selection of cells, epochs or
seeds after the results: e040, all cells, all seeds.

## 6. Failure criteria (fixed now)

**Failed run:**
- no `epoch040_ema.pth` (40,000 steps);
- or a non-finite loss in any step (`steps.jsonl`: `nonfinite` > 0 or non-numeric loss);
- or non-finite e040 embeddings in the evaluation;
- or a segment on a GPU type other than T4 (`node0/node.log`).

**Procedure:**
- an interrupted run (TIMEOUT, node) restarts once from `last.pth` on the same GPU type (`SP_CONTINUE=1`);
- if it fails again, the arm is reported with the remaining seeds (n declared) and the failure is written down;
- no substitute seed, no imputation;
- an arm with all seeds failed (for example collapse of A2 to a constant d): "failed" in the table, with the cause.

## 7. Evaluation: ready, to be launched at the end of the training

`experiments/runs/ablation_loss/eval.sh all` (afterok chain, <qos> with requeue):
- per run: embedding + c (`dev_eval.sbatch`, T4) and score (CPU);
- then `abl_eval.py xd`: MdAE (definition and weights of `mm_agreement/ma.py`), Δ and AUC (`cd_eval`, also FaceVerse)
  on the same replicates;
- then `abl_eval.py delta`: random effects at 95% (primary) and CI conditional on the models (secondary), plus the
  single seeds.

The primary uses `bb_delta.stats_of` per family (Spearman, MdAE, Δ), with s_p² pooled within the family.

Shakedown on the runs of pilot S and S_identity, e040 (job 1129763, CPU, 12 min). Outputs in `shakedown/`.
- Compact s1 of the matrix recomputed here against the published outputs, on the 4 domains:
  - MdAE against `posthoc/mm_agreement`: deviation ≤ 6e-15;
  - Δ (pooled and cells) against `cross_discretization/cost.csv`: deviation ≤ 1.1e-16;
  - AUC against `invariance.csv`: deviation ≤ 1.1e-16.
- For the 6 runs:
  - nocrop rows equal to `score_e040.csv`;
  - Spearman (point and CI) equal to `score_e040.csv`, deviation ≤ 8e-17.

## 8. Log of the deviations

**30/10, 11:15 UTC. Continuations of the trainings (resumes foreseen by sec. 6, no change of recipe).**

An internal review flagged the risk of exceeding the 30 h limit. Check with `steps.jsonl` + sacct: mean s/step from
the start of the trainer and projected hours for 40,000 steps.

| run | s/step | projected hours | risk |
|---|---|---|---|
| A3_s2345 | 3.06 | 34.0 | exceeds the limit: TIMEOUT on 31/10 at 03:11 UTC, around step 35,200 |
| A3_s3456 | 2.63 | 29.2 | would finish around 04:15 UTC, deadline 04:59 UTC |
| A3 | | 28.9 | margin ~1 h |
| A0 | | 28.6 | margin ~1 h |
| A0_s3456 | | 28.5 | margin ~1 h |
| all the others | | 19.1-27.3 | |

What was done:
- `scontrol update TimeLimit` is not allowed to the user ("Access/permission denied").
- For ALL 12 runs: continuation `launch.sh continue <run> <job>` (jobs 1130609-1130620):
  - same launch line, same frozen code, same seeds and flags;
  - T4, QoS normal, 12 h;
  - `--dependency=afternotok:<job>` instead of afterany: it starts only if the original job ends in TIMEOUT or error,
    and does not restart a run that is already complete. The continuations of the completed runs stay
    `DependencyNeverSatisfied` and **must be cancelled by hand** (`scancel`).
- The continuation resumes from `last.pth`. Only the periodic checkpoint counts, every 20 min: the save on SIGTERM is
  not guaranteed at TIMEOUT. At most ~20 min of steps are therefore lost, and they are redone.
- The ring restarts with producers with new seeds (segment + 1), as in every resume of the pilot: the data after the
  resume are fresh.

It is the "resume once" of sec. 6, per run. A second interruption = failed run.

Check before the TIMEOUT: `FORMA_CHECK_RESUME_ONLY=1` with the `launch.txt` of each run, on a CPU node outside the T4s.
All 12 find the run dir and `last.pth` (steps 16,422-29,000 at 11:00-11:16 UTC).

**30/10/2026, amendment to the evaluation (sec. 5-7), before any evaluation of the arms.**

Reason: the objections of an internal review on the chain of `eval.sh` (commit <commit>), after a dry run on
A0_s2345 alone. Rules decided without seeing results: no comparison between arms has been computed. The numbers of the
dry run (A0_s2345 alone) are not used.

- **Seeds per arm.** Each arm enters with the seeds of its valid runs (`eval.sh` passes them arm by arm;
  `abl_eval.py delta` removes the runs that fail the criteria of sec. 6). The arm is paired with A0 **only on the seeds
  present in both**, and n is declared per arm.
- **Missing A0 seed.** If A0 fails for a seed, that seed drops out of all comparisons that involve it. No substitution,
  no imputation.
- **Non-finite cells.** A cell (arm × family × domain × reading) with a non-finite estimate in a seed, for example an
  undefined Spearman from a collapse, leaves the pool of s_p² and the df. Its row stays with the cause, in the .md and
  in the .json. An arm without valid seeds leaves entirely, as "failed" with the cause (sec. 6).
- **A4 separate.** The final `delta` call is a single one, with A0, A1, A2 and A3. A4, if present, has a separate call
  (`eval.sh a4`, output `delta_A4_e040`), so that the CIs of A1-A3 do not depend on when the evaluation is launched.
- **Criteria of sec. 6, how they are applied** (`abl_eval.py`, `train_failures` and `xd`):
  - (a) `nonfinite` of `steps.jsonl` is the number of steps of rank 0 with a non-finite total loss since the previous
    line (`train_v3.step_jsonl`; the optimizer takes the step anyway). The run fails if any line has `nonfinite` > 0 or
    a non-numeric loss, including the steps redone after a resume;
  - (b) non-finite e040 embeddings, or nocrop rows different from the expected ones (HIFI3D 98,224, FaceScape 88,724,
    FaceVerse 99,000, neutral FaceVerse 99,000): the run fails with the cause, instead of losing the rows without saying
    so;
  - (c) every start line of `node0/node.log` must say Tesla T4;
  - (d) `segments.log` with more than 2 lines (more than one resume, also from requeue) = failed run (line 215 of the
    original file).
- **Blocking checks** in `abl_eval.py xd`: nocrop rows and Spearman (point and CI) equal to `score_e040.csv`, and the
  column of Compact s1 against the published outputs, with tolerance 1e-12. If a check does not pass, the evaluation
  stops.
- **Outputs.** Δ "cells" as a secondary family of its own, with its own pool. The .md carries commit and date. The .tex
  lines of the appendix contain only numbers.

**30/10/2026, second addition (decision of the lead author after the second round of the internal review, before
any evaluation of the arms).** The torchrun restarts within the same job (`massive_node.sh`, `STREAM_ATTEMPTS`) also
count as resumes. The resumes of a run are the lines of `segments.log` minus 1, plus the lines "torchrun attempt N"
("torchrun attempt N") with N ≥ 1 in `node0/node.log`. More than one resume = failed run (line 215 of the original
file). Moreover, a run without `epoch040_ema.pth` stays in the .md and in the .json with the cause: `delta` always
receives seeds 1234, 2345 and 3456. `eval.sh all|a4` does not start while a training job of the arms is in the queue,
including the continuations in DependencyNeverSatisfied (lines 208-209 of the original file).

> English translation of the original protocol file experiments/backbone_ablation/PLAN_v2.md; original SHA-256 61dcead71f87cdde3e507ab1efef245e6f62a4a38f35e62d1a5be91b0c1fd80a. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# Backbone ablation v2: analysis plan (revised on 24 October, before any result of the new arms)

**The analysis was defined after inspecting the intermediate results of the six initial runs, including the stability
across discretizations; those comparisons are exploratory. The plan was frozen before the inspection of the new arms
and seeds.**

History:
- 23 October: first version;
- 24 October: revision with the single list of corrections from two internal reviews, both with blocking objections.

The time reference is the commit date of this file. **It is not a confirmatory preregistration.** Choices made after a
result must be marked as post hoc.

**Runs already observed and new replicates** (part B: entirely exploratory).
- **Already observed:** the 6 v1 runs of part B (S, S_s2345, dgcnn, dgcnn_s2345, pointnet, pointnet_s2345). Dev was seen
  at e008/e012, ct and ivs at e008 (section 9).
- **New replicates:** all the other runs.
- The two observed S runs remain the reference of part B. Their e040 has not been seen yet.

## 1. Thesis (restricted) and primary arms

**Thesis tested.** With the same recipe, the FR/SR accuracy of an encoder without operators is equivalent within δ to
that of DiffusionNet.
- Accuracy = Spearman of the declared readings.
- Primary cells, section 4: 3 domains × 2 readings.

**Decisions of the lead author (24 October, before any result).**
- δ = 0.05.
- **Part A (FORMA-Compact recipe) = CONFIRMATORY for the thesis**: N = 6 seeds for the primary arms and for the
  relaunched DiffusionNet.
- **Part B (pilot S) = EXPLORATORY/DESCRIPTIVE**: 3 seeds, estimates with 90% CI without an equivalence verdict. It
  serves to understand which component of DiffusionNet matters, not to support the thesis.

**Primary arms, fixed now:** `pointnet_pure` and `dgcnn_pure`, the two without operators.
- The thesis holds only if **BOTH** are equivalent in ALL 6 primary cells of part A: intersection-union, no "at least
  one".
- The conclusions of the paper are also preserved (preservation criterion, sec. 5).
- Part B is reported alongside, as an estimate.

**Descriptive:**
- `dgcnn` and `pointnet` with the smooth weights (2 seeds);
- the component arms of part B (section 3);
- ranking stability, cross-discretization and cross-template invariance. They are reported as estimates with 90% CI and
  are **excluded from the thesis post hoc**, after seeing the numbers at e008, where DiffusionNet is better: ranking
  stability 0.985-0.992 against 0.965-0.975.

## 2. Part A: FORMA-Compact recipe

FORMA-Compact recipe (`paper/appendix_training/training_recipe.md`): train_v3 on C3F, 21,096 steps, constant lr 1e-4,
EMA 0.999, BFM size mask, checkpoint **e072 EMA**.
- **Single hardware for all arms**: V100s of <host> (no TF32), operator store on the local RAID `/raid`
  (`launch_v2.sh compact`).
- <host> is not usable: 403 A100 jobs of another privileged user are queued at the same priority.
- Code frozen in `experiments/runs/backbone_ablation/code_c3f` (commit <commit>). `train_body.sh` checks it at every start and
  restart and writes its version in the log.

| arm (`FORMA_V3_ARM`) | role | encoder | parameters | seeds |
|---|---|---|---|---|
| `factorizeddnrerun` | **primary reference** | DiffusionNet, the FORMA-Compact recipe with a new name (never in the run dir of the paper) | 724,481 | 6: 1234, 2345, 3456, 4567, 5678, 6789 |
| `factorizedpointnetpure` | **primary** | PointNet 328, no operator | 723,385 | 6: 1234 … 6789 |
| `factorizeddgcnnpure` | **primary** | DGCNN 428, no operator | 726,453 | 6: 1234 … 6789 |
| `factorizedpointnet` | descriptive | PointNet 328, smooth weights | 723,385 | 1234, 2345 |
| `factorizeddgcnn` | descriptive | DGCNN 428, smooth weights | 726,453 | 1234, 2345 |
| FORMA-Compact s1234, s2345 of the paper | secondary, descriptive | DiffusionNet on A100 with TF32, code <commit>, another store | 724,481 | 1234, 2345 |

**Comparisons.**
- **Primary:** encoder − relaunched DiffusionNet OF THE SAME SEED on the same hardware (`bb_compact.py`, `tipo` =
  `encoder`).
- Descriptive only:
  - encoder − Compact of the paper (`encoder_vs_paper`);
  - relaunched − Compact of the paper (`rerun_vs_paper`: effect of hardware, TF32 and store).

**Checks.**
- `test_compact_launch.sh`: the launch line of `factorized` is EXACTLY that of the paper. The other arms change only the
  run root, `--backbone` and `--width` and the path of the frozen code.
- `test_backbone.py` [10]: run dirs of the paper found again.

**Evaluation: the scripts of the paper, as they are** (`bb_compact.py`, registration as Full and Open in
`me_matrix.py`):
- `fm_eval` matrix (HIFI3D, FaceScape dev, FaceVerse, neutral FaceVerse, FaMoS TEST);
- identical c (`calib_ckpt.sbatch`: `fact_calib.calib_one`, 297,000 pairs);
- `cd_eval`, `rs`, `ct_ckpt`, NoW, cost per mesh (`cc.py points`).

Check of the registration (`--alias`):
- job 1118240: identical columns, 372 null deltas, 23,236 rows equal to `full_matrix/spearman.csv`;
- job 1118373: the same with the replicates and `bb_delta.py`.

Ava-256 out. FaMoS TEST and NoW are evaluated once, on the fixed checkpoint.

## 3. Part B: pilot S recipe

Recipe of `README.md` (pilot S, 40,000 steps, lr 1e-4 → 1e-5 at 90%, EMA 0.999, producers CPU ONLY, 16 CPUs, 48G),
checkpoint **e040 EMA**.
- **A10 only** for the primary runs. No continuations on other GPUs: if a run changes GPU type, its cells become
  descriptive (written now).
- Frozen code:
  - new arms: `code_v2` (commit <commit>);
  - S, dgcnn, pointnet: `code` (<commit>), like their seeds 1 and 2. The path of S is unchanged between the two copies:
    `test_backbone.py` [1] and `test_launch_env.sh`.

| arm | role | encoder | parameters | seeds |
|---|---|---|---|---|
| `S` | reference | DiffusionNet 128 × 4 | 724,481 | 1234, 2345 (already observed up to e012), 3456 |
| `pointnet_pure` | encoder without operators | PointNet 328, no operator | 723,385 | 1234, 2345, 3456 |
| `dgcnn_pure` | encoder without operators | DGCNN 428, no operator | 726,453 | 1234, 2345, 3456 |
| `dgcnn`, `pointnet` | smooth weights | smooth weights | 726,453 / 723,385 | 1234, 2345 (already observed), 3456 |
| `S_nodiff` | component | DiffusionNet, diffusion time fixed at t = 0 | 723,969 | 3 (1234, 2345, 3456) |
| `S_identity` | component | DiffusionNet, x_diffuse = x | 723,969 | 3 |
| `S_nograd` | component | DiffusionNet without gradient features | 527,873 | 3 |

**Definitions.**
- **`_pure`** (both parts). No eigenvectors or mass in the model, in the sampling or in the pooling.
  - Sampling: 2048 points with triangles ∝ true area of the input mesh.
  - Pooling: uniform over the points.
  - Centre: true-area barycentre of the CLEAN mesh, before the noise. `StepEmbedder` removes it (`centered=True`). In
    this way translation and rotation of the training noise stay as in the other arms, and the data path's centre with
    the smooth weights cancels out.
  - Checks (`test_backbone.py` [7], [11], [12]):
    - identical output with permuted, zeroed or absent operators, also from `StepEmbedder` on a dataset with only
      `verts` and `faces`;
    - the translation noise remains: the output changes with respect to the one without noise;
    - a translated input gives the same output with the same generator (|ΔZ| ≤ 1.1e-6).
  - **Declared limitation:** the encoder sees 2048 samples of the surface, not all vertices.
- **`S_nodiff`.** "The learned time does not matter": in the spectral `LearnedTimeDiffusion` t = 0 fixed, i.e. **Φ Φᵀ M x
  on the 128 eigenvectors**. The projection on the truncated spectrum remains, it is not the identity
  (`SpectralProjection`, test [8]).
- **`S_identity`.** "The spectral projection does not matter": x_diffuse = x. The gradients are computed on x
  (`IdentityDiffusion`, test [8]).
- **`S_nograd`.** `with_gradient_features=False` at fixed width: −196,608 parameters.
  - **The removal is confounded with capacity.** An arm with matched parameters is not required and is not done.
  - An effect of S_nograd does not distinguish "the gradient features are needed" from "more parameters are needed".

## 4. Metrics

**Primary, 6 cells per part**: FR with calibrated d_F (`form_cal`) and SR with d_P (`shape`), nocrop set, declared
readings, on HIFI3D, FaceScape dev and FaceVerse with expressions.
- Part A: from the matrix of the paper (`replicas_<dominio>.npz` of `bb_compact.py matrix`).
- Part B: from `dev_eval.py score` (`score_e040.npz`).

**Secondary (descriptive, estimates with 90% CI):**
- neutral FaceVerse; FaMoS (part A: very wide CI);
- d_F with c = 1;
- ranking stability and cross-discretization Δ (part A `cd_eval` and `rs`; part B `ivs.py`);
- cross-template (`ct_ckpt`, common and full variants);
- NoW and cost per mesh (part A);
- intermediate checkpoints;
- data reuse.

## 5. Inference (`bb_delta.py`)

For an arm X, the reference R (same part) and a cell c:
- δ_s = ρ(X_s) − ρ(R_s), paired by seed;
- on the SAME per-subject replicates b (1000, seeds of the matrix, the same for all runs) one has δ_s[b].

**Random-effects model** (subjects + seeds): δ_s = Δ + C + E_s.
- C is the sampling of the subjects common to all seeds; E_s is the seed-specific part (seed of the two runs plus
  non-common sampling).
- Δ̂ = mean of the δ_s.
- s_p² = variance of E **pooled over the arms and cells of the part**.
- c² = mean of the covariances between different seeds of the replicates (≥ 0).
- SE² = s_p²/n + c².
- **90% t CI** with df = Σ_arms (n_a − 1). The cells do not count in the df because they are correlated.
- No percentile bootstrap over the seeds.

**Outcomes per cell:**
- **equivalent**: the whole 90% CI lies in [−δ, +δ], i.e. TOST at α = 0.05;
- **different beyond the margin**: the whole 90% CI lies above +δ or below −δ;
- **inconclusive** in every other case. It is a possible and declared outcome.

**Outcomes per arm and for the thesis:**
- interchangeable arm = equivalent in ALL primary cells;
- thesis = BOTH primary arms interchangeable in part A (confirmatory). Part B (exploratory) reports only estimates and 90% CIs (`bb_delta.py dev`: "descriptive"), without a verdict.

The descriptive and component arms receive the same estimate and the same CI, read without a verdict on the thesis.

**Preservation criterion (part A, `--conserve`).** For each primary cell a non-oracle competitor is fixed now: the best
by Spearman in the matrix of the paper for Compact s1234 and s2345 and, for HIFI3D FR, also FLAME 2023 vB identity mesh
(`flame2023_vb_fr`), the comparison discussed in the text:

| cell | competitor | Compact s1234 − competitor | Compact s2345 − competitor |
|---|---|---|---|
| HIFI3D FR | `flame2023_vb_comp` (0.712) | +0.037 [−0.002, +0.075] | +0.019 [−0.019, +0.057] |
| HIFI3D FR | `flame2023_vb_fr` (0.686) | +0.063 [+0.023, +0.101] | (from `bb_delta.py`) |
| HIFI3D SR | REALY (0.715) | −0.093 [−0.182, −0.013] | −0.102 [−0.193, −0.014] |
| FaceScape FR | GNM fit vB comp (0.800) | −0.139 [−0.194, −0.090] | −0.131 [−0.184, −0.086] |
| FaceScape SR | GNM fit vB SR (0.854) | −0.107 [−0.155, −0.065] | −0.101 [−0.148, −0.058] |
| FaceVerse FR | GNM fit vB comp (0.338) | −0.036 [−0.105, +0.045] | −0.020 [−0.084, +0.053] |
| FaceVerse SR | GNM fit vB SR (0.327) | −0.041 [−0.112, +0.033] | −0.014 [−0.085, +0.058] |

The CIs of the table are per-seed 95% CIs, from the `deltas.csv` of the paper.

Rule (decision of the lead author): with the procedure above, the class of the 90% CI of (arm − competitor) must be that
of the **RELAUNCHED DiffusionNet with 6 seeds** (`factorizeddnrerun`, same hardware), for each cell. The Compact of the
paper with 2 seeds stays descriptive: with 2 seeds the CIs are too wide. The classes are > 0, < 0 or "contains 0". If a
class does not coincide, the conclusion is not preserved for that arm, and this is reported even if the cell is
equivalent within δ (`bb_delta.py matrix --ref factorizeddnrerun --conserve`).

## 6. Margin δ and number of seeds

**The gaps that the paper interprets** (nocrop, declared readings):

| comparison | gaps |
|---|---|
| Compact − best competitor (table above) | interpreted as differences (95% CI without 0): −0.093 … −0.139 and +0.063 (vs FLAME 2023 vB fr); not distinguishable from 0: +0.019 … +0.037 (HIFI3D FR) and −0.014 … −0.041 (FaceVerse) |
| between FORMA models (Open − Compact, Full − Compact; cal. d_F and d_P) | "comparable": +0.011, +0.014 (Open, HIFI3D and FaceScape FR), −0.020 (Open, FaceScape SR); differences (95% CI without 0): −0.054 (Open, HIFI3D SR), −0.111 … −0.133 (Open, FaceVerse), +0.15 … +0.25 (Full, HIFI3D and FaceScape), −0.079 … −0.123 (Full, FaceVerse) |
| between seeds of the same model | 0.000-0.041 (median ~0.012; table below) |

| |Δρ| between two seeds of the same arm | FR HIFI3D | FR FaceScape | FR FaceVerse | SR HIFI3D | SR FaceScape | SR FaceVerse |
|---|---|---|---|---|---|---|
| bb S − S_s2345, e012 | 0.000 | 0.041 | 0.001 | 0.015 | 0.021 | 0.002 |
| pilot S (A10) − S_s2345 (V100), e040 | 0.024 | 0.020 | 0.009 | 0.001 | 0.012 | 0.002 |
| FORMA-Compact s1234 − s2345 | 0.018 | 0.008 | 0.015 | 0.009 | 0.006 | 0.027 |

**δ = 0.05** (FIXED by the lead author on 24 October, before any result).
- It is smaller than every gap that the paper interprets as a difference: the minimum is 0.054 (Open − Compact, HIFI3D
  SR); then 0.063 (vs FLAME 2023 vB fr) and ≥ 0.093 for the others.
- It is larger than the variability between seeds of the same model (≤ 0.041) and than the differences between models
  that the paper treats as comparable (≤ 0.020).
- **Correction** of the sentence of the first version ("δ is smaller than every gap"): it was false. Some gaps of the
  paper (+0.019 … +0.037 on HIFI3D FR, −0.014 … −0.041 on FaceVerse) are below δ. Those conclusions are not protected
  by δ: they are protected by the **preservation criterion** of section 5.
- **δ = 0.03** (first version) is below the resolution of any reasonable number of seeds (below).

**Number of seeds N for the primary arms and the reference: simulation of the complete procedure** (`bb_seedsim.py`,
`seedsim.csv`, 20,000 repetitions).

Parameters from the runs already observed:
- σ_run = 0.0118 (18 pairs of seeds from the table above);
- subject term 0.0177 with correlation between seeds 0.12 (dev replicates of dgcnn − S at e012).

Procedure: that of section 5, 2 primary arms × 6 cells. Reported: the joint power with Δ = 0 (thesis demonstrated for
BOTH arms in ALL cells) and the error at the boundary (Δ = δ in one cell):

| δ | N | P(cell eq., Δ=0) | P(thesis, Δ=0), indep. – corr. cells | error at the boundary: cell / arm |
|---|---|---|---|---|
| 0.03 | 5 | 0.45 | 0.001 – 0.25 | 0.032 / 0.001 |
| 0.03 | 10 | 0.83 | 0.12 – 0.69 | 0.043 / 0.019 |
| 0.03 | 20 | 0.96 | 0.59 – 0.92 | 0.045 / 0.035 |
| 0.04 | 6 | 0.91 | 0.33 – 0.82 | 0.035 / 0.022 |
| 0.04 | 10 | 0.98 | 0.83 – 0.97 | 0.041 / 0.038 |
| 0.05 | 3 | 0.77 | 0.09 – 0.61 | 0.020 / 0.009 |
| 0.05 | 5 | 0.97 | 0.73 – 0.94 | 0.030 / 0.028 |
| **0.05** | **6** | **0.99** | **0.88 – 0.98** | **0.036 / 0.034** |
| 0.05 | 8 | 1.00 | 0.98 – 1.00 | 0.041 / 0.040 |

The error at the boundary is ≤ 0.05 everywhere.

**Decided (lead author, 24 October): δ = 0.05 and N = 6 seeds** (1234, 2345, 3456, 4567, 5678, 6789) in part A, for
`factorizedpointnetpure`, `factorizeddgcnnpure` and `factorizeddnrerun`.
- Simulated joint power: 0.88-0.98.
- Error at the boundary: 0.036 per cell, 0.034 per arm.
- `factorizeddgcnn` and `factorizedpointnet` stay descriptive with 2 seeds.
- Part B: 3 seeds, exploratory, no additional seed. The simulation does not apply because part B has no verdict.
- Cost of the additional seeds: 12 runs of ~8-10 h on V100 plus the evaluations.

## 7. Arms and seeds launched (24 October)

**Part A, <host>.**
- Store: 1118256.
- Training for (seed 1234, seed 2345); for each one, the eval and the c are in the two following ids:
  - pointnet_pure 1118257 / 1118260;
  - dgcnn_pure 1118263 / 1118266;
  - pointnet 1118269 / 1118272;
  - dgcnn 1118275 / 1118278;
  - rerun 1118294 / 1118297.
- Cleanup of the store: 1118300, `afterany` on all of them.
- Seeds 3456-6789 of the three confirmatory arms: `launch_v2.sh compact-arms` with `BB_C_SEEDS`, same frozen copy
  `code_c3f`.
  - The specs `spec_s3456` … `spec_s6789.json` are `spec.json` with `block_seed`, as in `prepare_fr.sbatch`. Recipe
    checked equal to `spec_s2345.json`.
  - The cleanup of the store must be redone in `afterany` on ALL jobs, including the new ones (job ids in `README.md`).

**Part B** (exploratory, authorized by the authors).
- Smoke tests 1118381-85 (from the copy `code_v2`).
- Runs after the smoke tests, A10 only:
  - 3 seeds (1234, 2345, 3456) for pointnet_pure, dgcnn_pure, S_nodiff, S_identity, S_nograd;
  - seed 3456 for S, dgcnn, pointnet (`launch_v2.sh pilot`).

## 8. Resources

- **Part A:** V100 with the store on `/raid`.
  - Store ~12-18 h (32 CPUs) plus the wait for the CPUs.
  - Training ~8-10 h each; evaluations ≤ 10 h on L40S.
  - The store (~0.5 TB) is deleted by job 1118300 after all the jobs of part A.
  - **Caution:** if seeds are added, the cleanup must be redone (`launch_v2.sh clean`) AFTER launching them, otherwise
    the store disappears earlier.
- **Part B:** A10, ~22-24 h per run, 2-3 days of wall time; 3 seeds.

## 9. Already seen before this plan (transparency)

- dev at e012: S, S_s2345, dgcnn, dgcnn_s2345. dev at e008: pointnet.
- ct and ivs at e008: the 6 v1 runs, including the stability across discretizations where DiffusionNet is better.
- Tiny learned diffusion times (`dn_times`). It is the origin of S_nodiff and S_identity.
- For planning: scale pilots and matrix of the paper (σ_seed, gaps).
- Tests of `bb_delta.py` on real data: S − S and dgcnn − S at e012 (v1 arms). Output in
  `experiments/scratch/bb_v2/delta_dev_e012_alias.csv`, from the previous version of the script.
- The replicates of the same pairs for the subject term of the simulation: job 1118289 and following.

## 10. Proposal C (not implemented): fourth encoder

**Architecture.** Transformer on points, pre-norm:
- 3 blocks `nn.TransformerEncoderLayer(d 128, 4 teste, FFN 512, norm_first)` on the 2048 points of the pure arms;
- width chosen for ~0.72 M parameters.

**Cost:** ~30 lines in `point_v3.py`; N seeds in each part.

**Risk:** the per-point LayerNorm might attenuate the size (visible in `size_mape` in the smoke test).

To be implemented only after the go-ahead.

# FaMoS: post hoc linear calibration for expression invariance — rules (written BEFORE the numbers)

Question (authors, 15 October): on the FaMoS identity recognition (`external_famos_id`) ours is below ICP + Chamfer
in mm and NoW metrical, and `famos_domain` attributes 87-91% of the AUC gap to the very expressive pairs: u moves
with the expression. Is a LINEAR calibration, estimated on other people with several expressions each (WCCN, LDA: classic
in biometric verification), enough to remove the dependence on the expression and close the gap?

Code: `experiments/famos_calib/fcal.py` and `fcal.sbatch` (commit and sha256 in the message of the commit of this file). The
implementations of the preparation, of ours, of ICP / NoW and of the metrics are those of `external_famos_id`,
`robustness_hyperparameters` and `famos_domain`, imported.

## 0. Label: POST HOC and DESCRIPTIVE

FaMoS TEST has already been seen: all the numbers of `external_famos_id`, `famos_domain` (expression strata) and
`robustness_hyperparameters` (the configurations of ICP and NoW on FaMoS TEST) are known to the writer. The question itself arises
from those numbers. So everything that follows is **post hoc and descriptive**: no confirmatory test, no p-value; the
unfavourable results are reported in the same table. NOTHING is chosen on FaMoS TEST: every choice (hyperparameters,
dimension, configuration of the competitors, primary variant) is made on the calibration subjects only.

Status at the commit of this file:
- **computed**: the selection of the calibration subjects and frames (`selection.json`; 73 subjects) and their
  preparation (patches, landmarks, operators), in progress or finished, without any distance;
- **not existing**: calibration latents, calibration distances of the competitors, choices, calibrated metrics.

## 1. Calibration data

- **Only FaMoS TRAIN subjects** (`experiments/famos/split.json`, 80), **never the 15 of TEST** (check in `select`).
- **What is on disk** (verified): the raw TRAIN scans are NOT there (deleted for the disk quota, and in any case the
  TEMPEH release has raw scans only for the 15 of TEST). The subsampled **FaMoS TRAIN registrations** are there
  (`datasets/FAMOS/train/<subject>.npz`: 1 frame in 10 per sequence, meshes in FLAME topology, mm, with the reference
  neutral `V_neutral`). Those are used. No download; no FLAME model (neither 2020 nor 2023) and no
  FLAME landmark embedding: the registrations are treated as any mesh.
- **Domain difference, declared**: in calibration registered surfaces (smooth, closed, without holes or acquisition
  noise), at test raw scans. A Sigma_w estimated on the registrations may not transfer to the raw scans.
  In addition: pool of the frames from the subsampled registrations (at test: from the frames with a scan).
- **Sequences**: the 10 of `external_famos_id` (bareteeth, blow_cheeks, disgust, fear, happiness, kissing, mouth_down,
  rolling_lips, surprise, wrinkle_nose). TRAIN subjects without one of them among the registrations: **excluded** (7: 007,
  023, 028, 036, 041, 065, 069). 73 subjects remain, 730 meshes.
- **Frame**: the rule of the test. Pool per (subject, sequence) = gallery (frame with minimum `expr_mm` of the
  subject, if it falls in the sequence), peak (maximum `expr_mm` of the sequence), nearneutral (minimum, gallery and peak
  excluded), with `expr_mm` of `famos_test_view.select` (unified GT against `V_neutral`, Procrustes); choice =
  `ei.pick_frame` (`rng([20261013, number of the subject, crc32(sequence)])`).
- **Folds**: subjects with all the patches, `rng(20261015).permutation`, 5 blocks (`np.array_split`; `folds.json`). A
  mesh whose preparation fails removes its subject (declared in `prep_calib.json`).

## 2. Preparation (identical to `ei.py`)

Frontal render (`pr_noise.render_mesh`), 68 insightface landmarks `1k3d68` (`pr_noise_detect.py --dir`, run in
blocks in parallel and stitched back: same model and same images), back-projection `ei.backproject` with `front_only`,
`famos_test_view.canonical_patch` (similarity on T7, crop `compute_mask`, cleaning, `bfs_orient`, 5215 triangles),
back to mm, canonical frame; NoW landmarks detected again on the patch (`ei._lmk_task`). Ours: areanorm operators
k_eig 128 **on CPU** (the same path as `ei.sbatch`; the GPU one of E10 is not needed: it costs ~1.5 core-s per mesh and here
there are 730 meshes), scale table in mm (`build_scale_table --domain famos`), latents [s, u] of the checkpoints of `ei.CKPT`
inside `eval_v3.py`.

**Reuse**: the test embeddings and distances are those already computed by `ei.py` (and, for the configurations of the
competitors, by `robustness_hyperparameters`). Check: in the same job as the calibration latents the latents of the
150 test patches are redone and compared with the reused ones, tolerance `ei.TOL['Z']` = 5e-3 (`controls/`).

## 3. Variants of ours (per seed, s1234 and s2345 separately)

u = the 256 shape components of the latent, S = exp(s) the size. Estimate on the 730 calibration u (73 identities).
S_w = within-identity covariance (N - C degrees of freedom), S_b = between identities (weighted by size),
t = tr(S_w) / 256.

- **(a) WCCN**: d' = || (S_w + lam t I)^(-1/2) (u_i - u_j) ||, lam in {1, 1e-1, 1e-2, 1e-3, 1e-4}.
- **(b) LDA**: the k leading eigenvectors of S_b v = mu (S_w + lam t I) v (normalized: V^T (S_w + lam t I) V = I),
  d' = || V_k^T (u_i - u_j) ||; lam as above, k in {2, 4, 8, 16, 32, 48, 63} (63 = estimation subjects in
  cross-validation - 1, rounded up).
- **(c) size + calibrated u**: d_F' = sqrt((S_i - S_j)^2 + S_i S_j (g c0 d')^2) with d' of (a) or (b) at the configuration
  already chosen for (a) or (b); c0 = median of d_P / median of d' on the pairs of different people of the estimation subjects
  (brings d' into the units of d_P), g in {2^(k/2), k = -8 ... 8}.
- **Check of (c)**: d_F with u NOT calibrated and c = g chosen in the same way on FaMoS TRAIN: separates the effect of the
  calibration of u from that of re-choosing the weight of size on the domain.
- As reference, unchanged: uncalibrated d_F (preregistered reading), calibrated d_F (c of `fact_calib`), d_P.

**Choice**: 5-fold cross-validation on the calibration subjects: estimate on 4 folds, distances on the pairs inside
the held-out fold (~146 meshes), AUC (same person against different people, `famos_eval.weighted_auc`, weights 1), mean
over the 5 folds; maximum, on ties the first of the grid (largest lam, smallest k, smallest g). Then estimate on
all the 73 subjects with the chosen configuration and application to the embeddings of the 150 test scans. All the configurations
and the AUCs per fold go into `cv.csv`.

**Primary variant** (for the verdict, fixed now): for each seed, the one among (a), (b), (c)-WCCN, (c)-LDA with the highest
cross-validation AUC on FaMoS TRAIN. The others are all reported.

## 4. Competitors: same calibration

ICP + Chamfer in mm and NoW metrical receive the same subjects and the same folds to choose the configuration on the
grid of `robustness_hyperparameters` (`ri.GRID`: ICP 9 configurations, NoW 7; functions `ri.run` / `ri.merge`
imported, FaMoS rule: X = smaller index, seed `blmm.mesh_seed`, landmarks detected on the patch, mean of the two
directions for NoW). Identical criterion: AUC on the pairs inside each fold, mean over the 5 folds, maximum (on ties the
default, first of the grid). They estimate nothing, so no out-of-fold estimate is needed. At test the distances already
computed by `robustness_hyperparameters` for the chosen configuration are used. The numbers without calibration are also reported
(default of the matrix, `external_famos_id`).

## 5. Evaluation (15 FaMoS TEST subjects)

- The 150 scans and the 11,175 pairs of `external_famos_id`, the rules of `ei.evaluate`: rank-1, mAP (gallery = the
  other 149), AUC, EER; non-finite distance = +inf; 95% percentile CI with 1000 replicates per subject,
  `famos_eval.bootstrap_counts(15, 1000, 1234)` (same seed); paired deltas on the same replicates, positive = the
  variant better (EER: reference - variant).
- **Expression strata** of `famos_domain`: tertiles of `expr_mm` (0.862 / 3.315 mm), pair in the stratum of the
  more expressive scan; AUC_k = pairs of the same person of stratum k against ALL the pairs of different people;
  rank-1_k = queries of the stratum. L, M, H are reported; the high one is H.
- Checks: metrics of the base columns recomputed = `external_famos_id/metrics.csv` (1e-12, otherwise the step
  stops); d_F recomputed from the reused latents = distances of `ei.py`; default of the grid = columns of `ei.py`.
- Uncertainty NOT included in the CIs: the choice of the calibration subjects (the CIs resample only the 15 test subjects).

## 6. Reading (fixed now, descriptive)

Per seed, on the primary variant, metric AUC (where the gap is), global and in stratum H:
- **gain**: CI of the delta (primary - uncalibrated d_F) entirely above 0;
- **gap closed**: CI of the delta (primary - competitor) that includes 0 or lies above it, against ICP mm and NoW metrical
  each in the configuration chosen on calibration AND in the default;
- **the calibration is not enough**: if the delta against ICP mm or NoW metrical keeps a CI entirely below 0 in at least one seed.
Rank-1, mAP and EER are reported next to it, without verdict.

## 7. Outputs

`experiments/runs/evidence/famos_calib/`: `RULES.md`, `selection.json`, `folds.json`, `spec_f*.json`, `prep_calib.json`,
`controls/*.json`, `cv.csv`, `metrics.csv`, `deltas.csv`, `summary.json`, `results.md`. Registrations, patches, latents and
distances in `datasets/FAMOS/calib/` (not included, MPI license). No mesh is versioned. Bug fixes after this
commit: in results.md with commit and reason.

> English translation of the original protocol file experiments/runs/evidence/diagnostics/PROTOCOL_D5.md; original SHA-256 3c2f7e7f87889f873412f1c9d0a7573a9a77aafe5b4f7da6bec9f87a678a560b. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# Diagnostic D5: few-shot adaptation of the metric head to a new generator (protocol, written BEFORE the numbers)

Written on 12 October 2026 at the request of the lead author, BEFORE any head and any D5
Spearman. The sha256 fingerprint of this file is in the message of the commit that introduces it and in
`PROTOCOL_D5.sha256`. It is a post hoc DIAGNOSTIC with respect to the results already published (it stems from amendment
2 of D3): it is read as such, with the rules below fixed before its numbers.

Question: how many labelled subjects of a new generator does a linear metric head on the frozen embeddings need to
correct d_P on that generator? If 10-20 identities are enough, "encoder trained on synthetic data + few-shot
adaptation" is a defensible thesis.

## 0. What had already been seen before writing

- **D3, amendment 2 (POST HOC, `results_d3.md`, `d3_e2_*.csv`; protocol <commit>, numbers <commit>).** Head (i-e2) =
  head (i) of D3 with loss rescaled per source and lambda in {1e-6, ..., 1}; per-subject CV on the sources; all choices
  on the edge lambda = 1e-6 (r = 64, except FLAME s1234 and FaceVerse s2345 with r = 32).
  - LOGO (all sources except T), delta d_P with SR on the crossed rows, s1234 / s2345: FaceScape +0.034 /
    +0.016, HIFI3D +0.024 / +0.027, neutral FaceVerse +0.016 / -0.029, FLAME (200 subjects) +0.028 / +0.030; mean over
    the 4 +0.025 [+0.004, +0.045] / +0.011 [-0.013, +0.037]. FLAME on the rows between subjects 100-199 only
    (`cross_half`): +0.018 [-0.008, +0.045] / +0.019 [-0.006, +0.043].
  - Joint head (all 8 sources, including the 200 non-evaluated subjects of each pool and FLAME 0-99): mean over the 4
    +0.120 [+0.098, +0.142] / +0.102 [+0.076, +0.130]; per target (s1234) FaceScape +0.142, HIFI3D +0.153, FaceVerse
    +0.112, FLAME +0.075.
  - Internal review: at (r = 32, lambda = 1e-5) LOGO extrapolates better than the CV choice (FaceScape s1234
    +0.050 against +0.034, FaceVerse s2345 +0.008 against -0.029): the CV on the sources rewards adaptation to the seen
    generators.
- No D5 number: no head with subjects of the target outside the joint head of D3 was fitted or evaluated before this
  file.

## 1. Design

For each target T in {FaceScape, HIFI3D, neutral FaceVerse, FLAME 2023} (`d3_stats.TARGETS` / `PRIMARY`) and for each
arm (sec. 3):

- **Sources**: the 7 sources of "all except T" of the e2 chain (`d3_stats.settings()["T|all"]`, FaMoS TRAIN included),
  identical to the LOGO of D3 e2, PLUS a block with **k labelled subjects of T** taken from its NON-evaluated pool,
  with all 5 labels without crop; k in **{0, 5, 10, 20, 50, 100, 200}**.
  - Pool of T: for FaceScape, HIFI3D and FaceVerse the 200 non-evaluated sources of D3 (`d3/pools/<pool>/subjects.json`,
    field `source`), with the embeddings and GT of D3; for FLAME subjects 0-99 (`id710000`-`id710099`, as in the joint
    head of D3).
  - **FLAME has a pool of 100**: for FLAME k in {0, 5, 10, 20, 50, 100}; in the k = 200 column (and in the mean over the
    4 targets at k = 200) FLAME enters with the whole pool, k = 100. Declared in every table.
  - The block of the target is `d3_stats._B[(braccio, T)].take(soggetti estratti)`: same x = u x dp_per_unit, same GT
    (SR, `CANONICAL_GT/eval` for the pools, `d1/gt_flame2023_s1.npz` for FLAME), same pairs (different subjects,
    different labels). Order of the blocks: that of `d3_stats.SOURCES`.
- **Head (i-e2) with fixed configuration**: for (arm, T), r and lambda are those chosen by the D3 e2 CV for `T|all`
  (`d3_e2_heads.csv`, kind `e2`): s1234 FaceScape / HIFI3D / FaceVerse (64, 1e-6), FLAME (32, 1e-6); s2345 FaceScape /
  HIFI3D / FLAME (64, 1e-6), FaceVerse (32, 1e-6). Loss rescaled per block (`d3_e2.rescale`: GT of the block divided by
  the alpha0 of the block, hence also for the block with k subjects), `d3_head.fit` (L-BFGS-B, maxiter 2000, initial W
  from the principal basis). **No new CV** as k varies: with k = 5 a per-subject CV within the target has no
  validation pairs, and the CV on the sources alone is that of D3 e2. Why fixed: with k = 0 the head is the LOGO head of
  D3 e2, and the curve in k measures only the effect of the target subjects.
- **c** for the calibrated d_F of the head: `d3_head.calib_c` on the training blocks (original GT, not rescaled, equal
  weights per block), target block included: the rule of D3 e2 (`d3_e2._refit`).
- **k = 0** is the LOGO of D3 e2 (same blocks, same configuration): check K0 (sec. 5).
- **Draws**: R = 10 draws per k. For (T, repetition q = 0..9) a permutation of the pool
  `default_rng(SeedSequence([20261125, j_T, q])).permutation(n_pool)`, j_T = index of T in `d3_stats.TARGETS`
  (FaceScape 0, HIFI3D 1, FaceVerse 2, FLAME 3), pool in the order of the subjects of the block (increasing id); the k
  subjects of repetition q are the first k of the permutation. **Nested draws**: within a repetition the 5 subjects of
  k = 5 are among the 10 of k = 10 and so on. Same draws for the two arms and for the two weight variants (paired
  comparisons). With the whole pool (k = 200 for the pools, k = 100 for FLAME) the 10 draws coincide: a single fit,
  dispersion 0. Drawn subjects in `d5/draws.json`.
- **Weights (declared rule)**:
  - **primary, "equal weight per source" (EQ)**: the block of the target weighs as much as every other source, 1/8 of
    the loss whatever k is (the rule of `d3_head.Problem`: every block weighs the same). At small k this already gives
    more weight to each pair of the target (k = 5: 1/8 of the loss on 10 pairs of subjects);
  - **variant "half to the target" (W), secondary**: the block of the target weighs **1/2** of the loss, the 7 sources
    1/14 each (same k, same draws, same configuration, same c). Fixed weight, not chosen on the data: a CV within the k
    subjects is not defined for k = 5 (one subject per fold, no pairs).

## 2. Evaluation

- **Test subjects of T**: FaceScape, HIFI3D, neutral FaceVerse = the 100 evaluated subjects, crossed rows of
  `fact_paired.rows_for` (`d3_stats.view_data`; the `cross` rows of D3: 88,725, 98,224, 99,000), never among the pool
  sources; FLAME = the rows between subjects 100-199 (`cross_half` of D3 e2, 99,000 rows), never in pool 0-99.
- **Bootstrap per test subject**, 1000 replicates, the counts of D3: `fact_paired` with the seed of the view (FaceScape
  796786, HIFI3D 990708, FaceVerse 271049), FLAME `diag.boot_counts(100, 0, seed=20261124)`. Spearman weighted c_a c_b
  (`diag.wranks`, `diag.wpearson`), the same replicates for all columns.
- **Measures**:
  - **primary**: delta = rho(d_h, SR) - rho(d_P, SR), same arm, same rows and replicates;
  - **constraint**: delta FR = rho(d_F of the head, FR) - rho(cal. d_F of d_P, FR), d_F = sqrt((S_a - S_b)^2 + S_a S_b
    (c d)^2) with the size S = e^s of the model; c of the head (sec. 1), official c for d_P
    (`factorized_calibration.csv`), as in D3.
- **Aggregation over the draws**:
  - **mean delta over the draws**: per replicate, the mean of the deltas of the R draws; point = replicate 0; **95%
    percentile CI** over the replicates. The CI is conditional on the draws and the fits: it measures the noise of the
    test subjects;
  - **dispersion across draws**: standard deviation (ddof = 1), minimum and maximum of the point deltas of the R draws;
    reported alongside, never merged into the CI;
  - **mean over the 4 targets**: per replicate the mean of the 4 mean deltas over the draws (FLAME with its k, sec. 1);
    its dispersion across draws pairs the repetitions q of the 4 targets (mean over the 4 of repetition q, then SD
    over q).
  - **increment** over k = 0: delta(k) - delta(0), per replicate (k = 0 is a single fit).
- All (arm, T, k, variant) are reported with point, CI, P(delta <= 0), SD / min / max across draws, and per draw the
  point deltas, r, lambda, c, alpha / alpha0, iterations and outcome of the fit.

## 3. Arms

factorized s1234 and factorized s2345 (the keys of `diag.RULE_ARMS`), D3 embeddings (held-out calibration, D1, D3 pools,
FaMoS TRAIN, official stores of the views). C3M is not part of D5. **No new embeddings.** **Excluded**: Ava-256
(untouched confirmatory test) and FaMoS TEST.

## 4. Preregistered reading

On the primary variant EQ, per arm:

- **F(arm)** holds at **k = 20** if (i) the mean delta over the draws of d_P with SR, averaged over the 4 targets, is
  **>= +0.05** with the **95% CI above 0**, and (ii) on **each** of the 4 targets the mean FR delta over the draws is
  **>= -0.03** (point estimate).
- **WORKS** if F holds in both seeds; **NOT CONFIRMED** if in one only; **NO** if in neither.
- It is judged at a single k (20, the maximum "few-shot" allowed), not at the best of 5, 10 and 20: a single test.
- **Half-gain k** per arm: G(k) = mean SR delta over the 4 targets (point, EQ); k_1/2 = the smallest k of the grid with
  G(k) >= G(200) / 2 (FLAME at k = 100 within G(200)); "undefined" if G(200) <= 0. Alongside, descriptive, the version
  on the increment: G(k) - G(0) >= (G(200) - G(0)) / 2.

Why these thresholds. +0.05 is the per-target threshold of D3 (R_LOGO), applied here to the mean over the 4: it is
about twice the LOGO of D3 e2 (+0.025 / +0.011) and less than half of the joint head (+0.120 / +0.102), so it separates
"almost nothing, as without target data" from "a substantial part of what is obtained by seeing the generator". -0.03
on FR is the D3 constraint, per target. Two seeds, as in D3 and D4.

Descriptive, alongside (not rules): per arm the smallest k of the grid {5, ..., 200} at which F holds; the fraction of
the 10 draws with mean delta over the 4 >= +0.05 at k = 5, 10, 20; per target the half-gain k and the number of targets
with delta SR >= +0.05 and CI above 0; the W variant with the same rule (labelled "variant W"), and W - EQ per
replicate; k = 200 next to the joint head of D3 e2 (which also has the pools of the other targets: it is not the same
design).

## 5. Checks

- **K0**: at k = 0, per arm and target, delta SR and FR (point and CI) = those of `d3_e2_delta.csv` (method `i_e2-dP`,
  rows `cross` for the views, `cross_half` for FLAME), deviation <= 1e-9. The computation runs on the node of the D3 e2
  evaluation (<host>, job 1068260), because different BLAS libraries across nodes change the fits with
  lambda = 1e-6 (D3 e2: up to 0.008 in the CV score). If K0 does not pass, the deviation is reported and the work
  continues: the reference of D5 is its own k = 0, fitted in the same job.
- **K1**: rho of d_P (SR) and of cal. d_F (FR) of the arms = `d3_e2_spearman.csv` on the same rows (point and CI),
  deviation <= 1e-9.
- **K6**: drawn subjects inside the non-evaluated pool, disjoint from the test subjects (views: the 100 evaluated ones;
  FLAME: 100-199); nesting in k checked; the block of the target at k > 0 has k subjects x 5 labels.
- **Kw**: the weighted loss with equal weights coincides with that of `d3_head.Problem` (tests on fake data in
  `test_d5.py`); outcome of the fit (`success`) and iterations reported for every head.

## 6. Resources, outputs, code

- CPU, <partition> partition, one 64-CPU job on node <host> (sec. 5); no GPU. Restartable fits (one cache per
  head in `d5/heads/`, outside git).
- Numbers: `d5_draws.csv` (one row per draw), `d5_delta.csv` (aggregates), `d5/readings.json`, `d5/controls.json`,
  `d5/draws.json`; replicates in `d5/reps.npz` (outside git); results in `results_d5.md`.
- New code in `experiments/diagnostics/d5_fewshot.py`, `test_d5.py`, `d5.sbatch`; `diag.py`, `d1_stats.py`, `d3_*.py`,
  `fact_paired.py` and `v3_work/stream/` imported read-only or not touched.

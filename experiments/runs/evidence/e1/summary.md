# E1: 3DMM variety versus quantity of identities (protocol, written BEFORE the numbers)

8 October 2026, before any training or evaluation of the new cells. Plan: `design notes (not included)`,
section 13. Code in `experiments/evidence/e1_factorial/`, runs and results in `experiments/runs/evidence/e1/`.
This file is not modified after the numbers: `e1_summarize.py` copies it at the top of `summary.md`.

## Reading rule (decided, declared here before the numbers)

**Variety is supported if C3F - C2F and C3M - C2M are both > 0 on the graded distance
`nocrop_cross` of HIFI3D, with the 95% CI excluding 0.**

How I apply it, with no room for interpretation afterwards:
- metric: Spearman between latent distance and the `maxabs` GT of HIFI3D, mesh-pair, 20 ordered pairs of
  topologies without crop, clean (the column "HIFI3D mesh-pair without crop" (without crop) of
  `experiments/runs/data_scale_ood/curve.md`);
- paired difference on the SAME rows and on the SAME 1000 per-subject bootstrap replicates (seed 1234);
  "CI excluding 0" = lower bound of the 95% CI > 0;
- BOTH differences are needed; if only one passes, variety is NOT supported and it is said which one;
- it is applied separately at 10,548 and at 21,096 steps. Main reading at 21,096 (end of each run);
  10,548 alongside. If the two step counts do not agree, this is written down, without merging them.

Secondary readings (mine, symmetric to the primary one, descriptive only):
- quantity: C2M - C2F and C3M - C3F on the same metric, with the same rule;
- G1 against C3M and against C3F: if G1 - C3M has a CI that contains 0 or is > 0, GNM alone is enough to
  explain the level of C3M on HIFI3D;
- the same differences on the other test domains (below), without decision rules.

## Cells

| cell | training | where from |
| --- | --- | --- |
| C3M | BFM 392 + ICT 54,008 (4,008 ICT-5000 + 50,000 new) + GNM 10,000 | at-scale run <job>, checkpoints epoch036 / epoch072: no new training |
| C2M | BFM 392 + ICT 54,008 | new run |
| C2F | BFM 392 + ICT 5,401 (401 ICT-5000 + 5,000 new) | new run |
| C3F | BFM 392 + ICT 4,557 (338 + 4,219) + GNM 844: same non-BFM total as C2F (5,401), ICT/GNM ratio 5.40 as in C3M | new run |
| G1 | GNM 10,000 | new run |

- Same trainer (`v2_work/fastio/train_steps.py`, unchanged), same recipe v1 flag by flag, same data spec, same GT,
  same held-out set (1,200) and online eval, seed 1234 (model, epochs, blocks).
- Subsets stratified by source and mesh set (new ICT: 6 topologies + 8 expressions; GNM: 1 or 2 expressions), seed
  1234; the ICT identities of C3F are a subset of those of C2F (`make_e1_splits.py`,
  `experiments/evidence/e1_factorial/subsets.json`).
- Steps: checkpoints at 10,548 and 21,096 steps (epochs 36 and 72 of 293 steps). Step shares per epoch:
  BFM 26 (8.87%); two-domain cells ICT 267; three-domain cells ICT 225 + GNM 42 (as in C3M); G1 GNM 293.
- Blocks: K = 40 (C2M), 4 (C2F, C3F), 6 (G1); C3M has 46. A block must contain the subjects of one epoch per domain.
  C2M has nominal T 91,709 (E = 313) so as to change block at the same epochs as C3M and is stopped after the
  checkpoint of epoch 72: like C3M, its checkpoints are snapshots of a longer run.

## Caution before reading the numbers: the quantity SEEN

C3M at 21,096 steps has touched 10 blocks out of 46: the identities seen are about 14,300, not 64,400
(internal design file, not included; computed with the trainer's functions). By construction C2M sees almost as many (97%). The F cells see
3,093 (10,548 steps) and 5,793 (21,096) identities. The effective quantity contrast is therefore about 2.5x in seen
identities (and 8 against 18 epochs of exposure per identity), not 10x. The primary rule (variety) does not depend on
this; the quantity readings must be read accordingly.

## Test domains (same protocol and same replicates as `experiments/runs/data_scale_ood/curve.md`)

- HIFI3D (100 subjects x 6 topologies, pipeline `experiments/zs3dmm`, arms `scale_<tag>`): Spearman with the `maxabs` GT on
  `nocrop_cross`, `all_cross`, `subject_pair_mean` (clean); recognition (rank-1, verification AUC) on the 5 topologies
  without crop, from the embeddings.
- FaceVerse with expressions (100 subjects, BFM convention `_flip`): recognition (rank-1, AUC).
- NoW validation: Kendall's tau per image on the 3 pre-registered methods (`experiments/recon`).
- FLAME zero-shot (`experiments/flame`, 100 subjects x 6 topologies): Spearman `nocrop_cross`, `all_cross`,
  `subject_pair_mean`.
- 95% CI by per-subject bootstrap, 1000 replicates, seed 1234; differences between cells paired on the same rows and
  on the same replicates.

## Limitations declared beforehand

- A single seed per cell: the CI covers the sampling of the test subjects, not the run-to-run variability of the
  training (estimated in `experiments/data_scale/PLAN.md` at around +-0.035 on a short BFM training, different metric).
  Differences of a few hundredths with a CI excluding 0 must be read with this in mind.
- C3M is an already existing run; the other cells are new (same code, different nodes and times).

---

# E1, amendment 1 to the protocol (written BEFORE any number of the new cells)

8 October 2026, evening. It refers to `protocol.md` (sha256 493941994cd41864d2d2b815ca257e53bf6cc46913b075c1aec7155a3deb29f6,
recorded in `protocol.sha256` at 13:30 UTC), which stays unchanged. Written after an independent
audit (blocking objections on the design) and the decisions of the authors, when no new E1 cell had a checkpoint or a
number yet: the only existing numbers are those of C3M on L40S (at-scale run <job>, already in
`experiments/runs/data_scale_ood/curve.md`) and those of the plumbing smoke tests (which produce no test metrics). Where this
file and the original version diverge, this file prevails. The sha256 of this file is in `protocol_amendment.sha256`.

## 1. Cells and hardware

- **All cells are trained on V100** (PyTorch 24.10 container): C2M, C2F, C3F, C2F-GNM, C3F-UGT, the second seeds C2F-s2
  and C3F-s2, C2F40, C3F40, G1 and **C3M redone on V100** (same split as the at-scale run, K=46, stopped at epoch 72).
  The evaluations all run on the A100s.
- **The C3M of the rule is the one redone on V100.** The C3M on L40S (<job>) remains only as a reference.
- **C2F-GNM** = BFM 392 + GNM 5,401 (stratified by 1/2 expressions), no ICT: the same non-BFM total as C2F and C3F.
  The 844 GNM identities of C3F are a subset of it.
- **C3F-UGT** = C3F (same split, steps, seed, hardware) with the UNIFIED training GT
  (`datasets/UNIFIED_GT/train/gt_unified_bfm_ict_gnm.npz`, verified by `check_train_gt.py`).
- **Second seeds:** C2F-s2 and C3F-s2 = C2F and C3F with `--seed` and `block_seed` 2345, same split.
- **C2F40 and C3F40:** ICT at 1/40 (1,350 non-BFM, a single block), nested in C2F and C3F. They serve ONLY the quantity
  reading (about 10x against the M cells); they do not enter the variety rule.

## 2. Variety rule (replaces the primary rule of protocol.md)

Metric: Spearman with the `maxabs` GT of HIFI3D, mesh-pair `nocrop_cross` (20 ordered pairs without crop), clean, seed
1234 of the cells. Minimum effect: **+0.05**.

Delta = Sp(C3F) - max(Sp(C2F), Sp(C2F-GNM)). The maximum is taken in EVERY bootstrap replicate: 1000 per-subject
replicates, the same for all cells. 95% CI = percentiles.

The outcomes are declared at 21,096 steps (main reading) and at 10,548 (alongside):

- **SUPPORTED** if ALL of the following hold:
  - (a) Delta >= +0.05 and CI of Delta with lower bound > 0;
  - (b) FaceScape dev: Delta (same definition, `maxabs` GT, `nocrop_cross`) with point > 0, i.e. same direction;
  - (c) non-inferiority on FaceVerse with expressions (BFM convention): rank-1(C3F) - max(rank-1(C2F),
    rank-1(C2F-GNM)), with the maximum per replicate, has a CI with lower bound > -0.05;
  - (d) Delta larger than the noise floor (below);
  - (e) second seed: Sp(C3F-s2) - Sp(C2F-s2) > 0 (point).
- **REFUTED** if:
  - Delta <= 0 with a CI excluding +0.05 (upper bound < +0.05);
  - and on FaceScape dev Delta <= 0 (point).
- **INCONCLUSIVE** in every other case, with the list of the conditions missed.

**Noise floor,** on HIFI3D `nocrop_cross` (`maxabs` GT) at the same number of steps: the maximum among
|Sp(C3M V100) - Sp(C3M L40S)| (same seed, different hardware), |Sp(C2F) - Sp(C2F-s2)| and |Sp(C3F) - Sp(C3F-s2)|.
If it is as large as Delta or larger, the outcome is INCONCLUSIVE, even if (a)-(c) hold.

C3M - C2M and C3F - C2F (the original comparison) remain reported, as descriptive only.

## 3. Quantity and G1 (descriptive, no decision rule)

- **About 2.5x:** C2M - C2F, C3M - C3F.
- **About 10x:** C2M - C2F40, C3M - C3F40.
- **G1** against C3M and against C3F.
- Same metric, same CIs.

## 4. Unified GT

All cells are evaluated with BOTH GTs, `maxabs` and unified, on the same rows and replicates:
- HIFI3D: `datasets/UNIFIED_GT/gt/hifi3d_unified.npz`;
- FaceScape dev and FLAME: with the unified GT of the evaluation set, if its automated assistant provides it in the
  format of `experiments/zs3dmm`; otherwise "-".

**Declared question:** when training on the unified GT, does the model reach the baselines with alignment on that GT?
- Comparison: C3F-UGT - ICP+Chamfer (`rigid_icp_chamfer` of faceBench) with the unified GT of HIFI3D, `nocrop_cross`,
  on the rows where the baseline is finite.
- **REACHES** if the 95% CI of the difference includes 0 or is entirely positive (upper bound >= 0); **NO** otherwise.
- Alongside, descriptive: C3F-UGT - NICP P2Tri, and C3F-UGT - C3F with both GTs.

## 5. Unchanged

Domains and measures of `protocol.md`, CIs (1000 per-subject replicates, seed 1234), "one seed per cell" except for
the second seeds above, declared limitations.

---

# E1, technical note: vectorized build_grad in the pre-pass (8 October 2026, before any number of the new cells)

It is added to `protocol.md` and to `protocol_amendment.md`, which stay unchanged. Decision, taken
after the equality check; no cell training had started yet.

- **What:** in ALL cells (training on V100) the operator pre-pass uses the vectorized `build_grad` of E9 in place of
  `diffusion_net.geometry.build_grad`.
  - The copy is frozen in `experiments/evidence/e1_factorial/gradvec_site/e1_grad_vec.py`; sha256 of the E9 source at the
    time of the copy: ecdb6756..
  - It is hooked in by `gradvec_site/sitecustomize.py` with `FORMA_E1_GRADVEC=1`; diffusion-net, v2_work and
    experiments/data_scale stay unchanged.
  - The evaluations (A100) all use the original `build_grad`, C3M L40S included.
- **Measured differences** (`gradvec_check.json`; 57 meshes, all topologies and expressions, 3 new ICT and 2
  GNM, V100 node):
  - all arrays equal except `gradX_values` and `gradY_values`;
  - 10 files and 19 arrays differ, 6.3e-5 of the elements;
  - maximum |difference| 1.2e-10, relative at most 3.7e-13. They are entries close to zero; the cause is the order
    of summation.
  - Far below the numerical noise of the training.
- **Gain:** pre-pass from 4.61 to 2.81 CPU-s per mesh, i.e. 1.64x.
- **Confounders:** none across the cells, because they all use the same version. C3M L40S (<job>, original
  `build_grad`) is only a reference: in the noise comparison (C3M V100 - C3M L40S) this difference also enters, on
  top of the hardware.
- **The V100 smoke test** (<job>) runs with the original `build_grad`. It only compares the loss of epoch 1 with
  L40S: the operators coincide up to 1.2e-10, so the comparison is not affected.

---

# E1, amendment 2: C3F-UGT with the CALIBRATED unified GT (9 October 2026, before any number of the new cells)

It is added to `protocol.md`, `protocol_amendment.md` and an internal design note (not included), which stay unchanged.

**Reason (internal review).** The margins of the loss are in GT units (`--rank_margin 0.05` etc.), and the
unified GT has another scale. Without calibration, C3F-UGT against C3F would mix the content of the GT with its scale.

**Status at the time of writing:**
- C3F-UGT (<job>) had not started yet; it was kept on hold (`scontrol hold`) until the check.
- No new cell has an evaluation number yet.
- C2F, C3F and C2F-GNM have been training since 17:15 UTC on 8 October. They use the maxabs GT and do not change.

**Calibration** (`experiments/evidence/e1_factorial/e1_calib_ugt.py`, job <job>):
- For each domain d, f_d = median of the run's maxabs GT / median of the unified GT, on the within-domain block. Exact
  medians over the pairs i < j, all subjects of the domain.
- The cross-domain pairs (which the trainer with single-domain batches does not read) are scaled by sqrt(f_d1 f_d2).
- Factors:

  | domain | maxabs median | unified median | f_d |
  | --- | --- | --- | --- |
  | BFM | 0.3452 | 0.2808 | 1.2294 |
  | ICT | 0.2311 | 0.2531 | 0.9134 |
  | GNM | 0.3001 | 0.2931 | 1.0241 |

- File: `datasets/UNIFIED_GT/train/gt_unified_bfm_ict_gnm_calib.npz` (+ `.json`, maximum 0.967).
- Check with the trainer's loader (`check_calib.json`, ok):
  - names and indices of train, held-out and online eval identical to the GT of the run;
  - no non-finite value, diagonal 0, symmetry;
  - ratio calibrated / unified = f within 1e-7;
  - per-domain medians again equal to the maxabs ones.

**Cells:**
- **C3F-UGT** uses the CALIBRATED GT. It is the cell of the question declared in `protocol_amendment.md`, section 4,
  which stays unchanged (C3F-UGT - ICP+Chamfer, unified GT of HIFI3D). Per domain the calibration changes only the
  scale, not the order of the distances: the evaluation Spearman does not depend on it.
- **Non-calibrated C3F-UGT** (`c3fugtraw`, original unified GT): added to the queue, at low priority.
  C3F-UGT - non-calibrated C3F-UGT is the effect of the scale; descriptive, no rule.

---

# Results

Generated by `experiments/evidence/e1_factorial/e1_summarize.py`. Texts above unchanged with respect to the sha256 recorded before the numbers: protocol.md YES, protocol_amendment.md YES, an internal design note (not included) YES, protocol_amendment_2.md YES. [Translator's note: this English version translates those texts; the hashes refer to the original files.]

## Variety rule (amendment, section 2): C3F - max(C2F, C2F-GNM), HIFI3D `nocrop_cross`, GT maxabs

| steps | C3F / C2F / C2F-GNM | Delta [95% CI] (P<=0) | FaceScape dev Delta | FaceVerse rank-1 Delta | second seed C3F s2 - C2F s2 | noise floor | outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 21096 | 0.716 / 0.434 / 0.599 | +0.116 [+0.075, +0.158] (0.000) | +0.090 [+0.056, +0.106] (0.000) | -0.071 [-0.098, -0.046] (1.000) | +0.201 [+0.159, +0.239] (0.000) | 0.058 (C3M V100 - L40S +0.029, C2F s1 - s2 -0.023, C3F s1 - s2 +0.058) | **INCONCLUSIVE: (c) FaceVerse rank-1 non-inferior (CI > -0.05) does not hold** |
| 10548 | 0.716 / 0.464 / 0.476 | +0.240 [+0.185, +0.280] (0.000) | +0.115 [+0.090, +0.138] (0.000) | -0.056 [-0.081, -0.031] (1.000) | +0.259 [+0.221, +0.294] (0.000) | 0.042 (C3M V100 - L40S +0.009, C2F s1 - s2 +0.042, C3F s1 - s2 +0.036) | **INCONCLUSIVE: (c) FaceVerse rank-1 non-inferior (CI > -0.05) does not hold** |

## Question on C3F-UGT (amendment, section 4): unified GT of HIFI3D, `nocrop_cross`, rows with finite baseline

| steps | baseline | C3F-UGT / baseline | difference [95% CI] (P<=0) | outcome |
| --- | --- | --- | --- | --- |
| 21096 | rigid_icp_chamfer | 0.575 / 0.522 | +0.053 [-0.015, +0.122] (0.057) | REACHES |
| 21096 | nicp_p2tri | 0.575 / 0.577 | -0.002 [-0.063, +0.065] (0.515) | (descriptive) |
| 10548 | rigid_icp_chamfer | 0.533 / 0.522 | +0.011 [-0.057, +0.080] (0.373) | REACHES |
| 10548 | nicp_p2tri | 0.533 / 0.577 | -0.044 [-0.110, +0.023] (0.901) | (descriptive) |

## Matrix cells x test domains, 10548 steps

Point [95% CI, 1000 per-subject replicates, the same for all cells]. GT maxabs where not indicated.

| cell | HIFI3D nocrop | HIFI3D nocrop, unif. GT | HIFI3D all_cross | HIFI3D subj-pair-mean | HIFI3D rank-1 | HIFI3D AUC | FaceScape dev nocrop | FaceScape dev, unif. GT | FaceVerse expr. rank-1 | FaceVerse expr. AUC | NoW tau | FLAME nocrop | FLAME nocrop, unif. GT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C3M | 0.686 [0.615, 0.749] | 0.343 [0.267, 0.419] | 0.546 [0.462, 0.618] | 0.754 [0.681, 0.814] | 0.844 [0.818, 0.870] | 0.978 [0.972, 0.984] | 0.439 [0.376, 0.495] | 0.408 [0.342, 0.469] | 0.513 [0.471, 0.558] | 0.827 [0.799, 0.855] | 0.339 [0.248, 0.444] | 0.542 [0.493, 0.586] | - |
| C2M | 0.488 [0.417, 0.552] | 0.261 [0.206, 0.317] | 0.283 [0.229, 0.332] | 0.701 [0.621, 0.769] | 0.547 [0.512, 0.585] | 0.888 [0.874, 0.902] | 0.319 [0.274, 0.358] | 0.243 [0.198, 0.289] | 0.516 [0.476, 0.559] | 0.841 [0.816, 0.866] | 0.199 [0.100, 0.305] | 0.581 [0.518, 0.635] | - |
| C2F | 0.464 [0.393, 0.529] | 0.240 [0.192, 0.290] | 0.279 [0.225, 0.331] | 0.710 [0.635, 0.778] | 0.429 [0.396, 0.466] | 0.854 [0.836, 0.870] | 0.282 [0.244, 0.318] | 0.221 [0.178, 0.261] | 0.503 [0.466, 0.545] | 0.830 [0.805, 0.855] | 0.184 [0.077, 0.290] | 0.489 [0.428, 0.542] | - |
| C3F | 0.716 [0.645, 0.776] | 0.366 [0.283, 0.444] | 0.587 [0.504, 0.657] | 0.762 [0.688, 0.822] | 0.931 [0.912, 0.951] | 0.987 [0.982, 0.991] | 0.397 [0.344, 0.449] | 0.357 [0.295, 0.421] | 0.555 [0.512, 0.598] | 0.846 [0.820, 0.872] | 0.299 [0.189, 0.416] | 0.553 [0.498, 0.602] | - |
| C2F-GNM | 0.476 [0.410, 0.540] | 0.275 [0.225, 0.326] | 0.467 [0.398, 0.527] | 0.812 [0.755, 0.858] | 0.426 [0.395, 0.461] | 0.833 [0.814, 0.851] | 0.255 [0.208, 0.300] | 0.260 [0.212, 0.305] | 0.612 [0.566, 0.659] | 0.874 [0.846, 0.900] | 0.110 [-0.025, 0.246] | 0.677 [0.628, 0.719] | - |
| C3F-UGT | 0.439 [0.367, 0.507] | 0.533 [0.452, 0.608] | 0.376 [0.312, 0.436] | 0.507 [0.427, 0.582] | 0.895 [0.876, 0.916] | 0.981 [0.976, 0.986] | 0.372 [0.293, 0.449] | 0.562 [0.499, 0.625] | 0.783 [0.742, 0.827] | 0.937 [0.916, 0.956] | 0.358 [0.225, 0.480] | 0.472 [0.415, 0.526] | - |
| C3F-UGT non-calibrated | 0.405 [0.328, 0.478] | 0.534 [0.455, 0.605] | 0.356 [0.290, 0.419] | 0.460 [0.373, 0.536] | 0.906 [0.888, 0.926] | 0.988 [0.984, 0.992] | 0.382 [0.306, 0.457] | 0.587 [0.519, 0.650] | 0.756 [0.715, 0.798] | 0.918 [0.893, 0.941] | 0.364 [0.266, 0.463] | 0.484 [0.428, 0.540] | - |
| C2F s2 | 0.422 [0.360, 0.483] | 0.239 [0.190, 0.290] | 0.258 [0.210, 0.302] | 0.724 [0.648, 0.782] | 0.368 [0.336, 0.402] | 0.828 [0.808, 0.845] | 0.277 [0.237, 0.314] | 0.200 [0.159, 0.239] | 0.455 [0.416, 0.495] | 0.802 [0.775, 0.828] | 0.237 [0.126, 0.345] | 0.552 [0.490, 0.608] | - |
| C3F s2 | 0.680 [0.609, 0.742] | 0.330 [0.254, 0.405] | 0.530 [0.451, 0.596] | 0.764 [0.694, 0.823] | 0.837 [0.815, 0.859] | 0.970 [0.963, 0.977] | 0.423 [0.369, 0.472] | 0.341 [0.285, 0.396] | 0.566 [0.522, 0.609] | 0.852 [0.826, 0.877] | 0.311 [0.192, 0.435] | 0.580 [0.525, 0.633] | - |
| C2F40 | 0.482 [0.413, 0.545] | 0.274 [0.220, 0.328] | 0.288 [0.235, 0.335] | 0.705 [0.633, 0.765] | 0.535 [0.496, 0.575] | 0.887 [0.872, 0.901] | 0.313 [0.270, 0.353] | 0.275 [0.226, 0.322] | 0.527 [0.488, 0.568] | 0.839 [0.814, 0.864] | 0.220 [0.098, 0.348] | 0.596 [0.533, 0.649] | - |
| C3F40 | 0.687 [0.615, 0.750] | 0.363 [0.287, 0.440] | 0.547 [0.466, 0.620] | 0.746 [0.674, 0.809] | 0.908 [0.887, 0.928] | 0.980 [0.974, 0.985] | 0.369 [0.319, 0.416] | 0.302 [0.248, 0.352] | 0.533 [0.490, 0.578] | 0.855 [0.831, 0.881] | 0.373 [0.263, 0.492] | 0.542 [0.486, 0.593] | - |
| G1 | 0.661 [0.598, 0.719] | 0.333 [0.269, 0.402] | 0.621 [0.553, 0.678] | 0.859 [0.817, 0.892] | 0.570 [0.538, 0.601] | 0.912 [0.896, 0.927] | 0.198 [0.161, 0.235] | 0.193 [0.155, 0.227] | 0.431 [0.386, 0.475] | 0.813 [0.784, 0.841] | -0.045 [-0.170, 0.075] | 0.666 [0.618, 0.707] | - |
| C3M L40S (ref.) | 0.677 [0.608, 0.741] | 0.340 [0.261, 0.417] | 0.509 [0.432, 0.579] | 0.767 [0.698, 0.823] | 0.812 [0.785, 0.840] | 0.968 [0.960, 0.976] | 0.420 [0.361, 0.475] | 0.380 [0.316, 0.441] | 0.518 [0.475, 0.565] | 0.822 [0.794, 0.850] | 0.299 [0.216, 0.398] | 0.543 [0.490, 0.592] | - |

## Matrix cells x test domains, 21096 steps

Point [95% CI, 1000 per-subject replicates, the same for all cells]. GT maxabs where not indicated.

| cell | HIFI3D nocrop | HIFI3D nocrop, unif. GT | HIFI3D all_cross | HIFI3D subj-pair-mean | HIFI3D rank-1 | HIFI3D AUC | FaceScape dev nocrop | FaceScape dev, unif. GT | FaceVerse expr. rank-1 | FaceVerse expr. AUC | NoW tau | FLAME nocrop | FLAME nocrop, unif. GT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C3M | 0.692 [0.623, 0.756] | 0.348 [0.273, 0.418] | 0.581 [0.500, 0.649] | 0.800 [0.740, 0.849] | 0.849 [0.825, 0.874] | 0.971 [0.962, 0.979] | 0.404 [0.348, 0.455] | 0.371 [0.308, 0.434] | 0.586 [0.541, 0.628] | 0.849 [0.821, 0.876] | 0.386 [0.269, 0.507] | 0.646 [0.599, 0.687] | - |
| C2M | 0.446 [0.380, 0.506] | 0.229 [0.178, 0.282] | 0.260 [0.211, 0.303] | 0.708 [0.635, 0.772] | 0.490 [0.460, 0.523] | 0.861 [0.847, 0.874] | 0.286 [0.248, 0.323] | 0.228 [0.188, 0.270] | 0.601 [0.561, 0.641] | 0.866 [0.840, 0.891] | 0.146 [0.038, 0.253] | 0.518 [0.453, 0.573] | - |
| C2F | 0.434 [0.367, 0.499] | 0.210 [0.166, 0.255] | 0.262 [0.209, 0.310] | 0.705 [0.628, 0.771] | 0.446 [0.416, 0.481] | 0.841 [0.826, 0.857] | 0.298 [0.258, 0.337] | 0.243 [0.198, 0.285] | 0.617 [0.577, 0.657] | 0.863 [0.837, 0.888] | 0.231 [0.136, 0.323] | 0.415 [0.360, 0.462] | - |
| C3F | 0.716 [0.650, 0.773] | 0.357 [0.284, 0.429] | 0.598 [0.523, 0.662] | 0.804 [0.745, 0.853] | 0.888 [0.867, 0.911] | 0.976 [0.969, 0.982] | 0.391 [0.336, 0.442] | 0.339 [0.277, 0.398] | 0.589 [0.548, 0.627] | 0.859 [0.832, 0.884] | 0.275 [0.153, 0.400] | 0.565 [0.515, 0.611] | - |
| C2F-GNM | 0.599 [0.529, 0.662] | 0.317 [0.258, 0.378] | 0.573 [0.502, 0.632] | 0.837 [0.786, 0.878] | 0.625 [0.597, 0.654] | 0.897 [0.880, 0.912] | 0.301 [0.246, 0.352] | 0.302 [0.246, 0.355] | 0.659 [0.611, 0.704] | 0.894 [0.869, 0.916] | 0.095 [-0.062, 0.236] | 0.716 [0.674, 0.753] | - |
| C3F-UGT | 0.451 [0.378, 0.522] | 0.575 [0.505, 0.635] | 0.389 [0.327, 0.452] | 0.508 [0.427, 0.583] | 0.910 [0.891, 0.929] | 0.980 [0.974, 0.986] | 0.389 [0.311, 0.467] | 0.522 [0.450, 0.589] | 0.783 [0.742, 0.824] | 0.929 [0.904, 0.952] | 0.244 [0.112, 0.367] | 0.449 [0.390, 0.503] | - |
| C3F-UGT non-calibrated | 0.428 [0.366, 0.487] | 0.522 [0.454, 0.583] | 0.367 [0.312, 0.417] | 0.529 [0.451, 0.597] | 0.822 [0.798, 0.847] | 0.964 [0.955, 0.972] | 0.398 [0.315, 0.481] | 0.568 [0.496, 0.632] | 0.744 [0.701, 0.787] | 0.906 [0.880, 0.931] | 0.254 [0.166, 0.359] | 0.445 [0.391, 0.497] | - |
| C2F s2 | 0.457 [0.391, 0.518] | 0.227 [0.179, 0.278] | 0.265 [0.216, 0.309] | 0.719 [0.645, 0.778] | 0.495 [0.460, 0.532] | 0.845 [0.828, 0.861] | 0.298 [0.256, 0.335] | 0.216 [0.174, 0.256] | 0.543 [0.500, 0.583] | 0.818 [0.791, 0.845] | 0.212 [0.120, 0.303] | 0.536 [0.471, 0.594] | - |
| C3F s2 | 0.658 [0.586, 0.722] | 0.304 [0.228, 0.375] | 0.526 [0.451, 0.592] | 0.762 [0.688, 0.820] | 0.810 [0.787, 0.834] | 0.962 [0.953, 0.970] | 0.431 [0.372, 0.485] | 0.345 [0.286, 0.402] | 0.658 [0.616, 0.699] | 0.876 [0.850, 0.902] | 0.222 [0.101, 0.347] | 0.576 [0.522, 0.625] | - |
| C2F40 | 0.462 [0.401, 0.520] | 0.253 [0.207, 0.302] | 0.268 [0.222, 0.309] | 0.715 [0.649, 0.772] | 0.525 [0.490, 0.559] | 0.860 [0.845, 0.874] | 0.336 [0.290, 0.376] | 0.299 [0.248, 0.347] | 0.570 [0.528, 0.611] | 0.840 [0.813, 0.867] | 0.203 [0.090, 0.316] | 0.502 [0.440, 0.557] | - |
| C3F40 | 0.641 [0.570, 0.707] | 0.301 [0.235, 0.368] | 0.537 [0.459, 0.608] | 0.794 [0.732, 0.844] | 0.777 [0.748, 0.806] | 0.940 [0.927, 0.952] | 0.369 [0.318, 0.414] | 0.349 [0.294, 0.403] | 0.590 [0.544, 0.635] | 0.872 [0.846, 0.897] | 0.348 [0.233, 0.468] | 0.615 [0.565, 0.659] | - |
| G1 | 0.561 [0.499, 0.619] | 0.361 [0.303, 0.420] | 0.513 [0.446, 0.570] | 0.842 [0.796, 0.879] | 0.534 [0.504, 0.563] | 0.874 [0.856, 0.890] | 0.240 [0.190, 0.289] | 0.245 [0.196, 0.293] | 0.491 [0.445, 0.536] | 0.840 [0.813, 0.867] | 0.119 [-0.024, 0.247] | 0.685 [0.639, 0.725] | - |
| C3M L40S (ref.) | 0.663 [0.594, 0.728] | 0.324 [0.254, 0.392] | 0.557 [0.479, 0.625] | 0.792 [0.731, 0.843] | 0.784 [0.758, 0.809] | 0.954 [0.943, 0.964] | 0.399 [0.343, 0.449] | 0.378 [0.317, 0.437] | 0.625 [0.581, 0.666] | 0.872 [0.846, 0.896] | 0.347 [0.227, 0.474] | 0.577 [0.530, 0.621] | - |

## Paired differences (descriptive)

Cell: difference [95% CI] (P(boot <= 0)).


### 21096 steps

| contrast | reading | HIFI3D nocrop | HIFI3D nocrop, unif. GT | HIFI3D all_cross | HIFI3D subj-pair-mean | HIFI3D rank-1 | HIFI3D AUC | FaceScape dev nocrop | FaceScape dev, unif. GT | FaceVerse expr. rank-1 | FaceVerse expr. AUC | NoW tau | FLAME nocrop | FLAME nocrop, unif. GT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C3F - C2F | variety (original protocol) | +0.282 [+0.243, +0.320] (0.00) | +0.147 [+0.101, +0.194] (0.00) | +0.337 [+0.297, +0.371] (0.00) | +0.100 [+0.057, +0.147] (0.00) | +0.442 [+0.408, +0.477] (0.00) | +0.134 [+0.122, +0.147] (0.00) | +0.093 [+0.069, +0.115] (0.00) | +0.097 [+0.071, +0.121] (0.00) | -0.028 [-0.049, -0.009] (1.00) | -0.005 [-0.015, +0.005] (0.80) | +0.044 [-0.082, +0.165] (0.26) | +0.150 [+0.109, +0.191] (0.00) | - |
| C3F - C2F-GNM | variety versus GNM only | +0.116 [+0.075, +0.158] (0.00) | +0.040 [+0.002, +0.079] (0.02) | +0.025 [-0.010, +0.058] (0.09) | -0.033 [-0.073, +0.010] (0.93) | +0.263 [+0.238, +0.290] (0.00) | +0.079 [+0.069, +0.091] (0.00) | +0.090 [+0.056, +0.126] (0.00) | +0.037 [+0.004, +0.069] (0.02) | -0.071 [-0.098, -0.046] (1.00) | -0.035 [-0.046, -0.024] (1.00) | +0.180 [+0.021, +0.345] (0.02) | -0.151 [-0.177, -0.127] (1.00) | - |
| C3M - C2M | variety, many identities | +0.246 [+0.194, +0.294] (0.00) | +0.119 [+0.065, +0.172] (0.00) | +0.321 [+0.272, +0.359] (0.00) | +0.092 [+0.043, +0.141] (0.00) | +0.358 [+0.323, +0.392] (0.00) | +0.110 [+0.100, +0.120] (0.00) | +0.118 [+0.080, +0.159] (0.00) | +0.143 [+0.100, +0.185] (0.00) | -0.015 [-0.039, +0.007] (0.91) | -0.017 [-0.029, -0.005] (1.00) | +0.241 [+0.101, +0.364] (0.00) | +0.127 [+0.077, +0.180] (0.00) | - |
| C3F s2 - C2F s2 | variety, second seed | +0.201 [+0.159, +0.239] (0.00) | +0.076 [+0.027, +0.123] (0.00) | +0.261 [+0.220, +0.301] (0.00) | +0.044 [+0.001, +0.089] (0.02) | +0.316 [+0.284, +0.348] (0.00) | +0.116 [+0.106, +0.127] (0.00) | +0.134 [+0.103, +0.160] (0.00) | +0.129 [+0.101, +0.154] (0.00) | +0.115 [+0.090, +0.141] (0.00) | +0.058 [+0.046, +0.070] (0.00) | +0.009 [-0.075, +0.086] (0.40) | +0.040 [+0.001, +0.078] (0.02) | - |
| C2M - C2F | quantity ~2.5x, 2 domains | +0.012 [-0.008, +0.034] (0.14) | +0.019 [-0.001, +0.039] (0.03) | -0.002 [-0.017, +0.014] (0.58) | +0.004 [-0.023, +0.030] (0.41) | +0.044 [+0.023, +0.064] (0.00) | +0.019 [+0.014, +0.024] (0.00) | -0.013 [-0.035, +0.009] (0.88) | -0.014 [-0.036, +0.007] (0.90) | -0.016 [-0.036, +0.005] (0.94) | +0.003 [-0.006, +0.012] (0.27) | -0.085 [-0.161, -0.003] (0.97) | +0.103 [+0.085, +0.123] (0.00) | - |
| C3M - C3F | quantity ~2.5x, 3 domains | -0.024 [-0.046, -0.003] (0.99) | -0.009 [-0.034, +0.015] (0.79) | -0.018 [-0.040, +0.003] (0.96) | -0.004 [-0.026, +0.017] (0.65) | -0.040 [-0.056, -0.024] (1.00) | -0.005 [-0.009, -0.001] (1.00) | +0.013 [-0.003, +0.029] (0.07) | +0.032 [+0.014, +0.048] (0.00) | -0.003 [-0.023, +0.016] (0.61) | -0.009 [-0.017, -0.002] (0.99) | +0.112 [+0.034, +0.180] (0.01) | +0.081 [+0.061, +0.102] (0.00) | - |
| C2M - C2F40 | quantity ~10x, 2 domains | -0.016 [-0.034, +0.001] (0.97) | -0.024 [-0.043, -0.004] (0.99) | -0.009 [-0.020, +0.003] (0.92) | -0.007 [-0.035, +0.020] (0.72) | -0.035 [-0.053, -0.012] (1.00) | +0.001 [-0.003, +0.006] (0.37) | -0.051 [-0.068, -0.033] (1.00) | -0.070 [-0.087, -0.054] (1.00) | +0.031 [+0.012, +0.050] (0.00) | +0.026 [+0.017, +0.035] (0.00) | -0.057 [-0.112, -0.002] (0.98) | +0.016 [+0.002, +0.032] (0.01) | - |
| C3M - C3F40 | quantity ~10x, 3 domains | +0.051 [+0.033, +0.070] (0.00) | +0.047 [+0.025, +0.068] (0.00) | +0.043 [+0.027, +0.060] (0.00) | +0.007 [-0.011, +0.025] (0.24) | +0.071 [+0.046, +0.095] (0.00) | +0.031 [+0.025, +0.037] (0.00) | +0.034 [+0.014, +0.053] (0.00) | +0.022 [-0.001, +0.043] (0.03) | -0.004 [-0.025, +0.016] (0.64) | -0.022 [-0.032, -0.012] (1.00) | +0.038 [-0.005, +0.082] (0.04) | +0.030 [+0.016, +0.046] (0.00) | - |
| G1 - C3M | GNM only versus C3M | -0.131 [-0.171, -0.093] (1.00) | +0.013 [-0.028, +0.053] (0.27) | -0.067 [-0.102, -0.029] (1.00) | +0.042 [+0.002, +0.086] (0.02) | -0.315 [-0.343, -0.285] (1.00) | -0.097 [-0.110, -0.086] (1.00) | -0.164 [-0.204, -0.126] (1.00) | -0.127 [-0.164, -0.089] (1.00) | -0.095 [-0.129, -0.059] (1.00) | -0.009 [-0.023, +0.005] (0.91) | -0.267 [-0.419, -0.120] (1.00) | +0.040 [+0.011, +0.067] (0.00) | - |
| G1 - C3F | GNM only versus C3F | -0.155 [-0.196, -0.115] (1.00) | +0.004 [-0.035, +0.041] (0.43) | -0.085 [-0.122, -0.045] (1.00) | +0.038 [-0.003, +0.084] (0.04) | -0.354 [-0.385, -0.325] (1.00) | -0.102 [-0.116, -0.090] (1.00) | -0.151 [-0.191, -0.112] (1.00) | -0.095 [-0.134, -0.051] (1.00) | -0.098 [-0.133, -0.063] (1.00) | -0.018 [-0.034, -0.004] (0.99) | -0.155 [-0.308, +0.004] (0.97) | +0.120 [+0.096, +0.143] (0.00) | - |
| C3F-UGT - C3F | unified (calibrated) GT versus maxabs in training | -0.265 [-0.342, -0.181] (1.00) | +0.217 [+0.152, +0.285] (0.00) | -0.209 [-0.293, -0.120] (1.00) | -0.297 [-0.380, -0.218] (1.00) | +0.022 [+0.003, +0.040] (0.01) | +0.005 [+0.001, +0.009] (0.01) | -0.002 [-0.048, +0.047] (0.50) | +0.183 [+0.144, +0.219] (0.00) | +0.195 [+0.166, +0.225] (0.00) | +0.070 [+0.055, +0.085] (0.00) | -0.030 [-0.122, +0.060] (0.76) | -0.116 [-0.148, -0.079] (1.00) | - |
| C3F-UGT - C3F-UGT non-calibrated | scale of the unified GT: calibrated versus non-calibrated | +0.023 [-0.008, +0.053] (0.07) | +0.053 [+0.021, +0.079] (0.00) | +0.023 [-0.005, +0.048] (0.06) | -0.021 [-0.056, +0.012] (0.89) | +0.088 [+0.071, +0.105] (0.00) | +0.016 [+0.012, +0.021] (0.00) | -0.009 [-0.034, +0.013] (0.76) | -0.046 [-0.070, -0.021] (1.00) | +0.039 [+0.022, +0.059] (0.00) | +0.023 [+0.016, +0.031] (0.00) | -0.009 [-0.094, +0.059] (0.64) | +0.004 [-0.019, +0.028] (0.36) | - |
| C3M - C3M L40S (ref.) | noise: same seed, V100 versus L40S | +0.029 [+0.015, +0.044] (0.00) | +0.024 [+0.007, +0.040] (0.00) | +0.023 [+0.008, +0.038] (0.00) | +0.008 [-0.010, +0.026] (0.19) | +0.064 [+0.047, +0.081] (0.00) | +0.017 [+0.013, +0.021] (0.00) | +0.005 [-0.012, +0.020] (0.26) | -0.007 [-0.028, +0.011] (0.77) | -0.039 [-0.059, -0.020] (1.00) | -0.022 [-0.030, -0.015] (1.00) | +0.040 [+0.014, +0.069] (0.00) | +0.068 [+0.053, +0.086] (0.00) | - |
| C2F - C2F s2 | noise: seed 1234 versus 2345 | -0.023 [-0.047, +0.002] (0.96) | -0.017 [-0.039, +0.003] (0.95) | -0.004 [-0.023, +0.012] (0.65) | -0.014 [-0.050, +0.023] (0.77) | -0.049 [-0.071, -0.028] (1.00) | -0.004 [-0.009, +0.001] (0.93) | +0.001 [-0.015, +0.017] (0.46) | +0.026 [+0.010, +0.044] (0.00) | +0.074 [+0.046, +0.104] (0.00) | +0.045 [+0.033, +0.058] (0.00) | +0.019 [-0.057, +0.095] (0.31) | -0.121 [-0.137, -0.103] (1.00) | - |
| C3F - C3F s2 | noise: seed 1234 versus 2345 | +0.058 [+0.035, +0.084] (0.00) | +0.054 [+0.029, +0.081] (0.00) | +0.072 [+0.051, +0.094] (0.00) | +0.042 [+0.016, +0.073] (0.00) | +0.078 [+0.059, +0.099] (0.00) | +0.014 [+0.009, +0.019] (0.00) | -0.040 [-0.061, -0.020] (1.00) | -0.006 [-0.031, +0.021] (0.67) | -0.070 [-0.091, -0.048] (1.00) | -0.018 [-0.027, -0.008] (1.00) | +0.053 [-0.059, +0.150] (0.17) | -0.011 [-0.036, +0.015] (0.80) | - |

### 10548 steps

| contrast | reading | HIFI3D nocrop | HIFI3D nocrop, unif. GT | HIFI3D all_cross | HIFI3D subj-pair-mean | HIFI3D rank-1 | HIFI3D AUC | FaceScape dev nocrop | FaceScape dev, unif. GT | FaceVerse expr. rank-1 | FaceVerse expr. AUC | NoW tau | FLAME nocrop | FLAME nocrop, unif. GT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C3F - C2F | variety (original protocol) | +0.252 [+0.209, +0.295] (0.00) | +0.126 [+0.073, +0.174] (0.00) | +0.307 [+0.265, +0.344] (0.00) | +0.052 [+0.012, +0.094] (0.01) | +0.502 [+0.461, +0.541] (0.00) | +0.133 [+0.118, +0.149] (0.00) | +0.115 [+0.091, +0.138] (0.00) | +0.137 [+0.109, +0.169] (0.00) | +0.052 [+0.025, +0.076] (0.00) | +0.016 [+0.005, +0.027] (0.00) | +0.116 [-0.015, +0.243] (0.04) | +0.064 [+0.022, +0.104] (0.00) | - |
| C3F - C2F-GNM | variety versus GNM only | +0.240 [+0.186, +0.291] (0.00) | +0.090 [+0.037, +0.143] (0.00) | +0.120 [+0.074, +0.164] (0.00) | -0.050 [-0.104, +0.005] (0.95) | +0.505 [+0.473, +0.539] (0.00) | +0.153 [+0.137, +0.170] (0.00) | +0.142 [+0.097, +0.183] (0.00) | +0.098 [+0.049, +0.140] (0.00) | -0.056 [-0.081, -0.031] (1.00) | -0.028 [-0.041, -0.015] (1.00) | +0.189 [+0.042, +0.345] (0.01) | -0.124 [-0.158, -0.088] (1.00) | - |
| C3M - C2M | variety, many identities | +0.198 [+0.160, +0.243] (0.00) | +0.082 [+0.033, +0.130] (0.00) | +0.263 [+0.222, +0.300] (0.00) | +0.053 [+0.003, +0.106] (0.01) | +0.296 [+0.260, +0.334] (0.00) | +0.090 [+0.079, +0.101] (0.00) | +0.119 [+0.082, +0.158] (0.00) | +0.165 [+0.131, +0.196] (0.00) | -0.003 [-0.029, +0.022] (0.63) | -0.014 [-0.027, -0.000] (0.98) | +0.140 [+0.033, +0.247] (0.01) | -0.039 [-0.082, +0.003] (0.97) | - |
| C3F s2 - C2F s2 | variety, second seed | +0.259 [+0.221, +0.294] (0.00) | +0.090 [+0.045, +0.132] (0.00) | +0.272 [+0.233, +0.308] (0.00) | +0.040 [+0.001, +0.080] (0.02) | +0.468 [+0.438, +0.500] (0.00) | +0.142 [+0.130, +0.156] (0.00) | +0.146 [+0.123, +0.167] (0.00) | +0.141 [+0.119, +0.164] (0.00) | +0.110 [+0.088, +0.133] (0.00) | +0.050 [+0.035, +0.063] (0.00) | +0.074 [-0.024, +0.173] (0.07) | +0.028 [-0.019, +0.070] (0.12) | - |
| C2M - C2F | quantity ~2.5x, 2 domains | +0.025 [+0.009, +0.041] (0.00) | +0.021 [+0.006, +0.037] (0.00) | +0.003 [-0.008, +0.015] (0.29) | -0.010 [-0.032, +0.013] (0.80) | +0.118 [+0.097, +0.141] (0.00) | +0.034 [+0.029, +0.040] (0.00) | +0.037 [+0.019, +0.055] (0.00) | +0.023 [+0.005, +0.040] (0.00) | +0.013 [-0.005, +0.031] (0.09) | +0.011 [+0.003, +0.020] (0.01) | +0.015 [-0.047, +0.067] (0.32) | +0.092 [+0.073, +0.114] (0.00) | - |
| C3M - C3F | quantity ~2.5x, 3 domains | -0.030 [-0.054, -0.004] (0.99) | -0.023 [-0.044, +0.000] (0.97) | -0.041 [-0.067, -0.018] (1.00) | -0.008 [-0.037, +0.019] (0.73) | -0.088 [-0.107, -0.068] (1.00) | -0.009 [-0.012, -0.006] (1.00) | +0.042 [+0.015, +0.069] (0.00) | +0.051 [+0.025, +0.078] (0.00) | -0.042 [-0.061, -0.024] (1.00) | -0.019 [-0.028, -0.011] (1.00) | +0.040 [-0.011, +0.101] (0.07) | -0.012 [-0.030, +0.006] (0.90) | - |
| C2M - C2F40 | quantity ~10x, 2 domains | +0.006 [-0.014, +0.026] (0.30) | -0.013 [-0.034, +0.008] (0.90) | -0.006 [-0.020, +0.009] (0.79) | -0.004 [-0.033, +0.026] (0.61) | +0.012 [-0.007, +0.031] (0.11) | +0.001 [-0.003, +0.006] (0.28) | +0.006 [-0.013, +0.026] (0.31) | -0.032 [-0.051, -0.012] (1.00) | -0.011 [-0.029, +0.009] (0.86) | +0.001 [-0.008, +0.011] (0.38) | -0.021 [-0.079, +0.027] (0.80) | -0.015 [-0.033, +0.001] (0.96) | - |
| C3M - C3F40 | quantity ~10x, 3 domains | -0.000 [-0.019, +0.020] (0.51) | -0.020 [-0.039, +0.002] (0.96) | -0.002 [-0.019, +0.016] (0.58) | +0.008 [-0.015, +0.032] (0.25) | -0.065 [-0.081, -0.049] (1.00) | -0.001 [-0.003, +0.001] (0.88) | +0.070 [+0.041, +0.102] (0.00) | +0.106 [+0.082, +0.130] (0.00) | -0.020 [-0.042, +0.001] (0.97) | -0.028 [-0.039, -0.018] (1.00) | -0.034 [-0.094, +0.033] (0.86) | -0.000 [-0.015, +0.018] (0.52) | - |
| G1 - C3M | GNM only versus C3M | -0.026 [-0.070, +0.019] (0.89) | -0.010 [-0.054, +0.036] (0.68) | +0.076 [+0.039, +0.114] (0.00) | +0.105 [+0.058, +0.161] (0.00) | -0.274 [-0.301, -0.246] (1.00) | -0.066 [-0.078, -0.054] (1.00) | -0.240 [-0.277, -0.199] (1.00) | -0.215 [-0.253, -0.171] (1.00) | -0.082 [-0.116, -0.047] (1.00) | -0.014 [-0.032, +0.004] (0.95) | -0.384 [-0.542, -0.226] (1.00) | +0.124 [+0.088, +0.162] (0.00) | - |
| G1 - C3F | GNM only versus C3F | -0.055 [-0.101, -0.011] (0.99) | -0.033 [-0.077, +0.014] (0.91) | +0.035 [-0.001, +0.071] (0.03) | +0.097 [+0.050, +0.152] (0.00) | -0.362 [-0.396, -0.328] (1.00) | -0.075 [-0.089, -0.061] (1.00) | -0.198 [-0.240, -0.158] (1.00) | -0.164 [-0.210, -0.116] (1.00) | -0.124 [-0.157, -0.092] (1.00) | -0.033 [-0.051, -0.015] (1.00) | -0.345 [-0.519, -0.157] (1.00) | +0.112 [+0.078, +0.147] (0.00) | - |
| C3F-UGT - C3F | unified (calibrated) GT versus maxabs in training | -0.277 [-0.349, -0.198] (1.00) | +0.167 [+0.099, +0.235] (0.00) | -0.211 [-0.287, -0.132] (1.00) | -0.255 [-0.338, -0.183] (1.00) | -0.036 [-0.056, -0.016] (1.00) | -0.005 [-0.009, -0.002] (1.00) | -0.025 [-0.083, +0.033] (0.77) | +0.205 [+0.161, +0.248] (0.00) | +0.228 [+0.194, +0.261] (0.00) | +0.091 [+0.075, +0.107] (0.00) | +0.059 [-0.032, +0.139] (0.09) | -0.081 [-0.114, -0.047] (1.00) | - |
| C3F-UGT - C3F-UGT non-calibrated | scale of the unified GT: calibrated versus non-calibrated | +0.034 [+0.008, +0.062] (0.01) | -0.001 [-0.033, +0.026] (0.53) | +0.019 [-0.007, +0.044] (0.07) | +0.047 [+0.015, +0.077] (0.00) | -0.011 [-0.026, +0.003] (0.96) | -0.007 [-0.009, -0.004] (1.00) | -0.010 [-0.033, +0.013] (0.80) | -0.024 [-0.046, -0.002] (0.99) | +0.027 [+0.008, +0.045] (0.00) | +0.020 [+0.013, +0.027] (0.00) | -0.006 [-0.070, +0.049] (0.59) | -0.012 [-0.035, +0.011] (0.84) | - |
| C3M - C3M L40S (ref.) | noise: same seed, V100 versus L40S | +0.009 [-0.007, +0.026] (0.13) | +0.003 [-0.016, +0.024] (0.36) | +0.036 [+0.020, +0.052] (0.00) | -0.013 [-0.032, +0.005] (0.90) | +0.031 [+0.015, +0.048] (0.00) | +0.010 [+0.007, +0.013] (0.00) | +0.019 [-0.000, +0.040] (0.03) | +0.028 [+0.008, +0.050] (0.00) | -0.005 [-0.022, +0.010] (0.78) | +0.005 [-0.002, +0.011] (0.10) | +0.040 [-0.009, +0.090] (0.06) | -0.002 [-0.013, +0.011] (0.59) | - |
| C2F - C2F s2 | noise: seed 1234 versus 2345 | +0.042 [+0.019, +0.066] (0.00) | +0.000 [-0.019, +0.019] (0.49) | +0.022 [+0.003, +0.039] (0.01) | -0.013 [-0.052, +0.020] (0.76) | +0.060 [+0.039, +0.082] (0.00) | +0.026 [+0.020, +0.033] (0.00) | +0.005 [-0.014, +0.022] (0.30) | +0.021 [+0.007, +0.034] (0.00) | +0.048 [+0.025, +0.072] (0.00) | +0.028 [+0.018, +0.038] (0.00) | -0.053 [-0.114, +0.016] (0.95) | -0.063 [-0.086, -0.042] (1.00) | - |
| C3F - C3F s2 | noise: seed 1234 versus 2345 | +0.036 [+0.014, +0.059] (0.00) | +0.036 [+0.014, +0.057] (0.00) | +0.057 [+0.034, +0.078] (0.00) | -0.002 [-0.027, +0.021] (0.57) | +0.095 [+0.073, +0.116] (0.00) | +0.017 [+0.012, +0.022] (0.00) | -0.026 [-0.052, -0.001] (0.98) | +0.016 [-0.011, +0.042] (0.10) | -0.010 [-0.033, +0.014] (0.83) | -0.006 [-0.017, +0.006] (0.81) | -0.011 [-0.067, +0.036] (0.71) | -0.027 [-0.050, -0.005] (0.99) | - |

## Identities seen per cell (design.json, computed before the numbers)

| cell | steps | seen per domain | seen in total | median exposures |
| --- | --- | --- | --- | --- |
| C3M | 10548 | {'bfm': 392, 'gnm': 1090, 'ict': 5874} | 7356 | 8 |
| C3M | 21096 | {'bfm': 392, 'gnm': 2172, 'ict': 11695} | 14259 | 8 |
| C2M | 10548 | {'bfm': 392, 'ict': 6755} | 7147 | 8 |
| C2M | 21096 | {'bfm': 392, 'ict': 13493} | 13885 | 8 |
| C2F | 10548 | {'bfm': 392, 'ict': 2701} | 3093 | 18 |
| C2F | 21096 | {'bfm': 392, 'ict': 5401} | 5793 | 18 |
| C3F | 10548 | {'bfm': 392, 'gnm': 422, 'ict': 2279} | 3093 | 18 |
| C3F | 21096 | {'bfm': 392, 'gnm': 844, 'ict': 4557} | 5793 | 18 |
| C2F-GNM | 10548 | {'bfm': 392, 'gnm': 2701} | 3093 | 18 |
| C2F-GNM | 21096 | {'bfm': 392, 'gnm': 5401} | 5793 | 18 |
| C3F-UGT | 10548 | {'bfm': 392, 'gnm': 422, 'ict': 2279} | 3093 | 18 |
| C3F-UGT | 21096 | {'bfm': 392, 'gnm': 844, 'ict': 4557} | 5793 | 18 |
| C2F s2 | 10548 | {'bfm': 392, 'ict': 2701} | 3093 | 18 |
| C2F s2 | 21096 | {'bfm': 392, 'ict': 5401} | 5793 | 18 |
| C3F s2 | 10548 | {'bfm': 392, 'gnm': 422, 'ict': 2279} | 3093 | 18 |
| C3F s2 | 21096 | {'bfm': 392, 'gnm': 844, 'ict': 4557} | 5793 | 18 |
| C2F40 | 10548 | {'bfm': 392, 'ict': 1350} | 1742 | 36 |
| C2F40 | 21096 | {'bfm': 392, 'ict': 1350} | 1742 | 71 |
| C3F40 | 10548 | {'bfm': 392, 'gnm': 211, 'ict': 1139} | 1742 | 36 |
| C3F40 | 21096 | {'bfm': 392, 'gnm': 211, 'ict': 1139} | 1742 | 71 |
| G1 | 10548 | {'gnm': 5001} | 5001 | 11 |
| G1 | 21096 | {'gnm': 10000} | 10000 | 11 |
| C3M L40S (ref.) | 10548 | {'bfm': 392, 'gnm': 1090, 'ict': 5874} | 7356 | 8 |
| C3M L40S (ref.) | 21096 | {'bfm': 392, 'gnm': 2172, 'ict': 11695} | 14259 | 8 |

## Run

| cell | run dir (job, GPU) | steps run | blocks (train.log) | peak rss+shmem (GiB) | peak cgroup with page cache (GiB) | --mem |
| --- | --- | --- | --- | --- | --- | --- |
| C3M | `experiments/runs/evidence/e1/train_c3mv_s1234_<job>` (<job>, Tesla V100-SXM3-32GB) | 21096 (intended stop) | 46 of 1785 subjects | 266.7 | 320.0 | 327680M |
| C2M | `experiments/runs/evidence/e1/train_c2m_s1234_<job>` (<job>, Tesla V100-SXM3-32GB) | 21096 (intended stop) | 40 of 1743 subjects | 273.5 | 320.0 | 327680M |
| C2F | `experiments/runs/evidence/e1/train_c2f_s1234_<job>` (<job>, Tesla V100-SXM3-32GB) | 21096 | 4 of 1743 subjects | 272.6 | 320.0 | 327680M |
| C3F | `experiments/runs/evidence/e1/train_c3f_s1234_<job>` (<job>, Tesla V100-SXM3-32GB) | 21096 | 4 of 1743 subjects | 262.1 | 320.0 | 327680M |
| C2F-GNM | `experiments/runs/evidence/e1/train_c2fgnm_s1234_<job>` (<job>, Tesla V100-SXM3-32GB) | 21096 | 4 of 1743 subjects | 196.8 | 240.0 | 245760M |
| C3F-UGT | `experiments/runs/evidence/e1/train_c3fugt_s1234_<job>` (<job>, Tesla V100-SXM3-32GB) | 21096 | 4 of 1743 subjects | 261.0 | 320.0 | 327680M |
| C3F-UGT non-calibrated | `experiments/runs/evidence/e1/train_c3fugtraw_s1234_<job>` (<job>, Tesla V100-SXM3-32GB) | 21096 | 4 of 1743 subjects | 261.7 | 320.0 | 327680M |
| C2F s2 | `experiments/runs/evidence/e1/train_c2fs2_s2345_<job>` (<job>, Tesla V100-SXM3-32GB) | 21096 | 4 of 1743 subjects | 273.8 | 320.0 | 327680M |
| C3F s2 | `experiments/runs/evidence/e1/train_c3fs2_s2345_<job>` (<job>, Tesla V100-SXM3-32GB) | 21096 | 4 of 1743 subjects | 260.6 | 320.0 | 327680M |
| C2F40 | `experiments/runs/evidence/e1/train_c2f40_s1234_<job>` (<job>, Tesla V100-SXM3-32GB) | 21096 | 1 of 1742 subjects | 261.1 | 320.0 | 327680M |
| C3F40 | `experiments/runs/evidence/e1/train_c3f40_s1234_<job>` (<job>, Tesla V100-SXM3-32GB) | 21096 | 1 of 1742 subjects | 249.3 | 320.0 | 327680M |
| G1 | `experiments/runs/evidence/e1/train_g1_s1234_<job>` (<job>, Tesla V100-SXM3-32GB) | 21096 | 6 of 1667 subjects | 162.9 | 240.0 | 245760M |

## Checks

| check | value | expected |
| --- | --- | --- |
| hifi 10548: cells present (same rows, same subjects) | ['c3mv', 'c2m', 'c2f', 'c3f', 'c2fgnm', 'c3fugt', 'c3fugtraw', 'c2fs2', 'c3fs2', 'c2f40', 'c3f40', 'g1', 'c3ml']; 100 subjects, 148500 rows | - |
| hifi 21096: cells present (same rows, same subjects) | ['c3mv', 'c2m', 'c2f', 'c3f', 'c2fgnm', 'c3fugt', 'c3fugtraw', 'c2fs2', 'c3fs2', 'c2f40', 'c3f40', 'g1', 'c3ml']; 100 subjects, 148500 rows | - |
| devfs 10548: cells present (same rows, same subjects) | ['c3mv', 'c2m', 'c2f', 'c3f', 'c2fgnm', 'c3fugt', 'c3fugtraw', 'c2fs2', 'c3fs2', 'c2f40', 'c3f40', 'g1', 'c3ml']; 100 subjects, 148500 rows | - |
| devfs 21096: cells present (same rows, same subjects) | ['c3mv', 'c2m', 'c2f', 'c3f', 'c2fgnm', 'c3fugt', 'c3fugtraw', 'c2fs2', 'c3fs2', 'c2f40', 'c3f40', 'g1', 'c3ml']; 100 subjects, 148500 rows | - |
| flame 10548: cells present (same rows, same subjects) | ['c3mv', 'c2m', 'c2f', 'c3f', 'c2fgnm', 'c3fugt', 'c3fugtraw', 'c2fs2', 'c3fs2', 'c2f40', 'c3f40', 'g1', 'c3ml']; 100 subjects, 148500 rows | - |
| flame 21096: cells present (same rows, same subjects) | ['c3mv', 'c2m', 'c2f', 'c3f', 'c2fgnm', 'c3fugt', 'c3fugtraw', 'c2fs2', 'c3fs2', 'c2f40', 'c3f40', 'g1', 'c3ml']; 100 subjects, 148500 rows | - |
| hifi C3M 10548: embeddings versus latent_distance, max |diff| | 6.06e-07 | < 1e-4 |
| hifi C3M 21096: embeddings versus latent_distance, max |diff| | 6.02e-07 | < 1e-4 |
| hifi C2M 10548: embeddings versus latent_distance, max |diff| | 7.00e-07 | < 1e-4 |
| hifi C2M 21096: embeddings versus latent_distance, max |diff| | 7.40e-07 | < 1e-4 |
| hifi C2F 10548: embeddings versus latent_distance, max |diff| | 6.71e-07 | < 1e-4 |
| hifi C2F 21096: embeddings versus latent_distance, max |diff| | 7.02e-07 | < 1e-4 |
| hifi C3F 10548: embeddings versus latent_distance, max |diff| | 6.08e-07 | < 1e-4 |
| hifi C3F 21096: embeddings versus latent_distance, max |diff| | 5.99e-07 | < 1e-4 |
| hifi C2F-GNM 10548: embeddings versus latent_distance, max |diff| | 5.89e-07 | < 1e-4 |
| hifi C2F-GNM 21096: embeddings versus latent_distance, max |diff| | 5.97e-07 | < 1e-4 |
| hifi C3F-UGT 10548: embeddings versus latent_distance, max |diff| | 5.94e-07 | < 1e-4 |
| hifi C3F-UGT 21096: embeddings versus latent_distance, max |diff| | 6.04e-07 | < 1e-4 |
| hifi C3F-UGT non-calibrated 10548: embeddings versus latent_distance, max |diff| | 5.76e-07 | < 1e-4 |
| hifi C3F-UGT non-calibrated 21096: embeddings versus latent_distance, max |diff| | 6.07e-07 | < 1e-4 |
| hifi C2F s2 10548: embeddings versus latent_distance, max |diff| | 7.08e-07 | < 1e-4 |
| hifi C2F s2 21096: embeddings versus latent_distance, max |diff| | 7.03e-07 | < 1e-4 |
| hifi C3F s2 10548: embeddings versus latent_distance, max |diff| | 5.88e-07 | < 1e-4 |
| hifi C3F s2 21096: embeddings versus latent_distance, max |diff| | 6.47e-07 | < 1e-4 |
| hifi C2F40 10548: embeddings versus latent_distance, max |diff| | 6.83e-07 | < 1e-4 |
| hifi C2F40 21096: embeddings versus latent_distance, max |diff| | 7.02e-07 | < 1e-4 |
| hifi C3F40 10548: embeddings versus latent_distance, max |diff| | 5.87e-07 | < 1e-4 |
| hifi C3F40 21096: embeddings versus latent_distance, max |diff| | 6.01e-07 | < 1e-4 |
| hifi G1 10548: embeddings versus latent_distance, max |diff| | 6.20e-07 | < 1e-4 |
| hifi G1 21096: embeddings versus latent_distance, max |diff| | 6.04e-07 | < 1e-4 |
| hifi C3M L40S (ref.) 10548: embeddings versus latent_distance, max |diff| | 6.06e-07 | < 1e-4 |
| hifi C3M L40S (ref.) 21096: embeddings versus latent_distance, max |diff| | 6.08e-07 | < 1e-4 |
| NoW C3M 10548: tau recomputed versus the cell's concordance.csv | 0.339015 / 0.339015 | equal |
| NoW C3M 21096: tau recomputed versus the cell's concordance.csv | 0.386364 / 0.386364 | equal |
| NoW C2M 10548: tau recomputed versus the cell's concordance.csv | 0.198864 / 0.198864 | equal |
| NoW C2M 21096: tau recomputed versus the cell's concordance.csv | 0.145833 / 0.145833 | equal |
| NoW C2F 10548: tau recomputed versus the cell's concordance.csv | 0.183712 / 0.183712 | equal |
| NoW C2F 21096: tau recomputed versus the cell's concordance.csv | 0.231061 / 0.231061 | equal |
| NoW C3F 10548: tau recomputed versus the cell's concordance.csv | 0.299242 / 0.299242 | equal |
| NoW C3F 21096: tau recomputed versus the cell's concordance.csv | 0.274621 / 0.274621 | equal |
| NoW C2F-GNM 10548: tau recomputed versus the cell's concordance.csv | 0.109848 / 0.109848 | equal |
| NoW C2F-GNM 21096: tau recomputed versus the cell's concordance.csv | 0.094697 / 0.094697 | equal |
| NoW C3F-UGT 10548: tau recomputed versus the cell's concordance.csv | 0.357955 / 0.357955 | equal |
| NoW C3F-UGT 21096: tau recomputed versus the cell's concordance.csv | 0.244318 / 0.244318 | equal |
| NoW C3F-UGT non-calibrated 10548: tau recomputed versus the cell's concordance.csv | 0.363636 / 0.363636 | equal |
| NoW C3F-UGT non-calibrated 21096: tau recomputed versus the cell's concordance.csv | 0.253788 / 0.253788 | equal |
| NoW C2F s2 10548: tau recomputed versus the cell's concordance.csv | 0.236742 / 0.236742 | equal |
| NoW C2F s2 21096: tau recomputed versus the cell's concordance.csv | 0.212121 / 0.212121 | equal |
| NoW C3F s2 10548: tau recomputed versus the cell's concordance.csv | 0.310606 / 0.310606 | equal |
| NoW C3F s2 21096: tau recomputed versus the cell's concordance.csv | 0.221591 / 0.221591 | equal |
| NoW C2F40 10548: tau recomputed versus the cell's concordance.csv | 0.219697 / 0.219697 | equal |
| NoW C2F40 21096: tau recomputed versus the cell's concordance.csv | 0.202652 / 0.202652 | equal |
| NoW C3F40 10548: tau recomputed versus the cell's concordance.csv | 0.373106 / 0.373106 | equal |
| NoW C3F40 21096: tau recomputed versus the cell's concordance.csv | 0.348485 / 0.348485 | equal |
| NoW G1 10548: tau recomputed versus the cell's concordance.csv | -0.045455 / -0.045455 | equal |
| NoW G1 21096: tau recomputed versus the cell's concordance.csv | 0.119318 / 0.119318 | equal |
| NoW C3M L40S (ref.) 10548: tau recomputed versus the cell's concordance.csv | 0.299242 / 0.299242 | equal |
| NoW C3M L40S (ref.) 21096: tau recomputed versus the cell's concordance.csv | 0.346591 / 0.346591 | equal |
| HIFI3D C3M L40S 10548 nocrop_cross: re-evaluated on A100 versus curve.md (L40S), |diff| of the point | 5.20e-05 | ~0 (evaluation hardware) |
| HIFI3D C3M L40S 10548 all_cross: re-evaluated on A100 versus curve.md (L40S), |diff| of the point | 4.93e-05 | ~0 (evaluation hardware) |
| HIFI3D C3M L40S 10548 subject_pair_mean: re-evaluated on A100 versus curve.md (L40S), |diff| of the point | 3.71e-05 | ~0 (evaluation hardware) |
| HIFI3D C3M L40S 21096 nocrop_cross: re-evaluated on A100 versus curve.md (L40S), |diff| of the point | 7.01e-06 | ~0 (evaluation hardware) |
| HIFI3D C3M L40S 21096 all_cross: re-evaluated on A100 versus curve.md (L40S), |diff| of the point | 3.65e-05 | ~0 (evaluation hardware) |
| HIFI3D C3M L40S 21096 subject_pair_mean: re-evaluated on A100 versus curve.md (L40S), |diff| of the point | 1.03e-05 | ~0 (evaluation hardware) |
| HIFI3D unified GT fb_rigid_icp_chamfer (10548 steps) versus e8/methods_spearman.csv, |diff| of the point | 7.11e-08 | ~0 |
| HIFI3D unified GT fb_nicp_p2tri (10548 steps) versus e8/methods_spearman.csv, |diff| of the point | 4.07e-08 | ~0 |
| HIFI3D unified GT scale_e036 (10548 steps) versus e8/methods_spearman.csv, |diff| of the point | 3.42e-05 | ~0 |
| HIFI3D unified GT fb_rigid_icp_chamfer (21096 steps) versus e8/methods_spearman.csv, |diff| of the point | 7.11e-08 | ~0 |
| HIFI3D unified GT fb_nicp_p2tri (21096 steps) versus e8/methods_spearman.csv, |diff| of the point | 4.07e-08 | ~0 |
| HIFI3D unified GT scale_e072 (21096 steps) versus e8/methods_spearman.csv, |diff| of the point | 1.19e-05 | ~0 |
| hifi recognition C3M L40S 10548: A100 versus data_scale_ood/arcface_vs_scale_hifi3d/recognition.csv, max |diff| | 1.00e-03 | ~0 |
| hifi recognition C3M L40S 21096: A100 versus data_scale_ood/arcface_vs_scale_hifi3d/recognition.csv, max |diff| | 1.28e-04 | ~0 |
| fv recognition C3M L40S 10548: A100 versus data_scale_ood/fvexpr_partial/recognition.csv, max |diff| | 8.38e-06 | ~0 |
| NoW C3M L40S 10548: A100 versus now_eval_scale_e036 | 0.00e+00 | ~0 |
| NoW C3M L40S 21096: A100 versus now_eval_scale_e072 | 1.89e-03 | ~0 |

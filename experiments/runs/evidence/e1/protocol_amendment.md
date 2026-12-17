> English translation of the original protocol file experiments/runs/evidence/e1/protocol_amendment.md; original SHA-256 48d92c68d4d314e367b9c9c3f88ce53557e5b813b2e189285b62cec5be92180d. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# E1, amendment 1 to the protocol (written BEFORE any number of the new cells)

8 October 2026, evening. It refers to `protocol.md` (sha256 493941994cd41864d2d2b815ca257e53bf6cc46913b075c1aec7155a3deb29f6,
recorded in `protocol.sha256` at 13:30 UTC), which stays unchanged. Written after the internal review (blocking objections on the design) and the decisions of the lead author, when no new E1 cell had a checkpoint or a
number yet: the only existing numbers are those of C3M on L40S (at-scale run 1060130, already in
`experiments/runs/data_scale_ood/curve.md`) and those of the plumbing smoke tests (which produce no test metrics). Where this
file and the original version diverge, this file prevails. The sha256 of this file is in `protocol_amendment.sha256`.

## 1. Cells and hardware

- **All cells are trained on V100** (PyTorch 24.10 container): C2M, C2F, C3F, C2F-GNM, C3F-UGT, the second seeds C2F-s2
  and C3F-s2, C2F40, C3F40, G1 and **C3M redone on V100** (same split as the at-scale run, K=46, stopped at epoch 72).
  The evaluations all run on the A100s.
- **The C3M of the rule is the one redone on V100.** The C3M on L40S (1060130) remains only as a reference.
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
- FaceScape dev and FLAME: with the unified GT of the evaluation set, if it is provided in the
  format of `experiments/zs3dmm`; otherwise "-".

**Declared question:** when training on the unified GT, does the model reach the baselines with alignment on that GT?
- Comparison: C3F-UGT - ICP+Chamfer (`rigid_icp_chamfer` of faceBench) with the unified GT of HIFI3D, `nocrop_cross`,
  on the rows where the baseline is finite.
- **REACHES** if the 95% CI of the difference includes 0 or is entirely positive (upper bound >= 0); **NO** otherwise.
- Alongside, descriptive: C3F-UGT - NICP P2Tri, and C3F-UGT - C3F with both GTs.

## 5. Unchanged

Domains and measures of `protocol.md`, CIs (1000 per-subject replicates, seed 1234), "one seed per cell" except for
the second seeds above, declared limitations.

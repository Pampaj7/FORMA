> English translation of the original protocol file experiments/runs/evidence/e1/protocol.md; original SHA-256 493941994cd41864d2d2b815ca257e53bf6cc46913b075c1aec7155a3deb29f6. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# E1: 3DMM variety versus quantity of identities (protocol, written BEFORE the numbers)

8 October 2026, before any training or evaluation of the new cells. Plan: `paper/PLAN_MASSIVE.md`,
section 13. Code in `experiments/evidence/e1_factorial/`, runs and results in `experiments/runs/evidence/e1/`.
This file is not modified after the numbers: `e1_summarize.py` copies it at the top of `summary.md`.

## Reading rule (decided by the lead author, declared here before the numbers)

**Variety is supported if C3F - C2F and C3M - C2M are both > 0 on the graded distance
`nocrop_cross` of HIFI3D, with the 95% CI excluding 0.**

How it is applied, with no room for interpretation afterwards:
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
| C3M | BFM 392 + ICT 54,008 (4,008 ICT-5000 + 50,000 new) + GNM 10,000 | at-scale run 1060130, checkpoints epoch036 / epoch072: no new training |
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
(`design.md`, computed with the trainer's functions). By construction C2M sees almost as many (97%). The F cells see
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

> English translation of the original protocol file experiments/runs/evidence/trainer_v3/ablation_protocol.md; original SHA-256 b68df254bdaeca12d6f705f4033be649c6d30df4e08b766646ca524019354f13. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# Ablations of trainer v3: protocol declared before the numbers

Written on 8 October 2026 by decision of the lead author, BEFORE launching any
arm and before any metric. The sha256 fingerprint of this file is in `ablation_protocol.sha256`; every later change
goes into a dated, separate amendment, without touching this file.

## Question

Which flags of trainer v3 to adopt in the massive run, with respect to the v2 default (per-vertex centring and mean
pooling, maxabs scale, current sampler, maxabs GT with single-domain batches, v2 loss).

## Arms (one job each, trainer v3, `v3_work/trainer/train_v3.py`)

| arm | flags with respect to ctrl | question |
|---|---|---|
| ctrl | none (default = v2) | reference; cross-check with the E1 C3F cell |
| area | `--area on`: centring, sqrt(area) scale and mean pooling weighted by area (mass) | E7 |
| arearobust | `--area robust --area-robust smooth`: as area, areas on the low-pass geometry (64 eigenvectors) | E7 |
| bal | `--sampler balanced --domain-alpha 0`: steps uniform across domains | E5 |
| ugtmix | `--gt unified --sampler balanced --domain-alpha 1 --batch-domains mixed`: unified GT, multi-domain batches | GT as target |

`ugt` (single-domain unified GT) is not launched: it is covered by the E1 C3F-UGT cell.

## What stays the same in all arms

- Data and order: those of the E1 C3F cell (`experiments/evidence/e1_factorial/split_c3f.json`: 392 BFM, 844 GNM,
  4,557 ICT; spec of the at-scale run with 4 blocks, `block_seed` 1234, BFM resident with 8.87% of the steps).
- Steps: T = 21,096, S = 293 per epoch, 72 epochs; constant lr 1e-4 (the halving of the at-scale run, at step
  81,747, is not reached); recipe v1 of the at-scale run (`experiments/data_scale/recipe_v1.sh`); seed 1234.
- Checkpoints and online eval at epochs 36 and 72 (steps 10,548 and 21,096); EMA of the weights 0.999.
- Operators: computed ONCE (pre-pass with the vectorized `build_grad` of E9) and read by all arms from the same
  store; no arm redoes the pre-pass, so the eigenvector signs are the same for all.
- Sequential forward with `--fast-data` (same tensors and same gradients as v2, verified).
- Hardware: A100s of <host> (`-p <partition> --qos=<qos> --requeue`), tested resume from checkpoint
  (real requeue, trajectory identical bit for bit on data with identical operators).

## Evaluation

For each arm, at steps 10,548 and 21,096, with the EMA weights (`epoch036_ema.pth`, `epoch072_ema.pth`), with the
existing pipelines unchanged (`experiments/zs3dmm/zs_zeroshot.sbatch` via `v3_work/trainer/eval_v3.py`, clean scenario):

- FaceScape dev (`datasets/DEV_FACESCAPE/`, `experiments/zs3dmm/dev_facescape_env.sh`);
- HIFI3D, graded distance without crop with the two GTs: maxabs and unified (`datasets/UNIFIED_GT/eval/`); rank-1;
- FaceVerse with expressions (BFM convention, `_flip`): rank-1;
- NoW: tau.

## Primary criterion and adoption rule

- **Dev score:** on FaceScape dev, mean of the graded Spearman without crop (neutral view, maxabs GT) and the rank-1
  with expressions without crop (definition in `experiments/runs/evidence/dev_facescape/results.md`), at the LAST EMA
  checkpoint (21,096 steps). The checkpoint at 10,548 is only descriptive.
- **Arm - ctrl difference:** paired, on the same bootstrap replicates (1,000, subjects resampled with replacement,
  seed 1234, as in `experiments/zs3dmm/zs_summarize.py` and `zs_expr_summarize.py`), 95% percentile CI.
- **A flag is adopted if:**
  1. the dev score rises by AT LEAST 0.03 with respect to ctrl, with the 95% CI of the difference excluding 0; and
  2. no other metric (HIFI3D graded with maxabs GT, HIFI3D graded with unified GT, FaceVerse with expressions
     rank-1) drops by MORE than 0.05 with respect to ctrl (point estimate).
- **Otherwise the v2 default is kept.** NoW and the HIFI3D rank-1 are reported, they do not enter the rule.
- area and arearobust are both judged against ctrl; if both pass, the one with the higher dev score is adopted.

## Declared limitations

- A single seed per arm: the between-seed variability is not estimated (the CIs are only over the test subjects).
- The ctrl versus E1 C3F cross-check compares different trainers on the same subjects, order and steps, but with
  operators recomputed separately (eigenvector signs) and on different GPUs (A100 versus V100): agreement within the
  noise is expected, not identity.
- The area/arearobust arms also change the input scale: the sigmas of the training noise stay in frame units, so the
  relative amplitude of the noise is not identical to ctrl.

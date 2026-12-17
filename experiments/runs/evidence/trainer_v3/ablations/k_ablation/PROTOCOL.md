> English translation of the original protocol file experiments/runs/evidence/trainer_v3/ablations/k_ablation/PROTOCOL.md; original SHA-256 8b775a93b1b099c01c22b2818ebc15f86fc8814c99fc3e310d1b69be69c05389. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# k_eig ablation 64 / 128 / 256: protocol declared before the FR/SR numbers

Written on 10 October 2026 at the request of the lead author, BEFORE computing any FR/SR
metric of the k arms. The sha256 fingerprint of this file is in the message of the commit that adds it; every later
change goes into a dated, separate amendment, without touching this file.

What was already visible when this protocol was written: the seconds per step of k64 and k128 (0.82 and 0.99 s/step, A100) and the
final lines of the training logs of robal_k128 (online BFM eval: sp_clean 0.769, aucR 0.972 at 21,096 steps). Not
opened: the metrics of the old evals of k64 and k128 (maxabs GT, `c3f_eval/*/scale_v3robal_k*`), nor any number with
the FR or SR GT of these arms.

## Question

How many eigenvectors of the DiffusionNet operator (k_eig) to use in the massive run: 64, 128 (the current state) or
256.

## Arms (trainer v3, recipe robal = arearobust + bal, seed 1234)

| arm | job | operators |
|---|---|---|
| robal_k128 | training 1065293 | C3F store of <host> (k 128, CPU pre-pass of `prepass_v3.py`) |
| robal_k64 | training 1065295 | same store, first 64 eigenvectors (`v3_work/stream/ktrunc.py`) |
| robal_k256 | to be launched | C3F store at k 256: same geometry, same pre-pass (`ops_areanorm`), k_eig 256 |

The same in all: data, split, blocks and order of the C3F cell, T = 21,096 steps, S = 293, EMA checkpoints at epochs
36 and 72, A100s of <host>, `--resume auto` with `--requeue`. The model has no parameters that depend on k.

## Evaluation

Embeddings of the EMA checkpoints `epoch072_ema.pth` (primary) and `epoch036_ema.pth` (descriptive only), with the
operators of the eval views at the same k as the training (k64: the first 64 of k128; k256: computed at k 256).
Metrics and rows of `v3_work/trainer/tools/fact_paired.py` (imported, not modified), computed by
`v3_work/trainer/tools/k_ablation_summary.py`:

- domains and groups: HIFI3D `nocrop_cross`, FaceScape dev `nocrop_cross` (neutral view), FaceVerse with expressions
  `mesh_pair_nocrop`; rows, GT and seed of `fact_paired.rows_for`;
- measure: graded Spearman between ||z_i - z_j|| and the GT, with GT **FR**, **SR** and **maxabs**;
- common mask per domain (rows with all distances finite, `fact_paired` columns included), so that the rows are those
  of `factorized_paired.csv`;
- 95% percentile CI with 1,000 per-subject bootstrap replicates, seed of the domain as in `fact_paired.main`;
- paired deltas on the same replicates: k64 - k128, k256 - k128 and k256 - k64.

## Adoption rule (checkpoint at 21,096 steps)

Start from the smallest k, k* = 64, and go up in order (128, then 256). A larger k replaces k* only if ALL of the
following hold:

1. **Gain:** on HIFI3D, the Spearman with GT FR **or** with GT SR rises by at least **0.03** (delta k - k*, point
   estimate) and the **lower bound of the paired 95% CI is > 0**;
2. **No loss elsewhere:** in none of the other cells (HIFI3D, FaceScape dev, FaceVerse x FR, SR, maxabs) does the
   delta k - k* fall below **-0.03** (point estimate);
3. **Cost sustainable for the massive run:**
   - time: s/step of the training of k (mean over epochs 2-72 in `train.log`, same hardware) at most **1.25 x** that
     of k*;
   - disk: the operator store of the massive run at k (bytes per mesh from the index of the C3F store at k, times the
     number of meshes of the massive run) fits on the local disk of the training node leaving at least 10% free, and
     does not take space away from the rule of 300 GB free on CephFS. If at the time of the decision the volume of the
     massive run is not fixed, the cost is "not demonstrated" and criterion 3 is not satisfied.

Otherwise k* is kept. The checkpoint at 10,548 steps and the rest are descriptive, they do not enter the rule.

## Declared limitations

- **A single seed (1234).** The CIs cover the sampling of the eval subjects, not the between-seed variability of the
  training: a difference of 0.03 can be of the same order as that between two seeds of the same recipe. A positive
  outcome is an indication to be confirmed with a second seed before the massive run, not a proof.
- k64 is a truncation of k128 and k128 coincides with the first 128 of k256 within the ARPACK tolerance (checked on a
  sample in `bench_k256.json`, measurement in progress at the time of writing): the arms differ only in k, not in the computation
  of the eigenvectors. If the check fails, this is declared in the results.
- The head is the standard one (single z, maxabs GT in training): FR and SR measure how well the same z orders the
  pairs according to the two GTs, not a factorized head.

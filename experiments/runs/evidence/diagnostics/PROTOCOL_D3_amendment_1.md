> English translation of the original protocol file experiments/runs/evidence/diagnostics/PROTOCOL_D3_amendment_1.md; original SHA-256 3f75da659ffca2bb168dafee7f4d113c1a4369ddfe63e579fcd587ad4e652c1a. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# Diagnostic D3, amendment 1 (before the D3 numbers): leave-one-generator-out design, heads (i)-(iii)

Written on 11 October 2026 at the request of the lead author, after the protocol
(`PROTOCOL_D3.md`, sha256 `c75619e6...`, commit <commit>) and BEFORE any D3 number: no head has been evaluated, no D3
Spearman or delta exists. The sha256 fingerprint of this file is in the message of the commit that introduces it and in
`PROTOCOL_D3_amendment_1.sha256`. Reason: the facts found by the internal review on D1/D2 (sec. 1) make the
design of the protocol partly predictable and partly wrong. The new design (sec. 2-7) REPLACES that of the protocol
where sec. 2 says so.

**What was computed after the protocol** (no D3 number):
- FaMoS TRAIN (sec. 3 (b) of the protocol, unchanged): meshes, table, GT and operators (job 1068058; K3 passes,
  deviation 3.1e-7 mm), embeddings of the three arms (job 1068061, which failed after the first arm with code 127 at the
  start of singularity on <host>, and job 1068067 with the repeated attempts);
- embeddings of C3M e123 on neutral FaceVerse (job 1068067, step `fvn` of `eval_body.sh`); that step also writes, by
  default, `d3/fvn/form/v3factorizedc3me123/form_spearman.csv` and `form_eval.json` (Spearman of d_P and d_F of the arm,
  REFERENCE values, not of a head): they were not read when this amendment was written;
- technical probes: job 1068062 (loading of the domains and fit timings, no Spearman printed), job 1068087 (coverage of
  the scale tables and non-evaluated subjects of the pools, sec. 3);
- the `stats` job of the old design (1068068) was cancelled before it started: no log, no output.

## 1. Facts and numbers already seen (previews by the internal review, declared)

Previews by the internal review on D1/D2, in `<local-path>` (outside
the repo: `d1_probe.json`, `d2_exp*.json`, `d2_variety*.json`, `audit-*.out`). They are ridge probes on the GT vectors
(the D2 probe), not the heads of this amendment; s1234 / s2345 where both exist:
- **P1 domains.** FaceScape dev, HIFI3D and FaceVerse are NOT real data: they are samples of 3DMMs (FaceScape bilinear
  v1.6, AI-NEXT, FaceVerse simple v2). The only real domain is FaMoS. The words "real" in the protocol (sec. 1, 3, 8:
  "real FaceScape", "real -> real") are wrong and are corrected here: FaceScape, HIFI3D and FaceVerse are "3DMMs not
  seen by the arms"; "real" is only FaMoS.
- **P2 seen generators.** In-domain probe minus d_P: ict +0.001 / -0.006, gnm -0.005 / 0.000; subdivided FLAME 2023:
  probe 0.913 / 0.907 against d_P 0.806. The gap belongs to the head and depends on the generator.
- **P3 transfer.** FaceScape -> HIFI3D SR 0.598 / 0.523 against d_P 0.622 / 0.613; HIFI3D -> FaceScape 0.653 /
  0.675 against 0.747 / 0.753; joint probe 50 + 50: FaceScape 0.842 / 0.833, HIFI3D 0.725 / 0.691. FLAME ->
  FaceScape 0.797 (s1234, d_P 0.747), FLAME -> HIFI3D 0.567 (d_P 0.622); ict + gnm + FLAME -> FaceScape 0.834 / 0.825,
  -> HIFI3D 0.612 / 0.593; ict + gnm + FLAME + HIFI3D -> FaceScape 0.816 / 0.800; ict + gnm + FLAME + FaceScape ->
  HIFI3D 0.606 / 0.585; FaceScape + HIFI3D -> FLAME 0.823 / 0.822 (d_P 0.806); ict + gnm + FaceScape + HIFI3D ->
  FLAME 0.837 / 0.816. On HIFI3D no source helps.
- **P4 unsupervised alignments** (covariance of the test domain): CORAL 0.39-0.59 on FaceScape (d_P 0.745 / 0.751)
  and 0.37-0.50 on HIFI3D (0.619 / 0.611); whitenings 0.38-0.62. Mahalanobis with the inverse of the WITHIN-subject
  covariance estimated on the test domain with the subject labels: FaceScape 0.792-0.813 (+0.05 / +0.07), HIFI3D
  0.567-0.632 (from -0.044 to +0.012).
- **P5 invariance.** FaceScape: probe trained on the original meshes only 0.851 / 0.853 against 0.889 / 0.886 (about
  0.04 of the gain is invariance to discretization); d_P on the original-original rows 0.777 / 0.777 and on the
  embeddings averaged over the labels 0.801 / 0.791 (crossed rows 0.745 / 0.751); probe 0.891 / 0.888 and 0.898 /
  0.894. HIFI3D: d_P 0.619 / 0.611 (crossed), 0.639 / 0.622 (original), 0.636 / 0.621 (averaged); probe 0.717 /
  0.696, 0.723 / 0.701, 0.725 / 0.703.
- **P6 rule.** For supervision and statistics of FaceScape, HIFI3D and FaceVerse only NON-evaluated subjects of the
  pools are used, never the 100 test subjects.

**What is therefore predictable** (written now): on HIFI3D the LOGO head probably does not pass (P3); on FaceScape a
head with FLAME among the sources probably gains (P3); on FLAME the 3DMM sources give +0.01-0.03 to the probes (P3);
CORAL worsens (P4). The rule of sec. 6 is fixed knowing this.

## 2. What changes and what remains of the protocol

REPLACED: sec. 1 (questions: sec. 4 and 6 here), sec. 3 (training domains: the sources of sec. 3 here; the FaMoS TRAIN
pipeline, already run, remains), sec. 5 (only CORAL remains, exploratory, sec. 4 here; whitening (e') is dropped), sec.
8 (readings R_A, R_S, R_E: sec. 6 here). REMAINING: sec. 2 (arms, embeddings, d_P, `form_cal`, B), sec. 4 (head
family, loss, start, optimizer, grid, choice, refit, c_h; only the folds change, sec. 4 here), sec. 6 (views
FaceScape, HIFI3D, FaceVerse: rows, masks, seeds, bootstrap), sec. 7 (checks, extended in sec. 7 here), sec.
9-10.

## 3. Sources for the head

| source | generator | subjects x labels | embeddings | GT d_P |
|---|---|---|---|---|
| `bfm`, `ict`, `gnm` | synthetic held-out data of D1 (seen by the arms) | 100 x 5 each | calibration (`calib_heldout`) | `c3f/gt_sr.npz` x `dP_per_unit` |
| `flame2023_s1` | FLAME 2023 Open, D1 (subdivided) | 200 x 5 | `d1/emb` | `d1/gt_flame2023_s1.npz` |
| `facescape` | FaceScape bilinear v1.6, NON-evaluated pool | 200 x 5 | NEW | `CANONICAL_GT/eval/facescape_sr.npz` x `dP_per_unit` |
| `hifi3d` | AI-NEXT (HIFI3D), NON-evaluated pool | 200 x 5 | NEW | `hifi3d_sr.npz` |
| `faceverse` | FaceVerse simple v2, NON-evaluated pool (neutral meshes) | 200 x 5 | NEW | `faceverse_sr.npz` |
| `famos` | FaMoS TRAIN, real | 80 x 5 | `d3/famos/emb` | `d3/famos/gt_famos.npz` |

**Non-evaluated pools.** Each pool has 500 identities (`id9x0000`-`id9x0499`); the 100 evaluated ones are those of
`zs_stage.select_subjects(seme 1234)`, i.e. the subjects of the official stores; the sources are **the first 200 by
id among the 400 non-evaluated ones** (from `id9x0000` to `id9x0248`, job 1068087). The meshes are the SAME files as
`eval_view/npz` (the 6 topologies of `make_zs_topologies.py` exist for the whole pool; here without crop), staged as in
`zs_stage.py` (FaceVerse with `--flip-faces`: F[:, ::-1], as in the official neutral stores); operators `areanorm`
k_eig 128; embeddings `eval_v3.py -- zs_embed.py` with the D1 arguments and the official scale tables of the views
(`factorized/scale_tables/devfs_eval.npz`, `hifi3d_eval.npz`, `faceverse_neutral/scale_tables/fv_eval.npz`: they
cover all 3,000 meshes of each pool). **Why 200 and not 400** (measured estimate): the operators weigh 70, 50 and 170
MB per subject with 6 topologies (FaceScape, HIFI3D, FaceVerse; existing caches), so 400 per pool are about 98 GB of
temporary space; the FaceVerse embedding costs about 1.1 s per mesh on A100 (job 1068067), so about 3 GPU-hours for
400 per pool and three arms; the CV costs like n^2 per block (about 3 times). 200 halves everything and already gives
each pool twice the subjects of bfm, ict, gnm. **Control subjects**: the first 5 EVALUATED subjects of each pool
(sorted) go through the same pipeline ONLY for check K7 (embedding against the official store); never in heads or
statistics.

## 4. Targets, LOGO scheme, heads

**Primary targets** T: `facescape` (the 100 evaluated subjects, `nocrop_cross` rows of `fact_paired`, 88,725),
`hifi3d` (98,224), `faceverse` (NEUTRAL view `faceverse_neutral`, 99,000), `flame2023_s1` (the 200 identities of D1,
D1 rows: 398,000; bootstrap counts of D1, group 3, seed 20261113). **Secondary**: `faceverse` with expressions (same
head as the neutral one) and `famos` (FaMoS TRAIN as target, 80 persons, rows of different persons and different
labels, 63,200; per-person bootstrap `diag.boot_counts(80, 0, seed=20261123)`: "per-person validation" = the head has
never seen FaMoS and the CI resamples the persons).

**LOGO.** For each target T the head is trained on ALL sources except the generator of T (T = FaceScape, HIFI3D,
FaceVerse: their pool; T = FLAME: `flame2023_s1`; T = FaMoS: `famos`) and evaluated on the test rows of T. Alongside,
for the 4 primary targets, the **"without FaMoS"** variant (all except T and `famos`), to isolate the contribution of
the real data. The test subjects of FaceScape, HIFI3D and FaceVerse are never among the sources (checked).

**Heads.**
- **(i) learned**: the family of the protocol (d_h^2 = alpha^2 ||dx||^2 + ||W dx||^2), stress loss, grid of 31
  configurations, on the blocks of the sources (one per source, equal weights). Per-subject CV WITHIN the sources, 5
  folds x 3 repetitions; **only change**: the folds of each source come from `default_rng(SeedSequence([20261121, q,
  j]))`, j = index of the source in the list (`bfm`, `ict`, `gnm`, `flame2023_s1`, `facescape`, `hifi3d`,
  `faceverse`, `famos`), so that a source has the same folds whatever the other sources are. Score, choice, refit on
  all sources and c_h as in sec. 4 of the protocol (weighted medians, equal weights per source).
- **(ii) within-subject Mahalanobis**, without GT: for each source the residuals of u from the subject mean (5 labels),
  Ledoit-Wolf covariance of the residuals; Sigma_w = mean over the sources; d = ||Sigma_w^{-1/2} du|| x dp_per_unit; c
  from the pairs of the sources (rule of `fact_calib`). Sources only: nothing from the target.
- **(iii) d_P** (and `form_cal`) of the arm: the reference.
- **CORAL, exploratory only** (negative preview, P4): as in sec. 5 of the protocol (reference = mean covariance of bfm,
  ict, gnm), but the covariance of the target comes from the 200 NON-evaluated subjects of its pool (P6: never the test
  subjects), without labels; only for FaceScape, HIFI3D and FaceVerse (FLAME and FaMoS have no separate pool).

## 5. Rows, SR and FR, statistics

- **Crossed rows** (primary): those of sec. 6 of the protocol (and of D1 for FLAME, `diag.rows` for FaMoS).
- **Invariance versus weighting** (descriptive): **original-original** rows (one per pair of test subjects, the two
  `original` meshes) and rows **averaged over the labels** (z = [s, u] averaged over the 5 labels of the subject, one
  row per pair), with the same bootstrap counts as the target. If the gain on the crossed rows is much larger than that
  on the averaged rows, it is invariance; if it is similar, it is weighting.
- **SR and FR separate.** SR: d_h with the SR GT. FR: d_F,h = sqrt((S_i - S_j)^2 + S_i S_j (c_h d_h)^2), S of the
  model, c_h from the sources only, with the FR GT; alongside, **"FR without size"**: d_h read with the FR GT.
- **Bootstrap**: 1000 replicates per target with its counts; mean over the 4 primary targets replicate by replicate
  (disjoint subjects: independent). 95% percentile CI, conditional on the trained heads.
- Paired **deltas**: head - d_P (SR), head d_F - `form_cal` (FR), "without size" head - d_P (both with FR); (i) - (i)
  without FaMoS; head - B (views of `fact_paired`, descriptive).

## 6. Readings (declared here, before the numbers)

**R_LOGO (primary)**: head (i), sources "all except T" (with FaMoS), crossed rows, the 4 primary targets. Per arm:
n_SR = targets with delta SR >= +0.05 and CI > 0; FR_ok = delta FR >= -0.03 (point estimate) on all 4.
- **PASSES**: n_SR >= 3 and FR_ok; **SR YES, FR NO**: n_SR >= 3, not FR_ok; **NO**: n_SR < 3.
- Verdict: the one common to the two seeds (s1234, s2345); different seeds: **UNRESOLVED**. C3M e123 descriptive.
- Alongside: mean SR delta over the 4 targets with CI, and delta and CI per target.
Why: +0.05 with a CI excluding 0 as in the protocol (R3 threshold of D2); "3 out of 4": a head trained once must work
on a new generator in general, not on a single one, and one failure is tolerated (P3 makes the one on HIFI3D likely:
declared); FR on all 4: no target worsened beyond seed noise (sec. 8 of the protocol). **Reading**: PASSES = a linear
head learned on many generators is the cheap lever for the paper; NO = the gap of the head depends on the generator
and does not close with the available sources.

**Secondary** (same rule, descriptive verdicts): (ii) within-subject; (i) without FaMoS. **Contribution of the real
data**: (i) - (i) without FaMoS per target, with CI, no threshold.

**Curve over the number of sources** (secondary): per primary target and arm, head (i) with the hyperparameters chosen
for "all except T" (no new CV: declared) refitted on EVERY subset of k sources among the 7 available, k in {1, 2, 4}
(7, 21 and 35 subsets), and k = 7 (the R_LOGO head); the same for (ii). Point SR delta on the crossed rows of T; for
each k mean, minimum and maximum over the subsets. "The gain grows with the sources" if the mean does not decrease
from k = 1 to 2, 4, 7 on at least 3 targets out of 4 in both seeds (descriptive).

Descriptive: invariance versus weighting, FaceVerse with expressions, FaMoS as target, CORAL, B.

## 7. Added checks

- **K1** extended: references of the arms on FLAME (d_P with SR, `form_cal` with FR, D1 counts) = `d1_spearman.csv`
  (deviation <= 1e-9).
- **K4** extended to the pools: 205 subjects x 5 labels x 3 arms per pool, Z finite, checkpoint of the calibration.
- **K6** extended: pool sources disjoint from the evaluated subjects; the source of T excluded from its head.
- **K7 reproduction**: max |our z - official z| per label on the 5 control subjects of each pool <= 1e-2 (the meshes
  are the same files; in D1 the deviation was <= 3.1e-3 for identical meshes); if it does not pass, the work stops.

Additional outputs: `d3_curve.csv`; pools in `datasets/DIAG_D3/pools` (links, or copies with inverted faces) and
operators in `datasets/V3_OPS_CACHE/diag_d3/pools` (about 50 GB, outside git, deleted at the end of the work),
embeddings in `d3/pools/<pool>/emb` (npz outside git). FaMoS TEST and Ava-256 remain excluded.

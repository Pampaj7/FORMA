> English translation of the original protocol file experiments/runs/evidence/trainer_v3/factorized_protocol_amendment_4.md; original SHA-256 9dfa54965d3103bec0818022d475a3d47d405b4dc9afa3abe71717defe925464. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# factorized_protocol.md, amendment 4 (10 October 2026, 09:15 UTC, BEFORE any computation of this amendment)

Protocol and amendments 1-3 unchanged except for what follows. Status: the uncalibrated numbers of the arms factorized,
factorized2, ctrlfr (C3F) and of C3M are already known (`factorized_results.md` of 10 October, blocking objections of the internal review); dual (s1234, s2345) in training. None of the computations below (calibration, calibrated
columns, size analysis, compositions, deltas on FaMoS, dual rule) was run before the commit of this file.

Reasons (defects established by the internal review): (1) d_P of the factorized arms is not in absolute units
(the stress on u normalizes by the mean, the rank loss widens the latent): on HIFI3D the median of sqrt(S_i S_j) d_P is
4.4 mm in the GT and 8.6-15.7 mm in the models, so d_F overweights shape; (2) the advantage of ctrlfr on HIFI3D FR
coincides with that of the oracle size; (5) the verdict labels used the E12 NICP maxabs (0.367), an obsolete
threshold; (6) oracle size, compositions and FaMoS were missing from the paired deltas.

## 1. Calibration of the d_P scale

- For each model and checkpoint: factorized s1234 and s2345 (21,096 steps), factorized2 s1234 and s2345 (21,096
  steps), factorized C3M e123 and e205; dual s1234 and s2345 (21,096 steps), on u. ONE single scalar c per checkpoint,
  with c x d_P,model approximating the d_P of the GT.
- d_P,model = ||u_i - u_j|| x dp_per_unit of the checkpoint (`eval_factorized.dp_from_ckpt`: dP_per_unit / gt_scale;
  dual: those of the shape GT). d_P,GT = E12 training GT-SR (`datasets/CANONICAL_GT/train/gt_sr_bfm_ict_gnm`, read
  from the identical cut-out `ablations/c3f/gt_sr.npz`) x dP_per_unit: Procrustes distance between pre-shapes at
  centroid size 1, the same definition as the evaluation GT-SR.
- **Data: ONLY synthetic held-out data from training**, never the test domains. Held-out = `heldout` of the split
  (identical in `experiments/data_scale/split_scale_all.json`, C3M, and `ablations/c3f/split.json`, C3F: this is checked), per
  domain (`common.domain_of`): bfm (108), ict (992), gnm (100). 100 subjects per domain: sorted(rng(1234).choice(sorted
  subjects of the domain, 100, without replacement)), all of them for gnm. Meshes: the labels down8k, noisy, original,
  remesh, up60k present in the sources of the C3M spec (no crop, no expressions), RAW geometry (as in
  `build_scale_table.py`: REMESH -> npz_data_topo_500, ICT -> ICT/topo, GNM -> member of the tar). Same pipeline as the
  test domains: operators `areanorm_operators.py` k_eig 128, scale table area_mm2 = u_d^2 area(raw) (E12 frame),
  `eval_v3.py` + `zs_embed.py` with `FORMA_V3_FACTORIZED_OUT=full`, clean scenario, seed 1234.
- Pairs: meshes of DIFFERENT subjects of the SAME domain and with different labels (as in `nocrop_cross`), the three
  domains together.
- **Primary:** c = median(d_P,GT) / median(d_P,model) over the pairs. **Sensitivity:** least squares without
  intercept, c_LS = sum(d_GT d_mod) / sum(d_mod^2), on the same pairs. c per domain is also reported (descriptive).
- Calibrated d_F = sqrt((S_i - S_j)^2 + S_i S_j (c d_P)^2) (same formula, S = exp(s) in mm). The Spearman of d_P alone
  does not depend on c. c is reported for every model; calibrated d_F with the primary c is the reference "form"
  distance of the factorized arms for everything that follows; raw d_F remains reported. For dual, z_F is used raw
  (against ctrlfr); the c of u is reported and does not enter z_F.

## 2. Size analysis

HIFI3D `nocrop_cross`, GT FR, SAME rows, common mask and replicates of `fact_paired.py` (rows and seed of
`experiments/baselines_mm/blmm_eval.py`, 1000 per-subject replicates). o = |delta log S| of the ORACLE size (`oracle_size`,
S of FR).
- **(a) Partial Spearman given the oracle:** in each replicate (rows repeated with the replicate weight) average ranks
  of the method, of the GT and of o; the ranks of the method and of the GT are regressed (least squares with
  intercept) on [1, rank(o), rank(o)^2]; Pearson of the two residuals.
- **(b) Spearman in the low quintile of o:** rows with o <= q20, q20 = 20th percentile of o over the rows of the mask
  (fixed, not recomputed per replicate); Spearman in each replicate over the repeated rows of the subset.
- **(c) Raw Spearman** against two compositions with the d_F formula, d_P = (ICP + Chamfer in cs mode) / CS_ref
  (`baselines_mm/params.json`: mean distance at centroid size 1):
  - "oracle size + ICP cs" (ceiling): S = centroid size of FR (`<set>_centroid_size.npz`);
  - "estimated size + ICP cs" (fair non-oracle competitor): S = robust centroid size of the observed mesh
    (`blmm.mesh_scalars`, the same as `est_cs`).
  The d_P of ICP cs is NOT calibrated (it does not exist on synthetic held-out data; calibrating it on the tests would
  be an oracle): declared limitation, ICP cs is a point-to-point mean after ICP, the GT an RMS without per-pair
  rotation.
- Paired deltas (method - reference) on the same replicates for (a), (b) and raw Spearman, against: ICP + Chamfer in
  mm, NICP on template in mm, per-pair NICP cs, ICP + Chamfer cs, oracle size, estimated size, the two compositions.
- **"Shape beyond size" rule** for an arm (ctrlfr z, factorized and factorized2 calibrated d_F, dual z_F), per seed:
  (a) beats ICP + Chamfer in mm AND per-pair NICP cs, lower bound of the CI of the delta of (a) > 0 for both; AND (c)
  not inferior to "estimated size + ICP cs": lower bound of the CI of the raw delta > -0.03. Verdict "yes" if it holds
  in both seeds, "no" if it fails in both, "discordant" otherwise. (b) descriptive. C3M (one seed) descriptive.
- Repeated as a secondary analysis on FaceScape dev (`nocrop_cross`) and FaMoS TEST (rows of `blmm_eval.famos`,
  block scan gallery -> scan, seed 1234, 15 subjects; FaMoS without NICP on template). Secondary: no rule.

## 3. FaMoS TEST in the paired deltas

Rows of `blmm_eval.famos`, block scan gallery -> scan, GT FR and SR, replicates `famos_eval.bootstrap_counts(15, 1000,
1234)`. Distances of the arms from the latents already computed by `eval_famos_v3.py` (cache `datasets/FAMOS/eval/embeddings/
latent_<tag>full_test_view.npz`, checked against the arm's `graded.csv`). The `chamfer_full` row of the arms' FaMoS
table is the Chamfer of `famos_eval.py` on the patch, NOT the `mm_chamfer` of the baselines: it is renamed without
ambiguity.

## 4. Verdict labels

They are compared with the mm baselines on the same data (paired delta on HIFI3D FR, per seed): "above" if the lower
bound of the CI of the delta > 0, "below" if the upper bound < 0, "level" otherwise, against ICP + Chamfer in mm and
against NICP on template in mm. The E12 NICP maxabs (0.367) and the fraction g are no longer used.

## 5. Dual decision rule (preregistered)

dual is adopted only if, in BOTH seeds (dual against the arm of the same seed, paired deltas on the same rows and
replicates, margin 0.03 on the lower bound of the 95% CI):
1. HIFI3D FR, raw z_F against ctrlfr: lower bound of (z_F - ctrlfr) > -0.03;
2. HIFI3D SR, u against d_P of factorized: lower bound > -0.03; and the partial (a) of z_F against the partial (a) of
   factorized with calibrated d_F: lower bound > -0.03;
3. FaceScape dev (`nocrop_cross`): FR, z_F against the calibrated d_F of factorized, and SR, u against d_P of
   factorized: lower bound > -0.03 for both.
Otherwise, or if the outcome is not resolved (missing rows, incomplete seeds), factorized with calibrated d_F is chosen.
Declared interpretation: the partial (a) of dual is that of its form distance (z_F). As long as the dual rows are
missing, the section prints "pending" (pending).

## Non-regression check

The NON-calibrated d_F of factorized s1234 (21,096 steps) on HIFI3D FR must give back 0.6425 (graded, from
`fact_summary.py`) and 0.6423 (rows of the common mask of `fact_paired.py`), as in the files of 10 October.

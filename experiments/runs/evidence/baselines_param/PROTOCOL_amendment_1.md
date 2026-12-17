> English translation of the original protocol file experiments/runs/evidence/baselines_param/PROTOCOL_amendment_1.md; original SHA-256 3d06ab086fb1844d03300d0adae1d5c00a5a70f949c9a010361d8a1a3b191fda. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# Parametric competitors, amendment 1 (POST HOC): fit without expression, model in the loop, surface error

Written on 10 October 2026 at the request of the lead author, **AFTER seeing the numbers** of
`results.md` (commit <commit>, protocol `PROTOCOL.md` sha256 `0d7444e6...`). It is a **post hoc** amendment: the
motivation is the findings of the internal review (objections), summarized below, not the numbers
themselves. The columns, rows, seeds, replicates and reading rule of the original protocol do NOT change: the original
columns remain the preregistered analysis; those of this amendment are post hoc sensitivity analyses and are read as
such. The sha256 fingerprint of this file is in the message of the commit that introduces it; sec. 8 (values frozen
from the pilot) is added with a later commit, BEFORE any computation on the evaluated views.

Findings of the internal review that motivate the amendment:
1. the free expression absorbs identity (`bp.fit_points`, `bp.py:273-300`): with FLAME psi alone explains more than
   beta alone; on the neutral views the fit "with expression" is a weakened competitor;
2. the NICP -> regression chain is two-stage: the model never enters the correspondences, the NICP errors remain in
   the coefficients;
3. "0 failed fits" measures only the RMS on the points registered by NICP, not the adherence to the input surface;
4. caveat 3 of sec. 2 ("FLAME on FaMoS almost an oracle, upper bound") is refuted by the numbers;
5. the outcome must be stated with its exact scope (sec. 7 below).

## 1. Variant A (`va`): no expression on the neutral views

Neutral views: `hifi3d`, `facescape`, `faceverse_neutral` and `famos`. For FaMoS the gallery scans are the least
expressive frame of each sequence (`expr_mm` of the manifest from 0.21 to 0.46 mm, against 1.2-7.1 mm for the `peak`
frames): they are treated as neutral. Fit: the SAME points registered by NICP (`bp.enroll_model`, same seed; NICP is
deterministic: check in sec. 6), then

    min_{R, t, beta} sum_v ||R (mu_v + B_v beta) + t - y_v||^2 + sigma^2 ||beta||^2,   psi = 0,

and for FLAME the jaw fixed at theta = 0 (the pose of the template). sigma = 1 mm, alternation and stopping as in sec.
3.3 of the protocol (`FIT_ITERS`, `FIT_TOL_MM`).

View with expressions (`faceverse`): free expression and, for FLAME, free jaw as in the protocol, but with the
corrected prior on the expression (below).

**`EXPR_SCALE` (`v3_work/mm/loaders.py:88`) not applied.** The loader declares the distribution of the expression
coefficients of each model as N(0, s^2) on the pool (s = `EXPR_SCALE`: GNM 0.5, FLAME 2023 1.0; it is the sigma with
which the repo generates the expressions). `bp.load_model` (`bp.py:88`) reads the basis but not `expr.scale`, and the
regression uses N(0, 1) on psi. With respect to the protocol this is NOT a bug (sec. 3.3 declares N(0, 1) on identity
and expression), but it is an inconsistency with the prior declared by the repo: for GNM the precision of the prior on
psi is 4 times weaker than declared. In variants A and B the prior on psi is N(0, s^2), i.e. the term
sigma^2 ||psi / s||^2. Effect: only GNM and only where the expression is free (`faceverse`); for FLAME s = 1 and
variant A on `faceverse` coincides with the original fit (check in sec. 6). The original columns stay as
preregistered.

## 2. Variant B (`vb`): model in the loop

It starts from the fit of variant A (beta, psi, theta, R, t) and alternates, for `LOOP_ITERS` outer iterations (fixed
number, no early stop):

1. posed model mesh M = R x(beta, psi, theta) + t on ALL vertices of the region (triangles of the region);
2. correspondences in both directions, point-to-surface (`open3d.t.geometry.RaycastingScene.compute_closest_points`,
   closest point on a triangle):
   - model -> input: the vertices of the template (at most 4096, the same as for NICP) onto the closest point of the
     input mesh (in mm, working frame); discarded if the distance exceeds `LOOP_TAU_MM` or the triangle found has a
     vertex on the border of the input mesh;
   - input -> model: the 4096 points of the NICP input mesh (same seed) onto the closest point of M, expressed in
     barycentric coordinates of the triangle (hence linear in the coefficients); discarded if the distance exceeds
     `LOOP_TAU_MM` or the triangle has a vertex on the border of the region;
3. MAP regression on the correspondences with the same alternation (weighted Umeyama without scale, coefficients in
   closed form, jaw search where it is free), at most `LOOP_INNER` = 5 inner rounds per outer iteration, prior
   `LOOP_SIGMA_MM`^2 (||beta||^2 + ||psi / s||^2). Weights: each direction has total mass N/2 (N = template points),
   i.e. weight 0.5 N / n_direction per correspondence, so that the data term has the same mass as in the original fit
   and sigma the same meaning.

Failure (in addition to sec. 6 of the protocol): less than 25% of correspondences kept in one of the two directions
at the last iteration, or weighted RMS on the correspondences of the last iteration > `FAIL_RMS_MM`. The expressions
follow variant A (absent on the neutral views, free on `faceverse`). Both models; if the B fit of FLAME on `faceverse`
exceeds 2 hours in a 48-core job, B is done only with FLAME 2023 Open (chosen a priori: it is the unseen prior) on all
views, and this is declared.

**Choice of the hyperparameters, on the non-evaluated pilot only.** Grid: `LOOP_SIGMA_MM` in {0.5, 1, 2},
`LOOP_TAU_MM` in {2, 5, 10}, `LOOP_ITERS` in {5, 10} (the state at 5 and at 10 of the same run): 18 configurations per
model. Pilot: the first 10 subjects, in order, of `blmm.template_subjects(view)` (the 100 NON-evaluated subjects of
NICP on template, the same set from which the pilot of the protocol came, whose 3 subjects were not recorded) x 5
topologies, on the views `hifi3d`, `facescape`, `faceverse` (with expressions) and `faceverse_neutral` (the same
subjects, neutral meshes): 200 meshes per model. FaMoS has no non-evaluated subjects: it receives the frozen values.
Criterion, without GT: per view, S = mean of the `_fr` distances (identity meshes, sec. 4 (ii)) between meshes of the
same subject (different topologies) / mean between different subjects; score = mean of S over the 4 views; the
minimum wins. On a tie (score within 1% relative of the minimum) the smaller `LOOP_ITERS` is preferred, then the larger
`LOOP_SIGMA_MM`, then the larger `LOOP_TAU_MM`. Configurations with a failed fit on the pilot are excluded. Separate
choice per model, the same for all views. On the pilot S of variant A and of the original fit (information) and the
surface error (sec. 3) are also reported.

## 3. Error of the fit with respect to the surface

For each fit (original, A, B) and mesh: M = model mesh posed as fitted (identity, expression, jaw, R, t) on all
vertices of the region; input = the evaluated mesh in mm in the working frame (that of the registered points).
Point-to-surface distances, no rejection by distance:
- M -> input: each vertex of the region onto the closest point of the input mesh;
- input -> M: the 4096 points of the NICP input mesh (same seed) onto the closest point of M, kept only if the
  triangle found has no vertex on the border of the region (otherwise the point lies outside the region).
Per mesh: median and p95 of the union of the two sets (mm), plus the median of each direction and the fraction of
input -> M points kept. Per (view, model, variant): median over the meshes of the median and of the p95, maximum of
the p95. It includes the noise of the input mesh (`noisy` topology): it is an adherence error, not an identity error.

Wording: "0 failed fits" is rewritten as "no numerically failed fit (exception, non-finite values, RMS on the
registered points > 5 mm)"; the adherence to the surface is the error of this section.

## 4. New columns

`<modello>_va_{coef,fr,sr}` and `<modello>_vb_{coef,fr,sr}` (model `gnm`, `flame2023`), defined as in sec. 4 of the
protocol on the betas of the variants. On `faceverse` variant A is "free expression with the corrected prior";
elsewhere "without expression".

## 5. Paired deltas

The same `bp_paired.py` (rows, GT, replicates, seeds and `fact_paired` imported read-only), with the 12 new columns
next to the 7 original ones; common mask per domain as in the protocol (a failed fit of A or B removes its rows from
ALL methods, and this is reported). Outputs in new files (`paired_e1.csv`, `spearman_e1.csv`, `controls_e1.json`);
`paired.csv` stays the preregistered one. Check: on the same rows the original columns and the arms must give back
`paired.csv`. The same deltas as in sec. 7 of the protocol (factorized `form_cal` and ctrlfr with FR, factorized
`shape` and ctrlfr with SR) are reported against the new columns, and it is said whether some cell moves to "CI below
0" (competitor ahead of the arm).

## 6. Checks

1. Determinism of NICP: the recomputed NICP residual coincides with `nicp_resid_mm` of `fit.npz` (maximum deviation).
2. FLAME on `faceverse`, variant A = original fit (s = 1): maximum deviation of the betas.
3. Original columns and arms in `paired_e1.csv` = `paired.csv` (same rows).

## 7. Texts corrected by this amendment

- **Caveat 3 of sec. 2 of the protocol is withdrawn** ("FLAME on FaMoS is almost an oracle ... upper bound"): the
  numbers refute it (FLAME on FaMoS with FR: coefficients 0.457, identity meshes FR 0.565, below GNM 0.624 / 0.586 and
  below the arms). The fact remains: the FaMoS GT comes from registrations with the FLAME topology; the fit here goes
  through NICP on the raw scans and draws no observable advantage from it.
- **Scope of the outcome.** "No competitor beats the declared arms" holds for: factorized with calibrated d_F
  (`form_cal`, read with FR) or d_P (`shape`, read with SR), and ctrlfr (||z||, without calibration, with FR and SR). It
  does NOT hold for the undeclared readings: with NON-calibrated d_F factorized is level with FLAME identity meshes FR
  on HIFI3D (s1234 +0.003 [-0.073, +0.081]; s2345 -0.008 [-0.088, +0.074]); C3M (`factorizedc3m`) with non-calibrated
  d_F loses on HIFI3D FR against FLAME meshes FR (e123 -0.111 [-0.218, -0.009], e205 -0.131 [-0.236, -0.026]) and,
  e205, against GNM coefficients (-0.111 [-0.220, -0.003]); d_P read with FR and the u of dual lose on HIFI3D FR against
  several competitors (undeclared readings: d_P is the distance for SR).
- **Varifold GPU/CPU check** (job 1067582, `bp_varifold.py --check 5` on `hifi3d`, L40S against CPU, same float32
  code): maximum relative deviation per pair of the inner products from 3.0e-4 to 6.2e-4 over the 5 pairs, SYSTEMATIC
  (in all 15 cells the GPU value is larger than the CPU one). The protocol (sec. 4) reported <= 1e-4 for float32 against
  float64 on the pilot: it is a different comparison, and this deviation is larger. The effect on the Spearman of the
  varifold is not measured.

## 8. Values frozen from the pilot

Addition of 10 October 2026, after the pilot and BEFORE any computation on the evaluated views (sec. 1-7 are those of
commit <commit>, sha256 `63569a41...`). Jobs 1067652 (GNM, 4 min 37 s) and 1067653 (FLAME, 13 min 47 s), 40 CPU cores,
`bp_fit_e1.py --pilot`; 200 meshes per model, 0 failed fits in all 20 configurations (original, A, 18 of B). Complete
scores in `pilot_e1/<modello>.json`. The rule of sec. 2 applied:

| model | S original | S variant A | minimum S of B | within 1% | choice (tie rule) | chosen S |
| --- | --- | --- | --- | --- | --- | --- |
| GNM | 0.1518 | 0.1513 | 0.1559 (sigma 2, tau 5, 5 iter.) | sigma 2: tau 5 and 10, 5 iter. | **sigma 2 mm, tau 10 mm, 5 iterations** | 0.1566 |
| FLAME 2023 Open | 0.2304 | 0.2260 | 0.2090 (sigma 2, tau 2, 10 iter.) | sigma 2: (2, 10), (5, 5), (5, 10), (10, 10) | **sigma 2 mm, tau 5 mm, 5 iterations** | 0.2106 |

`bp.LOOP` = GNM {sigma 2.0, tau 10.0, iters 5}, FLAME 2023 {sigma 2.0, tau 5.0, iters 5}. To be declared with the
numbers:
1. both choices lie on the upper edge of the sigma grid (2 mm): a stronger prior might give a smaller S; the grid is
   not widened (it would be a second choice after seeing the pilot);
2. on the pilot, for GNM the loop does NOT improve S with respect to the original (0.1566 against 0.1518): it improves
   FaceScape (0.252 -> 0.160) and worsens FaceVerse with expressions (0.197 -> 0.302) and neutral (0.077 -> 0.087); for
   FLAME it improves (0.230 -> 0.211), with the same worsening on FaceVerse with expressions (0.288 -> 0.375);
3. the surface error on the pilot drops with B from 1.1-1.6 mm median (p95 3.4-5.5 mm) to 0.3-0.6 mm (p95
   1.0-2.0 mm) in all views.

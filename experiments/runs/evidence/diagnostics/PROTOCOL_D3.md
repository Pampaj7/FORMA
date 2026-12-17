> English translation of the original protocol file experiments/runs/evidence/diagnostics/PROTOCOL_D3.md; original SHA-256 c75619e65f35ee04d32245d47838eac0a0cecf05d8d08ef4ca0b740c063b30bc. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# Diagnostic D3: does a linear metric head transfer across domains? (protocol, written BEFORE the numbers)

Written on 11 October 2026 at the request of the lead author, BEFORE any new Spearman, delta,
head, GT or embedding of this protocol. Code in `experiments/diagnostics/` (files `d3_*`), evidence in
`experiments/runs/evidence/diagnostics/`. The sha256 fingerprint of this file is in the message of the commit that introduces
it and in `PROTOCOL_D3.sha256`; every change goes into a dated amendment. It is a DIAGNOSTIC: it says whether a linear
metric head on top of the frozen encoder is a lever for the paper; no number of this protocol is a method or a result
of the paper.

**What already existed at the time of writing** (none of these steps computes a Spearman, a head or a GT):
- D1 and D2 (`PROTOCOL_D.md`, amendment 1, `results.md`, commit <commit>): embeddings and GT of the seen held-out data
  (`bfm`, `ict`, `gnm`, those of the c calibration) and of subdivided FLAME 2023 Open
  (`d1/emb/<braccio>/embeddings.npz`, `d1/gt_flame2023_s1.npz`: npz outside git, still on disk); the D2 probe
  (FaceScape SR 0.889 against d_P 0.745);
- the published numbers of `trainer_v3/factorized_paired.csv` and `baselines_param/paired_e1.csv` (rows, seeds, values
  and CIs of the arms and of B on the test views): here they serve only as a check (sec. 7), not for choosing;
- technical probes today (jobs 1068036, 1068037, 1068039; no D3 number): format of the eval GT
  files and of the embedding stores; `sources.FamosSource` loads the 80 TRAIN persons (FLAME patch `face` 1,787 v. /
  3,408 tri. in mm, mean normal +z like the FLAME 2023 mean of D1), `igl.upsample` brings it to 6,986 v. / 13,632
  tri.; the original meshes of the test views have 9,518 (HIFI3D), 12,596 (FaceScape) and 28,632 (FaceVerse)
  vertices; sklearn 1.5.2 in the container;
- they do NOT exist: embeddings and GT of FaMoS TRAIN; embeddings of C3M e123 on NEUTRAL FaceVerse (the neutral store
  `experiments/runs/evidence/faceverse_neutral/embed` has C3M only at epoch 205). They are computed here (sec. 3, 6).

## 1. Question

D2 showed that real shape is linearly decodable from the frozen embedding WITHIN a domain (probe trained on the
FaceScape GT). D3 asks whether a **linear metric head** learned with the GT of a domain X, without retraining the
encoder, **orders better than d_P on a domain Y different from X**. If it transfers across real domains, it is the
cheapest lever for the paper; if it transfers only within the domain, it is not. Two side questions: is synthetic
variety in the head alone enough (d versus c)? Is an UNSUPERVISED alignment to the test domain enough (e)?

## 2. Arms, embeddings, reference distances

| key | checkpoint | role |
|---|---|---|
| `factorized_s1234` | C3F, `epoch072_ema.pth` (`fact_calib.checkpoint`) | rules |
| `factorized_s2345` | same, seed 2345 | rules |
| `factorizedc3m_e123` | C3M, `epoch123_ema.pth` | descriptive |

Embeddings z = [s, u] (257 numbers) from the official stores (or computed with the same pipeline, sec. 3). **The head
works on u** (256 numbers, the vector of d_P), in d_P units: x = u x dp_per_unit (`diag.dp_per_unit`: json of
`--dist_npz` / `gt_scale` of the checkpoint). References of the same arm on the same rows (`diag.arm_distances`, copy
of `fact_paired.distances`): d_P = ||x_i - x_j|| (`shape`, read with the SR GT) and calibrated d_F `form_cal` =
sqrt((S_i - S_j)^2 + S_i S_j (c d_P)^2), S = exp(s), c = `c_median` of `trainer_v3/factorized_calibration.csv` (read
with the FR GT). **B** (variant B, model in the loop, from amendment 1 of the parametric competitors), GNM and FLAME
2023 Open, distances between identity meshes `vb_sr` (with SR) and `vb_fr` (with FR) from
`baselines_param/<view>/<modello>/fit_e1.npz`: reference only, never in the rules.

## 3. Training domains of the head

| head | domain | subjects x labels | embeddings | GT d_P |
|---|---|---|---|---|
| (a) `facescape` | FaceScape dev, the 100 evaluated subjects (dev domain) | 100 x 5 | store `form_devfs` (`fact_paired.embeddings`) | `CANONICAL_GT/eval/facescape_sr.npz` x the `dP_per_unit` of its json |
| (b) `famos` | FaMoS TRAIN, the 80 persons of `experiments/famos/split.json` | 80 x 5 | NEW (below) | NEW (below) |
| (c) `seen` | seen held-out data of D1: `bfm`, `ict`, `gnm` | 3 x 100 x 5 | `trainer_v3/factorized/calib_heldout/<braccio>` | `ablations/c3f/gt_sr.npz` x `dP_per_unit` (as in D1) |
| (d) `seen_flame` | (c) plus `flame2023_s1` of D1 (FLAME 2023 Open, N(0, 1), subdivided) | (c) + 200 x 5 | (c) + `d1/emb/<braccio>` | (c) + `d1/gt_flame2023_s1.npz` (`D_sr`) |

Labels: original, remesh, down8k, noisy, up60k (no crop, like the test rows). The GT d_P of all domains are the same
quantity (Procrustes distance between pre-shapes at centroid size 1 on the unified region, `train_fr_sr.py` /
`targets.CanonTargets`; for (c) and FLAME the C1-GT check of D1).

**(b) FaMoS TRAIN.** `sources.FamosSource` (imported, not modified): for person p the FLAME-registered reference
neutral (`V_neutral`, mm) on the FLAME 2020 mask `face`, rigidly aligned without scale to the canonical mean FLAME
patch (`view_mesh(p, rng, expr=False)`); then **subdivided 1-to-4 once** (`igl.upsample`, the same surface: the GT
does not change), as `flame2023_s1`, the primary of D1: the native FLAME patch has 1,787 vertices against the
9,518-28,632 of the original meshes of the test views, and D1 measured that resolution alone costs the arms 0.015-0.023
of SR. It is the only difference from the pipeline of the real views, declared here. Discretizations
`views.discretize` (the functions of `make_ict_topologies.py`, as in D1 and the real views), seed of `noisy` =
`int(SeedSequence([20261120,
NNN]).generate_state(1)[0])`, NNN = number of the FaMoS person; names `id<720000 + NNN>_GTready_<label>.npz`
(outside all id ranges of the repo). Scale table: area_mm2 = area of the discretized mesh (already in mm, u = 1),
domain `famos` (`global_v3.EXTRA_FRAMES`: u = 1, R = I; the mesh is already in the canonical frame). Operators
`areanorm` k_eig 128 (`areanorm_operators.py`), embeddings `eval_v3.py -- zs_embed.py` with the arguments of
`embed.sbatch` of D1 (`FORMA_V3_FACTORIZED_OUT=full`, `FORMA_EVAL_SCENARIOS=clean`). GT: `targets.CanonTargets()("famos",
P_p)`, P_p = `FamosSource.neutral_points(p)` (the on-the-fly GT of the stream, the same code as
`train_fr_sr._factor_chunk`, as in D1 for FLAME): d_P = ||sr_i - sr_j|| / sqrt(A), d_FR = ||fr_i - fr_j|| / sqrt(A) in
mm. No file of the TEST persons is read to build meshes, GT or embeddings (the GT is per identity: robust rigid
alignment to mu, fixed).

**Weights.** In (c) and (d) the pairs lie within one generator (as in D1) and each generator has the same weight in the
loss (1/3 or 1/4 of the total), whatever its number of subjects (FLAME has 200).

## 4. The head

**Family.** d_h(i, j)^2 = alpha^2 ||x_i - x_j||^2 + ||W (x_i - x_j)||^2, alpha = e^a > 0, W in R^{r x 256}: a
Mahalanobis M = alpha^2 I + W^T W (= W~^T W~ with W~ = [alpha I; W]), i.e. d_P plus a rank-r correction.
Why this one: (i) it contains d_P (W = 0 gives the same ranks), so the CV can choose "no correction" and the
regularization term shrinks towards d_P, not towards 0; (ii) with r up to 64 it covers the capacity of the D2 probe
(ridge on the targets of 50 subjects: rank <= 49); (iii) the closed-form gradient costs O(n^2 r) per evaluation (the
sum over pairs written with the Laplacian of the coefficient matrix), so the CV is cheap.

**Loss: on DISTANCES (stress), not on ranks.**

    L(a, W) = sum_p w_p (d_h,p - g_p)^2 / sum_p w_p g_p^2 + lambda ||W||_F^2 / alpha0^2

Why: (i) it is the loss family of the arms (stress on distances, `losses_v3` v2); (ii) the GT is a distance (ratio
scale): regression uses all the information, ranks throw some away; (iii) ranks come in where they matter: the CV
chooses r and lambda on the Spearman, the reading metric; (iv) smooth gradient and deterministic optimization, whereas
a loss on ranks requires sampling pairs of pairs (O(P^2)).
- Pairs p: meshes of the fit subjects, same generator, different subjects, different labels (`fact_calib.calib_one`);
  g_p = GT d_P of the two subjects; w_p = 1 / (n_gen |P_gen|).
- alpha0 = sum w g ||dx|| / sum w ||dx||^2 (least-squares scale of d_P on the fit pairs).
- Start: a = log alpha0, W = 0.1 alpha0 V_r, V_r = the first r principal directions (right singular vectors) of the x
  of the fit meshes, centred per generator. (W = 0 is stationary in W: the start cannot be 0.)
- Optimizer: `scipy.optimize.minimize(method="L-BFGS-B")`, analytic gradient, float64, `maxiter` 2000, the other
  values at default; deterministic. Convergence and iterations are reported.
- Grid: r in {2, 4, 8, 16, 32, 64} x lambda in {1e-4, 1e-3, 1e-2, 1e-1, 1}, plus r = 0 (d_P alone, alpha = alpha0):
  31 configurations.

**Per-subject CV WITHIN the training domain.** 5 folds x 3 repetitions; repetition q: `rng =
default_rng(SeedSequence([20261121, q]))`, per generator in the order (`bfm`, `ict`, `gnm`, `flame2023_s1`) or for the
single domain, `fold = rng.permutation(n_soggetti) % 5` on the sorted subjects (so that (c) and (d) have the same folds
on bfm, ict, gnm). Fit on the subjects of the other 4 folds (alpha0, V_r and pairs from the fit subjects only), score =
Spearman of d_h with the GT d_P on the validation pairs (both subjects in the fold, same rules); with several
generators, mean of the per-generator Spearman values. Score of a configuration = mean over the 15 fits. Choice: the
maximum; within 1e-3 of the maximum, smaller r and then larger lambda. Choice on the edge of the grid (lambda 1e-4 or
1, r = 64): it is reported, the grid is not widened. The CV score is a selection score (optimistic), not an estimate.
**Final head**: refit on all subjects of the domain with the chosen configuration. Alongside, the 15 "fold heads" with
the chosen configuration (descriptive, sec. 6).

**FR.** d_F,h = sqrt((S_i - S_j)^2 + S_i S_j (c_h d_h)^2), S of the arm, c_h = weighted (w) median of g / weighted
median of d_h over the pairs of the whole training domain (the rule of `fact_calib`: median of the GT / median of the
model; for (a), (b), (c) the weights are equal and these are the plain medians). c_h comes ONLY from the training
domain.

**No statistic of the test domain** enters heads (a)-(d): neither standardization, nor PCA, nor scale, nor c, nor
hyperparameters; the training function receives only the arrays of the training domain.

## 5. Unsupervised variant (e), TRANSDUCTIVE

It uses the meshes of the test domain (their embeddings), NEVER their labels (neither GT nor subject).
- Ledoit-Wolf covariances: maximum-likelihood covariance of the u of the domain (centred on their mean) shrunk towards
  mu I with the Ledoit-Wolf coefficient (the formula of `sklearn.covariance.ledoit_wolf_shrinkage`).
- Source = the arm's u on the seen held-out data (`bfm`, `ict`, `gnm`, 500 meshes each: the domain on which d_P and c
  were calibrated); Sigma_ref = mean of the three covariances.
- Test domain D: Sigma_D = covariance of the u of the 500 meshes without crop of the 100 subjects of the view (5
  labels; FaceVerse: the neutral or expression meshes of the view).
- **(e) CORAL**: A_D = Sigma_ref^{1/2} Sigma_D^{-1/2} (symmetric roots from the spectral decomposition), d_e =
  ||A_D (u_i - u_j)|| x dp_per_unit; FR with c_e = median(g) / median(d_e) over the source pairs with each generator
  transformed by its A_d (the same transformation applied to the source, rule of `fact_calib`).
- **(e') whitening** (descriptive): A_D = Sigma_D^{-1/2}, c_e' in the same way.
- A single fixed transformation per domain; declared transductive in every table.

## 6. Test domains, rows, statistics

| view | rows | group | bootstrap seed | mask |
|---|---|---|---|---|
| `hifi3d` | 98,224 | `nocrop_cross` | 990708 | common mask of `fact_paired.main` |
| `facescape` | 88,725 | `nocrop_cross` | 796786 | common mask of `fact_paired.main` |
| `faceverse_neutral` | 99,000 | `mesh_pair_nocrop` (rows of `faceverse`, neutral meshes) | 271049 | arms, oracle size, B and GT finite (as in `bp_paired`) |
| `faceverse` (with expressions, secondary) | 99,000 | `mesh_pair_nocrop` | 271049 | common mask of `fact_paired.main` |

Rows, GT (`gt_sr`, `gt_fr`) and seeds from `fact_paired.rows_for` (imported; for the neutral view `rows_for("faceverse")`
and the embeddings of the neutral store, as in `bp_paired`); seeds and row counts are the published ones. All D3
columns must be finite on these rows (otherwise an error). **Never FaMoS TEST, never Ava-256.**

**Heads per view.** (a) on `hifi3d`, `faceverse_neutral`, `faceverse` (NOT on `facescape`, its training domain); (b),
(c), (d), (e), (e') on all four.

**Columns** per (view, arm): d_P (SR), `form_cal` (FR), for each head h: d_h (SR) and d_F,h (FR); per view: B-GNM and
B-FLAME `vb_sr` (SR) and `vb_fr` (FR).

**Per-subject bootstrap**: 1000 replicates with the counts of `fact_paired.main` for the view (`default_rng(seme)`,
`bincount(rng.integers(0, n, n))`, sorted subjects): the values and CIs of the arms and of B coincide with the
published ones (check K1). Spearman weighted c_a c_b (`diag.wspearman`, equal to the sample with repeated rows). 95%
percentile CI, P(delta <= 0). **The CI is conditional on the trained head** (it resamples the TEST subjects); the
variability on the training side is shown separately: the point delta of the 15 fold heads (trained on 4/5 of the
subjects, chosen configuration) on the same rows, minimum, median and maximum (descriptive).

**Deltas**, all paired (same rows and replicates): d_h - d_P (SR) and d_F,h - `form_cal` (FR) per head, arm and view;
(d) - (c) (SR and FR); head - B (descriptive).

## 7. Checks

- **K1 references**: rho (point and CI) of d_P (SR) and `form_cal` (FR) of the three arms = `factorized_paired.csv`
  (`hifi3d`, `facescape`, `faceverse`) and `paired_e1.csv` (`faceverse_neutral`; neutral C3M e123 is a new cell,
  without reference); B `vb_sr` / `vb_fr` = `paired_e1.csv`; maximum deviation <= 1e-9, same rows.
- **K2 c**: the c of the arms recomputed from the embeddings and GT of the held-out data with the `fact_calib` rule =
  `c_median` (deviation <= 1e-9).
- **K3 FaMoS GT**: d_FR of the TRAIN persons against the train x train block of `CANONICAL_GT/famos_F_rig_rob.npz`
  (E12; only that block is read): maximum deviation <= 1e-3 mm.
- **K4 new embeddings**: FaMoS 400 meshes x 3 arms, C3M e123 neutral 600 keys; Z finite; checkpoint =
  `fact_calib.checkpoint(chiave)`.
- **K5 head** (`test_d3.py`, fake data, no evaluated data): analytic gradient = finite differences; recovery of a
  planted low-rank metric (the head beats d_P in validation); r = 0 gives the same ranks as d_P; Ledoit-Wolf =
  sklearn; CORAL with Sigma_D = Sigma_ref is the identity. On the real data: in CV r = 0 reproduces the Spearman of d_P
  (deviation <= 1e-12).
- **K6 no leakage**: the CV fits see only the fit subjects (checked in the code at every fit); heads (a)-(d) are
  functions of the arrays of the training domain only; (e) uses only the embeddings of the test domain.

## 8. Readings (declared here, before the numbers)

**Thresholds and why.**
- **SR: delta >= +0.05 with the 95% CI excluding 0** (lower bound > 0). It is the R3 threshold of D2; it is about half
  of the gain of the D2 probe within the domain (+0.14) and of the generator gap of D1 (+0.11): a smaller gain does
  not justify a new component of the method. The CI excluding 0 says that the gain is not explained by the sampling of
  the test subjects (conditional on the head).
- **FR: delta >= -0.03 on the point estimate.** A head that improves SR and worsens FR is not a usable lever (FR is the
  main reading of the paper). 0.03 exceeds the difference between the two seeds of `form_cal` on the same views (0.018
  on HIFI3D, 0.749 / 0.731; 0.008 on FaceScape, 0.661 / 0.669; `factorized_paired.csv`): a larger loss is not seed
  noise. On the point estimate because the requirement is "without worsening beyond -0.03", not non-inferiority; the
  CI is reported.
- The rules hold for **both seeds** (s1234, s2345); one seed only: "unresolved". C3M e123 descriptive.

**R_A real -> real transfer** (primary): head (a) (FaceScape) on HIFI3D.
- **PASSES**: in both seeds delta SR >= +0.05 with CI > 0 AND delta FR >= -0.03;
- **SR YES, FR NO**: the SR part passes in both seeds, the FR part fails in at least one;
- **NO**: the SR part fails in both seeds; **UNRESOLVED**: the SR part passes in one seed only.
Reading: PASSES = the head learned on a labelled real domain transfers (at least FaceScape -> HIFI3D); NO = it is
learned only within the domain. Alongside, with the same rule but secondary: (a) on `faceverse_neutral`; (b) (FaMoS)
on `hifi3d` and on `facescape`.

**R_S synthetic transfer**: (d) - (c) on HIFI3D, SR. **YES** if in both seeds delta >= +0.05 with CI > 0 ("variety in
the head alone is enough"); **NO** if in neither; otherwise UNRESOLVED. Descriptive: the same on `facescape` and
`faceverse_neutral`, with FR, and (c) - d_P, (d) - d_P (expected: (c) about equal to d_P).

**R_E unsupervised** (TRANSDUCTIVE): (e) CORAL on HIFI3D, with the rule of R_A (PASSES / SR YES, FR NO / NO /
UNRESOLVED). (e') and the other views descriptive.

**What would change** (declared now): R_A PASSES -> a head trained on labelled real data is a lever, to be
preregistered as a method (outside D3); R_A NO and R_S YES -> synthetic variety in the head is enough; R_E PASSES -> an
unsupervised alignment is enough, which however requires the meshes of the test domain; all NO -> the limit is not
the head but the encoder or the variety of its training (R1 of D1).

## 9. Outputs, computation, cleanup

- Code: `d3_famos.py` (meshes, table, GT of FaMoS TRAIN), `d3_head.py` (head, CV, Ledoit-Wolf, CORAL), `d3_stats.py`
  (data, CV, final heads, evaluation, bootstrap, readings), `d3_summarize.py`, `test_d3.py`; `d3.sbatch` (CPU steps,
  partition `<partition>`), `d3_embed.sbatch` (A100s of <host>, `--qos=<qos> --requeue`, short and restartable
  job: FaMoS TRAIN embeddings of the three arms; C3M e123 on neutral FaceVerse with the `fvn` step of `eval_body.sh`,
  as for C3M e205, outputs in `d3/fvn` with the official scale table of the neutral view).
- Evidence in `experiments/runs/evidence/diagnostics/`: `d3/` (npz outside git: FaMoS GT and embeddings, heads, replicates;
  json in git), `d3_cv.csv` (CV scores), `d3_heads.csv` (chosen configurations, c_h, convergence), `d3_spearman.csv`,
  `d3_delta.csv`, `results_d3.md`. Data derived from FaMoS (MPI license): never in git.
- FaMoS meshes in `datasets/DIAG_D3/` and operators in `datasets/V3_OPS_CACHE/diag_d3/` (outside git), deleted at the
  end of the work; recipe and seeds remain.

## 10. Outside this protocol

Training or fine-tuning of the encoder; non-linear heads; other arms (ctrlfr, dual, factorized2, C3M e205); crop;
FaMoS TEST and Ava-256; generators other than those of D1; the choice of a method for the paper (D3 is a diagnostic);
any modification of `fact_paired.py`, `fact_summary.py`, `v3_work/stream/`, `experiments/baselines_param/`, `paper/`.

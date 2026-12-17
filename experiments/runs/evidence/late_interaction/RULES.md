> English translation of the original protocol file experiments/runs/evidence/late_interaction/RULES.md; original SHA-256 d16981a28ec22af01ac7e87d4fc9212afc4a215812942c305b206e2130cd3dce. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# Late interaction on per-vertex features: rules (written BEFORE the numbers)

Question: can the detail that our encoder loses against NoW metrical (FR GT) and REALY (SR GT) be recovered by
comparing the PER-VERTEX features (late interaction, ColBERT style) instead of only the vector after pooling? No
retraining. Code `experiments/late_interaction/` (`li_common.py`, `li_tokens.py`, `li_dist.py`, `li_eval.py`, `li_cost.py`,
`li.sbatch`).

This file and the code are in the commit of the rules, before any number with the GT. Before they were written, only
two technical shakedowns were run on 20-40 HELD-OUT meshes of the training generators (no GT read, no test domain; A10, jobs
1072557 and 1072947): timings and convergence, which fixed `N_SUB` and the Sinkhorn solver (sec. 3).

## 1. Scope

- Development domains only: **HIFI3D** and **FaceScape dev**, without crop (the 5 topologies `original`, `remesh`,
  `down8k`, `up60k`, `noisy`). No Ava-256: no Ava-256 file read, the models frozen for Ava only read (sha256 checked
  before the forward).
- **FaceVerse: outside this round.** The computation would be cheap, but the view with expressions uses operators and
  meshes with inverted faces (`_flip_embed`) and a pilot pool to be staged separately; with the L40S GPUs full I
  postpone it. If it is added, it will be descriptive only, with the variant already declared and without changing the
  choice.
- Models: factorized **s1234** and **s2345**, step 21,096 (epoch 72, EMA weights), the checkpoints and sha256 of the
  table in sec. 7.1 of the Ava-256 protocol (`li_common.SEEDS`).
- Production GPU: L40S (`--gres=gpu:l40s:1`). The two shakedowns on A10 produce no numbers that are used.

## 2. Tokens: where they are read, weights, normalization

- **Per-vertex features** f_i (256 dimensions) = the output of `vertex_bottleneck`, before pooling:
  `v3_work/trainer/model_v3.py:92-93` (`EncoderV3.forward`: `Z = self.encoder(...)`, `Z = self.vertex_bottleneck(Z)`).
  The pooling is `model_v3.py:98` (`Z_global = self.pool(Z, mass, w)`), i.e. `FactorizedEncoderV3.pool`
  (`v3_work/trainer/factorized_v3.py:58-72`: mean weighted with w and max, then `pool_proj` -> u and `size_head` -> s).
- **Weights** a_i = the weights of the same pooling (`area_v3.pool_weights`, mode `smooth`, `model_v3.py:97`: areas of
  the low-pass geometry), normalized to sum 1. Vertices with weight 0 are not tokens.
- **Reading**: the same forward as the embeddings of the matrix (`eval_v3.install` + the arguments of
  `d3_embed.sbatch`, as `cc.py ours`), without noise, TF32 on in the forward as in development; a pre-hook reads the
  input X (global frame) and a wrapper of `model.pool` reads Z and w. Nothing changes in the model: [s, u] of the same
  forward is compared with the embeddings of the matrix (`run.json`, `check_Z_vs_matrice`; A100 against L40S, expected
  deviation ~1e-3).
- **Normalization: NONE (raw features), cost c(f, g) = ||f - g||_2 (not squared).** Reason: (i) the encoder was trained
  with a pooling on the raw features (area-weighted mean and max, then a linear projection): the mean component of u
  is linear in the raw tokens and, with the Euclidean cost, W1(tokens A, tokens B) >= || weighted mean A
  - weighted mean B || (Jensen), so late interaction refines the pooling comparison in its own geometry; L2
  normalization (cosine, ColBERT) would introduce a geometry never seen in training; (ii) the per-vertex norm carries
  information that the pooling uses (the per-channel max; with the global-scale input also the size), and
  normalization would throw it away. Chamfer and OT use the same c (same units).
- Distances computed in float32 WITHOUT TF32 (`TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0`, checked), features centred on the
  mean of the set (c unchanged). Checks: Chamfer against float64 on CPU, Sinkhorn against POT.

## 3. Variants (3, fixed here)

| variant | tokens | coupling |
|---|---|---|
| `chamfer` | all vertices | weighted symmetric Chamfer: d = 1/2 [sum_i a_i min_j c(f_i, g_j) + sum_j b_j min_i c(f_i, g_j)] |
| `chamfer_sub` | FPS subsample | the same Chamfer, masses = Voronoi areas (isolates the effect of resolution from that of the coupling) |
| `sinkhorn` | FPS subsample | entropic OT, masses = Voronoi areas, value = <P, C> of the entropic plan (without the entropy term) |

- Deterministic **subsample**, `N_SUB` = **1000** vertices per mesh: farthest point sampling on X (global frame) from
  the vertex closest to the weighted barycentre; mass of a sample = sum of the weights a_i of the vertices closest to it
  (Voronoi in X), summing to 1. 1000 is the low end of "1-2k", chosen for the cost: in the shakedown on the held-out
  data (A10) log-domain Sinkhorn cost 73 ms per pair at n = 1000 (about 2.5 h per view and seed).
- **Fixed epsilon** = 0.05 x s0, with s0 = median of c on the subsamples of 200 random pairs (`rng(0)`) of the two
  pilots, per seed (a scale of the features, no GT). The values of s0 and epsilon are written in `run.json` before any
  distance.
- **Sinkhorn**: Sinkhorn-Knopp on the kernel exp(-C / epsilon), in blocks of 128 pairs on GPU (the iteration of
  `ot.sinkhorn`, method `sinkhorn`); stop when the L1 error on the row marginal is < 1e-5 (checked every 10 iterations)
  or at 3000 iterations (pair kept and counted as non-convergent); where the kernel underflows, fallback to the log
  domain (counted). Check against `ot.sinkhorn(..., method="sinkhorn_log")` of POT 0.9.5 in float64 on CPU (2 pairs per
  pilot and seed: POT in float64 costs minutes per pair). In the shakedown on the held-out data: relative deviation from
  POT 2-6e-6, Chamfer against float64 3e-6, median 480 iterations, 11.7 ms per pair in blocks on A10.
- Pairs: pilot and evaluated views = all pairs of meshes of different subjects (same topology included); NaN on the
  pairs of the same subject (they are not rows of the matrix).

## 4. Readings and calibration (FR post hoc)

- `sr` = d_LI, with the SR GT.
- `fr` = **POST HOC recomposition** d = sqrt((S_i - S_j)^2 + S_i S_j (c' d_LI)^2), with the FR GT. S = exp(s) of the size
  head of the same seed (same forward as the tokens). c' = median(GT-SR d_P) / median(d_LI) on the held-out data of the
  training generators: 12 subjects per generator (BFM, ICT, GNM; `rng(1234)` on `fact_calib.heldout_subjects`) x the 5
  labels, pairs of the same generator with different subjects and labels (`fact_calib.calib_one`), training GT-SR
  `c3f/gt_sr.npz` x `dP_per_unit`. One c' per seed and variant. No data of the test domains enters c'. Check: the same
  formula with the vector (d_P) on these pairs against the official c (`calibration.csv`).

## 5. Choice of the variant on the pilot (NON-evaluated subjects)

- Pilot: the first 12 NON-evaluated subjects of `blmm.template_subjects` per view (the same as the pilot of GW and
  perceptual metrics in `competitors_new/gw_percettivi`) x the 5 topologies without crop, all pairs of different
  subjects; FR and SR GT of those subjects (`gp_eval.pilot_gt`, which stops if a subject is among the evaluated ones).
  Never the 100 evaluated subjects.
- **Score** = mean over the two seeds and the two views (HIFI3D, FaceScape) of (rho(fr, GT FR) + rho(sr, GT SR)) / 2.
- **Rule**: the maximum score wins; within 0.01 of the best, the variant with the lowest median ms per ISOLATED pair
  wins (100 pilot pairs per view and seed, GPU, `run.json`). The same variant is declared for both seeds (`declared`
  in `fm_plugin.json`); the others are computed and reported as not declared.
- Reference rows of the pilot (outside the rule): cal. d_F and d_P of the vectors of the same forward.

## 6. Evaluation (100 evaluated subjects per view)

- Rows, **common mask**, seed and **1000 per-subject replicates** of the matrix (`fm_eval`: rows of `rows_view`, mask
  rebuilt with the rows of `fm_eval.run_view`, seed = `seme` of `full_matrix/spearman.csv`), sets without crop:
  `nocrop` (main), `with_perturbation` for each of the 5 topologies, `same_topology without_crop`.
- Output in plug-in format: `factorized_<seme>/<variant>/` with `<view>.npz` (`D_fr`, `D_sr`) and `fm_plugin.json`
  (`declared` = variant chosen on the pilot).
- **Paired deltas** (late interaction - column, replicate by replicate; positive = late interaction ahead): against cal.
  d_F and non-cal. d_F (GT FR) and d_P (GT SR) of the SAME seed; against NoW metrical and REALY (exact landmarks,
  declared readings of the matrix), ICP + Chamfer in mm and the best competitor of the matrix per (domain, GT, set),
  i.e. the column `colonna_b` of the row `best_vs_best` of `full_matrix/deltas.csv`.
- Check: the rho of the matrix columns recomputed here against `full_matrix/spearman.csv` (point, CI and rows: expected
  deviation 0).
- **Reading of the question (fixed here)**, declared variant, set `nocrop`, per domain:
  - *pooling loses detail that the tokens keep*: delta against the vector of the same seed (cal. d_F with FR, d_P with
    SR) with CI above 0 in **both** seeds;
  - *the detail is recovered with respect to the protocols*: in addition, delta against NoW metrical (FR) and against
    REALY (SR) with a CI that contains 0 or lies above it, in both seeds;
  - *no recovery*: delta against the vector with a CI that contains 0 or lies below 0, in at least one seed.
  The FR recomposition stays post hoc even if the reading is positive.

## 7. Cost per comparison

Same L40S node, same job (`li.sbatch`, step `cost`): sample from `experiments/cost_comparison/cc.py sample` (HIFI3D, pairs
original-down8k, original-up60k, down8k-up60k); ICP + Chamfer in mm per pair (`cc.py geo`, single-threaded CPU) and
comparison between vectors (`cc.py cmp`, single-threaded CPU, in blocks of all pairs of N meshes); late interaction per
ISOLATED pair on GPU (`li_cost.py`), median [p25, p75] across the pairs of the median of 3 rounds (warm-up excluded).
Per mesh: forward with tokens and subsample; token memory per mesh against the vector.

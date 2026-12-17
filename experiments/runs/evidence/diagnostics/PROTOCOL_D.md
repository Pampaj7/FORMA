> English translation of the original protocol file experiments/runs/evidence/diagnostics/PROTOCOL_D.md; original SHA-256 b9f5378ab00c108575a41300eb322f51ef243d83ebf3cd7ab82605b1948ecd23. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# Diagnostic D: what limits the learned metric (protocol, written BEFORE the numbers)

Written on 11 October 2026 at the request of the lead author, BEFORE any new Spearman, delta
or embedding of this protocol. Code in `experiments/diagnostics/`, evidence in `experiments/runs/evidence/diagnostics/`. The sha256
fingerprint of this file is in the message of the commit that introduces it and in `PROTOCOL_D.sha256`; every change
goes into a dated amendment. It is a DIAGNOSTIC: no number of this protocol is a method or a result of the paper.

**What already existed at the time of writing** (none of these steps computes a new Spearman or delta):
- technical probe of the generators (job 1067906, `experiments/scratch/diag_probe/probe_regen.py`): the sources `ict`, `gnm`,
  `flame2023` of `v3_work/stream/sources.py` (working patch = native patch: ICT 9,409 v. / 18,460 tri., GNM 9,022 /
  17,720, FLAME 2023 1,787 / 3,408; FLAME 2023: canonical frame = m -> mm, R = I, no flip); two held-out ICT
  (id10014, id14921) and two GNM (id110000, id110099) regenerated from their weights with `views.discretize` coincide
  with the static training meshes for original, down8k, remesh (same faces, max |dV| <= 2.6e-5 native units), NOT for
  up60k (different faces: the qslim decimation is not reproducible bit for bit); FLAME 2023 subdivided 1-to-4 once:
  6,986 v. / 13,632 tri.; native down8k 630 v., subdivided 2,445 v.;
- technical probe D2 (job 1067949, `probe_d2.py`): the per-subject GT vectors rebuilt with `cgt.native_points` + the
  factorization of `train_fr_sr.py` reproduce `datasets/CANONICAL_GT/eval/{facescape,hifi3d}_{fr,sr}.npz` (constant
  ratio, relative deviation <= 3.6e-7); `fact_paired.rows_for` gives 99,000 `nocrop_cross` rows (100 subjects,
  unordered pairs) for FaceScape and HIFI3D; the official embeddings have the 600 keys (with crop);
- the numbers already published in the repo and cited by the lead author (E1, `factorized_results.md`, parametric
  competitors).

## 1. Questions

Head `factorized`: d_F^2 = (S_i - S_j)^2 + S_i S_j (c d_P)^2, d_P = ||u_i - u_j|| x dp_per_unit (shape).
- **H1 VARIETY**: the limit is the coverage of the generators: the arms read the shape of the seen generators well and
  that of a never-seen generator poorly.
- **H2 READING**: the amortized encoder does not extract fine shape even in distribution: on the seen generators a
  3DMM fit with the model in the loop (variant B, with a prior the arms have not seen) does better.
- **H3 HEAD versus ENCODER**: the information is in the embedding, but the distance trained on the synthetic data does
  not use it: a linear probe from the frozen embedding to the GT shape orders better than d_P.
Not mutually exclusive: D1 answers H1 and H2, D2 answers H3.

## 2. Arms and distances

| key | checkpoint | c (calibrated d_F) |
|---|---|---|
| `factorized_s1234` | C3F, `epoch072_ema.pth` (`fact_calib.checkpoint`) | 0.405 |
| `factorized_s2345` | same, seed 2345 | 0.405 |
| `factorizedc3m_e123` | C3M, `epoch123_ema.pth` | 0.257 |

c = `c_median` of `experiments/runs/evidence/trainer_v3/factorized_calibration.csv` (amendment 4 of factorized). Distances as
in `fact_paired.distances` (copied): S = exp(z_0), d_P = ||z_i[1:] - z_j[1:]|| x dp_per_unit (json of `--dist_npz` /
`gt_scale` of the checkpoint), calibrated d_F `form_cal` = sqrt((S_i - S_j)^2 + S_i S_j (c d_P)^2). d_P is read with
the SR GT and `form_cal` with the FR GT. **The rules hold for factorized s1234 and s2345 (both seeds are needed); C3M
e123 is reported alongside, descriptive**, as in factorized_protocol. Caveat: c was computed (median of the ratio, a
single scalar) on the same seen held-out data as D1; it affects only `form_cal`, not d_P.

## 3. D1, generator gap (no training)

### 3.1 Sets

| set | generator | subjects | role |
|---|---|---|---|
| `bfm`, `ict`, `gnm` | held-out data of the c calibration (`fact_calib.heldout_subjects`: BFM REMESH, ICT-5000, GNM_DISTILL id110000-110099) | 100 each | **seen** (training of C3F and C3M) |
| `regen_ict`, `regen_gnm` | the SAME 100 + 100 held-out subjects, regenerated with the D1 code (sec. 3.3) | 100 each | compatibility check C1 |
| `flame2023_s1` | FLAME 2023 Open, subdivided 1-to-4 once | 200 | **never seen, primary** |
| `flame2023` | FLAME 2023 Open, native patch (the working topology of the stream) | the same 200 | never seen, secondary |

Labels: original, remesh, down8k, noisy, up60k (no crop), neutral views. Seen: meshes, operators and embeddings of the
calibration (`datasets/V3_OPS_CACHE/heldout_calib`, `experiments/runs/evidence/trainer_v3/factorized/calib_heldout/
<chiave>/embeddings.npz`), C3F training GT (`ablations/c3f/gt_sr.npz` x `dP_per_unit` for SR, `gt_frcal.npz` for FR:
within a domain it is the raw FR times a constant, the Spearman does not change).

**Why subdivided FLAME is the primary.** The FLAME patch has 1,787 vertices against 9,022-9,409 for GNM and ICT (and
down8k 630 against 3,163-3,281): with the native patch the new generator changes together with the resolution, which
the training of the arms never covered this low. The 1-to-4 midpoint subdivision (`igl.upsample`, one iteration) does
not change the surface (piecewise linear, same GT) and brings the original to 6,986 vertices: it isolates the
generator. The native patch is the literal pipeline of the stream and is reported alongside; the difference
subdivided - native is the effect of resolution (descriptive).

### 3.2 FLAME 2023 Open

`sources.MMSource("flame2023")` (mask `face`, 300 identity modes, metres). Identities k = 0..199:
z_k = `model.sample_identity(rng_k, tails=False, trunc=0.0, purpose="eval")`, rng_k = `default_rng(SeedSequence(
[20261111, k]))`: untruncated N(0, 1) on the 300 modes, **the sampler of the seen generators** (ICT-5000, ICT_SCALE,
GNM_DISTILL: untruncated N(0, 1)), not the heavy tails of the stream, which the arms have never seen. Working mesh
V = mean + basis x z_k (patch, native units), faces of the source; `flame2023_s1`: (V, F) = `igl.upsample(V, F, 1)`.
Discretizations: `views.discretize(V, F, label, seme)` (the functions of `make_ict_topologies.py`, as for the training
data), seed of `noisy` = `int(SeedSequence([20261112, k]).generate_state(1)[0])`. Names `id700000+k` (native) and
`id710000+k` (subdivided), outside all id ranges of the repo.

GT: `targets.CanonTargets()("flame2023", P_k)` with P_k = `src.neutral_points(z_k)` (the on-the-fly GT of the stream,
the same code as `train_fr_sr._factor_chunk`): d_FR = ||fr_i - fr_j|| / sqrt(A) in mm, d_P = ||sr_i - sr_j|| /
sqrt(A).

Raw geometry in the NATIVE FLAME frame (metres; the E12 frame `flame` has u = 1000, R = I): scale table as in
`fact_calib.stage` (area_mm2 = u^2 x raw area, domain `flame` for the rotation of `global_v3`), operators
`areanorm_operators.py --k-eig 128`, embeddings `eval_v3.py -- zs_embed.py` with the arguments of
`calib_heldout.sbatch` (`FORMA_V3_FACTORIZED_OUT=full`, `FORMA_EVAL_SCENARIOS=clean`). Meshes and operators outside git,
deleted at the end of the work.

### 3.3 Compatibility check C1 (regeneration)

The 100 ICT and 100 GNM held-out subjects of the calibration, with their weights (`domains.ict_weights`,
`domains.gnm_weights`), go through the same code as FLAME (stream source, `views.discretize`, table, operators,
embeddings), with the static `noisy` seeds (ICT-5000: `int(id[-4:])`; GNM: `int(SeedSequence([20261011, id - 100000]).generate_state(1)
[0])`), native frame (ICT: cm, `ict`; GNM: m, `gnm`), GT from `CanonTargets`. Expected: original, remesh, down8k, noisy
identical to the static ones, up60k equivalent but not identical.
- **C1-GT**: d_P of `CanonTargets` against `gt_sr.npz` x `dP_per_unit` on the same pairs: maximum relative deviation
  <= 1e-4; FR against `gt_frcal.npz`: constant ratio per domain within 1e-4 relative.
- **C1-emb**: for the deterministic labels, max |z_regenerated - z_static| (reported, no threshold).
- **C1-rho**: for each arm and domain, |rho(regen) - rho(static)| <= 0.02 with SR (d_P) and with FR (`form_cal`), on
  the same pairs and replicates.
If C1 passes, the static held-out data are compatible and readings R1/R2 use them as seen (as requested by the lead
author). If it does not pass: R1/R2 are redone with `regen_ict`, `regen_gnm` as seen (bfm excluded, not
regenerable) and this is declared.

### 3.4 Rows, statistics

Rows: per set, pairs of meshes i < j (sorted names), different subjects, different labels (`fact_calib.calib_one`).
Spearman (average ranks on ties) with per-subject bootstrap: 1000 replicates, multinomial counts per subject
(`bincount(rng.integers(0, n, n))`, as in `fact_paired.main`), row weight c_a c_b (repeated rows, as in
`fact_paired._rep`), 95% percentile CI. Seeds per identity group, `default_rng(SeedSequence([20261113, g]))`:
g = 0 `bfm`; 1 `ict` and `regen_ict` (same counts, subjects in the same order); 2 `gnm` and `regen_gnm`; 3
`flame2023_s1` and `flame2023` (same counts per index k). Deltas within a set: same rows and replicates. Deltas
between sets: replicate b of each set (sets of different subjects: independent).

### 3.5 Variant B (parametric competitor)

`experiments/baselines_param` imported, not modified: variant B without expression (`free=False`, as for the held-out data of
amendment 2) with the frozen values `bp.LOOP` of amendment 1 (GNM sigma 2 mm, tau 10 mm, 5 iterations; FLAME 2023
sigma 2 mm, tau 5 mm, 5 iterations). Distances `bp.mesh_distances` on the identity meshes: `vb_sr` with SR, `vb_fr`
with FR.
- Seen: the fits already computed in `baselines_param/calib_e2/{gnm,flame2023}.npz` (1,500 meshes, 0 failures; region
  per domain from the 100 original meshes), distances recomputed from the saved betas and regions.
- FLAME (`flame2023_s1`, `flame2023`): new fits with both models; region per (set, model) with references = the 200
  original meshes of the set (`bp.region`, as in amendment 2); L = median of the maxabs of the original meshes in mm
  (`blmm.mesh_scalars`, as in `fact_calib.baselines`); seeds `blmm.mesh_seed`.
- Labels: **B-FLAME on bfm/ict/gnm and B-GNM on bfm/ict/FLAME = crossed** (a prior the arms have not seen, or a
  generator different from the prior: fair comparisons); **B-GNM on gnm and B-FLAME on FLAME = "exact prior"**,
  reference only, never in the rules.
- Failures (`bp_fit_e1.failure`): the rows of the mesh are dropped for ALL methods of the set (common mask per set),
  they are counted; beyond 5% of rows lost, the arms on the complete rows are also reported.

### 3.6 Readings of D1 (declared here, before the numbers)

**R1 VARIETY.** Delta_gen = mean over {bfm, ict, gnm} of rho(d_P, SR) - rho(d_P, SR) on `flame2023_s1`. **Variety is a
strong lever if Delta_gen >= 0.10 and the 95% CI excludes 0 (lower bound > 0), in BOTH seeds.** One seed only:
unresolved, saying which. Alongside, descriptive: the same with native `flame2023`; the effect of resolution
rho(`flame2023_s1`) - rho(`flame2023`) (paired by identity); Delta_gen with FR (`form_cal`); C3M.
If R1 passes on the native and not on the subdivided set, the reading is "resolution/discretization gap, not
generator gap".

**Difficulty check (descriptive).** A lower Spearman on FLAME may come from the set (different shape spectrum) and
not from the coverage of the arms. B-GNM is crossed on bfm, ict and FLAME and is not tuned on any of them:
Delta_B = mean over {bfm, ict} rho(B-GNM `vb_sr`) - rho on `flame2023_s1`; for the arms Delta' = the same difference
with d_P; difference of differences DiD = Delta' - Delta_B with CI. DiD close to 0 = the drop on FLAME belongs to the
set, not to the arms. The median and IQR of the GT d_P per set are also reported.

**R2 READING.** Delta_read = mean over {bfm, ict, gnm} of [rho(d_P, SR) - rho(B-FLAME `vb_sr`, SR)] (paired within each
set). **Reading limit even without a domain change if the 95% CI lies below 0 (upper bound < 0) in both seeds.**
Reported per set, and with FR (`form_cal` against `vb_fr`, descriptive). On FLAME: arms against B-GNM (crossed,
descriptive) and B-FLAME (exact prior, reference).

**Absolute values in distribution**: rho of the arms on bfm, ict, gnm with SR and FR (how good they are on their own
generators), next to B.

## 4. D2, head versus encoder (no training of the arms)

**A diagnostic, not a method**: the probe is trained with the GT of the dev domain.

- Domains: **FaceScape dev (primary)**; HIFI3D only descriptive and secondary.
- Rows and GT: those of `factorized_paired.csv`: `fact_paired.rows_for(view)` and the common mask of
  `fact_paired.main` (columns of all arms, baselines and GT finite; imported, not modified): FaceScape 88,725 of the
  99,000 `nocrop_cross` pairs, HIFI3D 98,224; 100 subjects; columns `gt_sr`, `gt_fr`.
- Input: the embeddings of the official stores (`fact_paired.embeddings`, `form_devfs` / `form_hifi`), z = [s, u]
  (257 numbers), the 500 meshes without crop; standardized (mean and deviation of the training meshes).
- Per-subject target: the GT vectors of the technical probe (`cgt.native_points` + factorization of `train_fr_sr`):
  SR = sqrt(w) z_i (4,434 numbers, distance = GT d_P), FR = sqrt(w) a_i (mm, distance = GT d_FR); check K2: their
  distances reproduce the `gt_sr` / `gt_fr` of the rows (constant ratio within 1e-5).
- Probe: PCA of the targets of the training subjects (all components with singular value > 1e-10 of the maximum:
  equivalent to the regression on the whole vector), ridge from the standardized embedding to the scores, lambda in
  the grid `logspace(-1, 5, 25)` chosen by inner 5-fold CV PER SUBJECT on the training subjects only (minimum of the
  squared error of the targets), then refit on the whole training set. Distance = Euclidean between the predicted
  targets (GT scale); Spearman with the GT on the test rows (both subjects in the test fold).
- Outer CV: 2 folds PER SUBJECT (50 + 50, subjects never in both training and test), repeated R = 50 times, split
  `default_rng(SeedSequence([20261114, r]))`. Per repetition: mean of the two folds. Point estimate: mean over the 50
  repetitions. Reference on the SAME rows with the same averaging: d_P (with SR) and `form_cal` (with FR) of the same
  arm.
- CI: per-subject bootstrap of the WHOLE procedure, 1000 replicates `default_rng(SeedSequence([20261115, b]))`: 100
  subjects drawn with replacement, one 2-fold split of the distinct subjects, weights c_s in training
  (standardization, PCA, ridge, inner CV) and c_a c_b on the test rows; delta = rho(probe) - rho(reference) per
  replicate; 95% percentile CI. The split changes at every replicate: the CI also includes the variability of the
  split (conservative with respect to the mean over 50 splits of the point estimate).
- Checks: K1 permutation (targets permuted among the training subjects, 50 repetitions `SeedSequence([20261116,
  r])`: expected rho ~ 0); K2 above; K3 rho of d_P and `form_cal` on all rows of the mask = `arm_point` of
  `factorized_paired.csv` (deviation <= 1e-6). The frequency of lambda on the edge of the grid is reported.

**R3 HEAD.** Delta_probe = rho(SR probe) - rho(d_P) on FaceScape. **If Delta_probe >= 0.05 and the 95% CI excludes 0
(lower bound > 0) in both seeds: the information is there (linearly decodable), the limit is the head or its synthetic
calibration. Otherwise: no linearly decodable gain with 50 training subjects, the limit is at the level of the encoder
(as far as a linear probe can tell).** Discordant seeds: unresolved. With FR (FR probe against `form_cal`), HIFI3D and
C3M: descriptive.

## 5. Outputs

`experiments/runs/evidence/diagnostics/`: `d1/` (scale tables, GT, embeddings, B fits: npz outside git; `controls.json`),
`d1_spearman.csv` (rho per set, method, GT), `d1_delta.csv` (deltas and readings), `d2_probe.csv`, `d2_controls.json`,
`results.md` (tables, outcome of R1, R2, R3, timings and jobs). Raw meshes in `datasets/DIAG_D1/` (outside git),
deleted at the end of the work together with the operators.

## 6. Outside this protocol

Crop, expressions, FaceVerse, FaMoS; other arms (ctrlfr, dual, factorized2, C3M e205); varifold and the other
baselines; generators other than FLAME 2023 Open; non-linear probes; any training or modification of
`v3_work/stream`, `experiments/baselines_param`, `fact_paired.py`, `fact_summary.py`, `paper/`.

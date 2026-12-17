> English translation of the original protocol file experiments/runs/evidence/baselines_param/PROTOCOL_amendment_2.md; original SHA-256 91a0fc536357733933cdbe3924277caa3150a9ca86d3d3a4d3a2ce62f6d68072. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# Parametric competitors, amendment 2 (POST HOC): B on the crop and on all_cross, composition B shape + B size, measured costs, sensitivity to sigma

Written on 10 October 2026 at the request of the lead author, **AFTER seeing the numbers** of
amendment 1 (`PROTOCOL_amendment_1.md`, sha256 `3d06ab08...`; results at the end of `results.md`, commits <commit>,
<commit>). It is a **post hoc** amendment: the motivation is the objections of the internal review on
amendment 1 (variant B is real, neither an oracle nor a bug, but the comparison is incomplete), not the numbers
themselves. Nothing of the previous analyses changes: protocol and amendment 1 stay as they are; the analyses here are
sensitivity analyses and are read as such. The sha256 fingerprint of this file is in the message of the commit that
introduces it and in `PROTOCOL_amendment_2.sha256`. The values that come out of steps WITHOUT test GT (k of sec. 2,
outcome of the pilot of sec. 4) are added in sec. 9 with a later commit, BEFORE any computation that reads a GT of the
test domains (step `paired` of sec. 8).

Reading rule for the whole amendment: that of sec. 7 of the protocol (delta in favour of the arm if the 95% CI lies
above 0, against if it lies below, otherwise unresolved; no correction for multiple comparisons, descriptive).

## 1. Variant B on the crop topology and on the all_cross group

**New meshes.** The `crop` topology of the 100 evaluated subjects on the views that have it: `hifi3d`, `facescape`,
`faceverse`, `faceverse_neutral` (500 crops per view in the data, 100 of the evaluated subjects; FaMoS has no crop).
Both models. Fit IDENTICAL to variant B of amendment 1 (`bp_fit_e1.inputs`, `bp.fit_registered`, `bp.fit_loop`): NICP
with the seed `blmm.mesh_seed(subject, "crop")`, region of `fit.npz` of the (view, model), variant A as the start
(without expression on the neutral views, free with the declared prior on `faceverse`), B with the frozen values
`bp.LOOP` (sec. 8 of amendment 1: GNM sigma 2 / tau 10 / 5 iterations, FLAME sigma 2 / tau 5 / 5). Failure as in
amendment 1 (exception, non-finite values, RMS > 5 mm, correspondences kept < 25% in one direction). The surface error
of B (sec. 3 of amendment 1) and the per-step timings (sec. 3 here) are also saved. Output
`<view>/<modello>/fit_e2_crop.npz`.

**Columns.** `<modello>_vb_{coef,fr,sr}` on the 600 meshes (B betas of the 500 without crop from `fit_e1.npz` + the
100 crops), matrices recomputed with `bp.mesh_distances` on the 600. Check: on the pairs without crop they coincide
with the `D_vb_*` of `fit_e1.npz` (maximum deviation reported).

**Rows and replicates.** `fact_paired.py` has no `all_cross` rows (its `rows_for` removes the crop): they are derived
in the same way, without the filter, documented here.
- `hifi3d`, `facescape`: the `all_cross` group of E12 (`blmm_eval.e12m.hifi_frames()[0]` / `fs_frames()`,
  `["all_cross"]`), with the columns and GTs as in `fact_paired.rows_for` (same calls, `be.add_columns`,
  `be.add_gts`) but without removing the crop; seed of the `all_cross` group of E12 (that of e108 - Chamfer eval:
  757683 for HIFI3D, 621096 for FaceScape). 148,500 rows (4,950 pairs of subjects x 30 pairs of different topologies).
- `faceverse`, `faceverse_neutral`: E8/E12 have no group with crop for FaceVerse. Rows = the `pair_metrics` of the
  stage of `methods.fv_frames` (`ws_faceverse_expr/.../scale_e108_flip_topology`, `base.read_pair_metrics`) WITHOUT
  the `NOCROP` filter of `zs_expr_summarize.secondary_frame`: 148,500 rows (different subjects, different topologies,
  crop included); GT with `be.add_gts(df, "faceverse")`; seed `base.stable_seed(1234, "expr_sec", "scale_e108@bfm",
  "all_cross", "latent_distance", "raw_chamfer")` (the seed recipe of `mesh_pair_nocrop` with the group name changed).
  The neutral view uses the same rows and GTs (`faceverse_neutral/PROTOCOL.md`).
- Check: with the crop removed, the keys (subjects, topologies) and the GTs of the rows coincide with those of
  `fact_paired.rows_for` of the view.
- Replicates: per subject, 1000, `default_rng(seme)`; Spearman and deltas with `fact_paired._rep` /
  `fact_paired.summarize` (imported read-only). COMMON mask per domain (rows with all columns finite).

**Arms.** `fact_paired.model_columns(view, idx)` on the 600 keys (the embeddings of the arms contain the crop: 600
meshes per view, checked); neutral view: the embeddings of `experiments/runs/evidence/faceverse_neutral/embed` (600 meshes).
Baselines: only the oracle size (needed for the partial).

**What is reported.** Spearman (rho, 95% CI) with FR and SR of the 6 columns of B and of the reference arms
(`bp_paired.REF_ARMS`); deltas arm - B column as in sec. 5 of amendment 1 (with FR: factorized s1234 / s2345
`form_cal` and ctrlfr s1234 / s2345; with SR: factorized `shape` and ctrlfr). Secondary analysis, descriptive: the same
on the subset of the rows with the crop on at least one side (49,500 rows; same replicates, same seed). The rows
without crop are those of amendment 1, already reported.

## 2. Declared composition B shape + B size

Per model, on the identity meshes of B (mu + B beta_B on the region, area weights w of mu, as in `bp.mesh_distances`):
- S_i = centroid size of B: sqrt(sum_v w_v ||a_i,v - c_i||^2 / sum w), c_i weighted barycentre (mm; it is the
  quantity by which SR scales each mesh);
- d_P,ij = SR_ij / S(mu): the SR distance of the identity mesh of B (`D_vb_sr`, mm at the centroid size of mu) divided
  by the centroid size of mu (dimensionless, at centroid size 1);
- **d_F,ij = sqrt((S_i - S_j)^2 + S_i S_j (k d_P,ij)^2)**, column `<modello>_vb_comp`.
The Spearman does not depend on the unit of S (both terms scale as S^2): only k matters.

**k fixed without tests**, like k_ICP / k_NICP of amendment 5 of factorized (`fact_calib.py bl`, `calib-bl`):
- meshes: the SYNTHETIC held-out data of the training (100 subjects per domain bfm, ict, gnm, labels down8k, noisy,
  original, remesh, up60k: 1,500 meshes), staged with `fact_calib.py stage` on the job's /tmp (as in
  `calib_heldout_bl.sbatch`); millimetres and E12 frame of the domain (`fact_calib.mesh_mm`, i.e. `frames.json`);
- L_d of the domain from `trainer_v3/factorized/calib_heldout_bl/params.json` (median of maxabs of the held-out
  original meshes, the definition of blmm);
- region per (domain, model): the rule of `bp.region` with references = the 100 held-out original meshes of the
  domain, each one a reference (vote >= 50%, as for FaMoS; no GT read);
- fit: NICP with the seed `blmm.mesh_seed(subject, label)`, variant A without expression (the labels are neutral
  identity shapes: the `rexpr*` expressions are not among the labels), B with the frozen values `bp.LOOP`; failures as
  above (the pairs that touch them leave the computation of k, counted);
- pairs: those of `fact_calib.heldout_pairs` (same domain, different subjects, different labels; rule copied);
  d_P,GT = training GT-SR (`ablations/c3f/gt_sr.npz`, `D_orig`) x the `dP_per_unit` of its json (as in `calib_bl`);
- **k = median(d_P,GT) / median(d_P,B)** over the pairs of the three domains together, per model; k_LS (least squares
  without intercept) and k per domain are also reported (information, not parameters).
Output `calib_e2/<modello>.npz` (beta, S, regions, timings) and `calib_e2/k.json`. k enters sec. 9 before the `paired`
step. If a model had more than 10% failed fits on the held-out data, the composition of that model is not computed and
this is declared.

**Reading.** All views (`hifi3d`, `facescape`, `faceverse`, `faceverse_neutral`, `famos`), rows and replicates of the
protocol (primary groups of fact_paired, as in `bp_paired.frame`), common mask. Declared reading: **with FR**; deltas
arm - `<modello>_vb_comp` with factorized s1234 / s2345 `form_cal` and ctrlfr s1234 / s2345. With SR the value is
reported (undeclared reading).

**Check of the formula** (requested by the internal review): the same composition with the oracle S (FR) and
d_P,GT = GT-SR x `dP_per_unit` of the test set must give rho with FR = 1 (limit for a perfect reconstruction); the
point per domain is reported. From the same step: rho of the B columns on the original - original pairs only (point,
with FR and SR).

## 3. Measured costs

No estimates: every number from a job of this section, with node, CPU/GPU and number of processes declared.

**B (CPU).** Per-step timings, per mesh, `time.perf_counter` inside the worker (one process per mesh, one BLAS thread,
as many processes as cores, as in the jobs of amendment 1): (i) reading and working coordinates, (ii) NICP
(`bp.enroll_model`), (iii) variant A, (iv) variant B; the surface error is excluded (it is a diagnostic). Meshes: the
100 crops per view and model (sec. 1) and a sample of those without crop: the first 20 evaluated subjects
(`blmm.subjects`) x 5 topologies per view (FaMoS: the 15 scans), output `<view>/<modello>/time_e2.npz`. Per (view,
model): median and p95 with NICP (i-iv) and without NICP (iii-iv). The total per-mesh timings already in `fit_e1.npz`
(`seconds`: NICP + A + B + three surface errors) are also reported, median and p95 over all meshes. Check: the B betas
of the sample coincide with those of `fit_e1.npz` (maximum deviation).

**B, comparison of one pair.** coefficients: ||beta_i - beta_j||; identity meshes FR/SR and composition: the rigid
alignment to mu (and the scale for SR) once per mesh, then the weighted distance on the vertices of the region per
pair. Measured with single-threaded numpy on the HIFI3D regions (per-mesh time of the rigid alignment, per-pair time of
the distance).

**Arms.** fact_paired checkpoints: factorized s1234 (calibrated d_F) and ctrlfr s1234, `epoch072_ema.pth`.
- Preprocessing on CPU: the body of `v2_work/potential/areanorm_operators.py` (reading, area, normalization,
  `compute_operators` k_eig 128, writing of the npz on the node's /tmp), timed per step, one thread per process, as
  many processes as cores (as in the operator jobs, 31 single-threaded shards); meshes: the 600 of HIFI3D (100 subjects
  x 6 topologies, `datasets/HIFI3D/eval_view/npz`). Per topology and in total: median and p95 per mesh, number of
  vertices. The area for the scale table (`build_scale_table`) is a triangle area: included in the area step.
- Forward on GPU: the embedding chain of the arms (`eval_v3.py -- zs_embed`, same arguments and scale tables as the
  `form` step on HIFI3D: operators `datasets/V3_OPS_CACHE/8e8f81d5f0204394`), 600 meshes, 10 warm-up forwards excluded,
  `torch.cuda.synchronize` around each measurement. (a) batch 1: per mesh, reading of the operators npz, copy to the
  device, forward (with the hook of `eval_v3`), separately; (b) typical batch: the training of the arms uses
  `--forward sequential` with 5 subjects x up to 6 meshes per step, i.e. one forward per mesh: the forward of groups of
  30 meshes already on the device is measured, time per mesh. The grouped forward with padding (`embed_groups`) is not
  used by these arms and is not measured. GPU: 1 L40S, QoS normal; if no L40S is free, 1 A40 or A10, declared.
- Comparison of one pair: ||z_i - z_j|| (ctrlfr) and calibrated d_F (factorized) with numpy on all pairs of 600
  embeddings, time per pair.

**Cost table**: per enrolment of one mesh (B: reading + NICP + A + B; arms: preprocessing + reading + copy + forward)
and per comparison of one pair, with hardware and parallelism.

## 4. Sensitivity to sigma on the pilot

The same pilot as in sec. 2 of amendment 1 (the same 200 meshes per model, same seeds, same criterion S without GT)
with `LOOP_SIGMA_MM` in {4, 8}, `LOOP_TAU_MM` in {2, 5, 10}, `LOOP_ITERS` in {5, 10}: 12 configurations per model
(`bp_fit_e1.run_pilot` with the grid passed as an argument, output `pilot_e2/<modello>.json`). Check: the scores of the
original fit and of variant A coincide with `pilot_e1/<modello>.json`. The choice rule of amendment 1 (minimum; tie
within 1%: smaller iters, larger sigma, larger tau; configurations with a failed fit excluded) is applied **to the
union of the 30 configurations** (18 of amendment 1 + 12).
- If the choice has sigma = 2 (i.e. it coincides with `bp.LOOP`): nothing else, this is declared.
- If the choice has a different sigma: B with the chosen configuration on all evaluated views (the 500 meshes without
  crop per view, FaMoS 15) for that model, columns `<modello>_vbs_{coef,fr,sr}` (output
  `<view>/<modello>/fit_e2_sens.npz`), Spearman and deltas as in sec. 5 of amendment 1, **reported as sensitivity**:
  the frozen B (sigma 2) stays the analysis of amendment 1 and is not replaced. The crop and the composition stay on the
  frozen B.

## 5. Corrections to the text (`conclusions.md`, and hence `results.md`)

1. The explanation "FaceScape is generated by a bilinear model, a well-fitted 3DMM reconstructs its shape" is removed:
   it does not single out FaceScape (HIFI3D and FaceVerse are also samples of 3DMMs, reconstructed by B at 0.34-0.58 mm
   with rho_SR 0.61 / 0.40). In its place: the FR cell of FaceScape is read with the low variance of the size (CV of S
   and Spearman between FR and SR of the GTs, measured on the rows and reported with the definition); FaceScape is the
   development domain of the arms (home advantage), so the win of B there weighs more.
2. The 8 HIFI3D SR cells against B are all against ctrlfr, which with SR already loses against NICP cs (0.594) and ICP
   cs (0.580); against the d_P of factorized B stays unresolved.
3. The neutral FaceVerse cell (1 out of 240, ctrlfr s2345 against GNM vB mesh SR) is fragile: no correction for
   multiple comparisons. The FaceScape SR cells are solid (all arms, both models).
4. The surface error input -> M is partly in-sample: it uses the same 4096 points of the mesh on which B fits.
5. The check of the internal review: the limit of the GT formula on a perfect reconstruction is rho = 1
   (recomputed in sec. 2); rho of B on the original - original pairs only 0.856 / 0.61 / 0.40 (FaceScape / HIFI3D /
   FaceVerse, values of the internal review; recomputed here and reported alongside).

## 6. Computation

CPU on `<partition>` without GPU (the `cpu` node is in fail), venv with open3d for the fits (`experiments/outlineB/run_o3d.sh`),
venv of the unified GT for the deltas (`v3_work/unified_gt/run.sh`); preprocessing of the arms and forward in the
training venv (`experiments/run.sh`). GPU only for the forward of the arms (sec. 3). Disk: the outputs are under
`experiments/runs/evidence/baselines_param/` (npz of the betas and of the matrices; no meshes); the held-out meshes and the
test operators only on the jobs' /tmp. No licensed data in git.

## 7. Checks (summary)

1. B on the 600: pairs without crop = `fit_e1.npz` (maximum deviation).
2. all_cross: with the crop removed, keys and GT = `fact_paired.rows_for`.
3. Primary groups (sec. 2 and 4): arms and vB columns of `paired_e2.csv` = `paired_e1.csv` (same rows).
4. Formula of the composition with the GTs: rho with FR = 1.
5. Timings: B betas of the sample = `fit_e1.npz`.
6. Pilot: S of the original fit and of variant A = `pilot_e1`.

## 8. Steps and outputs

`experiments/baselines_param/bp_e2.py` (fits and timings, open3d venv): `crop`, `heldout` (after `fact_calib.py stage`),
`pilot`, `time`, `sens`; `experiments/baselines_param/bp_paired_e2.py` (unified-GT venv): `paired` (sec. 1, 2, 4: reads the
test GTs), outputs `paired_e2.csv`, `spearman_e2.csv`, `controls_e2.json` and the sections of amendment 2 at the end of
`results.md`; `experiments/baselines_param/bp_cost.py`: `ops` (CPU), `forward` (GPU, inside `eval_v3.py`), `pairs`, outputs in
`cost_e2/`. Order: crop, heldout, pilot, time, costs (no test GT) -> sec. 9 (commit) -> sens if needed -> paired.

## 9. Frozen values

Addition of 10 October 2026, after the steps without test GT and BEFORE the `paired` step (sec. 1-8 are those of
commit <commit>, sha256 `0bd93adb...`). No GT of the test domains was read by the jobs of this section.

**k of the composition (sec. 2)**, job 1067774 (48 CPU cores, 12 min 49 s; stage 1,500 meshes, 1.6 GB on /tmp): 0
failed fits out of 1,500 per model, 297,000 pairs (the same as the `icp_cs` of factorized_calibration_bl.csv), median
GT d_P 0.0713.

| model | k (median) | k_LS | k bfm | k ict | k gnm | median d_P B | region vertices bfm / ict / gnm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GNM | **1.6981** | 1.5767 | 1.791 | 1.569 | 1.713 | 0.0420 | 7,999 / 8,906 / 8,167 |
| FLAME 2023 Open | **1.6096** | 1.5012 | 1.678 | 1.518 | 1.604 | 0.0443 | 1,599 / 1,736 / 1,549 |

**Pilot of the sensitivity analysis (sec. 4)**, jobs 1067775 (GNM, 3 min 49 s) and 1067776 (FLAME, 12 min 16 s), 40
cores: 0 failed fits in the 12 new configurations; check: S of the original fit and of variant A identical to
`pilot_e1` (deviation 0). Choice by the rule on the union of the 30 configurations:

| model | choice | S | within 1% | frozen B (S) |
| --- | --- | --- | --- | --- |
| GNM | **sigma 8 mm, tau 10 mm, 10 iterations** | 0.1389 | (8, 10, 10), (8, 5, 10) | sigma 2, tau 10, 5 (0.1566) |
| FLAME 2023 Open | **sigma 8 mm, tau 5 mm, 10 iterations** | 0.1766 | the choice only | sigma 2, tau 5, 5 (0.2106) |

The choice has a sigma different from `bp.LOOP` for both models: sec. 4 applies, B with these configurations on all
evaluated views, columns `<modello>_vbs_*`, read as sensitivity. To be declared with the numbers: the minimum of S per
sigma decreases monotonically (GNM: 0.156 at sigma 2, 0.149 at 4, 0.139 at 8; FLAME 0.209, 0.198, 0.177) and **the
choice again lies on the upper edge of the grid** (8 mm): the grid is not widened again (it would be a third choice
after seeing the pilot). With the stronger prior the surface error on the pilot rises (GNM median 0.42-0.81 mm, FLAME
0.54-0.86 mm, against 0.3-0.6 mm for the frozen B).

**Crop (sec. 1)**, job 1067773 (48 cores, 6 min 12 s): 0 failed fits in A and B out of 800 (4 views x 100 x 2
models). **Reproducibility (sec. 3)**: redone on other nodes, the B betas differ from `fit_e1.npz` by up to 8.8e-3
(FLAME HIFI3D; in units of the prior sigma), the same value on two different nodes (jobs 1067777 and 1067783): it is
not bit-for-bit, consistent with a CPU architecture different from that of the jobs of amendment 1 (<host>); the crop of GNM and FLAME was computed on <host>.

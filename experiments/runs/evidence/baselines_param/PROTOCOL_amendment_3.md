> English translation of the original protocol file experiments/runs/evidence/baselines_param/PROTOCOL_amendment_3.md; original SHA-256 c52cd1e4a52cbeda95dac9a8ae56d193cf96bc60018d0f0a8d12b03bcf488c85. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# Parametric competitors, amendment 3 (POST HOC): arms on the region of B, in-distribution crop, corrections to the text

Written on 10 October 2026 at the request of the lead author, **AFTER seeing the numbers** of
amendment 2 (`PROTOCOL_amendment_2.md`, sha256 `0bd93adb...` / `91a0fc53...`; results in `results.md`, commit
<commit>). It is a **post hoc** amendment: the motivation is the objections of the internal review on
amendment 2 (correct numbers, incomplete account: the crop is in the training distribution, the geometric baselines on
all_cross already exist, C3M collapses too, the fragility to the crop was known, B uses a region that excludes the
border and the arms do not, the pooling of all_cross overestimates the drop). Nothing of the previous analyses
changes: protocol and amendments 1-2 stay as they are; the analyses here are sensitivity analyses and diagnostics and
are read as such. The sha256 fingerprint of this file is in the message of the commit that introduces it and in
`PROTOCOL_amendment_3.sha256`, before any computation.

Reading rule for the deltas: that of sec. 7 of the protocol (in favour of the arm if the 95% CI lies above 0, against
if it lies below, otherwise unresolved; no correction for multiple comparisons, descriptive).

## 1. Experiment 1: the arms on the same region as B (fairness check)

**Hypothesis.** On the rows with crop the arms drop (amendment 2) and B does not. B compares the meshes only on its
region per (view, model), estimated on the 100 NON-evaluated subjects with the border ring excluded (`bp.region`), and
in the input -> model correspondences it discards the points that fall on triangles touching the border of the region
(`bp.loop_correspondences`); the arms pool over the whole surface, border included. H_support: the drop of the arms
comes from the different support (the border band removed by the crop); if the input of the arms is cropped to the
region of B, on the rows with crop the arms recover. H_descriptor: they do not recover (limit of the descriptor even
on equal support).

**Region (not touched).** Per (view, model) the vertices of `<view>/<modello>/region.npz` (bp_fit.py). The region is
re-placed as in `bp.region` (same code: `bp.place_canonical`, `bp.references`, `bp.rigid_icp` with threshold 1000 mm
then `REGION_DIST_MM`): A = model mean placed on the reference of the view (mean of the original meshes of the 100
template subjects), surface of the region R = (A[vertices], `bp.compact_faces`). Check: `bp.region` rerun gives back the
same vertices as `region.npz`.

**Per-mesh crop to the region.** For each of the 600 evaluated meshes per view (100 subjects x 6 topologies, crop
included; the file of the arms' store, `subjects.json` of the `form` step): X = `blmm.to_mm(view, V)`; R brought onto
X with `bp.rigid_icp(R, X, REGION_DIST_MM, identita')`; for each vertex of X the closest point on R (`bp.Surface`): the
vertex is kept if it is less than `REGION_DIST_MM` (10 mm) away and the triangle of R on which it falls does not touch
the border of R (`bp.boundary_vertices` on the triangles of R; the same exclusion as the input -> model
correspondences of B). Then the triangles with all three vertices kept, the largest connected component
(`mesh_ops.largest_component`, as in `bp.region`), the unreferenced vertices removed. The RAW coordinates are written
(native units, V[kept]) with the remapped faces; FaceVerse (with expressions and neutral): faces inverted as in
`zs_stage.py --flip-faces` (the convention of the arms' stores). Views: `hifi3d`, `facescape`, `faceverse`,
`faceverse_neutral`; regions: GNM and FLAME 2023 Open (two crops per mesh: 4 x 2 x 600 = 4,800 meshes). Failure: fewer
than 500 vertices after the crop or an exception -> the mesh stays NaN for that crop, counted.

**Diagnostics of the crop to the region (without GT), to be reported because they decide the reading.** Per mesh:
vertices and area (mm^2) before and after, fraction of area kept; **coverage of the region by the mesh**: fraction of
the vertices of R (brought onto the mesh, area weights of the model mean on the region) whose closest vertex of X is
less than `REGION_DIST_MM` away and is neither on the border nor within one ring of the border of X
(`bp.boundary_ring`, the voting rule of `bp.region`). Per (view, model, topology): median and p5 of the coverage; per
subject, crop against original after the crop to the region: log(sqrt(area of the cropped crop) / sqrt(area of the
cropped original)), median and IQR. If the median coverage of the crop is >= 0.95, crop and original after the crop to
the region have almost the same support (the region of B already excludes the band removed by the crop): this is
declared, and the recovery of the arms is then expected by construction (the test says that the drop came from the
band outside the region of B). If it is < 0.95, the crop also removes part of the region of B, and B itself works on
partial data.

**Chain of the arms (identical to the `form` step).** Scale table `v3_work/trainer/tools/build_scale_table.py
--view-dir <crops> --domain <dominio>` (area_mm2 = u_d^2 x area of the raw cropped mesh; domain `hifi3d`,
`facescape`, `faceverse`); operators `v2_work/potential/areanorm_operators.py --k-eig 128` (one thread per process);
embeddings `v3_work/trainer/eval_v3.py -- experiments/zs3dmm/zs_embed.py` with the arguments of `eval_common.sh` used by the
`form` step (`--checkpoint_selector best_by_clean --subject_split all --max_subjects 0 --max_meshes_per_subject_eval 10 --seed
1234 ...`, `--dist_npz` of the view as in the `eval_key.txt` of the store), `FORMA_V3_FACTORIZED_OUT=full`,
`FORMA_V3_SCALE_TABLES` = the table of the cropped meshes. Checkpoint: the one written in the `embeddings.npz` of the
store of the view (`fact_paired.embeddings`). Distances with `fact_paired.distances` and the calibration c of
`factorized_calibration.csv` (`fact_paired.calibration`), unchanged. Arms: factorized s1234 / s2345 (cal. d_F, d_P),
ctrlfr s1234 / s2345 (||z||), C3M e123 / e205 (cal. d_F, d_P; descriptive). Chain check: factorized s1234 on the
operators of the cache of the HIFI3D store (without crop to the region) gives back the embeddings of the store (maximum
deviation; expected <= ~1e-3, like the 1.1e-3 of amendment 2).

**Rows, replicates, columns.** The all_cross rows of amendment 2 (`bp_paired_e2.all_cross_rows`: HIFI3D and FaceScape
`all_cross` of E12, FaceVerse and neutral the pair_metrics without the crop filter; GT with `be.add_gts`), their seed,
1000 per-subject replicates `default_rng(seme)`; COMMON mask per view (rows with all columns finite). Columns:
- arms on the input cropped to the region of model m: `<braccio>@<m>|<distanza>`;
- arms on the whole input (store, as in amendment 2): `<braccio>|<distanza>`;
- B: `<m>_vb_{coef,fr,sr}` on the 600 meshes (`bp_paired_e2.vb600`);
- geometric baselines on the same 600 meshes (`blmm_eval.view_distances`): ICP + Chamfer in mm
  (`mm_rigid_icp_chamfer`), pure Chamfer in mm (`mm_chamfer_pure`), NICP on template in mm (`mm_nicp_template`);
- oracle size (for the partial).

**Groups** (same replicates for all): (a) **without crop**: the all_cross rows without crop (99,000); (b)
**all_cross** (148,500); (c) **rows with crop** on at least one side (49,500); (d) **mean within the pairs of
topologies**: in each replicate the Spearman within each of the 15 unordered pairs of different topologies (9,900 rows
each), then the mean over the 15 ("mean 15") and over the 5 pairs with crop ("mean crop 5"). Preferred reading for the
crop: (c) and "mean crop 5" (the pooling of (b) mixes pairs of topologies with different systematic offsets and
overestimates the drop). In (a)-(c) Spearman, partial and low quintile with `fact_paired._rep` / `summarize`; in (d)
rho only.

**Declared deltas** (FR: factorized s1234 / s2345 cal. d_F, ctrlfr s1234 / s2345; SR: factorized d_P, ctrlfr; always
region of m against the columns of m):
- D1: arm@m - B of m (coefficients, FR mesh, SR mesh): 4 arms x 3 columns x 2 models = 24 per GT, view and group, as in
  the tables of amendment 2;
- D2: arm@m - geometric baselines (3): 4 x 3 x 2 = 24 per GT, view and group;
- D3: arm@m - arm on the whole input (the recovery): 4 x 2 = 8 per GT, view and group.
C3M: the same deltas, descriptive (they do not enter the counts).

**Reading criteria (fixed here).** Per declared arm, region and GT, on the view: recovery
F = (rho_c(arm@m) - rho_c(arm)) / (rho_a(arm) - rho_c(arm)), with rho_c = rows with crop (group c) and rho_a = without
crop (group a) of the arm on the whole input (points); computed only if rho_a - rho_c >= 0.05.
- **dependence on the support** if D3 on the rows with crop has a CI above 0 and F >= 0.5;
- **limit of the descriptor** if D3 on the rows with crop does not have a CI above 0 or F < 0.25;
- **mixed** otherwise.
The reading of the view is that of the majority of the declared arms per GT (FR: 4, SR: 4); all are reported. It must
be read with the coverage (above): with crop coverage >= 0.95 the recovery is expected by construction. Also reported:
whether the crop to the region costs on the rows without crop (D3 in group a with CI below 0) and how D1 and D2 change
on the rows with crop with respect to amendment 2.

## 2. Experiment 2: the crop on the synthetic held-out data of the training

**Hypothesis.** The crop is in the training distribution (C3F and C3M, same generator `mesh_ops.make_crop`, fixed border
band; also the massive run). If the arms are invariant to the crop in distribution, on the synthetic held-out data the
Spearman and the AUC of the pairs with crop are close to those without crop and log S does not shift; if not, the
invariance is already missing in distribution.

**Meshes.** The 300 held-out subjects of `fact_calib.py` (bfm, ict, gnm; 100 per domain, `heldout_subjects`, those of
the c calibration). The crop: the label `crop` of the subjects in the sources of the C3M spec (`fact_calib.SPEC`,
`data_v3.collect_sources`; 100 per domain, checked), staged as in `fact_calib.stage` (raw geometry, table with
area_mm2 = u_d^2 x area); areanorm operators k_eig 128. The 1,500 without crop (down8k, noisy, original, remesh, up60k):
the operators of the calibration cache (`datasets/V3_OPS_CACHE/heldout_calib/ops`) and its table, unchanged.
Embeddings of the 1,800 meshes per arm with the chain of `calib_heldout.sbatch` (eval_v3 + zs_embed, `--dist_npz` =
`c3f/gt_sr.npz`). Arms: factorized s1234 / s2345, ctrlfr s1234 / s2345, C3M e123 / e205 (checkpoints as in experiment
1). Check: for factorized and C3M the embeddings of the 1,500 without crop coincide with
`factorized/calib_heldout/<chiave>/embeddings.npz` (maximum deviation).

**GT.** SR: `c3f/gt_sr.npz` (`D_orig`, that of the calibration). FR: `c3f/gt_frcal.npz` (FR calibrated per domain;
within a domain it orders like FR). BFM: the size of the REMESH original meshes is not that of the model
(similarity-aligned, `gt_sr.json` `bfm_caveat`): FR on BFM is reported but not read.

**Pairs and measures, per domain** (same domain, different subjects): (i) without crop: different labels, both
without crop (the pairs of `fact_calib.calib_one`, 99,000); (ii) with crop: one side crop, the other without crop
(49,500). Spearman with FR (cal. d_F, ctrlfr) and with SR (d_P, ctrlfr; also C3M); delta (ii) - (i). Verification AUC
(smaller distance = same subject; Mann-Whitney with ties counted as half): genuine = same subject, different labels;
impostors = different subjects; (i) both without crop, (ii) crop against without crop; delta (ii) - (i). Replicates:
1000 per subject, `default_rng(1234)` per domain, weights c_a c_b (impostors and Spearman rows) and c_s (genuine);
percentile CI. Shift (factorized and C3M): d log S = log S(crop) - mean of log S of the 5 without crop, per subject;
mean, sd, and the between-subject sd of the mean log S (sd units); for all: embedding distance crop -> without crop of
the same subject, between the meshes without crop of the same subject, median between different subjects (original),
as in the diagnostics of amendment 2.

**Reading criteria (fixed here).** Per declared arm and domain (ict and gnm; bfm SR only):
- **invariance present in distribution** if the delta (ii) - (i) of the Spearman has a CI that contains 0 or
  |delta| < 0.05, and |mean d log S| < 1 between-subject sd (factorized);
- **invariance absent in distribution** if the delta has a CI below 0 with |delta| >= 0.10, or |mean d log S| >= 2 sd;
- **partial** otherwise.
It is compared with the same drop on the test domains (rows with crop against without crop, experiment 1, arm on the
whole input) and with the shift of log S of the diagnostics of amendment 2.

## 3. Corrections to the text (`conclusions.md`, hence `results.md`)

1. In place of "is the crop scenario outside the training distribution of the arms? not verified": the crop IS in the
   training distribution (C3F: REMESH 500 / 500, ICT 5000 / 5000, `gnm|crop`; C3M: its scale table; same generator
   `v2_work/genict/mesh_ops.py` `make_crop`, fixed border band), with comparable area loss (log of the ratio
   sqrt(area) crop / original: training BFM -0.080, ICT -0.104, GNM -0.117; test HIFI3D -0.108, FaceScape -0.131,
   FaceVerse -0.047; values of the internal review, to be reported as such), and the massive run has it too
   (`v3_work/stream/views.py`, weight 1.0). Plus the outcome of experiment 2.
2. Geometric baselines on all_cross (same 148,500 rows, `experiments/runs/evidence/baselines_mm/spearman.csv`): FaceScape FR ICP
   + Chamfer mm 0.381, pure Chamfer 0.570 [0.499, 0.641]; HIFI3D FR ICP + Chamfer mm 0.556, pure Chamfer 0.645; with
   the crop the arms come down to the level of ICP or below. Plus the D2 deltas of experiment 1 (also on the whole
   arm).
3. C3M collapses too on the rows with crop (cal. d_F, FR: HIFI3D 0.739 -> 0.472, FaceScape 0.711 -> 0.449; to be
   recomputed here and reported next to the values of the internal review). Consequence for the massive run: it
   has the same fixed crop in its distribution (same generator, weight 1.0), so there is no reason to expect it to
   solve the fragility by itself.
4. The fragility to the crop was known: `experiments/runs/evidence/e1/summary.md` (C3F 0.716 -> 0.587, C3M 0.677 -> 0.509,
   maxabs GT, HIFI3D), FaceScape dev e108 0.642 -> 0.335, `paper/REPORT.md` (Weyl's law on the eigenvalues of the
   Laplacian). Amendment 2 did not discover it: it measured it against B.
5. Asymmetry of the region: B uses a per-domain region estimated on 100 NON-evaluated subjects with the border ring
   excluded (`bp.py` `region`); the arms pool over the whole surface, border included. Plus the outcome of experiment 1.
6. The pooling of all_cross somewhat overestimates the drop: for the crop the rows with crop or the mean within the
   pairs of topologies are read (groups c and d).
Missing counts to be added: FaceScape SR on the rows with crop (in favour / against / unresolved 0 / 19 / 5, to be
rechecked on `paired_e2.csv`); neutral FaceVerse, the cells against (7 according to the internal review, to be
recounted on `paired_e2.csv` and reported with the recounted number).

## 4. Computation

Experiments 1 and 2, crops, operators and embeddings: ONE job on `<host>` (`-p <partition> --qos=<qos>
--gres=gpu:a100:4`, short job, authorized exception; preemptible: every step is restartable, the outputs already on
disk are skipped), CPU of the node for the crops (open3d venv) and the operators (training venv), four embedding
queues in parallel (one per GPU). Cropped meshes and operators on the node's /tmp, deleted on exit; on disk only crop
statistics (npz/json) and embeddings (small npz) remain under `experiments/runs/evidence/baselines_param/e3/`, outside git.
Deltas: a CPU job on `<partition>` (unified-GT venv). Before every allocation `gpufree` and `nodesummary`. No job of
others touched; `fact_paired.py`, `fact_summary.py`, `v3_work/stream/` are not modified (imported read-only).

## 5. Steps and outputs

`experiments/baselines_param/bp_e3.py` (open3d / training venv): `crop` (crops and diagnostics, output
`e3/crop/<view>_<modello>.npz` and `e3/crop_stats.json`), `stage-heldout` (held-out crops on /tmp and merged table),
`check-region`; `experiments/baselines_param/bp_e3.sbatch` (GPU job: crops, tables, operators, embeddings in
`e3/embed/<view>/<regione>/<braccio>/embeddings.npz` and `e3/embed_heldout/<braccio>/embeddings.npz`, chain check);
`experiments/baselines_param/bp_paired_e3.py` (unified-GT venv): `paired` (experiment 1, reads the test GTs) and `heldout`
(experiment 2, synthetic GTs), outputs `paired_e3.csv`, `spearman_e3.csv`, `heldout_e3.csv`, `controls_e3.json` and the
sections of amendment 3 at the end of `results.md`. Order: commit of this file -> GPU job -> deltas -> text.

## 6. Addition of 11 October 2026 (requested by the internal review of the paper): Spearman within the pairs of topologies without crop

POST HOC addition, written and committed BEFORE computing it (sec. 1-5 are those of commit <commit>, sha256
`1c4331dc...`); no number of amendment 3 had been computed yet (GPU job 1067823 in the embeddings, `paired` step not
run). It is a **descriptive, not decisional** quantity: it does not enter the readings of sec. 1 and 2. It serves the
paper to measure with a number the robustness of the arms to discretization.

**Transparency: the quantity is NOT blind.** The internal review of the paper has already computed point
estimates, without bootstrap: HIFI3D, factorized s1234, cal. d_F, FR: mean 0.749 [min 0.730, max 0.760], same topology
0.760; FaceScape, factorized s1234, cal. d_F, FR: 0.667 [min 0.628, max 0.706], same topology 0.706. They are reported
next to the values recomputed here.

**Rows.** Views `hifi3d`, `facescape`, `faceverse` (with expressions). (i) **Ordered pairs of different topologies
without crop**: the all_cross rows of amendment 2 (`bp_paired_e2.all_cross_rows`) without crop on either side, 99,000
= 4,950 pairs of subjects x 20 ordered pairs (topology_a, topology_b) of different topologies among original, remesh,
noisy, down8k, up60k (4,950 rows per ordered pair). (ii) **Same topology**: for each of the same 4,950 pairs of subjects
(same direction subject_a, subject_b as the all_cross rows) and each of the 5 topologies without crop, the row
(subject_a, t, subject_b, t): 24,750 rows, 4,950 per topology. FR and SR GT: per pair of subjects, copied from the rows
of (i) (the GT is per identity; check: constant within the pair of subjects, maximum deviation reported).

**Arms** (whole input, embeddings of the stores as in amendment 2, `fact_paired.model_columns`): factorized s1234 /
s2345 with calibrated d_F (reading with FR) and d_P (reading with SR); ctrlfr s1234 / s2345 with ||z|| (FR and SR).
The value with the other GT is also reported (not read).

**Quantity.** Per ordered pair of topologies, the Spearman with the GT within its 4,950 rows. (a) **mean 20**: mean of
the Spearman values over the 20 ordered pairs of different topologies without crop; (b) **mean 5 same topology**: mean
over the 5 pairs (t, t); (c) difference (a) - (b); (d) min and max of the point estimates across the 20 pairs (and
across the 5), with the pair; the per-pair values in the csv. Replicates: per subject, 1000, `default_rng(seme)` with
the all_cross seed of the view (the same as in experiment 1: 757683 HIFI3D, 621096 FaceScape, FaceVerse
`stable_seed(1234, "expr_sec", "scale_e108@bfm", "all_cross", "latent_distance", "raw_chamfer")`), weights c_a c_b; in
each replicate the per-pair Spearman values and then the means; 95% percentile CI for (a), (b), (c). Note: the "mean
15 pairs" of group (d) of sec. 1 is a different quantity (UNORDERED pairs of different topologies, crop INCLUDED: 10
without crop + 5 with crop).

**Outputs.** Step `topo` of `bp_paired_e3.py` (unified-GT venv): `topo_pairs_e3.csv`, entry `topo` of
`controls_e3.json`, section at the end of `results.md`.

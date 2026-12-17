> English translation of the original protocol file experiments/runs/evidence/diagnostics/PROTOCOL_D4.md; original SHA-256 77a93f61326790536812bf9bd0fa9c309e0662a4fb947fd94004bc414cd4b0ac. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# Diagnostic D4: canonical rediscretization at test time (protocol, written BEFORE the numbers)

Written on 11 October 2026, in the morning, at the request of the lead author, BEFORE any
embedding of the rediscretized meshes and any D4 Spearman. The sha256 fingerprint of this file is in the message of the
commit that introduces it and in `PROTOCOL_D4.sha256`. It is a post hoc DIAGNOSTIC with respect to the results already
published (it stems from an observation in D3): it is read as such, with the rules below fixed before its numbers.

## 0. What had already been seen before writing

- **The discretization gap (D3, amendment 2 POST HOC, `results_d3.md`; `baselines_param/conclusions.md`, amendment 3
  sec. 6).** d_P against SR on the rows with the same label on both sides lies above the crossed rows:
  remesh-remesh - crossed, factorized s1234 / s2345, FaceScape +0.053 [+0.041, +0.068] / +0.050, HIFI3D +0.020 /
  +0.019, neutral FaceVerse +0.012 / +0.011, FLAME +0.026 / +0.030. Crossed levels (s1234): FaceScape 0.747, HIFI3D
  0.622, neutral FaceVerse 0.333.
- **A precedent (E3b, 8 October, `experiments/runs/evidence/e3/summary_e3b.md`).** Uniform remesh at test time with another
  remesher (ACVD-style Voronoi clustering, edge 0.035 RMS radii) and another model (e108, operators not normalized by
  area): on HIFI3D Spearman nocrop -0.174 [-0.224, -0.127] against the meshes as they are (maxabs GT), crop and noisy
  worse, down8k recovered. The arms, GT and operators of D4 are different: the precedent does not decide the outcome,
  but it says that a rediscretization at test time can also cost.
- **Geometric pilot of this morning (no GT, no embeddings; jobs 1068277-1068280).**
  - Median edge of the training meshes in mm (held-out data of the calibration, `datasets/V3_OPS_CACHE/heldout_calib`,
    one file in three, 500 meshes, the 5 labels of BFM, ICT, GNM; edge of the mesh at area 1 x sqrt(area_mm2) from the
    table): median 2.04 mm (p10 1.18, p90 3.91); per-domain medians BFM 1.38, GNM 2.42, ICT 3.49.
  - Test views (10 evaluated subjects per view, edge x u_d from `e12/frames.json`): original HIFI3D 1.73 mm (9.5k
    vertices), FaceScape 1.27 (12.6k), FaceVerse 1.25 (28.6k); down8k 2.1-3.6 mm, up60k 0.8-1.2 mm.
  - pymeshlab with edge 2.0 mm and the parameters of sec. 1 on 36 meshes (2 subjects x 6 topologies x 3 views): one
    component and no unreferenced vertex in 36 / 36, one non-manifold edge in 1 / 36 (FaceScape up60k), areanorm
    operators k 128 computed in 36 / 36; 10-14k vertices on the clean meshes, 18-41k on the noisy ones (noise inflates
    the area); median edge 2.03-2.08 mm (noisy 1.76-1.92); area after / before 0.98-1.00; 1.6-9 s per clean mesh and
    8-21 s per noisy one, one thread.

## 1. Canonical remesher

- **Filter**: `meshing_isotropic_explicit_remeshing` of pymeshlab 2025.7.post1 (explicit isotropic remeshing of
  VCG / MeshLab, in the style of Botsch-Kobbelt: split, collapse, flip, tangential relaxation, reprojection onto the
  input surface). Venv `.venv_d4` (outside git, `experiments/diagnostics/d4.sbatch` setup step), launched with
  `experiments/diagnostics/d4_run.sh`.
- **It is not used to build the benchmark views** nor those of the training: the test and training topologies all
  come from quadric decimation (`igl.qslim`, `v2_work/genict/mesh_ops.decimate_to`: remesh = 2 steps of umbrella
  smoothing + 0.7x quadric, down8k = quadric, up60k = midpoint subdivision + quadric), noise and border band
  (`make_crop`). For this reason "subdivision + quadric decimation to a fixed number of vertices" is not used: it is
  the recipe of up60k and down8k.
- **Parameters** (chosen on geometric criteria, sec. 0, before the numbers):
  - `targetlen` = **2.0 mm** in absolute value, converted into the native units of the view with u_d from
    `experiments/runs/evidence/e12/frames.json` (HIFI3D 9.336 mm per unit, FaceScape 1, FaceVerse 161.81): close to the
    training median (2.04 mm), within the range of its domains, 10-14k vertices on the clean meshes (training
    3k-60k);
  - `iterations` = 10; `adaptive` = False; `featuredeg` = 30; `checksurfdist` = True with `maxsurfdist` = 1% of the
    diagonal of the bounding box of the input mesh (MeshLab default: the only parameter that depends on the input);
    `splitflag`, `collapseflag`, `swapflag`, `smoothflag`, `reprojectflag` = True; `selectedonly` = False.
  - After the filter: if the mesh has more than one component the largest one (by faces) is kept and the unreferenced
    vertices are removed (counted). Nothing else: no repair of the non-manifold edges (counted).
  - FaceVerse: faces inverted AFTER the remesh (F[:, ::-1], as `zs_stage.py --flip-faces` of the stores).
- **It is applied to every input mesh**, original included: the 6 topologies (original, remesh, down8k, noisy, up60k,
  crop) of the 100 evaluated subjects of each view. It uses neither labels nor GT.
- **Validity** on all 1,800 meshes: one component, no isolated vertex, operators computed (finite eigenvalues,
  k = 128). Non-manifold edges, edge (median, CV), vertices, area after / before per label: reported. Determinism:
  10 fixed meshes (the first 10 in the name order of HIFI3D) rediscretized twice must coincide.
- **If a mesh is not valid**: after the cleanup above, if it remains invalid it becomes NaN and its rows are dropped
  from all columns (common mask, counted). If in a view more than 1% of the meshes are not valid, that view does not
  enter the rule (sec. 5), which then requires 2 domains among the remaining ones.

## 2. Pipeline (the official one, only the input changes)

- Views: FaceScape dev (`datasets/DEV_FACESCAPE/eval_view`), HIFI3D (`datasets/HIFI3D/eval_view`), neutral FaceVerse
  (`datasets/FACEVERSE_ZS/eval_view`); subjects and face orientation from the `subjects.json` of the official stores
  (`d3_pools.POOLS`, imported read-only): same subjects and same 6 topologies as the official evaluation.
  **Excluded**: Ava-256 (untouched confirmatory test), FaMoS TEST; FaMoS TRAIN and the FLAME of D1 are not part of D4.
- Scale table: `v3_work/trainer/tools/build_scale_table.py --view-dir <mesh canoniche> --domain <dominio>` (area in
  mm^2 of the CANONICAL mesh; domain that of the official table of the view).
- Operators: `v2_work/potential/areanorm_operators.py --k-eig 128` (as for the stores and bp_e3).
- Embeddings: `eval_v3.py -- experiments/zs3dmm/zs_embed.py` with the arguments of the stores (`bp_e3.sbatch`:
  `FORMA_V3_FACTORIZED_OUT=full`, `--checkpoint_selector best_by_clean`, `--pair_mode cross_topology --seed 1234`, ...),
  checkpoint and `--dist_npz` of the store of the view and of the arm.
- **Arms**: factorized s1234 and factorized s2345 (primary; d_P = ||u|| x dp_per_unit, calibrated d_F with the official
  c of `factorized_calibration.csv`, `diag.arm_distances`); ctrlfr s1234 (secondary, ||z||).
- **Chain check**: factorized s1234 on the operators of the official HIFI3D store
  (`datasets/V3_OPS_CACHE/8e8f81d5f0204394`), in the same job, gives back the store (maximum deviation <= 1e-3).

## 3. Rows, groups, replicates

- all_cross rows with FR and SR GT (`bp_paired_e2.all_cross_rows`, those of amendment 3 of the competitors); for
  neutral FaceVerse the rows and GTs of FaceVerse (same subjects and topologies).
- Groups:
  - **nocrop_cross (primary)**: rows without crop on both sides, different topologies (20 ordered pairs); the keys must
    coincide with `fact_paired.rows_for` (for FaceVerse `mesh_pair_nocrop`);
  - **same topology**: the same pairs of subjects with the same label on both sides, 5 labels without crop (as in
    sec. 6 of amendment 3); also per label (descriptive);
  - **all_cross** and **rows with crop** (one side crop): secondary.
- Spearman on the rows of the group, weighted c_a c_b with the counts of the replicate (`diag.wspearman`, identical to
  repeated rows). Per-subject bootstrap, 1000 replicates, counts of `fact_paired.main` (`default_rng(seme)`) with the
  seed of the official primary group of the view: **HIFI3D 990708, FaceScape 796786, FaceVerse 271049** (those of D3);
  the same replicates for all groups and all columns (paired comparisons).
- Common mask: rows with all columns finite (original and canonical arms, GT); removed rows counted.
- Columns: per arm, original input (official stores) and canonical input. Declared GTs: d_P with SR (primary), cal.
  d_F with FR (constraint), ctrlfr with FR (secondary); all column x GT combinations are saved (descriptive).
- Paired delta = rho(canonical) - rho(original), same rows and replicates; 95% percentile CI, P(delta <= 0).

## 4. Checks

- K1: the arms on the original input on nocrop_cross give back the D3 values (`d3_spearman.csv`, rows `cross`, columns
  `factorized_s1234|dP|shape` and `factorized_s2345|dP|shape` with SR): same number of rows (FaceScape 88,725, HIFI3D
  98,224, neutral FaceVerse 99,000) and deviation <= 1e-6 on the point. If the common mask of D4 removes additional
  rows, this is declared and the comparison is done on the common rows.
- K2: chain check (sec. 2). K3: determinism of the remesher (sec. 1). K4: validity (sec. 1).
- K5: keys and GT of nocrop_cross = `fact_paired.rows_for` (`bp_paired_e2.check_rows`).

## 5. Preregistered reading

For each of the two factorized seeds (s1234, s2345), on nocrop_cross:

- **P(seed)** holds if (i) in at least **2 domains out of 3** delta(d_P, SR) >= **+0.02** with the 95% CI above 0, and
  (ii) in **all 3** domains delta(cal. d_F, FR) >= **-0.02** (point estimate).
- **USEFUL** if P holds in both seeds; **NOT CONFIRMED** if in one only; **NO** if in neither.
- In addition, **HARMFUL** if in both seeds at least 2 domains out of 3 have delta(d_P, SR) <= -0.02 with CI below 0.

Why these thresholds: +0.02 is the gap measured on HIFI3D (+0.020 / +0.019) and about 40% of that of FaceScape
(+0.053 / +0.050); above the typical half-width of the CIs of the paired deltas of D3 (0.01-0.02), hence resolvable.
A test-time step that costs one remesh per mesh must buy at least as much as the smallest gap on two domains. The
threshold is demanding: with the measured gaps, P requires closing almost all of the gap on HIFI3D (or going beyond the
gap on FaceVerse, +0.01) in addition to FaceScape; it measures practical usefulness, not the mechanism. -0.02 on FR:
the same order, so that the gain in shape is not paid for with form-with-size. Two seeds, as in the readings of D3.

Descriptive, alongside (not rules): ctrlfr s1234 (FR and SR); per domain and arm the **residual** same topology -
nocrop_cross before and after canonicalization, with CI, and their difference; the recovered fraction
delta(nocrop_cross) / (residual before), reported only where the residual before has a CI above 0; all_cross and rows
with crop; same topology per label.

## 6. Measured cost per mesh

- Remesh: time per mesh for all 1,800 (one thread per process, processes in parallel on the node), median and p90 per
  label.
- Operators: canonical versus original on a fixed sample (the first 3 evaluated subjects by id x 6 topologies x 3
  views = 54 pairs), same process, one thread, alternating (original, canonical) so as not to confound node drift.
- Embeddings: wall time of the GPU job for the 600 canonical meshes of HIFI3D against the 600 original meshes of the
  chain check (same job, same GPU, factorized s1234).
- Comparison: (remesh + canonical operators) versus operators on the original, per mesh.

## 7. Resources, timings, cleanup

- CPU: <partition> partition. GPU: A100s of <host> (`<partition>`, QoS <qos>, `--requeue`, at most 2 GPUs,
  `gpufree` first), only for the embeddings, to be finished by 09:00 UTC (afterwards the A100s are needed for the
  evaluation of the ablation). If at 09:00 UTC embeddings are missing, the job is cancelled and the missing arms are
  declared; the rule is evaluated only if both factorized seeds are complete on the 3 domains, otherwise "not
  evaluable".
- Canonical meshes in `datasets/DIAG_D4/<view>/in`, operators in `datasets/V3_OPS_CACHE/diag_d4/<view>/ops` (outside
  git, deleted at the end of the work); embeddings and per-mesh statistics in `experiments/runs/evidence/diagnostics/d4/` (npz
  outside git); numbers in `d4_spearman.csv`, `d4_delta.csv`, `d4/controls.json`, `d4/remesh_stats.json`,
  `d4/cost.json`; results in `results_d4.md`.
- New code in `experiments/diagnostics/d4_*.py` (`d4_remesh.py`, `d4_stats.py`, `d4_cost.py`), `d4.sbatch`,
  `d4_embed.sbatch`, `d4_run.sh`; `fact_paired.py`, `fact_summary.py`, `diag.py`, `d1_stats.py`, `d3_*.py`,
  `eval_ablation*.py` and `v3_work/stream/` imported read-only or not touched.

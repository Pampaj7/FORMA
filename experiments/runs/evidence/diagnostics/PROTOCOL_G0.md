> English translation of the original protocol file experiments/runs/evidence/diagnostics/PROTOCOL_G0.md; original SHA-256 eee7afefe2d7baf1a4cd67e935e5d34e670d35ac2003bfada037e3f7f9b4c17c. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# Gate G0: does the ArcFace-render teacher, used as a metric, order the pairs like the FR/SR GTs? (protocol, written BEFORE the numbers)

Written on 12 October 2026 at the request of the lead author, BEFORE any render, embedding or
Spearman of the teacher of this protocol. The sha256 fingerprint of this file is in the message of the commit that
introduces it and in `PROTOCOL_G0.sha256`; every change goes into a dated amendment. It is a GATE at zero training
cost: no model is trained, no G0 number is a method or a result of the paper.

## 0. What had already been seen before writing

- **The ArcFace-render gate of 6 October** (`experiments/runs/arcface_render_zs/`, recognition, not graded distance):
  normal map 3 views rank-1 FaceVerse with expressions 0.867, HIFI3D 0.998; shaded 0.750 / 0.984; normal map -
  shaded on FaceVerse +0.117 [+0.094, +0.142].
- **The distillation pilot of 7 October** (`experiments/runs/distill_pilot/summary.md`): student in the BFM convention rank-1
  0.332 (FaceVerse) and 0.224 (HIFI3D), 0.383 and 0.224 for the normal-map teacher; it passes neither of the two
  criteria. The v2 (`experiments/distill/*_v2*`) was deleted without evaluation.
- **The closest precedent (8 October, `experiments/runs/data_scale_ood/arcface_vs_scale_hifi3d.md`)**: with the GT of that
  time (`maxabs`, not FR/SR) on HIFI3D nocrop_cross the Spearman of ArcFace is 0.242 [0.162, 0.330] with normal maps
  and 0.245 shaded, against 0.630 for e108 and 0.372 for Chamfer. WS1 (`paper/BOARD_DIARY.md`): ArcFace 0.29-0.38 in
  the synthetic ranking of that time. **Expected, declared here: the teacher orders the graded distances poorly
  (reading NO).** GT, arms and rows of G0 are different: the precedent does not decide the outcome.
- **The values of the comparisons on the same rows are published** (`d3_spearman.csv`, `results.md` of D1,
  `factorized_paired.csv`): d_P with SR, factorized s1234 / s2345: FaceScape 0.747 / 0.753, HIFI3D 0.622 / 0.613,
  neutral FaceVerse 0.333 / 0.372, subdivided FLAME 0.806 / 0.806, FaMoS TRAIN 0.839 / 0.828; B-GNM `vb_sr` FaceScape
  0.854, HIFI3D 0.607, neutral FaceVerse 0.399. The thresholds (sec. 6) are relative to these values.
- **Teacher embeddings already on disk**: HIFI3D, normal map and shaded, the 600 evaluated meshes
  (`experiments/runs/arcface_render_zs/hifi3d/{normals,shaded}/arcface_views.npz`). Here they serve only as a chain check (K2).
  As far as the repo shows, no Spearman of the teacher with the FR or SR GT has ever been computed.
- **"Best ArcFace" configuration** of `experiments/runs/indomain_recog` (per-mesh framing, smoothed normals): seen, NOT used
  (sec. 2).
- Probes of this morning, no render nor embedding: the meshes of FLAME (D1) and of FaMoS TRAIN (D3) were deleted at the
  end of D1 / D3 (GT, arm embeddings and scale tables remain); `datasets/ABL2X2_D1/in` (2x2 ablation, 2,000 FLAME
  meshes) is not used (it does not belong to G0 and has no provenance checks here).

## 1. Question

Distillation (`paper/PLAN_DISTILL.md`) should give a supervision that does not depend on the generator: a 2D recognizer
trained on real faces, applied to renders of the geometry alone. D1-D4 and the 2x2 ablation say that the learned
metric drops on never-seen generators and that a linear head learned elsewhere transfers little. **G0 asks, without
training: does the teacher, used directly as a metric (1 - cosine), order the pairs of meshes consistently with the
FR/SR GTs on the never-seen families, better than d_P?** If not, a student that imitates it has nothing to gain on the
FR/SR benchmark (a necessary condition, not a sufficient one: the pilot student reached 22-38% of the teacher in
rank-1, 36-66% in the secondary convention).

## 2. The teacher

Existing pipeline, imported and not rewritten: `experiments/zs3dmm/zs_arcface_render.py` (renderer, camera, normal map, frame
check) + `experiments/multiface/ws3a_perceptual.py` (`calibrate_arcface`, `stage_embed`) + `experiments/baselines/
arcface_fixed.py`. **The configuration is that of the pilot teacher** (`experiments/distill/teacher_labels.py`), i.e. the
normal map of the gate, which in the gate and in the pilot gave the best numbers (sec. 0):

- mesh rotated from the frame of the set to that of the renderer (up -y, nose -z) with ONE rotation per set, then
  `normalize_maxabs` per mesh (centre of the vertices, / max |coordinate|: the teacher is size-blind);
- **single camera per set** (`zs_arcface_render.compute_camera`: mean centre of the bboxes, scale that frames all the
  meshes at all yaws, margin 1.02), 512 px, **yaw 0, -30, +30**;
- **normal map** (`render_normals`, face normals in camera space turned towards the camera, RGB = (n + 1) / 2, same
  SSAA and painter's order as `render_mesh`);
- **fixed crop**: insightface detector (`det_10g` of `buffalo_l`) on the SHADED renders of ALL meshes of the set,
  per-yaw median of the 5 landmarks, `estimate_norm` -> frozen 2x3 similarity (`calibrate_arcface`), copied onto the
  normal maps (rule of the gate: same camera and geometry, same box); the detector is no longer used after the
  calibration; its failures per label are counted (expected: 100% on noisy, as in the gate);
- **ArcFace `buffalo_l` / `w600k_r50.onnx`**, onnxruntime CPU, one thread per session (`stage_embed`); per-view
  embedding L2; **mesh embedding = mean of the 3 views, then L2**; **distance d_T = 1 - cosine**.

Why not "best ArcFace" (`indomain_recog`, revision 1, point C): it is not the pilot teacher, in domain it is not
uniformly better (ICT without crop AUC 0.987 against 0.994 of the domain camera, rank-1 with crop ICT 0.980 against
0.993) and choosing it now would be a choice among configurations already seen. It is reported as outside the
protocol.

**Render sets** (camera and crop are per set: they use the meshes of the set, NEVER labels or GT; it is a transductive
dependence on the geometries alone, the same as in the gate, declared in every table):

| set | meshes | expected rotation | why |
|---|---|---|---|
| `facescape` | `datasets/DEV_FACESCAPE/eval_view/npz`, 100 subjects x 6 labels | `x180` | native frame up +y, nose +z (E12, R about I) |
| `hifi3d` | `datasets/HIFI3D/eval_view/npz`, 100 x 6 | `x180` | as in the gate |
| `faceverse_neutral` | `datasets/FACEVERSE_ZS/eval_view/npz`, 100 x 6 | `none` | FaceVerse already up -y, nose -z (gate) |
| `flame2023_s1` | FLAME 2023 of D1, subdivided 1-to-4, 200 x 5 | `x180` | canonical FLAME frame (E12: R = I) |
| `famos` | FaMoS TRAIN of D3, 80 x 5 | `x180` | FLAME patch in the canonical frame |
| `bfm`, `ict`, `gnm` | held-out data of the c calibration, 100 x 5 each | `none`, `x180`, `x180` | as `teacher_labels.DOMAINS` |

Subjects of the three views: the 100 evaluated ones (`d3_pools.subjects(...)["evaluated"]`, the same as the official
stores); for HIFI3D they must coincide with those of the gate (check K2). **Frame check**
(`zs_arcface_render.frame_check`, 4 subjects per set, the 4 candidate rotations) BEFORE any embedding: if the verdict
("upright", i.e. upright, and vertex closest to the camera at the centre of the bbox) contradicts the expected rotation, the rotation
of the frame check is used and this is declared.

**Meshes that no longer exist on disk**, regenerated in the job's `/tmp` with the code that produced them (imported):
- `flame2023_s1`: `d1_gen.identities` + `d1_gen.work_mesh` + `views.discretize`, same seeds as D1;
- `famos`: `d3_famos.work_mesh` + `views.discretize`, same seeds as D3 (only the 80 TRAIN persons; no file of the TEST
  persons);
- held-out `bfm`, `ict`, `gnm`: `fact_calib.stage` (the raw meshes from the sources of the spec, as in the
  calibration).
Check K3 (sec. 5): number of vertices and raw area of each mesh = the scale tables with which the arms were evaluated
(`d1/scale_table.npz`, `d3/famos/scale_table.npz`, `datasets/V3_OPS_CACHE/heldout_calib/scale_table.npz`).

**License.** The insightface weights (`buffalo_l`: detector and `w600k_r50`) are distributed for non-commercial
research only. G0 uses them for a diagnostic; a student distilled from them would probably inherit the restriction, to
be kept in mind for the release of the model and of the dataset.

## 3. Evaluation sets, rows, comparisons

Same subjects and rows as the official evaluation and the diagnostics; no new data. **Never Ava-256, never FaMoS
TEST.**

| set | group | rows | GT | bootstrap seed | comparisons |
|---|---|---|---|---|---|
| FaceScape dev | `nocrop_cross` (primary) | 88,725 | `facescape_{sr,fr}` of `fact_paired.rows_for` | 796786 | d_P, cal. d_F (s1234, s2345), ICP mm, B-GNM, B-FLAME |
| HIFI3D | `nocrop_cross` (primary) | 98,224 | `hifi3d_{sr,fr}` | 990708 | same |
| neutral FaceVerse | `nocrop_cross` (`mesh_pair_nocrop`, primary) | 99,000 | `faceverse_{sr,fr}` | 271049 | same (ICP mm of the neutral meshes) |
| the three views | rows with crop (secondary) | 49,500 per view | `bp_paired_e2.all_cross_rows` | the same as the view | same |
| subdivided FLAME 2023 | rows of D1 | 398,000 | `d1/gt_flame2023_s1.npz` | `SeedSequence([20261113, 3])` | d_P, cal. d_F, B-GNM (crossed), B-FLAME (exact prior: reference only) |
| FaMoS TRAIN (real) | rows of D3 | 63,200 | `d3/famos/gt_famos.npz` | `SeedSequence([20261123, 0])` | d_P, cal. d_F |

- **Nocrop rows of the three views** = those of D3 (`d3_stats.view_data`, imported: rows and GT of
  `fact_paired.rows_for`, mask of `fact_paired.main` with B finite), FLAME and FaMoS = `d3_stats.set_data` (rows of
  `diag.rows`, different subjects, different labels). **Rows with crop**: the all_cross rows with the crop on one side
  (as in D4), common mask over all columns, removed rows counted.
- **Columns.** Teacher d_T (read with SR and with FR). Arms factorized s1234 and s2345 (official stores, `d1/emb`,
  `d3/famos/emb`): d_P (`shape`, with SR) and calibrated d_F (`form_cal`, official c, with FR). ICP mm =
  `mm_rigid_icp_chamfer` (ICP + Chamfer in mm, matrices of `experiments/runs/evidence/baselines_mm/<view>/mm` and
  `faceverse_neutral/blmm/mm`), read with SR and with FR. B = variant B of the fit without expression (amendment 1 of
  the parametric competitors), GNM and FLAME 2023 Open: `vb_sr` with SR, `vb_fr` with FR (`fit_e1.npz` and, for the
  crop, `fit_e2_crop.npz`; FLAME: `d1/bp`). **ICP mm on FLAME and FaMoS, B on FaMoS: they do not exist and are not
  computed** (G0 is zero-cost; the cells are "not available").
- If a comparison column has non-finite values on rows of the primary (expected only for ICP mm on neutral FaceVerse,
  never checked), its delta is computed on the rows where it is finite, counted; all other columns stay on the rows of
  the primary.
- **Spearman** weighted c_a c_b with the counts of the replicate (`diag.wranks` / `diag.wpearson`, equal to the sample
  with repeated rows), average ranks on ties. **Per-subject bootstrap**, 1000 replicates, the counts of the seeds in
  the table (the published ones: no new seed), the SAME replicates for all columns and groups of a set. 95% percentile
  CI, P(delta <= 0).
- **Paired deltas** (same rows and replicates): teacher - d_P (SR) and teacher - cal. d_F (FR) per seed; teacher - ICP
  mm (SR and FR); teacher - B-GNM, teacher - B-FLAME (`vb_sr` with SR, `vb_fr` with FR).

## 4. Combination teacher + model size (DESCRIPTIVE)

d_TF = sqrt((S_i - S_j)^2 + S_i S_j (c_T d_T)^2), S = exp(z_0) of the factorized arm of the same seed (the formula of
`fact_paired.distances`, with d_T in place of d_P). **c_T is fixed ONLY on the synthetic held-out data** of the
calibration (`bfm`, `ict`, `gnm`, 100 subjects x 5 labels each), with the rule of `fact_calib.calib_one`: pairs of the
same domain, different subjects, different labels; c_T = median(GT d_P) / median(d_T), GT d_P = `c3f/gt_sr.npz` x
`dP_per_unit`. A single c_T for both seeds (d_T does not depend on the seed). Read with FR, delta against the cal. d_F
of the same seed; never in the rule.

## 5. Checks

- **K1 references**: d_P (SR) and cal. d_F (FR) of the two seeds and B (`vb_sr`, `vb_fr`) on the primary rows =
  `d3_spearman.csv` (rows `cross`; B on FLAME = `d1_spearman.csv`), deviation <= 1e-9 on the point and on the CI
  bounds, same number of rows; ICP mm on FaceScape and HIFI3D = the `mm_rigid_icp_chamfer` row of
  `factorized_paired.csv` (deviation <= 1e-9).
- **K2 teacher chain**: on HIFI3D subjects = those of the gate; per-view embeddings recomputed =
  `arcface_render_zs/hifi3d/normals/arcface_views.npz` (maximum deviation <= 1e-3, as K2 of D4).
- **K3 regenerated meshes**: for FLAME, FaMoS and held-out, equal vertices and raw area with relative deviation <= 1e-6
  with respect to the scale table of the arms, per mesh. up60k (qslim decimation) may not be reproducible bit for bit:
  if K3 fails ONLY on up60k with vertices within 1% and area within 1e-3 relative, the mesh is used and this is
  declared; otherwise the rows of the failed meshes are dropped from all columns (counted).
- **K4 embeddings**: all finite, per-view norm 1 within 1e-3, one row per expected mesh (1,800 + 1,000 + 400 + 1,500).
- **K5 statistics chain** (`g0_test.py`, before the real numbers): with a fake "teacher" = d_P of s1234 the deltas
  against d_P s1234 are 0 on all replicates and K1 passes.
- **K6 c**: the c of the two arms recomputed on the same held-out data with the same code as c_T = `c_median` of
  `factorized_calibration.csv` (deviation <= 1e-9): rows and GT of c_T are those of the calibration.

## 6. Preregistered reading

Families of the rule: the **three of the FR/SR benchmark, never seen in training** (FaceScape dev, HIFI3D, neutral
FaceVerse; FaceScape is the dev domain, no gradient), group nocrop_cross; alternatively **FaMoS TRAIN**, the only real
family. For each of the two factorized seeds (s1234, s2345):

- **P(seed)** holds if Delta_SR = rho(d_T, SR) - rho(d_P, SR) is **>= +0.05 with the 95% CI above 0** in **at least 2
  of the 3 families**, OR on **FaMoS TRAIN**.
- **PROMISING** if P holds in both seeds; **UNRESOLVED** if in one only; **NO** if in neither.
- In addition, descriptive, **BELOW** if in both seeds at least 2 families out of 3 have Delta_SR with the CI below 0
  (the teacher orders worse than d_P).

Why these thresholds:
- +0.05 is the threshold of R3 (D2) and of R_A (D3): the minimum gain that justifies a new component of the method; it
  is about half of the generator gap of D1 (+0.11) and more than twice the typical half-width of the CIs of the paired
  deltas of D3-D4 (0.01-0.02), hence resolvable.
- The student does not match the teacher (pilot: 22-38% of its rank-1): a teacher that beats d_P by a little leaves no
  margin to a student that must also stay invariant to discretization. The gate is necessary, not sufficient.
- 2 families out of 3: a gain on a single family can be an idiosyncrasy of the domain (FaceVerse sits at 0.33-0.40 for
  all methods). FaMoS TRAIN alone is enough because it is real: a gain there would say that the teacher brings shape
  information about real faces that d_P lacks.
- Both seeds: d_P differs between the seeds by up to 0.04 (FaceVerse 0.333 / 0.372); the rule must not depend on the
  weaker seed.
- SR only: the teacher is size-blind (maxabs per mesh) and FR contains size; FR is read with the combination of sec. 4,
  descriptive.

**Descriptive, alongside (not rules)**: subdivided FLAME with the same rule per seed (fourth never-seen generator,
synthetic); teacher with FR against cal. d_F; combination against cal. d_F; teacher against ICP mm and B; rows with
crop; the numbers of the pilot and of its teacher (`distill_pilot/summary.md`), reported as they are.

**What would change** (declared now): PROMISING -> a distillation protocol towards FR/SR can be written (outside G0);
NO -> the ArcFace-render teacher is not a lever for the FR/SR benchmark and distillation towards it is not relaunched;
it remains a recognition baseline; UNRESOLVED -> no decision from G0.

## 7. Measured cost of the teacher per mesh

- **Per mesh** (enrolment): reading + 3 normal maps + 3 crops + 3 ArcFace forwards + mean, on a fixed sample: the first
  3 evaluated subjects by id x 6 labels x 3 views of the benchmark = 54 meshes, ONE process with ONE thread
  (onnxruntime intra-op 1, OMP/MKL/OpenBLAS 1), after one excluded warm-up mesh, on a CPU node of `<partition>` (host
  and CPU in the report). Median, p10, p90, per label and total; separate entries for render and embedding.
- **One-off per set** (camera, shaded renders, detector calibration): wall seconds and number of processes from the
  real jobs, reported separately (they are not a per-mesh cost).
- **Job throughput**: wall seconds per set and per phase with N processes (from the logs), meshes per second.
- No cost number of the arms is remeasured; for context the ones already measured are cited (D4 `cost.json`,
  `indomain_recog`), declaring that they come from other nodes.

## 8. Resources, outputs, cleanup

- **CPU** on `<partition>` for everything: ArcFace and the detector run on onnxruntime CPU as in the gate; the
  embeddings of the arms already exist. **No GPU.**
- New code in `experiments/diagnostics/g0_*.py` (`g0_meshes.py` regenerated meshes and K3, `g0_teacher.py` frame check, render,
  calibration, embedding, cost; `g0_stats.py` rows, columns, bootstrap, deltas, reading, `results_g0.md`;
  `g0_test.py` K5) and `g0.sbatch`. Imported read-only: `zs_arcface_render.py`, `ws3a_perceptual.py`,
  `arcface_fixed.py`, `diag.py`, `d1_gen.py`, `d3_famos.py`, `d3_stats.py`, `d3_pools.py`, `fact_paired.py`,
  `fact_calib.py`, `bp_paired_e2.py`, `blmm_eval.py`. Not touched: `fact_paired.py`, `fact_summary.py`,
  `v3_work/stream/`, `paper/` (except the entry "12 October, G0" of `paper/BOARD_DIARY.md`), other people's jobs.
- Outputs in `experiments/runs/evidence/diagnostics/`: `g0/teacher/<insieme>/teacher.npz` (outside git), `camera.json`,
  `arcface_align.json`, `timing.json`, `frame_check.json` (in git); `g0/meshes.json` (K3), `g0/controls.json`,
  `g0/readings.json`, `g0/cost.json`, `g0/reps.npz` (outside git); `g0_spearman.csv`, `g0_delta.csv`,
  `results_g0.md`.
- **Regenerated meshes and renders in the job's `/tmp`** (RAM: `--mem` includes the renders, about 0.5 GB per 600
  meshes), deleted on exit; no mesh, render, face image, npz or weight in git. Data derived from FaMoS (MPI license):
  never in git. Disk: it is checked that at least 300 GB remain free in the quota.

## 9. Outside this protocol

Any training or distillation; other teacher configurations (shaded, "best ArcFace", other views or resolutions) except
as a declared amendment; other arms (C3M, ctrlfr, dual); FaceVerse with expressions; identity recognition (already
measured by the gate); ICP mm and B where they do not exist; FaMoS TEST and Ava-256.

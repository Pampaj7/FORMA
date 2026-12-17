> English translation of the original protocol file experiments/runs/evidence/faceverse_neutral/PROTOCOL.md; original SHA-256 10e91fb06b62246a052eee90c2041c2d6964b8f87a12bcd818badfb7d9f1868e. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# Neutral FaceVerse versus FaceVerse with expressions: protocol (written on 10 October 2026, BEFORE any computation)

No number of the neutral view exists at this time. Code in `v3_work/faceverse_neutral/` (plus a step `fvn` in
`v3_work/trainer/ablations/c3f/eval_body.sh` and the view `faceverse_neutral` in `experiments/baselines_mm/blmm.py`), numbers
here. Hash of this file in `PROTOCOL.sha256`.

## 0. Question

On FaceVerse with expressions (`trainer_v3/factorized_results.md`, FaceVerse section) the graded Spearman is around 0.3
for all methods (arms 0.26-0.34 with FR, mm baselines 0.20-0.34, oracle size 0.209), while the rank-1 of the arms is
0.93. Does the limit come from the expressions or from the FaceVerse domain (CV of the size 1.8%, arbitrary units)?

## 1. What is computed

**Neutral view.** `datasets/FACEVERSE_ZS/eval_view`: the same 500 identities of the pool (`id910000`-`id910499`), the
same 6 topologies per identity (original, remesh, crop, noisy, down8k, up60k), NEUTRAL meshes (`FACEVERSE_ZS/topo`).
The view with expressions (`expr_view`, `expr_topo`) differs ONLY in the random expression of each mesh (3-8
blendshapes, coefficients 0.3-1.0, `expr_view/manifest.json`). Same file names in the two views (checked: `diff` of
the lists empty), so `zs_stage.select_subjects(seed 1234)` draws the same 100 evaluated subjects.

Interpretation of "one neutral mesh per identity": every mesh with expression is replaced by the neutral mesh of the
same identity IN THE SAME TOPOLOGY. In this way only one thing changes, the expression; rows, pairs and topologies stay
those of the graded evaluation with expressions. (The variant with a single mesh per identity, the original, is not
computed: it would also remove the comparison between different topologies and would mix two effects.)

**Rows.** Graded at mesh-pair level, without crop, different topologies (`nocrop_cross` / `mesh_pair_nocrop`): pairs of
meshes (s_a, t_a), (s_b, t_b) with s_a != s_b, t_a != t_b, neither of the two a crop; 100 subjects x 5 topologies,
99,000 rows. Each row carries the GT of its pair of subjects.

**GT (the same matrices as the view with expressions).** FR and SR = `datasets/CANONICAL_GT/eval/faceverse_{fr,sr}.npz`,
maxabs = `FACEVERSE_ZS/eval_view/gt_matrix.npz` (same file, same sha256 c0ac3252..., as `expr_view/gt_matrix.npz`).
All three are already defined on the neutral identity (`experiments/runs/evidence/e12/protocol.md` lines 18-21), so in the
neutral view the GT describes exactly the observed geometry.

**Methods.**
- Arms at 21,096 steps, EMA weights: factorized s1234/s2345, factorized2 s1234/s2345 (d_F for FR and maxabs, d_P for
  SR, as in `fact_summary.py`), ctrlfr s1234/s2345 (||z||); C3M (factorized, epoch 205, d_F / d_P). Embeddings [s, u]
  (or z) from the same pipeline as the `form` step of `eval_body.sh` (`eval_v3.py`, `FORMA_V3_FACTORIZED_OUT=full`, BFM
  convention `_flip`, operator cache), with the scale table of the neutral view (`build_scale_table.py --view-dir
  FACEVERSE_ZS/eval_view/npz --domain faceverse`, written here in `scale_tables/fv_eval.npz`).
- e108 (size-blind): embeddings with `experiments/zs3dmm/zs_zeroshot.sbatch` (`FORMA_ZS_PART=embed`, `_flip`), the same
  pipeline as the embeddings with expressions (`ws_faceverse_expr/.../scale_e108_flip_topology`); Euclidean distance.
- Baselines (`experiments/baselines_mm`, code unchanged, new view `faceverse_neutral`): ICP + Chamfer in mm, per-pair NICP in
  mm, NICP on template in mm, per-pair NICP in cs mode, estimated size (|log robust CS|, from the observed mesh), oracle
  size (|log S| of the FR GT). L and CS_ref of FaceVerse stay those of `params.json` (already computed on the neutral
  original meshes).

**Bootstrap.** Per subject, 1000 replicates, seed 1234, `eval_factorized.boot_rows` (row weight = product of the counts
of the two subjects), 95% percentile CI. The same function and the same seed for ALL methods and for BOTH views: the
neutral versus expressions table is computed here with a single code. Rows with a non-finite distance (failed NICP)
excluded for that method, counted and reported.

**Checks (before reading the neutral view).**
1. View with expressions recomputed here: the points of the arms and of C3M must coincide with
   `factorized_results.csv` and `c3f_eval/form/fv/v3factorizedc3me205/form_spearman.csv` (and also the CIs: same
   function, same seed); the points of the baselines and of e108 with `baselines_mm/spearman.csv` (`mesh_pair_nocrop`).
   The CIs of the published baselines used the E12 seed: here recomputed with seed 1234, the difference is reported.
2. Neutral view: the points of the arms must coincide with the output of `eval_factorized.py` of the `fvn` step
   (`form/<tag>/form_spearman.csv`).

## 2. Reading rule (fixed now)

Primary GT FR; SR reported and read with the same rule as secondary. "Models" = the 6 arms + C3M; "all methods" =
models + e108 + the 6 baselines.

- **DOMAIN**: if in the neutral view the graded point stays <= 0.35 for all methods, the limit is the FaceVerse domain
  (little size variation, arbitrary units, geometry), not the expressions.
- **EXPRESSIONS**: if in the neutral view the point rises clearly, i.e. > 0.5 for all models, the limit is the
  expressions.
- Otherwise (some method above 0.35 but not all models above 0.5): **INTERMEDIATE**, both factors matter; the
  neutral - expressions differences per method are reported, without a clear verdict.

Also reported, as description and not for the verdict: the neutral oracle size (if it stays low, FR on FaceVerse is
almost entirely shape); the rank-1 is not recomputed (it is not the question).

> English translation of the original protocol file experiments/cross_template/PLAN.md; original SHA-256 dfbd8f0a05389a7a2d73a4b57300b4e2e63a94629d2661256d845ba458e2e324. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# Cross-template benchmark: PLAN (written BEFORE any number)

21 October 2026, at the request of the lead author. Requirement of the
authors: without identities REMAPPED onto the connectivities of other templates the cross-topology claim cannot be
confirmed; the remapping is the core of the experiment. The paper today evaluates only discretizations of the SAME base
mesh (original, remesh, down8k, up60k, noisy): no pair across templates.

**Nature of the result: DESCRIPTIVE and POST HOC.** The models are frozen and already chosen; no preregistered success
threshold, no selection on these numbers. The only rules fixed here before the computations are: row sets, exclusion
threshold for the transfers, readings, seeds and replicates. No number of the methods has been looked at.

Code in `experiments/cross_template/`, outputs in `experiments/runs/evidence/cross_template/`, transferred meshes in
`datasets/CROSS_TEMPLATE/` (outside git). Not touched: `paper/`, `experiments/runs/evidence/ava256_conf`, the frozen worktree,
Ava-256, FaMoS TEST and the data of the human study.

## 1. Identities (sources)

The evaluation identities of the benchmark, the SAME 100 subjects of each view (`blmm.subjects`, seed 1234):

| source | identities | original geometry (weights on disk) | zero-shot for |
|---|---|---|---|
| HIFI3D | 100 from `HIFI3D/eval_view` (id900000+) | `HIFI3D/identities/hifiNNNN.npz`, whole head from the weights | Compact, Open (Full: in domain) |
| FaceScape (dev) | 100 from `DEV_FACESCAPE/eval_view` (id930000+) | `DEV_FACESCAPE/identities/fsNNNN.npz`, neutral bilinear | Compact, Open (Full: in domain) |
| neutral FaceVerse | 100 from `FACEVERSE_ZS/eval_view` (id910000+) | `FACEVERSE_ZS/identities/fvNNNN.npz` | Compact, Open (Full: in domain) |

Fresh identities from GNM / ICT / FLAME 2023 Open: NOT in this round (the templates of Compact and Open saw them in
training; they would serve only as an in-domain check). Out: Ava-256, FaMoS TEST.

## 2. Target templates (connectivity)

Each identity goes onto ALL templates available for the evaluation (9). No training, no release of meshes.

| template | connectivity used | NICP starting shape | unified map |
|---|---|---|---|
| hifi3d | that of the `original` meshes of `HIFI3D/eval_view` | original of a NON-evaluated subject (`blmm.template_subjects`, the first one) | `vidx_hifi3d` |
| facescape | `original` of `DEV_FACESCAPE/eval_view` | same | `vidx_facescape` |
| faceverse | `original` of `FACEVERSE_ZS/eval_view` | same | `vidx_faceverse` |
| bfm (BFM 2009, 3DDFA crop p23470) | `original` REMESH | mean of the 500 original meshes (`domains.bfm`) | `vidx_bfm` |
| bfm2019 | topology of the stream views (`sources.MMSource`, release) | mean of the model | `STREAM/maps/bfm2019.npz` |
| flame2023 (FLAME 2023 Open) | same (face mask) | mean of the model | `vidx_flame` (same topology) |
| gnm | same (hockey_mask) | mean | `vidx_gnm` |
| ict | same (Face patch) | mean | `vidx_ict` |
| multiface | tracked (5,471 v.) | GPA mean of the neutrals (`domains.multiface`) | `vidx_multiface` |

For each source one of the 9 is the NATIVE one: the mesh is exactly the `original` of the benchmark view (no transfer,
residual 0). The other 8 are transfers: 3 x 100 x 8 = 2,400 transfers, 2,700 meshes.

## 3. Transfer (registration)

Everything in the E12 GT-F frame in mm (`cgt.Canon.to_F`: u_d R_d p + t_d, the same as the scale tables of the encoders
and of the mm baselines). For identity i of source A and template B:

1. source surface = whole head of the identity from the weights (largest connected component of the triangles of the
   model, no eyeballs), in mm;
2. correspondences known from the unified space: the 1,478 points of the unified region on the source
   (`sp.map(A, V_i)`, the same map as the GT) and on template B (points of the whole model of B projected onto the
   closest point of the connectivity of B; kept those closer than 1e-3 mm, i.e. inside the patch of B);
3. similarity (Umeyama) of the template on the corresponding points, then NICP of B on the source surface
   (`v3_work/unified_gt/nicp.py`, imported unchanged: Amberg with closest point on the surface, border and normal
   rejection, same alpha schedule), with 80% of the corresponding points as constraints (beta 1) and 20% HELD OUT (fixed
   seed) to measure the correspondence;
4. vertices without support (closest point on the border of the source, or more than 2 mm away after NICP) removed,
   then the largest connected component: the mesh stays in the connectivity of B (sub-patch). No final projection: the
   mesh is the output of NICP.
5. outward normals (check: area-weighted mean normal with z > 0, as in the stream).

**Fitting residual reported for each transfer (mm, face scale of the identity):** vertex -> source surface distance
(median, p95, max), fraction of vertices removed, error of the held-out corresponding points (median). Matrix source x
template of the median across identities of each statistic.

**Threshold, fixed here:** a transfer is EXCLUDED if p95 vertex -> surface > 1.0 mm, or median of the held-out points
> 2.0 mm, or removed fraction > 10%. Excluded = all rows that contain that mesh leave the main analysis; sensitivity
analysis with all transfers. Flagged (not excluded) if the median vertex -> surface > 0.3 mm. The threshold is not
changed after seeing the numbers of the methods; if after the pilot (which looks ONLY at the residuals) it turned out
to be inapplicable, the change is written here with a date, before any method.

## 4. GT

FR and SR from the ORIGINAL geometry in the unified space, so the registration residual does not enter the GT: the
benchmark matrices `datasets/CANONICAL_GT/eval/<set>_{fr,sr}.npz` (`v3_work/canonical_gt/train_fr_sr.py`; FR in mm, SR
Procrustes distance), read per subject. The GT of a pair (i in A, j in B) is g(i, j), whatever the templates; for the
same identity it is 0. Check: FR and SR of the 100 subjects recomputed by `train_fr_sr.factor` on the native points
(`cgt.native_points`) equal to the files (expected deviation ~1e-6, float32).

## 5. Methods

| method | FR reading | SR reading | applicable | notes |
|---|---|---|---|---|
| FORMA-Compact s1234, s2345 (epoch 072 EMA) | cal. d_F, c = 0.4053 / 0.4054 (`factorized_calibration.csv`) | d_P | yes | as in the paper |
| FORMA-Full (e330) | cal. d_F, c = 0.4258 | d_P | yes | IN DOMAIN on the three source generators |
| FORMA-Open (e230) | cal. d_F, c = 0.2686 | d_P | yes | |
| rigid ICP + Chamfer in mm (`blmm.pair_metrics`, mm mode) | yes | yes | yes | working coordinates (V_mm - centre) / L_d of the source |
| NICP on template in mm (`blmm.enroll`, benchmark template of the source) | yes | yes | yes | independent of the connectivity (samples 4,096 points) |
| NoW metrical (`pr_metrics.now_pair`) | yes | yes | yes, transferred landmarks | L7 of the original (prep of the protocols) brought onto the closest point of each mesh, as `pr_landmarks prep` for the other topologies |

Encoders: view as in the stream and as in `paper/figs/scripts/teaser_A.py` (`views.make_view` k_eig 128 fp32,
area_factor 1, mesh already in mm in the canonical frame, outward normals, NO FORMA_ZS_FLIP_FACES),
`StreamConsumer.materialize`, forward on CPU. Reproduction check BEFORE the transfers: [s, u] of the native original
meshes recomputed in this way against the published embeddings (`c3f_eval/form_*`, form and fvn steps) for the 4
models; maximum deviation reported.

Not applicable / out: per-pair NICP (cost for 1.2 M pairs; NICP on template covers the family), ArcFace-render,
spectral methods and 3D networks (not in the requested scope), methods with the exact landmarks of the generator (they
do not exist on the transferred meshes).

NoW metrical costs ~1 s per pair: if the pilot estimates more than 150 core-hours per source, it is computed on a
subset declared NOW: the first 30 identities (sorted) x all templates, plus all invariance pairs.

## 6. Pairs

Mesh = (identity, template), 900 per source. All unordered pairs (404,550 per source), both directions of the templates
included (for {A, B} there are both (i in A, j in B) and (j in A, i in B)):

- (i) **same-native**: different identities, both in the native template (4,950 rows: the "original-original" rows of
  the benchmark);
- (i') transferred same-template: different identities, same non-native template (8 x 4,950), check of the effect of
  the transfer alone;
- (ii) **cross-template**: different identities, different templates (36 pairs of templates x 9,900);
- (iii) **invariance**: same identity, different templates (36 x 100).

## 7. Metrics

Bootstrap per IDENTITY (1,000 replicates, point at position 0; rows weighted c_i c_j as in `fm_eval._rep`: ranks of the
repeated rows, Pearson), seeds of the benchmark views: HIFI3D 990708, FaceScape 796786, FaceVerse 271049. 95% percentile
CI.

1. Spearman with FR and with SR per method and set: same-native, transferred same, cross (all), cross with one native
   side, and for EACH pair of templates {A, B} (9 x 9 matrix, diagonal = same-template).
2. Paired delta cross - same-native (same replicates), for the cross set and for each pair of templates.
3. Invariance, per method and per ORDERED pair of templates (A query, B gallery; 72 per source) and in aggregate:
   - distance of the same person across templates against the distribution among different identities in the same
     block (genuine median, impostor median, ratio, percentile of the genuine among the impostors);
   - AUC (genuine < impostor) and rank-1 (query (i, A), gallery the 100 identities in B);
   - for the readings in mm (d_F, ICP, NICP template, NoW): genuine in mm next to the median of the FR GT among
     different identities (reference scale).
4. Matrix of the residuals (section 3) and sensitivity analysis with and without exclusions.

## 8. Pilot, then full scale

- Pilot A (residuals only, no method): HIFI3D, 10 identities x 9 templates, plus 3 identities for FaceScape and
  FaceVerse x 9 templates. It checks NICP, threshold, timings.
- Pilot B (complete chain): HIFI3D, 10 identities x 3 templates (native, gnm, ict): GT, embeddings (with the
  reproduction check), ICP, NICP template, NoW, metrics. It serves to check the code and the timings, not to look at the
  numbers.
- Full scale: 3 sources x 100 identities x 9 templates.

## 9. Estimated cost

Transfers 2,400 x ~30-60 s = 20-40 core-hours; embeddings 2,700 meshes x ~10 s (operators once, 4 models) = ~8
core-hours; ICP 1.21 M pairs x 0.15 s = ~50 core-hours; NICP template 2,700 enrolments = ~4 core-hours; NoW to be
measured (pilot). Total ~80-100 core-hours + NoW: 2-4 hours of wall time with 32-64 cores. No GPU (the encoders run on
CPU as in teaser_A). Disk: ~1 GB of meshes in `datasets/CROSS_TEMPLATE/`.

## 10. Licenses

EVALUATION only, no training, no mesh released (the transferred meshes stay local, outside git):

- open: GNM (Apache-2.0), ICT (MIT), FLAME 2023 Open (CC BY 4.0);
- non-commercial or research only, allowed for evaluation only as in the benchmark: BFM 2019, BFM 2009 (3DDFA),
  HIFI3D++, FaceScape (NJU agreement), FaceVerse v2, Multiface (CC BY-NC 4.0, only the mean template of the neutrals as
  the starting shape);
- FLAME 2020: NEVER for new constructions. The unified reference space (FLAME 2020 mean and region) is used as it is,
  already declared; the FLAME template is that of FLAME 2023 Open (same topology, hence the same map).

## 11. What the paper will write

- If it goes well (invariance: AUC close to 1 and high rank-1 for the encoders; small cross - same delta, CI including
  values close to 0, on several pairs of templates): "topology-independent" can be kept, supported by 9 templates
  (connectivities of different 3DMMs and a captured one) and 3 sources, with the matrix of the residuals and the
  sentence "post-hoc, descriptive".
- If it goes badly (clear drop outside the native template, or invariance that depends on the template): the text
  becomes "discretization-agnostic"; the cross-template table goes into the supplementary as a limitation, with the
  pairs of templates that hold and those that do not. Neither reading changes the models or their calibrations.
- In both cases it is declared: synthetic identities from generators, transfer with NICP guided by the correspondences
  of the unified space (residual reported), extent of the patch different per template (the support changes together
  with the connectivity: it is the real use case, but it does not isolate the connectivity alone).

## Amendments of 21 October 2026, 15:10 UTC (after the internal review, BEFORE any number of the methods)

Seen up to here: only the residuals of 22 transfers of pilot A (HIFI3D 2 identities, FaceScape 3, templates flame2023,
multiface, ict, bfm2019, gnm, hifi3d) and the timings. No embedding computed by the author of this entry. Correction (21/10, 15:57 UTC): it is NOT true that no distance had been computed: at 15:04 UTC job 1112143 of the internal review computed 10 ICP distances on the pilot meshes (then deleted) to check the asymmetry of ICP (E1); no number compared with the GT. The meshes
of the pilot have been deleted: they are redone with the amended code.

E1. **ICP in both directions.** The p2p of `blmm.pair_metrics` is one-directional (X brought onto Y, mean over X): for
each ordered pair (a, b) e(a, b) is computed; the main reading is the symmetric mean (e(a, b) + e(b, a)) / 2; as in the
benchmark (`blmm_pairs.py`, ordered pairs of topologies) the ORDERED rows are also reported (reading `icp_ordered`: each
unordered pair contributes two rows). Seed of the ordered pair: crc32("a|b").

E2. **Transfer, template and extent separated.**
  (a) Tenth template `<native>_nicp`: the source remapped onto its OWN native template with the same NICP (starting
      shape = the native template of section 2). The invariance native against `<native>_nicp` is the floor due to the
      transfer alone.
  (b) Additional deltas: cross - same_transfer; for each pair of templates pair(A, B) - 1/2 [pair(A, A) + pair(B, B)]
      (same replicates).
  (c) **COMMON-SUPPORT variant, MAIN ANALYSIS.** Common region = the points of the unified region that fall inside ALL
      9 templates (intersection of the `lm_idx`), triangles of the unified region with all three vertices inside,
      largest component. Each mesh (native, transferred, self-transferred) is cropped to the common region of the
      identity: surface of its unified points in mm with the triangles of the region; a vertex is kept if its closest
      point on that surface is not on the border and is less than 5 mm away; triangles with all three vertices kept,
      largest component. Coverage = cropped area / area of the common region of the identity. In this way all meshes
      of an identity have the same anatomical support and only the connectivity changes (plus the residual of the
      transfer). The variant with the whole patch of the template (sections 2-3) remains as a secondary analysis.

E3. **Templates seen in training** (EXACT connectivity used by the training; for Full the FaceScape and FaceVerse
generators are seen but on the working topology of the stream decimated to ~10,000 vertices, not on the `original` of
the view):

| template | Compact (C3F: BFM REMESH, ICT, GNM) | Open (GNM, ICT, FLAME 2023 Open) | Full (release: BFM 2019, ICT, GNM, FLAME 2023, HIFI3D, FaceVerse, FaceScape, FaMoS) |
|---|---|---|---|
| hifi3d (patch mask_face) | no | no | yes |
| facescape (original of the view) | no | no | no (generator yes, decimated) |
| faceverse (original of the view) | no | no | no (generator yes, decimated) |
| bfm (BFM 2009, crop p23470) | yes | no | no |
| bfm2019 (working topology of the stream) | no | no | yes |
| flame2023 | no | yes | yes (also FaMoS) |
| gnm | yes | yes | yes |
| ict | yes | yes | yes |
| multiface | no | no | no |
| `<native>_nicp` | as the native | as the native | as the native |

Additional aggregate for each encoder: pairs of templates both NOT seen by the model (cross_unseen,
same_transfer_unseen and their delta; invariance on the unseen blocks). Multiface has the same tracked topology as
Ava-256 (Codec Avatars): it is not a domain independent of Ava; here only the mean template of the 13 Multiface subjects
is used as connectivity, no Ava-256 data is read.

E4. **Amended exclusion threshold (looking ONLY at the residuals of the pilot).** For each transferred vertex: "without
support" = closest point on the BORDER of the source surface (the patch of the template goes beyond the head: extent,
not quality of the fit); "supported" = the others; "misfit" = supported at more than 2 mm. The vertices without support
or in misfit are removed from the mesh as before. Excluded if: p95 of the distance over ALL supported vertices (misfits
included, no censoring) > 1.0 mm, or share of misfits among the supported > 1%, or median of the held-out points > 2.0
mm. The share without support does NOT exclude (it is reported). Common-support variant: the same statistics on the
vertices of the cropped mesh only, plus exclusion if the coverage of the common region < 0.95. Excluded share reported
per source x template cell and per variant.

E5. **Projection tolerance (deviation).** The unified points are considered inside the patch of a template if the
closest point is not on the border and is less than 0.5 mm away (not 1e-3 mm as written in section 2): the working
topologies of the stream (bfm2019, gnm) are decimated and the points of the whole model are up to 0.09 mm away from
them (measured in `templates`). The dead constant of `ct_common.py` is removed.

E6. **Numerical decision rule (post hoc, fixed now; no correction for multiplicity).** Main analysis: common-support
variant, pairs of templates NOT seen by the model, FR GT, cal. d_F reading. For each encoder:
  - "holds cross-template" if, in ALL 3 sources, the paired delta cross_unseen - same_transfer_unseen of the Spearman
    with FR has the lower bound of the 95% CI >= -0.05;
  - invariance: mean AUC over the unseen blocks with CI, reported together with the genuine/impostor ratio and the
    genuine in mm, with the symmetric ICP as reference; criterion: lower bound of the CI of the AUC >= 0.95 in all 3
    sources.
The paper writes "topology-independent" only for the models that satisfy both criteria; otherwise
"discretization-agnostic" and the table goes into the limitations (section 11). The other numbers stay descriptive.

E7. **Cache.** Embeddings and rows of the baselines indexed by the sha1 of the bytes of each mesh (what has changed is
recomputed); the transfers carry the code version in the json and are redone if it differs.

E8. **Cost and computation.** Measured in the pilot: 10-20 min per transfer on a template of ~9,000 vertices with 16
processes per node. Two interventions: (i) the NICP system is solved with `SuperLU.solve` on a dense right-hand side
instead of `spsolve` on the factors (same system, same solution up to rounding: check `check-solver` on flame2023 and
ict, deviation reported in `solver_check_*.json`); (ii) single-threaded open3d queries. Computation with job arrays (a
part of the identities per element, restartable). Partition: `<partition>` with `--gres=NONE` (no GPU, as in
`experiments/massive_eval/me.sbatch`), because the `cpu` partition is a single 32-core node already busy; estimate and real
timings in `JOBS.md`.

E9. **Declarations (also for the paper).** The test is "same surface resampled, cropped and smoothed by NICP on another
connectivity": it validates the independence from the connectivity on identical geometry, NOT on data registered
independently (different scans of the same person). The 7 landmarks of NoW metrical are ORACLE: those of the original
projected onto each mesh, an advantage for NoW with respect to the encoders, which receive no landmarks.

## Amendment E4b of 21 October 2026, 15:31 UTC (BEFORE any number of the methods)

Note (correction of 21/10, 15:57 UTC): the heading said by mistake 15:55 UTC, a time written by hand and not taken from `date`. Real times: PLAN.md modified at 15:31 UTC, arrays of the transfers submitted at 15:33:14 UTC, commit <commit> at 15:33:30 UTC.

Seen: only the residuals of the mini-pilot with the amended code (HIFI3D, 2 identities x 10 templates, job 1112153). The
coverage of E2c/E4 (cropped area / area of the common region) measured mostly the border strip lost by the per-vertex
crop, as wide as one triangle of the template: 0.961 also for the NATIVE mesh, 0.90-0.93 for FLAME (1,787 vertices),
and almost all transfers came out excluded without any defect of the fit. New definition: coverage = share of the
INTERIOR points of the common region (neither on the border nor in a triangle with a border vertex) closer than 1 mm to
the cropped mesh, i.e. holes and missing parts; threshold >= 0.99. The rest of E4 does not change. It remains declared
that the support of the cropped meshes differs across templates by that border strip (at most one triangle).

## Amendment E4c of 21 October 2026, 15:56 UTC (after the second round of the internal review, BEFORE any embedding or eval)

E4c-1. **The coverage of E4b no longer excludes: it is only reported.** It measured border and resolution artefacts of
the coarse templates (on HIFI3D it excluded 24 multiface out of 73 and 23 flame2023 out of 100 for coverage alone,
including transfers without any vertex removed). "Hole" is defined directly: share of the vertices of the transferred
mesh that lie INSIDE the common region (same test as the crop) and that were removed (without support, misfit or
outside the largest component): it is `common.removed_fraction` of the json, already saved. Threshold calibrated on the
self-transfer: tau = max(0.005, 2 x p99 of `common.removed_fraction` on the `<native>_nicp` of the 3 sources) (the
native ones have 0 by construction). Excluded in the common variant if: p95 on the supported > 1.0 mm, misfit > 1%,
held-out points > 2.0 mm, or hole > tau. The exclusions are RECOMPUTED from the json files already saved in
`ct_transfer.py summary` (no NICP redone, `CODE_VERSION` unchanged); `residuals.md` reports per cell the excluded share
with E4b and with E4c. The whole-patch variant stays with E4.

E4c-2. **Geometric methods on the same rows and blocks as the encoders.** For ICP (mean of the two directions) and NICP
on template the same sets `cross_unseen:<modello>` / `same_transfer_unseen:<modello>`, their deltas and the invariance
aggregates on the "unseen" blocks of each encoder are computed, so that the comparison is on the same rows.

E4c-3. **E6 becomes RELATIVE as well.** On the same unseen blocks and with the same replicates: difference of invariance
AUC encoder (cal. d_F) - ICP, and encoder on the unseen blocks - encoder on the native floor against `<native>_nicp`;
Spearman delta of the encoder next to that of ICP on the same rows and their difference. The criterion "holds" (E6)
requires IN ADDITION, in all 3 sources, that the lower bound of the CI of the AUC difference encoder - ICP be >= -0.02.
The E6 table has the ICP column.

E4c-4. **Galleries.** The rank-1 of each block uses as gallery the identities present (not excluded) in both templates:
the size changes across blocks and is reported (per block `n_ids`, for the aggregates minimum and maximum).

## Note of 21 October 2026, 18:30 UTC (before the eval; no change of procedure)

Face orientation for Compact on FaceVerse: as written in section 5, all meshes of all sources enter with OUTWARD normals
for all encoders. In the paper Compact on FaceVerse ran with inverted faces (`_flip_embed`): the numbers of Compact on
the FaceVerse source are therefore not those of the paper (the reproduction check with the flip,
`embed_control_faceverse.json`, gives back the published embeddings with relative deviation <= 0.08%). On HIFI3D and
FaceScape the paper already used outward normals.

## Note of 21 October 2026, 20:35 UTC (AFTER seeing the HIFI3D numbers of the end-to-end test, job 1112679)

Only change after the numbers, only in the intervals: the invariance rank-1 is resampled with a FIXED gallery (all
identities of the block, as already written in E4c-4) and replicates that weight only the queries. With the resampled
gallery the replicates had smaller galleries and the rank-1 was biased upwards (point outside the CI: Full 0.963
[0.962, 0.979], NICP on template 0.405 [0.416, 0.497]). The point estimates do not change; AUC, Spearman and deltas
unchanged.

## Notes of 21 October 2026, 21:18 UTC (AFTER the results, internal review: objections)

- **Addition to E9, ORACLE common crop.** The common region and the crop of each mesh come from the points of the unified
  GT, i.e. from the registration of the GT: it is an advantage of the same kind as the oracle landmarks of NoW and it
  applies to all methods in the same way. A real user would not have this crop.
- **Post hoc secondary analyses (after the results), the official outcome remains the pre-set rule E6.** S1: unseen
  cross with both sides transferred (no native side) - same_transfer_unseen. S3: only the templates not seen by ANY of
  the 4 encoders (facescape, faceverse, multiface, `<native>_nicp` if the native one is not seen), rows identical for
  all methods, cross - transferred same; also the invariance on those blocks.
- **CI of the rank-1:** with the fixed gallery the CI resamples only the queries, so it is narrow.
- `ct_ckpt.py`: evaluation of any checkpoint on the same meshes, in the two variants (for the ablations of the pilots;
  hypothesis to be checked: the crop in training helps the robustness to the extent of the patch).

# G0 (a): GNM map -> canonical FR region, FLAME topology, Ava-256 map

POST HOC (side job FORMA-guided fit, G0). List of facts with a source; "read" = read in the code or in a json,
"run" = verified by running it (job indicated). Commit of the code read: <commit>.

## Space used by the canonical reading of the fits in the paper

- E8 space (default), not the open one: `FORMA_UGT_SPACE` is not set in `experiments/env.sh` nor in
  `experiments/mm_agreement/ma_fits.sbatch` (read); `ugt.py:30-34` -> `DATA_ROOT = datasets/UNIFIED_GT`. Run (job <job>,
  `experiments/guided_fit/probe.py`): `cgt.Canon().sp` loads `datasets/UNIFIED_GT/unified_space.npz`, mu (1478, 3),
  maps `vidx_/bary_` for flame, bfm, ict, gnm, facescape, hifi3d, faceverse, multiface.
- Canonical reading of a fit: `ma_fits.py:103-126` (`canonical`): `cn.sp.linear("gnm", ...)` (:105) -> points = M0 + beta @ Bm
  (:107) -> `Canon.to_F` (cgt.py:88) -> `Canon.rigid_robust` towards mu (cgt.py:113, :108 of ma_fits) -> FR = `Canon.distances`
  (cgt.py:173, :112 of ma_fits); composition with k_can (:117). Linear in beta up to the rigid alignment: `shapes.py:53-58`
  (`Space.linear`: M0 = barycentric map of the mean, B = same map on the bases).
- Mapped model mesh: WHOLE GNM head (`ma_fits.full_model`, :61-87; `gnm_model.load_gnm`, 17,821 vertices of the file +
  quad centres; check :80 that the first vertices coincide with the template of the map), identity bases at +1 sigma
  (`loaders.py:326-327`, `id_sigma` = 1): prior N(0, 1), sigma = 1 in the whitened parametrization.

## How the GNM map is built (vidx_gnm, bary_gnm)

File: `datasets/UNIFIED_GT/unified_space.npz`, keys `vidx_gnm` (1478, 3) vertex indices of the GNM head and `bary_gnm`
(1478, 3); written by `v3_work/unified_gt/unified.py:168-169,176`.
1. FLAME 2020 region (1,671 vertices): official `face` mask of `FLAME_masks.pkl` (`flame_region.py:48,83`) minus
   the interior of eyes and mouth by visibility from +z (`flame_region.py:86`), largest connected component.
2. GNM template: whole head `gnm_head.npz`, target = `skin_exterior` triangles (`domains.py:148-164`, :159, :162).
3. `correspond.correspond("gnm")` (`correspond.py:154-253`): FaceMesh landmarks on renders of FLAME and of the template,
   robust similarity, NICP of the FLAME region on the template guided by the landmarks (`run_nicp`, :138, call :167), map =
   closest point on the template of each deformed FLAME vertex (:184), barycentrics of the hit triangle (:187-188);
   covered = not on the boundary and within `COVER_MM` = 2.0 mm (:42, :186).
   Checks in `datasets/UNIFIED_GT/corr/gnm.json` (read): residual on the landmarks after NICP median 0.423 mm (:47);
   held-out landmarks after NICP median 0.605 mm (:61); covered 1,632/1,671 (:134-135); mean symmetric Chamfer
   0.181 mm (:154); median |log area ratio| 0.051 (:157); 0 flipped triangles (:159).
4. Unified region (1,478 points): FLAME vertices covered by ALL 8 domains (`unified.py:102`), largest connected
   component (:112-113); the GNM map is the `ridx` row of the one from step 3 (:168-169). GNM does not cover 39 vertices of the
   FLAME region, 29 only for GNM (`canonical_transforms.json:15`, :25): outside the 1,478.
5. Coverage of the region of the vB FIT (not of the map): on HIFI3D 1,373/1,478 canonical points have the three vertices of the
   map in the region of the GNM fit (7,700 vertices), 95.8% of the area; the rest is extrapolated from the prior
   (`experiments/runs/evidence/posthoc/mm_agreement/fits/controls.json:18-19`, commit <commit>, `ma_fits.py:122-125`).

## FLAME 2023 Open topology against FLAME 2020

- Run (job <job>): the faces of `flame2023_Open.pkl` (`f`) and of FLAME 2020 `generic_model.pkl` (`domains.flame()`,
  E8 space, `domains.py:73`) are (9976, 3) both and `np.array_equal` = True; 5023 vertices in both. This agrees with
  the check of the internal review (9976x3, array_equal True).
- Hence the map `vidx_flame` (identity on the vertices of the FLAME region, `correspond.py:260-273`) holds for FLAME 2023
  Open by index; `ma_fits.py:82` checks only the number of vertices, the check of the faces is this one.

## Map used for Ava-256 (no open data)

- Fit side: the same `vidx_gnm`/`bary_gnm` (the canonical reading depends on the model, not on the domain:
  `ma_fits.run_view` :194 calls `canonical` with `full_model("gnm")` also for `ava256`, view from spec `ma.py:252`).
- GT side: map of the same kind built on the Ava-256 topology (7,306 vertices) with the same procedure,
  `correspond.correspond` imported (`experiments/ava256/ava_corr.py:98`), restricted to the 1,478 points (`vidx_unified`,
  `bary_unified`, :105) in `datasets/AVA256/corr/ava256.npz`, read by `ava_gt.py:65,126`; independent check with
  the Multiface map (`ava_corr.py:68`).

> English translation of the original protocol file experiments/runs/evidence/external_famos_id/PROTOCOL.md; original SHA-256 701eebc1bbd32ed5079379a0a99ae5c70350813f6db081c8a2341133808f13c2. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# Protocol: external validation on FaMoS, identity recognition on raw scans

Written on 13 October 2026 and committed on its own BEFORE computing any distance or metric. Code: commit
`<commit>` (`experiments/external_famos_id/ei.py` sha256 `a163b09e11adc8edae44b2db0fd3a744177b76ce8bce8c7b6598406458a1a098`,
`ei.sbatch` sha256 `0f52a899f238bffe787da94ac87664b31ce06ddfc4181e1e395a0a074c0cb42f`). Up to this commit only
the selection (`selection.json`) and the pilot of the preparation on NON-evaluated scans have been computed
(`prep_pilot.json`, quality checks of the detector and of the crop). No distance has been computed.

## 1. Purpose

A possible circularity concerns the FR/SR GT, built from registrations. Here the task has only the label
"same person": recognising identity on real, raw scans. No geometric GT (FR, SR, unified) is used,
nor FLAME registrations, nor their landmarks.

## 2. Subjects

They are the 15 subjects of FaMoS TEST (`experiments/famos/split.json`: FaMoS_subject_<id>). It is the only part of FaMoS with
raw scans on disk, and none is excluded. Checks made on manifests and splits:

| use | FaMoS subjects | effect here |
|---|---|---|
| training of ours (C3F factorized s1234 and s2345: `c3f/spec.json`, `c3f/split.json`) | none: REMESH/BFM, ICT, GNM | - |
| calibration c of the cal. d_F (`fact_calib.py`) | none: synthetic held-out BFM, ICT, GNM | - |
| ULRSSM `faces_xyz` (training `ulr_data.py`, selection on validation `ulrssm/selection.json`) | none: generators BFM 2019, ICT, GNM | - |
| GW (configuration `gw/pilot_choice.json`) | none: pilot on non-evaluated subjects of HIFI3D, FaceScape and FaceVerse | - |
| ICP, NoW | no learned parameter | - |
| D3 (heads), template of the FaMoS NICP (`fm_compute famos-template`) | the 80 of FaMoS TRAIN | no TRAIN scan is in this test; methods not used here |
| choices of the E12 GT (maxabs, scale of S: "all FaMoS people") | TRAIN and TEST | GT only, which does not enter here |
| descriptive evaluations (matrix, `eval_famos_v3`, `famos_eval` e108) | TEST | numbers seen during development, but never used to choose a model (PLAN_MASSIVE 22.x, BOARD_DIARY: "the only ones never used in selection are FaMoS TEST and NoW") |
| L_d = 95.05 mm and CS_ref = 64.55 mm of the `famos` domain (`baselines_mm/params.json`) | TEST (medians over the 30 gallery meshes of test_view) | global unit constants, the same for all pairs; declared |

The 15 subjects have never entered training, selection or calibration of any model or method used here.

## 3. Scans

- **Pool**: the scans left on disk are those of `famos_test_view.py` (851): per sequence 2 or 3 frames
  (gallery, the farthest from and the closest to neutral). They were chosen at the time with `expr_mm`, an expression measure
  of the registration, not with identity distances. The other raw scans were deleted because of the disk quota
  (`experiments/runs/evidence/famos/NOTES.md`).
- **Sequences**: of the 28 sequences, 26 have scans for all 15 subjects (mouth_side is missing for 087 and
  head_rotation_up_down for 091). K = 10 sequences are taken, the same for all:
  `rng(20261013).choice(26, 10, without replacement)`. They are bareteeth, blow_cheeks, disgust, fear, happiness, kissing,
  mouth_down, rolling_lips, surprise and wrinkle_nose.
- **Frame**: for each (subject, sequence) one of those on disk, `rng([20261013, subject number,
  crc32(sequence)])`. Hence sometimes it is the most marked expression, sometimes the one close to neutral.
- **Total**: 15 x 10 = **150 scans** and 11,175 pairs, of which 675 of the same person and 10,500 of different people.
  Full list in `selection.json`.
- **Pilot of the preparation**: 2 other common sequences (cheeks_in, lips_back; `rng([20261013, 1])`), 30 scans,
  never evaluated. It serves only to check detector and crop; no distance is computed on them.

## 4. Preparation (identical for all methods)

1. The raw scan is read (obj, mm, acquisition frame: +y up, face towards +z; verified on the
   registrations of 7 sequences per subject, frontal within about 25 degrees).
2. Frontal render with `pr_noise.render_mesh`, unchanged (camera on the +z axis, 640 px, FILL 0.45). The 68
   iBUG landmarks are detected with insightface `1k3d68` / `det_10g` (`pr_noise_detect.py --dir`, buffalo_l, the weights of the matrix) and
   back-projected along the camera ray. **`front_only` rule**, for raw scans only, fixed on the pilot: if the first
   hit falls on a triangle seen from the back, the ray has entered through a hole (canthi, nostrils) and has hit the inside
   of the back of the head. It is treated as a missed ray and the closest pixel with a front-facing hit is used. The back-facing
   orientation is fixed per scan from the majority of hit pixels. In the pilot, before the rule, 089/cheeks_in
   had en_l at z = -136 mm and scale 0.35; after it, the residual of the 7 landmarks on the template is <= 6.3 mm and the scale lies
   between 0.87 and 1.08 (test_view with the landmarks of the registration: residual <= 8.6 mm, scale 0.80-1.11).
3. NoW patch with the 7 detected landmarks (iBUG 36, 39, 42, 45, 33, 48, 54): `famos_test_view.canonical_patch`
   imported (similarity onto the T7 template of NoW, crop `compute_mask`, cleaning, `bfs_orient`, decimation to 5215
   triangles). Then back to mm by dividing by the scale of the similarity, like `blmm.to_mm` for FaMoS. The crop is
   the fixed geometric rule of NoW, the same for all. The frame stays canonical (+y up, +z nose, u = 1, R = I).
4. Landmarks of the NoW protocols: detected again on the patch with the same chain as the `lmk_det` of the matrix
   (render, insightface, unchanged back-projection, without `front_only`).
5. **Failures**: if the detector finds no face, the fallback of `pr_noise_detect` is used (box of the hit pixels),
   counted. If the preparation of a scan raises an error, that scan is removed for ALL methods, and this is
   declared in `prep_eval.json` and in results.md. Nothing else is excluded: no filter on residuals or scores.

## 5. Methods and readings

Distances on all 11,175 pairs i < j, the same for all. Implementations of the matrix imported, never rewritten.

| column | method | implementation |
|---|---|---|
| `factorized_s1234\|form`, `factorized_s2345\|form` | ours, non-cal. d_F | epoch072 EMA; `ws3b_latent.encode` inside `eval_v3.py` (`FORMA_V3_FACTORIZED_OUT=full`, scale table `build_scale_table --view-dir --domain famos`: area in mm^2 of the patch; areanorm operators k_eig 128), then `fact_paired.distances` |
| `...\|form_cal` | ours, cal. d_F | c from `factorized_calibration.csv` (0.4053 and 0.4054) |
| `...\|shape` | ours, d_P | same |
| `icp\|mm`, `icp\|cs` | ICP + Chamfer in mm and cs | `blmm_pairs.run_items` -> `blmm.pair_metrics` (fast step, `rigid_icp_chamfer`); X = smaller index, seed `blmm.mesh_seed(name X, name Y)` (the FaMoS rule in blmm_pairs); L_d and CS_ref of the famos domain; CS_i = `blmm.mesh_scalars` of the patch |
| `now_metrical\|mm`, `now_original\|mm` | NoW metrical and original, landmarks of the detector | `pr_run.one_pair` (crop `pm.crop` radius 1.4 with the detected landmarks, `--now-opt` 0), mean of the two directions |
| `ulrssm\|pair_fr`, `ulrssm\|pair_sr` | ULRSSM `faces_xyz` per pair, mm and cs | `ulr_eval._prep`, `ulr_eval.on_gpu`, `ulr_common.pair_rms` (maps in both directions) |
| `gw\|fr`, `gw\|sr` | GW `euclid\|128\|cgw2` (the variant declared by the pilot), mm and cs | `gp_gw.run_prep`, `gp_gw.solve_pairs` |

GPU: L40S (`--gres=gpu:l40s:1`) for ours and ULRSSM. The rest runs on CPU, <partition> partition. Per-pair
NICP, REALY, Stirling, the perceptual metrics and the size baselines were not requested and are not computed.

**Reproduction checks** (tolerances fixed here, before running them), on the 15 gallery scans of FaMoS TEST
of the matrix:
- back-projection and render against the det condition of HIFI3D (first 8 meshes): 1e-9 mm, 0 pixels;
- ICP mm and cs, 12 rows scan peak x 15 gallery against `baselines_mm/famos`: 1e-6 mm;
- NoW, 12 pairs with the exact landmarks against `competitors_new/now_*/famos.npz`: 1e-4 mm;
- ULRSSM, 105 pairs against `faces_xyz/famos.npz`: 1e-2 mm (GPU noise);
- GW, 12 pairs against `gw/euclid_128_cgw2/famos.npz`: 1e-5 mm;
- latents of ours on the 15 gallery scans against those of the matrix (`datasets/FAMOS/eval/embeddings`): 5e-3 (L40S
  against the GPU class used then; TF32).

If a check falls outside tolerance, the numbers are reported anyway, next to the check and the discrepancy.

## 6. Metrics

- Non-finite distance (method failed on the pair) = +inf, i.e. the worst case for that method. The count is
  reported per column.
- **Retrieval**: each scan is the query, the gallery is the other 149. **rank-1** = 1 if the nearest one is of the
  same person; on ties at the minimum, the share of the same person among the tied ones counts. **AP** = mean of the
  precisions at the ranks of the 9 scans of the same person; ordering by distance, at equal distance by gallery
  index. rank-1 and mAP averaged over the queries are reported.
- **Verification**: pairs of the same person against pairs of different people, score = -distance. Weighted **AUC**
  (`famos_eval.weighted_auc`: ties count 1/2). **EER**: accept if d <= t; FAR and FRR are computed over all
  distinct thresholds (plus t = -inf), interpolating linearly between the two operating points where FAR - FRR changes sign.
- **95% CI** percentile with 1000 replicates per subject, `famos_eval.bootstrap_counts(15, 1000, 1234)` (the replicates of
  FaMoS TEST of the matrix); replicate 0 is the point. Retrieval: queries weighted with the counts of their subject,
  fixed gallery. Verification: weight c_s for same-person pairs, c_a c_b for different-person pairs; the
  pairs between copies of the same resampled subject do not exist.
- **Paired deltas**: each of our 6 readings against each of the 8 of the competitors, for the 4 metrics, on the
  same replicates. The direction is "positive = ours better": ours - competitor for rank-1, mAP and AUC; competitor -
  ours for EER. **Primary** (declared now): the non-calibrated d_F, the preregistered reading of the matrix, for the
  two seeds, against each competitor, for rank-1, mAP and EER. The other deltas (cal. d_F, d_P, AUC) are reported
  in full in `deltas.csv` and in results.md.

## 7. Reading

Descriptive reading: no confirmatory test, no success threshold, no p-value. Unfavourable results are
reported like the others and in the same table. After seeing the numbers, method, reading, set
of scans or metric are not changed. Bug fixes after this commit: reported in results.md with commit and reason.
Known limitations, already now: 15 people, hence wide CIs; a single acquisition system; expressions included (chosen at
random from the pool); `L_d` and `CS_ref` are constants estimated on these 15 subjects.

## 8. Outputs

`experiments/runs/evidence/external_famos_id/`: `PROTOCOL.md`, `selection.json`, `spec_*.json`, `prep_pilot.json`,
`prep_eval.json`, `controls/*.json`, `metrics.csv`, `deltas.csv`, `summary.json`, `results.md`. Distances, patches,
renders and latents in `datasets/FAMOS/external_id/` (outside git, MPI licence). No mesh or scan in git.

> English translation of the original protocol file experiments/point_variants/PREREG_point.md; original SHA-256 e09983df430a2a3cf99a535c272ec7f5f1811f55cd95389f818343353023d83d. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# Variants of FORMA without spectral operators: preregistration (27 October)

Written and committed BEFORE any screening run (smoke tests excluded: they produce no evaluation numbers).

## 0. Question and context

Pure PointNet (part A, `experiments/backbone_ablation/RESULTS_partA_20261027.md`) costs ~7 ms per mesh and 45 s for all pairs
of 10⁴ meshes, but loses ~0.19-0.20 of Spearman on FaceScape against the rerun DiffusionNet-Compact (FR 0.459 against
0.653; SR 0.556 against 0.757, mean of 3 seeds). On HIFI3D and FaceVerse the differences are ~0.
Question: does a variant **without Laplacian operators either at training or at test time**, with per-mesh
preprocessing in the order of ms, recover or exceed DiffusionNet-Compact on the DEVELOPMENT data?

## 1. Fixed recipe (the same for all arms)

The FORMA-Compact recipe of part A (`v3_work/trainer/ablations/c3f/train_body.sh`, arm `factorized*`): same data
(C3F split, spec with 4 blocks, block_seed of the seed), 21,096 steps (72 epochs × 293), loss, factorized head [s, u],
metric global input (L0 = 100 mm), scale-aug 0.8-1.25, dropout 0, EMA 0.999, lr of the recipe, evaluation checkpoint
`epoch072_ema.pth`. Hardware: 1 V100, 4 CPUs (as in part A).
All arms are `_pure`: triangles and pooling by the TRUE area of the input mesh, centre = area barycentre of the clean
surface, no eigenvectors or mass read (point_v3.py).

**Data.** The part A store (operators, 483 GiB on `/raid` of <host>) has been removed. The `_pure` arms read only
verts and faces: GEOMETRY-ONLY store (`build_store.py --geom-only`, on CephFS, copied to `/tmp` at the start of the
job), same meshes (69,997), same verts and faces as the frozen loader (checked: sec. 6). The only difference in the
data path is the centre of the global input (weights `mass` instead of `smooth`), which the `_pure` arms cancel by
re-centring on the surface (`test_backbone.py` [7], [12]). Arm P0 checks the path.

## 2. Arms

| arm | name (`FORMA_V3_ARM`) | backbone | what changes with respect to pointnet_pure | parameters |
|---|---|---|---|---|
| P0 control | `factorizedpnctrlpure` | `pointnet_pure` | nothing: only the geometry store | 723,385 |
| P1 sampling | `factorizedpnstratpure` | `pnstrat_pure` | 4,096 STRATIFIED points: triangles in Morton order of the barycentres, one point per stratum 1/N of the cumulative area | 723,385 |
| P2 Fourier | `factorizedpnfourierpure` | `pnfourier_pure` | input [x, sin, cos(2^j π x)], j = 0..5 (λ 200-6 mm), same 2,048 i.i.d. points | 735,193 |
| P3 BPS | `factorizedbpspure` | `bps_pure` | 1,024 fixed basis points (ball of radius R = 1.7 L0, uniform radius, seed 0); for each, the closest point on the SURFACE (exact point-triangle, float64); tokens [b, q − b, \|q − b\|] to the PointNet | 724,697 |
| P4 local | `factorizeddgcnnpure` | `dgcnn_pure` | DGCNN (3 EdgeConv, k 20), already in the code | 726,453 |

- R of P3: maximum over the TRAINING domains of the 99.9% quantile of the radius of the surface points in the
  re-centred input frame, rounded up to 0.1 (sec. 6: ICT 1.67 → **1.7**); no development data. Radius of the basis
  uniform in [0, R] instead of in volume: with R = 1.7 (ICT heads) in volume only ~1/8 of the points would fall inside
  the face (r < 0.85, BFM q99.9 = 0.89); this way ~1/2.
- **Note of 27 October, evening (internal review; before any result of the screening):** P1 changes
  TOGETHER the number of points (4,096 against 2,048) and the sampling scheme (stratified against i.i.d.). If P1 wins,
  the gain cannot be attributed to stratification alone; separating them would require one more arm (2,048
  stratified or 4,096 i.i.d.), not foreseen here.
- **P5 (depth map + normals and a small CNN): postponed.** It is developed only if P1-P4 stay below the constraint
  (sec. 4).
- Out: PointNet++-lite (P4 already has a local arm), combinations of arms (only after the screening, if needed).

## 3. Metrics (development only; Ava-256 NEVER used, no Ava evaluation in this activity)

Validated CPU pipeline of part A (`experiments/backbone_ablation/cpu/`): `cpu.sbatch dev` (c on the held-out data, 297,000
pairs, `fact_calib.py calib-ckpt`; embeddings of the 4 dev views), `dev_eval.py score` / `bb_compact.py matrix`,
stability with `bb_compact.py rs` (rs.py xdisc). Evaluation sampling: `--sampling native` for ALL point-based arms (P0
included; CPU generator with seed 0; P3 does not sample). The sensitivity to sampling measured in part A is ≤ 0.011.

- **6 primary cells:** Spearman FR (calibrated d_F) and SR (d_P), nocrop set, on HIFI3D, FaceScape dev, FaceVerse with
  expressions. The same readings as the table of part A (sec. 3).
- Secondary (descriptive): neutral FaceVerse FR/SR, FR with c = 1, ranking stability on HIFI3D and FaceScape (d_F,
  d_P), cost of the per-mesh preprocessing (ms, GPU and CPU) and s/step of the training.

## 4. References and selection rule (fixed now)

References (part A, same GPU type, NOT rerun): rerun DiffusionNet-Compact, mean of the 3 seeds,
**DN_c** = FR HIFI3D 0.711; FR FaceScape 0.653; FR FaceVerse 0.302; SR HIFI3D 0.616; SR FaceScape 0.757;
SR FaceVerse 0.288 (score S_DN = 0.5545). Pure PointNet: 0.708 / 0.459 / 0.304 / 0.615 / 0.556 / 0.289 (S = 0.4885).

**Score** S = mean of the 6 primary cells. **Constraint**: no primary cell below DN_c by more than 0.02.

**Screening (seed 1234, P0-P4 in parallel).**
1. Validity of the data path: P0 must lie within the range of the 3 seeds of pure PointNet ± 0.03 on FaceScape FR
   (0.394-0.526) and SR (0.498-0.610). If not: stop, the store is investigated before reading the other arms.
2. Among P1-P4, the arms that respect the constraint; among these the best by S. If none respects it: the best by S
   among all, flagged as "below constraint at screening".
3. Tie-break (|ΔS| < 0.005): ranking stability on FaceScape, mean of d_F and d_P.
4. The best goes to **3 seeds** (2345 and 3456 added). The second as well, if S₂ ≥ S₁ − 0.02.

**Confirmation (3 seeds, means).** Outcomes, in order:
- **exceeds**: constraint respected on the means and S > S_DN;
- **recovers**: constraint respected on the means;
- **does not recover**: otherwise. Then (decision of the lead author) P5 or combinations.
With 3 seeds the CI of the single cells is wide (part A: ±0.06-0.07 at 90%): the outcome is descriptive, not an
equivalence test. The paired per-seed contrasts against the DN rerun are also reported (`bb_delta.py`, as in part A).

## 5. What is NOT done

No tuning of hyperparameters on development data beyond this rule; no use of Ava-256, FaMoS TEST or NoW for choosing;
no arm added after seeing the screening numbers without declaring it as exploratory.

## 6. Values fixed before the runs and checks

Measured on 27 October, before any run (no development data used for choosing).

- **Geometry-only store** (`experiments/scratch/point_variants/geom_store_c3f`, job 1123758, 32 CPUs, 583 s): 69,997 meshes
  (65,521 from the tars), 64 shards, **26.7 GiB**. Check (job 1123786, 10 views + 10 meshes from the tars passed again
  through `ops_areanorm` and read by the loader): verts **identical** (max |Δ| 0), identical faces, normalized mass
  against that of the operators 8.0e-7 (relative).
- **Extent of the training data in the re-centred input frame** (`geom_stats.py extent`, 200 meshes per domain, 2,048
  points by area): 99.9% quantile BFM 0.89, GNM 1.03, ICT 1.67 (max 1.94) → **R = 1.7**.
- **Test** `v3_work/trainer/tests/test_point_variants.py` (CPU, job 1123811): OK.
  - The stratified sample gives each triangle the expected points ±1.58 (i.i.d. ±4.51).
  - The sampling noise of the embedding (random weights) is 7.2e-5 against 1.4e-4.
  - Point-triangle never above the minimum over 26,003 points of the triangle, also on degenerate triangles.
  - BPS equal to the exhaustive search in float64 (≤ 6.7e-8), also with the fallbacks.
  - Invariance: 1→4 subdivision (same surface), BPS features ≤ 9.1e-7; ratio of |Δz| for discretization over |Δz| for
    a different shape (random weights): pointnet_pure 1.30 / 1.38, pnstrat 0.49 / 0.47, pnfourier 0.92 / 0.96,
    bps 0.000 / 0.069 (subdivided / 71×71 grid).
  - No operator read (identical output with random mass and eigenvectors); gradient on all parameters.
  - Preprocessing on CPU (4 threads, 60k vertices): pointnet 6 ms, pnstrat 15, pnfourier 7, **bps 2,349 ms**. The cost
    on GPU and on real meshes is measured with the smoke test (`geom_stats.py cost`).
- `test_backbone.py`: [1]-[11] OK; [12] fails by tolerance on `dgcnn_pure` (1.19e-5 against 1e-5, rotation with shifted
  data path) on AMD EPYC 7302 nodes, **identical with the HEAD code** (job 1123791): pre-existing, not introduced here.
  `experiments/backbone_ablation/test_compact_launch.sh`: OK (lines of the existing arms unchanged).

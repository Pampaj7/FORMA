> English translation of the original protocol file experiments/runs/evidence/trainer_v3/factorized_protocol_amendment_5.md; original SHA-256 3ea5085b7e766ce7dd7a938cb063a88beba3301ccba951b9f76847babc33f38e. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# factorized_protocol.md, amendment 5 (10 October 2026, 12:30 UTC, BEFORE any computation of this amendment)

Protocol and amendments 1-4 unchanged except for what follows. Status: the numbers of amendment 4 are known
(`factorized_results.md` of commit <commit>: criterion "shape beyond size" "no" for ctrlfr, factorized, factorized2;
dual under evaluation); the internal review raised objections. None of the computations below (per-pair ICP
and NICP on the synthetic held-out data, k_ICP, k_NICP, calibrated compositions, exploratory section, c on the test)
was run before the commit of this file.

Reason (defect established by the internal review): the compositions of amendment 4, sec. 2 (c) use d_P = ICP cs
/ CS_ref NOT calibrated. On HIFI3D (rows of `fact_paired.py`) the median is 0.0378 against 0.0805 for the GT d_P: in the
composition shape weighs about 2.1 times less than in the GT. It is the same defect corrected for the model with c
(amendment 4, sec. 1); the non-oracle competitor of the criterion was therefore disadvantaged.

## 1. Calibration of the compositions: k_ICP (primary) and k_NICP

- **Data and pairs: the same as for c** (amendment 4, sec. 1): the 1500 synthetic held-out meshes (100 subjects per
  domain bfm, ict, gnm; labels down8k, noisy, original, remesh, up60k; raw geometry) staged by `fact_calib.py stage`
  (it is checked that the names coincide with those of `datasets/V3_OPS_CACHE/heldout_calib/
  scale_table.npz`); pairs = meshes of different subjects of the same domain and with different labels (297,000),
  d_P,GT = training GT-SR x dP_per_unit. Never the test domains.
- **ICP + Chamfer in cs mode on the held-out data**: the pipeline of `experiments/baselines_mm/blmm.pair_metrics` (mode `cs`,
  step `fast`, 4096 points with the seeds of the pair, centring + rigid point-to-point ICP, mean p2p). Coordinates as
  in `blmm.work_coords` in cs mode: X = (V_mm - centre of the vertices) / L_d x CS_ref,d / CS_i, V_mm in the E12 frame
  of the synthetic domain (`experiments/runs/evidence/e12/frames.json`, bfm/ict/gnm), CS_i = robust centroid size
  (`blmm.mesh_scalars`), L_d and CS_ref,d = median of maxabs and of cs over the 100 original meshes of the held-out
  subjects of the domain (the definition of `blmm_scalars.py`, applied to the held-out data). Pair: X = the mesh with
  the lower index in the order of the names, Y = the other, seed = index of the pair in the sorted list. d_P,ICP =
  distance x L_d / CS_ref,d, i.e. the distance between the two meshes at centroid size 1: the same quantity as
  ICP cs / CS_ref on the tests.
- **k_ICP = median(d_P,GT) / median(d_P,ICP)** over all pairs (primary); sensitivity k_ICP,LS =
  sum(g m) / sum(m^2); per-domain k descriptive. Failed pairs (NaN) excluded and counted.
- **Per-pair NICP in cs mode** (step `nicp`, mean p2tri, same coordinates): it costs about 4 s per pair, hence on a
  fixed subset of 6000 pairs (`sorted(rng(1234).choice(297000, 6000, replace=False))` on the indices of the sorted
  list). k_NICP with the same method (medians primary, LS sensitivity) on the subset; k_ICP on the same subset is also
  reported, for comparison.
- **Compositions** (d_F formula, S oracle from FR or estimated `est_cs` as in amendment 4):
  - "oracle size + cal. ICP cs": d_P = k_ICP x ICP cs / CS_ref (ceiling, oracle);
  - "estimated size + cal. ICP cs": d_P = k_ICP x ICP cs / CS_ref (fair non-oracle competitor, primary);
  - "estimated size + cal. NICP cs": d_P = k_NICP x per-pair NICP cs / CS_ref (second non-oracle composition,
    DESCRIPTIVE: it does not enter any rule).
  k_LS is reported and does not enter the compositions. The two non-calibrated compositions of amendment 4 remain in
  the deltas, renamed "(em. 4, uncalibrated)" (i.e. the non-calibrated compositions of that amendment), and do not enter any rule. On FaMoS TEST the compositions
  use the same k (FaMoS has no NICP on template; per-pair NICP cs is available).
- **"Shape beyond size" rule** (amendment 4, sec. 2): condition (c) becomes "lower bound of the CI of the raw delta
  against **estimated size + cal. ICP cs** > -0.03". The conditions on (a) and the per-seed verdicts stay as they
  were. If k_ICP is not available when `fact_paired.py` runs, the calibrated compositions are missing and the
  criterion is "pending" (pending; no fallback to the non-calibrated one).

## 2. Presentation of the SR table

In the table "HIFI3D FR and SR" the SR competitors are per-pair NICP cs and ICP + Chamfer cs (size invariant, like
SR): for GT SR the first columns are these two, then those already present (ICP mm, NICP tpl mm, size,
compositions). Presentation only: the deltas already exist in the CSV.

## 3. Exploratory analysis, NOT preregistered (motivated by the dependence of (a) on c)

After the numbers of amendment 4 the internal review observed that the partial (a) of the composed d_F grows
monotonically with c (about 0.17 at c = 0.2, 0.42 at 0.405, 0.565 at c = 1 for factorized s1234) and absorbs the
errors of the size S. This section is **exploratory, post hoc**: it is reported in a separate section after the
preregistered results, which stay first and unchanged, and it does not change any verdict.
- (i) **Partial (a) of d_P alone**: HIFI3D, GT FR, rows and replicates of `fact_paired.py`; (a) of the model d_P
  (factorized, factorized2 s1234 and s2345, C3M e123 and e205: `shape`; dual: `u`) and of the cs baselines (ICP +
  Chamfer cs, per-pair NICP cs), with the paired deltas against ICP + Chamfer in mm, per-pair NICP cs, ICP + Chamfer
  cs.
- (ii) **Sensitivity curve to c**: HIFI3D, d_F(c) = sqrt((S_i - S_j)^2 + S_i S_j (c d_P)^2) for factorized s1234,
  factorized s2345, C3M e205, c in {0.2, 0.3, 0.405, 0.5, 0.75, 1}; for each c: (a), Spearman with FR, delta of (a)
  against ICP mm and NICP cs, delta of Spearman against "estimated size + cal. ICP cs", and the condition of the
  criterion computed at that c (descriptive). Output `factorized_explore.csv` and a table.
- (iii) **Domain error of the calibration** (information, not a parameter): c_test = median(d_P,GT) /
  median(d_P,model) over the rows of the HIFI3D and FaceScape dev masks (d_P,GT = evaluation GT-SR x dP_per_unit of
  its json), for each model; the same for k_ICP and k_NICP (ICP cs / CS_ref, NICP cs / CS_ref). Comparison with the c
  and k of the held-out data. It is not used for any distance.

## 4. Label of the dual rule

If an outcome of the dual rule (amendment 4, sec. 5) is false, the printed outcome is "no" (calibrated factorized is
chosen) even if other rows are missing; "unresolved" (unresolved) only if no outcome is false and some are missing. The decision
does not change.

## Non-regression check

Raw d_F of factorized s1234 (21,096 steps) on HIFI3D FR: 0.6425 (graded, from `fact_summary.py`) and 0.6423 (common
mask of `fact_paired.py`); calibrated d_F (form_cal) of factorized s1234: 0.749 (as in <commit>).

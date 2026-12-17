# Protocol: EXTERNAL identity criterion (same person against different people), FaMoS TEST

POST HOC, DESCRIPTIVE. Written on 11 November 2026 at 01:10 UTC (request of 11/11) and committed on its own,
with `PROTOCOL.sha256`, BEFORE any computation of distances or AUCs of this analysis (including trials). The code
(`ie.py`, `ie.sbatch`) is written after this commit; deviations and missing items go into a dated appendix of the
analysis log, never changing these rules after the numbers.

## 0. Why, and what has already been seen

All the metrics of the paper are against the FR/SR references, built from registrations. Here the criterion is only
the label "same person": two captures of the same person must come out closer than two captures of different
people. No geometric GT enters the criterion; FR and SR appear only as "method" rows, for comparison.

Numbers already seen before this protocol (declared, not redone as a choice):
- on the 150 scans of the external set (secondary, below) the AUCs with bootstrap seed 1234 of ICP mm / cs, FORMA-Compact
  s1234, FORMA-Open, FORMA-Full, FORMA-DGCNN-Open, and of the composed readings of ICP and of the fits
  (`external_famos_id/results.md`, `massive_eval/famos_id/metrics.csv`, `dgcnn_open/famos_id/size_s1234_s2345.csv`,
  `posthoc/famos_composed/results.json`): here they are redone only as a reproduction check and then recomputed
  with the seed of this protocol; the d_P readings of the fits had not been computed;
- on the near-neutral scans (primary) only the block "near-neutral queries against the 15 gallery scans" of FORMA
  (`recognition.csv` of `eval_famos_v3`, AUC about 1.000); all the pairs among near-neutral scans have never been
  computed for any method;
- E12 (`e12/ident.csv`): FR 0.996 and SR 0.994 on the 418 captures of the FIRST frame of every TEST sequence. These are
  not the near-neutral ones (frame with minimum `expr_mm` among the scans on disk): the overlap is counted and reported.

## 1. Data

Two sets, both of FaMoS TEST (15 subjects, `experiments/famos/split.json`), both in the SAME session: the captures
of a person are different sequences of the same acquisition session. No available dataset has neutral captures
from different sessions of the same person: the criterion measures repeatability across sequences, not across sessions.

- **Primary P, near-neutral**: the rows `kind = scan`, `role = nearneutral` of `datasets/FAMOS/test_view/manifest.csv`
  (per sequence the frame with minimum `expr_mm` among the scans on disk, gallery and peak excluded; median expr_mm
  0.60 mm). Expected: 15 people, 418 captures (28 for 13 subjects, 27 for 2), 87,153 unordered pairs, 5,616 of the
  same person, 81,537 of different people. NoW patches in `test_view/npz` (5,215 triangles; the 7 landmarks of the crop
  come from the FLAME registration of the same frame: a declared dependency of the preparation, not of the criterion).
  **Saturation is expected** (AUCs close to 1 for many methods): they are almost neutral captures of the same session.
- **Secondary E, expressive**: the 150 scans of `external_famos_id` (15 x 10 sequences, one random frame,
  `selection.json`; patches with the landmarks of the DETECTOR, no registration in the preparation), 11,175 pairs, 675
  of the same person, 10,500 of different people.

If the observed counts differ from the expected ones, the observed ones are reported, with the difference, in the log.

## 2. Metric

- **AUC** = P(d_same < d_different) on the unordered pairs i < j (same rule as `ei.evaluate`, `ei.py:866-869`):
  `famos_eval.weighted_auc(-d, gen, w)` (`experiments/famos/famos_eval.py:117`), ties 1/2.
- **Non-finite distance** (method failed on the pair or on the mesh) = +inf, the worst case; count per column.
- **95% CI** percentile (2.5 and 97.5) on 1,000 bootstrap replicates per IDENTITY: counts
  `famos_eval.bootstrap_counts(15, 1000, 20261011)` (`famos_eval.py:129`: per replicate 15 draws with replacement,
  count c_s per subject), subjects indexed in alphabetical order; replicate 0 = point (all c_s = 1). Pair weights
  (rule of `ei.evaluate`, `ei.py:868`): a pair of the same person s weighted **c_s**; a pair of different people
  (a, b) weighted **c_a c_b**. An identity drawn k times thus counts its internal pairs k times (not
  k^2) and its pairs with another identity b k c_b times; there are NO pairs between two copies of the same identity;
  identities not drawn weigh 0. A replicate with fewer than 2 distinct identities has no pairs of different people:
  AUC not defined, excluded and counted (negligible probability).
- Reported per set: n people, n captures, n pairs of the same person and of different people.

## 3. Methods and readings

Every method in two readings: **form** (mm, with size) and **shape** (size-normalized). No parameter (k, c,
thresholds, regions, iterations) is chosen, calibrated or tuned on these data: the values already fixed are used.
Implementations imported without changes.

| row | form | shape | P (near-neutral) | E (150) |
|---|---|---|---|---|
| Rigid ICP + Chamfer | D_mm | D_cs | NEW: `blmm.pair_metrics` step `fast`, `rigid_icp_chamfer`, X = smaller index, seed `blmm.mesh_seed(name_i, name_j)`, view `famos` of blmm (L_d, CS_ref of the famos domain) | `external_id/eval/dist/icp.npz` |
| Rigid ICP + composition | `ma.comp_rows(S_i, S_j, D_cs, k, CS_ref)` = sqrt((S_i-S_j)^2 + S_i S_j (k D_cs/CS_ref)^2), k = 1.7076 (`icp_cs` of `factorized_calibration_bl.csv`), CS_ref = 64.551 mm, S = robust centroid size of the patch (`blmm.mesh_scalars`) | D_cs (the same as the row above) | S from `blmm.scalars_of("famos")` | S from `ei.scalars("eval")` (as `famos_composed/fc.py`) |
| GNM fit vB, FLAME 2023 fit vB | canonical composition `ma_fits.canonical(...)["comp"]`, k_canonica 1.5688 / 1.5126 (`posthoc/mm_agreement/fits/k.json`) | canonical d_P `ma_fits.canonical(...)["dp"]` (pre-shapes at size 1 on the 1,478 points) | NEW fits: `rv_ext._fit` unchanged (`bp_fit_e1.inputs`, `bp.fit_registered`, `bp.fit_loop` with `bp.LOOP`), region of the famos domain (`baselines_param/famos/<m>/fit.npz`), **free expression** as in retrieve_ext (alias view of `famos` outside `bp.NEUTRAL_VIEWS`) | `external_id/eval/fits/<m>.npz` (already computed, free expression) |
| FORMA-Compact (factorized s1234, epoch072 EMA) | d_F cal., c = 0.4053 (`factorized_calibration.csv`) | d_P | latents `datasets/FAMOS/eval/embeddings/latent_v3factorizede072full_test_view.npz` | `dist/factorized_s1234.npz` |
| FORMA-Open (massive open, e230) | d_F cal., c = 0.2686 (`massive_eval/calib/open.json`) | d_P | `latent_v3factorizedmassopene230full_test_view.npz` | `dist/massive_open.npz` |
| FORMA-DGCNN-Open (s1234, e230) | d_F cal., c = 0.3101 (`calib_e230.json` of the run) | d_P | `dgcnn_open/famos/v3factorizedreleaseopendgcnngeome230/latent_*_test_view.npz` | `dgcnn_open/famos_id/dgcnnopen_s1234.npz` |
| FORMA-Full (massive main, e330) **in-domain FaMoS** | d_F cal., c = 0.4258 (`massive_eval/calib/main.json`) | d_P | `latent_v3factorizedmassmaine330full_test_view.npz` | `dist/massive_main.npz` |
| FR / SR references | FR | SR | FLAME registrations of the SAME frames (seq, frame of the manifest) | FLAME registrations of the same frames (`spec_eval.json`, `frames`) |

Details:
- **FORMA**: d_F and d_P of `fact_paired.distances` (`v3_work/trainer/tools/fact_paired.py:85`) with the checkpoint of the
  model (unit of d_P from the args) and its c already calibrated on the synthetic held-out set. One seed per model,
  fixed now: s1234 (seed 1 of the paper) for Compact and DGCNN-Open. For P the latents [s, u] are those in cache;
  check (sec. 5) that they cover the 418 near-neutral scans and that the checkpoint of the latents is that of the calibration.
- **Fits**: readings of the paper since 28/10 (`experiments/mm_agreement/ma_tabmain.py:9-12`: "size + shape" = canonical composition
  with k_can; SR = canonical d_P; the same as `rv_ext.py:24-25` and `famos_composed/fc.py:12-14`). Mesh with a failed fit:
  all its pairs at +inf, counted.
- **References**: as E12 (`cgt.all_gts(..., real=True)`, `v3_work/canonical_gt/cgt.py:251`): registration
  (`famos_common.read_reg` x 1000, mm), `Space.map("flame")` on the 1,478 points, `Canon.to_F("famos")` (identity),
  robust rigid alignment per capture to mu; FR = `Canon.distances(a)` (= GT "F" of E12), SR = `Canon.distances(shape_S(a))`
  (= GT "S" of E12, proportional to the distance between pre-shapes). They are the comparison row, not the criterion.
- Constants already fixed and declared: the region of the fits on FaMoS was chosen by vote on the 15 gallery scans of
  FaMoS TEST (the same subjects); L_d = 95.05 mm and CS_ref = 64.55 mm are medians over the 30 gallery meshes of
  test_view (global constants). FORMA-Full has seen 74 subjects of FaMoS TRAIN (marked in-domain); FORMA-Open and
  DGCNN-Open have FLAME 2023 Open among the generators (FaMoS is registered on FLAME: near-domain, declared).
- No Ava-256 data. FaMoS data only on the authors' compute cluster, never sent to external services.

## 4. Out of scope

No confirmatory test, no success threshold, no p-value, no paired delta (not requested). No
other method (NoW, ULRSSM, GW, perceptual), no other seed. No method or reading is chosen on the numbers.

## 5. Reproduction checks (before the new numbers; tolerances fixed now)

If a check is out of tolerance, the numbers of the method are reported anyway, next to the check and the difference.
- **C1 (E, seed 1234)**: point AUC and CI redone with this code against the rows already written: ICP mm (0.895) and cs
  (`external_famos_id/metrics.csv`), FORMA-Compact d_F cal. (0.816) and d_P, Open and Full d_F cal. and d_P
  (`massive_eval/famos_id/metrics.csv`), DGCNN-Open s1234 d_F cal. and d_P (`size_s1234_s2345.csv`), composed ICP and
  composed fits (`famos_composed/results.json`). Tolerance 1e-12.
- **C2 (P, FORMA)**: block "scan nearneutral -> scan" (418 queries against the 15 gallery scans, uncalibrated d_F and
  d_P), point rank-1 and AUC and CI with `famos_eval.recognition` and `bootstrap_counts(15, 1000, 1234)`, against the
  `recognition.csv` of each model. Tolerance 1e-9. In addition: names of the 418 present, latents of dimension 257
  finite, checkpoint of the latents = checkpoint of c.
- **C3 (P, ICP)**: the first 12 near-neutral scans against the 15 gallery scans, mm and cs, against
  `baselines_mm/famos/<mode>/fast_0of1.npz`. Tolerance 1e-6 mm.
- **C4 (fits)**: the first 3 patches of E redone with the same function and the same view against the `vb_beta` of
  `external_id/eval/fits/<m>.npz`. Tolerance 1e-6 (BLAS may not be deterministic across nodes; if it is out, it is reported).
- **C5 (references)**: FR and SR on the first TEST frames (`cgt.famos_captures`) with this code, point AUC and CI
  (seed 1234) against `e12/ident.csv` (famos15_test_first, F and S). Tolerance 1e-12. In addition: registration x 1000
  against the vertices saved in `datasets/FAMOS/test/<subject>.npz` on the frames in common (if any), tolerance 1e-3 mm;
  registration files present for all the captures of P and E.

## 6. Outputs

`experiments/runs/evidence/posthoc/ident_external/`: `results.json` (everything, checks included), `table.md` (method x {form,
shape}, AUC [CI], n people, n pairs, for the two sets), `rows.tex` (English, `\ci{}{}{}`), an analysis log (times: commit
of the protocol, start of the computations, jobs). Label "post hoc, descriptive". In the result .md/.tex files only aggregates:
no subject ID, path, username or hash. New distances and fits in `datasets/FAMOS/ident_external/` (not included,
MPI license).

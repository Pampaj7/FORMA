> English translation of the original protocol file experiments/guided_fit/PREREG_G1.md; original SHA-256 ea4d50dcd03088c7a226757ac082f14eedd4aad048bafe730c3ea9fea9f05914. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# Preregistration of G2/G3 of the FORMA-guided fit (DRAFT, to be reviewed internally)

Status: draft written after the G1 pilot (HIFI3D, 40 identities), BEFORE any test data of the guided fit. G2 has not
been launched. The code and the numbers of the pilot are those of the cited commits. Every analysis is POST HOC with
respect to the benchmark of the paper. The parts marked **PROPOSAL** must be confirmed or corrected in review, before
the freeze (commit and hash of this file).

## 1. Hypotheses (plan A1, unchanged)

- **H1, mechanism.** With the relational term, r_shape = median d_SR(fit_i, fit_j) / SR(i, j) gets closer to 1 with
  respect to vB, without worsening the per-identity error.
- **H2, information.** The arm with the FORMA teacher beats the arm with the teacher equal to the composed distances of
  vB (C_self).
- **H3, reading.** The direct reading of the guided fits beats in ρ_FR (and in MdAE) the composed vB, the frontier
  B_prior/B_κ at equal per-identity error and, after the amendment of 31/10, the readings d̂ and d_mix.
- **H4, dose-response (FaceScape).** Δρ_FR(FaceScape) < Δρ_FR(HIFI3D).
- **H5, transfer (Ava-256).** With the frozen configuration, H1 and H3 replicate on Ava-256.

## 2. Frozen configuration

Code: `experiments/guided_fit/gf_g1.py`, `gf_opt.py`, `gf_common.py` (commit `<commit>`; sha256 in the `stamp` of the G1 json
files).

| Item | Value | Source |
|---|---|---|
| Model, pose | GNM Head, vB fit (`bp.LOOP['gnm']`), pose of the last vB solution fixed, β only (170) | `gf_vb.py` |
| Objective | mean_i E_i + λ_r · E_rel, Huber δ = 1 mm, robust rigid alignment recomputed every 50 steps without gradient | `gf_opt.py` |
| E_rel | on the 1,373 covered points only (W_in renormalized); evaluation on the 1,478 points | amendment 31/10 |
| Optimizer | Adam, constant lr 1e-2, **3,200 steps**, initialization from vB, full batch, seed 20261031 | amendment 31/10 |
| Primary teacher | b · calibrated d_F of FORMA-Open (c = 0.26857), **b = 1.22016** | `teacher_scale_pilot.json:2`, commit `<commit>` |
| Primary arm | `c_unbiased_win`, **λ_r = 1** | `G1_select.json:11` |
| Secondary (raw teacher) | `c_forma_fr_win`, λ_r = 3 | `G1_select.json:40` |
| C_self | `c_self_win`, λ_r = 3 | `G1_select.json:70` |
| C_oracle (pilot and synthetic only, never a method) | `c_oracle_win`, λ_r = 3 | `G1_select.json:100` |
| B_prior | λ_p × s, s ∈ {1; 0.5; 0.25; 0.1; 0.03; 0.01}, closed form | `gf_g1.B_PRIOR_S` |
| B_κ | β_vB × κ, κ ∈ {1.0; 1.1; …; 2.0} | `gf_g1.B_KAPPA` |
| Mandatory readings | `read_teacher` (d̂ = d_F read directly); `read_mix` (w* = 0.6, `G0_pilot.json:47`) | amendment 31/10 |
| C_anchor | anchors = the 40 fits of the pilot of the primary at λ_r = 1 (`WORK/g1/z_c_unbiased_win_pilot_lam1_s3200_const.npz`, sha256 of the file `dda57a65…`), teacher b·d_F batch × anchors, W_in; **PROPOSAL λ_anchor = 2** (see below) | `gf_g1.anchor_problem` |
| Ava-256 (G3) | anchors = the 56 calibration subjects (`template_subjects` of the spec); vb and encodings to be produced in G3 | annotated only |

**PROPOSAL λ_anchor = 2 λ_r\*.** In the joint fit every pair moves both ends. Per identity, the ratio between the
weight of the relational term and that of the data is 2λ_r with E_rel = mean over the 780 pairs. In the fit against
fixed anchors, with E_rel = mean over the n × 40 pairs, the same ratio is λ_anchor. This is an equivalence of strength
per identity, not a choice made on the test. Alternative for the review: λ_anchor = λ_r\*.

Selection (A7, run on the pilot): maximum direct ρ_FR with median err_id ≤ 1.05 × B0 on the 1,478 points; on a tie,
the smallest λ. The version on the covered points (ρ_FR_in with err_id_in ≤ 1.05 × B0_in) would choose λ_r = 3 for
the primary (`G1_select.json:24`). The rule on the 1,478 points is frozen, as in A7.

## 3. Pilot (numbers used for the choices; HIFI3D, 40 identities, 780 pairs)

- **B0 = vB:** ρ_FR 0.738; r_shape 0.555; err_id 2.902 mm (`G1_select.json:2-8`).
- **Primary, λ_r = 1:** ρ_FR 0.773; r_shape 0.709; err_id ×1.019 (`G1_select.json:11-15`).
  - ρ_SR 0.565; MdAE 0.887 mm; bias −0.520 mm; r_size 0.989; err_id_in 2.943 mm;
  - "where": pairs 0.593 against 0.584 for B0, deviation 0.620 against 0.600;
  - extrapolated share of the displacement 11.7% (flag above 8.4% on);
  - agreement with the teacher 0.867; coupling of the residuals 0.70 (`G1_grid_c_unbiased_win.json:173-201`).
- **Readings:** d_F 0.779 (`G1_read_teacher.json:4`), d_mix 0.812 (`G1_read_mix.json:4`).
  - **On the pilot the primary is BELOW both in ρ_FR**: the part of M1 against the readings is predicted to be
    unfavourable.
- **A7 stop:** it is not triggered; the best gain in r_shape under the constraint is 0.155 (`G1_select.json:129-131`).
- **Convergence** (3,200 against 6,400 steps; thresholds: |Δerr_id| < 0.5%, |Δρ_FR| < 0.002, plateau of the loss over
  400 steps < 1e-5):
  - B0: passes (`G1_conv_b0.json`);
  - λ_r = 1: passes (`G1_conv_c_unbiased_win_lam1.json:16`);
  - λ_r = 0.3 and 3: metrics within threshold, plateau 1.7e-5 and 1.3e-4, hence they do NOT pass on the plateau (`…lam0.3.json:11`, `…lam3.json:11`).
  - **PROPOSAL:** measure the plateau at the same phase of the realignment cycle (the jumps of the loss every 50 steps
    come from the recomputed rigid alignment).
- **Target / W_in offset:** median of FR_in/FR = 0.9955 on the vB fits and 0.9979 on the GT (`G1_winfo.json:5,10`).
  The teacher estimates FR on the 1,478 points, E_rel compares FR on W_in: median offset of about 0.5%.

## 4. Metrics and statistics (A6)

All with the functions of the chain, on the original variant:
- ρ_FR, MdAE, bias, ρ_SR;
- r_shape, r_size (medians and slopes through the origin);
- err_id on the 1,478 points (primary) and on the 1,373 covered ones (secondary);
- "where": 1,000 pairs with seed 20261031, or all of them if there are fewer; area-weighted Pearson correlation of the
  per-vertex maps ||a_i,v − a_j,v||; per identity, the maps of deviation from the batch mean. The medians are reported;
- extrapolated share of the displacement, with a flag above 8.4%;
- ρ(FR_fit, d̂) and coupling of the residuals;
- cost in CPU seconds with the declared threads.

Statistics:
- per-identity bootstrap, paired across arms on the same replicates, 1,000 replicates, seed 20261031, 95% percentile
  CI;
- pair weights c_a · c_b as in the benchmark;
- CIs conditional on the jointly fitted set (transductive), except C_anchor.

To be implemented before G2: the bootstrap (not written) and the FaceScape support in `gf_common` (view, GT, embedding
store). Neither involves choices.

## 5. Decision criteria (A8, updated with 31/10)

- **M1 (HIFI3D).** Δρ_FR(primary − composed vB) > 0 with CI > 0. Moreover the primary beats every setting of
  B_prior/B_κ with err_id ≤ its own (CI of the paired Δ > 0 against the best). **Moreover Δρ_FR against `read_teacher`
  and against `read_mix` > 0 with CI > 0.**
- **M2 (HIFI3D).** |1 − r_shape| decreases with respect to vB with CI < 0, and r_shape ≤ 1.10.
- **M3 (HIFI3D).** err_id non-inferior to B0: ratio of the medians with upper bound of the CI ≤ 1.05 (1,478 points; the
  version on the covered points is reported).
- **M4 (HIFI3D).** Δρ_FR(primary − C_self) > 0 with CI > 0.
- **M5 (Ava-256).** M1 (only against composed vB) and M3; MdAE(C) < MdAE(composed vB) with CI < 0.
- **M6 "where" (HIFI3D, PROPOSAL).** Δ(median of the correlation of the pair maps) > 0 with CI > 0, and Δ(correlation of
  the deviation maps) with lower bound of the CI > −0.01.
- **M7 C_anchor (HIFI3D, PROPOSAL).** C_anchor satisfies M2, M3 and Δρ_FR against composed vB > 0 with CI > 0.

Levels:
- **MAIN:** M2, M3, M6 and M7 on HIFI3D; M1 and M4; M5 on Ava.
- **SUPP:** M2 and M3 on HIFI3D, but at least one of the others fails, or G3 is not run.
- **FUTURE:** as in A8 (also: C_oracle works but the teacher does not).
- H4 is reported and does not decide.

## 6. Seeds

- Pilot: 20261030.
- Optimizer: 20261031.
- Bootstrap and "where": 20261031.
- Encodings: seed 1234 of zs_embed.

## 7. Log of the deviations from the plan

1. **Test baselines already known before the preregistration** (G0 (b), original variant, 100 identities): ρ_FR vB
   refined 0.682, composed 0.708, FORMA-Open 0.766 (`G0_repro.json:47-49`). They were computed at the request of the
   G0 gate, without choices.
2. **Steps from 800 to 3,200** (amendment of 31/10, decision of the authors). At λ_r = 3, 800 steps did not converge
   (`G1prep_conv_lam3_const.json`). The cosine schedule at 800 steps does not solve it
   (`G1prep_conv_lam3_cosine.json`).
3. **E_rel on W_in** (31/10, decision of the authors). Before, 51% of the displacement fell on the extrapolated points
   (4.2% of the area). With W_in the share dropped to 7-17% as λ_r varies.
4. **Unbiased teacher,** b = median(FR)/median(d_F) on the pilot (31/10, decision of the authors). b was frozen and
   committed (`<commit>`) before use. The raw teacher remains as a secondary arm.
5. **Readings d̂ and d_mix (w* = 0.6) as mandatory comparisons; C_anchor mandatory for MAIN; MAIN based also on M2/M3
   and on the "where" maps** (31/10, decision of the authors).
6. **C_FORMA-SR absent** (A5): not implemented.
7. **C_self and C_oracle** also use E_rel on W_in, to compare them with the primary with the same term. It is a choice to be confirmed.
8. **Provenance of the G0 json files:** `G0_repro.json` and `G0_pilot.json` were produced by the code of `<commit>`
   (commit of the json files: `<commit>`), not by `<commit>` as they declare (`ERRATA.md`).
9. **FORMA-Open encodings of the pilot on CPU,** those of the test from the GPU store: max |Δd_F| 0.042 mm
   (`G0_pilot.json:15`). `--dist_npz` does not influence the Z (deviation 0, commit `<commit>`).
10. **Pilot identities excluded from the test:** the pilot has 40 identities, none among the 100 evaluated ones, none
    among the 100 of the template, none among the 12 of the configuration. The internal review checked this
    (`audit_g0/out.json`, q4); the code rejects a batch that contains pilot identities (`gf_g1.load_set`).
11. **Plateau of the loss** not satisfied at the neighbouring λ values (0.3 and 3), only because of the realignment
    jumps (sec. 3).

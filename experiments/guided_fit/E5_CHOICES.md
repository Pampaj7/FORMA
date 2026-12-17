# Amendment E5 (31/10/2026): implementation choices where the specifications are not unique

Written and committed BEFORE running G1-bis. Code: `gf_opt.ShapeProblem`, `gf_opt.scale_invariance`, `gf_g1.py`
(`c_sr_win`, `c_self_sr_win`, `c_oracle_sr_win`, `read_hyb`, stages `freeze-kappa`, `e5check`, `anchor-diag`,
`select-e5`). The specification of E5 (points 1-5) fixes the method. Here there are only
the detailed choices.

1. **Rotation inside the loss.** The loss uses the weighted closed-form rotation (SVD, determinant correction,
   differentiable) of each pre-shape towards mu, the canonical mean, which is the reference of the judge. The weights are W·ψ_i,
   where ψ_i are the Tukey weights of `Canon.rigid_robust` computed at the vB β and frozen.
   - Reason: the SR of the judge is the distance between pre-shapes rotated with the ROBUST rigid alignment towards mu (`train_fr_sr`), not
     a per-pair Procrustes. Only with the ψ weights of the judge does d_SR coincide with the judge at vB (check < 1e-6 requested).
   - During the optimization the ψ weights stay those of vB: there is no longer any periodic recomputation. This is the deviation
     "closed-form Procrustes instead of the periodic realignment".
2. **Size and centre.** The centring and the unit size use the full W weights, as in the definition of the judge, WITH
   gradient through the normalization. The distance d_SR inside E_rel uses renormalized W_in (amendment 5). The
   check against the judge uses full W. The median ratio SR_in/SR of vB is reported (`e5check`).
3. **Scale of the term.** E_rel_SR = CS(mu)² × mean Huber_δs(d_SR − target), with δs = 0.01 in units of d_P (A4).
   CS(mu) is the centroid size of the canonical mean, a constant.
   - Reason: E_data is in mm², d_P is dimensionless (about 0.07). Without the factor the term would be about CS(mu)² ≈ 3·10³
     times weaker at equal λ_r. The grid λ_r ∈ {0.03…3} would not have the same meaning it has for the
     FR arms, and C_SR would stay almost equal to vB by construction.
   - With the factor, δs = 0.01 corresponds to about 0.56 mm on the mean.
   - To document it: a single run WITHOUT the factor at λ_r = 3 (`--unscaled`), reported and not used for selection.
4. **κ_T.** κ_T = median(true SR) / median(c·d_P) over the 780 pairs of the pilot. True SR = d_P of the judge on the 1,478
   points (full W); c = c_median of FORMA-Open (0.26857, `massive_eval/calib/open.json`). It is the rule proposed by the
   the authors, frozen in `teacher_kappa_pilot.json` and committed before use.
5. **HYB.** HYB = sqrt((S_i − S_j)² + S_i·S_j·(c·d_P)²). S = canonical centroid size of the vB fits (`ma_fits.canonical`,
   robust rigid alignment and full W, the same definition as the GT). d_P = the shape distance of FORMA-Open
   (`fact_paired.distances`, "shape") on the original meshes; c as in point 4. It is a reading, with no new estimates.
6. **C_self-SR.** The target is k_can · canonical d_P of the vB fits (full W), with k_can GNM = 1.5688 (`fits/k.json`, the
   same k as the composition of the paper). It is the widening of the shape without new information.
7. **Secondaries.** The primary of G1 (`c_unbiased_win`, λ_r = 1) and the raw teacher (`c_forma_fr_win`, λ_r = 3) are NOT
   recomputed: the json files of G1 are reused (`G1_grid_*.json`). The difference must be declared: there the FR term uses the
   periodic robust realignment (every 50 steps), here the closed-form Procrustes.
8. **Agreement with the teacher and residuals in the SR arms.** Computed on the shape distance: ρ(d_P of the fit, target) and
   corr(d_P fit − SR, target − SR), with canonical d_P on the 1,478 points. In the FR arms they stay on FR.
9. **Diagnostic C_anchor.**
   - The free identities are the first 10 of `pilot_ids.json`; the other 30 act as anchors, each frozen at its
     joint C_SR fit (40 identities) at the selected λ_r*.
   - λ_anchor = 2λ_r*, as proposed in PREREG_G1.md.
   - Target κ_T·c·d_P between free identities and anchors, W_in, 3,200 steps.
   - Comparison with the joint fit of the same 10: relative Δz with respect to the displacement from vB, and metrics on the 40 with the 10
     replaced.
10. **E5 stop.** It applies to the settings SELECTED with the rule of A7 (maximum ρ_FR on the 1,478 points with
    err_id ≤ 1.05·B0; on ties, smaller λ):
    - ρ_FR(C_SR) − ρ_FR(C_self-SR) ≥ 0.01;
    - ρ_FR(C_SR) ≥ ρ_FR(HYB) − 0.01;
    - C_SR has at least one admissible λ_r.
    - B0 is the one of G1 (`G1_conv_b0.json`).
11. **Checkpoint fingerprint.** It now includes: the canonical geometry (sha of M0, Bm in the GT-F frame, W, mu),
    the alignment (periodic, or Procrustes with the sha of the frozen ψ weights), the sha256 of `gf_opt.py`, the scale of the
    term and the target.
12. **Cost.** Three values are recorded: elapsed time, CPU time of the process (`time.process_time`, all threads) and the
    step from which the optimization restarted (`passo_iniziale_cache` > 0 means a reused checkpoint).

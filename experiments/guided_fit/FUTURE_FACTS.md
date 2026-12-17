# FORMA-guided fit: FUTURE outcome (30/10/2026), facts for the future-work sentence

All POST HOC, pilot only: HIFI3D, 40 synthetic identities, 780 pairs, no test data. No text for the paper: only facts with a source.

## Outcome
- E5 stop rule (decided by the authors before the run): C_SR must beat C_self-SR by at least +0.01 in ρ_FR, stay within 0.01 of HYB and have err_id ≤ 1.05 × B0.
- Outcome: C_SR (λ=1) 0.7466 against C_self-SR (λ=3) 0.7472, i.e. −0.0007. The stop triggers → FUTURE (`G1bis_select_e5.json`).
- The internal review confirms that the stop is legitimate: no implementation or procedural defect. The CS(mu)² factor is in E5_CHOICES.md (<commit>) before the jobs; κ_T is frozen before the grid.

## Facts
- vB fit (B0) on the pilot:
  - ρ_FR 0.738;
  - r_shape 0.555 (the shape distances of the fit are about half of the true ones);
  - r_size 0.987 (`G0_pilot.json`).
- The shape of FORMA-Open orders the shape distances worse than vB: ρ_SR 0.538 against 0.575 (`G0_pilot.json:35,21`).
- The relational term on the shape only:
  - with the shape of FORMA (C_SR) it does no better than widening the shape of vB (C_SR − C_self-SR ≤ 0.0006 in ρ_FR for λ ≤ 1, `G1bis_grid_*.json`);
  - HYB (vB size + FORMA shape) 0.756 is below composed vB 0.763.
- The gain of the first G1 (FR term, ρ_FR 0.773) came from the size and from the scale of the FR teacher:
  - FR teacher read directly: 0.779 (`G1_read_teacher.json:4`);
  - replacing its size with that of vB: 0.756 (HYB).
- The direct readings remain better than any guided fit: d̂ 0.779; d_mix (w=0.6) 0.812.
- SR oracle (target = true SR), on the grid λ ∈ {0.03, 0.1, 0.3, 1, 3} (depends on the resolution of the grid):

  | λ | ρ_FR | err_id |
  |---|---|---|
  | 1 | 0.758 | within the constraint |
  | 3 | 0.843 | 1.0546 × B0 (outside the constraint by 0.46%) |

  Source: `G1bis_grid_c_oracle_sr_win.json:182,233,243`.
- FR oracle (G1): 0.941.
- The mechanism works when the teacher is good; the limit is the quality of the teacher, above all on the shape.
- The non-transductive variant (C_anchor, 10 identities against 30 anchors) reproduces the joint fit: ρ_FR 0.7466 in both cases (`G1bis_anchor_diag.json`).

## Reservations of the internal review
- Power of the rule: even the SR oracle at λ=1 beats C_self-SR only by +0.011, so the 0.01 threshold was barely reachable even with a perfect teacher. It is a property of the rule, not an error.

## Commits
G0: <commit>, <commit>, <commit> (errata in ERRATA.md). Fixes: <commit>, <commit>, <commit>. G1: <commit>…<commit>. G1-bis: <commit>, <commit>, <commit>, <commit>.

> English translation of the original protocol file experiments/runs/evidence/diagnostics/PROTOCOL_D3_amendment_2.md; original SHA-256 0a6c6367d0855eb2238a77d1d35a1a9c30a3b33e9669f3b048b55c5c560c8500. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# Diagnostic D3, amendment 2 (POST HOC, AFTER the numbers): extended lambda grid, rescaled loss, joint head

Written on 11 October 2026, in the morning, at the request of the lead author, AFTER the
preregistered results of D3 (`results_d3.md`, commit <commit>; protocol <commit>, amendment 1 <commit>) and AFTER the
internal review (objections, `<local-path>`, outside
the repo). It is a POST HOC sensitivity analysis: **it does not change the preregistered verdict** (R_LOGO: NO in both
seeds), and each of its numbers is read as post hoc, next to the preregistered ones and never in their place. The
sha256 fingerprint of this file is in the message of the commit that introduces it and in
`PROTOCOL_D3_amendment_2.sha256`.

## 1. Why (findings of the internal review, with the numbers already seen)

1. **The lambda grid was too narrow.** The penalty lambda ||W||^2 / alpha0^2 (`d3_head.py`) acts on non-standardized
   x: with lambda >= 1e-2 W goes to zero, and of the 5 preregistered values {1e-4, ..., 1} only the edge 1e-4 leaves a
   correction. In the preregistered run all choices with r > 0 were on that edge (reported as "edge"). The internal
   review, with lambda = 1e-5, finds r = 32 or 64 chosen in all 8 primary settings, with a CV gain from +0.017 to
   +0.055. So "the CV often chooses r = 0", the flat curve of s2345 and the "contribution of FaMoS" of the
   preregistered run are partly artefacts of the grid.
2. **The loss uses a single scale for sources with different alpha0.** alpha0 (scale of d_P on the GT, per source)
   ranges from 0.355 (FaceScape) to 0.565 (FaceVerse) for s1234: with a single alpha the stress loss spends the
   correction W on compensating the scales between sources, which the Spearman within a domain ignores. The
   internal review, with the GT of each source divided by its alpha0, sees the LOGO delta rise in 8 cells out of 8
   (fixed configuration r = 32, lambda = 1e-5: s1234 FaceScape +0.050, HIFI3D +0.022, FaceVerse +0.027, FLAME +0.033;
   s2345 +0.031, +0.026, +0.008, +0.018). Full chain of the internal review (reduced CV: r in {8, 32, 64} x lambda
   in {1e-5, 1e-4, 1e-3}, 2 repetitions): mean over the 4 targets s1234 +0.033 [+0.016, +0.051], s2345 +0.022 [+0.001,
   +0.043]; s1234 per target FaceScape +0.049, HIFI3D +0.022, FaceVerse +0.027, FLAME +0.033; n_SR = 0 in both seeds.
3. **"A common linear correction does not exist" is false.** A joint head on all 8 sources, including the
   non-evaluated pools of the targets (FLAME: subjects 0-99 in training, 100-199 in test), improves all 4 targets
   together (internal review, s1234, rescaled loss, r = 32, lambda = 1e-5: FaceScape +0.133 [+0.101, +0.173],
   HIFI3D +0.122 [+0.079, +0.164], FaceVerse +0.091 [+0.036, +0.140], FLAME +0.076 [+0.051, +0.107]). A common
   correction exists when the generator is seen; it is the extrapolation to a never-seen generator that stays small.
4. **The averaging over labels was misread.** The gain comes from having the SAME discretization on the two sides of
   the row (internal review: FaceScape d_P remesh-remesh 0.800, up60k-up60k 0.802, against 0.747 on the crossed
   rows), not from the reduction of noise nor from the original.

## 2. What is recomputed (with the D3 pipeline, code `experiments/diagnostics/d3_e2.py`)

- **(i-e2) full LOGO chain with the two corrections**: the 9 settings of amendment 1 (4 primary targets x {all except
  T, without FaMoS}, FaMoS as target), head (i) with
  - grid **lambda in {1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1}**, r in {2, 4, 8, 16, 32, 64}, plus r = 0 (43
    configurations);
  - **loss rescaled per source**: in the stress loss the GT of each block is divided by the alpha0 of the block
    (least-squares scale of d_P on the GT, on the fit pairs of the block only: in CV on the fit subjects), as done by
    the internal review (`G / Problem([b]).alpha0`); the Spearman within a block does not change;
  - everything else as in amendment 1: per-subject CV 5 folds x 3 repetitions with the folds per source, choice
    (maximum, within 1e-3 smaller r and larger lambda), refit on all sources, c_h from the sources with the ORIGINAL
    GT.
- **(J) joint head, descriptive**: the same (i-e2) chain on the 8 sources together, FLAME limited to subjects 0-99 (the
  first 100 by id, `id710000`-`id710099`); evaluated on FaceScape, HIFI3D, neutral FaceVerse (the 100 evaluated
  subjects, never among the sources: the sources are the non-evaluated pools) and on FLAME on the rows between subjects
  100-199, with per-subject bootstrap on the 100 test subjects only (`diag.boot_counts(100, 0, seed=20261124)`);
  FaceVerse with expressions secondary. It is NOT LOGO: it measures whether a common correction exists when the
  generator is seen.
- **Alongside**: the curve over the number of sources with (i-e2) (same definition as in amendment 1, hyperparameters
  of "all except T" from the e2 chain); the contribution of FaMoS ((i-e2) - (i-e2) without FaMoS); the Spearman of d_P
  on the rows with the SAME label on both sides (original, remesh, down8k, noisy, up60k: one row per pair of test
  subjects) next to the crossed and averaged rows, for point 4.
- **Checks**: the preregistered heads (i) refitted with their configurations (`d3_heads.csv`) reproduce the
  preregistered deltas (point and CI); at the fixed configuration of the internal review (r = 32, lambda = 1e-5,
  rescaled loss) the point LOGO and joint deltas are compared with theirs (`exp2.json`); if they do not coincide, the
  reason is given. (ii) and CORAL have neither lambda nor loss: they are not recomputed.
- Same rows, GT, seeds and bootstrap as in amendment 1; FaMoS TEST and Ava-256 excluded.

## 3. Readings (post hoc, descriptive)

- The preregistered verdict remains **R_LOGO: NO**. The same rule (n_SR >= 3 targets with delta SR >= +0.05 and CI >
  0, FR >= -0.03 on all 4) is applied to the (i-e2) chain only as a description, labelled post hoc.
- Reported: delta per target with CI, mean over the 4 targets with CI, delta (i-e2) - preregistered (i), joint head per
  target with CI, curve, contribution of FaMoS, d_P with the same label on both sides.
- Reading expected by the internal review, to be confirmed or refuted by the numbers: the LOGO extrapolation is
  small (+0.02/+0.03, below the threshold); a common correction exists if the generator is seen.

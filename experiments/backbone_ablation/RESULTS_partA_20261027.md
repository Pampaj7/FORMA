# Part A: results (27 October)

Plan: `PLAN_v2.md` (confirmatory part A, δ = 0.05 fixed on 24 October). Launch and scope: `design notes (not included)`
sec. 10 (authors: 2 arms × 3 seeds). Arms: `factorizedpointnetpure` (PointNet 328, no operator) vs
`factorizeddnrerun` (DiffusionNet, FORMA-Compact recipe relaunched), seeds 1234, 2345, 3456, checkpoint `epoch072_ema.pth`,
trainings <job>-<job> all COMPLETED. Ava-256 never used.

## 1. Pipeline (CPU only) and verification

The evaluations of the plan (eval_body.sh + calib_ckpt.sbatch on GPU, ct_ckpt, bb_compact.py) with only the embedding
moved to CPU. Code in `experiments/backbone_ablation/cpu/`:
- `cpu_embed.py`: copy of `peek/bb_cpu/cpu_embed.py` with the reference of Compact s1234. Same selection and same
  order as the GPU embeddings (asserted), same operators (`data_dir` of `eval_key.txt`), same scale tables; views
  HIFI3D, FaceScape dev, FaceVerse with expressions and neutral (flipped operators of Compact).
- `cpu_calib.py` + `fact_calib.py calib-ckpt`: steps 1 and 2 of `calib_ckpt.sbatch` (held-out, 297,000 pairs) on CPU.
- `ct_cpu.py`: `ct_ckpt.py` (setup, readings) and `ct_eval` unchanged, instrumented like `peek/bb_ct` for the
  replicates; `--seen bfm,ict,gnm`, variant `full`.
- `bb_compact.py`: only `SEEDS` with 3456. Then `bb_compact.py matrix` (fm_eval), `bb_compact.py rs` (rs.py xdisc),
  `bb_delta.py matrix --conserve`, `cpu/partA_stats.py` (per-seed table and descriptive contrasts).
- Point arms: CUDA sampling reconstructed (`cuda_sampling.py`, as bb_cpu and bb_ct) in embedding, c and ct.

**Verification on FORMA-Compact s1234 of the paper (checkpoint `factorized`), before the 6 runs:**

| check | job | outcome |
|---|---|---|
| `dev_eval.py score` on the GPU embeddings of the paper, c of the paper | <job> | 24 cells (4 domains × FR/SR × 3 readings) equal to `full_matrix/spearman.csv`: difference 0, same rows (e.g. HIFI3D FR d_F cal. 0.748544) |
| CPU vs GPU embeddings (A100, TF32) | <job> | identical selection; max \|ΔZ\| 0.0011-0.0012 per view |
| score of the CPU embeddings, c of the paper | <job> | max \|Δρ\| 1.9e-4 over the 24 cells |
| c on CPU | <job> | 0.405273 vs 0.405267 of the paper (`factorized_calibration.csv`), 297,000 pairs |
| cross-template HIFI3D, whole patch | <job> | AUC 0.7916578 vs 0.7916578, rank-1 0.174386 identical |
| new matrix (bb_compact) vs that of the paper | <job> | 520 cells of the paper's methods (nocrop, common step) identical |
| native sampling instead of the reconstructed one, pure PointNet s1234 | <job>-30 | max \|Δρ\| 0.011 over the 24 cells (FaceScape FR +0.011) |

The path of the point arms has no GPU number to reproduce: the only check is the sensitivity to sampling.

## 2. Jobs

| run | calib + embed | cross-template (3 sources) | c (median) |
|---|---|---|---|
| pointnetpure s1234 | <job> | <job> | 0.4651 |
| pointnetpure s2345 | <job> | <job> | 0.4659 |
| pointnetpure s3456 | <job> | <job> | 0.4722 |
| dnrerun s1234 | <job> | <job> | 0.4444 |
| dnrerun s2345 | <job> | <job> | 0.4533 |
| dnrerun s3456 | <job> | <job> | 0.4598 |

Matrix <job> (51 min), stability <job>, inference <job>. All COMPLETED. Outputs in
`experiments/runs/evidence/backbone_ablation/compact/` (`calib/`, `matrix/`, `rank_stability/`, `ct/`, `partA/`, `verify/`);
new embeddings next to those of Compact (`c3f_eval/form_*`, `faceverse_neutral/embed`, tag `scale_v3<braccio>[s<seme>]fulle072_embed`).

## 3. Values per seed (s1234 / s2345 / s3456) and mean

Dev: Spearman, nocrop set, declared readings (FR with calibrated d_F, SR with d_P). Stability: stability of the ranking
across discretizations (rs.py xdisc, fixed reference, per-identity median of the Spearman). Cross-template: whole
patch, query ALL, d_F cal. 95% CI per run in `partA/per_seed.csv`.

| metric | pure PointNet | mean | DiffusionNet rerun | mean |
|---|---|---|---|---|
| FR HIFI3D (d_F cal.) | 0.731 / 0.702 / 0.692 | 0.708 | 0.723 / 0.706 / 0.704 | 0.711 |
| FR FaceScape | 0.424 / 0.457 / 0.496 | 0.459 | 0.681 / 0.619 / 0.659 | 0.653 |
| FR FaceVerse expr. | 0.298 / 0.307 / 0.306 | 0.304 | 0.320 / 0.297 / 0.289 | 0.302 |
| FR FaceVerse neutral | 0.354 / 0.389 / 0.388 | 0.377 | 0.368 / 0.343 / 0.339 | 0.350 |
| SR HIFI3D (d_P) | 0.640 / 0.593 / 0.612 | 0.615 | 0.620 / 0.637 / 0.590 | 0.616 |
| SR FaceScape | 0.528 / 0.580 / 0.561 | 0.556 | 0.776 / 0.719 / 0.776 | 0.757 |
| SR FaceVerse expr. | 0.291 / 0.297 / 0.278 | 0.289 | 0.304 / 0.277 / 0.283 | 0.288 |
| SR FaceVerse neutral | 0.361 / 0.392 / 0.388 | 0.380 | 0.361 / 0.332 / 0.346 | 0.346 |
| Stability HIFI3D, d_F | 0.985 / 0.986 / 0.982 | 0.984 | 0.986 / 0.981 / 0.983 | 0.983 |
| Stability HIFI3D, d_P | 0.982 / 0.978 / 0.976 | 0.979 | 0.987 / 0.989 / 0.986 | 0.987 |
| Stability FaceScape, d_F | 0.785 / 0.823 / 0.859 | 0.822 | 0.971 / 0.897 / 0.928 | 0.932 |
| Stability FaceScape, d_P | 0.884 / 0.907 / 0.892 | 0.894 | 0.974 / 0.944 / 0.967 | 0.962 |
| CT HIFI3D AUC | 0.802 / 0.802 / 0.800 | 0.801 | 0.819 / 0.780 / 0.779 | 0.793 |
| CT HIFI3D rank-1 | 0.193 / 0.192 / 0.210 | 0.198 | 0.206 / 0.160 / 0.166 | 0.177 |
| CT FaceScape AUC | 0.719 / 0.725 / 0.725 | 0.723 | 0.730 / 0.698 / 0.706 | 0.711 |
| CT FaceScape rank-1 | 0.189 / 0.200 / 0.223 | 0.204 | 0.187 / 0.163 / 0.168 | 0.173 |
| CT FaceVerse AUC | 0.929 / 0.926 / 0.899 | 0.918 | 0.927 / 0.874 / 0.898 | 0.900 |
| CT FaceVerse rank-1 | 0.632 / 0.631 / 0.581 | 0.615 | 0.625 / 0.528 / 0.542 | 0.565 |

## 4. Contrast pure PointNet − DiffusionNet rerun (PLAN_v2 sec. 5)

Δ̂ = mean of the per-seed paired δ_s; SE² = s_p²/n + c²; 90% t CI with df = 2 (n = 3, one arm). Outcomes: equivalent =
90% CI within [−0.05, +0.05]; superior / inferior = 90% CI entirely above +0.05 / below −0.05; otherwise inconclusive.

**Matrix (`bb_delta.py matrix --conserve`, `partA/bb_delta_matrix.csv`).** s_p = 0.0337 pooled over the 12 cells.

| cell | role | δ per seed | Δ̂ | 90% CI | outcome |
|---|---|---|---|---|---|
| HIFI3D FR | **primary** | +0.008 / −0.004 / −0.013 | −0.003 | [−0.065, +0.059] | inconclusive |
| HIFI3D SR | **primary** | +0.019 / −0.044 / +0.022 | −0.001 | [−0.063, +0.062] | inconclusive |
| FaceScape FR | **primary** | −0.258 / −0.163 / −0.163 | −0.194 | [−0.263, −0.126] | **inferior** (beyond the margin) |
| FaceScape SR | **primary** | −0.249 / −0.139 / −0.215 | −0.201 | [−0.269, −0.133] | **inferior** (beyond the margin) |
| FaceVerse FR | **primary** | −0.022 / +0.011 / +0.017 | +0.002 | [−0.064, +0.067] | inconclusive |
| FaceVerse SR | **primary** | −0.013 / +0.020 / −0.005 | +0.001 | [−0.068, +0.069] | inconclusive |
| FaceVerse neutral FR | secondary | −0.014 / +0.046 / +0.049 | +0.027 | [−0.036, +0.090] | inconclusive |
| FaceVerse neutral SR | secondary | −0.000 / +0.060 / +0.042 | +0.034 | [−0.033, +0.100] | inconclusive |
| HIFI3D FR, c = 1 | secondary | +0.024 / −0.007 / +0.001 | +0.006 | [−0.059, +0.071] | inconclusive |
| FaceScape FR, c = 1 | secondary | −0.214 / −0.134 / −0.197 | −0.182 | [−0.253, −0.111] | inferior (beyond the margin) |
| FaceVerse FR, c = 1 | secondary | −0.011 / +0.013 / +0.006 | +0.003 | [−0.064, +0.069] | inconclusive |
| FaceVerse neutral FR, c = 1 | secondary | −0.004 / +0.046 / +0.046 | +0.029 | [−0.036, +0.095] | inconclusive |

- **Pure PointNet arm: not interchangeable** (0/6 primary cells equivalent; 2/6 inferior beyond the margin).
- **Thesis: not demonstrated.** It would not be in any case by construction: it also requires `factorizeddgcnnpure`,
  not launched.
- **Preservation** (class of the 90% CI of arm − competitor equal to that of the rerun): 7/7 preserved.
  - HIFI3D FR vs `flame2023_vb_comp`: −0.004 [−0.045, +0.039]; vs `flame2023_vb_fr`: +0.022 [−0.021, +0.065]. Contains 0, like the rerun.
  - **The DiffusionNet rerun does NOT reproduce the paper's class vs `flame2023_vb_fr`.** In the paper Compact s1234 −
    FLAME 2023 vB identity mesh = +0.063 [+0.023, +0.101], class "> 0" (PLAN sec. 5). In the 3-seed rerun the class is
    "contains 0" (`partA/bb_delta_matrix.csv`, column `classe_riferimento`). The preservation of this cell is
    therefore "preserved" with respect to the rerun, not with respect to the paper's conclusion (sec. 5).
  - HIFI3D SR vs REALY: −0.100 [−0.196, −0.003], < 0.
  - FaceScape FR vs GNM fit vB comp: −0.341 [−0.407, −0.275], < 0. SR vs GNM fit vB SR: −0.298 [−0.364, −0.231], < 0.
  - FaceVerse FR: −0.035 [−0.100, +0.030]. SR: −0.039 [−0.105, +0.028]. They contain 0.

**Stability and cross-template (`cpu/partA_stats.py`, `partA/descriptive_contrasts.csv`).** They are descriptive,
excluded from the thesis (PLAN sec. 1). Same procedure, s_p pooled within the family. Replicates:
- stability: median weighted with the bootstrap counts of rs;
- cross-template: replicates of ct_eval.

| metric | Δ̂ | 90% CI | class (δ = 0.05) |
|---|---|---|---|
| Stability HIFI3D, d_F | +0.001 | [−0.060, +0.062] | inconclusive |
| Stability HIFI3D, d_P | −0.009 | [−0.069, +0.052] | inconclusive |
| Stability FaceScape, d_F | −0.110 | [−0.172, −0.048] | inconclusive (CI entirely < 0) |
| Stability FaceScape, d_P | −0.067 | [−0.130, −0.005] | inconclusive (CI entirely < 0) |
| CT HIFI3D AUC / rank-1 | +0.009 / +0.021 | [−0.044, +0.061] / [−0.032, +0.073] | inconclusive |
| CT FaceScape AUC / rank-1 | +0.012 / +0.031 | [−0.042, +0.066] / [−0.022, +0.084] | inconclusive |
| CT FaceVerse AUC / rank-1 | +0.018 / +0.050 | [−0.034, +0.071] / [−0.005, +0.105] | inconclusive |

## 5. Reading

- On FaceScape pure PointNet loses ~0.19-0.20 of Spearman (FR and SR) vs DiffusionNet in all 3 seeds, beyond
  the margin. It also loses ranking stability on FaceScape: −0.11 with d_F, −0.07 with d_P. Sampling does not explain
  the difference (sensitivity ≤ 0.011).
- **Confounding encoder / sampling scheme and weights.** `pointnet_pure` changes two things with respect to
  DiffusionNet: the encoder (PointNet, no operator) AND the sampling and weights (true areas of the input mesh instead
  of the low-pass `smooth` weights). The FaceScape deficit cannot be attributed to the encoder alone.
  - In the S pilot at e040 `pointnet` with the smooth weights was HIGHER than DiffusionNet on FaceScape FR (0.746 vs
    0.714, `bb_cpu` report of the peek run (not included), mean of 2 seeds): opposite direction to what is seen here with `pointnet_pure`.
  - The comparison that would settle it is `pointnet` vs `pointnet_pure` at e040 in part B (same recipe). Those
    scores do not exist today. In part A `factorizedpointnet` (smooth) was not launched.
- On HIFI3D and FaceVerse the estimates are close to 0 (|Δ̂| ≤ 0.003). With 3 seeds and df = 2 (t = 2.92) the 90% CI
  is ±0.06-0.07 wide and exceeds δ: with this N those cells cannot be declared equivalent.
  - The value 0.77 of the PLAN table (sec. 6) holds for 2 arms (df = 4). Simulation redone (`bb_seedsim.py`
    with ARMS = 1, N = 3, δ = 0.05, 20,000 repetitions; job <job>, `cpu/sim_arms1.py`):
    - PLAN parameters (τ = 0.0235): P(cell equivalent | Δ = 0) = **0.37**; P(6/6 cells equivalent) = 0.044;
    - with τ = observed s_p (0.0337, higher than simulated): P(cell equivalent | Δ = 0) = **0.047**; P(6/6) = 0.001.
  - With this design the "equivalent" verdict was almost unreachable even with Δ = 0.
- In the cross-template the estimates all favour pure PointNet (AUC +0.01-0.02, rank-1 +0.02-0.05), all
  inconclusive. Part of the difference comes from seeds 2345 and 3456 of the rerun, lower than its seed 1234.
- **The DiffusionNet rerun does not reproduce the paper's Compact on HIFI3D FR.** Delta rerun − paper
  (`matrix/deltas.csv`, `rerun_vs_paper`), seeds 1234 / 2345:
  - calibrated d_F: −0.025 / −0.025;
  - d_F with c = 1: +0.005 / +0.035.
  The gap therefore goes through c: c 0.444-0.460 vs 0.405, because the model's median d_P on the held-out data is
  0.155-0.160 in the rerun vs 0.176 in the paper. The separation is perfect by environment (paper: A100 with TF32,
  other store, code <commit>; rerun: V100, new store). Cause not identified.
  - Compact s1234, HIFI3D FR 0.749, is the maximum of 5 runs of the same recipe: 0.749 (paper s1234), 0.731 (paper
    s2345), 0.723 / 0.706 / 0.704 (rerun).
  - Consequence: the paper's conclusion "Compact > FLAME 2023 vB identity mesh on HIFI3D FR" (+0.063, CI without 0)
    does not reproduce in the rerun (class "contains 0", sec. 4).

## 6. Differences from the plan

1. **N = 3 seeds instead of 6, a single primary arm** (decision of the authors of 26 October). df = 2 instead of 10.
   The power simulated in the PLAN for N = 6 does not hold. The thesis (BOTH arms) cannot be evaluated.
2. **Evaluation on CPU instead of GPU.** Forward in fp32 on CPU; for PointNet the eval sampling reconstructs
   the CUDA one, as bb_cpu and bb_ct. The CPU−GPU gap is measured only on DiffusionNet (sec. 1).
3. **s_p pooled over the 12 cells passed to `bb_delta`** (6 primary, 6 secondary; FaMoS excluded): 0.0337. Stability
   and cross-template: separate pools per family. Robustness of the FaceScape verdict (job <job>):
   - pool over the 6 primary cells only: s_p = 0.0374; FR 90% CI [−0.268, −0.121], SR [−0.274, −0.127];
   - variance of the FaceScape cell alone (s_p 0.055 FR, 0.056 SR): FR [−0.294, −0.095], SR [−0.303, −0.099].
   The upper bound stays ≈ −0.10 < −δ in every case: "inferior" does not depend on the choice of pool.
4. **Not done:**
   - FaMoS TEST and NoW: secondary in the PLAN, not requested; FaMoS is evaluated once on the fixed checkpoint.
   - Cost per mesh.
   - `bb_compact.py xdisc` (cd_eval: cost and cross-discretization invariance): `cd_eval.main` reads the Ava-256
     embeddings of Full/Open (`ava_invariance`). Of the cross-discretization there is only the ranking stability
     (rs.py xdisc, which does not touch Ava).
   - Cross-template variant `common`.
   - The descriptive contrasts vs the paper's Compact (`encoder_vs_paper`, `rerun_vs_paper`): the per-seed deltas
     (1234, 2345) are there, in `matrix/deltas.csv`; only the pooled version of `bb_delta.py` (`--ref factorized`) is
     missing.
   - The descriptive arms `factorizedpointnet` / `factorizeddgcnn`: not launched.
5. **Embedding names.** The FaceVerse views are written as `_embed`, not `_flip_embed`: dev_eval wants the exact
   tag. The operators are the flipped ones of Compact.
6. **Cross-template.** The S3 set has only the run label (`ct_ckpt`); it is not used here.

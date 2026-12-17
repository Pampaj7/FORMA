> English translation of the original protocol file experiments/point_variants/PREREG_dgcnn_ava.md; original SHA-256 4470f10e5a49894b960c437d8a453d3707ea87d2a543c110e479a2b0fd08b96c. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# FORMA-DGCNN Compact: preregistration of the post hoc evaluations and of Ava-256 (28 October)

Written and committed BEFORE any evaluation of FORMA-DGCNN on Ava-256 (no Ava embedding of this model exists at this
date). POST HOC with respect to the paper: everything that follows is DESCRIPTIVE.

## 0. Context and decision already taken

Decision of the authors (28/10): in the paper FORMA is a recipe with two encoders, FORMA-DN (DiffusionNet, the model
confirmed on Ava-256) and FORMA-DGCNN (encoder `dgcnn_pure`, no Laplacian operator, which emerged from the backbone
ablation: `experiments/backbone_ablation/RESULTS_partA_20261027.md`, `PREREG_point.md`, outcome of the confirmation "does not
recover" in `experiments/runs/evidence/point_variants/confirm/confirm.md`). **The inclusion of the model is decided and does not
depend on any of the numbers below.** Ava-256 is not used to choose anything: neither the seed, nor the checkpoint, nor
c, nor the inclusion. Whatever the outcome, it is reported.

## 1. Fixed model

- Arm `factorizeddgcnnpure` (FORMA-Compact recipe, `v3_work/trainer/ablations/c3f/train_body.sh`, 21,096 steps),
  training code from the frozen copy `experiments/runs/point_variants/code_screen` (commit <commit>).
- **Three seeds, all reported, per seed and on average**: 1234 (screening, job 1123869), 2345 (1124202), 3456
  (1124204).
- **Final EMA checkpoint** `epoch072_ema.pth` of each seed (sha256 in `calib.json`: d34d4611…, 2023055f…, 829792ad…).
  No choice between seeds or checkpoints.
- Evaluation on CPU, `native` sampling (CPU generator with seed 0, 2,048 points by true area), as in development
  (`PREREG_point.md` sec. 3, guards of commit <commit>). Ava-256 included: same embedding chain as in development
  (`eval_v3` + `zs_embed`, `--device cpu`), not the A100s of the frozen run (the point-based arms have no GPU
  embeddings to reproduce; the sensitivity to sampling measured in part A is ≤ 0.011).

## 2. Constant c

For each seed, the SAME rule as FORMA-Compact (`fact_calib.py calib-ckpt`: c = median GT-SR d_P / median model d_P over
297,000 synthetic held-out pairs of the training generators BFM/ICT/GNM, 300 subjects), already computed before any
evaluation data, in `experiments/runs/evidence/backbone_ablation/compact/calib/
factorizeddgcnnpurenative_s<seme>/calib.json`: **c = 0.46433 (s1234), 0.45694 (s2345), 0.46050 (s3456)**, `native`
sampling (`sampling.txt`). Never recomputed on evaluation data; the same c for development, cross-template, mm and Ava.

## 3. Evaluations (outputs in `experiments/runs/evidence/posthoc/dgcnn/`)

Readings: FR with calibrated d_F, SR with d_P (as in the main table); in addition d_F with c = 1 where the pipeline
provides it. 95% percentile CI over the per-subject bootstrap replicates of the existing pipelines; no tests, no
correction for multiplicity: everything descriptive.

1. **Development (already done)**: matrix `bb_compact.py matrix` (`point_variants/screen` for s1234, `confirm` for the 3
   seeds), HIFI3D, FaceScape dev, FaceVerse with expressions and neutral, nocrop set; ranking stability across
   discretizations (`rs.py xdisc`, `confirm/rank_stability`). Reported per seed and on average.
   **FaMoS TEST is missing for DGCNN** (no FaMoS latent of this arm): it is computed ONCE, on the fixed checkpoint,
   with `eval_famos_v3.py` (the chain of `eval_body.sh` step_famos, `--device cpu`, without Chamfer) and the matrix
   restricted to FaMoS (`bb_compact.py matrix --views famos`, outputs in `posthoc/dgcnn/dev_famos`).
2. **Cross-template**: `ct_cpu.py` (ct_ckpt + ct_eval unchanged), variants `common` (common region, main in the
   benchmark) and `full` (whole patch), sources HIFI3D, FaceScape, FaceVerse, seen templates `bfm,ict,gnm` (Compact
   recipe), c of the seed. Reported: same-native / cross / delta cross − same-transfer and invariance (AUC, rank-1, query
   ALL), next to FORMA-Compact s1234/s2345 of the paper (`cross_template/`) and to the DN rerun of part A (`full` only).
3. **Cross-template ranking stability**: `rs.py xtemplate` (same metrics, references `ref_fixed` and `ref_a`, subset of
   the unseen templates, paired deltas against ICP and NoW) on the distances of point 2, per seed.
4. **Agreement in mm**: `experiments/mm_agreement/ma.py` with the DGCNN columns (predicted S against the centroid size, d_F
   against FR in mm; `SAME` competitors on the comparison rows, deltas of mdae and CCC) on development, FaMoS and Ava-256
   (descriptive). Check: the models of the paper reproduce `posthoc/mm_agreement`.
5. **Ava-256, DESCRIPTIVE**, with meshes, rows, replicates and failure policy of the frozen run:
   - meshes: `eval_view` of `experiments/ava256/spec/ava256.json` (200 subjects × 6 topologies, 1,200 meshes), scale table
     `datasets/AVA256/scale/eval_view.npz`, domain rotation from the spec (`conf_embed.domain_rotation`);
   - rows: `conf_eval.build_rows`, set `nocrop` (398,000 pairs), confirmatory mask of the family (per-mesh columns of the
     test), non-finite per-pair methods = +inf; 1,000 replicates `default_rng(20261011)` over the 200 subjects;
   - DGCNN failures: a non-finite embedding gives distance +inf on its rows (the policy of the test for per-pair
     methods), counted and reported; no row removed;
   - **reproduction BEFORE reading DGCNN**: R1 s1234 (FORMA-Compact s1234 − ICP + Chamfer mm, FR nocrop:
     +0.0170 [−0.0377, +0.0685]) and the FR Spearman of FORMA-Compact s1234 (0.641) and all the frozen Spearman values
     (`ava256_conf/desc/spearman.csv`, confirmatory reading) with maximum deviation ≤ 1e-12. If it does not reproduce,
     the script stops before computing the DGCNN columns;
   - Spearman per seed and mean of the 3 seeds (mean of the Spearman values replicate by replicate), FR and SR.
6. **Descriptive contrasts on Ava-256** (FR: DGCNN cal. d_F; SR: DGCNN d_P; delta = a − b replicate by replicate, same
   rows and replicates; per seed and for the mean of the seeds):
   - DGCNN − FORMA-DN Compact: paired per seed where it exists (s1234, s2345: FORMA-Compact of the paper, embeddings of
     the test); mean of the 3 DGCNN seeds − mean of the 2 DN seeds. (The DN rerun of part A has no Ava embeddings.)
   - DGCNN − rigid ICP (ICP + Chamfer in mm, `mm_rigid_icp_chamfer`);
   - DGCNN − GNM / FLAME 2023 vB fit, composition S_B + k d_P (`gnm_vb_comp`, `flame2023_vb_comp`); in SR also against
     the SR identity meshes (`gnm_vb_sr`, `flame2023_vb_sr`);
   - DGCNN − composition ICP + estimated size (`comp_icp_cs_est` of `fa.py`, k from the synthetic held-out data).
7. **End-to-end cost**: `cc_pure.py` with the arm `dgcnn_pure` (checkpoint s1234), same node type (V100 of
   <host>/03, Xeon 8168), same sample (`cost_comparison_ext/parts/sample.json`) and protocol (1 warm-up round + 3),
   anchor `nostro_gpu` remeasured in the same job; row `forma_dgcnn` in `cost_comparison_ext/scala_ext.csv`.

## 4. What is NOT done

No choice of seed, checkpoint, c, reading or subset by looking at development, FaMoS or Ava; no new training; no
writing in `experiments/runs/evidence/ava256_conf/`, `experiments/runs/ava256_conf/` or in the frozen copies. Ava-256 does not enter
any rule: the contrasts are estimates with CIs, not verdicts. Every deviation from this text must be declared in
`posthoc/dgcnn/RESULTS.md`.

## 5. Amendment of 28 October, ~11:40 UTC (request of the authors via the lead author; BEFORE any DGCNN number on Ava-256)

Status at the time of the amendment: Ava embeddings of the 3 seeds written (jobs 1124934-36, no GT read); the first
evaluation (job 1124937) failed in the reproduction step of the frozen run, BEFORE computing the DGCNN columns (indexing
error in the check): no Spearman nor agreement in mm of DGCNN on Ava has been computed or read. The Ava evaluations
(dg_ava, dg_ma) are stopped until this amendment is committed.

**Practical equivalence criterion (fixed by the authors).** FORMA-DGCNN Compact, MEAN OF THE 3 SEEDS (c per seed from
sec. 2, never from Ava) is declared **level with FORMA-Open-DN** (`massive_open`, embeddings and c from
`massive_eval/ava256/spec.json`) on Ava-256 if BOTH hold:
- |ΔSpearman FR| ≤ 0.05, Δ = Spearman(DGCNN cal. d_F, mean of the 3 seeds replicate by replicate) − Spearman(Open cal.
  d_F), rows and replicates of sec. 3.5 (`dg_ava.py`: confirmatory reading, nocrop, 398,000 rows, 1,000 replicates);
- |ΔMdAE| ≤ 0.15 mm, Δ = MdAE(cal. d_F against FR in mm) of DGCNN (mean of the 3 seeds replicate by replicate) − MdAE
  of Open, `nocrop` rows and replicates of `ma.ava_view` (`dg_ma.py`: same subjects, same replicate seed 20261011).
Reading with the paired 95% CI (percentile on the same replicates), for each of the two:
- **level**: 95% CI entirely inside [−threshold, +threshold];
- **inconclusive**: point estimate within the threshold but CI wider;
- **not level**: point estimate outside the threshold.
Overall outcome: "level" if both are level; "not level" if at least one is not level; otherwise "inconclusive".
Note: the comparison with Open-DN mixes the encoder with the data scale and the training budget (Open-DN is trained on
more data and more steps than the Compact recipe): a "level" outcome does not attribute the equivalence to the encoder.

**Secondary contrasts** (reported anyway, same rows and replicates, FR and SR for the Spearman values, FR for the mm):
DGCNN (per seed and mean) − Compact-DN (same seed and mean of the 2 seeds), − Full-DN (`massive_main`), − Open-DN, − ICP
+ Chamfer, − GNM / FLAME vB composed fits, − ICP cs + estimated size. In mm the competitors are those of `ma.SAME` (they
estimate FR); ICP + Chamfer in mm does not estimate FR (`ma.OTHER`): for ICP only the Spearman. Check added before
DGCNN: the FR Spearman of Open and Full on these rows against `massive_eval/ava256/desc/spearman.csv`.

**Cost (replaces the projection of sec. 3.7 as the main result).** Wall time MEASURED on the V100 node (Xeon 8168) of
the whole pipeline on 10,000 SYNTHETIC meshes of the open generators (GNM, ICT; no real scan, no Ava or FaMoS data):
loading, canonicalization, sampling, encoding and comparison of all pairs, for FORMA-DGCNN and for FORMA-DN with GPU
operators, same meshes, same node; row `forma_dgcnn` of `scala_ext.csv` and measured ratio DN / DGCNN. The measurement
with the protocol of `cost_comparison_ext` (job 1124886) remains as a check.

No real data (Ava-256, FaMoS) leaves the EXPERIMENTS cluster.

## 6. Amendment of 28 October, ~12:10 UTC (correction by the authors via the lead author; replaces the criterion of sec. 5)

**DGCNN numbers on Ava-256 seen before this commit: NO.** No Spearman, agreement in mm or contrast of DGCNN on Ava has
been computed, printed or read: the first evaluation (job 1124937) stopped in the reproduction check, before the DGCNN
columns; the second (job 1125146, started at 11:55 UTC after commit <commit>) is running and none of its outputs
(`posthoc/dgcnn/ava/spearman.csv`, `deltas.csv`) exists at this moment; the agreement in mm (jobs 1125147-48) has not
started. Seen so far only: Ava embeddings written (0 non-finite per seed, jobs 1124934-36, no GT read).

**Criterion (same thresholds and same reading with the paired 95% CI, percentile on the same replicates):** "level" if
the CI of ΔMdAE (cal. d_F against FR, mm) lies in [−0.15, +0.15] AND the CI of ΔSpearman FR lies in [−0.05, +0.05];
point estimate within the threshold but CI wider = "inconclusive"; point estimate outside the threshold = "different".
Overall: "level" if both are level; "different" if at least one is different; otherwise "inconclusive".
- **PRIMARY comparison (future, expected on 6/11)**: FORMA-DGCNN-Open against FORMA-DN-Open on Ava-256 (rows,
  replicates and pipeline of sec. 3.5 and 3.4). Not evaluable today: FORMA-DGCNN-Open does not exist yet.
- **TODAY, INDICATIVE ONLY**: FORMA-DGCNN-Compact against FORMA-DN-Compact: paired per seed where possible (s1234,
  s2345: DN = FORMA-Compact of the paper) and mean of the 3 DGCNN seeds against mean of the 2 DN seeds (means replicate
  by replicate). ΔSpearman FR from `dg_ava.py` (confirmatory reading, nocrop, 398,000 rows); ΔMdAE from `dg_ma.py`
  (`deltas_models_ava.csv`, nocrop rows and replicates of `ma.ava_view`). The comparison with Open-DN of sec. 5 becomes
  a secondary contrast (no verdict).
- Secondary contrasts reported anyway, FR and SR: against Full-DN and Open-DN, ICP + Chamfer, GNM / FLAME vB composed
  fits, ICP cs + estimated size (in mm only the competitors of `ma.SAME`).

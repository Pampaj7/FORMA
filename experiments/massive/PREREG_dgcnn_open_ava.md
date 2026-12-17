> English translation of the original protocol file experiments/massive/PREREG_dgcnn_open_ava.md; original SHA-256 0ae4e571f183467f820b060ed17c24ce5fcc3f50dee7c3ffe4a0f81cc7c86123. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# FORMA-DGCNN-Open against FORMA-DN-Open on Ava-256: preregistration (28 October)

Update of 28/10 afternoon (before any Ava embedding or number of DGCNN-Open: the model is in training): backup run
cancelled after the approval of the internal review (sec. 1); eval from the frozen copy (sec. 2).

Written and committed BEFORE any number of FORMA-DGCNN-Open on Ava-256: at this date the model does not exist yet
(training in progress), none of its Ava embeddings exists and no evaluation has been done or read. Ava-256 is not used
to choose anything: neither the seed, nor the checkpoint, nor c, nor the reading. Whatever the outcome, it is reported.
The rules of the Compact model (`experiments/point_variants/PREREG_dgcnn_ava.md`, sec. 3.4-3.5, 5, 6) hold here unless stated
otherwise.

## 1. Fixed models

- **FORMA-DGCNN-Open, PRIMARY: seed 1234**, `experiments/runs/massive_release/release_open_dgcnn_geom` (job 1125393): the
  FORMA-Open recipe (`release_open`, job 1079557) with only the encoder changed to `dgcnn_pure` width 428 (identical to
  arm P4 of the Compact screening), geometry-only pipeline (`STREAM_GEOM_ONLY=1`, commit <commit>, frozen copy
  `code_open_dgcnn_geom`; equivalence of the views in `experiments/runs/evidence/stream/geom_only/test_geom_only.json`), soft
  reuse cap 4 as for Open, 230,000 steps, 3 ranks, lr 1e-5 from step 207,001, EMA 0.999.
  **Checkpoint: final EMA `epoch230_ema.pth`**, no selection.
- **Seed 2345** (`release_open_dgcnn_geom_s2345`, job 1125394, same configuration, producers with their own seed):
  reported as between-seed variability, it does NOT enter the verdict.
- **Backup cancelled**: `release_open_dgcnn` (job 1125184, full pipeline, HARD cap 21.28) and its eval (1125246) were
  cancelled on 28/10 after the approval of the internal review for the geometry-only pipeline: **the primary is
  seed 1234 geometry-only**, without alternatives. If 1125393 does not complete the 230,000 steps, it is resumed from
  last.pth (same run dir); a change of primary would require a dated amendment before any Ava embedding.
- **FORMA-DN-Open**: `massive_open` of the frozen evaluation (`experiments/runs/evidence/massive_eval/ava256/spec.json`),
  embeddings and c from `massive_eval/calib/open.json` (c = 0.26857), without recomputation.

## 2. Constant c of FORMA-DGCNN-Open

Same rule as FORMA-Open (`me_calib.calib`: monitoring held-out data `datasets/MASSIVE_HELDOUT`, training generators
gnm/ict/flame2023, pairs of the same domain with different identities and labels, without crop, neutral views only;
c = median GT d_P / median model d_P), on CPU with `native` sampling (CPU generator with seed 0, 2,048 points by true
area): `experiments/massive/open_dgcnn_eval.sbatch` run from the frozen copy of the run (`<run>/code`; version and status in
`<run>/dev_eval_native/code.json`), afterok on the training, output `<run>/dev_eval_native/calib_e230.json`. Computed
before any evaluation data; the SAME c for development and Ava; never recomputed.

## 3. Evaluation on Ava-256

Pipeline of sec. 3.4-3.5 of `PREREG_dgcnn_ava.md` (dg_ava.py, dg_ma.py), with the checkpoint and the c of sec. 1-2:
embeddings on CPU, `native` sampling (eval_v3 + zs_embed, `--device cpu`); meshes `eval_view` (200 subjects x 6
topologies); rows `conf_eval.build_rows`, set `nocrop` (398,000 pairs), confirmatory reading; 1,000 replicates
`default_rng(20261011)` over the 200 subjects; a non-finite embedding gives +inf on its rows (counted, no row
removed). **Before reading DGCNN-Open**: reproduction of the frozen FR Spearman of `massive_open`
(`massive_eval/ava256/desc/spearman.csv`, deviation <= 1e-12) and of its MdAE; if it does not reproduce, the work
stops.

## 4. Primary comparison and criterion (fixed by the authors)

Delta = DGCNN-Open s1234 − DN-Open, replicate by replicate on the same rows and replicates:
- **ΔMdAE**: MdAE of calibrated d_F against FR in mm (`nocrop` rows and replicates of `ma.ava_view`), threshold
  **±0.15 mm**;
- **ΔSpearman FR**: Spearman(cal. d_F, FR), threshold **±0.05**.

Reading with the paired 95% CI (percentile on the same replicates), for each of the two:
- **level**: 95% CI entirely inside [−threshold, +threshold];
- **inconclusive**: point estimate within the threshold but CI wider;
- **different**: point estimate outside the threshold.

Overall outcome: **level** if both are level; **different** if at least one is different; otherwise **inconclusive**.

## 5. Reported, outside the verdict

- Seed 2345: the same two deltas against DN-Open with CI, and the difference s1234 − s2345 (between-seed variability).
- SR Spearman (d_P) and the secondary contrasts of sec. 5 of `PREREG_dgcnn_ava.md` (ICP + Chamfer, composed fits, ICP cs
  + estimated size, FORMA-DGCNN Compact), descriptive.

## 6. Declared differences between the two models (beyond the encoder)

- **Data regime**: same generators, recipe, steps and batch, but the SOFT reuse cap makes the number of fresh views
  depend on the speed of the producers. FORMA-Open: 972,198 unique views, 162,033 identities, reuse 21.29 (measured).
  FORMA-DGCNN-Open: producers without operators, much faster (expected reuse ~5-10, a few million unique views).
  Reported: unique views, identities, realized reuse and new identities per domain per epoch of all runs from
  `experiments/massive/open_dgcnn_compare.py --runs release_open release_open_dgcnn_geom release_open_dgcnn_geom_s2345` (the
  identities per window of 20 batches are not in the logs). Decision of the authors: the producers are not throttled to
  imitate Open; the data advantage belongs to the pipeline without operators and must be declared.
- **Hardware and numerics**: DGCNN-Open on 3 V100 (FP32), DN-Open on 3 A10 (TF32 in the NGC container);
  NCCL_P2P_DISABLE=1.
- **Producers**: 12 CPU processes per run (8 CPUs per GPU), with their own seeds; the identities are different draws
  from the same generators.

## 7. What is NOT done

No choice of seed, checkpoint, c or reading by looking at development or Ava; no new training; no writing in
`experiments/runs/evidence/ava256_conf/`, `experiments/runs/ava256_conf/`, `massive_eval/` or in the frozen copies. Outputs in
`experiments/runs/evidence/dgcnn_open/`. Every deviation from this text must be declared in their `RESULTS.md`. No real data
(Ava-256, FaMoS) leaves the EXPERIMENTS cluster.

## Amendment of 29/10/2026 09:40 UTC, fixed by the authors before any DGCNN-Open result on Ava

- The verdict is decided only on the 95% percentile CI (1000 replicates, per-subject bootstrap), as in lines 49–50 of the original PREREG_dgcnn_open_ava.md. The point estimate is reported but does not enter the rule.
- If the estimate falls outside its own CI, the work does not stop: the verdict is issued according to the CI and the case is flagged in the facts file, with the bootstrap distribution saved.
- Non-finite difference or a number of replicates different from 1000: stop, and no verdict until the authors decide. This applies only to computation errors, never to the value of the estimate.
- No change to code or rule after the start of 1126993.

## Amendment of 29/10/2026 11:40 UTC, fixed by the authors before any DGCNN-Open result on Ava

It restricts the scope of amendment <commit> (29/10/2026 09:40 UTC) to the edge case "estimate outside its own CI" only.
Decision of the authors, verbatim (translated):

"I do not confirm the mapping. We go back to the outcomes of the original lines 53–55 (level / different / inconclusive as defined there, with the point estimate to distinguish different from inconclusive).
Amendment <commit> applies only to the edge case "estimate outside its own CI": in that case flag + equivalence verdict decided by the CI, no stop. Add an amendment that restricts the scope of <commit> in this way, with date and time, before the start of 1126993.
The sentence of the paper ("if only the point estimates lie within these margins, the result is inconclusive") stays as it is."

## Amendment of 29/10/2026 20:53 UTC, authorized by the authors before any DGCNN-Open number on Ava (correction of the FaMoS step)

- **Defect.** In job 1126993 the FaMoS step `open_famos_id.py embed` (latents of the patches of external_id for
  tab:famos) was launched inside `eval_v3.py` without `--checkpoint`: eval_v3 therefore read the arguments from
  `$FORMA_CKPT` (`experiments/env.sh:39`, default `dn_mixed_topology_v1/.../best_by_xtopo_mesh_clean.pth`) and installed the
  preprocessing hooks of that checkpoint (`input_norm=maxabs`, `pooling=meanmax`, `head=embed`) instead of those of
  FORMA-DGCNN-Open epoch230 (`input_norm=global`, `area=smooth`, `pooling=area_meanmax`, `head=factorized`). The loaded
  weights were the right ones (epoch230_ema, sha256 checked); wrong were the global box in mm and the domain rotation.
- **How it was stopped.** The gallery check (latents of the 15 gallery scans against those of the matrix of
  `famos.sbatch open`, same job) gave a maximum deviation of 0.086 against the tolerance 0.005 (`ei.TOL["Z"]`) and the
  job stopped before any step on Ava. Diagnostic retry on FaMoS (<host>, temporary outputs): without
  `--checkpoint` 0.0856 (identical), with `--checkpoint` 0.0 (3,855 equal values).
- **Why the shakedown had not caught it.** The shakedown (test checkpoint at epoch 6, job 1126829) had the same defect,
  but that model is hardly affected by the box: deviation 0.0011, below the tolerance.
- **Scope of the correction.** Only the operational FaMoS step: `open_mm.sbatch` passes `--checkpoint` (the one of
  `calib_e230.json`) to `open_famos_id.py embed`, which checks that it coincides with the calibration (as
  `size_forma.embed` does); the step is skipped only if the previous check is `"ok": true`. In addition, before any
  reading on Ava (`dg_ma`, `dg_ava`), `open_precheck.py` compares the preprocessing configuration with which the
  existing Ava embeddings were computed with the arguments of the epoch230 checkpoint, and stops the run if they do not
  coincide. The wrong FaMoS artefacts are in quarantine (`experiments/runs/evidence/dgcnn_open/famos_id/quarantine/`), not
  deleted.
- **Ava.** No Ava number of DGCNN-Open has been computed or read. Only the embeddings exist
  (`experiments/runs/evidence/dgcnn_open/ava/embed/dgcnnopen_s1234/`), computed with `--model_path` and hence with the correct
  hooks of the epoch230 checkpoint (line `[eval_v3]` of their log: `input_norm=global area=smooth head=factorized`).

# Backbone ablation: DiffusionNet versus DGCNN and PointNet

Question: is the choice of DiffusionNet as the encoder justified, compared with a
point backbone or an MLP? August v1 trial in `v1_note.md` (DiffusionNet 0.7347 versus points 0.4659 on the v1 GT).

## Arms (same recipe as S, same head, same loss)

Recipe = S pilot (`experiments/scaling_pilot/README.md`): open (GNM, ICT, FLAME 2023 Open), no crop, expressions 0.7 x 1.5,
HARD reuse cap 4, factorized head [s, u] (latent 256), GT-SR + log S, global input, robust areas (smooth),
lr 1e-4 -> 1e-5 at 90%, EMA 0.999, 40,000 steps, EMA checkpoint every 4,000 with monitoring held-out set.

| arm | per-point encoder | input | parameters |
|---|---|---|---|
| `S` | DiffusionNet 128 x 4 (spectral operators, gradients) | mesh vertices | 724,481 |
| `dgcnn` | 3 EdgeConv k-NN (k 20) in feature space, widths 214, 214, 428, fusion 856 -> 256 | 2048 points on the surface | 726,453 |
| `pointnet` | shared MLP 3 -> 328 -> 328 -> 656 -> 256, no neighbourhood | 2048 points on the surface | 723,385 |

Code: `v3_work/trainer/point_v3.py`, `train_v3.py --backbone dgcnn|pointnet` (outside the run dir hash at the default),
`massive_node.sh` `STREAM_BACKBONE`, `experiments/scaling_pilot/launch.sh` arms `dgcnn` and `pointnet` (width chosen to
match the parameters of S: no extra wide variant, the same size is already needed). After the encoder everything is
identical: vertex_bottleneck, latent noise 0.01, mean + max, `pool_proj` for u, `size_head` for s.

Choices that are not obvious (declared):
- **Points on the surface**, not vertices: triangle with probability proportional to area, uniform barycentric
  point. Fixed number (2048), so the network does not see the tessellation, and the uniform mean estimates the area mean.
  The areas are those of the pooling weights of S (`smooth`: low-pass geometry on the first 64 eigenvectors); the points
  lie on the true, perturbed mesh. The v1 drew 2048 vertices by mass: with FLAME 2023 (1,787 vertices) it would have
  given clouds of different density per discretization.
- **No operator in the network.** Eigenvectors and mass serve only the smooth weights, i.e. the same input centre
  and the same weights used by all arms: the GPU data path computes them anyway, with the same data, and is not skipped.
- **No BatchNorm** (the v1 had it): with single-domain batches, BN in training removes the batch mean and scale,
  i.e. exactly the size that `size_head` must read, and in eval it uses statistics copied (not averaged) by the EMA.
  DiffusionNet has no normalizations.
- EdgeConv computed as LeakyReLU(a_i + max_j c_j) (separable form, monotone LeakyReLU): same function and same
  parameters as the v1 without the edge tensor (gap 4.8e-7 in the test).
- In eval the sample is deterministic (fixed-seed generator per mesh); in training from the global generator.
- Training: one step = 30 meshes -> 30 clouds of 2048 points in ONE forward (`StepEmbedder`); in eval `forward_model` per
  mesh, same function (gap 4.5e-8 in the test).
- Same hyperparameters as S (lr, wd, clip, EMA, dropout 0) for all: no tuning per backbone.
- Out: an MLP on a fixed topology (it cannot train on different discretizations; in the paper in words).

## Tests

- `v3_work/trainer/tests/test_backbone.py` (CPU, job <job>): OK. Run dir unchanged at the default over 57 launch.txt
  reread (default, `--backbone diffusionnet` and without the flag give the same one; dgcnn another; 23 of the scaling pilot =
  the run dir on disk); parameters; EdgeConv against the v1; triangle frequency 0.8998 versus 0.9 expected; deterministic
  eval; StepEmbedder = per-mesh forward; gradient on all parameters.
- `experiments/backbone_ablation/test_launch_env.sh` (frontend): today's `launch.sh` and the one at HEAD give sbatch identical
  arguments and variables for S, M, L, XL, Scrop, Sexpr (smoke and run); dgcnn and pointnet only add STREAM_BACKBONE and the
  width. The real launch.txt of smoke S is that of the earlier smoke S_xt up to ring, code, steps.
- Evaluation paths with the point arms: monitor held-out set (heldout.embed, like ct_embed and ivs) in the three smokes;
  full dev (eval_v3 + zs_embed + eval_factorized + calib) on checkpoint 004 of the dgcnn smoke, job <job>:
  COMPLETED in 46 min (c 42.9 at 400 steps: u still almost collapsed, no reading).

## Run mode: CPU-ONLY producers (decision, evening of 22 October)

`STREAM_GPU_PRODUCER` not set (no gpu_producer, no hybrid): 12 producer.py + 4 CPUs for the trainer, HARD
reuse cap 4, 16 CPUs and 48G, A10 for all arms. Reasons: (1) the GPU data path is under diagnosis (the residual
check of `gpu_eig.eig_bk32` discards valid views on HIFI3D; to be verified on GNM, ICT, FLAME); (2) fairness: with CPU
producers only, all arms are data-bound at the same pace and reuse aligns (with the hybrid at auto pace
it does not, below); (3) memory: without the cuDSS cache S on the A10s stays at 15 GB.

CPU-only smoke (A10, 200 steps, seed 1234; `experiments/runs/backbone_ablation/smoke/`):

| arm | job | non-finite losses | loss steps 10-60 -> 150-200 | s/step (epoch 1 -> 2) | fresh views/s | steady-state reuse | max GPU mem | GPU util |
|---|---|---|---|---|---|---|---|---|
| S | <job> | 0 | 0.135 -> 0.087 | 2.07 -> 1.95 | 3.4 | 3.66 | 15.1 GB | 24% |
| dgcnn | <job> | 0 | 0.125 -> 0.119 | 2.25 -> 2.11 | 3.2 | 3.69 | 11.0 GB | 8% |
| pointnet | <job> | 0 | 0.108 -> 0.111 | 2.22 -> 2.08 | 3.2 | 3.66 | 1.7 GB | 2% |

All three data-bound at the same pace (~2.0-2.1 s/step, reuse 3.66-3.69). In 200 steps the loss of the point
arms is almost flat (in the 400-step hybrid smokes it went down: 0.117 -> 0.100 and 0.116 -> 0.098 per epoch).

### Runs (A10, <qos> with requeue, frozen code `experiments/runs/backbone_ablation/code`, commit <commit>)

| run | training | dev embed | dev score | cross-template | cross-discretization |
|---|---|---|---|---|---|
| S | <job> | <job> | <job> | <job> | <job> |
| S_s2345 | <job> | <job> | <job> | <job> | <job> |
| dgcnn | <job> | <job> | <job> | <job> | <job> |
| dgcnn_s2345 | <job> | <job> | <job> | <job> | <job> |
| pointnet | <job> | <job> | <job> | <job> | <job> |
| pointnet_s2345 | <job> | <job> | <job> | <job> | <job> |

Estimate: ~2.0-2.1 s/step x 40,000 = ~22-24 h per run from the start, plus queue and preemptions; then dev (embed <= 6 h,
score <= 3 h), cross-template (<= 4 h), cross-discretization (<= 6 h). Reuse to be reported per arm at the end of the run
(`python3 experiments/massive/status.py --out experiments/runs/backbone_ablation/<run>`).

## Hybrid smokes (before the decision; A10, 16 CPUs, 48G, 400 steps, seed 1234; `smoke_hyb/`)

| arm | job | non-finite losses | mean loss per epoch (100 steps), 1 -> 4 | MAE of s, 1 -> 4 | s/step 100-400 | steady-state reuse | max GPU mem | GPU util |
|---|---|---|---|---|---|---|---|---|
| S | <job> | 0 | 0.110 -> 0.076 | 0.119 -> 0.086 | 1.25-1.42 | 2.16 | 21.3 GB of 22.5 | 54% |
| dgcnn | <job> | 0 | 0.117 -> 0.100 | 0.117 -> 0.118 | 0.45-0.78 | 3.55 | 16.6 GB | 42% |
| pointnet | <job> | 0 | 0.116 -> 0.098 | 0.117 -> 0.118 | 0.31-0.88 | 3.40 | 9.7 GB | 21% |

In 400 steps the size head of the point arms does not go down yet (MAE of log S stuck at ~0.118, the
mean), that of S does: to be watched in the monitor (size_mape). S and pointnet end up FAILED in Slurm after training finished (rc 0, final held-out done): `rm` of the ring in the EXIT trap
of `massive_node.sh` racing with the producers (`cannot remove .../stats: Directory not empty`). For this reason the evaluations
depend on the training with `afterany`.

**Fairness problem (solved with CPU-only producers, above).** With the hybrid producer at `auto` pace the reuse
depends on the trainer's speed: S is slower and sees fresher data (reuse 2.16) than the point arms
(3.40-3.55), which wait for data. With the gpu_producer at FIXED pace (pace 2, hybrid, same budget; option not adopted) all
wait for data and the reuse approaches the cap for all:

| smoke pace 2 | job | s/step 100-400 | steady-state reuse | max GPU mem | views/s GPU + CPU |
|---|---|---|---|---|---|
| S | <job> | 1.06-2.32 (2.12 at epoch 4) | 3.80 | 22.5 GB of 22.5 | 1.99 + 1.88 |
| pointnet | <job> | 0.75-1.67 (1.42 at epoch 4) | 3.95 | 10.2 GB | 2.00 + 2.89 |

The CPU producers depend on the node (1.88 versus 2.89 views/s): the reuse stays slightly different (3.80 versus 3.95).
**Memory:** S on A10 reaches 21.3 GB (auto) and 22.5 GB (pace 2) of 22.5: risk of OOM in 40,000 steps. On A10 a lower
`STREAM_GPU_CACHE_GIB` is needed (default 35% of the GPU), otherwise V100 or A40.

## Launch and evaluations

```
BB_GPU=a10 experiments/backbone_ablation/bb_ablation.sh run all                # 3 arms x seeds 1234, 2345, 40,000 steps
experiments/backbone_ablation/bb_ablation.sh eval <run> [job]                   # evaluations by hand (resumed run)
```

Outputs: runs in `experiments/runs/backbone_ablation/<braccio>[_s2345]/` (common frozen code in `experiments/runs/backbone_ablation/code`),
dev in `<run>/dev_eval/` (`score_eNNN.csv`, `.npz`), cross-template in `experiments/runs/evidence/backbone_ablation/ct/<run>/`
(`summary.md`), cross-discretization in `experiments/runs/evidence/backbone_ablation/ivs/rows/bb_<run>_eNNN.csv`.

Dependent evaluations, per run:
- **standard dev** (`experiments/scaling_pilot/dev_eval.sbatch` with `SP_ROOT`): HIFI3D, FaceScape dev, FaceVerse with expressions and
  neutral, nocrop set, checkpoints 8k-40k, c from the held-out set, 1000 per-subject replicates; paired deltas with
  `dev_eval.py summary --glob 'experiments/runs/backbone_ablation/*/dev_eval/score_e*.npz' --ref experiments/runs/backbone_ablation/S/dev_eval/score_e040.npz`;
- **cross-template** (`ct_ckpt.py --out`, epoch 040, common support and full patch, `--seen gnm,ict,flame2023`, c from dev);
- **cross-discretization** (`ivs.py --run-dir ... --bench xdisc`, checkpoints 8k-40k): Spearman delta different - same
  on the 5 crop-free variants of HIFI3D and FaceScape (cost) and ranking stability (invariance), c from the monitor.

How to read: compare ONLY within this group (same code, same GPU type, S rerun here). The DiffusionNet
arm is `S`/`S_s2345`; the per-backbone difference is the paired delta against `S` on the same replicates, per
seed, and the agreement of the two seeds. The numbers of the S pilots in other groups do not enter the comparison.

## v2 ablation (23 October): plan in `PLAN_v2.md`, launches in `launch_v2.sh`

- Part A, Compact recipe: encoders dgcnn, pointnet, dgcnn_pure, pointnet_pure × seeds 1234 and 2345. Script:
  `v3_work/trainer/ablations/c3f/train_body.sh`, arms factorized<encoder>; paper tables with `bb_compact.py`.
  - Store on <host> `<local-raid>` (job <job>): <host> is blocked by 403 A100 jobs of another privileged user.
  - Trainings <job>/60/63/66/69/72/75/78, each with eval and c at the two following ids.
  - **The store on <local-raid> must be deleted by hand** at the end of part A.
- Part B, S pilot: pointnet_pure, dgcnn_pure, S_nodiff, S_nograd × 3 seeds, plus the third seeds of S, dgcnn, pointnet
  (`launch_v2.sh pilot`). Smokes <job>-25.
- Checks:
  - `test_backbone.py` [1]-[10] and `test_compact_launch.sh`;
  - `bb_compact.py matrix --alias` on HIFI3D (job <job>). Compact s1234 registered a second time gives identical
    columns and 372 null deltas; the 23,236 rows of the output are equal to `full_matrix/spearman.csv` (maximum gap
    0).

### Update of 24 October (final PLAN_v2.md, commit <commit>)

**Part A, CONFIRMATORY.**
- Compact recipe, <host>, V100, store on <local-raid> (job <job>), frozen copy `code_c3f`.
- Seeds 1234 and 2345: trainings <job>/60/63/66/69/72/75/78 and rerun <job>/97.
- Seeds 3456-6789 of pointnet_pure, dgcnn_pure and of the rerun: trainings <job>-<job>, in steps of 3. Eval and c are in the
  two ids following each training.
- **Store cleanup: <job>**, `afterany` on 67 jobs. It must be redone (`launch_v2.sh clean`) if part A jobs
  are added.

**Part B, EXPLORATORY.**
- Smokes from `code_v2`: <job>-85 on V100 and copies <job>-62 on L4 in `smoke_alt/`; the first to finish counts.

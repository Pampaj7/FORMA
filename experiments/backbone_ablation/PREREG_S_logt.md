> English translation of the original protocol file experiments/backbone_ablation/PREREG_S_logt.md; original SHA-256 0c83bf56d8f04757cbadfa2eb3e959e7aaa9fb6dcec88f2792cdfbf97306ebc3. The SHA-256 of this translated copy is listed in `PROTOCOLS.md`.

# Arm S_logt (`--backbone dn_logt`): pre-set criterion, written before the launch

Time reference: the commit date of this file, before any step of the three runs.

**What is tested.** The `dn_operator` diagnosis (`experiments/runs/evidence/dn_operator/summary.md`, commit <commit>) measured
that in the FORMA models the learned diffusion time is inert: the operator that acts is the projection onto the first
128 modes. With a linear t initialized at 0, lr 1e-4 and normalized eigenvalues (λ_128 = 1), the useful scale of the
times (t from 0.69 to 11 to halve the modes from 128 to 10) is not reached.

S_logt changes only the parametrization, on the recipe of pilot S (40,000 steps, `experiments/scaling_pilot/launch.sh`):
- t = exp(log_time) per channel, in the graph, no clamp;
- initial log_time log-uniform in [log 0.1, log 20];
- same Adam, same lr, same weight decay 1e-6 applied to log_time as well.

Code: commit <commit>, frozen copy `experiments/runs/backbone_ablation/code_logt`. Seeds 1234, 2345, 3456.

Criterion of the internal review, reported verbatim:

## (a) Active operator

At e040 EMA, with the diagnosis redone on log_time, the condition must hold in **≥2 blocks out of 4**:
- the median of att_50 must be < 0.9;
- time_over_fluct must be ≥ 10× that of S (~1e-3).

The movement of the times counts only if |Δlog t| per channel:
- exceeds the drift due to weight decay alone (~0.12·|s|), or
- goes in the direction opposite to t = 1.

Otherwise the reading is: "operator active by initialization, not learned".

## (b) Benefit

**Against S.** The mean over the seeds of dn_logt must beat S:
- on cross-template (common support, e040) and on cross-discretization;
- by more than the spread between the seeds of S (max−min);
- with the same sign on every seed.

On the dev set, dn_logt must not worsen beyond the same spread.

**Against PointNet:**
- dn_logt ≥ PointNet ⇒ the operator is useful;
- S < dn_logt < PointNet ⇒ the fix helps DiffusionNet but does not justify the operator;
- dn_logt ≈ S ≈ S_nodiff ⇒ the scale of t is irrelevant at this size.

## (c) Invalidity

Any one of these conditions invalidates the comparison:
- non-finite losses;
- failed resume;
- reuse_factor or unique views off by more than 5% from S (from `stream_stats_rank0.jsonl`);
- evaluations on different devices across the arms;
- fewer than 3 complete seeds for S or for PointNet: then the comparison is only descriptive.

## Mixed hardware and evaluations (declaration)

**Training.**
- S, seeds 1234 and 2345: trained on A10, with TF32 on.
- dn_logt, all three seeds: trained on T4, in fp32 (the V100s are reserved for the confirmatory part A).

Across the arms GPU and arithmetic therefore change. An equal seed does not make the runs paired: the seeds must be
treated as **independent**.

**Evaluations.** All evaluations of the compared arms (S, S_nodiff, PointNet, dn_logt) are done on the same device, the
CPU, with the pipeline of `experiments/runs/massive_final/peek/bb_cpu` (dev) and `bb_ct` (cross-template). The dn_logt runs are
launched without the GPU evaluation chains of `bb_ablation.sh`.

**Reading of the times.** `experiments/diagnostics/dn_operator/logt_ck.py`:
- quantiles of t against the log-uniform initialization;
- Δlog t per channel from the first available checkpoint;
- drift from weight decay as a reference.

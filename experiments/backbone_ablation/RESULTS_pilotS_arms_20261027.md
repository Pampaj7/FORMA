# Part B, S pilot: ablated DiffusionNet arms at e040 (27 October 2026, status at 18:50 UTC)

Arms `dn_identity`, `dn_nodiff`, `dn_nograd` (frozen code `experiments/runs/backbone_ablation/code_v2`) and third seeds of S and
PointNet (`code`), EMA checkpoint epoch 40, next to the already known S, DGCNN and PointNet references. Exploratory (PLAN_v2.md
sec. 3): per-subject estimates and CIs, no verdict here.

## Chosen route

Same pipeline as the S references: `bb_ablation.sh eval <run>` (commit <commit>) with `BB_EPOCHS=040` (e040 only, not
8k-40k) and `BB_GPU=v100` (16 free V100s at launch), QoS <qos> with `--requeue`; for the trainings in progress
`BB_DEP=afterok:<training>`, and `--kill-on-invalid-dep=yes` on the whole chain. Per run:
- dev: `dev_eval.sbatch embed` (GPU: embedding and calibration c) then `score` (CPU) -> `<run>/dev_eval/score_e040.csv`;
- cross-template: `ct_ckpt.py` (CPU, calib GPU) -> `experiments/runs/evidence/backbone_ablation/ct/<run>/`;
- stability: `ivs.py --bench xdisc` (CPU, c from the monitor) -> `experiments/runs/evidence/backbone_ablation/ivs/rows/bb_<run>_e040.csv`.

Reason: it is the pipeline that produced S and S_s2345, so every DiffusionNet arm is compared with S under the same
evaluation code; the CPU pipeline (`bb_cpu`, `bb_ct`) was never validated on DiffusionNet and would have required
a CPU/GPU check on S first. Check before the rest: full chain on S_identity_s2345 (dn_identity, jobs
<job>-<job>): model built from the checkpoint, `falliti=nessuno` (failed = none), c = 0.563 (S: 0.548), numbers below.

Tables generated with `python3 experiments/backbone_ablation/arms_table.py` (rerun it when the queued chains finish);
the script reproduces the means and ranges of the `bb_cpu` report and the gaps of the `bb_ct` report (run outputs, not included) for S, DGCNN, PointNet.

## Sources per row and limits of the comparison

- S, S_s2345 and all the new arms: dev from GPU embeddings (`dev_eval`); the S references were computed on other
  GPUs (A10/T4), the new ones on V100: effect of the GPU type not measured here.
- DGCNN and PointNet seeds 1234/2345: dev from CPU embeddings (`bb_cpu`, Philox replay; CPU/GPU check on DGCNN
  max |Δρ| = 0.0042 over 24 cells) and cross from `ct_cpu.py` (`bb_ct`, sampling 0). pointnet_s3456, when it finishes,
  will have a GPU/ct_ckpt source like the DiffusionNet arms: it does not share the source of the other two PointNet seeds.
- The DiffusionNet cross (`ct_ckpt.py`) and the point cross (`ct_cpu.py`) sample differently: in `bb_ct` the second
  sampling moves the full-patch cross by up to 0.0108, of the same order as some gaps between arms.
- Stability comes from `ivs.py` for all (CPU, same procedure).

## Dev FR (form_cal, nocrop), rho [95% CI]

| Arm | Seed | Run | HIFI3D | FaceScape | FV expr. | FV neutral | Source |
|---|---|---|---|---|---|---|---|
| S (DiffusionNet) | 1234 | S | 0.7332 [0.6497, 0.8005] | 0.7321 [0.6729, 0.7810] | 0.3324 [0.2622, 0.3958] | 0.3803 [0.2989, 0.4551] | GPU (dev_eval) |
| S (DiffusionNet) | 2345 | S_s2345 | 0.7355 [0.6538, 0.7993] | 0.6953 [0.6334, 0.7483] | 0.3308 [0.2654, 0.3963] | 0.3808 [0.3075, 0.4522] | GPU (dev_eval) |
| S (DiffusionNet) | 3456 | S_s3456 | 0.7100 [0.6225, 0.7819] | 0.7240 [0.6687, 0.7756] | 0.3422 [0.2683, 0.4133] | 0.3871 [0.3041, 0.4671] | GPU (dev_eval) |
| S_identity | 1234 | S_identity | 0.7367 [0.6572, 0.8007] | 0.7373 [0.6775, 0.7930] | 0.3230 [0.2496, 0.3935] | 0.3869 [0.3097, 0.4600] | GPU (dev_eval) |
| S_identity | 2345 | S_identity_s2345 | 0.7134 [0.6281, 0.7830] | 0.7110 [0.6534, 0.7615] | 0.3554 [0.2806, 0.4210] | 0.4041 [0.3208, 0.4723] | GPU (dev_eval) |
| S_identity | 3456 | S_identity_s3456 | 0.7160 [0.6370, 0.7809] | 0.7353 [0.6779, 0.7839] | 0.3444 [0.2767, 0.4057] | 0.3923 [0.3141, 0.4634] | GPU (dev_eval) |
| S_nodiff | 1234 | S_nodiff | - | - | - | - | - |
| S_nodiff | 2345 | S_nodiff_s2345 | - | - | - | - | - |
| S_nodiff | 3456 | S_nodiff_s3456 | - | - | - | - | - |
| S_nograd | 1234 | S_nograd | 0.7256 [0.6397, 0.7925] | 0.7561 [0.6968, 0.8072] | 0.3350 [0.2616, 0.4016] | 0.3890 [0.3079, 0.4607] | GPU (dev_eval) |
| S_nograd | 2345 | S_nograd_s2345 | 0.7295 [0.6479, 0.7960] | 0.7672 [0.7105, 0.8150] | 0.3240 [0.2561, 0.3835] | 0.3791 [0.3047, 0.4490] | GPU (dev_eval) |
| DGCNN | 1234 | dgcnn | 0.7107 [0.6310, 0.7739] | 0.7170 [0.6524, 0.7736] | 0.3498 [0.2778, 0.4100] | 0.4262 [0.3453, 0.5005] | CPU (bb_cpu) |
| DGCNN | 2345 | dgcnn_s2345 | 0.7224 [0.6493, 0.7869] | 0.7184 [0.6628, 0.7707] | 0.3365 [0.2619, 0.4048] | 0.4041 [0.3137, 0.4864] | CPU (bb_cpu) |
| PointNet | 1234 | pointnet | 0.7158 [0.6395, 0.7786] | 0.7417 [0.6769, 0.7976] | 0.3463 [0.2778, 0.4103] | 0.4219 [0.3429, 0.4966] | CPU (bb_cpu) |
| PointNet | 2345 | pointnet_s2345 | 0.7131 [0.6350, 0.7753] | 0.7505 [0.6910, 0.8051] | 0.3483 [0.2845, 0.4112] | 0.4258 [0.3550, 0.4896] | CPU (bb_cpu) |
| PointNet | 3456 | pointnet_s3456 | - | - | - | - | - |

Mean over the available seeds (max-min range across seeds, not a CI):

| Arm | n seeds | HIFI3D | FaceScape | FV expr. | FV neutral |
|---|---|---|---|---|---|
| S (DiffusionNet) | 3 | 0.7263 (0.0255) | 0.7171 (0.0368) | 0.3351 (0.0114) | 0.3827 (0.0068) |
| S_identity | 3 | 0.7220 (0.0233) | 0.7279 (0.0264) | 0.3409 (0.0324) | 0.3944 (0.0172) |
| S_nograd | 2 | 0.7275 (0.0039) | 0.7617 (0.0111) | 0.3295 (0.0110) | 0.3841 (0.0100) |
| DGCNN | 2 | 0.7165 (0.0117) | 0.7177 (0.0015) | 0.3431 (0.0133) | 0.4152 (0.0221) |
| PointNet | 2 | 0.7145 (0.0027) | 0.7461 (0.0087) | 0.3473 (0.0020) | 0.4238 (0.0039) |

## Stability across discretizations (xdisc rs_spearman)

| Arm | Seed | Run | dF HIFI3D | dF FaceScape | dP HIFI3D | dP FaceScape | Source |
|---|---|---|---|---|---|---|---|
| S (DiffusionNet) | 1234 | S | 0.9809 [0.9772, 0.9851] | 0.9555 [0.9473, 0.9602] | 0.9854 [0.9837, 0.9874] | 0.9687 [0.9634, 0.9725] | CPU (ivs.py) |
| S (DiffusionNet) | 2345 | S_s2345 | 0.9825 [0.9765, 0.9848] | 0.9429 [0.9366, 0.9473] | 0.9734 [0.9689, 0.9756] | 0.9494 [0.9422, 0.9577] | CPU (ivs.py) |
| S (DiffusionNet) | 3456 | S_s3456 | 0.9793 [0.9755, 0.9830] | 0.9482 [0.9436, 0.9539] | 0.9775 [0.9742, 0.9825] | 0.9629 [0.9570, 0.9668] | CPU (ivs.py) |
| S_identity | 1234 | S_identity | 0.9813 [0.9791, 0.9845] | 0.9583 [0.9544, 0.9627] | 0.9891 [0.9875, 0.9905] | 0.9778 [0.9725, 0.9800] | CPU (ivs.py) |
| S_identity | 2345 | S_identity_s2345 | 0.9816 [0.9792, 0.9860] | 0.9396 [0.9308, 0.9449] | 0.9776 [0.9741, 0.9801] | 0.9463 [0.9392, 0.9564] | CPU (ivs.py) |
| S_identity | 3456 | S_identity_s3456 | 0.9821 [0.9725, 0.9843] | 0.9367 [0.9261, 0.9429] | 0.9825 [0.9794, 0.9850] | 0.9571 [0.9447, 0.9623] | CPU (ivs.py) |
| S_nodiff | 1234 | S_nodiff | 0.9871 [0.9844, 0.9900] | 0.9477 [0.9406, 0.9530] | 0.9853 [0.9838, 0.9874] | 0.9545 [0.9469, 0.9597] | CPU (ivs.py) |
| S_nodiff | 2345 | S_nodiff_s2345 | - | - | - | - | - |
| S_nodiff | 3456 | S_nodiff_s3456 | - | - | - | - | - |
| S_nograd | 1234 | S_nograd | 0.9845 [0.9820, 0.9891] | 0.9756 [0.9719, 0.9777] | 0.9938 [0.9933, 0.9943] | 0.9899 [0.9884, 0.9904] | CPU (ivs.py) |
| S_nograd | 2345 | S_nograd_s2345 | 0.9806 [0.9783, 0.9834] | 0.9746 [0.9710, 0.9773] | 0.9918 [0.9912, 0.9928] | 0.9851 [0.9827, 0.9866] | CPU (ivs.py) |
| DGCNN | 1234 | dgcnn | 0.9744 [0.9674, 0.9793] | 0.9519 [0.9456, 0.9589] | 0.9731 [0.9677, 0.9764] | 0.9613 [0.9577, 0.9686] | CPU (ivs.py) |
| DGCNN | 2345 | dgcnn_s2345 | 0.9708 [0.9616, 0.9785] | 0.9370 [0.9270, 0.9483] | 0.9691 [0.9657, 0.9720] | 0.9568 [0.9499, 0.9595] | CPU (ivs.py) |
| PointNet | 1234 | pointnet | 0.9766 [0.9719, 0.9834] | 0.9623 [0.9571, 0.9652] | 0.9768 [0.9745, 0.9787] | 0.9696 [0.9647, 0.9726] | CPU (ivs.py) |
| PointNet | 2345 | pointnet_s2345 | 0.9819 [0.9777, 0.9851] | 0.9624 [0.9583, 0.9689] | 0.9718 [0.9694, 0.9749] | 0.9631 [0.9586, 0.9674] | CPU (ivs.py) |
| PointNet | 3456 | pointnet_s3456 | - | - | - | - | - |

Mean over the available seeds (max-min range across seeds, not a CI):

| Arm | n seeds | dF HIFI3D | dF FaceScape | dP HIFI3D | dP FaceScape |
|---|---|---|---|---|---|
| S (DiffusionNet) | 3 | 0.9809 (0.0032) | 0.9489 (0.0126) | 0.9788 (0.0120) | 0.9603 (0.0193) |
| S_identity | 3 | 0.9817 (0.0008) | 0.9449 (0.0215) | 0.9831 (0.0116) | 0.9604 (0.0314) |
| S_nodiff | 1 | 0.9871 (0.0000) | 0.9477 (0.0000) | 0.9853 (0.0000) | 0.9545 (0.0000) |
| S_nograd | 2 | 0.9826 (0.0039) | 0.9751 (0.0010) | 0.9928 (0.0020) | 0.9875 (0.0048) |
| DGCNN | 2 | 0.9726 (0.0036) | 0.9445 (0.0149) | 0.9711 (0.0039) | 0.9591 (0.0044) |
| PointNet | 2 | 0.9793 (0.0054) | 0.9624 (0.0001) | 0.9743 (0.0049) | 0.9664 (0.0065) |

## Cross-template, full patch: cross FR correlation (dF cal.)

| Arm | Seed | Run | HIFI3D | FaceScape | FaceVerse | Source |
|---|---|---|---|---|---|---|
| S (DiffusionNet) | 1234 | S | 0.2776 [0.2130, 0.3345] | 0.1432 [0.1140, 0.1761] | 0.1730 [0.1366, 0.2096] | CPU (ct_ckpt.py, calib GPU) |
| S (DiffusionNet) | 2345 | S_s2345 | 0.2656 [0.2041, 0.3197] | 0.1258 [0.1005, 0.1559] | 0.1604 [0.1273, 0.1940] | CPU (ct_ckpt.py, calib GPU) |
| S (DiffusionNet) | 3456 | S_s3456 | 0.2400 [0.1809, 0.2929] | 0.1164 [0.0911, 0.1461] | 0.1581 [0.1239, 0.1938] | CPU (ct_ckpt.py, calib GPU) |
| S_identity | 1234 | S_identity | 0.2640 [0.2031, 0.3176] | 0.1337 [0.1078, 0.1645] | 0.1418 [0.1104, 0.1761] | CPU (ct_ckpt.py, calib GPU) |
| S_identity | 2345 | S_identity_s2345 | 0.2568 [0.2001, 0.3068] | 0.1486 [0.1217, 0.1808] | 0.1519 [0.1195, 0.1840] | CPU (ct_ckpt.py, calib GPU) |
| S_identity | 3456 | S_identity_s3456 | 0.2451 [0.1880, 0.2946] | 0.1483 [0.1205, 0.1826] | 0.1456 [0.1167, 0.1764] | CPU (ct_ckpt.py, calib GPU) |
| S_nodiff | 1234 | S_nodiff | - | - | - | - |
| S_nodiff | 2345 | S_nodiff_s2345 | - | - | - | - |
| S_nodiff | 3456 | S_nodiff_s3456 | - | - | - | - |
| S_nograd | 1234 | S_nograd | 0.2961 [0.2276, 0.3568] | 0.1815 [0.1464, 0.2208] | 0.1996 [0.1645, 0.2372] | CPU (ct_ckpt.py, calib GPU) |
| S_nograd | 2345 | S_nograd_s2345 | 0.2413 [0.1858, 0.2906] | 0.1238 [0.0968, 0.1554] | 0.1512 [0.1183, 0.1859] | CPU (ct_ckpt.py, calib GPU) |
| DGCNN | 1234 | dgcnn | 0.2691 [0.2069, 0.3222] | 0.1622 [0.1321, 0.1981] | 0.1503 [0.1187, 0.1837] | CPU (bb_ct, ct_cpu.py) |
| DGCNN | 2345 | dgcnn_s2345 | 0.2668 [0.2069, 0.3174] | 0.1535 [0.1246, 0.1870] | 0.1424 [0.1112, 0.1752] | CPU (bb_ct, ct_cpu.py) |
| PointNet | 1234 | pointnet | 0.3154 [0.2468, 0.3770] | 0.1888 [0.1531, 0.2284] | 0.1790 [0.1469, 0.2126] | CPU (bb_ct, ct_cpu.py) |
| PointNet | 2345 | pointnet_s2345 | 0.3035 [0.2369, 0.3627] | 0.1768 [0.1440, 0.2133] | 0.1775 [0.1422, 0.2155] | CPU (bb_ct, ct_cpu.py) |
| PointNet | 3456 | pointnet_s3456 | - | - | - | - |

Mean over the available seeds (max-min range across seeds, not a CI):

| Arm | n seeds | HIFI3D | FaceScape | FaceVerse |
|---|---|---|---|---|
| S (DiffusionNet) | 3 | 0.2611 (0.0376) | 0.1285 (0.0268) | 0.1639 (0.0149) |
| S_identity | 3 | 0.2553 (0.0189) | 0.1435 (0.0149) | 0.1464 (0.0100) |
| S_nograd | 2 | 0.2687 (0.0548) | 0.1526 (0.0577) | 0.1754 (0.0484) |
| DGCNN | 2 | 0.2679 (0.0023) | 0.1578 (0.0087) | 0.1464 (0.0079) |
| PointNet | 2 | 0.3095 (0.0119) | 0.1828 (0.0120) | 0.1783 (0.0015) |

## Status of the evaluations (18:50 UTC)

| Run | Training | Chain (embed, score, ct, ivs) | Status |
|---|---|---|---|
| S_identity_s2345 | <job> COMPLETED | <job>, <job>, <job>, <job> | complete (trial) |
| S_identity_s3456 | <job> COMPLETED | <job>, <job>, <job>, <job> | complete |
| S_nograd | <job> COMPLETED | <job>, <job>, <job>, <job> | complete |
| S_identity | <job> COMPLETED 12:03 UTC | <job>, <job>, <job>, <job> | complete |
| S_nograd_s2345 | <job> COMPLETED 12:43 UTC | <job>, <job>, <job>, <job> | complete |
| S_s3456 | <job> COMPLETED 15:45 UTC | <job>, <job>, <job>, <job> | complete |
| S_nodiff | <job> COMPLETED 18:32 UTC | <job>, <job>, <job>, <job> | ivs done; embed running |
| S_nodiff_s2345 | <job> running (e036 at 18:30 UTC) | <job>, <job>, <job>, <job> | queued, afterok; training ends ~23:00 UTC |
| S_nodiff_s3456 | <job> running (e036 at 18:45 UTC) | <job>, <job>, <job>, <job> | queued, afterok; training ends ~23:00 UTC |
| pointnet_s3456 | <job> running (e036 at 17:37 UTC) | <job>, <job>, <job>, <job> | queued, afterok; training ends ~20:00 UTC |

Measured durations: embed 24-54 min on V100, score 6-9 min, ct 8-34 min, ivs 3-6 min. The training end estimates come from
the pace of the last checkpoints. If a training ends FAILED even with epoch040 written (the ring cleanup has already done
so, smoke <job>), the afterok chain leaves the queue: it must be relaunched by hand with
`BB_GPU=v100 BB_EPOCHS=040 experiments/backbone_ablation/bb_ablation.sh eval <run>`.

S_nograd_s3456 and dgcnn_s3456 are not in the table: trainings cancelled on 26 October, no e040.

## Queue cleanup (27 October, 09:00 UTC)

Cancelled 54 jobs (reference: `design notes (not included)`):
- 14 with a dependency that can never be satisfied (afterok on failed embeds): <job>, <job>, <job>, <job>, <job>, <job>
  (xtab_ext), <job>, <job> (pointnet_pure_s2345), <job>, <job> (pointnet_pure_s3456), <job>, <job>
  (dgcnn_pure_s3456), <job>, <job> (S_nograd_s3456);
- 40 from the old chains of the arms evaluated here (embed in hold, 5 epochs, afterany, ivs 8k-40k), replaced by the
  chains above: <job>-<job> (S_nodiff), <job>-96 (S_nodiff_s2345), <job>-701 (S_nodiff_s3456), <job>-06
  (S_identity), <job>-11 (S_identity_s2345), <job>-16 (S_identity_s3456), <job>-21 (S_nograd), <job>-26
  (S_nograd_s2345), <job>-36 (S_s3456), <job>-46 (pointnet_s3456).

Left in the queue, outside this task: <job>-<job> (xtab_p050, embed in Priority, will start on its own) and the chains
in hold without dependency of pointnet_pure (<job>-61), dgcnn_pure (<job>-76), dgcnn_pure_s2345 (<job>-81),
dgcnn_s3456 (<job>-41): the trainings were cancelled and there is no epoch040, so if released they would fail.

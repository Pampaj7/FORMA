# Arm S_logt (`--backbone dn_logt`): outcome according to the preregistration (27-28 October 2026)

Criterion: `experiments/backbone_ablation/PREREG_S_logt.md` (commit <commit>, before the launch). Code of the runs: <commit>, frozen
copy `experiments/runs/backbone_ablation/code_logt`. Training on T4 in fp32: S_logt <job> (<host>), S_logt_s2345
<job> (<host>), S_logt_s3456 <job> (<host>, preempted and resumed on <host>), all COMPLETED at
40,000 steps. EMA checkpoint epoch 40.

## Verdict

- **(a) Operator active: YES, and the times moved beyond the weight-decay drift.** 4 blocks out of 4 for every seed
  (threshold: 2 out of 4): median att_50 between 0.47 and 0.71 (< 0.9), time_over_fluct from 46 to 200 times that of S
  (threshold 10x). Valid movement in 76-92% of the channels per block, almost all through the first clause
  (|Δlog t| > 0.12·|s| in 59-91% of the channels); the second (moving away from t = 1) concerns only 8-22% of the
  channels: the times tighten towards t ~ 1 (p10 from ~0.2 to ~0.45; p90 decreasing in 11 blocks out of 12).
- **(b) Benefit vs S: NO.** No cross-template column (common support) nor cross-discretization column
  satisfies the rule. On the common support dn_logt is below S on all three sources and on every seed (FaceScape
  -0.082, beyond the spread of S, 0.030). On dev it worsens beyond the spread of S on FaceVerse neutral (-0.020 vs
  0.007); on the other three domains it stays within the spread (HIFI3D +0.020).
- **Vs PointNet:** none of the three prespecified readings applies: on cross-template it is dn_logt < S <= PointNet
  (the fix does not help DiffusionNet). The reading "dn_logt ≈ S ≈ S_nodiff" cannot be evaluated: S_nodiff has one
  complete seed out of three.
- **(c) Invalidity:** finite losses, successful resume, reuse and unique views within 5% of S, 3 complete seeds for S
  and PointNet. **But the condition "evaluations on different devices across arms" is satisfied literally** (section
  Deviations): per the prereg the comparison is therefore formally invalid and must be read as descriptive. The two
  families of rule (b) vs S, cross-template and cross-discretization, are computed on CPU with the same script for S
  and dn_logt; only the calibration c changes, which comes from the GPU embedding.

Reading: the change of parametrization makes the diffusion operator active (it was inert in S), but at this size
(40k steps) it brings no measurable benefit and worsens the common-support cross-template.

## (a) Operator at e040 EMA (`experiments/diagnostics/dn_operator/logt_op.py`)

Same 10 dev meshes as `diag.py` (5 HIFI3D + 5 FaceScape; files identical to those of
`experiments/runs/evidence/dn_operator/S/forward_stats.csv`, checked), medians per block. time_over_fluct of S per
block: 0.00034, 0.00113, 0.00167, 0.00133. Outputs: `experiments/runs/evidence/dn_operator/<run>/op.json`.

| Seed | Block 0 att_50 / ToF xS | Block 1 | Block 2 | Block 3 | Active blocks |
|---|---|---|---|---|---|
| 1234 | 0.650 / 156x | 0.530 / 108x | 0.706 / 46x | 0.596 / 79x | 4/4 |
| 2345 | 0.696 / 200x | 0.578 / 79x | 0.684 / 59x | 0.713 / 64x | 4/4 |
| 3456 | 0.662 / 198x | 0.681 / 67x | 0.714 / 61x | 0.473 / 88x | 4/4 |

## Learned times (`experiments/diagnostics/dn_operator/logt_ck.py`, --ema)

From the first available checkpoint (epoch004_ema, 4,000 steps after initialization) to epoch040_ema.
Log-uniform initialization [0.1, 20]: t p10/p50/p90 = 0.17 / 1.41 / 11.77. Complete outputs (EMA and non-EMA):
`experiments/runs/evidence/dn_operator/<run>/logt_ck{,_ema}.txt`. The non-EMA gives the same fractions within 0.04.

| Seed | Block | t p10/p50/p90 e004 | t p10/p50/p90 e040 | median abs Δlog t | beyond wd drift | away from t = 1 | valid movement |
|---|---|---|---|---|---|---|---|
| 1234 | 0 | 0.21 / 1.40 / 10.0 | 0.47 / 1.13 / 6.41 | 0.32 | 0.91 | 0.08 | 0.92 |
| 1234 | 1 | 0.24 / 1.99 / 14.0 | 0.43 / 1.62 / 12.6 | 0.18 | 0.65 | 0.16 | 0.77 |
| 1234 | 2 | 0.18 / 0.88 / 8.16 | 0.41 / 0.91 / 7.00 | 0.25 | 0.82 | 0.11 | 0.88 |
| 1234 | 3 | 0.18 / 1.61 / 12.8 | 0.42 / 1.38 / 12.1 | 0.19 | 0.66 | 0.16 | 0.77 |
| 2345 | 0 | 0.22 / 1.00 / 14.1 | 0.47 / 0.96 / 10.4 | 0.28 | 0.77 | 0.12 | 0.81 |
| 2345 | 1 | 0.25 / 1.95 / 12.1 | 0.46 / 1.43 / 10.3 | 0.25 | 0.72 | 0.17 | 0.84 |
| 2345 | 2 | 0.25 / 1.21 / 12.7 | 0.46 / 0.99 / 10.5 | 0.24 | 0.73 | 0.22 | 0.86 |
| 2345 | 3 | 0.20 / 0.89 / 7.97 | 0.41 / 0.90 / 7.34 | 0.19 | 0.73 | 0.21 | 0.87 |
| 3456 | 0 | 0.20 / 1.35 / 12.4 | 0.45 / 1.09 / 9.16 | 0.30 | 0.81 | 0.08 | 0.84 |
| 3456 | 1 | 0.23 / 1.17 / 10.3 | 0.45 / 1.02 / 7.71 | 0.27 | 0.84 | 0.11 | 0.89 |
| 3456 | 2 | 0.19 / 0.98 / 10.9 | 0.38 / 0.88 / 11.4 | 0.18 | 0.64 | 0.22 | 0.77 |
| 3456 | 3 | 0.24 / 2.25 / 11.5 | 0.44 / 1.97 / 10.1 | 0.15 | 0.59 | 0.19 | 0.76 |

Fractions of channels. "Valid movement" = beyond the drift from weight decay alone or away from t = 1 (definition of
`logt_ck.py`). The reference drift (0.12·|s|) is that of the criterion; weight decay pulls s towards 0, i.e. t
towards 1, in the same direction in which most channels move: for those channels the prereg counts the
movement only by its magnitude.

## (b) Rule vs S (`python3 experiments/backbone_ablation/logt_rule.py`)

Independent seeds (prereg). Per column: d = mean dn_logt - mean S; passes if d > spread of S (max-min) and every
dn_logt seed lies above the mean of S. Dev: passes if the drop does not exceed the spread of S.

| Family | Column | dn_logt | S | spread S | d | seed - mean S | Outcome | PointNet |
|---|---|---|---|---|---|---|---|---|
| common cross | HIFI3D | 0.7738 | 0.8054 | 0.0165 | -0.0315 | -0.071 / -0.023 / -0.001 | no | 0.8085 |
| common cross | FaceScape | 0.7018 | 0.7836 | 0.0295 | -0.0819 | -0.129 / -0.051 / -0.067 | no | 0.7962 |
| common cross | FaceVerse | 0.4074 | 0.4390 | 0.0555 | -0.0316 | -0.035 / -0.028 / -0.033 | no | 0.4404 |
| xdisc | dF HIFI3D | 0.9823 | 0.9809 | 0.0032 | +0.0014 | +0.004 / +0.001 / -0.001 | no | 0.9781 |
| xdisc | dF FaceScape | 0.9336 | 0.9489 | 0.0126 | -0.0153 | -0.026 / +0.000 / -0.020 | no | 0.9591 |
| xdisc | dP HIFI3D | 0.9874 | 0.9788 | 0.0120 | +0.0087 | +0.010 / +0.008 / +0.008 | no (d < spread) | 0.9743 |
| xdisc | dP FaceScape | 0.9544 | 0.9603 | 0.0193 | -0.0059 | -0.020 / +0.005 / -0.003 | no | 0.9659 |
| dev | HIFI3D | 0.7467 | 0.7263 | 0.0255 | +0.0204 | | within | 0.7109 |
| dev | FaceScape | 0.7095 | 0.7171 | 0.0368 | -0.0077 | | within | 0.7423 |
| dev | FV expr. | 0.3260 | 0.3351 | 0.0114 | -0.0091 | | within | 0.3504 |
| dev | FV neutral | 0.3627 | 0.3827 | 0.0068 | -0.0200 | | **worsens beyond** | 0.4223 |

Whole patch (not in the rule, for completeness): dn_logt 0.2345 / 0.1281 / 0.1391 vs S 0.2611 / 0.1285 / 0.1639.

## (c) Validity checks

- Non-finite losses: 0 on all three seeds (`steps.jsonl`, 4,001-4,002 lines).
- Resume: S_logt_s3456 resumed from `last.pth` at step 26,964 (epoch 27, batch 964; `node0/train.log`), continuous
  steps up to 40,000 with no gaps or duplicates.
- Data flow (`stream_stats_rank0.jsonl`, sum over all lines): final reuse_factor 3.925 / 3.932 / 3.929
  vs S 3.898 / 3.910 / 3.924 (maximum difference +0.9%); unique views per use 0.2548 / 0.2543 / 0.2543 vs
  0.2573 / 0.2562 / 0.2547 (maximum difference -1.2%). Within 5%.
- Complete seeds: S 3, PointNet 3 (pointnet_s3456 evaluated today), dn_logt 3.
- Evaluations: complete chains, `falliti=nessuno` in the three embeds; c = 0.518 / 0.534 / 0.515 (S: 0.548).

## Per-seed table (from `python3 experiments/backbone_ablation/arms_table.py`, rows S, S_logt, PointNet)


### Dev FR (form_cal, nocrop), rho [95% CI]

| Arm | Seed | Run | HIFI3D | FaceScape | FV expr. | FV neutral | Source |
|---|---|---|---|---|---|---|---|
| S (DiffusionNet) | 1234 | S | 0.7332 [0.6497, 0.8005] | 0.7321 [0.6729, 0.7810] | 0.3324 [0.2622, 0.3958] | 0.3803 [0.2989, 0.4551] | GPU (dev_eval) |
| S (DiffusionNet) | 2345 | S_s2345 | 0.7355 [0.6538, 0.7993] | 0.6953 [0.6334, 0.7483] | 0.3308 [0.2654, 0.3963] | 0.3808 [0.3075, 0.4522] | GPU (dev_eval) |
| S (DiffusionNet) | 3456 | S_s3456 | 0.7100 [0.6225, 0.7819] | 0.7240 [0.6687, 0.7756] | 0.3422 [0.2683, 0.4133] | 0.3871 [0.3041, 0.4671] | GPU (dev_eval) |
| S_logt | 1234 | S_logt | 0.7413 [0.6600, 0.8102] | 0.7196 [0.6659, 0.7644] | 0.3318 [0.2605, 0.3985] | 0.3613 [0.2782, 0.4354] | GPU (dev_eval) |
| S_logt | 2345 | S_logt_s2345 | 0.7603 [0.6857, 0.8218] | 0.7281 [0.6729, 0.7771] | 0.3249 [0.2519, 0.3877] | 0.3547 [0.2753, 0.4277] | GPU (dev_eval) |
| S_logt | 3456 | S_logt_s3456 | 0.7384 [0.6636, 0.8034] | 0.6807 [0.6226, 0.7345] | 0.3215 [0.2490, 0.3874] | 0.3720 [0.2914, 0.4446] | GPU (dev_eval) |
| PointNet | 1234 | pointnet | 0.7158 [0.6395, 0.7786] | 0.7417 [0.6769, 0.7976] | 0.3463 [0.2778, 0.4103] | 0.4219 [0.3429, 0.4966] | CPU (bb_cpu) |
| PointNet | 2345 | pointnet_s2345 | 0.7131 [0.6350, 0.7753] | 0.7505 [0.6910, 0.8051] | 0.3483 [0.2845, 0.4112] | 0.4258 [0.3550, 0.4896] | CPU (bb_cpu) |
| PointNet | 3456 | pointnet_s3456 | 0.7037 [0.6317, 0.7617] | 0.7346 [0.6681, 0.7886] | 0.3567 [0.2948, 0.4146] | 0.4191 [0.3473, 0.4891] | GPU (dev_eval) |

Mean across seeds (max-min range, not a CI):

| Arm | n seeds | HIFI3D | FaceScape | FV expr. | FV neutral |
|---|---|---|---|---|---|
| S (DiffusionNet) | 3 | 0.7263 (0.0255) | 0.7171 (0.0368) | 0.3351 (0.0114) | 0.3827 (0.0068) |
| S_logt | 3 | 0.7467 (0.0218) | 0.7095 (0.0474) | 0.3260 (0.0103) | 0.3627 (0.0173) |
| PointNet | 3 | 0.7109 (0.0121) | 0.7423 (0.0159) | 0.3504 (0.0104) | 0.4223 (0.0066) |

### Stability across discretizations (xdisc rs_spearman)

| Arm | Seed | Run | dF HIFI3D | dF FaceScape | dP HIFI3D | dP FaceScape | Source |
|---|---|---|---|---|---|---|---|
| S (DiffusionNet) | 1234 | S | 0.9809 [0.9772, 0.9851] | 0.9555 [0.9473, 0.9602] | 0.9854 [0.9837, 0.9874] | 0.9687 [0.9634, 0.9725] | CPU (ivs.py) |
| S (DiffusionNet) | 2345 | S_s2345 | 0.9825 [0.9765, 0.9848] | 0.9429 [0.9366, 0.9473] | 0.9734 [0.9689, 0.9756] | 0.9494 [0.9422, 0.9577] | CPU (ivs.py) |
| S (DiffusionNet) | 3456 | S_s3456 | 0.9793 [0.9755, 0.9830] | 0.9482 [0.9436, 0.9539] | 0.9775 [0.9742, 0.9825] | 0.9629 [0.9570, 0.9668] | CPU (ivs.py) |
| S_logt | 1234 | S_logt | 0.9850 [0.9811, 0.9894] | 0.9229 [0.9115, 0.9359] | 0.9890 [0.9874, 0.9903] | 0.9408 [0.9311, 0.9506] | CPU (ivs.py) |
| S_logt | 2345 | S_logt_s2345 | 0.9820 [0.9799, 0.9846] | 0.9490 [0.9443, 0.9524] | 0.9864 [0.9849, 0.9885] | 0.9648 [0.9605, 0.9700] | CPU (ivs.py) |
| S_logt | 3456 | S_logt_s3456 | 0.9799 [0.9767, 0.9837] | 0.9289 [0.9204, 0.9378] | 0.9868 [0.9856, 0.9883] | 0.9577 [0.9524, 0.9610] | CPU (ivs.py) |
| PointNet | 1234 | pointnet | 0.9766 [0.9719, 0.9834] | 0.9623 [0.9571, 0.9652] | 0.9768 [0.9745, 0.9787] | 0.9696 [0.9647, 0.9726] | CPU (ivs.py) |
| PointNet | 2345 | pointnet_s2345 | 0.9819 [0.9777, 0.9851] | 0.9624 [0.9583, 0.9689] | 0.9718 [0.9694, 0.9749] | 0.9631 [0.9586, 0.9674] | CPU (ivs.py) |
| PointNet | 3456 | pointnet_s3456 | 0.9758 [0.9669, 0.9819] | 0.9527 [0.9459, 0.9599] | 0.9744 [0.9707, 0.9769] | 0.9651 [0.9616, 0.9684] | CPU (ivs.py) |

Mean across seeds (max-min range, not a CI):

| Arm | n seeds | dF HIFI3D | dF FaceScape | dP HIFI3D | dP FaceScape |
|---|---|---|---|---|---|
| S (DiffusionNet) | 3 | 0.9809 (0.0032) | 0.9489 (0.0126) | 0.9788 (0.0120) | 0.9603 (0.0193) |
| S_logt | 3 | 0.9823 (0.0051) | 0.9336 (0.0261) | 0.9874 (0.0026) | 0.9544 (0.0240) |
| PointNet | 3 | 0.9781 (0.0062) | 0.9591 (0.0096) | 0.9743 (0.0049) | 0.9659 (0.0065) |

### Cross-template, whole patch: cross FR correlation (dF cal.)

| Arm | Seed | Run | HIFI3D | FaceScape | FaceVerse | Source |
|---|---|---|---|---|---|---|
| S (DiffusionNet) | 1234 | S | 0.2776 [0.2130, 0.3345] | 0.1432 [0.1140, 0.1761] | 0.1730 [0.1366, 0.2096] | CPU (ct_ckpt.py, GPU calib) |
| S (DiffusionNet) | 2345 | S_s2345 | 0.2656 [0.2041, 0.3197] | 0.1258 [0.1005, 0.1559] | 0.1604 [0.1273, 0.1940] | CPU (ct_ckpt.py, GPU calib) |
| S (DiffusionNet) | 3456 | S_s3456 | 0.2400 [0.1809, 0.2929] | 0.1164 [0.0911, 0.1461] | 0.1581 [0.1239, 0.1938] | CPU (ct_ckpt.py, GPU calib) |
| S_logt | 1234 | S_logt | 0.2189 [0.1672, 0.2632] | 0.1362 [0.1083, 0.1671] | 0.1327 [0.1014, 0.1664] | CPU (ct_ckpt.py, GPU calib) |
| S_logt | 2345 | S_logt_s2345 | 0.2609 [0.2026, 0.3134] | 0.1379 [0.1106, 0.1694] | 0.1435 [0.1141, 0.1766] | CPU (ct_ckpt.py, GPU calib) |
| S_logt | 3456 | S_logt_s3456 | 0.2236 [0.1724, 0.2701] | 0.1103 [0.0861, 0.1376] | 0.1412 [0.1074, 0.1757] | CPU (ct_ckpt.py, GPU calib) |
| PointNet | 1234 | pointnet | 0.3154 [0.2468, 0.3770] | 0.1888 [0.1531, 0.2284] | 0.1790 [0.1469, 0.2126] | CPU (bb_ct, ct_cpu.py) |
| PointNet | 2345 | pointnet_s2345 | 0.3035 [0.2369, 0.3627] | 0.1768 [0.1440, 0.2133] | 0.1775 [0.1422, 0.2155] | CPU (bb_ct, ct_cpu.py) |
| PointNet | 3456 | pointnet_s3456 | 0.2731 [0.2131, 0.3276] | 0.1605 [0.1294, 0.1969] | 0.1711 [0.1416, 0.2036] | CPU (ct_ckpt.py, GPU calib) |

Mean across seeds (max-min range, not a CI):

| Arm | n seeds | HIFI3D | FaceScape | FaceVerse |
|---|---|---|---|---|
| S (DiffusionNet) | 3 | 0.2611 (0.0376) | 0.1285 (0.0268) | 0.1639 (0.0149) |
| S_logt | 3 | 0.2345 (0.0420) | 0.1281 (0.0276) | 0.1391 (0.0108) |
| PointNet | 3 | 0.2973 (0.0424) | 0.1754 (0.0283) | 0.1759 (0.0079) |

### Cross-template, common support: cross FR correlation (dF cal.)

| Arm | Seed | Run | HIFI3D | FaceScape | FaceVerse | Source |
|---|---|---|---|---|---|---|
| S (DiffusionNet) | 1234 | S | 0.8139 [0.7517, 0.8630] | 0.8010 [0.7559, 0.8400] | 0.4712 [0.3993, 0.5360] | CPU (ct_ckpt.py, GPU calib) |
| S (DiffusionNet) | 2345 | S_s2345 | 0.7974 [0.7339, 0.8487] | 0.7782 [0.7257, 0.8206] | 0.4299 [0.3478, 0.5074] | CPU (ct_ckpt.py, GPU calib) |
| S (DiffusionNet) | 3456 | S_s3456 | 0.8047 [0.7459, 0.8549] | 0.7716 [0.7213, 0.8152] | 0.4157 [0.3246, 0.4976] | CPU (ct_ckpt.py, GPU calib) |
| S_logt | 1234 | S_logt | 0.7342 [0.6698, 0.7887] | 0.6551 [0.5980, 0.7059] | 0.4042 [0.3311, 0.4765] | CPU (ct_ckpt.py, GPU calib) |
| S_logt | 2345 | S_logt_s2345 | 0.7825 [0.7211, 0.8325] | 0.7331 [0.6831, 0.7790] | 0.4115 [0.3310, 0.4863] | CPU (ct_ckpt.py, GPU calib) |
| S_logt | 3456 | S_logt_s3456 | 0.8047 [0.7409, 0.8557] | 0.7170 [0.6677, 0.7614] | 0.4065 [0.3247, 0.4852] | CPU (ct_ckpt.py, GPU calib) |
| PointNet | 1234 | pointnet | 0.8136 [0.7485, 0.8626] | 0.8029 [0.7519, 0.8426] | 0.4604 [0.3833, 0.5294] | CPU (bb_ct, ct_cpu.py) |
| PointNet | 2345 | pointnet_s2345 | 0.8091 [0.7417, 0.8609] | 0.7899 [0.7387, 0.8313] | 0.4257 [0.3361, 0.4994] | CPU (bb_ct, ct_cpu.py) |
| PointNet | 3456 | pointnet_s3456 | 0.8028 [0.7432, 0.8504] | 0.7957 [0.7451, 0.8361] | 0.4352 [0.3603, 0.5071] | CPU (ct_ckpt.py, GPU calib) |

Mean across seeds (max-min range, not a CI):

| Arm | n seeds | HIFI3D | FaceScape | FaceVerse |
|---|---|---|---|---|
| S (DiffusionNet) | 3 | 0.8054 (0.0165) | 0.7836 (0.0295) | 0.4390 (0.0555) |
| S_logt | 3 | 0.7738 (0.0706) | 0.7018 (0.0780) | 0.4074 (0.0073) |
| PointNet | 3 | 0.8085 (0.0109) | 0.7962 (0.0130) | 0.4404 (0.0346) |

## Deviations from the prereg

1. **Evaluation pipeline.** The prereg declared evaluations on CPU (`bb_cpu`, `bb_ct`) and no GPU chains of
   `bb_ablation.sh` for dn_logt. On the indication the same chain as S and the other pilot arms was used
   (`BB_GPU=v100 BB_EPOCHS=040 bb_ablation.sh eval`, commit <commit>; reasons in `RESULTS_pilotS_arms_20261027.md`):
   the CPU pipeline was never validated on DiffusionNet. Consequence on the device:
   - dev: GPU embedding, but S seeds 1234/2345 on other GPUs, S_s3456 and dn_logt on V100, PointNet seeds 1-2 on CPU
     and seed 3 on V100;
   - cross-template and xdisc: CPU for all (ct_ckpt.py for S and dn_logt, ct_cpu.py for PointNet seeds 1-2), with c
     from the GPU dev for ct_ckpt.
   Literally, condition (c) "evaluations on different devices across arms" is satisfied, and the comparison is
   descriptive. Order of magnitude of the device effect measured elsewhere: DGCNN CPU vs GPU max |Δρ| = 0.0042 over 24
   cells; the gaps on the common support (from -0.03 to -0.08) are larger.
2. **Diagnosis (a).** "The diagnosis redone on log_time" is `logt_op.py` (new, commit <commit>): only the forward
   statistics of `diag.py` on the same meshes, with t = exp(log_time). Variants, gradients and Adam state of `diag.py`
   were not redone.
3. **Operationalization of (b)**, not written in the prereg: per column, "same sign on every seed" read as every
   dn_logt seed above the mean of S (unpaired seeds); "beating S on cross-template and cross-discretization" read
   as all the columns of the two families. With any looser reading the outcome does not change: no column
   passes.
4. **First checkpoint for Δlog t:** epoch004 (4,000 steps after initialization), not the initialization.

## Jobs

Evaluation chains (embed, score, cross-template, xdisc): S_logt <job>-<job>, S_logt_s2345 <job>-<job>
(afterok <job>), S_logt_s3456 <job>-<job> (afterok <job>), all COMPLETED. CPU diagnosis: <job>, <job>,
<job>.

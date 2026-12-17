# v1 trial of the point backbone (August 2026): numbers and sources

Survey for the supplementary. No new number: everything from files and commits already in the repo.

## Design

- **Point arm** `pot_point`: `PointEncoder` of `v2_work/pointnet/model_point.py` (DGCNN-like kNN EdgeConv, 3 layers
  w/2, w/2, w with BatchNorm, k = 20; 2048 VERTICES drawn without replacement with probability proportional to the mass;
  mean + max; no operator). Launch `v2_work/pointnet/launch_point.sh` (`train_fast.py --point-backbone
  --point-samples 2048 --point-knn 20`, width 128).
- **Reference** `pot_plain`: DiffusionNet xyz_dn 128 x 4, same data folder (`datasets/REMESH/npz_data_topo_500_withops`,
  the frozen v1 REMESH set), same GT (`normalized_matrix_distances.npz`, the v1 GT), same losses and weights, same
  augmentation, 60 epochs, seed 1234, same selection rule (`best_by_xtopo_mesh_clean`).
- **Capacity control** `pt_wide`: the same `PointEncoder` at width 256.
- **Evaluation**: `v2_work/potential/eval_by_topology.py --use-eval-split --n-subjects 100` (`_eval_point.sh`,
  `_eval_ptwide.sh`): Spearman between model distances and the v1 GT on 100 held-out subjects, per group of pairs of
  different topologies (crop 49,500 pairs, noisy 39,600, resample 59,400, all 148,500).

## Numbers (Spearman with the v1 GT, 100 held-out subjects, one seed)

| arm | parameters | crop | noisy | resample | all | source |
|---|---|---|---|---|---|---|
| DiffusionNet `pot_plain` (s1234) | 691,584 | 0.7072 | 0.7561 | 0.7719 | 0.7347 | `v2_work/potential/results/pot_plain.json` |
| DiffusionNet `pot_plain_s2` | 691,584 | 0.7333 | 0.7977 | 0.7857 | 0.7641 | `.../pot_plain_s2.json` |
| DiffusionNet `pot_plain_s3` | 691,584 | 0.7292 | 0.8158 | 0.8067 | 0.7763 | `.../pot_plain_s3.json` |
| points `pot_point` (w 128, s1234) | 288,768 | 0.3155 | 0.6536 | 0.6684 | 0.4659 | `.../pot_point.json` |
| points `pt_wide` (w 256, s1234) | 428,928 | 0.3038 | 0.6598 | 0.6742 | 0.4481 | `.../pt_wide.json` |

Parameters from the commits (`launch_point.sh`, header comment; commit <commit>). No confidence interval: the
outputs of `eval_by_topology.py` have only the point estimate. Seed 1234 head to head: all 0.7347 versus 0.4659
(DiffusionNet versus points); the spread across the three DiffusionNet seeds (0.7347-0.7763) is much smaller than the
gap.

## Reading recorded at the time (commits <commit> and <commit>, 18 August)

- The crop is the collapse (0.3155 versus 0.7072). Measured mechanism: the v1 loader framed each mesh with the vertex
  barycentre and the maxabs radius, which a crop shifts by a different factor per identity (0.878 +- 0.034); the
  operators were the channel independent of that frame.
- Capacity ruled out (pre-set control): from 288,768 to 428,928 parameters nothing changes (crop 0.3038 versus 0.3155).
- Cost: forward 0.096 s (points) versus 0.731 s (DiffusionNet) per mesh, plus the construction of the operators (3.70 s at
  16.5k vertices, 15.65 s at 60.4k).

## What it does NOT say, compared with today's ablation

- Frame: the v1 used maxabs per mesh; the v3 trainer uses the global input (mm in the canonical frame, centre with the robust
  areas). The frame defect that explained the collapse on the crop is gone, and the crop is outside the S recipe.
- v1 GT (`normalized_matrix_distances`), not the E12 GT-SR/FR; single head, not factorized; fixed REMESH data, not the
  stream; one seed for the points; unmatched capacity (0.42x and 0.62x of DiffusionNet).
- The v1 `PointEncoder` had BatchNorm and drew vertices (not points on the surface). Today's ablation
  (`point_v3.py`) removes the BN and samples the surface: see README.md.

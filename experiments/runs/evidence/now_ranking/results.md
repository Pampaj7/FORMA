# NoW validation: ranking of the methods with NoW and with our metric — results

Rules: `RULES.md` (commit `<commit>`, before the numbers). Licenses and paths: `README.md`. All the complete tables
are in `numbers.md` (written by `experiments/recon/now_ranking.py`), the csv files in this folder and in `tables/`.

## Outcome

**INFORMATIVE POSITIVE in both seeds** (RULES sec. 4). On 5 methods and 352 images (20 subjects, no image
missing), d_P orders the methods image by image as original NoW, and better than raw Chamfer:

| | s1234 | s2345 |
|---|---|---|
| tau per image, d_P against original NoW | **+0.430 [+0.343, +0.517]** | **+0.420 [+0.332, +0.504]** |
| delta against raw Chamfer (tau +0.206 [+0.069, +0.318]) | +0.224 [+0.068, +0.401] | +0.214 [+0.053, +0.383] |
| delta against ICP + Chamfer in mm (tau +0.595 [+0.520, +0.675]) | -0.165 [-0.231, -0.086] | -0.176 [-0.231, -0.109] |

95% bootstrap CI over subjects (1000 replicates, seed 1234). ICP + Chamfer aligns to the scan and measures in mm as
NoW: it is the expected ceiling (RULES sec. 2), and d_P stays below it. Yardstick (descriptive): between the two official
benchmarks, NoW metrical against original NoW, the tau per image is +0.388 [+0.258, +0.514]. But for three methods out of
five NoW metrical sees a scale chosen by the protocol, so this value is not a ceiling.

Sensitivity (descriptive), on the three methods of 7 October: d_P +0.419 [+0.361, +0.479] (s1234) and +0.350 [+0.263, +0.438]
(s2345). Raw Chamfer +0.246 and ICP + Chamfer +0.612 reproduce the numbers of 7 October. Delta against Chamfer: +0.172
[+0.063, +0.286] (s1234), +0.104 [-0.028, +0.229] (s2345, CI including 0).

## Rankings of the methods (descriptive)

Score: NoW = median of all the concatenated distances, as the benchmark; the other measures = mean per image.
Smaller = better. In parentheses the bootstrap probability of being first.

| criterion | 1 | 2 | 3 | 4 | 5 | tau with orig. NoW |
|---|---|---|---|---|---|---|
| original NoW (mm) | SynergyNet 1.350 (0.77) | 3DDFA_V2 1.390 | HRN 1.508 | 3DDFA-V3 1.521 | PRNet 1.563 | — |
| NoW metrical (mm) | SynergyNet 1.550 (0.87) | 3DDFA_V2 1.592 | PRNet 1.803 | HRN 1.910 | 3DDFA-V3 4.145 | +0.60 |
| d_P s1234 | SynergyNet 0.060 (1.00) | 3DDFA_V2 0.065 | PRNet 0.068 | 3DDFA-V3 0.071 | HRN 0.076 | +0.40 |
| d_P s2345 | SynergyNet 0.062 (1.00) | 3DDFA_V2 0.067 | PRNet 0.069 | 3DDFA-V3 0.076 | HRN 0.078 | +0.40 |
| raw Chamfer | 3DDFA-V3 0.042 (1.00) | SynergyNet 0.047 | HRN 0.048 | 3DDFA_V2 0.049 | PRNet 0.050 | +0.20 |
| ICP + Chamfer (mm) | SynergyNet 2.79 (0.99) | 3DDFA_V2 2.89 | 3DDFA-V3 3.16 | PRNet 3.32 | HRN 3.34 | +0.60 |

d_P puts first the same two methods as NoW (SynergyNet, 3DDFA_V2) and separates them clearly. Between original NoW and
d_P only the last three swap: NoW puts PRNet last, d_P puts HRN last. On the three tail methods original NoW
has overlapping CIs (1.36-1.77 mm). With 10 pairs of methods the global tau is not a test.

## Other descriptive results (`numbers.md`)

- **Per challenge**: tau per image of d_P s1234 between +0.36 (occlusions) and +0.47 (expressions, selfie). All the CIs are
  above 0, while raw Chamfer has CIs including 0 on occlusions and selfie.
- **Within the method** (Spearman across images, d_P s1234 against original NoW): 3DDFA_V2 +0.65, SynergyNet +0.74,
  PRNet +0.74, 3DDFA-V3 +0.69, HRN +0.51. Raw Chamfer: +0.42..+0.59; ICP + Chamfer: +0.83..+0.87.
- **Against NoW metrical**: d_P +0.31 / +0.33, raw Chamfer -0.13, ICP + Chamfer +0.39.
- **d_F at the size of the template**: tau with original NoW +0.410 (s1234) and +0.384 (s2345). It is close to d_P because
  S is almost constant (patch at the size of the template).
- **Methods with known units** (3DDFA-V3, HRN; patch with rigid alignment, true mm):
  - metric d_F against NoW metrical: tau per image +0.82 / +0.81, which with 2 methods is the agreement on the better of the
    two; Spearman within the method +0.92 (3DDFA-V3) and +0.51 (HRN);
  - d_P on the same patches: it follows original NoW (+0.39 / +0.43) and not NoW metrical. It is the expected split: d_F sees
    the size, d_P does not;
  - 3DDFA-V3 in mm has small faces: radius of the NoW crop 81 mm, against 94 mm of HRN and 100 mm of the scans.
    This explains the 4.1 mm of NoW metrical.

## Deviations (14 October)

1. **GPU**: all the 48 L40S were busy. 3DDFA-V3 reconstructed on a V100 (<host>, job <job>); HRN and the
   embeddings ran on A10 (job <job>, <job>, <job>): pytorch3d and nvdiffrast of HRN are compiled for
   sm_86 / sm_89. It is inference only.
2. **HRN admitted**: pytorch3d compiled in 315 s (job <job>, under the hour). To make it run, interventions
   outside the clone were needed, documented in `experiments/recon/hrn_run.py`: CUDA rasterizer instead of OpenGL,
   `LandmarksType._3D`, `POS` flattened for recent numpy, faces of the high mesh recomposed 0-based. Mesh = the
   "high mesh" of the demo; the 7 landmarks come from the key vertices of the mean mesh. No image without a face.
3. **Detector**: 3DDFA-V3 and HRN use their own (retinaface + 106 landmarks of the demo, first face). The other three use
   FaceBoxes with the largest box, as on 7 October.
4. **Reproduction**: for the three old methods, ||u_r - u_s|| recomputed coincides with the previous run of the step
   `now` of `eval_body.sh` within 0.5% relative (max 3.4e-3 absolute). The comparison was done value by value,
   without reading concordances. The gap comes from the GPU type.
5. **Scale tables** of the metric patches: domain `now` (u = 1 mm), the same as the patches at the size of the template.
   The text of `unit_source` ("patch T7") is that of the domain and changes nothing.
6. **MICA withdrawn** also from 7 October: `experiments/runs/now_eval/NOTE_MICA.md`, summary regenerated on the three methods.

## How to redo it

```
experiments/submit.sh recon/tddfa_v3_setup_env.sbatch; experiments/submit.sh recon/hrn_pytorch3d_build.sbatch; experiments/submit.sh recon/hrn_setup_env.sbatch
FORMA_NOW_METHODS=3ddfa_v3 experiments/submit.sh recon/now_recon.sbatch; FORMA_NOW_METHODS=hrn experiments/submit.sh recon/now_recon.sbatch
experiments/submit.sh recon/now_ranking_prep.sbatch
FORMA_RANKING_NEW=hrn FORMA_RANKING_METHODS=hrn FORMA_RANKING_METRIC=hrn experiments/submit.sh recon/now_ranking_prep.sbatch
FORMA_RANKING_NEW="3ddfa_v3 hrn" FORMA_RANKING_METRIC="3ddfa_v3 hrn" experiments/submit.sh recon/now_ranking_embed.sbatch
experiments/run.sh experiments/recon/now_ranking.py
```

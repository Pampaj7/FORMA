# FORMA-Open weights

**Not included in this release.** The checkpoint documented here will be published after license review (`LICENSES.md`).

`epoch230_ema_release.pth` holds the EMA weights (decay 0.999) of FORMA-Open at the end of training (epoch 230 =
230,000 steps). It is not a checkpoint selected on validation. The file holds only the state_dict (50 float32 tensors,
724,481 parameters; no other key) and loads with `weights_only=True`. The hyperparameters of the run (the `args` of the
training checkpoint, without data paths) are in `config.json` next to it. The tensors are identical to those of the
training checkpoint. The FORMA-Compact and FORMA-Full weights are not included.

## Dependency of the target

Identities and training meshes come only from GNM Head, ICT-FaceKit and FLAME 2023 Open. The target metric, however,
is defined on a common face region and a reference space built in earlier work from multiple templates, including
non-open sources (FLAME 2020, BFM and others), without any per-identity data from them. The weights therefore depend on
non-open sources through the definition of the target, not through training data.

What enters the weights, from the code of the run (`v3_work/stream/producer.py`, `v3_work/stream/targets.py`,
`v3_work/stream/train_stream.py`) and from measurements on the held-out set:

- The target of every batch (shape SR for `u`, log size S for `s`) is computed by the producers on the unified region:
  1,478 points defined by the `face` mask of `FLAME_masks.pkl` and the visibility on the FLAME 2020 head, restricted to
  the points covered by all eight template domains (BFM 2009, FaceScape, HIFI3D, FaceVerse and Multiface included);
  the maps of GNM and ICT onto the region are non-rigid registrations of the FLAME 2020 region; the reference shape
  `mu` is the generalized Procrustes mean of the FLAME 2020, BFM 2009, ICT, GNM and FaceScape means; the area weights
  and the total area follow from `mu`; the unit of the shape target (`stream_gt_mm`) is calibrated across domains that
  include BFM 2009.
- Replacing `mu`, the weights and the area with an open-only reference (means of GNM, ICT and FLAME 2023 only; same
  region and maps) on the 96 open held-out identities changes the targets little: rms of the change of `mu` 0.66 mm,
  maximum change of log S 0.0010, Spearman 0.9989 between the two shape distances over 4,560 pairs. The region and the
  maps were not measured in this way.
- The other non-open inputs of the run (`--size-table`, `--scale-table`, `--dist_npz`, `--data_dir`, all derived from
  BFM 2009 meshes) serve only the online evaluation and the arguments checks: the training batches come from the stream
  and these inputs do not enter the weights. The released checkpoint is the last EMA by a rule fixed before training,
  not a checkpoint selected on the online evaluation.
- The topology of every FLAME 2023 view is the `face` region of `FLAME_masks.pkl` (1,787 vertices), a separate file of
  the official FLAME website ("vertex indices for different masks for the publicly available FLAME head model"; no
  version is stated in the file; SHA-256 of the copy used:
  `ccefbe1ac0774ff78c68caf2c627b4abc067a6555ebeb0be5d5b0812366ab492`). Its terms are not declared; it is not included.

## Attribution

The training identities and meshes are drawn from:

- **GNM Head** (Ploumpis et al., 2026), Apache-2.0, official GNM Head release;
- **ICT-FaceKit** (Light; Li et al., CVPR 2020), MIT, official ICT-FaceKit repository;
- **FLAME 2023 Open** (Li et al., SIGGRAPH Asia 2017), CC BY 4.0 with the additional terms of the Open model, official
  FLAME website.

The weights are a derivative of these sources and of the reference space above; they are not included in this release, pending
license review, and no license is granted for them.
## Units and calibration

- `stream_gt_mm` = 0.24411710201003828 in `config.json`: d_P per unit of `||u_i - u_j||` (the unit of the size-free target
  used in training). The configuration stores it with `"stream": true`, so that the evaluation code finds it without the
  training data paths.
- `c` = 0.2686 (`c_median` in `experiments/runs/evidence/massive_eval/calib/open.json`, fixed on held-out synthetic
  identities before any evaluation; `c_ls` = 0.2710): the calibration of the form distance d_F.

## Loading

From the root of the repository, in the environment described in `README.md` (PyTorch, DiffusionNet from
`diffusion-net/src`):

```bash
python3 - <<'PY'
import json
import sys
from types import SimpleNamespace
import torch
sys.path[:0] = ["v3_work/trainer", "v3_work/trainer/tools"]
from model_v3 import build_model_v3
import factorized_v3, eval_factorized
cfg = json.load(open("weights/FORMA-Open/config.json"))
model = build_model_v3(SimpleNamespace(**cfg), torch.device("cpu"))
model.load_state_dict(torch.load("weights/FORMA-Open/epoch230_ema_release.pth", map_location="cpu", weights_only=True), strict=True)
model.eval()
factorized_v3.set_output(model, "full")          # output per mesh: [s, u] = log size and shape embedding
print(eval_factorized.dp_from_args(cfg))  # 0.24411710201003828
PY
```

The model must be fed meshes through the input pipeline of the evaluation (operators with `k_eig` 128, global input
frame with the mesh area in mm, area weights); a raw forward on arbitrary vertices gives meaningless sizes. The example
below runs that pipeline on GNM Head meshes (asset `gnm_head.npz`, Apache-2.0, official GNM Head release) and computes
d_F (calibrated with `c`, mm) and d_P with `v3_work/trainer/tools/fact_paired.py:distances`:

```bash
export FORMA_MM_GNM=/path/to/gnm_head.npz
python3 tools/forma_open_example.py --seed 0
```

Expected output (CPU; the last digit can change with the eigensolver):

```text
view original n= 9022  area 41904 mm^2  log S 4.0931
view remesh   n= 6341  area 39361 mm^2  log S 4.0951
view original n= 9022  area 33852 mm^2  log S 3.9727
same identity, other discretization    d_F 0.7535  d_P 0.0462
different identity                     d_F 8.7243  d_P 0.3611
```

With the canonical transforms of the unified space (`FORMA_MM_CANONICAL_JSON`, not included) the GNM frame differs by a
small rotation and the values become 0.6736 / 0.0410 and 8.7488 / 0.3608.

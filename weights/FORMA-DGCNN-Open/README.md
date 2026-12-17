# FORMA-DGCNN-Open weights (seed 1234)

**Not included in this release.** The checkpoint documented here will be published after license review (`LICENSES.md`).

`epoch230_ema_s1234_release.pth` holds the EMA weights (decay 0.999) of FORMA-DGCNN-Open, seed 1234, at the end of
training (epoch 230 = 230,000 steps): the checkpoint used by every FORMA-DGCNN-Open row of the paper and by its
calibration. It is not a checkpoint selected on validation. FORMA-DGCNN-Open is the FORMA-Open recipe (same open
training sources, target, factorized head and loss) with a DGCNN encoder (`"backbone": "dgcnn_pure"` in `config.json`, width 428)
in place of DiffusionNet. The file holds only the state_dict (18 float32 tensors, 726,453 parameters; no other key) and
loads with `weights_only=True`; the hyperparameters of the run (the `args` of the training checkpoint, without data
paths) are in `config.json` next to it. The tensors are identical to those of the training checkpoint. The FORMA-Compact and FORMA-Full weights, and the other seeds of FORMA-DGCNN-Open, are not
included.

## Dependency of the target

The training identities and meshes come only from GNM Head, ICT-FaceKit and FLAME 2023 Open
(`"stream_sources": "open_core"` in `config.json`), as for FORMA-Open. The target is the same as that of FORMA-Open: it is
defined on a common face region and a reference space built in earlier work from multiple templates, including non-open
sources (FLAME 2020, BFM and others), without any per-identity data from them. The weights therefore depend on
non-open sources through the definition of the target, not through training data. `weights/FORMA-Open/README.md`
describes what enters the target and the measurements on the held-out set.

## Attribution

The training identities and meshes are drawn from:

- **GNM Head** (Ploumpis et al., 2026), Apache-2.0, official GNM Head release;
- **ICT-FaceKit** (Light; Li et al., CVPR 2020), MIT, official ICT-FaceKit repository;
- **FLAME 2023 Open** (Li et al., SIGGRAPH Asia 2017), CC BY 4.0 with the additional terms of the Open model, official
  FLAME website.

The weights are a derivative of these sources and of the reference space above; they are not included in this release, pending
license review, and no license is granted for them.

## Units and calibration

- `stream_gt_mm` = 0.24411710201003828 in `config.json`: d_P per unit of `||u_i - u_j||` (the unit of the size-free
  target used in training, the same as FORMA-Open). The configuration stores it with `"stream": true`, so that the
  evaluation code finds it without the training data paths.
- `c` = 0.3101 (`c_median` in `experiments/runs/evidence/dgcnn_open/calib_s1234.json`, fixed on held-out synthetic
  identities before any evaluation; `c_ls` = 0.3130): the calibration of the form distance d_F.

## Loading

From the root of the repository, in the environment described in `README.md`:

```bash
python3 - <<'PY'
import json
import sys
from types import SimpleNamespace
import torch
sys.path[:0] = ["v3_work/trainer", "v3_work/trainer/tools"]
from model_v3 import build_model_v3
import factorized_v3, eval_factorized
cfg = json.load(open("weights/FORMA-DGCNN-Open/config.json"))
model = build_model_v3(SimpleNamespace(**cfg), torch.device("cpu"))
model.load_state_dict(torch.load("weights/FORMA-DGCNN-Open/epoch230_ema_s1234_release.pth", map_location="cpu", weights_only=True), strict=True)
model.eval()
factorized_v3.set_output(model, "full")          # output per mesh: [s, u] = log size and shape embedding
print(eval_factorized.dp_from_args(cfg))  # 0.24411710201003828
PY
```

The example of `weights/FORMA-Open/README.md` runs the same evaluation pipeline on the same GNM Head meshes with this
checkpoint (asset `gnm_head.npz`, Apache-2.0, official GNM Head release):

```bash
export FORMA_MM_GNM=/path/to/gnm_head.npz
python3 tools/forma_open_example.py --seed 0 --model dgcnn-open
```

Expected output (CPU):

```text
view original n= 9022  area 41904 mm^2  log S 4.1061
view remesh   n= 6341  area 39361 mm^2  log S 4.0995
view original n= 9022  area 33852 mm^2  log S 3.9808
same identity, other discretization    d_F 1.1099  d_P 0.0551
different identity                     d_F 8.9206  d_P 0.3017
```

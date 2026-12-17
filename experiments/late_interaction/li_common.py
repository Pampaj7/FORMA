"""Late interaction (ColBERT style) on the PER-VERTEX features of our encoder: common part.

Research pilot on the development domains (HIFI3D, FaceScape dev), without retraining anything and without Ava-256: the two
frozen factorized seeds (``SEEDS``: checkpoints and sha256 of the table of sect. 7.1 of the Ava-256 protocol, step
21,096, EMA weights) give for every mesh, besides the [s, u] vector of the pooling, the set of per-vertex tokens (f_i, a_i):

  * f_i = feature of vertex i BEFORE the pooling, i.e. the output of ``vertex_bottleneck`` (256 dimensions):
    ``v3_work/trainer/model_v3.py:92-93`` (``EncoderV3.forward``: ``Z = self.encoder(...)``, ``Z =
    self.vertex_bottleneck(Z)``); the pooling is line 98 (``Z_global = self.pool(Z, mass, w)``), i.e.
    ``FactorizedEncoderV3.pool`` (``v3_work/trainer/factorized_v3.py:58-72``: weighted mean with w and max, then
    ``pool_proj`` for u and ``size_head`` for s);
  * a_i = the weight of the same pooling (``area_v3.pool_weights`` in ``smooth`` mode, ``model_v3.py:97``: areas of the
    low-pass geometry), normalized to sum 1. The vertices with weight 0 (not referenced) are not tokens.

The rules (variants, normalization, subsample, epsilon, calibration, choice on the pilot) are in
``experiments/runs/evidence/late_interaction/RULES.md``, written before the numbers; here only the constants that translate them.

Mesh sets (``sets.json`` of ``li_tokens.py stage``, ``heldout.json`` of the GPU step):
  * ``<view>`` (``hifi3d``, ``facescape``): the 100 evaluated subjects of the matrix x the 5 topologies without crop, with the
    development operators (the ``data_dir`` of ``eval_key.txt`` of the embeddings of the matrix, ``fact_paired``);
  * ``pilot_<view>``: the first ``PILOT_SUBJECTS`` NON-evaluated subjects of ``blmm.template_subjects`` (the same as the
    pilot of GW and perceptual) x the 5 topologies without crop, areanorm operators k_eig 128 computed here;
  * ``heldout``: ``HELDOUT_SUBJECTS`` subjects per generator (bfm, ict, gnm; ``rng(1234)`` on the held-out subjects of
    ``fact_calib.heldout_subjects``) x the 5 labels, operators of the calibration of c (``heldout_calib``).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
EXPERIMENTS = THIS.parent
REPO = EXPERIMENTS.parent
TRAINER = REPO / "v3_work" / "trainer"
OUT = EXPERIMENTS / "runs" / "evidence" / "late_interaction"      # RULES.md, results, plug-ins (npz outside git)
WORK = EXPERIMENTS / "runs" / "late_interaction"                   # distances, per-mesh meta, times (outside git)
OPS_ROOT = REPO / "datasets" / "V3_OPS_CACHE" / "late_interaction"
SCALE_TABLES = EXPERIMENTS / "runs" / "evidence" / "trainer_v3" / "factorized" / "scale_tables"
HELDOUT_OPS = REPO / "datasets" / "V3_OPS_CACHE" / "heldout_calib"

_RUNS = "experiments/runs/evidence/trainer_v3/ablations/c3f_runs/"
_TAG = ("v3_mixed_xtopo_xyz_dn_rank0.50_id0.25_z256_w128_b4_bs5_poolmeanmax_noise60_sampler-balanced_pooling-area_"
        "meanmax_inputnorm-global_areaweights-smooth_emadecay-0.999_head-factorized_seed")
SEEDS = {"s1234": {"checkpoint": f"{_RUNS}factorized/{_TAG}1234__1f5d4a90/checkpoints/epoch072_ema.pth",
                   "sha256": "317532da3866e3be377bc57e26155c728db5760c61d1bfc23029b80f1a8ac84c",
                   "store_variant": "factorized"},
         "s2345": {"checkpoint": f"{_RUNS}factorized_s2345/{_TAG}2345__4de9be29/checkpoints/epoch072_ema.pth",
                   "sha256": "5489a97e93c9de25b184e69a27f68980ba61429a3ae0ff66030688d6acb690b0",
                   "store_variant": "factorizeds2345"}}
VIEWS = ("hifi3d", "facescape")
FP_DOM = {"hifi3d": "hifi", "facescape": "devfs"}           # fact_paired.FORM_DIR
TABLE = {"hifi3d": "hifi3d_eval.npz", "facescape": "devfs_eval.npz"}
NOCROP = ("original", "remesh", "down8k", "up60k", "noisy")  # fm_eval.NOCROP
PILOT_SUBJECTS = 12                                         # gp_common.PILOT_SUBJECTS
HELDOUT_SUBJECTS, HELDOUT_SEED = 12, 1234                   # per generator (bfm, ict, gnm)
HELDOUT_LABELS = ("down8k", "noisy", "original", "remesh", "up60k")   # fact_calib.LABELS

# variants (RULES.md, sect. 2): name -> (tokens, coupling)
VARIANTS = {"chamfer": ("all the vertices", "area-weighted symmetric Chamfer"),
            "chamfer_sub": ("FPS subsample", "area-weighted symmetric Chamfer"),
            "sinkhorn": ("FPS subsample", "entropic OT (Sinkhorn)")}
N_SUB = 1000                                                # FPS subsample per mesh
EPS_REL = 0.05                                              # epsilon = EPS_REL x s0 (s0: RULES.md)
SK_TOL, SK_MAX_ITER, SK_CHECK = 1e-5, 3000, 10              # L1 error on the marginals, iterations, how often
TIE = 0.01                                                  # pilot: within TIE of the best, the cheapest wins
LABEL = {"chamfer": "late interaction, Chamfer on all vertices",
         "chamfer_sub": "late interaction, Chamfer on the subsample",
         "sinkhorn": "late interaction, entropic OT on the subsample"}
MODES = ("fr", "sr")
MODE_LABEL = {"fr": "ricomposta con S e c' (FR, post hoc)", "sr": "d_LI (SR)"}


# ------------------------------------------------------------------------------------------- paths

def checkpoint(seed: str) -> Path:
    return REPO / SEEDS[seed]["checkpoint"]


def pilot_ops(view: str) -> Path:
    return OPS_ROOT / f"pilot_{view}"


def dist_path(seed: str, name: str) -> Path:
    """Distances of a set for one seed (``li_dist``): ``WORK/dist/<seed>/<set>.npz``."""
    return WORK / "dist" / seed / f"{name}.npz"


def meta_path(seed: str, name: str) -> Path:
    """Per mesh: [s, u] of the pooling, number of tokens, indices and masses of the subsample (``li_tokens``)."""
    return WORK / "meta" / seed / f"{name}.npz"


def plugin_dir(seed: str, variant: str) -> Path:
    """Folder of the plug-in (``fm_eval.plugin_dirs`` with root ``OUT``): ``OUT/factorized_<seed>/<variant>/``."""
    return OUT / f"factorized_{seed}" / variant


def load_sets() -> dict:
    return json.loads((WORK / "sets.json").read_text())


def pair_index(subjects: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unordered pairs i < j of different subjects (same topology included): the rows without crop of the matrix."""
    i, j = np.triu_indices(len(subjects), 1)
    keep = subjects[i] != subjects[j]
    return i[keep], j[keep]


# ------------------------------------------------------------------------------------------- outputs

def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n")
    os.replace(tmp, path)


def atomic_savez(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def stamp() -> dict:
    return {"host": os.uname().nodename, "job": os.environ.get("SLURM_JOB_ID", "none"),
            "date": time.strftime("%Y-%m-%d %H:%M:%S")}


def sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

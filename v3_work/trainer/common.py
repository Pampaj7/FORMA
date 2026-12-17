"""Paths and small utilities shared by the v3 trainer (v3_work/trainer/).

The v3 trainer is a flattened FORK of the v2 chain (v2_work/fastio/train_steps.py -> train_fast.py ->
v2_work/train_v2/train_v2.py -> robustness/train_runner.py), which was made of layered monkeypatches.
What is copied and what is imported:
  * copied and modified here: orchestration (blocks, staging, cache, split, steps, schedule, training
    loop, checkpoint), epoch sampling, grouped forward;
  * imported READ-ONLY from the frozen v1 package (face_embedding/, never modified): the numerical
    functions (stress, rank, perturbations, per-subject mesh sampler, online eval, model
    DiffusionEncoderOnly). This is what makes the equivalence with v2 verifiable: same building blocks, same
    order of the calls to the random generator.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
INTRINSIC_DIR = REPO_ROOT / "face_embedding/gt_encdec/remeshing/intrinsic"
AUTOENC_DIR = REPO_ROOT / "face_embedding/gt_encdec/autoencoder"
DIFFNET_DIR = REPO_ROOT / "diffusion-net/src"
PREPASS = REPO_ROOT / "experiments/data_scale/prepass_ops.py"

for _p in (INTRINSIC_DIR, AUTOENC_DIR, DIFFNET_DIR, THIS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# GNM Head (id100000-199999) before the offsets, as train_v2.GNM_RANGE; ICT from 10000 before FaceScape.
GNM_RANGE = (100000, 200000)
DOMAIN_OFFSETS = ((10000, "ict"), (3000, "facescape"), (2000, "facescape"), (1000, "flame"), (0, "bfm"))


def domain_of(subject_id: str) -> str:
    """Domain from the id, IDENTICAL to train_v2.domain_of (bfm 0, flame 1000, facescape 2000/3000, ict 10000, gnm)."""
    num = int(str(subject_id).lower().lstrip("id"))
    if GNM_RANGE[0] <= num < GNM_RANGE[1]:
        return "gnm"
    for offset, name in DOMAIN_OFFSETS:
        if num >= offset:
            return name
    raise ValueError(f"no domain for subject {subject_id!r}")


def split_name(name: str) -> tuple[str, str]:
    """``idNNNN_GTready_<label>.npz`` -> (subject, label)."""
    sid, label = name[:-4].split("_GTready_", 1)
    return sid, label


def dist_info() -> tuple[int, int, int]:
    """(rank, world_size, local_rank) from the torchrun environment; (0, 1, 0) outside torchrun."""
    return (int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1)),
            int(os.environ.get("LOCAL_RANK", 0)))


def log0(msg: str) -> None:
    """Prints only from rank 0 (with a single process: always)."""
    if dist_info()[0] == 0:
        print(msg, flush=True)

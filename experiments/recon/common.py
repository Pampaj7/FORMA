"""Paths, I/O and checks shared by the three runners of 3D reconstruction from an image (WS3b).

Each method produces, for each image, two files in the same output directory:

    <stem>.npz     V (n, 3) float32 and F (m, 3) int32, FIXED topology of the method
    <stem>.json    estimated pose, face box, 68 landmarks, timings, units and axes

The coordinate system is the native one of the method and for all three it is **image
space in pixels**: x to the right, y down (image row), z depth in the
same scale as x/y.  None of the three returns millimetres: from a single photo the
metric scale is not observable, and indeed NoW-like protocols align with a
similarity before measuring.  The json also carries the 62 3DMM parameters (3DDFA_V2,
SynergyNet), from which the canonical shape in BFM units is obtained.

The meshes are neither centered nor rescaled: any normalization is a choice
of the evaluation protocol, and it is exactly the variable that WS3b wants to study.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = THIS_DIR.parent
REPO_ROOT = EXPERIMENTS_DIR.parent
EXTERNAL = REPO_ROOT / "external"

# The three clones and the venv in which each one runs (see experiments/recon/README.md).
METHOD_REPO = {
    "3ddfa_v2": EXTERNAL / "3DDFA_V2",
    "synergynet": EXTERNAL / "SynergyNet",
    "prnet": EXTERNAL / "PRNet",
    "3ddfa_v3": EXTERNAL / "3DDFA-V3",
    "hrn": EXTERNAL / "HRN",
}
METHOD_VENV = {
    "3ddfa_v2": "ddfa",
    "synergynet": "ddfa",
    "prnet": "prnet",
    "3ddfa_v3": "ddfa3",
    "hrn": "hrn",
}

OUT_ROOT = Path(os.environ.get("FORMA_RECON_OUT", EXPERIMENTS_DIR / "runs" / "recon"))

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")

# Description of the axes, copied identically into the json files: it is the only thing that makes
# outputs of different methods comparable with each other.
COORD_SYSTEM = "image pixels: x right, y down (image row), z depth in the same scale"


def patch_numpy_aliases() -> None:
    """Restores np.int / np.long / np.float, which numpy >= 1.24 removed.

    All three repos are from 2018-2021 and still use them: ``bfm/bfm.py`` of 3DDFA_V2
    (np.long), the cython NMS of FaceBoxes (np.int, inside the .pyx, so looking at the .py
    files is not enough) and ``utils/cv_plot.py`` of PRNet (np.float).  They were exact aliases of the
    native python types, hence restoring them does not change any result.
    """
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        for name, alias in (("int", int), ("float", float), ("bool", bool), ("long", int)):
            if not hasattr(np, name):
                setattr(np, name, alias)


def list_images(d: Path) -> list[Path]:
    """The images of the directory, in a stable order."""
    if not d.is_dir():
        raise SystemExit(f"ERROR: input directory does not exist: {d}")
    files = sorted(p for p in d.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise SystemExit(f"ERROR: no image {IMAGE_SUFFIXES} in {d}")
    return files


def add_repo_to_path(method: str, front: bool = True) -> Path:
    """Puts the root of the clone on sys.path and returns its path.

    The three repos have homonymous top-level modules (``utils``, ``models``), hence a single
    process can have only one method in front: ``front=False`` is for PRNet, which imports
    FaceBoxes from 3DDFA_V2 while keeping its own ``utils``.
    """
    repo = METHOD_REPO[method]
    if not repo.is_dir():
        raise SystemExit(f"ERROR: missing clone: {repo}\n  See experiments/recon/README.md")
    p = str(repo)
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p) if front else sys.path.append(p)
    return repo


def faceboxes_detector():
    """FaceBoxes of 3DDFA_V2 (weights in the clone), already built.

    It is the detector used by both 3DDFA_V2 and SynergyNet in their demos.  PRNet in its
    demo uses dlib, which cannot be installed here without cmake: it is given the same
    detector, while the crop remains that of PRNet.
    """
    add_repo_to_path("3ddfa_v2", front=False)
    from FaceBoxes import FaceBoxes  # noqa: E402

    return FaceBoxes()


def pick_box(boxes) -> tuple[list[float], int]:
    """The largest box by area, plus how many were found.

    The WS3b images are frontal portraits with one face; if the detector finds more
    than one (a background, a crowd) the main face is kept, and the json records it
    with ``n_faces``.
    """
    boxes = [np.asarray(b, dtype=np.float64) for b in boxes]
    if not boxes:
        return [], 0
    areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
    return list(boxes[int(np.argmax(areas))]), len(boxes)


def external_box(boxes: dict, stem: str) -> tuple[list[float], int]:
    """External box (json {stem: [x1, y1, x2, y2]}, pixels) in the same format as ``pick_box`` (with the detector
    score, here 1: SynergyNet's ``crop_img`` wants 5 values); ([], 0) if missing."""
    b = boxes.get(stem)
    return ([float(x) for x in b[:4]] + [1.0], 1) if b is not None else ([], 0)


def orth_to_image(L: np.ndarray, cam: np.ndarray, tform: np.ndarray, size: int = 224) -> np.ndarray:
    """3D FLAME points (n, 3) -> pixels of the original image, with the DECA / SMIRK camera: orthographic projection
    ``s * (xy + t)`` (``batch_orth_proj``), y negated, [-1, 1] -> pixels of the crop, then the inverse of the crop
    similarity (``tform``: original -> crop, 3x3)."""
    xy = cam[0] * (L[:, :2] + cam[1:3])
    xy[:, 1] = -xy[:, 1]
    h = np.c_[xy * size / 2 + size / 2, np.ones(len(xy))] @ np.linalg.inv(tform).T
    return h[:, :2] / h[:, 2:]


def mesh_stats(V: np.ndarray, F: np.ndarray) -> dict:
    """Validity statistics of a mesh: used by check_meshes.py and written to the json."""
    V = np.asarray(V)
    F = np.asarray(F)
    finite = bool(np.isfinite(V).all())
    bbox_min = V.min(axis=0) if finite else np.full(3, np.nan)
    bbox_max = V.max(axis=0) if finite else np.full(3, np.nan)
    return {
        "n_vertices": int(V.shape[0]),
        "n_faces": int(F.shape[0]),
        "finite": finite,
        "bbox_min": [float(x) for x in bbox_min],
        "bbox_max": [float(x) for x in bbox_max],
        "bbox_extent": [float(x) for x in (bbox_max - bbox_min)],
        "faces_in_range": bool(F.min() >= 0 and F.max() < V.shape[0]),
    }


def save_mesh(outdir: Path, stem: str, V: np.ndarray, F: np.ndarray) -> Path:
    """Writes <stem>.npz with the keys V (float32) and F (int32), as the rest of the repo."""
    V = np.ascontiguousarray(V, dtype=np.float32)
    F = np.ascontiguousarray(F, dtype=np.int32)
    if V.ndim != 2 or V.shape[1] != 3:
        raise ValueError(f"V must be (n, 3), not {V.shape}")
    if F.ndim != 2 or F.shape[1] != 3:
        raise ValueError(f"F must be (m, 3), not {F.shape}")
    outdir.mkdir(parents=True, exist_ok=True)
    fp = outdir / f"{stem}.npz"
    np.savez(fp, V=V, F=F)
    return fp


def save_meta(outdir: Path, stem: str, meta: dict) -> Path:
    """Writes <stem>.json (pose, box, landmarks, timings)."""
    outdir.mkdir(parents=True, exist_ok=True)
    fp = outdir / f"{stem}.json"
    with open(fp, "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    return fp


def to_list(a) -> list:
    """numpy -> json-serializable lists, without losing the shape."""
    return np.asarray(a, dtype=np.float64).tolist()

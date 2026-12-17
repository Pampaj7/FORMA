"""Paths, names and geometry shared for the evaluation on NoW validation.

The twin of ``ws3b_common.py`` for NoW (protocol in ``experiments/runs/now_eval/protocol.md``).
An element is an image of ``imagepathsvalidation.txt``,

    <subject>/<challenge>/<IMG>.jpg   ->   name  <subject>__<challenge>__<IMG>

and its ground truth is the scan of the subject (one per subject, 20 in total).
The runners name the output as the stem of the image, and ``now_recon.sbatch`` exposes the
images as already-named symlinks: the mesh name is already that of the element.

NoW license: non-commercial research, no redistribution.  For this reason everything that
comes from the data -- meshes, renders, operators, the export in the official layout -- stays outside the
repo (``NOW_DIR``, ``RECON_ROOT``, ``WORK_ROOT``); only the csv files of numbers and the
summaries go into the repo (``OUT_ROOT``).

The conventions
---------------
**Handedness.**  As in WS3b: the methods return image space (y down) and y is
negated first of all.  The scans are already right-handed: mm, x to the right, y up, z forward.

**Landmarks.**  The 7 NoW points, in the order of ``scans_lmks_onlypp``: ex_r, en_r, en_l, ex_l,
subnasale, ch_r, ch_l.  On the reconstruction they are iBUG 36, 39, 42, 45, 33, 48, 54: the
fifth is 33 (subnasale) and NOT 30 (tip) of ``ws3b_common.LMK7_IBUG``, because
``compute_mask`` of the official code calls it "nose bottom" and in the scans it lies ~48 mm
below the eye line.  It is also the index of DECA and MICA for NoW.

**Canonical frame and crop.**  Every mesh -- scan or reconstruction -- goes into the frame of the
template T7 with the similarity that brings ITS landmarks onto T7, then it is cropped with the
``compute_mask`` rule computed on its landmarks.  So the reconstruction never sees
the scan of its own subject, and the two regions are defined by the same rule.
"""

from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = THIS_DIR.parent
REPO_ROOT = EXPERIMENTS_DIR.parent
HOME_DATA = Path(os.environ.get("HOME", "<local-path>")) / "data"

NOW_DIR = Path(os.environ.get("FORMA_NOW_DIR", HOME_DATA / "now"))
RECON_ROOT = Path(os.environ.get("FORMA_NOW_RECON", HOME_DATA / "now_recon"))
WORK_ROOT = Path(os.environ.get("FORMA_NOW_WORK", HOME_DATA / "now_eval_work"))
OUT_ROOT = Path(os.environ.get("FORMA_NOW_OUT", EXPERIMENTS_DIR / "runs" / "now_eval"))

NOW_EVAL_REPO = REPO_ROOT / "external" / "now_evaluation"
IMAGE_LIST = NOW_DIR / "imagepathsvalidation.txt"
SCANS_DIR = NOW_DIR / "scans"
SCAN_LMKS_DIR = NOW_DIR / "scans_lmks_onlypp"

METHODS = ("3ddfa_v2", "synergynet", "prnet", "mica")
CHALLENGES = ("multiview_neutral", "multiview_expressions", "multiview_occlusions", "selfie")

LMK7_NAMES = ("ex_r", "en_r", "en_l", "ex_l", "subnasale", "ch_r", "ch_l")
LMK7_IBUG = (36, 39, 42, 45, 33, 48, 54)

# Common resolution of the patches: the triangles of ``gt_face`` in WS3b (face_region.json).
TARGET_FACES = 5215

NAME_SEP = "__"


@dataclass(frozen=True)
class Item:
    """An image of NoW validation, hence one reconstruction per method."""

    name: str
    subject: str
    challenge: str
    image: str      # relative to iphone_pictures, as in the official list


def item_name(subject: str, challenge: str, image: str) -> str:
    return NAME_SEP.join((subject, challenge, Path(image).stem))


def load_items(path: Path = IMAGE_LIST) -> list[Item]:
    """The 352 images, in the order of the official list."""
    if not path.is_file():
        raise SystemExit(f"image list missing: {path}")
    items = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        subject, challenge, image = line.split("/")
        if challenge not in CHALLENGES:
            raise ValueError(f"unexpected challenge in {line}")
        items.append(Item(item_name(subject, challenge, image), subject, challenge, line))
    return items


def subjects_of(items: list[Item]) -> list[str]:
    return sorted({it.subject for it in items})


# ------------------------------------------------------------------------- paths

def recon_dir(method: str) -> Path:
    """Meshes as they come out of the method (pixels, y down), plus the json with the 68 landmarks."""
    return RECON_ROOT / method


def scan_paths(subject: str) -> tuple[Path, Path]:
    """(obj of the scan, .pp of the 7 landmarks): one per subject, variable name."""
    objs = sorted((SCANS_DIR / subject).glob("*.obj"))
    pps = sorted((SCAN_LMKS_DIR / subject).glob("*.pp"))
    if len(objs) != 1 or len(pps) != 1:
        raise SystemExit(f"{subject}: expected one obj and one pp, found {len(objs)} and {len(pps)}")
    return objs[0], pps[0]


def pred_dir(method: str) -> Path:
    """Export in the official layout: <subject>/<challenge>/<IMG>.obj + .npy (7 landmarks)."""
    return WORK_ROOT / "pred" / method


def pred_metrical_dir(method: str) -> Path:
    """Export for NoW metrical: as ``pred_dir`` but in mm (``now_export.py --metrical``)."""
    return WORK_ROOT / "pred_metrical" / method


def recon_mm_per_unit(method: str, name: str) -> float | None:
    """mm per unit of the mesh if the method declares it (``mm_per_unit`` in the json: 3DDFA-V3), otherwise None
    (image space: the metric scale is not observable)."""
    with open(recon_dir(method) / f"{name}.json", encoding="utf-8") as fh:
        v = json.load(fh).get("mm_per_unit")
    return None if v is None else float(v)


def template_path() -> Path:
    return WORK_ROOT / "template_lmk7.json"


def scan_face_dir() -> Path:
    return WORK_ROOT / "scan_face"


def recon_face_dir(method: str) -> Path:
    return WORK_ROOT / "recon_face" / method


OPS_SUFFIX = "_withops_areanorm"


def scan_face_ops_dir() -> Path:
    """Unit-area operators (k_eig 128) of scan_face, for the joint model."""
    return WORK_ROOT / f"scan_face{OPS_SUFFIX}"


def recon_face_ops_dir(method: str) -> Path:
    return WORK_ROOT / f"recon_face{OPS_SUFFIX}" / method


def official_csv_path(method: str) -> Path:
    return OUT_ROOT / f"now_official_{method}.csv"


def metrical_csv_path(method: str) -> Path:
    return OUT_ROOT / f"now_metrical_{method}.csv"


def gt_csv_path(metric: str, method: str) -> Path:
    """One row per reconstruction, against the scan of the subject."""
    return OUT_ROOT / f"gt_{metric}_{method}.csv"


def pair_matrix_path(metric: str, method: str) -> Path:
    """(n, n) matrix of the distances between the reconstructions of a method: outside the repo."""
    return WORK_ROOT / "pairs" / f"{metric}_{method}.npz"


# ------------------------------------------------------------------------- I/O

def load_pp(path: Path):
    """The 7 landmarks of a MeshLab .pp, in the order of the file (attribute name 0..6)."""
    import numpy as np

    pts = {}
    for m in re.finditer(r'<point\s+([^>]*)/>', path.read_text()):
        attrs = dict(re.findall(r'(\w+)="([^"]*)"', m.group(1)))
        pts[int(attrs["name"])] = [float(attrs["x"]), float(attrs["y"]), float(attrs["z"])]
    if sorted(pts) != list(range(7)):
        raise ValueError(f"{path}: expected the points 0..6, found {sorted(pts)}")
    return np.asarray([pts[k] for k in range(7)], dtype=np.float64)


def load_recon(method: str, name: str):
    """(right-handed V, F, 7 right-handed landmarks) of a reconstruction, in the units of the method.

    y is negated only for the meshes in image space (``coordinate_system`` of the WS3b
    runners, "image pixels: ..."); MICA returns the canonical FLAME shape, already right-handed.
    """
    import numpy as np

    d = recon_dir(method)
    with np.load(d / f"{name}.npz") as z:
        V = np.array(z["V"], dtype=np.float64)
        F = np.asarray(z["F"], dtype=np.int64)
    with open(d / f"{name}.json", encoding="utf-8") as fh:
        meta = json.load(fh)
    lmk = np.asarray(meta["landmarks_68"], dtype=np.float64)[list(LMK7_IBUG)]
    if meta["coordinate_system"].startswith("image pixels"):
        V[:, 1] *= -1.0
        lmk[:, 1] *= -1.0
    return V, F, lmk


def load_scan(subject: str):
    """(V, F, 7 landmarks) of the scan, in mm."""
    import igl
    import numpy as np

    obj, pp = scan_paths(subject)
    V, F = igl.read_triangle_mesh(str(obj))
    return np.asarray(V, dtype=np.float64), np.asarray(F, dtype=np.int64), load_pp(pp)


# ------------------------------------------------------------------------- geometry

def similarity_to(src, dst, scaling: bool = True):
    """(s, R, t) with dst ~ s * src @ R + t, without reflection (fg_metrics.procrustes_transform);
    ``scaling=False``: s = 1, rigid transformation."""
    import sys

    sys.path.insert(0, str(REPO_ROOT / "faceBench" / "latentVSpipeline"))
    import fg_metrics as fg

    return fg.procrustes_transform(src, dst, scaling=scaling)


def build_template(landmarks: list, n_iter: int = 20):
    """Generalized Procrustes mean of the 7 landmarks, centered, in mm.

    Each iteration aligns all sets to the current mean (similarity) and recomputes the
    mean; at the end the mean is brought back to the mean centroid size of the starting
    sets, so the canonical frame stays in millimetres.
    """
    import numpy as np

    sets = [np.asarray(L, dtype=np.float64) for L in landmarks]
    size = float(np.mean([np.linalg.norm(L - L.mean(0)) for L in sets]))
    mean = sets[0] - sets[0].mean(0)
    for _ in range(n_iter):
        aligned = []
        for L in sets:
            s, R, t = similarity_to(L, mean)
            aligned.append(s * L @ R + t)
        new = np.mean(aligned, axis=0)
        new -= new.mean(0)
        new *= size / np.linalg.norm(new)
        if np.abs(new - mean).max() < 1e-9:
            mean = new
            break
        mean = new
    return mean


def to_canonical(V, lmk, template, scaling: bool = True):
    """Mesh and landmarks in the template frame, with the similarity from ITS landmarks (``scaling=False``: only
    rotation and translation, the size remains that of the mesh)."""
    s, R, t = similarity_to(lmk, template, scaling)
    return s * V @ R + t, s * lmk @ R + t, s


def now_mask(lmk):
    """``compute_mask`` of now_evaluation/scan2mesh_computations.py, rewritten identically."""
    import numpy as np

    nose_bottom = lmk[4]
    nose_bridge = (lmk[1] + lmk[2]) / 2.0
    centre = nose_bottom + 0.3 * (nose_bridge - nose_bottom)
    outer_eye_dist = float(np.linalg.norm(lmk[0] - lmk[3]))
    nose_dist = float(np.linalg.norm(nose_bridge - nose_bottom))
    return centre, 1.4 * (outer_eye_dist + nose_dist) / 2.0


# ------------------------------------------------------------------------- csv

def write_rows(path: Path, fields, rows: list[dict], **params) -> None:
    """csv plus json sidecar with the parameters, as ws3b_common.write_rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{row[k]:.10g}" if isinstance(row.get(k), float) else row.get(k, ""))
                             for k in fields})
    path.with_suffix(".json").write_text(
        json.dumps({"n_rows": len(rows), "params": params}, indent=2, default=str), encoding="utf-8")


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))

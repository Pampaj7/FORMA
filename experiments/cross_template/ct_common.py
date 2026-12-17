"""Cross-template benchmark (experiments/cross_template/PLAN.md): paths, sources, templates, mesh I/O.

All the code of the GTs, of the unified maps, of the NICP and of the baselines is imported unchanged:
``v3_work/unified_gt`` (ugt, domains, shapes, make_eval_gt, nicp), ``v3_work/canonical_gt`` (cgt: GT-F frame),
``experiments/baselines_mm/blmm`` (subjects of the views, meshes, frame in mm), ``v3_work/stream/sources`` (templates of the 3DMMs
of the stream).

Working frame: GT-F of E12 in mm (``cgt.Canon.to_F`` = ``blmm.to_mm``: u_d R_d p + t_d), +z out of the face.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[1]
for _p in (REPO / "v3_work/unified_gt", REPO / "v3_work/canonical_gt", REPO / "experiments/baselines_mm",
           REPO / "v3_work/stream", REPO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ugt as C  # noqa: E402
import domains  # noqa: E402

OUT = REPO / "experiments/runs/evidence/cross_template"
DATA = REPO / "datasets/CROSS_TEMPLATE"            # transferred meshes, templates, cache (outside git)
TPL_DIR = DATA / "templates"
MESH_DIR = DATA / "meshes"
CACHE = DATA / "cache"

# source -> (blmm view, domain of the map and of the frame, GT set, bootstrap seed of fm_eval)
SOURCES = {"hifi3d": ("hifi3d", "hifi3d", "hifi3d", 990708),
           "facescape": ("facescape", "facescape", "facescape", 796786),
           "faceverse": ("faceverse_neutral", "faceverse", "faceverse", 271049)}
# template -> how it is built (ct_transfer.build_template)
TEMPLATES = ("hifi3d", "facescape", "faceverse", "bfm", "bfm2019", "flame2023", "gnm", "ict", "multiface")
EVAL_VIEW_TEMPLATES = {"hifi3d": "hifi3d", "facescape": "facescape", "faceverse": "faceverse_neutral"}
STREAM_TEMPLATES = ("bfm2019", "flame2023", "gnm", "ict")

VARIANTS = ("common", "full")          # common support (main, PLAN E2c) and whole patch of the template
# transfer (PLAN sect. 3 and amendments E4, E2c)
HOLDOUT_FRACTION, HOLDOUT_SEED = 0.2, 1234
MISFIT_MM = 2.0                     # supported vertex more than 2 mm from the source: misfit (removed from the mesh)
COMMON_MM = 5.0                     # crop to the common region: maximum distance from the surface of the unified points
# exclusion threshold (E4)
EXCL_P95_MM, EXCL_MISFIT, EXCL_HELD_MM = 1.0, 0.01, 2.0
HOLE_FLOOR = 0.005                  # E4c: tau of the hole = max(0.005, 2 x p99 on the self-transfers)
FLAG_MEDIAN_MM = 0.3
CODE_VERSION = "e1-e9+e4b"              # transfers with the code of the amendments (redone if different)
# connectivities seen in training per encoder (PLAN E3); ``<native>_nicp`` counts as its template
SEEN = {"compact_s1234": {"bfm", "ict", "gnm"}, "compact_s2345": {"bfm", "ict", "gnm"},
        "open": {"gnm", "ict", "flame2023"}, "full": {"hifi3d", "bfm2019", "flame2023", "gnm", "ict"}}


def base_template(t: str) -> str:
    return t[:-5] if t.endswith("_nicp") else t


def templates_of(source: str) -> list[str]:
    """The 10 templates of a source: the 9 of section 2 and the self-transfer ``<native>_nicp`` (E2a)."""
    return list(TEMPLATES) + [f"{SOURCES[source][1]}_nicp"]


def mesh_name(sid: str, template: str) -> str:
    return f"{sid}__{template}"


def mesh_dir(source: str, variant: str) -> Path:
    return MESH_DIR / source / variant


def mesh_path(source: str, sid: str, template: str, variant: str) -> Path:
    return mesh_dir(source, variant) / f"{mesh_name(sid, template)}.npz"


def rec_path(source: str, sid: str, template: str) -> Path:
    """json of the transfer (residuals of both variants)."""
    return MESH_DIR / source / "records" / f"{mesh_name(sid, template)}.json"


def mesh_hash(path: Path) -> str:
    import hashlib
    return hashlib.sha1(path.read_bytes()).hexdigest()[:16]


def save_mesh(path: Path, V: np.ndarray, F: np.ndarray, **extra) -> None:
    C.save_npz(path, V=np.asarray(V, dtype=np.float64), F=np.asarray(F, dtype=np.int32), **extra)


def load_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as z:
        return np.asarray(z["V"], dtype=np.float64), np.asarray(z["F"], dtype=np.int64)


def mean_normal_z(V: np.ndarray, F: np.ndarray) -> float:
    """z of the area-weighted mean normal (> 0 = outward, like the stream; me_normals)."""
    n = C.face_normals(V, F, unit=False)
    return float(n.sum(0)[2] / np.linalg.norm(n, axis=1).sum())


def subjects(source: str) -> list[str]:
    """The 100 evaluated subjects of the benchmark view (``blmm.subjects``, seed 1234), sorted."""
    import blmm
    return sorted(blmm.subjects(SOURCES[source][0]))


def frames() -> dict:
    return json.loads((REPO / "experiments/runs/evidence/e12/frames.json").read_text())["domains"]


def to_F(domain: str, X: np.ndarray) -> np.ndarray:
    """GT-F of E12 (``cgt.Canon.to_F`` without building the space): u R x + t, mm."""
    f = frames()[domain]
    return f["u"] * np.asarray(X, dtype=np.float64) @ np.asarray(f["R"]).T + np.asarray(f["t"])


def save_json(path: Path, obj) -> None:
    C.save_json(path, obj)


def threads1() -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")

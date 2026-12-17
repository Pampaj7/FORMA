"""Paths, captures and reading of the Ava-256 files (Martinez et al., Codec Avatar Studio, NeurIPS D&B 2024).

CONFIRMATORY: do not evaluate before the confirmatory protocol (``experiments/ava256/README.md``,
``design notes (not included)``). No model, baseline or metric runs on these data.

LICENSE: CC BY-NC 4.0 (Meta). No data in the repo: raw files, neutrals, GT and views live in ``datasets/AVA256``
(in .gitignore); the repo holds only code, manifests (names and hashes) and aggregate numbers without geometry.

Formats (verified on the downloaded files):
  - registrations ``raw/<capture>/registration_vertices/<frame:06d>.ply``: binary little endian PLY, 7306 vertices
    float32 xyz, no faces (87,790 bytes: header of 118 + 7306 x 12), one file per frame;
  - topology ``meta/face_topology.obj`` (``assets/`` of Meta's repo): 7306 v, 5779 vt, 11,432 triangles
    ``f v/vt``, the same for all captures; vertices not used by any triangle are not part of the surface.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = THIS_DIR.parent
REPO_ROOT = EXPERIMENTS_DIR.parent

DATA_ROOT = REPO_ROOT / "datasets" / "AVA256"
META_DIR = DATA_ROOT / "meta"
RAW_DIR = DATA_ROOT / "raw"
IDS_CSV = META_DIR / "256_ids.csv"
TOPOLOGY_OBJ = META_DIR / "face_topology.obj"
NEUTRAL_DIR = DATA_ROOT / "neutral"          # neutrals per capture (ava_neutral.py)
GT_DIR = DATA_ROOT / "gt"                    # GT FR / SR (ava_gt.py), OUTSIDE datasets/CANONICAL_GT/eval
PATCH_NPZ = DATA_ROOT / "corr" / "patch.npz"  # patch of the views (ava_patch.py)
EVID_DIR = DATA_ROOT / "evidence"            # diagnostics with geometry or renders (never in git)
SUMMARY_DIR = THIS_DIR                       # aggregate numbers in git (small json files, without geometry)

NEUTRAL_SEG = "EXP_neutral_peak"
REPEAT_SEG = "EXP_eye_neutral"
N_VERTS = 7306
N_FACES = 11432
# id<offset + NNNN> like the zero-shot views: outside 900000 HIFI3D, 910000 FaceVerse, 920000 held-out GNM/ICT,
# 930000 FaceScape dev, 940000 FaMoS
ID_OFFSET = 950000
# Fixed calibration split (decision of 11 October, BEFORE any evaluation): the first N_CALIB sids in
# order of sha256(SPLIT_SALT + sid) serve ONLY to estimate the NICP template, the region of fit B, L_d and cs_ref; they stay
# out of the evaluation of all methods. The others are the evaluated subjects.
SPLIT_SALT = "ava256-confermativo-calibrazione-2026-10-11:"
N_CALIB = 56
FROZEN = DATA_ROOT / "FROZEN.json"          # present = GT and views frozen (ava_freeze.py)


def refuse_if_frozen(what: str) -> None:
    """Scripts that write data stop if GT and views are frozen (``ava_freeze.py``)."""
    if FROZEN.exists():
        raise SystemExit(f"{FROZEN}: data frozen, {what} is not rewritten (requires a decision)")


def split_key(sid: str) -> str:
    import hashlib
    return hashlib.sha256((SPLIT_SALT + sid).encode()).hexdigest()


def split() -> dict:
    """{"calibration": [...], "evaluation": [...]} of ava_id, in row order; the rule depends only on the sids."""
    caps = captures()
    order = sorted(caps, key=lambda c: split_key(c["sid"]))
    calib = {c["ava_id"] for c in order[:N_CALIB]}
    return {"calibration": [c["ava_id"] for c in caps if c["ava_id"] in calib],
            "evaluation": [c["ava_id"] for c in caps if c["ava_id"] not in calib]}


def captures() -> list[dict]:
    """The 256 captures in the order of ``256_ids.csv``: ``ava_id`` (avaNNNN, NNNN = row), ``view_id``, ``capture``."""
    rows = list(csv.DictReader(IDS_CSV.read_text().splitlines()))
    out = []
    for k, r in enumerate(rows):
        out.append({"ava_id": f"ava{k:04d}", "view_id": f"id{ID_OFFSET + k:06d}", "sid": r["sid"],
                    "capture": f"{r['mcd']}--{r['mct']}--{r['sid']}"})
    if len({c["sid"] for c in out}) != len(out):
        raise ValueError(f"{IDS_CSV}: repeated sids")
    return out


def index(capture: str, raw_dir: Path = RAW_DIR) -> dict:
    return json.loads((raw_dir / capture / "index.json").read_text())


def frames(capture: str, segment: str, raw_dir: Path = RAW_DIR) -> list[tuple[int, Path]]:
    """(frame, path) of the downloaded PLYs of a segment, in frame order."""
    idx = index(capture, raw_dir)
    out = [(int(Path(f["file"]).stem), raw_dir / capture / f["file"]) for f in idx["files"]
           if f.get("segment") == segment]
    return sorted(out)


def read_ply(path: Path) -> np.ndarray:
    """Vertices (7306, 3) float64 of a registration PLY (header checked)."""
    b = Path(path).read_bytes()
    end = b.index(b"end_header\n") + len(b"end_header\n")
    head = b[:end].decode("ascii").split("\n")
    if head[1] != "format binary_little_endian 1.0" or f"element vertex {N_VERTS}" not in head or \
            [h for h in head if h.startswith("property")] != ["property float x", "property float y", "property float z"]:
        raise ValueError(f"{path}: unexpected PLY header {head}")
    if len(b) - end != N_VERTS * 12:
        raise ValueError(f"{path}: {len(b) - end} bytes of vertices instead of {N_VERTS * 12}")
    return np.frombuffer(b[end:], dtype="<f4").reshape(N_VERTS, 3).astype(np.float64)


def topology() -> np.ndarray:
    """Triangles (11432, 3) int64, 0-based, from the vertex indices of the ``f v/vt v/vt v/vt`` lines."""
    F, nv = [], 0
    for line in TOPOLOGY_OBJ.read_text().splitlines():
        if line.startswith("v "):
            nv += 1
        elif line.startswith("f "):
            c = line.split()[1:]
            if len(c) != 3:
                raise ValueError(f"{TOPOLOGY_OBJ}: non-triangular face")
            F.append([int(x.split("/")[0]) - 1 for x in c])
    F = np.asarray(F, dtype=np.int64)
    if nv != N_VERTS or len(F) != N_FACES or F.min() < 0 or F.max() >= N_VERTS:
        raise ValueError(f"{TOPOLOGY_OBJ}: {nv} vertices, {len(F)} triangles")
    return F


def topology_template() -> np.ndarray:
    """The vertices (7306, 3) of Meta's obj (a reference shape of the topology, NOT a subject of the set)."""
    V = [[float(x) for x in line.split()[1:4]] for line in TOPOLOGY_OBJ.read_text().splitlines()
         if line.startswith("v ")]
    return np.asarray(V, dtype=np.float64)

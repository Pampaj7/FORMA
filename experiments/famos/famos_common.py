"""Paths, split and reading of the FaMoS files (Bolkart et al., TEMPEH, CVPR 2023).

LICENSE: FaMoS is MPI, non-commercial research only. No FaMoS data in the repo: the raw files live in
``external_data/famos`` and everything derived from them (subsampled frames, patches, operators,
embeddings) in ``datasets/FAMOS``; both folders are in .gitignore. In the repo (``experiments/famos``,
``experiments/runs/evidence/famos``) only code, the split (names of the subjects) and aggregate numbers.

Formats of the raw files (verified on disk):
  - registrations ``registrations/FaMoS_subject_NNN/<sequence>/<sequence>.NNNNNN.ply``: binary little
    endian ply, 5023 float32 xyz vertices and 9976 triangles (uchar list + 3 int32), i.e. the
    FLAME 2020 topology, at 60 fps;
  - test scans ``scans/FaMoS_subject_NNN/<sequence>/<sequence>.NNNNNN.obj``: text obj files with
    ~110k vertices in mm, a subset of ~20 frames per sequence, each with the registration
    of the same frame (same name).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = THIS_DIR.parent
REPO_ROOT = EXPERIMENTS_DIR.parent

RAW_ROOT = REPO_ROOT / "external_data" / "famos" / "extracted"
REG_DIR = RAW_ROOT / "registrations" / "registrations"
SCAN_DIR = RAW_ROOT / "test_scans" / "scans"
SPLIT_JSON = THIS_DIR / "split.json"
OUT_ROOT = REPO_ROOT / "datasets" / "FAMOS"
EVID_DIR = EXPERIMENTS_DIR / "runs" / "evidence" / "famos"

# Subsampled frames and neutral shape: datasets/FAMOS/{train,test}/<subject>.npz
TRAIN_DIR = OUT_ROOT / "train"
TEST_DIR = OUT_ROOT / "test"
FLAME_FACES = OUT_ROOT / "flame_faces.npy"
# Real test set (format of the views of experiments/zs3dmm): datasets/FAMOS/test_view
VIEW_DIR = OUT_ROOT / "test_view"
# id<offset + NNN> like the zero-shot views: outside 900000 HIFI3D, 910000 FaceVerse, 920000 GNM/ICT
# held-out, 930000 FaceScape dev
ID_OFFSET = 940000

# Embedding of the 68 iBUG landmarks on FLAME 2020 (DECA/MICA format: full_lmk_faces_idx / bary_coords)
FLAME_LMK_EMBEDDING = REPO_ROOT / "external" / "MICA" / "data" / "FLAME2020" / "landmark_embedding.npy"

SUBJ_RE = re.compile(r"^FaMoS_subject_(\d{3})$")
FRAME_RE = re.compile(r"^(?P<seq>.+)\.(?P<frame>\d{6})\.(?:ply|obj)$")
N_VERTS = 5023
N_FACES = 9976


def load_split() -> dict:
    s = json.loads(SPLIT_JSON.read_text())
    assert not set(s["train"]) & set(s["test"]), "split: TRAIN and TEST not disjoint"
    return s


def subject_num(subject: str) -> int:
    m = SUBJ_RE.match(subject)
    if not m:
        raise ValueError(f"unexpected subject name: {subject}")
    return int(m.group(1))


def view_id(subject: str) -> str:
    """``FaMoS_subject_<id>`` -> ``id940NNN`` (the subject of the eval views)."""
    return f"id{ID_OFFSET + subject_num(subject):06d}"


def frames_of(seq_dir: Path, ext: str) -> list[tuple[int, Path]]:
    """(frame number, file) of the sequence, in frame order."""
    out = []
    for p in seq_dir.iterdir():
        m = FRAME_RE.match(p.name)
        if m and p.suffix == f".{ext}" and m["seq"] == seq_dir.name:
            out.append((int(m["frame"]), p))
    return sorted(out)


def reg_path(subject: str, seq: str, frame: int) -> Path:
    return REG_DIR / subject / seq / f"{seq}.{frame:06d}.ply"


def scan_path(subject: str, seq: str, frame: int) -> Path:
    return SCAN_DIR / subject / seq / f"{seq}.{frame:06d}.obj"


# ------------------------------------------------------------------------------ ply FLAME

_HEADER = None


def _ply_header(raw: bytes) -> int:
    """Data offset; checks that the header is the expected one (5023 float vertices, 9976 faces)."""
    end = raw.find(b"end_header\n")
    if end < 0:
        raise ValueError("ply without end_header")
    head = raw[:end].decode("ascii")
    if ("binary_little_endian" not in head or f"element vertex {N_VERTS}" not in head
            or f"element face {N_FACES}" not in head or "property float x" not in head):
        raise ValueError(f"unexpected ply header:\n{head}")
    return end + len("end_header\n")


def read_reg(path: Path, with_faces: bool = False):
    """Vertices (5023, 3) float32 of a registration; with ``with_faces`` also F (9976, 3) int32."""
    raw = Path(path).read_bytes()
    off = _ply_header(raw)
    V = np.frombuffer(raw, dtype="<f4", count=3 * N_VERTS, offset=off).reshape(N_VERTS, 3).copy()
    if not with_faces:
        return V
    rec = np.frombuffer(raw, dtype=np.dtype([("n", "u1"), ("i", "<i4", (3,))]), count=N_FACES,
                        offset=off + 12 * N_VERTS)
    if not (rec["n"] == 3).all():
        raise ValueError(f"{path}: non-triangular faces")
    return V, rec["i"].astype(np.int32)


def read_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(V float64, F int64) of a scan: only ``v`` and ``f`` lines (vertex indices before '/')."""
    V, F = [], []
    with open(path, "r") as fh:
        for line in fh:
            if line.startswith("v "):
                V.append(line[2:].split()[:3])
            elif line.startswith("f "):
                idx = [int(t.split("/")[0]) for t in line[2:].split()]
                for k in range(1, len(idx) - 1):          # fan, if there were polygons
                    F.append((idx[0], idx[k], idx[k + 1]))
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    F = np.where(F > 0, F - 1, F + len(V))                # obj: 1-based, negative relative
    return V, F


# ------------------------------------------------------------------------------ landmarks

def flame_lmk68() -> tuple[np.ndarray, np.ndarray]:
    """(faces (68,), barycentrics (68, 3)) of the 68 iBUG landmarks on the FLAME 2020 topology."""
    d = np.load(FLAME_LMK_EMBEDDING, allow_pickle=True, encoding="latin1")[()]
    fi = np.asarray(d["full_lmk_faces_idx"]).reshape(-1).astype(np.int64)
    bc = np.asarray(d["full_lmk_bary_coords"]).reshape(-1, 3).astype(np.float64)
    if len(fi) != 68:
        raise ValueError(f"{FLAME_LMK_EMBEDDING}: expected 68 landmarks, found {len(fi)}")
    return fi, bc


def landmarks(V: np.ndarray, F: np.ndarray, fi: np.ndarray, bc: np.ndarray, which) -> np.ndarray:
    """Landmarks ``which`` (iBUG indices) on the FLAME mesh (V, F)."""
    tri = np.asarray(V, dtype=np.float64)[np.asarray(F)[fi[list(which)]]]     # (k, 3, 3)
    return np.einsum("kvd,kv->kd", tri, bc[list(which)])

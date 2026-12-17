"""Community evaluation protocols (original NoW, metrical NoW, REALY, Stirling/ESRC) as distances between
two meshes: shared part.

Views, meshes in mm, landmarks, pairs, paths and outputs of ``pr_landmarks.py``, ``pr_run.py`` and ``pr_eval.py``.
Infrastructure of ``experiments/baselines_mm`` imported, not copied: views and subjects (``blmm.VIEWS``, ``blmm.subjects``),
mm in the canonical frame (``blmm.to_mm``: ONE transformation per domain), FaMoS TEST meshes (``bp.meshes``).

View = list of meshes (subject, topology, path) + frame in mm + the landmark domain. The known views are
those of the unified matrix (HIFI3D, FaceScape dev, FaceVerse with expressions and neutral: 100 evaluated subjects x 6
topologies, crop included; FaMoS TEST: the 15 gallery scans). A new domain (e.g. Ava-256) enters WITHOUT
modifying the code with ``--spec <json>``:

    {"name": "ava256", "dir": "datasets/AVA256/eval_view/npz", "subjects": [...] | "subjects_file": "...",
     "topologies": ["crop", "down8k", "noisy", "original", "remesh", "up60k"],
     "frame": {"u": 1.0, "R": [[1,0,0],[0,1,0],[0,0,1]], "t": [0,0,0]},
     "landmarks": {"template": "<npz with V, F: template in the frame of the data>", "corr": "<npz with vidx, bary: map
                   FLAME region -> template, like datasets/UNIFIED_GT/corr/>", "snap_dir": "<folder of the originals
                   of NOT evaluated subjects>", "snap_subjects": [...]}}

(meshes ``<dir>/<subject>_GTready_<topology>.npz`` with ``V``, ``F``; ``frame``: V_mm = u R V + t; ``landmarks``: the
inputs of ``pr_landmarks.py define``, which writes the landmark definition of the domain). With ``"out": {"work",
"evidence"}`` (``use_roots``) intermediates, plug-ins, evidence and landmark definition of the domain go into
``<work>/protocols`` and ``<evidence>/protocols``, separate from those of the development domains.

Meshes in mm (``mm_mesh``): only the referenced vertices, NOT centred (the protocols estimate the translation; the origin is
that of the canonical frame, the FLAME mean). The native coordinates stay available for the landmark indices.

Pairs (``pairs``): all the unordered pairs i < j of different subjects and different topologies (the 148,500 of
all_cross per view, crop included); with a single topology (FaMoS) all the pairs of different subjects. Each
protocol is asymmetric (A predicted, B reference): the distance of the pair is the MEAN OF THE TWO DIRECTIONS,
d(a, b) = (e(A = a, B = b) + e(A = b, B = a)) / 2; ``pr_run.py`` computes the ordered pairs.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
EXPERIMENTS = THIS.parents[1]
REPO = EXPERIMENTS.parent
for _p in (EXPERIMENTS / "baselines_mm", EXPERIMENTS / "baselines_param", REPO / "v2_work" / "phase0", EXPERIMENTS / "famos",
           EXPERIMENTS / "recon", REPO / "v3_work" / "unified_gt"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import blmm  # noqa: E402

EXT = Path(os.environ.get("PR_EXT", Path.home() / "ext" / "protocols"))
CLONES = EXT / "cloni"                     # official clones (outside the repo), commits in CLONE_COMMITS
REALY_DATA = CLONES / "REALY" / "data"
CLONE_COMMITS = {"now_evaluation": "7bd149850a5cad431a488857f1dc774e1eb533c9",
                 "REALY": "3f13e9adcac8cbcfd4ac7db23e2c7c4f63174e8a",
                 "fg2018-competition": "3bbbdefb53001cd3736137af7c4f39686fb691b5"}

WORK = EXPERIMENTS / "runs" / "protocols"                   # intermediates (prep, parts): outside the plug-in folders
PLUGIN_ROOT = EXPERIMENTS / "runs" / "evidence" / "competitors_new"
EVID = EXPERIMENTS / "runs" / "evidence" / "protocols"      # Spearman, deltas, checks, results.md
DEFS = THIS / "landmarks"                            # landmark definition per domain (indices, in git)
DEFS_NPZ = WORK / "defs"                             # 85 points and per-vertex regions (outside git)

VIEWS = ("hifi3d", "facescape", "faceverse", "faceverse_neutral", "famos")
SYNTH = VIEWS[:4]
METHODS = ("now_original", "now_metrical", "realy", "stirling")
LABEL = {"now_original": "NoW original (Procrustes + ICP with scale)",
         "now_metrical": "NoW metrical / MICA (Procrustes without scale + ICP rigido)",
         "realy": "REALY (gICP with scale + rICP per region + nICP)",
         "stirling": "Stirling/ESRC (Procrustes with scale, RMSE)"}
FAMILY = "community protocols"
# 7 NoW / Stirling landmarks (scans_lmks_onlypp): ex_r, en_r, en_l, ex_l, subnasale, ch_r, ch_l = iBUG 36, 39, 42, 45,
# 33, 48, 54 (now_common.LMK7_IBUG; REALY utils/util.py:51 "seven_keypoints")
LMK7 = (36, 39, 42, 45, 33, 48, 54)
LMK7_NAMES = ("ex_r", "en_r", "en_l", "ex_l", "subnasale", "ch_r", "ch_l")
# REALY regions (main.py:177): per-vertex labels 1..4, 0 = outside
REGIONS = ("nose", "mouth", "forehead", "cheek")


# ------------------------------------------------------------------------------------------- views

def view(name: str, spec: Path | None = None) -> dict:
    """{name, lm_domain, items [(subject, topology, path)], frame | None, spec | None}."""
    if spec is not None:
        s = json.loads(Path(spec).read_text())
        d = Path(s["dir"]) if Path(s["dir"]).is_absolute() else REPO / s["dir"]
        subj = s.get("subjects") or json.loads(Path(s["subjects_file"]).read_text())
        items = [(str(x), t, d / f"{x}_GTready_{t}.npz") for x in sorted(subj) for t in s["topologies"]]
        return {"name": s["name"], "lm_domain": s["name"], "items": items, "frame": s["frame"], "spec": s}
    import bp
    if name == "famos":
        items = bp.meshes("famos")
    else:
        items = [(x, t, blmm.mesh_path(name, x, t)) for x in blmm.subjects(name) for t in blmm.TOPOLOGIES]
    return {"name": name, "lm_domain": blmm.VIEWS[name]["domain"], "items": items, "frame": None, "spec": None}


def unit_of(v: dict) -> float:
    """mm per native unit (``u`` of the frame of the domain)."""
    if v["frame"] is not None:
        return float(v["frame"]["u"])
    if v["name"] == "famos":
        return 1.0
    return float(json.loads(blmm.FRAMES_JSON.read_text())["domains"][v["lm_domain"]]["u"])


def to_mm(v: dict, V: np.ndarray, path: Path) -> np.ndarray:
    if v["frame"] is None:
        return blmm.to_mm(v["name"], V, Path(path).stem)
    f = v["frame"]
    return float(f["u"]) * V @ np.asarray(f["R"], dtype=np.float64).T + np.asarray(f["t"], dtype=np.float64)


def mm_mesh(v: dict, path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(V mm on the referenced vertices, renumbered F, indices of the vertices kept in the mesh on disk)."""
    V, F = blmm.load_raw(path)
    used = np.unique(F)
    remap = -np.ones(len(V), dtype=np.int64)
    remap[used] = np.arange(len(used))
    return to_mm(v, V[used], path), remap[F], used


def pairs(items: list) -> tuple[np.ndarray, np.ndarray]:
    """Pairs i < j of different subjects and different topologies (a single topology: different subjects)."""
    s = np.asarray([x for x, _, _ in items])
    t = np.asarray([y for _, y, _ in items])
    i, j = np.triu_indices(len(items), 1)
    keep = s[i] != s[j]
    if len(set(t)) > 1:
        keep &= t[i] != t[j]
    return i[keep], j[keep]


def use_roots(spec: Path | None) -> None:
    """Output folders of a domain from spec with ``out`` (see above); without spec or without ``out`` nothing changes.
    To be called before every read or write (the modules read ``pc.WORK`` etc. at the time of use)."""
    global WORK, PLUGIN_ROOT, EVID, DEFS, DEFS_NPZ
    if spec is None:
        return
    out = json.loads(Path(spec).read_text()).get("out")
    if not out:
        return
    rp = lambda p: Path(p) if Path(p).is_absolute() else REPO / p  # noqa: E731
    WORK = rp(out["work"]) / "protocols"
    PLUGIN_ROOT = WORK / "plugin"
    EVID = rp(out["evidence"]) / "protocols"
    DEFS, DEFS_NPZ = EVID / "landmarks", WORK / "defs"


# ------------------------------------------------------------------------------------------- landmarks

def lm_def(domain: str) -> dict:
    """Landmark definition of the domain (``pr_landmarks.py define``): iBUG 68 indices (FLAME 2020 embedding of
    DECA/MICA) and the 85 of REALY on the original topology, plus the per-vertex region labels (npz outside git)."""
    d = json.loads((DEFS / f"{domain}.json").read_text())
    with np.load(DEFS_NPZ / f"{domain}.npz") as z:
        d["labels"] = np.asarray(z["labels"], dtype=np.int8)
    return d


def prep_path(vname: str) -> Path:
    return WORK / "prep" / f"{vname}.npz"


def read_prep(vname: str) -> dict:
    with np.load(prep_path(vname), allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


# ------------------------------------------------------------------------------------------- outputs

def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=_json_default) + "\n")
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def plugin_json(method: str) -> None:
    """``<method>/fm_plugin.json`` for ``experiments/full_matrix/fm_eval.py``: one ``mm`` reading (the distance of the protocol
    on the meshes in mm, as the community computes it), compared with BOTH GTs."""
    atomic_json(PLUGIN_ROOT / method / "fm_plugin.json", {
        "label": LABEL[method], "family": FAMILY,
        "readings": {"mm": {"label": f"{LABEL[method]}, mm (mean of the two directions)", "gt": ["fr", "sr"]}}})


def write_view(method: str, vname: str, items: list, D: np.ndarray, extra: dict, info: dict) -> None:
    """``<method>/<view>.npz`` (``subjects``, ``topologies``, ``paths``, symmetric ``D_mm``, NaN where not computed,
    + ``extra`` with keys that do NOT start with ``D``: the loader would read every ``D_*`` as a reading),
    ``<method>/<view>.json``, ``<method>/fm_plugin.json``, ``<method>/pairs_<view>.csv`` (outside git)."""
    if any(k == "D" or k.startswith("D_") for k in extra):
        raise ValueError("extra keys that the loader would read as readings")
    subj = np.asarray([x for x, _, _ in items])
    topo = np.asarray([t for _, t, _ in items])
    blmm.atomic_savez(PLUGIN_ROOT / method / f"{vname}.npz", subjects=subj, topologies=topo,
                      paths=np.asarray([blmm.rel(p) for _, _, p in items]), D_mm=D, **extra)
    atomic_json(PLUGIN_ROOT / method / f"{vname}.json", info)
    plugin_json(method)
    i, j = pairs(items)
    csv = PLUGIN_ROOT / method / f"pairs_{vname}.csv"
    tmp = csv.with_name(f".{csv.name}.{os.getpid()}.tmp")
    with open(tmp, "w") as fh:
        fh.write("subject_a,topology_a,subject_b,topology_b,mm\n")
        for a, b, x in zip(i, j, D[i, j]):
            fh.write(f"{subj[a]},{topo[a]},{subj[b]},{topo[b]},{x:.9g}\n")
    os.replace(tmp, csv)


def stamp() -> dict:
    return {"host": os.uname().nodename, "job": os.environ.get("SLURM_JOB_ID", "none"),
            "date": time.strftime("%Y-%m-%d %H:%M:%S")}

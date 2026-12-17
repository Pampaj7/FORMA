"""Gromov-Wasserstein (POT) and perceptual features on renders (DINOv2, CLIP, LPIPS, DreamSim): shared part.

Views, meshes in mm, size, pairs and outputs of ``gp_gw.py``, ``gp_percettivi.py`` and ``gp_eval.py``. Infrastructure of
``experiments/baselines_mm`` imported, not copied: views and subjects (``blmm.VIEWS``, ``blmm.subjects``), mm in the canonical
frame (``blmm.to_mm``: ONE transformation per domain, no GT rigid alignment), L_d and CS_ref (``blmm.params``),
robust centroid size (``blmm.mesh_scalars``, cache ``blmm.scalars_of``), pilot meshes (``blmm.template_subjects``).

View = list of meshes (subject, topology, path) + frame in mm + (L_d, CS_ref). The known views are those of
``bp.VIEWS`` (HIFI3D, FaceScape dev, FaceVerse with expressions and neutral: 100 evaluated subjects x 6 topologies, crop
included; FaMoS TEST: the 15 gallery scans, ``bp.meshes("famos")``). A new domain (e.g. Ava-256) enters
WITHOUT modifying the code with ``--spec <json>``:

    {"name": "ava256", "dir": "datasets/AVA256/eval_view/npz", "subjects": [...] | "subjects_file": "...",
     "topologies": ["crop", "down8k", "noisy", "original", "remesh", "up60k"],
     "frame": {"u": 1.0, "R": [[1,0,0],[0,1,0],[0,0,1]], "t": [0,0,0]}, "L": <mm>, "cs_ref": <mm>}

(meshes ``<dir>/<subject>_GTready_<topology>.npz`` with ``V``, ``F``; ``frame``: V_mm = u R V + t towards the canonical
frame, +y up, face towards +z; ``L`` and ``cs_ref`` from the calibration subjects, like ``blmm.params``).

Meshes in mm (``mm_mesh``): referenced vertices, centred on the area-weighted barycentre (barycentric areas of the mesh
as it is). Size (``size_of``): the ROBUST centroid size of ``blmm.mesh_scalars`` (areas of the low-pass geometry), from the
cache of the view if present, otherwise computed. Mode ``fr``: mm as they are; mode ``sr``: x CS_ref / CS_i (the
normalization of the ``cs`` mode of blmm, "mm at the reference size").

Pairs (``pairs``): all the unordered pairs i < j of different subjects and different topologies (the 148,500 of all_cross
per view, crop included); with a single topology (FaMoS) all the pairs of different subjects. The distances are
symmetric: row (a, b) and row (b, a) of all_cross read the same cell.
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
for _p in (EXPERIMENTS / "baselines_mm", EXPERIMENTS / "baselines_param", REPO / "v2_work" / "phase0"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import blmm  # noqa: E402

OUT = EXPERIMENTS / "runs" / "evidence" / "competitors_new"
WORK = EXPERIMENTS / "runs" / "gw_percettivi"      # intermediates and pilot (outside git and outside the plug-ins of competitors_new)
VIEWS = ("hifi3d", "facescape", "faceverse", "faceverse_neutral", "famos")          # bp.VIEWS
PILOT_VIEWS = ("hifi3d", "facescape", "faceverse", "faceverse_neutral")            # bp.PILOT_VIEWS
PILOT_SUBJECTS = 12                       # first NOT evaluated subjects of blmm.template_subjects per view
MODES = ("fr", "sr")
METHODS = ("gw", "dinov2", "clip", "lpips", "dreamsim")
LABEL = {"gw": "Gromov-Wasserstein (POT)", "dinov2": "DINOv2 ViT-S/14 on render", "clip": "CLIP ViT-B/32 on render",
         "lpips": "LPIPS alex on render", "dreamsim": "DreamSim ensemble on render"}
MODE_LABEL = {"fr": "mm (FR)", "sr": "a CS_ref (SR)"}
VARIANT_LABEL = {"flat": "shaded per face", "smooth": "shaded with per-vertex normals",
                 "depth": "depth"}
FAMILY = {"gw": "geometric without correspondence", "dinov2": "perceptual on render", "clip": "perceptual on render",
          "lpips": "perceptual on render", "dreamsim": "perceptual on render"}


# ------------------------------------------------------------------------------------------- views

def view(name: str, spec: Path | None = None) -> dict:
    """{name, domain, items [(subject, topology, path)], L, cs_ref, frame | None, scalars (cache or None)}."""
    if spec is not None:
        s = json.loads(Path(spec).read_text())
        d = Path(s["dir"]) if Path(s["dir"]).is_absolute() else REPO / s["dir"]
        subj = s.get("subjects") or json.loads(Path(s["subjects_file"]).read_text())
        items = [(str(x), t, d / f"{x}_GTready_{t}.npz") for x in sorted(subj) for t in s["topologies"]]
        return {"name": s["name"], "domain": s["name"], "items": items, "L": float(s["L"]),
                "cs_ref": float(s["cs_ref"]), "frame": s["frame"], "scalars": None}
    import bp
    prm = blmm.params()["domains"][blmm.VIEWS[name]["domain"]]
    if name == "famos":
        items = bp.meshes("famos")
    else:
        items = [(x, t, blmm.mesh_path(name, x, t)) for x in blmm.subjects(name) for t in blmm.TOPOLOGIES]
    try:
        sc = blmm.scalars_of(name)
    except FileNotFoundError:
        sc = None
    return {"name": name, "domain": blmm.VIEWS[name]["domain"], "items": items, "L": float(prm["L"]),
            "cs_ref": float(prm["cs_ref"]), "frame": None, "scalars": sc}


def pilot_view(name: str) -> dict:
    """The view with the first ``PILOT_SUBJECTS`` NOT evaluated subjects (``blmm.template_subjects``) x 6 topologies, in the
    folder of the evaluated view (like the pilot of ``bp_fit_e1``)."""
    v = view(name)
    ss = blmm.template_subjects(name)[:PILOT_SUBJECTS]
    if set(ss) & set(blmm.subjects(name)):
        raise SystemExit(f"{name}: pilot subjects among the evaluated ones")
    v["items"] = [(x, t, blmm.mesh_path(name, x, t)) for x in ss for t in blmm.TOPOLOGIES]
    v["name"] = f"pilot_{name}"
    return v


def to_mm(v: dict, V: np.ndarray, path: Path) -> np.ndarray:
    if v["frame"] is None:
        return blmm.to_mm(v["name"].removeprefix("pilot_"), V, Path(path).stem)
    f = v["frame"]
    return float(f["u"]) * V @ np.asarray(f["R"], dtype=np.float64).T + np.asarray(f["t"], dtype=np.float64)


def mm_mesh(v: dict, path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(V mm centred on the area-weighted barycentre, F, barycentric vertex areas) on the referenced vertices."""
    V, F = blmm.load_raw(path)
    used = np.unique(F)
    remap = -np.ones(len(V), dtype=np.int64)
    remap[used] = np.arange(len(used))
    V, F = to_mm(v, V[used], path), remap[F]
    w = blmm.vertex_areas(V, F)
    return V - (w @ V) / w.sum(), F, w


def size_of(v: dict, path: Path, V: np.ndarray, F: np.ndarray) -> tuple[float, str]:
    """Robust centroid size (mm) and its source (cache of the view or computed with ``blmm.mesh_scalars``)."""
    sc = v["scalars"]
    if sc is not None and rel(path) in sc:
        return float(sc[rel(path)]["cs"]), "cache"
    return float(blmm.mesh_scalars(V, F)["cs"]), "computed"


def pairs(items: list) -> tuple[np.ndarray, np.ndarray]:
    """Pairs i < j of different subjects and different topologies (a single topology: different subjects)."""
    s = np.asarray([x for x, _, _ in items])
    t = np.asarray([y for _, y, _ in items])
    i, j = np.triu_indices(len(items), 1)
    keep = s[i] != s[j]
    if len(set(t)) > 1:
        keep &= t[i] != t[j]
    return i[keep], j[keep]


# ------------------------------------------------------------------------------------------- outputs

def is_pilot(vname: str) -> bool:
    return vname.startswith("pilot_")


def col_dir(method: str, variant: str, vname: str) -> Path:
    """Folder of a variant: ``competitors_new/<method>/<variant>/`` (plug-in of ``fm_eval.py``) for the evaluated
    views, ``WORK/pilota/<method>/<variant>/`` for those of the pilot (never inside ``competitors_new``)."""
    return (WORK / "pilota" if is_pilot(vname) else OUT) / method / variant


def out_npz(method: str, variant: str, vname: str) -> Path:
    return col_dir(method, variant, vname) / f"{vname}.npz"


def write_view(method: str, variant: str, v: dict, D: dict, extra: dict, info: dict) -> None:
    """``<view>.npz`` (``subjects``, ``topologies``, symmetric ``D_fr``, ``D_sr``, NaN where not computed, +
    ``extra``), ``<view>.json`` (``info``) and ``pairs_<view>.csv`` (the pairs of ``pairs``: subject and topology of a
    and b, d_fr, d_sr; outside git by the ``pairs_*.csv`` rule) in the folder of the variant; for the evaluated views
    also ``fm_plugin.json`` (``plugin_json``)."""
    items = v["items"]
    d = col_dir(method, variant, v["name"])
    subj = np.asarray([x for x, _, _ in items])
    topo = np.asarray([t for _, t, _ in items])
    blmm.atomic_savez(d / f"{v['name']}.npz", subjects=subj, topologies=topo,
                      paths=np.asarray([rel(p) for _, _, p in items]),
                      **{f"D_{m}": D[m] for m in MODES}, **extra)
    atomic_json(d / f"{v['name']}.json", info)
    if not is_pilot(v["name"]):
        plugin_json(method, variant)
    i, j = pairs(items)
    csv = d / f"pairs_{v['name']}.csv"
    tmp = csv.with_name(f".{csv.name}.{os.getpid()}.tmp")
    with open(tmp, "w") as fh:
        fh.write("subject_a,topology_a,subject_b,topology_b,d_fr,d_sr\n")
        for a, b, x, y in zip(i, j, D["fr"][i, j], D["sr"][i, j]):
            fh.write(f"{subj[a]},{topo[a]},{subj[b]},{topo[b]},{x:.9g},{y:.9g}\n")
    os.replace(tmp, csv)


def declared(method: str, variant: str) -> bool | None:
    """Is the variant the one declared by the pilot rule? (None: pilot choice not written yet)."""
    p = OUT / "gw" / "pilot_choice.json" if method == "gw" else OUT / "percettivi" / "pilot_choice.json"
    if not p.exists():
        return None
    ch = json.loads(p.read_text())
    return variant == (ch["config"].replace("|", "_") if method == "gw" else ch["choice"][method])


def variant_label(method: str, variant: str) -> str:
    return f"{LABEL[method]} [{VARIANT_LABEL.get(variant, variant)}]"


def plugin_json(method: str, variant: str) -> None:
    """``fm_plugin.json`` of the variant for ``experiments/full_matrix/fm_eval.py`` (which reads only the marked folders):
    label, family, readings ``fr`` -> GT FR and ``sr`` -> GT SR, ``declared`` (the pilot rule)."""
    dec = declared(method, variant)
    lab = variant_label(method, variant) + ("" if dec else " (not declared)" if dec is False else " (scelta da fare)")
    atomic_json(col_dir(method, variant, "") / "fm_plugin.json", {
        "label": lab, "family": FAMILY[method], "declared": dec, "method": method, "variant": variant,
        "readings": {m: {"label": f"{lab}, {MODE_LABEL[m]}", "gt": [m]} for m in MODES}})


def variants(method: str, vname: str) -> list[str]:
    root = (WORK / "pilota" if is_pilot(vname) else OUT) / method
    return sorted(d.name for d in root.iterdir() if (d / f"{vname}.npz").exists()) if root.is_dir() else []


def read_view(method: str, variant: str, vname: str) -> dict:
    with np.load(out_npz(method, variant, vname)) as z:
        return {k: np.asarray(z[k]) for k in z.files}


def rel(path: Path) -> str:
    """Path relative to the repo root if it lies inside, otherwise absolute (new domain outside the repo)."""
    try:
        return blmm.rel(path)
    except ValueError:
        return str(path)


def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def stamp() -> dict:
    return {"host": os.uname().nodename, "job": os.environ.get("SLURM_JOB_ID", "none"),
            "date": time.strftime("%Y-%m-%d %H:%M:%S")}

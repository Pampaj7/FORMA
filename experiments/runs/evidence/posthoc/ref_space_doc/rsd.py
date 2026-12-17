#!/usr/bin/env python3
"""DOCUMENTATION OF THE UNIFIED REFERENCE SPACE (POST HOC, DESCRIPTIVE): checks on the saved maps.

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/ref_space_doc/rsd.py        (rsd.sbatch; CPU)

Read-only access to ``datasets/UNIFIED_GT`` (space of E8, 1,478 points) and to the model assets; no meshes of people.
  1. ``repro`` (first of all): the first GNM identity of ``shapes/gnm.npz`` (id100000) recomputed from scratch: weights of the
     manifest of the shard -> GNM head (template + bases head_*) -> saved map (``vidx_gnm``, ``bary_gnm``) ->
     weighted similarity Procrustes to mu (``shapes.Space.align``) -> s_i = sqrt(w) a_i; comparison with the row
     saved in ``shapes/gnm.npz`` and in ``train/s_train.npz`` (the latter built from the hockey_mask patch of the
     shards, train_gt.py: a path independent of the weights); in addition the FR coordinates of the paper (GT-F frame + robust
     rigid alignment to mu, ``cgt.Canon``) against ``datasets/CANONICAL_GT/train/fr_train.npz``.
  2. ``residual``: for every domain, ``dist_mm`` of ``corr/<d>.npz`` = distance between the FLAME vertex deformed by NICP
     and its closest point on the template (the mapped point), mm at the scale of the FLAME mean (correspond.py:184);
     median / p95 / max over the 1,478 points. Reproduction: the median over the covered vertices of the FLAME region must
     coincide with ``chamfer_mm.region_to_template.median`` of the json (correspond.py:198, 237). In addition Ava-256, which
     has its own map on its 7,306-vertex topology (experiments/ava256/ava_corr.py): aggregates only.
  3. ``flame``: the FLAME map is the identity (one-hot bary on the vertices ``flame_vidx``); so for every mesh in
     FLAME topology (FaMoS included, cgt.py:398) the points are the vertices themselves. Check on the FLAME 2020 mean.
Output: ``rsd.json`` in this folder.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
sys.path.insert(0, str(REPO / "v3_work" / "unified_gt"))

import ugt as C  # noqa: E402
import domains  # noqa: E402
from shapes import SHAPES_DIR, Space  # noqa: E402

GNM_SID = "id100000"
AVA_CORR = REPO / "datasets" / "AVA256" / "corr" / "ava256.npz"
AVA_SUMMARY = REPO / "experiments" / "ava256" / "corr_summary.json"


def repro(sp: Space) -> dict:
    with np.load(SHAPES_DIR / "gnm.npz") as z:
        ids = [str(x) for x in z["ids"]]
        j = ids.index(GNM_SID)
        s_ref = z["s"][j].astype(np.float64)
    w = domains.gnm_weights([GNM_SID])[0]
    tpl = domains.gnm()
    V = tpl["V"] + tpl["basis"][:, :, : len(w)] @ w             # full head, metres
    P = C.bary_interp(V, sp.z["vidx_gnm"], sp.z["bary_gnm"])     # 1,478 points in the frame of the data
    a, scale, _ = sp.align(P[None])
    s_new = sp.svec(a)[0].astype(np.float64)
    a_ref = s_ref.reshape(-1, 3) / sp.sqw[:, None]               # saved aligned coordinates, mm
    out = {"sid": GNM_SID, "n_points": int(len(P)),
           "shapes_gnm": {"s_max_abs": float(np.abs(s_new - s_ref).max()),
                          "coords_max_abs_mm": float(np.abs(a[0] - a_ref).max()),
                          "coords_max_point_dist_mm": float(np.linalg.norm(a[0] - a_ref, axis=1).max())}}
    # FR coordinates of the paper: GT-F frame + robust rigid alignment to mu (train_fr_sr.py:5-8), saved in fr_train.npz
    sys.path.insert(0, str(REPO / "v3_work" / "canonical_gt"))
    from cgt import Canon
    cn = Canon()
    a_fr = cn.rigid_robust(cn.to_F("gnm", P[None]))["a"][0]
    with np.load(REPO / "datasets" / "CANONICAL_GT" / "train" / "fr_train.npz") as z:
        names = [str(x) for x in z["names"]]
        a_ref_fr = z["a"][names.index(GNM_SID)].astype(np.float64).reshape(-1, 3) / sp.sqw[:, None]
    out["fr_train"] = {"coords_max_abs_mm": float(np.abs(a_fr - a_ref_fr).max()),
                       "coords_max_point_dist_mm": float(np.linalg.norm(a_fr - a_ref_fr, axis=1).max())}
    with np.load(C.DATA_ROOT / "train" / "s_train.npz") as z:
        names = [str(x) for x in z["names"]]
        if GNM_SID in names:
            s_tr = z["s"][names.index(GNM_SID)].astype(np.float64)
            a_tr = s_tr.reshape(-1, 3) / sp.sqw[:, None]
            out["s_train"] = {"coords_max_abs_mm": float(np.abs(a[0] - a_tr).max()),
                              "coords_max_point_dist_mm": float(np.linalg.norm(a[0] - a_tr, axis=1).max())}
    return out


def stats(x: np.ndarray) -> dict:
    return {"median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(x.max()), "n": int(len(x))}


def residual(sp: Space) -> dict:
    ridx = sp.z["ridx"]
    out = {}
    for d in domains.DOMAINS:
        with np.load(C.CORR_DIR / f"{d}.npz") as z:
            dist, cov = z["dist_mm"], z["covered"]
        info = json.loads((C.CORR_DIR / f"{d}.json").read_text())
        rec = {"region_1478": stats(dist[ridx]), "all_covered_in_region": int(cov[ridx].all())}
        if "chamfer_mm" in info:
            saved = info["chamfer_mm"]["region_to_template"]["median"]
            rec["repro_chamfer_median"] = {"saved": saved, "recomputed": float(np.median(dist[cov])),
                                           "abs_diff": abs(saved - float(np.median(dist[cov])))}
        out[d] = rec
    # Ava-256: its own map (experiments/ava256/ava_corr.py, same correspond); aggregates only, the file is not included.
    # Reproduction: max over the 1,478 = coverage_unified.dist_mm_max of experiments/ava256/corr_summary.json
    with np.load(AVA_CORR) as z:
        dist, cov = z["dist_mm"], z["covered"]
    saved = json.loads(AVA_SUMMARY.read_text())["coverage_unified"]["dist_mm_max"]
    out["ava256"] = {"region_1478": stats(dist[ridx]), "all_covered_in_region": int(cov[ridx].all()),
                     "repro_unified_max": {"saved": saved, "recomputed": float(dist[ridx].max()),
                                           "abs_diff": abs(saved - float(dist[ridx].max()))}}
    return out


def flame_exact(sp: Space) -> dict:
    vidx, bary, fv = sp.z["vidx_flame"], sp.z["bary_flame"], sp.z["flame_vidx"]
    V = domains.flame()["V"] * 1000.0
    P = C.bary_interp(V, vidx, bary)
    return {"bary_is_onehot_e0": bool(np.array_equal(bary, np.tile([1.0, 0.0, 0.0], (len(bary), 1)))),
            "vidx_col0_equals_flame_vidx": bool(np.array_equal(vidx[:, 0], fv)),
            "map_vs_vertices_max_abs_mm": float(np.abs(P - V[fv]).max())}


def main() -> None:
    sp = Space()
    res = {"label": "POST HOC, descriptive", "n_points": int(len(sp.z["ridx"]))}
    res["repro"] = repro(sp)                       # first of all
    print("[rsd] repro", json.dumps(res["repro"]), flush=True)
    res["flame"] = flame_exact(sp)
    print("[rsd] flame", json.dumps(res["flame"]), flush=True)
    res["residual"] = residual(sp)
    for d, r in res["residual"].items():
        print(f"[rsd] {d}: {r}", flush=True)
    (HERE / "rsd.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()

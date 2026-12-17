#!/usr/bin/env python3
"""SIMILARITY ICP in place of the rigid ICP of faceBench (revision 1 of the protocol, item A).

The problem: the meshes have unit area, the crop has less area and hence comes out enlarged (~8%)
with respect to the other topologies of the same subject; faceBench normalizes maxabs per mesh
(``mesh_npz_utils.normalize_vertices``), prealigns with the bbox (``icp.prealign_by_bbox``) and calls
``registration_icp`` with ``TransformationEstimationPointToPoint()`` without scale
(``facebench/rigid_aligners/icp.py:75-80``), so the scale error stays inside the distance.

Here the same pipeline as ``run_facebench_remesh.run_geometry_pipeline`` -- ``load_verts``,
``sample_pts`` with the seeds ``seed`` and ``seed + 1``, ``prealign_by_bbox``, threshold 1000 -- with ONE
difference: ``TransformationEstimationPointToPoint(with_scaling=True)``. Then the measures of
faceBench, imported: ``chamfer_correspondence`` + ``p2p_distance`` (like ``rigid_p2p``) and
``nonrigid_icp_align`` + ``p2tri_distance`` (like ``nicp_p2tri``).

``_run_chunk`` has the signature of ``alignment_matrix._run_chunk``: ``ir_facebench.py --variant sim`` uses it
in place of that one.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
FB_DIR = REPO_ROOT / "faceBench" / "latentVSpipeline"
sys.path.insert(0, str(FB_DIR))
sys.path.insert(0, str(FB_DIR.parent))

# column -> name of the metric in the matrices (like alignment_matrix.PIPELINE_METRICS)
# ``chamfer_sim``: the raw Chamfer of faceBench redone here with the same points; on bfm/ict it must
# coincide with the ``chamfer`` of the first round (same seeds), and that is the check; on ict992 it is the
# Chamfer row.
SIM_METRICS = {"sim_p2p": "sim_icp_chamfer", "sim_nicp_p2tri": "sim_nicp_p2tri", "raw_chamfer": "chamfer_sim"}


def similarity_icp(source: np.ndarray, target: np.ndarray, threshold: float = 1000.0) -> np.ndarray:
    """``icp.icp_align(prealign="bbox")`` with the similarity estimation (rotation, translation, scale)."""
    import open3d as o3d
    from facebench.rigid_aligners.icp import prealign_by_bbox

    src = o3d.geometry.PointCloud()
    src.points = o3d.utility.Vector3dVector(prealign_by_bbox(source.copy(), target))
    tgt = o3d.geometry.PointCloud()
    tgt.points = o3d.utility.Vector3dVector(target)
    result = o3d.pipelines.registration.registration_icp(
        src, tgt, threshold,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True))
    src.transform(result.transformation)
    return np.asarray(src.points)


def similarity_pipeline(path_a: str, path_b: str, max_pts: int, seed: int, nicp: bool = True) -> dict:
    """The two new rows on a pair; ``nicp=False`` only similarity ICP + Chamfer."""
    import facebench as fb
    import run_facebench_remesh as rfr

    out = {"sim_p2p": np.nan, "sim_nicp_p2tri": np.nan, "raw_chamfer": np.nan, "status": "ok", "error": ""}
    try:
        Xs = rfr.sample_pts(rfr.load_verts(Path(path_a)), max_pts, seed)
        Ys = rfr.sample_pts(rfr.load_verts(Path(path_b)), max_pts, seed + 1)
        out["raw_chamfer"] = float(rfr.symmetric_chamfer(Xs, Ys))
        X_sim = similarity_icp(Xs, Ys)
        corr = fb.chamfer_correspondence(X_sim, Ys)
        out["sim_p2p"] = float(np.mean(fb.p2p_distance(X_sim, Ys, corr)))
        if nicp:
            t0 = time.time()
            X_nicp = fb.nonrigid_icp_align(X_sim, Ys)
            out["nicp_seconds"] = float(time.time() - t0)
            corr_n = fb.chamfer_correspondence(X_nicp, Ys)
            out["sim_nicp_p2tri"] = float(np.mean(fb.p2tri_distance(X_nicp, Ys, corr_n)))
    except Exception as exc:  # noqa: BLE001  (like run_geometry_pipeline: the pair stays NaN)
        out["status"], out["error"] = "failed", f"{type(exc).__name__}: {exc}"
    return out


def _run_chunk(task):
    """Worker, same signature and same return as ``alignment_matrix._run_chunk``."""
    paths_a, paths_b, seeds, max_pts = task
    res = []
    for path_a, path_b, seed in zip(paths_a, paths_b, seeds):
        m = similarity_pipeline(path_a, path_b, max_pts, seed)
        res.append(([float(m[c]) for c in SIM_METRICS], float(m.get("nicp_seconds", np.nan)), m["status"], m["error"]))
    return res

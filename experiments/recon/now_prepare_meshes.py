#!/usr/bin/env python3
"""Canonical face patches for NoW: scans and reconstructions, same rule for all.

    experiments/run.sh experiments/recon/now_prepare_meshes.py --workers 16

Four steps, for each mesh (the 20 scans and every reconstruction of every method):

1. **Canonical frame.**  Similarity (without reflection) that brings the 7 landmarks of the mesh
   onto the template T7 (``now_common.build_template``: generalized Procrustes mean of the 7
   landmarks of the 20 scans, in mm).  The reconstruction uses ITS landmarks, never those
   of the scan: it is a canonical frame, not an alignment to the ground truth.
2. **Crop.**  The ``compute_mask`` rule of the NoW code (``now_common.now_mask``),
   computed on the canonical landmarks of the mesh itself, then ``crop_patch`` (faces with all three
   vertices inside, main component, slivers removed).
3. **Decimation** to ``TARGET_FACES`` = 5215 triangles with ``mesh_ops.decimate_to``, the
   quadric collapse of WS3b: the patches have the resolution of ``gt_face``.  If the crop
   has fewer triangles than the target (MICA: the FLAME topology has ~4k in the face) it is first
   subdivided 1->4 at the midpoint (``mesh_ops.subdivide_midpoint``), then decimated.
   ``--subdivision loop2`` (sensitivity analysis on MICA): two Loop steps
   (``igl.loop``) in place of the midpoint, output in ``recon_face/<method>_loop2`` and
   ``prep_<method>_loop2.csv``; the scans are not touched and the template is re-read.
4. **Triangle orientation**: consistent and outward (``orient_outward``), after the
   decimation, hence without touching the vertices.

``--metric`` (experiments/runs/evidence/now_ranking/RULES.md, sec. 2, metric d_F): in step 1 only rotation and
translation (Procrustes WITHOUT scale on the 7 landmarks), hence the size remains the real one, in mm: the scans go to
``scan_face_metric`` (``prep_scan_metric.csv``), the reconstructions to ``recon_face/<method>_metric``, and only for the
methods that declare the units (``mm_per_unit`` in the json, 3DDFA-V3); the others are an error.  Template re-read.

Outputs (outside the repo, ``now_common.WORK_ROOT``): ``template_lmk7.json``,
``scan_face/<subject>.npz``, ``recon_face/<method>/<name>.npz``.  In the repo: the checks
``prep_<scan|method>.csv`` (scale, crop radius, vertices, landmark residual on the
template), which are numbers and not data.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import now_common as common  # noqa: E402

sys.path.insert(0, str(common.REPO_ROOT / "v2_work" / "genict"))
import mesh_ops as mo  # noqa: E402

PREP_FIELDS = ("name", "subject", "challenge", "scale_to_mm", "crop_radius_mm",
               "n_vertices_crop", "n_vertices", "n_faces", "lmk_residual_mm", "outward_area_before",
               "outward_area", "n_folds")

_STATE: dict = {}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--methods", type=str, default=",".join(common.METHODS))
    p.add_argument("--target-faces", type=int, default=common.TARGET_FACES)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--subdivision", type=str, default="midpoint", choices=("midpoint", "loop2"),
                   help="how a crop with fewer triangles (MICA) is brought above the target")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--recon-only", action="store_true",
                   help="only the reconstructions, with the template and the scan_face already written (methods added later)")
    p.add_argument("--metric", action="store_true", help="rigid alignment, true mm (scan_face_metric, <method>_metric)")
    return p.parse_args()


def crop_patch(V: np.ndarray, F: np.ndarray, centre: np.ndarray, radius: float):
    """Faces with all three vertices within ``radius`` from the center, then ``prepare_open_surface``.

    ``ws3b_prepare_meshes.crop_region`` is not used: it returns ``kept[kept2]`` with ``kept2``
    already in the numbering compacted by ``remove_unreferenced``, hence when
    ``prepare_open_surface`` removes a component the vertex indices shift and the patch
    fills up with spurious triangles.  In WS3b it runs on the mean meshes, where it removes nothing; here
    on the scans FaMoS_180507_03345_TA (a fragment of 23 faces) and FaMoS_180502_03341_TA
    (an isolated face) the bug fired.  Here the vertices come out already extracted, without indices.
    """
    inside = np.linalg.norm(V - centre[None, :], axis=1) <= radius
    F = np.asarray(F, dtype=np.int64)
    F_in = F[inside[F].all(axis=1)]
    if len(F_in) == 0:
        raise RuntimeError(f"the crop of radius {radius} contains no triangle")
    return mo.prepare_open_surface(V, F_in)


def make_manifold(V: np.ndarray, F: np.ndarray, max_rounds: int = 20):
    """Removes duplicate faces, faces on edges with more than two faces and faces around
    non-manifold vertices, until the mesh is manifold; then cleans up.

    The NoW scans are not (non-manifold edges, bow-tie vertices on the boundary,
    some double faces), and ``igl.qslim`` -- which closes the boundary on a vertex
    at infinity -- on such a mesh returns an EMPTY mesh without errors.  On the
    reconstructions, clean model topologies, it removes nothing.
    """
    import igl

    F = np.asarray(F, dtype=np.int64)
    _, first = np.unique(np.sort(F, axis=1), axis=0, return_index=True)
    F = F[np.sort(first)]
    for _ in range(max_rounds):
        V, F = mo.prepare_open_surface(V, F)
        F = np.asarray(F, dtype=np.int64)
        E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        _, inv, counts = np.unique(E, axis=0, return_inverse=True, return_counts=True)
        bad = (counts[inv.reshape(-1)].reshape(3, -1) > 2).any(axis=0)
        vm = igl.is_vertex_manifold(F)
        vm = np.asarray(vm[-1] if isinstance(vm, tuple) else vm).reshape(-1).astype(bool)
        bad |= ~vm[F].all(axis=1)
        if not bad.any():
            return np.asarray(V, dtype=np.float64), F
        F = F[~bad]
    raise RuntimeError(f"mesh still non-manifold after {max_rounds} cleanup rounds")


def orient_outward(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, float]:
    """Faces oriented consistently and with outward normals (+z, towards the viewer).

    It is the ICT convention (frame y up, nose +z, normals outward), that of the scans and of
    MICA.  3DDFA_V2, SynergyNet and PRNet, after the negation of y, come with the normals
    pointing INWARD (1-3% of the area towards +z) and one scan has a mixed orientation (54%):
    Chamfer, ICP and two-sided renders do not see it, the DiffusionNet gradient operators do
    (the tangent reference follows the normal; see experiments/runs/ws_frame).  It is applied AFTER the
    decimation: the vertices do not change, only the order of the vertices in the triangles changes.
    It also returns the area fraction towards +z before the correction, for the csv.
    """
    import igl

    def frac_out(G):
        n = np.cross(V[G[:, 1]] - V[G[:, 0]], V[G[:, 2]] - V[G[:, 0]])
        a = np.linalg.norm(n, axis=1)
        return float((a * (n[:, 2] > 0)).sum() / max(a.sum(), 1e-12))

    F = np.asarray(F, dtype=np.int64)
    before = frac_out(F)
    G = np.asarray(igl.bfs_orient(F)[0], dtype=np.int64)
    if frac_out(G) < 0.5:
        G = G[:, ::-1]
    return np.ascontiguousarray(G, dtype=np.int32), before


def patch_quality(V: np.ndarray, F: np.ndarray) -> tuple[float, int]:
    """(area fraction with normal towards +z, pairs of adjacent triangles with normals at more than
    120 degrees): a healthy frontal face patch is above 0.9 and has few folds."""
    import igl

    F = np.asarray(F, dtype=np.int64)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    a = np.linalg.norm(n, axis=1)
    nn = n / (a[:, None] + 1e-12)
    TT = np.asarray(igl.triangle_triangle_adjacency(F)[0])
    folds = sum(int(((nn[TT[:, k] >= 0] * nn[TT[TT[:, k] >= 0, k]]).sum(1) < -0.5).sum()) for k in range(3))
    return float((a * (n[:, 2] > 0)).sum() / max(a.sum(), 1e-12)), folds // 2


def canonical_patch(V, F, lmk, template, target_faces, subdivision: str = "midpoint", scaling: bool = True):
    """Canonical frame, NoW crop, decimation; plus the checks of the prep row."""
    Vc, Lc, scale = common.to_canonical(V, lmk, template, scaling)
    centre, radius = common.now_mask(Lc)
    Vk, Fk = crop_patch(Vc, F, centre, radius)
    Vm, Fm = make_manifold(Vk, Fk)
    # MICA (FLAME, 9976 faces over the whole head) has fewer triangles than the target in the crop:
    # 1->4 midpoint subdivision, which does not move the geometry, then the same decimation.
    # With ``loop2`` the surface is instead smoothed by two Loop steps (dense history).
    if len(Fm) < target_faces:
        if subdivision == "loop2":
            import igl

            Vm, Fm = (np.asarray(x) for x in igl.loop(np.asarray(Vm, dtype=np.float64),
                                                      np.asarray(Fm, dtype=np.int64), 2))
        else:
            Vm, Fm = mo.subdivide_midpoint(Vm, Fm, 1)
    Vd, Fd = mo.decimate_to(Vm, Fm, target_faces)
    if len(Fd) < 0.9 * target_faces:
        raise RuntimeError(f"decimation to {len(Fd)} triangles instead of {target_faces}")
    Fd, outward_before = orient_outward(Vd, Fd)
    outward, folds = patch_quality(Vd, Fd)
    return Vd, Fd, {
        "outward_area_before": outward_before, "outward_area": outward, "n_folds": folds,
        "scale_to_mm": float(scale), "crop_radius_mm": float(radius),
        "n_vertices_crop": int(len(Vk)), "n_vertices": int(len(Vd)), "n_faces": int(len(Fd)),
        "lmk_residual_mm": float(np.linalg.norm(Lc - template, axis=1).mean()),
    }


def _prep_recon(name: str) -> dict:
    method, template = _STATE["method"], _STATE["template"]
    V, F, lmk = common.load_recon(method, name)
    if _STATE["metric"]:
        mpu = common.recon_mm_per_unit(method, name)
        if mpu is None:
            raise RuntimeError(f"{method}/{name}: units not declared, no metric patch")
        V, lmk = V * mpu, lmk * mpu
    Vd, Fd, row = canonical_patch(V, F, lmk, template, _STATE["target_faces"], _STATE["subdivision"],
                                  scaling=not _STATE["metric"])
    mo.save_variant(Vd, Fd, common.recon_face_dir(_STATE["out_name"]) / f"{name}.npz")
    return {"name": name, **row}


def main() -> None:
    args = parse_args()
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    items = common.load_items()
    subjects = common.subjects_of(items)

    if args.subdivision != "midpoint":
        # Sensitivity variant: only the reconstructions, with the template already written.
        template = np.asarray(json.loads(common.template_path().read_text())["landmarks_mm"])
        prep_recons(args, methods, items, template, suffix=f"_{args.subdivision}")
        return
    if args.metric:
        prep_metric(args, methods, items, subjects)
        return
    if args.recon_only:
        template = np.asarray(json.loads(common.template_path().read_text())["landmarks_mm"])
        prep_recons(args, methods, items, template)
        return

    # --- scans and template -------------------------------------------------------
    t0 = time.time()
    scans = {s: common.load_scan(s) for s in subjects}
    template = common.build_template([scans[s][2] for s in subjects])
    common.template_path().parent.mkdir(parents=True, exist_ok=True)
    common.template_path().write_text(json.dumps({
        "landmarks_mm": template.tolist(), "names": list(common.LMK7_NAMES),
        "subjects": subjects, "ex_ex_mm": float(np.linalg.norm(template[0] - template[3])),
    }, indent=2), encoding="utf-8")
    print(f"[now-prep] template T7 from {len(subjects)} scans in {time.time() - t0:.0f}s: "
          f"ex-ex {np.linalg.norm(template[0] - template[3]):.1f} mm, "
          f"subnasale-root {np.linalg.norm(template[4] - (template[1] + template[2]) / 2):.1f} mm",
          flush=True)

    out = common.scan_face_dir()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in subjects:
        V, F, lmk = scans[s]
        Vd, Fd, row = canonical_patch(V, F, lmk, template, args.target_faces)
        mo.save_variant(Vd, Fd, out / f"{s}.npz")
        rows.append({"name": s, "subject": s, "challenge": "", **row})
    common.write_rows(common.OUT_ROOT / "prep_scan.csv", PREP_FIELDS, rows,
                      target_faces=args.target_faces, template=str(common.template_path()))
    med = {k: float(np.median([r[k] for r in rows])) for k in PREP_FIELDS[3:]}
    print(f"[now-prep] scan_face: {len(rows)} scans, median radius {med['crop_radius_mm']:.1f} mm, "
          f"{med['n_vertices_crop']:.0f} vertices in the crop -> {med['n_vertices']:.0f} after the decimation, "
          f"landmark residual {med['lmk_residual_mm']:.2f} mm; minimum +z orientation "
          f"{min(r['outward_area'] for r in rows):.3f}, maximum folds {max(r['n_folds'] for r in rows)}", flush=True)

    prep_recons(args, methods, items, template)


def prep_metric(args, methods, items, subjects) -> None:
    """Metric variant: scans and reconstructions with the declared units, rigid alignment to the template."""
    template = np.asarray(json.loads(common.template_path().read_text())["landmarks_mm"])
    out = common.WORK_ROOT / "scan_face_metric"
    out.mkdir(parents=True, exist_ok=True)
    if not args.overwrite and all((out / f"{s}.npz").is_file() for s in subjects):
        print(f"[now-prep] scan_face_metric: {len(subjects)} scans already present, not rewritten", flush=True)
        prep_recons(args, methods, items, template, suffix="_metric")
        return
    rows = []
    for s in subjects:
        V, F, lmk = common.load_scan(s)
        Vd, Fd, row = canonical_patch(V, F, lmk, template, args.target_faces, scaling=False)
        mo.save_variant(Vd, Fd, out / f"{s}.npz")
        rows.append({"name": s, "subject": s, "challenge": "", **row})
    common.write_rows(common.OUT_ROOT / "prep_scan_metric.csv", PREP_FIELDS, rows, target_faces=args.target_faces,
                      template=str(common.template_path()), alignment="rigid (no scale)")
    print(f"[now-prep] scan_face_metric: {len(rows)} scans, median radius "
          f"{np.median([r['crop_radius_mm'] for r in rows]):.1f} mm, median landmark residual "
          f"{np.median([r['lmk_residual_mm'] for r in rows]):.2f} mm", flush=True)
    prep_recons(args, methods, items, template, suffix="_metric")


def prep_recons(args, methods, items, template, suffix: str = "") -> None:
    """Patches of the reconstructions of each method in ``recon_face/<method><suffix>``."""
    by_name = {it.name: it for it in items}
    for method in methods:
        names = [it.name for it in items if (common.recon_dir(method) / f"{it.name}.npz").is_file()]
        if len(names) != len(items):
            print(f"[now-prep] WARNING {method}: {len(names)}/{len(items)} reconstructions", flush=True)
        common.recon_face_dir(method + suffix).mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        _STATE.clear()
        _STATE.update(method=method, template=template, target_faces=args.target_faces,
                      subdivision=args.subdivision, out_name=method + suffix, metric=args.metric)
        with mp.get_context("fork").Pool(processes=args.workers) as pool:
            rows = pool.map(_prep_recon, names, chunksize=8)
        rows = [{**r, "subject": by_name[r["name"]].subject,
                 "challenge": by_name[r["name"]].challenge} for r in rows]
        common.write_rows(common.OUT_ROOT / f"prep_{method}{suffix}.csv", PREP_FIELDS, rows,
                          target_faces=args.target_faces, template=str(common.template_path()),
                          subdivision=args.subdivision, alignment="rigid (no scale)" if args.metric else "similarity")
        med = {k: float(np.median([r[k] for r in rows])) for k in PREP_FIELDS[3:]}
        print(f"[now-prep] {method}{suffix}: {len(rows)} meshes in {time.time() - t0:.0f}s; scale {med['scale_to_mm']:.3f} mm/px, "
              f"median radius {med['crop_radius_mm']:.1f} mm, {med['n_vertices_crop']:.0f} vertices in the crop -> "
              f"{med['n_vertices']:.0f}, landmark residual {med['lmk_residual_mm']:.2f} mm; minimum +z orientation "
              f"{min(r['outward_area'] for r in rows):.3f}, maximum folds {max(r['n_folds'] for r in rows)}", flush=True)


if __name__ == "__main__":
    main()

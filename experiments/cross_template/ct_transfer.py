#!/usr/bin/env python3
"""Templates and transfers of the cross-template benchmark (PLAN.md sect. 2-3). No GT, no method.

    v3_work/unified_gt/run.sh experiments/cross_template/ct_transfer.py templates
    v3_work/unified_gt/run.sh experiments/cross_template/ct_transfer.py run --source hifi3d --n-ids 10 --workers 16
    v3_work/unified_gt/run.sh experiments/cross_template/ct_transfer.py summary

``templates``: for each of the 9 templates, mesh (V, F) in the connectivity of the template, brought into the frame of mu
(similarity of its unified points, FLAME mm), outward normals, and the unified points that fall inside the patch
(nearest point not on the border, within ``PROJ_TOL_MM``): ``lm_idx`` (indices in the 1,478 points), ``lm_tri``,
``lm_bary`` on the triangles of the template. Outputs ``datasets/CROSS_TEMPLATE/templates/<name>.npz`` + json.

``run``: for every identity of the source (the first ``--n-ids`` of the 100 sorted subjects, or ``--ids``) the NATIVE mesh
(the ``original`` of the benchmark view in mm, unchanged) and one transfer per template (``--templates``, default
all except the native one): whole head of the identity from the weights in mm (exterior triangles of the mean of the domain), unified
points with the map of the GT, similarity of the template on 80% of the corresponding points, NICP
(``v3_work/unified_gt/nicp.py``, unchanged) with those points as constraints, removal of the vertices without support,
largest component. Residuals (mm) in the json next to the mesh. Resumable: the meshes already written are skipped.

``summary``: ``experiments/runs/evidence/cross_template/transfers.csv`` (one row per mesh, exclusions by the threshold of the PLAN) and
``residuals.md`` (source x template matrix).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from functools import lru_cache

import numpy as np

import ct_common as K
from ct_common import C, domains

import nicp as NI  # noqa: E402  (v3_work/unified_gt, unchanged)

PROJ_TOL_MM = 0.5            # unified points on the patch of the template (decimated topologies of the stream: ~0.1 mm)



def solve_normal(A, B) -> np.ndarray:
    """The same system as ``facebench/nonrigid_aligners/nonrigid_icp.py:_spsolve_system`` (normal equations
    A^T A X = A^T B, ``splu(A^T A, diag_pivot_thresh=0)``), solved with ``SuperLU.solve`` on a dense right-hand side instead
    of two ``spsolve`` on the L and U factors (``spsolve`` refactorizes each factor). Same solution up to
    rounding (``check-solver``). Installed in ``nicp`` in place of the original (``main``)."""
    from scipy.sparse.linalg import splu
    ATA = (A.T @ A).tocsc()
    return splu(ATA, diag_pivot_thresh=0).solve(np.asarray((A.T @ B).todense()))


ORIG_SOLVER = NI._spsolve_system


def check_solver(source: str, sid: str, tname: str) -> None:
    """The same transfer with the original solver and with ``solve_normal``: times and maximum deviation (mm)."""
    source_model(source)
    out = {}
    for tag, fn in (("orig", ORIG_SOLVER), ("fast", solve_normal)):
        NI._spsolve_system = fn
        t0 = time.time()
        out[tag] = (transfer(source, sid, tname), time.time() - t0)
    a, b = out["orig"][0], out["fast"][0]
    a.update(zip(("V", "F"), a["meshes"]["full"]))
    b.update(zip(("V", "F"), b["meshes"]["full"]))
    rep = {"source": source, "sid": sid, "template": tname, "solver_orig": ORIG_SOLVER.__module__ + "._spsolve_system",
           "seconds_orig": out["orig"][1], "seconds_fast": out["fast"][1], "same_faces": bool(np.array_equal(a["F"], b["F"])),
           "max_abs_vertex_diff_mm": float(np.abs(a["V"] - b["V"]).max()) if a["V"].shape == b["V"].shape else None,
           "dist_median_orig_fast": [a["rec"]["full"]["dist_supported_mm"]["median"],
                                     b["rec"]["full"]["dist_supported_mm"]["median"]]}
    K.save_json(K.OUT / f"solver_check_{source}_{tname}.json", rep)
    print(json.dumps(rep, indent=1), flush=True)


def single_thread_surfaces() -> None:
    """``ugt.Surface`` with the open3d queries on one thread (``nthreads=1``, like ``pr_metrics.Surf``): with one process per
    transfer the queries on all the threads of the node stepped on each other (pilot: 400 s against 75 s alone). Same
    results: only the number of query threads changes."""
    def closest(self, P):
        q = self._o3d.core.Tensor(np.asarray(P, dtype=np.float32))
        r = self.scene.compute_closest_points(q, nthreads=1)
        tri = r["primitive_ids"].numpy().astype(np.int64)
        bary = np.clip(self._bary(r["primitive_uvs"].numpy().astype(np.float64)), 0.0, 1.0)
        bary /= bary.sum(1, keepdims=True)
        point = np.einsum("nkd,nk->nd", self.V[self.F[tri]], bary)
        return {"tri": tri, "bary": bary, "point": point, "dist": np.linalg.norm(point - P, axis=1)}

    def cast(self, origins, dirs):
        rays = np.concatenate([origins, dirs], axis=1).astype(np.float32)
        r = self.scene.cast_rays(self._o3d.core.Tensor(rays), nthreads=1)
        t = r["t_hit"].numpy().astype(np.float64)
        hit = np.isfinite(t)
        tri = r["primitive_ids"].numpy().astype(np.int64)
        tri[~hit] = -1
        return {"hit": hit, "t": t, "tri": tri, "bary": self._bary(r["primitive_uvs"].numpy().astype(np.float64))}

    C.Surface.closest, C.Surface.cast = closest, cast


@lru_cache(maxsize=1)
def space():
    from shapes import Space
    return Space()


# ------------------------------------------------------------------------------------------------ templates

def _raw_template(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """(V, F, P (1478, 3) unified points of the whole model, description) in the native frame of the template."""
    import blmm
    sp = space()
    if name in K.EVAL_VIEW_TEMPLATES:
        import make_eval_gt as meg
        view = K.EVAL_VIEW_TEMPLATES[name]
        t0 = blmm.template_subjects(view)[0]
        V, F = blmm.load_raw(blmm.mesh_path(view, t0, "original", template=True))
        P = meg.mapped_points(name, [t0], sp)[0][0]
        return V, F, P, f"original of {t0} (not evaluated) of the view {view}"
    if name == "bfm":
        t = domains.bfm()
        return t["V"], t["F_target"], sp.map("bfm", t["V"]), t["note"]
    if name == "multiface":
        t = domains.multiface()
        return t["V"], t["F_target"], sp.map("multiface", t["V"]), t["note"]
    if name in K.STREAM_TEMPLATES:
        import sources as S
        src = S.MMSource(name, S.Unified())
        d = src.describe()
        return src.mean_w, np.asarray(src.faces, np.int64), src.mean_u, \
            f"mean of {name}, topology of the views of the stream ({d['work_topology']}, {d['n_verts_work']} v.)"
    raise SystemExit(f"unknown template: {name}")


def build_template(name: str) -> dict:
    sp = space()
    V, F, P, note = _raw_template(name)
    V, F, _ = C.compact(np.asarray(V, np.float64), np.asarray(F, np.int64))
    T = C.umeyama(P, sp.mu, sp.w)
    V, P = C.apply_sim(V, *T), C.apply_sim(P, *T)
    flipped = K.mean_normal_z(V, F) < 0
    if flipped:
        F = np.ascontiguousarray(F[:, ::-1])
    surf = C.Surface(V, F)
    c = surf.closest(P)
    bnd = NI.on_boundary(F, c["tri"], c["bary"], C.boundary_edge_mask(F), C.boundary_vertices(F, len(V)))
    inside = ~bnd & (c["dist"] < PROJ_TOL_MM)          # deviation E5 from the PLAN (1e-3 mm)
    idx = np.flatnonzero(inside)
    arrays = {"V": V, "F": F.astype(np.int32), "P": P, "lm_idx": idx, "lm_tri": c["tri"][idx],
              "lm_bary": c["bary"][idx]}
    info = {"template": name, "note": note, "n_verts": int(len(V)), "n_faces": int(len(F)),
            "faces_flipped_to_outward": bool(flipped), "mean_normal_z": K.mean_normal_z(V, F),
            "scale_to_mu": float(T[0]), "n_unified_inside": int(len(idx)), "n_unified": int(len(P)),
            "proj_dist_inside_mm": {"median": float(np.median(c["dist"][idx])), "max": float(c["dist"][idx].max())}}
    C.save_npz(K.TPL_DIR / f"{name}.npz", **arrays)
    K.save_json(K.TPL_DIR / f"{name}.json", info)
    print(f"[ct-tpl] {name}: {info['n_verts']} v., {info['n_unified_inside']}/{info['n_unified']} unified points "
          f"inside (max dist {info['proj_dist_inside_mm']['max']:.3g} mm), flip {flipped}", flush=True)
    return info


def build_common_region() -> dict:
    """Common region (E2c): unified points inside ALL 9 templates, triangles of the unified region with all three
    vertices inside, largest component. ``F`` indexes the 1,478 points; area on the mean mu."""
    sp = space()
    keep = np.ones(len(sp.mu), dtype=bool)
    for t in K.TEMPLATES:
        m = np.zeros(len(sp.mu), dtype=bool)
        m[template(t)["lm_idx"]] = True
        keep &= m
    Fu = sp.z["F"].astype(np.int64)
    F = C.largest_component(Fu[keep[Fu].all(1)])
    info = {"n_points_inside_all": int(keep.sum()), "n_points_region": int(len(np.unique(F))), "n_faces": int(len(F)),
            "area_mu_mm2": float(C.face_areas(sp.mu, F).sum()), "area_unified_mu_mm2": float(C.face_areas(sp.mu, Fu).sum())}
    C.save_npz(K.TPL_DIR / "common_region.npz", F=F)
    K.save_json(K.TPL_DIR / "common_region.json", info)
    print(f"[ct-tpl] common region: {info}", flush=True)
    return info


@lru_cache(maxsize=16)
def template(name: str) -> dict:
    with np.load(K.TPL_DIR / f"{K.base_template(name)}.npz") as z:
        return {k: z[k] for k in z.files}


@lru_cache(maxsize=1)
def common_faces() -> np.ndarray:
    with np.load(K.TPL_DIR / "common_region.npz") as z:
        return z["F"].astype(np.int64)


# ------------------------------------------------------------------------------------------------ sources

def _facescape_full() -> dict:
    """Neutral of the FaceScape bilinear model on the 26,278 vertices: mean and basis (standardized z), in local cache
    (data derived from FaceScape: local only, never in git). Same formula as make_eval_gt._facescape_basis."""
    path = K.CACHE / "facescape_full_neutral.npz"
    if path.exists():
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    with np.load(domains.FS_NPZ, allow_pickle=True) as z:
        Cn = z["shape_bm_core"][:, 0, :].astype(np.float64)                  # (3n, k)
        id_mean = z["id_mean"].astype(np.float64)
        id_sigma = np.sqrt(z["id_var"].astype(np.float64))
    out = {"mean": (Cn @ id_mean).reshape(-1, 3), "basis": (Cn * id_sigma).reshape(-1, 3, len(id_sigma))}
    C.save_npz(path, **out)
    return out


@lru_cache(maxsize=3)
def source_model(source: str) -> dict:
    """Whole model of the source domain: mean, basis, EXTERIOR triangles of the mean (in mm), domain."""
    dom = K.SOURCES[source][1]
    if dom == "facescape":
        fs = _facescape_full()
        mean, basis = fs["mean"], fs["basis"]
        F = domains.facescape()["F_render"]
    else:
        t = domains.template(dom)
        mean, basis, F = t["V"], t["basis"], t["F_render"]
    F = C.largest_component(np.asarray(F, np.int64))
    Vm = K.to_F(dom, mean)
    if K.mean_normal_z(Vm, F) < 0:
        F = np.ascontiguousarray(F[:, ::-1])
    # exterior triangles (same rule as correspond.exterior_target): mouth cavity, orbits, deep nostrils removed
    used = np.unique(F)
    vis = np.zeros(len(Vm), dtype=bool)
    vis[used] = C.exterior(Vm, F, used, normals=C.vertex_normals(Vm, F))
    F_ext = C.largest_component(F[vis[F].all(1)])
    return {"dom": dom, "mean": mean, "basis": basis, "F": F_ext, "n_dropped_interior": int(len(used) - len(np.unique(F_ext)))}


def source_identity(source: str, sid: str) -> dict:
    """Whole head of the identity in mm (V, exterior F) and the 1,478 unified points in mm (same map as the GT)."""
    import make_eval_gt as meg
    m = source_model(source)
    w = np.load(meg._identity_file(m["dom"], sid))["weights"].astype(np.float64)
    V = m["mean"] + m["basis"][:, :, : len(w)] @ w
    P = space().map(m["dom"], V)
    return {"V": K.to_F(m["dom"], V), "F": m["F"], "P": K.to_F(m["dom"], P)}


def native_mesh(source: str, sid: str) -> tuple[np.ndarray, np.ndarray]:
    import blmm
    view = K.SOURCES[source][0]
    V, F = blmm.load_raw(blmm.mesh_path(view, sid, "original"))
    return blmm.to_mm(view, V), F


# --------------------------------------------------------------------------------------------- transfer

def holdout(n: int) -> np.ndarray:
    held = np.zeros(n, dtype=bool)
    held[np.random.default_rng(K.HOLDOUT_SEED).choice(n, int(round(K.HOLDOUT_FRACTION * n)), replace=False)] = True
    return held


def q(x) -> dict:
    x = np.asarray(x, dtype=np.float64)
    if not len(x):
        return {"median": float("nan"), "p95": float("nan"), "max": float("nan"), "n": 0}
    return {"median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(x.max()), "n": int(len(x))}


def in_common(V: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Vertices inside the common region of the identity (E2c): nearest point on the surface of its unified
    points (triangles of the common region) not on the border and within ``COMMON_MM``."""
    Fc = common_faces()
    c = C.Surface(P, Fc).closest(V)
    bnd = NI.on_boundary(Fc, c["tri"], c["bary"], C.boundary_edge_mask(Fc), C.boundary_vertices(Fc, len(P)))
    return ~bnd & (c["dist"] < K.COMMON_MM)


def submesh(V: np.ndarray, F: np.ndarray, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Triangles with all three vertices kept, largest component, compacted: (V', F', original indices)."""
    Fk = F[keep[F].all(1)]
    if not len(Fk):
        raise RuntimeError("empty mesh after the cut")
    return C.compact(V, C.largest_component(Fk))


@lru_cache(maxsize=1)
def common_interior() -> np.ndarray:
    """Points of the common region far from the border: neither on the border nor in a triangle with a border vertex."""
    Fc = common_faces()
    bv = C.boundary_vertices(Fc, int(Fc.max()) + 1)
    ring = np.zeros_like(bv)
    ring[np.unique(Fc[bv[Fc].any(1)])] = True
    return np.setdiff1d(np.unique(Fc), np.flatnonzero(bv | ring))


def coverage(V: np.ndarray, F: np.ndarray, P: np.ndarray) -> float:
    """Coverage (amendment E4b): share of the INNER points of the common region of the identity within 1 mm of the
    cropped mesh (holes or missing parts; the border band lost by the per-vertex cut does not count)."""
    return float((C.Surface(V, F).closest(P[common_interior()])["dist"] < 1.0).mean())


def verdict(r: dict, variant: str) -> dict:
    """Amended threshold (PLAN E4, E4c) for a variant: p95 over all the supported vertices, misfit share, held-out
    points. The hole of the common variant requires tau (all the self-transfers): ``summary`` (E4c)."""
    v = r[variant]
    why = []
    if v["dist_supported_mm"]["p95"] > K.EXCL_P95_MM:
        why.append(f"p95 {v['dist_supported_mm']['p95']:.2f} > {K.EXCL_P95_MM} mm")
    if v["misfit_fraction"] > K.EXCL_MISFIT:
        why.append(f"misfit {v['misfit_fraction']:.3f} > {K.EXCL_MISFIT}")
    if r["held_out_mm"]["median"] > K.EXCL_HELD_MM:
        why.append(f"held out {r['held_out_mm']['median']:.2f} > {K.EXCL_HELD_MM} mm")
    # E4c: the coverage is only reported; the hole (``common.removed_fraction`` > tau) is applied in ``summary``
    return {"excluded": bool(why), "exclusion_reason": "; ".join(why),
            "flagged": bool(v["dist_supported_mm"]["median"] > K.FLAG_MEDIAN_MM)}


def finish(rec: dict, Y: np.ndarray, Ft: np.ndarray, dist: np.ndarray, unsup: np.ndarray, P: np.ndarray) -> dict:
    """The two variants of a mesh (Y, Ft): per-vertex distance from the source and vertices without support. Statistics
    on the vertices BEFORE the cut (no censoring, E4): ``full`` = all, ``common`` = those in the common region."""
    keep = ~unsup & (dist <= K.MISFIT_MM)
    inc = in_common(Y, P)
    out = {"full": submesh(Y, Ft, keep)[:2], "common": submesh(Y, Ft, keep & inc)[:2]}
    for var, sel in (("full", np.ones(len(Y), dtype=bool)), ("common", inc)):
        d, u = dist[sel], unsup[sel]
        s = ~u
        rec[var] = {"n_verts": int(len(out[var][0])), "n_faces": int(len(out[var][1])),
                    "unsupported_fraction": float(u.mean()) if len(u) else 1.0,
                    "misfit_fraction": float((d[s] > K.MISFIT_MM).mean()) if s.any() else 1.0,
                    "dist_supported_mm": q(d[s]), "mean_normal_z": K.mean_normal_z(*out[var]),
                    "removed_fraction": float(1.0 - len(out[var][0]) / max(int(sel.sum()), 1))}
    rec["common"]["coverage"] = coverage(*out["common"], P)
    for var in K.VARIANTS:
        rec[var].update(verdict(rec, var))
    return out


def transfer(source: str, sid: str, tname: str) -> dict:
    t0 = time.time()
    src = source_identity(source, sid)
    T = template(tname)
    lm_idx, lm_tri, lm_bary = T["lm_idx"], T["lm_tri"], T["lm_bary"]
    held = holdout(len(lm_idx))
    use = ~held
    Ft = T["F"].astype(np.int64)
    sim = C.umeyama(T["P"][lm_idx[use]], src["P"][lm_idx[use]])
    V0 = C.apply_sim(T["V"], *sim)
    # normalized coordinates like correspond.run_nicp (centre and max|x| of the deformed mesh)
    c = V0.mean(0)
    S = float(np.abs(V0 - c).max())
    norm = lambda X: (X - c) / S  # noqa: E731
    target = NI.Target(norm(src["V"]), src["F"])
    flipped = target.orient_like(norm(V0), C.vertex_normals(V0, Ft))
    out = NI.nicp(norm(V0), Ft, target, lm_tri[use], lm_bary[use], norm(src["P"][lm_idx[use]]))
    Y = out["Y"] * S + c
    m = target.match(norm(Y), C.vertex_normals(Y, Ft))
    lm_err = lambda sel: np.linalg.norm(  # noqa: E731
        C.bary_interp(Y, Ft[lm_tri[sel]], lm_bary[sel]) - src["P"][lm_idx[sel]], axis=1)
    rec = {"version": K.CODE_VERSION, "source": source, "sid": sid, "template": tname, "native": False,
           "n_verts_template": int(len(T["V"])), "held_out_mm": q(lm_err(held)), "used_mm": q(lm_err(use)),
           "n_corr_used": int(use.sum()), "n_corr_held": int(held.sum()), "sim_scale": float(sim[0]),
           "target_normals_flipped": bool(flipped), "nicp_log": out["log"]}
    meshes = finish(rec, Y, Ft, m["dist"] * S, m["boundary"], src["P"])
    rec["seconds"] = time.time() - t0
    return {"meshes": meshes, "rec": rec}


def native(source: str, sid: str) -> dict:
    """The original of the view, unchanged (full variant) and cropped (common); checks: distance of the vertices from the
    head from the weights (~0) and unified points = those of the GT."""
    import make_eval_gt as meg
    t0 = time.time()
    V, F = native_mesh(source, sid)
    src = source_identity(source, sid)
    m = C.Surface(src["V"], src["F"]).closest(V)
    tname = K.SOURCES[source][1]
    P_gt = K.to_F(tname, meg.mapped_points(tname, [sid], space())[0][0])
    rec = {"version": K.CODE_VERSION, "source": source, "sid": sid, "template": tname, "native": True,
           "held_out_mm": q(np.zeros(1)), "native_vs_weights_mm": q(m["dist"]),
           "unified_vs_gt_points_max_mm": float(np.abs(src["P"] - P_gt).max())}
    meshes = {"full": (V, F), "common": submesh(V, F, in_common(V, src["P"]))[:2]}
    for var in K.VARIANTS:
        Vv, Fv = meshes[var]
        rec[var] = {"n_verts": int(len(Vv)), "n_faces": int(len(Fv)), "unsupported_fraction": 0.0,
                    "misfit_fraction": 0.0, "dist_supported_mm": q(np.zeros(1)), "mean_normal_z": K.mean_normal_z(Vv, Fv),
                    "excluded": False, "exclusion_reason": "", "flagged": False}
    rec["common"]["coverage"] = coverage(*meshes["common"], src["P"])
    rec["seconds"] = time.time() - t0
    return {"meshes": meshes, "rec": rec}


def _task(task: tuple) -> dict:
    source, sid, tname = task
    rp = K.rec_path(source, sid, tname)
    if rp.exists():
        r = json.loads(rp.read_text())
        if r.get("version") == K.CODE_VERSION and all(K.mesh_path(source, sid, tname, v).exists() for v in K.VARIANTS):
            return r
    try:
        r = native(source, sid) if tname == K.SOURCES[source][1] else transfer(source, sid, tname)
    except Exception as exc:  # noqa: BLE001  (the failed transfer stays recorded, no mesh)
        rec = {"version": K.CODE_VERSION, "source": source, "sid": sid, "template": tname, "native": False,
               "failed": f"{type(exc).__name__}: {exc}"}
        K.save_json(rp, rec)
        print(f"[ct-run] {source} {sid} -> {tname}: FAILED {rec['failed']}", flush=True)
        return rec
    for var in K.VARIANTS:
        K.save_mesh(K.mesh_path(source, sid, tname, var), *r["meshes"][var])
    K.save_json(rp, r["rec"])
    rec = r["rec"]
    msg = "; ".join(f"{v}: v {rec[v]['n_verts']} p95 {rec[v]['dist_supported_mm']['p95']:.3f} mm, misfit "
                    f"{rec[v]['misfit_fraction']:.3f}, without support {rec[v]['unsupported_fraction']:.3f}"
                    + (f", coverage {rec[v]['coverage']:.3f}" if v == "common" else "")
                    + (f" EXCLUDED ({rec[v]['exclusion_reason']})" if rec[v]["excluded"] else "") for v in K.VARIANTS)
    print(f"[ct-run] {source} {sid} -> {tname}: held out {rec['held_out_mm']['median']:.2f} mm; {msg}; "
          f"{rec['seconds']:.0f}s", flush=True)
    return rec


def run(a) -> None:
    tasks = []
    for source in a.source.split(","):
        ids = a.ids.split(",") if a.ids else K.subjects(source)[: a.n_ids]
        tnames = a.templates.split(",") if a.templates else K.templates_of(source)
        nat = K.SOURCES[source][1]
        for sid in ids:
            for t in dict.fromkeys([nat] + tnames):
                tasks.append((source, sid, t))
    if a.reverse:                                  # a second job on the same source starts from the end
        tasks = tasks[::-1]
    if a.chunk:                                    # job array: element k of n, tasks with step n
        k, n = (int(x) for x in a.chunk.split("/"))
        tasks = tasks[k::n]
    for source in dict.fromkeys(s for s, _, _ in tasks):
        source_model(source)                       # once before the fork (exterior of the mean, FaceScape cache)
    space()
    common_faces()
    for t in dict.fromkeys(t for _, _, t in tasks):
        template(t)
    print(f"[ct-run] {len(tasks)} meshes, {a.workers} processes, part {a.chunk or 'single'}", flush=True)
    t0 = time.time()
    if a.workers > 1:
        with mp.get_context("fork").Pool(a.workers) as pool:
            recs = list(pool.imap_unordered(_task, tasks, chunksize=1))
    else:
        recs = [_task(t) for t in tasks]
    print(f"[ct-run] done: {len(recs)} meshes in {time.time() - t0:.0f}s, failed {sum('failed' in r for r in recs)}",
          flush=True)


# ------------------------------------------------------------------------------------------------ summary

def summary() -> None:
    import pandas as pd
    rows = []
    for p in sorted(K.MESH_DIR.glob("*/records/*.json")):
        r = json.loads(p.read_text())
        if r.get("version") != K.CODE_VERSION:
            continue
        for var in K.VARIANTS:
            v = r.get(var, {})
            row = {"variant": var, **{k: r.get(k) for k in ("source", "sid", "template", "native", "seconds", "failed",
                                                             "unified_vs_gt_points_max_mm")}}
            row.update({k: v.get(k) for k in ("n_verts", "n_faces", "unsupported_fraction", "misfit_fraction", "coverage",
                                              "removed_fraction", "mean_normal_z", "excluded", "exclusion_reason",
                                              "flagged")})
            if "failed" in r:
                row.update(excluded=True, exclusion_reason="failed")
            for key, d in (("dist_supported", v.get("dist_supported_mm")), ("held_out", r.get("held_out_mm")),
                           ("native_vs_weights", r.get("native_vs_weights_mm"))):
                for s in ("median", "p95", "max"):
                    row[f"{key}_{s}_mm"] = (d or {}).get(s)
            rows.append(row)
    df = pd.DataFrame(rows)
    # E4c: exclusions of the common variant recomputed from the json files (the E4b coverage no longer excludes); hole =
    # vertices removed INSIDE the common region, threshold tau calibrated on the self-transfers <native>_nicp
    df["excluded_e4b"] = df["excluded"].astype(bool)
    df["hole_fraction"] = np.where(df["native"].astype(bool), 0.0, df["removed_fraction"])
    nicp = df[(df["variant"] == "common") & df["template"].str.endswith("_nicp") & df["failed"].isna()]
    tau = float(max(K.HOLE_FLOOR, 2.0 * np.percentile(nicp["hole_fraction"], 99))) if len(nicp) else float("nan")
    com = (df["variant"] == "common") & ~df["native"].astype(bool) & df["failed"].isna()
    why = pd.Series("", index=df.index)
    for mask, txt in ((df["dist_supported_p95_mm"] > K.EXCL_P95_MM, f"p95 > {K.EXCL_P95_MM} mm"),
                      (df["misfit_fraction"] > K.EXCL_MISFIT, f"misfit > {K.EXCL_MISFIT}"),
                      (df["held_out_median_mm"] > K.EXCL_HELD_MM, f"held out > {K.EXCL_HELD_MM} mm"),
                      (df["hole_fraction"] > tau, f"hole > tau {tau:.4f}")):
        sel = com & mask
        why[sel] = why[sel].str.cat([txt] * int(sel.sum()), sep="; ").str.lstrip("; ")
    df.loc[com, "excluded"] = why[com] != ""
    df.loc[com, "exclusion_reason"] = why[com]
    df["tau_hole"] = tau
    K.OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(K.OUT / "transfers.csv", index=False)
    L = ["# Residuals of the transfers (experiments/cross_template/ct_transfer.py summary)", "",
         "Median across identities of the per-transfer statistic (mm, GT-F frame). Threshold of the PLAN: excluded if p95 "
         f"of the distance on the supported vertices > {K.EXCL_P95_MM} mm, misfit (> {K.MISFIT_MM} mm) > {K.EXCL_MISFIT:.0%} "
         f"of the supported ones, median of the held-out points > {K.EXCL_HELD_MM} mm (E4); common variant also hole > tau "
         "(E4c; the coverage is only reported). 'Without support' = extension beyond the source head, does not exclude.", ""]
    tr = df[~df["native"].astype(bool)]
    for var in K.VARIANTS:
        t = tr[tr["variant"] == var]
        L += [f"## Variant `{var}`{' (MAIN)' if var == 'common' else ''}", ""]
        cols = [("dist_supported_median_mm", "vertex -> source surface distance, median"),
                ("dist_supported_p95_mm", "distance, p95 on the supported vertices"),
                ("misfit_fraction", "misfit share among the supported ones"),
                ("unsupported_fraction", "share without support (extension)")]
        if var == "common":
            cols.append(("coverage", "coverage of the common region (only reported, E4c)"))
        else:
            cols.insert(2, ("held_out_median_mm", "HELD-OUT corresponding points, median"))
        for col, title in cols:
            piv = t.pivot_table(index="source", columns="template", values=col, aggfunc="median")
            L += [f"### {title}", "", piv.to_markdown(floatfmt=".3f"), ""]
        ex = t.pivot_table(index="source", columns="template", values="excluded",
                           aggfunc=lambda x: f"{int(x.astype(bool).sum())}/{len(x)}")
        L += [f"### excluded / transfers{' (E4c)' if var == 'common' else ' (E4)'}", "", ex.to_markdown(), ""]
        if var == "common":
            L += [f"Hole threshold: tau = {df['tau_hole'].iloc[0]:.4f} (E4c). Before, with the E4b coverage:", "",
                  t.pivot_table(index="source", columns="template", values="excluded_e4b",
                                aggfunc=lambda x: f"{int(x.astype(bool).sum())}/{len(x)}").to_markdown(), "",
                  "### hole: vertices removed inside the common region (median)", "",
                  t.pivot_table(index="source", columns="template", values="hole_fraction",
                                aggfunc="median").to_markdown(floatfmt=".4f"), ""]
    nat = df[df["native"].astype(bool) & (df["variant"] == "full")]
    if len(nat):
        cv = df[df["native"].astype(bool) & (df["variant"] == "common")]["coverage"]
        L += [f"Native: {len(nat)} identities; distance of the vertices from the head from the weights max "
              f"{nat['native_vs_weights_max_mm'].max():.2e} mm; unified points against those of the GT max "
              f"{nat['unified_vs_gt_points_max_mm'].max():.2e} mm; coverage of the common region min {cv.min():.3f}.", ""]
    if len(tr):
        L += [f"Mean normal z minimum: {tr['mean_normal_z'].min():.3f}; failed {int(tr['failed'].notna().sum())}; seconds "
              f"per transfer: median {tr[tr.variant == 'full']['seconds'].median():.0f}, total "
              f"{tr[tr.variant == 'full']['seconds'].sum() / 3600:.1f} core-hours.", ""]
    (K.OUT / "residuals.md").write_text("\n".join(L))
    print("\n".join(L))


def main() -> None:
    K.threads1()
    single_thread_surfaces()
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("templates", "run", "summary", "check-solver"))
    p.add_argument("--templates", default="")
    p.add_argument("--source", default="hifi3d")
    p.add_argument("--n-ids", type=int, default=100)
    p.add_argument("--ids", default="")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--chunk", default="", help="k/n: element k of a job array of n (tasks with step n)")
    p.add_argument("--reverse", action="store_true", help="tasks in reverse order (second job on the same source)")
    a = p.parse_args()
    if a.stage == "templates":
        for t in (a.templates.split(",") if a.templates else K.TEMPLATES):
            build_template(t)
        build_common_region()
    elif a.stage == "check-solver":
        check_solver(a.source, a.ids, a.templates)
    elif a.stage == "run":
        NI._spsolve_system = solve_normal
        run(a)
    else:
        summary()


if __name__ == "__main__":
    main()

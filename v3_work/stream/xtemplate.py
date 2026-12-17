#!/usr/bin/env python3
"""Cross-template views of the stream (opt-in: ``producer.py`` / ``gpu_producer.py --xtemplate p``, STREAM_XTEMPLATE):
the same identity of a generator A, with the same GT, remapped onto the connectivity of another open template B.

Templates (``XT_TEMPLATES``): GNM (hockey_mask), ICT (Face), FLAME 2023 Open ("face" mask of the library,
``v3_work/mm/loaders.load_flame``: the region of the open training), on the working topology of the stream. Never FLAME 2020.

Map A -> B (``build``, once per ordered pair; ``datasets/STREAM/maps/xtemplate/<A>__<B>.npz``): the templates of the
cross-template benchmark (``ct_transfer.template``: mean of the 3DMM on the topology of the views, frame of mu, mm), the NICP
of the benchmark (``nicp.nicp`` with ``ct_transfer.solve_normal``, unchanged) of template B onto the mean of A, with the unified
points inside both patches as constraints; then for each vertex of B the closest point on the mean of A (vertices
of the triangle of A, barycentrics). The vertices of B without support (closest point on the border of A) or more than
``MISFIT_MM`` from the mean of A or with the opposite normal are removed; triangles of B with all three vertices kept, without those that
fold over the mean of A (normal opposite to that on B, self-intersections: inside of the mouth and nostrils of ICT) and those
of the remaining non-manifold vertices (qslim refuses them), largest component: the raw map (``.raw.npz``). Then ``trim``
(coherence cut between A -> B and B -> A, ``tau`` mm) gives the final map. The view thus has the connectivity of B and
the EXTENT of the intersection of the two patches, minus the incoherent border strip (it changes with the template, as in the
benchmark).

Order of the operations (``apply``), for a view of the group of A drawn for B:
  1. ``view_mesh`` of A: the BASE mesh of the identity (with the expression of the view), canonical frame of A (mm at scale
     s_A), on the patch of A; ``prepare_open_surface`` = the working mesh of A (the numbering on which the map is indexed;
     ``build`` checks that it is that of the benchmark template);
  2. ``remap``: V_B = sum_k bary_k V_A[vid_k] on the kept vertices of B (``b_idx``), faces of B recompacted (``faces``):
     the SAME identity on the connectivity of B, cropped to the support of A (no extrapolation: the vertices of B
     outside the patch of A are not there, the kept fraction is in the recipe, ``kept_fraction``);
  3. ONLY AFTERWARDS the discretization drawn for the view (original, remesh, down8k, noisy, crop, up60k) on this mesh, as
     for the views of A: views.make_view (CPU) or gpu_views with a topology pool of the pair itself (pseudo-domain
     ``A>B``, ``XTSource``). The map is never applied to an already discretized view.
The remapped point lies on the surface of V_A by construction: the difference from the per-identity NICP is one of correspondence,
measured by ``residual`` (on the identities of the benchmark: NICP towards A, map, against NICP towards B); geometry and GT by
``validate``. Area in mm^2 and GT of the group: those of A (same identity, same frame).

Extent-only control (``--xtemplate-mode extent``): instead of step 2 the working mesh of A cropped
to the footprint of the SAME map A -> B (faces of A with all three vertices among those cited by ``vid``, cleaned like the map:
``ext_idx``, ``ext_faces``; area within 3% of the remapped one, ``trim``): the extent changes, not the connectivity.

Draw (``draw``): for each view of the group, with probability p, a template B uniform among the open ones of the sources
of the run different from A (``configure``; FaMoS and the non-open 3DMMs: never); own generator SeedSequence([*group seed,
``XT_KEY``]), so the draws of the group stay those of before and regen.py regenerates everything from the seed. Label of the
view ``<discretization>@<B>`` (a topology different from those of A: the cross_topology pairs see it); ``xtemplate``
in the recipe (p, mode, targets, sha1 of the maps, templates and regions), B among the sources of the group (inherited license).

    v3_work/unified_gt/run.sh v3_work/stream/xtemplate.py build                     (CPU, minutes per pair)
    v3_work/unified_gt/run.sh v3_work/stream/xtemplate.py trim --tau 1              (after build: the final maps)
    v3_work/unified_gt/run.sh v3_work/stream/xtemplate.py residual --n-ids 10 --workers 32
    v3_work/unified_gt/run.sh v3_work/stream/xtemplate.py validate --n 20       (geometry and GT, + render)
    (job: v3_work/stream/slurm/xtemplate.sbatch)

Open space (``FORMA_UGT_SPACE=open_e8``, v3_work/unified_gt/ugt.py; open-only variant of the big run): maps in
``datasets/STREAM/maps/xtemplate_<space>``, evidence in ``experiments/runs/evidence/xtemplate/<space>``, and the templates of the three
generators rebuilt in the space (``templates``: ct_transfer.build_template, unchanged, with the template directory and
the cache of the control NICPs moved to ``datasets/CROSS_TEMPLATE/templates_<space>`` and ``cache_<space>``; the
cross-template benchmark is not touched): FLAME 2023 Open on its own mask (1,728 v., flame_region.py --mask own,
no FLAME_masks.pkl), frame of mu of the space, unified points of the space as landmarks.
    FORMA_UGT_SPACE=open_e8 v3_work/unified_gt/run.sh v3_work/stream/xtemplate.py templates     (then build, trim, ...)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import sources as S  # noqa: E402

XT_TEMPLATES = ("gnm", "ict", "flame2023")
# topologies and regions used (v3_work/mm/loaders.py, sources.py: patch = working mesh); ``build`` checks the vertices
REGIONS = {"gnm": ("GNM Head, hockey_mask (Apache-2.0)", 9022),
           "ict": ("ICT-FaceKit, patch Face (MIT)", 9409),
           "flame2023": ("FLAME 2023 Open (CC-BY-4.0), 'face' mask of FLAME_masks.pkl like the open training "
                         "(loaders.load_flame)", 1787)}
SPACE = os.environ.get("FORMA_UGT_SPACE", "").strip()          # GT space (ugt.py): empty = E8, the previous maps
if SPACE:
    REGIONS["flame2023"] = (f"FLAME 2023 Open (CC-BY-4.0), own mask of the space {SPACE} (flame_region.py --mask "
                            "own, without FLAME_masks.pkl; loaders.load_flame)", 1728)
XT_DIR = S.MAPS_DIR / ("xtemplate" + (f"_{SPACE}" if SPACE else ""))
XT_KEY = 7707                  # seed element of the generator of the cross-template views
MODES = ("remap", "extent")
MISFIT_MM = 2.0                # = ct_common.MISFIT_MM
EVID = S.REPO_ROOT / "experiments" / "runs" / "evidence" / "xtemplate" / SPACE


def map_path(a: str, b: str, raw: bool = False) -> Path:
    return XT_DIR / f"{a}__{b}{'.raw' if raw else ''}.npz"


@lru_cache(maxsize=None)
def load(a: str, b: str, raw: bool = False) -> dict:
    """Map A -> B: ``vid`` (n, 3) vertices of A, ``bary`` (n, 3), ``faces`` (m, 3) on the n vertices, ``b_idx`` (n,) kept
    vertices of B, ``n_a``, ``n_b``, ``ext_idx`` / ``ext_faces`` (footprint of the extent control: vertices and faces of A), ``sha1``
    of the arrays. ``raw``: before the coherence cut (``trim``)."""
    with np.load(map_path(a, b, raw)) as z:
        m = {k: z[k] for k in ("vid", "bary", "faces", "b_idx", "n_a", "n_b", "ext_idx", "ext_faces") if k in z.files}
    m["n_a"], m["n_b"] = int(m["n_a"]), int(m["n_b"])
    m["sha1"] = hashlib.sha1(b"".join(np.ascontiguousarray(m[k]).tobytes() for k in
                                      ("vid", "bary", "faces", "b_idx", "ext_idx", "ext_faces") if k in m)).hexdigest()[:16]
    return m


def remap(V: np.ndarray, m: dict) -> np.ndarray:
    return np.einsum("nk,nkd->nd", m["bary"], np.asarray(V, dtype=np.float64)[m["vid"]])


def apply(a: str, b: str, V: np.ndarray, F: np.ndarray, mode: str = "remap") -> tuple[np.ndarray, np.ndarray]:
    """Steps 1-2 (see above): (V, F) of the base mesh of A (view_mesh) on the connectivity of B (``remap``) or cropped
    to the support of B (``extent``); to be discretized afterwards like a view of A."""
    import mesh_ops as mo
    Vw, _ = mo.prepare_open_surface(V, F)
    m = load(a, b)
    if len(Vw) != m["n_a"]:
        raise ValueError(f"xtemplate {a}->{b}: working mesh with {len(Vw)} vertices, the map wants {m['n_a']}")
    return (remap(Vw, m), m["faces"]) if mode == "remap" else (Vw[m["ext_idx"]], m["ext_faces"])


class XTSource:
    """Source of the pair (pseudo-domain ``A>B`` of gpu_producer): the identities of A, the meshes after ``apply``. For the entries
    of the pool (gpu_views.make_entry) and their regeneration (regen.py)."""

    kind = "xt"

    def __init__(self, src, a: str, b: str, mode: str) -> None:
        self.src, self.a, self.b, self.mode, self.name = src, a, b, mode, f"{a}>{b}"

    def identity(self, rng: np.random.Generator):
        return self.src.identity(rng)

    def view_mesh(self, z, rng: np.random.Generator, expr: bool):
        V, F, tag = self.src.view_mesh(z, rng, expr)
        return (*apply(self.a, self.b, V, F, self.mode), tag)


_XS: dict = {}


def source(src, a: str, b: str, mode: str) -> XTSource:
    """XTSource of the pair, one per source (the cache of the entries of regen.py is per source id)."""
    k = (id(src), a, b, mode)
    if k not in _XS:
        _XS[k] = XTSource(src, a, b, mode)
    return _XS[k]


def label_of(label: str, b) -> str:
    return f"{label}@{b}" if b else label


def configure(cfg, domains) -> None:
    """``cfg.xt_targets`` {A: [B, ...]} and ``cfg.xt_recipe`` from ``cfg.xtemplate``; with p = 0 nothing (previous recipe)."""
    p = float(getattr(cfg, "xtemplate", 0.0) or 0.0)
    cfg.xt_targets = {}
    if p <= 0:
        return
    if not 0 < p <= 1:
        raise SystemExit(f"--xtemplate {p}: probability outside (0, 1]")
    if not cfg.provenance:
        raise SystemExit("--xtemplate requires --provenance (the generator of the views is from the group seed)")
    if getattr(cfg, "mm_aug_probs", None):
        raise SystemExit("--xtemplate with --mm-aug: not supported (the multipliers do not go through view_recipe)")
    if getattr(cfg, "subdiv", None):
        raise SystemExit("--xtemplate with --subdiv: the map is on the non-subdivided working mesh")
    mode = getattr(cfg, "xtemplate_mode", "remap")
    if mode not in MODES:
        raise SystemExit(f"--xtemplate-mode {mode} not in {MODES}")
    open_ = [d for d in XT_TEMPLATES if d in domains]
    cfg.xt_targets = {a: [b for b in open_ if b != a] for a in open_ if len(open_) > 1}
    if not cfg.xt_targets:
        raise SystemExit(f"--xtemplate: at least two open templates {XT_TEMPLATES} are needed among the sources {list(domains)}")
    pairs = [(a, b) for a, bs in cfg.xt_targets.items() for b in bs]
    cfg.xt_recipe = {"p": p, "mode": mode, "targets": cfg.xt_targets, "key": XT_KEY,
                     "maps": {f"{a}__{b}": load(a, b)["sha1"] for a, b in pairs + [(b, a) for a, b in pairs]},
                     "kept_fraction": {f"{a}__{b}": float(len(load(a, b)["b_idx"]) / load(a, b)["n_b"]) for a, b in pairs},
                     "templates": {d: list(REGIONS[d]) for d in open_}}


def draw(xt: dict | None, seed, n_views: int, domain: str) -> list:
    """Template B (or None) of each view of the group: ``xt`` = ``cfg.xt_recipe`` or ``recipe['xtemplate']``."""
    tg = (xt or {}).get("targets", {}).get(domain, [])
    if not tg:
        return [None] * n_views
    rg = np.random.default_rng(np.random.SeedSequence([*(int(x) for x in seed), int(xt["key"])]))
    u, k = rg.random(n_views), rg.integers(len(tg), size=n_views)
    return [tg[int(j)] if x < float(xt["p"]) else None for x, j in zip(u, k)]


def check_recipe(xt: dict) -> None:
    """The local maps are those of the recipe (regen.py)."""
    for ab, h in xt["maps"].items():
        if load(*ab.split("__"))["sha1"] != h:
            raise SystemExit(f"xtemplate {ab}: local map different from that of the recipe ({h})")


# --- construction and residuals (venv of the unified GT: open3d, nicp) -----------------------------------------

def _ct():
    sys.path.insert(0, str(S.REPO_ROOT / "experiments" / "cross_template"))
    import ct_transfer as CT
    CT.NI._spsolve_system = CT.solve_normal
    if SPACE:          # templates and control NICPs of the open space, apart from those of the benchmark
        CT.K.TPL_DIR = CT.K.DATA / f"templates_{SPACE}"
        CT.K.CACHE = CT.K.DATA / f"cache_{SPACE}"
    return CT


def templates() -> None:
    """Open space: the templates of the three generators in the space (ct_transfer.build_template, unchanged)."""
    if not SPACE:
        raise SystemExit("templates only in an open space (FORMA_UGT_SPACE): the E8 templates are those of the benchmark")
    CT = _ct()
    CT.K.TPL_DIR.mkdir(parents=True, exist_ok=True)
    for t in XT_TEMPLATES:
        CT.build_template(t)


def _face_set(F: np.ndarray) -> np.ndarray:
    F = np.sort(np.asarray(F, dtype=np.int64), axis=1)
    return F[np.lexsort(F.T[::-1])]


def _vertex_manifold(F: np.ndarray) -> np.ndarray:
    import igl
    vm = igl.is_vertex_manifold(np.asarray(F, dtype=np.int64))
    return np.asarray(vm[0] if isinstance(vm, tuple) else vm).astype(bool).ravel()


TOOTH_DEG = 110.0          # outer-border vertex with interior angle (sum of the angles of its faces) below this: a tooth
NOTCH_DEG = 250.0          # above: a notch


def _corner_sum(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Sum of the angles (degrees) of the incident faces per vertex (180 on a straight border, 360 in the interior)."""
    out = np.zeros(int(F.max()) + 1)
    for k in range(3):
        e1, e2 = V[F[:, (k + 1) % 3]] - V[F[:, k]], V[F[:, (k + 2) % 3]] - V[F[:, k]]
        c = (e1 * e2).sum(1) / np.maximum(np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1), 1e-30)
        np.add.at(out, F[:, k], np.degrees(np.arccos(np.clip(c, -1, 1))))
    return out


def _clean(C, F: np.ndarray, V: np.ndarray | None = None) -> np.ndarray:
    """Largest component without bowtie vertices (two fans, left by the cuts: qslim of remesh, down8k and up60k
    fails), without "ears" (faces with >= 2 border edges) and, with ``V``, without teeth of the outer border (the faces
    of the vertices with interior angle < TOOTH_DEG), removed as long as there are any."""
    F = C.largest_component(F)
    while True:
        bad = np.intersect1d(np.flatnonzero(~_vertex_manifold(F)), F)      # only the used vertices
        ear = C.boundary_edge_mask(F).sum(1) >= 2
        if V is not None:
            outer = _loops(V, F)[0][0]
            bad = np.union1d(bad, outer[_corner_sum(V, F)[outer] < TOOTH_DEG])
        if not len(bad) and not ear.any():
            return F
        F = C.largest_component(F[~(np.isin(F, bad).any(1) | ear)])


def _loops(V: np.ndarray, F: np.ndarray) -> list:
    """Borders of the mesh: [(vertices, length)] per component of the border edges, longest first (the outer border)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    E = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    u, cnt = np.unique(E, axis=0, return_counts=True)
    be = u[cnt == 1]
    if not len(be):
        return []
    n = int(F.max()) + 1
    _, lab = connected_components(coo_matrix((np.ones(len(be)), (be[:, 0], be[:, 1])), shape=(n, n)), directed=False)
    el = np.linalg.norm(V[be[:, 0]] - V[be[:, 1]], axis=1)
    out = [(np.unique(be[lab[be[:, 0]] == k]), float(el[lab[be[:, 0]] == k].sum())) for k in np.unique(lab[be[:, 0]])]
    return sorted(out, key=lambda x: -x[1])


def _stats(C, a: str, b: str, TA: dict, TB: dict) -> dict:
    m = load(a, b)
    Vx = remap(TA["V"], m)
    nz = C.face_normals(Vx, m["faces"], unit=False)
    return {"n_verts_xt": int(len(m["b_idx"])), "n_faces_xt": int(len(m["faces"])),
            "kept_fraction_b": float(len(m["b_idx"]) / len(TB["V"])),
            "area_mm2": {"a": float(C.face_areas(TA["V"], TA["F"]).sum()), "b": float(C.face_areas(TB["V"], TB["F"]).sum()),
                         "xt": float(C.face_areas(Vx, m["faces"]).sum())},
            "mean_normal_z_xt": float(nz.sum(0)[2] / np.linalg.norm(nz, axis=1).sum()), "sha1": m["sha1"]}


def trim(tau: float) -> None:
    """Coherence cut (cheap refinement, after ``build`` of all the pairs): a vertex v of B stays in the map
    A -> B if, carried onto the mean of A and then back onto the mean of B with the map B -> A (both raw), it comes back within
    ``tau`` mm of itself; the cut applies ONLY to the strip connected to the outer border, where the NICP projection
    slides along the sides of the face (return up to 10 mm on the means, measured), not near the inner holes. Then
    ``_clean`` (ears, non-manifold vertices) and the footprint of the extent control from the same map."""
    CT = _ct()
    C = CT.C
    for a in XT_TEMPLATES:
        for b in XT_TEMPLATES:
            if a == b:
                continue
            TA, TB = CT.template(a), CT.template(b)
            ab, ba = load(a, b, True), load(b, a, True)
            on_b = np.full((ab["n_a"], 3), np.nan)            # vertices of A on the mean of B (map B -> A)
            on_b[ba["b_idx"]] = remap(TB["V"], ba)
            back = remap(on_b, ab)                            # v -> mean of A -> mean of B
            err = np.linalg.norm(back - TB["V"][ab["b_idx"]], axis=1)
            # only the incoherent strip connected to the OUTER border (vertices beyond tau connected to each other up to the outer
            # border); near the inner holes (nostrils, mouth) the raw map stays, which has support there
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            Fr = ab["faces"].astype(np.int64)
            bad = ~(np.isfinite(err) & (err <= tau))
            E = np.vstack([Fr[:, [0, 1]], Fr[:, [1, 2]], Fr[:, [2, 0]]])
            E = E[bad[E].all(1)]
            n = len(err)
            _, lab = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)), directed=False)
            outer = _loops(TB["V"][ab["b_idx"]], Fr)[0][0]
            drop = bad & np.isin(lab, lab[outer[bad[outer]]])
            _, F, idx = C.compact(ab["vid"], _clean(C, Fr[~drop[Fr].any(1)], TB["V"][ab["b_idx"]]))
            vid = ab["vid"][idx]
            # footprint of the extent control: the faces of A with the barycentre within d mm of the remapped region (same
            # surface: outside the region the distance is that from its border), d in 1-3 mm with the closest area. The faces of A with all three vertices among those cited by vid (the internal review's request)
            # work only if A is sparser than B: with FLAME 2023 as B and GNM as A only 0.6% of the area remained
            Fa = TA["F"].astype(np.int64)
            Vx, Fx = remap(TA["V"], {"vid": vid, "bary": ab["bary"][idx]}), F.astype(np.int64)
            dc = C.Surface(Vx, Fx).closest(TA["V"][Fa].mean(1))["dist"]
            ax = float(C.face_areas(Vx, Fx).sum())
            ext = {d: _clean(C, Fa[dc < d], TA["V"]) for d in (1.0, 1.5, 2.0, 2.5, 3.0)}     # the threshold with the closest area
            d_ext = min(ext, key=lambda d: abs(C.face_areas(TA["V"], ext[d]).sum() / ax - 1))
            _, Fe, eidx = C.compact(TA["V"], ext[d_ext])
            C.save_npz(map_path(a, b), vid=vid, bary=ab["bary"][idx], faces=F.astype(np.int32),
                       b_idx=ab["b_idx"][idx], n_a=np.int64(ab["n_a"]), n_b=np.int64(ab["n_b"]),
                       ext_idx=eidx.astype(np.int32), ext_faces=Fe.astype(np.int32))
            load.cache_clear()
            jp = EVID / "maps" / f"{a}__{b}.json"
            info = json.loads(jp.read_text())
            fin = np.isfinite(err)
            info["trim"] = {"tau_mm": tau, "cycle_err_mm_raw": {"median": float(np.median(err[fin])),
                                                                 "p95": float(np.percentile(err[fin], 95)),
                                                                 "max": float(err[fin].max())},
                            "no_cycle": int((~fin).sum()), "over_tau": int((err[fin] > tau).sum()),
                            "dropped_outer_band": int(drop.sum()), "kept_inner_over_tau": int((bad & ~drop).sum()),
                            **_stats(C, a, b, TA, TB)}
            t = info["trim"]
            t["area_mm2"]["extent"] = float(C.face_areas(TA["V"][eidx], Fe).sum())
            t["area_extent_over_xt"] = t["area_mm2"]["extent"] / t["area_mm2"]["xt"]
            t["extent_centroid_mm"] = d_ext
            C.save_json(jp, info)
            print(f"[xt-trim] {a}->{b}: raw return median {t['cycle_err_mm_raw']['median']:.3f} p95 "
                  f"{t['cycle_err_mm_raw']['p95']:.2f} mm; kept {t['n_verts_xt']}/{info['n_verts_b']} vertices of B "
                  f"(before {info['n_verts_xt']}), area {t['area_mm2']['xt']:.0f} mm2, extent/remap {t['area_extent_over_xt']:.3f}, "
                  f"outer strip removed {t['dropped_outer_band']}, inner beyond tau kept {t['kept_inner_over_tau']}", flush=True)


def build_pair(a: str, b: str) -> dict:
    """The map A -> B (see above), raw (before ``trim``), and its statistics."""
    import mesh_ops as mo
    CT = _ct()
    NI, C = CT.NI, CT.C
    t0 = time.time()
    TA, TB = CT.template(a), CT.template(b)
    src = S.MMSource(a, S.Unified())           # numbering of the stream working mesh = that of the template
    Vw, Fw = mo.prepare_open_surface(src.mean_w, src.faces)
    if len(Vw) != len(TA["V"]) or len(Vw) != REGIONS[a][1] or not np.array_equal(_face_set(Fw), _face_set(TA["F"])):
        raise SystemExit(f"{a}: the benchmark template does not have the numbering of the stream working mesh")
    lm = np.intersect1d(TA["lm_idx"], TB["lm_idx"])
    j = np.searchsorted(TB["lm_idx"], lm)
    Fa, Fb = TA["F"].astype(np.int64), TB["F"].astype(np.int64)
    V0 = C.apply_sim(TB["V"], *C.umeyama(TB["P"][lm], TA["P"][lm]))
    c = V0.mean(0)
    s = float(np.abs(V0 - c).max())
    norm = lambda X: (X - c) / s  # noqa: E731  (normalized coordinates as in ct_transfer.transfer)
    target = NI.Target(norm(TA["V"]), Fa)
    target.orient_like(norm(V0), C.vertex_normals(V0, Fb))
    out = NI.nicp(norm(V0), Fb, target, TB["lm_tri"][j], TB["lm_bary"][j], norm(TA["P"][lm]))
    Y = out["Y"] * s + c
    mt = target.match(norm(Y), C.vertex_normals(Y, Fb))
    dist = mt["dist"] * s
    keep = ~mt["boundary"] & (dist <= MISFIT_MM) & (mt["cos"] > 0)
    Fk = Fb[keep[Fb].all(1)]
    # triangles of B that fold over the mean of A (inside of the mouth and nostrils of ICT, which A does not have): normal on the
    # mean of A opposite to that on the mean of B, or in a self-intersection on the mean of A
    Xa = np.einsum("nk,nkd->nd", mt["bary"], TA["V"][Fa[mt["tri"]]])
    fold = (C.face_normals(Xa, Fk, unit=False) * C.face_normals(V0, Fk, unit=False)).sum(1) <= 0
    fold[_self_x_tris(Xa, Fk)] = True
    _, Fk, idx = C.compact(Y, _clean(C, Fk[~fold]))
    vid, bary = Fa[mt["tri"][idx]], mt["bary"][idx]
    lm_err = np.linalg.norm(C.bary_interp(Y, Fb[TB["lm_tri"][j]], TB["lm_bary"][j]) - TA["P"][lm], axis=1)
    arrays = {"vid": vid.astype(np.int32), "bary": bary.astype(np.float64), "faces": Fk.astype(np.int32),
              "b_idx": idx.astype(np.int32), "n_a": np.int64(len(TA["V"])), "n_b": np.int64(len(TB["V"]))}
    C.save_npz(map_path(a, b, raw=True), **arrays)
    load.cache_clear()
    area = lambda V, F: float(C.face_areas(V, F).sum())  # noqa: E731
    Vx = remap(TA["V"], load(a, b, True))
    info = {"a": a, "b": b, "n_verts_b": int(len(TB["V"])), "n_verts_xt": int(len(idx)), "n_faces_xt": int(len(Fk)),
            "kept_fraction_b": float(len(idx) / len(TB["V"])), "unsupported_b": int(mt["boundary"].sum()),
            "misfit_b": int((~mt["boundary"] & (dist > MISFIT_MM)).sum()),
            "dist_kept_mm": {"median": float(np.median(dist[idx])), "p95": float(np.percentile(dist[idx], 95)),
                             "max": float(dist[idx].max())},
            "folded_faces_removed": int(fold.sum()), "landmarks": int(len(lm)), "landmark_rms_mm": float(np.sqrt((lm_err ** 2).mean())),
            "area_mm2": {"a": area(TA["V"], Fa), "b": area(TB["V"], Fb), "xt": area(Vx, Fk)},
            "mean_normal_z_xt": float(C.face_normals(Vx, Fk, unit=False).sum(0)[2]
                                      / np.linalg.norm(C.face_normals(Vx, Fk, unit=False), axis=1).sum()),
            "nicp_log": out["log"], "sha1_raw": load(a, b, True)["sha1"], "seconds": time.time() - t0}
    C.save_json(EVID / "maps" / f"{a}__{b}.json", info)
    print(f"[xt-build] {a}->{b}: {info['n_verts_xt']}/{info['n_verts_b']} vertices of B, area {info['area_mm2']['xt']:.0f} "
          f"mm2 (A {info['area_mm2']['a']:.0f}, B {info['area_mm2']['b']:.0f}), median distance {info['dist_kept_mm']['median']:.3f} "
          f"mm, landmark rms {info['landmark_rms_mm']:.2f} mm, {info['seconds']:.0f}s", flush=True)
    return info


def _nicp_full(task) -> tuple:
    """The transfer of the benchmark (ct_transfer.transfer, unchanged) BEFORE the cut: Y on all the vertices of the
    template, distance from the source and vertices without support (``finish`` intercepted)."""
    CT = _ct()
    path = CT.K.CACHE / "xt_nicp" / ("__".join(task) + ".npz")     # data derived from the benchmark identities: outside git
    if path.exists():
        with np.load(path) as z:
            return task, {k: z[k] for k in z.files}
    cap = {}

    def fin(rec, Y, Ft, dist, unsup, P):
        cap.update(Y=Y, dist=dist, unsup=unsup)
        return {}
    CT.finish = fin
    CT.transfer(*task)
    CT.C.save_npz(path, **cap)
    return task, cap


def residual(a) -> None:
    """Per benchmark identity: NICP towards A, map A -> B, against NICP towards B (mm, GT-F frame)."""
    import multiprocessing as mp
    CT = _ct()
    C = CT.C
    srcs = a.sources.split(",")
    ids = {s: CT.K.subjects(s)[: a.n_ids] for s in srcs}
    tasks = [(s, sid, t) for s in srcs for sid in ids[s] for t in XT_TEMPLATES]
    for s in srcs:
        CT.source_model(s)
    CT.space()
    if not SPACE:             # the common region of the benchmark (9 templates): in the open spaces it does not exist and is not needed
        CT.common_faces()
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as pool:
        Y = dict(pool.imap_unordered(_nicp_full, sorted(tasks, key=lambda t: t[2] == "flame2023"), chunksize=1))
    print(f"[xt-res] {len(tasks)} NICP in {time.time() - t0:.0f}s", flush=True)
    rows = []
    for s in srcs:
        for sid in ids[s]:
            head = CT.source_identity(s, sid)
            surf = C.Surface(head["V"], head["F"])
            for ta, tb, raw in ((x, y, r) for x in XT_TEMPLATES for y in XT_TEMPLATES for r in (False, True) if x != y):
                m = load(ta, tb, raw)
                ya, yb = Y[(s, sid, ta)], Y[(s, sid, tb)]
                ok_a = ~ya["unsup"] & (ya["dist"] <= MISFIT_MM)
                ok = ok_a[m["vid"]].all(1) & ~yb["unsup"][m["b_idx"]] & (yb["dist"][m["b_idx"]] <= MISFIT_MM)
                Yh, Yb = remap(ya["Y"], m), yb["Y"][m["b_idx"]]
                d = np.linalg.norm(Yh - Yb, axis=1)[ok]
                ds = surf.closest(Yh[ok])["dist"]
                edge = np.linalg.norm(Yb[m["faces"][:, 0]] - Yb[m["faces"][:, 1]], axis=1)
                rows.append({"source": s, "sid": sid, "a": ta, "b": tb, "map": "raw" if raw else "final", "n": int(ok.sum()),
                             "coverage": float(ok.mean()), "vert_median_mm": float(np.median(d)),
                             "vert_p95_mm": float(np.percentile(d, 95)), "vert_max_mm": float(d.max()),
                             "surf_median_mm": float(np.median(ds)), "surf_p95_mm": float(np.percentile(ds, 95)),
                             "edge_median_mm": float(np.median(edge))})
    EVID.mkdir(parents=True, exist_ok=True)
    (EVID / "residual_rows.json").write_text(json.dumps(rows, indent=0) + "\n")
    L = ["# Map between templates against per-identity NICP (v3_work/stream/xtemplate.py residual)", "",
         f"{len(ids[srcs[0]])} identities per source ({', '.join(srcs)}), the first sorted subjects of the benchmark. For each "
         "identity X and pair A -> B: Y_A = NICP of X on template A (ct_transfer.transfer before the cut), Y^_B = map "
         "A -> B applied to Y_A, Y_B = NICP of X on template B. On the vertices supported by both NICPs (coverage): "
         "'vertex' = |Y^_B - Y_B| per vertex of B (correspondence), 'surface' = distance of Y^_B from the head of X. "
         "Medians across identities of the per-identity statistics; mm, GT-F frame. 'edge' = median length of the "
         "edges of the view (scale of the discretization).", "",
         "| A -> B | map | identities | coverage | vertex median | vertex p95 | vertex max | surface median | "
         "surface p95 | edge |", "|---|---|---|---|---|---|---|---|---|---|"]
    for ta, tb, mp in ((x, y, k) for x in XT_TEMPLATES for y in XT_TEMPLATES for k in ("final", "raw")):
        r = [x for x in rows if x["a"] == ta and x["b"] == tb and x["map"] == mp]
        if not r:
            continue
        med = lambda k: float(np.median([x[k] for x in r]))  # noqa: E731
        L.append(f"| {ta} -> {tb} | {mp} | {len(r)} | {med('coverage'):.3f} | {med('vert_median_mm'):.3f} | "
                 f"{med('vert_p95_mm'):.3f} | {med('vert_max_mm'):.2f} | {med('surf_median_mm'):.3f} | "
                 f"{med('surf_p95_mm'):.3f} | {med('edge_median_mm'):.2f} |")
    (EVID / "residual.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


def _border_index(V: np.ndarray, F: np.ndarray) -> dict:
    """Simple border indices: teeth and notches (fractions of the outer-border vertices with interior angle < TOOTH_DEG and >
    NOTCH_DEG), ears (faces with >= 2 border edges, over the border faces), inner holes (number, perimeter mm)."""
    import ugt as C
    F = np.asarray(F, dtype=np.int64)
    loops = _loops(V, F)
    ang = _corner_sum(V, F)[loops[0][0]]
    bm = C.boundary_edge_mask(F).sum(1)
    return {"teeth": float((ang < TOOTH_DEG).mean()), "notches": float((ang > NOTCH_DEG).mean()),
            "ears": float((bm >= 2).sum() / max((bm >= 1).sum(), 1)), "outer_mm": loops[0][1], "holes": len(loops) - 1,
            "holes_mm": float(sum(x[1] for x in loops[1:]))}


def artifacts(tag: str, map_dir: str = "") -> None:
    """Border indices on the means (frame of mu, mm): native, remapped A -> B, extent control, in
    ``artifacts_<tag>.json``; ``artifacts.md`` compares all the present tags (e.g. before / after)."""
    global XT_DIR
    if map_dir:                                    # maps of another version (e.g. the previous one, rebuilt separately)
        XT_DIR = Path(map_dir)
        load.cache_clear()
    import views as VW
    CT = _ct()
    meshes = {}
    for a in XT_TEMPLATES:
        TA = CT.template(a)
        meshes[f"{a} native"] = (TA["V"], TA["F"])
        for b in XT_TEMPLATES:
            if a == b:
                continue
            m = load(a, b)
            meshes[f"{a} -> {b}"] = (remap(TA["V"], m), m["faces"])
            if "ext_idx" in m:
                meshes[f"{a} extent {b}"] = (TA["V"][m["ext_idx"]], m["ext_faces"])
            else:                                  # before: the crop from the map B -> A
                ba = load(b, a)
                meshes[f"{a} extent {b}"] = (TA["V"][ba["b_idx"]], ba["faces"])
    rows = {}
    for name, (V, F) in meshes.items():         # on the views: the stream discretizations (noisy: the border of original)
        per = {lab: _border_index(*VW.discretize(V, np.asarray(F, np.int64), lab, 1))
               for lab in ("original", "remesh", "down8k", "up60k", "crop")}
        rows[name] = {**{k: per["original"][k] for k in ("teeth", "notches", "ears", "holes", "holes_mm", "outer_mm")},
                      **{f"{k}_views": float(np.mean([x[k] for x in per.values()])) for k in ("teeth", "notches", "ears")},
                      "per_label": per}
    EVID.mkdir(parents=True, exist_ok=True)
    (EVID / f"artifacts_{tag}.json").write_text(json.dumps(rows, indent=1) + "\n")
    tags = sorted(p.stem[len("artifacts_"):] for p in EVID.glob("artifacts_*.json"))
    data = {t: json.loads((EVID / f"artifacts_{t}.json").read_text()) for t in tags}
    keys = ("teeth", "teeth_views", "notches", "notches_views", "ears", "holes", "holes_mm", "outer_mm")
    L = ["# Border artefacts of the cross-template views (v3_work/stream/xtemplate.py artifacts)", "",
         f"On the means of the templates (frame of mu, mm). teeth / notches: fraction of the outer-border vertices with interior "
         f"angle < {TOOTH_DEG:g} / > {NOTCH_DEG:g} degrees (straight border: 180); ears: faces with >= 2 border edges among the "
         "border faces; holes / holes_mm: inner holes, number and total perimeter (mm); outer_mm: outer border (mm). "
         "Without suffix: the mesh (original); _views: mean over original, remesh, down8k, up60k, crop (views.discretize). "
         "'A -> B' is to be compared with 'B native' (same connectivity), 'A extent B' with 'A native'.", "",
         "| mesh | " + " | ".join(f"{k} ({t})" for k in keys for t in tags) + " |",
         "|---|" + "---|" * (len(keys) * len(tags))]
    for r in data[tags[-1]]:
        L.append(f"| {r} | " + " | ".join(f"{data[t].get(r, {}).get(k, float('nan')):.3g}" for k in keys for t in tags) + " |")
    (EVID / "artifacts.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


def _tri_stats(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(areas, minimum angle in degrees, unit normals) of the triangles."""
    e = [V[F[:, (k + 1) % 3]] - V[F[:, k]] for k in range(3)]
    n = np.cross(e[0], -e[2])
    area = 0.5 * np.linalg.norm(n, axis=1)
    L = [np.linalg.norm(x, axis=1) for x in e]
    ang = [np.degrees(np.arccos(np.clip((e[k] * -e[k - 1]).sum(1) / np.maximum(L[k] * L[k - 1], 1e-30), -1, 1)))
           for k in range(3)]
    return area, np.min(ang, axis=0), n / np.maximum(2 * area[:, None], 1e-30)


def _self_x_tris(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Indices of the triangles in a self-intersection (open3d, pairs of triangles without common vertices)."""
    import open3d as o3d
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F.astype(np.int32)))
    return np.unique(np.asarray(m.get_self_intersecting_triangles(), dtype=np.int64))


def _self_x(V: np.ndarray, F: np.ndarray) -> float:
    return float(len(_self_x_tris(V, F)) / len(F))


def _ident(src, rg: np.random.Generator, kind: str):
    """Identity and view: neutral, expr (prior) or extreme (first 10 modes at +-2.5 sigma, expression x 2.5)."""
    if kind != "extreme":
        z = src.identity(rg)
        return src.view_mesh(z, rg, kind == "expr")[0]
    z = np.zeros(src.n_id)
    z[:10] = 2.5 * rg.choice([-1.0, 1.0], size=10)
    old, src.expr_scale = src.expr_scale, 2.5
    try:
        return src.view_mesh(z, rg, True)[0]
    finally:
        src.expr_scale = old


def validate(a) -> None:
    """Geometry (degenerate, flipped triangles, self-intersections, areas, angles) and GT (unified points, size, distances
    between identities) of the remapped views, against the native views of A and of B of the same kind; then the render."""
    import mesh_ops as mo
    from targets import CanonTargets
    CT = _ct()
    C = CT.C
    uni = S.Unified()
    srcs = S.build_sources(list(XT_TEMPLATES), uni)
    tg = CanonTargets(srcs)
    f = {d: tg.mm_factor(d, srcs[d]) for d in XT_TEMPLATES}
    upos = {}
    for d in XT_TEMPLATES:                 # unified points in the numbering of the patch (= working mesh)
        vidx, bary = uni.map_of(d)
        upos[d] = (np.searchsorted(np.asarray(srcs[d].model.region_vertices), vidx), bary)
    work = lambda d, V: mo.prepare_open_surface(V, srcs[d].faces)[0] * f[d]  # noqa: E731  (true mm)
    mean = {d: work(d, srcs[d].view_mesh(np.zeros(srcs[d].n_id), np.random.default_rng(0), False)[0])
            for d in XT_TEMPLATES}
    Fw = {d: mo.prepare_open_surface(srcs[d].mean_w, srcs[d].faces)[1] for d in XT_TEMPLATES}
    rows, gt = [], {}

    def geo(V, F, V0, nsi):
        ar, ang, n = _tri_stats(V, F)
        ar0, _, n0 = _tri_stats(V0, F)
        lr = np.abs(np.log2(np.maximum(ar, 1e-30) / ar0))
        return {"degenerate": float((ar < 1e-3 * np.median(ar0)).mean()), "min_angle_lt5": float((ang < 5).mean()),
                "min_angle_p1": float(np.percentile(ang, 1)), "flipped": float(((n * n0).sum(1) < 0).mean()),
                "area_log2_p50": float(np.median(lr)), "area_log2_p99": float(np.percentile(lr, 99)),
                "self_x": _self_x(V, F) if nsi else float("nan")}

    for kind in ("neutral", "expr", "extreme"):
        for A in XT_TEMPLATES:
            rg = np.random.default_rng([a.seed, XT_TEMPLATES.index(A), ("neutral", "expr", "extreme").index(kind)])
            meshes = [work(A, _ident(srcs[A], rg, kind)) for _ in range(a.n)]
            for k, V in enumerate(meshes):          # reference: the native views of A
                rows.append({"kind": kind, "a": A, "b": "-", **geo(V, Fw[A], mean[A], k < a.n_selfx)})
            for B in XT_TEMPLATES:
                if B == A:
                    continue
                m = load(A, B)
                X0 = remap(mean[A], m)
                PA = np.stack([np.einsum("nkd,nk->nd", V[upos[A][0]], upos[A][1]) for V in meshes])
                inv = -np.ones(m["n_b"], dtype=np.int64)
                inv[m["b_idx"]] = np.arange(len(m["b_idx"]))
                pb, bb = upos[B]
                ok = (inv[pb] >= 0).all(1)
                for k, V in enumerate(meshes):
                    X = remap(V, m)
                    rows.append({"kind": kind, "a": A, "b": B, **geo(X, m["faces"], X0, k < a.n_selfx)})
                PX = np.stack([np.einsum("nkd,nk->nd", remap(V, m)[inv[pb[ok]]], bb[ok]) for V in meshes])
                err = np.linalg.norm(PX - PA[:, ok], axis=2)
                cs = lambda P: np.sqrt(((P - P.mean(1, keepdims=True)) ** 2).sum((1, 2)))  # noqa: E731
                r = {"points": int(ok.sum()), "points_total": int(len(ok)), "point_err_median_mm": float(np.median(err)),
                     "point_err_p95_mm": float(np.percentile(err, 95)),
                     "centroid_size_rel_err_max": float(np.abs(cs(PX) / cs(PA[:, ok]) - 1).max())}
                if kind == "neutral":               # distances between identities on the reconstructible points: form (rigid) and
                    for tag, sc in (("FR", False), ("SR", True)):     # shape (similarity, at unit size)
                        D = np.zeros((2, a.n, a.n))
                        for s_, P in enumerate((PA[:, ok], PX)):
                            Pn = P / cs(P)[:, None, None] if sc else P
                            for i in range(a.n):
                                for j in range(i + 1, a.n):
                                    T = C.umeyama(Pn[i], Pn[j], scale=False)
                                    D[s_, i, j] = np.sqrt(((C.apply_sim(Pn[i], *T) - Pn[j]) ** 2).sum(1).mean())
                        iu = np.triu_indices(a.n, 1)
                        from scipy.stats import spearmanr
                        r[f"{tag}_rel_err_median"] = float(np.median(np.abs(D[1][iu] / D[0][iu] - 1)))
                        r[f"{tag}_spearman"] = float(spearmanr(D[0][iu], D[1][iu])[0])
                gt[f"{kind}:{A}->{B}"] = r
    out = {"rows": rows, "gt": gt, "n": a.n, "n_selfx": a.n_selfx,
           "kept_fraction": {f"{x}__{y}": float(len(load(x, y)["b_idx"]) / load(x, y)["n_b"])
                             for x in XT_TEMPLATES for y in XT_TEMPLATES if x != y}}
    EVID.mkdir(parents=True, exist_ok=True)
    (EVID / "validate.json").write_text(json.dumps(out, indent=0) + "\n")
    keys = ("degenerate", "min_angle_lt5", "min_angle_p1", "flipped", "area_log2_p50", "area_log2_p99", "self_x")
    L = ["# Cross-template views: geometry and GT (v3_work/stream/xtemplate.py validate)", "",
         f"{a.n} identities per kind and template A (neutral: prior; expr: prior with expression; extreme: first 10 identity "
         "modes at +-2.5 sigma, random signs, expression x 2.5). Row 'A (native)': the views of A on its working "
         "mesh, against the mean of A; rows 'A -> B': the same mesh remapped, against the remapped mean of A. Means "
         f"across identities; self-intersections (open3d) on the first {a.n_selfx}. degenerate: area < 1e-3 x median of the "
         "reference; flipped: normal opposite to that of the reference; area: |log2| of the ratio with the reference.", "",
         "| kind | A -> B | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
    for kind in ("neutral", "expr", "extreme"):
        for A in XT_TEMPLATES:
            for B in ("-",) + tuple(x for x in XT_TEMPLATES if x != A):
                r = [x for x in rows if x["kind"] == kind and x["a"] == A and x["b"] == B]
                L.append(f"| {kind} | {A + ' (native)' if B == '-' else A + ' -> ' + B} | "
                         + " | ".join(f"{np.nanmean([x[k] for x in r]):.4g}" for k in keys) + " |")
    L += ["", "## GT: reconstructible unified points on the remapped view (unified map of B) against those of A", "",
          "| kind | A -> B | points | median error mm | p95 mm | size (centroid) max rel. error | FR rel. err. "
          "median | FR Spearman | SR rel. err. median | SR Spearman |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in gt.items():
        kind, ab = k.split(":")
        L.append(f"| {kind} | {ab} | {r['points']}/{r['points_total']} | {r['point_err_median_mm']:.3f} | "
                 f"{r['point_err_p95_mm']:.3f} | {r['centroid_size_rel_err_max']:.4f} | "
                 + " | ".join(f"{r.get(x, float('nan')):.4f}" for x in ("FR_rel_err_median", "FR_spearman",
                                                                       "SR_rel_err_median", "SR_spearman")) + " |")
    L += ["", "Fraction of the vertices of B kept (support of A, no extrapolation): "
          + ", ".join(f"{k} {v:.3f}" for k, v in out["kept_fraction"].items()), ""]
    (EVID / "validate.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)
    render(srcs, f, a.seed)


def render(srcs: dict, f: dict, seed: int) -> None:
    """Visual check: for each A a view with expression, native, remapped onto the other two templates and the
    extent-only control; Lambertian shading with the edges (the connectivity is visible), frontal view."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    import mesh_ops as mo
    light = np.array([0.25, 0.35, 1.0]) / np.linalg.norm([0.25, 0.35, 1.0])
    fig, axes = plt.subplots(len(XT_TEMPLATES), 4, figsize=(12, 3.3 * len(XT_TEMPLATES)))
    for r, A in enumerate(XT_TEMPLATES):
        rg = np.random.default_rng([seed, 99, r])
        V, F, _ = srcs[A].view_mesh(srcs[A].identity(rg), rg, True)
        Vw, Fw = mo.prepare_open_surface(V, F)
        Bs = [b for b in XT_TEMPLATES if b != A]
        panels = [(Vw, Fw, f"{A} native ({len(Vw)} v.)")]
        panels += [(*apply(A, b, V, F), f"{A} -> {b} ({len(load(A, b)['b_idx'])} v.)") for b in Bs]
        panels.append((*apply(A, Bs[0], V, F, "extent"), f"{A} cropped to the support of {Bs[0]} (extent)"))
        for c, (X, G, title) in enumerate(panels):
            ax = axes[r, c]
            X = X * f[A]
            _, _, n = _tri_stats(X, G)
            keep = n[:, 2] > 0
            order = np.argsort(X[G].mean(1)[:, 2][keep])
            col = np.outer(0.15 + 0.85 * np.clip(n[keep] @ light, 0, 1)[order], [0.86, 0.72, 0.62])
            ax.add_collection(PolyCollection(X[G][keep][order][:, :, :2], facecolors=col, edgecolors=(0, 0, 0, 0.35),
                                             linewidths=0.08))
            ax.set_xlim(X[:, 0].min(), X[:, 0].max())
            ax.set_ylim(X[:, 1].min(), X[:, 1].max())
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_title(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(EVID / "render_xtemplate.png", dpi=220)
    print(f"[xt-render] {EVID / 'render_xtemplate.png'}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("templates", "build", "trim", "residual", "validate", "artifacts"))
    p.add_argument("--tag", default="dopo", help="artifacts: label of the measurement")
    p.add_argument("--map-dir", default="", help="artifacts: directory of the maps (default that of the stream)")
    p.add_argument("--tau", type=float, default=1.0, help="trim: maximum return on the means, mm")
    p.add_argument("--n", type=int, default=20, help="validate: identities per kind and template")
    p.add_argument("--n-selfx", type=int, default=3, help="validate: identities with the self-intersection check")
    p.add_argument("--seed", type=int, default=20261022)
    p.add_argument("--pairs", default="", help="A__B comma separated (default: all ordered pairs)")
    p.add_argument("--sources", default="hifi3d,facescape,faceverse")
    p.add_argument("--n-ids", type=int, default=10)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    if a.stage == "templates":
        templates()
    elif a.stage == "build":
        pairs = [x.split("__") for x in a.pairs.split(",") if x] or \
            [(x, y) for x in XT_TEMPLATES for y in XT_TEMPLATES if x != y]
        for x, y in pairs:
            build_pair(x, y)
    elif a.stage == "artifacts":
        artifacts(a.tag, a.map_dir)
    elif a.stage == "trim":
        trim(a.tau)
    elif a.stage == "residual":
        residual(a)
    else:
        validate(a)


if __name__ == "__main__":
    main()

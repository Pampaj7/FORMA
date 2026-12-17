#!/usr/bin/env python3
"""Amendment 3 (POST HOC): input of the arms cropped to the region of B, crops of the synthetic held-out set
(PROTOCOL_amendment_3.md, sect. 1, 2, 5).

    experiments/outlineB/run_o3d.sh experiments/baselines_param/bp_e3.py check-region
    experiments/outlineB/run_o3d.sh experiments/baselines_param/bp_e3.py crop --tmp <T> --workers 64
    experiments/run.sh experiments/baselines_param/bp_e3.py stage-heldout --tmp <T>
    experiments/run.sh experiments/baselines_param/bp_e3.py tasks --tmp <T>
    (bp_e3.sbatch; the deltas in bp_paired_e3.py)

``check-region``: ``bp.region`` rerun per (view, model) gives back the vertices of ``region.npz`` (the region is not
touched). Output ``e3/check_region.json``.

``crop`` (sect. 1): per (view, model) the region of ``region.npz`` placed on the reference of the view as in
``bp.region`` (barycentres, ``bp.rigid_icp`` with threshold 1000 mm then ``REGION_DIST_MM``), then for each of the 600 meshes
of the store of the arms: region brought onto the mesh in mm (``blmm.to_mm``) with ``bp.rigid_icp``, vertices of the mesh
kept if the nearest point on the region (``bp.Surface``) is closer than ``REGION_DIST_MM`` and falls on a triangle
that does not touch the border of the region (the exclusion of ``bp.loop_correspondences``), triangles with all three vertices kept,
largest connected component, unreferenced vertices removed. Raw coordinates (native units) in the folder
``<T>/crop/<view>_<model>/in``; FaceVerse with the faces flipped (``zs_stage.py --flip-faces``). Per-mesh diagnostics
(vertices, areas in mm^2, coverage of the region with the voting rule of ``bp.region``) in
``e3/crop/<view>_<model>.npz`` and the summary in ``e3/crop_stats.json``.

``stage-heldout`` (sect. 2): ``fact_calib.stage`` (imported, read-only) with only the ``crop`` labels in
``<T>/heldout/in``, table ``<T>/heldout/crop_table.npz``; then the merged table (that of the calibration cache
+ the crops) in ``<T>/heldout/scale_table.npz``.

``tasks``: the ``ops|tables|dist_npz|checkpoint|output`` rows of the embeddings (experiment 1 on every crop, check
of the chain on the cache of the HIFI3D store, experiment 2 on the 1,800 held-out meshes), for the GPU queues of the sbatch.
Checkpoint and ``--dist_npz`` from the ``embeddings.npz`` and from the ``eval_key.txt`` of the store of the view.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[1]
OUT = REPO / "experiments" / "runs" / "evidence" / "baselines_param"
E3 = OUT / "e3"
EV = REPO / "experiments" / "runs" / "evidence" / "trainer_v3"
EVAL = EV / "ablations" / "c3f_eval"
NEUTRAL_EMB = REPO / "experiments" / "runs" / "evidence" / "faceverse_neutral" / "embed"
# view -> folder of the stores of the arms (fact_paired.FORM_DIR, plus the neutral one of bp_paired.NEUTRAL_EMB)
FORM_DIR = {"hifi3d": EVAL / "form_hifi", "facescape": EVAL / "form_devfs", "faceverse": EVAL / "form_fv_expr",
            "faceverse_neutral": NEUTRAL_EMB}
CROP_VIEWS = ("hifi3d", "facescape", "faceverse", "faceverse_neutral")      # bp.CROP_VIEWS
REGION_MODELS = ("gnm", "flame2023")                                        # bp.MODELS
FLIP = ("faceverse", "faceverse_neutral")             # faces flipped in the stores (zs_stage.py --flip-faces)
# (prefix of the fact_paired columns, variant of the tag, epoch): the arms of the amendment (fact_paired.MODELS)
ARMS = (("factorized_s1234", "factorized", "072"), ("factorized_s2345", "factorizeds2345", "072"),
        ("ctrlfr_s1234", "ctrlfr", "072"), ("ctrlfr_s2345", "ctrlfrs2345", "072"),
        ("factorizedc3m_e123", "factorizedc3m", "123"), ("factorizedc3m_e205", "factorizedc3m", "205"))
MIN_VERTICES = 500                                     # below: crop failed (sect. 1)
TOPOLOGIES = ("crop", "down8k", "noisy", "original", "remesh", "up60k")    # zs_stage.TOPOLOGIES
HELDOUT_OPS = REPO / "datasets" / "V3_OPS_CACHE" / "heldout_calib"        # calibration cache (fact_calib)
GT_SR_TRAIN = EV / "ablations" / "c3f" / "gt_sr.npz"
CHECK_OPS = REPO / "datasets" / "V3_OPS_CACHE" / "8e8f81d5f0204394"         # operators of the HIFI3D store
CHECK_TABLE = EV / "factorized" / "scale_tables" / "hifi3d_eval.npz"
_C: dict = {}          # placed region of the (view, model), inherited by the workers (fork)


def store(view: str, v: str, e: str) -> Path:
    """``embeddings.npz`` of the store of the arms (``fact_paired.embeddings``, copied; neutral view included)."""
    hits = sorted(FORM_DIR[view].glob(f"data_*/scale_v3{v}fulle{e}*/zs_zeroshot/embeddings.npz"))
    if not hits:
        raise SystemExit(f"{view}: store of {v} e{e} missing")
    return hits[0]


def store_key(emb: Path) -> dict:
    """``eval_key.txt`` and ``subjects.json`` next to the store."""
    d = emb.parents[1]
    key = dict(ln.split("=", 1) for ln in (d / "eval_key.txt").read_text().split() if "=" in ln)
    return {**key, **json.loads((d / "subjects.json").read_text())}


# ------------------------------------------------------------------------------------------ region

def check_region() -> None:
    import bp
    out = {}
    for view in CROP_VIEWS:
        for name in REGION_MODELS:
            with np.load(bp.out_dir(view, name) / "region.npz") as z:
                ref = np.asarray(z["vertices"])
            got = bp.region(view, bp.load_model(name))["vertices"]
            out[f"{view}|{name}"] = {"n_region_npz": int(len(ref)), "n_rerun": int(len(got)),
                                     "equal": bool(len(ref) == len(got) and (ref == got).all())}
            print(f"[bp-e3] region {view} {name}: {out[f'{view}|{name}']}", flush=True)
    E3.mkdir(parents=True, exist_ok=True)
    (E3 / "check_region.json").write_text(json.dumps(out, indent=1) + "\n")


def placed_region(view: str, name: str) -> dict:
    """Region of ``region.npz`` placed on the reference of the view (the rows of ``bp.region``): vertices (mm, canonical
    frame), triangles, border, area weights of the model mean."""
    import bp
    import blmm
    m = bp.load_model(name)
    with np.load(bp.out_dir(view, name) / "region.npz") as z:
        used = np.asarray(z["vertices"], dtype=np.int64)
    M = bp.place_canonical(name, m["mu"])
    refs = bp.references(view)
    if len(refs) != 1:
        raise SystemExit(f"{view}: {len(refs)} references, expected 1 (template mean)")
    _, V, _ = refs[0]
    T = np.eye(4)
    T[:3, 3] = V.mean(0) - M.mean(0)
    T = bp.rigid_icp(M, V, 1000.0, T)
    T = bp.rigid_icp(M, V, bp.REGION_DIST_MM, T)
    A = (M @ T[:3, :3].T + T[:3, 3])[used]
    F = bp.compact_faces(m["F"], used, len(m["mu"]))
    return {"A": A, "F": F, "bnd": bp.boundary_vertices(F, len(used)),
            "w": blmm.vertex_areas(m["mu"][used], F)}


def area(V: np.ndarray, F: np.ndarray) -> float:
    t = V[F]
    return float(0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum())


def _crop(task):
    """Crop of a mesh to the placed region: (statistics, reason of the failure)."""
    import bp
    import blmm
    import mesh_ops as mo
    from scipy.spatial import cKDTree
    path, out_path = task
    st = np.full(6, np.nan)                      # vertices before / after, area mm^2 before / after, coverage, fitness
    try:
        with np.load(path) as z:
            V0, F0 = np.asarray(z["V"]), np.asarray(z["F"], dtype=np.int64)
        X = blmm.to_mm(_C["view"], np.asarray(V0, dtype=np.float64))
        R = _C["reg"]
        T = bp.rigid_icp(R["A"], X, bp.REGION_DIST_MM, np.eye(4))
        A = R["A"] @ T[:3, :3].T + T[:3, 3]
        d, i = cKDTree(X).query(A)                   # coverage: voting rule of bp.region
        ok = (d < bp.REGION_DIST_MM) & ~bp.boundary_ring(F0, len(X))[i]
        st[[0, 2, 4]] = len(X), area(X, F0), R["w"][ok].sum() / R["w"].sum()
        st[5] = float(ok.mean())
        p, tri, _ = bp.Surface(A, R["F"]).closest(X)
        keep = (np.linalg.norm(p - X, axis=1) < bp.REGION_DIST_MM) & ~R["bnd"][R["F"][tri]].any(1)
        F = F0[keep[F0].all(1)]
        if len(F):
            F = mo.largest_component(F)
        used = np.unique(F)
        if len(used) < MIN_VERTICES:
            return st, f"{len(used)} vertices after the crop"
        remap = -np.ones(len(X), dtype=np.int64)
        remap[used] = np.arange(len(used))
        F = remap[F]
        st[[1, 3]] = len(used), area(X[used], F)
        if _C["flip"]:
            F = np.ascontiguousarray(F[:, ::-1])
        np.savez(out_path, V=V0[used], F=F.astype(F0.dtype))
        return st, ""
    except Exception as exc:  # noqa: BLE001  (the mesh stays NaN for this crop, counted)
        return st, f"{type(exc).__name__}: {exc}"


def summarize_crop(view: str, name: str, subj: list, topo: list, S: np.ndarray) -> dict:
    """Summary per topology and crop against original after the crop (sect. 1, diagnostics)."""
    topo = np.asarray(topo)
    out = {"by_topology": {}}
    for t in TOPOLOGIES:
        k = topo == t
        cov, frac = S[k, 4], S[k, 3] / S[k, 2]
        out["by_topology"][t] = {"n": int(k.sum()), "coverage_median": float(np.nanmedian(cov)),
                                 "coverage_p5": float(np.nanpercentile(cov, 5)),
                                 "area_kept_median": float(np.nanmedian(frac)),
                                 "vertices_after_median": float(np.nanmedian(S[k, 1]))}
    pos = {(s, t): r for r, (s, t) in enumerate(zip(subj, topo))}
    us = sorted(set(subj))
    for lab, col in (("after", 3), ("before", 2)):
        r = np.asarray([0.5 * np.log(S[pos[(s, "crop")], col] / S[pos[(s, "original")], col]) for s in us])
        out[f"log_sqrt_area_crop_over_original_{lab}"] = {
            "median": float(np.nanmedian(r)), "q25": float(np.nanpercentile(r, 25)), "q75": float(np.nanpercentile(r, 75))}
    return out


def run_crop(tmp: Path, views: list, models: list, workers: int) -> None:
    import bp  # noqa: F401  (puts blmm on sys.path)
    import blmm
    E3.mkdir(parents=True, exist_ok=True)
    (E3 / "crop").mkdir(exist_ok=True)
    stats_path = E3 / "crop_stats.json"
    summary = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    for view in views:
        sk = store_key(store(view, "factorized", "072"))
        vdir = Path(sk["view_dir"])
        if vdir.resolve() != blmm.VIEWS[view]["dir"].resolve():
            raise SystemExit(f"{view}: store on {vdir}, blmm on {blmm.VIEWS[view]['dir']}")
        if sorted(sk["subjects"]) != sorted(blmm.subjects(view)) or bool(sk["flip_faces"]) != (view in FLIP):
            raise SystemExit(f"{view}: subjects or face orientation different from the store")
        items = [(s, t) for s in sorted(sk["subjects"]) for t in TOPOLOGIES]
        for name in models:
            t0 = time.time()
            d = tmp / "crop" / f"{view}_{name}"
            (d / "in").mkdir(parents=True, exist_ok=True)
            (d / "domain").write_text(blmm.VIEWS[view]["domain"] + "\n")
            (d / "dist_npz").write_text(sk["dist_npz"] + "\n")
            _C.update(view=view, reg=placed_region(view, name), flip=view in FLIP)
            tasks = [(str(vdir / f"{s}_GTready_{t}.npz"), str(d / "in" / f"{s}_GTready_{t}.npz")) for s, t in items]
            with mp.get_context("fork").Pool(workers) as pool:
                res = pool.map(_crop, tasks, chunksize=2)
            S = np.stack([r[0] for r in res])
            failed = [f"{s}|{t}|{r[1]}" for (s, t), r in zip(items, res) if r[1]]
            np.savez(E3 / "crop" / f"{view}_{name}.npz", subjects=np.asarray([s for s, _ in items]),
                     topologies=np.asarray([t for _, t in items]), stats=S,
                     columns=np.asarray(["n_vertices_in", "n_vertices_out", "area_in_mm2", "area_out_mm2",
                                         "coverage_area", "coverage_vertices"]),
                     failed=np.asarray(failed, dtype="U300"), n_region_vertices=len(_C["reg"]["A"]))
            summary[f"{view}|{name}"] = {"n_meshes": len(items), "failed": failed, "seconds": time.time() - t0,
                                         "n_region_vertices": int(len(_C["reg"]["A"])),
                                         **summarize_crop(view, name, [s for s, _ in items], [t for _, t in items], S)}
            stats_path.write_text(json.dumps(summary, indent=1) + "\n")
            bt = summary[f"{view}|{name}"]["by_topology"]
            print(f"[bp-e3] crop {view} {name}: {len(items)} meshes in {time.time() - t0:.0f}s, failed {len(failed)}; "
                  "median coverage " + ", ".join(f"{t} {bt[t]['coverage_median']:.3f}" for t in TOPOLOGIES) +
                  "; area kept " + ", ".join(f"{t} {bt[t]['area_kept_median']:.2f}" for t in TOPOLOGIES), flush=True)


# ------------------------------------------------------------------------------------------ held-out

def stage_heldout(tmp: Path) -> None:
    """The held-out crops with ``fact_calib.stage`` (labels reduced to ``crop`` in memory), then the merged table."""
    sys.path.insert(0, str(REPO / "v3_work" / "trainer" / "tools"))
    import fact_calib as fc
    fc.LABELS = ("crop",)
    d = tmp / "heldout"
    fc.stage(d / "in", d / "crop_table.npz")
    parts = []
    for p in (HELDOUT_OPS / "scale_table.npz", d / "crop_table.npz"):
        with np.load(p) as z:
            parts.append({k: np.asarray(z[k]) for k in ("names", "domain", "area_mm2", "area_raw", "maxabs_raw", "check")})
    names = np.concatenate([p["names"] for p in parts]).astype(str)
    if len(set(names)) != len(names):
        raise SystemExit("merged table: repeated names")
    np.savez(d / "scale_table.npz", **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
    n_crop = len(parts[1]["names"])
    print(f"[bp-e3] held-out: {n_crop} crops staged, merged table {len(names)} meshes", flush=True)


# ------------------------------------------------------------------------------------------ GPU queues

def tasks(tmp: Path) -> None:
    """``ops|tables|dist_npz|checkpoint|output`` rows for the embedding queues."""
    rows = []
    for view in CROP_VIEWS:
        for name in REGION_MODELS:
            d = tmp / "crop" / f"{view}_{name}"
            todo = [pre for pre, v, e in ARMS if not (E3 / "embed" / view / name / pre / "embeddings.npz").exists()
                    and any(FORM_DIR[view].glob(f"data_*/scale_v3{v}fulle{e}*/zs_zeroshot/embeddings.npz"))]
            if not todo:
                continue                             # all already written (e.g. held-out-only step)
            if not (d / "ops").is_dir():
                raise SystemExit(f"{d}/ops missing")
            dist = (d / "dist_npz").read_text().strip()
            for pre, v, e in ARMS:
                try:
                    ck = str(np.load(store(view, v, e), allow_pickle=True)["checkpoint"])
                except SystemExit as exc:            # e.g. C3M e123 without store on the neutral view: declared
                    print(f"[bp-e3] {exc}: skipped", file=sys.stderr)
                    continue
                out = E3 / "embed" / view / name / pre / "embeddings.npz"
                if not out.exists():
                    rows.append((d / "ops", d / "scale_table.npz", dist, ck, out))
    ck = str(np.load(store("hifi3d", "factorized", "072"), allow_pickle=True)["checkpoint"])
    out = E3 / "embed_check" / "hifi3d_store_factorized_s1234" / "embeddings.npz"
    if not out.exists():
        rows.append((CHECK_OPS, CHECK_TABLE, store_key(store("hifi3d", "factorized", "072"))["dist_npz"], ck, out))
    for pre, v, e in ARMS:
        ck = str(np.load(store("hifi3d", v, e), allow_pickle=True)["checkpoint"])
        out = E3 / "embed_heldout" / pre / "embeddings.npz"
        if not out.exists():
            rows.append((tmp / "heldout" / "ops", tmp / "heldout" / "scale_table.npz", GT_SR_TRAIN, ck, out))
    for r in rows:
        print("|".join(str(x) for x in r))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("check-region", "crop", "stage-heldout", "tasks"))
    p.add_argument("--tmp", type=Path)
    p.add_argument("--views", default=",".join(CROP_VIEWS))
    p.add_argument("--models", default=",".join(REGION_MODELS))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.step == "check-region":
        check_region()
    elif a.step == "crop":
        sys.path.insert(0, str(THIS))
        run_crop(a.tmp, a.views.split(","), a.models.split(","), a.workers)
    elif a.step == "stage-heldout":
        stage_heldout(a.tmp)
    else:
        tasks(a.tmp)


if __name__ == "__main__":
    main()

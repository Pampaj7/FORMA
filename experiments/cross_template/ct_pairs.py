#!/usr/bin/env python3
"""Geometric baselines on the meshes of the cross-template benchmark (PLAN.md sect. 5): (n, n) matrices in mm.

    v3_work/unified_gt/run.sh experiments/cross_template/ct_pairs.py --source hifi3d --variant common --method icp --workers 64
    ... --method nicp_template | now [--subset 30]        [--chunk k/n: job array, then --merge]

Meshes = all those written by ct_transfer.py per source and variant (``<sid>__<template>``, sorted by name), in
mm in the GT-F frame. Benchmark functions imported unchanged:
  * ``icp``: rigid ICP + Chamfer in mm (``blmm.pair_metrics``, mode ``mm``, step ``fast``, column
    ``rigid_icp_chamfer``): working coordinates (V_mm - centre) / L_d with L_d of the SOURCE (``blmm.params``),
    4,096 vertices with the seeds of the pair, distance x L_d. BOTH directions (PLAN E1): e(a, b) = a brought onto b,
    mean p2p on a, seed crc32("a|b"); ``E`` (ordered) and ``D`` = (E + E^T) / 2;
  * ``nicp_template``: NICP on template in mm (``blmm.enroll`` on the template ``blmm.build_template(view, "mm")`` of the
    source, seed ``blmm.mesh_seed(sid, template)``), distance ``ir_template.template_distances`` x L_d;
  * ``now``: metrical NoW (``pr_metrics.now_pair``, metrical, radius 1.4, ICP on all points like the published
    matrix), mean of the two directions like ``pr_run merge``. Landmarks: the 7 NoW ones of the original of the view
    (``pr_landmarks prep``, mm), brought onto the nearest point of the surface of every mesh (like ``prep`` for the
    other topologies). ``--subset k``: only the pairs among the meshes of the first k identities plus all the pairs of the
    same identity (PLAN sect. 5, if the cost estimated by the pilot exceeds 150 core-hours per source).

Output: ``datasets/CROSS_TEMPLATE/pairs/<source>_<variant>_<method>.npz`` (``names``, ``hash``, ``D`` (n, n) NaN
where not computed, ICP and NoW also ordered ``E``) and .json with the times and the failures. Restartable: every finished row
stays in ``<...>_<key>.d/A<k>.npz``; the key is the sha1 of the list (name, sha1 of the bytes) of the meshes (PLAN E7).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
import zlib

import numpy as np

import ct_common as K

sys.path.insert(0, str(K.REPO / "experiments/competitors/protocols"))
import blmm  # noqa: E402

PAIR_DIR = K.DATA / "pairs"
NOW_R = 1.4                     # pr_run.NOW_R ([N] :71)
_S: dict = {}


def meshes(source: str, variant: str) -> list[str]:
    return sorted(p.stem for p in K.mesh_dir(source, variant).glob("*.npz"))


def pair_seed(a: str, b: str) -> int:
    return zlib.crc32(f"{a}|{b}".encode()) % 2_000_000_000


def n_key(names: list, hashes: list) -> str:
    """Key of the parts: the rows depend on the list of the meshes and on their content (PLAN E7)."""
    import hashlib
    return f"{len(names)}x" + hashlib.sha1("\n".join(f"{n} {h}" for n, h in zip(names, hashes)).encode()).hexdigest()[:12]


def unit(source: str) -> float:
    return float(blmm.params()["domains"][K.SOURCES[source][1]]["L"])


def work(V: np.ndarray, L: float) -> tuple[np.ndarray, np.ndarray]:
    """``blmm.work_coords`` mode mm on a mesh already in mm: ((V - centre) / L, centre / L)."""
    c = V.mean(0)
    return (V - c) / L, c / L


# -------------------------------------------------------------------------------------------------- rows

def _row_icp(a: int) -> dict:
    names, X, L = _S["names"], _S["X"], _S["L"]
    out = np.full(len(names), np.nan)
    err = []
    for b in range(len(names)):
        if b == a:
            continue
        r = blmm.pair_metrics(X[a], X[b], pair_seed(names[a], names[b]), "mm", "fast")
        out[b] = r["rigid_icp_chamfer"] * L
        if r.get("error"):
            err.append(f"{names[b]}: {r['error']}")
    return {"row": out, "errors": err}


def _row_now(a: int) -> dict:
    import pr_metrics as pm
    names, M, L7, crops, part = _S["names"], _S["M"], _S["L7"], _S["crops"], _S["partners"]
    surf = pm.Surf(*M[a])
    out = np.full(len(names), np.nan)
    err = []
    for b in part[a]:
        try:
            out[b] = pm.now_pair(surf, L7[a], crops[b], L7[b], metrical=True)["mean"]
        except Exception as exc:  # noqa: BLE001  (the pair stays NaN, like pr_run.one_pair)
            err.append(f"{names[b]}: {type(exc).__name__}: {exc}")
    return {"row": out, "errors": err}


def _row_nicp(a: int) -> dict:
    import ir_template as irt  # noqa: F401  (blmm.enroll)
    names = _S["names"]
    sid, tpl = names[a].split("__")
    R = blmm.enroll(_S["X"][a][0], blmm.mesh_seed(sid, tpl), _S["T"], "mm")
    return {"R": np.asarray(R, np.float32), "errors": []}


ROW = {"icp": _row_icp, "now": _row_now, "nicp_template": _row_nicp}


def _task(a: int) -> tuple:
    path = _S["part_dir"] / f"A{a}.npz"
    if path.exists():
        with np.load(path, allow_pickle=True) as z:
            return a, {k: z[k] for k in z.files}, 0.0
    t0 = time.time()
    r = ROW[_S["method"]](a)
    r["errors"] = np.asarray(r["errors"], dtype=object)
    blmm.atomic_savez(path, **r)
    return a, r, time.time() - t0


# -------------------------------------------------------------------------------------------- preparation

def prepare(source: str, variant: str, method: str, subset: int) -> None:
    names = meshes(source, variant)
    L = unit(source)
    paths = [K.mesh_dir(source, variant) / f"{n}.npz" for n in names]
    hashes = [K.mesh_hash(p) for p in paths]
    M = [K.load_mesh(p) for p in paths]
    _S.update(names=names, hashes=hashes, method=method, L=L, X=[work(V, L) for V, _ in M])
    if method == "nicp_template":
        T, chosen, _ = blmm.build_template(K.SOURCES[source][0], "mm")
        _S["T"] = T
        _S["template_subjects"] = chosen
    if method == "now":
        import pr_common as pc
        import pr_metrics as pm
        from ugt import Surface
        view = K.SOURCES[source][0]
        pr = pc.read_prep(view)
        orig = {str(s): pr["L68"][k][list(pc.LMK7)] for k, (s, t) in enumerate(zip(pr["subjects"], pr["topologies"]))
                if str(t) == "original"}
        L7 = []
        for n, (V, F) in zip(names, M):
            sid, tpl = n.split("__")
            # oracle (PLAN E9): the landmarks of the original projected onto the mesh (identical on the native whole patch)
            L7.append(Surface(V, F).closest(orig[sid])["point"])
        sids = np.asarray([n.split("__")[0] for n in names])
        keep = set(K.subjects(source)[:subset]) if subset else set(sids)
        inset = np.asarray([s in keep for s in sids])
        _S.update(M=M, L7=L7, crops=[pm.crop(V, l7, NOW_R) for (V, _), l7 in zip(M, L7)],
                  partners=[np.flatnonzero(((inset & inset[a]) | (sids == sids[a])) & (np.arange(len(names)) != a))
                            for a in range(len(names))])
    _S["tag"] = f"{source}_{variant}_{method}{f'_sub{subset}' if subset else ''}"
    _S["part_dir"] = PAIR_DIR / f"{_S['tag']}_{n_key(names, hashes)}.d"
    _S["part_dir"].mkdir(parents=True, exist_ok=True)


def run(source: str, variant: str, method: str, workers: int, subset: int, chunk: str) -> None:
    t0 = time.time()
    prepare(source, variant, method, subset)
    names = _S["names"]
    n = len(names)
    rows = list(range(n))
    if chunk:                                       # job array: rows with step n (the parts stay for the --merge)
        k, nn = (int(x) for x in chunk.split("/"))
        rows = rows[k::nn]
    print(f"[ct-pairs] {_S['tag']}: {n} meshes, {len(rows)} rows in this part, {workers} processes, preparation "
          f"{time.time() - t0:.0f}s", flush=True)
    secs = []
    with mp.get_context("fork").Pool(workers) as pool:
        for k, (a, r, s) in enumerate(pool.imap_unordered(_task, rows, chunksize=1)):
            secs.append(s)
            if (k + 1) % max(1, len(rows) // 20) == 0:
                print(f"[ct-pairs] {k + 1}/{len(rows)} rows, {time.time() - t0:.0f}s", flush=True)
    print(f"[ct-pairs] part finished: {np.sum(secs) / 3600:.2f} core-hours, {time.time() - t0:.0f}s wall-clock", flush=True)
    if not chunk:
        merge(source, variant, method, subset)


def merge(source: str, variant: str, method: str, subset: int) -> None:
    """Matrices from the parts (all the rows must be there)."""
    if not _S:
        prepare(source, variant, method, subset)
    names, n, L = _S["names"], len(_S["names"]), _S["L"]
    res, errs = {}, []
    for a in range(n):
        p = _S["part_dir"] / f"A{a}.npz"
        if not p.exists():
            raise SystemExit(f"{_S['tag']}: row {a} missing ({p})")
        with np.load(p, allow_pickle=True) as z:
            res[a] = {k: z[k] for k in z.files}
        errs += [f"{names[a]} -> {e}" for e in res[a]["errors"]]
    arrays = {"names": np.asarray(names), "hash": np.asarray(_S["hashes"])}
    if method == "nicp_template":
        import ir_template as irt
        R = np.stack([res[a]["R"] for a in range(n)]).astype(np.float64)
        D = irt.template_distances(R, R) * L
    else:
        E = np.stack([res[a]["row"] for a in range(n)])
        np.fill_diagonal(E, 0.0)
        D = 0.5 * (E + E.T)                         # mean of the two directions (ICP: E1; NoW: pr_run merge)
        arrays["E"] = E
    np.fill_diagonal(D, 0.0)
    arrays["D"] = D
    K.C.save_npz(PAIR_DIR / f"{_S['tag']}.npz", **arrays)
    iu = np.triu_indices(n, 1)
    info = {"tag": _S["tag"], "n_meshes": n, "unit_L_mm": L, "n_errors": len(errs), "errors_first": errs[:20],
            "n_pairs_finite": int(np.isfinite(D[iu]).sum()), "n_pairs": int(len(iu[0])), "part_dir": str(_S["part_dir"])}
    if method == "nicp_template":
        info["template_subjects"] = _S["template_subjects"]
    if "E" in arrays:
        ok = np.isfinite(E[iu]) & np.isfinite(E.T[iu])
        info["asymmetry_median_abs_mm"] = float(np.median(np.abs(E[iu] - E.T[iu])[ok])) if ok.any() else None
    K.save_json(PAIR_DIR / f"{_S['tag']}.json", info)
    print(f"[ct-pairs] {json.dumps({k: v for k, v in info.items() if k != 'errors_first'})}", flush=True)


def main() -> None:
    K.threads1()
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--source", default="hifi3d")
    p.add_argument("--method", required=True, choices=sorted(ROW))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--subset", type=int, default=0)
    p.add_argument("--variant", default="common", choices=K.VARIANTS)
    p.add_argument("--chunk", default="", help="k/n: rows with step n (job array)")
    p.add_argument("--merge", action="store_true", help="only the merging of the parts")
    a = p.parse_args()
    for s in a.source.split(","):
        _S.clear()
        merge(s, a.variant, a.method, a.subset) if a.merge else run(s, a.variant, a.method, a.workers, a.subset, a.chunk)


if __name__ == "__main__":
    main()

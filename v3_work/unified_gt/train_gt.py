#!/usr/bin/env python3
"""E11, data: the unified GT of the 65,600 identities of the scaling run, in the format of the v2 trainer's GT.

    v3_work/unified_gt/run.sh v3_work/unified_gt/train_gt.py          (train_gt.sbatch; after unified.py)

The trainer (``v2_work/fastio/train_steps.py --dist_npz ... --gt-keep-scale``, run
``scale_bfm_ict_gnm_s1234_nocanon_noaug_20261007_1411``) reads ``datasets/SCALE_ALL/gt_joint_bfm_ict_gnm.npz``:
``D_orig`` float32 (65,600 x 65,600) and ``names`` (<U8, ``id0000`` ...), plus the json next to it with
``global_max`` (the ``check_gt_scale`` guard). Here the SAME format, with the SAME ``names`` in the
SAME order, copied from the file of the run: to use it it is enough to change ``--dist_npz``.

Shapes: the neutral ``original`` of each identity from the same sources as the run (``spec.json``):
  - BFM id0000-0499: ``datasets/REMESH/npz_data_topo_500_withops_areanorm`` (``verts``);
  - ICT-5000 id10000-14999: ``datasets/ICT/train_ready/npz_withops`` (``verts``);
  - new ICT id20000-69999 and GNM id100000-110099: the tars of ``datasets/SCALE_ALL/shards``, read by
    offset with ``index.npz`` (``V``). The GNM original is the hockey_mask patch: its head vertices
    go back to the indices of the whole head, on which the map lies (``gnm_embedding``).
The views of the run are normalized per mesh (area, maxabs): they are similarities of the shape, and the
similarity Procrustes towards mu removes them. Check: s_i from these sources against s_i of
``shapes.py`` (model weights or raw originals), on all the identities.

Values: g_ij = ||s_i - s_j|| / sqrt(A) in mm, then divided by the maximum (``D_orig`` max 1, the convention
of the repo's GT files; ``mm_per_unit`` in the json brings back to mm). Cross-domain pairs FILLED (the unified
GT is defined across domains; the v2 trainer with single-domain blocks does not read them, and the NaN guard
of train_v2 does not trigger). Diagonal 0, exactly symmetric (block (j, i) = transpose of (i, j)).

Outputs: ``datasets/UNIFIED_GT/train/gt_unified_bfm_ict_gnm.npz`` + ``.json``,
``datasets/UNIFIED_GT/train/s_train.npz`` (s_i float32 in the order of ``names``).
"""

from __future__ import annotations

import io
import json
import multiprocessing as mp
import os
import time

import numpy as np

import ugt as C
from shapes import SHAPES_DIR, Space

RUN_GT = C.REPO_ROOT / "datasets" / "SCALE_ALL" / "gt_joint_bfm_ict_gnm.npz"
TAR_INDEX = C.REPO_ROOT / "datasets" / "SCALE_ALL" / "shards" / "index.npz"
BFM_VIEW = C.REPO_ROOT / "datasets" / "REMESH" / "npz_data_topo_500_withops_areanorm"
ICT_VIEW = C.REPO_ROOT / "datasets" / "ICT" / "train_ready" / "npz_withops"
OUT_DIR = C.DATA_ROOT / "train"
OUT = OUT_DIR / "gt_unified_bfm_ict_gnm.npz"
BLOCK = 8192

_SP = None
_GNM_EMBED = None   # (positions in the patch, head indices) of the native GNM vertices of the patch


def domain_of(sid: str) -> str:
    g = int(sid[2:])
    if g < 1000:
        return "bfm"
    if g < 100000:
        return "ict"
    return "gnm"


def gnm_embedding(sp: Space) -> tuple[np.ndarray, np.ndarray, int]:
    """The GNM ``original`` is the hockey_mask patch (head vertices + quad centres, compacted,
    gnm_model.face_patch): the head vertices go back to their index, the centres are discarded. All the
    vertices of the map must lie in the patch (verified here)."""
    import gnm_model
    import domains as dm
    m = gnm_model.load_gnm(dm.GNM_NPZ)
    nv = len(dm.gnm()["V"])
    fv = m["face_vertices"]
    keep = np.flatnonzero(fv < nv)
    if not np.isin(sp.z["vidx_gnm"], fv[keep]).all():
        raise SystemExit("vertices of the GNM map outside the hockey_mask patch")
    return keep, fv[keep], nv


def _init():
    global _SP, _GNM_EMBED
    _SP = Space()
    _GNM_EMBED = gnm_embedding(_SP)


def _map_view(task):
    """Worker: shapes from the npz files of the views (BFM, ICT-5000) -> mapped points (n, 3)."""
    dom, paths = task
    out = []
    for p in paths:
        with np.load(p) as z:
            V = np.asarray(z["verts"], np.float64)
        out.append(_SP.map(dom, V))
    return np.stack(out)


def _map_tar(task):
    """Worker: members ``<sid>_GTready_original.npz`` of a tar, read by offset."""
    tar, items = task
    out = []
    with open(tar, "rb") as fh:
        for sid, off, size in items:
            fh.seek(off)
            with np.load(io.BytesIO(fh.read(size))) as z:
                V = np.asarray(z["V"], np.float64)
            if domain_of(sid) == "gnm":
                pos, head, nv = _GNM_EMBED
                Vh = np.zeros((nv, 3))
                Vh[head] = V[pos]
                V = Vh
            out.append(_SP.map(domain_of(sid), V))
    return np.stack(out)


def load_points(names: list[str], workers: int) -> np.ndarray:
    pos = {s: i for i, s in enumerate(names)}
    P = None
    tasks, where = [], []
    for dom, view in (("bfm", BFM_VIEW), ("ict", ICT_VIEW)):
        sids = [s for s in names if domain_of(s) == dom and (dom == "bfm" or int(s[2:]) < 15000)]
        for k in range(0, len(sids), 250):
            chunk = sids[k:k + 250]
            tasks.append(("view", (dom, [view / f"{s}_GTready_original.npz" for s in chunk])))
            where.append(chunk)
    with np.load(TAR_INDEX) as z:
        tars, tar_id, mnames, off, size = z["tars"], z["tar_id"], z["names"], z["offset"], z["size"]
    want = {s for s in names if int(s[2:]) >= 20000}
    by_tar: dict[int, list] = {}
    for t, n, o, sz in zip(tar_id, mnames, off, size):
        n = str(n)
        if n.endswith("_GTready_original.npz"):
            sid = n.split("_GTready_")[0]
            if sid in want:
                by_tar.setdefault(int(t), []).append((sid, int(o), int(sz)))
    for t, items in sorted(by_tar.items()):
        tasks.append(("tar", (str(TAR_INDEX.parent / str(tars[t])), items)))
        where.append([s for s, _, _ in items])
    found = sum(len(w) for w in where)
    if found != len(names):
        raise SystemExit(f"shapes found {found} out of {len(names)} names")
    with mp.get_context("fork").Pool(workers, initializer=_init) as pool:
        res = pool.map(_run, tasks, chunksize=1)
    for chunk, Pc in zip(where, res):
        if P is None:
            P = np.empty((len(names), Pc.shape[1], 3))
        P[[pos[s] for s in chunk]] = Pc
    return P


def _run(task):
    kind, payload = task
    return _map_view(payload) if kind == "view" else _map_tar(payload)


def distances(S: np.ndarray, A: float) -> np.ndarray:
    """g (mm) by blocks, float64 on the centred vectors; exactly symmetric, diagonal 0."""
    X = S.astype(np.float64)
    X -= X.mean(0)
    sq = (X ** 2).sum(1)
    n = len(X)
    D = np.empty((n, n), dtype=np.float32)
    for i in range(0, n, BLOCK):
        for j in range(i, n, BLOCK):
            G = sq[i:i + BLOCK, None] + sq[None, j:j + BLOCK] - 2.0 * X[i:i + BLOCK] @ X[j:j + BLOCK].T
            B = np.sqrt(np.clip(G, 0.0, None) / A).astype(np.float32)
            D[i:i + BLOCK, j:j + BLOCK] = B
            if j != i:
                D[j:j + BLOCK, i:i + BLOCK] = B.T
    i = np.arange(n)
    D[i, i] = 0.0
    # diagonal blocks: exact symmetry also within the block
    for k in range(0, n, BLOCK):
        Bk = D[k:k + BLOCK, k:k + BLOCK]
        D[k:k + BLOCK, k:k + BLOCK] = 0.5 * (Bk + Bk.T)
    return D


def compare_with_shapes(names: list[str], S: np.ndarray, sp: Space) -> dict:
    """s_i from the sources of the run against s_i of shapes.py (weights / raw originals), in mm of g."""
    pos = {s: i for i, s in enumerate(names)}
    out = {}
    for dom in ("bfm", "ict", "gnm"):
        with np.load(SHAPES_DIR / f"{dom}.npz") as z:
            ids, Sref = [str(x) for x in z["ids"]], z["s"]
        both = [k for k, s in enumerate(ids) if s in pos]
        d = np.sqrt(((S[[pos[ids[k]] for k in both]].astype(np.float64)
                      - Sref[both].astype(np.float64)) ** 2).sum(1) / sp.A)
        out[dom] = {"n": len(both), "max_mm": float(d.max()), "median_mm": float(np.median(d))}
    return out


def main() -> None:
    t0 = time.time()
    workers = min(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")), 32)
    with np.load(RUN_GT) as z:
        names_arr = z["names"]
    names = [str(s) for s in names_arr]
    if len(set(names)) != len(names):
        raise SystemExit("duplicate names in the GT of the run")
    sp = Space()
    P = load_points(names, workers)
    print(f"[train-gt] {len(names)} shapes mapped in {time.time() - t0:.0f}s", flush=True)
    S = np.empty((len(names), P.shape[1] * 3), dtype=np.float32)
    for k in range(0, len(names), 4000):
        a, _, _ = sp.align(P[k:k + 4000])
        S[k:k + 4000] = sp.svec(a)
    del P
    cmp = compare_with_shapes(names, S, sp)
    print(f"[train-gt] comparison with shapes.py: {cmp}", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    C.save_npz(OUT_DIR / "s_train.npz", s=S, names=names_arr)
    D = distances(S, sp.A)
    gmax = float(D.max())
    D /= gmax
    print(f"[train-gt] distances in {time.time() - t0:.0f}s; maximum {gmax:.3f} mm", flush=True)
    tmp = OUT_DIR / ".gt.tmp.npz"
    np.savez(tmp, D_orig=D, names=names_arr)
    os.replace(tmp, OUT)
    doms = np.array([domain_of(s) for s in names])
    blocks = {}
    rng = np.random.default_rng(1234)
    for a in ("bfm", "ict", "gnm"):
        for b in ("bfm", "ict", "gnm"):
            if a > b:
                continue
            ia, ib = np.flatnonzero(doms == a), np.flatnonzero(doms == b)
            sa, sb = rng.choice(ia, min(2000, len(ia)), replace=False), rng.choice(ib, min(2000, len(ib)), replace=False)
            v = D[np.ix_(sa, sb)].astype(np.float64) * gmax
            v = v[v > 0]
            blocks[f"{a}|{b}"] = {"median_mm": float(np.median(v)), "max_mm_sample": float(v.max())}
    man = {
        "scale": "unified", "global_max": float(D.max()), "mm_per_unit": gmax, "n_total": len(names),
        "n_by_domain": {d: int((doms == d).sum()) for d in ("bfm", "ict", "gnm")},
        "names_source": str(RUN_GT), "names_identical_to_run_gt": True,
        "cross_domain": "filled (unified GT, same scale for all the domains); no NaN",
        "definition": "g_ij = ||s_i - s_j|| / sqrt(A) (area-weighted RMS in mm on the unified region, after "
                      "similarity Procrustes towards mu), divided by the maximum: D_orig * mm_per_unit = mm",
        "space": str(C.DATA_ROOT / "unified_space.npz"),
        "sources": {"bfm": str(BFM_VIEW), "ict5000": str(ICT_VIEW), "ict_new_gnm": str(TAR_INDEX)},
        "check_vs_shapes_py": cmp, "blocks_sample": blocks,
        "note": "same format and same names as datasets/SCALE_ALL/gt_joint_bfm_ict_gnm.npz: it is used by changing "
                "only --dist_npz (with or without --gt-keep-scale: the maximum is 1)",
        "seconds": time.time() - t0,
    }
    C.save_json(OUT.with_suffix(".json"), man)
    print(json.dumps(man, indent=1), flush=True)


if __name__ == "__main__":
    main()

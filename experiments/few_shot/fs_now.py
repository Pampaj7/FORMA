#!/usr/bin/env python3
"""NoW with the detector (metrical and original) on ALL the pairs without crop of the 4 views of the matrix: the competitor
"NoW metrical with the detector" of the adaptable protocol (RULES.md, sect. 5). No GT read.

    v3_work/unified_gt/run.sh experiments/few_shot/fs_now.py render --view faceverse --workers 32
    experiments/recon/run_recon.sh mica experiments/competitors/protocols/pr_noise_detect.py --view faceverse
    v3_work/unified_gt/run.sh experiments/few_shot/fs_now.py prep --view faceverse --workers 32
    v3_work/unified_gt/run.sh experiments/few_shot/fs_now.py run --view faceverse --workers 64 [--shard 0 --nshards 2]
    v3_work/unified_gt/run.sh experiments/few_shot/fs_now.py merge --view faceverse
    (fs.sbatch, steps now-prep, now-run, now-merge)

The chain is that of the ``det`` condition of ``pr_noise.py`` (the ``lmk_det`` of the matrix), imported and not
modified: frontal render (``pr_noise.render``), 68 insightface ``1k3d68`` landmarks (``pr_noise_detect.py``),
back-projection with the camera ray and NoW crops (``pr_noise.prep --cond det``, ``pr_noise.load_cond``),
``pr_run.one_pair`` with ``--now-opt`` 0. HIFI3D and FaceScape already have render, landmarks and prep (job <job>): they
are reused. FaceVerse (with expressions and neutral): render, detector and prep here; the summary of the prep goes in
``EVID/now_det/prep/`` (``pr_noise.NEVID`` redirected: the evidence of ``noise_landmark`` is not touched).

Pairs: all i < j of different subjects and different topologies, no crop (the 99,000 ``nocrop`` rows per view),
the two directions (A = i, B = j and A = j, B = i), distance = mean of the two directions (``pr_common``). ``run`` saves per mesh A
(``NOW_WORK/parts/<view>/A<k>.npz``) and a restart skips the saved A. ``merge`` writes
``NOW_WORK/<view>.npz`` (``subjects``, ``topologies``, ``paths``, ``D_now_metrical``, ``D_now_original``: symmetric,
NaN outside the pairs) and ``EVID/now_det/<view>.json`` (errors, missing directions, seconds, check). Check (HIFI3D,
FaceScape): on the pairs without crop of the 8% subsample already computed (``competitors_new/<method>/lmk_det``)
maximum deviation <= ``NOW_TOL_MM``; if not (amendment 1 of RULES.md) ``recheck`` recomputes the pairs out of tolerance
on the node of the reference (<host>) and on that of the run: the chain reproduces if there the deviation is 0.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time

import numpy as np

import fs_common as fc
import pr_common as pc  # noqa: E402
import pr_metrics as pm  # noqa: E402
import pr_noise as pn  # noqa: E402
import pr_run as prr  # noqa: E402

METHODS = ("now_original", "now_metrical")
REUSED = ("hifi3d", "facescape")                 # render, landmarks and det prep already computed (pr_noise, job <job>)
_ST: dict = {}


def nocrop_pairs(items: list) -> tuple[np.ndarray, np.ndarray]:
    """Pairs i < j of different subjects and different topologies, no crop."""
    s = np.asarray([x for x, _, _ in items])
    t = np.asarray([y for _, y, _ in items])
    i, j = np.triu_indices(len(items), 1)
    keep = (s[i] != s[j]) & (t[i] != t[j]) & (t[i] != "crop") & (t[j] != "crop")
    return i[keep], j[keep]


def parts_dir(view: str):
    return fc.NOW_WORK / "parts" / view


# ------------------------------------------------------------------------------------------ prep

def render(view: str, workers: int) -> None:
    if view in REUSED:
        raise SystemExit(f"{view}: renders already present (pr_noise), not redone")
    if (pn.NWORK / "det" / view / "cams.npz").exists():
        raise SystemExit(f"{view}: {pn.NWORK / 'det' / view / 'cams.npz'} already exists")
    pn.render(view, workers)


def prep(view: str, workers: int) -> None:
    if view in REUSED:
        raise SystemExit(f"{view}: det prep already present (pr_noise), not redone")
    pn.NEVID = fc.EVID / "now_det"                    # summary outside the evidence of noise_landmark
    pn.prep(view, "det", workers)


# ------------------------------------------------------------------------------------------ run

def _task(a: int) -> int:
    ck = _ST["ckdir"] / f"A{a}.npz"
    if ck.exists():
        return a
    t0 = time.perf_counter()
    D, bs = _ST["D"], _ST["partners"][a]
    V, F = D["mesh"][a]
    surf = pm.Surf(V, F)
    rows = [prr.one_pair(surf, a, int(b), METHODS, D) for b in bs]
    fc.atomic_savez(ck, task_s=time.perf_counter() - t0, job=fc.stamp()["job"],
                    **prr.pack([{"a": a, "b": bs, "rows": rows}]))
    return a


def _chunk_task(t: tuple) -> tuple:
    """Block c of n of the pairs of a mesh A (``--split``): the noisy FaceVerse meshes with the detector fallback
    cost hours each, in a single worker they do not finish within the job limit."""
    a, c, n = t
    ck = _ST["ckdir"] / f"A{a}.c{c}of{n}.npz"
    if ck.exists():
        return t
    t0 = time.perf_counter()
    D, bs = _ST["D"], _ST["partners"][a][c::n]
    V, F = D["mesh"][a]
    surf = pm.Surf(V, F)
    rows = [prr.one_pair(surf, a, int(b), METHODS, D) for b in bs]
    fc.atomic_savez(ck, task_s=time.perf_counter() - t0, job=fc.stamp()["job"],
                    **prr.pack([{"a": a, "b": bs, "rows": rows}]))
    return t


def join_chunks(ck, a: int, n: int) -> bool:
    """``A<a>.npz`` from its n blocks (same keys as ``_task``), then the blocks are deleted."""
    parts = [ck / f"A{a}.c{c}of{n}.npz" for c in range(n)]
    if not all(p.exists() for p in parts):
        return False
    Z = [dict(np.load(p)) for p in parts]
    out = {k: np.concatenate([z[k] for z in Z]) for k in Z[0] if k not in ("task_s", "job")}
    fc.atomic_savez(ck / f"A{a}.npz", task_s=sum(float(z["task_s"]) for z in Z),
                    job=",".join(sorted({str(z["job"]) for z in Z})), **out)
    for p in parts:
        p.unlink()
    return True


def run(view: str, workers: int, shard: int, nshards: int, reverse: bool, split: int = 1) -> None:
    t0 = time.time()
    D = pn.load_cond(view, "det")
    i, j = nocrop_pairs(D["items"])
    P = pn.partners_of(i, j, len(D["items"]))
    ck = parts_dir(view)
    ck.mkdir(parents=True, exist_ok=True)
    _ST.update(D=D, partners=P, ckdir=ck)
    todo = [a for a in range(len(P)) if len(P[a]) and a % nshards == shard and not (ck / f"A{a}.npz").exists()]
    if reverse:
        todo = todo[::-1]
    print(f"[fs-now] run {view} part {shard}/{nshards}: {len(i)} pairs, {len(todo)} A meshes to do, "
          f"{time.time() - t0:.0f}s of loading", flush=True)
    tl = time.time()
    if split > 1:                                     # one mesh A in ``split`` blocks of pairs, then reassembled
        tasks = [(a, c, split) for a in todo for c in range(split)]
        with mp.get_context("fork").Pool(workers) as pool:
            for k, _ in enumerate(pool.imap_unordered(_chunk_task, tasks, chunksize=1)):
                if (k + 1) % max(1, len(tasks) // 20) == 0:
                    print(f"[fs-now] run {view}: {k + 1}/{len(tasks)} blocks, {time.time() - tl:.0f}s", flush=True)
        done = sum(join_chunks(ck, a, split) for a in todo)
        print(f"[fs-now] run {view}: {done}/{len(todo)} A meshes reassembled, {time.time() - t0:.0f}s", flush=True)
        return
    with mp.get_context("fork").Pool(workers) as pool:
        for k, _ in enumerate(pool.imap_unordered(_task, todo, chunksize=1)):
            if (k + 1) % max(1, len(todo) // 20) == 0:
                print(f"[fs-now] run {view}: {k + 1}/{len(todo)} A meshes, {time.time() - tl:.0f}s", flush=True)
    print(f"[fs-now] run {view} part {shard}/{nshards}: done in {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------ merge

def merge(view: str) -> None:
    v = pc.view(view)
    items, n = v["items"], len(v["items"])
    i, j = nocrop_pairs(items)
    P = pn.partners_of(i, j, n)
    ck = parts_dir(view)
    need = [a for a in range(n) if len(P[a])]
    miss = [a for a in need if not (ck / f"A{a}.npz").exists()]
    if miss:
        raise SystemExit(f"{view}: {len(miss)} A meshes missing (e.g. {miss[:5]})")
    E = {m: np.full((n, n), np.nan) for m in METHODS}
    errs = {m: [] for m in METHODS}
    secs = {m: [] for m in METHODS}
    core_s, jobs = 0.0, set()
    for a in need:
        with np.load(ck / f"A{a}.npz") as z:
            if not np.array_equal(np.sort(z["b"]), P[a]):
                raise SystemExit(f"{view} A{a}: partners different from the pairs without crop")
            for m in METHODS:
                E[m][z["a"], z["b"]] = z[f"val:{m}"]
                secs[m].append(z[f"val:{m}|seconds"])
                e = z[f"err:{m}"]
                errs[m] += [str(x) for x in e[e != ""]]
            core_s += float(z["task_s"])
            jobs.add(str(z["job"]))
    out, info = {}, {"view": view, "pairs_unordered": int(len(i)), "methods": {}}
    for m in METHODS:
        Dm = np.full((n, n), np.nan)
        Dm[i, j] = Dm[j, i] = (E[m][i, j] + E[m][j, i]) / 2
        np.fill_diagonal(Dm, 0.0)
        out[f"D_{m}"] = Dm
        s = np.concatenate(secs[m])
        info["methods"][m] = {"ordered_missing": int(np.isnan(E[m][i, j]).sum() + np.isnan(E[m][j, i]).sum()),
                              "pairs_nan": int(np.isnan(Dm[i, j]).sum()), "errors": len(errs[m]),
                              "error_examples": sorted(set(errs[m]))[:10],
                              "seconds_per_ordered_pair": {"mean": float(s.mean()), "median": float(np.median(s))}}
        if view in REUSED:                            # reproduction: the 8% subsample of pr_noise
            with np.load(pc.PLUGIN_ROOT / m / "lmk_det" / f"{view}.npz") as z:
                if [(str(a), str(b)) for a, b in zip(z["subjects"], z["topologies"])] != \
                        [(x, t) for x, t, _ in items]:
                    raise SystemExit(f"{view} {m}: lmk_det with meshes different from the view")
                R = np.asarray(z["D_mm"], np.float64)
            ok = np.isfinite(R[i, j]) & np.isfinite(Dm[i, j])
            d = np.abs(R[i, j][ok] - Dm[i, j][ok])
            info["methods"][m]["check_vs_lmk_det"] = {
                "pairs": int(ok.sum()), "max_abs_mm": float(d.max()), "median_abs_mm": float(np.median(d)),
                "tol_mm": fc.NOW_TOL_MM, "pass": bool(d.max() <= fc.NOW_TOL_MM),
                "lmk_det_finite_not_here": int((np.isfinite(R[i, j]) & ~np.isfinite(Dm[i, j])).sum())}
    info.update(core_hours=core_s / 3600, jobs=sorted(jobs), **fc.stamp())
    fc.atomic_savez(fc.NOW_WORK / f"{view}.npz", subjects=np.asarray([x for x, _, _ in items]),
                    topologies=np.asarray([t for _, t, _ in items]),
                    paths=np.asarray([pc.blmm.rel(p) for _, _, p in items]), **out)
    fc.atomic_json(fc.EVID / "now_det" / f"{view}.json", info)
    print(f"[fs-now] merge {view}: {len(i)} coppie, {core_s / 3600:.1f} ore-core, "
          f"{ {m: (x['pairs_nan'], x.get('check_vs_lmk_det', {}).get('max_abs_mm')) for m, x in info['methods'].items()} }",
          flush=True)
    bad = [m for m, x in info["methods"].items() if not x.get("check_vs_lmk_det", {"pass": True})["pass"]]
    if bad:                                           # amendment 1 of RULES.md: ``recheck`` on the node of the reference decides
        print(f"[fs-now] {view}: deviation from the reference above {fc.NOW_TOL_MM} mm for {bad}: recheck needed", flush=True)


# ------------------------------------------------------------------------------------------ recheck

def _recheck_task(ab: tuple) -> dict:
    a, b = ab
    D = _ST["D"]
    out = {}
    for x, y in ((a, b), (b, a)):
        V, F = D["mesh"][x]
        r = prr.one_pair(pm.Surf(V, F), x, y, METHODS, D)
        for m in METHODS:
            out.setdefault(m, []).append(r[m])
    return {"a": a, "b": b, **{m: float(np.mean(v)) for m, v in out.items()}}


def recheck(view: str, workers: int) -> None:
    """The pairs outside ``NOW_TOL_MM`` in the check of ``merge``, recomputed (both directions) on THIS node: if on the type
    of node of the reference (``lmk_det``, job <job>: <host>) they reproduce the reference, the deviation comes from the CPU
    (iterative optimizer), not from the chain. ``EVID/now_det/<view>_recheck_<node>.json``."""
    t0 = time.time()
    with np.load(fc.NOW_WORK / f"{view}.npz") as z:
        items = [(str(s), str(t), None) for s, t in zip(z["subjects"], z["topologies"])]
        Dm = {m: np.asarray(z[f"D_{m}"], np.float64) for m in METHODS}
    i, j = nocrop_pairs(items)
    R = {}
    bad = set()
    for m in METHODS:
        with np.load(pc.PLUGIN_ROOT / m / "lmk_det" / f"{view}.npz") as z:
            R[m] = np.asarray(z["D_mm"], np.float64)
        ok = np.isfinite(R[m][i, j]) & (np.abs(R[m][i, j] - Dm[m][i, j]) > fc.NOW_TOL_MM)
        bad |= {(int(a), int(b)) for a, b in zip(i[ok], j[ok])}
    bad = sorted(bad)
    _ST.update(D=pn.load_cond(view, "det"))
    with mp.get_context("fork").Pool(workers) as pool:
        res = pool.map(_recheck_task, bad, chunksize=1)
    info = {"view": view, "pairs": len(bad), "tol_mm": fc.NOW_TOL_MM, "methods": {}}
    for m in METHODS:
        x = np.asarray([r[m] for r in res])
        ref = np.asarray([R[m][r["a"], r["b"]] for r in res])
        run = np.asarray([Dm[m][r["a"], r["b"]] for r in res])
        info["methods"][m] = {"max_abs_vs_reference_mm": float(np.nanmax(np.abs(x - ref))),
                              "n_vs_reference_gt_tol": int((np.abs(x - ref) > fc.NOW_TOL_MM).sum()),
                              "max_abs_vs_full_run_mm": float(np.nanmax(np.abs(x - run))),
                              "n_vs_full_run_gt_tol": int((np.abs(x - run) > fc.NOW_TOL_MM).sum())}
    info.update(seconds=time.time() - t0, **fc.stamp())
    host = info["host"].split(".")[0]
    fc.atomic_json(fc.EVID / "now_det" / f"{view}_recheck_{host}.json", info)
    print(f"[fs-now] recheck {view} on {host}: {len(bad)} pairs, {info['methods']}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("render", "prep", "run", "merge", "recheck"))
    p.add_argument("--view", required=True, choices=fc.DOMAINS)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--reverse", action="store_true", help="run: from the last A meshes (backup job)")
    p.add_argument("--split", type=int, default=1, help="run: pairs of each mesh A in this many parallel blocks")
    a = p.parse_args()
    if a.step == "render":
        render(a.view, a.workers)
    elif a.step == "prep":
        prep(a.view, a.workers)
    elif a.step == "run":
        run(a.view, a.workers, a.shard, a.nshards, a.reverse, a.split)
    elif a.step == "recheck":
        recheck(a.view, a.workers)
    else:
        merge(a.view)


if __name__ == "__main__":
    main()

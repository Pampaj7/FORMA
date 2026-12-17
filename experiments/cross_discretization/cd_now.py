#!/usr/bin/env python3
"""Original NoW, metrical NoW and Stirling/ESRC on the pairs that ``competitors_new`` does not have: different subjects with the
SAME topology (without crop) and same subject with DIFFERENT topologies (without crop). No GT.

    v3_work/unified_gt/run.sh experiments/cross_discretization/cd_now.py --workers 32        (cd.sbatch, step now)

Same chain as ``experiments/competitors/protocols/pr_run.py`` (imported, unchanged: ``load``, ``one_pair``, ``pm.Surf``),
same configuration as the parts of the plug-ins (``--now-opt 0``: NoW ICP on all points). For every mesh A without crop,
the meshes B = same topology and different subject (99) + same subject and another topology without crop (4): ORDERED
pairs; every finished A is saved in ``experiments/runs/cross_discretization/now/parts/<view>/A<k>.npz`` (a restart skips
the saved A meshes). At the end ``now/<view>.npz``: ``subjects``, ``topologies`` (order of ``pr_common.view``), ``E_<method>``
(n, n) ordered, NaN where not computed; the distance of the pair is the mean of the two directions (like ``pr_run.merge``),
done by ``cd_eval.py``. Outside git and outside the plug-in folders (``fm_eval`` does not see them).
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
EXPERIMENTS = THIS.parent
sys.path.insert(0, str(EXPERIMENTS / "competitors" / "protocols"))

import pr_run as pr  # noqa: E402  (read-only)

pc, pm, blmm = pr.pc, pr.pm, pr.blmm
OUT = EXPERIMENTS / "runs" / "cross_discretization" / "now"
METHODS = ("now_original", "now_metrical", "stirling")
VIEWS = ("hifi3d", "facescape", "faceverse", "faceverse_neutral")


def partners(items: list, a: int) -> np.ndarray:
    """Same topology and different subject, or same subject and different topology; never the crop."""
    s = np.asarray([x for x, _, _ in items])
    t = np.asarray([y for _, y, _ in items])
    keep = ((t == t[a]) ^ (s == s[a])) & (t != "crop")
    return np.flatnonzero(keep)


def _task(a: int) -> None:
    D, ckdir = pr._ST["D"], pr._ST["ckdir"]
    if (ckdir / f"A{a}.npz").exists():
        return
    t0 = time.perf_counter()
    V, F = D["mesh"][a]
    surf = pm.Surf(V, F)
    bs = partners(D["items"], a)
    rows = [pr.one_pair(surf, a, int(b), METHODS, D) for b in bs]
    blmm.atomic_savez(ckdir / f"A{a}.npz", task_s=time.perf_counter() - t0, **pr.pack([{"a": a, "b": bs, "rows": rows}]))


def run(view: str, workers: int) -> None:
    t0 = time.time()
    D = pr.load(view, None, 0)
    items = D["items"]
    ckdir = OUT / "parts" / view
    ckdir.mkdir(parents=True, exist_ok=True)
    pr._ST.update(D=D, ckdir=ckdir)
    mine = [a for a, (_, t, _) in enumerate(items) if t != "crop"]
    todo = [a for a in mine if not (ckdir / f"A{a}.npz").exists()]
    print(f"[cd-now] {view}: {len(mine) - len(todo)} A meshes already saved, {len(todo)} to do", flush=True)
    with mp.get_context("fork").Pool(workers) as pool:
        for k, _ in enumerate(pool.imap_unordered(_task, todo, chunksize=1)):
            if (k + 1) % 50 == 0:
                print(f"[cd-now] {view}: {k + 1}/{len(todo)}, {time.time() - t0:.0f}s", flush=True)
    n = len(items)
    E = {m: np.full((n, n), np.nan) for m in METHODS}
    nerr, core_s = dict.fromkeys(METHODS, 0), 0.0
    for a in mine:
        with np.load(ckdir / f"A{a}.npz") as z:
            core_s += float(z["task_s"])
            for m in METHODS:
                E[m][z["a"], z["b"]] = z[f"val:{m}"]
                nerr[m] += int((z[f"err:{m}"] != "").sum())
    blmm.atomic_savez(OUT / f"{view}.npz", subjects=np.asarray([s for s, _, _ in items]),
                      topologies=np.asarray([t for _, t, _ in items]), core_s=core_s,
                      **{f"E_{m}": E[m] for m in METHODS})
    print(f"[cd-now] {view}: errors {nerr}, {core_s / 3600:.1f} core-hours, {time.time() - t0:.0f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--views", default=",".join(VIEWS))
    p.add_argument("--workers", type=int, default=32)
    a = p.parse_args()
    items = [(s, t, None) for s in ("x", "y") for t in ("original", "remesh", "crop")]
    assert list(partners(items, 0)) == [1, 3], "partners: same topology or same subject, never the crop"
    for v in a.views.split(","):
        run(v, a.workers)


if __name__ == "__main__":
    main()

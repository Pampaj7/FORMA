#!/usr/bin/env python3
"""Distances of the protocols on the pairs of the unified matrix: ORDERED pairs per part, then symmetric union and
plug-in. No GT.

    v3_work/unified_gt/run.sh experiments/competitors/protocols/pr_run.py run --view hifi3d --methods now_original,now_metrical,stirling \
        --shard 0 --nshards 4 --workers 64
    v3_work/unified_gt/run.sh experiments/competitors/protocols/pr_run.py merge --view hifi3d
    v3_work/unified_gt/run.sh experiments/competitors/protocols/pr_run.py sample --view hifi3d --n 200 --workers 32
    (pr.sbatch, steps run, merge, sample; new domain: --spec <json>, pr_common.py)

``run``: for every mesh A of the part (A = predicted; parts by index of A, ``A % nshards``), all the meshes B of a
different subject and different topology (FaMoS: different subject) as reference: e(A, B) for the requested methods
(``pr_metrics``). The surface of A is built once; the data of B (crops, REALY reference) are
computed beforehand in the parent process and shared. Reference: mesh in mm (``pr_common.mm_mesh``), 7 NoW landmarks =
iBUG 36, 39, 42, 45, 33, 48, 54 of the FLAME embedding of DECA/MICA, 85 REALY keypoints (``pr_landmarks prep``).
Every finished mesh A is saved (``<part>.d/A<k>.npz``): a restart of the same part skips the A meshes already saved
(``--reverse``: from the last one, for a backup job). ``--now-opt N``: the ICP iterations of NoW (original and metrical) on at most N points of the cropped reference,
drawn once per mesh (seed from the path); the final error on all the points (0 = all, like [N]). Output
``experiments/runs/protocols/parts/<view>/<methods>_<k>of<n>.npz``.

``merge``: ordered matrix E (n, n) per method; distance of the pair = (E[a, b] + E[b, a]) / 2 on the pairs of
``pr_common.pairs`` (NaN elsewhere, diagonal 0); ``competitors_new/<method>/<view>.npz`` (``D_mm``; REALY also the 4
regions as ``R_<region>``, NoW also the median as ``Q_median``: keys that the loader does not read), json with
costs, iterations, reflections, failures, and ``fm_plugin.json``.

``sample``: randomly drawn ordered pairs (seed 1234, different subjects and different topologies) for the checks of the
approximations: NoW ICP on all points against ``--now-opt``, REALY with the vertex cap against a higher
cap (``--realy-cap-hi``), and the times per method. Output ``experiments/runs/evidence/protocols/checks/sample_<view>.json``.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pr_common as pc  # noqa: E402
import pr_metrics as pm  # noqa: E402

blmm = pc.blmm
NOW_R, STIRLING_R = 1.4, 1.2          # [N] :71, [F] :46
_ST: dict = {}


# ------------------------------------------------------------------------------------------ data

def load(vname: str, spec: Path | None, now_opt: int, prep: dict | None = None) -> dict:
    """Meshes in mm, landmarks, crops and REALY references of all the meshes of the view (parent process). ``prep``:
    landmarks and REALY references in place of those of ``pr_landmarks prep`` (estimated landmarks, ``pr_noise.py``)."""
    v = pc.view(vname, spec)
    pr = pc.read_prep(v["name"]) if prep is None else prep
    keys = [(s, t) for s, t, _ in v["items"]]
    if list(zip(pr["subjects"].astype(str), pr["topologies"].astype(str))) != keys:
        raise SystemExit(f"{v['name']}: prep with meshes different from the view")
    mesh, now_crop, now_opt_pts, st_crop = [], [], [], []
    for k, (_, _, p) in enumerate(v["items"]):
        V, F, _ = pc.mm_mesh(v, p)
        L7 = pr["L68"][k][list(pc.LMK7)]
        mesh.append((V, F))
        c = pm.crop(V, L7, NOW_R)
        now_crop.append(c)
        if now_opt and len(c) > now_opt:
            rng = np.random.default_rng(zlib.crc32(blmm.rel(p).encode()))
            now_opt_pts.append(c[np.sort(rng.choice(len(c), now_opt, replace=False))])
        else:
            now_opt_pts.append(None)
        st_crop.append(pm.crop(V, L7, STIRLING_R))
    return {"view": v, "items": v["items"], "mesh": mesh, "L7": pr["L68"][:, list(pc.LMK7)], "K85": pr["K85"],
            "now_crop": now_crop, "now_opt": now_opt_pts, "st_crop": st_crop, "realy": list(pr["realy"]),
            "labels": list(pr["labels"])}


def partners(items: list, a: int) -> np.ndarray:
    s = np.asarray([x for x, _, _ in items])
    t = np.asarray([y for _, y, _ in items])
    keep = s != s[a]
    if len(set(t)) > 1:
        keep &= t != t[a]
    return np.flatnonzero(keep)


def one_pair(surf: pm.Surf, a: int, b: int, methods: tuple, D: dict) -> dict:
    """e(A = a, B = b) for the methods; an error leaves NaN and the message."""
    out = {}
    for m in methods:
        t0 = time.perf_counter()
        try:
            if m in ("now_original", "now_metrical"):
                r = pm.now_pair(surf, D["L7"][a], D["now_crop"][b], D["L7"][b], metrical=m == "now_metrical",
                                P_opt=D["now_opt"][b])
                out[m] = r["mean"]
                out.update({f"{m}|median": r["median"], f"{m}|scale": r["scale"], f"{m}|iter": r["iterations"],
                            f"{m}|fevals": r["fevals"], f"{m}|reflection": float(r["reflection"])})
            elif m == "stirling":
                r = pm.stirling_pair(surf, D["L7"][a], D["st_crop"][b], D["L7"][b])
                out[m] = r["rmse"]
                out.update({f"{m}|mean": r["mean"], f"{m}|reflection": float(r["reflection"])})
            elif m == "realy":
                r = pm.realy_pair(surf, D["K85"][a], D["realy"][b])
                out[m] = r["total"]
                out.update({f"{m}|{x}": r[f"err_{x}"] for x in pc.REGIONS})
                out[f"{m}|hit_cap"] = float(sum(r.get(f"{x}_hit_cap", 0) for x in pc.REGIONS))
                out[f"{m}|solves"] = float(sum(r.get(f"{x}_solves", 0) for x in pc.REGIONS))
            out[f"{m}|error"] = ""
        except Exception as exc:  # noqa: BLE001  (the pair stays NaN)
            out[m] = np.nan
            out[f"{m}|error"] = f"{type(exc).__name__}: {exc}"
        out[f"{m}|seconds"] = time.perf_counter() - t0
    return out


def _task(a: int) -> dict:
    D, methods = _ST["D"], _ST["methods"]
    if _ST.get("ckdir") is not None and (_ST["ckdir"] / f"A{a}.npz").exists():
        return None                                  # saved in the meantime by another job of the same part
    t0 = time.perf_counter()
    V, F = D["mesh"][a]
    surf = pm.Surf(V, F)
    bs = partners(D["items"], a)
    rows = [one_pair(surf, a, int(b), methods, D) for b in bs]
    r = {"a": a, "b": bs, "rows": rows}
    if _ST.get("ckdir") is not None:                 # saving per mesh A: a job stopped by the time limit does not lose everything
        blmm.atomic_savez(_ST["ckdir"] / f"A{a}.npz", task_s=time.perf_counter() - t0, job=pc.stamp()["job"],
                          **pack([r]))
    return r


def pack(results: list) -> dict:
    """Rows (a, b, columns) into arrays; the errors as strings."""
    A = np.concatenate([np.full(len(r["b"]), r["a"]) for r in results])
    B = np.concatenate([r["b"] for r in results])
    rows = [x for r in results for x in r["rows"]]
    cols = sorted({k for x in rows for k in x})
    out = {"a": A, "b": B}
    for c in cols:
        if c.endswith("|error"):
            out["err:" + c[:-6]] = np.asarray([x.get(c, "") for x in rows])
        else:
            out["val:" + c] = np.asarray([x.get(c, np.nan) for x in rows], np.float64)
    return out


# ------------------------------------------------------------------------------------------- run

def run(vname: str, spec: Path | None, methods: tuple, shard: int, nshards: int, workers: int, now_opt: int,
        reverse: bool = False, middle: bool = False) -> None:
    """The A meshes of the part; every finished A is saved in ``<part>.d/A<k>.npz`` and a restart of the same part
    skips those already saved (``--reverse``: from the last one, for a backup job working from the other end). The file
    of the part is written when all the A meshes of the part are saved."""
    t0 = time.time()
    D = load(vname, spec, now_opt)
    tag = "+".join(methods)
    path = pc.WORK / "parts" / D["view"]["name"] / f"{tag}_{shard}of{nshards}.npz"
    ckdir = path.with_suffix(".d")
    ckdir.mkdir(parents=True, exist_ok=True)
    _ST.update(D=D, methods=methods, ckdir=ckdir)
    mine = [a for a in range(len(D["items"])) if a % nshards == shard]
    todo = [a for a in mine if not (ckdir / f"A{a}.npz").exists()]
    if reverse:
        todo = todo[::-1]
    if middle:                                       # third auxiliary job: from the middle of the remaining ones
        todo = todo[len(todo) // 2:] + todo[:len(todo) // 2]
    print(f"[pr-run] {vname} {shard}/{nshards}: {len(mine) - len(todo)} A meshes already saved, {len(todo)} to do",
          flush=True)
    tl = time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        for k, _ in enumerate(pool.imap_unordered(_task, todo, chunksize=1)):
            if (k + 1) % max(1, len(todo) // 20) == 0:
                print(f"[pr-run] {vname} {shard}/{nshards}: {k + 1}/{len(todo)} A meshes, {time.time() - tl:.0f}s",
                      flush=True)
    done = [a for a in mine if (ckdir / f"A{a}.npz").exists()]
    if len(done) < len(mine):
        print(f"[pr-run] {vname} part {shard}/{nshards} INCOMPLETE: {len(done)}/{len(mine)} A meshes", flush=True)
        return
    parts, task_s, jobs = [], 0.0, set()
    for a in mine:
        with np.load(ckdir / f"A{a}.npz") as z:
            parts.append({k: z[k] for k in z.files if k not in ("task_s", "job")})
            task_s += float(z["task_s"])
            jobs.add(str(z["job"]))
    keys = sorted({k for p in parts for k in p})
    out = {}
    for k in keys:
        fill = "" if k.startswith("err:") else np.nan
        out[k] = np.concatenate([p[k] if k in p else np.full(len(p["a"]), fill) for p in parts])
    blmm.atomic_savez(path, methods=np.asarray(methods), now_opt=now_opt, load_s=tl - t0, wall_s=time.time() - tl,
                      workers=workers, job=",".join(sorted(jobs)), core_s=task_s, **out)
    nerr = {m: int((out.get(f"err:{m}", np.asarray([""])) != "").sum()) for m in methods}
    print(f"[pr-run] {vname} part {shard}/{nshards}: {len(out['a'])} ordered pairs, errors {nerr}, "
          f"{task_s / 3600:.1f} core-hours of computation, {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------- merge

def merge(vname: str, spec: Path | None) -> None:
    v = pc.view(vname, spec)
    items, n = v["items"], len(v["items"])
    root = pc.WORK / "parts" / v["name"]
    parts = sorted(root.glob("*of*.npz"))
    by_m: dict = {}
    for p in parts:
        with np.load(p) as z:
            for m in z["methods"]:
                by_m.setdefault(str(m), []).append(p)
    i, j = pc.pairs(items)
    for m, ps in by_m.items():
        E = np.full((n, n), np.nan)
        extra = {}
        info = {"method": m, "label": pc.LABEL[m], "parts": [p.name for p in ps], "view": v["name"],
                "pairs_unordered": int(len(i)), "symmetrization": "mean of the two directions: (e(a, b) + e(b, a)) / 2",
                "clones": pc.CLONE_COMMITS, **pc.stamp()}
        diag: dict = {}
        cost = []
        errs: list = []
        for p in ps:
            with np.load(p) as z:
                a, b = z["a"], z["b"]
                if (~np.isnan(E[a, b])).any():
                    raise SystemExit(f"{p}: ordered pairs already seen in another part")
                E[a, b] = z[f"val:{m}"]
                for k in z.files:
                    if k.startswith(f"val:{m}|"):
                        diag.setdefault(k[len(f"val:{m}|"):], []).append((a, b, z[k]))
                cost.append({"part": p.name, "wall_s": float(z["wall_s"]), "workers": int(z["workers"]),
                             "core_s": float(z["core_s"]) if "core_s" in z.files else float(z["wall_s"]) * int(z["workers"]),
                             "now_opt": int(z["now_opt"]), "job": str(z["job"]), "pairs": int(len(a))})
                e = z[f"err:{m}"]
                errs += [str(x) for x in e[e != ""]]
        missing = int(np.isnan(E[i, j]).sum() + np.isnan(E[j, i]).sum())
        Dm = np.full((n, n), np.nan)
        Dm[i, j] = Dm[j, i] = (E[i, j] + E[j, i]) / 2
        np.fill_diagonal(Dm, 0.0)
        for key, lst in diag.items():
            M = np.full((n, n), np.nan)
            for a, b, x in lst:
                M[a, b] = x
            if key in pc.REGIONS:
                R = np.full((n, n), np.nan)
                R[i, j] = R[j, i] = (M[i, j] + M[j, i]) / 2
                np.fill_diagonal(R, 0.0)
                extra[f"R_{key}"] = R
            elif key == "median":
                R = np.full((n, n), np.nan)
                R[i, j] = R[j, i] = (M[i, j] + M[j, i]) / 2
                np.fill_diagonal(R, 0.0)
                extra["Q_median"] = R
            vals = np.concatenate([x for _, _, x in lst])
            vals = vals[np.isfinite(vals)]
            if len(vals):
                diag_s = {"mean": float(vals.mean()), "median": float(np.median(vals)),
                          "p05": float(np.percentile(vals, 5)), "p95": float(np.percentile(vals, 95)),
                          "max": float(vals.max())}
                if key == "reflection":
                    diag_s = {"fraction": float(vals.mean()), "count": int(vals.sum())}
                info.setdefault("diagnostics", {})[key] = diag_s
        asym = np.abs(E[i, j] - E[j, i]) / np.maximum((E[i, j] + E[j, i]) / 2, 1e-12)
        info.update(ordered_missing=missing, errors=len(errs), error_examples=sorted(set(errs))[:10], cost=cost,
                    core_hours_parts=float(sum(c["core_s"] for c in cost) / 3600),
                    core_hours_note="core-hours of the parts containing the method (shared with the other methods of the "
                                    "same part); the cost of the method alone: diagnostics.seconds",
                    asymmetry_relative={"median": float(np.nanmedian(asym)), "p95": float(np.nanpercentile(asym, 95))})
        pc.write_view(m, v["name"], items, Dm, extra, info)
        print(f"[pr-merge] {v['name']} {m}: {len(i)} pairs, missing directions {missing}, errors {len(errs)}, "
              f"{info['core_hours_parts']:.1f} core-hours of the parts", flush=True)


# ------------------------------------------------------------------------------------------ sample

def _sample_task(ab: tuple) -> dict:
    """An ordered pair with the variants of the checks: NoW on all points and with ``now_opt``, REALY with the cap
    of the prep and with ``cap_hi``."""
    import pr_landmarks as pl
    a, b = ab
    D, now_opt, cap_hi = _ST["D"], _ST["now_opt"], _ST["cap_hi"]
    V, F = D["mesh"][a]
    surf = pm.Surf(V, F)
    out = {"a": int(a), "b": int(b), **one_pair(surf, a, b, pc.METHODS, D)}
    for m in ("now_original", "now_metrical"):
        P = D["now_crop"][b]
        if now_opt and len(P) > now_opt:
            rng = np.random.default_rng(zlib.crc32(blmm.rel(D["items"][b][2]).encode()))
            Po = P[np.sort(rng.choice(len(P), now_opt, replace=False))]
            t0 = time.perf_counter()
            r = pm.now_pair(surf, D["L7"][a], P, D["L7"][b], metrical=m == "now_metrical", P_opt=Po)
            out[f"{m}|opt"] = r["mean"]
            out[f"{m}|opt_seconds"] = time.perf_counter() - t0
        else:
            out[f"{m}|opt"] = out[m]
            out[f"{m}|opt_seconds"] = out[f"{m}|seconds"]
    Vb, Fb = D["mesh"][b]
    t0 = time.perf_counter()
    ref = pl.realy_reference(Vb, Fb, D["labels"][b], D["K85"][b], cap_hi)
    r = pm.realy_pair(surf, D["K85"][a], ref)
    out["realy|cap_hi"] = r["total"]
    out["realy|cap_hi_seconds"] = time.perf_counter() - t0
    return out


def sample(vname: str, spec: Path | None, n: int, workers: int, now_opt: int, cap_hi: int) -> None:
    from scipy.stats import spearmanr
    t0 = time.time()
    D = load(vname, spec, 0)
    _ST.update(D=D, now_opt=now_opt, cap_hi=cap_hi)
    items = D["items"]
    rng = np.random.default_rng(1234)
    ab = []
    while len(ab) < n:
        a = int(rng.integers(len(items)))
        p = partners(items, a)
        ab.append((a, int(rng.choice(p))))
    with mp.get_context("fork").Pool(workers) as pool:
        rows = pool.map(_sample_task, ab, chunksize=1)

    def cmp(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        ok = np.isfinite(x) & np.isfinite(y)
        rel = np.abs(x[ok] - y[ok]) / np.maximum(np.abs(y[ok]), 1e-12)
        return {"n": int(ok.sum()), "spearman": float(spearmanr(x[ok], y[ok]).correlation),
                "rel_diff_median": float(np.median(rel)), "rel_diff_p95": float(np.percentile(rel, 95)),
                "rel_diff_max": float(rel.max())}

    col = lambda k: [r.get(k, np.nan) for r in rows]      # noqa: E731
    out = {"view": D["view"]["name"], "n_pairs": len(rows), "now_opt": now_opt, "realy_cap_hi": cap_hi,
           "seconds_per_ordered_pair": {m: float(np.median(col(f"{m}|seconds"))) for m in pc.METHODS},
           "seconds_mean": {m: float(np.mean(col(f"{m}|seconds"))) for m in pc.METHODS},
           "now_opt_seconds_median": {m: float(np.median(col(f"{m}|opt_seconds"))) for m in ("now_original", "now_metrical")},
           "realy_cap_hi_seconds_median": float(np.median(col("realy|cap_hi_seconds"))),
           "now_opt_vs_full": {m: cmp(col(f"{m}|opt"), col(m)) for m in ("now_original", "now_metrical")},
           "realy_cap_vs_cap_hi": cmp(col("realy"), col("realy|cap_hi")),
           "now_iterations_median": {m: float(np.median(col(f"{m}|iter"))) for m in ("now_original", "now_metrical")},
           "now_fevals_median": {m: float(np.median(col(f"{m}|fevals"))) for m in ("now_original", "now_metrical")},
           "now_scale": {"median": float(np.median(col("now_original|scale"))),
                         "p05": float(np.percentile(col("now_original|scale"), 5)),
                         "p95": float(np.percentile(col("now_original|scale"), 95))},
           "reflections": {m: int(np.nansum(col(f"{m}|reflection"))) for m in ("now_original", "now_metrical", "stirling")},
           "realy_hit_cap": int(np.nansum(col("realy|hit_cap"))), "realy_solves_median": float(np.median(col("realy|solves"))),
           "errors": {m: sorted({r[f"{m}|error"] for r in rows if r.get(f"{m}|error")})[:5] for m in pc.METHODS},
           "values_median": {m: float(np.nanmedian(col(m))) for m in pc.METHODS},
           "wall_s": time.time() - t0, "workers": workers, **pc.stamp()}
    pc.atomic_json(pc.EVID / "checks" / f"sample_{D['view']['name']}.json", out)
    blmm.atomic_savez(pc.WORK / "checks" / f"sample_{D['view']['name']}.npz",
                      **{k.replace("|", "__"): np.asarray(col(k), float) for k in rows[0] if not k.endswith("|error")})
    print(f"[pr-sample] {D['view']['name']}: {out['seconds_per_ordered_pair']} s per ordered pair (median); "
          f"NoW opt {out['now_opt_vs_full']}; REALY cap {out['realy_cap_vs_cap_hi']}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("run", "merge", "sample"))
    p.add_argument("--view", default="")
    p.add_argument("--spec", type=Path, default=None)
    p.add_argument("--methods", default=",".join(pc.METHODS))
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--now-opt", type=int, default=0)
    p.add_argument("--reverse", action="store_true", help="run: from the last A meshes (backup job)")
    p.add_argument("--middle", action="store_true", help="run: from the middle of the remaining A meshes (backup job)")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--realy-cap-hi", type=int, default=3000)
    a = p.parse_args()
    pc.use_roots(a.spec)
    vname = a.view or __import__("json").loads(a.spec.read_text())["name"]
    if a.step == "run":
        ms = tuple(m for m in a.methods.split(",") if m)
        if set(ms) - set(pc.METHODS):
            raise SystemExit(f"unknown methods: {set(ms) - set(pc.METHODS)}")
        run(vname, a.spec, ms, a.shard, a.nshards, a.workers, a.now_opt, a.reverse, a.middle)
    elif a.step == "merge":
        merge(vname, a.spec)
    else:
        sample(vname, a.spec, a.n, a.workers, a.now_opt, a.realy_cap_hi)


if __name__ == "__main__":
    main()

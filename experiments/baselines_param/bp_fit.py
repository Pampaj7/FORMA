#!/usr/bin/env python3
"""Fit of the 3DMMs (GNM Head, FLAME 2023 Open) on the evaluated meshes: region, NICP enrolment, MAP regression.

    experiments/outlineB/run_o3d.sh experiments/baselines_param/bp_fit.py --views hifi3d,famos --models gnm,flame2023 --workers 32
    (bp.sbatch, step fit; definitions: bp.py)

Per (view, model): ``bp.region`` (written to ``<OUT_ROOT>/<view>/<model>/region.npz`` and ``region.json``),
then for each mesh of ``bp.meshes`` (100 subjects x 5 topologies without crop; FaMoS: 15 gallery scans)
``blmm.work_coords`` in the ``mm`` mode, ``bp.enroll_model`` with seed ``blmm.mesh_seed(subject, topology)`` (that
of the blmm NICP on template) and ``bp.fit_points``. Failure (exception, non-finite values, RMS > ``FAIL_RMS_MM``):
NaN coefficients, reason in ``failed``. Output ``fit.npz``: ``subjects``, ``topologies``, ``beta`` (n, k_id), ``psi``,
``theta``, ``R``, ``t``, ``rms_mm``, ``nicp_resid_mm``, ``seconds``, ``failed``, ``region_vertices``,
``model_file``, ``model_sha256`` and the (n, n) matrices of ``bp.mesh_distances`` in mesh order: ``D_coef``,
``D_fr``, ``D_sr`` (NaN on the rows of the failed fits). Restartable: a (view, model) already on disk is skipped.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

import bp
import blmm  # noqa: E402  (experiments/baselines_mm, put on sys.path by bp)

_C: dict = {}           # context of the (view, model), inherited by the workers (fork)


def _one(task):
    subject, topology, path = task
    t0 = time.perf_counter()
    nan = {"beta": np.full(_C["ctx"]["k_id"], np.nan), "psi": np.full(_C["n_psi"], np.nan), "theta": np.nan,
           "R": np.full((3, 3), np.nan), "t": np.full(3, np.nan), "rms": np.nan, "nicp": np.nan}
    try:
        X, _ = blmm.work_coords(_C["view"], "mm", path, _C["prm"])
        Y, nd = bp.enroll_model(X, blmm.mesh_seed(subject, topology), _C["ctx"])
        f = bp.fit_points(Y, _C["ctx"])
        f["nicp"] = nd
        ok = all(np.isfinite(np.asarray(f[k], dtype=np.float64)).all() for k in ("beta", "psi", "theta", "R", "t"))
        if not ok:
            return {**nan, "rms": f["rms"], "nicp": nd}, time.perf_counter() - t0, "non-finite values"
        if not f["rms"] <= bp.FAIL_RMS_MM:
            return {**nan, "rms": f["rms"], "nicp": nd}, time.perf_counter() - t0, f"RMS {f['rms']:.2f} mm"
        return f, time.perf_counter() - t0, ""
    except Exception as exc:  # noqa: BLE001  (the mesh stays NaN, counted)
        return nan, time.perf_counter() - t0, f"{type(exc).__name__}: {exc}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--views", default=",".join(bp.VIEWS))
    p.add_argument("--models", default=",".join(bp.MODELS))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--spec", type=Path, default=None, help="new domain (bp.register_spec); ignores --views")
    a = p.parse_args()
    views = [bp.register_spec(a.spec)] if a.spec else a.views.split(",")
    prm = blmm.params()
    for view in views:
        items = bp.meshes(view)
        for name in a.models.split(","):
            root = bp.out_dir(view, name)
            out = root / "fit.npz"
            if out.exists() and not a.overwrite:
                print(f"[bp-fit] {out}: already present, skipping", flush=True)
                continue
            t0 = time.time()
            m = bp.load_model(name)
            reg = bp.region(view, m)
            blmm.atomic_savez(root / "region.npz", vertices=reg["vertices"], votes=reg["votes"],
                              n_refs=reg["n_refs"], n_model=len(m["mu"]))
            bp.atomic_json(root / "region.json", {"view": view, "model": name, "n_vertices": int(len(reg["vertices"])),
                                                  "n_model_vertices": int(len(m["mu"])), "references": reg["diag"]})
            ctx = bp.context(view, name, reg["vertices"], prm)
            _C.update(view=view, prm=prm, ctx=ctx, n_psi=ctx["C_s"].shape[2] - ctx["k_id"])
            print(f"[bp-fit] {view} {name}: region {len(reg['vertices'])}/{len(m['mu'])} vertices "
                  f"({reg['n_refs']} references), template {len(ctx['sub'])} points, {len(items)} meshes", flush=True)
            with mp.get_context("fork").Pool(a.workers) as pool:
                res = pool.map(_one, items, chunksize=1)
            failed = [f"{s}|{t}|{r[2]}" for (s, t, _), r in zip(items, res) if r[2]]
            D = bp.mesh_distances(np.stack([r[0]["beta"] for r in res]), ctx)
            blmm.atomic_savez(
                out, subjects=np.asarray([s for s, _, _ in items]), topologies=np.asarray([t for _, t, _ in items]),
                paths=np.asarray([blmm.rel(q) for _, _, q in items]),
                **{k: np.stack([np.asarray(r[0][k], dtype=np.float64) for r in res]) for k in ("beta", "psi", "theta", "R", "t")},
                rms_mm=np.asarray([r[0]["rms"] for r in res]), nicp_resid_mm=np.asarray([r[0]["nicp"] for r in res]),
                seconds=np.asarray([r[1] for r in res]), failed=np.asarray(failed, dtype="U300"),
                region_vertices=reg["vertices"], template_sub=ctx["sub"], model_file=ctx["file"],
                model_sha256=bp.sha256(ctx["file"]), sigma_noise_mm=bp.SIGMA_NOISE_MM, fail_rms_mm=bp.FAIL_RMS_MM,
                host=bp.host(), **{f"D_{k}": M for k, M in D.items()})
            rms = np.asarray([r[0]["rms"] for r in res])
            print(f"[bp-fit] {view} {name}: {len(items)} meshes in {time.time() - t0:.0f}s, median "
                  f"{np.median([r[1] for r in res]):.1f}s/mesh, median RMS {np.nanmedian(rms):.2f} mm (max "
                  f"{np.nanmax(rms):.2f}), failed {len(failed)}" + (f" ({failed[:3]})" if failed else ""), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Full matrix: the columns that are missing (computed here, definitions imported and not rewritten).

    experiments/outlineB/run_o3d.sh experiments/full_matrix/fm_compute.py fit-crop --workers 32          (open3d venv)
    experiments/run.sh experiments/full_matrix/fm_compute.py spectral --workers 32                       (venv of the repo)
    experiments/outlineB/run_o3d.sh experiments/full_matrix/fm_compute.py famos-template --workers 32 [--mode cs]   (open3d venv)
    experiments/outlineB/run_o3d.sh experiments/full_matrix/fm_compute.py icp-same --workers 64          (open3d venv)
    (fm.sbatch, steps fit_crop, spectral, famos_tpl, icp_same)

``fit-crop``: the PREREGISTERED fit (``bp_fit._one``: ``bp.enroll_model`` with the seed ``blmm.mesh_seed(s, "crop")`` +
``bp.fit_points``, failure with ``bp.FAIL_RMS_MM``) on the 100 crops of ``bp.CROP_VIEWS``, region and context of
``fit.npz`` (not recomputed). Variants A and B on the crops already exist (``fit_e2_crop.npz`` of bp_e2.py). Check:
the first ``N_CHECK`` meshes without crop of ``fit.npz`` redone here, maximum deviation of the betas. Output
``full_matrix/fits/<view>_<model>_orig_crop.npz``.

``spectral``: ``comp_spectral.spectral`` (ShapeDNA, HKS, WKS: parameters of the competitors_hifi3d protocol) on the
600 meshes of FaceScape dev, FaceVerse with expressions and neutral (``blmm.mesh_path``, subjects ``blmm.subjects``) and on the
15 gallery scans of FaMoS TEST (``bp.meshes("famos")``). HIFI3D exists (``competitors_hifi3d/desc_spectral.npz``):
check on its first ``N_CHECK`` meshes. Output ``full_matrix/spectral/<view>.npz`` (format of comp_spectral.py).

``famos-template``: NICP on a template in mm on the 15 gallery scans of FaMoS TEST (blmm excluded it: the patches
do not have a common topology). Template = the definition of ``blmm.build_template`` with the non-evaluated subjects
of the domain, i.e. the 80 FaMoS TRAIN persons: neutral reference on the ``face`` mask of FLAME 2020
(``sources.FamosSource.view_mesh(expr=False)``, canonical FLAME frame in mm), subdivided 1-to-4 once like
``d3_famos.work_mesh`` (1,787 vertices are not enough for 4,096 points), vertex-by-vertex mean, centred, 4,096 vertices
``rng(0)``, in the working coordinates of the ``mm`` mode (/ L_famos). Enrolment ``blmm.enroll`` (similarity ICP +
NICP, return to the template with the rigid transform) with the seed ``blmm.mesh_seed(view_id, "scan_gallery")`` (that of the bp fits).
Output ``full_matrix/famos_template/mm_template.npz`` (format of blmm_template.py). ``--mode cs`` (the column "NICP on
cs template" of FaMoS, missing from the matrix): the same persons, views and seeds, in the coordinates of the ``cs`` mode of
``blmm.build_template`` / ``blmm.work_coords``: every subdivided neutral centred, / L_famos and scaled to cs_ref / cs (cs of
``blmm.mesh_scalars`` on the subdivided neutral, the definition of the scalars of the scans), centred mean, the
same 4,096 vertices ``rng(0)``; the scans in ``blmm.work_coords("famos", "cs")``; ``blmm.enroll`` mode ``cs``
(return to the template with the rigid transform, like mm). Output ``full_matrix/famos_template/cs_template.npz`` (R x L_famos).

``icp-same``: per-pair ICP + Chamfer (``blmm.pair_metrics``, step ``fast``, modes ``mm`` and ``cs``) between DIFFERENT
subjects with the SAME topology, which blmm_pairs.py does not compute (only different topologies and same subject): for every
topology t the 4,950 pairs i < j of ``np.triu_indices`` with X = i in t, Y = j in t and seed = index of the pair, the
rule of blmm_pairs.py. Check: the first ``N_CHECK_PAIRS`` pairs of original -> remesh redone here against the
matrices of blmm. Output ``full_matrix/icp_same/<view>_<mode>.npz`` (``values`` (6, 4950) per metric, mm). The per-pair NICP
on the same rows (2-4 s per pair, about 200 core-hours) is not computed: not applicable on that set.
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
EXPERIMENTS = THIS.parent
REPO = EXPERIMENTS.parent
OUT = EXPERIMENTS / "runs" / "evidence" / "full_matrix"
N_CHECK = 4
N_CHECK_PAIRS = 40
VIEW6 = ("hifi3d", "facescape", "faceverse", "faceverse_neutral")
SPECTRAL_VIEWS = ("facescape", "faceverse", "faceverse_neutral", "famos")
HIFI_SPECTRAL = EXPERIMENTS / "runs" / "competitors_hifi3d" / "desc_spectral.npz"


# ------------------------------------------------------------------------------------------ fit on the crops

def fit_crop(workers: int) -> None:
    sys.path.insert(0, str(EXPERIMENTS / "baselines_param"))
    import bp
    import bp_fit
    import blmm
    prm = blmm.params()
    for view in bp.CROP_VIEWS:
        for name in bp.MODELS:
            out = OUT / "fits" / f"{view}_{name}_orig_crop.npz"
            if out.exists():
                print(f"[fm-fit] {out}: already present, skipping", flush=True)
                continue
            t0 = time.time()
            with np.load(bp.out_dir(view, name) / "fit.npz") as z:
                reg = np.asarray(z["region_vertices"])
                ref_beta = np.asarray(z["beta"])[:N_CHECK]
                ref_items = list(zip([str(s) for s in z["subjects"]], [str(t) for t in z["topologies"]]))[:N_CHECK]
            ctx = bp.context(view, name, reg, prm)
            bp_fit._C.update(view=view, prm=prm, ctx=ctx, n_psi=ctx["C_s"].shape[2] - ctx["k_id"])
            items = [(s, "crop", blmm.mesh_path(view, s, "crop")) for s in blmm.subjects(view)]
            items += [(s, t, blmm.mesh_path(view, s, t)) for s, t in ref_items]
            with mp.get_context("fork").Pool(workers) as pool:
                res = pool.map(bp_fit._one, items, chunksize=1)
            n = len(items) - N_CHECK
            check = float(np.nanmax(np.abs(np.stack([r[0]["beta"] for r in res[n:]]) - ref_beta)))
            res, items = res[:n], items[:n]
            failed = [f"{s}|{t}|{r[2]}" for (s, t, _), r in zip(items, res) if r[2]]
            blmm.atomic_savez(
                out, subjects=np.asarray([s for s, _, _ in items]), topologies=np.asarray([t for _, t, _ in items]),
                **{k: np.stack([np.asarray(r[0][k], dtype=np.float64) for r in res]) for k in ("beta", "psi", "theta", "R", "t")},
                rms_mm=np.asarray([r[0]["rms"] for r in res]), nicp_resid_mm=np.asarray([r[0]["nicp"] for r in res]),
                seconds=np.asarray([r[1] for r in res]), failed=np.asarray(failed, dtype="U300"),
                region_vertices=reg, check_beta_vs_fit_npz=check, n_check=N_CHECK)
            print(f"[fm-fit] {view} {name}: {n} crops in {time.time() - t0:.0f}s, median RMS "
                  f"{np.nanmedian([r[0]['rms'] for r in res]):.2f} mm, failed {len(failed)}; check |beta - fit.npz| "
                  f"on the first {N_CHECK} without crop {check:.2e}", flush=True)


# ---------------------------------------------------------------------------------------------- spectral

def _spec(task):
    import comp_spectral as cs
    k, path = task
    return k, cs.spectral(path)


def spectral(workers: int) -> None:
    sys.path.insert(0, str(EXPERIMENTS / "competitors"))
    sys.path.insert(0, str(EXPERIMENTS / "baselines_param"))
    import bp
    import blmm
    from zs_stage import TOPOLOGIES
    jobs = {"hifi3d_check": [(s, t, blmm.mesh_path("hifi3d", s, t)) for s in blmm.subjects("hifi3d")[:1]
                             for t in TOPOLOGIES][:N_CHECK]}
    for view in SPECTRAL_VIEWS:
        if view == "famos":
            jobs[view] = bp.meshes("famos")
        else:
            jobs[view] = [(s, t, blmm.mesh_path(view, s, t)) for s in blmm.subjects(view) for t in TOPOLOGIES]
    for view, items in jobs.items():
        out = OUT / "spectral" / f"{view}.npz"
        if out.exists():
            print(f"[fm-spec] {out}: already present, skipping", flush=True)
            continue
        t0 = time.time()
        with mp.get_context("fork").Pool(workers) as pool:
            res = dict(pool.map(_spec, [((s, t), q) for s, t, q in items], chunksize=2))
        rows = [res[(s, t)] for s, t, _ in items]
        arr = {"subjects": np.asarray([s for s, _, _ in items]), "topologies": np.asarray([t for _, t, _ in items]),
               "paths": np.asarray([blmm.rel(q) for _, _, q in items])}
        for f in ("evals", "hks", "wks"):
            arr[f] = np.stack([r[f] for r in rows])
        for f in ("n_components", "n_dropped", "area_raw", "n_verts", "identity_rel_err"):
            arr[f] = np.asarray([r[f] for r in rows])
        if view == "hifi3d_check":
            with np.load(HIFI_SPECTRAL) as z:
                pos = {(str(s), str(t)): k for k, (s, t) in enumerate(zip(z["subjects"], z["topologies"]))}
                o = [pos[(s, t)] for s, t, _ in items]
                arr["check_rel_max"] = max(float(np.nanmax(np.abs(arr[f] / np.asarray(z[f])[o] - 1)[:, 1:]))
                                           for f in ("evals", "hks", "wks"))
            print(f"[fm-spec] HIFI3D check ({len(items)} meshes) against desc_spectral.npz: max relative deviation "
                  f"{arr['check_rel_max']:.2e}", flush=True)
        blmm.atomic_savez(out, **arr)
        print(f"[fm-spec] {view}: {len(items)} meshes in {time.time() - t0:.0f}s, components > 1 in "
              f"{int((arr['n_components'] > 1).sum())}, identity max rel {arr['identity_rel_err'].max():.1e}", flush=True)


# ------------------------------------------------------------------------------------- FaMoS, template

_T: dict = {}


def _enroll(task):
    """``blmm.enroll`` (mm mode) and, for the diagnostics, the NICP residual from the sample of the mesh (mm)."""
    import blmm
    import facebench as fb
    import ir_simicp
    import run_facebench_remesh as rfr
    from scipy.spatial import cKDTree
    key, seed = task
    t0 = time.perf_counter()
    try:
        R = blmm.enroll(_T["X"][key], seed, _T["T"], _T["mode"])
        sec = time.perf_counter() - t0
        Xs = rfr.sample_pts(_T["X"][key], blmm.N_POINTS, seed)
        Tn = np.asarray(fb.nonrigid_icp_align(ir_simicp.similarity_icp(_T["T"], Xs), Xs), dtype=np.float64)
        same = float(np.abs(blmm.rigid_to(Tn, _T["T"]) - R).max())
        return R.astype(np.float32), sec, "", float(cKDTree(Xs).query(Tn)[0].mean()), same
    except Exception as exc:  # noqa: BLE001  (the mesh stays NaN, counted)
        return (np.full((blmm.N_POINTS, 3), np.nan, np.float32), time.perf_counter() - t0,
                f"{type(exc).__name__}: {exc}", np.nan, np.nan)


def famos_template(workers: int, mode: str = "mm") -> None:
    import igl
    sys.path.insert(0, str(EXPERIMENTS / "baselines_param"))
    sys.path.insert(0, str(REPO / "v3_work" / "stream"))
    import bp
    import blmm
    import sources as S
    out = OUT / "famos_template" / f"{mode}_template.npz"
    if out.exists():
        print(f"[fm-tpl] {out}: already present, skipping", flush=True)
        return
    t0 = time.time()
    src = S.FamosSource(S.Unified())
    split = json.loads(S.FAMOS_SPLIT.read_text())
    items = bp.meshes("famos")
    test_ids = {r["subject"] for r in blmm.famos_manifest()}
    if set(src.persons) & set(split["test"]) or set(src.persons) & test_ids:
        raise SystemExit("FaMoS: TEST persons among those of the template")
    dom = blmm.params()["domains"]["famos"]
    L = float(dom["L"])
    Vs = []
    for p in src.persons:
        V, F, tag = src.view_mesh(p, np.random.default_rng(0), expr=False)
        if tag != "neutral":
            raise SystemExit(f"{p}: view {tag}, expected the neutral one")
        Vu, Fu = igl.upsample(np.asarray(V, np.float64), np.asarray(F, np.int64), 1)
        if mode == "cs":                               # blmm.work_coords, cs mode: centre, / L, cs_ref / cs
            Vu = (Vu - Vu.mean(0)) * (float(dom["cs_ref"]) / blmm.mesh_scalars(Vu, Fu)["cs"])
        Vs.append(Vu)
    mean = np.mean(np.stack(Vs), axis=0) / L
    mean = mean - mean.mean(0)
    T = mean[np.sort(np.random.default_rng(0).choice(len(mean), blmm.N_POINTS, replace=False))]
    _T.update(T=T, mode=mode, X={(s, t): blmm.work_coords("famos", mode, q)[0] for s, t, q in items})
    tasks = [((s, t), blmm.mesh_seed(s, t)) for s, t, _ in items]
    with mp.get_context("fork").Pool(min(workers, len(tasks))) as pool:
        res = pool.map(_enroll, tasks, chunksize=1)
    failed = [f"{k[0]}|{k[1]}|{r[2]}" for (k, _), r in zip(tasks, res) if r[2]]
    resid = np.asarray([r[3] for r in res]) * L
    blmm.atomic_savez(out, R=np.stack([r[0] for r in res]) * np.float32(L), subjects=np.asarray([s for s, _, _ in items]),
                      topologies=np.asarray([t for _, t, _ in items]), seeds=np.asarray([q for _, q in tasks]),
                      seconds=np.asarray([r[1] for r in res]), failed=np.asarray(failed), T=T * L,
                      template_subjects=np.asarray(src.persons), n_template_vertices=len(mean), unit_mm=L, mode=mode,
                      resid_to_mesh_mm=resid, rerun_max_abs=float(np.nanmax([r[4] for r in res])))
    print(f"[fm-tpl] FaMoS {mode}: template from {len(src.persons)} TRAIN persons ({len(mean)} vertices), {len(items)} "
          f"enrolments in {time.time() - t0:.0f}s, failed {len(failed)}, median residual {np.nanmedian(resid):.2f} mm",
          flush=True)


# ------------------------------------------------------------------------ ICP between subjects, same topology

def icp_same(workers: int) -> None:
    sys.path.insert(0, str(EXPERIMENTS / "baselines_param"))
    import bp  # noqa: F401  (puts blmm on sys.path)
    import blmm
    import blmm_pairs as bpr
    import common
    prm = blmm.params()
    for view in VIEW6:
        subjects = blmm.subjects(view)
        iu, ju = np.triu_indices(len(subjects), 1)
        for mode in ("mm", "cs"):
            out = OUT / "icp_same" / f"{view}_{mode}.npz"
            if out.exists():
                print(f"[fm-icp] {out}: already present, skipping", flush=True)
                continue
            t0 = time.time()
            bpr._C.clear()
            for s in subjects:
                for t in blmm.TOPOLOGIES:
                    bpr._C[(s, t)] = blmm.work_coords(view, mode, blmm.mesh_path(view, s, t), prm)
            unit = blmm.unit(view, mode, prm)
            items = [((subjects[i], t), (subjects[j], t), q) for t in blmm.TOPOLOGIES for q, (i, j) in enumerate(zip(iu, ju))]
            items += [((subjects[i], "original"), (subjects[j], "remesh"), q)
                      for q, (i, j) in enumerate(zip(iu[:N_CHECK_PAIRS], ju[:N_CHECK_PAIRS]))]
            with mp.get_context("fork").Pool(workers) as pool:
                vals, sec, errors = bpr.run_items(pool, items, mode, "fast", 64)
            n = len(blmm.TOPOLOGIES) * len(iu)
            arr = {m: (v[:n] * unit).reshape(len(blmm.TOPOLOGIES), len(iu)) for m, v in vals.items()}
            ref, subj, _, _, _ = common.load_matrix(common.matrix_path("rigid_icp_chamfer", "original", "remesh",
                                                                       blmm.view_root(view) / mode))
            if subj != subjects:
                raise SystemExit(f"{view}: subjects different from the matrices of blmm")
            chk = float(np.nanmax(np.abs(vals["rigid_icp_chamfer"][n:] * unit -
                                         ref[iu[:N_CHECK_PAIRS], ju[:N_CHECK_PAIRS]])))
            blmm.atomic_savez(out, **{f"values_{m}": v for m, v in arr.items()}, topologies=np.asarray(blmm.TOPOLOGIES),
                              subjects=np.asarray(subjects), iu=iu, ju=ju, unit_mm=unit, mode=mode,
                              n_failed=len(errors), check_max_abs_vs_blmm=chk, seconds=sec[:n])
            print(f"[fm-icp] {view} {mode}: {n} pairs in {time.time() - t0:.0f}s ({np.mean(sec):.2f}s/pair), failed "
                  f"{len(errors)}; check original->remesh ({N_CHECK_PAIRS} pairs) against blmm {chk:.2e}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("fit-crop", "spectral", "famos-template", "icp-same"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--mode", default="mm", choices=("mm", "cs"), help="famos-template only")
    a = p.parse_args()
    if a.step == "famos-template":
        famos_template(a.workers, a.mode)
    else:
        {"fit-crop": fit_crop, "spectral": spectral, "icp-same": icp_same}[a.step](a.workers)


if __name__ == "__main__":
    main()

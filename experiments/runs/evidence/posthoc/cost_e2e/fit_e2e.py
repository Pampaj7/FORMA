#!/usr/bin/env python3
"""MEASURED end-to-end cost of the 3DMM fits (GNM Head, FLAME 2023), vB or standard, with the canonical reading of Tab. 2
(POST HOC). Replaces the projections of ``scala_ext`` (cc_ext.py) and of ``retrieve_ext/timing_fit`` (tf.py).

    v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py --set synth --work W \
        --model gnm|flame2023 --variant vb|std [--out DIR]
    v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/cost_e2e/fit_e2e.py --set famos --model gnm|flame2023 [--n 150]
    (fit_e2e.sbatch: staging, then the configurations one after the other in the same allocation)

Sets:
  * ``synth``: the 10,000 synthetic meshes of the FORMA measurement (job <job>): the first ``DG_E2E_N`` (5,000) meshes of
    GNM_DISTILL and of ICT_SCALE in shard order, staged in W/in by ``e2e.stage`` (same function, not
    timed, as for FORMA; list in W/items.json). In-memory views ``e2e_<domain>`` as in ``bp_e2.run_heldout``:
    E12 frame of the domain, L from ``calib_heldout_bl/params.json``, per-domain model region saved by
    ``bp_e2.py heldout`` (``calib_e2/<model>.npz``, ``region_<domain>``), expression NOT free (as for the held-out sets
    and Tab. 2 on the neutral meshes).
  * ``famos``: the 150 FaMoS TEST scans of ``rv_ext`` (view ``ei.inject_view``, famos region of ``fit.npz``,
    free expression); check of the betas against ``fits/<m>.npz`` of rv_ext. vB only.

Per mesh, 16 processes pinned to 16 distinct PHYSICAL cores (``e2e.physical_cpus`` / ``e2e._pin``), one thread each;
imported functions, none modified:
  * ``caricamento``        ``blmm.work_coords`` (mm: fixed frame rotation, centre, / L) and, for vB, ``load_raw``;
  * ``registrazione``      ``bp.enroll_model`` (similarity ICP + template NICP; vB: and the 4096-point sample);
  * ``coefficients``       vB: ``bp.fit_registered`` (variant A); std: ``bp.fit_points`` (jaw for FLAME only);
  * ``vB``                 ``bp.fit_loop`` with the frozen ``bp.LOOP`` (std: 0); failure as in ``bp_fit_e1`` / ``bp_fit``;
  * ``mappa_allineamento`` ``ma_fits.canonical`` on ONE mesh: full identity mesh on the 1,478 points (M0 + beta B
    of ``Space.linear``), ``Canon.to_F``, ``Canon.rigid_robust`` towards mu, S and pre-shape at size 1. ``rigid_robust``
    is per mesh (Umeyama, weighted median and Tukey weights per row): in a batch the already converged meshes only do
    further iterations below the tolerances (check below).
One-off, in the wall time but not per mesh (``avvio``): imports, contexts, ``mf.full_model`` and ``cn.sp.linear``.
Pairs, in the main process with one thread, in blocks as in ``ma_fits.canonical`` (``Canon.distances``): direct FR
of the aligned meshes and canonical composite S + k_can d_P (k_can from ``mm_agreement/fits/k.json``) on ALL pairs.
Wall: from process start to the two matrices. With N < 10,000 the pairs at 10^4 are MEASURED in blocks on repeated
rows (the cost does not depend on the values) and the projection to 10^4 is declared.
Checks (outside the timing): loop over isolated pairs (as in ``cc_ext.fit``) on ``N_LOOP`` random pairs, with its
projection to all pairs and the deviation from the block values; FR and composite per mesh against ``ma_fits.canonical``
on the same betas (first ``N_CHECK`` meshes). Output ``<out>/<set>_<model>_<variant>.json``: aggregate times only,
counts and checks (no per-mesh data: FaMoS stays in ``datasets/``).
"""
from __future__ import annotations

import time

T_START = time.perf_counter()

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import os  # noqa: E402
import socket  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
for _p in ("experiments/baselines_param", "experiments/retrieve_verify", "experiments/cost_comparison", "experiments/mm_agreement",
           "experiments/point_variants/dgcnn"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

N_PROJ, CORES = 10_000, 16
N_LOOP, N_CHECK, SEED = 100_000, 1_000, 1234
PHASES = ("caricamento", "registrazione", "coefficients", "vB", "mappa_allineamento")
BL_PARAMS = REPO / "experiments/runs/evidence/trainer_v3/factorized/calib_heldout_bl/params.json"   # bp_e2.BL_PARAMS
_G: dict = {}


def _one(task):
    """(phases in s, beta, canonical (a, z, S) or None, failure reason) of one mesh."""
    import blmm
    import bp
    import bp_fit_e1 as e1
    import run_facebench_remesh as rfr
    subject, topology, path, dom = task
    ctx, view, cn = _G["ctx"][dom], _G["view"][dom], _G["cn"]
    vb, free = _G["variant"] == "vb", _G["free"][dom]
    cfg = bp.LOOP[ctx["model"]]
    t = [time.perf_counter()]
    beta, can, why = np.full(ctx["k_id"], np.nan), None, ""
    try:
        X, _ = blmm.work_coords(view, "mm", path, _G["prm"])
        if vb:
            _, Fin = blmm.load_raw(path)
        t.append(time.perf_counter())
        seed = blmm.mesh_seed(subject, topology)
        Y, _ = bp.enroll_model(X, seed, ctx)
        if vb:
            Vin, Xs = X * ctx["L"], rfr.sample_pts(X, bp.N_POINTS, seed) * ctx["L"]
        t.append(time.perf_counter())
        f = bp.fit_registered(Y, ctx, free) if vb else bp.fit_points(Y, ctx)
        t.append(time.perf_counter())
        why = e1.failure(f)                                             # = the checks of bp_fit._one for std
        if why and vb:
            why = f"variant A failed: {why}"
        elif vb:
            f = bp.fit_loop(Vin, Fin, Xs, f, ctx, free, cfg["sigma"], cfg["tau"], cfg["iters"])
            why = e1.failure(f, loop=True)
        t.append(time.perf_counter())
        if not why:                                                     # ma_fits.canonical on one mesh
            beta = np.asarray(f["beta"], np.float64)
            P = _G["M0"] + np.einsum("k,kvd->vd", beta, _G["Bm"])
            a = cn.rigid_robust(cn.to_F(_G["dom"], P[None]))["a"]
            S = cn.centroid_size(a)
            can = (a[0], ((a - cn.centroid(a)[:, None]) / S[:, None, None])[0], float(S[0]))
    except Exception as exc:  # noqa: BLE001  (the mesh stays NaN, counted; the time spent stays)
        why = f"{type(exc).__name__}: {exc}"
    t += [time.perf_counter()] * (len(PHASES) + 1 - len(t))             # interrupted phase: up to here; the others 0 s
    return dict(zip(PHASES, np.diff(t).tolist())), beta, can, why


def block(cn, A, Z, S, k):
    """(FR, composite) (n, n) in blocks, as in ``ma_fits.canonical``."""
    Dfr, Dp = cn.distances(A), cn.distances(Z)
    return Dfr, np.sqrt((S[:, None] - S[None]) ** 2 + S[:, None] * S[None] * (k * Dp) ** 2)


def isolated(cn, A, Z, S, k, i, j):
    """(FR, composite) of the pairs (i, j) one at a time in Python (as in ``cc_ext.fit``) and the seconds."""
    fr, co = np.empty(len(i)), np.empty(len(i))
    t0 = time.perf_counter()
    for q, (x, y) in enumerate(zip(i, j)):
        fr[q] = np.sqrt(cn.W @ ((A[x] - A[y]) ** 2).sum(-1))
        dp = np.sqrt(cn.W @ ((Z[x] - Z[y]) ** 2).sum(-1))
        co[q] = np.sqrt((S[x] - S[y]) ** 2 + S[x] * S[y] * (k * dp) ** 2)
    return fr, co, time.perf_counter() - t0


def stats(v) -> dict:
    v = np.asarray(v, float)
    return {"n": int(len(v)), "somma": float(v.sum()), "media": float(v.mean()), "mediana": float(np.median(v)),
            "p90": float(np.percentile(v, 90)), "max": float(v.max())}


def maxabs(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    q = np.isfinite(x) & np.isfinite(y)
    return float(np.abs(x[q] - y[q]).max()) if q.any() else float("nan")


def setup_synth(a, m: str, prm: dict) -> tuple[list, dict]:
    """(tasks, {domain: (view, context, free expression)}) of the meshes staged by ``e2e.stage``."""
    import blmm
    import bp
    import e2e
    bl = json.loads(BL_PARAMS.read_text())["domains"]
    rows = e2e.items(a.work)
    doms = sorted({r["domain"] for r in rows})
    prm.update(domains={d: {"L": float(bl[d]["L"]), "cs_ref": float(bl[d]["cs_ref"])} for d in doms})
    out = {}
    with np.load(bp.OUT_ROOT / "calib_e2" / f"{m}.npz") as z:
        for d in doms:                                                  # as in bp_e2.run_heldout, region saved there
            blmm.VIEWS[f"e2e_{d}"] = {"dir": a.work / "in", "domain": d, "gt": None, "template_dir": None,
                                      "fb_root": None, "template_ref": None}
            out[d] = (f"e2e_{d}", bp.context(f"e2e_{d}", m, np.asarray(z[f"region_{d}"]), prm), False)
    tasks = [(*r["name"][:-4].split("_GTready_", 1), a.work / "in" / r["name"], r["domain"]) for r in rows]
    return tasks, out


def setup_famos(a, m: str, prm: dict) -> tuple[list, dict, np.ndarray]:
    import bp
    import rv_ext                                                       # puts experiments/external_famos_id on sys.path
    import ei
    view = ei.inject_view(rv_ext.S)
    it = ei.items(rv_ext.S)
    idx = np.linspace(0, len(it) - 1, min(a.n, len(it))).round().astype(int)
    with np.load(bp.out_dir("famos", m) / "fit.npz") as z:
        ctx = bp.context(view, m, np.asarray(z["region_vertices"]), prm)
    return [(*it[i][:3], "famos") for i in idx], {"famos": (view, ctx, view not in bp.NEUTRAL_VIEWS)}, idx


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", required=True, choices=("synth", "famos"))
    ap.add_argument("--model", required=True, choices=("gnm", "flame2023"))
    ap.add_argument("--variant", choices=("vb", "std"), default="vb")
    ap.add_argument("--work", type=Path, default=None, help="synth: e2e.stage folder (in/, items.json)")
    ap.add_argument("--n", type=int, default=150, help="famos: scans, equally spaced among the 150")
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args()
    if a.set == "famos" and a.variant != "vb":
        raise SystemExit("famos: vB only (the configuration of Tab. 2)")
    import bp  # noqa: F401  (puts experiments/baselines_mm on sys.path)
    import blmm
    import e2e                                                      # read only: stage, items, physical_cpus, _pin
    import ma_fits as mf                                            # puts v3_work/canonical_gt on sys.path
    import cgt
    m = a.model
    cpus = e2e.physical_cpus()
    if len(cpus) < CORES:
        raise SystemExit(f"{len(cpus)} physical cores in the job, {CORES} needed (--hint=nomultithread)")
    cpus = cpus[:CORES]
    meta = {"host": socket.gethostname(), "job": os.environ.get("SLURM_JOB_ID"), "set": a.set, "model": m,
            "variant": a.variant, "cpu": next(ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo")
                                              if ln.startswith("model name")),
            "cpu_fissate": cpus, "loadavg_inizio": os.getloadavg(), "inizio": time.strftime("%F %T")}
    # ------------------------------------------------ one-off (startup): contexts, map of the reference space
    prm = blmm.params()
    if a.set == "synth":
        tasks, views = setup_synth(a, m, prm)
    else:
        tasks, views, idx = setup_famos(a, m, prm)
    cn = cgt.Canon()
    fmod = mf.full_model(m)
    M0, Bm = cn.sp.linear(fmod["dom"], {"V": fmod["V"], "basis": fmod["B"]})
    kc = json.loads((mf.OUT / "k.json").read_text())[m]["k_canonica"]
    _G.update(prm=prm, cn=cn, M0=M0, Bm=Bm, dom=fmod["dom"], variant=a.variant,
              view={d: v[0] for d, v in views.items()}, ctx={d: v[1] for d, v in views.items()},
              free={d: v[2] for d, v in views.items()})
    t_avvio = time.perf_counter() - T_START
    # ------------------------------------------------ per mesh: 16 processes on physical cores
    q = mp.get_context("fork").Queue()
    for c in cpus:
        q.put(c)
    t0 = time.perf_counter()
    with mp.get_context("fork").Pool(CORES, initializer=e2e._pin, initargs=(q,)) as pool:
        res = pool.map(_one, tasks, chunksize=1)
    t_mesh = time.perf_counter() - t0
    ok = np.array([r[2] is not None for r in res])
    A = np.stack([r[2][0] for r in res if r[2] is not None])
    Z = np.stack([r[2][1] for r in res if r[2] is not None])
    S = np.array([r[2][2] for r in res if r[2] is not None])
    # ------------------------------------------------ all pairs, in blocks
    t1 = time.perf_counter()
    Dfr, Dc = block(cn, A, Z, S, kc)
    t_pairs = time.perf_counter() - t1
    wall = time.perf_counter() - T_START
    meta.update(loadavg_fine_misura=os.getloadavg(), fine_misura=time.strftime("%F %T"))
    n = len(A)
    core = np.array([sum(r[0].values()) for r in res])
    # ------------------------------------------------ outside the timing: pairs at 10^4 if N < 10^4, isolated loop, checks
    if len(tasks) < N_PROJ:
        rep = np.resize(np.arange(n), N_PROJ)                          # repeated rows: the cost does not depend on the values
        t2 = time.perf_counter()
        block(cn, A[rep], Z[rep], S[rep], kc)
        p10, p10_how = time.perf_counter() - t2, f"MEASURED in blocks on {N_PROJ} rows (the {n} repeated)"
    else:
        p10, p10_how = t_pairs, "MEASURED (N = 10,000)"
    P = n * (n - 1) // 2
    rng = np.random.default_rng(SEED)
    if P <= N_LOOP:
        i, j = np.triu_indices(n, 1)
    else:                                                               # random pairs with i < j
        i, j = rng.integers(n, size=(2, int(1.2 * N_LOOP)))
        keep = np.flatnonzero(i != j)[:N_LOOP]
        i, j = np.minimum(i, j)[keep], np.maximum(i, j)[keep]
    fr, co, t_loop = isolated(cn, A, Z, S, kc, i, j)
    loop = {"coppie": int(len(i)), "s": t_loop, "per_coppia_s": t_loop / len(i),
            "proiezione_tutte_le_coppie_10k_core_s": t_loop / len(i) * N_PROJ * (N_PROJ - 1) / 2,
            "fr_vs_blocco_max_abs": maxabs(fr, Dfr[i, j]), "comp_vs_blocco_max_abs": maxabs(co, Dc[i, j])}
    B = np.stack([r[1] for r in res])
    sub = np.flatnonzero(ok)[:N_CHECK]
    ref = mf.canonical(cn, fmod, B[sub], next(iter(_G["ctx"].values()))["used"], kc)
    loc = np.searchsorted(np.flatnonzero(ok), sub)
    ck = {"fr_vs_ma_fits_max_abs": maxabs(Dfr[np.ix_(loc, loc)], ref["fr"]),
          "comp_vs_ma_fits_max_abs": maxabs(Dc[np.ix_(loc, loc)], ref["comp"]), "mesh_controllate": int(len(sub)),
          "k_canonica": kc, "loop": bp.LOOP[m] if a.variant == "vb" else None,
          "regione_vertici": {d: int(len(c["used"])) for d, c in _G["ctx"].items()},
          "expression_libera": _G["free"], "ciclo_isolato": loop}
    if a.set == "famos":
        import ei
        import rv_ext
        with np.load(ei.DATA / rv_ext.S / "fits" / f"{m}.npz") as z:
            Bref = np.asarray(z["vb_beta"], np.float64)[idx]
        ck["beta_vs_rv_ext_max_abs"] = maxabs(B, Bref)
        ck["fallite_in_rv_ext"] = int((~np.isfinite(Bref).all(1)).sum())
    else:
        ck["lista"] = "e2e.stage: first DG_E2E_N _GTready_ meshes of GNM_DISTILL and ICT_SCALE in shard order"
        ck["n_per_dominio"] = {d: sum(1 for x in tasks if x[3] == d) for d in views}
    out = {"meta": meta, "n_mesh": len(tasks), "fallite": sorted(f"{x[0]}|{x[1]}: {r[3]}" for x, r in zip(tasks, res) if r[3]),
           "a_muro_s": wall, "avvio_s": t_avvio, "mesh_a_muro_s": t_mesh, "coppie_s": t_pairs, "coppie": int(P),
           "core_s_mesh": float(core.sum()), "core_h": float((core.sum() + t_avvio + t_pairs) / 3600),
           "fasi_s": {p: stats([r[0][p] for r in res]) for p in PHASES}, "per_mesh_s": stats(core),
           "proiezione_N1e4": {"a_muro_s": t_avvio + N_PROJ * core.mean() / CORES + p10, "coppie_s": p10,
                               "coppie_come": p10_how, "mesh_s": N_PROJ * core.mean() / CORES,
                               "formula": "startup + 10^4 x mean core-s per mesh / 16 + pairs at 10^4 (in blocks)"},
           "controlli": ck}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.set}_{m}_{a.variant}.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(f"[fit-e2e] {a.set} {m} {a.variant}: {len(tasks)} meshes, {len(out['fallite'])} failed; wall {wall:.1f} s "
          f"(startup {t_avvio:.1f}, meshes {t_mesh:.1f}, pairs {t_pairs:.2f}); per mesh mean {core.mean():.2f} s; "
          f"projection 10^4 {out['proiezione_N1e4']['a_muro_s'] / 60:.1f} min; checks {json.dumps(ck, default=str)}",
          flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Extended retrieve table ("Retrieve, then verify", k = 10): other shortlists next to FORMA-Open, each alone and
+ rigid ICP on its top-10, on FaMoS TEST (150 raw scans, the table of ``rv.py``) and Ava-256 (1,000 non-crop meshes,
that of ``rv_ava.py``). POST HOC, DESCRIPTIVE. FORMA-DGCNN on Ava: analysis NOT foreseen by
``experiments/point_variants/PREREG_dgcnn_ava.md``, additional.

    experiments/run.sh v3_work/trainer/eval_v3.py -- experiments/retrieve_verify/rv_ext.py dgcnn --seed 1234 --checkpoint <pth>
    experiments/competitors/gw_percettivi/gp_run.sh experiments/retrieve_verify/rv_ext.py perc --workers 32
    experiments/outlineB/run_o3d.sh experiments/retrieve_verify/rv_ext.py fits --workers 32
    v3_work/unified_gt/run.sh experiments/retrieve_verify/rv_ext.py eval
    (rv_ext.sbatch, RX_STEP = dgcnn | perc | fits | eval)

Protocol of rv / rv_ava unchanged: shortlist order, hybrid and retrieval of ``rv.enc_order`` / ``rv.hybrid`` /
``ei.retrieval``; verifier = ICP + Chamfer in mm of those tables; per-subject replicates (FaMoS: 15 subjects, seed
1234; Ava: 200, seed of the experiment), 95% percentile CI; registrations = distinct unordered pairs (query, top-k) out
of the total. Non-finite shortlist distance = +inf (``ei.load_columns``).

Shortlists (readings with the size kept, like FORMA-Open d_F cal.):
  * ``open``: FORMA-Open d_F cal., the matrices of ``rv.load`` / ``rv_ava.load`` (check: published rows);
  * ``dgcnn_s<seed>``: FORMA-DGCNN Compact (1234 primary, 2345, 3456), d_F cal. with the c of the seed
    (``backbone_ablation/compact/calib``). Ava: embeddings of ``posthoc/dgcnn/ava/embed``. FaMoS: NEW latents on the 150
    patches (step ``dgcnn``: the ``ei.embed`` chain on CPU, native sampling as in ``point_variants/dgcnn/
    famos.sbatch``, operators of ei; check on the 15 gallery scans against the latents of the matrix);
  * ``gnm``, ``flame2023``: variant-B fit, canonical reading S + k d_P (``ma_fits.canonical``, k recalibrated from
    ``posthoc/mm_agreement/fits/k.json``). Ava: vb_beta of the experiment's ``fit_e1.npz``. FaMoS: NEW fits of the 150
    patches (step ``fits``: ``bp_fit_e1.inputs``, ``bp.fit_registered``, ``bp.fit_loop`` with the values of ``bp.LOOP``,
    ``bp_fit_e1.failure``; region of the famos domain from ``fit.npz``; FREE expression because the scans are
    expressive; check: the 15 gallery scans redone with the same function against ``famos/<m>/fit_e1.npz``);
  * ``dinov2``, ``lpips``: depth variant (the declared one), fr reading (render in mm). Ava: the experiment's matrices
    (``ava256_conf/desc/gp``, read-only). FaMoS: NEW ``gp_percettivi.run_view`` on the patches (spec of ei, only
    DINOv2 / LPIPS and depth; check: the 15 gallery scans redone against ``competitors_new``).

Cost at N = 10,000, wall-clock with 16 cores + 1 V100: shortlist alone = FORMA MEASURED end-to-end
(``cost_comparison_ext/e2e_synth/e2e_measured.csv``; FORMA-Open = the row of FORMA-DN Compact, same architecture;
DGCNN: the s1234 measurement for all seeds) or PROJECTION from ``scala_ext.csv`` (DINOv2, LPIPS; fits on neutral meshes);
fits on expressive scans: projection from ``retrieve_ext/timing_fit/timing_<m>.json`` (FaMoS, free expression,
protocol of scala_ext; the fit rows carry both times); + ICP = shortlist +
N ICP loads + k N registrations (upper bound, formula of ``rv.costs``) with the mean times of
``cost_comparison_ext/sintesi.csv`` (``icp_anchor``) / 16 cores; ICP on all pairs = ``icp_anchor`` row of
``scala_ext.csv`` (projection validated in ``e2e_measured.csv``). Mixed measurements and projections: declared.

Outputs: ``experiments/runs/evidence/posthoc/retrieve_ext/`` (``metrics.csv`` with ``fonte``, ``checks.json``, ``results.md``,
``controls/``) and the LaTeX rows ``paper/drafts/latex_20261027/retrieve_ext.tex``. Data derived from FaMoS (latents,
fits, renders) in ``datasets/FAMOS/external_id/eval/{emb,fits,gp,gp_work}`` (outside git).
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[1]
for _p in (THIS, REPO / "experiments/external_famos_id", REPO / "v3_work/trainer/tools", REPO / "experiments/baselines_param",
           REPO / "experiments/mm_agreement"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ei  # noqa: E402  (read-only: items, pairs, retrieval, DATA)

S = "eval"
EV = REPO / "experiments/runs/evidence"
OUT = EV / "posthoc" / "retrieve_ext"
CALIB = EV / "backbone_ablation" / "compact" / "calib"
DG_AVA = EV / "posthoc" / "dgcnn" / "ava" / "embed"
CCX = EV / "cost_comparison_ext"
KJSON = EV / "posthoc" / "mm_agreement" / "fits" / "k.json"
TIMING = OUT / "timing_fit"                # fits on FaMoS (free expression), timer of tf.py (job <job>)
AVA_GP = REPO / "experiments/runs/ava256_conf/desc/gp"
TEX = REPO / "paper/drafts/latex_20261027/retrieve_ext.tex"
SEEDS = (1234, 2345, 3456)
FITS = ("gnm", "flame2023")
PERC = ("dinov2", "lpips")
VAR = "depth"
ICP = "icp"
K = 10
N_COST, CORES = 10_000, 16
SHORT = {"open": "FORMA-Open", **{f"dgcnn_s{s}": f"FORMA-DGCNN s{s}" for s in SEEDS}, "gnm": "GNM fit",
         "flame2023": "FLAME 2023 fit", "dinov2": "DINOv2 (depth)", "lpips": "LPIPS (depth)"}
# cost of the shortlist alone: (file, row) of e2e_measured.csv (metodo) or scala_ext.csv (method, N = N_COST)
COST = {"open": ("e2e", "forma_dn_gpu_bk32"), **{f"dgcnn_s{s}": ("e2e", "forma_dgcnn") for s in SEEDS},
        "gnm": ("scala", "gnm_fit"), "flame2023": ("scala", "flame_fit"), "dinov2": ("scala", "dinov2"),
        "lpips": ("scala", "lpips")}
_C: dict = {}


def rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(REPO))


def dgcnn_calib(seed: int) -> tuple[Path, float]:
    cal = json.loads((CALIB / f"factorizeddgcnnpurenative_s{seed}" / "calib.json").read_text())
    return Path(cal["checkpoint"]), float(cal["c_median"])


def write_json(path: Path, obj) -> None:
    ei.atomic_json(path, {**obj, **ei.stamp()})


# ------------------------------------------------------------------------------------------ DGCNN on FaMoS

def step_dgcnn(a) -> None:
    """[s, u] latents of FORMA-DGCNN (one seed) on the 150 patches, on CPU, with the ``ei.embed`` chain; check on the
    15 gallery scans of FaMoS TEST against the latents of ``point_variants/dgcnn/famos.sbatch``."""
    import torch
    from types import SimpleNamespace
    sys.path.insert(0, str(REPO / "experiments/recon"))
    from ws3b_latent import build_v1_model, encode
    ck, c = dgcnn_calib(a.seed)
    if Path(a.checkpoint).resolve() != ck.resolve():
        raise SystemExit(f"dgcnn: checkpoint differs from the one of the calibration of seed {a.seed}")
    torch.set_num_threads(int(os.environ.get("RX_THREADS", "1")))
    dev = torch.device("cpu")
    model = build_v1_model(ck, "", dev)
    name = f"dgcnn_s{a.seed}"
    cache = SimpleNamespace(out_root=ei.DATA / S / "emb", metric=f"latent_{name}", overwrite=True)
    names = [p.stem for _, _, p in ei.items(S)]
    z = encode(model, S, ei.DATA / S / "ops", names, dev, cache)
    Z = np.stack([z[n] for n in names]).astype(np.float64)
    if Z.shape[1] != 257:
        raise SystemExit("the [s, u] latents are needed: FORMA_V3_FACTORIZED_OUT=full")
    gal = [r["name"] for r in ei.fc_manifest() if r["kind"] == "scan" and r["role"] == "gallery"]
    zc = encode(model, "check", ei.DATA / "check" / "ops", gal, dev, cache)
    tag = "v3factorizeddgcnnpurenative" + ("" if a.seed == 1234 else f"s{a.seed}") + "e072full"
    ref = ei.fc.OUT_ROOT / "eval" / "embeddings" / f"latent_{tag}_test_view.npz"
    with np.load(ref) as r:
        md = ei.maxdiff(np.stack([zc[n] for n in gal]), np.stack([r[n] for n in gal]))
    ei.atomic_savez(ei.DATA / S / "emb" / f"{name}.npz", Z=Z, names=np.asarray(names))
    ctl = {"seme": a.seed, "checkpoint": rel(ck), "c": c, "Z_finiti": bool(np.isfinite(Z).all()),
           "Z_galleria_famos_vs_matrice": md, "riferimento": rel(ref), "tol_Z": ei.TOL["Z"],
           "ok": bool(md["max_abs"] <= ei.TOL["Z"]), "threads": torch.get_num_threads()}
    write_json(OUT / "controls" / f"{name}.json", ctl)
    print(f"[rv-ext] dgcnn s{a.seed}: {Z.shape}, check {json.dumps(ctl)}", flush=True)


# ------------------------------------------------------------------------------------------ perceptual on FaMoS

def step_perc(a) -> None:
    """DINOv2 and LPIPS (depth) on the patches with ``gp_percettivi.run_view`` (outputs in ``<DATA>/eval/gp``), then the
    15 gallery scans of FaMoS TEST with the same chain against the matrices of ``competitors_new``."""
    sys.path.insert(0, str(ei.GP))
    import gp_common as gc
    import gp_percettivi as gpp
    ref_out = gc.OUT
    gc.OUT, gc.WORK = ei.DATA / S / "gp", ei.DATA / S / "gp_work"      # never inside competitors_new
    gpp.EMBED, gpp.VARIANTS = ("dinov2",), (VAR,)
    t0 = time.time()
    gpp.run_view(ei.VNAME[S], ei.spec_path(S), a.workers, "cpu")
    gpp.run_view("famos", None, a.workers, "cpu")
    ctl = {"secondi": time.time() - t0}
    for m in PERC:
        new = gc.read_view(m, VAR, "famos")
        with np.load(ref_out / m / VAR / "famos.npz") as z:
            old = {k: np.asarray(z[k]) for k in ("subjects", "D_fr", "D_sr")}
        ctl[m] = {"soggetti_equal": bool(np.array_equal(new["subjects"], old["subjects"])),
                  **{f"D_{x}_galleria_famos_vs_competitors_new": ei.maxdiff(new[f"D_{x}"], old[f"D_{x}"])
                     for x in gc.MODES}, "riferimento": rel(ref_out / m / VAR / "famos.npz")}
    write_json(OUT / "controls" / "perc.json", ctl)
    print(f"[rv-ext] perc: {json.dumps(ctl)}", flush=True)


# ------------------------------------------------------------------------------------------ fits on FaMoS

def _fit(task):
    """Variant B of one mesh (as ``bp_fit_e1._one``, without the surface diagnostics): (beta, RMS, reason, s)."""
    import bp
    import bp_fit_e1 as e1
    subject, topology, path = task
    ctx, view = _C["ctx"], _C["view"]
    free = view not in bp.NEUTRAL_VIEWS
    cfg = bp.LOOP[ctx["model"]]
    t0 = time.perf_counter()
    beta, rms, fail = np.full(ctx["k_id"], np.nan), np.nan, ""
    try:
        Vin, Fin, Xs, Y, _ = e1.inputs(view, subject, topology, path, ctx)
        fa = bp.fit_registered(Y, ctx, free)
        fail = e1.failure(fa)
        if fail:
            fail = f"variant A failed: {fail}"
        else:
            fb = bp.fit_loop(Vin, Fin, Xs, fa, ctx, free, cfg["sigma"], cfg["tau"], cfg["iters"])
            fail = e1.failure(fb, loop=True)
            if not fail:
                beta, rms = np.asarray(fb["beta"], np.float64), float(fb["rms"])
    except Exception as exc:  # noqa: BLE001  (the mesh stays NaN, counted)
        fail = f"{type(exc).__name__}: {exc}"
    return beta, rms, fail, time.perf_counter() - t0


def step_fits(a) -> None:
    """B fits of GNM and FLAME 2023 on the 150 patches (view of ``ei.inject_view``, region of the famos domain) and, as a
    check, on the 15 gallery scans against ``fit_e1.npz`` of the famos view."""
    import blmm
    import bp
    import bp_fit_e1 as e1
    view = ei.inject_view(S)
    prm = blmm.params()
    e1._C["prm"] = prm                                    # e1.inputs reads _C["prm"] (fork: inherited)
    it = ei.items(S)
    for m in bp.MODELS:
        t0 = time.time()
        with np.load(bp.out_dir("famos", m) / "fit.npz") as z:
            reg = np.asarray(z["region_vertices"])
        with np.load(bp.out_dir("famos", m) / "fit_e1.npz") as z:
            ref = {(str(s), str(t)): np.asarray(b) for s, t, b in zip(z["subjects"], z["topologies"], z["vb_beta"])}
        res = {}
        for v, items in ((view, it), ("famos", bp.meshes("famos"))):
            _C.update(view=v, ctx=bp.context(v, m, reg, prm))
            with mp.get_context("fork").Pool(a.workers) as pool:
                res[v] = pool.map(_fit, items, chunksize=1)
        B = np.stack([r[0] for r in res[view]])
        failed = [f"{s}|{t}|{r[2]}" for (s, t, _), r in zip(it, res[view]) if r[2]]
        blmm.atomic_savez(ei.DATA / S / "fits" / f"{m}.npz", names=np.asarray([p.stem for _, _, p in it]),
                          subjects=np.asarray([s for s, _, _ in it]), topologies=np.asarray([t for _, t, _ in it]),
                          vb_beta=B, rms_mm=np.asarray([r[1] for r in res[view]]),
                          seconds=np.asarray([r[3] for r in res[view]]), failed=np.asarray(failed, dtype="U300"),
                          region_vertices=reg, free_expr=view not in bp.NEUTRAL_VIEWS, loop=json.dumps(bp.LOOP[m]))
        Bg = np.stack([r[0] for r in res["famos"]])
        Br = np.stack([ref[(s, t)] for s, t, _ in bp.meshes("famos")])
        both = np.isfinite(Bg).all(1) & np.isfinite(Br).all(1)
        ctl = {"modello": m, "mesh": len(it), "fallite": len(failed), "motivi": failed,
               "expression_libera": view not in bp.NEUTRAL_VIEWS, "loop": bp.LOOP[m], "regione_vertici": int(len(reg)),
               "rms_mm_mediana": float(np.nanmedian([r[1] for r in res[view]])),
               "s_per_mesh_mediana": float(np.median([r[3] for r in res[view]])),
               "galleria_famos": {"mesh": len(Bg), "finite_entrambe": int(both.sum()),
                                  "fallite_qui": int((~np.isfinite(Bg).all(1)).sum()),
                                  "fallite_in_fit_e1": int((~np.isfinite(Br).all(1)).sum()),
                                  "vb_beta_max_abs": float(np.abs(Bg[both] - Br[both]).max()) if both.any() else None,
                                  "riferimento": rel(bp.out_dir("famos", m) / "fit_e1.npz")},
               "secondi": time.time() - t0}
        write_json(OUT / "controls" / f"fits_{m}.json", ctl)
        print(f"[rv-ext] fits {m}: {json.dumps({k: v for k, v in ctl.items() if k != 'motivi'})}", flush=True)


# ------------------------------------------------------------------------------------------ columns

def sym(d: np.ndarray, iu: np.ndarray, ju: np.ndarray, n: int) -> np.ndarray:
    M = np.zeros((n, n))
    M[iu, ju] = M[ju, iu] = d
    return M


def canonical(cn, m: str, beta: np.ndarray, used: np.ndarray, kc: dict) -> tuple[np.ndarray, dict]:
    import ma_fits as mf
    can = mf.canonical(cn, mf.full_model(m), beta, used, kc[m]["k_canonica"])
    return can["comp"], {**can["ctrl"], "k_canonica": kc[m]["k_canonica"], "mesh_senza_fit": int((~np.isfinite(beta).all(1)).sum())}


def famos_columns(cn, kc: dict) -> tuple[dict, np.ndarray, dict, dict]:
    import rv
    import fact_paired as fp
    D0, subj, failed = rv.load()
    it = ei.items(S)
    names = [p.stem for _, _, p in it]
    n = len(names)
    iu, ju = ei.pairs(n)
    D = {ICP: D0["icp|mm"], "open": D0["massive_open|form_cal"]}
    src = {ICP: "datasets/FAMOS/external_id/eval/dist/icp.npz D_mm (rv.load)",
           "open": "datasets/FAMOS/external_id/eval/dist/massive_open.npz D_form_cal (rv.load)"}
    ck = {"rv_load_non_finite": failed}
    for sd in SEEDS:
        p = ei.DATA / S / "emb" / f"dgcnn_s{sd}.npz"
        with np.load(p) as z:
            if list(z["names"].astype(str)) != names:
                raise SystemExit(f"{p}: latents with different meshes")
            Z = np.asarray(z["Z"], np.float64)
        ckp, c = dgcnn_calib(sd)
        D[f"dgcnn_s{sd}"] = sym(fp.distances(Z, iu, ju, ckp, (c, c))["form_cal"], iu, ju, n)
        src[f"dgcnn_s{sd}"] = f"datasets/FAMOS/external_id/eval/emb/dgcnn_s{sd}.npz; fact_paired.distances form_cal c={c:.4f}"
    for m in FITS:
        p = ei.DATA / S / "fits" / f"{m}.npz"
        with np.load(p) as z:
            if list(z["names"].astype(str)) != names:
                raise SystemExit(f"{p}: fits with different meshes")
            beta, used = np.asarray(z["vb_beta"], np.float64), np.asarray(z["region_vertices"])
        D[m], ck[f"canonica|famos|{m}"] = canonical(cn, m, beta, used, kc)
        src[m] = f"datasets/FAMOS/external_id/eval/fits/{m}.npz vb_beta; ma_fits.canonical comp, k={kc[m]['k_canonica']:.4f}"
    for m in PERC:
        p = ei.DATA / S / "gp" / m / VAR / f"{ei.VNAME[S]}.npz"
        with np.load(p) as z:
            if [(str(x), str(t)) for x, t in zip(z["subjects"], z["topologies"])] != [(x, t) for x, t, _ in it]:
                raise SystemExit(f"{p}: meshes differ from the selection")
            D[m] = np.asarray(z["D_fr"], np.float64)
        src[m] = f"datasets/FAMOS/external_id/eval/gp/{m}/{VAR}/{ei.VNAME[S]}.npz D_fr (gp_percettivi.run_view)"
    return D, subj, src, ck


def ava_columns(cn, kc: dict) -> tuple[dict, np.ndarray, dict, dict, int]:
    import rv_ava
    import fact_paired as fp
    import fm_eval as fm
    import bp
    import bp_paired_e2 as bpe2
    s = rv_ava.acc.load(rv_ava.SPEC)
    D0, subj, dsrc, ck0 = rv_ava.load(s)
    subjects = sorted(s["subjects"])
    keys = [(x, t) for x in subjects for t in rv_ava.NOCROP]               # the order of rv_ava.load
    idx = fm.be.zes.Index(subjects)
    pos = np.asarray([idx.pos[k] for k in keys])
    n = len(keys)
    iu, ju = np.triu_indices(n, 1)
    D = {ICP: D0[rv_ava.ICP], "open": D0["open|form_cal"]}
    src = {ICP: dsrc[rv_ava.ICP], "open": dsrc["open|form_cal"]}
    ck = {"rv_ava_load": ck0}
    for sd in SEEDS:
        col = f"factorizeddgcnnpurenative_s{sd}"
        e = json.loads((DG_AVA / col / "embed.json").read_text())
        ckp, c = dgcnn_calib(sd)
        Z, ck_emb = rv_ava.ce.embeddings(Path(e["npz"]), idx)
        if ck_emb.resolve() != ckp.resolve():
            raise SystemExit(f"{col}: embeddings with checkpoint {ck_emb}, expected {ckp}")
        Z = Z[pos]
        ck[f"dgcnn_s{sd}|ava_mesh_Z_non_finiti"] = int((~np.isfinite(Z).all(1)).sum())
        D[f"dgcnn_s{sd}"] = sym(fp.distances(Z, iu, ju, ckp, (c, c))["form_cal"], iu, ju, n)
        src[f"dgcnn_s{sd}"] = f"{rel(Path(e['npz']))}; fact_paired.distances form_cal c={c:.4f}"
    name = bp.register_spec(s["_path"])
    import ma_fits as mf
    for m in FITS:
        beta = mf.betas(name, m, keys)
        D[m], ck[f"canonica|ava|{m}"] = canonical(cn, m, beta, bpe2.fit_context(name, m)["used"], kc)
        src[m] = f"{rel(bp.out_dir(name, m) / 'fit_e1.npz')} vb_beta; ma_fits.canonical comp, k={kc[m]['k_canonica']:.4f}"
    for m in PERC:
        p = AVA_GP / m / VAR / "ava256.npz"
        with np.load(p) as z:
            where = {(str(x), str(t)): k for k, (x, t) in enumerate(zip(z["subjects"], z["topologies"]))}
            q = np.asarray([where[k] for k in keys])
            D[m] = np.asarray(z["D_fr"], np.float64)[np.ix_(q, q)]
        src[m] = f"{rel(p)} D_fr"
    return D, subj, src, ck, int(s["boot_seed"])


# ------------------------------------------------------------------------------------------ metrics and costs

def metrics(ds: str, D: dict, subj: np.ndarray, seed: int, src: dict, ck: dict) -> tuple[dict, dict]:
    """{(dataset, shortlist, role, metric): replicates (1 + N_BOOT) or (1,)}; role = solo | ibrido | icp."""
    import famos_eval as fe
    import rv
    n, ns = len(subj), len(set(subj))
    counts = np.concatenate([np.ones((1, ns), np.int64), fe.bootstrap_counts(ns, ei.N_BOOT, seed)])
    wq = counts[:, subj].astype(np.float64)

    def W(x):
        return (wq @ x) / wq.sum(1)

    for k in D:
        D[k] = np.where(np.isfinite(D[k]), D[k], np.inf)
        np.fill_diagonal(D[k], 0.0)
        ck[f"non_finite_fuori_diagonale|{ds}|{k}"] = int(np.isinf(D[k]).sum())
    if ck[f"non_finite_fuori_diagonale|{ds}|{ICP}"]:
        raise SystemExit(f"{ds}: non-finite ICP (rv.hybrid needs a finite verifier)")
    P_ALL = n * (n - 1) // 2
    R, F = {}, {}
    r1i, api = ei.retrieval(D[ICP], subj)
    R[(ds, ICP, "icp", "rank1")], R[(ds, ICP, "icp", "mAP")] = W(r1i), W(api)
    F[(ds, ICP, "icp")] = f"{src[ICP]}; ei.retrieval"
    for key in SHORT:
        r1, ap = ei.retrieval(D[key], subj)
        order = rv.enc_order(D[key])
        r1h, aph = ei.retrieval(rv.hybrid(order, D[ICP], K), subj)
        r11, _ = ei.retrieval(rv.hybrid(order, D[ICP], 1), subj)
        ck[f"k1_uguale_alla_shortlist|{ds}|{key}"] = float(np.abs(r11 - r1).max())
        q = np.repeat(np.arange(n), K)
        top = order[:, :K].ravel()
        npair = len(np.unique(np.minimum(q, top) * n + np.maximum(q, top)))
        for role, x1, xa in (("solo", r1, ap), ("ibrido", r1h, aph)):
            R[(ds, key, role, "rank1")], R[(ds, key, role, "mAP")] = W(x1), W(xa)
            R[(ds, key, role, "delta_rank1_vs_icp")] = W(x1) - R[(ds, ICP, "icp", "rank1")]
            R[(ds, key, role, "delta_mAP_vs_icp")] = W(xa) - R[(ds, ICP, "icp", "mAP")]
        R[(ds, key, "ibrido", "coppie")] = np.full(1, float(npair))
        R[(ds, key, "ibrido", "fraction_coppie")] = np.full(1, npair / P_ALL)
        F[(ds, key, "solo")] = f"{src[key]}; ei.retrieval"
        F[(ds, key, "ibrido")] = f"top-{K}: {src[key]}; re-ranking: {src[ICP]}; rv.enc_order + rv.hybrid + ei.retrieval; distinct pairs out of {P_ALL}"
    return R, F


def costs() -> tuple[dict, float, dict, dict]:
    """Wall-clock seconds at N_COST: shortlist alone, + ICP (k N), ICP on all pairs; sources; checks."""
    def rows(p):
        with open(p, newline="") as fh:
            return list(enumerate(csv.DictReader(fh), 2))

    e2e, sc, syn = rows(CCX / "e2e_synth" / "e2e_measured.csv"), rows(CCX / "scala_ext.csv"), rows(CCX / "sintesi.csv")

    def one(rs, path, **kw):
        hit = [(i, r) for i, r in rs if all(r[k] == v for k, v in kw.items())]
        if len(hit) != 1:
            raise SystemExit(f"{path}: {len(hit)} rows for {kw}")
        return hit[0][1], f"{rel(path)}:{hit[0][0]}"

    def mean(lv):
        r, s = one(syn, CCX / "sintesi.csv", method="icp_anchor", level=lv, phase="totale_cpu", group="tutti")
        g = [r2 for _, r2 in syn if (r2["method"], r2["level"], r2["phase"], r2["group"]) == ("icp_anchor", lv, "totale_gpu", "tutti")]
        return float(r["mean"]), (float(g[0]["mean"]) if g else 0.0), s

    N = N_COST
    im_c, im_g, im_s = mean("mesh")
    ip_c, ip_g, ip_s = mean("coppia")
    full, full_s = one(sc, CCX / "scala_ext.csv", N=str(N), method="icp_anchor")
    full_cpu = N * im_c + N * (N - 1) / 2 * ip_c
    ck = {"icp_completo_ricomposto_vs_scala_ext_rel": abs(full_cpu - float(full["cpu_core_s"])) / full_cpu,
          "icp_s_per_mesh": im_c, "icp_s_per_coppia": ip_c}
    if ck["icp_completo_ricomposto_vs_scala_ext_rel"] > 1e-9:
        raise SystemExit(f"recomposed full ICP {full_cpu} vs scala_ext {full['cpu_core_s']}")
    verify = (N * im_c + K * N * ip_c) / CORES + N * im_g + K * N * ip_g    # upper bound: k N registrations
    T = {ICP: float(full["wall_s_16core_1gpu"])}
    src = {ICP: f"{full_s} wall_s_16core_1gpu (projection)",
           "verifica": f"N x {im_s} + {K} N x {ip_s} (means), / {CORES} cores"}
    for key, (f, m) in COST.items():
        if f == "e2e":
            r, s = one(e2e, CCX / "e2e_synth" / "e2e_measured.csv", metodo=m, N=str(N))
            T[key], src[key] = float(r["a_muro_s"]), f"{s} a_muro_s (MEASURED, job {r['job']})"
        else:
            r, s = one(sc, CCX / "scala_ext.csv", N=str(N), method=m)
            T[key], src[key] = float(r["wall_s_16core_1gpu"]), f"{s} wall_s_16core_1gpu (projection)"
    # fits: two times. <m> = neutral meshes (scala_ext, HIFI3D); <m>|espressive = FaMoS scans with free expression
    for m in FITS:
        p = TIMING / f"timing_{m}.json"
        tj = json.loads(p.read_text())
        T[f"{m}|espressive"] = float(tj["proiezione_N1e4"]["famos_mean"]["wall_s_16core"])
        src[f"{m}|espressive"] = (f"{rel(p)} proiezione_N1e4.famos_mean.wall_s_16core (projection from the mean over "
                                  f"{tj['famos_summary']['total']['n']} FaMoS scans, free expression, protocol of "
                                  f"scala_ext, job {tj['meta']['job']} on {tj['meta']['host']})")
        src[m] += " (neutral meshes, HIFI3D)"
    ck["verifica_s"] = verify
    return T, verify, src, ck


def wall(s: float) -> str:  # as make_supp_20261027.wall
    if s < 60:
        return "%.1f\\,s" % s
    if s < 3600:
        return "%.1f\\,min" % (s / 60)
    if s < 86400 * 2:
        return "%.1f\\,h" % (s / 3600)
    return "%.1f\\,d" % (s / 86400)


def step_eval(_a) -> None:
    import ma_fits  # noqa: F401  (puts v3_work/canonical_gt on the path)
    import cgt
    t0 = time.time()
    kc = json.loads(KJSON.read_text())
    cn = cgt.Canon()
    ck: dict = {}
    R, F = {}, {}
    Df, sf, srcf, ckf = famos_columns(cn, kc)
    ck.update(ckf)
    r, f = metrics("famos", Df, sf, ei.BOOT_SEED, srcf, ck)
    R.update(r), F.update(f)
    del Df
    Da, sa, srca, cka, seed_ava = ava_columns(cn, kc)
    ck.update(cka)
    r, f = metrics("ava", Da, sa, seed_ava, srca, ck)
    R.update(r), F.update(f)
    del Da
    for name in ("dgcnn_s1234", "dgcnn_s2345", "dgcnn_s3456", "perc", "fits_gnm", "fits_flame2023"):
        ck[f"controllo_{name}"] = json.loads((OUT / "controls" / f"{name}.json").read_text())
    ck["reproduction"] = reproduce(R)
    T, verify, csrc, ck["cost"] = costs()
    rows = []
    for (ds, key, role, met), x in R.items():
        boot = len(x) > 1
        lo, hi = (float(v) for v in np.percentile(x[1:], [2.5, 97.5])) if boot else ("", "")
        rows.append({"dataset": ds, "shortlist": key, "metodo": SHORT.get(key, "ICP + Chamfer in mm, all pairs"),
                     "ruolo": role, "k": K if role == "ibrido" else "-", "metrica": met, "valore": float(x[0]),
                     "ic_lo": lo, "ic_hi": hi, "replicates": ei.N_BOOT if boot else "",
                     "seme": (ei.BOOT_SEED if ds == "famos" else seed_ava) if boot else "", "fonte": F[(ds, key, role)]})
    for key in [ICP] + list(SHORT) + [f"{m}|espressive" for m in FITS]:
        alone = T[key]
        cells = [("icp", alone)] if key == ICP else [("solo", alone), ("ibrido", alone + verify)]
        m0 = key.split("|")[0]
        lab = SHORT.get(m0, "ICP + Chamfer in mm, all pairs") + (
            (", expressive scans" if "|" in key else ", neutral meshes") if m0 in FITS else "")
        for role, t in cells:
            for met, v in (("muro_s", t), ("icp_all_pairs_on_this", T[ICP] / t)):
                rows.append({"dataset": f"cost_N{N_COST}", "shortlist": key, "metodo": lab, "ruolo": role,
                             "k": K if role == "ibrido" else "-", "metrica": met, "valore": v, "ic_lo": "", "ic_hi": "",
                             "replicates": "", "seme": "",
                             "fonte": csrc[key] + (f" + {csrc['verifica']}" if role == "ibrido" else "")})
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ck.update(ei.stamp(), seconds=time.time() - t0)
    ei.atomic_json(OUT / "checks.json", ck)
    write_results(rows, ck)
    write_tex(rows)
    print(f"[rv-ext] {len(rows)} rows, {time.time() - t0:.0f}s; reproduction {json.dumps(ck['reproduction'])}",
          flush=True)


def reproduce(R: dict) -> dict:
    """FORMA-Open and ICP against the already published rows of rv (FaMoS) and rv_ava (Ava): max |value, CI|."""
    out = {}
    for ds, path, col, ver, cpair in (("famos", EV / "retrieve_verify" / "metrics.csv", "massive_open|form_cal",
                                       "ICP + Chamfer in mm", ("coppie_distinte", "fraction_coppie_distinte")),
                                      ("ava", EV / "retrieve_verify" / "ava_gallery" / "metrics.csv", "open|form_cal",
                                       "ICP + Chamfer in mm", ("cost", "fraction_coppie"))):
        with open(path, newline="") as fh:
            pub = {(r["tipo"], r["colonna"], r["verifier"], r["k"], r["metrica"]): (i, r)
                   for i, r in enumerate(csv.DictReader(fh), 2)}
        cells = [(("solo", "icp|mm", "-", "-", "rank1"), (ds, ICP, "icp", "rank1")),
                 (("solo", "icp|mm", "-", "-", "mAP"), (ds, ICP, "icp", "mAP")),
                 (("solo", col, "-", "-", "rank1"), (ds, "open", "solo", "rank1")),
                 (("solo", col, "-", "-", "mAP"), (ds, "open", "solo", "mAP")),
                 (("ibrido", col, ver, str(K), "rank1"), (ds, "open", "ibrido", "rank1")),
                 ((cpair[0], col, "-" if ds == "famos" else ver, str(K), cpair[1]), (ds, "open", "ibrido", "fraction_coppie"))]
        if ds == "famos":
            cells.append((("ibrido", col, ver, str(K), "mAP"), (ds, "open", "ibrido", "mAP")))
        for pk, rk in cells:
            i, r = pub[pk]
            x = R[rk]
            d = abs(x[0] - float(r["valore"]))
            if len(x) > 1 and r["ic_lo"] != "":
                lo, hi = np.percentile(x[1:], [2.5, 97.5])
                d = max(d, abs(lo - float(r["ic_lo"])), abs(hi - float(r["ic_hi"])))
            out["|".join(rk[1:])+f"|{ds}"] = {"fonte": f"{rel(path)}:{i}", "valore": float(r["valore"]), "max_abs": float(d)}
    return out


# ------------------------------------------------------------------------------------------ outputs

def write_results(rows: list, ck: dict) -> None:
    line = {(r["dataset"], r["shortlist"], r["ruolo"], r["metrica"]): (i, r) for i, r in enumerate(rows, 2)}

    def c(ds, key, role, met, fmt="{:.3f}", sign=False):
        i, r = line[(ds, key, role, met)]
        f = "{:+.3f}" if sign else fmt
        ci = f" [{f.format(r['ic_lo'])}, {f.format(r['ic_hi'])}]" if r["ic_lo"] != "" else ""
        return f"{f.format(r['valore'])}{ci} (metrics.csv:{i})"

    tc = f"cost_N{N_COST}"
    L = ["# Retrieve, then verify with other shortlists (k = 10): FaMoS TEST and Ava-256", "",
         "Generated by `experiments/retrieve_verify/rv_ext.py` (definitions in the docstring). POST HOC, DESCRIPTIVE. FORMA-DGCNN on "
         "Ava-256: analysis NOT foreseen by `PREREG_dgcnn_ava.md`, additional and descriptive. Every number carries its row in "
         "`metrics.csv`; the `fonte` column says from which distances or times.", "",
         f"FaMoS: 150 scans, 15 subjects, gallery = the other 149; Ava-256: 1,000 non-crop meshes, 200 subjects, gallery "
         f"= the other 999. value [95% CI], {ei.N_BOOT} per-subject replicates. Hybrid (ibrido) = top-{K} of the shortlist "
         "re-ranked by rigid ICP + Chamfer in mm. Paired deltas against ICP on all pairs, same replicates.", "",
         "| shortlist | role | rank-1 FaMoS | delta vs ICP | mAP FaMoS | rank-1 Ava | delta vs ICP | mAP Ava | pairs FaMoS | pairs Ava | wall-clock N = 10^4 | ICP all / this |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|",
         f"| ICP + Chamfer in mm | all pairs | {c('famos', ICP, 'icp', 'rank1')} | - | {c('famos', ICP, 'icp', 'mAP')} | "
         f"{c('ava', ICP, 'icp', 'rank1')} | - | {c('ava', ICP, 'icp', 'mAP')} | 100% | 100% | "
         f"{c(tc, ICP, 'icp', 'muro_s', '{:.0f}')} s | 1 |"]
    def cost(key, role, met, fmt):
        if key not in FITS:
            return c(tc, key, role, met, fmt)
        return f"expressive {c(tc, f'{key}|espressive', role, met, fmt)} / neutral {c(tc, key, role, met, fmt)}"

    for key, lab in SHORT.items():
        for role in ("solo", "ibrido"):
            pf = c("famos", key, "ibrido", "fraction_coppie") if role == "ibrido" else "-"
            pa = c("ava", key, "ibrido", "fraction_coppie") if role == "ibrido" else "-"
            L.append(f"| {lab} | {role} | {c('famos', key, role, 'rank1')} | "
                     f"{c('famos', key, role, 'delta_rank1_vs_icp', sign=True)} | {c('famos', key, role, 'mAP')} | "
                     f"{c('ava', key, role, 'rank1')} | {c('ava', key, role, 'delta_rank1_vs_icp', sign=True)} | "
                     f"{c('ava', key, role, 'mAP')} | {pf} | {pa} | {cost(key, role, 'muro_s', '{:.0f}')} s | "
                     f"{cost(key, role, 'icp_all_pairs_on_this', '{:.1f}')} |")
    srcs = {r["shortlist"]: r["fonte"] for r in rows if r["dataset"] == tc and r["ruolo"] in ("solo", "icp")}
    L += ["", "Cost: shortlist alone = FORMA measured end-to-end (FORMA-Open = the measurement of FORMA-DN Compact, same "
          "architecture; FORMA-DGCNN: the s1234 measurement for all seeds) or projection (fits, DINOv2, LPIPS); hybrid = "
          f"shortlist + {N_COST:,} ICP loads + {K} x {N_COST:,} registrations (upper bound) with the mean times of "
          "`sintesi.csv` (icp_anchor) / 16 cores; ICP on all pairs = projection from `scala_ext.csv` (validated in "
          "`e2e_measured.csv`). Mixed measurements and projections: FORMA is measured end-to-end with serial CPU phases "
          "(one process), the other rows are projections on 16 cores, so the factors relative to FORMA are not at "
          "equal parallelism.",
          "", "Fits: two times and two factors. 'expressive' = FaMoS scans with the free-expression fit (the case of the "
          "150 patches evaluated here); 'neutral' = neutral HIFI3D meshes (projection from `scala_ext.csv`, the case of Ava-256). "
          "Source of each time alone:", ""]
    L += [f"- `{k}`: {s}" for k, s in srcs.items()]
    L += ["", "## Caveats on the FaMoS fits", "",
          "- The region of the fits on FaMoS is that of the famos domain (`baselines_param/famos/<model>/fit.npz`), chosen "
          "by vote on the 15 gallery scans of FaMoS TEST: they are the SAME subjects evaluated here, and 3 of those "
          "scans are the same raw acquisition as 3 of the 150 patches.",
          "- The zero-discrepancy check of the fits (`controllo_fits_*`, famos gallery against `fit_e1.npz`) exercises the "
          "NEUTRAL branch (famos is in `bp.NEUTRAL_VIEWS`, expression not free), not the `free=True` branch used on the 150 "
          "patches: that branch has no independent reference.", "",
          "## Checks", ""]
    for k, v in ck.items():
        if k.startswith(("reproduction", "controllo", "cost", "k1_", "non_finite", "canonica", "dgcnn", "rv_")):
            L.append(f"- `{k}`: `{json.dumps(v, default=str)[:1500]}`")
    L += ["", f"Run: host {ck['host']}, job {ck['job']}, {ck['date']}, {ck['seconds']:.0f} s.", ""]
    (OUT / "results.md").write_text("\n".join(L) + "\n")


def write_tex(rows: list) -> None:
    """Numeric rows of the table (caption and header remain the authors')."""
    v = {(r["dataset"], r["shortlist"], r["ruolo"], r["metrica"]): r for r in rows}
    tc = f"cost_N{N_COST}"

    def ci(ds, key, role, met):
        r = v[(ds, key, role, met)]
        return "\\ci{%.3f}{%.3f}{%.3f}" % (r["valore"], r["ic_lo"], r["ic_hi"])

    def pct(key):
        return "%.1f\\%% / %.1f\\%%" % tuple(100 * v[(ds, key, "ibrido", "fraction_coppie")]["valore"] for ds in ("famos", "ava"))

    def keys(key):  # fits: "expressive / neutral"
        return [f"{key}|espressive", key] if key in FITS else [key]

    def tm(key, role):
        return " / ".join(wall(v[(tc, k, role, "muro_s")]["valore"]) for k in keys(key))

    def fac(key, role):
        xs = [v[(tc, k, role, "icp_all_pairs_on_this")]["valore"] for k in keys(key)]
        return " / ".join("%.0f" % x if x >= 10 else "%.1f" % x for x in xs) + "$\\times$"

    lab = {"open": "FORMA-Open", "dgcnn_s1234": "FORMA-DGCNN", "gnm": "GNM fit$^\\dagger$",
           "flame2023": "FLAME 2023 fit$^\\dagger$", "dinov2": "DINOv2 (depth)", "lpips": "LPIPS (depth)"}
    L = ["% Generated by experiments/retrieve_verify/rv_ext.py eval; source: experiments/runs/evidence/posthoc/retrieve_ext/metrics.csv. "
         "Do not edit by hand.",
         "% Columns: method | rank-1 FaMoS | rank-1 Ava-256 | registered pairs FaMoS / Ava | mAP FaMoS | "
         "time N=10^4 (16 cores + 1 V100) | ICP all pairs / this row.",
         "% FORMA-DGCNN = Compact s1234 (seeds 2345 and 3456 in results.md). FORMA times measured end-to-end "
         "(FORMA-Open = measurement of FORMA-DN Compact, same architecture, serial CPU phases); DINOv2, LPIPS and ICP = "
         "projections from scala_ext on 16 cores.",
         "% Fits: time and factor 'expressive / neutral' = projection from the FaMoS scans with free expression "
         "(timing_fit, job <job>) / projection from scala_ext on neutral HIFI3D meshes.",
         "Rigid ICP, all pairs & %s & %s & 100\\%% / 100\\%% & %s & %s & 1$\\times$ \\\\"
         % (ci("famos", ICP, "icp", "rank1"), ci("ava", ICP, "icp", "rank1"), ci("famos", ICP, "icp", "mAP"),
            wall(v[(tc, ICP, "icp", "muro_s")]["valore"]))]
    for key, nm in lab.items():
        L.append("\\midrule")
        for role, name, p in (("solo", nm, "--"), ("ibrido", "\\quad + rigid ICP, $k{=}10$", pct(key))):
            L.append("%s & %s & %s & %s & %s & %s & %s \\\\" % (
                name, ci("famos", key, role, "rank1"), ci("ava", key, role, "rank1"), p, ci("famos", key, role, "mAP"),
                tm(key, role), fac(key, role)))
    TEX.write_text("\n".join(L) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("dgcnn", "perc", "fits", "eval"))
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("only in Slurm (real data)")
    {"dgcnn": step_dgcnn, "perc": step_perc, "fits": step_fits, "eval": step_eval}[a.step](a)


if __name__ == "__main__":
    main()

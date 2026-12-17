#!/usr/bin/env python3
"""FORMA-DGCNN (Compact recipe, seeds 1234/2345/3456) and FORMA-DGCNN-Open (seeds 1234/2345) in the rows of "Changing the
mesh" (``tab:xdisc``) and of App. xdisc / xtemplate / rankstab (POST HOC / DESCRIPTIVE). Only encoding of existing
checkpoints, no training; the code of the rows of the paper is imported and unchanged.

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/xdisc_dgcnn/xdisc_dgcnn.py xdisc --workers 32  (READS THE GT)
    ... rs --workers 32           ranking stability across discretizations (rs.py xdisc)
    ... ctctl --seed 1234         check of the cross-template encoding of DGCNN-Open against its dev embeddings
    ... ctall --workers 16        cross-template, Delta and stability on the pairs of FORMA-Compact (READS THE GT)
    ... ctopen --workers 32       secondary: DGCNN-Open on the connectivities unseen by the Open recipe (READS THE GT)
    ... report                    results.json, results.md, rows.tex (only the csv/npz written by the steps above)

Discretization (``xdisc``, ``rs``): ``cd_eval.main`` and ``rs.xdisc`` with the models registered as ``dg_ma.main``
(``bb_compact.register`` for DGCNN Compact, ``dg_ma.register_open`` for DGCNN-Open; native dev embeddings already existing),
Ava-256 excluded (``ava_invariance`` and ``ava_cost`` empty). Delta = pooled FR Spearman different variants - same variant
(d_F cal.), rho_rank = ``ref_fixed``, median over the identities; the rows of the paper are recomputed in the same run
(reproduction check against ``cross_discretization/cost.csv`` and ``rank_stability/summary_xdisc.csv``).
Template (``ctall``, common support, exclusions of the benchmark): embeddings of ``ct_cpu.py`` (native sampling, CPU,
as the eval of the point models; DGCNN Compact from the cache of ``posthoc/dgcnn/ct``, DGCNN-Open in ``ct/``), ``ct_eval``
instrumented as in ``ct_cpu.py`` (only to return the replicates) with FORMA-Compact s1 of the paper in the same run.
Delta = ``cross_unseen`` - ``same_transfer_unseen`` on the connectivities unseen by FORMA-Compact (bfm, ict, gnm seen)
for all the DGCNN models; secondary for DGCNN-Open: its unseen connectivities (Open recipe: gnm, ict, flame2023 seen),
with FORMA-Open of the paper next to it. rho_rank = ``rs.xtemplate``, ``tutte`` the template pairs, ``ref_fixed``.
Seed mean and its CI: mean replicate by replicate (same per-subject replicates in every step), 95% percentile CI.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[4]
EV = REPO / "experiments/runs/evidence"
for _p in ("experiments/full_matrix", "experiments/massive_eval", "experiments/cross_discretization", "experiments/rank_stability",
           "experiments/backbone_ablation", "experiments/point_variants/dgcnn", "experiments/mm_agreement", "experiments/cross_template"):
    sys.path.insert(0, str(REPO / _p))

LABEL = "POST HOC / descriptive"
SEEDS_C, SEEDS_O = (1234, 2345, 3456), (1234, 2345)
CT_DG = EV / "posthoc/dgcnn/ct"                    # ct_cpu.py cache of DGCNN Compact (job <job> and following)
SEEN_COMPACT = {"bfm", "ict", "gnm"}               # ct_common.SEEN["compact_s1234"], = ct_cpu.SEEN
VIEWS = ("hifi3d", "facescape", "faceverse", "faceverse_neutral")
SOURCES = ("hifi3d", "facescape", "faceverse")     # ct: faceverse = FaceVerse neutral


def cols_c() -> dict:
    import ava_embed as ae
    return {ae.column(s): s for s in SEEDS_C}


def cols_o() -> dict:
    import ava_embed as ae
    return {ae.column(s, True): s for s in SEEDS_O}


# ------------------------------------------------------------------------------------------ discretization

def setup_xdisc():
    """cd_eval with DGCNN Compact and DGCNN-Open registered as in dg_ma.main; no Ava-256."""
    import bb_compact as bbc
    import cd_eval as cd
    import dg_ma
    dg_ma.DG.update(dg_ma.SETS["open"])
    if set(dg_ma.DG) != set(cols_o()):
        raise SystemExit(f"DGCNN-Open: {sorted(dg_ma.DG)}")
    M = {m: bbc.MODELS[m] for m in cols_c()}
    if missing := [m for m in M if not (bbc.OUT / "calib" / m / "calib.json").exists()]:
        raise SystemExit(f"calibration missing: {missing}")
    _reg = cd.mem.register

    def reg() -> None:
        _reg()
        bbc.register(cd.fm, M)
        dg_ma.register_open(cd.fm)

    cd.mem.register = reg
    cd.TABLE += bbc.table_rows(M) + [(f"{lab}, d_F calibrated", f"{m}|form_cal", None) for m, lab in dg_ma.DG.items()] + \
        [(f"{lab}, d_P", None, f"{m}|shape") for m, lab in dg_ma.DG.items()]
    cd.COLS = list(dict.fromkeys(c for _, a, b in cd.TABLE for c in (a, b) if c))
    cd.ava_invariance = lambda: []
    cd.ava_cost = lambda: []
    return cd


def xdisc(workers: int) -> None:
    cd = setup_xdisc()
    cd.OUT = THIS / "xdisc"
    keep = [f"{m}|form_cal" for m in ("factorized_s1234", "factorized_s2345", *cols_c(), *cols_o())] + \
        [f"{m}|shape" for m in ("factorized_s1234", "factorized_s2345", *cols_c(), *cols_o())]
    cap, reps = {}, {}
    _replicas, _cost_view = cd.fm.replicas, cd.cost_view

    def replicas(*a, **k):
        cap["V"], cap["methods"] = _replicas(*a, **k), list(a[6])
        return cap["V"]

    def cost_view(view, X, w):
        out = _cost_view(view, X, w)
        V, M = cap["V"], cap["methods"]                 # groups 0 = nocrop (different), 1 = same, pooled
        for c in keep:
            for gi, g in enumerate(cd.fm.GTS):
                reps[f"{view}|{g}|{c}"] = V[:, 0, gi, M.index(c)] - V[:, 1, gi, M.index(c)]
        return out

    cd.fm.replicas, cd.cost_view = replicas, cost_view
    sys.argv = [sys.argv[0], "--workers", str(workers)]
    cd.main()
    np.savez_compressed(THIS / "xdisc/delta_replicas.npz", **reps)
    print(f"[xd-dgcnn] xdisc: {len(reps)} replicate series", flush=True)


def rs_xdisc(workers: int) -> None:
    setup_xdisc()
    import rs
    rs.OUT = THIS / "rank_stability_xdisc"
    rs.xdisc(workers)


# ------------------------------------------------------------------------------------------------- template

def ct_instrumented():
    """ct_eval as module ``ct_eval`` (before ct_ckpt and rs): evaluate also returns V, keys and main_cols."""
    src = REPO / "experiments/cross_template/ct_eval.py"
    old = 'return {"spearman": srows, "deltas": drows, "invariance": irows, "relative": rel, "controls": ctrl}'
    text = src.read_text()
    if text.count(old) != 1:
        raise SystemExit("ct_eval: anchor of the return changed")
    ev = types.ModuleType("ct_eval")
    ev.__file__ = str(src)
    sys.modules["ct_eval"] = ev
    exec(compile(text.replace(old, old[:-1] + ', "reps": {"V": V, "keys": keys, "cols": main_cols}}'), str(src),
                 "exec"), ev.__dict__)
    return ev


def ct_labels(which: str) -> dict:
    """{ct label: (calibration as ct_ckpt.setup, cache folder per source)}."""
    import ava_embed as ae
    out = {}
    if which in ("all", "compact"):
        for m in cols_c():
            c = json.loads(ae.calib_path(cols_c()[m]).read_text())
            out[f"bbc_{m}"] = ({"checkpoint": c["checkpoint"], "c": float(c["c_median"]),
                                "dp_per_unit": float(c["dp_per_unit"])}, CT_DG / f"s{cols_c()[m]}")
    if which in ("all", "open"):
        for m, s in cols_o().items():
            c = json.loads(ae.calib_path(s, True).read_text())
            out[m] = ({"checkpoint": c["checkpoint"], "c": float(c["c_median"]), "dp_per_unit": float(c["dp_per_unit"])},
                      THIS / "ct" / f"s{s}")
    return out


def ct_readings(E, C, paper: str, labs: dict, orig):
    """ct_eval.readings of the paper (``orig``: geometric + the encoder ``paper``) plus the readings of
    ct_ckpt.patched_readings for every label, each with its calibration and its cache."""
    E.readings, cal0 = orig, C.CE.calibrations      # patched_readings captures E.readings: it must be the original
    prs = {lab: C.patched_readings(lab) for lab in labs}

    def readings(source, variant, names):
        E.ENC = (paper,)
        R, RO = orig(source, variant, names)
        for lab, (cal, d) in labs.items():
            C.CE.calibrations, C.CE.EMB_DIR = (lambda c=cal, k=lab: {k: c}), d / source / "embeddings"
            r, _ = prs[lab](source, variant, names)
            R[f"{lab}|dP"], R[f"{lab}|dF"] = r[f"{lab}|dP"], r[f"{lab}|dF"]
        C.CE.calibrations = cal0
        E.ENC = (paper, *labs)
        return R, RO
    return readings


def ct_pass(E, C, paper: str, labs: dict, workers: int, tag: str, orig) -> None:
    import pandas as pd
    E.readings = ct_readings(E, C, paper, labs, orig)
    E.ENC = (paper, *labs)
    rows, reps, ctrl = {"spearman": [], "deltas": []}, {}, {}
    for s in SOURCES:
        t0 = time.time()
        r = E.evaluate(s, "common", True, workers)
        rows["spearman"] += r["spearman"]
        rows["deltas"] += r["deltas"]
        V, keys, cols = r["reps"]["V"], r["reps"]["keys"], r["reps"]["cols"]
        for m in (paper, *labs):
            a, b = f"cross_unseen:{m}", f"same_transfer_unseen:{m}"
            for gi, g in enumerate(("fr", "sr")):
                for rd in ("dF", "dP"):
                    c = cols.index(f"{m}|{rd}")
                    reps[f"{s}|{g}|{m}|{rd}"] = V[:, keys.index(a), gi, c] - V[:, keys.index(b), gi, c]
        ctrl[s] = {k: v for k, v in r["controls"].items() if k != "meshes"} | {"seconds": time.time() - t0}
        print(f"[xd-dgcnn] ct {tag} {s}: {time.time() - t0:.0f}s", flush=True)
    out = THIS / f"ct_eval_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    for k, v in rows.items():
        pd.DataFrame(v).to_csv(out / f"{k}.csv", index=False)
    np.savez_compressed(out / "delta_replicas.npz", **reps)
    (out / "controls.json").write_text(json.dumps({"label": LABEL, "paper_encoder": paper, "seen":
                                                   {m: sorted(C.K.SEEN[m]) for m in (paper, *labs)}, **ctrl},
                                                  indent=1, default=str) + "\n")


def ctall(workers: int) -> None:
    E = ct_instrumented()
    import ct_ckpt as C
    import rs
    C.K.threads1()
    orig = E.readings
    labs = ct_labels("all")
    for lab in labs:                               # pairs of FORMA-Compact (its unseen connectivities)
        C.K.SEEN[lab] = set(SEEN_COMPACT)
    ct_pass(E, C, "compact_s1234", labs, workers, "compact_pairs", orig)
    C.K.VARIANTS = ("common",)                     # only the common support (tab:xdisc)
    E.ENC = ("compact_s1234", *labs)
    rs.OUT = THIS / "rank_stability_xtemplate"
    rs.xtemplate(workers)


def ctopen(workers: int) -> None:
    """Secondary, separate job (ctall alone fits in ~2 h): DGCNN-Open on the connectivities unseen by the Open
    recipe, with FORMA-Open of the paper in the same run."""
    E = ct_instrumented()
    import ct_ckpt as C
    C.K.threads1()
    orig = E.readings
    olabs = ct_labels("open")
    for lab in olabs:
        C.K.SEEN[lab] = set(C.K.SEEN["open"])
    ct_pass(E, C, "open", olabs, workers, "open_own_unseen", orig)


def ctctl(seed: int, workers: int) -> None:
    """The native originals of the benchmark (variant full) with the service of ct_embed (that of ct_cpu.py, native)
    against the dev embeddings of DGCNN-Open (cpu_embed, native): difference per source."""
    import ava_embed as ae
    import ct_common as K
    import ct_embed as CE
    import dg_ma
    K.threads1()
    m = ae.column(seed, True)
    c = json.loads(ae.calib_path(seed, True).read_text())
    CE.calibrations = lambda: {m: {"checkpoint": c["checkpoint"], "c": float(c["c_median"]),
                                   "dp_per_unit": float(c["dp_per_unit"])}}
    CE.MODELS = (m,)
    run, var, ep = dg_ma.OPEN[m]
    rep = {"label": LABEL, "model": m, "checkpoint": c["checkpoint"]}
    for source, dom in (("hifi3d", "hifi"), ("facescape", "devfs"), ("faceverse", "fvn")):
        hits = sorted((run / "dev_eval_native/embed" / dg_ma.OPEN_SUB[dom]).glob(
            f"data_*/scale_v3{var}fulle{ep}*/zs_zeroshot/embeddings.npz"))
        if len(hits) != 1:
            raise SystemExit(f"{m} {dom}: {len(hits)} embedding dev")
        with np.load(hits[0], allow_pickle=True) as z:
            dev = {str(s): np.asarray(r, np.float64) for s, t, r in zip(z["subjects"], z["topologies"], z["Z"])
                   if str(t) == "original"}
        paths = sorted(K.mesh_dir(source, "full").glob(f"*__{K.SOURCES[source][1]}.npz"))
        res = CE.run_pool([(p, False) for p in paths], workers)
        d = [(np.abs(z[m] - dev[n.split("__")[0]]).max(), np.linalg.norm(z[m] - dev[n.split("__")[0]]) /
              np.linalg.norm(dev[n.split("__")[0]])) for n, z, _, _ in res if z is not None and n.split("__")[0] in dev]
        if not d:
            raise SystemExit(f"{source}: no original in common with {hits[0]}")
        d = np.asarray(d)
        rep[source] = {"dev": str(hits[0].relative_to(REPO)), "n": len(d), "failed": sum(z is None for _, z, _, _ in res),
                       "max_abs": float(d[:, 0].max()), "median_abs": float(np.median(d[:, 0])),
                       "max_rel_l2": float(d[:, 1].max())}
        print(f"[xd-dgcnn] ctctl {m} {source}: {rep[source]}", flush=True)
    (THIS / "ct").mkdir(exist_ok=True)
    (THIS / "ct" / f"embed_control_s{seed}.json").write_text(json.dumps(rep, indent=1) + "\n")


# --------------------------------------------------------------------------------------------------- report

def rep_medians(v: np.ndarray, cnt: np.ndarray) -> np.ndarray:
    """As rs.boot_median: [median over the identities, weighted medians of the replicates]."""
    ok = np.isfinite(v)
    x = v[ok]
    o = np.argsort(x)
    out = [float(np.median(x))]
    for c in cnt[1:]:
        cw = np.cumsum(c[ok][o])
        out.append(float(x[o][np.searchsorted(cw, 0.5 * cw[-1])]) if cw[-1] else np.nan)
    return np.asarray(out)


def ci(v: np.ndarray) -> tuple:
    b = v[1:][np.isfinite(v[1:])]
    return tuple(float(x) for x in np.percentile(b, [2.5, 97.5]))


def report() -> None:
    import pandas as pd
    import rs
    TOL = 1e-12
    out = {"label": LABEL, "ci_rule": "per seed: the 95% percentile interval of the paper pipeline (subject/identity "
           "bootstrap, 1,000 replicates); seed mean: mean of the seeds replicate by replicate (same bootstrap "
           "replicates for every seed within each analysis), 95% percentile interval of the averaged replicates",
           "models": {"FORMA-DGCNN": {"columns": list(cols_c()), "seeds": list(SEEDS_C)},
                      "FORMA-DGCNN-Open": {"columns": list(cols_o()), "seeds": list(SEEDS_O)}},
           "reproduction": {}, "cells": {}}
    # --- discretization: Delta (cost.csv) and rho_rank (summary_xdisc.csv)
    C = pd.read_csv(THIS / "xdisc/cost.csv")
    P = pd.read_csv(EV / "cross_discretization/cost.csv")

    def cmp(A, B, on: list, nums: list) -> dict:
        """Common rows (keys ``on``) and maximum absolute difference on the columns ``nums``."""
        J = A.merge(B, on=on, suffixes=("", "_p"))
        d = np.abs(J[nums].to_numpy(float) - J[[f"{n}_p" for n in nums]].to_numpy(float))
        return {"rows": len(J), "rows_ref": len(B), "max_abs": float(np.nanmax(d)) if len(J) else np.nan}

    rep = out["reproduction"]
    rep["xdisc_cost_vs_paper"] = cmp(C, P, ["dominio", "gt", "colonna", "lettura"],
                                     ["stessa", "different", "delta", "delta_lo", "delta_hi", "different_lo", "different_hi",
                                      "stessa_lo", "stessa_hi"])
    RD = np.load(THIS / "xdisc/delta_replicas.npz")
    S = pd.read_csv(THIS / "rank_stability_xdisc/summary_xdisc.csv")
    ks, kr = ["bench", "dominio", "sottoinsieme", "riferimento", "metodo", "metrica"], ["mediana", "lo", "hi"]
    rep["rs_xdisc_vs_paper"] = cmp(S, pd.read_csv(EV / "rank_stability/summary_xdisc.csv"), ks, kr)
    Sc = pd.read_csv(EV / "point_variants/confirm/rank_stability/summary_xdisc.csv")
    rep["rs_xdisc_dgcnn_compact_vs_confirm"] = cmp(S, Sc[Sc["metodo"].str.startswith("factorizeddgcnnpure")], ks, kr)
    PI = np.load(THIS / "rank_stability_xdisc/per_identity_xdisc.npz")
    # --- template; S3 depends on the set of encoders of the run: outside the comparisons
    TD = pd.read_csv(THIS / "ct_eval_compact_pairs/deltas.csv")
    TS = pd.read_csv(THIS / "ct_eval_compact_pairs/spearman.csv")
    TR = np.load(THIS / "ct_eval_compact_pairs/delta_replicas.npz")
    OD = pd.read_csv(THIS / "ct_eval_open_own_unseen/deltas.csv")
    OS = pd.read_csv(THIS / "ct_eval_open_own_unseen/spearman.csv")
    OR = np.load(THIS / "ct_eval_open_own_unseen/delta_replicas.npz")
    PD = pd.read_csv(EV / "cross_template/deltas.csv")
    kd, kv = ["source", "variant", "exclusions", "method", "gt", "set", "vs"], ["delta", "lo", "hi"]
    no3 = lambda D_: D_[~D_["set"].str.startswith("S3_")]  # noqa: E731
    rep["ct_compact_pairs_vs_paper"] = cmp(no3(TD), no3(PD), kd, kv)
    rep["ct_open_own_vs_paper"] = cmp(no3(OD), no3(PD), kd, kv)
    rep["ct_dgcnn_compact_vs_posthoc_dgcnn_ct"] = [         # same meshes and replicates of the ct_cpu run per seed
        {"seed": s, "source": src, **cmp(no3(TD), no3(pd.read_csv(CT_DG / f"s{s}" / src / "deltas.csv")), kd, kv)}
        for s in SEEDS_C for src in SOURCES]
    rep["ct_dgcnn_open_vs_own_ct_cpu"] = [
        {"seed": s, "source": src, **cmp(no3(TD), no3(pd.read_csv(THIS / "ct" / f"s{s}" / src / "deltas.csv")), kd, kv)}
        for s in SEEDS_O for src in SOURCES]
    X = pd.read_csv(THIS / "rank_stability_xtemplate/summary_xtemplate.csv")
    rep["rs_xtemplate_vs_paper"] = cmp(X, pd.read_csv(EV / "rank_stability/summary_xtemplate.csv"), ks, kr)
    rep["rs_xtemplate_dgcnn_compact_vs_posthoc"] = [
        {"seed": s, **cmp(X, pd.read_csv(EV / f"posthoc/dgcnn/rank_stability/s{s}/summary_xtemplate.csv"), ks, kr)}
        for s in SEEDS_C]
    XI = np.load(THIS / "rank_stability_xtemplate/per_identity_xtemplate.npz")
    q = X[(X["metodo"] == "compact_s1234|dF") & (X["metrica"] == "spearman") & X["dominio"].str.endswith("/common")]
    out["reference_compact_s1"] = {f"{r.dominio}|{r.sottoinsieme}|{r.riferimento}": [r.mediana, r.lo, r.hi]
                                   for r in q.itertuples()}
    ctl = {s: json.loads((THIS / "ct" / f"embed_control_s{s}.json").read_text()) for s in SEEDS_O}
    out["reproduction"]["ct_embed_control_open"] = {s: {k: v for k, v in c.items() if isinstance(v, dict)}
                                                    for s, c in ctl.items()}
    # --- cells per seed and means
    def vkey(key: str) -> str:
        return "median" if key.startswith("rs_") else "delta"

    def one(c, ct_lab):
        """Cells of an fm column (c) / ct label (ct_lab): values, CIs and replicates for the mean."""
        cell, R = {}, {}
        for v in VIEWS:                           # xdisc Delta (FR, d_F cal.; SR, d_P), pooled
            for g, rd in (("fr", "form_cal"), ("sr", "shape")):
                r = C[(C["dominio"] == v) & (C["gt"] == g) & (C["colonna"] == f"{c}|{rd}") & (C["lettura"] == "pooled")]
                if len(r) != 1:
                    raise SystemExit(f"cost.csv: {v} {g} {c}")
                r = r.iloc[0]
                x = RD[f"{v}|{g}|{c}|{rd}"]
                if abs(x[0] - r["delta"]) > TOL or max(abs(a - b) for a, b in zip(ci(x), (r["delta_lo"], r["delta_hi"]))) > TOL:
                    raise SystemExit(f"xdisc replicates different from cost.csv: {v} {g} {c}")
                cell[f"xdisc_{g}|{v}"] = {"same": r["stessa"], "diff": r["different"], "delta": r["delta"],
                                          "lo": r["delta_lo"], "hi": r["delta_hi"]}
                R[f"xdisc_{g}|{v}"] = (x, {"same": r["stessa"], "diff": r["different"]})
            for met in ("spearman", "overlap10"):  # xdisc rho_rank, d_F cal., ref_fisso
                key = f"{v}|ref_fixed::{c}|form_cal"
                x = rep_medians(PI[key][:, rs.METRICS.index(met)], rs.counts(len(PI[key])))
                r = S[(S["dominio"] == v) & (S["riferimento"] == "ref_fixed") & (S["metodo"] == f"{c}|form_cal") &
                      (S["metrica"] == met)].iloc[0]
                if abs(x[0] - r["mediana"]) > TOL or max(abs(a - b) for a, b in zip(ci(x), (r["lo"], r["hi"]))) > TOL:
                    raise SystemExit(f"rs xdisc replicates different from summary: {key} {met}")
                cell[f"rs_xdisc_{met}|{v}"] = {"median": r["mediana"], "lo": r["lo"], "hi": r["hi"]}
                R[f"rs_xdisc_{met}|{v}"] = (x, {})
        for src in SOURCES:                        # template Delta on the pairs of FORMA-Compact; rho_rank tutte/ref_fisso
            for g in ("fr",):
                d = TD[(TD["source"] == src) & (TD["method"] == f"{ct_lab}|dF") & (TD["gt"] == g) &
                       (TD["set"] == f"cross_unseen:{ct_lab}") & (TD["vs"] == f"same_transfer_unseen:{ct_lab}")].iloc[0]
                sp = {k_: TS[(TS["source"] == src) & (TS["method"] == f"{ct_lab}|dF") & (TS["gt"] == g) &
                             (TS["set"] == f"{k_}:{ct_lab}")].iloc[0] for k_ in ("cross_unseen", "same_transfer_unseen")}
                x = TR[f"{src}|{g}|{ct_lab}|dF"]
                if abs(x[0] - d["delta"]) > TOL or max(abs(a - b) for a, b in zip(ci(x), (d["lo"], d["hi"]))) > TOL:
                    raise SystemExit(f"ct replicates different from deltas.csv: {src} {ct_lab}")
                cell[f"xtemplate_{g}|{src}"] = {"same": sp["same_transfer_unseen"]["rho"], "cross": sp["cross_unseen"]["rho"],
                                                "delta": d["delta"], "lo": d["lo"], "hi": d["hi"],
                                                "n_cross": int(sp["cross_unseen"]["n_rows"]),
                                                "n_same": int(sp["same_transfer_unseen"]["n_rows"])}
                R[f"xtemplate_{g}|{src}"] = (x, {"same": sp["same_transfer_unseen"]["rho"], "cross": sp["cross_unseen"]["rho"]})
            for met in ("spearman", "overlap10"):
                key = f"{src}|common|ref_fixed|tutte::{ct_lab}|dF"
                x = rep_medians(XI[key][:, rs.METRICS.index(met)], rs.counts(len(XI[key])))
                r = X[(X["dominio"] == f"{src}/common") & (X["sottoinsieme"] == "tutte") & (X["riferimento"] == "ref_fixed")
                      & (X["metodo"] == f"{ct_lab}|dF") & (X["metrica"] == met)].iloc[0]
                if abs(x[0] - r["mediana"]) > TOL or max(abs(a - b) for a, b in zip(ci(x), (r["lo"], r["hi"]))) > TOL:
                    raise SystemExit(f"rs xtemplate replicates different from summary: {key} {met}")
                cell[f"rs_xtemplate_{met}|{src}"] = {"median": r["mediana"], "lo": r["lo"], "hi": r["hi"]}
                R[f"rs_xtemplate_{met}|{src}"] = (x, {})
            # secondary: only the pairs of connectivities unseen by Compact (rs.py: ref_a), not the reading of tab:xdisc
            key = f"{src}|common|ref_a|unseen:{ct_lab}::{ct_lab}|dF"
            x = rep_medians(XI[key][:, rs.METRICS.index("spearman")], rs.counts(len(XI[key])))
            cell[f"rs_xtemplate_unseen_spearman|{src}"] = {"median": x[0], "lo": ci(x)[0], "hi": ci(x)[1]}
            R[f"rs_xtemplate_unseen_spearman|{src}"] = (x, {})
        if ct_lab.startswith("dgcnnopen"):         # secondary: connectivities unseen by the Open recipe
            for src in SOURCES:
                d = OD[(OD["source"] == src) & (OD["method"] == f"{ct_lab}|dF") & (OD["gt"] == "fr") &
                       (OD["set"] == f"cross_unseen:{ct_lab}") & (OD["vs"] == f"same_transfer_unseen:{ct_lab}")].iloc[0]
                sp = {k_: OS[(OS["source"] == src) & (OS["method"] == f"{ct_lab}|dF") & (OS["gt"] == "fr") &
                             (OS["set"] == f"{k_}:{ct_lab}")].iloc[0] for k_ in ("cross_unseen", "same_transfer_unseen")}
                cell[f"xtemplate_own_unseen_fr|{src}"] = {"same": sp["same_transfer_unseen"]["rho"],
                                                          "cross": sp["cross_unseen"]["rho"], "delta": d["delta"],
                                                          "lo": d["lo"], "hi": d["hi"]}
                R[f"xtemplate_own_unseen_fr|{src}"] = (OR[f"{src}|fr|{ct_lab}|dF"],
                                                       {"same": sp["same_transfer_unseen"]["rho"],
                                                        "cross": sp["cross_unseen"]["rho"]})
        return cell, R

    for model, cols, ctl_ in (("FORMA-DGCNN", cols_c(), lambda m: f"bbc_{m}"), ("FORMA-DGCNN-Open", cols_o(), lambda m: m)):
        per, reps = {}, {}
        for c, s in cols.items():
            per[str(s)], reps[str(s)] = one(c, ctl_(c))
        mean = {}
        for key in reps[next(iter(reps))]:
            x = np.mean([reps[s][key][0] for s in reps], axis=0)
            lo, hi = ci(x)
            pts = {n: float(np.mean([reps[s][key][1][n] for s in reps])) for n in reps[next(iter(reps))][key][1]}
            mean[key] = {vkey(key): float(x[0]), "lo": lo, "hi": hi, **pts}
        out["cells"][model] = {"per_seed": per, "mean": mean}
    out["main_table_columns"] = [f"xdisc_fr|{v}" for v in ("hifi3d", "facescape", "faceverse_neutral")] + \
        [f"rs_xdisc_spearman|{v}" for v in ("hifi3d", "facescape", "faceverse_neutral")] + \
        [f"xtemplate_fr|{s}" for s in SOURCES] + [f"rs_xtemplate_spearman|{s}" for s in SOURCES]
    for model in out["cells"]:
        m = out["cells"][model]["mean"]
        out["cells"][model]["main_table_12"] = [m[k][vkey(k)] for k in out["main_table_columns"]]
    (THIS / "results.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    write_tex(out)
    write_md(out)
    print(json.dumps(out["reproduction"], indent=1, default=float))
    for model in out["cells"]:
        print(model, " ".join(f"{x:+.3f}" for x in out["cells"][model]["main_table_12"]))


def sg(x: float) -> str:
    return f"{x:+.3f}".replace("-", "$-$")


def write_tex(out: dict) -> None:
    L = ["% POST HOC / descriptive. Generated by experiments/runs/evidence/posthoc/xdisc_dgcnn/xdisc_dgcnn.py report (results.json).",
         "% Tab. tab:xdisc (\"Changing the mesh\"): seed mean, without color (the rank color has to be redone by hand if",
         "% the rows enter the ranking of the columns)."]
    for model in out["cells"]:
        v = out["cells"][model]["main_table_12"]
        L.append(f"\\ours{{{model}}} & " + " & ".join(sg(x) if k < 3 or 6 <= k < 9 else f"{x:.3f}"
                                                       for k, x in enumerate(v)) + " \\\\")
    lab = {"FORMA-DGCNN": ("FORMA-DGCNN", SEEDS_C), "FORMA-DGCNN-Open": ("FORMA-DGCNN-Open", SEEDS_O)}

    def rows(fmt):
        R = []
        for model, (name, seeds) in lab.items():
            c = out["cells"][model]
            for k, s in enumerate(seeds):
                R.append(fmt(f"{name}, s{k + 1}", c["per_seed"][str(s)]))
            R.append(fmt(f"\\quad {name} mean", c["mean"]))
        return R

    def ci_(d, key="delta"):
        return f"\\ci{{{sg(d[key])}}}{{{sg(d['lo'])}}}{{{sg(d['hi'])}}}"

    L += ["", "% App. supp:tab:xdisc, block (a) Spearman with FR, d_F cal. (mean: same/diff seed means)"]
    L += rows(lambda n, c: f"{n}, $d_F$ cal. & " + " & ".join(
        f"{c[f'xdisc_fr|{v}']['same']:.3f} & {c[f'xdisc_fr|{v}']['diff']:.3f} & {ci_(c[f'xdisc_fr|{v}'])}" for v in VIEWS) + " \\\\")
    L += ["", "% App. supp:tab:xdisc, block (b) Spearman with SR, d_P"]
    L += rows(lambda n, c: f"{n}, $d_P$ & " + " & ".join(
        f"{c[f'xdisc_sr|{v}']['same']:.3f} & {c[f'xdisc_sr|{v}']['diff']:.3f} & {ci_(c[f'xdisc_sr|{v}'])}" for v in VIEWS) + " \\\\")
    L += ["", "% App. supp:tab:xtemplate (pairs of FORMA-Compact: connectivities unseen by Compact)"]
    L += rows(lambda n, c: f"{n} & " + " & ".join(
        f"{c[f'xtemplate_fr|{s}']['same']:.3f} & {c[f'xtemplate_fr|{s}']['cross']:.3f} & "
        f"\\pd{{{c[f'xtemplate_fr|{s}']['delta']:+.3f}}}{{{c[f'xtemplate_fr|{s}']['lo']:+.3f}}}{{{c[f'xtemplate_fr|{s}']['hi']:+.3f}}}"
        for s in SOURCES) + " \\\\")
    L += ["", "% App. supp:tab:rankstab, ranking Spearman (then overlap@10), d_F cal."]
    for met in ("spearman", "overlap10"):
        L += rows(lambda n, c, met=met: f"{n} & " + " & ".join(
            f"\\ci{{{c[f'rs_xdisc_{met}|{v}']['median']:.3f}}}{{{c[f'rs_xdisc_{met}|{v}']['lo']:.3f}}}"
            f"{{{c[f'rs_xdisc_{met}|{v}']['hi']:.3f}}}" for v in VIEWS) + " \\\\")
        L.append("")
    L += ["% App. supp:tab:rankstab_xt, common region (full patch not computed: --), Spearman then overlap@10"]
    for met in ("spearman", "overlap10"):
        L += rows(lambda n, c, met=met: f"{n} & " + " & ".join(
            f"\\ci{{{c[f'rs_xtemplate_{met}|{s}']['median']:.3f}}}{{{c[f'rs_xtemplate_{met}|{s}']['lo']:.3f}}}"
            f"{{{c[f'rs_xtemplate_{met}|{s}']['hi']:.3f}}}" for s in SOURCES) + " & -- & -- & -- \\\\")
        L.append("")
    (THIS / "rows.tex").write_text("\n".join(L) + "\n")


def write_md(out: dict) -> None:
    L = ["# FORMA-DGCNN and FORMA-DGCNN-Open in \"Changing the mesh\" (POST HOC / descriptive)", "",
         "Generated by `xdisc_dgcnn.py report` (definitions in the docstring; numbers in `results.json`, rows in `rows.tex`, "
         "jobs and sources in internal notes). CI: " + out["ci_rule"] + ".", "",
         "## Reproduction checks (maximum absolute difference, point and CI)", "",
         "```", json.dumps(out["reproduction"], indent=1, default=float), "```", "",
         "## The 12 cells of tab:xdisc (seed mean)", "",
         "| model | " + " | ".join(out["main_table_columns"]) + " |", "|---|" + "---|" * 12]
    for model, c in out["cells"].items():
        L.append(f"| {model} | " + " | ".join(f"{x:+.3f}" for x in c["main_table_12"]) + " |")
    L += ["", "## Per seed and mean, with CI", "", "| model | seed | cell | value | 95% CI |", "|---|---|---|---|---|"]
    for model, c in out["cells"].items():
        for s, cell in list(c["per_seed"].items()) + [("mean", c["mean"])]:
            for k, d in cell.items():
                v = d.get("delta", d.get("median"))
                L.append(f"| {model} | {s} | {k} | {v:+.3f} | [{d['lo']:+.3f}, {d['hi']:+.3f}] |")
    (THIS / "results.md").write_text("\n".join(L) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("xdisc", "rs", "ctctl", "ctall", "ctopen", "report"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, choices=SEEDS_O)
    a = p.parse_args()
    if a.step == "ctctl":
        ctctl(a.seed, a.workers)
    elif a.step == "report":
        report()
    else:
        {"xdisc": xdisc, "rs": rs_xdisc, "ctall": ctall, "ctopen": ctopen}[a.step](a.workers)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""supp:tab:compmech: FORMA rows (c = 1 and calibrated c) and Rigid ICP k = 1 in the top block, FORMA rows in the bottom block
(POST HOC, descriptive; requested on 19/11/2026). Only quantities ALREADY SAVED (embeddings and c of FORMA, vb_beta of the
fits, arguments of the composed ICP), no distance recomputed, constants unchanged.

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/supp_fill/S6_compmech/cm_forma.py run --workers 32   (cm_forma.sbatch; READS THE GT of Ava-256)
    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/supp_fill/S6_compmech/cm_forma.py tex                (rows.tex, design notes (not included))

nocrop rows of ``ma.load('ava256')`` (398,000 pairs, 200 subjects), 1,000 replicates per subject (seed 20261011), as
``composition_mech/cm.py run``. Methods and components from ``errbound/eb.py load_methods`` and ``S7_errbound/eb_fill.py
load_new`` (imported, unchanged): FORMA-Compact s1, FORMA-Full, FORMA-Open (columns of ``ma.ava_view``), FORMA-DGCNN-Open
s1234 and FORMA-DGCNN s1/s2/s3 (``fact_paired.distances`` on the saved embeddings, c of the seed); composed GNM and FLAME
fits (canonical reading) and composed rigid ICP (arguments of ``ma.comp_rows``).
Top block (Spearman FR with ``fm.replicas``; MdAE, median bias, CCC with ``ma.Pair`` / ``ma.boot``):
  * FORMA, c = 1: d_F = sqrt((S^_i - S^_j)^2 + S^_i S^_j d_P^2), the column ``form`` of ``fact_paired.distances``
    (captured from the same calls of eb/eb_fill); calibrated c: ``form_cal``;
  * Rigid ICP, k = 1: ``ma.comp_rows`` with k = 1 on the arguments of the composed ICP (S^ = estimated centroid size of the
    mesh, d^_P = d_cs / CS_ref), as the k = 1 rows of the fits.
Bottom block (definitions of cm.py, k -> c): median S^/S per mesh, OLS slope S^ ~ S, RMS ratio dS^/dS (block
"3a size" of cm.run, S^ = e^s per mesh), d_P/SR = median d_P / median SR on the pairs with SR > 0 (the "ratio of the
medians" of ``cm.shape_shrink``, uncalibrated d_P), c x d_P/SR, 1/c = median d_P of the model / median GT d_P on the
held-out pairs of ITS calibration (c = c_median of the model, pairs in ``HELDOUT``; the fits: 1/k on the 297,000 pairs of cm.py).
FORMA-DGCNN (ind): every quantity per seed and per replicate, then mean over the 3 seeds replicate by replicate (``dg_ma.seed_mean``);
CI of the mean; c x d_P/SR and 1/c = mean of the seeds.
Gate before every new number (``results.json`` with outcome OK only if all pass, otherwise stop):
  * existing rows recomputed here (<= 1e-9): GNM and FLAME k = 1 and composed, composed ICP (Spearman, MdAE, bias, CCC)
    against ``composition_mech/agreement.csv``; bottom block of GNM, FLAME, ICP against ``shrink.csv``, ``alpha.json`` and
    ``results.json`` of cm_icp_size.py (size of ICP);
  * FORMA cells already computed elsewhere, same rows and replicates (<= 1e-9): Spearman and mm of c = 1 and calibrated c
    (``FORMA``: sources per method), median S^/S against size.csv / mean.csv; ICP k = 1 against
    ``k_sensitivity/results.json`` (k = 1.0, Spearman and MdAE); c = expected constants (4 decimals);
  * in ``tex``: the existing rows regenerated (without colors) = those of ``paper/main_paper_20261118.tex`` with colors removed,
    and the ICP row of the bottom block = that of cm_icp_size.py.
Outputs here: ``results.json`` (key ``forma``; the keys of cm_icp_size.py stay), ``rows.tex`` (new rows, format
of the paper, without colors), ``design notes (not included)`` (section ``cm_forma.py`` appended at the end).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[5]
EV = REPO / "experiments/runs/evidence"
CM = EV / "posthoc/composition_mech"
sys.path.insert(0, str(THIS.parent / "S7_errbound"))
import eb_fill as ef  # noqa: E402  (read only; puts mm_agreement, composition_mech, point_variants/dgcnn on sys.path)

eb = ef.eb
PAPER = REPO / "paper/main_paper_20261118.tex"
TOL = 1e-9
SIZE = ("S_fit/S_vero mediana", "S_fit~S_vero pendenza OLS", "rapporto RMS dS_fit / dS")
RATIO = "d_P,fit/d_SR rapporto delle mediane"
STATS = ("spearman_fr", "mdae", "bias_med", "ccc")
READ = {"c1": "form", "cal": "form_cal"}                  # reading -> suffix of the columns of the sources
MMP = EV / "posthoc/mm_agreement"
DGO, DGM = EV / "dgcnn_open", EV / "posthoc/dgcnn"
# method -> (column of the sources, Spearman, mm, size)
SRC = {"compact_s1": ("factorized_s1234", EV / "ava256_conf/desc/spearman.csv", MMP / "agreement.csv", MMP / "size.csv"),
       "full": ("massive_main", EV / "massive_eval/ava256/desc/spearman.csv", MMP / "agreement.csv", MMP / "size.csv"),
       "open": ("massive_open", EV / "massive_eval/ava256/desc/spearman.csv", MMP / "agreement.csv", MMP / "size.csv"),
       "dgcnn_open": ("dgcnnopen_s1234", DGO / "ava/s1234/spearman.csv", DGO / "mm/s1234/agreement.csv",
                      DGO / "mm/s1234/size.csv"),
       **{f"dgcnn_s{k + 1}": (p, DGM / "ava/spearman.csv", DGM / "mm/agreement.csv", DGM / "mm/size.csv")
          for k, p in enumerate(ef.DG)},
       "dgcnn": ("dgcnn_media3", DGM / "ava/spearman.csv", DGM / "mm/mean.csv", DGM / "mm/mean.csv")}
SEEDS = tuple(f"dgcnn_s{k + 1}" for k in range(len(ef.DG)))
SINGLE = ("compact_s1", "full", "open", "dgcnn_open", *SEEDS)
ORDER = ("compact_s1", "full", "open", "dgcnn", "dgcnn_open")
LAB = {"compact_s1": "\\ours{Compact} s1", "full": "\\ours{Full}", "open": "\\ours{Open}",
       "dgcnn": "\\ours{DGCNN}$^{\\mathrm{ind}}$", "dgcnn_open": "\\ours{DGCNN-Open}"}
# held-out pairs of the calibration of c (c_median): Compact and DGCNN = the 297,000 synthetic pairs of the fits
# (factorized_calibration.csv, backbone_ablation/compact/calib), Full and Open = held-out of the large run, neutral views only
# (massive_eval/calib/{main,open}.json), DGCNN-Open = monitoring held-out, neutral views only (calib_e230.json)
HELDOUT = {"compact_s1": "297,000 synthetic held-out pairs (those of the fits)", "dgcnn": "297,000 synthetic held-out pairs (those of the fits), every seed",
           "full": "17,808 held-out pairs of the large run, neutral views", "open": "7,474 held-out pairs of the large run, neutral views",
           "dgcnn_open": "7,474 held-out pairs of the monitoring of the run, neutral views"}
C_ATTESO = {"compact_s1": 0.4053, "full": 0.4258, "open": 0.2686, "dgcnn_open": 0.3101, "dgcnn_s1": 0.4643,
            "dgcnn_s2": 0.4569, "dgcnn_s3": 0.4605}
FITLAB = {"gnm": "GNM fit$^\\dagger$", "flame2023": "FLAME fit$^\\dagger$", "icp": "Rigid ICP"}
CHI = {"gnm": "GNM Head fit", "flame2023": "FLAME 2023 fit", "icp": "rigid ICP (cs / CS_ref)"}
NEW_SENZA_FONTE = {("dgcnn", "c1", "mdae"), ("dgcnn", "c1", "bias_med"), ("dgcnn", "c1", "ccc")}


# ---------------------------------------------------------------------------------------------- quantities

def per_mesh(Sh_i: np.ndarray, Sh_j: np.ndarray, X: dict) -> np.ndarray:
    """S^ per mesh from the nocrop pairs; NaN for the meshes outside the rows (crop)."""
    rows = X["rows"]
    ia, ib = X["ia"][rows], X["ib"][rows]
    S = np.full(len(X["keys"]), np.nan)
    S[ia], S[ib] = Sh_i, Sh_j
    if not (np.array_equal(S[ia], Sh_i) and np.array_equal(S[ib], Sh_j)):
        raise SystemExit("S^ not unique per mesh")
    return S


def size_reps(Sx: np.ndarray, X: dict, W: list) -> dict:
    """Block "3a size" of cm.run for a size per mesh Sx: replicates (1 + B) of the three quantities (= cm_icp_size)."""
    import cm
    M, cnt, rows = X["mesh"], X["counts"], X["rows"]
    ia, ib = X["ia"][rows], X["ib"][rows]
    Si, Sj = M["S_ref"][ia], M["S_ref"][ib]
    sel = (M["topo"] != "crop") & np.isfinite(Sx)
    xs, ys, sub = M["S_ref"][sel], Sx[sel], M["subj"][sel]
    Wm = [cc_[sub].astype(np.float64) for cc_ in cnt]

    def ols(w):
        mx, my = w @ xs / w.sum(), w @ ys / w.sum()
        return (w @ ((xs - mx) * (ys - my))) / (w @ ((xs - mx) ** 2))
    dSf2, dS2 = (Sx[ia] - Sx[ib]) ** 2, (Si - Sj) ** 2
    out = dict(zip(SIZE, (cm.boot_med(ys / xs, Wm), np.asarray([ols(w) for w in Wm]),
                          np.sqrt(np.asarray([(w @ dSf2) / (w @ dS2) for w in W])))))
    out["n_mesh"] = int(sel.sum())
    return out


def ratio_reps(dp: np.ndarray, sr: np.ndarray, W: list) -> tuple[np.ndarray, int]:
    """Median d_P / median SR on the pairs with SR > 0, per replicate (``cm.shape_shrink``, ratio of the medians)."""
    import cm
    q = sr > 0
    Wq = [w[q] for w in W]
    return cm.boot_med(dp[q], Wq) / cm.boot_med(sr[q], Wq), int(q.sum())


def rec(x: np.ndarray) -> dict:
    import ma
    lo, hi = ma.ci(x)
    return {"valore": float(x[0]), "lo": lo, "hi": hi}


def dev(r: dict, v) -> float:
    return float(max(abs(r["valore"] - v[0]), abs(r["lo"] - v[1]), abs(r["hi"] - v[2])))


# ---------------------------------------------------------------------------------------------- sources

def src_sp(path: Path, col: str):
    import pandas as pd
    s = pd.read_csv(path)
    s = s[(s["dominio"] == "ava256") & (s["gt"] == "fr") & (s["insieme_righe"] == "nocrop") & (s["colonna"] == col)]
    for k in ("passo", "lettura"):
        if k in s:
            s = s[s[k] == "confirmatory (+inf)"]
    return s[["rho", "ic_lo", "ic_hi"]].to_numpy(np.float64)[0] if len(s) == 1 else None


def src_tab(path: Path, col: str, stat: str, insieme: str):
    """Row (value, lo, hi) of agreement.csv / size.csv (rows / level) or mean.csv (set)."""
    import pandas as pd
    q = pd.read_csv(path)
    q = q[(q["dominio"] == "ava256") & (q["colonna"] == col) & (q["stat"] == stat)]
    k = next(c for c in ("righe", "livello", "insieme") if c in q)
    q = q[q[k] == insieme]
    return q[["valore", "lo", "hi"]].to_numpy(np.float64)[0] if len(q) == 1 else None


# ---------------------------------------------------------------------------------------------- run

def run(workers: int) -> None:
    import pandas as pd
    import ma
    eb.selftest()
    ma.selftest()
    t0 = time.time()
    cap, _cr = {}, ma.comp_rows

    def comp_rows(Sa, Sb, dcs, k, cs_ref):                 # as eb.run: arguments of the composed ICP
        cap.setdefault(float(k), (Sa, Sb, dcs, k, cs_ref))
        return _cr(Sa, Sb, dcs, k, cs_ref)

    ma.comp_rows = comp_rows
    ns = ma.setup()
    X = ma.load("ava256", ns)
    import conf_common as cc
    sj = json.loads(cc.rp(cc.load(ma.AVA_SPEC)["gt"]["sr"]).with_suffix(".json").read_text())
    if sj.get("gt") != "sr" or "Procrustes" not in sj.get("units", ""):
        raise SystemExit(f"SR GT of Ava: {sj}")
    rows = X["rows"]
    a, b, cnt = X["sa"][rows], X["sb"][rows], X["counts"]
    W = [c_[a] * c_[b] for c_ in cnt]
    y = X["gt"][rows]
    sr = X["gt_sr"][rows] * float(sj["dP_per_unit"])
    # the outputs of fact_paired.distances of the calls of eb / eb_fill (DGCNN-Open, then DGCNN s1..s3): the column form
    seen, _dist = [], ns["fp"].distances

    def distances(*a_, **k_):
        o = _dist(*a_, **k_)
        seen.append(o)
        return o

    ns["fp"].distances = distances
    M = {**eb.load_methods(X, ns, rows, cap), **ef.load_new(X, ns, rows)}
    ns["fp"].distances = _dist
    if len(seen) != 1 + len(SEEDS):
        raise SystemExit(f"{len(seen)} calls of fact_paired.distances, expected {1 + len(SEEDS)}")
    shape = {}
    for m, o in zip(("dgcnn_open", *SEEDS), seen):
        if not np.array_equal(o["form_cal"][rows], M[m][0]):
            raise SystemExit(f"{m}: captured form_cal different from that of eb / eb_fill")
        shape[m] = (o["form"][rows], o["shape"][rows])
    for m in ("compact_s1", "full", "open"):
        p = SRC[m][0]
        if not np.array_equal(X["cols"][f"{p}|form_cal"][rows], M[m][0]):
            raise SystemExit(f"{m}: form_cal different from that of eb_fill / eb")
        shape[m] = (X["cols"][f"{p}|form"][rows], X["cols"][f"{p}|shape"][rows])
    ctrl = {"stamp": ma.stamp(), "n_righe": int(len(rows)), "n_soggetti": X["n_subj"], "seme_replicates": X["seed"],
            "replicates": len(cnt) - 1, "costanti": {m: float(M[m][4]) for m in M}}
    G = {"c_attese": {m: [round(float(M[m][4]), 4), v] for m, v in C_ATTESO.items()}}
    bad = [m for m, (x, v) in G["c_attese"].items() if x != v]
    for m in SINGLE:                                       # d_F(c = 1) and d_F(c) rebuilt from S^, d_P
        d1, dp = shape[m]
        _, Sh_i, Sh_j, x, c = M[m]
        G[f"{m}|form_ricostruita"] = float(np.abs(np.sqrt((Sh_i - Sh_j) ** 2 + Sh_i * Sh_j * dp ** 2) - d1).max())
        G[f"{m}|x_vs_c_dP"] = float(np.abs(c * dp - x).max())
        bad += [k for k in (f"{m}|form_ricostruita", f"{m}|x_vs_c_dP") if not G[k] <= TOL]
        if not all(np.isfinite(v).all() for v in (d1, dp)):
            bad.append(f"{m}|non finiti")

    # columns: FORMA c = 1 / c cal., fits k = 1 and composed (existing rows), ICP k = 1 and composed
    cols = {}
    for m in SINGLE:
        cols[f"{m}|c1"], cols[f"{m}|cal"] = shape[m][0], M[m][0]
    for m in ("gnm", "flame2023"):
        _, Sh_i, Sh_j, x, k = M[m]
        cols[f"{m}|k1"] = np.sqrt((Sh_i - Sh_j) ** 2 + Sh_i * Sh_j * (x / k) ** 2)
        cols[f"{m}|composta"] = M[m][0]
    k_icp = float(ns["fp"].calibration_bl()["icp_cs"])
    Sa, Sb, dcs, _, cs_ref = cap[k_icp]
    cols["icp|k1"] = _cr(np.asarray(Sa), np.asarray(Sb), np.asarray(dcs, np.float64), 1.0, cs_ref)[rows]
    cols["icp|composta"] = M["icp"][0]
    names = list(cols)
    t1 = time.time()
    Vs = ns["fm"].replicas(cols, {"fr": y, "sr": sr}, a, b, cnt, {("nocrop", "-"): np.arange(len(rows))}, names,
                           workers)[:, 0, 0]
    print(f"[cm-forma] Spearman of {len(names)} columns in {time.time() - t1:.0f}s", flush=True)
    si = {s: k for k, s in enumerate(ma.STATS)}
    R = {}
    for k, c_ in enumerate(names):
        V = ma.boot(ma.Pair(cols[c_], y), a, b, cnt)
        R[c_] = {"spearman_fr": Vs[:, k], **{s: V[:, si[s]] for s in STATS[1:]}}
    for r in READ:                                         # FORMA-DGCNN (ind): mean of the seeds replicate by replicate
        R[f"dgcnn|{r}"] = {s: np.mean([R[f"{p}|{r}"][s] for p in SEEDS], axis=0) for s in STATS}

    # bottom block: size per mesh, d_P / SR
    B = {}
    for m in SINGLE:
        _, Sh_i, Sh_j, _, c = M[m]
        Sm = per_mesh(Sh_i, Sh_j, X)
        if m in ("compact_s1", "full", "open"):
            p, sel = SRC[m][0], np.isfinite(Sm)
            G[f"{m}|S_mesh_vs_ma"] = float(np.abs(Sm[sel] - X["mesh"]["S"][p][sel]).max())
            bad += [] if G[f"{m}|S_mesh_vs_ma"] <= TOL else [f"{m}|S_mesh_vs_ma"]
        rr, nq = ratio_reps(shape[m][1], sr, W)
        B[m] = {**size_reps(Sm, X, W), RATIO: rr, "c_x": c * rr, "uno_su_c": np.full(len(rr), 1 / c), "n_SR_pos": nq}
    B["dgcnn"] = {k: np.mean([B[p][k] for p in SEEDS], axis=0) for k in (*SIZE, RATIO, "c_x", "uno_su_c")}
    B["dgcnn"].update(n_mesh=B[SEEDS[0]]["n_mesh"], n_SR_pos=B[SEEDS[0]]["n_SR_pos"])
    al = json.loads((CM / "alpha.json").read_text())
    for m in ("gnm", "flame2023", "icp"):                  # existing rows of the bottom block
        _, Sh_i, Sh_j, x, k = M[m]
        rr, nq = ratio_reps(x / k, sr, W)
        B[m] = {**size_reps(per_mesh(Sh_i, Sh_j, X), X, W), RATIO: rr, "c_x": k * rr,
                "uno_su_c": np.full(len(rr), al[m]["tutti"]["uno_su_k"]), "n_SR_pos": nq}

    # gate: existing rows against the sources
    A = pd.read_csv(CM / "agreement.csv").set_index(["colonna", "stat"])
    for c_ in ("gnm|k1", "gnm|composta", "flame2023|k1", "flame2023|composta", "icp|composta"):
        for s in STATS:
            G[f"esistente|{c_}|{s}"] = dev(rec(R[c_][s]), A.loc[(c_, s), ["valore", "lo", "hi"]].to_numpy(np.float64))
    S = pd.read_csv(CM / "shrink.csv").set_index(["chi", "grandezza"])
    old = json.loads((THIS / "results.json").read_text())["methods"]["Rigid ICP (estimated size della composition)"]
    for m in ("gnm", "flame2023", "icp"):
        for g in SIZE:
            ref = S.loc[(CHI[m], g)] if m != "icp" else old[g]
            G[f"esistente|{m}|{g}"] = dev(rec(B[m][g]), [ref["valore"], ref["lo"], ref["hi"]])
        ref = S.loc[(CHI[m], RATIO)]
        G[f"esistente|{m}|{RATIO}"] = dev(rec(B[m][RATIO]), ref[["valore", "lo", "hi"]].to_numpy(np.float64))
        G[f"esistente|{m}|k_x"] = abs(float(B[m]["c_x"][0]) - float(ref["k_x_valore"]))
    ks = json.loads((EV / "posthoc/k_sensitivity/results.json").read_text())["methods"]["icp"]["curva"]
    k1 = next(r for r in ks if r["k"] == 1.0)
    for s in ("spearman", "mdae"):
        G[f"ksens|icp|k1|{s}"] = dev(rec(R["icp|k1"]["spearman_fr" if s == "spearman" else "mdae"]),
                                    [k1[s]["valore"], k1[s]["lo"], k1[s]["hi"]])
    # gate: FORMA cells already computed elsewhere
    senza = []
    for m in (*SINGLE, "dgcnn"):
        p, fsp, fmm, fsz = SRC[m]
        for r, suf in READ.items():
            col = f"{p}|{suf}"
            for s in STATS:
                v = src_sp(fsp, col) if s == "spearman_fr" else src_tab(fmm, col, s, "nocrop")
                if v is None:
                    senza.append(f"{m}|{r}|{s}")
                    continue
                G[f"fonte|{m}|{r}|{s}"] = dev(rec(R[f"{m}|{r}"][s]), v)
        v = src_tab(fsz, p, "ratio_med", "per_mesh")
        if v is None:
            senza.append(f"{m}|S/S")
        else:
            G[f"fonte|{m}|S/S"] = dev(rec(B[m][SIZE[0]]), v)
    bad += [f"without source: {k}" for k in senza if tuple(k.split("|")) not in NEW_SENZA_FONTE]
    bad += [k for k, v in G.items() if isinstance(v, float) and not v <= TOL]
    ctrl.update(senza_fonte=senza, secondi=time.time() - t0)
    esito = "OK" if not bad else "REPRODUCTION FAILED"
    print(f"[cm-forma] gate: {json.dumps(G, default=float)}", flush=True)
    out = {"label": "POST HOC, DESCRIPTIVE", "esito": esito, "falliti": bad, "ctrl": ctrl, "gate": G,
           "definizioni": __doc__,
           "alto": {c_: {s: rec(v) for s, v in R[c_].items()} for c_ in R},
           "basso": {m: {k: (rec(v) if isinstance(v, np.ndarray) else v) for k, v in B[m].items()} for m in B}}
    res = json.loads((THIS / "results.json").read_text())
    res["forma"] = out
    (THIS / "results.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(f"[cm-forma] {esito} {bad}", flush=True)
    if bad:
        raise SystemExit(f"[cm-forma] {esito}: {bad}")


# ---------------------------------------------------------------------------------------------- tex

def ci(r: dict, d: int = 2, sign: bool = False) -> str:
    f = (lambda v: f"{v:+.{d}f}".replace("-", "$-$")) if sign else (lambda v: f"{v:.{d}f}".replace("-", "$-$"))
    return f"\\ci{{{f(r['valore'])}}}{{{f(r['lo'])}}}{{{f(r['hi'])}}}"              # as cm.tex


def top(lab: str, read: str, const: str, r: dict) -> str:
    return (f"  {lab} & {read} & {const} & {ci(r['spearman_fr'], 3)} & {ci(r['mdae'])} & {ci(r['bias_med'], sign=True)} & "
            f"{ci(r['ccc'], 3)} \\\\")


def bottom(lab: str, r: dict) -> str:
    return (f"  {lab} & " + " & ".join(ci(r[g], 3) for g in (*SIZE, RATIO)) +
            f" & {r['c_x']['valore']:.3f} & {r['uno_su_c']['valore']:.3f} \\\\")


def tex() -> None:
    res = json.loads((THIS / "results.json").read_text())
    F = res["forma"]
    if F["esito"] != "OK":
        raise SystemExit(f"results.json: {F['esito']}")
    H, Bo, c = F["alto"], F["basso"], F["ctrl"]["costanti"]
    cs = {m: f"$c{{=}}{c[m]:.3f}$" for m in SINGLE}
    cs["dgcnn"] = f"$c{{=}}{min(c[p] for p in SEEDS):.3f}$--${max(c[p] for p in SEEDS):.3f}$"
    # existing rows regenerated against the paper (colors removed) and the ICP row of cm_icp_size.py
    txt = PAPER.read_text()
    blk = txt[txt.index("\\label{supp:tab:compmech}"):]
    blk = [re.sub(r"\\cellcolor\{[^}]*\}", "", x) for x in blk[:blk.index("\\end{table*}")].splitlines()]
    mine = [top(FITLAB[m], "$k{=}1$", "$k{=}1$", H[f"{m}|k1"]) for m in ("gnm", "flame2023")] + \
        [top(FITLAB[m], "composed", f"$k{{=}}{c[m]:.3f}$", H[f"{m}|composta"]) for m in ("gnm", "flame2023", "icp")] + \
        [bottom(FITLAB[m], Bo[m]) for m in ("gnm", "flame2023")]
    chk = {x.split(" & ")[0].strip() + " | " + x.split(" & ")[1]: x in blk for x in mine}
    icp_old = next(x for x in blk if x.lstrip().startswith("Rigid ICP & -- & -- & -- & "))
    o = res["methods"]["Rigid ICP (estimated size della composition)"]
    icp_old = icp_old.replace("Rigid ICP & -- & -- & -- & ", "Rigid ICP & " + " & ".join(ci(o[g], 3) for g in SIZE) + " & ", 1)
    icp_new = bottom(FITLAB["icp"], Bo["icp"])
    chk["Rigid ICP | bottom block (cm_icp_size.py)"] = icp_new == icp_old
    ok = all(chk.values())
    for k, v in chk.items():
        if not v:
            print(f"[cm-forma] existing row different from the paper: {k}", flush=True)
    L = ["% supp:tab:compmech (POST HOC, descriptive): new rows, format of the paper, without rank colors (to be redone with the new rows)",
         "% top block, FORMA rows (proposed position: before GNM fit; DGCNN = mean of the 3 seeds per replicate):"]
    for m in ORDER:
        L += [top(LAB[m], "$c{=}1$", "$c{=}1$", H[f"{m}|c1"]) + "  % new",
              top(LAB[m], "calibrated $c$", cs[m], H[f"{m}|cal"]) + "  % new"]
    L += ["% top block, between Rigid ICP direct $\\times\\alpha$ and Rigid ICP composed:",
          top(FITLAB["icp"], "$k{=}1$", "$k{=}1$", H["icp|k1"]) + "  % new",
          "% caption (1/c held-out): for FORMA, $1/c$ is computed on the held-out pairs used to calibrate $c$: the 297{,}000 synthetic pairs of the fits for FORMA-Compact and FORMA-DGCNN, 17{,}808 neutral-view pairs for FORMA-Full and 7{,}474 for FORMA-Open and FORMA-DGCNN-Open.",
          "% bottom block, FORMA rows (before GNM fit; last two columns: c x d_P/SR and 1/c held-out):"]
    L += [bottom(LAB[m], Bo[m]) + "  % new" for m in ORDER]
    L += ["% bottom block, Rigid ICP row (the three size cells of cm_icp_size.py):", icp_new]
    if ok:
        (THIS / "rows.tex").write_text("\n".join(L) + "\n")
    # PROVENANCE: section of cm_forma.py at the end (regenerated)
    G = F["gate"]
    gmax = max(v for v in G.values() if isinstance(v, float))
    P = ["## cm_forma.py: FORMA rows and Rigid ICP k = 1 (POST HOC, descriptive)", "",
         f"pre-existing values reproduced: {'yes' if ok else 'no'} (rows of the paper regenerated identical, colors removed: "
         f"{sum(chk.values())}/{len(chk)}; numerical gates {sum(isinstance(v, float) for v in G.values())}, maximum gap "
         f"{gmax:.1e}, against composition_mech/agreement.csv, shrink.csv, alpha.json, results.json of cm_icp_size.py, "
         f"k_sensitivity/results.json and the sources of FORMA; cells without source, new: {', '.join(F['ctrl']['senza_fonte'])}).", "",
         f"Script `cm_forma.py` (+ `cm_forma.sbatch`), HEAD {F['ctrl']['stamp']['commit']} of {F['ctrl']['stamp']['data']}. "
         f"Rows: {F['ctrl']['n_righe']:,} nocrop pairs of Ava-256, {F['ctrl']['n_soggetti']} subjects; "
         f"{F['ctrl']['replicates']} replicates per subject, seed {F['ctrl']['seme_replicates']} (those of the existing rows). "
         "95% percentile CI. FORMA-DGCNN (ind): mean of the seeds 1234, 2345, 3456 replicate by replicate (CI of the mean, without "
         "the variation between seeds). 1/c: held-out of the calibration of c of each model: Compact s1 and DGCNN the 297,000 synthetic pairs of the fits; Full 17,808, Open 7,474, DGCNN-Open 7,474 pairs (different sets, neutral views only).", "",
         "| row | column | value [95% CI] | n | script | input |", "|---|---|---|---|---|---|"]
    inp = {"compact_s1": "embeddings and c of `factorized_s1234` (spec of Ava-256, ma.ava_view)",
           "full": "embeddings and c of `massive_main` (massive_eval/ava256/spec.json, ma.ava_view)",
           "open": "embeddings and c of `massive_open` (massive_eval/ava256/spec.json, ma.ava_view)",
           "dgcnn": "DGCNN embeddings s1234/s2345/s3456 (posthoc/dgcnn/ava/embed) + c_median of the seed (backbone_ablation/compact/calib)",
           "dgcnn_open": "embeddings dgcnnopen_s1234 (dgcnn_open/ava/embed) + c_median of calib_e230.json"}
    n2 = f"{F['ctrl']['n_righe']} pairs, {F['ctrl']['n_soggetti']} subjects"

    def cell(r, d=3):
        return f"{r['valore']:.{d + 1}f} [{r['lo']:.{d + 1}f}, {r['hi']:.{d + 1}f}]"
    for m in ORDER:
        n = n2 + (", 3 seeds" if m == "dgcnn" else "")
        for r, rl in (("c1", "c = 1"), ("cal", "calibrated c")):
            for s, sl in zip(STATS, ("Spearman FR", "|d-FR| mm", "Bias mm", "CCC")):
                P.append(f"| {LAB[m]}, {rl} | {sl} | {cell(H[f'{m}|{r}'][s])} | {n} | cm_forma.py | {inp[m]}; FR GT of Ava-256 |")
    for s, sl in zip(STATS, ("Spearman FR", "|d-FR| mm", "Bias mm", "CCC")):
        P.append(f"| Rigid ICP, k = 1 | {sl} | {cell(H['icp|k1'][s])} | {n2} | cm_forma.py | arguments of ma.comp_rows "
                 f"of the composed ICP (estimated centroid size, d_cs / CS_ref), k = 1 |")
    for m in ORDER:
        r = Bo[m]
        for g, gl, n in ((SIZE[0], "S^/S", f"{r['n_mesh']} nocrop meshes"), (SIZE[1], "Slope S^~S", f"{r['n_mesh']} nocrop meshes"),
                         (SIZE[2], "RMS ratio dS^/dS", n2), (RATIO, "d_P/SR", f"{r['n_SR_pos']} pairs with SR > 0")):
            P.append(f"| {LAB[m]} (bottom) | {gl} | {cell(r[g])} | {n} | cm_forma.py | {inp[m]}; centroid size and SR GT of Ava-256 |")
        P.append(f"| {LAB[m]} (bottom) | c x d_P/SR | {r['c_x']['valore']:.4f} (point) | {r['n_SR_pos']} pairs with SR > 0 | "
                 f"cm_forma.py | {inp[m]} |")
        P.append(f"| {LAB[m]} (bottom) | 1/c (held-out) | {r['uno_su_c']['valore']:.4f} | {HELDOUT[m]} | "
                 f"cm_forma.py | c of the model (c_median: median GT d_P / median d_P on the held-out) |")
    prov = THIS / "design notes (not included)"
    head = prov.read_text().split("\n## cm_forma.py")[0].rstrip("\n")
    prov.write_text(head + "\n\n" + "\n".join(P) + "\n")
    print(f"[cm-forma] existing rows: {chk}; written {'rows.tex, ' if ok else ''}design notes (not included)", flush=True)
    if not ok:
        raise SystemExit("[cm-forma] existing rows different from the paper: rows.tex not written")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("run", "tex"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.stage == "run":
        run(a.workers)
    tex()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""supp:tab:errbound (S7) with FORMA-Compact s1 and s2, FORMA-Full and FORMA-DGCNN (Compact recipe, mean of the 3 seeds per
replicate) next to the existing rows (POST HOC, DESCRIPTIVE; requested by the authors on 18/11/2026).

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/supp_fill/S7_errbound/eb_fill.py run   (eb_fill.sbatch; READS THE GT of Ava-256)
    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/supp_fill/S7_errbound/eb_fill.py tex   (rows.tex and design notes (not included) from results.json)

Definitions, rows (nocrop of ``ma.load('ava256')``, 398,000 pairs), replicates (seed 20261011, 1,000) and statistics of
``errbound/eb.py`` (imported: ``terms``, ``selftest``, ``load_methods``, ``SRC``), no new computation:
  * FORMA-Compact s1/s2 and FORMA-Full: columns ``<p>|Sa/Sb/shape/form_cal`` of ``ma.ava_view`` and c of the spec, x = c d_P
    (as FORMA-Open in eb.py);
  * FORMA-DGCNN s1/s2/s3: embeddings of ``ava_embed.OUT`` and c_median of ``ava_embed.CALIB`` (as ``dg_ma.ava_view``),
    ``fact_paired.distances``;
  * FORMA-DGCNN (mean): every quantity of the table (shares of the terms included) computed per seed and per replicate, then
    averaged across the 3 seeds replicate by replicate (as ``dg_ma.seed_mean``); 95% percentile CI of the mean. Maxima of SR,
    k d^_P and effective constant: the maximum across the seeds.
Gate before any new number (as eb.py): MdAE [CI] of every d against the source <= 1e-9 (also the mean of the seeds against
``dgcnn/mm/mean.csv``) and rebuilt d = column; then the values of the 5 existing rows against ``errbound/results.json``
(<= 1e-9) and, in ``tex``, their LaTeX rows against those of the paper. Outputs here: ``results.json``, ``rows.tex``,
``design notes (not included)``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[5]
EV = REPO / "experiments/runs/evidence"
sys.path.insert(0, str(EV / "posthoc/errbound"))
import eb  # noqa: E402  (puts mm_agreement, composition_mech, point_variants/dgcnn on sys.path)

PAPER = REPO / "paper/main_paper_20261118.tex"
TOL = 1e-9
DG = tuple(f"factorizeddgcnnpurenative_s{s}" for s in (1234, 2345, 3456))
MA_SRC = EV / "posthoc/mm_agreement/agreement.csv"
DG_SRC = EV / "posthoc/dgcnn/mm"
# new method -> (label, column, source of the MdAE, MdAE printed in the paper; DGCNN per seed: "1.11--1.13")
NEW = {"compact_s1": ("FORMA-Compact s1", "factorized_s1234", MA_SRC, 1.06),
       "compact_s2": ("FORMA-Compact s2", "factorized_s2345", MA_SRC, 1.07),
       "full": ("FORMA-Full", "massive_main", MA_SRC, 0.87),
       **{f"dgcnn_s{k + 1}": (f"FORMA-DGCNN s{k + 1}", p, DG_SRC / "agreement.csv", v)
          for k, (p, v) in enumerate(zip(DG, (1.12, 1.13, 1.11)))}}
ORDER = ("compact_s1", "compact_s2", "full", "open", "dgcnn", "dgcnn_open", "gnm", "flame2023", "icp")
OLD = ("open", "dgcnn_open", "gnm", "flame2023", "icp")
LAB = {"compact_s1": "\\ours{Compact} s1", "compact_s2": "\\ours{Compact} s2", "full": "\\ours{Full}",
       "open": "\\ours{Open}", "dgcnn": "\\ours{DGCNN}$^{\\mathrm{ind}}$", "dgcnn_open": "\\ours{DGCNN-Open}",
       "gnm": "GNM fit$^\\dagger$", "flame2023": "FLAME fit$^\\dagger$", "icp": "Rigid ICP"}
TOP = ("quota_condizione", "bound|mediana_B1", "bound|mediana_rapporto", "bound|taglia", "bound|forma")
BOT = ("descr|mediana_B1", "descr|mediana_rapporto", "descr|taglia_diff", "descr|forma")
COLS = {"quota_condizione": "Conditions (%)", "bound|mediana_B1": "B', mm", "bound|mediana_rapporto": "|d-FR'|/B'",
        "bound|taglia": "Size i+j, mm (share)", "bound|forma": "Shape, mm (share)", "descr|mediana_B1": "Median, mm",
        "descr|mediana_rapporto": "Median ratio", "descr|taglia_diff": "Size difference, mm (share)",
        "descr|forma": "Shape, mm (share)"}


def load_new(X: dict, ns: dict, rows: np.ndarray) -> dict:
    """method -> (d, S^_i, S^_j, x, constant) on the rows, for the new models."""
    import ava_embed as ae
    import conf_eval as ce                                 # on sys.path from ma.ava_view
    out = {}
    for m in ("compact_s1", "compact_s2", "full"):
        p = NEW[m][1]
        c = X["ctrl"][f"{p}|c"]
        out[m] = (X["cols"][f"{p}|form_cal"][rows], X["cols"][f"{p}|Sa"][rows], X["cols"][f"{p}|Sb"][rows],
                  c * X["cols"][f"{p}|shape"][rows], c)
    for k, p in enumerate(DG):                             # as dg_ma.ava_view, compact branch
        e = json.loads((ae.OUT / p / "embed.json").read_text())
        Z, ck = ce.embeddings(Path(e["npz"]), SimpleNamespace(keys=X["keys"]))
        cal = json.loads((ae.CALIB / p / "calib.json").read_text())
        if "checkpoint" in cal and Path(ck).resolve() != (REPO / cal["checkpoint"]).resolve():
            raise SystemExit(f"{p}: embeddings with checkpoint {ck}, calibration of {cal['checkpoint']}")
        c = float(cal["c_median"])
        o = ns["fp"].distances(Z, X["ia"], X["ib"], ck, (c, c))
        out[f"dgcnn_s{k + 1}"] = (o["form_cal"][rows], o["Sa"][rows], o["Sb"][rows], c * o["shape"][rows], c)
    return out


def replicas(d, Sh_i, Sh_j, x, fr1, S_i, S_j, sr, W) -> tuple[dict, dict]:
    """The quantities of eb.run per replicate (1 + B) of a method, and its checks."""
    import cm
    e = np.abs(d - fr1)
    T = eb.terms(Sh_i, Sh_j, x, S_i, S_j, sr)
    B, B2 = T["taglia"] + T["forma"], T["taglia_diff"] + T["forma"]
    cond = (x <= 1) & (sr <= 1)
    # sanity as eb.run: the bound holds by construction where the conditions hold
    assert (e[cond] <= B[cond] + 1e-9).all(), f"|d - FR'| > B' su {int((e[cond] > B[cond] + 1e-9).sum())} pairs"
    assert (B > 0).all() and (B2 > 0).all(), "B' zero"
    med = {n: cm.boot_med(t, W) for n, t in T.items()}
    Bm, B2m = cm.boot_med(B, W), cm.boot_med(B2, W)
    R = {"quota_condizione": np.asarray([(w @ cond.astype(np.float64)) / w.sum() for w in W]),
         "bound|mediana_B1": Bm, "bound|mediana_rapporto": cm.boot_med(e / B, W),
         "bound|mediana_taglia": med["taglia"], "bound|quota_taglia": med["taglia"] / Bm,
         "bound|mediana_forma": med["forma"], "bound|quota_forma": med["forma"] / Bm,
         "descr|mediana_B1": B2m, "descr|mediana_rapporto": cm.boot_med(e / B2, W),
         "descr|mediana_taglia_diff": med["taglia_diff"], "descr|quota_taglia_diff": med["taglia_diff"] / B2m,
         "descr|mediana_forma": med["forma"], "descr|quota_forma": med["forma"] / B2m}
    xm = float(np.maximum(x, sr).max())
    C = {"n_fuori_condizione": int((~cond).sum()), "max_SR": float(sr.max()), "max_kdP": float(x.max()),
         "costante_effettiva": float(1 / np.sqrt(1 - xm ** 2 / 4))}
    return R, C


def run() -> None:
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
    S = X["mesh"]["S_ref"]
    S_i, S_j = S[X["ia"][rows]], S[X["ib"][rows]]
    fr1 = np.sqrt((S_i - S_j) ** 2 + S_i * S_j * sr ** 2)
    M = {**eb.load_methods(X, ns, rows, cap), **load_new(X, ns, rows)}
    src = {**eb.SRC, **{m: (lab, s, {"colonna": f"{p}|form_cal", "righe": "nocrop"}, v) for m, (lab, p, s, v) in NEW.items()}}
    ctrl = {"stamp": ma.stamp(), "n_righe": int(len(rows)), "n_soggetti": X["n_subj"], "seme_replicates": X["seed"],
            "replicates": len(cnt) - 1, "costanti": {m: float(v[4]) for m, v in M.items()}}

    # 0. reproduction gate (MdAE against the sources), as eb.run, before any new number
    G, Vd = {}, {}
    for m, (lab, s, filt, printed) in src.items():
        d, Sh_i, Sh_j, x, _ = M[m]
        if not all(np.isfinite(v).all() for v in (d, Sh_i, Sh_j, x)):
            raise SystemExit(f"{m}: non-finite values on the nocrop rows")
        V = Vd[m] = ma.boot(ma.Pair(d, y), a, b, cnt)[:, ma.STATS.index("mdae")]
        q = pd.read_csv(s).query("dominio == 'ava256' and stat == 'mdae'")
        for col, val in filt.items():
            q = q[q[col] == val]
        if len(q) != 1:
            raise SystemExit(f"{m}: {len(q)} MdAE rows in {s}")
        q = q.iloc[0]
        G[m] = {"label": lab, "fonte": str(s.relative_to(REPO)), "mdae": [float(V[0]), *ma.ci(V)],
                "scarto_vs_fonte": float(max(abs(V[0] - q["valore"]), abs(ma.ci(V)[0] - q["lo"]), abs(ma.ci(V)[1] - q["hi"]))),
                "printed": printed, "arrotondato_ok": f"{V[0]:.2f}" == f"{printed:.2f}",
                "d_ricostruita_max_abs": float(np.abs(np.sqrt((Sh_i - Sh_j) ** 2 + Sh_i * Sh_j * x ** 2) - d).max())}
    x = np.mean([Vd[f"dgcnn_s{k + 1}"] for k in range(len(DG))], axis=0)
    q = pd.read_csv(DG_SRC / "mean.csv").query("dominio == 'ava256' and insieme == 'nocrop' and stat == 'mdae' and "
                                                "colonna == 'dgcnn_media3|form_cal'").iloc[0]
    G["dgcnn"] = {"label": "FORMA-DGCNN (mean of 3 seeds)", "fonte": str((DG_SRC / "mean.csv").relative_to(REPO)),
                  "mdae": [float(x[0]), *ma.ci(x)], "scarto_vs_fonte": float(max(
                      abs(x[0] - q["valore"]), abs(ma.ci(x)[0] - q["lo"]), abs(ma.ci(x)[1] - q["hi"]))),
                  "printed": 1.12, "arrotondato_ok": f"{x[0]:.2f}" == "1.12", "d_ricostruita_max_abs": 0.0}
    for m, r in G.items():
        print(f"[eb-fill] reproduction {m}: {r}", flush=True)
    bad = [m for m, r in G.items() if not (r["scarto_vs_fonte"] <= TOL and r["arrotondato_ok"]
                                           and r["d_ricostruita_max_abs"] <= 1e-9)]
    if bad:
        (THIS / "results.json").write_text(json.dumps({"ctrl": ctrl, "reproduction": G, "esito": "REPRODUCTION FAILED"},
                                                      indent=1) + "\n")
        raise SystemExit(f"[eb-fill] reproduction NOT passed: {bad}; no new numbers")

    # 1. quantities per replicate; FORMA-DGCNN = mean of the 3 seeds replicate by replicate
    R, C = {}, {}
    for m, (d, Sh_i, Sh_j, x, _) in M.items():
        R[m], C[m] = replicas(d, Sh_i, Sh_j, x, fr1, S_i, S_j, sr, W)
    seeds = [f"dgcnn_s{k + 1}" for k in range(len(DG))]
    R["dgcnn"] = {k: np.mean([R[s][k] for s in seeds], axis=0) for k in R[seeds[0]]}
    C["dgcnn"] = {"n_fuori_condizione": int(sum(C[s]["n_fuori_condizione"] for s in seeds)),
                  **{k: max(C[s][k] for s in seeds) for k in ("max_SR", "max_kdP", "costante_effettiva")}}

    def rec(v):
        lo, hi = ma.ci(v)
        return {"valore": float(v[0]), "lo": lo, "hi": hi}

    out = {m: {"label": G[m]["label"], "n_seeds": len(seeds) if m == "dgcnn" else 1,
               "values": {k: rec(v) for k, v in R[m].items()}, "controlli": C[m], "reproduction_mdae": G[m]}
           for m in R}
    # 2. the existing rows against errbound/results.json
    old = json.loads((EV / "posthoc/errbound/results.json").read_text())["methods"]
    sec = {"bound": "bound", "descr": "descriptive_taglia_diff"}
    dev = {}
    for m in OLD:
        dv = []
        for k, r in out[m]["values"].items():
            o = old[m][k] if k == "quota_condizione" else old[m][sec[k.split("|")[0]]][k.split("|")[1]]
            dv += [abs(r[z] - o[z]) for z in ("valore", "lo", "hi")]
        dev[m] = float(max(dv))
    ctrl.update(vs_errbound_results=dev, secondi=time.time() - t0)
    esito = "OK" if max(dev.values()) <= TOL else "EXISTING ROWS NOT REPRODUCED"
    (THIS / "results.json").write_text(json.dumps({"label": "POST HOC, DESCRIPTIVE", "esito": esito, "ctrl": ctrl,
                                                   "definizioni": __doc__, "methods": out}, indent=1, default=float) + "\n")
    print(f"[eb-fill] existing rows against errbound/results.json: {dev}; {esito}", flush=True)
    if esito != "OK":
        raise SystemExit(f"[eb-fill] {esito}")


def cell(r: dict, k: str, pct: bool = False) -> str:
    f = (lambda v: f"{100 * v:.0f}") if pct else (lambda v: f"{v:.2f}")
    return f"\\ci{{{f(r[k]['valore'])}}}{{{f(r[k]['lo'])}}}{{{f(r[k]['hi'])}}}"


def term(r: dict, blk: str, n: str) -> str:
    return f"{r[f'{blk}|mediana_{n}']['valore']:.2f} ({100 * r[f'{blk}|quota_{n}']['valore']:.0f}\\%)"


def lines(r: dict, lab: str) -> tuple[str, str]:
    """The two rows (block of the bound, descriptive block) in the format of eb.tex."""
    top = (f"  {lab} & {cell(r, 'quota_condizione', True)} & {cell(r, 'bound|mediana_B1')} & "
           f"{cell(r, 'bound|mediana_rapporto')} & {term(r, 'bound', 'taglia')} & {term(r, 'bound', 'forma')} \\\\")
    bot = (f"  {lab} & {cell(r, 'descr|mediana_B1')} & {cell(r, 'descr|mediana_rapporto')} & "
           f"{term(r, 'descr', 'taglia_diff')} & {term(r, 'descr', 'forma')} \\\\")
    return top, bot


def tex() -> None:
    res = json.loads((THIS / "results.json").read_text())
    if res["esito"] != "OK":
        raise SystemExit(f"results.json: {res['esito']}")
    M = res["methods"]
    L = {m: lines(M[m]["values"], LAB[m]) for m in ORDER}
    # existing rows = rows of the paper (first occurrence: block of the bound; second: descriptive)
    txt = PAPER.read_text()
    blk = txt[txt.index("\\label{supp:tab:errbound}"):]
    blk = blk[:blk.index("\\end{table*}")].splitlines()
    chk = {}
    for m in OLD:
        hits = [x for x in blk if x.startswith(f"  {LAB[m]} & ")]
        chk[m] = len(hits) == 2 and hits[0] == L[m][0] and hits[1] == L[m][1]
        if not chk[m]:
            print(f"[eb-fill] {m}: paper {hits} against {L[m]}", flush=True)
    ok = all(chk.values())
    body = ["% supp:tab:errbound, top block (bound); rows marked new are added"]
    body += [L[m][0] + ("  % new" if m not in OLD else "") for m in ORDER]
    body += ["% bottom block (not a bound)"] + [L[m][1] + ("  % new" if m not in OLD else "") for m in ORDER]
    if ok:
        (THIS / "rows.tex").write_text("\n".join(body) + "\n")
    c = res["ctrl"]
    P = ["# S7 supp:tab:errbound: provenance of the new cells (POST HOC, DESCRIPTIVE)", "",
         f"pre-existing values reproduced: {'yes' if ok else 'no'} (LaTeX rows of {', '.join(OLD)} identical to "
         f"paper/main_paper_20261118.tex: {chk}; values against errbound/results.json, maximum difference "
         f"{max(c['vs_errbound_results'].values()):.1e}; MdAE of every d against the source, maximum difference "
         f"{max(r['reproduction_mdae']['scarto_vs_fonte'] for r in M.values()):.1e}).", "",
         f"Script: `experiments/runs/evidence/posthoc/supp_fill/S7_errbound/eb_fill.py` (definitions of `errbound/eb.py`). Rows: "
         f"{c['n_righe']:,} nocrop pairs of Ava-256, {c['n_soggetti']} subjects; {c['replicates']} bootstrap replicates per "
         f"subject, seed {c['seme_replicates']} (those of the existing rows). Date {c['stamp']['data']}, HEAD "
         f"{c['stamp']['commit']}.", "",
         "FORMA-DGCNN: Compact recipe with DGCNN encoder, every quantity (the shares too) averaged across the seeds 1234, 2345, "
         "3456 replicate by replicate; 95% percentile CI of the mean (it does not include the variation across seeds). Per seed: "
         + "; ".join(f"s{k + 1} B' {M[f'dgcnn_s{k + 1}']['values']['bound|mediana_B1']['valore']:.2f}, ratio "
                     f"{M[f'dgcnn_s{k + 1}']['values']['bound|mediana_rapporto']['valore']:.2f}" for k in range(len(DG)))
         + ". No quantity of the table is undefined for the mean.", "",
         "Conditions and constant: " + "; ".join(
             f"{m} outside the condition {M[m]['controlli']['n_fuori_condizione']}, max k d_P {M[m]['controlli']['max_kdP']:.3f}, "
             f"max SR {M[m]['controlli']['max_SR']:.3f}, effective constant {M[m]['controlli']['costante_effettiva']:.3f}"
             for m in ORDER) + ".", "",
         "Input per method: Compact s1/s2, Full: columns `factorized_s1234`, `factorized_s2345`, `massive_main` of "
         "`ma.ava_view` (embeddings and c of `experiments/runs/evidence/massive_eval/ava256/spec.json` and `experiments/ava256/spec/ava256.json`), "
         "FR/SR GT and centroid size of Ava-256 (`datasets/AVA256/gt`); DGCNN: `experiments/runs/evidence/posthoc/dgcnn/ava/embed/"
         "<seed>/embed.json`, c of `experiments/runs/evidence/backbone_ablation/compact/calib/<seed>/calib.json`.", "",
         "| row | column | value [95% CI] | n | script | input |", "|---|---|---|---|---|---|"]
    for m in ORDER:
        if m in OLD:
            continue
        r, n = M[m]["values"], f"{c['n_righe']} pairs, {c['n_soggetti']} subjects" + (
            f", {M[m]['n_seeds']} seeds" if M[m]["n_seeds"] > 1 else "")
        inp = ("embeddings DGCNN s1234/s2345/s3456 + c of the seed" if m == "dgcnn" else
               f"columns `{NEW[m][1]}` of ma.ava_view + c of the spec")
        for k in TOP + BOT:
            if k == "quota_condizione" or k.split("|")[1] in ("mediana_B1", "mediana_rapporto"):
                p = k == "quota_condizione"
                v = f"{(100 if p else 1) * r[k]['valore']:.{0 if p else 4}f} [{(100 if p else 1) * r[k]['lo']:.{0 if p else 4}f}, " \
                    f"{(100 if p else 1) * r[k]['hi']:.{0 if p else 4}f}]"
            else:
                b_, t_ = k.split("|")
                v = f"{r[f'{b_}|mediana_{t_}']['valore']:.4f} (share {r[f'{b_}|quota_{t_}']['valore']:.4f})"
            blk_ = "bound" if k in TOP else "not a bound"
            P.append(f"| {LAB[m]} | {blk_}: {COLS[k]} | {v} | {n} | eb_fill.py | {inp} |")
    (THIS / "design notes (not included)").write_text("\n".join(P) + "\n")
    print(f"[eb-fill] rows of the paper reproduced: {chk}; written {'rows.tex, ' if ok else ''}design notes (not included)", flush=True)
    if not ok:
        raise SystemExit("[eb-fill] existing rows different from the paper: rows.tex not written")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("run", "tex"))
    a = p.parse_args()
    if a.stage == "run":
        run()
    tex()


if __name__ == "__main__":
    main()

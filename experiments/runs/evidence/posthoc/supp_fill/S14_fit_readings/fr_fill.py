#!/usr/bin/env python3
"""supp:tab:fit_readings (S14): rows FORMA-DGCNN (Compact recipe, mean of the 3 seeds per replicate) and FORMA-DGCNN-Open
(seed 1234, seed 1 of the paper) - composed fits (GNM Head, FLAME 2023), readings "model region" and "canonical": block (a)
Spearman with FR on the 5 domains and mm column on Ava-256, block (b) Spearman with SR (POST HOC / descriptive).

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/supp_fill/S14_fit_readings/fr_fill.py run --set compact --workers 32
    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/supp_fill/S14_fit_readings/fr_fill.py run --set open --workers 32
        (fr_fill.sbatch; READS THE GT, Ava-256 too; outputs in <set>/)
    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/supp_fill/S14_fit_readings/fr_fill.py report   (rows.tex, design notes (not included))

Spearman: ``gapfill/fit_readings/fr_dg.py`` extended to Open (``ma_appendix.spearman_all`` unchanged, outputs in
``<set>/``; Compact: ``bb_compact.register`` as ``dg_ma.main``; Open: ``dg_ma.register_open`` and ``dg_ma.ava_view`` with
``precheck_open``). Mean of the seeds: Spearman of each seed averaged replicate by replicate, then minus the fit (with one seed it is
that seed). mm: as ``ma_dae.run``, inside the same Ava view (``ma_fits.run_view`` unchanged with ``ma_dae.Rec``): dae_med
= weighted median per pair of |e_FORMA| - |e_fit|, averaged across the seeds replicate by replicate. Same rows (nocrop with
all the fit readings finite), replicates per subject (1,000; Ava-256 seed 20261011), canonical readings and k of the fits.
Checks of the report (rows.tex only if all pass): Spearman of Compact s1, Full, Open and of the fits against
``canonical_appendix/{spearman,deltas}.csv`` (<= 1e-12); dae_med of Compact s1, Full, Open against ``fits/deltas.csv`` and
canonical FR of the fits against supp:tab:mm (<= 1e-9, fits recomputed: differences ~1e-11 across CPUs, ma_dae.py); Compact: mean
against ``gapfill/fit_readings/app/deltas_mean.csv`` (<= 1e-12) and ``todo_20261029/f_dae_med.csv`` (<= 1e-9); the existing
rows of the table, regenerated from here, equal to those of the paper (LaTeX strings), mm column of DGCNN included.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[5]
for _p in ("experiments/mm_agreement", "experiments/point_variants/dgcnn", "experiments/backbone_ablation", "experiments/cross_discretization"):
    sys.path.insert(0, str(REPO / _p))

import ma  # noqa: E402
import ma_appendix as mapp  # noqa: E402
import ma_fits as mf  # noqa: E402
import ma_tabmain as mt  # noqa: E402

PAPER = REPO / "paper/main_paper_20261118.tex"
GAP = ma.EV / "posthoc/gapfill/fit_readings/app/deltas_mean.csv"
DAE = ma.EV / "posthoc/todo_20261029/f_dae_med.csv"
SETS = {"compact": "DGCNN", "open": "DGCNN-Open"}          # set -> label of the row
TOL, TOL_MM = 1e-12, 1e-9
DOMS = ("hifi3d", "facescape", "faceverse", "famos", "ava256")
FITLAB = {"gnm": "GNM", "flame2023": "FLAME"}
REGLAB = {"modello": "model", "canonica": "canonical"}
OURS = {"FORMA-Compact s1": "Compact", "FORMA-Full": "Full", "FORMA-Open": "Open"}


def mean_label(set_: str) -> str:
    return f"FORMA-{SETS[set_]} mean"


def run(set_: str, workers: int) -> None:
    import bb_compact as bbc
    import cd_eval as cd
    import dg_ma
    import ma_dae
    dg_ma.SET["name"] = set_
    dg_ma.WORKERS["n"] = workers
    dg_ma.DG.update({k: v for k, v in dg_ma.SETS[set_].items() if set_ == "compact" or k.endswith("_s1234")})
    _reg = cd.mem.register

    def reg() -> None:                                 # as dg_ma.main: the large models of the paper, then DGCNN
        _reg()
        if set_ == "open":
            dg_ma.register_open(cd.fm)
        else:
            bbc.register(cd.fm, {m: bbc.MODELS[m] for m in dg_ma.DG})

    cd.mem.register = reg
    ma.MODELS.update(dg_ma.DG)
    ma.ava_view = dg_ma.ava_view
    mt.OURS.update(dg_ma.DG)
    mt.GT_OF.update({f"{p}|{r}": g for p in dg_ma.DG for g, r in mt.READ.items()})
    mf.OURS.update(dg_ma.DG)
    mf.Paired = ma_dae.Rec                             # dae_med per replicate, as ma_dae.run
    out = mapp.OUT = THIS / set_
    out.mkdir(parents=True, exist_ok=True)
    ns = ma.setup()
    fm, cap, rows, dae, agr = ns["fm"], {}, [], [], []
    _replicas, _run_view = fm.replicas, mt.run_view
    mean = mean_label(set_)

    def replicas(*a, **k):
        cap["V"], cap["meth"] = _replicas(*a, **k), list(a[6])
        return cap["V"]

    def run_view(v, X, ns_, Kc, w):
        S, D, ctrl = _run_view(v, X, ns_, Kc, w)
        V, mi = cap["V"][:, 0], {m: k for k, m in enumerate(cap["meth"])}     # (1 + B, gt, method)
        gi = {g: k for k, g in enumerate(fm.GTS)}
        d0 = D[0]
        for m in mf.FITS:                              # as fr_dg.run
            for reg_, rd in (("canonica", {"fr": "comp", "sr": "dp"}), ("modello", {"fr": "comp", "sr": "sr"})):
                for g in ("fr", "sr"):
                    a = np.mean([V[:, gi[g], mi[f"{p}|{mt.READ[g]}"]] for p in dg_ma.DG], axis=0)
                    b = V[:, gi[g], mi[f"{m}|{reg_}|{rd[g]}"]]
                    d = a - b
                    lo, hi = fm.ci(d)
                    bb = d[1:][np.isfinite(d[1:])]
                    rows.append({k: d0[k] for k in ("dominio", "seme", "n_righe", "n_soggetti")} |
                                {"nostro": mean, "in_domain": False, "fit": mf.FITS[m], "regione": reg_, "gt": g,
                                 "colonna_a": f"{dg_ma.MEAN[set_]}|{mt.READ[g]}", "colonna_b": f"{m}|{reg_}|{rd[g]}",
                                 "rho_a": float(a[0]), "rho_b": float(b[0]), "delta": float(d[0]), "ic_lo": lo,
                                 "ic_hi": hi, "p_le0": float((bb <= 0).mean()), "n_seeds": len(dg_ma.DG)})
        for r in D:                                    # the D per seed and the mean from the same replicates
            if r["colonna_a"].split("|")[0] in dg_ma.DG:
                ra = V[0, gi[r["gt"]], mi[r["colonna_a"]]] - V[0, gi[r["gt"]], mi[r["colonna_b"]]]
                assert ra == r["delta"], (r, ra)
        if v == "ava256":                              # mm: as ma_dae.run, on the same X
            ma_dae.Rec.T.clear()
            A, Dl, _, c2 = mf.run_view("ava256", X, ns_, Kc)
            if c2["n_righe"] != c2["n_righe_nocrop"]:
                raise SystemExit(f"rows of the fits {c2['n_righe']} against nocrop {c2['n_righe_nocrop']}")
            assert len(Dl) == 3 * len(ma_dae.Rec.T)
            for k, t in enumerate(ma_dae.Rec.T):
                assert Dl[3 * k + 1]["stat"] == "dae_med" and Dl[3 * k + 1]["delta"] == t[0], (k, Dl[3 * k + 1])
            T = {(Dl[3 * k]["colonna_nostro"].split("|")[0], Dl[3 * k]["colonna_fit"]): np.asarray(t)
                 for k, t in enumerate(ma_dae.Rec.T)}
            dae.extend(r for r in Dl if r["stat"] == "dae_med")
            for c in dict.fromkeys(r["colonna_fit"] for r in Dl):
                x = np.mean([T[(p, c)] for p in dg_ma.DG], axis=0)
                lo, hi = ma.ci(x)
                m, reg_, kind = c.split("|")
                dae.append({**{k: Dl[0][k] for k in ("dominio", "seme", "n_soggetti")}, "nostro": mean,
                            "colonna_nostro": f"{dg_ma.MEAN[set_]}|form_cal", "fit": mf.FITS[m], "colonna_fit": c,
                            "regione": mf.READ[reg_], "lettura": kind, "stat": "dae_med", "delta": float(x[0]),
                            "lo": lo, "hi": hi, "p_le0": float((x[1:] <= 0).mean()), "n_righe": c2["n_righe"],
                            "n_seeds": len(dg_ma.DG)})
            agr.extend(r for r in A if r["stat"] == "mdae")
        return S, D, ctrl

    fm.replicas, mt.run_view = replicas, run_view
    kk = json.loads((mapp.FITS_DIR / "k.json").read_text())
    Kc = {m: kk[m]["k_canonica"] for m in mapp.FITS}
    ctrl = {"stamp": mapp.stamp(), "set": set_, "seeds": list(dg_ma.DG), "k_canonica": Kc}
    mapp.spearman_all(ns, Kc, workers, ctrl)
    pd.DataFrame(rows).to_csv(out / "deltas_mean.csv", index=False)
    pd.DataFrame(dae).to_csv(out / "dae_med.csv", index=False)
    pd.DataFrame(agr).to_csv(out / "agreement_ava.csv", index=False)
    (out / "controls.json").write_text(json.dumps(ctrl, indent=1, default=str) + "\n")
    print(f"[sf-fitr] {set_}: written {out}", flush=True)


def mm(x: float) -> str:
    return f"{x:+.2f}".replace("-", "$-$")


def checks(set_: str) -> dict:
    """Reproduction checks of a set (as fr_dg.report, plus dae_med and, for Compact, the existing sources)."""
    d = THIS / set_
    S, D, M, E = (pd.read_csv(d / f"{n}.csv") for n in ("spearman", "deltas", "deltas_mean", "dae_med"))
    rep = {}
    for n, mine, key, nums in (("spearman", S, ["dominio", "colonna", "gt"], ["rho", "ic_lo", "ic_hi"]),
                               ("deltas", D, ["dominio", "nostro", "fit", "regione", "gt"], ["delta", "ic_lo", "ic_hi"])):
        P = pd.read_csv(mapp.OUT / f"{n}.csv")
        mg = P.merge(mine, on=key, suffixes=("_paper", ""), validate="one_to_one")
        rep[f"{n}_vs_canonical_appendix"] = {"rows": int(len(mg)), "rows_ref": int(len(P)), "tol": TOL,
                                             "max_abs": float(max((mg[c] - mg[c + "_paper"]).abs().max() for c in nums))}
    ctrl = json.loads((d / "controls.json").read_text())
    rep["fr_canonica_vs_supp_mm_mdae"] = {**ctrl["fr_canonica_vs_supp_mm_mdae"], "tol": TOL_MM}
    old = pd.read_csv(mf.OUT / "deltas.csv").query("dominio == 'ava256' and stat == 'dae_med'")
    mg = old.merge(E, on=["nostro", "colonna_fit"], suffixes=("_old", ""), validate="one_to_one")
    rep["dae_med_vs_fits_deltas"] = {"rows": int(len(mg)), "rows_ref": int(len(old)), "tol": TOL_MM,
                                     "max_abs": float(max((mg[c] - mg[c + "_old"]).abs().max() for c in ("delta", "lo", "hi")))}
    if set_ == "compact":
        G = pd.read_csv(GAP)
        mg = G.merge(M, on=["dominio", "fit", "regione", "gt"], suffixes=("_old", ""), validate="one_to_one")
        rep["mean_vs_gapfill"] = {"rows": int(len(mg)), "rows_ref": int(len(G)), "tol": TOL, "max_abs": float(
            max((mg[c] - mg[c + "_old"]).abs().max() for c in ("delta", "ic_lo", "ic_hi")))}
        F = pd.read_csv(DAE).query("nostro == 'FORMA-DGCNN mean'")
        mg = F.merge(E[E["nostro"] == mean_label(set_)], on="colonna_fit", suffixes=("_old", ""), validate="one_to_one")
        rep["dae_mean_vs_f_dae_med"] = {"rows": int(len(mg)), "rows_ref": int(len(F)), "tol": TOL_MM, "max_abs": float(
            max((mg[c] - mg[c + "_old"]).abs().max() for c in ("delta", "lo", "hi")))}
    for x in rep.values():
        x["ok"] = bool(x["max_abs"] <= x["tol"] and x.get("rows", 1) == x.get("rows_ref", 1))
    return rep


def report() -> None:
    rep = {s: checks(s) for s in SETS}
    C = THIS / "compact"
    S = pd.read_csv(C / "spearman.csv").set_index(["dominio", "colonna", "gt"])
    D = pd.read_csv(C / "deltas.csv").set_index(["dominio", "nostro", "fit", "regione", "gt"])
    E = {s: pd.read_csv(THIS / s / "dae_med.csv").set_index(["nostro", "colonna_fit"]) for s in SETS}
    A = pd.read_csv(C / "agreement_ava.csv").set_index("colonna")
    Mn = {s: pd.read_csv(THIS / s / "deltas_mean.csv").set_index(["dominio", "fit", "regione", "gt"]) for s in SETS}
    kk = json.loads((mapp.FITS_DIR / "k.json").read_text())
    kkey = {"modello": "k_modello", "canonica": "k_canonica"}
    sp = lambda r: mapp.ci(r, "delta", "ic_lo", "ic_hi", mapp.s3)  # noqa: E731

    def mmcell(s, p, m, reg_):
        return mapp.ci(E[s].loc[(p, f"{m}|{reg_}|comp")], "delta", "lo", "hi", mm)

    # existing rows regenerated from here (set compact: same models of the paper and fits)
    old = {"a": [], "b": []}
    for m in mf.FITS:
        for reg_ in REGLAB:
            lab = f"{mapp.FITS[m]}$^\\dagger$ & {REGLAB[reg_]}, $k{{=}}{kk[m][kkey[reg_]]:.3f}$ & "
            for g, blk in (("fr", "a"), ("sr", "b")):
                cells = [mapp.ci(S.loc[(v, mapp.Rows.col(m, reg_, {"fr": "comp", "sr": "sr"}[g]), g)]) for v in DOMS]
                if g == "fr":
                    cells.append(mapp.ci(A.loc[f"{m}|{reg_}|comp"], "valore", "lo", "hi", lambda x: f"{x:.2f}"))
                old[blk].append(lab + " & ".join(cells) + " \\\\")
    for p, lab in OURS.items():
        ind = "$^{\\mathrm{in}}$" if p == "FORMA-Full" else ""
        for m in mf.FITS:
            for reg_ in REGLAB:
                for g, blk in (("fr", "a"), ("sr", "b")):
                    cells = [sp(D.loc[(v, p, mf.FITS[m], reg_, g)]) + (ind if v != "ava256" else "") for v in DOMS]
                    if g == "fr":
                        cells.append(mmcell("compact", p, m, reg_))
                    old[blk].append(f"{lab} $-$ {FITLAB[m]} & {REGLAB[reg_]} & " + " & ".join(cells) + " \\\\")
    for m in mf.FITS:                                  # the mm column already in the table for DGCNN (Spearman: --)
        for reg_ in REGLAB:
            old["a"].append(f"DGCNN $-$ {FITLAB[m]} & {REGLAB[reg_]} & " + " & ".join(["--"] * 5) + " & "
                            + mmcell("compact", mean_label("compact"), m, reg_) + " \\\\")
    txt = PAPER.read_text()
    blk = txt[txt.index("\\label{supp:tab:fit_readings}"):]
    blk = [x.strip() for x in blk[:blk.index("\\end{table*}")].splitlines()]
    miss = [r for b in old.values() for r in b if r not in blk]
    rep["paper"] = {"righe_esistenti": sum(len(b) for b in old.values()), "different": miss, "ok": not miss}
    for r in miss:
        print(f"[sf-fitr] different from the paper: {r}", flush=True)
    ok = all(x["ok"] for s in SETS for x in rep[s].values()) and rep["paper"]["ok"]
    # new rows
    new = {"a": [], "b": []}
    for s, lab in SETS.items():
        for m in mf.FITS:
            for reg_ in REGLAB:
                for g, b in (("fr", "a"), ("sr", "b")):
                    cells = [sp(Mn[s].loc[(v, mf.FITS[m], reg_, g)]) for v in DOMS]
                    if g == "fr":
                        cells.append(mmcell(s, mean_label(s), m, reg_))
                    new[b].append(f"{lab} $-$ {FITLAB[m]} & {REGLAB[reg_]} & " + " & ".join(cells) + " \\\\")
    if ok:
        (THIS / "rows.tex").write_text(
            "% (a) Spearman with FR and mm: the four DGCNN rows replace the existing ones; DGCNN-Open rows are new\n"
            + "\n".join(new["a"]) + "\n% (b) Spearman with SR: DGCNN rows optional, DGCNN-Open rows for consistency\n"
            + "\n".join(new["b"]) + "\n")
    (THIS / "checks.json").write_text(json.dumps(rep, indent=1) + "\n")
    provenance(rep, ok, Mn, E)
    print(f"[sf-fitr] checks {json.dumps(rep)}; ok={ok}", flush=True)
    if not ok:
        raise SystemExit("[sf-fitr] reproduction NOT successful: rows.tex not written (checks.json)")


def provenance(rep: dict, ok: bool, Mn: dict, E: dict) -> None:
    st = {s: json.loads((THIS / s / "controls.json").read_text())["stamp"] for s in SETS}
    src = {"compact": "embeddings DGCNN s1234/s2345/s3456 (dev and FaMoS: bb_compact.register; Ava-256: "
                      "posthoc/dgcnn/ava/embed), c of the seed",
           "open": "embeddings DGCNN-Open s1234 (dev: release_open_dgcnn_geom/dev_eval_native; FaMoS: dgcnn_open/famos; "
                   "Ava-256: dgcnn_open/ava/embed), c of calib_e230.json"}
    P = ["# S14 supp:tab:fit_readings: provenance of the new cells (POST HOC, DESCRIPTIVE)", "",
         f"pre-existing values reproduced: {'yes' if ok else 'no'} ({rep['paper']['righe_esistenti']} existing rows "
         f"of the table regenerated and identical to paper/main_paper_20261118.tex, mm column of DGCNN included; numerical checks "
         "in `checks.json`: " + "; ".join(f"{s} {k} {x['max_abs']:.1e}" for s in SETS for k, x in rep[s].items())
         + ").", "",
         "Script: `experiments/runs/evidence/posthoc/supp_fill/S14_fit_readings/fr_fill.py` (run --set compact, run --set open, "
         "report). Fits: saved vb_beta, readings and k of `posthoc/mm_agreement/fits/k.json`; nocrop rows with all the "
         "fit readings finite, 1,000 bootstrap replicates per subject (Ava-256: seed 20261011, those of the existing "
         "rows). Code: " + "; ".join(f"{s} {st[s]['data']} HEAD {st[s]['commit']}" for s in SETS) + ".", "",
         "FORMA-DGCNN: Compact recipe, mean of the 3 seeds replicate by replicate (Spearman of each seed averaged, then minus the "
         "fit; dae_med averaged); CI of the mean, without the variation across seeds. FORMA-DGCNN-Open: seed 1234 (seed 1).", "",
         "| row | column | value [95% CI] | n | script | input |", "|---|---|---|---|---|---|"]
    dom = {"hifi3d": "HIFI3D", "facescape": "FaceScape", "faceverse": "FaceVerse", "famos": "FaMoS", "ava256": "Ava-256"}
    for s, lab in SETS.items():
        for g, blk in (("fr", "(a) FR"), ("sr", "(b) SR")):
            for m in mf.FITS:
                for reg_ in REGLAB:
                    row = f"{lab} $-$ {FITLAB[m]}, {REGLAB[reg_]}"
                    for v in DOMS:
                        r = Mn[s].loc[(v, mf.FITS[m], reg_, g)]
                        P.append(f"| {row} | {blk} {dom[v]} | {r['delta']:+.4f} [{r['ic_lo']:+.4f}, {r['ic_hi']:+.4f}] | "
                                 f"{int(r['n_righe'])} pairs, {int(r['n_soggetti'])} subjects, {int(r['n_seeds'])} seeds | "
                                 f"fr_fill.py run --set {s} | {src[s]}; fit column {r['colonna_b'].replace('|', '/')} |")
                    if g == "fr":
                        r = E[s].loc[(mean_label(s), f"{m}|{reg_}|comp")]
                        P.append(f"| {row} | (a) mm, Ava-256 | {r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] | "
                                 f"{int(r['n_righe'])} pairs, {int(r['n_soggetti'])} subjects, {int(r['n_seeds'])} seeds | "
                                 f"fr_fill.py run --set {s} | dae_med (ma_fits.Paired), {src[s]}; fit {m}/{reg_}/comp |")
    (THIS / "design notes (not included)").write_text("\n".join(P) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("run", "report"))
    p.add_argument("--set", choices=tuple(SETS))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.step == "run":
        if not a.set:
            raise SystemExit("run: --set compact|open")
        run(a.set, a.workers)
        return
    report()


if __name__ == "__main__":
    main()

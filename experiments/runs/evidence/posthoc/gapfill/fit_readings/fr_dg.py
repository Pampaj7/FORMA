#!/usr/bin/env python3
"""supp:tab:fit_readings, paired Spearman differences FORMA-DGCNN (Compact recipe, mean of the 3 seeds) - composed
fit (GNM Head, FLAME 2023), FR and SR, readings "model region" and "canonical" (POST HOC / descriptive).

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/gapfill/fit_readings/fr_dg.py run --workers 32   (READS THE GT, also Ava)
    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/gapfill/fit_readings/fr_dg.py report             (results.json, rows.tex)

``ma_appendix.spearman_all`` imported and unchanged (= ``ma_tabmain.run_view`` on all domains, with FORMA-Compact s1,
Full, Open: the rows of the table), outputs in ``app/`` instead of ``canonical_appendix/``; the 3 seeds of DGCNN are
added to ``ma_tabmain.OURS`` and registered as in ``dg_ma.main`` (development and FaMoS: ``bb_compact.register``;
Ava-256: ``dg_ma.ava_view``, embeddings of ``ava_embed.py``, c of the seed). Same rows (nocrop with all the readings of the fits
finite), per-subject replicates, canonical readings and k of the fits. Seed mean: the replicates of ``fm_eval.replicas``
inside ``run_view`` (captured), Spearman of DGCNN averaged over the seeds replicate by replicate and then minus the fit; 95%
percentile CI (``app/deltas_mean.csv``). Reproduction check: rows of Compact s1, Full, Open and of the fits against
``posthoc/mm_agreement/fits/canonical_appendix/{spearman,deltas}.csv`` (the sources of the table).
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

OUT = THIS / "app"
PAPER = mapp.OUT                                       # canonical_appendix/, the sources of the table
DAE = ma.EV / "posthoc/todo_20261029/f_dae_med.csv"     # mm column of the DGCNN rows already in the table
MEAN = "FORMA-DGCNN mean"
TOL = 1e-12
DOMS = ("hifi3d", "facescape", "faceverse", "famos", "ava256")


def run(workers: int) -> None:
    import bb_compact as bbc
    import cd_eval as cd
    import dg_ma
    dg_ma.SET["name"] = "compact"
    dg_ma.DG.update(dg_ma.SETS["compact"])
    _reg = cd.mem.register

    def reg() -> None:                                 # as dg_ma.main: the large models of the paper, then DGCNN
        _reg()
        bbc.register(cd.fm, {m: bbc.MODELS[m] for m in dg_ma.DG})

    cd.mem.register = reg
    ma.MODELS.update(dg_ma.DG)
    ma.ava_view = dg_ma.ava_view
    mt.OURS.update(dg_ma.DG)
    mt.GT_OF.update({f"{p}|{r}": g for p in dg_ma.DG for g, r in mt.READ.items()})
    mapp.OUT = OUT
    OUT.mkdir(parents=True, exist_ok=True)
    ns = ma.setup()
    fm, cap, rows = ns["fm"], {}, []
    _replicas, _run_view = fm.replicas, mt.run_view

    def replicas(*a, **k):
        cap["V"], cap["meth"] = _replicas(*a, **k), list(a[6])
        return cap["V"]

    def run_view(v, X, ns_, Kc, w):
        S, D, ctrl = _run_view(v, X, ns_, Kc, w)
        V, mi = cap["V"][:, 0], {m: k for k, m in enumerate(cap["meth"])}     # (1 + B, gt, method)
        gi = {g: k for k, g in enumerate(fm.GTS)}
        d0 = D[0]
        for m in mf.FITS:
            for reg_, rd in (("canonica", {"fr": "comp", "sr": "dp"}), ("modello", {"fr": "comp", "sr": "sr"})):
                for g in ("fr", "sr"):
                    a = np.mean([V[:, gi[g], mi[f"{p}|{mt.READ[g]}"]] for p in dg_ma.DG], axis=0)
                    b = V[:, gi[g], mi[f"{m}|{reg_}|{rd[g]}"]]
                    d = a - b
                    lo, hi = fm.ci(d)
                    bb = d[1:][np.isfinite(d[1:])]
                    rows.append({k: d0[k] for k in ("dominio", "seme", "n_righe", "n_soggetti")} |
                                {"nostro": MEAN, "in_domain": False, "fit": mf.FITS[m], "regione": reg_, "gt": g,
                                 "colonna_a": "dgcnn_media3|" + mt.READ[g], "colonna_b": f"{m}|{reg_}|{rd[g]}",
                                 "rho_a": float(a[0]), "rho_b": float(b[0]), "delta": float(d[0]), "ic_lo": lo,
                                 "ic_hi": hi, "p_le0": float((bb <= 0).mean()), "n_seeds": len(dg_ma.DG)})
        # the per-seed D and the mean must come from the same replicates
        for r in D:
            if r["colonna_a"].split("|")[0] in dg_ma.DG:
                ra = V[0, gi[r["gt"]], mi[r["colonna_a"]]] - V[0, gi[r["gt"]], mi[r["colonna_b"]]]
                assert ra == r["delta"], (r, ra)
        return S, D, ctrl

    fm.replicas, mt.run_view = replicas, run_view
    kk = json.loads((mapp.FITS_DIR / "k.json").read_text())
    Kc = {m: kk[m]["k_canonica"] for m in mapp.FITS}
    ctrl = {"stamp": mapp.stamp(), "k_canonica": Kc}
    mapp.spearman_all(ns, Kc, workers, ctrl)
    pd.DataFrame(rows).to_csv(OUT / "deltas_mean.csv", index=False)
    (OUT / "controls.json").write_text(json.dumps(ctrl, indent=1, default=str) + "\n")


def ci(r, k="delta") -> str:
    return mapp.ci(r, k, "ic_lo", "ic_hi", mapp.s3)


def report() -> None:
    S, D, M = (pd.read_csv(OUT / f"{n}.csv") for n in ("spearman", "deltas", "deltas_mean"))
    rep, mine = {}, {"spearman": S, "deltas": D}
    for n, key, nums in (("spearman", ["dominio", "colonna", "gt"], ["rho", "ic_lo", "ic_hi"]),
                         ("deltas", ["dominio", "nostro", "fit", "regione", "gt"], ["delta", "ic_lo", "ic_hi"])):
        P = pd.read_csv(PAPER / f"{n}.csv")
        mg = P.merge(mine[n], on=key, suffixes=("_paper", ""), validate="one_to_one")
        rep[f"{n}_vs_canonical_appendix"] = {"rows": int(len(mg)), "rows_ref": int(len(P)),
                                             "max_abs": float(max((mg[c] - mg[c + "_paper"]).abs().max() for c in nums))}
    ctrl = json.loads((OUT / "controls.json").read_text())
    rep["fr_canonica_vs_supp_mm_mdae"] = ctrl["fr_canonica_vs_supp_mm_mdae"]
    # mm of the recomputed fits: differences ~1e-11 across CPU types (ma_dae.py), hence 1e-9; the Spearman values stay exact
    tol = {"fr_canonica_vs_supp_mm_mdae": 1e-9}
    if not all(x["max_abs"] <= tol.get(k, TOL) and x.get("rows", 1) == x.get("rows_ref", 1) for k, x in rep.items()):
        raise SystemExit(f"reproduction NOT passed: {rep}")
    # rows: (a) FR, with the mm column already in the table (dae_med of the seed mean, ma_dae.py); (b) SR
    F = pd.read_csv(DAE).query("nostro == @MEAN and stat == 'dae_med'").set_index("colonna_fit")
    mm = {(m, r): mapp.ci(F.loc[f"{m}|{r}|comp"], "delta", "lo", "hi", lambda x: f"{x:+.2f}".replace("-", "$-$"))
          for m in mf.FITS for r in ("modello", "canonica")}
    Mi = M.set_index(["dominio", "fit", "regione", "gt"])
    fitlab = {"gnm": "GNM", "flame2023": "FLAME"}
    reglab = {"modello": "model", "canonica": "canonical"}
    out_rows, L = {}, {"fr": [], "sr": []}
    for g in ("fr", "sr"):
        for m in mf.FITS:
            for reg_ in ("modello", "canonica"):
                cells = [ci(Mi.loc[(v, mf.FITS[m], reg_, g)]) for v in DOMS]
                if g == "fr":
                    cells.append(mm[(m, reg_)])
                L[g].append(f"DGCNN$^{{\\mathrm{{ind}}}}$ $-$ {fitlab[m]} & {reglab[reg_]} & " + " & ".join(cells) + " \\\\")
                out_rows[f"{g}|{m}|{reg_}"] = {v: {k: float(Mi.loc[(v, mf.FITS[m], reg_, g)][k])
                                                   for k in ("delta", "ic_lo", "ic_hi", "rho_a", "rho_b")} for v in DOMS}
    (THIS / "rows.tex").write_text("\n".join(L["fr"]) + "\n" + "\n".join(L["sr"]) + "\n")
    seeds = D[D["nostro"].str.startswith("FORMA-DGCNN s")]
    out = {"label": "POST HOC / descriptive", "table": "supp:tab:fit_readings", "reproduction": rep,
           "mean_rule": "Spearman of each DGCNN seed averaged over the 3 seeds replicate by replicate, minus the fit, on "
                        "the same rows and subject-bootstrap replicates (1,000); 95% percentile interval",
           "rows_fr_then_sr": out_rows,
           "per_seed": {f"{r.nostro}|{r.fit}|{r.regione}|{r.gt}|{r.dominio}": round(float(r.delta), 4)
                        for r in seeds.itertuples() if r.dominio in DOMS}}
    (THIS / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"[gapfill-fr] reproduction {rep}; wrote rows.tex, results.json", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("run", "report"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.step == "run":
        run(a.workers)
    report()


if __name__ == "__main__":
    main()

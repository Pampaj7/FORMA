#!/usr/bin/env python3
"""Delta cells of Tab. 4 (agreement in mm on Ava-256) and the corresponding rows of the mm table on all domains (POST HOC,
DESCRIPTIVE): FORMA-DGCNN-Open s1234 (the seed of the verdict) and s2345 (descriptive) against the composed GNM Head and
FLAME 2023 fits in the canonical reading (size + shape, k_can 1.569 / 1.513 of ``fits/k.json``), the reading of the paper.

    v3_work/unified_gt/run.sh experiments/runs/evidence/dgcnn_open/tab4/tab4_dae.py run   (tab4_dae.sbatch; READS THE GT, also Ava)
    v3_work/unified_gt/run.sh experiments/runs/evidence/dgcnn_open/tab4/tab4_dae.py tex   (.tex rows, csv of the cells, FACTS.md)

Statistic, rows and replicates: ``ma_fits.run_view`` unchanged on every view of ``ma.VIEWS`` (no-crop rows, 1000 replicates
per subject of the matrix / of Ava-256), ``dae_med`` = weighted per-pair median of |e_FORMA| - |e_fit|
(``ma_fits.Paired``), ``dmdae`` = MdAE(FORMA) - MdAE(fit) on the same replicates, 95% percentile CI. Negative = FORMA
closer to FR. Columns of DGCNN-Open as ``dg_ma.py --set open --seeds 1234,2345`` (development and FaMoS: ``register_open``;
Ava-256: ``dg_ma.ava_view``, which first repeats the check of the PREREG on massive_open; +inf for non-finite embeddings
with ``dg_ma.PairInf``); FORMA-Open in the same run as a check. Code of the chain imported, never modified.
Checks before writing (difference beyond = stop, nothing written): rows of FORMA-Open against ``fits/deltas.csv`` (all the
views) within 1e-9 mm (as fd_open_dae.py and ma_dae.py); rows of DGCNN-Open s1234 on Ava against
``posthoc/todo_20261029b/fd_dgcnn_open_dae.csv`` within 1e-9; MdAE of DGCNN-Open per seed and view against
``dgcnn_open/mm/s1234_s2345/agreement.csv`` (nocrop) within 1e-9; rows of the fits = nocrop on every view.
Outputs here: ``tab4_dae.csv`` (all the rows of run_view), ``tab4_controls.json``; with ``tex``: ``tab4_cells.csv`` (only
canonical composed reading, DGCNN-Open), ``tab4_A_rows.tex``, ``tab4_B_rows.tex``, ``mm_all_rows.tex``, ``FACTS.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[4]
for _p in ("experiments/mm_agreement", "experiments/point_variants/dgcnn"):
    sys.path.insert(0, str(REPO / _p))
import ma  # noqa: E402
import ma_fits  # noqa: E402

TOL = 1e-9
FD = REPO / "experiments/runs/evidence/posthoc/todo_20261029b/fd_dgcnn_open_dae.csv"
MM = REPO / "experiments/runs/evidence/dgcnn_open/mm/s1234_s2345/agreement.csv"
RUN_JOB = 1130974                                # job of the run stage that wrote tab4_dae.csv (code <commit>)
PRE = {"dgcnnopen_s1234": "FORMA-DGCNN-Open s1", "dgcnnopen_s2345": "FORMA-DGCNN-Open s2"}
SEED = {"FORMA-DGCNN-Open s1": 1234, "FORMA-DGCNN-Open s2": 2345}
DOMS = [("hifi3d", "HIFI3D"), ("facescape", "FaceScape"), ("faceverse", "FaceVerse"), ("famos", "FaMoS"),
        ("ava256", "Ava-256")]
FIT = {"gnm": "GNM Head fit", "flame2023": "FLAME 2023 fit"}


def run() -> None:
    import dg_ma
    dg_ma.SET["name"] = "open"
    dg_ma.DG.update(dg_ma.SETS["open"])
    if set(dg_ma.DG) != set(PRE):
        raise SystemExit(f"seeds of DGCNN-Open {list(dg_ma.DG)} against {list(PRE)} (DG_OPEN_RUNS?)")
    ma.Pair = dg_ma.PairInf                      # +inf for non-finite embeddings (PREREG sec. 3); finite = ma.Pair
    import cd_eval as cd
    _reg = cd.mem.register

    def reg() -> None:                           # as dg_ma.main (--set open): the large models of the paper, then DGCNN-Open
        _reg()
        dg_ma.register_open(cd.fm)

    cd.mem.register = reg
    ma.MODELS.update(dg_ma.DG)
    ma.ava_view = dg_ma.ava_view
    ma_fits.OURS.clear()
    ma_fits.OURS.update({"massive_open": "Open", **dg_ma.DG})
    ma.selftest()
    ns = ma.setup()
    kk = json.loads((ma_fits.OUT / "k.json").read_text())
    Kc = {m: kk[m]["k_canonica"] for m in ma_fits.FITS}
    D, A, ctrl = [], [], {"stamp": ma.stamp(), "k_canonica": Kc}
    for v in ma.VIEWS:
        X = ma.load(v, ns)
        ag, dl, _, c = ma_fits.run_view(v, X, ns, Kc)
        ctrl[v] = {"n_righe": c["n_righe"], "n_righe_nocrop": c["n_righe_nocrop"], "secondi": c["secondi"],
                   **{k: X["ctrl"].get(k) for k in ("before_reading", *(f"{p}|non_finiti" for p in PRE),
                                                    *(f"{p}|c" for p in PRE)) if k in X["ctrl"]}}
        print(f"[tab4] {v}: {json.dumps(ctrl[v], default=str)}", flush=True)
        D, A = D + dl, A + ag
        del X
    D, A = pd.DataFrame(D), pd.DataFrame(A)
    D["k"] = [kk[c.split("|")[0]]["k_modello" if c.split("|")[1] == "modello" else "k_canonica"] for c in D["colonna_fit"]]
    # checks
    vals = ["delta", "lo", "hi"]
    old = pd.read_csv(ma_fits.OUT / "deltas.csv").query("nostro == 'FORMA-Open'")
    mg = D.merge(old, on=["dominio", "nostro", "colonna_fit", "stat"], suffixes=("", "_old"), validate="one_to_one")
    fd = pd.read_csv(FD).query("nostro == 'FORMA-DGCNN-Open s1'")
    mf = D.merge(fd, on=["dominio", "nostro", "colonna_fit", "stat"], suffixes=("", "_fd"), validate="one_to_one")
    mm = pd.read_csv(MM).query("righe == 'nocrop' and stat == 'mdae'")
    am = A[A["colonna"].isin([f"{p}|form_cal" for p in PRE]) & (A["stat"] == "mdae")]
    ma_ = am.merge(mm, on=["dominio", "colonna", "stat"], suffixes=("", "_mm"), validate="one_to_one")
    ctrl["controlli"] = {
        "open_vs_fits_deltas": {"righe": int(len(mg)), "righe_vecchie": int(len(old)),
                                "max_abs": float(max((mg[c] - mg[c + "_old"]).abs().max() for c in vals))},
        "dgcnn_s1234_ava_vs_fd": {"righe": int(len(mf)), "righe_vecchie": int(len(fd)),
                                  "max_abs": float(max((mf[c] - mf[c + "_fd"]).abs().max() for c in vals))},
        "dgcnn_mdae_vs_dgcnn_open_mm": {"righe": int(len(ma_)), "max_abs": float(
            max((ma_[c] - ma_[c + "_mm"]).abs().max() for c in ("valore", "lo", "hi")))},
        "righe_fit_equal_nocrop": all(ctrl[v]["n_righe"] == ctrl[v]["n_righe_nocrop"] for v in ma.VIEWS)}
    print(f"[tab4] checks {json.dumps(ctrl['controlli'])}", flush=True)
    k = ctrl["controlli"]
    want = {"open_vs_fits_deltas": 24 * len(ma.VIEWS), "dgcnn_s1234_ava_vs_fd": 24, "dgcnn_mdae_vs_dgcnn_open_mm": 2 * len(ma.VIEWS)}
    bad = [n for n, r in want.items() if not (k[n]["righe"] == r and k[n]["max_abs"] <= TOL)] + \
        ([] if k["righe_fit_equal_nocrop"] else ["righe_fit_equal_nocrop"])
    if bad:
        raise SystemExit(f"[tab4] checks NOT passed: {bad}; nothing written")
    D.to_csv(THIS / "tab4_dae.csv", index=False)
    (THIS / "tab4_controls.json").write_text(json.dumps(ctrl, indent=1, default=str) + "\n")


# ------------------------------------------------------------------------------------------------------- tex

def s2(x: float) -> str:
    return f"{x:+.2f}".replace("-", "$-$")       # sign kept also for |x| < 0.005 ($-$0.00)


def ci(r) -> str:
    return f"\\ci{{{s2(r['delta'])}}}{{{s2(r['lo'])}}}{{{s2(r['hi'])}}}"


def tex() -> None:
    D = pd.read_csv(THIS / "tab4_dae.csv")
    D["riga"] = np.arange(len(D)) + 2                       # row of the csv (header = 1)
    C = D[(D["regione"] == "canonical region") & (D["lettura"] == "comp") & D["stat"].isin(["dae_med", "dmdae"])]
    C = C.assign(contiene_0=(C["lo"] <= 0) & (C["hi"] >= 0),
                 fonte=[f"experiments/runs/evidence/dgcnn_open/tab4/tab4_dae.csv:{r}" for r in C["riga"]])
    cols = ["dominio", "seme_modello", "seme_bootstrap", "nostro", "fit", "colonna_fit", "k", "stat", "delta", "lo", "hi",
            "p_le0", "contiene_0", "n_righe", "fonte"]
    S = C[C["nostro"].isin(SEED)]
    S.assign(seme_modello=S["nostro"].map(SEED), seme_bootstrap=S["seme"])[cols].to_csv(THIS / "tab4_cells.csv", index=False)
    Q = C.set_index(["dominio", "nostro", "fit", "stat"])
    # independent check (other pipeline): point dmdae = MdAE(DGCNN-Open, dgcnn_open/mm) - MdAE(fit, fits/agreement)
    am = pd.read_csv(MM).query("righe == 'nocrop' and stat == 'mdae'").set_index(["dominio", "colonna"])["valore"]
    af = pd.read_csv(ma_fits.OUT / "agreement.csv").query("stat == 'mdae'").set_index(["dominio", "colonna"])["valore"]
    dm = S[S["stat"] == "dmdae"]
    inv = {o: p for p, o in PRE.items()}
    gap = [abs(r["delta"] - (am[(r["dominio"], f"{inv[r['nostro']]}|form_cal")] - af[(r["dominio"], r["colonna_fit"])]))
           for _, r in dm.iterrows()]
    indep = {"celle": len(gap), "max_abs": float(max(gap))}
    if not (len(gap) == 2 * len(FIT) * len(ma.VIEWS) and indep["max_abs"] <= TOL):
        raise SystemExit(f"[tab4] point dmdae against dgcnn_open/mm and fits/agreement: {indep}")
    # fd_dgcnn_open_dae.csv: rows of s1234 on Ava already computed (same statistic), cited next to them
    fd = pd.read_csv(FD)
    fd["riga"] = np.arange(len(fd)) + 2
    F = fd[(fd["regione"] == "canonical region") & (fd["lettura"] == "comp")].set_index(["nostro", "fit", "stat"])
    head = ("% Generated by tab4_dae.py (POST HOC, DESCRIPTIVE). Delta = "
            "dae_med = per-pair median of |e_FORMA| - |e_fit| (mm), composed GNM Head / FLAME 2023 fits in the canonical "
            "reading (k_can 1.569 / 1.513), 95% subject-bootstrap CI; negative = FORMA closer to FR. "
            "dmdae (MdAE(FORMA) - MdAE(fit)) in a comment. Do not edit by hand.")
    who = [p for p in Q.index.get_level_values("nostro").unique() if p in SEED] + ["FORMA-Open"]

    def note(v: str, o: str) -> str:
        return f"% {o}, {dict(DOMS).get(v, v)}: dmdae " + "; ".join(
            f"{FIT[m]} {ci(Q.loc[(v, o, FIT[m], 'dmdae')])}" for m in FIT)

    A = [head, "% Variant A, Tab. 4 (Ava-256): two Delta columns. Columns: Model & Delta vs GNM Head fit & Delta vs FLAME "
               "2023 fit. FORMA-Open only as a reference (in a comment)."]
    for o in who:
        row = f"{o.replace('FORMA-', '')} & " + " & ".join(ci(Q.loc[("ava256", o, FIT[m], "dae_med")]) for m in FIT) + " \\\\"
        A += [note("ava256", o), ("% " if o == "FORMA-Open" else "") + row]
    B = [head, "% Variant B, Tab. 4 (Ava-256): a single Delta column, against the GNM Head fit. Columns: Model & Delta vs GNM "
               "Head fit."]
    for o in who:
        B += [note("ava256", o), ("% " if o == "FORMA-Open" else "") +
              f"{o.replace('FORMA-', '')} & {ci(Q.loc[('ava256', o, FIT['gnm'], 'dae_med')])} \\\\"]
    B += ["% Variant B, appendix: GNM and FLAME 2023 in rows. Columns: Model & Fit & Delta (dae_med) & dmdae."]
    for o in who:
        for m in FIT:
            B.append(("% " if o == "FORMA-Open" else "") + f"{o.replace('FORMA-', '')} & {FIT[m]} & "
                     f"{ci(Q.loc[('ava256', o, FIT[m], 'dae_med')])} & {ci(Q.loc[('ava256', o, FIT[m], 'dmdae')])} \\\\")
    M = [head, "% mm table, all domains: Domain & Model & Delta vs GNM Head fit & Delta vs FLAME 2023 fit (dae_med). FV "
               "neutral computed (tab4_dae.csv) but not listed. FORMA-Full and Compact not recomputed here."]
    for v, dl in DOMS:
        for o in who:
            row = f"{dl} & {o.replace('FORMA-', '')} & " + " & ".join(
                ci(Q.loc[(v, o, FIT[m], "dae_med")]) for m in FIT) + " \\\\"
            M += [note(v, o), ("% " if o == "FORMA-Open" else "") + row]
    for name, L in (("tab4_A_rows.tex", A), ("tab4_B_rows.tex", B), ("mm_all_rows.tex", M)):
        (THIS / name).write_text("\n".join(L) + "\n")
    # facts, every number with file:line
    ct = json.loads((THIS / "tab4_controls.json").read_text())
    f3 = lambda r: f"{r['delta']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"  # noqa: E731
    L = ["# Delta of FORMA-DGCNN-Open against the canonical composed fits (facts)", "",
         "**POST HOC, DESCRIPTIVE** (not in PREREG_dgcnn_open_ava.md; Ava-256 descriptive only). Generated by "
         "`tab4_dae.py tex`; Delta = dae_med, mm, negative = DGCNN-Open closer to FR. Verdict of the seed: s1234; s2345 "
         "descriptive.", "",
         f"- Stage run (`tab4_dae.csv`, `tab4_controls.json`): job {RUN_JOB}, {ct['stamp']}; k_can {ct['k_canonica']} "
         "(`experiments/runs/evidence/posthoc/mm_agreement/fits/k.json`).",
         f"- Stage tex (this file, `tab4_cells.csv`, .tex rows): job {os.environ.get('SLURM_JOB_ID', '?')}, "
         f"{ma.stamp()}.",
         f"- Reproducibility checks (same pipeline, not independent sources; `tab4_controls.json`): "
         f"open_vs_fits_deltas {json.dumps(ct['controlli']['open_vs_fits_deltas'])}, dgcnn_s1234_ava_vs_fd "
         f"{json.dumps(ct['controlli']['dgcnn_s1234_ava_vs_fd'])}, rows of the fits = nocrop "
         f"{ct['controlli']['righe_fit_equal_nocrop']}.",
         f"- Comparisons with another pipeline (`dg_ma.py --set open`, `ma_fits.py run`): MdAE of DGCNN-Open against "
         f"`{MM.relative_to(REPO)}` {json.dumps(ct['controlli']['dgcnn_mdae_vs_dgcnn_open_mm'])} (in tab4_controls.json); "
         f"point dmdae = MdAE(DGCNN-Open, `{MM.relative_to(REPO)}`) - MdAE(fit, "
         f"`{(ma_fits.OUT / 'agreement.csv').relative_to(REPO)}`) {json.dumps(indep)} (stage tex).",
         "- Seeds of the subject bootstrap (1000 replicates, column `seme` of `tab4_dae.csv`): " + "; ".join(
             f"{v} {int(s)}" for v, s in D.groupby("dominio", sort=False)["seme"].first().items()) +
         " (Ava-256: boot_seed of the spec of the frozen run; the other views: the seed of the matrix of each view "
         "of `ma.VIEWS`).",
         "- Rows per view (fit = nocrop): " + "; ".join(f"{v} {ct[v]['n_righe']}" for v in ma.VIEWS) + ".", "",
         "## Cells (canonical composed reading)", ""]
    for v, dl in DOMS + [("faceverse_neutral", "FV neutral")]:
        for o in [p for p in who if p in SEED]:
            for m in FIT:
                r, q = Q.loc[(v, o, FIT[m], "dae_med")], Q.loc[(v, o, FIT[m], "dmdae")]
                z = [x for x, y in (("dae_med", r), ("dmdae", q)) if y["contiene_0"]]
                ex = ""
                if v == "ava256" and o == "FORMA-DGCNN-Open s1":
                    ex = "; already in " + ", ".join(f"`{FD.relative_to(REPO)}:{int(F.loc[(o, FIT[m], s), 'riga'])}`"
                                                  for s in ("dae_med", "dmdae"))
                L.append(f"- {dl}, {o} - {FIT[m]}: dae_med {f3(r)} (`{r['fonte']}`), dmdae {f3(q)} (`{q['fonte']}`)"
                         f"{ex}; CI with 0: {', '.join(z) or 'none'}.")
    zero = C[C["nostro"].isin(SEED) & C["contiene_0"]]
    L += ["", f"## CIs that contain 0: {len(zero)} of {int(C['nostro'].isin(SEED).sum())}", ""] + \
        [f"- {r['dominio']}, {r['nostro']} - {r['fit']}, {r['stat']}: {f3(r)} (`{r['fonte']}`)" for _, r in zero.iterrows()]
    (THIS / "FACTS.md").write_text("\n".join(L) + "\n")
    print(f"[tab4] wrote tab4_cells.csv, tab4_A_rows.tex, tab4_B_rows.tex, mm_all_rows.tex, FACTS.md", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("run", "tex"))
    a = p.parse_args()
    if a.stage == "run":
        run()
    tex()


if __name__ == "__main__":
    main()

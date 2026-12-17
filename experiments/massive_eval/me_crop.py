#!/usr/bin/env python3
"""Massive models, crop (DESCRIPTIVE, as the paper's Tab. supp:tab:crop): FR on the crop rows (a mesh with the
crop against a different topology), d_F cal., HIFI3D, FaceScape, FaceVerse, FV neutral and Ava-256.

    v3_work/unified_gt/run.sh experiments/massive_eval/me_crop.py matrix --workers 64                    (READS THE GT)
    v3_work/unified_gt/run.sh experiments/ava256/conf_run.py experiments/massive_eval/me_crop.py ava --workers 64 (READS THE GT)
    experiments/run.sh experiments/massive_eval/me_crop.py results
    (me.sbatch, steps crop_matrix, crop_ava, crop_results)

No new chain: ``matrix`` = ``me_matrix`` (``fm_eval.main`` unchanged, same rows, mask, replicates and seeds
of the matrix) on the four development views, with one extra paired comparison among the deltas ``tipo`` =
``large``: massive d_F cal. - NoW metrical (exact landmarks, ``plugin:now_metrical|mm``, the row of the paper's
table); full outputs in ``experiments/runs/massive_eval/crop/matrix`` (outside git). FaceVerse and FV neutral read the
embeddings without flipped faces (step ``dev_noflip``; the check in ``results`` verifies it against
``matrix_fv_noflip/``). ``ava`` = ``me_ava.evaluate`` (``conf_desc.step_eval`` unchanged) on a copy of the spec of
``massive_eval/ava256`` with only the evidence outputs new (``massive_eval/crop/ava256``; ``work`` and embeddings
those of ``me_ava``, no write under ``ava256_conf``) and the delta massive - NoW metrical (detector,
``now_metrical``: the Ava-256 row of the table). ``results``: crop rows (``insieme_righe`` crop, common step;
Ava-256 step ``confirmatory (+inf)``), subset in git (``crop/spearman.csv``, ``crop/deltas.csv``, source of every
number), ``metrics.csv``, ``results.md``, ``controls.json`` (the already existing columns must come out identical to
``matrix/``, ``matrix_fv_noflip/`` and ``ava256/desc``).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[1]
if str(THIS) not in sys.path:
    sys.path.insert(0, str(THIS))

EV = REPO / "experiments/runs/evidence/massive_eval"
OUT = EV / "crop"
WORK = REPO / "experiments/runs/massive_eval/crop"
SPEC = OUT / "ava256" / "spec.json"
VIEWS = ("hifi3d", "facescape", "faceverse", "faceverse_neutral")
NOFLIP = ("faceverse", "faceverse_neutral")
MODELS = ("massive_main", "massive_open")
PAPER, ICP = "factorized_s1234|form_cal", "mm_rigid_icp_chamfer"
NOW = {"dev": "plugin:now_metrical|mm", "ava256": "now_metrical"}   # exact landmarks (development), detector (Ava)
CONF = "confirmatory (+inf)"
KEY = ["dominio", "gt", "insieme_righe", "perturbazione", "passo", "colonna"]
DNAME = {"hifi3d": "HIFI3D", "facescape": "FaceScape", "faceverse": "FaceVerse", "faceverse_neutral": "FV neutral",
         "ava256": "Ava-256 (descr.)"}


def add_now_pairs(col: str) -> None:
    """One extra comparison among the ``large`` deltas of ``me_matrix``: d_F cal. - NoW metrical, same replicates."""
    import me_matrix
    me_matrix.PAIRS["fr"] += [(f"{m}|form_cal", col) for m in MODELS]


def matrix(workers: int) -> None:
    import me_matrix
    add_now_pairs(NOW["dev"])
    me_matrix.register()
    sys.argv = [sys.argv[0], "--views", ",".join(VIEWS), "--workers", str(workers), "--out", str(WORK / "matrix")]
    me_matrix.fm.main()


def ava(workers: int) -> None:
    import me_ava
    s = json.loads(me_ava.SPEC.read_text())
    s["out"]["evidence"] = str(OUT.relative_to(REPO) / "ava256")
    s["note"] += (" Crop (me_crop.py): same spec, evidence outputs in massive_eval/crop/ava256, plus the delta "
                  "massive d_F cal. - NoW metrical.")
    SPEC.parent.mkdir(parents=True, exist_ok=True)
    SPEC.write_text(json.dumps(s, indent=1) + "\n")
    for _p in (me_ava.AVA, REPO / "experiments/full_matrix"):             # same import order as me_ava.evaluate
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
    import conf_desc  # noqa: F401
    add_now_pairs(NOW["ava256"])
    me_ava.SPEC = SPEC
    me_ava.evaluate(workers)


# ------------------------------------------------------------------------------------------ summary

def results() -> None:
    import numpy as np
    import pandas as pd
    import me_results as mr

    def read(p):
        return pd.read_csv(p, dtype={"perturbazione": str})

    S = read(WORK / "matrix" / "spearman.csv")
    D = read(WORK / "matrix" / "deltas.csv")
    A = read(OUT / "ava256" / "desc" / "spearman.csv")
    AD = read(OUT / "ava256" / "desc" / "deltas.csv")
    ctrl = {}
    # checks: every already existing row (massive columns included) identical to the sources of me_results
    ref = pd.concat([read(EV / "matrix" / "spearman.csv").query("dominio not in @NOFLIP"),
                     read(EV / "matrix_fv_noflip" / "spearman.csv")], ignore_index=True)
    refd = pd.concat([read(EV / "matrix" / "deltas.csv").query("dominio not in @NOFLIP"),
                      read(EV / "matrix_fv_noflip" / "deltas.csv")], ignore_index=True)
    dkey = ["dominio", "gt", "insieme_righe", "perturbazione", "passo", "tipo", "confronto", "ruolo", "piu_allineato",
            "colonna_a", "colonna_b"]
    for lab, new, old, key, v in (("matrice_spearman", S, ref, KEY, "rho"),
                                  ("matrice_delta", D, refd, dkey, "delta"),
                                  ("ava256_spearman", A, read(EV / "ava256" / "desc" / "spearman.csv"), KEY, "rho"),
                                  ("ava256_delta", AD, read(EV / "ava256" / "desc" / "deltas.csv"), dkey, "delta")):
        old = old[old["dominio"].isin(set(new["dominio"]))]
        m = new.merge(old, on=key, suffixes=("", "_ref"))
        ctrl[lab] = {"righe_compared": int(len(m)), "righe_riferimento": int(len(old)),
                     "righe_new_senza_riferimento": int(len(new) - len(m)),
                     "n_righe_different": int((m["n_righe"] != m["n_righe_ref"]).sum()),
                     **{f"max_abs_diff_{x}": float(np.nanmax(np.abs(m[x].to_numpy(float) - m[f"{x}_ref"].to_numpy(float))))
                        for x in (v, "ic_lo", "ic_hi")}}
        if ctrl[lab]["righe_compared"] != len(old):
            raise SystemExit(f"{lab}: {len(old) - len(m)} reference rows without a match")
    # crop subset (in git): source of the numbers
    cols = [f"{m}|form_cal" for m in MODELS] + [PAPER, ICP]
    sub_s = pd.concat([
        S[(S.insieme_righe == "crop") & (S.passo == "common") & (S["gt"] == "fr") & S.colonna.isin(cols + [NOW["dev"]])],
        A[(A.insieme_righe == "crop") & (A.passo == CONF) & (A["gt"] == "fr") & A.colonna.isin(cols + [NOW["ava256"]])]],
        ignore_index=True)
    sub_d = pd.concat([
        D[(D.insieme_righe == "crop") & (D.passo == "common") & (D["gt"] == "fr") & (D.tipo == "large")
          & D.colonna_a.isin(cols[:2]) & D.colonna_b.isin([ICP, NOW["dev"], PAPER])],
        AD[(AD.insieme_righe == "crop") & (AD.passo == CONF) & (AD["gt"] == "fr") & (AD.tipo == "large")
           & AD.colonna_a.isin(cols[:2]) & AD.colonna_b.isin([ICP, NOW["ava256"], PAPER])]], ignore_index=True)
    ps, pdl = OUT / "spearman.csv", OUT / "deltas.csv"
    sub_s.to_csv(ps, index=False)
    sub_d.to_csv(pdl, index=False)
    sub_s, sub_d = read(ps), read(pdl)
    tr = {m: mr.training(m) for m in MODELS}
    con = {m: mr.contamination(m, tr[m]) for m in MODELS}
    rows = []

    def add(model, dom, lettura, tipo, r, i, path, val):
        rows.append({"modello": model, "analisi": "crop_descriptive", "dominio": dom, "gt": "fr",
                     "insieme_righe": "crop", "passo": r["passo"], "lettura": lettura, "tipo": tipo,
                     "valore": float(r[val]), "ic_lo": float(r["ic_lo"]), "ic_hi": float(r["ic_hi"]),
                     "p_le0": float(r["p_le0"]) if tipo != "valore" else np.nan, "n_righe": int(r["n_righe"]),
                     "n_soggetti": int(r["n_soggetti"]), "seme": int(r["seme"]),
                     "contaminazione": con[model][dom][0] if model in con else "-", "fonte": mr.src(path, i)})

    for dom in VIEWS + ("ava256",):
        now = NOW["ava256" if dom == "ava256" else "dev"]
        for c, lab in [(f"{m}|form_cal", m) for m in MODELS] + [(PAPER, "riferimento: paper s1234"),
                                                               (ICP, "riferimento: ICP mm"),
                                                               (now, "riferimento: NoW metrical")]:
            i, r = mr.one(sub_s, dominio=dom, colonna=c)
            add(lab, dom, "d_F cal." if "|" in c and not c.startswith("plugin") else c, "valore", r, i, ps, "rho")
        for m in MODELS:
            for b, t in ((ICP, "delta_vs_icp_mm"), (now, "delta_vs_now_metrical"), (PAPER, "delta_vs_paper_s1234")):
                i, r = mr.one(sub_d, dominio=dom, colonna_a=f"{m}|form_cal", colonna_b=b)
                add(m, dom, "d_F cal.", t, r, i, pdl, "delta")
    with open(OUT / "metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ctrl["contaminazione"] = {m: {d: con[m][d][0] for d in VIEWS + ("ava256",)} for m in MODELS}
    (OUT / "controls.json").write_text(json.dumps(ctrl, indent=1) + "\n")
    write_md(pd.DataFrame(rows), ctrl)


def write_md(R, ctrl: dict) -> None:
    import me_results as mr
    doms = VIEWS + ("ava256",)
    L = ["# Massive models: crop (descriptive)", "",
         "Generated by `experiments/massive_eval/me_crop.py results` (sources: `metrics.csv`, column `fonte` = file:line). As "
         "the paper's Tab. supp:tab:crop: FR, rows with a cropped mesh against a different topology (`insieme_righe` "
         "crop), d_F cal. (c from `calib/`, fixed beforehand); development step `common` (mask and replicates of the matrix), "
         "Ava-256 step `confirmatory (+inf)` DESCRIPTIVE ONLY (spec copied, new outputs, frozen test not "
         "touched). 95% CI, 1000 subject-level replicates. Paired deltas on the same replicates, positive = massive "
         "better. NoW metrical: exact landmarks on development, detector on Ava-256 (the rows of the paper's "
         "table). Cells `[IN]` = in-domain (contamination as in `../results.md`).", "",
         "| row | " + " | ".join(DNAME[d] for d in doms) + " |", "|---|" + "---|" * len(doms)]

    def cell(mod, d, t):
        x = R[(R.modello == mod) & (R.dominio == d) & (R.tipo == t)]
        if len(x) != 1:
            return "-"
        mk = " [IN]" if x.contaminazione.iloc[0] == "IN-DOMAIN" else ""
        return mr.f3(x.valore.iloc[0], x.ic_lo.iloc[0], x.ic_hi.iloc[0], t != "valore") + mk

    for mod, lab in (("riferimento: ICP mm", "Rigid ICP + Chamfer, mm"), ("riferimento: NoW metrical", "NoW metrical"),
                     ("riferimento: paper s1234", "paper s1234, d_F cal.")):
        L.append(f"| {lab} | " + " | ".join(cell(mod, d, "valore") for d in doms) + " |")
    for m in MODELS:
        for t, tl in (("valore", "rho"), ("delta_vs_icp_mm", "delta vs ICP mm"),
                      ("delta_vs_now_metrical", "delta vs NoW metrical"), ("delta_vs_paper_s1234", "delta vs paper s1234")):
            L.append(f"| {m}, d_F cal., {tl} | " + " | ".join(cell(m, d, t) for d in doms) + " |")
    L += ["", "## Reproduction checks", ""]
    for k in ("matrice_spearman", "matrice_delta", "ava256_spearman", "ava256_delta"):
        c = ctrl[k]
        L.append(f"- {k}: {c['righe_compared']}/{c['righe_riferimento']} reference rows found, n_righe "
                 f"different {c['n_righe_different']}, maximum gap " + ", ".join(
                     f"{x[13:]} {v:.1e}" for x, v in c.items() if x.startswith("max_abs_diff_"))
                 + f"; new rows {c['righe_new_senza_riferimento']} (the massive - NoW metrical deltas).")
    L += ["", "References: development `matrix/` (HIFI3D, FaceScape) and `matrix_fv_noflip/` (FaceVerse, FV neutral, without "
          "flipped faces), Ava-256 `ava256/desc`. Full fm_eval outputs in `experiments/runs/massive_eval/crop/matrix` "
          "(outside git).", ""]
    (OUT / "results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("matrix", "ava", "results"))
    p.add_argument("--workers", type=int, default=32)
    a = p.parse_args()
    {"matrix": lambda: matrix(a.workers), "ava": lambda: ava(a.workers), "results": results}[a.step]()


if __name__ == "__main__":
    main()

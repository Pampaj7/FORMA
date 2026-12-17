#!/usr/bin/env python3
"""Massive models: summary (``results.md``, ``metrics.csv``, ``controls.json``) from the outputs of the three chains, with
the source (file:line) of every number and the contamination of every cell. No new computation.

    experiments/run.sh experiments/massive_eval/me_results.py           (after the steps matrix, famos_id_eval, ava_eval of me.sbatch)

Readings (as the paper's "10x identities" row): development matrix (``matrix/``, FaceVerse and FV neutral from
``matrix_fv_noflip/``; those of ``matrix/`` with flipped faces remain as SUPERSEDED, ``fm_eval``), set ``nocrop``,
step ``common``: FR with d_F cal. (c from ``calib/``) and d_F uncalibrated (c = 1), SR with d_P; recognition on FaMoS TEST
(``famos_id/``, ``ei.py``): rank-1, mAP, AUC (and EER) for the three readings; Ava-256 (``ava256/desc``, ``conf_desc.py``),
DESCRIPTIVE ONLY, step ``confirmatory (+inf)`` (the one of the C3M e123 row in the table), set ``nocrop``.
Paired deltas on the same replicates: massive - paper model (factorized s1234, same reading) and massive - ICP +
Chamfer in mm (matrix and Ava-256: ``tipo`` = ``large`` of ``me_matrix``; FaMoS: ``deltas.csv`` of ei, positive = the
massive model better, EER included). Checks: the already existing columns must come out identical to the paper's sources
(full matrix, ``ava256_conf/desc``, ``external_famos_id``).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[1]
EV = REPO / "experiments/runs/evidence"
OUT = EV / "massive_eval"
RUNS = REPO / "experiments/runs/massive_release"
MODELS = {"massive_main": ("main", "main_a100", "main (release, 8 sources), 330k steps"),
          "massive_open": ("open", "release_open", "open (GNM, ICT, FLAME 2023 Open), 230k steps")}
DOMS = ("hifi3d", "facescape", "faceverse", "faceverse_neutral", "famos")
DNAME = {"hifi3d": "HIFI3D", "facescape": "FaceScape", "faceverse": "FaceVerse", "faceverse_neutral": "FV neutral",
         "famos": "FaMoS", "ava256": "Ava-256 (descr.)"}
READS = (("fr", "form_cal", "d_F cal."), ("fr", "form", "d_F c=1"), ("sr", "shape", "d_P"))
PAPER, ICP = "factorized_s1234", "mm_rigid_icp_chamfer"
CONF = "confirmatory (+inf)"
NOFLIP = ("faceverse", "faceverse_neutral")             # redone without FORMA_ZS_FLIP_FACES (matrix_fv_noflip/)
# analysis of the metrics.csv rows with flipped faces (matrix/): superseded, the model sees the normals reversed
FLIP_OLD = "matrice_dev_flip_SUPERATA"
# evaluation domain -> training source that makes it in-domain (sources.SOURCE_PRESETS["release"])
IN_DOMAIN = {"hifi3d": "hifi3d", "facescape": "facescape", "faceverse": "faceverse", "faceverse_neutral": "faceverse",
             "famos": "famos"}


def rel(p: Path) -> str:
    return str(Path(p).relative_to(REPO))


def src(path: Path, i: int) -> str:
    return f"{rel(path)}:{int(i) + 2}"                    # line of the file (header = 1)


def training(model: str) -> dict:
    """Training sources and views per source (``node0/producers.json``), producer line with sources and exclusions."""
    run = RUNS / MODELS[model][1]
    pj = json.loads((run / "node0" / "producers.json").read_text())
    log = (run / "node0" / "producers.log").read_text().splitlines()
    k = next(i for i, x in enumerate(log) if x.startswith("[producer] sources"))       # sources, roles, exclusions
    return {"views_by_domain": pj["views_by_domain"], "views": pj["views"],
            "fonte_viste": f"{rel(run / 'node0' / 'producers.json')} (views_by_domain)",
            "riga_producer": log[k], "fonte_producer": f"{rel(run / 'node0' / 'producers.log')}:{k + 1}"}


def contamination(model: str, tr: dict) -> dict:
    """{domain: (short label, reason)}: IN-DOMAIN if the generator / dataset of the domain is among the sources."""
    split = json.loads((REPO / "experiments/famos/split.json").read_text())
    seen = set(tr["views_by_domain"])
    out = {}
    for d, s in IN_DOMAIN.items():
        if s in seen and d == "famos":
            ov = sorted(set(split["train"]) & set(split["test"]))
            out[d] = ("IN-DOMAIN", f"FaMoS TRAIN in training ({tr['views_by_domain']['famos']} views; 74 persons, 6 "
                      f"held out); same capture and registration system. TEST persons excluded (FamosSource; "
                      f"TRAIN and TEST persons in common: {len(ov)}, experiments/famos/split.json): no shared identity")
        elif s in seen:
            out[d] = ("IN-DOMAIN", f"generator '{s}' in training ({tr['views_by_domain'][s]} views): same 3DMM as the "
                      "evaluation identities; exact identities not shared by construction (continuous coefficients, "
                      "independent training seeds; not verified coefficient by coefficient)")
        elif d == "famos" and "flame2023" in seen:
            out[d] = ("near", "zero-shot for persons and dataset (no FaMoS view), but FLAME 2023 Open in training "
                      f"({tr['views_by_domain']['flame2023']} views): FaMoS is registered on FLAME (topology and GT)")
        else:
            out[d] = ("zero-shot", f"domain generator not in training (sources: {', '.join(sorted(seen))})")
    out["ava256"] = ("zero-shot", "no Ava-256 source (always excluded, design notes (not included))")
    return out


def matrix_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    """spearman and deltas of ``matrix/`` with FaceVerse and FV neutral taken from ``matrix_fv_noflip/`` (embeddings of the two
    models without flipped faces: ``me.sbatch`` step dev_noflip, ``normals.json``)."""
    out = []
    for f in ("spearman.csv", "deltas.csv"):
        x = pd.read_csv(OUT / "matrix" / f, dtype={"perturbazione": str})
        y = pd.read_csv(OUT / "matrix_fv_noflip" / f, dtype={"perturbazione": str})
        if sorted(set(y["dominio"])) != sorted(NOFLIP):
            raise SystemExit(f"matrix_fv_noflip/{f}: domains {sorted(set(y['dominio']))}")
        out.append(pd.concat([x[~x["dominio"].isin(NOFLIP)], y], ignore_index=True))
    return out[0], out[1]


def pick(df: pd.DataFrame, **kw) -> pd.DataFrame:
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).to_numpy()
    return df[m]


def one(df: pd.DataFrame, **kw):
    x = pick(df, **kw)
    if len(x) != 1:
        raise SystemExit(f"{len(x)} rows for {kw}")
    return x.index[0], x.iloc[0]


def control_rows(new: pd.DataFrame, old: pd.DataFrame, key: list, vals: tuple, skip: str) -> dict:
    """Rows of ``new`` with the same keys in ``old`` (columns not of the massive models): maximum gap."""
    new = new[~new["colonna"].astype(str).str.startswith(skip)]
    old = old[old["dominio"].isin(set(new["dominio"]))]
    m = new.merge(old, on=key, suffixes=("", "_ref"))
    out = {"rows_matched": int(len(m)), "rows_ref": int(len(old)), "rows_new_without_ref": int(len(new) - len(m)),
           "n_righe_different": int((m["n_righe"] != m["n_righe_ref"]).sum())}
    for v in vals:
        out[f"max_abs_diff_{v}"] = float(np.nanmax(np.abs(m[v].to_numpy(float) - m[f"{v}_ref"].to_numpy(float))))
    return out


def main() -> None:
    rows, ctrl = [], {"calibration": {}, "training": {}}
    tr = {m: training(m) for m in MODELS}
    con = {m: contamination(m, tr[m]) for m in MODELS}
    cal = {m: json.loads((OUT / "calib" / f"{k}.json").read_text()) for m, (k, _, _) in MODELS.items()}
    for m, (k, _, _) in MODELS.items():
        p = OUT / "calib_paper" / k / "calib.json"
        ctrl["calibration"][m] = {"c": cal[m]["c_median"], "c_ls": cal[m]["c_ls"],
                                   "c_with_expressions": cal[m]["with_expressions"]["c_median"],
                                   "c_per_dominio": {d: cal[m][f"c_median_{d}"] for d in cal[m]["generators"]},
                                   "fonte": rel(OUT / "calib" / f"{k}.json")}
        if p.exists():
            cp = json.loads(p.read_text())
            ctrl["calibration"][m]["catena_paper_heldout_C3M"] = {
                "c": cp["c_median"], "c_ls": cp["c_ls"], **{f"c_{d}": cp[f"c_median_{d}"] for d in ("bfm", "ict", "gnm")},
                "fonte": rel(p)}
        ctrl["training"][m] = {kk: v for kk, v in tr[m].items()}

    def add(model, analisi, dom, gt, metrica, lettura, tipo, r, i, path, extra=None):
        rows.append({"modello": model, "analisi": analisi, "dominio": dom, "gt": gt, "metrica": metrica,
                     "lettura": lettura, "tipo": tipo, "valore": float(r[extra or ("rho" if tipo == "valore" else "delta")]),
                     "ic_lo": float(r["ic_lo"]), "ic_hi": float(r["ic_hi"]),
                     "p_le0": float(r["p_le0"]) if "p_le0" in r and tipo != "valore" else np.nan,
                     "n_righe": int(r["n_righe"]) if "n_righe" in r else np.nan,
                     "n_soggetti": int(r["n_soggetti"]) if "n_soggetti" in r else np.nan,
                     "seme": int(r["seme"]) if "seme" in r else np.nan,
                     "contaminazione": con[model][dom][0], "fonte": src(path, i)})

    # --- development matrix: the full outputs of fm_eval (matrix/, 56 MB, outside git: they repeat the full matrix)
    # and in git the subset of the massive models and of the references (matrix_massive/), which is the source of the numbers
    S, D = matrix_frames()
    ps, pd_ = OUT / "matrix_massive" / "spearman.csv", OUT / "matrix_massive" / "deltas.csv"
    ps.parent.mkdir(parents=True, exist_ok=True)
    refs = [f"{PAPER}|{r}" for _, r, _ in READS] + [ICP]
    S = S[S["colonna"].str.startswith("massive_") | S["colonna"].isin(refs)].reset_index(drop=True)
    S.to_csv(ps, index=False)
    D[D["tipo"] == "large"].reset_index(drop=True).to_csv(pd_, index=False)
    S_full = matrix_frames()[0]
    S = pd.read_csv(ps, dtype={"perturbazione": str})
    D = pd.read_csv(pd_, dtype={"perturbazione": str})
    base = dict(insieme_righe="nocrop", perturbazione="-", passo="common")
    for m in MODELS:
        for dom in DOMS:
            for gt, rd, lab in READS:
                i, r = one(S, dominio=dom, gt=gt, colonna=f"{m}|{rd}", **base)
                add(m, "matrice_dev", dom, gt, "spearman", lab, "valore", r, i, ps)
                for b, t in ((f"{PAPER}|{rd}", "delta_vs_paper_s1234"), (ICP, "delta_vs_icp_mm")):
                    i, r = one(D, dominio=dom, gt=gt, tipo="large", colonna_a=f"{m}|{rd}", colonna_b=b, **base)
                    add(m, "matrice_dev", dom, gt, "spearman", lab, t, r, i, pd_)
    S0 = pd.read_csv(EV / "full_matrix" / "spearman.csv", dtype={"perturbazione": str})
    ctrl["matrice_vs_full_matrix"] = control_rows(
        S_full, S0, ["dominio", "gt", "insieme_righe", "perturbazione", "passo", "colonna"], ("rho", "ic_lo", "ic_hi"), "massive_")
    # --- FaceVerse and FV neutral of the massive models WITH flipped faces (matrix/, before matrix_fv_noflip/): SUPERSEDED, only
    # for the record (in git the subset in matrix_massive/flip_superato_*.csv)
    fs, fd = OUT / "matrix_massive" / "flip_superato_spearman.csv", OUT / "matrix_massive" / "flip_superato_deltas.csv"
    S1 = pd.read_csv(OUT / "matrix" / "spearman.csv", dtype={"perturbazione": str})
    D1 = pd.read_csv(OUT / "matrix" / "deltas.csv", dtype={"perturbazione": str})
    S1[S1["dominio"].isin(NOFLIP) & S1["colonna"].str.startswith("massive_")].reset_index(drop=True).to_csv(fs, index=False)
    D1[D1["dominio"].isin(NOFLIP) & (D1["tipo"] == "large")].reset_index(drop=True).to_csv(fd, index=False)
    S1, D1 = pd.read_csv(fs, dtype={"perturbazione": str}), pd.read_csv(fd, dtype={"perturbazione": str})
    for m in MODELS:
        for dom in NOFLIP:
            for gt, rd, lab in READS:
                i, r = one(S1, dominio=dom, gt=gt, colonna=f"{m}|{rd}", **base)
                add(m, FLIP_OLD, dom, gt, "spearman", lab, "valore", r, i, fs)
                for b, t in ((f"{PAPER}|{rd}", "delta_vs_paper_s1234"), (ICP, "delta_vs_icp_mm")):
                    i, r = one(D1, dominio=dom, gt=gt, tipo="large", colonna_a=f"{m}|{rd}", colonna_b=b, **base)
                    add(m, FLIP_OLD, dom, gt, "spearman", lab, t, r, i, fd)
    # --- Ava-256, descriptive
    pa, pad = OUT / "ava256" / "desc" / "spearman.csv", OUT / "ava256" / "desc" / "deltas.csv"
    A = pd.read_csv(pa, dtype={"perturbazione": str})
    AD = pd.read_csv(pad, dtype={"perturbazione": str})
    abase = dict(insieme_righe="nocrop", perturbazione="-", passo=CONF)
    for m in MODELS:
        for gt, rd, lab in READS:
            i, r = one(A, dominio="ava256", gt=gt, colonna=f"{m}|{rd}", **abase)
            add(m, "ava256_descriptive", "ava256", gt, "spearman", lab, "valore", r, i, pa)
            for b, t in ((f"{PAPER}|{rd}", "delta_vs_paper_s1234"), (ICP, "delta_vs_icp_mm")):
                i, r = one(AD, dominio="ava256", gt=gt, tipo="large", colonna_a=f"{m}|{rd}", colonna_b=b, **abase)
                add(m, "ava256_descriptive", "ava256", gt, "spearman", lab, t, r, i, pad)
    A0 = pd.read_csv(EV / "ava256_conf" / "desc" / "spearman.csv", dtype={"perturbazione": str})
    ctrl["ava256_vs_ava256_conf_desc"] = control_rows(
        A[~A["colonna"].str.startswith("c3m_e123_a10")], A0,
        ["dominio", "gt", "insieme_righe", "perturbazione", "passo", "colonna"], ("rho", "ic_lo", "ic_hi"), "massive_")
    g = A[A["colonna"].str.startswith("c3m_e123_a10")].assign(colonna=lambda x: x["colonna"].str.replace(
        "c3m_e123_a10", "factorizedc3m_e123")).merge(A, on=["gt", "insieme_righe", "perturbazione", "passo", "colonna"],
                                                     suffixes=("", "_a100"))
    ctrl["ava256_gpu_c3m_A10_vs_A100"] = {"rows": int(len(g)), **{f"max_abs_diff_{v}": float(np.nanmax(np.abs(
        g[v].to_numpy(float) - g[f"{v}_a100"].to_numpy(float)))) for v in ("rho", "ic_lo", "ic_hi")}}
    # --- FaMoS TEST, recognition
    pf, pfd = OUT / "famos_id" / "metrics.csv", OUT / "famos_id" / "deltas.csv"
    F = pd.read_csv(pf)
    FD = pd.read_csv(pfd)
    for m in MODELS:
        for gt, rd, lab in READS:
            for met in ("rank1", "mAP", "AUC", "EER"):
                i, r = one(F, colonna=f"{m}|{rd}", metrica=met)
                add(m, "famos_id", "famos", "-", met, lab, "valore", r, i, pf, extra="valore")
                rows[-1].update(n_righe=int(r["n_coppie"]), n_soggetti=int(r["n_soggetti"]), seme=int(r["seme"]))
                for b, t in ((f"{PAPER}|{rd}", "delta_vs_paper_s1234"), ("icp|mm", "delta_vs_icp_mm")):
                    i, r = one(FD, nostro=f"{m}|{rd}", concorrente=b, metrica=met)
                    add(m, "famos_id", "famos", "-", met, lab, t, r, i, pfd)
                    rows[-1].update(seme=int(r["seme"]))
    F0 = pd.read_csv(EV / "external_famos_id" / "metrics.csv")
    mm = F[F["colonna"].str.startswith(PAPER) | ~F["nostro"].astype(bool)].merge(
        F0, on=["colonna", "metrica"], suffixes=("", "_ref"))
    ctrl["famos_id_vs_external_famos_id"] = {"rows_matched": int(len(mm)), "max_abs_diff": float(np.nanmax(np.abs(
        mm[["valore", "ic_lo", "ic_hi"]].to_numpy(float) - mm[["valore_ref", "ic_lo_ref", "ic_hi_ref"]].to_numpy(float))))}
    ctrl["famos_id_embed"] = {p.stem: json.loads(p.read_text()) for p in sorted((OUT / "famos_id" / "controls").glob("embed_*.json"))}
    # --- outputs
    with open(OUT / "metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ctrl["contaminazione"] = {m: {d: {"label": a, "motivo": b} for d, (a, b) in c.items()} for m, c in con.items()}
    (OUT / "controls.json").write_text(json.dumps(ctrl, indent=1, default=str) + "\n")
    write_md(pd.DataFrame(rows), ctrl, cal, con, tr)


def f3(v, lo, hi, sign=False) -> str:
    f = "{:+.3f}" if sign else "{:.3f}"
    return f"{f.format(v)} [{f.format(lo)}, {f.format(hi)}]"


def write_md(R: pd.DataFrame, ctrl: dict, cal: dict, con: dict, tr: dict) -> None:
    L = ["# Massive models: evaluation with the pipeline of the \"10x identities\" row", "",
         "Generated by `experiments/massive_eval/me_results.py` (sources: `metrics.csv`, column `fonte` = file:line of every "
         "number). Final EMA checkpoints: main `main_a100` epoch330 (330k steps, job <job> + <job>), open "
         "`release_open` epoch230 (230k steps, job <job>). No number of these models is in the claims of the "
         "paper (design notes (not included)); Ava-256 DESCRIPTIVE ONLY, outside the confirmatory test (frozen test untouched).",
         "", "## Calibration c (fixed and committed before any evaluation)", "",
         "`fact_calib.calib_one` on the synthetic held-out set of the model's training generators (`me_calib.py`): "
         "same-domain pairs, different identities and labels, no crop, neutral views; c = median GT d_P / "
         "median model d_P.", "", "| model | c | c_LS | c with expressions | c per domain | paper chain "
         "(held-out C3M bfm/ict/gnm), check | source |", "|---|---|---|---|---|---|---|"]
    for m, c in ctrl["calibration"].items():
        cp = c.get("catena_paper_heldout_C3M")
        cps = (f"{cp['c']:.4f} (bfm {cp['c_bfm']:.3f}, ict {cp['c_ict']:.3f}, gnm {cp['c_gnm']:.3f})" if cp else "-")
        L.append(f"| {m} | {c['c']:.4f} | {c['c_ls']:.4f} | {c['c_with_expressions']:.4f} | "
                 + ", ".join(f"{d} {v:.3f}" for d, v in c["c_per_dominio"].items()) + f" | {cps} | `{c['fonte']}` |")
    nm = json.loads((OUT / "normals.json").read_text())
    tr_z = [v["z_mediana"] for v in nm["training_heldout"].values()]
    L += ["", "Reference: paper model s1234 c = 0.4053, C3M e123 c = 0.2573 (`factorized_calibration.csv`).", "",
          "## Orientation of the input normals (`me_normals.py`, `normals.json`)", "",
          "FaceVerse and FV neutral of the two models are evaluated WITHOUT flipped faces (`me.sbatch` step `dev_noflip`, "
          "new operators, same views, mask, seeds and replicates; outputs in `matrix_fv_noflip/`): the "
          "`FORMA_ZS_FLIP_FACES=1` step of eval_body.sh applies to the paper's models (REMESH training, inward "
          "normals), while the stream generates all domains with outward normals. Median z of the mean "
          f"normal in the model frame: training (held-out, 8 domains) from {min(tr_z):+.3f} to {max(tr_z):+.3f}; "
          "evaluation: " + "; ".join(f"{k} {v['z_mediana']:+.3f}" for k, v in nm["evaluation"].items()) +
          ". The other domains (HIFI3D, FaceScape, FaMoS, Ava-256) do not go through the flip and have the same orientation as "
          "training.", "",
          "## Contamination (from the training configuration)", ""]
    for m in MODELS:
        L.append(f"- **{m}** ({MODELS[m][2]}): sources " + ", ".join(f"{d} ({n} views)" for d, n in
                                                                  tr[m]["views_by_domain"].items())
                 + f" (`{tr[m]['fonte_viste']}`; roles, purpose and excluded FaMoS persons in `{tr[m]['fonte_producer']}`).")
        for d in DOMS + ("ava256",):
            L.append(f"  - {DNAME[d]}: **{con[m][d][0]}**. {con[m][d][1]}.")
    L += ["- For both (and for the paper's models): HIFI3D, FaceVerse and FaceScape dev were used in the choice "
          "of the recipe (design notes (not included)).", "",
          "## Development matrix (nocrop, common step; 95% CI, 1000 subject-level replicates, seeds of the matrix)", "",
          "Marked cells: `[IN]` = in-domain, `[~]` = near domain; no mark = zero-shot. FaceVerse and FV neutral "
          "from `matrix_fv_noflip/` (without flipped faces), the rest from `matrix/`.", ""]
    for m in MODELS:
        L += [f"### {m}", "", "| reading | GT | " + " | ".join(DNAME[d] for d in DOMS) + " | " + DNAME["ava256"] + " |",
              "|---|---|" + "---|" * (len(DOMS) + 1)]
        for gt, rd, lab in READS:
            for t, tl in (("valore", "rho"), ("delta_vs_paper_s1234", "delta vs paper s1234"),
                          ("delta_vs_icp_mm", "delta vs ICP mm")):
                cells = []
                for d in DOMS + ("ava256",):
                    an = "ava256_descriptive" if d == "ava256" else "matrice_dev"
                    x = R[(R.modello == m) & (R.analisi == an) & (R.dominio == d) & (R.lettura == lab) & (R.tipo == t)]
                    mk = {"IN-DOMAIN": " [IN]", "near": " [~]"}.get(con[m][d][0], "")
                    cells.append(f3(x.valore.iloc[0], x.ic_lo.iloc[0], x.ic_hi.iloc[0], t != "valore") + mk if len(x) else "-")
                L.append(f"| {lab}, {tl} | {gt.upper()} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["### SUPERSEDED: FaceVerse and FV neutral with flipped faces (`matrix/`, commit <commit>)", "",
          "Evaluated with `FORMA_ZS_FLIP_FACES=1` (fv / fvn steps of eval_body.sh, valid for the paper's models): the "
          "massive models saw the normals pointing inward, the opposite of training (section on the normals). Replaced "
          "by the FaceVerse and FV neutral columns above (`matrix_fv_noflip/`); here only for the record, source "
          "`matrix_massive/flip_superato_*.csv`, in `metrics.csv` analysis `" + FLIP_OLD + "`.", "",
          "| model | reading | GT | FaceVerse, rho | delta vs paper s1234 | FV neutral, rho | delta vs paper s1234 |",
          "|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for gt, rd, lab in READS:
            cells = []
            for d in NOFLIP:
                for t in ("valore", "delta_vs_paper_s1234"):
                    x = R[(R.modello == m) & (R.analisi == FLIP_OLD) & (R.dominio == d) & (R.lettura == lab) & (R.tipo == t)]
                    cells.append(f3(x.valore.iloc[0], x.ic_lo.iloc[0], x.ic_hi.iloc[0], t != "valore"))
            L.append(f"| {m} | {lab} | {gt.upper()} | " + " | ".join(cells) + " |")
    L += ["", "## FaMoS TEST, recognition (150 raw scans, 15 persons; `ei.py`)", "",
          "Delta: positive = massive better (EER: competitor - massive).", ""]
    for m in MODELS:
        L += [f"### {m} ({con[m]['famos'][0]})", "", "| reading | | rank-1 | mAP | AUC | EER |", "|---|---|---|---|---|---|"]
        for _, rd, lab in READS:
            for t, tl in (("valore", "value"), ("delta_vs_paper_s1234", "delta vs paper s1234"),
                          ("delta_vs_icp_mm", "delta vs ICP mm")):
                cells = []
                for met in ("rank1", "mAP", "AUC", "EER"):
                    x = R[(R.modello == m) & (R.analisi == "famos_id") & (R.lettura == lab) & (R.tipo == t) & (R.metrica == met)]
                    cells.append(f3(x.valore.iloc[0], x.ic_lo.iloc[0], x.ic_hi.iloc[0], t != "valore"))
                L.append(f"| {lab} | {tl} | " + " | ".join(cells) + " |")
        L.append("")
    c1, c2, c3 = ctrl["matrice_vs_full_matrix"], ctrl["ava256_vs_ava256_conf_desc"], ctrl["famos_id_vs_external_famos_id"]
    L += ["## Reproduction checks", "",
          f"- Matrix: {c1['rows_matched']} rows of `matrix/spearman.csv` (non-massive columns) with the same keys as "
          f"`full_matrix/spearman.csv`; n_righe different {c1['n_righe_different']}; maximum point gap "
          f"{c1['max_abs_diff_rho']:.2e}, CI {max(c1['max_abs_diff_ic_lo'], c1['max_abs_diff_ic_hi']):.2e}; rows without "
          f"reference {c1['rows_new_without_ref']} (new columns of `celle_missing`). FaceVerse and FV neutral from "
          "`matrix_fv_noflip/` (fm_eval on the two views), the rest from `matrix/`.",
          f"- Ava-256: {c2['rows_matched']} rows against `ava256_conf/desc/spearman.csv`; n_righe different "
          f"{c2['n_righe_different']}; maximum point gap {c2['max_abs_diff_rho']:.2e}, CI "
          f"{max(c2['max_abs_diff_ic_lo'], c2['max_abs_diff_ic_hi']):.2e}. Embeddings on A10 (the A100s of the test "
          "were busy): C3M e123 redone on A10 against its columns on A100, "
          f"{ctrl['ava256_gpu_c3m_A10_vs_A100']['rows']} rows, maximum point gap "
          f"{ctrl['ava256_gpu_c3m_A10_vs_A100']['max_abs_diff_rho']:.2e}, CI "
          f"{max(ctrl['ava256_gpu_c3m_A10_vs_A100']['max_abs_diff_ic_lo'], ctrl['ava256_gpu_c3m_A10_vs_A100']['max_abs_diff_ic_hi']):.2e}.",
          f"- FaMoS recognition: {c3['rows_matched']} rows (paper s1234 and competitors) against "
          f"`external_famos_id/metrics.csv`, maximum gap {c3['max_abs_diff']:.2e}; embeddings against the latents of the "
          "matrix: `" + json.dumps({k: v.get("ok") for k, v in ctrl["famos_id_embed"].items()}) + "`.", "",
          "All in `controls.json`.", ""]
    (OUT / "results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

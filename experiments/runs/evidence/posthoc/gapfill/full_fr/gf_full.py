#!/usr/bin/env python3
"""Cells "--" of supp:tab:full_fr and supp:tab:full_sr (POST HOC / descriptive).

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/gapfill/full_fr/gf_full.py run --workers 16   (READS THE GT)
    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/gapfill/full_fr/gf_full.py report             (rows.tex)

Rows, masks, GT, seeds and 1000 per-subject replicates of the tables: ``experiments/mm_agreement/ma.py`` imported unchanged
(``ma.setup``, ``ma.load``: set ``nocrop`` of the common mask of ``fm_eval`` on the development domains, FaMoS TEST
scan gallery -> scan, Ava-256 no-crop rows and replicates of the frozen run), weighted Spearman and CI of
``fm_eval.replicas`` / ``fm_eval.ci``. Columns computed here:
  * ``openshape|<frame>``, ``uni3d|<frame>``: 1 - cosine (``fm_eval.cosine``) of the embeddings of ``gf_emb3d.py``
    (``can`` = canonical frame of the domain; HIFI3D also ``native`` = recomputed in the native frame and ``saved`` =
    ``experiments/runs/competitors_hifi3d/emb_<m>.npz``, the column of the printed cell);
  * ``<fit>_vb_coef``: Euclidean distance between the vB identity coefficients (``ma_fits.betas``, ``bp.mesh_distances``
    ``coef``, as ``fm_eval.fit_columns``) on HIFI3D, FaceScape, FaceVerse, FV neutral (check against
    ``full_matrix/spearman.csv``) and Ava-256 (new cells);
  * Ava-256, check: canonical composition and d_P of the fits (``ma_tabmain.columns``, the printed cells).
Reproduction checks (before the new numbers): ``ma.repro`` (FORMA-Compact s1, d_F cal., against the sources), the
printed cells above. Cells already computed elsewhere and only read in the ``report`` step: ULRSSM via template FR on Ava-256
(``ava256_conf/desc/spearman.csv``), 11x identities and NICP to a template cs on FV neutral / FaMoS
(``celle_missing/metrics.csv``).

Outputs in this folder and in ``../full_sr/``: ``results.json``, ``rows.tex``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[5]
EV = REPO / "experiments/runs/evidence"
sys.path.insert(0, str(REPO / "experiments" / "mm_agreement"))

import ma  # noqa: E402  (read only)

EMB = REPO / "experiments/runs/gapfill_emb3d"
SAVED = REPO / "experiments/runs/competitors_hifi3d"
NETS = ("openshape", "uni3d")
DRAFT = Path("<local-path>")
DOM = ("hifi3d", "facescape", "faceverse", "faceverse_neutral", "famos", "ava256")   # columns of the tables
FM = EV / "full_matrix/spearman.csv"


def emb_column(path: Path, keys: list, ia, ib, fm) -> np.ndarray:
    pos = {k: i for i, k in enumerate(keys)}
    with np.load(path) as z:
        E = np.asarray(z["E"], np.float64)
        kz = list(zip([str(s) for s in z["subjects"]], [str(t) for t in z["topologies"]]))
    miss = [k for k in kz if k not in pos]
    if miss:
        raise SystemExit(f"{path.name}: {len(miss)} meshes outside the keys, e.g. {miss[:2]}")
    Z = np.full((len(keys), E.shape[1]), np.nan)
    Z[[pos[k] for k in kz]] = E
    return fm.cosine(Z)[ia, ib]


def columns(v: str, X: dict, ns: dict) -> dict:
    import bp
    import bp_paired_e2 as bpe2
    import ma_fits as mf
    fm, cols = ns["fm"], {}
    for m in NETS:
        cols[f"{m}|can"] = emb_column(EMB / f"{m}_{v}.npz", X["keys"], X["ia"], X["ib"], fm)
        if v == "hifi3d":
            cols[f"{m}|native"] = emb_column(EMB / f"{m}_hifi3d_native.npz", X["keys"], X["ia"], X["ib"], fm)
            cols[f"{m}|saved"] = emb_column(SAVED / f"emb_{m}.npz", X["keys"], X["ia"], X["ib"], fm)
    if v != "famos":
        bpv = X.get("bp_view", v)
        for m in mf.FITS:
            D = bp.mesh_distances(mf.betas(bpv, m, X["keys"]), bpe2.fit_context(bpv, m))
            cols[f"{m}_vb_coef"] = D["coef"][X["ia"], X["ib"]]
    if v == "ava256":
        import ma_tabmain as mt
        kk = json.loads((mf.OUT / "k.json").read_text())
        can, _ = mt.columns(v, X, {m: kk[m]["k_canonica"] for m in mf.FITS})
        cols.update({c: x for c, x in can.items() if "|canonica|" in c})
    return cols


def run_view(v: str, X: dict, ns: dict, workers: int) -> tuple[list, dict]:
    fm = ns["fm"]
    t0 = time.time()
    ctrl = {"repro_compact_s1_form_cal": ma.repro(v, X, fm, workers)["factorized_s1234"]}
    cols = columns(v, X, ns)
    rows = X["rows"]
    fin = {c: int(np.isfinite(x[rows]).sum()) for c, x in cols.items()}
    ctrl.update(n_rows=int(len(rows)), finite_rows=fin, seed=X["seed"], n_subjects=X["n_subj"])
    if min(fin.values()) != len(rows):
        raise SystemExit(f"{v}: non-finite columns on the rows of the table {fin} of {len(rows)}")
    meth = list(cols)
    V = fm.replicas(cols, {"fr": X["gt"], "sr": X["gt_sr"]}, X["sa"], X["sb"], X["counts"],
                    {("nocrop", "-"): rows}, meth, workers)[:, 0]                       # (1 + B, gt, method)
    out = []
    for gi, g in enumerate(fm.GTS):
        for mi, c in enumerate(meth):
            x = V[:, gi, mi]
            lo, hi = fm.ci(x)
            out.append({"dominio": v, "gt": g, "colonna": c, "rho": float(x[0]), "ic_lo": float(lo), "ic_hi": float(hi),
                        "n_righe": int(len(rows)), "n_soggetti": X["n_subj"], "seme": X["seed"]})
    ctrl["seconds"] = time.time() - t0
    return out, ctrl


# ---------------------------------------------------------------------------------------------- report

def ci3(r) -> str:
    f = lambda x: f"{x:.3f}".replace("-", "$-$")  # noqa: E731
    return f"\\ci{{{f(r['rho'])}}}{{{f(r['ic_lo'])}}}{{{f(r['ic_hi'])}}}"


def get(S: list, v: str, g: str, c: str) -> dict:
    q = [r for r in S if r["dominio"] == v and r["gt"] == g and r["colonna"] == c]
    if len(q) != 1:
        raise SystemExit(f"{v} {g} {c}: {len(q)} rows")
    return q[0]


def src_cell(path: Path, **kw) -> dict:
    s = pd.read_csv(path, low_memory=False)
    for k, x in kw.items():
        s = s[s[k] == x]
    if len(s) != 1:
        raise SystemExit(f"{path.name} {kw}: {len(s)} rows")
    r = s.iloc[0]
    return {"rho": float(r["rho"]), "ic_lo": float(r["ic_lo"]), "ic_hi": float(r["ic_hi"]),
            "fonte": f"{path.relative_to(REPO)}:{int(s.index[0]) + 2}"}


def draft_row(lines: list, label: str, label_tab: str) -> tuple[int, str]:
    """(line number, text) of the row ``label`` inside the table with ``\\label{label_tab}``."""
    start = next(i for i, x in enumerate(lines) if f"\\label{{{label_tab}}}" in x)
    end = next(i for i in range(start, len(lines)) if "\\end{tabular}" in lines[i])
    q = [i for i in range(start, end) if lines[i].startswith(label + " & ")]
    if len(q) != 1:
        raise SystemExit(f"{label_tab} {label!r}: {len(q)} rows")
    return q[0] + 1, lines[q[0]]


def fill(line: str, new: dict) -> str:
    """Replaces the cells "--" (marks after the cell, if any, are kept) of the columns of ``new``."""
    body = line.rstrip().removesuffix("\\\\").rstrip()
    cells = [c.strip() for c in body.split(" & ")]
    for v, txt in new.items():
        k = 1 + DOM.index(v)
        if cells[k] != "--":
            raise SystemExit(f"cell {v} not empty: {cells[k]}")
        cells[k] = txt
    return " & ".join(cells) + " \\\\"


def checks(S: list) -> dict:
    """Cells already printed, recomputed here against the sources: maximum difference of point and CI."""
    cc = EV / "posthoc/mm_agreement/fits/canonical_comp/spearman.csv"
    pairs = [("hifi3d", g, f"{m}|saved", FM, {"dominio": "hifi3d", "gt": g, "colonna": m, "insieme_righe": "nocrop",
                                              "passo": "common"}) for m in NETS for g in ("fr", "sr")]
    pairs += [(v, g, f"{m}_vb_coef", FM, {"dominio": v, "gt": g, "colonna": f"{m}_vb_coef", "insieme_righe": "nocrop",
                                          "passo": "common"})
              for v in DOM[:4] for m in ("gnm", "flame2023") for g in ("fr", "sr")]
    pairs += [("ava256", g, f"{m}|canonica|{r}", cc, {"dominio": "ava256", "gt": g, "colonna": f"{m}|canonica|{r}"})
              for m in ("gnm", "flame2023") for g, r in (("fr", "comp"), ("sr", "dp"))]
    out = {}
    for v, g, c, src, kw in pairs:
        if not any(r["dominio"] == v for r in S):
            continue
        a, b = get(S, v, g, c), src_cell(src, **kw)
        out[f"{v}|{g}|{c}"] = {"qui": [a["rho"], a["ic_lo"], a["ic_hi"]], "fonte": [b["rho"], b["ic_lo"], b["ic_hi"]],
                               "src": b["fonte"], "max_abs": max(abs(a[k] - b[k]) for k in ("rho", "ic_lo", "ic_hi"))}
    return out


def report() -> None:
    R = json.loads((HERE / "results.json").read_text())
    S = R["spearman"]
    lines = DRAFT.read_text().splitlines()
    ava = EV / "ava256_conf/desc/spearman.csv"
    cm = pd.read_csv(EV / "celle_missing/metrics.csv")

    def cmc(v, g, col):
        q = cm[(cm["dominio"] == v) & (cm["gt"] == g) & (cm["colonna"] == col)].iloc[0]
        return {"rho": q["rho"], "ic_lo": q["ic_lo"], "ic_hi": q["ic_hi"], "fonte": q["fonte"]}

    kw = {"insieme_righe": "nocrop", "passo": "confirmatory (+inf)"}
    read = {"ulrssm_tpl_fr_ava": src_cell(ava, gt="fr", colonna="plugin:ulrssm/faces_xyz|tpl_fr", **kw),
            "ulrssm_pair_fr_ava_repro": src_cell(ava, gt="fr", colonna="plugin:ulrssm/faces_xyz|pair_fr", **kw),
            "c3m_fvn_fr": cmc("faceverse_neutral", "fr", "factorizedc3m_e123|form_cal"),
            "c3m_fvn_sr": cmc("faceverse_neutral", "sr", "factorizedc3m_e123|shape"),
            "nicp_cs_fvn_sr": cmc("faceverse_neutral", "sr", "cs_nicp_template"),
            "nicp_cs_famos_sr": cmc("famos", "sr", "cs_nicp_template")}
    T = {"supp:tab:full_fr": [
        ("GNM fit$^\\dagger$ (vB), coefficients", {"ava256": ci3(get(S, "ava256", "fr", "gnm_vb_coef"))}),
        ("FLAME 2023 fit$^\\dagger$ (vB), coefficients", {"ava256": ci3(get(S, "ava256", "fr", "flame2023_vb_coef"))}),
        ("ULRSSM, map to a template$^\\star$", {"ava256": ci3(read["ulrssm_tpl_fr_ava"])}),
        ("OpenShape (PointBERT)", {v: ci3(get(S, v, "fr", "openshape|can")) for v in DOM[1:]}),
        ("Uni3D", {v: ci3(get(S, v, "fr", "uni3d|can")) for v in DOM[1:]}),
        ("11$\\times$ identities, longer training, $d_F$ calibrated$^\\dagger$",
         {"faceverse_neutral": ci3(read["c3m_fvn_fr"])})],
        "supp:tab:full_sr": [
        ("NICP to a template, size-normalized", {"faceverse_neutral": ci3(read["nicp_cs_fvn_sr"]),
                                                 "famos": ci3(read["nicp_cs_famos_sr"])}),
        ("GNM fit$^\\dagger$, coefficients", {"ava256": ci3(get(S, "ava256", "sr", "gnm_vb_coef"))}),
        ("FLAME 2023 fit$^\\dagger$, coefficients", {"ava256": ci3(get(S, "ava256", "sr", "flame2023_vb_coef"))}),
        ("11$\\times$ identities, longer training, $d_P$", {"faceverse_neutral": ci3(read["c3m_fvn_sr"])})]}
    for tab, rows in T.items():
        out = HERE if tab.endswith("fr") else HERE.parent / "full_sr"
        out.mkdir(exist_ok=True)
        txt = []
        for lab, cells in rows:
            n, line = draft_row(lines, lab, tab)
            txt.append(fill(line, cells))
            R.setdefault("draft_rows", {})[f"{tab}|{lab}"] = n
        (out / "rows.tex").write_text("\n".join(txt) + "\n")
    R["read_cells"] = read
    R["checks"] = checks(S)
    (HERE / "results.json").write_text(json.dumps(R, indent=1, default=float) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("run", "report"))
    p.add_argument("--views", default=",".join(DOM))
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    if a.stage == "run":
        ns = ma.setup()
        S, ctrl = [], {"stamp": ma.stamp()}
        for v in a.views.split(","):
            X = ma.load(v, ns)
            s, ctrl[v] = run_view(v, X, ns, a.workers)
            S += s
            print(f"[gf-full] {v}: {ctrl[v]}", flush=True)
            del X
        (HERE / "results.json").write_text(json.dumps({"spearman": S, "controls": ctrl}, indent=1, default=str) + "\n")
    if a.stage == "report" or a.views == ",".join(DOM):     # trial on fewer domains: no rows.tex
        report()


if __name__ == "__main__":
    main()

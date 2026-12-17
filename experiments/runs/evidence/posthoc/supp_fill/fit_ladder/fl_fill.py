#!/usr/bin/env python3
"""supp:tab:fit_ladder: the step "d_F, c = 1 -> d_F, calibrated c" also for FORMA-Open, FORMA-Full (in-domain on the
validation domains) and FORMA-DGCNN-Open (s1234, seed 1 of the paper), Spearman with FR (POST HOC, descriptive; requested
on 19/11/2026). No new experiment: embeddings and c already saved, constants unchanged.

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/supp_fill/fit_ladder/fl_fill.py run --workers 32   (fl_fill.sbatch; READS THE development GT)
    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/supp_fill/fit_ladder/fl_fill.py tex                (rows.tex, design notes (not included))

HIFI3D, FaceScape, FaceVerse: ``ma.load`` (``cd_eval.view_data``: nocrop rows of the common mask, seeds and 1,000 replicates
per subject of the matrix; Full and Open as ``me_matrix``, FaceVerse without flip) with DGCNN-Open registered as in
``dg_ma.py --set open --seeds 1234`` (``dg_ma.register_open``: dev embeddings of the run, c of ``calib_e230.json``). Spearman
with FR (``fm.replicas``, nocrop set) of the columns ``form`` (c = 1) and ``form_cal`` of Compact s1, Full, Open and
DGCNN-Open s1234. Gate: every cell except DGCNN-Open c = 1 against its source (Compact: ``full_matrix``; Full and Open:
``massive_eval/matrix``, FaceVerse ``matrix_fv_noflip``; DGCNN-Open c cal.: ``dgcnn_open/mm/s1234/spearman_dev.csv``),
point and CI, deviation <= 1e-12; otherwise stop without writing.
Ava-256: the cells already exist (``ava256_conf/desc``, ``massive_eval/ava256/desc``, ``dgcnn_open/ava/s1234``, confirmatory
reading) and are read from there; in ``tex`` check against the recomputation of ``S6_compmech/cm_forma.py`` (same rows and
replicates, <= 1e-9).
``tex``: the two existing rows of FORMA-Compact regenerated = paper (colors removed); new cells = supp:tab:full_fr at 3
decimals where they exist (all except DGCNN-Open c = 1 on the three development domains). Outputs here: ``results.json``,
``rows.tex``, ``design notes (not included)``.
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
sys.path.insert(0, str(REPO / "experiments/point_variants/dgcnn"))
import dg_ma  # noqa: E402  (read only; puts mm_agreement, backbone_ablation, cross_discretization on sys.path)
import ma  # noqa: E402

PAPER = REPO / "paper/main_paper_20261118.tex"
TOL = 1e-12
DOMS = ("hifi3d", "facescape", "faceverse")
MODELS = ("factorized_s1234", "massive_open", "massive_main", "dgcnnopen_s1234")
READ = {"c1": "form", "cal": "form_cal"}
DGO = "dgcnnopen_s1234"
SRC_FM = EV / "full_matrix/spearman.csv"
SRC_ME = {"hifi3d": EV / "massive_eval/matrix/spearman.csv", "facescape": EV / "massive_eval/matrix/spearman.csv",
          "faceverse": EV / "massive_eval/matrix_fv_noflip/spearman.csv"}
SRC_DGO = EV / "dgcnn_open/mm/s1234/spearman_dev.csv"
AVA = {"factorized_s1234": EV / "ava256_conf/desc/spearman.csv", "massive_open": EV / "massive_eval/ava256/desc/spearman.csv",
       "massive_main": EV / "massive_eval/ava256/desc/spearman.csv", DGO: EV / "dgcnn_open/ava/s1234/spearman.csv"}
CM_KEY = {"factorized_s1234": "compact_s1", "massive_open": "open", "massive_main": "full", DGO: "dgcnn_open"}
HEAD = {"massive_open": "\\ours{FORMA-Open}", "massive_main": "\\ours{FORMA-Full}", DGO: "\\ours{FORMA-DGCNN-Open}"}
# rows of supp:tab:full_fr (start of the row) per model and reading; columns HIFI3D, FaceScape, FaceVerse, Ava-256
FULL_FR = {("massive_open", "cal"): "\\ours{FORMA-Open}, $d_F$ calibrated", ("massive_open", "c1"): "\\ours{FORMA-Open}, $d_F$ ($c{=}1$)",
           ("massive_main", "cal"): "\\ours{FORMA-Full}, $d_F$ calibrated", ("massive_main", "c1"): "\\ours{FORMA-Full}, $d_F$ ($c{=}1$)",
           (DGO, "cal"): "\\ours{FORMA-DGCNN-Open}, $d_F$ calibrated"}
FULL_FR_COLS = (0, 1, 2, 5)


def src_dev(view: str, col: str):
    import pandas as pd
    if col.startswith(f"{DGO}|"):
        s = pd.read_csv(SRC_DGO)
        s = s[(s["dominio"] == view) & (s["colonna"] == col) & (s["gt"] == "fr")]
    else:
        s = pd.read_csv(SRC_FM if col.startswith("factorized_") else SRC_ME[view], dtype={"perturbazione": str})
        s = s[(s["passo"] == "common") & (s["gt"] == "fr") & (s["insieme_righe"] == "nocrop") & (s["dominio"] == view) &
              (s["colonna"] == col)]
    return s[["rho", "ic_lo", "ic_hi"]].to_numpy(np.float64)[0] if len(s) == 1 else None


def src_ava(col: str):
    import pandas as pd
    s = pd.read_csv(AVA[col.split("|")[0]])
    s = s[(s["dominio"] == "ava256") & (s["gt"] == "fr") & (s["insieme_righe"] == "nocrop") & (s["colonna"] == col)]
    for k in ("passo", "lettura"):
        if k in s:
            s = s[s[k] == "confirmatory (+inf)"]
    return s[["rho", "ic_lo", "ic_hi"]].to_numpy(np.float64)[0] if len(s) == 1 else None


def run(workers: int) -> None:
    import cd_eval as cd
    dg_ma.SET["name"] = "open"
    dg_ma.WORKERS["n"] = workers
    dg_ma.DG.update({k: v for k, v in dg_ma.SETS["open"].items() if k == DGO})
    _reg = cd.mem.register

    def reg() -> None:                                     # as dg_ma.main --set open: the large models of the paper, then DGCNN-Open
        _reg()
        dg_ma.register_open(cd.fm)

    cd.mem.register = reg
    ma.MODELS.update(dg_ma.DG)
    ma.selftest()
    t0 = time.time()
    ns = ma.setup()
    fm = ns["fm"]
    gi = list(fm.GTS).index("fr")
    out, bad = {}, []
    for v in DOMS:
        t1 = time.time()
        X = ma.load(v, ns)
        cols = {f"{p}|{r}": X["cols"][f"{p}|{r}"] for p in MODELS for r in READ.values()}
        V = fm.replicas(cols, {"fr": X["gt"], "sr": X["gt_sr"]}, X["sa"], X["sb"], X["counts"], {("nocrop", "-"): X["rows"]},
                        list(cols), workers)
        for k, c_ in enumerate(cols):
            x = V[:, 0, gi, k]
            lo, hi = fm.ci(x)
            r = {"rho": float(x[0]), "ic_lo": float(lo), "ic_hi": float(hi), "n_righe": int(len(X["rows"])),
                 "n_soggetti": X["n_subj"], "seme": X["seed"]}
            s = src_dev(v, c_)
            if s is not None:
                r["fonte"] = [float(z) for z in s]
                r["scarto"] = float(np.max(np.abs(np.subtract((r["rho"], lo, hi), s))))
                if not r["scarto"] <= TOL:
                    bad.append(f"{v}|{c_}")
            elif c_ != f"{DGO}|form":
                bad.append(f"{v}|{c_}: without source")
            out[f"{v}|{c_}"] = r
        print(f"[fl-fill] {v}: {time.time() - t1:.0f}s, {json.dumps({k: out[f'{v}|{k}'] for k in cols})}", flush=True)
        del X
    for p in MODELS:                                       # Ava-256: from the sources
        for r in READ.values():
            s = src_ava(f"{p}|{r}")
            if s is None:
                bad.append(f"ava256|{p}|{r}: without source")
                continue
            out[f"ava256|{p}|{r}"] = {"rho": float(s[0]), "ic_lo": float(s[1]), "ic_hi": float(s[2]),
                                      "fonte_file": str(AVA[p].relative_to(REPO))}
    esito = "OK" if not bad else "REPRODUCTION FAILED"
    res = {"label": "POST HOC, DESCRIPTIVE", "esito": esito, "falliti": bad, "definizioni": __doc__,
           "ctrl": {"stamp": ma.stamp(), "c": {p: ns["cal"].get(p) for p in MODELS if p in ns["cal"]},
                    "c_dgcnn_open": dg_ma.open_c(DGO)[0], "secondi": time.time() - t0}, "celle": out}
    (THIS / "results.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(f"[fl-fill] {esito} {bad}", flush=True)
    if bad:
        raise SystemExit(f"[fl-fill] {esito}: {bad}")


def tex() -> None:
    res = json.loads((THIS / "results.json").read_text())
    if res["esito"] != "OK":
        raise SystemExit(f"results.json: {res['esito']}")
    C = res["celle"]
    txt = PAPER.read_text()

    def block(label: str, end: str) -> list:
        b = txt[txt.index(f"\\label{{{label}}}"):]
        return [re.sub(r"\\cellcolor\{[^}]*\}", "", x) for x in b[:b.index(end)].splitlines()]
    fl, ff = block("supp:tab:fit_ladder", "\\end{table}"), block("supp:tab:full_fr", "\\end{table*}")
    chk = {}
    # Ava-256 from the sources = recomputation of cm_forma.py
    cmf = json.loads((THIS.parent / "S6_compmech/results.json").read_text()).get("forma", {})
    if cmf.get("esito") != "OK":
        raise SystemExit("S6_compmech/results.json: cm_forma.py not completed")
    for p in MODELS:
        for r, suf in READ.items():
            x, y = C[f"ava256|{p}|{suf}"], cmf["alto"][f"{CM_KEY[p]}|{r}"]["spearman_fr"]
            chk[f"ava256|{p}|{r} = cm_forma"] = max(abs(x["rho"] - y["valore"]), abs(x["ic_lo"] - y["lo"]),
                                                    abs(x["ic_hi"] - y["hi"])) <= 1e-9

    def cells(p: str, suf: str, ind: bool) -> list:
        v = [f"{C[f'{d}|{p}|{suf}']['rho']:.3f}" for d in (*DOMS, "ava256")]
        return [x + ("$^{\\mathrm{in}}$" if ind and k < len(DOMS) else "") for k, x in enumerate(v)]

    def lines(p: str, ind: bool = False) -> list:
        return [f"  \\hspace{{3pt}}$d_F$, $c{{=}}1$ & " + " & ".join(cells(p, "form", ind)) + " \\\\",
                f"  \\hspace{{3pt}}$^\\dagger$$d_F$, calibrated $c$ & " + " & ".join(cells(p, "form_cal", ind)) + " \\\\"]
    for k, x in enumerate(lines("factorized_s1234")):     # existing rows of FORMA-Compact
        chk[f"paper fit_ladder Compact row {k + 1}"] = x in fl
    for (p, r), start in FULL_FR.items():                  # new cells = supp:tab:full_fr
        line = next(x for x in ff if x.startswith(start))
        v = [re.findall(r"\\ci\{(?:\\textbf\{)?([^{}]*)\}", line)[k] for k in FULL_FR_COLS]
        mine = [f"{C[f'{d}|{p}|{READ[r]}']['rho']:.3f}" for d in (*DOMS, "ava256")]
        chk[f"full_fr {p}|{r}"] = v == mine
        if v != mine:
            print(f"[fl-fill] {p}|{r}: full_fr {v} against {mine}", flush=True)
    ok = all(chk.values())
    L = ["% supp:tab:fit_ladder (POST HOC, descriptive): new blocks after FORMA-Compact, format of the paper, without rank",
         "% colors (to be redone with the new rows); Full: in-domain on the validation domains (not ranked, as in full_fr)"]
    for p in ("massive_open", "massive_main", DGO):
        L += ["  \\midrule", f"  \\multicolumn{{5}}{{@{{}}l}}{{{HEAD[p]}}} \\\\", *lines(p, p == "massive_main")]
    if ok:
        (THIS / "rows.tex").write_text("\n".join(L) + "\n")
    lab = {"factorized_s1234": "FORMA-Compact s1", "massive_open": "FORMA-Open", "massive_main": "FORMA-Full",
           DGO: "FORMA-DGCNN-Open s1234"}
    dl = {"hifi3d": "HIFI3D", "facescape": "FaceScape", "faceverse": "FaceVerse", "ava256": "Ava-256"}
    dev_ = [v["scarto"] for v in C.values() if "scarto" in v]
    P = ["# supp:tab:fit_ladder: provenance of the cells (POST HOC, DESCRIPTIVE)", "",
         f"pre-existing values reproduced: {'yes' if ok else 'no'} (cells of the development domains recomputed against the sources: "
         f"{len(dev_)}, maximum deviation {max(dev_):.1e}; FORMA-Compact rows of the paper regenerated identical; new cells = "
         f"supp:tab:full_fr at 3 decimals; Ava-256 from the sources = recomputation of S6_compmech/cm_forma.py; checks {chk}).", "",
         f"Script `fl_fill.py` (+ `fl_fill.sbatch`), HEAD {res['ctrl']['stamp']['commit']} of {res['ctrl']['stamp']['data']}. "
         "Spearman with FR, nocrop rows; development: mask, seeds and 1,000 replicates per subject of the matrix; Ava-256: 398,000 "
         "pairs, 200 subjects, 1,000 replicates (seed 20261011), confirmatory reading. Only cell computed here for the first "
         "time: FORMA-DGCNN-Open, c = 1, on the three development domains (the others are recomputed and checked, or read).", "",
         "| row | column | value [95% CI] | n | script | input |", "|---|---|---|---|---|---|"]
    for p in MODELS:
        for r, rl in (("form", "d_F, c = 1"), ("form_cal", "d_F, calibrated c")):
            for d in (*DOMS, "ava256"):
                x = C[f"{d}|{p}|{r}"]
                n = f"{x['n_righe']} pairs, {x['n_soggetti']} subjects" if "n_righe" in x else "398000 pairs, 200 subjects"
                if d == "ava256":
                    inp = f"read from `{x['fonte_file']}`"
                elif "fonte" in x:
                    inp = f"recomputed (saved embeddings), = source within {x['scarto']:.0e}"
                else:
                    inp = "NEW: saved dev embeddings of dgcnnopen_s1234 (dev_eval_native), column form of fact_paired"
                P.append(f"| {lab[p]}, {rl} | {dl[d]} | {x['rho']:.4f} [{x['ic_lo']:.4f}, {x['ic_hi']:.4f}] | {n} | "
                         f"fl_fill.py | {inp} |")
    (THIS / "design notes (not included)").write_text("\n".join(P) + "\n")
    print(f"[fl-fill] checks {chk}; written {'rows.tex, ' if ok else ''}design notes (not included)", flush=True)
    if not ok:
        raise SystemExit("[fl-fill] checks NOT passed: rows.tex not written")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("run", "tex"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.stage == "run":
        run(a.workers)
        return                                             # tex after cm_forma.py (check of Ava-256)
    tex()


if __name__ == "__main__":
    main()

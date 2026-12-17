#!/usr/bin/env python3
"""Massive models: supervised linear calibration of the expressions on FaMoS TRAIN (LDA) with
``experiments/famos_calib/fcal.py`` and ``fcal_checks.py`` (imported, unchanged). POST HOC and DESCRIPTIVE.

    experiments/run.sh v3_work/trainer/eval_v3.py -- experiments/massive_eval/me_famos_calib.py embed --model massive_main \
        --checkpoint <pth>                                       (GPU; [s, u] latents of the 730 calibration patches)
    v3_work/unified_gt/run.sh experiments/massive_eval/me_famos_calib.py eval
    v3_work/unified_gt/run.sh experiments/massive_eval/me_famos_calib.py checks
    experiments/run.sh experiments/massive_eval/me_famos_calib.py results
    (me.sbatch, steps fcal_embed, fcal_eval, fcal_checks, fcal_results)

Only the names here. ``me_famos_id.setup``: ``ei.CKPT`` = paper s1234 + the two models (checkpoints from ``calib/``), ``ei.EVID``
-> ``massive_eval/famos_id`` (test latents and distances already computed by ``me_famos_id``, baseline
reference metrics). ``fcal.EVID`` -> ``massive_eval/famos_calib/fcal`` (full fcal outputs), with ``selection.json``, ``folds.json``, ``spec_f*.json``,
``prep_calib.json`` and the embedding check of the paper s1234 copied from ``famos_calib`` (same 73 FaMoS
TRAIN subjects, u part only, same 730 patches, same 5 folds and same competitor grids in ``datasets/FAMOS/calib``).
``embed`` = ``fcal.embed`` (new latents ``datasets/FAMOS/calib/emb/<model>.npz``; check: the 150 test patches
redone against the latents of ``me_famos_id``). ``eval`` = ``fcal.evaluate``: choice of lam, k (and of the other parameters)
by cross-validation over the folds, then fit on the 73 subjects and test on the 15 of FaMoS TEST; the paper s1234 redone
alongside as a check against ``famos_calib/metrics.csv``. ``checks`` = ``fcal_checks.main`` once per model with
``LAM``, ``K`` = the LDA configuration chosen by ``eval`` for THAT model (for the paper s1234 it was 0.01 / 16, the one
of ``fcal_checks``): disjoint sequences (252 5/5 splits), bootstrap of the calibration subjects, permuted
labels, near duplicates; outputs ``fcal/controlli_audit_<model>.json`` / ``fcal/controlli_audit_lso_<model>.csv``.
``results``: ``famos_calib/metrics.csv`` (source = file:line), ``results.md``, ``controls.json``.
**Contamination**: the main model saw in training the FaMoS recordings of 74 TRAIN persons; ``results``
counts how many of the 73 calibration subjects are among them (``producers.log``, excluded persons).
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[1]
for _p in (THIS, REPO / "experiments/famos_calib"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import me_famos_id as mf  # noqa: E402  (ei and its paths)
import fcal  # noqa: E402  (read-only)

ei = mf.ei
EV = REPO / "experiments/runs/evidence"
OUT = EV / "massive_eval/famos_calib"
FC = OUT / "fcal"                                            # fcal.EVID: full outputs of fcal and fcal_checks
REF = EV / "famos_calib"
PAPER = mf.PAPER
COPY = ("selection.json", "folds.json", "prep_calib.json") + tuple(f"spec_f{k}.json" for k in range(fcal.N_FOLD)) + \
    (f"controls/embed_{PAPER}.json",)


def setup() -> None:
    mf.setup()
    fcal.EVID = FC
    (FC / "controls").mkdir(parents=True, exist_ok=True)
    for f in COPY:
        if not (FC / f).exists():
            shutil.copy2(REF / f, FC / f)


def lda_choice(m: str) -> tuple[float, int]:
    p = json.loads((FC / "summary.json").read_text())["choices_nostro"][m]["lda"]["params"]
    return float(p["lam"]), int(p["k"])


def checks() -> None:
    import fcal_checks as fc
    ck = dict(ei.CKPT)
    cols = ei.load_columns("eval")        # columns of ei.COLUMNS: all models of ei.CKPT are needed, not only m
    _load, ei.load_columns = ei.load_columns, lambda s: cols
    for m in ck:
        ei.CKPT = {m: ck[m]}
        fc.LAM, fc.K = lda_choice(m)
        fc.main()
        for f in ("controlli_audit.json", "controlli_audit_lso.csv"):
            (FC / f).rename(FC / f.replace("audit", f"audit_{m}").replace(f"audit_{m}_lso", f"audit_lso_{m}"))
    ei.CKPT, ei.load_columns = ck, _load


# ------------------------------------------------------------------------------------------ summary

def training_overlap() -> dict:
    """Calibration subjects among the FaMoS persons in the main model's training (FaMoS TRAIN minus the excluded ones)."""
    import ast
    log = REPO / "experiments/runs/massive_release/main_a100/node0/producers.log"
    lines = log.read_text().splitlines()
    k = next(i for i, x in enumerate(lines) if x.startswith("[producer] sources"))
    s = lines[k]
    exc = ast.literal_eval(s[s.index("'excluded': [", s.index("'name': 'famos'")) + len("'excluded': "):].split("]")[0] + "]")
    split = json.loads((REPO / "experiments/famos/split.json").read_text())
    trained = sorted(set(split["train"]) - set(exc))
    cal = json.loads((FC / "selection.json").read_text())["subjects"]
    return {"persone_famos_training_main": len(trained), "excluded_dal_training": exc,
            "soggetti_calibration": len(cal), "calibration_viste_in_training": len(set(cal) & set(trained)),
            "calibration_non_viste": sorted(set(cal) - set(trained)),
            "fonte": f"{log.relative_to(REPO)}:{k + 1}"}


def results() -> None:
    import numpy as np
    setup()

    def read(p):
        with open(p, newline="") as fh:
            return list(csv.DictReader(fh))

    pm, pdl = FC / "metrics.csv", FC / "deltas.csv"
    M, D = read(pm), read(pdl)
    summ = json.loads((FC / "summary.json").read_text())
    ctrl = {"contaminazione_main": training_overlap(), "controlli_eval": summ["controlli"],
            "controlli_ok": summ["controlli_ok"]}
    # check: paper s1234 and competitors identical to famos_calib/metrics.csv
    ref = {(r["colonna"], r["insieme"], r["metrica"]): r for r in read(REF / "metrics.csv")}
    diff = [np.nanmax([abs(float(r[k]) - float(ref[r["colonna"], r["insieme"], r["metrica"]][k]))
                       for k in ("valore", "ic_lo", "ic_hi")]) for r in M if (r["colonna"], r["insieme"], r["metrica"]) in ref]
    ctrl["paper_s1234_e_competitors_vs_famos_calib"] = {"righe": len(diff), "max_abs_diff": float(np.nanmax(diff))}
    cc = {}
    for m in ei.CKPT:
        p = FC / f"controlli_audit_{m}.json"
        x = json.loads(p.read_text())[m]
        cc[m] = {"lam_k": lda_choice(m), "sequences_disjoint": x["sequences_disjoint"],
                 "bootstrap_calibration": x["bootstrap_calibration"], "labels_permutate": x["labels_permutate"],
                 "near_piu_prossimo": x["near_piu_prossimo"], "fonte": str(p.relative_to(REPO))}
    r0 = json.loads((REF / "controlli_audit.json").read_text())[PAPER]["sequences_disjoint"]
    ctrl["paper_s1234_sequences_disjoint_vs_famos_calib"] = float(max(
        abs(cc[PAPER]["sequences_disjoint"][k]["mediana"] - r0[k]["mediana"]) for k in r0 if isinstance(r0[k], dict)))
    rows = []
    cont = {"massive_main": "IN-DOMAIN (calibration partly seen in training)", "massive_open": "near",
            PAPER: "riferimento"}
    for m in ei.CKPT:
        for f in ("lda", "form"):
            col = f"{m}|{f}"
            for i, r in enumerate(M):
                if r["colonna"] == col and r["insieme"] in ("all", "expr:H") and r["metrica"] in ("AUC", "rank1"):
                    rows.append({"modello": m, "variant": f, "tipo": "valore", "riferimento": "-", "insieme": r["insieme"],
                                 "metrica": r["metrica"], "valore": float(r["valore"]), "ic_lo": float(r["ic_lo"]),
                                 "ic_hi": float(r["ic_hi"]), "contaminazione": cont[m], "fonte": f"{pm.relative_to(REPO)}:{i + 2}"})
        for i, r in enumerate(D):
            if r["nostro"] == f"{m}|lda" and r["insieme"] in ("all", "expr:H") and r["metrica"] in ("AUC", "rank1") \
                    and r["riferimento"] in (f"{m}|form", "icp|mm", "now_metrical|mm"):
                rows.append({"modello": m, "variant": "lda", "tipo": "delta", "riferimento": r["riferimento"],
                             "insieme": r["insieme"], "metrica": r["metrica"], "valore": float(r["delta"]),
                             "ic_lo": float(r["ic_lo"]), "ic_hi": float(r["ic_hi"]), "contaminazione": cont[m],
                             "fonte": f"{pdl.relative_to(REPO)}:{i + 2}"})
        s = cc[m]["sequences_disjoint"]
        for k, met in (("LDA_disjoint_AUC", "AUC"), ("LDA_disjoint_rank1", "rank1"), ("LDA_common_AUC", "AUC_common"),
                       ("bonus_sequences_common_AUC", "bonus_common_AUC"), ("disjoint_meno_NoW_AUC", "disjoint-NoW_AUC"),
                       ("disjoint_meno_ICP_AUC", "disjoint-ICP_AUC"), ("NoW_AUC", "NoW_AUC"), ("ICP_AUC", "ICP_AUC")):
            rows.append({"modello": m, "variant": "lda", "tipo": "sequences_disjoint_mediana", "riferimento": "-",
                         "insieme": "75 scans of the B sequences, 252 splits", "metrica": met,
                         "valore": s[k]["mediana"], "ic_lo": s[k]["min"], "ic_hi": s[k]["max"], "contaminazione": cont[m],
                         "fonte": f"{cc[m]['fonte']} ({m}.sequences_disjoint.{k}; ic_lo/ic_hi = min/max)"})
    with open(OUT / "metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "controls.json").write_text(json.dumps({**ctrl, "controlli_audit": cc}, indent=1) + "\n")
    write_md(rows, ctrl, cc, summ)


def write_md(rows: list, ctrl: dict, cc: dict, summ: dict) -> None:
    def get(m, f, t, ins, met, ref="-"):
        x = [r for r in rows if r["modello"] == m and r["variant"] == f and r["tipo"] == t and r["insieme"] == ins
             and r["metrica"] == met and r["riferimento"] == ref]
        return x[0] if len(x) == 1 else None

    def cell(r, sign=False):
        if r is None:
            return "-"
        f = "{:+.3f}" if sign else "{:.3f}"
        return f"{f.format(r['valore'])} [{f.format(r['ic_lo'])}, {f.format(r['ic_hi'])}]"

    ov = ctrl["contaminazione_main"]
    L = ["# Massive models: supervised calibration of the expressions on FaMoS TRAIN (LDA), POST HOC and DESCRIPTIVE", "",
         "Generated by `experiments/massive_eval/me_famos_calib.py results` (source = file:line of every number in `metrics.csv`; "
         "full outputs of `fcal.evaluate` and `fcal_checks`, unchanged, in `fcal/`: `metrics.csv`, `deltas.csv`, `cv.csv`, "
         "`summary.json`, `results.md`, `controlli_audit_<modello>.json`). Procedure of `famos_calib/RULES.md`: 73 FaMoS TRAIN identities (730 recordings, "
         "u part only), choice by 5-fold cross-validation, fit on the 73, test on the 150 raw scans of the "
         "15 of FaMoS TEST; 95% CI with 1000 subject-level replicates (seed 1234); positive delta = LDA better.", "",
         f"**Contamination**: the main model (massive_main) saw in training the FaMoS recordings of "
         f"{ov['persone_famos_training_main']} TRAIN persons (excluded {', '.join(ov['excluded_dal_training'])}): "
         f"**{ov['calibration_viste_in_training']} of the {ov['soggetti_calibration']} calibration subjects are among "
         f"them** (not seen: {', '.join(ov['calibration_non_viste'])}; `{ov['fonte']}`). The TEST persons are not "
         "in the training of either. The open model (massive_open) did not see FaMoS (it did see FLAME 2023 Open).", "",
         "| model | LDA (lam, k) chosen | AUC | rank-1 | AUC H | dAUC vs d_F uncalibrated | dAUC vs ICP mm | dAUC vs NoW "
         "metrical | disjoint sequences: median AUC [min, max] | median rank-1 | above NoW (share of splits) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in ei.CKPT:
        s = cc[m]["sequences_disjoint"]
        L.append(f"| {m} | {cc[m]['lam_k'][0]:g}, {cc[m]['lam_k'][1]} | {cell(get(m, 'lda', 'valore', 'all', 'AUC'))} | "
                 f"{cell(get(m, 'lda', 'valore', 'all', 'rank1'))} | {cell(get(m, 'lda', 'valore', 'expr:H', 'AUC'))} | "
                 f"{cell(get(m, 'lda', 'delta', 'all', 'AUC', f'{m}|form'), True)} | "
                 f"{cell(get(m, 'lda', 'delta', 'all', 'AUC', 'icp|mm'), True)} | "
                 f"{cell(get(m, 'lda', 'delta', 'all', 'AUC', 'now_metrical|mm'), True)} | "
                 f"{s['LDA_disjoint_AUC']['mediana']:.3f} [{s['LDA_disjoint_AUC']['min']:.3f}, "
                 f"{s['LDA_disjoint_AUC']['max']:.3f}] | {s['LDA_disjoint_rank1']['mediana']:.3f} | "
                 f"{s['disjoint_meno_NoW_AUC']['quota_sopra_0']:.2f} |")
    L += ["", "Without calibration (d_F uncalibrated): " + "; ".join(
        f"{m} AUC {cell(get(m, 'form', 'valore', 'all', 'AUC'))}, rank-1 {cell(get(m, 'form', 'valore', 'all', 'rank1'))}"
        for m in ei.CKPT) + ". Disjoint sequences (`fcal_checks`, without bootstrap of the test subjects): on the same 75 "
        "scans NoW metrical median AUC " + ", ".join(f"{cc[m]['sequences_disjoint']['NoW_AUC']['mediana']:.3f}"
                                                         for m in list(ei.CKPT)[:1])
        + ", ICP mm " + ", ".join(f"{cc[m]['sequences_disjoint']['ICP_AUC']['mediana']:.3f}" for m in list(ei.CKPT)[:1])
        + "; premium of the shared sequences (median): " + ", ".join(
            f"{m} {cc[m]['sequences_disjoint']['bonus_sequences_common_AUC']['mediana']:+.3f}" for m in ei.CKPT) + ".", "",
          "## Checks", "",
          f"- paper s1234 and competitors against `famos_calib/metrics.csv`: "
          f"{ctrl['paper_s1234_e_competitors_vs_famos_calib']['righe']} rows, maximum gap "
          f"{ctrl['paper_s1234_e_competitors_vs_famos_calib']['max_abs_diff']:.1e}; disjoint sequences of the paper s1234 "
          f"against `famos_calib/controlli_audit.json`: maximum gap of the medians "
          f"{ctrl['paper_s1234_sequences_disjoint_vs_famos_calib']:.1e}.",
          "- `fcal.evaluate`: " + "; ".join(f"{k} {v['max_abs'] if isinstance(v, dict) else v:.1e}"
                                            for k, v in ctrl["controlli_eval"].items()) + ".",
          f"- embedding (test redone against the latents of `me_famos_id`, tolerance 5e-3): {json.dumps(ctrl['controlli_ok'])}.",
          "- Permuted labels and bootstrap of the calibration subjects: `controls.json`.", ""]
    (OUT / "results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("embed", "eval", "checks", "results"))
    p.add_argument("--model", default="", choices=("",) + tuple(mf.MASSIVE))
    p.add_argument("--checkpoint", default="")
    a = p.parse_args()
    if a.step == "results":
        results()
        return
    setup()
    if a.step == "embed":
        fcal.embed(argparse.Namespace(model=a.model, checkpoint=a.checkpoint))
    elif a.step == "eval":
        fcal.evaluate()
    else:
        checks()


if __name__ == "__main__":
    main()

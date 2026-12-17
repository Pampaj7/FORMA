#!/usr/bin/env python3
"""Massive models: NoW ranking (ranking of the reconstruction methods with NoW and with our d_P) with
``experiments/recon/now_factorized.py`` and ``now_ranking.py`` (imported, unchanged). Rules: ``now_ranking/RULES.md``.

    FORMA_NOW_OUT=<evidenza>/now_ranking/tables FORMA_V3_FACTORIZED_OUT=full FORMA_V3_SCALE_TABLES=<...> \
        experiments/run.sh v3_work/trainer/eval_v3.py -- experiments/massive_eval/me_now.py embed --model massive_main --checkpoint <pth>
    experiments/run.sh experiments/massive_eval/me_now.py rank
    experiments/run.sh experiments/massive_eval/me_now.py results
    (me.sbatch, steps now_embed, now_rank)

``embed`` = ``now_factorized.main`` (same chain: NoW patches at the template size via the 7 landmarks, unit-area
k_eig 128 operators already on disk, scale tables of the now step and of ``now_ranking_embed.sbatch``) with the final
EMA checkpoint of the model and, in place of the ``factorized_calibration.csv`` row (which does not exist for the massive models), c and
dp_per_unit from ``massive_eval/calib/<model>.json`` (c fixed beforehand; dp_per_unit checked against
``fact_paired.distances``). Normals of the NoW patches (scans and reconstructions) in the model frame: positive orientation
as in training, no flipping (checked by hand on 40 meshes per set before writing the code). Outputs:
``massive_eval/now_ranking/tables/gt_fact_<model>_<method>.csv``, embeddings in ``~/data/now_ranking_work/embeddings``.
``rank`` = ``now_ranking.main`` with ``SEED_OF`` = the two models in place of the two seeds (same 5 methods, same
complete images, same 1000 subject-level replicates, seed 1234; outcome per model with the rule of sec. 4: INFORMATIVE
POSITIVE if the CI of tau(d_P) is above 0 and the CI of tau(d_P) - tau(raw Chamfer) is not entirely below 0); method
tables read read-only from ``now_ranking/tables`` and ``experiments/runs/now_eval``; outputs in ``massive_eval/now_ranking``.
``results``: ``metrics.csv`` (source = file:line), ``results.md``, ``controls.json`` (rows without the models identical to
``now_ranking/concordance.csv``).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[1]
for _p in (REPO / "experiments/recon", REPO / "v3_work/trainer/tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

EV = REPO / "experiments/runs/evidence"
OUT = EV / "massive_eval/now_ranking"
SRC = EV / "now_ranking"
MASSIVE = {"massive_main": ("main", "full"), "massive_open": ("open", "open")}   # me_calib key, label
METHODS = "3ddfa_v2,synergynet,prnet,3ddfa_v3,hrn,3ddfa_v3_metric,hrn_metric"


class Tables:
    """``now_ranking.TABLES``: each file from the first folder containing it (the massive models here, the rest read-only)."""

    def __init__(self, *dirs: Path) -> None:
        self.dirs = dirs

    def __truediv__(self, name: str) -> Path:
        return next((d / name for d in self.dirs if (d / name).is_file()), self.dirs[0] / name)


def embed(model: str, checkpoint: str) -> None:
    import numpy as np
    import fact_paired as fp
    import now_common as common
    import now_factorized as nf
    if common.OUT_ROOT.resolve() != (OUT / "tables").resolve():
        raise SystemExit(f"FORMA_NOW_OUT = {common.OUT_ROOT}: must be {OUT / 'tables'}")
    cb = json.loads((EV / "massive_eval/calib" / f"{MASSIVE[model][0]}.json").read_text())
    ck = Path(checkpoint).expanduser().resolve()
    if ck != (REPO / cb["checkpoint"]).resolve():
        raise SystemExit(f"{model}: checkpoint {ck} differs from the calibrated one {cb['checkpoint']}")
    Z = np.zeros((2, 257))
    Z[1, 1] = 1.0
    dpu = float(fp.distances(Z, np.asarray([0]), np.asarray([1]), ck)["shape"][0])
    if abs(dpu - cb["dp_per_unit"]) > 1e-9 * abs(dpu):
        raise SystemExit(f"{model}: dp_per_unit {dpu} against {cb['dp_per_unit']} of the calibration")
    nf.calibration = lambda key, path: (float(cb["c_median"]), float(cb["dp_per_unit"]))
    common.OUT_ROOT.mkdir(parents=True, exist_ok=True)
    sys.argv = ["now_factorized.py", "--checkpoint", str(ck), "--key", model, "--methods", METHODS,
                "--cache-root", str(Path.home() / "data" / "now_ranking_work")]
    nf.main()
    (OUT / f"embed_{model}.json").write_text(json.dumps({
        "checkpoint": cb["checkpoint"], "sha256_checkpoint": cb["sha256_checkpoint"], "c": cb["c_median"],
        "dp_per_unit": cb["dp_per_unit"], "dp_per_unit_fact_paired": dpu, "methods": METHODS.split(","),
        "calibration": f"experiments/runs/evidence/massive_eval/calib/{MASSIVE[model][0]}.json"}, indent=1) + "\n")


def rank() -> None:
    import now_ranking as nr
    nr.OUT = OUT
    nr.TABLES = Tables(OUT / "tables", SRC / "tables")
    nr.SEED_OF = {m: s for m, (_, s) in MASSIVE.items()}
    nr.KEYS = tuple(nr.SEED_OF)
    nr.LABEL.update({**{f"dP_{s}": f"d_P {s}" for _, s in MASSIVE.values()},
                     **{f"dF_{s}": f"d_F {s} (template size)" for _, s in MASSIVE.values()}})
    sys.argv = [sys.argv[0]]
    nr.main()


# ------------------------------------------------------------------------------------------ summary

def results() -> None:
    def read(p):
        with open(p, newline="") as fh:
            return list(csv.DictReader(fh))

    pc, pdl = OUT / "concordance.csv", OUT / "deltas.csv"
    C, D, C0, D0 = read(pc), read(pdl), read(SRC / "concordance.csv"), read(SRC / "deltas.csv")
    V = json.loads((OUT / "verdict.json").read_text())
    ours = tuple(f"_{s}" for _, s in MASSIVE.values())          # dP, dF and (metric patches) dPm, dFm of the models
    key = ("set", "methods", "n_images", "ref", "criterion")
    ref = {tuple(r[k] for k in key): r for r in C0}
    same = [r for r in C if not r["criterion"].endswith(ours)]
    diff = [max(abs(float(r[k]) - float(ref[tuple(r[x] for x in key)][k])) for k in ("tau_image", "ci_low", "ci_high"))
            for r in same if tuple(r[x] for x in key) in ref]
    ctrl = {"righe_senza_models": len(same), "found_in_now_ranking": len(diff),
            "max_abs_diff": max(diff) if diff else None, "n_immagini": V["n_images_complete"],
            "missing_per_metodo": V["missing_per_method"], "methods": V["methods"],
            "embed": {m: json.loads((OUT / f"embed_{m}.json").read_text()) for m in MASSIVE}}
    rows = []

    def add(model, what, r, i, path, val, lo, hi, extra=None):
        rows.append({"modello": model, "analisi": "now_ranking", "grandezza": what, "insieme": r.get("set", "tutti"),
                     "rif": r.get("ref", r.get("minus", "")), "valore": float(r[val]), "ic_lo": float(r[lo]),
                     "ic_hi": float(r[hi]), "n_immagini": int(r["n_images"]) if "n_images" in r else V["n_images_complete"],
                     **(extra or {}), "fonte": f"{path.relative_to(REPO)}:{i + 2}"})

    for m, (_, s) in MASSIVE.items():
        for i, r in enumerate(C):
            if r["criterion"] in (f"dP_{s}", f"dF_{s}") and r["ref"] in ("now", "metrical") and r["set"] in ("tutti", "three_oct7"):
                add(m, f"tau per immagine, {r['criterion'][:2]}", r, i, pc, "tau_image", "ci_low", "ci_high")
        for i, r in enumerate(D):
            if r["criterion"] == f"dP_{s}":
                add(m, f"delta tau d_P - {r['minus']}", r, i, pdl, "delta", "ci_low", "ci_high",
                    {"p_le0": float(r["p_le0"])})
                rows[-1]["insieme"] = r.get("set") or "tutti"
        rows.append({"modello": m, "analisi": "now_ranking", "grandezza": "esito (RULES Sec. 4)", "insieme": "tutti",
                     "rif": "now", "valore": V["per_seed"][s]["verdict"], "ic_lo": "", "ic_hi": "",
                     "n_immagini": V["n_images_complete"], "fonte": f"{(OUT / 'verdict.json').relative_to(REPO)} "
                                                                     f"(per_seed.{s}.verdict)"})
    for i, r in enumerate(C0):                                  # reference: the paper's model
        if r["criterion"] == "dP_s1234" and r["ref"] == "now" and r["set"] == "tutti":
            add("riferimento: paper s1234", "tau per immagine, dP", r, i, SRC / "concordance.csv", "tau_image",
                "ci_low", "ci_high")
    for i, r in enumerate(C):
        if r["criterion"] in ("chamfer_raw", "icp_chamfer_mm", "metrical") and r["ref"] == "now" and r["set"] == "tutti":
            add(f"riferimento: {r['criterion']}", "tau per immagine", r, i, pc, "tau_image", "ci_low", "ci_high")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / "metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    (OUT / "controls.json").write_text(json.dumps(ctrl, indent=1) + "\n")
    write_md(rows, ctrl, V)


def write_md(rows: list, ctrl: dict, V: dict) -> None:
    def cell(r, sign=True):
        f = "{:+.3f}" if sign else "{:.3f}"
        return f"{f.format(r['valore'])} [{f.format(r['ic_lo'])}, {f.format(r['ic_hi'])}]"

    def get(m, g, ins="tutti", rif="now"):
        x = [r for r in rows if r["modello"] == m and r["grandezza"] == g and r["insieme"] == ins and r["rif"] == rif]
        return x[0] if len(x) == 1 else None

    L = ["# Massive models: NoW ranking", "",
         "Generated by `experiments/massive_eval/me_now.py results` (source = file:line in `metrics.csv`; full outputs of "
         "`now_ranking.main`, unchanged, next to it: `numbers.md`, `concordance.csv`, `deltas.csv`, `ranking.csv`, "
         "`by_challenge.csv`, `within_method.csv`, `verdict.json`). Rules of `now_ranking/RULES.md`: Kendall's tau "
         f"per image between the order of the {len(ctrl['methods'])} methods ({', '.join(ctrl['methods'])}) by d_P and "
         f"by the original NoW error, {ctrl['n_immagini']} images with all methods; patches at the template "
         "size (7 landmarks); 95% subject-level bootstrap CI (20 subjects, 1000 replicates, seed 1234). Outcome: "
         "INFORMATIVE POSITIVE if the CI of tau(d_P) is above 0 and the CI of the delta against raw Chamfer is not entirely "
         "below 0. Both models zero-shot on NoW (no NoW source in training).", "",
         "| row | tau per image vs original NoW | delta vs raw Chamfer | delta vs ICP + Chamfer mm | outcome |",
         "|---|---|---|---|---|"]
    for m in ("riferimento: paper s1234", "riferimento: chamfer_raw", "riferimento: icp_chamfer_mm",
              "riferimento: metrical"):
        r = get(m, "tau per immagine, dP") or get(m, "tau per immagine")
        L.append(f"| {m} | {cell(r) if r else '-'} | - | - | - |")
    for m in MASSIVE:
        esito = next(r["valore"] for r in rows if r["modello"] == m and r["grandezza"].startswith("esito"))
        L.append(f"| {m}, d_P | {cell(get(m, 'tau per immagine, dP'))} | "
                 f"{cell(get(m, 'delta tau d_P - chamfer_raw', rif='chamfer_raw'))} | "
                 f"{cell(get(m, 'delta tau d_P - icp_chamfer_mm', rif='icp_chamfer_mm'))} | **{esito}** |")
        L.append(f"| {m}, d_F (descriptive) | {cell(get(m, 'tau per immagine, dF'))} | - | - | - |")
    L += ["", f"Outcome common to the two models (field `final` of `verdict.json`): {V['final']}.", "",
          "## Checks", "",
          f"- Rows of `concordance.csv` without the models (comparators and NoW metrical, all methods and three of 7 October): {ctrl['righe_senza_models']}, "
          f"found in `now_ranking/concordance.csv` {ctrl['found_in_now_ranking']}, maximum gap "
          f"{ctrl['max_abs_diff']:.1e}.",
          f"- Missing images per method: {json.dumps(ctrl['missing_per_metodo'])}.",
          "- dp_per_unit of the calibration against `fact_paired.distances`: " + "; ".join(
              f"{m} {e['dp_per_unit']:.6f} / {e['dp_per_unit_fact_paired']:.6f}" for m, e in ctrl["embed"].items()) + ".",
          ""]
    (OUT / "results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("embed", "rank", "results"))
    p.add_argument("--model", default="", choices=("",) + tuple(MASSIVE))
    p.add_argument("--checkpoint", default="")
    a = p.parse_args()
    embed(a.model, a.checkpoint) if a.step == "embed" else rank() if a.step == "rank" else results()


if __name__ == "__main__":
    main()

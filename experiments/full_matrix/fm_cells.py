#!/usr/bin/env python3
"""The 4 missing development cells of the full matrix, from the SAME ``fm_eval.py`` rerun on neutral FaceVerse and
FaMoS with the columns that were missing (reading of the CSVs, no computation).

    FM_STEP=eval FM_ARGS="--views faceverse_neutral,famos --out experiments/runs/evidence/celle_missing/fm" \
        sbatch --cpus-per-task=64 --mem=192G --time=02:00:00 experiments/full_matrix/fm.sbatch
    python3 experiments/full_matrix/fm_cells.py                     (results.md and metrics.csv in celle_missing/)

New columns: embedding of C3M e123 on neutral FaceVerse (``eval_body.sh`` step ``fvn``, epoch 123), cs template
of the neutral view (``blmm_template.py --views faceverse_neutral --modes cs``) and of FaMoS (``fm_compute.py famos-template
--mode cs``). Cells: row "10x identities" = C3M e123 (``figures/tables/supp_*.tex``), cal. d_F with FR and d_P with SR;
"NICP to a template, size-normalized" = ``cs_nicp_template`` with SR; neutral FaceVerse and FaMoS; set ``nocrop``,
step ``common``. Check: every row of ``spearman.csv`` and ``deltas.csv`` of the rereading that also exists in the
full matrix (same keys) must have the same n_righe and the same point and CI: the mask, the replicates and the seeds
have not changed, hence the new cells are comparable with the others of the same column.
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
FULL = EV / "full_matrix"
OUT = EV / "celle_missing"
NEW = OUT / "fm"
CELLS = [("faceverse_neutral", "fr", "factorizedc3m_e123|form_cal", "10x identities, d_F cal."),
         ("faceverse_neutral", "sr", "factorizedc3m_e123|shape", "10x identities, d_P"),
         ("faceverse_neutral", "sr", "cs_nicp_template", "NICP to a template, size-normalized"),
         ("famos", "sr", "cs_nicp_template", "NICP to a template, size-normalized")]
KEY = ["dominio", "gt", "insieme_righe", "perturbazione", "passo", "colonna"]
DKEY = ["dominio", "gt", "insieme_righe", "perturbazione", "passo", "tipo", "confronto", "colonna_a", "colonna_b"]


def rel(p: Path) -> str:
    return str(p.relative_to(REPO))


def control(new: pd.DataFrame, old: pd.DataFrame, key: list, vals: tuple) -> dict:
    """Rows with the same keys: maximum deviation of the values and rows with different n_righe."""
    old = old[old["dominio"].isin(set(new["dominio"]))]
    m = new.merge(old, on=key, suffixes=("", "_full"))
    gone = old.merge(new[key], on=key, how="left", indicator=True)
    gone = gone[gone["_merge"] == "left_only"]
    out = {"rows_new": int(len(new)), "rows_full_same_domains": int(len(old)), "rows_matched": int(len(m)),
           "rows_full_not_in_new": int(len(old) - len(m)),
           "full_not_in_new": sorted({" ".join(str(r[k]) for k in ("dominio", "gt", "colonna", "colonna_a", "colonna_b")
                                     if k in r) for _, r in gone.iterrows()}),
           "n_righe_different": int((m["n_righe"] != m["n_righe_full"]).sum())}
    for v in vals:
        out[f"max_abs_diff_{v}"] = float(np.nanmax(np.abs(m[v].to_numpy(float) - m[f"{v}_full"].to_numpy(float))))
    return out


def main() -> None:
    S = pd.read_csv(NEW / "spearman.csv", dtype={"perturbazione": str})
    D = pd.read_csv(NEW / "deltas.csv", dtype={"perturbazione": str})
    S0 = pd.read_csv(FULL / "spearman.csv", dtype={"perturbazione": str})
    D0 = pd.read_csv(FULL / "deltas.csv", dtype={"perturbazione": str})
    best = "best_vs_best"                # chosen on the point: with a new column it can change by construction
    ctrl = {"spearman": control(S, S0, KEY, ("rho", "ic_lo", "ic_hi")),
            "deltas": control(D[D["tipo"] != best], D0[D0["tipo"] != best], DKEY, ("delta", "ic_lo", "ic_hi"))}
    rows = []
    for dom, gt, col, lab in CELLS:
        hit = S[(S["dominio"] == dom) & (S["gt"] == gt) & (S["colonna"] == col) & (S["insieme_righe"] == "nocrop") &
                (S["passo"] == "common")]
        if len(hit) != 1:
            raise SystemExit(f"{dom} {gt} {col}: {len(hit)} nocrop / common rows")
        r = hit.iloc[0]
        old = S0[(S0["dominio"] == dom) & (S0["gt"] == gt) & (S0["colonna"] == col)]
        rows.append({"riga_paper": lab, "dominio": dom, "gt": gt, "colonna": col, "metodo": r["metodo"],
                     "rho": r["rho"], "ic_lo": r["ic_lo"], "ic_hi": r["ic_hi"], "n_righe": int(r["n_righe"]),
                     "n_soggetti": int(r["n_soggetti"]), "seme": int(r["seme"]), "post_hoc": bool(r["post_hoc"]),
                     "already_in_matrix": bool(len(old)),
                     "fonte": f"{rel(NEW / 'spearman.csv')}:{int(hit.index[0]) + 2}"})
    with open(OUT / "metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "controls.json").write_text(json.dumps(ctrl, indent=1) + "\n")
    f3 = lambda r: f"{r['rho']:.3f} [{r['ic_lo']:.3f}, {r['ic_hi']:.3f}]"      # noqa: E731
    L = ["# Missing development cells (full matrix, dev only, no Ava-256)", "",
         "Generated by `experiments/full_matrix/fm_cells.py` from the CSVs of `fm/` (= `fm_eval.py` rerun on neutral FaceVerse and "
         "FaMoS with the columns that were missing; complete outputs in `fm/`). Set `nocrop`, step `common`, 95% "
         "percentile CI, 1000 replicates over subjects with the seed of the matrix (neutral FaceVerse 271049; FaMoS "
         "`famos_eval.bootstrap_counts(15, n, 1234)`).", "",
         "| paper row | column | domain | GT | Spearman [95% CI] | rows | subjects | source |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['riga_paper']}{' (post hoc)' if r['post_hoc'] else ''} | `{r['colonna']}` | {r['dominio']} | "
                 f"{r['gt'].upper()} | {f3(r)} | {r['n_righe']} | {r['n_soggetti']} | `{r['fonte']}` |")
    c = ctrl["spearman"]
    L += ["", "## Computation of the new columns", "",
          "- C3M e123 on neutral FaceVerse: `v3_work/trainer/ablations/c3f/eval_body.sh`, step `fvn`, checkpoint "
          "`epoch123_ema.pth` of `trainer_v3/factorized/c3m/runs` (like e205), cal. d_F with the c of "
          "`factorized_calibration.csv` (`factorizedc3m_e123`, the same as the other columns of C3M e123).",
          "- NICP on cs template, neutral FaceVerse: `experiments/baselines_mm/blmm_template.py --views faceverse_neutral "
          "--modes cs` (definition of `blmm.build_template` / `blmm.enroll`, like the other views).",
          "- NICP on cs template, FaMoS: `experiments/full_matrix/fm_compute.py famos-template --mode cs` (the same template "
          "of the 80 FaMoS TRAIN persons of the mm mode, in the cs coordinates of `blmm.work_coords`); post hoc like the "
          "mm template of FaMoS (built here).", "",
          "## Check: the other cells do not change", "",
          f"Rows of `spearman.csv` with the same keys in the full matrix: {c['rows_matched']} of "
          f"{c['rows_full_same_domains']} of the two views; different n_righe {c['n_righe_different']}; maximum deviation "
          f"point {c['max_abs_diff_rho']:.2e}, CI {max(c['max_abs_diff_ic_lo'], c['max_abs_diff_ic_hi']):.2e}. "
          f"`deltas.csv` (without `best_vs_best`, chosen on the point): {ctrl['deltas']['rows_matched']} rows "
          "compared, maximum deviation "
          f"{max(ctrl['deltas'][k] for k in ('max_abs_diff_delta', 'max_abs_diff_ic_lo', 'max_abs_diff_ic_hi')):.2e}. "
          "Details in `controls.json`.", "",
          f"Rows of the full matrix missing from the rereading: {', '.join(c['full_not_in_new']) or 'none'}. "
          "Cause (not related to the new columns): since commit <commit> (15 October, after the full matrix) "
          "`blmm.METRICS` has the step `nicp_corr`, which contains `nicp_p2tri`; `fact_paired.famos_frame` loops over the steps and "
          "for `nicp_corr` (no shard on FaMoS) overwrites `cs_nicp_p2tri` with an all-NaN matrix, which "
          "`fm_eval` declares not applicable. The mask of FaMoS stays at 105 rows (the column drops out whole, not the "
          "rows), hence the other cells, including the 4 new ones, do not change.", ""]
    (OUT / "results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

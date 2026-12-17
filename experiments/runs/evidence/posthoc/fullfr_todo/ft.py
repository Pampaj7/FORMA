#!/usr/bin/env python3
"""Missing cells of supp:tab:full_fr and supp:tab:full_sr (POST HOC / descriptive): ICP composition, FORMA-DGCNN
(mean of three seeds), FORMA-DGCNN-Open. No GT read, no distance recomputed: only outputs already written.

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/fullfr_todo/ft.py          (ft.sbatch; CPU, a few seconds)

Cells READ (file:line in results.json):
  * composition "estimated size + k ICP cs" (``comp_icp_cs_est``, ``experiments/fit_audit/fa.py`` point 7, job <job>):
    development ``fit_audit/composition/dev_spearman.csv`` (rows, nocrop mask and replicates of ``fm_eval``), Ava-256
    ``ava_spearman.csv`` (confirmatory reading of the frozen run);
  * FORMA-DGCNN-Open s1234: ``dgcnn_open/mm/s1234/spearman_dev.csv`` (``ma.load``) and ``dgcnn_open/ava/s1234``;
  * FORMA-DGCNN, mean of the 3 seeds, Ava-256: ``posthoc/dgcnn/ava/spearman.csv`` (``dgcnn_media3``, ``dg_ava.py``).
Cells COMPUTED here: FORMA-DGCNN, mean of the 3 seeds, development domains and FaMoS. Point = mean of the three Spearman; CI =
percentile (``fm_eval.ci``) of the mean replicate by replicate, on the SAME per-subject replicates of the three seeds (the
replicates ``replicas_<domain>.npz`` of ``bb_compact.py matrix``: fm_eval with the registered models, set nocrop, step
common; FaMoS from ``posthoc/dgcnn/dev_famos/matrix``), as ``dg_ava.py`` on Ava-256.
Checks (assert): replicates per seed = ``spearman.csv`` of the same matrix; Compact s1/s2 in the same replicates =
``full_matrix/spearman.csv`` (same rows and replicates as the other rows of the table); columns in common between every source
read and ``full_matrix`` / ``ava256_conf/desc``; rows and seed of every source = those of the domain; the points already written
in the draft match to 3 decimals. Outputs: ``cells.tex``, ``results.json``.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
EV = REPO / "experiments/runs/evidence"
sys.path.insert(0, str(REPO / "experiments/full_matrix"))

import fm_eval as fm  # noqa: E402  (sola lettura: ci)

DOM = ("hifi3d", "facescape", "faceverse", "faceverse_neutral", "famos", "ava256")   # columns of the tables
FM = EV / "full_matrix/spearman.csv"
AVA = EV / "ava256_conf/desc/spearman.csv"
COMP = EV / "posthoc/fit_audit/composition"
OPEN = EV / "dgcnn_open"
DG_AVA = EV / "posthoc/dgcnn/ava/spearman.csv"
CONFIRM = EV / "point_variants/confirm/matrix"
FAMOS = EV / "posthoc/dgcnn/dev_famos/matrix"
DG = [f"factorizeddgcnnpurenative_s{s}" for s in (1234, 2345, 3456)]
TOL = 1e-12
# points already written in the draft of the authors (FR: d_F cal.; SR: d_P), None = empty cell
WRITTEN = {
    "comp": {"fr": (0.714, 0.469, 0.319, None, 0.843, 0.712)},
    "dgcnn": {"fr": (0.713, 0.558, 0.322, None, 0.685, 0.634), "sr": (0.627, 0.657, 0.317, None, 0.754, 0.677)},
    "dgcnn_open": {"fr": (0.806, 0.723, 0.370, None, 0.893, 0.735), "sr": (0.634, 0.766, 0.388, None, 0.782, 0.707)}}
ROWS = [  # (table, label, row, gt)
    ("supp:tab:full_fr", "Rigid ICP + Chamfer, size-normalized + composition (Eq.~\\ref{eq:compose})", "comp", "fr"),
    ("supp:tab:full_fr", "FORMA-DGCNN, $d_F$ calibrated, mean of three seeds", "dgcnn", "fr"),
    ("supp:tab:full_fr", "FORMA-DGCNN-Open, $d_F$ calibrated", "dgcnn_open", "fr"),
    ("supp:tab:full_sr", "FORMA-DGCNN, $d_P$, mean of three seeds", "dgcnn", "sr"),
    ("supp:tab:full_sr", "FORMA-DGCNN-Open, $d_P$", "dgcnn_open", "sr")]
READ = {"fr": "form_cal", "sr": "shape"}


def rel(p: Path) -> str:
    return str(p.relative_to(REPO))


def rows_of(path: Path) -> list:
    """[(line of the file, dict)], line 1 = header."""
    with open(path, newline="") as f:
        return [(i + 2, r) for i, r in enumerate(csv.DictReader(f))]


def pick(rows: list, path: Path, **kw) -> dict:
    hit = [(i, r) for i, r in rows if all(r[k] == str(v) for k, v in kw.items())]
    if len(hit) != 1:
        raise SystemExit(f"{rel(path)} {kw}: {len(hit)} rows")
    i, r = hit[0]
    return {"rho": float(r["rho"]), "ic_lo": float(r["ic_lo"]), "ic_hi": float(r["ic_hi"]), "fonte": f"{rel(path)}:{i}",
            "n_righe": int(r["n_righe"]), "seme": int(r["seme"]) if r.get("seme") else None}


def gap(a: dict, b: dict) -> float:
    return max(abs(a[k] - b[k]) for k in ("rho", "ic_lo", "ic_hi"))


class Ref:
    """Cells of the other rows of the table: full_matrix (nocrop, common) and Ava-256 (nocrop, confirmatory)."""

    def __init__(self):
        self.fm, self.ava = rows_of(FM), rows_of(AVA)

    def cell(self, v: str, gt: str, col: str) -> dict | None:
        try:
            if v == "ava256":
                return pick(self.ava, AVA, dominio="ava256", gt=gt, insieme_righe="nocrop", perturbazione="-",
                            passo="confirmatory (+inf)", colonna=col)
            return pick(self.fm, FM, dominio=v, gt=gt, insieme_righe="nocrop", perturbazione="-", passo="common",
                        colonna=col)
        except SystemExit:
            return None

    def frame(self, v: str) -> tuple[int, int | None]:
        """(rows, seed) of the domain in the table (from the row of Compact s1, d_F cal.)."""
        c = self.cell(v, "fr", "factorized_s1234|form_cal")
        return c["n_righe"], c["seme"]


def shared_check(ref: Ref, path: Path, rows: list, key: dict, v: str) -> dict:
    """Columns of the source already in the table: maximum difference of point and CI (same rows and replicates)."""
    out = {}
    for _, r in rows:
        if r.get("dominio", "ava256") != v or any(r.get(k) != x for k, x in key.items()):
            continue
        c = ref.cell(v, r["gt"], r["colonna"])
        if c is not None:
            out[f"{r['gt']}|{r['colonna']}"] = gap({k: float(r[k]) for k in ("rho", "ic_lo", "ic_hi")}, c)
    return out


def mean_of_seeds(v: str, ref: Ref) -> tuple[dict, dict]:
    """{gt: cell} of the mean of the 3 DGCNN seeds on a development domain, checks."""
    root = FAMOS if v == "famos" else CONFIRM
    sp_path = root / "spearman.csv"
    sp = rows_of(sp_path)
    ctrl = {"replicas": rel(root / f"replicas_{v}.npz")}
    out = {}
    with np.load(root / f"replicas_{v}.npz") as z:
        R = {k: np.asarray(z[k], np.float64) for k in z.files if "|" in k}
        n_rows, seed = ref.frame(v)
        if int(z["seed"]) != seed:
            raise SystemExit(f"{v}: seed of the replicates {int(z['seed'])} against {seed} of the table")
    # the replicates of the two seeds of the paper = the cells of the table (same rows and replicates as the other rows)
    for gt in ("fr", "sr"):
        for s in ("s1234", "s2345"):
            col = f"factorized_{s}|{READ[gt]}"
            x = R[f"{gt}|{col}"]
            lo, hi = fm.ci(x)
            ctrl[f"paper|{gt}|{col}"] = d = gap({"rho": x[0], "ic_lo": lo, "ic_hi": hi}, ref.cell(v, gt, col))
            assert d < TOL, (v, gt, col, d)
    for gt in ("fr", "sr"):
        X = []
        for m in DG:
            col = f"{m}|{READ[gt]}"
            x = R[f"{gt}|{col}"]
            c = pick(sp, sp_path, dominio=v, gt=gt, insieme_righe="nocrop", perturbazione="-", passo="common", colonna=col)
            assert c["n_righe"] == n_rows and c["seme"] == seed, (v, col, c)
            lo, hi = fm.ci(x)
            ctrl[f"seed|{gt}|{col}"] = {"rho": float(x[0]), "fonte": c["fonte"],
                                        "max_abs": gap({"rho": x[0], "ic_lo": lo, "ic_hi": hi}, c)}
            assert ctrl[f"seed|{gt}|{col}"]["max_abs"] < TOL, ctrl[f"seed|{gt}|{col}"]
            X.append(x)
        # mean of the three Spearman replicate by replicate on the same replicates; CI = percentile of the mean (fm_eval.ci)
        mx = np.mean(X, axis=0)
        lo, hi = fm.ci(mx)
        out[gt] = {"rho": float(mx[0]), "ic_lo": float(lo), "ic_hi": float(hi), "n_righe": n_rows, "seme": seed,
                   "fonte": f"computed here from {ctrl['replicas']} (mean of the 3 seeds replicate by replicate)",
                   "seeds": [float(x[0]) for x in X]}
    return out, ctrl


def main() -> None:
    ref = Ref()
    cells, ctrl = {}, {}
    cd, ca = rows_of(COMP / "dev_spearman.csv"), rows_of(COMP / "ava_spearman.csv")
    od, oa = rows_of(OPEN / "mm/s1234/spearman_dev.csv"), rows_of(OPEN / "ava/s1234/spearman.csv")
    ga = rows_of(DG_AVA)
    for v in DOM:
        av = v == "ava256"
        n_rows, seed = ref.frame(v)
        kw = {"dominio": "ava256", "insieme_righe": "nocrop", "lettura": "confirmatory (+inf)"}
        # (a) ICP composition
        c = pick(ca, COMP / "ava_spearman.csv", gt="fr", colonna="comp_icp_cs_est", **kw) if av else \
            pick(cd, COMP / "dev_spearman.csv", dominio=v, insieme_righe="nocrop", gt="fr", colonna="comp_icp_cs_est")
        cells[("comp", "fr", v)] = c
        # (c), (e) DGCNN-Open s1234; (b), (d) DGCNN mean of the 3 seeds
        for gt in ("fr", "sr"):
            col = f"dgcnnopen_s1234|{READ[gt]}"
            cells[("dgcnn_open", gt, v)] = pick(oa, OPEN / "ava/s1234/spearman.csv", gt=gt, colonna=col, **kw) if av \
                else pick(od, OPEN / "mm/s1234/spearman_dev.csv", dominio=v, gt=gt, colonna=col)
            if av:
                cells[("dgcnn", gt, v)] = pick(ga, DG_AVA, gt=gt, colonna=f"dgcnn_media3|{READ[gt]}", **kw)
        if not av:
            mean, ctrl[f"{v}|media_seeds"] = mean_of_seeds(v, ref)
            for gt, x in mean.items():
                cells[("dgcnn", gt, v)] = x
        # same rows of the domain (Ava: 398,000 no-crop rows of the confirmatory reading, no seed in the CSVs)
        for (row, gt, d), x in cells.items():
            if d == v:
                assert x["n_righe"] == n_rows and (av or x["seme"] == seed), (row, gt, v, x, n_rows, seed)
        # columns in common with the table: maximum difference
        for name, path, rows, key in (("comp", COMP / ("ava_spearman.csv" if av else "dev_spearman.csv"), ca if av else cd,
                                       {"insieme_righe": "nocrop"} | ({"lettura": kw["lettura"]} if av else {})),
                                      ("dgcnn_ava", DG_AVA, ga, {"insieme_righe": "nocrop", "lettura": kw["lettura"]}),
                                      ("open_ava", OPEN / "ava/s1234/spearman.csv", oa,
                                       {"insieme_righe": "nocrop", "lettura": kw["lettura"]})):
            if (name != "comp") and not av:
                continue
            s = shared_check(ref, path, rows, key, v)
            ctrl[f"{v}|condivise|{name}"] = {"fonte": rel(path), "n": len(s), "max_abs": max(s.values(), default=None)}
            assert s and max(s.values()) < TOL, (v, name, s)
        if not av:   # Open dev: massive_open against its source (ma.repro), written in the csv
            fx = [float(r["fonte_max_abs"]) for _, r in od if r["dominio"] == v and r["fonte_max_abs"]]
            ctrl[f"{v}|condivise|open_dev_massive_open_fonte_max_abs"] = max(fx)
            assert fx and max(fx) < TOL, (v, fx)
    # the points already written match to 3 decimals
    chk = {}
    for row, by_gt in WRITTEN.items():
        for gt, pts in by_gt.items():
            for v, p in zip(DOM, pts):
                if p is None:
                    continue
                got = round(cells[(row, gt, v)]["rho"], 3)
                chk[f"{row}|{gt}|{v}"] = [p, got]
                assert abs(got - p) < 1e-9, (row, gt, v, p, cells[(row, gt, v)]["rho"])
    assert [round(cells[("comp", "fr", "ava256")][k], 3) for k in ("rho", "ic_lo", "ic_hi")] == [0.712, 0.661, 0.758]
    ctrl["points_scritti"] = chk

    def ci3(x: dict) -> str:   # as gapfill/full_fr/gf_full.ci3
        f = lambda y: f"{y:.3f}".replace("-", "$-$")  # noqa: E731
        return f"\\ci{{{f(x['rho'])}}}{{{f(x['ic_lo'])}}}{{{f(x['ic_hi'])}}}"

    tex = ["% generated by experiments/runs/evidence/posthoc/fullfr_todo/ft.py; sources in results.json. Columns: "
           "HIFI3D, FaceScape, FaceVerse, FV neutral, FaMoS, Ava-256. Rows not ranked: no \\cellcolor."]
    for tab, lab, row, gt in ROWS:
        new = [v for v in DOM if WRITTEN[row][gt][DOM.index(v)] is None] + \
            (["CI of HIFI3D-FaMoS (seed mean replicate by replicate)"] if row == "dgcnn" else [])
        tex += [f"% {tab}; post hoc, descriptive; new cells: {', '.join(new)}",
                f"{lab} & " + " & ".join(ci3(cells[(row, gt, v)]) for v in DOM) + " \\\\"]
    (HERE / "cells.tex").write_text("\n".join(tex) + "\n")
    res = {"cells": {f"{r}|{g}|{v}": x for (r, g, v), x in cells.items()}, "controls": ctrl,
           "definizioni": {
               "comp": "comp_icp_cs_est (fa.py point 7 = fact_paired.compositions, amendment 5): d = sqrt((S_i - "
                       "S_j)^2 + S_i S_j (k d_P)^2), S = estimated centroid size of the input mesh (blmm.scalars_of, "
                       "'cs'), d_P = D_cs / CS_ref, D_cs = rigid ICP + Chamfer at normalized size (cs_rigid_icp_"
                       "chamfer, per mesh at the CS_ref of the domain), k = 1.7076 (synthetic held-out set, "
                       "factorized_calibration_bl.csv)",
               "dgcnn_media": "point = mean of the three Spearman (s1234, s2345, s3456; c per seed from the held-out "
                              "calibration); 95% CI = percentile of the mean replicate by replicate on the same 1000 "
                              "per-subject replicates of the domain"}}
    (HERE / "results.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print("\n".join(tex), flush=True)
    print(json.dumps(ctrl["points_scritti"]), flush=True)


if __name__ == "__main__":
    main()

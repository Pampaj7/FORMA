#!/usr/bin/env python3
"""supp:tab:axioms, d_P rows (POST HOC, DESCRIPTIVE; only embeddings ALREADY SAVED, no model rerun).

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/supp_fill/S31_axioms/s31_axioms.py   (s31_axioms.sbatch; no GT)

A1: new row "FORMA-DGCNN-Open, d_P" (s1234/s2345): EXHAUSTIVE triangle on the 166,167,000 unordered triples of the
1,000 nocrop meshes (``axioms_ext.exhaustive``, imported, not modified; violation v > ``axioms_ava.TOL`` = 1e-9) and
min d = minimum of d_P over the pairs of distinct meshes (same subject included), as the test ``identita'`` of
axioms_ext. Embeddings of ``ava_embed.py --open`` and c of the run as ``capabilities/triangle`` (d_P does not depend on c).
A2: column min d for the d_P rows already printed, reread from the rows ``identita'`` (distinct nocrop pairs) of
``g_axioms_ext.csv``; FORMA-DGCNN: minimum over the three seeds, as the d_F row.
First of all: the rows already printed (d_F and d_P: violations, max v, min d) reread from the sources and formatted as in
the table must coincide with ``PRINTED``, otherwise it stops without computing. Checks on the computation (same code):
FORMA-Open d_F, d_P against ``g_axioms_ext.csv`` and FORMA-DGCNN-Open d_F against ``triangle/results.json`` and
``min_d/results.json``. Outputs: ``checks.json`` here; rows and json in ``../rows_20261120`` only when the checks pass.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[5]
CAP = REPO / "experiments/runs/evidence/posthoc/capabilities"
sys.path.insert(0, str(CAP / "triangle"))
import triangle as tri  # noqa: E402  (imports axioms_ext, axioms_ava and the paths of the repo)

axe, ax = tri.axe, tri.ax
OUT = THIS.parent / "rows_20261120"
SEEDS = (1234, 2345)
DG = [f"DGCNN-Compact s{k}" for k in (1, 2, 3)]
# row of the table -> methods of g_axioms_ext.csv (several seeds: violations summed, max v maximum, min d minimum)
ROWS = {"FORMA-Compact": ["Compact s1"], "FORMA-Full": ["Full"], "FORMA-Open": ["Open"], "FORMA-DGCNN": DG}
# cells printed in the provisional reference of the table (violations, max v, min d)
PRINTED = {("FORMA-Compact", "d_F"): ("0", "$-$0.0084", "0.26"), ("FORMA-Full", "d_F"): ("0", "$-$0.0260", "0.83"),
           ("FORMA-Open", "d_F"): ("0", "$-$0.0160", "0.70"), ("FORMA-DGCNN", "d_F"): ("0", "$-$0.0078", "0.36"),
           ("FORMA-DGCNN-Open", "d_F"): ("0", "$-$0.0158/$-$0.0186", "0.54/0.56"),
           ("FORMA-Compact", "d_P"): ("0", "$-$0.0163", "--"), ("FORMA-Full", "d_P"): ("0", "$-$0.0626", "--"),
           ("FORMA-Open", "d_P"): ("0", "$-$0.0404", "--"), ("FORMA-DGCNN", "d_P"): ("0", "$-$0.0238", "--")}
D_DEC = {"d_F": 2, "d_P": 3}            # d_P unitless, ~0.01-0.04: at 2 decimals the cell would lose the useful digit


def viol(n: list) -> str:
    """Violations cell: 0 if no seed violates (as the d_F rows); otherwise % per seed."""
    # shortcut: the FORMA rows have no violations; with violations the % rule of triangle.pct is needed, here at 3 decimals
    return "0" if not any(x["n_violazioni"] for x in n) else "/".join(f"{100 * x['quota']:.3f}\\%" for x in n)


def num(x: float, d: int) -> str:
    return f"{x:.{d}f}".replace("-", "$-$")


def reread() -> dict:
    """Unrounded values of the rows already in the table, from the sources: g_axioms_ext.csv (FORMA, FORMA-DGCNN) and
    capabilities/triangle, capabilities/min_d (FORMA-DGCNN-Open d_F)."""
    g = pd.read_csv(axe.THIS / "g_axioms_ext.csv")

    def row(lab, prova, ins):
        r = g[(g["metodo"] == lab) & (g["prova"] == prova) & (g["insieme"] == ins)]
        if len(r) != 1:
            raise SystemExit(f"g_axioms_ext.csv: {len(r)} rows for {lab} | {prova} | {ins}")
        return r.iloc[0]
    out = {}
    for name, ms in ROWS.items():
        for k in ("d_F", "d_P"):
            per = {}
            for m in ms:
                e, i = row(f"{k} {m}", axe.TRI_E, "nocrop"), row(f"{k} {m}", "identita'", "coppie distinte nocrop")
                per[m] = {"n_terne": int(e["n"]), "n_violazioni": int(e["n_violazioni"]), "quota": float(e["quota"]),
                          "v_max": float(e["v_max_esaustivo"]), "min_d": float(i["min"]), "coppie": int(i["n"])}
            out[(name, k)] = per
    T = {r["metodo"]: r for r in json.loads((CAP / "triangle/results.json").read_text())["methods"]}
    Md = json.loads((CAP / "min_d/results.json").read_text())["methods"]
    out[("FORMA-DGCNN-Open", "d_F")] = {
        f"s{s}": {"n_terne": T[f"FORMA-DGCNN-Open d_F s{s}"]["n_terne"],
                  "n_violazioni": T[f"FORMA-DGCNN-Open d_F s{s}"]["n_violazioni"],
                  "quota": T[f"FORMA-DGCNN-Open d_F s{s}"]["quota"], "v_max": T[f"FORMA-DGCNN-Open d_F s{s}"]["v_max"],
                  "min_d": Md[f"FORMA-DGCNN-Open d_F s{s}"]["min_d"],
                  "coppie": Md[f"FORMA-DGCNN-Open d_F s{s}"]["coppie_non_ordered_salvate"]} for s in SEEDS}
    return out


def cells(name: str, k: str, per: dict, with_min: bool) -> tuple:
    """Cells as in the table: several seeds aggregated (FORMA-DGCNN) or a/b (FORMA-DGCNN-Open)."""
    v = list(per.values())
    if name == "FORMA-DGCNN-Open":
        mv, md = "/".join(num(x["v_max"], 4) for x in v), "/".join(num(x["min_d"], D_DEC[k]) for x in v)
    else:
        mv, md = num(max(x["v_max"] for x in v), 4), num(min(x["min_d"] for x in v), D_DEC[k])
    return viol(v), mv, md if with_min else "--"


def compute() -> dict:
    """1,000 x 1,000 nocrop matrices of d_F and d_P for FORMA-Open (check) and FORMA-DGCNN-Open s1234/s2345, with the
    same loading as ``triangle.matrices``; exhaustive and min d on each one."""
    import conf_common as cc
    import conf_eval as ce
    import fact_paired as fp
    import ma
    import ava_embed as aemb
    s0, s = cc.load(ma.AVA_SPEC0), cc.load(ma.AVA_SPEC)
    if not all(s0[k] == s[k] for k in ("subjects", "topologies", "gt", "boot_seed", "name")):
        raise SystemExit("descriptive spec different from the test")
    idx = ce.build_rows(s, fp.be.zes)["idx"]
    P = np.flatnonzero(np.asarray([t for _, t in idx.keys]) != "crop")
    I, J = (x.ravel() for x in np.meshgrid(P, P, indexing="ij"))
    m = s["columns"]["desc_models"]["massive_open"]
    Z, ck = ce.embeddings(cc.rp(m["embeddings"]), idx)
    if ck.resolve() != cc.rp(m["checkpoint"]).resolve():
        raise SystemExit("massive_open: embeddings with a checkpoint different from that of the spec")
    src = {"Open": (Z, ck, float(m["c"]))}
    for seed in SEEDS:
        e = json.loads((aemb.OUT_OPEN / f"dgcnnopen_s{seed}" / "embed.json").read_text())
        cal = json.loads(aemb.calib_path(seed, True).read_text())
        Z, ck = ce.embeddings(Path(e["npz"]), idx)
        if Path(ck).resolve() != Path(cal["checkpoint"]).resolve():
            raise SystemExit(f"dgcnnopen_s{seed}: embeddings and calibration of different checkpoints")
        if not np.isfinite(Z).all():
            raise SystemExit(f"dgcnnopen_s{seed}: non-finite embeddings")
        src[f"DGCNN-Open s{seed}"] = (Z, ck, float(cal["c_median"]))
    off = ~np.eye(len(P), dtype=bool)
    out = {"mesh_nocrop": int(len(P))}
    for lab, (Z, ck, c) in src.items():
        d = fp.distances(Z, I, J, ck, (c, c))
        for k, key in (("d_F", "form_cal"), ("d_P", "shape")):
            A = d[key].reshape(len(P), len(P))
            chk = {"finite": bool(np.isfinite(A[off]).all()), "asimmetria_max_abs": float(np.abs(A - A.T)[off].max()),
                   "max_abs_daa": float(np.abs(np.diag(A)).max())}
            if not (chk["finite"] and chk["asimmetria_max_abs"] == 0 and A[off].min() > 0):
                raise SystemExit(f"{k} {lab}: matrix not finite, not symmetric or with d = 0 ({chk})")
            e = axe.exhaustive(A)
            out[f"{k} {lab}"] = {"c": c, "n_terne": e["n"], "n_violazioni": e["n_violazioni"], "quota": e["quota"],
                                 "n_v_pos": e["n_v_pos"], "v_max": e["v_max_esaustivo"], "min_d": float(A[off].min()),
                                 "coppie": int(off.sum()) // 2, "coppie_d0": int((A[off] == 0).sum()) // 2, **chk}
            print(f"[s31] {k} {lab}: {e['n_violazioni']} / {e['n']}, v max {e['v_max_esaustivo']:.6f}, "
                  f"min d {out[f'{k} {lab}']['min_d']:.6f}", flush=True)
    return out


def main() -> None:
    old = reread()
    rep = {f"{n} {k}": {"printed": list(PRINTED[(n, k)]), "reread": list(cells(n, k, old[(n, k)], k == "d_F"))}
           for n, k in PRINTED}
    bad = [x for x, r in rep.items() if r["printed"] != r["reread"]]
    ctrl = {"righe_stampate_rilette": rep}
    if bad:
        (THIS / "checks.json").write_text(json.dumps(ctrl, indent=1) + "\n")
        raise SystemExit(f"[s31] printed rows NOT reproduced from the sources: {bad} (checks.json)")
    print("[s31] printed rows reproduced from the sources", flush=True)
    new = compute()
    # checks of the computation: same matrices and same numbers as the sources (1e-12 v max, 1e-9 min d: different CPUs)
    ref = {f"{k} Open": old[("FORMA-Open", k)]["Open"] for k in ("d_F", "d_P")}
    ref.update({f"d_F DGCNN-Open s{s}": old[("FORMA-DGCNN-Open", "d_F")][f"s{s}"] for s in SEEDS})
    cmp = {lab: {"n_violazioni": [new[lab]["n_violazioni"], r["n_violazioni"]], "n_terne": [new[lab]["n_terne"], r["n_terne"]],
                 "v_max_abs": abs(new[lab]["v_max"] - r["v_max"]), "min_d_abs": abs(new[lab]["min_d"] - r["min_d"])}
           for lab, r in ref.items()}
    for r in cmp.values():
        r["ok"] = r["n_violazioni"][0] == r["n_violazioni"][1] and r["n_terne"][0] == r["n_terne"][1] and \
            r["v_max_abs"] <= 1e-12 and r["min_d_abs"] <= 1e-9
    ctrl.update(calcolo_vs_fonti=cmp, calcolato=new, tol=ax.TOL)
    (THIS / "checks.json").write_text(json.dumps(ctrl, indent=1, default=float) + "\n")
    if not all(r["ok"] for r in cmp.values()):
        raise SystemExit(f"[s31] checks of the computation NOT passed: {[k for k, r in cmp.items() if not r['ok']]}")
    # --- delivery
    dgo = {f"s{s}": {k: new[f"d_P DGCNN-Open s{s}"][k] for k in ("n_terne", "n_violazioni", "quota", "v_max", "min_d",
                                                                   "coppie")} for s in SEEDS}
    rows = {**{n: old[(n, "d_P")] for n in ROWS}, "FORMA-DGCNN-Open": dgo}
    head = ["% POST HOC, descriptive. Ava-256, 1,000 no-crop meshes of the 200 evaluation subjects; all 166,167,000 "
            "unordered triples, violation v > 1e-9; max v over all triples.",
            "% min d = minimum d_P over distinct mesh pairs (same subject included), in d_P units (unitless), 3 decimals."]
    OUT.mkdir(exist_ok=True)

    def line(n):
        return f"\\ours{{{n}}}, $d_P$ & " + " & ".join(cells(n, "d_P", rows[n], True)) + " \\\\"
    meta = {"label": "POST HOC / descriptive", "dominio": "Ava-256, 1,000 nocrop meshes (200 subjects x 5 topologies)",
            "prova": "exhaustive triangle, unordered triple, v = (d_max - d_mid - d_min) / d_max, violation v > 1e-9; "
                     "min d = minimum of d_P over the pairs of distinct meshes (same subject included)",
            "unita": "d_P unitless"}
    (OUT / "S31_axioms_dgcnn_open_dP.rows.tex").write_text(
        "\n".join(head + ["% FORMA-DGCNN-Open: s1234/s2345 (new row, computed from the saved embeddings)",
                          line("FORMA-DGCNN-Open")]) + "\n")
    (OUT / "S31_axioms_dgcnn_open_dP.json").write_text(json.dumps(
        {**meta, "riga": "FORMA-DGCNN-Open, d_P", "seeds": dgo, "fonte": "computed (saved embeddings)"}, indent=1) + "\n")
    (OUT / "S31_axioms_min_dP.rows.tex").write_text(
        "\n".join(head + ["% d_P block with min d filled; FORMA-Compact = seed 1234; FORMA-DGCNN: max v and min d over the "
                          "three seeds; FORMA-DGCNN-Open: s1234/s2345 (same row as S31_axioms_dgcnn_open_dP)"]
                  + [line(n) for n in rows]) + "\n")
    (OUT / "S31_axioms_min_dP.json").write_text(json.dumps(
        {**meta, "righe": {f"{n}, d_P": {"per_seed": v, "min_d_cell": min(x["min_d"] for x in v.values()) if n != "FORMA-DGCNN-Open"
                                         else [x["min_d"] for x in v.values()]} for n, v in rows.items()},
         "seme_FORMA-Compact": "s1234 (factorized_s1234, 'Compact s1')",
         "fonte": "rows identita' of g_axioms_ext.csv (FORMA, FORMA-DGCNN); computed (FORMA-DGCNN-Open)"}, indent=1) + "\n")
    print(f"[s31] {json.dumps(cmp)}", flush=True)


if __name__ == "__main__":
    main()

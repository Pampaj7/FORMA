#!/usr/bin/env python3
"""Standard fits end to end on 10,000 meshes (POST HOC, descriptive): results.json and rows.tex of this folder.

    v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/cost_e2e_std/std_summary.py --sample <dir>

Rows at N = 10,000 = the full measurement of job <job> (``cost_e2e/synth/synth_<m>_std.json``, <host>, 16 single-threaded
processes, the meshes of ``e2e.stage``), with file:line. The sample of ``fit_e2e_std.sbatch`` (same code, unchanged, and
same allocation) is a check: FLAME vB reproduces the saved per-mesh median, standard GNM and FLAME confirm
per-mesh median and wall clock projected to 10^4 (``proiezione_N1e4`` of ``fit_e2e.py``). Declared tolerance: |ratio - 1|
<= TOL (times on a shared node). x FORMA = wall clock / wall clock of FORMA-DN measured (job <job>), as cost_e2e/rows.tex.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
REF = HERE.parent / "cost_e2e" / "synth"
OLD_ROWS = HERE.parent / "cost_e2e" / "rows.tex"
DN = REPO / "experiments/runs/evidence/cost_comparison_ext/e2e_synth/dn.json"
TOL = 0.10
NAME = {"gnm": "GNM fit", "flame2023": "FLAME 2023 fit"}


def line(path: Path, key: str, under: str | None = None) -> str:
    """'path:line' of the key (at the top level, or under ``under``) in the indented json of fit_e2e.py."""
    ls = path.read_text().splitlines()
    i = 0 if under is None else next(n for n, s in enumerate(ls) if s.startswith(f' "{under}":'))
    pre = ' "' if under is None else '  "'
    n = next(n for n, s in enumerate(ls[i:], i) if s.startswith(f'{pre}{key}":'))
    return f"{path.relative_to(REPO)}:{n + 1}"


def wall(s: float) -> str:
    return f"{s / 60:.1f}\\,min" if s < 3600 else f"{s / 3600:.1f}\\,h"


def ratio(new: float, old: float) -> dict:
    r = new / old
    return {"campione": new, "salvato": old, "rapporto": r, "coincide": abs(r - 1) <= TOL}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sample", type=Path, required=True)
    a = ap.parse_args()
    dn = json.loads(DN.read_text())["a_muro_s"]
    out = {"label": "POST HOC, descriptive", "tolleranza": TOL,
           "forma_dn_a_muro_s": dn, "forma_dn_fonte": line(DN, "a_muro_s"), "controlli": {}, "righe_10k": {}}
    rows = ["% Standard fits (not vB) MEASURED end to end, N = 10,000 synthetic meshes, 16 single-threaded processes on 16 physical",
            "% cores of the Xeon Platinum 8168 (V100 allocated and idle). x FORMA = against FORMA-DN measured (1.00).",
            "% Format of supp:tab:cost: N & row & CPU (core-h) & GPU (h) & wall clock & x FORMA. Sources in results.json."]
    for m, v in (("flame2023", "vb"), ("gnm", "std"), ("flame2023", "std")):
        ref = REF / f"synth_{m}_{v}.json"
        R, S = json.loads(ref.read_text()), json.loads((a.sample / ref.name).read_text())
        ck = {"n_mesh_campione": S["n_mesh"], "fallite_campione": len(S["fallite"]), "meta_campione": S["meta"],
              "mediana_per_mesh_s": ratio(S["per_mesh_s"]["mediana"], R["per_mesh_s"]["mediana"]),
              "media_per_mesh_s": ratio(S["per_mesh_s"]["media"], R["per_mesh_s"]["media"]),
              "a_muro_10k_s (proiezione del campione / misura salvata)":
                  ratio(S["proiezione_N1e4"]["a_muro_s"], R["a_muro_s"]),
              "fonte_mediana_salvata": line(ref, "mediana", "per_mesh_s")}
        out["controlli"][f"{m}_{v}"] = ck
        if v != "std":
            continue
        row = (f"10{{,}}000 & {NAME[m]}, standard (measured) & {R['core_h']:.3g} & 0 & {wall(R['a_muro_s'])} & "
               f"{R['a_muro_s'] / dn:.2f} \\\\")
        old = [s for s in OLD_ROWS.read_text().splitlines() if s.startswith(f"10{{,}}000 & {NAME[m]}, standard (measured)")]
        assert old == [row], (old, row)                                 # reproduces the row already in cost_e2e
        out["righe_10k"][m] = {
            "job": R["meta"]["job"], "host": R["meta"]["host"], "cpu": R["meta"]["cpu"], "n_mesh": R["n_mesh"],
            "fallite": len(R["fallite"]), "a_muro_s": R["a_muro_s"], "core_h": R["core_h"],
            "per_mesh_mediana_s": R["per_mesh_s"]["mediana"], "per_mesh_media_s": R["per_mesh_s"]["media"],
            "x_forma_dn": R["a_muro_s"] / dn, "riga_tex": row,
            "fonti": {k: line(ref, k) for k in ("a_muro_s", "core_h", "n_mesh")}
            | {"per_mesh_mediana_s": line(ref, "mediana", "per_mesh_s"), "meta": line(ref, "meta")}}
        rows += [f"% {NAME[m]}, standard: per-mesh median {R['per_mesh_s']['mediana']:.3f} s (mean "
                 f"{R['per_mesh_s']['media']:.3f}); sample of {S['n_mesh']} meshes, median "
                 f"{S['per_mesh_s']['mediana']:.3f} s, wall clock projected to 10,000 {wall(S['proiezione_N1e4']['a_muro_s'])}.",
                 row]
    (HERE / "results.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    (HERE / "rows.tex").write_text("\n".join(rows) + "\n")
    for k, c in out["controlli"].items():
        print(f"[std-summary] {k}: median {c['mediana_per_mesh_s']['campione']:.3f} against "
              f"{c['mediana_per_mesh_s']['salvato']:.3f} s (x{c['mediana_per_mesh_s']['rapporto']:.3f}, matches "
              f"{c['mediana_per_mesh_s']['coincide']}); wall clock 10^4 x"
              f"{c['a_muro_10k_s (proiezione del campione / misura salvata)']['rapporto']:.3f}", flush=True)


if __name__ == "__main__":
    main()

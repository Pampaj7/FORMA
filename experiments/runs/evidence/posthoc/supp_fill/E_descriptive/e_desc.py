#!/usr/bin/env python3
"""Supp. E, Ava-256, "Descriptive comparisons": paired CIs of FORMA-Compact s1 (d_F cal.) - pairwise ULRSSM and -
Gromov-Wasserstein on the replicates of the other comparisons of the sentence (POST HOC, descriptive; READS THE GT of Ava-256).

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/supp_fill/E_descriptive/e_desc.py --workers 32   (e_desc.sbatch)

Rows, GT, columns and replicates of ``conf_desc.step_eval``, reading ``confirmatory (+inf)``, group ``nocrop``, FR, with the
functions imported unchanged: ``conf_eval.build_rows`` (different topologies: ``nocrop`` has no rows of the same
topology), ``gt_columns``, ``model_columns``, ``fm_eval.plugin_columns`` on the only variants of the spec that are needed
(gw, lpips, ulrssm), ``geo_and_protocols``, mask and +inf of the pairwise methods of the family as ``step_eval``,
replicates ``default_rng(boot_seed)`` (1000, 200 subjects), ``fm_eval.replicas`` (Spearman weighted c_a c_b) and ``fm_eval.ci``.
The rho of a method in a group does not depend on the other columns: recomputing only these must give the numbers of
``ava256_conf/desc``. Spec read without ``conf_common.verify``, as ``mm_agreement/ma.py`` (descriptive reading outside the
frozen worktree); no writing under ava256_conf.
Checks, all before writing (a single deviation: no outputs):
  * rho and delta (point and CI) of the four methods against ``ava256_conf/desc/{spearman,deltas}.csv``, same rows and seed;
  * NoW metrical and LPIPS against the printed sentence (direction other - FORMA); ULRSSM and GW: printed point (FORMA - other);
  * composed GNM and FLAME, canonical reading: reread from ``canonical_appendix/deltas.csv`` against the sentence; the
    model reading of the same file = ``deltas.csv`` of desc (same replicates).
Outputs in ``../rows_20261120/``: ``E_descriptive_ulrssm_gw.rows.tex`` and ``.json`` (unrounded).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[5]
sys.path.insert(0, str(REPO / "experiments/ava256"))
import conf_desc  # noqa: E402,F401  (BLAS threads and sys.path of step_eval)

SPEC = REPO / "experiments/ava256/spec/ava256.json"
DESC = REPO / "experiments/runs/evidence/ava256_conf/desc"
CANON = REPO / "experiments/runs/evidence/posthoc/mm_agreement/fits/canonical_appendix/deltas.csv"
FINAL = THIS.parent / "rows_20261120" / "E_descriptive_ulrssm_gw"
N_BOOT = 1000
OURS = "factorized_s1234|form_cal"
COLS = {"now_metrical": "now_metrical", "lpips_depth": "plugin:lpips/depth|fr",
        "ulrssm_pairwise": "plugin:ulrssm/faces_xyz|pair_fr", "gw": "plugin:gw/euclid_128_cgw2|fr"}
PLUGINS = ("gw", "lpips", "ulrssm")
# the printed sentence: other - FORMA (value, lo, hi) for the four with CI; FORMA - other (point only) for the two new ones
PRINTED_FLIP = {"now_metrical": (-0.017, -0.064, +0.034), "lpips_depth": (-0.045, -0.093, +0.002),
                "gnm_comp_canonical": (+0.016, -0.032, +0.069), "flame_comp_canonical": (+0.017, -0.037, +0.076)}
PRINTED_POINT = {"ulrssm_pairwise": +0.162, "gw": +0.227}
FITS = {"gnm_comp_canonical": ("gnm|canonica|comp", "gnm|modello|comp", "gnm_vb_comp"),
        "flame_comp_canonical": ("flame2023|canonica|comp", "flame2023|modello|comp", "flame2023_vb_comp")}
TOL = 1e-12


def f3(x: float) -> str:
    return f"{x:+.3f}".replace("-0.000", "+0.000")


def compute(workers: int) -> dict:
    import bp
    import conf_common as cc
    import conf_eval as ce
    s = cc.load(SPEC)
    name = bp.register_spec(s["_path"])
    import fm_eval as fm
    R = ce.build_rows(s, fm.be.zes)
    gt = ce.gt_columns(s, R, fm.be.zsum)
    X, _, _ = ce.model_columns(s, R, fm.fp)
    gp = s["columns"]["desc_plugins"]                            # as desc_columns, BEFORE geo_and_protocols
    dirs = [(f"{m}/{v}", cc.rp(gp["root"]) / m / v) for m, v in gp["variants"].items() if m in PLUGINS]
    P, _, missing = fm.plugin_columns(gp.get("view", name), R["idx"].keys, dirs)
    if missing:
        raise SystemExit(f"plug-in without file for the view: {missing}")
    Xg, _, _ = ce.geo_and_protocols(s, R, fm, fm.blmm)
    X.update(Xg)
    X.update({c: P[c][R["ia"], R["ib"]] for c in COLS.values() if c.startswith("plugin:")})
    # confirmatory mask and +inf of the pairwise methods (step_eval; on different topologies ``defined`` is always true)
    mesh_cols, pair_cols = ce.family()
    mesh_cols = [c for c in mesh_cols if c in X]
    pair_cols = [c for c in pair_cols if c in X]
    mask = np.isfinite(gt["fr"]) & np.isfinite(gt["sr"]) & np.all([np.isfinite(X[c]) for c in mesh_cols], axis=0)
    methods = [OURS] + list(COLS.values())
    holes = {c: int(np.isnan(X[c][mask]).sum()) for c in methods}
    if any(holes.values()):                                       # they would be in "own rows": not this step
        raise SystemExit(f"columns with NaN inside the mask: {holes}")
    Xc = {c: (np.where(np.isfinite(X[c]), X[c], np.inf) if c in pair_cols else X[c]) for c in methods}
    rows = fm.groups_of(R["ta"], R["tb"], mask)[("nocrop", "-")]
    n = len(R["subjects"])
    seed = int(s["boot_seed"])
    rng = np.random.default_rng(seed)
    counts = [np.ones(n, dtype=np.int64)] + [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(N_BOOT)]
    V = fm.replicas(Xc, gt, R["sa"], R["sb"], counts, {("nocrop", "-"): rows}, methods, workers)
    fi = fm.GTS.index("fr")
    rho = {c: V[:, 0, fi, k] for k, c in enumerate(methods)}

    def est(v: np.ndarray) -> dict:
        lo, hi = fm.ci(v)
        b = v[1:][np.isfinite(v[1:])]
        return {"value": float(v[0]), "lo": float(lo), "hi": float(hi), "p_le0": float((b <= 0).mean())}

    out = {"n_rows": int(len(rows)), "n_subjects": n, "seed": seed, "n_boot": N_BOOT,
           "pair_inf_rows": {c: int((~np.isfinite(X[c][rows])).sum()) for c in methods if c in pair_cols},
           "rho": {c: est(rho[c]) for c in methods},
           "delta": {k: est(rho[OURS] - rho[c]) for k, c in COLS.items()}}
    print(f"[e-desc] nocrop rows {len(rows)}, subjects {n}, seed {seed}, +inf {out['pair_inf_rows']}", flush=True)
    return out


def checks(res: dict) -> tuple[dict, dict]:
    """(checks, reread comparisons of the canonical reading of the fits)."""
    conf = "confirmatory (+inf)"
    sp = pd.read_csv(DESC / "spearman.csv", dtype={"perturbazione": str})
    sp = sp[(sp["passo"] == conf) & (sp["gt"] == "fr") & (sp["insieme_righe"] == "nocrop")]
    de = pd.read_csv(DESC / "deltas.csv", dtype={"perturbazione": str})
    de = de[(de["passo"] == conf) & (de["gt"] == "fr") & (de["insieme_righe"] == "nocrop") & (de["tipo"] == "vs_nostro")
            & (de["colonna_a"] == OURS)]
    ck, ok = {}, True
    for c, r in res["rho"].items():
        q = sp[sp["colonna"] == c]
        if len(q) != 1:
            raise SystemExit(f"spearman.csv: {len(q)} rows for {c}")
        q = q.iloc[0]
        d = max(abs(r["value"] - q["rho"]), abs(r["lo"] - q["ic_lo"]), abs(r["hi"] - q["ic_hi"]))
        ck[f"rho {c} vs desc"] = {"max_abs": d, "n_righe": int(q["n_righe"]), "seme": int(q["seme"]),
                                  "ok": d <= TOL and int(q["n_righe"]) == res["n_rows"] and int(q["seme"]) == res["seed"]}
    for k, c in COLS.items():
        q = de[de["colonna_b"] == c]
        if len(q) != 1:
            raise SystemExit(f"deltas.csv: {len(q)} rows for {c}")
        q, r = q.iloc[0], res["delta"][k]
        d = max(abs(r["value"] - q["delta"]), abs(r["lo"] - q["ic_lo"]), abs(r["hi"] - q["ic_hi"]),
                abs(r["p_le0"] - q["p_le0"]))
        ck[f"delta {k} vs desc"] = {"max_abs": d, "ok": d <= TOL and int(q["n_righe"]) == res["n_rows"]}
    for k, p in PRINTED_FLIP.items():                              # other - FORMA = -(FORMA - other), CI flipped
        if k not in res["delta"]:
            continue
        r = res["delta"][k]
        got = (f3(-r["value"]), f3(-r["hi"]), f3(-r["lo"]))
        ck[f"printed {k}"] = {"expected": [f3(x) for x in p], "recomputed": list(got), "ok": got == tuple(f3(x) for x in p)}
    for k, p in PRINTED_POINT.items():
        got = f3(res["delta"][k]["value"])
        ck[f"printed {k}"] = {"expected": f3(p), "recomputed": got, "ok": got == f3(p)}
    # composed GNM and FLAME, canonical reading: reread (ma_appendix), not recomputed here
    ca = pd.read_csv(CANON)
    ca = ca[(ca["dominio"] == "ava256") & (ca["nostro"] == "FORMA-Compact s1") & (ca["gt"] == "fr") &
            (ca["colonna_a"] == OURS)]
    fits = {}
    for k, (can, mod, desc_col) in FITS.items():
        q, m = ca[ca["colonna_b"] == can], ca[ca["colonna_b"] == mod]
        z = de[de["colonna_b"] == desc_col]
        if len(q) != 1 or len(m) != 1 or len(z) != 1:
            raise SystemExit(f"{k}: rows {len(q)}, {len(m)}, {len(z)}")
        q, m, z = q.iloc[0], m.iloc[0], z.iloc[0]
        fits[k] = {"rho_a": float(q["rho_a"]), "rho_b": float(q["rho_b"]), "value": float(q["delta"]),
                   "lo": float(q["ic_lo"]), "hi": float(q["ic_hi"]), "p_le0": float(q["p_le0"]),
                   "n_rows": int(q["n_righe"]), "seed": int(q["seme"])}
        d = max(abs(m["delta"] - z["delta"]), abs(m["ic_lo"] - z["ic_lo"]), abs(m["ic_hi"] - z["ic_hi"]))
        ck[f"{k}: model reading vs desc (same replicates)"] = {
            "max_abs": float(d), "ok": d <= TOL and fits[k]["n_rows"] == res["n_rows"] and fits[k]["seed"] == res["seed"]}
        got = (f3(-q["delta"]), f3(-q["ic_hi"]), f3(-q["ic_lo"]))
        p = PRINTED_FLIP[k]
        ck[f"printed {k}"] = {"expected": [f3(x) for x in p], "reread": list(got), "ok": got == tuple(f3(x) for x in p)}
    return {k: {**v, "ok": bool(v["ok"])} for k, v in ck.items()}, fits


def write(res: dict, ck: dict, fits: dict) -> None:
    d = res["delta"]
    pd3 = lambda r: rf"\pd{{{f3(r['value'])}}}{{{f3(r['lo'])}}}{{{f3(r['hi'])}}}"  # noqa: E731
    tex = ["% Supp. E (Ava-256 protocol), Descriptive comparisons (POST HOC / descriptive): FORMA-Compact s1 (d_F cal.)",
           "% minus the other method, FR, nocrop, 95% paired subject-bootstrap (same replicates as NoW, GNM, FLAME, LPIPS)",
           "% replaces: ``exceeds ULRSSM by $+0.162$ and Gromov--Wasserstein by $+0.227$''",
           f"The encoder exceeds ULRSSM by {pd3(d['ulrssm_pairwise'])} and Gromov--Wasserstein by {pd3(d['gw'])}"]
    FINAL.parent.mkdir(parents=True, exist_ok=True)
    (FINAL.parent / f"{FINAL.name}.rows.tex").write_text("\n".join(tex) + "\n")
    lab = {"now_metrical": "NoW metrical", "lpips_depth": "LPIPS on depth renders",
           "ulrssm_pairwise": "ULRSSM, pairwise map", "gw": "Gromov-Wasserstein"}
    comp = {}
    for k, c in COLS.items():
        comp[k] = {"metodo_b": lab[k], "colonna_b": c, "rho_a": res["rho"][OURS]["value"],
                   "rho_b": res["rho"][c]["value"], **d[k], "fonte": "recomputed (replicates of conf_desc)"}
    for k, v in fits.items():
        comp[k] = {"metodo_b": {"gnm_comp_canonical": "composed GNM fit", "flame_comp_canonical": "composed FLAME fit"}[k],
                   "colonna_b": FITS[k][0], **v, "fonte": "reread (canonical reading of the fits, ma_appendix)"}
    out = {"label": "POST HOC / descriptive", "section": "Supp. E, Ava-256 protocol, Descriptive comparisons",
           "direction": "FORMA-Compact s1 (d_F cal.) - other; the sentence prints other - FORMA for NoW, GNM, FLAME, LPIPS",
           "gt": "fr", "righe": "nocrop, confirmatory reading (+inf)", "n_righe": res["n_rows"],
           "n_soggetti": res["n_subjects"], "seme": res["seed"], "n_replicates": res["n_boot"],
           "ic": "95% percentile, subject bootstrap, Spearman weighted c_a c_b", "rho_a": res["rho"][OURS],
           "confronti": comp, "inf_rows_pairwise_methods": res["pair_inf_rows"], "controlli": ck}
    (FINAL.parent / f"{FINAL.name}.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print("[e-desc] " + tex[-1], flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    res = compute(a.workers)
    ck, fits = checks(res)
    print(json.dumps(ck, indent=1, default=float), flush=True)
    bad = [k for k, v in ck.items() if not v["ok"]]
    if bad:
        raise SystemExit(f"checks failed, no output: {bad}")
    write(res, ck, fits)


if __name__ == "__main__":
    main()

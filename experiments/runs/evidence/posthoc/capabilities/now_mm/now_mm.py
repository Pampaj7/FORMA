#!/usr/bin/env python3
"""NoW metrical in mm on Ava-256 for tab:capabilities (POST HOC, DESCRIPTIVE): error, bias, relative error, CCC.

    v3_work/unified_gt/run.sh <this> run      (now_mm.sbatch; READS THE Ava-256 GT, descriptive only)
    v3_work/unified_gt/run.sh <this> tex      (now_error_cell.tex and results.md from results.json)

Protocol of tab:mm (``experiments/mm_agreement/ma_fits.py`` -> ``mm_agreement/fits/agreement.csv``), imported without changes:
``ma.setup`` / ``ma.load("ava256")`` (no-crop rows, FR GT of the canonical region in mm, 200 subjects, 1000 replicates
per subject with the seed of the frozen run, weights c_a c_b), statistics ``ma.Pair`` / ``ma.boot`` (mdae, bias_med,
mdre_pct, ccc), paired differences ``ma_fits.Paired`` on the same replicates (``dae_med`` = per-pair median of
|e_Open| - |e_NoW|, negative = FORMA-Open closer to FR; ``dmdae`` = MdAE(Open) - MdAE(NoW)). NoW metrical = the
column ``plugin:now_metrical|mm`` already saved (``experiments/runs/ava256_conf/protocols/plugin/now_metrical/lmk_det/ava256.npz``,
read by ``conf_eval.geo_and_protocols``): no distance recomputed.

Readings: (1) direct; (2) direct x alpha with the rule of ``composition_mech/cm.py`` (alpha = median GT FR / median
of the direct reading on the 297,000 held-out synthetic pairs of ``fact_calib.heldout_pairs``, those of k and c). (2)
CANNOT be computed: NoW metrical is not saved on those pairs (``calib_heldout_bl`` has only ICP and NICP, checked
here on the keys of the files); pairs, meshes and the cost estimated from the Ava timings (``ava256.json``) are reported.
Checks: FORMA-Open recomputed against ``fits/agreement.csv`` (value and CI) and against the digits printed in tab:mm;
median NoW / FR ratio against ``mm_agreement/agreement.csv``.

    v3_work/unified_gt/run.sh <this> resid --workers 8   (now_mm.sbatch with NOW_STAGE=resid; request of 4/11)

``resid``: registration residuals in the direct reading, same rows, GT and replicates (``ma.load``), with the layout of
supp:tab:compmech (FR Spearman with ``fm.replicas`` as cm.py, |d - FR|, bias, CCC; in addition mdre_pct). First the
check: direct rigid ICP (``mm_rigid_icp_chamfer``) against ``composition_mech/agreement.csv`` and against the printed
digits. Methods: NoW metrical (above) and pairwise ULRSSM ``pair_fr`` (``ulr_common.pair_rms``: RMS in mm after a rigid
alignment without scale, mean of the two directions), from the frozen plug-in
``ava256_conf/desc/gp/ulrssm/faces_xyz/ava256.npz`` read with ``fm.plugin_columns`` as ``conf_desc``; rows = the
no-crop rows on which the column is finite (coverage reported). Spearman of NoW and ULRSSM against
``ava256_conf/desc/spearman.csv``. Outputs: key ``residui`` of ``results.json``, ``rows.tex``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[5]
OUT = THIS
EV = REPO / "experiments/runs/evidence"
NOW = "plugin:now_metrical|mm"
OPEN = "massive_open|form_cal"
NOW_JSON = REPO / "experiments/runs/ava256_conf/protocols/plugin/now_metrical/lmk_det/ava256.json"
BL = EV / "trainer_v3/factorized/calib_heldout_bl"
KEEP = ("mdae", "bias_med", "mdre_pct", "ccc", "ratio_med", "y_med")
TAB_MM_OPEN = {"mdae": "0.86", "bias_med": "-0.41", "mdre_pct": "13.3", "ccc": "0.74"}   # draft1101 main.tex:960
FMT = {"mdae": ".2f", "bias_med": ".2f", "mdre_pct": ".1f", "ccc": ".2f"}
ICP = "mm_rigid_icp_chamfer"
ULR = "plugin:ulrssm/faces_xyz|pair_fr"
RESID = {ICP: ("Rigid ICP", "icp|diretta"), NOW: ("NoW metrical", "now_metrical"), ULR: ("ULRSSM, pairwise map", ULR)}
# row of supp:tab:compmech to reproduce (draft1101 main.tex:1270)
TAB_ICP = r"Rigid ICP & direct & -- & \ci{0.624}{0.564}{0.673} & \ci{3.29}{3.10}{3.50} & \ci{$-$3.29}{$-$3.50}{$-$3.10} & \ci{0.105}{0.078}{0.136} \\"


def heldout() -> dict:
    """Held-out pairs and meshes of alpha (fast.npz of fact_calib.baselines) and keys of the saved files: is NoW there?"""
    with np.load(BL / "fast.npz") as z:
        files = {"fast.npz": sorted(z.files)}
        names, q = [str(x) for x in z["names"]], np.asarray(z["q"])
    with np.load(BL / "nicp.npz") as z:
        files["nicp.npz"] = sorted(z.files)
    prm = json.loads((BL / "params.json").read_text())["domains"]
    nj = json.loads(NOW_JSON.read_text())
    sp = nj["seconds_per_ordered_pair"]
    n_ord = 2 * len(q)                                   # NoW metrical mm = mean of the two directions
    return {"n_coppie": int(len(q)), "n_mesh": len(names), "domains": sorted(prm), "file_salvati": files,
            "now_metrical_salvato": any("now" in k.lower() for v in files.values() for k in v),
            "cost": {"coppie_ordered": n_ord, "s_per_ordered_pair_ava": sp,
                      "ore_core_media": n_ord * sp["mean"] / 3600, "ore_core_mediana": n_ord * sp["median"] / 3600,
                      "fonte_tempi": str(NOW_JSON.relative_to(REPO)), "job_ava": nj["jobs"]}}


def run() -> None:
    import pandas as pd
    sys.path.insert(0, str(REPO / "experiments/mm_agreement"))
    import ma
    import ma_fits as mf
    ma.selftest()
    t0 = time.time()
    H = heldout()
    print(f"[now-mm] held-out: {json.dumps(H)}", flush=True)
    ns = ma.setup()
    X = ma.load("ava256", ns)
    rows, cols, cnt = X["rows"], X["cols"], X["counts"]
    a, b, y = X["sa"][rows], X["sb"][rows], X["gt"][rows]
    for c in (NOW, OPEN):
        if c not in cols or not np.isfinite(cols[c][rows]).all():
            raise SystemExit(f"{c}: missing or not finite on the no-crop rows")
    si = {s: k for k, s in enumerate(ma.STATS)}
    V = {c: ma.boot(ma.Pair(cols[c][rows], y), a, b, cnt) for c in (NOW, OPEN)}
    rec = {c: {s: dict(zip(("valore", "lo", "hi"), (float(V[c][0, si[s]]), *ma.ci(V[c][:, si[s]])))) for s in KEEP}
           for c in V}
    P = mf.Paired(cols[OPEN][rows] - y, cols[NOW][rows] - y)
    T = np.array([P.stats(c[a] * c[b]) for c in cnt])
    pdiff = {}
    for st, x in (("dae_med", T[:, 0]), ("dae_mean", T[:, 1]), ("dmdae", V[OPEN][:, si["mdae"]] - V[NOW][:, si["mdae"]])):
        lo, hi = ma.ci(x)
        pdiff[st] = {"delta": float(x[0]), "lo": lo, "hi": hi, "p_le0": float((x[1:] <= 0).mean())}
    # checks: FORMA-Open against fits/agreement.csv (source of tab:mm) and against the printed digits; NoW ratio_med
    fa = pd.read_csv(mf.OUT / "agreement.csv").query("dominio == 'ava256' and colonna == @OPEN").set_index("stat")
    dev = max(abs(rec[OPEN][s][k] - fa.loc[s, k]) for s in TAB_MM_OPEN for k in ("valore", "lo", "hi"))
    printed = {s: format(rec[OPEN][s]["valore"], FMT[s]) for s in TAB_MM_OPEN}
    mo = pd.read_csv(ma.OUT / "agreement.csv").query(
        "dominio == 'ava256' and colonna == @NOW and stat == 'ratio_med'").iloc[0]
    dev_now = max(abs(rec[NOW]["ratio_med"][k] - mo[k]) for k in ("valore", "lo", "hi"))
    ctrl = {"stamp": ma.stamp(), "n_righe": int(len(rows)), "n_righe_fits_agreement": int(fa.loc["mdae", "n_righe"]),
            "n_soggetti": X["n_subj"], "seme": X["seed"], "replicates": len(cnt) - 1,
            "open_vs_fits_agreement_max_abs": float(dev), "open_cifre_ricalcolate": printed,
            "open_cifre_tab_mm": TAB_MM_OPEN, "open_cifre_equal": printed == TAB_MM_OPEN,
            "now_ratio_med_vs_mm_agreement_max_abs": float(dev_now), "secondi": time.time() - t0}
    out = {"label": "POST HOC / descriptive", "dominio": "Ava-256 (descr.)", "controlli": ctrl,
           "diretta": {"NoW metrical": rec[NOW], "FORMA-Open": rec[OPEN], "appaiata_Open_meno_NoW": pdiff},
           "diretta_x_alpha": {"calcolata": False, "motivo": "NoW metrical not saved on the synthetic held-out pairs "
                               "of alpha (rule of cm.py alpha_heldout)", "held_out": H},
           "definizioni": {"mdae": "median |d - FR| (mm)", "bias_med": "median d - FR (mm)",
                           "mdre_pct": "100 x median |d - FR| / FR", "ccc": "Lin", "ratio_med": "median d / FR",
                           "dae_med": "per-pair median of |e_Open| - |e_NoW| (mm)", "dmdae": "MdAE(Open) - MdAE(NoW)",
                           "ic": "95% percentile, 1000 replicates per subject (ma.load ava256), weights c_a c_b"}}
    (OUT / "results.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(f"[now-mm] {json.dumps(out, default=str)}", flush=True)
    if dev > 1e-9 or dev_now > 1e-9 or printed != TAB_MM_OPEN or len(rows) != ctrl["n_righe_fits_agreement"]:
        raise SystemExit("[now-mm] reproduction check NOT passed")


def ci_tex(r: dict, d: int, sign: bool = False) -> str:
    """As ``cm.py tex``: \\ci{value}{lo}{hi}, minus as $-$, bias with its sign."""
    f = (lambda v: f"{v:+.{d}f}") if sign else (lambda v: f"{v:.{d}f}")
    return "\\ci{" + "}{".join(f(r[k]).replace("-", "$-$") for k in ("valore", "lo", "hi")) + "}"


def row_tex(lab: str, R: dict) -> str:
    """Row of supp:tab:compmech: method & reading & constant & FR Spearman & |d - FR| & bias & CCC."""
    return (f"{lab} & direct & -- & {ci_tex(R['spearman_fr'], 3)} & {ci_tex(R['mdae'], 2)} & "
            f"{ci_tex(R['bias_med'], 2, sign=True)} & {ci_tex(R['ccc'], 3)} \\\\")


def resid(workers: int) -> None:
    import pandas as pd
    sys.path.insert(0, str(REPO / "experiments/mm_agreement"))
    import ma
    ma.selftest()
    t0 = time.time()
    ns = ma.setup()
    fm = ns["fm"]
    X = ma.load("ava256", ns)
    import conf_common as cc                              # on sys.path from ma.ava_view
    gp = cc.load(ma.AVA_SPEC)["columns"]["desc_plugins"]
    name = f"ulrssm/{gp['variants']['ulrssm']}"
    P, _, missing = fm.plugin_columns(gp.get("view", "ava256"), X["keys"], [(name, cc.rp(gp["root"]) / name)])
    if missing or ULR not in P:
        raise SystemExit(f"ULRSSM: plug-in missing ({missing}, {sorted(P)})")
    cols = {ICP: X["cols"][ICP], NOW: X["cols"][NOW], ULR: P[ULR][X["ia"], X["ib"]]}
    rows0, cnt = X["rows"], X["counts"]
    si = {s: k for k, s in enumerate(ma.STATS)}
    cm = pd.read_csv(EV / "posthoc/composition_mech/agreement.csv").query("dominio == 'ava256'").set_index(["colonna", "stat"])
    sp = pd.read_csv(ma.SRC["ava"]).query("dominio == 'ava256' and gt == 'fr' and insieme_righe == 'nocrop' and "
                                          "passo == 'confirmatory (+inf)'").set_index("colonna")
    out, ctrl = {}, {"stamp": ma.stamp(), "n_righe_nocrop": int(len(rows0)), "seme": X["seed"], "replicates": len(cnt) - 1}
    for c, (lab, src) in RESID.items():
        ok = np.isfinite(cols[c][rows0])
        rows = rows0[ok]
        V = ma.boot(ma.Pair(cols[c][rows], X["gt"][rows]), X["sa"][rows], X["sb"][rows], cnt)
        R = {s: dict(zip(("valore", "lo", "hi"), (float(V[0, si[s]]), *ma.ci(V[:, si[s]])))) for s in KEEP}
        Vs = fm.replicas({c: cols[c]}, {"fr": X["gt"], "sr": X["gt"]}, X["sa"], X["sb"], cnt,
                         {("nocrop", "-"): rows}, [c], workers)[:, 0, 0, 0]
        lo, hi = fm.ci(Vs)
        R["spearman_fr"] = {"valore": float(Vs[0]), "lo": float(lo), "hi": float(hi)}
        R.update(n_righe=int(len(rows)), copertura=float(ok.mean()), riga_tex=row_tex(lab, R))
        # checks against the sources (Spearman: no-crop rows of the confirmatory reading, only at full coverage)
        if c == ICP:
            dev = max(abs(R[s][k] - cm.loc[(src, s), k]) for s in ("mdae", "bias_med", "mdre_pct", "ccc", "spearman_fr")
                      for k in ("valore", "lo", "hi"))
            ctrl["icp_vs_composition_mech_max_abs"] = float(dev)
            ctrl["icp_riga_uguale_a_compmech"] = R["riga_tex"] == TAB_ICP
            print(f"[now-mm] ICP check: max {dev:.1e}, row {R['riga_tex']} equal {R['riga_tex'] == TAB_ICP}", flush=True)
            if dev > 1e-9 or R["riga_tex"] != TAB_ICP:
                raise SystemExit("[now-mm] reproduction of direct rigid ICP NOT passed: stopping")
        elif ok.all():
            r = sp.loc[src]
            ctrl[f"{lab}|spearman_vs_desc_max_abs"] = float(max(abs(R["spearman_fr"][k] - r[kk]) for k, kk in
                                                                (("valore", "rho"), ("lo", "ic_lo"), ("hi", "ic_hi"))))
        out[lab] = R
    prev = json.loads((OUT / "results.json").read_text())
    ctrl["now_vs_run_max_abs"] = float(max(abs(out["NoW metrical"][s][k] - prev["diretta"]["NoW metrical"][s][k])
                                           for s in KEEP for k in ("valore", "lo", "hi")))
    ctrl["secondi"] = time.time() - t0
    prev["residui"] = {"label": "POST HOC / descriptive", "lettura": "direct (no constant)", "methods": out,
                       "controlli": ctrl, "fonte_ulrssm": "ava256_conf/desc/gp/ulrssm/faces_xyz/ava256.npz, D_pair_fr"}
    (OUT / "results.json").write_text(json.dumps(prev, indent=1, default=str) + "\n")
    print(f"[now-mm] residuals {json.dumps(prev['residui'], default=str)}", flush=True)
    if any(v > 1e-9 for k, v in ctrl.items() if k.endswith("max_abs")):
        raise SystemExit("[now-mm] checks of the residuals NOT passed")


def tex() -> None:
    R = json.loads((OUT / "results.json").read_text())
    d = R["diretta"]["NoW metrical"]["mdae"]
    L = ["% Generated automatically (POST HOC, descriptive); do not edit by hand.",
         "% tab:capabilities, row NoW (metrical), column Error mm: median |d - FR| on Ava-256, protocol of tab:mm.",
         "% DIRECT reading (NoW metrical in mm, no constant). The reading homogeneous with the calibrated rows (x alpha on the",
         "% synthetic held-out set, as c and k) cannot be computed: NoW metrical is not saved on those pairs (results.json).",
         f"% 95% CI: {d['valore']:.2f} [{d['lo']:.2f}, {d['hi']:.2f}]",
         f"{d['valore']:.2f}"]
    (OUT / "now_error_cell.tex").write_text("\n".join(L) + "\n")
    c, h = R["controlli"], R["diretta_x_alpha"]["held_out"]

    def f(r, k="valore"):
        return f"{r[k]:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"
    M = ["# NoW metrical in mm on Ava-256 (tab:capabilities)", "",
         f"**POST HOC / descriptive.** Date {c['stamp']['data']}, code commit {c['stamp']['commit']}. Generated by "
         "`now_mm.py` (definitions in the docstring), numbers in `results.json`. Protocol of tab:mm: "
         f"{c['n_righe']} no-crop rows, {c['n_soggetti']} subjects, {c['replicates']} replicates per subject (seed {c['seme']}), "
         "95% percentile CI.", "",
         "| method | reading | MdAE mm | bias mm | MdRE % | CCC | median d/FR |", "|---|---|---|---|---|---|---|"]
    for m in ("NoW metrical", "FORMA-Open"):
        r = R["diretta"][m]
        M.append(f"| {m} | {'direct' if m != 'FORMA-Open' else 'd_F, cal. c'} | {f(r['mdae'])} | {f(r['bias_med'])} | "
                 f"{f(r['mdre_pct'])} | {f(r['ccc'])} | {f(r['ratio_med'])} |")
    M.append("| NoW metrical | direct x alpha | cannot be computed | | | | |")
    M += ["", "Paired difference FORMA-Open - NoW metrical (direct), same replicates:", ""]
    M += [f"- {k}: {v['delta']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]" for k, v in
          R["diretta"]["appaiata_Open_meno_NoW"].items()]
    k = h["cost"]
    M += ["", f"Reading x alpha: NoW metrical not saved on the {h['n_coppie']:,} held-out pairs ({h['n_mesh']} meshes, "
          f"domains {', '.join(h['domains'])}; saved files: {h['file_salvati']}). Cost estimated from the Ava timings "
          f"({k['fonte_tempi']}): {k['coppie_ordered']:,} ordered pairs x {k['s_per_ordered_pair_ava']['mean']:.3f} s = "
          f"{k['ore_core_media']:.0f} core-hours (with the median {k['ore_core_mediana']:.0f}).", "",
          f"Checks: FORMA-Open against fits/agreement.csv max {c['open_vs_fits_agreement_max_abs']:.1e}, digits "
          f"{c['open_cifre_ricalcolate']} = tab:mm {c['open_cifre_equal']}; NoW d/FR against mm_agreement/agreement.csv max "
          f"{c['now_ratio_med_vs_mm_agreement_max_abs']:.1e}."]
    if "residui" in R:
        Q, rc = R["residui"]["methods"], R["residui"]["controlli"]
        T = ["% Generated automatically (POST HOC, descriptive); do not edit by hand.",
             "% Ava-256 (descr.), no-crop rows, 200 subjects, 1000 replicates per subject, 95% percentile CI; direct reading.",
             "% Columns of supp:tab:compmech: method & reading & constant & FR Spearman & |d-FR| mm & bias mm & CCC."]
        T += [f"  {Q[m]['riga_tex']}" + ("" if Q[m]["copertura"] == 1 else f"  % {Q[m]['n_righe']} rows")
              for m in ("NoW metrical", "ULRSSM, pairwise map")]
        (OUT / "rows.tex").write_text("\n".join(T) + "\n")
        M += ["", "## Registration residuals in mm (direct reading, request of 4/11)", "",
              f"No-crop rows {rc['n_righe_nocrop']}, seed {rc['seme']}, {rc['replicates']} replicates; code commit "
              f"{rc['stamp']['commit']}. Rows in `rows.tex`.", "",
              "| method | rows (coverage) | FR Spearman | MdAE mm | bias mm | MdRE % | CCC | median d/FR |",
              "|---|---|---|---|---|---|---|---|"]
        for m, r in Q.items():
            M.append(f"| {m} | {r['n_righe']} ({100 * r['copertura']:.2f}%) | {f(r['spearman_fr'])} | {f(r['mdae'])} | "
                     f"{f(r['bias_med'])} | {f(r['mdre_pct'])} | {f(r['ccc'])} | {f(r['ratio_med'])} |")
        M += ["", "Checks: " + "; ".join(f"{k} {v}" for k, v in rc.items() if k not in ("stamp", "secondi")) + "."]
    (OUT / "results.md").write_text("\n".join(M) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("run", "resid", "tex"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.stage == "run":
        run()
    if a.stage == "resid":
        resid(a.workers)
    tex()


if __name__ == "__main__":
    main()

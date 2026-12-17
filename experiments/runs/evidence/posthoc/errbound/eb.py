#!/usr/bin/env python3
"""Per-pair error bound of the composition (POST HOC, DESCRIPTIVE; request of the authors of 4/11/2026).

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/errbound/eb.py run    (eb.sbatch; READS THE Ava-256 GT)
    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/errbound/eb.py tex    (table.tex from results.json)

With d = sqrt((S^_i - S^_j)^2 + S^_i S^_j x^2), x = k d^_P (FORMA: c d_P, S^ = e^s) and FR' = FR without translation,
FR'^2 = (S_i - S_j)^2 + S_i S_j SR^2 (supp:sec:definitions), if x <= 1 and SR <= 1:
    |d - FR'| <= B' = |S^_i - S_i| + |S^_j - S_j| + (2/sqrt 3) min(S^_i, S^_j) |x - SR|.
(d/dx of sqrt((a-b)^2 + a b x^2) <= min(a, b) / sqrt(1 - x^2/4) <= (2/sqrt 3) min(a, b) for x <= 1; at fixed S the
reading is |S_i u - S_j v| with |u| = |v| = 1, |u - v| = SR, 1-Lipschitz in each size.) The bound holds by
construction where the conditions hold (any estimator): no count of violations, only a sanity assert;
the information is in the tightness (median of |d - FR'| / B') and in the shares of the terms. The constant 2/sqrt 3 is
conservative: the effective one on the pairs is 1 / sqrt(1 - x_max^2 / 4), x_max = max(x, SR) (``costante_effettiva``).
Descriptive (NOT a bound): size term replaced by |(S^_i - S^_j) - (S_i - S_j)|.
The previous version (B with |mu_i - mu_j| derived from FR, tautological) stays in results.json as ``superseded``.

Methods (no-crop rows of ``ma.load('ava256')``, 398,000 pairs, per-subject replicates of tab:mm), no new computation:
  * FORMA-Open: columns ``massive_open|Sa/Sb/shape/form_cal`` of ``ma.ava_view`` (saved embeddings), x = c d_P;
  * FORMA-DGCNN-Open s1234: embeddings of ``ava_embed.OUT_OPEN/dgcnnopen_s1234``, c = c_median of ``calib_e230.json``,
    ``fact_paired.distances`` as ``dg_ma.ava_view``;
  * composed GNM and FLAME fits (canonical reading): ``ma_fits.canonical`` on the saved vb_beta, S^ = canonical centroid size,
    x = k_can d_P (``fits/k.json``), as ``composition_mech/cm.py``;
  * composed rigid ICP: arguments of ``ma.comp_rows`` (S^ = estimated centroid size of the whole mesh, x = k d_cs / CS_ref,
    k = 1.708), captured as in cm.py.
Gate (before every new number): MdAE [CI] of every d against the source (agreement.csv) <= 1e-9 and d rebuilt from
S^, x equal to the column. Output: ``results.json`` here.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[4]
EV = REPO / "experiments/runs/evidence"
for _p in ("experiments/mm_agreement", "experiments/runs/evidence/posthoc/composition_mech", "experiments/point_variants/dgcnn"):
    sys.path.insert(0, str(REPO / _p))
TOL = 1e-9
C23 = 2 / np.sqrt(3)
# method -> (label, source of the reproduction MdAE, filter, value printed in the draft)
SRC = {"open": ("FORMA-Open", EV / "posthoc/mm_agreement/agreement.csv",
                {"colonna": "massive_open|form_cal", "righe": "nocrop"}, 0.86),
       "dgcnn_open": ("FORMA-DGCNN-Open", EV / "dgcnn_open/mm/s1234/agreement.csv",
                      {"colonna": "dgcnnopen_s1234|form_cal", "righe": "nocrop"}, 1.08),
       "gnm": ("GNM fit", EV / "posthoc/mm_agreement/fits/agreement.csv", {"colonna": "gnm|canonica|comp"}, 1.11),
       "flame2023": ("FLAME fit", EV / "posthoc/mm_agreement/fits/agreement.csv", {"colonna": "flame2023|canonica|comp"}, 1.16),
       "icp": ("Rigid ICP", EV / "posthoc/composition_mech/agreement.csv", {"colonna": "icp|composta"}, 0.82)}


ICP_NOTA = ("composed rigid ICP: S^ is the centroid size of the whole input mesh, not of the FR region, so the "
            "premise of compmech (S^ estimates S) does not hold and B' mainly measures the difference between the two definitions of size")


def terms(Sh_i, Sh_j, x, S_i, S_j, sr) -> dict:
    """The terms of B' per pair (mm) and the descriptive term of the size difference."""
    return {"taglia": np.abs(Sh_i - S_i) + np.abs(Sh_j - S_j),
            "forma": C23 * np.minimum(Sh_i, Sh_j) * np.abs(x - sr),
            "taglia_diff": np.abs((Sh_i - Sh_j) - (S_i - S_j))}


def selftest() -> None:
    """The bound on synthetic configurations (weights, fixed frame), against FR' computed from the pre-shapes; x and S^ perturbed."""
    rng = np.random.default_rng(0)
    w = rng.random(200)
    w /= w.sum()
    n_ok = 0
    for _ in range(2000):
        base = rng.normal(size=(200, 3)) * 30
        a = [base + rng.normal(size=(200, 3)) * rng.uniform(0.5, 8) + rng.normal(size=3) * 2 for _ in range(2)]
        mu = [w @ q for q in a]
        S = [np.sqrt(w @ ((q - m) ** 2).sum(1)) for q, m in zip(a, mu)]
        z = [(q - m) / s for q, m, s in zip(a, mu, S)]
        fr1 = np.sqrt(w @ ((S[0] * z[0] - S[1] * z[1]) ** 2).sum(1))       # FR without translation, from the pre-shapes
        sr = np.sqrt(w @ ((z[0] - z[1]) ** 2).sum(1))
        assert abs(fr1 ** 2 - (S[0] - S[1]) ** 2 - S[0] * S[1] * sr ** 2) < 1e-6 * fr1 ** 2
        x = min(1.0, sr * rng.uniform(0.2, 2.0))
        Sh = [s * rng.uniform(0.85, 1.2) for s in S]
        if sr > 1:
            continue
        d = np.sqrt((Sh[0] - Sh[1]) ** 2 + Sh[0] * Sh[1] * x ** 2)
        T = terms(Sh[0], Sh[1], x, S[0], S[1], sr)
        assert abs(d - fr1) <= T["taglia"] + T["forma"] + 1e-9, (d, fr1, T)
        n_ok += 1
    # the constant 2/sqrt 3 is attained: a = 1, b = 2, x = 1 (t = 2 / (2 - x^2))
    f = lambda x: np.sqrt(1 + 2 * x ** 2)
    assert abs((f(1 + 1e-7) - f(1 - 1e-7)) / 2e-7 - C23) < 1e-6
    print(f"[eb] selftest ok ({n_ok} synthetic pairs)", flush=True)


def load_methods(X: dict, ns: dict, rows: np.ndarray, cap: dict) -> dict:
    """method -> (d, S^_i, S^_j, x, constant) on the rows."""
    import ma_fits as mf
    import bp_paired_e2 as bpe2
    import cgt
    import ava_embed as ae
    import conf_eval as ce                                 # on sys.path from ma.ava_view
    ia, ib = X["ia"][rows], X["ib"][rows]
    out = {}
    p = "massive_open"
    c = X["ctrl"][f"{p}|c"]
    out["open"] = (X["cols"][f"{p}|form_cal"][rows], X["cols"][f"{p}|Sa"][rows], X["cols"][f"{p}|Sb"][rows],
                   c * X["cols"][f"{p}|shape"][rows], c)
    # DGCNN-Open s1234, as dg_ma.ava_view
    e = json.loads((ae.OUT_OPEN / "dgcnnopen_s1234" / "embed.json").read_text())
    Z, ck = ce.embeddings(Path(e["npz"]), SimpleNamespace(keys=X["keys"]))
    cal = json.loads(ae.calib_path(1234, True).read_text())
    if Path(ck).resolve() != Path(cal["checkpoint"]).resolve():
        raise SystemExit(f"dgcnnopen_s1234: embeddings with checkpoint {ck}, calibration of {cal['checkpoint']}")
    c = float(cal["c_median"])
    o = ns["fp"].distances(Z, X["ia"], X["ib"], ck, (c, c))
    out["dgcnn_open"] = (o["form_cal"][rows], o["Sa"][rows], o["Sb"][rows], c * o["shape"][rows], c)
    # composed fits, canonical reading (as cm.py)
    cn = cgt.Canon()
    Kc = {m: v["k_canonica"] for m, v in json.loads((mf.OUT / "k.json").read_text()).items() if m in mf.FITS}
    for m in mf.FITS:
        fmod, ctx = mf.full_model(m), bpe2.fit_context(X["bp_view"], m)
        can = mf.canonical(cn, fmod, mf.betas(X["bp_view"], m, X["keys"]), ctx["used"], Kc[m])
        out[m] = (can["comp"][ia, ib], can["S"][ia], can["S"][ib], Kc[m] * can["dp"][ia, ib], Kc[m])
    # composed rigid ICP: arguments of ma.comp_rows with k = icp_cs
    k = ns["fp"].calibration_bl()["icp_cs"]
    Sa, Sb, dcs, _, cs_ref = cap[float(k)]
    out["icp"] = (X["cols"]["comp_est"][rows], np.asarray(Sa)[rows], np.asarray(Sb)[rows],
                  k * np.asarray(dcs, np.float64)[rows] / cs_ref, float(k))
    return out


def run() -> None:
    import pandas as pd
    import ma
    import cm
    selftest()
    ma.selftest()
    t0 = time.time()
    cap, _cr = {}, ma.comp_rows

    def comp_rows(Sa, Sb, dcs, k, cs_ref):
        cap.setdefault(float(k), (Sa, Sb, dcs, k, cs_ref))
        return _cr(Sa, Sb, dcs, k, cs_ref)

    ma.comp_rows = comp_rows
    ns = ma.setup()
    X = ma.load("ava256", ns)
    import conf_common as cc
    sj = json.loads(cc.rp(cc.load(ma.AVA_SPEC)["gt"]["sr"]).with_suffix(".json").read_text())
    if sj.get("gt") != "sr" or "Procrustes" not in sj.get("units", ""):
        raise SystemExit(f"GT SR di Ava: {sj}")
    rows = X["rows"]
    a, b, cnt = X["sa"][rows], X["sb"][rows], X["counts"]
    W = [c_[a] * c_[b] for c_ in cnt]
    y = X["gt"][rows]
    sr = X["gt_sr"][rows] * float(sj["dP_per_unit"])
    S = X["mesh"]["S_ref"]
    S_i, S_j = S[X["ia"][rows]], S[X["ib"][rows]]
    fr1 = np.sqrt((S_i - S_j) ** 2 + S_i * S_j * sr ** 2)            # FR' = FR without translation
    M = load_methods(X, ns, rows, cap)
    ctrl = {"stamp": ma.stamp(), "n_righe": int(len(rows)), "n_soggetti": X["n_subj"], "seme_replicates": X["seed"],
            "replicates": len(cnt) - 1, "FR1_su_FR_mediana": float(np.median(fr1 / y)),
            "FR1_oltre_FR": int((fr1 > y * (1 + 1e-6)).sum()), "secondi_caricamento": time.time() - t0}

    def wfrac(ind):
        return np.asarray([(w @ ind) / w.sum() for w in W])

    def rec(x):
        lo, hi = ma.ci(x)
        return {"valore": float(x[0]), "lo": lo, "hi": hi}

    # 0. reproduction gate, for all the methods before any new number
    R = {}
    for m, (lab, src, filt, printed) in SRC.items():
        d, Sh_i, Sh_j, x, k = M[m]
        if not all(np.isfinite(v).all() for v in (d, Sh_i, Sh_j, x)):
            raise SystemExit(f"{m}: non-finite values on the no-crop rows")
        V = ma.boot(ma.Pair(d, y), a, b, cnt)[:, ma.STATS.index("mdae")]
        q = pd.read_csv(src).query("dominio == 'ava256' and stat == 'mdae'")
        for col, val in filt.items():
            q = q[q[col] == val]
        if len(q) != 1:
            raise SystemExit(f"{m}: {len(q)} MdAE rows in {src}")
        q = q.iloc[0]
        dev = max(abs(V[0] - q["valore"]), abs(ma.ci(V)[0] - q["lo"]), abs(ma.ci(V)[1] - q["hi"]))
        rebuilt = float(np.abs(np.sqrt((Sh_i - Sh_j) ** 2 + Sh_i * Sh_j * x ** 2) - d).max())
        R[m] = {"label": lab, "costante": k, "mdae": rec(V), "fonte": str(src.relative_to(REPO)),
                "fonte_mdae": [float(q["valore"]), float(q["lo"]), float(q["hi"])], "scarto_vs_fonte": float(dev),
                "draft_tab": printed, "draft_arrotondato_ok": bool(f"{V[0]:.2f}" == f"{printed:.2f}"),
                "d_ricostruita_max_abs": rebuilt}
        print(f"[eb] reproduction {m}: MdAE {V[0]:.4f} [{ma.ci(V)[0]:.4f}, {ma.ci(V)[1]:.4f}], source difference {dev:.1e}, "
              f"draft {printed}, rebuilt d {rebuilt:.1e}", flush=True)
    bad = {m: r for m, r in R.items() if not (r["scarto_vs_fonte"] <= TOL and r["draft_arrotondato_ok"]
                                              and r["d_ricostruita_max_abs"] <= 1e-9)}
    if bad:
        (THIS / "results.json").write_text(json.dumps({"ctrl": ctrl, "reproduction": R, "esito": "REPRODUCTION FAILED"},
                                                      indent=1) + "\n")
        raise SystemExit(f"[eb] reproduction NOT passed: {list(bad)}; no new numbers")
    # 1-4 (B' and FR', without translation)
    out = {}
    for m, (d, Sh_i, Sh_j, x, k) in M.items():
        e = np.abs(d - fr1)
        T = terms(Sh_i, Sh_j, x, S_i, S_j, sr)
        B = T["taglia"] + T["forma"]
        B2 = T["taglia_diff"] + T["forma"]
        cond = (x <= 1) & (sr <= 1)
        # sanity: the bound holds by construction where the conditions hold; if it fails it is a bug
        assert (e[cond] <= B[cond] + 1e-9).all(), f"{m}: |d - FR'| > B' on {int((e[cond] > B[cond] + 1e-9).sum())} pairs"
        assert (B > 0).all() and (B2 > 0).all(), f"{m}: B' zero"
        xm = float(np.maximum(x, sr).max())
        r = {"quota_condizione": rec(wfrac(cond.astype(np.float64))), "n_fuori_condizione": int((~cond).sum()),
             "max_SR": float(sr.max()), "max_kdP": float(x.max()),
             "costante_effettiva": 1 / np.sqrt(1 - xm ** 2 / 4), "costante_usata": float(C23)}
        Bm = cm.boot_med(B, W)
        r["bound"] = {"mediana_B1": rec(Bm), "mediana_rapporto": rec(cm.boot_med(e / B, W)),
                      **{f"mediana_{n}": rec(cm.boot_med(T[n], W)) for n in ("taglia", "forma")}}
        for n in ("taglia", "forma"):
            r["bound"][f"quota_{n}"] = rec(cm.boot_med(T[n], W) / Bm)
        B2m = cm.boot_med(B2, W)
        r["descriptive_taglia_diff"] = {
            "note": "NOT a bound: size term replaced by |(S^_i - S^_j) - (S_i - S_j)|",
            "mediana_B1": rec(B2m), "mediana_rapporto": rec(cm.boot_med(e / B2, W)),
            "mediana_taglia_diff": rec(cm.boot_med(T["taglia_diff"], W)),
            "quota_taglia_diff": rec(cm.boot_med(T["taglia_diff"], W) / B2m),
            "mediana_forma": rec(cm.boot_med(T["forma"], W)),
            "quota_forma": rec(cm.boot_med(T["forma"], W) / B2m)}
        if m == "icp":
            r["note"] = ICP_NOTA
        out[m] = {**R[m], **r}
        print(f"[eb] {m}: {json.dumps(r, default=float)}", flush=True)
    old = json.loads((THIS / "results.json").read_text()) if (THIS / "results.json").exists() else {}
    sup = old.get("superseded") or ({
        "note": "previous version: B with |mu_i - mu_j| = sqrt(FR^2 - FR'^2) derived from FR; |d - FR| <= B holds by "
                "construction for any estimator (tautology), replaced by B' against FR'",
        "methods": {m: {n: v[n] for n in ("bound", "descriptive_taglia_diff") if n in v}
                   for m, v in old["methods"].items()}} if "methods" in old else None)
    res = {"label": "POST HOC, DESCRIPTIVE", "ctrl": {**ctrl, "secondi": time.time() - t0},
           "definizioni": __doc__, "esito": "OK", "note_icp": ICP_NOTA,
           "note_costante": "2/sqrt 3 is conservative: with x_max = max(k d^_P, SR) <= 0.28 the effective constant "
                            "1 / sqrt(1 - x_max^2 / 4) is ~1.01 (costante_effettiva per method)",
           "methods": out, "superseded": sup}
    (THIS / "results.json").write_text(json.dumps(res, indent=1, default=float) + "\n")


def tex() -> None:
    res = json.loads((THIS / "results.json").read_text())
    if res["esito"] != "OK":
        raise SystemExit(f"results.json: {res['esito']}")

    def ci(r, d=2, pct=False):
        f = (lambda v: f"{100 * v:.0f}") if pct else (lambda v: f"{v:.{d}f}")
        return f"\\ci{{{f(r['valore'])}}}{{{f(r['lo'])}}}{{{f(r['hi'])}}}"

    lab = {"open": "\\ours{Open}", "dgcnn_open": "\\ours{DGCNN-Open}", "gnm": "GNM fit$^\\dagger$",
           "flame2023": "FLAME fit$^\\dagger$", "icp": "Rigid ICP"}
    xm = max(max(r["max_kdP"], r["max_SR"]) for r in res["methods"].values())
    ce = max(r["costante_effettiva"] for r in res["methods"].values())
    L = ["\\begin{table*}[t]", "  \\centering", "  \\scriptsize",
         "  \\caption{\\textbf{Per-pair error bound of the composition} (Ava-256, 200 subjects, 398{,}000 pairs; post hoc, "
         "descriptive). $\\mathrm{FR}'_{ij}=\\sqrt{(S_i-S_j)^2+S_iS_j\\,\\mathrm{SR}_{ij}^2}$ is FR without its "
         "translational term, and $B'=|\\hat S_i-S_i|+|\\hat S_j-S_j|+\\tfrac{2}{\\sqrt3}\\min(\\hat S_i,\\hat S_j)\\,"
         "|k\\hat d_P-\\mathrm{SR}|$ bounds $|d-\\mathrm{FR}'|$ when $k\\hat d_P\\leq1$ and SR $\\leq1$ "
         "(Eq.~\\ref{eq:errbound}); for FORMA, $\\hat S=e^{s}$ and $k\\hat d_P=c\\,d_P$. The bound holds by construction "
         "for any estimator where the conditions hold; the information is in its tightness and in the shares of its "
         "terms. Top: share of pairs satisfying the conditions, median of $B'$, median of $|d-\\mathrm{FR}'|/B'$, and "
         "median of each term with its share of the median of $B'$ (medians do not add). Bottom (descriptive, not a "
         "bound): the size term replaced by $|(\\hat S_i-\\hat S_j)-(S_i-S_j)|$. For rigid ICP, $\\hat S$ is the "
         "centroid size of the whole input mesh rather than of the FR region, so the premise that $\\hat S$ estimates $S$ "
         "does not hold and $B'$ mainly measures the difference between the two definitions of size. The constant "
         f"$2/\\sqrt3$ is conservative: with $k\\hat d_P$ and SR at most {xm:.2f}, the effective constant is "
         f"{ce:.2f}. 95\\% subject-bootstrap intervals.}}",
         "  \\label{supp:tab:errbound}", "  \\setlength{\\tabcolsep}{3pt}",
         "  \\begin{tabular*}{\\textwidth}{@{}l@{\\extracolsep{\\fill}}ccccc@{}}", "  \\toprule",
         "  Method & Conditions (\\%) & $B'$, mm & $|d-\\mathrm{FR}'|/B'$ & Size $i{+}j$, mm (share) & "
         "Shape, mm (share) \\\\", "  \\midrule"]
    for m, r in res["methods"].items():
        q = r["bound"]
        L.append(f"  {lab[m]} & {ci(r['quota_condizione'], pct=True)} & {ci(q['mediana_B1'])} & "
                 f"{ci(q['mediana_rapporto'])} & " + " & ".join(
                     f"{q[f'mediana_{n}']['valore']:.2f} ({100 * q[f'quota_{n}']['valore']:.0f}\\%)"
                     for n in ("taglia", "forma")) + " \\\\")
    L += ["  \\bottomrule", "  \\end{tabular*}", "", "  \\vspace{4pt}",
          "  \\begin{tabular*}{\\textwidth}{@{}l@{\\extracolsep{\\fill}}cccc@{}}", "  \\toprule",
          "  Method (not a bound) & Median, mm & Median ratio & Size difference, mm (share) & Shape, mm (share) \\\\",
          "  \\midrule"]
    for m, r in res["methods"].items():
        q = r["descriptive_taglia_diff"]
        L.append(f"  {lab[m]} & {ci(q['mediana_B1'])} & {ci(q['mediana_rapporto'])} & " + " & ".join(
            f"{q[f'mediana_{n}']['valore']:.2f} ({100 * q[f'quota_{n}']['valore']:.0f}\\%)"
            for n in ("taglia_diff", "forma")) + " \\\\")
    L += ["  \\bottomrule", "  \\end{tabular*}", "\\end{table*}"]
    (THIS / "table.tex").write_text("\n".join(L) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("run", "tex", "selftest"))
    a = p.parse_args()
    if a.stage == "selftest":
        selftest()
        return
    if a.stage == "run":
        run()
    tex()


if __name__ == "__main__":
    main()

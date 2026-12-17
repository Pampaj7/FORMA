#!/usr/bin/env python3
"""Verdict of FORMA-DGCNN-Open against FORMA-DN-Open on Ava-256 (``experiments/massive/PREREG_dgcnn_open_ava.md`` sec. 4 and
amendments of 29/10/2026), written BEFORE the results: only reads the outputs of ``dg_ava.py --open`` (delta
Spearman FR, d_F cal.; replicates in ``replicates_delta.npz``) and ``dg_ma.py --set open`` (delta MdAE of d_F cal. against FR,
``deltas_models_ava.csv``; replicates in ``replicates_delta_mdae.npz``), same rows and replicates.

Rule: lines 53-55 of the PREREG, literally (``verdict``), thresholds 0.05 (Spearman FR) and 0.15 mm (MdAE) of lines
49-50, 95% percentile CI (1,000 replicates per subject):
  53 equivalent ("pari"): 95% CI entirely inside [-threshold, +threshold];
  54 inconclusive: point estimate within the threshold but wider CI;
  55 different ("diverso"): point estimate outside the threshold.
Overall (line 57): equivalent if both equivalent, different if at least one different, otherwise inconclusive. Edge case
(amendment <commit>, narrowed by the following amendment): estimate outside its own CI = flag ``stima_fuori_ic_*``
in the csv, in the .md and in the facts, no stop; the equivalence (equivalent / not) is decided by the CI (line 53, evaluated
first), and if not equivalent lines 54-55 apply as they are. STOP (no verdict, the authors decide) only for
computation errors: non-finite delta or CI, replicates different from 1,000 (length or non-finite replicates), csv inconsistent
with the saved replicates. The VERDICT is that of seed 1234; seed 2345 (if present) is
reported with the same two deltas, outside the verdict (sec. 5).

    experiments/run.sh experiments/point_variants/dgcnn/open_verdict.py --seeds 1234        (open_mm.sbatch)

Outputs in ``<OPEN_BASE>/verdict/<seeds>.csv``, ``.md`` and ``<seeds>_replicates.npz`` (the 1 + 1,000 replicates of every delta,
index 0 = estimate); only the paths on screen.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS))
import ava_embed as ae  # noqa: E402

THR = {"spearman": 0.05, "mdae": 0.15}
PRIMARY = 1234
N_BOOT = 1000                            # per-subject replicates of the PREREG (sec. 3)


def verdict(d: float, lo: float, hi: float, thr: float) -> str:
    """Lines 53-55 of the PREREG, in order: line 53 (CI only) decides the equivalence also in the edge case."""
    if -thr <= lo and hi <= thr:                 # 53 equivalent: 95% CI entirely inside [-threshold, +threshold]
        return "pari"
    if abs(d) <= thr:                            # 54 inconclusive: point estimate within the threshold but wider CI
        return "inconclusive"
    return "diverso"                             # 55 different: point estimate outside the threshold


def check(name: str, x: np.ndarray, d: float, lo: float, hi: float) -> bool:
    """Computation errors = STOP; returns the flag estimate outside the CI (stops nothing)."""
    stop = f"STOP {name}: %s; no verdict given, the authors decide"
    if not all(math.isfinite(v) for v in (d, lo, hi)):
        raise SystemExit(stop % f"non-finite delta or CI ({d}, {lo}, {hi})")
    if len(x) != 1 + N_BOOT or not np.isfinite(x).all():
        raise SystemExit(stop % f"{len(x) - 1} replicates, {int(np.isfinite(x[1:]).sum())} finite, instead of {N_BOOT}")
    if not np.allclose((x[0], *np.percentile(x[1:], [2.5, 97.5])), (d, lo, hi), rtol=0, atol=1e-12):
        raise SystemExit(stop % "csv inconsistent with the saved replicates")
    return not lo <= d <= hi


def selftest() -> None:
    # the three outcomes of lines 53-55
    assert (verdict(0.01, -0.04, 0.04, 0.05), verdict(0.01, -0.06, 0.08, 0.05), verdict(-0.07, -0.09, -0.01, 0.05)) == \
        ("pari", "inconclusive", "diverso")
    rng = np.random.default_rng(0)
    x = np.concatenate([[0.0], rng.normal(0.01, 0.01, N_BOOT)])
    lo, hi = np.percentile(x[1:], [2.5, 97.5])
    assert check("ok", x, x[0], lo, hi) is False
    # edge case, estimate outside its own CI: flag, no stop; equivalence from the CI (line 53), then lines 54-55
    y = x.copy()
    y[0] = hi + 0.5
    assert check("fuori", y, y[0], lo, hi) is True and verdict(y[0], lo, hi, 0.05) == "pari"
    assert verdict(0.03, 0.04, 0.2, 0.05) == "inconclusive" and verdict(0.3, 0.04, 0.2, 0.05) == "diverso"
    bad = [(x, float("nan"), lo, hi), (x, x[0], float("nan"), hi), (x[:-1], x[0], lo, hi),
           (np.where(np.arange(len(x)) == 5, np.nan, x), x[0], lo, hi), (x, x[0] + 1e-6, lo, hi)]
    for args in bad:
        try:
            check("prova", *args)
        except SystemExit as e:
            assert str(e).startswith("STOP prova"), e
        else:
            raise AssertionError("check does not stop on a computation error")


def one(path: Path, **key) -> dict:
    with open(path, newline="") as f:
        hit = [r for r in csv.DictReader(f) if all(r[k] == v for k, v in key.items())]
    if len(hit) != 1:
        raise SystemExit(f"{path}: {len(hit)} rows for {key}")
    return hit[0]


def rel(p: Path) -> str:
    return str(p.relative_to(ae.REPO)) if p.is_relative_to(ae.REPO) else str(p)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seeds", default=str(PRIMARY))
    a = p.parse_args()
    selftest()
    seeds = [int(s) for s in a.seeds.split(",")]
    if PRIMARY not in seeds:
        raise SystemExit(f"the verdict is that of seed {PRIMARY}")
    tag = ae.seeds_tag(seeds)
    sp_csv = ae.OPEN_BASE / "ava" / tag / "deltas.csv"
    mm_csv = ae.OPEN_BASE / "mm" / tag / "deltas_models_ava.csv"
    nb = json.loads((ae.OPEN_BASE / "ava" / tag / "controls.json").read_text())["n_boot"]
    if nb != N_BOOT:
        raise SystemExit(f"STOP: dg_ava with {nb} replicates instead of {N_BOOT}; no verdict given, the authors decide")
    Rs = np.load(ae.OPEN_BASE / "ava" / tag / "replicates_delta.npz")
    Rm = np.load(ae.OPEN_BASE / "mm" / tag / "replicates_delta_mdae.npz")
    rows, reps = [], {}
    for s in seeds:
        col = ae.column(s, True)
        r = one(sp_csv, gt="fr", colonna_a=f"{col}|form_cal", colonna_b="massive_open|form_cal")
        m = one(mm_csv, a=col, b="massive_open", stat="mdae")
        ds = (float(r["delta"]), float(r["ic_lo"]), float(r["ic_hi"]))
        dm = (float(m["delta"]), float(m["lo"]), float(m["hi"]))
        xs, xm = Rs[f"fr|{col}|form_cal|massive_open|form_cal"], Rm[f"{col}|massive_open"]
        fs, fm = check(f"s{s} delta Spearman FR", xs, *ds), check(f"s{s} delta MdAE", xm, *dm)
        reps[f"s{s}|delta_spearman_fr"], reps[f"s{s}|delta_mdae_mm"] = xs, xm
        vs, vm = verdict(*ds, THR["spearman"]), verdict(*dm, THR["mdae"])
        tot = "pari" if vs == vm == "pari" else "diverso" if "diverso" in (vs, vm) else "inconclusive"
        rows.append({"seme": s, "ruolo": "primary (verdict)" if s == PRIMARY else "variability (outside the verdict)",
                     "delta_spearman_fr": ds[0], "lo_spearman": ds[1], "hi_spearman": ds[2], "esito_spearman": vs,
                     "stima_fuori_ic_spearman": fs,
                     "delta_mdae_mm": dm[0], "lo_mdae": dm[1], "hi_mdae": dm[2], "esito_mdae": vm,
                     "stima_fuori_ic_mdae": fm, "complessivo": tot, "n_replicates": N_BOOT,
                     "fonte_spearman": rel(sp_csv), "fonte_mdae": rel(mm_csv)})
    out = ae.OPEN_BASE / "verdict"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{tag}_replicates.npz", **reps)
    with open(out / f"{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    flag = lambda x: " (estimate outside the CI)" if x else ""  # noqa: E731
    L = ["# FORMA-DGCNN-Open - FORMA-DN-Open on Ava-256 (PREREG_dgcnn_open_ava.md sec. 4 and amendments of 29/10)", "",
         "Deltas paired replicate by replicate [95% percentile CI, 1,000 replicates per subject]; thresholds |delta Spearman FR| "
         "<= 0.05 and |delta MdAE| <= 0.15 mm. Lines 53-55: equivalent = 95% CI entirely inside the thresholds; inconclusive = estimate "
         "within the threshold but wider CI; different = estimate outside the threshold. Estimate outside its own CI: flagged, "
         "the equivalence is decided by the CI (line 53), then lines 54-55. "
         f"Verdict: seed {PRIMARY}; the other seeds outside. "
         f"Replicates in `{tag}_replicates.npz`.", "",
         "| seed | role | delta Spearman FR | outcome | delta MdAE mm | outcome | overall |", "|---|---|---|---|---|---|---|"]
    L += [f"| {r['seme']} | {r['ruolo']} | {r['delta_spearman_fr']:+.3f} [{r['lo_spearman']:+.3f}, {r['hi_spearman']:+.3f}]"
          f"{flag(r['stima_fuori_ic_spearman'])} | {r['esito_spearman']} | {r['delta_mdae_mm']:+.3f} [{r['lo_mdae']:+.3f}, "
          f"{r['hi_mdae']:+.3f}]{flag(r['stima_fuori_ic_mdae'])} | {r['esito_mdae']} | **{r['complessivo']}** |" for r in rows]
    (out / f"{tag}.md").write_text("\n".join(L) + "\n")
    print(f"[open-verdict] wrote {out / tag}.csv, .md e _replicates.npz", flush=True)


if __name__ == "__main__":
    main()

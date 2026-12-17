#!/usr/bin/env python3
"""supp:tab:transfer_sensitivity (without exclusions, common region, unseen connectivities): rows FORMA-DGCNN
(Compact recipe, mean of the 3 seeds) and FORMA-DGCNN-Open (POST HOC / descriptive). Only embeddings already saved.

    v3_work/unified_gt/run.sh -u experiments/runs/evidence/posthoc/supp_fill/transfer_sensitivity/ts_fill.py eval --source hifi3d --workers 32   (READS THE GT)
    ... report                    checks, results.json, rows.tex, design notes (not included) (only the csv/npz of eval)

``eval``: ``gf_ct.setup`` (posthoc/gapfill/xtemplate, unchanged: instrumented ct_eval, cache of ct_cpu.py) with the
four encoders of the paper read in the same run (``gf_ct.PAPER`` = Compact s1/s2, Full, Open: reproduction
check), ``ct_eval.evaluate(..., exclusions=False)`` as the rows of the paper. Delta = ``cross_unseen:m`` -
``same_transfer_unseen:m``, FR, d_F cal., replicates per identity of the benchmark. DGCNN: connectivities unseen
by the Compact recipe (bfm, ict, gnm seen); DGCNN-Open: ``dgcnnopenown_s*`` on the connectivities unseen by the
Open recipe (flame2023, gnm, ict seen; in the table, as the Open row) and ``dgcnnopen_s*`` on the pairs of
FORMA-Compact s1 ($^\\ast$, as supp:tab:xtemplate; comment only). Mean of the seeds:
replicate by replicate, 95% percentile CI of the mean (``xd.ci``).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[5]
EV = REPO / "experiments/runs/evidence"
TEX = REPO / "paper/main_paper_20261118.tex"
sys.path.insert(0, str(EV / "posthoc/gapfill/xtemplate"))
import gf_ct  # noqa: E402

xd = gf_ct.xd
LABEL = "POST HOC / descriptive"
SRC = ("hifi3d", "facescape", "faceverse")
PAPER_ROWS = {r"\ours{Compact} s1": "compact_s1234", r"\ours{Compact} s2": "compact_s2345",
              r"\ours{Full} (in-domain)": "full", r"\ours{Open}": "open"}
DGC = [f"bbc_factorizeddgcnnpurenative_s{s}" for s in (1234, 2345, 3456)]
DGO, DGOWN = ["dgcnnopen_s1234", "dgcnnopen_s2345"], ["dgcnnopenown_s1234", "dgcnnopenown_s2345"]
TOL = 1e-12


def evaluate(source: str, workers: int) -> None:
    import pandas as pd
    gf_ct.PAPER = gf_ct.ENC_PAPER                  # the four rows of the paper recomputed in the same run
    E, C, enc = gf_ct.setup()
    t0 = time.time()
    r = E.evaluate(source, "common", False, workers)
    V, keys, cols = r["reps"]["V"], r["reps"]["keys"], r["reps"]["cols"]
    reps = {m: V[:, keys.index(f"cross_unseen:{m}"), 0, cols.index(f"{m}|dF")] -
            V[:, keys.index(f"same_transfer_unseen:{m}"), 0, cols.index(f"{m}|dF")] for m in enc
            if f"{m}|dF" in cols and f"cross_unseen:{m}" in keys and f"same_transfer_unseen:{m}" in keys}   # missing: report fails
    out = THIS / "eval" / source
    out.mkdir(parents=True, exist_ok=True)
    for k in ("spearman", "deltas"):
        pd.DataFrame(r[k]).to_csv(out / f"{k}.csv", index=False)
    np.savez_compressed(out / "delta_replicas.npz", **reps)
    (out / "controls.json").write_text(json.dumps({"label": LABEL, "enc": list(enc), "seen": {m: sorted(C.K.SEEN[m])
                                                   for m in enc}, **{k: v for k, v in r["controls"].items()},
                                                   "seconds": time.time() - t0}, indent=1, default=str) + "\n")
    print(f"[sf-ts] eval {source}: {time.time() - t0:.0f}s", flush=True)


def printed() -> dict:
    """{label of the paper: [delta, lo, hi] x 3 sources} from the printed rows of supp:tab:transfer_sensitivity."""
    tex = TEX.read_text()
    blk = tex[tex.index("\\label{supp:tab:transfer_sensitivity}"):]
    blk = blk[blk.index("\\midrule"):blk.index("\\bottomrule")]
    out = {}
    for line in blk.splitlines():
        lab = line.split("&")[0].strip()
        if lab in PAPER_ROWS:
            out[lab] = [float(x) for t in re.findall(r"\\pd\{([^}]*)\}\{([^}]*)\}\{([^}]*)\}", line) for x in t]
    if set(out) != set(PAPER_ROWS):
        raise SystemExit(f"printed rows found: {sorted(out)}")
    return out


def report() -> None:
    import pandas as pd
    D = pd.concat([pd.read_csv(THIS / "eval" / s / "deltas.csv") for s in SRC])
    S = pd.concat([pd.read_csv(THIS / "eval" / s / "spearman.csv") for s in SRC])
    R = {s: np.load(THIS / "eval" / s / "delta_replicas.npz") for s in SRC}
    PD = pd.read_csv(EV / "cross_template/deltas.csv")
    kd, kv = ["source", "variant", "exclusions", "method", "gt", "set", "vs"], ["delta", "lo", "hi"]
    no3 = lambda D_: D_[~D_["set"].str.startswith("S3_")]  # noqa: E731  (S3 depends on the encoders of the run)
    J = no3(D).merge(no3(PD), on=kd, suffixes=("", "_p"))
    rep = {"deltas_vs_cross_template": {"rows": int(len(J)), "rows_paper_noexcl_common": int(
        len(no3(PD)[(PD["variant"] == "common") & ~PD["exclusions"].astype(bool)])), "max_abs": float(np.nanmax(np.abs(
            J[kv].to_numpy(float) - J[[f"{k}_p" for k in kv]].to_numpy(float))))}}

    def row(m: str) -> dict:
        """Per source: delta, CI, rho same/cross, n rows; replicates checked against deltas.csv."""
        o = {}
        for s in SRC:
            d = D[(D["source"] == s) & (D["method"] == f"{m}|dF") & (D["gt"] == "fr") &
                  (D["set"] == f"cross_unseen:{m}") & (D["vs"] == f"same_transfer_unseen:{m}")]
            if len(d) != 1:
                raise SystemExit(f"deltas {s} {m}: {len(d)}")
            d, x = d.iloc[0], R[s][m]
            if abs(x[0] - d["delta"]) > TOL or max(abs(a - b) for a, b in zip(xd.ci(x), (d["lo"], d["hi"]))) > TOL:
                raise SystemExit(f"replicates different from deltas.csv: {s} {m}")
            sp = {k: S[(S["source"] == s) & (S["method"] == f"{m}|dF") & (S["gt"] == "fr") &
                       (S["set"] == f"{k}:{m}")].iloc[0] for k in ("cross_unseen", "same_transfer_unseen")}
            o[s] = {"delta": float(d["delta"]), "lo": float(d["lo"]), "hi": float(d["hi"]),
                    "same": float(sp["same_transfer_unseen"]["rho"]), "cross": float(sp["cross_unseen"]["rho"]),
                    "n_same": int(sp["same_transfer_unseen"]["n_rows"]), "n_cross": int(sp["cross_unseen"]["n_rows"])}
        return o

    def mean(ms: list) -> dict:
        o = {}
        for s in SRC:
            x = np.mean([R[s][m] for m in ms], axis=0)
            lo, hi = xd.ci(x)
            o[s] = {"delta": float(x[0]), "lo": lo, "hi": hi}
        return o

    P = printed()
    got = {lab: sum(([row(m)[s][k] for k in kv] for s in SRC), []) for lab, m in PAPER_ROWS.items()}
    r3 = lambda xs: [float(f"{x:.3f}") + 0.0 for x in xs]  # noqa: E731  (rounding of the print)
    rep["printed"] = {lab: {"computed": r3(got[lab]), "printed": P[lab], "ok": r3(got[lab]) == P[lab]}
                      for lab in PAPER_ROWS}
    bad = [k for k, v in rep["printed"].items() if not v["ok"]] + \
        ([] if rep["deltas_vs_cross_template"]["max_abs"] <= 1e-9 else ["deltas_vs_cross_template"])
    rep["ok"] = not bad
    if bad:
        (THIS / "results.json").write_text(json.dumps({"reproduction": rep}, indent=1) + "\n")
        raise SystemExit(f"reproduction NOT passed: {bad}")
    per = {m: row(m) for m in (*DGC, *DGO, *DGOWN)}
    out = {"label": LABEL, "table": "supp:tab:transfer_sensitivity", "exclusions": False, "variant": "common",
           "ci_rule": "per seed: 95% percentile interval of the benchmark identity bootstrap (1,000 replicates); seed "
           "mean: mean of the seeds replicate by replicate, 95% percentile interval of the averaged replicates",
           "reproduction": rep, "per_seed": per,
           "mean": {"FORMA-DGCNN (3 seeds)": mean(DGC), "FORMA-DGCNN-Open (2 seeds, Compact pairs)": mean(DGO),
                    "FORMA-DGCNN-Open (2 seeds, unseen by Open)": mean(DGOWN)}}
    (THIS / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    pd_ = lambda c: " & ".join(f"\\pd{{{c[s]['delta']:+.3f}}}{{{c[s]['lo']:+.3f}}}{{{c[s]['hi']:+.3f}}}"  # noqa: E731
                               for s in SRC)
    M = out["mean"]
    L = ["% supp:tab:transfer_sensitivity (POST HOC, descriptive): after the row \\ours{Open}. Without exclusions, common",
         "% region, FR, d_F cal.; mean of the seeds replicate by replicate with the CI of the mean. Every model on its own",
         "% unseen connectivities (caption): DGCNN-Open as the Open row (flame2023, gnm, ict seen), 2 seeds.",
         f"\\ours{{DGCNN}} (3 seeds) & {pd_(M['FORMA-DGCNN (3 seeds)'])} \\\\",
         f"\\ours{{DGCNN-Open}} (2 seeds) & {pd_(M['FORMA-DGCNN-Open (2 seeds, unseen by Open)'])} \\\\",
         "% alternatives (not in the table): pairs of FORMA-Compact s1 ($^\\ast$, as supp:tab:xtemplate), 2 seeds; seed 1",
         f"% \\ours{{DGCNN-Open}} (2 seeds)$^\\ast$ & {pd_(M['FORMA-DGCNN-Open (2 seeds, Compact pairs)'])} \\\\",
         f"% \\ours{{DGCNN-Open}} s1$^\\ast$ & {pd_(per['dgcnnopen_s1234'])} \\\\",
         f"% \\ours{{DGCNN-Open}} s1 & {pd_(per['dgcnnopenown_s1234'])} \\\\",
         "% caption: DGCNN: Compact recipe with a DGCNN encoder, mean of three seeds; DGCNN-Open: Open recipe with a",
         "% DGCNN encoder, mean of two seeds; intervals of the mean."]
    (THIS / "rows.tex").write_text("\n".join(L) + "\n")
    print(json.dumps(rep, indent=1), flush=True)
    print((THIS / "rows.tex").read_text(), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("eval", "report"))
    p.add_argument("--source", choices=SRC)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    evaluate(a.source, a.workers) if a.step == "eval" else report()


if __name__ == "__main__":
    main()

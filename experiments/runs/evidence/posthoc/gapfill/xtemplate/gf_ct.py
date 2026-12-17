#!/usr/bin/env python3
"""Cross-template of FORMA-DGCNN (Compact recipe, 3 seeds) and FORMA-DGCNN-Open (seeds 1234, 2345) for App.
xtemplate_inv, xtemplate_strict, xtemplate_patch and rankstab_xt (full patch), with NoW metrical on the full patch
(POST HOC / descriptive). Only encoding of existing checkpoints; code of the benchmark imported and unchanged.

    v3_work/unified_gt/run.sh experiments/runs/evidence/posthoc/gapfill/xtemplate/gf_ct.py nowcheck --workers 16
    ... now --source hifi3d --workers 32      NoW metrical on the full patch (ct_pairs.py, output in rankstab_xt/now_pairs)
    ... eval --source hifi3d --variant common --workers 32     (READS THE GT)
    ... rs --workers 32                       rs.py xtemplate, full patch (rankstab_xt/rank_stability_full)
    ... report                                results.json, rows.tex of xtemplate/ and rankstab_xt/

Embeddings: DGCNN Compact from the cache of ``posthoc/dgcnn/ct`` (ct_cpu.py, native, common and full); DGCNN-Open common from
``posthoc/xdisc_dgcnn/ct``, full from ``ct_full/`` (ct_cpu.py unchanged, ``--variants full``). ``eval``: ``ct_eval``
instrumented as in ``xdisc_dgcnn.py`` (returns the replicates), with FORMA-Compact s1 and FORMA-Open of the paper in the
same run (reproduction check) and ENC = the four encoders of the paper + the DGCNN models, so S3 stays the set of the
paper (templates unseen by Compact, Full and Open; the DGCNN models add no seen template). DGCNN-Open enters twice:
``dgcnnopen_s*`` with the seen templates of Compact (pairs of FORMA-Compact) and ``dgcnnopenown_s*`` with those of Open
(gnm, ict, flame2023: connectivities unseen by Open), same distances. NoW on the full patch: ``ct_pairs.py`` with
``PAIR_DIR`` in ``rankstab_xt/now_pairs`` (the cache of the benchmark stays as it is); ``nowcheck`` recomputes 10 NoW rows
of the common support and compares them with the saved parts of the benchmark. Seed means: replicate by replicate.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
GF = THIS.parent
REPO = THIS.parents[5]
EV = REPO / "experiments/runs/evidence"
XD = EV / "posthoc/xdisc_dgcnn"
sys.path.insert(0, str(XD))
import xdisc_dgcnn as xd  # noqa: E402  (paths, ct_instrumented, rep_medians, ci)

LABEL = "POST HOC / descriptive"
RXT = GF / "rankstab_xt"
NOW_DIR = RXT / "now_pairs"
PAPER = ("compact_s1234", "open")                 # encoders of the paper read in the run (reproduction)
ENC_PAPER = ("compact_s1234", "compact_s2345", "full", "open")


def labels() -> tuple[dict, dict]:
    """({label: (calibration, function (source, variant) -> embeddings folder)}, {alias: label})."""
    labs = {}
    for lab, (cal, d) in xd.ct_labels("compact").items():
        labs[lab] = (cal, lambda s, v, d=d: d / s / "embeddings")
    for lab, (cal, d) in xd.ct_labels("open").items():
        seed = lab[-4:]
        labs[lab] = (cal, lambda s, v, d=d, seed=seed: (d if v == "common" else THIS / "ct_full" / f"s{seed}") / s / "embeddings")
    return labs, {lab.replace("dgcnnopen", "dgcnnopenown"): lab for lab in labs if lab.startswith("dgcnnopen")}


def load_now(source: str, variant: str, names: list, K) -> np.ndarray | None:
    p = NOW_DIR / f"{source}_{variant}_now.npz"
    if variant != "full" or not p.exists():
        return None
    with np.load(p) as z:
        pos = {str(s): k for k, s in enumerate(z["names"])}
        if not all(n in pos and str(z["hash"][pos[n]]) == K.mesh_hash(K.mesh_dir(source, variant) / f"{n}.npz")
                   for n in names):
            raise SystemExit(f"{p}: meshes missing or changed")
        ii = np.asarray([pos[n] for n in names])
        return z["D"][np.ix_(ii, ii)]


def setup():
    E = xd.ct_instrumented()
    import ct_ckpt as C
    C.K.threads1()
    orig, cal0 = E.readings, C.CE.calibrations
    labs, alias = labels()
    for lab in labs:
        C.K.SEEN[lab] = set(xd.SEEN_COMPACT)
    for a in alias:
        C.K.SEEN[a] = set(C.K.SEEN["open"])
    prs = {lab: C.patched_readings(lab) for lab in labs}
    enc = (*ENC_PAPER, *labs, *alias)

    def readings(source, variant, names):
        E.ENC = PAPER
        R, RO = orig(source, variant, names)
        for lab, (cal, d) in labs.items():
            C.CE.calibrations, C.CE.EMB_DIR = (lambda c=cal, k=lab: {k: c}), d(source, variant)
            r, _ = prs[lab](source, variant, names)
            R[f"{lab}|dP"], R[f"{lab}|dF"] = r[f"{lab}|dP"], r[f"{lab}|dF"]
        C.CE.calibrations = cal0
        for a, lab in alias.items():
            R[f"{a}|dP"], R[f"{a}|dF"] = R[f"{lab}|dP"], R[f"{lab}|dF"]
        now = load_now(source, variant, names, C.K)
        if now is not None:
            R["now"] = now
        E.ENC = enc
        return R, RO

    E.readings = readings
    E.ENC = enc
    return E, C, enc


def evaluate(source: str, variant: str, workers: int) -> None:
    import pandas as pd
    E, C, enc = setup()
    t0 = time.time()
    r = E.evaluate(source, variant, True, workers)
    V, keys, cols = r["reps"]["V"], r["reps"]["keys"], r["reps"]["cols"]
    reps = {}
    for m in enc:
        if f"{m}|dF" not in cols:
            continue
        c = cols.index(f"{m}|dF")
        for name, a, b in (("main", f"cross_unseen:{m}", f"same_transfer_unseen:{m}"),
                           ("S1", f"cross_unseen_transf:{m}", f"same_transfer_unseen:{m}"),
                           ("S3", "S3_cross", "S3_same_transfer")):
            if a in keys and b in keys:
                reps[f"{name}|{m}"] = V[:, keys.index(a), 0, c] - V[:, keys.index(b), 0, c]
    out = THIS / "eval" / f"{variant}_{source}"
    out.mkdir(parents=True, exist_ok=True)
    for k in ("spearman", "deltas", "invariance"):
        pd.DataFrame(r[k]).to_csv(out / f"{k}.csv", index=False)
    np.savez_compressed(out / "delta_replicas.npz", **reps)
    (out / "controls.json").write_text(json.dumps({"label": LABEL, "enc": list(enc), "seen": {m: sorted(C.K.SEEN[m])
                                                   for m in enc}, **{k: v for k, v in r["controls"].items()},
                                                   "seconds": time.time() - t0}, indent=1, default=str) + "\n")
    print(f"[gf-ct] eval {variant} {source}: {time.time() - t0:.0f}s", flush=True)


def rank_full(workers: int) -> None:
    E, C, enc = setup()
    import rs
    C.K.VARIANTS = ("full",)
    rs.OUT = RXT / "rank_stability_full"
    rs.xtemplate(workers)


def now_pairs(source: str, workers: int) -> None:
    import ct_pairs as P
    P.PAIR_DIR = NOW_DIR
    NOW_DIR.mkdir(parents=True, exist_ok=True)
    sys.argv = [sys.argv[0], "--source", source, "--variant", "full", "--method", "now", "--workers", str(workers)]
    P.main()


def nowcheck(workers: int) -> None:
    """10 NoW rows of the common support recomputed with ct_pairs._row_now against the saved parts of the benchmark."""
    import multiprocessing as mp
    import ct_pairs as P
    P.K.threads1()
    rep = {"label": LABEL}
    for source in xd.SOURCES:
        P._S.clear()
        P.prepare(source, "common", "now", 0)       # part_dir = that of the benchmark (PAIR_DIR unchanged): read only
        rows = list(range(0, len(P._S["names"]), len(P._S["names"]) // 10))[:10]
        with mp.get_context("fork").Pool(min(workers, len(rows))) as pool:
            new = pool.map(P._row_now, rows)
        d, mism = [], 0
        for a, r in zip(rows, new):
            with np.load(P._S["part_dir"] / f"A{a}.npz", allow_pickle=True) as z:
                old = z["row"]
            fo, fn = np.isfinite(old), np.isfinite(r["row"])
            mism += int((fo != fn).sum())
            d.append(float(np.abs(old[fo & fn] - r["row"][fo & fn]).max()))
        rep[source] = {"rows": rows, "max_abs_mm": max(d), "finite_mismatch": mism}
        print(f"[gf-ct] nowcheck {source}: {rep[source]}", flush=True)
    RXT.mkdir(parents=True, exist_ok=True)
    (RXT / "now_check.json").write_text(json.dumps(rep, indent=1) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("nowcheck", "now", "eval", "rs", "report"))
    p.add_argument("--source", choices=xd.SOURCES)
    p.add_argument("--variant", choices=("common", "full"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.step == "eval":
        evaluate(a.source, a.variant, a.workers)
    elif a.step == "now":
        now_pairs(a.source, a.workers)
    elif a.step == "nowcheck":
        nowcheck(a.workers)
    elif a.step == "rs":
        rank_full(a.workers)
    else:
        import gf_report
        gf_report.main()


if __name__ == "__main__":
    main()

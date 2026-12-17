#!/usr/bin/env python3
"""E1 (design notes (not included)): splits of the cells of the variety x quantity factorial.

    experiments/run.sh experiments/evidence/e1_factorial/make_e1_splits.py      (numpy: in the container)

The trainer (v2_work/fastio/train_steps.py) picks the training subjects from the explicit split
(``--split-json``, ``rebuild_subject_split``): the cells are ONLY new splits, same held-out, same
online eval and same data (spec) as scale run <job>. No change to the trainer, no copy
of data: this script writes lists of ids.

Cells (training; held-out, ``online_eval`` and ``online_eval_extra`` identical to split_scale_all.json):
  c3m  the scale run itself (reference, no new split): BFM 392 + ICT 54,008 + GNM 10,000
  c2m  BFM 392 + ICT 54,008
  c2f  BFM 392 + ICT ~1/10: 401 from ICT-5000 + 5,000 new ones (same ratio 4,008/50,000)
  c3f  BFM 392 + ICT + GNM with the same non-BFM total as c2f (5,401) and the ICT/GNM ratio of c3m
       (54,008/10,000): 338 ICT-5000 + 4,219 new + 844 GNM. Nested: its ICT are a
       subset of those of c2f, hence c3f - c2f = "844 ICT replaced by 844 GNM"
  g1   GNM 10,000, nothing else
  c2fgnm  BFM 392 + GNM 5,401, no ICT: the same non-BFM total as c2f and c3f (decision after the
       internal review, 8 October: C3F - C2F alone measures "adding GNM"; the rule becomes C3F > max(C2F, C2F-GNM)).
       Nested: the 844 GNM of c3f are a subset of its own (same order per stratum)
  c2f40, c3f40  like c2f and c3f with ICT at ~1/40 (1,350 non-BFM: the identities that c2m sees in ~10 epochs),
       for a ~10x quantity contrast at 21,096 steps (decision, 8 October). Nested in the same
       orders: c2f40 takes the first n of each stratum (hence c2f40 < c2f), c3f40 the first n' (c3f40 < c3f and
       ICT of c3f40 < ICT of c2f40). 1,350 = one block of c2m: with K=1 one epoch (267 x 5 = 1,335 ICT) fits.

Stratified subsampling by (source, set of mesh labels): each stratum
keeps its share (largest remainder on the total), so the ICT-5000/new ratio and the
distribution of views and expressions per identity are preserved (new ICT: 6 topologies + 8 expressions; GNM:
1 or 2 expressions). One permutation per stratum (seed 1234, the scale-run policy, plus
the stratum index): c2f takes the first n of it, c3f the first n' <= n of the SAME order.

Outputs in this folder: split_<cell>.json (same format as split_scale_all.json) and
subsets.json (strata, counts, checks).
"""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SPLIT_C3M = REPO / "experiments/data_scale/split_scale_all.json"
FROZEN = REPO / "experiments/data_scale/heldout_frozen.json"
INDEX = REPO / "datasets/SCALE_ALL/shards/index.npz"
ICT_VIEW = REPO / "datasets/ICT/train_ready/npz_withops"
SEED = 1234
FRACTION_F = 0.1          # "ICT subsampled to about 1/10"
FRACTION_F40 = 1 / 40     # cells at 1/40


def source_of(sid: str) -> str:
    num = int(sid[2:])
    if num < 1000:
        return "bfm"
    if 100000 <= num < 200000:
        return "gnm"
    if 10000 <= num < 15000:
        return "ict5000"
    if 20000 <= num < 70000:
        return "ictnew"
    raise SystemExit(f"{sid}: unknown source")


def labels_by_subject() -> dict[str, tuple[str, ...]]:
    """id -> sorted labels of its meshes: tar index (new ICT, GNM) and ICT-5000 view."""
    out: dict[str, list[str]] = defaultdict(list)
    with np.load(INDEX) as z:
        names = [str(n) for n in z["names"]]
    for n in names + sorted(os.listdir(ICT_VIEW)):
        if not n.endswith(".npz") or "_GTready_" not in n:
            continue
        sid, lab = n[:-4].split("_GTready_", 1)
        out[sid].append(lab)
    return {s: tuple(sorted(v)) for s, v in out.items()}


def largest_remainder(weights: dict, total: int) -> dict:
    """Integer shares proportional to ``weights`` summing to ``total`` (largest remainder method)."""
    w = sum(weights.values())
    q = {k: total * v / w for k, v in weights.items()}
    n = {k: int(np.floor(x)) for k, x in q.items()}
    for k in sorted(q, key=lambda k: (q[k] - n[k], str(k)), reverse=True)[: total - sum(n.values())]:
        n[k] += 1
    return n


def main() -> None:
    c3m = json.loads(SPLIT_C3M.read_text())
    train = list(c3m["train"])
    held = set(c3m["heldout"])
    fz = json.loads(FROZEN.read_text())
    frozen = set(fz["bfm"]) | set(fz["ict_view"]) | set(fz.get("gnm", []))
    labs = labels_by_subject()

    by_src: dict[str, list[str]] = defaultdict(list)
    for s in train:
        by_src[source_of(s)].append(s)
    missing = [s for s in train if source_of(s) != "bfm" and s not in labs]
    if missing:
        raise SystemExit(f"{len(missing)} training subjects without meshes in the index/view (first {missing[0]})")

    # strata: (source, labels); deterministic order, one permutation each
    strata: dict[tuple, list[str]] = defaultdict(list)
    for src in ("ict5000", "ictnew", "gnm"):
        for s in sorted(by_src[src], key=lambda x: int(x[2:])):
            strata[(src, labs[s])].append(s)
    keys = sorted(strata, key=lambda k: (k[0], len(k[1]), k[1]))
    perm = {}
    for i, k in enumerate(keys):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, i]))
        perm[k] = rng.permutation(np.array(strata[k], dtype=object)).tolist()

    n_ict = len(by_src["ict5000"]) + len(by_src["ictnew"])
    n_gnm = len(by_src["gnm"])
    ict_keys = [k for k in keys if k[0] != "gnm"]
    gnm_keys = [k for k in keys if k[0] == "gnm"]
    # c2f: ICT at ~1/10, per stratum
    n_c2f = int(round(FRACTION_F * n_ict))
    take_c2f = largest_remainder({k: len(strata[k]) for k in ict_keys}, n_c2f)
    # c3f: same non-BFM total as c2f, ICT/GNM ratio of c3m, per stratum (ICT and GNM together)
    take_c3f = largest_remainder({k: len(strata[k]) for k in ict_keys + gnm_keys}, n_c2f)
    for k in ict_keys:
        if take_c3f[k] > take_c2f[k]:
            raise SystemExit(f"{k[0]}: c3f takes {take_c3f[k]} > {take_c2f[k]} of c2f, the nesting does not hold")
    take_c2fgnm = largest_remainder({k: len(strata[k]) for k in gnm_keys}, n_c2f)
    for k in gnm_keys:
        if take_c3f[k] > take_c2fgnm[k]:
            raise SystemExit(f"{k[0]}: c3f takes {take_c3f[k]} GNM > {take_c2fgnm[k]} of c2fgnm")
    n_c2f40 = int(round(FRACTION_F40 * n_ict))
    take_c2f40 = largest_remainder({k: len(strata[k]) for k in ict_keys}, n_c2f40)
    take_c3f40 = largest_remainder({k: len(strata[k]) for k in ict_keys + gnm_keys}, n_c2f40)
    for k in ict_keys + gnm_keys:
        lim = [take_c3f[k]] + ([take_c2f40[k]] if k in take_c2f40 else [])
        if take_c3f40[k] > min(lim) or (k in take_c2f40 and take_c2f40[k] > take_c2f[k]):
            raise SystemExit(f"{k[0]}: the 1/40 cells are not nested in the 1/10 ones")

    bfm = sorted(by_src["bfm"], key=lambda x: int(x[2:]))
    ict_all = [s for k in ict_keys for s in strata[k]]
    gnm_all = [s for k in gnm_keys for s in strata[k]]
    cells = {
        "c2m": bfm + ict_all,
        "c2f": bfm + [s for k in ict_keys for s in perm[k][: take_c2f[k]]],
        "c3f": bfm + [s for k in ict_keys + gnm_keys for s in perm[k][: take_c3f[k]]],
        "g1": gnm_all,
        "c2fgnm": bfm + [s for k in gnm_keys for s in perm[k][: take_c2fgnm[k]]],
        "c2f40": bfm + [s for k in ict_keys for s in perm[k][: take_c2f40[k]]],
        "c3f40": bfm + [s for k in ict_keys + gnm_keys for s in perm[k][: take_c3f40[k]]],
    }

    # checks
    c2f_ict = {s for s in cells["c2f"] if source_of(s) in ("ict5000", "ictnew")}
    c3f_ict = {s for s in cells["c3f"] if source_of(s) in ("ict5000", "ictnew")}
    assert c3f_ict <= c2f_ict, "c3f not nested in c2f"
    ict_of = lambda c: {s for s in cells[c] if source_of(s) in ("ict5000", "ictnew")}  # noqa: E731
    gnm_of = lambda c: {s for s in cells[c] if source_of(s) == "gnm"}  # noqa: E731
    assert ict_of("c2f40") <= ict_of("c2f") and ict_of("c3f40") <= ict_of("c2f40") and ict_of("c3f40") <= ict_of("c3f")
    assert gnm_of("c3f40") <= gnm_of("c3f") and gnm_of("c3f") <= gnm_of("c2fgnm")
    for name, tr in cells.items():
        assert len(set(tr)) == len(tr), name
        assert set(tr) <= set(train), f"{name}: subjects outside the training set of c3m"
        assert not set(tr) & held, f"{name}: held-out subjects in training"
        assert not set(tr) & frozen, f"{name}: frozen subjects in training"

    def counts(tr: list[str]) -> dict:
        c = Counter(source_of(s) for s in tr)
        return {f"train_{k}": c.get(k, 0) for k in ("bfm", "ict5000", "ictnew", "gnm")}

    def strata_counts(tr: list[str]) -> dict:
        st = set(tr)
        return {f"{k[0]}|{len(k[1])} labels|{','.join(k[1])}": sum(s in st for s in strata[k]) for k in keys}

    base = {k: c3m[k] for k in ("heldout", "online_eval", "online_eval_extra")}
    report = {"seed": SEED, "fraction_f": FRACTION_F, "source_split": str(SPLIT_C3M.relative_to(REPO)),
              "strata": {f"{k[0]}|{len(k[1])} labels|{','.join(k[1])}": len(strata[k]) for k in keys},
              "cells": {"c3m": {"counts": counts(train), "strata": strata_counts(train)}}}
    for name, tr in cells.items():
        tr = sorted(tr, key=lambda x: int(x[2:]))
        c = counts(tr)
        note = (f"E1 cell {name}: training chosen from {SPLIT_C3M.name} with make_e1_splits.py (strata by source "
                f"and labels, seed {SEED}); held-out, online_eval and online_eval_extra identical to {SPLIT_C3M.name}")
        (HERE / f"split_{name}.json").write_text(json.dumps(
            {"source": str(SPLIT_C3M.relative_to(REPO)), "note": note, "train": tr, **base,
             "counts": {**c, "heldout": len(c3m["heldout"])}}, indent=0) + "\n")
        report["cells"][name] = {"counts": c, "strata": strata_counts(tr)}
    nb = {n: report["cells"][n]["counts"] for n in report["cells"]}
    ratio = {n: {"ict5000/ictnew": (v["train_ict5000"] / v["train_ictnew"]) if v["train_ictnew"] else None,
                 "ict/gnm": ((v["train_ict5000"] + v["train_ictnew"]) / v["train_gnm"]) if v["train_gnm"] else None,
                 "non_bfm": v["train_ict5000"] + v["train_ictnew"] + v["train_gnm"]} for n, v in nb.items()}
    report["ratios"] = ratio
    report["checks"] = {"c3f_ict_subset_of_c2f_ict": True, "no_heldout_no_frozen_in_train": True,
                        "c2f_vs_c3f_same_non_bfm_total": ratio["c2f"]["non_bfm"] == ratio["c3f"]["non_bfm"],
                        "f40_nested_in_f": True, "c3f_gnm_subset_of_c2fgnm": True,
                        "c2fgnm_same_non_bfm_total": ratio["c2fgnm"]["non_bfm"] == ratio["c2f"]["non_bfm"],
                        "c2f40_vs_c3f40_same_non_bfm_total": ratio["c2f40"]["non_bfm"] == ratio["c3f40"]["non_bfm"]}
    (HERE / "subsets.json").write_text(json.dumps(report, indent=1) + "\n")
    for n, v in nb.items():
        print(f"[e1-split] {n}: {v} ratios {ratio[n]}", flush=True)
    print(f"[e1-split] strata: {report['strata']}", flush=True)


if __name__ == "__main__":
    main()

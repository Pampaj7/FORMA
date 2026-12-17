#!/usr/bin/env python3
"""Test data for the v3 trainer tests: a small, REAL subset of the scale run.

Same sources as the scale run (its spec.json: BFM and ICT-5000 views, ICT_SCALE and GNM shards with
the index), a reduced split and the GT cut from the joint matrix (read via memmap, identical values).

    experiments/run.sh v3_work/trainer/tests/make_testdata.py --out-dir experiments/runs/evidence/trainer_v3/testdata \
        --n-bfm 15 --n-ict-view 30 --n-ict-tar 30 --n-gnm 30 --n-blocks 2

Writes: split.json (reduced train; heldout = online_eval + online_eval_extra of the scale-run split),
spec.json (the scale-run spec with n_blocks changed), gt.npz (cut D_orig + names) and gt.json
(with the global_max of the full GT, so the --gt-keep-scale guard behaves as in the real run).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "v3_work/trainer"))
from data_v3 import npz_member_memmap  # noqa: E402

SCALE_RUN = REPO / "experiments/runs/data_scale_runs/scale_bfm_ict_gnm_s1234_nocanon_noaug_20261007_1411"
SPLIT = REPO / "experiments/data_scale/split_scale_all.json"
GT = REPO / "datasets/SCALE_ALL/gt_joint_bfm_ict_gnm.npz"


def num(s: str) -> int:
    return int(s[2:])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-bfm", type=int, default=15)
    ap.add_argument("--n-ict-view", type=int, default=30)
    ap.add_argument("--n-ict-tar", type=int, default=30)
    ap.add_argument("--n-gnm", type=int, default=30)
    ap.add_argument("--n-blocks", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0, help="0 = the first ones in order; otherwise random choice")
    ap.add_argument("--gt-src", type=Path, default=GT, help="GT to cut (same format and same names)")
    ap.add_argument("--gt-name", default="gt", help="output name: <gt-name>.npz and .json")
    ap.add_argument("--gt-only", action="store_true", help="GT only (split and spec already written in --out-dir)")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.gt_only:
        tiny = json.loads((a.out_dir / "split.json").read_text())
        cut_gt(a, tiny["train"], tiny["heldout"])
        return
    split = json.loads(SPLIT.read_text())
    train = split["train"]
    kinds = {
        "bfm": [s for s in train if num(s) < 1000],
        "ict_view": [s for s in train if 10000 <= num(s) < 20000],
        "ict_tar": [s for s in train if 20000 <= num(s) < 100000],
        "gnm": [s for s in train if 100000 <= num(s) < 200000],
    }
    want = {"bfm": a.n_bfm, "ict_view": a.n_ict_view, "ict_tar": a.n_ict_tar, "gnm": a.n_gnm}
    rng = np.random.default_rng(a.seed)
    picked = []
    for k, pool in kinds.items():
        pool = sorted(pool)
        sel = pool[: want[k]] if a.seed == 0 else sorted(rng.choice(pool, size=want[k], replace=False).tolist())
        picked += sel
        print(f"{k}: {len(sel)} of {len(pool)} (first {sel[:3]})")
    extra = split.get("online_eval_extra") or {}
    held = sorted(set(split["online_eval"]) | {s for ids in extra.values() for s in ids})
    tiny = {"train": sorted(picked), "heldout": held, "online_eval": split["online_eval"],
            "online_eval_extra": extra,
            "note": f"test subset of {SPLIT.name} (make_testdata.py, seed {a.seed})"}
    (a.out_dir / "split.json").write_text(json.dumps(tiny, indent=1))

    spec = json.loads((SCALE_RUN / "spec.json").read_text())
    spec["n_blocks"] = int(a.n_blocks)
    (a.out_dir / "spec.json").write_text(json.dumps(spec, indent=1))

    cut_gt(a, picked, held)


def cut_gt(a, picked, held) -> None:
    GT = a.gt_src
    with np.load(GT, allow_pickle=True) as z:
        names = [n.decode() if isinstance(n, bytes) else str(n) for n in z["names"]]
    pos = {}
    for i, n in enumerate(names):
        m = re.search(r"(id\d+)", n, re.IGNORECASE)          # as extract_subject_id(SUBJECT_RE_ANY)
        if m:
            pos[m.group(1).lower()] = i
    ids = sorted(set(picked) | set(held), key=num)
    missing = [s for s in ids if s not in pos]
    if missing:
        raise SystemExit(f"{len(missing)} subjects without a row in the GT (first {missing[0]})")
    idx = np.asarray([pos[s] for s in ids])
    D = npz_member_memmap(GT, "D_orig")
    order = np.argsort(idx)
    rows = np.asarray(D[idx[order]])                     # row reads in sorted order
    sub = np.empty((len(ids), len(ids)), dtype=D.dtype)
    sub[order] = rows[:, idx]
    np.savez(a.out_dir / f"{a.gt_name}.npz", D_orig=sub, names=np.asarray([names[i] for i in idx]))
    side = json.loads(GT.with_suffix(".json").read_text())
    side.update(note=f"cut of {GT.name} to {len(ids)} subjects (make_testdata.py); identical values",
                n_total=len(ids))
    (a.out_dir / f"{a.gt_name}.json").write_text(json.dumps(side, indent=1))
    print(f"GT cut {sub.shape}, NaN {int(np.isnan(sub).sum())}, max {np.nanmax(sub):.4f}")


if __name__ == "__main__":
    main()

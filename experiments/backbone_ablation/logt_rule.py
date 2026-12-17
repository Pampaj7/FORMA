#!/usr/bin/env python3
"""Rule (b) of PREREG_S_logt.md on the columns of arms_table.py: per column means across seeds (independent, not
paired), spread of S (max-min), gap dn_logt - S and sign of each dn_logt seed against the mean of S.

    python3 experiments/backbone_ablation/logt_rule.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arms_table as A
SEEDS = {"S": ["S", "S_s2345", "S_s3456"], "L": ["S_logt", "S_logt_s2345", "S_logt_s3456"],
         "P": ["pointnet", "pointnet_s2345", "pointnet_s3456"], "N": ["S_nodiff", "S_nodiff_s2345", "S_nodiff_s3456"]}
FAM = {"ct_common": (A.CT, lambda r: A.cross(r, "common")), "ct_full": (A.CT, lambda r: A.cross(r)),
       "xdisc": ([("dF", "hifi3d"), ("dF", "facescape"), ("dP", "hifi3d"), ("dP", "facescape")], A.stab),
       "dev": (A.DEV, A.dev)}
for fam, (cols, get) in FAM.items():
    print(f"## {fam}")
    for c in cols:
        v = {k: [x for x in (get(r).get(c) for r in rs) if x is not None] for k, rs in SEEDS.items()}
        v = {k: [x[0] for x in xs] for k, xs in v.items()}
        if len(v["S"]) < 3 or not v["L"]:
            print(c, {k: len(x) for k, x in v.items()}); continue
        m = {k: sum(x) / len(x) if x else float("nan") for k, x in v.items()}
        sp = max(v["S"]) - min(v["S"])
        d = m["L"] - m["S"]
        if fam == "dev":
            ok = (m["S"] - m["L"]) <= sp
        else:
            ok = d > sp and all(x - m["S"] > 0 for x in v["L"])
        print(f"{c}: nL {len(v['L'])} L {m['L']:.4f} S {m['S']:.4f} spreadS {sp:.4f} d {d:+.4f} "
              f"signs {[round(x - m['S'], 4) for x in v['L']]} -> {'OK' if ok else 'no'} | "
              f"PN {m['P']:.4f} (n {len(v['P'])}) nodiff {m['N']:.4f} (n {len(v['N'])})")

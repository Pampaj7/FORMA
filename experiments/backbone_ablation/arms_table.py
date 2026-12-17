#!/usr/bin/env python3
"""e040 tables of the S-pilot arms (part B, PLAN_v2.md) next to the S, DGCNN and PointNet references, from already
computed CSVs (no GT read here). Prints markdown on stdout.

    python3 experiments/backbone_ablation/arms_table.py > /tmp/tab.md

Sources per run: dev FR = dev_eval score_e040.csv (GPU embed, bb_ablation.sh eval) or bb_cpu/scores_e040.csv (CPU
embed, DGCNN and PointNet seeds 1-2); stability = ivs rows bb_<run>_e040.csv (ivs.py --bench xdisc, CPU for all);
cross (full patch and common support) = ct_ckpt.py evidence/backbone_ablation/ct/<run>/spearman.csv or bb_ct/scores.csv (ct_cpu.py,
sampling 0). A run without a file stays "-" (evaluation not finished yet).
"""

from __future__ import annotations

import csv
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BB = REPO / "experiments/runs/backbone_ablation"
EVD = REPO / "experiments/runs/evidence/backbone_ablation"
PEEK = REPO / "experiments/runs/massive_final/peek"
CPU_RUNS = ("dgcnn", "dgcnn_s2345", "pointnet", "pointnet_s2345")   # evaluated on CPU (bb_cpu, bb_ct)
ARMS = (("S (DiffusionNet)", "S"), ("S_identity", "S_identity"), ("S_nodiff", "S_nodiff"), ("S_nograd", "S_nograd"),
        ("S_logt", "S_logt"), ("DGCNN", "dgcnn"), ("PointNet", "pointnet"))
SEEDS = ("1234", "2345", "3456")
DEV = ("hifi3d", "facescape", "faceverse", "faceverse_neutral")
CT = ("hifi3d", "facescape", "faceverse")


def rows(p: Path) -> list[dict]:
    return list(csv.DictReader(open(p))) if p.exists() else []


def dev(run: str) -> dict:
    """domain -> (rho, lo, hi), FR form_cal nocrop."""
    if run in CPU_RUNS:
        rr = [r for r in rows(PEEK / "bb_cpu/scores_e040.csv") if r["run"] == run]
    else:
        rr = rows(BB / run / "dev_eval/score_e040.csv")
    return {r["dominio"]: tuple(float(r[k]) for k in ("rho", "ic_lo", "ic_hi")) for r in rr
            if r["insieme"] == "nocrop" and r["gt"] == "fr" and r["colonna"] == "form_cal"}


def stab(run: str) -> dict:
    """(reading, domain) -> (rho, lo, hi): rs_spearman of xdisc, dF and dP."""
    return {(r["reading"], r["source"]): tuple(float(r[k]) for k in ("value", "lo", "hi"))
            for r in rows(EVD / f"ivs/rows/bb_{run}_e040.csv") if r["metric"] == "rs_spearman" and r["reading"] in ("dF", "dP")}


def cross(run: str, variant: str = "full") -> dict:
    """source -> (rho, lo, hi): cross FR correlation, calibrated dF; variant full (full patch) or common (common support)."""
    if run in CPU_RUNS:
        return {r["source"]: tuple(float(r[k]) for k in ("value", "lo", "hi")) for r in rows(PEEK / "bb_ct/scores.csv")
                if r["run"] == run and r["sampling_seed"] == "0" and r["variant"] == variant and r["metric"] == "cross"}
    return {r["source"]: tuple(float(r[k]) for k in ("rho", "lo", "hi")) for r in rows(EVD / f"ct/{run}/spearman.csv")
            if r["variant"] == variant and r["method"] == f"bb_{run}_e040|dF" and r["gt"] == "fr" and r["set"] == "cross"}


def cell(v, ci: bool = True) -> str:
    return "-" if v is None else (f"{v[0]:.4f} [{v[1]:.4f}, {v[2]:.4f}]" if ci else f"{v[0]:.4f}")


def table(title: str, cols: list[str], get, src) -> None:
    print(f"### {title}\n\n| Arm | Seed | Run | " + " | ".join(cols) + " | Source |\n|" + "---|" * (len(cols) + 4))
    means = []
    for name, base in ARMS:
        vals = []
        for s in SEEDS:
            run = base if s == "1234" else f"{base}_s{s}"
            if not (BB / run).exists() and run not in CPU_RUNS:
                continue
            v = get(run)
            if any(x is not None for x in v):
                vals.append(v)
            print(f"| {name} | {s} | {run} | " + " | ".join(cell(x) for x in v) + f" | {src(run) if any(v) else '-'} |")
        if vals:   # mean and range over the available seeds (descriptive, not CI)
            m = [[x[i][0] for x in vals if x[i] is not None] for i in range(len(cols))]
            means.append(f"| {name} | {len(vals)} | " + " | ".join(
                f"{sum(c) / len(c):.4f} ({max(c) - min(c):.4f})" if c else "-" for c in m) + " |")
    print(f"\nMean over the available seeds (max-min range across seeds, not a CI):\n\n| Arm | n seeds | "
          + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 2))
    print("\n".join(means) + "\n")


def main() -> None:
    dev_src = lambda r: "CPU (bb_cpu)" if r in CPU_RUNS else "GPU (dev_eval)"
    table("Dev FR (form_cal, nocrop), rho [95% CI]", ["HIFI3D", "FaceScape", "FV expr.", "FV neutral"],
          lambda r: [dev(r).get(d) for d in DEV], dev_src)
    table("Stability across discretizations (xdisc rs_spearman)", ["dF HIFI3D", "dF FaceScape", "dP HIFI3D", "dP FaceScape"],
          lambda r: [stab(r).get(k) for k in (("dF", "hifi3d"), ("dF", "facescape"), ("dP", "hifi3d"), ("dP", "facescape"))],
          lambda r: "CPU (ivs.py)")
    ct_src = lambda r: "CPU (bb_ct, ct_cpu.py)" if r in CPU_RUNS else "CPU (ct_ckpt.py, calib GPU)"
    table("Cross-template, full patch: cross FR correlation (dF cal.)", ["HIFI3D", "FaceScape", "FaceVerse"],
          lambda r: [cross(r).get(s) for s in CT], ct_src)
    table("Cross-template, common support: cross FR correlation (dF cal.)", ["HIFI3D", "FaceScape", "FaceVerse"],
          lambda r: [cross(r, "common").get(s) for s in CT], ct_src)


if __name__ == "__main__":
    main()

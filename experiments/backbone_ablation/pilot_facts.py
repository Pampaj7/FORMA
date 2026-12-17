#!/usr/bin/env python3
"""Facts of the training runs of pilot S and its arms (part B, PLAN_v2.md) from the run logs, no GT read: steps,
epochs, meshes per step, uses and distinct views of the stream, identities, domains and discretizations, GPU per segment.

    v3_work/unified_gt/run.sh experiments/backbone_ablation/pilot_facts.py

Sources per run (``experiments/runs/backbone_ablation/<run>/``): ``steps.jsonl`` (steps, epoch, ``meshes`` per step, ``start``
events per segment), ``node0/node.log`` (GPU and host per segment), ``node0/launch.txt`` (trainer arguments),
``runs/*/stream_stats_rank0.jsonl`` (``d_uses``, ``d_unique_views_used``, ``d_groups_seen``: differences between two rows,
summed over all segments, hence including the steps redone after a resume from checkpoint), ``node0/summary.json``
(uses per domain and per label, ONLY of the last segment: not of the whole run). Output:
``experiments/runs/evidence/posthoc/todo_20261029/h_pilot_runs.csv``.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BB = REPO / "experiments/runs/backbone_ablation"
OUT = REPO / "experiments/runs/evidence/posthoc/todo_20261029/h_pilot_runs.csv"
ARMS = ("S", "S_identity", "S_nodiff", "S_nograd", "S_logt", "pointnet", "dgcnn", "pointnet_pure", "dgcnn_pure")


def arg(launch: str, name: str) -> str:
    m = re.search(rf"--{name} (\S+)", launch)
    return m.group(1) if m else ""


def facts(run: str) -> dict:
    d = BB / run
    steps = [json.loads(x) for x in (d / "steps.jsonl").read_text().splitlines() if x.strip()]
    gpu = {}                                             # segment -> GPU
    for x in (d / "node0/node.log").read_text().splitlines():
        m = re.search(r"GPU=\d+ \(\d+ ([^)]+)\).*segmento=(\d+)", x)
        if m:
            gpu[int(m.group(2))] = m.group(1)
    seg, start, adv = None, 0, {}                        # steps advanced per GPU (last step of the segment - start)
    for x in steps:
        if x.get("event") == "start":
            seg, start = int(x["segment"]), int(x["step"])
        elif "step" in x and seg is not None:
            g = gpu.get(seg, "?")
            adv[(seg, g)] = max(adv.get((seg, g), 0), int(x["step"]) - start)
    by_gpu = {}
    for (_, g), n in adv.items():
        by_gpu[g] = by_gpu.get(g, 0) + n
    st = [json.loads(x) for p in sorted((d / "runs").glob("*/stream_stats_rank0.jsonl"))
          for x in p.read_text().splitlines() if x.strip()]
    S = json.loads((d / "node0/summary.json").read_text()) if (d / "node0/summary.json").exists() else {}
    launch = (d / "node0/launch.txt").read_text()
    last = max((x for x in steps if "step" in x and "epoch" in x), key=lambda x: x["step"])
    ck = sorted((d / "runs").glob("*/checkpoints/epoch040_ema.pth"))
    return {"run": run, "seme": arg(launch, "seed"), "modello": arg(launch, "model"), "backbone": arg(launch, "backbone") or "diffusionnet", "total_steps": arg(launch, "total-steps"),
            "steps_per_epoch": arg(launch, "steps-per-epoch"), "epochs": arg(launch, "epochs"),
            "batch_subjects": arg(launch, "batch_subjects"), "views_per_subject": arg(launch, "max_meshes_per_subject_train"),
            "fonti": arg(launch, "stream-sources"), "passo_finale": last["step"], "epoch_finale": last["epoch"],
            "mesh_per_passo": sorted({x["meshes"] for x in steps if "meshes" in x}),
            "segmenti": sum(1 for x in steps if x.get("event") == "start"),
            "gpu_steps_avanzati": json.dumps(by_gpu, sort_keys=True),
            "usi_totali": sum(x.get("d_uses", 0) for x in st),
            "viste_distinte_usate": sum(x.get("d_unique_views_used", 0) for x in st),
            "identita_viste": sum(x.get("d_groups_seen", 0) for x in st),
            "usi_per_dominio_ultimo_segmento": json.dumps(S.get("by_domain_uses", {}), sort_keys=True),
            "labels": json.dumps(sorted(S.get("by_label_uses", {})), sort_keys=False),
            "riuso_cumulativo_ultimo_segmento": S.get("reuse", {}).get("cumulative", ""),
            "e040_ema": str(ck[0].relative_to(REPO)) if ck else ""}


def main() -> None:
    runs = [r for a in ARMS for r in (a, f"{a}_s2345", f"{a}_s3456") if (BB / r / "steps.jsonl").exists()]
    R = [facts(r) for r in runs]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(R[0]))
        w.writeheader()
        w.writerows(R)
    for r in R:
        print(r["run"], r["passo_finale"], r["epoch_finale"], r["mesh_per_passo"], r["gpu_steps_avanzati"], r["usi_totali"],
              r["viste_distinte_usate"], r["identita_viste"], r["e040_ema"] != "", flush=True)


if __name__ == "__main__":
    main()

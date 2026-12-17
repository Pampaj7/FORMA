#!/usr/bin/env python3
"""Measured cost of the pilot-S runs (recipe of experiments/scaling_pilot/README.md) per GPU type, from the run logs.

    python3 experiments/runs/ablation_loss/cost_probe.py <run_dir>... > cost_probe.json      (stdlib only, via srun)

Per run: seed and code (MANIFEST.json of the frozen copy), segments (host= lines of node0/node.log: node and GPU),
rows of steps.jsonl (one every 10 steps, ``s_per_step`` = mean over the 10) assigned to the segment of the last
``start`` row. Per segment: steps, median s/step (dropping the first 100 steps after each start: ring buffer filling up)
and wall time from the start to the last row (includes startup, online eval and checkpoints). Per run: total steps,
total wall time of the segments, wall time / effective step.
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

HOST = re.compile(r"\] (\S+) host=(\S+) GPU=\d+ \(\d+ (?:NVIDIA |Tesla )?([^)]+)\).*segmento=(\d+)")


def gpu_of(run: Path) -> dict:
    seg = {}
    log = run / "node0" / "node.log"
    if log.exists():
        for line in log.read_text().splitlines():
            m = HOST.search(line)
            if m:
                seg[m.group(4)] = {"host": m.group(2).split(".")[0], "gpu": m.group(3).strip()}
    return seg


def probe(run: Path) -> dict:
    out = {"run": str(run), "segments": []}
    man = run / "code" / "MANIFEST.json"
    if man.exists():
        j = json.loads(man.read_text())
        out["code"] = {"path": str((run / "code").resolve()), "head": j["head"][:8], "dirty": j.get("dirty", [])}
    lt = run / "node0" / "launch.txt"
    if lt.exists():
        m = re.search(r"--seed (\d+)", lt.read_text())
        out["seed"] = int(m.group(1)) if m else None
    gpus = gpu_of(run)
    cur = None
    for line in (run / "steps.jsonl").read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("event") == "start":
            cur = {"segment": str(r.get("segment")), "job": r.get("job"), "step0": int(r["step"]), "t0": float(r["t"]),
                   "rows": []}
            cur.update(gpus.get(cur["segment"], {"host": "?", "gpu": "?"}))
            out["segments"].append(cur)
        elif "s_per_step" in r and cur is not None:
            cur["rows"].append((int(r["step"]), float(r["s_per_step"]), float(r["t"])))
    for s in out["segments"]:
        rows = s.pop("rows")
        s["steps"] = (rows[-1][0] - s["step0"]) if rows else 0
        s["wall_h"] = round((rows[-1][2] - s["t0"]) / 3600, 3) if rows else 0.0
        warm = [x[1] for x in rows if x[0] - s["step0"] > 100]
        s["med_s_per_step"] = round(statistics.median(warm), 4) if warm else None
        s["n_rows"] = len(warm)
    segs = [s for s in out["segments"] if s["steps"] > 0]
    out["steps"] = sum(s["steps"] for s in segs)
    out["wall_h"] = round(sum(s["wall_h"] for s in segs), 3)
    out["wall_s_per_step"] = round(out["wall_h"] * 3600 / out["steps"], 4) if out["steps"] else None
    by = {}
    for s in segs:
        by.setdefault(s["gpu"], []).append(s)
    out["by_gpu"] = {g: {"steps": sum(s["steps"] for s in v), "wall_h": round(sum(s["wall_h"] for s in v), 3),
                         "wall_s_per_step": round(sum(s["wall_h"] for s in v) * 3600 / sum(s["steps"] for s in v), 4)}
                     for g, v in by.items()}
    return out


def main() -> None:
    res = [probe(Path(p)) for p in sys.argv[1:] if (Path(p) / "steps.jsonl").exists()]
    # per GPU type, over all runs: steady-state s/step (median of the per-segment medians, weighted by steps) and wall time
    agg = {}
    for r in res:
        for s in r["segments"]:
            if s["steps"] >= 1000 and s["med_s_per_step"]:
                a = agg.setdefault(s["gpu"], {"steps": 0, "wall_h": 0.0, "med": []})
                a["steps"] += s["steps"]
                a["wall_h"] += s["wall_h"]
                a["med"] += [s["med_s_per_step"]] * (s["steps"] // 1000)
    for g, a in agg.items():
        a["med_s_per_step"] = round(statistics.median(a.pop("med")), 4)
        a["wall_s_per_step"] = round(a["wall_h"] * 3600 / a["steps"], 4)
        a["wall_h"] = round(a["wall_h"], 2)
    json.dump({"runs": res, "by_gpu": agg}, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()

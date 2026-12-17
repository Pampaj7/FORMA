#!/usr/bin/env python3
"""Summary of a measurement directory of slurm/train_stream.sbatch (experiments/runs/evidence/stream/train_<job>).

    python3 v3_work/stream/summarize_run.py experiments/runs/evidence/stream/train_<job> [...]   (stdlib only)

Writes ``summary.json`` in the directory and prints one line per run:
  * step: s/step per epoch (train.log), meshes/s consumed = identities x maximum views per step / s per step
    (ceiling) and rank-0 uses / seconds of the epoch (measured); lr per epoch (must stay constant with --lr-constant);
  * stream (stream_stats_rank0.jsonl): uses, distinct views, reuse per epoch and cumulative (at steady state: the last
    ``REUSE_WINDOW`` epochs; the cap is soft), shards used (seq), views that left the ring unused, groups
    over the reuse cap, waits and service per step, batches mixed by domain and by sources;
  * producers (producers.json): fresh views/s at steady state;
  * GPU (gpu.csv): mean utilization while the trainer holds the GPU (memory used > 1 GiB);
  * memory (mem.csv): peak of the job cgroup and of the ring on /tmp.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REUSE_WINDOW = 3          # final epochs for the steady-state reuse


def summarize(d: Path) -> dict:
    out: dict = {"dir": str(d)}
    log = (d / "train.log").read_text() if (d / "train.log").exists() else ""
    ep = [(int(a), int(b), float(c)) for a, b, c in re.findall(r"\[v3\] epoch (\d+): (\d+) steps .*? \(([\d.]+) s/passo\)", log)]
    losses = [float(x) for x in re.findall(r"^Epoch \d+ \| loss=([\d.naninf]+)", log, flags=re.M)]
    mesh_per_step = None
    lt = d / "launch.txt"
    if lt.exists():
        txt = lt.read_text()
        b = int(re.findall(r"--batch_subjects (\d+)", txt)[-1])          # the last one wins (argparse)
        v = int(re.findall(r"--max_meshes_per_subject_train (\d+)", txt)[-1])
        mesh_per_step = b * v
    out["steps"] = sum(n for _, n, _ in ep)
    out["s_per_step_by_epoch"] = [s for _, _, s in ep]
    out["loss_by_epoch"] = losses
    out["lr_by_epoch"] = [float(x) for x in re.findall(r"^Epoch \d+ \| .*? lr=([\d.e+-]+)", log, flags=re.M)]
    out["loss_finite"] = all(x == x and abs(x) != float("inf") for x in losses)
    if mesh_per_step and ep:
        out["meshes_per_step"] = mesh_per_step
        out["meshes_per_s_consumed"] = [mesh_per_step / s for _, _, s in ep]
    st = sorted((d / "runs").glob("*/stream_stats_rank0.jsonl"))
    if st:
        rows = [json.loads(x) for x in st[0].read_text().splitlines() if x.strip()]
        out["stream_by_epoch"] = [{
            "epoch": r["epoch"], "seq_used": [r["seq_used_min"], r["seq_used_max"]], "uses": r["d_uses"],
            "unique_views": r["d_unique_views_used"], "reuse_epoch": r["d_uses"] / max(r["d_unique_views_used"], 1),
            "reuse_cumulative": r["reuse_factor"], "views_evicted_unused": r["d_views_evicted_unused"],
            "over_reuse_groups": r["d_over_reuse_groups"], "wait_ms_per_step": 1e3 * r["d_wait_s"] / max(r["plans_yielded"], 1),
            "serve_ms_per_step": 1e3 * r["d_serve_s"] / max(r["plans_yielded"], 1),
            "plan_ms_per_step": 1e3 * r["d_plan_s"] / max(r["plans_yielded"], 1), "mean_age_s": r["mean_age_s"],
            "pool_groups": r["pool_groups"], "meshes_per_s_rank0": r["d_uses"] / max(r["seconds"], 1e-9),
            "batches_mixed": r.get("d_batches_mixed"), "batches_mixed_sources": r.get("d_batches_mixed_sources")}
            for r in rows]
        w = rows[-REUSE_WINDOW:]
        out["reuse"] = {"cap_soft": rows[-1].get("reuse_cap"), "hard": bool(rows[-1].get("reuse_hard")), "cumulative": rows[-1]["reuse_factor"],
                        "steady_last_epochs": sum(r["d_uses"] for r in w) / max(sum(r["d_unique_views_used"] for r in w), 1),
                        "window_epochs": len(w), "over_reuse_groups": sum(r["d_over_reuse_groups"] for r in rows)}
        out["by_domain_uses"] = rows[-1]["by_domain"]
        out["batches_by_domain"] = rows[-1].get("batches_by_domain")
        out["batches_by_sources"] = rows[-1].get("batches_by_sources")
        out["by_label_uses"] = rows[-1]["by_label"]
    if (d / "producers.json").exists():
        p = json.loads((d / "producers.json").read_text())
        out["producers"] = {k: p[k] for k in ("n_proc", "k_eig", "evecs_dtype", "views_per_s_steady", "views_per_s_wall",
                                              "views", "bytes_per_view", "mean_verts_per_view", "failures", "views_by_domain",
                                              "views_by_label")}
        out["producers"].update({k: p.get(k) for k in ("expr_frac", "expr_fraction", "expr_fraction_by_domain",
                                                       "label_draw", "mm_aug", "views_by_origin")})
    if (d / "consumer.json").exists():
        out["consumer_bench"] = json.loads((d / "consumer.json").read_text())
    if (d / "gpu.csv").exists():
        util = []
        for line in (d / "gpu.csv").read_text().splitlines():
            f = [x.strip() for x in line.split(",")]
            if len(f) >= 3 and f[1].endswith("%") and f[2].endswith("MiB") and float(f[2][:-4]) > 1024:
                util.append(float(f[1][:-1]))
        if util:
            out["gpu_util_mean_while_training"] = sum(util) / len(util)
            out["gpu_samples"] = len(util)
    if (d / "mem.csv").exists():
        cg, ring = [], []
        for line in (d / "mem.csv").read_text().splitlines():
            f = line.split(",")
            if len(f) >= 3 and f[1].isdigit():
                cg.append(int(f[1]))
            if len(f) >= 3 and f[2].strip().isdigit():
                ring.append(int(f[2]))
        out["mem_peak_gib"] = {"cgroup_job": max(cg) / 2 ** 30 if cg else None, "ring_tmp": max(ring) / 2 ** 30 if ring else None}
    (d / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def main() -> None:
    for a in sys.argv[1:]:
        s = summarize(Path(a))
        sp = s.get("s_per_step_by_epoch") or [float("nan")]
        print(f"{a}: {s['steps']} steps, s/step {sp[0]:.3f} -> {sp[-1]:.3f}, GPU {s.get('gpu_util_mean_while_training', float('nan')):.0f}%, "
              f"fresh/s {s.get('producers', {}).get('views_per_s_steady', float('nan')):.1f}, "
              f"steady-state reuse {s.get('reuse', {}).get('steady_last_epochs', float('nan')):.2f} (last "
              f"{s.get('reuse', {}).get('window_epochs')} epochs), cumulative {s.get('reuse', {}).get('cumulative', float('nan')):.2f}, "
              f"cap {'HARD' if s.get('reuse', {}).get('hard') else 'soft'} {s.get('reuse', {}).get('cap_soft')} (groups over {s.get('reuse', {}).get('over_reuse_groups')}), "
              f"lr {sorted(set(s.get('lr_by_epoch') or []))}, batches by domain {s.get('batches_by_domain')}, "
              f"by sources {s.get('batches_by_sources')}, "
              f"memory {s.get('mem_peak_gib')}")


if __name__ == "__main__":
    main()

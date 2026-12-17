#!/usr/bin/env python3
"""Cross-template of a Compact checkpoint (part A) with experiments/cross_template/ct_ckpt.py (setup, patched_readings) and
ct_eval unchanged; ct_eval instrumented as in experiments/runs/massive_final/peek/bb_ct/ct_cpu.py to save the per-identity
bootstrap replicates (the same for all runs: paired deltas across seeds in partA_stats.py). One source per job,
variant ``full`` (whole patch) by default. Point arms: reconstructed CUDA sampling, as bb_ct. Slurm only.

    v3_work/unified_gt/run.sh experiments/backbone_ablation/cpu/ct_cpu.py --ckpt <pth> --calib <calib.json> --label <l> \
        --source hifi3d --out <dir>

Outputs in ``<out>``: spearman/deltas/invariance.csv, ``bootstrap_scores.json`` (replicates of AUC and rank-1, query ALL),
config.json; embeddings in ``<out>/embeddings``.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import types

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "experiments/cross_template"))
SEEN = "bfm,ict,gnm"                      # Compact recipe (ct_common.SEEN["compact_s1234"])


def instrument(source):
    old = 'return {"spearman": srows, "deltas": drows, "invariance": irows, "relative": rel, "controls": ctrl}'
    new = 'return {"spearman": srows, "deltas": drows, "invariance": irows, "relative": rel, "controls": ctrl, ' \
          '"bootstrap": {"aggv": aggv}}'
    if source.count(old) != 1:
        raise ValueError("ct_eval return anchor changed")
    return source.replace(old, new)


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("Slurm required for data and weights")
    import numpy as np
    import pandas as pd
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_available()
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--source", required=True, choices=("hifi3d", "facescape", "faceverse"))
    ap.add_argument("--variants", default="full")
    ap.add_argument("--sampling", choices=("native", "cuda_replay"), default="cuda_replay")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import ct_ckpt as C
    src = REPO / "experiments/cross_template/ct_eval.py"
    ev = types.ModuleType("ct_eval_instrumented")
    ev.__file__ = str(src)
    sys.modules[ev.__name__] = ev
    exec(compile(instrument(src.read_text()), str(src), "exec"), ev.__dict__)
    C.E = ev
    cal = json.loads(Path(a.calib).read_text())
    if Path(cal["checkpoint"]).resolve() != Path(a.ckpt).resolve():
        raise SystemExit("calibration of another checkpoint")
    fixed = C.setup(argparse.Namespace(label=a.label, ckpt=a.ckpt, calib=a.calib, seen=SEEN, c=None, dp_per_unit=None))
    C.CE.EMB_DIR = a.out / "embeddings"
    C.CE.EMB_DIR.mkdir(parents=True, exist_ok=True)
    import heldout  # noqa: F401  (trainer paths, as ct_embed.load_models)
    if a.sampling == "cuda_replay":
        sys.path.insert(0, str(HERE))
        from cuda_sampling import install
        install(0)
    ev.readings = C.patched_readings(a.label)
    rows = {k: [] for k in ("spearman", "deltas", "invariance")}
    controls, scores = [], {}
    t0 = time.monotonic()
    for variant in a.variants.split(","):
        C.CE.embed_source(a.source, variant, a.workers)
        expected = sorted(p.stem for p in C.K.mesh_dir(a.source, variant).glob("*.npz"))
        with np.load(C.CE.EMB_DIR / f"{a.source}_{variant}.npz") as z:     # no silent subsets
            assert list(z["names"].astype(str)) == expected
            assert np.isfinite(z[f"Z_{a.label}"]).all()
        r = ev.evaluate(a.source, variant, True, a.workers)
        ctrl = r["controls"]
        assert not ctrl["missing_methods"] and not ctrl["rows_dropped_nonfinite"], ctrl
        for k in rows:
            rows[k] += r[k]
        controls.append(ctrl)
        aggv = r["bootstrap"]["aggv"]
        scores[variant] = {m: np.asarray(aggv[f"{a.label}|dF", "ALL", m]).tolist() for m in ("auc", "rank1")}
        print("[ct-controls] " + json.dumps(ctrl), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    for k, v in rows.items():
        pd.DataFrame(v).to_csv(a.out / f"{k}.csv", index=False)
    (a.out / "bootstrap_scores.json").write_text(json.dumps(scores) + "\n")
    C.K.save_json(a.out / "config.json", dict(label=a.label, **fixed, calibration=a.calib, source=a.source,
                  variants=a.variants, sampling=a.sampling, seen=sorted(C.K.SEEN[a.label]), controls=controls,
                  job_id=os.environ["SLURM_JOB_ID"], seconds=time.monotonic() - t0))
    print("[ct-cpu] complete", flush=True)


if __name__ == "__main__":
    main()

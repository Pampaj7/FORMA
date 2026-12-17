#!/usr/bin/env python3
"""Control "Single FR embedding" (ctrlfr, POST HOC, DESCRIPTIVE): GPU embeddings of the synthetic held-out sets of the
calibration and of Ava-256, with the embedding chain of FORMA-Compact: ``eval_v3.main`` on ``zs_embed.py`` with the
arguments and env of ``experiments/ava256/conf_embed.py`` (``ARGS``, ``ENV``; the same as ``calib_ckpt.sbatch``). No step
reads GT.

    EXPERIMENTS_NV=--nv experiments/run.sh experiments/runs/evidence/posthoc/single_fr/sf_embed.py --set ava --arm ctrlfr_s1234   (sf.sbatch embed)

Sets: ``heldout`` = operators of ``datasets/V3_OPS_CACHE/heldout_calib`` (scale table and ``--dist_npz``
c3f/gt_sr.npz as in ``calib_ckpt.sbatch``: zs_embed reads only its names); ``ava`` = ``eval_view`` of the frozen spec
(operators, names.npz, table and rotation of the domain as in ``conf_embed.step_one``), all READ ONLY. Arms:
ctrlfr s1234 / s2345 (``epoch072_ema.pth``, the checkpoint of the development embeddings: ``fact_paired.MODELS``) and
factorized_s1234 as a check of the chain (sf.py calib: against the frozen Ava embeddings and against
``factorized/calib_heldout``). Outputs ``single_fr/embed/<set>/<arm>/embeddings.npz`` (outside git) and
``embed.json``; does not overwrite. One arm per process (the eval_v3 hooks are installed once).
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[4]
sys.path.insert(0, str(REPO / "experiments/ava256"))
OUT = THIS / "embed"
SPEC = REPO / "experiments/ava256/spec/ava256.json"                      # frozen test: read only
RUNS = REPO / "experiments/runs/evidence/trainer_v3/ablations/c3f_runs"
HELD = REPO / "datasets/V3_OPS_CACHE/heldout_calib"
GT_SR = REPO / "experiments/runs/evidence/trainer_v3/ablations/c3f/gt_sr.npz"
CTRL = {"ctrlfr_s1234": RUNS / "ctrlfr", "ctrlfr_s2345": RUNS / "ctrlfr_s2345"}
CHECK = "factorized_s1234"


def checkpoint(arm: str, s: dict) -> Path:
    """ctrlfr: the only ``epoch072_ema.pth`` of the run; factorized_s1234: the one of the frozen spec."""
    import conf_common as cc
    if arm == CHECK:
        return cc.rp(s["columns"]["models"][arm]["checkpoint"])
    hits = sorted(CTRL[arm].glob("v3_*/checkpoints/epoch072_ema.pth"))
    if len(hits) != 1:
        raise SystemExit(f"{arm}: {len(hits)} epoch072_ema.pth in {CTRL[arm]}")
    return hits[0]


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("Data and weights may only be read in Slurm")
    p = argparse.ArgumentParser()
    p.add_argument("--set", required=True, choices=("heldout", "ava"))
    p.add_argument("--arm", required=True, choices=(*CTRL, CHECK))
    a = p.parse_args()
    import numpy as np
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("embedding without GPU: zs_embed would fall back to the CPU")
    import conf_common as cc
    import conf_embed as ce
    s = cc.load(SPEC)
    ck = checkpoint(a.arm, s)
    sha = cc.sha256(ck)
    if a.arm == CHECK and sha != s["columns"]["models"][CHECK]["checkpoint_sha256"]:
        raise SystemExit(f"{ck}: sha256 {sha} different from the spec")
    out = OUT / a.set / a.arm / "embeddings.npz"
    if out.exists():
        raise SystemExit(f"{out}: already present, not overwritten")
    sys.path.insert(0, str(ce.TRAINER))
    if a.set == "ava":
        root, items = ce.ops_root(s, "eval_view"), ce.items_of(s, "eval_view")
        have = sorted(q.name for q in (root / "ops").glob("*.npz") if not q.name.startswith("."))
        if have != sorted(q.name for _, _, q in items):
            raise SystemExit(f"operators {len(have)} versus {len(items)} meshes of the test")
        table, data, names = cc.rp(s["embed"]["sets"]["eval_view"]["scale_table"]), root / "ops", root / "names.npz"
        dom, rsrc = ce.domain_rotation(s, table)
    else:
        if not (HELD / ".staged").exists():
            raise SystemExit(f"held-out not staged ({HELD})")
        table, data, names = HELD / "scale_table.npz", HELD / "ops", GT_SR
        dom, rsrc = "bfm, ict, gnm", "e12/frames.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    os.environ.update(ce.ENV, FORMA_V3_SCALE_TABLES=str(table))
    import eval_v3
    t0 = time.time()
    sys.argv = [eval_v3.__file__, "--", str(ce.ZS_EMBED), "--model_path", str(ck), "--data_dir", str(data),
                "--dist_npz", str(names), *ce.ARGS, "--embeddings_out", str(out)]
    with torch.no_grad():
        eval_v3.main()
    with np.load(out, allow_pickle=True) as z:
        keys = sorted(zip([str(x) for x in z["subjects"]], [str(x) for x in z["topologies"]]))
        Z = np.asarray(z["Z"])
        ckz = str(z["checkpoint"])
    if Path(ckz).resolve() != ck.resolve() or not np.isfinite(Z).all():
        raise SystemExit(f"{out}: checkpoint {ckz} or non-finite embeddings")
    if a.set == "ava" and keys != sorted((x, t) for x, t, _ in items):
        raise SystemExit(f"{out}: meshes different from those of the test")
    rep = {"set": a.set, "arm": a.arm, "meshes": len(keys), "Z_shape": list(Z.shape), "checkpoint": str(ck),
           "checkpoint_sha256": sha, "scale_table": str(table), "scale_table_sha256": cc.sha256(table),
           "domain": dom, "rotation_source": rsrc, "ops": str(data), "dist_npz_names": str(names),
           "args": list(ce.ARGS), "env": ce.ENV, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
           "seconds": time.time() - t0, "npz": str(out), **cc.stamp()}
    cc.atomic_json(out.parent / "embed.json", rep)
    print("[sf-embed] " + json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()

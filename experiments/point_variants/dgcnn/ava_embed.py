#!/usr/bin/env python3
"""FORMA-DGCNN Compact on Ava-256 (DESCRIPTIVE, ``experiments/point_variants/PREREG_dgcnn_ava.md`` sec. 1 and 3.5): embedding
[s, u] of one seed on the 1,200 meshes of ``eval_view``, with the chain of ``experiments/ava256/conf_embed.py`` (``step_one``:
``eval_v3.main`` on ``zs_embed.py``, arguments ``ARGS`` and ``ENV``, scale table and domain rotation of the test's
spec) but ``--device cpu`` and ``native`` sampling as the development embeddings of the point arms
(``backbone_ablation/cpu/cpu_calib.py``). Operators and ``names.npz`` of the test READ-only (``dgcnn_pure`` reads
only vertices and faces). No step reads GT. One seed per process (the eval_v3 hooks are installed once).

    experiments/run.sh experiments/point_variants/dgcnn/ava_embed.py --seed 1234      (ava.sbatch)
    experiments/run.sh experiments/point_variants/dgcnn/ava_embed.py --seed 1234 --open   (FORMA-DGCNN-Open, open_mm.sbatch)

Outputs: ``experiments/runs/evidence/posthoc/dgcnn/ava/embed/<column>/embeddings.npz`` (zs_embed format) and ``embed.json``
(checkpoint and sha256, table, domain, meshes, non-finite embeddings). Nothing under ``ava256_conf``. With ``--open``:
checkpoint and c from ``<run>/dev_eval_native/calib_e230.json`` (open_dgcnn_eval.sbatch, PREREG_dgcnn_open_ava.md sec. 2),
outputs in ``<OPEN_BASE>/ava/embed/dgcnnopen_s<seed>`` (sec. 7). Configuration of the Open model, shared with dg_ava.py,
dg_ma.py and famos.sbatch (same variables): ``DG_OPEN_RUNS`` ("1234=<run>,2345=<run>", default the two runs of
release_open_dgcnn_geom), ``DG_OPEN_EPOCH`` (default 230), ``DG_OPEN_OUT`` (= OPEN_BASE, default
``experiments/runs/evidence/dgcnn_open``; the acceptance test uses a smoke folder).
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[2]
sys.path.insert(0, str(REPO / "experiments/ava256"))
OUT = REPO / "experiments/runs/evidence/posthoc/dgcnn/ava/embed"
SPEC = REPO / "experiments/ava256/spec/ava256.json"
CALIB = REPO / "experiments/runs/evidence/backbone_ablation/compact/calib"
# FORMA-DGCNN-Open (experiments/massive/PREREG_dgcnn_open_ava.md): run per seed, epoch of the final EMA checkpoint, output root
OPEN_RUNS = {int(s): Path(r) if Path(r).is_absolute() else REPO / r for s, r in
             (x.split("=") for x in os.environ.get("DG_OPEN_RUNS", "1234=experiments/runs/massive_release/release_open_dgcnn_geom,"
                                                   "2345=experiments/runs/massive_release/release_open_dgcnn_geom_s2345").split(","))}
OPEN_EPOCH = os.environ.get("DG_OPEN_EPOCH", "230")
OPEN_BASE = Path(os.environ.get("DG_OPEN_OUT", REPO / "experiments/runs/evidence/dgcnn_open"))
OPEN_BASE = OPEN_BASE if OPEN_BASE.is_absolute() else REPO / OPEN_BASE
OUT_OPEN = OPEN_BASE / "ava/embed"
OPEN_FAMOS = OPEN_BASE / "famos"           # famos.sbatch open: results.json and latents, <OPEN_FAMOS>/<tag>/


def open_variant(seed: int) -> str:
    """Variant of the Open embedding tag (open_dgcnn_eval.sbatch: factorized + run name without _)."""
    return "factorized" + OPEN_RUNS[seed].name.replace("_", "")


def seeds_tag(seeds) -> str:
    return "_".join(f"s{s}" for s in seeds)


def column(seed: int, open_: bool = False) -> str:
    return f"dgcnnopen_s{seed}" if open_ else f"factorizeddgcnnpurenative_s{seed}"   # Compact: as bb_compact.MODELS


def calib_path(seed: int, open_: bool = False) -> Path:
    """calib.json of the seed: Compact from backbone_ablation/compact/calib, Open from the run (open_dgcnn_eval.sbatch)."""
    if open_:
        return OPEN_RUNS[seed] / "dev_eval_native" / f"calib_e{OPEN_EPOCH}.json"
    return CALIB / column(seed) / "calib.json"


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("Data and weights may only be read in Slurm")
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True, choices=(1234, 2345, 3456))
    p.add_argument("--open", action="store_true", help="FORMA-DGCNN-Open (OPEN_RUNS) instead of the Compact")
    a = p.parse_args()
    import numpy as np
    import torch
    threads = int(os.environ.get("DG_THREADS", "1"))      # 1 thread: ~6 s per mesh on CPU (job <job>)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_available()
    import conf_common as cc
    import conf_embed as ce
    s = cc.load(SPEC)
    st = s["embed"]["sets"]["eval_view"]
    cal = json.loads(calib_path(a.seed, a.open).read_text())
    ck = Path(cal["checkpoint"])
    got = cc.sha256(ck)
    if got != cal["sha256_checkpoint"]:
        raise SystemExit(f"sha256 of the checkpoint {got}, expected {cal['sha256_checkpoint']}")
    root = ce.ops_root(s, "eval_view")
    items = ce.items_of(s, "eval_view")
    have = sorted(q.name for q in (root / "ops").glob("*.npz") if not q.name.startswith("."))
    if have != sorted(q.name for _, _, q in items):
        raise SystemExit(f"operators {len(have)} against {len(items)} meshes of the test")
    table = cc.rp(st["scale_table"])
    sys.path.insert(0, str(ce.TRAINER))
    dom, rsrc = ce.domain_rotation(s, table)
    out = (OUT_OPEN if a.open else OUT) / column(a.seed, a.open) / "embeddings.npz"
    if out.exists():
        raise SystemExit(f"{out}: already present, not overwriting")
    out.parent.mkdir(parents=True, exist_ok=True)
    os.environ.update(ce.ENV, FORMA_V3_SCALE_TABLES=str(table))
    import eval_v3
    t0 = time.time()
    sys.argv = [eval_v3.__file__, "--", str(ce.ZS_EMBED), "--model_path", str(ck), "--data_dir", str(root / "ops"),
                "--dist_npz", str(root / "names.npz"), *ce.ARGS, "--device", "cpu", "--embeddings_out", str(out)]
    with torch.no_grad():
        eval_v3.main()
    with np.load(out, allow_pickle=True) as z:
        keys = sorted(zip([str(x) for x in z["subjects"]], [str(x) for x in z["topologies"]]))
        Z = np.asarray(z["Z"])
        ckz = str(z["checkpoint"])
    if keys != sorted((x, t) for x, t, _ in items) or Path(ckz).resolve() != ck.resolve():
        raise SystemExit(f"{out}: meshes or checkpoint differ from the expected ones")
    import point_v3
    rep = {"seed": a.seed, "column": column(a.seed, a.open), "meshes": len(keys), "Z_shape": list(Z.shape),
           "nonfinite_meshes": int((~np.isfinite(Z).all(1)).sum()), "checkpoint": str(ck), "checkpoint_sha256": got,
           "c_median": cal["c_median"], "scale_table": st["scale_table"], "scale_table_sha256": cc.sha256(table),
           "domain": dom, "rotation_source": rsrc, "ops": str(root / "ops"), "args": list(ce.ARGS) + ["--device", "cpu"],
           "env": ce.ENV, "torch_threads": threads, "sampling": "native", "eval_seed": point_v3.EVAL_SEED, "torch": torch.__version__,
           "seconds": time.time() - t0, "npz": str(out), **cc.stamp()}
    cc.atomic_json(out.parent / "embed.json", rep)
    print("[dg-ava-embed] " + json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()

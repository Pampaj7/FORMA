#!/usr/bin/env python3
"""Step 1 of v3_work/trainer/slurm/calib_ckpt.sbatch on CPU: held-out embeddings (eval_v3 + zs_embed, same arguments)
with ``--device cpu`` and, for the point arms, the reconstructed CUDA sampling (cuda_sampling.py, as bb_cpu). Step
2 (fact_calib.py calib-ckpt) is the paper one, in cpu.sbatch. Slurm only.

    experiments/run.sh experiments/backbone_ablation/cpu/cpu_calib.py --ckpt <epoch072_ema.pth> --emb <dir>/embeddings.npz
"""
import argparse
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OPS = REPO / "datasets/V3_OPS_CACHE/heldout_calib"
GT = REPO / "experiments/runs/evidence/trainer_v3/ablations/c3f/gt_sr.npz"


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("Data and weights may only be read in Slurm")
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--emb", required=True)
    p.add_argument("--sampling", choices=("native", "cuda_replay"), default="cuda_replay")
    a = p.parse_args()
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_available()
    if not (OPS / ".staged").exists():
        raise SystemExit(f"held-out not staged ({OPS})")
    os.environ.update(FORMA_V3_SCALE_TABLES=str(OPS / "scale_table.npz"), FORMA_V3_FACTORIZED_OUT="full",
                      FORMA_EVAL_SCENARIOS="clean")
    sys.path.insert(0, str(REPO / "v3_work/trainer"))
    import eval_v3
    if a.sampling == "cuda_replay":
        sys.path.insert(0, str(HERE))
        from cuda_sampling import install
        install()
    sys.argv = ["eval_v3.py", "--", str(REPO / "experiments/zs3dmm/zs_embed.py"),
                "--model_path", a.ckpt, "--checkpoint_selector", "best_by_clean", "--data_dir", str(OPS / "ops"),
                "--dist_npz", str(GT), "--subject_split", "all", "--eval_fraction", "0.2", "--max_subjects", "0",
                "--max_meshes_per_subject_eval", "10", "--preload_workers", "8", "--pair_mode", "cross_topology",
                "--seed", "1234", "--device", "cpu", "--embeddings_out", a.emb]
    eval_v3.main()


if __name__ == "__main__":
    main()

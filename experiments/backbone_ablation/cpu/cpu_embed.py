#!/usr/bin/env python3
"""Part A (PLAN_v2.md) on CPU: [s, u] embeddings of an e072 checkpoint of the Compact recipe on the dev views, with the
SAME selection and the SAME operators as the GPU embeddings of FORMA-Compact s1234 (eval_body.sh, steps form and fvn).
Copy of experiments/runs/massive_final/peek/bb_cpu/cpu_embed.py (forward of zs_embed / eval_v3 unchanged), with the Compact
reference in place of the pilot S one. Slurm only.

    experiments/run.sh experiments/backbone_ablation/cpu/cpu_embed.py hifi3d --arm factorizedpointnetpure --seed 2345 --sampling cuda_replay

Output: ``<root>/<view>/data_<x>/scale_v3<V>fulle072_embed/zs_zeroshot/embeddings.npz`` with V = arm (+ ``s<seed>``),
i.e. where ``fact_paired.embeddings`` (bb_compact.py) and ``dev_eval.py score`` look for them. FaceVerse: the operators are
the flipped ones of Compact (``_flip_embed``); the name stays ``_embed`` because dev_eval wants the exact tag.
A different ``--root`` (tests): same structure under that folder. On the reference checkpoint, max |dZ| against the GPU
embeddings is also recorded.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EV = REPO / "experiments/runs/evidence"
C3F_EVAL = EV / "trainer_v3/ablations/c3f_eval"
FVN = EV / "faceverse_neutral"
RUNS = EV / "trainer_v3/ablations/c3f_runs"
# view -> (default root, subfolder, reference tag, scale table)
VIEWS = {"hifi3d": (C3F_EVAL, "form_hifi", "scale_v3factorizedfulle072_embed", EV / "trainer_v3/factorized/scale_tables/hifi3d_eval.npz"),
         "facescape": (C3F_EVAL, "form_devfs", "scale_v3factorizedfulle072_embed", EV / "trainer_v3/factorized/scale_tables/devfs_eval.npz"),
         "faceverse": (C3F_EVAL, "form_fv_expr", "scale_v3factorizedfulle072_flip_embed", EV / "trainer_v3/factorized/scale_tables/fv_expr.npz"),
         "faceverse_neutral": (FVN, "embed", "scale_v3factorizedfulle072_flip_embed", FVN / "scale_tables/fv_eval.npz")}


def ckpt_of(arm: str, seed: int) -> Path:
    d = RUNS / (arm if seed == 1234 else f"{arm}_s{seed}")
    hits = sorted(d.glob("v3_*/checkpoints/epoch072_ema.pth"))
    if len(hits) != 1:
        raise SystemExit(f"{d}: {len(hits)} checkpoint epoch072_ema.pth")
    return hits[0]


# screening arms without operators (experiments/point_variants/PREREG_point.md): native sampling ONLY, and the tag
# says so (<arm>native[s<seed>], as bb_compact.NATIVE): never overwritten by another evaluation
NATIVE = ("factorizedpnctrlpure", "factorizedpnstratpure", "factorizedpnfourierpure", "factorizedbpspure",
          "factorizeddgcnnpure")


def variant(arm: str, seed: int) -> str:
    # as bb_compact.MODELS and fact_paired.MODELS
    return arm + ("native" if arm in NATIVE else "") + ("" if seed == 1234 else f"s{seed}")


def ordered_map(fn, records, workers):
    if workers == 1:
        return list(map(fn, records))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, records))


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("Data and weights may only be read in Slurm")
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if torch.cuda.is_available():
        raise SystemExit("CPU job unexpectedly exposes CUDA")
    ap = argparse.ArgumentParser()
    ap.add_argument("view", choices=VIEWS)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--tag", default="", help="V of the tag (default: arm + s<seed>)")
    ap.add_argument("--root", type=Path, default=None, help="root of the outputs (default: the paper's one)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--sampling", choices=("native", "cuda_replay"), default="cuda_replay")
    # FORMA-DGCNN-Open (experiments/massive/open_dgcnn.sh): any checkpoint, selection from the embeddings of another
    # reference (the FORMA-Open one: views and operators of its dev chain, FaceVerse without flip)
    ap.add_argument("--ckpt", type=Path, default=None, help="checkpoint (default: e072 of the arm and seed)")
    ap.add_argument("--ref-tag", default="", help="tag of the reference embeddings (default: the Compact one)")
    ap.add_argument("--out-tag", default="", help="output folder (default: scale_v3<V>fulle072_embed)")
    a = ap.parse_args()
    if (a.arm in NATIVE or a.ckpt) and a.sampling != "native":
        raise SystemExit(f"{a.arm}: --sampling native only (PREREG_point.md)")
    root0, subdir, ref_tag, table = VIEWS[a.view]
    ref_tag = a.ref_tag or ref_tag
    hits = list((root0 / subdir).glob(f"data_*/{ref_tag}/zs_zeroshot/embeddings.npz"))
    if len(hits) != 1:
        raise RuntimeError(f"Reference embeddings: {len(hits)}")
    ref = hits[0]
    key = dict(line.split("=", 1) for line in (ref.parent.parent / "eval_key.txt").read_text().splitlines())
    ops = Path(key["data_dir"])
    if not ops.is_dir():
        raise RuntimeError(f"Cached operators missing: {ops}")
    ckpt = a.ckpt or ckpt_of(a.arm, a.seed)
    V = a.tag or variant(a.arm, a.seed)
    os.environ["FORMA_V3_SCALE_TABLES"] = str(table)
    os.environ["FORMA_V3_FACTORIZED_OUT"] = "full"
    sys.path.insert(0, str(REPO / "v3_work/trainer"))
    import eval_v3
    sys.path.insert(0, str(REPO / "experiments/zs3dmm"))
    import zs_embed as zs
    base = zs.base
    if a.sampling == "cuda_replay":
        sys.path.insert(0, str(HERE))
        from cuda_sampling import install
        install()
    cli = ["--model_path", str(ckpt), "--data_dir", str(ops), "--dist_npz", key["dist_npz"],
           "--subject_split", "all", "--max_subjects", "0", "--max_meshes_per_subject_eval", "10",
           "--seed", key["eval_seed"], "--device", "cpu"]
    _, cargs = eval_v3._ckpt_args(cli)
    eval_v3.install(cargs)
    sys.argv = [__file__] + cli
    args = zs.bd.parse_args()
    model_args = base._resolve_runtime_args(args, base.merge_run_args(ckpt, explicit_config_json=args.config_json))
    model_args.backbone = cargs.get("backbone", "diffusionnet")   # eval_v3 does not fill it (bb_cpu)
    base.seed_everything(int(model_args.seed))
    dataset = base.GTReadyDataset(model_args.data_dir)
    _, gt_idx = base.load_gt_distance_matrix(model_args.dist_npz, subject_re=base.SUBJECT_RE_ANY, dtype=np.float64)
    smap = base.build_subject_map(dataset.files, subject_re=base.SUBJECT_RE_ANY)
    subjects = sorted(s for s in smap if s in gt_idx)
    _, _, target = base._select_subject_subset(subjects=subjects, subject_split="all", eval_fraction=args.eval_fraction,
                                               seed=model_args.seed, max_subjects=0)
    plan = base.build_eval_plan(subj_map=smap, eval_subjects=target,
                                max_meshes_per_subject_eval=model_args.max_meshes_per_subject_eval, seed=model_args.seed)
    records = base.build_sample_eval_records(dataset=dataset, eval_plan=plan, eval_subjects=target, sample_cache=None)
    # selection and order must be those of the Compact GPU embeddings
    with np.load(ref, allow_pickle=True) as z:
        assert [(r.subject_id, r.topology_label) for r in records] == \
            list(zip(z["subjects"].astype(str), z["topologies"].astype(str)))
        assert [Path(dataset.files[int(r.dataset_idx)]).name for r in records] == [Path(str(f)).name for f in z["files"]]
        ref_Z, ref_ck = z["Z"].copy(), Path(str(z["checkpoint"]))
    print(f"[cpu] selection verified: subjects={len(target)} meshes={len(records)} ckpt={ckpt}", flush=True)
    model = base.build_model(args=model_args, device=torch.device("cpu"))
    model.load_state_dict(base.load_checkpoint_bundle(ckpt)["state_dict"], strict=True)
    model.eval()

    def encode(record):
        with torch.no_grad():
            sample = base.sample_to_device(dataset[int(record.dataset_idx)], device=torch.device("cpu"))
            z, _ = base.forward_model(model=model, sample_dict=sample, V_in=sample["verts"], return_gate_info=False,
                                      add_noise=False)
            return z.squeeze(0).numpy().copy()
    t0 = time.monotonic()
    Z = np.stack(ordered_map(encode, records, a.workers))
    elapsed = time.monotonic() - t0
    assert np.isfinite(Z).all()
    out = (a.root or root0) / subdir / ref.parent.parent.parent.name / (a.out_tag or f"scale_v3{V}fulle072_embed") / "zs_zeroshot" / "embeddings.npz"
    prev = out.parent.parent / "cpu_embed.json"
    if prev.exists() and json.loads(prev.read_text()).get("sampling") != a.sampling:
        raise SystemExit(f"{out}: already written with another sampling ({prev}), not overwriting")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name("embeddings.tmp.npz")
    np.savez(tmp, Z=Z.astype(np.float32), subjects=np.asarray([r.subject_id for r in records], dtype="U16"),
             topologies=np.asarray([r.topology_label for r in records], dtype="U16"),
             files=np.asarray([str(dataset.files[int(r.dataset_idx)]) for r in records]), checkpoint=str(ckpt))
    tmp.replace(out)
    info = dict(arm=a.arm, seed=a.seed, tag=V, view=a.view, backbone=model_args.backbone, sampling=a.sampling,
                device="cpu", n=len(records), seconds=elapsed, workers=a.workers,
                parameters=sum(p.numel() for p in model.parameters()), checkpoint=str(ckpt), ops=str(ops),
                reference=str(ref), output=str(out), job=os.environ["SLURM_JOB_ID"])
    if ref_ck.resolve() == ckpt.resolve():           # test: the same checkpoint as the GPU reference
        info["max_abs_dZ_vs_gpu"] = float(np.max(np.abs(Z - ref_Z)))
    (out.parent.parent / "cpu_embed.json").write_text(json.dumps(info, indent=1) + "\n")
    print("[cpu-result] " + json.dumps(info), flush=True)


if __name__ == "__main__":
    main()

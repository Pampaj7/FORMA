#!/usr/bin/env python3
"""Massive models (``experiments/runs/massive_release``): calibration of the d_P constant c BEFORE any evaluation.

    EXPERIMENTS_NV=--nv experiments/run.sh experiments/massive_eval/me_calib.py --model main|open        (me.sbatch, step calib; GPU)

Paper method (``fact_calib.calib_one``): pairs of the SAME domain, different identities, different labels (topologies),
no crop; d_P,model = ||u_i - u_j|| x dp_per_unit (``fact_calib.dp_of``: for the stream it must coincide
with ``targets.gt_unit("sr")``); c = median(d_P,GT) / median(d_P,model), sensitivity c_LS = sum(g m) / sum(m^2),
c per domain. Held-out: the synthetic identities of the model's TRAINING GENERATORS (sources of the checkpoint's
``--stream-sources`` minus FaMoS, which is not a generator) in the monitoring held-out set ``datasets/MASSIVE_HELDOUT``
(``experiments/massive/heldout.json``: reserved seeds, never in training). Views: ``heldout.load_heldout``; embedding
``heldout.embed`` (the same service as the training samples, without rotation or noise, EMA weights); d_P,GT =
||sr_i - sr_j|| / sqrt(A) (``heldout.metrics``). PRIMARY: neutral views only (the paper's calibration views are
identity meshes); ``with_expressions`` sensitivity: also the views with expression (same identity GT).
Outputs: ``experiments/runs/evidence/massive_eval/calib/<model>.json`` (c, sha256 of checkpoint, held-out set and embeddings) and the
embeddings in ``experiments/runs/massive_eval/calib/<model>.npz`` (outside git). No test domain.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[1]
for _p in (REPO / "experiments/massive", REPO / "v3_work/trainer/tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import heldout as H  # noqa: E402  (read-only; puts trainer and stream on sys.path)

RUNS = REPO / "experiments/runs/massive_release"
HELDOUT = REPO / "datasets/MASSIVE_HELDOUT"
EV = REPO / "experiments/runs/evidence/massive_eval"
WORK = REPO / "experiments/runs/massive_eval"
# model -> (run folder, epoch of the final checkpoint = last EMA, design notes (not included) / 22.6)
MODELS = {"main": ("main_a100", 330), "open": ("release_open", 230)}


def checkpoint(model: str) -> Path:
    run, ep = MODELS[model]
    hits = sorted((RUNS / run / "runs").glob(f"v3_*/checkpoints/epoch{ep:03d}_ema.pth"))
    if len(hits) != 1:
        raise SystemExit(f"{model}: {len(hits)} epoch{ep:03d}_ema.pth in {RUNS / run}")
    return hits[0]


def generators(ckpt: Path) -> list[str]:
    """Training sources of the checkpoint (``--stream-sources``) minus FaMoS: the synthetic generators."""
    import torch
    import sources as S
    args = torch.load(ckpt, map_location="cpu", weights_only=False)["args"]
    return [d for d in S.parse_sources(str(args["stream_sources"])) if d != "famos"]


def calib(Z: np.ndarray, rows: list, gt: dict, dpu: float, sqA: float, doms: list, expr: bool) -> dict:
    """The ``fact_calib.calib_one`` rule on the held-out views."""
    key = np.asarray([r["key"] for r in rows])
    dom = np.asarray([r["domain"] for r in rows])
    lab = np.asarray([r["label"] for r in rows])
    neutral = np.asarray([r["expr"] == "neutral" for r in rows])          # view tag: "neutral" | "expr"
    ok = (lab != "crop") & (np.ones(len(rows), bool) if expr else neutral)
    sr = np.stack([gt[k]["sr"] for k in key])
    u = Z[:, 1:]
    i, j = np.triu_indices(len(rows), 1)
    keep = ok[i] & ok[j] & (dom[i] == dom[j]) & (key[i] != key[j]) & (lab[i] != lab[j])
    i, j = i[keep], j[keep]
    m = np.linalg.norm(u[i] - u[j], axis=1) * dpu
    t = np.linalg.norm(sr[i] - sr[j], axis=1) / sqA
    out = {"n_views": int(ok.sum()), "n_pairs": int(len(i)), "median_dP_gt": float(np.median(t)),
           "median_dP_model": float(np.median(m)), "c_median": float(np.median(t) / np.median(m)),
           "c_ls": float((t * m).sum() / (m * m).sum())}
    for d in doms:
        k = dom[i] == d
        out[f"c_median_{d}"] = float(np.median(t[k]) / np.median(m[k])) if k.any() else float("nan")
        out[f"n_pairs_{d}"] = int(k.sum())
    return out


def main() -> None:
    import fact_calib as fc
    import sources as S
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    t0 = time.time()
    ck = checkpoint(a.model)
    doms = generators(ck)
    out = EV / "calib" / f"{a.model}.json"
    if out.exists():
        raise SystemExit(f"{out} already exists: c is fixed once, before the evaluation")
    Hd = H.load_heldout(HELDOUT, doms)
    Hd["root"] = HELDOUT
    if sorted({r["domain"] for r in Hd["rows"]}) != sorted(doms):
        raise SystemExit(f"held-out: domains {sorted({r['domain'] for r in Hd['rows']})}, expected {sorted(doms)}")
    Z, info = H.embed(ck, Hd, a.device)
    if not np.isfinite(Z).all():
        raise SystemExit("non-finite embeddings")
    emb = WORK / "calib" / f"{a.model}.npz"
    emb.parent.mkdir(parents=True, exist_ok=True)
    np.savez(emb, Z=Z, key=np.asarray([r["key"] for r in Hd["rows"]]), domain=np.asarray([r["domain"] for r in Hd["rows"]]),
             label=np.asarray([r["label"] for r in Hd["rows"]]), expr=np.asarray([r["expr"] for r in Hd["rows"]]),
             checkpoint=str(ck))
    dpu = fc.dp_of(ck)
    sqA = float(np.sqrt(S.Unified().A))
    prim = calib(Z, Hd["rows"], Hd["gt"], dpu, sqA, doms, expr=False)
    sens = calib(Z, Hd["rows"], Hd["gt"], dpu, sqA, doms, expr=True)
    import torch
    rep = {"model": a.model, "checkpoint": str(ck.relative_to(REPO)), "sha256_checkpoint": fc.sha256(ck),
           "epoch": info["epoch"], "steps": info["epoch"] * info["steps_per_epoch"], "head": info["head"],
           "generators": doms, "dp_per_unit": dpu, **prim, "with_expressions": sens,
           "heldout": str(HELDOUT.relative_to(REPO)), "sha256_heldout_json": fc.sha256(HELDOUT / "heldout.json"),
           "embeddings": str(emb.relative_to(REPO)), "sha256_embeddings": fc.sha256(emb),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "definition": "fact_calib.calib_one on the held-out set of the massive run: same-domain pairs, different "
                         "identities and labels, no crop, neutral views only (sensitivity: with the expressions); c = "
                         "median(d_P GT) / median(||u_i - u_j|| x dp_per_unit), c_ls = least squares without intercept",
           "seconds": time.time() - t0}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1) + "\n")
    print(f"[me-calib] {a.model}: c {prim['c_median']:.4f} (LS {prim['c_ls']:.4f}; with expressions "
          f"{sens['c_median']:.4f}), {prim['n_pairs']} pairs over {prim['n_views']} views, "
          + ", ".join(f"{d} {prim[f'c_median_{d}']:.3f}" for d in doms) + f" -> {out}", flush=True)


if __name__ == "__main__":
    main()

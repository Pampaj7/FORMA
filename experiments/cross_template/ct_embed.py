#!/usr/bin/env python3
"""[s, u] embedding of the four encoders on the meshes of the cross-template benchmark (PLAN.md sect. 5), on CPU.

    v3_work/unified_gt/run.sh experiments/cross_template/ct_embed.py --source hifi3d --variant common --workers 16
    v3_work/unified_gt/run.sh experiments/cross_template/ct_embed.py --source hifi3d --variant full --control --workers 16

Serving like the stream and like ``figures/scripts/teaser_A.py:embed`` (copied, not imported: no writes into
paper/): ``views.make_view`` (original, k_eig 128, fp32 eigenvectors, area_factor 1: the meshes are already in mm in the canonical
frame, outward normals, NO flip), ``StreamConsumer.materialize`` with the ``args`` of each checkpoint
(global input, R = identity), ``forward_model`` in eval without noise (``heldout.embed``). The operators are
computed once per mesh and serve the four models.

Models (``MODELS``): FORMA-Compact s1234 and s2345 (C3F, epoch 072 EMA, c of ``factorized_calibration.csv``),
FORMA-Full (main massive model e330, c of ``massive_eval/calib/main.json``), FORMA-Open (e230, ``calib/open.json``);
sha256 of the massive models checked against the json.

Output: ``datasets/CROSS_TEMPLATE/embeddings/<source>_<variant>.npz`` (``names`` = <sid>__<template>, ``hash`` =
sha1 of the bytes of the mesh, ``Z_<model>``); only the new or changed meshes are recomputed (PLAN E7).

``--control`` (``full`` variant): the NATIVE originals of the view (all the subjects with the native mesh written) recomputed this way against the
published embeddings of the chain of the paper (steps ``form`` / ``fvn``), maximum deviation per model in
``experiments/runs/evidence/cross_template/embed_control_<source>.json``. Compact on FaceVerse: the paper used the flipped
faces (``_flip_embed``), so the check for Compact on FaceVerse is also done with the flipped faces (check
only; the analysis always uses the outward normals).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import ct_common as K

for _p in (K.REPO / "experiments/massive", K.REPO / "v3_work/stream", K.REPO / "v3_work/trainer/tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

EMB_DIR = K.DATA / "embeddings"
CALIB_CSV = K.REPO / "experiments/runs/evidence/trainer_v3/factorized_calibration.csv"
CALIB_M = K.REPO / "experiments/runs/evidence/massive_eval/calib"
MODELS = ("compact_s1234", "compact_s2345", "full", "open")
LABEL = {"compact_s1234": "FORMA-Compact s1234", "compact_s2345": "FORMA-Compact s2345", "full": "FORMA-Full",
         "open": "FORMA-Open"}
# published embeddings for the check: (folder of the view, arm tag, compact suffix)
PUB = {"hifi3d": K.REPO / "experiments/runs/evidence/trainer_v3/ablations/c3f_eval/form_hifi",
       "facescape": K.REPO / "experiments/runs/evidence/trainer_v3/ablations/c3f_eval/form_devfs",
       "faceverse": K.REPO / "experiments/runs/evidence/faceverse_neutral/embed"}
PUB_TAG = {"compact_s1234": "scale_v3factorizedfulle072", "compact_s2345": "scale_v3factorizeds2345fulle072",
           "full": "scale_v3factorizedmassmainfulle330", "open": "scale_v3factorizedmassopenfulle230"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def calibrations() -> dict:
    """{model: {checkpoint, c, dp_per_unit}} (c_median, fixed beforehand: paper and massive_eval/calib)."""
    rows = {r["key"]: r for r in csv.DictReader(open(CALIB_CSV))}
    out = {}
    for m, key in (("compact_s1234", "factorized_s1234"), ("compact_s2345", "factorized_s2345")):
        r = rows[key]
        out[m] = {"checkpoint": r["checkpoint"], "c": float(r["c_median"]), "dp_per_unit": float(r["dp_per_unit"])}
    for m, key in (("full", "main"), ("open", "open")):
        cal = json.loads((CALIB_M / f"{key}.json").read_text())
        out[m] = {"checkpoint": str(K.REPO / cal["checkpoint"]), "c": float(cal["c_median"]),
                  "dp_per_unit": float(cal["dp_per_unit"]), "sha256": cal["sha256_checkpoint"]}
    return out


_M: dict = {}


def load_models() -> dict:
    """Models in eval on CPU (once per process), with the serving parameters of their ``args``."""
    if _M:
        return _M
    import torch
    import heldout  # noqa: F401  (trainer and stream on sys.path, like teaser_A)
    import factorized_v3 as fz
    from model_v3 import build_model_v3
    torch.set_num_threads(1)
    for m, cal in calibrations().items():
        ck = Path(cal["checkpoint"])
        if "sha256" in cal and sha256(ck) != cal["sha256"]:
            raise SystemExit(f"{ck}: sha256 different from the calibration")
        pack = torch.load(ck, map_location="cpu", weights_only=False)
        args = argparse.Namespace(**pack["args"])
        model = build_model_v3(args, torch.device("cpu"))
        model.load_state_dict(pack["state_dict"], strict=True)
        model.eval()
        fz.set_output(model, "full")
        serve = SimpleNamespace(input_norm=args.input_norm, area_weights=args.area_weights,
                                global_unit_mm=args.global_unit_mm, global_ops=args.global_ops)
        _M[m] = (model, serve, getattr(model, "area_weights", "mass") == "smooth")
    return _M


def embed_mesh(V: np.ndarray, F: np.ndarray, name: str) -> dict:
    """{model: Z} of a mesh (V mm in the canonical frame, F with the desired orientation)."""
    import torch
    import views as VW
    from consumer import StreamConsumer
    from model_v3 import to_device
    from robustness.model_helpers import forward_model
    arr, meta = VW.make_view(V, F, "original", 128, "fp32", 0, area_factor=1.0)
    rd = SimpleNamespace(view=lambda g, v, a=arr: a, groups=[{"key": name, "views": [meta]}], path=name, seq=0)
    out = {}
    with torch.no_grad():
        for m, (model, serve, smooth) in load_models().items():
            s = StreamConsumer.materialize(serve, rd, 0, 0, [0.0, 0.0, 0.0], 1.0)
            z, _ = forward_model(model=model, sample_dict=to_device(s, torch.device("cpu"), True, smooth),
                                 V_in=s["verts"], return_gate_info=False, add_noise=False)
            out[m] = z.squeeze(0).double().numpy()
    out["n_view"] = int(meta["n"])
    return out


def _task(task: tuple) -> tuple:
    path, flip = task
    t0 = time.time()
    V, F = K.load_mesh(path)
    if flip:
        F = np.ascontiguousarray(F[:, ::-1])
    try:
        return path.stem, embed_mesh(V, F, path.stem), time.time() - t0, ""
    except Exception as exc:  # noqa: BLE001  (the mesh stays without embedding, with the message)
        return path.stem, None, time.time() - t0, f"{type(exc).__name__}: {exc}"


def run_pool(tasks: list, workers: int) -> list:
    load_models()                                   # before the fork: the processes inherit the models
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            return list(pool.imap(_task, tasks, chunksize=1))
    return [_task(t) for t in tasks]


def embed_source(source: str, variant: str, workers: int) -> None:
    out = EMB_DIR / f"{source}_{variant}.npz"
    paths = sorted(K.mesh_dir(source, variant).glob("*.npz"))
    hashes = {p.stem: K.mesh_hash(p) for p in paths}
    have = {}
    if out.exists():
        with np.load(out) as z:
            have = {k: z[k] for k in z.files}
    old = {str(n): k for k, (n, h) in enumerate(zip(have.get("names", []), have.get("hash", [])))
           if hashes.get(str(n)) == str(h)}
    todo = [p for p in paths if p.stem not in old]
    print(f"[ct-emb] {source}/{variant}: {len(todo)} meshes to do ({len(old)} already done and unchanged), {workers} processes",
          flush=True)
    t0 = time.time()
    res = run_pool([(p, False) for p in todo], workers)
    bad = [(n, e) for n, z, _, e in res if z is None]
    for n, e in bad:
        print(f"[ct-emb] FAILED {n}: {e}", flush=True)
    new = {n: z for n, z, _, _ in res if z is not None}
    names = [p.stem for p in paths if p.stem in old or p.stem in new]
    arrays = {"names": np.asarray(names), "hash": np.asarray([hashes[n] for n in names])}
    for m in MODELS:
        arrays[f"Z_{m}"] = np.stack([new[n][m] if n in new else have[f"Z_{m}"][old[n]] for n in names])
    arrays["n_view"] = np.asarray([new[n]["n_view"] if n in new else have["n_view"][old[n]] for n in names])
    K.C.save_npz(out, **arrays)
    secs = [s for _, _, s, _ in res]
    print(f"[ct-emb] {source}/{variant}: {len(new)} new, {len(bad)} failed, {time.time() - t0:.0f}s wall-clock, "
          f"{np.median(secs) if secs else 0:.1f}s per mesh (median, 4 models), {np.sum(secs) / 3600:.2f} core-hours",
          flush=True)


def published(source: str, m: str, flip: bool) -> dict:
    tag = PUB_TAG[m] + ("_flip" if flip else "")
    hits = sorted(PUB[source].glob(f"data_*/{tag}_embed/zs_zeroshot/embeddings.npz"))
    if not hits:
        return {}
    with np.load(hits[0], allow_pickle=True) as z:
        return {str(s): np.asarray(row, np.float64) for s, t, row in zip(z["subjects"], z["topologies"], z["Z"])
                if str(t) == "original"} | {"_file": str(hits[0].relative_to(K.REPO))}


def control(source: str, workers: int) -> None:
    nat = K.SOURCES[source][1]
    paths = sorted(K.mesh_dir(source, "full").glob(f"*__{nat}.npz"))
    sids = [p.stem.split("__")[0] for p in paths]
    flips = [False] + ([True] if source == "faceverse" else [])
    rep = {"source": source, "n": len(paths)}
    for flip in flips:
        res = run_pool([(p, flip) for p in paths], workers)
        for m in MODELS:
            if flip and not m.startswith("compact"):
                continue
            pub = published(source, m, flip)
            if not pub:
                rep[f"{m}{'_flip' if flip else ''}"] = "published embeddings missing"
                continue
            d = [np.abs(z[m] - pub[s]).max() for s, (_, z, _, _) in zip(sids, res) if z is not None and s in pub]
            rel = [np.linalg.norm(z[m] - pub[s]) / np.linalg.norm(pub[s]) for s, (_, z, _, _) in zip(sids, res)
                   if z is not None and s in pub]
            rep[f"{m}{'_flip' if flip else ''}"] = {"file": pub["_file"], "n": len(d), "max_abs": float(np.max(d)),
                                                    "median_abs": float(np.median(d)), "max_rel_l2": float(np.max(rel))}
    K.save_json(K.OUT / f"embed_control_{source}.json", rep)
    print(json.dumps(rep, indent=1), flush=True)


def main() -> None:
    K.threads1()
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--source", default="hifi3d")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--variant", default="common", choices=K.VARIANTS)
    p.add_argument("--control", action="store_true")
    a = p.parse_args()
    for s in a.source.split(","):
        control(s, a.workers) if a.control else embed_source(s, a.variant, a.workers)


if __name__ == "__main__":
    main()

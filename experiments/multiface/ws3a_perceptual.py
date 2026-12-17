#!/usr/bin/env python3
"""ArcFace and LPIPS on the Multiface renders, on the WS3a protocol pairs only.

The extractors are those of ``v2_work/phase0/perceptual_embed.py``, the renders come from
``ws3a_render.py``: it is the same protocol as ``experiments/baselines/perceptual_matrix.py``,
rewritten to work on a list of pairs instead of a matrix.

* ArcFace: embedding per view, mean over the 3 views, L2 renormalization, distance =
  1 - cosine.  It costs per MESH (8520 forward passes on onnxruntime CPU with three topologies), not per
  pair, hence the embeddings are cached on disk and the topology pairs reuse them
  — also between the ``clean`` round and the ``hard`` round, which share ``tracked``, ``remesh``
  and ``down``.  It does **not** go through ``perceptual_embed.ArcFaceExtractor``: see below.

ArcFace: fixed crop, no detector
--------------------------------
``perceptual_embed.ArcFaceExtractor`` queries the insightface detector and, when it does not
fire, falls back on a center crop of the whole image.  On the Multiface renders the detector
fails **7768 times out of 47742** (measured on the ``hard`` round), and the failures are not
scattered: they are all on ``noisy``.  Those 7768 distances are hence computed in
a different framing from the others, i.e. in another embedding space, inside the
same AUC table — and it is exactly the ``tracked->noisy`` cell that the hard round
wants to measure.

Here ``experiments/baselines/arcface_fixed.ArcFaceFixedCrop`` is used, the same class as WS1 and with
the same logic: the detector runs ONCE in calibration (``calibrate_arcface``), from
there the per-view median of its 5 landmarks is taken, ``face_align.estimate_norm`` derives
from it the 2x3 similarity towards the ``arcface_dst`` template and that transformation is
frozen and applied to all renders of that view, of any topology.  A single
embedding space, no fallback branch.  The calibration writes to
``renders/arcface_align.json`` the median landmarks, their IQR and the count of the
detector failures per topology, which is the number reported above.
* LPIPS: it is pairwise on the images and has no embedding to average, hence it costs per
  PAIR (8000 pairs x 3 views x configuration).  The renders of the current topology pair
  are kept in RAM as uint8 and go to the GPU in batches.

CLIP and DINOv2 are in the REMESH baselines and follow the same path as ArcFace
(embedding per view, mean, cosine): they are enabled by putting them in ``--extractors``.  They run
on the GPU and inline, one image at a time, hence they do not use ``--embed-workers``.

  experiments/submit.sh multiface/ws3a_perceptual.sbatch
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ws3a_common as common  # noqa: E402
import ws3a_render as render  # noqa: E402

sys.path.insert(0, str(common.EXPERIMENTS_DIR / "baselines"))
sys.path.insert(0, str(common.REPO_ROOT / "v2_work" / "phase0"))

import arcface_fixed  # noqa: E402

EMBEDDING_EXTRACTORS = ("arcface", "clip", "dinov2")

# Per-worker state when the embeddings are computed on multiple processes.
_EXTRACTOR = None
_RENDER_ROOT: Path | None = None
_PROBE = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out-root", type=Path, default=common.OUT_ROOT)
    p.add_argument("--extractors", type=str, default="arcface,lpips")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--yaws", type=str, default=",".join(str(y) for y in render.VIEW_YAWS))
    p.add_argument("--lpips-net", type=str, default="alex")
    p.add_argument("--lpips-size", type=int, default=256,
                   help="side to which the renders are downscaled for LPIPS")
    p.add_argument("--lpips-batch", type=int, default=64)
    p.add_argument("--embed-workers", type=int, default=1,
                   help="processes for the CPU extractors (ArcFace); 1 = inline")
    p.add_argument("--max-pairs-per-class", type=int, default=0,
                   help="0 = whole protocol; 50 = the 200 pairs of the speed test")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def load_render(out_root: Path, topology: str, name: str, yaw: float) -> np.ndarray:
    from PIL import Image

    path = render.render_path(out_root, topology, name, yaw)
    if not path.exists():
        raise FileNotFoundError(f"missing render: {path} (run ws3a_render.py first)")
    return np.asarray(Image.open(path).convert("RGB"))


def build_extractor(name: str, device: str, out_root: Path):
    from perceptual_embed import EXTRACTORS

    if name == "arcface":
        # No detector: the alignment transformation is the one frozen by the
        # calibration, one per view. It runs on onnxruntime CPU and does not want a torch device.
        return arcface_fixed.ArcFaceFixedCrop(
            arcface_fixed.load_transforms(arcface_fixed.calibration_path(out_root)))
    return EXTRACTORS[name](device=device)


def embed_render(extractor, img: np.ndarray, yaw: float) -> np.ndarray:
    """CLIP and DINOv2 know nothing about the view; fixed-crop ArcFace does.

    The face box depends on the yaw (the camera is fixed, but the face rotates), hence
    the calibrated transformation is one per view and must be chosen here.
    """
    return extractor(img, yaw) if getattr(extractor, "needs_yaw", False) else extractor(img)


def _init_embed_worker(name: str, device: str, out_root: Path) -> None:
    # onnxruntime tries to pin one thread per node core and fails inside the Slurm
    # cgroup; with multiple processes one thread per process is preferable anyway.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    global _EXTRACTOR, _RENDER_ROOT
    _EXTRACTOR = build_extractor(name, device, out_root)
    _RENDER_ROOT = out_root


def _embed_one(key):
    embedding = embed_render(_EXTRACTOR, load_render(_RENDER_ROOT, *key), key[2])
    # n_fallback is cumulative inside the worker: the parent sums the per-worker maxima.
    # None = the extractor has no fallback branch (ArcFaceFixedCrop), which is not the
    # same thing as having one and never taking it.
    return (render.render_name(*key), embedding, os.getpid(),
            getattr(_EXTRACTOR, "n_fallback", None))


# ------------------------------------------------------------ ArcFace calibration

def _init_probe_worker(out_root: Path) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    global _PROBE, _RENDER_ROOT
    _PROBE = arcface_fixed.ArcFaceDetectorProbe()
    _RENDER_ROOT = out_root


def _probe_one(key):
    kps = _PROBE.kps(load_render(_RENDER_ROOT, *key))
    return key, (None if kps is None else kps.tolist())


def calibrate_arcface(topologies: dict[str, list[str]], yaws, args) -> dict:
    """Detector pass on ALL renders: failure statistics and fixed crop.

    It is not a measurement step, it is the calibration of the crop: after it the detector is
    no longer queried.  Twin of ``experiments/baselines/perceptual_matrix.calibrate_arcface``
    -- same class, same json -- but on the (topology, mesh, view) keys of WS3a.
    """
    import json
    import multiprocessing as mp

    path = arcface_fixed.calibration_path(args.out_root)
    if path.exists() and not args.overwrite:
        data = json.loads(path.read_text())
        print(f"[arcface] calibration from cache: {path}", flush=True)
        report_detector(data)
        return data

    keys = [(topology, mesh, yaw)
            for topology, names in topologies.items() for mesh in names for yaw in yaws]
    workers = max(1, args.embed_workers)
    print(f"[arcface] calibration: detector on {len(keys)} renders with {workers} process(es)",
          flush=True)
    t0 = time.time()
    if workers == 1:
        _init_probe_worker(args.out_root)
        results = (_probe_one(k) for k in keys)
    else:
        ctx = mp.get_context("fork")
        pool = ctx.Pool(processes=workers, initializer=_init_probe_worker,
                        initargs=(args.out_root,))
        results = pool.imap_unordered(_probe_one, keys, chunksize=8)

    kps_by_yaw: dict[float, list] = {float(y): [] for y in yaws}
    stats = {t: {"n": 0, "n_failed": 0} for t in topologies}
    for i, ((topology, mesh, yaw), kps) in enumerate(results, start=1):
        stats[topology]["n"] += 1
        if kps is None:
            stats[topology]["n_failed"] += 1
        else:
            kps_by_yaw[float(yaw)].append(np.asarray(kps, dtype=np.float64))
        if i % 2000 == 0 or i == len(keys):
            print(f"[arcface] calibration {i}/{len(keys)} "
                  f"({i / max(time.time() - t0, 1e-9):.1f}/s)", flush=True)
    if workers > 1:
        pool.close()
        pool.join()

    stats["total"] = {"n": sum(v["n"] for v in stats.values()),
                      "n_failed": sum(v["n_failed"] for v in stats.values())}
    data = arcface_fixed.build_calibration(kps_by_yaw, stats)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"[arcface] calibration in {time.time() - t0:.0f}s -> {path}", flush=True)
    report_detector(data)
    return data


def report_detector(data: dict) -> None:
    """How many times the detector fails per topology, and on what the crop is calibrated."""
    stats = data["detector"]
    for topology, row in sorted(stats.items()):
        share = row["n_failed"] / max(row["n"], 1)
        print(f"[arcface] detector failed on {row['n_failed']:6d}/{row['n']:6d} renders "
              f"({share:6.1%}) — {topology}", flush=True)
    detected = {k: v["n_detected"] for k, v in data["views"].items()}
    print(f"[arcface] none of these is a fallback: the crop is fixed for all renders. "
          f"The landmark median however comes from the successful detections only, "
          f"{sum(detected.values())}/{stats['total']['n']} "
          f"({', '.join(f'{k}={v}' for k, v in sorted(detected.items()))}): the box is "
          f"calibrated on fewer topologies than those it is applied to.", flush=True)


def stage_embed(name: str, topologies: dict[str, list[str]], yaws, args) -> dict[str, np.ndarray]:
    """Embeddings per (topology, mesh, view), with an on-disk cache reusable across runs."""
    cache_path = args.out_root / "embeddings" / f"{name}.npz"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, np.ndarray] = {}
    if cache_path.exists() and not args.overwrite:
        with np.load(cache_path) as z:
            done = {k: z[k] for k in z.files}

    keys = [(topology, mesh, yaw)
            for topology, names in topologies.items() for mesh in names for yaw in yaws]
    todo = [k for k in keys if render.render_name(*k) not in done]
    if not todo:
        print(f"[embed:{name}] {len(keys)} embeddings already cached", flush=True)
        return done

    workers = max(1, args.embed_workers if name == "arcface" else 1)
    print(f"[embed:{name}] {len(todo)}/{len(keys)} to compute with {workers} process(es)", flush=True)
    t0 = time.time()

    if workers == 1:
        extractor = build_extractor(name, args.device, args.out_root)
        results = ((render.render_name(*key),
                    embed_render(extractor, load_render(args.out_root, *key), key[2]),
                    0, getattr(extractor, "n_fallback", None))
                   for key in todo)
    else:
        import multiprocessing as mp

        ctx = mp.get_context("fork")
        pool = ctx.Pool(processes=workers, initializer=_init_embed_worker,
                        initargs=(name, args.device, args.out_root))
        results = pool.imap_unordered(_embed_one, todo, chunksize=8)

    per_worker: dict[int, int] = {}
    for i, (key, embedding, pid, n_fallback) in enumerate(results, start=1):
        done[key] = embedding
        if n_fallback is not None:
            per_worker[pid] = max(per_worker.get(pid, 0), int(n_fallback))
        if i % 2000 == 0 or i == len(todo):
            print(f"[embed:{name}] {i}/{len(todo)} ({i / max(time.time() - t0, 1e-9):.1f}/s)", flush=True)
            np.savez(cache_path, **done)
    if workers > 1:
        pool.close()
        pool.join()
    np.savez(cache_path, **done)
    # If the extractor does not have the attribute the line is not printed at all: ArcFaceFixedCrop
    # has no fallback branch, and printing a zero would pass off a constant as
    # a measurement. The detector failures are counted by the calibration, only once.
    n_fallback = (sum(per_worker.values()) if per_worker else None) if workers > 1 \
        else getattr(extractor, "n_fallback", None)
    extra = "" if n_fallback is None else f" | extractor fallbacks: {n_fallback}/{len(todo)}"
    print(f"[embed:{name}] done in {time.time() - t0:.0f}s{extra}", flush=True)
    return done


def view_averaged(embeddings: dict[str, np.ndarray], topology: str, names, yaws) -> np.ndarray:
    """(n_mesh, d) with the mean over the views, L2-renormalized."""
    rows = []
    for name in names:
        stack = np.stack([embeddings[render.render_name(topology, name, y)] for y in yaws])
        mean = stack.mean(axis=0).astype(np.float64)
        rows.append(mean / max(np.linalg.norm(mean), 1e-9))
    return np.stack(rows)


def run_embedding_metric(name, records, topologies, yaws, args) -> None:
    embeddings = stage_embed(name, topologies, yaws, args)
    index = {topology: {mesh: i for i, mesh in enumerate(names)}
             for topology, names in topologies.items()}
    per_topology = {topology: view_averaged(embeddings, topology, names, yaws)
                    for topology, names in topologies.items()}

    for topology_a, topology_b in common.TOPOLOGY_PAIRS:
        out_path = common.csv_path(name, topology_a, topology_b, args.out_root)
        if out_path.exists() and not args.overwrite:
            print(f"[{name}] {topology_a}->{topology_b}: already present, skipping", flush=True)
            continue
        t1 = time.time()
        A, B = per_topology[topology_a], per_topology[topology_b]
        idx_a = [index[topology_a][rec.name_a] for rec in records]
        idx_b = [index[topology_b][rec.name_b] for rec in records]
        values = 1.0 - np.einsum("ij,ij->i", A[idx_a], B[idx_b])
        common.write_distances(out_path, records, values, name, topology_a, topology_b,
                               seconds=time.time() - t1, n_views=len(yaws),
                               embedding_dim=int(A.shape[1]))
        print(f"[{name}] {topology_a}->{topology_b}: {len(values)} pairs -> {out_path}", flush=True)


def run_lpips(records, topologies, yaws, args) -> None:
    import lpips as lpips_mod
    import torch
    import torch.nn.functional as F

    todo = [(ta, tb) for ta, tb in common.TOPOLOGY_PAIRS
            if args.overwrite or not common.csv_path("lpips", ta, tb, args.out_root).exists()]
    if not todo:
        print("[lpips] all csv files already present, skipping", flush=True)
        return

    device = torch.device(args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    model = lpips_mod.LPIPS(net=args.lpips_net).to(device).eval()

    index = {topology: {mesh: i for i, mesh in enumerate(names)}
             for topology, names in topologies.items()}

    # The renders stay in system RAM as uint8 and go up to the GPU in batches: at 256px
    # they are ~0.2 MB each, i.e. ~1.7 GB per topology, which on a 16 GB T4 would not fit
    # together with the model (and with FORMA_WS3A_PAIRS=hard the topologies are six).
    t0 = time.time()
    images: dict[tuple[str, float], "torch.Tensor"] = {}
    for topology in sorted({t for pair in todo for t in pair}):
        for yaw in yaws:
            stack = np.stack([load_render(args.out_root, topology, name, yaw)
                              for name in topologies[topology]])
            tensor = torch.from_numpy(stack).permute(0, 3, 1, 2).contiguous()
            if args.lpips_size and tensor.shape[-1] != args.lpips_size:
                tensor = F.interpolate(tensor.float(), size=(args.lpips_size, args.lpips_size),
                                       mode="bilinear", align_corners=False).round().clamp(0, 255).to(torch.uint8)
            images[(topology, yaw)] = tensor
    n_images = sum(t.shape[0] for t in images.values())
    print(f"[lpips] {n_images} renders in RAM in {time.time() - t0:.0f}s "
          f"({args.lpips_size}px, device={device})", flush=True)

    for topology_a, topology_b in todo:
        t1 = time.time()
        idx_a = torch.as_tensor([index[topology_a][rec.name_a] for rec in records])
        idx_b = torch.as_tensor([index[topology_b][rec.name_b] for rec in records])
        acc = torch.zeros(len(records), dtype=torch.float64)
        for yaw in yaws:
            A, B = images[(topology_a, yaw)], images[(topology_b, yaw)]
            for start in range(0, len(records), args.lpips_batch):
                sl = slice(start, start + args.lpips_batch)
                x = A[idx_a[sl]].to(device).float() / 127.5 - 1.0
                y = B[idx_b[sl]].to(device).float() / 127.5 - 1.0
                with torch.no_grad():
                    acc[sl] += model(x, y).flatten().double().cpu()
        values = (acc / len(yaws)).numpy()
        seconds = time.time() - t1
        out_path = common.csv_path("lpips", topology_a, topology_b, args.out_root)
        common.write_distances(out_path, records, values, "lpips", topology_a, topology_b,
                               seconds=seconds, n_views=len(yaws), lpips_net=args.lpips_net,
                               lpips_size=args.lpips_size)
        rate = len(records) * len(yaws) / max(seconds, 1e-9)
        print(f"[lpips] {topology_a}->{topology_b}: {len(values)} pairs in {seconds:.0f}s "
              f"({rate:.0f} forward/s) -> {out_path}", flush=True)


def main() -> None:
    args = parse_args()
    extractors = [e.strip() for e in args.extractors.split(",") if e.strip()]
    yaws = [float(y) for y in args.yaws.split(",") if y.strip()]

    records = common.load_pairs(max_pairs_per_class=args.max_pairs_per_class)
    topologies = common.topology_names(records)
    print(f"[ws3a-perc] extractors={extractors} pairs={len(records)} views={yaws} "
          f"device={args.device} mesh=" + ", ".join(f"{t}={len(n)}" for t, n in topologies.items()),
          flush=True)

    for name in extractors:
        if name == "arcface":
            calibrate_arcface(topologies, yaws, args)
        if name in EMBEDDING_EXTRACTORS:
            run_embedding_metric(name, records, topologies, yaws, args)
        elif name == "lpips":
            run_lpips(records, topologies, yaws, args)
        else:
            raise SystemExit(f"unknown extractor: {name!r}")


if __name__ == "__main__":
    main()

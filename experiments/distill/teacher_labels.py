#!/usr/bin/env python3
"""Labels of the teacher for the distillation: ArcFace on normal maps of the ``original`` meshes.

    experiments/baselines/run_bl.sh experiments/distill/teacher_labels.py --domain ict --stage /tmp/$SLURM_JOB_ID/ict \\
        --out-dir experiments/runs/distill_pilot/teacher/ict --workers 32
    (teacher_labels.sbatch; plan in design notes (not included), protocol in experiments/runs/distill_pilot/protocol.md)

It is the pipeline of the gate (``experiments/zs3dmm/zs_arcface_render.py``, imported and not rewritten: same
renderer, ``normalize_maxabs``, single camera per domain, yaw 0 / -30 / +30, 512 px, fixed crop
calibrated on the SHADED renders and copied onto the normal maps, embedding with
``ws3a_perceptual.stage_embed``), applied to the training data of the pilot:

- BFM (``datasets/REMESH/npz_data_topo_500``, already in the frame of the renderer: up -y, nose -z) and
  ICT-5000 (``datasets/ICT/topo``, up +y and nose +z: Rx(180)). Rotations verified with
  ``--frame-check`` before generating;
- subjects: the training set of the joint model <job> (``experiments/data_scale/split_scale.json``: 392 BFM and
  4008 ICT-5000) plus a held-out VALIDATION set for the curves (the 16 BFM of the online eval
  of the joint model and 84 held-out ICT chosen with ``--seed``); the test domains (FaceVerse, HIFI3D) do not
  enter;
- the teacher sees ONLY the ``original`` topology, and for the ICT subjects that have them also the 5
  random expressions (``datasets/ICT/expressions_random/id*_rexpr_<k>.npz``, same topology
  as the ``original``), labelled ``rexpr<k>``;
- calibration of the crop: detector on the shaded renders of the ``original`` meshes of ``--calib-subjects``
  subjects (sample with ``--seed``), not of all: it is the median of the landmarks and the sample
  is enough (the gate did it on 1800 renders).

The renders live in ``--stage`` (on /tmp, deleted with the job). In ``--out-dir`` go only
``teacher.npz`` (``E`` (n, 3, 512) per view, ``Z`` (n, 512) mean over the views L2-renormalized,
``subjects``, ``topologies``, ``split``, ``files``, ``yaws``), ``camera.json``,
``arcface_align.json``, ``timing.json`` and a few check pngs.

v2 (``--domain ictscale|gnm``): subjects, meshes to annotate and split come from ``distill_data.py``
(``teacher_meshes``: the ``original`` and the expressions that enter the student), the geometry is
extracted from the shards in ``--stage``; same rules for camera (``--camera-sample``: on a sample) and crop.

``--limit N``: only the first N training subjects and the first N validation subjects, to measure the cost
per mesh before generating (``timing.json``: wall-clock seconds and CPU-seconds per mesh of each phase).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = THIS_DIR.parent
REPO_ROOT = EXPERIMENTS_DIR.parent
sys.path.insert(0, str(EXPERIMENTS_DIR / "zs3dmm"))

import zs_arcface_render as zar  # noqa: E402

perc, render, arcface_fixed = zar.perc, zar.render, zar.arcface_fixed

DS = REPO_ROOT / "datasets"
SPLIT_JSON = EXPERIMENTS_DIR / "data_scale" / "split_scale.json"
ICT_OFFSET = 10000
N_REXPR = 5
DOMAINS = {
    # domain: (rotation towards the frame of the renderer, filter on the ids of the split)
    "bfm": ("none", lambda n: n < 1000),
    "ict": ("x180", lambda n: ICT_OFFSET <= n < ICT_OFFSET + 5000),
    # v2 (distill_data.py): subjects, meshes and split decided there, geometry from the shards
    "ictscale": ("x180", None),
    "gnm": ("x180", None),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain", choices=sorted(DOMAINS), required=True)
    p.add_argument("--stage", type=Path, required=True, help="root on /tmp: symlink view and renders")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--calib-subjects", type=int, default=300)
    p.add_argument("--n-val-ict", type=int, default=84)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--limit", type=int, default=0, help=">0: only the first N subjects (cost measurement)")
    p.add_argument("--camera-sample", type=int, default=0,
                   help=">0: camera on a sample of N meshes (seed) instead of on all; v2: the camera "
                        "on all is serial and on 20,000 meshes it would cost ~20 min")
    p.add_argument("--frame-check", type=int, default=0, help=">0: only the frame check, then exits")
    return p.parse_args()


def id_num(s: str) -> int:
    return int(s[2:])


def subjects_of(domain: str, n_val_ict: int, seed: int) -> tuple[list[str], list[str]]:
    """(training, validation) of the domain, from the explicit split of the joint model."""
    split = json.loads(SPLIT_JSON.read_text())
    keep = DOMAINS[domain][1]
    train = sorted(s for s in split["train"] if keep(id_num(s)))
    if domain == "bfm":
        val = sorted(split["online_eval"])
    else:
        pool = sorted(s for s in split["heldout"] if keep(id_num(s)))
        val = sorted(np.random.default_rng(seed).choice(pool, size=n_val_ict, replace=False).tolist())
    if set(train) & set(val):
        raise SystemExit(f"{domain}: validation subjects in the training set")
    return train, val


def source_files(domain: str, subject: str) -> dict[str, Path]:
    """Topology -> geometry-only file: ``original`` and, where present, the expressions."""
    if domain == "bfm":
        return {"original": DS / "REMESH" / "npz_data_topo_500" / f"{subject}_GTready_original.npz"}
    raw = f"ict{id_num(subject) - ICT_OFFSET:04d}"
    out = {"original": DS / "ICT" / "topo" / f"{raw}_GTready_original.npz"}
    for k in range(1, N_REXPR + 1):
        f = DS / "ICT" / "expressions_random" / f"{subject}_rexpr_{k}.npz"
        if f.exists():
            out[f"rexpr{k}"] = f
    return out


def build_view(view: Path, files: dict[tuple[str, str], Path]) -> None:
    """Symlink ``<subject>_GTready_<topology>.npz``: the name that ``zar.mesh_file`` expects."""
    view.mkdir(parents=True, exist_ok=True)
    for (s, t), src in files.items():
        if not src.exists():
            raise SystemExit(f"missing mesh: {src}")
        dst = zar.mesh_file(view, s, t)
        if not dst.exists():
            dst.symlink_to(src)


def render_all(view: Path, out_root: Path, meshes, yaws, camera: dict, rot, mode: str, size: int,
               workers: int) -> float:
    """Renders of (subject, topology) x yaw in ``out_root/renders``; returns the wall-clock seconds."""
    for t in {t for _, t in meshes}:
        (out_root / "renders" / t).mkdir(parents=True, exist_ok=True)
    tasks = [(s, t, y, camera["center"], camera["scale"], size, str(render.render_path(out_root, t, s, y)))
             for s, t in meshes for y in yaws if not render.render_path(out_root, t, s, y).exists()]
    t0 = time.time()
    with mp.get_context("fork").Pool(workers, initializer=zar._init_render_worker,
                                     initargs=(view, rot, mode)) as pool:
        for done, _ in enumerate(pool.imap_unordered(zar._render_one, tasks, chunksize=4), start=1):
            if done % 3000 == 0 or done == len(tasks):
                print(f"[teacher] render {mode} {done}/{len(tasks)} "
                      f"({done / max(time.time() - t0, 1e-9):.1f}/s)", flush=True)
    return time.time() - t0


def main() -> None:
    args = parse_args()
    rot_name = DOMAINS[args.domain][0]
    rot = zar.BASE_ROTATIONS[rot_name]
    yaws = [float(y) for y in render.VIEW_YAWS]
    files = {}
    split_of = {}
    if DOMAINS[args.domain][1] is None:
        import distill_data as dd

        rows = dd.teacher_meshes(args.domain)
        train = sorted({s for s, _, sp in rows if sp == "train"})
        val = sorted({s for s, _, sp in rows if sp == "val"})
        if args.limit > 0:
            train, val = train[: args.limit], val[: args.limit]
        keep = set(train) | set(val)
        rows = [r for r in rows if r[0] in keep]
        geom = dd.extract(args.domain, [f"{s}_GTready_{t}.npz" for s, t, _ in rows], args.stage / "geom")
        for s, t, sp in rows:
            files[(s, t)] = geom[f"{s}_GTready_{t}.npz"]
            split_of[(s, t)] = sp
    else:
        train, val = subjects_of(args.domain, args.n_val_ict, args.seed)
        if args.limit > 0:
            train, val = train[: args.limit], val[: args.limit]
        for subjects, tag in ((train, "train"), (val, "val")):
            for s in subjects:
                for t, f in source_files(args.domain, s).items():
                    files[(s, t)] = f
                    split_of[(s, t)] = tag
    meshes = sorted(files)
    n_expr = sum(t != "original" for _, t in meshes)
    print(f"[teacher] {args.domain}: {len(train)} training subjects, {len(val)} validation subjects, "
          f"{len(meshes)} meshes ({n_expr} with expression), rotation {rot_name}", flush=True)

    view = args.stage / "view"
    build_view(view, files)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.frame_check > 0:
        # zar.frame_check reads view_dir, out_root, size and frame_check from args
        ns = argparse.Namespace(view_dir=view, out_root=args.out_dir, size=args.size, frame_check=args.frame_check)
        zar.frame_check(ns, train)
        return

    timing = {"domain": args.domain, "n_meshes": len(meshes), "workers": args.workers, "yaws": yaws}
    t0 = time.time()
    cam_meshes = meshes
    if 0 < args.camera_sample < len(meshes):
        pick = np.random.default_rng(args.seed).choice(len(meshes), size=args.camera_sample, replace=False)
        cam_meshes = [meshes[int(i)] for i in sorted(pick)]
    camera = zar.compute_camera(view, cam_meshes, yaws, rot)
    camera.update(base_rotation=rot_name, view_dir=str(view))
    timing["camera_s"] = time.time() - t0
    print(f"[teacher] camera on {len(cam_meshes)}/{len(meshes)} meshes in {timing['camera_s']:.0f}s: "
          f"center={np.round(camera['center'], 4).tolist()} scale={camera['scale']:.4f}", flush=True)

    # Crop: detector on the shaded renders of the originals of a sample of training subjects.
    rng = np.random.default_rng(args.seed)
    calib = sorted(rng.choice(train, size=min(args.calib_subjects, len(train)), replace=False).tolist())
    shaded = args.stage / "shaded"
    calib_meshes = [(s, "original") for s in calib]
    timing["render_shaded_s"] = render_all(view, shaded, calib_meshes, yaws, camera, rot, "shaded",
                                           args.size, args.workers)
    pargs = argparse.Namespace(out_root=shaded, embed_workers=args.workers, device="cpu", overwrite=False)
    t1 = time.time()
    calibration = perc.calibrate_arcface({"original": calib}, yaws, pargs)
    timing["calibration_s"] = time.time() - t1
    timing["n_calibration_renders"] = len(calib_meshes) * len(yaws)

    # Normal maps of all the meshes, same crop.
    normals = args.stage / "normals"
    timing["render_normals_s"] = render_all(view, normals, meshes, yaws, camera, rot, "normals",
                                            args.size, args.workers)
    cal_path = arcface_fixed.calibration_path(normals)
    shutil.copyfile(arcface_fixed.calibration_path(shaded), cal_path)
    topologies: dict[str, list[str]] = {}
    for s, t in meshes:
        topologies.setdefault(t, []).append(s)
    pargs.out_root = normals
    t1 = time.time()
    emb = perc.stage_embed("arcface", topologies, yaws, pargs)
    timing["embed_s"] = time.time() - t1

    E = np.stack([np.stack([emb[render.render_name(t, s, y)] for y in yaws]) for s, t in meshes]).astype(np.float32)
    norms = np.linalg.norm(E.astype(np.float64), axis=2)
    if not np.isfinite(norms).all() or np.abs(norms - 1).max() > 1e-3:
        raise SystemExit(f"per-view embeddings non-finite or not normalized (|norm - 1| max {np.abs(norms - 1).max():.2e})")
    Z = E.astype(np.float64).mean(axis=1)
    Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)
    np.savez(args.out_dir / "teacher.npz", E=E, Z=Z.astype(np.float32),
             subjects=np.asarray([s for s, _ in meshes]), topologies=np.asarray([t for _, t in meshes]),
             split=np.asarray([split_of[m] for m in meshes]),
             files=np.asarray([str(files[m]) for m in meshes]), yaws=np.asarray(yaws))
    (args.out_dir / "camera.json").write_text(json.dumps(camera, indent=2), encoding="utf-8")
    shutil.copyfile(cal_path, args.out_dir / "arcface_align.json")

    # Check pngs: the first 3 training subjects, renders and 112x112 crops of the normal maps.
    from PIL import Image
    import cv2

    ctrl = args.out_dir / "control"
    ctrl.mkdir(exist_ok=True)
    transforms = arcface_fixed.load_transforms(cal_path)
    for s in train[:3]:
        row = [perc.load_render(normals, "original", s, y) for y in yaws]
        crops = [cv2.warpAffine(img, transforms[float(y)], (112, 112), borderValue=0.0) for img, y in zip(row, yaws)]
        Image.fromarray(np.concatenate(row, axis=1)).save(ctrl / f"{s}__original_normals.png")
        Image.fromarray(np.concatenate(crops, axis=1)).save(ctrl / f"{s}__crops112.png")
        if s in calib:
            shaded_row = [perc.load_render(shaded, "original", s, y) for y in yaws]
            Image.fromarray(np.concatenate(shaded_row, axis=1)).save(ctrl / f"{s}__original_shaded.png")

    n_norm = len(meshes)
    cpu = args.workers
    timing.update(
        total_s=time.time() - t0,
        per_mesh_wall_s={"render_normals": timing["render_normals_s"] / n_norm, "embed": timing["embed_s"] / n_norm},
        per_mesh_cpu_s={"render_normals": timing["render_normals_s"] * cpu / n_norm,
                        "embed": timing["embed_s"] * cpu / n_norm,
                        "calibration_per_calib_mesh": timing["calibration_s"] * cpu / max(len(calib_meshes), 1),
                        "render_shaded_per_calib_mesh": timing["render_shaded_s"] * cpu / max(len(calib_meshes), 1)},
    )
    (args.out_dir / "timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    print(f"[teacher] {E.shape} -> {args.out_dir / 'teacher.npz'}", flush=True)
    print(f"[teacher] cost per mesh (3 views), wall-clock with {cpu} processes: "
          f"render {timing['per_mesh_wall_s']['render_normals'] * 1e3:.1f} ms, "
          f"embed {timing['per_mesh_wall_s']['embed'] * 1e3:.1f} ms; CPU-s: "
          f"render {timing['per_mesh_cpu_s']['render_normals']:.2f}, embed {timing['per_mesh_cpu_s']['embed']:.2f}; "
          f"calibration {timing['calibration_s']:.0f}s on {len(calib_meshes)} meshes; total {timing['total_s']:.0f}s",
          flush=True)


if __name__ == "__main__":
    main()

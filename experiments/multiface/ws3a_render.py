#!/usr/bin/env python3
"""Renders of the Multiface meshes in 3 views, with ONE single camera for all.

Twin of ``experiments/baselines/render_cache.py`` for the pair protocol: same renderer
(``v2_work/phase0/render_mesh.py``), same shared camera, same three yaws.  The single
camera is not a detail: the renderer default normalizes on the bbox of the single mesh,
and so a decimated topology would be drawn at the same size as the tracked one
even when the head is different, putting into the perceptual distances a signal of
topology instead of identity.

Each mesh is normalized on its own (center on the vertex mean, division by
the maximum absolute deviation) BEFORE the render: see ``normalize_maxabs``.  The shared
camera remains, but after the normalization it no longer carries information, because all the
mesh stanno in [-1, 1]^3.

Compared to the REMESH twin two things change.

1. The scale: 2840 meshes x 3 views per topology (25560 png on the three topologies of
   ``FORMA_WS3A_PAIRS=clean``, as many on the three of ``hard``), in one subfolder per
   topology, because 25k files in a single directory on shared storage are awkward to list
   (and ``ls`` is the only diagnostic available once the job has finished).  The two passes coexist
   in the same out-root and share the camera: see ``camera_fits``.
2. The orientation.  The renderer looks along -z and puts -y up; the REMESH meshes are
   in the BFM frame and fall into it as they are, the Multiface ones do not: they are in the
   HEAD frame and with the default the back of the head is rendered.  The first test made it evident in two
   ways: the png showed the back of the skull and the ArcFace detector did not fire on
   any of the 1926 renders.  The correct rotation is Rx(180), i.e. ``(x, y, z) ->
   (x, -y, -z)``, chosen by looking at the four candidates Rx/Ry/Rz/identity: with
   the identity the back of the head is seen, with Ry(180) the face comes to the front but upside down, with
   Rx(180) it is frontal and upright.  It is the same matrix for all meshes and all
   topologies, applied around the origin before anything else, hence it does not
   introduce any identity or topology signal.

  experiments/submit.sh multiface/ws3a_perceptual.sbatch     # render + metrics, a single job
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ws3a_common as common  # noqa: E402

sys.path.insert(0, str(common.REPO_ROOT / "v2_work" / "phase0"))

# _to_screen / _yaw_rotate / FACE_SPAN are internal to the renderer: they are reused on purpose,
# because the shared camera must follow exactly the same axis and framing convention
# as render_mesh(), not a copy of it.
from render_mesh import FACE_SPAN, _to_screen, _yaw_rotate, render_mesh  # noqa: E402

# The same three views as the REMESH baselines: frontal and +/-30 degrees of yaw.
VIEW_YAWS = (0.0, -30.0, 30.0)

# Multiface head frame -> renderer frame.  See the docstring: it is a rotation, not
# a reflection (det = +1), hence it does not mirror the face.
BASE_ROTATIONS = {"x180": np.diag([1.0, -1.0, -1.0]), "none": np.eye(3)}
_BASE_ROTATION = BASE_ROTATIONS["x180"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out-root", type=Path, default=common.OUT_ROOT)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--yaws", type=str, default=",".join(str(y) for y in VIEW_YAWS))
    p.add_argument("--base-rotation", type=str, default="x180", choices=sorted(BASE_ROTATIONS),
                   help="fixed rotation from the Multiface head frame to the renderer one")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--camera-sample", type=int, default=0,
                   help="0 = camera on all meshes; >0 = on a regular subset, for tests")
    p.add_argument("--max-pairs-per-class", type=int, default=0,
                   help="0 = whole protocol; 50 = the 200 pairs of the speed test")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def render_name(topology: str, name: str, yaw: float) -> str:
    return f"{name}__{topology}__yaw{yaw:+07.2f}"


def render_path(out_root: Path, topology: str, name: str, yaw: float) -> Path:
    return out_root / "renders" / topology / f"{render_name(topology, name, yaw)}.png"


def normalize_maxabs(V: np.ndarray) -> np.ndarray:
    """Center on the vertex mean and division by the maximum absolute deviation.

    It is the same normalization that ``ws3a_geometric.load_shared`` applies before the
    Chamfer, and the same as ``dataset_gtready``.  It is needed because without it the render
    carries the absolute POSITION and SIZE of the head in the tracked frame, which
    on Multiface are almost an identity label: a proxy of only four numbers
    (bbox center and diagonal) separates the subjects with AUC 0.996, and the perceptual metrics
    on non-normalized renders were not measuring the shape.

    The rule is the same for all topologies and all meshes, but it is NOT true that
    because of this it introduces no topology signal: the divisor is the maximum absolute
    deviation, i.e. a statistic of a single vertex, and it changes if the topology changes
    that vertex.  Measured on 72 meshes, ratio between the bbox diagonal of the normalized
    mesh and that of its ``tracked`` (median [5%, 95%], maximum deviation from 1):

        remesh   1.0010 [0.9909, 1.0101]   1.35%
        noisy    1.0029 [0.9916, 1.0106]   1.64%
        up       1.0140 [0.9838, 1.0212]   2.71%
        down     1.0080 [0.9858, 1.0252]   2.96%
        crop     0.8332 [0.7361, 0.9310]  27.28%

    On the four variants that preserve the surface the residual scale is within 3%,
    which is less than one pixel of displacement on the border of a 512 px render: there the statement
    holds.  On ``crop`` it does not, and it is not a defect of the normalization but the consequence of the
    cropping: removing the lower part of the face the maximum absolute deviation drops, hence the
    cropped mesh is drawn **~20% larger** than its ``tracked``.  The cells
    ``tracked->crop``, ``remesh->crop`` and ``crop->crop`` of the ``hard`` round therefore contain
    also a systematic scale jump, and their perceptual AUCs must be read knowing this.
    The alternative -- normalizing the crop with the divisor of its tracked -- is not
    feasible in general, because in a real comparison between two scans the corresponding
    "whole" mesh does not exist.
    """
    Vc = V - V.mean(axis=0, keepdims=True)
    scale = float(np.max(np.abs(Vc)))
    return Vc / scale if scale > 1e-6 else Vc


def load_verts_faces(topology: str, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Mesh already brought into the renderer frame: from here on the REMESH convention holds.

    The rotation is around the ORIGIN, not around the mesh center: so the shared camera
    is computed on the already rotated meshes and there is no order to respect.
    The normalization comes later, and since it is per mesh the shared camera stops
    being a vehicle of information: all meshes end up in [-1, 1]^3.
    """
    with np.load(common.mesh_path(topology, name), allow_pickle=False) as data:
        V = np.asarray(data["V"], np.float64) @ _BASE_ROTATION.T
        return normalize_maxabs(V), np.asarray(data["F"], np.int64)


def _required_extent(V: np.ndarray, center: np.ndarray, yaw: float) -> float:
    """Minimum extent that render_mesh must receive in order not to cut the mesh."""
    S = _to_screen(_yaw_rotate(V, yaw, center) if yaw else np.asarray(V, dtype=np.float64))
    centre_screen = _to_screen(np.asarray(center, dtype=np.float64)[None])[0]
    return float(2.0 * FACE_SPAN * np.abs(S[:, :2] - centre_screen[:2]).max())


def compute_camera(meshes, yaws, margin: float = 1.02) -> dict:
    """Single camera: mean center of the bboxes, scale that frames everything in every view."""
    centres = []
    for topology, name in meshes:
        V, _ = load_verts_faces(topology, name)
        centres.append((V.min(axis=0) + V.max(axis=0)) / 2.0)
    center = np.mean(np.stack(centres), axis=0)

    extent = 0.0
    for topology, name in meshes:
        V, _ = load_verts_faces(topology, name)
        for yaw in yaws:
            extent = max(extent, _required_extent(V, center, yaw))
    return {"center": center.tolist(), "scale": float(extent * margin),
            "yaws": [float(y) for y in yaws], "n_meshes": len(meshes)}


def camera_fits(meshes, camera, yaws) -> tuple[float, str]:
    """(maximum required extent, mesh that requires it) with this camera.

    It is needed when topologies are added to an already rendered out-root: recomputing the
    camera would change all the png already made (and the cached embeddings, which are
    indexed by render name and would not notice).  If the old camera
    frames the new meshes too there is nothing to redo, and it is the case of `crop`,
    `noisy` and `up`, which all lie inside the bbox of their `tracked` up to the
    noise.  It costs one read per mesh, less than the two of `compute_camera`.
    """
    center = np.asarray(camera["center"], dtype=np.float64)
    worst, worst_name = 0.0, ""
    for topology, name in meshes:
        V, _ = load_verts_faces(topology, name)
        for yaw in yaws:
            need = _required_extent(V, center, yaw)
            if need > worst:
                worst, worst_name = need, f"{topology}/{name}"
    return worst, worst_name


def _render_one(task) -> str:
    topology, name, yaw, center, scale, size, out_path = task
    from PIL import Image

    V, F = load_verts_faces(topology, name)
    center = np.asarray(center, dtype=np.float64)
    if yaw:
        V = _yaw_rotate(V, yaw, center)
    Image.fromarray(render_mesh(V, F, size=size, scale=scale, center=center)).save(out_path)
    return out_path


def main() -> None:
    import multiprocessing as mp

    args = parse_args()
    global _BASE_ROTATION
    _BASE_ROTATION = BASE_ROTATIONS[args.base_rotation]
    yaws = [float(y) for y in args.yaws.split(",") if y.strip()]
    records = common.load_pairs(max_pairs_per_class=args.max_pairs_per_class)
    topologies = common.topology_names(records)
    meshes = [(topology, name) for topology, names in topologies.items() for name in names]

    out_dir = args.out_root / "renders"
    for topology in topologies:
        (out_dir / topology).mkdir(parents=True, exist_ok=True)
    camera_path = out_dir / "camera.json"

    t0 = time.time()
    if camera_path.exists() and not args.overwrite:
        camera = json.loads(camera_path.read_text())
        if camera.get("yaws") != yaws or camera.get("base_rotation") != args.base_rotation:
            raise SystemExit(
                f"{camera_path}: yaw {camera.get('yaws')}, base_rotation "
                f"{camera.get('base_rotation')}; now needed {yaws}, {args.base_rotation}: "
                "rerun with --overwrite or change --out-root"
            )
        # A camera computed on fewer meshes than those about to be drawn can
        # cut some of them: it happens if the out-root of a truncated test is reused, or if
        # topologies are added.  Instead of counting the meshes what matters is verified,
        # i.e. that it really frames the new ones too: so the png and the embeddings already
        # made remain valid.
        if int(camera.get("n_meshes", 0)) < len(meshes):
            t_check = time.time()
            worst, worst_name = camera_fits(meshes, camera, yaws)
            if worst > camera["scale"]:
                raise SystemExit(
                    f"{camera_path}: computed on {camera.get('n_meshes')} meshes and scale "
                    f"{camera['scale']:.4f}, but {worst_name} requires {worst:.4f} among the "
                    f"{len(meshes)} of now: rerun with --overwrite (redoes ALL the "
                    "renders) or change --out-root"
                )
            print(f"[ws3a-render] camera from cache ({camera.get('n_meshes')} meshes) "
                  f"verified on {len(meshes)} meshes in {time.time() - t_check:.0f}s: "
                  f"needed {worst:.4f} <= {camera['scale']:.4f}", flush=True)
        print(f"[ws3a-render] camera from cache: {camera_path}", flush=True)
    else:
        # The camera is a max over all meshes: with --camera-sample a less tight margin
        # is accepted so as not to pay 8520 reads in a 200-pair test.
        picked = meshes if args.camera_sample <= 0 else meshes[:: max(1, len(meshes) // args.camera_sample)]
        camera = compute_camera(picked, yaws)
        camera["base_rotation"] = args.base_rotation
        camera_path.write_text(json.dumps(camera, indent=2), encoding="utf-8")
        print(f"[ws3a-render] camera computed on {len(picked)}/{len(meshes)} meshes in "
              f"{time.time() - t0:.0f}s", flush=True)
    print(f"[ws3a-render] center={np.round(camera['center'], 4).tolist()} "
          f"scale={camera['scale']:.4f} yaws={yaws} base_rotation={args.base_rotation} "
          f"size={args.size}", flush=True)

    tasks = []
    for topology, name in meshes:
        for yaw in yaws:
            out_path = render_path(args.out_root, topology, name, yaw)
            if out_path.exists() and not args.overwrite:
                continue
            tasks.append((topology, name, yaw, camera["center"], camera["scale"],
                          args.size, str(out_path)))
    total = len(meshes) * len(yaws)
    print(f"[ws3a-render] {len(tasks)}/{total} renders to do with {args.workers} workers", flush=True)
    if not tasks:
        return

    t1 = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=args.workers) as pool:
        for done, _ in enumerate(pool.imap_unordered(_render_one, tasks, chunksize=4), start=1):
            if done % 2000 == 0 or done == len(tasks):
                rate = done / max(time.time() - t1, 1e-9)
                print(f"[ws3a-render] {done}/{len(tasks)} ({rate:.1f}/s)", flush=True)
    print(f"[ws3a-render] done in {time.time() - t1:.0f}s -> {out_dir}")


if __name__ == "__main__":
    main()

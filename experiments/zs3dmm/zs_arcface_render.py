#!/usr/bin/env python3
"""ArcFace on geometry-only renders, on the 600 evaluated meshes of a zero-shot domain.

    experiments/baselines/run_bl.sh experiments/zs3dmm/zs_arcface_render.py --view-dir datasets/FACEVERSE_ZS/expr_view/npz \\
        --out-root experiments/runs/arcface_render_zs/fv_expr/shaded --base-rotation none --workers 32
    (zs_arcface.sbatch)

It is the Multiface pipeline (``experiments/multiface/ws3a_render.py`` + ``ws3a_perceptual.py``) brought
onto the zero-shot views: same renderer, ``normalize_maxabs`` per mesh, single camera on all the
meshes, yaw 0 / -30 / +30, 512 px; fixed crop of ``arcface_fixed`` recalibrated on THESE renders
(``ws3a_perceptual.calibrate_arcface``, imported: detector on all renders, per-yaw median of the
5 landmarks, frozen similarity), embedding per view with ``ws3a_perceptual.stage_embed``. The
renders are in ``<out-root>/renders/<topology>/`` with the names of ``ws3a_render.render_path``,
hence the two imported functions find them without adapters.

What changes with respect to Multiface:

1. The meshes: ``<view-dir>/<subject>_GTready_<topology>.npz``, the subjects of the ``subjects.json``
   written by zs_stage.py (``select_subjects``: the same 100 as the summarizer, which rechecks them),
   the 6 topologies of ``TOPOLOGIES``.
2. The fixed rotation towards the renderer frame (up -y, nose -z) depends on the domain:
   FaceVerse already has that frame (table of experiments/runs/ws_frame), HIFI3D has up +y and nose +z and
   wants Rx(180). ``--frame-check N`` verifies it BEFORE rendering: it draws the first N
   subjects (topology ``original``, yaw 0) with the four candidate rotations, runs the
   detector and prints whether the landmarks are in order (eyes above the nose, nose above the mouth,
   left eye of the image on the left). The faces are not flipped: the renderer shades
   two-sided (``render_mesh._normals``), the triangle orientation does not enter the render.
3. ``--mode normals``: normal map in camera space, RGB = (n + 1) / 2, n turned towards the camera
   as in ``_normals``. The crop is NOT recalibrated: same camera and same geometry give the
   same face box, hence ``arcface_align.json`` is copied from the shaded renders
   (``--calibration-from``) and the difference between the two rows is only the appearance of the render.

4. Two flags of the "best" configuration (experiments/runs/indomain_recog/protocol.md, revision 1), with
   defaults that leave everything as before (the results of experiments/runs/arcface_render_zs do not change):
   ``--camera mesh`` frames EACH mesh on its own instead of a single camera per domain: center and
   extent from the vertices within the 0.5-99.5 percentiles per axis, so an isolated vertex (``noisy``)
   does not shrink the face; ``camera.json`` then keeps ``per_mesh`` and the normal map re-reads it.
   ``--normals vertex``: face normals turned towards the camera, area-averaged on the vertices, and
   triangle color = normalized mean of its three vertex normals (smoothed normals).

Writes ``<out-root>/arcface_views.npz``: ``E`` (n_mesh, n_yaw, 512) float32 L2-normalized per
view, ``subjects``, ``topologies``, ``yaws``; and in ``<out-root>/control/`` the control png files
(renders of the 6 topologies and of the 3 views, and the 112x112 crops seen by ArcFace).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import sys
import time
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(EXPERIMENTS_DIR / "multiface"))

import ws3a_perceptual as perc  # noqa: E402
import ws3a_render as render  # noqa: E402
from render_mesh import BACKGROUND, FACE_SPAN, SSAA, _normals, _to_screen, _yaw_rotate, render_mesh  # noqa: E402

import arcface_fixed  # noqa: E402  (on the path thanks to ws3a_perceptual)

# The same as ``zs_stage.TOPOLOGIES``, which is not imported here: zs_stage pulls in igl, absent
# from the baseline venv (the one with insightface). The summarizer rechecks them.
TOPOLOGIES = ("crop", "down8k", "noisy", "original", "remesh", "up60k")

# From the domain frame to the renderer one: proper rotations only (det = +1).
BASE_ROTATIONS = {"none": np.eye(3), "x180": np.diag([1.0, -1.0, -1.0]),
                  "y180": np.diag([-1.0, 1.0, -1.0]), "z180": np.diag([-1.0, -1.0, 1.0])}

# Per-worker render state (fork).
_VIEW_DIR: Path | None = None
_ROT = np.eye(3)
_MODE = "shaded"
_SMOOTH = False


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--view-dir", type=Path, required=True, help="<view>/npz")
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--base-rotation", choices=sorted(BASE_ROTATIONS), required=True)
    p.add_argument("--mode", choices=("shaded", "normals"), default="shaded")
    p.add_argument("--calibration-from", type=Path, default=None,
                   help="--mode normals: arcface_align.json of the shaded renders")
    p.add_argument("--subjects-json", type=Path, required=True,
                   help="subjects.json of zs_stage.py (the subjects of select_subjects)")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--yaws", type=str, default=",".join(str(y) for y in render.VIEW_YAWS))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--frame-check", type=int, default=0,
                   help=">0: only the frame check on the first N subjects, then exits")
    p.add_argument("--camera", choices=("domain", "mesh"), default="domain",
                   help="domain: single camera per domain (historical default); mesh: per-mesh framing")
    p.add_argument("--normals", choices=("face", "vertex"), default="face",
                   help="--mode normals: face normals (historical default) or smoothed per vertex")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    # Attributes that calibrate_arcface / stage_embed of ws3a_perceptual read from args.
    a.embed_workers, a.device = a.workers, "cpu"
    return a


def mesh_file(view_dir: Path, subject: str, topology: str) -> Path:
    return view_dir / f"{subject}_GTready_{topology}.npz"


def load_verts_faces(view_dir: Path, subject: str, topology: str, rot: np.ndarray):
    """As ``ws3a_render.load_verts_faces``: rotation around the origin, then maxabs."""
    with np.load(mesh_file(view_dir, subject, topology), allow_pickle=False) as d:
        V, F = (d["V"], d["F"]) if "V" in d else (d["verts"], d["faces"])
        V = np.asarray(V, np.float64) @ rot.T
        return render.normalize_maxabs(V), np.asarray(F, np.int64)


def vertex_smoothed_normals(tri: np.ndarray, F: np.ndarray, n_vertices: int) -> np.ndarray:
    """Per triangle, the normalized mean of the vertex normals (area-weighted, turned towards the camera)."""
    n_area = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n_area = np.where(n_area[:, 2:3] < 0, -n_area, n_area)   # two-sided, as _normals
    vn = np.zeros((n_vertices, 3))
    for k in range(3):
        np.add.at(vn, F[:, k], n_area)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    n = vn[F].mean(axis=1)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return np.where(n[:, 2:3] < 0, -n, n)


def render_normals(V: np.ndarray, F: np.ndarray, size: int, scale: float, center: np.ndarray,
                   smooth: bool = False) -> np.ndarray:
    """Twin of ``render_mesh`` with color = normal in camera space instead of grey.

    Same projection, same painter's algorithm, same SSAA: only the filling of the triangles changes.
    ``smooth``: normals smoothed per vertex (``vertex_smoothed_normals``) instead of per face.
    """
    S = _to_screen(np.asarray(V, dtype=np.float64))
    F = np.asarray(F, dtype=np.int64)
    tri = S[F]
    n = vertex_smoothed_normals(tri, F, len(S)) if smooth else _normals(tri)
    rgb = np.round(255.0 * (n + 1.0) / 2.0).astype(np.uint8)
    res = size * SSAA
    centre = _to_screen(np.asarray(center, float)[None])[0]
    px_per_unit = FACE_SPAN * res / max(float(scale), 1e-12)
    px = (tri[:, :, 0] - centre[0]) * px_per_unit + res / 2.0
    py = res / 2.0 - (tri[:, :, 1] - centre[1]) * px_per_unit
    order = np.argsort(tri[:, :, 2].mean(axis=1), kind="stable")
    polys = np.stack([px, py], axis=2)[order].reshape(-1, 6).tolist()
    colors = [tuple(c) for c in rgb[order].tolist()]

    from PIL import Image, ImageDraw

    img = Image.new("RGB", (res, res), (BACKGROUND,) * 3)
    draw = ImageDraw.Draw(img)
    for poly, c in zip(polys, colors):
        draw.polygon(poly, fill=c)
    if SSAA != 1:
        img = img.resize((size, size), Image.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def draw(V, F, size, scale, center, mode: str, smooth: bool = False) -> np.ndarray:
    if mode == "normals":
        return render_normals(V, F, size, scale, center, smooth=smooth)
    return render_mesh(V, F, size=size, scale=scale, center=center)


def compute_camera(view_dir: Path, meshes, yaws, rot: np.ndarray, margin: float = 1.02) -> dict:
    """As ``ws3a_render.compute_camera``: mean center of the bboxes, scale that frames everything."""
    centres = []
    for subject, topology in meshes:
        V, _ = load_verts_faces(view_dir, subject, topology, rot)
        centres.append((V.min(axis=0) + V.max(axis=0)) / 2.0)
    center = np.mean(np.stack(centres), axis=0)
    extent = 0.0
    for subject, topology in meshes:
        V, _ = load_verts_faces(view_dir, subject, topology, rot)
        for yaw in yaws:
            extent = max(extent, render._required_extent(V, center, yaw))
    return {"center": center.tolist(), "scale": float(extent * margin),
            "yaws": [float(y) for y in yaws], "n_meshes": len(meshes)}


def compute_mesh_camera(V: np.ndarray, yaws, margin: float = 1.2, q: float = 0.5) -> dict:
    """Framing of ONE mesh: as ``compute_camera`` but on the vertices within the percentiles q, 100-q per axis.

    ``margin`` 1.2 and not 1.02: with the minimum extent the face fills the frame and the calibration
    detector does not fire (0 detections at yaw -30, job <job>); 1.2 brings the face back to the mean
    size of the domain camera (BFM: scale 1.83 against ~1.54 of minimum per-mesh extent).
    """
    lo, hi = np.percentile(V, [q, 100.0 - q], axis=0)
    core = V[np.all((V >= lo) & (V <= hi), axis=1)]
    center = (core.min(axis=0) + core.max(axis=0)) / 2.0
    extent = max(render._required_extent(core, center, yaw) for yaw in yaws)
    return {"center": center.tolist(), "scale": float(extent * margin)}


def _mesh_camera_one(task) -> tuple[str, dict]:
    subject, topology, yaws = task
    V, _ = load_verts_faces(_VIEW_DIR, subject, topology, _ROT)
    return f"{subject}|{topology}", compute_mesh_camera(V, yaws)


def _init_render_worker(view_dir: Path, rot: np.ndarray, mode: str, smooth: bool = False) -> None:
    global _VIEW_DIR, _ROT, _MODE, _SMOOTH
    _VIEW_DIR, _ROT, _MODE, _SMOOTH = view_dir, rot, mode, smooth


def _render_one(task) -> str:
    subject, topology, yaw, center, scale, size, out_path = task
    from PIL import Image

    V, F = load_verts_faces(_VIEW_DIR, subject, topology, _ROT)
    center = np.asarray(center, dtype=np.float64)
    if yaw:
        V = _yaw_rotate(V, yaw, center)
    Image.fromarray(draw(V, F, size, scale, center, _MODE, _SMOOTH)).save(out_path)
    return out_path


# ------------------------------------------------------------------ frame check

def kps_upright(kps: np.ndarray) -> bool:
    """insightface landmarks (left eye, right eye, nose, left mouth, right mouth) in the order of an upright face."""
    eyes_y, nose_y, mouth_y = kps[:2, 1].mean(), kps[2, 1], kps[3:, 1].mean()
    return bool(eyes_y < nose_y < mouth_y and kps[0, 0] < kps[1, 0] and kps[3, 0] < kps[4, 0])


def frame_check(args, subjects) -> None:
    """The four candidate rotations on the first N subjects: png + detector verdict."""
    from PIL import Image

    out = args.out_root / "frame_check"
    out.mkdir(parents=True, exist_ok=True)
    probe = arcface_fixed.ArcFaceDetectorProbe()
    for subject in subjects[: args.frame_check]:
        tiles = []
        for name, rot in BASE_ROTATIONS.items():
            V, F = load_verts_faces(args.view_dir, subject, "original", rot)
            img = render_mesh(V, F, size=args.size)
            kps = probe.kps(img)
            verdict = "no face" if kps is None else ("upright" if kps_upright(kps) else "face, NOT upright")
            # The detector fires also on the HOLLOW face seen from behind (hollow-mask illusion):
            # the relief is checked separately. In a convex face the vertex closest to the
            # camera is the nose tip, at the center of the bbox; in a hollow one it is on the border.
            S = _to_screen(V)
            lo, hi = S[:, :2].min(0), S[:, :2].max(0)
            tip = (S[np.argmax(S[:, 2]), :2] - lo) / (hi - lo)
            verdict += f", vertex closest to the camera at ({tip[0]:.2f}, {1 - tip[1]:.2f}) of the bbox (x, y from the top)"
            print(f"[frame-check] {subject} {name:5s}: {verdict}"
                  + ("" if kps is None else f"  kps={np.round(kps).astype(int).tolist()}"), flush=True)
            tiles.append(img)
        Image.fromarray(np.concatenate(tiles, axis=1)).save(out / f"{subject}__none_x180_y180_z180.png")
    print(f"[frame-check] png in {out} (from the left: {', '.join(BASE_ROTATIONS)})", flush=True)


# --------------------------------------------------------------------- control png

def control_pngs(args, subjects, yaws, calibration: dict) -> None:
    """First 3 subjects: the 6 topologies at yaw 0, the views of ``original``, the 112x112 crops."""
    import cv2
    from PIL import Image

    out = args.out_root / "control"
    out.mkdir(parents=True, exist_ok=True)
    transforms = {float(v["yaw"]): np.asarray(v["transform"]) for v in calibration["views"].values()}
    for subject in subjects[:3]:
        topo_row = [perc.load_render(args.out_root, t, subject, 0.0) for t in TOPOLOGIES]
        Image.fromarray(np.concatenate(topo_row, axis=1)).save(out / f"{subject}__topologies_yaw0.png")
        view_row = [perc.load_render(args.out_root, "original", subject, y) for y in yaws]
        Image.fromarray(np.concatenate(view_row, axis=1)).save(out / f"{subject}__original_views.png")
        crops = []
        for t in TOPOLOGIES:
            for y in yaws:
                img = perc.load_render(args.out_root, t, subject, y)
                crops.append(cv2.warpAffine(img, transforms[float(y)], (112, 112), borderValue=0.0))
        grid = np.concatenate([np.concatenate(crops[i:i + len(yaws)], axis=1)
                               for i in range(0, len(crops), len(yaws))], axis=0)
        Image.fromarray(grid).save(out / f"{subject}__crops112_rows-topologies_cols-yaws.png")
    print(f"[arcface-zs] control png in {out} (topologies: {', '.join(TOPOLOGIES)}; yaw {yaws})", flush=True)


def main() -> None:
    args = parse_args()
    yaws = [float(y) for y in args.yaws.split(",") if y.strip()]
    rot = BASE_ROTATIONS[args.base_rotation]
    staged = json.loads(args.subjects_json.read_text())
    if Path(staged["view_dir"]).resolve() != args.view_dir.resolve():
        raise SystemExit(f"{args.subjects_json}: view {staged['view_dir']}, not {args.view_dir}")
    subjects = sorted(staged["subjects"])
    print(f"[arcface-zs] {len(subjects)} subjects (first {subjects[:3]}), mode={args.mode} "
          f"base_rotation={args.base_rotation} yaws={yaws} size={args.size}", flush=True)
    args.out_root.mkdir(parents=True, exist_ok=True)
    if args.frame_check > 0:
        frame_check(args, subjects)
        return

    meshes = [(s, t) for s in subjects for t in TOPOLOGIES]
    for t in TOPOLOGIES:
        (args.out_root / "renders" / t).mkdir(parents=True, exist_ok=True)

    # Camera: no cache across different modes, but the same rule; with --mode normals the one of the
    # shaded renders is reused (same box, condition for reusing their crop).
    camera_path = args.out_root / "renders" / "camera.json"
    t0 = time.time()
    if args.calibration_from is not None:
        src_camera = args.calibration_from.parent / "camera.json"
        camera = json.loads(src_camera.read_text())
        print(f"[arcface-zs] camera from the shaded renders: {src_camera}", flush=True)
    elif camera_path.exists() and not args.overwrite:
        camera = json.loads(camera_path.read_text())
        print(f"[arcface-zs] camera from cache: {camera_path}", flush=True)
    elif args.camera == "mesh":
        with mp.get_context("fork").Pool(args.workers, initializer=_init_render_worker,
                                         initargs=(args.view_dir, rot, args.mode)) as pool:
            per_mesh = dict(pool.map(_mesh_camera_one, [(s, t, yaws) for s, t in meshes], chunksize=8))
        camera = {"per_mesh": per_mesh, "yaws": [float(y) for y in yaws], "n_meshes": len(meshes)}
        print(f"[arcface-zs] per-mesh framing on {len(meshes)} meshes in {time.time() - t0:.0f}s", flush=True)
    else:
        camera = compute_camera(args.view_dir, meshes, yaws, rot)
        print(f"[arcface-zs] camera on {len(meshes)} meshes in {time.time() - t0:.0f}s", flush=True)
    if camera.get("base_rotation", args.base_rotation) != args.base_rotation or camera["yaws"] != yaws:
        raise SystemExit(f"camera {camera.get('base_rotation')} {camera['yaws']} != {args.base_rotation} {yaws}")
    if ("per_mesh" in camera) != (args.camera == "mesh"):
        raise SystemExit(f"camera.json {'per mesh' if 'per_mesh' in camera else 'single'}, but --camera {args.camera}")
    camera.update(base_rotation=args.base_rotation, mode=args.mode, view_dir=str(args.view_dir))
    if args.camera == "mesh":
        camera.update(camera_mode="mesh", normals=args.normals)
    camera_path.write_text(json.dumps(camera, indent=2), encoding="utf-8")
    if "per_mesh" in camera:
        scales = [c["scale"] for c in camera["per_mesh"].values()]
        print(f"[arcface-zs] per-mesh framing: scale min {min(scales):.4f} median {np.median(scales):.4f} "
              f"max {max(scales):.4f}", flush=True)
    else:
        print(f"[arcface-zs] center={np.round(camera['center'], 4).tolist()} scale={camera['scale']:.4f}", flush=True)

    def cam(s: str, t: str) -> dict:
        return camera["per_mesh"][f"{s}|{t}"] if "per_mesh" in camera else camera

    tasks = [(s, t, y, cam(s, t)["center"], cam(s, t)["scale"], args.size, str(render.render_path(args.out_root, t, s, y)))
             for s, t in meshes for y in yaws
             if args.overwrite or not render.render_path(args.out_root, t, s, y).exists()]
    print(f"[arcface-zs] {len(tasks)}/{len(meshes) * len(yaws)} renders to do with {args.workers} workers", flush=True)
    if tasks:
        t1 = time.time()
        with mp.get_context("fork").Pool(args.workers, initializer=_init_render_worker,
                                         initargs=(args.view_dir, rot, args.mode, args.normals == "vertex")) as pool:
            for done, _ in enumerate(pool.imap_unordered(_render_one, tasks, chunksize=4), start=1):
                if done % 600 == 0 or done == len(tasks):
                    print(f"[arcface-zs] render {done}/{len(tasks)} ({done / max(time.time() - t1, 1e-9):.1f}/s)",
                          flush=True)

    # Fixed crop: calibrated on the shaded renders, copied for the normal map.
    topologies = {t: list(subjects) for t in TOPOLOGIES}
    cal_path = arcface_fixed.calibration_path(args.out_root)
    if args.calibration_from is not None:
        # Never recalibrate here, not even with --overwrite: the detector on the normal map would give another
        # box, and the difference between the rows would no longer be only the appearance of the render.
        shutil.copyfile(args.calibration_from, cal_path)
        calibration = json.loads(cal_path.read_text())
        print(f"[arcface-zs] crop copied from {args.calibration_from} (same camera and geometry)", flush=True)
    else:
        calibration = perc.calibrate_arcface(topologies, yaws, args)
    for key, v in sorted(calibration["views"].items()):
        print(f"[arcface-zs] yaw {key}: {v['n_detected']} detections, median kps "
              f"{np.round(v['kps_median'], 1).tolist()}, IQR max {np.max(v['kps_iqr_px']):.1f} px", flush=True)
    control_pngs(args, subjects, yaws, calibration)

    emb = perc.stage_embed("arcface", topologies, yaws, args)
    E = np.stack([np.stack([emb[render.render_name(t, s, y)] for y in yaws]) for s, t in meshes]).astype(np.float32)
    np.savez(args.out_root / "arcface_views.npz", E=E, subjects=np.asarray([s for s, _ in meshes]),
             topologies=np.asarray([t for _, t in meshes]), yaws=np.asarray(yaws))
    print(f"[arcface-zs] {E.shape} -> {args.out_root / 'arcface_views.npz'}", flush=True)


if __name__ == "__main__":
    main()

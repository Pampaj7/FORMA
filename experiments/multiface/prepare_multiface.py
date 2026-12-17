"""Prepares the 2848 tracked Multiface meshes in REMESH format, in six topologies.

    experiments/run.sh experiments/multiface/prepare_multiface.py \
        --full-dir  datasets/Multiface/full \
        --out-dir   datasets/Multiface/prep --n-cores 8

Input:  `full/m--<date>--<time>--<subject>--GHS/tracked_mesh/<segment>/<frame>.bin`,
        i.e. 7306x3 float32 in the HEAD frame (`external/multiface/dataset.py:191` reads
        exactly this file with `np.fromfile(..., np.float32)`), plus the `.obj` next to it
        from which the topology is taken. The `.obj` files carry the same vertices in the
        rig frame: here they are used only for the faces, the geometry always comes from the `.bin`.
Output: `<out-dir>/<topology>/<subject>__<segment>__<frame>.npz` with keys `V`
        float32 / `F` int32, the same as `datasets/REMESH/npz_data_topo_500` and
        `datasets/ICT/topo`, plus `manifest.csv` and `prepare_summary.json`.

Isolated vertices
-----------------
The tracked topology has 7306 vertices but only 5471 are referenced by a face: the
remaining 1835 do not belong to the surface and must be removed, otherwise the
DiffusionNet operators find null rows in the mass matrix. The cleanup is `prepare_open_surface`
of `v2_work/genict/mesh_ops.py`, the same used by the ICT half: it removes degenerate
triangles, detached slivers and orphan vertices, and does nothing else (on an already
clean patch it is the identity).

The six topologies
------------------
`tracked` is the topology common to all subjects and all frames, hence it has
vertex-to-vertex correspondence: it is the easy case, and serves as reference.  The others
are **without correspondence** (except `noisy`, which keeps the faces), which is the condition
in which WS3a must measure, and are built with the `mesh_ops` primitives already used for
the REMESH topologies:

  `remesh` 2 iterations of umbrella smoothing (rule `remesh` of `datasets/remesh.py`),
           then a 1-to-4 midpoint subdivision and a quadric decimation to the target.
           The subdivision is there for the same reason it is in `up60k`: decimating
           10936 triangles to ~10000 would collapse 8% of the edges and leave 92%
           of the vertices where they were, i.e. an almost intact correspondence. Starting from
           43744 triangles the collapse is 77% and the retessellation is real.
  `down`   direct quadric decimation to the target, as `down8k`.
  `up`     1-to-4 midpoint subdivision followed by decimation to the target, as `up60k`:
           a pure subdivision could only land on 4x.
  `crop`   canonical cut: the lower band (chin and neck) and the two lateral bands removed.
  `noisy`  Gaussian noise on the vertices, faces unchanged, as the REMESH `noisy`.

The first three variants are "gentle" — the three scans remain clean, complete and at
comparable resolution — and on them the WS3a protocol turned out saturated (AUC ~ 1
for all metrics except the varifold, `experiments/runs/multiface_ws3a/summary.md`).  `crop`,
`noisy` and `up` are the hard version, mirroring the REMESH perturbations: partial
overlap, dirty geometry, very different resolution.

The targets are given in VERTICES (~5000, ~2500 and ~13700, i.e. ~1x, ~0.5x and ~2.5x the
resolution of the tracked patch) and converted to triangles with the V/F ratio of the
patch itself: it is the number of vertices that matters for the cost of the operators and for the
comparison between topologies.  The 0.7x factor of the REMESH `remesh` was not reused
because on this patch it would give ~3.8k vertices, outside the specification of the work package.

`crop` is not the REMESH `crop` (`mesh_ops.make_crop`, the geodesic band of 0.06 x
diagonal on the outer boundary): that removes at most 15% of the vertices and here would be of little
use.  The rule is instead an anatomical cut, the same for every mesh: the vertices below
the percentile `CROP_BOTTOM_PERCENTILE` of y are dropped (up is +y, verified from the
renders: `ws3a_render.py` brings the Multiface meshes into the renderer frame with Rx(180)) and those
outside the central band of x between the percentile `CROP_LATERAL_PERCENTILE` and its
complement; then `prepare_open_surface` cleans the boundary of the cut.  The thresholds are
percentiles of the mesh itself, like the `BOUNDARY_RADIUS_PERCENTILE` of `datasets/remesh.py`,
so the kept fraction depends neither on the scale nor on the subject: ~70% of the vertices.

`noisy` uses the relative sigma of REMESH (0.003 x bbox diagonal) and a per-frame seed
taken from the crc32 of the name: `hash()` of a string is randomized per process and with
`spawn` it would give different noise at every restart.

Units of measure
----------------
They are not documented upstream: the script measures them (bounding box of each mesh) and reports them
in `prepare_summary.json`, with a mm/cm/m verdict deduced from the median diagonal.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import re
import sys
import zlib
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "v2_work" / "genict"))
import mesh_ops as mo  # noqa: E402

# Tracked topology of Multiface, as downloaded (verified from the download).
FULL_VERTICES = 7306
FULL_TRIANGLES = 10936
SURFACE_VERTICES = 5471  # 7306 - 1835 orphans

REMESH_SMOOTH_ITERS = 2       # <commit> datasets/remesh.py::make_remesh
REMESH_TARGET_VERTICES = 5000
DOWN_TARGET_VERTICES = 2500
UP_TARGET_VERTICES = 13700    # ~2.5x SURFACE_VERTICES

NOISE_STD_BBOX_FRACTION = 0.003   # <commit> datasets/remesh.py::make_noisy
CROP_BOTTOM_PERCENTILE = 16.0     # drop the lower band (increasing y = upward)
CROP_LATERAL_PERCENTILE = 7.5     # drop the two lateral bands, one per side

TOPOLOGIES = ("tracked", "remesh", "down", "crop", "noisy", "up")

# <multiface-capture>  ->  <multiface-capture>
CAPTURE_RE = re.compile(r"^m--\d+--\d+--(?P<subject>[^-]+)--GHS$")


def subject_of(capture_dir: Path) -> str:
    m = CAPTURE_RE.match(capture_dir.name)
    if m is None:
        raise ValueError(f"unexpected capture name: {capture_dir.name}")
    return m.group("subject")


def version_of(segments: list[str]) -> str:
    """v1 = the 10 Mugsy subjects with segments `E0xx_*`, v2 = the 3 with `EXP_*`."""
    if all(s.startswith("EXP_") for s in segments):
        return "v2"
    if all(re.match(r"^E\d{3}_", s) for s in segments):
        return "v1"
    raise ValueError(f"segments neither v1 nor v2: {sorted(segments)[:3]}")


def read_obj_faces(path: Path) -> np.ndarray:
    """Triangular faces of a Multiface `.obj` (`f v/vt v/vt v/vt`, 1-based indices)."""
    faces = []
    with open(path) as fh:
        for line in fh:
            if not line.startswith("f "):
                continue
            corners = line.split()[1:]
            if len(corners) != 3:
                raise ValueError(f"{path.name}: non-triangular face ({len(corners)} sides)")
            faces.append([int(c.split("/")[0]) - 1 for c in corners])
    return np.asarray(faces, dtype=np.int32)


def triangle_target(target_vertices: int, n_verts: int, n_faces: int) -> int:
    """Triangles that give ~target_vertices on a patch with this V/F ratio."""
    return max(4, int(round(target_vertices * n_faces / n_verts)))


def make_remesh(V: np.ndarray, F: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
    """Light smoothing + re-subdivision + quadric decimation to the target."""
    Vs = mo.smooth_simple(V, F, REMESH_SMOOTH_ITERS)
    Vu, Fu = mo.subdivide_midpoint(Vs, F, 1)
    return mo.decimate_to(Vu, Fu, target)


def make_down(V: np.ndarray, F: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
    return mo.decimate_to(V, F, target)


def make_up(V: np.ndarray, F: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
    """1-to-4 re-subdivision and decimation to the target, as REMESH `up60k`."""
    Vu, Fu = mo.subdivide_midpoint(V, F, 1)
    return mo.decimate_to(Vu, Fu, target)


def make_crop(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Canonical cut of the lower band and of the two lateral ones: ~70% of the vertices.

    It is not `mo.make_crop` (the geodesic band on the boundary of `datasets/remesh.py`, which
    removes at most 15%): see the module docstring.  The thresholds are percentiles
    of the mesh itself, hence the rule is the same for every frame and every subject.
    """
    y_low = np.percentile(V[:, 1], CROP_BOTTOM_PERCENTILE)
    x_low, x_high = np.percentile(V[:, 0], [CROP_LATERAL_PERCENTILE,
                                            100.0 - CROP_LATERAL_PERCENTILE])
    keep = (V[:, 1] >= y_low) & (V[:, 0] >= x_low) & (V[:, 0] <= x_high)
    # A triangle survives only if all three vertices survive; then the cleanup
    # removes the orphans of the cut boundary and the slivers detached by the cropping.
    return mo.prepare_open_surface(V, F[np.all(keep[F], axis=1)])


def make_noisy(V: np.ndarray, F: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian noise at 0.003 x bbox diagonal, topology unchanged (REMESH `noisy`)."""
    scale = float(np.linalg.norm(V.max(axis=0) - V.min(axis=0)))
    noise = np.random.default_rng(seed).normal(0.0, NOISE_STD_BBOX_FRACTION * scale, V.shape)
    return V + noise, F


def noise_seed(name: str) -> int:
    """Stable per-frame seed: `hash()` of a string is randomized per process."""
    return zlib.crc32(name.encode("utf-8"))


def bbox_stats(V: np.ndarray) -> tuple[float, float, float, float]:
    """(extent x, y, z, diagonal) of the bounding box, in the units of the file."""
    ext = V.max(axis=0) - V.min(axis=0)
    return float(ext[0]), float(ext[1]), float(ext[2]), float(np.linalg.norm(ext))


# ------------------------------------------------------------------ one frame at a time

def process_frame(task: tuple) -> tuple[str, str, list[dict]]:
    bin_str, out_dir_str, subject, segment, frame, version, faces_str, overwrite = task
    bin_path, out_dir = Path(bin_str), Path(out_dir_str)
    name = f"{subject}__{segment}__{frame}"
    out = {t: out_dir / t / f"{name}.npz" for t in TOPOLOGIES}

    try:
        rows: list[dict] = []
        # One variant at a time and only the missing ones: so adding `crop`, `noisy`
        # and `up` to an existing prep does not recompute (or rewrite) the other three.
        todo = [t for t in TOPOLOGIES if overwrite or not out[t].exists()]
        if todo:
            F_full = np.load(faces_str)["F"]
            V_full = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 3).astype(np.float64)
            if len(V_full) != FULL_VERTICES:
                raise ValueError(f"{len(V_full)} vertices instead of {FULL_VERTICES}")

            V, F = mo.prepare_open_surface(V_full, F_full)
            builders = {
                "tracked": lambda: (V, F),
                "remesh": lambda: make_remesh(V, F, triangle_target(REMESH_TARGET_VERTICES, len(V), len(F))),
                "down": lambda: make_down(V, F, triangle_target(DOWN_TARGET_VERTICES, len(V), len(F))),
                "up": lambda: make_up(V, F, triangle_target(UP_TARGET_VERTICES, len(V), len(F))),
                "crop": lambda: make_crop(V, F),
                "noisy": lambda: make_noisy(V, F, seed=noise_seed(name)),
            }
            for topology in todo:
                Vt, Ft = builders[topology]()
                if not np.isfinite(Vt).all():
                    raise ValueError(f"{topology}: non-finite vertices")
                mo.save_variant(Vt, Ft, out[topology])

        for topology in TOPOLOGIES:
            with np.load(out[topology]) as d:
                Vt, Ft = d["V"].astype(np.float64), d["F"]
            ex, ey, ez, diag = bbox_stats(Vt)
            rows.append({
                "name": name, "subject": subject, "segment": segment, "frame": frame,
                "version": version, "topology": topology,
                "n_vertices": len(Vt), "n_faces": len(Ft),
                "bbox_x": round(ex, 4), "bbox_y": round(ey, 4), "bbox_z": round(ez, 4),
                "bbox_diag": round(diag, 4),
                "npz": str(out[topology].relative_to(REPO_ROOT)),
            })
        return "[ok]", name, rows
    except Exception as exc:  # a broken mesh must not stop the batch
        return "[fail]", f"{name}: {type(exc).__name__}: {exc}", []


# ------------------------------------------------------------------ collection of the inputs

def collect_frames(full_dir: Path) -> tuple[list[tuple[str, str, str, str, Path]], dict]:
    """(subject, segment, frame, version, path of the .bin) for each frame, plus an index."""
    frames = []
    per_subject: dict[str, list[str]] = {}
    for capture in sorted(full_dir.iterdir()):
        mesh_root = capture / "tracked_mesh"
        if not mesh_root.is_dir():
            continue
        subject = subject_of(capture)
        segments = sorted(d.name for d in mesh_root.iterdir() if d.is_dir())
        version = version_of(segments)
        per_subject[subject] = segments
        for segment in segments:
            for bin_path in sorted((mesh_root / segment).glob("*.bin")):
                frames.append((subject, segment, bin_path.stem, version, bin_path))
    if not frames:
        raise FileNotFoundError(f"no tracked_mesh/*/*.bin under {full_dir}")
    return frames, per_subject


def reference_faces(full_dir: Path, frames: list) -> np.ndarray:
    """Faces of the tracked topology, verified identical on one `.obj` per subject."""
    by_subject: dict[str, Path] = {}
    for subject, _segment, _frame, _version, bin_path in frames:
        by_subject.setdefault(subject, bin_path.with_suffix(".obj"))

    ref_subject, ref_path = sorted(by_subject.items())[0]
    F = read_obj_faces(ref_path)
    if F.shape != (FULL_TRIANGLES, 3) or int(F.max()) != FULL_VERTICES - 1:
        raise ValueError(f"{ref_path}: {F.shape} faces, max index {int(F.max())}")
    for subject, obj_path in sorted(by_subject.items())[1:]:
        if not np.array_equal(read_obj_faces(obj_path), F):
            raise ValueError(f"the topology of {subject} does not coincide with that of {ref_subject}")
    return F


def unit_verdict(diag_median: float) -> str:
    """A human head is ~25 cm: the bbox diagonal tells in which unit it is written."""
    if 100.0 <= diag_median <= 1000.0:
        return "mm"
    if 10.0 <= diag_median < 100.0:
        return "cm"
    if 0.1 <= diag_median < 10.0:
        return "m"
    return "unknown"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--full-dir", type=Path, default=REPO_ROOT / "datasets/Multiface/full")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "datasets/Multiface/prep")
    p.add_argument("--n-frames", type=int, default=0, help="0 = all, >0 for a quick test")
    p.add_argument("--n-cores", type=int, default=1)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()

    frames, per_subject = collect_frames(a.full_dir)
    if a.n_frames:
        frames = frames[: a.n_frames]
    print(f"{len(frames)} frames, {len(per_subject)} subjects  {a.full_dir} -> {a.out_dir}", flush=True)

    F_full = reference_faces(a.full_dir, frames)
    print(f"tracked topology: {FULL_VERTICES} vertices / {len(F_full)} faces, "
          f"identical on all {len(per_subject)} subjects", flush=True)

    # The topology is fixed, hence the cleanup can be done only once here and the
    # result holds for every frame: it serves to print the targets before starting.
    V_probe = np.fromfile(frames[0][4], dtype=np.float32).reshape(-1, 3).astype(np.float64)
    V_ref, F_ref = mo.prepare_open_surface(V_probe, F_full)
    n_comp, _ = __import__("igl").facet_components(np.asarray(F_ref, dtype=np.int64))
    print(f"after the cleanup: {len(V_ref)} vertices / {len(F_ref)} faces, "
          f"{FULL_VERTICES - len(V_ref)} orphans removed, {n_comp} component(s)", flush=True)
    t_remesh = triangle_target(REMESH_TARGET_VERTICES, len(V_ref), len(F_ref))
    t_down = triangle_target(DOWN_TARGET_VERTICES, len(V_ref), len(F_ref))
    t_up = triangle_target(UP_TARGET_VERTICES, len(V_ref), len(F_ref))
    print(f"targets: remesh {t_remesh} triangles (~{REMESH_TARGET_VERTICES} vertices), "
          f"down {t_down} triangles (~{DOWN_TARGET_VERTICES} vertices), "
          f"up {t_up} triangles (~{UP_TARGET_VERTICES} vertices)", flush=True)
    V_crop, F_crop = make_crop(V_ref, F_ref)
    print(f"crop: {len(V_crop)} vertices / {len(F_crop)} faces on the first frame, i.e. "
          f"{len(V_crop) / len(V_ref):.1%} of the vertices (thresholds: y below the "
          f"{CROP_BOTTOM_PERCENTILE}th percentile, x outside the {CROP_LATERAL_PERCENTILE}-"
          f"{100.0 - CROP_LATERAL_PERCENTILE})", flush=True)

    for topology in TOPOLOGIES:
        (a.out_dir / topology).mkdir(parents=True, exist_ok=True)

    # The faces travel to the workers as an npz on disk and not as an array in the task: with `spawn`
    # every task is serialized once per frame, and 10936x3 int32 x 2848 tasks are
    # 370 MB of useless pickle.
    faces_cache = a.out_dir / ".tracked_faces.npz"
    np.savez(faces_cache, F=F_full)

    tasks = [(str(bin_path), str(a.out_dir), subject, segment, frame, version,
              str(faces_cache), a.overwrite)
             for subject, segment, frame, version, bin_path in frames]

    if a.n_cores > 1:
        try:
            mp.set_start_method("spawn", force=True)
        except RuntimeError:
            pass
        pool = mp.Pool(processes=a.n_cores)
        results = pool.imap_unordered(process_frame, tasks)
    else:
        pool, results = None, map(process_frame, tasks)

    rows: list[dict] = []
    failures: list[str] = []
    ok = 0
    try:
        for i, (status, msg, frame_rows) in enumerate(results, start=1):
            if status == "[ok]":
                ok += 1
                rows.extend(frame_rows)
            else:
                failures.append(msg)
            if status != "[ok]" or i % 200 == 0 or i <= 3:
                print(f"[{i}/{len(tasks)}] {status} {msg}", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    print(f"\nDone. ok={ok} fail={len(failures)}")
    for msg in failures[:20]:
        print(f"  - {msg}")

    fields = ["name", "subject", "segment", "frame", "version", "topology",
              "n_vertices", "n_faces", "bbox_x", "bbox_y", "bbox_z", "bbox_diag", "npz"]
    rows.sort(key=lambda r: (r["topology"], r["name"]))
    manifest = a.out_dir / "manifest.csv"
    with open(manifest, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"manifest: {manifest} ({len(rows)} rows)")

    # --- summary: units, scale, counts per topology -----------------------------
    summary = {
        "full_dir": str(a.full_dir),
        "out_dir": str(a.out_dir),
        "n_frames": ok,
        "n_subjects": len(per_subject),
        "n_failures": len(failures),
        "tracked_full_vertices": FULL_VERTICES,
        "tracked_surface_vertices": len(V_ref),
        "tracked_faces": len(F_ref),
        "orphan_vertices": FULL_VERTICES - len(V_ref),
        "triangle_targets": {"remesh": t_remesh, "down": t_down, "up": t_up},
        "crop_rule": {"bottom_percentile": CROP_BOTTOM_PERCENTILE,
                      "lateral_percentile": CROP_LATERAL_PERCENTILE,
                      "kept_vertices_first_frame": len(V_crop),
                      "kept_fraction_first_frame": round(len(V_crop) / len(V_ref), 4)},
        "noise_std_bbox_fraction": NOISE_STD_BBOX_FRACTION,
        "topologies": {},
    }
    for topology in TOPOLOGIES:
        sel = [r for r in rows if r["topology"] == topology]
        if not sel:
            continue
        nv = np.asarray([r["n_vertices"] for r in sel])
        nf = np.asarray([r["n_faces"] for r in sel])
        diag = np.asarray([r["bbox_diag"] for r in sel])
        ext = np.asarray([[r["bbox_x"], r["bbox_y"], r["bbox_z"]] for r in sel])
        summary["topologies"][topology] = {
            "n_meshes": len(sel),
            "n_vertices": {"min": int(nv.min()), "median": float(np.median(nv)), "max": int(nv.max())},
            "n_faces": {"min": int(nf.min()), "median": float(np.median(nf)), "max": int(nf.max())},
            "bbox_diag": {"min": round(float(diag.min()), 3),
                          "median": round(float(np.median(diag)), 3),
                          "max": round(float(diag.max()), 3)},
            "bbox_extent_median": [round(float(x), 3) for x in np.median(ext, axis=0)],
            "unit": unit_verdict(float(np.median(diag))),
        }
        s = summary["topologies"][topology]
        print(f"  {topology}: {s['n_meshes']} meshes, vertices {s['n_vertices']}, "
              f"faces {s['n_faces']}, bbox diag {s['bbox_diag']} -> unit {s['unit']}")

    summary_path = a.out_dir / "prepare_summary.json"
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"summary: {summary_path}")

    faces_cache.unlink(missing_ok=True)
    if failures:
        raise SystemExit(1)


def demo(argv: list[str]) -> None:
    """Self-check: keys, types, orphans, and the property that matters for WS3a.

    That property is that `remesh`, `down`, `up` and `crop` are **not** a fixed set of
    indices: if two different meshes ended up with the same faces, between them there would
    again be a vertex-to-vertex correspondence and the pair would no longer measure the case
    without correspondence. `noisy` instead keeps the faces by definition, hence it sits with
    `tracked` among the fixed-index topologies. That a single variant shares some
    vertices with ITS tracked is instead normal and expected for an edge-collapse
    decimation (REMESH `down8k` behaves the same way): it is printed as
    a diagnostic, not verified.

    The frames are taken at a constant step over the sorted list, so they fall on different
    subjects instead of all inside the first segment.
    """
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "datasets/Multiface/prep")
    p.add_argument("--n-frames", type=int, default=6)
    a, _ = p.parse_known_args(argv)

    everything = sorted(q.stem for q in (a.out_dir / "tracked").glob("*.npz"))
    assert everything, f"npz files needed in {a.out_dir}/tracked"
    n = min(a.n_frames, len(everything))
    step = max(1, len(everything) // n)
    names = everything[::step][:n]

    faces: dict[str, list[np.ndarray]] = {t: [] for t in TOPOLOGIES}
    for name in names:
        loaded = {}
        for topology in TOPOLOGIES:
            with np.load(a.out_dir / topology / f"{name}.npz") as d:
                V, F = d["V"], d["F"]
            assert V.dtype == np.float32 and F.dtype == np.int32, (V.dtype, F.dtype)
            assert int(F.max()) == len(V) - 1, f"{name}/{topology}: unreferenced vertices"
            assert np.isfinite(V).all(), f"{name}/{topology}: non-finite vertices"
            loaded[topology] = (V.astype(np.float64), F)
            faces[topology].append(F)
            print(f"  {name}/{topology}: V={len(V)} F={len(F)}")
        Vt = loaded["tracked"][0]
        for topology in ("remesh", "down", "up", "crop"):
            Vx = loaded[topology][0]
            _, counts = np.unique(np.vstack([Vt, Vx]), axis=0, return_counts=True)
            shared = int((counts > 1).sum())
            print(f"  {name}/{topology}: vertices coinciding with its tracked "
                  f"{shared}/{len(Vx)} ({shared / len(Vx):.1%})")
        # The three hard variants, measured: the crop must keep ~70%, the up raise them to ~2.5x
        # and the noisy move them by ~0.003 x diagonal without touching the faces.
        Vn = loaded["noisy"][0]
        diag = float(np.linalg.norm(Vt.max(axis=0) - Vt.min(axis=0)))
        print(f"  {name}: crop {len(loaded['crop'][0]) / len(Vt):.1%} of the vertices, "
              f"up {len(loaded['up'][0]) / len(Vt):.2f}x, noisy rms displacement "
              f"{float(np.sqrt(((Vn - Vt) ** 2).sum(axis=1).mean())) / diag:.4f} x diagonal")

    def all_equal(arrays: list[np.ndarray]) -> bool:
        return all(a_.shape == arrays[0].shape and np.array_equal(a_, arrays[0]) for a_ in arrays)

    for topology in ("tracked", "noisy"):
        assert all_equal(faces[topology]), f"{topology} is not a fixed-index topology"
    for topology in ("remesh", "down", "up", "crop"):
        assert not all_equal(faces[topology]), \
            f"{topology}: {len(names)} meshes with the same faces, the correspondence is not broken"
    print(f"demo OK on {len(names)} frames: tracked/noisy with fixed indices, "
          "remesh/down/up/crop with faces differing from mesh to mesh")


if __name__ == "__main__":
    if "--demo" in sys.argv:
        demo(sys.argv[1:])
    else:
        main()

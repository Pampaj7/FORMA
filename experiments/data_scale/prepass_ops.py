#!/usr/bin/env python3
"""Pre-pass of the DiffusionNet operators on /tmp, from the geometry only (option (c)).

    experiments/run.sh experiments/data_scale/prepass_ops.py --out-dir /tmp/$SLURM_JOB_ID/view \
        --tars shard_00000.tar shard_00001.tar --geom-dirs datasets/ICT/topo --n-proc 16 \
        [--subjects list.txt] [--labels original,remesh,...] [--convention areanorm]

Sources: tar files of gen_ict_shard.py (members ``id<g>_GTready_<label>.npz`` with V/F) and/or
already existing geometry directories. ``--subjects`` (one id per line) and ``--labels``
restrict to a block. Output: FLAT layout read by the frozen loader
``GTReadyDatasetNPZ``, i.e. a view ready for the trainer.

Conventions, each IDENTICAL to the script that produced the operators in use:
  ``areanorm``      v2_work/potential/areanorm_operators.py (centred mesh, total area 1,
                    diffusion-net ``compute_operators``, k_eig 128): the same five lines;
  ``robust_area1``  experiments/models/robust_area1_operators.py::process, called as it is.
``areanorm`` encoding: the keys of ``potential_operators.save_npz``, with faces and COO indices
in int32 and NOT compressed npz. The loader converts them (``.long()``), so the tensors that
come out of the loader are the usual ones (measured: deviation 0 on the embedding,
experiments/data_scale/study_options.json), and reading costs as much as today (51 ms against 55 per
sample, loader_timing.json): compression would cost +36 ms at every read.

``--transform`` (off by default): per domain {"R": 3x3, "flip_faces": bool}, applied to the
geometry BEFORE the operators to canonicalize the frame (``apply_frame``). Measured on real
data: BFM has the nose towards -z and up towards -y, i.e. R = Rx(180) = diag(1,-1,-1), and normals pointing
inwards (ICT outwards), i.e. flip_faces true. ``areanorm`` only.

The geometry extracted from the tar files is deleted at the end of the pre-pass (``keep_geom`` to keep it).

Atomic write (tmp + rename) and existing files skipped: it can be relaunched. One process
per core, single-threaded (OMP/MKL at 1 must be set by the caller).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "v2_work" / "potential"))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "models"))
sys.path.insert(0, str(REPO_ROOT / "diffusion-net" / "src"))

K_EIG = 128
SPARSE = ("L", "gradX", "gradY")


def domain_of_name(name: str) -> str:
    """bfm/flame/ict from the id, like train_v2.domain_of (BFM <1000, FLAME 1000-9999, ICT >=10000)."""
    num = int(name.split("_GTready_")[0][2:])
    if 100000 <= num < 200000:          # GNM Head, like train_v2.GNM_RANGE
        return "gnm"
    return "bfm" if num < 1000 else ("ict" if num >= 10000 else "flame")


def apply_frame(V: np.ndarray, F: np.ndarray, spec) -> tuple[np.ndarray, np.ndarray]:
    """Canonicalization of the frame, BEFORE the operators.

    ``spec`` = {"R": 3x3 matrix, "flip_faces": bool} (a bare matrix counts as {"R": matrix}).
    The vertices become ``V @ R.T``. The vertex order of every triangle is reversed if
    ``det(R) < 0`` XOR ``flip_faces``: a reflection alone reverses the orientation of the
    normals and it is compensated; ``flip_faces`` reverses it in addition, independently of R, to
    bring the BFM normals (inwards) to the side of the ICT ones (outwards). It matters
    because the tangent frames, and hence gradX/gradY, follow the normals.
    """
    if not isinstance(spec, dict):
        spec = {"R": spec}
    R = np.asarray(spec.get("R", np.eye(3)), dtype=np.float64)
    V = V @ R.T
    if (np.linalg.det(R) < 0) != bool(spec.get("flip_faces", False)):
        F = F[:, [0, 2, 1]]
    return V, F


COMPRESS = {"on": False}   # set by run(): the trainer decompresses only once, at loading


def ops_areanorm(src: Path, out: Path, transform: dict | None = None) -> None:
    import torch
    from areanorm_operators import total_area
    from diffusion_net.geometry import compute_operators
    from potential_operators import load_mesh

    # == v2_work/potential/areanorm_operators.py::main, body of the loop
    V, F = load_mesh(src)
    spec = (transform or {}).get(domain_of_name(src.name))
    if spec is not None:
        V, F = apply_frame(V, F, spec)
    A = total_area(V, F)
    if not np.isfinite(A) or A <= 0:
        raise ValueError(f"invalid area: {A}")
    V = (V - V.mean(0)) / np.sqrt(A)
    Vt = torch.tensor(V, dtype=torch.float32)
    Ft = torch.tensor(F, dtype=torch.int32)
    _, mass, L, evals, evecs, gX, gY = compute_operators(Vt, Ft, k_eig=K_EIG)
    # == potential_operators.save_npz, with int32 in place of int64
    data = {"verts": V.astype(np.float32), "faces": F.astype(np.int32), "mass": mass.numpy(),
            "evals": evals.numpy(), "evecs": evecs.numpy()}
    for name, t in zip(SPARSE, (L, gX, gY)):
        c = t.coalesce()
        data[f"{name}_indices"] = c.indices().numpy().astype(np.int32)
        data[f"{name}_values"] = c.values().numpy()
        data[f"{name}_shape"] = np.array(c.shape)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp.npz")
    (np.savez_compressed if COMPRESS["on"] else np.savez)(tmp, **data)
    os.replace(tmp, out)


def ops_robust_area1(src: Path, out: Path, transform: dict | None = None) -> None:
    from robust_area1_operators import process
    if transform:
        raise ValueError("robust_area1: frame canonicalization not supported")
    if src.name != out.name:
        raise ValueError("robust_area1: the output name is that of the source")
    process(src, out.parent, K_EIG)


CONVENTIONS = {"areanorm": ops_areanorm, "robust_area1": ops_robust_area1}


def _work(task: tuple) -> tuple[str, float, str]:
    src, out, conv, transform, compress = task
    COMPRESS["on"] = bool(compress)
    t0 = time.time()
    try:
        CONVENTIONS[conv](Path(src), Path(out), transform)
        return Path(src).name, time.time() - t0, ""
    except Exception as exc:  # noqa: BLE001  (a broken mesh must not stop the block)
        return Path(src).name, time.time() - t0, f"{type(exc).__name__}: {exc}"


def wanted(name: str, subjects: set[str] | None, labels: set[str] | None) -> bool:
    if not name.endswith(".npz") or "_GTready_" not in name:
        return False
    sid, label = name[:-4].split("_GTready_", 1)
    return (subjects is None or sid in subjects) and (labels is None or label in labels)


def stage_geometry(tars: list[Path], geom_dirs: list[Path], dest: Path,
                   subjects: set[str] | None, labels: set[str] | None,
                   tar_index: Path | None = None) -> list[Path]:
    """Selected geometry in ``dest`` (extracted from the tar files, symlinks for the directories).

    With ``tar_index`` (cache_budget.py index) the members are read by offset: no scan
    of the 3,500 scattered headers of every tar, which on cold shared storage costs ~10 s per tar.
    """
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    if tar_index is not None and tars:
        sys.path.insert(0, str(THIS_DIR))
        from cache_budget import load_index, read_member
        idx = load_index(tar_index)
        keep_tars = {Path(t).name for t in tars}
        tar_names = [str(x) for x in idx["tars"]]
        handles: dict = {}
        try:
            for i, n in enumerate(idx["names"]):
                n = str(n)
                if tar_names[int(idx["tar_id"][i])] in keep_tars and wanted(n, subjects, labels):
                    p = dest / n
                    if not p.exists():
                        p.write_bytes(read_member(idx, i, handles))
                    out.append(p)
        finally:
            for fh in handles.values():
                fh.close()
        tars = []
    for t in tars:
        with tarfile.open(t) as tar:
            for m in tar:
                if m.isfile() and wanted(m.name, subjects, labels):
                    p = dest / m.name
                    if not p.exists():
                        with tar.extractfile(m) as fh:
                            p.write_bytes(fh.read())
                    out.append(p)
    for d in geom_dirs:
        for p in sorted(d.iterdir()):
            if wanted(p.name, subjects, labels):
                q = dest / p.name
                if not q.exists():
                    q.symlink_to(p.resolve())
                out.append(q)
    return sorted(out)


def run(out_dir: Path, tars: list[Path], geom_dirs: list[Path], n_proc: int,
        subjects: set[str] | None = None, labels: set[str] | None = None,
        convention: str = "areanorm", geom_stage: Path | None = None,
        transform: dict | None = None, compress: bool = False, keep_geom: bool = False,
        tar_index: Path | None = None) -> dict:
    """Pre-pass. The geometry extracted in ``geom_stage`` (~3 GB per shard block) is
    deleted at the end, unless ``keep_geom``: left there it would pile up on /tmp, which is RAM."""
    out_dir.mkdir(parents=True, exist_ok=True)
    geom_stage = geom_stage or out_dir.parent / f"{out_dir.name}_geom"
    t0 = time.time()
    srcs = stage_geometry(tars, geom_dirs, geom_stage, subjects, labels, tar_index)
    t_stage = time.time() - t0
    todo = [(str(p), str(out_dir / p.name), convention, transform, compress) for p in srcs
            if not (out_dir / p.name).exists()]
    # the largest first: up60k costs 10x down8k, at the end of the queue it would lengthen the block
    todo.sort(key=lambda t: -Path(t[0]).stat().st_size)
    t1 = time.time()
    if n_proc > 1 and todo:
        with mp.get_context("spawn").Pool(n_proc) as pool:
            res = pool.map(_work, todo, chunksize=1)
    else:
        res = [_work(t) for t in todo]
    wall = time.time() - t1
    if not keep_geom:
        import shutil
        shutil.rmtree(geom_stage, ignore_errors=True)
    fails = [f"{n}: {e}" for n, _, e in res if e]
    return {"n_meshes": len(srcs), "n_computed": len(todo), "n_failed": len(fails),
            "failures": fails[:20], "stage_seconds": t_stage, "wall_seconds": wall,
            "cpu_seconds": float(sum(s for _, s, _ in res)), "n_proc": n_proc,
            "convention": convention}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tars", type=Path, nargs="*", default=[])
    ap.add_argument("--geom-dirs", type=Path, nargs="*", default=[])
    ap.add_argument("--subjects", type=Path, default=None, help="one id per line")
    ap.add_argument("--labels", default="", help="comma-separated labels; empty = all")
    ap.add_argument("--convention", choices=sorted(CONVENTIONS), default="areanorm")
    ap.add_argument("--n-proc", type=int, default=1)
    ap.add_argument("--tar-index", type=Path, default=None,
                    help="index of the members of the tar files (cache_budget.py index): read by offset")
    ap.add_argument("--compress", action="store_true",
                    help="compressed npz (6.2 against 8.2 MB/ICT mesh): for the trainer, which decompresses "
                         "once when loading into the cache; read at every sample it would cost +36 ms")
    ap.add_argument("--transform", default="",
                    help='JSON {domain: {"R": 3x3, "flip_faces": bool}} applied to the geometry before '
                         'the operators, e.g. \'{"bfm": {"R": [[1,0,0],[0,-1,0],[0,0,-1]], '
                         '"flip_faces": true}}\' (Rx 180 degrees, BFM in the ICT frame); empty = none')
    a = ap.parse_args()
    subjects = set(a.subjects.read_text().split()) if a.subjects else None
    labels = set(a.labels.split(",")) if a.labels else None
    transform = json.loads(a.transform) if a.transform else None
    rep = run(a.out_dir, a.tars, a.geom_dirs, a.n_proc, subjects, labels, a.convention,
              transform=transform, compress=a.compress, tar_index=a.tar_index)
    print(rep, flush=True)
    raise SystemExit(1 if rep["n_failed"] else 0)


if __name__ == "__main__":
    main()

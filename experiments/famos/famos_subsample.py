#!/usr/bin/env python3
"""Subsampled FaMoS registrations, one npz per subject, plus the neutral reference shape.

    experiments/run.sh experiments/famos/famos_subsample.py --stride 10 --workers 24

For every subject of the split (``experiments/famos/split.json``), in ``datasets/FAMOS/train/`` or
``datasets/FAMOS/test/`` according to the split -- the TEST persons NEVER end up in ``train/``,
checked on the ids at the end:

Frames: at 60 fps the neighbours are almost equal, so for every sequence one every ``--stride``
in the sorted list of the registered frames (positions 0, stride, 2 stride, ...: by POSITION, not
by frame number, so a gap in the registration does not remove samples). All the sequences,
including the head rotations and ``sentence``: the sequence stays in the ``seq`` field.

Neutral reference shape: FaMoS has no neutral sequence, but every sequence starts from the neutral
face. The FIRST registered frames of all the sequences of the subject are taken and:
  1. brought into the unified FLAME region (``v3_work/unified_gt``, ``flame`` map: FaMoS is already
     in FLAME topology) with similarity Procrustes towards mu, distances g in mm like the GT;
  2. medoid = the first frame with the minimum sum of distances from the others;
  3. the first frames within 2 x the median of the distances from the medoid are kept (removing those that started
     already in expression or with a wrong registration);
  4. neutral = mean of the kept ones, each aligned RIGIDLY (without scale) to the medoid on the points of the
     unified region weighted by area, applying the same transformation to the whole FLAME mesh
     (like the mean of the Multiface neutrals in ``shapes.py``).
Reproducibility check: the same mean on the even and odd halves of the kept frames, distance g between the
two (the noise of the estimate, to be compared with the distances between persons).

Output ``<subject>.npz`` (float32, mm = registrations x 1000): ``V`` (n, 5023, 3), ``seq``, ``frame``,
``V_neutral`` (5023, 3), ``neutral_from``, ``first_frames``, ``first_dist_to_medoid_mm``,
``neutral_halves_mm``; ``datasets/FAMOS/flame_faces.npy`` (the FLAME faces, equal for all, checked
on every first frame); ``datasets/FAMOS/manifest.json`` with the counts and the check of the split.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(THIS_DIR.parents[1] / "v3_work" / "unified_gt"))

import famos_common as fc  # noqa: E402
import ugt as C  # noqa: E402
from shapes import Space, unified_distances  # noqa: E402

NEUTRAL_KEEP = 2.0      # x median of the distances from the medoid

_SP: Space | None = None
_F_REF: np.ndarray | None = None


def _init(F_ref: np.ndarray) -> None:
    global _SP, _F_REF
    _SP = Space()
    _F_REF = F_ref


def unified_s(sp: Space, V: np.ndarray) -> np.ndarray:
    """s_i (k, 3n) of FLAME meshes (k, 5023, 3) in mm, like shapes.py."""
    a, _, _ = sp.align(sp.map("flame", V))
    return sp.svec(a)


def neutral_shape(sp: Space, Vf: np.ndarray) -> dict:
    """Steps 1-4 of the docstring on (k, 5023, 3) first frames."""
    S = unified_s(sp, Vf)
    D = unified_distances(S, S, sp.A)
    med = int(np.argmin(D.sum(1)))
    d = D[:, med]
    thr = NEUTRAL_KEEP * float(np.median(np.delete(d, med)))
    keep = np.flatnonzero(d <= thr)
    P = sp.map("flame", Vf)
    aligned = []
    for k in keep:
        s, R, t = C.umeyama(P[k], P[med], sp.w, scale=False)
        aligned.append(C.apply_sim(Vf[k].astype(np.float64), s, R, t))
    aligned = np.stack(aligned)
    Vn = aligned.mean(0)
    halves = float("nan")
    if len(keep) >= 4:
        Sh = unified_s(sp, np.stack([aligned[0::2].mean(0), aligned[1::2].mean(0)]))
        halves = float(unified_distances(Sh[:1], Sh[1:], sp.A)[0, 0])
    return {"V": Vn, "keep": keep, "medoid": med, "dist": d, "threshold": thr, "halves": halves}


def process(task: tuple) -> dict:
    subject, split, stride, out_path, overwrite = task
    out_path = Path(out_path)
    if out_path.exists() and not overwrite:
        with np.load(out_path) as z:
            return {"subject": subject, "status": "skip", "n_frames": int(len(z["frame"])),
                    "bytes": out_path.stat().st_size, "neutral_halves_mm": float(z["neutral_halves_mm"])}
    t0 = time.time()
    seq_dirs = sorted(p for p in (fc.REG_DIR / subject).iterdir() if p.is_dir())
    V, seq, frame, firsts, Vfirst = [], [], [], [], []
    for sd in seq_dirs:
        frames = fc.frames_of(sd, "ply")
        if not frames:
            continue
        for pos, (f, path) in enumerate(frames):
            if pos % stride:
                continue
            if pos == 0:
                v, F = fc.read_reg(path, with_faces=True)
                if not np.array_equal(F, _F_REF):
                    raise RuntimeError(f"{path}: faces different from the reference FLAME topology")
                firsts.append(f"{sd.name}.{f:06d}")
                Vfirst.append(v)
            else:
                v = fc.read_reg(path)
            V.append(v)
            seq.append(sd.name)
            frame.append(f)
    V = np.stack(V).astype(np.float32) * np.float32(1000.0)          # m -> mm
    Vfirst = np.stack(Vfirst).astype(np.float64) * 1000.0
    if not np.isfinite(V).all():
        raise RuntimeError(f"{subject}: non-finite vertices")
    nt = neutral_shape(_SP, Vfirst)
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez(tmp, V=V, seq=np.asarray(seq), frame=np.asarray(frame, dtype=np.int32),
             V_neutral=nt["V"].astype(np.float32), neutral_from=np.asarray(firsts)[nt["keep"]],
             neutral_medoid=np.asarray(firsts[nt["medoid"]]), first_frames=np.asarray(firsts),
             first_dist_to_medoid_mm=nt["dist"].astype(np.float32), neutral_threshold_mm=np.float32(nt["threshold"]),
             neutral_halves_mm=np.float32(nt["halves"]), subject=np.asarray(subject), split=np.asarray(split),
             stride=np.int32(stride), units=np.asarray("mm"))
    tmp.replace(out_path)
    return {"subject": subject, "status": "ok", "n_frames": len(frame), "n_sequences": len(firsts),
            "n_neutral_kept": int(len(nt["keep"])), "neutral_threshold_mm": nt["threshold"],
            "neutral_halves_mm": nt["halves"], "bytes": out_path.stat().st_size, "seconds": time.time() - t0}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--stride", type=int, default=10)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--subjects", default="", help="comma-separated subset (test); empty = all")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()

    split = fc.load_split()
    test, train = set(split["test"]), set(split["train"])
    todo = sorted(test | train)
    if a.subjects:
        todo = [s for s in todo if s in set(a.subjects.split(","))]
    fc.TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    fc.TEST_DIR.mkdir(parents=True, exist_ok=True)
    _, F_ref = fc.read_reg(fc.frames_of(sorted((fc.REG_DIR / todo[0]).iterdir())[0], "ply")[0][1], with_faces=True)
    np.save(fc.FLAME_FACES, F_ref)

    tasks = []
    for s in todo:
        sp = "test" if s in test else "train"
        out = (fc.TEST_DIR if sp == "test" else fc.TRAIN_DIR) / f"{s}.npz"
        tasks.append((s, sp, a.stride, str(out), a.overwrite))
    print(f"[famos-sub] {len(tasks)} subjects, stride {a.stride}, {a.workers} processes", flush=True)
    rows = []
    with mp.get_context("fork").Pool(a.workers, initializer=_init, initargs=(F_ref,)) as pool:
        for r in pool.imap_unordered(process, tasks):
            rows.append(r)
            print(f"[famos-sub] {len(rows)}/{len(tasks)} {r['subject']} {r['status']} frames={r['n_frames']} "
                  f"neutral: kept {r.get('n_neutral_kept', '-')}, halves {r['neutral_halves_mm']:.3f} mm "
                  f"({r['bytes'] / 1e6:.0f} MB)", flush=True)
    rows.sort(key=lambda r: r["subject"])

    # explicit check of the split on the ids, on what is REALLY on disk
    on_train = sorted(q.stem for q in fc.TRAIN_DIR.glob("FaMoS_subject_*.npz"))
    on_test = sorted(q.stem for q in fc.TEST_DIR.glob("FaMoS_subject_*.npz"))
    leaked = sorted(set(on_train) & test)
    for q in fc.TRAIN_DIR.glob("FaMoS_subject_*.npz"):
        with np.load(q) as z:
            if str(z["subject"]) != q.stem or str(z["split"]) != "train" or str(z["subject"]) in test:
                leaked.append(q.name)
    split_check = {"train_files": len(on_train), "test_files": len(on_test),
                   "test_subjects_in_train_dir": leaked,
                   "train_dir_subjects_not_in_split_train": sorted(set(on_train) - train),
                   "test_dir_equals_split_test": set(on_test) == test if not a.subjects else None}
    halves = np.array([r["neutral_halves_mm"] for r in rows], dtype=float)
    man = {"stride": a.stride, "units": "mm (FaMoS registrations x 1000)", "neutral_rule": __doc__.split("Neutral reference shape")[1]
           .split("Output")[0].strip(), "n_subjects": len(rows), "n_frames": int(sum(r["n_frames"] for r in rows)),
           "bytes": int(sum(r["bytes"] for r in rows)),
           "neutral_halves_mm": {"median": float(np.nanmedian(halves)), "max": float(np.nanmax(halves))},
           "split_check": split_check, "subjects": rows}
    (fc.OUT_ROOT / "manifest.json").write_text(json.dumps(man, indent=1, default=float) + "\n")
    print(f"[famos-sub] {man['n_frames']} frames, {man['bytes'] / 1e9:.2f} GB; neutral, distance between the halves "
          f"median {man['neutral_halves_mm']['median']:.3f} mm; split check {split_check}", flush=True)
    if leaked or split_check["train_dir_subjects_not_in_split_train"] or split_check["test_dir_equals_split_test"] is False:
        raise SystemExit("ERROR: split violated on disk")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Freezing of the Ava-256 GT and views and fingerprint check (decision of 11 October, BEFORE any
evaluation).

    v3_work/unified_gt/run.sh experiments/ava256/ava_freeze.py freeze      (last step of ava_build.sbatch)
    v3_work/unified_gt/run.sh experiments/ava256/ava_freeze.py verify
    v3_work/unified_gt/run.sh experiments/ava256/ava_freeze.py supp        (once: supplementary fingerprints, 12 October)

``freeze``: fingerprints of the CONTENT (the npz files have dates in the zip, the files change at every write): sha256 of ``V``
float32 and ``F`` int32 of every mesh of the ``eval_view`` and ``calib_view`` views (``ava_views.mesh_sha256``), sha256 of
``D_orig`` float32 and of the names of every GT (``ava_gt.content_sha256``), sha256 of names and ``area_mm2`` of the scale table.
It writes them in ``experiments/ava256/freeze_manifest.json`` (in git: the reference) and in ``datasets/AVA256/FROZEN.json``; then it makes
files AND folders of the data read-only (with the folder writable, ``tmp.replace(file)`` would overwrite even a read-only
file). From that moment ``ava_build.sbatch``, ``ava_gt.py``, ``ava_views.py`` and ``ava_scale_table.py``
refuse to write: regenerating requires a decision (removing ``FROZEN.json`` and the read-only flag by hand).

``verify_frozen()``: the function that the evaluation tool MUST call before reading views, GT or scale table
of Ava-256: it recomputes the fingerprints and compares them with those in git; a single mismatch (missing, extra or
different mesh) -> RuntimeError.

``supp`` / ``verify_frozen_supp()`` (internal review of 12 October: the content fingerprints do not cover the unit of the json files of the
GTs nor ``ids.json``): sha256 of the BYTES of every file in ``gt/`` (subfolders included: json with ``mm_per_unit``,
``ids.json``, ``split.json``, ``frame.json`` with u, R, t, centroid size, diagnostics) and of the top-level files of ``eval_view/``,
``calib_view/`` (json of the GTs, labels, manifests; ``npz/`` is already covered by the meshes) and ``scale/``; symlinks by
target. Computed from the frozen files as they are, without regenerating them, in ``experiments/ava256/freeze_manifest_supp.json``:
``freeze_manifest.json`` and ``FROZEN.json`` are not touched. The evaluation tool calls ``verify_frozen()`` AND
``verify_frozen_supp()``; a missing, extra or different file -> RuntimeError.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
import time
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import ava_common as ac  # noqa: E402

MANIFEST = ac.SUMMARY_DIR / "freeze_manifest.json"
SUPP_MANIFEST = ac.SUMMARY_DIR / "freeze_manifest_supp.json"
SUPP_DIRS = {"gt": True, "eval_view": False, "calib_view": False, "scale": False}   # folder: recursive
VIEW_KINDS = ("eval_view", "calib_view")
GT_FILES = ("ava256_eval_fr", "ava256_eval_sr", "ava256_all_fr", "ava256_all_sr")
FROZEN_DIRS = ("raw", "corr", "neutral", "gt", "identities", "topo", "eval_view", "calib_view", "scale")
FROZEN_FILES = ("template.npz",)


def mesh_sha256(path: Path) -> str:
    """Like ``ava_views.mesh_sha256`` (copied so as not to import the view generator into the evaluation tool)."""
    with np.load(path) as z:
        h = hashlib.sha256(np.ascontiguousarray(z["V"], dtype="<f4").tobytes())
        h.update(np.ascontiguousarray(z["F"], dtype="<i4").tobytes())
    return h.hexdigest()


def gt_sha256(path: Path) -> str:
    """Like ``ava_gt.content_sha256``."""
    with np.load(path) as z:
        h = hashlib.sha256(np.ascontiguousarray(z["D_orig"], dtype="<f4").tobytes())
        h.update("\n".join(str(s) for s in z["names"]).encode())
    return h.hexdigest()


def scale_sha256(path: Path) -> str:
    with np.load(path) as z:
        h = hashlib.sha256("\n".join(str(s) for s in z["names"]).encode())
        h.update(np.ascontiguousarray(z["area_mm2"], dtype="<f8").tobytes())
    return h.hexdigest()


def _digest(lines: list[str]) -> str:
    return hashlib.sha256(("\n".join(sorted(lines)) + "\n").encode()).hexdigest()


def fingerprints(root: Path = ac.DATA_ROOT) -> dict:
    """Current fingerprints of the data (same structure as ``freeze_manifest.json``)."""
    out = {"views": {}, "gt": {}, "scale": {}}
    for kind in VIEW_KINDS:
        files = sorted((root / kind / "npz").glob("*.npz"))
        lines = [f"{f.stem} {mesh_sha256(f)}" for f in files]
        by_topo = {}
        for ln in lines:
            by_topo.setdefault(ln.split(" ")[0].split("_GTready_")[1], []).append(ln)
        out["views"][kind] = {"n_meshes": len(lines), "meshes": _digest(lines),
                              **{t: _digest(v) for t, v in sorted(by_topo.items())}}
        for k in ("fr", "sr"):
            p = root / kind / f"gt_{k}.npz"
            if p.exists():
                out["views"][kind][f"gt_{k}"] = gt_sha256(p)
    for name in GT_FILES:
        out["gt"][name] = gt_sha256(root / "gt" / f"{name}.npz")
    for kind in VIEW_KINDS:
        out["scale"][kind] = scale_sha256(root / "scale" / f"{kind}.npz")
    return out


def verify_frozen(root: Path = ac.DATA_ROOT, manifest: Path = MANIFEST) -> dict:
    """Fingerprint check to call BEFORE any evaluation on Ava-256. Returns the fingerprints; if a single one
    differs from those recorded in git (``experiments/ava256/freeze_manifest.json``) it raises RuntimeError."""
    ref = json.loads(Path(manifest).read_text())["fingerprints"]
    cur = fingerprints(root)
    diff = []
    for sec in ("views", "gt", "scale"):
        for key, val in ref[sec].items():
            got = cur[sec].get(key)
            if isinstance(val, dict):
                diff += [f"{sec}/{key}/{k}" for k, v in val.items() if (got or {}).get(k) != v]
            elif got != val:
                diff.append(f"{sec}/{key}")
    if diff:
        raise RuntimeError(f"Ava-256: data different from the frozen ones ({manifest}): {diff}")
    return cur


def file_sha256(path: Path) -> str:
    """sha256 of the bytes of a file; a symlink counts as its target (``symlink:<target>``)."""
    if path.is_symlink():
        return f"symlink:{os.readlink(path)}"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_sha256(root: Path, dirs: dict) -> dict:
    """{path relative to ``root``: ``file_sha256``} of the files of the folders (recursive if ``dirs[d]``), folders excluded."""
    out = {}
    for d, rec in dirs.items():
        base = root / d
        items = base.rglob("*") if rec else base.iterdir()
        for p in items:
            if p.is_symlink() or p.is_file():
                out[str(p.relative_to(root))] = file_sha256(p)
    return dict(sorted(out.items()))


def tree_diff(ref: dict, cur: dict) -> list[str]:
    return ([f"missing {k}" for k in ref if k not in cur] + [f"extra {k}" for k in cur if k not in ref] +
            [f"different {k}" for k in ref if k in cur and cur[k] != ref[k]])


def verify_frozen_supp(root: Path = ac.DATA_ROOT, manifest: Path = SUPP_MANIFEST) -> dict:
    """Supplementary fingerprints (bytes of the GT json files, ids.json, split, frame, view manifests, scale): to be called
    with ``verify_frozen()`` before any evaluation. A mismatch -> RuntimeError."""
    ref = json.loads(Path(manifest).read_text())["files"]
    cur = tree_sha256(root, SUPP_DIRS)
    diff = tree_diff(ref, cur)
    if diff:
        raise RuntimeError(f"Ava-256: data different from the supplementary fingerprints ({manifest}): {diff}")
    return cur


def freeze_supp() -> None:
    if SUPP_MANIFEST.exists():
        raise SystemExit(f"{SUPP_MANIFEST} already exists: supplementary fingerprints recorded")
    if not ac.FROZEN.exists():
        raise SystemExit(f"{ac.FROZEN} missing: the data are not frozen")
    verify_frozen()                                  # the files are those frozen on 11 October
    files = tree_sha256(ac.DATA_ROOT, SUPP_DIRS)
    man = {"recorded_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
           "rule": __doc__.split("``supp`` / ``verify_frozen_supp()``")[1].strip(),
           "dirs": {d: ("recursive" if r else "top-level files only") for d, r in SUPP_DIRS.items()},
           "n_files": len(files), "files": files}
    SUPP_MANIFEST.write_text(json.dumps(man, indent=1) + "\n")
    verify_frozen_supp()
    print(f"[ava-freeze] supplementary fingerprints: {len(files)} files in {SUPP_MANIFEST}", flush=True)


def _readonly(path: Path) -> int:
    """Removes write permission from a file or a folder and all its content (symlinks are skipped: the target lives
    in topo/). Returns the number of entries touched."""
    n = 0
    items = [path] if path.is_file() else sorted(path.rglob("*"), key=lambda p: -len(p.parts)) + [path]
    for p in items:
        if p.is_symlink():
            continue
        mode = p.stat().st_mode
        p.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        n += 1
    return n


def freeze() -> None:
    if ac.FROZEN.exists():
        raise SystemExit(f"{ac.FROZEN} already exists: the data are frozen")
    t0 = time.time()
    fp = fingerprints()
    man = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
           "rule": __doc__.split("``verify_frozen()``")[0].split("``freeze``:")[1].strip(),
           "split": {"n_calibration": len(json.loads((ac.GT_DIR / "split.json").read_text())["calibration"]),
                     "n_evaluation": len(json.loads((ac.GT_DIR / "split.json").read_text())["evaluation"])},
           "fingerprints": fp}
    MANIFEST.write_text(json.dumps(man, indent=1) + "\n")
    ac.FROZEN.write_text(json.dumps(man, indent=1) + "\n")
    n = sum(_readonly(ac.DATA_ROOT / d) for d in FROZEN_DIRS if (ac.DATA_ROOT / d).exists())
    n += sum(_readonly(ac.DATA_ROOT / f) for f in FROZEN_FILES) + _readonly(ac.FROZEN)
    verify_frozen()
    print(f"[ava-freeze] frozen: {n} entries read-only; fingerprints in {MANIFEST} ({time.time() - t0:.0f}s)", flush=True)
    print(json.dumps(fp, indent=1), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("freeze", "verify", "supp"))
    a = p.parse_args()
    if a.stage == "freeze":
        freeze()
    elif a.stage == "supp":
        freeze_supp()
    else:
        print(json.dumps(verify_frozen(), indent=1))
        print(f"[ava-freeze] supplementary: {len(verify_frozen_supp())} files equal")
        print("[ava-freeze] fingerprints equal to the frozen ones")


if __name__ == "__main__":
    main()

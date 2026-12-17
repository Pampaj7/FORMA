#!/usr/bin/env python3
"""Ava-256 views (geometry only, no operator, no embedding).

    v3_work/unified_gt/run.sh experiments/ava256/ava_views.py identities       (after ava_gt.py)
    experiments/run.sh experiments/zs3dmm/make_zs_topologies.py --prefix ava --in-dir datasets/AVA256/identities \\
        --out-dir datasets/AVA256/topo --n-cores 32 --overwrite        (the same code as HIFI3D and FaceVerse)
    experiments/run.sh experiments/zs3dmm/zs_check_crop.py --topo-dir datasets/AVA256/topo --prefix ava --write
    v3_work/unified_gt/run.sh experiments/ava256/ava_views.py view              (evaluation and calibration views)

CONFIRMATORY: do not evaluate before the confirmatory protocol (README). Ava-256 must not be added to any existing
evaluation tool; every view carries a ``CONFIRMATORY_DO_NOT_EVALUATE.txt`` file. With ``datasets/AVA256/FROZEN.json``
present (``ava_freeze.py``) the script refuses to write.

``identities`` (README, choice 7 and section "Changes"): for each valid subject the neutral of ava_neutral.py in mm
(u = 1, ava_gt.py) in the NATIVE frame of the data (head frame of Meta's tracking: no GT rigid alignment in the
inputs), restricted to the patch of ava_patch.py (NoW footprint, palpebral openings and mouth, same index set for
all), **subdivided 1-to-4 at the midpoint once** (``mesh_ops.subdivide_midpoint`` = ``igl.upsample``: the surface does not
change, like FLAME 2023 in D1): the Ava original goes from a mean edge of about 4 mm to about 2 mm, within the range
of the originals of HIFI3D, FaceVerse and FaceScape dev (1.4-2.1 mm), and remesh and down8k perturb it as much as those
(``ava_view_qc.py``). ``identities/avaNNNN.npz`` (``V`` float32, ``F`` int32, the keys of ``zs_identities.py``); per-mesh
checks: ``now_prepare_meshes.patch_quality`` (fraction of area with the normal towards +z, folds over 120 degrees).

``view``: split of ava_gt.py (``datasets/AVA256/gt/split.json``):
  - ``eval_view/npz/id<950000 + NNNN>_GTready_<topology>.npz``: ONLY the 200 evaluation subjects (symlinks to ``topo/``, like
    ``experiments/zs3dmm/make_zs_view.py``, which is not used as is: it wants maxabs and coefficient GTs, which do not exist
    for real data); ``gt_fr.npz`` / ``gt_sr.npz`` = the evaluation GTs of ava_gt.py, ``gt_matrix.npz`` -> ``gt_fr.npz``;
  - ``calib_view/npz/``: the 56 calibration subjects (NICP template, region of fit B, L_d, cs_ref), no GT;
  - ``labels.json``, ``manifest.json`` with the content fingerprint (sha256 of V float32 and F int32 of every mesh,
    ``mesh_sha256``; the row of every mesh in ``content_sha256.txt``). Summary in ``experiments/ava256/views_summary.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
for _p in (THIS_DIR, THIS_DIR.parents[1] / "v3_work" / "unified_gt", THIS_DIR.parent / "recon",
           THIS_DIR.parents[1] / "v2_work" / "genict"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ava_common as ac  # noqa: E402
import mesh_ops as mo  # noqa: E402
import ugt as C  # noqa: E402
from now_prepare_meshes import patch_quality  # noqa: E402

PREFIX = "ava"
IDENT_DIR = ac.DATA_ROOT / "identities"
TOPO_DIR = ac.DATA_ROOT / "topo"
VIEWS = {"eval": ac.DATA_ROOT / "eval_view", "calib": ac.DATA_ROOT / "calib_view"}
SUMMARY = ac.SUMMARY_DIR / "views_summary.json"
TOPOLOGIES = ("original", "remesh", "crop", "noisy", "down8k", "up60k")
SUBDIV = 1
MARKER = {"eval": "CONFIRMATORY: do not evaluate before the confirmatory protocol (experiments/ava256/README.md,\n"
                  "design notes (not included)). Ava-256 must not be added to any evaluation tool.\n"
                  "The tool that will evaluate it must call ava_freeze.verify_frozen() before reading it.\n",
          "calib": "Ava-256 CALIBRATION: ONLY NICP template, region of fit B, L_d and cs_ref. These subjects are never\n"
                   "evaluated, with any method (design notes (not included)).\n"}


def refuse_if_frozen() -> None:
    if ac.FROZEN.exists():
        raise SystemExit(f"{ac.FROZEN}: views frozen, not rewriting them (requires a decision)")


def mesh_sha256(path: Path) -> str:
    """sha256 of the content of a mesh (``V`` float32 and ``F`` int32): stable across reruns, the npz file is not."""
    with np.load(path) as z:
        h = hashlib.sha256(np.ascontiguousarray(z["V"], dtype="<f4").tobytes())
        h.update(np.ascontiguousarray(z["F"], dtype="<i4").tobytes())
    return h.hexdigest()


def digest(lines: list[str]) -> str:
    return hashlib.sha256(("\n".join(sorted(lines)) + "\n").encode()).hexdigest()


def q(x) -> dict:
    x = np.asarray(x, dtype=float)
    return {"min": float(x.min()), "median": float(np.median(x)), "max": float(x.max())}


def stage_identities() -> None:
    refuse_if_frozen()
    u = json.loads((ac.GT_DIR / "frame.json").read_text())["u"]
    with np.load(ac.PATCH_NPZ) as z:
        patch_F = z["patch_F"].astype(np.int64)
    used = np.unique(patch_F)
    remap = -np.ones(ac.N_VERTS, dtype=np.int64)
    remap[used] = np.arange(len(used))
    Fp = remap[patch_F]
    IDENT_DIR.mkdir(parents=True, exist_ok=True)
    for stale in IDENT_DIR.glob(f"{PREFIX}[0-9]*.npz"):
        stale.unlink()
    rows = []
    ids = json.loads((ac.GT_DIR / "ids.json").read_text())["all"]
    for r in ids:
        with np.load(ac.NEUTRAL_DIR / f"{r['ava_id']}.npz") as z:
            V = u * z["V_neutral"].astype(np.float64)[used]
        if not np.isfinite(V).all():
            raise SystemExit(f"{r['ava_id']}: non-finite vertices")
        Vs, Fs = mo.subdivide_midpoint(V, Fp, SUBDIV)
        out_frac, folds = patch_quality(Vs, Fs)
        np.savez_compressed(IDENT_DIR / f"{r['ava_id']}.npz", V=Vs.astype(np.float32), F=Fs.astype(np.int32))
        rows.append({**r, "outward_area": out_frac, "n_folds": folds})
    man = {"source": "datasets/AVA256/neutral (ava_neutral.py), patch_F of datasets/AVA256/corr/patch.npz (ava_patch.py)",
           "units": "mm", "u": u, "frame": "native to the data: head frame of Meta's tracking (+y up, +z forward)",
           "subdivision": f"1-to-4 at the midpoint, {SUBDIV} time(s) (mesh_ops.subdivide_midpoint = igl.upsample)",
           "n_identities": len(rows), "patch_vertices": int(len(used)), "patch_faces": int(len(Fp)),
           "n_vertices": int(len(Vs)), "n_faces": int(len(Fs)), "prefix": PREFIX, "identities": rows}
    C.save_json(IDENT_DIR / "manifest.json", man)
    print(f"[ava-views] {len(rows)} identities: patch {len(used)} v / {len(Fp)} t, subdivided {len(Vs)} v / {len(Fs)} t; "
          f"folds {q([r['n_folds'] for r in rows])}, area towards +z {q([r['outward_area'] for r in rows])}", flush=True)


def build_view(kind: str, members: list[dict], name_re, want_gt: bool) -> dict:
    root = VIEWS[kind]
    data = root / "npz"
    data.mkdir(parents=True, exist_ok=True)
    for stale in data.glob("*.npz"):
        stale.unlink()
    want = {r["ava_id"]: r["view_id"] for r in members}
    lines, sizes, by_topo = [], {t: [] for t in TOPOLOGIES}, {t: [] for t in TOPOLOGIES}
    for p in sorted(TOPO_DIR.glob(f"{PREFIX}*_GTready_*.npz")):
        m = name_re.match(p.name)
        if not m or f"{PREFIX}{m['num']}" not in want:
            continue
        name = f"{want[PREFIX + m['num']]}_GTready_{m['variant']}"
        (data / f"{name}.npz").symlink_to(p.resolve())
        h = f"{name} {mesh_sha256(p)}"
        lines.append(h)
        by_topo[m["variant"]].append(h)
        with np.load(p) as z:
            sizes[m["variant"]].append((len(z["V"]), len(z["F"])))
    if len(lines) != 6 * len(members):
        raise SystemExit(f"{kind}: {len(lines)} symlinks out of {6 * len(members)} expected")
    for stale in root.glob("gt_*"):
        stale.unlink()
    gt = {}
    if want_gt:
        names = [r["view_id"] for r in members]
        for k in ("fr", "sr"):
            src = ac.GT_DIR / f"ava256_eval_{k}.npz"
            with np.load(src) as z:
                if [str(s) for s in z["names"]] != names:
                    raise SystemExit(f"{src}: names different from the evaluation list")
            shutil.copyfile(src, root / f"gt_{k}.npz")
            shutil.copyfile(src.with_suffix(".json"), root / f"gt_{k}.json")
        (root / "gt_matrix.npz").symlink_to("gt_fr.npz")
        gt = json.loads((ac.SUMMARY_DIR / "gt_summary.json").read_text())["gt"]["content_sha256"]
        gt = {"gt_fr": gt["eval_fr"], "gt_sr": gt["eval_sr"]}
    (root / ("CONFIRMATORY_DO_NOT_EVALUATE.txt" if kind == "eval" else "CALIBRATION_DO_NOT_EVALUATE.txt")).write_text(MARKER[kind])
    (root / "content_sha256.txt").write_text("\n".join(sorted(lines)) + "\n")
    (root / "labels.json").write_text(json.dumps(
        {"note": "identity label = view_id (id950000 + row of 256_ids.csv)",
         "labels": {f"{r['view_id']}_GTready_{t}": r["view_id"] for r in members for t in TOPOLOGIES},
         "subjects": {r["view_id"]: {"ava_id": r["ava_id"], "capture": r["capture"]} for r in members}}, indent=1) + "\n")
    dig = {"meshes": digest(lines), **{t: digest(v) for t, v in by_topo.items()}, **gt}
    man = {"kind": kind, "source_topo": str(TOPO_DIR.relative_to(ac.REPO_ROOT)), "id_offset": ac.ID_OFFSET,
           "n_subjects": len(members), "n_meshes": len(lines), "topologies": list(TOPOLOGIES), "units": "mm",
           "frame": "native to the data (identities/manifest.json)", "content_digest": dig,
           "content_digest_rule": "sha256 of the sorted '<mesh> <sha256(V float32, F int32)>' lines "
                                  "(content_sha256.txt); gt_*: ava_gt.content_sha256",
           "note": MARKER[kind].replace("\n", " ").strip()}
    if want_gt:
        man["gt"] = "gt_fr.npz / gt_sr.npz = datasets/AVA256/gt/ava256_eval_{fr,sr}.npz; gt_matrix.npz -> gt_fr.npz"
    (root / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    return {"n_subjects": len(members), "n_meshes": len(lines), "content_digest": dig,
            "topologies": {t: {"vertices": q([s[0] for s in v]), "faces": q([s[1] for s in v])} for t, v in sizes.items()}}


def stage_view() -> None:
    refuse_if_frozen()
    rows = {r["ava_id"]: r for r in json.loads((ac.GT_DIR / "ids.json").read_text())["all"]}
    split = json.loads((ac.GT_DIR / "split.json").read_text())
    name_re = re.compile(rf"^{PREFIX}(?P<num>\d+)_GTready_(?P<variant>.+)\.npz$")
    views = {"eval": build_view("eval", [rows[a] for a in split["evaluation"]], name_re, True),
             "calib": build_view("calib", [rows[a] for a in split["calibration"]], name_re, False)}
    ident = json.loads((IDENT_DIR / "manifest.json").read_text())
    crop = json.loads((TOPO_DIR / "crop_check.json").read_text())
    summ = {"split": {"evaluation": len(split["evaluation"]), "calibration": len(split["calibration"])},
            "views": views, "units": "mm", "frame": ident["frame"], "subdivision": ident["subdivision"],
            "patch": {"vertices_before_subdivision": ident["patch_vertices"], "faces_before_subdivision": ident["patch_faces"],
                      "n_vertices": ident["n_vertices"], "n_faces": ident["n_faces"],
                      "outward_area": q([r["outward_area"] for r in ident["identities"]]),
                      "n_folds": q([r["n_folds"] for r in ident["identities"]])},
            "crop_check": crop,
            "reference_famos_test_view": "experiments/runs/evidence/famos/test_view.json: median folds 22 (scans) and 41 "
                                         "(registrations) out of 5215 triangles; median area towards +z 0.978 and 0.922"}
    C.save_json(SUMMARY, summ)
    print(json.dumps({k: (v if k != "views" else {kk: vv["content_digest"] for kk, vv in v.items()})
                      for k, v in summ.items()}, indent=1)[:3000], flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("identities", "view"))
    a = p.parse_args()
    if a.stage == "identities":
        stage_identities()
    else:
        stage_view()


if __name__ == "__main__":
    main()

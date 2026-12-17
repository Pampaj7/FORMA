#!/usr/bin/env python3
"""Per-mesh scale table of the Ava-256 views, for the global-scale input of the model (``--input-norm global``,
``v3_work/trainer/global_v3.py``), with the SAME definition as ``v3_work/trainer/tools/build_scale_table.py``:

    area_mm2 = u_d^2 * area(raw V)          (factor at serving time sqrt(area_mm2 / area(V_loader)), then R_d)

    experiments/run.sh experiments/ava256/ava_scale_table.py          (after ava_views.py view; before ava_freeze.py)

``build_scale_table.py`` reads u_d and R_d only from the E12 frames (``experiments/runs/evidence/e12/frames.json`` and
``global_v3.EXTRA_FRAMES``) and is NOT modified: here its functions (``_work``: total area and maxabs of the raw geometry,
same reading of the views) are imported, and the Ava-256 frame comes from ``datasets/AVA256/gt/frame.json`` (u = 1 mm, R and
t computed like ``frames.json`` of E12, ava_gt.py). Same outputs and same json: ``names`` (names of the files of the view),
``domain``, ``area_mm2``, ``area_raw``, ``maxabs_raw``, ``check`` (NaN: geometry-only views, nothing to verify).

CONFIRMATORY: it is a property of the meshes (area), not an evaluation; the table is frozen with the views.
Outputs: ``datasets/AVA256/scale/{eval_view,calib_view}.npz`` + ``.json``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
for _p in (THIS_DIR, REPO_ROOT / "v3_work" / "trainer" / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ava_common as ac  # noqa: E402
import build_scale_table as bst  # noqa: E402  (read-only: _work, total_area)

OUT_DIR = ac.DATA_ROOT / "scale"
DOMAIN = "ava256"


def table(view_dir: Path, frame: dict, out: Path) -> dict:
    t0 = time.time()
    names = sorted(p.name for p in view_dir.glob("*.npz"))
    rows = bst._work(([(n, "view", str(view_dir / n)) for n in names], None))
    rows.sort(key=lambda r: r[0])
    if [r[0] for r in rows] != names:
        raise SystemExit(f"{view_dir}: meshes missing in the rows")
    area_raw = np.asarray([r[1] for r in rows])
    area_mm2 = float(frame["u"]) ** 2 * area_raw
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, names=np.asarray(names), domain=np.asarray([DOMAIN] * len(names)), area_mm2=area_mm2,
             area_raw=area_raw, maxabs_raw=np.asarray([r[2] for r in rows]), check=np.asarray([r[3] for r in rows]))
    by = defaultdict(list)
    for n, v in zip(names, np.sqrt(area_mm2)):
        by[n[:-4].split("_GTready_", 1)[1]].append(v)
    info = {"view_dir": str(view_dir.relative_to(ac.REPO_ROOT)), "domain": DOMAIN, "n_meshes": len(names),
            "frames": "datasets/AVA256/gt/frame.json (ava_gt.py)",
            "domains": {DOMAIN: {"u": frame["u"], "R": frame["R"], "unit_source": frame["unit_source"]}},
            "definition": "area_mm2 = u_d^2 * total area of the raw geometry (native units); factor at serving time "
                          "sqrt(area_mm2 / area(V_loader)), then rotation R_d (global_v3.py); definition of "
                          "v3_work/trainer/tools/build_scale_table.py, functions imported",
            "check_maxabs_vs_view": {"n_checked": 0, "max_abs": None},
            "sqrt_area_mm_median": {f"{DOMAIN}|{lab}": float(np.median(v)) for lab, v in sorted(by.items())},
            "seconds": time.time() - t0, "host": os.uname().nodename}
    out.with_suffix(".json").write_text(json.dumps(info, indent=1))
    return info


def main() -> None:
    if ac.FROZEN.exists():
        raise SystemExit(f"{ac.FROZEN}: views frozen, not rewriting the scale table")
    frame = json.loads((ac.GT_DIR / "frame.json").read_text())
    for kind in ("eval_view", "calib_view"):
        info = table(ac.DATA_ROOT / kind / "npz", frame, OUT_DIR / f"{kind}.npz")
        print(f"[ava-scale] {kind}: {info['n_meshes']} meshes, median sqrt(area) {info['sqrt_area_mm_median']}", flush=True)


if __name__ == "__main__":
    main()

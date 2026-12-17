#!/usr/bin/env python3
"""Real detector for ``pr_noise.py`` (condition ``det``): 68 iBUG landmarks of insightface ``1k3d68`` (package
buffalo_l, ``~/.insightface/models``) on the frontal renders of ``pr_noise.py render``. Runs in the MICA venv (insightface
0.7.3, onnxruntime on CPU), which has no open3d: here only images -> 2D points; the back-projection is in ``pr_noise.py
prep --cond det``.

    experiments/recon/run_recon.sh mica experiments/competitors/protocols/pr_noise_detect.py --view hifi3d

For every render: detector ``det_10g`` (SCRFD) at 640 x 640, face with the largest box; ``1k3d68`` on its box
(like ``FaceAnalysis.get``). If the detector finds no faces: ``1k3d68`` on the box of the pixels hit by the render
(``cams.npz``, ``box``; counted in ``fallback``). Output ``experiments/runs/protocols/noise/det/<view>/lmk2d.npz``: ``P``
(n, 68, 3; x, y in pixels, pixel centre = integer coordinate; z of the model, not used), ``det_score`` (0 in the
fallback), ``fallback``, ``n_faces``. ``--dir <folder>`` in place of ``--view``: renders and output in that folder
(domain from spec, ``experiments/ava256/conf_protocols.py``); the computation does not change.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "runs" / "protocols" / "noise" / "det"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--view", default="")
    p.add_argument("--dir", type=Path, default=None, help="folder with cams.npz and the pngs (in place of --view)")
    a = p.parse_args()
    if not a.view and a.dir is None:
        p.error("--view or --dir is needed")
    import cv2
    from insightface.app import FaceAnalysis
    from insightface.app.common import Face
    t0 = time.time()
    d = a.dir if a.dir is not None else ROOT / a.view
    tag = a.view or d.name
    with np.load(d / "cams.npz") as z:
        box, n, img_size = z["box"], len(z["box"]), int(z["img"])
    app = FaceAnalysis(name="buffalo_l", root=str(Path.home() / ".insightface"),
                       allowed_modules=["detection", "landmark_3d_68"], providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(img_size, img_size))
    lm = app.models["landmark_3d_68"]
    P = np.zeros((n, 68, 3))
    score, fb, nf = np.zeros(n), np.zeros(n, bool), np.zeros(n, np.int64)
    for k in range(n):
        img = cv2.imread(str(d / f"{k:04d}.png"))                       # BGR, like insightface
        faces = app.get(img)
        nf[k] = len(faces)
        if faces:
            f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
            score[k] = float(f.det_score)
        else:
            f = Face(bbox=box[k].astype(np.float32))
            lm.get(img, f)
            fb[k] = True
        P[k] = np.asarray(f.landmark_3d_68, np.float64)
        if (k + 1) % 100 == 0:
            print(f"[pr-noise-det] {tag}: {k + 1}/{n}, fallbacks {int(fb.sum())}, {time.time() - t0:.0f}s", flush=True)
    tmp = d / ".lmk2d.tmp.npz"
    np.savez(tmp, P=P, det_score=score, fallback=fb, n_faces=nf)
    tmp.replace(d / "lmk2d.npz")
    print(f"[pr-noise-det] {tag}: {n} renders, detector without face {int(fb.sum())}, {time.time() - t0:.0f}s",
          flush=True)


if __name__ == "__main__":
    main()

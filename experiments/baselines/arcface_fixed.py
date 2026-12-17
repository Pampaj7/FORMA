"""ArcFace on the renders with a FIXED geometric crop, without detector.

The problem it solves
---------------------
``v2_work/phase0/perceptual_embed.ArcFaceExtractor`` tries the insightface detector and,
when it does not fire, falls back on a square center-crop of the whole image resized to
112x112 (``perceptual_embed.py:45-46``).  On the synthetic renders the detector fires on some
topologies and not on others -- measured on ``experiments/runs/baselines_fb100/renders``, see the
counter printed by ``perceptual_matrix.py`` -- and the fallback is not harmless: a crop
aligned on the 5 landmarks and a center-crop of the whole image are two different
framings, hence two different embedding spaces.  Putting both in the same distance
matrix means measuring, on part of the pairs, the difference between two
framings instead of between two identities.

The solution
------------
The camera is fixed (``render_cache.py``) and every mesh is maxabs-normalized before the
render, so **the face always falls in the same box of the image**, up to the
shape of the individual face.  Therefore ONE alignment transformation per view is enough,
equal for all subjects and all topologies:

1. ``calibrate`` runs the detector on all renders once and collects the 5
   landmarks (kps) where it fires.  From there it takes the **median per yaw** of the 5 points;
2. from those 5 median points ``insightface.utils.face_align.estimate_norm`` derives the
   2x3 similarity towards the template ``arcface_dst``: it is the same transformation that
   insightface would apply to a detected face, but frozen;
3. ``ArcFaceFixedCrop`` applies it with ``cv2.warpAffine`` to ALL the renders of the same
   view and passes the 112x112 directly to the recognition model.  The detector is no
   longer queried: **there is no fallback branch**, and therefore there is no
   fallback counter.  The first version kept one, initialized to 0 and never
   incremented, which ``perceptual_matrix`` printed as if it were a measurement: it was a
   constant disguised as a count, and it was removed.  What there is to count -- the
   detector failures -- is counted once in calibration and written to
   ``renders/arcface_align.json``.

What this does NOT solve
------------------------
The frozen transformation is one per view and comes from the MEDIAN of the landmarks on only the
renders on which the detector fired: 838 out of 1500 on the held-out set (299 / 283 / 256 for yaw
-30 / 0 / +30), 749 out of 1500 on facebench_first100.  Those 838 are not a uniform sample
of the topologies -- 296 come from ``down8k``, 242 from ``original``, 223 from ``up60k``, 77 from
``remesh`` and **zero from** ``noisy`` -- so the box is calibrated on four topologies and
applied to five.  It is still a preferable choice to the fallback (a single embedding
space instead of two), but it is not neutral and must be stated: a slightly different box
would shift the whole ArcFace column in the same direction, not a single topology.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CALIBRATION_NAME = "arcface_align.json"


def cpu_session_options():
    """One thread per onnxruntime session: the parallelism is over processes.

    OMP_NUM_THREADS is not enough: onnxruntime sizes its intra-op pool on the cores of the NODE,
    tries to pin them outside the Slurm cgroup (``pthread_setaffinity_np failed``) and with 32
    processes x 64 threads the memory does not fit in the 48G of the job (OOM, jobs <job> and <job>).
    """
    import onnxruntime

    so = onnxruntime.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    return so


def calibration_path(out_root: Path) -> Path:
    return out_root / "renders" / CALIBRATION_NAME


class ArcFaceDetectorProbe:
    """insightface detector + recognition, used only for the calibration."""

    def __init__(self, det_size: int = 512):
        from insightface.app import FaceAnalysis

        self.app = FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"],
            allowed_modules=["detection"],
            sess_options=cpu_session_options(),
        )
        self.app.prepare(ctx_id=-1, det_size=(det_size, det_size))

    def kps(self, img: np.ndarray):
        """(5, 2) landmarks of the largest face, or None if the detector does not fire."""
        faces = self.app.get(img[:, :, ::-1])  # insightface wants BGR
        if not faces:
            return None
        best = max(faces, key=lambda f: float(np.prod(f.bbox[2:4] - f.bbox[0:2])))
        return np.asarray(best.kps, dtype=np.float64)


class ArcFaceFixedCrop:
    """ArcFace embedding from an alignment transformation frozen per view."""

    needs_yaw = True

    def __init__(self, transforms: dict[float, np.ndarray], image_size: int = 112,
                 model_root: str = "~/.insightface"):
        import os

        from insightface.model_zoo import model_zoo

        # The recognition model is loaded directly, not via FaceAnalysis: that one
        # requires a detector among the modules anyway (`assert "detection" in self.models`),
        # and here the detector is of no use any more.
        path = os.path.join(os.path.expanduser(model_root), "models", "buffalo_l",
                            "w600k_r50.onnx")
        if not os.path.exists(path):
            raise SystemExit(f"ArcFace weights missing: {path}\n"
                             f"  Fetch them with: experiments/submit.sh baselines/setup_env.sbatch")
        self.rec_model = model_zoo.get_model(path, providers=["CPUExecutionProvider"],
                                             sess_options=cpu_session_options())
        self.rec_model.prepare(ctx_id=-1)
        self.transforms = {float(y): np.asarray(M, dtype=np.float64)
                           for y, M in transforms.items()}
        self.image_size = int(image_size)
        # No `n_fallback` attribute: here there is no fallback branch. Writing one at
        # 0 would make perceptual_matrix print a count that never
        # counted anything. `n_calls` on the other hand is really incremented.
        self.n_calls = 0

    def __call__(self, img: np.ndarray, yaw: float = 0.0) -> np.ndarray:
        import cv2

        M = self.transforms.get(float(yaw))
        if M is None:
            raise KeyError(f"no calibrated transformation for yaw={yaw} "
                           f"(available {sorted(self.transforms)})")
        bgr = np.ascontiguousarray(img[:, :, ::-1])
        crop = cv2.warpAffine(bgr, M, (self.image_size, self.image_size), borderValue=0.0)
        self.n_calls += 1
        emb = self.rec_model.get_feat(crop).flatten().astype(np.float32)
        return emb / max(float(np.linalg.norm(emb)), 1e-9)


def transform_from_kps(kps: np.ndarray, image_size: int = 112) -> np.ndarray:
    """The insightface 2x3 towards the template ``arcface_dst``, from the 5 median landmarks."""
    from insightface.utils import face_align

    return np.asarray(
        face_align.estimate_norm(np.asarray(kps, dtype=np.float32), image_size=image_size),
        dtype=np.float64)


def build_calibration(kps_by_yaw: dict[float, list], detector_stats: dict,
                      image_size: int = 112) -> dict:
    """Median of the kps per yaw, its transformation, and the detector statistics."""
    views = {}
    for yaw, samples in sorted(kps_by_yaw.items()):
        if not samples:
            raise SystemExit(
                f"the detector did not fire on any render with yaw={yaw}: without at least "
                f"one detected face there is no way to calibrate the fixed crop")
        median = np.median(np.stack(samples), axis=0)
        views[f"{float(yaw):+07.2f}"] = {
            "yaw": float(yaw),
            "n_detected": len(samples),
            "kps_median": median.tolist(),
            "kps_iqr_px": (np.percentile(np.stack(samples), 75, axis=0)
                           - np.percentile(np.stack(samples), 25, axis=0)).tolist(),
            "transform": transform_from_kps(median, image_size).tolist(),
        }
    return {"image_size": int(image_size), "views": views, "detector": detector_stats}


def load_transforms(path: Path) -> dict[float, np.ndarray]:
    data = json.loads(Path(path).read_text())
    return {float(v["yaw"]): np.asarray(v["transform"], dtype=np.float64)
            for v in data["views"].values()}

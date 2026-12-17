"""Targets of the reference GT after E12 (design notes (not included)), per identity, on the fly in the producers.

The same code as ``v3_work/canonical_gt/train_fr_sr.py::_factor_chunk`` (imported from ``cgt``, not copied):
  - f_i = u_d R_d p_i + t_d, the GT-F frame (``cgt.Canon.to_F``), p_i = points of the unified region of the
    NEUTRAL shape of the identity (``sources.*.neutral_points``), native units;
  - a_i = robust rigid transform towards mu (``Canon.rigid_robust``, IRLS Tukey);
  - S_i = weighted centroid size of a_i (mm), c_i = weighted centroid, z_i = (a_i - c_i) / S_i.
Vectors as in ``fr_train.npz`` / ``sr_train.npz``: ``fr`` = sqrt(w) a_i and ``sr`` = sqrt(w) z_i flattened, float32,
hence d_FR = ||fr_i - fr_j|| / sqrt(A) (mm) and d_P = ||sr_i - sr_j|| / sqrt(A): the same form as the unified
GT (``consumer.StreamGT``), only the vector changes.

Frame per stream domain (``u_d`` is the only part that matters: the robust rigid transform removes R_d and t_d):
  ict, gnm         ``experiments/runs/evidence/e12/frames.json`` (declared u: cm, m);
  flame2020, flame2023  the ``flame`` entry (m -> mm; FLAME 2023 Open has the same topology and the same units);
  bfm2019          absent from E12: u = ``frame.mm_per_unit`` of the library (mm, declared, the E12 rule),
                   R_d and t_d = rigid transform of the mapped mean towards the FLAME mean (as ``gt.py::frames``);
  famos            real captures already in mm: no transform (``Canon.to_F``), then the robust rigid transform;
  hifi3d, faceverse, facescape  their E12 entries (only the model to be released, sources.RELEASE_ONLY): u declared
                   for FaceScape (mm), estimated from the interpupillary distance (63 mm) for HIFI3D and FaceVerse;
  bfm              BFM REMESH of E12 (only for the checks against the files: it is not a stream domain).

Area factor (``mm_factor``): the stream views are in the canonical frame of the library, the similarity
of the json (scale s_d = u_d k_d, the domain mean brought to the size of the FLAME mean); the true size is
u_d / s_d times that of the view. The areas of the view must be multiplied by mm_factor^2 (``area_mm2``).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
for _p in (REPO_ROOT / "v3_work" / "unified_gt", REPO_ROOT / "v3_work" / "canonical_gt"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

E12_KEY = {"ict": "ict", "gnm": "gnm", "flame2020": "flame", "flame2023": "flame", "bfm": "bfm"}   # bfm2019, famos: below


class CanonTargets:
    """FR, SR and S_i of an identity from its native points of the unified region."""

    def __init__(self, sources: dict | None = None) -> None:
        import cgt
        self.cn = cgt.Canon()
        if not self.cn.frames:
            raise SystemExit(f"{cgt.FRAMES_JSON} missing: the GT-F frames are from E12 (canonical_gt/gt.py)")
        for d, k in E12_KEY.items():
            if k in self.cn.frames:            # the open space (ugt.py) has only flame, ict, gnm
                self.cn.frames[d] = self.cn.frames[k]
        self.sq = np.sqrt(self.cn.sp.w)[:, None]
        self.A = float(self.cn.sp.A)
        self.n = int(len(self.cn.mu))
        if sources and "bfm2019" in sources:
            self.cn.frames["bfm2019"] = self.bfm2019_frame(sources["bfm2019"])

    def bfm2019_frame(self, src) -> dict:
        """u = declared unit (mm); R, t = rigid transform of the mapped mean towards the FLAME mean (gt.py::frames)."""
        import domains
        from cgt import C
        u = float(src.model.frame.mm_per_unit)
        P_flame = domains.flame()["V"][self.cn.sp.z["flame_vidx"]] * 1000.0
        w_flame = C.vertex_areas(P_flame, self.cn.sp.z["F"])
        _, R, t = C.umeyama(u * src.mean_u, P_flame, w_flame, scale=False)
        return {"u": u, "R": R.tolist(), "t": t.tolist(), "unit_source": "declared (v3_work/mm, frame.mm_per_unit)"}

    def mm_factor(self, domain: str, src) -> float:
        """True mm per mm of the stream view (u_d / s_d); 1 for FaMoS (already metric, rigid without scale)."""
        if domain == "famos":
            return 1.0
        return float(self.cn.frames[domain]["u"]) / float(src.canon["scale"])

    def __call__(self, domain: str, P: np.ndarray) -> dict:
        """``fr``, ``sr`` (3n,) float32; ``S`` (mm), ``c`` (3,), ``converged``, ``iterations``. ``P``: (n, 3)
        or (b, n, 3) native points; with (b, n, 3) each entry has the dimension b in front."""
        cn = self.cn
        P = np.asarray(P, dtype=np.float64)
        one = P.ndim == 2
        X = cn.to_F(domain, P[None] if one else P)
        rb = cn.rigid_robust(X)
        a = rb["a"]
        S = cn.centroid_size(a)
        c = cn.centroid(a)
        z = (a - c[:, None]) / S[:, None, None]
        out = {"fr": (self.sq[None] * a).reshape(len(a), -1).astype(np.float32),
               "sr": (self.sq[None] * z).reshape(len(a), -1).astype(np.float32),
               "S": S, "c": c, "converged": rb["converged"], "iterations": rb["iterations"]}
        return {k: v[0] for k, v in out.items()} if one else out

    def describe(self) -> dict:
        return {d: {"u": float(f["u"]), "unit_source": f.get("unit_source", "")} for d, f in self.cn.frames.items()
                if d in ("ict", "gnm", "flame2020", "flame2023", "bfm2019", "bfm", "hifi3d", "faceverse", "facescape")}


# --- GT scale in the trainer ------------------------------------------------------------------------------

CGT_TRAIN = REPO_ROOT / "datasets" / "CANONICAL_GT" / "train"
UNIT_KEY = {"fr": ("gt_fr_bfm_ict_gnm_calib.json", "mm_per_unit_by_domain"),
            "sr": ("gt_sr_bfm_ict_gnm_calib.json", "dP_per_unit_by_domain")}


def gt_unit(kind: str) -> float:
    """Physical units (mm for fr, d_P for sr) per unit of the stream GT: the geometric mean of the per-domain
    units of the CALIBRATED version of E12 (BFM, ICT, GNM). For sr it is d_P_per_unit / kappa, the scale of the
    factorized arms (raw GT-SR x kappa, kappa = geometric mean of the factors); for fr the same rule (the
    ctrlfr arms use one factor per domain, which with batches mixed across domains is not defined).
    Open space (``FORMA_UGT_SPACE=open*``, ugt.py): the fixed constant of the space, ``gt_unit.json`` in its
    directory (experiments/massive/open_space_measure.py): that of E8 (calibrated also on BFM) x a ratio measured on the open
    data, hence anchored to E8."""
    import json
    import ugt
    if ugt.OPEN:
        u = json.loads((ugt.DATA_ROOT / "gt_unit.json").read_text())
        if kind not in u:
            raise SystemExit(f"{ugt.DATA_ROOT / 'gt_unit.json'}: no unit for {kind!r}")
        return float(u[kind])
    name, key = UNIT_KEY[kind]
    u = json.loads((CGT_TRAIN / name).read_text())[key]
    return float(np.exp(np.mean([np.log(float(u[d])) for d in ("bfm", "ict", "gnm")])))

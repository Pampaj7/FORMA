"""Global-scale input (``--input-norm global``): vertices in mm in the canonical frame, divided by ONE constant.

Why: maxabs and sqrt(area) normalize each mesh by its own size, so the model does not see the size
of the face, which in metric data is an identity trait. Here the size stays in the input:

    X = ((V - c) * f) @ R_d^T / L0
  * V: vertices served by the frozen loader (vertex centre and maxabs per mesh, as always);
  * f = sqrt(area_mm2 / area(V)): brings V back to mm (area_mm2 = s_d^2 * area of the raw geometry, from the table
    of tools/build_scale_table.py; the area does not depend on centre and rotation, so f does not depend on how the loader
    centred and scaled);
  * c: barycentre weighted with the weights of ``--area-weights`` (``smooth`` with --area robust: areas of the low-pass
    geometry, as arearobust; ``mass``: the mass of the operators);
  * R_d: rotation of the domain towards the canonical frame (FLAME: +y up, +z out of the face); the unit
    conversion u_d is already in area_mm2. Both from the GT-F frame of E12 (experiments/runs/evidence/e12/frames.json): u_d = physical
    unit (or 63 mm / IPD of the mean for HIFI3D and FaceVerse), R_d = the rotation of canonical_transforms.json; NOT
    the scale s_d of the json, which would bring the mean of each domain to the size of the FLAME mean;
  * L0 = ``--global-unit-mm`` (100): the same for all the meshes, so a larger face has larger
    coordinates. The training perturbations come afterwards, with the same sigmas: they are in units of L0 (0.05-2 mm).

Operators (``--global-ops``): the frozen loader divides the eigenvalues by lambda_max and the gradients by
sqrt(lambda_max), and the operators of the store are computed at area 1: spectral diffusion, gradients and pooling
weights are already dimensionless, the only quantity with the scale is xyz.
  * ``areanorm`` (default): operators as served;
  * ``mm``: mass and eigenvectors brought to the units of X (mass * k, eigenvectors / sqrt(k), k = area_mm2 / L0^2 /
    sum of the mass: the M-orthonormality is kept). In exact arithmetic the embedding is the same (tests/
    test_factorized.py measures it): the flag documents the invariance, it does not change the model.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import torch

import area_v3
from common import REPO_ROOT

FRAMES = REPO_ROOT / "experiments/runs/evidence/e12/frames.json"   # u_d, R_d, t_d of GT-F (E12)
GLOBAL_OPS = ("areanorm", "mm")
# evaluation patches already in the frame of the NoW T7 template (experiments/recon/now_prepare_meshes.py: mm, +y up, +z nose,
# the canonical frame): no rotation; the scale is in the tables (FaMoS metric, NoW that of the template)
EXTRA_FRAMES = {"famos": {"u": 1.0, "R": np.eye(3).tolist(), "unit_source": "metric T7 patches (scale cancelled)"},
                "now": {"u": 1.0, "R": np.eye(3).tolist(), "unit_source": "T7 patches at the template size"}}


def rotations() -> Dict[str, np.ndarray]:
    """domain -> R_d (3x3, float64)."""
    doms = {**json.loads(FRAMES.read_text())["domains"], **EXTRA_FRAMES}
    return {d: np.asarray(v["R"], dtype=np.float64) for d, v in doms.items()}


class ScaleTable:
    """Mesh file name -> (area in mm^2 in the canonical frame, domain); one or more npz tables."""

    def __init__(self, paths: Iterable[str | Path]) -> None:
        self.area: Dict[str, float] = {}
        self.domain: Dict[str, str] = {}
        self.paths = [str(p) for p in paths]
        for p in self.paths:
            with np.load(p) as z:
                for n, a, d in zip(z["names"], z["area_mm2"], z["domain"]):
                    n = str(n)
                    if n in self.area and (self.area[n] != float(a) or self.domain[n] != str(d)):
                        raise ValueError(f"{n}: different values in two scale tables")
                    self.area[n], self.domain[n] = float(a), str(d)
        if not self.area:
            raise ValueError(f"empty scale tables: {self.paths}")

    def __contains__(self, name: str) -> bool:
        return name in self.area

    def lookup(self, name: str, group: str = "") -> tuple[float, str]:
        """First ``<group>/<name>`` (names repeated across folders, e.g. the NoW methods), then ``name``."""
        if group and f"{group}/{name}" in self.area:
            name = f"{group}/{name}"
        if name not in self.area:
            raise KeyError(f"{name}: missing from the scale tables {self.paths} (tools/build_scale_table.py)")
        return self.area[name], self.domain[name]


def center_weights(mode: str, V: torch.Tensor, F: torch.Tensor, mass: torch.Tensor, evecs: torch.Tensor) -> torch.Tensor:
    """Centre weights: ``mass`` = the mass of the operators (as reframe_sqrt_area), otherwise area_v3."""
    if mode == "mass":
        return mass.reshape(-1).to(V.dtype).clamp_min(0)
    return area_v3.area_weights(mode, V, F, mass, evecs)


def frame_params(V: torch.Tensor, F: torch.Tensor, mass: torch.Tensor, evecs: torch.Tensor, area_mm2: float,
                 weights: str) -> tuple[torch.Tensor, float]:
    """(centre [1, 3] float64, mm factor per unit of V) from the served clean mesh."""
    Vd = V.detach().double()
    w = center_weights(weights, Vd, F, mass.double(), evecs.double())
    tot = w.sum()
    if not torch.isfinite(tot) or float(tot) <= 0:
        raise ValueError("degenerate weights: the area centre is impossible")
    c = (w.unsqueeze(1) * Vd).sum(0, keepdim=True) / tot
    tri = Vd[F.long()]
    area = 0.5 * torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1).norm(dim=-1).sum()
    if not float(area) > 0 or not np.isfinite(area_mm2) or area_mm2 <= 0:
        raise ValueError(f"degenerate area: served {float(area)}, table {area_mm2}")
    return c, float(np.sqrt(area_mm2 / float(area)))


def apply(V: torch.Tensor, c: torch.Tensor, f: float, R: np.ndarray, unit_mm: float) -> torch.Tensor:
    """X = ((V - c) f) R^T / L0, computed in float64 and returned in the dtype of V."""
    Rt = torch.as_tensor(R.T, dtype=torch.float64, device=V.device)
    X = ((V.double() - c.to(V.device)) * (f / float(unit_mm))) @ Rt
    return X.to(V.dtype)


def ops_to_mm(mass: torch.Tensor, evecs: torch.Tensor, area_mm2: float, unit_mm: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Mass and eigenvectors in the units of X (M-orthonormality preserved)."""
    k = float(area_mm2) / float(unit_mm) ** 2 / float(mass.double().sum())
    return mass * k, evecs / float(np.sqrt(k))


class GlobalFrame:
    """The transform at serving time (data_v3.ServeTransform), with centre and factor memoized per mesh."""

    def __init__(self, table: ScaleTable, unit_mm: float, weights: str, ops: str = "areanorm") -> None:
        if ops not in GLOBAL_OPS:
            raise ValueError(f"--global-ops {ops!r}")
        self.table, self.unit_mm, self.weights, self.ops = table, float(unit_mm), str(weights), ops
        self.R = rotations()
        self._cache: dict = {}

    def __call__(self, name: str, sample: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        area_mm2, dom = self.table.lookup(name)
        fr = self._cache.get(name)
        if fr is None:
            fr = frame_params(sample["verts"], sample["faces"], sample["mass"], sample["evecs"], area_mm2, self.weights)
            self._cache[name] = fr
        sample["verts"] = apply(sample["verts"], fr[0], fr[1], self.R[dom], self.unit_mm)
        if self.ops == "mm":
            sample["mass"], sample["evecs"] = ops_to_mm(sample["mass"], sample["evecs"], area_mm2, self.unit_mm)
        return sample

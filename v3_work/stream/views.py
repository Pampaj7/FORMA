"""One view: discretization, DiffusionNet operators, loader sample, compact shard format.

Discretizations (``LABELS``), the SAME generators as the current data, imported without changes
(``v2_work/genict/make_ict_topologies.py`` + ``mesh_ops.py``, as in experiments/data_scale/gen_ict_shard.py):
  original  the working mesh (prepare_open_surface)
  remesh    2 smoothing iterations + 0.7x decimation
  down8k    decimation to 0.345x the triangles of the original (the ratio BFM 16k / 46,440)
  noisy     Gaussian noise 0.003 x bbox diagonal, same topology
  crop      cut of the border band (datasets/remesh.py)
  up60k     1-to-4 subdivision + decimation to 2.584x (V up to ~2.6x the original: at low frequency)
The geometry goes through float32 after the generator, as in the npz of gen_ict_shard: the operators see the
same numbers as the pre-pass on the same mesh.

Operators: ``operators`` = the body of experiments/data_scale/prepass_ops.py::ops_areanorm (centered mesh, area 1,
``compute_operators`` with ``k_eig`` of choice), without writing the npz; with the vectorized ``build_grad`` of
E9 (``install_grad_vec``, identical bit for bit after the cast to fp32). ``serve_like_loader`` = the rows of
``GTReadyDatasetNPZ.__getitem__`` (centre and maxabs of the vertices, eigenvalues / lambda_max, gradients /
sqrt(lambda_max)) on the same arrays that the loader would read from the npz; L is not needed (the spectral diffusion does not
read it: it is the trainer's compact cache). tests/test_ops_equiv.py compares them with the current path.

Compact (``compact``): vertices, mass, eigenvalues and gradient values fp32; faces and COO indices int32;
eigenvectors fp16 (default) or fp32, written as contiguous (k, n) when the loader gives them in column order
(stride (1, n), ``evecs_f``), so the consumer serves them with ``.t()`` in the same layout as the loader.

Global input (``area_factor``): the metadata carry ``area_mm2``, the area of the discretization in true mm^2,
which the consumer uses like the scale table of global_v3 (the operators and the vertices do not change).

Geometry only (``geom_only``, producer.py --geom-only, for the ``_pure`` backbones that do not read operators): same
discretization, same served vertices and same mass (``geometry``: the rows of ``operators`` and of
``serve_like_loader`` that produce them, with the mass of compute_operators, pp3d.vertex_areas + 1e-8 x mean), without
Laplacian, eigenvectors and gradients: k = nx = ny = 0 in the shard (tests/test_geom_only.py).

Variable partiality (``partial``, the configuration of partial_aug.config; None = off, the previous path):
after the discretization partial_aug.apply removes a part of the mesh with the view's noise seed; the metadata
have ``partial`` (drawn parameters, area loss) and ``area_mm2`` is that of the partial mesh.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
for _p in (REPO_ROOT / "v2_work" / "genict", REPO_ROOT / "v2_work" / "potential", REPO_ROOT / "v3_work" / "trainer",
           REPO_ROOT / "diffusion-net" / "src", REPO_ROOT / "face_embedding" / "gt_encdec" / "autoencoder"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mesh_ops as mo  # noqa: E402
from make_ict_topologies import make_down8k, make_noisy, make_remesh, make_up60k, triangle_targets  # noqa: E402

LABELS = ("original", "remesh", "down8k", "noisy", "crop", "up60k")
LABEL_WEIGHTS = {"original": 1.0, "remesh": 1.0, "down8k": 1.0, "noisy": 1.0, "crop": 1.0, "up60k": 0.25}
SPARSE = ("L", "gradX", "gradY")
EVECS_DTYPES = {"fp16": np.float16, "fp32": np.float32}
FIELDS = ("verts", "faces", "mass", "evals", "evecs", "gxi", "gxv", "gyi", "gyv")


def install_grad_vec() -> None:
    import grad_vec   # v3_work/trainer/grad_vec.py: replaces geometry.build_grad in the current process only
    grad_vec.install()


def discretize(V: np.ndarray, F: np.ndarray, label: str, noise_seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(V float64 rounded to float32, F int32) of the discretization ``label`` of the working mesh."""
    base = mo.prepare_open_surface(V, F)
    down_t, up_t = triangle_targets(len(base[1]))
    if label == "original":
        out = base
    elif label == "remesh":
        out = make_remesh(*base)
    elif label == "crop":
        out = mo.make_crop(*base)
    elif label == "noisy":
        out = make_noisy(*base, seed=int(noise_seed))
    elif label == "down8k":
        out = make_down8k(*base, target=down_t)
    elif label == "up60k":
        out = make_up60k(*base, target=up_t)
    else:
        raise ValueError(f"discretization {label!r} not in {LABELS}")
    Vo, Fo = out
    return np.asarray(Vo, dtype=np.float32).astype(np.float64), np.ascontiguousarray(Fo, dtype=np.int32)


def operators(V: np.ndarray, F: np.ndarray, k_eig: int) -> dict:
    """== prepass_ops.ops_areanorm (``areanorm`` convention) without the file: the keys of the npz it would write."""
    import torch
    from areanorm_operators import total_area
    from diffusion_net.geometry import compute_operators

    A = total_area(V, F)
    if not np.isfinite(A) or A <= 0:
        raise ValueError(f"invalid area: {A}")
    V = (V - V.mean(0)) / np.sqrt(A)
    Vt = torch.tensor(V, dtype=torch.float32)
    Ft = torch.tensor(F, dtype=torch.int32)
    _, mass, L, evals, evecs, gX, gY = compute_operators(Vt, Ft, k_eig=int(k_eig))
    data = {"verts": V.astype(np.float32), "faces": F.astype(np.int32), "mass": mass.numpy(),
            "evals": evals.numpy(), "evecs": evecs.numpy()}
    for name, t in zip(SPARSE, (L, gX, gY)):
        c = t.coalesce()
        data[f"{name}_indices"] = c.indices().numpy().astype(np.int32)
        data[f"{name}_values"] = c.values().numpy()
        data[f"{name}_shape"] = np.array(c.shape)
    return data


def serve_like_loader(data: dict) -> dict:
    """The rows of GTReadyDatasetNPZ.__getitem__ (face_embedding/gt_encdec/autoencoder/dataset_gtready.py:294-381)
    on the arrays of the npz, in the same order and with the same types; without L and with int32 faces (the loader gives them
    as int64: identical values, the consumer converts them back to int64)."""
    import torch
    from dataset_gtready import GTReadyDatasetNPZ, scale_sparse_tensor

    V = data["verts"].astype(np.float64)
    V = V - V.mean(axis=0, keepdims=True)
    scale = np.max(np.abs(V))
    V = V / scale if scale > 1e-6 else V * 0.0
    V_torch = torch.tensor(V, dtype=torch.float32).contiguous()
    mass = torch.from_numpy(np.asarray(data["mass"])).float().flatten()
    evals = torch.from_numpy(np.asarray(data["evals"])).float()
    evecs = torch.from_numpy(np.asarray(data["evecs"])).float()
    gradX = GTReadyDatasetNPZ.coo_dict_to_sparse_tensor(None, data, "gradX")
    gradY = GTReadyDatasetNPZ.coo_dict_to_sparse_tensor(None, data, "gradY")
    if gradX is None or gradY is None:
        raise RuntimeError("invalid gradients")
    mass = torch.nan_to_num(mass, nan=1e-6, posinf=1e6, neginf=-1e6)
    evals = torch.nan_to_num(evals, nan=0.0, posinf=1e6, neginf=-1e6)
    evecs = torch.nan_to_num(evecs, nan=0.0, posinf=1e6, neginf=-1e6)
    evals = torch.clamp(evals, min=0.0)
    lambda_max = float(evals.max().item()) + 1e-9
    evals = evals / lambda_max
    lambda_max_sqrt = np.sqrt(max(lambda_max, 1e-9))
    gradX = scale_sparse_tensor(gradX, lambda_max_sqrt)
    gradY = scale_sparse_tensor(gradY, lambda_max_sqrt)
    for k, t in {"V": V_torch, "mass": mass, "evals": evals, "evecs": evecs}.items():
        if not bool(torch.isfinite(t).all()):
            raise RuntimeError(f"non-finite values in {k}")
    return {"verts": V_torch, "faces": torch.from_numpy(np.ascontiguousarray(data["faces"], dtype=np.int32)),
            "mass": mass, "evals": evals, "evecs": evecs, "gradX": gradX, "gradY": gradY}


def geometry(V: np.ndarray, F: np.ndarray) -> dict:
    """``serve_like_loader(operators(V, F, k))`` restricted to vertices, faces and mass, without eigenvectors or gradients:
    same operations in the same order and with the same types (the mass as in compute_operators: float32 vertices brought back
    to float64, pp3d.vertex_areas + 1e-8 x mean, then float32)."""
    import potpourri3d as pp3d
    import torch
    from areanorm_operators import total_area

    A = total_area(V, F)
    if not np.isfinite(A) or A <= 0:
        raise ValueError(f"invalid area: {A}")
    V = (V - V.mean(0)) / np.sqrt(A)
    Vt = torch.tensor(V, dtype=torch.float32)
    massvec = pp3d.vertex_areas(Vt.numpy().astype(np.float64), np.ascontiguousarray(F, dtype=np.int32))
    massvec += 1e-8 * np.mean(massvec)
    if np.isnan(massvec).any():
        raise RuntimeError("NaN mass matrix")
    mass = torch.from_numpy(massvec).to(dtype=torch.float32).numpy()
    Vs = Vt.numpy().astype(np.float32).astype(np.float64)
    Vs = Vs - Vs.mean(axis=0, keepdims=True)
    scale = np.max(np.abs(Vs))
    Vs = Vs / scale if scale > 1e-6 else Vs * 0.0
    V_torch = torch.tensor(Vs, dtype=torch.float32).contiguous()
    m = torch.nan_to_num(torch.from_numpy(np.asarray(mass)).float().flatten(), nan=1e-6, posinf=1e6, neginf=-1e6)
    if not bool(torch.isfinite(V_torch).all()):
        raise RuntimeError("non-finite values in V")
    n = len(Vs)
    return {"verts": V_torch.numpy(), "faces": np.ascontiguousarray(F, dtype=np.int32), "mass": m.numpy(),
            "evals": np.zeros(0, np.float32), "evecs": np.zeros((n, 0), np.float32),
            "gxi": np.zeros((2, 0), np.int32), "gxv": np.zeros(0, np.float32),
            "gyi": np.zeros((2, 0), np.int32), "gyv": np.zeros(0, np.float32)}


def compact(s: dict, evecs_dtype: str = "fp16") -> tuple[dict, bool]:
    """Shard arrays (``FIELDS``) and ``evecs_f`` (build_store.compact_arrays, with the eigenvectors in fp16)."""
    gx, gy = s["gradX"].coalesce(), s["gradY"].coalesce()
    ev = s["evecs"]
    ef = ev.dim() == 2 and ev.shape[1] > 1 and ev.stride() == (1, ev.shape[0])
    dt = EVECS_DTYPES[evecs_dtype]
    arr = {"verts": s["verts"].numpy().astype(np.float32, copy=False),
           "faces": s["faces"].numpy().astype(np.int32, copy=False),
           "mass": s["mass"].numpy().astype(np.float32, copy=False),
           "evals": s["evals"].numpy().astype(np.float32, copy=False),
           "evecs": np.ascontiguousarray((ev.t() if ef else ev).numpy()).astype(dt),
           "gxi": gx.indices().numpy().astype(np.int32), "gxv": gx.values().numpy().astype(np.float32, copy=False),
           "gyi": gy.indices().numpy().astype(np.int32), "gyv": gy.values().numpy().astype(np.float32, copy=False)}
    return arr, bool(ef)


def make_view(V: np.ndarray, F: np.ndarray, label: str, k_eig: int, evecs_dtype: str,
              noise_seed: int, area_factor: float | None = None, partial: dict | None = None,
              geom_only: bool = False) -> tuple[dict, dict]:
    """(shard arrays, metadata + timings in s per phase) of a view of the working mesh (V, F).
    ``area_factor``: true mm per unit of V; if given, the metadata have the ``area_mm2`` of the discretization.
    ``partial``: configuration of partial_aug (None = no partiality, previous metadata).
    ``geom_only``: no operators (``geometry``), k = nx = ny = 0; t_ops = 0."""
    t0 = time.perf_counter()
    Vd, Fd = discretize(V, F, label, noise_seed)
    pinfo = None
    if partial is not None:
        import partial_aug
        Vd, Fd, pinfo = partial_aug.apply(Vd, Fd, partial, noise_seed)
    t1 = time.perf_counter()
    if geom_only:
        t2 = time.perf_counter()
        arr, ef = geometry(Vd, Fd), False
        arr["evecs"] = arr["evecs"].astype(EVECS_DTYPES[evecs_dtype])
    else:
        data = operators(Vd, Fd, k_eig)
        t2 = time.perf_counter()
        arr, ef = compact(serve_like_loader(data), evecs_dtype)
    t3 = time.perf_counter()
    meta = {"label": label, "n": int(len(arr["verts"])), "m": int(len(arr["faces"])), "k": int(len(arr["evals"])),
            "nx": int(len(arr["gxv"])), "ny": int(len(arr["gyv"])), "evecs_f": ef,
            "evecs_dtype": evecs_dtype}
    if pinfo is not None:
        meta["partial"] = pinfo
    if area_factor is not None:     # area in mm^2 of the discretization (global input: global_v3.frame_params)
        from areanorm_operators import total_area
        meta["area_mm2"] = float(total_area(Vd, Fd)) * float(area_factor) ** 2
    return arr, {**meta, "t_gen": t1 - t0, "t_ops": t2 - t1, "t_pack": t3 - t2}

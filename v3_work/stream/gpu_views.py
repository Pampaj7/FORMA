"""Stream views on GPU: discretizations from a pool of topologies, operators and shard sample.

CPU path (views.make_view): for each view ``discretize`` (qslim, crop band: ~0.3 s of CPU per view, measured in
experiments/gpu_pipeline) and ``operators`` (eigsh ~4 s). Here, for the views of the same working topology:
  original  the working mesh (``prepare_open_surface``), as on the CPU;
  noisy     + Gaussian noise 0.003 x bbox diagonal: make_noisy on the CPU with the view's noise seed (the same
            numbers as the CPU path: regen.py regenerates the view);
  remesh, down8k, up60k, crop  a POOL entry (``Entry``): the topology that views.discretize produced on a model
            identity, with the correspondence of its vertices on the working mesh (triangle + barycentrics on the
            smoothed mesh for remesh, on the working mesh for down8k and up60k; vertex indices for crop, which is a
            subset). The geometry of the view = the working mesh of the NEW identity (smoothed for remesh)
            interpolated at the points of the entry. Declared difference from the CPU path: the topology of these four
            discretizations is not that of qslim/crop on THIS identity but on the model identity of the entry (the pool
            rotates during the run: gpu_producer.py --pool-refresh;). The entry is
            regenerated from its seed (``make_entry``) and the view from ``coords_cpu``: regen.py.
Then as views.operators + serve_like_loader + compact: fp32 vertices, area 1, operators (E10 geometry on GPU, eigenvectors
of gpu_eig.eig_bk32), loader sample and shard arrays (eigenvectors (k, n), ``evecs_f``).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import views as VW  # noqa: E402  (puts v2_work/genict on sys.path)

POOLED = ("remesh", "down8k", "up60k", "crop")
BASE = ("original", "noisy")


# --- pool (CPU, in the worker processes) ---------------------------------------------------------------------

def build_entry(V: np.ndarray, F: np.ndarray, label: str) -> dict:
    """Pool entry from the working mesh (V, F) already passed through prepare_open_surface: the discretization ``label`` of
    views.discretize and the correspondence of its vertices. ``err`` = maximum deviation of the reconstruction / diagonal."""
    import igl
    import mesh_ops as mo
    from make_ict_topologies import REMESH_SMOOTH_ITERS, make_down8k, make_remesh, make_up60k, triangle_targets
    down_t, up_t = triangle_targets(len(F))
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    if label == "crop":
        Vc, Fc = mo.make_crop(V, F)
        row = {r.tobytes(): i for i, r in enumerate(np.ascontiguousarray(V))}
        vidx = np.asarray([row[r.tobytes()] for r in np.ascontiguousarray(Vc)], dtype=np.int64)
        return {"label": label, "faces": np.ascontiguousarray(Fc, dtype=np.int32), "vidx": vidx, "err": 0.0}
    src = "base"
    if label == "remesh":
        U, G = make_remesh(V, F)
        Vs, src = mo.smooth_simple(V, F, REMESH_SMOOTH_ITERS), "smooth"
    elif label == "down8k":
        U, G, Vs = *make_down8k(V, F, target=down_t), V
    elif label == "up60k":
        U, G, Vs = *make_up60k(V, F, target=up_t), V        # midpoints: the surface is that of the working mesh
    else:
        raise ValueError(f"{label!r} is not a pool discretization ({POOLED})")
    Fi = np.asarray(F, dtype=np.int64)
    _, tri, C = igl.point_mesh_squared_distance(np.asarray(U, dtype=np.float64), Vs, Fi)
    bary = barycentric(C, Vs[Fi[tri, 0]], Vs[Fi[tri, 1]], Vs[Fi[tri, 2]])
    rec = np.einsum("nc,ncd->nd", bary, Vs[Fi[tri]])
    return {"label": label, "faces": np.ascontiguousarray(G, dtype=np.int32), "tri": np.asarray(tri, dtype=np.int64),
            "bary": np.asarray(bary, dtype=np.float64), "src": src, "err": float(np.abs(rec - U).max() / diag)}


def make_entry(src, label: str, seed) -> dict:
    """Pool entry with seed ``seed``: model identity, one view (expression with p 0.5), prepare_open_surface,
    build_entry. Deterministic: used by gpu_producer (pool) and regen.py (regeneration from the view's ``pool_seed``)."""
    import mesh_ops as mo
    rg = np.random.default_rng(np.random.SeedSequence([int(x) for x in seed]))
    ident = src.identity(rg)
    V, F, _ = src.view_mesh(ident, rg, bool(rg.random() < 0.5))
    Vb, Fb = mo.prepare_open_surface(V, F)
    e = build_entry(np.asarray(Vb, dtype=np.float64), Fb, label)
    e.update(seed=[int(x) for x in seed], base_faces=np.ascontiguousarray(Fb, dtype=np.int32))
    return e


def coords_cpu(Vb: np.ndarray, F: np.ndarray, label: str, entry: dict | None) -> np.ndarray:
    """Numpy reference of ``Topo.view_coords`` (one view; for noisy Vb already has the make_noisy noise): regen.py."""
    import mesh_ops as mo
    from make_ict_topologies import REMESH_SMOOTH_ITERS
    if label in BASE:
        return Vb
    if label == "crop":
        return Vb[entry["vidx"]]
    src = mo.smooth_simple(Vb, F, REMESH_SMOOTH_ITERS) if entry["src"] == "smooth" else Vb
    return np.einsum("nc,ncd->nd", entry["bary"], src[np.asarray(F, dtype=np.int64)[entry["tri"]]])


def barycentric(P: np.ndarray, A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Barycentric coordinates (n, 3) of the points P in the triangles (A, B, C) (Ericson, Real-Time Collision Detection)."""
    v0, v1, v2 = B - A, C - A, P - A
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    return np.stack([1.0 - v - w, v, w], 1)


def smooth_operator(n: int, F: np.ndarray):
    """(indices, weights) of the mean of mesh_ops.smooth_simple as a sparse matrix: v <- (v + sum_N v_j) / (1 + |N|)."""
    E = np.vstack((F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]))
    E = np.unique(np.sort(E, axis=1), axis=0)
    deg = np.bincount(E.ravel(), minlength=n).astype(np.float64)
    rows = np.concatenate([np.arange(n), E[:, 0], E[:, 1]])
    cols = np.concatenate([np.arange(n), E[:, 1], E[:, 0]])
    return np.stack([rows, cols]), 1.0 / (1.0 + deg[rows])


# --- geometry of the views (GPU) --------------------------------------------------------------------------------

class Topo:
    """Working mesh of a domain on the GPU: faces, smoothing operator (remesh) and pool entries."""

    def __init__(self, F: np.ndarray, dev) -> None:
        import torch
        self.F = np.ascontiguousarray(F, dtype=np.int32)
        self.n = int(F.max()) + 1
        self.Ft = torch.as_tensor(self.F, dtype=torch.long, device=dev)
        idx, w = smooth_operator(self.n, self.F)
        self.W = torch.sparse_coo_tensor(torch.as_tensor(idx, device=dev), torch.as_tensor(w, device=dev),
                                         (self.n, self.n)).coalesce().to_sparse_csr()
        self.dev = dev

    def view_coords(self, Vb, label: str, entry: dict | None, noise_seeds) -> "torch.Tensor":  # noqa: F821
        """fp64 vertices (B, n_label, 3) of the ``label`` views from the working meshes Vb (B, n, 3) fp64."""
        import torch
        if label == "original":
            return Vb
        if label == "noisy":            # noise already added on the CPU with make_noisy (numpy): bit for bit as on the CPU
            return Vb
        if label == "crop":
            return Vb[:, entry["vidx_t"]]
        src = Vb
        if entry["src"] == "smooth":    # make_remesh: 2 iterations of smooth_simple before qslim
            from make_ict_topologies import REMESH_SMOOTH_ITERS
            X = Vb.permute(1, 0, 2).reshape(self.n, -1)
            for _ in range(REMESH_SMOOTH_ITERS):
                X = self.W @ X
            src = X.reshape(self.n, Vb.shape[0], 3).permute(1, 0, 2)
        corners = src[:, self.Ft[entry["tri_t"]]]                   # (B, n_label, 3, 3)
        return (entry["bary_t"][None, :, :, None] * corners).sum(2)

    def upload(self, entry: dict) -> dict:
        import torch
        e = dict(entry)
        if "vidx" in e:
            e["vidx_t"] = torch.as_tensor(e["vidx"], device=self.dev)
        else:
            e["tri_t"] = torch.as_tensor(e["tri"], device=self.dev)
            e["bary_t"] = torch.as_tensor(e["bary"], device=self.dev)
        return e


def area_normalize(V, F):
    """views.discretize (vertices rounded to fp32) + views.operators up to Vt: (fp32 vertices at area 1, fp64 area)."""
    import torch
    V = V.float().double()
    Ft = torch.as_tensor(F, dtype=torch.long, device=V.device)
    e1 = V[:, Ft[:, 1]] - V[:, Ft[:, 0]]
    e2 = V[:, Ft[:, 2]] - V[:, Ft[:, 0]]
    A = 0.5 * torch.linalg.norm(torch.cross(e1, e2, dim=-1), dim=-1).sum(1)            # areanorm_operators.total_area
    Vn = (V - V.mean(1, keepdim=True)) / torch.sqrt(A)[:, None, None]
    return Vn.float(), A


# --- shard sample (GPU -> numpy) ----------------------------------------------------------------------

def pack(geo: dict, eig: list, verts: list) -> list[dict]:
    """Shard arrays (views.FIELDS, eigenvectors (k, n) fp32) of each mesh of the batch: the rows of
    views.serve_like_loader + compact on the GPU operators (mass, eigenvalues/lambda_max, gradients/sqrt(lambda_max))."""
    import torch
    sys.path.insert(0, str(Path(VW.__file__).resolve().parents[2] / "experiments" / "evidence" / "e10_gpu_ops"))
    import gpu_ops as G
    off = geo["off"]
    gi = geo["G"].indices()
    sg = G._seg(gi, off)
    gv = geo["G"].values().float()
    mass = geo["mass"].float()
    out = []
    for b, (w, phi) in enumerate(eig):
        o, n = int(off[b]), int(geo["nv"][b])
        V = verts[b].double()
        V = V - V.mean(0, keepdim=True)
        sc = float(V.abs().max())
        V = (V / sc if sc > 1e-6 else V * 0.0).float()
        ev = torch.nan_to_num(w.float().clamp_min(0.0), nan=0.0, posinf=1e6, neginf=-1e6).clamp_min(0.0)
        lam = float(ev.max().item()) + 1e-9
        s = max(float(np.sqrt(max(lam, 1e-9))), 1e-9)
        idx = (gi[:, sg[b]:sg[b + 1]] - o).int()
        vals = torch.nan_to_num(gv[sg[b]:sg[b + 1]], nan=0.0, posinf=1e6, neginf=-1e6) / s
        arr = {"verts": V, "faces": None, "mass": torch.nan_to_num(mass[o:o + n], nan=1e-6, posinf=1e6, neginf=-1e6),
               "evals": ev / lam, "evecs": torch.nan_to_num(phi.float(), nan=0.0, posinf=1e6, neginf=-1e6).T.contiguous(),
               "gxi": idx, "gxv": vals[:, 0].contiguous(), "gyi": idx, "gyv": vals[:, 1].contiguous()}
        for k in ("verts", "mass", "evals", "evecs"):
            if not bool(torch.isfinite(arr[k]).all()):
                raise RuntimeError(f"non-finite values in {k}")
        out.append({k: (v.cpu().numpy() if v is not None else None) for k, v in arr.items()})
    return out

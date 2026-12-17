#!/usr/bin/env python
"""The global frame, applied to the cache samples by inverting the per-mesh normalization.

WHY IT CANNOT LIVE IN `frames.py`. That module applies to the already normalized coordinates
and is justified by a cancellation: `rms` and `area` are, like the loader map, a
translation plus a uniform scale, hence composing them with the previous map gives the same
result as applying them to the raw mesh. **The global frame does not have this property.**
Its translation and its scale are constants of the set, not functions of the single mesh;
composing them on top of a per-mesh normalization would leave in the `c_i` and the s_i of the mesh, i.e.
exactly the information we want to remove. The global frame must be applied to the raw
coordinates, and here this is done by first inverting the loader map.

THE INVERSION IS EXACT. The loader (`dataset_gtready.py:299-306`) computes
    V_c = (V_r - c_i) / s_i,   c_i = mean of the vertices,   s_i = max|V_r - c_i|
hence V_r = V_c * s_i + c_i. `c_i` and `s_i` suffice, and they are obtained by reading only `verts`
from the npz -- no operators, no eigenvectors.

    V_global = (V_c * s_i + c_i - c0) / s0

WHAT CHANGES, CONCRETELY. Under `maxabs` a `crop` mesh is inflated by 14% with respect to the
same face in `original`, because the crop removes the vertex that fixes the divisor. Under the
global frame the `crop` mesh stays smaller, which is true: it is a partial shape. The network
receives the difference instead of having it normalized away.

c0 and s0 must be estimated ONLY on the training identities (v2_work/xdomain/global_frame.py), and
are ONE pair for the whole set, not one per topology: a constant per topology
would reintroduce exactly the topology-dependent rescaling we are removing.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


def build_scale_table(npz_dirs, verbose: bool = True) -> dict[str, tuple[np.ndarray, float]]:
    """{mesh name -> (c_i, s_i)} reading only `verts`. One pass, only once."""
    table: dict[str, tuple[np.ndarray, float]] = {}
    for d in npz_dirs:
        d = Path(d)
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.npz")):
            with np.load(p, allow_pickle=False, mmap_mode="r") as z:
                key = "verts" if "verts" in z else "V"
                V = np.asarray(z[key], dtype=np.float64)
            c = V.mean(axis=0)
            s = float(np.abs(V - c).max())
            table[p.name[:-4]] = (c, s if s > 1e-6 else 1.0)
    if verbose:
        print(f"[globalframe] scale table: {len(table)} meshes", flush=True)
    if not table:
        raise SystemExit(f"no npz found in {list(npz_dirs)}")
    return table


def install(npz_dirs, frame_json: Path, verbose: bool = True) -> None:
    """Replaces the per-mesh normalization with the global frame, inside the cache."""
    fr = json.loads(Path(frame_json).read_text())
    c0 = np.asarray(fr["c0"], dtype=np.float64)
    s0 = float(fr["s0"])
    if not np.isfinite(c0).all() or not np.isfinite(s0) or s0 <= 0:
        raise SystemExit(f"invalid global frame in {frame_json}: c0={c0}, s0={s0}")
    table = build_scale_table(npz_dirs, verbose)

    import fast_data as fd
    orig = fd.CachedDataset.__getitem__
    seen = {"hit": 0, "miss": 0}

    def __getitem__(self, idx):
        sample = orig(self, idx)
        v = sample.get("verts")
        name = sample.get("name")
        if v is None or name not in table:
            seen["miss"] += 1
            return sample
        seen["hit"] += 1
        c_i, s_i = table[name]
        dev, dt = v.device, v.dtype
        c_i_t = torch.as_tensor(c_i, dtype=torch.float64, device=dev)
        raw = v.to(torch.float64) * s_i + c_i_t
        out = dict(sample)
        out["verts"] = ((raw - torch.as_tensor(c0, dtype=torch.float64, device=dev)) / s0).to(dt)
        return out

    fd.CachedDataset.__getitem__ = __getitem__
    fd._globalframe_counters = seen        # inspectable at the end of the run
    if verbose:
        print(f"[globalframe] c0={np.round(c0,1)} s0={s0:.1f}  "
              f"(estimated on {fr.get('n_train_subjects','?')} training identities)", flush=True)


def _demo() -> None:
    """The check that matters: the inversion must return the exact raw coordinates."""
    rng = np.random.default_rng(0)
    V_raw = rng.normal(size=(400, 3)) * 5000 + np.array([200.0, -9000.0, -33000.0])

    # exactly what the loader does
    c_i = V_raw.mean(axis=0)
    s_i = float(np.abs(V_raw - c_i).max())
    V_c = (V_raw - c_i) / s_i

    back = V_c * s_i + c_i
    err = np.abs(back - V_raw).max() / np.abs(V_raw).max()
    assert err < 1e-12, f"the inversion is not exact: relative error {err:.3e}"

    c0, s0 = np.array([250.0, -9970.0, -33800.0]), 56600.0
    got = (back - c0) / s0
    want = (V_raw - c0) / s0
    assert np.abs(got - want).max() < 1e-9

    # and the property for which it exists: a global similarity does not change the ranks of the distances
    A = rng.normal(size=(30, 60, 3)) * 5000
    d_raw = np.array([np.linalg.norm(A[i] - A[j], axis=1).mean()
                      for i in range(30) for j in range(i + 1, 30)])
    B = (A - c0) / s0
    d_glb = np.array([np.linalg.norm(B[i] - B[j], axis=1).mean()
                      for i in range(30) for j in range(i + 1, 30)])
    ratio = d_glb / d_raw
    assert ratio.max() / ratio.min() - 1 < 1e-12, "not a pure similarity"

    # by contrast: the per-mesh normalization does change them
    C = np.stack([(a - a.mean(0)) / np.abs(a - a.mean(0)).max() for a in A])
    d_max = np.array([np.linalg.norm(C[i] - C[j], axis=1).mean()
                      for i in range(30) for j in range(i + 1, 30)])
    from scipy.stats import spearmanr
    rho = float(spearmanr(d_raw, d_max).statistic)
    assert rho < 0.999, "per-mesh maxabs expected to perturb the ranks"
    print(f"OK  exact inversion; global similarity rho=1, per-mesh maxabs rho={rho:.4f}")


if __name__ == "__main__":
    _demo()

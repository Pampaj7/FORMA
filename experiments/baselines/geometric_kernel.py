"""Varifold/currents inner products on any device, in blocks.

Transcription of ``v2_work/phase0/measure_distances._inner`` with only two differences, and
neither of them touches the mathematics:

1. the accumulators stay on the device until the end.  The original sums into a
   float64 CPU tensor (``out[k] += torch.dot(...).double()``), and with CUDA tensors that
   line raises a device error: it is the only reason why the phase0 kernel does not
   run on GPU as it is;
2. varifold and currents are computed in **a single pass**.  The cost is the exponential
   of the Gaussian, which is identical for the two kinds: only the weight of the block changes,
   ``(n_i . n_j)^2 a_i a_j`` against ``(n_i . n_j) a_i a_j``.  Asking for them together halves the
   cost compared with two calls.

The phase0 module is NOT modified: ``--self-test`` of ``geometric_matrix.py``
compares the two implementations on the same meshes and prints the relative deviation, which must
stay within float32 noise.
"""

from __future__ import annotations

from typing import Sequence

import torch

KINDS = ("varifold", "currents")


def inner_products(mA: dict, mB: dict, sigmas: Sequence[float], kinds=KINDS,
                   block: int = 2048) -> dict[str, torch.Tensor]:
    """``{kind: tensor (len(sigmas),) of <A, B>}``, in tiles (block x block)."""
    unknown = [k for k in kinds if k not in KINDS]
    if unknown:
        raise ValueError(f"unknown kind: {unknown} (expected {list(KINDS)})")

    cA, nA, aA = mA["centroids"], mA["normals"], mA["areas"]
    cB, nB, aB = mB["centroids"], mB["normals"], mB["areas"]
    device = cA.device
    inv_s2 = torch.tensor([1.0 / (float(s) ** 2) for s in sigmas],
                          dtype=torch.float32, device=device)
    out = {k: torch.zeros(len(sigmas), dtype=torch.float64, device=device) for k in kinds}

    for i in range(0, len(aA), block):
        ci, ni, ai = cA[i:i + block], nA[i:i + block], aA[i:i + block]
        for j in range(0, len(aB), block):
            cj, nj, aj = cB[j:j + block], nB[j:j + block], aB[j:j + block]
            nd2 = torch.cdist(ci, cj)
            nd2 = nd2.mul_(nd2).neg_()                     # -||c_i - c_j||^2, (bi, bj)
            dot = ni @ nj.T                                # new tensor, in-place safe
            areas = ai[:, None] * aj[None, :]
            # Same order of multiplications as phase0: (n.n)^2 first, areas after.
            weights = {}
            if "varifold" in kinds:
                weights["varifold"] = (dot * dot).mul_(areas).reshape(-1)
            if "currents" in kinds:
                weights["currents"] = (dot * areas).reshape(-1)
            for k in range(len(sigmas)):
                # clamp_min_ as in phase0: below -87 exp() leaves the normal float32 range and the
                # underflow path costs ~8x, while the value is 1e-38, i.e. nothing.
                e = torch.exp((nd2 * inv_s2[k]).clamp_min_(-87.0)).reshape(-1)
                for kind in kinds:
                    out[kind][k] += torch.dot(e, weights[kind]).double()
    return out


def self_inner(m: dict, sigmas, kinds=KINDS, block: int = 2048) -> dict[str, torch.Tensor]:
    """``<X, X>`` per kind, stored inside the measure as ``_self_inner`` does."""
    key = (tuple(sorted(kinds)), tuple(float(s) for s in sigmas), block)
    cache = m.setdefault("_cache_multi", {})
    if key not in cache:
        cache[key] = inner_products(m, m, sigmas, kinds, block)
    return cache[key]


def distances(mA: dict, mB: dict, sigmas, kinds=KINDS, block: int = 2048) -> dict[str, float]:
    """``{kind: d}`` with the same formula as ``measure_distances._distance``."""
    xx = self_inner(mA, sigmas, kinds, block)
    yy = self_inner(mB, sigmas, kinds, block)
    xy = inner_products(mA, mB, sigmas, kinds, block)
    return {k: float(torch.sqrt((xx[k] + yy[k] - 2.0 * xy[k]).clamp_min(0.0).sum()))
            for k in kinds}

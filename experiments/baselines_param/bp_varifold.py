#!/usr/bin/env python3
"""Varifold inner products in mm between the evaluated meshes of a view (Gram matrix per sigma).

    experiments/outlineB/run_o3d.sh experiments/baselines_param/bp_varifold.py hifi3d --device cuda --shard 0/1
    (bp.sbatch, step varifold; definition of the measure: bp.varifold_measure)

Meshes = ``bp.meshes`` (100 subjects x 5 topologies without crop; FaMoS: 15 gallery scans). <X_i, X_j> for
every sigma of ``bp.VARIFOLD_SIGMAS_MM`` with ``geometric_kernel.inner_products`` (kind ``varifold``, the blockwise
phase0 kernel), for the pairs i <= j with i in the shard (i mod n = k). Output
``<OUT_ROOT>/<view>/varifold_<k>of<n>.npz``: ``G`` (S, n, n) with NaN outside the shard, ``subjects``,
``topologies``, ``atoms``, ``sigmas_mm``, ``cell_mm``. The distance is composed by ``bp_paired.varifold_matrix``:
d_ij = sqrt(sum_s (G_ii + G_jj - 2 G_ij)), the formula of ``geometric_kernel.distances``.

``--check N``: N pairs computed on the device and on CPU (same code), relative deviation printed; nothing else.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

import bp
import blmm  # noqa: E402  (experiments/baselines_mm, put on sys.path by bp)


def main() -> None:
    import sys
    import torch
    sys.path.insert(0, str(bp.EXPERIMENTS_DIR / "baselines"))
    import geometric_kernel as gk
    from geometric_matrix import to_device
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("view", choices=bp.VIEWS)
    p.add_argument("--device", default="cuda")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--block", type=int, default=4096)
    p.add_argument("--check", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    k, nsh = (int(x) for x in a.shard.split("/"))
    out = bp.out_dir(a.view) / f"varifold_{k}of{nsh}.npz"
    if out.exists() and not a.overwrite and not a.check:
        print(f"[bp-vf] {out}: already present", flush=True)
        return
    items = bp.meshes(a.view)
    t0 = time.time()
    cpu = [bp.varifold_measure(a.view, q) for _, _, q in items]
    M = [to_device(m, a.device) for m in cpu]
    atoms = np.asarray([len(m["areas"]) for m in cpu])
    print(f"[bp-vf] {a.view}: {len(M)} measures in {time.time() - t0:.0f}s, atoms {atoms.min()}/{int(np.median(atoms))}/"
          f"{atoms.max()} (min/med/max), device {a.device}", flush=True)
    sig = bp.VARIFOLD_SIGMAS_MM
    if a.check:
        torch.set_num_threads(4)
        rng = np.random.default_rng(0)
        for _ in range(a.check):
            i, j = rng.choice(len(M), 2, replace=False)
            dv = gk.inner_products(M[i], M[j], sig, kinds=("varifold",), block=a.block)["varifold"].cpu().numpy()
            cv = gk.inner_products(cpu[i], cpu[j], sig, kinds=("varifold",), block=a.block)["varifold"].numpy()
            print(f"[bp-vf] check {i},{j}: device {dv} cpu {cv} max relative deviation {np.abs(dv / cv - 1).max():.2e}",
                  flush=True)
        return
    n = len(M)
    G = np.full((len(sig), n, n), np.nan)
    rows = [i for i in range(n) if i % nsh == k]
    t1 = time.time()
    for r, i in enumerate(rows):
        for j in range(i, n):
            G[:, i, j] = G[:, j, i] = gk.inner_products(M[i], M[j], sig, kinds=("varifold",),
                                                        block=a.block)["varifold"].cpu().numpy()
        if r % 25 == 0:
            print(f"[bp-vf] riga {r + 1}/{len(rows)}, {time.time() - t1:.0f}s", flush=True)
    blmm.atomic_savez(out, G=G, subjects=np.asarray([s for s, _, _ in items]),
                      topologies=np.asarray([t for _, t, _ in items]), atoms=atoms, sigmas_mm=np.asarray(sig),
                      cell_mm=bp.VARIFOLD_CELL_MM, rows=np.asarray(rows))
    print(f"[bp-vf] {a.view} shard {a.shard}: {len(rows)} rows in {time.time() - t1:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()

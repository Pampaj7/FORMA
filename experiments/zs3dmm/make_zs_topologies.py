#!/usr/bin/env python3
"""The 6 REMESH-2 topologies for the identities of ``zs_identities.py`` (HIFI3D, FaceVerse).

    experiments/run.sh experiments/zs3dmm/make_zs_topologies.py --prefix hifi \
        --in-dir datasets/HIFI3D/identities --out-dir datasets/HIFI3D/topo --n-cores 8

No new rule: ``process_subject`` is the one from ``v2_work/genict/make_ict_topologies.py``,
imported and not rewritten (igl, no open3d), so the variants are the same as in ICT --
``original`` (the patch as is), ``remesh`` (2 smoothing passes + 0.7x decimation), ``crop`` (border
band of ``datasets/remesh.py``), ``noisy`` (noise 0.003 x bbox diagonal, seed = last 4
digits of the name), ``down8k``/``up60k`` (decimation at the same RATIO 0.345x / 2.584x that
they have on BFM relative to the ``original`` of their own model). Only the file prefix changes
(``hifiNNNN`` / ``fvNNNN`` instead of ``ictNNNN``).

Output: ``<prefix>NNNN_GTready_<topology>.npz`` with keys ``V``/``F``. Resumable: skips the
identities already complete. ``--demo`` checks sizes and fixed indices on the first 3.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
# At module level: with the spawn start method the workers re-execute this file, and must
# find make_ict_topologies to deserialize process_subject.
sys.path.insert(0, str(REPO_ROOT / "v2_work" / "genict"))

from make_ict_topologies import (  # noqa: E402
    REMESH_DECIMATION,
    VARIANTS,
    process_subject,
    triangle_targets,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--prefix", required=True)
    p.add_argument("--in-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--n-subjects", type=int, default=0, help="0 = all")
    p.add_argument("--n-cores", type=int, default=1)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()

    subjects = sorted(a.in_dir.glob(f"{a.prefix}[0-9]*.npz"))
    if not subjects:
        raise FileNotFoundError(f"no {a.prefix}*.npz in {a.in_dir}")
    if a.n_subjects:
        subjects = subjects[: a.n_subjects]
    a.out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(str(q), str(a.out_dir), a.overwrite) for q in subjects]
    print(f"{len(tasks)} identities {a.in_dir} -> {a.out_dir}  workers={max(1, a.n_cores)}", flush=True)

    if a.n_cores > 1:
        pool = mp.get_context("spawn").Pool(processes=a.n_cores)
        results = pool.imap_unordered(process_subject, tasks)
    else:
        pool, results = None, map(process_subject, tasks)

    tally = {"[ok]": 0, "[skip]": 0, "[fail]": 0}
    failures = []
    try:
        for i, (status, msg) in enumerate(results, start=1):
            tally[status] += 1
            if status == "[fail]":
                failures.append(msg)
            if status != "[ok]" or i % 100 == 0 or i <= 5:
                print(f"[{i}/{len(tasks)}] {status} {msg}", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    print(f"\nDone. ok={tally['[ok]']} skip={tally['[skip]']} fail={tally['[fail]']}")
    for msg in failures[:20]:
        print(f"  - {msg}")
    if tally["[fail]"]:
        raise SystemExit(1)


def demo(argv: list[str]) -> None:
    """The 6 variants exist, have the expected sizes, original/noisy have fixed indices."""
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", required=True)
    p.add_argument("--in-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--n-subjects", type=int, default=3)
    a, _ = p.parse_known_args(argv)
    ids = sorted(a.in_dir.glob(f"{a.prefix}[0-9]*.npz"))[: a.n_subjects]
    assert ids, f"identities needed in {a.in_dir}"

    with np.load(ids[0]) as d:
        n_orig = len(d["F"])
    down_target, up_target = triangle_targets(n_orig)
    expected = {"original": n_orig, "remesh": int(n_orig * REMESH_DECIMATION), "noisy": n_orig,
                "down8k": down_target, "up60k": up_target}
    print(f"original={n_orig} triangles, target down8k={down_target} up60k={up_target}")

    faces_ref = {}
    for q in ids:
        for v in VARIANTS:
            path = a.out_dir / f"{q.stem}_GTready_{v}.npz"
            with np.load(path) as d:
                V, F = d["V"], d["F"]
            assert V.dtype == np.float32 and F.dtype == np.int32, (V.dtype, F.dtype)
            assert F.max() == len(V) - 1, f"{path.name}: unreferenced vertices"
            assert np.isfinite(V).all(), f"{path.name}: non-finite vertices"
            print(f"  {path.name}: V={len(V)} F={len(F)}")
            if v in expected:
                assert abs(len(F) - expected[v]) <= 0.02 * expected[v], \
                    f"{path.name}: {len(F)} triangles, expected ~{expected[v]}"
            if v in ("original", "noisy"):
                faces_ref.setdefault(v, F)
                assert np.array_equal(faces_ref[v], F), f"{v} is not a fixed index set"
    print("demo OK: 6 variants per identity, sizes on target, original/noisy with fixed indices")


if __name__ == "__main__":
    if "--demo" in sys.argv:
        demo([x for x in sys.argv[1:] if x != "--demo"])
    else:
        main()

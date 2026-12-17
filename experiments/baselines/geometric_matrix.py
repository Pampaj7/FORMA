#!/usr/bin/env python3
"""100x100 varifold and currents matrices on the held-out subjects.

The distances are computed by the kernel of ``v2_work/phase0/measure_distances.py``: here there is the
scheduling, the construction of the measures and the saving in the format of ``common.py``.
The sigmas stay those of phase0, ``(0.5, 0.2, 0.1, 0.05)``.

Normalization: maxabs, not area
-------------------------------
The phase0 default is ``normalize="area"``: centre on the area-weighted barycentre and
division by ``sqrt(total area)``, so the mass of the measure is 1 for every mesh.  Here
the default is ``maxabs``, i.e. ``common.maxabs_normalize``, the same normalization as
Chamfer and the renders.  The reason is that dividing by the area makes the measure blind exactly
to the perturbation it should see: on REMESH ``noisy`` has 2.28x the area of its
``original`` (the noise ripples the triangles without touching the bounding extent), so the
area normalization shrinks it by ``1/sqrt(2.28)`` and shortens the distances by 34%.
Measured on the area matrices (held-out, varifold): the cross-subject median is 0.0846 between
tessellation-only topologies and 0.3227 as soon as ``noisy`` enters, i.e. d(original_i,
noisy_i) of the SAME subject ends up inside the cloud of the different subjects, and the Spearman
vs D_GT of the cells with noisy drops from ~0.57 to ~0.15.  With maxabs the two meshes stay
in the same space in which Chamfer looks at them.

Measured outcome (jobs <job>/<job>, Spearman vs D_GT averaged over the topology pairs,
held-out, area -> maxabs): varifold same 0.577 -> 0.656, tessellation only 0.569 -> 0.503,
with noisy 0.162 -> 0.145; currents same 0.614 -> 0.661, tessellation 0.337 -> 0.328, with
noisy 0.145 -> 0.323.  That is, maxabs does NOT repair the varifold on the cells with noisy: the
problem changes sign instead of disappearing.  With area the noisy measure was shrunk
(cross median 0.32 against 0.085); with maxabs it has 2.28x the mass of its original, and the
distance is dominated by the mass difference (cross median 1.36 against 0.34).  Currents
benefits because the rippled normals of noisy cancel out with the sign; the varifold,
which squares them, does not.  No similarity normalization removes a
true area difference: one would need to normalize the mass (or compare unit-mass
measures) without shrinking the geometry.

``--normalize maxabs_unitmass`` does exactly this, as an option (the defaults do not
change): position and scale as for Chamfer (centre on the mean of the vertices, division by the
maxabs), then the triangle weights divided by the total area, so the mass is 1 for every
mesh without touching the geometry.  The phase0 sigmas were tuned in the area frame, where a
length is ``L / sqrt(area)``; in the maxabs frame it is ``L / maxabs``.  The sigmas are therefore
carried over with ``SIGMA_AREA_TO_MAXABS``, the mean of ``sqrt(area) / maxabs`` over the
100 held-out original meshes (measured, see the constant), and with them the grid cell.
The matrices are saved under ``<kind>_maxabs_unitmass``, i.e. next to the maxabs ones and not
in their place.

Measured outcome (job <job> self-test, <job> matrices, <job> rank; held-out, Spearman
of the columns same / no-crop / tessellation / noisy, maxabs -> maxabs_unitmass): varifold
0.655/0.192/0.472/0.136 -> 0.646/0.258/0.496/0.307, currents 0.661/0.156/0.292/0.266 ->
0.663/0.210/0.287/0.289.  d(original_i, noisy_i) is below the median between different subjects
for 100/100 subjects (varifold 0.147 against 0.166, currents 0.123 against 0.143).

A side effect to declare: the sigmas are in units of the normalization, and the
maxabs mesh is about 1.6x larger than the area-normalized one (measured: ~21000 against
~8000 atoms at the same cell).  At equal sigma the kernel therefore looks at a finer physical
detail, and the measure costs 890 ms/pair on T4 instead of 122.  The two variants therefore do not
differ ONLY in the normalization; whoever wants the old one passes
``--normalize area``, and the matrices of that round are kept in
``experiments/runs/ws1_old_geom/areanorm_*``.

Resolution of the measure: no random subsampling
------------------------------------------------
phase0's ``mesh_measure`` randomly subsamples ``max_tris`` triangles with a seed, and the
first version of this script passed ``max_tris=4000`` with ``seed=index of the subject``.
Measured: the very same mesh with two different seeds is at distance **0.054** (original), 0.044
(remesh), 0.058 (down8k), 0.050 (noisy), 0.044 (up60k) from itself, against distances between
different subjects of the same order.  The subsampling noise was the signal.

Here random subsampling is **switched off** (phase0's ``max_tris`` set beyond the
number of triangles) and replaced by a deterministic per-mesh rule:

the measure (not the mesh) is **quantized on a cubic grid**: the triangles that
fall into the same cell become a single atom, with area the sum of the areas, centroid
the area-weighted mean and normal the renormalized weighted mean.  The total mass stays
identical, and the same mesh always gives the same result, so the self-distance is
exactly 0 (verified on all five topologies).

The grid is the SAME for all topologies, even for those already below the
atom cap: quantizing only some of them would put back into the measure precisely
the asymmetry between topologies that one wants to remove.

Decimating the MESH with ``mesh_ops.decimate_to`` would have been the idiom of the repo, but
it is not applicable here: the REMESH meshes are not edge-manifold (verified with
``igl.is_edge_manifold`` on original, noisy and remesh) and both ``igl.qslim`` and
``igl.decimate`` return an **empty** mesh on all three.  The quantization of the
measure does not have that constraint because it does not have to produce a surface: varifold and currents
see only the triple (centroid, normal, area).

The side of the cell is chosen ONCE per run as the maximum between two constraints (see
``calibrate_cell``): a quarter of the smallest sigma, i.e. four times finer
than the finest scale the kernel looks at, and the side that keeps the densest mesh below
``--max-atoms``.  The grid is anchored at the origin, which after normalization is the
centre of the mesh -- the mean of the vertices with ``maxabs``, the area-weighted barycentre
with ``area`` -- i.e. in both cases a point that does not move when the
topology changes.  So the number of atoms becomes a property of the SURFACE and not of the
tessellation, which is exactly the nuisance that the varifold should ignore.

Counts measured on the REMESH triangles (8 subjects): down8k 16000, remesh 32507,
crop 41637, original and noisy 46440, up60k 120129.  With the defaults (cell 0.0125 = sigma_min/4)
the atoms are, with ``--normalize maxabs``, 12848 / 19575 / 20987 / 22884 / 25498 for
down8k / remesh / original / noisy / up60k (medians over 12 subjects), and with
``--normalize area`` 6832 / 7859 / 8008 / 4159 / 8744.  In both cases almost
independent of the tessellation; with area ``noisy`` is the only outlier, and it is the
symptom of the problem described above.

That the quantization does not shift the distances is measured, not assumed (6 subjects, pairs
original->remesh and original->original, against the same measures with whole triangles):

    cell       atoms orig   max dev same-subj      max dev diff-subj      spearman diff-subj
    0.0070     20324        5.3%                   0.8%                   1.000
    0.0125     7992         8.1%                   0.7%                   1.000
    0.0250     2229         9.5%                   2.3%                   0.943

The distances between different subjects -- those on which the Spearman against D_GT is computed --
change by less than 1% and do not change order at all; at 0.0250 (cell = sigma_min/2) it
starts to show, and that is why the default is a quarter and not a half.

Device
------
At 20000 atoms per side the inner product is a sum over 4e8 pairs per sigma: measured,
16.5 s per pair on one core and 0.89 s on GPU (T4, block 4096, ``--normalize maxabs``),
i.e. on CPU it is not practicable.  ``--device cuda`` builds the measures on the GPU and uses ``geometric_kernel.py``,
which is the same blockwise formula of phase0 made device-agnostic and with the two kinds
computed in a single pass.  On GPU there is a single process (CUDA does not survive
``fork``); on CPU the pool stays.

  experiments/submit.sh baselines/geometric.sbatch
  experiments/run.sh experiments/baselines/geometric_matrix.py --device cuda --time-only 20
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
import geometric_kernel  # noqa: E402

sys.path.insert(0, str(common.REPO_ROOT / "v2_work" / "phase0"))

from measure_distances import (  # noqa: E402
    BLOCK,
    DEFAULT_SIGMAS,
    mesh_measure,
)

KINDS = geometric_kernel.KINDS
NORMALIZATIONS = ("area", "maxabs", "maxabs_unitmass")

# sqrt(total area) / maxabs on the 100 held-out original meshes: mean 1.8482 (median 1.8477,
# std 0.0495, from 1.731 to 1.986; 1.8612 on facebench_first100), experiments/scratch/
# ws1_unitmass_factor.py.  A length that is s in the area frame is
# s * SIGMA_AREA_TO_MAXABS in the maxabs frame.  It is a constant and is not recomputed per set, because otherwise
# the same metric name would have different sigmas on different sets.
SIGMA_AREA_TO_MAXABS = 1.8482

# State shared with the CPU workers via fork: the measures are built only once in the
# parent (quantizing 500 meshes once per worker would be wasted work).
_MEASURES: dict[tuple[str, str], dict] = {}
_KINDS: tuple[str, ...] = KINDS
_SIGMAS: tuple[float, ...] = DEFAULT_SIGMAS
_BLOCK: int = BLOCK


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out-root", type=Path, default=common.OUT_ROOT)
    p.add_argument("--kinds", type=str, default=",".join(KINDS))
    p.add_argument("--settings", type=str, default=",".join(common.SETTINGS))
    p.add_argument("--max-atoms", type=int, default=25000,
                   help="cap on the number of atoms of the quantized measure")
    p.add_argument("--cell-sigma-frac", type=float, default=0.25,
                   help="cell side as a fraction of the smallest sigma")
    p.add_argument("--normalize", type=str, default="maxabs", choices=NORMALIZATIONS,
                   help="maxabs = the Chamfer normalization, the default here; "
                        "area = the phase0 default; maxabs_unitmass = maxabs with mass 1, "
                        "see the docstring")
    p.add_argument("--sigmas", type=str, default="",
                   help="empty = those of phase0, carried over to the maxabs frame with "
                        "--normalize maxabs_unitmass")
    p.add_argument("--block", type=int, default=BLOCK)
    p.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    p.add_argument("--workers", type=int, default=8, help="only with --device cpu")
    p.add_argument("--chunk", type=int, default=128, help="pairs per task sent to the workers")
    p.add_argument("--subject-set", type=str, default="heldout", choices=common.SUBJECT_SETS,
                   help="heldout = split of the repo; facebench_first100 = the subjects of Table 2")
    p.add_argument("--max-subjects", type=int, default=0, help="0 = all; >0 for a quick test")
    p.add_argument("--topology-pairs", type=str, default="",
                   help="subset 'tA:tB,tA:tB' of the pairs of the setting, to split the job")
    p.add_argument("--self-test", action="store_true",
                   help="self-distance and comparison with the phase0 kernel, then exits")
    p.add_argument("--time-only", type=int, default=0,
                   help=">0: measures the cost on this number of pairs and exits")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def _cell_counts(centroids: np.ndarray, cell: float) -> np.ndarray:
    """Cell label of every triangle, on a grid anchored at the origin."""
    idx = np.floor(np.asarray(centroids, dtype=np.float64) / cell).astype(np.int64)
    idx -= idx.min(axis=0)
    span = idx.max(axis=0) + 1
    return idx[:, 0] * (span[1] * span[2]) + idx[:, 1] * span[2] + idx[:, 2]


def choose_cell_size(centroids: np.ndarray, target: int, steps: int = 48) -> float:
    """Cell side that brings the number of occupied cells close to ``target``.

    The occupied cells decrease as the side grows, so the bisection is well defined.
    """
    lo, hi = 1e-5, 1.0
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        occupied = len(np.unique(_cell_counts(centroids, mid)))
        if occupied > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def quantize_measure(measure: dict, cell: float) -> dict:
    """One atom per occupied cell: total mass unchanged, deterministic result."""
    c = measure["centroids"].numpy().astype(np.float64)
    n = measure["normals"].numpy().astype(np.float64)
    a = measure["areas"].numpy().astype(np.float64)

    _, inverse = np.unique(_cell_counts(c, cell), return_inverse=True)
    k = int(inverse.max()) + 1
    weights = np.bincount(inverse, weights=a, minlength=k)
    safe = np.maximum(weights, 1e-30)[:, None]
    centroids = np.stack([np.bincount(inverse, weights=a * c[:, d], minlength=k)
                          for d in range(3)], axis=1) / safe
    normals = np.stack([np.bincount(inverse, weights=a * n[:, d], minlength=k)
                        for d in range(3)], axis=1)
    norm = np.linalg.norm(normals, axis=1, keepdims=True)
    # A cell containing a fold has mean normal ~0: there the normal of the
    # largest-area triangle is kept, instead of amplifying the noise with the renormalization.
    degenerate = (norm[:, 0] < 1e-9 * weights)
    if degenerate.any():
        order = np.lexsort((a, inverse))
        largest = np.zeros(k, dtype=np.int64)
        largest[inverse[order]] = order
        normals[degenerate] = n[largest[degenerate]]
        norm = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(norm, 1e-30)

    import torch

    t = lambda x: torch.as_tensor(x, dtype=torch.float32)
    return {"centroids": t(centroids), "normals": t(normals), "areas": t(weights), "_cache": {}}


def to_device(measure: dict, device: str) -> dict:
    import torch

    dev = torch.device(device)
    return {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in measure.items()} | {"_cache": {}}


def metric_name(kind: str, normalize: str) -> str:
    """Name of the matrix on disk: area and maxabs stay ``kind`` as before."""
    return kind if normalize in ("area", "maxabs") else f"{kind}_{normalize}"


def default_sigmas(normalize: str) -> tuple[float, ...]:
    """The phase0 sigmas, carried over to the maxabs frame for ``maxabs_unitmass``."""
    if normalize == "maxabs_unitmass":
        return tuple(s * SIGMA_AREA_TO_MAXABS for s in DEFAULT_SIGMAS)
    return tuple(DEFAULT_SIGMAS)


def phase0_measure(src, max_tris: int, seed: int, normalize: str) -> dict:
    """phase0's ``mesh_measure``, plus the unit mass for ``maxabs_unitmass``.

    Position and scale are those of ``maxabs``; then the areas are divided by their sum.
    Dividing the areas touches neither centroids nor normals, so the geometry stays the one that
    Chamfer sees.
    """
    base = "maxabs" if normalize == "maxabs_unitmass" else normalize
    measure = mesh_measure(src, max_tris=max_tris, seed=seed, normalize=base)
    if normalize == "maxabs_unitmass":
        areas = measure["areas"].double()
        measure["areas"] = (areas / areas.sum()).float()
    return measure


def build_measure(subject: str, topology: str, normalize: str, device: str,
                  cell: float | None = None) -> dict:
    """Geometric measure of a mesh, without any random subsampling.

    ``mesh_measure`` is passed a ``max_tris`` larger than the number of triangles, so
    phase0's ``np.random.default_rng(seed).choice`` branch is never taken; the
    reduction, if needed, is done by ``quantize_measure`` on the already normalized measure.
    """
    V, F = common.load_verts_faces(subject, topology)
    measure = phase0_measure((V, F), max_tris=len(F) + 1, seed=0, normalize=normalize)
    if cell is not None:
        measure = quantize_measure(measure, cell)
    return to_device(measure, device)


def calibrate_cell(subjects, topologies, sigmas, args) -> float:
    """Cell side shared by ALL meshes: the maximum between two constraints.

    1. **Resolution**: the cell must be well below the smallest sigma, otherwise the
       quantization shows in the distance.  ``--cell-sigma-frac 0.25`` sets the cell to
       a quarter of ``min(sigmas)``, i.e. four times finer than the finest scale
       the kernel looks at: below that level the Gaussian no longer distinguishes anything.
    2. **Cost**: the inner product is O(N*M), so a cap
       ``--max-atoms`` on the number of atoms of the densest mesh is kept anyway.

    The LARGER side of the two is taken, i.e. the cheapest one that satisfies both.
    The same cell then holds for every topology: it is what makes the number of atoms a
    property of the surface and not of the tessellation.
    """
    counts = {t: len(common.load_verts_faces(subjects[0], t)[1]) for t in topologies}
    densest = max(counts, key=counts.get)
    measure = phase0_measure(common.mesh_path(subjects[0], densest),
                             max_tris=counts[densest] + 1, seed=0, normalize=args.normalize)
    centroids = measure["centroids"].numpy().astype(np.float64)
    by_cost = choose_cell_size(centroids, args.max_atoms)
    by_sigma = args.cell_sigma_frac * min(sigmas)
    cell = max(by_cost, by_sigma)
    print(f"[geom] cell side {cell:.6f} = max(cost {by_cost:.6f} for <= {args.max_atoms} "
          f"atoms on {subjects[0]}/{densest}, resolution {by_sigma:.6f} = "
          f"{args.cell_sigma_frac} x sigma_min {min(sigmas)})", flush=True)
    return cell


def build_all_measures(subjects, topologies, args, cell) -> None:
    """Fills ``_MEASURES`` in the parent: the CPU workers inherit it with fork."""
    t0 = time.time()
    for topology in topologies:
        for subject in subjects:
            _MEASURES[(subject, topology)] = build_measure(
                subject, topology, args.normalize, args.device, cell)
        sizes = [len(_MEASURES[(s, topology)]["areas"]) for s in subjects]
        print(f"[geom] measures {topology}: {len(subjects)} meshes, atoms "
              f"{min(sizes)}/{int(np.median(sizes))}/{max(sizes)} (min/med/max) "
              f"({time.time() - t0:.0f}s)", flush=True)


def _init_worker(kinds, sigmas, block) -> None:
    import torch

    torch.set_num_threads(1)  # the parallelism is over processes, not inside BLAS
    global _KINDS, _SIGMAS, _BLOCK
    _KINDS, _SIGMAS, _BLOCK = kinds, sigmas, block


def _run_chunk(task):
    """The distances of all kinds for a block of pairs: one pass of exponentials."""
    topology_a, topology_b, subjects_a, subjects_b = task
    return [geometric_kernel.distances(_MEASURES[(sa, topology_a)], _MEASURES[(sb, topology_b)],
                                       sigmas=_SIGMAS, kinds=_KINDS, block=_BLOCK)
            for sa, sb in zip(subjects_a, subjects_b)]


# --------------------------------------------------------------------- checks

def run_self_test(subjects, topologies, args, kinds, sigmas, cell) -> None:
    """Self-distance of the deterministic rule and deviation from the phase0 kernel."""
    from measure_distances import currents_distance, varifold_distance

    print("[self-test] self-distance with the deterministic rule (must be 0):", flush=True)
    for topology in topologies:
        m1 = build_measure(subjects[0], topology, args.normalize, args.device, cell)
        m2 = build_measure(subjects[0], topology, args.normalize, args.device, cell)
        d = geometric_kernel.distances(m1, m2, sigmas=sigmas, kinds=kinds, block=args.block)
        print(f"  {topology:10s} atoms={len(m1['areas']):6d} "
              f"mass={float(m1['areas'].double().sum()):.6f} " +
              " ".join(f"{k}={d[k]:.3e}" for k in kinds), flush=True)

    print("[self-test] self-distance of the OLD PROTOCOL (max_tris=4000, seed per mesh):",
          flush=True)
    for topology in topologies:
        path = common.mesh_path(subjects[0], topology)
        m1 = phase0_measure(path, max_tris=4000, seed=0, normalize=args.normalize)
        m2 = phase0_measure(path, max_tris=4000, seed=1, normalize=args.normalize)
        print(f"  {topology:10s} varifold={varifold_distance(m1, m2, sigmas=sigmas):.6f} "
              f"currents={currents_distance(m1, m2, sigmas=sigmas):.6f}", flush=True)

    print("[self-test] geometric_kernel against measure_distances (same measures, CPU):", flush=True)
    ref = {"varifold": varifold_distance, "currents": currents_distance}
    for topology in topologies[:2]:
        mA = build_measure(subjects[0], topology, args.normalize, "cpu", cell)
        mB = build_measure(subjects[1], topology, args.normalize, "cpu", cell)
        mine = geometric_kernel.distances(mA, mB, sigmas=sigmas, kinds=kinds, block=args.block)
        for kind in kinds:
            theirs = ref[kind](mA, mB, sigmas=sigmas, block=args.block)
            rel = abs(mine[kind] - theirs) / max(abs(theirs), 1e-30)
            print(f"  {topology:10s} {kind:9s} here {mine[kind]:.8f} phase0 {theirs:.8f} "
                  f"rel {rel:.2e}", flush=True)

    if {"original", "noisy"} <= set(topologies):
        run_same_vs_cross(subjects, args, kinds, sigmas, cell)


def run_same_vs_cross(subjects, args, kinds, sigmas, cell) -> None:
    """d(original_i, noisy_i) of the same subject against the median between different subjects.

    It is the check that the area normalization failed: if the same face with the noise
    is farther than the median of two different faces, the column with noisy cannot
    rank anything.  The different pairs are the i<j ones, the same as the matrices.
    """
    orig = [build_measure(s, "original", args.normalize, args.device, cell) for s in subjects]
    noisy = [build_measure(s, "noisy", args.normalize, args.device, cell) for s in subjects]
    pair_i, pair_j = common.subject_pair_indices(len(subjects))
    same = {k: [] for k in kinds}
    cross = {k: [] for k in kinds}
    for i in range(len(subjects)):
        d = geometric_kernel.distances(orig[i], noisy[i], sigmas=sigmas, kinds=kinds,
                                       block=args.block)
        for k in kinds:
            same[k].append(d[k])
    for i, j in zip(pair_i, pair_j):
        d = geometric_kernel.distances(orig[i], noisy[j], sigmas=sigmas, kinds=kinds,
                                       block=args.block)
        for k in kinds:
            cross[k].append(d[k])
    print(f"[self-test] original->noisy, {len(subjects)} same subjects against {len(pair_i)} "
          f"pairs of different subjects (normalize={args.normalize}):", flush=True)
    for k in kinds:
        s, c = np.asarray(same[k]), np.asarray(cross[k])
        median_cross = float(np.median(c))
        print(f"  {k:9s} same subject median {np.median(s):.6f} (max {s.max():.6f})  "
              f"different subjects median {median_cross:.6f}  "
              f"same < median different: {int((s < median_cross).sum())}/{len(s)}", flush=True)


def run_time_only(subjects, topology_pairs, args, kinds, sigmas, n_pairs: int) -> None:
    """Cost per pair on the first ``n_pairs`` pairs of the first topology pair."""
    pair_i, pair_j = common.subject_pair_indices(len(subjects))
    names = np.asarray(subjects)
    for topology_a, topology_b in topology_pairs[:2]:
        t0 = time.time()
        for k in range(n_pairs):
            geometric_kernel.distances(
                _MEASURES[(names[pair_i[k]], topology_a)],
                _MEASURES[(names[pair_j[k]], topology_b)],
                sigmas=sigmas, kinds=kinds, block=args.block)
        if args.device != "cpu":
            import torch
            torch.cuda.synchronize()
        seconds = time.time() - t0
        total = len(pair_i) * len(topology_pairs)
        print(f"[time] {topology_a}->{topology_b}: {n_pairs} pairs in {seconds:.1f}s "
              f"({seconds / n_pairs * 1000:.0f} ms/pair, self-inner already cached after the first) "
              f"-> {total} pairs x {seconds / n_pairs / 3600:.4f} h = "
              f"{total * seconds / n_pairs / 3600:.1f} h per set", flush=True)


# ----------------------------------------------------------------------------

def selected_topology_pairs(args) -> list[tuple[str, str]]:
    settings = [s.strip() for s in args.settings.split(",") if s.strip()]
    pairs = common.all_topology_pairs(settings)
    if not args.topology_pairs.strip():
        return pairs
    wanted = [tuple(p.split(":")) for p in args.topology_pairs.split(",") if p.strip()]
    unknown = [p for p in wanted if p not in pairs]
    if unknown:
        raise SystemExit(f"topology pairs outside the requested settings: {unknown}")
    return wanted


def main() -> None:
    import multiprocessing as mp

    args = parse_args()
    kinds = tuple(k.strip() for k in args.kinds.split(",") if k.strip())
    unknown = [k for k in kinds if k not in KINDS]
    if unknown:
        raise SystemExit(f"unknown kind: {unknown} (expected {list(KINDS)})")
    sigmas = (tuple(float(s) for s in args.sigmas.split(",") if s.strip())
              or default_sigmas(args.normalize))
    metrics = {kind: metric_name(kind, args.normalize) for kind in kinds}

    subjects = common.subject_set(args.subject_set)
    if args.max_subjects > 0:
        subjects = subjects[: args.max_subjects]
    n = len(subjects)
    pair_i, pair_j = common.subject_pair_indices(n)
    names = np.asarray(subjects)

    topology_pairs = selected_topology_pairs(args)
    topologies = sorted({t for pair in topology_pairs for t in pair})

    global _KINDS, _SIGMAS, _BLOCK
    _KINDS, _SIGMAS, _BLOCK = kinds, sigmas, args.block

    if args.self_test:
        run_self_test(subjects, topologies, args, kinds, sigmas,
                      calibrate_cell(subjects, topologies, sigmas, args))
        return

    todo = [
        (ta, tb) for ta, tb in topology_pairs
        if args.overwrite or not all(
            common.matrix_path(metrics[kind], ta, tb, args.out_root).exists() for kind in kinds)
    ]
    print(f"[geom] subjects={n} pairs/topology={len(pair_i)} topologies={topologies} "
          f"metrics={list(metrics.values())} to compute={len(todo)}/{len(topology_pairs)} "
          f"max_atoms={args.max_atoms} normalize={args.normalize} sigmas={sigmas} "
          f"device={args.device} workers={args.workers}", flush=True)
    if not todo and not args.time_only:
        print("[geom] nothing to do")
        return

    t0 = time.time()
    cell = calibrate_cell(subjects, topologies, sigmas, args)
    build_all_measures(subjects, topologies, args, cell)
    print(f"[geom] {len(_MEASURES)} measures ready in {time.time() - t0:.0f}s", flush=True)

    if args.time_only:
        run_time_only(subjects, topology_pairs, args, kinds, sigmas, args.time_only)
        return

    extra = ({"sigma_area_to_maxabs": SIGMA_AREA_TO_MAXABS}
             if args.normalize == "maxabs_unitmass" else {})

    def save(kind, topology_a, topology_b, values) -> None:
        D = common.empty_matrix(n)
        D[pair_i, pair_j] = values
        common.save_matrix(
            common.matrix_path(metrics[kind], topology_a, topology_b, args.out_root),
            D, subjects, metrics[kind], topology_a, topology_b,
            max_atoms=args.max_atoms, normalize=args.normalize, sigmas=np.asarray(sigmas),
            cell_size=float(cell),
            reduction="grid quantization, no random subsampling",
            **extra,
        )

    if args.device == "cpu" and args.workers > 1:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=args.workers, initializer=_init_worker,
                      initargs=(kinds, sigmas, args.block)) as pool:
            for topology_a, topology_b in todo:
                t1 = time.time()
                chunks = [
                    (topology_a, topology_b,
                     names[pair_i[start:start + args.chunk]].tolist(),
                     names[pair_j[start:start + args.chunk]].tolist())
                    for start in range(0, len(pair_i), args.chunk)
                ]
                blocks = [r for block in pool.map(_run_chunk, chunks) for r in block]
                for kind in kinds:
                    save(kind, topology_a, topology_b,
                         np.asarray([b[kind] for b in blocks], dtype=np.float64))
                print(f"[geom] {topology_a}->{topology_b}: {len(blocks)} pairs x {len(kinds)} "
                      f"kinds in {time.time() - t1:.0f}s", flush=True)
    else:
        for topology_a, topology_b in todo:
            t1 = time.time()
            values = {kind: np.empty(len(pair_i), dtype=np.float64) for kind in kinds}
            for k, (i, j) in enumerate(zip(pair_i, pair_j)):
                d = geometric_kernel.distances(
                    _MEASURES[(names[i], topology_a)], _MEASURES[(names[j], topology_b)],
                    sigmas=sigmas, kinds=kinds, block=args.block)
                for kind in kinds:
                    values[kind][k] = d[kind]
                if (k + 1) % 500 == 0:
                    rate = (k + 1) / max(time.time() - t1, 1e-9)
                    print(f"[geom] {topology_a}->{topology_b}: {k + 1}/{len(pair_i)} "
                          f"({rate:.1f} pairs/s)", flush=True)
            for kind in kinds:
                save(kind, topology_a, topology_b, values[kind])
            print(f"[geom] {topology_a}->{topology_b}: {len(pair_i)} pairs x {len(kinds)} "
                  f"kinds in {time.time() - t1:.0f}s", flush=True)

    print(f"[geom] done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

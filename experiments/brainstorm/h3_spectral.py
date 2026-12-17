#!/usr/bin/env python3
"""H3 (design notes (not included), brainstorm on the operators): spectra and HKS per operator variant.

For each BFM held-out subject and each of the 6 topologies it computes the first K_EIG eigenpairs
of the generalized problem L phi = lambda M phi in five variants:

    a  cotangent as in DiffusionNet  (pp3d.cotan_laplacian + pp3d.vertex_areas, raw coordinates)
    b  robust Laplacian              (robust_laplacian.mesh_laplacian, default mollify)
    c  like a, on meshes with total area 1 (Weyl)
    d  like b, on meshes with total area 1
    e  potential well at 0.55        (v2_work/potential/potential_operators.py, used as
                                      it is, alpha_mode global, common scale 127507)

The eigenpairs are not saved whole (they would be GB): the eigenvalues and phi^2 at the
sampling points are saved, which are enough to rebuild the HKS at any time in
``h3_table.py``.  The points are N_SAMPLES vertices of the ``original``, the same indices for
all subjects (the BFM originals share the connectivity, 23470 vertices: the index is
therefore already a semantic correspondence between subjects).  In every other topology the point is
the nearest vertex in the given frame, which is shared by all the topologies of the same
subject; ``valid`` marks the points whose distance is below VALID_EDGES median edge
lengths of the original, i.e. it excludes the part cut by the crop (the crop is an exact subset
of the vertices of the original, distance 0; down8k/noisy stay below 3 edges, probe
``_probe.py``).

The cost is per mesh, ~1 min per subject with the five variants: it is sharded by subjects.

    EXPERIMENTS_NV="" srun -p cpu -c 2 --mem=16G experiments/run.sh experiments/brainstorm/h3_spectral.py --shard 0/10
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.spatial import cKDTree

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR.parent / "baselines"))

import common  # noqa: E402

sys.path.insert(0, str(common.REPO_ROOT / "v2_work" / "potential"))

OUT_DIR = common.EXPERIMENTS_DIR / "runs" / "brainstorm" / "h3_parts"

# 64 non-trivial modes plus the constant one: the dispersion looks at lambda_1..lambda_64.
K_EIG = 65
N_SUBJECTS = 50
N_SAMPLES = 2000
SAMPLE_SEED = 0
VALID_EDGES = 3.0
EPS = 1e-8  # like compute_operators of diffusion_net

VARIANTS = ("a", "b", "c", "d", "e")

# Well: alpha of the knee of the sweep (design notes (not included), 2026-08-17 23:10) and common scale of the
# collection-wide calibration (design notes (not included), "common scale 127507"), raw coordinates like the
# arms pot_w55/m55 (shard_job_global.sh does not pass --area-normalize).
WELL_ALPHA = 0.55
WELL_SCALE = 127507.0


def mesh_area(V: np.ndarray, F: np.ndarray) -> float:
    tri = V[F]
    return float(0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]),
                                      axis=1).sum())


def unit_area(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Centre and scale to total area 1, like areanorm_operators / potential_operators."""
    return (V - V.mean(0)) / np.sqrt(mesh_area(V, F))


def eig_pairs(L, massvec: np.ndarray):
    """Same solver as diffusion_net.geometry.compute_operators (L + eps I, sigma = eps)."""
    L_eigsh = (L + sp.identity(L.shape[0]) * EPS).tocsc()
    M = sp.diags(massvec)
    for fail in range(5):
        try:
            evals, evecs = sla.eigsh(L_eigsh, k=K_EIG, M=M, sigma=EPS)
            break
        except Exception as exc:  # noqa: BLE001
            print(f"  eigsh failed ({exc}); adding eps", flush=True)
            L_eigsh = L_eigsh + sp.identity(L.shape[0]) * (EPS * 10 ** (fail + 1))
    else:
        raise ValueError("eigsh failed 5 times")
    order = np.argsort(evals)
    return np.clip(evals[order], 0.0, None), evecs[:, order]


def cotan_pairs(V, F):
    import potpourri3d as pp3d

    L = pp3d.cotan_laplacian(V, F, denom_eps=1e-10)
    m = pp3d.vertex_areas(V, F)
    m = m + EPS * np.mean(m)
    return eig_pairs(L, m)


def robust_pairs(V, F):
    import robust_laplacian

    L, M = robust_laplacian.mesh_laplacian(V, F)
    m = np.asarray(M.diagonal(), dtype=np.float64)
    m = m + EPS * np.mean(m)
    return eig_pairs(L, m)


def well_pairs(V, F):
    from potential_operators import potential_operators

    out = potential_operators(V, F.astype(np.int32), k_eig=K_EIG, alpha_mode="global",
                              alpha_global=WELL_ALPHA, scale_global=WELL_SCALE)
    evals, evecs, meta = out[3].numpy().astype(np.float64), out[4].numpy().astype(np.float64), out[7]
    return evals, evecs, meta["roi"]


def sample_indices() -> np.ndarray:
    n = 23470  # vertices of the BFM original, verified in main()
    return np.sort(np.random.default_rng(SAMPLE_SEED).choice(n, size=N_SAMPLES, replace=False))


def process_subject(subject: str, out_path: Path) -> None:
    Vo, Fo = common.load_verts_faces(subject, "original")
    if len(Vo) != 23470:
        raise ValueError(f"{subject}: original with {len(Vo)} vertices, expected 23470")
    idx_o = sample_indices()
    edge = float(np.median(np.linalg.norm(Vo[Fo[:, 0]] - Vo[Fo[:, 1]], axis=1)))
    P = Vo[idx_o]

    rec: dict[str, np.ndarray] = {"sample_idx": idx_o, "edge_median": np.array(edge)}
    for topo in common.TOPOLOGIES:
        t0 = time.time()
        V, F = common.load_verts_faces(subject, topo)
        dist, nn = cKDTree(V).query(P)
        rec[f"{topo}/valid"] = dist < VALID_EDGES * edge
        rec[f"{topo}/area"] = np.array(mesh_area(V, F))
        rec[f"{topo}/nverts"] = np.array(len(V))
        Vn = unit_area(V, F)
        for var in VARIANTS:
            if var == "a":
                evals, evecs = cotan_pairs(V, F)
            elif var == "b":
                evals, evecs = robust_pairs(V, F)
            elif var == "c":
                evals, evecs = cotan_pairs(Vn, F)
            elif var == "d":
                evals, evecs = robust_pairs(Vn, F)
            else:
                evals, evecs, roi = well_pairs(V, F)
                rec[f"{topo}/e/roi"] = np.asarray(roi, dtype=np.float32)[nn]
            rec[f"{topo}/{var}/evals"] = evals
            rec[f"{topo}/{var}/phi2"] = (evecs[nn] ** 2).astype(np.float32)
        print(f"  {subject} {topo:8s} nV={len(V):6d} valid={rec[f'{topo}/valid'].mean():.3f} "
              f"({time.time() - t0:.1f}s)", flush=True)

    tmp = out_path.with_name(f".{out_path.name}.tmp.npz")
    np.savez_compressed(tmp, **rec)
    tmp.replace(out_path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shard", default="0/1", help="i/n: this process takes the subjects i::n")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    subjects = common.subject_set("heldout")[:N_SUBJECTS]
    si, sn = (int(x) for x in args.shard.split("/"))
    mine = subjects[si::sn]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[h3] shard {si}/{sn}: {len(mine)} subjects out of {len(subjects)}", flush=True)
    t0 = time.time()
    for subject in mine:
        out_path = args.out_dir / f"{subject}.npz"
        if out_path.exists() and not args.overwrite:
            print(f"  {subject} already present, skipping", flush=True)
            continue
        process_subject(subject, out_path)
    print(f"[h3] done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

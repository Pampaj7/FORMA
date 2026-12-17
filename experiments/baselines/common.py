"""Paths, held-out split and I/O of the distance matrices for the extended baselines (WS1).

Each baseline produces, for each ORDERED pair of topologies (tA, tB), a 100x100
matrix ``D`` with ``D[i, j] = distance(subject i in topology tA, subject j in tB)``,
saved in an npz together with the subject names.  ``rank_from_matrix.py`` rereads those
matrices and computes Spearman/Pearson vs D_GT with the subject-level bootstrap CIs.

All metrics here are symmetric in the two arguments, so only the i<j part is filled
and used: the rest of the matrix stays NaN.  The union over all ordered pairs
of topologies covers both directions anyway, exactly like the pair tables of the
paper.

The 100 held-out subjects are NOT recomputed with the split: they are read from the pair tables already
used for Table 2 of the paper
(``paper_artifacts/bootstrap_ci/table1_pairlevel_exact/<tA>__to__<tB>/pair_metrics.csv``),
so the protocol is identical by construction and does not depend on the seed.
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = THIS_DIR.parent
REPO_ROOT = EXPERIMENTS_DIR.parent

PAIR_TABLE_ROOT = REPO_ROOT / "paper_artifacts" / "bootstrap_ci" / "table1_pairlevel_exact"
MESH_ROOT = Path(
    os.environ.get("FORMA_REMESH_NOOPS_DIR", REPO_ROOT / "datasets" / "REMESH" / "npz_data_topo_500")
)
GT_MATRIX = Path(
    os.environ.get(
        "FORMA_DIST_NPZ",
        REPO_ROOT
        / "face_embedding" / "gt_encdec" / "autoencoder" / "latent_analysis"
        / "gt_distance_matrix" / "normalized_matrix_distances.npz",
    )
)
OUT_ROOT = Path(os.environ.get("FORMA_BASELINES_OUT", EXPERIMENTS_DIR / "runs" / "baselines"))

TOPOLOGIES = ("crop", "down8k", "noisy", "original", "remesh", "up60k")
NOCROP_TOPOLOGIES = tuple(t for t in TOPOLOGIES if t != "crop")

# The four topologies that differ ONLY in how the surface is tessellated: same
# face, same coverage, no added noise.  The other two change the surface:
# ``noisy`` corrupts it, ``crop`` removes a piece of it.
TESSELLATION_TOPOLOGIES = ("original", "remesh", "down8k", "up60k")
PERTURBATION_TOPOLOGIES = ("noisy", "crop")

# The columns of the extended Table 2.  The first two are those of the paper
# (tab:alignment_effect); the other two split the second, because "cross-topology"
# puts two different things in it: changing the tessellation of the same surface and
# changing the surface.  The decomposition is EXACT -- 12 + 8 = 20 ordered pairs --
# because it lives in the same no-crop universe as the column it splits: ``crop`` enters
# none of the four, exactly as it does not enter ``nocrop_cross_topology``, and
# no matrix with crop exists in the two runs (see the README).  "perturbation" here therefore
# means "one of the two meshes is noisy".
SETTINGS = ("original_to_original", "nocrop_cross_topology",
            "tessellation_cross_topology", "perturbation_cross_topology")

# The 6 diagonal (same-topology) cells of Table 1 of the paper
# (tab:clean_xtopo_chamfer_latent_matrices): one setting per topology, because
# rank_from_matrix aggregates per setting and every diagonal cell is a row of its own.
# crop included, unlike nocrop_cross_topology.
SAME_TOPOLOGY_SETTINGS = tuple(f"same_{t}" for t in TOPOLOGIES)

# Views for the perceptual renders: frontal and +/-30 degrees of yaw.
VIEW_YAWS = (0.0, -30.0, 30.0)


def setting_topology_pairs(setting: str) -> list[tuple[str, str]]:
    """Ordered pairs of topologies that make up a column of Table 2."""
    if setting == "original_to_original":
        return [("original", "original")]
    if setting == "nocrop_cross_topology":
        return [(a, b) for a in NOCROP_TOPOLOGIES for b in NOCROP_TOPOLOGIES if a != b]
    if setting == "tessellation_cross_topology":
        return [(a, b) for a in TESSELLATION_TOPOLOGIES for b in TESSELLATION_TOPOLOGIES
                if a != b]
    if setting == "perturbation_cross_topology":
        return [(a, b) for a in NOCROP_TOPOLOGIES for b in NOCROP_TOPOLOGIES
                if a != b and (a in PERTURBATION_TOPOLOGIES or b in PERTURBATION_TOPOLOGIES)]
    if setting in SAME_TOPOLOGY_SETTINGS:
        topology = setting[len("same_"):]
        return [(topology, topology)]


    if setting == "crop_cross_topology":
        return [(a, b) for a in TOPOLOGIES for b in TOPOLOGIES
                if a != b and "crop" in (a, b)]
    if setting == "all_cross_topology":
        return [(a, b) for a in TOPOLOGIES for b in TOPOLOGIES if a != b]
    raise ValueError(f"unknown setting: {setting!r} "
                     f"(expected {SETTINGS}, {EXTRA_SETTINGS} or {SAME_TOPOLOGY_SETTINGS})")


# Two settings outside SETTINGS, which remain the defaults of all scripts: the matrices with
# crop exist only in the runs of experiments/outlineB/, and a default asking for them would make
# all the others fail (or warn).  ``crop_cross_topology`` are the 10 ordered pairs
# with crop on one side; ``all_cross_topology`` the 30 cross ordered pairs, i.e.
# the set on which the compression table of the paper is computed (148,500 rows).
EXTRA_SETTINGS = ("crop_cross_topology", "all_cross_topology")


def all_topology_pairs(settings=SETTINGS) -> list[tuple[str, str]]:
    """Union, without duplicates and in stable order, of the pairs of all settings."""
    out: list[tuple[str, str]] = []
    for setting in settings:
        for pair in setting_topology_pairs(setting):
            if pair not in out:
                out.append(pair)
    return out


SUBJECT_SETS = ("heldout", "facebench_first100", "ict_heldout", "flame_heldout")


def heldout_subjects() -> list[str]:
    """The 100 held-out subjects, read from the pair tables already used for the paper."""
    if not PAIR_TABLE_ROOT.is_dir():
        raise FileNotFoundError(
            f"pair tables of the paper not found in {PAIR_TABLE_ROOT}: without them it is not "
            "possible to reproduce the held-out split used by Table 1."
        )
    subjects: set[str] = set()
    for pair_dir in sorted(PAIR_TABLE_ROOT.iterdir()):
        csv_path = pair_dir / "pair_metrics.csv"
        if not csv_path.exists():
            continue
        with open(csv_path, newline="") as fh:
            for row in csv.DictReader(fh):
                subjects.add(row["subject_a"])
                subjects.add(row["subject_b"])
    if not subjects:
        raise RuntimeError(f"no readable pair_metrics.csv under {PAIR_TABLE_ROOT}")
    return sorted(subjects)


def facebench_first100_subjects(n: int = 100) -> list[str]:
    """The first n subjects in alphabetical order, i.e. those used by Table 2.

    ``faceBench/latentVSpipeline/run_facebench_remesh.py`` builds the list with
    ``sorted(...)[:max_subjects]``, without going through the split: they are therefore id0000..id0099,
    which share only 21 subjects with the held-out split.  It serves to reproduce the
    published 0.729; for the new numbers ``heldout`` is used.
    """
    subjects = sorted(p.stem.split("_GTready_")[0] for p in MESH_ROOT.glob("*_GTready_original.npz"))
    if not subjects:
        raise FileNotFoundError(f"no *_GTready_original.npz mesh in {MESH_ROOT}")
    return subjects[:n] if n > 0 else subjects


def ict_heldout_subjects() -> list[str]:
    """The 100 ICT subjects that evaluate the cross-3DMM evals (``experiments/ict/``).

    Same chain as ``ict_zeroshot_rank.sbatch``: pool = the 500 ICT held-out identities
    of the view ``datasets/ICT/eval_view_heldout``, then ``rebuild_subject_split``
    (imported, not rewritten) with ``--max_subjects 500 --eval_fraction 0.2`` and the seed of
    ``FORMA_EVAL_SEED`` (default 1234).  Meshes and D_GT are not the BFM ones: they must be given with
    ``FORMA_REMESH_NOOPS_DIR`` and ``FORMA_DIST_NPZ``, and if ``MESH_ROOT`` does not contain ICT meshes
    it exits here instead of evaluating ICT subjects against the wrong GT.
    """
    sys.path.insert(0, str(REPO_ROOT / "face_embedding" / "gt_encdec" / "remeshing" / "intrinsic"))
    from robustness.data_utils import rebuild_subject_split  # noqa: E402

    pool = sorted({p.name.split("_GTready_")[0] for p in MESH_ROOT.glob("*_GTready_*.npz")})
    if not pool or not all(len(s) == 7 and s.startswith("id1") for s in pool):
        raise FileNotFoundError(
            f"{MESH_ROOT} is not the ICT view (expected id1NNNN_GTready_*.npz): export "
            "FORMA_REMESH_NOOPS_DIR=datasets/ICT/eval_view_heldout and "
            "FORMA_DIST_NPZ=datasets/ICT/train_ready/gt_matrix.npz"
        )
    seed = int(os.environ.get("FORMA_EVAL_SEED", "1234"))
    _, eval_subjects = rebuild_subject_split(pool, eval_fraction=0.2, seed=seed, max_subjects=500)
    return eval_subjects


def flame_heldout_subjects() -> list[str]:
    """The FLAME subjects of the WS-FLAME zero-shot (``experiments/flame/flame_zeroshot.sbatch``).

    Same chain as ``ict_heldout_subjects``: pool = all the identities of the FLAME view
    (``FORMA_FLAME_MESH_DIR``, geometry only, id1000.. with the offset of ``make_train_ready.py``), then
    ``rebuild_subject_split`` with ``max_subjects=500``, ``eval_fraction=0.2`` and the seed of
    ``FORMA_EVAL_SEED``.  No model has seen FLAME, so the split only serves to give
    the model evals and the baselines the same selection.  Meshes and D_GT must be given
    with ``FORMA_REMESH_NOOPS_DIR`` and ``FORMA_DIST_NPZ`` (``experiments/flame/flame_baselines.sbatch`` does it).
    """
    sys.path.insert(0, str(REPO_ROOT / "face_embedding" / "gt_encdec" / "remeshing" / "intrinsic"))
    from robustness.data_utils import rebuild_subject_split  # noqa: E402

    pool = sorted({p.name.split("_GTready_")[0] for p in MESH_ROOT.glob("*_GTready_*.npz")})
    if not pool or not all(len(s) == 6 and s.startswith("id") and 1000 <= int(s[2:]) < 10000
                           for s in pool):
        raise FileNotFoundError(
            f"{MESH_ROOT} is not the FLAME view (expected id1000..id9999_GTready_*.npz): export "
            "FORMA_REMESH_NOOPS_DIR=$FORMA_FLAME_MESH_DIR and FORMA_DIST_NPZ=$FORMA_FLAME_DIST_NPZ"
        )
    seed = int(os.environ.get("FORMA_EVAL_SEED", "1234"))
    _, eval_subjects = rebuild_subject_split(pool, eval_fraction=0.2, seed=seed, max_subjects=500)
    return eval_subjects


def subject_set(name: str = "heldout") -> list[str]:
    if name == "heldout":
        return heldout_subjects()
    if name == "facebench_first100":
        return facebench_first100_subjects()
    if name == "ict_heldout":
        return ict_heldout_subjects()
    if name == "flame_heldout":
        return flame_heldout_subjects()
    raise ValueError(f"unknown subject set: {name!r} (expected {SUBJECT_SETS})")


def mesh_name(subject: str, topology: str) -> str:
    return f"{subject}_GTready_{topology}"


def mesh_path(subject: str, topology: str) -> Path:
    return MESH_ROOT / f"{mesh_name(subject, topology)}.npz"


def load_verts_faces(subject: str, topology: str):
    """Raw vertices/faces from the mesh-only npz (keys V/F or verts/faces)."""
    with np.load(mesh_path(subject, topology)) as data:
        keys = ("V", "F") if "V" in data else ("verts", "faces")
        return np.asarray(data[keys[0]], np.float64), np.asarray(data[keys[1]], np.int64)


def maxabs_normalize(V: np.ndarray) -> np.ndarray:
    """Centre on the mean of the vertices, scale on the maximum absolute value.

    It is the geometric normalization of ``dataset_gtready``, i.e. the one with which the repo
    measures Chamfer.  It lives here and not inside a single script because both
    ``chamfer_matrix.py`` and ``render_cache.py`` use it: if the two diverged, the perceptual
    and the geometric distances would no longer look at the same mesh.
    """
    Vc = np.asarray(V, dtype=np.float64)
    Vc = Vc - Vc.mean(axis=0, keepdims=True)
    scale = float(np.max(np.abs(Vc)))
    return Vc / scale if scale > 1e-6 else Vc * 0.0


def subject_pair_indices(n_subjects: int) -> tuple[np.ndarray, np.ndarray]:
    """Indices (i, j) with i<j: the same 4950 unordered pairs of the pair tables."""
    i, j = np.triu_indices(n_subjects, k=1)
    return i.astype(np.int64), j.astype(np.int64)


def load_gt_submatrix(subjects: list[str]) -> np.ndarray:
    """D_GT sub-matrix (len(subjects) x len(subjects)) with the normalization of the repo."""
    sys.path.insert(0, str(REPO_ROOT / "face_embedding" / "gt_encdec" / "remeshing" / "intrinsic"))
    from intrinsic_utils import SUBJECT_RE_ANY, load_gt_distance_matrix  # noqa: E402

    # SUBJECT_RE_ANY like posthoc_runner: the 4-digit default truncates the 5-digit ICT ids
    # (id14501 -> id1450) and 10 subjects would end up on the same row.  On the BFM ids
    # (id0000..id4998) the two regexes give the same names.
    D, name_to_idx = load_gt_distance_matrix(str(GT_MATRIX), subject_re=SUBJECT_RE_ANY)
    missing = [s for s in subjects if s not in name_to_idx]
    if missing:
        raise KeyError(f"subjects missing from the GT matrix: {missing[:5]} ({len(missing)} in total)")
    idx = np.asarray([name_to_idx[s] for s in subjects], dtype=np.int64)
    return np.asarray(D, dtype=np.float64)[np.ix_(idx, idx)]


# ------------------------------------------------------------------ matrices on disk

def matrix_path(metric: str, topology_a: str, topology_b: str, out_root: Path = None) -> Path:
    root = OUT_ROOT if out_root is None else out_root
    return root / "matrices" / metric / f"{topology_a}__to__{topology_b}.npz"


def save_matrix(path: Path, D: np.ndarray, subjects: list[str], metric: str,
                topology_a: str, topology_b: str, **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        D=np.asarray(D, dtype=np.float64),
        subjects=np.asarray(subjects, dtype="U16"),
        metric=metric,
        topology_a=topology_a,
        topology_b=topology_b,
        **extra,
    )


def load_matrix(path: Path) -> tuple[np.ndarray, list[str], str, str, str]:
    with np.load(path, allow_pickle=False) as z:
        D = np.asarray(z["D"], dtype=np.float64)
        subjects = [str(s) for s in z["subjects"]]
        metric = str(z["metric"])
        topology_a = str(z["topology_a"])
        topology_b = str(z["topology_b"])
    if D.shape != (len(subjects), len(subjects)):
        raise ValueError(f"{path}: D {D.shape} inconsistent with {len(subjects)} subjects")
    return D, subjects, metric, topology_a, topology_b


def empty_matrix(n: int) -> np.ndarray:
    """NaN matrix to be filled only in the i<j part."""
    return np.full((n, n), np.nan, dtype=np.float64)

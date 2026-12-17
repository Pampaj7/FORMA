"""Paths, protocol pairs and csv I/O for WS3a on Multiface.

The twin of ``experiments/baselines/common.py``, but for a protocol on PAIRS instead of a
matrix: on REMESH the baselines fill a 100x100 and compare it with D_GT, here there
is no D_GT and the only distances needed are those of the 8000 pairs of
``pairs_protocol.json`` (2000 per class).  A full matrix would be 2848^2 = 8.1
million cells per topology, i.e. 250 times the useful work.

Each metric writes one csv per pair of topologies, in
``experiments/runs/multiface_ws3a/<metric>_<topoA>_<topoB>.csv``, with one row per pair:
class, same/different label, subjects, segments, frames, mesh names, distance.
The row contains the subjects because the bootstrap of the analysis resamples the 13 SUBJECTS,
not the pairs (the pairs are not independent: each subject appears in thousands).

Next to the csv there is a ``.json`` sidecar with the run parameters (variant of the
metric, number of sampled points, sigma, views, checkpoint...): they are not in the csv
because they would be the same string 8000 times.

Which pairs of topologies are computed is decided by ``FORMA_WS3A_PAIRS`` (``clean``, the
historical default, or ``hard``): see ``TOPOLOGY_PAIRS`` below.
"""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = THIS_DIR.parent
REPO_ROOT = EXPERIMENTS_DIR.parent

PREP_DIR = Path(os.environ.get("FORMA_MF_PREP_DIR", REPO_ROOT / "datasets" / "Multiface" / "prep"))
PROTOCOL_PATH = Path(os.environ.get("FORMA_MF_PROTOCOL", THIS_DIR / "pairs_protocol.json"))
MANIFEST_PATH = Path(os.environ.get("FORMA_MF_MANIFEST", PREP_DIR / "manifest.csv"))
OUT_ROOT = Path(os.environ.get("FORMA_WS3A_OUT", EXPERIMENTS_DIR / "runs" / "multiface_ws3a"))

# Operator convention for the latent branch.  The v1 checkpoint was trained
# on the STANDARD operators (see experiments/multiface/multiface_ops.sbatch), hence the default
# is `_withops`; `_withops_areanorm` is needed only when evaluating an areanorm model.
OPS_SUFFIX = os.environ.get("FORMA_MF_OPS_SUFFIX", "_withops")

# The four configurations required by WS3a: two in dense correspondence (tracked is the
# tracked topology common to all subjects), one without correspondence but with the same
# topology (remesh->remesh), one cross-topology (tracked->remesh), one decimated (down).
CLEAN_TOPOLOGY_PAIRS = (
    ("tracked", "tracked"),
    ("remesh", "remesh"),
    ("tracked", "remesh"),
    ("down", "down"),
)

# The five HARD configurations, with the three variants mirroring the REMESH perturbations
# (`crop`, `noisy`, `up` of prepare_multiface.py).  On the clean set the protocol is saturated
# (AUC ~ 1 for all metrics except the varifold), because the three topologies are
# gentle: complete, clean scans at comparable resolution.  Here instead
# tracked->crop and remesh->crop have partial overlap (~70% of the face on one
# side only), tracked->noisy is dirty geometry with identical topology, down->up is a
# 1:5.5 resolution jump, and crop->crop is the cut on both sides.
# `tracked->tracked` is here too, and it is not a repetition of the clean round: it is the
# reference of the delta, and must be recomputed INSIDE this protocol because the protocol has
# changed (renders normalized per mesh, varifold/currents without subsampling).
# Comparing a new AUC with an old one would measure the correction, not the perturbation.
HARD_TOPOLOGY_PAIRS = (
    ("tracked", "tracked"),
    ("tracked", "crop"),
    ("remesh", "crop"),
    ("tracked", "noisy"),
    ("down", "up"),
    ("crop", "crop"),
)

# Which of the two sets all the scripts of the WS3a branch use.  It is an environment variable
# and not an argument because the choice must hold jointly for renders, metrics and analysis:
# the csv files are distinguished by name (`<metric>_<topoA>_<topoB>.csv`).  The two sets do NOT
# share the out dir: the `hard` round normalizes the renders per mesh and does not subsample the
# triangles, hence its renders and its embeddings are not those of the `clean` round and
# must be kept separate (`FORMA_WS3A_OUT=.../multiface_ws3a_hard`).
PAIR_SETS = {"clean": CLEAN_TOPOLOGY_PAIRS, "hard": HARD_TOPOLOGY_PAIRS}
PAIR_SET = os.environ.get("FORMA_WS3A_PAIRS", "clean")
if PAIR_SET not in PAIR_SETS:
    raise SystemExit(f"FORMA_WS3A_PAIRS={PAIR_SET!r} unknown (expected {sorted(PAIR_SETS)})")
TOPOLOGY_PAIRS = PAIR_SETS[PAIR_SET]

# `bbox_proxy` is not a shape metric but the control row: it is at the bottom because it is
# read after the others.  See `ws3a_geometric.py`.  `latent_joint` is the joint
# BFM+ICT model of WS2 (`ws3a_latent.py --metric latent_joint` with
# `FORMA_MF_OPS_SUFFIX=_withops_areanorm`, the convention of its training).  The seed of the
# analysis bootstrap depends only on the comparison, hence one more row does not change the others.
METRICS = ("chamfer", "rigid_icp", "varifold", "currents",
           "lpips", "arcface", "clip", "dinov2", "latent_v1", "latent_joint", "bbox_proxy")

# Stable order of the classes: it is the order in which the pairs end up in the csv.
CLASSES = (
    "a_same_subject_same_expression",
    "b_same_subject_diff_expression",
    "c_diff_subject_same_expression",
    "d_diff_subject_diff_expression",
)

CSV_FIELDS = (
    "pair_index", "pair_class", "label",
    "subject_a", "subject_b", "segment_a", "segment_b", "frame_a", "frame_b",
    "name_a", "name_b", "distance",
)


@dataclass(frozen=True)
class PairRecord:
    """A protocol pair, already resolved against the manifest."""

    pair_index: int
    pair_class: str
    label: str
    name_a: str
    name_b: str
    subject_a: str
    subject_b: str
    segment_a: str
    segment_b: str
    frame_a: str
    frame_b: str


def load_protocol(path: Path = None) -> dict:
    with open(PROTOCOL_PATH if path is None else path, encoding="utf-8") as fh:
        return json.load(fh)


def load_manifest(path: Path = None, topology: str = "tracked") -> dict[str, tuple[str, str, str]]:
    """(subject, segment, frame) per mesh name.  The topologies all have the same names."""
    out: dict[str, tuple[str, str, str]] = {}
    with open(MANIFEST_PATH if path is None else path, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["topology"] != topology:
                continue
            out[row["name"]] = (row["subject"], row["segment"], row["frame"])
    if not out:
        raise RuntimeError(f"no row with topology={topology!r} in {MANIFEST_PATH}")
    return out


def load_pairs(max_pairs_per_class: int = 0, protocol: dict = None) -> list[PairRecord]:
    """The protocol pairs in the order a, b, c, d.

    ``max_pairs_per_class > 0`` thins each class at a constant step: it is needed only for the
    speed tests (50 per class = the 200 pairs used to estimate ``--time``), not
    for the real numbers.  At a constant step and not with the first N because the sampling of the
    protocol is round-robin over the groups: the first 50 of class (a) all belong to the
    same subject, and on those any metric separates perfectly.
    """
    protocol = load_protocol() if protocol is None else protocol
    manifest = load_manifest()
    records: list[PairRecord] = []
    for pair_class in CLASSES:
        block = protocol["classes"][pair_class]
        pairs = block["pairs"]
        if 0 < max_pairs_per_class < len(pairs):
            pairs = pairs[:: len(pairs) // max_pairs_per_class][:max_pairs_per_class]
        for name_a, name_b in pairs:
            subject_a, segment_a, frame_a = manifest[name_a]
            subject_b, segment_b, frame_b = manifest[name_b]
            records.append(PairRecord(
                pair_index=len(records), pair_class=pair_class, label=block["label"],
                name_a=name_a, name_b=name_b,
                subject_a=subject_a, subject_b=subject_b,
                segment_a=segment_a, segment_b=segment_b,
                frame_a=frame_a, frame_b=frame_b,
            ))
    return records


def topology_names(records: list[PairRecord], topology_pairs=TOPOLOGY_PAIRS) -> dict[str, list[str]]:
    """For each topology used, the names that must be loaded from that folder.

    With tracked->remesh only the left side is needed as tracked and only the right one as
    remesh; but tracked->tracked uses both sides, hence in practice tracked wants them
    all.  The exact count is kept because with a truncated protocol (the tests) the
    difference is large.
    """
    out: dict[str, set[str]] = {}
    for topology_a, topology_b in topology_pairs:
        out.setdefault(topology_a, set()).update(rec.name_a for rec in records)
        out.setdefault(topology_b, set()).update(rec.name_b for rec in records)
    return {topology: sorted(names) for topology, names in sorted(out.items())}


def mesh_path(topology: str, name: str) -> Path:
    """mesh-only npz, keys V/F."""
    return PREP_DIR / topology / f"{name}.npz"


def ops_dir(topology: str) -> Path:
    """Folder with the DiffusionNet operators, in the GTReadyDatasetNPZ format."""
    return PREP_DIR / f"{topology}{OPS_SUFFIX}"


def csv_path(metric: str, topology_a: str, topology_b: str, out_root: Path = None) -> Path:
    root = OUT_ROOT if out_root is None else out_root
    return root / f"{metric}_{topology_a}_{topology_b}.csv"


def write_distances(path: Path, records: list[PairRecord], values, metric: str,
                    topology_a: str, topology_b: str, seconds: float = None, **params) -> None:
    """csv of the distances plus the json sidecar with the run parameters."""
    if len(values) != len(records):
        raise ValueError(f"{len(values)} distances for {len(records)} pairs")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_FIELDS)
        for rec, value in zip(records, values):
            writer.writerow([
                rec.pair_index, rec.pair_class, rec.label,
                rec.subject_a, rec.subject_b, rec.segment_a, rec.segment_b,
                rec.frame_a, rec.frame_b, rec.name_a, rec.name_b,
                f"{float(value):.10g}",
            ])
    meta = {"metric": metric, "topology_a": topology_a, "topology_b": topology_b,
            "n_pairs": len(records), "protocol": str(PROTOCOL_PATH), "params": params}
    if seconds is not None:
        meta["seconds"] = float(seconds)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


def read_distances(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))

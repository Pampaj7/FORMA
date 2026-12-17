"""Paths, names and csv I/O for WS3b: the three reconstruction methods against Multiface.

The twin of ``experiments/multiface/ws3a_common.py``, but here the comparison is not between two meshes
of the dataset: it is between a RECONSTRUCTION from an image and the tracked mesh of the same frame.
An element of WS3b is hence a quadruple

    <subject>__<segment>__<frame>__<camera>

and its ground truth is ``<subject>__<segment>__<frame>`` in
``datasets/Multiface/prep/tracked``, i.e. three elements (the three frontal cameras) have the
same GT.  The names of the reconstructed meshes are the same as the elements, because the three
runners (``tddfa_v2_run.py`` and co.) name the output as the stem of the input
image: the images are therefore exposed as already-named symlinks
(``ws3b_stage_images.py``), instead of renaming afterwards.

Stdlib only: this module also runs on the frontend, which has no numpy.

The three conventions that hold for the whole work package
----------------------------------------------------------
**Handedness of the reference frame.**  The three methods return image space
(x to the right, y DOWN, z depth, see ``common.COORD_SYSTEM``), which with respect to the
Multiface head frame (x to the right, y up, z forward) is reflected.  A similarity
contains no reflections, hence before any alignment y must be negated.  It is not
a protocol choice but a unit conversion.  Verified on 30 reconstructions per
method (job <job>), NoW-style median error against the cropped GT, mesh as it comes out of the
method -> mesh with negated y: 3DDFA_V2 3.57 -> 1.27 mm, SynergyNet 4.09 -> 1.57 mm, PRNet
3.56 -> 1.40 mm.  It is needed by all three, hence also by PRNet, which does not come from the same
family as the other two.  The factor is 2.5-2.8x and not an order of magnitude because a
face is almost symmetric with respect to the sagittal plane: the reflected mesh is still a
face, and ICP gets close to it.

**Face region.**  The tracked Multiface patch reaches the back of the head and the base of the neck
(median bbox 190x341x227 mm), which no single-image method reconstructs.  As
in NoW a 95 mm sphere around the nose tip is cropped; the nose tip is the
vertex of maximum z on the MEAN mesh of the 2848 tracked ones, hence a fixed index, equal
for all subjects and all frames (the tracked topology is in dense correspondence).

On the reconstruction side the metric scale is not observable from a single photo, hence the
radius is expressed in **eye apertures**: origin at landmark 30 (nose tip), unit
the distance between landmarks 36 and 45 (the exocanthia).  The correct radius is then
``95 mm / GT ex-ex``, with the GT ex-ex measured on the landmarks estimated by
``ws3b_landmarks.py`` -- so the crop of the reconstruction and that of the GT are the
same anatomical region.  The first version used 90 mm, the adult mean of Farkas,
instead of the measured value: with the true scale estimated by ICP the crop came out 90.7 mm
(3DDFA_V2), 91.6 (SynergyNet), 91.0 (PRNet) against the 95 of the GT, i.e. the two supports did not
coincide and the raw Chamfer paid for a ring of surface present on one side and
not on the other.

**Who is compared with whom.**  ``gt_face`` (the cropped GT) is on one side in all three
criteria.  On the other: the WHOLE reconstruction for the NoW-style criterion (the distance
goes from the GT points to the reconstructed surface, and extra surface does not disturb,
exactly as in the NoW protocol), the CROPPED reconstruction for the raw Chamfer and
for the latent, where the maxabs normalization and the support of the mesh matter.
"""

from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = THIS_DIR.parent
REPO_ROOT = EXPERIMENTS_DIR.parent

MF_FULL = Path(os.environ.get("FORMA_MF_FULL_DIR", REPO_ROOT / "datasets" / "Multiface" / "full"))
MF_PREP = Path(os.environ.get("FORMA_MF_PREP_DIR", REPO_ROOT / "datasets" / "Multiface" / "prep"))
OUT_ROOT = Path(os.environ.get("FORMA_WS3B_OUT", EXPERIMENTS_DIR / "runs" / "multiface_ws3b"))

METHODS = ("3ddfa_v2", "synergynet", "prnet")

# The criteria of the work package, in the order in which they appear in the summary.
#
# ``sim_icp_p2s_median`` used to be called ``now_median``, and it was a wrong name: the
# NoW protocol estimates the similarity from SEVEN landmarks and does no ICP, while here the
# similarity comes from 30 ICP iterations on the whole surface.  They are two different
# criteria -- ICP can compensate a shape error by rotating and rescaling, the landmarks cannot
# -- and now both are present, but not with the same weight.  ``now_median``, the true NoW, is
# DIAGNOSTIC and stays out of the ranking: the 7 landmarks on the GT do not exist in
# Multiface and the estimated ones have 5-7 mm of dispersion against a signal of 1.2-1.6 mm
# (see the note in ws3b_analysis.py).  The aligned reference criterion is hence
# ``sim_icp_p2s_median``, with the name that says what it does.
CRITERIA = ("sim_icp_p2s_median", "chamfer_raw", "latent_v1")
DIAGNOSTIC_CRITERIA = ("now_median",)

# Radius of the NoW crop, in millimetres: NoW crops the scan at 95 mm from the center of the
# face before measuring the scan->prediction distance.
FACE_RADIUS_MM = 95.0

# The 68 iBUG landmarks, 0-based indices: 30 = nose tip, 36/45 = outer eye corners.
LMK_NOSE_TIP = 30
LMK_EYE_OUTER = (36, 45)

# The 7 points of the NoW protocol, as indices into the 68 iBUG that the three methods return.
# ex = exocanthion (outer corner), en = endocanthion (inner corner), prn = pronasale,
# ch = cheilion (mouth corner).  "_r"/"_l" are right/left IN THE IMAGE.
LMK7_NAMES = ("ex_r", "en_r", "en_l", "ex_l", "prn", "ch_r", "ch_l")
LMK7_IBUG = (36, 39, 42, 45, 30, 48, 54)

# <multiface-capture>  ->  <multiface-capture>   (as prepare_multiface.py)
CAPTURE_RE = re.compile(r"^m--\d+--\d+--(?P<subject>[^-]+)--GHS$")

MANIFEST_FIELDS = ("name", "subject", "segment", "frame", "camera", "version",
                   "capture", "image", "gt_name")

# Columns of the per-reconstruction csv (one element per row) and per-pair csv (the identity AUC).
ITEM_FIELDS = ("name", "subject", "segment", "frame", "camera")
PAIR_FIELDS = ("pair_index", "pair_class", "label",
               "subject_a", "subject_b", "segment_a", "segment_b", "frame_a", "frame_b",
               "name_a", "name_b", "distance")


@dataclass(frozen=True)
class Item:
    """A reconstruction: an image, hence a subject/segment/frame/camera quadruple."""

    name: str
    subject: str
    segment: str
    frame: str
    camera: str
    version: str
    capture: str
    image: str
    gt_name: str


def subject_of(capture: str) -> str:
    m = CAPTURE_RE.match(capture)
    if m is None:
        raise ValueError(f"unexpected capture name: {capture}")
    return m.group("subject")


def version_of(segments) -> str:
    """v1 = the 10 Mugsy subjects with segments `E0xx_*`, v2 = the 3 with `EXP_*`."""
    segments = list(segments)
    if all(s.startswith("EXP_") for s in segments):
        return "v2"
    if all(re.match(r"^E\d{3}_", s) for s in segments):
        return "v1"
    raise ValueError(f"segments neither v1 nor v2: {sorted(segments)[:3]}")


def item_name(subject: str, segment: str, frame: str, camera: str) -> str:
    return f"{subject}__{segment}__{frame}__{camera}"


def gt_name_of(subject: str, segment: str, frame: str) -> str:
    return f"{subject}__{segment}__{frame}"


def manifest_path(out_root: Path = None) -> Path:
    return (OUT_ROOT if out_root is None else out_root) / "manifest.csv"


def auc_manifest_path(out_root: Path = None) -> Path:
    """Manifest reduced to ONE camera per subject, input to make_pairs_protocol.py.

    The identity AUC compares reconstructions with each other: if several cameras of the same
    frame entered the protocol, the class "same subject same expression" would
    fill up with pairs that are the same instant seen by two lenses, i.e. the easiest
    case there is.  The first camera in order is kept, one per subject.
    """
    return (OUT_ROOT if out_root is None else out_root) / "auc_manifest.csv"


def protocol_path(out_root: Path = None) -> Path:
    return (OUT_ROOT if out_root is None else out_root) / "pairs_protocol.json"


def images_dir(out_root: Path = None) -> Path:
    return (OUT_ROOT if out_root is None else out_root) / "images"


def recon_dir(method: str, out_root: Path = None) -> Path:
    """Meshes as they come out of the method: fixed topology of the method, image pixels."""
    return (OUT_ROOT if out_root is None else out_root) / "recon" / method


def recon_face_dir(method: str, out_root: Path = None) -> Path:
    """Meshes cropped to the face region and decimated to the resolution of ``gt_face``."""
    return (OUT_ROOT if out_root is None else out_root) / "recon_face" / method


def recon_face_ops_dir(method: str, out_root: Path = None, ops_suffix: str = "_withops") -> Path:
    return (OUT_ROOT if out_root is None else out_root) / f"recon_face{ops_suffix}" / method


def recon_face_gtclip_dir(method: str, out_root: Path = None) -> Path:
    """``recon_face`` restricted to the GT patch of ``chamfer_gtclip_mm`` (ws3b_gtclip_meshes.py)."""
    return (OUT_ROOT if out_root is None else out_root) / "recon_face_gtclip" / method


def recon_face_gtclip_ops_dir(method: str, out_root: Path = None,
                              ops_suffix: str = "_withops") -> Path:
    return (OUT_ROOT if out_root is None else out_root) / f"recon_face_gtclip{ops_suffix}" / method


def gt_face_dir(out_root: Path = None) -> Path:
    """Tracked GT cropped at 95 mm from the nose tip: fixed and shared topology."""
    return (OUT_ROOT if out_root is None else out_root) / "gt_face"


def gt_face_ops_dir(out_root: Path = None, ops_suffix: str = "_withops") -> Path:
    return (OUT_ROOT if out_root is None else out_root) / f"gt_face{ops_suffix}"


def gt_mesh_path(gt_name: str) -> Path:
    return MF_PREP / "tracked" / f"{gt_name}.npz"


def face_region_path(out_root: Path = None) -> Path:
    """Indices of the face crop on the tracked topology, plus its statistics."""
    return (OUT_ROOT if out_root is None else out_root) / "face_region.json"


def landmarks_path(out_root: Path = None) -> Path:
    """The 7 NoW landmarks on the tracked topology: vertex indices plus checks.

    They are estimated by ``ws3b_landmarks.py``; they are read by ``ws3b_prepare_meshes.py`` (for the radius
    of the crop) and ``ws3b_geometric.py`` (for the true NoW criterion).
    """
    return (OUT_ROOT if out_root is None else out_root) / "gt_landmarks.json"


def gt_csv_path(method: str, out_root: Path = None) -> Path:
    """Criteria against the GT, one row per reconstruction."""
    return (OUT_ROOT if out_root is None else out_root) / f"gt_metrics_{method}.csv"


def gt_latent_csv_path(method: str, out_root: Path = None, metric: str = "latent_v1") -> Path:
    """The v1 keeps the historical name ``gt_latent_<method>.csv``; another model goes into
    ``gt_<metric>_<method>.csv``, so the v1 csv files are never rewritten."""
    root = OUT_ROOT if out_root is None else out_root
    return root / (f"gt_latent_{method}.csv" if metric == "latent_v1" else f"gt_{metric}_{method}.csv")


def gt_latent_gtclip_csv_path(method: str, out_root: Path = None, metric: str = "latent_v1") -> Path:
    """The latent with the reconstruction cropped to the GT patch: separate csv, so
    ``gt_latent_<method>.csv`` remains that of the original run."""
    root = OUT_ROOT if out_root is None else out_root
    return root / (f"gt_latent_gtclip_{method}.csv" if metric == "latent_v1"
                   else f"gt_{metric}_gtclip_{method}.csv")


def gtclip_mesh_csv_path(method: str, out_root: Path = None) -> Path:
    """Checks of the crop to the GT patch, one row per reconstruction."""
    return (OUT_ROOT if out_root is None else out_root) / f"gtclip_meshes_{method}.csv"


def pair_csv_path(metric: str, method: str, out_root: Path = None) -> Path:
    """Distances between reconstructions, for the same/different subject AUC."""
    return (OUT_ROOT if out_root is None else out_root) / f"pairs_{metric}_{method}.csv"


# ------------------------------------------------------------------------- manifest

def write_manifest(path: Path, items: list[Item]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for it in items:
            writer.writerow({k: getattr(it, k) for k in MANIFEST_FIELDS})


def load_manifest(path: Path = None) -> list[Item]:
    path = manifest_path() if path is None else path
    if not path.is_file():
        raise SystemExit(f"manifest missing: {path}\n"
                         f"  Create it with: python3 experiments/recon/ws3b_stage_images.py")
    with open(path, newline="") as fh:
        return [Item(**{k: row[k] for k in MANIFEST_FIELDS}) for row in csv.DictReader(fh)]


def write_auc_manifest(path: Path, items: list[Item]) -> list[Item]:
    """The manifest with one camera per subject, in the format read by make_pairs_protocol.py.

    That module wants the columns name/subject/segment/frame/version/topology and filters on
    ``topology``; here the column is always "recon" because there is only one topology.
    """
    cameras: dict[str, str] = {}
    for it in items:
        if it.camera < cameras.get(it.subject, "~"):
            cameras[it.subject] = it.camera
    kept = [it for it in items if it.camera == cameras[it.subject]]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(("name", "subject", "segment", "frame", "version", "topology"))
        for it in kept:
            writer.writerow((it.name, it.subject, it.segment, it.frame, it.version, "recon"))
    return kept


# ------------------------------------------------------------------------- pairs

@dataclass(frozen=True)
class PairRecord:
    """A pair of RECONSTRUCTIONS of the identity protocol."""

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


# Same order and same names as experiments/multiface/ws3a_common.py: the two AUC tables
# (real scans in WS3a, reconstructions here) must be readable side by side.
CLASSES = (
    "a_same_subject_same_expression",
    "b_same_subject_diff_expression",
    "c_diff_subject_same_expression",
    "d_diff_subject_diff_expression",
)


def load_pairs(protocol: dict = None, path: Path = None) -> list[PairRecord]:
    if protocol is None:
        with open(protocol_path() if path is None else path, encoding="utf-8") as fh:
            protocol = json.load(fh)
    by_name = {it.name: it for it in load_manifest()}
    records: list[PairRecord] = []
    for pair_class in CLASSES:
        block = protocol["classes"][pair_class]
        for name_a, name_b in block["pairs"]:
            a, b = by_name[name_a], by_name[name_b]
            records.append(PairRecord(
                pair_index=len(records), pair_class=pair_class, label=block["label"],
                name_a=name_a, name_b=name_b,
                subject_a=a.subject, subject_b=b.subject,
                segment_a=a.segment, segment_b=b.segment,
                frame_a=a.frame, frame_b=b.frame,
            ))
    return records


# ------------------------------------------------------------------------- csv

def write_rows(path: Path, fields, rows: list[dict], **params) -> None:
    """csv plus json sidecar with the run parameters, as in ws3a_common.write_distances."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _fmt(row.get(k, "")) for k in fields})
    path.with_suffix(".json").write_text(
        json.dumps({"n_rows": len(rows), "params": params}, indent=2, default=str),
        encoding="utf-8")


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _fmt(value):
    return f"{value:.10g}" if isinstance(value, float) else value

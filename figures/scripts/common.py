"""Paths, reading of the evidence CSVs with the line number, number formatting for LaTeX.

Standard library only: the tables can also be generated on the frontend (python3 without numpy). The figures
(make_figures.py, make_teaser.py) import this module inside the container.

Every number that ends up in the paper carries its source ``file:line`` (line 1 = header of the CSV), relative to the
repo root: the generated tables write it in a comment next to each row, the figures in a file
``<figure>.sources.txt`` next to the PDF.

Unified matrix (``experiments/runs/evidence/full_matrix/``, produced by another work package): until it exists, every cell
that depends on it comes out as ``\\todo{matrice}`` (tables) or with the FALLBACK / PLACEHOLDER stamp (figures). The expected
schema is in ``FULL_MATRIX_SCHEMA``; if the files exist but the schema is different the script stops with an error,
instead of guessing.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EV = REPO / "experiments" / "runs" / "evidence"
FM = EV / "full_matrix"
PAPER = REPO / "figures"
TABLES = PAPER / "tables"
FIGS = PAPER / "output"

# Domains of the main table: (key in the CSVs, group without crop, label in the paper).
DOMAINS = [
    ("hifi3d", "nocrop_cross", "HIFI3D"),
    ("facescape", "nocrop_cross", "FaceScape"),
    ("faceverse", "mesh_pair_nocrop", "FaceVerse"),
    ("faceverse_neutral", "mesh_pair_nocrop", "FaceVerse neutral"),
    ("famos", "scan gallery -> scan", "FaMoS"),
]
GROUP = {d: g for d, g, _ in DOMAINS}

# Expected schema of the CSVs of the unified matrix. Minimum columns; other columns are allowed.
FULL_MATRIX_SCHEMA = {
    # one row per (domain, group, gt, method): Spearman with CI on rows and replicates common to all methods
    "spearman.csv": ["domain", "group", "gt", "method", "point", "ci_low", "ci_high", "n_rows", "seed"],
    # paired differences method - reference on the same rows and replicates
    "paired.csv": ["domain", "group", "gt", "method", "ref", "delta", "ci_low", "ci_high"],
    # Spearman per perturbation (pairs involving that discretization)
    "perturbation.csv": ["domain", "gt", "method", "perturbation", "point", "ci_low", "ci_high"],
}


def rel(path: Path) -> str:
    return str(Path(path).resolve().relative_to(REPO))


def read_csv(path: Path) -> list[tuple[int, dict]]:
    """Rows of the CSV as (line number in the file, dictionary); line 1 is the header."""
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        return [(i, r) for i, r in enumerate(rd, 2)]


def find(rows: list[tuple[int, dict]], **kw) -> tuple[int, dict] | None:
    """The only row that matches all the key = value pairs; None if none, error if more than one."""
    hits = [(i, r) for i, r in rows if all(r.get(k) == v for k, v in kw.items())]
    if len(hits) > 1:
        raise SystemExit(f"more than one row for {kw}: {[i for i, _ in hits]}")
    return hits[0] if hits else None


def full_matrix(name: str) -> list[tuple[int, dict]] | None:
    """A CSV of the unified matrix, if it exists; None otherwise. Schema different from the expected one: error."""
    p = FM / name
    if not p.is_file():
        return None
    rows = read_csv(p)
    need = FULL_MATRIX_SCHEMA[name]
    have = set(rows[0][1]) if rows else set()
    missing = [c for c in need if c not in have]
    if missing:
        raise SystemExit(f"{rel(p)}: schema differs from the expected one, missing {missing}. Adapt common.FULL_MATRIX_SCHEMA "
                         f"and the readers in make_tables.py / make_figures.py, do not guess.")
    return rows


def json_line(path: Path, key: str, after: tuple[str, ...] = ()) -> tuple[int, float]:
    """(line, value) of the first line ``"key": value`` of the JSON, after the lines that contain, in order, the
    strings of ``after`` (e.g. ``('"gt": {', '"hifi3d": {')``)."""
    lines = Path(path).read_text().splitlines()
    start = 0
    for a in after:
        start = next(i for i in range(start, len(lines)) if a in lines[i])
    for i in range(start, len(lines)):
        s = lines[i].strip()
        if s.startswith(f'"{key}"'):
            return i + 1, float(s.split(":", 1)[1].strip().rstrip(","))
    raise SystemExit(f"{rel(path)}: key {key} not found after {after}")


def num(x: float, signed: bool = False) -> str:
    """Three decimals, typographic minus sign; ``signed`` puts + in front of positives (differences)."""
    s = f"{x:+.3f}" if signed else f"{x:.3f}"
    return s.replace("-", "$-$")


def ci_cell(point: float, lo: float, hi: float, signed: bool = False) -> str:
    """Cell ``\\ci{point}{low}{high}`` (macro defined in the preamble of the paper)."""
    return f"\\ci{{{num(point, signed)}}}{{{num(lo, signed)}}}{{{num(hi, signed)}}}"


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"wrote {rel(path)}")


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())

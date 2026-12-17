"""Common parts of the supplementary figures (POST HOC, descriptive): reading of the tables of the .tex for the asserts,
saving PDF (Type 42 fonts, empty metadata) + PNG at 600 dpi, file of the sources, CSV of the drawn values.

The figures read the numbers from the evidence files; the .tex (``TEX``, read only; not included in this archive) serves only to check that the numbers
drawn are those of the table, at 3 decimals. Style: ``figures/scripts/style.py`` (STIX, 7 pt), FORMA in blue
as fig_pareto_v3.
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

THIS = Path(__file__).resolve().parent
SCRIPTS = next(p / "figures/scripts" for p in THIS.parents if (p / "figures/scripts/common.py").is_file())
sys.path.insert(0, str(SCRIPTS))
import style  # noqa: E402,F401
from common import EV, FIGS, PAPER, rel  # noqa: E402,F401

TEX = PAPER / "main_paper_20261118.tex"
BLUE = "#367DBD"            # FORMA, as fig_pareto_v3
DARK = "0.2"                # all the other methods
META = dict(pdf={"Creator": None, "Producer": None, "CreationDate": None}, png={"Software": None})
TRIPLE = re.compile(r"\\(?:ci|pd)\{([^}]*)\}\{([^}]*)\}\{([^}]*)\}")
VALUES = THIS / "values"    # committed copy of the CSVs of the drawn values (paper/ is not in git)
VALUE_COLS = ("metodo", "group", "stima", "lo", "hi", "unità", "fonte")


def tex_rows(label: str, ncol: int = 1) -> dict:
    """Rows of the table ``label`` of the .tex: label (the first ``ncol`` cells joined by " & ") -> (line of the file,
    remaining cells). The rows ``\\quad ...`` take as key (label of the row above, own label)."""
    lines = TEX.read_text().splitlines()
    i = next(k for k, s in enumerate(lines) if f"\\label{{{label}}}" in s)
    out, prev = {}, None
    for k in range(i + 1, len(lines)):
        s = lines[k].strip()
        if s.startswith("\\end{tabular"):
            break
        if "&" not in s or s.startswith("\\multicolumn") or "\\\\" not in s:
            continue
        cells = [c.strip() for c in s.split("\\\\")[0].split("&")]
        lab = " & ".join(cells[:ncol])
        if lab.startswith("\\quad"):
            key = (prev, lab)
        else:
            key = prev = lab
        if key in out:
            raise SystemExit(f"{rel(TEX)}: repeated label in {label}: {key}")
        out[key] = (k + 1, cells[ncol:])
    if not out:
        raise SystemExit(f"{rel(TEX)}: no row in {label}")
    return out


def triple(cell: str) -> tuple[str, str, str]:
    """The three strings of ``\\ci{}{}{}`` or ``\\pd{}{}{}``, with the typographic minus removed."""
    m = TRIPLE.search(cell)
    if m is None:
        raise SystemExit(f"cell without \\ci/\\pd: {cell}")
    return tuple(g.replace("$-$", "-") for g in m.groups())


def check(name: str, values: tuple, cell: str, signed: bool = False) -> None:
    """Assert: drawn (point, low, high) == cell of the .tex at 3 decimals."""
    got = tuple(f"{v:+.3f}" if signed else f"{v:.3f}" for v in values)
    want = triple(cell)
    assert got == want, f"{name}: evidence {got} != table {want}"


def write_values(out: Path, rows: list[tuple]) -> None:
    """``<out>.values.csv`` next to the figure and the copy in ``fig_supp/values/``: one row per drawn value
    (``VALUE_COLS``; lo / hi empty if without interval), aggregates only."""
    for p in (Path(f"{out}.values.csv"), VALUES / f"{Path(out).name}.values.csv"):
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(VALUE_COLS)
            w.writerows(rows)
    print(f"written {rel(Path(f'{out}.values.csv'))} and the copy in {rel(VALUES)} ({len(rows)} rows)")


def save(fig, name: str, sources: list[str], values: list[tuple] | None = None) -> None:
    """``figures/output/<name>.pdf`` (vector, Type 42, empty metadata), ``.png`` at 600 dpi, ``.sources.txt`` and, with
    ``values``, ``.values.csv`` (``write_values``)."""
    out = FIGS / name
    fig.savefig(f"{out}.pdf", metadata=META["pdf"])
    fig.savefig(f"{out}.png", dpi=600, metadata=META["png"])
    plt.close(fig)
    Path(f"{out}.sources.txt").write_text("\n".join(sources) + "\n")
    w, h = fig.get_size_inches()
    print(f"written {rel(Path(f'{out}.pdf'))} ({w:.3f} x {h:.3f} in), .png 600 dpi, .sources.txt")
    if values is not None:
        write_values(out, values)

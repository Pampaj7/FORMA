#!/usr/bin/env python3
"""supp:tab:famos_zs (raw FaMoS without expression calibration): rows of FORMA-DGCNN-Open, seed 1234 in the
table, seed 2345 in the caption. POST HOC, descriptive (request of the authors of 5/11/2026, gapfill item 2).

    experiments/run.sh -u experiments/runs/evidence/posthoc/gapfill/famos_zs/gz.py        (gz.sbatch: CPU node)

Everything from ``experiments/point_variants/dgcnn/open_famos_id.py``, NOT modified: ``evaluate`` (d_F c = 1, d_F cal. and d_P with
``fact_paired.distances``; metrics ``ei`` and per-subject bootstrap ``ei.N_BOOT`` / ``ei.BOOT_SEED``, the replicates of the
existing rows), which stops if FORMA-Open does not reproduce ``massive_eval/famos_id/metrics.csv``. Latents already on disk
(``dgcnn_open/famos_id/dgcnnopen_s<seed>.npz``, gallery check ok): ``ofi.OUT`` points to a working folder
in ``$TMPDIR`` with only links to the latents, so the outputs of the original job are not touched.

Order: (0) printed cells of FORMA-Open (both blocks) redone and compared as strings with the draft; if they do not
match, no new rows. (1) DGCNN-Open s1234 / s2345; check against ``dgcnn_open/famos_id/size_s1234_s2345.csv``.
Outputs here: ``results.json``, ``rows.tex`` (row of the block c = 1, then that of the block calibrated c).
"""

from __future__ import annotations

import csv
import os
import shutil
import sys
from pathlib import Path

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[5]
sys.path.insert(0, str(REPO / "experiments/point_variants/dgcnn"))
import open_famos_id as ofi  # noqa: E402  (read only)

ei, ae = ofi.ei, ofi.ae
SEEDS = (1234, 2345)
SRC = ae.OPEN_BASE / "famos_id"
OLD = SRC / f"size_{ae.seeds_tag(SEEDS)}.csv"
# columns of the table: (metric, with / without size)
COLS = [(m, s) for m in ("rank1", "mAP", "EER", "AUC") for s in ("con", "senza")]  # data keys, kept as they are: con is with size, senza is without size
READ = (("c=1", "c{=}1"), ("c cal.", "calibrated c"))
# printed rows of FORMA-Open (draft main.tex, supp:tab:famos_zs: block c = 1, then calibrated c)
PRINTED = {"c=1": "FORMA-Open & \\ci{0.867}{0.800}{0.920} & \\ci{0.867}{0.800}{0.920} & \\ci{0.669}{0.585}{0.745} & "
                  "\\ci{0.647}{0.560}{0.726} & \\ci{0.237}{0.182}{0.287} & \\ci{0.241}{0.190}{0.292} & "
                  "\\ci{0.832}{0.782}{0.880} & \\ci{0.828}{0.777}{0.878} \\\\",
           "c cal.": "FORMA-Open & \\ci{0.887}{0.840}{0.933} & \\ci{0.867}{0.800}{0.920} & \\ci{0.692}{0.610}{0.771} & "
                     "\\ci{0.647}{0.560}{0.726} & \\ci{0.222}{0.172}{0.274} & \\ci{0.241}{0.190}{0.292} & "
                     "\\ci{0.860}{0.806}{0.909} & \\ci{0.828}{0.777}{0.878} \\\\"}
TOL = 1e-12


def read(path: Path) -> dict:
    with open(path, newline="") as fh:
        return {(r["modello"], r["lettura_d_F"], r["metrica"]): r for r in csv.DictReader(fh)}


def line(label: str, R: dict, m: str, rd: str) -> str:
    return label + " & " + " & ".join("\\ci{%.3f}{%.3f}{%.3f}" % tuple(float(R[(m, rd, met)][s + x]) for x in ("", "_lo", "_hi"))
                                     for met, s in COLS) + " \\\\"


def main() -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("only in Slurm (real data)")
    work = Path(os.environ.get("TMPDIR", "/tmp")) / f"gz_{os.environ['SLURM_JOB_ID']}"
    work.mkdir(parents=True, exist_ok=True)
    for s in SEEDS:                                        # links only: the latents stay where they are
        for f in (f"embed_{ae.column(s, True)}.json", f"{ae.column(s, True)}.npz"):
            (work / f).unlink(missing_ok=True)
            (work / f).symlink_to(SRC / f)
    ofi.OUT = work
    ofi.evaluate(list(SEEDS))                              # SystemExit if FORMA-Open does not reproduce the published metrics
    st = ae.seeds_tag(SEEDS)
    shutil.copy(work / f"controls_{st}.json", THIS / f"controls_{st}.json")
    R = read(work / f"size_{st}.csv")
    rep = {rd: {"stampata": PRINTED[rd], "rifatta": line("FORMA-Open", R, ofi.REF, rd)} for rd, _ in READ}
    for v in rep.values():
        v["uguale"] = v["stampata"] == v["rifatta"]
    ok_rep = all(v["uguale"] for v in rep.values())
    print(f"[gz] reproduction FORMA-Open (printed cells): ok={ok_rep}", flush=True)
    if not ok_rep:
        ei.atomic_json(THIS / "results.json", {"reproduction": rep, **ei.stamp()})
        raise SystemExit("FORMA-Open not reproduced: no new rows")
    old = read(OLD)
    num = [p + x for p in ("con", "senza") for x in ("", "_lo", "_hi")] + ["delta", "ic_lo", "ic_hi"]  # data keys, kept as they are: con is with size, senza is without size
    old_d = max(abs(float(R[k][x]) - float(old[k][x])) for k in R for x in num)
    rows = [{**{k: r[k] for k in ("modello", "lettura_d_F", "c", "metrica")}, **{x: float(r[x]) for x in num}}
            for r in R.values()]
    m1 = ae.column(1234, True)
    tex = [line("FORMA-DGCNN-Open", R, m1, rd) for rd, _ in READ]
    m2 = ae.column(2345, True)
    seed2 = {rd: {met: "%.3f / %.3f" % (float(R[(m2, rd, met)]["con"]), float(R[(m2, rd, met)]["senza"]))  # data keys, kept as they are: con is with size, senza is without size
                  for met, _ in COLS[::2]} for rd, _ in READ}
    ei.atomic_json(THIS / "results.json", {
        "note": "POST HOC, descriptive. supp:tab:famos_zs, FORMA-DGCNN-Open; con = with the size kept (d_F), senza = with the size removed (d_P)",
        "reproduction": rep, "uguale_a_dgcnn_open_size_csv": {"fonte": str(OLD.relative_to(REPO)), "max_abs": old_d,
                                                                 "ok": old_d <= TOL},
        "seme_2345_kept_removed": seed2, "righe": rows, **ei.stamp()})
    (THIS / "rows.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(tex), flush=True)
    print(f"[gz] seed 2345 (kept / removed): {seed2}; against {OLD.name}: max_abs {old_d:.1e}", flush=True)
    if old_d > TOL:
        raise SystemExit(f"DGCNN-Open different from {OLD}")


if __name__ == "__main__":
    main()

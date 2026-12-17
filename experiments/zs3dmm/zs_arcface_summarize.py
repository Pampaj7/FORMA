#!/usr/bin/env python3
"""Identity recognition of ArcFace on geometry-only renders, with the measures of zs_expr_summarize.py.

    experiments/run.sh experiments/zs3dmm/zs_arcface_summarize.py --domain fv_expr \\
        --runs experiments/runs/ws_faceverse_expr/data_736f96956a --view-dir datasets/FACEVERSE_ZS/expr_view/npz \\
        --joint-stage experiments/runs/ws_faceverse_expr/data_736f96956a/joint_flip_topology/zs_zeroshot \\
        --reference-csv experiments/runs/ws_faceverse_expr/recognition.csv
    (zs_arcface_summarize.sbatch)

Protocol: ``experiments/runs/arcface_render_zs/protocol.md``, declared before the renders and copied at the
top of the summary. All the computation comes from ``zs_expr_summarize.py``, imported and not rewritten:
``Index``, ``retrieval_queries``, ``verification_pairs``, ``recognition_values`` (via
``_recog_task``), ``bootstrap_counts`` with the SAME seed (``stable_seed(seed, "expr_recognition")``),
``facebench_distances``, ``region_distances``, ``model_distances``. The rows of the baselines and of the
joint model must hence coincide with those of ``--reference-csv`` (the ``recognition.csv`` of the
existing summary): this is the check, reported at the bottom.

ArcFace distances, as in ws3a_perceptual.py: embedding per view (already L2), mean over the chosen views,
renormalization, 1 - cosine. Rows: shaded and normal map (if present), 3 views and 1 view
(yaw 0). Reference: shaded, 3 views.

Writes ``<summary-dir>/<domain>/recognition{,_paired}.csv`` and ``<summary-dir>/results_<domain>.md``,
then recomposes ``<summary-dir>/summary.md`` = protocol.md + the results_*.md present + judgement.md
(if present).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import zs_expr_summarize as zes  # noqa: E402
from zs_stage import TOPOLOGIES, select_subjects  # noqa: E402

base = zes.base
MODES = {"shaded": "shaded", "normals": "normal map"}
VIEWS = {"3v": (0.0, -30.0, 30.0), "1v": (0.0,)}
REFERENCE = "arcface_shaded_3v"
# Paired comparisons of the primary (fixed in the protocol) and of the ablations.
PRIMARY_BASELINES = ("nicp_p2tri", "rigid_icp_chamfer", "chamfer", "joint@bfm")
ABLATIONS = (("arcface_shaded_3v", "arcface_shaded_1v"), ("arcface_normals_3v", "arcface_shaded_3v"),
             ("arcface_normals_1v", "arcface_shaded_1v"), ("arcface_normals_3v", "arcface_normals_1v"))
DOMAIN_LABEL = {"fv_expr": "FaceVerse v2 with random expressions", "hifi3d": "HIFI3D, neutral (without expressions)"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain", choices=sorted(DOMAIN_LABEL), required=True)
    p.add_argument("--runs", type=Path, required=True, help="data_<fp> of the domain (faceBench baselines)")
    p.add_argument("--view-dir", type=Path, required=True, help="<view>/npz, for the subjects")
    p.add_argument("--arcface-root", type=Path, default=None, help="default <summary-dir>/<domain>")
    p.add_argument("--joint-stage", type=Path, default=None, help="stage with embeddings.npz of the joint model (BFM)")
    p.add_argument("--reference-csv", type=Path, default=None, help="existing recognition.csv, for the check")
    p.add_argument("--summary-dir", type=Path, default=Path("experiments/runs/arcface_render_zs"))
    p.add_argument("--n-bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=1234, help="Seed of the resampling (the same as the existing summary)")
    p.add_argument("--eval-seed", type=int, default=1234, help="FORMA_EVAL_SEED: choice of the subjects")
    return p.parse_args()


def arcface_distances(path: Path, idx: zes.Index, yaws) -> np.ndarray:
    """1 - cosine of the mean over the views ``yaws`` of the per-view embeddings, renormalized."""
    z = np.load(path)
    keys = list(zip([str(s) for s in z["subjects"]], [str(t) for t in z["topologies"]]))
    if sorted(keys) != sorted(idx.keys):
        raise SystemExit(f"{path}: embeddings of meshes differing from the expected ones")
    # The job that wrote them was oom-killed (<job>): every per-view embedding must be there, L2.
    norms = np.linalg.norm(z["E"].astype(np.float64), axis=2)
    if not np.isfinite(norms).all() or np.abs(norms - 1).max() > 1e-3:
        raise SystemExit(f"{path}: non-finite or non-normalized embeddings (|norm - 1| max {np.abs(norms - 1).max():.2e})")
    cols = [list(z["yaws"].astype(float)).index(float(y)) for y in yaws]
    E = z["E"].astype(np.float64)[:, cols].mean(axis=1)
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
    Z = np.zeros((len(idx.keys), E.shape[1]))
    for k, row in zip(keys, E):
        Z[idx.pos[k]] = row
    return 1.0 - Z @ Z.T


def label(name: str) -> str:
    if name.startswith("arcface_"):
        _, mode, views = name.split("_")
        return f"ArcFace, {MODES[mode]}, {views[0]} view{'s' if views == '3v' else ''}" + \
            (" (reference)" if name == REFERENCE else "")
    if name == "joint@bfm":
        return "BFM+ICT, BFM convention"
    return zes.BL_LABEL.get(name, name)


def calibration_md(root: Path) -> list[str]:
    path = root / "shaded" / "renders" / "arcface_align.json"
    data = json.loads(path.read_text())
    det = data["detector"]
    lines = [f"Fixed crop recalibrated on these renders (`{path}`): detector on {det['total']['n']} renders, "
             f"failed on {det['total']['n_failed']}. Per topology (failed/renders): "
             + ", ".join(f"{t} {v['n_failed']}/{v['n']}" for t, v in sorted(det.items()) if t != "total") + ".",
             "Median landmarks per view (5 points, px out of 512) and maximum IQR across the 5 points:"]
    for key, v in sorted(data["views"].items()):
        lines.append(f"- yaw {key}: {v['n_detected']} detections, IQR max {np.max(v['kps_iqr_px']):.1f} px, "
                     f"kps {np.round(v['kps_median'], 1).tolist()}")
    cam = json.loads((root / "shaded" / "renders" / "camera.json").read_text())
    lines.append(f"Single camera: base_rotation `{cam['base_rotation']}`, center "
                 f"{np.round(cam['center'], 4).tolist()}, scale {cam['scale']:.4f}, on {cam['n_meshes']} meshes.")
    return lines


def main() -> None:
    args = parse_args()
    root = args.arcface_root or args.summary_dir / args.domain
    subjects = select_subjects(args.view_dir, args.eval_seed)
    idx = zes.Index(subjects)
    print(f"[arcface-sum] {args.domain}: {len(subjects)} subjects (first {subjects[:3]})", flush=True)

    D = {}
    for mode in MODES:
        path = root / mode / "arcface_views.npz"
        if not path.exists():
            print(f"[arcface-sum] WARNING: {path} missing, rows {mode} skipped", flush=True)
            continue
        for tag, yaws in VIEWS.items():
            D[f"arcface_{mode}_{tag}"] = arcface_distances(path, idx, yaws)
    if REFERENCE not in D:
        raise SystemExit(f"reference row {REFERENCE} missing")
    if args.joint_stage is not None and (args.joint_stage / "embeddings.npz").exists():
        D["joint@bfm"] = zes.model_distances(args.joint_stage, idx)
        staged = json.loads((args.joint_stage.parent / "subjects.json").read_text())
        if sorted(staged["subjects"]) != subjects:
            raise SystemExit("joint model: zs_stage evaluated different subjects")
    else:
        print(f"[arcface-sum] WARNING: embeddings of the joint model missing ({args.joint_stage})", flush=True)
    bl_root = args.runs / "baselines"
    for m in zes.BL_FACEBENCH:
        try:
            D[m] = zes.facebench_distances(bl_root, m, idx)
        except FileNotFoundError as exc:
            print(f"[arcface-sum] WARNING: faceBench {m} incomplete ({exc}), row skipped", flush=True)
    if (bl_root / "region_chamfer.npz").exists():
        reg = zes.region_distances(bl_root / "region_chamfer.npz", idx)
        reg.pop("_kept")
        D.update(reg)
    print(f"[arcface-sum] methods {list(D)}", flush=True)

    # Same replicates and same blocks as zs_expr_summarize.main
    counts = zes.bootstrap_counts(len(subjects), args.n_bootstrap, base.stable_seed(args.seed, "expr_recognition"))
    blocks = {
        "nocrop": ([(a, b) for a in zes.NOCROP for b in zes.NOCROP if a != b],
                   [(a, b) for i, a in enumerate(zes.NOCROP) for b in zes.NOCROP[i + 1:]]),
        "crop": ([(a, b) for a in TOPOLOGIES for b in TOPOLOGIES if a != b and "crop" in (a, b)],
                 [("crop", b) for b in zes.NOCROP]),
    }
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    rec = {}
    with mp.get_context("fork").Pool(min(workers, 16)) as pool:
        tasks = [((blk, name), D[name], idx, pr, pv, counts) for blk, (pr, pv) in blocks.items() for name in D]
        for key, vals, n_nan in pool.imap_unordered(zes._recog_task, tasks):
            rec[key] = (vals, n_nan)
    rec_rows = []
    for (blk, name), (vals, n_nan) in rec.items():
        r = {"block": blk, "method": name, "n_nan_distances": n_nan}
        for m in ("rank1", "map", "auc"):
            r[m], (r[f"{m}_ci_low"], r[f"{m}_ci_high"]) = float(vals[m][0]), zes.ci(vals[m])
        rec_rows.append(r)
    rec_table = pd.DataFrame(rec_rows)
    comparisons = [(REFERENCE, b) for b in PRIMARY_BASELINES if b in D] + [(a, b) for a, b in ABLATIONS
                                                                           if a in D and b in D]
    deltas = []
    for blk in blocks:
        for a_name, b_name in comparisons:
            a, b = rec[(blk, a_name)][0], rec[(blk, b_name)][0]
            r = {"block": blk, "model": a_name, "baseline": b_name}
            for m in ("rank1", "map", "auc"):
                d = a[m] - b[m]
                r[m], (r[f"{m}_ci_low"], r[f"{m}_ci_high"]) = float(d[0]), zes.ci(d)
                r[f"{m}_p_le0"] = float((d[1:] <= 0).mean())
            deltas.append(r)
    delta_table = pd.DataFrame(deltas)

    out = args.summary_dir / args.domain
    out.mkdir(parents=True, exist_ok=True)
    rec_table.to_csv(out / "recognition.csv", index=False)
    delta_table.to_csv(out / "recognition_paired.csv", index=False)

    order = [n for n in D if n.startswith("arcface_")] + [n for n in D if not n.startswith("arcface_")]

    def rec_md(blk: str) -> list[str]:
        lines = ["| method | rank-1 | mAP | verification AUC | NaN distances |", "| --- | --- | --- | --- | --- |"]
        sub = rec_table[rec_table["block"] == blk].set_index("method")
        for name in order:
            r = sub.loc[name]
            lines.append(f"| {label(name)} | " + " | ".join(zes.fmt(r[m], r[f"{m}_ci_low"], r[f"{m}_ci_high"])
                                                           for m in ("rank1", "map", "auc"))
                         + f" | {r['n_nan_distances']} |")
        return lines

    def delta_md(blk: str, pairs) -> list[str]:
        lines = ["| A | B | rank-1: A - B [CI 95%] (P<=0) | mAP: A - B [CI] (P<=0) | AUC: A - B [CI] (P<=0) |",
                 "| --- | --- | --- | --- | --- |"]
        sub = delta_table[delta_table["block"] == blk]
        for a_name, b_name in pairs:
            r = sub[(sub["model"] == a_name) & (sub["baseline"] == b_name)]
            if r.empty:
                continue
            r = r.iloc[0]
            lines.append(f"| {label(a_name)} | {label(b_name)} | "
                         + " | ".join(f"{zes.fmt(r[m], r[m + '_ci_low'], r[m + '_ci_high'], True)} ({r[m + '_p_le0']:.3f})"
                                      for m in ("rank1", "map", "auc")) + " |")
        return lines

    # Check: baselines and joint model against the existing summary (same replicates -> same numbers)
    check = ["- reproduction of the existing summary: no `--reference-csv`"]
    if args.reference_csv is not None and args.reference_csv.exists():
        ref = pd.read_csv(args.reference_csv).set_index(["block", "method"])
        cols = [f"{m}{s}" for m in ("rank1", "map", "auc") for s in ("", "_ci_low", "_ci_high")]
        diffs = {}
        for r in rec_rows:
            if (r["block"], r["method"]) in ref.index:
                diffs[(r["block"], r["method"])] = max(abs(r[c] - ref.loc[(r["block"], r["method"]), c]) for c in cols)
        check = [f"- reproduction of `{args.reference_csv}` (same bootstrap replicates): max |diff| on point and CI "
                 f"of rank-1, mAP, AUC = {max(diffs.values()):.2e} over {len(diffs)} rows "
                 f"({', '.join(sorted({m for _, m in diffs}))})" if diffs else
                 f"- `{args.reference_csv}`: no row in common"]
    n_q = len(blocks["nocrop"][0]) * len(subjects)
    n_gen = len(blocks["nocrop"][1]) * len(subjects)
    n_imp = len(blocks["nocrop"][1]) * len(subjects) * (len(subjects) - 1)
    primary_pairs = [c for c in comparisons if c[0] == REFERENCE and c[1] in PRIMARY_BASELINES]
    ablation_pairs = [c for c in comparisons if c not in primary_pairs]
    parts = [f"# Results: {DOMAIN_LABEL[args.domain]}\n",
             f"Subjects: {len(subjects)} (`select_subjects`, seed {args.eval_seed}), meshes from `{args.view_dir}`, "
             f"baselines from `{bl_root}`" + (f", joint model from `{args.joint_stage}`" if "joint@bfm" in D else
                                           ", joint model: embeddings missing, row absent")
             + f". 95% subject-level bootstrap CI, {args.n_bootstrap} replicates (the same for all rows).\n",
             *calibration_md(root), "",
             "## PRIMARY: identity recognition, 5 topologies without crop\n",
             f"Retrieval: {n_q} queries, gallery of {len(subjects)} meshes in another topology; mAP = MRR. "
             f"Verification: {n_gen} same-person pairs, {n_imp} different persons.\n",
             *rec_md("nocrop"),
             "\n### Paired deltas, reference ArcFace - baseline (same replicates)\n",
             *delta_md("nocrop", primary_pairs),
             "\n### Ablations (secondary), paired deltas\n", *delta_md("nocrop", ablation_pairs),
             "\n## Separately: crop (topology pairs with crop on one side)\n", *rec_md("crop"),
             "\n### Paired deltas, crop\n", *delta_md("crop", primary_pairs + ablation_pairs),
             "\n## Checks\n", *check,
             f"- control png: `{root / 'shaded' / 'control'}`, `{root / 'normals' / 'control'}`; "
             f"frame: `{root / 'shaded' / 'frame_check'}`",
             ]
    (args.summary_dir / f"results_{args.domain}.md").write_text("\n".join(parts) + "\n", encoding="utf-8")

    sections = [(args.summary_dir / "protocol.md").read_text().rstrip()]
    for name in ("results_fv_expr.md", "results_hifi3d.md", "judgement.md"):
        if (args.summary_dir / name).exists():
            sections += ["\n---\n", (args.summary_dir / name).read_text().rstrip()]
    (args.summary_dir / "summary.md").write_text("\n".join(sections) + "\n", encoding="utf-8")
    print(f"[arcface-sum] wrote {args.summary_dir / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()

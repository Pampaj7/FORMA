#!/usr/bin/env python3
"""ArcFace on renders and the large run (BFM+ICT+GNM, intermediate checkpoints) on the SAME protocol, HIFI3D.

    experiments/run.sh experiments/zs3dmm/zs_arcface_vs_scale.py
    (zs_arcface_vs_scale.sbatch)

Two protocols, each published without the other arm:
  (a) Spearman with the GT ``maxabs`` (``experiments/runs/data_scale_ood/hifi/summary.md``, zs_summarize.py),
      ``nocrop_cross`` (mesh-pair, 20 ordered pairs of topologies) and ``subject_pair_mean`` (clean,
      mean over the 30), on the pair_metrics of the breakdown. ArcFace enters here: 1 - cosine of
      ``zs_arcface_summarize.arcface_distances`` read on the SAME rows (subject, topology).
  (b) identity recognition (``experiments/runs/arcface_render_zs/results_hifi3d.md``,
      zs_arcface_summarize.py), block ``nocrop``. The checkpoints enter here, from the
      ``embeddings.npz`` of ``zs_zeroshot.sbatch`` with FORMA_ZS_PART=embed (same frame as the arms
      ``scale_<tag>_topology`` of (a): no rotation, faces as they are).

No new computation: distances, bootstrap and measures are the functions of the two summarizers, imported.
Replicates, no new seed for the rows already published:
  - (a), single rows: each row already published with ITS seed (``stable_seed(seed, arm, gt, group,
    metric)`` of zs_summarize.boot) -> it must come back identical; ArcFace with the seed of the Chamfer eval of the
    joint model, i.e. on the same replicates as the reference Chamfer row (0.372).
  - (a), paired differences: all with the seed of ``BFM+ICT+GNM (10^5), e108 - Chamfer eval`` (the same
    as zs_summarize.pboot): ArcFace - e108, ArcFace - Chamfer and e108 - Chamfer on the same replicates,
    the last one is the check.
  - (b): ``bootstrap_counts`` with ``stable_seed(seed, "expr_recognition")``, single for all the rows
    as in zs_arcface_summarize.main.
  - breakdown on the pairs with ``noisy``: seed per group (``arcface_vs_scale``, group), equal for
    all the rows and the differences of the group.

Writes ``<out-dir>/*.csv`` and ``<out-md>``.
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

import zs_arcface_summarize as zas  # noqa: E402
import zs_expr_summarize as zes  # noqa: E402
import zs_summarize as zsum  # noqa: E402
from zs_stage import TOPOLOGIES, select_subjects  # noqa: E402

base = zsum.base
NOCROP = zes.NOCROP
TAGS = ("e036", "e072", "e108")
ARCFACE = ("arcface_shaded_3v", "arcface_normals_3v")
REFERENCE = zas.REFERENCE
# Paired comparisons, equal in the two protocols ("chamfer": Chamfer eval in (a), faceBench in (b))
COMPARISONS = (("arcface_shaded_3v", "scale_e108"), ("arcface_shaded_3v", "chamfer"),
               ("arcface_normals_3v", "scale_e108"), ("arcface_normals_3v", "chamfer"),
               ("scale_e108", "chamfer"))
NOISY_PAIRS = tuple(t for t in NOCROP if t != "noisy")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=Path("experiments/runs/ws_hifi3d/data_328f2bfc1a"))
    p.add_argument("--view-dir", type=Path, default=Path("datasets/HIFI3D/eval_view/npz"))
    p.add_argument("--arcface-root", type=Path, default=Path("experiments/runs/arcface_render_zs/hifi3d"))
    p.add_argument("--joint-stage", type=Path,
                   default=Path("experiments/runs/ws_hifi3d/data_328f2bfc1a/joint_frame-xmymz_flip_ranking/zs_zeroshot"),
                   help="joint model in BFM convention, the row of results_hifi3d.md")
    p.add_argument("--ref-a", type=Path, default=Path("experiments/runs/data_scale_ood/hifi"),
                   help="table_cells.csv and paired.csv of summary (a), for the check")
    p.add_argument("--ref-b", type=Path, default=Path("experiments/runs/arcface_render_zs/hifi3d/recognition.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("experiments/runs/data_scale_ood/arcface_vs_scale_hifi3d"))
    p.add_argument("--out-md", type=Path, default=Path("experiments/runs/data_scale_ood/arcface_vs_scale_hifi3d.md"))
    p.add_argument("--n-bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=1234, help="Seed of the resampling (that of the two summaries)")
    p.add_argument("--eval-seed", type=int, default=1234, help="FORMA_EVAL_SEED: choice of the subjects")
    return p.parse_args()


def label(name: str) -> str:
    return f"BFM+ICT+GNM (10^5), {name[6:]}" if name.startswith("scale_") else zas.label(name)


def label_a(name: str) -> str:
    return "Chamfer eval" if name == "chamfer" else label(name)


# ---------------------------------------------------------------------------- (a) Spearman

def frame_a(args, idx: zes.Index, D_arc: dict) -> tuple[pd.DataFrame, dict]:
    """The pair_metrics of the three checkpoints and of the joint model, aligned per row, + ArcFace on the same rows."""
    pms = {"joint": base.read_pair_metrics(args.runs / "joint" / zsum.STAGE)}
    for t in TAGS:
        pms[f"scale_{t}"] = base.read_pair_metrics(args.runs / f"scale_{t}_topology" / zsum.STAGE)
    keys = zsum.PAIR_KEYS
    df = pms["scale_e108"][keys + ["gt_distance", "raw_chamfer"]].rename(columns={"raw_chamfer": "chamfer"})
    df["subject_a"], df["subject_b"] = df["subject_a"].astype(str), df["subject_b"].astype(str)
    checks = {}
    for name, pm in pms.items():
        pm = pm.assign(subject_a=pm["subject_a"].astype(str), subject_b=pm["subject_b"].astype(str))
        m = df[keys + ["gt_distance"]].merge(pm[keys + ["gt_distance", "latent_distance", "raw_chamfer"]], on=keys,
                                             how="left", validate="one_to_one", suffixes=("", "_arm"))
        if len(pm) != len(df) or m["latent_distance"].isna().any():
            raise SystemExit(f"{name}: rows of the pair_metrics differ from those of scale_e108")
        if not np.array_equal(m["gt_distance"].to_numpy(), m["gt_distance_arm"].to_numpy()):
            raise SystemExit(f"{name}: different GT on the same rows")
        df[name] = m["latent_distance"].to_numpy()
        if name == "joint":
            df["chamfer_joint"] = m["raw_chamfer"].to_numpy()
        if name != "scale_e108":
            checks[f"Chamfer eval of the pair_metrics of {name} against those of scale_e108, max |diff|"] = \
                float(np.abs(m["raw_chamfer"] - df["chamfer"]).max())
    subj = sorted(set(df["subject_a"]) | set(df["subject_b"]))
    if subj != idx.subjects:
        raise SystemExit("pair_metrics: subjects differ from select_subjects")
    ia = np.asarray([idx.pos[k] for k in zip(df["subject_a"], df["topology_a"])])
    ib = np.asarray([idx.pos[k] for k in zip(df["subject_b"], df["topology_b"])])
    for name, D in D_arc.items():
        df[name] = D[ia, ib]
    return df, checks


def groups_a() -> list[tuple[str, callable]]:
    """(group, row filter); the two scenarios of summary (a) and the breakdown on noisy."""
    nocrop = lambda d: d[d["topology_a"].ne("crop") & d["topology_b"].ne("crop")]  # noqa: E731
    out = [("nocrop_cross", nocrop)]
    for t in NOISY_PAIRS:
        out.append((f"noisy|{t}", lambda d, t=t: d[((d["topology_a"] == "noisy") & (d["topology_b"] == t))
                                                    | ((d["topology_a"] == t) & (d["topology_b"] == "noisy"))]))
    out.append(("con noisy", lambda d: nocrop(d)[nocrop(d)[["topology_a", "topology_b"]].eq("noisy").any(axis=1)]))
    out.append(("senza noisy", lambda d: nocrop(d)[~nocrop(d)[["topology_a", "topology_b"]].eq("noisy").any(axis=1)]))
    return out


def tasks_a(df: pd.DataFrame, args) -> list:
    """Tasks for zsum._boot_task: (key, frame, column or pair of columns, n, seed)."""
    n, s = args.n_bootstrap, args.seed
    methods = list(ARCFACE) + [f"scale_{t}" for t in TAGS] + ["chamfer"]
    spm_cols = ["gt_distance"] + methods + ["joint", "chamfer_joint"]
    spm = df.groupby(["subject_a", "subject_b"], as_index=False)[spm_cols].mean()
    e108_name = f"{zsum.ARM_LABEL['scale']}, e108 - Chamfer eval"
    tasks = []
    for group, frame, tok in (("nocrop_cross", groups_a()[0][1](df), "nocrop_cross"),
                              ("subject_pair_mean", spm, "spm_clean")):
        # single rows: the seeds of zs_summarize.boot
        tasks.append(((group, "chamfer", "ref"), frame, "chamfer_joint",
                      n, base.stable_seed(s, "joint", "maxabs", tok, "chamfer")))
        for t in TAGS:
            tasks.append(((group, f"scale_{t}", "ref"), frame, f"scale_{t}",
                          n, base.stable_seed(s, f"scale_{t}", "maxabs", tok, "latent")))
        for a in ARCFACE:
            tasks.append(((group, a, "ref"), frame, a, n, base.stable_seed(s, "joint", "maxabs", tok, "chamfer")))
        # differences: the seed of zs_summarize.pboot for e108 - Chamfer eval
        seed = base.stable_seed(s, "paired", "", "maxabs", e108_name, group)
        for a, b in COMPARISONS:
            tasks.append(((group, a, b), frame, (a, b), n, seed))
    for group, filt in groups_a()[1:]:
        frame = filt(df)
        seed = base.stable_seed(s, "arcface_vs_scale", "maxabs", group)
        for m in methods:
            tasks.append(((group, m, "ref"), frame, m, n, seed))
        for a, b in COMPARISONS:
            tasks.append(((group, a, b), frame, (a, b), n, seed))
    return tasks


# --------------------------------------------------------------------- (b) recognition

def distances_b(args, idx: zes.Index, D_arc: dict) -> tuple[dict, dict]:
    D, checks = dict(D_arc), {}
    for t in TAGS:
        stage = args.runs / f"scale_{t}_embed" / zsum.STAGE
        if not (stage / ".done").exists():
            raise SystemExit(f"{stage}: embeddings missing (zs_zeroshot.sbatch, FORMA_ZS_PART=embed)")
        staged = json.loads((stage.parent / "subjects.json").read_text())["subjects"]
        if sorted(staged) != idx.subjects:
            raise SystemExit(f"scale_{t}: zs_stage evaluated different subjects")
        # same checkpoint as the numbers of (a)
        key = lambda p: dict(l.split("=", 1) for l in p.read_text().splitlines() if "=" in l)  # noqa: E731
        ck_emb = key(stage.parent / "eval_key.txt")["ckpt"]
        ck_top = key(args.runs / f"scale_{t}_topology" / "eval_key.txt")["ckpt"]
        if os.path.realpath(ck_emb) != os.path.realpath(ck_top):
            raise SystemExit(f"scale_{t}: checkpoint of the embeddings {ck_emb} != breakdown {ck_top}")
        D[f"scale_{t}"] = zes.model_distances(stage, idx)
        # ||z_i - z_j|| must coincide with latent_distance of the pair_metrics of (a), on all 30 pairs
        pm = base.read_pair_metrics(args.runs / f"scale_{t}_topology" / zsum.STAGE)
        ia = np.asarray([idx.pos[k] for k in zip(pm["subject_a"].astype(str), pm["topology_a"])])
        ib = np.asarray([idx.pos[k] for k in zip(pm["subject_b"].astype(str), pm["topology_b"])])
        checks[f"scale_{t}: distances from the embeddings against latent_distance of the pair_metrics of (a) "
               f"({len(pm)} righe), max |diff|"] = float(np.abs(D[f"scale_{t}"][ia, ib] - pm["latent_distance"]).max())
    D["joint@bfm"] = zes.model_distances(args.joint_stage, idx)
    bl_root = args.runs / "baselines"
    for m in zes.BL_FACEBENCH:
        D[m] = zes.facebench_distances(bl_root, m, idx)
    return D, checks


def blocks_b() -> dict:
    """group -> (ordered retrieval pairs, unordered verification pairs)."""
    out = {"nocrop": ([(a, b) for a in NOCROP for b in NOCROP if a != b],
                      [(a, b) for i, a in enumerate(NOCROP) for b in NOCROP[i + 1:]])}
    for t in NOISY_PAIRS:
        out[f"noisy|{t}"] = ([("noisy", t), (t, "noisy")],
                             [tuple(sorted(("noisy", t), key=NOCROP.index))])
    pr, pv = out["nocrop"]
    out["con noisy"] = ([p for p in pr if "noisy" in p], [p for p in pv if "noisy" in p])
    out["senza noisy"] = ([p for p in pr if "noisy" not in p], [p for p in pv if "noisy" not in p])
    return out


# --------------------------------------------------------------------------- main

def main() -> None:
    args = parse_args()
    subjects = select_subjects(args.view_dir, args.eval_seed)
    idx = zes.Index(subjects)
    print(f"[arc-vs-scale] {len(subjects)} subjects (first {subjects[:3]})", flush=True)
    D_arc = {}
    for mode, name in (("shaded", "arcface_shaded_3v"), ("normals", "arcface_normals_3v")):
        D_arc[name] = zas.arcface_distances(args.arcface_root / mode / "arcface_views.npz", idx, zas.VIEWS["3v"])
    cal = {m: json.loads((args.arcface_root / m / "renders" / "arcface_align.json").read_text())
           for m in ("shaded", "normals")}
    same_cal = cal["shaded"]["views"] == cal["normals"]["views"]

    # (a) --------------------------------------------------------------------------------
    df, checks_a = frame_a(args, idx, D_arc)
    tasks = tasks_a(df, args)
    workers = min(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")), 16)
    print(f"[arc-vs-scale] (a): {len(df)} rows, {len(tasks)} bootstraps on {workers} processes", flush=True)
    res = {}
    with mp.get_context("fork").Pool(workers) as pool:
        for key, r in pool.imap_unordered(zsum._boot_task, tasks):
            res[key] = r
    rows_a, pair_a = [], []
    for (group, a, b), r in res.items():
        if b == "ref":
            rows_a.append({"group": group, "method": a, "point": r["spearman"], "ci_low": r["ci_low"],
                           "ci_high": r["ci_high"], "n_subjects": r["n_subjects"], "n_pairs": r["n_pairs"]})
        else:
            pair_a.append({"group": group, "a": a, "b": b, "a_point": r["a"], "b_point": r["b"], "point": r["diff"],
                           "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p_le0": r["p_boot_le0"],
                           "n_pairs": r["n_pairs"], "n_bootstrap": r["n_bootstrap"]})
    rows_a, pair_a = pd.DataFrame(rows_a), pd.DataFrame(pair_a)

    # check (a): rows and difference already published
    cells = pd.read_csv(args.ref_a / "table_cells.csv")
    paired_ref = pd.read_csv(args.ref_a / "paired.csv")
    ctrl_a = []
    for group, proto in (("nocrop_cross", "mesh_pair_nocrop_cross"), ("subject_pair_mean", "subject_pair_mean")):
        for name, arm, metric in [("chamfer", "joint", "chamfer")] + [(f"scale_{t}", f"scale_{t}", "latent")
                                                                      for t in TAGS]:
            ref = cells[(cells["model"] == arm) & (cells["gt"] == "maxabs") & (cells["protocol"] == proto)
                        & (cells["scenario"] == "clean")].iloc[0]
            new = rows_a[(rows_a["group"] == group) & (rows_a["method"] == name)].iloc[0]
            # subject_pair_mean: the published point of the joint model comes from the ranking script, the one
            # from the pair_metrics is point_check (the same as the bootstrap); for the scale arms they coincide.
            p_ref = ref[f"{metric}_point_check"] if np.isfinite(ref[f"{metric}_point_check"]) else ref[f"{metric}_spearman"]
            d = max(abs(new["point"] - p_ref), abs(new["ci_low"] - ref[f"{metric}_ci_low"]),
                    abs(new["ci_high"] - ref[f"{metric}_ci_high"]))
            ctrl_a.append({"riga": f"{label_a(name)}, {group}",
                           "published": zes.fmt(ref[f"{metric}_spearman"], ref[f"{metric}_ci_low"], ref[f"{metric}_ci_high"]),
                           "recomputed": zes.fmt(new["point"], new["ci_low"], new["ci_high"]), "max_abs_diff": d})
        ref = paired_ref[(paired_ref["gt"] == "maxabs") & (paired_ref["scenario"] == group)
                         & (paired_ref["comparison"] == f"{zsum.ARM_LABEL['scale']}, e108 - Chamfer eval")].iloc[0]
        new = pair_a[(pair_a["group"] == group) & (pair_a["a"] == "scale_e108") & (pair_a["b"] == "chamfer")].iloc[0]
        d = max(abs(new[c] - ref[c2]) for c, c2 in (("point", "diff"), ("ci_low", "ci_low"), ("ci_high", "ci_high"),
                                                     ("p_le0", "p_boot_le0")))
        ctrl_a.append({"riga": f"e108 - Chamfer eval (paired), {group}",
                       "published": zes.fmt(ref["diff"], ref["ci_low"], ref["ci_high"], True),
                       "recomputed": zes.fmt(new["point"], new["ci_low"], new["ci_high"], True), "max_abs_diff": d})
    ctrl_a = pd.DataFrame(ctrl_a)
    print(ctrl_a.to_string(index=False), flush=True)

    # (b) --------------------------------------------------------------------------------
    D, checks_b = distances_b(args, idx, D_arc)
    counts = zes.bootstrap_counts(len(subjects), args.n_bootstrap, base.stable_seed(args.seed, "expr_recognition"))
    blocks = blocks_b()
    methods_b = list(ARCFACE) + [f"scale_{t}" for t in TAGS] + ["joint@bfm"] + list(zes.BL_FACEBENCH)
    rec = {}
    with mp.get_context("fork").Pool(workers) as pool:
        tasks = [((blk, name), D[name], idx, pr, pv, counts) for blk, (pr, pv) in blocks.items()
                 for name in (methods_b if blk == "nocrop" else list(ARCFACE) + [f"scale_{t}" for t in TAGS] + ["chamfer"])]
        for key, vals, n_nan in pool.imap_unordered(zes._recog_task, tasks):
            rec[key] = (vals, n_nan)
    rows_b, pair_b = [], []
    for (blk, name), (vals, n_nan) in rec.items():
        r = {"block": blk, "method": name, "n_nan_distances": n_nan}
        for m in ("rank1", "map", "auc"):
            r[m], (r[f"{m}_ci_low"], r[f"{m}_ci_high"]) = float(vals[m][0]), zes.ci(vals[m])
        rows_b.append(r)
    for blk in blocks:
        for a, b in COMPARISONS:
            r = {"block": blk, "a": a, "b": b}
            for m in ("rank1", "map", "auc"):
                d = rec[(blk, a)][0][m] - rec[(blk, b)][0][m]
                r[m], (r[f"{m}_ci_low"], r[f"{m}_ci_high"]) = float(d[0]), zes.ci(d)
                r[f"{m}_p_le0"] = float((d[1:] <= 0).mean())
            pair_b.append(r)
    rows_b, pair_b = pd.DataFrame(rows_b), pd.DataFrame(pair_b)

    # check (b): rows of results_hifi3d.md (nocrop)
    ref = pd.read_csv(args.ref_b).set_index(["block", "method"])
    cols = [f"{m}{s}" for m in ("rank1", "map", "auc") for s in ("", "_ci_low", "_ci_high")]
    ctrl_b = []
    for r in rows_b[rows_b["block"] == "nocrop"].itertuples():
        if ("nocrop", r.method) in ref.index:
            x = ref.loc[("nocrop", r.method)]
            ctrl_b.append({"riga": label(r.method), "published rank-1": zes.fmt(x["rank1"], x["rank1_ci_low"], x["rank1_ci_high"]),
                           "recomputed rank-1": zes.fmt(r.rank1, r.rank1_ci_low, r.rank1_ci_high),
                           "max_abs_diff (rank-1, mAP, AUC, CI)": max(abs(getattr(r, c) - x[c]) for c in cols)})
    ctrl_b = pd.DataFrame(ctrl_b)
    print(ctrl_b.to_string(index=False), flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows_a.to_csv(args.out_dir / "spearman.csv", index=False)
    pair_a.to_csv(args.out_dir / "spearman_paired.csv", index=False)
    rows_b.to_csv(args.out_dir / "recognition.csv", index=False)
    pair_b.to_csv(args.out_dir / "recognition_paired.csv", index=False)
    ctrl_a.to_csv(args.out_dir / "control_a.csv", index=False)
    ctrl_b.to_csv(args.out_dir / "control_b.csv", index=False)
    write_md(args, subjects, rows_a, pair_a, rows_b, pair_b, ctrl_a, ctrl_b, {**checks_a, **checks_b}, same_cal, blocks)
    print(f"[arc-vs-scale] wrote {args.out_md}", flush=True)


def write_md(args, subjects, rows_a, pair_a, rows_b, pair_b, ctrl_a, ctrl_b, checks, same_cal, blocks) -> None:
    order = list(ARCFACE) + [f"scale_{t}" for t in TAGS] + ["chamfer"]

    def a_cell(group, m):
        r = rows_a[(rows_a["group"] == group) & (rows_a["method"] == m)]
        return "-" if r.empty else zes.fmt(r.iloc[0]["point"], r.iloc[0]["ci_low"], r.iloc[0]["ci_high"])

    def a_delta(group, a, b):
        r = pair_a[(pair_a["group"] == group) & (pair_a["a"] == a) & (pair_a["b"] == b)].iloc[0]
        return f"{zes.fmt(r['point'], r['ci_low'], r['ci_high'], True)} ({r['p_le0']:.3f})"

    def b_row(blk, m, metrics=("rank1", "map", "auc")):
        r = rows_b[(rows_b["block"] == blk) & (rows_b["method"] == m)].iloc[0]
        return [zes.fmt(r[x], r[f"{x}_ci_low"], r[f"{x}_ci_high"]) for x in metrics]

    def b_delta(blk, a, b, metrics=("rank1", "map", "auc")):
        r = pair_b[(pair_b["block"] == blk) & (pair_b["a"] == a) & (pair_b["b"] == b)].iloc[0]
        return [f"{zes.fmt(r[x], r[f'{x}_ci_low'], r[f'{x}_ci_high'], True)} ({r[f'{x}_p_le0']:.3f})" for x in metrics]

    def table(header, rows):
        return ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows]

    n_q = len(blocks["nocrop"][0]) * len(subjects)
    parts = [
        "# ArcFace on renders against the large run (BFM+ICT+GNM 10^5, e036/e072/e108): HIFI3D, same protocol\n",
        f"Subjects: {len(subjects)} (`select_subjects`, seed {args.eval_seed}; first {', '.join(subjects[:3])}), the same "
        "as the two summaries. 95% subject-level bootstrap CI, "
        f"{args.n_bootstrap} replicates; P(<=0) = fraction of replicates with difference <= 0. Script: "
        "`experiments/zs3dmm/zs_arcface_vs_scale.py` (imports zs_summarize, zs_expr_summarize, zs_arcface_summarize: "
        f"no measure rewritten). CSV in `{args.out_dir}`.\n",
        "ArcFace = 1 - cosine of the mean of the embeddings of the 3 views (yaw 0, +-30), renormalized, from the "
        f"`arcface_views.npz` already computed in `{args.arcface_root}` (shaded = reference row of "
        "results_hifi3d.md; normal map = same crop, computed after that summary and here at its first appearance). "
        "Convention of results_hifi3d.md unchanged: fixed recalibrated crop (similarity frozen from the per-yaw "
        "medians of the landmarks) applied to ALL renders, detector only for the calibration; on `noisy` the detector "
        f"fails 300/300 and the fixed crop applies as on the others. Normal map calibration = shaded: {same_cal}.\n",
        "Checkpoints: `epoch036/072/108.pth` of run <job> (the same as `scale_eNNN_topology`, checked from the "
        "`eval_key.txt`), native HIFI3D frame as in (a) (no rotation, faces as they are). For (b) the embeddings "
        f"come from `{args.runs}/scale_eNNN_embed` (zs_zeroshot.sbatch, FORMA_ZS_PART=embed).\n",
        "## (a) Spearman with the GT `maxabs` (protocol of `experiments/runs/data_scale_ood/hifi/summary.md`)\n",
        "Rows: the pair_metrics of the breakdown (pairs of different subjects, ordered pairs of topologies, clean); "
        "ArcFace read on the same rows. `chamfer` = Chamfer eval of the eval scripts (the column of summary (a)), "
        "not the faceBench Chamfer. Single rows: Chamfer and e0NN with their summary seed (reproduced, see Checks), "
        "ArcFace with the seed of the Chamfer row (same replicates as the reference 0.372).\n",
        *table(["method", "nocrop_cross (20 ordered pairs)", "subject_pair_mean (clean, 30)"],
               [[label_a(m), a_cell("nocrop_cross", m), a_cell("subject_pair_mean", m)] for m in order]),
        "\n### (a) Paired differences\n",
        "All on the SAME replicates: the seed of the difference `e108 - Chamfer eval` of summary (a), which here comes back "
        "identical (last row). Chamfer eval taken from the pair_metrics of e108, as in the summary.\n",
        *table(["A - B", "nocrop_cross [CI] (P<=0)", "subject_pair_mean [CI] (P<=0)"],
               [[f"{label_a(a)} - {label_a(b)}", a_delta("nocrop_cross", a, b), a_delta("subject_pair_mean", a, b)]
                for a, b in COMPARISONS]),
        "\n## (b) Identity recognition (protocol of `experiments/runs/arcface_render_zs/results_hifi3d.md`)\n",
        f"5 topologies without crop: {n_q} retrieval queries (gallery of {len(subjects)} meshes in another topology; "
        "mAP = MRR), verification on 1000 same-person pairs and 99000 different ones. Replicates: `bootstrap_counts` with the seed "
        "`expr_recognition`, the same for all rows and differences (as in summary (b)). `chamfer` here = "
        "faceBench Chamfer 4096 pt (the row of results_hifi3d.md). The joint model is in BFM convention as in (b); "
        "the scale checkpoints in the native frame of (a).\n",
        *table(["method", "rank-1", "mAP", "verification AUC", "NaN distances"],
               [[label(m), *b_row("nocrop", m),
                 str(int(rows_b[(rows_b['block'] == 'nocrop') & (rows_b['method'] == m)].iloc[0]['n_nan_distances']))]
                for m in list(ARCFACE) + [f"scale_{t}" for t in TAGS] + ["chamfer", "joint@bfm", "rigid_icp_chamfer",
                                                                          "nicp_p2p", "nicp_p2tri"]]),
        "\n### (b) Paired differences (same replicates)\n",
        *table(["A - B", "rank-1 [CI] (P<=0)", "mAP [CI] (P<=0)", "AUC [CI] (P<=0)"],
               [[f"{label(a)} - {label(b)}", *b_delta("nocrop", a, b)] for a, b in COMPARISONS]),
        "\n## Breakdown on the topology pairs with `noisy` (without crop)\n",
        "Per UNORDERED pair {noisy, X}: in (a) the two ordered pairs together, in (b) retrieval in both directions "
        "(200 queries) and verification on that pair. `con noisy` = the 4 pairs together, `senza noisy` = the other 6 "
        "(complement in the protocol without crop). Replicates: in (a) one seed per group, equal for rows and differences "
        "of the group; in (b) the same as above.\n",
        "### (a) Spearman, GT maxabs\n",
        *table(["pair"] + [label_a(m) for m in order] + ["ArcFace shaded - e108", "ArcFace shaded - Chamfer eval"],
               [[g.replace("|", " / ")] + [a_cell(g, m) for m in order] + [a_delta(g, "arcface_shaded_3v", "scale_e108"),
                                                      a_delta(g, "arcface_shaded_3v", "chamfer")]
                for g in [f"noisy|{t}" for t in NOISY_PAIRS] + ["con noisy", "senza noisy"]]),
        "\n### (b) rank-1\n",
        *table(["pair"] + [label(m) for m in order] + ["ArcFace shaded - e108", "ArcFace shaded - Chamfer"],
               [[g.replace("|", " / ")] + [b_row(g, m, ("rank1",))[0] for m in order]
                + [b_delta(g, "arcface_shaded_3v", "scale_e108", ("rank1",))[0],
                   b_delta(g, "arcface_shaded_3v", "chamfer", ("rank1",))[0]]
                for g in [f"noisy|{t}" for t in NOISY_PAIRS] + ["con noisy", "senza noisy"]]),
        "\n### (b) verification AUC\n",
        *table(["pair"] + [label(m) for m in order] + ["ArcFace shaded - e108", "ArcFace shaded - Chamfer"],
               [[g.replace("|", " / ")] + [b_row(g, m, ("auc",))[0] for m in order]
                + [b_delta(g, "arcface_shaded_3v", "scale_e108", ("auc",))[0],
                   b_delta(g, "arcface_shaded_3v", "chamfer", ("auc",))[0]]
                for g in [f"noisy|{t}" for t in NOISY_PAIRS] + ["con noisy", "senza noisy"]]),
        "\n## Checks\n",
        "Reproduction of summary (a) (`table_cells.csv`, `paired.csv`; max |diff| on point and CI, and P for the difference; "
        "for subject_pair_mean the point is compared with `point_check`, i.e. the Spearman on the averaged pair_metrics: "
        "the published point of the joint model comes from the ranking script and differs from it by ~1e-6):\n",
        *table(["row", "published", "recomputed", "max |diff|"],
               [[r["riga"], r["published"], r["recomputed"], f"{r['max_abs_diff']:.2e}"] for _, r in ctrl_a.iterrows()]),
        f"\nReproduction of results_hifi3d.md (`{args.ref_b}`, block nocrop; max |diff| on point and CI of rank-1, mAP, AUC):\n",
        *table(["row", "published rank-1", "recomputed rank-1", "max |diff|"],
               [[r["riga"], r["published rank-1"], r["recomputed rank-1"],
                 f"{r['max_abs_diff (rank-1, mAP, AUC, CI)']:.2e}"] for _, r in ctrl_b.iterrows()]),
        "\nOthers:\n",
        *[f"- {k}: {v:.2e}" for k, v in checks.items()],
        "- subjects: pair_metrics, `subjects.json` of the embeddings and `select_subjects` coincide (otherwise the script exits)",
        "- ArcFace embeddings: all finite and L2 (|norm - 1| <= 1e-3, check of `arcface_distances`)",
    ]
    args.out_md.write_text("\n".join(parts) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

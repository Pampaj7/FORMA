#!/usr/bin/env python3
"""Zero-shot table on a never-seen 3DMM: three models and the geometric baselines, with bootstrap CI.

    experiments/run.sh experiments/zs3dmm/zs_summarize.py --label HIFI3D --runs experiments/runs/ws_hifi3d \
        --gt <view>/gt_matrix.npz --gt-coef <view>/gt_coef_matrix.npz --root datasets/HIFI3D
    (zs_summarize.sbatch, FORMA_ZS_DOMAIN=hifi|fv)

It computes no distance between meshes: it reads what the repo scripts have written --
``compare_model_vs_chamfer_rankings.py`` / ``..._topology_breakdown.py`` for the three arms of
``zs_zeroshot.sbatch`` and the matrices of ``zs_baselines.sbatch`` -- and adds the subject-level
bootstrap CIs with the paper's ``weighted_bootstrap_spearman`` (via
``experiments/ict/ict_summarize.py``, imported, as ws2_summarize.py does).

Protocols, the same as the WS2 table (``experiments/runs/ws2_cross3dmm/summary.md``):
  - ``mesh_pair`` ``all_cross`` / ``nocrop_cross``: one observation per (subject pair,
    ordered topology pair), clean, from the pair_metrics of the breakdown;
  - ``subject_pair_mean`` clean (CI from the pair_metrics averaged per subject pair, the point
    must coincide with that of the script, column ``point_check``) and mixed (point only).

Two GTs, same pairs: ``maxabs`` (ICT protocol, the one the scripts run with, column
``gt_distance``) and ``coef`` (distance in the standardized identity coefficients,
``gt_coef_matrix.npz`` of the view), substituted by subject name with the same repo loader.

Checks written in the summary: the GT has non-zero variance and zero diagonal (same subject
-> distance zero), the three arms and the baselines look at the same subjects, the checkpoint
declared by the json files is that of the arm.

Paired differences: per model - Chamfer eval (same rows) and between arms (joint - ICT-only,
joint - BFM-only, rows aligned by subjects and topologies), Spearman of the two columns
recomputed on the SAME subject-level bootstrap replicates, CI of the difference. Same
resampling as ``weighted_bootstrap_spearman`` (``paired_bootstrap`` below replicates it for
two columns at a time; the correlation is ``finite_spearman`` of the paper's module).

``--variant <suffix>`` (e.g. ``_frame-xmymz``, ``_evalframe-rms``): the arms are
``<arm><suffix>`` and in addition the effect of the variant is estimated, paired (variant - base on the same
arm), and it is verified that the Chamfer eval is the same as the base row by row. Writes
``summary<suffix>.md`` and the csv files with the suffix.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = THIS_DIR.parent
REPO_ROOT = EXPERIMENTS_DIR.parent
RUNS = EXPERIMENTS_DIR / "runs"
sys.path.insert(0, str(EXPERIMENTS_DIR / "ict"))
sys.path.insert(0, str(EXPERIMENTS_DIR / "baselines"))
sys.path.insert(0, str(REPO_ROOT / "face_embedding" / "gt_encdec" / "remeshing" / "intrinsic"))

import ict_summarize as base  # noqa: E402
import common  # noqa: E402  (only I/O of the matrices and setting: reads env at import, harmless)
from intrinsic_utils import SUBJECT_RE_ANY, load_gt_distance_matrix  # noqa: E402

ARMS = ("joint", "bfm_only", "ict_only")
# optional arms: they enter the tables ONLY if they have results (without them, the summary is the usual one)
OPTIONAL_ARMS = ("scale",)
ARM_LABEL = {"joint": "BFM+ICT", "bfm_only": "BFM-only", "ict_only": "ICT-only",
             "scale": "BFM+ICT+GNM (10^5)"}
ARM_CKPT_ENV = {"joint": "FORMA_ZS_CKPT_JOINT", "bfm_only": "FORMA_ZS_CKPT_BFM_ONLY",
                "ict_only": "FORMA_ZS_CKPT_ICT_ONLY", "scale": "FORMA_ZS_CKPT_SCALE"}


def arm_present(runs: Path, name: str) -> bool:
    return ((runs / name / STAGE / ".done").exists()
            or (runs / f"{name}_topology" / STAGE / ".done").exists())


def discover_scale_arms(runs: Path, suffix: str = "") -> tuple:
    """Arms ``scale`` / ``scale_<tag>`` (large run, also intermediate checkpoints) with results in
    ``runs`` for the variant ``suffix``; registers label and checkpoint variable of each one."""
    found = set()
    for d in runs.iterdir() if runs.is_dir() else []:
        n = d.name
        for tail in ("_topology", "_ranking", ""):
            if tail and n.endswith(tail):
                n = n[: -len(tail)]
                break
        if suffix:
            if not n.endswith(suffix):
                continue
            n = n[: -len(suffix)]
        if (n == "scale" or (n.startswith("scale_") and n[6:].isalnum())) and arm_present(runs, n + suffix):
            found.add(n)
    for a in found:
        ARM_LABEL.setdefault(a, "BFM+ICT+GNM (10^5)" + ("" if a == "scale" else f", {a[6:]}"))
        ARM_CKPT_ENV.setdefault(a, "FORMA_ZS_CKPT_" + a.upper())
    return tuple(sorted(found))
STAGE = "zs_zeroshot"
TOPOLOGIES = ("crop", "down8k", "noisy", "original", "remesh", "up60k")
BL_METRICS = ("chamfer", "rigid_icp_chamfer", "nicp_p2p", "nicp_p2tri")
BL_LABEL = {"chamfer": "Chamfer (faceBench, 4096 pt)", "rigid_icp_chamfer": "Rigid ICP + Chamfer",
            "nicp_p2p": "Rigid ICP + NICP + P2P", "nicp_p2tri": "Rigid ICP + NICP + P2Tri"}
BL_SETTINGS = ("original_to_original", "nocrop_cross_topology", "all_cross_topology")
GTS = ("maxabs", "coef")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--label", required=True, help="name of the domain in the title, e.g. HIFI3D")
    p.add_argument("--runs", type=Path, required=True, help="$ZS_RUNS/data_<fp>: arms and baselines")
    p.add_argument("--summary-dir", type=Path, required=True, help="where to write summary.md and the csv files")
    p.add_argument("--gt", type=Path, required=True)
    p.add_argument("--gt-coef", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True, help="data root: identities/ and gt/ with the manifests")
    p.add_argument("--ws2", type=Path, default=RUNS / "ws2_cross3dmm" / "table_cells.csv")
    p.add_argument("--n-bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=1234, help="Seed of the resampling, not of the model")
    p.add_argument("--variant", default="", help="suffix of the out dirs of the arms, e.g. _frame-xmymz")
    return p.parse_args()


# ------------------------------------------------------------------------------ GT

def load_gt(path: Path) -> tuple[np.ndarray, dict]:
    D, name_to_idx = load_gt_distance_matrix(str(path), subject_re=SUBJECT_RE_ANY, dtype=np.float64)
    return np.asarray(D, dtype=np.float64), name_to_idx


def gt_checks(gts: dict) -> list[dict]:
    rows = []
    for tag, (D, idx) in gts.items():
        off = D[np.triu_indices(len(D), 1)]
        rows.append({"gt": tag, "n_subjects": len(D), "diag_max_abs": float(np.abs(np.diag(D)).max()),
                     "symmetric_max_abs": float(np.abs(D - D.T).max()),
                     "offdiag_min": float(off.min()), "offdiag_median": float(np.median(off)),
                     "offdiag_std": float(off.std()), "offdiag_max": float(off.max())})
    return rows


def with_gt(df: pd.DataFrame, gt: tuple[np.ndarray, dict]) -> pd.DataFrame:
    """The same rows with ``gt_distance`` taken from another matrix, by subject name."""
    D, idx = gt
    a = df["subject_a"].astype(str).map(idx)
    b = df["subject_b"].astype(str).map(idx)
    if a.isna().any() or b.isna().any():
        raise SystemExit("subjects missing from the coefficient GT")
    out = df.copy()
    out["gt_distance"] = D[a.to_numpy(int), b.to_numpy(int)]
    return out


# --------------------------------------------------------------------------- models

def arm_sources(runs: Path, arm: str) -> dict:
    """Where the ranking and breakdown of an arm are.

    ``<arm>/zs_zeroshot/.done`` (FORMA_ZS_PART=all): both from there. Otherwise the two pieces of
    FORMA_ZS_PART=ranking/topology, each with its own .done. Single exception, for the FaceVerse jobs
    started as ``all`` and stopped after the ranking (the breakdown is redone as the
    ``topology`` piece): the ranking of ``<arm>/`` is valid if the script wrote all three of its files
    (json, csv, md: the json is the first, hence a kill halfway would leave the others missing).
    The source used ends up in the summary.
    """
    full = runs / arm / STAGE
    if (full / ".done").exists():
        return {"ranking": full / "ranking", "topology": full, "source": f"{arm}/ (completo)"}
    out = {}
    for part in ("ranking", "topology"):
        stage = runs / f"{arm}_{part}" / STAGE
        if (stage / ".done").exists():
            out[part] = stage / "ranking" if part == "ranking" else stage
    if "ranking" not in out:
        r = full / "ranking"
        if all((r / f"ranking_summary.{ext}").exists() for ext in ("json", "csv", "md")):
            out["ranking"] = r
    if "topology" not in out:
        raise SystemExit(f"{arm}: the breakdown is missing (neither {full}/.done nor {arm}_topology/)")
    if "ranking" not in out:
        # Variants run with the breakdown only (FaceVerse, for the GPU hours): the clean of the ranking is
        # recomputed exactly from the pair_metrics (point_check), the mixed is not there.
        out["ranking"] = None
        out["source"] = f"breakdown only from {out['topology'].relative_to(runs)} (no ranking: clean point from the pair_metrics, no mixed)"
        return out
    out["source"] = (f"ranking from {out['ranking'].relative_to(runs)}, "
                     f"breakdown from {out['topology'].relative_to(runs)}")
    return out


# Bootstrap in two passes: the first (``_STATE["collect"]``) collects the tasks without computing
# anything, ``run_boot_tasks`` runs them in parallel, the second re-reads the results. Serially, the
# bootstrap of the aggregates (60 x 1000 resamplings on up to 148,500 rows) took well over
# an hour. Seed and function are those of ws2_summarize.py: only where it runs changes.
_STATE = {"collect": False, "tasks": [], "cache": {}}
_BM = None


def boot(df: pd.DataFrame, value_col: str, args, bm, *tokens: str, n_bootstrap: int | None = None) -> dict:
    n = args.n_bootstrap if n_bootstrap is None else n_bootstrap
    key = (value_col, n) + tokens
    if key in _STATE["cache"]:
        return _STATE["cache"][key]
    seed = base.stable_seed(args.seed, *tokens)
    if _STATE["collect"]:
        _STATE["tasks"].append((key, df, value_col, n, seed))
        return {"spearman": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n_subjects": 0, "n_pairs": 0,
                "n_bootstrap": n}
    return base.bootstrap_row(df, value_col, n, np.random.default_rng(seed), bm)


def paired_bootstrap(df: pd.DataFrame, col_a: str, col_b: str, n_bootstrap: int, rng, bm) -> dict:
    """Spearman(gt, a) - Spearman(gt, b) with CI, on the same subject-level bootstrap replicates.

    Resampling identical to ``weighted_bootstrap_spearman`` (scripts/compute_bootstrap_ci.py):
    subjects drawn with replacement, weight of a pair = product of the counts of its two
    subjects, rows repeated by the weight. The only change is that there are two columns.
    """
    w = df.loc[:, ["subject_a", "subject_b", "gt_distance", col_a, col_b]].copy()
    for c in ("gt_distance", col_a, col_b):
        w[c] = pd.to_numeric(w[c], errors="coerce")
    w = w[np.isfinite(w["gt_distance"]) & np.isfinite(w[col_a]) & np.isfinite(w[col_b])]
    w = w[w["subject_a"].astype(str) != w["subject_b"].astype(str)]
    subjects = np.array(sorted(set(w["subject_a"].astype(str)) | set(w["subject_b"].astype(str))))
    s2i = {s: i for i, s in enumerate(subjects)}
    sa = w["subject_a"].astype(str).map(s2i).to_numpy(np.int32)
    sb = w["subject_b"].astype(str).map(s2i).to_numpy(np.int32)
    gt, a, b = (w[c].to_numpy(np.float64) for c in ("gt_distance", col_a, col_b))
    pa, pb = bm.finite_spearman(gt, a), bm.finite_spearman(gt, b)
    diffs = []
    for _ in range(n_bootstrap):
        counts = np.bincount(rng.integers(0, len(subjects), size=len(subjects)), minlength=len(subjects))
        wt = counts[sa].astype(np.int64) * counts[sb].astype(np.int64)
        keep = wt > 0
        if int(keep.sum()) < 3:
            continue
        x = np.repeat(gt[keep], wt[keep])
        d = bm.finite_spearman(x, np.repeat(a[keep], wt[keep])) - bm.finite_spearman(x, np.repeat(b[keep], wt[keep]))
        if np.isfinite(d):
            diffs.append(d)
    diffs = np.asarray(diffs)
    lo, hi = (np.percentile(diffs, [2.5, 97.5]) if len(diffs) else (np.nan, np.nan))
    return {"a": pa, "b": pb, "diff": pa - pb, "ci_low": float(lo), "ci_high": float(hi),
            "p_boot_le0": float((diffs <= 0).mean()) if len(diffs) else np.nan,
            "n_subjects": len(subjects), "n_pairs": len(w), "n_bootstrap": len(diffs)}


def pboot(df: pd.DataFrame, col_a: str, col_b: str, args, bm, *tokens: str) -> dict:
    key = ("paired", col_a, col_b, args.n_bootstrap) + tokens
    if key in _STATE["cache"]:
        return _STATE["cache"][key]
    seed = base.stable_seed(args.seed, "paired", *tokens)
    if _STATE["collect"]:
        _STATE["tasks"].append((key, df, (col_a, col_b), args.n_bootstrap, seed))
        return {"a": np.nan, "b": np.nan, "diff": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                "p_boot_le0": np.nan, "n_subjects": 0, "n_pairs": 0, "n_bootstrap": 0}
    return paired_bootstrap(df, col_a, col_b, args.n_bootstrap, np.random.default_rng(seed), bm)


def _boot_task(task):
    global _BM
    if _BM is None:
        _BM = base.load_bootstrap_module()
    key, df, value_col, n, seed = task
    rng = np.random.default_rng(seed)
    if isinstance(value_col, tuple):
        return key, paired_bootstrap(df, value_col[0], value_col[1], n, rng, _BM)
    return key, base.bootstrap_row(df, value_col, n, rng, _BM)


def run_boot_tasks(n_workers: int) -> None:
    import multiprocessing as mp

    tasks = _STATE["tasks"]
    print(f"[zs-sum] {len(tasks)} bootstraps on {n_workers} processes", flush=True)
    with mp.get_context("fork").Pool(n_workers) as pool:
        for key, res in pool.imap_unordered(_boot_task, tasks):
            _STATE["cache"][key] = res
    _STATE["tasks"] = []


def arm_tables(args, bm, gts, variant: str = "") -> tuple:
    cells, topo, subjects, sources, pms = [], [], {}, {}, {}
    for arm in ARMS:
        name = arm + variant
        src = arm_sources(args.runs, name)
        sources[arm] = src["source"]
        want = os.environ.get(ARM_CKPT_ENV[arm])
        payload = None
        if src["ranking"] is not None:
            payload = json.loads((src["ranking"] / "ranking_summary.json").read_text())
            if want and os.path.realpath(payload["checkpoint"]) != os.path.realpath(want):
                raise SystemExit(f"{arm}: checkpoint {payload['checkpoint']} != {want}")
        key = dict(l.split("=", 1) for l in (src["topology"].parent / "eval_key.txt").read_text().splitlines()
                   if "=" in l)
        if want and os.path.realpath(key["ckpt"]) != os.path.realpath(want):
            raise SystemExit(f"{arm}: breakdown with checkpoint {key['ckpt']} != {want}")
        ranking = {} if payload is None else {row["scenario"]: row for row in payload["rows"]}
        pm_max = base.read_pair_metrics(src["topology"])  # reads <stage>/topology/*/pair_metrics.csv by itself
        seen = sorted(set(pm_max["subject_a"].astype(str)) | set(pm_max["subject_b"].astype(str)))
        subjects[arm] = seen if payload is None else sorted(set(payload["selected_subjects"]))
        staged_file = next(p for p in (args.runs / name / "subjects.json",
                                       args.runs / f"{name}_topology" / "subjects.json") if p.exists())
        staged = json.loads(staged_file.read_text())["subjects"]
        if seen != subjects[arm] or sorted(staged) != subjects[arm]:
            raise SystemExit(f"{name}: pair_metrics, ranking and zs_stage look at different subjects")
        keys = ["subject_a", "subject_b", "topology_a", "topology_b"]
        if pm_max.duplicated(keys).any():
            raise SystemExit(f"{name}: duplicate rows in pair_metrics for {keys}")
        pms[arm] = pm_max

        for gt_tag in GTS:
            pm = pm_max if gt_tag == "maxabs" else with_gt(pm_max, gts["coef"])
            per_sp = (pm.groupby(["subject_a", "subject_b"], as_index=False)
                      [["gt_distance", "latent_distance", "raw_chamfer"]].mean())
            for scenario in ("clean", "mixed"):
                if scenario == "mixed" and (gt_tag != "maxabs" or "mixed" not in ranking):
                    continue  # the mixed: only the script's point, on the script's GT, if present (rms: no)
                row = ranking.get(scenario)
                out = {"model": arm, "gt": gt_tag, "protocol": "subject_pair_mean", "scenario": scenario,
                       "n_subjects": len(seen) if row is None else int(row["n_subjects"]),
                       "n_mesh_pairs": len(pm_max) if row is None else int(row["n_mesh_pairs"])}
                for metric, col in base.METRICS:
                    if scenario == "clean":
                        b = boot(per_sp, col, args, bm, arm, gt_tag, "spm_clean", metric)
                        point = (float(row[f"{metric}_spearman"]) if gt_tag == "maxabs" and row is not None
                                 else b["spearman"])
                        out.update({f"{metric}_spearman": point, f"{metric}_ci_low": b["ci_low"],
                                    f"{metric}_ci_high": b["ci_high"], f"{metric}_point_check": b["spearman"]})
                    else:
                        out.update({f"{metric}_spearman": float(row[f"{metric}_spearman"]),
                                    f"{metric}_ci_low": np.nan, f"{metric}_ci_high": np.nan,
                                    f"{metric}_point_check": np.nan})
                cells.append(out)

            groups = [(f"{a}__to__{b}", sub) for (a, b), sub in pm.groupby(["topology_a", "topology_b"], sort=True)]
            groups.append(("all_cross", pm))
            groups.append(("nocrop_cross", pm[pm["topology_a"].ne("crop") & pm["topology_b"].ne("crop")]))
            for group, sub in groups:
                # CI only on the aggregates: the 30 cells per topology pair go into the table
                # as a point, and a bootstrap each would cost 30x the rest.
                n_b = None if group in ("all_cross", "nocrop_cross") else 0
                res = {metric: boot(sub, col, args, bm, arm, gt_tag, group, metric, n_bootstrap=n_b)
                       for metric, col in base.METRICS}
                for metric in res:
                    topo.append({"model": arm, "gt": gt_tag, "topology_pair": group, "metric": metric, **res[metric]})
                if group in ("all_cross", "nocrop_cross"):
                    out = {"model": arm, "gt": gt_tag, "protocol": f"mesh_pair_{group}", "scenario": "clean",
                           "n_subjects": res["latent"]["n_subjects"], "n_mesh_pairs": res["latent"]["n_pairs"]}
                    for metric in res:
                        out.update({f"{metric}_spearman": res[metric]["spearman"],
                                    f"{metric}_ci_low": res[metric]["ci_low"],
                                    f"{metric}_ci_high": res[metric]["ci_high"], f"{metric}_point_check": np.nan})
                    cells.append(out)
                    if not _STATE["collect"]:
                        print(f"[zs-sum] {arm:<9} gt={gt_tag:<6} {group:<12} "
                              f"latent={res['latent']['spearman']:.4f} "
                              f"[{res['latent']['ci_low']:.3f},{res['latent']['ci_high']:.3f}] "
                              f"chamfer={res['chamfer']['spearman']:.4f} n_pairs={res['latent']['n_pairs']}",
                              flush=True)
    table = pd.DataFrame(cells)
    table["delta_spearman"] = table["latent_spearman"] - table["chamfer_spearman"]
    return table, pd.DataFrame(topo), subjects, sources, pms


# ---------------------------------------------------------------- paired differences

PAIR_KEYS = ["subject_a", "subject_b", "topology_a", "topology_b"]
SCENARIOS = ("all_cross", "nocrop_cross", "subject_pair_mean")


def scenario_frame(df: pd.DataFrame, scenario: str, cols: list[str]) -> pd.DataFrame:
    if scenario == "all_cross":
        return df
    if scenario == "nocrop_cross":
        return df[df["topology_a"].ne("crop") & df["topology_b"].ne("crop")]
    return df.groupby(["subject_a", "subject_b"], as_index=False)[["gt_distance"] + cols].mean()


def merge_arms(pa: pd.DataFrame, pb: pd.DataFrame, col: str, ta: str, tb: str) -> pd.DataFrame:
    """Aligned rows (same subjects, same topologies) with ``col`` of the two sides in ``<col>_<ta>``/``_<tb>``."""
    m = pa[PAIR_KEYS + ["gt_distance", col]].merge(pb[PAIR_KEYS + ["gt_distance", col]], on=PAIR_KEYS,
                                                   suffixes=(f"_{ta}", f"_{tb}"), validate="one_to_one")
    if len(m) != len(pa) or len(m) != len(pb):
        raise SystemExit(f"{ta} / {tb}: rows not aligned ({len(pa)}, {len(pb)}, common {len(m)})")
    if not np.allclose(m[f"gt_distance_{ta}"], m[f"gt_distance_{tb}"]):
        raise SystemExit(f"{ta} / {tb}: different GT on the same rows")
    return m.rename(columns={f"gt_distance_{ta}": "gt_distance"}).drop(columns=[f"gt_distance_{tb}"])


def paired_tables(args, bm, gts, pms: dict, base_pms: dict | None) -> pd.DataFrame:
    rows = []
    for gt_tag in GTS:
        conv = (lambda d: d) if gt_tag == "maxabs" else (lambda d: with_gt(d, gts["coef"]))
        specs = []  # (comparison, frame with the two columns, col_a, col_b, columns to average)
        for arm in ARMS:
            specs.append((f"{ARM_LABEL[arm]} - Chamfer eval", conv(pms[arm]), "latent_distance", "raw_chamfer",
                          ["latent_distance", "raw_chamfer"]))
        for x, y in (("joint", "ict_only"), ("joint", "bfm_only")):
            m = conv(merge_arms(pms[x], pms[y], "latent_distance", x, y))
            specs.append((f"{ARM_LABEL[x]} - {ARM_LABEL[y]}", m, f"latent_distance_{x}", f"latent_distance_{y}",
                          [f"latent_distance_{x}", f"latent_distance_{y}"]))
        if base_pms is not None:
            for arm in ARMS:
                m = conv(merge_arms(pms[arm], base_pms[arm], "latent_distance", "var", "base"))
                specs.append((f"{ARM_LABEL[arm]}: variant - base", m, "latent_distance_var", "latent_distance_base",
                              ["latent_distance_var", "latent_distance_base"]))
        for name, df, ca, cb, cols in specs:
            for scenario in SCENARIOS:
                r = pboot(scenario_frame(df, scenario, cols), ca, cb, args, bm, args.variant, gt_tag, name, scenario)
                rows.append({"gt": gt_tag, "comparison": name, "scenario": scenario, **r})
    return pd.DataFrame(rows)


def chamfer_vs_base(pms: dict, base_pms: dict) -> pd.DataFrame:
    """Sanity check of the variant: the Chamfer eval must not change, row by row."""
    rows = []
    for arm in ARMS:
        m = merge_arms(pms[arm], base_pms[arm], "raw_chamfer", "var", "base")
        d = (m["raw_chamfer_var"] - m["raw_chamfer_base"]).abs()
        rel = d / m["raw_chamfer_base"].abs().clip(lower=1e-12)
        rows.append({"model": arm, "n_rows": len(m), "max_abs_diff": float(d.max()),
                     "max_rel_diff": float(rel.max()), "n_rows_rel_gt_1e-4": int((rel > 1e-4).sum())})
    return pd.DataFrame(rows)


# -------------------------------------------------------------------------- baseline

def baseline_table(args, bm, gts) -> tuple[pd.DataFrame, list[str]]:
    root = args.runs / "baselines"
    rows, bl_subjects = [], None
    if not root.is_dir():
        return pd.DataFrame(), None  # domain "ict": the ICT baselines already exist (experiments/runs/outlineB)
    for metric in BL_METRICS:
        for setting in BL_SETTINGS:
            frames = []
            for ta, tb in common.setting_topology_pairs(setting):
                path = common.matrix_path(metric, ta, tb, root)
                if not path.exists():
                    # Incomplete baselines (e.g. another job is still writing them): table of the
                    # models without baselines, instead of failing.
                    print(f"[zs-sum] WARNING: incomplete baselines ({path} missing): section skipped", flush=True)
                    return pd.DataFrame(), None
                D, subj, _, _, _ = common.load_matrix(path)
                if bl_subjects is None:
                    bl_subjects = subj
                elif subj != bl_subjects:
                    raise SystemExit(f"{path}: subjects differ from the other matrices")
                i, j = common.subject_pair_indices(len(subj))
                names = np.asarray(subj)
                frames.append(pd.DataFrame({"subject_a": names[i], "subject_b": names[j],
                                            "topology_a": ta, "topology_b": tb, "gt_distance": 0.0,
                                            metric: D[i, j]}))
            df = pd.concat(frames, ignore_index=True)
            for gt_tag in GTS:
                b = boot(with_gt(df, gts[gt_tag]), metric, args, bm, "bl", metric, setting, gt_tag)
                rows.append({"metric": metric, "setting": setting, "gt": gt_tag,
                             "n_nan": int(df[metric].isna().sum()), **b})
                if not _STATE["collect"]:
                    print(f"[zs-sum] bl {metric:<18} {setting:<22} gt={gt_tag:<6} "
                          f"{b['spearman']:.4f} [{b['ci_low']:.3f},{b['ci_high']:.3f}] n={b['n_pairs']}", flush=True)
    return pd.DataFrame(rows), bl_subjects


# --------------------------------------------------------------------------- markdown

def fmt_ci(point: float, low: float, high: float) -> str:
    if not np.isfinite(low):
        return f"{point:.3f}"
    return f"{point:.3f} [{low:.2f}, {high:.2f}]"


def model_grid(table: pd.DataFrame, protocol: str, scenario: str) -> str:
    lines = ["| model | latent (GT maxabs) | chamfer eval (GT maxabs) | latent (GT coef) | chamfer eval (GT coef) |",
             "| --- | --- | --- | --- | --- |"]
    for arm in ARMS:
        cells = [ARM_LABEL[arm]]
        for gt_tag in GTS:
            sel = table[(table["model"] == arm) & (table["gt"] == gt_tag) & (table["protocol"] == protocol)
                        & (table["scenario"] == scenario)]
            if sel.empty:
                cells += ["-", "-"]
                continue
            r = sel.iloc[0]
            cells += [fmt_ci(r.latent_spearman, r.latent_ci_low, r.latent_ci_high),
                      fmt_ci(r.chamfer_spearman, r.chamfer_ci_low, r.chamfer_ci_high)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def ws2_reference(path: Path) -> str:
    """The same cells on ICT (WS2 table), to read the new domain next to a seen/unseen one."""
    if not path.exists():
        return "(WS2 table not found)"
    t = pd.read_csv(path)
    t = t[t["domain"].eq("ict") & t["scenario"].eq("clean")]
    lines = ["| model | ICT mesh-pair all cross, latent | ICT nocrop, latent | ICT subject-pair-mean, latent |",
             "| --- | --- | --- | --- |"]
    for arm in ARMS:
        cells = [ARM_LABEL[arm]]
        for proto in ("mesh_pair_all_cross", "mesh_pair_nocrop_cross", "subject_pair_mean"):
            sel = t[(t["model"] == arm) & (t["protocol"] == proto)]
            cells.append("-" if sel.empty else fmt_ci(sel.iloc[0].latent_spearman, sel.iloc[0].latent_ci_low,
                                                     sel.iloc[0].latent_ci_high))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def topology_matrix(topo: pd.DataFrame, arm: str, metric: str) -> str:
    sub = topo[(topo["model"] == arm) & (topo["metric"] == metric) & (topo["gt"] == "maxabs")]
    value = {r.topology_pair: r.spearman for r in sub.itertuples()}
    lines = ["| A \\ B | " + " | ".join(TOPOLOGIES) + " |", "| --- |" + " --- |" * len(TOPOLOGIES)]
    for a in TOPOLOGIES:
        cells = [a] + ["-" if a == b else f"{value.get(f'{a}__to__{b}', np.nan):.3f}" for b in TOPOLOGIES]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def paired_md(paired: pd.DataFrame, comparisons: list[str]) -> str:
    lines = ["| comparison | scenario | GT maxabs: difference [95% CI] (a / b) | P(boot <= 0) | GT coef: difference [95% CI] |",
             "| --- | --- | --- | --- | --- |"]
    for name in comparisons:
        for scenario in SCENARIOS:
            r = {g: paired[(paired["comparison"] == name) & (paired["scenario"] == scenario) & (paired["gt"] == g)]
                 for g in GTS}
            if r["maxabs"].empty:
                continue
            m, c = r["maxabs"].iloc[0], r["coef"].iloc[0]
            lines.append(f"| {name} | {scenario} | {m['diff']:+.3f} [{m['ci_low']:+.3f}, {m['ci_high']:+.3f}] "
                         f"({m['a']:.3f} / {m['b']:.3f}) | {m['p_boot_le0']:.3f} | "
                         f"{c['diff']:+.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] |")
    return "\n".join(lines)


def write_markdown(path: Path, table, topo, bl, checks, meta, args, paired, cham=None) -> None:
    title = f"# Zero-shot on a never-seen 3DMM: {args.label}" + (f", variant `{args.variant}`" if args.variant else "")
    parts = [
        f"{title}\n",
        f"Models: BFM+ICT joint (job <job>), BFM-only (<job>), ICT-only (<job>): the same "
        f"as the WS2 table, seed 1234, v1 recipe, unit-area operators. None has seen {args.label}. "
        f"Data: {meta['n_identities']} identities from the 3DMM `{meta['model_file']}` "
        f"(sha256 {meta['model_sha256'][:12]}..), {meta['n_shape']} modes, z ~ N(0,1) without truncation, "
        f"seed {meta['seed']}; scale: {meta['model']['scaling']}. Region: "
        f"{meta['model'].get('region', '`mask_face` of the .mat')}, "
        f"{meta['n_verts']} vertices / {meta['n_faces']} triangles (whole model "
        f"{meta['model']['n_verts_head']} vertices). Same 6 topologies and same operators as ICT "
        f"(computed on /tmp in the eval job, for the evaluated subjects only). "
        f"Evaluated {meta['n_eval']} subjects drawn from the pool with `rebuild_subject_split` seed 1234, "
        f"the same for the three models and for the baselines. 95% subject-level bootstrap CI, "
        f"{args.n_bootstrap} resamplings. Results from `{args.runs}`.\n",
        "GT `maxabs` = ICT protocol (vertex-mean-L2 between the `original` meshes after the maxabs normalization, "
        "that of `datasets/ICT/train_ready/gt_matrix.npz`). GT `coef` = L2 distance between the standardized identity "
        f"coefficients z. Spearman between the two GTs on the pool: {meta['spearman_coef_vs_maxabs']:.3f}.\n",
        "## Mesh-pair cross-topology, clean (protocol of the zero-shot 0.301)\n",
        model_grid(table, "mesh_pair_all_cross", "clean"),
        "\n### Without crop (column of Table 2 of the paper)\n",
        model_grid(table, "mesh_pair_nocrop_cross", "clean"),
        "\n## Subject-pair-mean (ranking script), clean\n",
        model_grid(table, "subject_pair_mean", "clean"),
        "\n## Subject-pair-mean, mixed (point only, script GT only)\n",
        model_grid(table, "subject_pair_mean", "mixed"),
        "\n## Paired differences (same subject-level bootstrap replicates)\n",
        "Difference of the Spearman correlations with the GT, a - b, 95% CI on the same 1000 replicates; P(boot <= 0) is the "
        "fraction of replicates with difference <= 0. Scenarios: `all_cross` = 30 ordered pairs of topologies, "
        "`nocrop_cross` = 20, `subject_pair_mean` = mean per subject pair over the 30 (clean).\n",
        paired_md(paired, [c for c in dict.fromkeys(paired["comparison"]) if "variant" not in c]),
    ]
    if args.variant:
        parts += [f"\n## Effect of the variant `{args.variant}` (variant - base, same arm, paired)\n",
                  paired_md(paired, [c for c in dict.fromkeys(paired["comparison"]) if "variant" in c]),
                  "\nSanity check: Chamfer eval of the variant against that of the base, row by row "
                  "(it must be identical: the Chamfer depends neither on the frame nor on the re-framing of the model).\n",
                  base.md_table(cham, list(cham.columns), floats=6)]
    parts += ["\n## Reference: the same cells on ICT (WS2 table)\n", ws2_reference(args.ws2)]
    if bl is not None and not bl.empty:
        parts.append("\n## Geometric baselines (faceBench pipeline, same subjects)\n")
        if args.variant:
            parts.append("The baselines are those of the base: alignment and Chamfer on maxabs-normalized meshes, "
                         "invariant to the change of frame (same transformation on the two meshes).\n")
        lines = ["| method | setting | GT maxabs | GT coef | NaN |", "| --- | --- | --- | --- | --- |"]
        for metric in BL_METRICS:
            for setting in BL_SETTINGS:
                r = {g: bl[(bl["metric"] == metric) & (bl["setting"] == setting) & (bl["gt"] == g)].iloc[0] for g in GTS}
                lines.append(f"| {BL_LABEL[metric]} | {setting} | {fmt_ci(r['maxabs'].spearman, r['maxabs'].ci_low, r['maxabs'].ci_high)} | "
                             f"{fmt_ci(r['coef'].spearman, r['coef'].ci_low, r['coef'].ci_high)} | {r['maxabs'].n_nan} |")
        parts.append("\n".join(lines))
        parts.append("\n`chamfer eval` in the model tables is the Chamfer of the eval scripts (mean of the "
                     "squared distances over all vertices); the `Chamfer (faceBench)` row above is that "
                     "of Table 2 (4096 sampled points). `all_cross_topology` = the 30 ordered cross pairs.\n")
    parts.append("\n## Checks\n")
    parts.append(base.md_table(pd.DataFrame(checks), list(checks[0].keys()), floats=4))
    parts.append(f"\nSubjects: identical in the three arms (and in the baselines, if present) = {meta['same_subjects']} "
                 f"({meta['n_eval']}, first {', '.join(meta['subjects'][:3])}).\n")
    parts.append("\nSources of the arms: " + "; ".join(f"{ARM_LABEL[a]}: {meta['sources'][a]}" for a in ARMS)
                 + ".\n")
    parts.append("\n## Matrices per topology pair (clean, mesh-pair, GT maxabs; rows A, columns B)\n")
    parts.append("POINT ONLY, without CI: for the 30 cells n_bootstrap=0 (the CIs are on the aggregates above).\n")
    for arm in ARMS:
        parts.append(f"\n### {ARM_LABEL[arm]}, latent\n")
        parts.append(topology_matrix(topo, arm, "latent"))
    parts.append("\n### Chamfer eval (equal for the three arms up to the sample: the joint one is reported)\n")
    parts.append(topology_matrix(topo, "joint", "chamfer"))
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    global ARMS
    args = parse_args()
    extra = discover_scale_arms(args.runs, args.variant or "")
    if extra:
        ARMS = ARMS + extra
        print(f"[zs-sum] optional arms with results: {extra}", flush=True)
    bm = base.load_bootstrap_module()
    gts = {"maxabs": load_gt(args.gt), "coef": load_gt(args.gt_coef)}
    checks = gt_checks(gts)
    for c in checks:
        print(f"[zs-sum] GT {c}", flush=True)
        if c["diag_max_abs"] != 0.0 or not c["offdiag_std"] > 0 or not c["offdiag_min"] > 0:
            raise SystemExit(f"invalid GT: {c}")

    _STATE["collect"] = True
    # Of the base only the pair_metrics are needed: in collect mode arm_tables computes nothing,
    # and the tasks collected for the base are thrown away.
    base_pms = arm_tables(args, bm, gts, "")[4] if args.variant else None
    _STATE["tasks"] = []
    pms = arm_tables(args, bm, gts, args.variant)[4]
    baseline_table(args, bm, gts)
    paired_tables(args, bm, gts, pms, base_pms)
    _STATE["collect"] = False
    run_boot_tasks(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    table, topo, subjects, sources, pms = arm_tables(args, bm, gts, args.variant)
    bl, bl_subjects = baseline_table(args, bm, gts)
    paired = paired_tables(args, bm, gts, pms, base_pms)
    cham = chamfer_vs_base(pms, base_pms) if base_pms is not None else None
    same = all(subjects[a] == subjects["joint"] for a in ARMS) and (
        bl_subjects is None or sorted(bl_subjects) == subjects["joint"])

    ident = json.loads((args.root / "identities" / "manifest.json").read_text())
    gtman = json.loads((args.root / "gt" / "manifest.json").read_text())
    meta = {**ident, "n_eval": len(subjects["joint"]), "subjects": subjects["joint"], "same_subjects": same,
            "sources": sources,
            "spearman_coef_vs_maxabs": gtman["spearman_coef_vs_maxabs"]}

    out = args.summary_dir
    out.mkdir(parents=True, exist_ok=True)
    v = args.variant
    table.to_csv(out / f"table_cells{v}.csv", index=False)
    topo.to_csv(out / f"topology_pairs{v}.csv", index=False)
    paired.to_csv(out / f"paired{v}.csv", index=False)
    if cham is not None:
        cham.to_csv(out / f"chamfer_vs_base{v}.csv", index=False)
        print(f"[zs-sum] Chamfer variant vs base:\n{cham.to_string(index=False)}", flush=True)
    if bl is not None and not bl.empty:
        bl.to_csv(out / f"baselines{v}.csv", index=False)
    pd.DataFrame(checks).to_csv(out / f"gt_checks{v}.csv", index=False)
    write_markdown(out / f"summary{v}.md", table, topo, bl, checks, meta, args, paired, cham)
    print(f"[zs-sum] subjects identical across arms and baselines: {same}", flush=True)
    print(f"[zs-sum] wrote {out / f'summary{v}.md'}", flush=True)
    if not same:
        raise SystemExit("the three arms and the baselines do not look at the same subjects")


if __name__ == "__main__":
    main()

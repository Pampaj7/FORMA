#!/usr/bin/env python3
"""Topology invariance and ranking stability AS A FUNCTION OF TRAINING STEPS (DESCRIPTIVE, post hoc).

Hypothesis of the authors to test: "Compact generalizes better to the change of topology because it had a short training;
the large models with long trainings specialize and lose the invariance". Test: the same metrics on the intermediate EMA
checkpoints of the same runs.

    v3_work/unified_gt/run.sh experiments/invariance_vs_steps/ivs.py run --model open --epoch 24 --workers 32   (one checkpoint)
    v3_work/unified_gt/run.sh experiments/invariance_vs_steps/ivs.py list                                       (the checkpoints)
    v3_work/unified_gt/run.sh experiments/invariance_vs_steps/ivs.py report                                     (figures, results.md)
    ... ivs.py run --model <label> --epoch 40 --run-dir <run> --seen gnm,ict,flame2023 --out <dir> --bench xdisc
        (any run with monitor/heldout.jsonl, e.g. experiments/backbone_ablation; --bench xdisc: cross-discretization only)

Models and checkpoints (``MODELS``): FORMA-Open (release_open, 1,000 steps per epoch), FORMA-Full (main_a100), pilots S and
M (scaling_pilot, open_core sources, no crop, expressions 0.7, reuse <= 4), FORMA-Compact s1234 (C3F, 293 steps per
epoch: e036 and e072 = 10,548 and 21,096 steps).

Calibration: c of each checkpoint from the held-out monitor (``monitor/heldout.jsonl``: ``c_over_unit`` = c / unit of the
SR GT, the quantity that multiplies ||u|| x dp_per_unit as in ``massive_eval/calib``; dp_per_unit = c / c_over_unit). Compact:
c_median of ``factorized_calibration.csv`` (e072; e036 has no monitor: same c as e072, declared). In addition the same
FIXED c for all (0.4053, Compact s1234) and d_P, which does not depend on c: they separate the effect of the calibration.
Outward normals as in the paper (the meshes of the two benchmarks already have them).

Metrics per checkpoint (FR with d_F and d_F at fixed c, SR with d_P; HIFI3D and FaceScape):
  * cross-template (``experiments/cross_template``, common and full-patch variants, E4c exclusions): ``ct_eval.evaluate`` with
    the checkpoint's encoder: delta cross - same-transferred (all and unseen templates), invariance AUC and rank-1
    (all blocks and unseen); ranking stability (``experiments/rank_stability/rs.py``: Spearman and overlap@10,
    reference the native template);
  * cross-discretization: the 5 no-crop variants of the benchmark views (original, remesh, down8k, up60k,
    noisy; 100 subjects), embeddings from the meshes in mm (``blmm.to_mm``); delta Spearman different - same (replicas per
    subject as in ``ct_eval``) and ranking stability (reference original).
Outputs: ``experiments/runs/evidence/invariance_vs_steps/rows/<model>_e<epoch>.csv`` (one row per metric), ``results.md``,
``fig_<metric>.png``. Embeddings in ``datasets/CROSS_TEMPLATE/embeddings_ckpt/<label>/`` (local only).
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
REPO = THIS.parents[1]
for _p in (REPO / "experiments/cross_template", REPO / "experiments/rank_stability"):
    sys.path.insert(0, str(_p))

import ct_common as K  # noqa: E402
import ct_embed as CE  # noqa: E402
import ct_eval as E  # noqa: E402
import rs  # noqa: E402

OUT = REPO / "experiments/runs/evidence/invariance_vs_steps"
SOURCES = ("hifi3d", "facescape")
C_FIX = 0.4052667604991996                        # c_median of Compact s1234 (factorized_calibration.csv)
NOCROP = ("original", "remesh", "down8k", "up60k", "noisy")
RUN = {"open": "experiments/runs/massive_release/release_open", "full": "experiments/runs/massive_release/main_a100",
       "S": "experiments/runs/scaling_pilot/S", "M": "experiments/runs/scaling_pilot/M",
       "compact": "experiments/runs/evidence/trainer_v3/ablations/c3f_runs/factorized"}
MODELS = {"open": ((8, 24, 56, 120, 176, 230), 1000, {"gnm", "ict", "flame2023"}),
          "full": ((8, 40, 120, 200, 330), 1000, {"hifi3d", "bfm2019", "flame2023", "gnm", "ict"}),
          "S": ((8, 16, 24, 32, 40), 1000, {"gnm", "ict", "flame2023"}),
          "M": ((8, 16, 24, 32, 40), 1000, {"gnm", "ict", "flame2023"}),
          "compact": ((36, 72), 293, {"bfm", "ict", "gnm"})}
LABEL = {"open": "FORMA-Open", "full": "FORMA-Full", "S": "pilot S", "M": "pilot M", "compact": "FORMA-Compact s1234"}


def ckpt_of(model: str, epoch: int) -> Path:
    hits = sorted((REPO / RUN[model]).glob(f"runs/v3_*/checkpoints/epoch{epoch:03d}_ema.pth")) if model != "compact" \
        else sorted((REPO / RUN[model]).glob(f"v3_*/checkpoints/epoch{epoch:03d}_ema.pth"))
    if len(hits) != 1:
        raise SystemExit(f"{model} e{epoch}: {len(hits)} checkpoint")
    return hits[0]


def calib(model: str, epoch: int) -> dict:
    """c and dp_per_unit of the checkpoint, with the source."""
    if model == "compact":
        r = {x["key"]: x for x in csv.DictReader(open(CE.CALIB_CSV))}["factorized_s1234"]
        return {"c": float(r["c_median"]), "dp_per_unit": float(r["dp_per_unit"]),
                "c_source": "factorized_calibration.csv (e072)" + (", also used for e036" if epoch != 72 else "")}
    for line in open(REPO / RUN[model] / "monitor/heldout.jsonl"):
        r = json.loads(line)
        if r.get("ckpt", "").endswith(f"epoch{epoch:03d}_ema.pth") and "c_over_unit" in r:
            return {"c": float(r["c_over_unit"]), "dp_per_unit": float(r["c"]) / float(r["c_over_unit"]),
                    "c_source": "monitor/heldout.jsonl c_over_unit"}
    raise SystemExit(f"{model} e{epoch}: no c in the monitor")


# ----------------------------------------------------------------------------------------- embedding

def setup(model: str, epoch: int) -> tuple[str, dict]:
    lab = f"ivs_{model}_e{epoch:03d}"
    cal = {"checkpoint": str(ckpt_of(model, epoch)), **calib(model, epoch)}
    CE.calibrations = lambda: {lab: cal}
    CE.MODELS = (lab,)
    CE.EMB_DIR = K.DATA / "embeddings_ckpt" / lab
    E.ENC = (lab,)
    E.DECLARED["dFfix"] = ("fr",)
    K.SEEN[lab] = MODELS[model][2]
    return lab, cal


def _xd_task(task: tuple) -> tuple:
    import blmm
    view, sid, topo = task
    V, F = blmm.load_raw(blmm.mesh_path(view, sid, topo))
    z = CE.embed_mesh(blmm.to_mm(view, V), F, f"{sid}__{topo}")
    return f"{sid}__{topo}", z[CE.MODELS[0]]


def embed_xdisc(lab: str, source: str, workers: int) -> dict:
    """Embeddings of the 5 no-crop variants of the benchmark view (cached per label and source)."""
    out = CE.EMB_DIR / f"xdisc_{source}.npz"
    if out.exists():
        with np.load(out) as z:
            return dict(zip(map(str, z["names"]), z["Z"]))
    view = K.SOURCES[source][0]
    tasks = [(view, s, t) for s in K.subjects(source) for t in NOCROP]
    CE.load_models()
    with mp.get_context("fork").Pool(workers) as pool:
        res = pool.map(_xd_task, tasks, chunksize=4)
    K.C.save_npz(out, names=np.asarray([n for n, _ in res]), Z=np.stack([z for _, z in res]))
    return dict(res)


def distances(Z: np.ndarray, cal: dict) -> dict:
    S, U = np.exp(Z[:, 0]), Z[:, 1:]
    sq = (U ** 2).sum(1)
    dP = np.sqrt(np.clip(sq[:, None] + sq[None, :] - 2.0 * U @ U.T, 0.0, None)) * cal["dp_per_unit"]
    np.fill_diagonal(dP, 0.0)
    f = lambda c: np.sqrt((S[:, None] - S[None, :]) ** 2 + S[:, None] * S[None, :] * (c * dP) ** 2)  # noqa: E731
    return {"dF": f(cal["c"]), "dFfix": f(C_FIX), "dP": dP}


def patched_readings(lab: str, cal: dict):
    orig = E.readings

    def readings(source, variant, names):
        enc, E.ENC = E.ENC, ()
        R, RO = orig(source, variant, names)          # only the geometric methods (ICP, NICP, NoW)
        E.ENC = enc
        with np.load(CE.EMB_DIR / f"{source}_{variant}.npz") as z:
            pos = {str(s): k for k, s in enumerate(z["names"])}
            Z = z[f"Z_{lab}"].astype(np.float64)[[pos[n] for n in names]]
        for k, M in distances(Z, cal).items():
            R[f"{lab}|{k}"] = M
        return R, RO
    return readings


# -------------------------------------------------------------------------------------------- metrics

def row(base: dict, metric: str, v: float, lo: float = np.nan, hi: float = np.nan, **kw) -> dict:
    return {**base, **kw, "metric": metric, "value": float(v), "lo": float(lo), "hi": float(hi)}


def xtemplate_rows(lab: str, cal: dict, base: dict, workers: int) -> list:
    E.readings = patched_readings(lab, cal)
    out = []
    for source in SOURCES:
        for variant in K.VARIANTS:
            r = E.evaluate(source, variant, True, workers)
            b = {**base, "bench": "xtemplate", "source": source, "variant": variant}
            de = pd.DataFrame(r["deltas"])
            iv = pd.DataFrame(r["invariance"])
            for rd, g in (("dF", "fr"), ("dFfix", "fr"), ("dP", "sr")):
                m = f"{lab}|{rd}"
                for name, a, bb in (("delta_cross_same_transfer", "cross", "same_transfer"),
                                    ("delta_unseen", f"cross_unseen:{lab}", f"same_transfer_unseen:{lab}")):
                    q = de[(de.method == m) & (de["gt"] == g) & (de.set == a) & (de.vs == bb)]
                    if len(q):
                        out.append(row(b, name, q.delta.iloc[0], q.lo.iloc[0], q.hi.iloc[0], reading=rd))
                for qn, tag in (("ALL", "tutti"), (f"unseen:{lab}", "unseen")):
                    q = iv[(iv.method == m) & (iv["query"] == qn) & (iv.gallery == "ALL")]
                    if len(q):
                        for k in ("auc", "rank1"):
                            out.append(row(b, f"{k}_{tag}", q[k].iloc[0], q[f"{k}_lo"].iloc[0], q[f"{k}_hi"].iloc[0],
                                           reading=rd))
            # ranking stability (rs.py), reference the native template, all template pairs
            names, _ = E.mesh_list(source, variant, True)
            R, _ = E.readings(source, variant, names)
            keys = [tuple(n.split("__")) for n in names]
            pos = {k: i for i, k in enumerate(keys)}
            ids = sorted({s for s, _ in keys})
            tpls = sorted({t for _, t in keys})
            pairs = [(x, y) for x in tpls for y in tpls if x != y]
            cnt = rs.counts(len(ids))
            for rd in ("dF", "dFfix", "dP"):
                V = rs.method_values(R[f"{lab}|{rd}"], pos, ids, tpls, pairs, "ref_fixed", K.SOURCES[source][1])
                for k, met in ((0, "rs_spearman"), (2, "rs_overlap10")):
                    med, lo, hi, _ = rs.boot_median(V[:, k], cnt)
                    out.append(row(b, met, med, lo, hi, reading=rd))
            print(f"[ivs] {lab} {source}/{variant}: {r['controls']['seconds']:.0f}s", flush=True)
    return out


def xdisc_rows(lab: str, cal: dict, base: dict, workers: int) -> list:
    out = []
    for source in SOURCES:
        Zd = embed_xdisc(lab, source, workers)
        ids = K.subjects(source)
        keys = [(s, t) for s in ids for t in NOCROP]
        pos = {k: i for i, k in enumerate(keys)}
        Z = np.stack([Zd[f"{s}__{t}"] for s, t in keys]).astype(np.float64)
        Dm = distances(Z, cal)
        gt = E.load_gt(K.SOURCES[source][2], ids)
        si = np.asarray([ids.index(s) for s, _ in keys])
        tp = np.asarray([t for _, t in keys])
        ia, ib = np.triu_indices(len(keys), 1)
        sa, sb = si[ia], si[ib]
        keep = sa != sb
        ia, ib, sa, sb = ia[keep], ib[keep], sa[keep], sb[keep]
        sets = [np.flatnonzero(tp[ia] != tp[ib]), np.flatnonzero(tp[ia] == tp[ib])]       # different, same
        cnt = E.counts(len(ids), K.SOURCES[source][3])
        G = {g: gt[g][sa, sb] for g in ("fr", "sr")}
        reads = ("dF", "dFfix", "dP")
        V = E.spearman_reps([Dm[r][ia, ib] for r in reads], G, sa, sb, cnt, sets, workers)   # (reps, 2, 2, 3)
        b = {**base, "bench": "xdisc", "source": source, "variant": "5 varianti without crop"}
        for mi, rd in enumerate(reads):
            gi = 1 if rd == "dP" else 0
            d = V[:, 0, gi, mi] - V[:, 1, gi, mi]
            lo, hi = E.ci(d)
            out.append(row(b, "delta_different_stessa", d[0], lo, hi, reading=rd))
            for si_, nm in ((0, "spearman_different"), (1, "spearman_stessa")):
                v = V[:, si_, gi, mi]
                lo, hi = E.ci(v)
                out.append(row(b, nm, v[0], lo, hi, reading=rd))
            Vr = rs.method_values(Dm[rd], pos, ids, list(NOCROP), [(x, y) for x in NOCROP for y in NOCROP if x != y],
                                  "ref_fixed", "original")
            rc = rs.counts(len(ids))
            for k, met in ((0, "rs_spearman"), (2, "rs_overlap10")):
                med, lo, hi, _ = rs.boot_median(Vr[:, k], rc)
                out.append(row(b, met, med, lo, hi, reading=rd))
        print(f"[ivs] {lab} xdisc {source} done", flush=True)
    return out


def run(model: str, epoch: int, workers: int, bench: str = "all") -> None:
    K.threads1()
    t0 = time.time()
    lab, cal = setup(model, epoch)
    steps = epoch * MODELS[model][1]
    base = {"model": model, "epoch": epoch, "steps": steps, "c": cal["c"], "dp_per_unit": cal["dp_per_unit"],
            "c_source": cal["c_source"], "checkpoint": str(Path(cal["checkpoint"]).relative_to(REPO))}
    print(f"[ivs] {lab}: {steps} steps, {cal}", flush=True)
    if bench == "xdisc":
        rows = xdisc_rows(lab, cal, base, workers)
    else:
        for s in SOURCES:
            for v in K.VARIANTS:
                CE.embed_source(s, v, workers)
        rows = xdisc_rows(lab, cal, base, workers) + xtemplate_rows(lab, cal, base, workers)
    (OUT / "rows").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "rows" / f"{model}_e{epoch:03d}.csv", index=False)
    print(f"[ivs] {lab}: {len(rows)} rows, {time.time() - t0:.0f}s", flush=True)


# --------------------------------------------------------------------------------------------- report

FIGS = [("xtemplate", "common", "delta_unseen", "dF", "delta cross - same-transf., unseen templates (FR, d_F)"),
        ("xtemplate", "common", "auc_tutti", "dF", "invariance AUC, common support (d_F)"),
        ("xtemplate", "common", "rank1_tutti", "dF", "invariance rank-1, common support (d_F)"),
        ("xtemplate", "common", "rs_spearman", "dF", "ranking stability (Spearman), common support (d_F)"),
        ("xtemplate", "common", "rs_overlap10", "dF", "overlap@10, common support (d_F)"),
        ("xtemplate", "full", "auc_tutti", "dF", "invariance AUC, full patch (d_F)"),
        ("xtemplate", "full", "rank1_tutti", "dF", "invariance rank-1, full patch (d_F)"),
        ("xtemplate", "full", "rs_spearman", "dF", "ranking stability, full patch (d_F)"),
        ("xdisc", "5 varianti without crop", "delta_different_stessa", "dF", "cross-discretization: delta different - same (FR, d_F)"),
        ("xdisc", "5 varianti without crop", "rs_spearman", "dF", "cross-discretization: ranking stability (d_F)"),
        ("xdisc", "5 varianti without crop", "spearman_stessa", "dF",
         "task accuracy: Spearman with the GT at equal discretization (FR, d_F)")]


def report() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = sorted((OUT / "rows").glob("*.csv"))
    if not files:
        raise SystemExit("no rows")
    D = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    colors = {"open": "#fb6a4a", "full": "#a50f15", "S": "#3182bd", "M": "#08519c", "compact": "#d62728"}
    for read in ("dF", "dFfix", "dP"):
        for bench, variant, metric, _, title in FIGS:
            fig, axs = plt.subplots(1, len(SOURCES), figsize=(5.2 * len(SOURCES), 3.6), squeeze=False)
            for ax, s in zip(axs[0], SOURCES):
                for m in MODELS:
                    q = D[(D.bench == bench) & (D.variant == variant) & (D.metric == metric) & (D.reading == read)
                          & (D.source == s) & (D.model == m)].sort_values("steps")
                    if q.empty:
                        continue
                    ax.plot(q.steps / 1000, q.value, "o-", color=colors[m], label=LABEL[m], ms=3)
                    ax.fill_between(q.steps / 1000, q.lo, q.hi, color=colors[m], alpha=0.15)
                ax.set_xscale("log")
                ax.set_xlabel("training steps (thousands, log)")
                ax.set_title(f"{s}", fontsize=9)
                ax.grid(alpha=0.3)
            axs[0][0].set_ylabel(metric)
            axs[0][-1].legend(fontsize=7)
            fig.suptitle(f"{title.replace('d_F', {'dF': 'd_F cal. of the checkpoint', 'dFfix': 'd_F at fixed c', 'dP': 'd_P'}[read])}", fontsize=9)
            fig.tight_layout()
            fig.savefig(OUT / f"fig_{bench}_{variant.split()[0]}_{metric}_{read}.png", dpi=110)
            plt.close(fig)
    L = ["# Invariance and ranking stability as a function of training steps (DESCRIPTIVE, post hoc)", "",
         "Code: `experiments/invariance_vs_steps/ivs.py` (docstring: models, checkpoints, calibration, metrics). Figures: "
         "`fig_<bench>_<variant>_<metric>_<reading>.png` (reading dF = c of the checkpoint, dFfix = fixed c 0.4053, dP).", ""]
    cal = D.drop_duplicates(["model", "epoch"])[["model", "epoch", "steps", "c", "dp_per_unit", "c_source"]]
    L += ["## Checkpoints and calibration", "", cal.sort_values(["model", "steps"]).to_markdown(index=False, floatfmt=".4f"), ""]
    for bench, variant, metric, _, title in FIGS:
        for read in ("dF", "dFfix", "dP"):
            q = D[(D.bench == bench) & (D.variant == variant) & (D.metric == metric) & (D.reading == read)]
            if q.empty:
                continue
            q = q.assign(cell=[f"{v:.3f} [{a:.3f}, {b:.3f}]" for v, a, b in zip(q.value, q.lo, q.hi)])
            P = q.pivot_table(index=["model", "steps"], columns="source", values="cell", aggfunc="first")
            L += [f"### {title} — reading {read}", "", P.to_markdown(), ""]
    md = OUT / "results.md"
    keep = md.read_text()[md.read_text().index("## Lettura"):] if md.exists() and "## Lettura" in md.read_text() else ""
    md.write_text("\n".join(L) + "\n" + keep)
    print(f"[ivs] {md}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("run", "list", "report"))
    p.add_argument("--model", default="")
    p.add_argument("--epoch", type=int, default=0)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--run-dir", default="", help="run outside MODELS (1,000 steps per epoch); --model is the label")
    p.add_argument("--seen", default="gnm,ict,flame2023", help="with --run-dir: templates seen in training")
    p.add_argument("--out", default="", help="output folder (default experiments/runs/evidence/invariance_vs_steps)")
    p.add_argument("--bench", default="all", choices=("all", "xdisc"))
    a = p.parse_args()
    global OUT
    if a.out:
        OUT = Path(a.out).resolve()
    if a.run_dir:
        RUN[a.model] = str(Path(a.run_dir).resolve())
        MODELS[a.model] = ((a.epoch,), 1000, set(a.seen.split(",")))
    if a.stage == "list":
        for m, (eps, _, _) in MODELS.items():
            for e in eps:
                print(m, e, ckpt_of(m, e).relative_to(REPO), calib(m, e))
    elif a.stage == "run":
        run(a.model, a.epoch, a.workers, a.bench)
    else:
        report()


if __name__ == "__main__":
    main()

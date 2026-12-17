#!/usr/bin/env python3
"""Any checkpoint (e.g. the ablations of the pilots: S, S+crop, ...) on the cross-template benchmark, in the two variants
(common support and whole patch). Reuses the existing meshes, exclusions, ICP and evaluation code; READS THE GTs.

    v3_work/unified_gt/run.sh experiments/cross_template/ct_ckpt.py --ckpt <run>/checkpoints/epochNNN_ema.pth --label S_crop \\
        --calib <json with c_median and dp_per_unit> --seen gnm,ict,flame2023 --workers 64
    (or --c 0.27 --dp-per-unit 0.2441 in place of --calib; job: CT_SCRIPT=ct_ckpt.py CT_ARGS="..." sbatch
    -c 64 --mem=200G experiments/cross_template/ct.sbatch)

``--seen``: connectivities seen in training by the checkpoint (names of ``ct_common.TEMPLATES``), for the "unseen" sets.
The c of the calibrated d_F must be fixed BEFORE (held-out set of the model, like ``massive_eval/calib``), never on these meshes.

Steps: (1) [s, u] embedding of all the meshes of every source and variant with ``ct_embed`` (same serving as the four
encoders of the paper: stream view, outward normals, CPU), cache ``datasets/CROSS_TEMPLATE/embeddings_ckpt/<label>/``
indexed with the sha1 of the meshes; (2) ``ct_eval.evaluate`` with the encoder ``<label>`` in place of the four (same
sets, deltas, invariance and replicates; ICP and NICP on template read from the existing matrices). Outputs in
``experiments/runs/evidence/cross_template/ckpt/<label>/``: ``spearman.csv``, ``deltas.csv``, ``invariance.csv``,
``summary.md`` (FR, cal. d_F: same/cross/delta and invariance in both variants, with the ICP alongside).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import ct_common as K
import ct_embed as CE
import ct_eval as E


def setup(a) -> dict:
    if a.calib:
        cal = json.loads(Path(a.calib).read_text())
        c, dpu = float(cal["c_median"]), float(cal["dp_per_unit"])
    else:
        if a.c is None or a.dp_per_unit is None:
            raise SystemExit("--calib or --c and --dp-per-unit is needed (c fixed beforehand, never on these meshes)")
        c, dpu = float(a.c), float(a.dp_per_unit)
    cal = {a.label: {"checkpoint": str(Path(a.ckpt).resolve()), "c": c, "dp_per_unit": dpu}}
    CE.calibrations = lambda: cal            # ct_embed.load_models and ct_eval.readings read from here
    CE.MODELS = (a.label,)
    CE.EMB_DIR = K.DATA / "embeddings_ckpt" / a.label
    E.ENC = (a.label,)
    K.SEEN[a.label] = set(t for t in a.seen.split(",") if t)
    bad = K.SEEN[a.label] - set(K.TEMPLATES)
    if bad:
        raise SystemExit(f"--seen: unknown templates {sorted(bad)}")
    return cal[a.label]


def patched_readings(label: str):
    """ct_eval.readings for the geometric methods only (no encoder of the paper) plus the encoder of the checkpoint."""
    orig = E.readings

    def readings(source, variant, names):
        enc, E.ENC = E.ENC, ()
        R, RO = orig(source, variant, names)          # ICP, NICP on template, NoW, sha1 checked
        E.ENC = enc
        cal = CE.calibrations()[label]
        with np.load(CE.EMB_DIR / f"{source}_{variant}.npz") as z:
            pos = {str(s): k for k, s in enumerate(z["names"])}
            for n in names:
                if str(z["hash"][pos[n]]) != K.mesh_hash(K.mesh_dir(source, variant) / f"{n}.npz"):
                    raise SystemExit(f"{n}: embedding of a changed mesh")
            Z = z[f"Z_{label}"].astype(np.float64)[[pos[n] for n in names]]
        S, U = np.exp(Z[:, 0]), Z[:, 1:]
        sq = (U ** 2).sum(1)
        dP = np.sqrt(np.clip(sq[:, None] + sq[None, :] - 2.0 * U @ U.T, 0.0, None)) * cal["dp_per_unit"]
        np.fill_diagonal(dP, 0.0)
        R[f"{label}|dP"] = dP
        R[f"{label}|dF"] = np.sqrt((S[:, None] - S[None, :]) ** 2 + S[:, None] * S[None, :] * (cal["c"] * dP) ** 2)
        return R, RO
    return readings


def summary(out: Path, label: str, sp: pd.DataFrame, de: pd.DataFrame, iv: pd.DataFrame) -> None:
    L = [f"# {label} on the cross-template benchmark (FR, cal. d_F; ICP alongside)", ""]
    for v in K.VARIANTS:
        L += [f"## variant `{v}`", "", "| source | method | same-native | cross | delta cross - same-transf. | "
              "delta unseen | invariance AUC | rank-1 |", "|---|---|---|---|---|---|---|---|"]
        for s in sorted(set(sp.source)):
            for m in (f"{label}|dF", "icp"):
                q = sp[(sp.source == s) & (sp.variant == v) & sp.exclusions & (sp["gt"] == "fr") & (sp.method == m)]
                d = de[(de.source == s) & (de.variant == v) & de.exclusions & (de["gt"] == "fr") & (de.method == m)]
                r = lambda k: q[q.set == k].rho.iloc[0] if (q.set == k).any() else np.nan  # noqa: E731
                dd = lambda a, b: d[(d.set == a) & (d.vs == b)]  # noqa: E731
                f = lambda x: f"{x.delta.iloc[0]:+.3f} [{x.lo.iloc[0]:+.3f}, {x.hi.iloc[0]:+.3f}]" if len(x) else "-"  # noqa: E731
                a = iv[(iv.source == s) & (iv.variant == v) & iv.exclusions & (iv.method == m) & (iv["query"] == "ALL")]
                L.append(f"| {s} | {m} | {r('same_native'):.3f} | {r('cross'):.3f} | {f(dd('cross', 'same_transfer'))} | "
                         f"{f(dd(f'cross_unseen:{label}', f'same_transfer_unseen:{label}'))} | "
                         f"{a.auc.iloc[0]:.3f} | {a.rank1.iloc[0]:.3f} |" if len(a) else f"| {s} | {m} | - |")
        L.append("")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    K.threads1()
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--calib", default="")
    p.add_argument("--c", type=float, default=None)
    p.add_argument("--dp-per-unit", type=float, default=None)
    p.add_argument("--seen", default="", help="templates seen in training, comma-separated")
    p.add_argument("--sources", default="hifi3d,facescape,faceverse")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--skip-embed", action="store_true")
    p.add_argument("--out", default="", help="output folder (default experiments/runs/evidence/cross_template/ckpt/<label>)")
    a = p.parse_args()
    cal = setup(a)
    print(f"[ct-ckpt] {a.label}: {cal}, seen {sorted(K.SEEN[a.label])}", flush=True)
    srcs = a.sources.split(",")
    if not a.skip_embed:
        for s in srcs:
            for v in K.VARIANTS:
                CE.embed_source(s, v, a.workers)
    E.readings = patched_readings(a.label)
    rows = {"spearman": [], "deltas": [], "invariance": []}
    for s in srcs:
        for v in K.VARIANTS:
            r = E.evaluate(s, v, True, a.workers)
            for k in rows:
                rows[k] += r[k]
            print(f"[ct-ckpt] {s} {v}: {json.dumps(r['controls'])}", flush=True)
    out = Path(a.out) if a.out else K.OUT / "ckpt" / a.label
    out.mkdir(parents=True, exist_ok=True)
    dfs = {k: pd.DataFrame(v) for k, v in rows.items()}
    for k, df in dfs.items():
        df.to_csv(out / f"{k}.csv", index=False)
    K.save_json(out / "config.json", {"label": a.label, **cal, "seen": sorted(K.SEEN[a.label]), "sources": srcs})
    summary(out, a.label, dfs["spearman"], dfs["deltas"], dfs["invariance"])


if __name__ == "__main__":
    main()

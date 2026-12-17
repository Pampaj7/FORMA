#!/usr/bin/env python3
"""Scaling pilot: one checkpoint on the zero-shot dev domains (HIFI3D, FaceScape dev, FaceVerse with expressions and neutral)
with the pipeline of experiments/runs/evidence/massive_eval/ (me_calib.py + me_matrix.py / fm_eval.py), restricted to the columns
of the model. NEVER Ava-256, NEVER FaMoS TEST. Outward normals (FaceVerse without FORMA_ZS_FLIP_FACES: dev_eval.sbatch).

    EXPERIMENTS_NV=--nv experiments/run.sh experiments/scaling_pilot/dev_eval.py calib --ckpt <epochNNN_ema.pth> --out <calib.json>   (GPU)
    v3_work/unified_gt/run.sh experiments/scaling_pilot/dev_eval.py score --tag <scale_v3...fulleNNN> --emb-root <dir> \
        --fvn-root <dir> --calib <calib.json> --out <prefix> --workers 32                       (CPU; READS THE dev GT)

``calib``: c of d_P as in ``me_calib.calib`` (held-out of the monitoring, training generators of the checkpoint, pairs
from the same domain, different identities and labels, no crop, neutral views only), fixed before scoring.
``score``: rows of ``fm_eval.rows_view``, set ``nocrop`` (different topologies, no crop) inside the mask of the
matrix (finite GT, different subjects, our columns and geometric columns of ``fm_eval.geo_columns`` finite: it is the
per-pair NICP that removes rows, as in the matrix); columns ``form_cal`` (d_F with c), ``form`` (c = 1), ``shape`` (d_P)
from ``fact_paired.distances``; Spearman with FR and SR, 1000 per-subject replicas with the seed of the matrix (controls.json of
massive_eval/matrix: HIFI3D 990708, FaceScape 796786, FaceVerse and neutral 271049), ``fm_eval.replicas``. Outputs:
``<out>.csv`` (rho and 95% percentile CI; with ``--crop`` also the ``crop`` set, different topologies with one crop,
DESCRIPTIVE) and ``<out>.npz`` (the replicas: paired deltas between sizes and steps on the same
replicas, ``summary``). ``summary --glob``: table and paired deltas of all outputs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
EV = REPO / "experiments/runs/evidence/massive_eval"
VIEWS = ("hifi3d", "facescape", "faceverse", "faceverse_neutral")      # never famos (TEST), never Ava-256
# view -> sub-folder of the embeddings of the form step (fact_paired.FORM_DIR) or of the neutral one (step_fvn)
EMB_DIR = {"hifi3d": "form_hifi", "facescape": "form_devfs", "faceverse": "form_fv_expr", "faceverse_neutral": None}
COLS = ("form_cal", "form", "shape")
GTS = ("fr", "sr")
DECLARED = {"form_cal": "fr", "form": "fr", "shape": "sr"}


def calib(a) -> None:
    sys.path.insert(0, str(REPO / "experiments/massive_eval"))
    import me_calib as mc        # puts held-out, trainer, stream and tools on sys.path
    import fact_calib as fc
    import sources as S
    ck = Path(a.ckpt).resolve()
    doms = mc.generators(ck)
    Hd = mc.H.load_heldout(mc.HELDOUT, doms)
    Hd["root"] = mc.HELDOUT
    Z, info = mc.H.embed(ck, Hd, a.device)
    if not np.isfinite(Z).all():
        raise SystemExit("non-finite embeddings")
    prim = mc.calib(Z, Hd["rows"], Hd["gt"], fc.dp_of(ck), float(np.sqrt(S.Unified().A)), doms, expr=False)
    rep = {"checkpoint": str(ck), "sha256_checkpoint": fc.sha256(ck), "epoch": info["epoch"],
           "generators": doms, "dp_per_unit": fc.dp_of(ck), **prim,
           "definition": "me_calib.calib: held-out of the monitoring, same-domain pairs, different identities and labels, "
                         "no crop, neutral views only; c = median(d_P GT) / median(d_P model)"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    print(f"[dev-calib] {ck.name}: c {prim['c_median']:.4f} (LS {prim['c_ls']:.4f}) on {prim['n_pairs']} pairs -> {a.out}")


def embeddings(view: str, tag: str, emb_root: Path, fvn_root: Path) -> Path:
    root = fvn_root / "embed" if view == "faceverse_neutral" else emb_root / EMB_DIR[view]
    hits = sorted(root.glob(f"data_*/{tag}_embed/zs_zeroshot/embeddings.npz"))     # exact: no *_flip_embed
    if len(hits) != 1:
        raise SystemExit(f"{view}: {len(hits)} embedding {tag}_embed in {root}")
    return hits[0]


def score(a) -> None:
    sys.path.insert(0, str(REPO / "experiments/full_matrix"))
    import fm_eval as fm
    fp = fm.fp
    c = json.loads(Path(a.calib).read_text())
    cal = (float(c["c_median"]), float(c["c_ls"]))
    ctl = json.loads((EV / "matrix" / "controls.json").read_text())["views"]
    seeds = {v: int(ctl[v]["t1_control"]["seed"]) for v in VIEWS}
    rows_out, reps = [], {}
    for view in VIEWS:
        t0 = time.time()
        rows, idx, _ = fm.rows_view(view)
        p = embeddings(view, a.tag, Path(a.emb_root), Path(a.fvn_root))
        with np.load(p, allow_pickle=True) as z:
            Z = np.asarray(z["Z"], np.float64)
            keys = list(zip([str(x) for x in z["subjects"]], [str(x) for x in z["topologies"]]))
            ck = Path(str(z["checkpoint"]))
        Z = Z[fm.ordered(keys, idx)]
        ia = np.asarray([idx.pos[k] for k in zip(rows["subject_a"].astype(str), rows["topology_a"].astype(str))])
        ib = np.asarray([idx.pos[k] for k in zip(rows["subject_b"].astype(str), rows["topology_b"].astype(str))])
        cols = {k: d for k, d in fp.distances(Z, ia, ib, ck, cal).items() if k in COLS}
        geo = fm.geo_columns(view, idx)
        gt = {g: rows[f"gt_{g}"].to_numpy(np.float64) for g in GTS}
        subjects = np.array(sorted(set(rows["subject_a"]) | set(rows["subject_b"])))
        s2i = {s: i for i, s in enumerate(subjects)}
        sa, sb = rows["subject_a"].map(s2i).to_numpy(), rows["subject_b"].map(s2i).to_numpy()
        ta, tb = rows["topology_a"].to_numpy(str), rows["topology_b"].to_numpy(str)
        fin = [np.isfinite(v) for v in cols.values()] + [np.isfinite(M[ia, ib]) for M in geo.values()]
        mask = np.isfinite(gt["fr"]) & np.isfinite(gt["sr"]) & (sa != sb) & np.all(fin, axis=0)
        crop = (ta == "crop") | (tb == "crop")
        sets = {"nocrop": np.flatnonzero(mask & (ta != tb) & ~crop)}
        if a.crop:      # descriptive: different topologies, one crop (the crop set of the matrix), same replicas
            sets["crop"] = np.flatnonzero(mask & (ta != tb) & crop)
        sel = np.concatenate(list(sets.values()))
        grp, k0 = {}, 0
        for name, ix in sets.items():
            grp[name] = np.arange(k0, k0 + len(ix))
            k0 += len(ix)
        rng = np.random.default_rng(seeds[view])
        counts = [np.ones(len(subjects), dtype=np.int64)] + \
            [np.bincount(rng.integers(0, len(subjects), len(subjects)), minlength=len(subjects))
             for _ in range(a.n_boot)]
        V = fm.replicas({k: v[sel] for k, v in cols.items()}, {g: x[sel] for g, x in gt.items()}, sa[sel], sb[sel],
                        counts, grp, list(COLS), a.workers)                     # (1 + B, set, gt, col)
        for si, name in enumerate(grp):
            reps[view if name == "nocrop" else f"{name}_{view}"] = V[:, si]
            for ti, g in enumerate(GTS):
                for mi, m in enumerate(COLS):
                    lo, hi = fm.ci(V[:, si, ti, mi])
                    rows_out.append({"tag": a.tag, "dominio": view, "insieme": name, "gt": g, "colonna": m,
                                     "prereg_declared": DECLARED[m] == g, "rho": float(V[0, si, ti, mi]), "ic_lo": float(lo),
                                     "ic_hi": float(hi), "n_righe": len(grp[name]), "n_soggetti": len(subjects),
                                     "seme": seeds[view], "c": cal[0]})
        V = V[:, 0]
        print(f"[dev-score] {a.tag} {view}: {len(grp['nocrop'])} nocrop rows, d_F cal. FR {V[0, 0, 0]:.3f}, d_P SR {V[0, 1, 2]:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    import pandas as pd
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows_out).to_csv(out.with_suffix(".csv"), index=False)
    np.savez(out.with_suffix(".npz"), tag=a.tag, calib=a.calib, cols=np.asarray(COLS), gts=np.asarray(GTS),
             **{f"V_{v}": V for v, V in reps.items()})
    print(f"-> {out.with_suffix('.csv')}")


def summary(a) -> None:
    """rho per output (declared rows) and paired deltas against ``--ref`` (same replicas: same seeds and subjects)."""
    import pandas as pd
    files = sorted(Path().glob(a.glob))
    df = pd.concat([pd.read_csv(f.with_suffix(".csv")).assign(file=str(f.with_suffix(""))) for f in files])
    df = df[df["prereg_declared"] & (df["insieme"].fillna("nocrop") == "nocrop" if "insieme" in df else True)]
    print(df.pivot_table(index=["file"], columns=["dominio", "colonna"], values="rho").round(3).to_string())
    if a.ref:
        R = np.load(a.ref)
        for f in files:
            X = np.load(f.with_suffix(".npz"))
            for v in VIEWS:
                d = X[f"V_{v}"][:, 0, 0] - R[f"V_{v}"][:, 0, 0]
                b = d[1:][np.isfinite(d[1:])]
                print(f"{f.stem} - {Path(a.ref).stem} {v} d_F cal. FR: {d[0]:+.3f} "
                      f"[{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]")


def pair(a) -> None:
    """Paired deltas A - B per checkpoint (score_eNNN.npz common to the two dev_eval folders), per domain, on the declared
    readings (d_F cal. and d_F with FR, d_P with SR): same replicas (same seeds and subjects), 95% percentile CI;
    ``--out`` csv."""
    import pandas as pd
    A, B = Path(a.a), Path(a.b)
    eps = sorted({f.stem for f in A.glob("score_e*.npz")} & {f.stem for f in B.glob("score_e*.npz")})
    rows = []
    for e in eps:
        XA, XB = np.load(A / f"{e}.npz"), np.load(B / f"{e}.npz")
        cols, gts = [str(x) for x in XA["cols"]], [str(x) for x in XA["gts"]]
        for v in VIEWS:
            for m in COLS:
                ti, mi = gts.index(DECLARED[m]), cols.index(m)
                xa, xb = XA[f"V_{v}"][:, ti, mi], XB[f"V_{v}"][:, ti, mi]
                d = xa - xb
                bb = d[1:][np.isfinite(d[1:])]
                rows.append({"checkpoint": e.replace("score_", ""), "dominio": v, "colonna": m, "gt": DECLARED[m],
                             "rho_a": xa[0], "rho_b": xb[0], "delta": d[0], "ic_lo": np.percentile(bb, 2.5),
                             "ic_hi": np.percentile(bb, 97.5), "p_le0": float((bb <= 0).mean())})
    df = pd.DataFrame(rows)
    if a.out:
        df.to_csv(a.out, index=False)
    for _, r in df.iterrows():
        print(f"{r.checkpoint} {r.dominio:18s} {r.colonna:8s} {r['gt']}: A {r.rho_a:.3f} B {r.rho_b:.3f} "
              f"A-B {r.delta:+.3f} [{r.ic_lo:+.3f}, {r.ic_hi:+.3f}]")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("calib")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda:0")
    p = sp.add_parser("score")
    p.add_argument("--tag", required=True, help="name of the arm of eval_body.sh, e.g. scale_v3factorizedspSfulle008")
    p.add_argument("--emb-root", required=True, help="OUT of eval_body.sh (form_hifi, form_devfs, form_fv_expr)")
    p.add_argument("--fvn-root", required=True, help="FORMA_FVN_OUT of eval_body.sh (embed/)")
    p.add_argument("--calib", required=True)
    p.add_argument("--out", required=True, help="prefix of the outputs (.csv, .npz)")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--crop", action="store_true", help="also the crop set (descriptive; the main set stays nocrop)")
    p = sp.add_parser("summary")
    p.add_argument("--glob", required=True, help="e.g. 'experiments/runs/scaling_pilot/*/dev_eval/score_e*.npz'")
    p.add_argument("--ref", default="", help="reference npz of the paired deltas")
    p = sp.add_parser("pair")
    p.add_argument("--a", required=True, help="dev_eval folder of A (e.g. experiments/runs/scaling_pilot/M/dev_eval)")
    p.add_argument("--b", required=True, help="dev_eval folder of B (the reference)")
    p.add_argument("--out", default="")
    a = ap.parse_args()
    {"calib": calib, "score": score, "summary": summary, "pair": pair}[a.cmd](a)


if __name__ == "__main__":
    main()

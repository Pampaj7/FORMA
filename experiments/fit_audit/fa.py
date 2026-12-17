#!/usr/bin/env python3
"""Audit of the 3DMM fits of the paper (GNM Head, FLAME 2023 Open): POST HOC, DESCRIPTIVE. Read-only access to the
frozen outputs (Ava-256: ``experiments/runs/evidence/ava256_conf``, ``experiments/runs/ava256_conf``) and to the development matrix; no
writes outside ``experiments/runs/evidence/posthoc/fit_audit`` (point 7 in ``composition/``).

    v3_work/unified_gt/run.sh experiments/fit_audit/fa.py ava --workers 32     (READS THE Ava-256 GT; no freeze verification)
    v3_work/unified_gt/run.sh experiments/fit_audit/fa.py dev --workers 32     (READS THE development GT)
    v3_work/unified_gt/run.sh experiments/fit_audit/fa.py info                 (failures, tuning subjects; no GT)
    experiments/outlineB/run_o3d.sh experiments/fit_audit/fa.py iters --workers 16     (iterations of the fits on the timing sample)
    (fa.sbatch)

``ava``: rows, GT, columns and replicates of the frozen run, with the SAME functions (``conf_eval.build_rows``,
``gt_columns``, ``model_columns``, ``geo_and_protocols``, ``conf_desc.desc_columns``; replicates ``default_rng(boot_seed)``,
1000, ``fm_eval.replicas``; confirmatory reading: mask of the per-mesh columns of the family, non-finite pairwise
methods = +inf). In addition: FORMA-Full / FORMA-Open (embeddings and c of ``massive_eval/ava256/spec.json``) and the
compositions of point 7. Checks: R1 and the Spearman values of the frozen run reproduced (maximum difference),
FORMA-Open - GNM against ``massive_eval/ava256/desc/deltas.csv``.

``dev``: rows, common mask and replicates of the development matrix (``fm_eval.rows_view``, ``view_columns``, seed of the
domain from ``full_matrix/spearman.csv``; FaMoS ``bp_paired.frame``), set ``nocrop``, only the columns of point 7.
Check: Spearman of the columns already in ``full_matrix/spearman.csv`` reproduced.

Composition of point 7 (``fact_paired.compositions``, amendment 5 of factorized, the same rule as the fits):
d = sqrt((S_i - S_j)^2 + S_i S_j (k d_P)^2), S = estimated centroid size of the input mesh (``blmm.scalars_of``),
d_P = cs distance / CS_ref, k = median GT d_P / median d_P of the method on the synthetic held-out set of training
(``factorized_calibration_bl.csv``: ICP cs 1.708, NICP cs 2.173). On Ava-256 a non-finite shape term (failed pairwise
NICP) gives a composed distance +inf, the policy of the frozen run for the pairwise methods. Original NoW
has no held-out k: not composed (cost in the report).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

THIS = Path(__file__).resolve().parent
EXPERIMENTS = THIS.parent
REPO = EXPERIMENTS.parent
for _p in (EXPERIMENTS / "baselines_mm", EXPERIMENTS / "baselines_param", EXPERIMENTS / "full_matrix", EXPERIMENTS / "ava256"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

EV = EXPERIMENTS / "runs" / "evidence"
OUT = EV / "posthoc" / "fit_audit"
COMP = OUT / "composition"
SPEC_AVA = EXPERIMENTS / "ava256" / "spec" / "ava256.json"
SPEC_MASSIVE = EV / "massive_eval" / "ava256" / "spec.json"
MODELS = ("gnm", "flame2023")
DEV = ("hifi3d", "facescape", "faceverse", "faceverse_neutral", "famos")
CMP = ("comp_icp_cs_est", "comp_nicp_cs_est")                      # point 7: (ICP cs, NICP cs) + estimated size
NOTE = "POST HOC, DESCRIPTIVE"


def stamp() -> dict:
    """Note, code commit (``FA_COMMIT`` / ``FA_DIRTY`` from fa.sbatch: git is not in the container), node, date."""
    head, dirty = os.environ.get("FA_COMMIT"), os.environ.get("FA_DIRTY", "")
    if head is None:
        git = ["git", "-C", str(REPO)]
        head = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(git + ["status", "--porcelain", "--", "experiments/fit_audit"], capture_output=True,
                               text=True).stdout
    return {"note": NOTE, "commit": head, "code_dirty": dirty.strip(), "host": socket.gethostname(),
            "job": os.environ.get("SLURM_JOB_ID"), "date": time.strftime("%Y-%m-%d %H:%M:%S")}


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float) + "\n")


def counts_of(n: int, seed: int, n_boot: int) -> list:
    """Per-subject replicates of the chains: replicate 0 = the point, then ``default_rng(seed)``."""
    rng = np.random.default_rng(seed)
    return [np.ones(n, dtype=np.int64)] + [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(n_boot)]


def spearman_rec(V: np.ndarray, mi: dict, gt: str, col: str) -> dict:
    x = V[:, ("fr", "sr").index(gt), mi[col]]
    b = x[1:][np.isfinite(x[1:])]
    lo, hi = np.percentile(b, [2.5, 97.5]) if len(b) else (np.nan, np.nan)
    return {"gt": gt, "colonna": col, "rho": float(x[0]), "ic_lo": float(lo), "ic_hi": float(hi)}


def composed(D: dict, S: np.ndarray, cs_ref: float) -> dict:
    """{CMP: matrix} from ``fact_paired.compositions`` (estimated S on rows and columns)."""
    import fm_eval as fm
    x = {"cs_rigid_icp_chamfer": D["cs_rigid_icp_chamfer"], "cs_nicp_p2tri": D["cs_nicp_p2tri"]}
    fm.fp.compositions(x, S, S, S, S, cs_ref)
    return {CMP[0]: x["comp_est"], CMP[1]: x["comp_est_nicp"]}


# ------------------------------------------------------------------------------------------ Ava-256

AVA_DELTAS = (  # (point, gt, a, b); delta = a - b replicate by replicate
    *[("3", g, f"massive_{f}|{'form_cal' if g == 'fr' else 'shape'}", f"{m}_vb_comp")
      for g in ("fr", "sr") for f in ("main", "open") for m in MODELS],
    *[("3", "sr", f"massive_{f}|shape", f"{m}_vb_sr") for f in ("main", "open") for m in MODELS],
    *[("3", g, f"{m}_vb_comp", f"{m}_vb_{r}") for g in ("fr", "sr") for m in MODELS for r in ("fr", "sr")],
    *[("3", g, f"factorized_{s}|form_cal", f"factorized_{s}|form") for g in ("fr", "sr") for s in ("s1234", "s2345")],
    *[("7", "fr", c, b) for c in CMP for b in ("gnm_vb_comp", "flame2023_vb_comp", "factorized_s1234|form_cal",
                                               "factorized_s2345|form_cal")],
    *[("7", "fr", f"massive_{f}|form_cal", CMP[0]) for f in ("main", "open")],   # request of 27/10: FORMA-Full/Open
    ("check", "fr", "factorized_s1234|form_cal", "mm_rigid_icp_chamfer"),
    ("check", "fr", "massive_open|form_cal", "gnm_vb_comp"))


def step_ava(workers: int, n_boot: int) -> None:
    import pandas as pd
    import bp
    import conf_common as cc
    import conf_desc as cd
    import conf_eval as ce
    import fm_eval as fm
    t0 = time.time()
    fp, be, blmm = fm.fp, fm.be, fm.blmm
    s = cc.load(SPEC_AVA)                         # no verify: post hoc reading, code of HEAD (modules used unchanged)
    name = bp.register_spec(s["_path"])
    R = ce.build_rows(s, be.zes)
    gt = ce.gt_columns(s, R, be.zsum)
    X, failed, _ = ce.model_columns(s, R, fp)
    Xd, fd, _, info_d = cd.desc_columns(s, name, R, fm)
    Xg, fg, _ = ce.geo_and_protocols(s, R, fm, blmm)
    X.update(Xg)
    X.update(Xd)
    failed.update(fg)
    failed.update(fd)
    ms = cc.load(SPEC_MASSIVE)                    # FORMA-Full (massive_main) and FORMA-Open (massive_open)
    for arm in ("massive_main", "massive_open"):
        m = ms["columns"]["desc_models"][arm]
        Z, ck = ce.embeddings(cc.rp(m["embeddings"]), R["idx"])
        if ck.resolve() != cc.rp(m["checkpoint"]).resolve():
            raise SystemExit(f"{arm}: embeddings with checkpoint {ck}")
        d = fp.distances(Z, R["ia"], R["ib"], ck, (float(m["c"]), float(m["c"])))
        for k in ("form_cal", "form", "shape"):
            X[f"{arm}|{k}"] = d[k]
        failed[f"{arm}|form_cal"] = ~np.isfinite(Z).all(1)
    idx = R["idx"]                                # point 7: compositions with the estimated size of the mesh
    sc = blmm.scalars_of(name)
    S_est = np.asarray([sc[blmm.rel(blmm.mesh_path(name, x, t))]["cs"] for x, t in idx.keys])
    cs_ref = float(blmm.params()["domains"][blmm.VIEWS[name]["domain"]]["cs_ref"])
    for c, M in composed(fm.geo_columns(name, idx), S_est, cs_ref).items():
        X[c] = M[R["ia"], R["ib"]]
    mesh_cols, pair_cols = ce.family()
    pair_cols = [c for c in pair_cols if c in X] + list(CMP)
    gok = np.isfinite(gt["fr"]) & np.isfinite(gt["sr"])
    mask_c = gok & np.all([np.isfinite(X[c]) for c in mesh_cols], axis=0)
    Xc = {c: (np.where(np.isfinite(v), v, np.inf) if c in pair_cols else v) for c, v in X.items()}
    cols = list(dict.fromkeys([c for a in AVA_DELTAS for c in a[2:]] + ["cs_rigid_icp_chamfer", "cs_nicp_p2tri",
                                                                       "mm_nicp_p2tri", "now_original", "est_cs"]))
    counts = counts_of(len(R["subjects"]), int(s["boot_seed"]), n_boot)
    Vd, nrows = ce.reading(Xc, gt, R, mask_c, cols, counts, workers, fm)
    mi = {c: k for k, c in enumerate(cols)}
    V = Vd["nocrop"]
    rows_all = ce.group_rows(R, "nocrop", np.ones(len(R["sa"]), bool))
    nonfin = {c: float((~np.isfinite(X[c][rows_all])).mean()) for c in cols}
    keys = idx.keys
    nocrop_mesh = np.asarray([t != "crop" for _, t in keys])
    meshfail = {c: float(failed[c][nocrop_mesh].mean()) for c in cols if c in failed}
    sp = [{"dominio": "ava256", "insieme_righe": "nocrop", "lettura": cd.CONF, "n_righe": nrows["nocrop"],
           **spearman_rec(V, mi, g, c), "righe_non_finite": nonfin[c], "mesh_fallite": meshfail.get(c, np.nan)}
          for c in cols for g in ("fr", "sr")]
    dl = [{"punto": p, "dominio": "ava256", "insieme_righe": "nocrop", "lettura": cd.CONF, "n_righe": nrows["nocrop"],
           "gt": g, "colonna_a": a, "colonna_b": b, **ce.delta(Vd, mi, "nocrop", g, a, b),
           "righe_non_finite_a": nonfin[a], "righe_non_finite_b": nonfin[b]} for p, g, a, b in AVA_DELTAS]
    S, D = pd.DataFrame(sp), pd.DataFrame(dl)
    # checks: R1 s1234 and Spearman of the frozen run, FORMA-Open - GNM of the evaluation of the large models
    rules = pd.read_csv(EV / "ava256_conf" / "conf" / "rules.csv")
    r1 = rules[(rules["regola"] == "R1") & (rules["seme"] == "s1234")].iloc[0]
    my = D[D["punto"] == "check"].iloc[0]
    fz = pd.read_csv(EV / "ava256_conf" / "desc" / "spearman.csv")
    fz = fz[(fz["insieme_righe"] == "nocrop") & (fz["passo"] == cd.CONF)]
    j = S.merge(fz, on=["gt", "colonna"], suffixes=("", "_frozen"))
    me = pd.read_csv(EV / "massive_eval" / "ava256" / "desc" / "deltas.csv")
    me = me[(me["insieme_righe"] == "nocrop") & (me["passo"] == cd.CONF) & (me["gt"] == "fr") &
            (me["colonna_a"] == "massive_open|form_cal") & (me["colonna_b"] == "gnm_vb_comp")].iloc[0]
    my2 = D[D["punto"] == "check"].iloc[1]
    ctrl = {**stamp(), "spec": str(SPEC_AVA.relative_to(REPO)), "boot_seed": int(s["boot_seed"]), "n_boot": n_boot,
            "rows_nocrop_mask": nrows["nocrop"], "rows_mask_confirmatory": int(mask_c.sum()),
            "R1_s1234": {"frozen": [float(r1["delta"]), float(r1["ic_lo"]), float(r1["ic_hi"])],
                         "here": [my["delta"], my["ic_lo"], my["ic_hi"]]},
            "spearman_vs_frozen_max_abs": {"n": int(len(j)), **{k: float((j[k] - j[f"{k}_frozen"]).abs().max())
                                                                for k in ("rho", "ic_lo", "ic_hi")}},
            "open_minus_gnm_vs_massive_eval": {"there": [float(me["delta"]), float(me["ic_lo"]), float(me["ic_hi"])],
                                               "here": [my2["delta"], my2["ic_lo"], my2["ic_hi"]]},
            "cs_ref_mm": cs_ref, "k_bl": fp.calibration_bl(), "fit_hosts": {k: v for k, v in info_d.items()
                                                                           if k.endswith("_hosts")},
            "seconds": time.time() - t0}
    OUT.mkdir(parents=True, exist_ok=True)
    S[~S["colonna"].isin(CMP)].to_csv(OUT / "ava_spearman.csv", index=False)
    D[D["punto"] != "7"].to_csv(OUT / "ava_deltas.csv", index=False)
    COMP.mkdir(parents=True, exist_ok=True)
    S[S["colonna"].isin(CMP + ("cs_rigid_icp_chamfer", "cs_nicp_p2tri", "est_cs", "gnm_vb_comp", "flame2023_vb_comp",
                               "factorized_s1234|form_cal", "factorized_s2345|form_cal")) &
      (S["gt"] == "fr")].to_csv(COMP / "ava_spearman.csv", index=False)
    D[D["punto"] == "7"].to_csv(COMP / "ava_deltas.csv", index=False)
    write_json(OUT / "ava_controls.json", ctrl)
    print(json.dumps({k: ctrl[k] for k in ("R1_s1234", "spearman_vs_frozen_max_abs", "open_minus_gnm_vs_massive_eval",
                                           "rows_nocrop_mask")}, default=float), flush=True)


# --------------------------------------------------------------------------------------- development

DEV_COLS = ("factorized_s1234|form_cal", "factorized_s2345|form_cal", "gnm_vb_comp", "flame2023_vb_comp", "gnm_vb_fr",
            "cs_rigid_icp_chamfer", "cs_nicp_p2tri") + CMP


def dev_view(view: str, n_boot: int, workers: int, seed: int) -> tuple[list, list, dict]:
    """Spearman and FR deltas of point 7 on ``nocrop`` of the development matrix (rows, mask, replicates)."""
    import conf_eval as ce
    import fm_eval as fm
    bpp, bpe2, blmm, bp = fm.bpp, fm.bpe2, fm.blmm, fm.bp
    if view == "famos":                                   # as fm_eval.run_view
        sens = [c for c in bpe2.SENS if any((bp.out_dir(v, c.split("_vbs_")[0]) / "fit_e2_sens.npz").exists()
                                            for v in bpp.VIEW_ORDER)]
        bpp.COLS[:] = bpp.NEW + bpp.NEW_E1 + bpe2.COMP + sens
        bpp.EXTRA[:] = [bpe2.extra_matrices, fm.famos_extra]
        # shortcut: blmm.METRICS has the ``nicp_corr`` step after the frozen commit; ``fact_paired.famos_frame`` iterates it and
        # overwrites ``cs_nicp_p2tri`` with NaN (no ``nicp_corr_*`` shard on FaMoS): here the steps of the matrix
        metrics = blmm.METRICS
        blmm.METRICS = {k: v for k, v in metrics.items() if k != "nicp_corr"}
        try:
            cols, _, _, sa, sb, counts, seed_f, _ = bpp.frame("famos", n_boot)
        finally:
            blmm.METRICS = metrics
        ren = {f"{m}_{d}": f"{m}_orig_{d}" for m in bp.MODELS for d in ("coef", "fr", "sr")}
        cols = {ren.get(c, c): v for c, v in cols.items()}
        cols.pop("fmchk_cs_nicp_p2tri", None)
        cols[CMP[0]], cols[CMP[1]] = cols["comp_est"], cols["comp_est_nicp"]   # already in fact_paired.famos_frame
        gt = {g: cols[f"gt_{g}"] for g in ("fr", "sr")}
        cross = sa != sb
        seed = seed_f
    else:
        rows, idx, _ = fm.rows_view(view)
        D, _ = fm.view_columns(view, idx)
        sc = blmm.scalars_of(view)
        S_est = np.asarray([sc[blmm.rel(blmm.mesh_path(view, x, t))]["cs"] for x, t in idx.keys])
        D.update(composed(D, S_est, float(blmm.params()["domains"][blmm.VIEWS[view]["domain"]]["cs_ref"])))
        ia = np.asarray([idx.pos[k] for k in zip(rows["subject_a"].astype(str), rows["topology_a"].astype(str))])
        ib = np.asarray([idx.pos[k] for k in zip(rows["subject_b"].astype(str), rows["topology_b"].astype(str))])
        cols = {c: M[ia, ib] for c, M in D.items()}
        gt = {g: rows[f"gt_{g}"].to_numpy(np.float64) for g in ("fr", "sr")}
        subjects = np.array(sorted(set(rows["subject_a"]) | set(rows["subject_b"])))
        s2i = {x: i for i, x in enumerate(subjects)}
        sa, sb = rows["subject_a"].map(s2i).to_numpy(), rows["subject_b"].map(s2i).to_numpy()
        ta, tb = rows["topology_a"].to_numpy(str), rows["topology_b"].to_numpy(str)
        cross = (ta != tb) & (ta != "crop") & (tb != "crop")
        counts = counts_of(len(subjects), seed, n_boot)
    core = [c for c in fm.METHODS if c in cols and np.isfinite(cols[c][sa != sb]).any()]
    gok = np.isfinite(gt["fr"]) & np.isfinite(gt["sr"]) & (sa != sb)
    mask = gok & cross & np.all([np.isfinite(cols[c]) for c in core], axis=0)   # common mask, no-crop rows
    groups = {("nocrop", "-"): np.flatnonzero(mask)}
    V = fm.replicas({c: cols[c] for c in DEV_COLS}, gt, sa, sb, counts, groups, list(DEV_COLS), workers)
    Vd, mi = {"nocrop": V[:, 0]}, {c: k for k, c in enumerate(DEV_COLS)}
    n = int(mask.sum())
    sp = [{"dominio": view, "insieme_righe": "nocrop", "n_righe": n, "seme": seed, **spearman_rec(V[:, 0], mi, "fr", c),
           "righe_non_finite_nella_mask": int((~np.isfinite(cols[c][mask])).sum())} for c in DEV_COLS]
    dl = [{"punto": "7", "dominio": view, "insieme_righe": "nocrop", "n_righe": n, "seme": seed, "gt": "fr",
           "colonna_a": a, "colonna_b": b, **ce.delta(Vd, mi, "nocrop", "fr", a, b)}
          for a in CMP for b in ("gnm_vb_comp", "flame2023_vb_comp", "factorized_s1234|form_cal",
                                 "factorized_s2345|form_cal")]
    return sp, dl, {"rows_nocrop_mask": n, "seed": int(seed), "core_columns": len(core)}


def step_dev(workers: int, n_boot: int) -> None:
    import pandas as pd
    import fm_eval as fm
    t0 = time.time()
    fp, bpp, bpe2 = fm.fp, fm.bpp, fm.bpe2
    fp.VIEWS["faceverse_neutral"] = ("fvn", "mesh_pair_nocrop")          # as fm_eval.main
    fp.FORM_DIR["fvn"] = os.path.relpath(bpp.NEUTRAL_EMB, fp.EVAL)
    fp.BASELINES.update(bpe2.LABEL)
    ref = pd.read_csv(EV / "full_matrix" / "spearman.csv")
    ref = ref[(ref["insieme_righe"] == "nocrop") & (ref["passo"] == "common") & (ref["gt"] == "fr")]
    S, D, info = [], [], {}
    for v in DEV:
        seed = int(ref[ref["dominio"] == v]["seme"].iloc[0])
        s_, d_, info[v] = dev_view(v, n_boot, workers, seed)
        S += s_
        D += d_
        print(f"[fa-dev] {v}: {info[v]}, {time.time() - t0:.0f}s", flush=True)
    S, D = pd.DataFrame(S), pd.DataFrame(D)
    j = S.merge(ref, on=["dominio", "colonna"], suffixes=("", "_matrix"))
    ctrl = {**stamp(), "n_boot": n_boot, "views": info, "k_bl": fp.calibration_bl(),
            "rows_vs_matrix": {v: [info[v]["rows_nocrop_mask"], int(ref[ref["dominio"] == v]["n_righe"].iloc[0])]
                               for v in DEV},
            "spearman_vs_matrix_max_abs": {"n": int(len(j)), **{k: float((j[k] - j[f"{k}_matrix"]).abs().max())
                                                                for k in ("rho", "ic_lo", "ic_hi")}},
            "seconds": time.time() - t0}
    COMP.mkdir(parents=True, exist_ok=True)
    S.to_csv(COMP / "dev_spearman.csv", index=False)
    D.to_csv(COMP / "dev_deltas.csv", index=False)
    write_json(COMP / "dev_controls.json", ctrl)
    print(json.dumps({k: ctrl[k] for k in ("rows_vs_matrix", "spearman_vs_matrix_max_abs")}), flush=True)


# --------------------------------------------------------------------------------------- failures, subjects

def offdiag_nonfinite(M: np.ndarray) -> float:
    off = ~np.eye(len(M), dtype=bool)
    return float((~np.isfinite(M[off])).mean())


def step_info() -> None:
    import pandas as pd
    import bp
    import blmm
    name = bp.register_spec(str(SPEC_AVA))
    rows = []
    for view in DEV + (name,):                            # point 4: failed fits and non-finite distances
        for m in MODELS:
            root = bp.out_dir(view, m)
            with np.load(root / "fit.npz") as z:
                n = len(z["subjects"])
                rows.append({"dominio": view, "modello": m, "fit": "originale", "mesh": n,
                             "fallite": int(len(z["failed"])), **{f"non_finite_{d}": offdiag_nonfinite(z[f"D_{d}"])
                                                                  for d in ("coef", "fr", "sr")}})
            with np.load(root / "fit_e1.npz") as z:
                for v in ("va", "vb"):
                    rows.append({"dominio": view, "modello": m, "fit": v, "mesh": int(len(z["subjects"])),
                                 "fallite": int(len(z[f"failed_{v}"])),
                                 **{f"non_finite_{d}": offdiag_nonfinite(z[f"D_{v}_{d}"]) for d in ("coef", "fr", "sr")},
                                 "non_finite_beta": int((~np.isfinite(z[f"{v}_beta"]).all(1)).sum())})
            crop = root / "fit_e2_crop.npz"
            if crop.exists():
                with np.load(crop) as z:
                    rows.append({"dominio": view, "modello": m, "fit": "vb, crop", "mesh": int(len(z["subjects"])),
                                 "fallite": int(len(z["failed_vb"])),
                                 "non_finite_beta": int((~np.isfinite(z["vb_beta"]).all(1)).sum())})
    for m in MODELS:                                      # synthetic held-out set of the calibration of k
        r = json.loads((bp.OUT_ROOT / "calib_e2" / f"{m}.json").read_text())
        rows.append({"dominio": "heldout_sintetici (k)", "modello": m, "fit": "vb", "mesh": r["n_meshes"],
                     "fallite": r["n_failed_vb"]})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "failures.csv", index=False)
    # point 6: subjects used for the tuning and the definition of the fits, against the evaluated subjects of Tab. main
    tun = {"evaluated": {}, "pilot_e1": {}, "pilot_e2": {}, "region_references": {}, "overlap": {}}
    pil = {m: json.loads((bp.OUT_ROOT / "pilot_e1" / f"{m}.json").read_text())["subjects"] for m in MODELS}
    pil2 = {m: json.loads((bp.OUT_ROOT / "pilot_e2" / f"{m}.json").read_text())["subjects"] for m in MODELS}
    for view in DEV + (name,):
        gal = sorted({r["view_id"] for r in blmm.famos_manifest() if r["kind"] == "scan" and r["role"] == "gallery"})
        ev = gal if view == "famos" else sorted(blmm.subjects(view))          # FaMoS: the 15 gallery scans
        refs = gal if view == "famos" else sorted(blmm.template_subjects(view))   # bp.references
        tun["evaluated"][view] = ev
        tun["region_references"][view] = refs
        ov = {"region_references": sorted(set(refs) & set(ev))}
        for m in MODELS:
            p1, p2 = pil[m].get(view, []), pil2[m].get(view, [])
            tun["pilot_e1"].setdefault(m, {})[view] = p1
            tun["pilot_e2"].setdefault(m, {})[view] = p2
            ov[f"pilot_e1_{m}"] = sorted(set(p1) & set(ev))
            ov[f"pilot_e2_{m}"] = sorted(set(p2) & set(ev))
        tun["overlap"][view] = ov
    k_names = {}
    for m in MODELS:
        with np.load(bp.OUT_ROOT / "calib_e2" / f"{m}.npz") as z:
            nm, dom = [str(x) for x in z["names"]], [str(x) for x in z["domain"]]
        k_names[m] = {d: sorted({x.split("_GTready_")[0] for x, dd in zip(nm, dom) if dd == d}) for d in sorted(set(dom))}
    tun["k_calibration_heldout"] = k_names
    all_ev = {x for v in tun["evaluated"].values() for x in v}
    tun["overlap"]["k_calibration_heldout"] = {m: sorted({x for d in k_names[m].values() for x in d} & all_ev)
                                               for m in MODELS}
    tun["counts"] = {v: {k: len(x) for k, x in ov.items()} for v, ov in tun["overlap"].items()
                     if v != "k_calibration_heldout"}
    write_json(OUT / "tuning_subjects.json", {**stamp(), **tun})
    print(json.dumps(tun["counts"]), json.dumps({m: {d: len(x) for d, x in k.items()} for m, k in k_names.items()}),
          flush=True)


# ------------------------------------------------------------------------------------------- iterations

_I: dict = {}


def _iters_task(task):
    """The fit B of ``cc_ext._fit_mesh`` on one mesh, with the counters: NICP steps (nearest-neighbour searches),
    iterations of A, inner iterations of every outer iteration of B."""
    import bp
    import blmm
    import run_facebench_remesh as rfr
    import facebench.nonrigid_aligners.nonrigid_icp as nicp
    model, k = task
    S, ctx, prm = _I["S"], _I["ctx"][model], _I["prm"]
    p = S["path"][k]
    calls, inner = [0], []
    nn, fc = nicp._find_nearest_neighbors, bp.fit_corr

    def nn_count(*a, **kw):
        calls[0] += 1
        return nn(*a, **kw)

    def fc_rec(*a, **kw):
        f = fc(*a, **kw)
        inner.append(int(f["iters"]))
        return f

    nicp._find_nearest_neighbors, bp.fit_corr = nn_count, fc_rec
    try:
        X, _ = blmm.work_coords("hifi3d", "mm", p, prm)
        _, Fin = blmm.load_raw(p)
        seed = blmm.mesh_seed(S["subj"][k], S["topo"][k])
        Y, _ = bp.enroll_model(X, seed, ctx)
        Vin, Xs = X * ctx["L"], rfr.sample_pts(X, bp.N_POINTS, seed) * ctx["L"]
        cfg = bp.LOOP[model]
        fa = bp.fit_registered(Y, ctx, "hifi3d" not in bp.NEUTRAL_VIEWS)
        a_it = inner.pop()
        fb = bp.fit_loop(Vin, Fin, Xs, fa, ctx, "hifi3d" not in bp.NEUTRAL_VIEWS, cfg["sigma"], cfg["tau"], cfg["iters"])
    finally:
        nicp._find_nearest_neighbors, bp.fit_corr = nn, fc
    return model, k, calls[0], a_it, inner, np.asarray(fb["beta"])


def step_iters(workers: int) -> None:
    import multiprocessing as mp
    import bp
    import blmm
    sys.path.insert(0, str(EXPERIMENTS / "cost_comparison"))
    import cc as ccost
    t0 = time.time()
    S = ccost.load_sample(EV / "cost_comparison_ext")
    prm = blmm.params()
    _I.update(S=S, prm=prm, ctx={})
    for m in MODELS:
        with np.load(bp.out_dir("hifi3d", m) / "fit.npz") as z:
            _I["ctx"][m] = bp.context("hifi3d", m, np.asarray(z["region_vertices"]), prm)
    tasks = [(m, k) for m in MODELS for k in S["timed"]]
    with mp.get_context("fork").Pool(workers) as pool:
        res = pool.map(_iters_task, tasks, chunksize=1)
    out = {**stamp(), "sample": "cost_comparison_ext/parts/sample.json, 'timed' (HIFI3D, 60 mesh)", "models": {}}
    for m in MODELS:
        r = [x for x in res if x[0] == m]
        with np.load(bp.out_dir("hifi3d", m) / "fit_e1.npz") as z:
            pos = {(str(a), str(b)): i for i, (a, b) in enumerate(zip(z["subjects"], z["topologies"]))}
            ref = np.asarray(z["vb_beta"])
        dif = max(float(np.abs(x[5] - ref[pos[(S["subj"][x[1]], S["topo"][x[1]])]]).max()) for x in r)
        nicp_, a_, b_ = (np.asarray([x[i] for x in r]) for i in (2, 3, 4))
        out["models"][m] = {
            "n_meshes": len(r), "loop": bp.LOOP[m], "loop_inner_max": bp.LOOP_INNER, "fit_iters_max_A": bp.FIT_ITERS,
            "nicp_nn_steps": {"median": float(np.median(nicp_)), "min": int(nicp_.min()), "max": int(nicp_.max())},
            "A_iters": {"median": float(np.median(a_)), "min": int(a_.min()), "max": int(a_.max())},
            "B_inner_per_outer_median": np.median(b_, axis=0).tolist(), "B_inner_total": {
                "median": float(np.median(b_.sum(1))), "min": int(b_.sum(1).min()), "max": int(b_.sum(1).max())},
            "beta_B_vs_fit_e1_max_abs": dif}
    out["seconds"] = time.time() - t0
    write_json(OUT / "iters.json", out)
    print(json.dumps(out["models"]), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("ava", "dev", "info", "iters"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--n-boot", type=int, default=1000)
    a = p.parse_args()
    if a.step == "ava":
        step_ava(a.workers, a.n_boot)
    elif a.step == "dev":
        step_dev(a.workers, a.n_boot)
    elif a.step == "info":
        step_info()
    else:
        step_iters(a.workers)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""ABSOLUTE agreement in mm (POST HOC, DESCRIPTIVE): predicted S against the reference centroid size, and d_F against FR.

    v3_work/unified_gt/run.sh experiments/mm_agreement/ma.py run --workers 16     (ma.sbatch; READS THE GT, also of Ava-256)
    v3_work/unified_gt/run.sh experiments/mm_agreement/ma.py report               (results.md and figure from the CSVs)
    v3_work/unified_gt/run.sh experiments/mm_agreement/ma.py selftest

Question: FORMA predicts S_i (mm) and d_F = sqrt((S_i - S_j)^2 + S_i S_j (c d_P)^2) (Eq. 2) is in mm and estimates FR (area-weighted
RMS in the common frame, mm). How close is it IN MM, not only in the ranking? Models: Compact s1 and s2, Full,
Open; d_F with the calibrated c (``form_cal``, c fixed on the synthetic held-out sets) and with c = 1 (``form``, comparison).

Rows, masks, seeds and 1000 subject-level replicates (no distance recomputed, only saved embeddings and matrices):
  * HIFI3D, FaceScape, FaceVerse, FV neutral: ``cd_eval.view_data`` (= ``fm_eval``; Full and Open as ``me_matrix``,
    FaceVerse without flip), set ``nocrop`` of the common mask (the cell of the main table);
  * FaMoS TEST: ``bp_paired.frame("famos")`` (block scan gallery -> scan of ``fact_paired.famos_frame``, 105 rows,
    replicates ``famos_eval.bootstrap_counts(15, 1000, 1234)``), as ``fm_eval.run_view`` without ``famos_extra``;
  * Ava-256 (descriptive ONLY): rows of ``conf_eval.build_rows`` (different topologies) restricted to ``nocrop``, GT from
    ``conf_eval.gt_columns``, replicates ``default_rng(boot_seed)`` over the 200 subjects as ``conf_desc.step_eval``;
    embeddings already computed (Compact: ``columns.models`` of the test's spec, only read; Full and Open:
    ``columns.desc_models`` of ``massive_eval/ava256/spec.json``), c from the specs. No write under ava256_conf.
S_i, S_j and d_P come out of ``fact_paired.distances`` (hooked as in ``c_sensitivity/cs_eval.py``: same pairs and
embeddings as ``form_cal``). Checks: Spearman and CI of ``form_cal`` on the same rows and replicates against the sources
(``full_matrix``, ``massive_eval/matrix``, ``matrix_fv_noflip``, ``ava256_conf/desc``, ``massive_eval/ava256/desc``);
d_F(c) reconstructed from S_i, S_j, d_P = column ``form_cal``.

GT FR in mm: the matrices of ``CANONICAL_GT`` / ``AVA256/gt`` are in train_fr_sr units, mm = D x ``mm_per_unit``
of the json next to them (checked: ``units`` = mm).

Statistics (weighted per replicate: row (a, b) with weight c_a c_b, mesh with weight c_s, as ``fm_eval.replicas``; 95%
percentile CI), x = method, y = reference (FR, or the centroid size of FR for the size head), e = x - y:
  mdae = median |e|; mae = mean |e|; mdre_pct = 100 median |e| / y; bias_med = median e; bias_mean = mean e;
  ba_lo, ba_hi = bias_mean -/+ 1.96 sd(e) (Bland-Altman); ccc = Lin; pearson; slope, intercept = Deming
  regression with lambda = 1 (orthogonal, same unit), y = FR on x = method; ratio_med = median x / y; y_med.
Size head: per mesh (100 subjects x 5 variants without crop; the crop in a separate row), per identity (mean
over the 5 variants; FaMoS: one scan per subject, hence = per mesh). Reference = ``fact_paired.oracle_S`` (S of FR),
Ava-256 ``datasets/AVA256/gt/ava256_eval_centroid_size.npz``.

Competitors (``SAME``): only those that estimate the SAME quantity as FR in mm, no calibration on the test:
  * 3DMM fit vB, FR identity meshes (``bp.mesh_distances`` ``fr``: area-weighted RMS between the identity meshes of the
    fits after the weighted rigid alignment to the mean, mm): FR measured on the fits, no parameter;
  * 3DMM fit vB, composition S_B + k d_P (``bp.composition``; k = median(GT d_P) / median(B d_P) on the synthetic
    held-out sets, ``bp_e2.py heldout``: the same set as FORMA's c);
  * estimated size + k ICP cs and + k NICP cs (``fact_paired.compositions``, amendment 5: S = robust centroid size
    of the mesh, d_P = k x cs distance / CS_ref, k from the synthetic held-out sets, ``factorized_calibration_bl.csv``).
The others (``OTHER``: ICP + Chamfer mm, pairwise NICP mm, template NICP mm, NoW metrical, varifold) do NOT estimate
FR: only the median ratio method / FR (descriptive of the scale), no CCC / error (there is no clean set with
those distances and the GT FR: see results.md). Comparison: ``confronto`` rows = nocrop with all ``SAME`` columns
of the domain finite (on the development domains = nocrop), FORMA on the same rows; paired deltas (ours - competitor)
of mdae and ccc on the same replicates.

Outputs in ``experiments/runs/evidence/posthoc/mm_agreement/``: ``size.csv``, ``agreement.csv``, ``deltas.csv``,
``controls.json``, ``results.md`` (the text from "## Lettura" onward is preserved), ``fig_data.npz`` and
``mm_agreement.png`` (local, outside git).
"""

from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
EXPERIMENTS = THIS.parent
REPO = EXPERIMENTS.parent
EV = REPO / "experiments/runs/evidence"
OUT = EV / "posthoc" / "mm_agreement"
MODELS = {"factorized_s1234": "Compact s1", "factorized_s2345": "Compact s2", "massive_main": "Full",
          "massive_open": "Open"}
VIEWS = ("hifi3d", "facescape", "faceverse", "faceverse_neutral", "famos", "ava256")
DOMAIN = {"hifi3d": "HIFI3D", "facescape": "FaceScape", "faceverse": "FaceVerse", "faceverse_neutral": "FV neutral",
          "famos": "FaMoS", "ava256": "Ava-256 (descr.)"}
SAME = {"gnm_vb_fr": "GNM fit vB, identity mesh (FR sui fit)",
        "flame2023_vb_fr": "FLAME 2023 fit vB, identity mesh (FR sui fit)",
        "gnm_vb_comp": "GNM fit vB, S_B + k d_P", "flame2023_vb_comp": "FLAME 2023 fit vB, S_B + k d_P",
        "comp_est": "estimated size + k ICP cs", "comp_est_nicp": "estimated size + k NICP cs"}
OTHER = {"mm_rigid_icp_chamfer": "ICP + Chamfer, mm", "mm_nicp_p2tri": "NICP per pair, mm",
         "mm_nicp_template": "NICP on template, mm", "plugin:now_metrical|mm": "NoW metrical, mm",
         "varifold": "varifold, mm"}
AVA_OTHER = {"now_metrical": "plugin:now_metrical|mm"}       # conf_eval column -> OTHER name
STATS = ("mdae", "mae", "mdre_pct", "bias_med", "bias_mean", "ba_lo", "ba_hi", "ccc", "pearson", "slope", "intercept",
         "ratio_med", "y_med")
AVA_SPEC0 = REPO / "experiments/ava256/spec/ava256.json"                  # frozen test: read only
AVA_SPEC = EV / "massive_eval/ava256/spec.json"                   # descriptive copy with the two massive models
AVA_CS = REPO / "datasets/AVA256/gt/ava256_eval_centroid_size.npz"
SRC = {"fm": EV / "full_matrix/spearman.csv", "me": EV / "massive_eval/matrix/spearman.csv",
       "me_fv": EV / "massive_eval/matrix_fv_noflip/spearman.csv", "ava": EV / "ava256_conf/desc/spearman.csv",
       "ava_me": EV / "massive_eval/ava256/desc/spearman.csv"}
FIG = (("hifi3d", "factorized_s1234"), ("hifi3d", "massive_open"), ("ava256", "factorized_s1234"),
       ("ava256", "massive_open"))


# ----------------------------------------------------------------------------------------------- statistics

def wmed(v: np.ndarray, o: np.ndarray, w: np.ndarray) -> float:
    """Weighted (lower) median of v with the order o already computed (as rank_stability.boot_median)."""
    cw = np.cumsum(w[o])
    return float(v[o][np.searchsorted(cw, 0.5 * cw[-1])])


class Pair:
    """x (method) and y (reference) on a set of rows, with fixed orderings: per replicate only the weights change."""

    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x, self.y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        if not (np.isfinite(self.x).all() and np.isfinite(self.y).all() and (self.y > 0).all()):
            raise SystemExit("Pair: non-finite values or reference <= 0")
        self.e = self.x - self.y
        self.ae = np.abs(self.e)
        self.re = 100.0 * self.ae / self.y
        self.r = self.x / self.y
        self.o = {k: np.argsort(getattr(self, k), kind="stable") for k in ("e", "ae", "re", "r", "y")}

    def stats(self, w: np.ndarray) -> np.ndarray:
        w = w.astype(np.float64)
        W = w.sum()
        if W <= 0:
            return np.full(len(STATS), np.nan)
        x, y, e = self.x, self.y, self.e
        mx, my = (w @ x) / W, (w @ y) / W
        dx, dy = x - mx, y - my
        vx, vy, sxy = (w @ (dx * dx)) / W, (w @ (dy * dy)) / W, (w @ (dx * dy)) / W
        mb = (w @ e) / W
        sd = np.sqrt((w @ ((e - mb) ** 2)) / W)
        slope = (vy - vx + np.sqrt((vy - vx) ** 2 + 4 * sxy ** 2)) / (2 * sxy) if sxy != 0 else np.nan
        return np.array([wmed(self.ae, self.o["ae"], w), (w @ self.ae) / W, wmed(self.re, self.o["re"], w),
                         wmed(e, self.o["e"], w), mb, mb - 1.96 * sd, mb + 1.96 * sd,
                         2 * sxy / (vx + vy + (mx - my) ** 2), sxy / np.sqrt(vx * vy), slope, my - slope * mx,
                         wmed(self.r, self.o["r"], w), wmed(y, self.o["y"], w)])


def boot(P: Pair, a: np.ndarray, b: np.ndarray | None, counts) -> np.ndarray:
    """(1 + replicates, len(STATS)); rows (a, b) with weight c_a c_b, meshes (b None) with weight c_a."""
    return np.stack([P.stats(c[a] * (c[b] if b is not None else 1)) for c in counts])


def ci(x: np.ndarray) -> tuple[float, float]:
    b = x[1:][np.isfinite(x[1:])]
    return tuple(float(v) for v in np.percentile(b, [2.5, 97.5])) if len(b) else (np.nan, np.nan)


def records(V: np.ndarray, base: dict, keep=STATS) -> list:
    return [{**base, "stat": s, "valore": float(V[0, k]), "lo": ci(V[:, k])[0], "hi": ci(V[:, k])[1]}
            for k, s in enumerate(STATS) if s in keep]


def comp_rows(Sa, Sb, dcs, k: float, cs_ref: float) -> np.ndarray:
    """``fact_paired.form_of`` on the rows: d_F = sqrt((S_a - S_b)^2 + S_a S_b (k d_cs / CS_ref)^2)."""
    return np.sqrt((Sa - Sb) ** 2 + Sa * Sb * (k * dcs / cs_ref) ** 2)


def mm_per_unit(npz: Path) -> float:
    """GT FR saved in train_fr_sr units: mm = D x ``mm_per_unit`` of the json next to it (Spearman does not see it)."""
    j = json.loads(Path(npz).with_suffix(".json").read_text())
    if j.get("gt") != "fr" or j.get("units") != "mm":
        raise SystemExit(f"{npz}: GT {j.get('gt')} in {j.get('units')}")
    return float(j["mm_per_unit"])


def d_f(cols: dict, pre: str, c: float) -> np.ndarray:
    Sa, Sb = cols[f"{pre}|Sa"], cols[f"{pre}|Sb"]
    return np.sqrt((Sa - Sb) ** 2 + Sa * Sb * (c * cols[f"{pre}|shape"]) ** 2)


# ------------------------------------------------------------------------------------------------- data

def hook(fp) -> None:
    """``fact_paired.distances`` + S_i and S_j of the factorized models on the same pairs (as cs_eval.hook)."""
    _dist = fp.distances

    def distances(Z, i, j, ckpt, cal=None, grid=()):
        out = _dist(Z, i, j, ckpt, cal, grid)
        if "shape" in out:
            S = np.exp(Z[:, 0])
            out["Sa"], out["Sb"] = S[i], S[j]
        return out

    fp.distances = distances


def dev_view(view: str, pdirs: list, cd, fp, fm) -> dict:
    """A development domain: nocrop rows of the mask, columns on the rows, S per mesh, replicates."""
    blmm = fm.blmm
    X = cd.view_data(view, pdirs)
    rows = fm.groups_fm(X["ta"], X["tb"], X["mask"])[("nocrop", "-")]
    R, idx = X["rows"], X["idx"]
    ia = np.asarray([idx.pos[k] for k in zip(R["subject_a"].astype(str), R["topology_a"].astype(str))])
    ib = np.asarray([idx.pos[k] for k in zip(R["subject_b"].astype(str), R["topology_b"].astype(str))])
    cols = dict(X["cols"])
    # estimated size + k cs distance (amendment 5), on the rows
    sc = blmm.scalars_of(view)
    S_est = np.asarray([sc[blmm.rel(blmm.mesh_path(view, s, t))]["cs"] for s, t in idx.keys])
    cs_ref = blmm.params()["domains"][blmm.VIEWS[view]["domain"]]["cs_ref"]
    k = fp.calibration_bl()
    cols["comp_est"] = comp_rows(S_est[ia], S_est[ib], cols["cs_rigid_icp_chamfer"], k["icp_cs"], cs_ref)
    cols["comp_est_nicp"] = comp_rows(S_est[ia], S_est[ib], cols["cs_nicp_p2tri"], k["nicp_cs"], cs_ref)
    subjects = sorted(set(R["subject_a"]) | set(R["subject_b"]))
    s2i = {s: i for i, s in enumerate(subjects)}
    orc = fp.oracle_S(blmm.VIEWS[view]["gt"])
    mesh = {"subj": np.asarray([s2i[s] for s, _ in idx.keys]), "topo": np.asarray([t for _, t in idx.keys]),
            "S_ref": np.asarray([orc[s] for s, _ in idx.keys]),
            "S": {pre: X["D"][f"{pre}|Sa"][:, 0] for pre in MODELS}}
    mpu = mm_per_unit(fm.be.EVAL_GT / f"{blmm.VIEWS[view]['gt']}_fr.npz")
    return {"cols": cols, "gt": X["gt"]["fr"] * mpu, "gt_sr": X["gt"]["sr"], "sa": X["sa"], "sb": X["sb"],
            "counts": X["counts"], "rows": rows,
            "seed": X["seed"], "mesh": mesh, "n_subj": len(subjects), "ia": ia, "ib": ib, "keys": list(idx.keys),
            "ctrl": {"cs_ref": cs_ref, "k": k, "fr_mm_per_unit": mpu}}


def famos_view(fp, fm, bpp, bpe2) -> dict:
    """FaMoS TEST: ``bp_paired.frame`` as ``fm_eval.run_view`` (without ``famos_extra``: template NICP, spectral,
    ArcFace are not needed). S per mesh from the rows: the two parts of the block are the 15 gallery scans."""
    bpp.COLS[:] = bpp.NEW + bpp.NEW_E1 + bpe2.COMP
    bpp.EXTRA[:] = [bpe2.extra_matrices]
    cols, _, _, sa, sb, counts, seed, _ = bpp.frame("famos", 1000)
    mpu = mm_per_unit(fm.be.EVAL_GT / "famos_test_fr.npz")
    gt = cols["gt_fr"] * mpu
    rows = np.flatnonzero(np.isfinite(gt) & np.isfinite(cols["gt_sr"]) & (sa != sb))
    with np.load(fm.blmm.DATASETS / "FAMOS" / "test_view" / "gt_matrix.npz") as z:
        names = [str(x) for x in z["names"]]
    orc = fp.oracle_S("famos_test")
    S = {}
    for pre in MODELS:
        v = np.full(len(names), np.nan)
        v[sa], v[sb] = cols[f"{pre}|Sa"], cols[f"{pre}|Sb"]
        S[pre] = v
    mesh = {"subj": np.arange(len(names)), "topo": np.full(len(names), "scan"),
            "S_ref": np.asarray([orc[n] for n in names]), "S": S}
    return {"cols": cols, "gt": gt, "gt_sr": cols["gt_sr"], "sa": sa, "sb": sb, "counts": counts, "rows": rows,
            "seed": seed, "mesh": mesh, "n_subj": len(names), "ctrl": {"fr_mm_per_unit": mpu}, "ia": sa, "ib": sb,   # one scan per subject
            "keys": [(n, "scan_gallery") for n in names]}


def ava_view(fp, fm) -> dict:
    """Ava-256, descriptive only: nocrop rows, our columns from the embeddings, fit B, estimated size + cs, OTHER."""
    sys.path.insert(0, str(EXPERIMENTS / "ava256"))
    import bp
    import bp_paired_e2 as bpe2
    import conf_common as cc
    import conf_eval as ce
    be, blmm = fm.be, fm.blmm
    s0, s = cc.load(AVA_SPEC0), cc.load(AVA_SPEC)
    same = {k: s0[k] == s[k] for k in ("subjects", "topologies", "gt", "boot_seed", "name")}
    if not all(same.values()):
        raise SystemExit(f"descriptive spec differs from the test: {same}")
    name = bp.register_spec(s["_path"])
    R = ce.build_rows(s, be.zes)
    mpu = mm_per_unit(cc.rp(s["gt"]["fr"]))
    G = ce.gt_columns(s, R, be.zsum)
    gt = G["fr"] * mpu
    idx, ia, ib = R["idx"], R["ia"], R["ib"]
    rows = np.flatnonzero((R["ta"] != "crop") & (R["tb"] != "crop") & np.isfinite(gt))
    cols, S, ctrl = {}, {}, {"name": name, "fr_mm_per_unit": mpu}
    models = {**{f"factorized_{sd}": s["columns"]["models"][f"factorized_{sd}"] for sd in ("s1234", "s2345")},
              **{m: s["columns"]["desc_models"][m] for m in ("massive_main", "massive_open")}}
    for pre, m in models.items():
        Z, ck = ce.embeddings(cc.rp(m["embeddings"]), idx)
        if ck.resolve() != cc.rp(m["checkpoint"]).resolve():
            raise SystemExit(f"{pre}: embeddings with checkpoint {ck}, expected {m['checkpoint']}")
        c = float(m["c"])
        for k, d in fp.distances(Z, ia, ib, ck, (c, c)).items():
            if k in ("form_cal", "form", "shape", "Sa", "Sb"):
                cols[f"{pre}|{k}"] = d
        S[pre] = np.exp(Z[:, 0])
        ctrl[f"{pre}|c"] = c
    # fit B (as conf_desc.desc_columns, only fit_e1: the nocrop rows) and estimated size BEFORE geo_and_protocols
    K = bpe2.k_values()
    for m in bp.MODELS:
        root = bp.out_dir(name, m)
        ctx = bpe2.fit_context(name, m)
        beta = np.full((len(idx.keys), ctx["k_id"]), np.nan)
        with np.load(root / "fit_e1.npz") as z:
            pos = np.asarray([idx.pos[k] for k in fm.keys_of(z)])
            beta[pos] = np.asarray(z["vb_beta"])
            ref = {d: np.asarray(z[f"D_vb_{d}"]) for d in ("fr", "sr")}
        Dm = bp.mesh_distances(beta, ctx)
        ctrl[f"{m}_vb_vs_saved_max_abs"] = {d: float(np.nanmax(np.abs(Dm[d][np.ix_(pos, pos)] - ref[d])))
                                            for d in ("fr", "sr")}
        cols[f"{m}_vb_fr"], cols[f"{m}_vb_sr"] = Dm["fr"][ia, ib], Dm["sr"][ia, ib]
        cols[f"{m}_vb_comp"] = bp.composition(bp.identity_sizes(beta, ctx), Dm["sr"], ctx, K[m])[ia, ib]
    sc = blmm.scalars_of(name)
    S_est = np.asarray([sc[blmm.rel(blmm.mesh_path(name, x, t))]["cs"] for x, t in idx.keys])
    cs_ref = blmm.params()["domains"][blmm.VIEWS[name]["domain"]]["cs_ref"]
    Xg, _, _ = ce.geo_and_protocols(s, R, fm, blmm)
    k = fp.calibration_bl()
    cols["comp_est"] = comp_rows(S_est[ia], S_est[ib], Xg["cs_rigid_icp_chamfer"], k["icp_cs"], cs_ref)
    cols["comp_est_nicp"] = comp_rows(S_est[ia], S_est[ib], Xg["cs_nicp_p2tri"], k["nicp_cs"], cs_ref)
    for c in OTHER:
        if c in Xg:
            cols[c] = Xg[c]
    for c, o in AVA_OTHER.items():
        if c in Xg:
            cols[o] = Xg[c]
    with np.load(AVA_CS, allow_pickle=True) as z:
        orc = dict(zip([str(x) for x in z["names"]], np.asarray(z["S"], np.float64)))
    n = len(R["subjects"])
    rng = np.random.default_rng(int(s["boot_seed"]))
    counts = [np.ones(n, dtype=np.int64)] + [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(1000)]
    s2i = {x: i for i, x in enumerate(R["subjects"])}
    mesh = {"subj": np.asarray([s2i[x] for x, _ in idx.keys]), "topo": np.asarray([t for _, t in idx.keys]),
            "S_ref": np.asarray([orc[x] for x, _ in idx.keys]), "S": S}
    ctrl.update(cs_ref=cs_ref, spec_same_as_frozen=same, rows_nocrop=int(len(rows)))
    return {"cols": cols, "gt": gt, "gt_sr": G["sr"], "sa": R["sa"], "sb": R["sb"], "counts": counts, "rows": rows,
            "ia": ia, "ib": ib,
            "keys": list(idx.keys), "bp_view": name,
            "seed": int(s["boot_seed"]), "mesh": mesh, "n_subj": n, "ctrl": ctrl}


# ------------------------------------------------------------------------------------------------- analysis

def repro(view: str, X: dict, fm, workers: int) -> dict:
    """Spearman and CI of ``form_cal`` (nocrop, FR) on the same rows and replicates against the sources: maximum gap."""
    cols = {f"{p}|form_cal": X["cols"][f"{p}|form_cal"] for p in MODELS}
    gt = {"fr": X["gt"], "sr": X["gt"]}                    # SR not needed: the same column so as not to touch replicas
    V = fm.replicas(cols, gt, X["sa"], X["sb"], X["counts"], {("nocrop", "-"): X["rows"]}, list(cols), workers)
    out = {}
    for mi, p in enumerate(MODELS):
        if view == "ava256":
            src, passo = (SRC["ava_me"] if p.startswith("massive_") else SRC["ava"]), "confirmatory (+inf)"
        else:
            src = (SRC["me_fv"] if view in ("faceverse", "faceverse_neutral") else SRC["me"]) \
                if p.startswith("massive_") else SRC["fm"]
            passo = "common"
        s = pd.read_csv(src, dtype={"perturbazione": str})
        s = s[(s["passo"] == passo) & (s["gt"] == "fr") & (s["insieme_righe"] == "nocrop") &
              (s["colonna"] == f"{p}|form_cal") & ((s["dominio"] == view) | (view == "ava256"))]
        if len(s) != 1:
            out[p] = f"{len(s)} rows in {src.relative_to(REPO)}"
            continue
        x = V[:, 0, 0, mi]
        lo, hi = fm.ci(x)
        r = s.iloc[0]
        out[p] = {"rho": float(x[0]), "ic": [float(lo), float(hi)], "fonte": [float(r["rho"]), float(r["ic_lo"]),
                                                                                float(r["ic_hi"])],
                  "max_abs": float(max(abs(x[0] - r["rho"]), abs(lo - r["ic_lo"]), abs(hi - r["ic_hi"])))}
    return out


def run_view(view: str, X: dict, fm, cal: dict, workers: int) -> tuple[list, list, list, dict, dict]:
    t0 = time.time()
    cols, gt, rows, cnt, sa, sb = X["cols"], X["gt"], X["rows"], X["counts"], X["sa"], X["sb"]
    base = {"dominio": view, "seme": X["seed"], "n_soggetti": X["n_subj"]}
    ctrl = {**X["ctrl"], "n_righe_nocrop": int(len(rows)), "seme": X["seed"]}
    for p in MODELS:
        c = cal[p] if view != "ava256" else X["ctrl"][f"{p}|c"]
        ctrl[f"{p}|dF_cal_ricostruita_vs_form_cal"] = float(np.nanmax(np.abs(d_f(cols, p, c) - cols[f"{p}|form_cal"])))
        ctrl[f"{p}|dF_c1_ricostruita_vs_form"] = float(np.nanmax(np.abs(d_f(cols, p, 1.0) - cols[f"{p}|form"])))
    # 1. size head
    Sz, M = [], X["mesh"]
    nocrop_mesh = M["topo"] != "crop"
    for p, lab in MODELS.items():
        S = M["S"][p]
        for liv, sel in (("per_mesh", nocrop_mesh), ("per_mesh_crop", M["topo"] == "crop")):
            sel = sel & np.isfinite(S)
            if not sel.any():
                continue
            V = boot(Pair(S[sel], M["S_ref"][sel]), M["subj"][sel], None, cnt)
            Sz += records(V, {**base, "colonna": p, "modello": lab, "livello": liv, "n": int(sel.sum())})
        sel = nocrop_mesh & np.isfinite(S)
        subj = np.unique(M["subj"][sel])
        Sm = np.asarray([S[sel][M["subj"][sel] == s].mean() for s in subj])
        Sr = np.asarray([M["S_ref"][sel][M["subj"][sel] == s][0] for s in subj])
        V = boot(Pair(Sm, Sr), subj, None, cnt)
        Sz += records(V, {**base, "colonna": p, "modello": lab, "livello": "per_identita", "n": int(len(subj))})
    # 2. d_F against FR (nocrop), calibrated c and c = 1; 3. competitors
    A, Dl, figd = [], [], {}
    a, b, y = sa[rows], sb[rows], gt[rows]
    Vc = {}
    for p, lab in MODELS.items():
        for lett, c in (("c_cal", "form_cal"), ("c1", "form")):
            V = boot(Pair(cols[f"{p}|{c}"][rows], y), a, b, cnt)
            A += records(V, {**base, "colonna": f"{p}|{c}", "metodo": f"FORMA-{lab}", "family": "FORMA",
                             "lettura": lett, "righe": "nocrop", "n_righe": int(len(rows))})
        if (view, p) in FIG:
            figd[f"{view}|{p}"] = np.stack([cols[f"{p}|form_cal"][rows], y]).astype(np.float32)
    for c, lab in OTHER.items():
        if c in cols and np.isfinite(cols[c][rows]).all():
            V = boot(Pair(cols[c][rows], y), a, b, cnt)
            A += records(V, {**base, "colonna": c, "metodo": lab, "family": "not the same quantity", "lettura": "-",
                             "righe": "nocrop", "n_righe": int(len(rows))}, keep=("ratio_med", "y_med"))
        elif c in cols:
            ok = rows[np.isfinite(cols[c][rows])]
            V = boot(Pair(cols[c][ok], gt[ok]), sa[ok], sb[ok], cnt)
            A += records(V, {**base, "colonna": c, "metodo": lab, "family": "not the same quantity", "lettura": "-",
                             "righe": "nocrop finite", "n_righe": int(len(ok))}, keep=("ratio_med", "y_med"))
    same = [c for c in SAME if c in cols]
    ok = rows[np.all([np.isfinite(cols[c][rows]) for c in same], axis=0)] if same else rows[:0]
    ctrl["n_righe_confronto"] = int(len(ok))
    ctrl["competitors_stessa_quantita"] = same
    if len(ok):
        a2, b2, y2 = sa[ok], sb[ok], gt[ok]
        for c in same + [f"{p}|form_cal" for p in MODELS]:
            V = boot(Pair(cols[c][ok], y2), a2, b2, cnt)
            Vc[c] = V
            ours = c.endswith("|form_cal")
            A += records(V, {**base, "colonna": c, "metodo": f"FORMA-{MODELS[c.split('|')[0]]}" if ours else SAME[c],
                             "family": "FORMA" if ours else "same quantity", "lettura": "c_cal" if ours else "-",
                             "righe": "confronto", "n_righe": int(len(ok))})
        si = {s: k for k, s in enumerate(STATS)}
        for p in MODELS:
            for c in same:
                for st in ("mdae", "ccc"):
                    d = Vc[f"{p}|form_cal"][:, si[st]] - Vc[c][:, si[st]]
                    lo, hi = ci(d)
                    Dl.append({**base, "nostro": f"FORMA-{MODELS[p]}", "concorrente": SAME[c], "colonna": c, "stat": st,
                               "delta": float(d[0]), "lo": lo, "hi": hi, "n_righe": int(len(ok))})
    ctrl["secondi"] = time.time() - t0
    return Sz, A, Dl, ctrl, figd


# ---------------------------------------------------------------------------------------------------- report

def stamp() -> dict:
    sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return {"data": datetime.date.today().isoformat(), "commit": sha.stdout.strip() or "?"}


def f2(r, k="valore", d=2) -> str:
    if r is None or not np.isfinite(r[k]):
        return "n/a"
    return f"{r[k]:.{d}f} [{r['lo']:.{d}f}, {r['hi']:.{d}f}]"


def pick(T: pd.DataFrame, **kw) -> dict:
    """{stat: row} of the filtered table."""
    for k, v in kw.items():
        T = T[T[k] == v]
    return {r["stat"]: r for _, r in T.iterrows()}


def figure(figd: dict, A: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
                         "font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(2, 2, figsize=(5.2, 5.0))
    for ax, (v, p) in zip(axs.ravel(), FIG):
        key = f"{v}|{p}"
        if key not in figd:
            ax.set_axis_off()
            continue
        x, y = figd[key]
        hi = float(np.percentile(np.concatenate([x, y]), 99.5))
        ax.hexbin(x, y, gridsize=70, bins="log", cmap="viridis", mincnt=1, extent=(0, hi, 0, hi), linewidths=0)
        ax.plot([0, hi], [0, hi], color="w", lw=0.8, ls="--")
        q = pick(A, dominio=v, colonna=f"{p}|form_cal", righe="nocrop")
        g = np.array([0, hi])
        ax.plot(g, q["intercept"]["valore"] + q["slope"]["valore"] * g, color="r", lw=0.8)
        ax.set_xlim(0, hi), ax.set_ylim(0, hi)
        ax.set_title(f"FORMA-{MODELS[p]}, {DOMAIN[v]}", fontsize=7)
        ax.set_xlabel("$d_F$ (c cal.), mm", labelpad=1)
        ax.set_ylabel("FR, mm", labelpad=1)
        ax.text(0.03, 0.97, f"CCC {q['ccc']['valore']:.2f}\nMdAE {q['mdae']['valore']:.2f} mm\n"
                            f"MdRE {q['mdre_pct']['valore']:.0f}%\nn = {len(x):,}", transform=ax.transAxes, va="top",
                fontsize=6, color="k", bbox=dict(fc="w", ec="none", alpha=0.7, pad=1))
    fig.suptitle("POST HOC, DESCRIPTIVE: $d_F$ vs FR (dashed: y = x; red: Deming, lambda = 1)", fontsize=7)
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / "mm_agreement.png", dpi=200)
    plt.close(fig)


def write_md(Sz: pd.DataFrame, A: pd.DataFrame, Dl: pd.DataFrame, ctrl: dict) -> None:
    st = ctrl.get("stamp", {})
    views = [v for v in VIEWS if v in set(A["dominio"])]
    L = ["# Absolute agreement in mm: predicted S and d_F against FR", "",
         f"**{ctrl.get('label', 'POST HOC, DESCRIPTIVE')}.** Date {st.get('data', '?')}, code commit {st.get('commit', '?')} "
         "(the results commit is the one that adds this file). Generated by `experiments/mm_agreement/ma.py` "
         "(definitions in the docstring); numbers in `size.csv`, `agreement.csv`, `deltas.csv`, `controls.json`. "
         "Rows `nocrop` (the cell of the main table), masks, seeds and 1000 subject-level replicates of the matrix; "
         "FaMoS TEST block scan gallery -> scan (105 rows); Ava-256 descriptive ONLY, rows and replicates of the frozen "
         "run. 95% percentile CI. No method distance recomputed.", "",
         "Checks (Spearman and CI of `form_cal` against the sources, maximum gap; d_F reconstructed from S_i, S_j, d_P): "
         + "; ".join(f"{DOMAIN[v]} {ctrl[v]['n_righe_nocrop']} rows, reproduction max "
                     f"{max((x['max_abs'] for x in ctrl[v]['reproduction'].values() if isinstance(x, dict)), default=np.nan):.1e}"
                     f", d_F reconstructed max {max(ctrl[v][f'{p}|dF_cal_ricostruita_vs_form_cal'] for p in MODELS):.1e}"
                     for v in views) + ".", ""]
    L += ["## 1. Size head: predicted S against the centroid size of FR (mm)", "",
          "Per mesh = 5 variants without crop per subject (FaMoS: 15 scans); per identity = mean over the 5 variants. "
          "MAE and bias (median of S_pred - S_ref) in mm, MdRE = median relative error %, r = Pearson.", ""]
    for liv in ("per_mesh", "per_identita", "per_mesh_crop"):
        T = Sz[Sz["livello"] == liv]
        if not len(T):
            continue
        L += [f"### {liv.replace('_', ' ')}", "", "| domain | model | n | median S_ref | MAE mm | MdRE % | bias mm | r |",
              "|---|---|---|---|---|---|---|---|"]
        for v in views:
            for p, lab in MODELS.items():
                q = pick(T, dominio=v, colonna=p)
                if q:
                    L.append(f"| {DOMAIN[v]} | {lab} | {int(q['mae']['n'])} | {q['y_med']['valore']:.1f} | {f2(q['mae'])} | "
                             f"{f2(q['mdre_pct'], d=1)} | {f2(q['bias_med'])} | {f2(q['pearson'], d=3)} |")
        L.append("")
    L += ["## 2. d_F against FR on the matrix pairs (nocrop)", "",
          "Errors in mm (MdAE = median |d_F - FR|, MAE = mean, bias = signed median), MdRE = median |d_F - FR| / FR "
          "in %. Lin's CCC; Deming with lambda = 1 (FR on d_F; slope 1 and intercept 0 = agreement); Bland-Altman = "
          "mean of d_F - FR -/+ 1.96 sd.", ""]
    for lett, title in (("c_cal", "calibrated c"), ("c1", "c = 1 (preregistered, comparison)")):
        L += [f"### {title}", "", "| domain | model | median FR | MdAE mm | MAE mm | MdRE % | bias mm | CCC | "
              "Deming slope | Deming intercept mm | BA limits mm |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for v in views:
            for p, lab in MODELS.items():
                q = pick(A, dominio=v, colonna=f"{p}|{'form_cal' if lett == 'c_cal' else 'form'}", righe="nocrop")
                if q:
                    L.append(f"| {DOMAIN[v]} | {lab} | {q['y_med']['valore']:.2f} | {f2(q['mdae'])} | {f2(q['mae'])} | "
                             f"{f2(q['mdre_pct'], d=1)} | {f2(q['bias_med'])} | {f2(q['ccc'], d=3)} | "
                             f"{f2(q['slope'])} | {f2(q['intercept'])} | {q['ba_lo']['valore']:.2f}, "
                             f"{q['ba_hi']['valore']:.2f} |")
        L.append("")
    L += ["## 3. Competitors that estimate the same quantity (mm, no calibration on the test)", "",
          "Rows `confronto` = nocrop with all comparable columns finite (development domains: = nocrop). FORMA "
          "(calibrated c) on the same rows. Paired deltas ours - competitor: negative MdAE and positive CCC = FORMA "
          "closer to FR.", ""]
    L += ["| domain | method | n rows | MdAE mm | MdRE % | bias mm | CCC | Deming slope | Deming intercept mm |",
          "|---|---|---|---|---|---|---|---|---|"]
    for v in views:
        T = A[(A["dominio"] == v) & (A["righe"] == "confronto")]
        for c in dict.fromkeys(T["colonna"]):
            q = pick(T, colonna=c)
            L.append(f"| {DOMAIN[v]} | {q['mdae']['metodo']} | {int(q['mdae']['n_righe'])} | {f2(q['mdae'])} | "
                     f"{f2(q['mdre_pct'], d=1)} | {f2(q['bias_med'])} | {f2(q['ccc'], d=3)} | {f2(q['slope'])} | "
                     f"{f2(q['intercept'])} |")
    L += ["", "Paired deltas (FORMA - competitor), Compact s1 and Open:", "",
          "| domain | ours | competitor | delta MdAE mm | delta CCC |", "|---|---|---|---|---|"]
    for v in views:
        T = Dl[(Dl["dominio"] == v) & Dl["nostro"].isin(["FORMA-Compact s1", "FORMA-Open"])]
        for (o, c), g in T.groupby(["nostro", "concorrente"], sort=False):
            r = {x["stat"]: x for _, x in g.iterrows()}
            L.append(f"| {DOMAIN[v]} | {o} | {c} | {f2(r['mdae'], 'delta')} | {f2(r['ccc'], 'delta', 3)} |")
    L += ["", "## 4. Other competitors: not the same quantity (scale only, no agreement)", "",
          "Median ratio method / FR on the nocrop rows (finite): how far the distance is from the unit of FR. "
          "No CCC or error: it would need an affine calibration on a non-evaluation set (results.md, "
          "section Lettura).", "", "| domain | " + " | ".join(OTHER.values()) + " |", "|---|" + "---|" * len(OTHER)]
    for v in views:
        cells = []
        for c in OTHER:
            q = pick(A, dominio=v, colonna=c)
            cells.append(f2(q.get("ratio_med"), d=3) if q else "n/a")
        L.append(f"| {DOMAIN[v]} | " + " | ".join(cells) + " |")
    L += ["", "Figure: `mm_agreement.png` (local, outside git; `ma.py report` regenerates it from `fig_data.npz`): "
          "hexbins d_F (c cal.) against FR, Compact s1 and Open, HIFI3D and Ava-256; dashed y = x, red Deming.", ""]
    md = OUT / "results.md"
    old = md.read_text() if md.exists() else ""
    tail = old[old.index("\n## Lettura"):] if "\n## Lettura" in old else ""
    md.write_text("\n".join(L) + tail + ("" if tail.endswith("\n") or not tail else "\n"))


def selftest() -> None:
    rng = np.random.default_rng(0)
    x, y = rng.gamma(4, 1, 501), rng.gamma(4, 1, 501) + 0.1
    w = rng.integers(0, 4, 501)
    P, Q = Pair(x, y), Pair(np.repeat(x, w), np.repeat(y, w))
    a, b = P.stats(w), Q.stats(np.ones(w.sum(), np.int64))
    assert np.allclose(a, b), (a, b)
    assert abs(Q.stats(np.ones(w.sum(), np.int64))[STATS.index("ccc")] -
               2 * np.cov(Q.x, Q.y, bias=True)[0, 1] / (Q.x.var() + Q.y.var() + (Q.x.mean() - Q.y.mean()) ** 2)) < 1e-12
    z = Pair(y * 1.0, y).stats(np.ones(501, np.int64))
    assert z[STATS.index("ccc")] == 1.0 and abs(z[STATS.index("slope")] - 1) < 1e-12 and z[STATS.index("mdae")] == 0
    print("[ma] selftest ok")


# ------------------------------------------------------------------------------------------------------ main

def setup() -> dict:
    """Matrix modules, hook of ``distances``, S_i and S_j as our columns, calibrated c (also ma_fits.py)."""
    sys.path.insert(0, str(EXPERIMENTS / "cross_discretization"))
    import cd_eval as cd
    fm, fp = cd.fm, cd.fp
    hook(fp)
    pdirs = cd.setup()                                      # me_matrix.register: only once
    for pre in MODELS:                                      # S_i, S_j as our columns (finite where the model is)
        for k in ("Sa", "Sb"):
            fm.METHODS[f"{pre}|{k}"] = (f"{pre} {k}", "ours", fm.FR, True)
        cd.COLS.extend(c for c in (f"{pre}|{k}" for k in ("Sa", "Sb", "shape", "form", "form_cal")) if c not in cd.COLS)
    return {"cd": cd, "fm": fm, "fp": fp, "bpp": cd.bpp, "bpe2": cd.bpe2, "pdirs": pdirs,
            "cal": {pre: fp.calibration()[pre][0] for pre in MODELS}}


def load(v: str, ns: dict) -> dict:
    if v == "ava256":
        return ava_view(ns["fp"], ns["fm"])
    if v == "famos":
        return famos_view(ns["fp"], ns["fm"], ns["bpp"], ns["bpe2"])
    return dev_view(v, ns["pdirs"], ns["cd"], ns["fp"], ns["fm"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stage", choices=("run", "report", "selftest"))
    p.add_argument("--views", default=",".join(VIEWS))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.stage == "selftest":
        selftest()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "run":
        selftest()
        ns = setup()
        fm, cal = ns["fm"], ns["cal"]
        print(f"[ma] calibrated c: {cal}", flush=True)
        Sz, A, Dl, ctrl, figd = [], [], [], {"stamp": stamp(), "c": cal}, {}
        for v in a.views.split(","):
            t0 = time.time()
            X = load(v, ns)
            s, ag, d, ctrl[v], fd = run_view(v, X, fm, cal, a.workers)
            ctrl[v]["reproduction"] = repro(v, X, fm, a.workers)
            Sz, A, Dl = Sz + s, A + ag, Dl + d
            figd.update(fd)
            print(f"[ma] {v}: {time.time() - t0:.0f}s, rows {ctrl[v]['n_righe_nocrop']}, comparison "
                  f"{ctrl[v]['n_righe_confronto']}, reproduction {ctrl[v]['reproduction']}", flush=True)
            del X
        pd.DataFrame(Sz).to_csv(OUT / "size.csv", index=False)
        pd.DataFrame(A).to_csv(OUT / "agreement.csv", index=False)
        pd.DataFrame(Dl).to_csv(OUT / "deltas.csv", index=False)
        (OUT / "controls.json").write_text(json.dumps(ctrl, indent=1, default=str) + "\n")
        np.savez_compressed(OUT / "fig_data.npz", **figd)
    Sz, A, Dl = (pd.read_csv(OUT / f"{n}.csv") for n in ("size", "agreement", "deltas"))
    ctrl = json.loads((OUT / "controls.json").read_text())
    write_md(Sz, A, Dl, ctrl)
    if (OUT / "fig_data.npz").exists():
        with np.load(OUT / "fig_data.npz") as z:
            figure({k: z[k] for k in z.files}, A)


if __name__ == "__main__":
    main()
